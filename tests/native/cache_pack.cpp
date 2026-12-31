// Metadata and exact byte comparisons for the private RAM cache representation.
#include "cache-pack.h"

#include <cstdio>
#include <list>
#include <random>
#include <string>

#define REQUIRE(expr) do { if (!(expr)) throw std::runtime_error(#expr); } while (0)

namespace {
using bytes = std::vector<uint8_t>;
bytes random_bytes(size_t n, unsigned seed) {
    std::mt19937 next(seed);
    bytes b(n);
    for (auto & v : b) v = static_cast<uint8_t>(next());
    return b;
}

void roundtrip() {
    const bytes base = random_bytes(256*1024, 8912);
    b390::state_delta delta;
    for (size_t n : {0, 1, 3, 4, 1023, 1024, 4096, 8191, 8192, 8193, 51327, 150000}) {
        for (int offset : {0, 1, 4, 144, 576, 4096, 18000}) {
            bytes a(base.begin()+offset, base.begin()+offset+n), out;
            for (int mode = 0; mode < 6; ++mode) {
                if (mode == 1 && n) a[n/2] ^= 1;
                if (mode == 2) std::reverse(a.begin(), a.end());
                if (mode == 3) std::fill(a.begin(), a.end(), 0);
                if (mode == 4) std::fill(a.begin(), a.end(), 255);
                if (mode == 5) a = random_bytes(n, 9);
                const auto & ref = mode == 3 ? a : base;
                delta.encode(a, ref);
                REQUIRE(delta.decode(ref, out) && out == a);
                if (!offset && mode == 0 && n >= 8192) REQUIRE(!delta.runs.empty());
            }
        }
    }
}

void fragmented() {
    const bytes base = random_bytes(262144, 2);
    bytes a = random_bytes(130000, 7), out;
    std::copy_n(base.data()+100000, 43000, a.data()+816);
    std::copy_n(base.data()+4200, 51000, a.data()+52000);
    std::copy_n(base.data()+262144-22000, 22000, a.data()+108000);
    // Equal leading words are insufficient. No changed block can be copied.
    for (int i=0; i<20000; i+=8216) a[11120+i] ^= 1;
    b390::state_delta delta;
    delta.encode(a, base);
    REQUIRE(delta.runs.size() >= 3 && delta.size() < a.size()/3);
    REQUIRE(delta.decode(base, out) && out == a);
    bytes repetitive(65536);
    for (size_t i=0; i<repetitive.size(); i+=8192) {
        std::copy_n(base.data(), 8, repetitive.data()+i);
    }
    delta.encode(repetitive, base);
    REQUIRE(delta.decode(base, out) && out == repetitive);
}

void corrupt() {
    const bytes b = random_bytes(65536, 23);
    b390::state_delta good;
    good.encode(b,b);
    REQUIRE(good.runs.size() == 1 && good.literal.empty());
    for (int i=0; i<8; ++i) {
        auto d = good;
        switch (i) {
            case 0: d.runs[0].dst++; break;
            case 1: d.runs[0].src++; break;
            case 2: d.runs[0].len = UINT32_MAX; break;
            case 3: d.runs[0].len = 0; break;
            case 4: d.runs.push_back(d.runs.front()); break;
            case 5: d.runs[0].dst = UINT32_MAX; break;
            case 6: d.literal.push_back(0); break;
            case 7: d.length++; break;
        }
        bytes out{12};
        REQUIRE(!d.decode(b, out) && out == bytes{12});
    }
}

struct point {
    int64_t n_tokens;
    int id_task = 7;
    int pos_min, pos_max;
    bytes data_tgt, data_dft, data_spec{1,99,3};
};
struct payload {
    bytes main = random_bytes(160*1024, 123);
    bytes drft = random_bytes(100*1024, 124);
};
struct prompt {
    struct token_data {
        int media = 0;
        int n_media() const { return media; }
    } tokens;
    std::vector<int> lora;
    int length = 8192;
    std::list<std::shared_ptr<const point>> checkpoints;
    int n_tokens() const { return length; }

    void add(const payload & data, int n, int task = 7) {
        auto p = std::make_shared<point>();
        p->n_tokens = n;
        p->id_task = task;
        p->pos_min = n-2048;
        p->pos_max = n-1;
        p->data_tgt.assign(data.main.begin()+1236, data.main.end());
        p->data_dft.assign(data.drft.begin()+72, data.drft.end());
        p->data_tgt[n] ^= 54;
        p->data_dft[n] ^= 13;
        checkpoints.push_back(p);
    }
    size_t size() const {
        size_t n = 0;
        for (auto & p : checkpoints) n += p->data_tgt.size()+p->data_dft.size()+p->data_spec.size();
        return n;
    }
};

void snapshots() {
    const payload data;
    prompt p;
    for (int n : {2300, 7676, 8183, 8188}) p.add(data,n);
    const auto live = p;
    const auto initial = p.size();
    b390::saved_points archive;
    REQUIRE(!archive.store(p,data,0,true) && !archive.tried && p.checkpoints == live.checkpoints);
    const size_t saved = archive.store(p,data,initial,true);
    REQUIRE(archive.packed.size() == 3 && saved > initial/2 && live.size() == initial);
    REQUIRE(p.size() + archive.size() + saved == initial);
    REQUIRE(p.checkpoints.front() == live.checkpoints.front());
    REQUIRE(p.checkpoints.back() != live.checkpoints.back());
    REQUIRE(p.checkpoints.back()->data_tgt.empty() && p.checkpoints.back()->data_dft.empty());
    REQUIRE(archive.store(p,data,1,false) == 0);
    const auto before = p.checkpoints;
    auto bad = archive;
    bad.packed.back().draft.runs.front().len = UINT32_MAX;
    REQUIRE(!bad.restore(p,data) && p.checkpoints == before);
    bad = archive;
    bad.packed.pop_back();
    REQUIRE(!bad.restore(p,data) && p.checkpoints == before);
    REQUIRE(archive.restore(p,data) && archive.packed.empty() && !archive.size());
    REQUIRE(p.size() == initial && live.size() == initial);
    auto pos = live.checkpoints.begin();
    for (const auto & c : p.checkpoints) {
        const auto & orig = *pos++;
        REQUIRE(c->id_task == orig->id_task && c->n_tokens == orig->n_tokens);
        REQUIRE(c->pos_min == orig->pos_min && c->pos_max == orig->pos_max);
        REQUIRE(c->data_tgt == orig->data_tgt && c->data_dft == orig->data_dft);
        REQUIRE(c->data_spec == orig->data_spec);
    }
}

void bypass() {
    payload data;
    for (int i = 0; i < 9; ++i) {
        payload copy = data;
        prompt p;
        p.add(data, i==2 ? 8193 : i==3 ? 7167 : 8188, i==4 ? -1 : 8);
        if (i==0) p.tokens.media = 1;
        if (i==1) p.lora.push_back(5);
        if (i==5) p.length = 2048;
        if (i==6) copy.main.clear();
        if (i==7) copy.drft.clear();
        if (i==8) {
            copy.main = random_bytes(data.main.size(), 55);
            copy.drft = random_bytes(data.drft.size(), 92);
        }
        auto live = p;
        b390::saved_points archive;
        REQUIRE(!archive.store(p,copy,1,false) && !archive.size() && archive.packed.empty());
        REQUIRE(p.checkpoints == live.checkpoints);
    }
}
} // namespace

int main(int argc, char ** argv) try {
    const std::string name = argc == 2 ? argv[1] : "";
    if (name == "roundtrip") roundtrip();
    else if (name == "fragmented") fragmented();
    else if (name == "corrupt") corrupt();
    else if (name == "snapshots") snapshots();
    else if (name == "bypass") bypass();
    else throw std::runtime_error("Unknown case");
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
