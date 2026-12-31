#include "ggml-b390-prefill.h"
#include "parallel.h"

#include <array>
#include <cstdio>
#include <string>
#include <vector>

#define REQUIRE(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); return 1; } } while (0)

struct batch {
    uint32_t n_seqs_unq = 1, n_tokens = 512, n_pos = 1;
    int32_t ids[512] = {}, pos_data[512], count[512], owner = 3, second = 0;
    int32_t * ptr[512];
    int32_t * token = ids, * pos = pos_data, * n_seq_id = count, ** seq_id = ptr;
    int32_t * seq_id_unq = &owner, * span = nullptr, * attn_scope = nullptr;
    bool mixed = false;
    bool is_mixed() const { return mixed; }

    batch() {
        for (int i = 0; i < 512; ++i) {
            pos[i] = 2030 + i;
            count[i] = 1;
            ptr[i] = &owner;
        }
    }
};

struct token_row {
    int id_slot = 3;
    bool output = false, is_prompt = true;
    int i_embd = -1;
    void * media = nullptr;
    int attn_scope = 0, span = 0;
};

int main(int argc, char ** argv) {
    if (argc != 2) return 2;
    const std::string name(argv[1]);
    batch b;
    const auto valid = [&] { return b390_prefill::eligible(b, true); };
    REQUIRE(valid());
    std::vector<token_row> rows(514);
    rows[0].id_slot = 0;
    rows.back().output = true;
    const auto one = [&] { return b390::one_prompt(rows, 1, 512, 3); };
    REQUIRE(one());
    if (name == "window") {
        REQUIRE(!b390_prefill::eligible(b, false));
        for (auto n : {0, 1, 8, 16, 64, 256, 513}) {
            b.n_tokens = n;
            REQUIRE(!valid());
        }
        for (auto n : {257, 383, 511, 512}) {
            b.n_tokens = n;
            REQUIRE(valid());
        }
    } else if (name == "owner") {
        b.n_seqs_unq = 2;
        REQUIRE(!valid());
        b.n_seqs_unq = 1;
        b.ptr[271] = &b.second;
        REQUIRE(!valid());
        b.ptr[271] = nullptr;
        REQUIRE(!valid());
        b.ptr[271] = &b.owner;
        b.count[511] = 2;
        REQUIRE(!valid());
        b.count[511] = 1;
        b.seq_id_unq = nullptr;
        REQUIRE(!valid());
    } else if (name == "positions") {
        ++b.pos[128];
        REQUIRE(!valid());
        b.pos[128] -= 2;
        REQUIRE(!valid());
        ++b.pos[128];
        REQUIRE(valid());
        b.pos[0] = INT32_MAX;
        REQUIRE(!valid());
        b.pos[0] = -1;
        REQUIRE(!valid());
        b.pos = nullptr;
        REQUIRE(!valid());
    } else if (name == "mixed") {
        b.mixed = true;
        REQUIRE(!valid());
        b.mixed = false;
        b.span = b.ids;
        REQUIRE(!valid());
        b.span = nullptr;
        b.attn_scope = b.ids;
        REQUIRE(!valid());
        b.attn_scope = nullptr;
        b.n_pos = 3;
        REQUIRE(!valid());
        b.n_pos = 1;
        b.token = nullptr;
        REQUIRE(!valid());
    } else if (name == "prompt_partition") {
        int32_t unique[4] = {3,0,1,2};
        b.seq_id_unq = unique;
        const auto start = [&] { return b390_prefill::prompt_start(b); };
        const auto set_prefix = [&](int count) {
            b.n_seqs_unq = count ? 2 : 1;
            for (int i = 0; i < 512; ++i) b.ptr[i] = i < count ? &b.second : &b.owner;
        };
        REQUIRE(start() == 0);
        for (int n : {1, 4, 7, 16, 31, 48}) {
            set_prefix(n);
            REQUIRE(start() == uint32_t(n));
            REQUIRE(!valid());
        }
        b.n_seqs_unq = 5;
        REQUIRE(!start());
        set_prefix(7);
        unique[1] = 3;
        REQUIRE(!start());
        unique[1] = 1;
        REQUIRE(!start());
        unique[1] = 0;
        b.second = -1;
        REQUIRE(!start());
        b.second = 4;
        REQUIRE(!start());
        b.second = 0;
        b.n_seqs_unq = 4;
        b.ptr[1] = &unique[2];
        b.ptr[4] = &unique[3];
        REQUIRE(start() == 7);
        set_prefix(49);
        REQUIRE(!start());
        set_prefix(7);
        b.n_tokens = 263;
        REQUIRE(!start());
        b.n_tokens = 264;
        REQUIRE(start() == 7);
        ++b.pos[224];
        REQUIRE(!start());
        --b.pos[224];
        b.ptr[2] = &b.owner; // do not split one sequence across both masks
        REQUIRE(!start());
        b.ptr[2] = &b.second;
        b.ptr[3] = nullptr;
        REQUIRE(!start());
        set_prefix(7);
        b.count[13] = 2;
        REQUIRE(!start());
        b.count[13] = 1;
        b.mixed = true;
        REQUIRE(!start());
        b.mixed = false;
        b.attn_scope = b.ids;
        REQUIRE(!start());
        b.attn_scope = nullptr;
        b.span = b.ids;
        REQUIRE(!start());
        b.span = nullptr;
        b.token = nullptr;
        REQUIRE(!start());
    } else if (name == "cold_prefix") {
        REQUIRE(b390::cold_prefix(0, 0, 0, 512, -1, -1));
        REQUIRE(b390::cold_prefix(0, 2048, 4096, 512, -1, -1));
        REQUIRE(b390::cold_prefix(0, 0, 508, 512, 0, 507));
        REQUIRE(!b390::cold_prefix(1, 0, 508, 512, 0, 507));
        REQUIRE(!b390::cold_prefix(0, 1, 508, 512, 0, 507));
        REQUIRE(!b390::cold_prefix(0, 0, 508, 512, 1, 507));
        REQUIRE(!b390::cold_prefix(0, 0, 508, 512, 0, 506));
        REQUIRE(!b390::cold_prefix(0, 0, 513, 512, 0, 512));
        REQUIRE(!b390::cold_prefix(0, 0, -1, 512, -1, -1));
        REQUIRE(!b390::cold_prefix(0, 0, 1, 0, -1, -1));
    } else if (name == "draft_span") {
        REQUIRE(!b390::one_prompt(rows, 0, 512, 3));
        REQUIRE(!b390::one_prompt(rows, 2, 512, 3));
        REQUIRE(!b390::one_prompt(rows, 1, 0, 3));
        REQUIRE(!b390::one_prompt(rows, -1, 1, 3));
        REQUIRE(!b390::one_prompt(rows, INT32_MAX, INT32_MAX, 3));
        rows[123].id_slot = 0;
        REQUIRE(!one());
    } else if (name == "draft_scope") {
        token_row & t = rows[201];
        t.is_prompt = false;
        REQUIRE(!one());
        t = {};
        t.output = true;
        REQUIRE(!one());
        t = {};
        t.media = &b;
        REQUIRE(!one());
        t = {};
        t.attn_scope = 1;
        REQUIRE(!one());
        t = {};
        t.span = 2;
        REQUIRE(!one());
        t = {};
        t.i_embd = 0;
        REQUIRE(!one());
    } else {
        return 2;
    }
    return 0;
}
