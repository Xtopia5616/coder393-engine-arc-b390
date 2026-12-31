#pragma once

// Lossless RAM-only encoding for a long prompt's immutable checkpoints.
// Compare against the *same entry's* serialized main and draft state. Never
// share bytes across conversations. No knowledge of the KV format is needed.
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace b390 {

// Runs refer to bytes in the full state. Everything else is stored verbatim.
// The small index only suggests positions. It never decides equality.
struct state_delta {
    struct match {
        uint32_t dst;
        uint32_t src;
        uint32_t len;
    };
    uint32_t length = 0;
    std::vector<match> runs;
    std::vector<uint8_t> literal;

    size_t size() const {
        return literal.capacity() + runs.capacity()*sizeof(match);
    }

    static uint64_t word(const uint8_t * p) {
        uint64_t x;
        std::memcpy(&x, p, sizeof x);
        return x;
    }

    static size_t bucket(uint64_t x) {
        return (x*0x9e3779b97f4a7c15ULL) >> 50;
    }

    template<class Bytes>
    void encode(const Bytes & a, const Bytes & base) {
        if (a.size() >= UINT32_MAX || base.size() >= UINT32_MAX) throw std::length_error("B390 state too large");
        runs.clear();
        constexpr size_t anchor = 8192;
        constexpr size_t block = 1024;
        length = static_cast<uint32_t>(a.size());
        size_t covered = 0;
        if (a.size() >= anchor && base.size() >= anchor) {
            std::array<uint32_t, 16384> index{};
            // Look near the end of the full state, where sliding-window
            // payloads are normally found. Misses only cost compression.
            const size_t span = a.size() + 1024*1024;
            const size_t start = base.size() > span ? (base.size() - span) / anchor * anchor : 0;
            for (size_t j = start; j <= base.size() - block; j += anchor) {
                index[bucket(word(base.data()+j))] = static_cast<uint32_t>(j + 1);
            }
            size_t cursor = 0;
            for (size_t i = 0; i <= a.size() - block;) {
                const auto key = word(a.data()+i);
                const size_t hit = index[bucket(key)];
                if (!hit || word(base.data()+hit-1) != key) {
                    i += 4;
                    continue;
                }
                size_t x = i, y = hit-1;
                size_t n = 0;
                const size_t limit = std::min(a.size()-i, base.size()-y);
                while (limit - n >= block && !std::memcmp(a.data()+i+n, base.data()+y+n, block)) {
                    n += block;
                }
                if (n < block) {
                    i += block;
                    continue;
                }
                while (x-cursor >= block && y >= block &&
                        !std::memcmp(a.data()+x-block, base.data()+y-block, block)) {
                    x -= block;
                    y -= block;
                    n += block;
                }
                if (n >= 4*block) {
                    runs.push_back({uint32_t(x), uint32_t(y), uint32_t(n)});
                    covered += n;
                    cursor = x+n;
                }
                i = x+n;
            }
        }
        literal.resize(a.size() - covered);
        size_t at = 0, pos = 0;
        for (const auto & r : runs) {
            const size_t n = r.dst - at;
            if (n) std::memcpy(literal.data()+pos, a.data()+at, n);
            pos += n;
            at = size_t(r.dst) + r.len;
        }
        if (at < a.size()) std::memcpy(literal.data()+pos, a.data()+at, a.size()-at);
    }

    template<class Bytes>
    bool decode(const Bytes & base, Bytes & out) const {
        size_t at = 0, pos = 0;
        for (const auto & r : runs) {
            if (!r.len || r.dst < at || r.dst > length || r.len > length - r.dst ||
                    r.src > base.size() || r.len > base.size() - r.src ||
                    r.dst-at > literal.size()-pos) return false;
            pos += r.dst-at;
            at = size_t(r.dst) + r.len;
        }
        if (length-at != literal.size()-pos) return false;
        out.resize(length);
        at = pos = 0;
        for (const auto & r : runs) {
            const size_t n = r.dst-at;
            if (n) std::memcpy(out.data()+at, literal.data()+pos, n);
            std::memcpy(out.data()+r.dst, base.data()+r.src, r.len);
            pos += n;
            at = size_t(r.dst) + r.len;
        }
        if (at < length) std::memcpy(out.data()+at, literal.data()+pos, length-at);
        return true;
    }
};

struct checkpoint_delta {
    size_t index;
    state_delta main, draft;
};

struct saved_points {
    std::vector<checkpoint_delta> packed;
    bool tried = false;

    size_t size() const {
        size_t n = packed.capacity()*sizeof(checkpoint_delta);
        for (const auto & p : packed) n += p.main.size() + p.draft.size();
        return n;
    }

    template<class Point>
    static std::shared_ptr<Point> metadata(const Point & p) {
        auto copy = std::make_shared<Point>();
        copy->n_tokens = p.n_tokens;
        copy->id_task = p.id_task;
        copy->pos_min = p.pos_min;
        copy->pos_max = p.pos_max;
        copy->data_spec = p.data_spec;
        return copy;
    }

    // Only the private list in a parked entry changes. Its metadata stays
    // available for sibling checks. Never modify a live/shared checkpoint.
    template<class Prompt, class Data>
    size_t store(Prompt & prompt, const Data & data, size_t need, bool audit) {
        if (tried || !need || prompt.n_tokens() <= 2048 || !prompt.lora.empty() ||
                prompt.tokens.n_media() || prompt.checkpoints.empty() || data.main.empty() ||
                data.drft.empty() || data.main.size() >= UINT32_MAX || data.drft.size() >= UINT32_MAX) return 0;
        tried = true;
        auto refs = prompt.checkpoints;
        saved_points next;
        // Finish this entry on the first pass. Later insertions need no rescans.
        size_t removed = 0;
        size_t i = refs.size();
        for (auto it = refs.rbegin(); it != refs.rend(); ++it) {
            --i;
            auto & p = *it;
            if (!p || p->id_task < 0 || p->n_tokens <= 0 || p->n_tokens > prompt.n_tokens() ||
                    prompt.n_tokens() - p->n_tokens > 1024 || p->data_tgt.size() < 65536 ||
                    p->data_tgt.size() >= UINT32_MAX || p->data_dft.empty() ||
                    p->data_dft.size() >= UINT32_MAX) continue;
            checkpoint_delta d{i, {}, {}};
            d.main.encode(p->data_tgt, data.main);
            d.draft.encode(p->data_dft, data.drft);
            const size_t bytes = p->data_tgt.size() + p->data_dft.size();
            // Ignore a small match. Its extra allocations and decoding
            // are only worthwhile if at least one eighth can be saved.
            if (d.main.size() + d.draft.size() + sizeof(d) >= bytes - bytes/8) continue;
            auto marker = metadata(*p);
            if (audit) {
                auto check = metadata(*p);
                if (!d.main.decode(data.main, check->data_tgt) || check->data_tgt != p->data_tgt ||
                    !d.draft.decode(data.drft, check->data_dft) || check->data_dft != p->data_dft) {
                    throw std::logic_error("B390 cache byte comparison failed");
                }
            }
            next.packed.push_back(std::move(d));
            removed += bytes;
            p = std::move(marker);
        }
        const size_t cost = next.size();
        if (removed <= cost) return 0;
        packed.swap(next.packed);
        prompt.checkpoints.swap(refs);
        return removed-cost;
    }

    // Decode into a separate list before giving anything to a live slot.
    // On failure no marker or partial result can escape into the slot.
    template<class Prompt, class Data>
    bool restore(Prompt & prompt, const Data & data) {
        if (packed.empty()) return true;
        auto refs = prompt.checkpoints;
        auto q = packed.cbegin();
        size_t i = refs.size();
        for (auto it = refs.rbegin(); it != refs.rend(); ++it) {
            --i;
            if (!*it) return false;
            if (q != packed.cend() && q->index == i) {
                if (!(*it)->data_tgt.empty() || !(*it)->data_dft.empty()) return false;
                auto point = metadata(**it);
                if (!q->main.decode(data.main, point->data_tgt) || point->data_tgt.empty() ||
                    !q->draft.decode(data.drft, point->data_dft) || point->data_dft.empty()) return false;
                *it = std::move(point);
                ++q;
            } else if ((*it)->data_tgt.empty()) {
                return false;
            }
        }
        if (q != packed.cend()) return false;
        prompt.checkpoints.swap(refs);
        std::vector<checkpoint_delta>().swap(packed);
        return true;
    }
};

} // namespace b390
