#pragma once

#include <algorithm>
#include <cstdlib>

namespace b390 {
inline bool parallel_profile(int slots, const char * requested) {
    return (slots == 2 || slots == 4) && requested && requested[0] == '0'+slots && requested[1] == '\0';
}

// Both requests must still be in prefill at the hand-off. In particular,
// an entire prompt may be the beginning of a longer chat continuation.
// At source.size() its live state will already be DONE_PROMPT.
inline int donor_split(int common, int source, int receiver) {
    const int length = std::min(source, receiver);
    return length > 1 ? std::max(0, std::min(common, length - 1)) : 0;
}

// A restored donor must stop exactly at the next shared boundary. Recompute
// one token if the cached prefix reaches or crosses it. SWA checkpoint
// selection then sees the actual starting position, not the original LCP.
inline int donor_past(int cached, int split) {
    return split > 0 ? std::min(cached, split - 1) : cached;
}

// Text only, with partial removal and without context shifting or chunk
// reuse. A sequence that fits entirely inside the SWA window and still has
// both endpoints cannot have evicted a required prefix through sliding.
inline bool full_window(int swa, int tokens, int first, int last) {
    return swa == 2048 && tokens > 0 && tokens <= swa && first == 0 && last == tokens - 1;
}

// Only compact the RAM representation of near-identical long prompts. This
// never changes the matching rule or shares divergent suffixes. The caller
// must also check the adapters, modality and a usable checkpoint.
inline bool sibling_suffix(int first, int second, int prefix) {
    return prefix >= 1024 && prefix <= std::min(first, second) && std::max(first, second) - prefix <= 64;
}

inline bool sibling_checkpoint(int prefix, int restored, int batch) {
    return restored > 0 && restored <= prefix && prefix - restored <= batch;
}

// A repeated suffix edit can accumulate a full SWA snapshot for every token
// near the split. Thin the *RAM cache copy* only. Keep the earliest restore
// point in each short interval so that an earlier split still works. The
// normal get_reuse() check decides whether a saved checkpoint is usable.
template<class Checkpoints>
inline void thin_checkpoints(Checkpoints & points, int system, int user) {
    if (points.size() < 2) return;
    points.sort([](const auto & a, const auto & b) { return a->n_tokens < b->n_tokens; });
    auto kept = points.begin();
    auto it = kept;
    for (++it; it != points.end(); ) {
        const auto & prev = **kept;
        const auto & cur = **it;
        if (cur.n_tokens != system && cur.n_tokens != user && prev.n_tokens > 0 &&
                cur.n_tokens - prev.n_tokens <= 32 && prev.pos_min <= cur.pos_min &&
                prev.pos_max <= cur.pos_max) {
            it = points.erase(it);
        } else {
            kept = it++;
        }
    }
}

// The selector convolution and the lattice reshape both need rectangular
// noise blocks. A short final step in one slot cannot borrow another's KV.
struct batch_width {
    int active = 0;
    int limit = 15;
    int preferred = 15;
    void add(int budget, int cap) {
        ++active;
        limit = std::min(limit, budget);
        preferred = std::min(preferred, cap);
    }
    int select(int experiment = 0) const {
        if (!active || limit < 1 || preferred < 1) return 0;
        if (active > 1 && experiment >= 1 && experiment <= 15) return std::min(limit, experiment);
        return std::min(limit, preferred);
    }
};
} // namespace b390
