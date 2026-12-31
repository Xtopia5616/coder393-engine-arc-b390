#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>

namespace b390 {

// A new prompt can start in the same batch that finishes another request.
// Only discard a private, freshly computed fragment after the next target
// batch succeeded. Never discard a restored or already resumed draft window.
inline bool cold_prefix(int cached, int64_t ready_at, int64_t before, int ubatch, int first, int last) {
    if (cached || before < 0 || ubatch <= 0) return false;
    if (last < 0) return true;
    return !ready_at && before > 0 && before <= ubatch && first == 0 && int64_t(last) + 1 == before;
}

// Skipping a draft update affects the entire rendered batch. A single output
// row, non-text row or peer requires the normal readback and draft update.
template<class Tokens>
inline bool one_prompt(const Tokens & tokens, int offset, int count, int id) {
    if (id < 0 || offset < 0 || count <= 0 || int64_t(offset) + count > int64_t(tokens.size())) {
        return false;
    }
    for (int j = 0; j < count; ++j) {
        const auto & t = tokens[offset + j];
        if (t.id_slot != id || t.output || !t.is_prompt || t.i_embd != -1 || t.media || t.attn_scope || t.span) {
            return false;
        }
    }
    return true;
}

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

// Unshifted text has exactly one position per token. A checkpoint taken
// *before* the next prompt batch includes position last. Replaying last
// again when creating the next checkpoint loses one position on each
// restore. Check SWA coverage at the actual resume point, not at a later
// position in the new prompt. Return zero to decline an unsafe checkpoint.
inline int checkpoint_past(int swa, int prefix, bool has_new, int64_t count, int first, int last) {
    if (swa != 2048 || prefix < 1 || count < 1 || first < 0 || last < first ||
            count - 1 != last || last > prefix) return 0;
    const int limit = prefix - (has_new ? 0 : 1);
    const int past = static_cast<int>(std::min<int64_t>(limit, count));
    return first <= std::max(0, past - swa + 1) ? past : 0;
}

// The same restored state can be retained only at its exact boundary,
// before a new batch has been decoded. Do not infer identity from length:
// the caller must pass the actual snapshot just loaded in this iteration.
inline bool at_snapshot(int64_t count, int first, int last, int64_t start, int lo, int hi) {
    return count > 0 && count == start && first >= 0 && first <= last &&
           count - 1 == last && lo == first && hi == last;
}

// A tool loop can keep the system prompt even when all of the conversation
// after it changes. Reserve at most one existing snapshot for that boundary,
// only when it saves at least a full microbatch. This affects eviction, never
// the token comparison or the SWA validation performed on a later load.
inline bool keep_system(int system, int ubatch, int64_t incoming, int64_t count, int first, int last) {
    return ubatch > 0 && system >= ubatch && count == system && incoming > count &&
           checkpoint_past(2048, system, true, count, first, last) == system;
}

// Fold a short continuation into one prefill only if the whole suffix fits
// in this microbatch. Keep donor, system and user boundaries intact.
inline bool compact_tail(int split, int user, int system, int start, int suffix,
                         int occupied, int batch, int ubatch) {
    return split < 0 && user <= start && system <= start && suffix > 0 &&
           occupied >= 0 && ubatch > 0 && occupied <= batch &&
           suffix <= batch - occupied && suffix <= ubatch - occupied % ubatch;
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
