#pragma once

#include <cstdint>

namespace b390_prefill {

// GGML_OP_FLASH_ATTN_EXT parameters 0..4 are reserved by the pinned upstream.
// The Vulkan packer must never infer ownership from the shape of a row list.
constexpr int param = 7;
constexpr int32_t single_owner = 0x42333950;

template<class Batch>
inline bool eligible(const Batch & batch, bool causal) {
    if (!causal || batch.n_seqs_unq != 1 || batch.n_tokens < 257 || batch.n_tokens > 512 ||
        batch.n_pos != 1 || !batch.token || !batch.pos || !batch.seq_id || !batch.n_seq_id ||
        !batch.seq_id_unq || batch.is_mixed() || batch.span || batch.attn_scope) {
        return false;
    }
    const int32_t id = batch.seq_id_unq[0];
    if (id < 0 || batch.pos[0] < 0) {
        return false;
    }
    // Monotone positions make the sorted cache rows a single causal window.
    for (uint32_t i = 0; i < batch.n_tokens; ++i) {
        if (batch.n_seq_id[i] != 1 || !batch.seq_id[i] || batch.seq_id[i][0] != id ||
            int64_t(batch.pos[i]) != int64_t(batch.pos[0]) + i) {
            return false;
        }
    }
    return true;
}

// A single long trailing prompt can share the projection matrices with
// another sequence while keeping its attention mask and scales private.
template<class Batch>
inline uint32_t prompt_start(const Batch & b) {
    // Up to three neighbours verifying 16 positions each.
    constexpr uint32_t limit = 3 * 16;
    if (b.n_tokens < 258 || b.n_tokens > 512 || b.n_pos != 1 ||
        b.n_seqs_unq < 2 || b.n_seqs_unq > 4 || !b.token || !b.pos || !b.seq_id || !b.n_seq_id ||
        !b.seq_id_unq || b.is_mixed() || b.span || b.attn_scope) {
        return 0;
    }
    const auto end = b.n_tokens - 1;
    if (b.n_seq_id[end] != 1 || !b.seq_id[end]) return 0;
    const int32_t id = b.seq_id[end][0];
    if (id < 0 || id >= 4) return 0;
    uint32_t seen = 0;
    uint32_t start = 0;
    for (uint32_t i = 0; i < b.n_tokens; ++i) {
        if (b.n_seq_id[i] != 1 || !b.seq_id[i] || b.seq_id[i][0] < 0 || b.seq_id[i][0] >= 4 || b.pos[i] < 0) return 0;
        seen |= 1u << b.seq_id[i][0];
        if (b.seq_id[i][0] != id) {
            start = i + 1;
            if (start > limit) return 0;
        }
    }
    for (uint32_t i = 0; i < b.n_seqs_unq; ++i) {
        const auto seq = b.seq_id_unq[i];
        if (seq < 0 || seq >= 4 || !(seen & (1u << seq))) return 0;
        seen &= ~(1u << seq);
    }
    if (seen || !start || b.n_tokens - start < 257) return 0;
    for (uint32_t i = 0; i < start; ++i) if (b.seq_id[i][0] == id) return 0;
    for (uint32_t i = start; i < b.n_tokens; ++i) {
        if (int64_t(b.pos[i]) != int64_t(b.pos[start]) + i - start) return 0;
    }
    return start;
}

} // namespace b390_prefill
