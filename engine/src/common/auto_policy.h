// Per-request feedback, owned by the single-sequence DFlash2 implementation.
// All timings include drafting, target verification, and commit.
#pragma once
#include <algorithm>
#include <cstdint>

struct coder53_policy {
    int ordinary_rounds = 0, pause = 0, losses = 0;
    int offer = 0;
    double regular_us = 0, regular_tokens = 0;
    bool used = false;

    void reset() { *this = coder53_policy{}; }

    bool ready() {
        if (!pause) return true;
        --pause;
        return false;
    }
    int threshold() const { return losses ? 16 : 8; }
    void issue(int n) { offer = n; used = true; }

    // Observe only completed rounds. A truncated last round cannot inform
    // another decision in the same request. Never carry feedback across prompts.
    void record(int proposed, int accepted, int committed, int64_t us) {
        const int copy = offer;
        offer = 0;
        if (proposed < 1 || accepted < 0 || accepted > proposed ||
            committed != accepted + 1 || us <= 0) return;
        if (!copy) {
            if (proposed != 6) return;
            ++ordinary_rounds;
            regular_us = regular_us * 0.8 + double(us);
            regular_tokens = regular_tokens * 0.8 + committed;
            return;
        }
        if (copy != proposed) return;
        const bool poor = accepted <= 1 || accepted*2 < copy;
        // Leave a margin for power changes and timer noise.
        const bool slower = ordinary_rounds >= 3 && double(us) * regular_tokens >
            1.15 * regular_us * committed;
        if (!poor && !slower) {
            losses = 0;
            return;
        }
        losses = std::min(3, losses + 1);
        pause = losses == 1 ? 2 : losses == 2 ? 6 : 16;
    }
};
