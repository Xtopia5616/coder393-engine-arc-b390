#pragma once

#include <algorithm>
#include <cstdint>

// Only for a single B390 slot with Q4_0 KV and a 16-position DFlash2 block.
namespace b390 {
inline int band(int depth) {
    return (depth >= 8192) + (depth >= 32768) + (depth >= 65536) + (depth >= 98304);
}

inline int prompt_chunk(int rows) {
    if (rows <= 8 || rows > 32) {
        return rows;
    }
    const int parts = (rows + 5) / 6;
    return (rows + parts - 1) / parts;
}

struct cost {
    double us = 0;
    double tokens = 0;

    void add(double time, double count) {
        us = us * 0.6 + time;
        tokens = tokens * 0.6 + count;
    }
    double per_token(double fallback) const {
        return tokens ? us / tokens : fallback;
    }
};

struct policy {
    // Keep measured single-step costs across requests. Draft success depends on the task.
    cost single[5] = {};
    cost short_draft;
    // Set once per request by the server. The control uses the original V3 path.
    bool use_v31 = true;
    bool profitable_long = false;
    bool deferred = false;

    int bucket = -1;
    int cap = 0;
    int losses = 0;
    int wins = 0;
    int pause = 4;
    int rounds = 0;
    int tokens = 0;
    int64_t elapsed = 0;

    void reset_window() {
        rounds = tokens = 0;
        elapsed = 0;
    }
    void begin(int depth) {
        profitable_long = deferred = false;
        bucket = band(depth);
        cap = bucket == 0 ? 15 : 4;
        wins = losses = 0;
        pause = 4;
        short_draft = {};
        reset_window();
    }
    int choose(int depth, int limit) {
        if (band(depth) != bucket) {
            begin(depth);
        }
        if (limit < 4) {
            return 0;
        }
        return limit < cap ? 4 : cap;
    }
    double baseline() const {
        // Initial estimates in microseconds from verify-study, replaced by local samples.
        return single[bucket].per_token(bucket == 0 ? 152000 : 164000);
    }
    void record(int selected, int committed, int64_t us) {
        if (selected != cap || committed <= 0 || us <= 0) {
            return; // budget-limited tail
        }
        ++rounds;
        elapsed += us;
        tokens += committed;
        if (!cap) {
            if (rounds >= pause) {
                single[bucket].add(elapsed, tokens);
                pause = std::min(16, 2 * pause);
                cap = 4;
                reset_window();
            }
            return;
        }
        // Only grant one more sample at a fresh window after a fast shallow
        // 15-token window. All deeper bands and the initial probe retain V3.
        const double single_us = baseline();
        const bool expensive = cap > 4 && elapsed > 1.5 * tokens * single_us;
        const bool failed_retry = deferred && us > 1.05 * committed * single_us;
        const bool grace = use_v31 && bucket == 0 && cap == 15 && rounds == 1 &&
                           profitable_long && committed >= 2 && us < 3.0 * committed * single_us;
        deferred = expensive && grace;
        if (failed_retry || (expensive && !deferred)) {
            cap = 4;
            profitable_long = deferred = false;
            wins = losses = 0;
            reset_window();
            return;
        }
        if (rounds < 4) {
            return;
        }
        const double unit = double(elapsed) / tokens;
        const bool losing = unit > 1.05 * baseline();
        profitable_long = use_v31 && bucket == 0 && cap == 15 && unit < 0.80 * single_us;
        if (cap > 4) {
            if (losing || unit > 1.05 * short_draft.per_token(baseline())) {
                cap = 4;
                profitable_long = false;
            }
            wins = losses = 0;
        } else {
            short_draft.add(elapsed, tokens);
            losses = losing ? losses + 1 : 0;
            wins = unit < 0.80 * baseline() && tokens >= 4 * rounds ? wins + 1 : 0;
            if (!losing) {
                pause = 4;
            }
            if (losses >= 2) {
                cap = 0;
                losses = 0;
            } else if (wins >= 2) {
                cap = bucket == 0 ? 15 : 6;
                wins = 0;
            }
        }
        reset_window();
    }
};
} // namespace b390
