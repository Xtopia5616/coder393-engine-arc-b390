#pragma once
// Include after gpu_policy_v42.h. Only observe rounds completed by the target.
namespace b390 {
struct gpu_policy_v54 : gpu_policy_v42 {
    using base = gpu_policy_v42;
    int strategy = 0, block = 0, stay = 0;
    cost observed[2] = {};

    void configure(bool chinese, int mode, int width, int depth) {
        base::begin(depth);
        const bool use = chinese && gpu && bucket == 0;
        strategy = use && mode >= 1 && mode <= 3 ? mode : 0;
        block = use && width >= 5 && width <= 16 ? width : 0;
        observed[0] = observed[1] = {};
        stay = 0;
        if (strategy == 3) cap = 4;
    }
    int choose(int depth, int limit) {
        if (band(depth) != bucket) configure(false, 0, 0, depth);
        return base::choose(depth, limit);
    }
    void record(int selected, int committed, int64_t us) {
        if (!strategy || !cap) return base::record(selected, committed, us);
        if (strategy != 1 || selected != cap || committed <= 0 || us <= 0) return;
        elapsed += us;
        tokens += committed;
        if (++rounds < 8) return;
        const int cur = cap == 6;
        const double unit = double(elapsed) / tokens;
        observed[cur].add(elapsed, tokens);
        losses = unit > 1.02 * baseline() ? losses + 1 : 0;
        int next = cap;
        if (losses >= 2) {
            // Inherit single-token timing and bounded backoff from V5.3.
            next = 0;
            losses = 0;
        } else if (cur && tokens >= 2 * rounds && !losses) {
            pause = 4;
        } else if (!observed[1-cur].tokens || stay >= 3 ||
                   observed[cur].per_token(0) > 1.06 * observed[1-cur].per_token(0)) {
            next = cur ? 4 : 6;
        }
        stay = next == cap ? stay + 1 : 0;
        cap = next;
        reset_window();
    }
};
} // namespace b390
