#pragma once
// Included after b390-policy.h.
// Combines V3.8 gpu_policy (bucket 0 uses cap=6 -> fast N=7 verify kernel, never cap=15!)
// with optional CODER_V42_CAP / CODER_V42_INIT_CAP override for bucket >= 1 (8K+).
#include <cstdlib>
namespace b390 {
struct gpu_policy_v42 : policy {
    bool gpu = false;
    bool shared_verify = false, shared_window = false;
    static int env_cap() {
        static const int v = []() { const char *e = std::getenv("CODER_V42_CAP"); return e ? std::atoi(e) : 0; }();
        return v;
    }
    static int env_init_cap() {
        static const int v = []() { const char *e = std::getenv("CODER_V42_INIT_CAP"); return e ? std::atoi(e) : 0; }();
        return v;
    }
    int bucket_max_cap() const {
        if (bucket == 0) return 6;
        const int ec = env_cap();
        return ec > 0 ? ec : 6;
    }
    void begin(int depth) {
        policy::begin(depth);
        shared_verify = shared_window = false;
        if (gpu) {
            const int mc = bucket_max_cap();
            const int ic = (bucket >= 1 && env_init_cap() > 0) ? env_init_cap() : mc;
            cap = std::min(mc, ic);
        }
    }
    int choose(int depth, int limit) {
        if (!gpu) return policy::choose(depth, limit);
        if (band(depth) != bucket) begin(depth);
        if (limit < 4 || !cap) return 0;
        const int eff = std::min(cap, bucket_max_cap());
        if (eff <= 4) return std::min(eff, 4);
        if (eff <= 6) return limit >= 6 ? 6 : 4;
        return std::min(eff, limit);
    }
    void record(int selected, int committed, int64_t us) {
        if (!gpu) return policy::record(selected, committed, us);
        if (selected != cap || committed <= 0 || us <= 0) return;
        if (!cap) return policy::record(selected, committed, us);
        shared_window = shared_verify && (rounds == 0 || shared_window);
        ++rounds;
        elapsed += us;
        tokens += committed;
        // Avoid reacting to the first cold pipeline compilation alone.
        if (rounds < 6) return;
        const double unit = double(elapsed) / tokens;
        const int mc = bucket_max_cap();
        if (cap >= 6) {
            // A busy batch includes the time spent on the other slots.
            // Do not compare six fully shared rounds against a private
            // one-token latency. Still shrink on poor acceptance.
            const bool shared_six = shared_window && cap == 6;
            if (tokens < 2 * rounds || (!shared_six && unit > 1.05 * baseline())) cap = 4;
            losses = 0;
        } else {
            losses = unit > 1.05 * baseline() ? losses + 1 : 0;
            if (losses >= 2) {
                cap = 0;
                losses = 0;
            } else if (mc >= 6 && tokens >= 3 * rounds && unit < 0.8 * baseline()) {
                cap = std::min(6, mc);
                pause = 4;
            }
        }
        reset_window();
    }
};
} // namespace b390
