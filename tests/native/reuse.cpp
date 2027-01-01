// Exercise the compiled reuse policy against a deterministic token stream.
#include "auto_policy.h"
#include "parallel.h"
#include "b390-policy.h"
#include "gpu_policy_v42.h"
#include "adaptive54.h"
#include <cstdio>
#include <list>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

using llama_token = int;
using llama_tokens = std::vector<llama_token>;
struct llama_context {};
struct llama_vocab {};
struct common_speculative_draft_params {
    llama_tokens * prompt;
    int id_last, pos0;
    llama_tokens * result;
    llama_tokens * result_q = nullptr;
    float temp = 0;
    int n_max = 6;
    bool allow_parallel_copy = false;
};
static llama_context * llama_get_model(llama_context * ctx) { return ctx; }
static llama_vocab * llama_model_get_vocab(llama_context *) { static llama_vocab v; return &v; }
static int llama_vocab_n_tokens(const llama_vocab *) { return 2000; }
static bool llama_vocab_is_control(const llama_vocab *, int id) { return id == 6; }
static bool llama_vocab_is_eog(const llama_vocab *, int id) { return id == 5; }
static std::string common_token_to_piece(const llama_vocab *, int id, bool) {
    switch (id) {
        case 1: return "\xef\xbc\x9a";
        case 2: return ":";
        case 3: return "\n";
        case 4: return "4";
        case 7: return "Desk";
        default: return id >= 1000 ? "f(x);\n" : "\xe6\xb1\x89";
    }
}
#define LOG_INF(...) ((void)0)
// Edit proposals are covered by edit.cpp. Reuse-only tests never retokenize.
static llama_tokens common_tokenize(const llama_vocab *,const std::string &,bool,bool) {
    throw std::runtime_error("unexpected retokenization");
}
#include "edit55.h"
#include "reuse_generated.h"
#undef LOG_INF

#define REQUIRE(test) do { if (!(test)) throw std::runtime_error(#test); } while (false)
using State = candidate::v52_code_state;
static void set_flag(const char * key, const char * value) {
#ifdef _WIN32
    REQUIRE(_putenv_s(key, value) == 0);
#else
    REQUIRE(setenv(key, value, 1) == 0);
#endif
}

static llama_tokens source(int count = 96) {
    llama_tokens src(count);
    for (int i = 0; i < count; ++i) src[i] = i+10;
    src[1] = 1;
    return src;
}

template<class Policy>
static int offer(Policy & state, const llama_tokens & generated, int pos, bool wide = true,
                 float temp = 0, bool reject = false) {
    REQUIRE(!generated.empty());
    auto history = state.source;
    history.insert(history.end(), generated.begin(), generated.end()-1);
    llama_tokens out, q;
    common_speculative_draft_params dp{&history, generated.back(), int(history.size()), &out};
    dp.temp = temp;
    if (reject) dp.result_q = &q;
    state.allow_wide = wide;
    llama_context ctx;
    const bool proposed = state.propose(dp,6,&ctx);
    REQUIRE(proposed == !out.empty());
    REQUIRE(out.empty() || out.size() == 6 || out.size() == 15);
    REQUIRE(dp.n_max == (out.size() == 15 ? 15 : 6));
    REQUIRE(state.pending == int(out.size()));
    REQUIRE(state.policy.offer == int(out.size()));
    REQUIRE(size_t(pos)+out.size() <= state.source.size());
    REQUIRE(std::equal(out.begin(),out.end(),state.source.begin()+pos));
    return int(out.size());
}

template<class Policy = State>
static int once(const llama_tokens & src, int n, bool wide = true, float temp = 0, bool reject = false) {
    Policy state;
    state.begin(src);
    return offer(state, llama_tokens(src.begin()+2,src.begin()+2+n), n+2,wide,temp,reject);
}

static void run(const std::string & name) {
    auto src = source();
    if (name == "parallel_profile") {
        REQUIRE(!b390::parallel_profile(1, "1"));
        REQUIRE(!b390::parallel_profile(2, nullptr));
        REQUIRE(!b390::parallel_profile(2, ""));
        REQUIRE(!b390::parallel_profile(4, "2"));
        REQUIRE(!b390::parallel_profile(2, "2extra"));
        REQUIRE(!b390::parallel_profile(3, "3"));
        REQUIRE(b390::parallel_profile(2, "2"));
        REQUIRE(b390::parallel_profile(4, "4"));
    } else if (name == "mixed_copy" || name == "mixed_short" || name == "mixed_miss" ||
               name == "mixed_denied" || name == "mixed_sample" || name == "mixed_reject") {
        if (name == "mixed_short") src[14+7] = 3;
        State state;
        state.begin(src);
        state.allow_wide = true;
        auto history = src;
        history.insert(history.end(),src.begin()+2,src.begin()+13);
        llama_tokens out,q;
        common_speculative_draft_params dp{&history,src[13],int(history.size()),&out};
        dp.n_max = 4;
        dp.allow_parallel_copy = name != "mixed_denied";
        if (name == "mixed_miss") dp.id_last = 1001;
        if (name == "mixed_sample") dp.temp = 0.25f;
        if (name == "mixed_reject") dp.result_q = &q;
        llama_context ctx;
        const int expected = name == "mixed_copy" ? 15 : name == "mixed_short" ? 6 : 0;
        REQUIRE(state.propose_for_batch(dp,4,&ctx) == (expected > 0));
        REQUIRE(int(out.size()) == expected);
        REQUIRE(dp.n_max == (expected ? expected : 4));
        REQUIRE(state.pending == expected && state.policy.offer == expected && q.empty());
        REQUIRE(std::equal(out.begin(),out.end(),src.begin()+14));
    } else if (name == "snapshot_boundary") {
        using b390::at_snapshot;
        REQUIRE(at_snapshot(9496, 7448, 9495, 9496, 7448, 9495));
        REQUIRE(!at_snapshot(9496, 7448, 9495, 9495, 7448, 9495));
        REQUIRE(!at_snapshot(9496, 7448, 9495, 9496, 7449, 9495));
        REQUIRE(!at_snapshot(9496, 7448, 9495, 9496, 7448, 9496));
        REQUIRE(!at_snapshot(9496, 7448, 9494, 9496, 7448, 9494));
        REQUIRE(!at_snapshot(9496, -1, 9495, 9496, -1, 9495));
        REQUIRE(!at_snapshot(0, -1, -1, 0, -1, -1));
    } else if (name == "queued_length") {
        for (int n : {1, 2, 3, 4, 8}) {
            for (bool replay : {false, true}) {
                for (int cached : {0, 1, 512, 4096, 16384, 32767, 32768}) {
                    for (int delta : {-1, 0, 1, 64}) {
                        const int length = cached + delta;
                        const bool repeat = n == 2 && replay && delta == 0;
                        const bool append = (n == 2 || n == 4) && delta > 0;
                        const bool valid = cached > 0 && length < 32768;
                        REQUIRE(b390::queued_length(n, cached, length, 32768, replay) ==
                                (valid && (append || repeat)));
                    }
                }
            }
        }
    } else if (name == "recent_prompt") {
        for (int64_t now : {4000000LL, 10000000000LL}) {
            REQUIRE(!b390::recent_prompt(512, -1, now));
            REQUIRE(!b390::recent_prompt(0, now, now));
            REQUIRE(!b390::recent_prompt(4096, now+1, now));
            REQUIRE(b390::recent_prompt(512, now, now));
            REQUIRE(b390::recent_prompt(4096, now-2000000, now));
            REQUIRE(!b390::recent_prompt(128, now-2000001, now));
        }
        for (int length : {0, 1, 64, 65, 512, 4096, 65536}) {
            for (int diff = -64; diff <= 128; ++diff) {
                REQUIRE(b390::short_append(length, length+diff) == (length > 0 && diff > 0 && diff <= 64));
            }
        }
    } else if (name == "short_window") {
        using b390::short_window;
        for (int history : {0, 511, 512, 513, 2023, 2024, 2041, 2042, 2043, 2048, 100000}) {
            for (int suffix = 0; suffix <= 26; ++suffix) {
                for (int budget : {-1, 0, 1, 2, 32, 64, 1024, 2048}) {
                    const bool fits = history >= 512 && suffix >= 5 && suffix <= 24 &&
                                      budget > 0 && history + suffix + budget <= 2048;
                    REQUIRE(short_window(2048, history, suffix, 24, budget) == fits);
                    REQUIRE(short_window(2048, history, suffix, 63, budget) == fits);
                    REQUIRE(short_window(2048, history, suffix, 10, budget) == (fits && suffix <= 10));
                    REQUIRE(!short_window(4096, history, suffix, 24, budget));
                    REQUIRE(!short_window(0, history, suffix, 24, budget));
                }
            }
        }
    } else if (name == "compact_tail") {
        using b390::compact_tail;
        REQUIRE(compact_tail(-1, -1, -1, 8192, 24, 0, 2048, 512));
        REQUIRE(compact_tail(-1, 8192, 100, 8192, 24, 488, 2048, 512));
        REQUIRE(compact_tail(-1, 8120, 100, 8192, 24, 512, 2048, 512));
        REQUIRE(!compact_tail(-1, 8120, 100, 8192, 24, 489, 2048, 512));
        REQUIRE(!compact_tail(-1, 8120, 100, 8192, 24, 1000, 1023, 512));
        REQUIRE(!compact_tail(-1, 8120, 100, 8192, 24, 1000, 1024, 0));
        REQUIRE(!compact_tail(-1, 8193, 100, 8192, 24, 0, 2048, 512));
        REQUIRE(!compact_tail(-1, 8120, 8193, 8192, 24, 0, 2048, 512));
        REQUIRE(!compact_tail(8193, 8000, 100, 8192, 24, 0, 2048, 512));
    } else if (name == "checkpoint_resume") {
        using b390::checkpoint_past;
        REQUIRE(checkpoint_past(2048, 9500, true, 9497, 7449, 9496) == 9497);
        REQUIRE(checkpoint_past(2048, 9497, true, 9497, 7449, 9496) == 9497);
        REQUIRE(checkpoint_past(2048, 9497, false, 9497, 7449, 9496) == 9496);
        REQUIRE(checkpoint_past(2048, 9496, true, 9497, 7449, 9496) == 9496);
        REQUIRE(checkpoint_past(2048, 9495, true, 9497, 7449, 9496) == 0);
        REQUIRE(checkpoint_past(2048, 1, false, 1, 0, 0) == 0);
        REQUIRE(checkpoint_past(2048, 1, true, 1, 0, 0) == 1);
    } else if (name == "checkpoint_coverage") {
        using b390::checkpoint_past;
        REQUIRE(checkpoint_past(2048, 9500, true, 9495, 7449, 9494) == 0);
        REQUIRE(checkpoint_past(2048, 9500, true, 9495, 7448, 9494) == 9495);
        REQUIRE(checkpoint_past(2048, 9500, true, 9497, 7449, 9495) == 0);
        REQUIRE(checkpoint_past(2048, 9500, true, 9497, -1, 9496) == 0);
        REQUIRE(checkpoint_past(2048, 9500, true, 9497, 9497, 9496) == 0);
        REQUIRE(checkpoint_past(2048, 3, true, INT64_MAX, 0, 2) == 0);
        REQUIRE(checkpoint_past(2048, 0, true, 0, 0, -1) == 0);
        REQUIRE(checkpoint_past(0, 3, true, 3, 0, 2) == 0);
        REQUIRE(checkpoint_past(4096, 3, true, 3, 0, 2) == 0);
    } else if (name == "checkpoint_cycles") {
        int saved = 9497;
        for (int i = 0; i < 256; ++i) {
            const int prefix = i % 2 == 0 ? 9500 : 9497;
            saved = b390::checkpoint_past(2048, prefix, true, saved, 7449, saved - 1);
            REQUIRE(saved == 9497);
        }
    } else if (name == "full_window") {
        REQUIRE(b390::full_window(2048, 1535, 0, 1534));
        REQUIRE(b390::full_window(2048, 2048, 0, 2047));
        REQUIRE(!b390::full_window(2048, 2049, 0, 2048));
        REQUIRE(!b390::full_window(2048, 80, 1, 79));
        REQUIRE(!b390::full_window(2048, 80, 0, 78));
        REQUIRE(!b390::full_window(2048, 80, 0, 81));
        REQUIRE(!b390::full_window(2048, 0, 0, -1));
        REQUIRE(!b390::full_window(0, 12, 0, 11));
        REQUIRE(!b390::full_window(4096, 12, 0, 11));
    } else if (name == "donor_split") {
        REQUIRE(b390::donor_split(9656, 9656, 9676) == 9655);
        REQUIRE(b390::donor_split(9656, 9676, 9656) == 9655);
        REQUIRE(b390::donor_split(9656, 9656, 9656) == 9655);
        REQUIRE(b390::donor_split(9630, 9656, 9676) == 9630);
        REQUIRE(b390::donor_split(0, 0, 7) == 0);
        REQUIRE(b390::donor_split(1, 25, 1) == 0);
        REQUIRE(b390::donor_split(1, 1, 25) == 0);
        REQUIRE(b390::donor_split(0, 9, 12) == 0);
    } else if (name == "donor_restore") {
        REQUIRE(b390::donor_past(0, 500) == 0);
        REQUIRE(b390::donor_past(9000, -1) == 9000);
        REQUIRE(b390::donor_past(9500, 9500) == 9499);
        REQUIRE(b390::donor_past(9501, 9497) == 9496);
        REQUIRE(b390::donor_past(9400, 9497) == 9400);
        REQUIRE(b390::donor_past(1, 1) == 0);
    } else if (name == "keep_system") {
        using b390::keep_system;
        REQUIRE(keep_system(1380, 512, 2308, 1380, 0, 1379));
        REQUIRE(keep_system(512, 512, 555, 512, 0, 511));
        REQUIRE(keep_system(3200, 512, 5500, 3200, 1153, 3199));
        REQUIRE(!keep_system(3200, 512, 5500, 3200, 1154, 3199));
        REQUIRE(!keep_system(1380, 512, 2308, 1380, 1, 1379));
        REQUIRE(!keep_system(1380, 512, 2308, 1380, 0, 1378));
        REQUIRE(!keep_system(1380, 512, 1380, 1380, 0, 1379));
        REQUIRE(!keep_system(1380, 512, 2308, 1379, 0, 1378));
        REQUIRE(!keep_system(1380, 512, 2308, 1381, 0, 1380));
        REQUIRE(!keep_system(511, 512, 2308, 511, 0, 510));
        REQUIRE(!keep_system(1380, 0, 2308, 1380, 0, 1379));
        REQUIRE(!keep_system(-1, 512, 2308, 1380, 0, 1379));
    } else if (name == "checkpoint_coalesce") {
        struct point { int n_tokens, pos_min, pos_max; };
        const point early { 500, 0, 499 }, start { 1000, 0, 999 }, split { 1002, 0, 1001 };
        const point mid { 1032, 0, 1031 }, far { 1033, 0, 1032 };
        std::list<const point *> live { &early, &start, &split, &mid, &far };
        auto copy = live;
        b390::thin_checkpoints(copy, -1, -1);
        REQUIRE(copy == (std::list<const point *>{ &early, &start, &far }));
        REQUIRE(live.size() == 5);
        b390::thin_checkpoints(live, 1002, 1032);
        REQUIRE(live == (std::list<const point *>{ &early, &start, &split, &mid }));
        std::list<const point *> empty;
        b390::thin_checkpoints(empty, -1, -1);
        REQUIRE(empty.empty());
        const point older { 1001, 1, 1000 };
        // Restores can arrive out of order. Keep a wider SWA range.
        std::list<const point *> unordered { &split, &older };
        b390::thin_checkpoints(unordered, -1, -1);
        REQUIRE(unordered.size() == 2 && unordered.front() == &older);
    } else if (name == "sibling_cache") {
        REQUIRE(b390::sibling_suffix(9507, 9512, 9497));
        REQUIRE(b390::sibling_suffix(1088, 1024, 1024));
        REQUIRE(!b390::sibling_suffix(1089, 1024, 1024));
        REQUIRE(!b390::sibling_suffix(9507, 9512, 4));
        REQUIRE(!b390::sibling_suffix(250, 250, 240));
        REQUIRE(!b390::sibling_suffix(1050, 1070, 1055));
        REQUIRE(b390::sibling_checkpoint(9500, 8988, 512));
        REQUIRE(!b390::sibling_checkpoint(9500, 8987, 512));
        REQUIRE(!b390::sibling_checkpoint(9500, 9501, 512));
        REQUIRE(!b390::sibling_checkpoint(9500, 0, 512));
    } else if (name == "shared_feedback") {
        // Six proposals, 15 committed tokens in the window. The reported
        // duration depends on other live slots, acceptance does not.
        for (int concurrent = 0; concurrent < 64; ++concurrent) {
            for (int slow = 0; slow <= 1; ++slow) {
                b390::gpu_policy_v54 p;
                p.gpu = true;
                p.configure(false, 0, 0, 24576);
                REQUIRE(p.cap == 6);
                const int committed[] = {2, 4, 3, 1, 3, 2};
                for (int i = 0; i < 6; ++i) {
                    p.shared_verify = (concurrent & (1 << i)) != 0;
                    p.record(6, committed[i], slow ? 467000 : 418000);
                }
                REQUIRE(p.cap == (!slow || concurrent == 63 ? 6 : 4));
                REQUIRE(p.rounds == 0);
                p.configure(false, 0, 0, 24576);
                REQUIRE(!p.shared_window && !p.shared_verify);
                for (int i = 0; i < 6; ++i) {
                    p.shared_verify = true;
                    p.record(6, i == 0 ? 1 : 2, 60000);
                }
                REQUIRE(p.cap == 4);
            }
        }
        b390::gpu_policy_v54 p;
        p.gpu = true;
        p.configure(false, 0, 0, 512);
        for (int i = 0; i < 12; ++i) {
            p.shared_verify = i < 6;
            p.record(6, 2, 340000);
            if (i == 5) REQUIRE(p.cap == 6);
        }
        REQUIRE(p.cap == 4);
    } else if (name == "draft_tail") {
        for (int threshold : {0, 1, 2, 3, 4, 5, 6, 7}) {
            for (int left = 0; left <= 16; ++left) {
                const bool can = threshold >= 2 && threshold <= left && left <= 6;
                for (int total = -1; total <= 16; ++total) {
                    REQUIRE(!b390::can_pad_draft(threshold, total, left, left-1, 6, 9, 0, 0));
                    REQUIRE(!b390::can_pad_draft(threshold, total, left, left-1, 6, 9, 6, 0));
                    REQUIRE(b390::can_pad_draft(threshold, total, left, left-1, 6, 9, 6, 3) ==
                            (can && total >= 8 && left <= total-3));
                }
                REQUIRE(!b390::can_pad_draft(threshold, 32, left, left-1, 6, 8, 6, 3));
                REQUIRE(!b390::can_pad_draft(threshold, 32, left, left, 6, 9, 6, 3));
                REQUIRE(!b390::can_pad_draft(threshold, 32, left, left-1, 4, 9, 6, 3));
                REQUIRE(!b390::can_pad_draft(threshold, 32, left, left-1, 6, 9, 1, 2));
                REQUIRE(!b390::can_pad_draft(threshold, 32, left, left-1, 6, 9, -1, -1));
            }
        }
    } else if (name == "parallel_width") {
        b390::batch_width w;
        REQUIRE(w.select() == 0);
        w.add(30, 6);
        REQUIRE(w.select(15) == 6);
        w.add(12, 4);
        REQUIRE(w.select() == 4 && w.select(7) == 7 && w.select(15) == 12);
        w.add(2, 6);
        REQUIRE(w.select(6) == 2 && w.select() == 2);
        w.add(0, 6);
        REQUIRE(w.select() == 0);
        for (int i = 1; i <= 15; ++i) {
            for (int j = 1; j <= 15; ++j) {
                b390::batch_width a,b;
                a.add(i,6); a.add(j,6);
                b.add(j,6); b.add(i,6);
                REQUIRE(a.select() == b.select());
                REQUIRE(a.select() > 0 && a.select() <= i && a.select() <= j && a.select() <= 6);
            }
        }
    } else if (name == "multi_isolation") {
        std::vector<State> slots(4);
        for (size_t i = 0; i < slots.size(); ++i) {
            auto unique = src;
            for (size_t j = 2; j < unique.size(); ++j) unique[j] += int(100 * i);
            slots[i].begin(unique);
            REQUIRE(offer(slots[i], llama_tokens(unique.begin()+2, unique.begin()+10), 10) == 15);
        }
        slots[2].accept(8);
        slots[1].begin(src);
        REQUIRE(slots[0].pending == 15 && slots[3].pending == 15);
        REQUIRE(slots[2].previous55.verified == 8);
        REQUIRE(slots[0].source[10] != slots[3].source[10]);
        REQUIRE(!slots[1].pending && !slots[1].previous55.verified);
    } else if (name == "line_start") {
        for (int marker : {1,2,3}) {
            src[1] = marker;
            REQUIRE(once(src,8) == 15);
        }
        src[1] = 99;
        REQUIRE(once(src,8) == 0);
    } else if (name == "disabled") {
        set_flag("CODER_V55_REUSE","0");
        REQUIRE(once(src,8)==0);
        REQUIRE(once(src,10)==6);
        set_flag("CODER_V55_REUSE","1");
        set_flag("CODER_V54_REUSE_ZH","0");
        REQUIRE(once(src,12)==0);
    } else if (name == "seven_tokens") {
        REQUIRE(once(src,7)==0);
        set_flag("CODER_V52_MIN_MATCH","12");
        REQUIRE(once(src,8)==0);
    } else if (name == "numeric_probe" || name == "latin_probe") {
        src[11] = name=="numeric_probe" ? 4 : 7;
        REQUIRE(once(src,8)==0);
    } else if (name == "early_control") {
        src[11]=6;
        REQUIRE(once(src,8)==0);
    } else if (name == "early_break") {
        src[14+3]=3;
        REQUIRE(once(src,12)==0);
    } else if (name == "late_break") {
        src[14+7]=3;
        REQUIRE(once(src,12)==6);
    } else if (name == "long_reuse") {
        REQUIRE(once(src,12)==15);
    } else if (name == "sampled") {
        REQUIRE(once(src,12,true,0.3f)==0);
        REQUIRE(once(src,12,true,0,true)==0);
    } else if (name == "wide_denied") {
        REQUIRE(once(src,12,false)==0);
    } else if (name == "conflicting") {
        std::copy_n(src.begin()+2,12,src.begin()+42);
        REQUIRE(once(src,12)==0);
        std::copy_n(src.begin()+2,18,src.begin()+42);
        REQUIRE(once(src,12)==6);
    } else if (name == "tied_matches") {
        std::copy_n(src.begin()+2,23,src.begin()+42);
        REQUIRE(once(src,8)==0);
    } else if (name == "limited_suffix") {
        // Keep the 32-token minimum for the source distinct from the
        // requirement for 6/15 tokens after a valid matched span.
        REQUIRE(once(source(31),12)==0);
        REQUIRE(once(source(27+5),25)==0);
        REQUIRE(once(source(27+6),25)==6);
        REQUIRE(once(source(27+14),25)==6);
        REQUIRE(once(source(27+15),25)==15);
    } else if (name == "invalid_control") {
        for (int special : {-1,5,6,2000}) {
            src[14+8]=special;
            REQUIRE(once(src,12)==6);
            src[14+1]=special;
            REQUIRE(once(src,12)==0);
            src=source();
        }
    } else if (name == "code_path") {
        for (int & t : src) t+=1000;
        REQUIRE(once(src,8)==6);
        REQUIRE(once(src,12)==15);
    } else {
        State state;
        state.begin(src);
        llama_tokens generated(src.begin()+2,src.begin()+10);
        REQUIRE(offer(state,generated,10)==15);
        REQUIRE(!state.previous55.verified);
        const int accepted = name=="short_accept" ? 5 : 8;
        state.accept(accepted);
        state.policy.record(15,accepted,accepted+1,200000);
        REQUIRE(!state.pending55.out);
        if (name=="short_accept") {
            REQUIRE(!state.previous55.verified);
            REQUIRE(state.policy.pause==2);
        } else if (name=="recovery") {
            generated.insert(generated.end(),src.begin()+10,src.begin()+18);
            generated.push_back(999); // confirmed correction, absent from old text
            generated.insert(generated.end(),src.begin()+19,src.begin()+27);
            REQUIRE(offer(state,generated,27)==15);
        } else if (name=="stale_position") {
            REQUIRE(state.resume55(22,24));
            REQUIRE(!state.resume55(21,24));
            REQUIRE(!state.resume55(17,18));
            REQUIRE(!state.resume55(59,57));
        } else if (name=="backoff") {
            state.policy.issue(15);
            state.policy.record(15,4,5,200000);
            REQUIRE(state.policy.pause==2);
            for (int i=0;i<3;++i) REQUIRE(offer(state,generated,10)==0);
            REQUIRE(!state.policy.pause && state.policy.losses==1);
            REQUIRE(offer(state,llama_tokens(src.begin()+2,src.begin()+18),18)==15);
        } else if (name=="reset") {
            REQUIRE(state.previous55.verified==8);
            state.begin(src);
            REQUIRE(!state.previous55.verified && !state.pending55.out && !state.policy.used);
        } else {
            throw std::runtime_error("unknown test");
        }
    }
}

int main(int argc, char ** argv) {
    if (argc != 2) return 2;
    try { run(argv[1]); }
    catch (const std::exception & e) {
        std::fprintf(stderr,"%s: %s\n", argv[1],e.what());
        return 1;
    }
    return 0;
}
