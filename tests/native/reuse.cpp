// Exercise the compiled reuse policy against a deterministic token stream.
#include "auto_policy.h"
#include <cstdio>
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
    if (name == "line_start") {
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
