// Exercise the production forecast with deterministic 16-way lattice rows.
// Only llama vocabulary, logits lookup and logging are fixtures.
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#define REQUIRE(x) do { if (!(x)) throw std::runtime_error(#x); } while (false)
using llama_token = int32_t;
using llama_tokens = std::vector<llama_token>;
struct llama_vocab {};
static constexpr int vocab_size = 256;
static int llama_vocab_n_tokens(const llama_vocab *) { return vocab_size; }
static bool llama_vocab_is_control(const llama_vocab *, int id) { return id == 0; }
static bool llama_vocab_is_eog(const llama_vocab *, int id) { return id == 1; }
static std::string common_token_to_piece(const llama_vocab *, int id, bool) {
    REQUIRE(id >= 0 && id < vocab_size);
    if (id==7) return "\xe4\xb8\xad\xe6\x96\x87";
    if (id==8) return "\xe4\xb8\xad" "abc";
    if (id < 2) return "";
    if (id == 2 || id % 16 == 1) return "\xe6\xb1\x89";
    if (id == 4) return "\x60";
    if (id == 5) return "(){}";
    if (id == 6) return "=";
    return "a";
}
struct llama_context {
    std::array<float, vocab_size> logits = {};
    std::vector<int32_t> reads;
};
static const float * llama_get_logits_ith(llama_context * ctx, int32_t row) {
    REQUIRE(ctx);
    ctx->reads.push_back(row);
    return ctx->logits.data();
}
#define LOG_INF(...) ((void)0)
#include "rerank55.h"
#undef LOG_INF

static void setting(const char * key, const char * value) {
#ifdef _WIN32
    REQUIRE(_putenv_s(key, value) == 0);
#else
    REQUIRE(setenv(key, value, 1) == 0);
#endif
}
static constexpr auto han_weight = "1,0,0,0,0,0,0,0,0,0,0,0,0,0,0";
static constexpr auto prior_weight = "0,0,0,0,0,0,0,0,0,0,0,1,0,0,0";
static void configure() {
    setting("CODER_V55_FIRST", han_weight);
    setting("CODER_V55_LATER", "");
    setting("CODER_V55_GAIN", "1");
    setting("CODER_V55_MARGIN", "1");
    setting("CODER_V55_CUT", "0");
    setting("CODER_V55_TEMP", "1");
    setting("CODER_V3_TRACE", "1");
    setting("CODER_V55_FIT", "0");
    setting("CODER_V55_HAN", "0");
}

struct Fixture {
    static constexpr int stride = 280;
    forecast55 state;
    llama_vocab vocab;
    llama_context ctx;
    llama_tokens history = {2,2,2,2}, path;
    int anchor = 3;
    std::array<float, 7*stride> data = {};
    std::array<float, 16> scores = {};
    Fixture() {
        scores.fill(-3);
        scores[0] = 0;
        scores[1] = -0.25f;
        for (int i=1;i<=6;++i)
            for (int j=0;j<16;++j) row(i)[j]=float(i*16+j);
    }
    float * row(int i) { return data.data()+stride*i; }
    bool begin(int n=6) {
        state.discard(); // Called at each draft attempt in the server.
        path.clear();
        state.begin(&vocab,history,anchor,n,data.data(),stride);
        return state.active;
    }
    int step(int base=0) {
        REQUIRE(state.active);
        const int i=int(path.size())+1;
        REQUIRE(i<=6);
        const int pick=state.choose(&vocab,history,anchor,path,i,6,row(i),scores.data(),base);
        path.push_back(int(row(i)[pick]));
        return pick;
    }
    // First proposal is accepted. The correction at step 2 was candidate 4.
    // Its successor distribution puts all useful mass on candidate 3.
    void correct() {
        row(3)[16+4*16+3] = 8;
        REQUIRE(begin());
        REQUIRE(step()==0);
        REQUIRE(step()==0);
        REQUIRE(step()==0);
        state.observe(&ctx,{0,1,2,3},{16,36});
        REQUIRE(!state.active && state.count==0);
        REQUIRE(state.next_pos==6 && state.next_anchor==36);
        REQUIRE(state.next_id[3]==51 && state.prior[3]==0 && state.prior[0]==-8);
        history.push_back(anchor);
        history.push_back(16);
        anchor=36;
        // Next round changes row order. A hit must be matched by token ID.
        row(1)[0]=48;
        row(1)[1]=51;
    }
};

static void run(const std::string & test) {
    configure();
    if (test=="disabled") {
        setting("CODER_V55_GAIN","0");
        Fixture f;
        REQUIRE(!f.state.on() && !f.begin());
    } else if (test=="fresh_term") {
        setting("CODER_V55_HAN","1");
        setting("CODER_V55_FIRST","0,1,0,0,0,0,0,0,0,0,0,0,0,0,0");
        Fixture f;
        f.row(1)[0]=2;
        f.row(1)[1]=7;
        REQUIRE(f.begin() && f.step()==1);
        f.history.push_back(7);
        REQUIRE(f.begin() && f.step()==0);
        f.history.pop_back();
        f.row(1)[1]=8;
        REQUIRE(f.begin() && f.step()==0);
        f.row(1)[1]=7;
        f.row(1)[0]=3;
        REQUIRE(f.begin() && f.step()==0);
    } else if (test=="config_limits") {
        setting("CODER_V55_GAIN","4.1");
        setting("CODER_V55_MARGIN","-1");
        setting("CODER_V55_CUT","1.1");
        setting("CODER_V55_TEMP","0.249");
        setting("CODER_V55_FIRST","9,0,0,0,0,0,0,0,0,0,0,0,0,0,0");
        setting("CODER_V55_LATER","1,2");
        forecast55 m;
        REQUIRE(m.gain==0 && m.margin==1 && m.cut==0 && m.temp==1);
        REQUIRE(m.primary==forecast55::weights{} && m.first_only);
        setting("CODER_V55_GAIN","4");
        setting("CODER_V55_TEMP","0.25");
        setting("CODER_V55_CUT","1");
        forecast55 valid;
        REQUIRE(valid.gain==4 && valid.temp==0.25f && valid.cut==1);
    } else if (test=="shape_limits") {
        Fixture f;
        REQUIRE(!f.begin(1) && f.begin(2) && f.begin(6) && !f.begin(7));
        f.state.begin(&f.vocab,f.history,3,6,f.data.data(),271);
        REQUIRE(!f.state.active);
        f.state.begin(nullptr,f.history,3,6,f.data.data(),280);
        REQUIRE(!f.state.active);
        f.history.assign(8191,2);
        REQUIRE(f.begin());
        REQUIRE(f.state.lattice[5][15]==111);
        f.history.push_back(2);
        REQUIRE(!f.begin());
    } else if (test=="invalid_ids") {
        Fixture f;
        for (int id : {-1,vocab_size}) {
            f.anchor=id;
            REQUIRE(!f.begin());
            f.anchor=3;
            f.history.push_back(id);
            REQUIRE(!f.begin());
            f.history.pop_back();
            f.row(6)[15]=float(id);
            REQUIRE(!f.begin());
            f.row(6)[15]=111;
        }
        f.row(3)[4]=std::numeric_limits<float>::quiet_NaN();
        REQUIRE(!f.begin());
    } else if (test=="language") {
        Fixture f;
        REQUIRE(f.begin());
        f.history.insert(f.history.end(),60,3);
        REQUIRE(f.begin());
        f.history.push_back(3);
        REQUIRE(!f.begin());
        f.history.assign(64,3);
        REQUIRE(!f.begin());
    } else if (test=="code") {
        Fixture f;
        f.history.push_back(4);
        REQUIRE(!f.begin());
        f.history.back()=5;
        REQUIRE(f.begin());
        f.history.push_back(6);
        REQUIRE(!f.begin());
    } else if (test=="special") {
        // A shorter piece gets a boost, so the empty special token would win.
        setting("CODER_V55_FIRST","0,0,-3,0,0,0,0,0,0,0,0,0,0,0,0");
        for (int id : {0,1}) {
            Fixture f;
            f.anchor=id;
            REQUIRE(!f.begin());
            f.anchor=3;
            f.row(1)[1]=float(id);
            REQUIRE(f.begin() && f.step()==0);
            setting("CODER_V55_FIRST",han_weight);
            Fixture g;
            g.row(1)[0]=float(id);
            REQUIRE(g.begin() && g.step()==0);
            setting("CODER_V55_FIRST","0,0,-3,0,0,0,0,0,0,0,0,0,0,0,0");
        }
    } else if (test=="first_only" || test=="later") {
        const bool later=test=="later";
        if (later) setting("CODER_V55_LATER",han_weight);
        Fixture f;
        REQUIRE(f.state.first_only==!later && f.begin());
        REQUIRE(f.step()==1);
        for (int i=2;i<=6;++i) {
            REQUIRE(f.step()==(later ? 1 : 0));
            REQUIRE(f.state.pending[i-1].baseline==0);
            REQUIRE(f.state.pending[i-1].id[1]==i*16+1);
            REQUIRE(f.state.count==i);
        }
    } else if (test=="margin") {
        setting("CODER_V55_MARGIN","0.25");
        Fixture f;
        REQUIRE(f.begin() && f.step()==1);
        f.scores[1]=-0.251f;
        REQUIRE(f.begin() && f.step()==0);
        REQUIRE(f.begin() && f.step(2)==2); // Previous policy locked a non-argmax.
    } else if (test=="nonfinite") {
        Fixture f;
        for (float bad : {std::numeric_limits<float>::infinity(),
                          std::numeric_limits<float>::quiet_NaN()}) {
            f.scores[2]=bad;
            REQUIRE(f.begin() && f.step()==0);
            REQUIRE(!f.state.active && f.state.count==0);
        }
    } else if (test=="prior" || test=="stale_prior" || test=="reset") {
        setting("CODER_V55_FIRST",prior_weight);
        Fixture f;
        f.correct();
        if (test=="prior") {
            REQUIRE(f.begin() && f.state.use_prior && f.step()==1);
            REQUIRE(f.state.pending[0].x[1][10]==1);
            REQUIRE(f.begin() && !f.state.use_prior && f.step()==0);
        } else if (test=="stale_prior") {
            ++f.anchor;
            REQUIRE(f.begin() && !f.state.use_prior && f.step()==0);
            Fixture g;
            g.correct();
            g.history.push_back(2);
            REQUIRE(g.begin() && !g.state.use_prior && g.step()==0);
        } else {
            f.state.origin=4;
            f.state.reset();
            REQUIRE(!f.state.active && !f.state.use_prior && f.state.origin==0);
            REQUIRE(f.state.pos==-1 && f.state.next_pos==-1 && f.state.count==0);
            REQUIRE(f.begin() && !f.state.use_prior && f.step()==0);
        }
    } else if (test=="discard") {
        Fixture f;
        REQUIRE(f.begin() && f.step()==1 && f.step()==0);
        f.state.discard();
        f.state.observe(&f.ctx,{0,1,2},{17});
        REQUIRE(!f.state.active && f.state.count==0 && f.state.next_pos==-1);
    } else if (test=="trim") {
        setting("CODER_V55_GAIN","0");
        setting("CODER_V55_CUT","0.5");
        Fixture f;
        f.scores.fill(0);
        REQUIRE(f.begin());
        for (int i=1;i<=6;++i) {
            REQUIRE(f.step()==0);
            REQUIRE(f.state.survival==std::ldexp(1.0f,-4*i));
            REQUIRE(f.state.trim(i,0)==(i==3 || i==5));
            REQUIRE(!f.state.trim(i,i));
        }
        f.scores.fill(-100);
        f.scores[0]=0;
        REQUIRE(f.begin() && f.state.survival==1);
        for (int i=1;i<=6;++i) {
            REQUIRE(f.step()==0 && !f.state.trim(i,0));
        }
    } else if (test=="bonus" || test=="truncated_bonus" || test=="empty_batch") {
        setting("CODER_V55_FIT","1");
        Fixture f;
        REQUIRE(f.state.learn && f.begin());
        for (int i=0;i<4;++i) f.step();
        if (test=="bonus") {
            f.state.observe(&f.ctx,{7,9,11,13,15},{17,32,48,64,80});
            REQUIRE(f.ctx.reads==std::vector<int32_t>({7,9,11,13}));
        } else if (test=="truncated_bonus") {
            // Only one proposal was submitted. Bonus 36 must not be treated
            // as the second proposal even though it also occurs in row 2.
            f.state.observe(&f.ctx,{7,9},{17,36});
            REQUIRE(f.ctx.reads==std::vector<int32_t>({7}));
        } else {
            f.state.observe(&f.ctx,{},{17});
            REQUIRE(f.ctx.reads.empty());
        }
        REQUIRE(!f.state.active && f.state.count==0 && f.state.next_pos==-1);
    } else {
        throw std::runtime_error("unknown test");
    }
}
int main(int argc, char ** argv) {
    try {
        REQUIRE(argc==2);
        run(argv[1]);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr,"%s failed: %s\n",argv[1],e.what());
        return 1;
    }
}
