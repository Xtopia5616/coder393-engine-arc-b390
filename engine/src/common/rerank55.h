#pragma once
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstdio>
#include <string>
#include <algorithm>

// Local to a single DFlash2 instance. The previous forecast is valid for
// exactly one next position and only after the target confirmed the anchor.
struct forecast55 {
    static constexpr int K = 16, D = 15, N = 6;
    using sample = std::array<float,D>;
    using weights = std::array<float,D>;
    struct frame {
        int id[K], pick, baseline;
        float score[K];
        sample x[K];
    };
    frame pending[N] = {};
    float lattice[N][272] = {};
    int next_id[K] = {};
    float prior[K] = {};
    int next_pos = -1, next_anchor = -1, pos = -1, count = 0;
    int origin = 0;
    bool active = false, use_prior = false;
    static float number(const char * key, float def, float lo, float hi) {
        const char * e = std::getenv(key);
        if (!e || !*e) return def;
        char * end;
        float f = std::strtof(e,&end);
        return !*end && f >= lo && f <= hi ? f : def;
    }
    static weights read(const char * key) {
        weights res = {};
        const char * e = std::getenv(key);
        if (!e) return res;
        for (int j = 0; j < D; ++j) {
            char * end;
            float f = std::strtof(e,&end);
            if (end==e || !(std::abs(f)<=8) || *end != (j+1<D ? ',' : 0)) return {};
            res[j] = f;
            e = end+1;
        }
        return res;
    }
    const weights primary = read("CODER_V55_FIRST"), later = read("CODER_V55_LATER");
    const bool first_only = std::all_of(later.begin(), later.end(), [](float v) { return v==0; });
    const float gain = number("CODER_V55_GAIN",0,0,4);
    const float cut = number("CODER_V55_CUT",0,0,1);
    const float margin = number("CODER_V55_MARGIN",1,0,4);
    const bool han_guard = number("CODER_V55_HAN",0,0,1)==1;
    const float temp = number("CODER_V55_TEMP",1,0.25f,3);
    const bool trace = std::getenv("CODER_V3_TRACE") != nullptr;
    const bool learn = trace && number("CODER_V55_FIT",0,0,1)==1;
    bool on() const { return gain>0 || cut>0 || learn; }
    float survival = 1;
    void reset() {
        active = use_prior = false;
        count = 0;
        next_pos = pos = -1;
        origin = 0;
    }
    void discard() { count = 0; active = false; }
    static bool han(const std::string & text) {
        for (size_t i = 0; i+2 < text.size(); ++i) {
            unsigned char c = text[i], b = text[i+1];
            if (c>=0xe4 && c<=0xe9 && (c>0xe4 || b>=0xb8) &&
                (b & 192)==128 && (text[i+2] & 192)==128) return true;
        }
        return false;
    }
    static bool term(const std::string & text) {
        if (text.size()<6 || text.size()%3) return false;
        for (size_t p=0;p<text.size();p+=3) {
            const unsigned char a=text[p], b=text[p+1], c=text[p+2];
            if (a<0xe4 || a>0xe9 || (a==0xe4 && b<0xb8) || (b&192)!=128 || (c&192)!=128) return false;
        }
        return true;
    }
    void begin(const llama_vocab * vocab, const llama_tokens & h, int anchor, int n,
               const float * data, int stride) {
        if (!on() || !vocab || n<2 || n>N || h.size()>=8192 || stride<272) return;
        if (anchor<0 || anchor>=llama_vocab_n_tokens(vocab) || llama_vocab_is_control(vocab,anchor) ||
            llama_vocab_is_eog(vocab,anchor)) return;
        // Disable the overlay on code, non-Han text and special terminators.
        int hits=0, ops=0;
        for (int j=int(h.size())-1; j>=std::max(0,int(h.size())-64); --j) {
            if (h[j]<0 || h[j]>=llama_vocab_n_tokens(vocab)) return;
            const auto s = common_token_to_piece(vocab,h[j],false);
            hits += han(s);
            for (char c:s) {
                if (c==96) return;
                ops += c=='=' || c=='{' || c=='}' || c=='(' || c==')' || c==';';
            }
        }
        if (hits<4 || ops>=5) return;
        pos = int(h.size());
        use_prior = pos==next_pos && anchor==next_anchor;
        next_pos=-1;
        active=true;
        survival=1;
        for (int i=0;i<n;++i) {
            std::copy_n(data+(i+1)*stride,272,lattice[i]);
            for (int j=0;j<K;++j) if (!(lattice[i][j]>=0 && lattice[i][j]<llama_vocab_n_tokens(vocab))) {
                active=false;
                return;
            }
        }
    }

    // Relative mass of each candidate's best successor and concentration of
    // that conditional distribution capture information not in its own logit.
    int choose(const llama_vocab * vocab, const llama_tokens & h, int anchor,
               const llama_tokens & path, int i, int n, const float * row,
               const float * scores, int base) {
        const auto & w = i==1 ? primary : later;
        auto & f = pending[i-1];
        if (i>1 && first_only && cut==0 && !learn) {
            for (int j=0;j<K;++j) f.id[j]=int(row[j]);
            f.pick=f.baseline=base;
            count=i;
            return base;
        }
        const int last = path.empty() ? anchor : path.back();
        const float peak = *std::max_element(scores,scores+K);
        if (!std::isfinite(peak)) { active=false; count=0; return base; }
        int pick=base;
        float best=-1e30f, norm=0;
        float corrected[K];
        const float future_hi=i<n ? *std::max_element(lattice[i]+K,lattice[i]+272) : 0;
        for (int j=0;j<K;++j) {
            int id = f.id[j] = int(row[j]);
            if (id<0 || id>=llama_vocab_n_tokens(vocab) || !std::isfinite(scores[j])) {
                active=false; count=0; return base;
            }
            const auto piece = common_token_to_piece(vocab,id,false);
            int freq=0, recent=0, pair=0, depth=0, prompt=0;
            for (int p=pos-1;p>=std::max(0,pos-384);--p) {
                if (h[p]!=id) continue;
                ++freq;
                recent += (pos-p<=16);
                prompt += (p<origin);
                if (p>0 && h[p-1]==last) {
                    ++pair;
                    int len=1;
                    while (len<6 && p>len) {
                        const int q=pos+int(path.size())-len;
                        int t=q<pos ? h[q] : q==pos ? anchor : path[q-pos-1];
                        if (h[p-1-len]!=t) break;
                        ++len;
                    }
                    depth=std::max(depth,len);
                }
            }
            float old=-5, covered=0;
            if (use_prior && i==1) for (int k=0;k<K;++k) {
                if (next_id[k]==id) {old=std::max(-5.0f,prior[k]);covered=1;break;}
            }
            float focus=0, future=0;
            if (i<n) {
                const float * z=lattice[i]+K+j*K;
                const float hi=*std::max_element(z,z+K);
                float mass=0;
                for (int k=0;k<K;++k) mass+=std::exp(z[k]-hi);
                focus=1.0f/mass;
                future=hi-future_hi;
            }
            const bool cn=han(piece);
            const float len=float(std::min<size_t>(piece.size(),12))/3;
            auto & x=f.x[j];
            f.score[j]=scores[j]-peak;
            x={float(cn),float(cn && piece.size()>=6),len,float(id>=32768),
               float(last==id),std::log1p(float(freq)),float(recent>0),float(prompt>0),
               float(pair>0),float(depth),covered,old,focus,std::max(-6.0f,future),
               float(piece=="\xef\xbc\x8c" || piece=="\xe3\x80\x82" || piece=="\xe3\x80\x81" ||
                     piece=="\xef\xbc\x81" || piece=="\xef\xbc\x9f")};
            float delta=0;
            for (int k=0;k<D;++k) delta+=w[k]*x[k];
            corrected[j]=f.score[j]+gain*delta;
        }
        const bool locked = f.score[base]<-0.00001f || llama_vocab_is_control(vocab,f.id[base]) ||
                            llama_vocab_is_eog(vocab,f.id[base]);
        for (int j=0;j<K;++j) {
            if (corrected[j]>best && f.score[j]>=-margin && !llama_vocab_is_control(vocab,f.id[j]) &&
                !llama_vocab_is_eog(vocab,f.id[j])) { best=corrected[j];pick=j; }
        }
        if (!(gain>0) || locked || best<=corrected[base]+0.00001f) pick=base;
        // A frequent local continuation can just be a duplicate phrase.
        // Keep both punctuation and the original tokenization of short words
        // unless the proposed Chinese term is fresh and has multiple Han.
        if (han_guard && pick!=base &&
            (!f.x[base][0] || !f.x[pick][1] || f.x[pick][6] || last==f.id[pick] ||
             !term(common_token_to_piece(vocab,f.id[pick],false)))) pick=base;
        f.pick=pick;
        f.baseline=base;
        if (cut>0) {
            for (int j=0;j<K;++j) norm+=std::exp((corrected[j]-corrected[pick])/temp);
            survival/=norm;
        }
        count=i;
        return pick;
    }
    bool trim(int i, int minimum) const {
        return active && cut>0 && i>minimum && (i==3 || i==5) && survival<cut;
    }
    void observe(llama_context * ctx,const std::vector<int32_t> & batch,
                 const std::vector<llama_token> & ids) {
        if (!active || !count || ids.empty()) return;
        active=false;
        // Padding can shrink the submitted draft at the output boundary.
        // The last batch position predicts the bonus token, never a proposal.
        count=std::min(count,std::max(0,int(batch.size())-1));
        const int accepted=int(ids.size())-1;
        for (int i=0;i<count && i<=accepted;++i) {
            auto & f=pending[i];
            int target=-1;
            for (int j=0;j<K;++j) if (f.id[j]==ids[i]) target=j;
            if (trace && f.pick!=f.baseline) {
                LOG_INF("v55-rank step=%d old=%d new=%d gap=%.4f\n",i+1,
                    int(f.baseline==target),int(f.pick==target),-f.score[f.pick]);
            }
            if (learn && i<int(batch.size())) {
                const auto * logits=llama_get_logits_ith(ctx,batch[i]);
                if (!logits) continue;
                std::string line;
                char buf[64];
                for (int j=0;j<K;++j) {
                    std::snprintf(buf,sizeof(buf)," %.5g %.5g",f.score[j],logits[f.id[j]]);
                    line+=buf;
                    for (float x:f.x[j]) {
                        std::snprintf(buf,sizeof(buf)," %.5g",x);
                        line+=buf;
                    }
                }
                LOG_INF("v55-fit %d %d %d%s\n",i+1,target,f.baseline,line.c_str());
            }
        }
        if (accepted+1<count) {
            auto & f=pending[accepted];
            for (int j=0;j<K;++j) if (f.id[j]==ids.back()) {
                const float * z=lattice[accepted+1]+K*(j+1);
                const float hi=*std::max_element(z,z+K);
                for (int k=0;k<K;++k) {
                    next_id[k]=int(lattice[accepted+1][k]);
                    prior[k]=z[k]-hi;
                }
                next_pos=pos+int(ids.size());
                next_anchor=ids.back();
                break;
            }
        }
        count=0;
    }
};
