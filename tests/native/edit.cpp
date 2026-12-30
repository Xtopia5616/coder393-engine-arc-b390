// Deterministic UTF-8 tokenizer with a few multi-character merges. Only
// vocabulary/tokenizer APIs are substituted. The proposal logic is edit55.h.
#include <algorithm>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#define REQUIRE(x) do { if (!(x)) throw std::runtime_error(#x); } while (false)
using llama_token=int;
using llama_tokens=std::vector<llama_token>;
struct llama_vocab {
    mutable std::vector<std::string> pieces={"<control>","<eog>"};
    mutable int encodes=0;
    bool corrupt=false;
    int token(const std::string & text) const {
        auto it=std::find(pieces.begin(),pieces.end(),text);
        if (it!=pieces.end()) return int(it-pieces.begin());
        pieces.push_back(text);
        return int(pieces.size())-1;
    }
};
static int llama_vocab_n_tokens(const llama_vocab * v) { return int(v->pieces.size()); }
static bool llama_vocab_is_control(const llama_vocab *, int t) { return t==0; }
static bool llama_vocab_is_eog(const llama_vocab *, int t) { return t==1; }
static std::string common_token_to_piece(const llama_vocab * v, int t, bool special) {
    REQUIRE(!special && t>=2);
    return v->pieces.at(t);
}
static llama_tokens common_tokenize(const llama_vocab * v,const std::string & s,bool bos,bool special) {
    REQUIRE(!bos && !special);
    ++v->encodes;
    llama_tokens result;
    for (size_t i=0;i<s.size();) {
        size_t n=1;
        while (i+n<s.size() && (s[i+n]&192)==128) ++n;
        for (std::string merge:{"春季","前新","青山","蓝天"}) {
            if (!s.compare(i,merge.size(),merge)) n=merge.size();
        }
        result.push_back(v->token(s.substr(i,n)));
        i+=n;
    }
    if (v->corrupt && !result.empty()) result.back()=v->token("损");
    return result;
}
#include "edit55.h"

static const std::string directive="请将“旧”改为“新”";
static const std::string suffix="夜色温柔微风轻拂树梢河水缓缓流向远方山谷静谧";
struct Fixture {
    llama_vocab vocab;
    llama_tokens source, candidate;
    size_t next;
    llama_tokens encode(const std::string & s) { return common_tokenize(&vocab,s,false,false); }
    Fixture(const std::string & body, const std::string & header=directive,
            const std::string & gap="\n",const std::string & lead="晴朗的天空飘着几朵白云") {
        source=encode(header+gap+lead);
        next=source.size();
        auto tail=encode(body);
        REQUIRE(tail.size()>=15);
        source.insert(source.end(),tail.begin(),tail.end());
        candidate.assign(tail.begin(),tail.begin()+15);
    }
    void check(const std::string & want="") {
        auto original=source, before=candidate;
        const int encodes=vocab.encodes;
        const bool changed=edit55::apply(&vocab,source,next,candidate);
        REQUIRE(source==original);
        REQUIRE(changed==!want.empty());
        if (changed) {
            REQUIRE(vocab.encodes==encodes+1);
            auto expected=encode(want);
            REQUIRE(expected.size()>=15);
            expected.resize(15);
            REQUIRE(candidate==expected);
        } else REQUIRE(candidate==before);
    }
};

static void run(const std::string & name) {
    const std::string body="路边旧店"+suffix, result="路边新店"+suffix;
    if (name=="chinese") Fixture(body).check(result);
    else if (name=="ascii") {
        Fixture("牌子abc旁"+suffix,"把 'abc' 替换成 'def'","。原文：").check("牌子def旁"+suffix);
        Fixture("牌子zabc旁"+suffix,"把 'abc' 替换成 'def'").check();
        Fixture("牌子abcx旁"+suffix,"把 'abc' 替换成 'def'").check();
    } else if (name=="mixed") {
        Fixture(body,"请把‘旧’改成\"新\"","。正文:").check(result);
    } else if (name=="multiple") {
        Fixture(body,"请将「店」换成「铺」，另将“旧”改为“新”").check("路边新铺"+suffix);
    } else if (name=="shorter") {
        Fixture(body,"把“路边旧店”替换为“桥”").check("桥"+suffix);
    } else if (name=="longer") {
        Fixture(body,"请将“旧”改为“崭新宽敞的”").check("路边崭新宽敞的店"+suffix);
    } else if (name=="subword") {
        Fixture("路边春季"+suffix,"把“季”改成“天”").check("路边春天"+suffix);
    } else if (name=="boundary") {
        Fixture("旧店"+suffix,directive,"\n","晴朗的天空飘着几朵白云前").check();
    } else if (name=="chat") {
        Fixture f(body,"user\n"+directive);
        f.source.insert(f.source.begin(),0);
        ++f.next;
        f.source.insert(f.source.end(),{1,f.vocab.token("\n"),0,f.vocab.token("assistant\n")});
        f.check(result);
    } else if (name=="unchanged") {
        Fixture(suffix+"旧").check();
        Fixture(body,"请将“旧”改为“旧”").check();
        Fixture(body,"请改写下文").check();
    } else if (name=="conflict") {
        Fixture(body,"请将“旧”改为“新”，把“旧”换成“老”").check();
        Fixture(body,"将“旧”改为“新”，再将“新”改为“老”").check();
        Fixture(body,"将“旧”改为“新”\n把“旧”改为“老”").check();
    } else if (name=="overlap") {
        Fixture(body,"请将“边旧”改为“新”，还要将“旧店”改为“老”").check();
    } else if (name=="repeated") {
        Fixture("旧街旧店"+suffix).check();
    } else if (name=="negative") {
        Fixture(body,"不要把“旧”换成“新”").check();
        Fixture(body,"示例：“旧”换成“新”").check();
    } else if (name=="incomplete") {
        Fixture(body,"请将“旧”改为“新").check();
        Fixture(body,"请将“旧”改为“”").check();
        Fixture(body,"请将“旧”改为“新\n字”").check();
    } else if (name=="code") {
        Fixture("路边旧店{}"+suffix).check();
        Fixture(body,"请修改代码，把“旧”改为“新”").check();
        Fixture(body,"请将“旧”改为“a=b”").check();
    } else if (name=="english") {
        Fixture("text abc text more English here","把'abc'换为'def'").check();
        Fixture(body,"Change '旧' to '新'").check();
    } else if (name=="newline") {
        Fixture("路边旧店\n"+suffix).check();
    } else if (name=="control") {
        for (int special:{0,1,-1,99999}) {
            Fixture f(body);
            f.source[f.next+12]=f.candidate[12]=special;
            f.check();
        }
    } else if (name=="history") {
        Fixture f(body);
        f.source.insert(f.source.end(),{1,0,f.vocab.token("user\n"),f.vocab.token("续写")});
        f.check();
        Fixture(body,"assistant\n"+directive).check();
        Fixture(body,"system\n"+directive).check();
    } else if (name=="wrong_slice") {
        Fixture f(body);
        ++f.candidate[0];
        f.check();
        f.candidate.pop_back();
        f.check();
    } else if (name=="short_tail") {
        Fixture f(body,"请将“路边旧店”换成“门”");
        f.source.resize(f.next+17);
        f.check();
    } else if (name=="invalid") {
        Fixture f(body);
        auto before=f.candidate;
        REQUIRE(!edit55::apply(nullptr,f.source,f.next,f.candidate));
        REQUIRE(!edit55::apply(&f.vocab,f.source,size_t(-1),f.candidate));
        REQUIRE(f.candidate==before);
    } else if (name=="split_token") {
        Fixture f(body);
        f.vocab.corrupt=true;
        f.check();
    } else throw std::runtime_error("unknown edit test");
}
int main(int argc,char ** argv) {
    try {
        REQUIRE(argc==2);
        run(argv[1]);
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr,"%s failed: %s\n",argv[1],e.what());
        return 1;
    }
}
