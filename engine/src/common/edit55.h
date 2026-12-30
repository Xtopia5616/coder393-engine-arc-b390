#pragma once
#include <algorithm>
#include <string>
#include <string_view>
#include <vector>

// Called only after the server has admitted a unique Chinese wide match.
// Never write to the source or the committed output. All 15 proposals are
// still verified by the regular target sampler.
struct edit55 {
private:
    using view = std::string_view;
    struct rule { view from, to; };
    static constexpr size_t width=15, extra=8;
    static bool plain(const llama_vocab * v, llama_token t) {
        return t>=0 && t<llama_vocab_n_tokens(v) &&
               !llama_vocab_is_control(v,t) && !llama_vocab_is_eog(v,t);
    }
    static bool unsafe(view s) {
        return s.empty() || s.find_first_of("\r\n\t\x60{}[]();=<>\\|#")!=view::npos ||
               s.find('\0')!=view::npos;
    }
    static int han(view s) {
        int n=0;
        for (size_t i=0;i+2<s.size();++i) {
            const unsigned char a=s[i], b=s[i+1], c=s[i+2];
            n+=a>=0xe4 && a<=0xe9 && (a!=0xe4 || b>=0xb8) &&
               (b&192)==128 && (c&192)==128;
        }
        return n;
    }
    static view trim(view s) {
        const auto a=s.find_first_not_of(" \t\r\n");
        return a==view::npos ? view{} : s.substr(a,s.find_last_not_of(" \t\r\n")-a+1);
    }
    static bool contains(view s, std::initializer_list<view> terms) {
        for (auto t:terms) if (s.find(t)!=view::npos) return true;
        return false;
    }
    static bool quoted(view & s, view & word) {
        struct marks { view left, right; };
        for (const auto & m : {marks{"“","”"},marks{"‘","’"},marks{"\"","\""},marks{"'","'"},marks{"「","」"}}) {
            if (s.substr(0,m.left.size())!=m.left) continue;
            s.remove_prefix(m.left.size());
            const auto end=s.find(m.right);
            if (end==view::npos || end>48) return false;
            word=s.substr(0,end);
            if (unsafe(word) || trim(word)!=word ||
                contains(word,{"“","”","‘","’","\"","'","「","」"})) return false;
            s.remove_prefix(end+m.right.size());
            return true;
        }
        return false;
    }
    static bool rules(view s, std::vector<rule> & out) {
        // Read an instruction line, or an explicit header before the body.
        s=trim(s);
        if (s.substr(0,5)=="user\n" || s.substr(0,5)=="user\r") s=trim(s.substr(5));
        if (s.substr(0,9)=="assistant" || s.substr(0,6)=="system") return false;
        size_t end=view::npos;
        for (auto label:{"原文：","原文:","正文：","正文:"}) end=std::min(end,s.find(label));
        if (end==view::npos) {
            end=s.find_first_of("\r\n");
            if (end==view::npos || contains(s.substr(end),{"改为","改成","换为","换成"})) return false;
        }
        s=trim(s.substr(0,end));
        if (contains(s,{"\x60","代码","例如","示例","假设","如果","或者","能否","？","?"})) return false;
        while (!s.empty()) {
            size_t pos=view::npos;
            for (auto mark:{"“","‘","\"","'","「"}) pos=std::min(pos,s.find(mark));
            if (pos==view::npos) break;
            const auto prefix=s.substr(0,pos);
            if (contains(prefix,{"不","勿","别","禁止","或","除外","仅当"})) return false;
            s.remove_prefix(pos);
            rule r;
            if (out.size()>=8 || !quoted(s,r.from)) return false;
            s=trim(s);
            bool op=false;
            for (view verb:{"改为","改成","替换为","替换成","换成","换为","修改为","更正为","修正为","更新为","变更为"}) {
                if (s.substr(0,verb.size())!=verb) continue;
                s=trim(s.substr(verb.size()));
                op=true;
                break;
            }
            if (!op || !quoted(s,r.to) || r.from==r.to) return false;
            for (auto old:out) {
                if (old.from.find(r.from)!=view::npos || r.from.find(old.from)!=view::npos ||
                    old.to.find(r.from)!=view::npos || r.to.find(old.from)!=view::npos) return false;
            }
            out.push_back(r);
        }
        return !out.empty();
    }
    static bool word(char c) {
        return (c>='A' && c<='Z') || (c>='a' && c<='z') || (c>='0' && c<='9') || c=='_';
    }

public:
    static bool apply(const llama_vocab * v, const llama_tokens & source, size_t next,
                      llama_tokens & proposal) {
        if (!v || proposal.size()!=width || next>source.size() || source.size()-next<width ||
            !std::equal(proposal.begin(),proposal.end(),source.begin()+next)) return false;
        // Limit inspection to a single user turn. A historical match followed
        // by another message is ineligible, even if the text would align.
        size_t start=next, stop=next;
        while (start && next-start<4096 && plain(v,source[start-1])) --start;
        while (stop<source.size() && stop-next<4096 && plain(v,source[stop])) ++stop;
        if (next-start==4096 || stop-next==4096 || stop-next<width || source.size()-stop>24) return false;
        std::string tail;
        for (size_t i=stop;i<source.size();++i) {
            if (source[i]<0 || source[i]>=llama_vocab_n_tokens(v)) return false;
            if (plain(v,source[i])) tail+=common_token_to_piece(v,source[i],false);
        }
        if (!trim(tail).empty() && trim(tail)!="assistant") return false;
        std::string header;
        for (size_t i=start;i<next && i-start<256;++i)
            header+=common_token_to_piece(v,source[i],false);
        std::vector<rule> edits;
        if (!rules(header,edits)) return false;

        std::string text;
        size_t original=0;
        for (size_t i=next;i<stop && i-next<width+extra;++i) {
            const auto piece=common_token_to_piece(v,source[i],false);
            if (unsafe(piece)) {
                if (i-next<width) return false;
                break;
            }
            text+=piece;
            if (i-next+1==width) original=text.size();
        }
        if (han(view(text).substr(0,original))<7) return false;
        // Locate all edits against the immutable text. Never feed a newly
        // inserted literal back into the substitution pass.
        struct match { size_t offset; rule r; };
        std::vector<match> hits;
        for (auto r:edits) {
            const size_t p=text.find(r.from);
            if (p>=original) continue;
            const size_t end=p+r.from.size();
            if (text.find(r.from,p+1)!=view::npos ||
                (word(r.from.front()) && p && word(text[p-1])) ||
                (word(r.from.back()) && end<text.size() && word(text[end]))) return false;
            hits.push_back({p,r});
        }
        if (hits.empty()) return false;
        std::sort(hits.begin(),hits.end(),[](const match & a,const match & b){return a.offset>b.offset;});
        size_t limit=text.size();
        for (auto hit:hits) {
            if (hit.offset+hit.r.from.size()>limit) return false;
            text.replace(hit.offset,hit.r.from.size(),hit.r.to);
            limit=hit.offset;
        }
        // Include a left token to reject BPE merges that would change
        // the already verified anchor. Reject lossy tokenizer round trips.
        if (next==start) return false;
        const auto left=common_token_to_piece(v,source[next-1],false);
        if (unsafe(left)) return false;
        text.insert(0,left);
        auto ids=common_tokenize(v,text,false,false);
        if (ids.size()<=width || ids.front()!=source[next-1]) return false;
        std::string check;
        for (auto id:ids) {
            if (!plain(v,id)) return false;
            check+=common_token_to_piece(v,id,false);
        }
        if (check!=text || std::equal(proposal.begin(),proposal.end(),ids.begin()+1)) return false;
        proposal.assign(ids.begin()+1,ids.begin()+1+width);
        return true;
    }
};
