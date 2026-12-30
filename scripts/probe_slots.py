"""Live slot-affinity, recovery, generation-budget and small-context probes."""
from concurrent.futures import ThreadPoolExecutor
import json
import threading
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener
from scripts.compare import check, digest


def post(base, path, payload):
    client = build_opener(ProxyHandler({}))
    data = json.dumps(payload, ensure_ascii=False).encode()
    req = Request(base+path, data=data, headers={"Content-Type":"application/json"})
    with client.open(req,timeout=300) as response:
        return json.load(response)


def together(base, payloads):
    barrier = threading.Barrier(len(payloads),timeout=20)
    def worker(payload):
        barrier.wait()
        return post(base,"/completion",payload)
    with ThreadPoolExecutor(max_workers=len(payloads)) as pool:
        return list(pool.map(worker,payloads))


def validate(payloads, replies):
    check(len(payloads) == len(replies), "Dropped response")
    results = []
    for req, resp in zip(payloads,replies):
        slot = req["id_slot"]
        check(slot == resp.get("id_slot"), f"Slot affinity lost, expected {slot}, got {resp.get('id_slot')}")
        tm = resp["timings"]
        n = tm["predicted_n"]
        check(0 < n <= req["n_predict"], f"Slot {slot} exceeded its token budget")
        check(0 <= tm.get("draft_n_accepted",0) <= tm.get("draft_n",0), "Draft counts")
        check(not resp.get("truncated"), "Unexpected context truncation")
        results.append(dict(slot=slot,n=n,limit=req["n_predict"],stop=resp["stop_type"],
                            cached=tm["cache_n"],prompt=tm["prompt_n"],output=digest(resp["content"].encode())))
    return results


def probe(base, slots, context, source, *, boundary=False):
    common = dict(seed=42,temperature=0,stream=False,cache_prompt=True)
    # Include asymmetric tails at all transitions of the DFlash2 width policy.
    budgets = [1,2,3,4,5,6,7,8,9,14,15,16,17,23,31,32]
    batches = []
    for start in range(0,len(budgets),slots):
        payloads=[dict(common,id_slot=i,n_predict=budgets[start+i],prompt=source,cache_prompt=False)
                  for i in range(slots)]
        replies=together(base,payloads)
        batch=validate(payloads,replies)
        check(all(r["n"] == r["limit"] for r in batch),"Code prefix ended before its small generation budget")
        batches.append(batch)

    edge = []
    if boundary:
        check(context<=8192,"Use a small window for the boundary probe")
        token_ids=post(base,"/tokenize",{"content":"abcdefgh 1234.\n"*context,"add_special":True})["tokens"]
        check(len(token_ids)>context,"Insufficient filler")
        try:
            post(base,"/completion",dict(common,id_slot=0,n_predict=8,prompt=token_ids[:context+1]))
        except HTTPError as exc:
            check(exc.code in [400,413],"Unexpected overlong-prompt status")
        else:
            raise ValueError("An oversized prompt was not rejected")
        payloads=[dict(common,id_slot=i,n_predict=9+i,prompt=token_ids[:context-16-i]) for i in range(slots)]
        edge=validate(payloads,together(base,payloads))

    # Constrain the *shape* only. Every code remains in one request's own text.
    answers=[]
    for repeat in range(3):
        expected=[str(30157+7919*i+173*repeat) for i in range(slots)]
        payloads=[dict(common,id_slot=i,n_predict=12,grammar="root ::= [0-9] [0-9] [0-9] [0-9] [0-9]",
                       prompt=f"Only copy this five-digit code exactly: {code}\nCode:") for i,code in enumerate(expected)]
        replies=together(base,payloads)
        results=validate(payloads,replies)
        for req,resp,code,row in zip(payloads,replies,expected,results):
            value=resp["content"]
            row["ok"]=value==code
            row["other_code"]=value in expected and not row["ok"]
            row["request"]=digest(req["prompt"].encode())
        answers.extend(results)
    return dict(tails=batches,boundary=edge,codes=answers,ok=all(row["ok"] for row in answers))
