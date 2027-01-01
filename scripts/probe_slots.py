"""Live slot-affinity, recovery, generation-budget and small-context probes."""
from concurrent.futures import ThreadPoolExecutor
import json
import threading
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import (HTTPDefaultErrorHandler, HTTPErrorProcessor, HTTPHandler,
                            OpenerDirector, ProxyHandler, Request, UnknownHandler, build_opener)
from scripts.compare import check, digest


def local_opener():
    """Construct only the handlers used by the engine's loopback HTTP probes."""
    # build_opener constructs an HTTPS handler even for an ordinary loopback
    # POST. Loading the trust store for every call skews time and batch order.
    # Keep standard HTTP error processing, with no proxy or redirect handler.
    client = OpenerDirector()
    for handler in (UnknownHandler(), HTTPHandler(), HTTPDefaultErrorHandler(), HTTPErrorProcessor()):
        client.add_handler(handler)
    return client


def post(base, path, payload):
    url = urlsplit(base)
    local = url.scheme == "http" and url.hostname == "127.0.0.1"
    client = local_opener() if local else build_opener(ProxyHandler({}))
    data = json.dumps(payload, ensure_ascii=False).encode()
    req = Request(base+path, data=data, headers={"Content-Type":"application/json"})
    with client.open(req,timeout=300) as response:
        return json.load(response)


def together(base, payloads, path="/completion"):
    barrier = threading.Barrier(len(payloads),timeout=20)
    def worker(payload):
        barrier.wait()
        return post(base,path,payload)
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


def prefix_probe(base, slots):
    """An exact prompt prefix and its continuation must share while both are live."""
    check(slots in (2, 4), "Prefix probe requires 2 or 4 slots")
    size = 1536
    batches = []
    # Vary the first tokens so the second array cannot reuse the first. A
    # four-slot array also tests an identical waiter and two split points.
    for text, lengths in [
        ("Prefix trial A, an empty bridge. ", [size, size+19, size, size-11]),
        ("倒序测试，暖色的秋天。", [size+19, size, size-17, size+19]),
    ]:
        part = post(base, "/tokenize", dict(content=text, add_special=False))["tokens"]
        check(part, "Empty tokenization")
        prompts = [(part * (n//len(part)+1))[:n] for n in lengths[:slots]]
        replies = post(base, "/completion", dict(prompt=prompts, cache_prompt=True, n_predict=1,
                                                  temperature=0, seed=42, stream=False))
        check(isinstance(replies, list) and len(replies) == slots, "Dropped a prefix response")
        check(sorted(r["id_slot"] for r in replies) == list(range(slots)), "Expected distinct slots")
        rows = []
        for prompt, reply in zip(prompts, replies):
            tm = reply["timings"]
            cached, count = tm["cache_n"], tm["prompt_n"]
            check(not reply.get("truncated") and tm["predicted_n"] == 1, "Truncated prefix response")
            check(cached >= 0 and count > 0 and cached + count == len(prompt), "Incorrect prefix length")
            rows.append(dict(slot=reply["id_slot"], total=len(prompt), cached=cached, prompt=count))
        # Accept any physical scheduling order. Only one prompt may need a
        # full prefill. All others share at least the shortest prompt minus one.
        threshold = min(map(len, prompts))-1
        cold = sum(row["cached"] < threshold for row in rows)
        batches.append(dict(rows=rows, threshold=threshold, cold=cold, ok=cold == 1))
    return dict(batches=batches, ok=all(batch["ok"] for batch in batches))


def growth_probe(base, slots):
    """Pinned, independent histories. Extend one turn at a time across SWA=2048."""
    lengths = (192, 384, 1024, 1536, 2047, 2048, 2049, 2210, 2816)
    streams = []
    for slot in range(slots):
        # Distinct leading tokens, no shared BOS and no common donor. The one
        # predicted token has not been decoded into the KV when generation ends.
        text = f"{slot} local reader: checking the next item in series {slot}.\n"
        chunk = post(base, "/tokenize", dict(content=text, add_special=False))["tokens"]
        check(chunk, "Empty growth test stream")
        streams.append(chunk * (lengths[-1]//len(chunk)+1))
    check(len({seq[0] for seq in streams}) == slots, "Histories share a leading token")
    previous = 0
    batches = []
    for length in lengths:
        requests = [dict(id_slot=i, prompt=seq[:length], seed=42, temperature=0, stream=False,
                         n_predict=1, cache_prompt=True) for i, seq in enumerate(streams)]
        rows = validate(requests, together(base, requests))
        for row in rows:
            check(row["prompt"] > 0 and row["cached"] + row["prompt"] == length,
                  "Unexpected growth prompt length")
            row["ok"] = row["cached"] == previous
        batches.append(dict(length=length, expected_cached=previous, rows=rows))
        previous = length
    return dict(batches=batches, ok=all(row["ok"] for b in batches for row in b["rows"]))


def fold_request(slot, turn):
    """Grow a user turn, then replace it. Only the last control changes the system prompt."""
    owner = ("control-" if turn == 11 else "project-") + str(slot)
    system = owner + "\n" + "".join(
        f"Module {j:03}: read the current source, check each change against the documented interface.\n"
        for j in range(60))
    user = "Inspect these results.\n" + "".join(
        f"Check {j:03}: package {slot}, test {j*7%113:03}, finished in {100+j%40} ms.\n"
        for j in range(9 * turn))
    if turn >= 10:
        user = "Archived the test log. Review the latest changes only."
    return dict(id_slot=slot, seed=42, max_tokens=1, temperature=0, stream=False, cache_prompt=True,
                reasoning_effort="low", messages=[dict(role="system",content=system),
                                                   dict(role="user",content=user)])


def fold_probe(base, slots):
    """One-token prefill probe, no assumption about the generated text."""
    check(slots in (2, 4), "Fold probe requires 2 or 4 slots")
    batches = []
    previous = [[] for _ in range(slots)]
    for turn in range(12):
        payloads = [fold_request(i, turn) for i in range(slots)]
        prompts = []
        for req in payloads:
            rendered = post(base, "/apply-template", req)["prompt"]
            prompts.append(post(base, "/tokenize", dict(content=rendered, parse_special=True, add_special=True))["tokens"])
        replies = together(base, payloads, "/v1/chat/completions")
        check(len(replies) == slots, "Missing chat reply")
        rows = []
        for i, (req, tokens, reply) in enumerate(zip(payloads, prompts, replies)):
            length = min(len(tokens), len(previous[i]))
            lcp = next((k for k in range(length) if tokens[k] != previous[i][k]), length)
            tm = reply["timings"]
            hit = tm["cache_n"]
            check(len(tokens) == tm["prompt_n"] + hit and tm["predicted_n"] == 1, "Wrong chat token count")
            observed = reply.get("id_slot")
            check(observed is None or observed == i, "Lost chat slot affinity")
            check(0 <= hit <= lcp, "Reused a mismatched prefix")
            if turn == 9:
                check(len(tokens) > 2048, "Did not cross the sliding window")
            if turn == 10:
                check(lcp > 512, "No shared system prompt")
            if turn == 11:
                check(lcp < 128, "System control did not diverge")
            ok = turn != 10 or hit >= lcp - 32
            rows.append(dict(slot=i, observed_slot=observed, request=digest(json.dumps(req, sort_keys=True).encode()), ok=ok,
                             input=len(tokens), common=lcp, cached=hit, prompt_ms=round(tm["prompt_ms"],3)))
        batches.append(dict(turn=turn, rows=rows))
        previous = prompts
    return dict(batches=batches, ok=all(r["ok"] for b in batches for r in b["rows"]))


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
