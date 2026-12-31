"""Measure pinned histories. Free generation provides timing and hashes, never a correctness score."""
import argparse
import json
import math
from pathlib import Path
import re
import socket
from statistics import median
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from launcher import run
from scripts.compare import binary_id, check, check_idle, service
from scripts.concurrency import CASES
from scripts.probe_slots import together, post
from scripts.warm_peers import fingerprint

WIDTHS = (1, 7, 8, 9, 16)
BUDGET = 64


def history(base, length, slot):
    def ids(text):
        payload = dict(content=text, add_special=False, parse_special=True)
        return post(base, "/tokenize", payload)["tokens"]

    name = ("invoice", "lock", "market", "audio_upload")[slot]
    log = "".join(f"test module {slot}/{j:04d} passed in {(slot+19)*(j+7)%71} ms.\n" for j in range(1024))
    prefix = ids(f"Project {slot} log: \n" + log)
    suffix = ids("\nThe task today:\n" + CASES[name][2])
    size = length + 11*slot
    check(len(prefix)+len(suffix) >= size > len(suffix), "Unsupported history length")
    return prefix[:size-len(suffix)] + suffix


def request(slot, prompt, amount):
    return dict(id_slot=slot, prompt=prompt, cache_prompt=True, n_predict=amount, temperature=0, seed=42,
                stream=False, ignore_eos=True, n_probs=6 if amount == 1 else 0, post_sampling_probs=False,
                return_tokens=True)


def result(q, r):
    t = r["timings"]
    check(r["id_slot"] == q["id_slot"] and not r.get("truncated"), "Mismatched or truncated slot")
    check(len(q["prompt"]) == t["cache_n"] + t["prompt_n"], "Bad input count")
    check(t["predicted_n"] == len(r["tokens"]) == q["n_predict"], "Unexpected number of outputs")
    row = dict(slot=q["id_slot"], input=fingerprint(q["prompt"]), output=fingerprint(r["tokens"]),
               cached=t["cache_n"], prompt=t["prompt_n"], n=t["predicted_n"], pp=t["prompt_ms"],
               decode=t["predicted_ms"], proposed=t.get("draft_n",0), accepted=t.get("draft_n_accepted",0))
    if q["n_predict"] == 1:
        choice, = r["completion_probabilities"]
        check(choice["id"] == r["tokens"][0], "Scored token mismatch")
        row["top"] = [[a["id"], a["logprob"]] for a in choice["top_logprobs"]]
    return row


def schedule(slots, rounds):
    indices = list(range(slots))
    for i in indices:
        yield "initial", i, [i]
    for turn in range(rounds):
        for width in WIDTHS:
            for i in indices:
                yield "width-"+str(width), turn, [i]
    for turn in range(-1, rounds):
        for i in (indices[::-1] if turn%2 else indices):
            yield "single", turn, [i]
        yield "all", turn, indices


def summarize(data):
    """Reconstruct the schedule and check that every suffix was a cache hit."""
    slots, length, rounds = data["slots"], data["length"], data["rounds"]
    check(data["complete"] is True and slots in (2,4) and data["ctx"]*slots == 131072, "Incomplete or wrong size")
    check(1 <= rounds <= 6 and length in (4096,8192,9216), "Unexpected workload")
    times, initial, fixed, timed = {}, {}, {}, {}
    expected = list(schedule(slots, rounds))
    check(len(data["cases"]) == len(expected), "Missing samples")
    sizes = [length+11*i for i in range(slots)]
    last = {}
    for batch, (label, turn, order) in zip(data["cases"], expected, strict=True):
        rows = batch["rows"]
        check((batch["group"],batch["turn"],[r["slot"] for r in rows]) == (label,turn,order),
              "Schedule or slot mismatch")
        check(math.isfinite(batch["ms"]) and batch["ms"]>0, "Invalid duration")
        generate = label in ("single", "all")
        for row in rows:
            slot = row["slot"]
            check(all(re.fullmatch("[0-9a-f]{64}", row[k]) for k in ("input","output")), "Bad token digest")
            check(all(type(row[k]) is int and row[k] >= 0 for k in ("prompt","cached","n","accepted","proposed"))
                  and row["accepted"] <= row["proposed"], "Bad token count")
            check(all(math.isfinite(row[k]) and row[k]>=0 for k in ("pp","decode")), "Bad timing")
            if generate:
                check(row["n"] == BUDGET and row["input"] == last[slot] and "top" not in row, "Changed generation")
                check(row["cached"] >= length+11*slot and row["prompt"]>0, "History lost before generation")
                if turn>=0:
                    timed[(label, turn, slot)] = (row["input"],row["output"])
            else:
                if label == "initial":
                    check(row["cached"]==0, "Expected a cold initial history")
                else:
                    width = int(label.split("-")[1])
                    check(row["cached"] == sizes[slot] and row["prompt"] == width, "History was not resident")
                    sizes[slot] += width
                last[slot] = row["input"]
                top = row["top"]
                check(row["n"] == 1 and len(top) == len({i for i,_ in top}) == 6, "Bad ranking")
                check(all(type(i) is int and i>=0 and math.isfinite(p) for i,p in top)
                      and all(a[1]>=b[1] for a,b in zip(top,top[1:])), "Invalid log probabilities")
                check(row["output"] == fingerprint([top[0][0]]), "Greedy token differs from top candidate")
                if label == "initial":
                    initial[slot] = (row["input"],top)
                else:
                    fixed[(label,turn,slot)] = (row["input"],top)
            check(row["cached"] + row["prompt"] == sizes[slot], "Prompt length mismatch")
        if turn>=0:
            times.setdefault(label,[]).append(batch["ms"])
    return dict(ms={name:round(median(v),3) for name,v in times.items()}, initial=initial, fixed=fixed, timed=timed)


def compare(trials):
    check(bool(trials), "No runs to compare")
    ref = None
    report = []
    for data in trials:
        check(all(data[k] == trials[0][k] for k in ("target","length","slots","rounds")), "Workload differs")
        sample = summarize(data)
        if ref is None:
            ref = sample
        for key in ("initial","fixed","timed"):
            check(all(r[0] == ref[key][i][0] for i,r in sample[key].items()), "Input hash mismatch")
        pairs = [(v[1],ref["fixed"][k][1]) for k,v in sample["fixed"].items()]
        report.append(dict(layout=data["layout"],runtime=data["runtime"],median_ms=sample["ms"],
                           initial=len(sample["initial"]),same_initial=sum(v == ref["initial"][k] for k,v in sample["initial"].items()),
                           fixed=len(pairs), same_top6=sum(a == b for a,b in pairs),
                           same_token=sum(a[0][0] == b[0][0] for a,b in pairs),
                           generated=len(sample["timed"]),
                           same_output=sum(v == ref["timed"][k] for k,v in sample["timed"].items())))
    return report


def execute(args):
    check_idle()
    args.out.mkdir(parents=True, exist_ok=False)
    with socket.socket() as s:
        s.bind((run.HOST,0))
        port = s.getsockname()[1]
    cmd, env = run.command(port=port,server=args.server,slots=args.slots,context=131072,spellbreak=True)
    cmd.append("--no-cache-idle-slots")
    if args.layout == "rows":
        env.pop("LLAMA_KV_ROWS_DISABLE",None)
    if args.layout == "split":
        start = cmd.index("--kv-unified")
        del cmd[start:start+3]
        env.pop("CODER_B390_SHARE",None)
    run.validate_files(cmd,full=True)
    run.validate_parallel(cmd)
    info = dict(profile="b390",runtime=run.runtime_version(cmd[0]),files=binary_id(Path(cmd[0])),
                target="spellbreak",length=args.length,slots=args.slots,layout=args.layout,
                rounds=args.rounds,cases=[],complete=False)
    if args.gpu_memory:
        info["gpu_process"] = {}

    def save():
        tmp = args.out/"partial.tmp"
        tmp.write_text(json.dumps(info,indent=1,allow_nan=False)+"\n",encoding="utf8")
        tmp.replace(args.out/"run.json")

    save()
    try:
        with service(cmd,env,args.out/"server.log",info) as (_,base):
            histories = [history(base,args.length,i) for i in range(args.slots)]
            # Each controlled suffix is known in advance. Never feed model outputs
            # into later prompts. Keep fixed-budget generation in its own phase.
            for group,turn,order in schedule(args.slots,args.rounds):
                width = None
                if group.startswith("width-"):
                    width = int(group.split("-")[1])
                    slot, = order
                    histories[slot].extend([110+slot+WIDTHS.index(width)] * width)
                amount = BUDGET if group in ("single","all") else 1
                queries = [request(i,histories[i],amount) for i in order]
                start = time.perf_counter()
                replies = together(base,queries) if len(queries)>1 else [post(base,"/completion",queries[0])]
                elapsed = 1000*(time.perf_counter()-start)
                rows = [result(q,r) for q,r in zip(queries,replies,strict=True)]
                info["cases"].append(dict(group=group,turn=turn,ms=round(elapsed,3),rows=rows))
                if width is not None:
                    check(rows[0]["prompt"] == width, "History was not resident")
                if group in ("initial","all") or (width == WIDTHS[-1] and order == [args.slots-1]):
                    save()
                    print(group,turn,flush=True)
        summary = compare([dict(info,complete=True)])
        info["complete"] = True
        print(json.dumps(summary))
    finally:
        save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out",type=Path,help="new benchmark directory")
    action.add_argument("--compare",type=Path,nargs="+",help="read saved run.json files offline")
    parser.add_argument("--slots",type=int,choices=(2,4),default=4)
    parser.add_argument("--length",type=int,choices=(4096,8192,9216),default=8192)
    parser.add_argument("--layout",choices=("normal","rows","split"),default="normal")
    parser.add_argument("--server",type=Path)
    parser.add_argument("--rounds",type=int,choices=range(1,7),default=3)
    parser.add_argument("--gpu-memory",action="store_true")
    args = parser.parse_args()
    if args.compare:
        print(json.dumps(compare([json.loads(p.read_bytes()) for p in args.compare]),indent=2))
    else:
        execute(args)


if __name__ == "__main__":
    main()
