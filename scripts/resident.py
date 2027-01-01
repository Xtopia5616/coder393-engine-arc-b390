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
from scripts.compare import add_batch_options, batch_options, binary_id, check, check_idle, save_report, service
from scripts.concurrency import CASES
from scripts.probe_slots import together, post
from scripts.warm_peers import fingerprint

WIDTHS = (1, 7, 8, 9, 16)
LENGTHS = (1024, 4096, 8192, 9216, 16384, 32768, 61440)
BUDGET = 64


def history(base, length, slot):
    def ids(text):
        payload = dict(content=text, add_special=False, parse_special=True)
        return post(base, "/tokenize", payload)["tokens"]

    name = ("invoice", "lock", "market", "audio_upload")[slot]
    log = "".join(f"test module {slot}/{j:04d} passed in {(slot+19)*(j+7)%71} ms.\n"
                  for j in range(max(1024, length//12)))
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


def schedule(slots, rounds, batch_widths=False):
    indices = list(range(slots))
    for i in indices:
        yield "initial", i, [i]
    for turn in range(rounds):
        for width in WIDTHS:
            if batch_widths:
                yield "width-"+str(width), turn, indices
            else:
                for i in indices:
                    yield "width-"+str(width), turn, [i]
    for turn in range(-1, rounds):
        for i in (indices[::-1] if turn%2 else indices):
            yield "single", turn, [i]
        yield "all", turn, indices


def validate_row(row, generate):
    check(all(re.fullmatch("[0-9a-f]{64}", row[k]) for k in ("input","output")), "Bad token digest")
    check(all(type(row[k]) is int and row[k] >= 0 for k in ("prompt","cached","n","accepted","proposed"))
          and row["accepted"] <= row["proposed"], "Bad token count")
    check(all(math.isfinite(row[k]) and row[k]>=0 for k in ("pp","decode")), "Bad timing")
    if generate:
        check(row["n"] == BUDGET and "top" not in row, "Changed generation budget")
    else:
        top = row.get("top", [])
        check(row["n"] == 1 and len(top) == len({i for i,_ in top}) == 6, "Bad ranking")
        check(all(type(i) is int and i>=0 and math.isfinite(p) for i,p in top)
              and all(a[1]>=b[1] for a,b in zip(top,top[1:])), "Invalid log probabilities")
        check(row["output"] == fingerprint([top[0][0]]), "Greedy token differs from top candidate")


def summarize(data):
    """Reconstruct the schedule and check that every suffix was a cache hit."""
    slots, length, rounds = data["slots"], data["length"], data["rounds"]
    check(data["complete"] is True and slots in (2,4) and data["ctx"]*slots == 131072, "Incomplete or wrong size")
    check(1 <= rounds <= 6 and length in LENGTHS, "Unexpected workload")
    times, initial, fixed, timed = {}, {}, {}, {}
    expected = list(schedule(slots, rounds, data.get("batch_widths", False)))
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
            validate_row(row, generate)
            if generate:
                check(row["input"] == last[slot], "Changed generation")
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
                if label == "initial":
                    initial[slot] = (row["input"],top)
                else:
                    fixed[(label,turn,slot)] = (row["input"],top)
            check(row["cached"] + row["prompt"] == sizes[slot], "Prompt length mismatch")
        if turn>=0:
            times.setdefault(label,[]).append(batch["ms"])
    return dict(ms={name:round(median(v),3) for name,v in times.items()}, initial=initial, fixed=fixed, timed=timed)


def cache_budget(data):
    # Older measurements used the launcher's fixed 1024 MiB prompt cache.
    value = data.get("cache_ram_mib", 1024)
    check(type(value) is int and value in run.CACHE_RAM_MIB, "Unexpected prompt cache budget")
    return value


def compare(trials):
    check(bool(trials), "No runs to compare")
    ref = None
    report = []
    for data in trials:
        check(all(data[k] == trials[0][k] for k in ("target","length","slots","rounds")), "Workload differs")
        check(data.get("batch_widths", False) == trials[0].get("batch_widths", False), "Submission mode differs")
        sample = summarize(data)
        if ref is None:
            ref = sample
        for key in ("initial","fixed","timed"):
            check(all(r[0] == ref[key][i][0] for i,r in sample[key].items()), "Input hash mismatch")
        pairs = [(v[1],ref["fixed"][k][1]) for k,v in sample["fixed"].items()]
        report.append(dict(layout=data["layout"],runtime=data["runtime"],median_ms=sample["ms"],
                           cache_ram_mib=cache_budget(data),
                           initial=len(sample["initial"]),same_initial=sum(v == ref["initial"][k] for k,v in sample["initial"].items()),
                           fixed=len(pairs), same_top6=sum(a == b for a,b in pairs),
                           same_token=sum(a[0][0] == b[0][0] for a,b in pairs),
                           generated=len(sample["timed"]),
                           same_output=sum(v == ref["timed"][k] for k,v in sample["timed"].items())))
    return report


def replay_schedule(slots, rounds, active):
    check(slots in (1, 2, 4) and 1 <= rounds <= 6, "Bad slot or round count")
    check(active and len(set(active)) == len(active) and all(type(n) is int and 1 <= n <= slots for n in active),
          "Invalid active widths")
    for turn in range(-1, rounds):
        for n in active:
            for group in ("cold", "resume"):
                yield group, turn, list(range(n))


def phase_request(slot, history, amount, group, cache_miss):
    q = request(slot, history, amount)
    # The caller changes token zero at the start of every replay pair.
    # A miss keeps normal prompt caching enabled, unlike the forced cold
    # benchmark, where cache_prompt=False can skip early draft prefill.
    if group == "cold":
        q["cache_prompt"] = cache_miss
    return q


def compare_replays(trials):
    """Require identical prompts and both phases before comparing timings."""
    check(bool(trials), "No replays")
    cache_miss = trials[0].get("cache_miss", False)
    check(type(cache_miss) is bool and all(d.get("cache_miss", False) is cache_miss for d in trials),
          "Different or invalid cold cache settings")
    reference = None
    report = []
    for data in trials:
        slots, rounds, active = data["slots"], data["rounds"], data["active"]
        check(data["complete"] is True and data["ctx"]*slots == 131072, "Incomplete run or wrong context")
        check(data["length"] in LENGTHS and data["length"]+11*(slots-1)+256 < data["ctx"], "Unexpected workload")
        check(all(data[k] == trials[0][k] for k in ("target","length","rounds","active")), "Different replays")
        expected = list(replay_schedule(slots, rounds, active))
        check(len(expected) == len(data["cases"]), "Missing phase")
        times, results, inputs, replayed, rankings = {}, {}, {}, {}, {}
        # With a short SWA history and no checkpoints, single-slot
        # servers can resend the whole prompt after cache_prompt=False.
        # Count it separately. A partial loss, longer prompt, normal cache
        # miss or multi-slot run still has the original reuse requirement.
        short_bypass = slots == 1 and data["length"] == 1024 and not cache_miss
        full_replays = {}
        cold_inputs = set()
        for batch, (group, turn, order) in zip(data["cases"], expected, strict=True):
            rows = batch["rows"]
            n = len(order)
            check((batch["group"], batch["turn"], [r["slot"] for r in rows]) == (group, turn, order),
                  "Incorrect replay order")
            check(math.isfinite(batch["ms"]) and batch["ms"] > 0, "Bad time")
            for r in rows:
                i = r["slot"]
                size = data["length"] + 11*i
                validate_row(r, group == "resume")
                check(r["prompt"] > 0 and r["cached"]+r["prompt"] == size, "Wrong prompt length")
                check(r["input"] == inputs.setdefault((turn,n,i),r["input"]), "Changed input on resume")
                if group == "cold":
                    check(r["cached"] == 0, "Invalid cold request")
                    if cache_miss:
                        check(r["input"] not in cold_inputs, "Reused a cache-miss prompt")
                        cold_inputs.add(r["input"])
                    if turn >= 0:
                        rankings[(turn, n, i)] = r["top"]
                else:
                    full = r["prompt"] == size
                    check(r["prompt"] <= 516 or (short_bypass and full), "Lost prompt on resume")
                    if turn >= 0:
                        full_replays[n] = full_replays.get(n, 0) + int(full)
                        replayed[n] = max(replayed.get(n,0),r["prompt"])
                if turn >= 0:
                    results[(turn,n,i,group)] = r["output"]
            if turn >= 0:
                times.setdefault(n, {"cold":[], "resume":[]})[group].append(batch["ms"])
        if reference is None:
            reference = inputs, results, rankings
        check(inputs == reference[0], "Replay prompt hashes differ")
        for n, values in times.items():
            values["total"] = [a+b for a,b in zip(values["cold"],values["resume"],strict=True)]
            keys = [k for k in results if k[1] == n]
            cold = [k for k in rankings if k[1] == n]
            generated = [k for k in keys if k[-1] == "resume"]
            # Count each simultaneous group once. Summing per-request rates
            # would hide queueing and unequal completion times.
            prompt_tokens = sum(data["length"] + 11*i for i in range(n))
            wall_tps = dict(cold_input=round(1000 * prompt_tokens / median(values["cold"]), 2),
                            resume_output=round(1000 * n * BUDGET / median(values["resume"]), 2))
            report.append(dict(runtime=data["runtime"],layout=data["layout"],slots=slots,active=n,
                               cache_miss=cache_miss,
                               cache_ram_mib=cache_budget(data),
                               compact_prefill=data.get("compact_prefill"),cold_tail=data.get("cold_tail"),
                               prompt_tokens=prompt_tokens,wall_tps=wall_tps,
                               median_ms={k:round(median(v),3) for k,v in values.items()},
                               max_recomputed=replayed[n],full_replays=full_replays[n],outputs=len(keys),
                               cold=len(cold), same_top6=sum(rankings[k]==reference[2][k] for k in cold),
                               same_first=sum(rankings[k][0][0]==reference[2][k][0][0] for k in cold),
                               generated=len(generated),
                               same_generation=sum(results[k]==reference[1][k] for k in generated),
                               same_output=sum(results[k]==reference[1][k] for k in keys)))
    return report


def execute(args):
    check_idle()
    if args.slots == 1:
        check(args.replay and args.layout == "normal", "Use --replay 1 with the normal single-slot profile")
    if args.replay:
        check(not args.batch_widths, "Fixed suffixes and replays are separate workloads")
        list(replay_schedule(args.slots, args.rounds, args.replay))
    check(args.length+11*(args.slots-1)+256 < 131072//args.slots, "Not enough context")
    args.out.mkdir(parents=True, exist_ok=False)
    with socket.socket() as s:
        s.bind((run.HOST,0))
        port = s.getsockname()[1]
    cmd, env = run.command(port=port,server=args.server,slots=args.slots,context=131072,spellbreak=True,
                           cache_ram=args.cache_ram)
    if not args.replay:
        cmd.append("--no-cache-idle-slots")
    if args.layout != "normal":
        env.pop("CODER_B390_PREFILL_ROWS", None)
    if args.layout == "rows":
        env.pop("LLAMA_KV_ROWS_DISABLE",None)
    if args.layout == "dense":
        env["LLAMA_KV_ROWS_DISABLE"]="1"
    if args.no_cold_tail:
        env.pop("CODER_B390_COLD_TAIL",None)
    if args.layout == "split":
        env["LLAMA_KV_ROWS_DISABLE"]="1"
        env.pop("CODER_B390_COLD_TAIL",None)
        start = cmd.index("--kv-unified")
        del cmd[start:start+3]
        env.pop("CODER_B390_SHARE",None)
    overrides = batch_options(env, args)
    run.validate_files(cmd,full=True)
    run.validate_parallel(cmd)
    info = dict(profile="b390",runtime=run.runtime_version(cmd[0]),files=binary_id(Path(cmd[0])),
                target="spellbreak",length=args.length,slots=args.slots,layout=args.layout,
                compact_prefill="CODER_B390_PREFILL_ROWS" in env,
                cold_tail="CODER_B390_COLD_TAIL" in env,
                **overrides,
                batch_widths=args.batch_widths,cache_ram_mib=int(cmd[cmd.index("--cache-ram")+1]),
                rounds=args.rounds,cases=[],complete=False)
    if args.replay:
        info["active"] = args.replay
        if args.cache_miss:
            info["cache_miss"] = True
    if args.gpu_memory:
        info["gpu_process"] = {}

    def save():
        save_report(args.out/"run.json", info, indent=1)

    save()
    try:
        with service(cmd,env,args.out/"server.log",info) as (_,base):
            histories = [history(base,args.length,i) for i in range(args.slots)]
            # Each controlled suffix is known in advance. Never feed model outputs
            # into later prompts. Keep fixed-budget generation in its own phase.
            plan = (replay_schedule(args.slots, args.rounds, args.replay) if args.replay
                    else schedule(args.slots, args.rounds, args.batch_widths))
            for group,turn,order in plan:
                width = None
                if group == "cold":
                    for i in order:
                        histories[i][0] = 1000 + 32*(turn+1) + 4*len(order) + i
                if group.startswith("width-"):
                    width = int(group.split("-")[1])
                    for slot in order:
                        histories[slot].extend([110+slot+WIDTHS.index(width)] * width)
                amount = BUDGET if group in ("single","all","resume") else 1
                queries = [phase_request(i, histories[i], amount, group, args.cache_miss) for i in order]
                start = time.perf_counter()
                replies = together(base,queries) if len(queries)>1 else [post(base,"/completion",queries[0])]
                elapsed = 1000*(time.perf_counter()-start)
                rows = [result(q,r) for q,r in zip(queries,replies,strict=True)]
                info["cases"].append(dict(group=group,turn=turn,ms=round(elapsed,3),rows=rows))
                if width is not None:
                    check(all(r["prompt"] == width for r in rows), "History was not resident")
                if args.replay or group in ("initial","all") or (width == WIDTHS[-1] and order[-1] == args.slots-1):
                    save()
                    print(group,turn,len(order),round(elapsed),[r["prompt"] for r in rows],flush=True)
        summary = (compare_replays if args.replay else compare)([dict(info,complete=True)])
        info["complete"] = True
        print(json.dumps(summary))
    finally:
        save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out",type=Path,help="new benchmark directory")
    action.add_argument("--compare",type=Path,nargs="+",help="read saved run.json files offline")
    parser.add_argument("--slots",type=int,choices=(1,2,4),default=4)
    parser.add_argument("--length",type=int,choices=LENGTHS,default=8192)
    parser.add_argument("--layout",choices=("normal","rows","split","dense"),default="normal")
    parser.add_argument("--replay",type=int,nargs="+",metavar="ACTIVE",
                        help="pair cold prompts with their cached continuations at each active width")
    parser.add_argument("--cache-miss", action="store_true",
                        help="with --replay, leave caching enabled while replacing the first input token")
    parser.add_argument("--batch-widths", action="store_true", help="submit all equal-length fixed suffixes at once")
    add_batch_options(parser)
    parser.add_argument("--no-cold-tail",action="store_true")
    parser.add_argument("--cache-ram",type=int,choices=run.CACHE_RAM_MIB,default=run.CACHE_RAM_MIB[-1],
                        help="RAM prompt cache budget in MiB")
    parser.add_argument("--server",type=Path)
    parser.add_argument("--rounds",type=int,choices=range(1,7),default=3)
    parser.add_argument("--gpu-memory",action="store_true")
    args = parser.parse_args()
    if args.cache_miss and (args.compare or not args.replay):
        parser.error("--cache-miss needs --out and --replay")
    if args.compare:
        data = [json.loads(p.read_bytes()) for p in args.compare]
        print(json.dumps((compare_replays if "active" in data[0] else compare)(data),indent=2))
    else:
        execute(args)


if __name__ == "__main__":
    main()
