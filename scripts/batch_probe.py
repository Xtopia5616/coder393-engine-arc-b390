"""Time groups of token arrays without feeding the model's own replies into later inputs.

Zero checkpoints isolates the requested evaluation widths. With the normal six
checkpoints a suffix can be split by the server. The timings cover the whole HTTP
round trip. Rank comparisons include the initial requests and the warmup.
"""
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
from scripts import resident
from scripts.compare import binary_id, check, check_idle, save_report, service
from scripts.probe_slots import post

# Cover the neighboring dispatch paths as controls. A single 512-token history
# grows by at most 113 tokens per visit. Even with warmup all inputs fit in 2048.
WIDTHS = (8, 14, 16, 17, 20, 24, 28, 31, 32, 33)
LENGTH = 512


def plan(slots, rounds, length=LENGTH):
    check(type(slots) is int and slots in (2, 4) and type(rounds) is int and 1 <= rounds <= 11, "Unsupported batch schedule")
    check(length in (LENGTH, 4096, 8192), "Unsupported history length")
    yield -2, 0, [length + 11*i for i in range(slots)]
    for t in range(-1, rounds):
        # Interleave to balance temperature and history length across widths.
        shift = (3*t) % len(WIDTHS)
        order = WIDTHS[shift:] + WIDTHS[:shift]
        for n in (order if t % 2 else reversed(order)):
            yield t, n, [n//slots + (i < n%slots) for i in range(slots)]


def validate_dispatch(data):
    trace = data["dispatch"]
    for key in ("saves", "restores", "retained"):
        check(type(trace[key]) is int and trace[key] >= 0, "Invalid cache counts")
    check(data.get("pattern", "counter") in ("code", "counter"), "Invalid input pattern")
    check(all(type(data.get(k, False)) is bool for k in ("dense_kv", "no_queue_reuse")), "Invalid switches")
    change = data.get("change_slot")
    check(change is None or type(change) is int and 0 <= change < data["slots"], "Wrong changed slot")
    hits = trace["batch_gemm"]
    check(isinstance(hits, list) and all(isinstance(h, str) for h in hits) and len(set(hits)) == len(hits),
          "Malformed batch kernel list")
    check(set(hits) <= {f"b390_{prefix}cmi8_{n}" for prefix in ("", "q3k_") for n in (16, 32)},
          "Unrecognized B390 batch kernel")
    check(not hits or not (data["no_batch_gemm"] or data.get("dense_kv", False)), "Unexpected kernel")
    check(not trace["retained"] or not (data.get("no_queue_reuse") or data.get("dense_kv") or data["keep_idle"]),
          "Unexpected admission reuse")
    check(not data["keep_idle"] or not (trace["saves"] or trace["restores"]), "Unexpected idle save")


def summarize(data):
    check(data["complete"] is True and data["target"] == "spellbreak", "Incomplete or wrong target")
    slots, rounds = data["slots"], data["rounds"]
    check(data["ctx"]*slots == 131072, "Wrong context")
    check(type(data["checkpoints"]) is int and data["checkpoints"] in (0, 6), "Incorrect checkpoint settings")
    check(all(type(data[k]) is bool for k in ("no_batch_gemm", "keep_idle")), "Bad options")
    validate_dispatch(data)
    length = data.get("length", LENGTH)
    expected = list(plan(slots, rounds, length))
    check(len(expected) == len(data["cases"]), "Missing scheduled batch")
    by_width = {n: [] for n in WIDTHS}
    lengths = [0]*slots
    inputs, ranks = {}, {}
    for b, (t, n, sizes) in zip(data["cases"], expected, strict=True):
        check((t, n) == (b["turn"], b["width"]) and len(b["rows"]) == slots, "Incorrect batch")
        check(math.isfinite(b["ms"]) and b["ms"] > 0, "Invalid duration")
        check(all(type(r["slot"]) is int for r in b["rows"]) and
              sorted(r["slot"] for r in b["rows"]) == list(range(slots)), "Incomplete group")
        for i, (r, size) in enumerate(zip(b["rows"], sizes, strict=True)):
            resident.validate_row(r, False)
            check(r["prompt"] == size and r["cached"] == lengths[i], "History lost or slot swapped")
            lengths[i] += size
            check(lengths[i] <= length+1536 and lengths[i] < data["ctx"], "Unexpected history growth")
            inputs[t, n, i] = r["input"]
            ranks[t, n, i] = r["top"]
        if t >= 0:
            by_width[n].append(b["ms"])
    check(len(set(inputs.values())) == len(inputs), "Repeated input")
    return inputs, ranks, by_width


def compare(trials):
    check(bool(trials), "No trials")
    ref = None
    reports = []
    for data in trials:
        inputs, ranks, times = summarize(data)
        if ref is None:
            ref = inputs, ranks, data
        check(inputs == ref[0] and data["checkpoints"] == ref[2]["checkpoints"] and
              data.get("length", LENGTH) == ref[2].get("length", LENGTH), "Input digest or schedule changed")
        rows = [(r, ref[1][k]) for k, r in ranks.items()]
        narrow = (14, 16)
        physical = sum(x["slot"] == y["slot"] for a, b in zip(data["cases"], ref[2]["cases"], strict=True)
                       for x, y in zip(a["rows"], b["rows"], strict=True))

        def mid(group):
            return round(median(x for n in group for x in times[n]), 3)

        reports.append(dict(same_slot=physical, checkpoints=data["checkpoints"], control_ms=mid((8, 33)),
                            narrow_ms=mid(narrow), wide_ms=mid(n for n in WIDTHS if 17 <= n <= 32),
                            all_ms=mid(WIDTHS), dispatch=data["dispatch"],
                            keep_idle=data["keep_idle"], no_batch_gemm=data["no_batch_gemm"],
                            runtime=data["runtime"], slots=data["slots"], rows=len(rows),
                            same_first=sum(a[0][0] == b[0][0] for a, b in rows),
                            same_top6=sum(a == b for a, b in rows),
                            medians_ms={n: mid((n,)) for n in WIDTHS}))
    return reports


def compare_peers(trials):
    check(len(trials) > 1 and trials[0].get("change_slot") is None,
          "Need a control and at least one peer edit")
    ref = trials[0]
    base, ranks, _ = summarize(ref)
    reports = []
    for d in trials[1:]:
        inputs, scores, _ = summarize(d)
        slot = d.get("change_slot")
        check(slot is not None and inputs.keys() == base.keys(), "Unmatched schedules")
        for k in ("files", "checkpoints", "keep_idle", "no_batch_gemm", "no_queue_reuse", "dense_kv", "pattern", "length"):
            check(d.get(k) == ref.get(k), "Unmatched settings")
        check(all(r["slot"] == q["slot"] for b, a in zip(d["cases"], ref["cases"], strict=True)
                  for r, q in zip(b["rows"], a["rows"], strict=True)), "Physical slot changed")
        check(all((v != base[k]) == (k[2] == slot) for k, v in inputs.items()), "Wrong changed rows")
        pairs = [(s, ranks[k]) for k, s in scores.items() if k[2] != slot]
        reports.append(dict(changed=slot, rows=len(pairs),
                            same_first=sum(a[0][0] == b[0][0] for a, b in pairs),
                            same_top6=sum(a == b for a, b in pairs)))
    return reports


def sample(base, inputs):
    q = resident.request(-1, inputs, 1)
    del q["id_slot"]
    start = time.perf_counter()
    replies = post(base, "/completion", q)
    elapsed = (time.perf_counter() - start)*1000
    check(isinstance(replies, list) and len(replies) == len(inputs), "Missing reply")
    rows = []
    for i, r in enumerate(sorted(replies, key=lambda item: item["index"])):
        check(r["index"] == i, "Bad result index")
        check(len(r.get("completion_probabilities", ())) == 1,
              f"No single ranking for row {i}, input length {len(inputs[i])}")
        rows.append(resident.result(resident.request(r["id_slot"], inputs[i], 1), r))
    return round(elapsed, 3), rows


def suffixes(base, slots, pattern):
    # Appending arbitrary vocabulary indices can end on part of a UTF-8
    # character and omit the one-token ranking on older server builds.
    for i in range(slots):
        if pattern == "code":
            case = resident.CASES[("invoice", "lock")[i % 2]]
            mark = "#" if i % 2 == 0 else "//"
            text = "".join(f"\n{mark} task {i}/{j}\n{case[3]}" for j in range(13))
        else:
            text = "".join(f" {j*(i+1)%10}" for j in range(1450))
        block = post(base, "/tokenize", dict(content=text, add_special=False, parse_special=False))
        check(len(block["tokens"]) >= 1356, "Suffix too short")
        yield block["tokens"]


def execute(a):
    check(a.change_slot is None or a.change_slot in range(a.slots), "Change slot out of range")
    check_idle()
    with socket.socket() as sock:
        sock.bind((run.HOST, 0))
        port = sock.getsockname()[1]
    cmd, env = run.command(port=port, server=a.server, slots=a.slots, context=131072, spellbreak=True, dense_kv=a.dense_kv)
    # The ordinary 4-token checkpoint boundary can split one request into two
    # evaluations. Disable it for the fixed-width shader measurements only.
    cmd[cmd.index("--ctx-checkpoints")+1] = str(a.checkpoints)
    if a.keep_idle:
        cmd.append("--no-cache-idle-slots")
    if a.no_batch_gemm:
        env["CODER_B390_NO_BATCH_GEMM"] = "1"
    if a.no_queue_reuse:
        env["CODER_B390_NO_QUEUE_REUSE"] = "1"
    run.validate_files(cmd, full=True)
    run.validate_parallel(cmd)
    a.out.mkdir(parents=True, exist_ok=False)
    data = dict(profile="b390", runtime=run.runtime_version(cmd[0]), files=binary_id(Path(cmd[0])),
                slots=a.slots, target="spellbreak", length=a.length, rounds=a.rounds, keep_idle=a.keep_idle,
                no_batch_gemm=a.no_batch_gemm, checkpoints=a.checkpoints, dense_kv=a.dense_kv,
                no_queue_reuse=a.no_queue_reuse, change_slot=a.change_slot, pattern=a.pattern,
                cases=[], complete=False)
    if a.gpu_memory:
        data["gpu_process"] = {}

    def save():
        save_report(a.out/"run.json", data, indent=1)

    save()
    try:
        with service(cmd, env, a.out/"server.log", data) as (_, base):
            histories = [resident.history(base, a.length, i) for i in range(a.slots)]
            if a.change_slot is not None:
                h = histories[a.change_slot]
                h[64:256] = reversed(h[64:256])
            blocks = list(suffixes(base, a.slots, a.pattern))
            for turn, n, widths in plan(a.slots, a.rounds, a.length):
                if n:
                    for i, history in enumerate(histories):
                        offset = len(history) - a.length - 11*i
                        history.extend(blocks[i][offset:offset+widths[i]])
                ms, rows = sample(base, histories)
                data["cases"].append(dict(turn=turn, width=n, ms=ms, rows=rows))
                if turn < 0 or len(data["cases"]) % len(WIDTHS) == 1:
                    print(turn, n, ms, [r["prompt"] for r in rows], flush=True)
                    save()
        log = (a.out/"server.log").read_text(encoding="utf-8", errors="replace")
        data["dispatch"] = dict(
            saves=log.count("saving prompt with length"),
            restores=log.count("prompt cache restore took"),
            batch_gemm=sorted(set(re.findall(r"B390 batch GEMM (\w+) n=", log))),
            retained=log.count("B390 queued continuation"),
        )
        result = compare([dict(data, complete=True)])
        data["complete"] = True
        print(json.dumps(result))
    finally:
        save()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path)
    action.add_argument("--compare", type=Path, nargs="+", help="recompute without starting the model")
    action.add_argument("--compare-peers", type=Path, nargs="+", help="verify other rows after --change-slot")
    p.add_argument("--change-slot", type=int, help="reverse part of one history by logical index")
    p.add_argument("--pattern", choices=("code", "counter"), default="counter")
    p.add_argument("--dense-kv", action="store_true", help="use the earlier dense attention path")
    p.add_argument("--no-queue-reuse", action="store_true", help="immediately save other idle slots")
    p.add_argument("--slots", type=int, choices=(2, 4), default=4)
    p.add_argument("--length", type=int, choices=(LENGTH, 4096, 8192), default=LENGTH)
    p.add_argument("--rounds", type=int, choices=range(1, 12), default=9)
    p.add_argument("--checkpoints", type=int, choices=(0, 6), default=0,
                   help="zero to keep the requested dispatch width, six to measure the launcher settings")
    p.add_argument("--keep-idle", action="store_true", help="keep all histories in active KV between calls")
    p.add_argument("--no-batch-gemm", action="store_true", help="use the previous IQ3_S and Q3_K kernels")
    p.add_argument("--server", type=Path)
    p.add_argument("--gpu-memory", action="store_true")
    a = p.parse_args()
    if a.compare or a.compare_peers:
        fn = compare if a.compare else compare_peers
        print(json.dumps(fn([json.loads(f.read_bytes()) for f in a.compare or a.compare_peers]), indent=2))
    else:
        execute(a)


if __name__ == "__main__":
    main()
