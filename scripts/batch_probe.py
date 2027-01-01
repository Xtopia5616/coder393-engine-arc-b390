"""Time groups of token arrays without feeding the model's own replies into later inputs.

Zero checkpoints isolates the requested evaluation widths. With the normal six
checkpoints a suffix can be split by the server. The timings cover the whole HTTP
round trip. Rank comparisons include the initial requests and the warmup.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, nullcontext
import threading
import json
import math
from pathlib import Path
import socket
from statistics import median
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from launcher import run
from scripts import resident
from scripts.compare import (BATCH_KERNELS, BATCH_SWITCHES, add_batch_options, batch_options,
                             binary_id, check, check_idle, save_report, service)
from scripts.http_probe import LoopbackConnection as HTTPConnection
from scripts.probe_slots import post, together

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
    check(type(data.get("separate", False)) is bool, "Invalid submission mode")
    if "http_mode" in data or "socket_calls" in data:
        calls = data.get("socket_calls")
        check(data.get("separate") and data.get("http_mode") in ("fresh", "reuse") and
              isinstance(calls, list) and len(calls) == data["slots"] and
              all(type(n) is int and n == len(data["cases"])-1 for n in calls), "Invalid connection counts")
    check(all(type(data.get(k, False)) is bool for k in ("dense_kv", *BATCH_SWITCHES)), "Invalid switches")
    waits = trace.get("waits", [])
    check(isinstance(waits, list) and all(
        isinstance(v, list) and len(v) == 2 and type(v[0]) is int and v[0] >= 0 and
        type(v[1]) is int and v[1] in (0, 1) for v in waits), "Bad arrival records")
    check(not waits or not (data.get("no_queue_reuse") or data.get("no_arrival_window") or
                            data.get("dense_kv") or data["keep_idle"]), "Unexpected arrival wait")
    after = trace.get("after", [])
    check(isinstance(after, list) and all(type(v) is int and v > 0 for v in after), "Bad post-save queue lengths")
    check(not after or not (data.get("no_queue_reuse") or data.get("no_idle_recheck") or
                            data.get("dense_kv") or data["keep_idle"]), "Unexpected post-save recheck")
    folds = trace.get("merged", 0)
    check(type(folds) is int and 0 <= folds <= len(data["cases"])*data["slots"], "Invalid fold count")
    check(not folds or data["checkpoints"] and not data.get("no_short_turns"), "Unexpected short turn")
    change = data.get("change_slot")
    check(change is None or type(change) is int and 0 <= change < data["slots"], "Wrong changed slot")
    hits = trace["batch_gemm"]
    check(isinstance(hits, list) and all(isinstance(h, str) for h in hits) and len(set(hits)) == len(hits),
          "Malformed batch kernel list")
    check(set(hits) <= BATCH_KERNELS.keys(), "Unrecognized B390 batch kernel")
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
            if data.get("separate"):
                check(r["slot"] == i, "Pinned slot changed")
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
                            separate=data.get("separate", False), http_mode=data.get("http_mode"),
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
        for k in ("files", "checkpoints", "keep_idle", "dense_kv", "pattern", "separate", "http_mode", "length", *BATCH_SWITCHES):
            check(d.get(k) == ref.get(k), "Unmatched settings")
        check(all(r["slot"] == q["slot"] for b, a in zip(d["cases"], ref["cases"], strict=True)
                  for r, q in zip(b["rows"], a["rows"], strict=True)), "Physical slot changed")
        check(all((v != base[k]) == (k[2] == slot) for k, v in inputs.items()), "Wrong changed rows")
        pairs = [(s, ranks[k]) for k, s in scores.items() if k[2] != slot]
        reports.append(dict(changed=slot, rows=len(pairs),
                            same_first=sum(a[0][0] == b[0][0] for a, b in pairs),
                            same_top6=sum(a == b for a, b in pairs)))
    return reports


class Connections:
    """Change only socket lifetime for repeated, concurrent HTTP/1.1 requests."""

    def __init__(self, port, count, reuse=True):
        self.reuse = reuse
        self.clients = [HTTPConnection(run.HOST, port, timeout=300) for _ in range(count)]
        self.active = [None]*count
        self.calls = [0]*count

    def together(self, queries):
        barrier = threading.Barrier(len(queries), timeout=20)
        check(len(queries) == len(self.clients), "Unmatched client count")

        def request(i):
            conn = self.clients[i]
            barrier.wait()
            body = json.dumps(queries[i], ensure_ascii=False).encode()
            if self.calls[i] and self.reuse:
                check(conn.sock is self.active[i], "Unexpected HTTP connection change before request")
            conn.request("POST", "/completion", body=body, headers={"Content-Type": "application/json"})
            check(conn.sock is not None, "Missing HTTP socket")
            if self.calls[i]:
                check((conn.sock is self.active[i]) == self.reuse, "Unexpected HTTP connection change")
            self.active[i] = conn.sock
            with conn.getresponse() as response:
                check(response.status == 200, "HTTP request failed")
                result = json.load(response)
            if not self.reuse:
                conn.close()
            self.calls[i] += 1
            return result

        with ThreadPoolExecutor(max_workers=len(queries)) as pool:
            return list(pool.map(request, range(len(queries))))

    def close(self):
        for client in self.clients:
            client.close()


def sample_clients(base, inputs, clients=None):
    """Issue separate, pinned HTTP requests behind one client-side barrier."""
    queries = [resident.request(i, row, 1) for i, row in enumerate(inputs)]
    start = time.perf_counter()
    replies = clients.together(queries) if clients else together(base, queries)
    elapsed = round(1000*(time.perf_counter()-start), 3)
    return elapsed, [resident.result(q, r) for q, r in zip(queries, replies, strict=True)]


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
    check(not (a.reuse_connection or a.fresh_connection) or a.separate, "Direct HTTP mode requires --separate")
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
    overrides = batch_options(env, a)
    if a.separate:
        env["CODER_B390_TRACE_QUEUE"] = "1"
    run.validate_files(cmd, full=True)
    run.validate_parallel(cmd)
    a.out.mkdir(parents=True, exist_ok=False)
    data = dict(profile="b390", runtime=run.runtime_version(cmd[0]), files=binary_id(Path(cmd[0])),
                slots=a.slots, target="spellbreak", length=a.length, rounds=a.rounds, keep_idle=a.keep_idle,
                **overrides, checkpoints=a.checkpoints, dense_kv=a.dense_kv,
                change_slot=a.change_slot, pattern=a.pattern,
                separate=a.separate, cases=[], complete=False)
    if a.gpu_memory:
        data["gpu_process"] = {}

    def save():
        save_report(a.out/"run.json", data, indent=1)

    save()
    try:
        direct = a.reuse_connection or a.fresh_connection
        pool = closing(Connections(port, a.slots, a.reuse_connection)) if direct else nullcontext()
        with service(cmd, env, a.out/"server.log", data) as (_, base), pool as clients:
            if clients:
                data["http_mode"] = "reuse" if clients.reuse else "fresh"
                data["socket_calls"] = clients.calls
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
                # A slow cold prefill can leave earlier slots idle beyond the
                # keep-alive timeout. Only control the subsequent requests.
                follow = clients if turn != -2 else None
                ms, rows = sample_clients(base, histories, follow) if a.separate else sample(base, histories)
                data["cases"].append(dict(turn=turn, width=n, ms=ms, rows=rows))
                if turn < 0 or len(data["cases"]) % len(WIDTHS) == 1:
                    print(turn, n, ms, [r["prompt"] for r in rows], flush=True)
                    save()
        trace = data["dispatch"]
        idle = trace.get("idle_cache", dict(saves=0, restores=0, retained=0))
        data["dispatch"] = dict(**idle, batch_gemm=trace.get("batch_gemm", []))
        data["dispatch"]["merged"] = trace.get("short_turns", 0)
        data["dispatch"]["after"] = trace.get("idle_pending", [])
        data["dispatch"]["waits"] = trace.get("arrival_trace", [])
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
    http = p.add_mutually_exclusive_group()
    http.add_argument("--reuse-connection", action="store_true", help="keep each HTTP/1.1 socket after prefill")
    http.add_argument("--fresh-connection", action="store_true", help="close each socket after every follow-up")
    p.add_argument("--separate", action="store_true", help="barrier-started HTTP requests pinned to distinct slots")
    p.add_argument("--change-slot", type=int, help="reverse part of one history by logical index")
    p.add_argument("--pattern", choices=("code", "counter"), default="counter")
    p.add_argument("--dense-kv", action="store_true", help="use the earlier dense attention path")
    add_batch_options(p)
    p.add_argument("--slots", type=int, choices=(2, 4), default=4)
    p.add_argument("--length", type=int, choices=(LENGTH, 4096, 8192), default=LENGTH)
    p.add_argument("--rounds", type=int, choices=range(1, 12), default=9)
    p.add_argument("--checkpoints", type=int, choices=(0, 6), default=0,
                   help="zero to keep the requested dispatch width, six to measure the launcher settings")
    p.add_argument("--keep-idle", action="store_true", help="keep all histories in active KV between calls")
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
