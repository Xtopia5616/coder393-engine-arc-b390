"""Optional paired timing probe for the temporary, instrumented engine only."""
import argparse
from contextlib import contextmanager
import json
import mmap
from pathlib import Path
import re
import socket
from statistics import median
import struct
import sys
import time
import uuid

ROOT = next(p for p in Path(__file__).resolve().parents if (p/"scripts/batch_probe.py").is_file())
sys.path.insert(0, str(ROOT))
from launcher import run
from scripts import batch_probe as probe, resident
from scripts.compare import binary_id, check, check_idle, save_report, service
from scripts.probe_slots import post

ROUNDS = 8


def route(t, n, reverse):
    shift = probe.WIDTHS.index(n) if n else 0
    return ((t + shift) % 4 in (0, 3)) != reverse


@contextmanager
def paired_server(a, report):
    check_idle()
    with socket.socket() as sock:
        sock.bind((run.HOST, 0))
        port = sock.getsockname()[1]
    name = "Local\\B390Probe" + uuid.uuid4().hex
    cmd, env = run.command(port=port, server=a.server, slots=a.slots, context=131072, spellbreak=True)
    env["CODER_B390_TEST_PAIR"] = name
    env["GGML_VK_DISABLE_GRAPH_REPLAY"] = "1"
    cmd.append("--no-cache-idle-slots")
    if not a.generate:
        cmd[cmd.index("--ctx-checkpoints")+1] = "0"
    run.validate_files(cmd, full=True)
    run.validate_parallel(cmd)
    report.update(files=binary_id(Path(cmd[0])), runtime=run.runtime_version(cmd[0]))
    check(report["runtime"] == "1.1.0-rc.5-pair-x", "Build the instrumented DLL for this probe")
    with mmap.mmap(-1, 4, tagname=name) as selector:
        def choose(step, enabled):
            struct.pack_into("<I", selector, 0, 2*step + int(enabled))

        choose(0, False)
        with service(cmd, env, a.out/"server.log", report) as (_, base):
            yield base, choose


def generate(base, inputs, amount):
    q = resident.request(-1, inputs, amount)
    del q["id_slot"]
    start = time.perf_counter()
    replies = post(base, "/completion", q)
    elapsed = 1000*(time.perf_counter()-start)
    rows = []
    check(isinstance(replies, list) and len(replies) == len(inputs), "Missing rows")
    for i, r in enumerate(sorted(replies, key=lambda item: item["index"])):
        check(r["index"] == i, "Unordered results")
        rows.append(resident.result(resident.request(r["id_slot"], inputs[i], amount), r))
    return round(elapsed, 3), rows


def widths(base, choose, report, save):
    n = report["slots"]
    histories = [resident.history(base, probe.LENGTH, i) for i in range(n)]
    blocks = list(probe.suffixes(base, n, "code"))
    for step, (turn, w, sizes) in enumerate(probe.plan(n, ROUNDS)):
        if w:
            for i, history in enumerate(histories):
                offset = len(history)-probe.LENGTH-11*i
                history.extend(blocks[i][offset:offset+sizes[i]])
        enabled = route(turn, w, report["reverse"])
        choose(step, enabled)
        ms, rows = probe.sample(base, histories)
        report["cases"].append(dict(turn=turn, width=w, ms=ms, rows=rows, selected=enabled))
        if step % 10 == 0:
            print(turn, w, ms, [r["prompt"] for r in rows], flush=True)
            save()


def replies64(base, choose, report, save):
    n = report["slots"]
    histories = [resident.history(base, report["length"], i) for i in range(n)]
    for step in range(ROUNDS+2):
        turn = step-2
        enabled = route(turn, 0, report["reverse"])
        choose(step, enabled)
        ms, rows = generate(base, histories, resident.BUDGET)
        report["cases"].append(dict(turn=turn, ms=ms, rows=rows, selected=enabled))
        print(turn, enabled, ms, [r["prompt"] for r in rows], [r["accepted"] for r in rows], flush=True)
        save()


def inspect_log(log, cases):
    hits = [[] for _ in cases]
    for op, step, width, chosen in re.findall(r"B390 pair (q4k) step=(\d+) n=(\d+) selected=([01])", log):
        i = int(step)
        check(i < len(cases) and int(chosen) == cases[i]["selected"], "Wrong measured route")
        hits[i].append([op, int(width)])
    for i, case in enumerate(cases):
        case["hits"] = sorted(hits[i])


def verify(data):
    check(data["complete"] and data["rounds"] == ROUNDS and data["slots"] in (2, 4), "Wrong setting")
    n = data["slots"]
    check(data["min_free_mib"] >= 256 and data["ctx"] * n == 131072, "Bad memory or context")
    cases = data["cases"]
    for b in cases:
        check(b["selected"] == route(b["turn"], b.get("width", 0), data["reverse"]), "Bad order")
        check(len(b["rows"]) == n and b["ms"] > 0, "Missing return")
    if not data["generate"]:
        probe.summarize(data)
        for b in cases:
            if b["turn"] < 0:
                continue
            w = b["width"]
            if 17 <= w <= 32:
                check(b["hits"] and all(width == w for op, width in b["hits"]), "Unexpected evaluation split")
            else:
                check(not b["hits"], "Control touched a selected pipeline")
    else:
        check([b["turn"] for b in cases] == list(range(-2, ROUNDS)), "Bad order")
        for b in cases:
            check(sorted(r["slot"] for r in b["rows"]) == list(range(n)), "Wrong slots")
            check([r["input"] for r in b["rows"]] == [r["input"] for r in cases[0]["rows"]], "Feedback")
            for i, r in enumerate(b["rows"]):
                resident.validate_row(r, True)
                check(r["prompt"]+r["cached"] == data["length"]+11*i, "Bad length")
                if b["turn"] >= 0:
                    check(0 < r["prompt"] <= 512, "Unexpected cache miss")
            if b["turn"] >= 0:
                check(b["hits"] and all(17 <= width <= 32 for op, width in b["hits"]), "No measured verification")


def paired(a, b):
    for d in (a, b):
        verify(d)
    for field in ("slots", "files", "generate", "length"):
        check(a[field] == b[field], "Unmatched controls")
    check(a["reverse"] != b["reverse"], "Use opposite orders")
    groups = {"generation": (0,)} if a["generate"] else {
        "control": (8, 33), "narrow": (14, 16), "wide": (17, 20, 24, 28, 31, 32)}
    results = {}
    for label, widths_tested in groups.items():
        baseline, selected = [], []
        for u, v in zip(a["cases"], b["cases"], strict=True):
            if u["turn"] < 0 or u.get("width", 0) not in widths_tested:
                continue
            off, on = (v, u) if u["selected"] else (u, v)
            check(not off["selected"] and on["selected"], "Mismatched order")
            for r, s in zip(off["rows"], on["rows"], strict=True):
                check(r["input"] == s["input"] and r["slot"] == s["slot"], "Unmatched histories")
            baseline.append(off)
            selected.append(on)
        old_ms = [x["ms"] for x in baseline]
        new_ms = [x["ms"] for x in selected]
        rows = [(x, y) for p, q in zip(baseline, selected, strict=True)
                for x, y in zip(p["rows"], q["rows"], strict=True)]
        results[label] = dict(old=round(median(old_ms), 3), new=round(median(new_ms), 3), pairs=len(baseline),
            saved=round(median(x-y for x, y in zip(old_ms, new_ms, strict=True)), 3),
            wins=sum(y < x for x, y in zip(old_ms, new_ms, strict=True)),
            rows=len(rows), same_output=sum(r["output"] == s["output"] for r, s in rows),
            same_prompt=sum(r["prompt"] == s["prompt"] for r, s in rows))
        if a["generate"]:
            results[label]["accepted"] = [sum(r["accepted"] for r in col) for col in zip(*rows)]
        else:
            results[label]["same_top6"] = sum(r["top"] == s["top"] for r, s in rows)
    return results


def execute(a):
    d = dict(complete=False, profile="b390", target="spellbreak", slots=a.slots, rounds=ROUNDS, cases=[],
             checkpoints=6 if a.generate else 0, length=a.length if a.generate else probe.LENGTH,
             keep_idle=True, pattern="code", no_batch_gemm=False, generate=a.generate, reverse=a.reverse)
    if a.gpu_memory:
        d["gpu_process"] = {}
    a.out.mkdir(parents=True, exist_ok=False)

    def save():
        save_report(a.out/"run.json", d, indent=1)

    save()
    try:
        with paired_server(a, d) as (base, choose):
            (replies64 if a.generate else widths)(base, choose, d, save)
        log = (a.out/"server.log").read_text(encoding="utf8", errors="replace")
        inspect_log(log, d["cases"])
        d["dispatch"] = dict(saves=log.count("saving prompt with length"),
                             restores=log.count("prompt cache restore took"), retained=0, batch_gemm=[])
        verify(dict(d, complete=True))
        d["complete"] = True
    finally:
        save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path)
    action.add_argument("--compare", nargs=2, type=Path)
    parser.add_argument("--server", type=Path)
    parser.add_argument("--slots", type=int, choices=(2, 4), default=4)
    parser.add_argument("--length", type=int, default=4096, choices=(1024, 4096, 8192))
    parser.add_argument("--gpu-memory", action="store_true")
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    if args.compare:
        print(json.dumps(paired(*(json.loads(f.read_bytes()) for f in args.compare)), indent=2))
    else:
        execute(args)
