"""Reproduce the shared six-step window on code and mixed continuations."""
import argparse
import json
from pathlib import Path
import socket
from statistics import median
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"gemm"))
from compare_logits import fetch, first_window, trace
from launcher import run
from scripts import resident
from scripts.compare import binary_id, check, check_idle, digest, save_report, service
from scripts.concurrency import CASES
from scripts.probe_slots import post


def prompts(base, n, length, mixed):
    histories = [resident.history(base, length, k) for k in range(n)]
    if mixed:
        for k, topic in ((1, "lantern"), (3, "daily")):
            if k < n:
                suffix = "\n\n续写下面这段话。\n" + CASES[topic][2]
                ids = post(base, "/tokenize", dict(content=suffix, parse_special=True, add_special=False))["tokens"]
                text = f"Project {k} log: \n" + "".join(
                    f"test module {k}/{j:04d} passed in {(k+19)*(j+7)%71} ms.\n"
                    for j in range(max(1024, length//12)))
                prefix = post(base, "/tokenize", dict(content=text, parse_special=True, add_special=False))["tokens"]
                size = length + 11*k - len(ids)
                check(0 < size <= len(prefix), "Not enough filler")
                histories[k] = prefix[:size] + ids
    return histories


def summarize(d):
    n = d["slots"]
    check(n in (2, 4) and d["ctx"]*n == 131072 and d["min_free_mib"] >= 256, "Wrong service")
    check(len(d["observations"]) == 10, "Missing observations")
    out = {}
    for ranked in (False, True):
        costs, changes = [], []
        drops = speed = full = poor = eligible = 0
        replies = set()
        for i, row in enumerate(d["observations"]):
            if i < 2 or bool((i-2) % 4 in (1, 2)) != ranked:
                continue
            check(bool(row["ranks"]) == ranked, "Unexpected score mode")
            check(len(row["rows"]) == len(row["rounds"]) == n, "Missing slots")
            check(sorted(x["slot"] for x in row["rows"]) == list(range(n)), "Lost slot")
            for k, answer in enumerate(row["rows"]):
                check(answer["n"] == 64 and 0 < answer["prompt"] <= 512, "Unexpected length")
                check(answer["prompt"] + answer["cached"] == d["length"] + 11*k, "Bad prompt")
                check(answer["input"] == d["observations"][0]["rows"][k]["input"], "Feedback into prompt")
            costs.append(row["ms"])
            changes.append(sum(len(events) for events in row["rounds"]))
            replies.add(tuple(x["output"] for x in row["rows"]))
            for events in row["rounds"]:
                check(all(len(e) == 9 and 0 <= e[7] <= n for e in events), "Missing batch width")
                w = first_window(events)
                # Only compare windows with other drafters for all six steps.
                if not w or any(e[7] < 2 for e in events[:6]):
                    continue
                check(all(e[8] == int(not d["off"]) for e in events[:6]), "Wrong selection")
                full += 1
                slow_only = w["slow"] and not w["poor"]
                eligible += slow_only
                speed += slow_only and w["next"] == 4
                drops += w["next"] == 4
                poor += w["poor"]
                check(w["next"] == (4 if w["poor"] or (d["off"] and w["slow"]) else 6),
                      "Unexpected feedback")
        out["scored" if ranked else "plain"] = dict(ms=round(median(costs), 2), rounds=sum(changes),
            full=full, slow_only=eligible, speed_drop=speed, poor=poor, drops=drops, outputs=len(replies))
    return out


def compare(a, b):
    check(a["off"] and not b["off"], "Expected old feedback, then shared feedback")
    for k in ("slots", "length", "files", "mixed", "runtime"):
        check(a[k] == b[k], "Unmatched run")
    result = {"old": summarize(a), "new": summarize(b)}
    for label in ("plain", "scored"):
        count = matched = slots = ranks = drafts = 0
        deltas = []
        for i, (x, y) in enumerate(zip(a["observations"], b["observations"], strict=True)):
            if i < 2 or bool(x["ranks"]) != (label == "scored"):
                continue
            deltas.append(100*(1-y["ms"]/x["ms"]))
            for k, (u, v) in enumerate(zip(x["rows"], y["rows"], strict=True)):
                check(u["input"] == v["input"], "Different input")
                count += 1
                slots += u["slot"] == v["slot"]
                matched += u["output"] == v["output"]
                drafts += (u["proposed"], u["accepted"]) == (v["proposed"], v["accepted"])
                if label == "scored":
                    ranks += x["ranks"][k] == y["ranks"][k]
        result[label] = dict(rows=count, same=matched, slots=slots, ranks=ranks, drafts=drafts,
                             saving=round(median(deltas), 2))
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--slots", type=int, required=True, choices=(2, 4))
    p.add_argument("--server", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--length", type=int, required=True)
    p.add_argument("--mixed", action="store_true")
    p.add_argument("--off", action="store_true")
    a = p.parse_args()
    check(4096 <= a.length <= 131072//a.slots - 512, "Length")
    check_idle()
    a.out.mkdir(parents=True, exist_ok=False)
    with socket.socket() as sock:
        sock.bind((run.HOST, 0))
        port = sock.getsockname()[1]
    cmd, env = run.command(port=port, context=131072, slots=a.slots, spellbreak=True, server=a.server)
    cmd.append("--no-cache-idle-slots")
    env["CODER_V3_TRACE"] = "1"
    flag = "CODER_B390_NO_SHARED_FEEDBACK"
    check(run._feature(Path(cmd[0]), flag.encode(), "llama-server-impl.dll"), "Wrong experimental runtime")
    if a.off:
        env[flag] = "1"
    check((flag in env) == a.off and "CODER_B390_PAR_CAP" not in env, "Unexpected profile")
    run.validate_files(cmd, full=True)
    run.validate_parallel(cmd)
    log = a.out/"server.log"
    path = a.out/"run.json"
    d = dict(runtime=run.runtime_version(cmd[0]), complete=False, profile="b390", target="spellbreak", slots=a.slots,
             length=a.length, files=binary_id(Path(cmd[0])), off=a.off, mixed=a.mixed, observations=[])
    save_report(path, d)
    try:
        with service(cmd, env, log, d) as (_, base):
            histories = prompts(base, a.slots, a.length, a.mixed)
            for i in range(10):
                marker = log.stat().st_size
                ranked = i >= 2 and (i-2)%4 in (1, 2)
                start = time.perf_counter()
                rows, scores = fetch(base, histories, ranked)
                ms = round(1000*(time.perf_counter()-start), 3)
                steps = trace(log, marker, rows, shared=True)
                for row in rows:
                    del row["ids"]
                ranks = [digest(json.dumps(s).encode()) for s in scores]
                d["observations"].append(dict(rows=rows, ms=ms, rounds=steps, ranks=ranks))
                print(i-2, ranked, ms, [r["accepted"] for r in rows], flush=True)
                save_report(path, d)
        d["summary"] = summarize(d)
        d["complete"] = True
    finally:
        save_report(path, d)


if __name__ == "__main__":
    main()
