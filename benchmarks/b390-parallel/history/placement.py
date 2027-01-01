"""Join the mixed client reports to server slot timings without publishing local logs."""
import argparse
import json
from pathlib import Path
import re
from runpy import run_path

HERE = Path(__file__).resolve().parent
LENGTHS = run_path(str(HERE/"summary.py"))["LENGTHS"]
from scripts.compare import check
mixed = run_path(str(HERE.parent/"rc6"/"compare_tasks.py"))


def batches(trial):
    return (b for b in trial["batches"] if b["group"] in ("work2", "work4"))


def records(trial, path):
    wanted = {n: k for k, n in LENGTHS.items()}
    launches = []
    stats = {}
    task = re.compile(r"\bid +(\d+) \| task +(\d+) \| +(.+)$")
    prompt = re.compile(r"new prompt, n_ctx_slot = \d+, n_keep = \d+, task\.n_tokens = (\d+)\b")
    timing = re.compile(r"(prompt )?eval time = +([\d.]+) ms / +(\d+) tokens?\b")
    with path.open(encoding="utf8", errors="replace") as f:
        for line in f:
            m = task.search(line)
            if not m:
                continue
            key = int(m[1]), int(m[2])
            detail = m[3]
            start = prompt.match(detail)
            if start and int(start[1]) in wanted:
                check(key not in stats, "Repeated task identity")
                launches.append((key, wanted[int(start[1])]))
                stats[key] = {}
            elif key in stats and (t := timing.match(detail)):
                phase = "prompt" if t[1] else "decode"
                check(phase not in stats[key], "Repeated timing")
                stats[key][phase] = (int(t[3]), float(t[2]))
    remaining = iter(launches)
    visits = []
    for b in batches(trial):
        rows = b["rows"]
        current = [next(remaining, None) for _ in rows]
        check(None not in current and {v[1] for v in current} == {r["name"] for r in rows}, "Tasks do not match")
        which = [v[1] for v in current]
        for r in rows:
            pos = which.index(r["name"])
            key, name = current[pos]
            measured = stats[key]
            check(set(measured) == {"prompt", "decode"}, "Missing server timings")
            visits.append([pos, key[0], *measured["prompt"], *measured["decode"]])
    check(next(remaining, None) is None, "Extra launch")
    return visits


def verify(trial, visits):
    """Each task has a distinct full prompt length. Pair timings in client row order."""
    remaining = iter(visits)
    table = []
    for b in batches(trial):
        order = []
        rows = []
        for r in b["rows"]:
            entry = next(remaining, None)
            check(entry and len(entry) == 6, "Missing trace")
            pos, slot, prompt, pp, count, decode = entry
            check(type(pos) is int and type(slot) is int and 0 <= slot < trial["slots"], "Invalid placement")
            check(r["prompt"] + r["cached"] == LENGTHS[r["name"]], "Unexpected input length")
            check((prompt, count) == (r["prompt"], r["n"]), "Different server and client counts")
            check(abs(pp - r["pp_ms"]) <= .011 and abs(decode - r["decode_ms"]) <= .011,
                  "Different server and client timings")
            order.append(pos)
            rows.append((slot, prompt, r["ok"]))
        check(sorted(order) == list(range(len(rows))), "Invalid launch order")
        if b["repeat"] >= 0:
            table.append(rows)
    check(next(remaining, None) is None, "Extra trace")
    return table


def report(directory=None):
    table, archive = {}, {}
    if not directory:
        archive = json.loads((HERE/"mixed-trace.json").read_bytes())
    names, groups, warmup = mixed["SUITES"]["tasks"]
    requests, binaries = {}, {}
    for name in names:
        pair = mixed["load"](name)
        mixed["validate"](name, pair, groups, warmup, requests, binaries)
        for suffix, trial in zip(("", "-r"), pair, strict=True):
            tag = "rc6-" + name + suffix
            if directory:
                archive[tag] = records(trial, directory/tag/"server.log")
            table[tag] = verify(trial, archive[tag])
    check(set(archive) == set(table), "Unexpected runs")
    return archive if directory else table


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture", type=Path, help="print sanitized traces from a local measurement directory")
    print(json.dumps(report(p.parse_args().capture), separators=(",", ":")))
