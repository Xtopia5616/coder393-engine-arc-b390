"""Run four bundled Suite coding tasks on an already guarded candidate server.

Only point --suite at a trusted checkout. The independent Suite runs the
examples' checks in temporary copies under the current user account.
"""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from launcher import run
from scripts.compare import binary_id, check, check_idle, save_report, service

CASES = ("ledger", "queue", "ranges", "stream")
CHECKS = ([1], [1, 2], [3], [1, 2, 3])
FIELDS = ("case", "fixture", "ok", "status", "calls", "elapsedMs", "input", "output", "cached", "folds",
          "offloads", "recalls", "roles", "resumed", "stages", "completed", "repairs", "retries", "verdicts",
          "countedCalls", "countMismatches", "revision", "expectedChecks", "checks")


def retain(src, slots, jobs):
    check(src["schema"] == 1 and src["complete"] and src["mode"] == "suite" and src["runs"] == 1, "Partial run")
    check(src["model"] == "Coder393-Spellbreak" and src["effort"] == "low" and src["checkpoint"] == 2,
          "Wrong profile")
    check(src["quick"] and src["review"] and src["compact"] and not src["split"], "Wrong Suite mode")
    check(tuple(src["cases"]) == CASES and src["jobs"] == jobs and src["slots"] == slots, "Wrong job config")
    check(src["context"]*slots == 131072 and len(src["rows"]) == len(CASES), "Wrong context or sample count")
    group, = src["groups"]
    check(group["variant"] == "suite" and group["repeat"] == 0, "Wrong repeat")
    rows = {}
    for r in src["rows"]:
        check(r["repeat"] == 0 and r["variant"] == "suite" and r["case"] not in rows, "Duplicate or wrong repeat")
        rows[r["case"]] = {k: r[k] for k in FIELDS}
    return dict(node=src["node"], wall_ms=group["wallMs"], rows=[rows[k] for k in CASES])


def verify(d):
    n, jobs = d["slots"], d["jobs"]
    check(d["complete"] and n in (1, 2, 4) and jobs in (1, n), "Bad job count")
    check(d["ctx"]*n == 131072 and d["min_free_mib"] >= 256, "Server context or low memory")
    check(d["target"] == "spellbreak" and re.fullmatch("[0-9a-f]{40}", d["suite"]), "Missing provenance")
    check(d["wall_ms"] > 0 and re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+", d["node"]), "Missing timing or node")
    for name, expected, r in zip(CASES, CHECKS, d["rows"], strict=True):
        check(name == r["case"] and r["stages"] == len(expected) and r["expectedChecks"] == expected,
              "Demo stages changed")
        for k in ("revision", "fixture"):
            check(re.fullmatch("[0-9a-f]{64}", r[k]), "Missing hash")
        check(0 < r["elapsedMs"] <= d["wall_ms"] and len(r["roles"]) == r["calls"], "Missing calls")
        check(0 <= r["cached"] <= r["input"] and r["output"] >= 0, "Impossible token counts")
        check(0 <= r["countMismatches"] <= r["countedCalls"] <= r["calls"], "Invalid token measurements")
        check(type(r["ok"]) is bool and r["ok"] == (r["status"] == "verified"), "Inconsistent verdict")
        check(type(r["resumed"]) is bool and (not r["resumed"] or r["calls"] >= 2), "Invalid checkpoint")
        check(all(role in ("worker", "explorer", "reviewer") for role in r["roles"]), "Unexpected role")
        check(0 <= r["completed"] <= len(expected) and
              r["completed"] <= r["verdicts"] <= r["roles"].count("reviewer"), "Missing stage verdict")
        for c in r["checks"]:
            check(0 <= c["stage"] < len(expected) and type(c["ok"]) is bool, "Bad stage")
            check(all(type(rc) is int for rc in c["results"]), "Bad exit codes")
            if c["ok"]:
                check(c["results"] == [0]*expected[c["stage"]], "Missing successful checks")
            else:
                rc = c["results"]
                check(0 < len(rc) <= expected[c["stage"]] and all(v == 0 for v in rc[:-1]) and rc[-1] != 0,
                      "Missing or inconsistent failing exit code")
        if r["ok"]:
            check(r["completed"] == len(expected) and "reviewer" in r["roles"], "Missing review")
            check(r["checks"] and r["checks"][-1]["ok"] and r["checks"][-1]["stage"] == len(expected)-1,
                  "Missing last check")
            check({c["stage"] for c in r["checks"] if c["ok"]} == set(range(len(expected))), "Skipped stage")
    return {k: sum(r[k] for r in d["rows"]) for k in ("ok", "calls", "input", "output", "cached", "resumed",
                                                       "verdicts", "repairs", "retries", "countMismatches")}


def measure(a):
    check_idle()
    out = a.out.resolve()
    suite = a.suite.resolve()
    node = shutil.which("node")
    check(node and (suite/"scripts/bench.ts").is_file(), "Need Node and Suite sources")
    ref = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=suite, text=True).strip()
    names = ["examples", "scripts", "src", "package.json", "package-lock.json"]
    check(not subprocess.check_output(["git", "status", "--porcelain", "--", *names], cwd=suite),
          "Pin benchmark inputs to the recorded Suite sources")
    check(a.jobs in (1, a.slots), "Use one job or as many as there are slots")
    with socket.socket() as s:
        s.bind((run.HOST, 0))
        port = s.getsockname()[1]
    cmd, env = run.command(port=port, slots=a.slots, server=a.server, context=131072, spellbreak=True)
    run.validate_files(cmd, full=True)
    run.validate_parallel(cmd)
    out.mkdir(parents=True, exist_ok=False)
    home = out/"private"
    config = {**os.environ, "CODER393_HOME": str(home), "CODER393_LEASES": str(home/"leases")}
    info = dict(profile="b390", target="spellbreak", runtime=run.runtime_version(cmd[0]),
                files=binary_id(Path(cmd[0])), suite=ref, slots=a.slots, jobs=a.jobs, gpu_process={}, complete=False)
    args = [node, "scripts/bench.ts", "--mode", "suite", "--effort", "low", "--quick", "--checkpoint", "2",
            "--cases", ",".join(CASES), "--port", str(port), "--jobs", str(a.jobs), "--slots", str(a.slots),
            "--out", str(out/"suite")]
    try:
        with service(cmd, env, out/"server.log", info):
            with (out/"client.log").open("xb") as log:
                result = subprocess.run(args, cwd=suite, env=config, stdout=log, stderr=subprocess.STDOUT)
            src = json.loads((out/"suite/run.json").read_bytes())
            check(src["runtime"] is None, "Unexpected managed server")
            info.update(retain(src, a.slots, a.jobs))
        info["totals"] = verify(dict(info, complete=True))
        check(result.returncode == int(info["totals"]["ok"] != len(CASES)), "Unexpected client exit")
        info["complete"] = True
        print(info["runtime"], info["slots"], info["jobs"], info["wall_ms"], info["totals"], flush=True)
    finally:
        save_report(out/"run.json", info, indent=1)
    return result.returncode


PROFILES = {
    "daily-j1": (1, 1, "1.0.2"),
    "single-j1": (1, 1, "1.1.0-rc.6"),
    "dual-j1": (2, 1, "1.1.0-rc.6"),
    "base4-dual-j2": (2, 2, "1.1.0-rc.4"),
    "dual-j2": (2, 2, "1.1.0-rc.6"),
    "quad-j4": (4, 4, "1.1.0-rc.6"),
    "base4-quad-j4": (4, 4, "1.1.0-rc.4"),
}


def report():
    rows = {}
    source = None
    files = {}
    for suffix, (n, jobs, runtime) in PROFILES.items():
        for order in ("", "-r"):
            name = "rc6-" + suffix + order
            d = json.loads((HERE/(name+".json")).read_bytes())
            check((d["slots"], d["jobs"], d["runtime"]) == (n, jobs, runtime), "Unexpected profile")
            check(d["files"] == files.setdefault(runtime, d["files"]), "Changed engine components")
            totals = verify(d)
            check(totals == d["totals"], "Stale run totals")
            fixture = [d["node"], d["suite"], [r["fixture"] for r in d["rows"]]]
            if source is None:
                source = fixture
            check(fixture == source, "Changed demo, Suite revision or Node")
            rows[name] = dict(totals, wall_ms=d["wall_ms"], failed=[r["case"] for r in d["rows"] if not r["ok"]],
                              durations=[r["elapsedMs"] for r in d["rows"]])
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--report", action="store_true", help="check the saved runs without loading a model")
    p.add_argument("--server", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--suite", type=Path)
    p.add_argument("--slots", type=int, choices=(1, 2, 4))
    p.add_argument("--jobs", type=int, choices=(1, 2, 4))
    args = p.parse_args()
    if args.report:
        print(json.dumps(report(), indent=1))
    else:
        if not all((args.out, args.server, args.suite, args.slots, args.jobs)):
            p.error("measurement requires --out --suite --server --slots --jobs")
        raise SystemExit(measure(args))
