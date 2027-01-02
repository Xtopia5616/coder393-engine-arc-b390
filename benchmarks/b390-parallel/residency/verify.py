"""Recheck the protocol, compare input/output hashes and aggregate complete runs."""
import json
import math
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parent
FIXED = [
    ("prefill", 1536), ("append16", 1552), ("append128", 1680), ("append16", 1696),
    ("append192", 1888), ("append16", 1904), ("edit128", 1904), ("edit352", 1904),
    ("editAllSuffix", 1904), ("revisit", 1904), ("backToOriginal", 1536),
    ("append16", 1552), ("append128", 1680),
]
ROTATION = [(f"visit{turn}-{i}", 768+n) for turn, n in enumerate([0, 16, 96, 112]) for i in range(2)]
ROTATION += [("long", 3072), ("longAppend", 3088), ("longEdit", 3072),
             ("longEdit512", 3072), ("longRevisit", 3072)]


def check(value, name):
    if not value:
        raise ValueError(name)


def digest(value):
    return isinstance(value, str) and bool(re.fullmatch("[a-f0-9]{64}", value))


def validate(data):
    slots = data["slots"]
    check(type(slots) is int and slots in (2, 4) and data["ctx"]*slots == data["context"] == 65536, "Bad context")
    check(data["cacheMiB"] == 256 and data["checkpoints"] in (2, 3, 4, 6)
          and data["batchTokens"] in (256, 512), "Bad settings")
    check(type(data["keepIdle"]) is bool and data["profile"] == "b390", "Bad mode")
    check(isinstance(data["runtime"], str) and data["runtime"], "Missing version")
    check(len(data["files"]) == 9 and all(digest(x) for x in data["files"].values()), "Bad runtime")
    check(data["workload"] in ("fixed", "rotation"), "Bad workload")
    plan = FIXED if data["workload"] == "fixed" else ROTATION
    cases = data["cases"]
    if data["complete"] is True:
        check("reason" not in data and len(cases) == len(plan) and data["min_free_mib"] >= 256, "Incomplete run or RAM stop")
    else:
        check(data["complete"] is False and len(cases) <= len(plan) and
              data.get("reason") == "physical RAM guard" and 0 <= data["min_free_mib"] < 256, "Unaccounted stop")
    check(all(type(data[k]) is int and data[k] > 0 for k in ("samples", "peakPrivate", "peakRSS")),
          "No memory readings")
    linked = {}
    for i, case in enumerate(cases):
        name, length = plan[i]
        check(name == case["phase"] and len(case["rows"]) == slots, "Bad phase or width")
        check(math.isfinite(case["ms"]) and case["ms"] > 0, "Bad time")
        for slot, r in enumerate(case["rows"]):
            check(r["slot"] == slot and r["n"] == 8, "Slot mismatch or short generation")
            check(all(type(r[k]) is int and r[k] >= 0 for k in ("accepted", "proposed", "prompt", "cached"))
                  and r["accepted"] <= r["proposed"], "Bad token count")
            check(all(math.isfinite(r[k]) and r[k] >= 0 for k in ("pp", "decode")), "Bad model timing")
            check(digest(r["input"]) and digest(r["output"]), "Invalid fingerprint")
            check(r["prompt"] + r["cached"] == length+11*slot and r["prompt"] > 0, "Bad input count")
            first = ({9:5, 10:0, 11:1, 12:2} if plan is FIXED else {12:8}).get(i, i)
            check(linked.setdefault((slot, first), r["input"]) == r["input"], "Wrong revisit")
    return cases


def compare(named):
    reference = {}
    results = {}
    build = None
    for tag, data in named.items():
        cases = validate(data)
        if build is None:
            build = data["files"], data["runtime"]
        check((data["files"], data["runtime"]) == build, "Changed runtime")
        group = data["workload"], data["slots"]
        baseline = reference.get(group)
        if baseline is None:
            check(data["complete"] and not data["keepIdle"] and data["checkpoints"] == 6
                  and data["batchTokens"] == 512, "Need a baseline first")
            reference[group] = baseline = data
        same = tokens = 0
        for c, b in zip(cases, baseline["cases"]):
            for r, y in zip(c["rows"], b["rows"], strict=True):
                check(r["input"] == y["input"], "Inputs differ")
                same += int(r["output"] == y["output"])
                tokens += r["prompt"]
        append = [c for c in cases if c["phase"].startswith("append" if group[0] == "fixed" else "visit")]
        results[tag] = dict(
            complete=data["complete"], requests=len(cases)*group[1], same=same, prompt=tokens,
            seconds=round(sum(c["ms"] for c in cases)/1000, 3),
            firstPart=round(sum(c["ms"] for c in append)/1000, 3),
            peakMiB=round(data["peakPrivate"]/1024, 1), minFree=data["min_free_mib"],
        )
    return results


def projects(groups):
    """Check the two archived Suite batches, including every interrupted attempt."""
    names = ["ledger", "queue", "ranges", "stream"]
    check(set(groups) == {"two", "four"}, "Missing project batch")
    fixtures = {}
    summary = {}
    for key, attempts in groups.items():
        previous = {}
        stops = []
        for i, a in enumerate(attempts):
            finished = i == len(attempts)-1
            slots = a["slots"]
            check(a["demos"] == names and [r["name"] for r in a["rows"]] == names, "Changed projects")
            check(a["resumed"] == (i > 0) and a["code"] == (0 if finished else 3), "Bad resume")
            check(a["cacheMiB"] == 256 and a["batchTokens"] == 512 and a["totalContext"] == slots*16384,
                  "Changed slot budget")
            profile = (4, 2, False) if key == "two" else (4, 4, True)
            if key == "four" and finished:
                profile = (1, 6, False)
            check((slots, a["checkpoints"], a["keepIdle"]) == profile, "Changed project configuration")
            check(0 < a["jobs"] <= slots and a["samples"] == sum(a["active"].values()) > 0 and
                  all(0 <= int(j) <= a["jobs"] and count > 0 for j, count in a["active"].items()), "Bad overlap")
            check(math.isfinite(a["elapsed_s"]) and a["elapsed_s"] > 0, "Bad project time")
            states = [r["status"] for r in a["rows"]]
            check(states == a["status"] and set(states) <= {"paused", "verified"} and
                  states.count("verified") == a["completed"], "Bad completion count")
            for row in a["rows"]:
                roles = row["roles"]
                check(row["calls"] == len(roles), "Bad role count")
                if row["status"] == "verified":
                    check(roles and roles[-1] == "reviewer" and row["checks"] > 0, "Missing review")
                if i:
                    old = previous[row["name"]]
                    check(old["roles"] + row["appended"] == roles, "Lost history")
                    skipped = old["status"] == "verified"
                    check(bool(row.get("skippedComplete")) == skipped, "Skipped wrong task")
                    if skipped:
                        check(all(old[k] == row[k] for k in ("status", "stage", "checks", "edits", "roles")),
                              "Repeated a finished task")
                previous[row["name"]] = row
            if finished:
                check(a["completed"] == 4 and "guardMiB" not in a, "Unfinished batch")
            else:
                check(a["completed"] < 4 and 0 <= a["guardMiB"] < 256, "Bad RAM stop")
                stops.append(a["guardMiB"])
        check(attempts and stops, "Missing interrupted attempt")
        for name, p in zip(names, attempts[-1]["projects"], strict=True):
            check(p["demo"] == name and p["ok"] is True and p["calls"] == previous[name]["calls"] and
                  p["checks"] == previous[name]["checks"], "Wrong project result")
            check(all(digest(p[k]) for k in ("fixture", "checker", "revision")), "Bad project digest")
            check(len(p["extra"]) == 5 and all(v is True for v in p["extra"].values()), "Failed extra check")
            sig = p["fixture"], p["checker"], set(p["extra"])
            check(fixtures.setdefault(name, sig) == sig, "Changed external checks")
            if name == "stream":
                check(digest(p["marker"]["checker"]) and p["marker"]["code"] == 0 and
                      fixtures.setdefault("marker", p["marker"]["checker"]) == p["marker"]["checker"],
                      "Failed UTF-8 marker")
        summary[key] = dict(completed=[a["completed"] for a in attempts], stops=stops,
                            calls=[r["calls"] for r in previous.values()])
    return summary


def main():
    paths = list(map(Path, sys.argv[1:]))
    if paths:
        records = {str(path): json.loads(path.read_bytes()) for path in paths}
        check(len(records) == len(paths), "Repeated input path")
    else:
        records = json.loads((ROOT/"samples.json").read_bytes())
        print("projects", json.dumps(projects(json.loads((ROOT/"projects.json").read_bytes()))))
    results = compare(records)
    print(len(results), "runs,", sum(r["complete"] for r in results.values()), "complete,",
          sum(r["requests"] for r in results.values()), "requests")
    for name, numbers in results.items():
        print(name, json.dumps(numbers))


if __name__ == "__main__":
    main()
