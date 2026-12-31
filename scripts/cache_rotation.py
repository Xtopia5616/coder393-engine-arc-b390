"""Measure prompt-cache turnover with more independent conversations than physical slots."""
import argparse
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
from scripts.report_parallel import cache_activity
from scripts.compare import binary_id, cache_pack_mode, check, check_idle, save_report, service
from scripts.probe_slots import post, together

LENGTHS = (4096, 8192, 16384)
EDITS = (0, 8, 64, 256)


def render(history, group, slot, turn, edit, change_slot=None):
    """Keep the prefix unique to this conversation. No model output becomes input."""
    ids = history.copy()
    ids[0] = 1000 + 4*group + slot
    if change_slot == slot:
        left, right = len(ids)//4, len(ids)//2
        ids[left:right] = reversed(ids[left:right])
    if edit:
        ids[-edit] = 2000 + turn
    return ids


def summarize(data):
    n, groups, rounds = data["slots"], data["groups"], data["rounds"]
    length, edit = data["length"], data["edit_tail"]
    check(data["complete"] is True and data["target"] == "spellbreak", "Incomplete or wrong target")
    check(n in (2, 4) and data["ctx"]*n == 131072, "Invalid slots or context")
    joint = data.get("joint", False)
    change = data.get("change_slot")
    check(type(joint) is bool and (change is None or joint and type(change) is int and 0 <= change < n),
          "Invalid array or changed history")
    check(length in LENGTHS and edit in EDITS and 2 <= groups <= 6 and 1 <= rounds <= 6, "Invalid schedule")
    check(len(data["cases"]) == groups*(rounds + 1), "Missing request batch")
    limit = resident.cache_budget(data)
    trace = data["dispatch"]
    cache = trace["prompt_cache"]
    check(cache["limit_mib"] == limit and 0 < cache["peak_mib"] <= limit, "Wrong cache limit or peak")
    activity = cache_activity(data)
    check(activity is not None, "Missing cache diagnostics")
    positions, inputs, rankings = {}, {}, {}
    timings, fresh, hits, maximum = [], [], [], []
    for turn in range(rounds+1):
        wall, recomputed, reused, worst = 0, 0, 0, 0
        for group in range(groups):
            b = data["cases"][turn*groups + group]
            check((b["turn"], b["group"]) == (turn, group), "Invalid batch order")
            check(math.isfinite(b["ms"]) and b["ms"] > 0, "Invalid elapsed time")
            wall += b["ms"]
            actual = [r["slot"] for r in b["rows"]]
            check((sorted(actual) if joint else actual) == list(range(n)), "Missing or swapped slot")
            for i, r in enumerate(b["rows"]):
                resident.validate_row(r, False)
                size = length + 11*i
                check(r["cached"] + r["prompt"] == size and r["prompt"] > 0, "Incorrect prompt size")
                check(turn > 0 or r["cached"] == 0, "Initial prompt unexpectedly reused")
                if edit:
                    check(r["prompt"] >= edit, "Reused a changed token")
                cell = (group, i, turn if edit else 0)
                check(r["input"] == positions.setdefault(cell, r["input"]), "Prompt changed between visits")
                key = (turn, group, i)
                inputs[key] = r["input"]
                rankings[key] = r["top"]
                recomputed += r["prompt"]
                reused += int(r["cached"] > 0)
                worst = max(worst, r["prompt"])
        timings.append(wall)
        fresh.append(recomputed)
        hits.append(reused)
        maximum.append(worst)
    check(len(set(positions.values())) == len(positions), "Prompts must be distinct")
    report = dict(runtime=data["runtime"], slots=n, conversations=n*groups, length=length, edit_tail=edit,
                  joint=joint, change_slot=change,
                  cache_ram_mib=limit, cache_peak_mib=cache["peak_mib"], **activity,
                  initial_ms=round(timings[0], 3),
                  return_ms=round(median(timings[1:]), 3), visits_ms=[round(t, 3) for t in timings[1:]],
                  recomputed=fresh[1:], max_prompt=maximum[1:], hits=hits[1:])
    return inputs, rankings, report


def compare(trials):
    check(bool(trials), "No measurements")
    ref = None
    output = []
    for data in trials:
        inputs, scores, stats = summarize(data)
        if ref is None:
            ref = inputs, scores
        check(inputs == ref[0], "Request digests differ")
        for group, initial in (("initial", True), ("returns", False)):
            pairs = [(a, ref[1][k]) for k, a in scores.items() if (k[0] == 0) == initial]
            stats[group] = dict(rows=len(pairs), same_first=sum(a[0][0] == b[0][0] for a, b in pairs),
                                same_top6=sum(a == b for a, b in pairs))
        output.append(stats)
    return output


def compare_peers(trials):
    """Score unchanged rows only when both runs replay the same physical layout."""
    check(len(trials) >= 2, "Need an array control and at least one changed history")
    control, *changes = trials
    base, scores, ref = summarize(control)
    check(ref["joint"] and ref["change_slot"] is None, "First run must be an unchanged array")

    def geometry(d):
        return [[(r["slot"], r["cached"], r["prompt"]) for r in b["rows"]] for b in d["cases"]]

    out = []
    for d in changes:
        inputs, ranks, stats = summarize(d)
        slot = stats["change_slot"]
        check(slot is not None and inputs.keys() == base.keys(), "Missing changed history")
        check(geometry(d) == geometry(control), "Different slot, history or batch width")
        check(all((v != base[k]) == (k[2] == slot) for k, v in inputs.items()), "Wrong changed rows")
        pairs = [(r, scores[k]) for k, r in ranks.items() if k[2] != slot and k[0] > 0]
        out.append(dict(changed=slot, rows=len(pairs),
                        same_first=sum(a[0][0] == b[0][0] for a, b in pairs),
                        same_top6=sum(a == b for a, b in pairs)))
    return out


def joint_results(base, queries):
    """One array request fixes admission order. Physical slot IDs may permute."""
    payload = dict(queries[0], prompt=[q["prompt"] for q in queries])
    del payload["id_slot"]
    replies = post(base, "/completion", payload)
    check(isinstance(replies, list) and len(replies) == len(queries), "Missing array result")
    replies.sort(key=lambda r: r["index"])
    check([r["index"] for r in replies] == list(range(len(queries))), "Bad array order")
    return replies


def execute(a):
    check_idle()
    with socket.socket() as sock:
        sock.bind((run.HOST, 0))
        port = sock.getsockname()[1]
    cmd, env = run.command(port=port, server=a.server, slots=a.slots, context=131072, spellbreak=True,
                           cache_ram=a.cache_ram)
    cache_pack_mode(env, a.cache_pack)
    run.validate_files(cmd, full=True)
    run.validate_parallel(cmd)
    a.out.mkdir(parents=True, exist_ok=False)
    data = dict(profile="b390", runtime=run.runtime_version(cmd[0]), files=binary_id(Path(cmd[0])),
                slots=a.slots, target="spellbreak", length=a.length, groups=a.groups, rounds=a.rounds,
                cache_ram_mib=int(cmd[cmd.index("--cache-ram")+1]),
                edit_tail=a.edit_tail, cache_pack=a.cache_pack, cases=[], complete=False)
    if a.joint:
        data.update(joint=True, change_slot=a.change_slot)
    if a.gpu_memory:
        data["gpu_process"] = {}

    def save():
        save_report(a.out/"run.json", data, indent=1)

    save()
    try:
        with service(cmd, env, a.out/"server.log", data) as (_, base):
            histories = [resident.history(base, a.length, i) for i in range(a.slots)]
            for turn in range(a.rounds+1):
                for group in range(a.groups):
                    queries = [resident.request(i, render(h, group, i, turn, a.edit_tail, a.change_slot), 1)
                               for i, h in enumerate(histories)]
                    start = time.perf_counter()
                    replies = joint_results(base, queries) if a.joint else together(base, queries)
                    elapsed = 1000*(time.perf_counter() - start)
                    if a.joint:
                        queries = [dict(q, id_slot=r["id_slot"]) for q, r in zip(queries, replies, strict=True)]
                    rows = [resident.result(q, r) for q, r in zip(queries, replies, strict=True)]
                    data["cases"].append(dict(turn=turn, group=group, ms=round(elapsed, 3), rows=rows))
                    save()
                    print(turn, group, round(elapsed), [r["prompt"] for r in rows], flush=True)
        result = compare([dict(data, complete=True)])
        data["complete"] = True
        print(json.dumps(result))
    finally:
        save()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    action = p.add_mutually_exclusive_group(required=True)
    action.add_argument("--out", type=Path, help="new benchmark directory")
    action.add_argument("--compare", type=Path, nargs="+", help="recompute reports without loading the model")
    action.add_argument("--compare-peers", type=Path, nargs="+", help="check unchanged histories in array runs")
    p.add_argument("--joint", action="store_true", help="one array call per batch instead of independent clients")
    p.add_argument("--change-slot", type=int, help="alter one logical history in each --joint array (zero based)")
    p.add_argument("--slots", type=int, choices=(2, 4), default=4)
    p.add_argument("--groups", type=int, choices=range(2, 7), default=3, help="groups of independent histories")
    p.add_argument("--rounds", type=int, choices=range(1, 7), default=3, help="visits after the cold passes")
    p.add_argument("--length", type=int, choices=LENGTHS, default=4096)
    p.add_argument("--edit-tail", type=int, choices=EDITS, default=0,
                   help="change one token this far from the end on each visit")
    p.add_argument("--cache-ram", type=int, choices=run.CACHE_RAM_MIB, default=run.CACHE_RAM_MIB[-1])
    p.add_argument("--cache-pack", choices=("auto", "off", "audit"), default="auto",
                   help="benchmark the normal policy, disable packing or check every encoded checkpoint byte")
    p.add_argument("--server", type=Path)
    p.add_argument("--gpu-memory", action="store_true")
    a = p.parse_args()
    if a.change_slot is not None and not (a.joint and 0 <= a.change_slot < a.slots):
        p.error("--change-slot requires --joint and an existing history")
    if a.compare or a.compare_peers:
        analyze = compare_peers if a.compare_peers else compare
        print(json.dumps(analyze([json.loads(f.read_bytes()) for f in (a.compare or a.compare_peers)]), indent=2))
    else:
        execute(a)


if __name__ == "__main__":
    main()
