"""Compare the final draft block in the release runtime at several generation limits."""
import argparse
import json
from pathlib import Path
import runpy
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from scripts import probe_run
from scripts.compare import check

driver = runpy.run_path(str(HERE.parent / "turns/gated_tail.py"))
THRESHOLD = 3


def verify(d):
    check(d["runtime"] == "1.1.0-rc.6" and d["mode"] in ("short", "long"), "Wrong trial")
    check(d["threshold"] == (0 if d["no_draft_tail"] else THRESHOLD), "Control mismatch")
    driver["verify"](d)
    rows = {line[r["slot"]]: r for line, case in zip(d["tasks"], d["cases"], strict=True)
            for r in case["rows"]}
    for slot, task, _, _, left in d["tails"]:
        r = rows[task]
        check(r["slot"] == slot and r["n"] >= 8 and left <= r["n"] - 3 and r["accepted"] > 0,
              "Before first accepted block")


def compare(a, b):
    for d in (a, b):
        verify(d)
    check(a["files"] == b["files"] and a["slots"] == b["slots"] and a["mode"] == b["mode"],
          "Inconsistent controls")
    check(a["no_draft_tail"] and not b["no_draft_tail"], "Need off followed by on")
    return driver["compare"]([a, b])


def placement(a, b):
    """Separate physical slot changes from logical output changes."""
    compare(a, b)
    count = off_moves = on_moves = moved = changed_on_move = changed_in_place = 0
    same, same_slots = [], []
    for x, y in zip(a["cases"], b["cases"], strict=True):
        if x["turn"] < 0:
            continue
        equal_slots = equal_tokens = True
        for i, (u, v) in enumerate(zip(x["rows"], y["rows"], strict=True)):
            count += 1
            off_moves += u["slot"] != i
            on_moves += v["slot"] != i
            other = u["slot"] != v["slot"]
            changed = u["output"] != v["output"]
            moved += other
            changed_on_move += other and changed
            changed_in_place += not other and changed
            equal_slots &= not other
            equal_tokens &= not changed
        if equal_tokens:
            same.append((x["ms"], y["ms"]))
            if equal_slots:
                same_slots.append(same[-1])

    def elapsed(pairs):
        return [len(pairs), sum(x > y for x, y in pairs),
                round(sum(x for x, _ in pairs)/1000, 3), round(sum(y for _, y in pairs)/1000, 3)]

    return dict(rows=[count, off_moves, on_moves, moved, changed_on_move, changed_in_place],
                same=elapsed(same), same_slots=elapsed(same_slots))


def finish(log, data):
    data["tails"] = driver["dispatch"](log)
    data["tasks"] = driver["tasks"](log, data["slots"])
    complete = dict(data, complete=True)
    verify(complete)
    return driver["compare"]([complete])[0]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_mutually_exclusive_group(required=True)
    command.add_argument("--out", type=Path)
    command.add_argument("--compare", nargs=2, type=Path)
    parser.add_argument("--server", type=Path)
    parser.add_argument("--slots", type=int, choices=(2, 4), default=2)
    parser.add_argument("--mode", choices=("short", "long"), default="short")
    parser.add_argument("--off", action="store_true")
    args = parser.parse_args()
    if args.compare:
        a, b = (json.loads(p.read_bytes()) for p in args.compare)
        print(json.dumps(dict(limits=compare(a, b), placement=placement(a, b)), indent=2))
    else:
        args.rounds = 2
        args.length = 512

        def exercise(base, data, save):
            driver["experiment"](args, base, data, save)

        probe_run.measure(args, "no_draft_tail", exercise, finish, trace=True, mode=args.mode,
                          length=args.length, rounds=args.rounds, forced_ids=[],
                          threshold=0 if args.off else THRESHOLD)
