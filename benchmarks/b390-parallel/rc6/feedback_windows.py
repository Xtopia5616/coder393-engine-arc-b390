"""Reconstruct the first six recorded DFlash rounds even when copy attempts intervene."""
from collections import Counter
import json
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
driver = runpy.run_path(str(HERE.parent / "turns/feedback.py"))
check = driver["check"]


def decision(events, off):
    # The server skips policy.record for a wide copy. A width imposed
    # by a peer or the remaining output budget is not the slot's cap.
    # This probe always starts at six and stays in one depth band.
    counted = []
    for pos, event in enumerate(events, 1):
        depth, selected, proposed, committed, elapsed, baseline, after, peers, shared = event
        check(all(type(v) is int for v in event), "Noninteger trace")
        check(0 <= proposed <= 15 and elapsed > 0 and committed > 0, "Invalid trace")
        check(not any(events[0][0] < b <= depth for b in (8192, 32768, 65536, 98304)), "Depth band changed")
        if selected == 6 and proposed <= 6:
            check(peers > 0 and shared == int(not off and peers > 1), "Bad feedback switch")
            counted.append(event)
        if len(counted) == 6:
            w = driver["first_window"](counted)
            busy = all(e[7] > 1 for e in counted)
            expected = 4 if w["poor"] or (w["slow"] and (off or not busy)) else 6
            check(after == expected, "Unexpected decision")
            return dict(step=pos, busy=busy, poor=w["poor"], slow=w["slow"] and not w["poor"], drop=after == 4)
        check(after == 6, "Policy changed before six counted rounds")
    return None


def tally(data):
    check(driver["summarize"](data) == data["summary"], "Stale summary")
    stats = Counter()
    for obs in data["observations"][2:]:
        for row, events in zip(obs["rows"], obs["rounds"], strict=True):
            depth = row["prompt"] + row["cached"]
            for event in events:
                check(event[0] == depth, "Missing or reordered round")
                check(1 <= event[3] <= event[2] + 1 and event[4] > 0, "Invalid committed length")
                depth += event[3]
            # The first token comes from prefill. Each subsequent step
            # contributes one sample in addition to the accepted proposals.
            check(sum(e[3] for e in events) == row["n"] - 1, "Incomplete trace")
            check(sum(e[2] for e in events) == row["proposed"] and
                  sum(e[3] - 1 for e in events) == row["accepted"], "Mismatched draft totals")
            result = decision(events, data["off"])
            stats["requests"] += 1
            if result is None:
                stats["incomplete"] += 1
            else:
                stats["first" if result["step"] == 6 else "later"] += 1
                for key in ("busy", "poor", "slow", "drop"):
                    stats[key] += int(result[key])
    return dict(stats)


def report():
    return {p.stem: tally(json.loads(p.read_bytes()))
            for folder in (HERE, HERE.parent / "turns") for p in sorted(folder.glob("*-feedback-*.json"))}


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
