"""Check the two-slot array probes without starting a model or executing its answers."""
from hashlib import sha256
import json
import math
from pathlib import Path
from runpy import run_path

HERE = Path(__file__).resolve().parent
probe = run_path(str(HERE/"probe.py"))
from scripts.compare import BATCH_SWITCHES, check
explain = run_path(str(HERE.parent/"rc6"/"compare_tasks.py"))["explain_failures"]
LENGTHS = {"work-invoice": 4377, "work-lock": 4423, "work-market": 4303, "work-audio_upload": 4539}
EMPTY = sha256(b"").hexdigest()


# Within one server run, allow each paired observation to enter once.
# The final repeat follows a forced cold read and has no adjacent peer.
def repeatability(positions):
    result = {}
    for phase in ("repeat", "return", "uncached"):
        a, b = [i for i, item in enumerate(probe["SCHEDULE"]) if item[0] == phase][:2]
        pairs = []
        for name in probe["CODE"]:
            layout, x = positions[a, name]
            after, y = positions[b, name]
            check(x["request"] == y["request"], "Changed input in repeat")
            if layout == after:  # layout covers both requests, in array order
                pairs.append((x, y))
        result[phase] = dict(paired=len(pairs),
                             changed=sum((x["output"], x["n"]) != (y["output"], y["n"]) for x, y in pairs),
                             flipped=sum(x["ok"] != y["ok"] for x, y in pairs))
    return result


def inspect(d):
    check(d.get("complete") is True and d["target"] == "spellbreak" and d["slots"] == 2 and d["ctx"] == 65536
          and d["min_free_mib"] >= 256 and len(d["files"]) == 9, "Interrupted or different configuration")
    check(type(d["reverse"]) is bool, "Missing input order")
    idle = d.get("idle_draft", False)
    check(type(idle) is bool, "Bad draft mode")
    brief = d.get("brief", False)
    check(type(brief) is bool, "Missing history mode")
    lengths = {} if brief else LENGTHS.copy()
    all_rows, code, positions = [], [], {}
    for j, ((phase, reuse, names), batch) in enumerate(zip(probe["schedule"](d["reverse"]), d["batches"], strict=True)):
        check((batch["phase"], batch["reuse"]) == (phase, reuse), "Changed phase")
        check(math.isfinite(batch["wall_ms"]) and batch["wall_ms"] > 0, "Missing duration")
        check(sorted(r["slot"] for r in batch["rows"]) == [0, 1], "Repeated physical slot")
        layout = tuple((r["slot"], r["cached"], r["prompt"]) for r in batch["rows"])
        for k, q, r in zip(names, probe["queries"](names, reuse, brief), batch["rows"], strict=True):
            check(r["name"] == k and r["request"] == probe["request_id"](q), "Different array element")
            check(type(r["ok"]) is bool and len(r["output"]) == 64 and not (r["ok"] and r["output"] == EMPTY),
                  "Invalid answer or verdict")
            check(0 < r["n"] <= q["n_predict"] and 0 <= r["accepted"] <= r["proposed"], "Invalid generation")
            check(not idle or r["proposed"] == 0, "Draft proposals in idle control")
            length = r["cached"] + r["prompt"]
            check(r["prompt"] > 0 and r["cached"] >= 0 and length == lengths.setdefault(k, length), "History mismatch")
            check(not brief or 200 < length < 1000, "Unexpected preview length")
            check(reuse or r["cached"] == 0, "Unexpected reuse on forced reprocessing")
            all_rows.append(r)
            positions[j, k] = (layout, r)
            if k in probe["CODE"]:
                code.append((phase, r))
    phases = {}
    for label in ("initial", "repeat", "return", "uncached"):
        rows = [r for phase, r in code if label == phase]
        phases[label] = [sum(r["ok"] for r in rows), len(rows), sum(r["cached"] > 0 for r in rows),
                         sum(r["prompt"] for r in rows)]
    result = dict(code=phases, answers=sum(r["ok"] for _, r in code),
                  other=sum(r["ok"] for r in all_rows if r["name"] in probe["TEXT"]),
                  failed=explain(all_rows), seconds=round(sum(b["wall_ms"] for b in d["batches"])/1000, 3))
    result["scores"] = {k: sum(r["ok"] for r in all_rows if r["name"] == k) for k in LENGTHS}
    result["lengths"] = lengths
    result["generated"] = sum(r["n"] for r in all_rows)
    result["computed"] = sum(r["prompt"] for r in all_rows)
    result["cached"] = sum(r["cached"] for r in all_rows)
    trace = d.get("dispatch", {})
    result["gemm"] = len(trace.get("batch_gemm", []))
    result["attention"] = trace.get("batch_attention", 0)
    result["peak_mib"] = trace.get("prompt_cache", {}).get("peak_mib")
    result["evictions"] = trace.get("cache_evictions", 0)
    result["free_mib"] = d["min_free_mib"]
    result["repeatability"] = repeatability(positions)
    return positions, result


def compare(a, b):
    check(a["reverse"] == b["reverse"], "Pair the same input order")
    check(a.get("brief", False) == b.get("brief", False), "Pair the same history mode")
    after, result = inspect(b)
    before, _ = inspect(a)
    same, matched, equal = 0, 0, 0
    for j, (layout, r) in after.items():
        previous, x = before[j]
        check(x["request"] == r["request"], "Unpaired prompt")
        stable = (x["output"], x["n"]) == (r["output"], r["n"])
        same += stable
        if previous == layout:
            matched += 1
            equal += stable
    result.update(same=same, matched=matched, equal=equal, total=len(after))
    return result


def read(path):
    return json.loads(path.read_bytes())


def report():
    report, versions, inputs = {}, {}, {}
    for path in sorted(HERE.glob("hist6-*.json")):
        d = read(path)
        check(versions.setdefault(d["runtime"], d["files"]) == d["files"], "Changed runtime files")
        reference = "brief6" if d.get("brief") else "rc6"
        control = read(HERE/("hist6-" + reference + ("-r" if d["reverse"] else "") + ".json"))
        result = report[path.stem] = compare(control, d)
        check(inputs.setdefault(reference, result["lengths"]) == result["lengths"], "Changed tokenizer or log")
    return report


def draft_control(base, idle):
    check(not base.get("idle_draft") and idle.get("idle_draft") is True, "Need active and idle samples")
    check(base["files"] == idle["files"] and base["runtime"] == idle["runtime"], "Different build")
    for d in (base, idle):
        check(d["profile"] == "b390" and d["compact_prefill"] and d["cold_tail"], "Different profile")
        check(not any(d[k] for k in (*BATCH_SWITCHES, "keep_checkpoints", "keep_siblings")), "Changed flags")
    scores = compare(base, idle)
    ref = inspect(base)[1]
    rows = [r for b in base["batches"] for r in b["rows"]]
    proposed = sum(r["proposed"] for r in rows)
    accepted = sum(r["accepted"] for r in rows)
    check(proposed > 0 and accepted > 0, "Missing active draft statistics")
    return dict(active=ref, idle=scores, proposed=proposed, accepted=accepted)


def idle_report():
    pairs = {}
    for label, ref in (("long", "rc6"), ("brief", "brief6")):
        for order in ("", "-r"):
            tag = "held6-" + label + order
            base = read(HERE/("hist6-" + ref + order + ".json"))
            check(base["reverse"] == bool(order) and base["brief"] == (label == "brief"), "Unexpected reference")
            pairs[tag] = draft_control(base, read(HERE/(tag + ".json")))
    return pairs


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--idle-draft", action="store_true", help="pair active and idle draft trials")
    print(json.dumps(idle_report() if p.parse_args().idle_draft else report(), indent=2))
