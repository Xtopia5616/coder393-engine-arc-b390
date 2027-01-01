"""Validate the same HTTP task sets in both startup orders and aggregate client-observed durations."""
from collections import Counter
import json
import math
from pathlib import Path
from statistics import median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from scripts import report_parallel
from scripts.compare import check, digest, payload_for
from scripts.concurrency import CASES, CHAT, GROUPS, chat_payload, summarize_burst

SUITES = {
    "solo": (("daily-chats", "idlectx-s1-1", "idlectx-1"),
             ("solo-chat-cache", "solo-chat-long", "solo-chat-follow"), 0),
    "tasks": (("daily-suite1", "suite1", "base4-suite2", "base5-suite2",
               "suite2", "suite4", "base5-suite4", "base4-suite4"),
              ("short", "code", "edit", "four", "work2", "work4", "chat", "long", "follow", "prefix"), 1),
}


def load(name):
    return [json.loads((HERE / f"rc6-{name}{suffix}.json").read_bytes()) for suffix in ("", "-r")]


def validate(name, pair, groups, warmup, requests, binaries):
    version = ("1.0.2" if name.startswith("daily-") else
               "1.1.0-rc.4" if name.startswith("base4-") else
               "1.1.0-rc.5" if name.startswith("base5-") else "1.1.0-rc.6")
    n = (2 if name == "idlectx-1" else 1) if "suite" not in name else int(name[-1])
    expected = [(t, group) for t in range(-warmup, 3) for group in groups]
    check(len(pair) == 2, "Need both launch orders")
    for trial in pair:
        check(trial["target"] == "spellbreak" and trial["runtime"] == version and trial["slots"] == n,
              f"Wrong profile for {name}")
        check(trial["total_ctx"] == 131072 and trial["ctx"]*n == trial["total_ctx"], "Wrong window")
        check(trial["complete"] and trial["min_free_mib"] >= 256, "Incomplete trial")
        check(len(trial["files"]) == 9 and binaries.setdefault(version, trial["files"]) == trial["files"],
              "Changed library during a trial")
        report_parallel.compare([trial])
        check([(b["repeat"], b["group"]) for b in trial["batches"]] == expected, "Wrong task order")
        for b in trial["batches"]:
            rows = b["rows"]
            group = b["group"]
            check(Counter(r["name"] for r in rows) == Counter(GROUPS[group]), "Changed task set")
            summary = summarize_burst(group, b["repeat"], rows)
            check(all(summary[k] == v for k, v in b.items()), "Stale summary")
            for r in rows:
                task = r["name"]
                if task not in requests:
                    body = chat_payload(task) if task in CHAT else payload_for(CASES[task])
                    requests[task] = digest(body)
                check(requests[task] == r["request"], "Changed prompt")
                check(type(r["ok"]) is bool, "Missing verdict")


def invoice_variants():
    # Rebuild known answers from fixed synthetic fixtures. Never execute
    # model output or change the strict AST-based score.
    reference = CASES["invoice"][3]
    guard = "quantity <= 0 or unit_price <= 0"
    check(reference.count(guard) == 1, "Invoice reference changed")
    variants = {digest(reference.replace(guard, condition).encode()): key for key, condition in (
        ("separate", "not quantity > 0 or not unit_price > 0"),
        ("combined", "not (quantity > 0 and unit_price > 0)"),
    )}
    # Raw completion samples include the trailing newline. Check a full
    # reconstructed output, not an isolated fragment of a line.
    for key, extra, anchor in (
        ("double_subtotal", "        subtotal += subtotal", "        subtotal += amount"),
        ("double_constant", "        subtotal += subtotal if False else amount", "        subtotal += amount"),
        ("double_amount", "        subtotal += subtotal and amount or amount", "        subtotal += amount"),
        ("redundant_balance", "    balance = subtotal + tax + shipping", "    balance = subtotal + shipping + tax"),
        ("duplicate_balance", "    balance = subtotal + shipping + tax", "    balance = subtotal + shipping + tax"),
    ):
        check(reference.count(anchor) == 1, "Invoice anchor changed")
        modified = reference.replace(anchor, extra + "\n" + anchor)
        variants[digest((modified + "\n").encode())] = key
    checks = 'if refunded:\n            continue\n        if ' + guard + ':\n            continue\n        if kind == "gift":'
    check(reference.count(checks) == 1, "Invoice checks changed")
    combined = reference.replace(checks, 'if refunded or ' + guard + ' or kind == "gift":')
    variants[digest((combined + "\n").encode())] = "all_checks"
    wrong = reference.replace("or subtotal >=", "or subsubtotal >=")
    check(wrong != reference, "Invoice shipping changed")
    variants[digest((wrong + "\n").encode())] = "undefined_subtotal"
    doubled = combined.replace("subtotal += amount",
                               "subtotal += subtotal and amount or amount\n        subtotal += amount")
    variants[digest((doubled + "\n").encode())] = "merged_and_double"
    # This is literal output from the model, with a word stop below the
    # token limit. It is not an inference timeout or a clipped scorecard.
    prefix, sep, _ = reference.partition("        return 0, 0, 0")
    check(bool(sep), "Invoice return changed")
    variants[digest((prefix + "        return 0,  output truncated\n").encode())] = "incomplete_code"
    branch = reference.replace("subtotal += amount", "subtotal += subtotal if False else amount")
    variants[digest((branch + "\n").encode())] = "constant_branch"
    shipping = reference[reference.index("    if subtotal == 0:"):reference.index("    tax =")]
    repeated = reference.replace(shipping, shipping * 2)
    check(repeated != reference, "Missing shipping block")
    variants[digest((repeated + "\n").encode())] = "repeated_shipping"
    totals = reference[reference.index("    shipping ="):reference.index("    applied =")]
    balance = totals[totals.index("    balance ="):]
    head = reference[:reference.index("    applied =")]
    inline = head + "    return balance - min(max(credit, 0), balance), tax, shipping"
    split_if = "quantity <= 0:\n            continue\n        if unit_price <= 0"
    food = 'subtotal += amount\n        if kind != "food":\n            taxable += amount'
    check(reference.count(food) == 1, "Invoice taxable branch changed")
    lost = reference.replace(food, 'subtotal += subtotal\n        taxable += amount')
    for name, body in (
        ("self_add", reference.replace("subtotal += amount", "subtotal += subtotal")),
        ("self_add_tax_all", lost),
        ("separate_continue", reference.replace(guard, split_if)),
        ("inline_credit", inline),
        ("repeated_totals", reference.replace(totals, totals * 2)),
    ):
        variants[digest((body + "\n").encode())] = name
    # Exact final bytes at the 320-token ceiling in the summary control.
    variants[digest((head + balance * 14 + "    balance = sub").encode())] = "repeated_balance_limit"
    return variants


def other_variants():
    # Only group exact diagnoses that can be reconstructed from the
    # checked-in prompts. Do not infer a cause for an unmatched digest.
    lock = CASES["lock"][3]
    guard = "if (it == pending_.end()) {\n            return false;\n"
    check(lock.count(guard) == 1, "Lock reference changed")
    missing = lock.replace(guard, "if (it == pending_.end()) {\n")
    start = lock.index("const std::string& path", lock.index("bool take("))
    end = lock.index("        pending_.erase(it);", start)
    bad_take = (lock[:start] + "const std::string& guard, std::string& content) {\n"
                "        std::lock_guard<std::mutex> guard(mu_);\n        auto it = pending_.find(guard);\n"
                + lock[end:])
    short_indent = lock.replace("end()) {\n            return false;", "end()) {\n        return false;")
    no_branch = lock.replace(guard + "        }\n", "if (it == pending_.end()) {\n")
    double_guard = short_indent.replace(
        "    void close() {\n", "    void close() {\n        std::lock_guard<std::mutex> guard(mu_);\n")
    methods = lock[lock.index("    bool take("):lock.index("private:")]
    market = CASES["market"][3]
    codes = [CASES[f"key{i}"][3] for i in range(3)]
    outputs = (
        ("lock", "missing_take", bad_take + "\n"),
        ("lock", "renamed_map_guard", short_indent.replace("string> pending_;", "string> guard;") + "\n"),
        ("lock", "mixed_mutex_map", short_indent.replace("string> pending_;", "string> std::mutex mu_;") + "\n"),
        ("lock", "missing_return_brace", no_branch + "\n"),
        ("lock", "broken_map_mu", no_branch.replace("string> pending_;", "string> mu_;") + "\n"),
        ("lock", "repeated_methods", lock.replace(methods, methods * 2) + "\n"),
        ("lock", "double_guard", double_guard + "\n"),
        ("lock", "missing_return", missing + "\n"),
        ("lock", "missing_return_and_ref", missing.replace("std::string content", "std::string& content") + "\n"),
        ("lock", "missing_return_bad_map", missing.replace("string> pending_;", "string> std::string> pending_;") + "\n"),
        ("lock", "pass_by_value", lock.replace("std::string& content", "std::string content") + "\n"),
        ("lock", "wrong_guard", short_indent.replace(
            "void close() {\n        std::lock_guard<std::mutex>", "void close() {\n        std::mutex") + "\n"),
        ("market", "channel_header", "<|start|>assistant to=user<|message|>" + market),
        ("market", "unrequested_change", market.replace("商量好", "商员好")),
        ("market", "unrequested_change", market.replace("通道", "场地")),
        ("key2", "three_codes", " ".join(codes)),
        ("key2", "three_codes", "".join(codes)),
        ("key2", "repeated_codes", ("".join(codes)*4)[:54]),
    )
    return {(task, digest(output.encode())): label for task, label, output in outputs}


def explain_failures(rows):
    variants = invoice_variants()
    others = other_variants()
    counts = Counter()
    for r in rows:
        if r.get("ok") is not False:
            continue
        if r["name"] == "invoice" or r["name"].endswith("-invoice"):
            label = variants.get(r["output"])
            if label and (r["stop"] in ("word", "eos", "stop") or
                          (label == "repeated_balance_limit" and r["stop"] == "limit" and r["n"] == 320)):
                counts[label] += 1
                continue
        if r["output"] == digest(b"") and r.get("first_ms") is None and r.get("n") == 1:
            if r["stop"] == "word" and r.get("stop_marker") == "newline":
                counts["empty_newline"] += 1
                continue
            if r["stop"] == "eos" and r.get("stop_marker") is None:
                counts["empty_eos"] += 1
                continue
        key = (r["name"].removeprefix("work-"), r["output"])
        counts[others.get(key, "other")] += 1
    return dict(sorted(counts.items()))


def measured(pair, group=None):
    for d in pair:
        for t in range(3):
            yield [b for b in d["batches"] if b["repeat"] == t and (group is None or b["group"] == group)]


def counts(pair, group=None):
    series = list(measured(pair, group))
    wall = [sum(b["wall_s"] for b in step) for step in series]
    rows = [r for step in series for b in step for r in b["rows"]]
    first = sorted(r["first_ms"] for r in rows if r["first_ms"] is not None)
    return {
        "median_s": round(median(wall), 4),
        "by_order_s": [round(median(wall[:3]), 4), round(median(wall[3:]), 4)],
        "n": len(rows),
        "passed": sum(r["ok"] for r in rows),
        "failed_forms": explain_failures(rows),
        "failures": dict(sorted(Counter(r["name"] for r in rows if not r["ok"]).items())),
        "generated": sum(r["n"] for r in rows),
        "read": sum(r["prompt"] for r in rows),
        "first_p95_ms": round(first[math.ceil(len(first)*.95)-1], 2) if first else None,
        "missing_first": len(rows) - len(first),
    }


def report(key):
    columns, groups, warmup = SUITES[key]
    requests, binaries, result = {}, {}, {}
    for name in columns:
        runs = load(name)
        validate(name, runs, groups, warmup, requests, binaries)
        record = counts(runs)
        record["groups"] = {k: counts(runs, k) for k in groups}
        record["warmup_failures"] = [r["name"] for d in runs for b in d["batches"]
                                     if b["repeat"] < 0 for r in b["rows"] if not r["ok"]]
        record["warmup_forms"] = explain_failures(
            r for d in runs for b in d["batches"] if b["repeat"] < 0 for r in b["rows"]
        )
        record["free_mib"] = min(d["min_free_mib"] for d in runs)
        record["first_round_s"] = [round(sum(b["wall_s"] for b in d["batches"] if b["repeat"] == 0), 4)
                                   for d in runs]
        result[name] = record
    return result


def exact_batches(before, after):
    """Pair whole, correct batches only. Never drop a slow lane inside a burst."""
    skipped = Counter()
    timings = []
    recompute = [Counter(), Counter()]
    for i, (a, b) in enumerate(zip(before, after, strict=True)):
        for turn in range(3):
            left = [g for g in a["batches"] if g["repeat"] == turn]
            right = [g for g in b["batches"] if g["repeat"] == turn]
            for x, y in zip(left, right, strict=True):
                rows = list(zip(x["rows"], y["rows"], strict=True))
                check(x["group"] == y["group"] and rows and all(
                    (r["name"], r["request"]) == (s["name"], s["request"]) for r, s in rows
                ), "Unmatched inputs in a task pair")
                if any(not (r["ok"] and s["ok"]) for r, s in rows):
                    skipped["failed"] += 1
                elif any((r["output"], r["n"]) != (s["output"], s["n"]) for r, s in rows):
                    skipped["different"] += 1
                else:
                    timings.append((i, x["wall_s"], y["wall_s"], len(rows)))
                    for cost, batch in zip(recompute, (x, y), strict=True):
                        cost[batch["group"]] += sum(r["prompt"] for r in batch["rows"])
    return {
        "kept": len(timings), "requests": sum(t[3] for t in timings),
        "prompt": [sum(counts.values()) for counts in recompute],
        "prompt_by_group": {g: [a[g] for a in recompute] for g in recompute[0]},
        "failed": skipped["failed"], "different": skipped["different"],
        "faster": sum(y < x for _, x, y, _ in timings),
        "seconds": [round(sum(t[j] for t in timings), 4) for j in (1, 2)],
        "by_order": [[round(sum(t[j] for t in timings if t[0] == i), 4) for j in (1, 2)]
                     for i in range(len(before))],
    }


def matched():
    columns, groups, warmup = SUITES["tasks"]
    trials = {key: load(key) for key in columns}
    requests, binaries = {}, {}
    for name, pair in trials.items():
        validate(name, pair, groups, warmup, requests, binaries)
    comparisons = [("daily-suite1", "suite1")]
    for target in ("suite2", "suite4"):
        comparisons.extend((base, target) for base in ("daily-suite1", "suite1", "base4-"+target, "base5-"+target))
    return {a+"/"+b: exact_batches(trials[a], trials[b]) for a, b in comparisons}


if __name__ == "__main__":
    print(json.dumps({**{k: report(k) for k in SUITES}, "matched": matched()}, indent=2))
