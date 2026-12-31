"""Does a fixed query depend on the content of masked, same-size neighbours?"""
from collections import defaultdict
import json
import math
from scripts.compare import check, digest
from scripts.probe_slots import post


# The probe controls token count, physical slot, position in that slot and
# generation length. Do not compare different batch geometries to one another.
def compare_peers(samples, cases, slots, tolerance=0.0001, *, steps=1):
    check(steps in (1, 2), "Use one or two probe positions")
    check(math.isfinite(tolerance) and tolerance >= 0, "Invalid score tolerance")
    grouped = defaultdict(list)
    for row in samples:
        check(row["case"] in cases and 0 <= row["slot"] < slots, "Unexpected case or slot")
        check(len(row["lengths"]) == slots and all(type(n) is int and n > 0 for n in row["lengths"]), "Invalid shape")
        top = row["top"]
        check(len(top) == 6 and all(type(i) is int and i >= 0 and math.isfinite(p) for i, p in top)
              and len({i for i, _ in top}) == 6 and all(a[1] >= b[1] for a, b in zip(top, top[1:])),
              "Invalid scores or token ranking")
        step = row.get("step", 0)
        check(0 <= step < steps, "Unexpected token position")
        key = (row["case"], row["input"], row["slot"], tuple(row["lengths"]), step)
        grouped[key].append(row)

    groups = []
    covered = set()
    for (name, _, slot, sizes, step), rows in grouped.items():
        distinct = len({r["peers"] for r in rows})
        # A scheduler can choose a different slot on the first request after
        # the target changes position. Keep these rows, but mark them unpaired.
        spread = max(max(v)-min(v) for v in zip(*[[x[1] for x in r["top"]] for r in rows]))
        tokens = {tuple(x[0] for x in r["top"]) for r in rows}
        stable = len(tokens) == 1 and spread <= tolerance
        if distinct >= 3:
            covered.add((name, slot, step))
        groups.append(dict(case=name, slot=slot, step=step, lengths=sizes, samples=len(rows), variants=distinct,
                           spread=round(spread, 8), same_ranking=len(tokens) == 1,
                           ok=stable if distinct > 1 else None))
    missing = [[name, slot] for name in cases for slot in range(slots)
               if any((name, slot, i) not in covered for i in range(steps))]
    return dict(groups=groups, missing=missing, tolerance=tolerance, steps=steps,
                ok=not missing and not any(g["ok"] is False for g in groups))


def prime_slots(base, slots, excluded):
    """Reset LRU order using pinned, disjoint one-token prompts before the actual array."""
    # A long target can keep winning prompt similarity even with cache_prompt
    # disabled. Start every slot with a token not used to start any test input.
    token = next(i for i in range(10, 256) if i not in excluded)
    for slot in range(slots):
        req = dict(id_slot=slot, prompt=[token], n_predict=1, cache_prompt=False, seed=42,
                   temperature=0, ignore_eos=True, stream=False)
        reply = post(base, "/completion", req)
        tm = reply["timings"]
        check(reply["id_slot"] == slot and not reply.get("truncated") and
              (tm["prompt_n"], tm["cache_n"], tm["predicted_n"]) == (1, 0, 1),
              "Could not prime the requested physical slot")


def probe(base, slots, cases, *, length=None, decode=False, prime=False):
    """Change the other rows. Optionally compare the first incremental decode as well."""
    check(slots in (2, 4), "Peer tests require 2 or 4 slots")
    size = length or (137 if slots == 2 else 67)
    steps = 2 if decode else 1

    def tokenize(text, add_special):
        body = dict(content=text, add_special=add_special, parse_special=True)
        return post(base, "/tokenize", body)["tokens"]

    def fingerprint(ids):
        return digest(json.dumps(ids, separators=(",", ":")).encode())

    peers = []
    for text in ("Today's task is about a nearby forest and green tulips. ",
                 "数据统计，整理一份清单，重点分析并给出最佳文本结果。",
                 "+++ | || +++ AA!\n\n", "Next token: 78239! ReadOnly. "):
        tokens = tokenize(text, False)
        peers.append((tokens * (size//len(tokens) + 1))[:size])
    rows = []
    targets = {name: tokenize(text, True) for name, text in cases.items()}
    excluded = {tokens[0] for tokens in (*targets.values(), *peers)} if prime else set()
    positions = [(name, i) for name in cases for i in range(slots)]
    for attempt in range(3):
        # Repeating a peer can pin it to the same slot by prompt similarity.
        # Rotate each pass so each variant also visits every LRU phase.
        order = peers + peers[:1] if not attempt else [
            peers[(i + phase + attempt + 1) % len(peers)]
            for phase in range(slots) for i in range(len(peers))]
        for name, position in positions:
            target = targets[name]
            for pattern in order:
                if prime:
                    prime_slots(base, slots, excluded)
                prompts = [pattern] * (slots-1)
                prompts.insert(position, target)
                # One array request avoids arrival jitter between HTTP clients.
                body = dict(prompt=prompts, n_predict=steps, seed=42, temperature=0, stream=False,
                            cache_prompt=False, n_probs=6, post_sampling_probs=False, return_tokens=True)
                if decode:
                    body["ignore_eos"] = True
                replies = post(base, "/completion", body)
                check(isinstance(replies, list) and len(replies) == slots, "Incomplete peer test")
                ids = [r["id_slot"] for r in replies]
                check(sorted(ids) == list(range(slots)), "Expected distinct physical slots")
                sizes = [0] * slots
                for seq, result in zip(prompts, replies):
                    tm = result["timings"]
                    check(not result.get("truncated") and tm["prompt_n"] == len(seq) and
                          tm["cache_n"] == 0 and tm["predicted_n"] == steps, "Prompt did not run from scratch")
                    check(len(result["completion_probabilities"]) == steps, "Missing probability distribution")
                    sizes[result["id_slot"]] = len(seq)
                visible = list(target)
                for step, choice in enumerate(replies[position]["completion_probabilities"]):
                    top = [[item["id"], item["logprob"]] for item in choice["top_logprobs"]]
                    check(top and top[0][0] == choice["id"], "Greedy selection disagrees with ranking")
                    # If the first token changed, the second query is no longer
                    # identical. It must not get grouped with a different input.
                    rows.append(dict(case=name, input=fingerprint(visible), peers=fingerprint(pattern),
                                     step=step, slot=ids[position], lengths=[n+step for n in sizes], top=top))
                    visible.append(choice["id"])
        result = compare_peers(rows, cases, slots, steps=steps)
        if not result["missing"]:
            break
        # The first array can be placed according to the previous workloads'
        # LRU order. Revisit only missing physical slots. Every measured row
        # stays in the report and contributes to the same stability check.
        positions = result["missing"]
    return dict(**result, samples=rows)
