"""Exercise HTTP disconnects with every slot busy and more clients in the queue."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import socket
from statistics import median
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from launcher import run
from scripts.compare import binary_id, check, check_idle, digest, save_report, service
from scripts.concurrency import disconnect_after
from scripts.probe_slots import post, validate

DELAYS = [0, 150, 350, 550]
MODES = ("control", "waiting", "running")


def prompt(mode, repeat, role, slot):
    label = chr(65 + slot + 4 * ["first", "next", "stop"].index(role))
    return (f"{label} project {repeat} / {mode}\n"
            "Write the next Python function for this module. Return only the code.\n"
            f"def copy_items_{slot}(items):\n    result = []\n    for i in items:\n")


def budget(role, slot, repeat):
    return {"first": 128, "next": [9, 12, 16, 23][(slot + repeat) % 4], "stop": 256}[role]


def request(base, mode, repeat, role, slot):
    text = prompt(mode, repeat, role, slot)
    tokens = post(base, "/tokenize", dict(content=text, add_special=False, parse_special=False))["tokens"]
    return dict(id_slot=slot, n_predict=budget(role, slot, repeat), prompt=tokens,
                temperature=0, seed=42, ignore_eos=True, stream=False, cache_prompt=True, return_tokens=True)


def stamp(start):
    return round((time.perf_counter() - start)*1000, 3)


def response(start, base, payload):
    sent = stamp(start)
    reply = post(base, "/completion", payload)
    end = stamp(start)
    row, = validate([payload], [reply])
    check(len(reply["tokens"]) == row["n"], "Missing generated IDs")
    row.update(sent=sent, end=end, length=len(payload["prompt"]), echo=digest(reply["prompt"].encode()),
               ids=digest(json.dumps(reply["tokens"]).encode()))
    if "logit_bias" in payload:
        tm = reply["timings"]
        row.update(forced=payload["logit_bias"][0][0], draft=tm.get("draft_n", 0),
                   accepted=tm.get("draft_n_accepted", 0))
    return row


def status(client, base):
    with client.open(base + "/metrics", timeout=30) as f:
        data = dict(line.split() for line in f.read().decode().splitlines()
                    if line.startswith("llamacpp:requests_"))
    return tuple(int(float(data["llamacpp:requests_" + key])) for key in ("processing", "deferred"))


def trial(client, base, log, n, mode, repeat, fixed=False):
    victim = repeat % n
    keys = [(role, k) for role in ("first", "next") for k in range(n)
            if not (mode == "running" and role == "first" and k == victim)]
    payloads = [request(base, mode, repeat, role, k) for role, k in keys]
    if fixed:
        check(mode == "control", "Fixed outputs require control mode")
        for (role, k), payload in zip(keys, payloads, strict=True):
            force(base, payload, role, k)
    stopped = request(base, mode, repeat, "stop", victim) if mode != "control" else None
    check(status(client, base) == (0, 0), "Previous requests still live")
    start = time.perf_counter()
    t = dict(mode=mode, repeat=repeat, victim=victim, history=[])
    requests = {}

    def observe(expected, limit=20):
        deadline = time.perf_counter() + limit
        while True:
            busy, queued = status(client, base)
            when = stamp(start)
            t["history"].append([when, busy, queued])
            if expected(busy, queued):
                return when
            check(time.perf_counter() < deadline, f"No queue transition: {mode}, {busy}/{queued}")
            time.sleep(.015)

    with ThreadPoolExecutor(max_workers=2*n) as pool:
        def submit(kind):
            for (role, k), msg in zip(keys, payloads, strict=True):
                if role == kind:
                    requests[role, k] = pool.submit(response, start, base, msg)

        def saturated():
            t["busy"] = observe(lambda b, q: (b, q) == (n, 0))

        def fill(_observed=None):
            if mode == "running":
                saturated()
            if mode == "waiting":
                observe(lambda b, q: (b, q) == (n, 1))
            submit("next")
            expected = n + (mode == "waiting")
            t["queued"] = observe(lambda b, q: (b, q) == (n, expected))
            if stopped:
                time.sleep(DELAYS[repeat]/1000)

        submit("first")
        if mode != "running":
            saturated()
        if stopped:
            _, trace = disconnect_after(base, log, json.dumps(stopped).encode(), fill)
            t["close"] = stamp(start)
            target = n - (mode == "running")
            t["seen"] = observe(lambda b, q: q == target)
        else:
            fill()
        t["rows"] = [dict(role=key[0], **requests[key].result(timeout=180)) for key in keys]
    t["drain"] = observe(lambda b, q: b == q == 0)
    if stopped:
        t["cancel_log"] = trace().count("cancel task, id_task =")
    validate_trial(t, n)
    return t


def validate_trial(t, n):
    m, r, v = t["mode"], t["repeat"], t["victim"]
    check(n in (2, 4) and m in MODES and 0 <= r < len(DELAYS) and v == r % n, "Invalid trial")
    rows = t["rows"]
    expected = [(role, k) for role in ("first", "next") for k in range(n)
                if not (m == "running" and role == "first" and k == v)]
    check([(row["role"], row["slot"]) for row in rows] == expected, "Lost response or slot")
    history = t["history"]
    check(all(0 <= b <= n and 0 <= q <= n+1 for ms, b, q in history), "Bad metrics")
    check(sorted(history) == history and history[-1] == [t["drain"], 0, 0], "Incomplete drain")
    check([t["busy"], n, 0] in history and [t["queued"], n, n + (m == "waiting")] in history,
          "Did not fill active slots and queue")
    for (role, k), row in zip(expected, rows, strict=True):
        check(row["echo"] == digest(prompt(m, r, role, k).encode()), "Slot did not echo its own prompt")
        check(row["n"] == row["limit"] == budget(role, k, r) and row["stop"] == "limit", "Wrong generation budget")
        check(0 < row["prompt"] <= row["length"] == row["prompt"] + row["cached"], "Bad prompt count")
        check(0 <= row["sent"] < row["end"] <= t["drain"], "Incorrect client timestamps")
        if role == "next":
            check(t["busy"] <= row["sent"] <= t["queued"] < row["end"], "Not queued")
    if m == "control":
        check("close" not in t and "seen" not in t, "Unexpected disconnection")
        return
    check(t["cancel_log"] == 1, "Missing or duplicate cancellation")
    check(t["queued"] <= t["close"] <= t["seen"] <= t["drain"], "Invalid cancellation order")
    check(t["close"] >= t["queued"] + DELAYS[r] - 2, "Disconnected too early")
    check(any(ms == t["seen"] and q == n - (m == "running") for ms, _, q in history), "Missing queue transition")
    check(all(row["end"] > t["seen"] for row in rows if row["role"] == "first"),
          "A normal request finished before the disconnect could be observed")


def summarize(d):
    result = {}
    n = d["slots"]
    rows = d["trials"]
    check([(t["mode"], t["repeat"]) for t in rows] ==
          [(m, r) for r in range(len(DELAYS)) for m in MODES], "Incomplete rounds")
    for m in MODES:
        times, delay, follow, count = [], [], [], 0
        for t in rows:
            if t["mode"] != m:
                continue
            validate_trial(t, n)
            times.append(max(row["end"] for row in t["rows"]))
            count += len(t["rows"])
            if m != "control":
                delay.append(t["seen"] - t["close"])
                if m == "running":
                    target, = [row for row in t["rows"] if row["role"] == "next" and row["slot"] == t["victim"]]
                    check(target["end"] > t["close"], "Busy slot was already free")
                    follow.append(target["end"] - t["close"])
        result[m] = dict(count=count, batch=round(median(times), 2))
        if delay:
            result[m].update(ms=round(median(delay), 2), samples=[round(k, 3) for k in delay])
        if follow:
            result[m].update(next=round(median(follow), 2))
    return result


def force(base, payload, role, slot):
    ch = fixed_char(role, slot)
    token, = post(base, "/tokenize", dict(content=ch, add_special=False, parse_special=False))["tokens"]
    payload.update(cache_prompt=False, logit_bias=[[token, 150]])


def fixed_char(role, slot):
    return chr(75 + slot + (4 if role == "next" else 0))


def pressure(d):
    """Compare equal returned IDs under queue pressure, excluding a warm-up."""
    n = d["slots"]
    rows = d["trials"]
    expected = [0, *range(len(DELAYS))]
    check([t["repeat"] for t in rows] == expected, "Missing warm-up or rounds")
    totals, draft_n, accepted = [], [], []
    vocab = {}
    for i, t in enumerate(rows):
        validate_trial(t, n)
        check(t["mode"] == "control", "Unexpected disconnect")
        for row in t["rows"]:
            k, role = row["slot"], row["role"]
            ch = fixed_char(role, k)
            token = row["forced"]
            check(0 <= token and token == vocab.setdefault(ch, token), "Changed token")
            check(row["ids"] == digest(json.dumps([token]*row["n"]).encode()), "Unexpected generated IDs")
            check(row["output"] == digest((ch*row["n"]).encode()), "Unexpected generated text")
            check(0 <= row["accepted"] <= row["draft"], "Invalid speculative count")
            check(row["cached"] == 0, "Unexpected prompt hit")
            check(t["queued"] < row["end"], "Capacity was never exhausted")
        check(len(set(vocab.values())) == len(vocab) == 2*n, "Missing distinct outputs")
        if i:
            totals.append(max(row["end"] for row in t["rows"]))
            draft_n.append(sum(row["draft"] for row in t["rows"]))
            accepted.append(sum(row["accepted"] for row in t["rows"]))
    return dict(count=len(totals)*2*n, batch=round(median(totals), 2), times=totals,
                draft=draft_n, accepted=accepted)


def compare_controls(left, right):
    """Compare like-for-like work by repeat, never combine warm-up with timed trials."""
    fixed = left.get("fixed", False)
    check(fixed == right.get("fixed", False) and left["off"] and not right["off"], "Invalid A/B pair")
    check(left["slots"] == right["slots"] and left["files"] == right["files"], "Profile changed")
    for d in (left, right):
        check(d["complete"] and (pressure if fixed else summarize)(d) == d["summary"], "Invalid report")
    def controls(d):
        return [t for t in d["trials"] if t["mode"] == "control"][int(fixed):]
    pairs = []
    same = equal_work = total = 0
    for a, b in zip(controls(left), controls(right), strict=True):
        check(a["repeat"] == b["repeat"], "Misaligned rounds")
        for row, other in zip(a["rows"], b["rows"], strict=True):
            check(all(row[k] == other[k] for k in ("echo", "n", "slot", "role", "length")), "Mismatched request")
            match = row["ids"] == other["ids"] and row["output"] == other["output"]
            same += match
            total += 1
            if fixed:
                check(match and row["forced"] == other["forced"], "Changed control output")
                equal_work += all(row[k] == other[k] for k in ("cached", "draft", "accepted"))
        pairs.append([max(row["end"] for row in t["rows"]) for t in (a, b)])
    result = dict(count=total, same=same, faster=sum(a > b for a, b in pairs),
                  delta_pct=round(100*median(b/a-1 for a, b in pairs), 2),
                  ms=[round(median(v), 2) for v in zip(*pairs)])
    if fixed:
        result["counts_equal"] = equal_work
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--slots", type=int, required=True, choices=(2, 4))
    p.add_argument("--server", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--off", action="store_true")
    p.add_argument("--fixed", action="store_true", help="force distinct constant tokens with no disconnects")
    args = p.parse_args()
    check_idle()
    args.out.mkdir(parents=True, exist_ok=False)
    with socket.socket() as sock:
        sock.bind((run.HOST, 0))
        port = sock.getsockname()[1]
    n = args.slots
    cmd, env = run.command(port=port, context=131072, slots=n, spellbreak=True, server=args.server)
    cmd.extend(["--metrics", "--threads-http", str(2*n+4)])
    run.validate_files(cmd, full=True)
    run.validate_parallel(cmd)
    flag = "CODER_B390_NO_FAST_CANCEL"
    check(run._feature(Path(cmd[0]), flag.encode(), "llama-server-impl.dll"), "No fast cancellation support")
    if args.off:
        env[flag] = "1"
    check((flag in env) == args.off and env["CODER_B390_PARALLEL"] == str(n), "Wrong profile")
    log = args.out / "server.log"
    path = args.out / "run.json"
    d = dict(runtime=run.runtime_version(cmd[0]), complete=False, profile="b390", target="spellbreak", slots=n,
             files=binary_id(Path(cmd[0])), off=args.off, trials=[])
    save_report(path, d)
    try:
        with service(cmd, env, log, d) as (client, base):
            rounds = range(len(DELAYS))
            if args.fixed:
                d["fixed"] = True
                rounds = [0, *rounds]
            for r in rounds:
                for m in (("control",) if args.fixed else MODES):
                    row = trial(client, base, log, n, m, r, args.fixed)
                    d["trials"].append(row)
                    save_report(path, d)
                    print(r, m, round(row["drain"]), round(row.get("seen", 0)-row.get("close", 0)), flush=True)
        d["summary"] = pressure(d) if args.fixed else summarize(d)
        d["complete"] = True
    finally:
        save_report(path, d)


if __name__ == "__main__":
    main()
