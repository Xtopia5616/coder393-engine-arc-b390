"""Independent clients editing a Python file and updating a chat message.

Build every request from the fixture. Neither the next input nor its expected
answer depends on an earlier model output. Save hashes of visible text only.
"""
import json
import math
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts import probe_run
from scripts.compare import check, digest
from scripts.probe_slots import together
from scripts.turn_edges import markers

GROUPS = (("python", 12, 16), ("chat", 6, 160))


def case(kind, i, t, limit):
    q = dict(id_slot=i, temperature=0, seed=42, stream=False, cache_prompt=True)
    if kind == "python":
        name = ("user", "item", "peer", "team")[i]
        fields = ("id", "name", "color", "age", "type", "price", "speed", "status", "role", "day",
                  "timezone", "path", "title", "key", "group", "code")
        def part(j):
            field = fields[(i*3+j) % len(fields)]
            return f"def get_{field}_{j}({name}):\n    return", f'{name}["{field}"]'

        source = f"# {name} fields\n\n"
        for j in range(44+t):
            prompt, answer = part(j)
            source += f"{prompt} {answer}\n\n"
        prompt, answer = part(44+t)
        q.update(prompt=source+prompt, stop=["\n"], n_predict=limit, return_tokens=True)
        return q, answer
    check(kind == "chat", "Unknown group")
    system = f"仓库 {i}。只写用户清单最后一条的五位编号，不要解释。"
    text = f"第{i}组零件的入库记录如下。\n"
    for j in range(54+t):
        answer = str(10000 + (197*i + 881*j + 131*(i+1)*j) % 90000)
        text += f"第{j:03d}件 编号 {answer}\n"
    q.update(max_tokens=limit, reasoning_effort="low", messages=[
        dict(role="system", content=system), dict(role="user", content=text)])
    return q, answer


def hashed(q):
    return digest(json.dumps(q, sort_keys=True).encode())


def verify(d):
    n = d["slots"]
    check(d["complete"] and n in (2, 4) and d["ctx"]*n == 131072, "Invalid slots or context")
    check(d["min_free_mib"] >= 256 and type(d["off"]) is bool, "Invalid run")
    tasks = set()
    it = iter(d["cases"])
    summary = {}
    for kind, rounds, limit in GROUPS:
        good = hits = folds = tokens = 0
        ms = 0
        for t in range(rounds + 1):
            b = next(it)
            check((b["kind"], b["turn"]) == (kind, t) and len(b["rows"]) == n, "Bad schedule")
            check(math.isfinite(b["ms"]) and b["ms"] > 0, "Invalid timing")
            if t:
                ms += b["ms"]
            for i, r in enumerate(b["rows"]):
                req, answer = case(kind, i, t, limit)
                check(r["input"] == hashed(req) and i == r["slot"] and r["task"] not in tasks,
                      "Wrong slot or input")
                tasks.add(r["task"])
                check(re.fullmatch(r"[0-9a-f]{64}", r["output"]), "Bad reply digest")
                ok = r["output"] == digest(answer.encode()) and r["stop"] in ("stop", "word", "eos")
                check(r["ok"] is ok and 0 < r["n"] <= limit, "Invalid result")
                check(r["cached"] >= 0 and r["prompt"] > 0 and 512 <= r["cached"] + r["prompt"] < 2048,
                      "Invalid prefix")
                check(0 <= r["accepted"] <= r["proposed"], "Invalid draft count")
                if r["folded"]:
                    check(t and not d["off"] and r["folded"] == r["prompt"] and 5 <= r["folded"] <= 24
                          and r["cached"] >= 512 and r["cached"] + r["prompt"] + limit <= 2048, "Invalid fold")
                if t:
                    good += ok
                    folds += r["folded"] > 0
                    hits += r["cached"] >= 512
                    tokens += r["n"]
        summary[kind] = dict(matches=good, total=rounds*n, hits=hits, folds=folds, tokens=tokens, ms=round(ms, 3))
    check(next(it, None) is None, "Extra turn")
    return summary


def exercise(base, d, save):
    for kind, rounds, limit in GROUPS:
        native = kind == "python"
        url = "/completion" if native else "/v1/chat/completions"
        for t in range(rounds + 1):
            queries, expected = zip(*(case(kind, i, t, limit) for i in range(d["slots"])))
            start = time.perf_counter()
            replies = together(base, queries, url)
            ms = round((time.perf_counter()-start)*1000, 3)
            rows = []
            for i, (q, reply, answer) in enumerate(zip(queries, replies, expected, strict=True)):
                tm = reply["timings"]
                if native:
                    text, stop = reply["content"], reply["stop_type"]
                    check(reply["id_slot"] == i, "Slot affinity lost")
                else:
                    choice, = reply["choices"]
                    text, stop = choice["message"].get("content") or "", choice["finish_reason"]
                    check(reply.get("id_slot", i) == i, "Wrong chat slot")
                ok = text.strip() == answer and stop in ("stop", "word", "eos")
                rows.append(dict(slot=i, input=hashed(q), output=digest(text.strip().encode()), ok=ok,
                                 cached=tm["cache_n"], prompt=tm["prompt_n"], n=tm["predicted_n"], stop=stop,
                                 accepted=tm.get("draft_n_accepted", 0), proposed=tm.get("draft_n", 0)))
            d["cases"].append(dict(kind=kind, turn=t, ms=ms, rows=rows))
            print(kind, t, ms, [(r["cached"], r["prompt"], r["n"], r["ok"]) for r in rows], flush=True)
            save()


def finish(log, data):
    markers(log, data["cases"])
    data["summary"] = verify(dict(data, complete=True))
    return data["summary"]


if __name__ == "__main__":
    disable = "no_short_turns"
    a = probe_run.arguments(__doc__, disable)
    probe_run.measure(a, disable, exercise, finish, off=a.off)
