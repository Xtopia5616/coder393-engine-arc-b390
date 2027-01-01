"""Control arrival order and prompt reuse for the two code edits with long project logs."""
import argparse
import json
from pathlib import Path
import re
import socket
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from launcher import run
from scripts.cache_rotation import joint_results
from scripts.compare import (add_batch_options, batch_flags, batch_options, binary_id, check, check_idle,
                             digest, save_report, service)
from scripts.concurrency import CASES
from scripts.workloads import correct

CODE = ("work-invoice", "work-lock")
TEXT = ("work-market", "work-audio_upload")
# A cold launch, direct repeats, two switches to another pair, and
# fresh reprocessing with the prompt cache explicitly disabled.
SCHEDULE = (
    ("initial", True, CODE),
    ("repeat", True, CODE),
    ("repeat", True, CODE),
    ("text", True, TEXT),
    ("return", True, CODE),
    ("text", True, TEXT),
    ("return", True, CODE),
    ("uncached", False, CODE),
    ("repeat", True, CODE),
    ("uncached", False, CODE),
)


def prompt_for(name, brief):
    raw = CASES[name][2]
    if not brief:
        return raw
    # Replay the Suite's long successful check preview. The synthetic log
    # contains one status per line and no recognized test runner summary.
    first, log = raw.split("\n", 1)
    log, task = log.split("\nCurrent task:\n", 1)
    check(log.count("\n") == 256 and task == CASES[name.removeprefix("work-")][2], "Changed history fixture")
    record = "log-" + digest(log.encode())[:20]
    preview = ("PASS\n已通过 1 项验收命令。无法确定用例总数，汇报时只说明命令执行结果。\n完整记录 "
               + record + "\n" + log[:268] + "\n…\n" + log[-192:])
    return first + "\n" + preview + "\nCurrent task:\n" + task


def queries(names, reuse, brief=False):
    # An array has one output budget and stop list. Both code tasks stop
    # at the fence (320 tokens allowed), and both prose tasks at a newline.
    limit = max(CASES[k][4] for k in names)
    stop = CASES[names[0]][5]
    check(all(CASES[k][5] == stop for k in names), "Mixed stops")
    return [dict(id_slot=i, prompt=prompt_for(name, brief), seed=42, temperature=0, cache_prompt=reuse,
                 n_predict=limit, stream=False, stop=stop) for i, name in enumerate(names)]


def request_id(q):
    # joint_results removes id_slot. It is the input position here, not a
    # guarantee of physical placement. Log the actual slot separately.
    item = dict(q)
    item["index"] = item.pop("id_slot")
    return digest(json.dumps(item, sort_keys=True, ensure_ascii=False).encode())


def result(name, q, reply):
    tm = reply["timings"]
    output = reply["content"]
    check(not reply.get("truncated") and 0 < tm["predicted_n"] <= q["n_predict"], "Truncated or missing row")
    ok = bool(output) and correct(name.removeprefix("work-"), output, CASES[name][3])
    marker = {"\n": "newline", chr(96)*3: "fence", "": None, None: None}
    return dict(name=name, slot=reply["id_slot"], request=request_id(q), output=digest(output.encode()), ok=ok,
                stop=reply["stop_type"], stop_marker=marker.get(reply.get("stopping_word"), "other"),
                cached=tm["cache_n"], prompt=tm["prompt_n"], n=tm["predicted_n"],
                pp_ms=tm["prompt_ms"], decode_ms=tm["predicted_ms"],
                proposed=tm.get("draft_n", 0), accepted=tm.get("draft_n_accepted", 0))


def schedule(reverse):
    for phase, reuse, names in SCHEDULE:
        yield phase, reuse, names[::-1] if reverse else names


def check_draft(trace, idle):
    # Keep both models, the B390 profile and the same slot settings.
    seen = re.findall(r"\bb390-profile match=1 auto=1 split=[01] idle=([01])\b", trace)
    check(seen == [str(int(idle))], "Draft mode did not match the startup log")


def execute(a):
    check_idle()
    with socket.socket() as sock:
        sock.bind((run.HOST, 0))
        port = sock.getsockname()[1]
    cmd, env = run.command(port=port, server=a.server, slots=2, context=131072, spellbreak=True, dense_kv=a.dense)
    batch_options(env, a)
    if a.idle_draft:
        env["CODER_V3_IDLE"] = "1"
    if a.keep_checkpoints:
        env["CODER_B390_KEEP_CHECKPOINTS"] = "1"
    if a.keep_siblings:
        env["CODER_B390_KEEP_SIBLINGS"] = "1"
    run.validate_files(cmd, full=True)
    run.validate_parallel(cmd)
    a.out.mkdir(parents=True, exist_ok=False)
    info = dict(profile="b390", target="spellbreak", slots=2, runtime=run.runtime_version(cmd[0]),
                files=binary_id(Path(cmd[0])), reverse=a.reverse, brief=a.brief,
                keep_checkpoints=a.keep_checkpoints, keep_siblings=a.keep_siblings,
                compact_prefill="CODER_B390_PREFILL_ROWS" in env,
                cold_tail="CODER_B390_COLD_TAIL" in env, **batch_flags(a), gpu_process={}, batches=[], complete=False)

    def save():
        save_report(a.out/"run.json", info)

    save()
    try:
        with service(cmd, env, a.out/"server.log", info) as (_, base):
            check_draft((a.out/"server.log").read_text(encoding="utf8", errors="replace"), a.idle_draft)
            if a.idle_draft:
                info["idle_draft"] = True
            for phase, reuse, names in schedule(a.reverse):
                qs = queries(names, reuse, a.brief)
                start = time.perf_counter()
                replies = joint_results(base, qs)
                wall_ms = round(1000*(time.perf_counter()-start), 3)
                rows = [result(k, q, r) for k, q, r in zip(names, qs, replies, strict=True)]
                check(sorted(r["slot"] for r in rows) == [0, 1], "Array did not use both slots")
                if a.idle_draft:
                    check(all(r["proposed"] == r["accepted"] == 0 for r in rows), "Unexpected draft tokens")
                for row, reply in zip(rows, replies, strict=True):
                    if not row["ok"] and a.show_failures:
                        print(row["name"], "failed, received", ascii(reply["content"][:2048]), flush=True)
                info["batches"].append(dict(phase=phase, reuse=reuse, wall_ms=wall_ms, rows=rows))
                save()
                print(phase, wall_ms, [(r["name"], r["slot"], r["cached"], r["n"], r["ok"]) for r in rows], flush=True)
        info["complete"] = True
    finally:
        save()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--reverse", action="store_true", help="change the order within each array")
    p.add_argument("--brief", action="store_true", help="replace only the earlier log with its bounded PASS preview")
    p.add_argument("--dense", action="store_true")
    p.add_argument("--idle-draft", action="store_true", help="load the same draft but issue no proposals")
    cache = p.add_mutually_exclusive_group()
    cache.add_argument("--keep-checkpoints", action="store_true", help="retain nearby RAM checkpoints")
    cache.add_argument("--keep-siblings", action="store_true", help="skip both RAM-only cache reductions")
    p.add_argument("--show-failures", action="store_true")
    add_batch_options(p)
    execute(p.parse_args())
