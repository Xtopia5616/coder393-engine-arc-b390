"""Paired, local comparison of stock llama.cpp and the B390 runtime on Windows."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from urllib.request import Request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from launcher import run
from launcher.ram_guard import monitor
from scripts.http_probe import connect_stats, local_opener
from scripts.workloads import tasks, correct

PROFILES = ("plain", "stock3", "stock6", "stock15", "b390")
DRAFT_FLAGS = ("-ctkd", "-ctvd", "--spec-type", "-md", "-ngld",
               "--spec-draft-n-max", "--spec-draft-sampling")
clock = time.perf_counter


def save_report(path, data, *, indent=2, ensure_ascii=True):
    """Publish one complete JSON snapshot, even when a Windows reader is polling it."""
    payload = json.dumps(data, indent=indent, ensure_ascii=ensure_ascii, allow_nan=False) + "\n"
    output = tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name+".", suffix=".tmp",
                                         mode="w", encoding="utf8", delete=False)
    tmp = Path(output.name)
    try:
        with output:
            output.write(payload)
        # A reader opened without FILE_SHARE_DELETE can briefly prevent
        # replacement. Retry the rename only, never an inference request.
        for attempt in range(8):
            try:
                tmp.replace(path)
                return
            except OSError as exc:
                if getattr(exc, "winerror", None) not in (5, 32, 33) or attempt == 7:
                    raise
                time.sleep(min(0.01 * 2**attempt, 0.2))
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def command(args, profile, port):
    binary = args.server if profile == "b390" else args.stock
    cmd, env = run.command(port, server=binary, model=args.model, draft=args.draft, context=args.context)
    if profile != "b390":
        env = {k: v for k, v in env.items() if not k.upper().startswith(run.PROFILE_PREFIXES)}
    if profile == "plain":
        for k in DRAFT_FLAGS:
            pos = cmd.index(k)
            del cmd[pos:pos+2]
    elif profile.startswith("stock"):
        cmd[cmd.index("--spec-draft-n-max")+1] = str(int(profile[5:]))
    return cmd, env


def digest(data):
    return hashlib.sha256(data).hexdigest()


def binary_id(exe):
    # A KV or draft change may affect only llama.dll or llama-common.dll.
    # Keep the original three mandatory names for earlier upstream builds.
    files = {"llama-server.exe": digest(exe.read_bytes())}
    for name in run.RUNTIME_LIBS:
        lib = exe.with_name(name)
        if name in ("llama-server-impl.dll", "ggml-vulkan.dll") or lib.is_file():
            files[name] = digest(lib.read_bytes())
    return files


def check(flag, message):
    if not flag:
        raise ValueError(message)


BATCH_KERNELS = {f"b390_{kind}cmi8_{w}": w for kind in ("", "q3k_") for w in (16, 32)}
BATCH_KERNELS["b390_q4k_cmf_64x32"] = 32
BATCH_SWITCHES = {
    "no_batch_gemm": ("CODER_B390_NO_BATCH_GEMM", "use the previous matrix kernels"),
    "no_queue_replay": ("CODER_B390_NO_QUEUE_REPLAY", "disable identical-prompt replay on the two-slot profile"),
    "no_idle_recheck": ("CODER_B390_NO_IDLE_RECHECK", "skip admission after saving idle prompts"),
    "no_queue_reuse": ("CODER_B390_NO_QUEUE_REUSE", "immediately save other idle slots"),
    "no_arrival_window": ("CODER_B390_NO_ARRIVAL_WINDOW", "skip waiting for a warm peer to arrive"),
    "no_short_turns": ("CODER_B390_NO_SHORT_TURNS", "restore the checkpoint split for short continuations"),
    "no_draft_tail": ("CODER_B390_NO_DRAFT_TAIL", "do not pad final DFlash blocks on parallel profiles"),
    "no_batch_attention": ("CODER_B390_NO_BATCH_ATTN", "use the previous split attention kernel"),
    "no_fast_cancel": ("CODER_B390_NO_FAST_CANCEL", "use one-second HTTP disconnect checks"),
    "no_shared_feedback": ("CODER_B390_NO_SHARED_FEEDBACK", "compare full shared draft windows against private timing"),
}


def add_batch_options(parser):
    for key, (_, description) in BATCH_SWITCHES.items():
        parser.add_argument("--" + key.replace("_", "-"), action="store_true", help=description)


def batch_flags(args):
    return {key: getattr(args, key) for key in BATCH_SWITCHES}


def batch_options(env, args):
    overrides = batch_flags(args)
    for key, disabled in overrides.items():
        if disabled:
            env[BATCH_SWITCHES[key][0]] = "1"
    return overrides


def cache_pack_mode(env, mode):
    if mode == "off":
        env["CODER_B390_NO_CACHE_PACK"] = "1"
    elif mode == "audit":
        env["CODER_B390_CACHE_AUDIT"] = "1"
    else:
        check(mode == "auto", "Invalid RAM cache comparison mode")


def parallel_dispatch(log):
    """Read engine markers only. The resulting benchmark file contains no prompt text."""
    packed = False
    batches = tokens = mixed = 0
    saves = restores = retained = replays = 0
    kernels = set()
    after = []
    arrival_waits = []
    short_turns = 0
    draft_tails = 0
    batch_attention = 0
    trims = removed = released = evicted = 0
    pack = dict(events=0, points=0, bytes=0, audited=0, restored=0, pack_us=0, unpack_us=0)
    by_slot = {}
    cache = None
    with log.open("r", encoding="utf8", errors="replace") as trace:
        for line in trace:
            if "B390 batch GEMM " in line:
                m = re.search(r"B390 batch GEMM (\w+) n=(\d+)\b", line)
                limit = BATCH_KERNELS.get(m[1], 0) if m else 0
                check(m is not None and limit//2 < int(m[2]) <= limit, "Invalid B390 batch width")
                kernels.add(m[1])
            elif "B390 arrival wait=" in line:
                m = re.search(r"B390 arrival wait=(\d+) ready=([01])", line)
                check(m is not None, "Missing coalescing time")
                arrival_waits.append([int(m[1]), int(m[2])])
            elif "B390 short turn suffix=" in line:
                short_turns += 1
            elif "B390 draft tail proposed=" in line:
                m = re.search(r"B390 draft tail proposed=(\d+) keep=(\d+) left=(\d+)", line)
                check(m is not None, "Missing draft limits")
                proposed, keep, left = map(int, m.groups())
                check(3 <= left <= 6 and proposed <= 6 and keep == min(proposed, left-1), "Bad draft limits")
                draft_tails += 1
            elif "B390 batch attention n=" in line:
                batch_attention += 1
            elif "B390 queued replay" in line:
                replays += 1
            elif "B390 after idle save" in line:
                m = re.search(r"B390 after idle save pending=(\d+)\b", line)
                check(m is not None and int(m[1]) > 0, "Invalid post-save queue length")
                after.append(int(m[1]))
            elif "B390 queued continuation" in line:
                retained += 1
            elif "saving prompt with length" in line:
                saves += 1
            elif "prompt cache restore took" in line:
                restores += 1
            elif "B390 compact prefill N_q=" in line:
                packed = True
            elif "B390 mixed prompt prefix=" in line:
                # Graph reuse can serve more than one batch per construction.
                mixed += 1
            elif "B390 RAM checkpoint audit failed" in line or "invalid B390 RAM checkpoint layout" in line:
                raise ValueError("RAM checkpoint validation failed")
            elif "B390 cache pack points=" in line:
                m = re.search(r"B390 cache pack points=(\d+) bytes=(\d+) audit=([01]) us=(\d+)", line)
                if m:
                    points, saved, audited, us = map(int, m.groups())
                    pack["events"] += 1
                    pack["points"] += points
                    pack["bytes"] += saved
                    pack["audited"] += points*audited
                    pack["pack_us"] += us
            elif "B390 cache unpack points=" in line:
                m = re.search(r"B390 cache unpack points=(\d+) us=(\d+)", line)
                if m:
                    pack["restored"] += int(m[1])
                    pack["unpack_us"] += int(m[2])
            elif "B390 cache trim points=" in line:
                m = re.search(r"B390 cache trim points=(\d+) bytes=(\d+)", line)
                if m:
                    trims += 1
                    removed += int(m[1])
                    released += int(m[2])
            elif "removing oldest entry" in line and "cache" in line:
                evicted += 1
            elif "cache state:" in line:
                m = re.search(r"cache state: (\d+) prompts, (\d+(?:\.\d+)?) MiB \(limits: (\d+(?:\.\d+)?) MiB", line)
                if m and (cache is None or float(m[2]) > cache["peak_mib"]):
                    # Sample the saved entries, not all system or GPU memory.
                    cache = dict(prompts_at_peak=int(m[1]), peak_mib=float(m[2]), limit_mib=float(m[3]))
            elif "draft-tail skipped=" in line:
                match = re.search(r"draft-tail skipped=(\d+) remaining=", line)
                if match:
                    batches += 1
                    n = int(match[1])
                    tokens += n
                    slot = re.search(r"\bslot=(\d+)\b", line)
                    if slot:
                        by_slot[slot[1]] = by_slot.get(slot[1], 0) + n
    result = dict(compact_prefill=packed, mixed_graphs=mixed, deferred_batches=batches, deferred_tokens=tokens,
                  deferred_by_slot=by_slot)
    if arrival_waits:
        result["arrival_waits"] = len(arrival_waits)
        result["arrival_trace"] = arrival_waits
    if short_turns:
        result["short_turns"] = short_turns
    if draft_tails:
        result["draft_tails"] = draft_tails
    if batch_attention:
        result["batch_attention"] = batch_attention
    if after:
        result["idle_rechecks"] = len(after)
        result["idle_pending"] = after
    if kernels:
        result["batch_gemm"] = sorted(kernels)
    if replays:
        check(replays <= retained, "Replays exceed queued continuations")
        result["queue_replays"] = replays
    if saves or restores or retained:
        result["idle_cache"] = dict(saves=saves, restores=restores, retained=retained)
    if cache is not None:
        result["prompt_cache"] = cache
    if cache is not None or trims or evicted or pack["events"] or pack["restored"]:
        result["cache_evictions"] = evicted
    if pack["events"] or pack["restored"]:
        result["cache_pack"] = pack
    if trims:
        result["cache_trim"] = dict(events=trims, points=removed, bytes=released)
    return result


def record_connections(info, start, ready, end):
    """Separate /health and /props from measurements, including warmups."""
    total = end[0] - start[0]
    if total:
        before = ready if ready is not None else end
        info.update(connect_retries=total, connect_retry_ms=round((end[1] - start[1])/1e6, 3),
                    startup_connect_retries=before[0] - start[0],
                    startup_connect_retry_ms=round((before[1] - start[1])/1e6, 3))


@contextmanager
def service(cmd, env, log, info):
    """Monitor the child even while a long HTTP read is blocking."""
    end = threading.Event()
    errors = []
    start = clock()
    initial_connections = connect_stats()
    ready_connections = None
    with run.exclusive_server(), monitor(stats=info) as sample, log.open("xb") as out:
        sample()
        run.prepare_cache(cmd)
        proc = subprocess.Popen(cmd, env=env, cwd=ROOT, stdout=out, stderr=subprocess.STDOUT,
                                creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)

        def guard():
            try:
                while not end.is_set():
                    delay = sample()
                    end.wait(delay)
            except Exception as exc:
                errors.append(exc)
                if proc.poll() is None:
                    proc.terminate()

        watcher = threading.Thread(target=guard, daemon=True)
        watcher.start()
        try:
            base = f"http://127.0.0.1:{cmd[cmd.index('--port')+1]}"
            client = local_opener()
            while True:
                if proc.poll() is not None or clock() - start > 240:
                    raise RuntimeError(f"Startup failed. Check {log}")
                try:
                    with client.open(base+"/health", timeout=2) as f:
                        if f.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(.15)
            info["ready_s"] = round(clock()-start, 3)
            with client.open(base+"/props", timeout=10) as f:
                props = json.load(f)
                info["ctx"] = props["default_generation_settings"]["n_ctx"]
            slots = int(cmd[cmd.index("-np")+1])
            check(props.get("total_slots", 1) == slots, "Unexpected slot count")
            check(info["ctx"] == int(cmd[cmd.index("-c")+1]) // slots, "Unexpected context")
            trace = log.read_text(encoding="utf8", errors="replace")
            check("using device Vulkan" in trace and "B390 GPU" in trace, "Expected Arc B390 via Vulkan")
            check(("b390-profile match=1 auto=1" in trace) == info.get("expect_auto", info["profile"] == "b390"),
                  "Unexpected B390 profile. Check the binaries and model.")
            check(("adding speculative implementation 'draft-dflash2'" in trace)
                  == (info["profile"] != "plain"), "Unexpected draft dispatch")
            print(info["profile"], "ready in", info["ready_s"], "s", flush=True)
            ready_connections = connect_stats()
            if "gpu_process" in info:
                from scripts.gpu_memory import observe
                with observe(proc.pid, info["gpu_process"]):
                    yield client, base
            else:
                yield client, base
        finally:
            try:
                if proc.poll() is None:
                    proc.send_signal(signal.CTRL_BREAK_EVENT)
                    proc.wait(timeout=90)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait(timeout=15)
                end.set()
                watcher.join()
            record_connections(info, initial_connections, ready_connections, connect_stats())
            if info.get("connect_retries"):
                print("Local TCP handshakes retried before HTTP send:", info["connect_retries"],
                      "during setup:", info["startup_connect_retries"], flush=True)
            if errors:
                raise errors[0]
    check(proc.returncode == 0, "Nonzero server exit")
    if info.get("slots", 1) > 1 and info.get("profile") == "b390":
        trace = info["dispatch"] = parallel_dispatch(log)
        check(not (info.get("no_batch_gemm") and trace.get("batch_gemm")), "Unexpected optimized batch")
        check(not (info.get("no_queue_reuse") and trace.get("idle_cache", {}).get("retained")),
              "Unexpected queued continuation")
        check(not ((info.get("no_idle_recheck") or info.get("no_queue_reuse")) and trace.get("idle_rechecks")),
              "Unexpected post-save admissions")
        check(not trace.get("queue_replays") or (info.get("slots") == 2 and not info.get("no_queue_replay")),
              "Unexpected queued replay")
        check(not ((info.get("no_arrival_window") or info.get("no_queue_reuse")) and trace.get("arrival_waits")), "Unexpected coalescing wait")
        check(not (info.get("no_short_turns") and trace.get("short_turns")), "Unexpected short turn")
        check(not (info.get("no_draft_tail") and trace.get("draft_tails")), "Unexpected draft tail")
        check(not (info.get("no_batch_attention") and trace.get("batch_attention")), "Unexpected batch attention")


def payload_for(case):
    _, group, prompt, _, limit, stops = case
    payload = dict(prompt=prompt, n_predict=limit, seed=42, temperature=0, stop=stops,
                   stream=True, cache_prompt=group in ("prefill", "follow", "history"))
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()


def measure(client, base, case, *, preview=False, capture=None, allow_empty=False, pinned=None, on_chunk=None):
    name, group, prompt, expected, limit, stops = case
    data = payload_for(case)
    if pinned is not None:
        # Staggered cold-prompt probes reuse the same scorers and stop rules.
        payload = dict(json.loads(data), id_slot=pinned, cache_prompt=False)
        data = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode()
    req = Request(base+"/completion", data=data, headers={"Content-Type":"application/json"})
    first = final = None
    text = []
    start = clock()
    with client.open(req, timeout=600) as stream:
        for line in stream:
            if not line.startswith(b"data:") or line.strip().endswith(b"[DONE]"):
                continue
            part = json.loads(line[5:])
            if part.get("content"):
                if first is None:
                    first = clock()
                    if on_chunk is not None:
                        on_chunk(first)
                elif on_chunk is not None:
                    on_chunk(clock())
                text.append(part["content"])
            if part.get("stop"):
                final = part
                break
    wall = clock()-start
    check(final and (first or allow_empty), f"{name}: missing response")
    tm = final["timings"]
    answer = "".join(text)
    if pinned is not None:
        check(final.get("id_slot") == pinned and tm["cache_n"] == 0 and not final.get("truncated"),
              f"{name}: expected an uncached response on slot {pinned}")
    if capture is not None:
        capture(answer)
    if preview:
        print(name, repr(answer), flush=True)
    n = int(tm["predicted_n"])
    accepted = int(tm.get("draft_n_accepted", 0))
    proposed = int(tm.get("draft_n", 0))
    check(0 < n <= limit and (tm["predicted_ms"] > 0 or allow_empty and n == 1), f"{name}: token budget or timing")
    check(0 <= accepted <= proposed, f"{name}: acceptance")
    scorer = name.removeprefix("work-") if group == "history" else name
    # Keep fixed labels only. Never archive arbitrary server text in a scorecard.
    markers = {"\n": "newline", "<|start|>": "template-start", "": None, None: None}
    return dict(name=name, group=group, request=digest(data), output=digest(answer.encode()),
                **({"slot":final["id_slot"]} if pinned is not None else {}),
                ok=correct(scorer, answer, expected) if answer else False, stop=final.get("stop_type"), n=n, limit=limit,
                stop_marker=markers.get(final.get("stopping_word"), "other"),
                cached=tm["cache_n"], prompt=tm["prompt_n"], pp_ms=round(tm["prompt_ms"], 3),
                decode_ms=round(tm["predicted_ms"], 3), first_ms=round((first-start)*1000, 2) if first else None,
                wall_ms=round(wall*1000, 2), accepted=accepted, proposed=proposed)


def execute(args, profile):
    label = args.out / profile
    dest = label.with_suffix(".json")
    check(not dest.exists(), f"Choose a new output directory to preserve {dest}")
    with socket.socket() as sk:
        sk.bind((run.HOST, 0))
        port = sk.getsockname()[1]
    cmd, env = command(args, profile, port)
    rows = []
    info = dict(profile=profile, version=run.version(), files=binary_id(Path(cmd[0])),
                complete=False, rows=rows)
    def save():
        save_report(dest, info, ensure_ascii=False)
    with service(cmd, env, label.with_suffix(".log"), info) as (client, base):
        measure(client, base, ("warm", "warm", "def add(a,b):\n    return a+b\n\ndef sub(a,b):\n", None, 32, []))
        for case in tasks():
            row = measure(client, base, case, preview=args.show_answers)
            rows.append(row)
            save()
            print(profile, row["name"], row["ok"], row["n"], "tokens",
                  round(row["n"]*1000/row["decode_ms"], 2), "t/s",
                  f"{row['accepted']}/{row['proposed']}", row["prompt"], "+", row["cached"], flush=True)
    check(profile == "plain" or sum(r["proposed"] for r in rows) > 0, "No draft statistics")
    info["complete"] = True
    save()


def check_idle():
    running = subprocess.check_output(["tasklist", "/FI", "IMAGENAME eq llama-server.exe", "/NH"])
    check(b"llama-server.exe" not in running.lower(), "Stop other llama-server processes first")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--stock", type=Path, required=True, help="Original b13681 Windows Vulkan llama-server.exe")
    ap.add_argument("--server", type=Path, default=run.SERVER)
    ap.add_argument("--model", type=Path, default=run.MODEL)
    ap.add_argument("--draft", type=Path, default=run.DRAFT)
    ap.add_argument("--context", type=int, choices=(32768,65536,131072), default=32768)
    ap.add_argument("--profiles", nargs="+", choices=PROFILES, default=["plain","b390","stock3","stock15"])
    ap.add_argument("--show-answers", action="store_true", help="print synthetic test responses to the console")
    ap.add_argument("--out", type=Path, default=ROOT / "logs" / time.strftime("%Y%m%d-%H%M%S"))
    args = ap.parse_args()
    if sys.platform != "win32":
        ap.error("Live testing requires Windows")
    check(len(set(args.profiles)) == len(args.profiles), "Repeated profile")
    check(args.stock.resolve() != args.server.resolve(), "Supply separate upstream and patched binaries")
    args.out.mkdir(exist_ok=True, parents=True)
    for profile in args.profiles:
        check_idle()
        execute(args, profile)


if __name__ == "__main__":
    main()
