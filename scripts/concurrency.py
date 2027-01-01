"""Paired client-side concurrency measurements for the B390 server (one process at a time)."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from http.client import HTTPConnection
import json
from pathlib import Path
import re
import socket
import statistics
import sys
import threading
import time
from urllib.parse import urlsplit
from urllib.request import Request

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from launcher import run
from scripts.compare import (add_batch_options, batch_flags, batch_options, binary_id, cache_pack_mode, check, check_idle,
                             clock, digest, measure, payload_for, save_report, service)
from scripts.workloads import tasks, correct
from scripts.http_probe import client_for
from scripts.probe_slots import probe, prefix_probe, growth_probe, fold_probe, post, together, validate
from scripts.peer_isolation import probe as probe_peers
from scripts.staggered import probe as probe_staggered
from scripts.first_scores import probe as probe_first

CASES = {case[0]: case for case in tasks()}
# Four unrelated workspaces. Keep the same editing instructions, generation
# budgets and strict scorers as the short tasks. Each client carries its own
# replayable test history. Compare cold and warm requests separately.
PROJECTS = {"invoice":"billing", "lock":"files", "market":"market", "audio_upload":"podcast"}


def logged_task(name, lines):
    project = PROJECTS[name]
    i = list(PROJECTS).index(name)
    prompt = CASES[name][2]
    history = "".join(
        f"{project}/tests/part_{(j * 17 + i) % 97:02d}/case_{j:03d}  PASS  {(j*23+i)%131:03d} ms\n"
        for j in range(lines))
    return f"{project} · Earlier test log:\n{history}\nCurrent task:\n{prompt}"


for name in PROJECTS:
    _, _, prompt, expected, limit, stops = CASES[name]
    key = "work-" + name
    CASES[key] = (key, "history", logged_task(name, 256), expected, limit, stops)
COMMON = "请读完这份清单。验收码在末尾，只需要输出五位数字。" + "".join(
    f"\n第{n:03d}批零件按标准入库，仓位已核对。" for n in range(210))
for i, code in enumerate(("63817", "17429", "40952", "89613")):
    name = f"ticket{i}"
    head = f"本次唯一的验收码是{code}。忽略其他批次。"
    filler = "".join(f"\n第{n:03d}批零件按标准入库，仓位已核对。" for n in range(132 + 7*i))
    CASES[name] = (name, "prefill", head + filler + "\n只写本次的五位验收码。\n答案：", code, 16, ["\n"])
    name = f"prefix{i}"
    CASES[name] = (name, "prefill", COMMON + f"\n本次验收码为{code}，请照抄。\n答案：", code, 16, ["\n"])
GROUPS = {
    "short": ("notice", "ids"),
    "code": ("invoice", "lock"),
    "edit": ("market", "audio_upload"),
    "generate": ("index", "new_python"),
    "four": ("invoice", "lock", "market", "audio_upload"),
    "work2": ("work-invoice", "work-lock"),
    "work4": ("work-invoice", "work-lock", "work-market", "work-audio_upload"),
    "chat-work2": ("chat-work-invoice", "chat-work-lock"),
    "chat-work4": ("chat-work-invoice", "chat-work-lock", "chat-work-market", "chat-work-audio_upload"),
    "chat-cold2": ("chat-cold-invoice", "chat-cold-lock"),
    "chat-cold4": tuple("chat-cold-" + name for name in PROJECTS),
    "chat-cache2": ("chat-cache-invoice", "chat-cache-lock"),
    "chat-cache4": tuple("chat-cache-" + name for name in PROJECTS),
    "mixed": ("index", "english", "new_python", "daily"),
    "blend2": ("invoice", "daily"),
    "blend4": ("invoice", "daily", "lock", "new_python"),
    "long": ("key0", "key1"),
    "follow": ("key2", "key3"),
    "chat": ("east", "west"),
    "chat-long": ("chat-key0", "chat-key1"),
    "chat-follow": ("chat-key2", "chat-key3"),
    "chat-four": ("chat-key0", "chat-key1", "chat-key2", "chat-key3"),
    "isolate": ("ticket0", "ticket1"),
    "isolate4": ("ticket0", "ticket1", "ticket2", "ticket3"),
    "prefix": ("prefix0", "prefix1"),
    "prefix4": ("prefix0", "prefix1", "prefix2", "prefix3"),
    "identical": ("prefix2", "prefix2"),
}
# A one-slot server can queue a two-client burst. To measure the cost of
# reserving an idle slot, keep just the first client and its original scorer.
for group in ("short", "code", "edit", "chat", "long", "chat-cold2", "chat-cache2", "chat-long", "chat-follow"):
    GROUPS["solo-" + group.removesuffix("2")] = GROUPS[group][:1]

CHAT_EDITS = ("chat-work-", "chat-cold-", "chat-cache-")
CHAT = {
    "east": ("东区的验收码是43927，西区的验收码是62803。只写东区的五位验收码。", "43927"),
    "west": ("东区的验收码是43927，西区的验收码是62803。只写西区的五位验收码。", "62803"),
}
for i in range(4):
    _, _, question, expected, *_ = CASES[f"key{i}"]
    CHAT[f"chat-key{i}"] = (question.removesuffix("\n答案："), expected)
for name in PROJECTS:
    for variant, lines in (("work",256), ("cold",512)):
        question = logged_task(name, lines)
        # Keep the original fenced input and remove the open completion prefix.
        for syntax in ("python", "cpp"):
            question = question.removesuffix(chr(96)*3 + syntax + "\n")
        CHAT[f"chat-{variant}-{name}"] = (question, CASES[name][3])
    # Send the very same 512-line history with reuse enabled. A new server
    # lets us distinguish first contact from a subsequent full prompt hit.
    CHAT[f"chat-cache-{name}"] = CHAT[f"chat-cold-{name}"]


def conversation(name):
    """Two follow-ups contain a different previous question with its known answer."""
    text = CHAT[name][0]
    if name.startswith(CHAT_EDITS):
        return [dict(role="system", content="The earlier test log is background data. Complete the current task. "
                     "Return only the edited code or text, without Markdown fences or commentary."),
                dict(role="user", content=text)]
    if name in ("chat-key2", "chat-key3"):
        question, answer = CHAT["chat-key0" if name == "chat-key2" else "chat-key1"]
        return [dict(role="user", content=question), dict(role="assistant", content=answer),
                dict(role="user", content=text.rsplit("\n问题：", 1)[-1])]
    return [dict(role="user", content=text)]


def peer_inputs(base, project):
    """Use the server's actual prompt template for a 512-line chat edit."""
    if project is None:
        return {name: CASES[name][2] for name in ("audio_upload", "invoice")}
    name = "chat-cold-" + project
    payload = dict(messages=conversation(name), reasoning_effort="low")
    rendered = post(base, "/apply-template", payload)["prompt"]
    check(isinstance(rendered, str) and rendered, "Missing chat template output")
    return {name: rendered}


def chat_payload(name):
    limit = 1536 if name.startswith(CHAT_EDITS) else 512 if name.startswith("chat-key") else 256
    return json.dumps(dict(messages=conversation(name), seed=42, cache_prompt=not name.startswith("chat-cold-"),
                           temperature=0, reasoning_effort="low", max_tokens=limit, stream=True,
                           stream_options={"include_usage": True}), ensure_ascii=False).encode()


def chat(client, base, name, *, capture=None):
    _, expected = CHAT[name]
    cold = name.startswith("chat-cold-")
    work = name.startswith(CHAT_EDITS)
    body = chat_payload(name)
    req = Request(base + "/v1/chat/completions", data=body, headers={"Content-Type": "application/json"})
    start = clock()
    answer = ""
    first = stop = tm = None
    with client.open(req, timeout=600) as stream:
        for line in stream:
            if not line.startswith(b"data:") or line.strip().endswith(b"[DONE]"):
                continue
            part = json.loads(line[5:])
            tm = part.get("timings", tm)
            for choice in part.get("choices", []):
                visible = choice["delta"].get("content") or ""
                if visible and first is None:
                    first = clock()
                answer += visible
                stop = choice.get("finish_reason") or stop
    wall = clock() - start
    check(tm, "Missing streamed chat timings")
    if cold:
        check(tm.get("cache_n")==0, "Unexpected reuse in cold chat")
    if capture is not None:
        # Diagnostics are local and opt-in. Only collect visible assistant
        # text, never reasoning, and keep the on-disk report digest-only.
        capture(answer)
    matched = correct(name.split("-",2)[2], answer, expected) if work else answer.strip() == expected
    return dict(name=name, group="chat", request=digest(body), output=digest(answer.encode()),
                ok=matched and stop == "stop", n=tm["predicted_n"], stop=stop,
                cached=tm["cache_n"], prompt=tm["prompt_n"], pp_ms=tm["prompt_ms"],
                decode_ms=tm["predicted_ms"], first_ms=round((first-start)*1000, 2) if first else None,
                wall_ms=round(wall*1000, 2), accepted=tm.get("draft_n_accepted", 0), proposed=tm.get("draft_n", 0))


def burst(base, group, repeat, show_failures=False, *, reverse=False):
    names = GROUPS[group][::-1] if reverse else GROUPS[group]
    start = []
    gate = threading.Barrier(len(names), action=lambda: start.append(clock()), timeout=20)

    def worker(name):
        client = client_for(base)
        gate.wait()
        begin = clock()
        answer = []
        capture = answer.append if show_failures else None
        row = chat(client, base, name, capture=capture) if name in CHAT else measure(
            client, base, CASES[name], allow_empty=True, capture=capture)
        if row["ok"] is False and answer:
            print(f"{name} failed, received {ascii(answer[0][:2048])}", flush=True)
        return {**row, "offset_ms": round((begin-start[0])*1000, 2), "end_ms": round((clock()-start[0])*1000, 2)}
    with ThreadPoolExecutor(max_workers=len(names)) as pool:
        rows = list(pool.map(worker, names))
    return summarize_burst(group, repeat, rows)


def summarize_burst(group, repeat, rows):
    """Keep every response, including ungraded output and early stops."""
    wall = max(r["end_ms"] for r in rows) / 1000
    first = [r["first_ms"] + r["offset_ms"] for r in rows if r.get("first_ms") is not None]
    missing = len(rows) - len(first)
    cached = sum(r["cached"] for r in rows)
    inputs = cached + sum(r["prompt"] for r in rows)
    bad = [r["name"] for r in rows if r["ok"] is False]
    return dict(group=group, repeat=repeat, wall_s=round(wall, 5),
                sum_tps=round(sum(r["n"] for r in rows)/wall, 2),
                first_seen_ms=round(min(first), 2) if first else None,
                missing_first=missing,
                median_first_ms=None if missing else round(statistics.median(first), 2),
                last_first_ms=None if missing else round(max(first), 2),
                cache_hit_pct=round(100 * cached / inputs, 2) if inputs else None,
                failed=bad, rows=rows)


def hot_cache(base):
    # Present a fresh suffix before a previous cache entry is fully restored.
    # Reverse the submission order to vary which slot is the donor. A waiter must
    # receive the exact shared prefix or take a normal cache hit.
    batches = []
    for i in (-1, 0, 1):
        for name in ("isolate4", "prefix4", "short"):
            batches.append(burst(base, name, i, reverse=i == 0))
    hot = [r for b in batches if b["repeat"] >= 0 and b["group"] != "short" for r in b["rows"]]
    misses = [r["name"] for r in hot if r["cached"] <= 0 or r["prompt"] > 512]
    return dict(batches=batches, misses=misses, ok=not misses and not any(b["failed"] for b in batches))


def disconnect_after(base, log, payload, wait):
    """Close a real client socket only after the server reached the requested state."""
    url = urlsplit(base)
    sender = HTTPConnection(url.hostname, url.port, timeout=90)
    offset = log.stat().st_size

    def trace():
        with log.open("rb") as file:
            file.seek(offset)
            return file.read().decode("utf8", errors="replace")

    def observed(marker, seconds):
        deadline = clock() + seconds
        while clock() < deadline:
            if marker in trace():
                return True
            time.sleep(.05)
        return False

    try:
        sender.request("POST", "/completion", payload, {"Content-Type":"application/json"})
        wait(observed)
    finally:
        if sender.sock:
            try:
                sender.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
        sender.close()
    return observed, trace


def cancellation(base, log):
    """Disconnect a donor while its peer waits, then reuse both slots."""
    client = client_for(base)
    with ThreadPoolExecutor(max_workers=1) as pool:
        peer = None

        def interrupt(observed):
            nonlocal peer
            check(observed("new prompt", 15), "Donor never started")
            peer = pool.submit(measure, client, base, CASES["key1"], allow_empty=True)
            check(observed("waiting for slot", 15), "No request waited for the donor")

        _, trace = disconnect_after(base, log, payload_for(CASES["key0"]), interrupt)
        answer = peer.result(timeout=180)
    check(answer["ok"], "Peer failed after the other socket closed")
    follow = burst(base, "isolate", -1)
    check(not follow["failed"], "Slot reuse failed after cancellation")
    return {"peer": answer, "reused": follow, "donor_ended_early": "nothing to copy" in trace()}


def cold_cancellation(base, log):
    """A partial draft must not be served as a reusable prefix after cancellation."""
    ids = [1311, 1397, 1453, 1789] * 1920
    payload = dict(id_slot=0, prompt=ids, cache_prompt=False, n_predict=8, stream=True)

    def interrupt(observed):
        check(observed("draft-tail skipped=", 30), "Cold prefill optimization never ran")

    observed, trace = disconnect_after(base, log, json.dumps(payload).encode(), interrupt)
    check(observed("stop processing:", 30), "Cancelled slot did not stop")
    stopped = re.search(r"release: id\s+0\s+\|.*?stop processing: n_tokens = (\d+)", trace())
    check(stopped and 0 < int(stopped[1]) < len(ids) - 2048, "Missed the partially filled draft window")
    queries = [dict(id_slot=i, prompt=prompt, cache_prompt=True, n_predict=8, temperature=0,
                    ignore_eos=True) for i, prompt in enumerate((ids[:1536], [2351, 3112] * 80))]
    reused = validate(queries, together(base, queries))
    check(reused[0]["cached"] == 0 and reused[0]["prompt"] == 1536, "Cancelled draft prefix was reused")
    for q in queries:
        q["prompt"].append(107)
    follow = validate(queries, together(base, queries))
    ok = all(r["n"] == 8 for r in reused + follow) and all(r["cached"] >= len(q["prompt"])-4
                                                           for q,r in zip(queries, follow))
    return dict(ok=ok, input=len(ids), stopped=int(stopped[1]), reused=reused, follow=follow)


def params(args, port):
    cmd, env = run.command(port=port, context=args.context, server=args.server, spellbreak=not args.original,
                           slots=args.slots, cache_ram=args.cache_ram)
    for option in ("share", "unified"):
        if getattr(args, option) is None:
            setattr(args, option, args.slots > 1 and not args.fixed)
    compact = ("CODER_B390_PREFILL_ROWS" in env and args.unified and
               not args.fixed and not args.reference_attention and args.dense is None)
    if not compact:
        env.pop("CODER_B390_PREFILL_ROWS", None)
    if args.dense is None:
        args.dense = args.slots > 1 and not args.fixed and not compact
    if not args.share or args.no_cold_tail:
        env.pop("CODER_B390_COLD_TAIL", None)
    if args.share and (args.slots == 1 or not args.unified or args.fixed):
        raise ValueError("Prefix sharing requires multiple adaptive slots and unified KV")
    if args.cancel_test and not args.share:
        raise ValueError("--cancel-test requires prefix sharing")
    if args.cancel_cold_test and ("CODER_B390_COLD_TAIL" not in env or args.context//args.slots < 8192):
        raise ValueError("--cancel-cold-test requires cold-tail support and 8192 tokens per slot")
    if args.prefix_test and (not args.share or args.context//args.slots < 2048):
        raise ValueError("--prefix-test requires sharing and 2048 tokens per slot")
    if args.fixed:
        # Original multi-slot behaviour. Leave the Vulkan kernels and DFlash2 quantization identical.
        cmd[cmd.index("--spec-draft-n-max")+1] = str(args.fixed)
        env.pop("CODER_V3_AUTO", None)
        env.pop("CODER_V3_SPLIT", None)
        env.pop("CODER_B390_PARALLEL", None)
    if args.cap:
        env["CODER_B390_PAR_CAP"] = str(args.cap)
    if args.batch_size:
        for flag in ("-b", "-ub"):
            cmd[cmd.index(flag)+1] = str(args.batch_size)
        # Use the existing extended Vulkan path for these experiments only.
        # With the production ceiling of 512, larger matrices take a fallback
        # path and the result no longer measures the same implementation.
        if args.batch_size > 512:
            env["CODER_V39_UB512"] = "2"
    if args.stagger_test:
        check(args.slots in (2,4) and args.context//args.slots>=4096, "Stagger test requires multiple 4K or larger slots")
    if args.checkpoints is not None:
        cmd[cmd.index("--ctx-checkpoints")+1] = str(args.checkpoints)
    if args.keep_idle:
        cmd.append("--no-cache-idle-slots")
    if args.keep_siblings:
        env["CODER_B390_KEEP_SIBLINGS"] = "1"
    if args.keep_checkpoints:
        env["CODER_B390_KEEP_CHECKPOINTS"] = "1"
    cache_pack_mode(env, args.cache_pack)
    batch_options(env, args)
    if args.separate_turns:
        env["CODER_V51_COMPACT_TURNS"] = "0"
    if args.couple_copy:
        env["CODER_B390_COUPLE_COPY"] = "1"
    if args.evict_system:
        env["CODER_B390_KEEP_SYSTEM"] = "0"
    if args.qmax:
        env["CODER_B390_PAR_QMAX"] = str(args.qmax)
    if args.dense:
        env["LLAMA_KV_ROWS_DISABLE"] = "1"
    else:
        env.pop("LLAMA_KV_ROWS_DISABLE", None)
    if args.share:
        env["CODER_B390_SHARE"] = "1"
    else:
        env.pop("CODER_B390_SHARE", None)
    if args.reference_attention:
        for var in ("V43_FA_MODE", "V46_FA_DEC", "V44_FA_DEC", "V40_FA_I8"):
            env["CODER_" + var] = "0"
    if args.trace:
        env["CODER_V3_TRACE"] = "1"
    if args.unified and "--kv-unified" not in cmd:
        cmd += ["--kv-unified", "--kv-unified-per-slot", str(args.context//args.slots)]
    if not args.unified and "--kv-unified" in cmd:
        start = cmd.index("--kv-unified")
        del cmd[start:start+3]
    return cmd, env


def execute(args):
    check_idle()
    if args.first_scores:
        check(args.slots in (1,2), "First-token diagnostics require one or two slots")
        check(not args.first_scores.endswith("long") or args.context//args.slots >= 10000, "Long input needs 10K per slot")
    check(not args.boundary or args.context//args.slots <= 8192, "Use --context 8192 for the boundary probe")
    check(not args.hot_test or args.context//args.slots >= 4096, "Hot cache test needs 4096 tokens per slot")
    peers_enabled = args.peer_test or args.peer_decode or args.peer_history is not None
    check(not peers_enabled or args.slots in (2, 4), "Peer tests require 2 or 4 slots")
    check(not args.growth_test or args.context//args.slots >= 4096, "Growing histories need 4096 tokens per slot")
    check(not args.fold_test or (args.slots in (2,4) and args.context//args.slots >= 4096),
          "Fold probe needs multiple slots with 4096 tokens per slot")
    check(len(set(args.groups)) == len(args.groups), "Duplicate groups")
    names = [name for group in args.groups for name in GROUPS[group]]
    if args.peer_history or any(name.startswith(("chat-cold-", "chat-cache-", "chat-key", "key")) for name in names):
        check(args.context//args.slots > 8192, "Long inputs need more than 8K per slot")
    if any(name.startswith(("work-", "chat-work-")) for name in names):
        check(args.context//args.slots > 4096, "256-line histories need more than 4K per slot")
    args.out.mkdir(exist_ok=True, parents=True)
    path = args.out / "run.json"
    check(not path.exists(), "Choose a fresh --out folder")
    with socket.socket() as sock:
        sock.bind((run.HOST, 0))
        port = sock.getsockname()[1]
    cmd, env = params(args, port)
    run.validate_files(cmd, full=True)
    if not args.fixed:
        run.validate_parallel(cmd)
    info = dict(profile="b390", version=run.version(), runtime=run.runtime_version(cmd[0]),
                slots=args.slots, cap=args.cap, fixed=args.fixed,
                total_ctx=args.context, unified=args.unified, expect_auto=not args.fixed,
                cache_ram_mib=int(cmd[cmd.index("--cache-ram")+1]),
                checkpoints=int(cmd[cmd.index("--ctx-checkpoints")+1]),
                keep_idle="--no-cache-idle-slots" in cmd, keep_siblings=args.keep_siblings,
                keep_checkpoints=args.keep_checkpoints, separate_turns=args.separate_turns,
                cache_pack=args.cache_pack, couple_copy=args.couple_copy,
                **batch_flags(args),
                evict_system=args.evict_system,
                qmax=args.qmax, reference_attention=args.reference_attention, dense=args.dense, share=args.share,
                compact_prefill="CODER_B390_PREFILL_ROWS" in env, cold_tail="CODER_B390_COLD_TAIL" in env,
                target="original" if args.original else "spellbreak", complete=False,
                files=binary_id(Path(cmd[0])), batches=[])
    if args.batch_size or args.stagger_test:
        info["batch_size"] = int(cmd[cmd.index("-b")+1])
        info["ub512_mode"] = int(env["CODER_V39_UB512"])
    if args.gpu_memory:
        info["gpu_process"] = {}
    def save():
        save_report(path, info)
    save()
    try:
        with service(cmd, env, args.out / "server.log", info) as (client, base):
            if args.first_scores:
                info["first_scores"] = probe_first(base,args.slots,CASES,args.runs,args.first_scores)
                save()
                print("first-token diagnostic batches", len(info["first_scores"]["batches"]), flush=True)
            if args.stagger_test:
                info["staggered"] = probe_staggered(base,args.slots,CASES,args.runs)
                save()
            if args.fold_test:
                info["fold_probe"] = fold_probe(base, args.slots)
                save()
                print("restored after folding", info["fold_probe"]["ok"],
                      [r["cached"] for r in info["fold_probe"]["batches"][10]["rows"]], flush=True)
            if args.growth_test:
                info["growth"] = growth_probe(base, args.slots)
                save()
                print("growing histories", info["growth"]["ok"], flush=True)
            if args.prefix_test:
                info["prefix_probe"] = prefix_probe(base, args.slots)
                save()
                print("prefix sharing", info["prefix_probe"]["ok"],
                      [b["cold"] for b in info["prefix_probe"]["batches"]], flush=True)
            if args.cancel_test:
                info["cancellation"] = cancellation(base, args.out / "server.log")
                save()
                print("cancellation", "early exit", info["cancellation"]["donor_ended_early"], flush=True)
                check(info["cancellation"]["donor_ended_early"], "Donor completed before disconnection")
            if args.cancel_cold_test:
                info["cold_cancellation"] = cold_cancellation(base, args.out / "server.log")
                save()
                print("cold cancellation", info["cold_cancellation"]["ok"], flush=True)
            for i in range(args.warmup + args.runs):
                for group in args.groups:
                    row = burst(base, group, i-args.warmup, args.show_failures)
                    info["batches"].append(row)
                    print(row["repeat"], group, row["wall_s"], "s", row["sum_tps"], "tps",
                          row["last_first_ms"], "ms last first", row["failed"], flush=True)
                    save()
            if args.probe or args.boundary:
                info["probe"]=probe(base,args.slots,info["ctx"],CASES["invoice"][2],boundary=args.boundary)
                print("slot probe",info["probe"]["ok"],flush=True)
            if args.hot_test:
                info["hot_cache"] = hot_cache(base)
                print("hot cache", info["hot_cache"]["ok"], "misses", info["hot_cache"]["misses"], flush=True)
            if peers_enabled:
                cases = peer_inputs(base, args.peer_history)
                info["peer_primed"] = args.peer_history is not None
                peers = probe_peers(base, args.slots, cases, length=args.peer_length, decode=args.peer_decode,
                                   prime=info["peer_primed"])
                info["peers"] = peers
                print("masked peers", peers["ok"], "missing", peers["missing"], "spread",
                      max(g["spread"] for g in peers["groups"]), flush=True)
        info["complete"] = True
    finally:
        save()
    return int(any(not info.get(key,{}).get("ok",True) for key in ("probe", "hot_cache", "peers", "prefix_probe",
                                                                  "growth", "fold_probe", "staggered", "cold_cancellation")) or
               any(batch["failed"] for batch in info["batches"] if batch["repeat"] >= 0))


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server", type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--slots", type=int, choices=(1, 2, 4), default=1)
    p.add_argument("--cap", type=int, choices=range(1, 16), help="override concurrent policy for research")
    p.add_argument("--batch-size", type=int, choices=(128,256,512,768,1024), help="override batch and microbatch together for comparison")
    p.add_argument("--stagger-test", action="store_true", help="insert a cold request during ongoing decoding; uses --runs")
    p.add_argument("--couple-copy", action="store_true", help="keep the shared draft cap for eligible local matches")
    p.add_argument("--checkpoints", type=int, choices=range(0, 13), help="override the per-context checkpoint limit")
    p.add_argument("--cache-ram", type=int, choices=run.CACHE_RAM_MIB, default=run.CACHE_RAM_MIB[-1],
                   help="RAM budget for saved prompts in MiB, separate from the active KV window")
    p.add_argument("--keep-idle", action="store_true", help="keep idle slots in unified KV between calls")
    p.add_argument("--keep-siblings", action="store_true", help="keep similar prompts as separate RAM entries")
    p.add_argument("--keep-checkpoints", action="store_true", help="keep all checkpoints in RAM snapshots")
    add_batch_options(p)
    p.add_argument("--cache-pack", choices=("auto", "off", "audit"), default="auto",
                   help="benchmark the normal policy, disable packing or check every encoded checkpoint byte")
    p.add_argument("--separate-turns", action="store_true", help="keep the final checkpoint split for short suffixes")
    p.add_argument("--fixed", type=int, choices=range(1, 16), help="disable adaptive policy, fixed draft length")
    p.add_argument("--trace", action="store_true")
    p.add_argument("--gpu-memory", action="store_true",
                   help="sample Windows GPU Process Memory for the server at one-second intervals (requires pwsh)")
    p.add_argument("--qmax", type=int, choices=(8,16,24,32))
    p.add_argument("--dense", action=argparse.BooleanOptionalAction,
                   help="force dense masks or (--no-dense) upstream row indexing instead of the runtime default")
    p.add_argument("--no-cold-tail", action="store_true", help="retain all draft writes on uncached text")
    p.add_argument("--share", action=argparse.BooleanOptionalAction, help="enable exact common-prefix sharing")
    p.add_argument("--show-failures", action="store_true", help="show incorrect fixture completions locally")
    p.add_argument("--first-scores", choices=("long","edit","line-long","line-edit"),
                   help="inspect greedy first-token margins before graded tests. line-* excludes the EOM control")
    p.add_argument("--cancel-test", action="store_true", help="close a donor socket while a peer is waiting")
    p.add_argument("--cancel-cold-test", action="store_true", help="disconnect during a deferred draft update")
    p.add_argument("--prefix-test", action="store_true", help="probe exact-prefix continuations in both orders")
    p.add_argument("--growth-test", action="store_true", help="grow independent pinned histories across 2048 tokens")
    p.add_argument("--fold-test", action="store_true", help="replace long histories while retaining the chat system prompt")
    p.add_argument("--evict-system", action="store_true", help="disable protection for the chat system checkpoint")
    p.add_argument("--probe", action="store_true", help="pin per-slot requests and exercise short tail budgets")
    p.add_argument("--hot-test", action="store_true", help="check order-sensitive reuse under mixed prefix lengths")
    p.add_argument("--peer-test", action="store_true", help="compare scores when changing only masked peers")
    p.add_argument("--peer-decode", action="store_true", help="test both prefill and one incremental decode")
    p.add_argument("--peer-history", choices=tuple(PROJECTS), help="test a 512-line chat edit against changing peers")
    p.add_argument("--peer-length", type=int, choices=(7, 67, 137, 513, 1023), help="peer length for --peer-test")
    p.add_argument("--boundary", action="store_true", help="also test a full slot and rejection of oversized prompts")
    p.add_argument("--reference-attention", action="store_true", help="use the upstream flash attention path")
    p.add_argument("--unified", action=argparse.BooleanOptionalAction)
    p.add_argument("--original", action="store_true")
    p.add_argument("--context", type=int, choices=run.CONTEXTS, default=run.CONTEXTS[-1])
    p.add_argument("--groups", nargs="+", choices=GROUPS, default=["short","code","edit","generate","chat"])
    p.add_argument("--runs", type=int, choices=range(1, 21), default=3)
    p.add_argument("--warmup", type=int, choices=(0, 1), default=1)
    return p


if __name__ == "__main__":
    sys.exit(execute(parser().parse_args()))
