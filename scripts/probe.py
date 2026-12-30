"""Diagnose synthetic benchmark misses without changing the benchmark or launcher profile."""
import argparse
import json
from pathlib import Path
import socket
import sys
from urllib.request import Request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.compare import PROFILES, check_idle, clock, command, digest, measure, run, service, tasks


def chat_payload(prompt):
    return json.dumps(dict(messages=[dict(role="user", content=prompt)], temperature=0, seed=42,
                           max_tokens=384, cache_prompt=True, stream=False)).encode()


def chat(client, base, case):
    name, _, prompt, expected, _, _ = case
    req = Request(base+"/v1/chat/completions", data=chat_payload(prompt),
                  headers={"Content-Type": "application/json"})
    start = clock()
    with client.open(req, timeout=600) as resp:
        data = json.load(resp)
    wall_ms = round(1000 * (clock() - start), 2)
    part = data["choices"][0]
    tm = data["timings"]
    answer = (part["message"].get("content") or "").strip()
    return dict(name=name, method="chat", stop=part["finish_reason"], answer=answer,
                wall_ms=wall_ms, request=digest(req.data), prompt=tm["prompt_n"], cached=tm["cache_n"],
                n=tm["predicted_n"], pp_ms=tm["prompt_ms"], decode_ms=tm["predicted_ms"],
                ok=answer == expected and part["finish_reason"] == "stop")


def probe(args, profile):
    check_idle()
    with socket.socket() as sk:
        sk.bind((run.HOST, 0))
        port = sk.getsockname()[1]
    cmd, env = command(args, profile, port)
    info = dict(profile=profile, rows=[])
    dest = args.out / (profile+".json")
    if dest.exists():
        raise FileExistsError(dest)
    cases = list(tasks())
    keys = [case for case in cases if case[1] in ("prefill", "follow")]
    audio = next(case for case in cases if case[0] == "audio_upload")

    def record(row):
        answer = row.pop("answer")
        row["output"] = digest(answer.encode())
        info["rows"].append(row)
        print(profile, row["method"], row["name"], row["ok"], repr(answer), flush=True)

    with service(cmd, env, dest.with_suffix(".log"), info) as (client, base):
        measure(client, base, ("warm", "warm", "def add(a,b):\n    return a+b\n\ndef sub(a,b):\n", None, 32, []))

        def raw(case, method):
            outputs = []
            row = measure(client, base, case, capture=outputs.append)
            record(dict(name=row["name"], method=method, stop=row["stop"],
                        has_reference=case[3] in outputs[0], marker=outputs[0].find("<|start|>"),
                        ok=row["ok"], answer=outputs[0]))

        if not args.chat_only:
            for case in keys:
                raw(case, "completion")
            raw(audio, "completion")
            raw((*audio[:-1], [*audio[-1], "<|start|>"]), "extra_stop")
        if not args.raw_only:
            for case in keys:
                record(chat(client, base, case))
    with dest.open("x", encoding="utf8") as fp:
        json.dump(info, fp, ensure_ascii=False, indent=2)
        fp.write("\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, default=run.SERVER)
    parser.add_argument("--stock", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=run.MODEL)
    parser.add_argument("--draft", type=Path, default=run.DRAFT)
    parser.add_argument("--context", type=int, default=32768, choices=(32768,65536,131072))
    parser.add_argument("--profiles", nargs="+", choices=PROFILES, default=["b390","plain"])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--raw-only", action="store_true")
    mode.add_argument("--chat-only", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    if options.server.resolve() == options.stock.resolve():
        parser.error("Supply separate upstream and patched binaries")
    options.out.mkdir(parents=True, exist_ok=True)
    for name in options.profiles:
        probe(options, name)
