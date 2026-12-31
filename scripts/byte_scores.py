"""Probe native token rankings when the output limit falls inside a UTF-8 character."""
import argparse
import json
from pathlib import Path
import socket
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from launcher import run
from scripts.compare import binary_id, check, check_idle, save_report, service
from scripts.probe_slots import post, together


def split_piece(base):
    for char in ("𠀀", "𠮷", "䶵", "隹", "㐀"):
        parts = post(base, "/tokenize", dict(content=char, parse_special=False, add_special=False, with_pieces=True))
        tokens = parts["tokens"]
        if len(tokens) > 1 and all(isinstance(i["piece"], list) for i in tokens):
            check(bytes(b for t in tokens for b in t["piece"]) == char.encode(), "Wrong vocabulary round trip")
            return char, tokens[0]
    raise ValueError("No split CJK character in this vocabulary")


def render_row(request, response):
    scores = response.get("completion_probabilities", [])
    check(response["id_slot"] == request["id_slot"] and not response.get("truncated"), "Unexpected slot")
    check(response["tokens_predicted"] == len(response["tokens"]), "Bad token count")
    return dict(slot=response["id_slot"], tokens=response["tokens"],
                ids=[r["id"] for r in scores], pieces=[r["bytes"] for r in scores],
                counts=[len(r["top_logprobs"]) for r in scores])


def measure(base, slots):
    char, lead = split_piece(base)
    plain, = post(base, "/tokenize", dict(content="Z", add_special=False, with_pieces=True))["tokens"]
    rows = {}
    for mode in ("partial", "ascii", "complete"):
        queries = []
        for i in range(slots):
            token = plain if mode == "ascii" else lead
            q = dict(prompt=f"Check {mode} in slot {i}.", id_slot=i, stream=False, seed=42, temperature=0,
                     n_predict=1, cache_prompt=False, n_probs=6, return_tokens=True, post_sampling_probs=False,
                     logit_bias=[[token["id"], 150]])
            if mode == "complete":
                q.update(grammar='root ::= "' + char + '"', n_predict=len(char.encode())+1)
            queries.append(q)
        replies = together(base, queries)
        rows[mode] = [render_row(q, r) for q, r in zip(queries, replies, strict=True)]
    return dict(char=list(char.encode()), lead=lead, plain=plain["id"], rows=rows)


def evaluate(data):
    check(data["complete"] and data["slots"] in (1, 2, 4), "Incomplete test")
    char, lead = data["char"], data["lead"]
    check(bytes(char).decode() in ("𠀀", "𠮷", "䶵", "隹", "㐀") and
          0 < len(lead["piece"]) < len(char) and char[:len(lead["piece"])] == lead["piece"], "Bad piece")
    check(set(data["rows"]) == {"partial", "ascii", "complete"}, "Missing test")
    result = {}
    for mode, rows in data["rows"].items():
        check([r["slot"] for r in rows] == list(range(data["slots"])), "Incomplete coverage")
        passed = 0
        for row in rows:
            tokens = row["tokens"]
            first = data["plain"] if mode == "ascii" else lead["id"]
            check(tokens and tokens[0] == first and (len(tokens) > 1 if mode == "complete" else len(tokens) == 1),
                  "Did not force the expected leading token")
            expected = {"partial": lead["piece"], "ascii": [90], "complete": char}[mode]
            passed += (row["ids"] == tokens and row["counts"] == [6]*len(tokens)
                       and len(row["pieces"]) == len(tokens)
                       and row["pieces"][0] == expected[:1 if mode=="ascii" else len(lead["piece"])]
                       and [b for p in row["pieces"] for b in p] == expected)
        result[mode] = passed
    return result


def execute(a):
    check_idle()
    with socket.socket() as sock:
        sock.bind((run.HOST, 0))
        port = sock.getsockname()[1]
    cmd, env = run.command(port=port, server=a.server, slots=a.slots, context=131072, spellbreak=True)
    run.validate_files(cmd, full=True)
    run.validate_parallel(cmd)
    a.out.mkdir(parents=True, exist_ok=False)
    data = dict(profile="b390", runtime=run.runtime_version(cmd[0]), files=binary_id(Path(cmd[0])),
                slots=a.slots, target="spellbreak", complete=False)
    if a.gpu_memory:
        data["gpu_process"] = {}
    try:
        with service(cmd, env, a.out/"server.log", data) as (_, base):
            data.update(measure(base, a.slots))
        data["scores"] = evaluate(dict(data, complete=True))
        data["complete"] = True
        print(data["scores"])
        return all(n == a.slots for n in data["scores"].values())
    finally:
        save_report(a.out/"run.json", data, indent=1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--slots", type=int, choices=(1, 2, 4), default=2)
    parser.add_argument("--gpu-memory", action="store_true")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--server", type=Path)
    sys.exit(0 if execute(parser.parse_args()) else 2)
