"""Exercise v1.0.1 single-line completion behavior on an already running local B390 server."""
import argparse
import json
from pathlib import Path
import sys
from urllib.request import build_opener, ProxyHandler, Request

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.compare import check, payload_for
from scripts.workloads import tasks

MARKER = "<|start|>"


def verify(port):
    client = build_opener(ProxyHandler({}))

    def post(endpoint, data):
        req = Request(f"http://127.0.0.1:{port}/"+endpoint, json.dumps(data).encode(),
                      {"Content-Type": "application/json"})
        with client.open(req, timeout=240) as resp:
            return json.load(resp)

    token, = post("tokenize", dict(content=MARKER, add_special=False, parse_special=True))["tokens"]
    eom, = post("tokenize", dict(content="<|eom|>", add_special=False, parse_special=True))["tokens"]
    template = dict(prompt="1+1=", temperature=0, seed=42, n_predict=1,
                    cache_prompt=False, stream=False, stop=["\n"])
    checks = [
        ("line", True, {}),
        ("multiline", False, {"stop": []}),
        ("sampling", False, {"temperature": 0.7}),
        ("grammar", False, {"grammar": 'root ::= [0-9]+'}),
        ("logprobs", False, {"n_probs": 2}),
        ("preserved", False, {"preserved_tokens": [MARKER]}),
        ("preserved_eom", False, {"preserved_tokens": ["<|eom|>"]}),
        ("explicit_bias", False, {"logit_bias": [[token, 0]]}),
        ("preformatted", False, {"prompt": MARKER+"user"}),
        ("ignore_eos", False, {"ignore_eos": True}),
        ("explicit_eom", False, {"stop": ["\n", "<|eom|>"]}),
        ("explicit_stop", True, {"stop": ["\n", MARKER]}),
    ]
    for label, expected, fields in checks:
        reply = post("completion", {**template, **fields})
        settings = reply["generation_settings"]
        stops = settings["stop"]
        check(stops.count(MARKER) == int(expected), f"{label}: {stops!r}")
        biased = [entry["token"] for entry in settings["logit_bias"]]
        check((eom in biased) == (label == "line"), f"{label}: {biased!r}")
        if label == "explicit_bias":
            check(token in biased, "Lost the caller's logit bias")
        print("PASS", label)
    for case in tasks():
        if case[1] not in ("short", "edit", "prefill", "follow"):
            continue
        reply = post("completion", {**json.loads(payload_for(case)), "stream": False})
        check(reply["content"].strip() == case[3] and reply["stop_type"] != "limit", case[0])
        print("PASS", case[0], reply["stop_type"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8093)
    options = parser.parse_args()
    if not 1 <= options.port <= 65535:
        parser.error("Invalid port")
    verify(options.port)
