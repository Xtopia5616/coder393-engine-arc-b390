"""Time repeated, uncached long inputs against an already running local server."""
import argparse
import json
from pathlib import Path
from statistics import median
import sys
from urllib.request import ProxyHandler, Request, build_opener

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.compare import check, payload_for
from scripts.workloads import correct, tasks


def measure(port, repeats):
    client = build_opener(ProxyHandler({}))

    def request(path, payload=None):
        body = json.dumps(payload).encode() if payload is not None else None
        req = Request(f"http://127.0.0.1:{port}/{path}", data=body, headers={"Content-Type": "application/json"})
        with client.open(req, timeout=240) as response:
            return json.load(response)

    ctx = request("props")["default_generation_settings"]["n_ctx"]
    case = next(c for c in tasks() if c[0] == "key0")
    payload = dict(json.loads(payload_for(case)), stream=False, cache_prompt=False)
    request("completion", dict(prompt="Warm up.", n_predict=1, temperature=0, cache_prompt=False))
    rows = []
    for i in range(repeats):
        reply = request("completion", payload)
        tm = reply["timings"]
        n, cached, elapsed = tm["prompt_n"], tm["cache_n"], tm["prompt_ms"]
        check(n == 9507 and cached == 0 and elapsed > 0, "Unexpected input length, cache reuse or timing")
        ok = correct(case[0], reply["content"], case[3]) and reply["stop_type"] != "limit"
        rows.append(dict(run=i+1, prompt=n, cached=cached, pp_ms=elapsed,
                         tps=round(1000*n/elapsed, 2), ok=ok, stop=reply["stop_type"]))
    return dict(context=ctx, rows=rows, median_input_tps=median(r["tps"] for r in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8093)
    parser.add_argument("--runs", type=int, default=3)
    args = parser.parse_args()
    if not 1 <= args.port <= 65535 or args.runs < 1:
        parser.error("Use a valid port and a positive run count.")
    stats = measure(args.port, args.runs)
    print(json.dumps(stats, indent=2, allow_nan=False))
    sys.exit(0 if all(r["ok"] for r in stats["rows"]) else 1)
