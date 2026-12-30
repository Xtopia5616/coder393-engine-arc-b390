"""Check an already running local server with a short, synthetic chat request."""
import argparse
import json
import sys
from urllib.request import ProxyHandler, Request, build_opener


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8093)
    parser.add_argument("--expect-context", type=int, help="fail if the runtime window differs")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Invalid port")
    base = f"http://127.0.0.1:{args.port}"
    client = build_opener(ProxyHandler({}))

    def request(path, payload=None):
        raw = None if payload is None else json.dumps(payload).encode()
        req = Request(base + path, data=raw, headers={"Content-Type": "application/json"})
        with client.open(req, timeout=180) as response:
            return json.load(response)

    try:
        request("/health")
        props = request("/props")
        context = props["default_generation_settings"]["n_ctx"]
        print(f"Server ready, context = {context}")
        if args.expect_context is not None and context != args.expect_context:
            raise ValueError(f"Expected context {args.expect_context}, got {context}")
        reply = request("/v1/chat/completions", {
            "messages": [{"role": "user", "content": "请计算 12 乘以 8，只输出结果的阿拉伯数字。"}],
            "temperature": 0, "max_tokens": 384, "seed": 42, "cache_prompt": False,
        })
        choice = reply["choices"][0]
        answer = (choice["message"].get("content") or "").strip()
        print(f"Answer: {answer!r}, finish reason: {choice['finish_reason']}")
        timing = reply.get("timings", {})
        print("Generation rate:", timing.get("predicted_per_second", "unavailable"), "tokens/s")
        if answer != "96" or choice["finish_reason"] != "stop":
            raise ValueError("Expected an exact answer of 96 and a normal stop")
    except (OSError, KeyError, TypeError, ValueError, IndexError) as exc:
        print(f"Smoke test failed: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
