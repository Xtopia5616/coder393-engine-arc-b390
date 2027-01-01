"""Check simultaneous loopback POSTs using the probe clients without an LLM."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from launcher import ram_guard, run
from scripts import batch_probe, probe_slots
from scripts.http_probe import LoopbackConnection, connect_stats
from scripts.compare import check, check_idle, save_report

BATCHES = 41


class Echo(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    disable_nagle_algorithm = True
    timeout = 5

    def log_message(self, *args):
        pass

    def do_POST(self):
        size = int(self.headers.get("Content-Length", -1))
        if self.path != "/completion" or not 0 < size <= 65536:
            self.send_error(400)
            return
        data = json.loads(self.rfile.read(size))
        n = len(data["prompt"])
        i, t = data["index"], data["batch"]
        result = json.dumps([i, t, n]).encode()
        time.sleep(.05)
        with self.server.lock:
            self.server.posts += 1
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(result)))
        self.end_headers()
        self.wfile.write(result)


class Server(ThreadingHTTPServer):
    request_queue_size = 128
    sockets = posts = 0

    def get_request(self):
        sock = super().get_request()
        with self.lock:
            self.sockets += 1
        return sock


def plan():
    for repeat in range(4):
        modes = ["urllib", "fresh", "reuse"]
        if repeat % 2:
            modes.reverse()
        for n in ([2, 4] if repeat % 2 == 0 else [4, 2]):
            for mode in modes:
                yield repeat, n, mode


def test(repeat, n, mode, sample):
    before, start = connect_stats()
    report = dict(repeat=repeat, clients=n, mode=mode, batches=0, error=None)
    with Server(("127.0.0.1", 0), Echo) as server:
        server.lock = threading.Lock()
        port = server.server_address[1]
        clients = None if mode == "urllib" else batch_probe.Connections(port, n, reuse=mode == "reuse")
        worker = threading.Thread(target=server.serve_forever, args=(.05,))
        worker.start()
        try:
            for t in range(BATCHES):
                sample()
                expected = [[i, t, 4096 + 11*i + t*5] for i in range(n)]
                queries = [dict(index=i, batch=t, prompt=[12237]*size) for i, t, size in expected]
                if clients:
                    replies = clients.together(queries)
                else:
                    replies = probe_slots.together(f"http://127.0.0.1:{port}", queries)
                check(replies == expected, "Mismatched echo")
                report["batches"] += 1
        except OSError as exc:
            reason = getattr(exc, "reason", exc)
            report["error"] = getattr(reason, "winerror", None) or getattr(reason, "errno", None) or type(exc).__name__
        finally:
            if clients:
                clients.close()
            server.shutdown()
            worker.join()
    after, end = connect_stats()
    report.update(sockets=server.sockets, posts=server.posts, retries=after-before, retry_ms=round((end-start)/1e6, 3))
    return report


def verify(data):
    rows = data["cases"]
    check(data["min_free_mib"] >= 256 and len(rows) == len(list(plan())), "Missing cases")
    summary = {}
    for d, (repeat, n, mode) in zip(rows, plan(), strict=True):
        check((d["repeat"], d["clients"], d["mode"]) == (repeat, n, mode), "Wrong load")
        retries = d.get("retries", 0)
        check(type(retries) is int and 0 <= retries <= d["sockets"] + n and
              (data.get("recover") or not retries), "Invalid retry count")
        stall = d.get("retry_ms", 0)
        check(0 <= stall < float("inf") and (retries > 0 or stall == 0), "Invalid connection delay")
        total = n * d["batches"]
        check(0 <= total <= n*BATCHES and total <= d["posts"] <= total+n, "Inconsistent request count")
        if d["error"] is None:
            check(d["batches"] == BATCHES and total == d["posts"], "Incomplete echo")
            check(d["sockets"] == (n if mode == "reuse" else total), "Unexpected socket lifetime")
        else:
            check(d["batches"] < BATCHES, "Unexpected error")
        s = summary.setdefault(f"{n}-{mode}", [0, 0, 0, 0])
        for i, key in enumerate(("batches", "sockets", "posts")):
            s[i] += d[key]
        s[3] += int(d["error"] is not None)
    return summary


def main():
    if len(sys.argv) != 2 and not (len(sys.argv) == 3 and sys.argv[2] == "--single-attempt"):
        raise SystemExit("Provide a new output filename and optionally --single-attempt")
    recover = len(sys.argv) == 2
    if not recover:
        LoopbackConnection.first_timeout = None
    dest = Path(sys.argv[1])
    check(not dest.exists() and dest.parent.is_dir(), "Need a fresh output path")
    check_idle()
    data = dict(cases=[], complete=False, recover=recover)
    with run.exclusive_server(), ram_guard.monitor(stats=data) as sample:
        sample()
        for args in plan():
            row = test(*args, sample)
            data["cases"].append(row)
            print(row, flush=True)
            save_report(dest, data, indent=1)
        data["summary"] = verify(data)
        data["complete"] = True
        save_report(dest, data, indent=1)
    print(data["summary"])


if __name__ == "__main__":
    main()
