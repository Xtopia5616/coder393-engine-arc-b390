"""Verify archived build identities, memory guards and the local evidence index."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
from launcher import run
from scripts.compare import check


def version(tag):
    for prefix, v in (("rc6-daily-", "1.0.2"), ("rc6-base4-", "1.1.0-rc.4"), ("rc6-base5-", "1.1.0-rc.5"),
                      ("pb-", "1.1.0-rc.5-cache-b"), ("pbo-", "1.1.0-rc.5-cache-b"),
                      ("pba-", "1.1.0-rc.5-cache-b")):
        if tag.startswith(prefix):
            return v
    check(tag.startswith(("rc6-", "audit6-", "off6-")), "Unclassified sample")
    return "1.1.0-rc.6"


def verify(tag, d, ids):
    v = version(tag)
    check(d["runtime"] == v and d["complete"] is True, f"Incomplete or wrong version for {tag}")
    check(d["target"] == ("original" if tag == "rc6-original" else "spellbreak"), "Wrong main model")
    files = d["files"]
    check(set(files) == {"llama-server.exe", *run.RUNTIME_LIBS}, "Incomplete binary identity")
    check(all(re.fullmatch("[a-f0-9]{64}", value) for value in files.values()), "Invalid binary digest")
    check(files == ids.setdefault(v, files), f"Binary mismatch in {tag}")
    n = d["slots"]
    check(n in (1, 2, 4), "Wrong number of slots")
    processes = d.get("processes", [d])
    check(len(processes) > 0, "Empty process list")
    if "processes" in d:
        check("connect_retries" not in d and "connect_retry_ms" not in d, "Ambiguous retry total")
    for proc in processes:
        phased = "startup_connect_retries" in proc or "startup_connect_retry_ms" in proc
        if phased or "connect_retries" in proc or "connect_retry_ms" in proc:
            attempts = proc.get("connect_retries")
            ms = proc.get("connect_retry_ms")
            check(type(attempts) is int and attempts > 0 and type(ms) in (int, float)
                  and math.isfinite(ms) and ms >= 0, "Invalid connection retry stats")
            if phased:
                count = proc.get("startup_connect_retries")
                wait = proc.get("startup_connect_retry_ms")
                check(type(count) is int and 0 <= count <= attempts
                      and type(wait) in (float, int) and 0 <= wait <= ms
                      and (count or not wait) and (count < attempts or wait == ms),
                      "Invalid startup retry stats")
        check(proc["min_free_mib"] >= 256, "Unsafe free memory")
        check(proc["ctx"]*n == (8192 if "boundary" in tag else 131072), f"Wrong context in {tag}")
        check(proc["ready_s"] > 0, "Bad startup timing")
        if "gpu_process" in proc:
            g = proc["gpu_process"]
            check(g["samples"] > 0 and g["peak"]["shared_bytes"] > 0, "Missing GPU observations")
        t = proc.get("dispatch", {})
        if "deferred_tokens" in t:
            check(sum(t["deferred_by_slot"].values()) == t["deferred_tokens"], "Invalid prefill tally")
            check(all(0 <= int(k) < n for k in t["deferred_by_slot"]), "Invalid slot")
            check(t["deferred_tokens"] <= 512*t["deferred_batches"], "Invalid prefill width")
        if v == "1.1.0-rc.4":
            check(not t.get("compact_prefill") and not t.get("deferred_tokens"), "Unexpected rc.4 dispatch")
    return processes


def audit(check_links=True):
    ids, sets, processes, gpu = {}, Counter(), Counter(), Counter()
    lowest, largest = {}, {}
    retries, delays = Counter(), Counter()
    setup, after, unknown, work_ms = Counter(), Counter(), Counter(), Counter()
    files = set()
    for path in sorted(HERE.glob("*.json")):
        files.add(path.name)
        d = json.loads(path.read_bytes())
        p = verify(path.stem, d, ids)
        v = d["runtime"]
        sets[v] += 1
        processes[v] += len(p)
        for proc in p:
            retries[v] += proc.get("connect_retries", 0)
            delays[v] += proc.get("connect_retry_ms", 0)
            if "startup_connect_retries" in proc:
                setup[v] += proc["startup_connect_retries"]
                after[v] += proc["connect_retries"] - proc["startup_connect_retries"]
                work_ms[v] += proc["connect_retry_ms"] - proc["startup_connect_retry_ms"]
            else:
                unknown[v] += proc.get("connect_retries", 0)
            sample = (proc["min_free_mib"], path.name)
            lowest[v] = min(lowest.get(v, sample), sample)
            if "gpu_process" in proc:
                gpu[v] += 1
                peak = (proc["gpu_process"]["peak"]["shared_bytes"], path.name)
                largest[v] = max(largest.get(v, peak), peak)
    if check_links:
        links = set()
        for md in HERE.glob("*.md"):
            links.update(re.findall(r"\]\(([\w-]+\.json)\)", md.read_text(encoding="utf8")))
        check(files == links, "Evidence index mismatch " + str(sorted(files ^ links)))
    return {v: dict(records=sets[v], processes=processes[v], sampled=gpu[v],
                    retries=retries[v], retry_ms=round(delays[v], 3), startup=setup[v],
                    workload=after[v], workload_ms=round(work_ms[v], 3), unassigned=unknown[v],
                    min_free=lowest[v], peak=largest.get(v)) for v in sorted(sets)}


def _hash(file):
    h = hashlib.sha256()
    while block := file.read(1024*1024):
        h.update(block)
    return h.hexdigest()


def check_build(path, record):
    """Compare the nine recorded binaries in place, without executing them."""
    verify("rc6-health2", record, {})
    version = record["runtime"]
    expected = record["files"]
    if path.is_dir():
        # The portable ZIP keeps VERSION at the package root.
        version_file = path/"VERSION"
        if not version_file.is_file() and path.name == "runtime":
            version_file = path.parent/"VERSION"
        check(version_file.read_text(encoding="ascii").strip() == version, "Directory version mismatch")
        for name, value in expected.items():
            with (path/name).open("rb") as file:
                check(_hash(file) == value, f"Directory mismatch: {name}")
    else:
        prefix = "coder393-engine-arc-b390/"
        with ZipFile(path) as z:
            check(len(set(z.namelist())) == len(z.namelist()), "Repeated archive member")
            bins = {name[len(prefix+"runtime/"):] for name in z.namelist()
                    if name.startswith(prefix+"runtime/") and not name.endswith("/")}
            check(bins == expected.keys(), "Incorrect set of runtime files")
            check(z.getinfo(prefix+"VERSION").file_size < 100, "Invalid VERSION")
            check(z.read(prefix+"VERSION").decode("ascii").strip() == version, "Archive version mismatch")
            for name, value in expected.items():
                with z.open(prefix+"runtime/"+name) as file:
                    check(_hash(file) == value, f"Archive mismatch: {name}")
    return len(expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-build", type=Path, action="append", default=[],
                        help="also compare a runtime directory or the portable release ZIP to these results")
    args = parser.parse_args()
    print(json.dumps(audit(), indent=2))
    for path in args.check_build:
        n = check_build(path, json.loads((HERE/"rc6-health2.json").read_bytes()))
        print(f"{path.name} matches all {n} recorded binaries.")


if __name__ == "__main__":
    main()
