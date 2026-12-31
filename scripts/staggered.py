"""Measure inter-chunk stalls when a new request arrives during generation."""
from bisect import bisect_left
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier, Event
from urllib.request import ProxyHandler, build_opener

from scripts.compare import check, clock, measure


def gap_stats(times, at):
    """Only measure intervals with visible text on both sides of the gap."""
    intervals = [round(1000*(b-a), 3) for a,b in zip(times,times[1:]) if b >= at]
    overlap = bool(times and times[0] <= at < times[-1])
    return dict(chunks=len(times), after=sum(t>=at for t in times), overlap=overlap,
                max_gap_ms=max(intervals,default=None))


def post_arrival(times, at):
    """Separate the wait for the next visible chunk from stalls after that chunk."""
    if not times or not times[0] <= at < times[-1]:
        return dict(resume_ms=None, tail_max_ms=None, tail_stalls=None)
    first = bisect_left(times, at)
    wait = round(1000 * (times[first] - at), 3)
    longest = None
    stalls = 0
    for i in range(first + 1, len(times)):
        gap = round(1000 * (times[i] - times[i-1]), 3)
        if longest is None or gap > longest:
            longest = gap
        if gap >= 250:
            stalls += 1
    return dict(resume_ms=wait, tail_max_ms=longest, tail_stalls=stalls)


def one(base, names, cases, repeat):
    n = len(names)
    ready = [Event() for _ in range(n-1)]
    barrier = Barrier(n, timeout=30)
    stamps = [[] for _ in range(n)]
    start = clock()

    def worker(slot):
        client = build_opener(ProxyHandler({}))
        ticks = stamps[slot]

        def on_chunk(at):
            ticks.append(at)
            if slot < n-1 and len(ticks) == 1:
                ready[slot].set()

        barrier.wait()
        if slot == n-1:
            for event in ready:
                check(event.wait(120), "Timed out waiting for the first visible chunk")
        begin = clock()
        try:
            result = measure(client, base, cases[names[slot]], pinned=slot, on_chunk=on_chunk, allow_empty=True)
        finally:
            # Do not strand a follower when a leader ends early.
            if slot < n-1:
                ready[slot].set()
        return begin, dict(result, offset_ms=round((begin-start)*1000,3), end_ms=round((clock()-start)*1000,3))

    with ThreadPoolExecutor(max_workers=n) as pool:
        jobs = list(pool.map(worker,range(n)))
    arrival = jobs[-1][0]
    rows = [row for _,row in jobs]
    for i,row in enumerate(rows[:-1]):
        row.update(gap_stats(stamps[i],arrival))
        row.update(post_arrival(stamps[i],arrival))
    check([r["slot"] for r in rows] == list(range(n)), "Wrong slot order")
    ok = all(r["ok"] is not False and r["first_ms"] is not None for r in rows)
    ok = ok and all(r["overlap"] for r in rows[:-1])
    return dict(repeat=repeat, follower=names[-1], rows=rows, ok=ok,
                wall_ms=max(r["end_ms"] for r in rows))


def probe(base, slots, cases, runs):
    check(slots in (2,4) and runs>0, "Use 2 or 4 slots and a positive repeat count")
    batches = []
    # Insert a ~3K prompt during short, open-ended streams. Also start an
    # exact editing task while other slots are generating code.
    groups = [(("daily","english","index"),"prefix0"),
              (("lock","invoice","new_python"),"audio_upload")]
    for repeat in range(runs):
        for leaders,arrival in groups:
            names = (*leaders[:slots-1],arrival)
            b = one(base,names,cases,repeat)
            batches.append(b)
            print("staggered", repeat, arrival, b["ok"], "gap ms",
                  [r["max_gap_ms"] for r in b["rows"][:-1]], "wall ms", b["wall_ms"],flush=True)
    return dict(batches=batches,ok=all(b["ok"] for b in batches))
