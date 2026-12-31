"""Check every multi-turn timing against its inputs, slot identities and cache signals."""
import copy
import json
from pathlib import Path
import unittest

from scripts import batch_probe as probe

DATA = Path(__file__).resolve().parents[1] / "benchmarks" / "b390-parallel" / "turns"
# Wall median (ms), total seconds, same physical slot, same first ID, identical top 6,
# saves, retained prefixes, folded short turns.
EXPECTED = {
    "code2-off": (539.856, 15.436, 82, 82, 82, 40, 0, 0),
    "code2-on": (524.695, 15.162, 82, 82, 82, 40, 0, 0),
    "code2-live": (499.041, 14.554, 82, 82, 82, 0, 0, 0),
    "cq2-off": (539.72, 15.444, 82, 82, 82, 40, 0, 0),
    "cq2-on": (516.967, 14.822, 82, 82, 82, 0, 40, 0),
    "cqshort2-off": (372.93, 11.48, 82, 82, 2, 40, 0, 72),
    "cqshort2-on": (356.486, 10.759, 82, 82, 2, 0, 40, 72),
    "cq2-long-off": (602.909, 17.346, 82, 82, 82, 40, 0, 0),
    "cq2-long-on": (558.652, 16.37, 82, 82, 2, 0, 40, 0),
    "cq2-long-live": (566.467, 16.335, 82, 82, 2, 0, 0, 0),
    "code4-off": (617.924, 17.289, 164, 164, 164, 120, 0, 0),
    "code4-on": (610.157, 17.119, 164, 164, 164, 120, 0, 0),
    "code4-live": (580.098, 16.163, 164, 163, 44, 0, 0, 0),
    "cq4-off": (606.767, 17.22, 164, 164, 164, 120, 0, 0),
    "cq4-on": (580.157, 16.345, 164, 163, 44, 0, 120, 0),
    "cqshort4-off": (456.121, 13.652, 164, 162, 4, 120, 0, 100),
    "cqshort4-on": (414.33, 12.445, 164, 162, 4, 0, 120, 100),
    "cq4-long-off": (793.588, 22.04, 164, 164, 164, 120, 0, 0),
    "cq4-long-on": (696.45, 19.032, 164, 162, 4, 0, 120, 0),
    "cq4-long-live": (694.659, 19.161, 164, 162, 4, 0, 0, 0),
}


def load(name):
    return json.loads((DATA / (name+".json")).read_bytes())


class Turns(unittest.TestCase):
    def test_complete_code_schedules(self):
        checked = set()
        old = load("ref-bytes2")["files"]
        for n in (2, 4):
            groups = [[f"code{n}-{mode}" for mode in ("off", "on", "live")],
                      [f"cq{n}-off", f"cq{n}-on", f"cqshort{n}-off", f"cqshort{n}-on"],
                      [f"cq{n}-long-{mode}" for mode in ("off", "on", "live")]]
            for names in groups:
                trials = list(map(load, names))
                reports = probe.compare(trials)
                for name, d, r in zip(names, trials, reports, strict=True):
                    with self.subTest(name=name):
                        self.assertTrue(d["complete"])
                        self.assertGreaterEqual(d["min_free_mib"], 256)
                        self.assertEqual((d["slots"], d["rounds"], d["checkpoints"], d["pattern"]),
                                         (n, 3, 6, "code"))
                        self.assertEqual(d["length"], 4096 if "-long-" in name else 512)
                        changed = {k for k in old if old[k] != d["files"][k]}
                        self.assertEqual(changed, {"ggml-vulkan.dll"} if name.startswith("code")
                                         else {"llama-server-impl.dll"})
                        self.assertEqual(d["files"], trials[0]["files"])
                        self.assertEqual(d["keep_idle"], name.endswith("-live"))
                        self.assertEqual(bool(d.get("short_turns")), name.startswith("cqshort"))
                        trace = r["dispatch"]
                        self.assertEqual(trace["saves"], trace["restores"])
                        self.assertEqual(r["rows"], n * 41)
                        self.assertEqual(len([c for c in d["cases"] if c["turn"] >= 0]), 30)
                        total = round(sum(c["ms"] for c in d["cases"] if c["turn"] >= 0)/1000, 3)
                        measured = (r["all_ms"], total, r["same_slot"], r["same_first"], r["same_top6"],
                                    trace["saves"], trace["retained"], trace.get("merged", 0))
                        self.assertEqual(measured, EXPECTED[name])
                        checked.add(name)
        self.assertEqual(checked, EXPECTED.keys())

    def test_peer_histories(self):
        expected = {
            "cq2-off": [[41,41,41],[41,41,41]],
            "cq2-on": [[41,41,41],[41,41,41]],
            "cqshort2-on": [[41,41,41],[41,41,41]],
            "cq2-long-on": [[41,41,41],[41,41,41]],
            "cq4-off": [[123,123,123],[123,123,123]],
            "cq4-on": [[123,123,123],[123,123,123]],
            "cqshort4-on": [[123,123,123],[123,123,123]],
            "cq4-long-on": [[123,123,123],[123,123,123]],
        }
        for tag, counts in expected.items():
            base = load(tag)
            n = base["slots"]
            altered = [load(f"{tag}-p{i}") for i in (0, n-1)]
            with self.subTest(name=tag):
                # Both reruns must use the same short-turn policy. The
                # common probe separately checks changed inputs and slots.
                self.assertTrue(all(d.get("short_turns") == base.get("short_turns") for d in altered))
                reports = probe.compare_peers([base, *altered])
                self.assertEqual([r["changed"] for r in reports], [0, n-1])
                self.assertEqual([[r[k] for k in ("rows", "same_first", "same_top6")] for r in reports], counts)

    def test_resident_matches_long_continuations(self):
        for n in (2, 4):
            ds = [load(f"cq{n}-long-{label}") for label in ("live", "on")]
            rows = probe.compare(ds)[1]
            self.assertEqual(rows["same_top6"], 41 * n)

    def test_reject_undeclared_peer_change(self):
        d = load("cq4-long-on-p3")
        d["change_slot"] = 0
        with self.assertRaises(ValueError):
            probe.compare_peers([load("cq4-long-on"), d])

    def test_reject_lost_suffix(self):
        bad = copy.deepcopy(load("cq2-on"))
        item = bad["cases"][-1]["rows"][1]
        item["cached"] -= 1
        item["prompt"] += 1
        with self.assertRaises(ValueError):
            probe.compare([bad])
