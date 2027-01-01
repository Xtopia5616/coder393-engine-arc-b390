"""Check the pressure, audit and edit probes against the same release binaries."""
import json
from pathlib import Path
import runpy
import unittest

from scripts import cache_rotation

DATA = Path(__file__).resolve().parents[1] / "benchmarks/b390-parallel/rc6"
summary = runpy.run_path(str(DATA/"compare_cache.py"))


def load(tag):
    return json.loads((DATA/(tag+".json")).read_bytes())


class RotationTests(unittest.TestCase):
    def test_cache_rotation(self):
        # Initial ms, median revisit ms, hits, recomputed tokens, evictions,
        # compressed checkpoints, restored checkpoints, audited checkpoints.
        for tag, expected in (
            ("audit6-rotate2-tail", (35221, 6453, 18, 9216, 0, 38, 36, 38)),
            ("audit6-rotate4-change", (71310, 14294, 36, 18432, 0, 72, 68, 72)),
            ("off6-j2x3-4096-512-0-2", (34863, 34585, 0, 49218, 12, 0, 0, 0)),
            ("off6-j4x3-4096-1024-0-2", (71013, 70472, 0, 98700, 24, 0, 0, 0)),
            ("off6-rotate2-normal", (58062, 41236, 8, 90265, 22, 0, 0, 0)),
            ("off6-rotate2-small", (34963, 29052, 4, 57434, 14, 0, 0, 0)),
            ("off6-rotate2-tail", (35895, 25098, 6, 52301, 12, 0, 0, 0)),
            ("off6-rotate4-change", (73530, 61253, 6, 126403, 30, 0, 0, 0)),
            ("off6-rotate4-normal", (73476, 59171, 8, 115160, 28, 0, 0, 0)),
            ("rc6-j2x3-4096-512-0-2-p0", (35033, 1472, 12, 42, 0, 26, 24, 0)),
            ("rc6-j2x3-4096-512-0-2-p1", (35758, 1501, 12, 42, 0, 26, 24, 0)),
            ("rc6-j2x3-4096-512-0-2", (35317, 1495, 12, 42, 0, 26, 24, 0)),
            ("rc6-j2x3-4096-512-8-2-p0", (34990, 6231, 12, 6144, 0, 26, 24, 0)),
            ("rc6-j2x3-4096-512-8-2-p1", (34863, 6339, 12, 6144, 0, 26, 24, 0)),
            ("rc6-j2x3-4096-512-8-2", (35293, 6244, 12, 6144, 0, 26, 24, 0)),
            ("rc6-j4x3-4096-1024-0-2-p0", (71147, 1976, 24, 78, 0, 52, 48, 0)),
            ("rc6-j4x3-4096-1024-0-2-p3", (71490, 2085, 24, 78, 0, 52, 48, 0)),
            ("rc6-j4x3-4096-1024-0-2", (71404, 2083, 24, 78, 0, 52, 48, 0)),
            ("rc6-j4x3-4096-1024-64-2-p0", (71051, 14040, 24, 12288, 0, 52, 48, 0)),
            ("rc6-j4x3-4096-1024-64-2-p3", (70931, 13983, 24, 12288, 0, 52, 48, 0)),
            ("rc6-j4x3-4096-1024-64-2", (71486, 14155, 24, 12288, 0, 52, 48, 0)),
            ("rc6-rotate2-normal", (58620, 1931, 30, 72, 0, 42, 42, 0)),
            ("rc6-rotate2-small", (35030, 1565, 18, 60, 0, 38, 36, 0)),
            ("rc6-rotate2-tail", (35864, 6221, 18, 9216, 0, 38, 36, 0)),
            ("rc6-rotate4-change", (72137, 14188, 36, 18432, 0, 62, 58, 0)),
            ("rc6-rotate4-normal", (74244, 2269, 36, 105, 0, 70, 66, 0)),
        ):
            with self.subTest(tag=tag):
                d = load(tag)
                mode = "off" if tag.startswith("off6-") else "audit" if tag.startswith("audit6-") else "auto"
                self.assertEqual(d["cache_pack"], mode)
                sample = cache_rotation.compare([d])[0]
                pack = sample.get("pack", {})
                values = (round(sample["initial_ms"]), round(sample["return_ms"]), sum(sample["hits"]),
                          sum(sample["recomputed"]), sample["evicted"], pack.get("points", 0),
                          pack.get("restored", 0), pack.get("audited", 0))
                self.assertEqual(values, expected)
                self.assertEqual(sample["trimmed_points"], 0)
                if mode == "audit":
                    self.assertGreater(values[-1], 0)
                    self.assertEqual(values[-1], values[-3])
                if mode == "off":
                    self.assertEqual(values[-3:], (0, 0, 0))

    def test_matched_requests(self):
        for tag, expected in (
            ("j2x3-4096-512-0-2", (12, 12, 0)),
            ("j4x3-4096-1024-0-2", (24, 15, 0)),
            ("rotate2-normal", (30, 30, 0)),
            ("rotate2-small", (18, 18, 0)),
            ("rotate2-tail", (18, 18, 0)),
            ("rotate4-change", (36, 31, 0)),
            ("rotate4-normal", (36, 30, 0)),
        ):
            before, after = [load(p + tag) for p in ("off6-", "rc6-")]
            self.assertEqual(before["files"], after["files"])
            scored = cache_rotation.compare([before, after])[1]["returns"]
            self.assertEqual((scored["rows"], scored["same_first"], scored["same_top6"]), expected)

    def test_other_histories(self):
        for tag, expected in (
            ("rc6-j2x3-4096-512-0-2", ((0, 6, 6, 6), (1, 6, 6, 6))),
            ("rc6-j2x3-4096-512-8-2", ((0, 6, 6, 6), (1, 6, 6, 6))),
            ("rc6-j4x3-4096-1024-0-2", ((0, 18, 18, 18), (3, 18, 18, 18))),
            ("rc6-j4x3-4096-1024-64-2", ((0, 18, 18, 18), (3, 18, 18, 18))),
        ):
            ref = load(tag)
            edited = [load(f"{tag}-p{i}") for i in (0, ref["slots"]-1)]
            for d in edited:
                self.assertEqual(ref["files"], d["files"])
            reports = cache_rotation.compare_peers([ref, *edited])
            result = tuple((r["changed"], r["rows"], r["same_first"], r["same_top6"]) for r in reports)
            self.assertEqual(result, expected)

    def test_conversation_transitions(self):
        expected = {
            "off6-j2x3-4096-512-0-2": (6, 0, 512, 457.748, 12, 0, 49218, 12, 0),
            "rc6-j2x3-4096-512-0-2": (6, 0, 512, 457.748, 12, 12, 42, 0, 0),
            "rc6-j2x3-4096-512-8-2": (6, 8, 512, 457.748, 12, 12, 6144, 0, 0),
            "off6-j4x3-4096-1024-0-2": (12, 0, 1024, 915.78, 24, 0, 98700, 24, 0),
            "rc6-j4x3-4096-1024-0-2": (12, 0, 1024, 972.508, 24, 24, 78, 0, 0),
            "rc6-j4x3-4096-1024-64-2": (12, 64, 1024, 972.731, 24, 24, 12288, 0, 0),
            "off6-rotate2-small": (6, 0, 512, 457.765, 18, 4, 57434, 14, 0),
            "rc6-rotate2-small": (6, 0, 512, 457.748, 18, 18, 60, 0, 0),
            "off6-rotate2-normal": (10, 0, 1024, 915.529, 30, 8, 90265, 22, 0),
            "rc6-rotate2-normal": (10, 0, 1024, 972.589, 30, 30, 72, 0, 0),
            "off6-rotate2-tail": (6, 8, 512, 457.765, 18, 6, 52301, 12, 0),
            "rc6-rotate2-tail": (6, 8, 512, 457.748, 18, 18, 9216, 0, 0),
            "audit6-rotate2-tail": (6, 8, 512, 457.748, 18, 18, 9216, 0, 38),
            "off6-rotate4-normal": (12, 0, 1024, 915.797, 36, 8, 115160, 28, 0),
            "rc6-rotate4-normal": (12, 0, 1024, 972.739, 36, 36, 105, 0, 0),
            "off6-rotate4-change": (12, 64, 1024, 915.813, 36, 6, 126403, 30, 0),
            "rc6-rotate4-change": (12, 64, 1024, 972.411, 36, 36, 18432, 0, 0),
            "audit6-rotate4-change": (12, 64, 1024, 972.643, 36, 36, 18432, 0, 72),
        }
        results = summary["rotation"]()
        self.assertEqual(set(results), set(expected))
        for name, v in results.items():
            with self.subTest(name=name):
                actual = tuple(v[k] for k in ("conversations", "edit", "ram", "peak", "rows",
                                               "hits", "prompt", "evicted", "audited"))
                self.assertEqual(actual, expected[name])
                self.assertLessEqual(v["peak"], v["ram"])
                if v["edit"] and name.startswith(("rc6-", "audit6-")):
                    self.assertEqual(v["reused"], {512: v["rows"]})

    def test_graded_chats_revisited(self):
        expected = {
            "off6-desk4-512": (23, 24, 39.768, 32651, 3303, 24, {"chat-work-invoice":1}, {"chat-work-invoice":1}),
            "rc6-desk4-512": (23, 24, 26.649, 318, 3424, 22, {"chat-work-invoice":1}, {"chat-work-invoice":1}),
            "off6-desk4-1024": (22, 24, 27.438, 318, 3469, 24, {"chat-work-invoice":2}, {"chat-work-invoice":1}),
            "rc6-desk4-1024": (21, 24, 26.577, 309, 3471, 23, {"chat-work-invoice":3}, {"chat-work-invoice":1}),
            "off6-long4-1024": (32, 36, 65.81, 51783, 6146, 36, {"chat-cache-invoice":2,"chat-work-invoice":2}, {"chat-work-invoice":1}),
            "rc6-long4-1024": (33, 36, 57.913, 31839, 5998, 34, {"chat-work-invoice":2,"chat-cache-invoice":1}, {"chat-cache-invoice":1,"chat-work-invoice":1}),
        }
        results = summary["chats"]()
        self.assertEqual(set(results), set(expected))
        for name, v in results.items():
            with self.subTest(name=name):
                values = tuple(v[k] for k in ("passed", "checked", "seconds", "prompt", "tokens",
                                               "exact", "failed", "warmup"))
                self.assertEqual(values, expected[name])
                self.assertLessEqual(v["peak"], int(name.split("-")[-1]))

    def test_prompt_work_after_a_hit(self):
        chats = summary["chats"]()
        for key in ("rc6-desk4-512", "rc6-desk4-1024", "rc6-long4-1024"):
            counts = chats[key]["reused"]
            self.assertEqual(sum(counts.values()), chats[key]["checked"])
            self.assertEqual(sum(n * count for n, count in counts.items()), chats[key]["prompt"])
            if key.startswith("rc6-desk"):
                self.assertEqual((min(counts), max(counts)), (4, 31))
            else:
                self.assertEqual({n: count for n, count in counts.items() if n >= 512}, {512: 6, 4608: 3, 4864: 3})
        self.assertEqual(sum(chats["off6-desk4-512"]["reused"].values()), 17)
