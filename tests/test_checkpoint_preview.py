"""Replay the checkpoint encoding ablation with a fixed rc.5 GPU library."""
import json
from pathlib import Path
from statistics import median
import unittest

from scripts import cache_rotation, report_parallel

ROOT = Path(__file__).resolve().parents[1] / "benchmarks" / "b390-parallel"
DATA = ROOT / "rc6"


def load(tag):
    return json.loads((DATA / (tag + ".json")).read_bytes())


class CheckpointPreview(unittest.TestCase):
    def test_server_only(self):
        base = json.loads((ROOT / "rc5" / "rc5-resident.json").read_bytes())["files"]
        files = load("pb-desk4-512")["files"]
        self.assertEqual(len(files), 9)
        self.assertEqual(set(files), set(base))
        self.assertEqual({f for f in base if files[f] != base[f]}, {"llama-server-impl.dll"})
        matches = list(DATA.glob("pb*.json"))
        self.assertEqual(len(matches), 18)
        for path in matches:
            d = load(path.stem)
            self.assertEqual(d["files"], files)
            self.assertTrue(d["complete"])
            self.assertEqual(d["runtime"], "1.1.0-rc.5-cache-b")
            self.assertGreaterEqual(d["min_free_mib"], 256)
            self.assertTrue(d["dispatch"]["compact_prefill"])

    def test_chat_results(self):
        for tag, grade, fresh, ms in (("pbo", 22, 32464, 42294), ("pb", 21, 309, 26247)):
            d = load(tag+"-desk4-512")
            stats = report_parallel.compare([d])["runs"][0]
            self.assertEqual((stats["passed"], stats["checked"]), (grade, 24))
            cases = [b for b in d["batches"] if b["repeat"] >= 0]
            self.assertEqual({failure for b in cases for failure in b["failed"]}, {"chat-work-invoice"})
            self.assertEqual(sum(r["prompt"] for b in cases for r in b["rows"]), fresh)
            times = [sum(b["wall_s"] for b in cases if b["repeat"] == i) for i in range(3)]
            self.assertEqual(round(1000 * median(times)), ms)

    def test_cache_rotation(self):
        # Initial ms, median revisit ms, hits, recomputed tokens, evictions,
        # compressed checkpoints, restored checkpoints, audited checkpoints.
        for tag, expected in (
            ("pb-j2x3-4096-512-0-2-p0", (35395, 1652, 12, 42, 0, 26, 24, 0)),
            ("pb-j2x3-4096-512-0-2-p1", (34800, 1596, 12, 42, 0, 26, 24, 0)),
            ("pb-j2x3-4096-512-0-2", (35269, 1672, 12, 42, 0, 26, 24, 0)),
            ("pb-j4x3-4096-1024-0-2-p0", (70788, 2202, 24, 78, 0, 52, 48, 0)),
            ("pb-j4x3-4096-1024-0-2-p3", (70583, 2190, 24, 78, 0, 52, 48, 0)),
            ("pb-j4x3-4096-1024-0-2", (70880, 2236, 24, 78, 0, 52, 48, 0)),
            ("pb-rotate2-normal", (58462, 2739, 30, 93, 0, 48, 48, 0)),
            ("pb-rotate2-small", (36023, 1855, 18, 54, 0, 38, 36, 0)),
            ("pb-rotate2-tail", (35581, 6573, 18, 9216, 0, 38, 36, 0)),
            ("pb-rotate4-change", (71931, 14607, 36, 18432, 0, 66, 62, 0)),
            ("pb-rotate4-normal", (71413, 2664, 36, 99, 0, 74, 70, 0)),
            ("pba-rotate2-tail", (35991, 6714, 18, 9216, 0, 38, 36, 38)),
            ("pbo-j2x3-4096-512-0-2", (35221, 34868, 0, 49218, 12, 0, 0, 0)),
            ("pbo-j4x3-4096-1024-0-2", (72171, 71037, 0, 98700, 24, 0, 0, 0)),
            ("pbo-rotate2-normal", (58823, 41463, 10, 82061, 20, 0, 0, 0)),
            ("pbo-rotate2-small", (35664, 29446, 3, 61529, 15, 0, 0, 0)),
        ):
            with self.subTest(tag=tag):
                d = load(tag)
                mode = "off" if tag.startswith("pbo-") else "audit" if tag.startswith("pba-") else "auto"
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
        ):
            before, after = [load(p + tag) for p in ("pbo-", "pb-")]
            self.assertEqual(before["files"], after["files"])
            scored = cache_rotation.compare([before, after])[1]["returns"]
            self.assertEqual((scored["rows"], scored["same_first"], scored["same_top6"]), expected)

    def test_other_histories(self):
        for tag, expected in (
            ("pb-j2x3-4096-512-0-2", ((0, 6, 6, 6), (1, 6, 6, 6))),
            ("pb-j4x3-4096-1024-0-2", ((0, 18, 18, 18), (3, 18, 18, 18))),
        ):
            ref = load(tag)
            edited = [load(f"{tag}-p{i}") for i in (0, ref["slots"]-1)]
            for d in edited:
                self.assertEqual(ref["files"], d["files"])
            reports = cache_rotation.compare_peers([ref, *edited])
            result = tuple((r["changed"], r["rows"], r["same_first"], r["same_top6"]) for r in reports)
            self.assertEqual(result, expected)
