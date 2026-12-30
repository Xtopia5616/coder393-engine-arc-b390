"""Offline regression checks for the published comparison and chat probes."""
import json
from pathlib import Path
import tempfile
import unittest

from scripts import report


DATA = Path(__file__).resolve().parents[1] / "benchmarks" / "b390-32k"
CHAT = DATA / "chat"
PROFILES = ("plain", "stock3", "stock15", "b390")


def read_run(directory, label):
    return json.loads((directory / (label + ".json")).read_text(encoding="utf8"))


class ReleaseDataTests(unittest.TestCase):
    def test_prefill_uses_new_input_and_server_prompt_time(self):
        data = report.inputs(DATA, DATA / "v1.0.1/b390.json")
        tables = report.analyze(data)["groups"]
        expected = {"plain": 342.51, "stock3": 345.58, "stock15": 340.74, "b390-v1.0.1": 741.81}
        for label, speed in expected.items():
            first = tables["prefill"][label]
            self.assertEqual((first["new_input"], first["cached"]), (9507, 0))
            self.assertEqual(round(first["input_tps"], 2), speed)
            follow = tables["follow"][label]
            self.assertGreater(follow["cached"], follow["new_input"])
            self.assertAlmostEqual(follow["input_tps"], 1000 * follow["new_input"] / follow["pp_ms"])

    def test_single_line_fix(self):
        current = DATA / "v1.0.1"
        data = report.inputs(DATA, current / "b390.json")
        patched = data["b390-v1.0.1"]["rows"]
        before = data["b390"]["rows"]
        self.assertEqual([r["name"] for old,r in zip(before,patched) if old["output"] != r["output"]],
                         ["audio_upload", "key0", "key1", "key2", "key3"])
        self.assertEqual(sum(r["ok"] is True for r in patched), 10)
        for stock, row in zip(data["plain"]["rows"][-4:], patched[-4:]):
            self.assertEqual((row["output"], row["stop"]), (stock["output"], "word"))
        self.assertEqual(report.chat_stats(current / "chat")["profiles"]["b390"]["passed"], 4)
        with self.assertRaises(ValueError):
            report.inputs(DATA, DATA / "b390.json")

    def test_published_comparison(self):
        runs = report.inputs(DATA)
        self.assertEqual(tuple(runs), PROFILES)
        self.assertEqual({run["version"] for run in runs.values()}, {"1.0.0"})
        self.assertEqual(runs["plain"]["files"], runs["stock3"]["files"])
        self.assertEqual(runs["plain"]["files"], runs["stock15"]["files"])
        self.assertNotEqual(runs["plain"]["files"], runs["b390"]["files"])
        result = report.analyze(runs)
        self.assertEqual((result["baseline"], result["context"]), ("plain", 32768))
        # Tokens, accepted, proposed, total wall seconds, changed outputs, fixed-length t/s.
        expected = {
            "plain": (1082, 0, 0, 189.36690, 0, 7.27),
            "stock3": (1082, 688, 1134, 135.49041, 5, 6.74),
            "stock15": (1082, 837, 3158, 156.74087, 4, 3.71),
            "b390": (1119, 813, 1630, 68.92025, 9, 10.92),
        }
        for label, (tokens, accepted, proposed, seconds, changed, speed) in expected.items():
            with self.subTest(profile=label):
                totals = result["groups"]["all"][label]
                self.assertEqual((totals["cases"], totals["scored"]), (15, 10))
                self.assertEqual((totals["tokens"], totals["accepted"], totals["proposed"]),
                                 (tokens, accepted, proposed))
                self.assertAlmostEqual(totals["wall_s"], seconds)
                self.assertEqual(len(totals["changed"]), changed)
                failures = ["audio_upload"]
                if label == "b390":
                    failures.extend(["key0", "key1", "key2", "key3"])
                self.assertEqual(totals["failed"], failures)
                self.assertEqual(totals["passed"], 10 - len(failures))
                fixed = result["groups"]["fixed"][label]
                self.assertEqual((fixed["cases"], fixed["tokens"], fixed["scored"]), (5, 320, 0))
                self.assertEqual(round(fixed["tps"], 2), speed)

    def test_chat_is_scored_separately(self):
        result = report.chat_stats(CHAT)
        self.assertEqual(result["context"], 32768)
        self.assertEqual(tuple(result["profiles"]), PROFILES)
        # First request, median of the next three, total seconds, generated tokens.
        expected = {
            "plain": (34.50594, 7.35858, 56.79046, 199),
            "stock3": (32.65024, 4.33693, 46.54514, 187),
            "stock15": (39.95146, 8.30426, 65.57161, 206),
            "b390": (15.93020, 2.47022, 24.85587, 233),
        }
        for label, (first, later, total, tokens) in expected.items():
            with self.subTest(profile=label):
                stats = result["profiles"][label]
                self.assertEqual((stats["passed"], stats["tokens"]), (4, tokens))
                self.assertAlmostEqual(stats["first_s"], first)
                self.assertAlmostEqual(stats["later_s"], later)
                self.assertAlmostEqual(stats["total_s"], total)


class AlteredDataTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)

    def write(self, label, data):
        (self.directory / (label + ".json")).write_text(json.dumps(data), encoding="utf8")

    def test_reject_altered_comparison(self):
        for label in PROFILES[:-1]:
            self.write(label, read_run(DATA, label))
        for changes in (dict(complete=1), dict(version="other"), dict(ctx=8192)):
            with self.subTest(changes=changes):
                self.write("b390", {**read_run(DATA, "b390"), **changes})
                with self.assertRaises(ValueError):
                    report.inputs(self.directory)
        for changes in (dict(ok=1), dict(output="z"*64), dict(request="0"*64),
                        dict(cached=0), dict(accepted=999999)):
            with self.subTest(changes=changes):
                run = read_run(DATA, "b390")
                run["rows"][-1].update(changes)
                self.write("b390", run)
                with self.assertRaises(ValueError):
                    report.inputs(self.directory)

    def test_reject_missing_or_mixed_chat_results(self):
        with self.assertRaises(ValueError):
            report.chat_stats(self.directory)
        self.write("plain", read_run(CHAT, "plain"))
        run = read_run(CHAT, "b390")
        for changes in (dict(profile="plain"), dict(ctx=65536), dict(rows=run["rows"][:-1]),
                        dict(rows=read_run(DATA, "b390")["rows"])):
            with self.subTest(fields=list(changes)):
                self.write("b390", {**run, **changes})
                with self.assertRaises(ValueError):
                    report.chat_stats(self.directory)

    def test_reject_inconsistent_chat_rows(self):
        for changes in (
            dict(method="completion"), dict(name="key3"), dict(request="0"*64),
            dict(output="0"*64), dict(stop="length"), dict(ok=False), dict(ok=1),
            dict(n=0), dict(n=385), dict(wall_ms=0), dict(wall_ms=float("inf")), dict(cached=-1),
        ):
            with self.subTest(changes=changes):
                run = read_run(CHAT, "b390")
                run["rows"][0].update(changes)
                self.write("b390", run)
                with self.assertRaises(ValueError):
                    report.chat_stats(self.directory)

    def test_count_wrong_and_truncated_chat_answers_as_failures(self):
        run = read_run(CHAT, "b390")
        run["rows"][0].update(ok=False, output=run["rows"][1]["output"])
        run["rows"][2].update(ok=False, stop="length")
        self.write("b390", run)
        stats = report.chat_stats(self.directory)["profiles"]["b390"]
        self.assertEqual(stats["passed"], 2)
        self.assertEqual(stats["tokens"], 233)
        self.assertAlmostEqual(stats["total_s"], 24.85587)


if __name__ == "__main__":
    unittest.main()
