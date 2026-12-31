"""Recheck the local B390 release measurements without running a model."""
import collections
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import unittest

from launcher import run
from scripts import disk_reuse, peer_isolation, report_parallel, resident, warm_peers
from scripts.concurrency import CASES, GROUPS, summarize_burst


DATA = Path(__file__).resolve().parents[1] / "benchmarks" / "b390-parallel" / "rc5"


def read(tag):
    return json.loads((DATA / (tag + ".json")).read_bytes())


def in_json(value):
    return json.loads(json.dumps(value))


def measured(data, group):
    return [b for b in data["cases"] if b["group"] == group and b["turn"] >= 0]


class ReleaseEvidence(unittest.TestCase):
    def test_provenance_and_observed_dispatch(self):
        identity = {}
        for path in DATA.glob("*.json"):
            name = path.stem
            with self.subTest(run=name):
                data = read(name)
                self.assertIs(data["complete"], True)
                self.assertEqual(data["target"], "original" if name == "rc5-original" else "spellbreak")
                version = ("1.0.2" if name.startswith("daily-") else
                           "1.1.0-rc.4" if name.startswith(("rc4-", "repeat4-")) else "1.1.0-rc.5")
                self.assertEqual(version, data["runtime"])
                files = data["files"]
                self.assertEqual(set(files), {"llama-server.exe", *run.RUNTIME_LIBS})
                for digest in files.values():
                    self.assertRegex(digest, "^[0-9a-f]{64}$")
                self.assertEqual(files, identity.setdefault(version, files))
                slots = data["slots"]
                for p in data.get("processes", [data]):
                    self.assertEqual(p["ctx"] * slots, 8192 if "boundary" in name else 131072)
                    self.assertGreaterEqual(p["min_free_mib"], 256)
                    if "gpu_process" in p:
                        self.assertGreater(p["gpu_process"]["samples"], 0)
                        self.assertGreater(p["gpu_process"]["peak"]["shared_bytes"], 0)
                    if slots == 1:
                        continue
                    d = p["dispatch"]
                    self.assertEqual(sum(d["deferred_by_slot"].values()), d["deferred_tokens"])
                    self.assertTrue(all(0 <= int(k) < slots for k in d["deferred_by_slot"]))
                    self.assertLessEqual(d["deferred_tokens"], 512 * d["deferred_batches"])
                    if version == "1.1.0-rc.4" or "dense" in name:
                        self.assertFalse(d["compact_prefill"])
                        self.assertEqual(d["deferred_batches"], 0)
                    if "active" in data and data["compact_prefill"]:
                        self.assertTrue(d["compact_prefill"])
                        self.assertEqual(d["deferred_tokens"] > 0, data["cold_tail"])
        self.assertEqual(len(identity), 3)
        for binary in ("llama.dll", "llama-server-impl.dll", "ggml-vulkan.dll"):
            self.assertNotEqual(identity["1.1.0-rc.4"][binary], identity["1.1.0-rc.5"][binary])

    def test_rebuild_each_burst_from_saved_requests(self):
        for path in DATA.glob("*.json"):
            data = read(path.stem)
            if "batches" not in data:
                continue
            with self.subTest(run=path.name):
                r = report_parallel.compare([data])["runs"][0]
                if path.stem == "rc5-history2-7":
                    self.assertEqual(r["checks"], {"peers": False})
                    self.assertEqual(data["peers"]["missing"], [["chat-cold-invoice", 1]])
                else:
                    self.assertTrue(all(r["checks"].values()), r["checks"])
                for b in data["batches"]:
                    self.assertEqual([row["name"] for row in b["rows"]], list(GROUPS[b["group"]]))
                    self.assertEqual(b, summarize_burst(b["group"], b["repeat"], b["rows"]))
                    for row in b["rows"]:
                        for key in ("request", "output"):
                            self.assertRegex(row[key], "^[0-9a-f]{64}$")

    def test_cancel_and_reuse(self):
        for slots in (2, 4):
            data = read(f"rc5-health{slots}")
            checks = report_parallel.compare([data])["runs"][0]["checks"]
            self.assertEqual(checks, dict(probe=True, prefix_probe=True, growth=True, fold_probe=True,
                                          cancellation=True, cold_cancellation=True))
            cancel = data["cold_cancellation"]
            self.assertGreater(cancel["stopped"], 0)
            self.assertLess(cancel["stopped"], cancel["input"] - 2048)
            self.assertEqual(cancel["reused"][0]["cached"], 0)
            self.assertEqual(cancel["reused"][0]["prompt"], 1536)
            for row in cancel["reused"] + cancel["follow"]:
                self.assertEqual(row["n"], 8)
            for a, b in zip(cancel["reused"], cancel["follow"], strict=True):
                self.assertEqual(a["slot"], b["slot"])
                self.assertEqual(a["cached"] + a["prompt"] + 1, b["cached"] + b["prompt"])
                self.assertLessEqual(b["prompt"], 4)
            self.assertTrue(data["cancellation"]["donor_ended_early"])
            self.assertTrue(data["cancellation"]["peer"]["ok"])
            self.assertFalse(data["cancellation"]["reused"]["failed"])
            self.assertEqual(report_parallel.summarize_fold(data["fold_probe"], slots, {})["restored"], slots)

    def test_restart_and_restored_histories(self):
        for n in (2, 4):
            cache = read(f"rc5-disk{n}")
            cold, warm = cache["processes"]
            self.assertGreater(cold["cache_bytes"], 0)
            self.assertEqual(cold["loads"], 0)
            self.assertGreater(warm["loads"], 0)
            disk_reuse.validate(cold["batch"], warm["batch"], warm["loads"])
            for mode, length in (("warm", 9216), ("together", 3072)):
                test = read(f"rc5-{mode}{n}")
                self.assertEqual(test["length"], length)
                count = 12 if mode == "together" else 9
                for p in test["processes"]:
                    self.assertTrue(p["reload"])
                    self.assertEqual(p["batch_widths"], mode == "together")
                    self.assertEqual(p["mixed_widths"], mode == "together")
                    if p["mixed_widths"]:
                        self.assertGreaterEqual(p["dispatch"]["mixed_graphs"], 2)
                    self.assertTrue(p["dispatch"]["compact_prefill"])
                    self.assertEqual(p["restored_slots"], list(range(n)))
                    self.assertEqual(len(p["samples"]), count * n)
                summary = warm_peers.compare(test["processes"], n)
                self.assertEqual(in_json(summary), test["comparison"])
                self.assertEqual(summary["scored"], count * (5 * n - 4))
                self.assertTrue(summary["ok"])
                self.assertTrue(all(g["spread"] == 0 and g["same_ranking"] for g in summary["groups"]))

    def test_peer_rankings_and_coverage(self):
        for n, size in ((2, 7), (4, 7), (2, 137), (4, 67), (2, 513), (4, 513)):
            info = read(f"rc5-peer{n}-{size}")
            self.assertEqual((info["slots"], info["checkpoints"]), (n, 0))
            peers = info["peers"]
            samples = peers["samples"]
            self.assertEqual(peers["steps"], 2)
            for row in samples:
                if size == 7 and row["case"] == "invoice":
                    # Check absolute answers as well as invariance under changing neighbours.
                    self.assertEqual(row["top"][0][0], (1251, 48964)[row["step"]])
                self.assertTrue(all(v == size + row["step"] for i, v in enumerate(row["lengths"])
                                    if i != row["slot"]))
            summary = peer_isolation.compare_peers(samples, ["audio_upload", "invoice"], n, steps=2)
            self.assertEqual(in_json(summary), {k: v for k, v in peers.items() if k != "samples"})
            self.assertTrue(summary["ok"])
            self.assertEqual(summary["missing"], [])
            self.assertTrue(all(g["spread"] == 0 and g["same_ranking"] for g in summary["groups"]))

    def test_fixed_suffixes_and_free_generation(self):
        data = [read(v + "-resident") for v in ("rc4", "rc5")]
        for trial in data:
            self.assertEqual((trial["slots"], trial["rounds"], trial["length"]), (4, 3, 8192))
            self.assertFalse(trial["batch_widths"])
        results = resident.compare(data)
        for trial in results:
            self.assertEqual((trial["initial"], trial["fixed"], trial["generated"]), (4, 60, 24))
        self.assertEqual((results[1]["same_token"], results[1]["same_output"]), (45, 3))
        for d, total in zip(data, (64474, 44710), strict=True):
            self.assertEqual(d["dispatch"]["deferred_batches"], 0)
            self.assertEqual(round(sum(b["ms"] for b in measured(d, "initial"))), total)
            self.assertEqual([r["top"][0][0] for b in measured(d, "initial") for r in b["rows"]],
                             [1251, 1619, 200007, 200007])

    def test_replays_identical_prompts_and_wall_rates(self):
        scenarios = (
            ("rc4-two8 rc5-two8 repeat4-two8 repeat5-two8 rc5-dense-2 rc5-full-2", 2, 8192),
            ("rc4-four4 rc5-four4 repeat4-four4 repeat5-four4 rc5-dense-4 rc5-full-4", 4, 4096),
            ("rc4-two16 rc5-two16 full-two16", 2, 16384),
            ("daily-one32 rc4-one32 rc5-one32 rc5-single32", 1, 32768),
            ("daily-single8 rc4-dual8 rc5-dual8 rc5-single8", 1, 8192),
        )
        for names, n, length in scenarios:
            data = [read(k) for k in names.split()]
            comparison = resident.compare_replays(data)
            self.assertEqual(len(comparison), len(data))
            for name, report, trial in zip(names.split(), comparison, data, strict=True):
                with self.subTest(run=name):
                    self.assertEqual((trial["active"], trial["length"], trial["rounds"]), ([n], length, 3))
                    self.assertEqual((report["cold"], report["generated"]), (3*n, 3*n))
                    cold, hot = (measured(trial, k) for k in ("cold", "resume"))
                    self.assertEqual(len(cold), 3)
                    self.assertEqual(len(hot), 3)
                    for group, rows, field, metric in (("cold", cold, "prompt", "cold_input"),
                                                        ("resume", hot, "n", "resume_output")):
                        wall = median(b["ms"] for b in rows)
                        tokens = {sum(r[field] for r in b["rows"]) for b in rows}
                        self.assertEqual(len(tokens), 1)
                        self.assertEqual(report["median_ms"][group], round(wall, 3))
                        self.assertEqual(report["wall_tps"][metric], round(1000 * tokens.pop() / wall, 2))
                    self.assertEqual(report["median_ms"]["total"],
                                     round(median(a["ms"] + b["ms"] for a, b in zip(cold, hot, strict=True)), 3))
                    self.assertTrue(all(not r["cached"] for b in cold for r in b["rows"]))
                    self.assertTrue(all(r["n"] == 64 and r["cached"] > 0 for b in hot for r in b["rows"]))

    def test_cold_invoice_variant_is_still_graded_as_a_miss(self):
        reference = CASES["invoice"][3]
        variant = reference.replace("quantity <= 0 or unit_price <= 0", "not (quantity > 0 and unit_price > 0)")
        self.assertNotEqual(reference, variant)
        fingerprint = sha256(variant.encode()).hexdigest()
        for name in ("rc4-chat2", "rc5-chat2", "rc4-chat4", "rc5-chat4"):
            runs = read(name)["batches"]
            self.assertEqual([b["repeat"] for b in runs], [-1, 0, 1, 2])
            for b in runs:
                self.assertTrue(all(r["cached"] == 0 for r in b["rows"]))
                self.assertEqual([(r["name"], r["output"]) for r in b["rows"] if not r["ok"]],
                                 [("chat-cold-invoice", fingerprint)])

    def test_cache_budget_only_changes_retained_idle_prompts(self):
        for n, length in ((2, 8192), (4, 4096)):
            trials = [read(f"rc5-ram{mib}-{n}") for mib in (1024, 512)]
            reference, smaller = resident.compare_replays(trials)
            self.assertEqual([q["cache_ram_mib"] for q in (reference, smaller)], [1024, 512])
            self.assertEqual(trials[0]["files"], trials[1]["files"])
            self.assertEqual((reference["max_recomputed"], smaller["max_recomputed"]), (4, 4))
            self.assertEqual((smaller["same_top6"], smaller["same_generation"]), (3*n, 6 if n == 2 else 10))
            self.assertLess(abs(smaller["median_ms"]["total"] / reference["median_ms"]["total"] - 1), 0.003)
            for data in trials:
                self.assertEqual((data["slots"], data["active"], data["length"]), (n, [n], length))
                recorded = data["dispatch"]["prompt_cache"]
                self.assertEqual(recorded["limit_mib"], data["cache_ram_mib"])
                self.assertLessEqual(recorded["peak_mib"], recorded["limit_mib"])
                self.assertGreater(recorded["prompts_at_peak"], 0)
                self.assertTrue(data["compact_prefill"] and data["cold_tail"])
            self.assertGreater(trials[0]["dispatch"]["prompt_cache"]["peak_mib"], 512)
            self.assertGreater(trials[1]["dispatch"]["prompt_cache"]["peak_mib"], 256)

    def test_restart_then_repeat_the_same_chat_edits(self):
        for n in (2, 4):
            trials = [read(f"rc{v}-cache{n}-{i}") for v in (4, 5) for i in (1, 2, 3)]
            report_parallel.compare(trials)
            first = trials[0]["batches"][0]
            requests = [r["request"] for r in first["rows"]]
            for data in trials:
                self.assertEqual(data["slots"], n)
                self.assertEqual(data["dispatch"]["deferred_tokens"], 0)
                self.assertEqual([(b["repeat"], b["group"]) for b in data["batches"]],
                                 [(0, f"chat-cache{n}"), (1, f"chat-cache{n}")])
                start, again = data["batches"]
                for b in start, again:
                    self.assertEqual([r["request"] for r in b["rows"]], requests)
                for a, b in zip(start["rows"], again["rows"], strict=True):
                    self.assertEqual(a["prompt"] + a["cached"], b["prompt"] + b["cached"])
                    self.assertGreater(a["prompt"], 8192)
                    self.assertGreater(b["cached"], 8192)
                    self.assertLessEqual(b["prompt"], 516)

    def test_measured_cache_enabled_wall_times(self):
        for slots, version, cold_ms, warm_ms, fresh_ok, repeat_ok in (
            (2, 4, 40808, 13420, 3, 4), (2, 5, 37716, 13989, 4, 4),
            (4, 4, 84973, 18604, 9, 9), (4, 5, 65639, 18907, 9, 10),
        ):
            series = [read(f"rc{version}-cache{slots}-{i}") for i in (1, 2, 3)]
            for index, ms, passed in ((0, cold_ms, fresh_ok), (1, warm_ms, repeat_ok)):
                bursts = [d["batches"][index] for d in series]
                self.assertEqual(round(median(b["wall_s"] for b in bursts)*1000), ms)
                self.assertEqual(sum(row["ok"] for b in bursts for row in b["rows"]), passed)
                self.assertTrue(all(b["cache_hit_pct"] >= 99 if index else b["cache_hit_pct"] == 0 for b in bursts))
        rows = read("rc5-cache4-3")["batches"][0]["rows"]
        self.assertEqual([r["name"] for r in rows if not r["ok"]], ["chat-cache-invoice", "chat-cache-lock"])
        ref = CASES["lock"][3].replace("std::string content)", "std::string& content)", 1)
        self.assertEqual(rows[1]["output"], sha256(ref.encode()).hexdigest())

    def test_pooled_wall_times(self):
        # One warm-up and three timed pairs per process, two independent launches per build.
        for suffix, old_ms, new_ms, matches in (
            ("two8", (26857, 3674, 30530), (22804, 3520, 26418), (12, 12)),
            ("four4", (29013, 5489, 34531), (26481, 5981, 32399), (22, 17)),
        ):
            pairs = [[read(f"{prefix}{v}-{suffix}") for v in (4, 5)] for prefix in ("rc", "repeat")]
            reports = [resident.compare_replays(pair)[1] for pair in pairs]
            self.assertEqual(tuple(sum(r[k] for r in reports) for k in ("same_first", "same_generation")), matches)
            for series, expected in zip(zip(*pairs, strict=True), (old_ms, new_ms), strict=True):
                resident.compare_replays(series)
                cold, resume = [[b["ms"] for d in series for b in measured(d, phase)]
                                for phase in ("cold", "resume")]
                self.assertEqual(len(cold), 6)
                totals = [a+b for a, b in zip(cold, resume, strict=True)]
                self.assertEqual(tuple(round(median(t)) for t in (cold, resume, totals)), expected)

    def test_first_visible_text_and_grades_for_chat_edits(self):
        for n, scores, elapsed, last in (
            (2, (3, 6), (56534, 44405), (48046, 36090)),
            (4, (9, 12), (86463, 65038), (83261, 60946)),
        ):
            trials = [read(f"rc{v}-chat{n}") for v in (4, 5)]
            reports = report_parallel.compare(trials)["runs"]
            for r, wall_ms, last_ms in zip(reports, elapsed, last, strict=True):
                m = r["groups"][f"chat-cold{n}"]
                self.assertEqual((m["passed"], m["checked"]), scores)
                self.assertFalse(m["complete_outputs"])
                self.assertEqual((round(1000 * m["wall_s"]), round(m["last_first_ms"])), (wall_ms, last_ms))

    def test_idle_slot_runs_keep_the_same_requests_and_report_each_miss(self):
        trials = [read(k) for k in ("daily-solo", "rc5-solo1", "rc4-solo", "rc5-solo")]
        rows = report_parallel.compare(trials)["runs"]
        self.assertEqual([(v["passed"], v["checked"]) for v in rows], [(15, 18)] * 3 + [(18, 18)])
        for i, data in enumerate(trials):
            self.assertEqual(data["slots"], 1 if i < 2 else 2)
            self.assertEqual(len(data["batches"]), 24)
            for b in data["batches"]:
                self.assertEqual(len(b["rows"]), 1)
                self.assertEqual(b["failed"], ["chat-cold-invoice"] if i < 3 and b["group"] == "solo-chat-cold" else [])
        for tags, totals in (
            ("daily-single8 rc5-single8 rc4-dual8 rc5-dual8", (12726, 12963, 15451, 13328)),
            ("daily-one32 rc5-single32 rc4-one32 rc5-one32", (48657, 66255, 65532, 50317)),
        ):
            reports = resident.compare_replays([read(k) for k in tags.split()])
            self.assertEqual(tuple(round(r["median_ms"]["total"]) for r in reports), totals)
            self.assertTrue(all(r["same_first"] == r["same_generation"] == 3 for r in reports))

    def test_short_burst_punctuation_and_fallbacks(self):
        # The standalone short burst precedes the peer probe and is scored separately.
        data = read("rc5-peer4-513")
        self.assertEqual(data["batches"][0]["failed"], ["ids"])
        row = data["batches"][0]["rows"][1]
        self.assertEqual((row["name"], row["ok"]), ("ids", False))
        self.assertEqual(row["output"], sha256((CASES["ids"][3]+"。").encode()).hexdigest())
        self.assertTrue(data["peers"]["ok"])
        for key, count in (("rc5-original", 8), ("rc5-dense", 6)):
            data = read(key)
            self.assertEqual(data["dispatch"]["compact_prefill"], key == "rc5-original")
            result = report_parallel.compare([data])["runs"][0]
            self.assertEqual((result["passed"], result["checked"]), (count, count))

    def test_slot_limit_and_neighbour_coverage(self):
        groups = samples = 0
        for n in (2, 4):
            test = read(f"rc5-boundary{n}")["probe"]
            self.assertTrue(test["ok"])
            self.assertTrue(all(r["ok"] and not r["other_code"] for r in test["codes"]))
            self.assertEqual({r["slot"] for r in test["boundary"]}, set(range(n)))
            self.assertTrue(all(r["n"] == r["limit"] for r in test["boundary"]))
            for size in (7, 137 if n == 2 else 67, 513):
                data = read(f"rc5-peer{n}-{size}")["peers"]
                samples += len(data["samples"])
                groups += len(data["groups"])
                self.assertTrue(all(g["variants"] == 4 for g in data["groups"]))
        self.assertEqual((groups, samples), (72, 456))

    def test_rotating_cases(self):
        for slots, scores, times, warmups in ((2, (59, 60), (45205, 45290), (2, 0)),
                                               (4, (60, 59), (46341, 47119), (2, 2))):
            runs = [read(f"rc{v}-suite{slots}") for v in (4, 5)]
            results = report_parallel.compare(runs)["runs"]
            for data, r, correct, elapsed, warm in zip(runs, results, scores, times, warmups, strict=True):
                self.assertEqual((r["passed"], r["checked"]), (correct, 54+3*slots))
                self.assertEqual(len(r["warmup_failed"]), warm)
                self.assertEqual(len(data["batches"]), 36)
                times_s = [sum(b["wall_s"] for b in data["batches"] if b["repeat"] == i) for i in (0, 1, 2)]
                self.assertEqual(round(1000*median(times_s)), elapsed)
        errors = collections.Counter(row["name"] for b in read("rc5-suite4")["batches"] if b["repeat"] >= 0
                         for row in b["rows"] if not row["ok"])
        self.assertEqual(errors, {"key2": 3, "work-audio_upload": 3, "work-invoice": 1})

    def test_stream_overlap_and_pauses(self):
        tests = passed = open_ended = 0
        for n in (2, 4):
            for v in (4, 5):
                data = read(f"rc{v}-stagger{n}")
                self.assertEqual(data["batch_size"], 512)
                self.assertEqual(data["dispatch"]["deferred_tokens"], 0)
                results = report_parallel.compare([data])["runs"][0]["staggered"]
                self.assertEqual(set(results), {"prefix0", "audio_upload"})
                for r in results.values():
                    self.assertEqual((r["runs"], r["overlapping"], r["passed"]), (3, 3, 3))
                    self.assertEqual(r["checked"], r["correct"])
                    self.assertEqual(r["leaders"], r["tails_with_gaps"])
                    tests += r["runs"]
                    passed += r["correct"]
                    open_ended += r["ungraded"]
        self.assertEqual((tests, passed, open_ended), (24, 42, 30))

    def test_repeat_four_slot_misses_without_reclassifying_blank_answers(self):
        names = ("rc4-review4-ref", "rc5-review4-rows", "rc5-review4-dense", "rc5-review4-rows2")
        trials = [read(k) for k in names]
        reports = report_parallel.compare(trials)["runs"]
        blank = sha256(b"").hexdigest()
        for d, r, passed in zip(trials, reports, (17, 18, 14, 15), strict=True):
            self.assertEqual((r["passed"], r["checked"]), (passed, 24))
            self.assertEqual(r["groups"]["long"]["passed"], 6)
            for b in d["batches"]:
                if b["repeat"] < 0:
                    continue
                for row in b["rows"]:
                    if row["name"] == "work-audio_upload":
                        self.assertEqual((row["ok"], row["output"]), (False, blank))
                    if row["name"] == "key2":
                        self.assertIs(row["ok"], False)
                        self.assertEqual(row["output"] == blank, not d["compact_prefill"])

    def test_rotating_long_followups(self):
        names = ("rc4-follow-base", "rc5-follow-rows", "rc5-follow-sibling", "rc5-follow-checkpoint")
        trials = [read(name) for name in names]
        reports = report_parallel.compare(trials)["runs"]
        for d, r, passed, recomputed in zip(trials, reports, (43, 40, 40, 40), (14, 13, 515, 13), strict=True):
            self.assertEqual((r["passed"], r["checked"]), (passed, 48))
            self.assertEqual({name for b in d["batches"] for name in b["failed"]}, {"key2"})
            prompts = [row["prompt"] for b in d["batches"] if b["repeat"] >= 0 and b["group"] == "follow"
                       for row in b["rows"]]
            self.assertEqual((len(prompts), max(prompts)), (16, recomputed))

    def test_long_cold_read_keeps_first_and_free_generation(self):
        data = [read(k) for k in ("rc4-two16", "rc5-two16", "full-two16")]
        reports = resident.compare_replays(data)
        self.assertEqual([d["dispatch"]["deferred_tokens"] for d in data], [0, 106496, 0])
        for r, cold, total in zip(reports, (57638, 43639, 44898), (61560, 47474, 48499), strict=True):
            self.assertEqual((r["prompt_tokens"], r["same_first"], r["same_generation"]), (32779, 6, 6))
            self.assertEqual((round(r["median_ms"]["cold"]), round(r["median_ms"]["total"])), (cold, total))

    def test_full_draft_and_dense_controls(self):
        for n, suffix, same in ((2, "two8", 6), (4, "four4", 9)):
            old, dense, full, new = [read(k) for k in
                                     (f"rc4-{suffix}", f"rc5-dense-{n}", f"rc5-full-{n}", f"rc5-{suffix}")]
            self.assertEqual([v["compact_prefill"] for v in (old, dense, full, new)], [False, False, True, True])
            self.assertEqual([v["cold_tail"] for v in (old, dense, full, new)], [False, False, False, True])
            result = resident.compare_replays([old, dense])[1]
            self.assertEqual((result["same_top6"], result["same_generation"]), (3*n, same))
            result = resident.compare_replays([full, new])[1]
            self.assertEqual((result["same_top6"], result["same_generation"]), (3*n, 6 if n == 2 else 11))
        self.assertEqual(resident.compare_replays([read("full-two16"), read("rc5-two16")])[1]["same_top6"], 6)

    def test_counterbalanced_four_slot_pass_and_all_twelve_rounds(self):
        runs = [[read(f"{p}{v}-four4") for v in (4, 5)] for p in ("rc", "repeat")]
        runs += [[read(f"rc{v}-swap4-{i}") for v in (4, 5)] for i in (1, 2)]
        results = [resident.compare_replays(pair)[1] for pair in runs]
        self.assertEqual(tuple(sum(r[k] for r in results) for k in ("cold", "same_first", "same_generation")),
                         (48, 44, 32))
        for subset, expected in ((runs[2:], ((28719, 5565, 34232), (22961, 5470, 28417))),
                                 (runs, ((28719, 5533, 34232), (23552, 5626, 29281)))):
            for trials, ms in zip(zip(*subset, strict=True), expected, strict=True):
                resident.compare_replays(trials)
                cold, hot = [[b["ms"] for d in trials for b in measured(d, phase)] for phase in ("cold", "resume")]
                self.assertEqual(len(cold), 3*len(subset))
                total = [x+y for x, y in zip(cold, hot, strict=True)]
                self.assertEqual(tuple(round(median(x)) for x in (cold, hot, total)), ms)

    def test_reversed_launch_order(self):
        tags = ("daily-one32", "rc5-single32", "rc4-one32", "rc5-one32")
        first = [read(k) for k in tags]
        second = [read(k.replace("-", "-rerun-", 1)) for k in tags]
        results = resident.compare_replays(first + second)
        self.assertTrue(all(r["same_generation"] == r["same_first"] == 3 for r in results))
        self.assertEqual([round(r["median_ms"]["total"]) for r in results[4:]], [45753, 45761, 59250, 46817])
        for old, new, ms in zip(first, second, (47173, 55626, 60776, 48626), strict=True):
            values = [x["ms"] + y["ms"] for d in (old, new)
                      for x, y in zip(measured(d, "cold"), measured(d, "resume"), strict=True)]
            self.assertEqual((len(values), round(median(values))), (6, ms))

    def test_chat_format_and_followups(self):
        variant = CASES["invoice"][3].replace("quantity <= 0 or unit_price <= 0",
                                              "not (quantity > 0 and unit_price > 0)")
        miss = ("chat-work-invoice", sha256(variant.encode()).hexdigest())
        for slots, totals, scores in ((2, (22257, 22829), (15, 15)), (4, (27935, 29911), (22, 21))):
            trials = [read(f"rc{v}-dialogs{slots}") for v in (4, 5)]
            summaries = report_parallel.compare(trials)["runs"]
            for trial, summary, ms, score in zip(trials, summaries, totals, scores, strict=True):
                self.assertEqual((summary["passed"], summary["checked"]), (score, 3*(slots+4)))
                self.assertEqual(summary["cache_ram_mib"], 1024)
                self.assertEqual(summary["groups"]["chat-long"]["passed"], 6)
                self.assertEqual(summary["groups"]["chat-follow"]["passed"], 6)
                batches = trial["batches"]
                self.assertEqual(len(batches), 12)
                timed = [sum(b["wall_s"] for b in batches if b["repeat"] == i) for i in (0, 1, 2)]
                self.assertEqual(round(1000*median(timed)), ms)
                self.assertEqual({(row["name"], row["output"]) for b in batches
                                  for row in b["rows"] if not row["ok"]}, {miss})

    def test_first_token_diagnostics_are_separate_from_strict_grades(self):
        for mode, slots, unified, share, compact, newlines, cached, passed in (
            ("one", 1, False, False, False, 0, (9500, 9500), 12),
            ("normal", 2, True, True, True, 0, (8995, 9500), 9),
            ("dense", 2, True, True, False, 6, (8995, 9500), 9),
            ("private", 2, True, False, True, 0, (8994, 9500), 9),
            ("split", 2, False, False, False, 0, (9500, 9506), 12),
        ):
            d = read("rc5-first-" + mode)
            self.assertEqual((d["slots"], d["unified"], d["share"], d["compact_prefill"]),
                             (slots, unified, share, compact))
            diag = d["first_scores"]
            self.assertEqual((diag["group"], diag["exclude_eom"]), ("long", 200007))
            self.assertEqual(len(diag["batches"]), 6*slots*slots)
            target = []
            for b in diag["batches"]:
                self.assertEqual(len(b["rows"]), 2)
                for r in b["rows"]:
                    eligible = [(i, score) for i, score in r["top"] if i != diag["exclude_eom"]]
                    self.assertEqual(r["prompt"], sha256(CASES[r["name"]][2].encode()).hexdigest())
                    self.assertEqual(r["newline"], r["chosen"] == 368)
                    self.assertEqual(len(r["top"]), 6)
                    self.assertEqual(r["chosen"], eligible[0][0])
                    self.assertEqual(r["gap"], eligible[0][1] - eligible[1][1])
                    if r["name"] == "key2":
                        target.append(r)
            self.assertEqual(len(target), 3*slots*slots)
            self.assertEqual({r["slot"] for r in target}, set(range(slots)))
            self.assertEqual(sum(r["newline"] for r in target), newlines)
            self.assertEqual((min(r["cached"] for r in target), max(r["cached"] for r in target)), cached)
            report = report_parallel.compare([d])["runs"][0]
            self.assertEqual((report["passed"], report["checked"]), (passed, 12))
            self.assertTrue(all(set(b["failed"]) <= {"key2"} for b in d["batches"]))
            failed = [r["output"] for b in d["batches"] if b["repeat"] >= 0
                      for r in b["rows"] if r["ok"] is False]
            codes = [CASES[f"key{i}"][3] for i in (0, 1, 2)]
            unexpected = {"normal": ["".join(codes)] * 3, "dense": [""] * 3,
                          "private": [" ".join(codes)] * 2 + ["".join(codes)]}
            self.assertEqual(failed, [sha256(s.encode()).hexdigest() for s in unexpected.get(mode, [])])

    def test_matching_neighbours_after_long_chat_history(self):
        for size in (7, 513):
            # Preserve both discovery runs, even when placement left one slot uncovered.
            for n, primed in ((2, False), (2, True), (4, True)):
                name = f"rc5-history{n}-{size}" + ("-primed" if primed and n == 2 else "")
                with self.subTest(run=name):
                    data = read(name)
                    self.assertIs(data.get("peer_primed", False), primed)
                    self.assertEqual((data["slots"], data["checkpoints"]), (n, 6))
                    self.assertTrue(data["dispatch"]["compact_prefill"])
                    p = data["peers"]
                    rows = p["samples"]
                    for row in rows:
                        lengths = [size + row["step"]] * n
                        lengths[row["slot"]] = 8648 + row["step"]
                        self.assertEqual(row["lengths"], lengths)
                    case = "chat-cold-invoice"
                    checked = peer_isolation.compare_peers(rows, [case], n, steps=2)
                    self.assertEqual(in_json(checked), {k: v for k, v in p.items() if k != "samples"})
                    missed = name == "rc5-history2-7"
                    self.assertIs(checked["ok"], not missed)
                    self.assertEqual(checked["missing"], [[case, 1]] if missed else [])
                    self.assertEqual(len(rows), 52 if missed else 10*n)
                    self.assertEqual(len(checked["groups"]), 2 if missed else 2*n)
                    for g in checked["groups"]:
                        self.assertEqual((g["variants"], g["same_ranking"], g["spread"]), (4, True, 0))
                        if primed:
                            self.assertEqual(g["samples"], 5)

    def test_one_active_chat_switches_back_to_cached_work(self):
        trials = []
        for profile, elapsed, passed in (
            ("daily-singlectx", (36238, 13296), (6, 12)),
            ("rc5-singlectx", (37500, 13526), (6, 12)),
            ("rc5-idlectx", (40658, 13014), (6, 12)),
        ):
            series = [read(f"{profile}-{i}") for i in (1, 2, 3)]
            trials.extend(series)
            for d in series:
                self.assertEqual(d["slots"], 2 if profile == "rc5-idlectx" else 1)
                self.assertEqual(len(d["batches"]), 9)
                dual = d["slots"] == 2
                alternative = ("not (quantity > 0 and unit_price > 0)" if dual else
                               "not quantity > 0 or not unit_price > 0")
                variant = CASES["invoice"][3].replace("quantity <= 0 or unit_price <= 0", alternative)
                failures = [(r["name"], r["output"]) for b in d["batches"] for r in b["rows"] if not r["ok"]]
                self.assertEqual(failures, [("chat-cache-invoice", sha256(variant.encode()).hexdigest())]*3)
                first = sum(b["rows"][0]["n"] for b in d["batches"] if b["repeat"] == 0)
                self.assertEqual(first, 403 if dual else 354)
                for b in d["batches"]:
                    self.assertEqual(len(b["rows"]), 1)
                    row, = b["rows"]
                    self.assertIn(b["group"], ("solo-chat-cache", "solo-chat-long", "solo-chat-follow"))
                    self.assertGreater(row["cached"] + row["prompt"], 8192)
                    if b["repeat"] == 0 and b["group"] == "solo-chat-cache":
                        self.assertEqual(row["cached"], 0)
            for index, turns in enumerate(((0,), (1, 2))):
                rounds = [[b for b in d["batches"] if b["repeat"] == i] for d in series for i in turns]
                wall = median(sum(b["wall_s"] for b in sample) for sample in rounds)
                self.assertEqual(round(1000*wall), elapsed[index])
                self.assertEqual(sum(not b["failed"] for sample in rounds for b in sample), passed[index])
        rows = report_parallel.compare(trials)["runs"]
        self.assertEqual(len(rows), 9)
        self.assertEqual({r["checked"] for r in rows}, {9})

    def test_prompt_cache_turnover(self):
        for n, configs in [
            (2, [(1024, 458.092, [75, 75, 84], 22829, 15), (512, 458.252, [84]*3, 23342, 16)]),
            (4, [(1024, 700.171, [109, 100, 109], 29911, 21),
                 (768, 697.659, [109, 109, 100], 27490, 21),
                 (512, 496.853, [9417, 9169, 9169], 39968, 22)]),
        ]:
            trials = []
            for limit, peak, prompt, ms, passed in configs:
                tag = f"rc5-dialogs{n}" + (f"-ram{limit}" if limit != 1024 else "")
                with self.subTest(tag=tag):
                    data = read(tag)
                    trials.append(data)
                    run = report_parallel.compare(trials)["runs"][-1]
                    self.assertEqual((run["cache_ram_mib"], run["passed"], run["checked"]),
                                     (limit, passed, 3*(n+4)))
                    stats = data["dispatch"]["prompt_cache"]
                    self.assertEqual((stats["limit_mib"], stats["peak_mib"]), (limit, peak))
                    self.assertLessEqual(stats["peak_mib"], limit)
                    rounds = [[b for b in data["batches"] if b["repeat"] == i] for i in range(3)]
                    self.assertEqual([sum(r["prompt"] for b in turn for r in b["rows"]) for turn in rounds], prompt)
                    self.assertEqual(round(1000*median(sum(b["wall_s"] for b in t) for t in rounds)), ms)
                    for work, lookup, follow in rounds:
                        self.assertFalse(lookup["failed"] or follow["failed"])
                        for r in work["rows"]:
                            if not r["ok"]:
                                self.assertEqual(r["name"], "chat-work-invoice")
                                ref = CASES["invoice"][3]
                                options = ["not (quantity > 0 and unit_price > 0)"]
                                if limit == 768:
                                    options.append("not quantity > 0 or not unit_price > 0")
                                variants = [ref.replace("quantity <= 0 or unit_price <= 0", s) for s in options]
                                self.assertIn(r["output"], {sha256(s.encode()).hexdigest() for s in variants})
                        cold = sum(r["cached"] == 0 for r in work["rows"])
                        self.assertEqual(cold, 2 if limit == 512 and n == 4 else 0)

    def test_archive_index_matches_raw_files(self):
        import re
        links = set(re.findall(r"\]\(([\w-]+\.json)\)", (DATA / "README.md").read_text(encoding="utf-8")))
        self.assertEqual(links, {p.name for p in DATA.glob("*.json")})
