"""Test the long-history array replay and its offline comparison independently of a GPU."""
from copy import deepcopy
from pathlib import Path
from runpy import run_path
import unittest

HERE = Path(__file__).resolve().parents[1]/"benchmarks/b390-parallel/history"
stats = run_path(str(HERE/"summary.py"))
probe = stats["probe"]


def fixture(reverse=False):
    data = dict(complete=True, slots=2, ctx=65536, target="spellbreak", min_free_mib=256,
                files={str(i): "-" for i in range(9)}, reverse=reverse, batches=[])
    for step, reuse, names in probe["schedule"](reverse):
        rows = []
        for name, q in zip(names, probe["queries"](names, reuse), strict=True):
            length = stats["LENGTHS"][name]
            cache = length - 4 if step in ("repeat", "return") else 0
            reply = dict(content=probe["CASES"][name][3], id_slot=1 - q["id_slot"],
                         stop_type="word", stopping_word=q["stop"][0],
                         timings=dict(predicted_n=70, prompt_n=length-cache, cache_n=cache,
                                      prompt_ms=6.0, predicted_ms=43.0))
            row = probe["result"](name, q, reply)
            rows.append(row)
        data["batches"].append(dict(phase=step, reuse=reuse, wall_ms=100, rows=rows))
    return data


class Replay(unittest.TestCase):
    def test_idle_control_keeps_the_loaded_profile_but_removes_all_proposals(self):
        marker = "load_model: b390-profile match=1 auto=1 split=0 idle="
        for idle in (False, True):
            probe["check_draft"](marker + str(int(idle)), idle)
            for trace in ("", marker + str(int(not idle)), marker + "0\n" + marker + "1",
                          marker.replace("auto=1", "auto=0") + str(int(idle))):
                with self.assertRaises(ValueError):
                    probe["check_draft"](trace, idle)
        base = fixture()
        base.update(profile="b390", compact_prefill=True, cold_tail=True, runtime="1.1.0-rc.6",
                    keep_checkpoints=False, keep_siblings=False)
        base.update(dict.fromkeys(stats["BATCH_SWITCHES"], False))
        quiet = dict(deepcopy(base), idle_draft=True)
        compare = stats["draft_control"]
        with self.assertRaisesRegex(ValueError, "Missing active"):
            compare(base, quiet)
        base["batches"][0]["rows"][0].update(proposed=11, accepted=5)
        result = compare(base, quiet)
        self.assertEqual((result["proposed"], result["accepted"], result["idle"]["equal"]), (11, 5, 20))
        for change in (dict(idle_draft=False), dict(runtime="other"), dict(keep_checkpoints=True),
                       dict(no_batch_gemm=True), dict(cold_tail=False), dict(files={"mismatch": 1})):
            with self.subTest(change=change), self.assertRaises(ValueError):
                compare(base, dict(quiet, **change))
        quiet["batches"][-1]["rows"][1]["proposed"] = 1
        with self.assertRaisesRegex(ValueError, "Draft proposals"):
            compare(base, quiet)

    def test_order_and_phases(self):
        for reverse in (True, False):
            d = fixture(reverse)
            x = stats["compare"](d, d)
            self.assertEqual((x["answers"], x["other"], x["failed"]), (16, 4, {}))
            self.assertEqual(x["code"]["return"], [4, 4, 4, 16])
            self.assertEqual(x["code"]["repeat"], [6, 6, 6, 24])
            self.assertEqual(x["code"]["uncached"], [4, 4, 0, 17600])
            self.assertEqual((x["same"], x["matched"], x["total"]), (20, 20, 20))
        with self.assertRaisesRegex(ValueError, "same input order"):
            stats["compare"](fixture(), fixture(True))

    def test_different_cache_layout_excludes_the_whole_array_from_matched_rows(self):
        a = fixture()
        b = deepcopy(a)
        x, y = b["batches"][1]["rows"]
        x["cached"] -= 3
        x["prompt"] += 3
        y.update(n=1, output=stats["EMPTY"], ok=False, stop="word", stop_marker="newline")
        out = stats["compare"](a, b)
        self.assertEqual((out["matched"], out["equal"], out["same"]), (18, 18, 19))
        self.assertEqual(out["failed"], {"empty_newline": 1})
        self.assertEqual(out["answers"], 15)

    def test_brief_changes_only_the_log_and_keeps_the_full_edit_request(self):
        for name in stats["LENGTHS"]:
            full, short = [probe["queries"]((name,), True, mode)[0] for mode in (False, True)]
            def pieces(q):
                heading, detail = q["prompt"].split("\n", 1)
                body, task = detail.split("\nCurrent task:\n", 1)
                return heading, body, task
            header, original, request = pieces(full)
            before, preview, question = pieces(short)
            self.assertEqual({**short, "prompt": full["prompt"]}, full)
            self.assertEqual((before, question), (header, request))
            self.assertIn("log-" + probe["digest"](original.encode())[:20], preview)
            self.assertIn(original[:268], preview)
            self.assertTrue(preview.endswith(original[-192:]))
            self.assertLess(len(preview), 600)
            self.assertNotEqual(probe["request_id"](full), probe["request_id"](short))
        with self.assertRaisesRegex(ValueError, "same history mode"):
            stats["compare"](fixture(), dict(fixture(), brief=True))

    def test_compare_distinct_occurrences_of_a_request_within_one_run(self):
        d = fixture(True)
        # A one-token difference in one request removes the entire pair.
        first = d["batches"][1]["rows"][0]
        first["cached"] -= 1
        first["prompt"] += 1
        # The second return disagrees in length, but the verdict is unchanged.
        d["batches"][6]["rows"][0]["n"] += 1
        # A missing answer in the second forced read changes both metrics.
        d["batches"][9]["rows"][1].update(n=1, output=stats["EMPTY"], ok=False, stop="eos")
        self.assertEqual(stats["inspect"](d)[1]["repeatability"], {
            "repeat": dict(paired=0, changed=0, flipped=0),
            "return": dict(paired=2, changed=1, flipped=0),
            "uncached": dict(paired=2, changed=1, flipped=1),
        })
        d = fixture()
        for row in d["batches"][9]["rows"]:
            row["slot"] = 1 - row["slot"]
        self.assertEqual(stats["inspect"](d)[1]["repeatability"]["uncached"]["paired"], 0)

    def test_broken_and_unsafe_runs_are_not_counted(self):
        for field, value in (("min_free_mib", 255), ("complete", False), ("slots", 4)):
            with self.assertRaises(ValueError):
                stats["inspect"](dict(fixture(), **{field: value}))
        for edit in (dict(request="bad"), dict(cached=1, prompt=4376), dict(slot=0), dict(n=321),
                     dict(output=stats["EMPTY"]), dict(ok=None)):
            d = fixture()
            d["batches"][-1]["rows"][0].update(edit)
            with self.assertRaises(ValueError):
                stats["inspect"](d)

# The archived profiles intentionally keep failures and both input orders.
PROFILES = {
    "rc4": (4, ''),
    "rc5": (5, ''),
    "rc6": (6, ''),
    "nogemm": (6, '--no-batch-gemm'),
    "noattn": (6, '--no-batch-attention'),
    "nobatch": (6, '--no-batch-gemm --no-batch-attention'),
    "dense": (6, '--dense'),
    "nocacheopt": (6, '--no-queue-reuse --no-queue-replay --no-short-turns'),
    "nodraftopt": (6, '--no-shared-feedback --no-draft-tail'),
    "control": (6, '--no-batch-gemm --no-batch-attention --no-queue-reuse --no-queue-replay --no-short-turns --no-shared-feedback --no-draft-tail --no-fast-cancel'),
    "brief4": (4, '--brief'),
    "brief6": (6, '--brief'),
    "keepcheck": (6, '--keep-checkpoints'),
    "keepsiblings": (6, '--keep-siblings'),
}
EXPECTED = {
    "hist6-brief4-r": (16, 1, 13, 8, 4, 3940, 3569, 88.498, {"empty_newline":2,"other":1}),
    "hist6-brief4": (15, 0, 15, 20, 15, 3940, 3436, 81.977, {"empty_newline":3,"other":1,"self_add":1}),
    "hist6-brief6-r": (11, 0, 20, 20, 20, 3940, 3760, 87.426, {"empty_newline":3,"inline_credit":1,"other":1,"repeated_balance_limit":2,"repeated_totals":2}),
    "hist6-brief6": (12, 0, 20, 20, 20, 3940, 3675, 85.704, {"empty_newline":3,"inline_credit":1,"other":1,"repeated_balance_limit":2,"separate_continue":1}),
    "hist6-control-r": (14, 0, 20, 20, 20, 35306, 3414, 129.346, {"channel_header":1,"missing_return_brace":1,"other":3,"renamed_map_guard":1}),
    "hist6-control": (14, 0, 16, 18, 15, 35306, 3467, 125.395, {"channel_header":1,"other":3,"renamed_map_guard":1,"repeated_shipping":1}),
    "hist6-dense-r": (6, 0, 6, 6, 2, 35296, 3690, 151.104, {"channel_header":1,"constant_branch":1,"double_amount":2,"missing_return_brace":4,"other":3,"repeated_methods":2,"undefined_subtotal":1}),
    "hist6-dense": (14, 0, 12, 10, 7, 35306, 3547, 132.174, {"broken_map_mu":1,"channel_header":1,"missing_return_and_ref":1,"other":3}),
    "hist6-keepcheck-r": (15, 0, 15, 4, 3, 35290, 3339, 124.839, {"missing_return_brace":1,"other":4}),
    "hist6-keepcheck": (13, 0, 16, 4, 4, 35290, 3443, 125.296, {"channel_header":1,"mixed_mutex_map":1,"other":3,"renamed_map_guard":2}),
    "hist6-keepsiblings-r": (15, 0, 15, 4, 3, 35290, 3339, 121.315, {"missing_return_brace":1,"other":4}),
    "hist6-keepsiblings": (13, 0, 16, 4, 4, 35290, 3443, 122.855, {"channel_header":1,"mixed_mutex_map":1,"other":3,"renamed_map_guard":2}),
    "hist6-noattn-r": (14, 0, 20, 20, 20, 35306, 3414, 127.738, {"channel_header":1,"missing_return_brace":1,"other":3,"renamed_map_guard":1}),
    "hist6-noattn": (14, 0, 16, 18, 15, 35306, 3467, 122.13, {"channel_header":1,"other":3,"renamed_map_guard":1,"repeated_shipping":1}),
    "hist6-nobatch-r": (14, 0, 20, 20, 20, 35306, 3414, 132.147, {"channel_header":1,"missing_return_brace":1,"other":3,"renamed_map_guard":1}),
    "hist6-nobatch": (14, 0, 16, 18, 15, 35306, 3467, 125.685, {"channel_header":1,"other":3,"renamed_map_guard":1,"repeated_shipping":1}),
    "hist6-nocacheopt-r": (14, 0, 20, 20, 20, 35306, 3414, 127.624, {"channel_header":1,"missing_return_brace":1,"other":3,"renamed_map_guard":1}),
    "hist6-nocacheopt": (15, 0, 20, 20, 20, 35308, 3440, 116.824, {"channel_header":1,"other":3,"renamed_map_guard":1}),
    "hist6-nodraftopt-r": (14, 0, 20, 20, 20, 35306, 3414, 126.787, {"channel_header":1,"missing_return_brace":1,"other":3,"renamed_map_guard":1}),
    "hist6-nodraftopt": (15, 0, 20, 20, 20, 35308, 3440, 119.064, {"channel_header":1,"other":3,"renamed_map_guard":1}),
    "hist6-nogemm-r": (14, 0, 20, 20, 20, 35306, 3414, 130.83, {"channel_header":1,"missing_return_brace":1,"other":3,"renamed_map_guard":1}),
    "hist6-nogemm": (15, 0, 20, 20, 20, 35308, 3440, 121.861, {"channel_header":1,"other":3,"renamed_map_guard":1}),
    "hist6-rc4-r": (6, 0, 6, 6, 2, 35296, 3690, 146.314, {"channel_header":1,"constant_branch":1,"double_amount":2,"missing_return_brace":4,"other":3,"repeated_methods":2,"undefined_subtotal":1}),
    "hist6-rc4": (14, 0, 12, 10, 7, 35306, 3547, 133.894, {"broken_map_mu":1,"channel_header":1,"missing_return_and_ref":1,"other":3}),
    "hist6-rc5-r": (14, 0, 20, 20, 20, 35306, 3414, 129.05, {"channel_header":1,"missing_return_brace":1,"other":3,"renamed_map_guard":1}),
    "hist6-rc5": (15, 0, 20, 20, 20, 35308, 3440, 121.001, {"channel_header":1,"other":3,"renamed_map_guard":1}),
    "hist6-rc6-r": (14, 0, 20, 20, 20, 35306, 3414, 127.571, {"channel_header":1,"missing_return_brace":1,"other":3,"renamed_map_guard":1}),
    "hist6-rc6": (15, 0, 20, 20, 20, 35308, 3440, 118.671, {"channel_header":1,"other":3,"renamed_map_guard":1}),
}


class Archive(unittest.TestCase):
    def test_loaded_draft_without_proposals(self):
        expected = {
            "held6-long": (3726, 2959, 16, 0, 14, 4, 2, 35290, 3555, 349.729),
            "held6-long-r": (3897, 2887, 10, 0, 10, 8, 6, 35290, 3446, 331.026),
            "held6-brief": (4136, 3105, 14, 1, 15, 20, 15, 3940, 3398, 278.041),
            "held6-brief-r": (4225, 3187, 14, 1, 14, 20, 14, 3940, 3412, 278.316),
        }
        reasons = {"held6-long":{"channel_header":1,"other":3},"held6-long-r":{"channel_header":1,"double_subtotal":1,"other":5,"pass_by_value":1,"self_add_tax_all":2},"held6-brief":{"duplicate_balance":2,"empty_newline":3},"held6-brief-r":{"duplicate_balance":1,"empty_newline":3,"other":1}}
        data = stats["idle_report"]()
        self.assertEqual(set(data), set(expected))
        self.assertEqual({file.stem for file in HERE.glob("held6-*.json")}, set(expected))
        for tag, control in data.items():
            with self.subTest(tag=tag):
                r = control["idle"]
                self.assertEqual((control["proposed"], control["accepted"], r["answers"], r["other"],
                                  r["same"], r["matched"], r["equal"], r["computed"], r["generated"],
                                  r["seconds"]), expected[tag])
                self.assertEqual(r["failed"], reasons[tag])
                self.assertEqual(sum(r["failed"].values()), 20 - r["answers"] - r["other"])

    def test_paths_reproducing_the_same_outputs(self):
        for reference, variant in (("rc4", "dense"), ("rc5", "rc6"),
                                   ("noattn", "nobatch"), ("nobatch", "control"),
                                   ("keepcheck", "keepsiblings")):
            for direction in ("", "-r"):
                with self.subTest(reference=reference, variant=variant, direction=direction):
                    pair = [stats["read"](HERE/("hist6-" + tag + direction + ".json"))
                            for tag in (reference, variant)]
                    r = stats["compare"](*pair)
                    self.assertEqual((r["same"], r["matched"], r["equal"]), (20, 20, 20))

    def test_same_process_pairs(self):
        rows = stats["report"]().values()
        for phase, expected in (
            ("repeat", (56, 16, 14)),
            ("return", (32, 11, 3)),
            ("uncached", (56, 14, 14)),
        ):
            pairs = [r["repeatability"][phase] for r in rows]
            for p in pairs:
                self.assertIn(p["paired"], (0, 2))
                self.assertTrue(0 <= p["flipped"] <= p["changed"] <= p["paired"])
            self.assertEqual(tuple(sum(p[k] for p in pairs) for k in ("paired", "changed", "flipped")), expected)

    def test_schedules_runtime_and_physical_pairs(self):
        from scripts.compare import BATCH_SWITCHES
        read = stats["read"]
        results = stats["report"]()
        self.assertEqual(set(results), set(EXPECTED))
        self.assertEqual(len(results), 2*len(PROFILES))
        for suffix, (rc, opts) in PROFILES.items():
            build = "rc6-" + ("base" + str(rc) + "-" if rc < 6 else "") + "suite2.json"
            binaries = read(HERE.parent/"rc6"/build)["files"]
            flags = opts.split()
            for reverse in (False, True):
                tag = "hist6-" + suffix + ("-r" if reverse else "")
                with self.subTest(tag=tag):
                    trial = read(HERE/(tag+".json"))
                    self.assertEqual(trial["runtime"], "1.1.0-rc." + str(rc))
                    self.assertEqual(trial["files"], binaries)
                    self.assertIs(trial["reverse"], reverse)
                    self.assertIs(trial["brief"], "--brief" in flags)
                    self.assertIs(trial["keep_checkpoints"], "--keep-checkpoints" in flags)
                    self.assertIs(trial["keep_siblings"], "--keep-siblings" in flags)
                    for key in BATCH_SWITCHES:
                        self.assertIs(trial[key], "--"+key.replace("_", "-") in flags)
                    for key in ("compact_prefill", "cold_tail"):
                        self.assertIs(trial[key], rc != 4 and "--dense" not in flags)
                    x = results[tag]
                    self.assertEqual(x["total"], 20)
                    self.assertEqual((x["answers"], x["other"], x["same"], x["matched"], x["equal"],
                                      x["computed"], x["generated"], x["seconds"], x["failed"]), EXPECTED[tag])
                    self.assertEqual(sum(x["failed"].values()), 20 - x["answers"] - x["other"])
                    self.assertEqual(sum(x["scores"].values()), x["answers"] + x["other"])
                    self.assertEqual(x["computed"] + x["cached"],
                                     sum(x["lengths"][k]*(8 if k in probe["CODE"] else 2) for k in stats["LENGTHS"]))
                    if "--no-batch-gemm" in flags:
                        self.assertEqual(x["gemm"], 0)
                    if "--no-batch-attention" in flags:
                        self.assertEqual(x["attention"], 0)
