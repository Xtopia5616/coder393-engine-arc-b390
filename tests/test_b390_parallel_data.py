"""Reproduce paired tables and guard their provenance without a live model."""
import json
import math
from hashlib import sha256
from pathlib import Path
from statistics import median
import unittest

from scripts import disk_reuse, report_parallel, resident, warm_peers
from scripts.concurrency import CASES, GROUPS, summarize_burst
from scripts.peer_isolation import compare_peers


DATA = Path(__file__).resolve().parents[1] / "benchmarks" / "b390-parallel"
ORDER = ["short", "code", "edit", "chat", "generate", "four", "mixed", "isolate4", "prefix4", "long", "follow"]


class BenchmarkDataTests(unittest.TestCase):
    def test_rc4_initial_histories_followed_by_fixed_inputs_and_ungraded_generation(self):
        trials = []
        for mode in ("normal", "rows", "split"):
            data = json.loads((DATA/"rc4"/f"resident-{mode}.json").read_bytes())
            self.assertEqual(data["layout"], mode)
            self.assertEqual((data["slots"],data["rounds"],data["length"]), (4,3,8192))
            self.assertGreaterEqual(data["min_free_mib"], 256)
            self.assertGreater(data["gpu_process"]["samples"], 0)
            self.assertEqual(data["runtime"], "1.1.0-rc.4")
            self.assertTrue(all(prev["files"]==data["files"] for prev in trials))
            trials.append(data)
        results = resident.compare(trials)
        self.assertEqual([(r["initial"],r["fixed"],r["generated"]) for r in results], [(4,60,24)]*3)
        self.assertEqual([(r["same_initial"],r["same_top6"],r["same_token"],r["same_output"]) for r in results],
                         [(4,60,60,24), (0,0,47,2), (0,0,50,2)])
        self.assertEqual([tuple(round(r["median_ms"][k]) for k in ("initial","single","all")) for r in results],
                         [(16569,2699,6892), (12952,3973,13432), (12163,2787,7889)])

    def test_rc4_separate_cache_full_workload(self):
        reports = []
        for slots in (2, 4):
            common, split = [json.loads((DATA/"rc4"/f"{label}-{slots}.json").read_bytes())
                             for label in ("slots", "separate")]
            reports.extend((common, split))
            self.assertEqual(common["files"], split["files"])
            self.assertEqual(common["slots"], split["slots"])
            self.assertEqual(split["slots"], slots)
            for d in (common, split):
                self.assertTrue(d["complete"] and d["dense"])
                self.assertEqual(d["unified"], d is common)
                self.assertEqual(d["share"], d is common)
                self.assertGreaterEqual(d["min_free_mib"], 256)
                self.assertEqual([b["group"] for b in d["batches"]], ORDER*4)
            for a, b in zip(common["batches"], split["batches"], strict=True):
                self.assertEqual(a["repeat"], b["repeat"])
                self.assertEqual([(r["name"], r["request"]) for r in a["rows"]],
                                 [(r["name"], r["request"]) for r in b["rows"]])
                for batch in (a, b):
                    stats = summarize_burst(batch["group"], batch["repeat"], batch["rows"])
                    self.assertEqual({k:stats[k] for k in batch}, batch)
                self.assertTrue({"missing_first","cache_hit_pct","first_seen_ms"} <= b.keys())
        summary = report_parallel.compare(reports)["runs"]
        self.assertEqual([(r["passed"],r["checked"]) for r in summary], [(71,72),(72,72),(72,72),(70,72)])

        def typical(d, key):
            rows = [b for b in d["batches"] if b["group"]==key and b["repeat"]>=0]
            return (round(median(b["wall_s"] for b in rows), 3),
                    median(sum(r["cached"] for r in b["rows"]) for b in rows))

        self.assertEqual([typical(d,"isolate4") for d in reports],
                         [(1.015,8066), (12.496,1965), (0.946,8066), (16.194,0)])
        self.assertEqual([typical(d,"prefix4") for d in reports],
                         [(1.568,11854), (11.381,5928), (1.23,11855), (17.174,2967)])

    def test_rc4_cache_layout_comparison_preserves_inputs_and_partial_first_text(self):
        reports = []
        for slots in (2,4):
            for label in ("paired","sep"):
                data = json.loads((DATA/"rc4"/f"{label}-long-{slots}.json").read_bytes())
                self.assertEqual(data["slots"], slots)
                self.assertEqual(data["share"], label == "paired")
                self.assertEqual(data["unified"], label == "paired")
                self.assertTrue(data["dense"])
                self.assertEqual(data["runtime"], "1.1.0-rc.4")
                self.assertEqual(len(data["batches"]), 18)
                for batch in data["batches"]:
                    self.assertEqual(batch, summarize_burst(batch["group"], batch["repeat"], batch["rows"]))
                    self.assertIsNotNone(batch["first_seen_ms"])
                    if batch["failed"]:
                        self.assertEqual(batch["failed"], ["key2"])
                        self.assertEqual(batch["missing_first"], 1)
                        self.assertIsNone(batch["last_first_ms"])
                        self.assertIsNone(batch["median_first_ms"])
                reports.append(data)
        self.assertTrue(all(r["files"] == reports[0]["files"] for r in reports))
        summary = report_parallel.compare(reports)["runs"]
        self.assertEqual([r["checked"] for r in summary], [32]*4)
        self.assertEqual([r["passed"] for r in summary], [26,32,29,31])
        self.assertEqual([r["groups"]["follow"]["first_missing"] for r in summary], [6,0,3,1])
        self.assertTrue(all(r["groups"]["follow"]["speedup"] is None for r in summary))

    def test_rc4_disk_restarts_reproduce_both_inputs(self):
        for slots in (2, 4):
            sample = json.loads((DATA/"rc4"/f"disk-{slots}.json").read_bytes())
            baseline = json.loads((DATA/"rc4"/f"slots-{slots}.json").read_bytes())
            self.assertTrue(sample["complete"])
            for key in ("runtime", "files", "slots", "target"):
                self.assertEqual(sample[key], baseline[key])
            cold, warm = sample["processes"]
            for proc in (cold, warm):
                self.assertEqual(proc["ctx"] * slots, 131072)
                self.assertGreater(proc["cache_bytes"], 0)
                self.assertGreaterEqual(proc["min_free_mib"], 256)
                self.assertTrue(all(r["ok"] is True for r in proc["batch"]["rows"]))
            self.assertEqual(cold["loads"], 0)
            disk_reuse.validate(cold["batch"], warm["batch"], warm["loads"])
            pairs = [(r["cached"], r["prompt"]) for r in warm["batch"]["rows"]]
            self.assertEqual(pairs, [(9503, 4), (9503, 4)])

    def test_rc4_peers_on_restored_histories(self):
        for slots, length, variant in ((2,3072,"warm"), (4,3072,"warm"),
                                       (2,9216,"warm-long"), (4,9216,"warm-long")):
            sample = json.loads((DATA/"rc4"/f"{variant}-{slots}.json").read_bytes())
            baseline = json.loads((DATA/"rc4"/f"slots-{slots}.json").read_bytes())
            self.assertTrue(sample["complete"] and sample["keep_idle"])
            self.assertEqual(sample["length"], length)
            for key in ("runtime", "files", "slots", "target"):
                self.assertEqual(sample[key], baseline[key])
            processes = sample["processes"]
            self.assertEqual(len(processes),5)
            for proc in processes:
                self.assertTrue(proc["complete"])
                self.assertEqual(proc["restores"],slots)
                self.assertEqual(len(proc["samples"]),8*slots)
                self.assertEqual(proc["ctx"] * slots, 131072)
                self.assertGreaterEqual(proc["min_free_mib"], 256)
            result = warm_peers.compare(processes, slots)
            self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), sample["comparison"])
            self.assertTrue(result["ok"])
            self.assertEqual(result["scored"], 8*(5*slots-4))
            self.assertEqual(len(result["groups"]), 8 * slots)
            for group in result["groups"]:
                self.assertTrue(group["same_ranking"])
                self.assertEqual(group["spread"], 0)

    def test_rc4_draft_width_probes_keep_the_strict_invoice_miss(self):
        controls = [(2,6,16,10.133),(2,4,16,10.175),(4,6,16,14.445),
                    (4,0,32,13.925),(4,6,32,13.183)]
        expected = CASES["invoice"][3]
        start, end = expected.index("        if refunded:"), expected.index("        amount =")
        alternate = (expected[:start] + '        if refunded or quantity <= 0 or unit_price <= 0 or kind == "gift":\n'
                     + "            continue\n" + expected[end:] + "\n")
        for slots, cap, qmax, wall in controls:
            marker = f"mixcap-{slots}-{cap}-{qmax}"
            data = json.loads((DATA/"rc4"/(marker+".json")).read_bytes())
            ref = json.loads((DATA/"rc4"/f"blend-{slots}-auto.json").read_bytes())
            for field in ("slots","runtime","target","files","total_ctx","couple_copy"):
                self.assertEqual(data[field],ref[field])
            self.assertEqual((data["cap"],data["qmax"]),(cap or None,qmax))
            report = report_parallel.compare([ref,data])["runs"][1]
            self.assertEqual((report["checked"],report["ungraded"]),(3*slots//2,3*slots//2))
            self.assertEqual([b["repeat"] for b in data["batches"]],[-1,0,1,2])
            formal = data["batches"][1:]
            self.assertEqual(round(median(b["wall_s"] for b in formal),3),wall)
            misses = [(r["name"],r["output"]) for b in formal for r in b["rows"] if r["ok"] is False]
            self.assertEqual(misses,[("invoice",sha256(alternate.encode()).hexdigest())]
                             if slots==4 and cap==6 and qmax==32 else [])

    def test_rc4_mixed_generation_keeps_open_responses_out_of_correctness_counts(self):
        expected = {2:[(10.782,9.249),(10.340,6.883)],4:[(13.020,11.002),(13.137,9.103)]}
        for slots, medians in expected.items():
            runs = []
            for mode in ("coupled","auto"):
                for suffix in ("","-b"):
                    trial = json.loads((DATA/"rc4"/f"blend-{slots}-{mode}{suffix}.json").read_bytes())
                    runs.append(trial)
                    self.assertEqual(trial["files"],runs[0]["files"])
                    self.assertEqual(trial["slots"],slots)
                    self.assertEqual(trial["couple_copy"],mode=="coupled")
                    self.assertEqual([b["repeat"] for b in trial["batches"]], [-1,0,1,2])
            report = report_parallel.compare(runs)
            for result in report["runs"]:
                self.assertEqual((result["checked"],result["ungraded"]), (3*slots//2,3*slots//2))
            for start in (0,2):
                formal = [b for trial in runs[start:start+2] for b in trial["batches"] if b["repeat"]>=0]
                self.assertEqual(len(formal),6)
                for b in formal:
                    self.assertEqual([r["name"] for r in b["rows"]],list(GROUPS[f"blend{slots}"]))
                    self.assertTrue(all(r["ok"] is None and r["n"]==64 for r in b["rows"][1::2]))
                    self.assertTrue(all(r["ok"] is True for r in b["rows"][::2]))
                group = round(median(b["wall_s"] for b in formal),3)
                invoice = round(median(b["rows"][0]["wall_ms"] for b in formal)/1000,3)
                self.assertEqual((group,invoice),medians[start//2])

    def test_rc4_repeated_short_answers_keep_strict_punctuation_grading(self):
        trials = [json.loads((DATA/"rc4"/f"short-{n}.json").read_bytes()) for n in (1,2,4)]
        reports = report_parallel.compare(trials)["runs"]
        self.assertEqual([(r["passed"],r["checked"]) for r in reports],[(24,24),(22,24),(23,24)])
        # All three misses were printed in full by --show-failures. Verify
        # the same visible bytes in the preceding two probe runs too.
        for key in ("peers-wide-4", "peers-decode-2"):
            trials.append(json.loads((DATA/"rc4"/(key+".json")).read_bytes()))
        misses = [(row["name"],row["output"]) for d in trials for b in d["batches"] for row in b["rows"]
                  if row["ok"] is False]
        self.assertEqual(misses,[("ids",sha256("A17、D09。".encode()).hexdigest())]*5)

    def test_rc4_chat_histories_include_the_previous_exchange_and_their_own_query(self):
        trials = [json.loads((DATA/"rc4"/f"chat-long-{n}.json").read_bytes()) for n in (2,4)]
        reports = report_parallel.compare(trials)["runs"]
        for trial, row, minimum in zip(trials,reports,(9648,9647)):
            self.assertEqual((row["checked"],row["passed"]), (16,16))
            self.assertEqual([b["group"] for b in trial["batches"]],["chat-long","chat-follow","chat-four"]*2)
            self.assertEqual(min(r["cached"] for b in trial["batches"] if b["group"]!="chat-long"
                                 for r in b["rows"]),minimum)
            for batch in trial["batches"]:
                if batch["group"]=="chat-four":
                    self.assertEqual([r["cached"]+r["prompt"] for r in batch["rows"]],[9656,9656,9676,9679])
                self.assertTrue(all(r["first_ms"] and r["stop"]=="stop" for r in batch["rows"]))

    def test_rc4_equal_shape_neighbours_leave_both_distributions_unchanged(self):
        samples = groups = 0
        trials = []
        failures = []
        for n in (2,4):
            for width in ("", "wide-"):
                for decode in ("", "decode-"):
                    tag = f"peers-{width}{decode}{n}"
                    data = json.loads((DATA/"rc4"/(tag+".json")).read_bytes())
                    trials.append(data)
                    self.assertEqual((data["slots"], data["checkpoints"]), (n,0))
                    p = data["peers"]
                    steps = 2 if decode else 1
                    recalculated = compare_peers(p["samples"],["audio_upload","invoice"],n,steps=steps)
                    self.assertTrue(recalculated["ok"])
                    self.assertEqual(json.loads(json.dumps(recalculated)), {k:v for k,v in p.items() if k!="samples"})
                    self.assertEqual(len(p["groups"]),n*2*steps)
                    self.assertTrue(all(g["spread"]==0 and g["variants"]==4 for g in p["groups"]))
                    for sample in p["samples"]:
                        other = 513 if width else 137 if n==2 else 67
                        self.assertEqual({size-sample["step"] for i,size in enumerate(sample["lengths"])
                                          if i!=sample["slot"]}, {other})
                    samples += len(p["samples"])
                    groups += len(p["groups"])
                    failures.extend((tag,r["name"],r["output"]) for b in data["batches"]
                                    for r in b["rows"] if not r["ok"])
        self.assertEqual((samples,groups), (390,72))
        # The regular short-answer group follows the standard grading rules
        # even when the separate masked-neighbour comparison passes.
        reports = report_parallel.compare(trials)["runs"]
        self.assertEqual(sum(r["checked"] for r in reports),16)
        self.assertEqual(sum(r["passed"] for r in reports),14)
        self.assertEqual([(k,n) for k,n,_ in failures], [("peers-decode-2","ids"),("peers-wide-4","ids")])
        self.assertEqual(failures[0][-1],failures[1][-1])

    def test_rc4_line_stops_survive_cache_and_attention_controls(self):
        controls = {
            "stock": (None, None, 7, 1), "ref": ("reference_attention", True, 5, 1),
            "noshare": ("share", False, 2, 0), "keep": ("keep_checkpoints", True, 8, 1),
            "nosib": ("keep_siblings", True, 5, 1), "idle": ("keep_idle", True, 5, 0),
            "q8": ("qmax", 8, 7, 1), "q32": ("qmax", 32, 5, 1),
        }
        runs = [json.loads((DATA/"rc4"/f"raw-{k}.json").read_bytes()) for k in controls]
        # One comparison verifies the exact request hashes and order across all controls.
        results = report_parallel.compare(runs)["runs"]
        for run, result, (key, value, misses, warm) in zip(runs, results, controls.values()):
            self.assertEqual((run["slots"],run["files"]), (2,runs[0]["files"]))
            if key:
                self.assertNotEqual(runs[0][key],value)
                self.assertEqual(run[key],value)
            self.assertEqual((result["checked"],result["passed"]), (32,32-misses))
            self.assertEqual(result["warmup_failed"],["key2"]*warm)
            self.assertEqual(result["groups"]["follow"]["failed"],["key2"]*misses)
            self.assertIsNone(result["groups"]["follow"]["speedup"])
            for batch in run["batches"]:
                for row in batch["rows"]:
                    if not row["ok"]:
                        self.assertEqual((row["stop_marker"],row["n"],row["first_ms"]), ("newline",1,None))
                        self.assertEqual(row["output"],sha256(b"").hexdigest())

    def test_rc4_cancellation_tail_lengths_hot_slots_and_boundaries(self):
        for tag in ("stress-2","stress-4","boundary-2","boundary-4","original-2"):
            data = json.loads((DATA/"rc4"/f"{tag}.json").read_bytes())
            result = report_parallel.compare([data])["runs"][0]
            n = data["slots"]
            self.assertEqual(n,int(tag[-1]))
            self.assertEqual(data["target"], "original" if tag.startswith("original") else "spellbreak")
            self.assertTrue(result["checks"]["probe"])
            probe = data["probe"]
            tails = [r for b in probe["tails"] for r in b]
            self.assertEqual([r["limit"] for r in tails], [1,2,3,4,5,6,7,8,9,14,15,16,17,23,31,32])
            self.assertTrue(all(r["n"]==r["limit"] for r in tails))
            self.assertEqual([r["slot"] for r in probe["codes"]], list(range(n))*3)
            self.assertTrue(all(r["ok"] for r in probe["codes"]))
            if tag.startswith("stress"):
                self.assertEqual((result["passed"],result["checked"]), (23,24))
                self.assertEqual(result["groups"]["follow"]["failed"], ["key2"])
                self.assertTrue(result["checks"]["cancellation"])
                self.assertTrue(result["checks"]["hot_cache"])
                rows = [r for b in data["hot_cache"]["batches"] for r in b["rows"]]
                self.assertEqual(len(rows),30)
                self.assertTrue(all(r["ok"] for r in rows))
            elif tag.startswith("boundary"):
                self.assertEqual(data["ctx"],8192//n)
                self.assertEqual(len(probe["boundary"]),n)
                for i, row in enumerate(probe["boundary"]):
                    self.assertEqual((row["slot"],row["n"],row["limit"]), (i,9+i,9+i))
                    self.assertEqual(row["prompt"]+row["cached"]+row["n"],data["ctx"]-7)
                self.assertEqual(result["passed"],4)
            else:
                self.assertEqual(result["passed"],10)

    def test_rc4_line_start_diagnostics_exclude_eom_but_keep_real_newlines(self):
        for key,slots,unified,share,lines,passed in [
            ("solo",1,False,False,0,12), ("dense",1,False,False,0,12),
            ("pair",2,True,True,11,9), ("noshare",2,True,False,6,10),
            ("separate",2,False,False,0,12), ("edit",2,True,True,0,12)
        ]:
            data = json.loads((DATA/"rc4"/f"exclude-{key}.json").read_bytes())
            self.assertEqual((data["slots"],data["unified"],data["share"]),(slots,unified,share))
            self.assertEqual(data["dense"],key!="solo")
            result = report_parallel.compare([data])["runs"][0]
            self.assertEqual((result["passed"],result["checked"]),(passed,12))
            first = data["first_scores"]
            self.assertEqual(first["exclude_eom"],200007)
            target = "audio_upload" if key=="edit" else "key2"
            samples = [r for batch in first["batches"] for r in batch["rows"]]
            rows = [r for r in samples if r["name"]==target]
            self.assertEqual(len(rows),3*slots*slots)
            self.assertEqual(sum(r["newline"] for r in rows),lines)
            for row in samples:
                self.assertEqual(row["prompt"],sha256(CASES[row["name"]][2].encode()).hexdigest())
                self.assertEqual(len(row["top"]),6)
                eligible = [(i,p) for i,p in row["top"] if i!=first["exclude_eom"]]
                self.assertEqual(row["chosen"],eligible[0][0])
                self.assertEqual(row["gap"],eligible[0][1]-eligible[1][1])
                self.assertGreaterEqual(row["gap"],0)
                self.assertEqual(row["newline"],row["chosen"]==368)
            for b in data["batches"]:
                self.assertIn(b["failed"],[[],["key2"]])

    def test_rc4_first_token_samples_are_not_graded_as_answers(self):
        folder = DATA/"rc4"
        inputs = {}
        for kind in ("long","edit"):
            for slots in (1,2):
                data = json.loads((folder/f"first-{kind}-{slots}.json").read_bytes())
                result = report_parallel.compare([data])["runs"][0]
                self.assertEqual(result["checked"],12)
                diag = data["first_scores"]
                self.assertEqual(diag["group"],kind)
                self.assertEqual(len(diag["batches"]),3*slots*slots*(2 if kind=="long" else 1))
                for batch in diag["batches"]:
                    self.assertIn(batch["mode"],("serial","together")[:slots])
                    self.assertEqual(sorted(r["slot"] for r in batch["rows"]),[0,slots-1])
                    for row in batch["rows"]:
                        self.assertEqual(row["prompt"],inputs.setdefault(row["name"],row["prompt"]))
                        self.assertEqual(len(row["top"]),6)
                        scores = [p for _,p in row["top"]]
                        self.assertTrue(all(map(math.isfinite,scores)))
                        self.assertEqual(scores,sorted(scores,reverse=True))
                        self.assertGreater(row["fresh"],0)
                        self.assertGreaterEqual(row["cached"],0)
                        if kind=="edit":
                            self.assertEqual(row["cached"],0)

    def test_rc4_chat_workloads_count_every_strict_mismatch(self):
        runs = [json.loads((DATA/"rc4"/f"chat-{n}.json").read_bytes()) for n in (1,2,4)]
        report = report_parallel.compare(runs)
        self.assertFalse(report["ok"])
        misses = []
        for i, d in enumerate(runs):
            row = report["runs"][i]["groups"]["chat-work4"]
            self.assertEqual(row["failed"], ["chat-work-invoice"]*i)
            self.assertEqual((row["passed"],row["checked"]), (12-i,12))
            self.assertEqual(row["speedup"] is None,i>0)
            for b in d["batches"]:
                self.assertEqual([r["cached"]+r["prompt"] for r in b["rows"]],[4552,4598,4481,4717])
                misses.extend(r["output"] for r in b["rows"] if r["ok"] is False)
        self.assertEqual((len(misses),len(set(misses))),(3,1))
        # Reproduced via --show-failures. Bind the observation to the entire
        # fixture and to all three recorded answers, without executing any
        # candidate source or changing the reference AST grade.
        reference = CASES["invoice"][3]
        alternate = reference.replace("if quantity <= 0 or unit_price <= 0:",
                                      "if not (quantity > 0 and unit_price > 0):")
        self.assertNotEqual(alternate,reference)
        self.assertEqual(misses,[sha256(alternate.encode()).hexdigest()]*3)
        for slots in (2,4):
            repeated = json.loads((DATA/"rc4"/f"chat-{slots}-repeat.json").read_bytes())
            self.assertEqual(repeated["files"],runs[0]["files"])
            self.assertFalse(report_parallel.compare([runs[0],repeated])["ok"])
            replay = [r["output"] for b in repeated["batches"] for r in b["rows"] if not r["ok"]]
            self.assertEqual(replay,misses[:2])
        for quantity in (-2**70,-1,0,1,2**70):
            for price in (-2**70,-1,0,1,2**70):
                self.assertEqual(quantity <= 0 or price <= 0, not (quantity > 0 and price > 0))

    def test_rc4_short_suffix_hits_stop_drifting_but_failures_are_still_scored(self):
        run = json.loads((DATA/"rc4"/"repeat-2.json").read_bytes())
        result = report_parallel.compare([run])["runs"][0]
        self.assertEqual((result["checked"],result["passed"]), (48,41))
        self.assertEqual(result["groups"]["follow"]["failed"],["key2"]*7)
        self.assertEqual(result["warmup_failed"],["key2"])
        for b in run["batches"]:
            if b["group"]=="follow":
                self.assertEqual(min(r["cached"] for r in b["rows"]),9496)
            for r in b["rows"]:
                if r["ok"] is False:
                    self.assertEqual((r["n"],r["stop"],r["stop_marker"],r["first_ms"]), (1,"word","newline",None))

    def test_rc4_rolling_histories_restore_only_exact_system_prefixes(self):
        folder = DATA/"rc4"
        runs = [json.loads((folder/(name+".json")).read_bytes()) for name in ("fold-2-evict", "fold-2", "fold-4")]
        self.assertEqual([r["evict_system"] for r in runs], [True, False, False])
        report = report_parallel.compare(runs)
        self.assertFalse(report["ok"])
        self.assertTrue(report_parallel.compare(runs[1:])["ok"])
        for raw, result, count, ms in zip(runs,report["runs"],(0,2,4),(3465.3,478.3,675.2)):
            self.assertEqual(raw["files"], runs[0]["files"])
            self.assertEqual(raw["runtime"], "1.1.0-rc.4")
            self.assertGreaterEqual(raw["min_free_mib"],256)
            self.assertEqual(result["checks"]["fold_probe"], bool(count))
            f = result["fold"]
            self.assertEqual((f["common"],f["cached"],f["restored"]),(1173*raw["slots"],1170*count,count))
            self.assertEqual(round(f["prompt_ms"],1),ms)
            self.assertEqual(f["changed_max"],41)
        control = runs[0]["fold_probe"]
        control["ok"] = True
        with self.assertRaisesRegex(ValueError, "Fold summary"):
            report_parallel.compare(runs)
        control["ok"] = False
        sample = runs[1]["fold_probe"]["batches"][11]["rows"][1]
        sample["cached"] = 42
        with self.assertRaisesRegex(ValueError, "Invalid fold prefix"):
            report_parallel.compare(runs)
        sample.update(cached=0,request="0"*64)
        with self.assertRaisesRegex(ValueError, "Fold input changed"):
            report_parallel.compare(runs)

    def test_rc4_growth_crosses_sliding_window_and_each_fork_keeps_its_final_token(self):
        folder = DATA/"rc4"
        files = json.loads((folder/"slots-2.json").read_bytes())["files"]
        lengths = [192,384,1024,1536,2047,2048,2049,2210,2816]
        for slots in (2,4):
            d = json.loads((folder/f"growth-{slots}.json").read_bytes())
            self.assertTrue(report_parallel.compare([d])["ok"])
            self.assertEqual((d["files"],d["slots"]),(files,slots))
            batches = d["growth"]["batches"]
            self.assertEqual([b["length"] for b in batches], lengths)
            for previous, b in zip([0]+lengths,batches):
                self.assertEqual(b["expected_cached"],previous)
                self.assertEqual([r["slot"] for r in b["rows"]],list(range(slots)))
                for r in b["rows"]:
                    self.assertTrue(r["ok"])
                    self.assertEqual((r["cached"],r["prompt"],r["n"]),(previous,b["length"]-previous,1))
            forks = d["prefix_probe"]["batches"]
            self.assertEqual(len(forks),2)
            for fork in forks:
                rows = fork["rows"]
                self.assertEqual(sorted(r["slot"] for r in rows),list(range(slots)))
                self.assertEqual(fork["threshold"],min(r["total"] for r in rows)-1)
                self.assertTrue(fork["ok"])
                self.assertEqual(sum(r["cached"]<fork["threshold"] for r in rows),1)
                self.assertTrue(all(0<r["prompt"]==r["total"]-r["cached"] for r in rows))

    def test_rc4_staggered_runs_measure_overlapping_streams_and_same_cold_requests(self):
        folder = DATA/"rc4"
        files = json.loads((folder/"slots-2.json").read_bytes())["files"]
        expected = {
            "2-512": (785, 5059), "2-256": (1335, 9184), "2-128": (1076, 14019),
            "4-512": (880, 6002), "4-256": (1061, 8043), "4-128": (1022, 15174),
            "2-512-b": (866, 5267), "2-256-b": (984, 7080),
            "2-768": (3391, 7047), "2-1024": (4740, 7523),
            "4-768": (3162, 7204), "4-1024": (4470, 7448),
        }
        requests = {}
        outcomes = [0,0,0]
        for name, times in expected.items():
            with self.subTest(name=name):
                d = json.loads((folder/("stagger-"+name+".json")).read_bytes())
                slots, size = map(int, name.split("-")[:2])
                self.assertEqual((d["slots"],d["batch_size"],d["files"]), (slots,size,files))
                self.assertEqual(d.get("ub512_mode",1), 1 if size<=512 else 2)
                bursts = d["staggered"]["batches"]
                self.assertEqual(len(bursts),6)
                for b in bursts:
                    for r in b["rows"]:
                        # The serialized request includes id_slot. The arriving
                        # request moves from slot 1 to slot 3 in the wider run.
                        key = (r["name"],r["slot"])
                        self.assertEqual(r["request"],requests.setdefault(key,r["request"]))
                        self.assertEqual(r["cached"],0)
                        self.assertLessEqual(r["offset_ms"], r["end_ms"])
                    self.assertEqual(b["rows"][-1]["prompt"],2972 if b["follower"]=="prefix0" else 177)
                report = report_parallel.compare([d])
                self.assertTrue(report["ok"])
                result = report["runs"][0]["staggered"]
                for follower, row in result.items():
                    self.assertEqual((row["runs"],row["overlapping"],row["passed"]),(3,3,3))
                    self.assertEqual(row["correct"],row["checked"])
                    self.assertEqual(row["checked"]+row["ungraded"],3*slots)
                    for i, field in enumerate(("passed","correct","ungraded")):
                        outcomes[i] += row[field]
                long = result["prefix0"]
                self.assertEqual((round(long["max_gap_ms"]),round(long["follower_first_ms"])),times)
        self.assertEqual(outcomes,[72,123,81])

    def test_rc4_stream_resume_and_later_gaps_are_separate_observations(self):
        folder = DATA/"rc4"
        files = json.loads((folder/"resident-repeat.json").read_bytes())["files"]
        runs = [json.loads((folder/f"resume-{n}.json").read_bytes()) for n in (2,4)]
        table = report_parallel.compare(runs)
        self.assertTrue(table["ok"])
        expected = {
            (2,"prefix0"): (184.852,768.91,30,4914.51),
            (2,"audio_upload"): (165.067,558.111,20,973.56),
            (4,"prefix0"): (279.384,782.535,109,5629.22),
            (4,"audio_upload"): (283.196,633.58,171,1224.99),
        }
        totals = [0,0,0]
        for n,data,report in zip((2,4),runs,table["runs"],strict=True):
            self.assertEqual((data["files"],data["batch_size"],data["slots"]),(files,512,n))
            old = json.loads((folder/f"stagger-{n}-512.json").read_bytes())
            for then,now in zip(old["staggered"]["batches"],data["staggered"]["batches"],strict=True):
                self.assertEqual([x["request"] for x in then["rows"]],[x["request"] for x in now["rows"]])
                self.assertNotIn("resume_ms",now["rows"][-1])
                self.assertTrue(all(r["cached"]==0 for r in now["rows"]))
                for r in now["rows"][:-1]:
                    self.assertTrue(r["overlap"])
                    self.assertLessEqual(r["resume_ms"],r["max_gap_ms"]+.001)
                    self.assertLessEqual(r["tail_max_ms"],r["max_gap_ms"])
                    self.assertLessEqual(r["tail_stalls"],r["after"]-1)
            for case,result in report["staggered"].items():
                self.assertEqual((result["leaders"],result["tails_with_gaps"]),(3*(n-1),)*2)
                self.assertEqual((result["passed"],result["overlapping"]),(3,3))
                self.assertEqual(result["checked"],result["correct"])
                for i,k in enumerate(("passed","correct","ungraded")):
                    totals[i] += result[k]
                self.assertEqual(tuple(result[k] for k in ("resume_ms","tail_max_ms","tail_stalls",
                                                           "follower_first_ms")),expected[n,case])
        self.assertEqual(totals,[12,21,15])

    def test_rc3_raw_histories_keep_empty_answers_and_distinguish_stop_reasons(self):
        runs = [json.loads((DATA/"rc3"/f"work-{n}.json").read_bytes()) for n in (1,2,4)]
        report = report_parallel.compare(runs)
        self.assertEqual([r["passed"] for r in report["runs"]], [9, 5, 6])
        empty = []
        for run in runs:
            for b in run["batches"]:
                self.assertEqual([r["cached"]+r["prompt"] for r in b["rows"]], [4377,4423,4303,4539])
                if b["repeat"]>=0:
                    empty.extend(r for r in b["rows"] if r["first_ms"] is None)
        self.assertEqual(sum(r["stop_marker"]=="newline" for r in empty), 14)
        self.assertEqual([r["name"] for r in empty if r["stop"]=="eos"], ["work-market"])
        self.assertEqual(len(empty), 15)
        self.assertTrue(all(r["ok"] is False and r["n"]==1 for r in empty))

    def test_rc3_repeated_suffix_baseline(self):
        run = json.loads((DATA/"rc3"/"repeat-2.json").read_bytes())
        batches = run["batches"]
        self.assertEqual(len(batches), 26)
        hits = [min(row["cached"] for row in b["rows"]) for b in batches if b["group"]=="follow"]
        self.assertEqual(hits[:2]+hits[-1:], [9496,9495,9473])
        failures = [name for b in batches if b["repeat"]>=0 for name in b["failed"]]
        self.assertEqual(failures, ["key2"]*6)

    def test_paired_reports(self):
        expected = {
            "rc1": ([72, 69, 71], [["key2"], ["key2"], []], [17.114, 13.677, 11.065]),
            "rc2": ([72, 71, 72], [[], [], ["audio_upload"]], [16.203, 12.946, 10.597]),
            "rc3": ([72, 70, 70], [[], [], ["key2"]], [16.306, 13.294, 10.066]),
            "rc4": ([72, 71, 72], [[], ["key2"], []], [17.222, 13.001, 11.563]),
        }
        for label, (passed, warm, four) in expected.items():
            with self.subTest(label=label):
                runs = [json.loads((DATA/label/f"slots-{n}.json").read_text(encoding="utf8")) for n in (1,2,4)]
                if label != "rc1":
                    self.assertEqual(runs[0]["files"], runs[1]["files"])
                self.assertEqual(runs[1]["files"], runs[2]["files"])
                report = report_parallel.compare(runs)
                self.assertEqual(report["target"], "spellbreak")
                self.assertEqual(report["total_ctx"], 131072)
                for i, run in enumerate(report["runs"]):
                    self.assertEqual(run["slots"], 2**i)
                    self.assertEqual(run["repeats"], 3)
                    self.assertEqual(run["warmup_failed"], warm[i])
                    self.assertGreaterEqual(run["min_free_mib"], 256)
                    groups = run["groups"]
                    self.assertEqual(list(groups), ORDER)
                    self.assertEqual(sum(row["passed"] for row in groups.values()), passed[i])
                    self.assertEqual(sum(row["checked"] for row in groups.values()), 72)
                    self.assertEqual(sum(row["ungraded"] for row in groups.values()), 18)
                    self.assertEqual(round(groups["four"]["wall_s"],3), four[i])
                    if label=="rc4":
                        self.assertEqual(run["runtime"],"1.1.0-rc.4")
                        self.assertEqual(groups["four"]["speedup"] is None,i==1)
                        self.assertEqual(groups["four"]["failed"],["audio_upload"] if i==1 else [])
                        self.assertEqual(groups["follow"]["passed"],6)
                    batches = runs[i]["batches"]
                    self.assertEqual([(b["repeat"],b["group"]) for b in batches],
                                     [(repeat,name) for repeat in (-1,0,1,2) for name in ORDER])
                    for b in batches:
                        self.assertEqual([r["name"] for r in b["rows"]], list(GROUPS[b["group"]]))
                        self.assertAlmostEqual(max(r["end_ms"] for r in b["rows"])/1000,b["wall_s"],places=5)
                        for r in b["rows"]:
                            for field in ("request","output"):
                                self.assertRegex(r[field],r"^[0-9a-f]{64}$")
                            self.assertLessEqual(r["accepted"], r["proposed"])
                            self.assertGreater(r["n"],0)


if __name__ == "__main__":
    unittest.main()
