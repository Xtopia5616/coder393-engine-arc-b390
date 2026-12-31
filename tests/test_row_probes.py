"""Recompute archived B390 trials while keeping probes distinct from the installed engine."""
from hashlib import sha256
import json
from pathlib import Path
import unittest

from scripts import report_parallel, resident
from scripts.concurrency import CASES
from scripts.workloads import correct


BASE = Path(__file__).resolve().parents[1] / "benchmarks" / "b390-parallel"
FOLDER = BASE / "row-probes"


def read(folder, name):
    return json.loads((folder/(name+".json")).read_bytes())


class RowProbeTests(unittest.TestCase):
    def test_fixed_tokens_and_independent_generated_continuations(self):
        normal = read(BASE/"rc4","resident-repeat")
        data = [normal,read(FOLDER,"resident-a"),read(FOLDER,"resident-b")]
        stats = resident.compare(data)
        repeated = resident.compare([read(BASE/"rc4","resident-normal"),normal])[1]
        def counts(row):
            return tuple(row[k] for k in ("same_initial","same_top6","same_token","same_output"))
        self.assertEqual(counts(repeated),(4,60,60,5))
        self.assertEqual(list(map(counts,stats)),[(4,60,60,24),(0,0,54,3),(2,30,59,5)])
        self.assertEqual([tuple(round(r["median_ms"][k]) for k in ("initial","single","all")) for r in stats],
                         [(16418,2526,7141),(12190,3072,7541),(14799,3046,7036)])

    def test_all_components_except_llama_are_the_same_as_the_reference(self):
        older = read(BASE/"rc4", "resident-normal")
        ref = read(BASE/"rc4", "resident-repeat")
        self.assertEqual((len(older["files"]), len(ref["files"])), (3,9))
        self.assertLessEqual(older["files"].items(), ref["files"].items())
        self.assertEqual(ref["runtime"], "1.1.0-rc.4")
        cores = {"normal":ref["files"]["llama.dll"]}
        for path in FOLDER.glob("*.json"):
            with self.subTest(run=path.name):
                data = read(FOLDER, path.stem)
                key = path.stem.rsplit("-",1)[-1]
                self.assertIn(key, ("normal","a","b"))
                suffix = "" if key=="normal" else "+probe.hybrid."+key
                self.assertEqual(data["runtime"], ref["runtime"]+suffix)
                self.assertTrue(data["complete"])
                self.assertEqual(data["target"], "spellbreak")
                self.assertEqual(data["ctx"] * data["slots"], 131072)
                self.assertGreaterEqual(data["min_free_mib"], 256)
                core = cores.setdefault(key, data["files"]["llama.dll"])
                self.assertEqual(data["files"], {**ref["files"],"llama.dll":core})
                if "layout" in data:
                    self.assertEqual(data["layout"], "rows")
                else:
                    self.assertEqual(data["dense"], key=="normal")
                    self.assertTrue(data["unified"] and data["share"])
        self.assertEqual(len(set(cores.values())), 3)
        for name in "ab":
            patch = (FOLDER/(name+".patch")).read_text(encoding="utf-8")
            self.assertEqual(patch.count("diff --git "),1)
            self.assertIn("+++ b/src/llama-kv-cache.cpp",patch)

    def test_warm_mixed_clients_preserve_each_failed_score(self):
        labels = ["mix-2-normal","mix-2-a","mix-4-normal","mix-4-a"]
        data = [read(FOLDER,name) for name in labels]
        report = report_parallel.compare(data)
        self.assertFalse(report["ok"])
        self.assertEqual([d["slots"] for d in data],[2,2,4,4])
        for row,ok,warm,wall,cache in zip(report["runs"], [51,53,53,54], [0,0,1,1],
                [23.967,23.827,17.945,20.766], [18318,18325,18314,18314], strict=True):
            self.assertEqual((row["passed"],row["checked"],row["repeats"]),(ok,54,3))
            self.assertEqual(row["warmup_failed"],["chat-work-invoice"]*warm)
            main = row["groups"]["chat-work4"]
            self.assertEqual((main["clients"],main["checked"]),(4,12))
            self.assertEqual(main["failed"], ["chat-work-invoice"]*(54-ok))
            self.assertEqual((round(main["wall_s"],3),main["cached"]),(wall,cache))

    def test_cold_work_has_zero_reuse_and_same_four_inputs_in_all_repeats(self):
        data = [read(FOLDER,name) for name in ("cold-normal","cold-b")]
        report = report_parallel.compare(data)
        self.assertFalse(report["ok"])
        inputs = {}
        for trial,row,ok,wall,last in zip(data,report["runs"],[9,10],[81.983,86.769],[75658,82874],strict=True):
            self.assertEqual([b["repeat"] for b in trial["batches"]],[0,1,2])
            for b in trial["batches"]:
                self.assertEqual([r["prompt"] for r in b["rows"]],[8648,8694,8577,9069])
                for r in b["rows"]:
                    self.assertEqual(r["request"],inputs.setdefault(r["name"],r["request"]))
                    self.assertEqual((r["cached"],r["stop"]),(0,"stop"))
            group = row["groups"]["chat-cold4"]
            self.assertEqual((group["passed"],group["checked"]),(ok,12))
            self.assertEqual(group["failed"],["chat-cold-invoice"]*(12-ok))
            self.assertEqual((round(group["wall_s"],3),round(group["last_first_ms"])),(wall,last))
            self.assertIsNone(group["speedup"])
        self.assertEqual(len(inputs),4)

    def test_invoice_differences_are_confined_to_one_guard_including_warmup(self):
        reference = CASES["invoice"][3]
        expected = "if quantity <= 0 or unit_price <= 0:"
        self.assertEqual(reference.count(expected),1)
        alternatives = ["if not (quantity > 0 and unit_price > 0):",
                        "if not quantity > 0 or not unit_price > 0:"]
        hashes = []
        for guard in alternatives:
            candidate = reference.replace(expected,guard)
            self.assertFalse(correct("invoice",candidate,reference))
            hashes.append(sha256(candidate.encode()).hexdigest())
        seen = []
        for path in FOLDER.glob("*.json"):
            for b in read(FOLDER,path.stem).get("batches",[]):
                for r in b["rows"]:
                    if r["ok"] is False:
                        self.assertIn(r["name"], ["chat-work-invoice","chat-cold-invoice"])
                        self.assertIn(r["output"],hashes)
                        seen.append(r["output"])
        self.assertEqual([seen.count(h) for h in hashes],[11,1])


if __name__=="__main__":
    unittest.main()
