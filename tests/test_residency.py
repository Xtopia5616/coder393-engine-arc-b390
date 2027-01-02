"""Reproduce the slot experiment offline, including the two interrupted batches."""
import contextlib
import io
import json
from pathlib import Path
import runpy
import unittest
from unittest.mock import patch


HERE = Path(__file__).resolve().parents[1] / "benchmarks/b390-parallel/residency"
probe = runpy.run_path(str(HERE/"probe.py"))
verify = runpy.run_path(str(HERE/"verify.py"))


def read(name="samples"):
    return json.loads((HERE/f"{name}.json").read_bytes())


class SlotExperiment(unittest.TestCase):
    def test_slot_settings(self):
        for slots in (2, 4):
            for batch, checkpoints, extra in ((512, 6, []), (256, 4, ["--keep-idle"])):
                args = probe["options"](["--server", __file__, "--slots", str(slots), "--check",
                                         "--checkpoints", str(checkpoints), "--batch", str(batch), *extra])
                cmd, env = probe["command"](args, 8093)
                settings = {"-b": batch, "-ub": batch, "--port": 8093, "-np": slots, "-c": 65536,
                            "--kv-unified-per-slot": 65536//slots, "--ctx-checkpoints": checkpoints,
                            "--cache-ram": 256, "--host": "127.0.0.1", "--alias": "Coder393-Spellbreak"}
                for key, value in settings.items():
                    self.assertEqual(cmd[cmd.index(key)+1], str(value))
                self.assertEqual(env["CODER_B390_PARALLEL"], str(slots))
                self.assertEqual("--no-cache-idle-slots" in cmd, bool(extra))
                self.assertNotIn("--cache-disk", cmd)

    def test_serving_uses_guarded_launcher_and_does_not_write_reports(self):
        run = probe["run"]
        args = ["--server", __file__, "--keep-idle", "--checkpoints", "4"]
        with (patch.object(run, "validate_files") as files, patch.object(run, "validate_parallel"),
              patch.object(run, "run_service", return_value=12) as serve,
              patch.dict(probe["main"].__globals__, check_idle=lambda: None),
              contextlib.redirect_stdout(io.StringIO())):
            self.assertEqual(probe["main"]([*args, "--check"]), 0)
            serve.assert_not_called()
            self.assertEqual(probe["main"]([*args, "--serve"]), 12)
            self.assertTrue(files.call_args.kwargs["full"])
            serve.assert_called_once()
            self.assertIn("--no-cache-idle-slots", serve.call_args.args[0])

    def test_do_not_confuse_measurement_with_serving(self):
        for tail in ([], ["--workload", "fixed"], ["--serve", "--out", "x"],
                     ["--workload", "rotation", "--serve", "--out", "x"], ["--serve", "--batch", "500"]):
            with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
                probe["options"](["--server", __file__, *tail])

    def test_generated_inputs_and_revisits(self):
        def history(_, n, i):
            return [10+i]*(n+11*i)

        def suffixes(_, slots, kind):
            return [list(range(5000+j, 7000+j)) for j in range(slots)]

        for slots in (2, 4):
            for name in ("fixed", "rotation"):
                with (patch.object(probe["resident"], "history", history),
                      patch.dict(probe[name].__globals__, suffixes=suffixes)):
                    rows = list(probe[name](None, slots))
                for (phase, block), (label, n) in zip(rows, verify[name.upper()], strict=True):
                    self.assertEqual(phase, label)
                    self.assertEqual([len(q) for q in block], [n+11*i for i in range(slots)])
                inputs = [block[0] for _, block in rows]
                if name == "fixed":
                    self.assertEqual(inputs[:3], inputs[10:])
                    self.assertEqual(inputs[5], inputs[9])
                    self.assertEqual(inputs[5][:-128], inputs[6][:-128])
                    self.assertNotEqual(inputs[5][-128:], inputs[6][-128:])
                else:
                    self.assertNotEqual(inputs[0][0], inputs[1][0])
                    self.assertEqual(inputs[0][1:], inputs[1][1:])
                    self.assertEqual(inputs[8], inputs[12])

    def test_complete_and_partial_measurements(self):
        summary = verify["compare"](read())
        self.assertEqual([k for k, r in summary.items() if not r["complete"]], ["k2b", "rotu4"])
        self.assertEqual((len(summary), sum(r["requests"] for r in summary.values())), (25, 1064))
        self.assertEqual([summary[k]["prompt"] for k in ("6a", "k4a", "d6", "dk4")],
                         [22589, 13090, 6503, 6503])
        self.assertEqual([summary[k]["same"] for k in ("6b", "k4a", "drot4")], [45, 48, 26])

    def test_bad_comparisons(self):
        for field, value in (("files", {}), ("complete", False), ("batchTokens", 1), ("min_free_mib", 255)):
            data = read()
            data["6a"][field] = value
            with self.assertRaises(ValueError):
                verify["compare"](data)
        for field, value in (("input", "a"*64), ("prompt", 0), ("slot", 1), ("n", 7)):
            data = read()
            data["k4a"]["cases"][6]["rows"][0][field] = value
            with self.assertRaises(ValueError):
                verify["compare"](data)
        bad = read()
        bad["k2b"]["min_free_mib"] = 256
        with self.assertRaises(ValueError):
            verify["compare"](bad)
        with self.assertRaises(ValueError):
            verify["compare"]({"trial": read()["k4a"]})

    def test_saved_projects(self):
        summary = verify["projects"](read("projects"))
        self.assertEqual(summary["two"]["stops"], [226])
        self.assertEqual(summary["four"], dict(completed=[1, 1, 3, 4], stops=[231, 210, 251], calls=[2, 4, 2, 6]))

    def test_lost_completion_or_external_failure(self):
        for key in ("edits", "marker", "appended", "extra"):
            records = read("projects")
            end = records["four"][-1]
            if key == "marker":
                end["projects"][-1]["marker"]["code"] = 1
            elif key == "extra":
                end["projects"][0]["extra"]["refunds"] = False
            elif key == "appended":
                end["rows"][-1]["appended"] = []
            else:
                end["rows"][0]["edits"] += 1
            with self.assertRaises(ValueError):
                verify["projects"](records)


if __name__ == "__main__":
    unittest.main()
