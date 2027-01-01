"""Guard the measurement wrapper, including interrupted and rejected runs."""
from argparse import Namespace
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts import probe_run as bench


class ProbeRun(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.out = Path(root.name)/"独立运行"
        self.args = Namespace(server=None, off=True, slots=4, out=self.out)
        self.env = {}
        self.ran = False
        self.ended = False
        patches = ExitStack()
        self.addCleanup(patches.close)
        with_sub = {
            "check_idle": None,
            "binary_id": {},
            "run.command": (["server"], self.env),
            "run.runtime_version": "test",
            "run.validate_files": None,
            "run.validate_parallel": None,
        }
        for path, result in with_sub.items():
            obj, key = (bench.run, path.split(".")[1]) if "." in path else (bench, path)
            patches.enter_context(patch.object(obj, key, return_value=result))
        patches.enter_context(patch.object(bench, "service", self.child))

    @contextmanager
    def child(self, cmd, env, log, data):
        self.ran = True
        self.assertEqual(env["CODER_B390_NO_SHORT_TURNS"], "1")
        self.assertFalse(self.snapshot()["complete"])
        self.assertTrue(data["off"])
        log.write_text("end", encoding="utf8")
        try:
            yield None, "test-server"
        finally:
            self.ended = True

    def snapshot(self):
        return json.loads((self.out/"run.json").read_bytes())

    def exercise(self, base, data, save):
        self.assertEqual(base, "test-server")
        data["cases"].append(1)
        save()
        self.assertEqual(self.snapshot()["cases"], [1])

    def finish(self, log, data):
        self.assertTrue(self.ended)
        self.assertEqual(log, "end")
        self.assertFalse(data["complete"])
        data["summary"] = len(data["cases"])
        return data["summary"]

    def run_trial(self, exercise, finish):
        with patch("builtins.print"):
            return bench.measure(self.args, "no_short_turns", exercise, finish, off=True)

    def test_publish_only_after_shutdown_and_checks(self):
        result = self.run_trial(self.exercise, self.finish)
        self.assertTrue(self.ended)
        self.assertEqual(result, self.snapshot())
        self.assertTrue(result["complete"])
        self.assertEqual(result["summary"], 1)

    def test_save_on_interrupt(self):
        def interrupted(base, data, save):
            self.exercise(base, data, save)
            data["cases"].append(2)
            raise KeyboardInterrupt

        with self.assertRaises(KeyboardInterrupt):
            self.run_trial(interrupted, self.finish)
        self.assertTrue(self.ended)
        self.assertFalse(self.snapshot()["complete"])
        self.assertEqual(self.snapshot()["cases"], [1, 2])

    def test_preserve_failure(self):
        def reject(log, data):
            self.finish(log, data)
            raise ValueError("rejected")

        with self.assertRaisesRegex(ValueError, "rejected"):
            self.run_trial(self.exercise, reject)
        self.assertTrue(self.ended)
        self.assertFalse(self.snapshot()["complete"])
        self.assertEqual(self.snapshot()["summary"], 1)

    def test_previous_run_survives(self):
        self.out.mkdir()
        (self.out/"run.json").write_bytes(b"original")
        with self.assertRaises(FileExistsError):
            self.run_trial(self.exercise, self.finish)
        self.assertFalse(self.ran)
        self.assertEqual((self.out/"run.json").read_bytes(), b"original")
