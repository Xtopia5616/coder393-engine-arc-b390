"""Exercise GPU accounting without requiring an adapter or starting the server."""
import json
import threading
import unittest
from unittest.mock import patch

from scripts import gpu_memory
from scripts.concurrency import parser


class Output:
    def __init__(self, first):
        self.line = first
        self.done = threading.Event()

    def __iter__(self):
        yield self.line
        self.done.wait(10)


class Counters:
    def __init__(self, line):
        self.stdout = Output(line)

    def poll(self):
        return 0 if self.stdout.done.is_set() else None

    def terminate(self):
        self.stdout.done.set()

    def wait(self, timeout):
        assert self.stdout.done.wait(timeout)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass


class ProcessSampleTests(unittest.TestCase):
    def test_independent_peaks_and_no_handles_or_names(self):
        report = {}
        for s in (b"40 0 50\n", b"60 2 73\n", b"39 5 60\n"):
            gpu_memory.accumulate(report, s)
        self.assertEqual(json.loads(json.dumps(report)),dict(samples=3,interval_s=1,
            first=dict(shared_bytes=40,dedicated_bytes=0,committed_bytes=50),
            peak=dict(shared_bytes=60,dedicated_bytes=5,committed_bytes=73)))

    def test_reject_broken_lines_without_changing_record(self):
        report = {}
        for s in (b"", b"9 -1 8", b"1 1", b"0 0 0", b"0.1 0 8", b"1 2 3 4", b"warning"):
            with self.assertRaises(ValueError):
                gpu_memory.accumulate(report,s)
        self.assertFalse(report)

    def test_opt_in_and_cleanup_even_after_errors(self):
        cli = parser()
        self.assertFalse(cli.parse_args(["--out","x"]).gpu_memory)
        self.assertTrue(cli.parse_args(["--out","x","--gpu-memory"]).gpu_memory)
        for line,message in ((b"30 0 30","inner"),(b"bad","Unable to sample")):
            process = Counters(line)
            report = {}
            with (patch.object(gpu_memory.subprocess,"CREATE_NO_WINDOW",0,create=True),
                  patch.object(gpu_memory.subprocess,"Popen",return_value=process) as spawn):
                with self.assertRaisesRegex(RuntimeError,message):
                    with gpu_memory.observe(512,report):
                        self.assertEqual(report["samples"],1)
                        raise RuntimeError("inner")
                self.assertTrue(process.stdout.done.is_set())
                argv = spawn.call_args[0][0]
                self.assertEqual(argv[-2:],["-ServerId","512"])
                self.assertTrue(argv[-3].endswith("gpu_memory.ps1"))

    def test_success_and_early_exit(self):
        for early in (False,True):
            process = Counters(b"70 5 80")
            report = {}
            with (patch.object(gpu_memory.subprocess,"CREATE_NO_WINDOW",0,create=True),
                  patch.object(gpu_memory.subprocess,"Popen",return_value=process)):
                if early:
                    with self.assertRaisesRegex(RuntimeError,"exited early"):
                        with gpu_memory.observe(123,report):
                            process.terminate()
                else:
                    with gpu_memory.observe(123,report):
                        self.assertIsNone(process.poll())
            self.assertEqual(report["peak"]["committed_bytes"],80)
            self.assertTrue(process.stdout.done.is_set())
