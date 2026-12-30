"""Offline checks for multi-slot launch, managed lifetime, and concurrency measurement."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import signal
import sys
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

from launcher import run, ram_guard
from scripts import concurrency as bench
from scripts import compare, probe_slots, report_parallel, disk_reuse


class ParallelProfileTests(unittest.TestCase):
    def test_disk_reuse_needs_evidence_of_second_process_hits(self):
        def batch(cached):
            return dict(failed=[], rows=[dict(name="key"+str(i), request=str(i), output=str(i),
                        cached=n, prompt=9500-n) for i, n in enumerate(cached)])
        a, b = batch([0, 9498]), batch([9498, 9498])
        disk_reuse.validate(a, b, 1)
        for cold, warm, loads in [(a, b, 0), (b, b, 1), (a, a, 1), (a, batch([9498, 3000]), 1)]:
            with self.assertRaises((ValueError, RuntimeError)):
                disk_reuse.validate(cold, warm, loads)

    def test_cache_probe_rejects_prefill_and_wrong_outputs(self):
        data = {"cached": 10, "prompt": 250}
        def burst(_base, group, repeat, *, reverse):
            self.assertEqual(reverse, repeat == 0)
            measured = repeat >= 0 and group == "prefix4"
            row = data.copy() if measured else {"cached": 0 if repeat < 0 else 10, "prompt": 42}
            return dict(group=group, repeat=repeat, rows=[dict(name=group, **row)], failed=[])
        with patch.object(bench, "burst", burst):
            self.assertTrue(bench.hot_cache("test")["ok"])
            data["prompt"] = 513
            self.assertEqual(bench.hot_cache("test")["misses"], ["prefix4"] * 2)
            data.update(cached=0, prompt=80)
            self.assertFalse(bench.hot_cache("test")["ok"])
        with patch.object(bench, "burst", return_value=dict(group="short", repeat=0, rows=[], failed=["x"])):
            self.assertFalse(bench.hot_cache("test")["ok"])

    def test_budget_is_total_not_per_request(self):
        for slots in run.SLOTS:
            for context in run.CONTEXTS:
                with self.subTest(slots=slots, context=context):
                    cmd, env = run.command(slots=slots, context=context, spellbreak=True)
                    self.assertEqual(cmd[cmd.index("-np")+1], str(slots))
                    self.assertEqual(cmd[cmd.index("-c")+1], str(context))
                    self.assertEqual(cmd[cmd.index("-m")+1], str(run.SPELLBREAK))
                    self.assertNotIn("--lora", cmd)
                    if slots > 1:
                        self.assertIn("--kv-unified", cmd)
                        self.assertEqual(int(cmd[cmd.index("--kv-unified-per-slot")+1])*slots, context)
                        self.assertEqual(env["CODER_B390_PARALLEL"], str(slots))
                        self.assertEqual(env["CODER_B390_SHARE"], "1")
                        self.assertEqual(env["LLAMA_KV_ROWS_DISABLE"], "1")
                    else:
                        self.assertNotIn("--kv-unified", cmd)
                        self.assertNotIn("CODER_B390_PARALLEL", env)
                        self.assertNotIn("LLAMA_KV_ROWS_DISABLE", env)

    def test_slots_isolate_caches_profiles_and_external_overrides(self):
        outside = {"CODER_B390_PARALLEL": "8", "CODER_B390_PAR_CAP": "1", "LLAMA_KV_ROWS_DISABLE": "1"}
        caches = set()
        with patch.dict(os.environ, outside):
            for slots in run.SLOTS:
                cmd, env = run.command(slots=slots, disk_cache="tmp-cache")
                self.assertNotIn("CODER_B390_PAR_CAP", env)
                self.assertNotEqual(env.get("CODER_B390_PARALLEL"), "8")
                caches.add(cmd[cmd.index("--cache-disk")+1])
        self.assertEqual(len(caches), 3)

    def test_disk_cache_is_created_at_launch_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "batch"
            cmd, _ = run.command(slots=2, disk_cache=cache)
            run.prepare_cache(run.command(slots=2)[0])
            self.assertFalse(cache.exists())
            run.prepare_cache(cmd)
            run.prepare_cache(cmd)
            self.assertTrue((cache / "slots-2-ctx-131072").is_dir())

    def test_unsupported_slots_and_efforts(self):
        for n in (-1, 0, 3, 5, 8, True, 2.0):
            with self.assertRaises(ValueError):
                run.command(slots=n)
        with self.assertRaises(ValueError):
            run.command(reasoning_effort="other")
        for effort in run.EFFORTS:
            cmd, _ = run.command(reasoning_effort=effort)
            self.assertEqual(cmd[cmd.index("--reasoning-effort")+1], effort)

    def test_side_by_side_and_legacy_binary_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            alt = Path(tmp)/"side"/"llama-server.exe"
            alt.parent.mkdir()
            with patch.object(run, "PARALLEL_SERVER", alt):
                self.assertEqual(Path(run.command(slots=2)[0][0]), run.SERVER)
                alt.write_bytes(b"test")
                cmd, _ = run.command(slots=2)
                self.assertEqual(Path(cmd[0]), alt)
                self.assertEqual(Path(run.command(slots=1)[0][0]), run.SERVER)
                with self.assertRaisesRegex(ValueError, "multi-slot"):
                    run.validate_parallel(cmd)
                for name in ("llama-server-impl.dll", "llama-common.dll", "ggml-vulkan.dll"):
                    alt.with_name(name).write_bytes(b"CODER_B390_PARALLEL CODER_B390_SHARE")
                run.validate_parallel(cmd)

    def test_managed_preset_alias_is_stable_without_changing_daily_aliases(self):
        for flags, expected in ((["--managed"], "Coder393-Original"),
                                (["--managed", "--spellbreak"], "Coder393-Spellbreak"),
                                (["--managed", "--model", "other.gguf"], None), ([], None)):
            with self.subTest(flags=flags), redirect_stdout(io.StringIO()) as out:
                self.assertEqual(run.main(["--dry-run", *flags]), 0)
                options = out.getvalue().splitlines()[1]
                if expected:
                    self.assertIn("--alias " + expected, options)
                    self.assertEqual(options.count("--alias"), 1)
                else:
                    self.assertNotIn("--alias", options)

    def test_managed_eof_follows_the_normal_shutdown_path(self):
        stop = threading.Event()
        run.stop_on_pipe_close(io.BytesIO(b"owner"), stop)
        self.assertTrue(stop.is_set())
        proc = Mock()
        proc.poll.return_value = None
        proc.wait.return_value = 0
        sample = Mock(return_value=.2)
        with patch.object(signal,"CTRL_BREAK_EVENT",1,create=True), redirect_stdout(io.StringIO()):
            self.assertEqual(run.wait_for_server(proc, sample, stop),0)
        proc.send_signal.assert_called_once_with(1)
        self.assertGreaterEqual(sample.call_count, 2)

    @unittest.skipUnless(sys.platform=="win32", "Windows RAM monitor")
    def test_live_ram_minimum(self):
        stats = {}
        with ram_guard.monitor(stats=stats) as sample:
            sample()
            first = stats["min_free_mib"]
            sample()
            self.assertGreaterEqual(stats["min_free_mib"],ram_guard.STOP_MIB)
            self.assertLessEqual(stats["min_free_mib"],first)


class ConcurrentMeasurementTests(unittest.TestCase):
    def test_probe_rejects_overrun_lost_affinity_and_truncation(self):
        payload = {"id_slot":1,"n_predict":3}
        timings = dict(predicted_n=3,cache_n=0,prompt_n=8,draft_n=2,draft_n_accepted=1)
        reply = {"id_slot":1,"timings":timings,"content":"ok","stop_type":"limit"}
        self.assertEqual(probe_slots.validate([payload],[reply])[0]["n"],3)
        for changes in [{"id_slot":0},{"truncated":True},{"timings":dict(timings,predicted_n=4)},
                        {"timings":dict(timings,draft_n_accepted=3)}]:
            with self.assertRaises(ValueError):
                probe_slots.validate([payload],[dict(reply,**changes)])
        with self.assertRaises(ValueError):
            probe_slots.validate([payload],[])

    @unittest.skipUnless(sys.platform=="win32", "Windows named service gate")
    def test_named_gate_excludes_a_second_launcher_even_on_another_port(self):
        with patch.object(run.subprocess, "check_output", return_value=b""):
            # An actual local service may hold the product mutex during live benchmarks.
            with tempfile.TemporaryDirectory() as tmp:
                gate = "Local\\Coder393-test-" + Path(tmp).name
                with patch.object(run,"SERVER_GATE",gate):
                    with run.exclusive_server():
                        with self.assertRaisesRegex(OSError,"already"):
                            with run.exclusive_server():
                                self.fail("a second launcher acquired the gate")
                    with run.exclusive_server():
                        pass
                    with patch.object(run.subprocess,"check_output",return_value=b"llama-server.exe"):
                        with self.assertRaisesRegex(OSError,"existing"):
                            with run.exclusive_server():
                                self.fail("an external model process was ignored")

    @staticmethod
    def example(slots=1):
        rows = [dict(name="a",request="hash1",ok=True,cached=10,n=3),
                dict(name="b",request="hash2",ok=None,cached=0,n=7)]
        batches = [dict(repeat=i-1,group="pair",wall_s=t/slots,sum_tps=10*slots/t,
                        rows=rows,failed=[],last_first_ms=100*t) for i,t in enumerate([500,7,3,6])]
        return dict(target="original",complete=True,total_ctx=131072,ctx=131072//slots,slots=slots,batches=batches)

    def test_report_counts_graded_responses_and_excludes_warmup(self):
        a, b = self.example(1), self.example(2)
        summary = report_parallel.compare([a,b])["runs"][1]["groups"]["pair"]
        self.assertEqual(summary["speedup"], 2)
        self.assertEqual(summary["passed"], 3)
        self.assertEqual(summary["ungraded"], 3)
        self.assertEqual(summary["last_first_ms"], 600)
        self.assertEqual(summary["wall_s"], 3)

    def test_report_rejects_unpaired_and_unfinished_runs(self):
        a, b = self.example(1), self.example(4)
        b["batches"][0]["rows"][1]["request"] = "changed"
        with self.assertRaisesRegex(ValueError, "requests"):
            report_parallel.compare([a,b])
        b["complete"] = False
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            report_parallel.compare([a,b])

    def test_measurement_uses_the_exact_launcher_profile_by_default(self):
        for slots in run.SLOTS:
            args = bench.parser().parse_args(["--out", "unused", "--slots", str(slots)])
            self.assertEqual(bench.params(args, 8765), run.command(port=8765, slots=slots, spellbreak=True))
            self.assertEqual(args.dense, slots > 1)
            self.assertEqual(args.share, slots > 1)
            self.assertEqual(args.unified, slots > 1)

    def test_private_runtime_version_and_comparison_switches(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp)/"llama-server.exe"
            self.assertEqual(run.runtime_version(exe), run.version())
            exe.with_name("VERSION").write_text("1.0.2\n")
            self.assertEqual(run.runtime_version(exe), "1.0.2")
        base = ["--out", "unused", "--slots", "2"]
        args = bench.parser().parse_args(base+["--fixed","4"])
        cmd, env = bench.params(args, 8765)
        self.assertNotIn("--kv-unified", cmd)
        self.assertNotIn("CODER_B390_PARALLEL", env)
        self.assertNotIn("CODER_B390_SHARE", env)
        self.assertEqual(cmd[cmd.index("--spec-draft-n-max")+1],"4")
        with self.assertRaisesRegex(ValueError, "sharing"):
            bench.params(bench.parser().parse_args(base+["--no-share","--cancel-test"]), 8765)

    def test_empty_stop_is_a_failure_not_a_fast_success(self):
        case = bench.CASES["ticket0"]
        data = dict(stop=True,stop_type="word",timings=dict(
            predicted_n=1,prompt_n=100,cache_n=0,prompt_ms=74,predicted_ms=0))
        client = Mock()
        client.open.side_effect = lambda *a,**kw: io.BytesIO(("data: "+json.dumps(data)+"\n").encode())
        row = compare.measure(client,"http://127.0.0.1:8093",case,allow_empty=True)
        self.assertFalse(row["ok"])
        self.assertIsNone(row["first_ms"])
        with self.assertRaises(ValueError):
            compare.measure(client,"http://127.0.0.1:8093",case)

    def test_isolation_fixtures_have_independent_answers(self):
        answers = [bench.CASES[k][3] for k in bench.GROUPS["isolate4"]]
        self.assertEqual(len(set(answers)),4)
        for name in bench.GROUPS["isolate4"]:
            case = bench.CASES[name]
            self.assertTrue(all((code in case[2]) == (code==case[3]) for code in answers))
