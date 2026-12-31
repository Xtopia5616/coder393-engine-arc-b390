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
from scripts import compare, probe_slots, report_parallel, disk_reuse, peer_isolation


class PeerTest(unittest.TestCase):
    def test_folded_chat_restores_system_only_while_its_actual_prefix_matches(self):
        def route(base, path, req):
            if path == "/apply-template":
                return {"prompt": "".join(m["content"] for m in req["messages"])}
            self.assertEqual(path, "/tokenize")
            return {"tokens": list(req["content"].encode())}

        def simulate(mode):
            def reply(base, requests, path):
                self.assertEqual(path, "/v1/chat/completions")
                rows = []
                for i, req in enumerate(requests):
                    first, user = (m["content"] for m in req["messages"])
                    self.assertEqual(req["id_slot"], i)
                    length = len((first + user).encode())
                    keep = user.startswith("Archived") and (mode == "stale" or first.startswith("project-"))
                    hit = len(first.encode()) if keep and mode != "miss" else 0
                    rows.append({"timings": {"cache_n": hit, "prompt_n": length-hit, "predicted_n": 1,
                                              "prompt_ms": 123}})
                return rows
            with patch.object(probe_slots, "post", route), patch.object(probe_slots, "together", reply):
                return probe_slots.fold_probe("mock", 2)
        result = simulate("ok")
        self.assertTrue(result["ok"])
        self.assertEqual(len(result["batches"]), 12)
        self.assertFalse(simulate("miss")["ok"])
        with self.assertRaisesRegex(ValueError, "mismatched"):
            simulate("stale")

    def test_concurrent_history_preserves_short_goals_and_caches_independent_inputs(self):
        self.assertEqual(bench.GROUPS["work2"], bench.GROUPS["work4"][:2])
        roots = set()
        for name, original in zip(bench.GROUPS["work4"], bench.GROUPS["four"]):
            item, short = bench.CASES[name], bench.CASES[original]
            self.assertEqual(name, "work-"+original)
            self.assertTrue(item[2].endswith(short[2]))
            self.assertEqual(item[3:], short[3:])
            self.assertEqual(item[2].count("  PASS  "), 256)
            self.assertTrue(json.loads(compare.payload_for(item))["cache_prompt"])
            self.assertFalse(json.loads(compare.payload_for(short))["cache_prompt"])
            roots.add(item[2].split(" ")[0])
        self.assertEqual(len(roots), 4)

    def test_growth_probe_catches_recomputation_of_independent_histories(self):
        def tokenize(base, path, body):
            return dict(tokens=[int(body["content"][0]), 42])
        def simulate(fail):
            previous = 0
            def reply(base, requests):
                nonlocal previous
                length = len(requests[0]["prompt"])
                rows = []
                for i, req in enumerate(requests):
                    cached = 0 if fail and length == 2048 and i == 1 else previous
                    rows.append(dict(id_slot=i, content="ok", stop_type="limit",
                        timings=dict(predicted_n=1, cache_n=cached, prompt_n=length-cached)))
                previous = length
                return rows
            with patch.object(probe_slots, "post", side_effect=tokenize), \
                    patch.object(probe_slots, "together", side_effect=reply):
                return probe_slots.growth_probe("test", 4)
        self.assertTrue(simulate(False)["ok"])
        self.assertFalse(simulate(True)["ok"])

    def test_prefix_probe_requires_the_other_requests_to_reuse_the_prefix(self):
        def simulate(broken):
            def post(_base, path, body):
                if path == "/tokenize":
                    return dict(tokens=[1, 2, 3])
                rows = []
                for i, ids in enumerate(body["prompt"]):
                    n = 0 if i == 0 or (broken and i == 1) else min(len(ids), len(body["prompt"][0]))-1
                    rows.append(dict(id_slot=i, timings=dict(predicted_n=1, cache_n=n, prompt_n=len(ids)-n)))
                return rows
            with patch.object(probe_slots, "post", side_effect=post):
                return probe_slots.prefix_probe("test", 4)
        self.assertTrue(simulate(False)["ok"])
        self.assertFalse(simulate(True)["ok"])

    def test_long_chat_history_never_prefills_the_new_answer(self):
        for name in ("chat-key2", "chat-key3"):
            history = bench.conversation(name)
            self.assertEqual([msg["role"] for msg in history], ["user", "assistant", "user"])
            wanted = bench.CHAT[name][1]
            self.assertNotEqual(history[1]["content"], wanted)
            self.assertNotIn(wanted, history[2]["content"])
            self.assertIn(wanted, history[0]["content"])
            self.assertLess(len(history[2]["content"]), 36)

    def test_chat_with_private_test_history_reuses_only_the_request_and_scorer(self):
        self.assertEqual(bench.GROUPS["chat-work4"][:2], bench.GROUPS["chat-work2"])
        for key in bench.GROUPS["chat-work4"]:
            _, _, source, expected, *_ = bench.CASES[key.removeprefix("chat-")]
            history = bench.conversation(key)
            self.assertEqual([msg["role"] for msg in history], ["system", "user"])
            self.assertTrue(source.startswith(history[1]["content"]))
            self.assertEqual(history[1]["content"].count("  PASS  "), 256)
            self.assertEqual(history[1]["content"].count(chr(96)*3) % 2, 0)
            self.assertNotIn(expected, history[1]["content"])
            self.assertEqual(bench.CHAT[key][1], expected)

    @staticmethod
    def samples():
        return [dict(case="focus", input="target", slot=slot, lengths=[12, 6] if slot == 0 else [6, 12],
                     peers=p, top=[[n, -n - 0.4*slot] for n in range(6)])
                for slot in range(2) for p in ("one", "two", "three")]

    def test_compare_only_at_same_slot_and_with_same_shape(self):
        samples = self.samples()
        verdict = peer_isolation.compare_peers(samples, ["focus"], 2)
        self.assertTrue(verdict["ok"])
        self.assertEqual([row["spread"] for row in verdict["groups"]], [0, 0])
        samples[-1]["lengths"] = [5, 12]
        self.assertEqual(peer_isolation.compare_peers(samples, ["focus"], 2)["missing"], [["focus", 1]])

    def test_neighbour_affects_scores_or_rank(self):
        for col, changed in ((0, 9), (1, -5.02)):
            samples = self.samples()
            samples[0]["top"][-1][col] = changed
            report = peer_isolation.compare_peers(samples, ["focus"], 2)
            self.assertFalse(report["ok"])
            self.assertFalse(report["groups"][0]["ok"])

    def test_decode_coverage_requires_an_identical_visible_first_token(self):
        prefills = self.samples()
        decode = [dict(s, step=1, input="target+1", lengths=[n+1 for n in s["lengths"]])
                  for s in self.samples()]
        def verdict():
            return peer_isolation.compare_peers(prefills + decode, ["focus"], 2, steps=2)
        self.assertTrue(verdict()["ok"])
        decode[0]["input"] = "target+2"
        self.assertEqual(verdict()["missing"], [["focus", 0]])
        decode[0]["input"] = "target+1"
        decode[0]["top"][3][1] -= 0.05
        self.assertFalse(verdict()["ok"])
        self.assertTrue(all(row["ok"] for row in verdict()["groups"] if row["step"] == 0))

    def test_duplicate_neighbours_do_not_give_coverage(self):
        samples = self.samples()
        samples[-1]["peers"] = samples[-2]["peers"]
        self.assertFalse(peer_isolation.compare_peers(samples, ["focus"], 2)["ok"])
        samples[-1]["top"][0][1] = float("nan")
        with self.assertRaises(ValueError):
            peer_isolation.compare_peers(samples, ["focus"], 2)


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
    def test_cold_chats_disable_reuse_and_retain_the_same_edit_request_and_grade(self):
        self.assertEqual(bench.GROUPS["chat-cold4"][:2], bench.GROUPS["chat-cold2"])
        timings = dict(predicted_n=10,cache_n=0,prompt_n=9160,prompt_ms=60,predicted_ms=25)
        for name in bench.GROUPS["chat-cold4"]:
            task = name.removeprefix("chat-cold-")
            reference = bench.CASES[task][3]
            warm = bench.conversation("chat-work-"+task)
            cold = bench.conversation(name)
            self.assertEqual(warm[0],cold[0])
            self.assertEqual(cold[1]["content"].count("  PASS  "),512)
            self.assertEqual(warm[1]["content"].split("Current task:")[-1],cold[1]["content"].split("Current task:")[-1])
            client=Mock()
            def serve(req,timeout):
                data = json.loads(req.data)
                self.assertEqual(data["messages"],cold)
                self.assertIs(data["cache_prompt"],False)
                self.assertEqual(data["max_tokens"],1536)
                item=dict(choices=[dict(delta=dict(content=reference),finish_reason="stop")],timings=timings)
                return io.BytesIO(b"data: "+json.dumps(item).encode()+b"\n\ndata: [DONE]\n\n")
            client.open.side_effect = serve
            timings["cache_n"]=0
            self.assertTrue(bench.chat(client,"http://127.0.0.1",name)["ok"])
            timings["cache_n"]=1
            with self.assertRaisesRegex(ValueError,"reuse"):
                bench.chat(client,"http://127.0.0.1",name)

    def test_chat_failure_diagnostics_capture_only_visible_text_and_omit_it_from_reports(self):
        def event(delta, stop=None):
            result = {"choices":[{"delta":delta, "finish_reason":stop}]}
            if stop:
                result["timings"] = dict(predicted_n=12,cache_n=50,prompt_n=20,prompt_ms=10,predicted_ms=25)
            return b"data: " + json.dumps(result).encode() + b"\n\n"
        body = event({"reasoning_content":"hidden notes"}) + event({"content":"visible "}) + event(
            {"content":"answer"}, "stop") + b"data: [DONE]\n\n"
        client = Mock()
        client.open.side_effect = lambda *args,**kwargs:io.BytesIO(body)
        seen = []
        row = bench.chat(client, "http://127.0.0.1", "chat-work-invoice", capture=seen.append)
        self.assertEqual(seen, ["visible answer"])
        self.assertFalse(row["ok"])
        self.assertEqual(row["output"], bench.digest(b"visible answer"))
        self.assertNotIn("visible",json.dumps(row))
        self.assertNotIn("hidden",json.dumps(row))
        with patch.object(bench, "build_opener", return_value=client):
            for display in (True,False):
                stream = io.StringIO()
                with redirect_stdout(stream):
                    result = bench.burst("http://127.0.0.1","chat-work2",0,show_failures=display)
                self.assertEqual(len(result["failed"]),2)
                self.assertEqual("visible answer" in stream.getvalue(),display)
                self.assertNotIn("hidden",stream.getvalue())
                self.assertNotIn("visible",json.dumps(result))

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

    def test_supplemental_checks_cannot_be_silently_lost(self):
        run = self.example()
        run["cancellation"] = dict(donor_ended_early=True, peer=dict(ok=True), reused=dict(failed=[]))
        run["peers"] = run["probe"] = run["hot_cache"] = run["prefix_probe"] = run["growth"] = dict(ok=True)
        self.assertTrue(report_parallel.compare([run])["ok"])
        for mark in (True,False):
            with self.assertRaisesRegex(ValueError, "Missing fold round"):
                report_parallel.compare([{**run, "fold_probe":dict(ok=mark)}])
        for key in ("probe", "hot_cache", "peers", "prefix_probe", "growth", "cancellation"):
            result = report_parallel.compare([{**run, key:dict(ok=False)}])
            self.assertFalse(result["ok"])
            self.assertFalse(result["runs"][0]["checks"][key])
            self.assertEqual(result["runs"][0]["checked"], 3)
            self.assertEqual(result["runs"][0]["ungraded"], 3)

    def test_a_wrong_or_missing_output_cannot_claim_speedup_in_either_direction(self):
        for fail_on in (0,1):
            a, b = self.example(1), self.example(2)
            batch = (a,b)[fail_on]["batches"][1]
            batch["rows"] = [dict(batch["rows"][0],ok=False),batch["rows"][1]]
            batch["failed"] = ["a"]
            report = report_parallel.compare([a,b])
            self.assertFalse(report["ok"])
            result = report["runs"][1]["groups"]["pair"]
            self.assertIsNone(result["speedup"])
            self.assertEqual(result["wall_ratio"],2)
            self.assertEqual(result["wall_s"],3)
        a,b = self.example(1),self.example(2)
        a["batches"][2]["last_first_ms"] = None
        self.assertIsNone(report_parallel.compare([a,b])["runs"][1]["groups"]["pair"]["speedup"])
        a["batches"][2]["rows"][1]["ok"] = "true"
        with self.assertRaisesRegex(ValueError,"verdict"):
            report_parallel.compare([a,b])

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

    def test_mixed_workloads_include_an_edit_and_an_open_response(self):
        self.assertEqual(bench.GROUPS["blend2"], bench.GROUPS["blend4"][:2])
        for name in ("blend2", "blend4"):
            keys = bench.GROUPS[name]
            self.assertTrue(set(keys).intersection(bench.GROUPS["four"]))
            self.assertTrue(set(keys).intersection(bench.GROUPS["mixed"]))
        opts = ["--out", "unused", "--slots", "2", "--couple-copy"]
        _, env = bench.params(bench.parser().parse_args(opts), 8765)
        self.assertEqual(env.get("CODER_B390_COUPLE_COPY"), "1")

    def test_private_runtime_version_and_comparison_switches(self):
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp)/"llama-server.exe"
            self.assertEqual(run.runtime_version(exe), run.version())
            exe.with_name("VERSION").write_text("1.0.2\n")
            self.assertEqual(run.runtime_version(exe), "1.0.2")
        base = ["--out", "unused", "--slots", "2"]
        _, env = bench.params(bench.parser().parse_args(base+["--separate-turns"]), 8765)
        self.assertEqual(env["CODER_V51_COMPACT_TURNS"], "0")
        args = bench.parser().parse_args(base+["--fixed","4"])
        cmd, env = bench.params(args, 8765)
        self.assertNotIn("--kv-unified", cmd)
        self.assertNotIn("CODER_B390_PARALLEL", env)
        self.assertNotIn("CODER_B390_SHARE", env)
        self.assertEqual(cmd[cmd.index("--spec-draft-n-max")+1],"4")
        with self.assertRaisesRegex(ValueError, "sharing"):
            bench.params(bench.parser().parse_args(base+["--no-share","--cancel-test"]), 8765)
        with self.assertRaisesRegex(ValueError, "sharing"):
            bench.params(bench.parser().parse_args(base+["--no-share","--prefix-test"]), 8765)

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
