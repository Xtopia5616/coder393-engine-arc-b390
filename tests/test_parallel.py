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
    def test_failed_roundtrip_is_not_reported_as_an_ordinary_miss(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/"server.log"
            for failure in ["B390 RAM checkpoint audit failed", "invalid B390 RAM checkpoint layout"]:
                path.write_text("srv alloc: " + failure)
                with self.assertRaisesRegex(ValueError, "checkpoint validation"):
                    compare.parallel_dispatch(path)

    def test_lossless_snapshot_accounting(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/"server.log"
            path.write_text("srv alloc: B390 cache pack points=2 bytes=200 audit=1 us=80\n"
                            "srv alloc: B390 cache pack points=3 bytes=500 audit=1 us=100\n"
                            "srv load: B390 cache unpack points=2 us=41\n"
                            "srv load: B390 cache unpack points=1 us=23\n"
                            "srv alloc: B390 cache pack points=unavailable\n")
            trace = compare.parallel_dispatch(path)
        stats = dict(events=2, points=5, bytes=700, audited=5, restored=3, pack_us=180, unpack_us=64)
        self.assertEqual(trace["cache_pack"], stats)
        data = dict(cache_pack="audit", dispatch=trace)
        self.assertEqual(report_parallel.cache_activity(data)["pack"], stats)
        for change in [dict(cache_pack="off"), dict(cache_pack="auto"), dict(keep_checkpoints=True)]:
            with self.assertRaises(ValueError):
                report_parallel.cache_activity(dict(data, **change))
        for change in [dict(events=6), dict(restored=6), dict(audited=4), dict(bytes=-1),
                       dict(points=None), dict(pack_us=False), dict(unpack_us=-1)]:
            with self.assertRaises(ValueError):
                t = dict(trace, cache_pack=dict(stats, **change))
                report_parallel.cache_activity(dict(data, dispatch=t))

    def test_cache_pack_override(self):
        args = ["--out", "unused", "--slots", "4", "--cache-ram", "512"]
        parsed = bench.parser().parse_args
        cmd, env = bench.params(parsed(args), 8765)
        for mode, key in [("off", "CODER_B390_NO_CACHE_PACK"), ("audit", "CODER_B390_CACHE_AUDIT")]:
            changed, flags = bench.params(parsed(args + ["--cache-pack", mode]), 8765)
            self.assertEqual(changed, cmd)
            self.assertEqual(flags, {**env, key: "1"})

    def test_pressure_statistics_count_cache_references_only(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/"server.log"
            path.write_text("srv alloc: B390 cache trim points=3 bytes=101\n"
                            "srv alloc: B390 cache trim points=2 bytes=302\n"
                            "srv alloc: B390 cache trim points=unavailable\n"
                            "srv alloc: - making room for prompt cache entry, removing oldest entry\n"
                            "srv update: - cache size limit reached, removing oldest entry\n"
                            "srv update: - cache token limit (128, est: 128) reached, removing oldest entry\n"
                            "srv alloc: - removing obsolete cached prompt with length 10\n"
                            "srv alloc: - making room on disk, removing oldest file\n")
            d = compare.parallel_dispatch(path)
            self.assertEqual(d["cache_trim"], {"events": 2, "points": 5, "bytes": 403})
            self.assertEqual(report_parallel.cache_activity({"dispatch": d}),
                             dict(trim_events=2, trimmed_points=5, trimmed_bytes=403, evicted=3))
            for flag in ("no_cache_trim", "keep_checkpoints"):
                with self.assertRaises(ValueError):
                    report_parallel.cache_activity({"dispatch": d, flag: True})
            self.assertIsNone(report_parallel.cache_activity({"dispatch": {}}))
            with self.assertRaises(ValueError):
                report_parallel.cache_activity({"dispatch": {"cache_evictions": -1}})

    def test_cancelled_draft_must_be_cold_then_cache_normally(self):
        trace = "slot release: id  0 | task 9 | stop processing: n_tokens = 1536, truncated = 0"
        cached = 0

        def close(_base, _log, body, interrupt):
            request = json.loads(body)
            self.assertFalse(request["cache_prompt"])
            self.assertTrue(request["stream"])
            self.assertEqual(request["id_slot"], 0)
            interrupt(lambda marker, _: marker == "draft-tail skipped=")
            return lambda *_: True, lambda: trace

        def batch(_base, queries):
            result = []
            for q in queries:
                size = len(q["prompt"])
                hit = size-1 if size % 2 else cached
                timings = dict(predicted_n=8, cache_n=hit, prompt_n=size-hit)
                result.append(dict(id_slot=q["id_slot"], timings=timings, content="text", stop_type="limit"))
            return result

        with patch.object(bench,"disconnect_after",close), patch.object(bench,"together",batch):
            self.assertTrue(bench.cold_cancellation("test",None)["ok"])
            cached = 512
            with self.assertRaisesRegex(ValueError, "prefix was reused"):
                bench.cold_cancellation("test",None)
            trace = trace.replace("1536","7680")
            with self.assertRaisesRegex(ValueError, "partially filled"):
                bench.cold_cancellation("test",None)

    def test_connection_delays_count_startup_separately(self):
        initial, end = (3, 120), (6, 3_000_511_120)
        for ready, count, ms in [(initial, 0, 0), ((4, 1_000_113_120), 1, 1000.113),
                                 (end, 3, 3000.511), (None, 3, 3000.511)]:
            info = {}
            compare.record_connections(info, initial, ready, end)
            self.assertEqual(info, dict(connect_retries=3, connect_retry_ms=3000.511,
                                        startup_connect_retries=count, startup_connect_retry_ms=ms))
        info = {}
        compare.record_connections(info, end, end, end)
        self.assertEqual(info, {})

    def test_concurrency_report_flags_match_the_launched_environment(self):
        # Exercise initialization up to service startup, including writing the
        # partial report used when the process exits before inference.
        for flags in ([], ["--no-batch-gemm", "--no-idle-recheck", "--no-fast-cancel"]):
            with self.subTest(flags=flags), tempfile.TemporaryDirectory() as root:
                args = bench.parser().parse_args(["--slots", "2", "--out", root] + flags)
                with (patch.object(bench, "check_idle"), patch.object(run, "validate_files"),
                      patch.object(run, "validate_parallel"), patch.object(run, "runtime_version", return_value="test"),
                      patch.object(bench, "binary_id", return_value={}),
                      patch.object(bench, "service", side_effect=RuntimeError("before startup")) as start):
                    with self.assertRaisesRegex(RuntimeError, "before startup"):
                        bench.execute(args)
                start.assert_called_once()
                _, env, _, info = start.call_args.args
                saved = json.loads((Path(root)/"run.json").read_bytes())
                self.assertEqual(saved, info)
                self.assertFalse(info["complete"])
                for key, (variable, _) in compare.BATCH_SWITCHES.items():
                    expected = "--" + key.replace("_", "-") in flags
                    self.assertIs(info[key], expected)
                    self.assertEqual(env.get(variable), "1" if expected else None)

    def test_all_batch_controls_are_diagnostic_and_opt_in(self):
        parser = bench.parser()
        base = ["--out", "unused", "--slots", "2"]
        env = {}
        clean = compare.batch_options(env, parser.parse_args(base))
        self.assertEqual((env, any(clean.values())), ({}, False))
        for k, (variable, _) in compare.BATCH_SWITCHES.items():
            opts = compare.batch_options(env, parser.parse_args(base+["--"+k.replace("_", "-")]))
            self.assertEqual([x for x, flag in opts.items() if flag], [k])
            self.assertEqual(env, {variable: "1"})
            env.clear()

    def test_batch_log_counters(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/"server.log"
            path.write_text("B390 short turn suffix=16\nB390 after idle save pending=3\nB390 after idle save pending=1\nB390 draft tail proposed=6 keep=3 left=4\nB390 arrival wait=99 ready=1\nB390 batch attention n=7\nB390 batch GEMM b390_q4k_cmf_64x32 n=28\n", encoding="utf8")
            trace = compare.parallel_dispatch(path)
            self.assertEqual(trace["short_turns"], 1)
            self.assertEqual(trace["idle_rechecks"], 2)
            self.assertEqual(trace["idle_pending"], [3, 1])
            for suffix in ("0", "-1", "3x", ""):
                path.write_text("B390 after idle save pending="+suffix+"\n", encoding="utf8")
                with self.assertRaisesRegex(ValueError, "post-save"):
                    compare.parallel_dispatch(path)
            self.assertEqual(trace["draft_tails"], 1)
            self.assertEqual(trace["arrival_waits"], 1)
            self.assertEqual(trace["arrival_trace"], [[99, 1]])
            self.assertEqual(trace["batch_attention"], 1)
            self.assertEqual(trace["batch_gemm"], ["b390_q4k_cmf_64x32"])
            for line in ("proposed=6 keep=3 left=3", "proposed=7 keep=4 left=5", "missing"):
                path.write_text("B390 draft tail proposed="+line.removeprefix("proposed="), encoding="utf8")
                with self.assertRaisesRegex(ValueError, "draft limits"):
                    compare.parallel_dispatch(path)

    def test_dispatch_counts_each_idle_transition_and_distinct_kernels(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/"server.log"
            path.write_text("B390 batch GEMM b390_cmi8_16 n=9\n"
                            "B390 batch GEMM b390_cmi8_16 n=14\n"
                            "B390 batch GEMM b390_q3k_cmi8_32 n=32\n"
                            "saving prompt with length 101\n"
                            "prompt cache restore took 2 ms\n"
                            "B390 queued continuation\nB390 queued replay\nB390 queued continuation\n", encoding="utf8")
            trace = compare.parallel_dispatch(path)
            self.assertEqual(trace["batch_gemm"], ["b390_cmi8_16", "b390_q3k_cmi8_32"])
            self.assertEqual(trace["idle_cache"], dict(saves=1, restores=1, retained=2))
            self.assertEqual(trace["queue_replays"], 1)
            path.write_text("B390 queued replay\n", encoding="utf8")
            with self.assertRaisesRegex(ValueError, "Replays exceed"):
                compare.parallel_dispatch(path)
            for label in ("other n=15", "b390_cmi8_32 n=16", "b390_q3k_cmi8_16 n=17"):
                path.write_text("B390 batch GEMM "+label, encoding="utf8")
                with self.assertRaisesRegex(ValueError, "batch width"):
                    compare.parallel_dispatch(path)

    def test_batch_comparison_overrides(self):
        args = bench.parser().parse_args(["--out", "unused", "--slots", "4", "--no-batch-gemm", "--no-queue-reuse"])
        env = {}
        compare.batch_options(env, args)
        self.assertEqual(env, {"CODER_B390_NO_BATCH_GEMM": "1", "CODER_B390_NO_QUEUE_REUSE": "1"})

    def test_dispatch_uses_observed_paths(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/"server.log"
            path.write_text("B390 compact prefill N_q=512 rows=512 cache=1024\n"
                            "B390 mixed prompt prefix=7 suffix=383\n"
                            "draft-tail skipped=512 remaining=4096 keep=2564 slot=0\n"
                            "draft-tail skipped=505 remaining=3591 keep=2564 slot=1\n", encoding="utf8")
            self.assertEqual(compare.parallel_dispatch(path),
                             dict(compact_prefill=True, mixed_graphs=1, deferred_batches=2, deferred_tokens=1017,
                                  deferred_by_slot={"0":512,"1":505}))

    def test_prompt_cache_peak_counts_only_saved_states(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)/"server.log"
            path.write_text("srv update:  - cache state: 2 prompts, 225.5 MiB (limits: 512.000 MiB, 131072 tokens)\n"
                            "GPU shared 16000 MiB, cache state: unavailable\n"
                            "srv update:  - cache state: 3 prompts, 459.200 MiB (limits: 512.000 MiB, 131072 tokens)\n"
                            "srv update:  - cache state: 4 prompts, 351.2 MiB (limits: 512.000 MiB, 131072 tokens)\n")
            self.assertEqual(compare.parallel_dispatch(path)["prompt_cache"],
                             dict(prompts_at_peak=3, peak_mib=459.2, limit_mib=512.0))

    def test_peer_retry_covers_alternating_slot_order(self):
        self._retry(False)

    def test_peer_retry_covers_prompt_similarity_before_lru(self):
        self._retry(True)

    def test_long_peer_probe_resets_similarity_without_counting_setup_predictions(self):
        for count in (2, 4):
            ready = []
            groups = []

            def schedule(_base, path, body):
                if path == "/tokenize":
                    return {"tokens": list(body["content"].encode())}
                self.assertEqual(path, "/completion")
                self.assertIs(body["cache_prompt"], False)
                if "id_slot" in body:
                    slot = body["id_slot"]
                    self.assertEqual(slot, len(ready))
                    self.assertEqual(len(body["prompt"]), 1)
                    self.assertNotIn(body["prompt"][0], (10, 11))
                    self.assertEqual(body["n_predict"], 1)
                    ready.append(slot)
                    return dict(id_slot=slot, timings=dict(cache_n=0, prompt_n=1, predicted_n=1))
                self.assertEqual(ready, list(range(count)))
                self.assertEqual(len(body["prompt"]), count)
                self.assertEqual(body["n_predict"], 2)
                top = [{"id": i, "logprob": -i} for i in range(6)]
                prob = dict(id=0, top_logprobs=top)
                replies = [dict(id_slot=i, timings=dict(cache_n=0, prompt_n=len(p), predicted_n=2),
                                completion_probabilities=[prob, prob])
                           for i, p in zip(ready, body["prompt"], strict=True)]
                groups.append(body["prompt"])
                ready.clear()
                return replies

            with patch.object(peer_isolation, "post", side_effect=schedule):
                result = peer_isolation.probe("local", count, {"a":"\ntext", "b":"\vtext"},
                                              length=513, decode=True, prime=True)
            self.assertTrue(result["ok"])
            self.assertEqual(len(groups), 10*count)
            self.assertEqual(len(result["samples"]), 20*count)
            self.assertTrue(all(g["variants"] == 4 for g in result["groups"]))

    def test_peer_priming_rejects_wrong_slot_or_reuse(self):
        for slot, cached in ((1, 0), (0, 1)):
            response = dict(id_slot=slot, timings=dict(cache_n=cached, prompt_n=1, predicted_n=1))
            with patch.object(peer_isolation, "post", return_value=response), self.assertRaisesRegex(ValueError, "prime"):
                peer_isolation.prime_slots("local", 2, set())

    def _retry(self, similarity):
        turn = 0
        last = None
        owner = 0

        def schedule(_base, path, body):
            nonlocal turn, last, owner
            if path == "/tokenize":
                return {"tokens": list(body["content"].encode())}
            self.assertEqual(path, "/completion")
            # Reproduce the two-slot scheduler alternating ownership of each
            # odd request. Only patterns 1 and 3 reach slot 1 on the first pass.
            if similarity:
                first = body["prompt"][0]
                if len(first) == 513 and first != last:
                    owner = 1 - owner
                ids = [owner, 1 - owner] if len(first) == 513 else [0, 1]
                last = max(body["prompt"], key=len)
            else:
                ids = [0, 1] if turn < 5 or turn % 2 == 0 else [1, 0]
            turn += 1
            top = [{"id": i, "logprob": -i} for i in range(6)]
            prob = {"id": 0, "top_logprobs": top}
            return [dict(id_slot=slot, timings=dict(cache_n=0, prompt_n=len(p), predicted_n=2),
                         completion_probabilities=[prob, prob])
                    for slot, p in zip(ids, body["prompt"])]

        with patch.object(peer_isolation, "post", side_effect=schedule):
            result = peer_isolation.probe("local", 2, {"example": "code"}, length=513, decode=True)
        self.assertTrue(result["ok"])
        self.assertEqual(turn, 18)
        self.assertEqual(len(result["samples"]), 36)
        self.assertTrue(all(g["variants"] == 4 for g in result["groups"]))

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

    def test_identical_but_invalid_scores_do_not_pass(self):
        for token, logp in ((4, -5.0), (-1, -5.0), (5, -3.0), (5, float("-inf"))):
            samples = self.samples()
            for sample in samples:
                sample["top"][-1] = [token, logp]
            with self.assertRaisesRegex(ValueError, "ranking"):
                peer_isolation.compare_peers(samples, ["focus"], 2)
        with self.assertRaisesRegex(ValueError, "tolerance"):
            peer_isolation.compare_peers(self.samples(), ["focus"], 2, float("inf"))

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
                        self.assertNotEqual("LLAMA_KV_ROWS_DISABLE" in env, "CODER_B390_PREFILL_ROWS" in env)
                    else:
                        self.assertNotIn("--kv-unified", cmd)
                        self.assertNotIn("CODER_B390_PARALLEL", env)
                        self.assertNotIn("LLAMA_KV_ROWS_DISABLE", env)

    def test_slots_isolate_caches_profiles_and_external_overrides(self):
        outside = {"CODER_B390_PARALLEL": "8", "CODER_B390_PAR_CAP": "1", "LLAMA_KV_ROWS_DISABLE": "1",
                   "CODER_B390_PREFILL_ROWS": "9", "CODER_B390_COLD_TAIL": "9"}
        caches = set()
        with patch.dict(os.environ, outside):
            for slots in run.SLOTS:
                cmd, env = run.command(slots=slots, disk_cache="tmp-cache")
                self.assertNotIn("CODER_B390_PAR_CAP", env)
                self.assertNotEqual(env.get("CODER_B390_PARALLEL"), "8")
                for key in ("CODER_B390_COLD_TAIL", "CODER_B390_PREFILL_ROWS"):
                    self.assertNotEqual(env.get(key), "9")
                    if slots == 1:
                        self.assertNotIn(key, env)
                caches.add(cmd[cmd.index("--cache-disk")+1])
        self.assertEqual(len(caches), 3)

    def test_new_prefill_needs_both_graph_and_shader(self):
        with tempfile.TemporaryDirectory() as tmp:
            server = Path(tmp)/"llama-server.exe"
            marker = b"CODER_B390_PREFILL_ROWS"
            for graph in (b"", b"old", marker):
                for shader in (b"old", marker):
                    server.with_name("llama.dll").write_bytes(graph)
                    server.with_name("ggml-vulkan.dll").write_bytes(shader)
                    _, env = run.command(server=server, slots=2)
                    ready = graph == shader == marker
                    self.assertEqual("CODER_B390_PREFILL_ROWS" in env, ready)
                    self.assertEqual("LLAMA_KV_ROWS_DISABLE" in env, not ready)
                    self.assertNotIn("CODER_B390_COLD_TAIL", env)
            server.with_name("llama-server-impl.dll").write_bytes(b"CODER_B390_COLD_TAIL")
            for slots in (1,2,4):
                _, env = run.command(server=server, slots=slots)
                self.assertEqual("CODER_B390_COLD_TAIL" in env, slots > 1)
                self.assertEqual("CODER_B390_PREFILL_ROWS" in env, slots > 1)

    def test_disk_cache_is_created_at_launch_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "batch"
            cmd, _ = run.command(slots=2, disk_cache=cache)
            run.prepare_cache(run.command(slots=2)[0])
            self.assertFalse(cache.exists())
            run.prepare_cache(cmd)
            run.prepare_cache(cmd)
            self.assertTrue(Path(cmd[cmd.index("--cache-disk")+1]).is_dir())

    def test_dense_and_compact_caches_are_separate_and_preserve_the_old_path(self):
        with patch.object(run, "_feature", return_value=True):
            compact, _ = run.command(slots=2, disk_cache="cache")
            old, env = run.command(slots=2, disk_cache="cache", dense_kv=True)
            self.assertEqual(Path(old[old.index("--cache-disk")+1]).name, "slots-2-ctx-131072")
            self.assertEqual(Path(compact[compact.index("--cache-disk")+1]).name, "slots-2-ctx-131072-rows-v1")
            self.assertEqual(env["LLAMA_KV_ROWS_DISABLE"], "1")
            self.assertNotIn("CODER_B390_PREFILL_ROWS", env)
            self.assertNotIn("CODER_B390_COLD_TAIL", env)
            self.assertEqual(run.command(slots=1), run.command(slots=1, dense_kv=True))
        with patch.object(run, "_feature", return_value=False):
            self.assertEqual(run.command(slots=2, disk_cache="cache"), (old, env))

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
                self.assertEqual(Path(cmd[0]), alt.resolve())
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
    def test_short_peers_can_exercise_mixed_prefill_and_decode(self):
        for slots in ("2", "4"):
            args = bench.parser().parse_args(["--out", "ignored", "--slots", slots, "--peer-length", "7",
                                              "--peer-decode", "--checkpoints", "0"])
            self.assertEqual((args.peer_length, args.peer_decode, args.checkpoints), (7, True, 0))

    def test_idle_slot_controls_send_exactly_one_existing_request(self):
        singles = ("solo-short", "solo-code", "solo-edit", "solo-chat", "solo-long", "solo-chat-cold",
                   "solo-chat-cache", "solo-chat-long", "solo-chat-follow")
        names = ("notice", "invoice", "market", "east", "key0", "chat-cold-invoice",
                 "chat-cache-invoice", "chat-key0", "chat-key2")
        parsed = bench.parser().parse_args(["--out", "ignored", "--slots", "2", "--groups", *singles])
        self.assertEqual([bench.GROUPS[k] for k in parsed.groups], [(n,) for n in names])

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

    def test_long_edit_payloads_differ_only_by_prompt_reuse(self):
        self.assertEqual(bench.GROUPS["chat-cache4"][:2], bench.GROUPS["chat-cache2"])
        for key in bench.GROUPS["chat-cache4"]:
            task = key.removeprefix("chat-cache-")
            calls = []
            def serve(req, timeout):
                calls.append(json.loads(req.data))
                tm = dict(predicted_n=10,cache_n=8110 if calls[-1]["cache_prompt"] else 0,
                          prompt_n=10,prompt_ms=60,predicted_ms=25)
                item = dict(choices=[dict(delta=dict(content=bench.CASES[task][3]),finish_reason="stop")], timings=tm)
                return io.BytesIO(b"data: "+json.dumps(item).encode()+b"\n\ndata: [DONE]\n\n")
            client = Mock()
            client.open.side_effect = serve
            cold, cached = [bench.chat(client, "http://127.0.0.1", k) for k in ("chat-cold-"+task, key)]
            self.assertEqual(calls[1], dict(calls[0], cache_prompt=True))
            self.assertTrue(cold["ok"] and cached["ok"])
            self.assertEqual((cold["cached"], cached["cached"]), (0, 8110))
            self.assertNotEqual(cold["request"], cached["request"])
            self.assertEqual(cold["output"], cached["output"])

    def test_too_small_context_rejected_for_all_long_chat_groups(self):
        for key in ("chat-cold2", "chat-cold4", "solo-chat-cold", "chat-cache2", "chat-cache4",
                    "solo-chat-cache", "solo-chat-long", "solo-chat-follow", "long", "follow", "chat-four"):
            args = bench.parser().parse_args(["--out","ignored","--slots","2","--context","16384","--groups",key])
            with patch.object(bench, "check_idle"), self.assertRaisesRegex(ValueError, "8K per slot"):
                bench.execute(args)

    def test_reject_truncated_work_logs_before_starting_the_server(self):
        for group in ("work2", "work4", "chat-work2", "chat-work4"):
            args = bench.parser().parse_args(["--out", "ignored", "--slots", "4", "--context", "16384",
                                              "--groups", group])
            with patch.object(bench, "check_idle"), self.assertRaisesRegex(ValueError, "4K per slot"):
                bench.execute(args)

    def test_long_peer_uses_server_template_and_keeps_short_controls(self):
        cases = bench.peer_inputs("unused", None)
        self.assertEqual(cases, {k:bench.CASES[k][2] for k in ("audio_upload", "invoice")})
        for project in bench.PROJECTS:
            name = "chat-cold-" + project
            with patch.object(bench, "post", return_value={"prompt": "rendered edit"}) as post:
                self.assertEqual(bench.peer_inputs("base", project), {name:"rendered edit"})
                post.assert_called_once_with("base", "/apply-template",
                                             dict(messages=bench.conversation(name), reasoning_effort="low"))
        with patch.object(bench, "post", return_value={"prompt": ""}), self.assertRaisesRegex(ValueError,"template"):
            bench.peer_inputs("base", "invoice")
        with patch.object(bench, "check_idle"):
            for slots, context, failure in (("1","131072","Peer tests"), ("4","32768","8K per slot")):
                args = bench.parser().parse_args(["--out","ignored","--slots",slots,"--context",context,
                                                  "--peer-history","invoice","--groups","short"])
                with self.assertRaisesRegex(ValueError, failure):
                    bench.execute(args)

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
        with patch.object(bench, "client_for", return_value=client):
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

    def test_report_observed_slot_activity(self):
        data = self.example(2)
        self.assertNotIn("slot_activity", report_parallel.compare([data])["runs"][0])
        data["dispatch"] = dict(idle_cache=dict(saves=8, restores=7, retained=3),
                                batch_gemm=["b390_cmi8_16"], short_turns=4)
        report = report_parallel.compare([data])
        self.assertEqual(report["runs"][0]["slot_activity"], dict(saves=8, restores=7, retained=3,
                         batch_gemm=["b390_cmi8_16"], short_turns=4))
        for key in ("no_batch_gemm", "no_short_turns", "no_queue_reuse"):
            with self.assertRaises(ValueError):
                report_parallel.compare([dict(data, **{key: True})])

    def test_reject_invalid_slot_events(self):
        for trace in (dict(idle_pending=[True], idle_rechecks=1), dict(idle_pending=[], idle_rechecks=1),
                      dict(idle_rechecks=-1), dict(queue_replays=1), dict(queue_replays=-1), dict(queue_replays=True),
                      dict(idle_cache={}), dict(idle_cache=dict(saves=False, restores=1, retained=0)),
                      dict(short_turns=-1), dict(short_turns=True), dict(batch_gemm="name"),
                      dict(batch_gemm=["b390_1", "b390_1"]), dict(batch_gemm=["b390_1\nextra"])):
            with self.assertRaises(ValueError):
                report_parallel.slot_activity(dict(dispatch=trace))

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
        for key in ("probe", "hot_cache", "peers", "prefix_probe", "growth", "cancellation", "cold_cancellation"):
            result = report_parallel.compare([{**run, key:dict(ok=False)}])
            self.assertFalse(result["ok"])
            self.assertFalse(result["runs"][0]["checks"][key])
            self.assertEqual(result["runs"][0]["checked"], 3)
            self.assertEqual(result["runs"][0]["ungraded"], 3)

    def test_comparison_of_two_builds_with_same_slot_count_labels_both(self):
        builds = [dict(self.example(2), runtime=name) for name in ("reference","candidate")]
        text = io.StringIO()
        with redirect_stdout(text):
            report_parallel.render(report_parallel.compare(builds))
        self.assertIn("| pair | reference | 2 |",text.getvalue())
        self.assertIn("| pair | candidate | 2 |",text.getvalue())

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
            self.assertEqual(args.dense, slots > 1 and "CODER_B390_PREFILL_ROWS" not in run.command(slots=slots)[1])
            self.assertEqual(args.share, slots > 1)
            self.assertEqual(args.unified, slots > 1)

    def test_cache_budget_leaves_slot_size_and_command_profile_intact(self):
        for mib in run.CACHE_RAM_MIB:
            args = bench.parser().parse_args(["--out", "unused", "--slots", "4", "--cache-ram", str(mib)])
            cmd, env = bench.params(args, 8765)
            self.assertEqual((cmd, env), run.command(port=8765, slots=4, spellbreak=True, cache_ram=mib))
            self.assertEqual(cmd[cmd.index("--kv-unified-per-slot")+1], "32768")

    def test_memory_comparison_labels_budgets_and_checks_server_limit(self):
        before, after = self.example(2), self.example(2)
        after.update(cache_ram_mib=512, dispatch={"prompt_cache": {"limit_mib": 512.0}})
        report = report_parallel.compare([before, after])
        self.assertEqual([q["cache_ram_mib"] for q in report["runs"]], [1024, 512])
        output = io.StringIO()
        with redirect_stdout(output):
            report_parallel.render(report)
        for limit in (1024, 512):
            self.assertIn(f"| 2 | {limit} | 2 |", output.getvalue())
        for bad in (True, -1, 1024, 512.0, "512"):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "cache budget"):
                report_parallel.compare([dict(after, cache_ram_mib=bad)])

    def test_explicit_attention_controls_do_not_use_compact_prefill(self):
        def options(*flags):
            args = bench.parser().parse_args(["--out", "unused", "--slots", "2", *flags])
            return bench.params(args, 8765)[1]

        with patch.object(run, "_feature", return_value=True):
            self.assertEqual(options()["CODER_B390_PREFILL_ROWS"], "1")
            self.assertNotIn("LLAMA_KV_ROWS_DISABLE", options())
            self.assertNotIn("CODER_B390_COLD_TAIL", options("--no-cold-tail"))
            self.assertEqual(options("--cancel-cold-test")["CODER_B390_COLD_TAIL"], "1")
            for flags in (("--no-cold-tail",), ("--no-share",), ("--context", "8192")):
                with self.assertRaisesRegex(ValueError, "requires cold-tail"):
                    options("--cancel-cold-test", *flags)
            for flag in ("--dense","--no-dense","--reference-attention"):
                self.assertNotIn("CODER_B390_PREFILL_ROWS", options(flag))
            self.assertEqual(options("--dense")["LLAMA_KV_ROWS_DISABLE"], "1")
            self.assertNotIn("LLAMA_KV_ROWS_DISABLE", options("--no-dense"))
            for flags in (("--fixed", "4"), ("--no-share", "--no-unified")):
                env = options(*flags)
                self.assertNotIn("CODER_B390_COLD_TAIL", env)
                self.assertNotIn("CODER_B390_PREFILL_ROWS", env)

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
