"""Exercise the paired benchmark offline. Never launch models or use saved runs."""
from argparse import Namespace
from contextlib import redirect_stdout
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

from scripts import compare, report, workloads


class SnapshotWriteTests(unittest.TestCase):
    @unittest.skipUnless(os.name == "nt", "Windows file sharing")
    def test_polling_reader_sees_a_complete_file_and_can_release_it_for_replace(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"run.json"
            compare.save_report(path, {"turn": 0})
            with path.open("rb") as reader:
                def release(delay):
                    self.assertGreater(delay, 0)
                    self.assertEqual(json.load(reader), {"turn": 0})
                    reader.close()

                with patch.object(compare.time, "sleep", side_effect=release) as wait:
                    compare.save_report(path, {"turn": 1, "result": "通过"}, ensure_ascii=False)
                self.assertEqual(wait.call_count, 1)
            self.assertIn("通过", path.read_text(encoding="utf8"))
            self.assertEqual(json.loads(path.read_bytes())["turn"], 1)
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_windows_retry_is_bounded_and_preserves_previous_report(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"run.json"
            compare.save_report(path, {"complete": False})
            before = path.read_bytes()
            for code in (5, 32, 33, 112, None):
                exc = PermissionError("busy")
                if code is not None:
                    exc.winerror = code
                with self.subTest(code=code), patch.object(Path, "replace", side_effect=exc) as replace, \
                        patch.object(compare.time, "sleep") as wait:
                    with self.assertRaises(PermissionError):
                        compare.save_report(path, {"complete": True})
                    expected = 8 if code in (5, 32, 33) else 1
                    self.assertEqual(replace.call_count, expected)
                    self.assertEqual(wait.call_count, expected-1)
                    self.assertLess(sum(c.args[0] for c in wait.call_args_list), 1)
                    self.assertEqual(path.read_bytes(), before)
                    self.assertEqual(list(path.parent.iterdir()), [path])

    def test_invalid_json_never_replaces_a_valid_snapshot(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"run.json"
            compare.save_report(path, {"turn": 1})
            with self.assertRaises(ValueError):
                compare.save_report(path, {"ms": float("nan")})
            self.assertEqual(json.loads(path.read_bytes()), {"turn": 1})
            self.assertEqual(list(path.parent.iterdir()), [path])


class CommandTests(unittest.TestCase):
    def test_binary_id_includes_kv_and_draft_changes_but_excludes_unrelated_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            server = root / "llama-server.exe"
            for name in (server.name, *compare.run.RUNTIME_LIBS, "unrelated.dll", "vk_pipeline_cache.bin"):
                (root / name).write_bytes(name.encode())
            first = compare.binary_id(server)
            self.assertEqual(set(first), {server.name, *compare.run.RUNTIME_LIBS})
            for name in ("llama.dll", "llama-common.dll"):
                (root / name).write_bytes(b"different")
                second = compare.binary_id(server)
                self.assertEqual([key for key in first if first[key]!=second[key]], [name])
                first = second
            (root / "ggml-vulkan.dll").unlink()
            with self.assertRaises(FileNotFoundError):
                compare.binary_id(server)

    def test_only_the_selected_backend_gets_extensions(self):
        args = Namespace(stock=Path("stock/llama-server.exe"), server=Path("custom/llama-server.exe"),
                         model=Path("test models/main.gguf"), draft=Path("test models/draft.gguf"),
                         context=32768)
        polluted = {"CODER_V3_TRACE": "1", "GGML_VK_CACHE_PATH": "outside", "LLAMA_ARG_PORT": "1"}
        with patch.dict(os.environ, polluted):
            plain, _ = compare.command(args, "plain", 9001)
            for label, cap in (("plain", None), ("stock3", 3), ("stock6", 6), ("stock15", 15), ("b390", 15)):
                with self.subTest(label=label):
                    cmd, env = compare.command(args, label, 9001)
                    self.assertEqual(Path(cmd[0]), (args.server if label == "b390" else args.stock).resolve())
                    self.assertTrue(set(polluted).isdisjoint(env))
                    if label == "b390":
                        self.assertEqual(env["CODER_V55_REUSE"], "1")
                        self.assertEqual(env["CODER_V55_FIT"], "0")
                    else:
                        self.assertFalse(any(k.upper().startswith(("CODER_", "GGML_VK_")) for k in env))
                    self.assertEqual(cmd[cmd.index("-m") + 1], str(args.model.resolve()))
                    self.assertEqual(cmd[cmd.index("-c") + 1], "32768")
                    self.assertEqual(cmd[cmd.index("--port") + 1], "9001")
                    draft = {"-ctkd": "q4_0", "-ctvd": "q4_0", "--spec-type": "draft-dflash2",
                             "-md": str(args.draft.resolve()), "-ngld": "99",
                             "--spec-draft-n-max": str(cap), "--spec-draft-sampling": "greedy"}
                    for key, value in draft.items():
                        if cap is None:
                            self.assertNotIn(key, cmd)
                        else:
                            idx = cmd.index(key)
                            self.assertEqual(cmd[idx+1], value)
                            del cmd[idx:idx+2]
                    self.assertEqual(cmd[1:], plain[1:])


class RequestTests(unittest.TestCase):
    def test_payloads_and_prefix(self):
        cases = list(workloads.tasks())
        self.assertEqual(len({case[0] for case in cases}), 15)
        self.assertEqual(sum(case[3] is not None for case in cases), 10)
        for case in cases:
            name, group, prompt, _, limit, stops = case
            with self.subTest(name=name):
                self.assertEqual(json.loads(compare.payload_for(case)), dict(
                    prompt=prompt, n_predict=limit, temperature=0, seed=42, stop=stops,
                    stream=True, cache_prompt=group in ("prefill", "follow")))
        long = [case for case in cases if case[1] in ("prefill", "follow")]
        self.assertEqual([case[1] for case in long], ["prefill", "follow", "follow", "follow"])
        self.assertEqual(len({case[2].split("问题：")[0] for case in long}), 1)
        self.assertEqual([case[3] for case in long], ["57318", "94627", "38152", "57318"])

    def test_reference_checks(self):
        check = workloads.correct
        cases = {x[0]: x[3] for x in workloads.tasks()}
        self.assertIsNone(check("daily", "free text", cases["daily"]))
        self.assertTrue(check("ids", " A17、D09\n", cases["ids"]))
        self.assertFalse(check("ids", "D09、A17", cases["ids"]))
        self.assertFalse(check("market", cases["market"].replace("西门", "南门"), cases["market"]))
        py, cpp = cases["invoice"], cases["lock"]
        self.assertTrue(check("invoice", py.replace("return 0, 0, 0", "return (0, 0, 0)"), py))
        self.assertFalse(check("invoice", py.replace("//", "/"), py))
        self.assertFalse(check("invoice", "def invalid(", py))
        self.assertTrue(check("lock", cpp.replace("guard(mu_)", "guard( mu_ )"), cpp))
        self.assertFalse(check("lock", cpp.replace("guard(mu_)", "guard(other_)"), cpp))

    def test_streamed_response_timing_and_hash(self):
        case = next(c for c in workloads.tasks() if c[0] == "ids")
        stats = dict(predicted_n=5, predicted_ms=200, draft_n=8, draft_n_accepted=3,
                     cache_n=0, prompt_n=32, prompt_ms=60)
        events = [{"content": ""}, {"content": "A17"}, {"content": "、D09", "stop": True,
                  "stop_type": "word", "stopping_word": "\n", "timings": stats}]
        client = Mock()
        client.open.return_value = io.BytesIO(b": ping\n\n" + b"".join(
            b"data: " + json.dumps(event).encode() + b"\n\n" for event in events))
        with patch.object(compare, "clock", side_effect=[10.0, 10.125, 10.3]):
            row = compare.measure(client, "http://localhost", case)
        self.assertEqual(row["stop_marker"], "newline")
        request = client.open.call_args.args[0]
        self.assertEqual(request.full_url, "http://localhost/completion")
        self.assertEqual(row["request"], sha256(request.data).hexdigest())
        self.assertEqual(row["output"], sha256("A17、D09".encode()).hexdigest())
        self.assertTrue(row["ok"])
        self.assertEqual((row["first_ms"], row["wall_ms"], row["decode_ms"]), (125, 300, 200))
        self.assertEqual((row["accepted"], row["proposed"]), (3, 8))
        self.assertNotIn("answer", row)

    def test_incomplete_stream_is_not_counted(self):
        client = Mock()
        client.open.return_value = io.BytesIO(b'data: {"content":"partial"}\n\ndata: [DONE]\n')
        with self.assertRaises(ValueError):
            compare.measure(client, "http://localhost", next(workloads.tasks()))


def fixture(profile):
    rows = []
    for i, case in enumerate(workloads.tasks(), 1):
        name, group, _, expected, limit, _ = case
        cached = 12000 if group == "follow" else 0
        n = limit if expected is None else min(i * 4, limit)
        passed = None if expected is None else True
        text = expected or name
        if profile == "b390" and name in ("lock", "daily"):
            text = "changed"
            passed = False if expected is not None else None
        rows.append(dict(name=name, group=group, limit=limit, n=n,
                         request=sha256(compare.payload_for(case)).hexdigest(),
                         output=sha256(text.encode()).hexdigest(), ok=passed,
                         cached=cached, prompt=12020 if group == "prefill" else 20,
                         pp_ms=25, first_ms=50+i, decode_ms=100*i*i, wall_ms=100*i*i+50,
                         accepted=0 if profile == "plain" else 1,
                         proposed=0 if profile == "plain" else 2*i, stop="limit" if n==limit else "word"))
    files = {key: sha256((key + profile).encode()).hexdigest()
             for key in ("llama-server.exe", "llama-server-impl.dll", "ggml-vulkan.dll")}
    return dict(profile=profile, ctx=32768, version=compare.run.version(), complete=True,
                ready_s=2, rows=rows, files=files)


class ReportTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.directory = Path(folder.name)
        self.write("plain", fixture("plain"))

    def write(self, profile, data):
        (self.directory / (profile + ".json")).write_text(json.dumps(data), encoding="utf8")

    def test_aggregates_use_totals_and_distinguish_unscored(self):
        self.write("b390", fixture("b390"))
        result = report.analyze(report.inputs(self.directory))
        self.assertEqual(result["baseline"], "plain")
        groups = result["groups"]
        self.assertIsNone(groups["all"]["plain"]["acceptance_pct"])
        short = groups["short"]["b390"]
        self.assertEqual(short["tps"], 1000 * (4 + 8) / (100 + 400))
        self.assertAlmostEqual(short["acceptance_pct"], 100 * 2 / (2 + 4))
        self.assertEqual((short["first_ms"], short["wall_s"], short["pp_ms"]), (51.5, 0.6, 50))
        self.assertEqual(groups["follow"]["b390"]["cached"], 36000)
        self.assertEqual(groups["fixed"]["b390"]["tokens"], 5 * 64)
        self.assertEqual(groups["fixed"]["b390"]["scored"], 0)
        all_rows = groups["all"]["b390"]
        self.assertEqual((all_rows["cases"], all_rows["passed"], all_rows["scored"]), (15, 9, 10))
        self.assertEqual(all_rows["failed"], ["lock"])
        self.assertEqual(all_rows["changed"], ["daily", "lock"])
        with redirect_stdout(io.StringIO()) as output:
            report.markdown(result)
        self.assertIn("9/10", output.getvalue())

    def test_reject_incomplete_or_mismatched_pair(self):
        with self.assertRaises(ValueError):
            report.inputs(self.directory)
        for field, bad in (("complete", False), ("profile", "stock15"), ("ctx", 65536),
                           ("version", "different"), ("ready_s", -1), ("rows", [])):
            with self.subTest(field=field):
                run = fixture("b390")
                run[field] = bad
                self.write("b390", run)
                with self.assertRaises(ValueError):
                    report.inputs(self.directory)

    def test_reject_corrupt_metrics_or_inconsistent_requests(self):
        for name, changes in (
            ("notice", dict(request="0"*64)), ("notice", dict(output="bad")),
            ("notice", dict(prompt=21)), ("notice", dict(ok=None)), ("notice", dict(limit=30)),
            ("notice", dict(accepted=3)), ("notice", dict(proposed=-1)), ("notice", dict(n=0)),
            ("notice", dict(first_ms=999)), ("notice", dict(decode_ms=float("nan"))),
            ("notice", dict(pp_ms=0)), ("notice", dict(wall_ms=float("inf"))),
            ("daily", dict(n=63)), ("daily", dict(ok=True)),
            ("key1", dict(cached=0, prompt=12020)),
        ):
            with self.subTest(name=name, changes=changes):
                run = fixture("b390")
                next(row for row in run["rows"] if row["name"] == name).update(changes)
                self.write("b390", run)
                with self.assertRaises(ValueError):
                    report.inputs(self.directory)

    def test_reject_non_drafting_speculative_run(self):
        run = fixture("stock3")
        for row in run["rows"]:
            row.update(proposed=0, accepted=0)
        self.write("stock3", run)
        with self.assertRaises(ValueError):
            report.inputs(self.directory)


if __name__ == "__main__":
    unittest.main()
