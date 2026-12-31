"""Offline checks for Coder393 Vulkan + DFlash2 for Intel Arc B390."""

from contextlib import redirect_stderr, redirect_stdout
import errno
import hashlib
import io
import json
from pathlib import Path
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

from launcher import ram_guard, run


class ProfileTests(unittest.TestCase):
    def test_daily_defaults(self):
        cmd, env = run.command()
        self.assertEqual(Path(cmd[0]), run.ROOT / "runtime" / "llama-server.exe")
        self.assertNotIn("--cache-disk", cmd)
        expected = {
            "-m": str(run.MODEL), "-md": str(run.DRAFT),
            "--host": "127.0.0.1", "--port": "8093", "-np": "1", "-c": "131072",
            "--cache-ram": "1024", "--ctx-checkpoints": "6",
            "--spec-type": "draft-dflash2", "--spec-draft-sampling": "greedy",
            "--spec-draft-n-max": "15", "-b": "512", "-ub": "512",
            "-ctk": "q4_0", "-ctv": "q4_0", "-ctkd": "q4_0", "-ctvd": "q4_0",
        }
        for option, value in expected.items():
            with self.subTest(option=option):
                self.assertEqual(cmd.count(option), 1)
                self.assertEqual(cmd[cmd.index(option) + 1], value)
        self.assertIn("--cache-prompt", cmd)
        self.assertEqual(env["CODER_V55_FIT"], "0")
        self.assertEqual(env["CODER_V55_FIRST"].split(","), ["0"] * 15)
        self.assertEqual(len(env["CODER_V55_LATER"].split(",")), 15)
        self.assertNotIn("CODER_V3_TRACE", env)
        self.assertEqual(Path(env["CODER_VK_CACHE_PATH"]), run.SERVER.with_name("vk_pipeline_cache.bin"))

    def test_frozen_engine_profile(self):
        # Digest over the daily environment, excluding the local pipeline-cache path.
        _, env = run.command()
        frozen = {k: v for k, v in env.items()
                  if k.startswith(run.PROFILE_PREFIXES) and k != "CODER_VK_CACHE_PATH"}
        digest = hashlib.sha256(json.dumps(frozen, sort_keys=True).encode()).hexdigest()
        self.assertEqual(digest, "5aca6b4891c1a3404ed49e48a59ec463792244f19d0a955fc9fed551361dcd7e")

    def test_spellbreak_uses_the_shared_draft_and_only_its_own_overrides(self):
        with patch.dict(os.environ, {"CODER_B390_LINE_EOM": "0"}):
            base, env = run.command()
            cmd, merged = run.command(spellbreak=True)
        self.assertNotIn("--alias", base)
        self.assertNotIn("--override-kv", base)
        self.assertNotIn("CODER_B390_LINE_EOM", env)
        self.assertEqual(merged, {**env, "CODER_B390_LINE_EOM": "1"})
        base[base.index("-m") + 1] = str(run.ROOT / "models" / "spellbreak.gguf")
        self.assertEqual(cmd, base + [
            "--override-kv", "general.name=str:Muse-Glimmer-1.5-30B-Coder393-EfficientThink",
            "--alias", "Coder393-Spellbreak",
        ])

    def test_custom_paths_port_context_and_cache(self):
        folder = Path("demo build").resolve()
        for size in run.CONTEXTS:
            with self.subTest(size=size):
                cmd, env = run.command(server=folder / "server.exe", model=folder / "a.gguf",
                                       draft=folder / "b.gguf", port=8112, context=size,
                                       disk_cache=folder / "cache", trace=True)
                self.assertEqual(cmd[0], str(folder / "server.exe"))
                self.assertEqual(cmd[2], str(folder / "a.gguf"))
                self.assertEqual(cmd[cmd.index("-md") + 1], str(folder / "b.gguf"))
                self.assertEqual(cmd[cmd.index("-c") + 1], str(size))
                self.assertEqual(cmd[cmd.index("--port") + 1], "8112")
                self.assertEqual(cmd[cmd.index("--cache-disk") + 1], str(folder / "cache"))
                self.assertEqual(env["CODER_V3_TRACE"], "1")
                self.assertEqual(env["CODER_VK_CACHE_PATH"], str(folder / "vk_pipeline_cache.bin"))

    def test_prompt_cache_budget_preserves_context_and_decode_profile(self):
        for slots in run.SLOTS:
            with self.subTest(slots=slots):
                base, env = run.command(slots=slots)
                self.assertEqual(run.parser().parse_args([]).cache_ram, 1024)
                for budget in run.CACHE_RAM_MIB:
                    parsed = run.parser().parse_args(["--cache-ram", str(budget)])
                    cmd, settings = run.command(slots=slots, cache_ram=parsed.cache_ram)
                    expected = list(base)
                    expected[base.index("--cache-ram") + 1] = str(budget)
                    self.assertEqual(cmd, expected)
                    self.assertEqual(settings, env)
        for invalid in (True, -1, 0, 512.0, "512", 2048):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "budget"):
                run.command(cache_ram=invalid)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            run.parser().parse_args(["--cache-ram", "-1"])

    def test_invalid_parameters(self):
        for params in ({"port": 0}, {"port": 65536}, {"context": 2048}):
            with self.subTest(**params), self.assertRaises(ValueError):
                run.command(**params)

    def test_external_overrides_are_isolated(self):
        outside = {"LLAMA_ARG_HOST": "0.0.0.0", "GGML_VK_MAX_NODES_PER_SUBMIT": "1",
                   "CODER_V55_FIT": "1", "CODER_V3_TRACE": "1", "EXAMPLE_VARIABLE": "kept"}
        with patch.dict(os.environ, outside):
            _, env = run.command()
            self.assertNotIn("LLAMA_ARG_HOST", env)
            self.assertNotIn("CODER_V3_TRACE", env)
            self.assertEqual(env["GGML_VK_MAX_NODES_PER_SUBMIT"], "4000")
            self.assertEqual(env["CODER_V55_FIT"], "0")
            self.assertEqual(env["EXAMPLE_VARIABLE"], "kept")
            self.assertEqual(os.environ["CODER_V55_FIT"], "1")


class CommandLineTests(unittest.TestCase):
    def test_spellbreak_preview_and_custom_model(self):
        self.assertIsNone(run.parser().parse_args([]).model)
        custom = Path("my weights") / "merged.gguf"
        for args, selected in [([], run.SPELLBREAK), (["--model", str(custom)], custom.resolve())]:
            out = io.StringIO()
            with self.subTest(args=args), patch.object(run, "run_service") as start, \
                    patch.object(run, "validate_files") as check, redirect_stdout(out):
                self.assertEqual(run.main(["--spellbreak", "--dry-run", *args]), 0)
                check.assert_not_called()
                start.assert_not_called()
                self.assertIn(str(selected), out.getvalue())
                self.assertIn("--alias Coder393-Spellbreak", out.getvalue())
                self.assertIn('"CODER_B390_LINE_EOM": "1"', out.getvalue())

    def test_spellbreak_size_check_for_check_and_live_commands(self):
        cmd, _ = run.command(spellbreak=True, model="custom.gguf")
        with patch.object(Path, "is_file", return_value=True), \
                patch.object(Path, "open", side_effect=lambda *args: io.BytesIO(b"GGUF"+run._SPELLBREAK_FIELD)), \
                patch.object(Path, "stat") as stat:
            for full in (False, True):
                with self.subTest(full=full):
                    stat.return_value.st_size = 4
                    with self.assertRaisesRegex(ValueError, "Spellbreak Q3"):
                        run.validate_files(cmd, full=full)
                    stat.return_value.st_size = 13813944800
                    run.validate_files(cmd, full=full)

    def test_same_size_original_cannot_silently_use_the_merge_profile(self):
        cmd, _ = run.command(spellbreak=True)
        with patch.object(Path, "is_file", return_value=True), patch.object(Path, "stat") as st:
            st.return_value.st_size = run.SPELLBREAK_SIZE
            with patch.object(Path, "open", side_effect=lambda *args: io.BytesIO(b"GGUF\x03\0\0\0")):
                with self.assertRaisesRegex(ValueError, "Spellbreak Q3 metadata"):
                    run.validate_files(cmd)
            original, _ = run.command()
            with patch.object(Path, "open", side_effect=lambda *args: io.BytesIO(b"GGUF"+run._SPELLBREAK_FIELD)):
                with self.assertRaisesRegex(ValueError, "--spellbreak"):
                    run.validate_files(original)

    def test_occupied_port_is_actionable_and_other_bind_errors_propagate(self):
        cmd, env = run.command(port=8123)
        with patch.object(sys, "platform", "win32"), patch.object(run.socket, "socket") as sock, \
                patch.object(run, "monitor") as monitor:
            bind = sock.return_value.__enter__.return_value.bind
            win_error = OSError("WinSock")
            win_error.winerror = 10048
            for error in (win_error, OSError(errno.EADDRINUSE, "busy")):
                bind.side_effect = error
                with self.assertRaisesRegex(OSError, r"Port 8123 is already in use.*Ctrl\+C"):
                    run.run_service(cmd, env)
            denied = PermissionError(errno.EACCES, "denied")
            bind.side_effect = denied
            with self.assertRaises(PermissionError) as caught:
                run.run_service(cmd, env)
            self.assertIs(caught.exception, denied)
            monitor.assert_not_called()

    def test_preview_never_starts_server_or_dumps_parent_environment(self):
        out = io.StringIO()
        with patch.dict(os.environ, {"EXAMPLE_VARIABLE": "private-test-value"}), \
                patch.object(run, "run_service") as start, \
                patch.object(run, "validate_files") as check, redirect_stdout(out):
            self.assertEqual(run.main(["--dry-run"]), 0)
        self.assertNotIn("private-test-value", out.getvalue())
        self.assertIn("Coder393 Vulkan + DFlash2 for Intel Arc B390", out.getvalue())
        self.assertIn("127.0.0.1:8093", out.getvalue())
        self.assertIn(run.version(), out.getvalue())
        check.assert_not_called()
        start.assert_not_called()

    def test_file_checks_and_preview_have_no_cache_side_effects(self):
        with tempfile.TemporaryDirectory(prefix="server files ") as tmp, \
                patch.object(run, "run_service") as start, \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            folder = Path(tmp)
            server, dll = folder / "llama-server.exe", folder / "ggml-vulkan.dll"
            model, draft, cache = folder / "target.gguf", folder / "draft.gguf", folder / "cache"
            args = ["--server", str(server), "--model", str(model), "--draft", str(draft),
                    "--disk-cache", str(cache)]
            self.assertEqual(run.main(args + ["--dry-run"]), 0)
            self.assertEqual(run.main(args + ["--check"]), 1)
            server.touch()
            dll.touch()
            model.write_bytes(b"GGUF")
            draft.write_bytes(b"GGUF")
            self.assertEqual(run.main(args + ["--check"]), 1)
            for name in run.RUNTIME_LIBS:
                (folder / name).touch()
            draft.write_bytes(b"invalid")
            self.assertEqual(run.main(args + ["--check"]), 1)
            draft.write_bytes(b"GGUF")
            self.assertEqual(run.main(args + ["--check"]), 0)
            self.assertFalse(cache.exists())
            start.assert_not_called()


class MemoryAndShutdownTests(unittest.TestCase):
    def test_low_memory_signal_only_changes_frequency(self):
        guard = ram_guard.MemoryGuard()
        out = io.StringIO()
        with redirect_stderr(out):
            self.assertEqual(guard.check(2048, False), 0.2)
            self.assertEqual(guard.check(2048, True), 0.05)
            self.assertEqual(guard.check(1024, True), 0.05)
            self.assertEqual(guard.check(256, False), 0.05)
            self.assertEqual(guard.check(1024, False), 0.2)
            for low in (True, False):
                with self.assertRaises(MemoryError):
                    guard.check(255, low)
        self.assertEqual(out.getvalue().count("warning"), 1)

    @unittest.skipUnless(sys.platform == "win32", "Windows RAM status API")
    def test_windows_status_api(self):
        with ram_guard.monitor() as sample:
            self.assertIn(sample(), (0.05, 0.2))

    def test_guard_keeps_sampling_on_interrupt(self):
        proc = Mock()
        proc.poll.return_value = None
        proc.wait.side_effect = [KeyboardInterrupt, subprocess.TimeoutExpired("server", 0.2), 0]
        sample = Mock(return_value=0.2)
        with patch.object(signal, "CTRL_BREAK_EVENT", 1, create=True), redirect_stdout(io.StringIO()):
            self.assertEqual(run.wait_for_server(proc, sample), 0)
        proc.send_signal.assert_called_once_with(1)
        self.assertEqual(sample.call_count, 3)

    def test_guard_stops_without_waiting_below_floor(self):
        proc = Mock()
        proc.poll.return_value = None
        with self.assertRaises(MemoryError):
            run.wait_for_server(proc, Mock(side_effect=MemoryError))
        proc.wait.assert_not_called()


if __name__ == "__main__":
    unittest.main()
