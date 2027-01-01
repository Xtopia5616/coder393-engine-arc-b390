"""Offline checks for the Windows ZIP using synthetic binaries and Python files."""
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import venv
from zipfile import ZipFile

from scripts import package_windows as pack
from scripts.runtime_notices import _vulkan_notice


class WindowsPackageTests(unittest.TestCase):
    def setUp(self):
        workspace = TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        self.python = self.root / pack.PYTHON_ZIP
        self.build_bin = self.root / "cmake" / "bin"
        self.runtime = self.root / "runtime"
        for directory in (self.build_bin, self.runtime):
            directory.mkdir(parents=True)
            for name in pack.BINARIES:
                (directory / name).write_bytes(b"MZ" + name.encode())
        server = patch.object(pack.run, "SERVER", self.runtime / "llama-server.exe")
        server.start()
        self.addCleanup(server.stop)

    def test_reject_unsafe_paths_and_private_data(self):
        for name in ("../escape", "x/../y", "/absolute", r"x\y", "C:/file", "x//y",
                     "model.GGUF", "server.log", "cache.bin", "debug.pdb", "a.partial"):
            with self.subTest(name=name), self.assertRaises(ValueError):
                pack.archive_bytes({name: b"private"}, "app")

    def test_reject_unverified_python_before_unpacking(self):
        self.python.write_bytes(b"unexpected payload")
        with self.assertRaisesRegex(ValueError, "Unexpected Python distribution"):
            pack.embedded_python(self.python)

    def test_preserve_vulkan_license_choice_and_reject_unknown_labels(self):
        path = self.root / "vk_platform.h"
        for license_id in ("Apache-2.0", "Apache-2.0 OR MIT", "MIT", "Apache-2.0 WITH something"):
            with self.subTest(license_id=license_id):
                text = f"/*\n** Copyright 2025\n** SPDX-License-Identifier: {license_id}\n*/\n"
                path.write_bytes((text + "#define VK\n").encode())
                if license_id in ("Apache-2.0", "Apache-2.0 OR MIT"):
                    self.assertEqual(_vulkan_notice(path), text.encode())
                else:
                    with self.assertRaises(ValueError):
                        _vulkan_notice(path)

    def test_reject_mixed_runtime(self):
        (self.runtime / "ggml-vulkan.dll").write_bytes(b"MZolder build")
        with self.assertRaisesRegex(ValueError, "ggml-vulkan"):
            pack.add_build({}, self.root)

    def make_package(self, out):
        with ZipFile(self.python, "w") as archive:
            archive.writestr("python.exe", b"MZpython")
        notice = self.root / "notice.txt"
        notice.write_bytes(b"third-party license")
        with (patch.object(pack, "PYTHON_SHA256", sha256(self.python.read_bytes()).hexdigest()),
              patch.object(pack, "export_notices", return_value=[notice]), redirect_stdout(StringIO())):
            pack.package(self.root, self.python, out)

    def test_packaged_diagnostics_start_without_source_tree_or_site_packages(self):
        out = self.root / "commands"
        self.make_package(out)
        target, = out.glob("*.zip")
        with ZipFile(target) as archive:
            archive.extractall(out)
        scripts = out/"coder393-engine-arc-b390"/"scripts"
        for name in ("concurrency", "disk_reuse", "warm_peers", "report_parallel",
                     "resident", "cache_rotation", "batch_probe", "admission", "byte_scores",
                     "turn_edges", "turn_work", "warm_switch", "draft_edges",
                     "prefill", "compare", "smoke", "models", "check_lines"):
            with self.subTest(name=name):
                result = subprocess.run([sys.executable, "-I", "-S", "-B", str(scripts/(name+".py")), "--help"],
                                        cwd=self.root, capture_output=True, timeout=20)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn(b"--help", result.stdout)

    def test_bundle_contents_and_checksums(self):
        (self.build_bin / "unrelated.dll").write_bytes(b"extra")
        (self.runtime / "private.txt").write_bytes(b"private")
        out = self.root / "dist"
        self.make_package(out)
        target, = out.glob("*.zip")
        expected = f"{sha256(target.read_bytes()).hexdigest()}  {target.name}\n"
        self.assertEqual(Path(str(target) + ".sha256").read_bytes(), expected.encode())
        folder = "coder393-engine-arc-b390/"
        with ZipFile(target) as archive:
            names = {*pack.APP_FILES, *pack.WINDOWS_FILES, "launcher/portable.py", "python/python.exe",
                     "models/README.txt", "licenses/third-party/notice.txt"}
            names.update("runtime/" + name for name in pack.BINARIES)
            self.assertCountEqual(archive.namelist(), [folder + n for n in names | {"SHA256SUMS.txt"}])
            for name in ("start.cmd", "start-spellbreak.cmd", "download-models.cmd",
                         "download-spellbreak.cmd", "prefill-test.cmd"):
                script = archive.read(folder + name)
                self.assertIn(b"\r\n", script)
                self.assertNotIn(b"\n", script.replace(b"\r\n", b""))
                self.assertIn(b'"%~dp0python\\python.exe"', script)
            note = archive.read(folder + "models/README.txt")
            for model in ("target", "spellbreak", "draft"):
                self.assertIn((model + ".gguf").encode(), note)
            manifest = "".join(f"{sha256(archive.read(folder + n)).hexdigest()}  {n}\n"
                               for n in sorted(names))
            self.assertEqual(archive.read(folder + "SHA256SUMS.txt"), manifest.encode())

    def test_existing_zip_or_checksum_is_preserved(self):
        for suffix in (".zip", ".zip.sha256"):
            with self.subTest(suffix=suffix):
                out = self.root / ("dist" + suffix)
                out.mkdir()
                saved = out / f"coder393-engine-arc-b390-v{pack.run.version()}-windows-x64{suffix}"
                saved.write_bytes(b"original")
                with self.assertRaises(FileExistsError):
                    self.make_package(out)
                self.assertEqual(list(out.iterdir()), [saved])
                self.assertEqual(saved.read_bytes(), b"original")


@unittest.skipUnless(os.name == "nt", "Requires Windows cmd.exe")
class ShortcutTests(unittest.TestCase):
    def setUp(self):
        workspace = TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.app = Path(workspace.name) / "模型 测试 & !"
        self.windows = pack.ROOT / "packaging" / "windows"
        # Exercise the real batch files with a local interpreter. No network or server is required.
        venv.EnvBuilder(with_pip=False).create(self.app)
        (self.app / "python").mkdir()
        shutil.copyfile(self.app / "Scripts/python.exe", self.app / "python/python.exe")
        for name in ("VERSION", "launcher/run.py", "launcher/profile.json", "launcher/ram_guard.py",
                     "launcher/__init__.py"):
            (self.app / name).parent.mkdir(exist_ok=True)
            shutil.copyfile(pack.ROOT / name, self.app / name)
        shutil.copyfile(self.windows / "portable.py", self.app / "launcher/portable.py")

    def invoke(self, base, script, *args):
        shutil.copyfile(base / script, self.app / script)
        env = dict(os.environ, PATH=str(self.app / "Scripts") + os.pathsep + os.environ["PATH"])
        return subprocess.run([os.environ["COMSPEC"], "/d", "/c", script, *args], cwd=self.app, env=env,
                              stdin=subprocess.DEVNULL, capture_output=True, timeout=15,
                              encoding="utf-8", errors="replace")

    def test_launch_shortcuts(self):
        for base in (pack.ROOT, self.windows):
            for script, model in (("start.cmd", "target.gguf"), ("start-spellbreak.cmd", "spellbreak.gguf")):
                with self.subTest(base=base, script=script):
                    result = self.invoke(base, script, "--dry-run")
                    self.assertEqual(result.returncode, 0, result.stderr)
                    # Windows runners can expose TEMP through its 8.3 alias.
                    # Compare against the absolute long path printed by the launcher.
                    self.assertIn(str((self.app / "models" / model).resolve()), result.stdout)
                    self.assertIn(str((self.app / "models/draft.gguf").resolve()), result.stdout)
                    self.assertEqual(self.invoke(base, script, "--check").returncode, 1)
                    self.assertEqual(self.invoke(base, script, "--bad-option").returncode, 2)
            result = self.invoke(base, "start-spellbreak.cmd", "--model", "合并 模型.gguf", "--dry-run")
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn(str((self.app / "合并 模型.gguf").resolve()), result.stdout)

    def test_download_shortcuts_forward_arguments_and_exit_status(self):
        (self.app / "scripts").mkdir(exist_ok=True)
        (self.app / "scripts/models.py").write_text(
            "import sys\nprint('ARGS', *sys.argv[1:])\nsys.exit(37)\n", encoding="utf-8")
        for script, expected in (("download-models.cmd", "--download"),
                                 ("download-spellbreak.cmd", "--download --spellbreak")):
            with self.subTest(script=script):
                result = self.invoke(self.windows, script, "--draft", "共享 草稿.gguf")
                self.assertEqual(result.returncode, 37, result.stderr)
                self.assertEqual(result.stdout.splitlines()[-1], f"ARGS {expected} --draft 共享 草稿.gguf")
