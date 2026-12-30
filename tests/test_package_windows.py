"""Offline checks for the Windows ZIP using synthetic binaries and Python files."""
from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from scripts import package_windows as pack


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

    def test_bundle_contents_and_checksums(self):
        (self.build_bin / "unrelated.dll").write_bytes(b"extra")
        (self.runtime / "private.txt").write_bytes(b"private")
        out = self.root / "dist"
        self.make_package(out)
        target, = out.glob("*.zip")
        expected = f"{sha256(target.read_bytes()).hexdigest()}  {target.name}\n"
        self.assertEqual(Path(str(target) + ".sha256").read_bytes(), expected.encode())
        folder = f"coder393-b390-v{pack.run.version()}/"
        with ZipFile(target) as archive:
            names = {*pack.APP_FILES, *pack.WINDOWS_FILES, "launcher/portable.py", "python/python.exe",
                     "models/README.txt", "licenses/third-party/notice.txt"}
            names.update("runtime/" + name for name in pack.BINARIES)
            self.assertCountEqual(archive.namelist(), [folder + n for n in names | {"SHA256SUMS.txt"}])
            manifest = "".join(f"{sha256(archive.read(folder + n)).hexdigest()}  {n}\n"
                               for n in sorted(names))
            self.assertEqual(archive.read(folder + "SHA256SUMS.txt"), manifest.encode())

    def test_existing_zip_or_checksum_is_preserved(self):
        for suffix in (".zip", ".zip.sha256"):
            with self.subTest(suffix=suffix):
                out = self.root / ("dist" + suffix)
                out.mkdir()
                saved = out / f"coder393-on-intel-arc-b390-v{pack.run.version()}-windows-x64{suffix}"
                saved.write_bytes(b"original")
                with self.assertRaises(FileExistsError):
                    self.make_package(out)
                self.assertEqual(list(out.iterdir()), [saved])
                self.assertEqual(saved.read_bytes(), b"original")
