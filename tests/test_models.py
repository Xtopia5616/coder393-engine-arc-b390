"""Model installation checks without network traffic or actual model files."""
import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from scripts.models import ensure


class InstallationTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.path = Path(workspace.name) / "target.gguf"
        self.spec = ("https://example.invalid/target", 4, hashlib.sha256(b"GGUF").hexdigest())

    def test_verify_only(self):
        with patch("urllib.request.urlopen") as fetch:
            with self.assertRaises(FileNotFoundError):
                ensure(self.path, self.spec, False)
            fetch.assert_not_called()

    def test_preserve_user_file(self):
        self.path.write_bytes(b"safe")
        with self.assertRaises(ValueError):
            ensure(self.path, self.spec, True)
        self.assertEqual(self.path.read_bytes(), b"safe")

    def test_bad_download(self):
        for content in (b"", b"bad!", b"GGUF-more"):
            with patch("urllib.request.urlopen", return_value=io.BytesIO(content)):
                with self.assertRaises(ValueError):
                    ensure(self.path, self.spec, True)
            self.assertEqual(list(self.path.parent.iterdir()), [])

    def test_verified_download(self):
        with patch("urllib.request.urlopen", return_value=io.BytesIO(b"GGUF")) as fetch:
            ensure(self.path, self.spec, True)
            ensure(self.path, self.spec, True)
            fetch.assert_called_once()
        self.assertEqual(self.path.read_bytes(), b"GGUF")
