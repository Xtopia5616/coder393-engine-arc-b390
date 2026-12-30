"""Model installation checks without network traffic or actual model files."""
from contextlib import redirect_stdout
import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import call, patch

from launcher import run
from scripts import models
from scripts.models import ensure


class SelectionTests(unittest.TestCase):
    def test_only_the_selected_target_and_shared_draft_are_requested(self):
        for args, key, path in [([], "target", run.MODEL), (["--spellbreak"], "spellbreak", run.SPELLBREAK)]:
            with self.subTest(key=key), patch.object(models, "ensure") as ensure_file, \
                    redirect_stdout(io.StringIO()):
                self.assertEqual(models.main(["--download", *args]), 0)
                self.assertEqual(ensure_file.call_args_list, [
                    call(path, models.FILES[key], True),
                    call(run.DRAFT, models.FILES["draft"], True),
                ])

    def test_custom_paths_select_the_correct_hash_without_downloading(self):
        for args, key in [([], "target"), (["--spellbreak"], "spellbreak")]:
            with self.subTest(key=key), patch.object(models, "ensure") as ensure_file, \
                    redirect_stdout(io.StringIO()):
                self.assertEqual(models.main([*args, "--model", "my model.gguf", "--draft", "my draft.gguf"]), 0)
                self.assertEqual(ensure_file.call_args_list, [
                    call(Path("my model.gguf"), models.FILES[key], False),
                    call(Path("my draft.gguf"), models.FILES["draft"], False),
                ])

    def test_spellbreak_has_its_own_pinned_q3(self):
        url, size, digest = models.FILES["spellbreak"]
        self.assertIn("/resolve/3b50624f52d505d380af200c23b3b8419ad6ce19/", url)
        self.assertTrue(url.endswith("-Spellbreak-Q3_LynnStyle.gguf"))
        self.assertEqual(size, run.SPELLBREAK_SIZE)
        self.assertEqual(digest, "7cf54af65ddd287470af3c6f319779345a60074b2ae83c499b033017fedea2e9")
        self.assertNotEqual(digest, models.FILES["target"][2])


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
