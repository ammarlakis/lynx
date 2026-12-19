"""Model installation should fail closed and remain usable offline."""

import hashlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.fetch_models import ensure


class DownloadTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "model.onnx"
        self.digest = hashlib.sha256(b"model").hexdigest()

    @patch("scripts.fetch_models.urlopen")
    def test_install_then_reuse_offline(self, request):
        request.return_value = io.BytesIO(b"model")
        for check in (False, True, False):
            ensure(self.path, "https://example.org/model", self.digest, check)
        request.assert_called_once()
        self.assertEqual(self.path.read_bytes(), b"model")

    @patch("scripts.fetch_models.urlopen")
    def test_invalid_download_leaves_no_files(self, request):
        request.return_value = io.BytesIO(b"truncated")
        with self.assertRaises(ValueError):
            ensure(self.path, "https://example.org/model", self.digest, False)
        self.assertEqual(list(self.path.parent.iterdir()), [])

    @patch("scripts.fetch_models.urlopen")
    def test_existing_mismatch_is_preserved(self, request):
        self.path.write_bytes(b"other")
        with self.assertRaises(ValueError):
            ensure(self.path, "https://example.org/model", self.digest, False)
        request.assert_not_called()
        self.assertEqual(self.path.read_bytes(), b"other")

    @patch("scripts.fetch_models.urlopen")
    def test_missing_offline_never_downloads(self, request):
        with self.assertRaises(FileNotFoundError):
            ensure(self.path, "https://example.org/model", self.digest, True)
        request.assert_not_called()
