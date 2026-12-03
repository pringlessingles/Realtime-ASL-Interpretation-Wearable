"""Retain Ollama server diagnostics while preserving the plain-word fallback."""
import contextlib
import io
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gloss_to_sentence import gloss_to_sentence


class OllamaErrorTests(unittest.TestCase):
    def test_http_500_logs_server_reason_and_keeps_words(self):
        error = HTTPError(
            "http://localhost:11434/api/chat", 500, "Internal Server Error", {},
            io.BytesIO(b'{"error":"model requires more system memory"}'),
        )
        stderr = io.StringIO()
        with patch("urllib.request.urlopen", side_effect=error), contextlib.redirect_stderr(stderr):
            result = gloss_to_sentence(["cant", "breathe"], host="http://localhost:11434")
        self.assertEqual(result, "can't breathe")
        self.assertIn("model requires more system memory", stderr.getvalue())
        self.assertIn("HTTP 500", stderr.getvalue())

    def test_non_json_error_body_remains_readable(self):
        error = HTTPError(
            "http://localhost/api/chat", 500, "Internal Server Error", {},
            io.BytesIO(b"runner exited\nload failed"),
        )
        stderr = io.StringIO()
        with patch("urllib.request.urlopen", side_effect=error), contextlib.redirect_stderr(stderr):
            self.assertEqual(gloss_to_sentence(["need", "help"]), "need help")
        self.assertIn("runner exited load failed", stderr.getvalue())
