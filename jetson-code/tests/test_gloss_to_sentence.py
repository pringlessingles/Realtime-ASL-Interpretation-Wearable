"""Retain Ollama server diagnostics while preserving the plain-word fallback."""
import contextlib
import io
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gloss_to_sentence import gloss_to_sentence, preload_ollama


class OllamaErrorTests(unittest.TestCase):
    def test_preload_has_no_prompt_and_matches_generation_context(self):
        requests = []
        def respond(request, timeout):
            body = json.loads(request.data)
            requests.append((body, timeout))
            return io.StringIO(json.dumps({"done": True, "message": {"content": "I need help."}}))
        with patch.dict("os.environ", {"OLLAMA_NUM_CTX": "2048"}):
            with patch("urllib.request.urlopen", side_effect=respond):
                self.assertTrue(preload_ollama())
                self.assertEqual(gloss_to_sentence(["need", "help"]), "I need help.")
        self.assertEqual(requests[0][0]["messages"], [])
        self.assertEqual(requests[0][0]["options"], requests[1][0]["options"])
        self.assertEqual([timeout for _, timeout in requests], [20.0, 20.0])
        self.assertEqual(requests[0][0]["options"]["num_ctx"], 2048)

    def test_preload_timeout_is_not_reported_as_ready(self):
        with patch("urllib.request.urlopen", side_effect=TimeoutError("timed out")):
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertFalse(preload_ollama())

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
