"""Host lifecycle tests; no Docker, network access or poweroff is performed."""

import subprocess
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import asl_runtime as runtime


class RuntimeTests(unittest.TestCase):
    @patch.object(runtime, "run_command")
    def test_shutdown_defaults_to_no_actions(self, run):
        self.assertTrue(runtime.shutdown())
        run.assert_not_called()

    @patch.object(runtime, "run_command", return_value=True)
    def test_shutdown_order_and_timeouts(self, run):
        self.assertTrue(runtime.shutdown(execute=True))
        self.assertEqual(run.call_args_list, [
            call(["systemctl", "stop", "asl-infer.service"], 40),
            call(["docker", "stop", "--time", "10", "asl_infer"], 20),
            call(["nmcli", "--wait", "10", "connection", "down", "ASLHotspot"], 15),
            call(["systemctl", "poweroff"], 15),
        ])

    @patch.object(runtime, "run_command", side_effect=[False, False, False, True])
    def test_cleanup_failure_still_requests_poweroff(self, run):
        self.assertTrue(runtime.shutdown(execute=True))
        self.assertEqual(run.call_args.args[0], ["systemctl", "poweroff"])

    @patch.object(runtime, "run_command", side_effect=[True, True, True, False])
    def test_failed_poweroff_reported(self, _run):
        self.assertFalse(runtime.shutdown(execute=True))

    @patch.object(runtime.subprocess, "run", side_effect=subprocess.TimeoutExpired("docker", 20))
    def test_command_timeout_is_bounded_failure(self, _run):
        self.assertFalse(runtime.stop_container())

    @patch.object(runtime.subprocess, "run", side_effect=FileNotFoundError("docker"))
    def test_missing_command_is_bounded_failure(self, _run):
        self.assertFalse(runtime.stop_container())

    @patch.object(runtime.os, "execvp")
    @patch.object(runtime, "wait_for_ollama")
    @patch.object(runtime, "run_command")
    def test_start_waits_in_order_and_uses_exact_model(self, run, ready, execute):
        order = Mock()
        order.attach_mock(run, "run")
        order.attach_mock(ready, "ready")
        order.attach_mock(execute, "execute")
        runtime.start_app()
        self.assertEqual([entry[0] for entry in order.mock_calls], ["run", "run", "ready", "execute"])
        command = execute.call_args.args[1]
        self.assertIn("MODEL_PATH=" + runtime.APP_ENV["MODEL_PATH"], command)
        self.assertIn("PREVIEW_LANDMARKS=1", command)
        self.assertIn("OLLAMA_HOST_URL=http://127.0.0.1:11434", command)
        self.assertEqual(command[-4:], ["asl_infer", "python3", "-u", "main.py"])

    @patch.object(runtime.os, "execvp")
    @patch.dict(runtime.os.environ, {"LANDMARK_BACKEND": "tasks-gpu"})
    @patch.object(runtime, "wait_for_ollama")
    @patch.object(runtime, "run_command")
    def test_gpu_boot_uses_overlay_interpreter(self, _run, _ready, execute):
        runtime.start_app()
        command = execute.call_args.args[1]
        self.assertIn("LANDMARK_BACKEND=tasks-gpu", command)
        self.assertEqual(command[-4:], ["asl_infer", "/opt/asl-mp-tasks/bin/python", "-u", "main.py"])

    @patch.object(runtime.os, "execvp")
    @patch.object(runtime, "wait_for_ollama", side_effect=RuntimeError("not ready"))
    @patch.object(runtime, "run_command")
    def test_no_launch_before_ollama_ready(self, _run, _ready, execute):
        with self.assertRaises(RuntimeError):
            runtime.start_app()
        execute.assert_not_called()


if __name__ == "__main__":
    unittest.main()
