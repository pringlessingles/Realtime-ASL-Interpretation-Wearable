#!/usr/bin/env python3
"""Host-side startup and bounded shutdown for the existing asl_infer container."""

import argparse
import json
import logging
import os
import subprocess
import time
import urllib.error
import urllib.request

LOG = logging.getLogger("asl-runtime")
CONTAINER = os.getenv("ASL_CONTAINER", "asl_infer")
APP_ENV = {
    "PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION": "python",
    "MODEL_PATH": "/workspace/group-project-team-narm/jetson-code/models/asl_36word_old/asl_36word_old.h5",
    "FRAME_STRIDE": "1",
    "QUALITY_GATE": "0",
    "REQUIRE_CURRENT_HAND": "1",
    "PREVIEW_HTTP": "1",
    "PREVIEW_PORT": "8000",
    "PREVIEW_LANDMARKS": "1",
    "SENTENCE_LLM": "1",
    "OLLAMA_HOST_URL": "http://127.0.0.1:11434",
}


def run_command(command, timeout, required=False):
    LOG.info("Running: %s", " ".join(command))
    try:
        result = subprocess.run(command, timeout=timeout, check=False)
        success = result.returncode == 0
    except (OSError, subprocess.TimeoutExpired) as exc:
        LOG.warning("Command failed or timed out: %s", exc)
        success = False
    if not success and required:
        raise RuntimeError("Required command failed: " + " ".join(command))
    return success


def wait_for_ollama(timeout=60):
    """Check HTTP readiness; model loading/generation is still handled by main.py."""
    deadline = time.monotonic() + timeout
    # Local host traffic must not go through a configured HTTP proxy.
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    while time.monotonic() < deadline:
        try:
            with opener.open("http://127.0.0.1:11434/api/tags", timeout=2) as response:
                data = json.load(response)
                if isinstance(data, dict) and isinstance(data.get("models"), list):
                    LOG.info("Ollama API is ready (generation not yet tested)")
                    return
        except (OSError, ValueError, urllib.error.URLError):
            pass
        time.sleep(1)
    raise RuntimeError("Ollama API was not ready within %s seconds" % timeout)


def start_app():
    # systemd orders this after Docker, NetworkManager and Ollama have started.
    run_command(["nmcli", "--wait", "60", "connection", "up", "ASLHotspot"], 65, True)
    run_command(["docker", "start", CONTAINER], 30, True)
    wait_for_ollama()
    command = ["docker", "exec", "--workdir", "/workspace/group-project-team-narm/jetson-code"]
    for key, value in APP_ENV.items():
        command.extend(["--env", key + "=" + value])
    backend = os.getenv("LANDMARK_BACKEND", "legacy")
    if backend not in ("legacy", "tasks-cpu", "tasks-gpu"):
        raise ValueError("Unknown LANDMARK_BACKEND: " + backend)
    python = "python3" if backend == "legacy" else "/opt/asl-mp-tasks/bin/python"
    command.extend(["--env", "PIPELINE_LSTM=" + os.getenv("PIPELINE_LSTM", "1")])
    command.extend(["--env", "LANDMARK_BACKEND=" + backend, CONTAINER, python, "-u", "main.py"])
    LOG.info("Starting ASL with landmark backend %s", backend)
    os.execvp(command[0], command)


def stop_container():
    return run_command(["docker", "stop", "--time", "10", CONTAINER], 20)


def shutdown(execute=False):
    """Wait for each stage. Cleanup failures must not prevent the final poweroff."""
    commands = [
        (["systemctl", "stop", "asl-infer.service"], 40),
        # Also covers a manually started container or a missing/inactive app service.
        (["docker", "stop", "--time", "10", CONTAINER], 20),
        (["nmcli", "--wait", "10", "connection", "down", "ASLHotspot"], 15),
        (["systemctl", "poweroff"], 15),
    ]
    if not execute:
        for command, _timeout in commands:
            LOG.info("DRY RUN, would run: %s", " ".join(command))
        return True
    for command, timeout in commands[:-1]:
        run_command(command, timeout)
    command, timeout = commands[-1]
    return run_command(command, timeout)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["start", "stop-container", "shutdown"])
    parser.add_argument("--execute", action="store_true", help="Actually power off for shutdown")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
    if args.action == "start":
        start_app()
    elif args.action == "stop-container":
        return 0 if stop_container() else 1
    else:
        return 0 if shutdown(args.execute) else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
