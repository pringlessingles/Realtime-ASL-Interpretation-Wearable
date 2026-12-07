"""Measure the Jetson TCP receiver on localhost using paced synthetic payloads.

From the repository root, run:
    python docs/tcp_ingest_load.py --output docs/tcp_ingest_load_results.json

The payload sizes approximate a 4 Mbps, 15 FPS stream with a larger access
unit every 30 frames. The receiver sees its native framing. The payload body
is synthetic and is verified byte-for-byte. This test exercises TCP ingest
and reconnects without the camera, Wi-Fi, H.264 decoding, model, or preview.
"""

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
from queue import Queue
import socket
import struct
import subprocess
import sys
from threading import Thread
import time


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "jetson-code"))

from tcp_ingest_server import TCPIngestServer


HOST = "127.0.0.1"
PHASE_SECONDS = 10
RATES = (15, 30, 60)


def build_packet(index):
    position = index % 30
    # Thirty payloads contain exactly 1,000,000 bytes (4 Mbps at 15 FPS).
    size = 160_000 if position == 0 else 28_965 + (position <= 15)
    payload = struct.pack(">I", index) + bytes([index % 251]) * (size - 4)
    return struct.pack(">I", size) + payload


def connect(port):
    deadline = time.monotonic() + 5
    while True:
        try:
            return socket.create_connection((HOST, port), timeout=2)
        except ConnectionRefusedError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.025)


def sleep_until(deadline):
    delay = deadline - time.monotonic()
    if delay > 0:
        time.sleep(delay)


def percentile(values, percent):
    return sorted(values)[math.ceil(percent / 100 * len(values)) - 1]


def run_phase(port, frames, stream_id, fps):
    packets = [build_packet(index) for index in range(fps * PHASE_SECONDS)]
    sent_at = []

    with connect(port) as client:
        client.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        started = time.monotonic()
        for index, packet in enumerate(packets):
            sleep_until(started + index / fps)
            sent_at.append(time.monotonic())
            client.sendall(packet)
        client.shutdown(socket.SHUT_WR)

    samples = []
    for index, packet in enumerate(packets):
        frame = frames.get(timeout=5)
        if frame.stream_id != stream_id or frame.payload != packet[4:]:
            raise RuntimeError(f"Unexpected data in stream {stream_id}, frame {index}")
        samples.append([
            index,
            len(frame.payload),
            round((sent_at[index] - started) * 1000, 3),
            round((frame.received_ts - started) * 1000, 3),
            round((frame.received_ts - sent_at[index]) * 1000, 3),
        ])

    received_bytes = sum(sample[1] for sample in samples)
    complete_after = samples[-1][3] / 1000
    measurement_seconds = max(PHASE_SECONDS, complete_after)
    latencies = [sample[4] for sample in samples]
    return {
        "stream_id": stream_id,
        "offered_fps": fps,
        "scheduled_seconds": PHASE_SECONDS,
        "frames_sent": len(packets),
        "frames_received_and_verified": len(samples),
        "bytes_received_and_verified": received_bytes,
        "last_frame_received_at_seconds": complete_after,
        "received_fps": round(len(samples) / measurement_seconds, 3),
        "received_payload_mbps": round(received_bytes * 8 / measurement_seconds / 1_000_000, 3),
        "send_to_receive_ms": {
            "p50": percentile(latencies, 50),
            "p95": percentile(latencies, 95),
            "p99": percentile(latencies, 99),
            "max": max(latencies),
        },
        "sample_columns": ["frame", "payload_bytes", "send_start_ms", "receive_ms", "delay_ms"],
        "frame_samples": samples,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    with socket.socket() as reservation:
        reservation.bind((HOST, 0))
        port = reservation.getsockname()[1]

    frames = Queue()
    server = TCPIngestServer(host=HOST, port=port, on_frame=frames.put)
    listener = Thread(target=server.serve_forever, daemon=True)
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    listener.start()
    try:
        results = [run_phase(port, frames, stream_id, fps) for stream_id, fps in enumerate(RATES, 1)]
    finally:
        server.stop()
        listener.join(timeout=3)
    if listener.is_alive() or not frames.empty():
        raise RuntimeError("Receiver failed to stop or produced unexpected extra frames")

    evidence = {
        "measured_at_utc": timestamp,
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "host_os": platform.system() + " " + platform.release(),
        "python_version": platform.python_version(),
        "method": "Private loopback, one paced TCP stream at a time, fresh connection per phase. "
        "Only framed transport is measured. Receive time comes from PayloadFrame.received_ts. "
        "Throughput uses the scheduled duration or time to last receipt, whichever is longer. "
        "Payload bitrate excludes each four-byte length prefix. Percentiles use nearest rank.",
        "phases": results,
    }
    args.output.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    for phase in results:
        print(
            f"{phase['offered_fps']:>2} FPS offered: "
            f"{phase['frames_received_and_verified']}/{phase['frames_sent']} frames verified, "
            f"{phase['received_fps']:.2f} FPS, {phase['received_payload_mbps']:.2f} Mbps, "
            f"p95 send-to-receive {phase['send_to_receive_ms']['p95']:.3f} ms"
        )


if __name__ == "__main__":
    main()
