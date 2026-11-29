from __future__ import annotations

from dataclasses import dataclass
import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional, Sequence, Tuple

import cv2
import numpy as np

from jpeg_broadcast import JpegBroadcaster

_PLACEHOLDER_VERSION = -1

WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
_STATIC_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
}


def _connections():
    """MediaPipe skeleton connections, or empty lists if mediapipe is unavailable."""
    try:
        import mediapipe as mp  # local import: the preview must still work without it

        return (
            sorted(tuple(int(i) for i in c) for c in mp.solutions.pose.POSE_CONNECTIONS),
            sorted(tuple(int(i) for i in c) for c in mp.solutions.hands.HAND_CONNECTIONS),
        )
    except Exception:
        return [], []


def _draw_landmarks(
    frame_bgr: np.ndarray,
    landmarks: Optional[dict],
    pose_conn: Sequence[Tuple[int, int]],
    hand_conn: Sequence[Tuple[int, int]],
) -> None:
    """Draw the skeleton MediaPipe produced for the model (normalized x, y)."""
    if not landmarks:
        return
    h, w = frame_bgr.shape[:2]

    def px(pt):
        return int(pt[0] * w), int(pt[1] * h)

    def draw(points, connections, color, radius):
        if not points:
            return
        for a, b in connections:
            if a < len(points) and b < len(points):
                cv2.line(frame_bgr, px(points[a]), px(points[b]), color, 1, cv2.LINE_AA)
        for pt in points:
            cv2.circle(frame_bgr, px(pt), radius, color, -1, cv2.LINE_AA)

    draw(landmarks.get("pose"), pose_conn, (0, 200, 255), 3)
    draw(landmarks.get("lh"), hand_conn, (0, 255, 0), 2)
    draw(landmarks.get("rh"), hand_conn, (255, 128, 0), 2)
    for pt in landmarks.get("face") or []:
        cv2.circle(frame_bgr, px(pt), 1, (200, 200, 200), -1)


def _placeholder_frame(width: int = 640, height: int = 360) -> np.ndarray:
    img = np.zeros((height, width, 3), dtype=np.uint8)
    cv2.putText(
        img,
        "Waiting for the glasses...",
        (20, height // 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return img


def _downscale_to_bgr(frame_rgb: np.ndarray, width: int) -> np.ndarray:
    """Shrink first (INTER_AREA), then convert color, so both steps touch fewer pixels."""
    h, w = frame_rgb.shape[:2]
    if width > 0 and w > width:
        new_h = max(1, int(round(h * width / float(w))))
        frame_rgb = cv2.resize(frame_rgb, (width, new_h), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)


@dataclass(frozen=True)
class PreviewHTTPServer:
    latest_state: object
    host: str = "0.0.0.0"
    port: int = 8000
    max_fps: float = 12.0   # page refresh cap; decoding and inference are unaffected
    width: int = 640        # preview width in px (0 = keep decoded size)
    quality: int = 75       # JPEG quality

    def _make_render(self):
        latest_state = self.latest_state
        width = int(self.width)
        pose_conn, hand_conn = _connections()

        def render(last_version):
            version, frame_rgb, _sentence, _probs, _actions, landmarks = latest_state.preview_snapshot()
            if frame_rgb is None:
                if last_version == _PLACEHOLDER_VERSION:
                    return None
                return _PLACEHOLDER_VERSION, _placeholder_frame()
            if version == last_version:
                return None
            frame_bgr = _downscale_to_bgr(frame_rgb, width)
            # Only the skeleton is drawn on the video; words and sentence are shown by the web page.
            _draw_landmarks(frame_bgr, landmarks, pose_conn, hand_conn)
            return version, frame_bgr

        return render

    def serve_forever(self) -> None:
        broadcaster = JpegBroadcaster(self._make_render(), max_fps=self.max_fps, quality=self.quality)
        broadcaster.start()
        latest_state = self.latest_state

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args) -> None:
                # Keep stdout clean; main.py already prints status.
                return

            def _send(self, code: int, content_type: str, body: bytes) -> None:
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def _send_static(self, name: str) -> None:
                # Only plain file names inside web/: no directories, no "..".
                path = os.path.join(WEB_DIR, os.path.basename(name))
                ext = os.path.splitext(path)[1].lower()
                if ext not in _STATIC_TYPES or not os.path.isfile(path):
                    self._send(404, "text/plain; charset=utf-8", b"not found")
                    return
                with open(path, "rb") as f:
                    self._send(200, _STATIC_TYPES[ext], f.read())

            def do_GET(self) -> None:
                route = self.path.split("?", 1)[0]
                if route in {"/", "/index.html"}:
                    self._send_static("index.html")
                    return

                if route.startswith("/static/"):
                    self._send_static(route[len("/static/"):])
                    return

                if route == "/api/state":
                    state = latest_state.api_state()
                    self._send(200, "application/json", json.dumps(state).encode("utf-8"))
                    return

                if route == "/stream.mjpg":
                    self.send_response(200)
                    self.send_header("Age", "0")
                    self.send_header("Cache-Control", "no-cache, private")
                    self.send_header("Pragma", "no-cache")
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self.end_headers()

                    seq = 0
                    while True:
                        try:
                            seq, jpg = broadcaster.wait_for_next(seq, timeout=2.0)
                            if jpg is None:
                                continue
                            self.wfile.write(b"--frame\r\n")
                            self.wfile.write(b"Content-Type: image/jpeg\r\n")
                            self.wfile.write(f"Content-Length: {len(jpg)}\r\n\r\n".encode("utf-8"))
                            self.wfile.write(jpg)
                            self.wfile.write(b"\r\n")
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                            return

                self._send(404, "text/plain; charset=utf-8", b"not found")

            def do_POST(self) -> None:
                if self.path.split("?", 1)[0] == "/api/clear":
                    latest_state.clear_sentence()
                    self._send(200, "application/json", b"{}")
                    return
                self._send(404, "text/plain; charset=utf-8", b"not found")

        httpd = ThreadingHTTPServer((self.host, int(self.port)), Handler)
        httpd.daemon_threads = True
        httpd.serve_forever()
