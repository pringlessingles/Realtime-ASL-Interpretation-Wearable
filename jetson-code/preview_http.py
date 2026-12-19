from __future__ import annotations

from dataclasses import dataclass
import json
import os
import shutil
import ssl
import subprocess
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional, Sequence, Tuple
from urllib.parse import parse_qs, urlsplit

import cv2
import numpy as np

from jpeg_broadcast import JpegBroadcaster
from pairing import COOKIE_NAME, Pairing

_PLACEHOLDER_VERSION = -1

WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
CERT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".certs")
_STATIC_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
}

# The page loads only its own files. No inline scripts, no outside hosts, no framing.
_PAGE_CSP = (
    "default-src 'self'; img-src 'self' data: blob:; style-src 'self'; script-src 'self'; "
    "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"
)
_DENIED_CSP = "default-src 'none'; style-src 'unsafe-inline'; frame-ancestors 'none'"

_DENIED_PAGE = (
    "<!doctype html><html lang='en'><head><meta charset='utf-8'>"
    "<meta name='viewport' content='width=device-width, initial-scale=1'>"
    "<title>ASL Glasses</title>"
    "<style>html,body{height:100%;margin:0;background:#0b1114;color:#e8f1f4;"
    "font-family:system-ui,-apple-system,'Segoe UI',Roboto,sans-serif}"
    "main{min-height:100%;display:grid;place-content:center;text-align:center;padding:24px}"
    "h1{font-size:24px;margin:0 0 8px}p{color:#8a9ba3;margin:0;max-width:30ch}</style></head>"
    "<body><main><h1>This device is in use</h1>"
    "<p>These glasses are paired with another phone.</p></main></body></html>"
).encode("utf-8")


def _connections():
    """MediaPipe skeleton connections, or empty lists if mediapipe is unavailable."""
    try:
        import mediapipe as mp  # local import: the preview must still work without it

        if not hasattr(mp, "solutions"):
            vision = mp.tasks.vision
            return (
                [(c.start, c.end) for c in vision.PoseLandmarksConnections.POSE_LANDMARKS],
                [(c.start, c.end) for c in vision.HandLandmarksConnections.HAND_CONNECTIONS],
            )
        return (
            sorted(tuple(int(i) for i in c) for c in mp.solutions.pose.POSE_CONNECTIONS),
            sorted(tuple(int(i) for i in c) for c in mp.solutions.hands.HAND_CONNECTIONS),
        )
    except (ImportError, AttributeError):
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


def ensure_self_signed_cert(cert_dir: str = CERT_DIR, host_ip: str = "10.42.0.1") -> Optional[Tuple[str, str]]:
    """Create (once) and return (cert_path, key_path) for a self-signed certificate, or None if impossible.

    Valid for the hotspot address, localhost and 127.0.0.1. Uses the openssl command if present,
    otherwise the `cryptography` package.
    """
    cert_path = os.path.join(cert_dir, "cert.pem")
    key_path = os.path.join(cert_dir, "key.pem")
    if os.path.isfile(cert_path) and os.path.isfile(key_path):
        return cert_path, key_path
    os.makedirs(cert_dir, exist_ok=True)
    san = f"IP:{host_ip},IP:127.0.0.1,DNS:localhost"

    openssl = shutil.which("openssl")
    if openssl:
        try:
            subprocess.run(
                [
                    openssl, "req", "-x509", "-newkey", "rsa:2048", "-nodes",
                    "-keyout", key_path, "-out", cert_path, "-days", "825",
                    "-subj", "/CN=asl-glasses", "-addext", f"subjectAltName={san}",
                ],
                check=True, capture_output=True,
            )
            try:
                os.chmod(key_path, 0o600)
            except OSError:
                pass
            return cert_path, key_path
        except Exception as exc:
            print(f"[preview] openssl could not create a certificate: {exc!r}", file=sys.stderr)

    try:
        import datetime
        import ipaddress

        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import rsa
        from cryptography.x509.oid import NameOID

        key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "asl-glasses")])
        now = datetime.datetime.now(datetime.timezone.utc)
        cert = (
            x509.CertificateBuilder()
            .subject_name(name)
            .issuer_name(name)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - datetime.timedelta(days=1))
            .not_valid_after(now + datetime.timedelta(days=825))
            .add_extension(
                x509.SubjectAlternativeName(
                    [
                        x509.IPAddress(ipaddress.ip_address(host_ip)),
                        x509.IPAddress(ipaddress.ip_address("127.0.0.1")),
                        x509.DNSName("localhost"),
                    ]
                ),
                critical=False,
            )
            .sign(key, hashes.SHA256())
        )
        with open(key_path, "wb") as f:
            f.write(
                key.private_bytes(
                    serialization.Encoding.PEM,
                    serialization.PrivateFormat.TraditionalOpenSSL,
                    serialization.NoEncryption(),
                )
            )
        with open(cert_path, "wb") as f:
            f.write(cert.public_bytes(serialization.Encoding.PEM))
        try:
            os.chmod(key_path, 0o600)
        except OSError:
            pass
        return cert_path, key_path
    except Exception as exc:
        print(f"[preview] could not create a certificate (no openssl, no cryptography): {exc!r}", file=sys.stderr)
        return None


@dataclass(frozen=True)
class PreviewHTTPServer:
    latest_state: object
    host: str = "0.0.0.0"
    port: int = 8000
    max_fps: float = 12.0   # page refresh cap; decoding and inference are unaffected
    width: int = 640        # preview width in px (0 = keep decoded size)
    quality: int = 75       # JPEG quality
    pairing: Optional[Pairing] = None   # None = no lock (anyone on the network can watch)
    https: bool = False                 # serve over TLS with a self-signed certificate
    https_host: str = "10.42.0.1"       # address put in the certificate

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

    def _tls_context(self) -> Optional[ssl.SSLContext]:
        if not self.https:
            return None
        paths = ensure_self_signed_cert(CERT_DIR, self.https_host)
        if paths is None:
            print("[preview] HTTPS requested but no certificate could be made; serving plain HTTP", file=sys.stderr)
            return None
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        ctx.load_cert_chain(paths[0], paths[1])
        return ctx

    def serve_forever(self) -> None:
        broadcaster = JpegBroadcaster(self._make_render(), max_fps=self.max_fps, quality=self.quality)
        broadcaster.start()
        latest_state = self.latest_state
        pairing = self.pairing
        tls = self._tls_context()
        secure = tls is not None

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, fmt: str, *args) -> None:
                # Keep stdout clean; main.py already prints status.
                return

            # ---- helpers -------------------------------------------------------------------

            def _addr(self) -> str:
                return self.client_address[0]

            def _common_headers(self, csp: str = _PAGE_CSP) -> None:
                self.send_header("Cache-Control", "no-store")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.send_header("Referrer-Policy", "no-referrer")
                self.send_header("X-Frame-Options", "DENY")
                self.send_header("Content-Security-Policy", csp)
                if secure:
                    self.send_header("Strict-Transport-Security", "max-age=31536000")

            def _send(
                self,
                code: int,
                content_type: str,
                body: bytes,
                *,
                csp: str = _PAGE_CSP,
                cookie: Optional[str] = None,
                frame_sequence: Optional[int] = None,
            ) -> None:
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                self.send_header("Content-Length", str(len(body)))
                self._common_headers(csp)
                if frame_sequence is not None:
                    self.send_header("X-Frame-Sequence", str(frame_sequence))
                if cookie:
                    flags = "HttpOnly; SameSite=Strict; Path=/; Max-Age=31536000"
                    if secure:
                        flags += "; Secure"
                    self.send_header("Set-Cookie", f"{COOKIE_NAME}={cookie}; {flags}")
                self.end_headers()
                self.wfile.write(body)

            def _deny(self, page: bool) -> None:
                if pairing is not None:
                    pairing.record_denied(self._addr())
                if page:
                    self._send(403, "text/html; charset=utf-8", _DENIED_PAGE, csp=_DENIED_CSP)
                else:
                    self._send(403, "text/plain; charset=utf-8", b"forbidden")

            def _blocked(self) -> bool:
                if pairing is not None and pairing.is_blocked(self._addr()):
                    self._send(429, "text/plain; charset=utf-8", b"too many requests")
                    return True
                return False

            def _authorized(self) -> bool:
                if pairing is None:
                    return True
                return pairing.authorize(self.headers.get("Cookie"))

            def _same_origin(self) -> bool:
                """Reject cross-site POSTs: an Origin header, when present, must match this host."""
                origin = self.headers.get("Origin")
                if not origin:
                    return True
                host = self.headers.get("Host", "")
                return urlsplit(origin).netloc == host

            def _send_static(self, name: str, *, cookie: Optional[str] = None) -> None:
                # Only plain file names inside web/: no directories, no "..".
                path = os.path.join(WEB_DIR, os.path.basename(name))
                ext = os.path.splitext(path)[1].lower()
                if ext not in _STATIC_TYPES or not os.path.isfile(path):
                    self._send(404, "text/plain; charset=utf-8", b"not found")
                    return
                with open(path, "rb") as f:
                    self._send(200, _STATIC_TYPES[ext], f.read(), cookie=cookie)

            # ---- routes --------------------------------------------------------------------

            def do_GET(self) -> None:
                if self._blocked():
                    return
                route = self.path.split("?", 1)[0]

                if route in {"/", "/index.html"}:
                    if self._authorized():
                        self._send_static("index.html")
                        return
                    # Nothing paired yet: this device becomes the owner (first come).
                    token = pairing.claim() if pairing is not None else None
                    if token is not None:
                        self._send_static("index.html", cookie=token)
                        return
                    self._deny(page=True)
                    return

                if route.startswith("/static/"):
                    if not self._authorized():
                        self._deny(page=False)
                        return
                    self._send_static(route[len("/static/"):])
                    return

                if route == "/api/state":
                    if not self._authorized():
                        self._deny(page=False)
                        return
                    state = dict(latest_state.api_state())
                    state["paired"] = pairing is not None
                    self._send(200, "application/json", json.dumps(state).encode("utf-8"))
                    return

                if route == "/api/frame.jpg":
                    if not self._authorized():
                        self._deny(page=False)
                        return
                    seq, jpg = broadcaster.latest()
                    after = parse_qs(urlsplit(self.path).query).get("after", [""])[0]
                    if after == str(seq):
                        # If the browser just missed the next JPEG, deliver it
                        # as soon as it is ready instead of losing a polling cycle.
                        seq, jpg = broadcaster.wait_for_next(seq, timeout=0.065)
                    if jpg is None:
                        self._send(204, "image/jpeg", b"")
                    else:
                        self._send(200, "image/jpeg", jpg, frame_sequence=seq)
                    return

                if route == "/stream.mjpg":
                    if not self._authorized():
                        self._deny(page=False)
                        return
                    self.send_response(200)
                    self.send_header("Age", "0")
                    self.send_header("Pragma", "no-cache")
                    self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                    self._common_headers()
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
                if self._blocked():
                    return
                if self.path.split("?", 1)[0] == "/api/clear":
                    if not self._authorized():
                        self._deny(page=False)
                        return
                    if not self._same_origin():
                        self._send(403, "text/plain; charset=utf-8", b"forbidden")
                        return
                    latest_state.clear_sentence()
                    self._send(200, "application/json", b"{}")
                    return
                self._send(404, "text/plain; charset=utf-8", b"not found")

        class Server(ThreadingHTTPServer):
            daemon_threads = True

            def handle_error(self, request, client_address) -> None:
                # Failed TLS handshakes (phone refusing the self-signed certificate) are routine.
                return

        httpd = Server((self.host, int(self.port)), Handler)
        if tls is not None:
            # Handshake on first read, in the handler thread, so a bad client cannot stall accept().
            httpd.socket = tls.wrap_socket(httpd.socket, server_side=True, do_handshake_on_connect=False)
        httpd.serve_forever()
