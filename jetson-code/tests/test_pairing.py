"""One-phone-at-a-time lock for the web viewer: token store, every HTTP route, idle release, HTTPS."""

import http.client
import json
from pathlib import Path
import socket
import ssl
import sys
import tempfile
import threading
import time
import unittest

JETSON_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(JETSON_DIR))

import preview_http  # noqa: E402
from pairing import COOKIE_NAME, Pairing  # noqa: E402

# The real function imports MediaPipe, which is slow and not needed here.
preview_http._connections = lambda: ([], [])


class FakeState:
    def __init__(self):
        self.cleared = 0

    def api_state(self):
        return {"glosses": ["water"], "english": "", "top": "", "confidence": 0.0, "has_frame": False, "fps": 0.0}

    def preview_snapshot(self):
        return (0, None, [], None, [], None)

    def clear_sentence(self):
        self.cleared += 1


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_server(pairing, *, https=False):
    state = FakeState()
    port = free_port()
    server = preview_http.PreviewHTTPServer(
        latest_state=state, host="127.0.0.1", port=port, pairing=pairing, https=https
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    for _ in range(100):
        try:
            socket.create_connection(("127.0.0.1", port), 0.2).close()
            break
        except OSError:
            time.sleep(0.05)
    return state, port


class Client:
    """A browser stand-in: keeps its own cookie."""

    def __init__(self, port, *, https=False):
        self.port = port
        self.https = https
        self.cookie = None

    def _conn(self):
        if self.https:
            ctx = ssl.create_default_context()
            ctx.check_hostname = False
            ctx.verify_mode = ssl.CERT_NONE
            return http.client.HTTPSConnection("127.0.0.1", self.port, timeout=5, context=ctx)
        return http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)

    def request(self, method, path, headers=None, *, read=True):
        conn = self._conn()
        h = dict(headers or {})
        if self.cookie:
            h["Cookie"] = f"{COOKIE_NAME}={self.cookie}"
        conn.request(method, path, headers=h)
        resp = conn.getresponse()
        body = resp.read() if read else b""
        set_cookie = resp.getheader("Set-Cookie")
        if set_cookie and set_cookie.startswith(COOKIE_NAME + "="):
            self.cookie = set_cookie.split(";", 1)[0].split("=", 1)[1]
        status, hdrs = resp.status, {k.lower(): v for k, v in resp.getheaders()}
        conn.close()
        return status, hdrs, body

    def get(self, path, **kw):
        return self.request("GET", path, **kw)

    def post(self, path, headers=None):
        return self.request("POST", path, headers)


class PairingStoreTests(unittest.TestCase):
    def test_first_claim_wins_and_second_is_refused(self):
        p = Pairing()
        token = p.claim()
        self.assertTrue(token)
        self.assertIsNone(p.claim())
        self.assertTrue(p.paired)

    def test_token_is_checked(self):
        p = Pairing()
        token = p.claim()
        self.assertTrue(p.is_valid_token(token))
        self.assertFalse(p.is_valid_token(token + "x"))
        self.assertFalse(p.is_valid_token(""))
        self.assertFalse(p.is_valid_token(None))

    def test_cookie_header_parsing(self):
        p = Pairing()
        token = p.claim()
        self.assertTrue(p.authorize(f"other=1; {COOKIE_NAME}={token}; x=y"))
        self.assertFalse(p.authorize(f"{COOKIE_NAME}=nope"))
        self.assertFalse(p.authorize("garbage"))
        self.assertFalse(p.authorize(None))

    def test_a_restart_starts_with_a_free_slot(self):
        token = Pairing().claim()
        again = Pairing()
        self.assertFalse(again.paired)
        self.assertFalse(again.is_valid_token(token))
        self.assertTrue(again.claim())

    def test_unpair_frees_the_slot(self):
        p = Pairing()
        old = p.claim()
        p.unpair()
        self.assertFalse(p.paired)
        self.assertFalse(p.is_valid_token(old))
        self.assertTrue(p.claim())

    def test_slot_frees_itself_after_the_owner_goes_quiet(self):
        p = Pairing(idle_sec=30)
        owner = p.claim(now=100.0)
        self.assertIsNone(p.claim(now=129.0))  # still inside the window
        self.assertTrue(p.is_valid_token(owner, now=129.0))
        self.assertIsNone(p.claim(now=158.0))  # that request counted as activity
        self.assertIsNone(p.claim(now=159.0))
        newcomer = p.claim(now=200.0)  # more than 30 s of silence
        self.assertTrue(newcomer)
        self.assertFalse(p.is_valid_token(owner, now=200.0))  # old cookie no longer works
        self.assertTrue(p.is_valid_token(newcomer, now=201.0))

    def test_activity_keeps_the_slot(self):
        p = Pairing(idle_sec=30)
        owner = p.claim(now=0.0)
        for t in range(10, 300, 10):
            self.assertTrue(p.is_valid_token(owner, now=float(t)))
        self.assertIsNone(p.claim(now=305.0))

    def test_repeated_denials_block_the_address_for_a_while(self):
        p = Pairing()
        t = 1000.0
        for i in range(p.MAX_DENIED):
            p.record_denied("10.0.0.9", now=t + i * 0.01)
        self.assertFalse(p.is_blocked("10.0.0.9", now=t + 1))
        p.record_denied("10.0.0.9", now=t + 1)
        self.assertTrue(p.is_blocked("10.0.0.9", now=t + 2))
        self.assertFalse(p.is_blocked("10.0.0.10", now=t + 2))
        self.assertFalse(p.is_blocked("10.0.0.9", now=t + 2 + p.BLOCK_SEC))


class ViewerLockTests(unittest.TestCase):
    def setUp(self):
        self.pairing = Pairing()
        self.state, self.port = start_server(self.pairing)

    def test_first_phone_gets_the_page_and_a_cookie(self):
        owner = Client(self.port)
        status, headers, body = owner.get("/")
        self.assertEqual(status, 200)
        self.assertIn(b"ASL Glasses", body)
        self.assertTrue(owner.cookie)
        self.assertIn("httponly", headers["set-cookie"].lower())
        self.assertIn("samesite=strict", headers["set-cookie"].lower())

    def test_second_phone_sees_only_the_in_use_page(self):
        Client(self.port).get("/")  # owner pairs
        stranger = Client(self.port)
        status, headers, body = stranger.get("/")
        self.assertEqual(status, 403)
        self.assertIn(b"in use", body)
        self.assertNotIn("set-cookie", headers)
        self.assertNotIn(b"stream.mjpg", body)

    def test_second_phone_is_refused_on_every_route(self):
        Client(self.port).get("/")
        stranger = Client(self.port)
        for path in ("/static/app.js", "/static/app.css", "/api/state", "/api/frame.jpg", "/stream.mjpg"):
            status, _h, body = stranger.get(path, read=False)
            self.assertEqual(status, 403, path)
        status, _h, _b = stranger.post("/api/clear")
        self.assertEqual(status, 403)
        self.assertEqual(self.state.cleared, 0)

    def test_wrong_token_is_refused(self):
        Client(self.port).get("/")
        fake = Client(self.port)
        fake.cookie = "not-the-token"
        self.assertEqual(fake.get("/api/state")[0], 403)
        self.assertEqual(fake.get("/")[0], 403)

    def test_latest_jpeg_returns_sequence_and_skips_unchanged_frames(self):
        owner = Client(self.port)
        owner.get("/")
        for _ in range(100):
            status, headers, body = owner.get("/api/frame.jpg")
            if status == 200:
                break
            self.assertEqual(status, 204)
            time.sleep(0.01)
        self.assertEqual(status, 200)
        self.assertEqual(headers["content-type"], "image/jpeg")
        self.assertEqual(headers["cache-control"], "no-store")
        self.assertTrue(body.startswith(b"\xff\xd8"))
        seq = headers["x-frame-sequence"]
        status, _headers, body = owner.get("/api/frame.jpg?after=" + seq)
        self.assertEqual(status, 204)
        self.assertEqual(body, b"")

    def test_owner_can_use_every_route(self):
        owner = Client(self.port)
        owner.get("/")
        status, _h, body = owner.get("/api/state")
        self.assertEqual(status, 200)
        data = json.loads(body)
        self.assertEqual(data["glosses"], ["water"])
        self.assertTrue(data["paired"])
        self.assertEqual(owner.get("/static/app.css")[0], 200)
        self.assertEqual(owner.get("/static/app.js")[0], 200)
        status, headers, _b = owner.get("/stream.mjpg", read=False)
        self.assertEqual(status, 200)
        self.assertIn("multipart/x-mixed-replace", headers["content-type"])
        self.assertEqual(owner.post("/api/clear")[0], 200)
        self.assertEqual(self.state.cleared, 1)

    def test_clear_from_another_site_is_refused_even_for_the_owner(self):
        owner = Client(self.port)
        owner.get("/")
        status, _h, _b = owner.post("/api/clear", {"Origin": "http://evil.example"})
        self.assertEqual(status, 403)
        self.assertEqual(self.state.cleared, 0)
        host = f"127.0.0.1:{self.port}"
        status, _h, _b = owner.post("/api/clear", {"Origin": f"http://{host}"})
        self.assertEqual(status, 200)

    def test_security_headers_on_every_response(self):
        owner = Client(self.port)
        _s, headers, _b = owner.get("/")
        for response_headers in (headers, owner.get("/api/state")[1], Client(self.port).get("/")[1]):
            self.assertEqual(response_headers["cache-control"], "no-store")
            self.assertEqual(response_headers["x-content-type-options"], "nosniff")
            self.assertEqual(response_headers["referrer-policy"], "no-referrer")
            self.assertEqual(response_headers["x-frame-options"], "DENY")
            self.assertIn("frame-ancestors 'none'", response_headers["content-security-policy"])

    def test_static_files_cannot_escape_the_web_folder(self):
        owner = Client(self.port)
        owner.get("/")
        for path in ("/static/../main.py", "/static/..%2Fmain.py", "/static/pairing.py", "/static/"):
            self.assertEqual(owner.get(path)[0], 404, path)
        self.assertEqual(owner.get("/nope")[0], 404)

    def test_a_server_restart_starts_with_a_free_slot(self):
        owner = Client(self.port)
        owner.get("/")
        _state, port2 = start_server(Pairing())  # new process, nothing remembered
        newcomer = Client(port2)
        self.assertEqual(newcomer.get("/")[0], 200)
        old = Client(port2)
        old.cookie = owner.cookie
        self.assertEqual(old.get("/api/state")[0], 403)

    def test_a_new_phone_gets_in_after_the_owner_goes_quiet(self):
        owner = Client(self.port)
        owner.get("/")
        stranger = Client(self.port)
        self.assertEqual(stranger.get("/")[0], 403)
        self.pairing._last_seen -= self.pairing.idle_sec + 1  # the owner has been silent too long
        self.assertEqual(stranger.get("/")[0], 200)  # the stranger becomes the owner
        self.assertEqual(stranger.get("/api/state")[0], 200)
        self.assertEqual(owner.get("/api/state")[0], 403)  # old cookie is no longer valid

    def test_the_owner_polling_keeps_the_slot(self):
        owner = Client(self.port)
        owner.get("/")
        self.pairing._last_seen -= self.pairing.idle_sec - 5  # nearly expired
        self.assertEqual(owner.get("/api/state")[0], 200)  # counts as activity
        self.assertEqual(Client(self.port).get("/")[0], 403)

    def test_the_same_phone_returns_after_the_slot_freed(self):
        owner = Client(self.port)
        owner.get("/")
        self.pairing._last_seen -= self.pairing.idle_sec + 1
        self.assertEqual(owner.get("/")[0], 200)  # claims again and gets a fresh cookie
        self.assertEqual(owner.get("/api/state")[0], 200)


class LockOffTests(unittest.TestCase):
    def test_without_pairing_nothing_is_required(self):
        _state, port = start_server(None)
        anyone = Client(port)
        self.assertEqual(anyone.get("/")[0], 200)
        self.assertEqual(anyone.get("/api/state")[0], 200)
        self.assertEqual(Client(port).get("/api/state")[0], 200)


class HttpsTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self._cert_dir = preview_http.CERT_DIR
        preview_http.CERT_DIR = str(Path(self.dir.name) / "certs")
        if preview_http.ensure_self_signed_cert(preview_http.CERT_DIR) is None:
            preview_http.CERT_DIR = self._cert_dir
            self.dir.cleanup()
            self.skipTest("neither openssl nor the cryptography package is available")

    def tearDown(self):
        preview_http.CERT_DIR = self._cert_dir
        self.dir.cleanup()

    def test_page_works_over_tls_and_the_cookie_is_secure(self):
        _state, port = start_server(Pairing(), https=True)
        owner = Client(port, https=True)
        status, headers, body = owner.get("/")
        self.assertEqual(status, 200)
        self.assertIn(b"ASL Glasses", body)
        self.assertIn("secure", headers["set-cookie"].lower())
        self.assertIn("strict-transport-security", headers)
        self.assertEqual(owner.get("/api/state")[0], 200)
        self.assertEqual(Client(port, https=True).get("/api/state")[0], 403)

    def test_plain_http_to_the_tls_port_gets_nothing(self):
        _state, port = start_server(Pairing(), https=True)
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=3)
        with self.assertRaises(Exception):
            conn.request("GET", "/")
            conn.getresponse().read()


if __name__ == "__main__":
    unittest.main()
