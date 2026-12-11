"""One phone at a time for the web viewer.

The first browser to open the page while nobody is connected becomes the owner and receives a random
token in a cookie. Every other device is refused on every route (video, state, page) while the owner
is active.

The lock is not tied to one device for good. It only lasts while the owner keeps talking to the
server: the page asks for fresh data several times a second, and each request counts. When nothing
has been heard from the owner for IDLE_SEC (phone disconnected, screen off, tab closed), the slot
frees itself and the next device to open the page becomes the owner. The state lives in memory only,
so restarting main.py also starts with a free slot.

Only a hash of the token is kept in memory, and tokens are compared in constant time.
"""

from __future__ import annotations

from http.cookies import SimpleCookie
import hashlib
import hmac
import secrets
import threading
import time
from typing import Dict, List, Optional

COOKIE_NAME = "asl_token"
DEFAULT_IDLE_SEC = 30.0


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class Pairing:
    """Thread-safe single-owner token with an idle timeout and a per-address denial limiter."""

    # More than MAX_DENIED refused requests from one address inside WINDOW_SEC blocks it for BLOCK_SEC.
    MAX_DENIED = 30
    WINDOW_SEC = 60.0
    BLOCK_SEC = 60.0

    def __init__(self, idle_sec: float = DEFAULT_IDLE_SEC) -> None:
        self.idle_sec = max(1.0, float(idle_sec))
        self._lock = threading.Lock()
        self._hash: Optional[str] = None
        self._last_seen = 0.0
        self._denied: Dict[str, List[float]] = {}
        self._blocked_until: Dict[str, float] = {}

    # ---- state -------------------------------------------------------------------------------

    def _expire_locked(self, now: float) -> None:
        if self._hash is not None and now - self._last_seen > self.idle_sec:
            self._hash = None

    @property
    def paired(self) -> bool:
        with self._lock:
            self._expire_locked(time.monotonic())
            return self._hash is not None

    def claim(self, now: Optional[float] = None) -> Optional[str]:
        """Make the caller the owner if the slot is free. Returns the new token, or None if taken."""
        now = time.monotonic() if now is None else now
        with self._lock:
            self._expire_locked(now)
            if self._hash is not None:
                return None
            token = secrets.token_urlsafe(32)  # 256 bits
            self._hash = _hash(token)
            self._last_seen = now
            return token

    def unpair(self) -> None:
        with self._lock:
            self._hash = None
            self._denied.clear()
            self._blocked_until.clear()

    def is_valid_token(self, token: Optional[str], now: Optional[float] = None) -> bool:
        """True for the current owner's token. A valid request also counts as activity."""
        if not token:
            return False
        now = time.monotonic() if now is None else now
        with self._lock:
            self._expire_locked(now)
            stored = self._hash
            if stored is None:
                return False
            if not hmac.compare_digest(_hash(token), stored):
                return False
            self._last_seen = now
            return True

    def authorize(self, cookie_header: Optional[str], now: Optional[float] = None) -> bool:
        """True when the Cookie header carries the owner's token."""
        if not cookie_header:
            return False
        try:
            jar = SimpleCookie()
            jar.load(cookie_header)
        except Exception:
            return False
        morsel = jar.get(COOKIE_NAME)
        return self.is_valid_token(morsel.value if morsel else None, now)

    # ---- limiter -----------------------------------------------------------------------------

    def is_blocked(self, addr: str, now: Optional[float] = None) -> bool:
        now = time.monotonic() if now is None else now
        with self._lock:
            until = self._blocked_until.get(addr)
            if until is None:
                return False
            if now >= until:
                del self._blocked_until[addr]
                self._denied.pop(addr, None)
                return False
            return True

    def record_denied(self, addr: str, now: Optional[float] = None) -> None:
        now = time.monotonic() if now is None else now
        with self._lock:
            times = [t for t in self._denied.get(addr, []) if now - t <= self.WINDOW_SEC]
            times.append(now)
            self._denied[addr] = times
            if len(times) > self.MAX_DENIED:
                self._blocked_until[addr] = now + self.BLOCK_SEC
