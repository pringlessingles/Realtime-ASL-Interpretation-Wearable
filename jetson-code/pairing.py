"""One paired phone at a time for the web viewer.

The first browser to open the page while nothing is paired becomes the owner and receives a random
token in a cookie. Every other device is refused on every route (video, state, page). Only a hash of
the token is stored, in a small file next to this module, so a restart of main.py keeps the pairing
and a leaked file cannot be used to impersonate the phone.

To free the slot (for example the phone cleared its cookies):

    python3 pairing.py --unpair        # or: python3 main.py --unpair
    python3 pairing.py --status
"""

from __future__ import annotations

from http.cookies import SimpleCookie
import hashlib
import hmac
import os
import secrets
import sys
import threading
import time
from typing import Dict, List, Optional

COOKIE_NAME = "asl_token"
DEFAULT_PAIRING_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".paired")


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class Pairing:
    """Thread-safe single-owner token store with a simple per-address denial limiter."""

    # More than MAX_DENIED refused requests from one address inside WINDOW_SEC blocks it for BLOCK_SEC.
    MAX_DENIED = 30
    WINDOW_SEC = 60.0
    BLOCK_SEC = 60.0

    def __init__(self, path: Optional[str] = DEFAULT_PAIRING_FILE) -> None:
        self._path = path
        self._lock = threading.Lock()
        self._hash: Optional[str] = None
        self._denied: Dict[str, List[float]] = {}
        self._blocked_until: Dict[str, float] = {}
        self._load()

    # ---- persistence -------------------------------------------------------------------------

    def _load(self) -> None:
        if not self._path:
            return
        try:
            with open(self._path, "r", encoding="utf-8") as f:
                value = f.read().strip()
        except OSError:
            return
        if len(value) == 64 and all(c in "0123456789abcdef" for c in value):
            self._hash = value

    def _save(self) -> None:
        if not self._path:
            return
        try:
            if self._hash is None:
                if os.path.exists(self._path):
                    os.remove(self._path)
                return
            tmp = self._path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                f.write(self._hash)
            try:
                os.chmod(tmp, 0o600)
            except OSError:
                pass
            os.replace(tmp, self._path)
        except OSError as exc:
            print(f"[pairing] could not save pairing state: {exc!r}", file=sys.stderr)

    # ---- state -------------------------------------------------------------------------------

    @property
    def paired(self) -> bool:
        with self._lock:
            return self._hash is not None

    def claim(self) -> Optional[str]:
        """Pair the caller if nothing is paired yet. Returns the new token, or None if already paired."""
        with self._lock:
            if self._hash is not None:
                return None
            token = secrets.token_urlsafe(32)  # 256 bits
            self._hash = _hash(token)
            self._save()
            return token

    def unpair(self) -> None:
        with self._lock:
            self._hash = None
            self._denied.clear()
            self._blocked_until.clear()
            self._save()

    def is_valid_token(self, token: Optional[str]) -> bool:
        if not token:
            return False
        with self._lock:
            stored = self._hash
        if stored is None:
            return False
        return hmac.compare_digest(_hash(token), stored)

    def authorize(self, cookie_header: Optional[str]) -> bool:
        """True when the Cookie header carries the paired token."""
        if not cookie_header:
            return False
        try:
            jar = SimpleCookie()
            jar.load(cookie_header)
        except Exception:
            return False
        morsel = jar.get(COOKIE_NAME)
        return self.is_valid_token(morsel.value if morsel else None)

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


def main(argv: List[str]) -> int:
    pairing = Pairing(os.environ.get("PAIRING_FILE") or DEFAULT_PAIRING_FILE)
    if "--unpair" in argv:
        pairing.unpair()
        print("Unpaired. The next phone to open the page becomes the owner.")
        return 0
    print("Paired." if pairing.paired else "Not paired: the next phone to open the page becomes the owner.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
