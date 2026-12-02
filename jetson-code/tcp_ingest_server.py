import socket
import struct
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional


@dataclass(frozen=True)
class PayloadFrame:
    """One length-prefixed payload (an H.264 access unit or a JPEG) from the ESP32."""

    payload: bytes
    received_ts: float
    stream_id: int = 0


# Preserve imports used by older H.264-only receivers. PayloadFrame also
# describes the legacy JPEG payloads supported by main.py.
H264Frame = PayloadFrame


def _recv_exact(
    sock: socket.socket, n: int, *, stop: Optional[threading.Event] = None,
    idle_timeout: float = 10.0,
) -> bytes:
    """Keep partially received framing across polling timeouts.

    A timeout is a pause, not an access-unit boundary. Only abandon a partial
    read when the peer closes, the server stops, or no bytes arrive for the
    full idle limit. Discarding just the partial read would desynchronize TCP.
    """
    buf = bytearray()
    last_progress = time.monotonic()
    warned = False
    while len(buf) < n:
        if stop is not None and stop.is_set():
            raise ConnectionError("receiver stopped")
        try:
            chunk = sock.recv(n - len(buf))
        except socket.timeout:
            idle = time.monotonic() - last_progress
            if idle >= idle_timeout:
                raise ConnectionError(
                    f"no TCP bytes for {idle:.1f}s (read {len(buf)}/{n} bytes); reconnecting"
                )
            if idle >= 2.0 and not warned:
                print(f"[tcp] receive stalled (read {len(buf)}/{n} bytes); waiting for sender")
                warned = True
            continue
        if not chunk:
            raise ConnectionError("socket closed")
        buf.extend(chunk)
        last_progress = time.monotonic()
        warned = False
    return bytes(buf)


class TCPIngestServer:
    """TCP server for ESP32 framing: [len:u32be][payload]*"""

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 5000,
        on_frame: Optional[Callable[[PayloadFrame], None]] = None,
        on_connect: Optional[Callable[[int], None]] = None,
        on_disconnect: Optional[Callable[[int], None]] = None,
        backlog: int = 1,
        max_payload_bytes: int = 8 * 1024 * 1024,
        idle_timeout: float = 10.0,
    ):
        self.host = host
        self.port = port
        self.on_frame = on_frame
        self.on_connect = on_connect
        self.on_disconnect = on_disconnect
        self.backlog = backlog
        self.max_payload_bytes = max_payload_bytes
        if idle_timeout <= 0:
            raise ValueError("idle_timeout must be positive")
        self.idle_timeout = idle_timeout
        self._stop = threading.Event()

    def stop(self) -> None:
        self._stop.set()

    def serve_forever(self) -> None:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            s.bind((self.host, self.port))
            s.listen(self.backlog)
            print(f"[tcp] listening on {self.host}:{self.port}")
            stream_id = 0

            while not self._stop.is_set():
                try:
                    s.settimeout(1.0)
                    client, addr = s.accept()
                except TimeoutError:
                    continue

                with client:
                    stream_id += 1
                    print(f"[tcp] client connected: {addr}")
                    if self.on_connect is not None:
                        self.on_connect(stream_id)
                    client.settimeout(min(1.0, self.idle_timeout))
                    try:
                        while not self._stop.is_set():
                            try:
                                header = _recv_exact(client, 4, stop=self._stop, idle_timeout=self.idle_timeout)
                                (length,) = struct.unpack(">I", header)
                                if length == 0:
                                    continue
                                if length > self.max_payload_bytes:
                                    raise ConnectionError(
                                        f"payload length {length} exceeds limit "
                                        f"{self.max_payload_bytes}"
                                    )
                                payload = _recv_exact(client, length, stop=self._stop, idle_timeout=self.idle_timeout)
                                if self.on_frame:
                                    self.on_frame(
                                        PayloadFrame(
                                            payload=payload,
                                            received_ts=time.monotonic(),
                                            stream_id=stream_id,
                                        )
                                    )
                            except (ConnectionError, OSError) as e:
                                print(f"[tcp] disconnected: {e}")
                                break
                    finally:
                        if self.on_disconnect is not None:
                            self.on_disconnect(stream_id)

