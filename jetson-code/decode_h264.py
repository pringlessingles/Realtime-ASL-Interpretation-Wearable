from __future__ import annotations

from dataclasses import dataclass
import os
from typing import List


@dataclass(frozen=True)
class DecodedFrame:
    rgb: "object"  # numpy array (H,W,3) rgb24
    pts: object = None


def new_h264_codec(av_module):
    """Decode without waiting for future frames; shared by both preview entry points."""
    thread_type = os.environ.get("H264_THREAD_TYPE", "SLICE").strip().upper()
    if thread_type not in {"NONE", "SLICE", "FRAME", "AUTO"}:
        raise ValueError("H264_THREAD_TYPE must be NONE, SLICE, FRAME, or AUTO")
    thread_count = int(os.environ.get("H264_THREADS", "2"))
    if thread_count < 0:
        raise ValueError("H264_THREADS must be nonnegative (0 selects automatically)")
    codec = av_module.CodecContext.create("h264", "r")
    # AUTO permits frame threading, which buffers future frames. Slice threading
    # only parallelizes work within the current frame. Not all streams have slices.
    codec.thread_type = thread_type
    codec.thread_count = thread_count
    return codec


class H264PayloadDecoder:
    def __init__(self):
        try:
            import av  # type: ignore
        except ImportError as e:
            raise RuntimeError("Missing dependency: av. Install with `pip install av`.") from e

        self._av = av
        self._codec = self._new_codec()

    def _new_codec(self):
        return new_h264_codec(self._av)

    def reset(self) -> None:
        """Start a fresh decoder when the ESP reconnects with a new H.264 stream."""
        try:
            self._codec.close()
        except Exception:
            pass
        self._codec = self._new_codec()

    def decode_payload(self, payload: bytes) -> List[DecodedFrame]:
        pkt = self._av.Packet(payload)
        frames = self._codec.decode(pkt)
        out: List[DecodedFrame] = []
        for f in frames:
            out.append(DecodedFrame(rgb=f.to_ndarray(format="rgb24"), pts=getattr(f, "pts", None)))
        return out

