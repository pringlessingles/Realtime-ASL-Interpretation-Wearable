"""Labels and video inspection shared by the ASL benchmark commands."""
from __future__ import annotations

import math
from pathlib import Path


SHARED_SIGNS = (
    "arm", "bathroom", "eat", "head", "hot", "need", "no", "sick", "thank_you", "wait", "water", "yes",
)
MANIFEST_COLUMNS = ("id", "word", "signer", "path", "fps", "width", "height", "frame_count")


def check_video(path: Path, expected_fps: float, width: int, height: int, frame_count: int) -> None:
    """Verify the saved stream's rate, dimensions and actual decoded frame count."""
    import cv2

    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open clip: {path}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isclose(fps, expected_fps, abs_tol=0.05):
            raise ValueError(f"{path}: saved FPS is {fps:g}, expected {expected_fps:g}")
        decoded = 0
        while decoded <= frame_count:
            ok, frame = capture.read()
            if not ok:
                break
            if frame.shape[:2] != (height, width):
                raise ValueError(f"{path}: decoded frame size is {frame.shape[1]}x{frame.shape[0]}, "
                                 f"expected {width}x{height}")
            decoded += 1
        if decoded != frame_count:
            found = str(decoded) if decoded < frame_count else f"more than {frame_count}"
            raise ValueError(f"{path}: decoded {found} frames, expected {frame_count}")
    finally:
        capture.release()
