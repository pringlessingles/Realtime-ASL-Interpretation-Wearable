"""Stand in for the glasses on the PC: play recorded sign clips into a running main.py and time it.

Start main.py first (see README "PC test"), then run, for example:

    python tools/pc_replay.py water want            # one test clip per word, back to back
    python tools/pc_replay.py doctor want water --viewer http://127.0.0.1:8000

The clips are encoded to H.264 (PyAV, libx264), cut to 15 fps like the glasses stream, and sent over
TCP as [4-byte big-endian length][H.264 access unit], the same framing the ESP32 uses. Like the glasses
button cycle, the first frame is held for --position seconds (video only), then the control frame
"ASLCTL START" turns the model on and the clips play; closing the socket is the third press. After the last
clip the picture is held (someone who stopped signing) for --tail seconds so the sentence worker can see
the pause. If --viewer is given, /api/state is polled and these are reported:

  * when each word was accepted,
  * when the English sentence appeared,
  * the delay from the end of the last clip to the last word and to the sentence.

The end of the last clip is a little after the last sign actually finishes (the clips end with the hands
at rest), so the delays are slightly longer than "end of the last sign".
"""

from __future__ import annotations

import argparse
import csv
from fractions import Fraction
import json
import os
import socket
import struct
import sys
import threading
import time
import urllib.error
import urllib.request

import cv2

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
TRAINING = os.path.join(REPO, "training")
DEFAULT_SPLIT = os.path.join(TRAINING, "output", "asl_32word_test3", "split.csv")


def pick_clip(word: str, split_csv: str, which: int) -> str:
    """A clip of `word` the model never trained on (split == test) if split.csv is there, else any clip."""
    rows = []
    if os.path.isfile(split_csv):
        with open(split_csv, newline="", encoding="utf-8") as f:
            rows = [r for r in csv.DictReader(f) if r["word"] == word]
    test = [r["clip"] for r in rows if r["split"] == "test"]
    pool = test or [r["clip"] for r in rows]
    if pool:
        return os.path.join(TRAINING, pool[which % len(pool)])
    folder = os.path.join(TRAINING, "new_videos", word)
    names = sorted(n for n in os.listdir(folder) if n.lower().endswith(".mp4"))
    if not names:
        raise SystemExit(f"No clips for {word!r} in {folder}")
    return os.path.join(folder, names[which % len(names)])


def read_frames(path: str, fps_out: float):
    """RGB frames of a clip, reduced to about fps_out."""
    cap = cv2.VideoCapture(path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(int(round(src_fps / fps_out)), 1)
    frames, i = [], 0
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        if i % step == 0:
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        i += 1
    cap.release()
    return frames


class Poller(threading.Thread):
    """Watches /api/state and records when the word list and the sentence change."""

    def __init__(self, base: str, t0: float):
        super().__init__(daemon=True)
        self.base, self.t0 = base.rstrip("/"), t0
        self.events = []          # (seconds since t0, kind, value)
        self._halt = threading.Event()
        self._glosses, self._english = [], ""
        self.error = None

    def _get(self, path, method="GET"):
        req = urllib.request.Request(self.base + path, headers=self._cookie_header(), method=method)
        with urllib.request.urlopen(req, timeout=3) as r:
            if r.headers.get("Set-Cookie") and not hasattr(self, "_cookie"):
                self._cookie = r.headers["Set-Cookie"].split(";", 1)[0]
            return r.read()

    def _cookie_header(self):
        return {"Cookie": self._cookie} if hasattr(self, "_cookie") else {}

    def clear_viewer(self):
        """Empty the word list and sentence so the run starts clean (claims the pairing if still free)."""
        try:
            self._get("/api/clear", method="POST")
        except urllib.error.HTTPError as exc:
            if exc.code != 403:
                raise
            self._get("/")
            self._get("/api/clear", method="POST")

    def run(self):
        claimed = False
        while not self._halt.is_set():
            try:
                state = json.loads(self._get("/api/state"))
            except urllib.error.HTTPError as exc:
                if exc.code == 403 and not claimed:
                    claimed = True
                    try:
                        self._get("/")   # nothing paired yet: this script becomes the owner
                    except Exception as exc2:
                        self.error = f"viewer refused the script ({exc2!r}); run main.py with PREVIEW_PAIRING=0"
                        return
                    continue
                self.error = f"viewer refused the script (HTTP {exc.code}); run main.py with PREVIEW_PAIRING=0"
                return
            except Exception:
                time.sleep(0.2)
                continue
            now = time.monotonic() - self.t0
            if state["glosses"] != self._glosses:
                self._glosses = list(state["glosses"])
                self.events.append((now, "words", " ".join(self._glosses)))
            if state["english"] != self._english:
                self._english = state["english"]
                if self._english:
                    self.events.append((now, "sentence", self._english))
            time.sleep(0.05)

    def stop(self):
        self._halt.set()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("words", nargs="+", help="words to sign, in order (e.g. doctor want water)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5000)
    ap.add_argument("--viewer", default="", help="viewer URL to poll, e.g. http://127.0.0.1:8000")
    ap.add_argument("--fps", type=float, default=15.0, help="stream frame rate (the glasses send 15)")
    ap.add_argument("--tail", type=float, default=8.0, help="seconds of resting picture after the last clip")
    ap.add_argument("--position", type=float, default=2.0,
                    help="seconds of video-only positioning (button press 1) before the START "
                         "control frame (press 2); the clips play after it")
    ap.add_argument("--take", type=int, default=0, help="which test clip of each word (0, 1, 2 ...)")
    ap.add_argument("--split", default=DEFAULT_SPLIT)
    args = ap.parse_args()

    try:
        import av
    except ImportError:
        print("PyAV is missing: pip install av==17.0.0 --no-deps", file=sys.stderr)
        return 2

    clips = [pick_clip(w, args.split, args.take) for w in args.words]
    all_frames, boundaries = [], []
    for word, path in zip(args.words, clips):
        frames = read_frames(path, args.fps)
        print(f"{word:16} {os.path.relpath(path, REPO)}  ({len(frames)} frames)")
        boundaries.append((word, len(all_frames)))
        all_frames.extend(frames)
    if not all_frames:
        print("No frames read.", file=sys.stderr)
        return 2
    h, w = all_frames[0].shape[:2]
    tail_frames = int(args.tail * args.fps)
    all_frames.extend([all_frames[-1]] * tail_frames)
    position_frames = max(int(args.position * args.fps), 0)
    all_frames[:0] = [all_frames[0]] * position_frames
    clip_frames = len(all_frames) - tail_frames

    ctx = av.CodecContext.create("libx264", "w")
    ctx.width, ctx.height, ctx.pix_fmt = w, h, "yuv420p"
    ctx.time_base = Fraction(1, int(args.fps))
    ctx.framerate = Fraction(int(args.fps), 1)
    ctx.options = {"preset": "ultrafast", "tune": "zerolatency", "g": str(int(args.fps)), "crf": "23"}
    ctx.open()

    print(f"connecting to {args.host}:{args.port} ...")
    sock = None
    for _ in range(100):
        try:
            sock = socket.create_connection((args.host, args.port), timeout=3)
            break
        except OSError:
            time.sleep(0.3)
    if sock is None:
        print("Could not connect. Is main.py running?", file=sys.stderr)
        return 2
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    t0 = time.monotonic()
    poller = None
    if args.viewer:
        poller = Poller(args.viewer, t0)
        try:
            poller.clear_viewer()
        except Exception as exc:
            print(f"could not clear the viewer ({exc!r}); continuing", file=sys.stderr)
        poller.start()

    interval = 1.0 / args.fps
    clip_end_at = None
    sent = 0
    for i, rgb in enumerate(all_frames):
        due = t0 + i * interval
        delay = due - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        if i == position_frames:
            # Button press 2: the same framing as video, so it stays in order with the frames.
            control = b"ASLCTL START"
            sock.sendall(struct.pack(">I", len(control)) + control)
            print(f"[{time.monotonic() - t0:6.2f}s] sent START (model on) after {args.position:g}s of positioning")
        frame = av.VideoFrame.from_ndarray(rgb, format="rgb24").reformat(format="yuv420p")
        frame.pts = i
        for pkt in ctx.encode(frame):
            data = bytes(pkt)
            sock.sendall(struct.pack(">I", len(data)) + data)
            sent += 1
        if i == clip_frames - 1:
            clip_end_at = time.monotonic() - t0
            print(f"[{clip_end_at:6.2f}s] last clip finished; holding the picture for {args.tail:.0f}s")
    sock.close()
    time.sleep(0.5)
    if poller is not None:
        poller.stop()
        poller.join(timeout=2)

    print(f"\nsent {sent} H.264 packets, {len(all_frames)} frames at {args.fps:g} fps")
    if poller is None:
        return 0
    if poller.error:
        print(poller.error)
        return 1
    print("\nEvents seen by the viewer (seconds since the first frame):")
    for t, kind, value in poller.events:
        print(f"  {t:6.2f}s  {kind:8} {value}")
    words = [e for e in poller.events if e[1] == "words"]
    sentences = [e for e in poller.events if e[1] == "sentence"]
    print("\nSummary:")
    print(f"  clips ended at            {clip_end_at:6.2f}s")
    if words:
        print(f"  last word accepted at     {words[-1][0]:6.2f}s  ({words[-1][0] - clip_end_at:+.2f}s after the clips ended)")
    else:
        print("  no word was accepted")
    if sentences and words:
        print(f"  sentence appeared at      {sentences[-1][0]:6.2f}s  ({sentences[-1][0] - words[-1][0]:+.2f}s after the last word, "
              f"{sentences[-1][0] - clip_end_at:+.2f}s after the clips ended)")
        print(f"  sentence: {sentences[-1][2]!r}")
    elif words:
        print("  no sentence appeared (is Ollama running, and was --tail long enough?)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
