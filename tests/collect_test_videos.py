#!/usr/bin/env python3
"""Record the 36-word TEST clips with your laptop webcam. One person records their share of the words.

Needs only:  pip install opencv-python numpy      (Python 3.8 or newer, a desktop session, a webcam)

    python tests/collect_test_videos.py --name aaron --part 1     # person 1 of 3: words 1-12
    python tests/collect_test_videos.py --name min --part 2       # person 2 of 3: words 13-24
    python tests/collect_test_videos.py --name robert --part 3    # person 3 of 3: words 25-36
    python tests/collect_test_videos.py --name aaron --list       # what is left, no camera
    python tests/collect_test_videos.py --name aaron --part 1 --zip   # also make a zip to send around

Each word gets 3 good takes. For every take the word flashes, a 3-2-1 countdown runs, and 90 frames (3 s)
are recorded at 640x360, 30 fps, like the training clips. Then the take replays and you decide:

    ENTER or G   good - save it       B   bad - record it again       SPACE   pause / play
    1 / 2 / 3    replay speed 1x / 0.5x / 0.25x       , and .   step back / forward while paused
    Q or ESC     stop (everything you already saved stays)

Before every new word it waits, so press SPACE when you are ready for the next sign.

Everything goes into one folder, tests/videos/<word>/<word>_<name>_<NNN>.mp4, plus one manifest.csv, so
the three people's folders can be copied together without mixing anything up. Run the same command again
and it carries on with what is missing. Keep your head and both hands in frame, and sign each word once.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import io
import math
import re
import shutil
import sys
import tempfile
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path

try:
    import cv2
    import numpy as np
except ImportError:  # reported with a clear message in main()
    cv2 = np = None

# Same 36 words (and order) as the asl_36word_* models; tests/test_collect_test_videos.py checks this.
WORDS = (
    "allergy", "arm", "back", "bathroom", "breathe", "cant", "chest", "cold", "cough", "dizzy", "doctor",
    "dont_understand", "eat", "family", "fever", "head", "help", "hot", "left", "leg", "medicine", "need", "no",
    "pain", "right", "sick", "stomach", "strong", "thank_you", "throat", "vomit", "wait", "want", "water", "worse",
    "yes",
)
DISPLAY_OVERRIDES = {"dont_understand": "DON'T UNDERSTAND", "cant": "CAN'T"}
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "videos"
# Same columns as the Colab collection notebooks, so manifests from both can be merged.
MANIFEST_COLUMNS = [
    "word", "person", "take", "file_base", "clip_file", "fps", "num_frames", "width", "height",
    "camera_fps", "measured_fps", "max_gap_ms", "dup_frames", "jpeg_quality", "saved_utc",
]
VIEW_W, VIEW_H = 960, 540  # size of the preview window


class StopSession(Exception):
    """The person pressed Q / Esc or closed the window."""


class CameraError(RuntimeError):
    pass


# ------------------------------------------------------------------ words, people, file names
def display_name(word: str) -> str:
    return DISPLAY_OVERRIDES.get(word, word.replace("_", " ").upper())


def words_for_part(part: int, parts: int = 3) -> list[str]:
    """One person's share of the word list: part 1 of 3 is words 1-12, part 2 is 13-24, part 3 is 25-36."""
    if parts < 1 or not 1 <= part <= parts:
        raise ValueError(f"--part must be between 1 and {parts}.")
    size = math.ceil(len(WORDS) / parts)
    return list(WORDS[(part - 1) * size:part * size])


def clean_name(raw: str) -> str:
    """Lowercase letters, digits and dashes only, so the file name can be split on '_' later."""
    name = re.sub(r"[^a-z0-9]+", "-", raw.strip().lower()).strip("-")
    if not name:
        raise ValueError("Give your name with --name, using letters or digits.")
    return name


def clip_path(output: Path, word: str, person: str, number: int) -> Path:
    return output / word / f"{word}_{person}_{number:03d}.mp4"


def existing_numbers(output: Path, word: str, person: str) -> list[int]:
    """Take numbers already saved for this person and word."""
    pattern = re.compile(rf"^{re.escape(word)}_{re.escape(person)}_(\d+)\.mp4$")
    folder = output / word
    if not folder.is_dir():
        return []
    return sorted(int(m.group(1)) for f in folder.iterdir() if (m := pattern.match(f.name)))


def plan(output: Path, person: str, words, takes: int) -> list[tuple[str, int]]:
    """(word, take number) still to record: tops each word up to `takes` clips for this person."""
    todo = []
    for word in words:
        have = existing_numbers(output, word, person)
        next_number = (have[-1] if have else 0) + 1
        todo += [(word, next_number + i) for i in range(max(takes - len(have), 0))]
    return todo


# ------------------------------------------------------------------ frames and clips
def prepare_frame(bgr, size: tuple[int, int]):
    """Center-crop to the target aspect ratio (never stretch), then resize to size = (width, height)."""
    width, height = size
    h, w = bgr.shape[:2]
    target = width / height
    if abs(w / h - target) > 0.01:
        if w / h > target:
            new_w = int(round(h * target))
            x0 = (w - new_w) // 2
            bgr = bgr[:, x0:x0 + new_w]
        else:
            new_h = int(round(w / target))
            y0 = (h - new_h) // 2
            bgr = bgr[y0:y0 + new_h]
    if bgr.shape[1] != width or bgr.shape[0] != height:
        bgr = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(bgr)


def measure(timestamps_ms, fps: int) -> dict:
    """Capture-timing check: did the camera really deliver `fps` frames per second?"""
    ts = [float(t) for t in timestamps_ms]
    if len(ts) >= 2 and ts[-1] > ts[0]:
        measured = (len(ts) - 1) / ((ts[-1] - ts[0]) / 1000.0)
        gap = max(b - a for a, b in zip(ts[:-1], ts[1:]))
    else:
        measured, gap = 0.0, 0.0
    stuttered = measured < 0.85 * fps or gap > 3.0 * 1000.0 / fps
    return {"measured_fps": measured, "max_gap_ms": gap, "stuttered": stuttered}


def write_clip(frames, path: Path, fps: int, size: tuple[int, int]) -> None:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), size)
    try:
        if not writer.isOpened():
            raise RuntimeError("OpenCV could not create an MP4 file. Check write access in the output folder.")
        for frame in frames:
            writer.write(frame)
    finally:
        writer.release()


def verify_clip(path: Path, expected_frames: int, size: tuple[int, int]) -> None:
    """Re-open the written clip so an unreadable or truncated file is never kept as 'good'."""
    cap = cv2.VideoCapture(str(path))
    try:
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok or abs(count - expected_frames) > 1 or (frame.shape[1], frame.shape[0]) != tuple(size):
        raise RuntimeError(f"the written clip looks wrong ({count} frames, expected {expected_frames}); not saved")


def append_manifest(manifest: Path, row: dict) -> None:
    """Append one row; an existing header (e.g. from the Colab notebooks) is kept and filled as far as possible."""
    fieldnames = MANIFEST_COLUMNS
    new_file = not manifest.exists() or manifest.stat().st_size == 0
    if not new_file:
        with manifest.open(newline="", encoding="utf-8") as fh:
            header = next(csv.reader(fh), None)
        if header:
            fieldnames = header
    with manifest.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore", restval="")
        if new_file:
            writer.writeheader()
        writer.writerow(row)


# ------------------------------------------------------------------ summary and zip
def summary_lines(output: Path, person: str, words, takes: int) -> list[str]:
    counts = {w: len(existing_numbers(output, w, person)) for w in words}
    total, goal = sum(min(n, takes) for n in counts.values()), len(words) * takes
    lines = [f"Person: {person}   Words: {len(words)}   Target: {takes} clips per word",
             f"Saved: {total} of {goal} clips", f"Folder: {output}"]
    for w in words:
        lines.append(f"  {'ok     ' if counts[w] >= takes else 'MISSING'} {w:<16} {counts[w]} / {takes}")
    missing = [w for w in words if counts[w] < takes]
    lines.append("All words done." if not missing else "Run the same command again to finish: " + ", ".join(missing))
    return lines


def make_zip(output: Path, person: str, words, zip_path: Path) -> Path:
    """Zip this person's clips (word folders) plus their rows of manifest.csv."""
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for word in words:
            for number in existing_numbers(output, word, person):
                path = clip_path(output, word, person, number)
                zf.write(path, f"{word}/{path.name}")
        manifest = output / "manifest.csv"
        if manifest.exists():
            with manifest.open(newline="", encoding="utf-8") as fh:
                rows = [r for r in csv.DictReader(fh) if r.get("person") == person]
                names = list(rows[0].keys()) if rows else MANIFEST_COLUMNS
            buffer = io.StringIO()
            writer = csv.DictWriter(buffer, fieldnames=names, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(rows)
            zf.writestr("manifest.csv", buffer.getvalue())
    return zip_path


# ------------------------------------------------------------------ drawing
FONT = cv2.FONT_HERSHEY_SIMPLEX if cv2 is not None else 0


def _fit_scale(text: str, max_width: int, base: float, thickness: int) -> float:
    scale = base
    while scale > 0.4 and cv2.getTextSize(text, FONT, scale, thickness)[0][0] > max_width:
        scale -= 0.1
    return scale


def put_text(img, text, org, scale=0.7, color=(255, 255, 255), thickness=2) -> None:
    cv2.putText(img, text, org, FONT, scale, (0, 0, 0), thickness + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, color, thickness, cv2.LINE_AA)


def center_text(img, text, y, base_scale, color=(255, 255, 255), thickness=3) -> None:
    scale = _fit_scale(text, int(img.shape[1] * 0.9), base_scale, thickness)
    (w, h), _ = cv2.getTextSize(text, FONT, scale, thickness)
    put_text(img, text, ((img.shape[1] - w) // 2, y + h // 2), scale, color, thickness)


def dim(img, amount: float):
    return cv2.addWeighted(img, 1 - amount, np.zeros_like(img), amount, 0)


def to_view(prepared, mirror: bool = False):
    view = cv2.flip(prepared, 1) if mirror else prepared
    return cv2.resize(view, (VIEW_W, VIEW_H), interpolation=cv2.INTER_LINEAR)


def draw_header(view, word: str, status: str) -> None:
    cv2.rectangle(view, (0, 0), (VIEW_W, 36), (0, 0, 0), -1)
    put_text(view, display_name(word), (12, 26), 0.8, (255, 255, 255), 2)
    (w, _), _ = cv2.getTextSize(status, FONT, 0.6, 1)
    put_text(view, status, (VIEW_W - w - 12, 25), 0.6, (200, 200, 200), 1)


def draw_banner(view, word: str, sub: str, status: str):
    view = dim(view, 0.6)
    draw_header(view, word, status)
    center_text(view, display_name(word), int(VIEW_H * 0.42), 3.2)
    center_text(view, sub, int(VIEW_H * 0.74), 0.9, (205, 205, 205), 2)
    return view


def draw_countdown(view, word: str, number: int, status: str):
    view = dim(view, 0.35)
    draw_header(view, word, status)
    center_text(view, str(number), int(VIEW_H * 0.52), 7.0, thickness=8)
    return view


def draw_recording(view, word: str, done: int, total: int, status: str):
    draw_header(view, word, status)
    cv2.circle(view, (VIEW_W - 190, 70), 10, (60, 60, 235), -1)
    put_text(view, f"REC {done}/{total}", (VIEW_W - 170, 78), 0.8, (255, 255, 255), 2)
    cv2.rectangle(view, (0, VIEW_H - 8), (int(VIEW_W * done / max(total, 1)), VIEW_H), (60, 60, 235), -1)
    return view


def draw_review(view, word: str, take_label: str, index: int, count: int, speed: float, paused: bool,
                qa: dict, fps: int):
    draw_header(view, word, f"REVIEW  {take_label}")
    state = "paused" if paused else f"{speed:g}x"
    put_text(view, f"replay {index + 1}/{count}  {state}", (VIEW_W - 270, 66), 0.6, (230, 230, 230), 1)
    note = f"{qa['measured_fps']:.1f} fps measured, max gap {qa['max_gap_ms']:.0f} ms"
    if qa["stuttered"]:
        note = f"WARNING: camera stuttered ({qa['measured_fps']:.0f} fps) - press B to redo"
        put_text(view, note, (12, VIEW_H - 62), 0.62, (80, 215, 255), 2)
    else:
        put_text(view, note, (12, VIEW_H - 62), 0.55, (200, 200, 200), 1)
    put_text(view, "Check: head and BOTH hands stayed in frame, and you signed once.", (12, VIEW_H - 38), 0.6,
             (255, 255, 255), 1)
    put_text(view, "ENTER/G = good, save    B = bad, redo    SPACE = pause    1 2 3 = speed    Q = stop",
             (12, VIEW_H - 14), 0.6, (140, 235, 160), 1)
    return view


# ------------------------------------------------------------------ the window
class Window:
    """Preview window. show() returns the pressed key (255 = none) and raises StopSession on Q / Esc / close."""

    NAME = "ASL test clips"

    def __init__(self):
        cv2.namedWindow(self.NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.NAME, VIEW_W, VIEW_H)

    def show(self, img, state: str, delay_ms: int = 1) -> int:
        cv2.imshow(self.NAME, img)
        key = cv2.waitKey(max(int(delay_ms), 1)) & 0xFF
        if key in (27, ord("q"), ord("Q")):
            raise StopSession
        try:
            visible = cv2.getWindowProperty(self.NAME, cv2.WND_PROP_VISIBLE)
        except cv2.error:
            raise StopSession from None
        if visible < 1:
            raise StopSession
        return key

    def close(self) -> None:
        cv2.destroyAllWindows()


def open_camera(index: int, width: int, height: int, fps: int):
    backends = [cv2.CAP_DSHOW, cv2.CAP_ANY] if sys.platform == "win32" else [cv2.CAP_ANY]
    for backend in backends:
        camera = cv2.VideoCapture(index, backend)
        if camera.isOpened():
            # ask for 1280x720 like the browser notebooks; frames are centre-cropped to 16:9 and shrunk anyway
            for prop, value in ((cv2.CAP_PROP_FRAME_WIDTH, 1280), (cv2.CAP_PROP_FRAME_HEIGHT, 720),
                                (cv2.CAP_PROP_FPS, fps)):
                camera.set(prop, value)
            for _ in range(5):  # let exposure settle
                camera.read()
            return camera
        camera.release()
    raise CameraError(f"Cannot open camera {index}. Close other apps using the webcam or try --camera 1.")


# ------------------------------------------------------------------ the session
@dataclass
class Config:
    output: Path
    person: str
    words: list
    takes: int = 3
    fps: int = 30
    width: int = 640
    height: int = 360
    frames: int = 90
    countdown: int = 3
    flash_s: float = 1.5
    step_s: float = 1.0
    mirror: bool = False

    @property
    def size(self) -> tuple[int, int]:
        return self.width, self.height


class Collector:
    def __init__(self, cfg: Config, camera, window):
        self.cfg, self.camera, self.window = cfg, camera, window
        self.camera_fps = float(camera.get(cv2.CAP_PROP_FPS) or 0) if hasattr(camera, "get") else 0.0
        self.cfg.output.mkdir(parents=True, exist_ok=True)

    # -- small helpers
    def _live(self):
        ok, bgr = self.camera.read()
        if not ok or bgr is None or not getattr(bgr, "size", 1):
            raise CameraError("The webcam stopped supplying frames. Close other camera apps and run it again.")
        return prepare_frame(bgr, self.cfg.size)

    def _status(self, word: str) -> str:
        c = self.cfg
        done = sum(min(len(existing_numbers(c.output, w, c.person)), c.takes) for w in c.words)
        return f"word {c.words.index(word) + 1}/{len(c.words)}   {done}/{len(c.words) * c.takes} clips saved"

    def _hold(self, seconds: float, word: str, state: str, draw) -> None:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self.window.show(draw(to_view(self._live(), self.cfg.mirror)), state, 1)

    # -- one word
    def wait_for_word(self, word: str) -> None:
        status = self._status(word)
        while True:
            view = to_view(self._live(), self.cfg.mirror)
            key = self.window.show(draw_banner(view, word, "next word  -  press SPACE when you are ready  (Q = stop)",
                                               status), "wait", 1)
            if key == ord(" "):
                return

    def flash_and_countdown(self, word: str, take_no: int) -> None:
        c, status = self.cfg, self._status(word)
        self._hold(c.flash_s, word, "flash", lambda v: draw_banner(
            v, word, f"take {take_no} of {c.takes}  -  get ready", status))
        for n in range(c.countdown, 0, -1):
            self._hold(c.step_s, word, "countdown", lambda v, n=n: draw_countdown(v, word, n, status))

    def record(self, word: str):
        """Capture cfg.frames frames at cfg.fps. Returns (frames, timestamps in ms), or None if the camera is too slow."""
        c, status = self.cfg, self._status(word)
        interval = 1.0 / c.fps
        frames, stamps, start = [], [], None
        while len(frames) < c.frames:
            frame = self._live()
            now = time.monotonic()
            start = now if start is None else start
            if now - start > 3 * c.frames * interval:
                return None  # far too slow; the caller discards the take
            if now >= start + len(frames) * interval - interval / 2:
                frames.append(frame)
                stamps.append((now - start) * 1000.0)
            self.window.show(draw_recording(to_view(frame, c.mirror), word, len(frames), c.frames, status),
                             "recording", 1)
        return frames, stamps

    def review(self, word: str, frames, qa: dict, take_no: int) -> str:
        """Replay the take until the person decides: 'good' or 'bad'."""
        c = self.cfg
        views = [to_view(f) for f in frames]
        pos, speed, paused, last = 0.0, 1.0, False, time.monotonic()
        while True:
            now = time.monotonic()
            if not paused:
                pos = (pos + (now - last) * c.fps * speed) % len(views)
            last = now
            index = int(pos)
            img = draw_review(views[index].copy(), word, f"take {take_no} of {c.takes}", index, len(views), speed,
                              paused, qa, c.fps)
            key = self.window.show(img, "review", 15)
            if key in (13, 10, ord("g"), ord("G")):
                return "good"
            if key in (ord("b"), ord("B"), ord("r"), ord("R"), 8):
                return "bad"
            if key == ord(" "):
                paused = not paused
            elif key in (ord("1"), ord("2"), ord("3")):
                speed = {ord("1"): 1.0, ord("2"): 0.5, ord("3"): 0.25}[key]
            elif key in (ord(","), ord(".")):
                paused = True
                pos = (pos + (1 if key == ord(".") else -1)) % len(views)

    def save(self, word: str, frames, qa: dict) -> Path:
        c = self.cfg
        numbers = existing_numbers(c.output, word, c.person)
        number = (numbers[-1] if numbers else 0) + 1
        final = clip_path(c.output, word, c.person, number)
        final.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".capture-", dir=c.output) as scratch:
            pending = Path(scratch) / final.name
            write_clip(frames, pending, c.fps, c.size)
            verify_clip(pending, len(frames), c.size)
            shutil.move(str(pending), str(final))
        append_manifest(c.output / "manifest.csv", {
            "word": word, "person": c.person, "take": number, "file_base": final.stem, "clip_file": final.name,
            "fps": c.fps, "num_frames": len(frames), "width": c.width, "height": c.height,
            "camera_fps": round(self.camera_fps, 1) if self.camera_fps else "",
            "measured_fps": round(qa["measured_fps"], 2), "max_gap_ms": round(qa["max_gap_ms"], 1),
            "dup_frames": -1, "jpeg_quality": "",
            "saved_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        })
        return final

    # -- the whole session
    def run(self, todo: list[tuple[str, int]]) -> int:
        """Record every word in `todo` (words in list order, takes topped up). Returns how many clips were saved."""
        c, saved = self.cfg, 0
        remaining = {}
        for word, _ in todo:
            remaining[word] = remaining.get(word, 0) + 1
        try:
            for word, count in remaining.items():
                self.wait_for_word(word)
                while count > 0:
                    take_no = len(existing_numbers(c.output, word, c.person)) + 1
                    self.flash_and_countdown(word, take_no)
                    taken = self.record(word)
                    if taken is None:
                        print("Take discarded: the camera was far too slow. Close other camera apps.", file=sys.stderr,
                              flush=True)
                        continue
                    frames, stamps = taken
                    qa = measure(stamps, c.fps)
                    if self.review(word, frames, qa, take_no) == "good":
                        final = self.save(word, frames, qa)
                        saved += 1
                        count -= 1
                        print(f"Saved {final.relative_to(c.output).as_posix()}", flush=True)
        except StopSession:
            pass
        return saved


# ------------------------------------------------------------------ command line
def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", "--signer", dest="name", required=True,
                    help="Your first name (it goes into the file names), e.g. aaron.")
    ap.add_argument("--part", type=int, help="Your share of the words: 1, 2 or 3 (12 words each, see --parts).")
    ap.add_argument("--parts", type=int, default=3, help="How many people share the words (default: 3).")
    ap.add_argument("--words", nargs="+", choices=WORDS, metavar="WORD",
                    help="Or name the words yourself (default: all 36).")
    ap.add_argument("--takes", type=int, default=3, help="Good takes per word (default: 3).")
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Folder for the clips (default: tests/videos).")
    ap.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0).")
    ap.add_argument("--mirror", action="store_true", help="Mirror the live preview only (saved clips are never mirrored).")
    ap.add_argument("--list", action="store_true", help="Show what is still to record and exit (no camera).")
    ap.add_argument("--zip", action="store_true", help="When done, also zip your clips next to the output folder.")
    ap.add_argument("--fps", type=int, default=30, help="Frames per second (default: 30; keep it for the whole team).")
    ap.add_argument("--seconds", type=float, default=3, help="Clip length in seconds (default: 3).")
    return ap.parse_args(argv)


def validate(args) -> tuple[str, list[str], int]:
    """Returns (person, words, frames per clip)."""
    person = clean_name(args.name)
    if args.part is not None and args.words:
        raise ValueError("Use either --part or --words, not both.")
    if args.part is not None:
        words = words_for_part(args.part, args.parts)
    else:
        words = list(args.words or WORDS)
    if args.takes < 1 or args.fps < 1 or args.camera < 0:
        raise ValueError("--takes and --fps must be positive and --camera cannot be negative.")
    frames = args.seconds * args.fps
    if not math.isfinite(frames) or frames < 2 or not math.isclose(frames, round(frames), rel_tol=0, abs_tol=1e-6):
        raise ValueError("Choose --seconds and --fps that give a whole number of frames.")
    return person, words, round(frames)


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        person, words, frames = validate(args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    output = args.output.resolve()
    todo = plan(output, person, words, args.takes)
    if args.list:
        print(f"{len(todo)} clips left for '{person}' ({len(words)} words x {args.takes} takes).")
        print("Words: " + ", ".join(words))
        return 0
    if not todo:
        print("\n".join(summary_lines(output, person, words, args.takes)))
        return 0
    if cv2 is None:
        print("error: this needs OpenCV and NumPy.  Run:  pip install opencv-python numpy", file=sys.stderr)
        return 1
    cfg = Config(output=output, person=person, words=words, takes=args.takes, fps=args.fps, frames=frames,
                 mirror=args.mirror)
    window = camera = None
    try:
        camera = open_camera(args.camera, cfg.width, cfg.height, cfg.fps)
        window = Window()
        print(f"Recording {len(todo)} clips for '{person}': {', '.join(words)}")
        print("Click the preview window, then follow the on-screen prompts (SPACE to start each word).", flush=True)
        saved = Collector(cfg, camera, window).run(todo)
        print(f"Saved {saved} clip(s) in {output}")
    except (CameraError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        pass
    finally:
        if camera is not None:
            camera.release()
        if window is not None:
            window.close()
    print("\n".join(summary_lines(output, person, words, args.takes)))
    if args.zip:
        zip_path = make_zip(output, person, words, output.parent / f"asl_test_{person}.zip")
        print(f"Zip for sharing: {zip_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
