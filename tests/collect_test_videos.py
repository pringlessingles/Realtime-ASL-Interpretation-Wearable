"""Record test clips of all 36 words with the laptop webcam: 3 takes of each word by default.

    python tests/collect_test_videos.py --signer aaron
    python tests/collect_test_videos.py --signer aaron --part 1            # one person's 12 of the 36 words
    python tests/collect_test_videos.py --signer aaron --words help pain   # or name the words yourself
    python tests/collect_test_videos.py --signer aaron --list              # show what is left, no camera

Clips are saved as tests/videos/<word>/<word>_<signer>_<NNN>.mp4 (640 x 360, 30 FPS, 3 seconds, the same
format as the training clips), so they can be scored against the models later.

In the preview: Space starts a take (after a short countdown), sign once and return to a neutral pose.
After the replay, Enter or Space keeps the clip, R retakes it, and Q or Esc stops. Clips already saved
stay. Run the same command again later and it only records what is missing, so a session can be split up.

Use a person who is NOT in the training clips if you want to know how the models do on someone new.
"""
from __future__ import annotations

import argparse
import math
import re
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "jetson-code"))

# Same 36 words (and order) as the asl_36word_* models; tests/test_collect_test_videos.py checks this.
WORDS = (
    "allergy", "arm", "back", "bathroom", "breathe", "cant", "chest", "cold", "cough", "dizzy", "doctor",
    "dont_understand", "eat", "family", "fever", "head", "help", "hot", "left", "leg", "medicine", "need", "no",
    "pain", "right", "sick", "stomach", "strong", "thank_you", "throat", "vomit", "wait", "want", "water", "worse",
    "yes",
)
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "videos"


def clean_signer(raw: str) -> str:
    """Lowercase letters, digits and dashes only, so the file name can be split on '_' later."""
    signer = re.sub(r"[^a-z0-9]+", "-", raw.strip().lower()).strip("-")
    if not signer:
        raise ValueError("Give a --signer name using letters or digits.")
    return signer


def existing_numbers(output: Path, word: str, signer: str) -> list[int]:
    """Take numbers already saved for this signer and word."""
    pattern = re.compile(rf"^{re.escape(word)}_{re.escape(signer)}_(\d+)\.mp4$")
    folder = output / word
    if not folder.is_dir():
        return []
    return sorted(int(m.group(1)) for f in folder.iterdir() if (m := pattern.match(f.name)))


def plan(output: Path, signer: str, words, takes: int) -> list[tuple[str, int]]:
    """(word, take number) still to record: tops each word up to `takes` clips for this signer."""
    todo = []
    for word in words:
        have = existing_numbers(output, word, signer)
        next_number = (have[-1] if have else 0) + 1
        todo += [(word, next_number + i) for i in range(max(takes - len(have), 0))]
    return todo


def words_for_part(part: int, parts: int = 3) -> list[str]:
    """One person's share of the word list: part 1 of 3 is words 1-12, part 2 is 13-24, part 3 is 25-36."""
    if parts < 1 or not 1 <= part <= parts:
        raise ValueError(f"--part must be between 1 and {parts}.")
    size = math.ceil(len(WORDS) / parts)
    return list(WORDS[(part - 1) * size:part * size])


def clip_path(output: Path, word: str, signer: str, number: int) -> Path:
    return output / word / f"{word}_{signer}_{number:03d}.mp4"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--signer", required=True, help="Name of the person signing, e.g. aaron.")
    ap.add_argument("--takes", type=int, default=3, help="Clips per word for this signer (default: 3).")
    ap.add_argument("--part", type=int, help="Record only this person's share of the words: 1, 2 or 3 "
                    "(12 words each, see --parts). Use --list to see the words.")
    ap.add_argument("--parts", type=int, default=3, help="How many people share the words (default: 3).")
    ap.add_argument("--words", nargs="+", choices=WORDS, metavar="WORD",
                    help="Or name the words yourself (default: all 36).")
    ap.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Folder for the clips (default: tests/videos).")
    ap.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0).")
    ap.add_argument("--fps", type=int, default=30, help="Frames per second (default: 30).")
    ap.add_argument("--width", type=int, default=640, help="Clip width (default: 640).")
    ap.add_argument("--height", type=int, default=360, help="Clip height (default: 360).")
    ap.add_argument("--seconds", type=float, default=3, help="Clip length in seconds (default: 3).")
    ap.add_argument("--countdown", type=int, default=2, help="Seconds from Space to recording (default: 2).")
    ap.add_argument("--list", action="store_true", help="Show what is still to record and exit (no camera).")
    return ap.parse_args(argv)


def validate(args) -> tuple[str, int]:
    signer = clean_signer(args.signer)
    if args.part is not None and args.words:
        raise ValueError("Use either --part or --words, not both.")
    if args.part is not None:
        args.words = words_for_part(args.part, args.parts)
    elif not args.words:
        args.words = list(WORDS)
    if args.takes < 1 or args.fps < 1 or args.camera < 0 or args.countdown < 0:
        raise ValueError("--takes and --fps must be positive; --camera and --countdown cannot be negative.")
    if any(size <= 0 or size % 2 for size in (args.width, args.height)):
        raise ValueError("Use positive, even values for --width and --height.")
    frames = args.seconds * args.fps
    if not math.isfinite(frames) or frames < 2 or not math.isclose(frames, round(frames), rel_tol=0, abs_tol=1e-6):
        raise ValueError("Choose --seconds and --fps that give a whole number of frames.")
    return signer, round(frames)


def record(args, signer: str, frame_count: int, todo: list[tuple[str, int]]) -> int:
    import cv2
    from asl_benchmark_common import check_video
    from asl_benchmark_record import (WINDOW_TITLE, _CaptureTooSlow, _ready, _record_clip, _review,
                                      _StopRecording)
    from holistic_lstm_infer import prepare_frame

    size = (args.width, args.height)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    camera = cv2.VideoCapture(args.camera)
    saved = 0
    window_opened = False
    try:
        if not camera.isOpened():
            raise RuntimeError(f"Cannot open camera {args.camera}. Close other camera apps or try --camera 1.")
        for prop, value in ((cv2.CAP_PROP_FRAME_WIDTH, args.width), (cv2.CAP_PROP_FRAME_HEIGHT, args.height),
                            (cv2.CAP_PROP_FPS, args.fps)):
            camera.set(prop, value)
        cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
        window_opened = True
        cv2.resizeWindow(WINDOW_TITLE, 800, 450)
        print(f"Recording {len(todo)} clips for '{signer}' at {size[0]}x{size[1]}, {args.fps} FPS, "
              f"{frame_count} frames each.")
        print("In the preview: Space starts, Enter/Space keeps the clip, R retakes, Q/Esc stops.", flush=True)
        with tempfile.TemporaryDirectory(prefix=".capture-", dir=output) as scratch:
            pending = Path(scratch) / "pending.mp4"
            for index, (word, number) in enumerate(todo, start=1):
                label = word.replace("_", " ").upper()
                prompt = f"{index}/{len(todo)}   {label}   (take {number})"
                message = "Keep your head and both hands in frame."
                while True:
                    _ready(cv2, camera, prepare_frame, size, prompt, args.countdown, message)
                    try:
                        _record_clip(cv2, camera, prepare_frame, pending, prompt, args.fps, size, frame_count)
                        check_video(pending, args.fps, *size, frame_count)
                    except (_CaptureTooSlow, ValueError) as exc:
                        print(f"Take discarded. {exc}", file=sys.stderr, flush=True)
                        pending.unlink(missing_ok=True)
                        message = "That take was not usable. Try again."
                        continue
                    if _review(cv2, pending, prompt, args.fps):
                        break
                    pending.unlink(missing_ok=True)
                final = clip_path(output, word, signer, number)
                final.parent.mkdir(parents=True, exist_ok=True)
                pending.replace(final)
                saved += 1
                print(f"Saved {final.relative_to(output).as_posix()}", flush=True)
    except (_StopRecording, KeyboardInterrupt):
        pass
    finally:
        camera.release()
        if window_opened:
            cv2.destroyAllWindows()
    left = len(todo) - saved
    print(f"Saved {saved} clips in {output}." + (f" {left} left; run the same command again to continue." if left else
                                                  " All done."))
    return 0


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        signer, frame_count = validate(args)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    todo = plan(args.output.resolve(), signer, args.words, args.takes)
    if args.list:
        words_left = sorted({w for w, _ in todo}, key=args.words.index)
        print(f"{len(todo)} clips left for '{signer}' ({len(args.words)} words x {args.takes} takes).")
        print("Words: " + ", ".join(args.words))
        if words_left and len(words_left) != len(args.words):
            print("Still missing clips: " + ", ".join(words_left))
        return 0
    if not todo:
        print(f"Nothing to do: '{signer}' already has {args.takes} clips for every chosen word.")
        return 0
    try:
        return record(args, signer, frame_count, todo)
    except RuntimeError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
