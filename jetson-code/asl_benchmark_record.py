"""Record and review labeled webcam clips for the ASL benchmark."""
from __future__ import annotations

from contextlib import contextmanager
import csv
from dataclasses import dataclass
import errno
import math
import os
from pathlib import Path
import random
import shutil
import sys
import tempfile
import time
from uuid import uuid4

from asl_benchmark_common import MANIFEST_COLUMNS, SHARED_SIGNS, check_video


WINDOW_TITLE = "ASL benchmark recorder"
RECORD_COLUMNS = (*MANIFEST_COLUMNS, "source_fps", "source_frame_count", "repeated_frames")


class _StopRecording(Exception):
    pass


@dataclass(frozen=True)
class CaptureStats:
    source_fps: float
    source_frame_count: int
    repeated_frames: int


def add_arguments(parser) -> None:
    parser.add_argument("--output", required=True, type=Path, help="Folder for the clips and manifest.csv.")
    parser.add_argument("--signer", required=True, help="Anonymous signer ID, for example signer-01.")
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0).")
    parser.add_argument("--takes", type=int, default=3, help="Accepted takes per sign (default: 3).")
    parser.add_argument("--fps", type=int, default=30, help="Output frames per second (default: 30).")
    parser.add_argument("--width", type=int, default=640, help="Clip width in pixels (default: 640).")
    parser.add_argument("--height", type=int, default=360, help="Clip height in pixels (default: 360).")
    parser.add_argument("--seconds", type=float, default=3, help="Clip length in seconds (default: 3).")
    parser.add_argument("--countdown", type=int, default=2, help="Seconds from Space to recording (default: 2).")
    parser.add_argument("--seed", type=int, help="Use a reproducible order of sign prompts.")
    parser.add_argument("--signs", nargs="+", choices=SHARED_SIGNS, default=SHARED_SIGNS,
                        help=f"Signs to record (default: all {len(SHARED_SIGNS)} shared signs).")


def _validate_args(args) -> tuple[str, int]:
    signer = args.signer.strip()
    if not signer or not signer.isprintable():
        raise ValueError("Provide a nonempty, printable --signer ID.")
    if args.camera < 0 or args.countdown < 0 or args.takes < 1 or args.fps < 1:
        raise ValueError("Camera index and countdown must be nonnegative. Takes and FPS must be positive.")
    if any(size <= 0 or size % 2 for size in (args.width, args.height)):
        raise ValueError("Use positive, even values for --width and --height to encode MP4 clips.")
    frames = args.seconds * args.fps
    if not math.isfinite(frames) or frames < 2 or not math.isclose(frames, round(frames), rel_tol=0, abs_tol=1e-6):
        raise ValueError("Choose --seconds and --fps that produce a whole number of at least two frames.")
    if len(set(args.signs)) != len(args.signs):
        raise ValueError("List each sign at most once in --signs.")
    return signer, round(frames)


def _read_manifest(manifest: Path) -> tuple[tuple[str, ...], list[dict]]:
    with manifest.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns = tuple(reader.fieldnames or ())
        if not set(MANIFEST_COLUMNS).issubset(columns) or len(set(columns)) != len(columns):
            raise ValueError(f"{manifest} has an unexpected header.")
        rows = list(reader)
    if any(None in row or any(value is None for value in row.values()) for row in rows):
        raise ValueError(f"{manifest} contains a malformed row.")
    return columns, rows


def _load_existing(manifest: Path, video_format: tuple[int, ...]) -> list[dict]:
    if not manifest.exists():
        return []
    fields, rows = _read_manifest(manifest)
    if fields not in (MANIFEST_COLUMNS, RECORD_COLUMNS):
        raise ValueError(f"{manifest} has an unexpected header. Use a new --output folder.")
    columns = ("fps", "width", "height", "frame_count")
    for row in rows:
        try:
            recorded = tuple(float(row[field]) for field in columns)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{manifest} contains malformed video format metadata.") from exc
        if recorded != video_format:
            raise ValueError(
                f"Existing clips use {recorded[0]:g} FPS, {recorded[1]:g}x{recorded[2]:g} and "
                f"{recorded[3]:g} frames. Match those settings or choose a different --output folder."
            )
    return rows


@contextmanager
def _manifest_lock(manifest: Path):
    # Keep the sidecar inode stable. Closing the handle also releases the lock
    # after an abnormal exit, so a stale sidecar never blocks later recordings.
    with manifest.with_name(".manifest.lock").open("a+b") as handle:
        try:
            if os.name == "nt":
                import msvcrt

                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise
            raise RuntimeError(f"Another recorder is saving to {manifest.parent}. Retry after it finishes.") from exc
        yield


@contextmanager
def _staged_manifest(manifest: Path, columns: tuple[str, ...], rows: list[dict]):
    stream = tempfile.NamedTemporaryFile(mode="w", dir=manifest.parent, prefix=".manifest-", suffix=".csv",
                                         encoding="utf-8", newline="", delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        yield temporary
    finally:
        temporary.unlink(missing_ok=True)


def _save_clip(pending: Path, final: Path, manifest: Path, clip_id: str, word: str, signer: str,
               video_format: tuple[int, ...], stats: CaptureStats) -> None:
    with _manifest_lock(manifest):
        rows = _load_existing(manifest, video_format)
        if final.exists() or any(row["id"] == clip_id for row in rows):
            raise RuntimeError(f"Clip ID {clip_id} already exists. Restart with a new recording session.")
        row = dict(zip(("fps", "width", "height", "frame_count"), video_format))
        row.update(id=clip_id, word=word, signer=signer, path=final.relative_to(manifest.parent).as_posix(),
                   source_fps=f"{stats.source_fps:.3f}", source_frame_count=stats.source_frame_count,
                   repeated_frames=stats.repeated_frames)
        with _staged_manifest(manifest, RECORD_COLUMNS, [*rows, row]) as temporary:
            pending.replace(final)
            try:
                temporary.replace(manifest)
            except OSError:
                final.unlink(missing_ok=True)
                raise


def discard(args) -> int:
    manifest = args.manifest.resolve()
    if not args.last and args.clip is None:
        _, rows = _read_manifest(manifest)
        if not rows:
            print("There are no saved clips in this manifest.")
        for row in rows:
            print(f"{row['id']}  {row['word'].replace('_', ' ')}  {row['signer']}  {row['path']}")
        return 0

    if not manifest.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest}")
    with _manifest_lock(manifest):
        columns, rows = _read_manifest(manifest)
        if not rows:
            raise ValueError("There are no saved clips in this manifest.")
        clip_id = rows[-1]["id"] if args.last else args.clip
        matches = [row for row in rows if row["id"] == clip_id]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one saved clip with ID {clip_id!r}.")
        row = matches[0]
        relative = Path(row["path"])
        original = manifest.parent / relative
        source = original.resolve()
        if (relative.is_absolute() or not source.is_relative_to(manifest.parent)
                or original.is_symlink() or source.suffix.lower() != ".mp4" or not source.is_file()):
            raise ValueError(f"Clip {clip_id!r} must point to a saved MP4 within the recording folder.")
        remaining = [other for other in rows if other is not row]
        if any((manifest.parent / other["path"]).resolve() == source for other in remaining):
            raise ValueError(f"Another manifest row points to the same MP4 as {clip_id!r}.")
        archive_root = (manifest.parent / "discarded").resolve()
        if not archive_root.is_relative_to(manifest.parent):
            raise ValueError("The discard folder must be within the recording folder.")
        archive_root.mkdir(exist_ok=True)
        archive = Path(tempfile.mkdtemp(dir=archive_root, prefix="clip-"))
        saved_video = archive / source.name
        saved_row = archive / "manifest-row.csv"
        try:
            # Keep the source available until the archive and replacement manifest are ready.
            shutil.copy2(source, saved_video)
            with _staged_manifest(saved_row, columns, [row]) as temporary_row:
                temporary_row.replace(saved_row)
            with _staged_manifest(manifest, columns, remaining) as temporary:
                temporary.replace(manifest)
        except OSError:
            saved_video.unlink(missing_ok=True)
            saved_row.unlink(missing_ok=True)
            archive.rmdir()
            raise
        try:
            source.unlink()
        except OSError as exc:
            print(f"Archived and excluded the clip. The original copy is still at {source}: {exc}", file=sys.stderr)
    print(f"Discarded {clip_id} ({row['word'].replace('_', ' ')}). Recovery copy: {saved_video}")
    return 0


def _read_frame(camera):
    ok, frame = camera.read()
    if not ok or frame is None or not frame.size:
        raise RuntimeError("The webcam stopped supplying frames. Close other camera apps and try again.")
    return frame


def _show(cv2, frame, lines: tuple[str, ...], delay: int = 1) -> int:
    height, width = frame.shape[:2]
    scale = min(640 / width, 360 / height)
    preview_width, preview_height = max(1, round(width * scale)), max(1, round(height * scale))
    if (width, height) == (preview_width, preview_height):
        preview = frame.copy()
    else:
        preview = cv2.resize(frame, (preview_width, preview_height), interpolation=cv2.INTER_AREA)
    left, top = (640 - preview_width) // 2, (360 - preview_height) // 2
    preview = cv2.copyMakeBorder(preview, top, 360 - preview_height - top, left,
                                 640 - preview_width - left, cv2.BORDER_CONSTANT)
    for index, line in enumerate(lines):
        origin = (12, 26 + 26 * index)
        cv2.putText(preview, line, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.63, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(preview, line, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.63, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.imshow(WINDOW_TITLE, preview)
    key = cv2.waitKey(delay) & 0xFF
    if key in (27, ord("q"), ord("Q")):
        raise _StopRecording
    try:
        visible = cv2.getWindowProperty(WINDOW_TITLE, cv2.WND_PROP_VISIBLE)
    except cv2.error:
        raise _StopRecording from None
    if visible < 1:
        raise _StopRecording
    return key


def _ready(cv2, camera, prepare_frame, size: tuple[int, int], prompt: str, countdown: int) -> None:
    while True:
        frame = prepare_frame(_read_frame(camera), size)
        if _show(cv2, frame, (prompt, "Space: start   Q / Esc: finish", "Keep your head and both hands in frame.")) == ord(" "):
            break
    deadline = time.monotonic() + countdown
    while time.monotonic() < deadline:
        frame = prepare_frame(_read_frame(camera), size)
        remaining = math.ceil(deadline - time.monotonic())
        if remaining <= 0:
            break
        _show(cv2, frame, (prompt, f"Starting in {remaining} ...", "Start from a neutral pose."))


def _record_clip(cv2, camera, prepare_frame, path: Path, prompt: str, fps: int,
                 size: tuple[int, int], frame_count: int) -> CaptureStats:
    """Resample timestamped camera reads onto the fixed output timeline."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), size)
    try:
        if not writer.isOpened():
            raise RuntimeError("OpenCV could not create an MP4 file. Check write access and install requirements-local.txt.")
        frame = _read_frame(camera)
        started = time.monotonic()
        previous = prepare_frame(frame, size)
        writer.write(previous)
        _show(cv2, previous, (prompt, f"RECORDING 1/{frame_count}", "Sign once, then return to neutral."))
        written = source_count = 1
        previous_at = 0.0
        next_preview = 1 / 15
        last_used = repeated = 0
        while written < frame_count:
            frame = _read_frame(camera)
            captured_at = time.monotonic() - started
            current = prepare_frame(frame, size)
            midpoint = (previous_at + captured_at) / 2
            # Assign each output slot to the closer of the two neighboring reads.
            # Wait for a real read at or beyond the final slot, even at low FPS.
            while written < frame_count and written / fps <= captured_at:
                use_previous = written / fps <= midpoint
                used = source_count - 1 if use_previous else source_count
                writer.write(previous if use_previous else current)
                repeated += used == last_used
                last_used = used
                written += 1
            source_count += 1
            previous, previous_at = current, captured_at
            if captured_at >= next_preview:
                _show(cv2, current, (prompt, f"RECORDING {written}/{frame_count}", "Sign once, then return to neutral."))
                next_preview = captured_at + 1 / 15
        return CaptureStats((source_count - 1) / previous_at, source_count, repeated)
    finally:
        writer.release()


def _review(cv2, path: Path, prompt: str, fps: int) -> bool:
    player = cv2.VideoCapture(str(path))
    try:
        delay = max(1, round(1000 / fps))
        while True:
            ok, frame = player.read()
            if not ok:
                player.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = player.read()
                if not ok:
                    raise RuntimeError(f"Could not replay {path.name} for review.")
            key = _show(cv2, frame, (f"Review: {prompt}", "Enter / Space: save   R: retake   Q / Esc: finish"), delay)
            if key in (10, 13, ord(" ")):
                return True
            if key in (ord("r"), ord("R")):
                return False
    finally:
        player.release()


def run(args) -> int:
    signer, frame_count = _validate_args(args)
    import cv2

    from holistic_lstm_infer import prepare_frame

    output = args.output.resolve()
    manifest = output / "manifest.csv"
    size = (args.width, args.height)
    video_format = (args.fps, *size, frame_count)
    _load_existing(manifest, video_format)
    clip_dir = output / "clips"
    clip_dir.mkdir(parents=True, exist_ok=True)
    session_id = uuid4().hex[:16]
    prompts = list(args.signs) * args.takes
    random.Random(args.seed).shuffle(prompts)

    camera = cv2.VideoCapture(args.camera)
    kept = 0
    window_opened = False
    try:
        if not camera.isOpened():
            raise RuntimeError(f"Cannot open camera {args.camera}. Check permissions or try another --camera index.")
        for property_id, value in ((cv2.CAP_PROP_FRAME_WIDTH, args.width),
                                   (cv2.CAP_PROP_FRAME_HEIGHT, args.height), (cv2.CAP_PROP_FPS, args.fps)):
            camera.set(property_id, value)
        try:
            cv2.namedWindow(WINDOW_TITLE, cv2.WINDOW_NORMAL)
        except cv2.error as exc:
            raise RuntimeError("OpenCV could not open the preview. Use a desktop session and install requirements-local.txt.") from exc
        window_opened = True
        cv2.resizeWindow(WINDOW_TITLE, 800, 450)
        print(f"Saving {len(prompts)} clips at {size[0]}x{size[1]}, {args.fps} FPS, {frame_count} frames each.")
        print("In the preview, press Space to start. After replay, Enter or Space saves and R retries.", flush=True)
        with tempfile.TemporaryDirectory(prefix=".capture-", dir=output) as scratch:
            pending = Path(scratch) / "pending.mp4"
            for index, word in enumerate(prompts, start=1):
                prompt = f"{index}/{len(prompts)}   {word.replace('_', ' ').upper()}"
                while True:
                    _ready(cv2, camera, prepare_frame, size, prompt, args.countdown)
                    stats = _record_clip(cv2, camera, prepare_frame, pending, prompt, args.fps, size, frame_count)
                    check_video(pending, args.fps, *size, frame_count)
                    print(f"Take ready at {args.fps} FPS. Webcam delivered {stats.source_fps:.1f} FPS "
                          f"with {stats.repeated_frames}/{frame_count} repeated output frames.", flush=True)
                    if _review(cv2, pending, prompt, args.fps):
                        break
                    pending.unlink(missing_ok=True)
                clip_id = f"{session_id}-{index:03d}"
                final = clip_dir / f"{clip_id}.mp4"
                _save_clip(pending, final, manifest, clip_id, word, signer, video_format, stats)
                kept += 1
                print(f"Saved {word.replace('_', ' ')} as {final.name}", flush=True)
    except (_StopRecording, KeyboardInterrupt):
        pass
    finally:
        camera.release()
        if window_opened:
            cv2.destroyAllWindows()
    print(f"Saved {kept}/{len(prompts)} clips in this session.")
    if manifest.is_file():
        print(f"Manifest: {manifest}")
    return 0
