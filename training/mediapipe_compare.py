"""Compare MediaPipe settings on your recorded clips before training two models.

    python training/mediapipe_compare.py                      # 1 clip per word, all profiles
    python training/mediapipe_compare.py --per-word 2 --profiles old,hands1,both1

For each profile the same clips are run through asl_features.Detector (the code the training notebook
and the Nano both use) and these are reported:

  hand%     frames with at least one hand found (middle half of each clip, where the sign happens)
  two%      frames with both hands found
  flicker   times a hand appears or disappears, per 100 frames (lower = steadier tracking)
  jitter    average frame-to-frame change of the hand shape features while a hand stays found
            (lower = steadier; a hand that is lost and found again does not count)
  ms/frame  time per frame on THIS computer. The Nano is several times slower, so only compare the
            profiles with each other (the "x old" column), never with the Nano's numbers.

These are stand-ins, not accuracy: there is no ground truth for the landmarks. A profile that finds
more hands and flickers less is a good candidate for the "new" model, but the real test is training
both models on the same clips and comparing them on the same held-out clips.
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "jetson-code"))
import asl_features as F  # noqa: E402

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}
MAX_SIDE = 640
SAMPLE_FPS = 15

# name -> Detector arguments. "old" is what every model so far was trained with.
PROFILES = {
    "old": dict(model_complexity=0, hands_complexity=0, min_detection_confidence=0.5, min_tracking_confidence=0.5),
    "hands1": dict(model_complexity=0, hands_complexity=1, min_detection_confidence=0.5, min_tracking_confidence=0.5),
    "hands1_det3": dict(model_complexity=0, hands_complexity=1, min_detection_confidence=0.3, min_tracking_confidence=0.5),
    "hands1_trk7": dict(model_complexity=0, hands_complexity=1, min_detection_confidence=0.5, min_tracking_confidence=0.7),
    "det3": dict(model_complexity=0, hands_complexity=0, min_detection_confidence=0.3, min_tracking_confidence=0.5),
    "trk7": dict(model_complexity=0, hands_complexity=0, min_detection_confidence=0.5, min_tracking_confidence=0.7),
    "both1": dict(model_complexity=1, hands_complexity=1, min_detection_confidence=0.5, min_tracking_confidence=0.5),
}


def pick_clips(folder: Path, per_word: int, words, seed: int):
    rng = random.Random(seed)
    clips = []
    for word_dir in sorted(p for p in folder.iterdir() if p.is_dir() and not p.name.startswith("_")):
        if words and word_dir.name not in words:
            continue
        files = sorted(f for f in word_dir.iterdir() if f.suffix.lower() in VIDEO_EXTS)
        clips += [(word_dir.name, f) for f in rng.sample(files, min(per_word, len(files)))]
    return clips


def read_frames(path: Path):
    """RGB frames at about SAMPLE_FPS, shrunk like the training notebook does."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    fps = fps if 1 <= fps <= 240 else 30.0
    step = max(int(round(fps / SAMPLE_FPS)), 1)
    frames, i = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % step == 0:
            h, w = frame.shape[:2]
            if max(h, w) > MAX_SIDE:
                s = MAX_SIDE / max(h, w)
                frame = cv2.resize(frame, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        i += 1
    cap.release()
    return frames


def run_profile(args, clips_frames):
    hands_found = two_found = frames_total = changes = 0
    jitter_sum, jitter_n = 0.0, 0
    elapsed = 0.0
    for frames in clips_frames:
        det = F.Detector(**args)
        raws = []
        try:
            for rgb in frames:
                t0 = time.perf_counter()
                raws.append(det.process(rgb))
                elapsed += time.perf_counter() - t0
        finally:
            det.close()
        raws = np.asarray(raws, np.float32)
        aspect = frames[0].shape[1] / frames[0].shape[0]
        feats = F.normalize(raws, aspect)
        n = len(frames)
        a, b = n // 4, n - n // 4  # middle half
        a_ok = np.array([bool(r[F.HAND_A_SLICE].any()) for r in raws])
        b_ok = np.array([bool(r[F.HAND_B_SLICE].any()) for r in raws])
        any_ok = (a_ok | b_ok)[a:b]
        hands_found += int(any_ok.sum())
        two_found += int((a_ok & b_ok)[a:b].sum())
        frames_total += b - a
        for ok in (a_ok[a:b], b_ok[a:b]):
            changes += int(np.abs(np.diff(ok.astype(int))).sum())
        for ok, sl in ((a_ok, F.HAND_A_SLICE), (b_ok, F.HAND_B_SLICE)):
            for t in range(a + 1, b):
                if ok[t] and ok[t - 1]:
                    jitter_sum += float(np.abs(feats[t, sl][3:] - feats[t - 1, sl][3:]).mean())
                    jitter_n += 1
    total_frames = sum(len(f) for f in clips_frames)
    return {
        "hand%": 100.0 * hands_found / max(frames_total, 1),
        "two%": 100.0 * two_found / max(frames_total, 1),
        "flicker": 100.0 * changes / max(frames_total, 1),
        "jitter": jitter_sum / max(jitter_n, 1),
        "ms/frame": 1000.0 * elapsed / max(total_frames, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--videos", default=str(REPO / "training" / "new_videos"), help="folder with one folder per word")
    ap.add_argument("--per-word", type=int, default=1)
    ap.add_argument("--words", default="", help="comma-separated words (default: all)")
    ap.add_argument("--profiles", default="", help="comma-separated profile names (default: all)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    names = [p.strip() for p in args.profiles.split(",") if p.strip()] or list(PROFILES)
    unknown = [n for n in names if n not in PROFILES]
    if unknown:
        print("unknown profile(s): %s; choose from %s" % (", ".join(unknown), ", ".join(PROFILES)), file=sys.stderr)
        return 2
    if "old" not in names:
        names.insert(0, "old")

    words = {w.strip() for w in args.words.split(",") if w.strip()}
    clips = pick_clips(Path(args.videos), args.per_word, words, args.seed)
    if not clips:
        print("no clips found in %s" % args.videos, file=sys.stderr)
        return 2
    print("reading %d clips ..." % len(clips), flush=True)
    clips_frames = [read_frames(path) for _word, path in clips]
    clips_frames = [f for f in clips_frames if len(f) >= 8]
    print("%d clips, %d frames; running %d profiles\n" % (
        len(clips_frames), sum(len(f) for f in clips_frames), len(names)), flush=True)

    results = {}
    for name in names:
        t0 = time.time()
        results[name] = run_profile(PROFILES[name], clips_frames)
        print("  %-12s done in %4.0fs" % (name, time.time() - t0), flush=True)

    base_ms = results["old"]["ms/frame"]
    print("\n%-12s %7s %7s %9s %9s %9s %8s" % ("profile", "hand%", "two%", "flicker", "jitter", "ms/frame", "x old"))
    for name in names:
        r = results[name]
        print("%-12s %7.1f %7.1f %9.2f %9.4f %9.1f %8.2f" % (
            name, r["hand%"], r["two%"], r["flicker"], r["jitter"], r["ms/frame"], r["ms/frame"] / base_ms))
    print("\nOnly the 'x old' column says anything about the Nano; the clock time here is this computer's.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
