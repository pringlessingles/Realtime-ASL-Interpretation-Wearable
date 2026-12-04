r"""Test an exported ASL model with a local webcam (Python 3.10 or 3.11).

Examples from the repository root:
    .\.venv\Scripts\python.exe jetson-code/live_local.py --check
    .\.venv\Scripts\python.exe jetson-code/live_local.py
    .\.venv\Scripts\python.exe jetson-code/live_local.py --model jetson-code/models/asl_36word_old/asl_36word_old.h5 --words cant eat need pain

Defaults to test3 and its exported recognition settings. The preview shows
tracked landmarks, the top three guesses, and the last accepted sign.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time


DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models/asl_32word_test3/asl_32word_test3.h5"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--model", type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Exported .h5 file; model_meta.json must be in the same folder (default: test3).",
    )
    parser.add_argument("--camera", type=int, default=0, help="Webcam index (default: 0; try 1 for another camera).")
    parser.add_argument("--check", action="store_true", help="Load and validate the model without opening the camera.")
    parser.add_argument(
        "--words", nargs="+", metavar="SIGN", default=[],
        help="Signs to test individually. Space starts and scores each attempt.",
    )
    return parser.parse_args()


def next_sample_deadline(deadline: float, now: float, interval: float) -> float:
    """Advance a due deadline without drift; skip missed slots, never replay a frame."""
    slots = int((now - deadline) / interval) + 1
    following = deadline + slots * interval
    # Division can round down at an exact slot boundary.
    if following <= now:
        following += interval
    return following


def word_result(target: str, accepted: list[str]) -> str:
    if not accepted:
        return "Missed"
    if accepted == [target]:
        return "Correct"
    if target in accepted:
        return "Recognized with extra detections"
    return "Wrong sign"


def draw_landmarks(bgr, keypoints) -> None:
    """Overlay the raw landmarks used for this prediction, before normalization."""
    if keypoints is None:
        return
    import cv2
    import mediapipe as mp
    import numpy as np

    import asl_features as F

    height, width = bgr.shape[:2]
    parts = (
        (keypoints[F.POSE_SLICE].reshape(F.POSE_COUNT, 4), mp.solutions.pose.POSE_CONNECTIONS, (100, 220, 100)),
        (keypoints[F.HAND_A_SLICE].reshape(F.HAND_COUNT, 3), mp.solutions.hands.HAND_CONNECTIONS, (0, 200, 255)),
        (keypoints[F.HAND_B_SLICE].reshape(F.HAND_COUNT, 3), mp.solutions.hands.HAND_CONNECTIONS, (255, 180, 80)),
    )
    for points, connections, color in parts:
        if not np.any(points):
            continue
        visible = np.isfinite(points[:, :2]).all(axis=1)
        visible &= (points[:, 0] >= 0) & (points[:, 0] < 1) & (points[:, 1] >= 0) & (points[:, 1] < 1)
        if points.shape[1] == 4:
            visible &= points[:, 3] >= F.POSE_VISIBILITY_MIN
        pixels = {
            i: (int(point[0] * width), int(point[1] * height))
            for i, point in enumerate(points) if visible[i]
        }
        for start, end in connections:
            if start in pixels and end in pixels:
                cv2.line(bgr, pixels[start], pixels[end], color, 1, cv2.LINE_AA)
        for point in pixels.values():
            cv2.circle(bgr, point, 2, color, -1, cv2.LINE_AA)


def main() -> int:
    args = parse_args()
    if sys.version_info[:2] not in ((3, 10), (3, 11)):
        raise RuntimeError("Use a Python 3.10 or 3.11 environment with requirements-local.txt.")
    model_path = args.model.resolve()
    if not model_path.is_file():
        raise FileNotFoundError(f"Model not found: {model_path}")
    if not model_path.with_name("model_meta.json").is_file():
        raise FileNotFoundError(f"Keep model_meta.json next to {model_path.name}.")

    import cv2
    import numpy as np
    import tensorflow as tf

    from holistic_lstm_infer import FEATURE_DIM, HolisticLSTMInfer, load_model_meta, prepare_frame, validate_model

    meta = load_model_meta(str(model_path))
    actions = list(meta["actions"])
    targets = [word.lower().replace("'", "").replace("’", "") for word in args.words]
    unknown = sorted({word for word in targets if word not in actions or word.startswith("_")})
    if unknown:
        raise ValueError(f"Signs unavailable in {model_path.stem}: {', '.join(unknown)}")
    window = int(meta["window"])
    frame_size = tuple(int(v) for v in meta["frame_size"])
    mp_meta = meta.get("mediapipe") or {}   # the MediaPipe settings the model was trained with
    sample_fps = float(
        meta["effective_fps"] if "effective_fps" in meta else meta["capture_fps"] / meta["frame_stride"]
    )
    if not np.isfinite(sample_fps) or sample_fps <= 0:
        raise ValueError("The model's effective_fps must be finite and positive.")
    model = tf.keras.models.load_model(str(model_path), compile=False)
    validate_model(model, window, actions)

    @tf.function(input_signature=[tf.TensorSpec([1, window, FEATURE_DIM], tf.float32)])
    def predict(x):
        return model(x, training=False)

    # Warm the graph and check the export before touching the camera. This checks
    # compatibility only; zeros are not an accuracy or sign-recognition test.
    probs = np.asarray(predict(np.zeros((1, window, FEATURE_DIM), dtype=np.float32)))
    if (probs.shape != (1, len(actions)) or not np.isfinite(probs).all()
            or (probs < 0).any() or (probs > 1).any()
            or not np.allclose(probs.sum(axis=1), 1.0, atol=1e-4)):
        raise RuntimeError(f"Invalid model output: {probs.shape}")
    print(f"Loaded {model_path}", flush=True)
    print(f"Input: {window} x {FEATURE_DIM}; outputs: {len(actions)}; sampling: {sample_fps:g} fps", flush=True)
    print(f"Signs: {', '.join(action for action in actions if not action.startswith('_'))}", flush=True)
    print(f"Acceptance: confidence >= {float(meta['threshold']):.0%}, {int(meta['stable_n'])} agreeing windows; _idle is suppressed.", flush=True)
    if args.check:
        print("Model load and inference check passed. Camera was not opened.")
        return 0

    cap = None
    infer = None
    title = f"ASL laptop test - {model_path.stem}"

    def new_infer():
        return HolisticLSTMInfer(
            model=model, actions=actions, sequence_length=window,
            threshold=float(meta["threshold"]), stable_n=int(meta["stable_n"]),
            model_complexity=int(mp_meta.get("pose_complexity", meta.get("model_complexity", 0))),
            hands_complexity=mp_meta.get("hands_complexity"),
            min_detection_confidence=float(mp_meta.get("min_detection_confidence", 0.5)),
            min_tracking_confidence=float(mp_meta.get("min_tracking_confidence", 0.5)),
            repeat_reset=int(meta["repeat_reset"]), min_hand_frac=float(meta["min_hand_frac"]),
            frame_size=frame_size, predict_fn=predict,
        )

    try:
        cap = cv2.VideoCapture(args.camera)
        if not cap.isOpened():
            raise RuntimeError("Cannot open webcam. Close other camera apps, check camera permissions, or try --camera 1.")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 360)
        cap.set(cv2.CAP_PROP_FPS, float(meta["capture_fps"]))
        infer = new_infer() if not targets else None
        print("Keep your upper body and both hands visible. Press Q or Esc to quit.", flush=True)
        print("Frames are unmirrored, matching training. Predictions stay on this device.", flush=True)
        if targets:
            print("Press Space to start. After warm-up, sign the target once, then press Space to score.", flush=True)
        target_index = attempts = correct = 0
        accepted = []
        result = ""
        started_at = 0.0
        sample_interval = 1.0 / sample_fps
        next_sample = time.monotonic()
        last_sample = None
        measured_interval = None
        measured_fps = None
        samples = 0
        latest_gloss = "--"
        latest_gloss_time = 0.0
        while True:
            ok, bgr = cap.read()
            if not ok:
                raise RuntimeError("The webcam stopped returning frames.")
            bgr = prepare_frame(bgr, frame_size)
            now = time.monotonic()
            if infer is not None and now >= next_sample:
                if last_sample is not None:
                    elapsed = max(now - last_sample, 1e-6)
                    measured_interval = elapsed if measured_interval is None else 0.9 * measured_interval + 0.1 * elapsed
                    measured_fps = 1.0 / measured_interval
                last_sample = now
                next_sample = next_sample_deadline(next_sample, now, sample_interval)
                # Sample by elapsed time rather than assuming the webcam delivers
                # 30 fps. Never mirror the frame before feature extraction.
                prediction = infer.push_frame(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                samples += 1
                if prediction is not None:
                    latest_gloss = f"{prediction.gloss} ({prediction.confidence:.0%})"
                    latest_gloss_time = time.monotonic()
                    print(f"[gloss] {latest_gloss}", flush=True)
                    if targets:
                        accepted.append(prediction.gloss)

            if infer is not None:
                draw_landmarks(bgr, infer.last_keypoints)
            raw = "Waiting for enough hand frames"
            if infer is None:
                raw = "Ready for next attempt"
            elif samples < window:
                raw = f"Hold still: warming up {samples}/{window} frames"
            elif infer.last_probs is not None:
                best = int(np.argmax(infer.last_probs))
                raw = f"Candidate: {actions[best]} ({infer.last_probs[best]:.0%})"
            stable = latest_gloss if time.monotonic() - latest_gloss_time < 5 else "--"
            rate = f"Sampling: {measured_fps:.1f}/{sample_fps:g} fps" if measured_fps else "Starting camera"
            lines = [model_path.stem, raw, f"Last accepted: {stable}", rate]
            if targets:
                lines.append(f"Target: {targets[target_index]}")
                if infer is not None:
                    lines.append(f"Accepted: {' '.join(accepted) or '--'}")
                    lines.append("Space: score" if samples >= window else "Start signing when warm-up ends")
                else:
                    if result:
                        lines.append(result)
                    lines.append("Space: start")
            elif infer.last_probs is not None:
                best_three = np.argsort(infer.last_probs)[-3:][::-1]
                lines.extend(f"Guess {rank}: {actions[i]} ({infer.last_probs[i]:.0%})" for rank, i in enumerate(best_three, 1))
            lines.append("Q / Esc: quit")
            if measured_fps is not None and measured_fps < sample_fps * 0.8:
                lines.append("Below target rate: live timing differs from training")
            for i, text in enumerate(lines):
                point = (12, 25 + i * 28)
                cv2.putText(bgr, text, point, cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(bgr, text, point, cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(title, bgr)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if cv2.getWindowProperty(title, cv2.WND_PROP_VISIBLE) < 1:
                break
            if targets and key == ord(" "):
                if infer is None:
                    infer = new_infer()
                    accepted.clear()
                    samples = 0
                    latest_gloss, latest_gloss_time = "--", 0.0
                    last_sample = measured_interval = measured_fps = None
                    started_at = next_sample = time.monotonic()
                    print(f"[word] Target: {targets[target_index]}", flush=True)
                elif samples >= window:
                    target = targets[target_index]
                    verdict = word_result(target, accepted)
                    attempts += 1
                    correct += int(accepted == [target])
                    result = f"Last attempt ({target}): {verdict}"
                    trial_fps = samples / max(time.monotonic() - started_at, 1e-6)
                    print(f"[word] Accepted: {' '.join(accepted) or '(none)'}", flush=True)
                    print(f"[word] {result} | {trial_fps:.1f} sampled fps | Correct: {correct}/{attempts}", flush=True)
                    infer.close()
                    infer = None
                    target_index = (target_index + 1) % len(targets)
    finally:
        if infer is not None:
            infer.close()
        if cap is not None:
            cap.release()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(0)
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)
