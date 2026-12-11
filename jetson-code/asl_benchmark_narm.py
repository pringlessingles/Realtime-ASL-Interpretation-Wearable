"""Score an isolated clip with a frozen NARM pose-and-hands checkpoint."""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

import asl_features as features
from holistic_lstm_infer import load_model_meta, validate_model


def signing_bounds(frames: np.ndarray, aspect: float) -> tuple[int, int]:
    """Estimate the signing part using wrist motion from the clip's resting ends."""
    pose = frames[:, features.POSE_SLICE].reshape(-1, features.POSE_COUNT, 4)
    xy = pose[:, :, :2] * np.array([aspect, 1.0])
    shoulder_width = np.linalg.norm(xy[:, features.L_SHOULDER] - xy[:, features.R_SHOULDER], axis=1)
    valid = shoulder_width > 1e-3
    if valid.sum() < 6:
        return 0, len(frames)

    wrists = xy[:, [15, 16]]
    visible_wrists = wrists[valid]
    start = np.median(visible_wrists[:3], axis=0)
    end = np.median(visible_wrists[-3:], axis=0)
    motion = np.minimum(np.linalg.norm(wrists - start, axis=2).max(axis=1),
                        np.linalg.norm(wrists - end, axis=2).max(axis=1))
    active = np.flatnonzero(valid & (motion > 0.35 * np.median(shoulder_width[valid])))
    if len(active) < 3:
        return 0, len(frames)
    return max(0, int(active[0]) - 5), min(len(frames), int(active[-1]) + 6)


def usable_frames(frames: np.ndarray) -> np.ndarray:
    """Apply the training notebook's upper-body and hand visibility rule."""
    pose = frames[:, features.POSE_SLICE].reshape(-1, features.POSE_COUNT, 4)
    visible = pose[:, :, 3] >= features.POSE_VISIBILITY_MIN
    shoulders = visible[:, features.L_SHOULDER] & visible[:, features.R_SHOULDER]
    body = shoulders & (visible[:, [0, 11, 12, 13, 14, 15, 16]].sum(axis=1) >= 5)
    wrist_in_frame = ((pose[:, [15, 16], :2] >= 0) & (pose[:, [15, 16], :2] <= 1)).all(axis=2)
    hand_visible = (visible[:, [15, 16]] & wrist_in_frame).any(axis=1)
    for block in (features.HAND_A_SLICE, features.HAND_B_SLICE):
        hand = frames[:, block].reshape(-1, features.HAND_COUNT, 3)
        in_frame = ((hand[:, :, :2] >= 0) & (hand[:, :, :2] <= 1)).all(axis=2)
        hand_visible |= hand.any(axis=(1, 2)) & (in_frame.sum(axis=1) >= 18)
    return body & hand_visible


def clip_windows(frames: np.ndarray, aspect: float, window: int) -> np.ndarray:
    """Choose up to eight evenly spaced windows with enough signing motion."""
    active_start, active_end = signing_bounds(frames, aspect)
    usable = usable_frames(frames)
    if usable[active_start:active_end].mean() < 0.7 or usable.mean() < 0.5:
        indices = np.flatnonzero(usable)
        if len(indices):
            runs = np.split(indices, np.flatnonzero(np.diff(indices) > 4) + 1)
            longest = max(runs, key=lambda run: run[-1] - run[0])
            start, end = int(longest[0]), int(longest[-1]) + 1
            if end - start >= 24 and usable[start:end].mean() >= 0.7:
                frames = frames[start:end]
                lo, hi = max(active_start, start), min(active_end, end)
                active_start, active_end = (lo - start, hi - start) if hi - lo >= 6 else (0, end - start)
    if len(frames) < window:
        missing = window - len(frames)
        before = missing // 2
        frames = np.pad(frames, ((before, missing - before), (0, 0)), mode="edge")
        active_start += before
        active_end += before

    starts = np.arange(len(frames) - window + 1)
    overlap = np.maximum(0, np.minimum(starts + window, active_end) - np.maximum(starts, active_start))
    usable = starts[(overlap >= 0.6 * (active_end - active_start)) | (overlap >= 0.6 * window)]
    if not len(usable):
        usable = starts[[int(overlap.argmax())]]
    indices = np.linspace(0, len(usable) - 1, min(8, len(usable))).round().astype(int)
    normalized = features.normalize(frames, aspect)
    return np.stack([normalized[start:start + window] for start in usable[indices]])


class NarmModel:
    def __init__(self, model_path: Path):
        if not model_path.is_file():
            raise ValueError(f"NARM checkpoint not found: {model_path}")
        if not model_path.with_name("model_meta.json").is_file():
            raise ValueError(f"Keep model_meta.json next to {model_path}")
        meta = load_model_meta(str(model_path))
        actions = meta.get("actions")
        if not isinstance(actions, list) or not actions or any(not isinstance(label, str) or not label for label in actions):
            raise ValueError("NARM model metadata must contain a list of labels")
        self.labels = tuple(actions)
        if len(set(self.labels)) != len(self.labels):
            raise ValueError("NARM model metadata has duplicate labels")
        self.window = int(meta["window"])
        self.sample_fps = float(meta["effective_fps"] if "effective_fps" in meta
                                else meta["capture_fps"] / meta["frame_stride"])
        if self.window <= 0 or not math.isfinite(self.sample_fps) or self.sample_fps <= 0:
            raise ValueError("NARM model window and sampling rate must be positive")
        mp_meta = meta.get("mediapipe") or {}
        self.detector_settings = dict(
            model_complexity=int(mp_meta.get("pose_complexity", meta.get("model_complexity", 0))),
            hands_complexity=mp_meta.get("hands_complexity"),
            min_detection_confidence=float(mp_meta.get("min_detection_confidence", 0.5)),
            min_tracking_confidence=float(mp_meta.get("min_tracking_confidence", 0.5)),
        )

        import tensorflow as tf

        self.model = tf.keras.models.load_model(str(model_path), compile=False)
        validate_model(self.model, self.window, self.labels)

    def scores(self, video_path: Path) -> dict[str, float] | None:
        capture = cv2.VideoCapture(str(video_path))
        raw_frames = []
        try:
            fps = capture.get(cv2.CAP_PROP_FPS)
            if not capture.isOpened() or not math.isfinite(fps) or fps <= 0:
                raise ValueError(f"Cannot read the clip or its frame rate: {video_path}")
            frame_index = ticks = 0
            with features.Detector(**self.detector_settings) as detector:
                while True:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    due = math.floor(frame_index / fps * self.sample_fps + 1e-6) + 1 - ticks
                    frame_index += 1
                    if due <= 0:
                        continue
                    ticks += due
                    height, width = frame.shape[:2]
                    aspect = width / height
                    scale = min(1.0, 640 / max(width, height))
                    if scale < 1.0:
                        frame = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))),
                                           interpolation=cv2.INTER_AREA)
                    raw = detector.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                    raw_frames.extend([raw] * due)
        finally:
            capture.release()
        if not raw_frames or not np.any(raw_frames):
            return None
        windows = clip_windows(np.asarray(raw_frames, np.float32), aspect, self.window)
        predicted = np.asarray(self.model(windows, training=False))
        if predicted.shape != (len(windows), len(self.labels)) or not np.isfinite(predicted).all():
            raise RuntimeError(f"Invalid NARM scores for {video_path}: {predicted.shape}")
        return dict(zip(self.labels, map(float, predicted.mean(axis=0))))
