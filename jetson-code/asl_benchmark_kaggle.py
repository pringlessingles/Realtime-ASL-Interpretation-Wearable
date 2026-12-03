"""Run the Kaggle ASL Signs TFLite checkpoint on an isolated sign clip."""

from __future__ import annotations

import json
from pathlib import Path


LABEL_COUNT = 250
HAND_SLICES = (slice(468, 489), slice(522, 543))
# Use the recorder's sign names for the corresponding PopSign labels.
KAGGLE_SIGN_ALIASES = {"food": "eat", "haveto": "need", "potty": "bathroom", "thankyou": "thank_you"}


def _read_labels(path: Path) -> tuple[str, ...]:
    label_map = json.loads(path.read_text(encoding="utf-8-sig"))
    if (
        not isinstance(label_map, dict)
        or len(label_map) != LABEL_COUNT
        or any(type(index) is not int for index in label_map.values())
        or set(label_map.values()) != set(range(LABEL_COUNT))
    ):
        raise ValueError(f"{path} must map 250 Kaggle sign labels to distinct indices 0–249.")

    labels = [""] * LABEL_COUNT
    for label, index in label_map.items():
        label = label.strip().lower()
        labels[index] = KAGGLE_SIGN_ALIASES.get(label, label)
    if "" in labels or len(set(labels)) != LABEL_COUNT:
        raise ValueError(f"{path} contains empty or duplicate normalized sign labels.")
    return tuple(labels)


def _landmarks(frame, detector, cv2, np):
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    rgb.flags.writeable = False
    result = detector.process(rgb)

    # Competition order: face, left hand, pose, right hand. Missing points are NaN.
    coordinates = np.full((543, 3), np.nan, dtype=np.float32)
    for group, start, end in (
        (result.face_landmarks, 0, 468),
        (result.left_hand_landmarks, 468, 489),
        (result.pose_landmarks, 489, 522),
        (result.right_hand_landmarks, 522, 543),
    ):
        if group is not None:
            points = group.landmark[: end - start]
            coordinates[start : start + len(points)] = [(point.x, point.y, point.z) for point in points]
    return coordinates


class KaggleModel:
    """Predict one score per sign from unmirrored video using Holistic landmarks."""

    def __init__(self, model_path: str | Path, label_map_path: str | Path):
        self.labels = _read_labels(Path(label_map_path))

        import tensorflow as tf

        self._interpreter = tf.lite.Interpreter(model_path=str(model_path), num_threads=2)
        signature = self._interpreter.get_signature_list().get("serving_default")
        if signature != {"inputs": ["inputs"], "outputs": ["outputs"]}:
            raise ValueError(f"{model_path} does not have the expected Kaggle TFLite signature.")
        self._predict = self._interpreter.get_signature_runner("serving_default")

    def scores(self, video_path: str | Path) -> dict[str, float] | None:
        """Return the clip's sign scores, or None if no hands were tracked."""
        import cv2
        import mediapipe as mp
        import numpy as np

        capture = cv2.VideoCapture(str(video_path))
        frames = []
        try:
            if not capture.isOpened():
                raise ValueError(f"Cannot open video {video_path}.")
            # Holistic tracks across frames. Start fresh for each recording.
            with mp.solutions.holistic.Holistic() as detector:
                while True:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    frames.append(_landmarks(frame, detector, cv2, np))
        finally:
            capture.release()

        if not frames:
            raise ValueError(f"Cannot decode any frames from {video_path}.")
        landmarks = np.stack(frames)
        if not any(np.isfinite(landmarks[:, hands]).any() for hands in HAND_SLICES):
            return None
        logits = np.asarray(self._predict(inputs=landmarks)["outputs"]).reshape(-1)
        if logits.size != LABEL_COUNT or not np.isfinite(logits).all():
            raise ValueError(f"Kaggle checkpoint did not return 250 finite scores for {video_path}.")
        return {label: float(score) for label, score in zip(self.labels, logits)}
