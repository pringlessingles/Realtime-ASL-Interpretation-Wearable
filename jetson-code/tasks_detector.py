"""MediaPipe Tasks video landmarks for the deployed pose-hands-v2 classifier."""

import os
import time
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import asl_features as F

# The pinned Tasks graph calls class 0 "Right"; legacy Hands called class 0
# "Left". Restore the training labels before F.assign_hands handles duplicates.
LEGACY_HAND_LABEL = {"Right": "Left", "Left": "Right"}


def tasks_keypoints(pose, hands):
    # Feed normalized image landmarks and the detector's handedness into the same
    # slot assignment, missing-part handling and packing code used by training.
    pose_result = SimpleNamespace(pose_landmarks=(
        SimpleNamespace(landmark=pose.pose_landmarks[0]) if pose.pose_landmarks else None
    ))
    hands_result = SimpleNamespace(
        multi_hand_landmarks=[SimpleNamespace(landmark=points) for points in hands.hand_landmarks],
        multi_handedness=[
            SimpleNamespace(classification=[
                SimpleNamespace(label=LEGACY_HAND_LABEL[categories[0].category_name], score=categories[0].score)
            ]) for categories in hands.handedness
        ],
    )
    return F.extract_keypoints(pose_result, hands_result)


class TasksDetector:
    def __init__(self, backend, model_complexity, min_detection_confidence, min_tracking_confidence):
        import mediapipe as mp
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision

        self.mp = mp
        self.vision = vision
        delegate = {"tasks-gpu": python.BaseOptions.Delegate.GPU,
                    "tasks-cpu": python.BaseOptions.Delegate.CPU}[backend]
        variant = {0: "lite", 1: "full", 2: "heavy"}[model_complexity]
        model_dir = Path(os.getenv("MP_TASK_MODEL_DIR", "/opt/asl-mp-tasks/models"))
        pose = model_dir / f"pose_landmarker_{variant}.task"
        hands = model_dir / "hand_landmarker.task"
        for asset in (pose, hands):
            if not asset.is_file():
                raise FileNotFoundError(f"Missing {asset}. See jetson-code/GPU_SETUP.md.")

        self.pose_options = vision.PoseLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(pose), delegate=delegate),
            running_mode=vision.RunningMode.VIDEO,
            num_poses=1,
            min_pose_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self.hand_options = vision.HandLandmarkerOptions(
            base_options=python.BaseOptions(model_asset_path=str(hands), delegate=delegate),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._open()
        print(f"[landmarks] {backend} initialized for pose ({pose.name}) and hands ({hands.name})")

    def _open(self):
        with ExitStack() as stack:
            self.pose = stack.enter_context(self.vision.PoseLandmarker.create_from_options(self.pose_options))
            self.hands = stack.enter_context(self.vision.HandLandmarker.create_from_options(self.hand_options))
            self._resources = stack.pop_all()
        self.last_ms = -1

    def reset(self):
        # Rebuilding the GPU graphs can cost seconds on every button press.
        # Force a tracking miss so both models reacquire on the next real
        # frame. This blank image never enters the LSTM or the preview.
        try:
            blank = np.zeros((360, 640, 3), dtype=np.uint8)
            if not np.any(self.process(blank)):
                return
        except (RuntimeError, ValueError) as exc:
            print(f"[landmarks] tracking reset failed: {exc!r}")
        print("[landmarks] reopening trackers after incomplete reset")
        self.close()
        self._open()

    def process(self, rgb):
        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        timestamp = max(self.last_ms + 1, time.monotonic_ns() // 1_000_000)
        self.last_ms = timestamp
        pose = self.pose.detect_for_video(image, timestamp)
        hands = self.hands.detect_for_video(image, timestamp)
        return tasks_keypoints(pose, hands)

    def close(self):
        self._resources.close()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run both landmark tasks on one synthetic RGB frame.")
    parser.add_argument("backend", choices=["tasks-gpu", "tasks-cpu"])
    parser.add_argument("--pose-complexity", type=int, choices=[0, 1, 2], default=0)
    args = parser.parse_args()
    detector = TasksDetector(args.backend, args.pose_complexity, 0.5, 0.5)
    try:
        features = detector.process(np.zeros((360, 640, 3), np.uint8))
        if features.shape != (F.FEATURE_DIM,) or not np.isfinite(features).all():
            raise RuntimeError("Unexpected landmark output")
        print(f"[check] {args.backend} processed a frame, {features.size} finite features")
    finally:
        detector.close()
