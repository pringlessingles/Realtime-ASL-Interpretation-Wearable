import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import asl_features as F
from tasks_detector import tasks_keypoints


class TasksLayoutTests(unittest.TestCase):
    def test_empty_frame_matches_training_layout(self):
        raw = tasks_keypoints(SimpleNamespace(pose_landmarks=[]),
                              SimpleNamespace(hand_landmarks=[], handedness=[]))
        np.testing.assert_array_equal(raw, np.zeros(258, dtype=np.float32))

    def test_pose_visibility_and_hand_slots(self):
        point = SimpleNamespace(x=0.3, y=0.4, z=-0.1, visibility=0.6)
        right = SimpleNamespace(x=0.8, y=0.4, z=-0.2)
        pose = SimpleNamespace(pose_landmarks=[[point] * 33])
        hands = SimpleNamespace(hand_landmarks=[[right] * 21, [point] * 21],
                                handedness=[[SimpleNamespace(category_name=name, score=0.9)]
                                            for name in ("Right", "Left")])
        raw = tasks_keypoints(pose, hands)
        self.assertEqual(raw.dtype, np.float32)
        np.testing.assert_allclose(raw[F.POSE_SLICE], np.tile([0.3, 0.4, -0.1, 0.6], 33))
        # Tasks "Right" maps to the legacy training label "Left" (slot A).
        np.testing.assert_allclose(raw[F.HAND_A_SLICE], np.tile([0.8, 0.4, -0.2], 21))
        np.testing.assert_allclose(raw[F.HAND_B_SLICE], np.tile([0.3, 0.4, -0.1], 21))
