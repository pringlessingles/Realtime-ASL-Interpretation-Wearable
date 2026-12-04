"""Webcam sampling and single sign scoring checks; no camera or TensorFlow required."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from live_local import next_sample_deadline, word_result


class WordScoringTests(unittest.TestCase):
    def test_single_target_is_correct(self):
        self.assertEqual(word_result("pain", ["pain"]), "Correct")

    def test_target_with_extra_or_duplicate_detection(self):
        self.assertEqual(word_result("need", ["leg", "need"]), "Recognized with extra detections")
        self.assertEqual(word_result("need", ["need", "need"]), "Recognized with extra detections")

    def test_wrong_sign_and_empty_attempt(self):
        self.assertEqual(word_result("cant", ["cough"]), "Wrong sign")
        self.assertEqual(word_result("cant", []), "Missed")


class WebcamSamplingTests(unittest.TestCase):
    def test_camera_jitter_does_not_reduce_target_sampling_rate(self):
        # A 30 fps webcam whose delivery jitters by a millisecond should still
        # supply 300 samples in 20 seconds at the model's 15 fps target.
        deadline = 0.0
        samples = 0
        for frame in range(600):
            now = frame / 30 + (0.002 if frame % 2 == 0 else 0.001)
            if now >= deadline:
                samples += 1
                deadline = next_sample_deadline(deadline, now, 1 / 15)
                self.assertGreater(deadline, now)
        self.assertEqual(samples, 300)

    def test_processing_stall_skips_old_slots_without_losing_schedule(self):
        deadline = next_sample_deadline(0.0, 1.01, 1 / 15)
        self.assertAlmostEqual(deadline, 16 / 15)
        self.assertGreater(deadline, 1.01)
        self.assertLessEqual(deadline - 1.01, 1 / 15)

    def test_frame_exactly_on_deadline_advances_one_slot(self):
        self.assertAlmostEqual(next_sample_deadline(0.5, 0.5, 1 / 15), 0.5 + 1 / 15)

    def test_rounding_at_missed_slot_boundary_still_advances(self):
        interval = 1 / 15
        now = 31 * interval
        following = next_sample_deadline(0.0, now, interval)
        self.assertGreater(following, now)
        self.assertAlmostEqual(following, 32 * interval)


if __name__ == "__main__":
    unittest.main()
