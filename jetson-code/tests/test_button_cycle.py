"""The glasses button's three-press cycle: video only, then model on, then stop and interpret."""

import importlib.util
from pathlib import Path
import sys
import unittest

import numpy as np

JETSON_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(JETSON_DIR))
SPEC = importlib.util.spec_from_file_location("asl_pipeline_main_button", JETSON_DIR / "main.py")
PIPELINE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = PIPELINE
SPEC.loader.exec_module(PIPELINE)


class ControlFrameTests(unittest.TestCase):
    def test_start_command_is_parsed(self):
        self.assertEqual(PIPELINE.parse_control(b"ASLCTL START"), "START")
        self.assertEqual(PIPELINE.parse_control(b"ASLCTL start\n"), "START")

    def test_video_payloads_are_not_control(self):
        self.assertIsNone(PIPELINE.parse_control(b"\x00\x00\x00\x01\x67\x42"))  # H.264 SPS
        self.assertIsNone(PIPELINE.parse_control(b"\xff\xd8\xff\xe0"))  # JPEG
        self.assertIsNone(PIPELINE.parse_control(b"ASLCTL " + b"x" * 100))  # too long for a command


class InferenceGateTests(unittest.TestCase):
    def test_model_off_until_start_then_only_later_frames(self):
        gate = PIPELINE.InferenceGate()
        self.assertFalse(gate.allows(1, 5.0))
        self.assertFalse(gate.is_on(1))
        self.assertTrue(gate.start(1, 10.0))
        self.assertFalse(gate.start(1, 11.0))  # a repeated START changes nothing
        self.assertFalse(gate.allows(1, 9.9))  # queued before the press: still positioning
        self.assertTrue(gate.allows(1, 10.0))
        self.assertTrue(gate.allows(1, 12.0))
        self.assertTrue(gate.is_on(1))

    def test_new_connection_starts_in_positioning(self):
        gate = PIPELINE.InferenceGate()
        gate.start(1, 10.0)
        self.assertFalse(gate.allows(2, 20.0))
        self.assertFalse(gate.is_on(2))

    def test_always_on_for_old_firmware(self):
        gate = PIPELINE.InferenceGate(always_on=True)
        self.assertTrue(gate.allows(1, 0.0))
        self.assertTrue(gate.is_on(3))


class PhaseTests(unittest.TestCase):
    def test_phase_reported_and_interpreting_ends_once(self):
        state = PIPELINE.LatestState(actions=["water", "_idle"])
        self.assertEqual(state.api_state()["phase"], "idle")
        state.set_phase("interpreting")
        state.end_interpreting()
        self.assertEqual(state.api_state()["phase"], "idle")

    def test_late_sentence_does_not_override_next_press(self):
        state = PIPELINE.LatestState(actions=["water", "_idle"])
        state.set_phase("positioning")
        state.end_interpreting()
        self.assertEqual(state.api_state()["phase"], "positioning")

    def test_clear_candidate_hides_last_guess(self):
        state = PIPELINE.LatestState(actions=["water", "_idle"])
        state.set_inference(np.array([0.9, 0.1]), None)
        self.assertEqual(state.api_state()["top"], "water")
        state.clear_candidate()
        self.assertEqual(state.api_state()["top"], "")


if __name__ == "__main__":
    unittest.main()
