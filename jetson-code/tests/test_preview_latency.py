"""Regression checks for live-frame freshness and H.264 output buffering."""

from fractions import Fraction
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from main import LatestState
from decode_h264 import H264PayloadDecoder

try:
    import av
except ImportError:
    av = None


class PreviewFreshnessTests(unittest.TestCase):
    def test_slow_inference_never_replaces_live_video_with_older_frame(self):
        state = LatestState(actions=["water"])
        older = np.zeros((36, 64, 3), dtype=np.uint8)
        newer = np.ones_like(older)
        state.update_frame_rgb(older)
        state.update_frame_rgb(newer)
        version = state.preview_snapshot()[0]
        state.set_inference(np.array([0.9]), {"lh": [[0.5, 0.5]]}, frame_rgb=older)
        current_version, frame, _, probs, _, landmarks = state.preview_snapshot()
        self.assertIs(frame, newer)
        self.assertIsNone(landmarks)
        self.assertEqual(current_version, version)  # no redundant JPEG of the same image
        np.testing.assert_array_equal(probs, [0.9])  # prediction delivery is unaffected

    def test_recent_overlay_survives_video_advance_then_expires(self):
        state = LatestState(actions=[])
        frame = np.zeros((36, 64, 3), dtype=np.uint8)
        state.update_frame_rgb(frame)
        version = state.preview_snapshot()[0]
        landmarks = {"lh": [[0.5, 0.5]]}
        state.set_inference(None, landmarks, frame_rgb=frame)
        self.assertIs(state.preview_snapshot()[-1], landmarks)
        self.assertGreater(state.preview_snapshot()[0], version)
        state.update_frame_rgb(frame.copy())
        self.assertIs(state.preview_snapshot()[-1], landmarks)
        state.latest_landmarks_ts = time.monotonic() - 1.0
        self.assertIsNone(state.preview_snapshot()[-1])

    def test_recent_inference_can_overlay_live_video_without_replacing_it(self):
        state = LatestState(actions=[], landmark_max_age_sec=10.0)
        older = np.zeros((36, 64, 3), dtype=np.uint8)
        newer = np.ones_like(older)
        source_ts = time.monotonic()
        state.update_frame_rgb(older, stream_id=1)
        state.update_frame_rgb(newer, stream_id=1)
        landmarks = {"lh": [[0.5, 0.5]]}
        state.set_inference(None, landmarks, frame_rgb=older, frame_ts=source_ts, stream_id=1)
        self.assertIs(state.preview_snapshot()[1], newer)
        self.assertIs(state.preview_snapshot()[-1], landmarks)

    def test_old_stream_or_expired_source_cannot_overlay_current_stream(self):
        state = LatestState(actions=[])
        frame = np.zeros((36, 64, 3), dtype=np.uint8)
        state.update_frame_rgb(frame, stream_id=2)
        landmarks = {"lh": [[0.5, 0.5]]}
        state.set_inference(None, landmarks, frame_ts=time.monotonic(), stream_id=1)
        self.assertIsNone(state.preview_snapshot()[-1])
        state.set_inference(None, landmarks, frame_ts=time.monotonic() - 1.0, stream_id=2)
        self.assertIsNone(state.preview_snapshot()[-1])

    def test_live_indicator_expires_when_no_more_frames_arrive(self):
        state = LatestState(actions=[])
        state.update_frame_rgb(np.zeros((36, 64, 3), dtype=np.uint8))
        self.assertTrue(state.api_state()["has_frame"])
        state.latest_frame_ts -= 3.0
        self.assertFalse(state.api_state()["has_frame"])

    def test_word_and_probability_updates_do_not_reencode_video(self):
        state = LatestState(actions=["water"])
        state.update_frame_rgb(np.zeros((36, 64, 3), dtype=np.uint8))
        version = state.preview_snapshot()[0]
        state.push_gloss("water")
        state.set_inference(np.array([0.8]), None)
        self.assertEqual(state.preview_snapshot()[0], version)
        self.assertEqual(state.api_state()["glosses"], ["water"])
        self.assertEqual(state.api_state()["confidence"], 0.8)

    def test_idle_winner_is_not_replaced_by_a_word_guess(self):
        state = LatestState(actions=["water", "_idle"])
        state.set_inference(np.array([0.15, 0.85]), None)
        self.assertEqual(state.api_state()["top"], "")
        self.assertEqual(state.api_state()["confidence"], 0.0)

    def test_clear_candidate_hides_last_guess(self):
        state = LatestState(actions=["water", "_idle"])
        state.set_inference(np.array([0.9, 0.1]), None)
        self.assertEqual(state.api_state()["top"], "water")
        state.clear_candidate()
        self.assertEqual(state.api_state()["top"], "")

    def test_disabled_overlay_does_not_reencode_matching_frame(self):
        state = LatestState(actions=[])
        frame = np.zeros((36, 64, 3), dtype=np.uint8)
        state.update_frame_rgb(frame)
        version = state.preview_snapshot()[0]
        state.set_inference(None, None, frame_rgb=frame)
        self.assertEqual(state.preview_snapshot()[0], version)


@unittest.skipIf(av is None, "PyAV is not installed")
class DecoderLatencyTests(unittest.TestCase):
    def payloads(self):
        if "libx264" not in av.codecs_available:
            self.skipTest("libx264 is not available for the generated fixture")
        encoder = av.CodecContext.create("libx264", "w")
        encoder.width, encoder.height = 64, 48
        encoder.pix_fmt = "yuv420p"
        encoder.time_base = Fraction(1, 15)
        encoder.framerate = Fraction(15, 1)
        encoder.options = {"preset": "ultrafast", "tune": "zerolatency", "bf": "0"}
        payloads = []
        for i in range(6):
            image = np.full((48, 64, 3), 20 + i * 20, dtype=np.uint8)
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            frame.pts = i
            payloads.extend(bytes(packet) for packet in encoder.encode(frame))
        payloads.extend(bytes(packet) for packet in encoder.encode(None))
        self.assertEqual(len(payloads), 6)
        return payloads

    def test_each_access_unit_is_emitted_without_future_packets(self):
        with patch.dict("os.environ", {}, clear=True):
            decoder = H264PayloadDecoder()
            for i, payload in enumerate(self.payloads()):
                frames = decoder.decode_payload(payload)
                self.assertEqual(len(frames), 1, "decoder buffered a frame until a future packet")
                self.assertEqual(frames[0].rgb.shape, (48, 64, 3))
                self.assertAlmostEqual(float(frames[0].rgb.mean()), 20 + i * 20, delta=4)

    def test_reconnect_keeps_low_latency_output(self):
        payloads = self.payloads()
        with patch.dict("os.environ", {}, clear=True):
            decoder = H264PayloadDecoder()
            decoder.decode_payload(payloads[0])
            decoder.reset()
            self.assertEqual(len(decoder.decode_payload(payloads[0])), 1)

    def test_invalid_thread_settings_fail_at_startup(self):
        for settings in ({"H264_THREAD_TYPE": "invalid"}, {"H264_THREADS": "-1"}):
            with self.subTest(settings=settings), patch.dict("os.environ", settings, clear=True):
                with self.assertRaises(ValueError):
                    H264PayloadDecoder()


if __name__ == "__main__":
    unittest.main()
