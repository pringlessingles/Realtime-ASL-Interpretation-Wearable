import importlib.util
from pathlib import Path
import queue
import sys
import unittest
from unittest.mock import Mock, patch
import json
from contextlib import ExitStack, redirect_stdout
from io import StringIO
from types import SimpleNamespace

import numpy as np


JETSON_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(JETSON_DIR))
SPEC = importlib.util.spec_from_file_location("asl_pipeline_main", JETSON_DIR / "main.py")
PIPELINE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = PIPELINE
SPEC.loader.exec_module(PIPELINE)


class QueuePolicyTests(unittest.TestCase):
    def run_main_with_frames(self, frames):
        """Run the real consumer loop without camera, network, TF or background threads."""
        decoded = Mock()
        decoded.get.side_effect = [*frames, KeyboardInterrupt]
        queues = [queue.Queue(), decoded, queue.Queue()]
        infer = Mock()
        infer.push_frame.return_value = None
        model = Mock(return_value=SimpleNamespace(numpy=lambda: np.zeros((1, 37))))
        tf = SimpleNamespace(
            config=SimpleNamespace(list_physical_devices=lambda kind: []),
            keras=SimpleNamespace(models=SimpleNamespace(load_model=lambda *a, **kw: model)),
            function=lambda **kw: lambda fn: fn,
            TensorSpec=lambda *a: None,
            float32=np.float32,
        )
        with ExitStack() as stack:
            stack.enter_context(patch.dict("os.environ", {"PREVIEW_HTTP": "0", "SENTENCE_LLM": "0"}, clear=True))
            stack.enter_context(patch.dict(sys.modules, {"tensorflow": tf}))
            stack.enter_context(patch.object(PIPELINE.queue, "Queue", side_effect=queues))
            stack.enter_context(patch.object(PIPELINE.threading, "Thread"))
            stack.enter_context(patch.object(PIPELINE, "start_stats_reporter"))
            stack.enter_context(patch.object(PIPELINE, "validate_model"))
            stack.enter_context(patch.object(PIPELINE, "TCPIngestServer"))
            stack.enter_context(patch.object(PIPELINE, "HolisticLSTMInfer", return_value=infer))
            stack.enter_context(patch.object(PIPELINE.time, "monotonic", return_value=10.0))
            stack.enter_context(patch("decode_h264.H264PayloadDecoder"))
            stack.enter_context(redirect_stdout(StringIO()))
            with self.assertRaises(KeyboardInterrupt):
                PIPELINE.main()
        return infer

    def test_native_frames_survive_decode_jitter_and_bursts(self):
        # Six native camera frames can complete decoding almost together after a
        # network burst. Their decode times must not become a second sampling gate.
        frames = [
            PIPELINE.DecodedWorkFrame(
                rgb=np.full((2, 2, 3), i, np.uint8), received_ts=t, decoded_ts=t, stream_id=1,
            )
            for i, t in enumerate((10.001, 10.003, 10.065, 10.066, 10.133, 10.134))
        ]
        infer = self.run_main_with_frames(frames)
        self.assertEqual(infer.push_frame.call_count, len(frames))
        for call, work in zip(infer.push_frame.call_args_list, frames):
            self.assertIs(call.args[0], work.rgb)
        infer.close.assert_called_once()

    def test_stream_and_long_gap_still_reset_before_next_frame(self):
        frames = [
            PIPELINE.DecodedWorkFrame(
                rgb=np.zeros((2, 2, 3), np.uint8), received_ts=t, decoded_ts=t, stream_id=stream_id,
            )
            for t, stream_id in ((10.0, 1), (10.067, 1), (10.134, 2), (12.0, 2))
        ]
        infer = self.run_main_with_frames(frames)
        self.assertEqual(infer.push_frame.call_count, 4)
        self.assertEqual(infer.reset.call_count, 2)
        order = [call[0] for call in infer.method_calls if call[0] in ("push_frame", "reset")]
        self.assertEqual(order, ["push_frame", "push_frame", "reset", "push_frame", "reset", "push_frame"])

    def test_deployed_model_matches_export_at_15fps(self):
        model_path = Path(PIPELINE.DEFAULT_MODEL_PATH)
        self.assertTrue(model_path.is_file())
        meta = json.loads(model_path.with_name("model_meta.json").read_text())
        with patch.dict("os.environ", {}, clear=True):
            settings = PIPELINE.model_settings(meta)
        self.assertEqual(len(settings["actions"]), 37)
        self.assertTrue({"cant", "eat", "need", "pain"}.issubset(settings["actions"]))
        self.assertEqual(meta["frame_stride"], 2)
        self.assertEqual(settings["frame_stride"], 1)
        self.assertEqual(settings["threshold"], 0.8)
        self.assertFalse(settings["strict_confidence"])
        self.assertEqual(settings["sample_fps"], 15.0)
        self.assertEqual(settings["sequence_length"], meta["window"])
        self.assertEqual(settings["model_complexity"], meta["mediapipe"]["pose_complexity"])
        self.assertEqual(settings["hands_complexity"], meta["mediapipe"]["hands_complexity"])
        for key in ("threshold", "stable_n", "min_hand_frac", "repeat_reset"):
            self.assertEqual(settings[key], meta[key])

    def test_latest_queue_evicts_oldest_decoded_frame(self):
        target = queue.Queue(maxsize=2)

        self.assertFalse(PIPELINE.put_latest(target, "frame-1"))
        self.assertFalse(PIPELINE.put_latest(target, "frame-2"))
        self.assertTrue(PIPELINE.put_latest(target, "frame-3"))

        self.assertEqual(target.get_nowait(), "frame-2")
        self.assertEqual(target.get_nowait(), "frame-3")

    def test_stats_updates_are_visible_in_snapshot(self):
        stats = PIPELINE.PipelineStats()
        stats.add("payloads")
        stats.add("payload_bytes", 4096)
        stats.set_latency(12.5)

        snapshot = stats.snapshot()
        self.assertEqual(snapshot["payloads"], 1)
        self.assertEqual(snapshot["payload_bytes"], 4096)
        self.assertEqual(snapshot["latency_ms"], 12.5)


if __name__ == "__main__":
    unittest.main()
