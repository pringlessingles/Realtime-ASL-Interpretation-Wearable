import importlib.util
from pathlib import Path
import queue
import sys
import unittest
from unittest.mock import patch
import json


JETSON_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(JETSON_DIR))
SPEC = importlib.util.spec_from_file_location("asl_pipeline_main", JETSON_DIR / "main.py")
PIPELINE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = PIPELINE
SPEC.loader.exec_module(PIPELINE)


class QueuePolicyTests(unittest.TestCase):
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
