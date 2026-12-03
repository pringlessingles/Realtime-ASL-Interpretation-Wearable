"""Regression checks for capture timing and saved clip management."""
from contextlib import redirect_stdout
import csv
import io
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from asl_benchmark import load_clips
from asl_benchmark_common import MANIFEST_COLUMNS
import asl_benchmark_record as recorder


class RecorderTests(unittest.TestCase):
    def record(self, times):
        cv2 = Mock()
        writer = cv2.VideoWriter.return_value
        writer.isOpened.return_value = True
        camera = Mock()
        camera.read.side_effect = [(True, SimpleNamespace(size=1, index=i)) for i in range(len(times))]
        with patch.object(recorder.time, "monotonic", side_effect=times), patch.object(recorder, "_show"):
            stats = recorder._record_clip(cv2, camera, lambda frame, size: frame.index,
                                          Path("sample.mp4"), "YES", 30, (640, 360), 90)
        writer.release.assert_called_once()
        cv2.VideoWriter.assert_called_once_with("sample.mp4", cv2.VideoWriter_fourcc.return_value, 30.0, (640, 360))
        frames = [call.args[0] for call in writer.write.call_args_list]
        self.assertEqual(90, len(frames))
        self.assertEqual(sorted(frames), frames)
        self.assertEqual(90 - len(set(frames)), stats.repeated_frames)
        return frames, stats

    def test_slower_camera_saves_fixed_rate_clip_in_real_time(self):
        frames, stats = self.record([i / 15 for i in range(47)])
        self.assertEqual(46, stats.source_frame_count)
        self.assertAlmostEqual(15, stats.source_fps)
        self.assertIn(stats.repeated_frames, (44, 45))
        self.assertEqual(0, frames[0])
        self.assertIn(frames[-1], (44, 45))

    def test_jitter_does_not_discard_take_or_speed_it_up(self):
        times = [i / 30 + (0.11 if i >= 31 else 0) for i in range(95)]
        frames, stats = self.record(times)
        self.assertGreater(stats.repeated_frames, 0)
        self.assertGreaterEqual(times[stats.source_frame_count - 1], 89 / 30)
        self.assertLess(times[stats.source_frame_count - 2], 89 / 30)
        self.assertLessEqual(frames[-1], stats.source_frame_count - 1)

    def test_faster_camera_does_not_repeat_frames(self):
        _, stats = self.record([i / 60 for i in range(182)])
        self.assertEqual(0, stats.repeated_frames)
        self.assertAlmostEqual(60, stats.source_fps)

    def test_old_manifest_entries_survive_when_timing_columns_are_added(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            manifest = root / "manifest.csv"
            old = dict(id="old", word="yes", signer="s1", path="old.mp4",
                       fps=30, width=640, height=360, frame_count=90)
            with manifest.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=MANIFEST_COLUMNS)
                writer.writeheader()
                writer.writerow(old)
            pending = root / "pending.mp4"
            pending.write_bytes(b"clip")
            recorder._save_clip(pending, root / "new.mp4", manifest, "new", "no", "s1",
                                (30, 640, 360, 90), recorder.CaptureStats(15, 46, 44))
            with manifest.open(newline="", encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual({key: str(value) for key, value in old.items()},
                             {key: rows[0][key] for key in old})
            self.assertEqual("", rows[0]["source_fps"])
            self.assertEqual("15.000", rows[1]["source_fps"])
            self.assertEqual("44", rows[1]["repeated_frames"])
            self.assertEqual(["old", "new"], [clip.id for clip in load_clips([manifest])[0]])


class DiscardTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.manifest = self.root / "manifest.csv"
        self.columns = (*recorder.RECORD_COLUMNS, "comment")
        with self.manifest.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=self.columns)
            writer.writeheader()
            for clip_id in ("first", "last"):
                path = self.root / f"{clip_id}.mp4"
                path.write_bytes(clip_id.encode())
                writer.writerow(dict(id=clip_id, word="yes", signer="s1", path=path.name,
                                     fps=30, width=640, height=360, frame_count=90, source_fps="15.000",
                                     source_frame_count=46, repeated_frames=45, comment="Review"))

    def discard(self, *, last=False, clip=None):
        output = io.StringIO()
        with redirect_stdout(output):
            result = recorder.discard(SimpleNamespace(manifest=self.manifest, last=last, clip=clip))
        self.assertEqual(0, result)
        return output.getvalue()

    def test_discard_last_archives_video_and_preserves_manifest_columns(self):
        self.discard(last=True)
        self.assertFalse((self.root / "last.mp4").exists())
        self.assertEqual(["first"], [clip.id for clip in load_clips([self.manifest])[0]])
        saved = next((self.root / "discarded").iterdir())
        self.assertEqual(b"last", (saved / "last.mp4").read_bytes())
        self.assertEqual(self.columns, recorder._read_manifest(self.manifest)[0])
        archived = recorder._read_manifest(saved / "manifest-row.csv")[1][0]
        self.assertEqual(("last.mp4", "45", "Review"),
                         (archived["path"], archived["repeated_frames"], archived["comment"]))

    def test_list_and_unknown_id_leave_manifest_unchanged(self):
        original = self.manifest.read_bytes()
        self.assertIn("first  yes  s1  first.mp4", self.discard())
        with self.assertRaisesRegex(ValueError, "Expected exactly one"):
            self.discard(clip="unknown")
        self.assertEqual(original, self.manifest.read_bytes())
        self.assertFalse((self.root / "discarded").exists())

    def test_discard_by_id_preserves_other_clip(self):
        self.discard(clip="first")
        self.assertEqual(["last"], [clip.id for clip in load_clips([self.manifest])[0]])
        self.assertTrue((self.root / "last.mp4").is_file())

    def test_replace_failure_keeps_original_video_and_manifest(self):
        original = self.manifest.read_bytes()
        replace = Path.replace

        def replace_or_fail(path, target):
            if target == self.manifest:
                raise PermissionError("manifest opened elsewhere")
            return replace(path, target)

        with patch.object(Path, "replace", replace_or_fail), self.assertRaises(PermissionError):
            self.discard(last=True)
        self.assertEqual(original, self.manifest.read_bytes())
        self.assertEqual(b"last", (self.root / "last.mp4").read_bytes())
        self.assertEqual([], list((self.root / "discarded").iterdir()))
