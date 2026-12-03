"""Checks for tests/collect_test_videos.py with no webcam: python -m unittest discover -s tests

The recording session is run for real with a fake camera and a fake keyboard, and the saved clips are read back.
"""
import csv
import json
import tempfile
import unittest
import zipfile
from pathlib import Path

import collect_test_videos as C

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = np = None

MODELS = Path(__file__).resolve().parents[1] / "jetson-code" / "models"


class WordListTests(unittest.TestCase):
    def test_36_unique_words(self):
        self.assertEqual(len(C.WORDS), 36)
        self.assertEqual(len(set(C.WORDS)), 36)

    def test_matches_the_36_word_models(self):
        for name in ("asl_36word_old", "asl_36word_new"):
            meta = MODELS / name / "model_meta.json"
            if not meta.exists():
                self.skipTest(f"{name} is not in this checkout")
            actions = json.loads(meta.read_text(encoding="utf-8"))["actions"]
            self.assertEqual(tuple(a for a in actions if a != "_idle"), C.WORDS, name)

    def test_on_screen_spelling(self):
        self.assertEqual(C.display_name("cant"), "CAN'T")
        self.assertEqual(C.display_name("dont_understand"), "DON'T UNDERSTAND")
        self.assertEqual(C.display_name("thank_you"), "THANK YOU")


class PartTests(unittest.TestCase):
    def test_three_parts_split_the_36_words_with_no_overlap(self):
        parts = [C.words_for_part(n, 3) for n in (1, 2, 3)]
        self.assertEqual([len(p) for p in parts], [12, 12, 12])
        self.assertEqual(tuple(w for p in parts for w in p), C.WORDS)

    def test_bad_part_is_rejected(self):
        for bad in (0, 4):
            with self.assertRaises(ValueError):
                C.words_for_part(bad, 3)

    def test_part_and_words_cannot_be_mixed(self):
        self.assertEqual(C.main(["--name", "aaron", "--list", "--part", "1", "--words", "yes"]), 2)

    def test_list_runs_without_a_camera_for_each_part(self):
        with tempfile.TemporaryDirectory() as tmp:
            for part in ("1", "2", "3"):
                self.assertEqual(C.main(["--name", "aaron", "--part", part, "--list", "--output", tmp]), 0)

    def test_bad_frame_format_is_rejected(self):
        self.assertEqual(C.main(["--name", "aaron", "--list", "--seconds", "2.01"]), 2)

    def test_clean_name(self):
        self.assertEqual(C.clean_name("  Aaron_Lee "), "aaron-lee")
        with self.assertRaises(ValueError):
            C.clean_name("  __ ")


class PlanTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.out = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def touch(self, word, person, number):
        path = C.clip_path(self.out, word, person, number)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")

    def test_nothing_recorded_means_three_of_every_word(self):
        todo = C.plan(self.out, "aaron", C.WORDS, 3)
        self.assertEqual(len(todo), 108)
        self.assertEqual(todo[:3], [("allergy", 1), ("allergy", 2), ("allergy", 3)])

    def test_a_person_with_12_words_has_36_clips_to_record(self):
        self.assertEqual(len(C.plan(self.out, "min", C.words_for_part(2, 3), 3)), 36)

    def test_resumes_after_a_stop(self):
        self.touch("arm", "aaron", 1)
        self.touch("arm", "aaron", 2)
        for n in (1, 2, 3):
            self.touch("allergy", "aaron", n)
        todo = C.plan(self.out, "aaron", ("allergy", "arm", "back"), 3)
        self.assertEqual(todo, [("arm", 3), ("back", 1), ("back", 2), ("back", 3)])

    def test_numbers_continue_after_the_highest_take(self):
        self.touch("yes", "aaron", 5)
        self.assertEqual(C.plan(self.out, "aaron", ("yes",), 3), [("yes", 6), ("yes", 7)])

    def test_other_peoples_clips_do_not_count(self):
        for n in (1, 2, 3):
            self.touch("yes", "robert", n)
        self.assertEqual(len(C.plan(self.out, "aaron", ("yes",), 3)), 3)

    def test_clip_name_format(self):
        path = C.clip_path(self.out, "thank_you", "aaron", 2)
        self.assertEqual(path.relative_to(self.out).as_posix(), "thank_you/thank_you_aaron_002.mp4")


@unittest.skipIf(cv2 is None, "needs opencv and numpy")
class PieceTests(unittest.TestCase):
    def test_prepare_frame_crops_instead_of_stretching(self):
        four_by_three = np.zeros((480, 640, 3), np.uint8)
        four_by_three[:60] = 255          # top strip is cut off by the 16:9 crop
        four_by_three[240 - 5:240 + 5] = 7  # the middle stays
        out = C.prepare_frame(four_by_three, (640, 360))
        self.assertEqual(out.shape, (360, 640, 3))
        self.assertEqual(int(out[:20].max()), 0)
        self.assertGreater(int(out[175:185].max()), 0)

    def test_prepare_frame_leaves_a_16_by_9_frame_alone(self):
        frame = np.random.randint(0, 255, (360, 640, 3), np.uint8)
        np.testing.assert_array_equal(C.prepare_frame(frame, (640, 360)), frame)

    def test_measure_flags_a_slow_camera(self):
        good = [i * 1000 / 30 for i in range(90)]
        slow = [i * 1000 / 15 for i in range(90)]
        self.assertFalse(C.measure(good, 30)["stuttered"])
        self.assertTrue(C.measure(slow, 30)["stuttered"])
        self.assertAlmostEqual(C.measure(good, 30)["measured_fps"], 30, places=3)

    def test_clip_is_written_and_verified(self):
        with tempfile.TemporaryDirectory() as tmp:
            frames = [np.full((90, 160, 3), i * 10, np.uint8) for i in range(12)]
            path = Path(tmp) / "a.mp4"
            C.write_clip(frames, path, 30, (160, 90))
            C.verify_clip(path, 12, (160, 90))
            with self.assertRaises(RuntimeError):
                C.verify_clip(path, 40, (160, 90))

    def test_drawing_each_screen_keeps_the_picture_size(self):
        base = np.full((C.VIEW_H, C.VIEW_W, 3), 80, np.uint8)
        qa = {"measured_fps": 29.8, "max_gap_ms": 40.0, "stuttered": False}
        for word in ("help", "dont_understand", "thank_you"):
            shapes = [
                C.draw_banner(base.copy(), word, "next word  -  press SPACE when you are ready  (Q = stop)", "word 1/12   0/36 clips saved"),
                C.draw_countdown(base.copy(), word, 3, "word 1/12"),
                C.draw_recording(base.copy(), word, 45, 90, "word 1/12"),
                C.draw_review(base.copy(), word, "take 1 of 3", 4, 90, 0.5, False, qa, 30),
                C.draw_review(base.copy(), word, "take 1 of 3", 4, 90, 1.0, True, dict(qa, stuttered=True), 30),
            ]
            for img in shapes:
                self.assertEqual(img.shape, base.shape)


class FakeCamera:
    """A 4:3 webcam: every read() gives a frame, and the picture changes so clips are not blank."""

    def __init__(self):
        self.n = 0

    def read(self):
        self.n += 1
        frame = np.full((480, 640, 3), 40, np.uint8)
        cv2.rectangle(frame, (self.n * 7 % 500, 100), (self.n * 7 % 500 + 60, 200), (255, 255, 255), -1)
        return True, frame

    def get(self, prop):
        return 30.0


class FakeWindow:
    """Plays the person's part: SPACE at 'wait', then a scripted decision at each 'review'."""

    def __init__(self, decisions):
        self.decisions = list(decisions)
        self.states = []

    def show(self, img, state, delay_ms=1):
        assert img.shape == (C.VIEW_H, C.VIEW_W, 3)
        self.states.append(state)
        if state == "wait":
            return ord(" ")
        if state == "review":
            decision = self.decisions.pop(0)
            if decision == "quit":
                raise C.StopSession
            return {"good": ord("g"), "bad": ord("b"), "enter": 13}[decision]
        return 255


@unittest.skipIf(cv2 is None, "needs opencv and numpy")
class SessionTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.out = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def collector(self, decisions, words=("eat", "help"), takes=2):
        cfg = C.Config(output=self.out, person="tester", words=list(words), takes=takes, fps=30, width=160, height=90,
                       frames=6, countdown=2, flash_s=0.02, step_s=0.02)
        self.window = FakeWindow(decisions)
        return C.Collector(cfg, FakeCamera(), self.window), cfg

    def test_records_every_take_of_every_word_into_word_folders(self):
        collector, cfg = self.collector(["good", "enter", "good", "good"])
        saved = collector.run(C.plan(self.out, "tester", cfg.words, 2))
        self.assertEqual(saved, 4)
        names = sorted(p.relative_to(self.out).as_posix() for p in self.out.glob("*/*.mp4"))
        self.assertEqual(names, ["eat/eat_tester_001.mp4", "eat/eat_tester_002.mp4",
                                 "help/help_tester_001.mp4", "help/help_tester_002.mp4"])
        cap = cv2.VideoCapture(str(self.out / "eat" / "eat_tester_001.mp4"))
        self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 6)
        self.assertEqual((int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))), (160, 90))
        cap.release()
        self.assertEqual(self.window.states.count("wait"), 2)  # it paused once before each word
        for state in ("flash", "countdown", "recording", "review"):  # every screen of a take was shown
            self.assertIn(state, self.window.states)

    def test_a_bad_take_is_redone_and_not_saved(self):
        collector, cfg = self.collector(["bad", "good", "good"], words=("eat",))
        self.assertEqual(collector.run(C.plan(self.out, "tester", cfg.words, 2)), 2)
        self.assertEqual(len(list(self.out.glob("eat/*.mp4"))), 2)
        self.assertEqual(self.window.states.count("review"), 3)

    def test_manifest_has_one_row_per_clip_with_the_notebook_columns(self):
        collector, cfg = self.collector(["good"] * 4)
        collector.run(C.plan(self.out, "tester", cfg.words, 2))
        with (self.out / "manifest.csv").open(newline="") as fh:
            rows = list(csv.DictReader(fh))
        self.assertEqual(list(rows[0]), C.MANIFEST_COLUMNS)
        self.assertEqual([(r["word"], r["person"], r["take"]) for r in rows],
                         [("eat", "tester", "1"), ("eat", "tester", "2"), ("help", "tester", "1"), ("help", "tester", "2")])
        self.assertEqual({r["num_frames"] for r in rows}, {"6"})

    def test_stopping_keeps_saved_clips_and_running_again_finishes(self):
        collector, cfg = self.collector(["good", "good", "quit"])
        self.assertEqual(collector.run(C.plan(self.out, "tester", cfg.words, 2)), 2)
        todo = C.plan(self.out, "tester", cfg.words, 2)
        self.assertEqual(todo, [("help", 1), ("help", 2)])
        collector, cfg = self.collector(["good", "good"])
        self.assertEqual(collector.run(todo), 2)
        self.assertEqual(C.plan(self.out, "tester", cfg.words, 2), [])

    def test_summary_and_zip_cover_only_this_persons_clips(self):
        collector, cfg = self.collector(["good"] * 3)
        collector.run(C.plan(self.out, "tester", cfg.words, 2)[:3])
        # a clip from someone else in the same folder must not end up in the zip
        other = C.clip_path(self.out, "eat", "someone", 1)
        other.write_bytes(b"x")
        lines = C.summary_lines(self.out, "tester", cfg.words, 2)
        self.assertIn("Saved: 3 of 4 clips", lines)
        self.assertTrue(any(l.strip().startswith("MISSING help") for l in lines))
        zip_path = C.make_zip(self.out, "tester", cfg.words, self.out.parent / "asl_test_tester_unittest.zip")
        self.addCleanup(lambda: zip_path.unlink(missing_ok=True))
        with zipfile.ZipFile(zip_path) as zf:
            names = zf.namelist()
        self.assertIn("eat/eat_tester_001.mp4", names)
        self.assertIn("manifest.csv", names)
        self.assertNotIn("eat/eat_someone_001.mp4", names)


if __name__ == "__main__":
    unittest.main()
