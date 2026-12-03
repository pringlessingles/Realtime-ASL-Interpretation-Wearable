"""Checks for tests/collect_test_videos.py that need no camera: python -m unittest discover -s tests"""
import json
import tempfile
import unittest
from pathlib import Path

import collect_test_videos as C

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


class PartTests(unittest.TestCase):
    def test_three_parts_split_the_36_words_with_no_overlap(self):
        parts = [C.words_for_part(n, 3) for n in (1, 2, 3)]
        self.assertEqual([len(p) for p in parts], [12, 12, 12])
        self.assertEqual(tuple(w for p in parts for w in p), C.WORDS)

    def test_bad_part_is_rejected(self):
        for bad in (0, 4):
            with self.assertRaises(ValueError):
                C.words_for_part(bad, 3)

    def test_part_gives_36_clips_for_a_person(self):
        with tempfile.TemporaryDirectory() as tmp:
            words = C.words_for_part(2, 3)
            self.assertEqual(len(C.plan(Path(tmp), "min", words, 3)), 36)

    def test_part_and_words_cannot_be_mixed(self):
        self.assertEqual(C.main(["--signer", "aaron", "--list", "--part", "1", "--words", "yes"]), 2)

    def test_part_list_runs_without_a_camera(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(C.main(["--signer", "aaron", "--part", "3", "--list", "--output", tmp]), 0)


class SignerTests(unittest.TestCase):
    def test_clean_signer(self):
        self.assertEqual(C.clean_signer("  Aaron_Lee "), "aaron-lee")
        with self.assertRaises(ValueError):
            C.clean_signer("  __ ")


class PlanTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.out = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def touch(self, word, signer, number):
        path = C.clip_path(self.out, word, signer, number)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")

    def test_nothing_recorded_means_three_of_every_word(self):
        todo = C.plan(self.out, "aaron", C.WORDS, 3)
        self.assertEqual(len(todo), 108)
        self.assertEqual(todo[:3], [("allergy", 1), ("allergy", 2), ("allergy", 3)])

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

    def test_other_signers_clips_do_not_count(self):
        for n in (1, 2, 3):
            self.touch("yes", "robert", n)
        self.assertEqual(len(C.plan(self.out, "aaron", ("yes",), 3)), 3)

    def test_clip_name_format(self):
        path = C.clip_path(self.out, "thank_you", "aaron", 2)
        self.assertEqual(path.relative_to(self.out).as_posix(), "thank_you/thank_you_aaron_002.mp4")


class ArgumentTests(unittest.TestCase):
    def test_list_mode_runs_without_a_camera(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertEqual(C.main(["--signer", "aaron", "--list", "--output", tmp]), 0)

    def test_bad_frame_format_is_rejected(self):
        self.assertEqual(C.main(["--signer", "aaron", "--list", "--seconds", "2.01"]), 2)
        self.assertEqual(C.main(["--signer", "aaron", "--list", "--width", "641"]), 2)


if __name__ == "__main__":
    unittest.main()
