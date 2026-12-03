"""Checks for the generated Colab test-collection notebooks (no browser or camera needed).

    python -m unittest discover -s tests

The Python side of a notebook is run for real: its config and Setup cells are executed, then JPEG frames are
pushed through the same callbacks the browser UI calls, and the saved clips are read back.
"""
import ast
import base64
import io
import json
import tempfile
import unittest
import zipfile
from contextlib import redirect_stdout
from pathlib import Path

import collect_test_videos as C
import make_test_notebooks as M

try:
    import cv2
    import numpy as np
except ImportError:  # the generator tests below still run without them
    cv2 = np = None

TESTS = Path(__file__).resolve().parent


def code_cells(nb):
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


class GeneratorTests(unittest.TestCase):
    def test_three_notebooks_split_the_36_words_once(self):
        words = []
        for part in (1, 2, 3):
            config = code_cells(M.build_notebook(part, 3))[0]
            ns = {}
            exec(compile(config, "<config>", "exec"), ns)
            self.assertEqual(len(ns["WORDS"]), 12)
            self.assertEqual(ns["TAKES"], 3)
            self.assertEqual(ns["PERSON"], "")
            words += ns["WORDS"]
        self.assertEqual(tuple(words), C.WORDS)

    def test_every_cell_is_valid_python_and_the_ui_config_marker_is_once(self):
        nb = M.build_notebook(1, 3)
        cells = code_cells(nb)
        self.assertEqual(len(cells), 4)
        for src in cells:
            ast.parse(src)
        record = cells[2]
        self.assertEqual(record.count("__CFG__"), 2)  # once in the JS (const CFG = ...), once in the replace()
        self.assertIn("CAN'T", "".join(nb["cells"][0]["source"]))  # on-screen spelling for cant
        self.assertIn("DON'T UNDERSTAND", "".join(nb["cells"][0]["source"]))

    def test_javascript_has_no_single_word_leftovers(self):
        js = (TESTS / "template" / "app.js").read_text(encoding="utf-8")
        for stale in ("CFG.word\n", "CFG.word,", "CFG.word)", "CFG.word ", "wordDisplay"):
            self.assertNotIn(stale, js)
        self.assertEqual(js.count("const CFG = __CFG__;"), 1)
        self.assertEqual(js.count("{"), js.count("}"), "unbalanced braces in app.js")
        self.assertEqual(js.count("("), js.count(")"), "unbalanced parentheses in app.js")

    def test_notebook_files_are_current(self):
        for part in (1, 2, 3):
            path = TESTS / "notebooks" / f"collect_test_part{part}.ipynb"
            self.assertTrue(path.exists(), f"{path.name} is missing: run python tests/make_test_notebooks.py")
            built = json.dumps(M.build_notebook(part, 3), indent=1, ensure_ascii=False) + "\n"
            self.assertEqual(path.read_text(encoding="utf-8"), built,
                             f"{path.name} is out of date: run python tests/make_test_notebooks.py")


@unittest.skipIf(cv2 is None, "needs opencv and numpy")
class PythonSideTests(unittest.TestCase):
    """Runs part 2's config + Setup cells, then plays the browser's part."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.g = self.load(person="Tester One")
        img = np.full((360, 640, 3), 90, np.uint8)
        cv2.putText(img, "hi", (200, 200), cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 255, 255), 6)
        ok, buf = cv2.imencode(".jpg", img)
        self.jpeg = base64.b64encode(buf.tobytes()).decode()

    def load(self, person):
        config, setup = code_cells(M.build_notebook(2, 3))[:2]
        config = config.replace('PERSON = ""', f'PERSON = "{person}"').replace("USE_DRIVE = True", "USE_DRIVE = False")
        config = config.replace('LOCAL_FOLDER = "/content/asl_test_collection_output"',
                                f'LOCAL_FOLDER = {self._tmp.name!r}')
        g = {}
        with redirect_stdout(io.StringIO()):
            exec(compile(config, "<config>", "exec"), g)
            exec(compile(setup, "<setup>", "exec"), g)
        return g

    @staticmethod
    def data(reply):
        return getattr(reply, "data", reply)

    def take(self, take_id, word, good=True):
        g = self.g
        self.assertTrue(self.data(g["cb_begin"](take_id, word)).get("ok"))
        frames = [self.jpeg] * g["NUM_FRAMES"]
        for start in range(0, len(frames), 6):
            self.assertTrue(self.data(g["cb_upload"](take_id, start, *frames[start:start + 6])).get("ok"))
        meta = {"ts": [round(i * 1000 / 30, 1) for i in range(g["NUM_FRAMES"])], "dup_frames": 0, "camera_fps": 30}
        qa = self.data(g["cb_check"](take_id, json.dumps(meta)))
        self.assertFalse(qa["qa"]["stuttered"])
        return self.data(g["cb_save"](take_id)) if good else self.data(g["cb_discard"](take_id))

    def test_init_lists_the_12_words_with_nothing_saved(self):
        init = self.data(self.g["cb_init"]())
        self.assertEqual(list(init["saved"]), list(C.words_for_part(2, 3)))
        self.assertEqual(set(init["saved"].values()), {0})
        cfg = self.g["ui_config"]()
        self.assertEqual(len(cfg["words"]), 12)
        self.assertEqual(cfg["target"], 3)
        self.assertEqual((cfg["numFrames"], cfg["width"], cfg["height"]), (90, 640, 360))
        self.assertEqual(cfg["words"][0], {"id": "eat", "display": "EAT"})

    def test_a_good_take_is_saved_under_its_word_with_the_person_in_the_name(self):
        reply = self.take(1, "help")
        self.assertEqual((reply["file"], reply["saved"]), ("help_tester_one_001", 1))
        clip = Path(self._tmp.name) / "help" / "help_tester_one_001.mp4"
        cap = cv2.VideoCapture(str(clip))
        self.assertEqual(int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), 90)
        self.assertEqual((int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))), (640, 360))
        cap.release()
        manifest = (Path(self._tmp.name) / "manifest.csv").read_text().splitlines()
        self.assertEqual(len(manifest), 2)
        self.assertTrue(manifest[1].startswith("help,tester_one,1,help_tester_one_001,"))

    def test_a_bad_take_saves_nothing_and_takes_are_numbered_per_word(self):
        self.take(1, "pain", good=False)
        self.assertFalse(list((Path(self._tmp.name) / "pain").glob("*.mp4")))
        self.take(2, "pain")
        self.take(3, "pain")
        self.take(4, "need")
        self.assertEqual(self.data(self.g["cb_init"]())["saved"]["pain"], 2)
        names = sorted(p.name for p in Path(self._tmp.name).glob("*/*.mp4"))
        self.assertEqual(names, ["need_tester_one_001.mp4", "pain_tester_one_001.mp4", "pain_tester_one_002.mp4"])

    def test_running_again_resumes_and_other_people_start_from_zero(self):
        for i in (1, 2, 3):
            self.take(i, "eat")
        again = self.load(person="Tester One")
        self.assertEqual(self.data(again["cb_init"]())["saved"]["eat"], 3)
        other = self.load(person="Someone Else")
        self.assertEqual(self.data(other["cb_init"]())["saved"]["eat"], 0)

    def test_unknown_word_and_wrong_take_id_are_refused(self):
        self.assertIn("error", self.data(self.g["cb_begin"](1, "banana")))
        self.take(1, "eat", good=False)
        self.g["cb_begin"](2, "eat")
        self.assertIn("error", self.data(self.g["cb_upload"](99, 0, self.jpeg)))

    def test_summary_and_zip_cover_every_word(self):
        self.take(1, "hot")
        out = io.StringIO()
        with redirect_stdout(out):
            self.g["summarize"]()
            zip_path = self.g["make_zip"]()
        text = out.getvalue()
        self.assertIn("Saved: 1 of 36 clips", text)
        self.assertIn("MISSING eat", text)
        with zipfile.ZipFile(zip_path) as zf:
            self.assertIn("hot/hot_tester_one_001.mp4", zf.namelist())
            self.assertIn("manifest.csv", zf.namelist())

    def test_person_is_required(self):
        with self.assertRaises(ValueError):
            self.load(person="")


if __name__ == "__main__":
    unittest.main()
