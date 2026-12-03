#!/usr/bin/env python3
"""Generate the Google Colab notebooks that collect the 36-word TEST clips (3 takes of each word).

One notebook per person: each walks through that person's 12 words (3 takes each, 36 clips) the same way
the per-word collection notebooks in training/collection do (word flash, countdown, recording, replay,
Good / Bad), and saves everything into one Google Drive folder with one manifest.csv.

    python tests/make_test_notebooks.py              # part 1, 2 and 3 -> tests/notebooks/
    python tests/make_test_notebooks.py --part 2     # just one
    python tests/make_test_notebooks.py --parts 4    # split the 36 words between 4 people instead

The notebooks are assembled from tests/template/helpers.py and tests/template/app.js (copies of the
training/collection ones, changed to loop over a list of words). Never hand-edit a generated notebook:
change the template and regenerate.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "training", "collection"))

import make_notebooks as base  # noqa: E402  (training/collection/make_notebooks.py: cells, run/summary code)
from collect_test_videos import WORDS, words_for_part  # noqa: E402

TEMPLATE_DIR = os.path.join(HERE, "template")
DEFAULT_OUT = os.path.join(HERE, "notebooks")
DEFAULT_DRIVE_FOLDER = "ASL_test_collection"
TAKES_PER_WORD = 3
FRAMES = 90

INTRO_MD = """\
# ASL TEST clips - part {part} of {parts}  ({n_words} words x {takes} takes)

Records short webcam takes of **your {n_words} words**, one word after another, for the test set (clips the
models have not seen). Every take you approve is saved as a video clip plus a row in `manifest.csv`, in the
Google Drive folder `{drive_folder}` (one folder per word). Keypoints are extracted later, so there is
**nothing to install** in this notebook.

**Your words:** {word_list}

**How to use (desktop Chrome, laptop webcam):**

1. In **1. Config**, type your first name in `PERSON` (lowercase) and press play.
2. Press play on **Setup** (it mounts Google Drive so takes survive a disconnect - click Allow).
3. Press play on **2. Record takes**. Allow camera access when Chrome asks.
4. For each take the word flashes, a 3-2-1 countdown runs, then it records {frames} frames
   ({seconds:.1f} s) with a frame counter in the corner. Sign the word shown **once** during the take.
5. Replay the take (pause, slow-mo, scrub), then click **Good - save** or **Bad - retry**.
6. After {takes} good takes of a word, it waits. Press **Start next word** when you are ready for the next sign.
7. If you stop (or Colab disconnects), run **2. Record takes** again: it carries on with what is missing.
8. Run **3. Summary** at the end: it lists every word, and can also download a zip.

**Everyone uses their own name**, so the clips from all three people can be put into one folder without
mixing up who signed what (file names look like `help_aaron_001.mp4`).

**Tips:** keep your head and both hands in frame the whole time, sit about where the glasses camera would see a
signer, use even lighting, and use the same camera position for every take. Saved frames are never mirrored.
Do not change `FPS`, `CLIP_SECONDS`, `WIDTH` or `HEIGHT` - they must match across the whole team.

**If you see an error:**

- *"Set PERSON in the config cell"*: type your first name in `PERSON` and re-run the Config cell.
- *No camera preview*: use desktop Chrome, click Allow on the camera prompt, and close other apps using the webcam.
- *"Capture stuttered"* warning: close other apps using the camera and retry the take.
- After any restart, re-run Config, Setup, then Record.
"""

CONFIG_CODE = '''\
# ---- 1. Config ------------------------------------------------------------
# Only PERSON (and optionally TAKES) should be edited. Everything else must stay
# identical for every teammate so the datasets line up.

# Your words, in the order you will record them - do not change
WORDS = {words!r}
WORD_DISPLAYS = {displays!r}     # text flashed on screen

# Your first name, lowercase letters/digits, e.g. "newton"
PERSON = "" #@param {{type:"string"}}
# Good takes to collect for EACH word
TAKES = {takes} #@param {{type:"integer"}}

FPS = 30                   # capture rate; 30 lets you derive 15 or 10 fps later
CLIP_SECONDS = 3.0         # 3.0 s -> 90 frames
WIDTH, HEIGHT = 640, 360   # 16:9, matches the glasses stream aspect ratio
JPEG_QUALITY = 0.85
COUNTDOWN_SECONDS = 3
AUTO_CONTINUE = True       # False = click "Start next take" between takes
MIRROR_PREVIEW = False     # cosmetic: mirrors only the live preview, never the saved frames

USE_DRIVE = True           # save to Google Drive (recommended; survives disconnects)
DRIVE_FOLDER = "{drive_folder}"
LOCAL_FOLDER = "/content/asl_test_collection_output"   # used if Drive is off/unavailable
'''


def _read(name):
    with open(os.path.join(TEMPLATE_DIR, name), encoding="utf-8") as fh:
        return fh.read()


def build_notebook(part, parts=3, drive_folder=DEFAULT_DRIVE_FOLDER, takes=TAKES_PER_WORD):
    words = words_for_part(part, parts)
    displays = {w: base.display_name(w) for w in words if base.display_name(w) != w.replace("_", " ").upper()}
    helpers = _read("helpers.py")
    app_js = _read("app.js")
    if "'''" in app_js:
        raise ValueError("app.js must not contain ''' (it is embedded in a Python raw string)")
    key = "test_part%d_of_%d" % (part, parts)
    word_list = ", ".join(base.display_name(w) for w in words)
    cells = [
        base._md(key, 0, INTRO_MD.format(part=part, parts=parts, n_words=len(words), takes=takes, frames=FRAMES,
                                         seconds=3.0, drive_folder=drive_folder, word_list=word_list)),
        base._code(key, 1, CONFIG_CODE.format(words=words, displays=displays, takes=takes,
                                              drive_folder=drive_folder)),
        base._code(key, 2, '#@title Setup - press play (do not edit) { display-mode: "form" }\n' + helpers, hidden=True),
        base._code(key, 3, base.RUN_PREFIX + app_js.strip("\n") + base.RUN_SUFFIX, hidden=True),
        base._code(key, 4, base.SUMMARY_CODE, hidden=True),
    ]
    return {
        "cells": cells,
        "metadata": {
            "colab": {"name": "collect_test_part%d.ipynb" % part, "provenance": []},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def write_notebook(part, out_dir, parts=3, drive_folder=DEFAULT_DRIVE_FOLDER, takes=TAKES_PER_WORD):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, "collect_test_part%d.ipynb" % part)
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        json.dump(build_notebook(part, parts, drive_folder, takes), fh, indent=1, ensure_ascii=False)
        fh.write("\n")
    return path


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", type=int, help="generate only this person's notebook (default: all parts)")
    ap.add_argument("--parts", type=int, default=3, help="how many people share the %d words (default: 3)" % len(WORDS))
    ap.add_argument("--takes", type=int, default=TAKES_PER_WORD, help="takes per word (default: %(default)s)")
    ap.add_argument("--out", default=DEFAULT_OUT, help="output folder (default: %(default)s)")
    ap.add_argument("--drive-folder", default=DEFAULT_DRIVE_FOLDER,
                    help="Google Drive folder the clips are saved under (default: %(default)s)")
    args = ap.parse_args(argv)
    numbers = [args.part] if args.part else list(range(1, args.parts + 1))
    for n in numbers:
        print("wrote", write_notebook(n, args.out, args.parts, args.drive_folder, args.takes))
    print("%d notebook(s) -> %s" % (len(numbers), args.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
