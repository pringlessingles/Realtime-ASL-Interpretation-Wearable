"""Record standardized isolated ASL clips and compare two frozen models."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import json
import math
from pathlib import Path
import sys

from asl_benchmark_common import MANIFEST_COLUMNS, SHARED_SIGNS, check_video


DEFAULT_NARM_MODEL = Path(__file__).resolve().parent / "models/asl_36word_new/asl_36word_new.h5"


@dataclass(frozen=True)
class Clip:
    id: str
    word: str
    signer: str
    path: Path


def load_clips(manifests: list[Path]) -> tuple[list[Clip], tuple[float, int, int, int]]:
    clips = []
    ids = set()
    video_paths = set()
    video_format = None
    for manifest in manifests:
        manifest = manifest.resolve()
        with manifest.open(newline="", encoding="utf-8-sig") as file:
            reader = csv.DictReader(file)
            if not set(MANIFEST_COLUMNS).issubset(reader.fieldnames or []):
                raise ValueError(f"{manifest}: expected manifest columns {', '.join(MANIFEST_COLUMNS)}")
            for row in reader:
                location = f"{manifest}, line {reader.line_num}"
                if any(not row[column] or not row[column].strip() for column in MANIFEST_COLUMNS):
                    raise ValueError(f"{location}: missing clip information")
                if row["word"] not in SHARED_SIGNS:
                    raise ValueError(f"{location}: unsupported sign {row['word']!r}")
                try:
                    fps = float(row["fps"])
                    width, height, frame_count = (int(row[key]) for key in ("width", "height", "frame_count"))
                except ValueError as exc:
                    raise ValueError(f"{location}: invalid video format") from exc
                if not math.isfinite(fps) or min(fps, width, height, frame_count) <= 0:
                    raise ValueError(f"{location}: video format values must be positive")
                this_format = (fps, width, height, frame_count)
                if video_format is None:
                    video_format = this_format
                elif this_format != video_format:
                    raise ValueError(f"{location}: clips must use the same FPS, dimensions, and frame count")

                path = (manifest.parent / row["path"]).resolve()
                if Path(row["path"]).is_absolute() or not path.is_relative_to(manifest.parent):
                    raise ValueError(f"{location}: clip path must be relative to its manifest folder")
                if row["id"] in ids or path in video_paths:
                    raise ValueError(f"{location}: duplicate clip ID or file")
                ids.add(row["id"])
                video_paths.add(path)
                clips.append(Clip(row["id"], row["word"], row["signer"], path))
    if not clips or video_format is None:
        raise ValueError("The manifests have no recorded clips.")
    return clips, video_format


def top_prediction(scores: dict[str, float] | None) -> str | None:
    if scores is None:
        return None
    return max(SHARED_SIGNS, key=scores.__getitem__)


def score(args: argparse.Namespace) -> int:
    clips, video_format = load_clips(args.manifest)
    for path in (args.narm_model, args.kaggle_model, args.kaggle_labels):
        if not path.is_file():
            raise ValueError(f"Model or label file not found: {path}")
    if args.report is not None:
        if args.report.exists():
            raise ValueError(f"Report already exists: {args.report}")
        if not args.report.parent.is_dir():
            raise ValueError(f"Report folder does not exist: {args.report.parent}")
    fps, width, height, frame_count = video_format
    print(f"Checking {len(clips)} clips at {width}x{height}, {fps:g} FPS, {frame_count} frames each.", flush=True)
    for clip in clips:
        check_video(clip.path, *video_format)

    from asl_benchmark_kaggle import KaggleModel
    from asl_benchmark_narm import NarmModel

    narm = NarmModel(args.narm_model)
    kaggle = KaggleModel(args.kaggle_model, args.kaggle_labels)
    for name, model in (("NARM", narm), ("Kaggle ASL", kaggle)):
        missing = set(SHARED_SIGNS) - set(model.labels)
        if missing:
            raise ValueError(f"{name} checkpoint is missing benchmark labels: {', '.join(sorted(missing))}")

    attempts = Counter(clip.word for clip in clips)
    narm_correct = Counter()
    kaggle_correct = Counter()
    no_output = Counter()
    results = []
    for index, clip in enumerate(clips, start=1):
        narm_prediction = top_prediction(narm.scores(clip.path))
        kaggle_prediction = top_prediction(kaggle.scores(clip.path))
        narm_correct[clip.word] += narm_prediction == clip.word
        kaggle_correct[clip.word] += kaggle_prediction == clip.word
        no_output["narm"] += narm_prediction is None
        no_output["kaggle"] += kaggle_prediction is None
        if args.report is not None:
            results.append({"id": clip.id, "signer": clip.signer, "expected": clip.word,
                            "narm": narm_prediction, "kaggle": kaggle_prediction})
        if index % 10 == 0 or index == len(clips):
            print(f"Scored {index}/{len(clips)} clips.", flush=True)

    signers = len({clip.signer for clip in clips})
    print(f"\nTop-1 accuracy on {len(clips)} clips from {signers} signer(s), "
          f"with {len(SHARED_SIGNS)} candidate signs.")
    print(f"{'Sign':<15} {'NARM':>12} {'Kaggle ASL':>12}")
    by_sign = {}
    for word in SHARED_SIGNS:
        if attempts[word]:
            narm_result = f"{narm_correct[word]}/{attempts[word]}"
            kaggle_result = f"{kaggle_correct[word]}/{attempts[word]}"
            print(f"{word.replace('_', ' '):<15} {narm_result:>12} {kaggle_result:>12}")
            by_sign[word] = {"clips": attempts[word], "narm_correct": narm_correct[word],
                             "kaggle_correct": kaggle_correct[word]}
    narm_total, kaggle_total = sum(narm_correct.values()), sum(kaggle_correct.values())
    print(f"NARM: {narm_total}/{len(clips)} ({narm_total / len(clips):.1%})")
    print(f"Kaggle ASL: {kaggle_total}/{len(clips)} ({kaggle_total / len(clips):.1%})")
    print(f"No prediction (counted as a miss): NARM {no_output['narm']}, Kaggle ASL {no_output['kaggle']}")
    untested = [word.replace("_", " ") for word in SHARED_SIGNS if not attempts[word]]
    if untested:
        print(f"Signs with no clips: {', '.join(untested)}")

    if args.report is not None:
        report = {
            "models": {"narm": args.narm_model.name, "kaggle": args.kaggle_model.name},
            "candidate_signs": SHARED_SIGNS,
            "video_format": {"fps": fps, "width": width, "height": height, "frame_count": frame_count},
            "clips": len(clips),
            "signers": signers,
            "narm_accuracy": narm_total / len(clips),
            "kaggle_accuracy": kaggle_total / len(clips),
            "no_prediction": dict(no_output),
            "by_sign": by_sign,
            "predictions": results,
        }
        with args.report.open("x", encoding="utf-8") as file:
            json.dump(report, file, indent=2)
            file.write("\n")
        print(f"Report saved to {args.report}")
    return 0


def main() -> int:
    import asl_benchmark_record as recorder

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    record_parser = commands.add_parser("record", help="Record labeled test clips from a webcam")
    recorder.add_arguments(record_parser)
    record_parser.set_defaults(run=recorder.run)

    discarding = commands.add_parser("discard", help="Archive a saved clip and exclude it from scoring")
    discarding.add_argument("--manifest", type=Path, required=True, help="Recording manifest.csv.")
    selector = discarding.add_mutually_exclusive_group()
    selector.add_argument("--clip", help="Saved clip ID. Omit selectors to list clip IDs.")
    selector.add_argument("--last", action="store_true", help="Discard the last saved clip in this manifest.")
    discarding.set_defaults(run=recorder.discard)

    scoring = commands.add_parser("score", help="Compare both models on the same recorded clips")
    scoring.add_argument("--manifest", action="append", type=Path, required=True,
                         help="Recording manifest.csv. Repeat for additional signer folders.")
    scoring.add_argument("--narm-model", type=Path, default=DEFAULT_NARM_MODEL,
                         help=f"NARM .h5 checkpoint with adjacent model_meta.json (default: {DEFAULT_NARM_MODEL.stem}).")
    scoring.add_argument("--kaggle-model", type=Path, required=True, help="Published Kaggle model.tflite.")
    scoring.add_argument("--kaggle-labels", type=Path, required=True, help="Kaggle sign-to-index JSON.")
    scoring.add_argument("--report", type=Path, help="Write per-clip results to a new JSON file.")
    scoring.set_defaults(run=score)
    args = parser.parse_args()
    return args.run(args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        raise SystemExit(130)
    except (ImportError, KeyError, OSError, RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1)
