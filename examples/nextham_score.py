# SPDX-License-Identifier: GPL-3.0-only
"""Score completed physical H files against separate trusted OpenMX labels."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path

from hamgnn.models.nextham.input_evidence import InputFiles
from hamgnn.models.nextham.prediction_io import new_file, source_fields
from hamgnn.models.nextham.scoring import aggregate_scores, pair_scores, score_prediction
from hamgnn.models.nextham.records import strict_json
from hamgnn.models.nextham.score_receipt import check_export_tolerance
from .nextham_inputs import add_inputs, requests, trusted_graph


def _scores(args, items, paired, registration_for):
    sources = {}
    for directory in args.predictions:
        marker = directory / ".complete.json"
        if marker.exists():
            sources[directory] = source_fields(strict_json(marker.read_text(encoding="utf-8")))
    for frame, paths in items:
        if not frame["eligible_matrix"]:
            raise ValueError("frame is ineligible for matrix scoring")
        labels = (paths.load_labels(frame) if isinstance(paths, InputFiles)
                  else trusted_graph(paths["labels"]))
        reports = []
        frame_id = frame["frame_id"]
        for index, directory in enumerate(args.predictions):
            out = None
            if frame_id in args.export_frame:
                out = args.output_dir / "kpairs" / str(index) / frame_id
            row = score_prediction(
                directory / (frame_id + ".json"), labels, frame=frame, source=sources.get(directory),
                occupied=args.occupied, kpoints=args.kpoint, degeneracy_tol=args.degeneracy_tol,
                strict_spectrum=args.strict_spectrum, kpair_dir=out)
            sources[directory] = source_fields(row)
            if out is not None:
                row["kpair_directory"] = out.relative_to(args.output_dir).as_posix()
            reports.append(row)
            yield row
        if paired is not None:
            for pair in pair_scores(reports, registration_for=registration_for):
                paired.write(json.dumps(pair, allow_nan=False).encode("utf-8") + b"\n")
        del labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_inputs(parser, "labels")
    parser.add_argument("--predictions", type=Path, action="append", required=True,
                        help="directory with <frame_id>.json pairs, repeat for other models or seeds")
    parser.add_argument("--paired", action="store_true", help="require complete R2/nextham4 pairs by seed")
    parser.add_argument("--require-matched-inputs", action="store_true",
                        help="check H0/Sg and initial moments against the pinned input map")
    parser.add_argument("--occupied", type=int, help="total occupied levels over both spins")
    parser.add_argument("--kpoint", nargs=3, type=float, action="append", help="fractional k, repeatable")
    parser.add_argument("--degeneracy-tol", type=float, default=1e-8, help="eV")
    parser.add_argument("--strict-spectrum", action="store_true")
    parser.add_argument("--export-frame", action="append", default=[], help="export kpairs for this ID")
    args = parser.parse_args()
    if args.export_frame:
        check_export_tolerance(args.degeneracy_tol)
        if args.occupied is None:
            parser.error("export requires --occupied")
    items = requests(args)
    registration_for = None
    if args.require_matched_inputs:
        if not args.input_map:
            parser.error("--require-matched-inputs requires a pinned --input-map")
        by_frame = {frame["frame_id"]: files for frame, files in items}

        def registration_for(row):
            return by_frame[row["frame_id"]]
    if set(args.export_frame) - {frame["frame_id"] for frame, _ in items}:
        parser.error("unknown export frame")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    pairs = new_file(args.output_dir / "pairs.jsonl") if args.paired else nullcontext()
    with new_file(args.output_dir / "frames.jsonl") as stream, pairs as paired:
        def records():
            for row in _scores(args, items, paired, registration_for):
                stream.write(json.dumps(row, allow_nan=False).encode("utf-8") + b"\n")
                yield row
        summary = aggregate_scores(records(), registration_for=registration_for)
    with new_file(args.output_dir / "summary.json") as stream:
        stream.write(json.dumps(summary, allow_nan=False, indent=2).encode("utf-8") + b"\n")
    print(json.dumps(dict(frames=len(items), runs=len(args.predictions))))


if __name__ == "__main__":
    main()
