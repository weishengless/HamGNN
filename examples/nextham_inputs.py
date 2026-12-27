# SPDX-License-Identifier: GPL-3.0-only
"""Preflight identities, then lazily open one trusted graph per request."""
from pathlib import Path

from hamgnn.data.graph_data import NPZGraphDataset
from hamgnn.models.nextham.input_evidence import load_a14_inputs, load_input_map
from hamgnn.models.nextham.records import frame_fields, strict_json


def add_inputs(parser, *fields):
    parser.add_argument("--output-dir", type=Path, required=True, help="a new directory")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--manifest", type=Path, help="UTF-8 JSONL of frame requests")
    group.add_argument("--frame", type=Path, help="one nhg-frame-v1 JSON with dataset_id")
    group.add_argument("--a14-manifest", type=Path, help="original approved development JSONL")
    parser.add_argument("--a14-sha256", help="independently pinned original A14 manifest digest")
    parser.add_argument("--data-version", help="independently pinned A14 data version")
    parser.add_argument("--a14-panel", choices=("impact", "synthetic"), help="expected A14 panel")
    parser.add_argument("--a14-frames", type=int, help="expected frame count (40 for impact)")
    parser.add_argument("--a14-parents", type=int, help="expected parent count (8 for impact)")
    parser.add_argument("--frame-id", action="append", help="explicit A14 subset, repeatable")
    parser.add_argument("--input-map", type=Path, help="trusted private input map for verified operation")
    parser.add_argument("--input-map-sha256", help="independently pinned input map digest")
    for key in fields:
        parser.add_argument("--" + key, type=Path, help=f"trusted {key} file for legacy --frame")
    parser.set_defaults(fields=fields)


def requests(args):
    """The pinned and legacy paths are explicit. Never silently fall back after a failed pin."""
    single = {k: getattr(args, k) for k in args.fields}
    if (args.input_map is None) != (args.input_map_sha256 is None):
        raise ValueError("--input-map requires its independent --input-map-sha256 pin")
    if any(single.values()) and (args.input_map or not args.frame):
        raise ValueError("use exactly one source of private file locators")
    grant = (args.data_version, args.a14_sha256, args.frame_id)
    profile = (args.a14_panel, args.a14_frames, args.a14_parents)
    if args.a14_manifest:
        if not args.input_map or not all(grant):
            raise ValueError("A14 requires an input map, both pins, version and explicit frame IDs")
        operation = "inference" if "graph" in args.fields else (
            "matrix" if args.occupied is None else "spectrum")
        return load_a14_inputs(args.a14_manifest, manifest_sha256=args.a14_sha256,
                               data_version=args.data_version, frame_ids=args.frame_id,
                               operation=operation, input_map=args.input_map,
                               map_sha256=args.input_map_sha256, panel=args.a14_panel or "impact",
                               frames=40 if args.a14_frames is None else args.a14_frames,
                               parents=8 if args.a14_parents is None else args.a14_parents)
    if any(value is not None for value in grant + profile):
        raise ValueError("use A14 options only with --a14-manifest")

    if args.frame:
        rows = [strict_json(args.frame.read_text(encoding="utf-8"))]
    else:
        with args.manifest.open(encoding="utf-8") as stream:
            rows = [strict_json(line) for line in stream if line.strip()]
    frames = {}
    for row in rows:
        frame = dict(frame_fields(row), schema="nhg-frame-v1")
        key = frame["frame_id"]
        if key in frames:
            raise ValueError(f"duplicate frame_id {key}")
        if args.input_map and row.keys() - frame.keys():
            raise ValueError("keep private locators separate from the public frame request")
        frames[key] = frame
    if not frames or len({r["dataset_id"] for r in frames.values()}) != 1:
        raise ValueError("expected a nonempty manifest with one data version")
    if args.input_map:
        files = load_input_map(args.input_map, map_sha256=args.input_map_sha256,
                               frames=frames.values())
        return [(frame, files[key]) for key, frame in frames.items()]
    if args.frame:
        if not all(single.values()):
            raise ValueError(f"--frame requires {', '.join(single)}")
        return [(frame, single)]
    items = []
    for row in rows:
        if any(not isinstance(row.get(k), str) or not row[k] for k in args.fields):
            raise ValueError(f"manifest requires {', '.join(args.fields)}")
        paths = {k: args.manifest.parent / row[k] for k in args.fields}
        items.append((frames[row["frame_id"]], paths))
    return items


def trusted_graph(path):
    """Unverified legacy path. The object loader unpickles the entire archive."""
    dataset = NPZGraphDataset(str(path))
    if len(dataset) != 1:
        raise ValueError("expected exactly one graph per trusted NPZ")
    return dataset[0]
