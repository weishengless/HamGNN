# SPDX-License-Identifier: GPL-3.0-only
"""Request metadata and trusted single-graph loading for the inference examples."""
import json
from pathlib import Path

from hamgnn.data.graph_data import NPZGraphDataset
from hamgnn.models.nextham.prediction_io import frame_fields


def add_inputs(parser, *fields):
    parser.add_argument("--output-dir", type=Path, required=True, help="a new directory")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--manifest", type=Path, help="UTF-8 JSONL with trusted file locators")
    group.add_argument("--frame", type=Path, help="one nhg-frame-v1 JSON with dataset_id")
    for key in fields:
        parser.add_argument("--" + key, type=Path, help=f"trusted {key} file for --frame")
    parser.set_defaults(fields=fields)


def requests(args):
    """Preflight the small identities and locators before opening any graph."""
    single = {k: getattr(args, k) for k in args.fields}
    if args.frame:
        if not all(single.values()):
            raise ValueError(f"--frame requires {', '.join(single)}")
        row = json.loads(args.frame.read_text(encoding="utf-8"))
        return [(dict(frame_fields(row), schema="nhg-frame-v1"), single)]
    if any(single.values()):
        raise ValueError("use only manifest locators with --manifest")
    items, seen = [], set()
    with args.manifest.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            fields = frame_fields(row)
            if fields["frame_id"] in seen:
                raise ValueError(f"duplicate frame_id {fields['frame_id']}")
            seen.add(fields["frame_id"])
            if any(not isinstance(row.get(k), str) or not row[k] for k in args.fields):
                raise ValueError(f"manifest requires {', '.join(args.fields)}")
            paths = {k: args.manifest.parent / row[k] for k in args.fields}
            items.append((dict(fields, schema="nhg-frame-v1"), paths))
    if not items:
        raise ValueError("empty manifest")
    if len({frame["dataset_id"] for frame, _ in items}) != 1:
        raise ValueError("one data version per manifest is required")
    return items


def trusted_graph(path):
    """The object loader unpickles the entire archive. Use trusted files only."""
    dataset = NPZGraphDataset(str(path))
    if len(dataset) != 1:
        raise ValueError("expected exactly one graph per trusted NPZ")
    return dataset[0]
