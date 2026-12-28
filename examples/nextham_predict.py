# SPDX-License-Identifier: GPL-3.0-only
"""Predict physical H from trusted single-graph OpenMX NPZs and signed initial moments."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path

import numpy as np
import torch

from hamgnn.models.nextham.input_evidence import InputFiles
from hamgnn.models.nextham.inference import load_nextham_checkpoint
from hamgnn.models.nextham.prediction_io import new_file, source_fields, write_prediction
from hamgnn.models.nextham.records import check_graph_identity
from .nextham_inputs import add_inputs, requests, trusted_graph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_inputs(parser, "graph", "moments")
    parser.add_argument("--checkpoint", type=Path, required=True, help="trusted example v2 checkpoint")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--no-jit-opt", action="store_true")
    args = parser.parse_args()
    items = requests(args)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    predictor = load_nextham_checkpoint(args.checkpoint, device=args.device)
    with torch.jit.optimized_execution(False) if args.no_jit_opt else nullcontext():
        for frame, paths in items:
            packet = paths.load_inputs(frame) if isinstance(paths, InputFiles) else None
            if packet is not None:
                graph, moments = packet.graph, packet.moments
            else:
                graph = trusted_graph(paths["graph"])
                moments = np.load(paths["moments"], allow_pickle=False)
                if not isinstance(moments, np.ndarray) or moments.dtype.kind not in "fiu":
                    raise ValueError("expected a numeric .npy of signed initial moments")
            check_graph_identity(graph, frame)
            h = predictor.predict(graph, signed_moments=moments, frame=frame, inputs=packet)
            path = args.output_dir / (frame["frame_id"] + ".json")
            write_prediction(path, graph, h, frame=frame, provenance=predictor.provenance, inputs=packet)
            del h, graph, packet
    summary = dict(**source_fields(predictor.provenance), frames=len(items),
                   input_status="pinned" if args.input_map else "unverified",
                   execution=predictor.provenance["execution"], no_jit_opt=args.no_jit_opt)
    with new_file(args.output_dir / ".complete.json") as stream:
        stream.write(json.dumps(summary, allow_nan=False).encode("utf-8"))
    print(json.dumps(summary, allow_nan=False))


if __name__ == "__main__":
    main()
