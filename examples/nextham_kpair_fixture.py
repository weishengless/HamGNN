# SPDX-License-Identifier: GPL-3.0-only
"""Generate small, scored k pairs and an independent receipt for a reader checkout."""
import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch_geometric.data import Data

from hamgnn.models.nextham.input_evidence import (
    input_fingerprints, load_input_map, physical_h_digest,
)
from hamgnn.models.nextham.prediction_io import import_physical_h, new_file
from hamgnn.models.nextham.records import canonical_bytes, frame_fields, record_digest
from hamgnn.models.nextham.score_receipt import KPAIR_TOL, select_record_sha256
from hamgnn.models.nextham.scoring import score_prediction


_SOURCE = dict(model_id="fixture", seed_id="s0", checkpoint_id="analytic")


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _cases():
    u = np.array([[1., 1.], [1., -1.]]) / np.sqrt(2.)
    s = np.array([[1., .2], [.2, 1.]])
    energies = np.array([[-2., 1.], [-1., 2.]])
    h = (u * (energies * [1.2, .8])[:, None, :]) @ u.T
    yield "analytic", h, s, 2
    yield "periodic", h, s, 2
    for name, delta in (("doublet", 5.e-7), ("exact", 0.), ("inside", 9.e-9), ("outside", 1.1e-8)):
        levels = [[-1., 1.], [-1. + delta, 2.]]
        yield name, np.stack([np.diag(x) for x in levels]), np.eye(2), 1
        if name in ("inside", "outside"):
            yield "same-" + name, np.stack([np.diag(x) for x in np.transpose(levels)]), np.eye(2), 1


def _registered_example(root, frame, h, s, prediction):
    periodic = frame["frame_id"] == "periodic"
    e = 2 if periodic else 0
    d = len(s)
    width = d * d
    shift = np.array([[1, 0, 0], [-1, 0, 0]], dtype=np.int64)[:e]
    cell = 6. * np.eye(3)
    geom = dict(z=np.array([1]), atom_ids=np.array([7]), pos=np.zeros((1, 3)), cell=cell,
                edge_index=np.zeros((2, e), dtype=np.int64), cell_shift=shift, nbr_shift=shift @ cell,
                inv_edge_idx=np.arange(e)[::-1].copy(), reference_orbitals=np.ones((1, d), bool),
                reference_unit="eV", frame_id=frame["frame_id"])
    # Assign independent synthetic geometry inputs without consulting h or s.
    graph = dict(geom, Hon0=np.zeros((1, width)), Hoff0=np.zeros((e, width)), h0_independent=True,
                 Sgon=np.eye(d).reshape(1, width), Sgoff=np.zeros((e, width)))
    moments = np.array([1.])
    off = np.zeros((e, 2, width))
    if periodic:
        hop = np.array([[[.1, .2], [0., .1]], [[.1, 0.], [.05, .1]]])
        off = np.stack((hop, hop.swapaxes(-1, -2))).reshape(e, 2, width)
    labels = dict(geom, Hon=h.reshape(1, 2, width), Hoff=off, Son=s.reshape(1, width),
                  Soff=np.zeros((e, width)))
    physical = np.concatenate((prediction.reshape(1, 2, width), off))
    np.savez(root / "graph.npz", graph={0: graph})
    np.savez(root / "labels.npz", graph={0: labels})
    np.save(root / "moments.npy", moments)
    registered = Data(**{k: torch.as_tensor(v) if isinstance(v, np.ndarray) else v
                         for k, v in graph.items()})
    record = dict(frame_id=frame["frame_id"], dataset_id=frame["dataset_id"],
                  frame_sha256=record_digest(frame_fields(frame)),
                  **input_fingerprints(registered, moments),
                  external=[dict(_SOURCE, h_sha256=physical_h_digest(physical, "eV"))])
    for field, file in (("graph", "graph.npz"), ("labels", "labels.npz"), ("moments", "moments.npy")):
        record[field], record[field + "_sha256"] = file, _sha(root / file)
    path = root / "map.jsonl"
    path.write_bytes(canonical_bytes(record) + b"\n")
    files = load_input_map(path, map_sha256=_sha(path), frames=[frame])[frame["frame_id"]]
    return files, physical


def export_cases(output, cases, dataset_id):
    """Freeze trusted intents and the score receipt separately from the incoming pairs."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    frozen = output / "frozen"
    frozen.mkdir()
    (output / "producer").mkdir()
    receipt = frozen / "frames.jsonl"
    intents = {}
    with new_file(receipt) as stream:
        for name, h, prediction, s, occupied in cases:
            frame = dict(schema="nhg-frame-v1", dataset_id=dataset_id, panel="synthetic", parent_id="p0",
                         frame_id=name, split="val", exposure="seen", eligible_matrix=True,
                         eligible_spectrum=True, reason_codes=[])
            mesh = [[.25, 0., 0.], [-.25, 0., 0.]] if name == "periodic" else [[0., 0., 0.]]
            with TemporaryDirectory() as work:
                files, physical = _registered_example(Path(work), frame, h, s, prediction)
                packet = files.load_inputs(frame)
                path = output / "producer" / (name + ".json")
                import_physical_h(path, packet.graph, physical, frame=frame, source=_SOURCE,
                                  unit="eV", layout="onsite_then_directed", spin_order=["up", "down"],
                                  quantity="physical_H", inputs=packet)
                row = score_prediction(path, files.load_labels(frame), frame=frame, source=_SOURCE,
                                       occupied=occupied, kpoints=mesh, strict_spectrum=True,
                                       kpair_dir=output / "incoming" / name)
            # Build the intended identity on the producer side, without reading incoming files.
            for i, k in enumerate(mesh):
                intent = dict(**frame_fields(frame), **_SOURCE, k_frac=k, occupied=occupied,
                              basis_id=row["basis_id"], degeneracy_tol_ev=KPAIR_TOL,
                              prediction_sha256=row["prediction_sha256"], label_sha256=row["label_sha256"])
                key = f"{name}-{i}"
                intents[key] = intent
                (frozen / f"{key}.json").write_bytes(canonical_bytes(intent) + b"\n")
            stream.write(canonical_bytes(row) + b"\n")
    pin = _sha(receipt)
    expected = {}
    for key, intent in intents.items():
        expected[key] = select_record_sha256(
            receipt, receipt_sha256=pin, frame=dict(intent, schema="nhg-frame-v1"), source=_SOURCE,
            occupied=intent["occupied"], k_frac=intent["k_frac"], basis_id=intent["basis_id"],
            prediction_sha256=intent["prediction_sha256"], label_sha256=intent["label_sha256"],
            degeneracy_tol_ev=intent["degeneracy_tol_ev"])
    (frozen / "expected.json").write_bytes(canonical_bytes(expected) + b"\n")
    return pin


def export_fixture(output):
    """Produce the original nine points, separately from the boundary controls."""
    cases = ((name, h, h, s, occupied) for name, h, s, occupied in _cases())
    return export_cases(output, cases, "demo-r1")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    print("receipt_sha256", export_fixture(parser.parse_args().output_dir))
