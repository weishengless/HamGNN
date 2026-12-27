# SPDX-License-Identifier: GPL-3.0-only
"""Physical block interchange is independent of the architecture and training data."""
import hashlib
import json

import numpy as np
import pytest
import torch

from examples.nextham_smoke import synthetic_graph
from hamgnn.models.nextham.prediction_io import import_physical_h, read_prediction


FRAME = dict(schema="nhg-frame-v1", dataset_id="v1", panel="synthetic", parent_id="p0",
             frame_id="f0", split="val", exposure="seen", eligible_matrix=True,
             eligible_spectrum=True, reason_codes=[])
R2 = dict(model_id="r2", seed_id="B1", checkpoint_id="synthetic-r2")
LAYOUT = dict(unit="Hartree", spin_order=["up", "down"], layout="onsite_then_directed",
              quantity="physical_H")


def store(path, graph=None, h=None, *, frame=FRAME, source=R2, **options):
    if graph is None:
        graph = synthetic_graph()
    if h is None:
        h = torch.cat((graph.Hon, graph.Hoff))
    return import_physical_h(path, graph, h, frame=frame, source=source, **dict(LAYOUT, **options))


def test_physical_r2_round_trip(tmp_path):
    g = synthetic_graph()
    g.Son = g.Sgon.clone()
    h = torch.cat((g.Hon, g.Hoff))
    path = tmp_path / "prediction.json"
    store(path, g, h)
    payload = path.with_suffix(".npz")
    meta = json.loads(path.read_text())
    assert meta["npz_sha256"] == hashlib.sha256(payload.read_bytes()).hexdigest()
    with np.load(payload, allow_pickle=False) as arrays:
        assert set(arrays.files) == {"z", "pos", "edge_index", "cell", "nbr_shift", "cell_shift",
                                     "inv_edge_idx", "reference_orbitals", "H", "mask"}
        assert np.array_equal(arrays["H"], h.numpy())
    restored = read_prediction(path, frame=FRAME, source=R2)
    assert torch.equal(restored.h, h)
    assert restored.metadata["model_id"] == "r2"
    assert torch.equal(restored.geometry.cell_shift, g.cell_shift)
    with pytest.raises(FileExistsError):
        store(path)
    assert meta["npz_sha256"] == hashlib.sha256(payload.read_bytes()).hexdigest()


@pytest.mark.parametrize("changed", [
    dict(unit="Ha"), dict(spin_order=["down", "up"]), dict(layout="packed"),
    dict(quantity="residual"), dict(source={"model_id": "r2"}),
    dict(frame=dict(FRAME, frame_id="../x")), dict(frame=dict(FRAME, split="test")),
])
def test_reject_ambiguous_physical_import(tmp_path, changed):
    with pytest.raises(ValueError):
        store(tmp_path / "x.json", **changed)
    assert not list(tmp_path.iterdir())


def test_reject_invalid_h_and_topology(tmp_path):
    g = synthetic_graph()
    h = torch.cat((g.Hon, g.Hoff))
    path = tmp_path / "x.json"
    for bad in (h[:, :1], h[:-1], h.half(), h * float("nan")):
        with pytest.raises(ValueError):
            store(path, g, bad)
    for offset in ((0, 0, 2), (2, 1, 0)):
        bad = h.clone()
        bad[offset] = 1.
        with pytest.raises(ValueError, match="padding|Hermitian"):
            store(path, g, bad)
    for key in ("inv_edge_idx", "cell_shift", "nbr_shift"):
        bad = g.clone()
        bad[key].zero_()
        with pytest.raises(ValueError):
            store(path, bad, h)
    assert not list(tmp_path.iterdir())


def test_orphans_no_overwrite_and_fresh_retry(tmp_path):
    path = tmp_path / "x.json"
    payload = path.with_suffix(".npz")
    payload.write_bytes(b"partial")
    with pytest.raises(FileNotFoundError):
        read_prediction(path)
    with pytest.raises(FileExistsError):
        store(path)
    assert payload.read_bytes() == b"partial" and not path.exists()
    path.write_bytes(b"{")
    with pytest.raises(ValueError):
        read_prediction(path)
    with pytest.raises(FileExistsError):
        store(path)
    other = tmp_path / "retry.json"
    store(other)
    read_prediction(other)
    other.with_suffix(".npz").write_bytes(b"truncated")
    with pytest.raises(ValueError, match="SHA-256"):
        read_prediction(other)


def test_manifest_association_and_sidecar_tampering(tmp_path):
    path = tmp_path / "x.json"
    store(path)
    for key in ("dataset_id", "parent_id", "frame_id", "split", "panel"):
        with pytest.raises(ValueError):
            read_prediction(path, frame=dict(FRAME, **{key: "different"}))
    for key in R2:
        with pytest.raises(ValueError, match="source"):
            read_prediction(path, source=dict(R2, **{key: "different"}))
    data = json.loads(path.read_text())
    path.write_text(json.dumps(dict(data, unit="eV")))
    with pytest.raises(ValueError, match="SHA-256"):
        read_prediction(path)


def test_incomplete_native_provenance_cannot_impersonate_r2(tmp_path):
    from hamgnn.models.nextham.prediction_io import write_prediction

    g = synthetic_graph()
    h = torch.cat((g.Hon, g.Hoff))
    execution = dict(grouped=False, orbital_maps=False, chunk_size=4, retain_activations=False,
                     amp=False, tf32=False, device="cpu", dtype="torch.float32")
    with pytest.raises(ValueError, match="provenance"):
        write_prediction(tmp_path / "invalid.json", g, h, frame=FRAME,
                         provenance=dict(R2, execution=execution, coefficient_ev=0.,
                                         model_semantics="unverified"))


def test_interruption_between_binary_and_header(tmp_path, monkeypatch):
    import os
    from pathlib import Path

    publish = os.link
    header = tmp_path / "f0.json"
    payload = header.with_suffix(".npz")

    def interrupt(source, target):
        if Path(target) == header:
            assert payload.exists()
            with np.load(payload, allow_pickle=False) as arrays:
                assert "H" in arrays.files
            raise InterruptedError("stopped before JSON publication")
        publish(source, target)

    with monkeypatch.context() as patch:
        patch.setattr(os, "link", interrupt)
        with pytest.raises(InterruptedError):
            store(header)
    original = payload.read_bytes()
    with pytest.raises(FileNotFoundError):
        read_prediction(header)
    with pytest.raises(FileExistsError):
        store(header)
    assert payload.read_bytes() == original
    fresh = tmp_path / "retry.json"
    store(fresh)
    read_prediction(fresh, frame=FRAME, source=R2)
