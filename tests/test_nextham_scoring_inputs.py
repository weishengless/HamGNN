# SPDX-License-Identifier: GPL-3.0-only
"""Matched input checks on independently registered, fixed physical predictions."""
import json
import sys

import numpy as np
import pytest
import torch

from hamgnn.models.nextham.input_evidence import input_fingerprints, physical_h_digest
from hamgnn.models.nextham.scoring import aggregate_scores, pair_scores, score_prediction
from hamgnn.models.overlap_reference import HARTREE_TO_EV
from test_nextham_inference_evidence import inputs, registered, sha
from test_nextham_inference_io import FRAME, R2, store


def arm(root, model, change=None):
    root.mkdir()
    row, h = inputs(root, permute=change == "permute")
    source = dict(R2, model_id=model, checkpoint_id="frozen-" + model)
    with np.load(root / "g.npz", allow_pickle=True) as archive:
        g = archive["graph"].item()[0]
    # Hold external physical H and all labels fixed. The independent H0 has one channel.
    g.Hon0 = g.Hon0[:, 0].double()
    if change == "h0":
        g.Hon0[0, 0] += 10. / HARTREE_TO_EV
    elif change == "sg":
        g.Sgon[0, 0] += .25
    elif change == "image":
        # Exchange the reference blocks of two distinct images, keeping both reverses.
        g.Hoff0 = g.Hoff0[[2, 3, 0, 1]]
    elif change == "unit":
        g.reference_unit = "eV"
    elif change == "padding":
        g.Hon0[0, 2] = 40.  # Padded slot of the first atom
    elif change == "wrap":
        shift = torch.tensor([[0, 0, 0], [1, 0, 0]])
        i, j = g.edge_index
        g.pos += shift.float() @ g.cell[0]
        g.cell_shift += shift[i] - shift[j]
        g.nbr_shift = g.cell_shift.float() @ g.cell[0]
    elif change == "permute":
        order = torch.tensor([3, 1, 0, 2])
        g.edge_index = g.edge_index[:, order]
        g.inv_edge_idx = order.argsort()[g.inv_edge_idx[order]]
        for name in ("Hoff0", "Sgoff", "cell_shift", "nbr_shift"):
            g[name] = g[name][order]
        h[2:] = h[2:][order]
    np.savez(root / "g.npz", graph={0: g})
    row.update(graph_sha256=sha(root / "g.npz"), **input_fingerprints(g, np.load(root / "m.npy")))
    row["external"] = [dict(source, h_sha256=physical_h_digest(h, "Hartree"))]
    if change == "legacy":
        row.pop("canonical_h0_sg_sha256", None)
    files = registered(root, row)
    packet = files.load_inputs(FRAME)
    path = root / "f0.json"
    store(path, packet.graph, h, source=source, inputs=packet)
    result = score_prediction(path, files.load_labels(FRAME), frame=FRAME)
    assert result["input_status"] == "pinned"
    assert result["matrix"]["all"]["both"]["mae_ev"] == 0.
    return result, files


@pytest.mark.parametrize("change", ["h0", "sg", "image", "unit", "padding", "wrap", "permute", "legacy"])
def test_independent_registered_inputs(tmp_path, change):
    a, left = arm(tmp_path / "a", "r2", "legacy" if change == "legacy" else None)
    b, right = arm(tmp_path / "b", "nextham4", change)
    for key in ("label_sha256", "basis_id", "frame_id", "seed_id", "signed_moments_sha256"):
        assert a[key] == b[key]

    def registration(row):
        return {"r2": left, "nextham4": right}[row["model_id"]]

    for reduce in (pair_scores, aggregate_scores):
        if change == "legacy":
            assert all(r["input_check"] == "descriptive_only" for r in reduce([a, b]))
            with pytest.raises(ValueError, match="registration"):
                reduce([a, b], registration_for=registration)
        elif change in ("padding", "wrap", "permute"):
            assert left.pins["h0_sg_sha256"] != right.pins["h0_sg_sha256"]
            assert a["canonical_h0_sg_sha256"] == b["canonical_h0_sg_sha256"]
            checked = reduce([a, b], registration_for=registration)
            assert all(r["input_check"] == "registered" for r in checked)
            # Equal inputs alone cannot authorize a different map for the second arm.
            with pytest.raises(ValueError, match="registration"):
                reduce([a, b], registration_for=lambda row: left)
        else:
            with pytest.raises(ValueError, match="H0/Sg|identity"):
                reduce([a, b])
            with pytest.raises(ValueError, match="H0/Sg|identity"):
                reduce([a, b], registration_for=registration)
            forged = dict(b, canonical_h0_sg_sha256=a["canonical_h0_sg_sha256"])
            with pytest.raises(ValueError, match="registration"):
                reduce([a, forged], registration_for=registration)


def test_claim_of_identical_references_is_checked_before_prediction(tmp_path):
    row, _ = inputs(tmp_path)
    row["canonical_h0_sg_sha256"] = "a"*64
    with pytest.raises(ValueError, match="canonical_h0_sg_sha256 mismatch"):
        registered(tmp_path, row).load_inputs(FRAME)


def test_unverified_rows_cannot_request_a_matched_comparison(tmp_path):
    from test_nextham_scoring import dimer

    graph, rows = dimer(), []
    for model in ("r2", "nextham4"):
        path = tmp_path / (model + ".json")
        store(path, graph, unit="eV", source=dict(R2, model_id=model))
        rows.append(score_prediction(path, graph, frame=FRAME))
    for reduce in (pair_scores, aggregate_scores):
        assert all(r["input_check"] == "descriptive_only" for r in reduce(rows))
        with pytest.raises(ValueError, match="registration"):
            reduce(rows, registration_for=lambda row: None)


def test_one_map_and_two_sources_can_still_be_paired(tmp_path, monkeypatch):
    from examples import nextham_score

    row, h = inputs(tmp_path)
    sources = [R2, dict(R2, model_id="nextham4", checkpoint_id="four")]
    row["external"] = [dict(s, h_sha256=physical_h_digest(h, "Hartree")) for s in sources]
    packet = registered(tmp_path, row).load_inputs(FRAME)
    (tmp_path / "frame.json").write_text(json.dumps(FRAME))
    for source in sources:
        directory = tmp_path / source["model_id"]
        directory.mkdir()
        store(directory / "f0.json", packet.graph, h, source=source, inputs=packet)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["score", "--frame", "frame.json", "--input-map", "map.jsonl",
                        "--input-map-sha256", sha(tmp_path / "map.jsonl"), "--output-dir", "out",
                        "--predictions", "r2", "--predictions", "nextham4", "--paired",
                        "--require-matched-inputs"])
    nextham_score.main()
    assert json.loads((tmp_path / "out/pairs.jsonl").read_text())["input_check"] == "registered"
    groups = json.loads((tmp_path / "out/summary.json").read_text())
    assert len(groups) == 2 and all(g["input_check"] == "registered" for g in groups)
