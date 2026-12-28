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


def set_cell(root, row, g, cell, site):
    with np.load(root / "l.npz", allow_pickle=True) as archive:
        labels = archive["graph"].item()[0]
    for graph in (g, labels):
        graph.cell = cell[None]
        graph.pos = graph.pos.to(cell)
        graph.pos[graph.atom_ids == 31] = site @ cell
        graph.nbr_shift = graph.cell_shift.to(cell) @ cell
    np.savez(root / "l.npz", graph={0: labels})
    row["labels_sha256"] = sha(root / "l.npz")


def wrap_sites(g, w):
    cell = g.cell[0]
    i, j = g.edge_index
    g.pos += w.to(cell) @ cell
    g.cell_shift += w[i] - w[j]
    g.nbr_shift = g.cell_shift.to(cell) @ cell


def arm(root, model, change=None, *, cell=None, site=None, wraps=None):
    root.mkdir()
    row, h = inputs(root, permute=change == "permute")
    source = dict(R2, model_id=model, checkpoint_id="frozen-" + model)
    with np.load(root / "g.npz", allow_pickle=True) as archive:
        g = archive["graph"].item()[0]
    if cell is not None:
        set_cell(root, row, g, cell, site)
    if wraps is not None:
        # inputs(permute=True) reverses the two stable atom IDs.
        wrap_sites(g, wraps.flip(0) if change == "permute" else wraps)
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
    elif change == "moments":
        np.save(root / "m.npy", -np.load(root / "m.npy"))
        row["moments_sha256"] = sha(root / "m.npy")
    elif change == "wrong-image":
        g.cell_shift[2:, 2] += torch.tensor([1, -1])
        g.nbr_shift = g.cell_shift.to(g.cell) @ g.cell[0]
    elif change == "padding":
        g.Hon0[0, 2] = 40.  # Padded slot of the first atom
    elif change == "wrap":
        wrap_sites(g, torch.tensor([[0, 0, 0], [1, 0, 0]]))
    elif change == "noninteger":
        g.pos[0, 0] += 1.1e-5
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
    options = {} if cell is None else dict(occupied=51, kpoints=[[.173, 0., 0.]], strict_spectrum=True)
    result = score_prediction(path, files.load_labels(FRAME), frame=FRAME, **options)
    assert result["input_status"] == "pinned"
    assert result["matrix"]["all"]["both"]["mae_ev"] == 0.
    return result, files


@pytest.mark.parametrize("change", ["h0", "sg", "image", "unit", "moments", "padding", "wrap",
                                    "permute", "legacy"])
def test_independent_registered_inputs(tmp_path, change):
    a, left = arm(tmp_path / "a", "r2", "legacy" if change == "legacy" else None)
    b, right = arm(tmp_path / "b", "nextham4", change)
    for key in ("label_sha256", "basis_id", "frame_id", "seed_id"):
        assert a[key] == b[key]
    assert (a["signed_moments_sha256"] != b["signed_moments_sha256"]) == (change == "moments")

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
            with pytest.raises(ValueError, match="H0/Sg|identity|magnetic"):
                reduce([a, b])
            with pytest.raises(ValueError, match="H0/Sg|identity|magnetic"):
                reduce([a, b], registration_for=registration)
            forged = dict(b, canonical_h0_sg_sha256=a["canonical_h0_sg_sha256"],
                          signed_moments_sha256=a["signed_moments_sha256"])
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


_TRICLINIC = [[16, 1, 1], [1, 32, 3], [4, 4, 32]]
_ORTHOGONAL = [[16, 0, 0], [0, 32, 0], [0, 0, 32]]
_SINGLE = [[0, 0, 1], [0, 0, 0]]
_MULTI = [[-2, 1, -3], [1, -1, 2]]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("cell,site,wraps,permute", [
    (_ORTHOGONAL, [0., 0., 0.], _SINGLE, False),
    (_TRICLINIC, [0., 0., 0.], _SINGLE, False),
    (_TRICLINIC, [0., 0., 0.], _MULTI, True),
    (_TRICLINIC, [.213, .14, 0.], _SINGLE, True),
    (_TRICLINIC, [.213, .14, 0.], _MULTI, False),
    (_TRICLINIC, [.213, .14, 2.e-4], _MULTI, True),
    (_TRICLINIC, [.213, .14, -2.e-4], _MULTI, True),
])
def test_equivalent_images_match_after_independent_registration(tmp_path, dtype, cell, site, wraps, permute):
    options = dict(cell=torch.tensor(cell, dtype=dtype), site=torch.tensor(site, dtype=dtype))
    a, left = arm(tmp_path / "a", "r2", **options)
    b, right = arm(tmp_path / "b", "nextham4", "permute" if permute else None,
                   wraps=torch.tensor(wraps), **options)
    assert left.pins["h0_sg_sha256"] != right.pins["h0_sg_sha256"]
    assert left.pins["input_map_sha256"] != right.pins["input_map_sha256"]
    assert a["seed_id"] == b["seed_id"] == "B1"
    assert a["spectrum"]["occupied"] == 51 and a["spectrum"]["points"][0]["k_frac"] == [.173, 0., 0.]
    for key in ("label_sha256", "basis_id", "frame_id", "spectrum", "signed_moments_sha256",
                "canonical_h0_sg_sha256"):
        assert a[key] == b[key], key

    def registration(row):
        return {"r2": left, "nextham4": right}[row["model_id"]]

    for reduce, count in ((pair_scores, 1), (aggregate_scores, 2)):
        result = reduce([a, b], registration_for=registration)
        assert len(result) == count and all(r["input_check"] == "registered" for r in result)


@pytest.mark.parametrize("change,error", [("wrong-image", "periodic images"), ("noninteger", "lattice wrap")])
def test_exact_images_and_cartesian_gate_remain_required(tmp_path, change, error):
    with pytest.raises(ValueError, match=error):
        arm(tmp_path / "bad", "r2", change, cell=torch.tensor(_TRICLINIC, dtype=torch.double),
            site=torch.zeros(3, dtype=torch.double), wraps=torch.tensor(_SINGLE))


@pytest.mark.parametrize("dtype,offset", [(torch.float32, 5.e-7), (torch.float64, 1.e-9)])
def test_resolved_positions_on_opposite_sides_keep_distinct_images(tmp_path, dtype, offset):
    row, _ = inputs(tmp_path)
    packet = registered(tmp_path, row).load_inputs(FRAME)
    g = packet.graph
    cell = torch.tensor(_TRICLINIC, dtype=dtype)
    g.cell = cell[None]
    g.nbr_shift = g.cell_shift.to(cell) @ cell
    g.pos = g.pos.to(cell)

    def identity(z):
        g.pos[0] = torch.tensor([.213, .14, z], dtype=dtype) @ cell
        return input_fingerprints(g, packet.moments)["canonical_h0_sg_sha256"]

    # Keep the integer image keys fixed to distinguish a real crossing.
    assert identity(-offset) == identity(-.25)
    assert identity(offset) == identity(.25)
    assert identity(-offset) != identity(offset)


def test_replay_exact_legacy_floor_without_rewriting_the_pin(tmp_path, monkeypatch):
    row, h = inputs(tmp_path)
    packet = registered(tmp_path, row).load_inputs(FRAME)
    g = packet.graph
    w = torch.tensor(_SINGLE)
    i, j = g.edge_index
    g.cell_shift += w[i] - w[j]
    g.nbr_shift = g.cell_shift.to(g.cell) @ g.cell[0]
    # The R2 floor on the low side of 1 uses the same keys as the interior of cell 0.
    g.pos[0] = .75 * g.cell[0, 2]
    legacy = input_fingerprints(g, packet.moments)["canonical_h0_sg_sha256"]
    g.pos[0] = g.cell[0, 2]
    np.savez(tmp_path / "g.npz", graph={0: g})

    solve = torch.linalg.solve

    def just_below(a, b):
        result = solve(a, b)
        if result.shape == (3, 2) and result[2, 0] == 1.:
            result[2, 0] = torch.nextafter(result[2, 0], result.new_tensor(0.))
        return result

    monkeypatch.setattr(torch.linalg, "solve", just_below)
    corrected = input_fingerprints(g, packet.moments)
    assert corrected["canonical_h0_sg_sha256"] == row["canonical_h0_sg_sha256"] != legacy
    row.update(graph_sha256=sha(tmp_path / "g.npz"), **corrected)
    row["canonical_h0_sg_sha256"] = legacy
    files = registered(tmp_path, row)
    path = tmp_path / "p.json"
    with pytest.warns(RuntimeWarning, match="R2 floor"):
        old = files.load_inputs(FRAME)
        store(path, old.graph, h, inputs=old)
    score = score_prediction(path, files.load_labels(FRAME), frame=FRAME)
    assert score["canonical_h0_sg_sha256"] == legacy
    assert score["input_map_sha256"] == files.pins["input_map_sha256"]
    with pytest.raises(ValueError, match="canonical_h0_sg_sha256"):
        registered(tmp_path, dict(row, canonical_h0_sg_sha256="f"*64)).load_inputs(FRAME)


# These pairs cover a face, a site just below it and two larger triclinic translations.
_WRAP_CASES = [
    (_TRICLINIC, [0., 0., 0.], [0, 0, 1]),
    (_TRICLINIC, [.213, .14, -3.e-7], [0, 0, 2]),
    ([[64, 1, 1], [1, 64, 38], [3, 1, 64]], [.14, .95, 0.], [0, 1, 1]),
    ([[30, 10, 13], [22, 25, 11], [5, 4, 33]], [.63, .1, 0.], [3, 3, 3]),
]


@pytest.mark.parametrize("cell,site,wrap", _WRAP_CASES)
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("change", [None, "permute", "h0", "sg", "moments"])
def test_registered_comparison_uses_the_verified_translation(tmp_path, cell, site, wrap, dtype, change):
    opts = dict(cell=torch.tensor(cell, dtype=dtype), site=torch.tensor(site, dtype=dtype))
    a, left = arm(tmp_path / "a", "r2", **opts)
    b, right = arm(tmp_path / "b", "nextham4", change, wraps=torch.tensor([wrap, [0, 0, 0]]), **opts)
    assert a["seed_id"] == b["seed_id"] == "B1"
    assert a["spectrum"]["occupied"] == 51 and a["spectrum"]["points"][0]["k_frac"] == [.173, 0., 0.]
    for key in ("frame_id", "label_sha256", "basis_id", "spectrum"):
        assert a[key] == b[key]
    assert (a["signed_moments_sha256"] != b["signed_moments_sha256"]) == (change == "moments")
    for key in ("input_map_sha256", "h0_sg_sha256"):
        assert left.pins[key] != right.pins[key]
    assert (left.pins["periodic_h0_sg_sha256"] != right.pins["periodic_h0_sg_sha256"]) == (
        change in ("h0", "sg"))

    def registration(row):
        return {"r2": left, "nextham4": right}[row["model_id"]]

    for reduce, count in ((pair_scores, 1), (aggregate_scores, 2)):
        if change in ("h0", "sg", "moments"):
            with pytest.raises(ValueError, match="H0/Sg|magnetic|identity"):
                reduce([a, b], registration_for=registration)
        else:
            rows = reduce([a, b], registration_for=registration)
            assert len(rows) == count and all(r["input_check"] == "registered" for r in rows)


def test_periodic_proof_preserves_winding_parallel_and_self_images():
    from torch_geometric.data import Data

    # Two components, a winding triangle, parallel 0->1 images and a 4->4 self image.
    edge = torch.tensor([[0, 1, 2, 0, 3, 4], [1, 2, 0, 1, 4, 4]])
    shifts = torch.zeros(6, 3, dtype=torch.long)
    shifts[2, 0], shifts[3, 1], shifts[5, 2] = 1, 1, 1
    cell = torch.diag(torch.tensor([16., 32., 32.]))
    g = Data(z=torch.ones(5, dtype=torch.long), atom_ids=torch.tensor([71, 6, 30, 15, 9]),
             pos=torch.arange(15.).reshape(5, 3), cell=cell[None],
             edge_index=torch.cat((edge, edge.flip(0)), dim=1),
             cell_shift=torch.cat((shifts, -shifts)), inv_edge_idx=(torch.arange(12) + 6) % 12,
             reference_unit="eV", h0_independent=True, reference_orbitals=torch.ones(5, 1, dtype=torch.bool),
             Hon0=torch.ones(5, 1), Sgon=torch.ones(5, 1), Hoff0=torch.ones(12, 1), Sgoff=torch.zeros(12, 1))

    def key():
        g.nbr_shift = g.cell_shift.float() @ cell
        return input_fingerprints(g, torch.ones(5))["periodic_h0_sg_sha256"]

    original = key()
    wrap_sites(g, torch.tensor([[2, 3, 0], [0, 0, 0], [-1, -1, 2], [0, 1, 2], [1, -1, 3]]))
    assert key() == original
    for index in (2, 3, 5):
        g.cell_shift[index, 0] += 1
        g.cell_shift[index + 6, 0] -= 1
        assert key() != original
        g.cell_shift[index, 0] -= 1
        g.cell_shift[index + 6, 0] += 1


def test_periodic_identity_comes_only_from_checked_registration(tmp_path, monkeypatch):
    from hamgnn.models.nextham import input_evidence

    row, _ = inputs(tmp_path)
    row["periodic_h0_sg_sha256"] = "a" * 64
    with pytest.raises(ValueError, match="periodic_h0_sg_sha256 mismatch"):
        registered(tmp_path, row).load_inputs(FRAME)

    a, left = arm(tmp_path / "a", "r2")
    b, right = arm(tmp_path / "b", "nextham4", "sg")
    b["periodic_h0_sg_sha256"] = left.pins["periodic_h0_sg_sha256"]

    def registration(row):
        return {"r2": left, "nextham4": right}[row["model_id"]]

    def offline(*args, **kwargs):
        pytest.fail("the reducers must not reopen any input files")

    monkeypatch.setattr(input_evidence, "pinned_bytes", offline)
    for reduce in (pair_scores, aggregate_scores):
        with pytest.raises(ValueError, match="H0/Sg|identity"):
            reduce([a, b], registration_for=registration)


def test_pre_r4_registrations_replay_with_their_original_proof(tmp_path):
    row, h = inputs(tmp_path)
    del row["periodic_h0_sg_sha256"]
    sources = [R2, dict(R2, model_id="nextham4", checkpoint_id="four")]
    row["external"] = [dict(s, h_sha256=physical_h_digest(h, "Hartree")) for s in sources]
    files = registered(tmp_path, row)
    packet = files.load_inputs(FRAME)
    assert "periodic_h0_sg_sha256" not in packet.pins
    scores = []
    for source in sources:
        path = tmp_path / (source["model_id"] + ".json")
        store(path, packet.graph, h, inputs=packet, source=source)
        scores.append(score_prediction(path, files.load_labels(FRAME), frame=FRAME))
    for reduce in (pair_scores, aggregate_scores):
        result = reduce(scores, registration_for=lambda row: files)
        assert all(r["input_check"] == "registered" for r in result)
