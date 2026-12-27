# SPDX-License-Identifier: GPL-3.0-only
"""Hand-checkable real-space and generalized eigenvalue comparisons."""
import pytest
import torch
from torch_geometric.data import Data

from hamgnn.models.nextham.scoring import score_prediction
from hamgnn.utils.constants import au2ang
from test_nextham_inference_io import FRAME, R2, store


def line():
    # One active orbital on each atom. Reverse pairs at 3, 4 and 7 Angstrom,
    # the last pair being translated self images of atom 0.
    cell = torch.eye(3, dtype=torch.float64) * (7 / au2ang)
    shifts = torch.tensor([[0, 0, 0], [0, 0, 0], [-1, 0, 0], [1, 0, 0],
                           [-1, 0, 0], [1, 0, 0]])
    return Data(z=torch.tensor([1, 2]), reference_orbitals=torch.ones(2, 1, dtype=torch.bool),
                edge_index=torch.tensor([[0, 1, 0, 1, 0, 0], [1, 0, 1, 0, 0, 0]]),
                cell=cell, cell_shift=shifts, nbr_shift=shifts.double() @ cell,
                pos=torch.tensor([[0., 0., 0.], [3 / au2ang, 0., 0.]], dtype=torch.float64),
                inv_edge_idx=torch.tensor([1, 0, 3, 2, 5, 4]), reference_unit="eV",
                Hon=torch.zeros(2, 2, 1, dtype=torch.float64),
                Hoff=torch.zeros(6, 2, 1, dtype=torch.float64))


def test_physical_blocks_from_two_models_and_known_errors(tmp_path):
    g = line()
    h = torch.cat((g.Hon, g.Hoff))
    h[2:4, 0] = 2.
    h[2:4, 1] = -1.
    reports = []
    for source in (R2, dict(R2, model_id="nextham4", checkpoint_id="other")):
        path = tmp_path / (source["model_id"] + ".json")
        store(path, g, h, unit="eV", source=source)
        reports.append(score_prediction(path, g, frame=FRAME, source=source))
    a, b = reports
    assert a["matrix"] == b["matrix"]
    m = a["matrix"]
    assert [m[k]["both"]["count"] for k in ("onsite", "near", "far")] == [4, 4, 8]
    assert m["onsite"]["both"]["mae_ev"] == m["far"]["both"]["rmse_ev"] == 0.
    assert m["near"]["up"]["mean_error_ev"] == 2.
    assert m["near"]["down"]["mean_error_ev"] == -1.
    assert m["near"]["C"]["mae_ev"] == .5
    assert m["near"]["D"]["mae_ev"] == 1.5
    total = m["all"]["both"]
    assert total["count"] == 16 and total["abs_sum_ev"] == 6 and total["signed_sum_ev"] == 2
    assert total["mae_ev"] == 6 / 16 and total["rmse_ev"] == pytest.approx((10 / 16)**.5)
    assert total["max_abs_ev"] == total["p95_abs_ev"] == 2.


def dimer():
    # Two active orbitals, shared S with eigenvalues 1.2 and .8.
    u = torch.tensor([[1., 1.], [1., -1.]], dtype=torch.float64) / (2**.5)
    energies = torch.tensor([[-2., 1.], [-1., 2.]], dtype=torch.float64)
    h = u @ torch.diag_embed(energies * energies.new_tensor([1.2, .8])) @ u.T
    return Data(z=torch.tensor([1]), pos=torch.zeros(1, 3), cell=10 * torch.eye(3),
                reference_orbitals=torch.ones(1, 2, dtype=torch.bool),
                edge_index=torch.empty(2, 0, dtype=torch.long),
                inv_edge_idx=torch.empty(0, dtype=torch.long),
                cell_shift=torch.empty(0, 3, dtype=torch.long), nbr_shift=torch.empty(0, 3),
                reference_unit="eV", Hon=h.reshape(1, 2, 4), Hoff=h.new_empty(0, 2, 4),
                Son=h.new_tensor([[1., .2, .2, 1.]]), Soff=h.new_empty(0, 4))


def test_analytic_dimer_and_independent_kpair_read(tmp_path):
    import hashlib
    import json

    import numpy as np
    from scipy.linalg import eigvalsh

    g = dimer()
    path = tmp_path / "dimer.json"
    store(path, g, unit="eV", source=dict(model_id="fixture", seed_id="s0", checkpoint_id="analytic"))
    row = score_prediction(path, g, frame=FRAME, occupied=2, kpair_dir=tmp_path / "pairs")
    assert row["matrix"]["near"]["both"]["count"] == 0
    assert row["matrix"]["far"]["up"]["mae_ev"] is None
    assert row["matrix"]["onsite"]["both"]["count"] == 8
    point, = row["spectrum"]["points"]
    assert point["reference_gap_ev"] == pytest.approx(2., abs=1e-12)
    assert point["prediction_gap_ev"] == pytest.approx(2., abs=1e-12)
    assert point["margin_ev"] == pytest.approx(2., abs=1e-12)
    assert point["edge_rmse_ev"] == point["gap_error_ev"] == 0.
    assert point["reference_up"] == point["prediction_up"] == [1, 1]
    header, = (tmp_path / "pairs").glob("*.json")
    meta = json.loads(header.read_text(encoding="utf-8"))
    assert meta["schema"] == "nhg-kpair-v1" and meta["phase"] == "+2pi"
    assert meta["model_id"] == "fixture" and meta["basis_id"] == row["basis_id"]
    assert meta["unit"] == "eV" and meta["spin_order"] == ["up", "down"]
    assert meta["occupied"] == 2 and meta["k_frac"] == [0., 0., 0.]
    payload = header.with_suffix(".npz")
    assert hashlib.sha256(payload.read_bytes()).hexdigest() == meta["npz_sha256"]
    with np.load(payload, allow_pickle=False) as a:
        assert set(a.files) == {"H_ref", "H_pred", "S"}
        assert all(v.dtype == np.float64 for v in a.values())
        assert np.array_equal(a["H_ref"], a["H_pred"])
        levels = [eigvalsh(h, a["S"]) for h in a["H_ref"]]
        np.testing.assert_allclose(levels, [[-2., 1.], [-1., 2.]], atol=1e-12, rtol=0.)


def test_missing_overlap_and_ambiguous_occupations(tmp_path):
    g = dimer()
    g.Hon.zero_()
    path = tmp_path / "tie.json"
    store(path, g, unit="eV")
    point, = score_prediction(path, g, frame=FRAME, occupied=2)["spectrum"]["points"]
    assert point["reference_up"] == point["prediction_up"] == [0, 2]
    assert point["margin_ev"] is point["edge_rmse_ev"] is None
    assert point["prediction_gap_ev"] == point["reference_gap_ev"] == 0.
    g.Sgon, g.Sgoff = g.Son, g.Soff
    del g.Son, g.Soff
    result = score_prediction(path, g, frame=FRAME, occupied=2)
    assert result["spectrum"]["status"] == "unavailable"
    assert result["matrix"]["all"]["both"]["mae_ev"] == 0.
    with pytest.raises(ValueError, match="physical"):
        score_prediction(path, g, frame=FRAME, occupied=2, strict_spectrum=True)


@pytest.mark.parametrize("triclinic", [False, True])
def test_alignment_units_nonzero_phase_and_wrap(tmp_path, triclinic):
    import numpy as np
    from hamgnn.models.overlap_reference import HARTREE_TO_EV

    g = line()
    if triclinic:
        # Keep the physical x bonds fixed, and wrap through two skew lattice vectors.
        g.cell[1, 0], g.cell[2, 0], g.cell[2, 1] = 2.4, -1.3, .8
    g.atom_ids = torch.tensor([81, 42])
    g.Hon[:, :, 0] = g.Hon.new_tensor([[-2., -1.], [1., 3.]])
    g.Hoff[:, 0, 0] = g.Hoff.new_tensor([.2, .2, .4, .4, .8, .8])
    g.Son, g.Soff = g.Hon.new_ones(2, 1), g.Hoff.new_zeros(6, 1)
    g.Sgoff = g.Soff + 100.  # Would make the overlap indefinite if used.
    other = g.clone()
    wrap = torch.tensor([[0, 1, 0], [1, 0, -1]])
    i, j = g.edge_index
    other.pos += wrap.double() @ other.cell
    other.cell_shift += wrap[i] - wrap[j]
    other.nbr_shift = other.cell_shift.double() @ other.cell
    order = torch.tensor([0, 4, 1, 3, 5, 2])
    other.edge_index = 1 - g.edge_index[:, order]
    other.inv_edge_idx = order.argsort()[other.inv_edge_idx[order]]
    for key in ("pos", "atom_ids", "z", "Hon", "reference_orbitals"):
        other[key] = other[key].flip(0)
    for key in ("cell_shift", "nbr_shift", "Hoff"):
        other[key] = other[key][order]
    path = tmp_path / "reordered.json"
    h = torch.cat((other.Hon, other.Hoff)) / HARTREE_TO_EV
    store(path, other, h)
    points = [[0, 0, 0], [.25, 0, 0], [-.25, 0, 0]]
    result = score_prediction(path, g, frame=FRAME, occupied=2, kpoints=points,
                              kpair_dir=tmp_path / "k")
    assert result["matrix"]["all"]["both"]["max_abs_ev"] < 1e-12
    for point in result["spectrum"]["points"]:
        assert abs(point["gap_error_ev"]) < 1e-12
        assert point["edge_rmse_ev"] < 1e-12
    with np.load(tmp_path / "k/k0001.npz", allow_pickle=False) as positive, \
            np.load(tmp_path / "k/k0002.npz", allow_pickle=False) as negative:
        assert positive["H_ref"].dtype == np.complex128
        assert positive["H_ref"][0, 0, 1] == pytest.approx(.2 - .4j, abs=1e-12)
        assert positive["H_ref"][0, 0, 0] == pytest.approx(-2., abs=1e-12)
        np.testing.assert_allclose(positive["H_ref"], negative["H_pred"].conj(), atol=1e-12, rtol=0.)
        np.testing.assert_array_equal(positive["S"], np.eye(2))
    with np.load(tmp_path / "k/k0000.npz", allow_pickle=False) as gamma:
        assert gamma["H_pred"][0, 0, 0] == pytest.approx(-.4, abs=1e-12)
    del g.atom_ids
    with pytest.raises(ValueError, match="identity"):
        score_prediction(path, g, frame=FRAME)


def test_mismatched_labels(tmp_path):
    g = line()
    path = tmp_path / "prediction.json"
    store(path, g, unit="eV")
    for key, value in (("cell", 1.1*g.cell), ("inv_edge_idx", g.inv_edge_idx.flip(0)),
                       ("z", g.z.flip(0)), ("pos", g.pos.flip(0)), ("reference_unit", "Rydberg"),
                       ("spin_order", ["down", "up"]), ("frame_id", "elsewhere"),
                       ("reference_orbitals", torch.ones(2, 2, dtype=torch.bool))):
        bad = g.clone()
        bad[key] = value
        with pytest.raises(ValueError):
            score_prediction(path, bad, frame=FRAME)
    for shorten in (True, False):
        bad = g.clone()
        if shorten:
            bad.edge_index = bad.edge_index[:, :4]
            for key in ("inv_edge_idx", "cell_shift", "nbr_shift", "Hoff"):
                bad[key] = bad[key][:4]
        else:
            bad.cell_shift[2:4] *= 2
            bad.nbr_shift[2:4] *= 2
        with pytest.raises(ValueError, match="images"):
            score_prediction(path, bad, frame=FRAME)


def test_distinguish_pooled_frame_parent_and_seed_means(tmp_path):
    from hamgnn.models.nextham.scoring import aggregate_scores

    rows = []
    for seed, offsets in (("B1", [1., 3., 7.]), ("B2", [2., 2., 2.])):
        for index, error in enumerate(offsets):
            g = dimer() if index == 1 else line()
            g.Hon.zero_()
            frame = dict(FRAME, frame_id=f"f{index}", parent_id=f"p{index//2}")
            path = tmp_path / f"{seed}-{index}.json"
            source = dict(R2, seed_id=seed, checkpoint_id=f"weights-{seed}")
            store(path, g, torch.cat((g.Hon, g.Hoff)) + error, frame=frame, source=source, unit="eV")
            rows.append(score_prediction(path, g, frame=frame))
    summary, = aggregate_scores(reversed(rows))
    all_both = summary["matrix"]["all"]["both"]
    assert all_both["pooled"]["count"] == 80
    assert all_both["pooled"]["mae_ev"] == 232 / 80
    assert all_both["equal_frame"]["mae_ev"] == pytest.approx(17 / 6)
    assert all_both["equal_parent_seed"]["mae_ev"] == 3.25
    assert summary["matrix"]["near"]["up"]["contributing_frames"] == 4
    for duplicate in (rows[0], dict(rows[0], checkpoint_id="other"), dict(rows[0], parent_id="p2")):
        with pytest.raises(ValueError):
            aggregate_scores([*rows, duplicate])


def test_signed_margin_and_uncentered_matrix_at_a_crossing(tmp_path):
    g = dimer()
    g.Son = torch.eye(2, dtype=torch.float64).reshape(1, 4)
    g.Hon = g.Son[:, None] * g.Hon.new_tensor([[-1.], [1.]])
    path = tmp_path / "crossing.json"
    store(path, g, g.Hon.flip(1) + .25 * g.Son[:, None], unit="eV")
    row = score_prediction(path, g, frame=FRAME, occupied=2)
    p, = row["spectrum"]["points"]
    assert p["reference_up"] == [2, 2] and p["prediction_up"] == [0, 0]
    assert p["margin_ev"] == -2 and p["reference_gap_ev"] == p["prediction_gap_ev"] == 2
    assert p["edge_rmse_ev"] == 2
    assert row["matrix"]["onsite"]["both"]["mean_error_ev"] == .125


@pytest.mark.parametrize("bad", [
    dict(occupied=True), dict(occupied=4), dict(kpoints=[]), dict(kpoints=[[.2, True, 0]]),
    dict(kpoints=[[0, 0, 0]] * 2), dict(kpoints=[[0, 0, float("nan")]]),
    dict(occupied=None, strict_spectrum=True), dict(degeneracy_tol=float("inf")),
])
def test_invalid_spectral_requests(tmp_path, bad):
    g = dimer()
    path = tmp_path / "bad.json"
    store(path, g, unit="eV")
    with pytest.raises(ValueError):
        score_prediction(path, g, frame=FRAME, **dict(dict(occupied=2), **bad))


def test_invalid_physical_overlap_is_not_repaired(tmp_path):
    g = dimer()
    path = tmp_path / "bad.json"
    store(path, g, unit="eV")
    g.Son[0, 0] = -1.
    with pytest.raises(ValueError, match="positive definite"):
        score_prediction(path, g, frame=FRAME, occupied=2)
