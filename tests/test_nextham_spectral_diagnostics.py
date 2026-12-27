# SPDX-License-Identifier: GPL-3.0-only
"""Nonorthogonal regression cases and independent generalized-eigenvalue oracles."""
import json

import numpy as np
import pytest
import scipy.linalg as la
import torch
from torch_geometric.data import Data

from examples.nextham_spectral_diagnostics import synthetic_case
from hamgnn.models.nextham.reciprocal import assemble_pair
from hamgnn.models.nextham.spectral_diagnostics import SpectralReference, diagnose
from hamgnn.models.nextham.spectral_diagnostics_metrics import overlap_ranks
from hamgnn.models.nextham.subspace import SubspaceReference


def _diagonal(up, down):
    return np.stack((np.diag(up), np.diag(down))).astype(np.float64)


def _solve(h, s):
    # The production implementation uses torch Cholesky and a Löwdin solve.
    values, vectors = zip(*(la.eigh(a, s, driver="gvd", lower=False) for a in h))
    return np.stack(values), np.stack(vectors)


def _counts(e, n):
    up = int((np.argsort(e, axis=None)[:n] < e.shape[1]).sum())
    return up, n - up


@pytest.mark.parametrize("case,gap,separation,leak", [
    ("plus", 1., 1., 0.), ("minus", .1, -.1, 1.), ("high", 1., 1., 0.),
])
def test_signed_rank_one_error(case, gap, separation, leak):
    t, h, s, n = synthetic_case(case)
    result = diagnose(t, h, s, occupied=n)
    assert result["rms_ev"] * 1e3 == pytest.approx(.714177849, abs=1e-9)
    assert result["frontier"] == [3, 18]
    assert result["overlap"]["condition_number"] == pytest.approx(1999.)
    row = result["rows"]["D0"]
    assert row["gap_ev"] == pytest.approx(gap, abs=1e-11)
    assert row["margin_ev"] == pytest.approx(gap, abs=1e-11)
    assert row["spin_up_range"] == [5, 5]
    assert row["wrong_up"] is False
    assert row["leakage"]["states"] == pytest.approx(leak, abs=1e-11)
    assert row["leakage"]["excess"] == pytest.approx(leak, abs=1e-11)
    assert result["edges"]["separation_ev"] == pytest.approx(separation, abs=1e-11)
    assert result["edges"]["narrow_separation_ev"] == pytest.approx(1.)
    assert result["edges"]["possible_miss"] == (case == "minus")
    expected = np.sort(_solve(h, s)[0], axis=None)
    np.testing.assert_allclose(result["predicted_levels_ev"], expected, rtol=0, atol=1e-11)
    trained = SubspaceReference(torch.from_numpy(t), torch.from_numpy(s), occupied=n, frontier=8)
    parity = trained.losses(torch.from_numpy(h))
    parity["frontier"] = trained.frontier_loss(torch.from_numpy(h))
    errors = result["block_errors"]
    assert errors["qq"]["entries"] == 50
    for key, value in parity.items():
        assert errors[key]["mse_ev2"] == pytest.approx(float(value), abs=2e-12)
    if case != "high":
        assert errors["qq"]["mse_ev2"] == pytest.approx(2.0402, abs=2e-12)
        for key in ("pp", "pq", "frontier"):
            assert errors[key]["mse_ev2"] < 1e-22
        assert result["overlap"]["amplification"] == pytest.approx(1000.)
    for key, item in result["overlap"]["cutoffs"].items():
        assert item["rank"] == int(key != "s4")
        for stage in ("raw", "lowdin"):
            assert sum(item[stage][k] for k in ("LL", "LR_RL", "RR")) == pytest.approx(1.)
    if case == "minus":
        assert result["edges"]["q"]["q_out"] == pytest.approx(1.)
        assert result["edges"]["q"]["dominant_ref_ranks"] == [20, 20]
        for name in ("s3_high", "s3_touch", "s4_remove", "D2", "D4"):
            assert result["rows"][name]["gap_ev"] == pytest.approx(.1)
        for name in ("s3_remove", "s2_remove", "D1", "D3"):
            assert result["rows"][name]["gap_ev"] == pytest.approx(1.)
        assert result["rows"]["D2"]["leakage"]["selected_q"] == 1
    json.dumps(result, allow_nan=False)


def test_zero_error_and_absent_metadata_are_explicit():
    t, h, s, n = synthetic_case("fixture")
    result = diagnose(t, h, s, occupied=n)
    for row in result["rows"].values():
        assert row["gap_ev"] == pytest.approx(2.)
        assert row["margin_ev"] == pytest.approx(2.)
        assert row["spin_up"] == 1
        assert row["leakage"]["states"] < 1e-24
        assert row["window"]["mae_ev"] < 1e-12
    assert result["overlap"]["amplification"] is None
    for item in result["overlap"]["cutoffs"].values():
        assert item["empty"] and item["rank"] == item["high_rank"] == 0
        assert item["raw"]["LL"] is None and item["lowdin"]["RR"] is None
    assert result["edges"]["p"]["orbitals"] is None
    assert result["edges"]["q"]["parts_ev"] is None
    assert result["states"][0]["orbitals"] is None


def test_complex_pq_alone_repels_the_edges_and_rotates_states():
    t = _diagonal([-1, 1], [-5, 4]).astype(complex)
    h = t.copy()
    h[0, 0, 1], h[0, 1, 0] = 2j, -2j
    result = diagnose(t, h, np.eye(2), occupied=2)
    for name in ("D0", "D3"):
        row = result["rows"][name]
        assert row["gap_ev"] == pytest.approx(2 * np.sqrt(5))
        assert row["margin_ev"] == pytest.approx(row["gap_ev"])
        assert row["spin_up"] == 1
        assert row["leakage"]["states"] == pytest.approx((1 - 1 / np.sqrt(5)) / 2)
    assert result["rows"]["D4"]["gap_ev"] == pytest.approx(2.)
    assert result["edges"]["separation_ev"] == pytest.approx(2.)


def test_wrong_spin_is_a_negative_margin_and_forces_one_state():
    t = _diagonal([-2, 3], [-1, 4])
    h = _diagonal([-2, -1.5], [-1, 4])
    result = diagnose(t, h, np.eye(2), occupied=2)
    row = result["rows"]["D0"]
    assert row["gap_ev"] == .5 and row["margin_ev"] == -.5
    assert row["spin_up"] == 2 and row["wrong_up"] and row["negative_margin"]
    assert row["leakage"]["up"] == row["leakage"]["spin_forced"] == 1
    assert row["leakage"]["down"] == row["leakage"]["excess"] == 0
    assert result["rows"]["D2"]["leakage"]["selected_q_by_spin"] == [1, 0]


def test_isospectral_swap_has_zero_rank_error_but_unit_leakage():
    t = _diagonal([-3, -1, 1, 3], [-4, -2, 2, 4])
    h = t.copy()
    h[0, 0, 0], h[0, 3, 3] = 3., -3.
    result = diagnose(t, h, np.eye(4), occupied=4, frontier=2)
    row = result["rows"]["D0"]
    assert row["window"]["mae_ev"] == row["gap_error_ev"] == row["margin_error_ev"] == 0.
    assert row["leakage"]["states"] == 1 and not row["wrong_up"]
    assert result["edges"]["possible_miss"]
    assert result["block_errors"]["frontier"]["mse_ev2"] == 0.


def test_shifted_masks_are_gauge_covariant_but_raw_pp_and_qq_are_not():
    t, h, s, n = synthetic_case("minus")
    base = SpectralReference(t, s, occupied=n, window=(5, 14))
    before = base.diagnose(h)
    after = base.diagnose(h + 2.5 * s)
    assert after["shift_ev"] - before["shift_ev"] == pytest.approx(2.5)
    for key in ("D0", "D1c", "D2c", "s3_remove_c", "s3_touch_c", "s3_high_c"):
        for field in ("gap_ev", "margin_ev"):
            assert after["rows"][key][field] == pytest.approx(before["rows"][key][field])
        assert after["rows"][key]["window"]["centered_mae_ev"] == pytest.approx(
            before["rows"][key]["window"]["centered_mae_ev"], abs=1e-10)
    # At +2.5 eV, 1 and 2 replace 0 and 1 as ranks 10 and 11 in D1.
    # The gap is accidentally unchanged, but a Q state has entered P.
    assert before["rows"]["D1"]["leakage"]["selected_q"] == 0
    assert after["rows"]["D1"]["leakage"]["selected_q"] == 1
    assert after["rows"]["D1"]["gap_ev"] == pytest.approx(1.)
    assert after["rows"]["D2"]["gap_ev"] == pytest.approx(2.4)
    half = base.diagnose(h + .5 * s)
    assert half["rows"]["D1"]["gap_ev"] == pytest.approx(.5)
    assert half["rows"]["D2"]["gap_ev"] == pytest.approx(.4)
    both = diagnose(t + 2.5 * s, h + 2.5 * s, s, occupied=n, window=(5, 14))
    assert both["edges"]["separation_ev"] == pytest.approx(before["edges"]["separation_ev"])
    assert both["shift_ev"] == pytest.approx(before["shift_ev"], abs=1e-11)


@pytest.mark.parametrize("ref_tied", [True, False])
@pytest.mark.parametrize("same_spin", [True, False])
def test_filling_ties_never_select_an_arbitrary_projector(ref_tied, same_spin):
    t = _diagonal([-3, -2, 1], [2, 3, 4])
    h = _diagonal([-3, 0, 5e-9], [1, 3, 4]) if same_spin else _diagonal([-3, 0, 2], [5e-9, 3, 4])
    if ref_tied:
        t, h = h, t
    result = diagnose(t, h, np.eye(3), occupied=2)
    row = result["rows"]["reference" if ref_tied else "D0"]
    assert row["ambiguous"]
    assert row["spin_up_range"] == ([2, 2] if same_spin else [1, 2])
    assert row["spin_up"] == (2 if same_spin else None)
    assert result["rows"]["D0"]["leakage"] is None
    assert result["rows"]["D0"]["historical_wrong_up"] is None
    assert result["rows"]["D0"]["wrong_up"] is (False if same_spin else None)
    if ref_tied:
        assert result["edges"] is None and "D2" not in result["rows"]
        assert (result["rows"]["D0"]["margin_ev"] is None) == (not same_spin)
    else:
        assert result["edges"] is not None
        assert result["rows"]["D4"]["leakage"] is None


def test_window_expands_both_spectra_and_keeps_reference_center_separate():
    t = _diagonal([-5, -2, -2, 1], [-4, 1, 2, 3])
    h = _diagonal([-6, -3, -2, 1], [-3, 1, 1, 4])
    result = diagnose(t, h, np.eye(4), occupied=4, window=(4, 5), frontier=1)
    assert result["frontier"] == [3, 6]
    assert result["shift_ranks"] == [3, 6]
    assert result["shift_ev"] == pytest.approx(-.25)
    row = result["rows"]["D0"]
    assert row["fixed_window"]["count"] == 2
    assert (row["window"]["first"], row["window"]["last"], row["window"]["count"]) == (2, 7, 6)
    assert row["window"]["mae_ev"] == pytest.approx(.5)


def test_low_and_high_ranks_expand_through_ties():
    s = np.array([.001, .001 + 4e-13, .06, 1., 1., 1.])
    selection = overlap_ranks(s, .001)
    assert selection["raw_rank"] == 1 and selection["rank"] == 2
    assert selection["high_rank"] == 3 and selection["rank_difference"] == 1
    assert overlap_ranks(s, 1.)["full"]
    assert overlap_ranks(s, .0001)["empty"]


def test_cluster_rotation_and_signed_real_space_expectations():
    t = _diagonal([-5, -2, -2, 3], [-4, 1, 2, 5]).astype(complex)
    labels = ["Cr-d", "Cr-f", "O-p", "Cl-p"]
    onsite = np.zeros_like(t)
    onsite[0, 1:3, 1:3] = [[1, .25j], [-.25j, -1]]
    near = np.zeros_like(t)
    near[0, 1:3, 1:3] = 2 * np.eye(2)
    far = -onsite - near / 2
    u = np.eye(4, dtype=complex)
    u[1:3, 1:3] = np.array([[1, 1j], [1j, 1]]) / np.sqrt(2.)
    # The perturbations sum to a scalar inside the tied occupied doublet.
    for basis in (np.eye(4), u):
        parts = {name: basis @ part @ basis.conj().T for name, part in
                 [("onsite", onsite), ("near", near), ("far", far)]}
        report = diagnose(t, t + sum(parts.values()), np.eye(4), occupied=4,
                          orbital_groups=labels, error_parts=parts)
        edge = report["edges"]["p"]
        assert edge["cluster_size"] == 2
        assert edge["parts_ev"] == pytest.approx(dict(onsite=0., near=2., far=-1.))
        assert edge["orbitals"] == pytest.approx(
            {"Cr-d": 0., "Cr-f": .5, "O-p": .5, "Cl-p": 0., "other": 0.})
        group = next(x for x in report["states"] if x["first"] == 3)
        assert group["last"] == 4 and group["dominant_ref_ranks"] == [3, 4]
        assert group["dominant_weight"] == pytest.approx(1.)


def test_non_gamma_directed_images_with_independent_phase_and_scipy():
    k = [.173, 0., 0.]
    phase = np.exp(2j * np.pi * k[0])
    graph = Data(z=torch.tensor([1, 1]), reference_unit="eV",
                 reference_orbitals=torch.ones((2, 1), dtype=torch.bool),
                 edge_index=torch.tensor([[0, 1, 0, 1], [1, 0, 1, 0]]),
                 cell_shift=torch.tensor([[0, 0, 0], [0, 0, 0], [1, 0, 0], [-1, 0, 0]]),
                 Son=torch.ones(2, 1, dtype=torch.double),
                 Soff=torch.tensor([[.05], [.05], [.25], [.25]], dtype=torch.double))
    target = torch.tensor([[-3., 1.], [2., -2.], [.3, .5], [.3, .5], [1., -.2], [1., -.2]],
                          dtype=torch.double).unsqueeze(-1)
    pred = target.clone()
    pred[4:, 0] += .4
    t, h, s = assemble_pair(graph, target, pred, k)
    assert s[0, 1].item() == pytest.approx(.05 + .25 * phase)
    assert h[0, 1, 0].item() == pytest.approx(.3 + 1.4 * phase.conjugate())
    result = diagnose(t, h, s, occupied=2)
    np.testing.assert_allclose(result["predicted_levels_ev"],
                               np.sort(_solve(h.numpy(), s.numpy())[0], axis=None), atol=1e-12, rtol=0)
    pred[4, 0] += .02
    with pytest.raises(ValueError, match="Hermitian"):
        assemble_pair(graph, target, pred, k)
    graph.cell_shift[-1, 0] = 2
    with pytest.raises(ValueError):
        assemble_pair(graph, target, target, k)


def _random_pencil(seed, d):
    rng = np.random.default_rng(seed)

    def complex_matrix():
        return rng.normal(size=(d, d)) + 1j * rng.normal(size=(d, d))

    def spin_pair():
        data = np.stack([complex_matrix(), complex_matrix()])
        return (data + data.conj().transpose(0, 2, 1)) / 2

    v = np.linalg.qr(complex_matrix())[0]
    s = (v * np.geomspace(.0007, 2., d)) @ v.conj().T
    t = spin_pair()
    return t, t + .3 * spin_pair(), s


@pytest.mark.parametrize("dim,n", [(1, 1), (3, 1), (3, 5), (5, 4), (5, 6)])
def test_complex_generalized_oracle_with_unequal_or_empty_spin_blocks(dim, n):
    t, h, s = _random_pencil(n, dim)
    target, u = _solve(t, s)
    prediction, c = _solve(h, s)
    counts = _counts(target, n)
    current = _counts(prediction, n)
    expected_leak = sum(la.norm(a[:, p:].conj().T @ s @ b[:, :q], "fro")**2
                        for a, b, p, q in zip(u, c, counts, current))
    result = diagnose(t, h, s, occupied=n)
    assert result["rows"]["D0"]["spin_up"] == current[0]
    assert result["rows"]["D0"]["leakage"]["states"] == pytest.approx(expected_leak, abs=1e-9)
    assert result["block_errors"]["pq"]["entries"] == sum(p * (dim - p) for p in counts)
    # Build P and Q *in PAO space*. This independently checks every DFT mask.
    left = np.stack([s @ v[:, :p] @ v[:, :p].conj().T for v, p in zip(u, counts)])
    right = np.eye(dim) - left
    pp = left @ (h - t) @ left.conj().transpose(0, 2, 1)
    qq = right @ (h - t) @ right.conj().transpose(0, 2, 1)
    for key, hybrid in (("D0", h), ("D1", t + pp), ("D2", t + qq),
                        ("D3", h - pp - qq), ("D4", t + pp + qq)):
        values = _solve(hybrid, s)[0]
        joint = np.sort(values, axis=None)
        expected_gap = joint[n] - joint[n - 1]
        expected_margin = (min(e[p] for e, p in zip(values, counts) if p < dim)
                           - max(e[p - 1] for e, p in zip(values, counts) if p))
        row = result["rows"][key]
        assert row["gap_ev"] == pytest.approx(expected_gap, abs=1e-7)
        assert row["margin_ev"] == pytest.approx(expected_margin, abs=1e-7)
        assert row["spin_up"] == _counts(values, n)[0]


def test_d5_matches_full_pao_pencils_and_mixed_term_norms():
    t, h, s = _random_pencil(781, 5)
    result = diagnose(t, h, s, occupied=5)
    w, v = la.eigh(s)
    lo = w <= 1.e-3 * w[-1]
    hi = np.arange(len(w)) >= len(w) - lo.sum()
    assert lo.sum() == 1
    primary = result["overlap"]["cutoffs"]["s3"]
    diff = h - t
    raw = v.conj().T @ diff @ v
    for key, x in (("raw", raw), ("lowdin", raw / np.sqrt(np.outer(w, w)))):
        sq = abs(x)**2
        assert primary[key]["LR_RL"] == pytest.approx(sq[:, lo[:, None] != lo].sum() / sq.sum())
    for label, excluded in (("remove", lo), ("touch", lo), ("high", hi)):
        r = v[:, ~excluded] @ v[:, ~excluded].conj().T
        for centered in (False, True):
            c = result["shift_ev"] if centered else 0.
            keep = r @ (diff - c * s) @ r
            matrix = h - keep if label == "touch" else t + keep + c * s
            e, _ = _solve(matrix, s)
            gap = np.diff(np.sort(e, axis=None))[4]
            name = "s3_" + label + ("_c" if centered else "")
            assert result["rows"][name]["gap_ev"] == pytest.approx(gap, abs=1e-7)


@pytest.mark.parametrize("bad", ["singular", "indefinite", "S_anti", "pred_anti", "ref_anti",
                                 "infinity", "nan", "low_precision", "shape", "spins"])
def test_invalid_native_matrices_are_rejected_without_repair(bad):
    t, h, s, n = synthetic_case("fixture")
    if bad == "singular":
        s[:] = 1.
    elif bad == "indefinite":
        s[0, 0] = -1.
    elif bad == "S_anti":
        s[0, 1] += 1e-6
    elif bad == "pred_anti":
        h[0, 0, 1] += 1e-6
    elif bad == "ref_anti":
        t[1, 1, 0] += 1e-6
    elif bad == "infinity":
        s[0, 0] = np.inf
    elif bad == "nan":
        h[0, 0, 1] = np.nan
    elif bad == "low_precision":
        h = h.astype(np.float32)
    elif bad == "shape":
        s = np.stack([s, s])
    elif bad == "spins":
        h = h[:1]
    original = [x.copy() for x in (t, h, s)]
    with pytest.raises(ValueError):
        diagnose(t, h, s, occupied=n)
    for actual, expected in zip((t, h, s), original):
        np.testing.assert_equal(actual, expected)


@pytest.mark.parametrize("options", [{"occupied": True}, {"occupied": 0}, {"occupied": 4},
                                     {"occupied": 2, "frontier": 3}, {"occupied": 2, "window": [1, 2]},
                                     {"occupied": 2, "orbital_groups": ["Cr-f"]}])
def test_invalid_ranges_and_labels(options):
    t, h, s, _ = synthetic_case("fixture")
    with pytest.raises(ValueError):
        diagnose(t, h, s, **options)


def test_inconsistent_parts_and_reuse_after_failure():
    t, h, s, n = synthetic_case("minus")
    ref = SpectralReference(t, s, occupied=n)
    with pytest.raises(ValueError, match="parts_reconstruction"):
        ref.diagnose(h, error_parts=dict.fromkeys(("onsite", "near", "far"), np.zeros_like(h)))
    assert ref.diagnose(h)["edges"]["possible_miss"]
    assert ref.diagnose(t)["rows"]["D0"]["leakage"]["states"] < 1e-20


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_complex128_matches_cpu():
    t, h, s = _random_pencil(779, 7)
    cpu = diagnose(t, h, s, occupied=6)
    gpu = diagnose(*(torch.tensor(x, device="cuda") for x in (t, h, s)), occupied=6)
    for name, row in cpu["rows"].items():
        other = gpu["rows"][name]
        for field in ("gap_ev", "margin_ev"):
            assert other[field] == pytest.approx(row[field], abs=1e-7)
        assert other["leakage"]["states"] == pytest.approx(row["leakage"]["states"], abs=1e-8)
