# SPDX-License-Identifier: GPL-3.0-only
"""Regression oracles for boundary clusters, count certainty and event definitions."""
import json

import numpy as np
import pytest
import scipy.linalg as la
import torch

from examples.nextham_spectral_diagnostics import synthetic_case
from examples.nextham_spectral_diagnostics_controls import controls
from hamgnn.models.nextham.band_edges import band_edges
from hamgnn.models.nextham.spectral_diagnostics import diagnose
from hamgnn.models.nextham.spectral_diagnostics_metrics import Levels, overlap_ranks, rank_windows
from hamgnn.models.nextham.subspace import SubspaceReference


def _diagonal(up, down):
    return np.stack([np.diag(up), np.diag(down)]).astype(float)


def _boundary(angle=0, scale=1., ratio=.001):
    theta = np.deg2rad(angle)
    c, s = np.cos(theta), np.sin(theta)
    rotation = np.array([[c, -s], [s, c]])
    metric = np.diag([ratio, 1.])
    t = _diagonal([10, -2], [3, -1]) @ metric
    h = _diagonal([-1.1, -2], [3, -1]) @ metric
    return tuple(scale * (rotation @ a @ rotation.T) for a in (t, h, metric))


@pytest.mark.parametrize("angle", [0., 5., 15., 40., 57., 90.])
@pytest.mark.parametrize("scale", [1., .03125, 1024.])
def test_borderline_selection_and_both_controls_survive_congruence(angle, scale):
    t, h, s = _boundary(angle, scale)
    originals = [m.copy() for m in (t, h, s)]
    report = diagnose(t, h, s, occupied=2)
    sel = report["overlap"]["cutoffs"]["s3"]
    assert sel["raw_rank"] in (0, 1)  # LAPACK roundoff is allowed to differ
    assert sel["distance_to_threshold"] <= 1e-12
    assert sel["boundary_cluster"]["first"] == sel["boundary_cluster"]["last"] == 1
    assert sel["rank"] == sel["high_rank"] == 1
    assert sel["rank_sensitive"] and sel["outcome_sensitive"]
    assert not sel["rank_mismatch"]
    alt = sel["excluded"]
    assert alt["empty"] and alt["rank"] == alt["high_rank"] == 0
    assert "remove" in sel["sensitive_rows"]
    assert "high" not in sel["sensitive_rows"]
    rows = report["rows"]
    assert rows["D0"]["gap_ev"] == pytest.approx(.1, abs=1e-10)
    assert rows["s3_remove"]["gap_ev"] == pytest.approx(4., abs=1e-10)
    for selection, gap, leak in ((sel, 4., 0.), (alt, .1, 1.)):
        modes = selection["rows"]
        assert set(modes) == {"remove", "high", "touch", "remove_c", "high_c", "touch_c"}
        assert rows[modes["remove"]]["gap_ev"] == pytest.approx(gap, abs=1e-10)
        assert rows[modes["remove"]]["leakage"]["states"] == pytest.approx(leak, abs=1e-10)
        assert rows[modes["high"]]["gap_ev"] == pytest.approx(.1, abs=1e-10)
        assert rows[modes["touch"]]["gap_ev"] == pytest.approx(4.1 - gap, abs=1e-10)
    for m, original in zip((t, h, s), originals):
        np.testing.assert_array_equal(m, original)
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("offset,raw,rank,border", [
    (-2.e-12, 1, 1, False), (-.5e-12, 1, 1, True), (0., 1, 1, True),
    (.5e-12, 0, 1, True), (2.e-12, 0, 0, False),
])
def test_threshold_neighborhood_including_raw_zero(offset, raw, rank, border):
    ratio = .001 + offset
    sel = overlap_ranks(np.array([ratio, 1.]), .001)
    assert (sel["raw_rank"], sel["rank"], sel["rank_sensitive"]) == (raw, rank, border)
    assert sel["distance_to_threshold"] == pytest.approx(abs(offset), abs=1e-18)
    t, h, s = _boundary(ratio=ratio)
    report = diagnose(t, h, s, occupied=2)
    assert report["rows"]["s3_remove"]["gap_ev"] == pytest.approx(4. if rank else .1)
    assert ("s3_remove_exclude" in report["rows"]) == border


@pytest.mark.parametrize("key,cut", [("s4", 1e-4), ("s3", 1e-3), ("s2", 1e-2)])
def test_full_threshold_cluster_and_independently_matched_high_tail(key, cut):
    # The last member is farther than 1e-12 from the cutoff but tied by adjacency.
    s = np.array([cut / 2, cut + .3e-12, cut + 1.2e-12, .1, .2, 1., 1.])
    levels = _diagonal([-7, -5, -3, -1, 1, 3, 5], [-6, -4, -2, 0, 2, 4, 6])
    h = levels * s
    result = diagnose(h, h, np.diag(s), occupied=6)
    item = result["overlap"]["cutoffs"][key]
    assert item["raw_rank"] == 1 and item["rank"] == 3
    assert item["boundary_cluster"]["first"] == 2 and item["boundary_cluster"]["last"] == 3
    assert item["high_rank"] == 3 and not item["rank_mismatch"]
    assert item["excluded"]["rank"] == 1 and item["excluded"]["high_rank"] == 2
    assert item["excluded"]["rank_mismatch"] and item["excluded"]["rank_difference"] == 1
    assert item["rank_sensitive"] and not item["outcome_sensitive"]
    for control in (item, item["excluded"]):
        assert control["rows"]["high"] in result["rows"]
        assert result["rows"][control["rows"]["remove"]]["gap_ev"] == pytest.approx(1.)


def test_same_spin_tie_certifies_conflict_without_a_unique_projector():
    ref = _diagonal([-3, 1, 2], [-2, 4, 5])
    pred = _diagonal([-3, 0, 0], [1, 4, 5])
    result = diagnose(ref, pred, np.eye(3), occupied=2)
    row = result["rows"]["D0"]
    assert result["rows"]["reference"]["spin_up_range"] == [1, 1]
    assert row["spin_up_range"] == [2, 2] and row["count_certain"]
    assert row["ambiguous"] and not row["projector_unique"]
    assert row["definite_count_conflict"] and row["wrong_up"]
    assert row["margin_ev"] == -1. and row["negative_margin"]
    assert row["historical_wrong_up"] is row["historical_negative_margin"] is None
    assert row["leakage"] is None and result["events"]["leakage_event"] is None


@pytest.mark.parametrize("ref_tied", [False, True])
def test_cross_spin_overlapping_ranges_do_not_prove_a_conflict(ref_tied):
    ref = _diagonal([-3, 1, 2], [-2, 4, 5])
    pred = _diagonal([-3, 0, 2], [4e-9, 4, 5])
    if ref_tied:
        pred, ref = ref, pred
    row = diagnose(ref, pred, np.eye(3), occupied=2)["rows"]["D0"]
    assert not row["definite_count_conflict"] and row["wrong_up"] is None
    assert row["leakage"] is None
    if ref_tied:
        assert row["margin_ev"] is row["negative_margin"] is None
    else:
        assert row["spin_up_range"] == [1, 2] and not row["count_certain"]
        assert row["margin_ev"] == pytest.approx(-4e-9, abs=1e-15)
        assert row["negative_margin"]


def test_disjoint_intervals_even_when_predicted_count_varies():
    ref = _diagonal([3, 4, 5], [-3, -1, 1])
    pred = _diagonal([-3, 0, 2], [0, 4, 5])
    row = diagnose(ref, pred, np.eye(3), occupied=2)["rows"]["D0"]
    assert row["spin_up_range"] == [1, 2] and row["spin_up"] is None
    assert row["definite_count_conflict"] and row["wrong_up"]
    assert row["leakage"] is None


@pytest.mark.parametrize("same_spin", [True, False])
@pytest.mark.parametrize("delta", [0., .5e-8, 1e-8, 1.5e-8, 5e-7])
def test_tolerance_parity_with_existing_spin_solver(delta, same_spin):
    h = _diagonal([0, delta], [1, 2]) if same_spin else _diagonal([0, 1], [delta, 2])
    result = diagnose(h, h, np.eye(2), occupied=1)
    row = result["rows"]["D0"]
    assert row["ambiguous"] == (delta <= 1.e-8)
    expected = [1, 1] if same_spin or delta > 1.e-8 else [0, 1]
    assert row["spin_up_range"] == expected
    assert (row["leakage"] is None) == (delta <= 1.e-8)
    assert (row["margin_ev"] is None) == (expected == [0, 1])
    if expected == [1, 1]:
        assert row["margin_ev"] == pytest.approx(delta, abs=1e-15)
    solver = SubspaceReference(torch.from_numpy(h), torch.eye(2, dtype=torch.double), occupied=1)
    assert list(solver.target_spectrum.spin_up_range) == expected


def test_looser_standalone_tolerance_changes_the_admissible_filling():
    h = _diagonal([-1, 1], [-1 + 5e-7, 2])
    result = diagnose(h, h, np.eye(2), occupied=1)["rows"]["D0"]
    assert result["spin_up_range"] == [1, 1]
    assert result["margin_ev"] == pytest.approx(5.e-7, abs=1e-15)
    e = torch.tensor(np.diagonal(h, axis1=1, axis2=2))
    assert band_edges(e, e, 1, 1e-6).margin_ev is None
    loose = SubspaceReference(torch.tensor(h), torch.eye(2, dtype=torch.double),
                              occupied=1, degeneracy_tol=1e-6)
    assert loose.target_spectrum.spin_up_range == (0, 1)


@pytest.mark.parametrize("name,sep,leak,risk,event", [
    ("strong-pq", 2., 1 - 1 / np.sqrt(5), False, True),
    ("inverted-qq", -1., .5 * (1 - 7 / np.sqrt(85)), True, False),
])
def test_independent_risk_and_leakage_labels(name, sep, leak, risk, event):
    t, h, s, n = synthetic_case(name)
    result = diagnose(t, h, s, occupied=n)
    assert result["edges"]["separation_ev"] == pytest.approx(sep)
    e, v = zip(*(la.eigh(a, s) for a in h))
    up = int(np.count_nonzero(np.argsort(e, axis=None)[:n] < len(s)))
    p = 1 if name == "strong-pq" else 2
    projected = sum(la.norm(y[q:, :m], "fro")**2 for y, q, m in zip(v, (p, n-p), (up, n-up)))
    assert projected == pytest.approx(leak, abs=1e-13)
    assert result["rows"]["D0"]["leakage"]["states"] == pytest.approx(leak, abs=1e-13)
    assert result["events"]["projected_risk"] is risk
    assert result["events"]["leakage_event"] is event


def test_confusion_tables_are_computed_separately_and_keep_the_original_cohort():
    result = controls()
    assert len(result["original"]) == 9 and len(result["additional"]) == 2
    assert all(r["risk"] == r["leak_event"] for r in result["original"])
    assert [(r["risk"], r["leak_event"]) for r in result["additional"]] == [(False, True), (True, False)]
    original = dict(pair=dict(tp=2, fn=2, fp=3, tn=2), mode=dict(tp=1, fn=3, fp=0, tn=5),
                    narrow=dict(tp=1, fn=3, fp=0, tn=5))
    assert result["original_counts"]["risk"] == original
    assert result["original_counts"]["leak_event"] == original
    common = dict(pair=dict(tp=2, fn=3, fp=3, tn=3), mode=dict(tp=1, fn=4, fp=0, tn=6))
    assert result["extended_counts"]["risk"] == dict(common, narrow=dict(tp=2, fn=3, fp=0, tn=6))
    assert result["extended_counts"]["leak_event"] == dict(common, narrow=dict(tp=1, fn=4, fp=1, tn=5))


def test_historical_windows_with_tied_boundaries_are_separate():
    fixed, narrow = rank_windows(1632, 864)
    assert fixed == (853, 874) and narrow == (856, 872)
    ordered = np.arange(3264, dtype=float)
    ordered[852] = ordered[853]
    ordered[874] = ordered[873]
    ref = Levels(ordered.reshape(2, -1), 864)
    shifted = Levels((ordered + .4).reshape(2, -1), 864)
    row = shifted.score(ref, fixed)
    assert row["fixed_window"]["count"] == 21
    assert row["window"]["count"] == 23
    assert row["fixed_window"]["mae_ev"] == pytest.approx(.4)
    assert row["fixed_window"]["centered_mae_ev"] < 1e-12
