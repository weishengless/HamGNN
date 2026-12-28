# SPDX-License-Identifier: GPL-3.0-only
"""A pinned file can carry a bad scalar. Only direct solves can test agreement."""
import json

import numpy as np
import pytest
import torch

from examples.nextham_spectral_diagnostics import main
from hamgnn.models.nextham.band_edges import band_edges
from hamgnn.models.nextham.spectral_diagnostics import (
    diagnose_kpair, load_kpair, load_scored_kpair,
)
from hamgnn.models.nextham.subspace import SubspaceReference
from test_nextham_spectral_diagnostics_io import _freeze, _receipt, _replace, _scored


TAU = 1.e-8
FIELDS = ("reference_gap_ev", "prediction_gap_ev", "reference_up", "prediction_up", "margin_ev")


def _diagonal(up, down):
    return np.stack([np.diag(up), np.diag(down)]).astype(float)


def _doublet(delta, rotate=True):
    rng = np.random.default_rng(110)
    for _ in range(11):
        q = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    h = _diagonal([0., 1., 2.], np.arange(3.) + delta)
    if rotate:
        h = q @ h @ q.T
    return (h + h.transpose(0, 2, 1)) / 2


def _evidence(target, prediction, n):
    """Independent main-only path. No import from the producer branch."""
    ref = SubspaceReference(torch.tensor(target), torch.eye(target.shape[-1], dtype=torch.double),
                            occupied=n, projections=False)
    energies = ref.predicted_energies(torch.tensor(prediction))
    a, b = ref.target_spectrum, ref.describe(energies)
    return dict(reference_gap_ev=a.gap_ev, prediction_gap_ev=b.gap_ev,
                reference_up=list(a.spin_up_range), prediction_up=list(b.spin_up_range),
                margin_ev=band_edges(ref.target_energies, energies, n).margin_ev)


def _inputs(folder, target, prediction=None, n=1, k=None, changes=None, omit=()):
    if prediction is None:
        prediction = target
    arrays = dict(H_ref=target, H_pred=prediction, S=np.eye(target.shape[-1]))
    marker, meta = _scored(folder, arrays, occupied=n, k_frac=k or [0., 0., 0.])
    score, intent = _receipt(meta)
    values = _evidence(target, prediction, n)
    values.update(changes or {})
    for key in omit:
        del values[key]
    score["spectrum"]["points"][0].update(values)
    return marker, score, intent


def _read(folder, *args, **kwargs):
    marker, score, intent = _inputs(folder, *args, **kwargs)
    return load_scored_kpair(marker, intent=intent, **_freeze(folder, score))


@pytest.mark.parametrize("rotate", [False, True])
@pytest.mark.parametrize("delta", [9.e-9, 1.e-8, 1.1e-8])
def test_threshold_reassessed_even_if_raw_decisions_agree(tmp_path, rotate, delta):
    pair = _read(tmp_path, _doublet(delta, rotate))
    assert pair.verified and len(pair) == 4
    report = diagnose_kpair(pair)
    comp = report["score_comparison"]
    raw = report["rows"]["D0"]
    assert comp["consumer"]["prediction_up"] == raw["spin_up_range"]
    assert comp["consumer"]["margin_ev"] == raw["margin_ev"]
    assert comp["checks"]["prediction_gap_ev"]["status"] == "agree"
    assert comp["checks"]["reference_gap_ev"]["status"] == "agree"
    if delta == TAU:
        assert comp["status"] == "boundary_uncertain" and not comp["mismatches"]
        assert set(comp["affected_decisions"]) == {
            "reference_up", "prediction_up", "margin_available",
            "reference_projector_unique", "prediction_projector_unique",
        }
        for key in ("reference", "prediction"):
            item = comp[key]
            assert item["lower"]["up"] == [1, 1] and item["upper"]["up"] == [0, 1]
            assert item["raw"]["up"] == raw["spin_up_range"]
            assert abs(item["distance_to_tau_ev"]) <= 1e-12
        if not rotate:
            assert comp["producer"]["reference_up"] == comp["consumer"]["reference_up"]
    else:
        assert comp["status"] == "agree" and not comp["affected_decisions"]
        assert raw["spin_up_range"] == ([0, 1] if delta < TAU else [1, 1])
        assert (raw["margin_ev"] is None) == (delta < TAU)
        assert (comp["checks"]["margin_ev"]["status"] == "not_checked") == (delta < TAU)


def test_only_same_spin_projector_varies(tmp_path):
    target = _diagonal([0., TAU], [2., 4.])
    pred = _diagonal([0., .2], [1., 3.])
    comp = diagnose_kpair(_read(tmp_path, target, pred))["score_comparison"]
    assert comp["status"] == "boundary_uncertain"
    assert comp["affected_decisions"] == ["reference_projector_unique"]
    assert comp["checks"]["margin_ev"]["status"] == "agree"
    assert comp["consumer"]["margin_ev"] == .2


def test_projector_switch_in_prediction_does_not_excuse_margin_change(tmp_path):
    target = _diagonal([-1., 2.], [1., 3.])
    pred = _diagonal([0., 2.], [TAU, 3.])
    pair = _read(tmp_path, target, pred, changes={"margin_ev": None})
    comp = diagnose_kpair(pair)["score_comparison"]
    assert comp["status"] == "mismatch" and "margin_available" in comp["mismatches"]
    assert set(comp["affected_decisions"]) == {"prediction_up", "prediction_projector_unique"}


def test_chained_tie_with_noncritical_filling_gap(tmp_path):
    # The first link is stable and same-spin. Only the second, across spins,
    # can switch at tau. Looking just at E2-E1 would miss the change in count.
    target = _diagonal([0., .5e-8, 3.], [1.5e-8, 2., 4.])
    stable = _diagonal([-1., 1., 3.], [0., 2., 4.])
    comp = diagnose_kpair(_read(tmp_path, target, stable))["score_comparison"]
    assert comp["status"] == "boundary_uncertain"
    assert set(comp["affected_decisions"]) == {"reference_up", "margin_available"}
    ref = comp["reference"]
    assert ref["lower"]["up"] == [1, 1] and ref["upper"]["up"] == [0, 1]
    assert [link["lower_rank"] for link in ref["links"]] == [1, 2]
    assert ref["gap_ev"] == .5e-8 and abs(ref["links"][1]["distance_to_tau_ev"]) < 1e-20


def test_unrelated_tie_cannot_authorize_wrong_counts(tmp_path):
    h = _diagonal([-2., 0., 1.], [-1., TAU, 2.])
    pair = _read(tmp_path, h, changes={"prediction_up": [0, 0]})
    comp = diagnose_kpair(pair)["score_comparison"]
    assert comp["status"] == "mismatch"
    assert comp["mismatches"] == ["prediction_up"]
    assert comp["affected_decisions"] == []
    assert len(comp["prediction"]["links"]) == 1


@pytest.mark.parametrize("changes,bad", [
    ({"reference_gap_ev": 2e-8}, "reference_gap_ev"),
    ({"prediction_gap_ev": TAU + 2e-12}, "prediction_gap_ev"),
    ({"reference_up": [0, 0]}, "reference_up"),
    ({"prediction_up": [0, 0]}, "prediction_up"),
    ({"margin_ev": 0.}, "margin_available"),
    # Both marginals exist in the bracket individually, but a split
    # projector and a singleton are incompatible for this cross-spin pair.
    ({"reference_up": [1, 1], "margin_ev": TAU}, "reference_up"),
])
def test_unexplained_discrepancy_beats_boundary_uncertainty(tmp_path, changes, bad):
    pair = _read(tmp_path, _doublet(TAU, False), changes=changes)
    assert pair.verified
    comp = diagnose_kpair(pair)["score_comparison"]
    assert comp["status"] == "mismatch" and bad in comp["mismatches"]
    assert comp["checks"][bad]["reason"]


@pytest.mark.parametrize("value,expected", [(3., "boundary_uncertain"), (2.999, "mismatch")])
def test_defined_producer_margin_checked_at_explainable_bracket_count(tmp_path, value, expected):
    h = _doublet(TAU, False)
    pred = _diagonal([-2., 2., 4.], [1., 3., 5.])
    changes = dict(reference_gap_ev=TAU + 2e-13, reference_up=[1, 1], margin_ev=value)
    comp = diagnose_kpair(_read(tmp_path, h, pred, changes=changes))["score_comparison"]
    assert comp["consumer"]["margin_ev"] is None and comp["producer"]["margin_ev"] == value
    assert comp["checks"]["margin_ev"]["compared_to_ev"] == 3.
    assert comp["status"] == expected


@pytest.mark.parametrize("key", FIELDS)
def test_partial_scalar_evidence_is_rejected(tmp_path, key):
    with pytest.raises(ValueError, match="partial numerical"):
        _read(tmp_path, _doublet(1.1e-8), omit=[key])


@pytest.mark.parametrize("key,bad", [
    ("reference_up", [0, True]), ("reference_up", [1, 0]), ("prediction_up", [1]),
    ("prediction_up", [0, 2]), ("reference_up", None), ("reference_gap_ev", None),
    ("prediction_gap_ev", -1.), ("reference_gap_ev", "1"), ("prediction_gap_ev", False),
    ("margin_ev", True), ("margin_ev", "0"), ("margin_ev", float("inf")),
    ("prediction_gap_ev", 10**400),
])
def test_malformed_scalars_rejected(tmp_path, key, bad):
    with pytest.raises(ValueError):
        _read(tmp_path, _doublet(1.1e-8), changes={key: bad})


def test_digest_or_old_score_without_numerical_fields_is_not_a_pass(tmp_path):
    marker, score, intent = _inputs(tmp_path, _doublet(1.1e-8), omit=FIELDS)
    pin = score["spectrum"]["points"][0]["record_sha256"]
    for pair in (load_scored_kpair(marker, intent=intent, **_freeze(tmp_path, score)),
                 load_kpair(marker, expected_record_sha256=pin), load_kpair(marker)):
        assert pair.score_point is None
        assert diagnose_kpair(pair)["score_comparison"]["status"] == "not_checked"


@pytest.mark.parametrize("sign", [1., -1.])
def test_signed_zero_intent_selects_exact_frozen_point(tmp_path, sign):
    k = [-.25, sign * 0., sign * 0.]
    marker, score, intent = _inputs(tmp_path, _doublet(1.1e-8), k=k)
    intent["k_frac"] = [-.25, -sign * 0., -sign * 0.]
    frozen = _freeze(tmp_path, score)
    pair = load_scored_kpair(marker, intent=intent, **frozen)
    assert pair.verified and np.signbit(pair.metadata["k_frac"][1]) == np.signbit(k[1])
    assert diagnose_kpair(pair)["score_comparison"]["status"] == "agree"
    with pytest.raises(ValueError, match="no matching"):
        load_scored_kpair(marker, intent=dict(intent, k_frac=[-.251, 0., 0.]), **frozen)
    points = score["spectrum"]["points"]
    points.append(dict(points[0], k_frac=intent["k_frac"]))
    duplicate = tmp_path / "duplicate"
    duplicate.mkdir()
    with pytest.raises(ValueError, match="duplicate"):
        load_scored_kpair(marker, intent=intent, **_freeze(duplicate, score))
    _replace(marker, dict(pair.metadata, k_frac=intent["k_frac"]), reseal=True)
    with pytest.raises(ValueError, match="expected_record_sha256"):
        load_scored_kpair(marker, intent=intent, **frozen)


def test_cli_emits_raw_mismatch_and_exits_nonzero_without_undoing_verified_intake(tmp_path):
    marker, score, intent = _inputs(tmp_path, _doublet(1.1e-8), changes={"prediction_gap_ev": .123})
    frozen = _freeze(tmp_path, score)
    request = tmp_path / "intent.json"
    request.write_text(json.dumps(intent))
    output = tmp_path / "diagnosis.json"
    with pytest.raises(SystemExit, match="prediction_gap_ev"):
        main(["--kpair", str(marker), "--score-receipt", str(frozen["receipt"]),
              "--receipt-sha256", frozen["receipt_sha256"], "--intent", str(request),
              "--output", str(output)])
    doc = json.loads(output.read_text())
    assert doc["verification"]["verified"] is True
    comp = doc["score_comparison"]
    assert comp["status"] == "mismatch"
    assert comp["producer"]["prediction_gap_ev"] == .123
    assert comp["consumer"]["prediction_gap_ev"] == pytest.approx(1.1e-8, abs=1e-14)


def test_definite_and_unavailable_denominators_on_a_chained_tie(tmp_path):
    # The central two levels are tied. A lower link adds a down state
    # before the upper link adds another up state as tolerance increases.
    target = _diagonal([0., 2e-9, 2e-9 + TAU + 5.e-13], [-TAU + 5.e-13, 2., 3.])
    # At N=2, the lower/nominal/upper ranges are [1,1], [1,2], [1,2].
    ref = _read(tmp_path, target, n=2)
    comp = diagnose_kpair(ref)["score_comparison"]
    assert comp["reference"]["lower"]["up"] == [1, 1]
    assert comp["reference"]["upper"]["up"] == [1, 2]
    assert not comp["reference"]["projector_sensitive"]
    assert comp["status"] == "boundary_uncertain"
    assert comp["counts"]["boundary_uncertain"] == 3
    assert comp["counts"]["unavailable"] == 1


def test_no_relative_scalar_slack_for_large_gap_or_margin(tmp_path):
    ref = _diagonal([-100., 1.], [0., 2.])
    pair = _read(tmp_path, ref, changes={"prediction_gap_ev": 100. + 5e-11, "margin_ev": 100. - 5e-11})
    comp = diagnose_kpair(pair)["score_comparison"]
    assert comp["status"] == "mismatch"
    assert set(comp["mismatches"]) == {"prediction_gap_ev", "margin_ev"}


def test_cli_distinguishes_digest_only_from_pinned_numerics(tmp_path):
    marker, score, intent = _inputs(tmp_path, _doublet(TAU))
    evidence = _freeze(tmp_path, score)
    intent_path = tmp_path / "intent.json"
    intent_path.write_text(json.dumps(intent))
    pin = score["spectrum"]["points"][0]["record_sha256"]
    for options, status in (
        (["--expected-record-sha256", pin], "not_checked"),
        (["--score-receipt", str(evidence["receipt"]), "--receipt-sha256",
          evidence["receipt_sha256"], "--intent", str(intent_path)], "boundary_uncertain"),
    ):
        output = tmp_path / (status + ".json")
        main(["--kpair", str(marker), "--output", str(output), *options])
        doc = json.loads(output.read_text())
        assert doc["verification"] == dict(verified=True, status="receipt_verified")
        assert doc["score_comparison"]["status"] == status

@pytest.mark.parametrize("proposed,status", [([1, 2], "boundary_uncertain"), ([0, 1], "mismatch")])
def test_only_jointly_attainable_intermediate_range_is_accepted(tmp_path, proposed, status):
    # Two up levels are flanked by down levels at distinct near-tau spacings.
    # The first down level joins on the left, then the other on the right.
    target = _diagonal([0., 2e-9, 2.], [-TAU - 2e-13, 2e-9 + TAU + 6e-13, 3.])
    pair = _read(tmp_path, target, n=2, changes={"reference_up": proposed, "margin_ev": None})
    comp = diagnose_kpair(pair)["score_comparison"]
    ref = comp["reference"]
    assert ref["lower"]["up"] == ref["raw"]["up"] == [1, 1]
    assert ref["upper"]["up"] == [0, 2]
    assert [t["up"] for t in ref["transitions"]] == [[1, 2], [0, 2]]
    assert comp["status"] == status
    assert comp["checks"]["reference_up"]["status"] == status

def test_edge_cluster_not_spanning_filling_does_not_change_decisions(tmp_path):
    t = _diagonal([-1., 0., 2.], [TAU, 1., 3.])
    comp = diagnose_kpair(_read(tmp_path, t))["score_comparison"]
    assert [q["lower_rank"] for q in comp["reference"]["links"]] == [1, 2]
    assert comp["status"] == "agree" and comp["affected_decisions"] == []


def _double_links(offset, draws):
    rng = np.random.default_rng(110)
    levels = ([0., 2.e-9, 2.], [-TAU - offset, 2.e-9 + TAU + 3 * offset, 3.])
    for _ in range(draws):
        q = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        h = np.stack([q @ np.diag(e) @ q.T for e in levels])
        yield (h + h.transpose(0, 2, 1)) * .5


@pytest.mark.parametrize("offset,expected", [(0., "boundary_uncertain"),
                                            (2.e-13, "boundary_uncertain"), (2.e-11, "agree")])
def test_two_flanks_can_round_in_opposite_orders(tmp_path, offset, expected):
    for i, h in enumerate(_double_links(offset, 10)):
        folder = tmp_path / str(i)
        folder.mkdir()
        pair = _read(folder, h, n=2)
        report = diagnose_kpair(pair)
        cmp = report["score_comparison"]
        assert cmp["status"] == expected
        assert cmp["consumer"]["reference_up"] == report["rows"]["reference"]["spin_up_range"]
        assert cmp["consumer"]["prediction_up"] == report["rows"]["D0"]["spin_up_range"]
        for name in ("reference", "prediction"):
            context = cmp[name]
            assert abs(context["gap_ev"] - 2.e-9) < 1.e-14
            assert not context["raw"]["projector_unique"]
            if offset == 0.:
                evidence = context["link_order"]
                assert evidence["unresolved"] and evidence["replay_consistent"]
                assert evidence["replay"]["raw"]["up"] == cmp["producer"][name + "_up"]
                assert len(evidence["replay"]["links"]) == 3
            elif offset == 2.e-13:
                assert not context["link_order"]["unresolved"]
                assert [t["up"] for t in context["transitions"]] == [[1, 2], [0, 2]]
            else:
                assert context["lower"]["up"] == context["upper"]["up"] == [1, 1]
        assert set(cmp["affected_decisions"]) == (set() if expected == "agree" else {
            "reference_up", "prediction_up", "margin_available"})


@pytest.mark.parametrize("change,failed", [
    (dict(reference_up=[0, 0], margin_ev=0.), "reference_up"),
    (dict(prediction_up=[2, 2]), "prediction_up"),
    (dict(prediction_gap_ev=.001), "prediction_gap_ev"),
    (dict(reference_up=[1, 1], margin_ev=None), "margin_available"),
    (dict(reference_up=[1, 1], margin_ev=.01), "margin_ev"),
])
def test_local_link_order_cannot_bypass_a_wrong_score(tmp_path, change, failed):
    h = next(_double_links(0., 1))
    pair = _read(tmp_path, h, n=2, changes=change)
    cmp = diagnose_kpair(pair)["score_comparison"]
    assert pair.verified and cmp["status"] == "mismatch"
    assert failed in cmp["mismatches"]


def test_unobserved_permutation_is_not_a_witness(tmp_path):
    # Exact diagonal entries have no rotated rounding error. Neither solver
    # observes the right link alone, even though the two spacings coincide.
    h = _diagonal([0., 2.e-9, 2.], [-TAU, 2.e-9 + TAU, 3.])
    pair = _read(tmp_path, h, n=2, changes={"reference_up": [0, 1], "margin_ev": None})
    cmp = diagnose_kpair(pair)["score_comparison"]
    assert cmp["reference"]["link_order"]["unresolved"]
    assert not cmp["reference"]["link_order"]["added_state"]
    assert cmp["status"] == "mismatch" and "reference_up" in cmp["mismatches"]


@pytest.mark.parametrize("error,expected", [(1.e-16, "boundary_uncertain"), (5.e-13, "mismatch")])
def test_only_a_numerically_consistent_order_reversal_supplies_evidence(tmp_path, monkeypatch,
                                                                       error, expected):
    # Inject only the independent solver output to exercise both paths
    # deterministically, irrespective of the LAPACK version.
    from hamgnn.models.nextham import spectral_diagnostics_comparison as comparison

    h = _diagonal([0., 2.e-9, 2.], [-TAU, 2.e-9 + TAU, 3.])
    pair = _read(tmp_path, h, n=2, changes={"reference_up": [0, 1], "margin_ev": None})
    witness = np.diagonal(h, axis1=-2, axis2=-1).copy()
    witness[1, :2] -= error
    monkeypatch.setattr(comparison, "_eigenvalues_only",
                        lambda a, s, n: comparison.Levels(witness, n))
    cmp = diagnose_kpair(pair)["score_comparison"]
    info = cmp["reference"]["link_order"]
    assert info["replay"]["raw"]["up"] == [0, 1]
    assert info["added_state"] is (expected == "boundary_uncertain")
    assert cmp["status"] == expected


def _persistent_ties(offset, draws):
    rng = np.random.default_rng(110)
    tied = -TAU - offset
    levels = ([tied, 0., 2.e-9, 2.], [tied, 2.e-9 + TAU + 3 * offset, 3., 4.])
    for _ in range(draws):
        q = np.linalg.qr(rng.normal(size=(4, 4)))[0]
        h = np.stack([q @ np.diag(e) @ q.T for e in levels])
        yield (h + h.transpose(0, 2, 1)) * .5


def test_persistent_ties_in_verified_pencils(tmp_path):
    for i, h in enumerate(_persistent_ties(0., 50)):
        folder = tmp_path / str(i)
        folder.mkdir()
        pair = _read(folder, h, n=3)
        report = diagnose_kpair(pair)
        cmp = report["score_comparison"]
        assert pair.verified and cmp["status"] == "boundary_uncertain"
        assert set(cmp["affected_decisions"]) == {"reference_up", "prediction_up", "margin_available"}
        assert report["rows"]["D0"]["spin_up_range"] == cmp["consumer"]["prediction_up"]
        for arm in ("reference", "prediction"):
            ctx = cmp[arm]
            assert ctx["lower"]["up"] == [2, 2] and ctx["upper"]["up"] == [1, 3]
            assert not ctx["raw"]["projector_unique"]
            assert ctx["link_order"]["replay_consistent"]
            assert ctx["link_order"]["replay"]["raw"]["up"] == cmp["producer"][arm + "_up"]


@pytest.mark.parametrize("proposed,status", [([1, 2], "mismatch"), ([2, 3], "boundary_uncertain")])
def test_persistent_pair_cannot_reverse_separated_links(tmp_path, proposed, status):
    h = next(_persistent_ties(2.e-13, 1))
    pair = _read(tmp_path, h, n=3, changes=dict(reference_up=proposed, margin_ev=None))
    cmp = diagnose_kpair(pair)["score_comparison"]
    assert not cmp["reference"]["link_order"]["unresolved"]
    assert cmp["status"] == cmp["checks"]["reference_up"]["status"] == status


def test_observed_inversion_allows_a_swap_inside_the_persistent_pair(tmp_path, monkeypatch):
    from hamgnn.models.nextham import spectral_diagnostics_comparison as comparison

    # Force the two solver roundings without depending on a particular QR draw.
    r = 2.e-16
    h = _diagonal([-TAU + r, 0., 2.e-9, 2.], [-TAU - r, 2.e-9 + TAU - 2 * r, 3., 4.])
    pair = _read(tmp_path, h, n=3, changes=dict(reference_up=[2, 3], margin_ev=None))
    replay = np.array([[-TAU - r, 0., 2.e-9, 2.], [-TAU + r, 2.e-9 + TAU + r, 3., 4.]])
    monkeypatch.setattr(comparison, "_eigenvalues_only",
                        lambda a, s, n: comparison.Levels(replay, n))
    cmp = diagnose_kpair(pair)["score_comparison"]
    assert cmp["reference"]["link_order"]["added_state"]
    assert cmp["consumer"]["reference_up"] == [1, 3]
    assert cmp["status"] == "boundary_uncertain"


@pytest.mark.parametrize("split_in", ["neither", "direct", "replay", "both"])
def test_spin_multiplicity_required_at_every_possible_cut(split_in):
    from hamgnn.models.nextham.spectral_diagnostics_comparison import (
        Levels, TIE_BAND_EV, _same_spin_blocks,
    )

    low = TAU - TIE_BAND_EV
    # The two orders have the same total up count. A gap just above the
    # inclusive lower endpoint in either spectrum forbids the swap.
    split = np.nextafter(low, np.inf)
    a = split if split_in in ("direct", "both") else low
    b = split if split_in in ("replay", "both") else low
    direct = Levels(np.array([[0., 2.], [a, 3.]]), 1)
    replay = Levels(np.array([[b, 2.], [0., 3.]]), 1)
    assert _same_spin_blocks(direct, replay, 0, 2, low) == (split_in == "neither")
    assert not _same_spin_blocks(direct, replay, 0, 1, low)
    assert not _same_spin_blocks(direct, replay, 1, 2, low)


def test_replay_cannot_move_spin_between_persistent_blocks(tmp_path, monkeypatch):
    from hamgnn.models.nextham import spectral_diagnostics_comparison as comparison

    # Both endpoint ranges are identical and a remote high level makes the
    # normwise energy test insufficient. The first pair changed from one up
    # to two up, which must still invalidate the witness.
    r = 2.e-16
    h = _diagonal([-TAU + r, 0., 2.e-9, 2.**22], [-TAU - r, 2.e-9 + TAU - 2 * r, 3., 4.])
    pair = _read(tmp_path, h, n=3, changes=dict(reference_up=[2, 3], margin_ev=None))
    replay = comparison.Levels(np.array([[-TAU - r, -TAU + r, 2.e-9 + TAU + r, 2.**22],
                                         [0., 2.e-9, 3., 4.]]), 3)
    monkeypatch.setattr(comparison, "_eigenvalues_only", lambda a, s, n: replay)
    cmp = diagnose_kpair(pair)["score_comparison"]
    context = cmp["reference"]
    info = context["link_order"]
    assert info["max_level_difference_ev"] <= info["order_error_estimate_ev"] / 4
    for k in ("lower", "upper"):
        assert context[k] == comparison.filling_bracket(replay)[0][k]
    assert not info["replay_consistent"] and not info["added_state"]
    assert cmp["status"] == "mismatch" and "reference_up" in cmp["mismatches"]
