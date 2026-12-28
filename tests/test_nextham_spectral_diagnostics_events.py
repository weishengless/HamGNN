# SPDX-License-Identifier: GPL-3.0-only
"""Threshold signs are retained for replay, with distinct dimensional error bands."""
import numpy as np
import pytest

from examples.nextham_spectral_diagnostics_controls import controls
from hamgnn.models.nextham.spectral_diagnostics import diagnose
from hamgnn.models.nextham.spectral_diagnostics_metrics import event_report


def _coupled(offset, coupling):
    t = np.array([np.diag([-1., 1.]), np.diag([-4., 3.])])
    h = t.copy()
    h[0] = [[0., coupling], [coupling, offset]]
    return diagnose(t, h, np.eye(2), occupied=2)


@pytest.mark.parametrize("angle", [0., 1., 2., 5.])
def test_event_boundaries_do_not_depend_on_rotation(angle):
    a = np.deg2rad(angle)
    q = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    t = np.array([np.diag([-1., 1.]), np.diag([-4., 3.])])
    h = t.copy()
    h[0] = [[0., 1.], [1., 0.]]
    report = diagnose(q @ t @ q.T, q @ h @ q.T, np.eye(2), occupied=2)
    events = report["events"]
    sep = report["edges"]["separation_ev"]
    leak = report["rows"]["D0"]["leakage"]["states"]
    assert abs(sep) < 1e-14 and abs(leak - .5) < 1e-14
    assert events["projected_risk"] is (sep <= 0.)
    assert events["leakage_event"] is (leak >= .5)
    for field, unit, distance, width in (("risk_boundary", "eV", sep, 1e-12),
                                         ("leakage_boundary", "states", leak - .5, 1e-10)):
        assert events[field] == dict(status="boundary_uncertain", signed_distance=distance,
                                     unit=unit, half_width=width, raw_denominator=1,
                                     definite_denominator=0)


@pytest.mark.parametrize("offset,coupling,risk_status,leak_status", [
    (1e-5, 1., "definite", "definite"),
    (3e-11, 1., "definite", "boundary_uncertain"),
    (5e-13, 1e-6, "boundary_uncertain", "definite"),
])
@pytest.mark.parametrize("sign", [-1, 1])
def test_one_boundary_cannot_hide_the_other(offset, coupling, risk_status, leak_status, sign):
    d = sign * offset
    report = _coupled(d, coupling)
    ev = report["events"]
    assert ev["risk_boundary"]["status"] == risk_status
    assert ev["leakage_boundary"]["status"] == leak_status
    assert ev["projected_risk"] is (sign < 0) and ev["leakage_event"] is (sign < 0)
    expected = -d / (2 * np.hypot(d, 2 * coupling))
    assert ev["leakage_boundary"]["signed_distance"] == pytest.approx(expected, abs=1e-14)


def test_inclusive_raw_rules_and_missing_leakage():
    both = event_report(0., .5)
    assert both["projected_risk"] and both["leakage_event"]
    missing = event_report(-1., None)
    assert missing["leakage_event"] is missing["leakage_boundary"]["signed_distance"] is None
    assert missing["leakage_boundary"]["raw_denominator"] == 0
    assert missing["risk_boundary"]["definite_denominator"] == 1


def test_confusions_keep_all_three_cohorts_and_separate_denominators():
    result = controls()
    for key, n in (("original", 9), ("extended", 11)):
        for truth in ("risk", "leak_event"):
            summary = result[key + "_summary"][truth]
            assert summary["definite"] == summary["total"] == n
            assert summary["definite_counts"] == result[key + "_counts"][truth]
    ref, pred = result["boundary"][-2:]
    assert ref["risk"] is ref["leak_event"] is ref["narrow"] is None
    assert pred["separation_ev"] == -2.
    assert pred["risk"] is True and pred["leakage_states"] is pred["leak_event"] is None
    for truth, definite, missing in (("risk", 3, 1), ("leak_event", 2, 2)):
        summary = result["boundary_summary"][truth]
        assert summary["total"] == 8 and summary["boundary_uncertain"] == 4
        assert summary["unavailable"] == missing
        assert summary["positive"] + summary["negative"] == summary["definite"] == definite
        for alarm in ("pair", "mode", "narrow"):
            assert sum(summary["definite_counts"][alarm].values()) == definite
            assert sum(result["boundary_counts"][truth][alarm].values()) == definite + 4

def test_tied_prediction_can_also_have_a_borderline_projection():
    report = _coupled(0., 0.)
    assert report["events"]["risk_boundary"]["status"] == "boundary_uncertain"
    assert report["events"]["leakage_boundary"]["status"] == "unavailable"
    assert report["events"]["leakage_event"] is None


def _small_gap(p, q, t, reverse, bias=0.):
    s = np.diag([p, q])
    down = np.diag([-4. * p, 3. * q])
    a = np.stack([np.diag([-p, q]), down])
    b = np.stack([np.array([[p * (1. - bias), t], [t, q * (1. + bias)]]), down])
    return (b, a, s, 2) if reverse else (a, b, s, 2)


def _assert_uncertain(result):
    events = result["events"]
    for name, arm, raw, width in (
        ("risk", "risk_boundary", result["edges"]["separation_ev"], 1.e-12),
        ("leakage", "leakage_boundary", result["rows"]["D0"]["leakage"]["states"] - .5, 1.e-10)
    ):
        boundary = events[arm]
        assert boundary["signed_distance"] == raw and boundary["half_width"] == width
        assert boundary["status"] == "boundary_uncertain"
        assert boundary["raw_denominator"] == 1 and boundary["definite_denominator"] == 0
        evidence = events["reliability"][name]
        assert evidence["unit"] == boundary["unit"] and evidence["error_estimate"] >= 0.
        if abs(raw) > width:
            assert not evidence["reliable_sign"]
    assert events["projected_risk"] is (events["risk_boundary"]["signed_distance"] <= 0.)
    assert events["leakage_event"] is (events["leakage_boundary"]["signed_distance"] >= 0.)


@pytest.mark.parametrize("p,q", [(1., 1.), (.5, 1.), (1., .5)])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("t", [1.e-8, 1.e-7])
def test_projector_conditioning_in_both_pencils(p, q, reverse, t):
    # After S whitening the up axes are separated by exactly 45 degrees.
    a, b, s, n = _small_gap(p, q, t, reverse)
    result = diagnose(a, b, s, occupied=n)
    _assert_uncertain(result)
    info = result["events"]["reliability"]
    narrow = info["reference" if reverse else "prediction"][0]
    assert abs(narrow["same_spin_gap_ev"] - 2. * t / np.sqrt(p * q)) < 1.e-14
    assert narrow["sin_theta_estimate"] > 0.
    assert info["reference"][1]["same_spin_gap_ev"] == pytest.approx(7.)


@pytest.mark.parametrize("s", [.25, -.25])
@pytest.mark.parametrize("reverse", [False, True])
def test_projector_conditioning_in_unit_diagonal_paos(s, reverse):
    metric = np.array([[1., s], [s, 1.]])
    modes = np.array([[1., 1.], [1., -1.]]) / np.sqrt(2.)
    down = (modes * [-4. * (1. + s), 3. * (1. - s)]) @ modes.T
    a = np.stack([np.array([[-s, -1.], [-1., -s]]), down])
    b = np.stack([metric + np.diag([2.**-26, -2.**-26]), down])
    if reverse:
        a, b = b, a
    _assert_uncertain(diagnose(a, b, metric, occupied=2))


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("bias", [-1.e-11, 1.e-11, -2.**-48, 2.**-48])
def test_small_gap_can_be_definite_on_either_side(reverse, bias):
    # Exact leakage distance = -bias / (2 hypot(bias, sqrt(2) t)).
    a, b, s, n = _small_gap(.5, 1., 1.e-8, reverse, bias)
    ev = diagnose(a, b, s, occupied=n)["events"]
    assert ev["leakage_event"] is (bias < 0.)
    assert ev["leakage_boundary"]["status"] == "definite"
    assert ev["leakage_boundary"]["definite_denominator"] == 1
    assert ev["reliability"]["leakage"]["reliable_sign"]
    # Forward separation = 2 bias, reverse separation = 2 bias / hypot(...).
    borderline = not reverse and abs(2. * bias) <= 1.e-12
    assert ev["risk_boundary"]["status"] == ("boundary_uncertain" if borderline else "definite")
    if not borderline:
        assert ev["projected_risk"] is (bias < 0.)


def test_conditioning_does_not_supply_an_undefined_projector():
    a, b, s, n = _small_gap(.5, 1., 0., False)
    for ref, pred, expected in ((a, b, "boundary_uncertain"), (b, a, "unavailable")):
        ev = diagnose(ref, pred, s, occupied=n)["events"]
        assert ev["risk_boundary"]["status"] == expected
        assert ev["reliability"]["leakage"]["reliable_sign"] is None
        assert ev["leakage_boundary"]["status"] == "unavailable"
        assert ev["leakage_event"] is None


def test_small_gap_confusions_exclude_both_sensitive_signs():
    from examples.nextham_spectral_diagnostics_controls import _evaluate, _summary, _tables

    rows = [_evaluate("sensitive", _small_gap(p, q, 1.e-8, reverse, bias))
            for p, q in ((.5, 1.), (1., .5)) for reverse in (True, False)
            for bias in (0., -1.e-5, 1.e-5)]
    for truth, data in _summary(rows).items():
        assert data["boundary_uncertain"] == 4 and data["unavailable"] == 0
        assert data["positive"] == data["negative"] == 4
        for alarm, numbers in data["definite_counts"].items():
            assert sum(numbers.values()) == 8
            assert sum(_tables(rows)[truth][alarm].values()) == 12


def test_controls_display_projector_evidence_and_keep_raw_denominators():
    report = controls()
    group = report["small_gap"]
    assert len(group) == 16
    assert all(row["reliability"]["reference"] and row["reliability"]["prediction"] for row in group)
    for event, summary in report["small_gap_summary"].items():
        assert summary["total"] == 16 and summary["boundary_uncertain"] == 12
        assert summary["definite"] == 4 and summary["unavailable"] == 0
        assert sum(report["small_gap_counts"][event]["pair"].values()) == 16
        assert sum(summary["definite_counts"]["pair"].values()) == 4


@pytest.mark.parametrize("reverse", [False, True])
def test_complex_conditioned_projectors_with_a_spectator(reverse):
    a, b, s, n = _small_gap(.5, 1., 1.e-8, reverse)
    phase = np.diag([1., 1j])

    def extend(x, value):
        z = np.zeros((3, 3), dtype=complex)
        z[:2, :2] = phase @ x @ phase.conj().T
        z[2, 2] = value
        return z

    x, y = [np.stack([extend(spin, 8.) for spin in h]) for h in (a, b)]
    _assert_uncertain(diagnose(x, y, extend(s, 1.), occupied=n))


def test_large_gap_in_one_spin_cannot_certify_the_other_spin():
    # Beyond the small-matrix precision replay, conditioning alone must still
    # exclude uncertain signs. Retain both correct signs for a finite bias.
    for bias in (0., -2.e-11, 2.e-11):
        a, b, s, n = _small_gap(.5, 1., 1.e-8, True, bias)
        x, y = [np.stack([np.pad(spin, (0, 15)) + np.diag([0.] * 2 + [7.] * 15)
                          for spin in h]) for h in (a, b)]
        result = diagnose(x, y, np.diag([.5] + [1.] * 16), occupied=n)
        if not bias:
            _assert_uncertain(result)
        else:
            for key in ("risk_boundary", "leakage_boundary"):
                assert result["events"][key]["status"] == "definite"


def _common_level(j, sign, *, orthogonal=False, offset=0.):
    x = np.array([[0., 1.], [1., 0.]])
    s = 1. - 2.**-j
    metric = np.eye(2) if orthogonal else np.eye(2) + s * x
    split = sign * (metric @ x)
    coupling = 2.**-18 / np.sqrt(1. - s * s) if orthogonal else 2.**-18
    ref = np.stack([8. * metric + split] * 2)
    pred = np.stack([8. * metric + coupling * np.diag([1., -1.]) + offset * split,
                     8. * metric + 2.**-10 * split])
    return diagnose(ref, pred, metric, occupied=2)


@pytest.mark.parametrize("j", [12, 16])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("orthogonal", [False, True])
def test_projection_error_at_nonzero_common_level(j, sign, orthogonal):
    # The S-normalized symmetric/antisymmetric modes have reference
    # energies 7 and 9. Both projected up edges are exactly 8 eV.
    result = _common_level(j, sign, orthogonal=orthogonal)
    _assert_uncertain(result)
    info = result["events"]["reliability"]["risk"]
    assert info["projection_error_ev"] > 0.
    assert info["error_estimate"] == info["rotation_error_ev"] + info["projection_error_ev"]
    if abs(result["edges"]["separation_ev"]) > 1.e-12:
        assert info["method"] == "mpmath_80"
        assert abs(info["replay_distance"]) <= 1.e-12


@pytest.mark.parametrize("j", [12, 16])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("offset", [-2.**-10, 2.**-10])
def test_metric_conditioning_does_not_hide_resolved_inversion(j, sign, offset):
    # Match the down splitting. The projected edges now differ by twice the signed offset.
    ev = _common_level(j, sign, offset=offset)["events"]
    assert ev["risk_boundary"]["status"] == "definite"
    assert ev["risk_boundary"]["definite_denominator"] == 1
    assert ev["projected_risk"] is (offset < 0.)
    assert ev["reliability"]["risk"]["reliable_sign"]
