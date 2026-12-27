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
