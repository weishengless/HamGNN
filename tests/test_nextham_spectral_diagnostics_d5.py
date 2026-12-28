# SPDX-License-Identifier: GPL-3.0-only
"""D5 must solve the checked hybrid, including a vanishing spin block."""
import numpy as np
import pytest
import scipy.linalg as la

from hamgnn.models.nextham.spectral_diagnostics import SpectralReference, diagnose


def _pencil(angle, phase, eps, ratio):
    a = np.deg2rad(angle)
    q = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    if phase:
        q = np.diag([1., np.exp(1j * phase)]) @ q
    weights = np.array([ratio, 1.])

    def physical(levels):
        return q @ np.diag(weights * levels) @ q.conj().T

    down = physical([-2., 3.])
    return (np.stack([physical([eps, 1.]), down]), np.stack([physical([1., eps]), down]),
            physical([1., 1.]), physical)


def _check_hybrids(angle, phase, eps, ratio):
    ref, pred, s, physical = _pencil(angle, phase, eps, ratio)
    report = diagnose(ref, pred, s, occupied=1)
    for field in ("D5_non_hermiticity_ev", "D5_assembly_ev", "D5_hybrid_residual",
                  "D5_hybrid_S_orthogonality", "original_pencil_residual",
                  "original_pencil_S_orthogonality"):
        assert report["checks"][field] <= 1.e-10
    # Both spectra have the same trace. The independent shift is zero.
    assert abs(report["shift_ev"]) < 1.e-10
    rows = report["rows"]
    assert abs(rows["D0"]["gap_ev"] - (2. + eps)) <= 1.e-7
    for key, data in report["overlap"]["cutoffs"].items():
        included = int(ratio <= data["threshold"])
        assert data["rank"] == included
        assert data["rank_sensitive"] == (data["threshold"] == ratio)
        for selection in [data, data["excluded"]]:
            if selection is None:
                continue
            rank = included if selection is data else 0
            assert selection["rank"] == selection["high_rank"] == rank
            for form, name in selection["rows"].items():
                if form.startswith("touch"):
                    up = [1., 1.] if rank else [eps, 1.]
                elif form.startswith("high"):
                    up = [1., 1.] if rank else [1., eps]
                else:
                    up = [eps, eps] if rank else [1., eps]
                # Solve in PAO space from the known modes, independent of the computed S basis.
                levels = np.sort(np.concatenate([la.eigvalsh(h, s, lower=False)
                                                 for h in (physical(up), ref[1])]))
                for field in ("gap_ev", "margin_ev"):
                    assert abs(rows[name][field] - (levels[1] - levels[0])) <= 1.e-7
    return rows


@pytest.mark.parametrize("epsilon", [0., 1.e-10, 1.e-8, 1.e-6])
@pytest.mark.parametrize("phase", [0., .37])
@pytest.mark.parametrize("angle", [0, 5, 25])
def test_d5_near_zero_spin_block(angle, phase, epsilon):
    rows = _check_hybrids(angle, phase, epsilon, 5.e-4)
    assert abs(rows["s3_remove"]["gap_ev"] - (2. + epsilon)) <= 1.e-7


@pytest.mark.parametrize("cutoff", [1.e-4, 1.e-3, 1.e-2])
@pytest.mark.parametrize("epsilon", [0., 1.e-8])
def test_d5_cutoff_cluster_and_exclusion(cutoff, epsilon):
    _check_hybrids(25, .37, epsilon, cutoff)


def test_invalid_raw_mask_fails_before_restriction(monkeypatch):
    t, h, s, _ = _pencil(25, .37, 1.e-8, 5.e-4)
    reference = SpectralReference(t, s, occupied=1)
    original = reference._d5_rows

    def asymmetric(key, ranks, predicted, *args, **kwargs):
        changed = predicted.clone()
        changed[0, 0, 1] += 5.e-10j
        return original(key, ranks, changed, *args, **kwargs)

    monkeypatch.setattr(reference, "_d5_rows", asymmetric)
    with pytest.raises(ValueError, match="D5_non_hermiticity_ev"):
        reference.diagnose(h)
