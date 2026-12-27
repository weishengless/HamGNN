# SPDX-License-Identifier: GPL-3.0-only
"""Original-pencil residuals must stay small even when a whole spin block vanishes."""
import numpy as np
import pytest
import scipy.linalg as la
import torch

from hamgnn.models.nextham.spectral_diagnostics import _Checks, diagnose, load_scored_kpair
from test_nextham_spectral_diagnostics_io import _freeze, _receipt, _scored


def small_prediction(degrees, epsilon, *, complex_metric=False):
    a = np.deg2rad(degrees)
    c, s = np.cos(a), np.sin(a)
    q = np.array([[c, -s], [s, c]])
    if complex_metric:
        # A shared nonsingular congruence. Original eigenvalues are unchanged.
        q = np.array([[1., .2j], [.15, 1.2]]) @ q
    ref = np.stack([np.diag([1., 2.]), np.diag([-2., 3.])])
    pred = ref.copy()
    pred[0] = epsilon * np.eye(2)
    metric = q @ q.conj().T if complex_metric else np.eye(2)
    return q @ ref @ q.conj().T, q @ pred @ q.conj().T, metric


@pytest.mark.parametrize("degrees", [0, 5, 25])
@pytest.mark.parametrize("epsilon", [0., 1.e-8, 1.e-5])
@pytest.mark.parametrize("complex_metric", [False, True])
def test_vanishing_spin_block_after_receipt_verification(tmp_path, degrees, epsilon, complex_metric):
    t, h, s = small_prediction(degrees, epsilon, complex_metric=complex_metric)
    marker, meta = _scored(tmp_path, dict(H_ref=t, H_pred=h, S=s), occupied=1)
    row, intent = _receipt(meta)
    pair = load_scored_kpair(marker, intent=intent, **_freeze(tmp_path, row))
    assert pair.verified
    report = diagnose(*pair[1:], occupied=1)
    expected = np.sort(np.concatenate([la.eigvalsh(x, s, lower=False) for x in h]))
    np.testing.assert_allclose(report["predicted_levels_ev"], expected, rtol=0., atol=1e-12)
    for key in ("gap_ev", "margin_ev"):
        assert report["rows"]["D0"][key] == pytest.approx(2 + epsilon, abs=1e-12, rel=0.)
    for key in ("D0_additive_ev", "lowdin_additive_ev"):
        assert report["checks"][key] < 1e-12
    for key in ("original_pencil_residual", "original_pencil_S_orthogonality",
                "normalized_residual", "S_orthogonality"):
        assert report["checks"][key] <= 1e-10


def test_a_tiny_but_invalid_eigenpair_cannot_skip_the_relative_check():
    h = torch.eye(2, dtype=torch.double) * 1e-16
    u = torch.eye(2, dtype=torch.double)
    e = torch.zeros(2, dtype=torch.double)
    with pytest.raises(ValueError, match="normalized_residual"):
        _Checks().eigenpairs("bad", h, e, u, u, original=True)


@pytest.mark.parametrize("matrix", ["H_ref", "H_pred", "S"])
def test_tiny_block_does_not_relax_physical_input_checks(matrix):
    t, h, s = small_prediction(25, 0., complex_metric=True)
    target = dict(H_ref=t, H_pred=h, S=s)[matrix]
    target[..., 0, 1] += 5e-10j
    with pytest.raises(ValueError, match="hermiticity"):
        diagnose(t, h, s, occupied=1)
