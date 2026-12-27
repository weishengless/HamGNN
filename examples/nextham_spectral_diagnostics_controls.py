# SPDX-License-Identifier: GPL-3.0-only
"""Compare three frozen alarms against two independently defined events."""
from collections import Counter
import json

import numpy as np

from hamgnn.models.nextham.spectral_diagnostics import diagnose
from .nextham_spectral_diagnostics import synthetic_case


def _two_dimers():
    # The lowest S direction is benign. The second weak direction is corrupted.
    weights = np.r_[np.ones(8), 1.9995, .0005, 1.999, .001]
    modes = np.eye(12)
    for i in (8, 10):
        modes[i:i + 2, i:i + 2] = np.array([[1., 1.], [1., -1.]]) / np.sqrt(2.)
    s = (modes * weights) @ modes.T
    levels = np.array([[-9., -7., -5., -3., 0., 1., 3., 5., 13., 12., 7., 10.],
                       [-10., -8., -6., -4., -2., 2., 4., 6., 14., 11., 8., 9.]])
    target = (modes * (weights * levels)[:, None, :]) @ modes.T
    prediction = target.copy()
    prediction[0] -= .0101 * np.outer(modes[:, -1], modes[:, -1])
    return target, prediction, s, 10


def _original_cases():
    for name in ("fixture", "plus", "minus", "high"):
        yield name, synthetic_case(name)
    yield "two_dimers", _two_dimers()
    t = np.array([np.diag([-3., -1., 1., 3.]), np.diag([-4., -2., 2., 4.])])
    h = t.copy()
    h[0, 0, 0], h[0, 3, 3] = 3., -3.
    yield "isospectral", (t, h, np.eye(4), 4)
    t = np.array([np.diag([-2., 3.]), np.diag([-1., 4.])])
    h = t.copy()
    h[0, 1, 1] = -1.5
    yield "spin", (t, h, np.eye(2), 2)
    h = t.astype(complex)
    h[0, 0, 1], h[0, 1, 0] = 2j, -2j
    yield "mixing", (t, h, np.eye(2), 2)
    t, _, s, n = synthetic_case("minus")
    yield "low_zero", (t, t, s, n)


def _prediction_alarms(h, s, n):
    # Pairwise normalized overlap and the original minimum-mode Rayleigh test.
    diag = s.diagonal().real
    i, j = np.tril_indices(len(s), k=-1)
    rho = np.max(abs(s[i, j]) / np.sqrt(diag[i] * diag[j]))
    pair = (1 - rho) / (1 + rho) <= .001
    w, v = np.linalg.eigh(s)
    mode = False
    if w[0] / w[-1] <= .001:
        stop = np.flatnonzero(np.r_[np.diff(w / w[-1]) > 1e-12, True])[0] + 1
        u = v[:, :stop] / np.sqrt(w[:stop])
        minimum = np.linalg.eigvalsh(u.conj().T @ (h @ u)).min()
        estimates = (np.diagonal(h, axis1=-2, axis2=-1).real / diag).ravel()
        mode = minimum < np.partition(estimates, n - 1)[n - 1]
    return bool(pair), bool(mode)


def _evaluate(name, case):
    target, h, s, n = case
    result = diagnose(target, h, s, occupied=n, frontier=2 if name == "isospectral" else None)
    pair, mode = _prediction_alarms(h, s, n)
    edges = result["edges"]
    return dict(case=name, separation_ev=edges["separation_ev"],
                leakage_states=result["rows"]["D0"]["leakage"]["states"],
                risk=result["events"]["projected_risk"], leak_event=result["events"]["leakage_event"],
                narrow=edges["narrow_separation_ev"] <= 0, pair=pair, mode=mode)


def _tables(rows):
    result = {}
    for truth in ("risk", "leak_event"):
        result[truth] = {}
        for alarm in ("pair", "mode", "narrow"):
            counts = Counter((row[truth], row[alarm]) for row in rows)
            result[truth][alarm] = dict(tp=counts[True, True], fn=counts[True, False],
                                        fp=counts[False, True], tn=counts[False, False])
    return result


def controls():
    """Preserve the first nine examples as a separate cohort."""
    original = [_evaluate(name, case) for name, case in _original_cases()]
    extra = [_evaluate(name, synthetic_case(name)) for name in ("strong-pq", "inverted-qq")]
    return dict(original=original, additional=extra, original_counts=_tables(original),
                extended_counts=_tables(original + extra))


if __name__ == "__main__":
    print(json.dumps(controls(), indent=2, allow_nan=False))
