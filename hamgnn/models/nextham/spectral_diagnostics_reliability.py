# SPDX-License-Identifier: GPL-3.0-only
"""Conditioning of same-spin occupied projectors, independent of score agreement."""
import numpy as np

from .spectral_diagnostics_metrics import LEAKAGE_THRESHOLD_STATES, TIE_EV


_MAX_REPLAY_DIM = 16


def _projectors(levels, relative_error):
    """Estimate the largest principal angle in each spin, at fixed joint filling."""
    if levels.ambiguous:
        return None
    result = []
    for e, n in zip(levels.energies, levels.counts):
        eta = relative_error * float(np.max(np.abs(e)))
        gap, angle = None, 0.  # Empty and full spaces do not rotate.
        if 0 < n < levels.dim:
            gap = float(e[n] - e[n - 1])
            # A perturbation of norm eta leaves at least gap - eta between
            # the computed occupied and exact unoccupied spectra. When the
            # two error intervals overlap there is no useful angle estimate.
            angle = eta / (gap - eta) if gap > 2 * eta else None
        result.append(dict(occupied=n, same_spin_gap_ev=gap, backward_error_ev=eta,
                           sin_theta_estimate=angle))
    return result


def _event_errors(ref, pred, prediction):
    if ref is None:
        return None, None
    risk = 0.
    leakage = 0. if pred is not None else None
    for i, (r, energies) in enumerate(zip(ref, prediction.energies)):
        # A rotation through theta moves a Rayleigh quotient by at most
        # the spectral width times sin(theta). Both extrema can move.
        a = r["sin_theta_estimate"]
        if a is None:
            risk = None
        elif risk is not None:
            risk = max(risk, 2. * float(energies[-1] - energies[0]) * a)
        if leakage is None:
            continue
        # L = N - tr(P_ref P_pred). For either projector perturbation,
        # trace against the smaller of the other subspace and its complement.
        p, q = r["occupied"], pred[i]["occupied"]
        rank = min(p, prediction.dim - p, q, prediction.dim - q)
        b = pred[i]["sin_theta_estimate"]
        if rank:
            leakage = None if a is None or b is None else leakage + rank * (a + b)
    return risk, leakage


def _replay(h_ref, h_pred, metric, ref, pred):
    """Independent 80-digit check of the two distances, never a replacement solve."""
    from mpmath import mp

    ctx = mp.clone()
    ctx.dps = 80

    def matrix(x):
        return ctx.matrix(x.detach().cpu().tolist())

    def separated(spectra, counts):
        top = max(e[k - 1] for e, k in zip(spectra, counts) if k)
        bottom = min(e[k] for e, k in zip(spectra, counts) if k < ref.dim)
        return bottom - top > TIE_EV

    inv = ctx.cholesky(matrix(metric))**-1
    filled, empty = [], []
    ref_spectra, pred_spectra = [], []
    leakage = ctx.zero
    for i, n in enumerate(ref.counts):
        a, b = [inv * matrix(x[i]) * inv.H for x in (h_ref, h_pred)]
        ea, u = ctx.eighe(a)
        ref_spectra.append(ea)
        if not pred.ambiguous:
            eb, v = ctx.eighe(b)
            pred_spectra.append(eb)
        if n:
            p = u[:, :n]
            filled.append(max(ctx.eighe(p.H * b * p, eigvals_only=True)))
        if n < ref.dim:
            q = u[:, n:]
            empty.append(min(ctx.eighe(q.H * b * q, eigvals_only=True)))
            if not pred.ambiguous and pred.counts[i]:
                leakage += ctx.fsum(abs(z)**2 for z in q.H * v[:, :pred.counts[i]])
    # A replay can corroborate a sign only at the same well-defined partition.
    if not separated(ref_spectra, ref.counts):
        return None, None
    defined = not pred.ambiguous and separated(pred_spectra, pred.counts)
    return (float(min(empty) - max(filled)),
            float(leakage - LEAKAGE_THRESHOLD_STATES) if defined else None)


def assess_events(events, ref, pred, h_ref, h_pred, metric, condition, checks):
    """Audit reliability after all original-pencil and intervention gates have passed."""
    # A normwise estimate, not a solver tolerance. Account for the scale of
    # complex dot products, both metric factors and measured backward errors.
    d = ref.dim
    rounding = 8 * np.finfo(float).eps
    relative = d * (condition * max(rounding, 2 * checks["original_pencil_residual"])
                    + checks["original_pencil_S_orthogonality"])
    left, right = _projectors(ref, relative), _projectors(pred, relative)
    rotation, leakage = _event_errors(left, right, pred)
    # The width bounds rotation only. A common c S contributes c U†SU,
    # so normalization and projection errors scale with the native |E|.
    # Charge the existing relative error scale once for each edge.
    projection = None if left is None else 2. * relative * float(np.max(np.abs(pred.energies)))
    risk = None if rotation is None else rotation + projection
    evidence = dict(reference=left, prediction=right, relative_error_estimate=relative)
    replay = None
    exact = None
    for i, (name, error) in enumerate((("risk", risk), ("leakage", leakage))):
        boundary = events[name + "_boundary"]
        distance, width = boundary["signed_distance"], boundary["half_width"]
        audit = dict(unit=boundary["unit"], error_estimate=error, reliable_sign=None,
                     method="unavailable", replay_distance=None)
        if name == "risk":
            audit.update(rotation_error_ev=rotation, projection_error_ev=projection)
        evidence[name] = audit
        if distance is None:
            continue
        if abs(distance) <= width:
            audit.update(method="fixed_band", reliable_sign=False)
            continue
        if error is not None and abs(distance) > error:
            audit.update(method="same_spin_gap", reliable_sign=True)
            continue
        # The estimated projector error can change the sign. On small
        # Hermitian inputs resolve conservative estimates independently.
        # Only this optional cubic multiprecision audit has a size limit.
        audit.update(method="unresolved_projector", reliable_sign=False)
        if exact is None:
            exact = d <= _MAX_REPLAY_DIM and all(x.equal(x.mH) for x in (metric, h_ref, h_pred))
        if exact:
            if replay is None:
                replay = _replay(h_ref, h_pred, metric, ref, pred)
            value = replay[i]
            audit.update(method="mpmath_80", replay_distance=value,
                         reliable_sign=(value is not None and abs(value) > width
                                        and (distance > 0) == (value > 0)))
        if not audit["reliable_sign"]:
            boundary.update(status="boundary_uncertain", definite_denominator=0)
    events["reliability"] = evidence
