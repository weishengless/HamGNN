# SPDX-License-Identifier: GPL-3.0-only
"""Compare a frozen score with independent direct solves at the same filling."""
import numpy as np
import torch

from .spectral_diagnostics_metrics import Levels, TIE_EV, expand


# The bracket only describes decision sensitivity. It never changes the raw
# tie rule. The separate absolute scalar budget has no relative component.
TIE_BAND_EV = 1.e-12
SCORE_ATOL_EV = 1.e-12


def filling_bracket(levels):
    """Inspect only links that can belong to the cluster spanning N and N+1."""
    low, high = TIE_EV - TIE_BAND_EV, TIE_EV + TIE_BAND_EV
    n = levels.n
    # Include both edge clusters even when the cut itself stays open.
    # Only the recomputed joint decisions can confer uncertainty.
    first, stop = expand(levels.joint, n - 1, n + 1, high)
    gaps = np.diff(levels.joint[first:stop])
    links = [dict(lower_rank=first + i + 1, spacing_ev=float(g),
                  distance_to_tau_ev=float(g - TIE_EV)) for i, g in enumerate(gaps)]

    def at(tol):
        return dict(tolerance_ev=tol, up=levels.up_range(tol),
                    projector_unique=levels.gap > tol)

    # A chain can change in several steps between the two endpoints. Retain
    # joint outcomes, never the Cartesian product of unrelated decisions.
    probes = [at(low), at(TIE_EV), at(high)]
    transitions = [at(float(tol)) for tol in np.unique(gaps[(gaps > low) & (gaps < high)])]
    states = {(tuple(p["up"]), p["projector_unique"]) for p in probes + transitions}
    result = dict(gap_ev=levels.gap, distance_to_tau_ev=levels.gap - TIE_EV,
                  links=links, lower=probes[0], raw=probes[1], upper=probes[2],
                  transitions=transitions,
                  count_sensitive=probes[0]["up"] != probes[2]["up"],
                  projector_sensitive=probes[0]["projector_unique"] != probes[2]["projector_unique"])
    return result, states


def _eigenvalues_only(h, s, n):
    """Replay on CPU in the original real or complex dtype of the verified operands."""
    h, s = torch.as_tensor(h), torch.as_tensor(s)
    dtype = torch.promote_types(h.dtype, s.dtype)
    lower = torch.linalg.cholesky(s.to(dtype))
    left = torch.linalg.solve_triangular(lower, h.to(dtype), upper=False)
    white = torch.linalg.solve_triangular(lower, left.mH, upper=False).mH
    return Levels(torch.linalg.eigvalsh(white).numpy(), n)


def _same_spin_blocks(direct, replay, start, stop, low):
    """Allow permutations only within clusters tied throughout both sweeps."""
    ranks = slice(start, stop)
    # Either spectrum can separate a pair at the lower endpoint. Compare
    # cumulative spin counts there and at both outer edges of the interval.
    direct_gaps = np.diff(direct.joint[ranks])
    replay_gaps = np.diff(replay.joint[ranks])
    cuts = np.r_[(direct_gaps > low) | (replay_gaps > low), True]

    def counts(levels):
        return np.cumsum(levels.order[ranks] < levels.dim)[cuts]

    return (direct.up_to(start) == replay.up_to(start)
            and np.array_equal(counts(direct), counts(replay)))


def _link_order(levels, context, states, h, s, condition):
    """Add at most one witnessed joint state when local links can exchange order."""
    low, high = TIE_EV - TIE_BAND_EV, TIE_EV + TIE_BAND_EV
    critical = [link for link in context["links"] if low < link["spacing_ev"] <= high]
    if len(critical) < 2 or levels.gap > high:
        return

    # Normwise FP64 scale for the metric transform and eigensolve. Each
    # spacing subtracts two levels, comparing two spacings involves four.
    eta = 8 * np.finfo(float).eps * levels.dim * condition * float(np.max(np.abs(levels.joint)))
    separation = float(np.diff(sorted(x["spacing_ev"] for x in critical)).min())
    info = dict(min_separation_ev=separation, order_error_estimate_ev=4 * eta,
                unresolved=bool(separation <= 4 * eta), added_state=False)
    context["link_order"] = info
    if not info["unresolved"]:
        return

    replay = _eigenvalues_only(h, s, levels.n)
    witness, _ = filling_bracket(replay)
    info["replay"] = dict(solver="eigvalsh", raw=witness["raw"], links=witness["links"])
    delta = float(np.max(np.abs(replay.energies - levels.energies)))
    info["max_level_difference_ev"] = delta
    # Match local ranks, spin blocks and both bracket endpoints. An unrelated
    # tie must not supply an interval missing from the direct sweep.
    start = context["links"][0]["lower_rank"] - 1
    stop = context["links"][-1]["lower_rank"] + 1
    consistent = (delta <= eta and _same_spin_blocks(levels, replay, start, stop, low)
                  and [v["lower_rank"] for v in context["links"]]
                  == [v["lower_rank"] for v in witness["links"]]
                  and all(context[k] == witness[k] for k in ("lower", "upper")))
    info["replay_consistent"] = bool(consistent)
    outcome = (tuple(replay.bounds), not replay.ambiguous)
    if not consistent or outcome in states:
        return

    # A new state must actually reverse two indistinguishable critical
    # links. Compare the latest joined and earliest unjoined direct gaps
    # in the order witnessed at the raw threshold of the replay.
    gaps = np.diff(replay.joint)
    joined, separate = [], []
    for link in context["links"]:
        g = link["spacing_ev"]
        taken = gaps[link["lower_rank"] - 1] <= TIE_EV
        if taken != (g <= TIE_EV) and not low < g <= high:
            return
        (joined if taken else separate).append(g)
    if joined and separate:
        inversion = max(joined) - min(separate)
        info["inversion_ev"] = inversion
        if 0. <= inversion <= 4 * eta and low < min(separate) <= max(joined) <= high:
            states.add(outcome)
            info["added_state"] = True


def _energy(b, c):
    if b is None or c is None:
        return dict(status="not_checked", reason="no pair of defined scalars")
    error = abs(b - c)
    if error > SCORE_ATOL_EV:
        return dict(status="mismatch", abs_error_ev=error, reason="outside the absolute eV budget")
    return dict(status="agree", abs_error_ev=error)


def _decision(possible, sensitive, reason):
    if not possible:
        return dict(status="mismatch", reason="incompatible with " + reason)
    if sensitive:
        return dict(status="boundary_uncertain", reason=reason + " changes within the tie bracket")
    return dict(status="agree")


def compare_score(reference, prediction, point, *, pair=None, condition=1.):
    """Compare after solving. A matched digest by itself supplies no numerical evidence."""
    ref, ref_states = filling_bracket(reference)
    pred, pred_states = filling_bracket(prediction)
    consumer = dict(reference_gap_ev=reference.gap, prediction_gap_ev=prediction.gap,
                    reference_up=reference.bounds, prediction_up=prediction.bounds,
                    margin_ev=prediction.margin(reference.counts))
    result = dict(tau_ev=TIE_EV, half_width_ev=TIE_BAND_EV, scalar_atol_ev=SCORE_ATOL_EV,
                  reference=ref, prediction=pred, consumer=consumer, producer=None)
    if point is None:
        return dict(**result, status="not_checked", reason="no independently pinned score scalars",
                    checks={}, affected_decisions=[], mismatches=[],
                    counts=dict(definite=0, boundary_uncertain=0, unavailable=0, not_checked=1))

    if pair is not None:
        _link_order(reference, ref, ref_states, pair.target, pair.overlap, condition)
        _link_order(prediction, pred, pred_states, pair.prediction, pair.overlap, condition)
    result["producer"] = dict(reference_gap_ev=point.reference_gap_ev,
                              prediction_gap_ev=point.prediction_gap_ev,
                              reference_up=list(point.reference_up),
                              prediction_up=list(point.prediction_up), margin_ev=point.margin_ev)
    checks = {}
    for name, context, states in (("reference", ref, ref_states), ("prediction", pred, pred_states)):
        gap = name + "_gap_ev"
        up = name + "_up"
        observed = result["producer"][gap]
        bounds = tuple(result["producer"][up])
        unique = observed > TIE_EV
        result["producer"][name + "_projector_unique"] = unique
        consumer[name + "_projector_unique"] = context["raw"]["projector_unique"]
        checks[gap] = _energy(observed, consumer[gap])
        checks[name + "_projector_unique"] = _decision(
            any(state[1] == unique for state in states), context["projector_sensitive"],
            name + " filling projector")
        checks[up] = _decision((bounds, unique) in states, context["count_sensitive"],
                               name + " spin range at the reported gap")

    # A possible switch of the *prediction* projector does not change the
    # reference counts used for the signed margin. Where B has a singleton
    # but C has a tie, independently evaluate m using that admissible count.
    first, last = point.reference_up
    b_defined = point.margin_ev is not None
    result["producer"]["margin_available"] = b_defined
    consumer["margin_available"] = consumer["margin_ev"] is not None
    available = {a == b for (a, b), _ in ref_states}
    counts_possible = (point.reference_up, point.reference_gap_ev > TIE_EV) in ref_states
    justified = (b_defined == (first == last)
                 and (b_defined == consumer["margin_available"] or counts_possible))
    checks["margin_available"] = _decision(justified, len(available) > 1,
                                           "margin availability at the reference counts")
    signed = consumer["margin_ev"]
    if signed is None and b_defined and justified:
        signed = prediction.margin((first, reference.n - first))
    checks["margin_ev"] = _energy(point.margin_ev, signed)
    checks["margin_ev"]["compared_to_ev"] = signed

    failed = [key for key, v in checks.items() if v["status"] == "mismatch"]
    affected = [key for key, v in checks.items() if v["status"] == "boundary_uncertain"]
    status = "mismatch" if failed else "boundary_uncertain" if affected else "agree"
    missing = sum(item["status"] == "not_checked" for item in checks.values())
    counts = dict(definite=len(checks) - missing - len(affected),
                  boundary_uncertain=len(affected), unavailable=missing, not_checked=0)
    return dict(**result, status=status, checks=checks, affected_decisions=affected,
                counts=counts, mismatches=failed)
