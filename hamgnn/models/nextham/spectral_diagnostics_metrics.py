# SPDX-License-Identifier: GPL-3.0-only
"""Rank, filling and cluster conventions for offline collinear diagnostics."""
import numpy as np


TIE_EV = 1.e-8
RATIO_TIE = 1.e-12

# Reporting bands for small double-precision controls, never solver tolerances.
RISK_BAND_EV = 1.e-12
LEAKAGE_BAND_STATES = 1.e-10
LEAKAGE_THRESHOLD_STATES = .5


def _boundary(distance, unit, half_width):
    status = "unavailable"
    if distance is not None:
        status = "boundary_uncertain" if abs(distance) <= half_width else "definite"
    return dict(signed_distance=distance, unit=unit, half_width=half_width, status=status,
                raw_denominator=int(distance is not None), definite_denominator=int(status == "definite"))


def event_report(separation_ev, leakage_states):
    """Retain exact threshold decisions even when their sign is numerically fragile."""
    excess = None if leakage_states is None else leakage_states - LEAKAGE_THRESHOLD_STATES
    return dict(projected_risk=None if separation_ev is None else bool(separation_ev <= 0.),
                leakage_event=None if excess is None else bool(excess >= 0.),
                leakage_threshold_states=LEAKAGE_THRESHOLD_STATES,
                risk_boundary=_boundary(separation_ev, "eV", RISK_BAND_EV),
                leakage_boundary=_boundary(excess, "states", LEAKAGE_BAND_STATES))


def expand(ascending, start, stop, tol=TIE_EV):
    """Expand a zero-based half-open interval through adjacent ties."""
    while 0 < start < len(ascending) and ascending[start] - ascending[start - 1] <= tol:
        start -= 1
    while 0 < stop < len(ascending) and ascending[stop] - ascending[stop - 1] <= tol:
        stop += 1
    return start, stop


def rank_windows(d, occupied, window=None, frontier=None):
    """Return zero-based half-open fixed energy and projection intervals."""
    n = occupied
    if type(n) is not int or not 0 < n < 2 * d:
        raise ValueError("occupied must be between 1 and 2*D-1 for a spacing")
    if window is None:
        window = (max(1, n - 10), min(2 * d, n + 10))
    if (not isinstance(window, (list, tuple)) or len(window) != 2
            or any(type(i) is not int for i in window)
            or not 1 <= window[0] <= n < window[1] <= 2 * d):
        raise ValueError("window must be a one-based rank interval covering N and N+1")
    interval = (window[0] - 1, window[1])
    if frontier is None:
        frontier = min(n, 2 * d - n, 8)
    if type(frontier) is not int or not 1 <= frontier <= min(n, 2 * d - n):
        raise ValueError("frontier must fit both sides of the filling")
    return interval, (n - frontier, n + frontier)


def _matched_ranks(ratios, low):
    # Never split a high-end cluster to force a control of exactly equal rank.
    cut, _ = expand(ratios, len(ratios) - low, len(ratios), RATIO_TIE)
    high = len(ratios) - cut
    return dict(rank=low, high_rank=high, rank_difference=high - low,
                rank_mismatch=high != low, empty=low == 0, full=low == len(ratios))


def overlap_ranks(s, threshold):
    """Select whole clusters, including a cluster tied to the cutoff itself.

    Treat the cutoff as a virtual member during clustering. It can connect
    neighbors on either side and can touch the first value even if raw_rank
    is zero. Report the original exact comparison and both possible ranks.
    """
    ratios = s / s[-1]
    raw = int(np.searchsorted(ratios, threshold, side="right"))
    distances = np.abs(ratios - threshold)
    touching = np.flatnonzero(distances <= RATIO_TIE)
    low, cluster, excluded = raw, None, None
    if touching.size:
        start, low = expand(ratios, int(touching[0]), int(touching[-1]) + 1, RATIO_TIE)
        cluster = dict(first=start + 1, last=low, size=low - start,
                       min_ratio=float(ratios[start]), max_ratio=float(ratios[low - 1]))
        excluded = _matched_ranks(ratios, start)
    return dict(threshold=threshold, raw_rank=raw, ratio_tie=RATIO_TIE,
                distance_to_threshold=float(distances.min()), boundary_cluster=cluster,
                rank_sensitive=cluster is not None, excluded=excluded,
                **_matched_ranks(ratios, low))


class Levels:
    """Per-spin sorted eV levels with a fixed joint electron count.

    The up count may be unique even if a same-spin tie makes the occupied
    projector ambiguous. Never infer uniqueness of one from the other.
    """

    def __init__(self, energies, occupied):
        self.energies = energies
        self.dim = energies.shape[1]
        self.n = n = occupied
        self.order = np.argsort(energies, axis=None, kind="stable")
        self.joint = e = energies.ravel()[self.order]
        self.gap = float(e[n] - e[n - 1])
        self.ambiguous = self.gap <= TIE_EV
        self.bounds = self.up_range(TIE_EV)
        self.up = self.bounds[0] if self.bounds[0] == self.bounds[1] else None
        self.counts = (self.up, n - self.up) if self.up is not None else None
        self.starts = np.r_[0, 1 + np.flatnonzero(np.diff(e) > TIE_EV)]
        self.stops = np.r_[self.starts[1:], len(e)]

    def up_to(self, n):
        return int(np.count_nonzero(self.order[:n] < self.dim))

    def up_range(self, tolerance):
        """Count the mandatory states and fill the rest from the entire tied cluster."""
        n = self.n
        lo, hi = expand(self.joint, n - 1, n, tolerance)
        before, through = self.up_to(lo), self.up_to(hi)
        return [max(before, through - (hi - n)), min(through, before + n - lo)]

    def margin(self, counts):
        if counts is None:
            return None
        filled = [e[c - 1] for e, c in zip(self.energies, counts) if c]
        empty = [e[c] for e, c in zip(self.energies, counts) if c < self.dim]
        return float(min(empty) - max(filled))

    def _errors(self, reference, start, stop):
        delta = self.joint[start:stop] - reference.joint[start:stop]
        center = float(delta.mean())
        return dict(first=start + 1, last=stop, count=stop - start,
                    mean_error_ev=center, mae_ev=float(np.abs(delta).mean()),
                    centered_mae_ev=float(np.abs(delta - center).mean()))

    def score(self, reference, window):
        """Keep fixed-rank errors alongside a common, tie-complete comparison."""
        start, stop = window
        fixed = self._errors(reference, start, stop)
        # A tie in one spectrum can expose another tie in the other spectrum.
        while True:
            left, right = expand(self.joint, *expand(reference.joint, start, stop))
            if (left, right) == (start, stop):
                break
            start, stop = left, right
        margin = self.margin(reference.counts)
        # A disjoint pair of intervals rules out every common filling. For
        # overlapping intervals only two singletons certify equal counts.
        disjoint = self.bounds[1] < reference.bounds[0] or reference.bounds[1] < self.bounds[0]
        counts_known = self.up is not None and reference.up is not None
        wrong = disjoint if disjoint or counts_known else None
        negative = margin < 0 if margin is not None else None
        legacy = not (self.ambiguous or reference.ambiguous)
        return dict(gap_ev=self.gap, gap_error_ev=self.gap - reference.gap,
                    margin_ev=margin, margin_error_ev=None if margin is None else margin - reference.gap,
                    spin_up=self.up, spin_up_range=self.bounds, ambiguous=self.ambiguous,
                    count_certain=self.up is not None, projector_unique=not self.ambiguous,
                    definite_count_conflict=disjoint, wrong_up=wrong, negative_margin=negative,
                    historical_wrong_up=wrong if legacy else None,
                    historical_negative_margin=negative if legacy else None,
                    fixed_window=fixed, window=self._errors(reference, start, stop),
                    leakage=None)
