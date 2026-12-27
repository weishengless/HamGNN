# SPDX-License-Identifier: GPL-3.0-only
"""Rank, filling and cluster conventions for offline collinear diagnostics."""
import numpy as np


TIE_EV = 1.e-8
RATIO_TIE = 1.e-12


def expand(ascending, start, stop, tol=TIE_EV):
    """Expand a zero-based half-open interval through adjacent ties."""
    while 0 < start < len(ascending) and ascending[start] - ascending[start - 1] <= tol:
        start -= 1
    while 0 < stop < len(ascending) and ascending[stop] - ascending[stop - 1] <= tol:
        stop += 1
    return start, stop


def overlap_ranks(s, threshold):
    """Low and matched high ranks on the unmodified, ascending S spectrum."""
    ratios = s / s[-1]
    raw = int(np.searchsorted(ratios, threshold, side="right"))
    _, low = expand(ratios, 0, raw, RATIO_TIE)
    cut, _ = expand(ratios, len(s) - low, len(s), RATIO_TIE)
    high = len(s) - cut
    return dict(threshold=threshold, raw_rank=raw, rank=low, high_rank=high,
                rank_difference=high - low, empty=low == 0, full=low == len(s))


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
        lo, hi = expand(e, n - 1, n)
        before = self.up_to(lo)
        through = self.up_to(hi)
        lower, upper = max(before, through - (hi - n)), min(through, before + n - lo)
        self.bounds = [lower, upper]
        self.up = lower if lower == upper else None
        self.counts = (lower, n - lower) if self.up is not None else None
        self.starts = np.r_[0, 1 + np.flatnonzero(np.diff(e) > TIE_EV)]
        self.stops = np.r_[self.starts[1:], len(e)]

    def up_to(self, n):
        return int(np.count_nonzero(self.order[:n] < self.dim))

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
        unique = not (self.ambiguous or reference.ambiguous)
        return dict(gap_ev=self.gap, gap_error_ev=self.gap - reference.gap,
                    margin_ev=margin, margin_error_ev=None if margin is None else margin - reference.gap,
                    spin_up=self.up, spin_up_range=self.bounds, ambiguous=self.ambiguous,
                    negative_margin=(margin < 0) if unique else None,
                    wrong_up=(self.up != reference.up) if unique else None,
                    fixed_window=fixed, window=self._errors(reference, start, stop),
                    leakage=None)
