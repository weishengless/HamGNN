# SPDX-License-Identifier: GPL-3.0-only
"""Offline spectra and label-dependent interventions at one collinear k point.

Both Hamiltonians are final eV matrices in the same active PAO order and
energy gauge. All solves keep the physical metric and the complete basis.
No routine in this module is a loss or a correction for inference.
"""
from copy import deepcopy
import math

import numpy as np
import torch

from .spectral_diagnostics_comparison import compare_score
from .spectral_diagnostics_io import HERMITIAN_ATOL, KPair, load_kpair, load_scored_kpair
from .spectral_diagnostics_metrics import (
    Levels, TIE_EV, event_report, expand, overlap_ranks, rank_windows,
)
from .spectral_diagnostics_reliability import assess_events

__all__ = ["SpectralReference", "diagnose", "diagnose_kpair", "load_kpair", "load_scored_kpair"]

_NUM = 1.e-10
_EV = 1.e-7
_PROB = 1.e-8
_CUTOFFS = (("s4", 1.e-4), ("s3", 1.e-3), ("s2", 1.e-2))
_ORBITALS = ("Cr-d", "Cr-f", "O-p", "Cl-p", "other")


def _array(tensor):
    return tensor.detach().cpu().resolve_conj().numpy()


def _peak(tensor):
    return float(tensor.abs().amax())


def _with_diagonal(matrix, diagonal):
    result = matrix.clone()
    result.diagonal(dim1=-2, dim2=-1).add_(diagonal)
    return result


def _project(matrix, basis):
    return basis.mH @ (matrix @ basis)


class _Checks(dict):
    """Worst observed defects, with the unrounded value on failure."""

    def check(self, key, defect, limit=_NUM, label=""):
        value = float(defect)
        if not math.isfinite(value) or value > limit:
            raise ValueError(f"{label} {key} = {value!r} exceeds {limit!r}")
        self[key] = max(self.get(key, 0.), value)

    def matrix(self, name, value, shape):
        x = torch.as_tensor(value)
        if x.shape != shape or x.dtype not in (torch.float64, torch.complex128):
            raise ValueError(f"{name} must be float64 or complex128 with shape {shape}")
        if not torch.isfinite(x).all():
            raise ValueError(f"{name} must be finite")
        self.check(name + "_non_hermiticity", _peak(x - x.mH), HERMITIAN_ATOL)
        return x.to(torch.complex128)

    def eigenpairs(self, name, h, e, u, s=None, *, original=False):
        su = u if s is None else s @ u
        residual = torch.linalg.vector_norm(h @ u - su * e.unsqueeze(-2), dim=-2)
        metric_norm = math.sqrt(u.size(-2)) if s is None else torch.linalg.matrix_norm(s)
        scale = torch.linalg.matrix_norm(h).unsqueeze(-1) + e.abs() * metric_norm
        scale = scale * torch.linalg.vector_norm(u, dim=-2)
        # Only an exact zero over zero has a defined zero defect here.
        exact_zero = (scale == 0) & (residual == 0)
        defect = float(torch.where(exact_zero, 0., residual / scale).amax())
        self.check("normalized_residual", defect, label=name)
        gram = u.mH @ su
        gram.diagonal(dim1=-2, dim2=-1).sub_(1)
        key = "orthogonality" if s is None else "S_orthogonality"
        orth = _peak(gram)
        self.check(key, orth, label=name)
        if original:
            self.check("original_pencil_residual", defect, label=name)
            self.check("original_pencil_S_orthogonality", orth, label=name)
        return defect, orth

    def solve(self, name, h):
        if h.size(-1) == 0:
            return h.real.new_empty(0), h
        self.check("operator_non_hermiticity", _peak(h - h.mH), label=name)
        values, vectors = torch.linalg.eigh(h)
        self.eigenpairs(name, h, values, vectors)
        return values, vectors

    def relative(self, name, actual, expected):
        norm = torch.linalg.vector_norm(expected)
        error = torch.linalg.vector_norm(actual - expected)
        self.check(name, error / norm if norm else error)

    def compare(self, name, first, second, ref, window):
        start, stop = window
        delta = first.joint[start:stop] - second.joint[start:stop]
        self.check(name + "_levels_ev", np.abs(delta).max(), _EV)
        self.check(name + "_gap_ev", abs(first.gap - second.gap), _EV)
        if ref.counts is not None:
            diff = first.margin(ref.counts) - second.margin(ref.counts)
            self.check(name + "_margin_ev", abs(diff), _EV)
        if not (first.ambiguous or second.ambiguous) and first.up != second.up:
            raise ValueError(f"{name} up counts disagree: {first.up}, {second.up}")


def _leakage(checks, overlap, ref, pred, tags=None):
    """Use actual filled columns of each spin. The two expressions are independent sums."""
    mass = overlap.abs().square()
    checks.check("overlap_row", _peak(mass.sum(-1) - 1), _PROB)
    checks.check("overlap_column", _peak(mass.sum(-2) - 1), _PROB)
    if ref.ambiguous or pred.ambiguous:
        return None
    leak, kept, selected = [], [], []
    for spin, (p, count) in enumerate(zip(ref.counts, pred.counts)):
        q_mass = float(mass[spin, p:, :count].sum())
        p_mass = float(mass[spin, :p, :count].sum())
        checks.check("leak_identity_spin", abs(q_mass - (count - p_mass)), _PROB)
        checks.check("leak_lower_bound", max(0., count - p - q_mass), _PROB)
        leak.append(q_mass)
        kept.append(p_mass)
        if tags is not None:
            selected.append(int(tags[spin][:count].sum()))
            checks.check("integer_Q_spin", abs(selected[-1] - q_mass), _PROB)
    total = sum(leak)
    forced = abs(pred.up - ref.up)
    checks.check("leak_identity", abs(total - (pred.n - sum(kept))), _PROB)
    if tags is not None:
        checks.check("integer_Q", abs(sum(selected) - total), _PROB)
    return dict(states=total, up=leak[0], down=leak[1], fraction=total / pred.n,
                spin_forced=forced, excess=total - forced, p_mass=sum(kept),
                selected_q=sum(selected) if selected else None,
                selected_q_by_spin=selected or None)


def _sensitive(a, b):
    """Whether alternative masks give distinct local outcomes at audit precision."""
    if a["spin_up_range"] != b["spin_up_range"] or a["ambiguous"] != b["ambiguous"]:
        return True
    for key in ("gap_ev", "margin_ev"):
        if a[key] is not None and abs(a[key] - b[key]) > _EV:
            return True
    if a["leakage"] is not None:
        return abs(a["leakage"]["states"] - b["leakage"]["states"]) > _PROB
    return False


def _shares(matrix, n, checks):
    mass = matrix.abs().square()
    total = float(mass.sum())
    if total == 0.:
        return dict(squared_frobenius=0., LL=None, LR_RL=None, RR=None)
    ll = float(mass[:, :n, :n].sum()) / total
    lr = float(mass[:, :n, n:].sum()) / total
    rl = float(mass[:, n:, :n].sum()) / total
    rr = float(mass[:, n:, n:].sum()) / total
    checks.check("partition", abs(ll + lr + rl + rr - 1))
    return dict(squared_frobenius=total, LL=ll, LR_RL=lr + rl, RR=rr)


def _hermitian_form(product, checks, *, family="restriction", label=""):
    """Evaluate ½(〈u,Hv〉 + 〈Hu,v〉) for a checked Hermitian operator."""
    skew = _peak(product - product.mH)
    checks.check(family + "_non_hermiticity_ev", skew, label=label)
    form = .5 * (product + product.mH) if skew else product
    checks.check(family + "_assembly_ev", _peak(form - product) if skew else 0., label=label)
    return form


def _block_pairs(matrix, counts, checks, prefix):
    """Return one complete PP and QQ eigensystem per spin, allowing empty blocks."""
    return [(checks.solve(prefix + "_P", h[:n, :n]), checks.solve(prefix + "_Q", h[n:, n:]))
            for h, n in zip(matrix, counts)]


def _extreme(blocks, side):
    """Take an entire extremal cluster across both spins, allowing unequal sizes."""
    levels = [_array(pair[side][0]) for pair in blocks]
    values = np.concatenate(levels)
    ids = np.argsort(values, kind="stable")
    if side == 0:
        ids = ids[::-1].copy()
    stop = int(np.flatnonzero(np.r_[np.abs(np.diff(values[ids])) > TIE_EV, True])[0]) + 1
    chosen = ids[:stop]
    spins = (chosen >= len(levels[0])).astype(int)
    local = chosen - spins * len(levels[0])
    return dict(energy_ev=float(values[chosen[0]]), cluster_size=stop,
                spin_counts=[int((spins == x).sum()) for x in (0, 1)]), spins, local


def _combine(blocks, ref_e, name, shift):
    """Spectator levels stay present. A centered mask shifts only the spectator."""
    vals, vecs, tags = [], [], []
    for e, (pp, qq) in zip(ref_e, blocks):
        p, q = pp[0].numel(), qq[0].numel()
        ep, vp = pp
        eq, vq = qq
        if name.startswith("D1"):
            eq = e[p:] + shift
            vq = torch.eye(q, dtype=vp.dtype, device=e.device)
        if name.startswith("D2"):
            ep = e[:p] + shift
            vp = torch.eye(p, dtype=vq.dtype, device=e.device)
        levels, order = torch.cat((ep, eq)).sort(stable=True)
        vals.append(levels)
        vecs.append(torch.block_diag(vp, vq).index_select(1, order))
        tags.append(order >= p)
    return torch.stack(vals), torch.stack(vecs), tags


def _mean_squares(x, counts, spans):
    """Pool actual same-spin entries as in SubspaceReference, counting PQ once."""
    pairs = [(a[:p, :p], a[p:, p:], a[:p, p:], a[w, w])
             for a, p, w in zip(x, counts, spans)]
    result = {}
    for key, pieces in zip(("pp", "qq", "pq", "frontier"), zip(*pairs)):
        count = sum(v.numel() for v in pieces)
        total = sum(float(v.abs().square().sum()) for v in pieces)
        result[key] = dict(entries=count, mse_ev2=total / count if count else 0.)
    return result


class SpectralReference:
    """Cache a double-precision physical reference for repeated frozen predictions.

    H_ref has shape [2,D,D] (up then down), S has shape [D,D]. Both can be
    float64 or complex128 arrays or tensors. S selects the compute device.
    The default one-based, inclusive window is N-10 to N+10, clipped to the
    available levels. The default reference frontier takes up to eight ranks
    on each side of N. Neither window restricts the full-space solves.
    """

    @torch.no_grad()
    def __init__(self, H_ref, S, *, occupied, window=None, frontier=None, orbital_groups=None):
        self.checks = checks = _Checks()
        s = torch.as_tensor(S)
        if s.ndim != 2 or not len(s):
            raise ValueError("S must be a nonempty square matrix")
        d = self.dim = len(s)
        n = occupied
        self.window, frontier_ranks = rank_windows(d, n, window, frontier)
        self.groups = None
        if orbital_groups is not None:
            labels = np.asarray(orbital_groups)
            if labels.shape != (d,) or not np.isin(labels, _ORBITALS).all():
                raise ValueError(f"expected one orbital label from {_ORBITALS} per active PAO")
            self.groups = labels.copy()

        self.S = checks.matrix("S", s, (d, d)).clone()
        self.h = checks.matrix("H_ref", H_ref, (2, d, d)).to(s.device).clone()
        self.s, self.v = checks.solve("S", self.S)
        if self.s[0] <= 0:
            raise ValueError(f"S must be positive definite, minimum eigenvalue = {float(self.s[0])!r}")
        self.lower = torch.linalg.cholesky(self.S)
        self.e, self.u = self._generalized("reference", self.h, checks)
        self.su = self.S @ self.u
        self.ref = Levels(_array(self.e), n)
        self.shift_ranks = expand(self.ref.joint, *self.window)
        self.frontier = expand(self.ref.joint, *frontier_ranks)
        a, b = self.frontier
        i, j = self.ref.up_to(a), self.ref.up_to(b)
        self.spans = (slice(i, j), slice(a - i, b - j))

        # In V coordinates the full Löwdin transform is diagonal in s.
        self.root = self.s.sqrt()
        self.lowdin = self.v / self.root
        self.h0 = _project(self.h, self.lowdin)
        self.rotation = (self.v * self.root).mH @ self.u
        self.ranks = {key: overlap_ranks(_array(self.s), cutoff) for key, cutoff in _CUTOFFS}
        checks.relative("S_reconstruction", (self.v * self.s) @ self.v.mH, self.S)
        self.reference = self.ref.score(self.ref, self.window)
        zero = _leakage(checks, self.u.mH @ self.su, self.ref, self.ref)
        self.reference["leakage"] = zero
        if zero is not None:
            checks.check("zero_leakage", zero["states"], _PROB)

    def _generalized(self, name, h, checks):
        # Cholesky congruence is independent of the S eigendecomposition.
        left = torch.linalg.solve_triangular(self.lower, h, upper=False)
        white = torch.linalg.solve_triangular(self.lower, left.mH, upper=False).mH
        e, z = checks.solve(name, white)
        u = torch.linalg.solve_triangular(self.lower.mH, z, upper=True)
        checks.eigenpairs(name, h, e, u, self.S, original=True)
        return e, u

    def _row(self, e, overlap, checks, tags=None):
        levels = Levels(_array(e), self.ref.n)
        row = levels.score(self.ref, self.window)
        row["leakage"] = _leakage(checks, overlap, self.ref, levels, tags)
        return levels, row

    def _matched(self, name, e, overlap, direct, row, checks):
        levels, replay = self._row(e, overlap, checks)
        checks.compare(name, levels, direct, self.ref, self.window)
        if replay["leakage"] is not None and row["leakage"] is not None:
            error = abs(replay["leakage"]["states"] - row["leakage"]["states"])
            checks.check(name + "_leakage", error, _PROB)

        return levels

    def _physical_check(self, name, operator, e, z, checks, *, lowdin=False):
        # Transform the hybrid back by congruence. Its metric stays physical S.
        basis = self.lowdin if lowdin else self.u
        dual = self.v * self.root if lowdin else self.su
        h = dual @ (operator @ dual.mH)
        residual, orth = checks.eigenpairs(name, h, e, basis @ z, self.S)
        if lowdin:
            checks.check("D5_hybrid_residual", residual, label=name)
            checks.check("D5_hybrid_S_orthogonality", orth, label=name)

    def _parts(self, error_parts, delta, checks):
        if error_parts is None:
            return None
        if set(error_parts) != {"onsite", "near", "far"}:
            raise ValueError("error_parts requires onsite, near and far matrices")
        parts = {k: checks.matrix(k, v, delta.shape).to(delta.device) for k, v in error_parts.items()}
        checks.check("parts_reconstruction_ev", _peak(sum(parts.values()) - delta), _EV)
        return parts

    def _profile(self, coefficients, checks, parts=None):
        """Average cluster projectors, never the amplitudes of tied vectors."""
        size = sum(c.size(1) for c in coefficients)
        probabilities = np.zeros((2, self.dim))
        orbitals = np.zeros(self.dim)
        low = np.zeros(self.dim)
        terms = None if parts is None else dict.fromkeys(parts, 0.)
        for spin, c in enumerate(coefficients):
            if not c.size(1):
                continue
            probabilities[spin] = _array(c.abs().square().sum(1)) / size
            y = self.rotation[spin] @ c  # V† S^(1/2) times the PAO coefficients
            low += _array(y.abs().square().sum(1)) / size
            orbitals += _array((self.v @ y).abs().square().sum(1)) / size
            if parts is not None:
                u = self.u[spin] @ c
                for key, h in parts.items():
                    expectation = (u.conj() * (h[spin] @ u)).sum(0)
                    checks.check("imaginary_expectation_ev", _peak(expectation.imag), _EV)
                    terms[key] += float(expectation.real.sum()) / size
        for mass in (probabilities, orbitals, low):
            checks.check("projector_mass", abs(float(mass.sum()) - 1), _PROB)
        ref = self.ref
        ranked = probabilities.ravel()[ref.order]
        lo, hi = self.frontier
        cluster_weights = np.add.reduceat(ranked, ref.starts)
        index = int(cluster_weights.argmax())
        groups = None
        if self.groups is not None:
            groups = {key: float(orbitals[self.groups == key].sum()) for key in _ORBITALS}
        weights = {key: float(low[:r["rank"]].sum()) for key, r in self.ranks.items()}
        weights["high3"] = float(low[self.dim - self.ranks["s3"]["high_rank"]:].sum())
        return dict(cluster_size=size, spin_counts=[c.size(1) for c in coefficients],
                    p_in=float(ranked[lo:ref.n].sum()), p_out=float(ranked[:lo].sum()),
                    q_in=float(ranked[ref.n:hi].sum()), q_out=float(ranked[hi:].sum()),
                    dominant_ref_ranks=[int(ref.starts[index] + 1), int(ref.stops[index])],
                    dominant_weight=float(cluster_weights[index]),
                    reference_ev=float(ranked @ ref.joint), overlap_weights=weights,
                    orbitals=groups, parts_ev=terms)

    def _state_profiles(self, pred, overlap, checks):
        lo, hi = expand(pred.joint, *self.window)
        profiles = []
        for start, stop in zip(pred.starts, pred.stops):
            if stop <= lo or start >= hi:
                continue
            ids = pred.order[start:stop]
            cols = [overlap[spin][:, ids[ids // self.dim == spin] % self.dim]
                    for spin in (0, 1)]
            profile = self._profile(cols, checks)
            profile.update(first=int(start + 1), last=int(stop),
                           mean_ev=float(pred.joint[start:stop].mean()))
            profiles.append(profile)
        return profiles

    def _edge(self, blocks, side, checks, parts):
        edge, spins, local = _extreme(blocks, side)
        cols = []
        cluster = []
        for spin, p in enumerate(self.ref.counts):
            e, v = blocks[spin][side]
            ids = local[spins == spin]
            cluster.extend(_array(e)[ids])
            c = v.new_zeros((self.dim, len(ids)))
            span = slice(p, None) if side else slice(None, p)
            c[span] = v[:, ids]
            cols.append(c)
        profile = self._profile(cols, checks, parts)
        profile["energy_ev"] = edge["energy_ev"]
        profile["mean_ev"] = float(np.mean(cluster))
        if parts is not None:
            target = profile["mean_ev"] - profile["reference_ev"]
            checks.check("signed_parts_ev", abs(sum(profile["parts_ev"].values()) - target), _EV)
        return profile

    def _edges(self, projected, blocks, x, parts, checks):
        top = self._edge(blocks, 0, checks, parts)
        bottom = self._edge(blocks, 1, checks, parts)
        a, b = top["energy_ev"], bottom["energy_ev"]
        pure = _block_pairs(x, self.ref.counts, checks, "X")
        xp = _extreme(pure, 0)[0]
        xq = _extreme(pure, 1)[0]
        narrow = []
        for spin, (p, span) in enumerate(zip(self.ref.counts, self.spans)):
            h = projected[spin]
            narrow.append((checks.solve("narrow_P", h[span.start:p, span.start:p]),
                           checks.solve("narrow_Q", h[p:span.stop, p:span.stop])))
        narrow_p = _extreme(narrow, 0)[0]
        narrow_q = _extreme(narrow, 1)[0]
        a8, b8 = narrow_p["energy_ev"], narrow_q["energy_ev"]
        checks.check("interlacing_violation_ev", max(0., a8 - a, b - b8), _EV)
        v, c = self.ref.joint[self.ref.n - 1:self.ref.n + 1]
        return dict(p=top, q=bottom, a_ev=a, b_ev=b, separation_ev=b - a,
                    delta_p_ev=float(a - v), delta_q_ev=float(c - b), b_below_occupied=bool(b < v),
                    x_pp_max=xp, x_qq_min=xq, spread_ev=xp["energy_ev"] - xq["energy_ev"],
                    narrow_p=narrow_p, narrow_q=narrow_q, narrow_separation_ev=b8 - a8,
                    widening_ev=(b8 - a8) - (b - a), possible_miss=b8 > a8 and b <= a)

    def _interventions(self, x, projected, shift, parts, rows, checks):
        # Use Hermitian polarization for all restricted bilinear forms. In
        # floating point a compression can vanish even when H is large.
        # Audit both raw products before assembling any blocks. The full
        # projection, original pencils and their residuals remain untouched.
        projected = _hermitian_form(projected, checks)
        x = _hermitian_form(x, checks)
        blocks = _block_pairs(projected, self.ref.counts, checks, "diagonal")
        edges = self._edges(projected, blocks, x, parts, checks)
        d0 = rows["D0"]
        if not d0["ambiguous"]:
            checks.check("separation_above_margin_ev",
                         max(0., edges["separation_ev"] - d0["margin_ev"]), _EV)
            checks.check("margin_above_gap_ev", max(0., d0["margin_ev"] - d0["gap_ev"]), _EV)
            checks.check("spread_shortfall_ev",
                         max(0., -d0["gap_error_ev"] - edges["spread_ev"]), _EV)
        for name in ("D1", "D2", "D4", "D1c", "D2c"):
            c = shift if name.endswith("c") else 0.
            e, z, tags = _combine(blocks, self.e, name, c)
            mask = torch.zeros_like(projected)
            for spin, n in enumerate(self.ref.counts):
                for span, active in ((slice(None, n), not name.startswith("D2")),
                                     (slice(n, None), not name.startswith("D1"))):
                    block = mask[spin, span, span]
                    if active:
                        block.copy_(projected[spin, span, span])
                    else:
                        block.diagonal().copy_(self.e[spin, span] + c)
            self._physical_check(name, mask, e, z, checks)
            _, rows[name] = self._row(e, z, checks, tags)
        coupling = x.clone()
        for h, p in zip(coupling, self.ref.counts):
            h[:p, :p] = 0.
            h[p:, p:] = 0.
        d3 = _with_diagonal(coupling, self.e)
        e, z = checks.solve("D3", d3)
        self._physical_check("D3", d3, e, z, checks)
        levels, rows["D3"] = self._row(e, z, checks)
        if not levels.ambiguous:
            checks.check("D3_gap_shortfall_ev", max(0., -rows["D3"]["gap_error_ev"]), _EV)
            checks.check("D3_margin_shortfall_ev", max(0., -rows["D3"]["margin_error_ev"]), _EV)
            if levels.up != self.ref.up:
                raise ValueError(f"D3 changed up count from {self.ref.up} to {levels.up}")
        return edges

    def _d5_rows(self, key, ranks, predicted, shift, rows, checks, *, exclude=False):
        """One low selection and its own high-tail control, including trivial ranks."""
        n = ranks["rank"]
        names = {}
        high_control = key == "s3" or self.ranks[key]["rank_sensitive"]
        for centered in ((False, True) if key == "s3" else (False,)):
            c = shift if centered else 0.
            reference = _with_diagonal(self.h0, c)
            for form in (("remove", "touch", "high") if high_control else ("remove", "touch")):
                variant = form + ("_c" if centered else "")
                name = key + "_" + variant + ("_exclude" if exclude else "")
                names[variant] = name
                keep = slice(0, self.dim - ranks["high_rank"]) if form == "high" else slice(n, None)
                # A mask on F-cI followed by +cI keeps the full prediction
                # on selected entries and the shifted reference elsewhere.
                outer, inner = ((predicted, reference) if form == "touch"
                                else (reference, predicted))
                operator = outer.clone()
                operator[:, keep, keep] = inner[:, keep, keep]
                # Masking can leave a tiny block dominated by rounding skew.
                # Audit the assembled form first, then use the very same
                # Hermitian operator in the solve and the physical backcheck.
                operator = _hermitian_form(operator, checks, family="D5", label=name)
                e, z = checks.solve(name, operator)
                self._physical_check(name, operator, e, z, checks, lowdin=True)
                _, rows[name] = self._row(e, self.rotation.mH @ z, checks)
        return names

    def _overlap_controls(self, pred, delta, x, shift, direct, d0, rows, checks):
        raw = _project(delta, self.v)
        f = raw / self.root[:, None] / self.root[None, :]
        checks.check("F_non_hermiticity", _peak(f - f.mH))
        checks.relative("F_vs_X", _project(f, self.rotation), x)
        checks.check("shifted_F_ev", _peak(_with_diagonal(_with_diagonal(f, -shift), shift) - f), _EV)
        predicted = _project(pred, self.lowdin)
        checks.check("lowdin_additive_ev", _peak(predicted - (self.h0 + f)), _EV)
        e, z = checks.solve("Lowdin", predicted)
        checks.eigenpairs("Lowdin", pred, e, self.lowdin @ z, self.S, original=True)
        low = self._matched("lowdin_vs_direct", e, self.rotation.mH @ z, direct, rows["D0"], checks)
        checks.compare("lowdin_vs_D0", low, d0, self.ref, self.window)
        raw_norm = float(torch.linalg.vector_norm(raw))
        norm = float(torch.linalg.vector_norm(f))
        result = dict(raw_frobenius_ev=raw_norm, lowdin_frobenius_ev=norm,
                      amplification=norm / raw_norm if raw_norm else None, cutoffs={})
        for key, ranks in self.ranks.items():
            info = deepcopy(ranks)
            result["cutoffs"][key] = info
            info.update(raw=_shares(raw, info["rank"], checks),
                        lowdin=_shares(f, info["rank"], checks),
                        rows=self._d5_rows(key, info, predicted, shift, rows, checks),
                        outcome_sensitive=None)
            alt = info["excluded"]
            if alt is not None:
                alt.update(raw=_shares(raw, alt["rank"], checks),
                           lowdin=_shares(f, alt["rank"], checks),
                           rows=self._d5_rows(key, alt, predicted, shift, rows, checks, exclude=True))
                info["sensitive_rows"] = [
                    form for form, name in info["rows"].items()
                    if _sensitive(rows[name], rows[alt["rows"][form]])
                ]
                info["outcome_sensitive"] = bool(info["sensitive_rows"])
        return result

    @torch.no_grad()
    def diagnose(self, H_pred, *, error_parts=None):
        """Return a JSON-compatible report for one prediction, with energies in eV.

        Optional error_parts maps onsite, near and far to separately assembled
        [2,D,D] terms of H_pred - H_ref. A failed numerical check raises with
        the measured defect. A filling ambiguity is a reported outcome.
        """
        return self._diagnose(H_pred, error_parts, None)

    @torch.no_grad()
    def _diagnose(self, H_pred, error_parts, pair):
        checks = _Checks(self.checks)
        pred = checks.matrix("H_pred", H_pred, self.h.shape).to(self.S.device)
        delta = pred - self.h
        parts = self._parts(error_parts, delta, checks)
        e, vectors = self._generalized("direct", pred, checks)
        overlap = self.su.mH @ vectors
        direct, row = self._row(e, overlap, checks)
        rows = {"reference": deepcopy(self.reference), "D0": row}
        x = _project(delta, self.u)
        checks.check("X_non_hermiticity", _peak(x - x.mH))
        restored = self.su @ (x @ self.su.mH)
        checks.relative("X_reconstruction", restored, delta)
        checks.check("X_reconstruction_ev", _peak(restored - delta), _EV)
        lo, hi = self.shift_ranks
        diag = _array(x.diagonal(dim1=-2, dim2=-1)).ravel()
        shift = float(diag[self.ref.order[lo:hi]].real.mean())
        # Adding a large reference and nearly opposite error can destroy a
        # small spin block. Check that identity, but solve the direct projection.
        projected = _project(pred, self.u)
        checks.check("D0_additive_ev", _peak(projected - _with_diagonal(x, self.e)), _EV)
        centered = _with_diagonal(_with_diagonal(x, -shift), self.e)
        checks.check("shifted_D0_ev", _peak(_with_diagonal(centered, shift) - projected), _EV)
        w, z = checks.solve("D0", projected)
        checks.eigenpairs("D0", pred, w, self.u @ z, self.S, original=True)
        d0 = self._matched("D0_vs_direct", w, z, direct, row, checks)
        edges = states = errors = None
        if not self.ref.ambiguous:
            errors = _mean_squares(x, self.ref.counts, self.spans)
            edges = self._interventions(x, projected, shift, parts, rows, checks)
            states = self._state_profiles(direct, overlap, checks)
        conditioning = self._overlap_controls(pred, delta, x, shift, direct, d0, rows, checks)
        conditioning.update(minimum=float(self.s[0]), maximum=float(self.s[-1]),
                            condition_number=float(self.s[-1] / self.s[0]))
        window = slice(*self.window)
        # Projected inversion and actual occupied Q mass are different events.
        events = event_report(None if edges is None else edges["separation_ev"],
                              None if row["leakage"] is None else row["leakage"]["states"])
        assess_events(events, self.ref, direct, self.h, pred, self.S,
                      conditioning["condition_number"], checks)
        comparison = compare_score(self.ref, direct, pair.score_point if pair is not None else None,
                                   pair=pair, condition=conditioning["condition_number"])
        return dict(events=events, score_comparison=comparison,
                    dimension=self.dim, occupied=self.ref.n, unit="eV",
                    rms_ev=float(delta.abs().square().mean().sqrt()),
                    reference_levels_ev=self.ref.joint[window].tolist(),
                    predicted_levels_ev=direct.joint[window].tolist(),
                    reference_ambiguous=self.ref.ambiguous,
                    orbital_groups_available=self.groups is not None,
                    error_parts_available=parts is not None,
                    frontier=[self.frontier[0] + 1, self.frontier[1]],
                    shift_ev=shift, shift_ranks=[lo + 1, hi], block_errors=errors,
                    rows=rows, edges=edges, states=states, overlap=conditioning, checks=dict(checks))


def diagnose(H_ref, H_pred, S, *, occupied, window=None, frontier=None,
             orbital_groups=None, error_parts=None):
    """Run all diagnostics once. Use SpectralReference to reuse a reference across seeds."""
    ref = SpectralReference(H_ref, S, occupied=occupied, window=window,
                            frontier=frontier, orbital_groups=orbital_groups)
    return ref.diagnose(H_pred, error_parts=error_parts)


def diagnose_kpair(pair, *, device=None, window=None, frontier=None,
                   orbital_groups=None, error_parts=None):
    """Diagnose a loaded pair and compare its independently selected score, if present.

    Inspect score_comparison.status separately from pair.verified. A mismatch
    returns the failing measurements, never a numerical pass or a correction.
    """
    if not isinstance(pair, KPair):
        raise TypeError("expected a loaded KPair")
    verified = pair.verified
    if pair.verification == "receipt_verified" and not verified:
        raise ValueError("verified k-pair was modified after intake")
    s = torch.as_tensor(pair.overlap, device=device)
    ref = SpectralReference(pair.target, s, occupied=pair.metadata["occupied"],
                            window=window, frontier=frontier, orbital_groups=orbital_groups)
    return ref._diagnose(pair.prediction, error_parts, pair if verified else None)
