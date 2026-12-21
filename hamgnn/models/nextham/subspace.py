# SPDX-License-Identifier: GPL-3.0-only
"""Target-eigenbasis supervision for a single fractional k point.

Inspired by the PP, QQ and PQ projections in DavidYin94/NextHAM train_val.py.
The collinear Hamiltonians here share one physical overlap and one fixed
energy reference. No energy shift is fitted to either spin or to this k point.
"""
from dataclasses import dataclass
import math
from typing import Optional

import torch
from torch import Tensor


@dataclass(frozen=True)
class JointSpectrum:
    """Local spacing at the requested filling and allowed occupied up counts.

    The spacing is between adjacent levels in the sorted two-spin spectrum
    at this k point. An indirect gap requires information from other k points.
    """

    gap_ev: float
    spin_up_range: tuple[int, int]

    @property
    def spin_up(self) -> Optional[int]:
        """Return None if a tie across spins makes the occupation ambiguous."""
        low, high = self.spin_up_range
        return low if low == high else None


def _partition(energies, occupied, conduction, tol, frontier=None):
    """Group consecutive levels within tol, including ties across spins."""
    dim = energies.size(1)
    levels, order = energies.cpu().flatten().sort()
    gap = float(levels[occupied] - levels[occupied - 1])
    ends = [0, *(torch.where(levels.diff() > tol)[0] + 1).tolist(), 2 * dim]
    up = order < dim

    def counts(n):
        up_count = int(up[:n].sum())
        return up_count, n - up_count

    lo = max(n for n in ends if n < occupied)
    hi = min(n for n in ends if n >= occupied)
    # All states before the tied group are occupied. Choose occupied-lo
    # states from the group, first minimizing then maximizing the up count.
    before, through = counts(lo)[0], counts(hi)[0]
    bounds = max(before, through - (hi - occupied)), min(through, before + occupied - lo)
    p = min(n for n in ends if n >= occupied + conduction)
    window = None
    if frontier is not None:
        start = max(n for n in ends if n <= occupied - frontier)
        stop = min(n for n in ends if n >= occupied + frontier)
        window = tuple(slice(a, b) for a, b in zip(counts(start), counts(stop)))
    return JointSpectrum(gap, bounds), counts(p), window


def _check(matrix, name, shape):
    if (not isinstance(matrix, Tensor) or matrix.shape != shape
            or matrix.dtype not in (torch.float64, torch.complex128)):
        raise ValueError(f"{name} must be float64 or complex128 with shape {shape}")
    if not torch.isfinite(matrix).all() or not torch.allclose(matrix, matrix.mH, rtol=1e-9, atol=1e-9):
        raise ValueError(f"{name} must be finite and Hermitian")


def _whiten(lower, matrix):
    """Return L⁻¹ H L⁻† without forming an inverse."""
    left = torch.linalg.solve_triangular(lower, matrix, upper=False)
    return torch.linalg.solve_triangular(lower, left.mH, upper=False).mH


def _error(basis, prediction, energies):
    # C† H_target C is diagonal. Only C and the eigenvalues need caching.
    error = basis.mH @ prediction @ basis
    error.diagonal(dim1=-2, dim2=-1).sub_(energies)
    return error


def _mean_square(blocks):
    count = sum(block.numel() for block in blocks)
    parts = (torch.view_as_real(b) if b.is_complex() else b for b in blocks)
    return sum(part.square().sum() for part in parts) / max(count, 1)


class SubspaceReference:
    """Cache a detached target reference for one structure and k point.

    Supply [2,D,D] Hamiltonians in eV, spin up first, and the dimensionless
    physical [D,D] overlap in the same active orbital order. P contains the
    lowest `occupied + conduction` levels across both spins, extended to the
    end of any tied group. Q is the complement. The absolute degeneracy
    tolerance is in eV. The gap always uses `occupied`, independent of P.
    Optionally set `frontier=M` to supervise the M states on each side of
    this filling, widening both ends of the window to include complete ties.
    For spectra alone, set `projections=False` to cache the shared Cholesky
    factor and skip computing the two target eigenvector matrices.
    """

    @torch.inference_mode(False)
    @torch.no_grad()
    def __init__(self, target: Tensor, overlap: Tensor, *, occupied: int,
                 conduction: int = 0, degeneracy_tol: float = 1e-8,
                 frontier: Optional[int] = None, projections: bool = True):
        if not isinstance(overlap, Tensor) or overlap.ndim != 2:
            raise ValueError("overlap must be a shared [D,D] matrix")
        dim = overlap.size(0)
        _check(overlap, "overlap", (dim, dim))
        _check(target, "target", (2, dim, dim))
        if target.device != overlap.device:
            raise ValueError("target and overlap must be on the same device")
        if type(occupied) is not int or not 0 < occupied < 2 * dim:
            raise ValueError("occupied must be an integer between 1 and 2*D-1")
        if type(conduction) is not int or not 0 <= conduction <= 2 * dim - occupied:
            raise ValueError("conduction must be an integer between 0 and 2*D-occupied")
        if frontier is not None and (type(frontier) is not int
                                     or not 1 <= frontier <= min(occupied, 2 * dim - occupied)):
            raise ValueError("frontier must be a positive integer fitting both sides of occupied")
        if not 0 <= degeneracy_tol < math.inf:
            raise ValueError("degeneracy_tol must be finite and nonnegative")
        if not isinstance(projections, bool):
            raise ValueError("projections must be a boolean")
        self.occupied = occupied
        self.degeneracy_tol = degeneracy_tol

        # S = L L†. Both paths diagonalize the same whitened Hamiltonians.
        dtype = torch.promote_types(target.dtype, overlap.dtype)
        lower, info = torch.linalg.cholesky_ex(overlap.to(dtype))
        if info.item():
            raise ValueError("physical overlap must be positive definite")
        white = _whiten(lower, target.to(dtype))
        if projections:
            self._energies, vectors = torch.linalg.eigh(white)
            # Recover the S-orthonormal generalized eigenvectors C = L⁻† U.
            self._basis = torch.linalg.solve_triangular(lower.mH, vectors, upper=True)
        else:
            self._energies = torch.linalg.eigvalsh(white)
            self._basis = None
            self._lower = lower
        self.target_spectrum, self.p_counts, self._window = _partition(
            self._energies, occupied, conduction, degeneracy_tol, frontier
        )

    @property
    def target_energies(self) -> Tensor:
        """Detached [2,D] target energies in eV, sorted within each spin."""
        return self._energies

    def _inputs(self, prediction, *, require_basis=True):
        if require_basis and self._basis is None:
            raise ValueError("set projections=True when preparing the subspace reference")
        factor = self._basis if self._basis is not None else self._lower
        dim = self._energies.size(1)
        _check(prediction, "prediction", (2, dim, dim))
        if prediction.device != factor.device:
            raise ValueError("prediction and reference must be on the same device")
        dtype = torch.promote_types(prediction.dtype, factor.dtype)
        return factor.to(dtype), prediction.to(dtype)

    def losses(self, prediction: Tensor) -> dict[str, Tensor]:
        """Mean squared moduli of PP, QQ and PQ errors in eV².

        Pool actual entries over the two spin blocks. Count PQ once, since
        QP is its adjoint. A block empty in both spins contributes zero.
        Only the predicted matrix participates in backpropagation.
        """
        basis, prediction = self._inputs(prediction)
        error = _error(basis, prediction, self._energies)
        blocks = [(e[:p, :p], e[p:, p:], e[:p, p:]) for e, p in zip(error, self.p_counts)]
        return {name: _mean_square(pair) for name, pair in zip(("pp", "qq", "pq"), zip(*blocks))}

    def frontier_loss(self, prediction: Tensor) -> Tensor:
        """Mean squared error in eV² over same-spin target frontier entries.

        Use joint ranks occupied-M+1 through occupied+M (one-based), including
        any ties at the boundaries. The window is independent of `conduction`.
        """
        basis, prediction = self._inputs(prediction)
        if self._window is None:
            raise ValueError("set frontier when preparing the subspace reference")
        blocks = [_error(c[:, span], h, e[span])
                  for c, h, e, span in zip(basis, prediction, self._energies, self._window)]
        return _mean_square(blocks)

    def predicted_energies(self, prediction: Tensor) -> Tensor:
        """Return [2,D] energies in eV, sorted per spin and differentiable in H."""
        factor, prediction = self._inputs(prediction, require_basis=False)
        if self._basis is None:
            white = _whiten(factor, prediction)
        else:
            white = factor.mH @ prediction @ factor
        return torch.linalg.eigvalsh(white)

    @torch.no_grad()
    def describe(self, energies: Tensor) -> JointSpectrum:
        """Report spacing and spin occupation from [2,D] energies without a solve."""
        if (not isinstance(energies, Tensor) or energies.shape != self._energies.shape
                or not energies.is_floating_point() or not torch.isfinite(energies).all()):
            raise ValueError("energies must be a finite real [2,D] tensor")
        return _partition(energies, self.occupied, 0, self.degeneracy_tol)[0]

    @torch.no_grad()
    def spectrum(self, prediction: Tensor) -> JointSpectrum:
        """Opt-in predicted spacing and spin count at the same k and filling."""
        return self.describe(self.predicted_energies(prediction))
