# SPDX-License-Identifier: GPL-3.0-only
"""Spin-resolved edge supervision at one k point and one joint filling."""
from dataclasses import dataclass
import math
from typing import Optional

import torch
from torch import Tensor

from .subspace import _partition


@dataclass(frozen=True)
class EdgeResult:
    """Centered edge MSE in eV², signed predicted margin in eV and target up count.

    All three fields are None when a target tie allows multiple spin counts.
    """

    loss: Optional[Tensor]
    margin_ev: Optional[float]
    target_up: Optional[int]


def band_edges(target: Tensor, prediction: Tensor, occupied: int,
               degeneracy_tol: float = 1e-8) -> EdgeResult:
    """Compare ascending [2,D] eigenvalues in eV, spin up first.

    Fill the lowest `occupied` levels of the joint target spectrum. For each
    spin use its last occupied and first unoccupied ranks, where available,
    in both spectra. Subtract one common mean error across all selected
    edges so a relative spin shift remains visible. The predicted margin
    is the lowest unoccupied minus the highest occupied energy at those
    fixed counts. A negative margin signals an occupation crossing.

    Only the prediction receives gradients. Ordered eigenvalues need not
    be differentiable at a degeneracy. Share each edge's gradient equally
    over its group of consecutive same-spin levels spaced by at most
    `degeneracy_tol` eV. This symmetric choice is a surrogate for near
    ties. The forward pass always uses the exact ranked energies.
    """
    for name, levels in (("target", target), ("prediction", prediction)):
        if (not isinstance(levels, Tensor) or not levels.is_floating_point()
                or levels.ndim != 2 or levels.size(0) != 2):
            raise ValueError(f"{name} must be a real floating-point [2,D] tensor")
        if not torch.isfinite(levels).all() or (levels.diff() < 0).any():
            raise ValueError(f"{name} must be finite and ascending within each spin")
    if target.shape != prediction.shape or target.device != prediction.device:
        raise ValueError("target and prediction must have the same shape and device")
    dim = target.size(1)
    if type(occupied) is not int or not 0 < occupied < 2 * dim:
        raise ValueError("occupied must be an integer between 1 and 2*D-1")
    if not 0 <= degeneracy_tol < math.inf:
        raise ValueError("degeneracy_tol must be finite and nonnegative")

    target = target.detach()
    spectrum, _, _ = _partition(target, occupied, 0, degeneracy_tol)
    up = spectrum.spin_up
    if up is None:
        return EdgeResult(None, None, None)

    values = prediction.detach()
    groups = (values.diff(prepend=values[:, :1]) > degeneracy_tol).cumsum(dim=1)
    # Zero in the forward pass, with the identity derivative.
    delta = prediction - values
    errors, filled, empty = [], [], []
    for spin, count in enumerate((up, occupied - up)):
        for rank, edges in ((count - 1, filled), (count, empty)):
            if 0 <= rank < dim:
                value = values[spin, rank]
                edges.append(value)
                tied = groups[spin] == groups[spin, rank]
                edge = value + (delta[spin] * tied).sum() / tied.sum()
                errors.append(edge - target[spin, rank])
    errors = torch.stack(errors)
    loss = (errors - errors.mean()).square().mean()
    margin = torch.stack(empty).min() - torch.stack(filled).max()
    return EdgeResult(loss, float(margin), up)
