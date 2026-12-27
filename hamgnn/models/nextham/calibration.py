# SPDX-License-Identifier: GPL-3.0-only
"""Choose one fixed spin-edge weight from a training batch."""
from collections.abc import Mapping
import math

import torch

from .comparison import gradient_alignment


def _accumulate(totals, snapshot):
    if not isinstance(snapshot, Mapping) or not snapshot:
        raise ValueError("expected a nonempty gradient snapshot")
    if not totals:
        totals.update(dict.fromkeys(snapshot))
    if snapshot.keys() != totals.keys():
        raise ValueError("gradient snapshots must have the same parameter keys")
    for name, grad in snapshot.items():
        if grad is None:
            continue
        if (not isinstance(grad, torch.Tensor) or not grad.is_floating_point()
                or not torch.isfinite(grad).all()):
            raise ValueError(f"expected a finite real gradient for {name}")
        if totals[name] is None:
            totals[name] = grad.detach().to(device="cpu", dtype=torch.float64, copy=True)
        else:
            if totals[name].shape != grad.shape:
                raise ValueError(f"shape mismatch for {name}")
            totals[name].add_(grad.detach().to(device="cpu", dtype=torch.float64))


def calibrate_edges(pairs, *, target_ratio, max_weight):
    """Scale the mean raw edge gradient against the mean matrix gradient.

    Each pair holds two unclipped gradient snapshots for the same structure
    at fixed weights. Count unused parameters as zeros. Average the vectors
    before measuring their lengths to include cancellation across structures.
    The target concerns the first batch before clipping and AdamW scaling.
    """
    for key, value in (("target_ratio", target_ratio), ("max_weight", max_weight)):
        if type(value) not in (float, int) or not 0 < value < math.inf:
            raise ValueError(f"{key} must be finite and positive")

    matrix, edge = {}, {}
    count = 0
    # The iterator may itself run autograd. Hold only the detached CPU sums
    # when asking it for the next structure.
    for m, e in pairs:
        _accumulate(matrix, m)
        _accumulate(edge, e)
        count += 1
        del m, e
    if not count:
        raise ValueError("calibration needs at least one training structure")
    for totals in (matrix, edge):
        for value in totals.values():
            if value is not None:
                value.div_(count)

    alignment = gradient_alignment(matrix, edge)
    matrix_norm, edge_norm = alignment["matrix_norm"], alignment["auxiliary_norm"]
    if not matrix_norm or not edge_norm:
        raise ValueError("calibration needs nonzero mean matrix and edge gradients")
    raw_ratio = alignment["ratio"]
    requested = target_ratio / raw_ratio
    weight = min(max_weight, requested)
    achieved = weight * raw_ratio
    if not 0 < achieved < math.inf:
        raise ValueError("calibrated gradient ratio is outside the representable range")
    return dict(structures=count, target_ratio=target_ratio, max_weight=max_weight,
                matrix_norm=matrix_norm, edge_norm=edge_norm, cosine=alignment["cosine"],
                edge_weight=weight, achieved_ratio=achieved, capped=requested > max_weight)
