# SPDX-License-Identifier: GPL-3.0-only
"""Validation of periodic image translations shared by the graph and head."""
import torch


@torch.no_grad()
def validate_cartesian_shifts(shift, cart, cells, graph_index=None):
    """Check row-vector images against a single cell or one cell per graph.

    `graph_index` gives the owning graph of each edge when cells are batched.
    The packer stores lattice vectors and Cartesian translations independently.
    """
    if shift.ndim != 2 or shift.size(1) != 3 or cart.shape != shift.shape:
        raise ValueError("expected one image and one Cartesian translation per edge")
    if cells.ndim == 2:
        cells = cells.unsqueeze(0)
    if cells.ndim != 3 or cells.shape[1:] != (3, 3):
        raise ValueError("expected a 3 by 3 cell per structure")
    if graph_index is None:
        if len(cells) != 1:
            raise ValueError("batched cells require one graph index per edge")
        lattice = cells[0]
    else:
        if graph_index.shape != (len(shift),) or graph_index.dtype != torch.long:
            raise ValueError("expected one integer graph index per edge")
        lattice = cells.index_select(0, graph_index)

    terms = shift.double()[:, :, None] * lattice.double()
    expected = terms.sum(dim=1)
    actual = cart.double()

    # After cancellation, the sum can be much smaller than its individual
    # terms. Bound rounding of the cell entries before adding the terms.
    scale = terms.abs().sum(dim=1)
    cell_eps = torch.finfo(cells.dtype).eps if cells.is_floating_point() else 0.
    cart_eps = torch.finfo(cart.dtype).eps if cart.is_floating_point() else 0.
    rounding = 0.5 * (cell_eps * scale + cart_eps * actual.abs())
    if cells.dtype == cart.dtype == torch.float64:
        # The representation can promote a packed FP32 graph to FP64. Apply
        # the FP32 bound only where both inputs round-trip through FP32.
        promoted = (lattice.float().double() == lattice).all(dim=-2) & (actual.float().double() == actual)
        fp32_bound = 0.5 * torch.finfo(torch.float32).eps * (scale + actual.abs())
        rounding = torch.where(promoted, fp32_bound, rounding)

    tolerance = 1e-6 + 1e-6 * expected.abs() + rounding
    error = (actual - expected).abs()
    if not (torch.isfinite(error) & (error <= tolerance)).all():
        raise ValueError("nbr_shift must equal cell_shift @ cell")
