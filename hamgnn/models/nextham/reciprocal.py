# SPDX-License-Identifier: GPL-3.0-only
"""Differentiable single-k-point assembly for collinear OpenMX blocks."""
import torch
from torch import Tensor

from ..overlap_reference import (
    _EV, _HERMITIAN_ATOL_EV, _check_block_partitions, _graph_unit, _pairs, _tensor,
)


def _overlap(data, name, count, width):
    x = getattr(data, name, None)
    if not isinstance(x, Tensor):
        raise ValueError("spectral assembly requires physical Son and Soff")
    if x.shape == (count, 1, width):
        x = x[:, 0]
    if x.shape != (count, width) or not x.is_floating_point():
        raise ValueError(f"expected floating-point {name} with shape [{count},{width}]")
    return x


def _average(pair, name, *, atol=1.e-6):
    # Match the real-space reference checks before projecting roundoff away.
    # At Gamma, errors from two different images could otherwise cancel.
    a, b = pair.double().unbind(0)
    # The relative part of allclose depends on its second argument.
    # Check both directions just as the real-space row traversal does.
    if (not torch.isfinite(a).all() or not torch.allclose(a, b, atol=atol)
            or not torch.allclose(b, a, atol=atol)):
        raise ValueError(f"{name} must be finite and Hermitian on active orbitals")
    return (a + b) * .5


def assemble_k(data, h: Tensor, kpoint) -> tuple[Tensor, Tensor]:
    """Return complex128 H(k) [2,D,D] in eV and physical S(k) [D,D].

    Pass one PAO graph and real h [N+E,2,nao**2] in data.reference_unit,
    onsite first, then every directed image in edge_index order. Both
    physical overlap blocks Son and Soff are required. D counts active
    reference_orbitals in atom order, then increasing OpenMX slot order.

    Fractional reciprocal coordinates give exp(+2 pi i cell_shift @ kpoint),
    equivalent to HamGNN's Cartesian nbr_shift and reciprocal k_vecs. Each
    image contributes separately, including nonzero translations of an atom
    onto itself. No eigensolve, alignment or additional taper is applied.
    """
    z = _tensor(data, "z")
    valid = _tensor(data, "reference_orbitals")
    if z.ndim != 1 or z.dtype != torch.long or not len(z) or (z < 1).any() or (z > 118).any():
        raise ValueError("expected a nonempty vector of atomic numbers")
    n = len(z)
    batch = getattr(data, "batch", None)
    if getattr(data, "num_graphs", 1) != 1 or (batch is not None and (
            not isinstance(batch, Tensor) or batch.shape != (n,) or
            batch.dtype != torch.long or batch.any())):
        raise ValueError("assemble_k requires a single structure")
    if (valid.ndim != 2 or valid.dtype != torch.bool or len(valid) != n
            or not valid.any(dim=1).all()):
        raise ValueError("expected nonempty boolean reference_orbitals per atom")
    _check_block_partitions(data)
    scale = _EV[_graph_unit(data)]
    # Compare H in the input unit. Physical overlap is dimensionless.
    h_atol = _HERMITIAN_ATOL_EV / scale
    src, dst, reverse = _pairs(data, n, allow_half=False)
    e, nao = len(src), valid.size(1)
    if (not isinstance(h, Tensor) or not h.is_floating_point()
            or h.shape != (n + e, 2, nao**2)):
        raise ValueError("expected real Hamiltonian h with shape [N+E,2,nao**2]")
    son = _overlap(data, "Son", n, nao**2)
    soff = _overlap(data, "Soff", e, nao**2)
    if any(t.device != h.device for t in (valid, src, son, soff)):
        raise ValueError("graph and Hamiltonian must be on the same device")
    if isinstance(kpoint, Tensor) and (kpoint.is_complex() or kpoint.dtype == torch.bool):
        raise ValueError("expected a real fractional kpoint")
    k = torch.as_tensor(kpoint, dtype=torch.float64, device=h.device)
    if k.shape != (3,) or not torch.isfinite(k).all():
        raise ValueError("expected one finite fractional kpoint of shape [3]")
    phase = torch.exp(2j * torch.pi * (data.cell_shift.double() @ k))

    # Allocate just the physical matrices. Bound the temporary orbital masks
    # and gather indices independently of the total number of periodic images.
    dim = int(valid.sum())
    orbital = (valid.flatten().cumsum(0) - 1).view_as(valid)
    hk = h.new_zeros((2, dim * dim), dtype=torch.complex128)
    sk = h.new_zeros(dim * dim, dtype=torch.complex128)
    atoms = torch.arange(n, device=h.device)
    edges = torch.arange(e, device=h.device)
    forward = edges[edges < reverse]
    if len(forward) * 2 != e:
        raise ValueError("every periodic edge must have a distinct reverse")
    # Each reverse pair is read once and contributes to both matrix entries.
    # Move spin last so one gather backpropagates both directions and spins.
    h_on, h_off = h.transpose(1, 2).split((n, e))
    for blocks, overlap, name, left, right, inv, rows, phase_by_row in (
        (h_on, son, "Son", atoms, atoms, atoms, atoms, None),
        (h_off, soff, "Soff", src, dst, reverse, forward, phase),
    ):
        for chunk in rows.split(1024):
            mask = valid[left[chunk], :, None] & valid[right[chunk], None, :]
            row, a, b = mask.nonzero(as_tuple=True)
            row = chunk[row]
            pairs = torch.stack((row, inv[row]))
            slots = torch.stack((a * nao + b, b * nao + a))
            x = _average(blocks[pairs, slots], "Hamiltonian", atol=h_atol).T * scale
            y = _average(overlap[pairs, slots], name)
            i, j = orbital[left[row], a], orbital[right[row], b]
            if phase_by_row is not None:
                weight = phase_by_row[row]
                x, y = x * weight, y * weight
                hk.index_add_(1, j * dim + i, x.conj())
                sk.index_add_(0, j * dim + i, y.conj())
            hk.index_add_(1, i * dim + j, x.to(hk))
            sk.index_add_(0, i * dim + j, y.to(sk))
    return hk.view(2, dim, dim), sk.view(dim, dim)
