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
    return _assemble(data, (h,), kpoint, real_gamma=False)


def assemble_pair(data, target: Tensor, prediction: Tensor, kpoint) -> tuple[Tensor, Tensor, Tensor]:
    """Return target H(k), predicted H(k) and one physical S(k).

    Both inputs follow the layout and units of assemble_k. Share the graph
    checks, orbital indices and Bloch phases, keeping the two inputs separate.
    Results are float64 at exactly [0, 0, 0] and complex128 elsewhere. A
    differentiable kpoint always uses complex128 to retain phase derivatives.
    """
    return _assemble(data, (target, prediction), kpoint, real_gamma=True)


def _accumulate(matrix, values, direct, reverse, weight):
    values = values.to(matrix) if weight is None else values * weight
    if reverse is not None:
        matrix.index_add_(-1, reverse, values.conj())
    matrix.index_add_(-1, direct, values)


def _assemble(data, hamiltonians, kpoint, *, real_gamma):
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
    for h in hamiltonians:
        if (not isinstance(h, Tensor) or not h.is_floating_point()
                or h.shape != (n + e, 2, nao**2)):
            raise ValueError("expected real Hamiltonian h with shape [N+E,2,nao**2]")
    son = _overlap(data, "Son", n, nao**2)
    soff = _overlap(data, "Soff", e, nao**2)
    device = hamiltonians[0].device
    if any(t.device != device for t in (valid, src, son, soff, *hamiltonians)):
        raise ValueError("graph and Hamiltonian must be on the same device")
    if isinstance(kpoint, Tensor) and (kpoint.is_complex() or kpoint.dtype == torch.bool):
        raise ValueError("expected a real fractional kpoint")
    k = torch.as_tensor(kpoint, dtype=torch.float64, device=device)
    if k.shape != (3,) or not torch.isfinite(k).all():
        raise ValueError("expected one finite fractional kpoint of shape [3]")
    gamma = real_gamma and not getattr(kpoint, "requires_grad", False) and not k.any()
    dtype = torch.float64 if gamma else torch.complex128
    phase = None if gamma else torch.exp(2j * torch.pi * (data.cell_shift.double() @ k))

    # Allocate just the physical matrices. Bound the temporary orbital masks
    # and gather indices independently of the total number of periodic images.
    dim = int(valid.sum())
    orbital = (valid.flatten().cumsum(0) - 1).view_as(valid)
    hks = [h.new_zeros((2, dim * dim), dtype=dtype) for h in hamiltonians]
    sk = son.new_zeros(dim * dim, dtype=dtype)
    atoms = torch.arange(n, device=device)
    edges = torch.arange(e, device=device)
    forward = edges[edges < reverse]
    if len(forward) * 2 != e:
        raise ValueError("every periodic edge must have a distinct reverse")
    # Each reverse pair is read once and contributes to both matrix entries.
    # Move spin last so one gather backpropagates both directions and spins.
    h_on, h_off = zip(*(h.transpose(1, 2).split((n, e)) for h in hamiltonians))
    for blocks, overlap, name, left, right, inv, rows, offsite in (
        (h_on, son, "Son", atoms, atoms, atoms, atoms, False),
        (h_off, soff, "Soff", src, dst, reverse, forward, True),
    ):
        for chunk in rows.split(1024):
            mask = valid[left[chunk], :, None] & valid[right[chunk], None, :]
            row, a, b = mask.nonzero(as_tuple=True)
            row = chunk[row]
            pairs = torch.stack((row, inv[row]))
            slots = torch.stack((a * nao + b, b * nao + a))
            i, j = orbital[left[row], a], orbital[right[row], b]
            direct = i * dim + j
            backward = j * dim + i if offsite else None
            weight = phase[row] if offsite and phase is not None else None
            for block, hk in zip(blocks, hks):
                x = _average(block[pairs, slots], "Hamiltonian", atol=h_atol).T * scale
                _accumulate(hk, x, direct, backward, weight)
            y = _average(overlap[pairs, slots], name)
            _accumulate(sk, y, direct, backward, weight)
    return tuple(hk.view(2, dim, dim) for hk in hks) + (sk.view(dim, dim),)
