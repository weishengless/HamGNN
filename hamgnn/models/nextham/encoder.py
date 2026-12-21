# SPDX-License-Identifier: GPL-3.0-only
"""Equivariant inputs from the independent, spin-shared OpenMX Hamiltonian."""
import math

import torch
from e3nn import o3
from torch import Tensor, nn

from ..overlap_reference import (
    _EV, _check_block_partitions, _matrix, _pairs, _tensor, _working_unit,
    reference_basis,
)


# OpenMX layouts in HamGNNPlusPlusOut._initialize_openmx_basis. Within each
# shell these are the OpenMX slots in e3nn order for the (y, z, x) frame,
# i.e. the inverse of the output head's reorder_matrix permutation.
_SHELLS = {
    13: (0, 0, 1, 1, 2),
    14: (0, 0, 0, 1, 1, 2),
    19: (0, 0, 0, 1, 1, 2, 2),
    26: (0, 0, 0, 1, 1, 2, 2, 3),
}
_ORDER = ((0,), (1, 2, 0), (2, 4, 0, 3, 1), (6, 4, 2, 0, 1, 3, 5))


def _coupling(shells):
    """Build the orthogonal change of basis once, including both permutations."""
    slots = [s.start + torch.tensor(_ORDER[ir.l]) for s, (_, ir) in zip(shells.slices(), shells)]
    paths = [(out, left.l, right.l, rows, cols)
             for (_, left), rows in zip(shells, slots)
             for (_, right), cols in zip(shells, slots)
             for out in left * right]
    # Group identical irreps so the learned projection only needs one
    # multiplicity-space multiplication per type. Preserve shell-pair order.
    paths.sort(key=lambda path: path[0])
    irreps = o3.Irreps([(1, path[0]) for path in paths])
    transform = torch.zeros(shells.dim, shells.dim, irreps.dim)
    for (out, l1, l2, rows, cols), span in zip(paths, irreps.slices()):
        # The head synthesizes a matrix with sqrt(2L+1) * wigner_3j.
        # Its transpose is the inverse, including the f x f -> 6e sector.
        cg = math.sqrt(out.dim) * o3.wigner_3j(l1, l2, out.l)
        transform[rows[:, None], cols[None, :], span] = cg
    return irreps.simplify(), transform.flatten(0, 1)


class OpenMXH0Encoder(nn.Module):
    """Project onsite and directed periodic H0 blocks with shared weights.

    The graph supplies Hon0 and Hoff0 in its declared reference_unit, either
    once or duplicated across spins. Features always use eV. Pass the output
    head's basis_def to enforce the same species-specific orbital slots.
    """

    def __init__(self, irreps_out, *, nao_max=26, basis_def=None):
        super().__init__()
        if nao_max not in _SHELLS:
            raise ValueError("OpenMX nao_max must be 13, 14, 19 or 26")
        self.nao_max = nao_max
        shells = o3.Irreps([(1, (l, (-1) ** l)) for l in _SHELLS[nao_max]])
        self.irreps_in, transform = _coupling(shells)
        self.register_buffer("_transform", transform, persistent=False)
        self.irreps_out = o3.Irreps(irreps_out)
        self.projection = o3.Linear(self.irreps_in, self.irreps_out, biases=False)

        expected = None
        if basis_def is not None:
            expected = torch.zeros(119, nao_max, dtype=torch.bool)
            for z, slots in reference_basis({}, shells, basis_def).items():
                expected[z, slots] = True
        self.register_buffer("_basis", expected, persistent=False)
        first = [s.start for s in shells.slices() for _ in range(s.start, s.stop)]
        self.register_buffer("_shell_first", torch.tensor(first), persistent=False)

    def decompose(self, blocks: Tensor) -> Tensor:
        """Convert unpadded or zero-masked [B, nao²] blocks to irreps_in."""
        if not blocks.is_floating_point() or blocks.ndim != 2 or blocks.size(1) != self.nao_max ** 2:
            raise ValueError("expected floating point OpenMX blocks of shape [B, nao_max**2]")
        return blocks @ self._transform.to(blocks)

    def forward(self, data) -> tuple[Tensor, Tensor]:
        """Return node and edge features in the input graph's row order."""
        scale = _EV[_working_unit(data)]
        z, valid = _tensor(data, "z"), _tensor(data, "reference_orbitals")
        if z.ndim != 1 or not len(z) or z.dtype != torch.long or (z < 1).any() or (z > 118).any():
            raise ValueError("expected a nonempty vector of atomic numbers")
        if (valid.dtype != torch.bool or valid.shape != (len(z), self.nao_max)
                or not valid.any(1).all() or not torch.equal(valid, valid[:, self._shell_first])):
            raise ValueError("reference_orbitals must select nonempty, whole OpenMX shells")
        if self._basis is not None and not torch.equal(valid, self._basis[z]):
            raise ValueError("reference_orbitals must match the output head basis_def")
        _check_block_partitions(data)
        src, dst, reverse = _pairs(data, len(z), allow_half=False)

        def shared(name, left, right, inv):
            mask = left[:, :, None] & right[:, None, :]
            h = _tensor(data, name)
            channels = 2 if h.ndim == 3 and h.size(1) == 2 else 1
            h = _matrix(data, name, mask, inv, channels,
                        dtype=torch.promote_types(torch.float32, h.dtype))
            if channels == 2 and not torch.allclose(h[:, 0], h[:, 1], atol=1e-6):
                raise ValueError(f"{name} must be shared by both spins")
            return h.mean(1)

        on = shared("Hon0", valid, valid, None)
        off = shared("Hoff0", valid[src], valid[dst], reverse)
        blocks = (torch.cat((on, off)) * scale).to(dtype=self.projection.weight.dtype)
        features = self.projection(self.decompose(blocks))
        return features.split((len(z), len(src)))
