# SPDX-License-Identifier: GPL-3.0-only
"""Geometry shared by inference and physical-block interchange."""
import torch
from torch_geometric.data import Data

from ..overlap_reference import _check_block_partitions, _pairs, _tensor


FIELDS = ("z", "pos", "edge_index", "inv_edge_idx", "cell_shift", "nbr_shift",
          "reference_orbitals")

# Bohr. Allow roundoff in wrapped FP32 coordinates, never a nearest-site match.
POSITION_ATOL = 1.e-5


def geometry_only(graph):
    """Select one OpenMX structure, without copying or consulting label fields."""
    if getattr(graph, "num_graphs", 1) != 1 or getattr(graph, "length_unit", "Bohr") != "Bohr":
        raise ValueError("expected a single OpenMX structure in Bohr")
    data = Data(**{k: _tensor(graph, k).detach().cpu() for k in FIELDS})
    z, slots = data.z, data.reference_orbitals
    if z.dtype != torch.long or z.ndim != 1 or not len(z) or (z < 1).any() or (z > 98).any():
        raise ValueError("expected a vector of OpenMX atomic numbers")
    if (slots.dtype != torch.bool or slots.ndim != 2 or len(slots) != len(z)
            or not slots.any(1).all()):
        raise ValueError("expected nonempty boolean reference_orbitals [N,nao_max]")
    for element in z.unique():
        selected = slots[z == element]
        if not (selected == selected[0]).all():
            raise ValueError("inconsistent orbital slots for the same element")
    batch = getattr(graph, "batch", None)
    if batch is not None and (not torch.is_tensor(batch) or batch.shape != z.shape or batch.any()):
        raise ValueError("expected a single structure")
    data.batch = torch.zeros_like(z)
    data.node_counts = getattr(graph, "node_counts", None)
    _check_block_partitions(data)
    data.node_counts = torch.tensor([len(z)])
    if data.pos.shape != (len(z), 3) or not torch.isfinite(data.pos).all():
        raise ValueError("expected finite positions [N,3]")
    if (data.pos.dtype not in (torch.float32, torch.float64)
            or data.nbr_shift.dtype not in (torch.float32, torch.float64)):
        raise ValueError("expected floating positions and Cartesian shifts in Bohr")
    if data.cell_shift.dtype not in (torch.int32, torch.int64):
        raise ValueError("expected integer cell_shift")
    if getattr(graph, "cell", None) is not None:
        cell = _tensor(graph, "cell").detach().cpu()
        if (cell.shape not in ((3, 3), (1, 3, 3)) or not cell.is_floating_point()
                or not torch.isfinite(cell).all() or torch.linalg.matrix_rank(cell.double()).min() != 3):
            raise ValueError("expected one nonsingular cell with row vectors")
        data.cell = cell.reshape(3, 3)
    elif data.cell_shift.any() or data.nbr_shift.any():
        raise ValueError("a cell is required to verify periodic translations")
    return data


def atom_ids(graph):
    ids = _tensor(graph, "atom_ids").detach().cpu()
    if ids.dtype != torch.long or ids.shape != graph.z.shape or len(ids.unique()) != len(ids):
        raise ValueError("expected one unique int64 atom_ids entry per site")
    return ids


def validated_geometry(graph):
    """Validate the full directed topology for physical H or independent labels."""
    data = geometry_only(graph)
    src, dst, _ = _pairs(data, len(data.z), allow_half=False)
    delta = data.pos[dst].double() + data.nbr_shift.double() - data.pos[src].double()
    if (delta.norm(dim=1) == 0).any():
        raise ValueError("zero-length bond")
    return data


def masks(data):
    slots = data.reference_orbitals
    i, j = data.edge_index
    return slots[:, :, None] & slots[:, None, :], slots[i, :, None] & slots[j, None, :]
