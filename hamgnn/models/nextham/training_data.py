# SPDX-License-Identifier: GPL-3.0-only
"""Single-structure training inputs for labelled independent OpenMX graphs."""
from collections.abc import Mapping
from copy import copy
from dataclasses import dataclass
import hashlib
from os import PathLike
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Subset
from torch_geometric.data import Data

from ...data.graph_data import NPZGraphDataset, _validated_split_indices
from ..continuous_collinear import PairGraphs, prepare_graphs
from ..overlap_reference import (
    _EV, _check_block_partitions, _tensor, _working_unit, physical_blocks,
    validate_spin_partitions,
)


class _GraphFiles:
    """Open a single trusted archive on demand, with no implicit preloading."""

    def __init__(self, manifest):
        lines = manifest.read_text(encoding="utf-8").splitlines()
        self.paths = [str((manifest.parent / line.strip()).resolve()) for line in lines
                      if line.strip() and not line.lstrip().startswith("#")]
        if len(set(self.paths)) != len(self.paths):
            raise ValueError("duplicate graph path in manifest")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        dataset = NPZGraphDataset(path)
        if len(dataset) != 1:
            raise ValueError(f"manifest entry {path} must contain exactly one graph")
        return dataset[0]


@dataclass
class TrainingExample:
    """One PAO graph with the SCF supervision kept outside the model inputs."""

    graphs: PairGraphs
    moments: torch.Tensor
    spectral_graph: Data
    target: torch.Tensor
    mask: torch.Tensor
    unit: str
    active_entries: int

    def errors(self, prediction):
        """Return MSE in eV² and MAE in eV for this structure.

        Each active entry of both spins, every onsite and both directions of
        every selected bond count once. Average these scalars across structures.
        """
        if (not torch.is_tensor(prediction) or not prediction.is_floating_point()
                or prediction.shape != self.target.shape):
            raise ValueError(f"expected floating point prediction with shape {tuple(self.target.shape)}")
        # Mask before squaring to ignore nonfinite padding in backward too.
        # Broadcasting avoids materializing multi-index coordinates on CUDA.
        dtype = torch.promote_types(torch.float32, prediction.dtype)
        error = (prediction.to(dtype) - self.target).masked_fill_(~self.mask[:, None], 0.)
        error.mul_(_EV[self.unit])
        mse = error.square().sum() / self.active_entries
        mae = error.abs().sum() / self.active_entries
        if not torch.isfinite(mse):
            raise FloatingPointError("nonfinite real-space MSE")
        return mse, mae


def _split_indices(split, size):
    if not isinstance(split, Mapping):
        with np.load(split, allow_pickle=False) as archive:
            return _split_indices(archive, size)
    # Check optional test metadata for overlap, but never select a test graph.
    indices = {key: split[key] for key in ("train_idx", "val_idx") if key in split}
    indices["test_idx"] = split.get("test_idx", [])
    train, val, _ = _validated_split_indices(indices, size, reference_enabled=True)
    if not train or not val:
        raise ValueError("train_idx and val_idx must both be nonempty")
    return train, val


def _array(values, name):
    if isinstance(values, (str, PathLike)):
        values = np.load(values, allow_pickle=False)
        if isinstance(values, np.lib.npyio.NpzFile):
            values.close()
            raise ValueError(f"{name} must be a numeric .npy file")
    array = np.asarray(values)
    if array.dtype.kind not in "fiu":
        raise ValueError(f"{name} must contain real numbers")
    return torch.from_numpy(array.astype(np.float64))


def _basis(data, radii):
    z, valid = _tensor(data, "z"), _tensor(data, "reference_orbitals")
    if z.dtype != torch.long or z.ndim != 1 or not len(z) or (z < 1).any() or (z > 98).any():
        raise ValueError("expected a vector of OpenMX atomic numbers")
    if (valid.dtype != torch.bool or valid.ndim != 2 or len(valid) != len(z)
            or not valid.any(dim=1).all()):
        raise ValueError("expected nonempty boolean reference_orbitals for each atom")
    if radii.shape != z.shape:
        raise ValueError("radii must have shape [N] in graph atom order")
    slots, sizes = {}, {}
    for element, active, radius in zip(z.tolist(), valid, radii.tolist()):
        indices = active.nonzero().flatten().tolist()
        if element in slots and (slots[element] != indices or sizes[element] != radius):
            raise ValueError(f"inconsistent orbital slots or radii for Z={element}")
        slots[element], sizes[element] = indices, radius
    return slots, sizes


class TrainingData:
    """Select training and validation rows of trusted OpenMX data.

    NPZGraphDataset unpickles an entire graph_data.npz. For lazy loading,
    supply a UTF-8 .txt manifest with one single-graph NPZ per line. Relative
    paths start at the manifest directory. Empty lines and # comment lines
    are ignored. Use zero-based dataset positions for train_idx, val_idx and
    moments in both formats. Only training and validation rows can be requested.
    In-memory examples can use a list of PyG graphs and a split mapping.

    Supply PAO radii [N] in Bohr and optional signed initial moments [N] or
    [dataset_size,N] as numeric arrays or .npy files in graph atom order.
    The first training structure defines the per-element basis and radii.
    """

    def __init__(self, npz, split, *, radii, cutoff, width, moments=None):
        if not 0 < width <= cutoff < float("inf"):
            raise ValueError("require 0 < width <= cutoff < infinity")
        self.cutoff, self.width = cutoff, width
        if isinstance(npz, (list, tuple)):
            self._dataset = npz
        elif Path(npz).suffix.lower() == ".txt":
            self._dataset = _GraphFiles(Path(npz))
        else:
            self._dataset = NPZGraphDataset(npz)
        self.train_idx, self.val_idx = _split_indices(split, len(self._dataset))
        self._selected = set(self.train_idx + self.val_idx)
        self.train_graphs = Subset(self._dataset, self.train_idx.copy())
        self._radii = _array(radii, "radii")
        if (not torch.isfinite(self._radii).all() or (self._radii <= 0).any()
                or (self._radii > cutoff / 2).any()):
            raise ValueError("radii must be finite and positive with twice the largest <= cutoff")
        first = self.train_graphs[0]
        self.basis_def, self.radii = _basis(first, self._radii)
        self.nao_max = first.reference_orbitals.size(1)
        self._moments = None if moments is None else _array(moments, "moments")
        self._z = first.z.clone()
        n = len(first.z)
        if self._moments is not None and self._moments.shape not in ((n,), (len(self._dataset), n)):
            raise ValueError("moments must have shape [N] or [dataset_size,N]")

    def source_signature(self):
        """Detect ordinary reorderings or replacements without hashing graph payloads."""
        rows = self.train_idx + self.val_idx
        if isinstance(self._dataset, _GraphFiles):
            paths = [self._dataset.paths[i] for i in rows]
        elif isinstance(self._dataset, NPZGraphDataset):
            paths = [self._dataset.npz_path]
        else:
            raise ValueError("checkpoint metadata requires file-backed graphs")
        digest = hashlib.sha256()
        for source in paths:
            path = Path(source).resolve()
            stat = path.stat()
            digest.update(repr((str(path), stat.st_size, stat.st_mtime_ns)).encode())
        if self._moments is not None:
            signed = self._moments
            if signed.ndim == 2:
                signed = signed[rows]
            digest.update(signed.numpy().tobytes())
        digest.update(self._radii.numpy().tobytes())
        return digest.hexdigest()

    def graph(self, index):
        """Return a labelled CPU graph selected by its original archive index."""
        if (isinstance(index, bool) or not isinstance(index, (int, np.integer))
                or index not in self._selected):
            raise IndexError("expected a training or validation index")
        data = self._dataset[index]
        _working_unit(data)
        if getattr(data, "num_graphs", 1) != 1:
            raise ValueError("expected one structure per dataset row")
        if (self._moments is not None and self._moments.ndim == 1
                and not torch.equal(data.z, self._z)):
            raise ValueError("shared moments require the same atomic number sequence in every graph")
        if (_basis(data, self._radii) != (self.basis_def, self.radii)
                or data.reference_orbitals.size(1) != self.nao_max):
            raise ValueError("orbital slots and radii must agree with the training basis")
        _check_block_partitions(data)
        for key in ("Hon0", "Hoff0", "Sgon", "Sgoff", "Hon", "Hoff"):
            _tensor(data, key)
        return data

    def _signed_moments(self, data, index):
        moments = self._moments
        if moments is None:
            validate_spin_partitions(data)
            if any(x.is_complex() or x.dtype == torch.bool for x in (data.spin_length, data.spin_vec)):
                raise ValueError("expected real initial spin_length and spin_vec")
            moments = data.spin_length.float() * data.spin_vec[:, 2].float()
        elif moments.ndim == 2:
            moments = moments[index]
        moments = moments.float()
        if not torch.isfinite(moments).all():
            raise ValueError("signed moments must be finite in float32")
        return moments

    @torch.no_grad()
    def prepare(self, index, device="cpu"):
        """Use the full directed PAO row order for H0, Sg, targets and physical S."""
        data = self.graph(index)
        unit = _working_unit(data)
        moments = self._signed_moments(data, index)
        # Whitelist geometry fields so extra SCF metadata cannot enter a model.
        geometry = ("z", "pos", "edge_index", "inv_edge_idx", "cell_shift", "nbr_shift",
                    "reference_orbitals")
        model = Data(**{key: _tensor(data, key) for key in geometry}, reference_unit=unit,
                     batch=torch.zeros_like(data.z), node_counts=torch.tensor([len(data.z)]))
        if "cell" in data:
            model.cell = data.cell
        model.to(device)
        spectral = copy(model)
        for key in ("Son", "Soff"):
            if key in data:
                spectral[key] = _tensor(data, key).to(device)
        model.h0_independent = True
        for key in ("Hon0", "Hoff0", "Sgon", "Sgoff"):
            model[key] = data[key].to(device)
        rows = torch.arange(model.edge_index.size(1), device=device)
        graphs = prepare_graphs(model, rows, self._radii.to(device), self.cutoff, self.width,
                                single_graph=True)

        valid = data.reference_orbitals
        src, dst = data.edge_index
        on = valid[:, :, None] & valid[:, None, :]
        off = valid[src, :, None] & valid[dst, None, :]
        target = torch.cat(physical_blocks(data, "H", on, off, data.inv_edge_idx))
        mask = torch.cat((on, off)).flatten(1)
        return TrainingExample(graphs, moments.to(device), spectral, target.to(device),
                               mask.to(device), unit, 2 * int(mask.sum()))
