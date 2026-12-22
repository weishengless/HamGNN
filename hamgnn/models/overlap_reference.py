# SPDX-License-Identifier: GPL-3.0-only
"""Spin-independent geometry reference for collinear OpenMX Hamiltonians."""
from collections.abc import Mapping
from copy import deepcopy
import math
from numbers import Integral, Real

import torch
from torch import Tensor, distributed as dist, nn

from ..utils.periodic import validate_cartesian_shifts
from ..utils.reference_layout import derivative_rows


HARTREE_TO_EV = 27.211386245988
_EV = {"eV": 1., "Hartree": HARTREE_TO_EV}
# The OpenMX packer accepts 1e-7 Ha (2.72e-6 eV). Leave room for FP32
# storage rounding when the same blocks are later read in FP64.
_HERMITIAN_ATOL_EV = 3e-6
_H0_SPIN_ATOL_EV = 1e-6
_CONVENTION = "f * (H0 + c * Sg)"


def _check_unit(unit):
    if not isinstance(unit, str) or unit not in _EV:
        raise ValueError(f"unknown energy unit {unit!r}, expected 'eV' or 'Hartree'")
    return unit


def _taper_config(taper):
    if taper is None:
        return None
    if not isinstance(taper, Mapping) or set(taper) != {"radii", "width"}:
        raise ValueError("taper requires width and radii keyed by atomic number")
    width = float(taper["width"])
    if not 0 < width < math.inf or not isinstance(taper["radii"], Mapping) or not taper["radii"]:
        raise ValueError("taper requires finite positive width and nonempty radii")
    radii = {}
    for key, radius in taper["radii"].items():
        if not str(key).isdecimal() or not 1 <= int(key) <= 118 or int(key) in radii:
            raise ValueError("taper radii require distinct atomic numbers")
        if not 0 < float(radius) < math.inf:
            raise ValueError("taper radii must be finite and positive")
        radii[int(key)] = float(radius)
    return {"width": width, "radii": radii}


def _tensor(data, name):
    value = getattr(data, name, None)
    if not isinstance(value, Tensor):
        raise ValueError(f"overlap reference requires tensor {name}")
    return value


def reference_basis(defaults, shells, overrides):
    """Allow the same non-default orbital slots as the OpenMX packer."""
    if not isinstance(overrides, Mapping):
        raise ValueError("basis_overrides must map atomic numbers to orbital slots")
    basis = dict(defaults)
    for key, slots in overrides.items():
        if not str(key).isdecimal() or not 1 <= int(key) <= 98:
            raise ValueError("invalid atomic number in basis_overrides")
        if (not isinstance(slots, (list, tuple)) or not slots
                or any(type(i) is not int or not 0 <= i < shells.dim for i in slots)
                or list(slots) != sorted(set(slots))):
            raise ValueError("expected increasing, distinct orbital slots within nao_max")
        selected = set(slots)
        for shell in shells.slices():
            count = sum(i in selected for i in range(shell.start, shell.stop))
            if count not in (0, shell.stop - shell.start):
                raise ValueError("basis_overrides must select whole angular momentum shells")
        basis[int(key)] = list(slots)
    return basis


def _working_unit(data):
    count = getattr(data, "num_graphs", 1)
    independent = getattr(data, "h0_independent", None)
    if isinstance(independent, Tensor):
        independent = (independent.dtype == torch.bool and independent.numel() == count
                       and bool(independent.all()))
    elif count != 1:
        independent = False
    if independent is not True:
        raise ValueError("independent geometry inputs required (h0_independent=True)")
    return _graph_unit(data)


def _graph_unit(data, default=None):
    count = getattr(data, "num_graphs", 1)
    if isinstance(data, Mapping):
        count = data.get("num_graphs", count)
        unit = data.get("reference_unit", default)
    else:
        unit = getattr(data, "reference_unit", default)
    if isinstance(unit, (list, tuple)):
        if not unit or len(unit) != count or any(u != unit[0] for u in unit):
            raise ValueError("expected a single reference_unit throughout the batch")
        unit = unit[0]
    if unit is None:
        raise ValueError("overlap reference requires reference_unit")
    return _check_unit(unit)


def _pairs(data, n, allow_half):
    """Look up (j,i,-R) for each (i,j,R). Only fitting allows unmatched rows."""
    edges, shift = _tensor(data, "edge_index"), _tensor(data, "cell_shift")
    if edges.ndim != 2 or edges.size(0) != 2 or edges.dtype != torch.long:
        raise ValueError("expected long edge_index of shape [2,E]")
    src, dst = edges
    e = len(src)
    if (edges < 0).any() or (edges >= n).any():
        raise ValueError("edge_index outside structure")
    if shift.shape != (e, 3) or not torch.equal(shift, shift.long()):
        raise ValueError("expected integer cell_shift of shape [E,3]")
    if ((src == dst) & (shift == 0).all(dim=1)).any():
        raise ValueError("zero-image self edge duplicates an onsite block")

    keys = torch.cat((edges.T, shift.long()), dim=1)
    reversed_keys = torch.cat((edges.flip(0).T, -shift.long()), dim=1)
    unique, ranks = torch.unique(torch.cat((keys, reversed_keys)), dim=0, return_inverse=True)
    lookup = edges.new_full((len(unique),), -1)
    rows = torch.arange(e, device=edges.device)
    lookup[ranks[:e]] = rows
    if not torch.equal(lookup[ranks[:e]], rows):
        raise ValueError("duplicate directed periodic edges")
    reverse = lookup[ranks[e:]]
    if not allow_half and (reverse < 0).any():
        raise ValueError("missing reverse periodic edge")

    # PyG offsets edge_index, but leaves inv_edge_idx local to each structure.
    local = reverse
    batch = getattr(data, "batch", None)
    if batch is not None:
        groups = batch[src]
        if not torch.equal(groups, batch[dst]):
            raise ValueError("edge crosses structures in the batch")
        counts = torch.bincount(groups)
        offsets = counts.cumsum(0) - counts
        local = torch.where(reverse < 0, reverse, reverse - offsets[groups])
    inv = getattr(data, "inv_edge_idx", None)
    if inv is not None and (inv.dtype != torch.long or not torch.equal(inv, local)):
        raise ValueError("inv_edge_idx does not match reverse periodic images")
    cell = getattr(data, "cell", None)
    if cell is not None:
        count = getattr(data, "num_graphs", 1)
        if (not isinstance(cell, Tensor) or cell.shape not in ((3 * count, 3), (count, 3, 3))
                or not torch.isfinite(cell).all()):
            raise ValueError("expected one finite 3 by 3 cell per structure")
        # PyG concatenates [3,3] cells in three rows and [1,3,3] cells in one.
        slices = getattr(data, "_slice_dict", None)
        if slices and "cell" in slices:
            rows = 3 if cell.ndim == 2 else 1
            if not (slices["cell"].diff() == rows).all():
                raise ValueError("expected one cell per structure before batching")
    if getattr(data, "nbr_shift", None) is not None:
        cart = data.nbr_shift
        paired = reverse >= 0
        if (cart.shape != (e, 3) or not torch.isfinite(cart).all()
                or not torch.allclose(cart[paired], -cart[reverse[paired]], atol=1e-6)):
            raise ValueError("expected finite opposite nbr_shift on reverse edges")
        if cell is not None:
            validate_cartesian_shifts(shift, cart, cell.reshape(count, 3, 3),
                                      None if batch is None else batch[src])
    return src, dst, reverse


def validate_spin_partitions(data):
    """Check one spin per atom before magnetic masks or exchange use the rows."""
    slices = getattr(data, "_slice_dict", None)
    n = len(data.z)
    for name, shape in (("spin_length", (n,)), ("spin_vec", (n, 3))):
        if _tensor(data, name).shape != shape:
            raise ValueError(f"expected {name} of shape {shape}")
        if slices and name in slices and not torch.equal(slices[name], slices["z"]):
            raise ValueError(f"{name} rows do not match z in every structure")


def _check_block_partitions(data):
    """Reject compensating row-count errors across collated PyG structures."""
    # The solver splits all onsite blocks by node_counts. Standalone fitting
    # also accepts a graph without this optional split metadata.
    ptr = getattr(data, "ptr", None)
    counts = getattr(data, "node_counts", None)
    if counts is not None:
        batch = getattr(data, "batch", None)
        if ptr is not None:
            actual = ptr.diff()
        elif batch is not None:
            actual = torch.bincount(batch)
        else:
            actual = data.z.new_tensor([len(data.z)])
        # During fitting PyG has not yet collated scalar counts into a vector.
        if ptr is None and len(actual) == 1:
            if isinstance(counts, Integral) and not isinstance(counts, bool):
                counts = actual.new_tensor([counts])
            elif isinstance(counts, Tensor) and counts.ndim == 0:
                counts = counts.unsqueeze(0)
        if (not isinstance(counts, Tensor)
                or counts.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.long)
                or not torch.equal(counts, actual)):
            raise ValueError("node_counts must match the number of atoms in every structure")

    # PyG records the cumulative per-field offsets during collation. Totals
    # alone cannot distinguish two dimers from a one-row and a three-row label.
    slices = getattr(data, "_slice_dict", None)
    if not slices:
        return
    # Explicit num_nodes can disagree with the actual per-graph atom rows.
    # PyG may leave its slicing metadata on CPU when moving a batch to GPU.
    if ptr is not None and not torch.equal(ptr, slices["z"].to(ptr.device)):
        raise ValueError("node_counts and ptr must match z rows in every structure")
    for axis, fields in (
        ("z", ("pos", "reference_orbitals", "Hon0", "Sgon", "Hon", "Son", "dSon")),
        ("edge_index", ("cell_shift", "nbr_shift", "inv_edge_idx",
                        "Hoff0", "Sgoff", "Hoff", "Soff", "dSoff")),
    ):
        for field in fields:
            if field in slices and not torch.equal(slices[field], slices[axis]):
                raise ValueError(f"{field} rows do not match {axis} in every structure")


def overlap_derivative(data, name, valid):
    """Validate optional Cartesian overlap derivatives before the reciprocal split."""
    rows, d, _ = valid.shape
    x = derivative_rows(_tensor(data, name), name, rows, d)
    x = x.masked_fill(~valid.flatten(1)[:, :, None], 0.)
    if not torch.isfinite(x).all():
        raise ValueError(f"{name} must be finite on valid orbitals")
    return x


def _matrix(data, name, valid, reverse, channels, *, dtype=None):
    """Discard padding before testing finiteness and Hermiticity."""
    x = _tensor(data, name)
    n, d, _ = valid.shape
    if channels == 1 and x.shape == (n, d * d):
        x = x[:, None]
    if not x.is_floating_point() or x.shape != (n, channels, d * d):
        raise ValueError(f"invalid {name}, expected float blocks [{n},{channels},{d * d}]")
    if dtype is not None:
        x = x.to(dtype=dtype)
    x = x.masked_fill(~valid.flatten(1)[:, None], 0.)
    if not torch.isfinite(x).all():
        raise ValueError(f"{name} must be finite on valid orbitals")
    transposed = x.unflatten(-1, (d, d)).transpose(-1, -2).flatten(-2)
    if reverse is not None:
        transposed = torch.where((reverse >= 0)[:, None, None], transposed[reverse], x)
    # H and H0 carry energy units. S and Sg are dimensionless.
    atol = _HERMITIAN_ATOL_EV / _EV[_graph_unit(data)] if name.startswith("H") else 1e-6
    if not torch.allclose(x, transposed, atol=atol):
        raise ValueError(f"{name} must be Hermitian across reverse periodic images")
    return (x + transposed) * .5


def _shared_h0(data, name, valid, reverse, *, dtype=None):
    """Validate and average the spin copies in the graph's energy unit."""
    h = _tensor(data, name)
    if dtype is None:
        dtype = torch.promote_types(torch.float32, h.dtype)
    channels = 2 if h.ndim == 3 and h.size(1) == 2 else 1
    h = _matrix(data, name, valid, reverse, channels, dtype=dtype)
    if channels == 2:
        # Only the absolute tolerance carries units. Keep the default rtol.
        atol = _H0_SPIN_ATOL_EV / _EV[_graph_unit(data)]
        if not torch.allclose(h[:, 0], h[:, 1], atol=atol):
            raise ValueError(f"{name} must be shared by both spins")
    return h.mean(1, keepdim=True)


def physical_blocks(data, prefix, on_mask, off_mask, reverse):
    """Check physical H or S on the same active slots as the reference fit."""
    channels = 2 if prefix == "H" else 1
    on = _matrix(data, prefix + "on", on_mask, None, channels)
    off = _matrix(data, prefix + "off", off_mask, reverse, channels)
    if channels == 1:
        return on[:, 0], off[:, 0]
    return on, off


class OverlapReference(nn.Module):
    """A fixed or once-fitted scalar shared by both spins and all structures.

    Pass the output head's basis_def and nao_max to check graph masks. Distances,
    taper width and radii use the units of data.pos. Only fit() reads labels.
    """

    def __init__(self, mode="fit", coefficient=None, unit="eV", taper=None, *,
                 residual_unit="Hartree", basis_def=None, nao_max=None):
        super().__init__()
        if mode == "fit" and coefficient is not None:
            raise ValueError("only fixed mode accepts a coefficient")
        if (basis_def is None) != (nao_max is None):
            raise ValueError("provide basis_def and nao_max together")
        expected = None
        if basis_def is not None:
            expected = torch.zeros((119, nao_max), dtype=torch.bool)
            for z, orbitals in basis_def.items():
                expected[z, orbitals] = True
        self.register_buffer("_basis", expected, persistent=False)
        self._slots = None if basis_def is None else {
            int(z): tuple(map(int, orbitals)) for z, orbitals in basis_def.items()
        }
        self.residual_unit = _check_unit(residual_unit)
        self.set_extra_state(dict(mode=mode, coefficient=coefficient, unit=unit,
                                  convention=_CONVENTION, taper=taper, ready=coefficient is not None,
                                  orbitals=self._slots))

    @property
    def ready(self):
        return self.coefficient is not None

    def get_extra_state(self):
        # A Python float keeps its FP64 precision across module.float()/half().
        return dict(mode=self.mode, coefficient=self.coefficient, unit=self.unit, orbitals=deepcopy(self._slots),
                    residual_unit=self.residual_unit, convention=_CONVENTION,
                    taper=deepcopy(self.taper), ready=self.ready)

    def set_extra_state(self, state):
        if state.get("convention") != _CONVENTION:
            raise ValueError("unknown overlap reference convention")
        if state["orbitals"] != self._slots:
            raise ValueError("checkpoint orbital mapping differs from the configured basis")
        mode, c = state["mode"], state["coefficient"]
        if mode not in ("fixed", "fit") or (mode == "fixed" and c is None):
            raise ValueError("use mode='fit' or mode='fixed' with a finite coefficient")
        if state["ready"] != (c is not None) or (c is not None and (
                isinstance(c, bool) or not isinstance(c, Real) or not math.isfinite(c))):
            raise ValueError("invalid overlap reference coefficient or readiness")
        unit, taper = _check_unit(state["unit"]), _taper_config(state["taper"])
        # Older checkpoints implicitly used their training graphs' energy unit.
        self.residual_unit = _check_unit(state.get("residual_unit", self.residual_unit))
        self.mode, self.coefficient = mode, None if c is None else float(c)
        self.unit, self.taper = unit, taper

    def _gate(self, data, src, dst, reverse, envelope, *, fitting):
        if self.taper is None:
            if envelope is None:
                return 1.
            gate = _tensor(data, "Sgoff").new_ones(len(src))
        else:
            from .continuous_collinear import _quintic

            pos, shift = _tensor(data, "pos"), _tensor(data, "nbr_shift")
            if pos.shape != (len(data.z), 3) or not pos.is_floating_point() or not torch.isfinite(pos).all():
                raise ValueError("expected finite positions for the PAO taper")
            if fitting:
                pos, shift = pos.double(), shift.double()
            width, radii = self.taper["width"], self.taper["radii"]
            radius = pos.new_tensor([radii.get(i, 0.) for i in range(119)])[data.z]
            support = radius[src] + radius[dst]
            if (radius <= 0).any() or not torch.isfinite(support).all() or (support < width).any():
                raise ValueError("missing taper radius or PAO support below taper width")
            length = torch.linalg.vector_norm(pos[dst] + shift - pos[src], dim=-1)
            if not torch.isfinite(length).all() or (length <= 0).any():
                raise ValueError("expected finite nonzero edge lengths")
            gate = _quintic((support - length) / width)
            gate = .5 * (gate + torch.where(reverse >= 0, gate[reverse], gate))
        if envelope is None:
            return gate[:, None, None]
        if (not isinstance(envelope, Tensor) or envelope.shape != gate.shape or not envelope.is_floating_point()
                or (envelope < 0).any() or (envelope > 1).any()
                or not torch.equal(envelope, envelope[reverse])
                or not torch.allclose(envelope.to(gate), gate, atol=1e-6)):
            raise ValueError("external envelope disagrees with the overlap reference taper")
        return envelope[:, None, None]

    def _parts(self, data, *, fitting=False, envelope=None, dtype=None):
        z, valid = _tensor(data, "z"), _tensor(data, "reference_orbitals")
        if z.dtype != torch.long or z.ndim != 1 or not len(z) or (z < 1).any() or (z > 118).any():
            raise ValueError("expected a nonempty vector of atomic numbers")
        if (valid.dtype != torch.bool or valid.ndim != 2 or len(valid) != len(z)
                or not valid.any(1).all()):
            raise ValueError("expected nonempty boolean reference_orbitals per atom")
        if self._basis is not None and not torch.equal(self._basis.to(z.device)[z], valid):
            raise ValueError("reference_orbitals must match the output head basis_def")
        _check_block_partitions(data)
        src, dst, reverse = _pairs(data, len(z), fitting)
        gate = self._gate(data, src, dst, reverse, envelope, fitting=fitting)
        if fitting:
            dtype = torch.float64
        elif dtype is None:
            # Standalone callers have no output head to define the precision.
            dtype = torch.float32
            for name in ("Hon0", "Hoff0", "Sgon", "Sgoff"):
                dtype = torch.promote_types(dtype, _tensor(data, name).dtype)
        else:
            dtype = torch.promote_types(torch.float32, dtype)
        if isinstance(gate, Tensor):
            gate = gate.to(dtype=dtype)
        for kind, left, right, inv, f in (
            ("on", valid, valid, None, 1.),
            ("off", valid[src], valid[dst], reverse, gate),
        ):
            mask = left[:, :, None] & right[:, None, :]
            h = _shared_h0(data, "H" + kind + "0", mask, inv, dtype=dtype)
            s = _matrix(data, "Sg" + kind, mask, inv, 1, dtype=dtype)
            yield h, s, f, kind, mask, inv

    def residual_scale(self, data):
        """Convert the learned correction from checkpoint to graph units."""
        return _EV[self.residual_unit] / _EV[_working_unit(data)]

    def objective_input_unit(self, batch):
        """Read the graph unit without repeating the device-side independence check.

        Standalone criteria may receive only precomputed tensors, already in
        checkpoint units. The physical head and fit always require explicit units.
        """
        return _graph_unit(batch, default=self.residual_unit)

    def objective_scale(self, unit):
        """Convert physical energy operands to the checkpoint's training unit."""
        return _EV[unit] / _EV[self.residual_unit]

    def blocks(self, data, *, envelope=None, dtype=None):
        """Return [N,1,nao²] and [E,1,nao²] in graph units, at least FP32."""
        if not self.ready:
            raise ValueError("fit the overlap reference on training data before prediction")
        c = self.coefficient * (_EV[self.unit] / _EV[_working_unit(data)])
        # Multiplication by a Python scalar would otherwise round c in Sg's
        # storage dtype, which can change when a different crystal is batched.
        parts = self._parts(data, envelope=envelope, dtype=dtype)
        return tuple(f * (h + c * s) for h, s, f, *_ in parts)

    @torch.no_grad()
    def fit(self, train_data, *, device=None):
        """Fit once over an indexable training split, without sampler padding."""
        if self.ready:
            return self.coefficient
        distributed = dist.is_available() and dist.is_initialized()
        rank, world = (dist.get_rank(), dist.get_world_size()) if distributed else (0, 1)
        sums = torch.zeros(2, dtype=torch.float64)
        error = None
        try:
            for index in range(rank, len(train_data), world):
                data = train_data[index]
                scale = _EV[_working_unit(data)] / _EV[self.unit]
                for h, s, f, kind, mask, inv in self._parts(data, fitting=True):
                    target = _matrix(data, "H" + kind, mask, inv, 2, dtype=torch.float64)
                    weight = 1. if inv is None else 1. + (inv < 0)[:, None, None].double()
                    x = (f * s).expand_as(target)
                    y = target - f * h
                    sums[0] += (weight * x * y).sum().cpu() * scale
                    sums[1] += (weight * x.square()).sum().cpu()
        except Exception as exc:
            if not distributed:
                raise
            # Let every worker reach both collectives even if one shard is bad.
            error = exc
            sums.fill_(math.nan)
        if distributed:
            if device is None and dist.get_backend() == "nccl":
                device = torch.device("cuda", torch.cuda.current_device())
            sums = sums.to(device=device)
            for value in sums:
                dist.all_reduce(value, op=dist.ReduceOp.SUM)
            if error is not None:
                raise error
        numerator, denominator = sums.tolist()
        if denominator == 0:
            raise ValueError("zero denominator in overlap reference fit")
        if not all(map(math.isfinite, (numerator, denominator, numerator / denominator))):
            raise ValueError("nonfinite overlap reference statistics or invalid training shard")
        self.coefficient = numerator / denominator
        return self.coefficient


def _independent_overlap_and_masks(data, nao_max):
    valid = _tensor(data, "reference_orbitals")
    n = len(data.z)
    if valid.dtype != torch.bool or valid.shape != (n, nao_max) or not valid.any(1).all():
        raise ValueError("orbital mask does not match the requested basis size")
    if ("Son" in data) != ("Soff" in data):
        raise ValueError("provide both Son and Soff or omit both")

    src, dst, reverse = _pairs(data, n, allow_half=False)
    on_mask = valid[:, :, None] & valid[:, None, :]
    off_mask = valid[src, :, None] & valid[dst, None, :]
    masks = on_mask, off_mask, reverse
    return physical_blocks(data, "S" if "Son" in data else "Sg", *masks), masks


@torch.no_grad()
def independent_overlap(data, nao_max):
    """Validate a single graph's overlap before the standalone band solve."""
    overlap, _ = _independent_overlap_and_masks(data, nao_max)
    return overlap


@torch.no_grad()
def independent_band_blocks(data, nao_max):
    """Check the selected H and S against the same active slots and image pairs."""
    overlap, masks = _independent_overlap_and_masks(data, nao_max)
    return physical_blocks(data, "H", *masks), overlap
