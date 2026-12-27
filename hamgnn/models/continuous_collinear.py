# SPDX-License-Identifier: GPL-3.0-only
"""Opt-in collinear Hamiltonians on a subset of an external environment graph.

The environment graph supplies all message edges. Output rows select directed
PAO pairs *including the lattice image*, in the order expected by the caller.
The head reuses existing parameters. No SCF labels or discrete spin flags are
read here. This single-structure API returns [onsites then edges, 2, nao**2].
"""
from copy import copy
from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn

from ..utils.periodic import validate_cartesian_shifts


def _quintic(x: Tensor) -> Tensor:
    # Evaluate from the closer endpoint to avoid cancellation near 1.
    x = x.clamp(0, 1)
    t = torch.where(x <= 0.5, x, 1 - x)
    y = t.pow(3) * (10 + t * (6 * t - 15))
    return torch.where(x <= 0.5, y, 1 - y)


def smooth_moment(moment: Tensor, saturation: float) -> Tensor:
    """Odd C2 response to signed collinear moments, saturated at +/-1.

    Use the same units for the moments and their positive saturation scale.
    The derivative at zero vanishes. The scale is a model choice.
    """
    if not moment.is_floating_point() or not torch.isfinite(moment).all():
        raise ValueError("signed moments must be finite floating point values")
    if not 0 < saturation < float("inf"):
        raise ValueError("saturation must be positive and finite")
    return moment.sign() * _quintic(moment.abs() / saturation)


def _even(x: Tensor, inverse: Tensor) -> Tensor:
    return (x + x[inverse]) * 0.5


@dataclass
class PairGraphs:
    """Fixed topology with fresh autograd graphs for each envelope evaluation."""

    _environment: Any
    _output: Any
    rows: Tensor
    radii: Tensor
    cutoff: float
    width: float
    single_graph: bool

    def __setstate__(self, state):
        # Older caches stored the selected shifts on a public output graph.
        # Reuse its topology only. Shift selection belongs to each forward.
        if "output" in state and "_output" not in state:
            state = state.copy()
            graph = copy(state.pop("output"))
            del graph.nbr_shift
            state["_output"] = graph
        self.__dict__.update(state)

    def _gate(self, graph, orbital_support):
        src, dst = graph.edge_index
        length = torch.linalg.vector_norm(graph.pos[dst] + graph.nbr_shift - graph.pos[src], dim=-1)
        limit = self.cutoff
        if orbital_support:
            radii = self.radii.to(graph.pos)
            limit = radii[src] + radii[dst]
        return _even(_quintic((limit - length) / self.width), graph.inv_edge_idx)

    @property
    def environment(self):
        # The caller may enable gradients after preparation. Never reuse a
        # detached gate or the saved tensors of an earlier backward pass.
        graph = copy(self._environment)
        graph.hamgnn_message_envelope = self._gate(graph, self.single_graph)
        return graph

    @property
    def output(self):
        # Indexing a differentiable shift creates an autograd node. Give each
        # forward its own selection, just as we do for the message envelope.
        graph = copy(self._output)
        graph.nbr_shift = self._environment.nbr_shift[self.rows]
        return graph

    @property
    def envelope(self):
        return self._gate(self.output, True)


def prepare_graphs(data, rows: Tensor, radii: Tensor, cutoff: float, width: float,
                   *, single_graph: bool = False) -> PairGraphs:
    """Validate one external graph and prepare the two compact envelopes.

    `radii` contains one orbital radius per atom. All lengths use the units
    of `data.pos`. Pass the representation's radial cutoff as `cutoff`.
    In single-graph mode data must already contain just the PAO edges.
    The caller supplies complete neighbor lists with each directed periodic
    image exactly once. If supplied, `data.cell` stores lattice vectors as rows.
    """
    if not 0 < width <= cutoff < float("inf"):
        raise ValueError("require 0 < width <= cutoff < infinity")
    n = len(data.z)
    if data.node_counts.numel() != 1 or data.node_counts.item() != n:
        raise ValueError("expected exactly one structure")
    if data.pos.shape != (n, 3) or not data.pos.is_floating_point():
        raise ValueError("expected floating point positions of shape [N, 3]")
    if radii.shape != (n,) or not torch.isfinite(radii).all() or (radii <= 0).any():
        raise ValueError("expected a finite positive radius per atom")
    if (data.edge_index.ndim != 2 or data.edge_index.size(0) != 2
            or data.edge_index.dtype not in (torch.int32, torch.long)):
        raise ValueError("expected a directed integer [2, E] edge index")
    if (data.edge_index < 0).any() or (data.edge_index >= n).any():
        raise ValueError("edge index outside the structure")
    src, dst = data.edge_index
    inv = data.inv_edge_idx
    e = len(src)
    if data.cell_shift.shape != (e, 3) or data.nbr_shift.shape != (e, 3):
        raise ValueError("expected an integer image and a Cartesian shift per edge")
    if not torch.equal(data.cell_shift, data.cell_shift.long()):
        raise ValueError("periodic cell shifts must be integer lattice coordinates")
    if rows.ndim != 1 or rows.dtype != torch.long or (rows < 0).any() or (rows >= e).any():
        raise ValueError("invalid output rows")
    if inv.shape != (e,) or inv.dtype != torch.long or (inv < 0).any() or (inv >= e).any():
        raise ValueError("invalid inverse indices")
    if not (torch.equal(inv[inv], torch.arange(e, device=inv.device))
            and torch.equal(src[inv], dst)
            and torch.equal(data.cell_shift[inv].long(), -data.cell_shift.long())
            and torch.allclose(data.nbr_shift[inv], -data.nbr_shift)):
        raise ValueError("reverse edges must use opposite periodic images")
    # Even unselected edges contribute to the convolution before PAO selection.
    keys = torch.cat((data.edge_index.T.long(), data.cell_shift.long()), dim=1)
    if len(torch.unique(keys, dim=0)) != e:
        raise ValueError("duplicate directed periodic edge in the environment")
    cell = getattr(data, "cell", None)
    if cell is not None:
        if (not isinstance(cell, Tensor) or cell.shape not in ((3, 3), (1, 3, 3))
                or not torch.isfinite(cell).all()):
            raise ValueError("expected one finite 3 by 3 cell")
        validate_cartesian_shifts(data.cell_shift, data.nbr_shift, cell)
    rank = torch.full_like(inv, -1)
    rank[rows] = torch.arange(len(rows), device=rows.device)
    reverse = rank[inv[rows]]
    if not torch.equal(rank[rows], torch.arange(len(rows), device=rows.device)) or (reverse < 0).any():
        raise ValueError("output rows must be unique and closed under reversal")
    if single_graph and len(rows) != e:
        raise ValueError("single_graph requires all edges in the output")
    radii_for_check = radii.to(data.pos)
    support = radii_for_check[src] + radii_for_check[dst]
    if (support > cutoff).any() or (support < width).any():
        raise ValueError("PAO support must lie within [width, cutoff]")
    length = torch.linalg.vector_norm(data.pos[dst] + data.nbr_shift - data.pos[src], dim=-1)
    if not torch.isfinite(length).all() or (length <= 0).any():
        raise ValueError("expected finite nonzero edge lengths")
    env, out = copy(data), copy(data)
    # Scatter operations require int64 even when input indices fit in int32.
    env.edge_index = data.edge_index.long()
    out.edge_index = env.edge_index[:, rows]
    out.cell_shift = data.cell_shift[rows]
    del out.nbr_shift  # Selected from the environment by PairGraphs.output.
    out.inv_edge_idx = reverse
    if getattr(data, "h0_independent", None) is not None:
        # Independent blocks on the environment graph follow the same directed
        # row order, including periodic images. Never index them by atom alone.
        for field in ("Hoff0", "Sgoff"):
            block = getattr(data, field, None)
            if block is None or len(block) != e:
                raise ValueError(f"{field} must follow the environment edge order")
            setattr(out, field, block[rows])
        # Keep optional targets and overlap derivatives aligned on PAO rows.
        for field in ("Hoff", "Soff", "dSoff"):
            if getattr(data, field, None) is not None:
                setattr(out, field, getattr(data, field)[rows])
    return PairGraphs(env, out, rows.clone(), radii, cutoff, width, single_graph)


def _exchange(graph, spin, j_on, j_off, *, exchange_mode="cell"):
    """Accumulate weighted collinear exchange on the directed PAO graph."""
    src, dst = graph.edge_index
    local = j_on * spin[:, None]
    outgoing = torch.zeros_like(local).index_add(0, src, j_off * spin[dst, None])
    at_source = local + outgoing
    if exchange_mode == "periodic":
        # Every edge represents a physical image of a periodic moment. Its
        # translation label can change when an atom is wrapped into the cell.
        incoming = torch.zeros_like(local).index_add(0, dst, j_off * spin[src, None])
        return at_source + incoming, at_source[src] + (local + incoming)[dst]

    # An incoming contribution belongs to a specific destination AND image.
    # Only zero-cell terms also reach the onsite block.
    keys = torch.cat((dst[:, None], graph.cell_shift.long()), dim=1)
    images, group = torch.unique(keys, dim=0, return_inverse=True)
    incoming = j_off.new_zeros((len(images), j_off.size(1)))
    incoming.index_add_(0, group, j_off * spin[src, None])
    zero = (graph.cell_shift == 0).all(dim=1)
    center = torch.zeros_like(local).index_add(0, dst[zero], j_off[zero] * spin[src[zero], None])
    return at_source + center, at_source[src] + local[dst] * zero[:, None] + incoming[group]


def _validate_collinear_head(head):
    if (not head.collinear_spin or not head.spin_constrained or head.soc_switch
            or not head.ham_only or head.calculate_band_energy or head.add_H0
            or head.zero_point_shift or head.add_quartic or not head.use_learned_weight):
        raise ValueError("expected a collinear, learned-weight J head without SOC, H0 or band postprocessing")


class _OrbitalMaps(nn.Module):
    """Fixed spherical-to-orbital and scalar-J maps for a single output head."""

    def __init__(self, head):
        super().__init__()
        self.register_buffer("transform", None, persistent=False)
        self.register_buffer("j_channel", None, persistent=False)
        self._built_for = None
        self.register_load_state_dict_post_hook(self._invalidate)
        self.prepare(head)

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        # A float64 -> float32 -> float64 round trip can round the scaled
        # transform differently from the CG coefficients used to build it.
        self._built_for = None
        return self

    @staticmethod
    def _invalidate(module, incompatible_keys):
        # The checkpoint includes the head's Clebsch-Gordan coefficients.
        module._built_for = None

    def prepare(self, head):
        cg = next(head.cg_calculator.buffers())
        if self._built_for == (cg.device, cg.dtype):
            return
        # Recompute after a precision change. Casting a pre-scaled float32
        # map to float64 loses precision compared with scaling the cast CGs.
        # Keep normal buffers even when setup runs inside inference_mode.
        with torch.inference_mode(False), torch.no_grad():
            basis = torch.eye(head.nao_max ** 2, dtype=cg.dtype, device=cg.device)
            dims = head.hamiltonian_irreps_dimensions.tolist()
            blocks = head.merge_tensor_components(basis.split(dims, dim=-1))
            self.transform = head.reorder_matrix(blocks).contiguous()
            # Scalar J repeats a shell-pair channel throughout each submatrix.
            # Passing the channel numbers through the original expansion also
            # preserves its distinct convention (no orbital reordering).
            channels = torch.arange(head.num_blocks, device=cg.device)
            self.j_channel = head.construct_j_coupling_matrix(channels[None]).flatten()
            self._built_for = (cg.device, cg.dtype)

    def matrix(self, values: Tensor) -> Tensor:
        return values @ self.transform.to(values)

    def coupling(self, values: Tensor) -> Tensor:
        return values.index_select(-1, self.j_channel)


def configure_orbital_maps(head, enabled: bool = True) -> None:
    """Opt into precomputed OpenMX maps for collinear_blocks on this head.

    Call after loading the head. The maps add no parameters or checkpoint
    entries. Disabling them restores the original per-shell readout.
    """
    if not enabled:
        if hasattr(head, "_orbital_maps"):
            del head._orbital_maps
        return

    from .hamgnn_output import HamGNNPlusPlusOut

    if not isinstance(head, HamGNNPlusPlusOut) or head.ham_type != "openmx":
        raise ValueError("orbital maps require an OpenMX HamGNNPlusPlusOut head")
    _validate_collinear_head(head)
    head._orbital_maps = _OrbitalMaps(head).train(head.training)


def collinear_blocks(head, graphs: PairGraphs, features, spin: Tensor, *,
                     exchange_mode: str = "cell") -> Tensor:
    """Assemble the PAO blocks given environment features and signed spin coefficients.

    Gate J before summing over neighbors and the entire offsite block after
    exchange. The last Hermitian projection covers both spin channels.
    The default "cell" preserves the original head's grouping by lattice image.
    "periodic" includes all directed images at both endpoints, assuming the
    same collinear moment on all translations of each atom. Use the same
    convention during training and inference.
    """
    if exchange_mode not in ("cell", "periodic"):
        raise ValueError("exchange_mode must be 'cell' or 'periodic'")
    _validate_collinear_head(head)
    g = graphs.output
    head.validate_elements_in_basis_def(g)
    if spin.shape != g.z.shape or not torch.isfinite(spin).all():
        raise ValueError("expected one signed spin coefficient per atom")
    node, edge = features["node_attr"], features["edge_attr"][graphs.rows]
    inv = g.inv_edge_idx
    maps = getattr(head, "_orbital_maps", None)
    if maps is None:
        dims = head.hamiltonian_irreps_dimensions.tolist()

        def matrix(values):
            blocks = torch.split(values, dims, dim=-1)
            return head.reorder_matrix(head.merge_tensor_components(blocks))

        def coupling(values):
            return head.construct_j_coupling_matrix(values).flatten(1)
    else:
        maps.prepare(head)
        matrix, coupling = maps.matrix, maps.coupling

    def pair(onsite, offsite):
        a = head.symmetrize_onsite_hamiltonian(matrix(onsite(node)))
        b = head.symmetrize_offsite_hamiltonian(matrix(offsite(edge)), inv)
        return head.apply_orbital_masks_to_hamiltonians(a, b, g)

    base_on, base_off = pair(head.onsite_hamiltonian_network, head.offsite_hamiltonian_network)
    w_on, w_off = pair(head.onsite_weight_network, head.offsite_weight_network)
    j_on = coupling(head.onsite_J_network(node))
    j_off = coupling(head.offsite_J_network(edge))
    envelope = graphs.envelope
    gate = envelope.to(j_on)
    on, off = _exchange(g, spin.to(j_on), j_on, j_off * gate[:, None],
                        exchange_mode=exchange_mode)
    m_on, m_off = w_on * on, w_off * off
    sites = torch.stack((base_on + m_on, base_on - m_on), dim=1)
    bonds = torch.stack((base_off + m_off, base_off - m_off), dim=1) * gate[:, None, None]
    sites, bonds = _finalize_collinear(head, g, sites, bonds, inv, envelope)
    return torch.cat((sites, bonds))


def _finalize_collinear(head, data, sites, bonds, inv, envelope=None):
    """Hermitian projection of both spins, then a single geometry reference."""
    d = head.nao_max

    def transpose(h):
        return h.unflatten(-1, (d, d)).transpose(-1, -2).flatten(-2)

    sites = (sites + transpose(sites)) * 0.5
    bonds = (bonds + transpose(bonds[inv])) * 0.5
    reference = getattr(head, "overlap_reference", None)
    if reference is not None:
        on, off = reference.blocks(data, envelope=envelope, dtype=sites.dtype)
        scale = reference.residual_scale(data)
        sites = sites * scale + on.to(sites)
        bonds = bonds * scale + off.to(bonds)
    return sites, bonds


def continuous_collinear(representation, head, graphs: PairGraphs,
                         moments: Tensor, saturation: float, *,
                         exchange_mode: str = "cell") -> Tensor:
    """Run an external HamGNNConvE3 and read out only its requested PAO pairs.

    Set exchange_mode="periodic" for image-independent exchange sums on
    periodic crystals. The default is compatible with earlier checkpoints.
    See collinear_blocks for the two conventions.
    """
    if graphs.cutoff != representation.cutoff:
        raise ValueError("the envelope and representation cutoffs must agree")
    if representation.build_internal_graph:
        raise ValueError("use an external message graph")
    features = representation(graphs.environment)
    return collinear_blocks(head, graphs, features, smooth_moment(moments, saturation),
                            exchange_mode=exchange_mode)
