# SPDX-License-Identifier: GPL-3.0-only
"""NextHAM's H0-conditioned architecture for HamGNN's external OpenMX graphs."""
import math

import torch
from e3nn import o3
from torch import nn

from .encoder import OpenMXH0Encoder
from .tracegrad import TraceGrad
from .transformer import NextHAMTransformerBlock


# Keep the high-order channels needed by the 26-slot f-orbital readout.
_DEFAULT_HIDDEN = (
    "32x0e+24x1o+9x1e+12x2o+25x2e+18x3o+9x3e+4x4o+9x4e+4x5o+1x5e+1x6e"
)


class NextHAMRepresentation(nn.Module):
    """Compute spin-independent features for continuous_collinear.

    Pass graphs.environment from prepare_graphs. Lengths (including cutoff)
    use the graph's units. H0 uses the graph's reference_unit. The model adds
    onsite rows internally and returns only the original directed edge rows.
    It never reads SCF labels, magnetic moments or target eigenvectors.
    """

    build_internal_graph = False

    def __init__(self, *, cutoff, nao_max=26, irreps_hidden=_DEFAULT_HIDDEN,
                 num_layers=4, num_heads=4, num_radial=64, lmax=5,
                 radial_hidden=64, trace_hidden=128, trace_dim=64, basis_def=None,
                 edge_chunk_size=None):
        super().__init__()
        self.cutoff = float(cutoff)
        if not 0 < self.cutoff < math.inf:
            raise ValueError("cutoff must be positive and finite")
        if num_layers < 1 or num_radial < 2 or not 0 <= lmax <= 11:
            raise ValueError("require num_layers >= 1, num_radial >= 2 and 0 <= lmax <= 11")
        hidden = self.irreps_node_features = o3.Irreps(irreps_hidden).simplify()
        self.encoder = OpenMXH0Encoder(hidden, nao_max=nao_max, basis_def=basis_def)
        self.irreps_edge_sh = o3.Irreps.spherical_harmonics(lmax)
        # NextHAM GaussianExpansion, scaled to the chosen graph cutoff.
        self.register_buffer("centers", torch.linspace(0., self.cutoff, num_radial),
                             persistent=False)
        self.radial_width = 0.5 * self.cutoff / num_radial
        self.blocks = nn.ModuleList(
            NextHAMTransformerBlock(hidden, self.irreps_edge_sh, num_radial,
                                    num_heads=num_heads, radial_hidden=radial_hidden,
                                    edge_chunk_size=edge_chunk_size)
            for _ in range(num_layers)
        )
        # The original final layer only supplies an auxiliary trace loss.
        # Our final states feed the Hamiltonian and exchange heads directly.
        self.trace_layers = nn.ModuleList(
            TraceGrad(hidden, hidden_dim=trace_hidden, invariant_dim=trace_dim)
            for _ in range(num_layers - 1)
        )

    def forward(self, data):
        node, edge = self.encoder(data)
        src, dst = data.edge_index
        n = len(node)
        gate = getattr(data, "hamgnn_message_envelope", None)
        if (not isinstance(gate, torch.Tensor) or gate.shape != src.shape
                or not gate.is_floating_point() or not torch.isfinite(gate).all()
                or (gate < 0).any() or (gate > 1).any()):
            raise ValueError("pass graphs.environment from prepare_graphs with a valid envelope")
        delta = data.pos[dst] + data.nbr_shift - data.pos[src]
        lengths = delta.norm(dim=-1)
        if not torch.isfinite(lengths).all() or (lengths <= 0).any():
            raise ValueError("external edges must have finite nonzero lengths")

        # Onsite self-loops are distinct from (i,i,R != 0). Construct their
        # distance and harmonics separately so no derivative of |0| is needed.
        atoms = torch.arange(n, device=src.device)
        index = torch.cat((data.edge_index, torch.stack((atoms, atoms))), dim=1)
        gate = torch.cat((gate.to(node), node.new_ones(n)))
        distance = torch.cat((lengths.to(node), node.new_zeros(n)))
        radial = torch.exp(-0.5 * ((distance[:, None] - self.centers) / self.radial_width).square())
        harmonics = o3.spherical_harmonics(
            self.irreps_edge_sh, delta[:, [1, 2, 0]].to(node),
            normalize=True, normalization="component",
        )
        onsite = node.new_zeros((n, self.irreps_edge_sh.dim))
        onsite[:, 0] = 1.
        harmonics = torch.cat((harmonics, onsite))
        edge = torch.cat((edge, node))
        for i, layer in enumerate(self.blocks):
            node, edge = layer(node, edge, index, harmonics, radial, gate)
            if i < len(self.trace_layers):
                edge, _ = self.trace_layers[i](edge)
        return {"node_attr": node, "edge_attr": edge[:len(src)]}
