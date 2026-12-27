# SPDX-License-Identifier: MIT
# Adapted from DavidYin94/NextHAM, nets/graph_attention_transformer.py.
# Copyright (c) 2026 NextHAM
"""Joint node and edge attention for the NextHAM representation."""

import torch
from e3nn import o3
from e3nn.nn import Gate
from torch import nn
from torch.utils.checkpoint import checkpoint, set_checkpoint_early_stop


def _depthwise_product(irreps_in, irreps_sh, *, shared_weights):
    """Keep one channel per input copy and allowed Clebsch-Gordan path."""
    paths, output = [], []
    for i, (mul, field) in enumerate(irreps_in):
        for j, (_, harmonic) in enumerate(irreps_sh):
            for ir in field * harmonic:
                if ir in irreps_in:
                    paths.append((i, j, len(output)))
                    output.append((mul, ir))
    # Group equal outputs so the following linear map can mix them in one go.
    ordered, permutation, _ = o3.Irreps(output).sort()
    return o3.TensorProduct(
        irreps_in, irreps_sh, ordered,
        [(i, j, permutation[k], "uvu", True) for i, j, k in paths],
        internal_weights=shared_weights, shared_weights=shared_weights,
    )


def _gate(irreps):
    """SiLU on invariant scalars and a separate scalar gate per other copy."""
    scalars = o3.Irreps([(m, ir) for m, ir in irreps if ir.is_scalar()]).simplify()
    tensors = o3.Irreps([(m, ir) for m, ir in irreps if not ir.is_scalar()])
    gates = o3.Irreps([(tensors.num_irreps, "0e")]) if tensors else o3.Irreps([])
    return Gate(scalars, [nn.functional.silu], gates, [torch.sigmoid] * len(gates), tensors)


def _radial_mlp(inputs, hidden, outputs):
    return nn.Sequential(
        nn.Linear(inputs, hidden), nn.LayerNorm(hidden), nn.SiLU(),
        nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.SiLU(),
        nn.Linear(hidden, outputs),
    )


class _IrrepLayerNorm(nn.Module):
    """Normalize within each irrep type of a single atom or directed bond."""

    def __init__(self, irreps):
        super().__init__()
        self.irreps = irreps
        self.weight = nn.Parameter(torch.ones(irreps.num_irreps))
        self.bias = nn.Parameter(torch.zeros(irreps.count("0e")))

    def forward(self, x):
        fields = []
        w = b = 0
        for (mul, ir), section in zip(self.irreps, self.irreps.slices()):
            field = x[:, section].reshape(x.size(0), mul, ir.dim)
            if ir.is_scalar() and mul > 1:
                field = field - field.mean(dim=1, keepdim=True)
            power = field.square().mean(dim=(1, 2), keepdim=True)
            eps = 1e-5
            scale = torch.rsqrt(power + eps)
            if not ir.is_scalar():
                # The two node normalizations can amplify a
                # tiny residual by 1/eps per block. Blend the RMS
                # gain toward one only where roundoff can dominate.
                scale = scale + (1. - scale) * torch.exp(-power / eps)
            field = field * scale * self.weight[w:w + mul, None]
            if ir.is_scalar():
                field = field + self.bias[b:b + mul, None]
                b += mul
            fields.append(field.flatten(1))
            w += mul
        return torch.cat(fields, dim=-1)


def _cutoff_softmax(logits, target, num_nodes, cutoff):
    """Normalize exp(logit) * cutoff per destination and head, including empty sets."""
    # Include the envelope in log space to keep each nonempty denominator
    # at least one. Squaring a tiny denominator in double backward can
    # otherwise underflow, even for ordinary float32 distances near cutoff.
    inactive = cutoff == 0
    scores = logits + cutoff.masked_fill(inactive, 1).log()
    # Mask *before* taking the maximum. An excluded neighbor with a very
    # large logit must not cause the active neighbors to underflow.
    maximum = scores.new_full((num_nodes, scores.size(1)), -torch.inf)
    maximum.scatter_reduce_(
        0, target[:, None].expand_as(scores),
        scores.detach().masked_fill(inactive, -torch.inf), reduce="amax",
    )
    numerator = (scores - maximum[target]).masked_fill(inactive, -torch.inf).exp()
    denominator = numerator.new_zeros(maximum.shape).index_add_(0, target, numerator)
    return numerator / denominator.masked_fill(denominator == 0, 1)[target]


class NextHAMTransformerBlock(nn.Module):
    """NextHAM attention with pre-normalization and a gated equivariant FFN.

    Each head carries a full copy of the hidden irreps. The edge states use
    the unnormalized scores. The node states aggregate over incoming edges
    using a separate softmax for every destination and head.
    """

    def __init__(self, irreps_hidden, irreps_sh, num_radial, num_heads=4, radial_hidden=64,
                 edge_chunk_size=None):
        super().__init__()
        hidden = o3.Irreps(irreps_hidden).simplify()
        sh = o3.Irreps(irreps_sh)
        if not hidden.count("0e") or not sh.count("0e"):
            raise ValueError("NextHAM requires 0e in both irreps_hidden and irreps_sh")
        if num_heads < 1 or num_radial < 1 or radial_hidden < 2:
            raise ValueError("Require num_heads >= 1, num_radial >= 1 and radial_hidden >= 2")
        self.configured_chunk_size = edge_chunk_size
        self._grouped_ops = None
        self.configure_execution(edge_chunk_size=edge_chunk_size)
        self.register_load_state_dict_post_hook(self._refresh_grouped)
        self.num_heads = num_heads
        self.irreps_hidden = hidden
        self.norm_node = _IrrepLayerNorm(hidden)
        self.norm_edge = _IrrepLayerNorm(hidden)
        self.source = o3.Linear(hidden, hidden, biases=True)
        self.target = o3.Linear(hidden, hidden)
        self.merge = o3.Linear(hidden * 3, hidden)

        self.message_tp = _depthwise_product(hidden, sh, shared_weights=False)
        self.radial = _radial_mlp(num_radial, radial_hidden, self.message_tp.weight_numel)
        paths = self.message_tp.irreps_out.simplify()
        # NextHAM's score MLP takes one invariant feature set shared across
        # heads, concatenated with the radial basis of the same bond.
        n_scalar = hidden.count("0e")
        self.invariants = o3.Linear(paths, f"{n_scalar}x0e")
        self.score = _radial_mlp(num_radial + n_scalar, radial_hidden, num_heads)

        gate = _gate(hidden)
        self.value_gate = nn.Sequential(o3.Linear(paths, gate.irreps_in), gate)
        self.value_tp = _depthwise_product(gate.irreps_out, sh, shared_weights=True)
        heads = hidden * num_heads
        self.value = o3.Linear(self.value_tp.irreps_out.simplify(), heads)
        self.node_projection = o3.Linear(heads, hidden)
        self.edge_projection = o3.Linear(heads, hidden)

        # The node attribute in NextHAM is a unit 0e scalar. Coupling to it
        # by a fully connected tensor product amounts to an equivariant linear.
        self.norm_ffn = _IrrepLayerNorm(hidden)
        gate = _gate(hidden)
        self.ffn = nn.Sequential(
            o3.Linear(hidden, gate.irreps_in, biases=True), gate,
            o3.Linear(gate.irreps_out, hidden, biases=True),
        )

    @property
    def grouped(self):
        return self._grouped_ops is not None

    def _make_grouped_ops(self):
        from .grouped import GroupedProduct
        from .grouped_linear import GroupedLinear

        # The buffers must also work in training after a switch during inference.
        with torch.inference_mode(False), torch.no_grad():
            return nn.ModuleDict({
                "message_tp": GroupedProduct(self.message_tp),
                "value_tp": GroupedProduct(self.value_tp),
                "invariants": GroupedLinear(self.invariants),
                "value_gate": GroupedLinear(self.value_gate[0]),
                "value": GroupedLinear(self.value),
            }).train(self.training)

    @staticmethod
    def _refresh_grouped(block, incompatible_keys):
        # Loading a checkpoint can replace e3nn's Wigner tensors.
        if block.grouped:
            block._grouped_ops = block._make_grouped_ops()

    def configure_execution(self, *, grouped=False, recompute=True, edge_chunk_size=None):
        """Select edge execution without replacing parameters or changing the checkpoint.

        None processes all edges together. With a chunk size, recompute controls
        whether backward replays each chunk or retains its forward activations.
        The constructor's chunk size remains available as configured_chunk_size.
        """
        if not isinstance(grouped, bool) or not isinstance(recompute, bool):
            raise ValueError("grouped and recompute must be booleans")
        if edge_chunk_size is not None and (type(edge_chunk_size) is not int or edge_chunk_size < 1):
            raise ValueError("edge_chunk_size must be a positive integer or None")
        if grouped and not self.grouped:
            self._grouped_ops = self._make_grouped_ops()
        elif not grouped:
            self._grouped_ops = None
        self.edge_chunk_size = edge_chunk_size
        self.recompute = recompute

    def _scores_values(self, pairs, edge_sh, edge_radial, ops):
        if ops is None:
            messages = self.message_tp(pairs, edge_sh, self.radial(edge_radial))
            logits = self.score(torch.cat((edge_radial, self.invariants(messages)), -1))
            values = self.value(self.value_tp(self.value_gate(messages), edge_sh))
            return logits, values

        messages = ops["message_tp"](pairs, edge_sh, self.radial(edge_radial))
        invariants = ops["invariants"](messages, self.invariants.weight)
        logits = self.score(torch.cat((edge_radial, invariants), -1))
        gated = self.value_gate[1](ops["value_gate"](messages, self.value_gate[0].weight))
        paths = ops["value_tp"](gated, edge_sh, self.value_tp.weight)
        return logits, ops["value"](paths, self.value.weight)

    def _replayable_scores_values(self, *inputs):
        # Use the same TorchScript execution plan in forward and replay.
        # Otherwise JIT profiling of e3nn kernels can change the order of
        # saved tensors between the first few chunks and their backward.
        with torch.jit.optimized_execution(False):
            return self._scores_values(*inputs)

    def forward(self, node_features, edge_features, edge_index, edge_sh, edge_radial, cutoff):
        """Return updated node and edge rows, preserving the input edge order.

        Edge index rows are source then destination. The caller supplies
        spherical harmonics, radial basis and a smooth envelope [E] or [E, 1].
        """
        src, dst = edge_index
        n = node_features.size(0)
        nodes = self.norm_node(node_features)
        edges = self.norm_edge(edge_features)
        pairs = self.merge(torch.cat((self.source(nodes)[src], self.target(nodes)[dst], edges), -1))
        # Capture the selected operations so replay uses the forward's kernels.
        ops = self._grouped_ops
        if self.edge_chunk_size is None:
            logits, values = self._scores_values(pairs, edge_sh, edge_radial, ops)
        else:
            # Chunk only edge-local work. All images competing at a given
            # destination must share the same softmax, even across chunks.
            outputs = []
            for inputs in zip(*(x.split(self.edge_chunk_size) for x in (pairs, edge_sh, edge_radial))):
                if self.recompute and torch.is_grad_enabled():
                    # An early-stop exception inside e3nn's scripted tensor
                    # products is converted to a RuntimeError by TorchScript.
                    with set_checkpoint_early_stop(False):
                        outputs.append(checkpoint(self._replayable_scores_values, *inputs, ops,
                                                  use_reentrant=False))
                else:
                    outputs.append(self._scores_values(*inputs, ops))
            logits, values = (torch.cat(parts) for parts in zip(*outputs))
        values = values.reshape(src.numel(), self.num_heads, self.irreps_hidden.dim)

        # The envelope also gates values since it cancels from a singleton
        # softmax. This makes the last neighbor disappear smoothly.
        envelope = cutoff.reshape(src.numel(), 1)
        weights = _cutoff_softmax(logits, dst, n, envelope)
        values = values * envelope.unsqueeze(-1)
        edges = self.edge_projection((values * logits.unsqueeze(-1)).flatten(1))
        weighted = (values * weights.unsqueeze(-1)).flatten(1)
        aggregate = weighted.new_zeros((n, weighted.size(1))).index_add_(0, dst, weighted)
        nodes = self.norm_ffn(nodes + self.node_projection(aggregate))
        return nodes + self.ffn(nodes), edges
