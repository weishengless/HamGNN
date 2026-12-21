# SPDX-License-Identifier: GPL-3.0-only
"""Shared projections of NextHAM's sorted tensor-product outputs."""

import torch
from torch import nn


class GroupedLinear(nn.Module):
    """Apply a bias-free e3nn linear with one input path per output.

    All heads for a given irrep use the same input. Project them together so
    backward needs only one transposed copy of that input. The original linear
    still owns the parameters and defines their order and normalization.
    """

    def __init__(self, linear):
        super().__init__()
        inputs, outputs = linear.irreps_in, linear.irreps_out
        if (not linear.shared_weights or linear.weight.ndim != 1 or linear.bias_numel
                or not outputs.dim or any(0 in p.path_shape for p in linear.instructions)
                or sorted(p.i_out for p in linear.instructions) != list(range(len(outputs)))):
            raise ValueError("expected a bias-free shared linear with one input path per output")

        self.num_outputs = len(outputs)
        self.input_sizes = [field.dim for field in inputs]
        self.weight_sizes = []
        paths = [[] for _ in inputs]
        for index, path in enumerate(linear.instructions):
            rows, cols = path.path_shape
            self.weight_sizes.append(rows * cols)
            paths[path.i_in].append((index, path.i_out, cols, path.path_weight))

        self.groups = []
        for i, ((mul, ir), group) in enumerate(zip(inputs, paths)):
            if not group:
                continue
            indices, destinations, widths, scales = zip(*group)
            # Each output has a single path, so e3nn normalizes it by the
            # multiplicity of this input, independent of the output head.
            if len(set(scales)) != 1:
                raise ValueError("expected a common path weight per input")
            self.groups.append((i, mul, ir.dim, indices, destinations, widths, scales[0]))

    def forward(self, x, weight):
        rows = x.size(0)
        # One split also joins the input gradients in a single backward op.
        inputs = x.split(self.input_sizes, dim=1)
        parts = weight.split(self.weight_sizes)
        outputs = [None] * self.num_outputs
        for i, mul, dim, indices, destinations, widths, scale in self.groups:
            # Compact scalar slices too, or a small invariant projection can
            # pin the entire tensor-product output until backward.
            field = inputs[i].reshape(rows, mul, dim).transpose(1, 2).contiguous()
            matrices = [parts[j].view(mul, -1) for j in indices]
            matrix = matrices[0] if len(matrices) == 1 else torch.cat(matrices, dim=1)
            projected = (field.view(-1, mul) @ matrix) * scale
            fields = projected.view(rows, dim, matrix.size(1)).transpose(1, 2).contiguous()
            for dest, value in zip(destinations, fields.split(widths, dim=1)):
                outputs[dest] = value.flatten(1)
        return outputs[0] if self.num_outputs == 1 else torch.cat(outputs, dim=1)
