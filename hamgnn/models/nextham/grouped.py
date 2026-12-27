# SPDX-License-Identifier: GPL-3.0-only
"""Grouped contractions for NextHAM's depthwise spherical tensor products."""
from math import sqrt

import torch
from e3nn import o3
from torch import nn


class GroupedProduct(nn.Module):
    """Pack a depthwise e3nn product into one matrix per input irrep.

    Each weighted uvu path has its own output and one copy of its harmonic.
    The original product owns the weights and checkpoint state. This module
    holds only derived buffers and accepts either [E, W] or [W] weights.
    """

    def __init__(self, tp):
        super().__init__()
        fields, harmonics, outputs = tp.irreps_in1, tp.irreps_in2, tp.irreps_out
        if (any(m != 1 for m, _ in harmonics)
                or any(p.connection_mode != "uvu" or not p.has_weight for p in tp.instructions)
                or sorted(p.i_out for p in tp.instructions) != list(range(len(outputs)))):
            raise ValueError("expected one weighted uvu path per output and one copy per harmonic")

        paths = [[] for _ in fields]
        weight_start = 0
        for path in tp.instructions:
            paths[path.i_in1].append((path, weight_start))
            weight_start += fields[path.i_in1].mul

        # e3nn may have been built in float32 and subsequently cast to double.
        # Prefer its actual Wigner tensors over recomputing in another precision.
        stored = {name.split(".")[-1]: buf for name, buf in tp.named_buffers()}
        sh_slices = harmonics.slices()
        out_slices = outputs.slices()
        order = torch.empty(outputs.dim, dtype=torch.long)
        weight_index = torch.empty_like(order)
        scales = [0.] * tp.weight_numel
        self.input_sizes = [item.dim for item in fields]
        self.groups = []
        offset = 0
        for i, ((mul, field), group) in enumerate(zip(fields, paths)):
            if not group or not mul:
                continue
            width = sum(outputs[p.i_out].ir.dim for p, _ in group)
            matrix = tp.weight.new_zeros(field.dim, harmonics.dim, width)
            # Products are packed [copy, path component], but e3nn emits
            # [sorted output path, copy, component].
            indices = torch.arange(offset, offset + mul * width).view(mul, width)
            column = 0
            for path, start in group:
                harmonic = harmonics[path.i_in2].ir
                out = outputs[path.i_out].ir
                cols = slice(column, column + out.dim)
                scale = path.path_weight
                cg = stored.get(f"_w3j_{field.l}_{harmonic.l}_{out.l}")
                if cg is None and 0 in (field.l, harmonic.l, out.l):
                    # e3nn specializes scalar products and dot products with
                    # an identity contraction and a scalar normalization.
                    dim = max(field.dim, harmonic.dim)
                    cg = torch.eye(dim, dtype=matrix.dtype, device=matrix.device)
                    cg = cg.view(field.dim, harmonic.dim, out.dim)
                    scale /= sqrt(dim)
                elif cg is None:
                    cg = o3.wigner_3j(field.l, harmonic.l, out.l,
                                      dtype=matrix.dtype, device=matrix.device)
                matrix[:, sh_slices[path.i_in2], cols] = cg
                dest = out_slices[path.i_out]
                order[dest] = indices[:, cols].flatten()
                weight_index[dest] = torch.arange(start, start + mul).repeat_interleave(out.dim)
                scales[start:start + mul] = [scale] * mul
                column += out.dim
            name = f"cg_{i}"
            self.register_buffer(name, matrix.flatten(0, 1), persistent=False)
            self.groups.append((i, mul, name))
            offset += mul * width

        self.register_buffer("order", order.to(tp.weight.device), persistent=False)
        self.register_buffer("weight_index", weight_index.to(tp.weight.device), persistent=False)
        self._scales = tuple(scales)
        self.register_buffer("scale", tp.weight.new_tensor(scales), persistent=False)

    def _apply(self, fn, **kwargs):
        # e3nn path weights are Python floats, even when constructed in
        # float32. Preserve their precision when the parent calls .double().
        super()._apply(fn, **kwargs)
        self.scale = self.scale.new_tensor(self._scales)
        return self

    def _contract(self, x, sh):
        # Split once so backward joins the input gradients in one operation.
        fields = x.unsqueeze(-1).split(self.input_sizes, dim=1)
        harmonics = sh.unsqueeze(1)
        products = []
        for i, mul, name in self.groups:
            matrix = getattr(self, name)
            # A batched rank-one product also lets backward contract the
            # derivatives directly, without materializing a multiply and sum.
            outer = torch.bmm(fields[i], harmonics)
            result = outer.reshape(-1, matrix.size(0)) @ matrix
            products.append(result.reshape(x.size(0), mul * matrix.size(1)))
        return torch.cat(products, dim=1)

    def forward(self, x, sh, weights):
        values = self._contract(x, sh).index_select(1, self.order)
        factors = (weights * self.scale).index_select(-1, self.weight_index)
        if not torch.is_grad_enabled() and values.dtype == factors.dtype:
            return values.mul_(factors)
        return values * factors
