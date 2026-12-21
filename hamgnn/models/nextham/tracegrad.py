# SPDX-License-Identifier: MIT
# Adapted from DavidYin94/NextHAM, nets/tracegrad.py and nets/nextham.py.
# Copyright (c) 2026 NextHAM
"""An equivariant edge update from the gradient of learned scalar features."""

from typing import Union

import torch
from e3nn import o3
from torch import Tensor, nn


class _LayerNorm(nn.LayerNorm):
    def forward(self, x: Tensor) -> Tensor:
        # The Hessian of the update needs a *third* derivative of the
        # potential. Fused LayerNorm can lose the dependence of its saved
        # statistics on x at this order. Keep both statistics in the graph.
        centered = x - x.mean(dim=-1, keepdim=True)
        variance = centered.square().mean(dim=-1, keepdim=True)
        return centered * torch.rsqrt(variance + self.eps) * self.weight + self.bias


class TraceGrad(nn.Module):
    """Return updated features and the per-edge invariants used to update them.

    The sum of the invariant channels is a scalar potential. Its gradient
    transforms like the input under O(3). Unlike NextHAM's detached norm ratio,
    the rescaling here participates in position and parameter derivatives.
    """

    def __init__(self, irreps_in: Union[str, o3.Irreps], hidden_dim: int = 1024,
                 invariant_dim: int = 256, strength: float = 0.2, eps: float = 1e-5):
        super().__init__()
        self.irreps_in = o3.Irreps(irreps_in)
        if not self.irreps_in.dim or hidden_dim < 1 or invariant_dim < 2:
            raise ValueError("TraceGrad needs input features, hidden_dim >= 1 and invariant_dim >= 2")
        if not 0 < eps < float("inf"):
            raise ValueError("eps must be finite and positive")
        self.strength = strength
        self.eps = eps
        self.fctp = o3.FullyConnectedTensorProduct(
            self.irreps_in, self.irreps_in, f"{hidden_dim}x0e"
        )
        layers = []
        for width in (hidden_dim, invariant_dim, invariant_dim):
            linear = nn.Linear(width, invariant_dim)
            nn.init.zeros_(linear.bias)
            layers.extend([linear, _LayerNorm(invariant_dim, eps=1e-6), nn.SiLU()])
        # A final additive bias drops out of the gradient. It would go unused
        # when training without a separate loss on the invariant channels.
        layers.append(nn.Linear(invariant_dim, invariant_dim, bias=False))
        self.nonlinear_layers = nn.Sequential(*layers)

    def invariants(self, features: Tensor) -> Tensor:
        """Compute only the scalar channels, e.g. for a final trace readout."""
        return self.nonlinear_layers(self.fctp(features, features))

    def _norm(self, x: Tensor) -> Tensor:
        # Smooth |x| at zero to keep second derivatives finite for empty or
        # masked neighborhoods. Compute eps**2 at least in single precision.
        if x.dtype in (torch.float16, torch.bfloat16):
            x = x.float()
        squared = x.square().sum(dim=-1, keepdim=True)
        return squared * torch.rsqrt(squared + self.eps ** 2)

    def forward(self, features: Tensor) -> tuple[Tensor, Tensor]:
        """Apply the residual update along the last (irrep) dimension."""
        build_graph = torch.is_grad_enabled() and not torch.is_inference_mode_enabled()
        # The inner gradient is part of the forward value, even during
        # prediction. Keep the original graph whenever it carries derivatives.
        # Use HamGNN's model precision (32 or 64) even under autocast. Half
        # precision can overflow the inner derivative on zero-valued edges.
        precision = torch.autocast(device_type=features.device.type, enabled=False)
        with torch.inference_mode(False), torch.enable_grad(), precision:
            x = features.clone() if features.is_inference() else features
            x = x.to(dtype=self.fctp.weight.dtype)
            if not x.requires_grad:
                x = x.detach().requires_grad_(True)
            scalars = self.invariants(x)
            update, = torch.autograd.grad(scalars.sum(), x, create_graph=build_graph)
        if not build_graph:
            scalars = scalars.detach()
        scale = self._norm(features) / (self._norm(update) + self.eps)
        result = features + (self.strength * scale * update).to(features.dtype)
        return result, scalars
