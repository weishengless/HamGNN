# SPDX-License-Identifier: GPL-3.0-only
"""Regression tests for differentiable graph envelopes and radial messages."""
from copy import deepcopy
from math import comb

import pytest
import torch
from easydict import EasyDict
from torch_geometric.data import Data

from hamgnn.config.config_parsing import config_default_representation_nets
from hamgnn.models.continuous_collinear import prepare_graphs
from hamgnn.models.hamgnn_conv import HamGNNConvE3
from hamgnn.utils.basis_functions import (
    BernsteinRadialBasisFunctions, ExponentialBernsteinRadialBasisFunctions,
    ExponentialGaussianRadialBasisFunctions,
)


RADIAL_BASES = {
    "bernstein": BernsteinRadialBasisFunctions,
    "exp-bernstein": ExponentialBernsteinRadialBasisFunctions,
    "exp-gaussian": ExponentialGaussianRadialBasisFunctions,
}


def _model(rbf="bessel", checkpoint=False):
    config = EasyDict(deepcopy(config_default_representation_nets))
    config.HamGNN_pre.update(
        cutoff=4., num_types=10, num_layers=2, num_radial=5, radial_MLP=[8],
        irreps_node_features="4x0e+2x1o+2x2e", irreps_edge_sh="0e+1o+2e",
        rbf_func=rbf, use_gradient_checkpointing=checkpoint,
    )
    return HamGNNConvE3(config)


def _graph(distance):
    return Data(
        z=torch.tensor([6, 8, 1]),
        pos=torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., distance, 0.]]),
        node_counts=torch.tensor([3]), batch=torch.zeros(3, dtype=torch.long),
        edge_index=torch.tensor([[0, 1, 0, 2], [1, 0, 2, 0]]),
        inv_edge_idx=torch.tensor([1, 0, 3, 2]),
        cell_shift=torch.zeros(4, 3, dtype=torch.long), nbr_shift=torch.zeros(4, 3),
    )


def test_checkpoint_matches_plain_backward_for_shared_envelope():
    torch.manual_seed(19)
    model = _model(checkpoint=True)

    def run(checkpoint):
        # The same layers and weights are used in both passes. Only the
        # envelope depends on radii, and its graph is shared by both layers.
        model.use_gradient_checkpointing = checkpoint
        model.zero_grad(set_to_none=True)
        radii = torch.full((3,), 1.5, requires_grad=True)
        data = _graph(2.5)
        data.pos.requires_grad_()
        graphs = prepare_graphs(data, torch.arange(4), radii, 4., 1.,
                                single_graph=True)
        features = model(graphs.environment)
        loss = features["node_attr"].square().sum() + features["edge_attr"].square().sum()
        loss.backward()
        assert torch.isfinite(radii.grad).all() and radii.grad[2].abs() > 0
        assert torch.isfinite(data.pos.grad).all() and data.pos.grad.abs().sum() > 0
        grads = {name: p.grad.clone() for name, p in model.named_parameters()
                 if p.grad is not None}
        assert grads and all(torch.isfinite(g).all() for g in grads.values())
        return loss.detach(), radii.grad, data.pos.grad, grads

    # Checkpoint the first pass too, before TorchScript has warmed up.
    cold = run(True)
    plain = run(False)
    torch.testing.assert_close(cold, plain)
    torch.testing.assert_close(run(True), plain)


def test_checkpoint_supports_double_backward_and_repeated_gradients():
    torch.manual_seed(19)
    model = _model(checkpoint=True)

    def derivatives(checkpoint):
        model.use_gradient_checkpointing = checkpoint
        data = _graph(2.5)
        inputs = (data.pos.requires_grad_(), torch.full((3,), 1.5, requires_grad=True))
        graphs = prepare_graphs(data, torch.arange(4), inputs[1], 4., 1., single_graph=True)
        features = model(graphs.environment)
        loss = sum(x.square().sum() for x in features.values())
        first = torch.autograd.grad(loss, inputs, create_graph=True)
        penalty = sum(x.square().sum() for x in first)
        second = torch.autograd.grad(penalty, inputs, retain_graph=True)
        torch.testing.assert_close(torch.autograd.grad(loss, inputs), first)
        assert all(torch.isfinite(x).all() for x in second)
        return second

    torch.testing.assert_close(derivatives(True), derivatives(False))


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("rbf", RADIAL_BASES)
def test_integer_distances_preserve_fractional_radial_values(dtype, rbf):
    basis = RADIAL_BASES[rbf](7, 4.).to(dtype)
    distances = torch.tensor([[1], [2]])
    actual = basis(distances)
    expected = basis(distances.to(dtype))
    assert actual.dtype == dtype and actual.abs().sum() > 0
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(basis(distances.flatten().int()), expected)
    if rbf.startswith("exp-"):
        grad, = torch.autograd.grad(actual[:, 0].sum(), basis._alpha)
        reference, = torch.autograd.grad(expected[:, 0].sum(), basis._alpha)
        assert torch.isfinite(grad) and grad.abs() > 0
        torch.testing.assert_close(grad, reference)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("rbf", RADIAL_BASES)
def test_radial_shape_support_and_derivatives(dtype, rbf):
    # Unequal counts catch accidental elementwise pairing of edges and channels.
    basis = RADIAL_BASES[rbf](7, 4.)
    r = torch.tensor([0., .5, 1.75, 3.5, 4., 4.25], dtype=dtype, requires_grad=True)
    out = basis(r)
    assert out.shape == (6, 7) and out.dtype == dtype
    empty = torch.empty(0, dtype=dtype, requires_grad=True)
    empty_out = basis(empty)
    assert empty_out.shape == (0, 7) and empty_out.dtype == dtype
    assert torch.autograd.grad(empty_out.sum(), empty)[0].numel() == 0
    torch.testing.assert_close(basis(r[:, None]), out)
    scaled = r[:4].detach() / 4.
    x = scaled
    if rbf.startswith("exp-"):
        alpha = torch.nn.functional.softplus(basis._alpha.detach()).to(r)
        x = torch.exp(-alpha * r[:4].detach())
        alpha_grad, = torch.autograd.grad(out[:, 0].sum(), basis._alpha, retain_graph=True)
        assert torch.isfinite(alpha_grad) and alpha_grad.abs() > 0
    if rbf == "exp-gaussian":
        centers = torch.linspace(1., 0., 7, dtype=dtype)
        expected = torch.exp(-7 * (x[:, None] - centers).square())
    else:
        expected = torch.stack([comb(6, v) * x**(6-v) * (1-x)**v for v in range(7)], dim=1)
    expected *= torch.exp(-scaled.square() / (1-scaled.square()))[:, None]
    torch.testing.assert_close(out[:4], expected)
    first, = torch.autograd.grad(out.sum(), r, create_graph=True)
    second, = torch.autograd.grad(first.sum(), r)
    for value in (out, first, second):
        assert torch.isfinite(value).all()
        assert torch.count_nonzero(value[4:]) == 0
    assert first[2].abs() > 0


@pytest.mark.parametrize("distance", [4., 4.25])
@pytest.mark.parametrize("rbf", RADIAL_BASES)
def test_inactive_message_matches_removing_edge(distance, rbf):
    torch.manual_seed(19)
    model = _model(rbf)
    graph = _graph(distance)
    graph.pos.requires_grad_()
    graphs = prepare_graphs(graph, torch.arange(2), torch.full((3,), 1.5), 4., 1.)
    full = model(graphs.environment)
    trimmed = model(graphs.output)
    torch.testing.assert_close(full["node_attr"], trimmed["node_attr"])
    torch.testing.assert_close(full["edge_attr"][graphs.rows], trimmed["edge_attr"])
    grad, = torch.autograd.grad(full["node_attr"].square().sum(), graph.pos)
    assert torch.isfinite(grad).all()
    assert torch.count_nonzero(grad[2]) == 0
