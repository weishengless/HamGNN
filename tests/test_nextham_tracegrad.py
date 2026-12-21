"""TraceGrad regressions for O(3), potential derivatives and inference."""

import pytest
import torch

from hamgnn.models.nextham.tracegrad import TraceGrad


@pytest.fixture(scope="module")
def layer():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(5)
        return TraceGrad("2x0e + 2x1o + 1x1e + 1x2e", hidden_dim=8, invariant_dim=6).double()


@pytest.fixture
def features(layer):
    generator = torch.Generator().manual_seed(42)
    return torch.randn(4, layer.irreps_in.dim, dtype=torch.double, generator=generator)


def test_next_ham_update_and_trainable_parameters(layer, features):
    # NextHAM normalizes the gradient of the SUM of the scalar channels.
    x = features.clone().requires_grad_()
    z = layer.invariants(x)
    gradient, = torch.autograd.grad(z.sum(), x)
    scale = x.norm(dim=-1, keepdim=True) / (gradient.norm(dim=-1, keepdim=True) + 1e-5)
    updated, scalars = layer(features)
    assert not features.requires_grad
    assert scalars.shape == (len(x), 6)
    torch.testing.assert_close(scalars, z)
    torch.testing.assert_close(updated, x + 0.2 * scale * gradient)

    # There need not be an auxiliary trace loss in a Hamiltonian-only run.
    gradients = torch.autograd.grad(updated.sum(), tuple(layer.parameters()))
    for grad in gradients:
        assert torch.isfinite(grad).all() and grad.abs().sum() > 0


@pytest.mark.parametrize("sign", [1, -1])
def test_scalar_invariance_and_update_equivariance(layer, features, sign):
    rotation = features.new_tensor([[0.6, -0.8, 0], [0, 0, -1], [0.8, 0.6, 0]])
    transform = layer.irreps_in.D_from_matrix(sign * rotation)
    updated, scalars = layer(features)
    rotated, invariants = layer(features @ transform.T)
    torch.testing.assert_close(invariants, scalars)
    torch.testing.assert_close(rotated, updated @ transform.T)


def test_derivatives_match_finite_differences_through_upstream_features(layer, features):
    x = features[:2].requires_grad_()

    def update(value):
        return layer(value.sin())[0]

    assert torch.autograd.gradcheck(update, x, fast_mode=True)
    assert torch.autograd.gradgradcheck(update, x, grad_outputs=torch.cos(x.detach()), fast_mode=True)


@pytest.mark.parametrize("mode", [torch.no_grad, torch.inference_mode])
def test_prediction_preserves_values_without_gradients(layer, features, mode):
    expected = layer(features)
    with mode():
        # Construct inside the context, as Lightning does during prediction.
        x = features.clone()
        result = layer(x)
        assert not torch.is_grad_enabled() and not x.requires_grad
    for actual, reference in zip(result, expected):
        assert not actual.requires_grad
        torch.testing.assert_close(actual, reference)


@pytest.mark.parametrize("count", [0, 3])
def test_empty_and_zero_edges(layer, count):
    x = torch.zeros(count, layer.irreps_in.dim, dtype=torch.double, requires_grad=True)
    updated, scalars = layer(x)
    assert scalars.shape == (count, 6)
    torch.testing.assert_close(updated, x)
    first, = torch.autograd.grad(updated.sum(), x, create_graph=True)
    second, = torch.autograd.grad(first.sum(), x)
    torch.testing.assert_close(first, torch.ones_like(x))
    torch.testing.assert_close(second, torch.zeros_like(x))


def test_float_model_uses_full_precision_for_inner_gradient():
    # A masked edge can be exactly zero. The three normalizations amplify
    # intermediate derivatives beyond the FP16 range at this point.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(5)
        layer = TraceGrad("2x0e + 1x1o", hidden_dim=8, invariant_dim=6).float()
    x = torch.zeros(2, 5, dtype=torch.float16, requires_grad=True)
    with torch.autocast("cpu", dtype=torch.float16):
        updated, scalars = layer(x)
    torch.testing.assert_close(updated, x)
    assert scalars.dtype == torch.float32
    first, = torch.autograd.grad(updated.sum(), x, create_graph=True)
    second, = torch.autograd.grad(first.sum(), x)
    assert torch.isfinite(first).all() and torch.isfinite(second).all()
