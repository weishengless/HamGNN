# SPDX-License-Identifier: GPL-3.0-only
"""Compare grouped spherical contractions directly with e3nn."""
import pytest
import torch
from e3nn import o3

from hamgnn.models.nextham.grouped import GroupedProduct
from hamgnn.models.nextham.transformer import _depthwise_product


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_grouped_values_and_gradients(shared, dtype):
    hidden = o3.Irreps("3x0e + 1x0o + 2x1o + 1x1e + 2x2e + 1x3o + 1x6e")
    harmonics = o3.Irreps.spherical_harmonics(5)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(41)
        tp = _depthwise_product(hidden, harmonics, shared_weights=shared)
    grouped = GroupedProduct(tp).to(dtype=dtype)
    tp.to(dtype=dtype)
    assert not grouped.state_dict() and not list(grouped.parameters())

    generator = torch.Generator().manual_seed(96)

    def randn(*shape):
        return torch.randn(*shape, dtype=dtype, generator=generator)

    def evaluate(product):
        sh = o3.spherical_harmonics(harmonics, pos, normalize=True, normalization="component")
        y = product(x, sh, weights)
        gradients = torch.autograd.grad(y, (x, pos, weights), probe, create_graph=True)
        # Exercise double backward through the angular features.
        second, = torch.autograd.grad(gradients[1].sum(), pos)
        return y, gradients, second

    tol = 3e-5 if dtype == torch.float32 else 1e-11
    for rows in (4, 0):
        x = randn(rows, hidden.dim).requires_grad_()
        pos = randn(rows, 3).requires_grad_()
        weights = tp.weight if shared else randn(rows, tp.weight_numel).requires_grad_()
        probe = randn(rows, tp.irreps_out.dim)
        torch.testing.assert_close(evaluate(grouped), evaluate(tp), rtol=tol, atol=tol)


def test_custom_normalization_and_interleaved_paths():
    # Input groups, weight order and output order are all different.
    tp = o3.TensorProduct(
        "2x0e + 3x1o", "1x0e + 1x1o", "3x0e + 2x1o + 3x1e",
        [(1, 1, 2, "uvu", True, .3), (0, 1, 1, "uvu", True, 1.7),
         (1, 1, 0, "uvu", True, .8)],
        irrep_normalization="norm", path_normalization="path", in2_var=[1., .6],
        shared_weights=False,
    ).double()
    grouped = GroupedProduct(tp)
    generator = torch.Generator().manual_seed(37)
    inputs = [torch.randn(3, dim, dtype=torch.double, generator=generator)
              for dim in (tp.irreps_in1.dim, tp.irreps_in2.dim, tp.weight_numel)]
    torch.testing.assert_close(grouped(*inputs), tp(*inputs), atol=1e-12, rtol=1e-12)


def test_reject_non_depthwise_layout():
    tp = _depthwise_product(o3.Irreps("2x0e"), o3.Irreps("2x0e"), shared_weights=False)
    with pytest.raises(ValueError, match="one copy per harmonic"):
        GroupedProduct(tp)
