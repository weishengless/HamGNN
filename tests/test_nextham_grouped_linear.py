# SPDX-License-Identifier: GPL-3.0-only
"""Projection ordering, autograd and activation storage for grouped attention."""

import pytest
import torch
from e3nn import o3

from hamgnn.models.nextham.grouped_linear import GroupedLinear


PATHS = o3.Irreps("11x0e + 7x1o + 9x1e + 5x2e")
HIDDEN = o3.Irreps("4x0e + 3x2e + 2x1o + 1x1e")


@pytest.mark.parametrize("out", [HIDDEN * 4, o3.Irreps("3x0e")])
def test_grouped_projection_order_and_derivatives(out):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(68)
        linear = o3.Linear(PATHS, out).double()
        plan = GroupedLinear(linear)
        x = torch.randn(7, 2 * PATHS.dim, dtype=torch.double)[:, ::2].requires_grad_()
        probe = torch.randn(7, out.dim, dtype=x.dtype)

    def evaluate(y):
        inputs = x, linear.weight
        first = torch.autograd.grad((y.square() * probe).sum(), inputs, create_graph=True)
        second = torch.autograd.grad(sum(t.square().sum() for t in first), inputs)
        return y, first, second

    assert not plan.state_dict() and not list(plan.parameters())
    torch.testing.assert_close(evaluate(plan(x, linear.weight)), evaluate(linear(x)))
    torch.testing.assert_close(plan(x[:0], linear.weight), linear(x[:0]))


def test_grouped_projection_respects_instruction_order_and_live_weights():
    # The order in the weight vector need not match input or output order.
    linear = o3.Linear("3x0e + 2x1o", "2x1o + 1x0e + 3x1o",
                       instructions=[(1, 2), (0, 1), (1, 0)])
    plan = GroupedLinear(linear)
    x = torch.arange(27, dtype=torch.float32).view(3, 9) / 10
    with torch.no_grad():
        linear.weight.copy_(torch.linspace(-1, 1, linear.weight_numel))
    torch.testing.assert_close(plan(x, linear.weight), linear(x))


@pytest.mark.parametrize("out", [HIDDEN * 4, o3.Irreps("3x0e")])
def test_grouped_projection_saves_one_copy_per_used_input(out):
    linear = o3.Linear(PATHS, out)
    plan = GroupedLinear(linear)
    # Only the weight requires a gradient. Count the actual storage kept
    # alive by its backward, including any larger tensors backing views.
    x = torch.randn(37, PATHS.dim)
    saved = {}

    def record(tensor):
        storage = tensor.untyped_storage()
        saved[storage.data_ptr()] = storage.nbytes()
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(record, lambda t: t):
        result = plan(x, linear.weight)
    result.sum().backward()
    width = sum(field.dim for field in PATHS if field.ir in out)
    assert sum(saved.values()) == x.size(0) * width * x.element_size()


def test_grouped_projection_rejects_bias_and_multiple_inputs_per_output():
    with pytest.raises(ValueError, match="bias-free"):
        GroupedLinear(o3.Linear(PATHS, HIDDEN, biases=True))
    with pytest.raises(ValueError, match="one input path"):
        GroupedLinear(o3.Linear("1x0e + 2x0e", "1x0e"))
