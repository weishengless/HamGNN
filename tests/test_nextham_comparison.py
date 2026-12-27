# SPDX-License-Identifier: GPL-3.0-only
"""Step diagnostics on a tiny representation and readout."""
import math

import pytest
import torch
from torch import nn

from hamgnn.models.nextham.comparison import (
    compare_gradients, compare_updates, gradient_alignment,
    gradient_snapshot, parameter_snapshot,
)


def test_snapshots_and_group_relative_errors():
    rep = nn.Module()
    rep.encoder = nn.Linear(1, 1)
    rep.encoder.bias.requires_grad_(False)
    rep.blocks = nn.ModuleList([nn.Linear(1, 1, bias=False)])
    rep.trace_layers = nn.ModuleList([nn.Linear(1, 1, bias=False)])
    head = nn.Linear(1, 1)
    model = nn.ModuleList([rep, head])
    (3 * rep.encoder.weight + 4 * rep.blocks[0].weight
     + 12 * rep.trace_layers[0].weight + head.weight).sum().backward()
    before, native = parameter_snapshot(model), gradient_snapshot(model)
    assert before.keys() == native.keys() == {
        "0.encoder.weight", "0.blocks.0.weight", "0.trace_layers.0.weight", "1.weight", "1.bias"
    }
    assert native["1.bias"] is None
    for values in (before, native):
        assert all(t.device.type == "cpu" and not t.requires_grad
                   for t in values.values() if t is not None)

    rep.encoder.weight.grad.mul_(2)
    rep.blocks[0].weight.grad.sub_(1)
    rep.trace_layers[0].weight.grad.mul_(.5)
    head.weight.grad.neg_()
    candidate = gradient_snapshot(model)
    assert compare_gradients(native, candidate) == pytest.approx(
        dict(encoder=1., attention=.25, trace=.5, head=2., all=math.sqrt(50 / 170)))
    with torch.no_grad():
        head.weight.add_(1.)
    assert before["1.weight"].item() != head.weight.item()
    candidate["1.bias"] = torch.zeros(1)
    with pytest.raises(ValueError, match="1.bias"):
        compare_gradients(native, candidate)


def test_update_uses_native_delta_and_fp64_reductions():
    start = {"x": torch.tensor([100., -100.]), "y": torch.tensor(1.)}
    native = {"x": torch.tensor([103., -96.]), "y": torch.tensor(1.)}
    candidate = {"y": torch.tensor(3.), "x": native["x"]}
    assert compare_updates(start, native, candidate) == pytest.approx(2 / 5)
    large = {"1.weight": torch.tensor([1e30])}
    assert compare_gradients(large, {"1.weight": large["1.weight"] * 2})["all"] == 1.
    with pytest.raises(ValueError, match="zero reference"):
        compare_gradients({"1.weight": torch.zeros(1)}, large)
    assert compare_updates(start, start, start) == 0.
    with pytest.raises(ValueError, match="zero reference"):
        compare_updates(start, start, candidate)
    with pytest.raises(ValueError, match="missing parameter"):
        compare_updates(start, native, dict(candidate, x=None))


def test_alignment_includes_parameters_used_by_only_one_loss():
    matrix = {"x": torch.tensor([3.]), "y": torch.tensor([4.]), "z": None}
    aux = {"x": torch.tensor([-6.]), "y": None, "z": torch.tensor([8.])}
    assert gradient_alignment(matrix, aux) == pytest.approx(
        dict(matrix_norm=5., auxiliary_norm=10., cosine=-18 / 50, ratio=2.))
    unused = dict.fromkeys(matrix)
    assert gradient_alignment(unused, aux) == dict(
        matrix_norm=0., auxiliary_norm=10., cosine=None, ratio=None)
    assert gradient_alignment(matrix, unused) == dict(
        matrix_norm=5., auxiliary_norm=0., cosine=None, ratio=0.)


@pytest.mark.parametrize("bad,reason", [
    ({}, "keys"), ({"1.bias": torch.zeros(1)}, "keys"),
    ({"1.weight": torch.zeros(1, 1)}, "shape"),
    ({"1.weight": torch.tensor([math.nan])}, "finite"),
    ({"1.weight": torch.tensor([math.inf])}, "finite"),
])
def test_invalid_snapshots_fail_in_all_diagnostics(bad, reason):
    valid = {"1.weight": torch.ones(1)}
    for fn, args in [(compare_gradients, (valid, bad)), (compare_updates, (valid, bad, valid)),
                     (gradient_alignment, (bad, valid))]:
        with pytest.raises(ValueError, match=reason):
            fn(*args)
