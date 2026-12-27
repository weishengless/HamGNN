# SPDX-License-Identifier: GPL-3.0-only
"""Runtime alternatives for NextHAM's edge-local attention work."""
from copy import deepcopy

import pytest
import torch
from e3nn import o3

from hamgnn.models.nextham import grouped, transformer


HIDDEN = o3.Irreps("3x0e + 1x0o + 2x1o + 1x1e + 2x2e")
SH = o3.Irreps.spherical_harmonics(2)


@pytest.fixture(scope="module")
def prototype():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        return transformer.NextHAMTransformerBlock(
            HIDDEN, SH, 4, num_heads=2, radial_hidden=8, edge_chunk_size=3,
        ).double()


@pytest.fixture
def block(prototype):
    return deepcopy(prototype)


@pytest.fixture
def graph():
    rng = torch.Generator().manual_seed(29)

    def sample(width, rows=5):
        return torch.randn(rows, width, generator=rng, dtype=torch.double, requires_grad=True)

    # Two images of 1 -> 0 compete across chunks. The last edge is inactive.
    index = torch.tensor([[1, 2, 1, 0, 3], [0, 1, 0, 0, 2]])
    cutoff = torch.tensor([.8, .7, .3, 1., 0.], dtype=torch.double, requires_grad=True)
    return sample(HIDDEN.dim, 4), sample(HIDDEN.dim), index, sample(SH.dim), sample(4), cutoff


def gradients(block, graph, outputs):
    inputs = tuple(t for t in graph if t.requires_grad) + tuple(block.parameters())
    return torch.autograd.grad(outputs[0].sin().sum() + outputs[1].square().sum(), inputs)


@pytest.mark.parametrize("use_grouped", [False, True])
@pytest.mark.parametrize("size,recompute", [(None, True), (2, False), (2, True)])
def test_execution_outputs_gradients_and_replay(block, graph, use_grouped, size, recompute):
    block.configure_execution()
    reference = block(*graph)
    expected = gradients(block, graph, reference)

    block.configure_execution(grouped=use_grouped, edge_chunk_size=size, recompute=recompute)
    seen = []
    block.radial.register_forward_pre_hook(lambda _, args: seen.append(len(args[0])))
    outputs = block(*graph)
    chunks = [2, 2, 1] if size else [5]
    assert seen == chunks
    torch.testing.assert_close(outputs, reference)

    # A later forward may use a different execution mode before backward.
    block.configure_execution()
    actual = gradients(block, graph, outputs)
    torch.testing.assert_close(actual, expected)
    assert sorted(seen[len(chunks):]) == (sorted(chunks) if size and recompute else [])


def test_execution_checkpoint_and_optimizer_compatibility(block, graph):
    native = deepcopy(block)
    assert not block.grouped and block.recompute and block.edge_chunk_size == 3
    assert not any(isinstance(m, grouped.GroupedProduct) for m in block.modules())
    optimizer = torch.optim.Adam(block.parameters())
    parameters = {k: id(v) for k, v in block.named_parameters(remove_duplicate=False)}
    block.configure_execution(grouped=True)
    assert block.grouped and block.edge_chunk_size is None
    assert {k: id(v) for k, v in block.named_parameters(remove_duplicate=False)} == parameters
    assert block.state_dict().keys() == native.state_dict().keys()
    # A checkpoint may contain Wigner coefficients rounded at a different
    # precision. Derived buffers must be refreshed after loading them.
    native.message_tp.half().double()
    block.load_state_dict(native.state_dict(), strict=True)
    with torch.no_grad():
        torch.testing.assert_close(block(*graph), native(*graph))
    before = native.value_tp.weight.detach().clone()
    sum(t.square().sum() for t in block(*graph)).backward()
    optimizer.step()
    assert not torch.equal(block.value_tp.weight, before)
    native.load_state_dict(block.state_dict(), strict=True)
    with torch.no_grad():
        torch.testing.assert_close(block(*graph), native(*graph))
        block.configure_execution(edge_chunk_size=block.configured_chunk_size)
        assert not block.grouped and block.edge_chunk_size == 3
        torch.testing.assert_close(block(*graph), native(*graph), rtol=0, atol=0)


def test_inference_skips_replay_and_can_resume_training(block, graph, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("inference must not checkpoint activations")

    block.eval()
    with monkeypatch.context() as patch, torch.inference_mode():
        patch.setattr(transformer, "checkpoint", unexpected)
        expected = block(*graph)
        block.configure_execution(grouped=True, edge_chunk_size=2)
        actual = block(*graph)
        assert not any(t.requires_grad for t in actual)
        torch.testing.assert_close(actual, expected)
    block.train()
    assert all(g.isfinite().all() for g in gradients(block, graph, block(*graph)))


def test_failed_configuration_preserves_execution(block, monkeypatch):
    for kwargs in (dict(grouped=1), dict(recompute="false"), dict(edge_chunk_size=True),
                   dict(edge_chunk_size=0), dict(edge_chunk_size=1.5)):
        with pytest.raises(ValueError):
            block.configure_execution(**kwargs)

    original = grouped.GroupedProduct

    def fail_second(tp):
        if tp is block.value_tp:
            raise ValueError("unsupported value product")
        return original(tp)

    monkeypatch.setattr(grouped, "GroupedProduct", fail_second)
    with pytest.raises(ValueError, match="unsupported value product"):
        block.configure_execution(grouped=True, recompute=False, edge_chunk_size=1)
    assert not block.grouped and block.recompute and block.edge_chunk_size == 3
