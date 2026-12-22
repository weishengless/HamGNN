"""Joint node/edge attention, covariance and smooth neighbor removal."""

import pytest
import torch
from e3nn import o3

from hamgnn.models.nextham.transformer import NextHAMTransformerBlock, _cutoff_softmax


HIDDEN = o3.Irreps("3x0e + 1x0o + 2x1o + 1x1e + 1x2e")
SH = o3.Irreps.spherical_harmonics(2)


@pytest.fixture(scope="module")
def block():
    # Non-divisible multiplicities exercise the use of complete irreps per head.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(31)
        return NextHAMTransformerBlock(HIDDEN, SH, 6, num_heads=2, radial_hidden=8).double()


@pytest.fixture
def graph():
    gen = torch.Generator().manual_seed(67)

    def randn(*shape):
        return torch.randn(*shape, generator=gen, dtype=torch.double)

    # Two images of 1 -> 0 have independent directional and radial features.
    index = torch.tensor([[1, 2, 1, 0, 2], [0, 0, 0, 1, 2]])
    sh = o3.spherical_harmonics(SH, randn(5, 3), normalize=True, normalization="component")
    return (randn(4, HIDDEN.dim), randn(5, HIDDEN.dim), index, sh, randn(5, 6),
            torch.tensor([0.5, 0.8, 0.7, 0.9, 1.0], dtype=torch.double))


def test_tensor_normalization_preserves_small_responses_and_large_signals(block):
    # Row zero probes the Jacobian at the origin. Row one checks that a
    # resolved tensor still gets its original RMS normalization.
    x = torch.zeros(2, HIDDEN.dim, dtype=torch.double)
    x[1] = 2.
    x.requires_grad_()
    tensors = block.norm_node(x)[:, HIDDEN.count("0e"):]
    grad, = torch.autograd.grad(tensors[0].sum(), x)
    torch.testing.assert_close(grad[0, HIDDEN.count("0e"):], torch.ones_like(tensors[0]))
    torch.testing.assert_close(tensors[1], torch.full_like(tensors[1], 2. / (4. + 1e-5)**.5))


def test_multihead_cutoff_softmax():
    logits = torch.tensor([[0., 0.], [0., 1.], [1000., 1000.], [1., 2.]])
    target = torch.tensor([0, 0, 0, 1])
    cutoff = torch.tensor([[1.], [0.5], [0.], [0.]])
    weights = _cutoff_softmax(logits, target, 3, cutoff)
    expected = torch.softmax(logits[:2] + cutoff[:2].log(), dim=0)
    torch.testing.assert_close(weights[:2], expected)
    assert weights[2:].count_nonzero() == 0


def test_float32_hessian_near_last_neighbor_cutoff():
    x = torch.tensor(1e-7, dtype=torch.float32, requires_grad=True)
    cutoff = (x**3 * (10 - 15*x + 6*x**2)).reshape(1, 1)
    alpha = _cutoff_softmax(x.expand(1, 2), torch.tensor([0]), 1, cutoff)
    first, = torch.autograd.grad((alpha * cutoff).sum(), x, create_graph=True)
    second, = torch.autograd.grad(first, x)
    # The singleton's softmax is one in both heads.
    torch.testing.assert_close(second, 120*x*(1 - x)*(1 - 2*x), rtol=1e-5, atol=0)


def test_node_and_edge_covariance(block, graph):
    nodes, edges, index, harmonics, radial, cutoff = graph
    ref_node, ref_edge = block(*graph)
    r = o3.angles_to_matrix(*torch.tensor([0.35, -0.73, 0.61], dtype=torch.double))
    for rotation in (r, -r):
        transform = HIDDEN.D_from_matrix(rotation).T
        actual = block(nodes @ transform, edges @ transform, index,
                       harmonics @ SH.D_from_matrix(rotation).T, radial, cutoff)
        for got, expected in zip(actual, (ref_node, ref_edge)):
            torch.testing.assert_close(got, expected @ transform, rtol=2e-5, atol=2e-5)


def test_permutation_and_direct_edge_updates(block, graph):
    nodes, edges, index, harmonics, radial, cutoff = graph
    ref_node, ref_edge = block(*graph)
    perm = torch.tensor([3, 1, 4, 2, 0])
    new_node, new_edge = block(nodes, edges[perm], index[:, perm], harmonics[perm],
                               radial[perm], cutoff[perm, None])
    torch.testing.assert_close(new_node, ref_node)
    torch.testing.assert_close(new_edge, ref_edge[perm])

    # Other incoming neighbors affect the node softmax, but each direct
    # edge update uses its own pre-softmax scores.
    radial[1] *= -2
    new_node, new_edge = block(*graph)
    assert not torch.allclose(new_edge[1], ref_edge[1])
    assert not torch.allclose(new_node[0], ref_node[0])
    torch.testing.assert_close(new_edge[[0, 2, 3, 4]], ref_edge[[0, 2, 3, 4]])
    torch.testing.assert_close(new_node[1:], ref_node[1:])


def test_gradient_paths(block, graph):
    nodes, edges, _, harmonics, radial, cutoff = graph
    inputs = (nodes, edges, harmonics, radial, cutoff)
    for x in inputs:
        x.requires_grad_()
    out = block(*graph)
    params = tuple(block.parameters())
    gradients = torch.autograd.grad(sum(x.square().sum() for x in out), inputs + params)
    assert all(torch.isfinite(g).all() for g in gradients)
    assert all(g.abs().sum() > 0 for g in gradients[:len(inputs)])


@pytest.mark.parametrize("keep", [0, 2])
def test_cutoff_and_first_two_derivatives(block, graph, keep):
    nodes, edges, index, harmonics, radial, cutoff = graph
    ref_node, ref_edge = block(nodes, edges[:keep], index[:, :keep], harmonics[:keep],
                               radial[:keep], cutoff[:keep])

    def evaluate(x):
        # x decreases to zero at the cutoff. Exercise both a competing edge
        # and an isolated edge, including explicit radial dependence.
        envelope = x**3 * (10 - 15*x + 6*x**2)
        weights = torch.cat((cutoff[:keep], envelope.expand(5 - keep)))
        basis = torch.cat((radial[:keep], radial[keep:] + x))
        return block(nodes, edges, index, harmonics, basis, weights)

    x = torch.tensor(0., requires_grad=True, dtype=torch.double)
    out_node, out_edge = evaluate(x)
    torch.testing.assert_close(out_node, ref_node)
    torch.testing.assert_close(out_edge[:keep], ref_edge)
    assert out_edge[keep:].count_nonzero() == 0
    first, = torch.autograd.grad(out_node.sum() + out_edge.sum(), x, create_graph=True)
    second, = torch.autograd.grad(first, x)
    assert first == 0 and second == 0

    near_node, near_edge = evaluate(x + 1e-4)
    torch.testing.assert_close(near_node, ref_node, rtol=0, atol=1e-8)
    assert near_edge[keep:].abs().max() < 1e-8


def test_chunking_preserves_global_attention_and_gradients(block, graph, monkeypatch):
    # The two images of 1 -> 0 cross a chunk boundary. The final chunk
    # contains a single edge. Gradients must see the full normalization.
    trainable = (graph[0], graph[1], graph[3], graph[4])
    for tensor in trainable:
        tensor.requires_grad_()

    def evaluate():
        nodes, edges = block(*graph)
        loss = nodes.square().sum() + edges.square().sum()
        grads = torch.autograd.grad(loss, trainable + tuple(block.parameters()))
        return nodes, edges, grads

    reference = evaluate()
    monkeypatch.setattr(block, "edge_chunk_size", 2)
    torch.testing.assert_close(evaluate(), reference)
    with torch.inference_mode():
        torch.testing.assert_close(block(*graph), reference[:2])
