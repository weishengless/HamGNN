# SPDX-License-Identifier: GPL-3.0-only
"""Compare the optional orbital maps with the original OpenMX readout."""
import pytest
import torch
from torch_geometric.data import Data

from hamgnn.models.continuous_collinear import (
    collinear_blocks, configure_orbital_maps, prepare_graphs,
)
from hamgnn.models.hamgnn_output import HamGNNPlusPlusOut
from hamgnn.models.nextham.encoder import OpenMXH0Encoder


@pytest.fixture(scope="module", params=[13, 14, 19, 26])
def head(request):
    threads = torch.get_num_threads()
    request.addfinalizer(lambda: torch.set_num_threads(threads))
    torch.set_num_threads(1)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(51)
        nao = request.param
        channels = OpenMXH0Encoder("0e", nao_max=nao).irreps_in
        return HamGNNPlusPlusOut(
            channels, channels, nao_max=nao, ham_only=True, soc_switch=False,
            spin_constrained=True, collinear_spin=True, calculate_sparsity=False,
        ).eval()


def _graph(nao, dtype):
    # Two images of the H-heavy bond, one on the taper. Include a bond
    # between fully occupied bases and leave two environment edges unused.
    full = {13: 6, 14: 11, 19: 42, 26: 53}[nao]
    shifts = torch.zeros(8, 3, dtype=torch.long)
    shifts[2, 0], shifts[3, 0] = -1, 1
    data = Data(
        z=torch.tensor([1, full, full]), node_counts=torch.tensor([3]),
        pos=torch.tensor([[0., 0., 0.], [1.5, 0., 0.], [1.5, 1.5, 0.]],
                         dtype=dtype, requires_grad=True),
        edge_index=torch.tensor([[0, 1, 0, 1, 1, 2, 0, 2], [1, 0, 1, 0, 2, 1, 2, 0]]),
        inv_edge_idx=torch.arange(8) ^ 1, cell_shift=shifts, nbr_shift=4 * shifts.to(dtype),
    )
    return prepare_graphs(data, torch.tensor([3, 4, 0, 2, 1, 5]),
                          torch.full((3,), 1.5, dtype=dtype), 4., 1.)


@pytest.mark.parametrize("dtype,mode", [(torch.float32, "cell"), (torch.float64, "periodic")])
def test_readout_and_gradients(head, dtype, mode):
    d = head.nao_max
    head.to(dtype)
    graph = _graph(d, dtype)
    rng = torch.Generator().manual_seed(71)
    features = {name: torch.randn(n, d*d, dtype=dtype, generator=rng, requires_grad=True)
                for name, n in (("node_attr", 3), ("edge_attr", 8))}
    spin = torch.tensor([.3, -.4, .7], dtype=dtype, requires_grad=True)
    inputs = (*features.values(), graph.output.pos, spin, *head.parameters())
    probe = torch.randn(9, 2, d*d, dtype=dtype, generator=rng) / d

    def evaluate():
        h = collinear_blocks(head, graph, features, spin, exchange_mode=mode)
        grads = torch.autograd.grad(h, inputs, grad_outputs=probe)
        return h.detach(), grads

    assert not hasattr(head, "_orbital_maps")
    expected = evaluate()
    state = {name: x.clone() for name, x in head.state_dict().items()}
    # Configure once in single precision, including for the double test.
    # Inference setup must not prevent a later training backward.
    head.float()
    with torch.inference_mode():
        configure_orbital_maps(head)
    head.to(dtype)
    actual = evaluate()
    tol = 1e-11 if dtype == torch.float64 else 1e-5
    torch.testing.assert_close(actual, expected, atol=tol, rtol=tol)
    blocks = actual[0].unflatten(-1, (d, d))
    padding = sorted(set(range(d)) - set(head.basis_def[1]))
    assert blocks[0, :, padding].count_nonzero() == 0
    assert blocks[3, :, :, padding].count_nonzero() == 0
    assert blocks[4, :, -1].count_nonzero() > 0
    assert actual[1][1][-2:].count_nonzero() == 0
    assert all(x.abs().sum() > 0 for x in actual[1][:4])
    assert not list(head._orbital_maps.parameters())
    assert head._orbital_maps.transform.dtype == dtype
    assert head._orbital_maps.j_channel.dtype == torch.long
    torch.testing.assert_close(head.state_dict(), state, rtol=0, atol=0)
    configure_orbital_maps(head, enabled=False)
    assert not hasattr(head, "_orbital_maps")


def test_reload_and_empty_rows(head):
    head.double()
    state = {key: x.clone() for key, x in head.state_dict().items()}
    configure_orbital_maps(head)
    maps = head._orbital_maps
    # A checkpoint can replace the underlying CG buffers after configuration.
    key = "cg_calculator.cg_0_0_0"
    head.load_state_dict({**state, key: 2 * state[key]}, strict=True)
    maps.prepare(head)
    d = head.nao_max
    for count in (0, 4):
        x = torch.randn(count, d*d, dtype=torch.float64)
        y = torch.randn(count, head.num_blocks, dtype=torch.float64)
        parts = x.split(head.hamiltonian_irreps_dimensions.tolist(), dim=-1)
        expected = head.reorder_matrix(head.merge_tensor_components(parts))
        torch.testing.assert_close(maps.matrix(x), expected, rtol=1e-12, atol=1e-12)
        torch.testing.assert_close(maps.coupling(y), head.construct_j_coupling_matrix(y).flatten(1),
                                   rtol=0, atol=0)
    head.load_state_dict(state, strict=True)
    configure_orbital_maps(head, enabled=False)


def test_incompatible_head(head, monkeypatch):
    with pytest.raises(ValueError, match="OpenMX"):
        configure_orbital_maps(torch.nn.Identity())
    monkeypatch.setattr(head, "soc_switch", True)
    with pytest.raises(ValueError, match="collinear"):
        configure_orbital_maps(head)
    assert not hasattr(head, "_orbital_maps")


@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
)])
def test_round_trip_without_intermediate_forward(head, device):
    head.double()
    configure_orbital_maps(head)
    try:
        # A scaled map rounded in float32 differs from scaling the rounded
        # CG coefficients in float64, even when device and dtype match again.
        head.to(device).float().double()
        maps = head._orbital_maps
        assert maps._built_for is None
        maps.prepare(head)
        assert maps.transform.device.type == device
        basis = torch.eye(head.nao_max**2, device=device, dtype=torch.double, requires_grad=True)
        parts = basis.split(head.hamiltonian_irreps_dimensions.tolist(), dim=-1)
        native = head.reorder_matrix(head.merge_tensor_components(parts))
        mapped = maps.matrix(basis)
        # The identity cotangent checks every coefficient of the transpose.
        gm, = torch.autograd.grad(mapped, basis, grad_outputs=basis.detach())
        gn, = torch.autograd.grad(native, basis, grad_outputs=basis.detach())
        torch.testing.assert_close((mapped, gm), (native, gn),
                                   atol=1e-12, rtol=1e-12)
    finally:
        configure_orbital_maps(head, enabled=False)
        head.cpu()
