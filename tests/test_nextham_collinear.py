# SPDX-License-Identifier: GPL-3.0-only
"""CPU integration of NextHAM with the periodic collinear OpenMX readout."""
import pytest
import torch
from e3nn import o3
from torch_geometric.data import Data

from hamgnn.models.continuous_collinear import continuous_collinear, prepare_graphs
from hamgnn.models.hamgnn_output import HamGNNPlusPlusOut
from hamgnn.models.nextham import NextHAMRepresentation
from hamgnn.nn.tensor_decomposition import Rotate


# Cr s2p2d2f1 in the 26-slot OpenMX layout. Iodine uses all 26 slots.
CR = [0, 1, *range(3, 26)]
ROWS = torch.tensor([4, 0, 3, 1, 5, 2])
MOMENTS = torch.tensor([.4, -.65])


@pytest.fixture(scope="module")
def networks(request):
    # Thread-pool overhead dominates the many small per-shell operations here.
    threads = torch.get_num_threads()
    request.addfinalizer(lambda: torch.set_num_threads(threads))
    torch.set_num_threads(1)
    # Retain every irrep required by the physical f-orbital head.
    channels = "18x0e+24x1o+9x1e+12x2o+25x2e+18x3o+9x3e+4x4o+9x4e+4x5o+1x5e+1x6e"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(83)
        model = NextHAMRepresentation(
            cutoff=4., nao_max=26, irreps_hidden=channels, lmax=2, num_layers=2,
            num_heads=2, num_radial=6, radial_hidden=8, trace_hidden=8, trace_dim=8,
            basis_def={24: CR, 53: list(range(26))},
        )
        irreps = model.irreps_node_features
        head = HamGNNPlusPlusOut(
            irreps, irreps, nao_max=26, ham_only=True, soc_switch=False,
            spin_constrained=True, collinear_spin=True, calculate_sparsity=False,
            overlap_reference=dict(
                mode="fixed", coefficient=.25, unit="eV", residual_unit="eV",
                basis_overrides={24: CR}, taper=dict(width=1., radii={24: 1.75, 53: 1.5}),
            ),
        )
    return model.eval(), head.eval()


def crystal():
    """Two inequivalent Cr-I bonds, periodic self-images and a cutoff pair."""
    rng = torch.Generator().manual_seed(47)
    cell = torch.diag(torch.tensor([3., 8., 9.]))
    index = torch.tensor([[0, 1, 0, 1, 0, 0, 1, 1, 0, 1],
                          [1, 0, 1, 0, 0, 0, 1, 1, 1, 0]])
    shifts = torch.zeros(10, 3, dtype=torch.long)
    shifts[:, 0] = torch.tensor([0, 0, -1, 1, -1, 1, -1, 1, 1, -1])
    active = torch.ones(2, 26, dtype=torch.bool)
    active[0, 2] = False
    src, dst = index

    def bonds():
        x = torch.randn(5, 26, 26, generator=rng)
        pair = torch.stack((x, x.mT), dim=1).flatten(0, 1)
        return (pair * active[src, :, None] * active[dst, None, :]).flatten(1)

    x = torch.randn(2, 26, 26, generator=rng)
    on = (x + x.mT) * active[:, :, None] * active[:, None, :]
    return Data(
        z=torch.tensor([24, 53]), pos=torch.tensor([[0., 0., 0.], [1., 0., 0.]]),
        node_counts=torch.tensor([2]), batch=torch.zeros(2, dtype=torch.long),
        cell=cell, edge_index=index, inv_edge_idx=torch.arange(10) ^ 1,
        cell_shift=shifts, nbr_shift=shifts.float() @ cell,
        reference_orbitals=active, reference_unit="eV", h0_independent=True,
        Hon0=on.flatten(1), Hoff0=bonds(), Sgon=torch.diag_embed(active.float()).flatten(1),
        Sgoff=.01 * bonds(),
    )


def predict(networks, data, moments=MOMENTS, rows=ROWS):
    model, head = networks
    graphs = prepare_graphs(data, rows, torch.tensor([1.75, 1.5]), model.cutoff, width=1.)
    return continuous_collinear(model, head, graphs, moments, saturation=1.,
                                exchange_mode="periodic")


@torch.no_grad()
def test_target_free_spin_reversal_and_reference_added_once(networks, monkeypatch):
    data = crystal()
    h = predict(networks, data)
    assert h.shape == (8, 2, 26**2) and torch.isfinite(h).all()
    blocks = h.unflatten(-1, (26, 26))
    reverse = [0, 1, 6, 5, 7, 3, 2, 4]
    torch.testing.assert_close(blocks, blocks[reverse].mT)
    assert not torch.allclose(h[:, 0], h[:, 1])
    assert blocks[0, :, 2].count_nonzero() == 0
    assert blocks[0, :, 19:].count_nonzero() > 0
    torch.testing.assert_close(predict(networks, data, -MOMENTS), h.flip(1))

    # Compare with the same learned correction, keeping H0 as the encoder input.
    monkeypatch.setattr(networks[1], "overlap_reference", None)
    residual = predict(networks, data)
    # Cr self-images are at 3 Bohr, midway through their 3.5 Bohr taper.
    gate = h.new_tensor([.5, 1., 1., 1., .5, 1.])
    baseline = torch.cat((data.Hon0 + .25 * data.Sgon,
                          gate[:, None] * (data.Hoff0 + .25 * data.Sgoff)[ROWS]))
    torch.testing.assert_close(h, residual + baseline[:, None])


@torch.inference_mode()
def test_openmx_hamiltonian_rotation_and_inversion(networks):
    data = crystal()
    h = predict(networks, data)
    shells = [0, 0, 0, 1, 1, 2, 2, 3]
    rotate = Rotate(data.pos.dtype)

    def transform(x, matrix):
        blocks = x.unflatten(-1, (26, 26))
        return rotate.rotate_openmx_H_full(blocks, matrix, shells, shells).flatten(-2)

    for r in (o3.angles_to_matrix(*torch.tensor([.4, .7, 1.1])), -torch.eye(3)):
        rotated = data.clone()
        for key in ("pos", "cell", "nbr_shift"):
            rotated[key] = data[key] @ r
        for key in ("Hon0", "Hoff0", "Sgon", "Sgoff"):
            rotated[key] = transform(data[key], r)
        torch.testing.assert_close(predict(networks, rotated), transform(h, r),
                                   rtol=1.e-4, atol=1.e-4)


def test_periodic_rewrapping_and_gradient_paths(networks):
    model, head = networks

    def evaluate(data):
        for network in networks:
            network.zero_grad(set_to_none=True)
        moments = MOMENTS.clone()
        inputs = (moments, data.pos, data.Hon0, data.Hoff0)
        for x in inputs:
            x.requires_grad_()
        h = predict(networks, data, moments)
        # The shared baseline cancels, so H0 gradients must pass through NextHAM.
        (h[:, 0] - h[:, 1]).square().mean().backward()
        for x in inputs:
            assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
        # Only the environment sees the I self-images. The 4 Bohr pair is silent.
        assert data.Hoff0.grad[6:8].abs().sum() > 0
        assert data.Hoff0.grad[8:].count_nonzero() == 0
        for module in (model.encoder, *model.blocks, model.trace_layers[0],
                       head.onsite_J_network, head.offsite_J_network):
            grads = [p.grad for p in module.parameters() if p.grad is not None]
            assert grads and all(torch.isfinite(g).all() for g in grads)
            assert any(g.abs().sum() > 0 for g in grads)
        return h.detach(), tuple(x.grad for x in inputs)

    a = crystal()
    b = a.clone()
    translations = torch.tensor([[0, 0, 0], [-1, 0, 1]])
    src, dst = b.edge_index
    b.pos += translations.float() @ b.cell
    b.cell_shift += translations[src] - translations[dst]
    b.nbr_shift = b.cell_shift.float() @ b.cell
    torch.testing.assert_close(evaluate(a), evaluate(b))


@torch.no_grad()
def test_distinct_environment_and_pao_cutoffs(networks):
    data = crystal()
    expected = predict(networks, data)
    # I self-images at 3 Bohr remain active for attention, but have zero PAO weight.
    extra = predict(networks, data, rows=torch.cat((ROWS, torch.tensor([7, 6]))))
    assert extra[-2:].count_nonzero() == 0
    torch.testing.assert_close(extra[:-2], expected)
    # Remove the last Cr-I image pair at the 4 Bohr environment cutoff.
    data.edge_index = data.edge_index[:, :-2]
    for field in ("cell_shift", "nbr_shift", "inv_edge_idx", "Hoff0", "Sgoff"):
        data[field] = data[field][:-2]
    torch.testing.assert_close(predict(networks, data), expected)


def test_checkpointed_training_on_periodic_images(networks, monkeypatch):
    model, _ = networks
    graph = crystal()
    graph.pos.requires_grad_()

    def run():
        h = predict(networks, graph)
        grads = torch.autograd.grad(h.square().mean(), (graph.pos, model.encoder.projection.weight))
        return h.detach(), grads

    expected = run()
    for layer in model.blocks:
        monkeypatch.setattr(layer, "edge_chunk_size", 5)
    torch.testing.assert_close(run(), expected, rtol=1e-4, atol=1e-5)


@torch.inference_mode()
def test_isolated_sites_and_zero_moment(networks):
    graph = crystal()
    graph.edge_index = graph.edge_index[:, :0]
    for field in ("cell_shift", "nbr_shift", "inv_edge_idx", "Hoff0", "Sgoff"):
        graph[field] = graph[field][:0]
    h = predict(networks, graph, torch.zeros(2), ROWS[:0])
    assert h.shape == (2, 2, 26**2)
    assert torch.isfinite(h).all()
    torch.testing.assert_close(h[:, 0], h[:, 1])
