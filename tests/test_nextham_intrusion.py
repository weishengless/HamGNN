# SPDX-License-Identifier: GPL-3.0-only
"""States outside the target frontier can change the occupied spin count."""
import pytest
import torch
from torch_geometric.data import Data

from hamgnn.models.nextham.band_edges import band_edges
from hamgnn.models.nextham.reciprocal import assemble_pair
from hamgnn.models.nextham.subspace import SubspaceReference


def _blocks(x):
    # The periodic dimer has overlap eigenvalues 1 ± .25. Only the symmetric
    # state moves. A third, isolated orbital supplies the other two spin edges.
    moving = 1.25 * torch.stack((4 - 3 * x, -3 + 2 * x))
    fixed = .75 * x.new_tensor([-1., 1.])
    site, bond = (moving + fixed) / 2, (moving - fixed) / 2
    return torch.stack((site, site, x.new_tensor([2., -2.]), bond, bond)).unsqueeze(-1)


@pytest.mark.parametrize("kx, phase", [(0., 1.), (.25, -1j)])
def test_spin_ranked_edges_detect_intrusion_outside_target_frontier(kx, phase):
    x = torch.tensor(1.5, dtype=torch.double, requires_grad=True)
    graph = Data(
        z=torch.tensor([1, 1, 1]), reference_unit="eV",
        reference_orbitals=torch.ones(3, 1, dtype=torch.bool),
        edge_index=torch.tensor([[0, 1], [1, 0]]),
        cell_shift=torch.tensor([[-1, 0, 0], [1, 0, 0]]),
        Son=x.new_ones(3, 1), Soff=x.new_full((2, 1), .25),
    )
    k = [kx, 0., 0.]
    target = _blocks(x.new_zeros(()))
    ht, hp, s = assemble_pair(graph, target, _blocks(x), k)
    assert s[0, 1].item() == pytest.approx(.25 * phase)
    ref = SubspaceReference(ht, s, occupied=3, frontier=1)

    # Up [-1, 2, 4] becomes [-1, -.5, 2], down [-3, -2, 1] becomes
    # [-2, 0, 1]. The target frontier at -1 and +1 is exactly unchanged.
    assert ref.frontier_loss(hp).item() < 1e-24
    energies = ref.predicted_energies(hp)
    spectrum = ref.describe(energies)
    assert (ref.target_spectrum.spin_up, spectrum.spin_up) == (1, 2)
    assert spectrum.gap_ev == pytest.approx(.5)
    edges = band_edges(ref.target_energies, energies, ref.occupied)
    assert edges.margin_ev == pytest.approx(-.5)

    # The four errors [0, -2.5, 2, 0] have mean -1/8 and slopes [0, -3, 2, 0].
    assert edges.loss.item() == pytest.approx(163 / 64)
    grad, = torch.autograd.grad(edges.loss, x)
    assert grad.item() == pytest.approx(91 / 16)

    # One gradient step pushes both intruders past the original spin edges.
    _, updated, _ = assemble_pair(graph, target, _blocks(x.detach() - .2 * grad), k)
    levels = ref.predicted_energies(updated)
    restored = band_edges(ref.target_energies, levels, ref.occupied)
    assert ref.describe(levels).spin_up == 1
    assert restored.margin_ev == pytest.approx(2.)
    assert restored.loss.item() < 1e-24
