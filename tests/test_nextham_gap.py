# SPDX-License-Identifier: GPL-3.0-only
"""Small matrix errors can close a gap in the physical OpenMX metric."""

import pytest
import torch
from torch_geometric.data import Data

from hamgnn.models.nextham.reciprocal import assemble_k
from hamgnn.models.nextham.subspace import SubspaceReference


def _periodic_dimer():
    # One active orbital per atom. The bond crosses the cell boundary.
    cell = torch.diag(torch.tensor([4., 5., 6.], dtype=torch.double))
    images = torch.tensor([[-1, 0, 0], [1, 0, 0]])
    onsite = torch.ones(2, 1, dtype=torch.double)
    return Data(
        z=torch.tensor([1, 1]), pos=cell.new_tensor([[.4, 0., 0.], [3.6, 0., 0.]]),
        cell=cell[None], cell_shift=images, nbr_shift=images.double() @ cell,
        edge_index=torch.tensor([[0, 1], [1, 0]]), inv_edge_idx=torch.tensor([1, 0]),
        reference_unit="eV", reference_orbitals=torch.ones(2, 1, dtype=torch.bool),
        Son=onsite, Soff=.99 * onsite, Sgon=onsite.clone(), Sgoff=torch.zeros_like(onsite),
    )


def _blocks(a):
    # S has eigenvalues .01 and 1.99. Choose the corresponding H eigenvalues
    # so the generalized up-spin levels are -a and 2 eV. Down has opposite signs.
    low, high = -.01 * a, 1.99 * 2.
    site, bond = (high + low) / 2, (high - low) / 2
    up = torch.stack((site, site, bond, bond))
    return torch.stack((up, -up), dim=1).unsqueeze(-1)


@pytest.mark.parametrize("kx, phase", [(0., 1.), (.25, -1j)])
def test_small_block_error_collapses_joint_gap(kx, phase):
    graph = _periodic_dimer()
    k = [kx, 0., 0.]
    a = torch.tensor(-.000352, dtype=torch.double, requires_grad=True)
    target, predicted = _blocks(a.new_tensor(.842089)), _blocks(a)
    assert (predicted - target).abs().mean().item() == pytest.approx(.004212205)

    hk, sk = assemble_k(graph, target, k)
    assert sk[0, 1].item() == pytest.approx(.99 * phase)
    reference = SubspaceReference(hk, sk, occupied=2)
    pred_k, _ = assemble_k(graph, predicted, k)
    spectrum = reference.spectrum(pred_k)
    assert reference.target_spectrum.gap_ev == pytest.approx(1.684178)
    assert spectrum.gap_ev == pytest.approx(.000704)
    assert (reference.target_spectrum.spin_up, spectrum.spin_up) == (1, 0)

    # The eigenstates do not mix. Only the PP and QQ terms see the crossing.
    terms = reference.losses(pred_k)
    delta = .842089 + .000352
    assert terms["pp"].item() == pytest.approx(delta**2 / 2)
    assert terms["qq"].item() == pytest.approx(delta**2 / 2)
    assert terms["pq"].item() == pytest.approx(0., abs=1e-20)
    grad_h, grad_a = torch.autograd.grad(sum(terms.values()), (predicted, a))
    up = a.new_tensor([1., 1., -1., -1.]) * (delta / .02)
    torch.testing.assert_close(grad_h[:, :, 0], torch.stack((up, -up), dim=1))
    assert grad_a.item() == pytest.approx(-2 * delta)
