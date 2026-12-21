# SPDX-License-Identifier: GPL-3.0-only
"""Bloch phases, orbital packing and gradients for one physical PAO graph."""
from types import SimpleNamespace

import pytest
import torch
from torch_geometric.data import Data

from hamgnn.models.nextham.reciprocal import assemble_k, assemble_pair
from hamgnn.models.overlap_reference import HARTREE_TO_EV


K = torch.tensor([.25, .25, 0.], dtype=torch.double)


def crystal():
    # Slots 0 and 2 on atom A, slot 1 on B. Include two A-B images and
    # nonsymmetric hopping between A and a translated copy of itself.
    x = torch.full((8, 3, 3), float("nan"), dtype=torch.double)
    x[0, ::2, ::2] = torch.tensor([[1., .25], [.25, 2.]])
    x[1, 1, 1] = 3.
    x[2, ::2, 1] = torch.tensor([4., 5.])
    x[4, ::2, 1] = torch.tensor([6., 7.])
    x[6, ::2, ::2] = torch.tensor([[8., 9.], [10., 11.]])
    x[3::2] = x[2::2].mT.clone()
    h = torch.stack((x, -2 * x), dim=1).flatten(2)
    s = .01 * x
    s[:2] += torch.eye(3)
    cell = torch.tensor([[3., .5, 0.], [0., 4., .5], [.5, 0., 5.]], dtype=torch.double)
    shift = torch.tensor([[0, 0, 0], [0, 0, 0], [1, 0, 0], [-1, 0, 0],
                          [0, 1, 0], [0, -1, 0]])
    data = Data(
        z=torch.tensor([24, 8]), node_counts=torch.tensor([2]),
        reference_orbitals=torch.tensor([[True, False, True], [False, True, False]]),
        reference_unit="eV", cell=cell, cell_shift=shift, nbr_shift=shift.double() @ cell,
        edge_index=torch.tensor([[0, 1, 0, 1, 0, 0], [1, 0, 1, 0, 0, 0]]),
        inv_edge_idx=torch.tensor([1, 0, 3, 2, 5, 4]),
        Son=s[:2].flatten(1), Soff=s[2:].reshape(6, 1, 9),
    )
    return data, h


def test_add_images_and_convert_units_with_noncontiguous_active_slots():
    data, h = crystal()
    # Both translated forward bonds have phase +i. On the A-A block
    # only the antisymmetric part survives the sum over the two images.
    up = torch.tensor([[1., .25-1j, 4+6j], [.25+1j, 2., 5+7j],
                       [4-6j, 5-7j, 3.]], dtype=torch.complex128)
    expected = torch.stack((up, -2 * up)), torch.eye(3) + .01 * up
    hk, sk = assemble_k(data, h.float(), K)
    torch.testing.assert_close((hk, sk), expected, atol=1.e-13, rtol=1.e-13)
    torch.testing.assert_close((hk, sk), (hk.mH, sk.mH))
    data.reference_unit = "Hartree"
    torch.testing.assert_close(assemble_k(data, h / HARTREE_TO_EV, K), expected)


def test_fractional_k_matches_native_cartesian_phase_on_skew_cell():
    from hamgnn.models.hamgnn_output import HamGNNPlusPlusOut

    data, h = crystal()
    k = torch.tensor([.19, -.23, .37], dtype=torch.double)
    hk, sk = assemble_k(data, h, k)
    # Exercise the existing band solver's assembly without allocating its networks.
    data.batch = torch.zeros(2, dtype=torch.long)
    data.k_vecs = (k @ torch.linalg.inv(data.cell).T).view(1, 1, 3)
    head = SimpleNamespace(nao_max=3, num_k=1, basis_def={24: [0, 2], 8: [1]},
                           num_valence={24: 1, 8: 1}, band_num_control=None,
                           overlap_reference=True, _stack_reciprocal=torch.stack)
    for spin in range(2):
        result = HamGNNPlusPlusOut.calculate_band_energies(
            head, h[:2, spin], h[2:, spin], data, export_reciprocal_values=True)
        torch.testing.assert_close((hk[spin], sk), (result[2][0, 0], result[3][0, 0]))


def test_wrapping_changes_bloch_gauge_and_integer_k_shift_changes_nothing():
    data, h = crystal()
    hk, sk = assemble_k(data, h, K)
    torch.testing.assert_close(assemble_k(data, h, K + torch.tensor([1, -2, 3])), (hk, sk))
    torch.testing.assert_close(assemble_k(data, h, -K), (hk.conj(), sk.conj()))
    shifts = torch.tensor([[1, 0, 0], [0, 0, 1]])
    src, dst = data.edge_index
    data.cell_shift += shifts[src] - shifts[dst]
    data.nbr_shift = data.cell_shift.double() @ data.cell
    u = torch.diag(torch.tensor([1j, 1j, 1.], dtype=torch.complex128))
    torch.testing.assert_close(assemble_k(data, h, K), (u @ hk @ u.mH, u @ sk @ u.mH))


def test_gradients_reach_both_directions_and_k_but_skip_padding():
    data, h = crystal()
    k = K.clone().requires_grad_()
    h.requires_grad_()
    data.Son.requires_grad_()
    data.Soff.requires_grad_()
    hk, sk = assemble_k(data, h, k)
    loss = hk[0, 0, 2].real + hk[0, 0, 2].imag + sk[1, 1].real + sk[0, 2].imag
    dh, ds, dt, dk = torch.autograd.grad(loss, (h, data.Son, data.Soff, k))
    # d/dkx Re(6 exp(2 pi i kx)) = -12 pi at kx = 1/4.
    torch.testing.assert_close(dk, k.new_tensor([-12 * torch.pi, -.44 * torch.pi, 0.]))
    assert dh[4, 0, 1] == dh[5, 0, 3] == .5
    assert dt[2, 0, 1] == dt[3, 0, 3] == .5
    assert ds[0, 8] == 1
    for raw, grad in ((h, dh), (data.Son, ds), (data.Soff, dt)):
        assert torch.isfinite(grad).all() and grad[raw.isnan()].count_nonzero() == 0


@pytest.mark.parametrize("unit, scale", [("eV", 1.), ("Hartree", HARTREE_TO_EV)])
@pytest.mark.parametrize("k, dtype", [([0., 0., 0.], torch.float64), (K, torch.complex128)])
def test_pair_matches_separate_assemblies_and_gradients(unit, scale, k, dtype):
    data, h = crystal()
    data.reference_unit = unit
    target = (h / scale).requires_grad_()
    prediction = ((.75 * h + .125) / scale).float().requires_grad_()
    inputs = target, prediction, data.Son.requires_grad_(), data.Soff.requires_grad_()
    pair = assemble_pair(data, target, prediction, k)
    ht, sk = assemble_k(data, target, k)
    hp, _ = assemble_k(data, prediction, k)
    separate = ht, hp, sk
    for actual, expected in zip(pair, separate):
        assert actual.dtype == dtype and expected.dtype == torch.complex128
        torch.testing.assert_close(actual.to(expected), expected)

    def gradients(outputs):
        loss = sum(x.abs().square().sum() for x in outputs)
        return torch.autograd.grad(loss, inputs)

    grads = gradients(pair)
    torch.testing.assert_close(grads, gradients(separate))
    for raw, grad in zip(inputs, grads):
        assert torch.isfinite(grad).all() and grad[raw.isnan()].count_nonzero() == 0


@pytest.mark.parametrize("kx", [1.e-15, 1.])
def test_pair_only_uses_real_matrices_at_exact_gamma(kx):
    data, h = crystal()
    pair = assemble_pair(data, h, -h, [kx, 0., 0.])
    assert all(x.dtype == torch.complex128 for x in pair)


def test_pair_keeps_phase_derivatives_at_gamma():
    data, h = crystal()
    k = torch.zeros(3, dtype=torch.float32, requires_grad=True)
    ht, hp, sk = assemble_pair(data, h, 2 * h, k)
    assert all(x.dtype == torch.complex128 for x in (ht, hp, sk))
    loss = (ht[0, 0, 2] + hp[0, 0, 2] + sk[0, 2]).imag
    dk, = torch.autograd.grad(loss, k)
    torch.testing.assert_close(dk, k.new_tensor([3.01 * 12 * torch.pi, 0., 0.]))


def test_pair_validates_both_hamiltonians_and_physical_overlap_before_summing():
    data, h = crystal()
    gamma = [0., 0., 0.]
    bad = h.clone()
    # Equal and opposite errors on different images cancel at Gamma.
    bad[2, 0, 1] += 1.
    bad[4, 0, 1] -= 1.
    for invalid in (bad, h[:-1], h.to(torch.complex128)):
        for target, prediction in ((invalid, h), (h, invalid)):
            with pytest.raises(ValueError, match="Hamiltonian"):
                assemble_pair(data, target, prediction, gamma)
    data.Soff[3, 0, 3] = float("inf")
    with pytest.raises(ValueError, match="Soff"):
        assemble_pair(data, h, -h, gamma)
    data.inv_edge_idx[0] = 3
    with pytest.raises(ValueError, match="inv_edge_idx"):
        assemble_pair(data, h, -h, gamma)


def test_empty_edges():
    data, h = crystal()
    data.edge_index = data.edge_index[:, :0]
    for name in ("cell_shift", "nbr_shift", "inv_edge_idx", "Soff"):
        data[name] = data[name][:0]
    hk, sk = assemble_k(data, h[:2], [0, 0, 0])
    torch.testing.assert_close(hk[0].diagonal().real, h.new_tensor([1., 2., 3.]))
    assert hk[:, :2, 2].count_nonzero() == sk[:2, 2].count_nonzero() == 0
    pair = assemble_pair(data, h[:2], -h[:2], [0, 0, 0])
    torch.testing.assert_close(pair, (hk.real, -hk.real, sk.real))


def test_many_images_accumulate_in_double_across_chunks():
    # In FP32 the unit contributions would disappear between +1e8 and -1e8.
    count = 1025
    shift = torch.zeros(2 * count, 3, dtype=torch.long)
    shift[::2, 0] = torch.arange(1, count + 1)
    shift[1::2] = -shift[::2]
    data = Data(
        z=torch.tensor([1]), reference_orbitals=torch.tensor([[True]]),
        reference_unit="eV", edge_index=torch.zeros(2, len(shift), dtype=torch.long),
        cell_shift=shift, Son=torch.ones(1, 1), Soff=torch.zeros(len(shift), 1),
    )
    h = torch.ones(1 + len(shift), 2, 1)
    h[0], h[-2:] = 1.e8, -5.e7
    hk, _ = assemble_k(data, h.requires_grad_(), [0, 0, 0])
    torch.testing.assert_close(hk.real, torch.full_like(hk.real, 2048.))
    hk.real.sum().backward()
    torch.testing.assert_close(h.grad, torch.ones_like(h))
    target, prediction, sk = assemble_pair(data, -h.detach(), h, [0, 0, 0])
    torch.testing.assert_close((target, prediction), (-hk.real, hk.real))
    torch.testing.assert_close(sk, torch.ones_like(sk))
    grad, = torch.autograd.grad(prediction.sum(), h)
    torch.testing.assert_close(grad, h.grad)


@pytest.mark.parametrize("name", ["Son", "Soff"])
def test_physical_overlap_required_even_with_geometry_overlap(name):
    data, h = crystal()
    data.Sgon, data.Sgoff = data.Son, data.Soff
    del data[name]
    with pytest.raises(ValueError, match="physical Son and Soff"):
        assemble_k(data, h, K)
    with pytest.raises(ValueError, match="physical Son and Soff"):
        assemble_pair(data, h, h, [0, 0, 0])


def test_reject_bad_image_data_before_fourier_sum():
    data, h = crystal()
    # These errors cancel at Gamma and are invisible after summing by atom.
    h[2, 0, 1] += 1.
    h[4, 0, 1] -= 1.
    with pytest.raises(ValueError, match="Hermitian"):
        assemble_k(data, h, [0., 0., 0.])
    data, h = crystal()
    data.Soff[3, 0, 3] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        assemble_k(data, h, K)
    data, h = crystal()
    data.cell_shift[2:4] = 0
    with pytest.raises(ValueError, match="duplicate"):
        assemble_k(data, h, K)


def test_invalid_k_units_and_partitions():
    data, h = crystal()
    for k in (K[None], K * float("nan"), K.to(torch.complex128)):
        with pytest.raises(ValueError, match="kpoint"):
            assemble_k(data, h, k)
    with pytest.raises(ValueError, match="Hamiltonian"):
        assemble_k(data, h[:-1], K)
    data.reference_unit = "Ry"
    with pytest.raises(ValueError, match="unit"):
        assemble_k(data, h, K)
    data.batch = torch.tensor([0, 1])
    with pytest.raises(ValueError, match="single structure"):
        assemble_k(data, h, K)
