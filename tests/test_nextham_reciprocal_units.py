# SPDX-License-Identifier: GPL-3.0-only
"""Check Hermiticity per image in physical units before the Fourier sum."""

import cmath

import pytest
import torch
from torch_geometric.data import Data

from hamgnn.models.nextham.reciprocal import assemble_k, assemble_pair
from hamgnn.models.overlap_reference import HARTREE_TO_EV, physical_blocks


def _pair_target(graph, h, k):
    target, _, overlap = assemble_pair(graph, h, torch.zeros_like(h), k)
    return target, overlap


def _pair_prediction(graph, h, k):
    _, prediction, overlap = assemble_pair(graph, torch.zeros_like(h), h, k)
    return prediction, overlap


pytestmark = pytest.mark.parametrize("assemble", [assemble_k, _pair_target, _pair_prediction])


def _graph(unit):
    # Two orbitals on atom 0, one on atom 1. The two forward images
    # have equal phases for every k used below, so errors can cancel.
    active = torch.tensor([[True, True], [True, False]])
    overlap = torch.zeros(6, 4, dtype=torch.double)
    overlap[:2, 0] = 1
    overlap[0, 3] = 1
    overlap[2:4, 0] = 0.1
    return Data(
        z=torch.ones(2, dtype=torch.long),
        reference_unit=unit,
        reference_orbitals=active,
        edge_index=torch.tensor([[0, 1, 0, 1], [1, 0, 1, 0]]),
        cell_shift=torch.tensor([[1, 0, 0], [-1, 0, 0], [1, 1, 0], [-1, -1, 0]]),
        Son=overlap[:2],
        Soff=overlap[2:],
    )


@pytest.mark.parametrize("unit", ["eV", "Hartree"])
@pytest.mark.parametrize("kx", [0.0, 0.2])
@pytest.mark.parametrize("block", ["onsite", "offsite"])
@pytest.mark.parametrize("delta_ev", [2e-6, 20e-6])
def test_one_sided_difference(assemble, unit, kx, block, delta_ev):
    graph = _graph(unit)
    scale = 1 if unit == "eV" else HARTREE_TO_EV
    h_ev = torch.zeros(6, 2, 4, dtype=torch.double)
    h_ev[0, :, 0] = 1.25
    h_ev[1, :, 1] = 99  # Inactive, asymmetric padding.
    row, slot = (0, 1) if block == "onsite" else (2, 0)
    h_ev[row, 0, slot] = delta_ev
    h = h_ev.requires_grad_() / scale
    graph.Hon, graph.Hoff = h[:2], h[2:]
    orbitals = graph.reference_orbitals
    i, j = graph.edge_index
    on = orbitals[:, :, None] & orbitals[:, None, :]
    off = orbitals[i, :, None] & orbitals[j, None, :]
    reverse = torch.tensor([1, 0, 3, 2])
    k = [kx, 0.0, 0.0]
    if delta_ev > 3e-6:
        with pytest.raises(ValueError, match="Hermitian"):
            physical_blocks(graph, "H", on, off, reverse)
        with pytest.raises(ValueError, match="Hamiltonian.*Hermitian"):
            assemble(graph, h, k)
        return
    physical_blocks(graph, "H", on, off, reverse)
    graph.Soff.requires_grad_()
    hk, sk = assemble(graph, h, k)
    phase = cmath.exp(2j * torch.pi * kx)
    expected_h = torch.zeros(2, 3, 3, dtype=torch.complex128)
    expected_h[:, 0, 0] = 1.25
    if block == "onsite":
        expected_h[0, 0, 1] = expected_h[0, 1, 0] = delta_ev / 2
    else:
        expected_h[0, 0, 2] = delta_ev / 2 * phase
        expected_h[0, 2, 0] = delta_ev / 2 * phase.conjugate()
    expected_s = torch.eye(3, dtype=torch.complex128)
    expected_s[0, 2], expected_s[2, 0] = 0.1 * phase, 0.1 * phase.conjugate()
    torch.testing.assert_close((hk.cdouble(), sk.cdouble()), (expected_h, expected_s),
                               rtol=1e-13, atol=1e-15)

    # Differentiate with respect to eV in both cases, including both
    # directions and images. Inactive slots must receive no gradient.
    loss = hk[:, 0, 1:].real.sum() + sk[0, 2].real
    dh, ds = torch.autograd.grad(loss, (h_ev, graph.Soff))
    expected_dh, expected_ds = torch.zeros_like(dh), torch.zeros_like(ds)
    expected_dh[0, :, 1:3] = 0.5
    expected_dh[2:, :, 0] = expected_ds[:, 0] = phase.real / 2
    torch.testing.assert_close((dh, ds), (expected_dh, expected_ds), rtol=1e-13, atol=1e-15)


@pytest.mark.parametrize("unit", ["eV", "Hartree"])
@pytest.mark.parametrize("kx", [0.0, 0.2])
def test_canceling_errors_still_fail_per_image(assemble, unit, kx):
    graph = _graph(unit)
    h = torch.zeros(6, 2, 4, dtype=torch.double)
    h[2, 1, 0] = 20e-6 / (1 if unit == "eV" else HARTREE_TO_EV)
    h[4, 1, 0] = -h[2, 1, 0]
    with pytest.raises(ValueError, match="Hamiltonian.*Hermitian"):
        assemble(graph, h, [kx, 0.0, 0.0])


@pytest.mark.parametrize("unit", ["eV", "Hartree"])
@pytest.mark.parametrize("kx", [0.0, 0.2])
@pytest.mark.parametrize("name, slot", [("Son", 1), ("Soff", 2)])
def test_overlap_retains_dimensionless_tolerance(assemble, unit, kx, name, slot):
    graph = _graph(unit)
    h = torch.zeros(6, 2, 4, dtype=torch.double)
    k = [kx, 0.0, 0.0]
    graph[name][0, slot] = 0.8e-6
    assemble(graph, h, k)
    graph[name][0, slot] = 2e-6
    with pytest.raises(ValueError, match=f"{name}.*Hermitian"):
        assemble(graph, h, k)


@pytest.mark.parametrize("unit", ["eV", "Hartree"])
def test_nonzero_pair_keeps_relative_tolerance(assemble, unit):
    graph = _graph(unit)
    scale = 1 if unit == "eV" else HARTREE_TO_EV
    h = torch.zeros(6, 2, 4, dtype=torch.double)
    # Near 1 eV the default rtol contributes 10 micro-eV.
    h[2, 0, 0], h[3, 0, 0] = (1 + 12e-6) / scale, 1 / scale
    assemble(graph, h, [0, 0, 0])
    h[2, 0, 0] = (1 + 14e-6) / scale
    with pytest.raises(ValueError, match="Hamiltonian.*Hermitian"):
        assemble(graph, h, [0, 0, 0])


@pytest.mark.parametrize("unit", ["eV", "Hartree"])
@pytest.mark.parametrize("row", [2, 3])
def test_relative_tolerance_cannot_depend_on_the_first_image(assemble, unit, row):
    # allclose(a, b) uses rtol * abs(b). The real-space check visits
    # both directions, including the one with zero on the right.
    graph = _graph(unit)
    h = torch.zeros(6, 2, 4, dtype=torch.double)
    h[row, 0, 0] = 3.00001e-6 / (1 if unit == "eV" else HARTREE_TO_EV)
    graph.Hon, graph.Hoff = h[:2], h[2:]
    active = graph.reference_orbitals
    i, j = graph.edge_index
    with pytest.raises(ValueError, match="Hermitian"):
        physical_blocks(graph, "H", active[:, :, None] & active[:, None, :],
                        active[i, :, None] & active[j, None, :], torch.tensor([1, 0, 3, 2]))
    with pytest.raises(ValueError, match="Hamiltonian.*Hermitian"):
        assemble(graph, h, [0., 0., 0.])
