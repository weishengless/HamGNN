# SPDX-License-Identifier: GPL-3.0-only
"""OpenMX H0 conventions, equivariance and input isolation for NextHAM."""
from types import SimpleNamespace

import pytest
import torch
from e3nn import o3
from torch_geometric.data import Data

from hamgnn.models.nextham.encoder import OpenMXH0Encoder
from hamgnn.models.overlap_reference import HARTREE_TO_EV, OverlapReference


@pytest.mark.parametrize("nao", [13, 14, 19, 26])
def test_full_decomposition_round_trips_through_openmx_head(nao):
    from hamgnn.models.hamgnn_output import HamGNNPlusPlusOut as Head

    # Use the real basis and readout without allocating the learnable networks.
    head = SimpleNamespace(nao_max=nao, soc_switch=False, spin_constrained=False,
                           cg_calculator=o3.wigner_3j)
    Head._initialize_openmx_basis(head)
    Head._initialize_irreducible_representations(head)
    encoder = OpenMXH0Encoder("0e", nao_max=nao, basis_def=head.basis_def)
    sorted_irreps, permutation, _ = head.hamiltonian_irreps.sort()
    assert encoder.irreps_in == sorted_irreps.simplify()
    blocks = torch.randn(4, nao * nao)
    decomposed = encoder.decompose(blocks)
    pieces = decomposed.split([ir.dim for _, ir in sorted_irreps], dim=-1)
    restored = Head.merge_tensor_components(head, [pieces[i] for i in permutation])
    torch.testing.assert_close(Head.reorder_matrix(head, restored), blocks)


# Cr s2p2d2f1 leaves slot 2 empty. O s2p2d1 also omits the second d and f shells.
_BASIS = {24: [0, 1, *range(3, 26)], 8: [0, 1, *range(3, 14)]}
_FEATURES = "3x0e + 2x1o + 1e + 2o + 2e + 3o + 3e + 4o + 4e + 5o + 5e + 6e"


def _graph():
    rng = torch.Generator().manual_seed(17)
    valid = torch.zeros(2, 26, dtype=torch.bool)
    valid[0, _BASIS[24]] = True
    valid[1, _BASIS[8]] = True
    sites = torch.randn(2, 26, 26, generator=rng)
    a, b = torch.randn(2, 26, 26, generator=rng)
    return Data(
        z=torch.tensor([24, 8]), reference_orbitals=valid,
        h0_independent=True, reference_unit="eV",
        Hon0=(sites + sites.mT).flatten(1),
        Hoff0=torch.stack((a, b, b.T, a.T)).flatten(1),
        edge_index=torch.tensor([[0, 0, 1, 1], [1, 1, 0, 0]]),
        cell_shift=torch.tensor([[0, 0, 0], [1, 0, 0], [-1, 0, 0], [0, 0, 0]]),
        inv_edge_idx=torch.tensor([3, 2, 1, 0]),
    )


def test_openmx_rotation_and_inversion_with_f_orbitals():
    from hamgnn.nn.tensor_decomposition import Rotate

    data = _graph()
    encoder = OpenMXH0Encoder(_FEATURES, basis_def=_BASIS).double()
    features = encoder(data)
    # Only Cr has f orbitals. A Cr-O bond cannot carry an f x f component.
    assert features[0][0, -13:].abs().sum() > 0
    assert torch.count_nonzero(features[1][:, -13:]) == 0
    # Evaluate rotation matrices in double precision. Repeated matrix
    # exponentials in e3nn's L=6 D matrix lose accuracy in single precision.
    rotate = Rotate(torch.double)
    shells = [0, 0, 0, 1, 1, 2, 2, 3]
    angles = torch.tensor([0.6, -0.4, 1.1], dtype=torch.double)
    for xyz in (o3.angles_to_matrix(*angles), -torch.eye(3, dtype=torch.double)):
        matrix = xyz[[1, 2, 0]][:, [1, 2, 0]]
        rotated = data.clone()
        for name in ("Hon0", "Hoff0"):
            blocks = data[name].double().unflatten(-1, (26, 26))
            rotated[name] = rotate.rotate_openmx_H_full(
                blocks, matrix, shells, shells, order_xyz=False
            ).flatten(1)
        d = encoder.irreps_out.D_from_matrix(matrix)
        for actual, original in zip(encoder(rotated), features):
            torch.testing.assert_close(actual, original @ d, rtol=1e-5, atol=1e-5)


def test_units_duplicate_spins_padding_and_gradients():
    data = _graph()
    encoder = OpenMXH0Encoder(_FEATURES, basis_def=_BASIS)
    expected = encoder(data)
    assert not torch.allclose(expected[1][0], expected[1][1])
    data.reference_unit = "Hartree"
    data.Hon = data.Hoff = torch.tensor(float("nan"))  # Unused SCF targets.
    valid = data.reference_orbitals
    src, dst = data.edge_index
    for name, left, right in (("Hon0", valid, valid), ("Hoff0", valid[src], valid[dst])):
        mask = (left[:, :, None] & right[:, None, :]).flatten(1)
        x = (data[name] / HARTREE_TO_EV).masked_fill(~mask, float("nan"))
        data[name] = torch.stack((x, x), dim=1).requires_grad_()
    actual = encoder(data)
    torch.testing.assert_close(actual, expected)
    sum(x.square().sum() for x in actual).backward()
    for x in (data.Hon0, data.Hoff0):
        assert torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
        assert not x.grad[x.isnan()].any()
        torch.testing.assert_close(x.grad[:, 0], x.grad[:, 1])


@pytest.mark.parametrize("name, rows", [("Hon0", [0]), ("Hoff0", [1, 2])])
@pytest.mark.parametrize("base_ha, delta_ha, accepted", [
    (0., 5e-7 / HARTREE_TO_EV, True),  # Below the absolute tolerance of 1e-6 eV.
    (0., 5e-7, False),                 # Previously accepted only in Hartree.
    (.1, 5e-7, True),                  # The relative tolerance still applies.
])
def test_spin_copy_tolerance_is_unit_independent(name, rows, base_ha, delta_ha, accepted):
    encoder = OpenMXH0Encoder("0e")
    reference = OverlapReference(mode="fixed", coefficient=0.)
    for unit, scale in (("Hartree", 1.), ("eV", HARTREE_TO_EV)):
        data = _graph()
        data.reference_unit = unit
        data.Sgon = torch.zeros_like(data.Hon0)
        data.Sgoff = torch.zeros_like(data.Hoff0)
        data[name] = data[name][:, None, :].repeat(1, 2, 1)
        # Alter both reverse images together so each spin remains Hermitian.
        data[name][rows, :, 0] = torch.tensor([base_ha, base_ha + delta_ha])
        data.Hon0 *= scale
        data.Hoff0 *= scale
        for read in (encoder, reference.blocks):
            if accepted:
                read(data)
            else:
                with pytest.raises(ValueError, match=f"{name} must be shared by both spins"):
                    read(data)


@pytest.mark.parametrize("name,row,offset,slot", [
    ("Hon", 0, 1, 3),        # Onsite s-p.
    ("Hoff", 2, 2, 4 * 14),  # p-s on image +1, reverse image -1 unchanged.
])
@pytest.mark.parametrize("skew_ha", [5e-8, 1e-7])
def test_packed_h0_hermiticity_is_unit_independent(name, row, offset, slot, skew_ha):
    from test_openmx_reference_packing import pack, payload

    h0 = payload(reference=True)
    h0[name][0][row][offset] = skew_ha
    graph = pack(h0)
    assert (graph[name + "0"][row, :, slot] == skew_ha).all()

    encoder = OpenMXH0Encoder("2x0e+1o", nao_max=14)
    fixed = OverlapReference(mode="fixed", coefficient=0.)
    results = []
    for unit, scale in (("Hartree", 1.), ("eV", HARTREE_TO_EV)):
        data = graph.clone()
        data.reference_unit = unit
        for key in ("Hon0", "Hoff0", "Hon", "Hoff"):
            data[key] = data[key].double() * scale
        on, off = fixed.blocks(data)
        averaged = on if name == "Hon" else off
        assert averaged[row, 0, slot].item() == pytest.approx(.5 * skew_ha * scale)
        results.append((encoder(data), OverlapReference().fit([data])))

    torch.testing.assert_close(results[0][0], results[1][0])
    assert results[0][1] == pytest.approx(results[1][1], abs=1e-12)


def test_no_edges():
    data = _graph()
    data.edge_index = data.edge_index[:, :0]
    for name in ("cell_shift", "inv_edge_idx", "Hoff0"):
        data[name] = data[name][:0]
    node, edge = OpenMXH0Encoder("2x0e+1o")(data)
    assert node.shape == (2, 5) and edge.shape == (0, 5)


def test_reject_leakage_inconsistent_basis_and_wrong_periodic_images():
    encoder = OpenMXH0Encoder("0e", basis_def=_BASIS)
    data = _graph()
    data.h0_independent = False
    with pytest.raises(ValueError, match="independent"):
        encoder(data)
    data = _graph()
    data.reference_unit = "Ry"
    with pytest.raises(ValueError, match="energy unit"):
        encoder(data)
    data = _graph()
    data.Hon0 = torch.stack((data.Hon0, -data.Hon0), dim=1)
    with pytest.raises(ValueError, match="shared by both spins"):
        encoder(data)
    data = _graph()
    data.inv_edge_idx = torch.tensor([2, 3, 0, 1])
    with pytest.raises(ValueError, match="reverse periodic images"):
        encoder(data)
    data = _graph()
    data.Hoff0[0, 0] += 1
    with pytest.raises(ValueError, match="Hermitian"):
        encoder(data)
    data = _graph()
    data.reference_orbitals[0, 2] = True
    with pytest.raises(ValueError, match="basis_def"):
        encoder(data)
    data.reference_orbitals[0, 25] = False
    with pytest.raises(ValueError, match="whole OpenMX shells"):
        OpenMXH0Encoder("0e")(data)
