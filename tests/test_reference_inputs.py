# SPDX-License-Identifier: GPL-3.0-only
"""Custom PyG input layouts for the independent collinear OpenMX head."""
import numpy as np
import pytest
import torch
from torch_geometric.data import Batch

from hamgnn.models.overlap_reference import OverlapReference
from test_reference_spectra import K_PATH, features, head, site


@pytest.fixture(scope="module")
def band_head():
    return head(5, reciprocal=True)


@pytest.mark.parametrize("count", [1, 2])
@pytest.mark.parametrize("k_path", [K_PATH, None], ids=["fixed", "random"])
@pytest.mark.parametrize("labels", [True, False], ids=["labelled", "geometry"])
def test_flat_pyg_cells_match_packed_cells(band_head, count, k_path, labels, monkeypatch):
    graphs = [site() for _ in range(count)]
    for i, graph in enumerate(graphs):
        graph.cell *= i + 1
        graph.nbr_shift *= i + 1
        # Make the spectrum sensitive to the k-points.
        graph.Hoff0[:, :, 0] = graph.Hoff[:, :, 0] = .05 * (i + 1)
        if not labels:
            for key in ("Hon", "Hoff", "Son", "Soff"):
                del graph[key]
    packed = Batch.from_data_list(graphs)
    for graph in graphs:
        graph.cell = graph.cell[0]
    flat = Batch.from_data_list(graphs)
    x = features(packed)
    monkeypatch.setattr(band_head, "k_path", k_path)

    def run(batch):
        monkeypatch.setattr(np.random, "rand", np.random.RandomState(29).rand)
        with torch.no_grad():
            return band_head(batch, x)

    expected = run(packed)
    actual = run(flat)
    # Preserve PyG's original slicing metadata and the caller's cell layout.
    assert flat.cell.shape == (3 * count, 3)
    assert flat.k_vecs.shape == (count, 2, 3)
    torch.testing.assert_close(flat.k_vecs, packed.k_vecs)
    for key in ("band_energy", "band_gap", "HK", "SK"):
        torch.testing.assert_close(actual[key], expected[key])
    if labels:
        torch.testing.assert_close(flat.band_energy, packed.band_energy)
        up = band_head.calculate_band_energies(flat.Hon[:, 0], flat.Hoff[:, 0], flat)[0]
        torch.testing.assert_close(up, flat.band_energy_up)


def dimer():
    graph = site()
    for key in ("z", "pos", "spin_vec", "spin_length", "reference_orbitals",
                "Hon0", "Hon", "Son", "Sgon"):
        graph[key] = graph[key].repeat_interleave(2, dim=0)
    graph.node_counts = torch.tensor([2])
    graph.pos[1, 0] = 1.
    graph.edge_index = torch.tensor([[0, 1], [1, 0]])
    graph.Hon[:, :, 0] = torch.tensor([[3., 4.], [8., 9.]])
    return graph


@pytest.fixture(scope="module", params=["fixed", "restored"])
def label_head(request):
    model = head(5, bands=False)
    if request.param == "restored":
        fitted = OverlapReference(mode="fit", basis_def=model.basis_def, nao_max=13)
        fitted.fit([dimer()])
        model.overlap_reference.load_state_dict(fitted.state_dict())
        assert model.overlap_reference.ready and model.overlap_reference.mode == "fit"
    return model


@pytest.mark.parametrize("field", ["Hon", "Hoff"])
@pytest.mark.parametrize("layout", ["missing_spin", "one_spin", "one_row", "one_entry"])
def test_spin_targets_cannot_broadcast_into_the_mask(label_head, field, layout):
    batch = Batch.from_data_list([dimer()])
    block = batch[field]
    batch[field] = {
        "missing_spin": block[:, 0],
        "one_spin": block[:, :1],
        "one_row": block[:1],
        "one_entry": block[:, :, :1],
    }[layout]
    with pytest.raises(ValueError, match=field):
        label_head(batch, features(batch))


def test_two_atoms_have_two_distinct_spin_targets_each(label_head):
    batch = Batch.from_data_list([dimer()])
    label_head(batch, features(batch))
    torch.testing.assert_close(batch.hamiltonian[:2, :, 0], torch.tensor([[3., 4.], [8., 9.]]))


@pytest.mark.parametrize("field", ["Hon", "Hoff", "Son", "Soff", "Hon0", "Sgoff"])
def test_pyg_compensating_row_counts_cannot_move_blocks_between_crystals(label_head, field):
    left, right = dimer(), dimer()
    left[field] = left[field][:1]
    right[field] = torch.cat((right[field], right[field][-1:]))
    if field == "Hon":
        right.Hon[0, :, 0] = torch.tensor([123., 124.])
    batch = Batch.from_data_list([left, right])
    assert len(batch[field]) == 4
    with pytest.raises(ValueError, match=field):
        label_head(batch, features(batch))
    with pytest.raises(ValueError, match=field):
        OverlapReference().fit([batch])


@pytest.mark.parametrize("field", ["Hon", "Hoff"])
@pytest.mark.parametrize("value,reason", [(float("nan"), "finite"), (0.4, "Hermitian")])
def test_active_targets_are_checked_on_fixed_and_reloaded_heads(label_head, field, value, reason):
    graph = dimer()
    graph[field][0, 0, 1] = value
    batch = Batch.from_data_list([graph])
    with pytest.raises(ValueError, match=field + ".*" + reason):
        label_head(batch, features(batch))


@pytest.mark.parametrize("field", ["Son", "Soff"])
@pytest.mark.parametrize("malformation", ["spin", "nonfinite", "asymmetric"])
def test_physical_overlap_checked_before_band_solve(band_head, field, malformation):
    graph = dimer()
    graph.Son[1, 1] = graph.Son[1, 13] = .5
    if malformation == "spin":
        graph[field] = graph[field][:, None].repeat(1, 2, 1)
    else:
        graph[field][0, 1] = .4 if malformation == "asymmetric" else float("nan")
    batch = Batch.from_data_list([graph])
    with pytest.raises(ValueError, match=field):
        band_head(batch, features(batch))


def test_valid_overlap_and_padding_preserve_atom_order(band_head):
    graph = dimer()
    graph.Son[1, 1] = graph.Son[1, 13] = .5
    graph.Son[:, -1] = float("nan")
    graph.Soff[:, -1] = float("inf")
    batch = Batch.from_data_list([graph])
    out = band_head(batch, features(batch))
    assert torch.isfinite(out["SK"]).all() and torch.isfinite(batch.band_energy).all()
    assert out["SK"][0, 0, 5, 6].real.item() == pytest.approx(.5)
    assert batch.band_energy[:10, 0].max().item() == pytest.approx(11.033223, abs=1e-5)
    assert torch.isnan(batch.Son[:, -1]).all()
