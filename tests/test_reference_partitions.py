# SPDX-License-Identifier: GPL-3.0-only
"""Preserve crystal boundaries when splitting reciprocal-space inputs."""
import pytest
import torch
from torch_geometric.data import Batch

from hamgnn.data.graph_data import graph_data_module
from hamgnn.models.overlap_reference import OverlapReference
from test_reference_inputs import dimer
from test_reference_lmdb import start_fit
from test_reference_spectra import features, head, site


@pytest.fixture(scope="module")
def reciprocal_head():
    return head(5, reciprocal=True)


def test_node_counts_must_match_actual_pyg_boundaries(reciprocal_head):
    graphs = [dimer(), dimer()]
    for graph in graphs:
        graph.edge_index.zero_()  # The opposite periodic images still make a valid pair.
    batch = Batch.from_data_list(graphs)
    assert reciprocal_head(batch, features(batch))["orbital_counts"].tolist() == [10, 10]

    graphs[0].node_counts[0], graphs[1].node_counts[0] = 1, 3
    batch = Batch.from_data_list(graphs)
    assert batch.ptr.diff().tolist() == [2, 2]
    with pytest.raises(ValueError, match="node_counts"):
        reciprocal_head(batch, features(batch))


def test_optional_counts_on_standalone_fit():
    graph = site()
    graph.node_counts[0] = 2
    with pytest.raises(ValueError, match="node_counts"):
        OverlapReference().fit([graph])
    del graph.node_counts
    assert OverlapReference().fit([graph]) == 0.


@pytest.mark.parametrize("count", [2, torch.tensor(2)])
def test_scalar_count_fit_matches_collated_fit(count):
    graphs = [dimer(), dimer()]
    for graph in graphs:
        graph.node_counts = count
    dm = graph_data_module(graphs, train_ratio=1., val_ratio=0., batch_size=2,
                           num_workers=0, reference_enabled=True)
    dm.setup("fit")
    batch = next(iter(dm.train_dataloader()))
    expected = OverlapReference().fit([batch])
    assert OverlapReference().fit(graphs) == pytest.approx(expected)
    reference = OverlapReference()
    start_fit(dm, reference)
    assert reference.coefficient == pytest.approx(expected)


@pytest.mark.parametrize("count", [True, 1., torch.tensor(1.), torch.tensor(2), 2])
def test_invalid_scalar_count_fails_before_fit(count):
    graph = site()
    graph.node_counts = count
    with pytest.raises(ValueError, match="node_counts"):
        OverlapReference().fit([graph])


@pytest.mark.parametrize("field", ["num_nodes", "pos"])
def test_node_slices_must_match_atomic_numbers(reciprocal_head, field):
    a, b = dimer(), dimer()
    for graph in (a, b):
        graph.edge_index.zero_()
        graph.num_nodes = 2
    if field == "num_nodes":
        a.num_nodes, b.num_nodes = 1, 3
        a.node_counts[0], b.node_counts[0] = 1, 3
    else:
        a.pos, b.pos = a.pos[:1], torch.cat((b.pos, b.pos[:1]))
    batch = Batch.from_data_list([a, b])
    assert torch.equal(batch.node_counts, batch.ptr.diff())
    with pytest.raises(ValueError, match="z"):
        reciprocal_head(batch, features(batch))


@pytest.mark.parametrize("field", ["cell_shift", "nbr_shift"])
def test_image_shifts_cannot_move_between_crystals(reciprocal_head, field):
    a, b = site(), site()
    # The concatenated tensor is unchanged, but its per-graph counts are [0, 4].
    a[field], b[field] = a[field][:0], b[field].repeat(2, 1)
    batch = Batch.from_data_list([a, b])
    with pytest.raises(ValueError, match=field):
        reciprocal_head(batch, features(batch))


@pytest.mark.parametrize("field", ["spin_vec", "spin_length"])
def test_spin_rows_cannot_move_between_crystals(reciprocal_head, field):
    a, b = site(), site()
    # The total is still two atoms, but both spin rows belong to b.
    a[field] = a[field][:0]
    b[field] = b[field].repeat_interleave(2, dim=0)
    b[field][0] *= -1 if field == "spin_vec" else 0
    batch = Batch.from_data_list([a, b])
    assert batch._slice_dict[field].diff().tolist() == [0, 2]
    with pytest.raises(ValueError, match=field):
        reciprocal_head(batch, features(batch))


@pytest.mark.parametrize("field", ["spin_vec", "spin_length"])
def test_single_crystal_spin_shape_checked_before_exchange(reciprocal_head, field):
    batch = Batch.from_data_list([site()])
    batch[field] = batch[field][:0]
    with pytest.raises(ValueError, match=field):
        reciprocal_head(batch, features(batch))


@pytest.mark.parametrize("flat", [True, False])
def test_cells_cannot_move_between_crystals(reciprocal_head, flat):
    a, b = site(), site()
    if flat:
        a.cell, b.cell = a.cell[0], b.cell[0]
    control = Batch.from_data_list([a, b])
    assert reciprocal_head(control, features(control))["orbital_counts"].tolist() == [5, 5]
    a.cell, b.cell = a.cell[:-1], torch.cat([a.cell[-1:], b.cell])
    batch = Batch.from_data_list([a, b])
    torch.testing.assert_close(batch.cell, control.cell)
    with pytest.raises(ValueError, match="cell"):
        reciprocal_head(batch, features(batch))


def test_cell_shape_checked_without_cartesian_shifts_on_standalone_fit():
    graph = site()
    del graph.nbr_shift
    assert OverlapReference().fit([graph]) == 0.
    graph.cell = graph.cell.repeat(2, 1, 1)
    with pytest.raises(ValueError, match="cell"):
        OverlapReference().fit([graph])


def derivative_site():
    graph = site()
    graph.dSon = torch.zeros(1, 169, 3)
    graph.dSoff = torch.zeros(2, 169, 3)
    return graph


@pytest.mark.parametrize("field", ["dSon", "dSoff"])
def test_derivative_layout_preserves_cartesian_axis(reciprocal_head, field):
    graph = derivative_site()
    graph[field][0, 0, 1] = .25
    block = graph[field]
    for shape in ((169, 3), (13, 13, 3), (507,)):
        graph[field] = block.reshape(len(block), *shape)
        batch = Batch.from_data_list([graph])
        result = reciprocal_head(batch, features(batch))["dSK"]
        assert result[0, 0, 0, 0, 1].real.item() == pytest.approx(.25)
    graph[field] = block.transpose(1, 2).contiguous()
    batch = Batch.from_data_list([graph])
    with pytest.raises(ValueError, match=field):
        reciprocal_head(batch, features(batch))


@pytest.mark.parametrize("field", ["dSon", "dSoff"])
def test_derivative_rows_cannot_move_between_crystals(reciprocal_head, field):
    left, right = derivative_site(), derivative_site()
    right[field][0, 0, 0] = .25
    batch = Batch.from_data_list([left, right])
    result = reciprocal_head(batch, features(batch))
    torch.testing.assert_close(result["dSK"][:, 0, 0, 0, 0].real, torch.tensor([0., .25]))

    left[field] = left[field][:-1]
    right[field] = torch.cat((right[field], right[field][-1:]))
    batch = Batch.from_data_list([left, right])
    with pytest.raises(ValueError, match=field):
        reciprocal_head(batch, features(batch))


@pytest.mark.parametrize("field", ["dSon", "dSoff"])
def test_single_crystal_derivative_rows_and_active_entries(reciprocal_head, field):
    graph = derivative_site()
    graph[field][:, -1] = float("nan")  # Inactive slots are padding.
    batch = Batch.from_data_list([graph])
    assert torch.isfinite(reciprocal_head(batch, features(batch))["dSK"]).all()
    assert torch.isnan(batch[field][:, -1]).all()

    graph[field][0, 0, 0] = float("inf")
    batch = Batch.from_data_list([graph])
    with pytest.raises(ValueError, match=field):
        reciprocal_head(batch, features(batch))
    graph[field] = graph[field][:-1]
    batch = Batch.from_data_list([graph])
    with pytest.raises(ValueError, match=field):
        reciprocal_head(batch, features(batch))
