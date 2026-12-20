# SPDX-License-Identifier: GPL-3.0-only
"""Preserve crystal boundaries when splitting reciprocal-space inputs."""
import pytest
import torch
from torch_geometric.data import Batch

from hamgnn.models.overlap_reference import OverlapReference
from test_reference_inputs import dimer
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


def derivative_site():
    graph = site()
    graph.dSon = torch.zeros(1, 169, 3)
    graph.dSoff = torch.zeros(2, 169, 3)
    return graph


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
