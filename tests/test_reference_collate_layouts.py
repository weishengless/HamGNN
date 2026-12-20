# SPDX-License-Identifier: GPL-3.0-only
"""Mix the supported single-crystal layouts before PyG batches the rows."""
from itertools import permutations

import pytest
import torch

from hamgnn.data.graph_data import collate_reference_graphs
from test_reference_inputs import dimer
from test_reference_spectra import features, head, site


def test_mixed_count_layouts_use_one_integer_per_crystal():
    graphs = [site(), dimer(), site()]
    counts = [1, torch.tensor(2, dtype=torch.int32), torch.tensor([1])]
    for graph, count in zip(graphs, counts):
        graph.node_counts = count
    for order in permutations(graphs):
        batch = collate_reference_graphs(order)
        torch.testing.assert_close(batch.node_counts, batch.ptr.diff())
    for graph, count in zip(graphs, counts):
        assert graph.node_counts is count


@pytest.mark.parametrize("count", [True, 1., torch.tensor(1.), torch.tensor([[1]]), 2])
def test_count_normalization_does_not_cast_invalid_values(count):
    graph = site()
    graph.node_counts = count
    with pytest.raises(ValueError, match="node_counts"):
        collate_reference_graphs([site(), graph])


def derivative_graphs():
    graphs = [site(), dimer(), site()]
    layouts = [(169, 3), (13, 13, 3), (507,)]
    for i, graph in enumerate(graphs):
        graph.dSon = torch.zeros(len(graph.z), 169, 3)
        graph.dSoff = torch.zeros(graph.edge_index.size(1), 169, 3)
        graph.dSon[:, 0, 1] = i + .25
        graph.dSoff[:, 0, 2] = i + .5
        graph.dSon = graph.dSon.reshape(len(graph.z), *layouts[i])
        graph.dSoff = graph.dSoff.reshape(graph.edge_index.size(1), *layouts[(i + 1) % 3])
    return graphs


@torch.no_grad()
def test_mixed_derivative_layouts_preserve_components_and_slices():
    graphs = derivative_graphs()
    originals = [(g.dSon, g.dSoff) for g in graphs]
    for order in permutations(graphs):
        batch = collate_reference_graphs(order)
        for field, axis in (("dSon", "z"), ("dSoff", "edge_index")):
            expected = torch.cat([g[field].reshape(-1, 169, 3) for g in order])
            torch.testing.assert_close(batch[field], expected)
            torch.testing.assert_close(batch._slice_dict[field], batch._slice_dict[axis])
    for graph, (on, off) in zip(graphs, originals):
        assert graph.dSon is on and graph.dSoff is off

    batch = collate_reference_graphs(graphs)
    model = head(5, reciprocal=True)
    result = model(batch, features(batch))
    assert result["orbital_counts"].tolist() == [5, 10, 5]
    torch.testing.assert_close(result["dSK"][:, 0, 0, 0, 1].real, torch.tensor([.25, 1.25, 2.25]))


def _worker_result(graphs):
    batch = collate_reference_graphs(graphs)
    return (batch.node_counts.tolist(), batch.dSon[:, 0, 1].tolist(), batch.dSoff[:, 0, 2].tolist())


def test_worker_handles_mixed_counts_and_derivative_shapes_together():
    graphs = derivative_graphs()
    graphs[0].node_counts = 1
    graphs[1].node_counts = torch.tensor(2)
    loader = torch.utils.data.DataLoader(graphs, batch_size=3, num_workers=1, collate_fn=_worker_result)
    assert next(iter(loader)) == ([1, 2, 1], [.25, 1.25, 1.25, 2.25], [.5, .5, 1.5, 1.5, 2.5, 2.5])


@pytest.mark.parametrize("key", ["dSon", "dSoff"])
@pytest.mark.parametrize("fault", ["axis", "rows"])
def test_derivative_normalization_rejects_malformed_inputs(key, fault):
    graph = derivative_graphs()[0]
    block = graph[key].reshape(-1, 169, 3)
    graph[key] = block.transpose(1, 2).contiguous() if fault == "axis" else block[:-1]
    with pytest.raises(ValueError, match=key):
        collate_reference_graphs([graph])
