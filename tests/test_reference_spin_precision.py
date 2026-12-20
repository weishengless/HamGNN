# SPDX-License-Identifier: GPL-3.0-only
"""Magnetic cutoffs must be independent of batching and worker order."""
import pickle

import pytest
import torch

from hamgnn.data.graph_data import collate_reference_graphs
from test_reference_spectra import CHANNELS, head, site


def _worker_batch(rows):
    # Exercise PyG's worker-side allocation, returning the result through the pipe.
    return pickle.dumps(collate_reference_graphs(rows))


@pytest.fixture
def spin_head():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(121)
        return head(2, bands=False).eval()


def _splitting(model, batch):
    features = dict(node_attr=torch.ones(len(batch.z), CHANNELS.dim),
                    edge_attr=torch.ones(batch.edge_index.size(1), CHANNELS.dim))
    h = model(batch, features)["hamiltonian"]
    # Each crystal has one onsite row followed by two periodic edge rows.
    return (h[:, 0] - h[:, 1]).reshape(-1, 3, 169)


@pytest.mark.parametrize("cutoff, stored, other", [
    (.3, torch.float16, torch.float32),
    (.1, torch.float32, torch.float64),
])
@torch.no_grad()
def test_custom_cutoff_matches_single_crystal_in_mixed_batches(spin_head, cutoff, stored, other):
    spin_head.min_magnetic_moment = cutoff
    a, b = site(2, 2), site(2, 2)
    a.spin_length = torch.tensor([cutoff], dtype=stored)
    b.spin_length = b.spin_length.to(other)
    # The stored moment rounds upward and is strictly above the configured cutoff.
    assert a.spin_length.item() > cutoff
    single = _splitting(spin_head, collate_reference_graphs([a]))[0]
    for i, rows in enumerate(([a, b], [b, a])):
        mixed = _splitting(spin_head, collate_reference_graphs(rows))
        torch.testing.assert_close(mixed[i], single)
    assert single.abs().max() > 0


@pytest.mark.parametrize("workers", [1, 4])
@torch.no_grad()
def test_spin_threshold_and_splitting_are_independent_of_worker_order(workers, spin_head):
    a, b = site(2, 2), site(2, 2)
    a.spin_length = torch.tensor([.5], dtype=torch.float16)
    a.spin_vec = a.spin_vec.half()
    b.spin_length.fill_(.5001)
    b.spin_vec = torch.tensor([[.6, 0., .8]])
    expected = _splitting(spin_head, collate_reference_graphs([b]))[0]
    assert expected.abs().max() > 0
    loader = torch.utils.data.DataLoader([a, b, b, a], batch_size=2, num_workers=workers,
                                         collate_fn=_worker_batch)
    for i, payload in enumerate(loader):
        batch = pickle.loads(payload)
        delta = _splitting(spin_head, batch)
        torch.testing.assert_close(delta[1 - i], expected)
        assert delta[i].count_nonzero() == 0
        torch.testing.assert_close(batch.spin_length[1 - i], b.spin_length[0], atol=0., rtol=0.)
        torch.testing.assert_close(batch.spin_vec[1 - i], b.spin_vec[0], atol=0., rtol=0.)
    assert a.spin_length.dtype == a.spin_vec.dtype == torch.float16


def test_integer_collinear_spins_are_still_supported():
    a, b = site(2, 2), site(2, 2)
    a.spin_length = torch.tensor([1])
    a.spin_vec = torch.tensor([[0, 0, -1]])
    b.spin_length.fill_(.5001)
    batch = collate_reference_graphs([a, b])
    torch.testing.assert_close(batch.spin_length, torch.tensor([1., .5001]))
    torch.testing.assert_close(batch.spin_vec[:, 2], torch.tensor([-1., 1.]))
    assert a.spin_length.dtype == a.spin_vec.dtype == torch.long
