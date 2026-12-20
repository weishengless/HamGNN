# SPDX-License-Identifier: GPL-3.0-only
"""A worker must not round a magnetic site down to the nonmagnetic cutoff."""
import pickle

import pytest
import torch

from hamgnn.data.graph_data import collate_reference_graphs
from test_reference_spectra import CHANNELS, head, site


def _worker_batch(rows):
    # Exercise PyG's worker-side allocation, returning the result through the pipe.
    return pickle.dumps(collate_reference_graphs(rows))


@pytest.mark.parametrize("workers", [1, 4])
@torch.no_grad()
def test_spin_threshold_and_splitting_are_independent_of_worker_order(workers):
    a, b = site(2, 2), site(2, 2)
    a.spin_length = torch.tensor([.5], dtype=torch.float16)
    a.spin_vec = a.spin_vec.half()
    b.spin_length.fill_(.5001)
    b.spin_vec = torch.tensor([[.6, 0., .8]])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(121)
        model = head(2, bands=False).eval()

    def splitting(batch):
        features = dict(node_attr=torch.ones(len(batch.z), CHANNELS.dim),
                        edge_attr=torch.ones(batch.edge_index.size(1), CHANNELS.dim))
        h = model(batch, features)["hamiltonian"]
        # Each crystal has one onsite row followed by two periodic edge rows.
        return (h[:, 0] - h[:, 1]).reshape(-1, 3, 169)

    expected = splitting(collate_reference_graphs([b]))[0]
    assert expected.abs().max() > 0
    loader = torch.utils.data.DataLoader([a, b, b, a], batch_size=2, num_workers=workers,
                                         collate_fn=_worker_batch)
    for i, payload in enumerate(loader):
        batch = pickle.loads(payload)
        delta = splitting(batch)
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
