# SPDX-License-Identifier: GPL-3.0-only
"""Choose the physical overlap independently for each crystal before PyG collation."""
import pickle

import lmdb
import numpy as np
import pytest
import torch
from torch.utils.data import RandomSampler
from torch_geometric.data import Batch
from torch_geometric.loader import DataLoader

from hamgnn.data.graph_data import graph_data_module
from test_reference_spectra import features, head, site


def graphs():
    a, b = site(2, 2), site(2, 2)
    del a.Son, a.Soff
    b.Son[0, 14] = 2.
    for i, g in enumerate((a, b)):
        g.crystal_id = torch.tensor([i])
    return [a, b]


def dataset(rows, storage, path):
    if storage == "memory":
        return rows
    if storage == "npz":
        np.savez(path, graph=dict(enumerate(rows)))
    else:
        with lmdb.open(str(path)) as db, db.begin(write=True) as txn:
            txn.put(b"num_graphs", b"2")
            for i, graph in enumerate(rows):
                txn.put(f"graph_{i}".encode(), pickle.dumps(graph))
    return str(path)


@pytest.fixture(scope="module")
def zero_head():
    model = head(2, reciprocal=True)
    for parameter in model.parameters():
        torch.nn.init.zeros_(parameter)
    return model


@pytest.mark.parametrize("storage", ["memory", "npz", "lmdb"])
@torch.no_grad()
def test_shuffled_mixed_overlaps_match_both_individual_spectra(tmp_path, storage, zero_head):
    rows = graphs()
    source = dataset(rows, storage, tmp_path / f"graphs.{storage}")
    dm = graph_data_module(source, train_ratio=1., val_ratio=0., batch_size=2, preload=2,
                           num_workers=0, reference_enabled=True)
    dm.setup("fit")
    loader = dm.train_dataloader()
    assert isinstance(loader.sampler, RandomSampler)

    def solve(batch):
        output = zero_head(batch, features(batch))
        return output["band_energy"], batch.band_energy

    singles = [solve(Batch.from_data_list([g])) for g in rows]
    assert [s[0][1, 0].item() for s in singles] == pytest.approx([1., .5])
    orders = set()
    for seed in range(16):
        loader.sampler.generator = torch.Generator().manual_seed(seed)
        batch = next(iter(loader))
        order = tuple(batch.crystal_id.tolist())
        orders.add(order)
        for result, individual in zip(solve(batch), zip(*singles)):
            # Each spin contains the crystals in batch order.
            expected = torch.stack([individual[i].view(2, 2, 2) for i in order], dim=1)
            torch.testing.assert_close(result, expected.reshape(-1, 2))
        if len(orders) == 2:
            break
    assert orders == {(0, 1), (1, 0)}
    original = next(g for g in dm.train_data if g.crystal_id.item() == 0)
    assert "Son" not in original and "Soff" not in original
    dm.teardown("fit")


@pytest.mark.parametrize("stage", ["train", "val", "test"])
@pytest.mark.parametrize("missing", ["Son", "Soff", "dSon", "dSoff"])
def test_reject_partial_overlaps_before_any_reference_loader_collates(stage, missing):
    a, b = graphs()
    if missing.startswith("d"):
        b.dSon = torch.zeros(1, 169, 3)
        b.dSoff = torch.zeros(2, 169, 3)
    del b[missing]
    dm = graph_data_module([a, b], batch_size=2, num_workers=0, reference_enabled=True)
    setattr(dm, stage + "_data", [a, b])
    loader = getattr(dm, stage + "_dataloader")()
    with pytest.raises(ValueError, match="Son.*Soff"):
        list(loader)


def test_optional_overlap_layouts_and_worker_collation():
    dm = graph_data_module(graphs(), num_workers=0, reference_enabled=True)
    dm.setup("fit")
    collate = pickle.loads(pickle.dumps(dm.train_dataloader().collate_fn))
    a, b = graphs()
    b.Son, b.Soff = b.Son[:, None], b.Soff[:, None]
    assert collate([a, b]).Son[:, 14].tolist() == [1., 2.]
    assert b.Son.shape == (1, 1, 169)
    assert "Son" not in collate([a, a])
    b.dSon, b.dSoff = torch.zeros(1, 169, 3), torch.zeros(2, 169, 3)
    for order in ([a, b], [b, a]):
        with pytest.raises(ValueError, match="dSon.*dSoff"):
            collate(order)
    dm.reference_enabled = False
    assert isinstance(dm.train_dataloader(), DataLoader)
