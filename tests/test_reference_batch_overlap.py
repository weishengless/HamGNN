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

from hamgnn.data.graph_data import collate_reference_graphs, graph_data_module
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


def _collated_blocks(rows):
    # Inspect the worker's actual PyG result, returning plain values to the parent.
    batch = collate_reference_graphs(rows)
    return {key: (str(batch[key].dtype), batch[key].tolist())
            for key in ("Son", "Soff", "Sgon", "Sgoff", "dSon", "dSoff", "Hon0", "Hoff0", "Hon", "Hoff")}


@pytest.mark.parametrize("low,high,value", [
    (torch.float16, torch.float32, .9998),
    (torch.float32, torch.float64, .99999998),
])
def test_worker_preserves_precision_in_both_orders(low, high, value):
    a, b = site(2, 2), site(2, 2)
    del a.Son, a.Soff
    for graph, dtype in ((a, low), (b, high)):
        for key in ("Sgon", "Sgoff", "Hon0", "Hoff0", "Hon", "Hoff"):
            graph[key] = graph[key].to(dtype)
        graph.dSon = torch.zeros(1, 169, 3, dtype=dtype)
        graph.dSoff = torch.zeros(2, 169, 3, dtype=dtype)
    b.Son, b.Soff = b.Son.to(high), b.Soff.to(high)
    b.Son[0, 1] = b.Son[0, 13] = value
    b.dSoff[0, 0, 1] = value
    loader = torch.utils.data.DataLoader([a, b, b, a], batch_size=2, num_workers=1,
                                         collate_fn=_collated_blocks)
    batches = list(loader)
    assert batches == [_collated_blocks([a, b]), _collated_blocks([b, a])]
    for i, blocks in enumerate(batches):
        assert all(dtype == str(high) for dtype, _ in blocks.values())
        assert blocks["Son"][1][1 - i][1] == b.Son[0, 1].item() < 1.
    assert a.Sgon.dtype == low and "Son" not in a


@pytest.mark.parametrize("field", ["Son", "Soff", "Sgon", "Sgoff", "dSon", "dSoff", "Hon0", "Hoff0", "Hon", "Hoff"])
def test_promotion_cannot_hide_an_integer_block(field):
    a, b = graphs()
    for graph in (a, b):
        graph.dSon, graph.dSoff = torch.zeros(1, 169, 3), torch.zeros(2, 169, 3)
    b[field] = b[field].long()
    with pytest.raises(ValueError, match=field):
        collate_reference_graphs([a, b])
