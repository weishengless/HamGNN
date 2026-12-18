# SPDX-License-Identifier: GPL-3.0-only
"""Check LMDB lifetimes across the reference fit and Lightning data loaders."""
import pickle
from types import SimpleNamespace

import lmdb
import numpy as np
import pytest
import torch
from torch_geometric.data import Data

from hamgnn.data.graph_data import graph_data_module
from hamgnn.models.Model import Model
from hamgnn.models.overlap_reference import OverlapReference


def graph(value):
    return Data(
        z=torch.tensor([1]), pos=torch.zeros(1, 3), edge_index=torch.empty(2, 0, dtype=torch.long),
        cell_shift=torch.empty(0, 3, dtype=torch.long), inv_edge_idx=torch.empty(0, dtype=torch.long),
        reference_orbitals=torch.ones(1, 1, dtype=torch.bool), reference_unit="eV", h0_independent=True,
        Sgon=torch.ones(1, 1), Sgoff=torch.empty(0, 1), Hon0=torch.zeros(1, 1), Hoff0=torch.empty(0, 1),
        Hon=torch.full((1, 2, 1), float(value)), Hoff=torch.empty(0, 2, 1),
    )


def transform(data):
    data.Hon += 1.
    return data


def setup_data(tmp_path, workers, preload=0):
    path = str(tmp_path / "graphs.lmdb")
    with lmdb.open(path) as env, env.begin(write=True) as txn:
        txn.put(b"num_graphs", b"4")
        for index, value in enumerate([100., 1., 200., 5.]):
            txn.put(f"graph_{index}".encode(), pickle.dumps(graph(value)))
    split = str(tmp_path / "indices.npz")
    np.savez(split, train_idx=[3, 1], val_idx=[2], test_idx=[0])
    dm = graph_data_module(path, split_file=split, batch_size=2, num_workers=workers,
                           transform=transform, preload=preload, cache_size=2)
    dm.setup("fit")
    return dm


def start_fit(dm, reference, checkpoint=None):
    output = torch.nn.Module()
    output.derivative = False
    output.overlap_reference = reference
    model = Model(torch.nn.Identity(), output, losses=[], validation_metrics=[])
    model.trainer = SimpleNamespace(datamodule=dm, ckpt_path=checkpoint)
    model.on_fit_start()


@pytest.mark.parametrize("workers", [0, 1])
def test_lmdb_fit_then_sanity_train_validation_and_test(tmp_path, workers):
    dm = setup_data(tmp_path, workers)
    reference = OverlapReference()
    start_fit(dm, reference)
    assert dm.train_data.indices == [3, 1]
    assert reference.coefficient == pytest.approx(4.)
    assert dm.train_data.env is None and not dm.train_data.runtime_cache
    pickle.dumps(dm.train_data)  # Spawned workers cannot pickle a live LMDB environment.
    val_loader = dm.val_dataloader()
    assert next(iter(val_loader)).Hon[0, 0, 0] == 201.
    assert sorted(next(iter(dm.train_dataloader())).Hon[:, 0, 0].tolist()) == [2., 6.]
    assert next(iter(val_loader)).Hon[0, 0, 0] == 201.
    assert dm.train_data.env is dm.val_data.env is None
    dm.setup("test")
    assert next(iter(dm.test_dataloader())).Hon[0, 0, 0] == 101.
    dm.teardown("test")
    assert dm.get_dataset_length() == 4


def test_lmdb_fit_exception_releases_reader_and_preserves_preload(tmp_path):
    dm = setup_data(tmp_path, workers=0, preload=1)
    with pytest.raises(RuntimeError, match="abort"):
        with dm.reference_train_data() as train:
            assert train[0] is dm.train_data.preloaded_data[3]
            assert train[1].Hon[0, 0, 0] == 2.
            raise RuntimeError("abort")
    assert train.env is None
    assert dm.get_dataset_length() == 4
    with dm.reference_train_data() as retry:
        assert OverlapReference().fit(retry) == pytest.approx(4.)


@pytest.mark.parametrize("checkpoint", [None, "resume.ckpt"])
def test_lmdb_fixed_or_resumed_reference_skips_fit_but_prepares_loaders(tmp_path, checkpoint):
    dm = setup_data(tmp_path, workers=0)
    reference = OverlapReference("fixed", -1.) if checkpoint is None else OverlapReference()
    start_fit(dm, reference, checkpoint)
    assert reference.coefficient == (-1. if checkpoint is None else None)
    assert dm.train_data.env is None and not dm.train_data.runtime_cache
    assert next(iter(dm.val_dataloader())).Hon[0, 0, 0] == 201.
    assert len(next(iter(dm.train_dataloader())).Hon) == 2


def test_in_memory_split_is_returned_unchanged():
    dm = graph_data_module([graph(i) for i in range(4)], num_workers=0)
    dm.setup("fit")
    with dm.reference_train_data() as train:
        assert train is dm.train_data
    dm.val_data.indices = [dm.train_data.indices[0]]
    with pytest.raises(ValueError, match="disjoint"):
        with dm.reference_train_data():
            pass


def test_distributed_export_reorders_and_removes_padding(tmp_path):
    dm = graph_data_module([graph(i) for i in range(5)], batch_size=2, num_workers=0, test_mode=True)
    dm.setup("test")
    output = torch.nn.Module()
    output.derivative = False
    output.overlap_reference = OverlapReference("fixed", 0.)
    model = Model(torch.nn.Identity(), output, [], [])
    dm.trainer = model.trainer = SimpleNamespace(
        lightning_module=model, world_size=2, logger=SimpleNamespace(log_dir=tmp_path)
    )
    loader = dm.test_dataloader()
    assert loader.batch_size == 1
    batches = list(loader)
    # Two rank-local lists after a padded strided sampler and all-gather.
    for index in [0, 2, 4, 1, 3, 0]:
        batch = batches[index]
        model._collect_test_output(batch, {"pred": {"hamiltonian": batch.Hon.numpy()}, "target": None})
    model.on_test_epoch_end()
    values = np.load(tmp_path / "prediction_hamiltonian.npy")
    np.testing.assert_array_equal(values[:, 0, 0], np.arange(5))
