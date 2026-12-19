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


@pytest.mark.parametrize("key, indices, error", [
    ("train_idx", [0, -1], "0 <= index"),
    ("val_idx", [3], "0 <= index"),
    ("test_idx", [0, 0], "duplicate"),
    ("val_idx", [2, 2], "duplicate"),
    ("train_idx", [1, 1, 2], "disjoint"),
    ("train_idx", [1, 2], "disjoint"),
    ("test_idx", [1], "disjoint"),
    ("test_idx", [2], "disjoint"),
    ("train_idx", [True], "integer"),
    ("train_idx", [1.0], "integer"),
    ("val_idx", [[2]], "one-dimensional"),
    ("test_idx", 0, "one-dimensional"),
    ("test_idx", None, "missing"),
])
def test_explicit_split_rejects_invalid_rows_in_all_partitions(tmp_path, key, indices, error):
    split = tmp_path / "bad.npz"
    rows = dict(train_idx=[1], val_idx=[2], test_idx=[0])
    if indices is None:
        del rows[key]
    else:
        rows[key] = indices
    np.savez(split, **rows)
    dm = graph_data_module([graph(i) for i in range(3)], split_file=str(split))
    with pytest.raises(ValueError, match=error):
        dm.setup("fit")


def test_legacy_training_repeats_are_not_allowed_in_reference_scan(tmp_path):
    from hamgnn.main import prepare_dataset

    path = str(tmp_path / "graphs.npz")
    split = str(tmp_path / "indices.npz")
    np.savez(path, graph={i: graph(i) for i in range(4)})
    np.savez(split, train_idx=[0, 0, 1], val_idx=[2], test_idx=[3])
    config = SimpleNamespace(
        setup=SimpleNamespace(stage="fit"),
        dataset_params=SimpleNamespace(graph_data_path=path, split_file=split, preload=3,
                                       train_ratio=.5, val_ratio=.25, test_ratio=.25,
                                       batch_size=3, num_workers=0),
        output_nets=SimpleNamespace(HamGNN_out=SimpleNamespace(overlap_reference=None)),
    )
    legacy = prepare_dataset(config)
    legacy.setup("fit")
    assert legacy.train_data.indices == [0, 0, 1]
    assert sorted(next(iter(legacy.train_dataloader())).Hon[:, 0, 0].tolist()) == [0., 0., 1.]
    with pytest.raises(ValueError, match="train_idx contains duplicate"):
        with legacy.reference_train_data():
            pytest.fail("repeated rows reached the reference scan")

    # The CLI has the option before a trainer is attached. A custom Lightning
    # loop may instead provide it through the output head during setup.
    head = config.output_nets.HamGNN_out
    head.overlap_reference = {"mode": "fit"}
    custom = graph_data_module(path, split_file=split, preload=3)
    custom.trainer = SimpleNamespace(lightning_module=SimpleNamespace(output_module=head))
    for dm in (prepare_dataset(config), custom):
        dm.transform = lambda g: pytest.fail("duplicate row reached preload")
        with pytest.raises(ValueError, match="train_idx contains duplicate"):
            dm.setup("fit")


@pytest.mark.parametrize("fmt", ["npz", "lmdb"])
def test_negative_alias_fails_before_preload(tmp_path, fmt):
    path = str(tmp_path / f"graphs.{fmt}")
    if fmt == "npz":
        np.savez(path, graph={i: graph(i) for i in range(3)})
    else:
        with lmdb.open(path) as env, env.begin(write=True) as txn:
            txn.put(b"num_graphs", b"3")
            for i in range(3):
                txn.put(f"graph_{i}".encode(), pickle.dumps(graph(i)))
    split = str(tmp_path / "indices.npz")
    np.savez(split, train_idx=[0, -1], val_idx=[2], test_idx=[1])
    dm = graph_data_module(path, split_file=split, preload=2,
                           transform=lambda g: pytest.fail("unexpected graph read"))
    with pytest.raises(ValueError, match="0 <= index"):
        dm.setup("fit")
    # Old archives encode an empty Python list as float64.
    np.savez(split, train_idx=[1, 0], val_idx=[2], test_idx=[])
    dm.transform = None
    dm.setup("fit")
    assert dm.train_data.indices == [1, 0]


def _export_model(tmp_path, world_size, bands=False):
    dm = graph_data_module([graph(i) for i in range(3)], batch_size=2, num_workers=0, test_mode=True)
    dm.setup("test")
    output = torch.nn.Module()
    output.derivative = False
    output.overlap_reference = OverlapReference("fixed", 0., residual_unit="eV")
    output.calculate_band_energy = bands
    model = Model(torch.nn.Identity(), output, [], [])
    dm.trainer = model.trainer = SimpleNamespace(
        lightning_module=model, world_size=world_size, logger=SimpleNamespace(log_dir=tmp_path)
    )
    return model, dm


@pytest.mark.parametrize("world_size,batch_size", [(1, 1), (1, 2), (2, 2)])
def test_band_export_is_crystal_major_with_offsets_and_k_points(tmp_path, world_size, batch_size):
    model, dm = _export_model(tmp_path, world_size, bands=True)
    dm.test_batch_size = batch_size
    loader = dm.test_dataloader()
    assert loader.batch_size == 1
    batches = list(loader)
    for i in ([0, 2, 1, 0] if world_size == 2 else range(3)):
        batch = batches[i]
        batch.k_vecs = torch.full((1, 2, 3), float(i))
        bands = np.repeat([[10 * i, 10 * i], [10 * i + 1, 10 * i + 1]], i + 1, axis=0)
        model._collect_test_output(batch, {"pred": {"band_energy": bands}, "target": None})
    model.on_test_epoch_end()
    energies = np.load(tmp_path / "prediction_band_energy.npy")
    np.testing.assert_array_equal(energies[:, 0], [0, 1, 10, 10, 11, 11, 20, 20, 20, 21, 21, 21])
    np.testing.assert_array_equal(np.load(tmp_path / "prediction_band_offsets.npy"), [0, 2, 6, 12])
    k = np.load(tmp_path / "prediction_k_vecs.npy")
    assert k.shape == (3, 2, 3)
    np.testing.assert_array_equal(k[:, 0, 0], [0, 1, 2])


def test_reference_serial_matrix_evaluation_uses_one_structure_per_batch(tmp_path):
    model, dm = _export_model(tmp_path, 1)
    loader = dm.test_dataloader()
    assert loader.batch_size == 1
    assert [batch.num_graphs for batch in loader] == [1, 1, 1]
    model.output_module.overlap_reference = None
    model.output_module.calculate_band_energy = True
    assert dm.test_dataloader().batch_size == 2


def test_distributed_labelled_metrics_exclude_sampler_copies(tmp_path, monkeypatch):
    model, dm = _export_model(tmp_path, 2)
    model.losses = [dict(metric=torch.nn.L1Loss(), prediction="hamiltonian",
                         target="hamiltonian", loss_weight=2.)]
    model.metrics = [dict(metric=torch.nn.MSELoss(), prediction="hamiltonian", target="hamiltonian")]
    logs = {}

    def predict(batch):
        batch.hamiltonian = batch.Hon
        return {"hamiltonian": torch.zeros_like(batch.Hon)}

    monkeypatch.setattr(model, "forward", predict)
    monkeypatch.setattr(model, "log", lambda name, value, **kw: logs.update({name: float(value)}))
    monkeypatch.setattr(model, "_plot_prediction_vs_target", lambda *a, **kw: None)
    batches = list(dm.test_dataloader())
    gathered = []
    with torch.no_grad():
        for rank_rows in ([0, 2], [1, 0]):
            model.on_test_epoch_start()
            for step, i in enumerate(rank_rows):
                batch = batches[i].clone()
                if step and i == 0:
                    # A padded copy may sample different random k-points.
                    batch.Hon.fill_(99.)
                gathered.append(model.test_step(batch, step))
    assert not logs
    monkeypatch.setattr(model, "_gather_step_outputs", lambda _: gathered)
    model.on_test_epoch_end()
    assert logs == pytest.approx({"test/loss/L1Loss_hamiltonian": 1., "test/total_loss": 2.,
                                  "test/metric/MSELoss_hamiltonian": 5. / 3})
    np.testing.assert_array_equal(np.load(tmp_path / "target_hamiltonian.npy")[:, 0, 0], [0., 1., 2.])


@pytest.mark.parametrize("invalid", ["prediction", "target"])
def test_missing_band_edge_fails_only_for_requested_gap(tmp_path, invalid):
    model, _ = _export_model(tmp_path, 1, bands=True)
    model.losses = [dict(metric=torch.nn.L1Loss(), target="band_gap", prediction="band_gap", loss_weight=1.)]
    model.metrics = model.losses
    pred = dict(band_gap=torch.zeros(2), band_gap_valid=torch.tensor([True, True]))
    target = {k: v.clone() for k, v in pred.items()}
    broken = pred if invalid == "prediction" else target
    broken["band_gap_valid"][1] = False
    broken["band_gap"][1] = torch.nan
    with pytest.raises(ValueError, match="occupied and an empty band"):
        model.calculate_loss(target, pred, "training")
    with pytest.raises(ValueError, match="occupied and an empty band"):
        model.log_metrics(target, pred, "test")


def test_ragged_wavefunction_loss_excludes_padding_and_its_gradient(tmp_path):
    model, _ = _export_model(tmp_path, 1, bands=True)
    model.losses = [dict(metric=torch.nn.MSELoss(), target="wavefunction",
                         prediction="wavefunction", loss_weight=1.)]
    model.metrics = model.losses
    psi = torch.ones(4, 2, 2, 3, requires_grad=True)
    truth = torch.zeros_like(psi)
    truth[::2, :, 1:, :] = torch.nan
    truth[::2, :, :, 2:] = torch.nan
    pred = dict(wavefunction=psi, band_counts=torch.tensor([1, 2]), orbital_counts=torch.tensor([2, 3]))
    target = dict(wavefunction=truth)
    metrics = []
    loss = model.calculate_loss(target, pred, "training", row_metrics=metrics)
    model.log_metrics(target, pred, "test", row_metrics=metrics)
    assert [v for _, v in metrics] == [1., 1.]
    loss.backward()
    assert torch.equal(psi.grad != 0, truth.isfinite())
    arrays, labels = model._labelled_arrays(target, pred)
    assert arrays["wavefunction"].size == 2 * 2 * (2 + 6)
    assert np.isfinite(labels["wavefunction"]).all()
