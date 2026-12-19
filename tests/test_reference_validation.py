# SPDX-License-Identifier: GPL-3.0-only
"""Reference validation must select checkpoints using each held-out crystal once."""
from types import SimpleNamespace

import lightning.pytorch as pl
from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
import numpy as np
import pytest
import torch
from torch.utils.data import DistributedSampler
from torch_geometric.loader import DataLoader

from hamgnn.data.graph_data import graph_data_module
from hamgnn.models.Model import Model
from test_reference_metrics import _model, _site, _ZeroHead


EXPECTED = {"validation/loss/L1Loss_hamiltonian": 1., "validation/metric/L1Loss_hamiltonian": 1.,
            "validation/total_loss": 27.211, "validation_total_loss": 27.211}


def _data(tmp_path):
    graphs = [_site(1, 2.), _site(1, .25), _site(5, 1., 2), _site(5, 1.75, 4), _site(1, 8.)]
    split = tmp_path / "indices.npz"
    np.savez(split, train_idx=[0], val_idx=[1, 2, 3], test_idx=[4])
    return graph_data_module(graphs, batch_size=1, val_batch_size=3, split_file=str(split), num_workers=0)


class _ConstantHead(_ZeroHead):
    def __init__(self):
        super().__init__()
        self.scale = torch.nn.Parameter(torch.ones(()))

    def forward(self, batch, features):
        result = super().forward(batch, features)
        result["hamiltonian"] = self.scale * result["hamiltonian"]
        return result


def test_validate_and_fit_monitor_the_same_held_out_structures(tmp_path, monkeypatch):
    monkeypatch.setattr(Model, "_plot_prediction_vs_target", lambda *a, **kw: None)
    checkpoint = ModelCheckpoint(dirpath=tmp_path, monitor="validation/total_loss",
                                 filename="{epoch}-{validation_total_loss:.6f}")
    early = EarlyStopping(monitor="training/total_loss")
    trainer = pl.Trainer(accelerator="cpu", devices=1, logger=CSVLogger(str(tmp_path)),
                         max_epochs=1, callbacks=[checkpoint, early], enable_progress_bar=False)
    model = _model()
    model.output_module = _ConstantHead()
    data = _data(tmp_path)
    result, = trainer.validate(model, datamodule=data, verbose=False)
    assert result == pytest.approx(EXPECTED)
    assert data.val_dataloader().batch_size == 1
    trainer.fit(model, datamodule=data)
    assert checkpoint.best_model_score.item() == pytest.approx(27.211)
    assert f"validation_total_loss={checkpoint.best_model_score.item():.6f}" in checkpoint.best_model_path
    assert early.best_score.item() == pytest.approx(2 * 27.211)


@pytest.mark.parametrize("standalone", [False, True])
@torch.no_grad()
def test_distributed_validation_deduplicates_metrics_and_plots(tmp_path, monkeypatch, standalone):
    data, model = _data(tmp_path), _model()
    data.trainer = model.trainer = SimpleNamespace(lightning_module=model, world_size=2, sanity_checking=False)
    data.setup("validate")
    dataset = data.val_data if standalone else data.val_dataloader().dataset
    logs, plotted, gathered = {}, [], []
    monkeypatch.setattr(model, "log", lambda name, value, **kw: logs.update({name: float(value)}))
    monkeypatch.setattr(model, "_plot_prediction_vs_target", lambda rows, mode: plotted.extend(rows))
    for rank in (0, 1):
        sampler = DistributedSampler(dataset, num_replicas=2, rank=rank, shuffle=False)
        loader = DataLoader(dataset, batch_size=1, sampler=sampler)
        model.trainer.val_dataloaders = loader
        model.on_validation_epoch_start()
        for step, batch in enumerate(loader):
            if rank == step == 1:
                # Make the sampler's second copy of row 0 distinguishable.
                batch.Hon *= 100.
            gathered.append(model.validation_step(batch, step))
    assert not logs
    monkeypatch.setattr(model, "_gather_step_outputs", lambda _: gathered)
    model.on_validation_epoch_end()
    assert logs == pytest.approx(EXPECTED)
    assert [row["target"]["hamiltonian"][0, 0, 0] for row in plotted] == [.25, 1., 1.75]
    assert not model.validation_step_outputs


@torch.no_grad()
def test_untagged_padded_batches_require_identifiable_crystals(tmp_path):
    data, model = _data(tmp_path), _model()
    data.setup("validate")
    sampler = DistributedSampler(data.val_data, num_replicas=2, rank=0, shuffle=False)
    loader = DataLoader(data.val_data, batch_size=2, sampler=sampler)
    model.trainer = SimpleNamespace(world_size=2, val_dataloaders=loader)
    batch = next(iter(loader))
    with pytest.raises(ValueError, match="batch_size=1"):
        model.validation_step(batch, 0)

    model.output_module.overlap_reference = None
    assert model._validation_row(batch, 0) is None
    assert data.val_dataloader().batch_size == 3
