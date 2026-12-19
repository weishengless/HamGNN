# SPDX-License-Identifier: GPL-3.0-only
"""Reference evaluation averages physical matrix errors once per crystal."""
from copy import deepcopy
from types import SimpleNamespace

import lightning.pytorch as pl
from lightning.pytorch.loggers import CSVLogger
import pytest
import torch
from torch_geometric.data import Data

from hamgnn.config.config_parsing import config_default_metric
from hamgnn.data.graph_data import graph_data_module
from hamgnn.models.Model import Model
from hamgnn.models.overlap_reference import OverlapReference
from hamgnn.utils.losses import RMSELoss, parse_metric_func


class _ZeroHead(torch.nn.Module):
    derivative = False
    calculate_band_energy = False

    def __init__(self):
        super().__init__()
        self.overlap_reference = OverlapReference("fixed", 0.)

    def forward(self, batch, features):
        assert batch.num_graphs == 1
        batch.hamiltonian = batch.Hon
        size = batch.reference_orbitals[0].sum()
        return dict(hamiltonian=torch.zeros_like(batch.Hon), sparsity_ratio=169 / size.square())


def _model():
    defaults = deepcopy(config_default_metric)
    return Model(torch.nn.Identity(), _ZeroHead(), parse_metric_func(defaults["losses"]),
                 parse_metric_func(defaults["metrics"]))


def _site(size, error, atoms=1):
    valid = torch.arange(13) < size
    block = (valid[:, None] & valid[None, :]).flatten() * error
    return Data(z=torch.ones(atoms, dtype=torch.long), pos=torch.zeros(atoms, 3),
                edge_index=torch.empty(2, 0, dtype=torch.long),
                reference_orbitals=valid.repeat(atoms, 1), Hon=block.repeat(atoms, 2, 1))


@pytest.mark.parametrize("sizes,atoms", [((1, 1, 1), (1, 1, 1)), ((1, 5, 5), (1, 1, 1)),
                                         ((1, 5, 5), (1, 2, 4))])
def test_default_mae_matches_serial_and_padded_gather(tmp_path, monkeypatch, sizes, atoms):
    graphs = [_site(n, error, count) for n, error, count in zip(sizes, (.25, 1., 1.75), atoms)]
    expected = {"test/loss/L1Loss_hamiltonian": 1., "test/metric/L1Loss_hamiltonian": 1.,
                "test/total_loss": 27.211}
    monkeypatch.setattr(Model, "_plot_prediction_vs_target", lambda *a, **kw: None)
    dm = graph_data_module(graphs, batch_size=3, num_workers=0, test_mode=True)
    trainer = pl.Trainer(accelerator="cpu", devices=1, logger=CSVLogger(str(tmp_path)),
                         enable_checkpointing=False, enable_progress_bar=False)
    serial, = trainer.test(_model(), datamodule=dm, verbose=False)
    assert serial == pytest.approx(expected)

    # Reproduce rank-major all_gather_object output, including a padded row 0.
    model = _model()
    dm.trainer = model.trainer = SimpleNamespace(
        lightning_module=model, world_size=2, logger=SimpleNamespace(log_dir=tmp_path)
    )
    batches = list(dm.test_dataloader())
    logs = {}
    monkeypatch.setattr(model, "log", lambda name, value, **kw: logs.update({name: float(value)}))
    gathered = []
    with torch.no_grad():
        for indices in ([0, 2], [1, 0]):
            model.on_test_epoch_start()
            for step, index in enumerate(indices):
                gathered.append(model.test_step(batches[index].clone(), step))
    assert not logs
    monkeypatch.setattr(model, "_gather_step_outputs", lambda _: gathered)
    model.on_test_epoch_end()
    assert logs == pytest.approx(serial)


@pytest.mark.parametrize("criterion", [torch.nn.L1Loss, torch.nn.MSELoss, RMSELoss])
def test_reference_denominator_counts_spins_sites_and_directed_pairs(criterion):
    model = _model()
    spec = dict(prediction="hamiltonian", target="hamiltonian", metric=criterion(), loss_weight=1.)
    model.losses = model.metrics = [spec]
    orbitals = torch.tensor([[True, False, False], [True, False, True]])
    edges = torch.tensor([[0, 1], [1, 0]])
    left, right = [torch.cat((orbitals, orbitals[i])) for i in edges]
    mask = (left[:, :, None] & right[:, None, :]).flatten(1)[:, None].expand(-1, 2, -1)
    predicted = (torch.arange(72).reshape(4, 2, 9).float() * mask).requires_grad_()
    target = torch.zeros_like(predicted)
    batch = dict(reference_orbitals=orbitals, edge_index=edges, hamiltonian=target)
    # No optional sparsity_ratio or output mask required.
    out = dict(hamiltonian=predicted)
    rows = []
    loss = model.calculate_loss(batch, out, "training", row_metrics=rows)
    model.log_metrics(batch, out, "validation", row_metrics=rows)
    expected = criterion()(predicted[mask], target[mask])
    torch.testing.assert_close(loss, expected)
    assert [v for _, v in rows] == pytest.approx([expected.item()] * 2)
    assert torch.isfinite(torch.autograd.grad(loss, predicted)[0]).all()


def test_legacy_logs_and_sparsity_correction_are_unchanged():
    model = _model()
    model.output_module.overlap_reference = None
    out = dict(hamiltonian=torch.tensor([0., 1.]), sparsity_ratio=2.)
    batch = dict(hamiltonian=torch.zeros(2))
    rows = []
    model.calculate_loss(batch, out, "training", row_metrics=rows)
    model.log_metrics(batch, out, "validation", row_metrics=rows)
    assert rows == [("training/L1Loss_hamiltonian", 1.), ("validation/L1Loss_hamiltonian", .5)]
