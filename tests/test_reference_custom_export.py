# SPDX-License-Identifier: GPL-3.0-only
"""Custom test loaders may deliver several crystal-major Hamiltonians per step."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from lightning.pytorch import Trainer
from lightning.pytorch.loggers import CSVLogger
from torch_geometric.loader import DataLoader

from hamgnn.models.Model import Model
from test_reference_inputs import dimer
from test_reference_spectra import CHANNELS, head, site


def _graph(index, labelled, ragged):
    data = dimer() if ragged and index == 1 else site()
    if ragged and index == 2:
        data.edge_index = data.edge_index[:, :0]
        for key in ("inv_edge_idx", "cell_shift", "nbr_shift", "Hoff0", "Sgoff", "Hoff", "Soff"):
            data[key] = data[key][:0]
    data.reference_unit = "eV" if index == 3 else "Hartree"
    data.node_attr = torch.zeros(len(data.z), CHANNELS.dim)
    data.edge_attr = torch.zeros(data.edge_index.size(1), CHANNELS.dim)
    data.Hon0[:, :, 0] = index + 1.
    data.Hoff0[:, :, 0] = index + .25
    if labelled:
        data.Hon[:, :, 0] = index + 11.
        data.Hoff[:, :, 0] = index + 10.25
    else:
        for key in ("Hon", "Hoff", "Son", "Soff"):
            del data[key]
    return data


@pytest.fixture(scope="module")
def matrix_head():
    output = head(5, bands=False)
    for p in output.parameters():
        torch.nn.init.zeros_(p)
    return output


@pytest.mark.parametrize("labelled", [False, True])
@pytest.mark.parametrize("ragged,offsets", [(False, [0, 3, 6, 9]), (True, [0, 3, 7, 8, 11])])
@torch.no_grad()
def test_custom_loader_crystal_slices(tmp_path, monkeypatch, matrix_head, labelled, ragged, offsets):
    graphs = [_graph(i, labelled, ragged) for i in range(len(offsets) - 1)]
    losses = [dict(metric=torch.nn.L1Loss(), prediction="hamiltonian", target="hamiltonian", loss_weight=1.)]
    model = Model(torch.nn.Identity(), matrix_head, losses, []).eval()
    monkeypatch.setattr(model, "log", lambda *a, **kw: None)
    monkeypatch.setattr(model, "_plot_prediction_vs_target", lambda *a, **kw: None)

    def export(batch_size):
        path = tmp_path / str(batch_size)
        model.trainer = SimpleNamespace(logger=SimpleNamespace(log_dir=path))
        model.on_test_epoch_start()
        for i, batch in enumerate(DataLoader(graphs, batch_size=batch_size)):
            model.test_step(batch, i)
        model.on_test_epoch_end()
        with np.load(path / "reference_units.npz", allow_pickle=False) as metadata:
            np.testing.assert_array_equal(metadata["hamiltonian_offsets"], offsets)
            assert metadata["reference_unit"].tolist() == [g.reference_unit for g in graphs]
        return {p.name: np.load(p) for p in path.glob("*.npy")}

    multi, single = export(3), export(1)
    assert set(multi) == set(single)
    assert ("target_hamiltonian.npy" in multi) == labelled
    for name, array in multi.items():
        for start, end in zip(offsets, offsets[1:]):
            np.testing.assert_array_equal(array[start:end], single[name][start:end])


def test_custom_loader_mae_weights_batches_equally(tmp_path, monkeypatch, matrix_head):
    isolated = _graph(2, labelled=True, ragged=True)
    pair = _graph(1, labelled=True, ragged=True)
    # One error-free row and four rows with unit error on every active entry.
    for key in ("Hon", "Hoff"):
        isolated[key] = isolated[key + "0"].clone()
        pair[key] = pair[key + "0"].clone()
        pair[key].view(-1, 2, 13, 13)[:, :, :5, :5] += 1.

    loss = dict(metric=torch.nn.L1Loss(), prediction="hamiltonian", target="hamiltonian", loss_weight=1.)
    model = Model(torch.nn.Identity(), matrix_head, [loss], [])
    monkeypatch.setattr(model, "_plot_prediction_vs_target", lambda *a, **kw: None)
    trainer = Trainer(accelerator="cpu", devices=1, logger=CSVLogger(str(tmp_path)),
                      enable_checkpointing=False, enable_progress_bar=False)
    # With two batches the first MAE is 4/5 and the last (one crystal) is zero.
    for size, expected in [(1, 1 / 3), (2, 2 / 5)]:
        loader = DataLoader([isolated, pair, isolated], batch_size=size)
        result, = trainer.test(model, dataloaders=loader, verbose=False)
        assert result["test/total_loss"] == pytest.approx(expected)


@pytest.mark.parametrize("field", ["pred", "target"])
def test_custom_loader_rejects_missing_matrix_rows(matrix_head, field):
    model = Model(torch.nn.Identity(), matrix_head, [], []).eval()
    batch = next(iter(DataLoader([site(), site()], batch_size=2)))
    values = {key: {"hamiltonian": np.zeros((6, 2, 169))} for key in ("pred", "target")}
    values[field]["hamiltonian"] = values[field]["hamiltonian"][:-1]
    with pytest.raises(ValueError, match="Hamiltonian rows"):
        model._collect_test_output(batch, values)
