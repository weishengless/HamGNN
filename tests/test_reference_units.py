# SPDX-License-Identifier: GPL-3.0-only
"""Energy objectives use the checkpoint unit. Exported arrays retain graph units."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch_geometric.data import Batch

from hamgnn.models.Model import Model
from hamgnn.models.overlap_reference import HARTREE_TO_EV, OverlapReference
from hamgnn.utils.losses import RMSELoss
from test_reference_spectra import CHANNELS, head, site


@pytest.mark.parametrize("training_unit", ["Hartree", "eV"])
@pytest.mark.parametrize("field", ["hamiltonian", "band_energy", "band_gap"])
@pytest.mark.parametrize("metric", [torch.nn.L1Loss, torch.nn.MSELoss, RMSELoss])
def test_objectives_and_gradients_follow_restored_unit(training_unit, field, metric):
    other = "eV" if training_unit == "Hartree" else "Hartree"
    output = torch.nn.Module()
    output.derivative = False
    ref = output.overlap_reference = OverlapReference("fixed", 0., residual_unit=other)
    saved = OverlapReference("fixed", 0., unit=other, residual_unit=training_unit)
    ref.load_state_dict(saved.state_dict())
    spec = dict(prediction=field, target=field, metric=metric(), loss_weight=2.)
    module = Model(torch.nn.Identity(), output, [spec], [spec])

    # A nonzero physical baseline, label and residual expose one-sided conversions.
    x = torch.tensor([1., 3.], requires_grad=True)
    expected = metric()(x + 4., torch.full_like(x, 3.))
    expected_grad, = torch.autograd.grad(2. * expected, x)
    for unit in ("Hartree", "eV"):
        scale = {"Hartree": HARTREE_TO_EV, "eV": 1.}
        factor = scale[training_unit] / scale[unit]
        # Mixed FP64 label storage and FP32 outputs must support MSE backward.
        label_dtype = torch.float64 if field == "hamiltonian" else x.dtype
        batch = {field: torch.full_like(x, 3. * factor, dtype=label_dtype), "reference_unit": unit}
        pred = {field: (x + 4.) * factor}
        rows = []
        loss = module.calculate_loss(batch, pred, "training", row_metrics=rows)
        module.log_metrics(batch, pred, "validation", row_metrics=rows)
        assert [v for _, v in rows] == pytest.approx([expected.item()] * 2)
        torch.testing.assert_close(loss, 2. * expected)
        torch.testing.assert_close(torch.autograd.grad(loss, x)[0], expected_grad)
        _, labels = module._labelled_arrays(batch, pred)
        np.testing.assert_array_equal(labels[field], batch[field].numpy())
        assert labels[field].dtype == batch[field].numpy().dtype


@torch.no_grad()
def test_mixed_units_plots_and_distributed_exports(tmp_path, monkeypatch):
    output = head(2)
    for parameter in output.parameters():
        parameter.zero_()
    fields = ("hamiltonian", "band_energy", "band_gap")
    specs = [dict(metric=torch.nn.L1Loss(), prediction=k, target=k, loss_weight=1.) for k in fields]
    module = Model(torch.nn.Identity(), output, specs, specs).eval()
    plots, logs = {}, {}
    experiment = SimpleNamespace(add_figure=lambda name, fig, **kw: plots.update({name: fig}))
    logger = SimpleNamespace(log_dir=tmp_path, experiment=experiment)
    module.trainer = SimpleNamespace(logger=logger, global_step=0, sanity_checking=False)
    monkeypatch.setattr("hamgnn.models.Model.scatter_plot", lambda pred, target: (pred, target))
    monkeypatch.setattr(module, "log", lambda name, value, **kw: logs.update({name: float(value)}))

    def graph(unit, labelled=True):
        data = site(2, 2)
        data.node_attr = torch.zeros(1, CHANNELS.dim)
        data.edge_attr = torch.zeros(2, CHANNELS.dim)
        data.Hon[:, :, 14] = 3.  # Physical predicted gap 1 Ha, target 3 Ha.
        data.reference_unit = unit
        if unit == "eV":
            data.Hon0 *= HARTREE_TO_EV
            data.Hon *= HARTREE_TO_EV
        if not labelled:
            for key in ("Hon", "Hoff", "Son", "Soff"):
                del data[key]
        return Batch.from_data_list([data])

    units = ["Hartree", "eV", "Hartree"]
    for i, unit in enumerate(units):
        module.validation_step(graph(unit), i)
    module.on_validation_epoch_end()
    for labelled in (True, False):
        logger.log_dir = tmp_path / str(labelled)
        module.on_test_epoch_start()
        # Rank-major gather, with the sampler's extra copy of crystal 0.
        for step, i in enumerate((0, 2, 1, 0)):
            batch = graph(units[i], labelled)
            batch.hamgnn_export_row = torch.tensor([i])
            module.test_step(batch, step)
        module.on_test_epoch_end()
        with np.load(logger.log_dir / "reference_units.npz", allow_pickle=False) as metadata:
            assert metadata["reference_unit"].tolist() == units
            assert metadata["residual_unit"].item() == "Hartree"
            np.testing.assert_array_equal(metadata["hamiltonian_offsets"], [0, 3, 6, 9])
        for kind in ("prediction", "target") if labelled else ("prediction",):
            for field in fields if labelled else fields[:2]:
                raw = np.load(logger.log_dir / f"{kind}_{field}.npy").reshape(3, -1)
                assert raw[0].max() == pytest.approx(1. if kind == "prediction" else 3.)
                np.testing.assert_allclose(raw[1], raw[0] * HARTREE_TO_EV, atol=1e-5)
                np.testing.assert_allclose(raw[2], raw[0])

    for mode in ("validation", "test"):
        for field, mae in zip(fields, (1. / 6., 1., 2.)):
            assert logs[f"{mode}/metric/L1Loss_{field}"] == pytest.approx(mae)
            assert logs[f"{mode}/loss/L1Loss_{field}"] == pytest.approx(mae)
            pred, target = plots[f"{mode}/PredVSTarget_{field}"]
            for values, maximum in ((pred, 1.), (target, 3.)):
                np.testing.assert_allclose(values.reshape(3, -1).max(axis=1), maximum, atol=1e-6)
