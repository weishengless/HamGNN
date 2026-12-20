# SPDX-License-Identifier: GPL-3.0-only
"""Reference predictions must survive removing all labels."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch_geometric.data import Batch

from hamgnn.config.config_parsing import load_config
from hamgnn.models.Model import Model
from test_reference_spectra import CHANNELS, head, site


@pytest.mark.parametrize("fields", [("hamiltonian",), ("band_energy",), ("hamiltonian", "band_gap")])
@torch.no_grad()
def test_reference_predictions_match_with_and_without_labels(tmp_path, monkeypatch, fields):
    config = tmp_path / "config.yaml"
    config.write_text("{}")
    defaults = load_config(str(config)).losses_metrics
    assert [loss["prediction"] for loss in defaults.losses] == ["hamiltonian"]
    output = head(5)  # Fixed Gamma-to-X path, two k-points.
    for parameter in output.parameters():
        parameter.zero_()
    model = Model(torch.nn.Identity(), output, defaults.losses, defaults.metrics).eval()
    if fields != ("hamiltonian",):
        model.losses = [dict(metric=torch.nn.L1Loss(), prediction=name, target=name, loss_weight=1.)
                        for name in fields]
    monkeypatch.setattr(model, "log", lambda *args, **kwargs: None)
    plots = []
    monkeypatch.setattr(model, "_plot_prediction_vs_target",
                        lambda steps, mode: plots.append(set(steps[0]["target"])))

    def export(directory, labelled):
        model.trainer = SimpleNamespace(logger=SimpleNamespace(log_dir=directory))
        model.on_test_epoch_start()
        for i in range(2):
            data = site()
            data.node_attr = torch.zeros(1, CHANNELS.dim)
            data.edge_attr = torch.zeros(2, CHANNELS.dim)
            data.Hon0 += i * data.Sgon[:, None]
            if labelled:
                data.Hon += 10. * data.Son[:, None]
                data.Hon[:, :, 14] += 2.  # The true gap is 3 Ha, the predicted gap is 1 Ha.
            else:
                for key in ("Hon", "Hoff", "Son", "Soff"):
                    del data[key]
            model.test_step(Batch.from_data_list([data]), i)
        model.on_test_epoch_end()
        return {p.name: np.load(p) for p in directory.glob("prediction_*.npy")}

    geometry = export(tmp_path / "geometry", False)
    labelled = export(tmp_path / "labelled", True)
    files = {"prediction_hamiltonian.npy", "prediction_band_energy.npy",
             "prediction_band_offsets.npy", "prediction_k_vecs.npy"}
    if "band_gap" in fields:
        files.add("prediction_band_gap.npy")
    assert set(geometry) == set(labelled) == files
    for name in files:
        np.testing.assert_allclose(geometry[name], labelled[name])
    np.testing.assert_array_equal(geometry["prediction_band_offsets.npy"], [0, 10, 20])
    assert geometry["prediction_k_vecs.npy"].shape == (2, 2, 3)
    if "band_gap" in fields:
        np.testing.assert_allclose(geometry["prediction_band_gap.npy"], [1., 1.])
        np.testing.assert_allclose(np.load(tmp_path / "labelled" / "target_band_gap.npy"), [3., 3.])

    assert not list((tmp_path / "geometry").glob("target_*.npy"))
    assert {p.name for p in (tmp_path / "labelled").glob("target_*.npy")} == {
        f"target_{field}.npy" for field in fields
    }
    for field in fields:
        target = np.load(tmp_path / "labelled" / f"target_{field}.npy")
        assert not np.allclose(target, labelled[f"prediction_{field}.npy"])
    assert plots == [set(fields)]


@torch.no_grad()
def test_geometry_gap_requires_an_empty_band_only_when_requested():
    data = site(2, 1)  # The only orbital is occupied in both spins.
    data.node_attr = torch.zeros(1, CHANNELS.dim)
    data.edge_attr = torch.zeros(2, CHANNELS.dim)
    for key in ("Hon", "Hoff", "Son", "Soff"):
        del data[key]
    fields = ("hamiltonian", "band_gap")
    specs = [dict(metric=torch.nn.L1Loss(), prediction=k, target=k, loss_weight=1.) for k in fields]
    model = Model(torch.nn.Identity(), head(1), specs[:1], []).eval()
    row = model.test_step(Batch.from_data_list([data]), 0)
    assert set(row["pred"]) == {"hamiltonian", "band_energy"}
    model.losses = specs
    with pytest.raises(ValueError, match="occupied and an empty band"):
        model.test_step(Batch.from_data_list([data]), 1)


def _reference_site(labelled):
    data = site(2, 2)
    data.node_attr = torch.zeros(1, CHANNELS.dim)
    data.edge_attr = torch.zeros(2, CHANNELS.dim)
    if not labelled:
        for key in ("Hon", "Hoff", "Son", "Soff"):
            del data[key]
    return Batch.from_data_list([data])


@pytest.mark.parametrize("field", ["band_energy", "band_gap"])
@torch.no_grad()
def test_geometry_matrix_inference_keeps_spectral_training_losses(tmp_path, field):
    specs = [dict(metric=torch.nn.L1Loss(), prediction=k, target=k, loss_weight=1.)
             for k in ("hamiltonian", field)]
    model = Model(torch.nn.Identity(), head(2, bands=False), specs, []).eval()
    model.trainer = SimpleNamespace(logger=SimpleNamespace(log_dir=tmp_path))
    model.test_step(_reference_site(False), 0)
    model.on_test_epoch_end()
    assert {p.name for p in tmp_path.glob("*.npy")} == {"prediction_hamiltonian.npy"}
    assert np.load(tmp_path / "prediction_hamiltonian.npy").shape == (3, 2, 169)


@pytest.mark.parametrize("labelled", [False, True])
@torch.no_grad()
def test_mixed_case_reference_exports_and_refresh(tmp_path, monkeypatch, labelled):
    fields = ("Hamiltonian", "Band_Energy", "Band_Gap")
    specs = [dict(metric=torch.nn.L1Loss(), prediction=k, target=k.upper(), loss_weight=1.)
             for k in fields]
    model = Model(torch.nn.Identity(), head(2), specs, []).eval()
    for parameter in model.parameters():
        parameter.zero_()
    plots = []
    experiment = SimpleNamespace(add_figure=lambda name, *a, **kw: plots.append(name))
    logger = SimpleNamespace(log_dir=tmp_path, experiment=experiment)
    model.trainer = SimpleNamespace(logger=logger, global_step=0)
    monkeypatch.setattr("hamgnn.models.Model.scatter_plot", lambda *a, **kw: None)
    monkeypatch.setattr(model, "log", lambda *a, **kw: None)
    model.test_step(_reference_site(labelled), 0)
    model.on_test_epoch_end()
    expected = {"prediction_band_offsets.npy", "prediction_k_vecs.npy"}
    for field in fields:
        expected.add(f"prediction_{field.lower()}.npy")
        if labelled:
            expected.add(f"target_{field.lower()}.npy")
    assert {p.name for p in tmp_path.glob("*.npy")} == expected
    assert plots == ([f"test/PredVSTarget_{k.lower()}" for k in fields] if labelled else [])
    model.output_module.calculate_band_energy = False
    model.losses = specs[:1]
    model.test_step(_reference_site(False), 0)
    model.on_test_epoch_end()
    assert {p.name for p in tmp_path.glob("*.npy")} == {"prediction_hamiltonian.npy"}


def test_legacy_export_preserves_configured_case():
    output = torch.nn.Identity()
    output.derivative = False
    model = Model(torch.nn.Identity(), output, [dict(prediction="Hamiltonian", target="HAMILTONIAN")], [])
    fields = {"hamiltonian": torch.ones(2)}
    pred, target = model._labelled_arrays(fields, fields)
    assert set(pred) == {"Hamiltonian"}
    assert set(target) == {"HAMILTONIAN"}
