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
