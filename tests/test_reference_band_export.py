# SPDX-License-Identifier: GPL-3.0-only
"""The reference test exports are independent of the supervised loss list."""
from types import SimpleNamespace

import numpy as np
import torch
from torch_geometric.data import Batch

from hamgnn.config.config_parsing import load_config
from hamgnn.models.Model import Model
from test_reference_spectra import CHANNELS, head, site


@torch.no_grad()
def test_reference_predictions_match_with_and_without_labels(tmp_path, monkeypatch):
    config = tmp_path / "config.yaml"
    config.write_text("{}")
    defaults = load_config(str(config)).losses_metrics
    assert [loss["prediction"] for loss in defaults.losses] == ["hamiltonian"]
    output = head(5)  # Fixed Gamma-to-X path, two k-points.
    for parameter in output.parameters():
        parameter.zero_()
    model = Model(torch.nn.Identity(), output, defaults.losses, defaults.metrics).eval()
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
                data.Hon += 10. * data.Son[:, None]  # Distinguish truth from predictions.
            else:
                for key in ("Hon", "Hoff", "Son", "Soff"):
                    del data[key]
            model.test_step(Batch.from_data_list([data]), i)
        model.on_test_epoch_end()
        return {p.name: np.load(p) for p in directory.glob("prediction_*.npy")}

    expected = export(tmp_path / "geometry", False)
    assert set(expected) == {"prediction_hamiltonian.npy", "prediction_band_energy.npy",
                             "prediction_band_offsets.npy", "prediction_k_vecs.npy"}
    assert not list((tmp_path / "geometry").glob("target_*.npy"))
    np.testing.assert_array_equal(expected["prediction_band_offsets.npy"], [0, 10, 20])
    assert expected["prediction_k_vecs.npy"].shape == (2, 2, 3)

    for loss in ("hamiltonian", "band_energy"):
        if loss == "band_energy":
            model.losses = [dict(metric=torch.nn.L1Loss(), prediction=loss, target=loss, loss_weight=1.)]
        actual = export(tmp_path / loss, True)
        assert set(actual) == set(expected)
        for name, values in expected.items():
            np.testing.assert_allclose(actual[name], values)
        target = np.load(tmp_path / loss / f"target_{loss}.npy")
        assert not np.allclose(target, actual[f"prediction_{loss}.npy"])
    assert plots == [{"hamiltonian"}, {"band_energy"}]
