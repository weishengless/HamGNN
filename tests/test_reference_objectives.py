# SPDX-License-Identifier: GPL-3.0-only
"""Independent OpenMX objectives must be well-defined for complex eigenvectors."""
import pytest
import torch
import yaml
from torch_geometric.data import Batch

from hamgnn.config.config_parsing import load_config
from hamgnn.models.Model import Model
from test_reference_spectra import features, head, site


@pytest.mark.parametrize("group", ["losses", "metrics"])
@pytest.mark.parametrize("field", ["prediction", "target"])
@pytest.mark.parametrize("metric", ["mae", "mse"])
def test_reference_rejects_wavefunction_objectives_before_training(tmp_path, group, field, metric):
    spec = dict(metric=metric, prediction="band_energy", target="band_energy", loss_weight=1.)
    spec[field] = "WaveFunction"
    config = {"losses_metrics": {group: [spec]}}
    path = tmp_path / "run.yaml"
    path.write_text(yaml.safe_dump(config))
    legacy = load_config(str(path))
    output = torch.nn.Module()
    output.derivative = False
    args = (legacy.losses_metrics.losses, legacy.losses_metrics.metrics)
    Model(torch.nn.Identity(), output, *args)

    output.overlap_reference = object()
    with pytest.raises(ValueError, match="wavefunction.*phase"):
        Model(torch.nn.Identity(), output, *args)
    config["output_nets"] = {"HamGNN_out": {"overlap_reference": {"mode": "fit"}}}
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match="wavefunction.*phase"):
        load_config(str(path))


@pytest.mark.parametrize("reciprocal", [False, True])
def test_non_gamma_spectral_backward_is_phase_independent(reciprocal, monkeypatch):
    torch.manual_seed(53)
    model = head(2, reciprocal=reciprocal)
    model.k_path = [[.125, 0., 0.], [.25, 0., 0.]]
    graph = site(2, 2)
    graph.Hoff[0, :, 1] = graph.Hoff[1, :, 13] = .6
    graph.Hoff[0, :, 13] = graph.Hoff[1, :, 1] = -.2
    x = features(graph)
    losses = [dict(prediction=k, target=k, metric=torch.nn.L1Loss(), loss_weight=1.)
              for k in ("band_energy", "band_gap")]
    module = Model(torch.nn.Identity(), model, losses, [])

    def evaluate():
        batch = Batch.from_data_list([graph])
        pred = model(batch, x)
        assert pred["wavefunction"].is_complex() and batch.wavefunction.imag.abs().max() > 0
        loss = module.calculate_loss(batch, pred, "training", row_metrics=[])
        grads = torch.autograd.grad(loss, tuple(x.values()))
        assert all(torch.isfinite(g).all() and g.abs().sum() > 0 for g in grads)
        return pred["wavefunction"].detach(), batch.wavefunction, loss.detach(), grads

    original = evaluate()
    eigh = torch.linalg.eigh

    def rotated_eigh(*args, **kwargs):
        values, vectors = eigh(*args, **kwargs)
        # Rotate every spin, k-point and band independently in both solves.
        phases = torch.exp(2j * torch.pi * torch.rand_like(values))
        return values, vectors * phases.unsqueeze(-2)

    monkeypatch.setattr(torch.linalg, "eigh", rotated_eigh)
    rotated = evaluate()
    assert not torch.allclose(original[0], rotated[0])
    assert not torch.allclose(original[1], rotated[1])
    torch.testing.assert_close(original[2:], rotated[2:])

    # Changing the objective after Model construction must also fail early.
    module.losses = [dict(prediction="wavefunction", target="wavefunction",
                          metric=torch.nn.L1Loss(), loss_weight=1.)]
    with pytest.raises(ValueError, match="wavefunction.*phase"):
        module.calculate_loss({"wavefunction": rotated[1]}, {"wavefunction": rotated[0]},
                              "training", row_metrics=[])
