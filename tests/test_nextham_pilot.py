# SPDX-License-Identifier: GPL-3.0-only
"""Training-only calibration, matched scoring and source checkpoint guards."""
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest
import torch

from examples import nextham_pilot as pilot
from examples import nextham_train as train


def _config(**kwargs):
    cfg = train.Config("graph.npz", "split.npz", "radii.npy", 16., 1., seed=31,
                       occupied=8, kpoint=[.25, .125, 0.], weights={"pp": 0.},
                       structures_per_step=2, warmup_steps=384, cosine=True, validate_every=5)
    return replace(cfg, **kwargs)


def test_fresh_schedule_preserves_physical_config():
    source = _config()
    original = asdict(source)
    cfg = pilot._matrix_config(source, 6, 2.e-4)
    assert cfg.epochs == 6 and cfg.validate_every == 1
    assert all(train.learning_rate(cfg, i, 6) == 2.e-4 for i in range(6))
    assert cfg.weights == {"pp": 0., "edges": 0.}
    assert asdict(source) == original
    allowed = {"epochs", "lr", "lr_floor", "cosine", "warmup_steps", "validate_every", "weights"}
    assert all(asdict(cfg)[key] == original[key] for key in original.keys() - allowed)


@pytest.mark.parametrize("change", [
    dict(weights={"edges": 1.e-4}), dict(occupied=None), dict(train_kpoints=[[.1, 0., 0.]]),
])
def test_refuse_nonmatrix_or_unmatched_sampling(change):
    with pytest.raises(ValueError):
        pilot.run_pilot(_config(**change), "unused.pt", "unused")


def test_original_checkpoint_and_fresh_output_guards(tmp_path, monkeypatch):
    for name in ("WORLD_SIZE", "SLURM_STEP_NUM_TASKS", "OMPI_COMM_WORLD_SIZE", "PMI_SIZE"):
        monkeypatch.delenv(name, raising=False)
    source = tmp_path / "source.pt"
    cfg = _config()
    with pytest.raises(FileExistsError):
        pilot.run_pilot(cfg, source, tmp_path)
    monkeypatch.setattr(train, "_data_and_meta", lambda cfg: (None, {"config": train._config_dict(cfg)}))
    out = tmp_path / "out"
    for modified in (replace(cfg, weights={"edges": .01}), replace(cfg, epochs=2)):
        torch.save({"meta": {"config": train._config_dict(modified)}}, source)
        with pytest.raises(ValueError, match="mismatch"):
            pilot.run_pilot(cfg, source, out)
        assert not out.exists()


def test_calibration_matches_first_shuffled_batch_without_validation(monkeypatch):
    data = SimpleNamespace(train_idx=[19, 8, 13, 17, 2], val_idx=[0, 6])
    cfg = _config()
    rng = torch.Generator().manual_seed(cfg.seed + 1)
    expected = [data.train_idx[i] for i in torch.randperm(5, generator=rng).tolist()[:2]]
    visits = []
    data.prepare = lambda index, device: index
    model = torch.nn.Linear(2, 1, bias=False).eval()
    model.weight.grad = torch.ones_like(model.weight)
    initial = model.weight.detach().clone()

    def components(net, index, probe):
        assert net.training and probe.kpoint == cfg.kpoint and probe.weights["edges"] == 1.
        visits.append(index)
        x, y = net.weight[0]
        return None, index * x, {"edges": (20 - index) * y}, {}, {}

    monkeypatch.setattr(train, "loss_components", components)
    result = pilot._calibrate(model, data, cfg, "cpu", .05, 2.)
    assert result["indices"] == visits == expected
    assert result["matrix_norm"] == sum(expected) / 2
    assert result["edge_norm"] == 20 - sum(expected) / 2
    assert result["cosine"] == 0. and result["achieved_ratio"] == pytest.approx(.05)
    assert torch.equal(model.weight, initial) and model.weight.grad is None


def test_paired_report_preserves_signed_margin_counts_and_ties():
    summary = dict(mae_mev=5., spacing_mae_mev=2., spin_mismatch_fraction=.5)
    row = dict(target_up=(4, 4), prediction_up=(3, 3), target_mev=10.,
               prediction_mev=8., margin_mev=-7., edge_rmse_mev=6.)
    tie = dict(row, target_up=(3, 4), prediction_up=(3, 4), margin_mev=None, edge_rmse_mev=None)
    control = (summary, {7: row, 4: tie})
    candidate = (dict(summary, mae_mev=6., spin_mismatch_fraction=0.),
                 {4: tie, 7: dict(row, prediction_up=(4, 4), margin_mev=8.)})
    result = pilot._pair(control, candidate)
    assert result["delta"] == dict(mae_mev=1., spacing_mae_mev=0., spin_mismatch_fraction=-.5,
                                   up_count_mae=-.5, margin_mae_mev=-15.)
    assert result["margin_structures"] == 1 and result["matrix"]["margin_mae_mev"] == 17.
    first, second = result["by_index"]
    assert first["index"] == 7 and first["matrix"]["margin_mev"] == -7.
    assert first["edges"]["prediction_up"] == (4, 4) and first["edges"]["margin_mev"] == 8.
    assert second["edges"]["margin_mev"] is None and second["target_up"] == (3, 4)
    with pytest.raises(ValueError, match="indices"):
        pilot._pair(control, (summary, {7: row}))
    with pytest.raises(ValueError, match="target changed"):
        pilot._pair(control, (summary, {7: tie, 4: tie}))


def test_ambiguous_filling_compares_intervals_and_never_imputes_a_margin():
    summary = dict(mae_mev=3., spacing_mae_mev=1., spin_mismatch_fraction=1.)
    row = dict(target_up=(4, 6), prediction_up=(8, 9), target_mev=0.,
               prediction_mev=1., margin_mev=None, edge_rmse_mev=None)
    result = pilot._pair((summary, {3: row}), (summary, {3: dict(row, prediction_up=(0, 1))}))
    assert result["matrix"]["up_count_mae"] == 2. and result["edges"]["up_count_mae"] == 3.
    assert result["margin_structures"] == 0 and result["delta"]["margin_mae_mev"] is None
