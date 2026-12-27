# SPDX-License-Identifier: GPL-3.0-only
"""Single-device OpenMX experiments, including an epoch-boundary restart."""
from dataclasses import replace
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from examples import nextham_train as training
from examples.nextham_smoke import synthetic_graph
from hamgnn.models.overlap_reference import OverlapReference


def config(**options):
    return training.Config(npz="graph.npz", split="split.npz", radii="radii.npy",
                           cutoff=16., width=1., **options)


def test_pilot_config_and_schedule():
    path = Path(training.__file__).with_name("nextham_crocl.yaml")
    cfg = training.Config(**yaml.safe_load(path.read_text(encoding="utf-8")))
    assert cfg.occupied == 864 and cfg.model["trace_hidden"] == 130
    assert not any(cfg.weights.values()) and cfg.coefficient_ev == -12.
    lr = [training.learning_rate(cfg, i, 512) for i in range(512)]
    assert lr[0] == lr[-1] == cfg.lr_floor
    assert lr[383] == lr[384] == cfg.lr
    assert lr[:384] == sorted(lr[:384])
    assert lr[384:] == sorted(lr[384:], reverse=True)


@pytest.mark.parametrize("kwargs", [
    dict(weights={"pp": 1.}), dict(occupied=2, weights={"frontier": 1.}),
    dict(weights={"pp": -1.}), dict(weights={"pp": float("nan")}),
    dict(weights={"px": .1}), dict(kpoint=[0, 1]), dict(structures_per_step=0),
    dict(epochs=True), dict(validate_every=0), dict(warmup_steps=-1),
])
def test_invalid_run_options(kwargs):
    with pytest.raises(ValueError):
        config(**kwargs)


def test_equal_structure_weight_and_partial_last_step(monkeypatch):
    # Isolate accumulation and clipping from the (tested separately) model.
    cfg = config(structures_per_step=2, lr=.01)
    model = torch.nn.Linear(1, 1, bias=False)
    model.weight.data.zero_()
    optimizer = torch.optim.SGD(model.parameters(), lr=cfg.lr)
    visits = []

    class Data:
        train_idx = [0, 1, 2]

        @staticmethod
        def prepare(index, device):
            visits.append(index)
            return (index + 1) * .1

    def objective(model, item, cfg):
        return model.weight.sum() * item, {"loss_ev2": item}, {}

    monkeypatch.setattr(training, "objective", objective)
    training.train_epoch(model, Data(), cfg, optimizer, "cpu", 1)
    assert sorted(visits) == [0, 1, 2]
    assert model.weight.item() == pytest.approx(-.001 * (sum(visits[:2]) / 2 + visits[2] + 2))


def test_openmx_train_resume_and_evaluate(tmp_path, monkeypatch, capsys, request):
    for name in ("WORLD_SIZE", "SLURM_STEP_NUM_TASKS", "OMPI_COMM_WORLD_SIZE", "PMI_SIZE"):
        monkeypatch.delenv(name, raising=False)
    threads = torch.get_num_threads()
    request.addfinalizer(lambda: torch.set_num_threads(threads))
    torch.set_num_threads(1)
    monkeypatch.chdir(tmp_path)
    g = synthetic_graph()
    g.Son, g.Soff = g.Sgon * 1.1, g.Sgoff * .8
    val = g.clone()
    val.Hon += .1 * val.Sgon[:, None]
    np.savez("graph.npz", graph={0: val, 1: g})
    np.savez("split.npz", train_idx=[1], val_idx=[0])
    np.save("radii.npy", [8., 8.])
    np.save("spins.npy", [.75, -.25])
    cfg = config(epochs=2, occupied=51, frontier=2, kpoint=[.2, 0., 0.], moments="spins.npy",
                 weights={"pp": .002, "qq": .001, "pq": .003, "frontier": .01},
                 model=dict(num_layers=2, num_heads=1, lmax=1, num_radial=4,
                            radial_hidden=4, trace_hidden=8, trace_dim=4))
    checkpoint = Path("split/model.pt")
    with torch.random.fork_rng(devices=[]), torch.jit.optimized_execution(False):
        training.run(cfg, checkpoint, stop_after=1)
        with pytest.raises(FileExistsError):
            training.run(cfg, checkpoint)
        resumed = training.run(cfg, checkpoint, resume=True)
        before = checkpoint.read_bytes()
        evaluation = training.run(cfg, checkpoint, evaluate=True)
        assert before == checkpoint.read_bytes()
        uninterrupted = training.run(cfg, "full.pt")
    assert evaluation == pytest.approx(resumed)
    assert uninterrupted == pytest.approx(resumed)
    saved = torch.load(checkpoint, weights_only=True)
    assert saved["epoch"] == 2 and saved["meta"]["train"] == [1]
    full = torch.load("full.pt", weights_only=True)
    assert saved["model"].keys() == full["model"].keys()
    for key, value in saved["model"].items():
        if torch.is_tensor(value):
            torch.testing.assert_close(value, full["model"][key], rtol=0., atol=0.)
        else:
            assert value == full["model"][key]
    torch.testing.assert_close(saved["optimizer"], full["optimizer"], rtol=0., atol=0.)
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]
    ref = OverlapReference(taper=dict(width=1., radii={24: 8., 53: 8.}))
    assert events[0]["coefficient_ev"] == pytest.approx(ref.fit([g]))
    assert all(e["index"] == 0 for e in events if e["event"] == "spacing")
    steps = [e for e in events if e["event"] == "update"]
    assert [e["step"] for e in steps] == [1, 2, 1, 2]
    for e in steps:
        assert 0 < e["grad_norm"] < float("inf")
        extra = sum(w * e[name + "_ev2"] for name, w in cfg.weights.items())
        assert e["loss_ev2"] == pytest.approx(e["mse_ev2"] + extra)
    assert "spacing_mae_mev" in resumed
    np.save("spins.npy", [-.75, .25])
    with pytest.raises(ValueError, match="mismatch"):
        training.run(cfg, checkpoint, resume=True)


def test_reject_multi_process_launch(monkeypatch, tmp_path):
    monkeypatch.setenv("SLURM_STEP_NUM_TASKS", "4")
    with pytest.raises(ValueError, match="one process"):
        training.run(config(), tmp_path / "run.pt")


def test_matrix_only_path_does_not_require_physical_overlap(monkeypatch):
    cfg = config(occupied=1)
    g = synthetic_graph()
    data = training.TrainingData([g, g], dict(train_idx=[0], val_idx=[1]), radii=[8., 8.],
                                 cutoff=16., width=1.)
    item = data.prepare(0)
    prediction = (item.target + .001).requires_grad_()
    monkeypatch.setattr(training, "continuous_collinear", lambda *args, **kwargs: prediction)
    loss, metrics, spacing = training.objective([], item, cfg)
    assert not spacing and metrics["mse_ev2"] == metrics["loss_ev2"]
    loss.backward()
    assert prediction.grad.norm() > 0
    with pytest.raises(ValueError, match="physical"):
        training.objective([], item, cfg, diagnostics=True)
    training.objective([], item, replace(cfg, occupied=None), diagnostics=True)
