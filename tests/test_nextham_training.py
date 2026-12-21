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
    dict(weights={"edges": 1.}), dict(occupied=2, weights={"edges": True}),
    dict(occupied=2, weights={"edges": .1, "pp": float("inf")}),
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

    def objective(model, item, cfg, **kwargs):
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
        edge_cfg = replace(cfg, weights={"edges": .001})
        with pytest.raises(ValueError, match="mismatch"):
            training.run(edge_cfg, checkpoint, resume=True)
        with pytest.raises(ValueError, match="mismatch"):
            training.run(replace(edge_cfg, occupied=52), "new.pt", init_from=checkpoint)
        with pytest.raises(FileExistsError):
            training.run(edge_cfg, checkpoint, init_from=checkpoint)
        with pytest.raises(ValueError, match="choose one"):
            training.run(edge_cfg, "new.pt", resume=True, init_from=checkpoint)
        training.run(edge_cfg, "new.pt", init_from=checkpoint, stop_after=1, profile=True)
        assert before == checkpoint.read_bytes()
        new = torch.load("new.pt", weights_only=True)
        assert new["epoch"] == 1 and new["origin"] == dict(checkpoint=str(checkpoint), epoch=2)
        assert all(float(s["step"]) == 1 for s in new["optimizer"]["state"].values())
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
    assert [e["step"] for e in steps] == [1, 2, 1, 2, 1]
    for e in steps[:-1]:
        assert 0 < e["grad_norm"] < float("inf")
        extra = sum(w * e[name + "_ev2"] for name, w in cfg.weights.items())
        assert e["loss_ev2"] == pytest.approx(e["mse_ev2"] + extra)
    assert "spacing_mae_mev" in resumed
    first = [e for e in events if e["event"] == "validation"][-2]
    assert first["epoch"] == 0 and first["mae_mev"] == pytest.approx(resumed["mae_mev"])
    assert first["spacing_mae_mev"] == pytest.approx(resumed["spacing_mae_mev"], abs=1e-7)
    assert steps[-1]["edges_ev2"] > 0
    assert events[-1]["event"] == "timing"
    stages = events[-1]["stages"]
    assert stages["initial.forward"]["calls"] == stages["validation.prediction"]["calls"] == 1
    assert stages["train.prediction"]["calls"] == stages["train.backward"]["calls"] == 1
    assert "train.projection" not in stages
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


@pytest.mark.parametrize("project", [False, True])
def test_edge_objective_reuses_solve_and_reports_signed_margin(monkeypatch, project):
    """A spin swap leaves the sorted spacing unchanged and reverses the margin."""
    g = synthetic_graph()
    g.Son, g.Soff = g.Sgon.clone(), torch.zeros_like(g.Sgoff)
    g.Hon = g.Son[:, None] * torch.tensor([[-1.], [1.]])
    g.Hoff.zero_()
    g.reference_unit = "eV"
    data = training.TrainingData([g, g], dict(train_idx=[0], val_idx=[1]), radii=[8., 8.],
                                 cutoff=16., width=1.)
    item = data.prepare(0)
    h = item.target.flip(1).requires_grad_()
    monkeypatch.setattr(training, "continuous_collinear", lambda *a, **kw: h)
    original = training.SubspaceReference.predicted_energies
    calls = []

    def record(ref, prediction):
        calls.append(prediction.dtype)
        return original(ref, prediction)

    monkeypatch.setattr(training.SubspaceReference, "predicted_energies", record)
    cfg = config(occupied=51, frontier=2, weights={"edges": .1, "frontier": float(project)})
    loss, metrics, spacing = training.objective([], item, cfg, diagnostics=True)
    assert calls == [torch.float64]
    assert metrics["spacing_mae_mev"] == pytest.approx(0.)
    assert metrics["spin_mismatch_fraction"] == 1.
    assert spacing["margin_mev"] == pytest.approx(-2000.)
    assert spacing["edge_rmse_mev"] == pytest.approx(2000.)
    assert metrics["edges_ev2"] == pytest.approx(4.)
    assert spacing["target_up"] == (51, 51) and spacing["prediction_up"] == (0, 0)
    base = training.objective([], item, replace(cfg, weights={"frontier": float(project)}))[0]
    assert calls == [torch.float64]  # no predicted solve in the projection-only training path
    diff = loss - base
    assert diff.item() == pytest.approx(.4)
    grad, = torch.autograd.grad(diff, h)
    assert torch.isfinite(grad).all() and grad.norm() > 0


def test_ambiguous_target_keeps_spacing_but_refuses_edge_training(monkeypatch):
    g = synthetic_graph()
    g.Son, g.Soff = g.Sgon.clone(), torch.zeros_like(g.Sgoff)
    g.Hon.zero_()
    g.Hoff.zero_()
    data = training.TrainingData([g, g], dict(train_idx=[0], val_idx=[1]), radii=[8., 8.],
                                 cutoff=16., width=1.)
    item = data.prepare(0)
    monkeypatch.setattr(training, "continuous_collinear", lambda *a, **kw: item.target)
    cfg = config(occupied=3)
    _, metrics, row = training.objective([], item, cfg, diagnostics=True)
    assert row["margin_mev"] is None and row["edge_rmse_mev"] is None
    assert row["target_up"] == (0, 3)
    assert metrics["spacing_mae_mev"] == metrics["spin_mismatch_fraction"] == 0.
    with pytest.raises(ValueError, match="ambiguous target spin counts"):
        training.objective([], item, replace(cfg, weights={"edges": .001}))


@pytest.mark.parametrize("points", [[], [1., 2., 3.], [[0., 1.]], [[True, 0., 0.]],
                                    [[0., float("nan"), 0.]], [[0., 1., 0.], None]])
def test_invalid_training_mesh(points):
    with pytest.raises(ValueError, match="train_kpoints"):
        config(train_kpoints=points)


def test_training_k_draws_preserve_order_and_restart(monkeypatch, capsys):
    points = [[0., 0., 0.], [.25, 0., 0.], [0., .25, .5]]
    cfg = config(train_kpoints=points, occupied=1, weights={"pp": .5},
                 structures_per_step=4, epochs=3)
    rows = []

    class Data:
        train_idx = list(range(20, 31))

        @staticmethod
        def prepare(index, device):
            return index

    def objective(model, item, cfg, *, kpoint, **kwargs):
        rows.append((item, kpoint))
        return model.weight.sum(), {"loss_ev2": 1.}, {}

    monkeypatch.setattr(training, "objective", objective)

    def draw(config, epoch):
        rows.clear()
        model = torch.nn.Linear(1, 1, bias=False)
        optimizer = torch.optim.SGD(model.parameters(), lr=config.lr)
        before = torch.get_rng_state()
        training.train_epoch(model, Data(), config, optimizer, "cpu", epoch)
        assert torch.equal(before, torch.get_rng_state())
        events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
        logged = [(i, points[k]) for e in events if e["event"] == "sample"
                  for i, k in zip(e["indices"], e["kpoint_indices"])]
        assert logged == (rows if config.train_kpoints else [])
        return rows.copy()

    first = draw(cfg, 1)
    second = draw(cfg, 2)
    assert first != second and len({tuple(k) for _, k in second}) > 1
    assert sorted(i for i, _ in second) == Data.train_idx
    assert draw(cfg, 2) == second
    fixed = draw(replace(cfg, train_kpoints=None), 2)
    assert fixed == [(i, None) for i, _ in second]


def test_sampled_training_and_fixed_validation_use_separate_points(monkeypatch):
    cfg = config(occupied=51, train_kpoints=[[.25, 0., 0.]], weights={"edges": .01})
    g = synthetic_graph()
    g.Son, g.Soff = g.Sgon.clone(), g.Sgoff.clone()
    data = training.TrainingData([g, g], dict(train_idx=[0], val_idx=[1]), radii=[8., 8.],
                                 cutoff=16., width=1.)
    item = data.prepare(0)
    h = item.target.flip(1).requires_grad_()
    monkeypatch.setattr(training, "continuous_collinear", lambda *a, **kw: h)
    seen = []
    original = training.assemble_pair

    def record(graph, target, pred, kpoint):
        seen.append(kpoint)
        return original(graph, target, pred, kpoint)

    monkeypatch.setattr(training, "assemble_pair", record)
    loss, metrics, _ = training.objective([], item, cfg, kpoint=cfg.train_kpoints[0])
    loss.backward()
    assert metrics["edges_ev2"] > 0 and h.grad.isfinite().all()
    training.validate(torch.nn.ModuleList(), data, cfg, "cpu", 1)
    assert seen == [[.25, 0., 0.], [0., 0., 0.]]
