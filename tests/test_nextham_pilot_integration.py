# SPDX-License-Identifier: GPL-3.0-only
"""Paired training from a real, previously optimized OpenMX model."""
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from examples import nextham_pilot as pilot
from examples import nextham_train as train
from examples.nextham_smoke import synthetic_graph
from hamgnn.models.nextham.comparison import parameter_snapshot


def test_pilot_restarts_both_arms_and_writes_trainer_checkpoints(tmp_path, monkeypatch, capsys, request):
    for name in ("WORLD_SIZE", "SLURM_STEP_NUM_TASKS", "OMPI_COMM_WORLD_SIZE", "PMI_SIZE"):
        monkeypatch.delenv(name, raising=False)
    threads = torch.get_num_threads()
    request.addfinalizer(lambda: torch.set_num_threads(threads))
    torch.set_num_threads(1)
    monkeypatch.chdir(tmp_path)
    graph = synthetic_graph()
    graph.Son, graph.Soff = graph.Sgon * 1.1, graph.Sgoff * .8
    other, held_out = graph.clone(), graph.clone()
    other.Hon[:, 0] += .01 * other.Sgon
    held_out.Hon[:, 1] -= .007 * held_out.Sgon
    np.savez("graphs.npz", graph={0: graph, 1: held_out, 2: other})
    np.savez("split.npz", train_idx=[2, 0], val_idx=[1])
    np.save("radii.npy", [8., 8.])
    cfg = train.Config("graphs.npz", "split.npz", "radii.npy", 16., 1.,
                       coefficient_ev=-12., occupied=51, seed=209, structures_per_step=2,
                       model=dict(num_layers=1, num_heads=1, lmax=1, num_radial=4,
                                  radial_hidden=4, edge_chunk_size=4))
    source, out = Path("source.pt"), Path("pilot")
    with torch.random.fork_rng(devices=[]), torch.jit.optimized_execution(False):
        torch.manual_seed(cfg.seed)
        model = train.make_model(train._data_and_meta(cfg)[0], cfg)
        # Reuse the expensive constructor, but exercise actual save and restore.
        monkeypatch.setattr(train, "make_model", lambda *args: model)
        train.run(cfg, source)
        original = source.read_bytes()
        start = parameter_snapshot(model)
        with torch.no_grad():
            next(model.parameters()).add_(1.)
        capsys.readouterr()
        train_epoch = train.train_epoch
        starts = []

        def check_start(model, data, cfg, optimizer, device, epoch, *args, **kwargs):
            if epoch == 1:
                assert not optimizer.state
                starts.append(parameter_snapshot(model))
            return train_epoch(model, data, cfg, optimizer, device, epoch, *args, **kwargs)

        monkeypatch.setattr(train, "train_epoch", check_start)
        pilot.run_pilot(cfg, source, out, epochs=2, lr=1e-4,
                        grouped=True, orbital_maps=True, chunk_size=3)
    assert source.read_bytes() == original
    assert len(starts) == 2
    for initial in starts:
        torch.testing.assert_close(initial, start, atol=0, rtol=0)
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]
    calibration, = [e for e in events if e["event"] == "calibration"]
    assert sorted(calibration["indices"]) == [0, 2]
    assert calibration["achieved_ratio"] > 0 and calibration["edge_weight"] > 0
    assert [e["epoch"] for e in events if e["event"] == "paired"] == [0, 1, 2]

    # Independently predict the first two pre-clip norms from the batch gradients.
    m = calibration["matrix_norm"]
    e = calibration["edge_norm"] * calibration["edge_weight"]
    combined = math.sqrt(m * m + 2 * m * e * calibration["cosine"] + e * e)
    norms = {row["arm"]: row["grad_norm"] for row in events
             if row["event"] == "update" and row["step"] == 1}
    assert norms == pytest.approx({"matrix": m, "edges": combined}, rel=1.e-5)

    results = []
    for name, weight in (("matrix", 0.), ("edges", calibration["edge_weight"])):
        saved = train.Config(**yaml.safe_load((out / (name + ".yaml")).read_text(encoding="utf-8")))
        assert saved.weights.get("edges", 0.) == weight
        assert saved.epochs == 2 and saved.lr == 1e-4
        _, meta = train._data_and_meta(saved)
        state = train._load(out / (name + ".pt"), meta)
        assert state["epoch"] == 2
        model.load_state_dict(state["model"])
        optimizer = torch.optim.AdamW(model.parameters())
        optimizer.load_state_dict(state["optimizer"])
        assert {float(s["step"]) for s in optimizer.state.values()} == {2.}
        results.append(parameter_snapshot(model))
    assert any(not torch.equal(results[0][key], results[1][key]) for key in start)
