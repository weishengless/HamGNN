# SPDX-License-Identifier: GPL-3.0-only
"""Numerical gates and execution options for the paired benchmark."""
from dataclasses import asdict, replace
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import yaml

from examples import nextham_benchmark as bench
from examples import nextham_train as train
from examples.nextham_smoke import synthetic_graph
from hamgnn.models.overlap_reference import HARTREE_TO_EV


def test_parity_gate_and_energy_unit():
    def values(x):
        return {"0.encoder.weight": torch.tensor([x], dtype=torch.double)}

    initial = values(1.)
    native = dict(h=torch.zeros(1), loss=1., gradients=values(.5), after=values(.9))
    assert bench._compare(initial, native, native, "Hartree")["passed"]
    shifted = dict(native, h=torch.tensor([.001]))
    assert not bench._compare(initial, native, shifted, "Hartree")["passed"]
    result = bench._compare(initial, native, shifted, "eV")
    assert result["passed"]
    assert result["errors"]["h_max_ha"] == pytest.approx(.001 / HARTREE_TO_EV)
    for change in (dict(loss=1.002), dict(gradients=values(.501)), dict(after=values(.901))):
        assert not bench._compare(initial, native, dict(native, **change), "eV")["passed"]


def test_invalid_benchmark_requests():
    cfg = train.Config("g.npz", "s.npz", "r.npy", 16., 1.)
    for opts in ({}, {"repeats": 0, "grouped": True}, {"alignment": True, "grouped": True}):
        with pytest.raises(ValueError):
            bench.benchmark(cfg, "unused.pt", **opts)
    with pytest.raises(ValueError, match="chunk_size"):
        train.configure_execution(None, chunk_size=-2)


def test_timing_alternates_lead_policy(monkeypatch):
    order = []
    model = SimpleNamespace(zero_grad=lambda **kw: None)
    item = SimpleNamespace(target=torch.zeros(1))
    monkeypatch.setattr(bench, "configure_execution",
                        lambda model, **kw: order.append(kw.get("grouped", False)))
    monkeypatch.setattr(bench, "_step", lambda *a: None)
    ref, candidate = bench._measure_pair(model, item, None, 2, {"grouped": True})
    assert order == [False, True, True, False]
    assert len(ref["seconds"]) == len(candidate["seconds"]) == 2


def test_cli_benchmark_is_read_only_and_matches_gradients(tmp_path, monkeypatch, capsys, request):
    for name in ("WORLD_SIZE", "SLURM_STEP_NUM_TASKS", "OMPI_COMM_WORLD_SIZE", "PMI_SIZE"):
        monkeypatch.delenv(name, raising=False)
    threads = torch.get_num_threads()
    request.addfinalizer(lambda: torch.set_num_threads(threads))
    torch.set_num_threads(1)
    monkeypatch.chdir(tmp_path)
    graph = synthetic_graph()
    graph.Son, graph.Soff = graph.Sgon * 1.1, graph.Sgoff * .8
    np.savez("graphs.npz", graph={0: graph, 1: graph.clone()})
    np.savez("split.npz", train_idx=[1], val_idx=[0])
    np.save("radii.npy", [8., 8.])
    cfg = train.Config("graphs.npz", "split.npz", "radii.npy", 16., 1.,
                       coefficient_ev=-12., occupied=51, seed=209,
                       model=dict(num_layers=1, num_heads=1, lmax=1, num_radial=4,
                                  radial_hidden=4, edge_chunk_size=4))
    path = Path("old.pt")
    with torch.random.fork_rng(devices=[]), torch.jit.optimized_execution(False):
        torch.manual_seed(cfg.seed)
        data, meta = train._data_and_meta(cfg)
        model = train.make_model(data, cfg)
        torch.save(dict(epoch=2, meta=meta, model=model.state_dict()), path)
        before = path.read_bytes()
        start = bench.parameter_snapshot(model)
        # Reuse the expensive constructor but let the CLI perform the real load.
        monkeypatch.setattr(bench, "make_model", lambda *args: model)
        with pytest.raises(ValueError, match="train_idx"):
            bench.benchmark(cfg, path, index=0, grouped=True)
        edge = replace(cfg, weights={"edges": 1.e-4})
        Path("edges.yaml").write_text(yaml.safe_dump(asdict(edge)))
        monkeypatch.setattr(sys, "argv", ["benchmark", "--config", "edges.yaml", "--checkpoint",
                                         str(path), "--grouped", "--orbital-maps", "--chunk-size",
                                         "3", "--repeats", "3", "--alignment"])
        # Inspect the actual candidate at the alignment pass. The template
        # should regain its original policy when the benchmark returns.
        alignment_pass = bench._alignment

        def check_alignment(active, *args):
            assert active is model
            assert active[0].blocks[0].edge_chunk_size == 3 and active[0].blocks[0].grouped
            assert active[0].blocks[0].recompute and hasattr(active[1], "_orbital_maps")
            return alignment_pass(active, *args)

        monkeypatch.setattr(bench, "_alignment", check_alignment)
        bench.main()
    assert path.read_bytes() == before
    torch.testing.assert_close(start, bench.parameter_snapshot(model), atol=0, rtol=0)
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines() if line.startswith("{")]
    setup, parity, native, candidate, alignment = events
    assert setup["index"] == 1 and setup["epoch"] == 2 and setup["native_chunk_size"] == 4
    assert parity["passed"] and native["preclip_norm"] > 1.
    assert len(candidate["seconds"]) == len(native["seconds"]) == 3
    assert candidate["native_over_candidate"] > 0
    assert alignment["ratio"] > 0 and -1. <= alignment["cosine"] <= 1.
    assert model[0].blocks[0].edge_chunk_size == 4 and not model[0].blocks[0].grouped
    assert not hasattr(model[1], "_orbital_maps")
