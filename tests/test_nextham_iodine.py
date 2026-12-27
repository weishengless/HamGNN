# SPDX-License-Identifier: GPL-3.0-only
"""Four-layer execution checks at fixed orientation, separate from the axis-cycle test."""
import json
import math

import numpy as np
import pytest
import torch

from examples import nextham_benchmark as bench
from examples import nextham_train as train
from hamgnn.models.nextham.grouped import GroupedProduct
from test_nextham_symmetry import _iodine


class TimingReached(Exception):
    pass


def _fixture(root, radius, *, spin_length=.67):
    # Keep the six-image geometry fixed. Use the trainer's single PAO
    # envelope for both its input and the synthetic offsite target.
    axes = torch.eye(3, dtype=torch.long)
    images = torch.cat((axes, -axes.flip(0)))
    cell = torch.diag(torch.tensor([3.125 + 2**-16, 3.125, 3.125]))
    projector = torch.zeros(26, 26)
    projector[0, 0] = 1.
    graph = _iodine(cell, images, projector)
    graph.spin_length = torch.tensor([spin_length])
    graph.spin_vec = torch.tensor([[0., 0., 1.]])
    target = torch.zeros(7, 2, 26, 26, dtype=torch.double)
    target[0] = -.78 * torch.eye(26, dtype=torch.double)
    target[0, :, 0, 0] += torch.tensor([-4.125 + .2, -4.125 - .2], dtype=torch.double)
    distance = (images.double() @ cell.double()).norm(dim=1)
    x = ((2 * radius - distance) / .9).clamp(0., 1.)
    target[1:, :, 0, 0] = (-.25 - .78 * .023) * (x**3 * (10 - 15*x + 6*x**2))[:, None]
    graph.Hon = target[:1].flatten(2).float()
    graph.Hoff = target[1:].flatten(2).float()
    np.savez(root / "graph.npz", graph={0: graph, 1: graph.clone()})
    np.savez(root / "split.npz", train_idx=[0], val_idx=[1])
    np.save(root / "radii.npy", [radius])
    return train.Config(root / "graph.npz", root / "split.npz", root / "radii.npy",
                        4.15, .9, coefficient_ev=-.78, seed=33713, lr=1e-4,
                        model=dict(edge_chunk_size=256, trace_hidden=128))


def _cpu_fp32(monkeypatch, request):
    for name in ("WORLD_SIZE", "SLURM_STEP_NUM_TASKS", "OMPI_COMM_WORLD_SIZE", "PMI_SIZE"):
        monkeypatch.delenv(name, raising=False)
    threads, dtype = torch.get_num_threads(), torch.get_default_dtype()
    request.addfinalizer(lambda: torch.set_num_threads(threads))
    request.addfinalizer(lambda: torch.set_default_dtype(dtype))
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float32)


@pytest.mark.parametrize("radius", [1.8, 2.075], ids=["positive", "stress"])
def test_iodine_grouped_benchmark_requires_parity(tmp_path, monkeypatch, request, radius):
    # Different reductions can change which side of a limit a stressed
    # graph falls on. Check the measured decision, without requiring drift.
    _cpu_fp32(monkeypatch, request)
    cfg = _fixture(tmp_path, radius)
    source = tmp_path / "initial.pt"
    events, calls, native = [], [], []
    product = GroupedProduct.forward

    def observe(self, x, sh, weights):
        calls.append((len(x), x.dtype))
        return product(self, x, sh, weights)

    def stop_before_timing(*args, **kwargs):
        raise TimingReached

    with torch.random.fork_rng(devices=[]), torch.jit.optimized_execution(False):
        train._prepare_device("cpu", cfg.seed)
        data, meta = train._data_and_meta(cfg)
        model = train.make_model(data, cfg)
        item = data.prepare(0)
        assert item.graphs.single_graph and item.active_entries == 9464 and item.unit == "eV"
        train._save(source, meta=meta, epoch=0, model=model.state_dict())
        contents = source.read_bytes()
        start = bench.parameter_snapshot(model)
        monkeypatch.setattr(bench, "make_model", lambda *args: model)
        monkeypatch.setattr(bench, "_measure_pair", stop_before_timing)
        monkeypatch.setattr(bench, "_log", lambda event, **row: events.append((event, row)))
        monkeypatch.setattr(GroupedProduct, "forward", observe)
        handle = model[0].blocks[0].message_tp.register_forward_pre_hook(
            lambda _, inputs: native.append(len(inputs[0])))
        request.addfinalizer(handle.remove)
        policies = [dict(grouped=True, orbital_maps=True, chunk_size=1024)]
        if radius == 2.075:
            # Even the original kernels can change reduction order when the
            # same seven attention rows are actually split across chunks.
            policies.extend((dict(grouped=True), dict(orbital_maps=True), dict(chunk_size=4)))
        for options in policies:
            train.configure_execution(model)
            events.clear()
            calls.clear()
            native.clear()
            with pytest.raises((TimingReached, RuntimeError)) as caught:
                bench.benchmark(cfg, source, **options)
            assert native and native[0] == 7
            assert bool(calls) == options.get("grouped", False)
            assert all(row == (7, torch.float32) for row in calls)
            if options.get("chunk_size") == 4:
                assert set(native) == {7, 4, 3}
            assert source.read_bytes() == contents
            torch.testing.assert_close(start, bench.parameter_snapshot(model), atol=0, rtol=0)
            _check_decision(events, caught.value, positive=radius == 1.8)


def _check_decision(events, outcome, *, positive):
    parity, = [row for event, row in events if event == "parity"]
    passed = _passes_limits(parity)
    if positive:
        assert passed, parity
    if passed:
        assert isinstance(outcome, TimingReached)
    else:
        assert isinstance(outcome, RuntimeError)
        assert "candidate failed numerical comparison" in str(outcome)


def _passes_limits(parity):
    limits = dict(h_max_ha=5e-5, loss_relative=1e-4, gradient_relative=1e-3, update_relative=.005)
    assert parity["limits"] == limits and parity["errors"].keys() == limits.keys()
    grads = parity["gradient_by_module"]
    assert grads.keys() == {"encoder", "attention", "trace", "head", "all"}
    assert all(math.isfinite(v) and v >= 0 for v in (*grads.values(), *parity["errors"].values()))
    assert parity["errors"]["gradient_relative"] == max(grads.values())
    passed = all(parity["errors"][k] <= limit for k, limit in limits.items())
    assert parity["passed"] == passed
    return passed


def test_iodine_maps_only_timing_follows_measured_parity(tmp_path, monkeypatch, request, capsys):
    # Only the initial moment changes. Keep the geometry, labels and +z axis
    # fixed, and let the real benchmark choose whether timing is allowed.
    _cpu_fp32(monkeypatch, request)
    cfg = _fixture(tmp_path, 2.075, spin_length=.25)
    path = tmp_path / "initial.pt"
    with torch.random.fork_rng(devices=[]), torch.jit.optimized_execution(False):
        train._prepare_device("cpu", cfg.seed)
        data, meta = train._data_and_meta(cfg)
        for i in (0, 1):
            assert data.prepare(i).moments.tolist() == [.25]
        model = train.make_model(data, cfg)
        train._save(path, meta=meta, epoch=0, model=model.state_dict())
        original, rng = path.read_bytes(), torch.get_rng_state()
        refused = False
        try:
            bench.benchmark(cfg, path, orbital_maps=True, repeats=3)
        except RuntimeError as exc:
            if "candidate failed numerical comparison" not in str(exc):
                raise
            refused = True
        # Even a successful comparison cannot authorize the next training step.
        policy = train._training_execution(model, orbital_maps=True)
        assert policy["requested"]["orbital_maps"] and not policy["orbital_maps"]
        assert not hasattr(model[1], "_orbital_maps")
        assert path.read_bytes() == original and torch.equal(torch.get_rng_state(), rng)
    rows = [json.loads(s) for s in capsys.readouterr().out.splitlines() if s.startswith("{")]
    setup, parity = rows[:2]
    native = dict(rows_per_chunk=7, chunks=1, replay=True, grouped=False, orbital_maps=False)
    assert setup["native_schedule"] == native
    assert setup["candidate_schedule"] == dict(native, orbital_maps=True)
    assert setup["candidate"]["chunk_size"] == setup["native_chunk_size"] == 256
    assert 0 < parity["native_update_norm"] < math.inf
    passed = _passes_limits(parity)
    assert refused == (not passed)
    expected = ["benchmark", "parity"] + (["native", "candidate"] if passed else [])
    assert [r["event"] for r in rows] == expected
    if passed:
        assert all(len(r["seconds"]) == 3 and min(r["seconds"]) > 0 for r in rows[2:])
