# SPDX-License-Identifier: GPL-3.0-only
"""Distinguish a local numerical comparison from permission to use a training policy."""
from dataclasses import replace
import json
import sys

import pytest
import torch
import yaml

from examples import nextham_benchmark as bench
from examples import nextham_train as train
from hamgnn.models.nextham.grouped import GroupedProduct
from test_nextham_checkpoints import legacy_meta, small_config


@pytest.mark.parametrize("configured,options", [
    (4, {"chunk_size": 4}), (256, {"chunk_size": 256}),
    (None, {"retain_activations": True}), (256, {"chunk_size": 1024}),
    (None, {"chunk_size": 1024, "retain_activations": True}),
])
def test_no_timing_for_the_same_partition_and_replay(tmp_path, monkeypatch, configured, options):
    cfg = small_config(tmp_path, coefficient_ev=-12.)
    cfg.model["edge_chunk_size"] = configured
    source = tmp_path / "source.pt"
    _, meta = train._data_and_meta(cfg)
    torch.save(dict(epoch=0, meta=meta), source)
    before = source.read_bytes()
    monkeypatch.setattr(bench, "make_model", lambda *a: pytest.fail("attempted A/A trial"))
    with pytest.raises(ValueError, match="same effective"):
        bench.benchmark(cfg, source, **options)
    assert source.read_bytes() == before


def test_benchmark_refuses_v1_before_creating_model(tmp_path, monkeypatch):
    cfg = small_config(tmp_path)
    source = tmp_path / "v1.pt"
    torch.save({"meta": legacy_meta(cfg)}, source)
    before = source.read_bytes()
    monkeypatch.setattr(bench, "make_model", lambda *a: pytest.fail("past checkpoint guard"))
    with pytest.raises(ValueError, match="version 1"):
        bench.benchmark(cfg, source, grouped=True)
    assert source.read_bytes() == before


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    cfg = small_config(tmp_path, coefficient_ev=-12.)
    with torch.random.fork_rng(devices=[]), torch.jit.optimized_execution(False):
        torch.manual_seed(cfg.seed)
        data, meta = train._data_and_meta(cfg)
        model = train.make_model(data, cfg)
        monkeypatch.setattr(train, "make_model", lambda *a: model)
        monkeypatch.setattr(bench, "make_model", lambda *a: model)
        yield cfg, meta, model, tmp_path / "source.pt"


def test_benchmark_refuses_an_adamw_step_rounded_to_zero(experiment, monkeypatch):
    cfg, meta, model, source = experiment
    cfg = replace(cfg, lr=1.e-60, warmup_steps=0)
    train._save(source, model=model.state_dict(), meta=train._data_and_meta(cfg)[1], epoch=0)
    monkeypatch.setattr(bench, "_measure_pair", lambda *a: pytest.fail("timed a zero step"))
    before = bench.parameter_snapshot(model)
    with pytest.raises(ValueError, match="nonzero native update"):
        bench.benchmark(cfg, source, chunk_size=3)
    torch.testing.assert_close(bench.parameter_snapshot(model), before, rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", pytest.param(
    "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
)])
@pytest.mark.parametrize("maps_only", [False, True], ids=["grouped", "maps_update"])
def test_excess_error_never_reaches_timing_or_changes_state(
        experiment, monkeypatch, capsys, device, maps_only):
    cfg, meta, model, source = experiment
    model.to(device).eval()
    train._save(source, model=model.state_dict(), meta=meta, epoch=0)
    contents = source.read_bytes()
    before = bench.parameter_snapshot(model)
    next(model.parameters()).grad = torch.ones_like(next(model.parameters()))
    gradients = bench.gradient_snapshot(model)
    rng = torch.get_rng_state()
    gpu = torch.cuda.get_rng_state() if device == "cuda" else None
    trial, seen = bench._trial, []

    def perturb(*args):
        result = trial(*args)
        block = args[0][0].blocks[0]
        mapped = getattr(args[0][1], "_orbital_maps", None) is not None
        seen.append((block.grouped, mapped, block.edge_chunk_size, next(block.parameters()).device.type))
        if mapped:
            # Keep H, loss and all gradients real. Perturb only the captured update.
            param = next(t for t in result["after"].values() if t.numel())
            param.view(-1)[0] += 1.
        elif block.grouped:
            result["h"] = result["h"] + .1
        return result

    monkeypatch.setattr(bench, "_trial", perturb)
    monkeypatch.setattr(bench, "_measure_pair", lambda *a: pytest.fail("timed a rejected policy"))
    options = dict(orbital_maps=True) if maps_only else dict(grouped=True, chunk_size=3)
    with pytest.raises(RuntimeError, match="candidate failed numerical comparison"):
        bench.benchmark(cfg, source, device=device, **options)
    assert seen == [(False, False, 4, device), (not maps_only, maps_only, 4 if maps_only else 3, device)]
    assert not hasattr(model[1], "_orbital_maps")
    rows = [json.loads(s) for s in capsys.readouterr().out.splitlines() if s.startswith("{")]
    assert [x["event"] for x in rows] == ["benchmark", "parity"]
    error = "update_relative" if maps_only else "h_max_ha"
    assert not rows[-1]["passed"] and rows[-1]["errors"][error] > bench.LIMITS[error]
    assert source.read_bytes() == contents and torch.equal(torch.get_rng_state(), rng)
    if gpu is not None:
        assert torch.equal(torch.cuda.get_rng_state(), gpu)
    assert not model.training and not model[0].blocks[0].grouped
    assert model[0].blocks[0].edge_chunk_size == 4
    torch.testing.assert_close(bench.parameter_snapshot(model), before, rtol=0, atol=0)
    torch.testing.assert_close(bench.gradient_snapshot(model), gradients, rtol=0, atol=0)


def test_real_chunk_change_runs_three_alternating_pairs(experiment, capsys):
    cfg, meta, model, source = experiment
    train._save(source, model=model.state_dict(), meta=meta, epoch=0)
    bench.benchmark(cfg, source, chunk_size=3, repeats=3)
    rows = [json.loads(s) for s in capsys.readouterr().out.splitlines() if s.startswith("{")]
    setup, parity, native, candidate = rows
    assert setup["native_schedule"]["rows_per_chunk"] == 4
    assert setup["candidate_schedule"]["rows_per_chunk"] == 3
    assert setup["attention_rows"] == 6
    assert parity["passed"] and parity["native_update_norm"] > 0.
    assert len(native["seconds"]) == len(candidate["seconds"]) == 3


def test_unsafe_fp32_requests_use_one_native_policy_for_the_whole_run(experiment, monkeypatch, capsys):
    cfg, meta, model, source = experiment
    monkeypatch.setattr(GroupedProduct, "forward", lambda *a: pytest.fail("ran unchecked grouped"))
    train.run(cfg, source, grouped=True, stop_after=1)
    original = torch.load(source, weights_only=True)
    train.run(cfg, source, resume=True, chunk_size=3)
    before = source.read_bytes()
    train.run(cfg, source, evaluate=True, grouped=True, orbital_maps=True, chunk_size=3)
    dest = source.with_name("initialized.pt")
    train.run(cfg, dest, init_from=source, grouped=True, stop_after=1)
    assert source.read_bytes() == before
    rows = [json.loads(s) for s in capsys.readouterr().out.splitlines() if s.startswith("{")]
    policies = [r["execution"] for r in rows if r["event"] == "setup"]
    assert len(policies) == 4
    for p in policies:
        assert not p["grouped"] and not p["orbital_maps"] and p["chunk_size"] == 4
        assert not p["retain_activations"] and "FP32" in p["fallback_reason"]
    assert policies[0]["requested"]["grouped"] and policies[1]["requested"]["chunk_size"] == 3
    assert policies[2]["requested"]["orbital_maps"]
    assert original["execution"] == policies[0]
    assert torch.load(source, weights_only=True)["execution"] == policies[1]
    assert torch.load(dest, weights_only=True)["execution"] == policies[3]
    legacy = source.with_name("v1.pt")
    train._save(legacy, meta=legacy_meta(cfg), model=original["model"], epoch=1)
    migrated = source.with_name("migrated.pt")
    train.run(cfg, migrated, migrate_v1_from=legacy, grouped=True, stop_after=1)
    assert torch.load(migrated, weights_only=True)["execution"] == policies[0]

    # Raw switches are for diagnostics, even when bypassing run().
    for options in (dict(grouped=True), dict(chunk_size=3)):
        train.configure_execution(model, **options)
        with pytest.raises(ValueError, match="unverified FP32"):
            train.train_epoch(model, None, cfg, None, "cpu", 1)
        with pytest.raises(ValueError, match="unverified FP32"):
            train.validate(model, None, cfg, "cpu", 1)


@pytest.mark.parametrize("loss", [0., -1., float("inf"), float("nan")])
def test_native_loss_must_be_positive_and_finite(loss):
    state = {"1.weight": torch.ones(1)}
    trial = dict(gradients=state, after=state, loss=loss, h=torch.ones(1))
    with pytest.raises(ValueError, match="positive native loss"):
        bench._compare(state, trial, trial, "eV")


def test_zero_gradient_cannot_time_even_with_weight_decay(monkeypatch):
    model = torch.nn.Linear(1, 1)
    monkeypatch.setattr(bench, "loss_components", lambda *a: (
        model.weight, 1 + model.weight.sum() * 0, {}, {}, {}))
    with pytest.raises(ValueError, match="nonzero gradient"):
        bench._step(model, None, None, capture=True)


def test_one_pair_is_a_diagnostic_and_cannot_certify_speed(experiment, monkeypatch, capsys):
    cfg, meta, model, source = experiment
    train._save(source, model=model.state_dict(), meta=meta, epoch=0)
    monkeypatch.setattr(bench, "_measure_pair", lambda *a: pytest.fail("too few pairs"))
    bench.benchmark(cfg, source, chunk_size=3, repeats=1)
    rows = [json.loads(s) for s in capsys.readouterr().out.splitlines() if s.startswith("{")]
    assert [x["event"] for x in rows] == ["benchmark", "parity", "diagnostic"]
    assert rows[1]["passed"] and not rows[2]["timed"]
    assert all("native_over_candidate" not in row for row in rows)


def test_benchmark_checks_the_reference_in_the_model(experiment, monkeypatch):
    cfg, meta, model, source = experiment
    weights = model.state_dict()
    weights["1.overlap_reference._extra_state"]["coefficient"] = 0.
    train._save(source, meta=meta, model=weights, epoch=0)
    monkeypatch.setattr(bench, "_trial", lambda *a: pytest.fail("wrong reference reached a trial"))
    with pytest.raises(ValueError, match="reference mismatch"):
        bench.benchmark(cfg, source, grouped=True)
    assert model[1].overlap_reference.coefficient == cfg.coefficient_ev


@pytest.mark.parametrize("short", [1, 2])
def test_requested_alignment_is_independent_of_timing(experiment, monkeypatch, capsys, short):
    cfg, _, model, source = experiment
    cfg = replace(cfg, occupied=51)
    train._save(source, model=model.state_dict(), meta=train._data_and_meta(cfg)[1], epoch=0)
    edge = replace(cfg, weights={"edges": 1.e-5})
    contents = source.read_bytes()
    model.eval()
    next(model.parameters()).grad = torch.ones_like(next(model.parameters()))
    weights, gradients = bench.parameter_snapshot(model), bench.gradient_snapshot(model)
    rng = torch.get_rng_state()

    def events():
        rows = [json.loads(s) for s in capsys.readouterr().out.splitlines() if s.startswith("{")]
        assert rows[1]["passed"] and source.read_bytes() == contents
        assert not model.training and model[0].blocks[0].edge_chunk_size == 4
        assert torch.equal(torch.get_rng_state(), rng)
        torch.testing.assert_close(bench.parameter_snapshot(model), weights, rtol=0, atol=0)
        torch.testing.assert_close(bench.gradient_snapshot(model), gradients, rtol=0, atol=0)
        return rows

    alignment = bench._alignment

    def check_candidate(active, *args):
        assert active[0].blocks[0].edge_chunk_size == 3
        return alignment(active, *args)

    monkeypatch.setattr(bench, "_alignment", check_candidate)
    bench.benchmark(edge, source, chunk_size=3, repeats=3, alignment=True)
    timed = events()
    assert [r["event"] for r in timed] == ["benchmark", "parity", "native", "candidate", "alignment"]
    assert timed[-1]["ratio"] > 0 and -1 <= timed[-1]["cosine"] <= 1

    monkeypatch.setattr(bench, "_measure_pair", lambda *a: pytest.fail("timed short diagnostic"))
    path = source.with_suffix(".yaml")
    path.write_text(yaml.safe_dump(train._config_dict(edge)), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["benchmark", "--config", str(path), "--checkpoint",
                                     str(source), "--chunk-size", "3", "--repeats", str(short),
                                     "--alignment"])
    bench.main()
    rows = events()
    assert [r["event"] for r in rows] == ["benchmark", "parity", "diagnostic", "alignment"]
    assert rows[2]["timed"] is False
    assert all("native_over_candidate" not in r and "seconds" not in r for r in rows)
    assert rows[-1] == timed[-1]

    monkeypatch.setattr(bench, "_alignment", lambda *a: pytest.fail("unexpected alignment"))
    bench.benchmark(edge, source, chunk_size=3, repeats=short)
    assert [r["event"] for r in events()] == ["benchmark", "parity", "diagnostic"]
    compare = bench._compare

    def reject(initial, native, candidate, unit):
        return compare(initial, native, dict(candidate, h=candidate["h"] + .1), unit)

    monkeypatch.setattr(bench, "_compare", reject)
    with pytest.raises(RuntimeError, match="candidate failed numerical comparison"):
        bench.benchmark(edge, source, chunk_size=3, repeats=short, alignment=True)
    rejected = [json.loads(s) for s in capsys.readouterr().out.splitlines() if s.startswith("{")]
    assert [r["event"] for r in rejected] == ["benchmark", "parity"]
    assert rejected[-1]["passed"] is False


def test_maps_only_falls_back_before_any_forward(experiment, monkeypatch, capsys):
    cfg, _, model, source = experiment
    forward = train.continuous_collinear
    native = dict(grouped=False, orbital_maps=False, chunk_size=4, retain_activations=False)
    expected = dict(native, orbital_maps=True)

    def original_readout(rep, head, *args, **kwargs):
        assert not hasattr(head, "_orbital_maps")
        assert all(not b.grouped and b.recompute and b.edge_chunk_size == 4 for b in rep.blocks)
        return forward(rep, head, *args, **kwargs)

    monkeypatch.setattr(train, "continuous_collinear", original_readout)
    # Use exactly the same starting state for both fresh runs.
    seed = {k: v.clone() if torch.is_tensor(v) else v for k, v in model.state_dict().items()}
    control = source.with_name("control.pt")
    train.run(cfg, control)
    baseline = torch.load(control, weights_only=True)
    reference_rng = torch.get_rng_state()
    model.load_state_dict(seed)

    def guarded(path, **mode):
        # An earlier raw comparison could have left this template mapped.
        train.configure_execution(model, orbital_maps=True)
        assert hasattr(model[1], "_orbital_maps")
        capsys.readouterr()
        scores = train.run(cfg, path, orbital_maps=True, **mode)
        logs = [json.loads(s) for s in capsys.readouterr().out.splitlines() if s.startswith("{")]
        policy = logs[0]["execution"]
        assert {key: policy[key] for key in native} == native
        assert policy["requested"] == expected and "orbital" in policy["fallback_reason"]
        assert not hasattr(model[1], "_orbital_maps")
        saved = torch.load(path, weights_only=True)
        assert saved["execution"] == policy
        return saved, scores

    first, _ = guarded(source, stop_after=1)
    resumed, scores = guarded(source, resume=True)
    assert torch.equal(torch.get_rng_state(), reference_rng)
    assert resumed["epoch"] == baseline["epoch"] == 2
    torch.testing.assert_close(resumed["optimizer"], baseline["optimizer"], atol=0, rtol=0)
    for name, x in baseline["model"].items():
        y = resumed["model"][name]
        assert torch.equal(x, y) if torch.is_tensor(x) else x == y
    contents = source.read_bytes()
    assert guarded(source, evaluate=True)[1] == scores
    initialized, _ = guarded(source.with_name("init.pt"), init_from=source, stop_after=1)
    assert initialized["origin"] == dict(checkpoint=str(source), epoch=2)
    assert source.read_bytes() == contents
    old = source.with_name("legacy.pt")
    train._save(old, meta=legacy_meta(cfg), model=first["model"], epoch=1)
    legacy = old.read_bytes()
    migrated, _ = guarded(source.with_name("migrated.pt"), migrate_v1_from=old, stop_after=1)
    assert old.read_bytes() == legacy
    for state in (initialized, migrated):
        assert {s["step"].item() for s in state["optimizer"]["state"].values()} == {1}


def test_direct_maps_guard_uses_parameter_precision_before_side_effects(experiment):
    cfg, _, model, _ = experiment
    model.eval()
    train.configure_execution(model, orbital_maps=True)
    # This buffer alone cannot certify that the trainable model is double.
    model[0].centers = model[0].centers.double()
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    next(model.parameters()).grad = torch.ones_like(next(model.parameters()))
    before, gradients = bench.parameter_snapshot(model), bench.gradient_snapshot(model)
    rng = torch.get_rng_state()
    with pytest.raises(ValueError, match="unverified FP32"):
        train.train_epoch(model, None, cfg, opt, "cpu", 1)
    model.train()
    with pytest.raises(ValueError, match="unverified FP32"):
        train.validate(model, None, cfg, "cpu", 1)
    assert model.training and hasattr(model[1], "_orbital_maps")
    assert not opt.state and torch.equal(rng, torch.get_rng_state())
    torch.testing.assert_close(bench.parameter_snapshot(model), before, rtol=0, atol=0)
    torch.testing.assert_close(bench.gradient_snapshot(model), gradients, rtol=0, atol=0)

    model.double()
    actual = train._training_execution(model, orbital_maps=True)
    assert actual["orbital_maps"] and hasattr(model[1], "_orbital_maps")
    assert "fallback_reason" not in actual
    train._check_training_execution(model)
