# SPDX-License-Identifier: GPL-3.0-only
"""Read pilot outputs with the ordinary trainer, including interrupted arms."""
from dataclasses import replace
import json
import shutil

import pytest
import torch
import yaml

from examples import nextham_pilot as pilot
from examples import nextham_train as train
from hamgnn.models.nextham.grouped import GroupedProduct
from test_nextham_checkpoints import legacy_meta, small_config


def test_pilot_checks_version_and_semantics_before_calibration(tmp_path, monkeypatch):
    cfg = small_config(tmp_path, occupied=51)
    source, out = tmp_path / "source.pt", tmp_path / "arms"
    _, meta = train._data_and_meta(cfg)
    monkeypatch.setattr(train, "make_model", lambda *a: pytest.fail("past checkpoint guard"))
    for saved, reason in ((legacy_meta(cfg), "version 1"), (dict(meta, version=99), "version 99"),
                          (dict(meta, model_semantics="unknown"), "semantics"),
                          (dict(meta, sources="changed"), "mismatch"),
                          (dict(meta, val=[0]), "mismatch"),
                          (dict(meta, config=dict(meta["config"], lr=.5)), "mismatch")):
        torch.save(dict(meta=saved), source)
        before = source.read_bytes()
        with pytest.raises(ValueError, match=reason):
            pilot.run_pilot(cfg, source, out)
        assert source.read_bytes() == before and not out.exists()


def test_kpoint_representations_are_equivalent_only_after_validation(tmp_path):
    cfg = small_config(tmp_path, kpoint=(.125, 0, 0),
                       train_kpoints=[(.25, .5, 0), [0, 0, 0]])
    _, meta = train._data_and_meta(cfg)
    config = meta["config"]
    assert cfg.kpoint == [.125, 0, 0] and cfg.train_kpoints == [[.25, .5, 0], [0, 0, 0]]
    assert yaml.safe_load(yaml.safe_dump(config)) == config
    path = tmp_path / "coordinates.pt"
    # Earlier Python callers could supply tuples. A representation change
    # cannot hide an invalid coordinate, different mesh order or file change.
    old = dict(config, kpoint=tuple(cfg.kpoint), train_kpoints=list(map(tuple, cfg.train_kpoints)))
    torch.save(dict(meta=dict(meta, config=old)), path)
    train._load(path, meta)
    legacy = legacy_meta(cfg)
    torch.save(dict(meta=dict(legacy, config=old), epoch=0, model={}), path)
    assert train._load(path, meta, migrate_v1=True)["origin"]["version"] == 1
    with pytest.raises(ValueError, match="version 1"):
        train._load(path, meta)
    for change in (dict(kpoint=(.25, 0, 0)), dict(train_kpoints=old["train_kpoints"][::-1]),
                   dict(train_kpoints=[(.25, .5, 0), (0, 0, False)]),
                   dict(kpoint=(.125, False, 0)), dict(kpoint=(.125, 0, float("nan"))),
                   dict(kpoint=(.125, 0)), dict(train_kpoints=[(.25, .5, 0), ("0", 0, 0)])):
        torch.save(dict(meta=dict(meta, config=dict(old, **change))), path)
        with pytest.raises(ValueError, match="mismatch|kpoint"):
            train._load(path, meta)
    _, fixed = train._data_and_meta(replace(cfg, train_kpoints=None))
    assert "train_kpoints" not in fixed["config"]


@pytest.mark.parametrize("bad", [(True, 0, 0), (0, 0), (0, 0, "0"), (0, 0, float("inf"))])
def test_invalid_coordinates_remain_invalid(bad):
    args = ("graph.npz", "split.npz", "r.npy", 16., 1.)
    with pytest.raises(ValueError, match="kpoint"):
        train.Config(*args, kpoint=bad)
    with pytest.raises(ValueError, match="train_kpoints"):
        train.Config(*args, train_kpoints=[bad])


@pytest.fixture
def source_run(tmp_path, monkeypatch):
    with torch.random.fork_rng(devices=[]), torch.jit.optimized_execution(False):
        cfg = small_config(tmp_path, coefficient_ev=-12., occupied=51,
                           kpoint=[.25, 0., 0.])
        torch.manual_seed(cfg.seed)
        data, meta = train._data_and_meta(cfg)
        model = train.make_model(data, cfg)
        source = tmp_path / "source.pt"
        train._save(source, meta=meta, epoch=0, model=model.state_dict())
        monkeypatch.setattr(train, "make_model", lambda *a: model)
        yield cfg, model, source


def test_tuple_input_round_trips_both_yaml_files(source_run, tmp_path):
    cfg, model, _ = source_run
    source = tmp_path / "tuple.pt"
    cfg = replace(cfg, kpoint=tuple(cfg.kpoint))
    # Start both Python and pilot sides from a tuple independently of
    # whether the source was originally created via a list.
    _, meta = train._data_and_meta(cfg)
    train._save(source, meta=meta, model=model.state_dict(), epoch=0)
    out = tmp_path / "tuple"
    pilot.run_pilot(cfg, source, out, epochs=1)
    for arm in ("matrix", "edges"):
        values = yaml.safe_load((out / f"{arm}.yaml").read_text())
        assert values["kpoint"] == [.25, 0., 0.]
        path = out / f"{arm}.pt"
        restored = train.Config(**values)
        loaded = train._load(path, train._data_and_meta(restored)[1])
        assert loaded["meta"]["config"] == values
        before = path.read_bytes()
        train.run(restored, path, evaluate=True)
        assert path.read_bytes() == before


def test_both_arms_fall_back_before_calibration(source_run, tmp_path, monkeypatch, capsys):
    cfg, model, source = source_run
    out = tmp_path / "guarded"
    before = source.read_bytes()
    monkeypatch.setattr(GroupedProduct, "forward", lambda *a: pytest.fail("unverified kernel"))
    pilot.run_pilot(cfg, source, out, epochs=1, grouped=True, orbital_maps=True, chunk_size=3)
    assert before == source.read_bytes()
    rows = [json.loads(s) for s in capsys.readouterr().out.splitlines() if s.startswith("{")]
    policy = next(row["execution"] for row in rows if row["event"] == "pilot")
    assert policy["requested"]["grouped"] and policy["requested"]["chunk_size"] == 3
    assert "FP32" in policy["fallback_reason"] and policy["chunk_size"] == 4
    assert not policy["grouped"] and not policy["orbital_maps"] and not policy["retain_activations"]
    states = [torch.load(out / f"{arm}.pt", weights_only=True) for arm in ("matrix", "edges")]
    assert all(state["execution"] == policy for state in states)
    assert states[0]["calibration"] == states[1]["calibration"]
    assert not model[0].blocks[0].grouped and not hasattr(model[1], "_orbital_maps")


def test_maps_only_pilot_matches_native_from_calibration_to_both_files(
        source_run, tmp_path, monkeypatch, capsys):
    cfg, model, source = source_run
    before = source.read_bytes()
    native = dict(grouped=False, orbital_maps=False, retain_activations=False, chunk_size=4)
    readout = train.continuous_collinear
    calls = []

    def check_readout(rep, head, *args, **kwargs):
        assert not hasattr(head, "_orbital_maps")
        assert all(not b.grouped and b.recompute and b.edge_chunk_size == 4 for b in rep.blocks)
        calls.append(rep.training)
        return readout(rep, head, *args, **kwargs)

    monkeypatch.setattr(train, "continuous_collinear", check_readout)
    control, guarded = tmp_path / "native", tmp_path / "guarded"
    pilot.run_pilot(cfg, source, control, epochs=1)
    expected_calls = calls.copy()
    assert expected_calls[0] and not all(expected_calls)
    calls.clear()
    reference_rng = torch.get_rng_state()
    capsys.readouterr()

    # A previous low-level experiment can leave the output head mapped.
    train.configure_execution(model, orbital_maps=True)
    assert hasattr(model[1], "_orbital_maps")
    pilot.run_pilot(cfg, source, guarded, epochs=1, orbital_maps=True)
    assert calls == expected_calls and not hasattr(model[1], "_orbital_maps")
    assert torch.equal(torch.get_rng_state(), reference_rng) and source.read_bytes() == before
    rows = [json.loads(s) for s in capsys.readouterr().out.splitlines() if s.startswith("{")]
    assert [r["event"] for r in rows[:2]] == ["pilot", "calibration"]
    policy = rows[0]["execution"]
    assert {k: policy[k] for k in native} == native
    assert policy["requested"] == dict(native, orbital_maps=True)
    assert "FP32" in policy["fallback_reason"] and "orbital" in policy["fallback_reason"]
    for arm in ("matrix", "edges"):
        assert (control / f"{arm}.yaml").read_bytes() == (guarded / f"{arm}.yaml").read_bytes()
        a, b = [torch.load(d / f"{arm}.pt", weights_only=True) for d in (control, guarded)]
        assert a["execution"] == native and b["execution"] == policy
        for key in ("calibration", "origin", "meta", "epoch"):
            assert a[key] == b[key]
        torch.testing.assert_close(a["optimizer"], b["optimizer"], rtol=0, atol=0)
        for key, t in a["model"].items():
            other = b["model"][key]
            assert torch.equal(t, other) if torch.is_tensor(t) else t == other


def test_direct_calibration_rejects_active_maps_before_reading_data(source_run):
    cfg, model, source = source_run
    train.configure_execution(model, orbital_maps=True)
    model.eval()
    p = next(model.parameters())
    p.grad = torch.ones_like(p)
    saved, rng = source.read_bytes(), torch.get_rng_state()
    param, grad = p.detach().clone(), p.grad.clone()
    with pytest.raises(ValueError, match="unverified FP32"):
        pilot._calibrate(model, None, cfg, "cpu", .05, .003)
    assert not model.training and hasattr(model[1], "_orbital_maps")
    assert torch.equal(p, param) and torch.equal(p.grad, grad)
    assert source.read_bytes() == saved and torch.equal(torch.get_rng_state(), rng)


@pytest.mark.parametrize("tuple_hidden", [False, True], ids=["default", "old_hidden_pairs"])
def test_list_input_preserves_full_calibration_across_single_arm_restart(
        source_run, tmp_path, monkeypatch, tuple_hidden):
    cfg, model, source = source_run
    assert type(cfg.kpoint) is list
    if tuple_hidden:
        # A v2 checkpoint from before the YAML fix stores tuple pairs.
        terms = [(m, str(ir)) for m, ir in model[0].irreps_node_features]
        cfg.model["irreps_hidden"] = terms
        _, meta = train._data_and_meta(cfg)
        meta["config"]["model"]["irreps_hidden"] = terms
        source = tmp_path / "old-pairs.pt"
        train._save(source, meta=meta, epoch=0, model=model.state_dict())
    out = tmp_path / "paired"
    save = train._save

    def snapshot(path, **state):
        save(path, **state)
        if state["epoch"] == 1:
            # Branch from exactly what was on disk after the first atomic
            # replace. Let the live arm finish to provide a continuous control.
            shutil.copyfile(path, tmp_path / path.name)

    with monkeypatch.context() as m:
        m.setattr(train, "_save", snapshot)
        pilot.run_pilot(cfg, source, out, epochs=2, lr=1.e-4)

    for arm in ("matrix", "edges"):
        conf = train.Config(**yaml.safe_load((out / f"{arm}.yaml").read_text()))
        interrupted = tmp_path / f"{arm}.pt"
        endpoint = out / f"{arm}.pt"
        first, full = [torch.load(p, weights_only=True) for p in (interrupted, endpoint)]
        assert first["epoch"] == 1 and full["epoch"] == 2
        resumed = train.run(conf, interrupted, resume=True)
        final = torch.load(interrupted, weights_only=True)
        assert final["epoch"] == 2
        for key in ("calibration", "origin", "meta", "execution"):
            assert final[key] == first[key] == full[key]
        assert set(final["calibration"]) >= {
            "indices", "structures", "matrix_norm", "edge_norm", "cosine", "target_ratio",
            "max_weight", "edge_weight", "achieved_ratio", "capped",
        }
        assert conf.weights["edges"] == (0. if arm == "matrix" else final["calibration"]["edge_weight"])
        assert {v["step"].item() for v in final["optimizer"]["state"].values()} == {2}
        torch.testing.assert_close(final["optimizer"], full["optimizer"], atol=0, rtol=0)
        for name, value in final["model"].items():
            if torch.is_tensor(value):
                assert torch.equal(value, full["model"][name]), name
            else:
                assert value == full["model"][name]
        assert train.run(conf, endpoint, evaluate=True) == resumed

    fresh = tmp_path / "fresh.pt"
    train.run(conf, fresh, init_from=endpoint, stop_after=1)
    new = torch.load(fresh, weights_only=True)
    assert new["origin"] == dict(checkpoint=str(endpoint), epoch=2)
    assert "calibration" not in new and new["epoch"] == 1
