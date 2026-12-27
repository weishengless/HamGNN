# SPDX-License-Identifier: GPL-3.0-only
"""File format changes and changes to the forward function are independent."""
from dataclasses import asdict, replace
import hashlib
import json

import numpy as np
import pytest
import torch
from e3nn import o3

from examples import nextham_train as train
from examples.nextham_smoke import synthetic_graph
from hamgnn.models.nextham.transformer import _IrrepLayerNorm


def small_config(root, **options):
    graph = synthetic_graph()
    graph.Son, graph.Soff = 1.1 * graph.Sgon, .8 * graph.Sgoff
    other = graph.clone()
    other.Hon[:, 0] += .01 * graph.Sgon
    np.savez(root / "graphs.npz", graph={0: graph, 1: graph.clone(), 2: other})
    np.savez(root / "split.npz", train_idx=[2, 0], val_idx=[1])
    np.save(root / "r.npy", [8., 8.])
    return train.Config(
        root / "graphs.npz", root / "split.npz", root / "r.npy", 16., 1.,
        seed=209, epochs=2, structures_per_step=2, warmup_steps=1,
        model=dict(num_layers=1, num_heads=1, lmax=1, num_radial=4, radial_hidden=4,
                   edge_chunk_size=4), **options,
    )


def legacy_meta(cfg):
    # Reproduce the exact v1 schema, including the source signature.
    data = train.TrainingData(cfg.npz, cfg.split, radii=cfg.radii, moments=cfg.moments,
                              cutoff=cfg.cutoff, width=cfg.width)
    config = asdict(cfg)
    if config.get("train_kpoints") is None:
        config.pop("train_kpoints", None)
    return dict(version=1, config=config, train=data.train_idx, val=data.val_idx,
                sources=data.source_signature(), basis=data.basis_def, radii=data.radii,
                exchange_mode="periodic")


def test_identical_keys_do_not_identify_the_normalization():
    norm = _IrrepLayerNorm(o3.Irreps("1x1o")).double()
    norm.load_state_dict({"weight": torch.ones(1), "bias": torch.empty(0)}, strict=True)
    x = torch.full((1, 3), 1.e-5, dtype=torch.double)
    legacy = x / (x.square().mean() + 1.e-5).sqrt()
    assert legacy[0, 0].item() == pytest.approx(.0031622618489)
    assert norm(x)[0, 0].item() == pytest.approx(.00001003152246, abs=1.e-14)


@pytest.mark.parametrize("mode", ["resume", "evaluate"])
def test_v1_refused_before_model_or_optimizer(tmp_path, monkeypatch, mode):
    cfg = small_config(tmp_path)
    source = tmp_path / "old.pt"
    torch.save(dict(meta=legacy_meta(cfg), epoch=1), source)
    before = source.read_bytes()
    monkeypatch.setattr(train, "make_model", lambda *a: pytest.fail("past checkpoint guard"))
    with pytest.raises(ValueError, match="version 1"):
        train.run(cfg, source, **{mode: True})
    assert source.read_bytes() == before


def test_reject_unknown_formats_and_semantics(tmp_path):
    cfg = small_config(tmp_path)
    _, meta = train._data_and_meta(cfg)
    assert meta["version"] == 2 and "nonscalar" in meta["model_semantics"]
    source = tmp_path / "unknown.pt"
    for key, value in (("version", None), ("version", 99), ("version", 2.),
                       ("model_semantics", None), ("model_semantics", "other")):
        saved = dict(meta)
        if value is None:
            del saved[key]
        else:
            saved[key] = value
        torch.save(dict(meta=saved), source)
        with pytest.raises(ValueError, match="version|semantics"):
            train._load(source, meta)
        with pytest.raises(ValueError, match="version|semantics"):
            train._load(source, meta, migrate_v1=True)


def test_migration_requires_the_exact_v1_experiment(tmp_path):
    cfg = small_config(tmp_path)
    _, meta = train._data_and_meta(cfg)
    legacy = legacy_meta(cfg)
    source = tmp_path / "source.pt"
    for changed in (dict(config=dict(legacy["config"], lr=.5)), dict(sources="other"),
                    dict(train=[0, 2]), dict(val=[0]), dict(basis={}), dict(radii={}),
                    dict(exchange_mode="cell"), dict(model_semantics="unexpected"),
                    dict(version=True)):
        torch.save(dict(meta=dict(legacy, **changed), epoch=1), source)
        with pytest.raises(ValueError, match="version|semantics|mismatch"):
            train._load(source, meta, migrate_v1=True)


def test_migration_starts_at_zero_and_keeps_only_weights_and_reference(tmp_path, monkeypatch, capsys):
    cfg = small_config(tmp_path)
    source, dest = tmp_path / "source.pt", tmp_path / "new.pt"
    with torch.random.fork_rng(devices=[]), torch.jit.optimized_execution(False):
        torch.manual_seed(cfg.seed)
        model = train.make_model(train._data_and_meta(cfg)[0], cfg)
        monkeypatch.setattr(train, "make_model", lambda *a: model)
        train.run(cfg, tmp_path / "seed.pt")
        seed = torch.load(tmp_path / "seed.pt", weights_only=True)
        # A v1 file can contain optimizer and pilot records. Neither is portable.
        torch.save(dict(meta=legacy_meta(cfg), model=seed["model"], epoch=2,
                        calibration={"indices": [2, 0]}, optimizer=seed["optimizer"]), source)
        before = source.read_bytes()
        key = "1.overlap_reference._extra_state"
        invalid = dict(seed["model"], **{key: dict(seed["model"][key], unit="Hartree")})
        with pytest.raises(ValueError, match="reference mismatch"):
            train._restore_weights(model, invalid)
        key = next(iter(dict(model.named_parameters())))
        invalid = dict(seed["model"], **{key: seed["model"][key].double()})
        with pytest.raises(ValueError, match="incompatible checkpoint parameter"):
            train._restore_weights(model, invalid)
        with pytest.raises(FileExistsError):
            train.run(cfg, source, migrate_v1_from=source)
        with pytest.raises(ValueError, match="choose one"):
            train.run(cfg, dest, migrate_v1_from=source, resume=True)
        with pytest.raises(ValueError, match="mismatch"):
            train.run(replace(cfg, weights={"pp": 0.}), dest, migrate_v1_from=source)
        assert not dest.exists()
        with torch.no_grad():
            next(model.parameters()).add_(.25)
        zero = tmp_path / "epoch-zero.pt"
        with pytest.raises(ValueError, match="stop_after"):
            train.run(cfg, zero, stop_after=0)
        capsys.readouterr()
        baseline = train.run(cfg, zero, migrate_v1_from=source, stop_after=0)
        initial = torch.load(zero, weights_only=True)
        assert initial["epoch"] == 0 and not initial["optimizer"]["state"]
        assert "calibration" not in initial
        for name, value in seed["model"].items():
            if torch.is_tensor(value):
                assert torch.equal(value, initial["model"][name]), name
            else:
                assert value == initial["model"][name]
        assert train.run(cfg, zero, evaluate=True) == baseline
        capsys.readouterr()
        train.run(cfg, dest, migrate_v1_from=source, stop_after=1)
        events = [json.loads(row) for row in capsys.readouterr().out.splitlines()
                  if row.startswith("{")]
        assert events[0]["epoch"] == 0
        assert events[0]["coefficient_ev"] == model[1].overlap_reference.coefficient
        assert events[1]["event"] == "validation" and events[1]["epoch"] == 0
        assert events[2]["step"] == 1 and events[2]["lr"] == cfg.lr_floor
        migrated = torch.load(dest, weights_only=True)
        assert migrated["epoch"] == 1 and "calibration" not in migrated
        assert {s["step"].item() for s in migrated["optimizer"]["state"].values()} == {1}
        origin = migrated["origin"]
        assert initial["origin"] == origin
        assert origin["sha256"] == hashlib.sha256(before).hexdigest()
        assert origin["version"] == 1 and origin["epoch"] == 2
        assert origin["model_semantics"] == migrated["meta"]["model_semantics"]
        assert events[0]["origin"] == origin and migrated["meta"] == seed["meta"]
        assert train.run(cfg, tmp_path / "seed.pt", evaluate=True)["loss_ev2"] == events[1]["loss_ev2"]
        train.run(cfg, dest, resume=True)
        assert torch.load(dest, weights_only=True)["origin"] == origin
        assert source.read_bytes() == before


def test_init_from_only_changes_loss_weights(tmp_path, monkeypatch):
    cfg = small_config(tmp_path, occupied=51)
    source = tmp_path / "source.pt"
    dest = tmp_path / "new.pt"
    monkeypatch.setattr(train, "make_model", lambda *a: pytest.fail("past checkpoint guard"))
    _, meta = train._data_and_meta(cfg)
    changed = replace(cfg, weights={"edges": .001})
    for saved, reason in (
        (legacy_meta(cfg), "version 1"),
        (dict(meta, version=99), "version 99"),
        (dict(meta, model_semantics="incompatible"), "semantics"),
        (dict(meta, config=dict(meta["config"], lr=.01)), "mismatch"),
        (dict(meta, config=dict(meta["config"], weights={"unknown": 1.})), "weights"),
    ):
        torch.save(dict(meta=saved), source)
        before = source.read_bytes()
        with pytest.raises(ValueError, match=reason):
            train.run(changed, dest, init_from=source)
        assert source.read_bytes() == before and not dest.exists()
    with pytest.raises(ValueError, match="choose one"):
        train._load(source, meta, initialize=True, migrate_v1=True)


def test_sampled_k_restart_matches_all_updates_and_validation(tmp_path, capsys):
    cfg = small_config(tmp_path, occupied=51, kpoint=[.125, 0., 0.],
                       train_kpoints=[[0., 0., 0.], [.25, 0., 0.], [.5, .25, 0.]],
                       weights={"edges": .0001})
    full, split = tmp_path / "full.pt", tmp_path / "split.pt"

    def run(path, **mode):
        train.run(cfg, path, **mode)
        return [json.loads(line) for line in capsys.readouterr().out.splitlines()
                if line.startswith("{")]

    with torch.random.fork_rng(devices=[]), torch.jit.optimized_execution(False):
        continuous = run(full)
        first = run(split, stop_after=1)
        second = run(split, resume=True)
    assert second[0]["event"] == "setup" and second[0]["epoch"] == 1
    assert first[0]["coefficient_ev"] == second[0]["coefficient_ev"]
    assert continuous == first + second[1:]
    samples = [e for e in continuous if e["event"] == "sample"]
    assert len(samples) == 2
    for row in samples:
        rng = torch.Generator().manual_seed(cfg.seed + row["epoch"])
        assert row["indices"] == [[2, 0][i] for i in torch.randperm(2, generator=rng)]
        assert row["kpoint_indices"] == torch.randint(3, (2,), generator=rng).tolist()
    assert [e["lr"] for e in continuous if e["event"] == "update"] == [cfg.lr_floor, cfg.lr]
    fixed = [e for e in continuous if e["event"] == "spacing"]
    assert [(e["epoch"], e["kpoint"]) for e in fixed] == [(i, cfg.kpoint) for i in range(3)]
    left, right = [torch.load(path, weights_only=True) for path in (full, split)]
    assert {s["step"].item() for s in right["optimizer"]["state"].values()} == {2}
    for name, value in left["model"].items():
        if isinstance(value, torch.Tensor):
            assert torch.equal(value, right["model"][name]), name
        else:
            assert value == right["model"][name]
    torch.testing.assert_close(left["optimizer"], right["optimizer"], rtol=0, atol=0)


def test_fixed_reference_cannot_be_replaced_by_the_state_dict(tmp_path, monkeypatch):
    cfg = small_config(tmp_path, coefficient_ev=-12.)
    with torch.random.fork_rng(devices=[]), torch.jit.optimized_execution(False):
        data, meta = train._data_and_meta(cfg)
        model = train.make_model(data, cfg)
        monkeypatch.setattr(train, "make_model", lambda *a: model)
        source = tmp_path / "mislabelled.pt"
        state = model.state_dict()
        key = "1.overlap_reference._extra_state"
        for change in (dict(coefficient=0.), dict(residual_unit="Hartree")):
            mismatched = dict(state, **{key: dict(state[key], **change)})
            train._save(source, model=mismatched, epoch=1, meta=meta)
            before = source.read_bytes()
            with pytest.raises(ValueError, match="reference mismatch"):
                train.run(cfg, source, evaluate=True)
            assert before == source.read_bytes()
