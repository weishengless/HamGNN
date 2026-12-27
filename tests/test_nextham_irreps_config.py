# SPDX-License-Identifier: GPL-3.0-only
"""Keep the hidden representation identity across Python, YAML and checkpoints."""
from dataclasses import replace

from e3nn import o3
import pytest
import torch
import yaml

from examples import nextham_pilot as pilot
from examples import nextham_train as train
from hamgnn.models.nextham.representation import _DEFAULT_HIDDEN
from test_nextham_checkpoints import small_config


def test_sequence_metadata_preserves_terms_and_string_configs(tmp_path):
    base = small_config(tmp_path)
    assert "irreps_hidden" not in train._config_dict(base)["model"]
    text = "2x0e + 1x0e + 0x2e + 1x1o"
    cfg = replace(base, model={"irreps_hidden": text})
    assert train._config_dict(cfg)["model"]["irreps_hidden"] == text
    terms = [(2, "0e"), (1, (0, 1)), (0, "2e"), (1, (1, -1))]
    expected = [[2, "0e"], [1, "0e"], [0, "2e"], [1, "1o"]]
    for value in (terms, tuple(terms), yaml.safe_load(yaml.safe_dump(terms)), o3.Irreps(text)):
        model = {"irreps_hidden": value, "other": ("unchanged",)}
        cfg = replace(base, model=model)
        assert train._config_dict(cfg)["model"] == {"irreps_hidden": expected, "other": ("unchanged",)}
        assert model["irreps_hidden"] is value
        cfg.model["irreps_hidden"] = value
        assert train._config_dict(cfg)["model"]["irreps_hidden"] == expected
        assert cfg.model["irreps_hidden"] is value


def test_tuple_checkpoint_only_accepts_the_same_representation(tmp_path):
    cfg = small_config(tmp_path)
    terms = [(2, "0e"), (1, "1o")]
    cfg.model["irreps_hidden"] = [list(t) for t in terms]
    _, meta = train._data_and_meta(cfg)
    path = tmp_path / "model.pt"

    def save(**changes):
        config = dict(meta["config"], model=dict(cfg.model, **changes))
        torch.save(dict(meta=dict(meta, config=config)), path)

    save(irreps_hidden=terms)
    before = path.read_bytes()
    train._load(path, meta)
    assert path.read_bytes() == before
    for value in (terms[::-1], [(3, "0e"), (1, "1o")], [(2, "0e"), (1, "2o")],
                  [(2, "0e"), (1, "1e")], [(2, "0e"), (True, "1o")], [(2, "0e"), (1, (True, -1))],
                  [(2, (0, True)), (1, "1o")], "2x0e+1x1o"):
        save(irreps_hidden=value)
        with pytest.raises(ValueError, match="irreps_hidden|mismatch"):
            train._load(path, meta)
    save(extra=True)
    with pytest.raises(ValueError, match="mismatch"):
        train._load(path, meta)


@pytest.mark.parametrize("term", [(True, "0e"), (1., "0e"), (-1, "0e"), (1, "bad"),
                                  (1, (0, 0)), (1, (0, 1.)), (1, [-1, 1]), (1,)])
def test_invalid_hidden_terms(term):
    with pytest.raises(ValueError, match="irreps_hidden"):
        cfg = train.Config("g", "s", "r", 16., 1., model={"irreps_hidden": [(1, "0e"), term]})
        train._config_dict(cfg)


def test_both_pilot_arms_reload_sequence_yaml(tmp_path):
    cfg = small_config(tmp_path, occupied=51, coefficient_ev=-12.)
    cfg.model["irreps_hidden"] = [(m, str(ir)) for m, ir in o3.Irreps(_DEFAULT_HIDDEN)]
    source, out = tmp_path / "source.pt", tmp_path / "arms"
    with torch.random.fork_rng(devices=[]), torch.jit.optimized_execution(False):
        torch.manual_seed(cfg.seed)
        data, meta = train._data_and_meta(cfg)
        model = train.make_model(data, cfg)
        assert model[0].irreps_node_features == o3.Irreps(_DEFAULT_HIDDEN)
        train._save(source, meta=meta, model=model.state_dict(), epoch=0)
        pilot.run_pilot(cfg, source, out, epochs=1)
        for arm in ("matrix", "edges"):
            values = yaml.safe_load((out / f"{arm}.yaml").read_text())
            restored, path = train.Config(**values), out / f"{arm}.pt"
            state = train._load(path, train._data_and_meta(restored)[1])
            assert state["meta"]["config"] == values
            assert state["epoch"] == 1 and state["calibration"]["indices"]
            before = path.read_bytes()
            train.run(restored, path, evaluate=True)
            original = restored.model["irreps_hidden"]
            # Only a change of container is equivalent. Never collapse or
            # reorder terms, even when two channels have equal dimensions.
            pairs = [tuple(term) for term in original]
            restored.model["irreps_hidden"] = pairs
            train._load(path, train._data_and_meta(restored)[1])
            m, ir = pairs[1]
            assert ir == "1o"
            for changed in (pairs[::-1], [pairs[0], (m + 1, ir), *pairs[2:]],
                            [pairs[0], (m, "1e"), *pairs[2:]], [pairs[0], (m, "2o"), *pairs[2:]]):
                restored.model["irreps_hidden"] = changed
                with pytest.raises(ValueError, match="mismatch"):
                    train._load(path, train._data_and_meta(restored)[1])
            assert path.read_bytes() == before
