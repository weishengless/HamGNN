# SPDX-License-Identifier: GPL-3.0-only
"""New processes see only the saved checkpoint, request and geometry or label files."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest
import torch
import yaml

from examples.nextham_smoke import synthetic_graph
from hamgnn.models.nextham.prediction_io import read_prediction
from test_nextham_inference import MOMENTS, geometry, run
from test_nextham_inference_io import FRAME


# Install this before Python imports the CLI. Guard failed opens as well as
# successful reads and metadata probes on the training and sealed directories.
_GUARD = """
import os, sys
import torch
from hamgnn.models.nextham.training_data import TrainingData
from hamgnn.models.overlap_reference import OverlapReference

blocked = tuple(os.environ["FORBIDDEN"].split(os.pathsep))

def forbidden(*args, **kwargs):
    raise AssertionError("training operation in inference")

def guard(path):
    if isinstance(path, (str, bytes, os.PathLike)):
        if os.path.abspath(os.fsdecode(path)).startswith(blocked):
            forbidden()

def watch(event, args):
    if event == "open":
        guard(args[0])

def checked(function):
    def wrapper(path, *args, **kwargs):
        guard(path)
        return function(path, *args, **kwargs)
    return wrapper

sys.addaudithook(watch)
for name in ("stat", "lstat", "access"):
    setattr(os, name, checked(getattr(os, name)))
TrainingData.__init__ = OverlapReference.fit = torch.optim.Optimizer.__init__ = forbidden
torch.optim.Optimizer.load_state_dict = forbidden
print("training access guarded", file=sys.stderr)
"""


def cli(tmp_path, command, *args, guard=None, success=True):
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=str(root))
    if guard:
        (tmp_path / "sitecustomize.py").write_text(_GUARD, encoding="utf-8")
        env.update(FORBIDDEN=guard, PYTHONPATH=os.pathsep.join([str(tmp_path), str(root)]))
    module = "hamgnn.main" if command == "main" else f"examples.nextham_{command}"
    proc = subprocess.run([sys.executable, "-m", module, *map(str, args)],
                          cwd=tmp_path, env=env, capture_output=True, text=True, timeout=240)
    if guard:
        assert "training access guarded" in proc.stderr
    assert (proc.returncode == 0) == success, proc.stderr
    return proc


def test_standard_yaml_forward_and_isolation(run, tmp_path):
    from test_nextham_inference_a14 import save_rows
    from test_nextham_inference_evidence import inputs

    checkpoint, original, expected, coefficient, standalone = run
    row, _ = inputs(tmp_path)
    sealed = tmp_path / "sealed"
    sealed.mkdir()
    (tmp_path / row["labels"]).rename(sealed / "labels.npz")
    row["labels"] = "sealed/labels.npz"
    other = dict(row, frame_id="unused", graph="sealed/test.npz", moments="sealed/test.npy")
    pin = save_rows(tmp_path / "inputs.jsonl", [other, row])
    (tmp_path / "frame.json").write_text(json.dumps(FRAME))
    example = Path(__file__).resolve().parents[1] / "examples/nextham_predict.yaml"
    config = yaml.safe_load(example.read_text())
    config["setup"]["checkpoint_path"] = str(checkpoint)
    config["prediction"]["input_map_sha256"] = pin
    config["dataset_params"] = dict(graph_data_path="sealed/test.npz", split_file="sealed/split.npz")
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config))
    result = cli(tmp_path, "main", "--config", "config.yaml", guard=os.pathsep.join([original, str(sealed)]))
    assert "inputs.jsonl" not in result.stdout and "sealed/test.npz" not in result.stdout

    prediction = read_prediction(tmp_path / "predictions/f0.json", frame=FRAME)
    direct = standalone.predict(geometry(), signed_moments=MOMENTS)
    torch.testing.assert_close(prediction.h, expected)
    torch.testing.assert_close(prediction.h, direct)
    assert prediction.metadata["coefficient_ev"] == coefficient
    assert prediction.metadata["input_evidence"]["input_map_sha256"] == pin
    assert prediction.metadata["checkpoint_id"] == standalone.provenance["checkpoint_id"]
    assert prediction.metadata["execution"] == standalone.provenance["execution"]


def test_standard_yaml_preflight(tmp_path, monkeypatch):
    from hamgnn import main

    monkeypatch.setattr(main, "prepare_dataset", lambda *_: pytest.fail("opened legacy dataset"))
    path = tmp_path / "config.yaml"
    path.write_text("setup: {GNN_Net: NextHAM, stage: predict}\n")
    config = main.load_config(str(path))
    frame = tmp_path / "frame.json"
    frame.write_text(json.dumps(dict(FRAME, split="test")))
    private = tmp_path / "map.jsonl"
    config.prediction = dict(frame=str(frame), input_map=str(private), input_map_sha256="0" * 64)
    with pytest.raises(ValueError, match="sealed test"):
        main.train_and_evaluate(config)
    frame.write_text(json.dumps(FRAME))
    private.write_text("{}\n")
    with pytest.raises(ValueError, match="pinned SHA-256 mismatch"):
        main.train_and_evaluate(config)
    config.setup.num_gpus = 2
    with pytest.raises(ValueError, match="one GPU"):
        main.build_hamgnn_model(config)
    for stage in ("fit", "test"):
        config.setup.stage = stage
        with pytest.raises(ValueError, match="stage=predict"):
            main.train_and_evaluate(config)


def test_isolated_predict_and_score_cli(run, tmp_path):
    path, original, expected, _, _ = run
    g = geometry()
    np.savez(tmp_path / "geometry.npz", graph={0: g})
    np.save(tmp_path / "new.npy", MOMENTS)
    truth = synthetic_graph()
    truth.Son, truth.Soff = truth.Sgon * 1.1, truth.Sgoff * .8
    for key in ("Hon0", "Hoff0", "Sgon", "Sgoff", "h0_independent"):
        del truth[key]
    np.savez(tmp_path / "labels.npz", graph={0: truth})
    (tmp_path / "frame.json").write_text(json.dumps(FRAME), encoding="utf-8")
    predict = ["--checkpoint", path, "--output-dir", "predictions", "--no-jit-opt"]
    score = ["--predictions", "predictions", "--output-dir", "scores", "--occupied", "51",
             "--kpoint", "0", "0", "0", "--kpoint", ".125", "0", "0", "--export-frame", "f0"]
    if torch.load(path, weights_only=True)["meta"]["config"]["coefficient_ev"] is None:
        parent = tmp_path / "lists"
        parent.mkdir()
        other = dict(FRAME, frame_id="f1")
        for name, frames, files in (
            ("inputs", [FRAME, other], dict(graph="../geometry.npz", moments="../new.npy")),
            ("targets", [other, FRAME], dict(labels="../labels.npz")),
        ):
            body = "".join(json.dumps(dict(f, **files)) + "\n" for f in frames)
            (parent / name).write_text(body, encoding="utf-8")
        predict += ["--manifest", "lists/inputs"]
        score += ["--manifest", "lists/targets"]
    else:
        predict += ["--graph", "geometry.npz", "--moments", "new.npy", "--frame", "frame.json"]
        score += ["--labels", "labels.npz", "--frame", "frame.json"]
    cli(tmp_path, "predict", *predict, guard=original)
    out = tmp_path / "predictions/f0.json"
    prediction = read_prediction(out, frame=FRAME)
    assert torch.equal(prediction.h, expected)
    assert original not in out.read_text()
    cli(tmp_path, "score", *score, guard=original)
    rows = [json.loads(line) for line in (tmp_path / "scores/frames.jsonl").read_text().splitlines()]
    assert [r["frame_id"] for r in rows] == (["f1", "f0"] if "--manifest" in score else ["f0"])
    assert all(len(r["spectrum"]["points"]) == 2 for r in rows)
    assert len(list((tmp_path / "scores/kpairs").rglob("*.json"))) == 2
    summary, = json.loads((tmp_path / "scores/summary.json").read_text())
    assert summary["frames"] == len(rows)
    assert summary["matrix"]["all"]["both"]["pooled"]["count"] == len(rows) * 7802


def test_cli_duplicate_or_preexisting_outputs(tmp_path):
    row = dict(FRAME, graph="absent.npz", moments="absent.npy")
    (tmp_path / "list").write_text((json.dumps(row) + "\n") * 2)
    args = ["--manifest", "list", "--output-dir", "out", "--checkpoint", "absent.pt"]
    error = cli(tmp_path, "predict", *args, success=False)
    assert "duplicate frame_id" in error.stderr
    assert not (tmp_path / "out").exists()
    (tmp_path / "out").mkdir()
    (tmp_path / "out/f0.npz").write_bytes(b"partial")
    (tmp_path / "list").write_text(json.dumps(row))
    error = cli(tmp_path, "predict", *args, success=False)
    assert "FileExistsError" in error.stderr
    assert (tmp_path / "out/f0.npz").read_bytes() == b"partial"


def test_pinned_development_cli(run, tmp_path):
    from test_nextham_inference_a14 import authorize, roster, save_rows
    from test_nextham_inference_evidence import inputs

    checkpoint, original, expected, _, predictor = run
    grant = tmp_path / "grant.jsonl"
    grant_hash = save_rows(grant, roster())
    frame = authorize(grant, grant_hash)["f0"]
    record, _ = inputs(tmp_path, frame=frame)
    private_map = tmp_path / "locations.jsonl"
    map_hash = save_rows(private_map, [dict(record, grant_sha256=grant_hash)])
    common = ["--a14-panel", "synthetic", "--a14-manifest", grant, "--a14-sha256", grant_hash, "--data-version", "mock-v2",
              "--frame-id", "f0", "--input-map", private_map, "--input-map-sha256", map_hash]
    cli(tmp_path, "predict", *common, "--checkpoint", checkpoint, "--no-jit-opt",
        "--output-dir", "verified", guard=original)
    saved = read_prediction(tmp_path / "verified/f0.json", frame=frame)
    assert torch.equal(saved.h, expected)
    assert saved.metadata["input_evidence"]["grant_sha256"] == grant_hash
    assert saved.metadata["input_evidence"]["input_map_sha256"] == map_hash
    cli(tmp_path, "score", *common, "--predictions", "verified", "--output-dir", "scores",
        "--occupied", 51, "--export-frame", "f0", guard=original)
    row = json.loads((tmp_path / "scores/frames.jsonl").read_text())
    assert row["input_status"] == "pinned"
    assert row["prediction_sha256"] == saved.metadata["record_sha256"]
    assert row["spectrum"]["points"][0]["record_sha256"]
    assert str(tmp_path) not in json.dumps(row)
