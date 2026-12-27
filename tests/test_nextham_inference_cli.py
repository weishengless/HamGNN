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

from examples.nextham_smoke import synthetic_graph
from hamgnn.models.nextham.prediction_io import read_prediction
from test_nextham_inference import MOMENTS, geometry, run
from test_nextham_inference_io import FRAME


# Install this before Python imports the CLI. Guard failed opens as well as
# successful reads and metadata probes on the removed synthetic input directory.
_GUARD = """
import os, sys
import torch
from hamgnn.models.nextham.training_data import TrainingData
from hamgnn.models.overlap_reference import OverlapReference

def forbidden(*args, **kwargs):
    raise AssertionError("training operation in inference")

def guard(path):
    if isinstance(path, (str, bytes, os.PathLike)):
        if os.path.abspath(os.fsdecode(path)).startswith(os.environ["FORBIDDEN"]):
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
    proc = subprocess.run([sys.executable, "-m", f"examples.nextham_{command}", *map(str, args)],
                          cwd=tmp_path, env=env, capture_output=True, text=True, timeout=240)
    if guard:
        assert "training access guarded" in proc.stderr
    assert (proc.returncode == 0) == success, proc.stderr
    return proc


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
