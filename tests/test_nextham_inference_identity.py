# SPDX-License-Identifier: GPL-3.0-only
"""Contradictory identity must be refused before computation or publication."""
import json
import sys

import numpy as np
import pytest

from examples import nextham_predict as predict
from hamgnn.models.nextham.prediction_io import write_prediction
from hamgnn.models.nextham.scoring import score_prediction
from test_nextham_inference import geometry, MOMENTS
from test_nextham_inference_io import FRAME, store
from test_nextham_scoring import dimer


def test_cli_refuses_test_graph_before_forward(tmp_path, monkeypatch):
    g = geometry()
    g.frame_id, g.split = "f1", "test"
    np.savez(tmp_path / "input.npz", graph={0: g})
    np.save(tmp_path / "initial.npy", MOMENTS)
    (tmp_path / "frame.json").write_text(json.dumps(FRAME))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["predict", "--frame", "frame.json", "--graph", "input.npz",
                                     "--moments", "initial.npy", "--output-dir", "out",
                                     "--checkpoint", "checkpoint.pt"])

    class Trap:
        def predict(self, *args, **kwargs):
            pytest.fail("forward reached with contradictory identity")

    monkeypatch.setattr(predict, "load_nextham_checkpoint", lambda *a, **kw: Trap())
    with pytest.raises(ValueError, match="identity"):
        predict.main()
    assert not list((tmp_path / "out").glob("*"))


@pytest.mark.parametrize("key,bad", [
    ("dataset_id", "other"), ("data_version", "v0"), ("panel", "external"), ("parent_id", "p1"),
    ("frame_id", "f1"), ("split", "test"), ("exposure", "unknown"), ("label_exposure", "unknown"),
])
def test_embedded_identity_checked_on_both_sides(tmp_path, key, bad):
    g = dimer()
    good = tmp_path / "good.json"
    store(good, g, unit="eV")
    g[key] = bad
    with pytest.raises(ValueError, match="identity"):
        store(tmp_path / "bad.json", g, unit="eV")
    with pytest.raises(ValueError, match="identity"):
        score_prediction(good, g, frame=FRAME)
    assert not (tmp_path / "bad.npz").exists()


def test_native_writer_rechecks_identity(tmp_path):
    from hamgnn.models.nextham.model_config import MODEL_SEMANTICS

    g = dimer()
    g.frame_id, g.split = "f1", "test"
    execution = dict(dtype="torch.float32", amp=False, tf32=False, grouped=False,
                     chunk_size=4, retain_activations=False, orbital_maps=False, device="cpu")
    source = dict(model_id="nextham4", checkpoint_id="a"*64, seed_id="17",
                  coefficient_ev=0., exchange_mode="periodic", reference_mode="fixed",
                  model_semantics=MODEL_SEMANTICS, execution=execution,
                  width_bohr=1., cutoff_bohr=16., saturation=1.)
    with pytest.raises(ValueError, match="identity"):
        write_prediction(tmp_path / "native.json", g, g.Hon, frame=FRAME, provenance=source)
    assert not list(tmp_path.iterdir())


def test_external_swap_is_rejected_before_any_pair(tmp_path):
    g = dimer()
    g.frame_id, g.split = "f1", "test"
    labels = g.clone()
    labels.frame_id, labels.split = "f0", "val"
    path = tmp_path / "f0.json"
    with pytest.raises(ValueError, match="identity"):
        store(path, g, unit="eV")
    assert not path.exists() and not path.with_suffix(".npz").exists()
    store(path, labels, unit="eV")
    with pytest.raises(ValueError, match="identity"):
        score_prediction(path, g, frame=FRAME)


@pytest.mark.parametrize("tag", ["seen", "unknown", "absent", None])
def test_label_exposure_is_checked_in_the_scoring_role(tmp_path, tag):
    """Require an explicit scoring tag to match and keep untagged legacy labels usable."""
    g = dimer()
    path = tmp_path / "f0.json"
    store(path, g, unit="eV")
    if tag is not None:
        g.label_exposure = tag
    pairs = tmp_path / "pairs"
    if tag in ("absent", "unknown"):
        with pytest.raises(ValueError, match="label_exposure"):
            score_prediction(path, g, frame=FRAME, occupied=2, kpair_dir=pairs)
        assert not pairs.exists()
    else:
        assert score_prediction(path, g, frame=FRAME)["input_status"] == "unverified"
