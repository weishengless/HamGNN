# SPDX-License-Identifier: GPL-3.0-only
"""A paired comparison must identify the same seed, label and k point."""
import copy

import pytest
import torch

from hamgnn.models.nextham.scoring import pair_scores, score_prediction
from test_nextham_inference_io import FRAME, R2, store
from test_nextham_scoring import dimer


def test_join_by_identity_and_fractional_coordinate(tmp_path):
    g = dimer()
    points = [[0., 0., 0.], [.15, .2, -.1]]
    rows = []
    for model, delta in (("r2", 0.), ("nextham4", .5)):
        path = tmp_path / f"{model}.json"
        source = dict(R2, model_id=model, checkpoint_id=f"saved-{model}")
        store(path, g, torch.cat((g.Hon, g.Hoff)) + delta, source=source, unit="eV")
        rows.append(score_prediction(path, g, frame=FRAME, occupied=2, kpoints=points))
        points.reverse()
    result, = pair_scores(reversed(rows))
    assert result["seed_id"] == "B1" and result["frame_id"] == "f0"
    assert result["r2"]["checkpoint_id"] == "saved-r2"
    assert result["nextham4"]["checkpoint_id"] == "saved-nextham4"
    assert result["mae_delta_ev"]["onsite"]["both"] == pytest.approx(.5)
    assert result["mae_delta_ev"]["near"]["both"] is None
    assert [p["k_frac"] for p in result["points"]] == points
    for field in ("dataset_id", "frame_id", "parent_id", "seed_id", "basis_id"):
        with pytest.raises(ValueError):
            pair_scores([rows[0], dict(rows[1], **{field: "wrong"})])
    broken = copy.deepcopy(rows)
    broken[0]["spectrum"]["points"][0]["k_frac"] = [0., .4, 0.]
    with pytest.raises(ValueError, match="k point"):
        pair_scores(broken)
    with pytest.raises(ValueError, match="duplicate"):
        pair_scores([*rows, rows[1]])
    with pytest.raises(ValueError, match="missing"):
        pair_scores(rows[:1])


def test_label_change_is_not_a_model_difference(tmp_path):
    g = dimer()
    rows = []
    for index, model in enumerate(("r2", "nextham4")):
        source = dict(R2, model_id=model, checkpoint_id=f"saved-{model}")
        path = tmp_path / f"{model}.json"
        store(path, g, source=source, unit="eV")
        g.Hon[0, 0, 0] += index
        rows.append(score_prediction(path, g, frame=FRAME))
    with pytest.raises(ValueError, match="label"):
        pair_scores(rows)


def test_summary_can_consume_a_reused_stream_buffer(tmp_path):
    from hamgnn.models.nextham.scoring import aggregate_scores

    def reports():
        buffer = {}
        g = dimer()
        g.Hon.zero_()
        for number in (1, 3):
            frame = dict(FRAME, frame_id=f"f{number}")
            p = tmp_path / f"{number}.json"
            store(p, g, g.Hon + number, unit="eV", frame=frame)
            buffer.clear()
            buffer.update(score_prediction(p, g, frame=frame))
            yield buffer

    summary, = aggregate_scores(reports())
    entry = summary["matrix"]["onsite"]["both"]
    assert entry["pooled"]["mae_ev"] == entry["equal_frame"]["mae_ev"] == 2.
    assert entry["pooled"]["rmse_ev"] == pytest.approx(5**.5)
    assert entry["equal_parent_seed"]["rmse_ev"] == 2.


def test_numeric_rng_seeds_do_not_define_a_pair(tmp_path):
    g = dimer()
    rows = []
    for name in ("r2", "nextham4"):
        path = tmp_path / f"{name}.json"
        source = dict(R2, model_id=name, seed_id="101", initialization_seed=101, order_seed=42)
        store(path, g, source=source, unit="eV")
        rows.append(score_prediction(path, g, frame=FRAME))
    with pytest.raises(ValueError, match="paired seed"):
        pair_scores(rows)
