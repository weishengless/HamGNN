# SPDX-License-Identifier: GPL-3.0-only
"""The synthetic producer preserves raw decisions and reports local sensitivity."""
import json

import numpy as np
import pytest

from hamgnn.models.nextham.score_receipt import select_record_sha256
from test_nextham_scoring_receipts import checksum


TAU, WIDTH = 1.e-8, 1.e-12
SCALARS = ("reference_gap_ev", "prediction_gap_ev", "reference_up", "prediction_up", "margin_ev")


@pytest.fixture(scope="module")
def boundary(tmp_path_factory):
    from examples.nextham_boundary_fixture import export_boundary

    root = tmp_path_factory.mktemp("fixture") / "boundary"
    pin, negative_pin = export_boundary(root)
    frozen = root / "frozen"
    receipt = frozen / "frames.jsonl"
    assert checksum(receipt.read_bytes()) == pin
    assert checksum((frozen / "inconsistent.jsonl").read_bytes()) == negative_pin != pin
    classified = json.loads((frozen / "classifications.json").read_bytes())
    assert classified["threshold_ev"] == TAU and classified["half_width_ev"] == WIDTH
    assert classified["comparison_status"] == "not_checked"
    expected = json.loads((frozen / "expected.json").read_bytes())
    scores = {r["frame_id"]: r for r in map(json.loads, receipt.read_text().splitlines())}
    points = classified["points"]
    assert set(points) == set(expected) == {f"{k}-0" for k in scores}
    for name, row in scores.items():
        key = name + "-0"
        point, = row["spectrum"]["points"]
        assert row["input_status"] == "pinned"
        assert {k: points[key]["raw"][k] for k in SCALARS} == {k: point[k] for k in SCALARS}
        intent = json.loads((frozen / (key + ".json")).read_bytes())
        selected = select_record_sha256(
            receipt, receipt_sha256=pin, frame=dict(intent, schema="nhg-frame-v1"),
            source=intent, k_frac=intent["k_frac"], occupied=intent["occupied"],
            prediction_sha256=intent["prediction_sha256"], label_sha256=intent["label_sha256"],
            basis_id=intent["basis_id"], degeneracy_tol_ev=intent["degeneracy_tol_ev"])
        assert selected == expected[key] == point["record_sha256"]
        sidecar = root / "incoming" / name / point["kpair"]
        assert json.loads(sidecar.read_bytes())["record_sha256"] == selected
        assert checksum(sidecar.with_suffix(".npz").read_bytes()) == point["npz_sha256"]
    with pytest.raises(FileExistsError):
        export_boundary(root)
    return root, points


@pytest.mark.parametrize("case,delta", [
    ("cross-inside", 9.e-9), ("cross-threshold", TAU), ("cross-outside", 1.1e-8),
])
def test_qr_eleven_and_frozen_classifications(boundary, case, delta):
    root, points = boundary
    rng = np.random.default_rng(110)
    for _ in range(11):
        q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    with np.load(root / "incoming" / case / "k0000.npz", allow_pickle=False) as arrays:
        assert set(arrays.files) == {"H_ref", "H_pred", "S"}
        assert np.array_equal(arrays["S"], np.eye(3))
        assert np.array_equal(arrays["H_ref"], arrays["H_pred"])
        for spin, offset in enumerate((0., delta)):
            h = q @ np.diag(np.arange(3) + offset) @ q.T
            assert np.array_equal(arrays["H_ref"][spin], (h + h.T) / 2)
    result = points[case + "-0"]
    raw = result["raw"]
    assert abs(raw["reference_gap_ev"] - delta) < 1.e-14
    assert raw["reference_up"] == raw["prediction_up"]
    assert raw["reference_up"] == ([0, 1] if raw["reference_gap_ev"] <= TAU else [1, 1])
    assert (raw["margin_ev"] is None) == (raw["reference_up"] == [0, 1])
    if delta == TAU:
        assert result["lower"]["reference_up"] == [1, 1]
        assert result["lower"]["margin_ev"] > 0.
        assert result["upper"]["reference_up"] == [0, 1]
        assert result["upper"]["margin_ev"] is None
        assert "margin_available" in result["affected"]
    else:
        assert not result["affected"]


def test_locality_and_separate_spin_and_projector_decisions(boundary):
    _, points = boundary
    for key in ("same-threshold-0", "same-unrotated-0"):
        same = points[key]
        assert set(same["affected"]) == {"reference_projector_ambiguous", "prediction_projector_ambiguous"}
        for decision in ("raw", "lower", "upper"):
            assert same[decision]["reference_up"] == [1, 1]
            assert same[decision]["margin_ev"] > 0.
    assert "reference_up" in points["cross-unrotated-0"]["affected"]
    assert set(points["reference-only-0"]["affected"]) == {
        "reference_up", "reference_projector_ambiguous", "margin_available"}
    assert set(points["prediction-only-0"]["affected"]) == {"prediction_up", "prediction_projector_ambiguous"}
    assert not points["unrelated-0"]["affected"]


@pytest.mark.parametrize("case,link", [("chain-above", 2), ("chain-below", 1), ("chain-unrotated", 2)])
def test_chain_changes_counts_without_changing_the_filling_gap_decision(boundary, case, link):
    _, points = boundary
    result = points[case + "-0"]
    assert result["raw"]["reference_gap_ev"] < TAU - WIDTH
    assert set(result["affected"]) == {"reference_up", "prediction_up", "margin_available"}
    for arm in ("reference", "prediction"):
        links = result["spacings"][arm]
        edge, = [s for s in links if s["after_level"] == link]
        assert abs(edge["distance_ev"]) < WIDTH
        assert edge["distance_ev"] == edge["spacing_ev"] - TAU
        assert result["lower"][arm + "_up"] != result["upper"][arm + "_up"]


def test_independent_inconsistent_scalar_control(boundary):
    root, _ = boundary
    frozen = root / "frozen"
    bad = json.loads((frozen / "inconsistent.jsonl").read_text())
    original, = [r for r in map(json.loads, (frozen / "frames.jsonl").read_text().splitlines())
                 if r["frame_id"] == "unrelated"]
    original["spectrum"]["points"][0]["prediction_gap_ev"] += .001
    assert bad == original
