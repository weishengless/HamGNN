# SPDX-License-Identifier: GPL-3.0-only
"""Inspect the R3 producer independently of any consumer implementation."""
import hashlib
import json
import subprocess
import sys

import numpy as np
import pytest
from scipy.linalg import eigvalsh

from hamgnn.models.nextham.score_receipt import select_record_sha256


TAU = 1.e-8


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    root = tmp_path_factory.mktemp("r3") / "fresh"
    run = subprocess.run([sys.executable, "-m", "examples.nextham_r3_fixture", "--output-dir", str(root)],
                         text=True, capture_output=True, check=True)
    pins = dict(line.split() for line in run.stdout.splitlines())
    assert set(pins) == {"double_receipt_sha256", "events_receipt_sha256"}
    for group in ("double", "events"):
        assert pins[group + "_receipt_sha256"] == sha(root / group / "frozen/frames.jsonl")
    return root


def load_cohort(root, names):
    frozen = root / "frozen"
    receipt = frozen / "frames.jsonl"
    pin = sha(receipt)
    expected = json.loads((frozen / "expected.json").read_bytes())
    rows = list(map(json.loads, receipt.read_text().splitlines()))
    assert [row["frame_id"] for row in rows] == names
    assert set(expected) == {name + "-0" for name in names}
    for row in rows:
        assert row["input_status"] == "pinned"
        name = row["frame_id"]
        key = name + "-0"
        intent = json.loads((frozen / (key + ".json")).read_bytes())
        assert intent["k_frac"] == [0., 0., 0.] and intent["degeneracy_tol_ev"] == TAU
        assert "record_sha256" not in intent and "npz_sha256" not in intent
        n = 1 if name.startswith("d5") else 2
        assert intent["occupied"] == row["spectrum"]["occupied"] == n
        point, = row["spectrum"]["points"]
        digest = select_record_sha256(
            receipt, receipt_sha256=pin, frame=dict(intent, schema="nhg-frame-v1"), source=intent,
            occupied=n, k_frac=intent["k_frac"], basis_id=intent["basis_id"],
            prediction_sha256=intent["prediction_sha256"], label_sha256=intent["label_sha256"])
        path = root / "incoming" / name / point["kpair"]
        header = json.loads(path.read_bytes())
        assert header["schema"] == "nhg-kpair-v1" and "spacings" not in header
        assert header["record_sha256"] == expected[key] == digest == point["record_sha256"]
        assert header["npz_sha256"] == sha(path.with_suffix(".npz")) == point["npz_sha256"]
        with np.load(path.with_suffix(".npz"), allow_pickle=False) as data:
            assert set(data.files) == {"H_ref", "H_pred", "S"}
            assert all(v.dtype == np.float64 for v in data.values())
            yield name, point, data["H_ref"], data["H_pred"], data["S"]


def test_double_links_retain_two_independent_distances(exported):
    root = exported / "double"
    report = json.loads((root / "frozen/classifications.json").read_bytes())
    assert report["threshold_ev"] == TAU and report["half_width_ev"] == 1.e-12
    assert report["comparison_status"] == "not_checked"
    rng = np.random.default_rng(110)
    names = [f"doublelink{i}" for i in range(1, 11)]
    for name, pt, h, pred, s in load_cohort(root, names):
        q = np.linalg.qr(rng.standard_normal((3, 3)))[0]
        for spin, levels in enumerate(([0., 2.e-9, 2.], [-TAU, 2.e-9 + TAU, 3.])):
            block = q @ np.diag(levels) @ q.T
            np.testing.assert_array_equal(h[spin], (block + block.T) / 2)
        np.testing.assert_array_equal(s, np.eye(3))
        np.testing.assert_array_equal(h, pred)
        info = report["points"][name + "-0"]
        for side in ("reference", "prediction"):
            links = info["spacings"][side]
            assert [x["after_level"] for x in links] == [1, 2, 3]
            for link, target in zip(links, [TAU, 2.e-9, TAU]):
                assert abs(link["spacing_ev"] - target) <= 1.e-12
                assert link["distance_ev"] == link["spacing_ev"] - TAU
            assert links[1]["spacing_ev"] == pt[side + "_gap_ev"]
            # Joining the upper down state lowers the minimum up count.
            # Joining the lower down state raises the maximum.
            low = 0 if links[2]["distance_ev"] <= 0. else 1
            high = 2 if links[0]["distance_ev"] <= 0. else 1
            assert info["raw"][side + "_up"] == pt[side + "_up"] == [low, high]
            assert info["lower"][side + "_up"] == [1, 1]
            assert info["upper"][side + "_up"] == [0, 2]
        assert info["raw"]["margin_ev"] == pt["margin_ev"]
        assert (pt["margin_ev"] is None) == (pt["reference_up"][0] != pt["reference_up"][1])
        if pt["margin_ev"] is not None:
            assert abs(pt["margin_ev"] - 2.e-9) <= 1.e-12


def test_event_pencils_and_independent_generalized_gaps(exported):
    names = ["unit0", "unit1", "d5angle0", "d5angle5", "d5angle25"]
    for name, point, h, pred, s in load_cohort(exported / "events", names):
        np.testing.assert_array_equal(h[1], pred[1])
        if name.startswith("unit"):
            sign = .25 if name == "unit0" else -.25
            assert np.array_equal(s, [[1., sign], [sign, 1.]])
            assert np.array_equal(h[0], [[-sign, -1.], [-1., -sign]])
            assert np.array_equal(pred[0], s + np.diag([2.**-26, -2.**-26]))
            down = [-4., 3.]
            np.testing.assert_allclose(h[1], 3. * s - 3.5 * (1. + sign), atol=1.e-15, rtol=0.)
            n, up, gaps = 2, [1, 1], [2., 2.**-25 / np.sqrt(1. - sign**2)]
        else:
            angle = np.deg2rad(int(name.removeprefix("d5angle")))
            v = np.array([np.cos(angle), np.sin(angle)])
            low = 5.e-4 * np.outer(v, v)
            high = np.eye(2) - np.outer(v, v)
            np.testing.assert_allclose(s, low + high, atol=1.e-15, rtol=0.)
            np.testing.assert_allclose(h[0], TAU * low + high, atol=1.e-15, rtol=0.)
            np.testing.assert_allclose(pred[0], low + TAU * high, atol=1.e-15, rtol=0.)
            down = [-2., 3.]
            np.testing.assert_allclose(h[1], -2. * low + 3. * high, atol=2.e-15, rtol=0.)
            n, up, gaps = 1, [0, 0], [2. + TAU, 2. + TAU]
        for side, pencil, gap in zip(("reference", "prediction"), (h, pred), gaps):
            energies = np.stack([eigvalsh(x, s) for x in pencil])
            np.testing.assert_allclose(energies[1], down, atol=1.e-12, rtol=0.)
            assert abs(np.diff(np.sort(energies.ravel()))[n - 1] - gap) <= 1.e-12
            assert abs(point[side + "_gap_ev"] - gap) <= 1.e-12
            assert point[side + "_up"] == up
        assert abs(point["margin_ev"] - gaps[1]) <= 1.e-12
