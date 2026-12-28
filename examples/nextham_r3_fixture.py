# SPDX-License-Identifier: GPL-3.0-only
"""Export independent double-link, projector and D5 controls for a separate reader."""
import argparse
from contextlib import redirect_stdout
from pathlib import Path
import sys

import numpy as np

from hamgnn.models.nextham.records import canonical_bytes, strict_json
from hamgnn.models.nextham.score_receipt import KPAIR_TOL
from .nextham_boundary_fixture import _HALF_WIDTH_EV, _classify
from .nextham_kpair_fixture import export_cases


def _double_links():
    rng = np.random.default_rng(110)
    levels = ([0., 2.e-9, 2.], [-KPAIR_TOL, 2.e-9 + KPAIR_TOL, 3.])
    for i in range(1, 11):
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
        h = np.stack([q @ np.diag(e) @ q.T for e in levels])
        h = (h + h.transpose(0, 2, 1)) / 2
        yield f"doublelink{i}", h, h, np.eye(3), 2


def _events():
    modes = np.array([[1., 1.], [1., -1.]]) / np.sqrt(2.)
    t = 2.**-26
    for i, s in enumerate((.25, -.25)):
        overlap = np.array([[1., s], [s, 1.]])
        up = np.array([[-s, -1.], [-1., -s]])
        predicted = overlap + np.diag([t, -t])
        down = modes @ np.diag([-4. * (1. + s), 3. * (1. - s)]) @ modes.T
        yield f"unit{i}", np.stack([up, down]), np.stack([predicted, down]), overlap, 2

    weights = np.array([5.e-4, 1.])
    epsilon = 1.e-8
    for angle in (0, 5, 25):
        theta = np.deg2rad(angle)
        c, s = np.cos(theta), np.sin(theta)
        q = np.array([[c, -s], [s, c]])
        overlap = q @ np.diag(weights) @ q.T
        up, predicted, down = (q @ np.diag(weights * e) @ q.T
                               for e in ([epsilon, 1.], [1., epsilon], [-2., 3.]))
        yield f"d5angle{angle}", np.stack([up, down]), np.stack([predicted, down]), overlap, 1


def export_r3(output):
    """Freeze both cohorts and retain the producer's individual links outside v1."""
    root = Path(output)
    root.mkdir(parents=True, exist_ok=False)
    cases = list(_double_links())
    double_pin = export_cases(root / "double", cases, "r3-double")
    frozen = root / "double" / "frozen"
    scores = (frozen / "frames.jsonl").read_text(encoding="utf-8")
    rows = {r["frame_id"]: r for r in map(strict_json, scores.splitlines())}
    points = {}
    for name, h, pred, overlap, occupied in cases:
        point, = rows[name]["spectrum"]["points"]
        points[name + "-0"] = _classify(h, pred, overlap, occupied, point)
    report = dict(threshold_ev=KPAIR_TOL, half_width_ev=_HALF_WIDTH_EV,
                  comparison_status="not_checked", points=points)
    (frozen / "classifications.json").write_bytes(canonical_bytes(report) + b"\n")
    events_pin = export_cases(root / "events", _events(), "r3-events")
    return double_pin, events_pin


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    # Reserve stdout for the two pins. The graph loader also emits progress.
    with redirect_stdout(sys.stderr):
        double_pin, events_pin = export_r3(args.output_dir)
    print("double_receipt_sha256", double_pin)
    print("events_receipt_sha256", events_pin)
