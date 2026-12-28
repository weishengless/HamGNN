# SPDX-License-Identifier: GPL-3.0-only
"""Export scored Gamma pencils and B's raw and bracketed filling decisions."""
import argparse
from pathlib import Path

import numpy as np
import torch

from hamgnn.models.nextham.band_edges import band_edges
from hamgnn.models.nextham.records import canonical_bytes, strict_json
from hamgnn.models.nextham.score_receipt import KPAIR_TOL
from hamgnn.models.nextham.subspace import SubspaceReference, _partition
from .nextham_kpair_fixture import _sha, export_cases


# Reporting width for these small synthetic pencils only. The score always uses KPAIR_TOL.
_HALF_WIDTH_EV = 1.e-12


def _cases():
    rng = np.random.default_rng(110)
    for _ in range(11):
        q, _ = np.linalg.qr(rng.normal(size=(3, 3)))

    def pencil(up, down, rotation=q):
        h = np.stack([rotation @ np.diag(e) @ rotation.T for e in (up, down)])
        return (h + h.transpose(0, 2, 1)) / 2

    eye = np.eye(3)
    up = np.arange(3, dtype=float)
    tau = KPAIR_TOL
    for tag, delta in (("inside", 9.e-9), ("threshold", tau), ("outside", 1.1e-8)):
        h = pencil(up, up + delta)
        yield "cross-" + tag, h, h, eye, 1
    h = pencil(up, up + tau, eye)
    yield "cross-unrotated", h, h, eye, 1

    for rotation, tag in ((q, "threshold"), (eye, "unrotated")):
        h = pencil([0., tau, 2.], [1., 2.5, 3.], rotation)
        yield "same-" + tag, h, h, eye, 1
    # The gap at the cut remains tied. A neighbouring link changes the up range.
    for rotation, tag in ((q, "above"), (eye, "unrotated")):
        h = pencil([0., 4.e-9, 2.], [4.e-9 + tau, 1., 3.], rotation)
        yield "chain-" + tag, h, h, eye, 1
    h = pencil([tau, tau + 4.e-9, 2.], [0., 1., 3.])
    yield "chain-below", h, h, eye, 2

    near = pencil(up, up + tau)
    far = pencil(up, up + .25)
    yield "reference-only", near, far, eye, 1
    yield "prediction-only", far, near, eye, 1
    h = pencil(up, [.2, 1. + tau, 3.])
    yield "unrelated", h, h, eye, 1


def _spacings(energies, occupied):
    """Include every adjacent link connected to the cut at the upper bracket."""
    gaps = energies.flatten().sort().values.diff().tolist()
    left = right = occupied - 1
    high = KPAIR_TOL + _HALF_WIDTH_EV
    while left > 0 and gaps[left - 1] <= high:
        left -= 1
    while right + 1 < len(gaps) and gaps[right + 1] <= high:
        right += 1
    return [dict(after_level=i + 1, spacing_ev=gaps[i], distance_ev=gaps[i] - KPAIR_TOL)
            for i in range(left, right + 1)]


def _decisions(reference, prediction, occupied, tol):
    result = {}
    for arm, energies in (("reference", reference), ("prediction", prediction)):
        spectrum, _, _ = _partition(energies, occupied, 0, tol)
        result[arm + "_gap_ev"] = spectrum.gap_ev
        result[arm + "_up"] = list(spectrum.spin_up_range)
        result[arm + "_projector_ambiguous"] = spectrum.gap_ev <= tol
    margin = band_edges(reference, prediction, occupied, tol).margin_ev
    return dict(result, margin_ev=margin, margin_available=margin is not None)


def _classify(h, pred, overlap, occupied, point):
    # Replay the producer pencil independently of the transferred JSON/NPZ.
    ref = SubspaceReference(torch.from_numpy(h), torch.from_numpy(overlap),
                            occupied=occupied, degeneracy_tol=KPAIR_TOL, projections=False)
    a, b = ref.target_energies, ref.predicted_energies(torch.from_numpy(pred))
    raw = _decisions(a, b, occupied, KPAIR_TOL)
    for key in ("reference_gap_ev", "prediction_gap_ev", "reference_up", "prediction_up", "margin_ev"):
        if raw[key] != point[key]:
            raise ValueError(f"producer replay disagrees with the scored point for {key}")
    lower = _decisions(a, b, occupied, KPAIR_TOL - _HALF_WIDTH_EV)
    upper = _decisions(a, b, occupied, KPAIR_TOL + _HALF_WIDTH_EV)
    decisions = ("reference_up", "prediction_up", "reference_projector_ambiguous",
                 "prediction_projector_ambiguous", "margin_available")
    return dict(raw=raw, lower=lower, upper=upper,
                affected=[k for k in decisions if lower[k] != upper[k]],
                spacings=dict(reference=_spacings(a, occupied), prediction=_spacings(b, occupied)))


def export_boundary(output):
    """Return the independent pins for the scored cohort and one inconsistent control."""
    cases = list(_cases())
    pin = export_cases(output, cases, "boundary-r2")
    frozen = Path(output) / "frozen"
    receipt = frozen / "frames.jsonl"
    scores = {r["frame_id"]: r for r in map(strict_json, receipt.read_text().splitlines())}
    points = {}
    for name, h, pred, s, occupied in cases:
        point, = scores[name]["spectrum"]["points"]
        points[name + "-0"] = _classify(h, pred, s, occupied, point)
    report = dict(threshold_ev=KPAIR_TOL, half_width_ev=_HALF_WIDTH_EV,
                  comparison_status="not_checked", points=points)
    (frozen / "classifications.json").write_bytes(canonical_bytes(report) + b"\n")

    # Deliberately retain the valid identity and record digest. Only a solve can
    # detect this false scalar. The near tie elsewhere cannot explain the error.
    control = scores["unrelated"]
    control["spectrum"]["points"][0]["prediction_gap_ev"] += .001
    negative = frozen / "inconsistent.jsonl"
    negative.write_bytes(canonical_bytes(control) + b"\n")
    return pin, _sha(negative)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    receipt_pin, negative_pin = export_boundary(parser.parse_args().output_dir)
    print("receipt_sha256", receipt_pin)
    print("inconsistent_receipt_sha256", negative_pin)
