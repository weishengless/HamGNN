# SPDX-License-Identifier: GPL-3.0-only
"""Construct B's kpair identity and select a digest from an independently pinned score."""
from .records import (checked_sha256, fractional_point, frame_fields, identifier, pinned_bytes,
                      record_digest, source_fields, strict_json)


KPAIR_TOL = 1e-8


def check_export_tolerance(tol):
    if type(tol) is not float or tol != KPAIR_TOL:
        raise ValueError("nhg-kpair-v1 export requires a degeneracy tolerance of 1e-8 eV")


def kpair_fields(frame, source, occupied, k_frac, basis_id, prediction_sha256, label_sha256, tol):
    check_export_tolerance(tol)
    fields = frame_fields(frame)
    if not fields["eligible_spectrum"] or not fields["eligible_matrix"]:
        raise ValueError("frame is ineligible for spectral export")
    if type(occupied) is not int or occupied < 1:
        raise ValueError("invalid joint occupied count")
    identity = {k: fields[k] for k in ("panel", "parent_id", "frame_id", "split")}
    meta = dict(schema="nhg-kpair-v1", **identity, **source_fields(source),
                k_frac=fractional_point(k_frac), occupied=occupied, unit="eV",
                spin_order=["up", "down"], phase="+2pi", basis_id=identifier(basis_id))
    if prediction_sha256 is None and label_sha256 is None:
        if fields["panel"] != "synthetic" or source.get("schema") == "nhg-score-v1":
            raise ValueError("missing prediction and label digests")
        return meta
    return dict(meta, dataset_id=fields["dataset_id"], exposure=fields["exposure"],
                eligible_spectrum=True, degeneracy_tol_ev=tol,
                prediction_sha256=checked_sha256(prediction_sha256),
                label_sha256=checked_sha256(label_sha256))


def select_record_sha256(receipt, *, receipt_sha256, frame, source, k_frac, occupied,
                         basis_id, prediction_sha256, label_sha256,
                         degeneracy_tol_ev=KPAIR_TOL):
    """Return the expected digest for C without consulting any incoming pair file.

    Obtain the pin and the intended identity separately from the transferred
    JSON/NPZ. Require exactly one sample and one point in the frozen JSONL.
    """
    checked_sha256(prediction_sha256)
    checked_sha256(label_sha256)
    expected = kpair_fields(frame, source, occupied, k_frac, basis_id, prediction_sha256,
                            label_sha256, degeneracy_tol_ev)
    key = {**frame_fields(frame), **source_fields(source)}
    matches = []
    for line in pinned_bytes(receipt, receipt_sha256).decode("utf-8").splitlines():
        row = strict_json(line)
        if not isinstance(row, dict) or row.get("schema") != "nhg-score-v1":
            raise ValueError("invalid score receipt")
        if all(row.get(k) == key[k] for k in ("dataset_id", "frame_id", "model_id",
                                              "seed_id", "checkpoint_id")):
            matches.append(row)
    if len(matches) != 1:
        raise ValueError("missing or duplicate score identity")
    row, = matches
    spec = row.get("spectrum")
    if (frame_fields(dict(row, schema="nhg-frame-v1")) != frame_fields(frame)
            or any(row.get(k) != expected[k] for k in ("label_sha256", "prediction_sha256", "basis_id"))
            or not isinstance(spec, dict) or spec.get("status") != "ok"
            or type(spec.get("occupied")) is not int or spec["occupied"] != occupied
            or spec.get("degeneracy_tol_ev") != degeneracy_tol_ev
            or not isinstance(spec.get("points"), list)):
        raise ValueError("score receipt does not match the requested sample or filling")
    points = []
    for point in spec["points"]:
        if not isinstance(point, dict):
            raise ValueError("invalid spectrum point in score receipt")
        fractional_point(point.get("k_frac"))
        # Compare the validated numbers directly, before any lossy int-to-float conversion.
        if tuple(point["k_frac"]) == tuple(k_frac):
            points.append(point)
    if len(points) != 1:
        raise ValueError("missing or duplicate k point in score receipt")
    point, = points
    # Equal coordinates can have different JSON bytes (+0.0 and -0.0).
    # Authenticate the representation selected from the pinned score.
    expected["k_frac"] = point["k_frac"]
    expected["npz_sha256"] = checked_sha256(point.get("npz_sha256"))
    digest = checked_sha256(point.get("record_sha256"))
    if record_digest(expected) != digest:
        raise ValueError("inconsistent record digest in score receipt")
    return digest
