# SPDX-License-Identifier: GPL-3.0-only
"""Preflight the original anonymous A14 development roster before any locator join."""
import re

from .records import frame_fields, pinned_bytes, strict_json


_ELIGIBILITY = {"eligible_structure", "eligible_inference", "eligible_matrix",
                "eligible_spectrum", "eligible_independent", "approved_development"}
_ANONYMOUS = {"parent_id", "frame_id", "block_id", "data_version"}
_FIELDS = _ANONYMOUS | _ELIGIBILITY | {
    "schema", "panel", "duplicate_id", "split", "exposure", "historical_role",
    "label_exposure", "reason_codes",
}
# The released A14 profile requires matrix eligibility for every approved
# member. Do not let a positive flag override a contradictory reason code.
_BLOCKED = {
    "OLD_TRAIN", "OLD_REGRESSION", "UNKNOWN_EXPOSURE", "UNRESOLVED_LINK",
    "UNRESOLVED_PROVENANCE", "ACQUISITION_EXCLUDED", "DERIVED_CONTROL", "H0_COPIED",
    "INCOMPLETE_REFERENCE", "INVALID_GEOMETRY", "MISSING_INPUT", "NO_VERIFIED_GEOMETRIC_S",
    "NO_VERIFIED_INDEPENDENT_H0", "ORDER_UNVERIFIED", "OUTSIDE_TARGET", "REFERENCE_ASYMMETRY",
    "REQUEST_ONLY", "SIGNED_INPUT_MISMATCH", "UNKNOWN_SOURCE", "WRONG_MASK", "WRONG_OR_UNKNOWN_BASIS",
    "BRANCH_CONFLICT", "BRANCH_NOT_VERIFIED", "H_ASYMMETRY", "NO_SNAPSHOT_AT_STEP",
    "NO_VERIFIED_SCF_H", "PAYLOAD_READ_ERROR", "SCF_NOT_VERIFIED", "UNCONVERGED",
}
_SPECTRUM_BLOCKED = {"METRIC_MISMATCH", "NO_VERIFIED_PHYSICAL_S", "SK_NOT_CHECKED",
                     "SK_NOT_RESOLVED", "S_ASYMMETRY"}


def _development_frame(row, version, panel, operation):
    if not isinstance(row, dict) or row.keys() != _FIELDS:
        raise ValueError("expected an unmodified anonymous A14 row")
    for name in (*_ANONYMOUS, "duplicate_id"):
        value = row[name]
        if name == "duplicate_id" and value is None:
            continue
        if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", value):
            raise ValueError(f"invalid anonymous {name}")
    if (row["schema"] != "nhg-frame-v1" or row["data_version"] != version
            or row["panel"] != panel or version == "unversioned"
            or row["historical_role"] != "development" or row["split"] != "regression"
            or row["exposure"] != "seen" or row["label_exposure"] != "seen"
            or any(type(row[k]) is not bool for k in _ELIGIBILITY)
            or not row["approved_development"] or row["eligible_independent"]
            or not row["eligible_structure"] or not row["eligible_inference"]
            or not row["eligible_matrix"] or (operation == "spectrum" and not row["eligible_spectrum"])):
        raise ValueError(f"not approved for A14 development {operation}")
    codes = row["reason_codes"]
    if (not isinstance(codes, list)
            or any(not isinstance(c, str) or not re.fullmatch(r"[A-Z0-9_]+", c) for c in codes)
            or len(set(codes)) != len(codes) or _BLOCKED.intersection(codes)
            or (row["eligible_spectrum"] and _SPECTRUM_BLOCKED.intersection(codes))):
        raise ValueError("invalid A14 reason codes")
    public = {k: row[k] for k in ("schema", "panel", "parent_id", "frame_id", "split", "exposure",
                                  "eligible_matrix", "eligible_spectrum", "reason_codes")}
    public["dataset_id"] = version
    frame_fields(public)
    return public


def preflight_a14(manifest, *, manifest_sha256, data_version, frame_ids, operation,
                  panel="impact", frames=40, parents=8):
    """Verify the whole approval before selecting IDs. Only synthetic counts can vary.

    Pins must come from outside the received JSONL. This validates the current
    development profile only. It does not qualify or release a new panel.
    """
    raw = pinned_bytes(manifest, manifest_sha256)
    if operation not in ("inference", "matrix", "spectrum"):
        raise ValueError("unknown A14 operation")
    if (panel not in ("impact", "synthetic") or type(frames) is not int or type(parents) is not int
            or not 0 < parents <= frames or (panel == "impact" and (frames, parents) != (40, 8))):
        raise ValueError("expected the 40-frame, eight-parent impact profile or explicit synthetic counts")
    full = {}
    for line in raw.decode("utf-8").splitlines():
        frame = _development_frame(strict_json(line), data_version, panel, operation)
        if frame["frame_id"] in full:
            raise ValueError("duplicate frame_id in A14 profile")
        full[frame["frame_id"]] = frame
    if len(full) != frames or len({row["parent_id"] for row in full.values()}) != parents:
        raise ValueError("incomplete A14 roster or wrong parent count")
    if (not isinstance(frame_ids, (list, tuple)) or not frame_ids
            or any(not isinstance(k, str) or k not in full for k in frame_ids)
            or len(set(frame_ids)) != len(frame_ids)):
        raise ValueError("select explicit unique IDs from the approved A14 profile")
    return {k: full[k] for k in frame_ids}
