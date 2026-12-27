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
_OPERATIONS = {"inference": ("eligible_inference",), "matrix": ("eligible_matrix",),
               "spectrum": ("eligible_matrix", "eligible_spectrum")}


def _development_frame(row, version, operation):
    if not isinstance(row, dict) or row.keys() != _FIELDS:
        raise ValueError("expected an unmodified anonymous A14 row")
    for name in (*_ANONYMOUS, "duplicate_id"):
        value = row[name]
        if name == "duplicate_id" and value is None:
            continue
        if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", value):
            raise ValueError(f"invalid anonymous {name}")
    if (row["schema"] != "nhg-frame-v1" or row["data_version"] != version
            or row["historical_role"] != "development" or row["split"] != "regression"
            or row["exposure"] != "seen" or row["label_exposure"] != "seen"
            or any(type(row[k]) is not bool for k in _ELIGIBILITY)
            or not row["approved_development"] or row["eligible_independent"]
            or not row["eligible_structure"] or not all(row[k] for k in _OPERATIONS[operation])):
        raise ValueError(f"not approved for A14 development {operation}")
    codes = row["reason_codes"]
    if (not isinstance(codes, list)
            or any(not isinstance(c, str) or not re.fullmatch(r"[A-Z0-9_]+", c) for c in codes)
            or len(set(codes)) != len(codes)):
        raise ValueError("invalid A14 reason codes")
    public = {k: row[k] for k in ("schema", "panel", "parent_id", "frame_id", "split", "exposure",
                                  "eligible_matrix", "eligible_spectrum", "reason_codes")}
    public["dataset_id"] = version
    frame_fields(public)
    return public


def preflight_a14(manifest, *, manifest_sha256, data_version, frame_ids, operation):
    """Check all 40 approved rows and eight parents, then return explicit IDs in request order.

    Pins must come from outside the received JSONL. This validates the current
    development profile only. It does not qualify or release a new panel.
    """
    if operation not in _OPERATIONS:
        raise ValueError("unknown A14 operation")
    raw = pinned_bytes(manifest, manifest_sha256)
    full = {}
    for line in raw.decode("utf-8").splitlines():
        frame = _development_frame(strict_json(line), data_version, operation)
        if frame["frame_id"] in full:
            raise ValueError("duplicate frame_id in A14 profile")
        full[frame["frame_id"]] = frame
    if len(full) != 40 or len({row["parent_id"] for row in full.values()}) != 8:
        raise ValueError("expected the complete 40-frame, eight-parent development profile")
    if (not isinstance(frame_ids, (list, tuple)) or not frame_ids
            or any(not isinstance(k, str) or k not in full for k in frame_ids)
            or len(set(frame_ids)) != len(frame_ids)):
        raise ValueError("select explicit unique IDs from the approved A14 profile")
    return {k: full[k] for k in frame_ids}
