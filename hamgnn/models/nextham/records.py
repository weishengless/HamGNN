# SPDX-License-Identifier: GPL-3.0-only
"""Shared frame identity and canonical record digests for the two B7 processes."""
import hashlib
import json
import math
from pathlib import Path
import re

import numpy as np


_FRAME = ("dataset_id", "panel", "parent_id", "frame_id", "split", "exposure",
          "eligible_matrix", "eligible_spectrum", "reason_codes")
_SOURCE = ("model_id", "seed_id", "checkpoint_id")


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.+-]*", value):
        raise ValueError("expected an anonymous identifier, without paths")
    return value


def frame_fields(row):
    """Project an augmented nhg-frame-v1 row, never its private locators."""
    if not isinstance(row, dict) or not set(_FRAME) <= row.keys():
        raise ValueError("incomplete frame identity")
    if {"data_version", "approved_development", "historical_role", "eligible_inference"} & row.keys():
        raise ValueError("A14 rows require the pinned development preflight")
    if (row.get("schema") != "nhg-frame-v1"
            or row["panel"] not in ("synthetic", "no_impact", "impact", "external", "historical")
            or row["split"] not in ("train", "val", "regression", "unassigned")
            or row["exposure"] not in ("seen", "unseen", "unknown")
            or type(row["eligible_matrix"]) is not bool or type(row["eligible_spectrum"]) is not bool
            or not isinstance(row["reason_codes"], list)):
        raise ValueError("invalid frame metadata or sealed test split")
    for value in (row["dataset_id"], row["parent_id"], row["frame_id"], *row["reason_codes"]):
        identifier(value)
    return {key: row[key] for key in _FRAME}


def source_fields(source):
    if not isinstance(source, dict) or not set(_SOURCE) <= source.keys():
        raise ValueError("missing model, seed or checkpoint identity")
    return {key: identifier(source[key]) for key in _SOURCE}


def canonical_bytes(record):
    return json.dumps(record, allow_nan=False, sort_keys=True, ensure_ascii=True,
                      separators=(",", ":")).encode("utf-8")


def array_digest(arrays):
    digest = hashlib.sha256()
    for name, value in sorted(arrays.items()):
        array = np.ascontiguousarray(value)
        digest.update(canonical_bytes([name, str(array.dtype), array.shape]))
        digest.update(array.reshape(-1).view(np.uint8))
    return digest.hexdigest()


def check_graph_identity(graph, frame, *, scoring_labels=False):
    """Reject conflicting tags before a forward, publication or score."""
    if getattr(graph, "split", None) == "test":
        raise ValueError("embedded graph identity is a sealed test split")
    if frame is None:
        return
    fields = frame_fields(frame)
    for name in ("dataset_id", "data_version", "panel", "parent_id", "frame_id", "split", "exposure"):
        expected = fields["dataset_id" if name == "data_version" else name]
        if name in graph and (not isinstance(graph[name], str) or graph[name] != expected):
            raise ValueError(f"embedded graph identity mismatch for {name}")
    # The role comes from the caller. A geometry archive may also carry unused labels.
    if "label_exposure" in graph:
        allowed = (fields["exposure"],) if scoring_labels else (fields["exposure"], "absent")
        if not isinstance(graph.label_exposure, str) or graph.label_exposure not in allowed:
            raise ValueError("embedded graph identity mismatch for label_exposure")


def strict_json(text):
    """Decode a UTF-8 record without silently replacing duplicate keys."""
    def unique(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"duplicate JSON key {key}")
            result[key] = value
        return result

    def nonfinite(value):
        raise ValueError(f"invalid JSON number {value}")

    return json.loads(text, object_pairs_hook=unique, parse_constant=nonfinite)


def checked_sha256(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value):
        raise ValueError("expected a lowercase SHA-256 digest")
    return value


def record_digest(fields):
    body = {k: v for k, v in fields.items() if k != "record_sha256"}
    return hashlib.sha256(canonical_bytes(body)).hexdigest()


def fractional_point(point):
    if (not isinstance(point, (tuple, list)) or len(point) != 3
            or any(type(x) not in (int, float) for x in point)):
        raise ValueError("expected three finite fractional k coordinates")
    try:
        coordinates = [float(x) for x in point]
    except OverflowError as error:
        raise ValueError("fractional k coordinate exceeds floating-point range") from error
    if not all(map(math.isfinite, coordinates)):
        raise ValueError("expected three finite fractional k coordinates")
    return coordinates


def pinned_bytes(path, expected_sha256):
    """Decode only the bytes whose digest matched the independent pin."""
    checked_sha256(expected_sha256)
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected_sha256:
        raise ValueError("pinned SHA-256 mismatch")
    return data
