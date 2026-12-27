# SPDX-License-Identifier: GPL-3.0-only
"""Reader for locally published, double-precision nhg-kpair-v1 snapshots."""
import hashlib
import json
import math
from pathlib import Path
import re
import zipfile

import numpy as np


def _unique(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _metadata(meta):
    fixed = dict(schema="nhg-kpair-v1", unit="eV", phase="+2pi", spin_order=["up", "down"])
    if not isinstance(meta, dict) or any(meta.get(k) != v for k, v in fixed.items()):
        raise ValueError("expected nhg-kpair-v1, eV, +2pi and spin order up, down")
    for k in ("parent_id", "frame_id", "model_id", "seed_id", "checkpoint_id", "basis_id"):
        if not isinstance(meta.get(k), str) or not meta[k].strip():
            raise ValueError(f"expected a non-empty string for {k}")
    if meta.get("panel") not in ("synthetic", "no_impact", "impact", "external", "historical"):
        raise ValueError("unrecognized panel")
    if meta.get("split") not in ("train", "val", "regression", "unassigned"):
        raise ValueError("unknown or sealed test split")
    if type(meta.get("occupied")) is not int:
        raise ValueError("occupied must be a joint integer count")
    k = meta.get("k_frac")
    if (not isinstance(k, list) or len(k) != 3
            or not all(type(x) in (float, int) and math.isfinite(x) for x in k)):
        raise ValueError("expected three real finite fractional coordinates")
    digest = meta.get("npz_sha256")
    if not isinstance(digest, str) or not re.fullmatch("[0-9a-f]{64}", digest):
        raise ValueError("expected lowercase npz_sha256")


def load_kpair(path):
    """Read the JSON commit marker first, then verify the exact NPZ before use.

    Return (metadata, H_ref, H_pred, S). The sibling path is derived from the
    marker's stem, never from a path inside the JSON. No energy conversion,
    reference addition, alignment, overlap replacement or taper is performed.
    """
    path = Path(path)
    if path.suffix != ".json":
        raise ValueError("pass a published .json file")
    meta = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_unique)
    _metadata(meta)
    names = ("H_ref", "H_pred", "S")
    with path.with_suffix(".npz").open("rb") as stream:
        sha = hashlib.sha256()
        for block in iter(lambda: stream.read(1 << 20), b""):
            sha.update(block)
        if sha.hexdigest() != meta["npz_sha256"]:
            raise ValueError("npz_sha256 mismatch")
        stream.seek(0)
        with zipfile.ZipFile(stream) as archive:
            if sorted(archive.namelist()) != sorted(k + ".npy" for k in names):
                raise ValueError("expected exactly H_ref, H_pred and S")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as data:
            target, prediction, overlap = (data[k] for k in names)
    if overlap.ndim != 2 or overlap.shape[0] != overlap.shape[1]:
        raise ValueError("expected a shared square overlap")
    d = len(overlap)
    if target.shape != (2, d, d) or prediction.shape != target.shape:
        raise ValueError("expected H_ref and H_pred with shape [2,D,D]")
    if not 0 < meta["occupied"] < 2 * d:
        raise ValueError("occupied must be between 1 and 2*D-1")
    for name, value in zip(names, (target, prediction, overlap)):
        if value.dtype not in (np.float64, np.complex128) or not np.isfinite(value).all():
            raise ValueError(f"{name} must contain finite float64 or complex128 entries")
    return meta, target, prediction, overlap
