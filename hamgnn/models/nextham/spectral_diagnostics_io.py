# SPDX-License-Identifier: GPL-3.0-only
"""Intake for physical nhg-kpair-v1 snapshots and independently frozen B scores."""
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, fields
import hashlib
import json
import math
from pathlib import Path
import re
import zipfile
from typing import Optional

import numpy as np

from .spectral_diagnostics_metrics import TIE_EV


HERMITIAN_ATOL = 1.e-10
_EXTENSION = {"dataset_id", "exposure", "eligible_spectrum", "degeneracy_tol_ev",
              "prediction_sha256", "label_sha256", "record_sha256"}
_SAMPLE = ("dataset_id", "frame_id", "model_id", "seed_id", "checkpoint_id")
_IDENTITY = _SAMPLE + ("panel", "split", "exposure", "parent_id")
_OPERANDS = ("occupied", "basis_id", "prediction_sha256", "label_sha256", "degeneracy_tol_ev")
_LAYOUT = dict(schema="nhg-kpair-v1", unit="eV", phase="+2pi", spin_order=["up", "down"])


@dataclass(frozen=True)
class ScorePoint:
    """Numerical evidence from the selected frozen score, independent of the sidecar."""

    reference_gap_ev: float
    prediction_gap_ev: float
    reference_up: tuple
    prediction_up: tuple
    margin_ev: Optional[float]

    @classmethod
    def from_point(cls, point, occupied):
        names = {field.name for field in fields(cls)}
        present = names.intersection(point)
        if not present:
            return None  # Older point with identity and digests only.
        if present != names:
            raise ValueError("partial numerical score evidence")

        def energy(name):
            value = point[name]
            if not _finite_real(value):
                raise ValueError(f"expected a finite real score field {name}")
            if name != "margin_ev" and value < 0:
                raise ValueError(f"negative joint spacing {name}")
            return float(value)

        def counts(name):
            pair = point[name]
            if (not isinstance(pair, list) or len(pair) != 2
                    or any(type(x) is not int for x in pair)
                    or not 0 <= pair[0] <= pair[1] <= occupied):
                raise ValueError(f"invalid score count range {name}")
            return tuple(pair)

        return cls(energy("reference_gap_ev"), energy("prediction_gap_ev"),
                   counts("reference_up"), counts("prediction_up"),
                   None if point["margin_ev"] is None else energy("margin_ev"))


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False).encode("utf-8")


def _snapshot(meta, arrays, point):
    """Local mutation check, distinct from the on-disk record and archive digests."""
    digest = hashlib.sha256(_canonical([meta, asdict(point) if point is not None else None]))
    for a in arrays:
        digest.update(_canonical([a.dtype.str, a.shape]))
        digest.update(np.ascontiguousarray(a).view(np.uint8))
    return digest.digest()


@dataclass(frozen=True, eq=False)
class KPair(Sequence):
    """Unpack as before. Verification is an intake result, never a sidecar field."""

    metadata: dict
    target: np.ndarray
    prediction: np.ndarray
    overlap: np.ndarray
    verification: str
    score_point: Optional[ScorePoint] = None
    _snapshot_at_intake: Optional[bytes] = field(default=None, repr=False)

    @property
    def verified(self):
        """Check the current operands. The verification field records the original intake."""
        if self.verification != "receipt_verified" or self._snapshot_at_intake is None:
            return False
        try:
            return _snapshot(self.metadata, self[1:], self.score_point) == self._snapshot_at_intake
        except (TypeError, ValueError, OverflowError):
            return False

    def __len__(self):
        return 4

    def __getitem__(self, index):
        return (self.metadata, self.target, self.prediction, self.overlap)[index]

    @property
    def identity(self):
        """Include only public contract fields in diagnostic reports."""
        keys = set(_LAYOUT) | set(_IDENTITY) | set(_OPERANDS) | _EXTENSION | {"k_frac", "npz_sha256"}
        return {k: v for k, v in self.metadata.items() if k in keys}


def _unique(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _invalid_number(value):
    raise ValueError(f"non-finite JSON number: {value}")


def _json(text):
    obj = json.loads(text, object_pairs_hook=_unique, parse_constant=_invalid_number)
    if not isinstance(obj, dict):
        raise ValueError("expected a JSON object")
    return obj


def _digest(value, name):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError(f"expected lowercase {name}")
    return value


def _finite_real(x):
    try:
        return type(x) in (float, int) and math.isfinite(x)
    except OverflowError:
        return False


def _point(k):
    if not isinstance(k, list) or len(k) != 3 or not all(_finite_real(x) for x in k):
        raise ValueError("expected three real finite fractional coordinates")
    return k


def _identity(meta, scored):
    identifiers = ("parent_id", "frame_id", "model_id", "seed_id", "checkpoint_id", "basis_id")
    if scored:
        identifiers += ("dataset_id",)
    for key in identifiers:
        value = meta.get(key)
        if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.+-]*", value):
            raise ValueError(f"expected a non-empty anonymous identifier for {key}")
    if meta.get("panel") not in ("synthetic", "no_impact", "impact", "external", "historical"):
        raise ValueError("unrecognized panel")
    if meta.get("split") not in ("train", "val", "regression", "unassigned"):
        raise ValueError("unknown or sealed test split")
    if type(meta.get("occupied")) is not int or meta["occupied"] < 1:
        raise ValueError("occupied must be a positive joint integer count")
    _point(meta.get("k_frac"))
    if scored:
        if meta.get("exposure") not in ("seen", "unseen", "unknown"):
            raise ValueError("invalid exposure")
        if meta.get("eligible_spectrum") is not True:
            raise ValueError("eligible_spectrum must be true")
        if meta.get("degeneracy_tol_ev") != TIE_EV:
            raise ValueError("nhg-kpair-v1 requires degeneracy_tol_ev = 1e-8")
        for key in ("prediction_sha256", "label_sha256"):
            _digest(meta.get(key), key)


def _metadata(meta, expected):
    if any(meta.get(k) != v for k, v in _LAYOUT.items()):
        raise ValueError("expected nhg-kpair-v1, eV, +2pi and spin order up, down")
    _digest(meta.get("npz_sha256"), "npz_sha256")
    fields = _EXTENSION.intersection(meta)
    if fields and fields != _EXTENSION:
        raise ValueError("partial scored k-pair extension")
    _identity(meta, bool(fields))
    if not fields:
        if expected is not None:
            raise ValueError("legacy k-pair cannot verify a record digest")
        return "legacy_unverified"

    # Bind *all* fields, including the NPZ digest, before opening the NPZ.
    record = {k: v for k, v in meta.items() if k != "record_sha256"}
    actual = hashlib.sha256(_canonical(record)).hexdigest()
    if actual != _digest(meta["record_sha256"], "record_sha256"):
        raise ValueError("internal record_sha256 mismatch")
    if expected is None:
        return "self_checked_unverified"
    if actual != _digest(expected, "expected_record_sha256"):
        raise ValueError("expected_record_sha256 mismatch")
    return "receipt_verified"


def _arrays(path, meta):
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
        defect = np.max(np.abs(value - value.conj().swapaxes(-1, -2)))
        if defect > HERMITIAN_ATOL:
            raise ValueError(f"{name} Hermiticity defect {defect!r} exceeds {HERMITIAN_ATOL}")
    return target, prediction, overlap


def _read(path, expected, binding=None, score_point=None):
    path = Path(path)
    if path.suffix != ".json":
        raise ValueError("pass a published .json file")
    meta = _json(path.read_text(encoding="utf-8"))
    status = _metadata(meta, expected)
    if binding is not None:
        for key, value in binding.items():
            # Queries are numerical. The selected record must also bind
            # the frozen spelling of k, including integer and signed zeros.
            if meta[key] != value or (key == "k_frac" and _canonical(meta[key]) != _canonical(value)):
                raise ValueError(f"score receipt mismatch for {key}")
    arrays = _arrays(path, meta)
    if score_point is not None:
        dim = len(arrays[2])
        for first, last in (score_point.reference_up, score_point.prediction_up):
            if last > dim or meta["occupied"] - first > dim:
                raise ValueError("score count range exceeds the spin dimension")
    snapshot = _snapshot(meta, arrays, score_point) if status == "receipt_verified" else None
    return KPair(meta, *arrays, status, score_point, snapshot)


def load_kpair(path, *, expected_record_sha256=None):
    """Return a KPair, unpackable as (metadata, H_ref, H_pred, S).

    Pass an independently selected digest from the intended, frozen score.
    Without it, even a complete self-consistent record is unverified. The
    sibling NPZ is derived from the JSON stem. No energy conversion, shift,
    taper, reference addition or overlap replacement is performed.
    """
    return _read(path, expected_record_sha256)


def _select_score(receipt, receipt_sha256, intent):
    """Select one spectrum point by external identity, never by the incoming pair."""
    _identity(intent, True)
    payload = Path(receipt).read_bytes()
    if hashlib.sha256(payload).hexdigest() != _digest(receipt_sha256, "receipt_sha256"):
        raise ValueError("frozen score receipt digest mismatch")
    sample = None
    for line in payload.decode("utf-8").splitlines():
        row = _json(line)
        if row.get("schema") != "nhg-score-v1":
            raise ValueError("expected nhg-score-v1 in frozen score receipt")
        if all(row.get(k) == intent[k] for k in _SAMPLE):
            if sample is not None:
                raise ValueError("duplicate score identity in frozen score receipt")
            sample = row
    if sample is None:
        raise ValueError("no matching sample in frozen score receipt")

    spectrum = sample.get("spectrum")
    if (sample.get("eligible_matrix") is not True or sample.get("eligible_spectrum") is not True
            or not isinstance(spectrum, dict) or spectrum.get("status") != "ok"
            or not isinstance(spectrum.get("points"), list)):
        raise ValueError("score lacks an eligible spectrum")
    match = None
    for point in spectrum["points"]:
        if not isinstance(point, dict):
            raise ValueError("invalid spectrum point")
        if _point(point.get("k_frac")) == intent["k_frac"]:
            if match is not None:
                raise ValueError("duplicate spectrum point in frozen score receipt")
            match = point
    if match is None:
        raise ValueError("no matching spectrum point in frozen score receipt")
    binding = {k: sample.get(k) for k in (*_IDENTITY, "basis_id", "eligible_spectrum",
                                          "prediction_sha256", "label_sha256")}
    binding.update(occupied=spectrum.get("occupied"), k_frac=match["k_frac"],
                   degeneracy_tol_ev=spectrum.get("degeneracy_tol_ev"))
    _identity(binding, True)
    if any(binding[k] != intent[k] for k in (*_IDENTITY, *_OPERANDS)):
        raise ValueError("score operands disagree with the intended sample")
    binding["npz_sha256"] = _digest(match.get("npz_sha256"), "npz_sha256")
    point = ScorePoint.from_point(match, binding["occupied"])
    return _digest(match.get("record_sha256"), "record_sha256"), binding, point


def load_scored_kpair(path, *, receipt, receipt_sha256, intent):
    """Verify against one point of a separately pinned frames.jsonl score file.

    Supply intent as a trusted dictionary or separate JSON file with the
    identity, k, filling, basis, eligibility, tolerance and operand digests.
    The paired seed_id is a string. Numeric RNG seeds are never substituted.
    """
    if not isinstance(intent, dict):
        if Path(intent).samefile(path):
            raise ValueError("the intended sample must be independent of the incoming sidecar")
        intent = _json(Path(intent).read_text(encoding="utf-8"))
    if any(k in intent for k in ("record_sha256", "npz_sha256")):
        raise ValueError("select by independent sample identity, not by pair digests")
    expected, binding, point = _select_score(receipt, receipt_sha256, intent)
    return _read(path, expected, binding, point)
