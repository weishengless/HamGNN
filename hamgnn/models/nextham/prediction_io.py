# SPDX-License-Identifier: GPL-3.0-only
"""Non-pickled, no-clobber interchange for already reconstructed physical H."""
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import numpy as np
import torch
from torch_geometric.data import Data

from ..overlap_reference import _EV, _HERMITIAN_ATOL_EV, _check_unit, _graph_unit
from .geometry import FIELDS, masks, validated_geometry
from .input_evidence import CheckedInputs, physical_h_digest, validate_evidence
from .records import (array_digest, canonical_bytes, check_graph_identity, frame_fields,
                      record_digest, source_fields, strict_json)
from .score_receipt import KPAIR_TOL, kpair_fields


_SCHEMA = "nhg-prediction-v1"
_LAYOUT = dict(quantity="physical_H", spin_order=["up", "down"], layout="onsite_then_directed")
_ORDER = "atom_then_ascending_openmx_slot"


def _digest(stream):
    digest = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(chunk)
    return digest.hexdigest()


@contextmanager
def new_file(path):
    """Publish a complete file in one same-filesystem link, never replacing a name."""
    path = Path(path)
    with NamedTemporaryFile(dir=path.parent, mode="w+b") as stream:
        yield stream
        stream.flush()
        os.fsync(stream.fileno())
        os.link(stream.name, path)


def _write_pair(path, metadata, arrays):
    """The JSON is the commit marker. An orphan NPZ cannot be read or overwritten."""
    path = Path(path)
    if path.suffix != ".json":
        raise ValueError("expected a .json sidecar path")
    if os.path.lexists(path):
        raise FileExistsError(path)
    if any(array.dtype.hasobject for array in arrays.values()):
        raise ValueError("object arrays are forbidden")
    with new_file(path.with_suffix(".npz")) as stream:
        np.savez(stream, **arrays)
        stream.seek(0)
        payload = dict(metadata, npz_sha256=_digest(stream))
        # Catch metadata corruption as well as mismatched binary files.
        if metadata["schema"] == _SCHEMA or "prediction_sha256" in metadata:
            payload["record_sha256"] = record_digest(payload)
        encoded = canonical_bytes(payload)
    with new_file(path) as stream:
        stream.write(encoded + b"\n")
    return payload


def _arrays(path, meta):
    with path.with_suffix(".npz").open("rb") as stream:
        if _digest(stream) != meta.get("npz_sha256"):
            raise ValueError("NPZ SHA-256 mismatch")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as archive:
            names = set(archive.files)
            required = {"H", "mask", *FIELDS}
            if (len(names) != len(archive.files) or not required <= names
                    or names - required - {"cell", "atom_ids"}):
                raise ValueError("unexpected prediction array names")
            return {k: torch.from_numpy(archive[k]) for k in names}


def basis_id(data):
    """Fingerprint the basis in the actual (possibly label-aligned) row order."""
    return "openmx-" + array_digest(dict(z=data.z, slots=data.reference_orbitals))


def physical_geometry(graph):
    data = validated_geometry(graph)
    ids = getattr(graph, "atom_ids", None)
    if ids is not None:
        if (not torch.is_tensor(ids) or ids.dtype != torch.long or ids.shape != data.z.shape
                or len(ids.unique()) != len(ids)):
            raise ValueError("expected unique int64 atom_ids in atom order")
        data.atom_ids = ids.detach().cpu()
    return data


def physical_blocks_ev(data, h, unit, *, project=True):
    """Check before symmetrization, using identical FP64 operations on both sides."""
    _check_unit(unit)
    n, width = data.reference_orbitals.shape
    mask = torch.cat(masks(data)).flatten(1)
    if h.dtype not in (torch.float32, torch.float64) or h.shape != (len(mask), 2, width**2):
        raise ValueError("expected real physical H [N+E,2,nao_max**2]")
    if not torch.isfinite(h).all() or h.masked_select(~mask[:, None]).count_nonzero():
        raise ValueError("expected finite predictions with zero padding")
    reverse = torch.cat((torch.arange(n), n + data.inv_edge_idx))
    # Subtract in the input unit before converting the absolute residual to eV.
    # Relative slack would admit large one-sided errors on large diagonal scales.
    values = h.double()
    transpose = values[reverse].unflatten(-1, (width, width)).mT.flatten(-2)
    difference = (values - transpose).abs()
    onsite = float(difference[:n].max()) * _EV[unit]
    offsite = float(difference[n:].max()) * _EV[unit] if len(reverse) > n else 0.
    residual = dict(onsite=onsite, offsite=offsite, all=max(onsite, offsite))
    if residual["all"] > _HERMITIAN_ATOL_EV:
        raise ValueError("physical H must be Hermitian within 3e-6 eV (absolute)")
    projected = (values + transpose) * (.5 * _EV[unit]) if project else None
    return mask, projected, residual


def _checked_mask(data, h, unit):
    # The interchange file preserves the original values for residual reporting.
    return physical_blocks_ev(data, h, unit, project=False)[0]


def _native_fields(source):
    from .model_config import MODEL_SEMANTICS

    ids = source_fields(source)
    if (not re.fullmatch(r"nextham[1-9][0-9]*", ids["model_id"])
            or not re.fullmatch(r"[0-9a-f]{64}", ids["checkpoint_id"])
            or not ids["seed_id"].isdecimal()
            or source.get("model_semantics") != MODEL_SEMANTICS
            or source.get("exchange_mode") != "periodic"
            or source.get("reference_mode") not in ("fixed", "fit")):
        raise ValueError("invalid native prediction provenance")
    scales = {k: source.get(k) for k in ("cutoff_bohr", "width_bohr", "saturation")}
    if (any(type(v) not in (int, float) or not 0 < v < math.inf for v in scales.values())
            or scales["width_bohr"] > scales["cutoff_bohr"]):
        raise ValueError("invalid forward scales")
    execution = source.get("execution")
    if (not isinstance(execution, dict)
            or any(execution.get(k) is not False for k in
                   ("grouped", "orbital_maps", "amp", "tf32", "retain_activations"))
            or execution.get("dtype") not in ("torch.float32", "torch.float64")
            or not re.fullmatch(r"(cpu|cuda)(:[0-9]+)?", str(execution.get("device")))
            or "chunk_size" not in execution
            or (execution["chunk_size"] is not None and
                (type(execution["chunk_size"]) is not int or execution["chunk_size"] < 1))):
        raise ValueError("expected a native execution record")
    c = source.get("coefficient_ev")
    if type(c) not in (int, float) or not math.isfinite(c):
        raise ValueError("missing reference coefficient")
    fields = ("grouped", "orbital_maps", "amp", "tf32", "retain_activations",
              "dtype", "device", "chunk_size")
    return dict(model_semantics=MODEL_SEMANTICS, coefficient_ev=c, **scales,
                reference_mode=source["reference_mode"], exchange_mode="periodic",
                execution={k: execution[k] for k in fields})


def _store(path, graph, h, frame, source, unit, inputs, **origin):
    check_graph_identity(graph, frame)
    identity = dict(**frame_fields(frame), **source_fields(source))
    data = physical_geometry(graph)
    h = torch.as_tensor(h).detach().cpu()
    mask = _checked_mask(data, h, unit)
    if inputs is not None:
        if not isinstance(inputs, CheckedInputs):
            raise ValueError("invalid input evidence")
        proof = inputs.verify(frame, graph)
        if origin["origin"] == "external-physical":
            inputs.check_external(source, h, unit)
        elif (source.get("input_evidence") != proof
              or source.get("h_sha256") != physical_h_digest(h, unit)):
            raise ValueError("native forward and input evidence mismatch")
        origin["input_evidence"] = proof
    elif "input_evidence" in source:
        raise ValueError("missing original input evidence")
    for seed in ("initialization_seed", "order_seed"):
        if seed in source:
            if type(source[seed]) is not int or source[seed] < 0:
                raise ValueError("RNG seeds must be nonnegative integers")
            origin[seed] = source[seed]
    arrays = {k: data[k].numpy() for k in (*FIELDS, "cell", "atom_ids") if k in data}
    meta = dict(schema=_SCHEMA, **identity, **_LAYOUT, **origin, unit=unit,
                length_unit="Bohr", orbital_order=_ORDER, basis_id=basis_id(data),
                input_status="pinned" if inputs is not None else "unverified",
                geometry_sha256=array_digest(arrays))
    return _write_pair(path, meta, dict(arrays, mask=mask.numpy(), H=h.numpy()))


def write_prediction(path, graph, h, *, frame, provenance, inputs=None):
    """Save the native output of NextHAMPredictor in the graph's energy unit."""
    return _store(path, graph, h, frame, provenance, _graph_unit(graph), inputs,
                  origin="nextham-v2", **_native_fields(provenance))


def import_physical_h(path, graph, h, *, frame, source, unit, spin_order, layout, quantity,
                      inputs=None):
    """Import a physical R2 or other external prediction without any reconstruction."""
    if dict(spin_order=spin_order, layout=layout, quantity=quantity) != _LAYOUT:
        raise ValueError("expected physical_H, onsite_then_directed, up then down")
    return _store(path, graph, h, frame, source, unit, inputs, origin="external-physical")


@dataclass
class Prediction:
    metadata: dict
    geometry: Data
    h: torch.Tensor


def read_prediction(path, *, frame=None, source=None):
    """Check the complete pair, optionally against an independent join key."""
    path = Path(path)
    if path.suffix != ".json":
        raise ValueError("read the completed JSON sidecar")
    meta = strict_json(path.read_text(encoding="utf-8"))
    if not isinstance(meta, dict) or meta.get("schema") != _SCHEMA:
        raise ValueError("unknown prediction format")
    digest = meta.pop("record_sha256", None)
    if digest != record_digest(meta):
        raise ValueError("prediction record SHA-256 mismatch")
    meta["record_sha256"] = digest
    if (meta.get("orbital_order") != _ORDER or meta.get("length_unit") != "Bohr"
            or any(meta.get(k) != v for k, v in _LAYOUT.items())):
        raise ValueError("incompatible physical H layout")
    if meta.get("origin") == "nextham-v2":
        _native_fields(meta)
    elif meta.get("origin") != "external-physical":
        raise ValueError("unknown prediction origin")
    actual = frame_fields(dict(meta, schema="nhg-frame-v1"))
    provenance = source_fields(meta)
    status = "pinned" if "input_evidence" in meta else "unverified"
    if meta.get("input_status", "unverified") != status:
        raise ValueError("inconsistent input evidence status")
    if "input_evidence" in meta:
        validate_evidence(meta["input_evidence"], dict(actual, schema="nhg-frame-v1"))
    if frame is not None and actual != frame_fields(frame):
        raise ValueError("prediction and label frame identity mismatch")
    if source is not None and provenance != source_fields(source):
        raise ValueError("prediction source mismatch")
    arrays = _arrays(path, meta)
    h, mask = arrays.pop("H"), arrays.pop("mask")
    data = physical_geometry(Data(**arrays))
    if meta.get("geometry_sha256") != array_digest(arrays) or meta.get("basis_id") != basis_id(data):
        raise ValueError("geometry or basis identity mismatch")
    if mask.dtype != torch.bool or not torch.equal(mask, _checked_mask(data, h, meta.get("unit"))):
        raise ValueError("prediction mask disagrees with active slots")
    return Prediction(meta, data, h)


def write_kpair(path, target, prediction, overlap, *, frame, source, occupied, k_frac, basis_id,
                prediction_sha256=None, label_sha256=None, degeneracy_tol_ev=KPAIR_TOL):
    """Publish a complete scored record or a legacy synthetic fixture without invented IDs."""
    meta = kpair_fields(frame, source, occupied, k_frac, basis_id, prediction_sha256,
                        label_sha256, degeneracy_tol_ev)
    if not torch.is_tensor(overlap) or overlap.ndim != 2 or occupied >= 2 * overlap.size(0):
        raise ValueError("invalid kpair overlap or joint occupied count")
    dim = overlap.size(0)
    arrays = {}
    for name, x, shape in (("H_ref", target, (2, dim, dim)), ("H_pred", prediction, (2, dim, dim)),
                           ("S", overlap, (dim, dim))):
        if (not torch.is_tensor(x) or x.dtype not in (torch.float64, torch.complex128)
                or x.shape != shape or not torch.isfinite(x).all()
                or (x - x.mH).abs().max() > 1e-10):
            raise ValueError(f"invalid kpair {name}")
        arrays[name] = x.detach().resolve_conj().cpu().numpy()
    return _write_pair(path, meta, arrays)
