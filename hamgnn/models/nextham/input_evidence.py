# SPDX-License-Identifier: GPL-3.0-only
"""Pinned input-to-frame joins for trusted OpenMX archives.

A file digest authenticates bytes relative to the supplied pin. A separate,
order-independent assignment of signed moments to stable atom IDs detects
mismatched permutations even if both files are otherwise well formed.
"""
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from types import MappingProxyType
from typing import Optional
import warnings

import numpy as np
import torch

from ..overlap_reference import _check_unit, _graph_unit, _tensor, _working_unit
from .a14 import preflight_a14
from .geometry import FIELDS, POSITION_ATOL, atom_ids, masks, validated_geometry
from .records import (array_digest, check_graph_identity, checked_sha256, frame_fields, identifier,
                      pinned_bytes, record_digest, source_fields, strict_json)


_INPUT_HASHES = {"atom_order_sha256", "h0_sg_sha256", "signed_moments_sha256"}
_PINS = _INPUT_HASHES | {"frame_sha256", "graph_sha256", "moments_sha256"}
_REFERENCE = "canonical_h0_sg_sha256"  # Optional for replay of pre-R2 registrations.
_PERIODIC = "periodic_h0_sg_sha256"
_COMPARISON = ("signed_moments_sha256", _REFERENCE, "input_map_sha256")


def _array(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def atom_order_digest(graph):
    """Bind the stored atom sequence to its registered geometry and active slots."""
    return array_digest(dict(atom_ids=atom_ids(graph), z=_array(graph.z), pos=_array(graph.pos),
                             slots=_array(graph.reference_orbitals)))


def _primary_images(data, *, legacy_floor=False):
    """Return integer cell indices without changing any stored positions."""
    cell, pos = data.cell.double(), data.pos.double()
    frac = torch.linalg.solve(cell.T, pos.T).T
    if legacy_floor:
        return frac.floor().long()

    # A point on a triclinic face can land one ulp below it after packing
    # and solving. Allow a few rounding steps for a 3-term dot product,
    # translation and solve, capped by the scorer's Cartesian gate.
    scale = torch.maximum(cell.abs().amax(), pos.abs().amax(dim=1, keepdim=True))
    budget = (8 * torch.finfo(data.pos.dtype).eps * scale).clamp_max(POSITION_ATOL)
    nearest = frac.round()
    distance = (frac - nearest).abs() * cell.abs().amax(dim=1)
    # Test each face separately, then check the combined reconstruction.
    # Ordinary fractional coordinates keep their floor, even in skew cells.
    candidate = torch.where(distance <= budget, nearest, frac)
    residual = (candidate @ cell - pos).abs().amax(dim=1, keepdim=True)
    return torch.where(residual <= budget, candidate, frac).floor().long()


def _reference_fields(data, ids, order, reference):
    """Order active H0/Sg entries by stable sites and directed periodic images."""
    keys = torch.cat((ids[data.edge_index].T, data.cell_shift.long()), dim=1).numpy()
    edges = np.lexsort(keys.T[::-1])
    fields = dict(atom_ids=ids.numpy()[order], z=data.z.numpy()[order],
                  slots=data.reference_orbitals.numpy()[order], images=keys[edges],
                  unit=reference["unit"])
    onsite, offsite = masks(data)
    for names, mask, rows in ((("Hon0", "Sgon"), onsite, order),
                              (("Hoff0", "Sgoff"), offsite, edges)):
        active = mask.flatten(1).numpy()[rows]
        for name in names:
            x = reference[name]
            if x.ndim == 2:
                x = x[:, None, :]
            channels = (1, 2) if name.startswith("H") else (1,)
            if (x.dtype.kind != "f" or x.ndim != 3 or x.shape[1] not in channels
                    or x.shape[::2] != active.shape):
                raise ValueError(f"invalid registered {name} layout")
            values = x[rows].transpose(0, 2, 1)[active]
            if not np.isfinite(values).all():
                raise ValueError(f"nonfinite registered {name}")
            # A repeated spin-independent column is equivalent to a single copy.
            if values.shape[1] == 2 and np.array_equal(values[:, 0], values[:, 1]):
                values = values[:, :1]
            fields[name] = values
    return fields, edges


def _canonical_reference(data, fields, edges, *, legacy_floor=False):
    """Retain the original primary-cell digest for pin validation and replay."""
    if "cell" not in data:
        return array_digest(fields)
    i, j = data.edge_index
    wraps = _primary_images(data, legacy_floor=legacy_floor)
    images = fields["images"].copy()
    images[:, 2:] += (wraps[j] - wraps[i]).numpy()[edges]
    return array_digest(dict(fields, images=images))


def _periodic_images(keys):
    """Choose one integer representative per component of the directed graph.

    Keys are sorted by stable endpoints and then translation. A site wrap
    adds the same offset to all images of an ordered pair, preserving this
    order. Starting at the smallest ID, make the first edge to each new site
    a zero-shift edge. All other shifts (including winding cycles) survive
    in that common frame. No position, face test or label is needed here.
    """
    neighbors = {}
    for i, j, *shift in keys.tolist():
        neighbors.setdefault(i, {}).setdefault(j, shift)
    offsets = {}
    for root in neighbors:
        if root in offsets:
            continue
        offsets[root] = (0, 0, 0)
        pending = [root]
        while pending:
            i = pending.pop()
            for j, shift in neighbors[i].items():
                if j not in offsets:
                    offsets[j] = tuple(a - b for a, b in zip(offsets[i], shift))
                    pending.append(j)
    images = keys.copy()
    for edge in images:
        i, j = edge[:2]
        edge[2:] = [int(r) + b - a for r, a, b in zip(edge[2:], offsets[i], offsets[j])]
    return images


def input_fingerprints(graph, signed_moments):
    """Compute source-order and comparison digests on registered inputs."""
    return _fingerprints(graph, signed_moments)


def _fingerprints(graph, signed_moments, *, replay=None):
    unit = _working_unit(graph)
    geometry = validated_geometry(graph)
    ids = atom_ids(graph)
    moments = _array(signed_moments)
    if (moments.shape != (len(ids),) or moments.dtype.kind not in "fiu"
            or not np.isfinite(moments).all() or not np.isfinite(moments.astype(np.float32)).all()):
        raise ValueError("expected one finite signed moment per atom")
    order = ids.argsort().numpy()
    reference = {k: _array(_tensor(graph, k)) for k in ("Hon0", "Hoff0", "Sgon", "Sgoff")}
    reference.update({k: geometry[k] for k in (*FIELDS, "cell") if k in geometry})
    reference["unit"] = np.frombuffer(unit.encode("ascii"), dtype=np.uint8)
    stored = array_digest(reference)
    fields, edges = _reference_fields(geometry, ids, order, reference)
    canonical = _canonical_reference(geometry, fields, edges)
    # Replay only an exact R2 digest over the same source-order bytes. Retain
    # the original identity throughout prediction and scoring, never upgrade it.
    if (replay is not None and replay["h0_sg_sha256"] == stored
            and _REFERENCE in replay and replay[_REFERENCE] != canonical
            and replay[_REFERENCE] == _canonical_reference(geometry, fields, edges, legacy_floor=True)):
        warnings.warn("Replaying the registered R2 floor digest. Register both arms afresh "
                      "for corrected image comparison.", RuntimeWarning, stacklevel=2)
        canonical = replay[_REFERENCE]
    result = dict(atom_order_sha256=atom_order_digest(graph),
                  h0_sg_sha256=stored, canonical_h0_sg_sha256=canonical,
                  signed_moments_sha256=array_digest(dict(atom_ids=ids.numpy()[order],
                                                           signed=moments.astype(np.float64)[order])))
    # Only inter-site images need an additional proof. Never add it to an
    # old registration. A separate field name distinguishes the two digests.
    images = fields.pop("images")
    inter_site = np.any(images[:, 0] != images[:, 1])
    if replay is not None and _PERIODIC in replay and not inter_site:
        raise ValueError("unexpected periodic reference proof without inter-site edges")
    if inter_site and (replay is None or _PERIODIC in replay):
        fields["periodic_images"] = _periodic_images(images)
        result[_PERIODIC] = array_digest(fields)
    return result


def physical_h_digest(h, unit):
    """Bind a precomputed external prediction to its exact physical layout and unit."""
    return array_digest({_check_unit(unit): _array(h)})


def validate_evidence(proof, frame):
    """Validate the public, locator-free evidence carried by a prediction."""
    required = _PINS | {"input_map_sha256"}
    if (not isinstance(proof, dict) or not required <= proof.keys()
            or proof.keys() - required - {"grant_sha256", "labels_sha256", _REFERENCE, _PERIODIC}):
        raise ValueError("invalid input evidence fields")
    for value in proof.values():
        checked_sha256(value)
    if proof["frame_sha256"] != record_digest(frame_fields(frame)):
        raise ValueError("input evidence does not match the requested frame")


def _checked_graph(content):
    # Pass the already hashed snapshot. Never reopen the path for unpickling.
    from ...data.graph_data import NPZGraphDataset

    dataset = NPZGraphDataset(BytesIO(content))
    if len(dataset) != 1:
        raise ValueError("expected exactly one graph in the pinned NPZ")
    return dataset[0]


def _label_fingerprint(graph):
    values = {k: _array(_tensor(graph, k)) for k in
              (*FIELDS, "atom_ids", "cell", "Hon", "Hoff", "Son", "Soff") if k in graph}
    values["unit"] = np.frombuffer(_graph_unit(graph).encode("ascii"), dtype=np.uint8)
    if "label_exposure" in graph:
        values["label_exposure"] = np.frombuffer(graph.label_exposure.encode("ascii"), dtype=np.uint8)
    return array_digest(values)


@dataclass(frozen=True)
class CheckedInputs:
    graph: object
    moments: np.ndarray
    pins: MappingProxyType
    external: MappingProxyType

    def verify(self, frame, graph, moments=None):
        """Recheck mutable tensors before the forward and again on publication."""
        check_graph_identity(graph, frame)
        proof = dict(self.pins)
        validate_evidence(proof, frame)
        actual = _fingerprints(graph, self.moments if moments is None else moments, replay=proof)
        if _REFERENCE not in proof:
            del actual[_REFERENCE]
        for name, digest in actual.items():
            if digest != proof[name] or getattr(graph, name, digest) != digest:
                raise ValueError(f"{name} mismatch")
        return proof

    def check_external(self, source, h, unit):
        key = record_digest(source_fields(source))
        if self.external.get(key) != physical_h_digest(h, unit):
            raise ValueError("external physical H source or magnetic assignment mismatch")


@dataclass(frozen=True)
class CheckedLabels:
    graph: object
    pins: MappingProxyType
    fingerprint: str
    operation: Optional[str]
    external: MappingProxyType

    def comparison_fields(self):
        """Never upgrade legacy evidence by inferring a common reference from labels."""
        if _REFERENCE not in self.pins:
            return {"signed_moments_sha256": self.pins["signed_moments_sha256"]}
        return {k: self.pins[k] for k in _COMPARISON}

    def check_prediction(self, metadata, h):
        if metadata.get("input_evidence") != dict(self.pins):
            raise ValueError("mismatched input evidence for prediction and labels")
        if metadata["origin"] == "external-physical":
            key = record_digest(source_fields(metadata))
            if self.external.get(key) != physical_h_digest(h, metadata["unit"]):
                raise ValueError("external prediction disagrees with registered input evidence")

    def verify(self, frame, spectral):
        check_graph_identity(self.graph, frame, scoring_labels=True)
        validate_evidence(dict(self.pins), frame)
        if spectral and self.operation == "matrix":
            raise ValueError("A14 matrix-only grant does not authorize spectra")
        if self.fingerprint != _label_fingerprint(self.graph):
            raise ValueError("label evidence changed after verification")
        signed = self.pins["signed_moments_sha256"]
        if getattr(self.graph, "signed_moments_sha256", signed) != signed:
            raise ValueError("label magnetic evidence mismatch")
        return self.graph


@dataclass(frozen=True)
class InputFiles:
    """Private locators. Only digest fields may be copied to public records."""

    graph: Path
    moments: Path
    labels: Optional[Path]
    pins: MappingProxyType
    external: MappingProxyType
    operation: Optional[str]

    def load_inputs(self, frame):
        if self.operation not in (None, "inference"):
            raise ValueError("expected A14 inference authorization")
        validate_evidence(dict(self.pins), frame)
        data = pinned_bytes(self.graph, self.pins["graph_sha256"])
        signed = pinned_bytes(self.moments, self.pins["moments_sha256"])
        moments = np.load(BytesIO(signed), allow_pickle=False)
        if not isinstance(moments, np.ndarray):
            raise ValueError("expected a numeric moment vector")
        graph = _checked_graph(data)
        packet = CheckedInputs(graph, moments, self.pins, self.external)
        packet.verify(frame, graph)
        return packet

    def load_labels(self, frame):
        if self.labels is None or self.operation == "inference":
            raise ValueError("no verified labels for this operation")
        validate_evidence(dict(self.pins), frame)
        graph = _checked_graph(pinned_bytes(self.labels, self.pins["labels_sha256"]))
        check_graph_identity(graph, frame, scoring_labels=True)
        atom_ids(graph)
        return CheckedLabels(graph, self.pins, _label_fingerprint(graph), self.operation, self.external)


def comparison_identity(row, registration_for):
    """Return comparable digests, checking the independent map of each requested run."""
    if row.get("input_status") != "pinned":
        if any(k in row for k in _COMPARISON) or row.get("input_status", "unverified") != "unverified":
            raise ValueError("inconsistent magnetic input status")
        if registration_for is not None:
            raise ValueError("matched inputs require an independent registration")
        return None, None

    signed = checked_sha256(row.get("signed_moments_sha256"))
    reference = None
    if _REFERENCE in row or "input_map_sha256" in row:
        reference = checked_sha256(row.get(_REFERENCE))
        checked_sha256(row.get("input_map_sha256"))
    if registration_for is not None:
        files = registration_for(row)
        if (not isinstance(files, InputFiles) or reference is None or files.labels is None
                or any(files.pins.get(k) != row[k] for k in _COMPARISON)):
            raise ValueError("missing or inconsistent H0/Sg input registration")
        validate_evidence(dict(files.pins), dict(row, schema="nhg-frame-v1"))
        # The exact label-aligned image set is checked at scoring. Use only
        # the independent registration for this additional comparison key.
        reference = files.pins.get(_PERIODIC, reference)
    return signed, reference


def _join(path, pin, frames, grant=None, operation=None):
    path = Path(path)
    requested = {}
    for frame in frames:
        key = frame_fields(frame)["frame_id"]
        if key in requested:
            raise ValueError("duplicate requested frame_id")
        requested[key] = frame
    result, seen = {}, set()
    for line in pinned_bytes(path, pin).decode("utf-8").splitlines():
        row = strict_json(line)
        allowed = _PINS | {_REFERENCE, _PERIODIC, "dataset_id", "frame_id", "graph", "moments", "labels",
                           "labels_sha256", "grant_sha256", "external"}
        if (not isinstance(row, dict) or row.keys() - allowed
                or not isinstance(row.get("external", []), list)):
            raise ValueError("invalid input-map fields")
        key = identifier(row.get("frame_id"))
        if key in seen:
            raise ValueError("duplicate frame_id in input map")
        seen.add(key)
        if key not in requested:
            continue
        frame = requested[key]
        if row.get("dataset_id") != frame["dataset_id"] or row.get("grant_sha256") != grant:
            raise ValueError("input map dataset or grant mismatch")
        proof = {k: checked_sha256(row.get(k)) for k in _PINS}
        for name in (_REFERENCE, _PERIODIC):
            if name in row:
                proof[name] = checked_sha256(row[name])
        proof["input_map_sha256"] = pin
        if grant is not None:
            proof["grant_sha256"] = grant
        paths = {}
        for k in ("graph", "moments", "labels"):
            if k == "labels" and k not in row and "labels_sha256" not in row:
                continue
            if not isinstance(row.get(k), str) or not row[k]:
                raise ValueError(f"missing private {k} locator")
            paths[k] = path.parent / row[k]
            proof[k + "_sha256"] = checked_sha256(row.get(k + "_sha256"))
        validate_evidence(proof, frame)
        external = {}
        for entry in row.get("external", []):
            source = record_digest(source_fields(entry))
            if source in external:
                raise ValueError("duplicate external source")
            external[source] = checked_sha256(entry.get("h_sha256"))
        result[key] = InputFiles(paths["graph"], paths["moments"], paths.get("labels"),
                                 MappingProxyType(proof), MappingProxyType(external), operation)
    if not requested or result.keys() != requested.keys():
        raise ValueError("missing requested frame in input map")
    return result


def load_input_map(path, *, map_sha256, frames):
    """Join ordinary frame requests to a separately pinned private file map."""
    return _join(path, map_sha256, frames)


def load_a14_inputs(manifest, *, manifest_sha256, data_version, frame_ids, operation,
                    input_map, map_sha256, panel="impact", frames=40, parents=8):
    """Only after full roster approval, join selected rows to a separately pinned map."""
    selected = preflight_a14(manifest, manifest_sha256=manifest_sha256, data_version=data_version,
                             frame_ids=frame_ids, operation=operation, panel=panel, frames=frames,
                             parents=parents)
    files = _join(input_map, map_sha256, selected.values(), manifest_sha256, operation)
    return [(frame, files[key]) for key, frame in selected.items()]
