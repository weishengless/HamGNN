# SPDX-License-Identifier: GPL-3.0-only
"""Compare a completed physical-H prediction with independent OpenMX labels."""
from collections import Counter
import math
from pathlib import Path

import numpy as np
import torch

from ...utils.constants import au2ang
from ..overlap_reference import _graph_unit, _tensor
from .band_edges import band_edges
from .input_evidence import CheckedLabels, comparison_identity
from .prediction_io import basis_id, physical_blocks_ev, physical_geometry, read_prediction, write_kpair
from .reciprocal import assemble_pair
from .records import (array_digest, check_graph_identity, fractional_point,
                      frame_fields, source_fields)
from .score_receipt import check_export_tolerance
from .subspace import SubspaceReference


# Bohr. Allow rounding a wrapped packed FP32 position, never a nearest-site match.
_POSITION_ATOL = 1.e-5


def _aligned(prediction, labels):
    """Reindex onsite and directed images in label order, including cell wraps."""
    p, r = prediction.geometry, labels
    n = len(r.z)
    if (len(p.z) != n or ("atom_ids" in p) != ("atom_ids" in r)
            or ("cell" in p) != ("cell" in r)):
        raise ValueError("atom or cell identity mismatch")
    # Index into labels for each prediction atom. Never infer a permutation from Z.
    mapping = torch.arange(n)
    if "atom_ids" in p:
        lookup = {v: i for i, v in enumerate(r.atom_ids.tolist())}
        if set(lookup) != set(p.atom_ids.tolist()):
            raise ValueError("atom ID mismatch")
        mapping = torch.tensor([lookup[v] for v in p.atom_ids.tolist()])
    if (not torch.equal(p.z, r.z[mapping])
            or not torch.equal(p.reference_orbitals, r.reference_orbitals[mapping])):
        raise ValueError("element or orbital mismatch in registered atom order")
    delta = p.pos.double() - r.pos[mapping].double()
    wrap = torch.zeros_like(delta, dtype=torch.long)
    if "cell" in r:
        cell = r.cell.double()
        if not torch.allclose(p.cell.double(), cell, rtol=0., atol=1e-6):
            raise ValueError("cell mismatch")
        wrap = torch.linalg.solve(cell.T, delta.T).T.round().long()
        delta -= wrap.double() @ cell
    if delta.abs().max() > _POSITION_ATOL:
        raise ValueError("atomic positions differ beyond a verified lattice wrap")
    i, j = p.edge_index
    shift = p.cell_shift + wrap[j] - wrap[i]
    keys = torch.cat((mapping[p.edge_index].T, shift), dim=1)
    rows = {tuple(key): idx for idx, key in enumerate(keys.tolist())}
    reference = torch.cat((r.edge_index.T, r.cell_shift), dim=1)
    order = [rows.get(tuple(key)) for key in reference.tolist()]
    if len(order) != len(i) or None in order:
        raise ValueError("directed periodic images do not match")
    order = torch.tensor(order, dtype=torch.long)
    if not torch.equal(p.inv_edge_idx[order], order[r.inv_edge_idx]):
        raise ValueError("reverse image mismatch")
    return prediction.h[torch.cat((mapping.argsort(), n + order))]


def _moments(count, signed, absolute, squared, peak):
    return dict(count=count, signed_sum_ev=signed, abs_sum_ev=absolute, squared_sum_ev2=squared,
                mean_error_ev=signed / count if count else None,
                mae_ev=absolute / count if count else None,
                rmse_ev=math.sqrt(squared / count) if count else None, max_abs_ev=peak)


def _measure(values):
    x = values.numpy()
    if not x.size:
        return dict(_moments(0, 0., 0., 0., None), p95_abs_ev=None)
    absolute = np.abs(x)
    return dict(_moments(x.size, float(x.sum()), float(absolute.sum()), float((x*x).sum()),
                         float(absolute.max())), p95_abs_ev=float(np.quantile(absolute, .95)))


def _matrix(data, error, active):
    """Directed spin entries and spin combinations have different denominators."""
    n = len(data.z)
    i, j = data.edge_index
    distance = (data.pos[j].double() + data.nbr_shift.double() - data.pos[i].double()).norm(dim=1)
    near = distance * au2ang < 4.
    row = torch.arange(len(active))
    groups = dict(all=row, onsite=row[:n], near=row[n:][near], far=row[n:][~near])
    result = {}
    for name, rows in groups.items():
        mask = active[rows]
        up, down = (error[rows, spin][mask] for spin in (0, 1))
        result[name] = dict(both=_measure(torch.cat((up, down))),
                            up=_measure(up), down=_measure(down),
                            C=_measure((up + down) * .5), D=_measure((up - down) * .5))
    for channel, total in result["all"].items():
        expected = int(active.sum()) * (2 if channel == "both" else 1)
        if total["count"] != expected:
            raise ValueError("incorrect active-entry count")
        for key in ("count", "abs_sum_ev", "squared_sum_ev2", "signed_sum_ev"):
            parts = math.fsum(result[g][channel][key] for g in ("onsite", "near", "far"))
            tol = 1e-12 * total["abs_sum_ev"] if key == "signed_sum_ev" else 0.
            if not math.isclose(parts, total[key], rel_tol=1e-12, abs_tol=tol):
                raise ValueError(f"inconsistent {channel} {key}")
    return result


def _spectrum(data, target, predicted, frame, receipt, occupied, kpoints, tol, strict, out):
    if occupied is None:
        if kpoints is not None or strict or out is not None:
            raise ValueError("explicit occupied count required for spectra")
        return dict(status="not_requested")
    if type(occupied) is not int or not 0 < occupied < 2 * int(data.reference_orbitals.sum()):
        raise ValueError("invalid joint occupied count")
    if type(tol) not in (int, float) or not 0 <= tol < math.inf:
        raise ValueError("invalid degeneracy tolerance")
    mesh = [[0., 0., 0.]] if kpoints is None else [fractional_point(k) for k in kpoints]
    if not mesh or len(set(map(tuple, mesh))) != len(mesh):
        raise ValueError("supply one or more distinct k points")
    if not frame["eligible_spectrum"] or not all(k in data for k in ("Son", "Soff")):
        reason = "ineligible" if not frame["eligible_spectrum"] else "missing_physical_S"
        if strict or out is not None:
            raise ValueError(f"spectral calculation unavailable: {reason}")
        return dict(status="unavailable", reason=reason, occupied=occupied)
    if out is not None:
        out = Path(out)
        out.mkdir(parents=True, exist_ok=False)
    points = []
    for index, k in enumerate(mesh):
        href, hpred, overlap = assemble_pair(data, target, predicted, k)
        ref = SubspaceReference(href, overlap, occupied=occupied, degeneracy_tol=tol,
                                projections=False)
        energies = ref.predicted_energies(hpred)
        edge = band_edges(ref.target_energies, energies, occupied, tol)
        a, b = ref.target_spectrum, ref.describe(energies)
        point = dict(k_frac=k, reference_gap_ev=a.gap_ev, prediction_gap_ev=b.gap_ev,
                     gap_error_ev=b.gap_ev - a.gap_ev,
                     reference_up=list(a.spin_up_range), prediction_up=list(b.spin_up_range),
                     margin_ev=edge.margin_ev,
                     edge_rmse_ev=None if edge.loss is None else math.sqrt(edge.loss.item()))
        if out is not None:
            file = out / f"k{index:04d}.json"
            header = write_kpair(file, href, hpred, overlap, frame=frame, source=receipt,
                                 k_frac=k, occupied=occupied, basis_id=receipt["basis_id"],
                                 label_sha256=receipt["label_sha256"], degeneracy_tol_ev=tol,
                                 prediction_sha256=receipt["prediction_sha256"])
            point.update(kpair=file.name, npz_sha256=header["npz_sha256"],
                         record_sha256=header["record_sha256"])
        points.append(point)
        del href, hpred, overlap, ref
    return dict(status="ok", occupied=occupied, degeneracy_tol_ev=tol, points=points)


@torch.no_grad()
def score_prediction(path, labels, *, frame, source=None, occupied=None, kpoints=None,
                     degeneracy_tol=1e-8, strict_spectrum=False, kpair_dir=None):
    """Read and match a committed prediction. All reported energy errors are in eV."""
    if kpair_dir is not None:
        check_export_tolerance(degeneracy_tol)
    identity = frame_fields(frame)
    if not identity["eligible_matrix"]:
        raise ValueError("frame is ineligible for matrix scoring")
    checked = labels if isinstance(labels, CheckedLabels) else None
    if checked is not None:
        labels = checked.verify(frame, occupied is not None)
    check_graph_identity(labels, frame, scoring_labels=True)
    prediction = read_prediction(path, frame=frame, source=source)
    if checked is not None:
        checked.check_prediction(prediction.metadata, prediction.h)
    elif "input_evidence" in prediction.metadata:
        raise ValueError("missing label evidence for a pinned prediction")
    if getattr(labels, "spin_order", ["up", "down"]) != ["up", "down"]:
        raise ValueError("expected up then down labels")
    data = physical_geometry(labels)
    active, predicted, pred_error = physical_blocks_ev(
        data, _aligned(prediction, data), prediction.metadata["unit"])
    blocks = []
    for name, size in (("Hon", len(data.z)), ("Hoff", len(data.inv_edge_idx))):
        block = _tensor(labels, name).detach().cpu()
        if (block.dtype not in (torch.float32, torch.float64)
                or block.shape != (size, 2, data.reference_orbitals.size(1)**2)):
            raise ValueError(f"invalid physical {name} layout")
        blocks.append(block)
    _, target, label_error = physical_blocks_ev(data, torch.cat(blocks), _graph_unit(labels))
    data.reference_unit = "eV"
    matrix = _matrix(data, predicted - target, active)
    if occupied is not None and identity["eligible_spectrum"] and all(k in labels for k in ("Son", "Soff")):
        for name in ("Son", "Soff"):
            data[name] = _tensor(labels, name).detach().cpu()
    # Bind the label order and physical S before publishing even the first k point.
    operands = {k: data[k] for k in data.keys() if k != "reference_unit"}
    receipt = dict(schema="nhg-score-v1", **identity, **source_fields(prediction.metadata),
                   basis_id=basis_id(data), prediction_sha256=prediction.metadata["record_sha256"],
                   label_sha256=array_digest(dict(operands, H_ev=target)),
                   input_status="pinned" if checked is not None else "unverified",
                   pre_projection_max_abs_ev=dict(prediction=pred_error, label=label_error),
                   matrix=matrix)
    if checked is not None:
        receipt.update(checked.comparison_fields())
    for seed in ("initialization_seed", "order_seed"):
        if seed in prediction.metadata:
            receipt[seed] = prediction.metadata[seed]
    receipt["spectrum"] = _spectrum(data, target, predicted, frame, receipt, occupied, kpoints,
                                    degeneracy_tol, strict_spectrum, kpair_dir)
    return receipt


_AVERAGED = ("mean_error_ev", "mae_ev", "rmse_ev", "max_abs_ev", "p95_abs_ev")


def _mean_metrics(records):
    return {k: math.fsum(r[k] for r in records) / len(records) if records else None
            for k in _AVERAGED}


class _ChannelSummary:
    """Keep additive totals and parent sums, never past score records."""

    def __init__(self):
        self.total = Counter()
        self.maximum = None
        self.parents = {}

    def add(self, entry, seed, parent):
        if not entry["count"]:
            return
        for k in ("count", "signed_sum_ev", "abs_sum_ev", "squared_sum_ev2"):
            self.total[k] += entry[k]
        self.maximum = max(self.maximum or 0., entry["max_abs_ev"])
        sums = self.parents.setdefault(seed, {}).setdefault(parent, Counter())
        sums["frames"] += 1
        for k in _AVERAGED:
            sums[k] += entry[k]

    def summary(self):
        total = self.total
        pooled = _moments(total["count"], total["signed_sum_ev"], total["abs_sum_ev"],
                          total["squared_sum_ev2"], self.maximum)
        frames, seeds = Counter(), []
        for parents in self.parents.values():
            means = []
            for sums in parents.values():
                frames.update(sums)
                means.append({k: sums[k] / sums["frames"] for k in _AVERAGED})
            seeds.append(_mean_metrics(means))
        count = frames["frames"]
        return dict(contributing_frames=count, contributing_seeds=len(seeds),
                    parents_per_seed={seed: len(group) for seed, group in self.parents.items()},
                    pooled=pooled, equal_frame={k: frames[k] / count if count else None for k in _AVERAGED},
                    equal_parent_seed=_mean_metrics(seeds))


def aggregate_scores(rows, *, registration_for=None):
    """Reduce scalar frame reports by data version, panel, role and model.

    Within a seed, average frames within each parent before giving those parents
    equal weight. Finally average the seed means. Empty groups have no vote.
    For matched inputs supply registration_for(row) returning the independently
    pinned InputFiles for that run and frame. Otherwise the summary is descriptive.
    """
    fields = ("dataset_id", "panel", "split", "exposure", "model_id")
    groups, frames, seen = {}, {}, set()
    for row in rows:
        if row["schema"] != "nhg-score-v1":
            raise ValueError("expected a frame score")
        key = tuple(row[k] for k in fields)
        frame = (row["dataset_id"], row["frame_id"])
        identity = (row["panel"], row["parent_id"], row["split"], row["exposure"],
                    row["basis_id"], row["label_sha256"], comparison_identity(row, registration_for))
        if frames.setdefault(frame, identity) != identity:
            raise ValueError("inconsistent identity for the same frame")
        seed = row["seed_id"]
        sample = (frame, row["model_id"], seed)
        if sample in seen:
            raise ValueError("duplicate frame score")
        seen.add(sample)
        if key not in groups:
            matrix = {region: {ch: _ChannelSummary() for ch in channels}
                      for region, channels in row["matrix"].items()}
            groups[key] = dict(zip(fields, key), frames=0, matrix=matrix, checkpoints={})
        group = groups[key]
        if group["checkpoints"].setdefault(seed, row["checkpoint_id"]) != row["checkpoint_id"]:
            raise ValueError("cannot pool multiple checkpoints of one model and seed")
        group["frames"] += 1
        for region, channels in group["matrix"].items():
            for ch, accumulator in channels.items():
                accumulator.add(row["matrix"][region][ch], seed, row["parent_id"])
    result = []
    for key, group in sorted(groups.items()):
        matrix = {region: {ch: acc.summary() for ch, acc in channels.items()}
                  for region, channels in group["matrix"].items()}
        result.append(dict(group, matrix=matrix,
                           input_check="registered" if registration_for is not None else "descriptive_only"))
    return result


def _paired_points(left, right):
    keys = ("status", "occupied", "degeneracy_tol_ev", "reason")
    if any(left.get(k) != right.get(k) for k in keys):
        raise ValueError("different spectral requests for the same frame")

    def by_coordinate(spectrum):
        points = spectrum.get("points", [])
        index = {tuple(p["k_frac"]): p for p in points}
        if len(index) != len(points):
            raise ValueError("duplicate k point")
        return index

    a, b = by_coordinate(left), by_coordinate(right)
    if a.keys() != b.keys():
        raise ValueError("missing paired k point")
    points = []
    for k in sorted(a):
        if any(a[k][key] != b[k][key] for key in ("reference_up", "reference_gap_ev")):
            raise ValueError("different reference spectra")
        points.append(dict(k_frac=list(k), occupied=left["occupied"], r2=a[k], nextham4=b[k]))
    return points


def pair_scores(rows, *, registration_for=None):
    """Join R2 and four-layer scores by identity, retaining both checkpoint IDs.

    Pass registration_for(row) as in aggregate_scores for matched comparisons.
    A descriptive replay alone cannot establish a common H0/Sg registration.
    """
    fields = ("dataset_id", "panel", "split", "exposure", "parent_id", "frame_id", "seed_id")
    groups = {}
    for row in rows:
        if row["schema"] != "nhg-score-v1" or row["model_id"] not in ("r2", "nextham4"):
            raise ValueError("expected R2 and four-layer frame scores")
        if not isinstance(row["seed_id"], str) or row["seed_id"].isdecimal():
            raise ValueError("use an explicit paired seed label, not a numeric RNG seed")
        pair = groups.setdefault(tuple(row[k] for k in fields), {})
        if row["model_id"] in pair:
            raise ValueError("duplicate score for a frame and seed")
        pair[row["model_id"]] = row
    output = []
    for key, pair in sorted(groups.items()):
        if len(pair) != 2:
            raise ValueError("missing paired model score")
        a, b = pair["r2"], pair["nextham4"]
        left_spin, left_reference = comparison_identity(a, registration_for)
        right_spin, right_reference = comparison_identity(b, registration_for)
        if left_spin != right_spin:
            raise ValueError("different magnetic inputs for paired scores")
        if left_reference != right_reference:
            raise ValueError("different H0/Sg inputs for paired scores")
        if a["basis_id"] != b["basis_id"] or a["label_sha256"] != b["label_sha256"]:
            raise ValueError("different label or basis for paired scores")
        delta = {}
        for region, channels in a["matrix"].items():
            delta[region] = {}
            for name, left in channels.items():
                right = b["matrix"][region][name]
                if left["count"] != right["count"]:
                    raise ValueError("different active-entry counts")
                value = right["mae_ev"] - left["mae_ev"] if left["count"] else None
                delta[region][name] = value
        output.append(dict(zip(fields, key), r2=source_fields(a), nextham4=source_fields(b),
                           input_check="registered" if registration_for is not None else "descriptive_only",
                           basis_id=a["basis_id"], label_sha256=a["label_sha256"],
                           mae_delta_ev=delta, spectrum_status=a["spectrum"]["status"],
                           points=_paired_points(a["spectrum"], b["spectrum"])))
    return output
