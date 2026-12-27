# SPDX-License-Identifier: GPL-3.0-only
"""Single-device NextHAM experiment for labelled, collinear OpenMX graphs."""
import argparse
import hashlib
import json
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Optional

import torch
import yaml

from hamgnn.models.continuous_collinear import continuous_collinear
from hamgnn.models.hamgnn_output import HamGNNPlusPlusOut
from hamgnn.models.nextham import NextHAMRepresentation
from hamgnn.models.nextham.reciprocal import assemble_k
from hamgnn.models.nextham.subspace import SubspaceReference
from hamgnn.models.nextham.training_data import TrainingData


# Bump the format for a new file schema, and the semantics whenever the
# same weights would implement a different forward function.
_FORMAT_VERSION = 2
_MODEL_SEMANTICS = "periodic-collinear-v2/smooth-nonscalar-rms-eps1e-5"


@dataclass
class Config:
    npz: str
    split: str
    radii: str
    cutoff: float
    width: float
    moments: Optional[str] = None
    coefficient_ev: Optional[float] = None
    saturation: float = 1.
    model: dict = field(default_factory=dict)
    seed: int = 2026121601
    epochs: int = 1
    structures_per_step: int = 1
    lr: float = 1e-3
    weight_decay: float = 1e-4
    warmup_steps: int = 0
    lr_floor: float = 1e-4
    cosine: bool = False
    validate_every: int = 1
    occupied: Optional[int] = None
    kpoint: list = field(default_factory=lambda: [0., 0., 0.])
    conduction: int = 0
    degeneracy_tol: float = 1e-8
    frontier: Optional[int] = None
    weights: dict = field(default_factory=dict)

    def __post_init__(self):
        for name in ("npz", "split", "radii", "moments"):
            path = getattr(self, name)
            if path is not None:
                setattr(self, name, os.fspath(path))
        for name in ("epochs", "structures_per_step", "validate_every", "occupied", "frontier",
                     "seed", "conduction", "warmup_steps"):
            x = getattr(self, name)
            if x is None and name in ("occupied", "frontier"):
                continue
            lower = 0 if name in ("seed", "conduction", "warmup_steps") else 1
            if type(x) is not int or x < lower:
                raise ValueError(f"{name} must be an integer >= {lower}")
        for name in ("cutoff", "width", "lr", "saturation", "weight_decay", "lr_floor",
                     "degeneracy_tol"):
            x = getattr(self, name)
            if not 0 <= x < math.inf or (not x and name in ("lr", "saturation", "width", "cutoff")):
                raise ValueError(f"invalid {name}")
        if type(self.cosine) is not bool or ((self.warmup_steps or self.cosine)
                                             and self.lr_floor > self.lr):
            raise ValueError("use a boolean cosine flag and lr_floor <= lr for scheduling")
        if len(self.kpoint) != 3 or not all(math.isfinite(x) for x in self.kpoint):
            raise ValueError("expected three finite fractional kpoint coordinates")
        if not isinstance(self.weights, dict) or set(self.weights) - {"pp", "qq", "pq", "frontier"}:
            raise ValueError("unknown subspace weights")
        if not all(0 <= w < math.inf for w in self.weights.values()):
            raise ValueError("weights must be finite and nonnegative")
        if any(self.weights.values()) and self.occupied is None:
            raise ValueError("spectral weights require occupied")
        if self.weights.get("frontier") and self.frontier is None:
            raise ValueError("frontier weight requires a frontier window")


def make_model(data, cfg):
    rep = NextHAMRepresentation(cutoff=cfg.cutoff, nao_max=data.nao_max,
                                basis_def=data.basis_def, **cfg.model)
    reference = dict(basis_overrides=data.basis_def, unit="eV", residual_unit="eV",
                     taper=dict(width=cfg.width, radii=data.radii))
    if cfg.coefficient_ev is not None:
        reference.update(mode="fixed", coefficient=cfg.coefficient_ev)
    head = HamGNNPlusPlusOut(
        rep.irreps_node_features, rep.irreps_node_features, nao_max=data.nao_max,
        ham_only=True, spin_constrained=True, collinear_spin=True, soc_switch=False,
        overlap_reference=reference,
    )
    return torch.nn.ModuleList([rep, head])


def _log(event, **values):
    print(json.dumps(dict(event=event, **values), allow_nan=False), flush=True)


def objective(model, item, cfg, *, diagnostics=False):
    """Return a differentiable loss and detached metrics for a single crystal."""
    h = continuous_collinear(*model, item.graphs, item.moments, saturation=cfg.saturation,
                            exchange_mode="periodic")
    loss, mae = item.errors(h)
    metrics = dict(mse_ev2=loss.item(), mae_mev=1000 * mae.item())
    spectrum = {}
    if cfg.occupied is not None and (diagnostics or any(cfg.weights.values())):
        graph = item.spectral_graph
        target, overlap = assemble_k(graph, item.target, cfg.kpoint)
        ref = SubspaceReference(target, overlap, occupied=cfg.occupied, conduction=cfg.conduction,
                                degeneracy_tol=cfg.degeneracy_tol, frontier=cfg.frontier)
        del target, overlap
        prediction, _ = assemble_k(graph, h, cfg.kpoint)
        terms = {}
        if any(cfg.weights.get(k) for k in ("pp", "qq", "pq")):
            terms.update(ref.losses(prediction))
        if cfg.weights.get("frontier"):
            terms["frontier"] = ref.frontier_loss(prediction)
        for name, value in terms.items():
            metrics[name + "_ev2"] = value.item()
            loss = loss + cfg.weights.get(name, 0.) * value
        if diagnostics:
            truth, pred = ref.target_spectrum, ref.spectrum(prediction)
            metrics["spacing_mae_mev"] = 1000 * abs(truth.gap_ev - pred.gap_ev)
            spectrum = dict(target_mev=1000 * truth.gap_ev, prediction_mev=1000 * pred.gap_ev,
                            target_up=truth.spin_up_range, prediction_up=pred.spin_up_range,
                            p_counts=ref.p_counts)
    if not torch.isfinite(loss):
        raise FloatingPointError("nonfinite objective")
    metrics["loss_ev2"] = loss.item()
    return loss, metrics, spectrum


def _mean(rows):
    return {k: math.fsum(row[k] for row in rows) / len(rows) for k in rows[0]}


@torch.no_grad()
def validate(model, data, cfg, device, epoch):
    model.eval()
    rows = []
    for index in data.val_idx:
        _, metrics, spectrum = objective(model, data.prepare(index, device), cfg, diagnostics=True)
        rows.append(metrics)
        if spectrum:
            _log("spacing", epoch=epoch, index=index, kpoint=cfg.kpoint,
                 occupied=cfg.occupied, **spectrum)
    summary = _mean(rows)
    _log("validation", epoch=epoch, structures=len(rows), **summary)
    return summary


def learning_rate(cfg, step, steps):
    """Zero-based update index. Interpolate between the specified endpoints."""
    if step < cfg.warmup_steps:
        factor = step / max(1, cfg.warmup_steps - 1)
    elif cfg.cosine:
        fraction = (step - cfg.warmup_steps) / max(1, steps - cfg.warmup_steps - 1)
        factor = (1. + math.cos(math.pi * fraction)) * .5
    else:
        return cfg.lr
    return cfg.lr_floor + (cfg.lr - cfg.lr_floor) * factor


def train_epoch(model, data, cfg, optimizer, device, epoch):
    model.train()
    rng = torch.Generator().manual_seed(cfg.seed + epoch)
    order = torch.randperm(len(data.train_idx), generator=rng).tolist()
    size = cfg.structures_per_step
    per_epoch = math.ceil(len(order) / size)
    rows = []
    for batch, start in enumerate(range(0, len(order), size)):
        step = (epoch - 1) * per_epoch + batch
        lr = learning_rate(cfg, step, cfg.epochs * per_epoch)
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        group = order[start:start + size]
        for pos in group:
            item = data.prepare(data.train_idx[pos], device)
            loss, metrics, _ = objective(model, item, cfg)
            (loss / len(group)).backward()
            rows.append(metrics)
            del item, loss
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        _log("update", epoch=epoch, step=step + 1, lr=lr, grad_norm=norm.item(),
             structures=len(group), **_mean(rows[-len(group):]))
    _log("training", epoch=epoch, structures=len(rows), **_mean(rows))


def _save(path, **state):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        torch.save(state, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _data_and_meta(cfg):
    data = TrainingData(cfg.npz, cfg.split, radii=cfg.radii, moments=cfg.moments,
                        cutoff=cfg.cutoff, width=cfg.width)
    meta = dict(version=_FORMAT_VERSION, model_semantics=_MODEL_SEMANTICS,
                config=asdict(cfg), train=data.train_idx, val=data.val_idx,
                sources=data.source_signature(), basis=data.basis_def,
                radii=data.radii, exchange_mode="periodic")
    return data, meta


def _load(path, meta, *, migrate_v1=False):
    """Check the file independently of the caller's expected metadata."""
    with open(path, "rb") as stream:
        state = torch.load(stream, map_location="cpu", weights_only=True)
        saved = state.get("meta") if isinstance(state, dict) else None
        version = saved.get("version") if isinstance(saved, dict) else None
        required = 1 if migrate_v1 else _FORMAT_VERSION
        if type(version) is not int or version != required:
            raise ValueError(f"checkpoint version mismatch: got version {version!r}, expected {required}")
        expected = meta
        if migrate_v1:
            # v1 carried no forward identity. Never infer one or reuse its optimizer.
            expected = dict(meta, version=1)
            del expected["model_semantics"]
        elif saved.get("model_semantics") != _MODEL_SEMANTICS:
            raise ValueError("missing or incompatible checkpoint model semantics")
        if saved != expected:
            raise ValueError("checkpoint configuration, data, basis or split mismatch")
        if not migrate_v1:
            return state

        epoch = state.get("epoch")
        if type(epoch) is not int or not 0 <= epoch <= meta["config"]["epochs"]:
            raise ValueError("invalid legacy checkpoint epoch")
        if not isinstance(state.get("model"), dict):
            raise ValueError("missing legacy model state")
        stream.seek(0)
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    origin = dict(checkpoint=str(path), sha256=digest.hexdigest(), epoch=epoch,
                  version=version, model_semantics=_MODEL_SEMANTICS)
    return dict(model=state["model"], origin=origin)


def _restore_weights(model, weights):
    # Extra state can otherwise replace a fixed coefficient, unit or taper
    # despite a matching configuration and a strict state-dict load.
    reference = model[1].overlap_reference
    expected = reference.get_extra_state()
    saved = weights.get("1.overlap_reference._extra_state", {})
    if not isinstance(saved, dict):
        raise ValueError("invalid checkpoint reference")
    if expected["mode"] == "fit":
        expected.update(coefficient=saved.get("coefficient"), ready=True)
    if saved != expected:
        raise ValueError("checkpoint reference mismatch")
    for name, parameter in model.named_parameters():
        value = weights.get(name)
        if (not isinstance(value, torch.Tensor) or value.dtype != parameter.dtype
                or value.shape != parameter.shape or not torch.isfinite(value).all()):
            raise ValueError(f"incompatible checkpoint parameter {name}")
    model.load_state_dict(weights, strict=True)


def run(cfg, checkpoint, *, device="cpu", resume=False, evaluate=False, stop_after=None,
        migrate_v1_from=None):
    """Start, explicitly migrate weights, resume or evaluate a saved run."""
    path = Path(checkpoint)
    if sum((resume, evaluate, migrate_v1_from is not None)) > 1:
        raise ValueError("choose one of resume, evaluate or migrate_v1_from")
    if path.exists() and not (resume or evaluate):
        raise FileExistsError(f"{path} already exists, use --resume or a fresh checkpoint path")
    first = 0 if migrate_v1_from is not None else 1
    if stop_after is not None and (type(stop_after) is not int or not first <= stop_after <= cfg.epochs):
        raise ValueError(f"stop_after must be between {first} and epochs")
    if any(int(os.environ.get(key, "1")) != 1 for key in
           ("WORLD_SIZE", "SLURM_STEP_NUM_TASKS", "OMPI_COMM_WORLD_SIZE", "PMI_SIZE")):
        raise ValueError("run one process per experiment")
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(cfg.seed)
    data, meta = _data_and_meta(cfg)
    if resume or evaluate:
        state = _load(path, meta)
    elif migrate_v1_from is not None:
        state = _load(migrate_v1_from, meta, migrate_v1=True)
    model = make_model(data, cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    epoch = 0
    origin = None
    if migrate_v1_from is not None:
        _restore_weights(model, state["model"])
        origin = state["origin"]
        del state
    elif resume or evaluate:
        origin = state.get("origin")
        _restore_weights(model, state["model"])
        epoch = state["epoch"]
        if resume:
            optimizer.load_state_dict(state["optimizer"])
        del state
    else:
        model[1].overlap_reference.fit(data.train_graphs)
    _log("setup", epoch=epoch, device=str(device), train=len(data.train_idx), val=len(data.val_idx),
         trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
         coefficient_ev=model[1].overlap_reference.coefficient, weights=cfg.weights, origin=origin)
    last = cfg.epochs if stop_after is None else stop_after
    if evaluate or epoch == 0 or epoch >= last:
        summary = validate(model, data, cfg, device, epoch)
    if last == 0:  # Explicit migration without a parameter update.
        _save(path, meta=meta, epoch=0, model=model.state_dict(),
              optimizer=optimizer.state_dict(), origin=origin)
    if not evaluate:
        for current in range(epoch + 1, last + 1):
            train_epoch(model, data, cfg, optimizer, device, current)
            if current % cfg.validate_every == 0 or current == last:
                summary = validate(model, data, cfg, device, current)
            _save(path, meta=meta, epoch=current, model=model.state_dict(),
                  optimizer=optimizer.state_dict(), origin=origin)
    if device.type == "cuda":
        _log("memory", peak_cuda_mib=torch.cuda.max_memory_allocated(device) / 2**20)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--stop-after", type=int, help="absolute epoch (zero exports migrated weights only)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--evaluate", action="store_true")
    mode.add_argument("--migrate-v1-from", type=Path,
                      help="import legacy v1 weights and reference into a fresh run")
    args = parser.parse_args()
    config = Config(**yaml.safe_load(args.config.read_text(encoding="utf-8")))
    run(config, args.checkpoint, device=args.device, stop_after=args.stop_after,
        resume=args.resume, evaluate=args.evaluate, migrate_v1_from=args.migrate_v1_from)


if __name__ == "__main__":
    main()
