# SPDX-License-Identifier: GPL-3.0-only
"""Single-device NextHAM experiment for labelled, collinear OpenMX graphs."""
import argparse
import hashlib
from contextlib import nullcontext
from copy import copy
import json
import math
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Optional

import torch
import yaml
from e3nn import o3

from hamgnn.models.continuous_collinear import continuous_collinear
from hamgnn.models.hamgnn_output import HamGNNPlusPlusOut
from hamgnn.models.nextham import NextHAMRepresentation
from hamgnn.models.nextham.band_edges import band_edges
from hamgnn.models.nextham.reciprocal import assemble_pair
from hamgnn.models.nextham.subspace import SubspaceReference
from hamgnn.models.nextham.timing import StageTimer
from hamgnn.models.nextham.training_data import TrainingData


# Bump the format for a new file schema, and the semantics whenever the
# same weights would implement a different forward function.
_FORMAT_VERSION = 2
_MODEL_SEMANTICS = "periodic-collinear-v2/smooth-nonscalar-rms-eps1e-5"


def _valid_kpoint(k):
    return (isinstance(k, (list, tuple)) and len(k) == 3
            and all(type(x) in (int, float) and math.isfinite(x) for x in k))


def _model_config(model):
    """Encode ordered hidden irreps as YAML-safe pairs without simplifying them."""
    if "irreps_hidden" not in model:
        return model
    value = model["irreps_hidden"]
    try:
        if isinstance(value, (str, o3.Irrep)):
            irreps = o3.Irreps(value)
        elif isinstance(value, (list, tuple)):  # includes o3.Irreps
            terms = []
            for term in value:
                if isinstance(term, (str, o3.Irrep)):
                    term = (1, term)
                if not isinstance(term, (list, tuple)):
                    raise ValueError
                mul, ir = term
                # e3nn 0.5 expects a tuple for (degree, parity), even in YAML.
                terms.append((mul, tuple(ir) if isinstance(ir, list) else ir))
            irreps = o3.Irreps(terms)
        else:
            raise ValueError
    except (AssertionError, TypeError, ValueError) as exc:
        raise ValueError("invalid model.irreps_hidden") from exc
    # bool is an int subclass and compares equal to 0 or 1 in metadata.
    if not irreps.count("0e") or any(
            type(m) is not int or m < 0 or type(ir.l) is not int or ir.l < 0
            or type(ir.p) is not int or ir.p not in (-1, 1) for m, ir in irreps):
        raise ValueError("invalid model.irreps_hidden")
    if isinstance(value, str):
        return model
    return dict(model, irreps_hidden=[[m, str(ir)] for m, ir in irreps])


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
    train_kpoints: Optional[list] = None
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
        if not _valid_kpoint(self.kpoint):
            raise ValueError("expected three finite fractional kpoint coordinates")
        if self.train_kpoints is not None and (
                not isinstance(self.train_kpoints, list) or not self.train_kpoints
                or not all(_valid_kpoint(k) for k in self.train_kpoints)):
            raise ValueError("train_kpoints must be a nonempty list of fractional k points")
        self.model = _model_config(self.model)
        self.kpoint = list(self.kpoint)
        if self.train_kpoints is not None:
            self.train_kpoints = [list(point) for point in self.train_kpoints]
        if not isinstance(self.weights, dict) or set(self.weights) - {
            "pp", "qq", "pq", "frontier", "edges"
        }:
            raise ValueError("unknown subspace weights")
        if not all(type(w) in (int, float) and 0 <= w < math.inf for w in self.weights.values()):
            raise ValueError("weights must be finite and nonnegative")
        if any(self.weights.values()) and self.occupied is None:
            raise ValueError("spectral weights require occupied")
        if self.weights.get("frontier") and self.frontier is None:
            raise ValueError("frontier weight requires a frontier window")


def make_model(data, cfg):
    rep = NextHAMRepresentation(cutoff=cfg.cutoff, nao_max=data.nao_max,
                                basis_def=data.basis_def, **_model_config(cfg.model))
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


def _resolve_execution(configured, *, grouped=False, orbital_maps=False,
                       retain_activations=False, chunk_size=None):
    """Resolve all runtime overrides against the representation's original chunk size."""
    if not all(type(v) is bool for v in (grouped, orbital_maps, retain_activations)):
        raise ValueError("execution switches must be boolean")
    size = configured if chunk_size is None else chunk_size
    if size is not None and (type(size) is not int or size < 1):
        raise ValueError("chunk_size must be a positive integer")
    return dict(grouped=grouped, orbital_maps=orbital_maps, chunk_size=size,
                retain_activations=retain_activations and size is not None)


def configure_execution(model, **options):
    """Low-level switch for numerical experiments, including unsafe candidates."""
    from hamgnn.models.continuous_collinear import configure_orbital_maps

    configured = model[0].blocks[0].configured_chunk_size if model is not None else None
    policy = _resolve_execution(configured, **options)
    rep, head = model
    for block in rep.blocks:
        block.configure_execution(grouped=policy["grouped"],
                                  recompute=not policy["retain_activations"],
                                  edge_chunk_size=policy["chunk_size"])
    configure_orbital_maps(head, enabled=policy["orbital_maps"])


def _restricted_fp32(model, *, grouped, orbital_maps, chunk_override):
    """Use the same rule for requested policies and live modules."""
    # Individual kernels can change rounding even when all other flags match.
    # A single passing step cannot certify other inputs or subsequent steps.
    return (grouped or orbital_maps or chunk_override) and any(
        p.dtype == torch.float32 for p in model.parameters()
    )


def _training_execution(model, **options):
    """Choose once, before validation, training or calibration. Never switch mid-run."""
    configured = model[0].blocks[0].configured_chunk_size
    requested = _resolve_execution(configured, **options)
    if _restricted_fp32(model, grouped=requested["grouped"], orbital_maps=requested["orbital_maps"],
                        chunk_override=requested["chunk_size"] != configured):
        native = _resolve_execution(configured)
        configure_execution(model, **native)
        reason = ("FP32 grouping, orbital maps and chunk overrides are benchmark-only. "
                  "Using the native YAML policy.")
        return dict(native, requested=requested, fallback_reason=reason)
    configure_execution(model, **requested)
    return requested


def _check_training_execution(model):
    """Prevent direct epoch or validation calls from bypassing the runner's policy."""
    blocks = [block for rep in model.children() if isinstance(rep, NextHAMRepresentation)
              for block in rep.blocks]
    if _restricted_fp32(
        model,
        grouped=any(b.grouped for b in blocks),
        orbital_maps=any(getattr(m, "_orbital_maps", None) is not None for m in model.children()),
        chunk_override=any(b.edge_chunk_size != b.configured_chunk_size for b in blocks),
    ):
        raise ValueError("unverified FP32 execution policy, use the benchmark for comparisons")


def _execution_args(parser):
    parser.add_argument("--grouped", action="store_true",
                        help="benchmark grouped attention (FP32 training falls back to native)")
    parser.add_argument("--orbital-maps", action="store_true",
                        help="benchmark orbital maps (FP32 training falls back to native)")
    parser.add_argument("--retain-activations", action="store_true",
                        help="keep chunk activations instead of replaying them in backward (higher memory)")
    parser.add_argument("--chunk-size", type=int,
                        help="override chunk size in benchmarks (FP32 training keeps the YAML size)")


def _execution_options(args):
    return dict(grouped=args.grouped, orbital_maps=args.orbital_maps,
                retain_activations=args.retain_activations, chunk_size=args.chunk_size)


def _log(event, **values):
    print(json.dumps(dict(event=event, **values), allow_nan=False), flush=True)


def _spectral(item, h, cfg, kpoint, diagnostics, timer, phase):
    projected = any(cfg.weights.get(k) for k in ("pp", "qq", "pq"))
    window = bool(cfg.weights.get("frontier"))
    edges = bool(cfg.weights.get("edges"))
    with timer.measure(phase + ".assembly"):
        target, prediction, overlap = assemble_pair(item.spectral_graph, item.target, h, kpoint)
    with timer.measure(phase + ".reference"):
        ref = SubspaceReference(target, overlap, occupied=cfg.occupied, conduction=cfg.conduction,
                                degeneracy_tol=cfg.degeneracy_tol, frontier=cfg.frontier,
                                projections=projected or window)
    del target, overlap
    terms, spectrum = {}, {}
    if projected or window:
        with timer.measure(phase + ".projection"):
            if projected:
                terms.update(ref.losses(prediction))
            if window:
                terms["frontier"] = ref.frontier_loss(prediction)
    if edges or diagnostics:
        with timer.measure(phase + ".prediction"):
            # Use one solve for loss and diagnostics. Logging alone must not
            # build an eigenvalue backward graph or retain its eigenvectors.
            energies = ref.predicted_energies(prediction if edges else prediction.detach())
            result = band_edges(ref.target_energies, energies, cfg.occupied, cfg.degeneracy_tol)
            if edges:
                if result.loss is None:
                    raise ValueError("ambiguous target spin counts at the filling, disable weights.edges")
                terms["edges"] = result.loss
            if diagnostics:
                truth, pred = ref.target_spectrum, ref.describe(energies)
                spectrum = dict(target_mev=1000 * truth.gap_ev, prediction_mev=1000 * pred.gap_ev,
                                target_up=truth.spin_up_range, prediction_up=pred.spin_up_range,
                                p_counts=ref.p_counts,
                                margin_mev=None if result.margin_ev is None else 1000 * result.margin_ev,
                                edge_rmse_mev=None if result.loss is None
                                else 1000 * math.sqrt(result.loss.item()))
    return terms, spectrum


def loss_components(model, item, cfg, *, diagnostics=False, timer=None, phase="train", kpoint=None):
    """Shared forward pass for training and the read-only execution benchmark."""
    timer = timer or StageTimer(item.target.device)
    with timer.measure(phase + ".forward"):
        h = continuous_collinear(*model, item.graphs, item.moments, saturation=cfg.saturation,
                                exchange_mode="periodic")
        loss, mae = item.errors(h)
    metrics = dict(mse_ev2=loss.item(), mae_mev=1000 * mae.item())
    terms, spectrum = {}, {}
    if cfg.occupied is not None and (diagnostics or any(cfg.weights.values())):
        point = cfg.kpoint if kpoint is None else kpoint
        terms, spectrum = _spectral(item, h, cfg, point, diagnostics, timer, phase)
        if diagnostics:
            metrics["spacing_mae_mev"] = abs(spectrum["target_mev"] - spectrum["prediction_mev"])
            t0, t1 = spectrum["target_up"]
            p0, p1 = spectrum["prediction_up"]
            metrics["spin_mismatch_fraction"] = float(t0 > p1 or p0 > t1)
    return h, loss, terms, metrics, spectrum


def total_loss(matrix, terms, cfg):
    loss = matrix
    for name, value in terms.items():
        loss = loss + cfg.weights.get(name, 0.) * value
    if not torch.isfinite(loss):
        raise FloatingPointError("nonfinite objective")
    return loss


def objective(model, item, cfg, *, diagnostics=False, timer=None, phase="train", kpoint=None):
    """Return a differentiable loss and detached metrics for a single crystal."""
    _, matrix, terms, metrics, spectrum = loss_components(
        model, item, cfg, diagnostics=diagnostics, timer=timer, phase=phase, kpoint=kpoint)
    loss = total_loss(matrix, terms, cfg)
    metrics.update({name + "_ev2": value.item() for name, value in terms.items()})
    metrics["loss_ev2"] = loss.item()
    return loss, metrics, spectrum


def _mean(rows):
    return {k: math.fsum(row[k] for row in rows) / len(rows) for k in rows[0]}


@torch.no_grad()
def validate(model, data, cfg, device, epoch, timer=None, phase="validation", *, report=_log):
    _check_training_execution(model)
    model.eval()
    timer = timer or StageTimer(device)
    rows = []
    for index in data.val_idx:
        with timer.measure(phase + ".prepare"):
            item = data.prepare(index, device)
        _, metrics, spectrum = objective(model, item, cfg, diagnostics=True, timer=timer, phase=phase)
        del item
        rows.append(metrics)
        if spectrum:
            report("spacing", epoch=epoch, index=index, kpoint=cfg.kpoint,
                   occupied=cfg.occupied, **spectrum)
    summary = _mean(rows)
    report("validation", epoch=epoch, structures=len(rows), **summary)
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


def _epoch_order(data, cfg, epoch):
    """Return dataset indices and optional k-point draws in visit order."""
    rng = torch.Generator().manual_seed(cfg.seed + epoch)
    positions = torch.randperm(len(data.train_idx), generator=rng).tolist()
    order = [data.train_idx[i] for i in positions]
    # One independent uniform draw per visit, after generating the same
    # permutation as the fixed-k run. Validation always uses cfg.kpoint.
    choices = None
    if cfg.train_kpoints is not None and any(cfg.weights.values()):
        choices = torch.randint(len(cfg.train_kpoints), (len(order),), generator=rng).tolist()
    return order, choices


def train_epoch(model, data, cfg, optimizer, device, epoch, timer=None, *, report=_log):
    _check_training_execution(model)
    model.train()
    timer = timer or StageTimer(device)
    order, choices = _epoch_order(data, cfg, epoch)
    size = cfg.structures_per_step
    per_epoch = math.ceil(len(order) / size)
    rows = []
    for batch, start in enumerate(range(0, len(order), size)):
        step = (epoch - 1) * per_epoch + batch
        lr = learning_rate(cfg, step, cfg.epochs * per_epoch)
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        group = order[start:start + size]
        for offset, index in enumerate(group):
            with timer.measure("train.prepare"):
                item = data.prepare(index, device)
            point = None if choices is None else cfg.train_kpoints[choices[start + offset]]
            loss, metrics, _ = objective(model, item, cfg, timer=timer, kpoint=point)
            with timer.measure("train.backward"):
                (loss / len(group)).backward()
            rows.append(metrics)
            del item, loss
        with timer.measure("train.optimizer"):
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
        if choices is not None:
            report("sample", epoch=epoch, step=step + 1, indices=group,
                   kpoint_indices=choices[start:start + len(group)])
        report("update", epoch=epoch, step=step + 1, lr=lr, grad_norm=norm.item(),
               structures=len(group), **_mean(rows[-len(group):]))
    report("training", epoch=epoch, structures=len(rows), **_mean(rows))


def _save(path, **state):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
    try:
        torch.save(state, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _save_epoch(path, *, meta, epoch, model, optimizer, origin, execution, calibration=None):
    """Write an ordinary run or one pilot arm with its original calibration."""
    state = dict(meta=meta, epoch=epoch, model=model.state_dict(),
                 optimizer=optimizer.state_dict(), origin=origin, execution=execution)
    if calibration is not None:
        state["calibration"] = calibration
    _save(path, **state)


def _config_dict(cfg):
    # Python callers can set cfg.model after construction. Convert before
    # asdict tries to reconstruct e3nn's tuple subclasses.
    cfg = copy(cfg)
    cfg.model = _model_config(cfg.model)
    config = asdict(cfg)
    if cfg.train_kpoints is None:
        del config["train_kpoints"]  # preserve the stage 3 checkpoint schema
    return config


def _data_and_meta(cfg):
    data = TrainingData(cfg.npz, cfg.split, radii=cfg.radii, moments=cfg.moments,
                        cutoff=cfg.cutoff, width=cfg.width)
    meta = dict(version=_FORMAT_VERSION, model_semantics=_MODEL_SEMANTICS,
                config=_config_dict(cfg), train=data.train_idx, val=data.val_idx,
                sources=data.source_signature(), basis=data.basis_def,
                radii=data.radii, exchange_mode="periodic")
    return data, meta


def _load(path, meta, *, initialize=False, migrate_v1=False):
    """Check the file independently of the caller's expected metadata."""
    if initialize and migrate_v1:
        raise ValueError("choose one of initialization or legacy migration")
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
        config = saved.get("config")
        if not isinstance(config, dict) or config.keys() != meta["config"].keys():
            raise ValueError("checkpoint configuration mismatch")
        # Check the original key set before constructing Config so defaults
        # cannot fill in missing fields. Normalize k points and hidden irreps.
        normalized = _config_dict(Config(**config))
        if initialize:
            # Only an ordinary fresh optimizer can change the loss weights.
            expected = dict(meta, config=dict(meta["config"], weights=normalized["weights"]))
        if dict(saved, config=normalized) != expected:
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


def _prepare_device(device, seed):
    if any(int(os.environ.get(key, "1")) != 1 for key in
           ("WORLD_SIZE", "SLURM_STEP_NUM_TASKS", "OMPI_COMM_WORLD_SIZE", "PMI_SIZE")):
        raise ValueError("run one process per experiment")
    device = torch.device(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    torch.manual_seed(seed)
    return device


def run(cfg, checkpoint, *, device="cpu", resume=False, evaluate=False, stop_after=None,
        init_from=None, migrate_v1_from=None, profile=False, grouped=False, orbital_maps=False,
        retain_activations=False, chunk_size=None):
    """Start, initialize from model weights, resume or evaluate a saved run."""
    path = Path(checkpoint)
    if sum((resume, evaluate, init_from is not None, migrate_v1_from is not None)) > 1:
        raise ValueError("choose one of resume, evaluate, init_from or migrate_v1_from")
    if path.exists() and not (resume or evaluate):
        raise FileExistsError(f"{path} already exists, use --resume or a fresh checkpoint path")
    first = 0 if migrate_v1_from is not None else 1
    if stop_after is not None and (type(stop_after) is not int or not first <= stop_after <= cfg.epochs):
        raise ValueError(f"stop_after must be between {first} and epochs")
    device = _prepare_device(device, cfg.seed)
    timer = StageTimer(device, enabled=profile)
    with timer.measure("setup.data"):
        data, meta = _data_and_meta(cfg)
    state = None
    if resume or evaluate or init_from is not None or migrate_v1_from is not None:
        with timer.measure("setup.load"):
            if migrate_v1_from is not None:
                state = _load(migrate_v1_from, meta, migrate_v1=True)
            else:
                state = _load(init_from if init_from is not None else path, meta,
                              initialize=init_from is not None)
    with timer.measure("setup.model"):
        model = make_model(data, cfg).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    epoch = 0
    origin = None
    calibration = None
    with timer.measure("setup.restore_or_fit"):
        if state is None:
            model[1].overlap_reference.fit(data.train_graphs)
        else:
            _restore_weights(model, state["model"])
            if migrate_v1_from is not None:
                origin = state["origin"]
            elif init_from is not None:
                origin = dict(checkpoint=str(init_from), epoch=state["epoch"])
            else:
                epoch = state["epoch"]
                origin = state.get("origin")
                if resume:
                    calibration = state.get("calibration")
                    optimizer.load_state_dict(state["optimizer"])
            del state
    with timer.measure("setup.execution"):
        execution = _training_execution(model, grouped=grouped, orbital_maps=orbital_maps,
                                        retain_activations=retain_activations, chunk_size=chunk_size)
    _log("setup", epoch=epoch, device=str(device), train=len(data.train_idx), val=len(data.val_idx),
         execution=execution,
         trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
         coefficient_ev=model[1].overlap_reference.coefficient, weights=cfg.weights, origin=origin)
    last = cfg.epochs if stop_after is None else stop_after
    if evaluate or epoch == 0 or epoch >= last:
        summary = validate(model, data, cfg, device, epoch, timer, phase="initial")
    if last == 0:  # Explicit migration without a parameter update.
        _save_epoch(path, meta=meta, epoch=0, model=model, optimizer=optimizer,
                    origin=origin, execution=execution)
    if not evaluate:
        for current in range(epoch + 1, last + 1):
            train_epoch(model, data, cfg, optimizer, device, current, timer)
            if current % cfg.validate_every == 0 or current == last:
                summary = validate(model, data, cfg, device, current, timer)
            with timer.measure("checkpoint"):
                _save_epoch(path, meta=meta, epoch=current, model=model, optimizer=optimizer,
                            origin=origin, execution=execution, calibration=calibration)
    if profile:
        _log("timing", stages=timer.summary())
    if device.type == "cuda":
        _log("memory", peak_cuda_mib=torch.cuda.max_memory_allocated(device) / 2**20)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--profile", action="store_true", help="report synchronized stage timings")
    parser.add_argument("--no-jit-opt", action="store_true", help="disable TorchScript runtime optimization")
    _execution_args(parser)
    parser.add_argument("--stop-after", type=int, help="absolute epoch (zero exports migrated weights only)")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--evaluate", action="store_true")
    mode.add_argument("--init-from", type=Path, help="start a new optimizer from this checkpoint")
    mode.add_argument("--migrate-v1-from", type=Path,
                      help="import legacy v1 weights and reference into a fresh run")
    args = parser.parse_args()
    config = Config(**yaml.safe_load(args.config.read_text(encoding="utf-8")))
    if args.profile or args.no_jit_opt:
        _log("runtime", profile=args.profile, no_jit_opt=args.no_jit_opt)
    with torch.jit.optimized_execution(False) if args.no_jit_opt else nullcontext():
        run(config, args.checkpoint, device=args.device, stop_after=args.stop_after,
            resume=args.resume, evaluate=args.evaluate, init_from=args.init_from,
            migrate_v1_from=args.migrate_v1_from, profile=args.profile, **_execution_options(args))


if __name__ == "__main__":
    main()
