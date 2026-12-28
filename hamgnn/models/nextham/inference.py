# SPDX-License-Identifier: GPL-3.0-only
"""Independent single-structure inference from trusted example v2 checkpoints."""
from contextlib import contextmanager
import hashlib
import math

import torch

from ..continuous_collinear import continuous_collinear, prepare_graphs
from ..overlap_reference import _CONVENTION, _tensor, _working_unit
from .geometry import geometry_only
from .input_evidence import CheckedInputs, physical_h_digest
from .model_config import FORMAT_VERSION, MODEL_SEMANTICS, build_model, model_config
from .records import check_graph_identity


_REFERENCE = "1.overlap_reference._extra_state"


def _real(value):
    return type(value) in (int, float) and math.isfinite(value)


def _forward_config(meta):
    if (not isinstance(meta, dict) or type(meta.get("version")) is not int
            or meta["version"] != FORMAT_VERSION):
        raise ValueError("expected example checkpoint version 2, not legacy, SOC or bare weights")
    if meta.get("model_semantics") != MODEL_SEMANTICS or meta.get("exchange_mode") != "periodic":
        raise ValueError("incompatible model semantics or exchange mode")
    if meta.keys() - {"version", "model_semantics", "exchange_mode", "basis", "radii",
                      "config", "nao_max", "sources", "train", "val"}:
        raise ValueError("unknown v2 metadata fields")
    config = meta.get("config")
    required = {"cutoff", "width", "saturation", "coefficient_ev", "model", "seed"}
    if not isinstance(config, dict) or not required <= config.keys():
        raise ValueError("missing v2 forward configuration")
    training = {"npz", "split", "moments", "radii", "epochs", "structures_per_step", "lr",
                "weight_decay", "warmup_steps", "lr_floor", "cosine", "validate_every", "occupied",
                "kpoint", "train_kpoints", "conduction", "degeneracy_tol", "frontier", "weights"}
    if config.keys() - training - required:
        raise ValueError("unknown v2 configuration fields")
    # Do not resolve any dataset path, including for metadata validation.
    cfg = {k: config[k] for k in required}
    if (type(cfg["seed"]) is not int or cfg["seed"] < 0
            or any(not _real(cfg[k]) or cfg[k] <= 0 for k in ("width", "cutoff", "saturation"))
            or cfg["width"] > cfg["cutoff"]
            or (cfg["coefficient_ev"] is not None and not _real(cfg["coefficient_ev"]))):
        raise ValueError("invalid seed, width, cutoff, saturation or coefficient")
    options = cfg["model"]
    if not isinstance(options, dict):
        raise ValueError("invalid model configuration")
    limits = dict(num_layers=1, num_heads=1, lmax=0, num_radial=2, radial_hidden=2,
                  trace_hidden=1, trace_dim=2, edge_chunk_size=1)
    for key, value in options.items():
        if key == "irreps_hidden" or (key == "edge_chunk_size" and value is None):
            continue
        if (key not in limits or type(value) is not int or value < limits[key]
                or (key == "lmax" and value > 11)):
            raise ValueError(f"invalid model option {key}")
    cfg["model"] = model_config(options)
    basis, radii = meta.get("basis"), meta.get("radii")
    if (not isinstance(basis, dict) or not basis or not isinstance(radii, dict)
            or any(type(z) is not int or not 1 <= z <= 98 for z in (*basis, *radii))
            or basis.keys() != radii.keys()):
        raise ValueError("expected matching training basis and radii by atomic number")
    for z, slots in basis.items():
        if (not isinstance(slots, list) or not slots
                or any(type(i) is not int or i < 0 for i in slots)
                or slots != sorted(set(slots))):
            raise ValueError(f"invalid orbital slots for Z={z}")
        if not _real(radii[z]) or not 0 < radii[z] <= cfg["cutoff"] / 2:
            raise ValueError(f"invalid radius for Z={z}")
    if "nao_max" in meta and (type(meta["nao_max"]) is not int or meta["nao_max"] < 1):
        raise ValueError("invalid nao_max")
    return dict(cfg, basis_def=basis, radii=radii)


def _check_weights(weights, cfg):
    if not isinstance(weights, dict) or not isinstance(weights.get(_REFERENCE), dict):
        raise ValueError("missing model or overlap reference state")
    extra = weights[_REFERENCE]
    fixed = cfg["coefficient_ev"]
    c = extra.get("coefficient")
    orbitals = extra.get("orbitals")
    taper = extra.get("taper")
    if (extra.get("ready") is not True or not _real(c)
            or extra.get("mode") != ("fit" if fixed is None else "fixed")
            or (fixed is not None and c != fixed)
            or extra.get("convention") != _CONVENTION
            or extra.get("unit") != "eV" or extra.get("residual_unit") != "eV"
            or not isinstance(orbitals, dict)
            or any(type(z) is not int or not isinstance(slots, tuple)
                   or any(type(slot) is not int for slot in slots) for z, slots in orbitals.items())
            or not isinstance(taper, dict) or not _real(taper.get("width"))
            or not isinstance(taper.get("radii"), dict)
            or any(type(z) is not int or not _real(r) for z, r in taper["radii"].items())
            or any(orbitals.get(z) != tuple(v) for z, v in cfg["basis_def"].items())
            or taper != dict(width=cfg["width"], radii=cfg["radii"])):
        raise ValueError("checkpoint reference mismatch")
    anchor = weights.get("0.encoder.projection.weight")
    if not torch.is_tensor(anchor) or anchor.dtype not in (torch.float32, torch.float64):
        raise ValueError("missing or unsupported NextHAM encoder precision")
    for key, value in weights.items():
        if key == _REFERENCE:
            continue
        if (not torch.is_tensor(value) or value.dtype != anchor.dtype
                or value.layout != torch.strided or not torch.isfinite(value).all()):
            raise ValueError(f"invalid checkpoint tensor {key}")
    return anchor.dtype


@contextmanager
def _native_precision(device):
    # Preserve the caller's settings, including an enclosing autocast context.
    precision = torch.get_float32_matmul_precision()
    tf32 = torch.backends.cudnn.allow_tf32
    try:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cudnn.allow_tf32 = False
        with torch.autocast(device_type=device.type, enabled=False):
            yield
    finally:
        torch.backends.cudnn.allow_tf32 = tf32
        torch.set_float32_matmul_precision(precision)


class NextHAMPredictor:
    """Bind the padded width on first use. A subset of the trained species is valid."""

    def __init__(self, cfg, weights, dtype, device, digest, nao_max):
        self._saturation = cfg.pop("saturation")
        seed = cfg.pop("seed")
        self._cfg, self._weights, self._dtype = cfg, weights, dtype
        self._device = torch.device(device)
        if self._device.type not in ("cpu", "cuda"):
            raise ValueError("expected a CPU or CUDA device")
        self._model = None
        self._binding = {}
        self._width = nao_max
        self._checkpoint = dict(checkpoint_id=digest, seed_id=str(seed), initialization_seed=seed,
                                coefficient_ev=weights[_REFERENCE]["coefficient"],
                                model_semantics=MODEL_SEMANTICS, exchange_mode="periodic",
                                reference_mode=weights[_REFERENCE]["mode"],
                                cutoff_bohr=cfg["cutoff"], width_bohr=cfg["width"],
                                saturation=self._saturation)

    def _restore(self, width):
        # Rebuild nonpersistent e3nn transforms in the original precision.
        previous = torch.get_default_dtype()
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            try:
                torch.set_default_dtype(self._dtype)
                model = build_model(nao_max=width, **self._cfg)
            finally:
                torch.set_default_dtype(previous)
        expected = model.state_dict()
        saved = self._weights
        if saved.keys() != expected.keys():
            raise ValueError("checkpoint weight keys do not match the configured model")
        # In addition to trained elements, the head records all built-in slots.
        ref = expected[_REFERENCE]
        if ref["mode"] == "fit":
            ref.update(coefficient=saved[_REFERENCE]["coefficient"], ready=True)
        if ref != saved[_REFERENCE]:
            raise ValueError("checkpoint reference or padded basis mismatch")
        for name, value in expected.items():
            if name != _REFERENCE and (saved[name].shape != value.shape or saved[name].dtype != value.dtype):
                raise ValueError(f"incompatible checkpoint shape or dtype for {name}")
        model.load_state_dict(saved, strict=True)
        self._model = model.to(self._device).eval()
        self._width = width
        self._weights = None

    @property
    def provenance(self):
        """Report the live policy, ignoring benchmark requests stored on fallback."""
        if self._model is None:
            raise RuntimeError("predict a graph to bind the checkpoint layout first")
        chunk = self._native_chunk()
        execution = dict(grouped=False, orbital_maps=False, chunk_size=chunk, retain_activations=False,
                         amp=False, tf32=False, device=str(self._device), dtype=str(self._dtype))
        return dict(self._checkpoint, **self._binding, model_id=f"nextham{len(self._model[0].blocks)}",
                    execution=execution)

    def _native_chunk(self):
        rep, head = self._model
        chunk = self._cfg["model"].get("edge_chunk_size")
        if (getattr(head, "_orbital_maps", None) is not None
                or any(b.grouped or b.edge_chunk_size != chunk or not b.recompute
                       for b in rep.blocks)):
            raise ValueError("expected native execution")
        return chunk

    @torch.inference_mode(False)
    @torch.no_grad()
    def predict(self, graph, *, signed_moments, frame=None, inputs=None):
        """Return physical H [N+E,2,nao_max²] on the selected device in graph units."""
        self._binding = {}
        check_graph_identity(graph, frame)
        if inputs is not None:
            if not isinstance(inputs, CheckedInputs) or frame is None:
                raise ValueError("verified prediction requires input evidence and a frame")
            proof = inputs.verify(frame, graph, signed_moments)
        unit = _working_unit(graph)
        data = geometry_only(graph)
        width = data.reference_orbitals.size(1)
        if self._width is not None and self._width != width:
            raise ValueError("incompatible padded orbital width (nao_max)")
        for z, mask in zip(data.z.tolist(), data.reference_orbitals):
            if z not in self._cfg["basis_def"]:
                raise ValueError(f"unknown element Z={z} for this checkpoint")
            if mask.nonzero().flatten().tolist() != self._cfg["basis_def"][z]:
                raise ValueError(f"orbital slots disagree with training basis for Z={z}")
        radii = [self._cfg["radii"][z] for z in data.z.tolist()]
        data.reference_unit = unit
        data.h0_independent = graph.h0_independent
        for name in ("Hon0", "Hoff0", "Sgon", "Sgoff"):
            data[name] = _tensor(graph, name).detach()
        moments = torch.as_tensor(signed_moments)
        if (moments.shape != data.z.shape or moments.is_complex() or moments.dtype == torch.bool
                or not torch.isfinite(moments.float()).all()):
            raise ValueError("expected one finite real signed initial moment per atom")
        with _native_precision(self._device):
            data.to(self._device)
            rows = torch.arange(data.edge_index.size(1), device=self._device)
            radii = torch.tensor(radii, dtype=torch.float64, device=self._device)
            graphs = prepare_graphs(data, rows, radii, self._cfg["cutoff"], self._cfg["width"],
                                    single_graph=True)
            if self._model is None:
                self._restore(width)
            self._native_chunk()
            h = continuous_collinear(*self._model, graphs, moments.float().to(self._device),
                                     saturation=self._saturation, exchange_mode="periodic")
        if not torch.isfinite(h).all():
            raise FloatingPointError("nonfinite physical Hamiltonian")
        if inputs is not None:
            self._binding = dict(input_evidence=proof, h_sha256=physical_h_digest(h, unit))
        return h


def load_nextham_checkpoint(path, device="cpu"):
    """Read a trusted v2 file on CPU without constructing training data or an optimizer."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
        stream.seek(0)
        state = torch.load(stream, map_location="cpu", weights_only=True)
    meta = state.get("meta") if isinstance(state, dict) else None
    cfg = _forward_config(meta)
    if state.keys() - {"meta", "model", "execution", "origin", "optimizer", "epoch", "calibration"}:
        raise ValueError("unknown v2 state fields")
    weights = state.get("model")
    dtype = _check_weights(weights, cfg)
    actual = state.get("execution")
    if actual is not None and (not isinstance(actual, dict)
                               or actual.get("chunk_size") != cfg["model"].get("edge_chunk_size")
                               or actual.get("orbital_maps") is not False
                               or actual.get("grouped") is not False):
        raise ValueError("checkpoint execution disagrees with native policy")
    return NextHAMPredictor(cfg, weights, dtype, device, digest.hexdigest(), meta.get("nao_max"))
