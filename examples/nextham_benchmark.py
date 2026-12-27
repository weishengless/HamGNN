# SPDX-License-Identifier: GPL-3.0-only
"""Compare two execution policies on one training structure without writing weights."""
import argparse
from contextlib import contextmanager
from copy import deepcopy
import math
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
import yaml

from hamgnn.models.nextham.comparison import (
    compare_gradients, compare_updates, gradient_alignment, gradient_snapshot, parameter_snapshot,
    update_norm,
)
from hamgnn.models.overlap_reference import HARTREE_TO_EV
from .nextham_train import (
    Config, _data_and_meta, _execution_args, _execution_options, _load, _log, _prepare_device,
    _resolve_execution, _restore_weights, configure_execution, learning_rate, loss_components,
    make_model, total_loss,
)


# Same engineering tolerances as the earlier native vs local C200 comparison.
LIMITS = dict(h_max_ha=5e-5, loss_relative=1e-4, gradient_relative=1e-3, update_relative=.005)


def _step(model, item, cfg, *, capture=False):
    """Return pre-clipping diagnostics only on the untimed correctness pass."""
    model.zero_grad(set_to_none=True)
    h, matrix, terms, _, _ = loss_components(model, item, cfg)
    loss = total_loss(matrix, terms, cfg)
    loss.backward()
    if capture:
        snapshot = dict(h=h.detach().cpu(), loss=loss.item(), gradients=gradient_snapshot(model))
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    if capture:
        if not 0 < norm.item() < math.inf:
            raise ValueError("benchmark needs a nonzero gradient")
        return dict(snapshot, norm=norm.item())


def _trial(model, item, cfg, lr, initial):
    """One throwaway AdamW update, then restore the exact starting parameters."""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg.weight_decay)
    try:
        result = _step(model, item, cfg, capture=True)
        optimizer.step()
        result["after"] = parameter_snapshot(model)
        return result
    finally:
        with torch.no_grad():
            for name, p in model.named_parameters():
                if p.requires_grad:
                    p.copy_(initial[name])
        model.zero_grad(set_to_none=True)


def _measure_pair(model, item, cfg, repeats, options):
    """Alternate native and candidate steps. Exclude switching and snapshots."""
    device = item.target.device

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    results = [dict(seconds=[], peak_cuda_mib=None, peaks_cuda_mib=[]) for _ in range(2)]
    pair = tuple(zip(results, ({}, options)))
    for i in range(repeats):
        for result, settings in (pair if i % 2 == 0 else reversed(pair)):
            configure_execution(model, **settings)
            sync()
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            start = perf_counter()
            _step(model, item, cfg)
            sync()
            result["seconds"].append(perf_counter() - start)
            if device.type == "cuda":
                peak = torch.cuda.max_memory_allocated(device) / 2**20
                result["peaks_cuda_mib"].append(peak)
                result["peak_cuda_mib"] = max(result["peak_cuda_mib"] or 0., peak)
            model.zero_grad(set_to_none=True)
    for result in results:
        result["median_seconds"] = median(result["seconds"])
    return results


def _compare(initial, native, candidate, unit):
    grads = compare_gradients(native["gradients"], candidate["gradients"])
    if not 0 < native["loss"] < math.inf:
        raise ValueError("relative loss comparison requires positive native loss")
    delta = (candidate["h"] - native["h"]).abs().max().item()
    errors = dict(
        h_max_ha=delta / HARTREE_TO_EV if unit == "eV" else delta,
        loss_relative=abs(candidate["loss"] - native["loss"]) / native["loss"],
        gradient_relative=max(grads.values()),
        update_relative=compare_updates(initial, native["after"], candidate["after"]),
    )
    passed = all(math.isfinite(value) and value <= LIMITS[key] for key, value in errors.items())
    return dict(passed=passed, errors=errors, gradient_by_module=grads, limits=LIMITS)


def _alignment(model, item, cfg):
    """Compare unclipped matrix and weighted spectral gradients at fixed weights."""
    model.zero_grad(set_to_none=True)
    _, matrix, terms, _, _ = loss_components(model, item, cfg)
    auxiliary = sum(cfg.weights.get(k, 0.) * v for k, v in terms.items())
    auxiliary.backward(retain_graph=True)
    gradient = gradient_snapshot(model)
    model.zero_grad(set_to_none=True)
    matrix.backward()
    result = gradient_alignment(gradient_snapshot(model), gradient)
    model.zero_grad(set_to_none=True)
    return dict(result, matrix_ev2=matrix.item(), auxiliary_ev2=auxiliary.item())


def _schedule(policy, rows):
    """Describe the actual row boundaries and backward work for this graph."""
    size = policy["chunk_size"]
    width = min(rows, size or rows)
    return dict(rows_per_chunk=width, chunks=math.ceil(rows / width),
                replay=size is not None and not policy["retain_activations"],
                grouped=policy["grouped"], orbital_maps=policy["orbital_maps"])


@contextmanager
def _benchmark_runtime(device, seed):
    # Model construction and throwaway trials must not advance the caller's RNG.
    matmul, cudnn = torch.backends.cuda.matmul, torch.backends.cudnn
    previous = matmul.allow_tf32, cudnn.allow_tf32
    with torch.random.fork_rng(), torch.jit.optimized_execution(False):
        try:
            yield _prepare_device(device, seed)
        finally:
            matmul.allow_tf32, cudnn.allow_tf32 = previous


@contextmanager
def _trial_model(model, weights):
    """Restore the model template, including runtime choices and existing gradients."""
    previous = deepcopy(model.state_dict())
    training = model.training
    gradients = [p.grad for p in model.parameters()]
    block = model[0].blocks[0]
    policy = dict(grouped=block.grouped, orbital_maps=hasattr(model[1], "_orbital_maps"),
                  retain_activations=not block.recompute, chunk_size=block.edge_chunk_size)
    try:
        _restore_weights(model, weights)
        configure_execution(model)
        yield model.train()
    finally:
        configure_execution(model, **policy)
        model.load_state_dict(previous, strict=True)
        model.train(training)
        for parameter, grad in zip(model.parameters(), gradients):
            parameter.grad = grad


def benchmark(cfg, checkpoint, *, device="cpu", index=None, repeats=3, alignment=False, **options):
    """Validate both policies, then alternate timed steps from identical weights."""
    if type(repeats) is not int or repeats < 1:
        raise ValueError("repeats must be a positive integer")
    if alignment and not any(cfg.weights.values()):
        raise ValueError("alignment requires at least one nonzero spectral weight")
    configured = cfg.model.get("edge_chunk_size")
    default = _resolve_execution(configured)
    requested = _resolve_execution(configured, **options)
    if requested == default:
        raise ValueError("same effective execution policy, no candidate to time")
    with _benchmark_runtime(device, cfg.seed) as device:
        data, meta = _data_and_meta(cfg)
        if index is None:
            index = data.train_idx[0]
        if type(index) is not int or index not in data.train_idx:
            raise ValueError("benchmark index must belong to train_idx")
        state = _load(checkpoint, meta, initialize=True)
        item = data.prepare(index, device)
        rows = item.graphs.environment.edge_index.size(1) + len(item.moments)
        baseline, candidate = _schedule(default, rows), _schedule(requested, rows)
        if baseline == candidate:
            raise ValueError("same effective execution policy on this graph, no candidate to time")
        steps = cfg.epochs * math.ceil(len(data.train_idx) / cfg.structures_per_step)
        lr = learning_rate(cfg, 0, steps)
        if not 0 < lr < math.inf:
            raise ValueError("benchmark needs a finite positive first learning rate")
        with _trial_model(make_model(data, cfg).to(device), state["model"]) as model:
            _log("benchmark", index=index, device=str(device), epoch=state["epoch"], lr=lr,
                 atoms=len(item.moments), active_entries=item.active_entries, unit=item.unit,
                 weights=cfg.weights, kpoint=cfg.kpoint, no_jit_opt=True, candidate=requested,
                 native_chunk_size=configured, attention_rows=rows,
                 native_schedule=baseline, candidate_schedule=candidate)
            del state
            _compare_and_time(model, item, cfg, lr, requested, repeats, alignment)


def _compare_and_time(model, item, cfg, lr, options, repeats, alignment):
    initial = parameter_snapshot(model)
    native = _trial(model, item, cfg, lr, initial)
    configure_execution(model, **options)
    candidate = _trial(model, item, cfg, lr, initial)
    step = update_norm(initial, native["after"])
    if not 0 < step < math.inf:
        raise ValueError("benchmark needs a finite nonzero native update")
    parity = _compare(initial, native, candidate, item.unit)
    _log("parity", native_update_norm=step, **parity)
    if not parity["passed"]:
        raise RuntimeError("candidate failed numerical comparison, see parity event")
    if repeats < 3:
        _log("diagnostic", timed=False, reason="timing requires at least three paired repetitions")
    else:
        ref, timed = _measure_pair(model, item, cfg, repeats, options)
        _log("native", loss_ev2=native["loss"], preclip_norm=native["norm"], **ref)
        _log("candidate", loss_ev2=candidate["loss"], preclip_norm=candidate["norm"],
             native_over_candidate=ref["median_seconds"] / timed["median_seconds"], **timed)
    if alignment:
        configure_execution(model, **options)
        _log("alignment", **_alignment(model, item, cfg))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--index", type=int, help="training index, defaults to first training row")
    parser.add_argument("--repeats", type=int, default=3,
                        help="paired repetitions (one or two check parity without timing)")
    parser.add_argument("--alignment", action="store_true", help="compare matrix and spectral gradients")
    _execution_args(parser)
    args = parser.parse_args()
    cfg = Config(**yaml.safe_load(args.config.read_text(encoding="utf-8")))
    benchmark(cfg, args.checkpoint, device=args.device, index=args.index,
              repeats=args.repeats, alignment=args.alignment, **_execution_options(args))


if __name__ == "__main__":
    main()
