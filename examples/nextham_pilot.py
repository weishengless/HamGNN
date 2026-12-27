# SPDX-License-Identifier: GPL-3.0-only
"""Compare matrix and fixed spin-edge supervision from a single matrix checkpoint."""
import argparse
from dataclasses import replace
from functools import partial
import math
from pathlib import Path

import torch
import yaml

from hamgnn.models.nextham.calibration import calibrate_edges
from hamgnn.models.nextham.comparison import loss_gradients
from . import nextham_train as train


def _matrix_config(source, epochs, lr):
    if any(source.weights.values()) or source.occupied is None:
        raise ValueError("pilot requires a matrix-only config with occupied set")
    if source.train_kpoints is not None:
        raise ValueError("pilot requires a fixed kpoint, omit train_kpoints")
    if type(lr) not in (float, int) or not 0 < lr < math.inf:
        raise ValueError("lr must be finite and positive")
    return replace(source, epochs=epochs, validate_every=1, lr=lr, lr_floor=lr,
                   warmup_steps=0, cosine=False, weights=dict(source.weights, edges=0.))


def _calibrate(model, data, cfg, device, target_ratio, max_weight):
    model.train()
    order, _ = train._epoch_order(data, cfg, 1)
    indices = order[:cfg.structures_per_step]
    probe = replace(cfg, weights=dict(cfg.weights, edges=1.))

    def gradients():
        for index in indices:
            item = data.prepare(index, device)
            h, matrix, terms, _, _ = train.loss_components(model, item, probe)
            snapshots = loss_gradients(model, matrix, terms["edges"])
            del item, h, matrix, terms
            yield snapshots
            del snapshots

    result = calibrate_edges(gradients(), target_ratio=target_ratio, max_weight=max_weight)
    return dict(result, indices=indices)


def _scores(summary, spectra):
    # Interval distance is zero when any allowed spin counts agree. Unlike
    # mismatch fraction, it distinguishes one misplaced occupation from ten.
    counts, margins = [], []
    for row in spectra.values():
        lo, hi = row["target_up"]
        a, b = row["prediction_up"]
        counts.append(max(0, lo - b, a - hi))
        if row["margin_mev"] is not None:
            margins.append(abs(row["margin_mev"] - row["target_mev"]))
    keys = ("mae_mev", "spacing_mae_mev", "spin_mismatch_fraction")
    return dict({k: summary[k] for k in keys}, up_count_mae=sum(counts) / len(counts),
                margin_mae_mev=math.fsum(margins) / len(margins) if margins else None)


def _pair(matrix, edges):
    """Match validation summaries and retain both spin ranges even at a tie."""
    (base, left), (candidate, right) = matrix, edges
    if left.keys() != right.keys() or not left:
        raise ValueError("expected matching nonempty validation indices")
    rows = []
    for index, a in left.items():
        b = right[index]
        if a["target_up"] != b["target_up"] or not math.isclose(
                a["target_mev"], b["target_mev"], abs_tol=1.e-6):
            raise ValueError(f"validation target changed at index {index}")
        keys = ("prediction_up", "prediction_mev", "margin_mev", "edge_rmse_mev")
        rows.append(dict(index=index, target_up=a["target_up"], target_mev=a["target_mev"],
                         matrix={k: a[k] for k in keys}, edges={k: b[k] for k in keys}))
    control = _scores(base, left)
    treatment = _scores(candidate, right)
    delta = {k: None if v is None else treatment[k] - v for k, v in control.items()}
    return dict(matrix=control, edges=treatment, delta=delta, by_index=rows,
                margin_structures=sum(r["margin_mev"] is not None for r in left.values()))


def _evaluate(model, data, cfg, device, epoch):
    spectra = {}

    def collect(event, **fields):
        if event == "spacing":
            spectra[fields["index"]] = fields

    # Apply the same matrix-only scoring rule to both arms. An ambiguous
    # validation filling still has a spacing but no unique signed margin.
    summary = train.validate(model, data, cfg, device, epoch, report=collect)
    return summary, spectra


def run_pilot(cfg, checkpoint, output_dir, *, device="cpu", epochs=2, lr=1.e-4,
              target_ratio=.05, max_weight=.003, **options):
    """Calibrate on the first update only, then train with a fixed coefficient."""
    control = _matrix_config(cfg, epochs, lr)
    out = Path(output_dir)
    if out.exists():
        raise FileExistsError(f"pilot needs a new output directory: {out}")
    device = train._prepare_device(device, cfg.seed)
    data, meta = train._data_and_meta(cfg)
    # Validate the entire original config, including schedule and weights,
    # before constructing either run. Never inherit the source optimizer.
    state = train._load(checkpoint, meta)
    origin = dict(checkpoint=str(checkpoint), epoch=state["epoch"])
    initial = state["model"]
    del state
    with torch.jit.optimized_execution(False):
        model = train.make_model(data, cfg).to(device)
        model.load_state_dict(initial)
        train.configure_execution(model, **options)
        execution = dict(options, chunk_size=model[0].blocks[0].edge_chunk_size)
        train._log("pilot", origin=origin, device=str(device), epochs=epochs, lr=lr,
                   train=len(data.train_idx), val=len(data.val_idx), kpoint=cfg.kpoint,
                   execution=execution, no_jit_opt=True, structures_per_step=cfg.structures_per_step)
        calibration = _calibrate(model, data, control, device, target_ratio, max_weight)
        train._log("calibration", **calibration)
        treatment = replace(control, weights=dict(control.weights, edges=calibration["edge_weight"]))
        out.mkdir(parents=True, exist_ok=False)
        history = {}
        for arm, config in (("matrix", control), ("edges", treatment)):
            arm_meta = dict(meta, config=train._config_dict(config))
            (out / (arm + ".yaml")).write_text(yaml.safe_dump(arm_meta["config"]), encoding="utf-8")
            model.load_state_dict(initial)
            model.zero_grad(set_to_none=True)
            torch.manual_seed(cfg.seed)
            optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=cfg.weight_decay)
            report = partial(train._log, arm=arm)
            for epoch in range(epochs + 1):
                if epoch:
                    train.train_epoch(model, data, config, optimizer, device, epoch, report=report)
                result = _evaluate(model, data, control, device, epoch)
                if arm == "matrix":
                    history[epoch] = result
                else:
                    train._log("paired", epoch=epoch, **_pair(history.pop(epoch), result))
                if epoch:
                    train._save(out / (arm + ".pt"), meta=arm_meta, epoch=epoch,
                                model=model.state_dict(), optimizer=optimizer.state_dict(),
                                origin=origin, execution=execution, calibration=calibration)
            del optimizer
    if device.type == "cuda":
        train._log("memory", peak_cuda_mib=torch.cuda.max_memory_allocated(device) / 2**20)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="original matrix YAML")
    parser.add_argument("--checkpoint", type=Path, required=True, help="matching source weights")
    parser.add_argument("--output-dir", type=Path, required=True, help="new directory for both runs")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=2, help="epochs per arm")
    parser.add_argument("--lr", type=float, default=1.e-4, help="constant fresh AdamW learning rate")
    parser.add_argument("--target-ratio", type=float, default=.05, help="initial gradient norm ratio")
    parser.add_argument("--max-weight", type=float, default=.003, help="upper bound on weights.edges")
    train._execution_args(parser)
    args = parser.parse_args()
    cfg = train.Config(**yaml.safe_load(args.config.read_text(encoding="utf-8")))
    run_pilot(cfg, args.checkpoint, args.output_dir, device=args.device, epochs=args.epochs,
              lr=args.lr, target_ratio=args.target_ratio, max_weight=args.max_weight,
              **train._execution_options(args))


if __name__ == "__main__":
    main()
