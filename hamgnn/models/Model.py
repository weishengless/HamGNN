# Copyright (c) 2021-2026 HamGNN Team
# SPDX-License-Identifier: GPL-3.0-only

"""PyTorch Lightning training module wiring representation and output networks.

Defines :class:`Model` with optimizers, losses, metrics, and distributed training hooks.
"""

import json
import os
import stat
from contextlib import contextmanager, nullcontext
from pathlib import Path
from tempfile import NamedTemporaryFile
import numpy as np
import pandas as pd
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import BatchSampler, DistributedSampler
from torch.nn import functional as F
import lightning.pytorch as pl
from typing import List, Dict, Union, Callable, Optional, Any

from ..utils.losses import RMSELoss, validate_reference_objectives
from ..utils.visualization import scatter_plot


@contextmanager
def _atomic_output(path):
    """Replace the destination entry itself, even if it is a link."""
    stream = NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with stream:
            yield stream
        os.replace(stream.name, path)
    finally:
        Path(stream.name).unlink(missing_ok=True)


def _file_identity(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if stat.S_ISREG(info.st_mode):
        return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]
    return None


def _refresh_reference_exports(directory, written, reference):
    """Retire only unchanged arrays owned by the last reference export."""
    manifest = directory / ".hamgnn-reference-exports.json"
    previous = {}
    if _file_identity(manifest) is not None:
        try:
            record = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            record = None
        if isinstance(record, dict) and isinstance(record.get("arrays"), dict):
            previous = record["arrays"]
            if not reference:
                # A legacy export ends the reference run's ownership.
                manifest.unlink(missing_ok=True)
    if not reference:
        return

    # Never interpret arbitrary paths from a manifest as deletion candidates.
    managed = {
        f"{prefix}_{name}.npy"
        for prefix in ("prediction", "target")
        for name in ("hamiltonian", "band_energy", "band_gap")
    }
    managed.update(("prediction_band_offsets.npy", "prediction_k_vecs.npy"))
    current = {name: _file_identity(directory / name) for name in managed & written}
    with _atomic_output(manifest) as stream:
        stream.write(json.dumps({"arrays": current}).encode("utf-8"))
    for name in managed.intersection(previous) - written:
        path = directory / name
        identity = _file_identity(path)
        if identity is not None and identity == previous[name]:
            path.unlink(missing_ok=True)


def _in_objective_unit(value, field, scale):
    """Convert only energies, leaving graph-unit tensors and exports untouched."""
    if scale != 1. and field.lower() in ("hamiltonian", "band_energy", "band_gap",
                                         "band_energy_up", "band_energy_down"):
        return value * scale
    return value


class Model(pl.LightningModule):
    """
    A PyTorch Lightning module for scientific machine learning models.
    
    This class implements a modular architecture with representation and output components,
    handles training, validation, and testing with customizable losses and metrics, and
    supports gradient-based computations.
    
    Parameters
    ----------
    representation : nn.Module
        Neural network module that computes feature representations from input data
    output : nn.Module
        Neural network module that transforms representations into predictions
    losses : List[Dict]
        List of dictionaries defining loss functions, their targets, predictions, and weights
    validation_metrics : List[Dict]
        List of dictionaries defining metrics to track during validation
    lr : float, default=1e-3
        Initial learning rate for optimizer
    lr_decay : float, default=0.1
        Factor by which learning rate is reduced on plateau
    lr_patience : int, default=100
        Number of epochs with no improvement after which learning rate is reduced
    lr_monitor : str, default="training/total_loss"
        Metric to monitor for learning rate scheduling
    epsilon : float, default=1e-8
        Small constant for numerical stability in optimizer
    beta1 : float, default=0.99
        Exponential decay rate for first moment estimates in Adam optimizer
    beta2 : float, default=0.999
        Exponential decay rate for second moment estimates in Adam optimizer
    amsgrad : bool, default=True
        Whether to use AMSGrad variant of Adam optimizer
    max_points_to_scatter : int, default=100000
        Maximum number of points to include in scatter plots
    post_processing : callable, optional
        Function for calculating additional physical quantities that may require gradient backpropagation
    """

    def __init__(
            self,
            representation: nn.Module,
            output: nn.Module,
            losses: List[Dict],
            validation_metrics: List[Dict],
            lr: float = 1e-3,
            lr_decay: float = 0.1,
            lr_patience: int = 100,
            lr_monitor: str = "training/total_loss",
            epsilon: float = 1e-8,
            beta1: float = 0.99,
            beta2: float = 0.999,
            amsgrad: bool = True,
            max_points_to_scatter: int = 100000,
            post_processing: Optional[Callable] = None,
            use_muon: bool = False,
            muon_lr: float = 0.02,
            use_spectral_hybrid: bool = False,
            spectral_lr: float = 0.02,
            spectral_rank: int = 32,
            spectral_period: int = 4,
            spectral_metric: bool = False
    ):
        super().__init__()
        self.representation = representation
        self.output_module = output
        if getattr(output, "overlap_reference", None) is not None:
            validate_reference_objectives(losses, validation_metrics)
        self.losses = losses
        self.metrics = validation_metrics
        
        # Optimizer parameters
        self.lr = lr
        self.lr_decay = lr_decay
        self.lr_patience = lr_patience
        self.lr_monitor = lr_monitor
        self.epsilon = epsilon
        self.beta1 = beta1
        self.beta2 = beta2
        self.amsgrad = amsgrad
        self.use_muon = use_muon
        self.muon_lr = muon_lr
        self.use_spectral_hybrid = use_spectral_hybrid
        self.spectral_lr = spectral_lr
        self.spectral_rank = spectral_rank
        self.spectral_period = spectral_period
        self.spectral_metric = spectral_metric
        
        # Visualization parameters
        self.max_points_to_scatter = max_points_to_scatter
        
        # Post-processing for gradient-dependent physical quantities
        self.post_processing = post_processing
        
        # Track if derivatives are required
        self.requires_derivatives = self.output_module.derivative
        self.validation_step_outputs = []
        self.test_step_outputs = []

    def on_fit_start(self) -> None:
        """Fit on the complete training subset before sanity checks or updates."""
        reference = getattr(self.output_module, "overlap_reference", None)
        if reference is None:
            return
        module = self.trainer.datamodule
        source = (module.reference_train_data() if hasattr(module, "reference_train_data")
                  else nullcontext(getattr(module, "train_data", None)))
        with source as train:
            # Strategies that restore later must use the saved scalar too.
            if reference.ready or self.trainer.ckpt_path:
                return
            if train is None:
                raise ValueError("overlap_reference fit requires datamodule.train_data")
            reference.fit(train, device=self.device)

    def on_load_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        """Preserve top-level epoch counters from pre-1.6 checkpoints."""
        if "legacy_pytorch-lightning_version" not in checkpoint:
            return

        fit_loop = checkpoint.get("loops", {}).get("fit_loop")
        if fit_loop is None:
            return

        if "epoch" in checkpoint:
            fit_loop["epoch_progress"]["current"]["processed"] = checkpoint["epoch"]
        if "global_step" in checkpoint:
            fit_loop["epoch_loop.state_dict"]["_batches_that_stepped"] = checkpoint[
                "global_step"
            ]

    def _use_sync_dist(self) -> bool:
        """Return whether distributed metric synchronization is active."""
        return dist.is_available() and dist.is_initialized()

    def _is_global_zero(self) -> bool:
        """Return whether the current process is the global rank zero process."""
        return getattr(self.trainer, 'is_global_zero', True)

    def _gather_step_outputs(self, step_outputs: List[Dict]) -> List[Dict]:
        """Gather validation/test outputs from all distributed ranks."""
        if not self._use_sync_dist():
            return step_outputs

        gathered_outputs = [None for _ in range(dist.get_world_size())]
        dist.all_gather_object(gathered_outputs, step_outputs)

        merged_outputs = []
        for rank_outputs in gathered_outputs:
            if rank_outputs is not None:
                merged_outputs.extend(rank_outputs)

        return merged_outputs

    @staticmethod
    def _criterion_inputs(batch, predictions, spec):
        """Use only physical entries for losses, metrics and labelled exports."""
        def select(source, name):
            name = name.lower()
            if name == "band_gap" and "band_gap_valid" in source and not source["band_gap_valid"].all():
                raise ValueError("band_gap requires an occupied and an empty band for every structure")
            value = source[name]
            if name == "wavefunction" and "band_counts" in predictions and value.ndim == 4:
                # [all spin-up crystals, all spin-down crystals] x k x band x orbital
                bands = predictions["band_counts"].repeat(2)
                orbitals = predictions["orbital_counts"].repeat(2)
                active_bands = torch.arange(value.size(2), device=value.device) < bands[:, None]
                active_orbitals = torch.arange(value.size(3), device=value.device) < orbitals[:, None]
                mask = active_bands[:, None, :, None] & active_orbitals[:, None, None, :]
                return value.masked_select(mask)
            return value

        pred = select(predictions, spec["prediction"])
        return (pred, select(batch, spec["target"])) if "target" in spec else (pred,)

    def _export_fields(self, spec):
        """Match reference filenames and plot keys to the physical output names."""
        pred, target = spec["prediction"], spec["target"]
        if getattr(self.output_module, "overlap_reference", None) is not None:
            return pred.lower(), target.lower()
        return pred, target

    def _labelled_arrays(self, batch, predictions):
        outputs, targets = {}, {}
        for spec in self.losses:
            if "target" in spec:
                pred, target = self._criterion_inputs(batch, predictions, spec)
                pred_key, target_key = self._export_fields(spec)
                outputs[pred_key] = pred.detach().cpu().numpy()
                targets[target_key] = target.detach().cpu().numpy()
        return outputs, targets

    def _criterion_value(self, batch, predictions, spec, *, loss):
        """Use the same valid-entry denominator for reference losses and metrics."""
        fn = spec["metric"]
        field = spec["prediction"].lower()
        inputs = self._criterion_inputs(batch, predictions, spec)
        # Also guard custom loops that replace the configured objective after setup.
        reference = getattr(self.output_module, "overlap_reference", None)
        if reference is not None:
            if any(torch.is_tensor(x) and x.is_complex() for x in inputs):
                validate_reference_objectives([spec])
            # Convert both operands before nonlinear reductions such as MSE.
            scale = reference.objective_scale(reference.objective_input_unit(batch))
            inputs = tuple(_in_objective_unit(x, spec[key], scale)
                           for x, key in zip(inputs, ("prediction", "target")))
            if field == "hamiltonian" and len(inputs) == 2:
                # MSE backward requires matching dtypes even with FP64 labels.
                pred, target = inputs
                inputs = pred, target.to(dtype=pred.dtype)
        value = fn(*inputs)
        if "target" not in spec:
            return value
        if reference is None:
            # Preserve the original loss-only sparsity correction for legacy heads.
            if loss and field in ("hamiltonian", "hamiltonian_real", "hamiltonian_imag"):
                value = value * predictions.get("sparsity_ratio", 1.)
            return value
        if field != "hamiltonian":
            return value

        # The head zeros inactive rows/columns of both tensors before reduction.
        # Count valid sites and directed pairs without allocating a dense mask.
        rms = isinstance(fn, RMSELoss)
        if not rms and not (isinstance(fn, (nn.L1Loss, nn.MSELoss)) and fn.reduction == "mean"):
            return value
        if "reference_orbitals" in batch and "edge_index" in batch:
            n = batch["reference_orbitals"].sum(dim=1)
            src, dst = batch["edge_index"]
            active = n.square().sum() + (n[src] * n[dst]).sum()
            # Each block contains the same active orbitals for both spin channels.
            # Counts can exceed the FP16 range even for modest supercells.
            ratio = inputs[0].numel() / (active * inputs[0].size(1))
        else:
            ratio = predictions.get("sparsity_ratio", 1.)
        return value * (ratio ** 0.5 if rms else ratio)

    def _criterion_key(self, mode, kind, spec):
        fn = spec["metric"]
        name = getattr(fn, "name", type(fn).__name__.split(".")[-1])
        if getattr(self.output_module, "overlap_reference", None) is not None:
            mode = f"{mode}/{kind}"
        return f"{mode}/{name}_{spec['prediction']}"

    def _epoch_metric(self, name, value, row_metrics):
        """Defer indexed evaluation logs until sampler padding has been removed."""
        if row_metrics is None:
            reference_test = name.startswith("test/") and getattr(self.output_module, "overlap_reference", None) is not None
            self.log(name, value, on_step=False, on_epoch=True, sync_dist=self._use_sync_dist(),
                     batch_size=1 if reference_test else None)
        else:
            row_metrics.append((name, float(value.detach()) if torch.is_tensor(value) else value))

    def calculate_loss(self, batch: Dict[str, torch.Tensor], 
                       predictions: Dict[str, torch.Tensor], 
                       mode: str, *, row_metrics=None) -> torch.Tensor:
        """
        Calculate the total loss by summing weighted individual loss components.
        
        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            Dictionary containing input data and target values
        predictions : Dict[str, torch.Tensor]
            Dictionary containing model predictions
        mode : str
            Current mode ('training', 'validation', or 'test')
            
        Returns
        -------
        torch.Tensor
            Total weighted loss
        """
        total_loss = torch.tensor(0.0, device=self.device)
        
        for loss_dict in self.losses:
            component_loss = self._criterion_value(batch, predictions, loss_dict, loss=True)
            total_loss += loss_dict["loss_weight"] * component_loss
            self._epoch_metric(self._criterion_key(mode, "loss", loss_dict), component_loss, row_metrics)

        return total_loss

    def training_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        """
        Perform a single training step.
        
        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            Dictionary containing training data
        batch_idx : int
            Index of the current batch
            
        Returns
        -------
        torch.Tensor
            Training loss for this step
        """
        self._enable_position_gradients(batch)
        predictions = self(batch)
        loss = self.calculate_loss(batch, predictions, 'training')
        self.log(
            "training/total_loss",
            loss,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
            sync_dist=self._use_sync_dist(),
        )
        return loss

    def _validation_row(self, batch, batch_idx):
        """Identify repeated reference crystals without guessing a custom sampler's order."""
        if getattr(self.output_module, "overlap_reference", None) is None:
            return None
        if hasattr(batch, "hamgnn_export_row"):
            return int(batch.hamgnn_export_row.item())

        # Trainer.validate may receive a standalone loader instead of our data module.
        loader = getattr(self.trainer, "val_dataloaders", None)
        single = getattr(loader, "batch_size", None) == 1
        world = getattr(self.trainer, "world_size", 1)
        if world == 1:
            return batch_idx if single else None
        sampler = getattr(loader, "sampler", None)
        if (type(sampler) is DistributedSampler and sampler.num_replicas == world
                and type(loader.batch_sampler) is BatchSampler and getattr(loader, "in_order", True)):
            # DistributedSampler pads by cycling the start of its global index
            # list, then takes strided shards. This also holds after shuffling.
            if single:
                return (batch_idx * world + sampler.rank) % len(sampler.dataset)
            if sampler.total_size <= len(sampler.dataset):
                return None
        raise ValueError("distributed reference validation requires graph_data_module "
                         "or a standard DistributedSampler with batch_size=1")

    def validation_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> Dict:
        """
        Perform a single validation step.
        
        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            Dictionary containing validation data
        batch_idx : int
            Index of the current batch
            
        Returns
        -------
        Dict
            Dictionary containing predictions and targets for logging
        """
        # Enable gradients if required for derivatives
        torch.set_grad_enabled(self.requires_derivatives)
        
        row = self._validation_row(batch, batch_idx)
        self._enable_position_gradients(batch)
        predictions = self(batch)
        
        row_metrics = [] if row is not None else None
        val_loss = self.calculate_loss(batch, predictions, "validation", row_metrics=row_metrics)
        # Both the checkpoint monitor and its filename use the same loss.
        for name in ("validation/total_loss", "validation_total_loss"):
            self._epoch_metric(name, val_loss, row_metrics)
        self.log_metrics(batch, predictions, "validation", row_metrics=row_metrics)

        outputs_pred, outputs_target = self._labelled_arrays(batch, predictions)
        step_output = {"pred": outputs_pred, "target": outputs_target}
        self._record_energy_unit(batch, step_output)
        if row is not None:
            step_output.update(row=row, local_step=batch_idx, metrics=row_metrics)
        self.validation_step_outputs.append(step_output)
        return step_output

    def on_validation_epoch_start(self) -> None:
        self.validation_step_outputs.clear()

    def on_validation_epoch_end(self) -> None:
        try:
            gathered = self._gather_evaluation_outputs(self.validation_step_outputs)
            if (
                not self.trainer.sanity_checking
                and self._is_global_zero()
                and gathered
            ):
                self._plot_prediction_vs_target(gathered, mode='validation')
        finally:
            self.validation_step_outputs.clear()

    def test_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> Dict:
        """
        Perform a single test step.
        
        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            Dictionary containing test data
        batch_idx : int
            Index of the current batch
            
        Returns
        -------
        Dict
            Dictionary containing predictions, targets, and processed values
        """
        # Enable gradients if required for derivatives
        torch.set_grad_enabled(self.requires_derivatives)
        
        self._enable_position_gradients(batch)
        
        processed_values = None
        if self.post_processing is not None:
            predictions = self.post_processing(batch)
            post_processing_name = type(self.post_processing).__name__.split(".")[-1].lower()
            
            if post_processing_name == 'epc_output':
                processed_values = {'epc_mat': predictions['epc_mat'].detach().cpu().numpy()}
            else:
                raise NotImplementedError(f"Post-processing type {post_processing_name} not implemented")
        else:
            predictions = self(batch)
        
        reference = getattr(self.output_module, "overlap_reference", None)
        if reference is not None and "Hon" not in batch:
            outputs_pred, outputs_target, row_metrics = {}, None, None
            bands_enabled = getattr(self.output_module, "calculate_band_energy", True)
            # Select the same physical entries as labelled exports, including
            # the validity check for an explicitly requested band gap.
            for spec in self.losses or ():
                if "target" in spec:
                    name, _ = self._export_fields(spec)
                    # Geometry-only inference may disable bands while reusing
                    # the loss list from spectral training.
                    if not bands_enabled and name in ("band_energy", "band_gap"):
                        continue
                    pred, = self._criterion_inputs(batch, predictions, {"prediction": name})
                    outputs_pred[name] = pred.detach().cpu().numpy()
        else:
            row_metrics = [] if hasattr(batch, "hamgnn_export_row") else None
            test_loss = self.calculate_loss(batch, predictions, 'test', row_metrics=row_metrics)
            self._epoch_metric("test/total_loss", test_loss, row_metrics)
            self.log_metrics(batch, predictions, "test", row_metrics=row_metrics)
            outputs_pred, outputs_target = self._labelled_arrays(batch, predictions)

        # Physical reference predictions are test products even when they
        # have no corresponding loss. Targets and plots remain loss-driven.
        if reference is not None:
            for name in ("hamiltonian", "band_energy"):
                if name not in outputs_pred and predictions.get(name) is not None:
                    outputs_pred[name] = predictions[name].detach().cpu().numpy()

        step_output = {
            'pred': outputs_pred,
            'target': outputs_target,
            'processed_values': processed_values
        }
        if row_metrics is not None:
            step_output["metrics"] = row_metrics
        self._collect_test_output(batch, step_output)
        return step_output

    def _record_energy_unit(self, batch, output):
        reference = getattr(self.output_module, "overlap_reference", None)
        if reference is not None:
            output["reference_unit"] = reference.objective_input_unit(batch)

    def _collect_test_output(self, batch, output):
        self._record_energy_unit(batch, output)
        if hasattr(batch, "hamgnn_export_row"):
            output["row"] = int(batch.hamgnn_export_row.item())
            output["local_step"] = len(self.test_step_outputs)
        if getattr(self.output_module, "overlap_reference", None) is not None:
            bands = next((v for k, v in output["pred"].items() if k.lower() == "band_energy"), None)
            if bands is not None:
                if batch.k_vecs.shape[0] != 1:
                    raise ValueError("reference band export requires one structure per test batch")
                output["k_vecs"] = batch.k_vecs[0].detach().cpu().numpy()
                output["band_rows"] = len(bands)
        self.test_step_outputs.append(output)

    def on_test_epoch_start(self) -> None:
        self.test_step_outputs.clear()

    def _gather_evaluation_outputs(self, outputs):
        """Log per-crystal metrics from the same unique rows used for plots and exports."""
        gathered = self._gather_step_outputs(list(outputs))
        if not gathered or "row" not in gathered[0]:
            return gathered

        # Undo rank-major gathering, keeping the first occurrence even when
        # a later sampler copy has different random k-points.
        by_row = {}
        for step in sorted(gathered, key=lambda item: item["local_step"]):
            by_row.setdefault(step["row"], step)
        unique = [by_row[i] for i in sorted(by_row)]

        # Each rank has the same unique structures after the gather.
        metrics = {}
        for step in unique:
            for name, value in step.get("metrics", ()):
                metrics.setdefault(name, []).append(value)
        for name, values in metrics.items():
            self.log(name, float(np.mean(values)), on_step=False, on_epoch=True,
                     batch_size=1, sync_dist=False)
        return unique

    def on_test_epoch_end(self) -> None:
        """Process and log test results at the end of testing."""
        try:
            test_step_outputs = self._gather_evaluation_outputs(self.test_step_outputs)
            if not test_step_outputs:
                return

            geometry_only = test_step_outputs[0]["target"] is None
            if any((step["target"] is None) != geometry_only for step in test_step_outputs):
                raise ValueError("cannot mix labelled and geometry-only test batches")
            if not self._is_global_zero():
                return

            # Create output directory if it doesn't exist
            log_dir = self.trainer.logger.log_dir
            os.makedirs(log_dir, exist_ok=True)
        
            if "reference_unit" in test_step_outputs[0]:
                # One graph per test step, now in split order without sampler padding.
                metadata = dict(reference_unit=[step["reference_unit"] for step in test_step_outputs],
                                residual_unit=self.output_module.overlap_reference.residual_unit)
                if "hamiltonian" in test_step_outputs[0]["pred"]:
                    rows = [len(step["pred"]["hamiltonian"]) for step in test_step_outputs]
                    metadata["hamiltonian_offsets"] = np.cumsum([0] + rows, dtype=np.int64)
                with _atomic_output(Path(log_dir) / "reference_units.npz") as stream:
                    np.savez(stream, **metadata)

            self._save_predictions_and_targets(test_step_outputs, log_dir)
            if geometry_only:
                return

            # Generate and log scatter plots
            self._plot_prediction_vs_target(test_step_outputs, mode='test')
        
            # Save post-processed values if available
            if self.post_processing is not None and any(
                out.get('processed_values') is not None for out in test_step_outputs
            ):
                processed_values = np.concatenate([
                    out.get('processed_values')["epc_mat"]
                    for out in test_step_outputs
                    if out.get('processed_values') is not None
                ])
                with _atomic_output(Path(log_dir) / "processed_values_epc_mat.npy") as stream:
                    np.save(stream, processed_values)
        finally:
            self.test_step_outputs.clear()

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """
        Forward pass through the model.
        
        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            Dictionary containing input data
            
        Returns
        -------
        Dict[str, torch.Tensor]
            Dictionary containing model predictions
        """
        self._enable_position_gradients(batch)
        representation = self.representation(batch)
        predictions = self.output_module(batch, representation)
        return predictions

    def log_metrics(self, batch: Dict[str, torch.Tensor], 
                   predictions: Dict[str, torch.Tensor], 
                   mode: str, *, row_metrics=None) -> None:
        """
        Log evaluation metrics for the current batch.
        
        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            Dictionary containing input data and target values
        predictions : Dict[str, torch.Tensor]
            Dictionary containing model predictions
        mode : str
            Current mode ('validation' or 'test')
        """
        for metric_dict in self.metrics:
            value = self._criterion_value(batch, predictions, metric_dict, loss=False)
            self._epoch_metric(self._criterion_key(mode, "metric", metric_dict), value.detach().item(), row_metrics)

    def configure_optimizers(self) -> tuple[list[optim.Optimizer], list[Dict]]:
        """
        Configure optimizers and learning rate schedulers.
        
        Returns
        -------
        Dict
            Configuration dictionary for PyTorch Lightning
        """
        if self.use_muon and self.use_spectral_hybrid:
            raise ValueError("use_muon and use_spectral_hybrid cannot both be enabled.")
        if self.use_spectral_hybrid:
            from ..nn.muon import classify_params_for_muon
            from ..nn.spectral_hybrid import SpectralHybrid

            spectral_params, adamw_params = classify_params_for_muon(self)
            print(
                f"[Spectral-hybrid] {len(spectral_params)} spectral params, "
                f"{len(adamw_params)} AdamW params, spectral lr={self.spectral_lr}, "
                f"rank={self.spectral_rank}, period={self.spectral_period}, "
                f"metric={self.spectral_metric}"
            )
            optimizer = SpectralHybrid(
                [
                    {"params": spectral_params, "use_spectral": True, "lr": self.spectral_lr},
                    {"params": adamw_params, "use_spectral": False, "lr": self.lr},
                ],
                lr=self.spectral_lr,
                rank=self.spectral_rank,
                period=self.spectral_period,
                metric=self.spectral_metric,
                betas=(self.beta1, self.beta2),
                eps=self.epsilon,
                weight_decay=0.0,
            )
        elif self.use_muon:
            from ..nn.muon import MuonAdamW, classify_params_for_muon

            muon_params, adamw_params = classify_params_for_muon(self)
            print(
                f"[Muon] {len(muon_params)} Muon params, "
                f"{len(adamw_params)} AdamW params, Muon lr={self.muon_lr}"
            )
            optimizer = MuonAdamW([
                {
                    "params": muon_params,
                    "use_muon": True,
                    "lr": self.muon_lr,
                    "momentum": 0.95,
                    "weight_decay": 0.0,
                    "momentum_warmup_steps": 300,
                    "momentum_start": 0.85,
                },
                {
                    "params": adamw_params,
                    "use_muon": False,
                    "lr": self.lr,
                    "betas": (self.beta1, self.beta2),
                    "weight_decay": 0.0,
                    "eps": self.epsilon,
                    "amsgrad": self.amsgrad,
                },
            ])
        else:
            optimizer = optim.AdamW(
                self.parameters(),
                lr=self.lr,
                eps=self.epsilon,
                betas=(self.beta1, self.beta2),
                weight_decay=0.0,
                amsgrad=self.amsgrad
            )
        
        scheduler = {
            "scheduler": optim.lr_scheduler.ReduceLROnPlateau(
                optimizer,
                factor=self.lr_decay,
                patience=self.lr_patience,
                threshold=1e-6,
                cooldown=self.lr_patience // 2,
                min_lr=1e-6,
            ),
            "monitor": self.lr_monitor,
            "interval": "epoch",
            "frequency": 1,
            "strict": True,
        }
        
        return [optimizer], [scheduler]

    def _enable_position_gradients(self, batch: Dict[str, torch.Tensor]) -> None:
        """
        Enable gradients for position vectors if derivatives are required.
        
        Parameters
        ----------
        batch : Dict[str, torch.Tensor]
            Dictionary containing input data including position vectors
        """
        if self.requires_derivatives and hasattr(batch, 'pos'):
            batch.pos.requires_grad_()

    def _prepare_data_for_scatter_plot(self, pred: np.ndarray, target: np.ndarray) -> tuple:
        """
        Prepare complex data for scatter plotting and handle subsampling.
        
        Parameters
        ----------
        pred : np.ndarray
            Array of prediction values
        target : np.ndarray
            Array of target values
            
        Returns
        -------
        tuple
            Processed prediction and target arrays ready for scatter plotting
        """
        # Handle complex data
        if (pred.dtype == np.complex64) and (target.dtype == np.complex64):
            # Check if we need absolute values or real/imag components
            for loss_dict in self.losses:
                if hasattr(loss_dict.get('metric', None), 'name'):
                    lossname = loss_dict['metric'].name
                elif loss_dict.get('metric', None) is not None:
                    lossname = type(loss_dict['metric']).__name__.split(".")[-1]
                else:
                    lossname = ""
                    
                if lossname.lower() == 'abs_mae':
                    pred = np.absolute(pred)
                    target = np.absolute(target)
                    break
            else:
                # Default handling for complex numbers
                pred = np.concatenate([pred.real, pred.imag], axis=-1)
                target = np.concatenate([target.real, target.imag], axis=-1)
        
        # Subsample if too many points
        if pred.size > self.max_points_to_scatter:
            random_state = np.random.RandomState(seed=42)
            perm = random_state.permutation(np.arange(pred.size))
            pred = pred.reshape(-1)[perm[:self.max_points_to_scatter]]
            target = target.reshape(-1)[perm[:self.max_points_to_scatter]]
            
        return pred.reshape(-1), target.reshape(-1)

    def _plot_prediction_vs_target(self, step_outputs: List[Dict], mode: str) -> None:
        """
        Create and log scatter plots comparing predictions to targets.
        
        Parameters
        ----------
        step_outputs : List[Dict]
            List of outputs from validation or test steps
        mode : str
            Current mode ('validation' or 'test')
        """
        reference = getattr(self.output_module, "overlap_reference", None)

        def combine(kind, field):
            arrays = []
            for step in step_outputs:
                array = step[kind][field]
                if reference is not None:
                    scale = reference.objective_scale(step["reference_unit"])
                    array = _in_objective_unit(array, field, scale)
                arrays.append(array)
            return np.concatenate(arrays)

        for loss_dict in self.losses:
            if "target" in loss_dict:
                pred_key, target_key = self._export_fields(loss_dict)
                
                # Skip if this prediction or target isn't in the outputs
                if not all(pred_key in out['pred'] and target_key in out['target'] for out in step_outputs):
                    continue
                
                # Concatenate predictions and targets from all batches
                pred = combine('pred', pred_key)
                target = combine('target', target_key)
                
                # Prepare data for plotting
                plot_pred, plot_target = self._prepare_data_for_scatter_plot(pred, target)
                
                # Create and log the scatter plot
                figure = scatter_plot(plot_pred, plot_target)
                figname = f'PredVSTarget_{pred_key}'
                self.logger.experiment.add_figure(
                    f'{mode}/{figname}', figure, global_step=self.global_step
                )

    def _save_predictions_and_targets(self, test_outputs: List[Dict], log_dir: str) -> None:
        """
        Save prediction and target arrays to disk.
        
        Parameters
        ----------
        test_outputs : List[Dict]
            List of outputs from test steps
        log_dir : str
            Directory to save the arrays
        """
        directory = Path(log_dir)
        written = set()

        def save(filename, values):
            with _atomic_output(directory / filename) as stream:
                np.save(stream, values)
            written.add(filename)

        if "band_rows" in test_outputs[0]:
            offsets = np.cumsum([0] + [step["band_rows"] for step in test_outputs], dtype=np.int64)
            save("prediction_band_offsets.npy", offsets)
            save("prediction_k_vecs.npy", np.stack([step["k_vecs"] for step in test_outputs]))

        for field, prefix in (("pred", "prediction"), ("target", "target")):
            if test_outputs[0][field] is None:
                continue
            for name in test_outputs[0][field]:
                if all(name in step[field] for step in test_outputs):
                    values = np.concatenate([step[field][name] for step in test_outputs])
                    save(f"{prefix}_{name}.npy", values)

        reference = getattr(self.output_module, "overlap_reference", None)
        _refresh_reference_exports(directory, written, reference is not None)
