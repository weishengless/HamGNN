# SPDX-License-Identifier: GPL-3.0-only
"""CPU diagnostics for matched NextHAM training steps."""
import math

import torch


def gradient_snapshot(model):
    """Preserve unused gradients as None, distinct from explicit zeros."""
    return {name: None if p.grad is None else p.grad.detach().to("cpu", copy=True)
            for name, p in model.named_parameters() if p.requires_grad}


def loss_gradients(model, matrix, auxiliary):
    """Separate two unclipped gradients from one shared forward, clearing .grad."""
    model.zero_grad(set_to_none=True)
    try:
        auxiliary.backward(retain_graph=True)
        other = gradient_snapshot(model)
        model.zero_grad(set_to_none=True)
        matrix.backward()
        return gradient_snapshot(model), other
    finally:
        model.zero_grad(set_to_none=True)


def parameter_snapshot(model):
    """Copy trainable parameters before or after an optimizer step."""
    return {name: p.detach().to("cpu", copy=True)
            for name, p in model.named_parameters() if p.requires_grad}


def _rows(first, *others):
    if not first or any(s.keys() != first.keys() for s in others):
        raise ValueError("snapshots must have the same nonempty parameter keys")
    for name in first:
        values = [s[name] for s in (first, *others)]
        shapes = {x.shape for x in values if x is not None}
        if len(shapes) > 1:
            raise ValueError(f"shape mismatch for {name}")
        row = []
        for x in values:
            if x is not None:
                if x.is_complex() or not torch.isfinite(x).all():
                    raise ValueError(f"expected finite real values for {name}")
                x = x.detach().to(device="cpu", dtype=torch.float64).flatten()
            row.append(x)
        yield name, row


def _squared(x):
    return torch.dot(x, x).item()


def _relative(error_sq, reference_sq):
    if not math.isfinite(error_sq) or not math.isfinite(reference_sq):
        raise ValueError("nonfinite squared norm")
    if not reference_sq:
        if error_sq:
            raise ValueError("nonzero difference against a zero reference")
        return 0.
    return math.sqrt(error_sq) / math.sqrt(reference_sq)


_GROUPS = {"0.encoder.": "encoder", "0.blocks.": "attention",
           "0.trace_layers.": "trace", "1.": "head"}


def compare_gradients(native, candidate):
    """Relative L2 errors per module and across all trainable parameters."""
    totals = {group: [0., 0.] for group in (*_GROUPS.values(), "all")}
    for name, (a, b) in _rows(native, candidate):
        group = next((g for prefix, g in _GROUPS.items() if name.startswith(prefix)), None)
        if group is None:
            raise ValueError(f"unrecognized NextHAM parameter {name}")
        if a is None or b is None:
            if a is not b:
                raise ValueError(f"gradient missing on one side for {name}")
            continue
        error, reference = _squared(b - a), _squared(a)
        for key in (group, "all"):
            totals[key][0] += error
            totals[key][1] += reference
    return {key: _relative(*pair) for key, pair in totals.items()}


def update_norm(initial, after):
    """Actual L2 step in parameter space, including rounding in the optimizer."""
    squares = []
    for name, (start, end) in _rows(initial, after):
        if start is None or end is None:
            raise ValueError(f"missing parameter value for {name}")
        squares.append(_squared(end - start))
    return math.sqrt(math.fsum(squares))


def compare_updates(initial, native_after, candidate_after):
    """Normalize the final parameter difference by the native step size."""
    error = reference = 0.
    for name, (start, a, b) in _rows(initial, native_after, candidate_after):
        if start is None or a is None or b is None:
            raise ValueError(f"missing parameter value for {name}")
        error += _squared(b - a)
        reference += _squared(a - start)
    return _relative(error, reference)


def gradient_alignment(matrix, auxiliary):
    """Compare two losses' gradients, treating unused parameters as zeros."""
    m2 = a2 = dot = 0.
    for _, (m, a) in _rows(matrix, auxiliary):
        if m is not None:
            m2 += _squared(m)
        if a is not None:
            a2 += _squared(a)
        if m is not None and a is not None:
            dot += torch.dot(m, a).item()
    if not all(map(math.isfinite, (m2, a2, dot))):
        raise ValueError("nonfinite gradient norm or inner product")
    mn, an = math.sqrt(m2), math.sqrt(a2)
    return dict(matrix_norm=mn, auxiliary_norm=an,
                cosine=dot / (mn * an) if mn and an else None,
                ratio=an / mn if mn else None)
