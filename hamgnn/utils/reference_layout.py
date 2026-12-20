# SPDX-License-Identifier: GPL-3.0-only
"""Tensor layouts shared by reference collation and reciprocal calculations."""
import torch


def derivative_rows(block, name, rows, d):
    """Return [rows, D², 3] without reinterpreting a Cartesian-first axis."""
    layouts = ((rows, d * d, 3), (rows, d, d, 3), (rows, 3 * d * d))
    if not torch.is_tensor(block) or not block.is_floating_point() or block.shape not in layouts:
        raise ValueError(f"invalid {name}, expected Cartesian-last derivatives with shape in {layouts}")
    return block.reshape(rows, d * d, 3)
