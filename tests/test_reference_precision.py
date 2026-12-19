# SPDX-License-Identifier: GPL-3.0-only
"""Mixed storage precisions in independent OpenMX band calculations."""
import pytest
import torch
from torch_geometric.data import Batch

from test_reference_spectra import features, head, site


@pytest.fixture(scope="module", params=[torch.float32, torch.float64])
def band_head(request):
    model = head(2, reciprocal=True).to(dtype=request.param)
    for parameter in model.parameters():
        torch.nn.init.zeros_(parameter)
    model.k_path = [[.123456789, 0., 0.], [.5, 0., 0.]]
    return model


@pytest.mark.parametrize("labelled", [False, True])
def test_spectrum_uses_head_precision_without_rewriting_inputs(band_head, labelled):
    dtype = next(band_head.parameters()).dtype
    stored = torch.float64 if dtype == torch.float32 else torch.float32
    graph = site(2, 2)
    graph.Hoff0[:, :, 0] = .125
    graph.Sgoff[:, 0] = .0625
    if labelled:
        graph.Hoff[:, :, 0] = .0625
        graph.Soff[:, 0] = .03125  # Physical S differs from the geometry overlap.
        graph.dSon = torch.zeros(1, 169, 3)
        graph.dSoff = torch.zeros(2, 169, 3)
        graph.dSoff[:, 0, 0] = .125
    else:
        for name in ("Hon", "Hoff", "Son", "Soff"):
            del graph[name]

    for name in ("nbr_shift", "Sgon", "Sgoff", "Hon", "Hoff", "Son", "Soff", "dSon", "dSoff"):
        if name in graph:
            graph[name] = graph[name].to(stored)
    graph.spin_vec = graph.spin_vec.to(dtype)
    batch = Batch.from_data_list([graph])
    original = batch.clone()
    batch.Hoff0.requires_grad_()
    x = {k: v.to(dtype) for k, v in features(batch).items()}
    output = band_head(batch, x)

    # Both periodic images contribute to the first orbital at each k.
    k = torch.tensor(band_head.k_path, dtype=dtype)[:, 0]
    torch.testing.assert_close(batch.k_vecs[0, :, 0], k / 4, rtol=0, atol=0)
    phase_sum = 2 * torch.cos(2 * torch.pi * k)
    overlap = 1 + (.03125 if labelled else .0625) * phase_sum
    torch.testing.assert_close(output["SK"][0, :, 0, 0].real, overlap)
    torch.testing.assert_close(output["band_energy"][0], .125 * phase_sum / overlap)
    if labelled:
        torch.testing.assert_close(output["dSK"][0, :, 0, 0, 0].real, .125 * phase_sum)
        torch.testing.assert_close(batch.band_energy[0], .0625 * phase_sum / overlap)
        loss = torch.nn.functional.mse_loss(output["band_energy"], batch.band_energy)
        loss.backward()
        assert torch.isfinite(batch.Hoff0.grad).all() and batch.Hoff0.grad.abs().sum() > 0
    else:
        assert output["dSK"] is None
        assert "Son" not in batch and "Soff" not in batch

    for name in original.keys():
        if torch.is_tensor(original[name]):
            torch.testing.assert_close(batch[name], original[name])
