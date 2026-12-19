# SPDX-License-Identifier: GPL-3.0-only
"""The per-spin window and the joint gap use different occupation conventions."""
import torch
from torch_geometric.data import Batch

from test_reference_spectra import features, head, site


@torch.no_grad()
def test_full_spectrum_recovers_polarized_edge_missing_from_spin_window():
    model = head(5)
    for parameter in model.parameters():
        torch.nn.init.zeros_(parameter)
    graph = site()
    levels = torch.tensor([[0., 1., 2., 6., 7.], [4., 8., 9., 10., 11.]])
    graph.Hon.view(2, 13, 13).diagonal(dim1=-2, dim2=-1)[:, :5] = levels
    x = features(graph)

    # Both occupied states are up. The third up state sets the conduction edge.
    for control, count in ((1, 2), (8, 2), (None, 5)):
        model._configure_band_num_control(control)
        batch = Batch.from_data_list([graph])
        prediction = model(batch, x)
        assert batch.band_gap.item() == 1.
        expected = levels[:, :count, None].expand(2, count, model.num_k)
        torch.testing.assert_close(batch.band_energy.view_as(expected), expected)
        # The zero residual predicts the same H0 levels in both spins.
        # Use the same band indices despite the different target filling.
        baseline = torch.tensor([0., 1., 5., 6., 7.])[:count, None].expand_as(expected)
        torch.testing.assert_close(prediction["band_energy"].view_as(expected), baseline)
