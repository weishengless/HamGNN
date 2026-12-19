# SPDX-License-Identifier: GPL-3.0-only
"""Rounding and genuine displacement in periodic image checks."""
import pytest
import torch
from torch_geometric.data import Data

from hamgnn.models.continuous_collinear import prepare_graphs
from hamgnn.utils.math_utils import upgrade_tensor_precision
from hamgnn.utils.periodic import validate_cartesian_shifts


def skew_graph(dtype):
    cell = torch.tensor([[18.023456, 10., 0.], [-18.022456, 10., 0.],
                         [0., 0., 20.]], dtype=torch.float64)
    shift = torch.tensor([[-1, -1, 0], [1, 1, 0]])
    return Data(
        z=torch.tensor([6, 8]), node_counts=torch.tensor([2]), batch=torch.zeros(2, dtype=torch.long),
        pos=torch.tensor([[0., .25, 2.], [0., 19.25, 2.]], dtype=dtype),
        edge_index=torch.tensor([[0, 1], [1, 0]]), inv_edge_idx=torch.tensor([1, 0]),
        cell_shift=shift, cell=cell.to(dtype), nbr_shift=(shift.double() @ cell).to(dtype),
    )


@pytest.mark.parametrize("storage,promote", [
    (torch.float64, False), (torch.float32, False), (torch.float32, True),
])
def test_prepare_graphs_accepts_rounded_images_but_rejects_displacement(storage, promote):
    data = skew_graph(storage)
    if promote:
        upgrade_tensor_precision(data)
    if storage == torch.float32:
        difference = data.nbr_shift.double() - data.cell_shift.double() @ data.cell.double()
        assert difference[:, 0].abs().min() > 1e-6

    def prepare():
        return prepare_graphs(data, torch.arange(2), data.pos.new_full((2,), 1.5), 4., 1.)

    graphs = prepare()
    torch.testing.assert_close(graphs.envelope, data.pos.new_ones(2))
    # Keep exact opposite translations so that only the lattice check can fail.
    data.nbr_shift[:, 0] += data.pos.new_tensor([1e-4, -1e-4])
    with pytest.raises(ValueError, match="nbr_shift must equal cell_shift @ cell"):
        prepare()


def test_rounding_budget_is_componentwise_and_specific_to_each_cell():
    graph = skew_graph(torch.float32)
    cells = torch.stack((graph.cell, 2 * torch.eye(3, dtype=torch.float32)))
    shift = graph.cell_shift.repeat_interleave(2, dim=0)
    index = torch.tensor([0, 1, 0, 1])
    cart = torch.stack((graph.nbr_shift, 2 * graph.cell_shift.float()), dim=1).flatten(0, 1)
    validate_cartesian_shifts(shift, cart, cells, index)
    validate_cartesian_shifts(shift[:0], cart[:0], cells, index[:0])
    # The near-cancellation in x provides no tolerance for a spurious z.
    cart[::2, 2] = torch.tensor([2e-6, -2e-6])
    with pytest.raises(ValueError, match="nbr_shift"):
        validate_cartesian_shifts(shift, cart, cells, index)
