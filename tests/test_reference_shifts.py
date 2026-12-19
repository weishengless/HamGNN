# SPDX-License-Identifier: GPL-3.0-only
"""A valid OpenMX graph must remain valid after storage rounding."""
import pytest
import torch
from torch_geometric.data import Batch

from hamgnn.models.overlap_reference import OverlapReference
from test_openmx_reference_packing import BASIS, DAT, STD, build_collinear_graph, payload


@pytest.mark.parametrize("labels", [False, True])
def test_packed_cancelling_images_survive_fit_and_prediction(labels):
    dat = DAT.replace("4 1 0\n 0 5 0", "36.1 6 0\n 36.2 -6 0")

    def skew(reference):
        blocks = payload(reference)
        blocks["cell"] = [[36.1, 6, 0], [36.2, -6, 0], [0, 0, 6]]
        blocks["cell_shift"][2:] = [[1, -1, 0], [-1, 1, 0]]
        blocks["nbr_shift"][2:] = [[-.1, 12, 0], [.1, -12, 0]]
        return blocks

    graph = build_collinear_graph(
        dat, STD if labels else None, skew(False) if labels else None, BASIS, 14,
        h0_payload=skew(True), independent_reference=True, reference_only=not labels,
    )
    reference = OverlapReference() if labels else OverlapReference("fixed", 0.)
    if labels:
        reference.fit([graph])
    single = reference.blocks(graph)
    batch = Batch.from_data_list([graph, graph])
    for block, expected in zip(reference.blocks(batch), single):
        torch.testing.assert_close(block, expected.repeat(2, 1, 1))
    batch.nbr_shift[-2:, 0] += torch.tensor([1.e-4, -1.e-4])
    with pytest.raises(ValueError, match="nbr_shift"):
        reference.blocks(batch)
