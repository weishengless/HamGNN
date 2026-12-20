# SPDX-License-Identifier: GPL-3.0-only
"""NPZ dictionary records must survive in-place transforms and reference scans."""
import numpy as np
import pytest
import torch

from hamgnn.data.graph_data import NPZGraphDataset, graph_data_module
from hamgnn.models.overlap_reference import OverlapReference
from test_reference_lmdb import graph, start_fit, transform


def record(value, storage):
    fields = graph(value).to_dict()
    if storage == "numpy":
        return {k: v.numpy() if torch.is_tensor(v) else v for k, v in fields.items()}
    return fields


@pytest.mark.parametrize("storage", ["tensor", "numpy"])
@pytest.mark.parametrize("preload,cache_size", [(0, 0), (1, 0), (0, 1)])
def test_npz_fit_and_training_see_the_same_transformed_targets(tmp_path, storage, preload, cache_size):
    path = tmp_path / "graphs.npz"
    split = tmp_path / "indices.npz"
    np.savez(path, graph={0: record(1., storage)})
    np.savez(split, train_idx=[0], val_idx=[], test_idx=[])
    dm = graph_data_module(str(path), split_file=str(split), transform=transform,
                           preload=preload, cache_size=cache_size, num_workers=0,
                           batch_size=1, reference_enabled=True)
    dm.setup("fit")
    reference = OverlapReference()
    start_fit(dm, reference)
    assert reference.coefficient == pytest.approx(2.)

    loader = dm.train_dataloader()
    for _ in range(2):
        batch = next(iter(loader))
        on, _ = reference.blocks(batch)
        torch.testing.assert_close(batch.Hon, on.expand_as(batch.Hon))
    assert dm.train_data.data_list[0]["Hon"][0, 0, 0] == 1.


def test_npz_mixed_dictionary_transform_after_cache_eviction(tmp_path):
    path = tmp_path / "mixed.npz"
    rows = {0: record(1., "numpy"), 1: record(5., "tensor")}
    rows[0]["pos"] = torch.zeros(1, 3)
    rows[1]["pos"] = np.zeros((1, 3), dtype=np.float32)
    np.savez(path, graph=rows)
    calls = []

    def move_and_shift(data):
        calls.append(data.Hon[0, 0, 0].item())
        data.pos.add_(2.)
        return transform(data)

    dataset = NPZGraphDataset(str(path), transform=move_and_shift, cache_size=1)
    for index in (0, 0, 1, 0, 1):
        sample = dataset[index]
        assert sample.Hon[0, 0, 0].item() == (2., 6.)[index]
        torch.testing.assert_close(sample.pos, torch.full_like(sample.pos, 2.))
    assert calls == [1., 5., 1., 5.]
