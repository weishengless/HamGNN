# SPDX-License-Identifier: GPL-3.0-only
"""Check label isolation, active-entry objectives and split-indexed OpenMX input."""
import numpy as np
import pytest
import torch

from examples.nextham_smoke import synthetic_graph
from hamgnn.models.nextham.training_data import TrainingData
from hamgnn.models.overlap_reference import HARTREE_TO_EV, OverlapReference


def dataset(*graphs, **options):
    kwargs = dict(split=dict(train_idx=[0], val_idx=[1]), radii=[8., 7.],
                  cutoff=18., width=1.)
    kwargs.update(options)
    return TrainingData(list(graphs) or [synthetic_graph(), synthetic_graph()], **kwargs)


def test_geometry_only_model_separate_targets_and_physical_overlap():
    g = synthetic_graph()
    g.Son, g.Soff = g.Sgon * 1.05, g.Sgoff * .9
    g.dSon = g.dSoff = g.total_energy = g.extra_scf_result = torch.tensor(float("nan"))
    data = dataset(g, g)
    assert data.nao_max == 26
    assert data.basis_def == {24: [0, 1, *range(3, 26)], 53: list(range(26))}
    assert data.radii == {24: 8., 53: 7.}
    item = data.prepare(0, torch.device("cpu"))
    torch.testing.assert_close(item.moments, torch.tensor([.75, -.25]))
    torch.testing.assert_close(item.target, torch.cat((g.Hon, g.Hoff)))
    assert item.graphs.single_graph
    assert item.graphs.rows.tolist() == list(range(4))
    assert item.graphs.radii.tolist() == [8., 7.]
    for model in (item.graphs.environment, item.graphs.output):
        assert not set(model.keys()).intersection(
            {"Hon", "Hoff", "Son", "Soff", "spin_length", "spin_vec",
             "dSon", "dSoff", "total_energy", "extra_scf_result"})
        for field in ("Hon0", "Hoff0", "Sgon", "Sgoff"):
            torch.testing.assert_close(model[field], g[field])
            assert field not in item.spectral_graph
    for field in ("z", "edge_index", "inv_edge_idx", "cell_shift", "Son", "Soff",
                  "reference_orbitals"):
        torch.testing.assert_close(item.spectral_graph[field], g[field])
    assert item.spectral_graph.z.data_ptr() == item.graphs.environment.z.data_ptr()
    assert "batch" not in g and "Hon" in g


@pytest.mark.parametrize("unit,scale", [("eV", 1.), ("Hartree", HARTREE_TO_EV)])
def test_active_entries_units_and_gradient_with_nan_padding(unit, scale):
    g = synthetic_graph()
    g.reference_unit = unit
    # Cr is missing slot 2. Its row is padding at the source and its column
    # is padding at the destination, even for the second image of the bond.
    g.Hon[0, :, 2] = g.Hoff[0, :, 2 * 26] = float("nan")
    example = dataset(g, g).prepare(0)
    assert example.active_entries == 2 * (25**2 + 26**2 + 4 * 25 * 26)
    assert example.mask[:, 2].tolist() == [False, True, True, False, True, False]
    assert example.mask[:, 2 * 26].tolist() == [False, True, False, True, False, True]
    assert "Son" not in example.spectral_graph and "Soff" not in example.spectral_graph
    delta = torch.tensor([1., -3.], dtype=torch.float64)[None, :, None]
    prediction = (example.target + delta / scale).masked_fill(~example.mask[:, None], float("nan"))
    prediction.requires_grad_()
    mse, mae = example.errors(prediction)
    assert mse.item() == pytest.approx(5.) and mae.item() == pytest.approx(2.)
    mse.backward()
    expected = example.mask[:, None] * delta * (2 * scale / example.active_entries)
    torch.testing.assert_close(prediction.grad, expected)
    with pytest.raises(ValueError, match="prediction"):
        example.errors(prediction[:, :1])
    with pytest.raises(FloatingPointError, match="nonfinite"):
        example.errors(torch.full_like(prediction, float("inf")))


def test_npz_dataset_order_and_shared_moments(tmp_path):
    first, second = synthetic_graph(), synthetic_graph()
    second.Hon.add_(.01)
    graphs = tmp_path / "graphs.npz"
    np.savez(graphs, graph={5: first, 2: second.to_dict()})
    np.savez(tmp_path / "indices.npz", train_idx=[1], val_idx=[0])
    np.save(tmp_path / "moments.npy", [0., 0.])
    np.save(tmp_path / "radii.npy", [8, 7])
    data = TrainingData(graphs, tmp_path / "indices.npz", moments=tmp_path / "moments.npy",
                        radii=tmp_path / "radii.npy", cutoff=18., width=1.)
    assert data.train_idx == [1] and data.val_idx == [0]
    torch.testing.assert_close(data.train_graphs[0].Hon, second.Hon)
    for i in (0, 1):
        assert data.prepare(i).moments.count_nonzero() == 0


def test_shared_moments_reject_species_reordering_at_equal_radii():
    a, b = synthetic_graph(), synthetic_graph()
    b.z = b.z.flip(0)
    b.reference_orbitals = b.reference_orbitals.flip(0)
    data = dataset(a, b, moments=[3., 0.], radii=[8., 8.])
    with pytest.raises(ValueError, match="atomic number sequence"):
        data.graph(1)


def test_lazy_manifest_uses_global_rows_and_never_opens_test_graph(tmp_path, monkeypatch):
    folder = tmp_path / "input"
    folder.mkdir()
    training, validation = synthetic_graph(), synthetic_graph()
    validation.Hon.add_(100.)
    np.savez(folder / "train.npz", graph={0: training})
    manifest = folder / "graphs.txt"
    manifest.write_text("# graph paths\n  val.npz\n\nmissing-test.npz\ntrain.npz\n")
    monkeypatch.chdir(tmp_path)
    np.savez("split.npz", train_idx=[2], val_idx=[0], test_idx=[1])
    np.save("moments.npy", [[-1, 1], [np.nan, np.nan], [2., -2.]])
    data = TrainingData(manifest, "split.npz", radii=[8, 7], moments="moments.npy",
                        cutoff=18., width=1.)
    # Only training data are available for the fit. The validation file
    # arrives later and the excluded test graph never exists on disk.
    fitted = OverlapReference().fit(data.train_graphs)
    assert fitted == pytest.approx(OverlapReference().fit([training]))
    assert data.prepare(2).moments.tolist() == [2., -2.]
    with pytest.raises(IndexError, match="training or validation"):
        data.prepare(1)
    np.savez(folder / "val.npz", graph={0: validation})
    assert data.prepare(0).moments.tolist() == [-1., 1.]
    original = data.source_signature()
    manifest.write_text("train.npz\nmissing-test.npz\nval.npz\n")
    reordered = TrainingData(manifest, "split.npz", radii=[8, 7], moments="moments.npy",
                             cutoff=18., width=1.)
    assert reordered.source_signature() != original
    np.savez(folder / "val.npz", graph={0: training, 1: validation})
    with pytest.raises(ValueError, match="exactly one"):
        data.prepare(0)
    manifest.write_text("train.npz\n./train.npz\n")
    with pytest.raises(ValueError, match="duplicate graph path"):
        TrainingData(manifest, "split.npz", radii=[8, 7], cutoff=18., width=1.)


@pytest.mark.parametrize("change,reason", [
    ({"val_idx": [0]}, "disjoint"), ({"train_idx": [0, 0]}, "duplicate"),
    ({"test_idx": [1]}, "disjoint"), ({"train_idx": [0.]}, "integer"),
    ({"train_idx": []}, "nonempty"), ({"val_idx": []}, "nonempty"),
    ({"val_idx": [2]}, "0 <= index"), ({"train_idx": [-1]}, "0 <= index"),
])
def test_invalid_split_metadata(change, reason):
    split = {"train_idx": [0], "val_idx": [1], **change}
    with pytest.raises(ValueError, match=reason):
        dataset(split=split)


def test_inconsistent_inputs_cannot_change_training_schema_or_broadcast():
    a, b = synthetic_graph(), synthetic_graph()
    data = dataset(a, b)
    b.h0_independent = False
    with pytest.raises(ValueError, match="independent"):
        data.prepare(1)
    b.h0_independent = True
    b.reference_orbitals[0, 2] = True
    with pytest.raises(ValueError, match="training basis"):
        data.prepare(1)
    b.reference_orbitals[0, 2] = False
    b.Hon = b.Hon[:, :1]
    with pytest.raises(ValueError, match="Hon"):
        data.prepare(1)
    a.z[1] = a.z[0]
    with pytest.raises(ValueError, match="inconsistent"):
        dataset(a, b)
    for radii in ([0, 1], [10, 1], [float("nan"), 7], [1]):
        with pytest.raises(ValueError, match="radii"):
            dataset(radii=radii)
    for moments in ([0], [[1, 1]], [np.nan, 1.], [True, False]):
        with pytest.raises(ValueError, match="moments"):
            dataset(moments=moments).prepare(0)
