# SPDX-License-Identifier: GPL-3.0-only
"""Reference test runs may share a logger directory."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch_geometric.data import Batch

from hamgnn.models.Model import Model
from test_reference_spectra import CHANNELS, head, site


@pytest.mark.parametrize("labelled", [False, True])
@pytest.mark.parametrize("bands", [False, True])
@torch.no_grad()
def test_reused_directory_keeps_only_current_reference_arrays(tmp_path, monkeypatch, labelled, bands):
    untouched = {"metrics.csv", "events.out.tfevents.1", "target_user.npy", "prediction_notes.npy"}
    for name in untouched:
        (tmp_path / name).write_bytes(b"keep")

    output = head(5)
    for parameter in output.parameters():
        parameter.zero_()
    losses = [dict(metric=torch.nn.L1Loss(), prediction=key, target=key, loss_weight=1.)
              for key in ("hamiltonian", "band_energy", "band_gap")]
    model = Model(torch.nn.Identity(), output, losses, []).eval()
    model.trainer = SimpleNamespace(logger=SimpleNamespace(log_dir=tmp_path))
    monkeypatch.setattr(model, "log", lambda *a, **kw: None)
    monkeypatch.setattr(model, "_plot_prediction_vs_target", lambda *a, **kw: None)

    def run(count, with_labels, shift):
        model.on_test_epoch_start()
        for i in range(count):
            data = site()
            data.node_attr = torch.zeros(1, CHANNELS.dim)
            data.edge_attr = torch.zeros(2, CHANNELS.dim)
            data.Hon0 += (shift + i) * data.Sgon[:, None]
            if not with_labels:
                for field in ("Hon", "Hoff", "Son", "Soff"):
                    del data[field]
            model.test_step(Batch.from_data_list([data]), i)
        model.on_test_epoch_end()
        return {p.name for p in tmp_path.glob("*.npy")} - untouched

    matrix = {"prediction_hamiltonian.npy"}
    spectral = {"prediction_band_energy.npy", "prediction_band_offsets.npy", "prediction_k_vecs.npy"}
    assert run(2, True, 0.) == matrix | spectral | {
        "prediction_band_gap.npy", "target_hamiltonian.npy", "target_band_energy.npy", "target_band_gap.npy"}
    np.testing.assert_array_equal(np.load(tmp_path / "prediction_band_offsets.npy"), [0, 10, 20])

    model.losses = losses[:1]
    output.calculate_band_energy = bands
    current = run(1, labelled, 3.)
    expected = matrix | (spectral if bands else set())
    if labelled:
        expected.add("target_hamiltonian.npy")
        assert np.load(tmp_path / "target_hamiltonian.npy").shape == (3, 2, 169)
    assert current == expected
    h = np.load(tmp_path / "prediction_hamiltonian.npy")
    assert h.shape == (3, 2, 169) and h[0, 0, 0] == 3.
    if bands:
        np.testing.assert_array_equal(np.load(tmp_path / "prediction_band_offsets.npy"), [0, 10])
        assert np.load(tmp_path / "prediction_k_vecs.npy").shape == (1, 2, 3)
        assert np.load(tmp_path / "prediction_band_energy.npy").shape == (10, 2)
    for name in untouched:
        assert (tmp_path / name).read_bytes() == b"keep"


def test_legacy_export_leaves_other_files_untouched(tmp_path):
    output = torch.nn.Identity()
    output.derivative = False
    model = Model(torch.nn.Identity(), output, [], [])
    other = tmp_path / "prediction_band_offsets.npy"
    other.write_bytes(b"keep")
    step = {"pred": {"hamiltonian": np.ones((1, 1))}, "target": {}}
    model._save_predictions_and_targets([step], tmp_path)
    assert other.read_bytes() == b"keep"


def export(directory, *, reference=True, labelled=False, bands=False):
    output = torch.nn.Identity()
    output.derivative = False
    if reference:
        output.overlap_reference = SimpleNamespace(residual_unit="Hartree")
    model = Model(torch.nn.Identity(), output, [], [])
    model.trainer = SimpleNamespace(logger=SimpleNamespace(log_dir=directory))
    model._plot_prediction_vs_target = lambda *a, **kw: None
    step = dict(pred={"hamiltonian": np.ones((3, 2, 169))}, target=None)
    if labelled:
        step["target"] = {"hamiltonian": np.full((3, 2, 169), 5. if reference else 7.)}
    if reference:
        step["reference_unit"] = "Hartree"
    if bands:
        step["pred"]["band_energy"] = np.ones((2, 2))
        step.update(band_rows=2, k_vecs=np.ones((2, 3)))
    model.test_step_outputs.append(step)
    model.on_test_epoch_end()


@pytest.mark.parametrize("previous_reference", [False, True])
def test_geometry_export_preserves_legacy_targets(tmp_path, previous_reference):
    if previous_reference:
        export(tmp_path, labelled=True, bands=True)
    export(tmp_path, reference=False, labelled=True)
    legacy = tmp_path / "target_hamiltonian.npy"
    original = legacy.read_bytes()
    export(tmp_path)
    assert legacy.read_bytes() == original
    assert np.load(legacy)[0, 0, 0] == 7.
    if previous_reference:
        # A legacy run ended the earlier reference export's ownership.
        assert (tmp_path / "prediction_band_offsets.npy").exists()


def test_atomic_replacement_does_not_follow_output_links(tmp_path):
    protected = tmp_path / "independent.npy"
    np.save(protected, [42.])
    outputs = ("prediction_hamiltonian.npy", "target_hamiltonian.npy", "prediction_band_energy.npy",
               "prediction_band_offsets.npy", "prediction_k_vecs.npy", "reference_units.npz")
    for name in outputs:
        (tmp_path / name).symlink_to(protected)
    export(tmp_path, labelled=True, bands=True)
    np.testing.assert_array_equal(np.load(protected), [42.])
    for name in outputs:
        assert not (tmp_path / name).is_symlink()
    assert np.load(tmp_path / "prediction_hamiltonian.npy").shape == (3, 2, 169)
    np.testing.assert_array_equal(np.load(tmp_path / "prediction_band_offsets.npy"), [0, 2])
    with np.load(tmp_path / "reference_units.npz") as metadata:
        assert metadata["reference_unit"].tolist() == ["Hartree"]


def test_refresh_preserves_modified_and_replaced_files(tmp_path):
    export(tmp_path, labelled=True, bands=True)
    target = tmp_path / "target_hamiltonian.npy"
    target.write_bytes(b"other run")
    offsets = tmp_path / "prediction_band_offsets.npy"
    offsets.unlink()
    offsets.symlink_to(target)
    export(tmp_path)
    assert target.read_bytes() == b"other run"
    assert offsets.is_symlink()
    assert not (tmp_path / "prediction_k_vecs.npy").exists()


def test_failed_replacement_leaves_existing_array_and_no_temp_file(tmp_path, monkeypatch):
    export(tmp_path, labelled=True)
    original = (tmp_path / "prediction_hamiltonian.npy").read_bytes()
    names = set(tmp_path.iterdir())

    def fail(stream, values):
        stream.write(b"partial")
        raise OSError("interrupted export")

    monkeypatch.setattr(np, "save", fail)
    with pytest.raises(OSError, match="interrupted export"):
        export(tmp_path)
    assert (tmp_path / "prediction_hamiltonian.npy").read_bytes() == original
    assert set(tmp_path.iterdir()) == names
