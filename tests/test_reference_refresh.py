# SPDX-License-Identifier: GPL-3.0-only
"""Reference test runs may share a logger directory."""
import json
import multiprocessing
import os
from pathlib import Path
import stat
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


def export(directory, *, reference=True, labelled=False, bands=False, unit="Hartree"):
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
        step["reference_unit"] = unit
    if bands:
        step["pred"]["band_energy"] = np.ones((2, 2))
        if labelled:
            step["target"]["band_energy"] = np.ones((2, 2))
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
        export(tmp_path, unit="eV")
    assert (tmp_path / "prediction_hamiltonian.npy").read_bytes() == original
    with np.load(tmp_path / "reference_units.npz") as metadata:
        assert metadata["reference_unit"].tolist() == ["Hartree"]
    assert set(tmp_path.iterdir()) == names


@pytest.mark.parametrize("failure", ["directory", "replace"])
def test_geometry_retry_after_late_band_export_failure(tmp_path, monkeypatch, failure):
    export(tmp_path, labelled=True)
    blocker = tmp_path / "target_band_energy.npy"
    if failure == "directory":
        blocker.mkdir()
        with pytest.raises(OSError):
            export(tmp_path, labelled=True, bands=True, unit="eV")
        blocker.rmdir()
    else:
        # Simulate a filesystem error after the destination checks passed.
        replace = os.replace

        def interrupt(src, dst, **kwargs):
            if Path(dst) == blocker:
                raise OSError("interrupted replacement")
            return replace(src, dst, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(os, "replace", interrupt)
            with pytest.raises(OSError, match="interrupted replacement"):
                export(tmp_path, labelled=True, bands=True, unit="eV")
    export(tmp_path)
    assert {p.name for p in tmp_path.glob("*.npy")} == {"prediction_hamiltonian.npy"}
    with np.load(tmp_path / "reference_units.npz") as metadata:
        assert metadata["reference_unit"].tolist() == ["Hartree"]


def test_retry_preserves_only_the_unrecorded_replacement(tmp_path, monkeypatch):
    export(tmp_path, labelled=True, bands=True)
    target = tmp_path / "target_hamiltonian.npy"
    replace = os.replace

    def interrupt(src, dst, **kwargs):
        replace(src, dst, **kwargs)
        if Path(dst) == target:
            # The rename succeeded, but the manifest still identifies the old target.
            raise OSError("interrupted after rename")

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", interrupt)
        with pytest.raises(OSError, match="interrupted after rename"):
            export(tmp_path, labelled=True)

    export(tmp_path)
    assert set(tmp_path.glob("*.npy")) == {tmp_path / "prediction_hamiltonian.npy", target}


@pytest.mark.parametrize("change", [
    "none", "contents",
    pytest.param("read_only", marks=pytest.mark.skipif(os.name != "posix", reason="POSIX modes")),
    pytest.param("mode", marks=pytest.mark.skipif(os.name != "posix", reason="POSIX modes")),
])
def test_retry_removes_only_unchanged_recorded_outputs(tmp_path, monkeypatch, change):
    target = tmp_path / "target_hamiltonian.npy"
    replace = os.replace

    def interrupt(src, dst, **kwargs):
        if Path(dst) == tmp_path / "reference_units.npz":
            assert target.is_file()  # All arrays published before the unit metadata.
            raise OSError("metadata interrupted")
        return replace(src, dst, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", interrupt)
        with pytest.raises(OSError, match="metadata interrupted"):
            export(tmp_path, labelled=True, bands=True)

    before = target.stat()
    if change == "read_only":
        target.chmod(0o444)
    elif change == "mode":
        # Still writable, but no longer has the permissions we published.
        target.chmod(stat.S_IMODE(before.st_mode) ^ stat.S_IXUSR)
    elif change == "contents":
        values = np.load(target)
        values[0, 0, 0] = 42.
        np.save(target, values)
        os.utime(target, ns=(before.st_atime_ns, before.st_mtime_ns))
        after = target.stat()
        assert (after.st_ino, after.st_size, after.st_mtime_ns) == (
            before.st_ino, before.st_size, before.st_mtime_ns)

    expected = target.read_bytes()
    mode = stat.S_IMODE(target.stat().st_mode)
    export(tmp_path)
    assert not (tmp_path / "target_band_energy.npy").exists()
    if change == "none":
        assert not target.exists()
    else:
        assert target.is_file()
        assert target.read_bytes() == expected
        assert stat.S_IMODE(target.stat().st_mode) == mode


def test_legacy_pending_metadata_alone_cannot_authorize_cleanup(tmp_path):
    target = tmp_path / "target_hamiltonian.npy"
    np.save(target, [42.])
    info = target.stat()
    # The old pending record cannot distinguish edits that preserve size and mtime.
    pending = {target.name: [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns]}
    manifest = tmp_path / ".hamgnn-reference-exports.json"
    manifest.write_text(json.dumps({"arrays": {}, "pending": pending}), encoding="utf-8")
    export(tmp_path)
    assert target.is_file()
    np.testing.assert_array_equal(np.load(target), [42.])


def test_retry_after_interrupted_target_cleanup(tmp_path, monkeypatch):
    export(tmp_path, labelled=True)
    target = tmp_path / "target_hamiltonian.npy"
    unlink = Path.unlink

    def fail_target(path, *args, **kwargs):
        if path == target:
            raise PermissionError("busy target")
        return unlink(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "unlink", fail_target)
        with pytest.raises(PermissionError, match="busy target"):
            export(tmp_path)
    assert target.exists()
    export(tmp_path)
    assert not target.exists()


def test_refresh_does_not_claim_a_replacement_from_another_writer(tmp_path, monkeypatch):
    target = tmp_path / "target_hamiltonian.npy"
    other = tmp_path / "other.npy"
    np.save(other, [42.])
    replace = os.replace

    def swap(src, dst, **kwargs):
        replace(src, dst, **kwargs)
        if Path(dst) == target:
            replace(other, target)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", swap)
        export(tmp_path, labelled=True)
    export(tmp_path)
    np.testing.assert_array_equal(np.load(target), [42.])


def test_manifest_io_error_does_not_discard_ownership(tmp_path, monkeypatch):
    export(tmp_path, labelled=True)
    with monkeypatch.context() as patch:
        def fail_read(*args, **kwargs):
            raise OSError("unavailable manifest")

        patch.setattr(Path, "read_text", fail_read)
        with pytest.raises(OSError, match="unavailable manifest"):
            export(tmp_path)
    export(tmp_path)
    assert not (tmp_path / "target_hamiltonian.npy").exists()


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
def test_refresh_preserves_permissions_and_respects_umask(tmp_path):
    old = os.umask(0o022)
    try:
        export(tmp_path)
        paths = [tmp_path / name for name in ("prediction_hamiltonian.npy", "reference_units.npz")]
        for path in paths:
            assert stat.S_IMODE(path.stat().st_mode) == 0o644
            path.chmod(0o640)
        export(tmp_path)
        for path in paths:
            assert stat.S_IMODE(path.stat().st_mode) == 0o640
    finally:
        os.umask(old)


def test_successful_publish_does_not_reread_arrays(tmp_path, monkeypatch):
    original = Path.open

    def check_open(path, mode="r", *args, **kwargs):
        if path.suffix == ".npy":
            assert "r" not in mode
        return original(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", check_open)
    export(tmp_path, labelled=True, bands=True)
    export(tmp_path)


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
def test_write_only_array_is_replaced_with_same_permissions(tmp_path):
    path = tmp_path / "prediction_hamiltonian.npy"
    np.save(path, [42.])
    path.chmod(0o200)
    export(tmp_path)
    assert stat.S_IMODE(path.stat().st_mode) == 0o200
    path.chmod(0o600)
    assert np.load(path).shape == (3, 2, 169)


@pytest.mark.skipif(os.name != "posix", reason="POSIX file modes")
def test_read_only_array_is_not_replaced(tmp_path):
    path = tmp_path / "prediction_hamiltonian.npy"
    np.save(path, [42.])
    path.chmod(0o444)
    with pytest.raises(PermissionError):
        export(tmp_path)
    np.testing.assert_array_equal(np.load(path), [42.])
    assert stat.S_IMODE(path.stat().st_mode) == 0o444


@pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="uses POSIX fork")
def test_reference_and_legacy_exports_exclude_concurrent_writers(tmp_path):
    ctx = multiprocessing.get_context("fork")
    writing, resume = ctx.Event(), ctx.Event()

    def reference_writer():
        save = np.save

        def pause(stream, values, *args, **kwargs):
            writing.set()
            assert resume.wait(20)
            return save(stream, values, *args, **kwargs)

        np.save = pause
        export(tmp_path, labelled=True)

    process = ctx.Process(target=reference_writer)
    process.start()
    try:
        assert writing.wait(20)
        with pytest.raises(RuntimeError, match="export"):
            export(tmp_path, reference=False, labelled=True)
    finally:
        resume.set()
        process.join(20)
        if process.is_alive():
            process.terminate()
            process.join()
    assert process.exitcode == 0
    # Once the writer exits, a legacy retry can publish its own target safely.
    export(tmp_path, reference=False, labelled=True)
    export(tmp_path)
    assert np.load(tmp_path / "target_hamiltonian.npy")[0, 0, 0] == 7.
