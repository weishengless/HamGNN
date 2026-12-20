# SPDX-License-Identifier: GPL-3.0-only
"""Protect externally modified arrays when two operations share a filesystem timestamp."""
import hashlib
import json
import os
import stat
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hamgnn.utils import export_files as export


def publish(directory, labelled, interrupt=False):
    with export.staged_test_export(directory, reference=True) as stage:
        (stage / "prediction_hamiltonian.npy").write_bytes(b"current")
        if labelled:
            (stage / "target_hamiltonian.npy").write_bytes(b"fixture")
        if interrupt:
            (stage / "reference_units.npz").write_bytes(b"units")


def freeze_ctime(monkeypatch, target, before):
    """Pin only ctime, including on open descriptors. Do not change mode, size or content."""
    lstat, fstat = Path.lstat, os.fstat

    def pin(info):
        if (info.st_dev, info.st_ino) != (before.st_dev, before.st_ino):
            return info
        attrs = {k: getattr(info, k) for k in dir(info) if k.startswith("st_")}
        attrs["st_ctime_ns"] = before.st_ctime_ns
        return SimpleNamespace(**attrs)

    monkeypatch.setattr(Path, "lstat", lambda path: pin(lstat(path)) if path == target else lstat(path))
    monkeypatch.setattr(os, "fstat", lambda fd: pin(fstat(fd)))


@pytest.mark.parametrize("interrupted", [False, True])
@pytest.mark.parametrize("edit", ["unchanged", "read_only", "execute", "same_length"])
@pytest.mark.skipif(os.name != "posix", reason="POSIX mode changes")
def test_cleanup_same_ctime(tmp_path, monkeypatch, interrupted, edit):
    target = tmp_path / "target_hamiltonian.npy"
    if interrupted:
        replace = os.replace

        def fail_units(src, dst):
            if Path(dst).name == "reference_units.npz":
                raise InterruptedError("before units")
            return replace(src, dst)

        with monkeypatch.context() as fault, pytest.raises(InterruptedError, match="before units"):
            fault.setattr(os, "replace", fail_units)
            publish(tmp_path, True, interrupt=True)
    else:
        publish(tmp_path, True)
    before = target.stat()
    if edit == "read_only":
        target.chmod(0o444)
    elif edit == "execute":
        target.chmod(stat.S_IMODE(before.st_mode) ^ stat.S_IXUSR)
    elif edit == "same_length":
        target.write_bytes(b"changed")
        os.utime(target, ns=(before.st_atime_ns, before.st_mtime_ns))
    expected, mode = target.read_bytes(), target.stat().st_mode
    with monkeypatch.context() as control:
        freeze_ctime(control, target, before)
        publish(tmp_path, False)
    if edit == "unchanged":
        assert not target.exists()
    else:
        assert target.is_file()
        assert target.read_bytes() == expected
        assert target.stat().st_mode == mode


def test_metadata_only_array_record_does_not_authorize_removal(tmp_path):
    target = tmp_path / "target_hamiltonian.npy"
    target.write_bytes(b"old run")
    info = target.stat()
    key = [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]
    (tmp_path / ".hamgnn-reference-exports.json").write_text(json.dumps({"arrays": {target.name: key}}))
    publish(tmp_path, False)
    assert target.read_bytes() == b"old run"


def test_reference_stream_has_complete_digest_without_reopening_current_outputs(tmp_path, monkeypatch):
    from test_reference_refresh import export as model_export

    checked = []
    verify = export._verified_digest

    def watch(path, expected):
        checked.append(path.name)
        return verify(path, expected)

    monkeypatch.setattr(export, "_verified_digest", watch)

    model_export(tmp_path, labelled=True, bands=True)
    assert checked == []
    manifest = json.loads((tmp_path / ".hamgnn-reference-exports.json").read_text())
    for name, item in manifest["arrays"].items():
        assert item["sha256"] == hashlib.sha256((tmp_path / name).read_bytes()).hexdigest()
    model_export(tmp_path, labelled=True, bands=True)
    assert checked == []
    model_export(tmp_path)
    obsolete = set(manifest["arrays"]) - {"prediction_hamiltonian.npy"}
    assert set(checked) == obsolete
    assert len(checked) == len(obsolete)


def test_preserve_unreadable_candidate(tmp_path, monkeypatch):
    publish(tmp_path, True)
    target = tmp_path / "target_hamiltonian.npy"
    original = os.open

    def cannot_read(path, *args, **kwargs):
        if Path(path) == target:
            raise PermissionError("fixture")
        return original(path, *args, **kwargs)

    monkeypatch.setattr(os, "open", cannot_read)
    publish(tmp_path, False)
    assert target.read_bytes() == b"fixture"


@pytest.mark.parametrize("values", [
    np.empty((0, 4)),
    np.arange(12, dtype=">f8").reshape(4, 3),
    np.asfortranarray(np.arange(12).reshape(4, 3)),
    np.arange(30, dtype=np.float32)[::3],
    np.zeros(2**21 + 1, dtype=np.float64),
], ids=["empty", "C", "Fortran", "strided", "multichunk"])
def test_save_stream_covers_header_and_payload(tmp_path, values):
    path = tmp_path / "prediction_hamiltonian.npy"
    digests = {}
    with export.array_file(path, digests) as stream:
        np.save(stream, values)
    assert digests[path.name] == hashlib.sha256(path.read_bytes()).hexdigest()
    np.testing.assert_array_equal(np.load(path), values)


def test_candidate_read_io_failure_can_be_retried(tmp_path, monkeypatch):
    publish(tmp_path, True)
    target = tmp_path / "target_hamiltonian.npy"
    original = os.read
    ino = target.stat().st_ino

    def error(fd, n):
        if os.fstat(fd).st_ino == ino:
            raise OSError("read failed")
        return original(fd, n)

    with monkeypatch.context() as fault:
        fault.setattr(os, "read", error)
        with pytest.raises(OSError, match="read failed"):
            publish(tmp_path, False)
    assert target.exists()
    publish(tmp_path, False)
    assert not target.exists()


def test_replacement_during_content_check_survives(tmp_path, monkeypatch):
    publish(tmp_path, True)
    target = tmp_path / "target_hamiltonian.npy"
    original = os.read
    ino = target.stat().st_ino
    other = tmp_path / "unrelated"
    other.write_bytes(target.read_bytes())

    def swap(fd, n):
        data = original(fd, n)
        if other.exists() and os.fstat(fd).st_ino == ino:
            os.replace(other, target)
        return data

    monkeypatch.setattr(os, "read", swap)
    publish(tmp_path, False)
    assert target.is_file()
    assert target.stat().st_ino != ino


@pytest.mark.parametrize("restore", [False, True])
def test_reused_digests(tmp_path, monkeypatch, restore):
    cache = {}
    target = tmp_path / "target_hamiltonian.npy"
    first, second = np.array([11]), np.array([22])
    for values in (first, second):
        with export.staged_test_export(tmp_path, reference=True, digests=cache) as stage:
            np.save(stage / target.name, values)

    if restore:
        # An external edit back to the first value must not match a stale digest.
        before = target.stat()
        np.save(target, first)
        os.utime(target, ns=(before.st_atime_ns, before.st_mtime_ns))
        freeze_ctime(monkeypatch, target, before)

    publish(tmp_path, False)
    assert target.exists() == restore
    if restore:
        np.testing.assert_array_equal(np.load(target), first)
