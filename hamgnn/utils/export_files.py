# SPDX-License-Identifier: GPL-3.0-only
"""Stage test arrays and coordinate reference and legacy writers."""
import json
import os
import stat
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory


_MANAGED = {
    f"{prefix}_{field}.npy"
    for prefix in ("prediction", "target")
    for field in ("hamiltonian", "band_energy", "band_gap")
} | {"prediction_band_offsets.npy", "prediction_k_vecs.npy"}


@contextmanager
def _exclusive_writer(directory):
    """A second test job must not publish into a writer's ownership scan."""
    if os.name == "nt":
        import msvcrt
        # Leave the lock file in place. Closing the handle releases the lock.
        with (directory / ".hamgnn-export.lock").open("a+b") as handle:
            handle.seek(0)
            try:
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as exc:
                raise RuntimeError(f"Cannot lock test export directory {directory}") from exc
            yield
    else:
        import fcntl
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(f"Another export is writing to {directory}") from exc
            yield
        finally:
            os.close(fd)


def _stat_key(info):
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def _identity(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if stat.S_ISREG(info.st_mode):
        return _stat_key(info)
    return None


def _rename_key(info):
    # A rename can change ctime. Check the staged file before recording its final ctime.
    return (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns,
            info.st_mode, info.st_uid, info.st_gid)


def _prepare_replacement(source, destination):
    """New files use the creation umask. Never follow an output symlink."""
    try:
        mode = destination.lstat().st_mode
    except FileNotFoundError:
        return
    if stat.S_ISLNK(mode):
        return
    if not stat.S_ISREG(mode):
        raise OSError(f"Expected a regular export file at {destination}")
    if not mode & 0o222 or not os.access(destination, os.W_OK):
        raise PermissionError(f"Read-only export file {destination}")
    source.chmod(mode & 0o777)


def _read_manifest(path):
    if _identity(path) is not None:
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            return {}
        if isinstance(record, dict) and isinstance(record.get("arrays"), dict):
            return record
    return {}


def _write_manifest(stage, manifest, arrays):
    temp = stage / manifest.name
    temp.write_text(json.dumps({"arrays": arrays}), encoding="utf-8")
    _prepare_replacement(temp, manifest)
    os.replace(temp, manifest)


def _publish(directory, stage, reference):
    manifest = directory / ".hamgnn-reference-exports.json"
    previous = _read_manifest(manifest)
    # Finish and check the whole run before changing any existing array.
    files = sorted(stage.iterdir(), key=lambda p: p.name == "reference_units.npz")
    for path in files:
        _prepare_replacement(path, directory / path.name)
    if not reference:
        for path in files:
            os.replace(path, directory / path.name)
        if previous:
            manifest.unlink(missing_ok=True)
        return

    # Only completed records can authorize cleanup. Check that we can publish
    # the manifest before replacing any array, and retain old entries until cleanup.
    recorded = previous.get("arrays", {})
    owned = {name: recorded[name] for name in _MANAGED & recorded.keys()
             if recorded[name] is not None and _identity(directory / name) == recorded[name]}
    obsolete = owned.keys() - {p.name for p in files}
    _write_manifest(stage, manifest, owned)

    for path in files:
        destination = directory / path.name
        if path.name not in _MANAGED:
            os.replace(path, destination)
            continue

        staged = path.lstat()
        os.replace(path, destination)
        # Record each replacement before moving on. A hard stop in this gap
        # leaves one unconfirmed file, which a retry will conservatively keep.
        published = destination.lstat()
        if _rename_key(published) == _rename_key(staged):
            owned[path.name] = _stat_key(published)
            _write_manifest(stage, manifest, owned)

    for name in obsolete:
        path = directory / name
        expected = owned.pop(name)
        if _identity(path) == expected:
            path.unlink(missing_ok=True)
    if obsolete:
        _write_manifest(stage, manifest, owned)


@contextmanager
def staged_test_export(directory: Path, *, reference: bool):
    """Serialize exporters, stage on the same filesystem, then replace entries."""
    with _exclusive_writer(directory), TemporaryDirectory(dir=directory, prefix=".hamgnn-") as tmp:
        stage = Path(tmp)
        yield stage
        _publish(directory, stage, reference)
