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


def _identity(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if stat.S_ISREG(info.st_mode):
        return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]
    return None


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


def _owned_arrays(directory, record):
    owned = {}
    pending = record.get("pending", {})
    for name in _MANAGED:
        current = _identity(directory / name)
        if current is None:
            continue
        # A rename may change ctime. Until publication finishes, also recognize
        # the staged inode, size and mtime recorded before the first rename.
        if current == record.get("arrays", {}).get(name) or (
                isinstance(pending, dict) and current[:4] == pending.get(name)):
            owned[name] = current
    return owned


def _write_manifest(stage, manifest, **record):
    temp = stage / manifest.name
    temp.write_text(json.dumps(record), encoding="utf-8")
    _prepare_replacement(temp, manifest)
    os.replace(temp, manifest)


def _publish(directory, stage, reference):
    manifest = directory / ".hamgnn-reference-exports.json"
    previous = _read_manifest(manifest)
    # Finish and check the whole run before changing any existing array.
    files = sorted(stage.iterdir(), key=lambda p: p.name == "reference_units.npz")
    for path in files:
        _prepare_replacement(path, directory / path.name)
    if reference:
        owned = _owned_arrays(directory, previous)
        pending = {p.name: _identity(p)[:4] for p in files if p.name in _MANAGED}
        # Keep old ownership until all replacements and deletions succeed.
        # On interruption the next run can identify either version of a file.
        _write_manifest(stage, manifest, arrays=owned, pending=pending)

    for path in files:
        os.replace(path, directory / path.name)
    if not reference:
        if previous:
            manifest.unlink(missing_ok=True)
        return

    for name in owned.keys() - pending.keys():
        path = directory / name
        if _identity(path) == owned[name]:
            path.unlink(missing_ok=True)
    # A non-cooperating writer could have replaced a path during publication.
    # Only adopt entries that actually came from this run's staging directory.
    current = _owned_arrays(directory, {"pending": pending})
    _write_manifest(stage, manifest, arrays=current)


@contextmanager
def staged_test_export(directory: Path, *, reference: bool):
    """Serialize exporters, stage on the same filesystem, then replace entries."""
    with _exclusive_writer(directory), TemporaryDirectory(dir=directory, prefix=".hamgnn-") as tmp:
        stage = Path(tmp)
        yield stage
        _publish(directory, stage, reference)
