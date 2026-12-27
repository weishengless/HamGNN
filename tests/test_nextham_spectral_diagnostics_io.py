# SPDX-License-Identifier: GPL-3.0-only
"""Committed k-pair interoperability and malformed-input regressions."""
import hashlib
import json

import numpy as np
import pytest

from examples.nextham_spectral_diagnostics import main, synthetic_case
from hamgnn.models.nextham.spectral_diagnostics import load_kpair


def _publish(folder, arrays=None, **fields):
    target, prediction, s, n = synthetic_case("fixture")
    npz = folder / "sample.npz"
    marker = npz.with_suffix(".json")
    payload = dict(H_ref=target, H_pred=prediction, S=s) if arrays is None else arrays
    np.savez(npz, **payload)
    meta = dict(schema="nhg-kpair-v1", panel="synthetic", parent_id="p0", frame_id="f0",
                split="val", model_id="fixture", seed_id="s0", checkpoint_id="analytic",
                k_frac=[0, 0, 0], occupied=n, unit="eV", spin_order=["up", "down"],
                phase="+2pi", basis_id="two_orbital_v1",
                npz_sha256=hashlib.sha256(npz.read_bytes()).hexdigest())
    meta.update(fields)
    # The marker must never be visible until the NPZ is complete.
    temporary = marker.with_suffix(".pending")
    temporary.write_text(json.dumps(meta), encoding="utf-8")
    temporary.replace(marker)
    return marker


def test_kpair_analytic_cli_round_trip(tmp_path):
    marker = _publish(tmp_path)
    path = tmp_path / "report.json"
    main(["--kpair", str(marker), "--output", str(path)])
    report = json.loads(path.read_text())
    assert report["input"] == json.loads(marker.read_text())
    results = report["diagnostics"]
    assert results["predicted_levels_ev"] == pytest.approx([-2, -1, 1, 2])
    row = results["rows"]["D0"]
    assert row["spin_up"] == 1 and row["gap_ev"] == pytest.approx(2.)
    assert row["margin_ev"] == pytest.approx(2.)
    assert row["window"]["mae_ev"] == 0.
    assert row["leakage"]["states"] < 1e-24
    with pytest.raises(FileExistsError):
        main(["--case", "plus", "--output", str(path)])


def test_complex_kpair_does_not_change_basis_or_phase(tmp_path):
    t, h, s, _ = synthetic_case("fixture")
    u = np.diag([1., 1j])
    arrays = dict(H_ref=u @ t @ u.conj().T, H_pred=u @ h @ u.conj().T, S=u @ s @ u.conj().T)
    meta, *loaded = load_kpair(_publish(tmp_path, arrays, k_frac=[.25, 0, 0]))
    assert meta["k_frac"] == [.25, 0, 0]
    for original, result in zip(arrays.values(), loaded):
        assert result.dtype == np.complex128
        np.testing.assert_array_equal(original, result)


@pytest.mark.parametrize("change", [
    {"spin_order": ["down", "up"]}, {"phase": "-2pi"}, {"schema": "v2"},
    {"unit": "Hartree"}, {"occupied": True}, {"occupied": 4}, {"basis_id": ""},
    {"k_frac": [0, 0]}, {"k_frac": [False, 0, 0]}, {"k_frac": [0, 0, np.inf]},
    {"frame_id": 1}, {"model_id": None}, {"split": "test"}, {"panel": "private"},
    {"npz_sha256": "F" * 64},
])
def test_incompatible_kpair_metadata(tmp_path, change):
    with pytest.raises(ValueError):
        load_kpair(_publish(tmp_path, **change))


def test_never_read_payload_before_digest_or_publication(tmp_path, monkeypatch):
    marker = _publish(tmp_path)
    with pytest.raises(ValueError, match="published"):
        load_kpair(marker.with_suffix(".npz"))
    marker.with_suffix(".npz").write_bytes(b"unfinished")
    monkeypatch.setattr(np, "load", lambda *a, **kw: pytest.fail("opened unchecked NPZ"))
    with pytest.raises(ValueError, match="mismatch"):
        load_kpair(marker)
    marker.write_text('{"phase":"-2pi",' + marker.read_text()[1:])
    with pytest.raises(ValueError, match="duplicate"):
        load_kpair(marker)


@pytest.mark.parametrize("bad", ["extra", "missing", "object", "float32", "nan", "spin", "metric"])
def test_malformed_npz(tmp_path, bad):
    t, h, s, _ = synthetic_case("fixture")
    arrays = dict(H_ref=t, H_pred=h, S=s)
    if bad == "extra":
        arrays["private"] = np.ones(2)
    elif bad == "missing":
        del arrays["H_ref"]
    elif bad == "object":
        arrays["S"] = s.astype(object)
    elif bad == "float32":
        arrays["H_pred"] = h.astype(np.float32)
    elif bad == "nan":
        s[1, 1] = np.nan
    elif bad == "spin":
        arrays["H_pred"] = h[:1]
    elif bad == "metric":
        arrays["S"] = s[:, :1]
    with pytest.raises(ValueError):
        load_kpair(_publish(tmp_path, arrays))
