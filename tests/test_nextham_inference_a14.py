# SPDX-License-Identifier: GPL-3.0-only
"""Exercise the anonymous A14 gate using only generated rows and independent pins."""
import hashlib
import json

import pytest

from hamgnn.models.nextham.a14 import preflight_a14
from hamgnn.models.nextham.records import frame_fields


def roster():
    return [dict(schema="nhg-frame-v1", data_version="mock-v2", panel="synthetic",
                 parent_id=f"p{i//5}", frame_id=f"f{i}", block_id=f"b{i//5}", duplicate_id=None,
                 approved_development=True, historical_role="development", split="regression",
                 exposure="seen", label_exposure="seen", eligible_structure=True,
                 eligible_inference=True, eligible_matrix=True, eligible_spectrum=True,
                 eligible_independent=False, reason_codes=["PRIOR_DEV"]) for i in range(40)]


def save_rows(path, rows):
    path.write_bytes(b"".join((json.dumps(r, sort_keys=True) + "\n").encode() for r in rows))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def authorize(path, pin, **opts):
    values = dict(manifest_sha256=pin, data_version="mock-v2", panel="synthetic",
                  frame_ids=["f8", "f0"], operation="spectrum")
    return preflight_a14(path, **dict(values, **opts))


def test_preflight_checks_original_bytes_then_subsets(tmp_path):
    p = tmp_path / "approved"
    rows = roster()
    pin = save_rows(p, rows)
    before = p.read_bytes()
    selected = authorize(p, pin)
    assert list(selected) == ["f8", "f0"] and p.read_bytes() == before
    assert selected["f8"]["dataset_id"] == "mock-v2"
    assert "data_version" not in selected["f8"]
    assert selected["f0"]["parent_id"] == "p0" and selected["f8"]["parent_id"] == "p1"
    for change in (dict(data_version="other"), dict(frame_ids=[]), dict(frame_ids=["missing"]),
                   dict(frame_ids=["f0", "f0"]), dict(operation="typo")):
        with pytest.raises(ValueError):
            authorize(p, pin, **change)
    for changed in (before.replace(b"\n", b"\r\n"), before + b" ", b"malformed"):
        p.write_bytes(changed)
        with pytest.raises(ValueError, match="SHA-256"):
            authorize(p, pin)


@pytest.mark.parametrize("bad", [
    dict(frame_id="f8"), dict(frame_id="../x"), dict(parent_id="ninth"), dict(block_id=""),
    dict(data_version="wrong"), dict(dataset_id="other"), dict(dataset_id="mock-v2"),
    dict(approved_development=False), dict(approved_development=1), dict(historical_role="train"),
    dict(split="test"), dict(split="val"), dict(exposure="unknown"), dict(label_exposure="unknown"),
    dict(eligible_independent=True), dict(eligible_structure=False), dict(eligible_spectrum=False),
    dict(eligible_matrix=False), dict(eligible_spectrum=1), dict(reason_codes=["bad/path"]),
    dict(reason_codes=["REPEAT", "REPEAT"]), dict(graph="private"), dict(panel="alien"),
])
def test_invalid_unselected_member_cannot_be_skipped(tmp_path, bad):
    rows = roster()
    rows[-1].update(bad)
    path = tmp_path / "approved"
    with pytest.raises(ValueError):
        authorize(path, save_rows(path, rows))


def test_full_profile_and_operation_checks(tmp_path):
    rows = roster()
    path = tmp_path / "approved"
    for group in (rows[:-1], rows + [dict(rows[-1], frame_id="extra")],
                  [dict(r, parent_id="single") for r in rows]):
        with pytest.raises(ValueError):
            authorize(path, save_rows(path, group))
    rows[-1]["eligible_inference"] = False
    with pytest.raises(ValueError):
        authorize(path, save_rows(path, rows), operation="inference")
    rows[-1].update(eligible_inference=True, eligible_spectrum=False)
    assert authorize(path, save_rows(path, rows), operation="matrix")
    assert authorize(path, save_rows(path, rows), operation="inference")
    rows[-1]["eligible_matrix"] = False
    with pytest.raises(ValueError):
        authorize(path, save_rows(path, rows), operation="matrix")
    with pytest.raises(ValueError, match="preflight"):
        frame_fields(dict(rows[0], dataset_id="mock-v2"))


def test_duplicate_json_keys_fail_even_on_pinned_bytes(tmp_path):
    path = tmp_path / "approved"
    save_rows(path, roster())
    data = path.read_bytes().replace(b'"split":', b'"split":"test","split":', 1)
    path.write_bytes(data)
    with pytest.raises(ValueError, match="duplicate"):
        authorize(path, hashlib.sha256(data).hexdigest())


@pytest.mark.parametrize("conflict", [
    "OLD_TRAIN", "OLD_REGRESSION", "UNKNOWN_EXPOSURE", "UNRESOLVED_LINK",
    "UNRESOLVED_PROVENANCE", "INVALID_GEOMETRY", "H0_COPIED", "ORDER_UNVERIFIED",
    "SIGNED_INPUT_MISMATCH", "NO_VERIFIED_SCF_H", "UNCONVERGED", "SK_NOT_CHECKED",
    "NO_VERIFIED_PHYSICAL_S", "S_ASYMMETRY",
])
def test_approved_flags_cannot_override_incompatible_reasons(tmp_path, conflict):
    rows = roster()
    rows[-1]["reason_codes"].append(conflict)
    path = tmp_path / "roster"
    with pytest.raises(ValueError):
        authorize(path, save_rows(path, rows))


def test_profile_cannot_mix_panels_or_bypass_operation_prerequisites(tmp_path):
    path = tmp_path / "roster"
    for change, operation in ((dict(panel="impact"), "matrix"),
                              (dict(eligible_inference=False), "matrix"),
                              (dict(eligible_matrix=False, eligible_spectrum=False), "inference")):
        rows = roster()
        rows[-1].update(change)
        with pytest.raises(ValueError):
            authorize(path, save_rows(path, rows), operation=operation)
    rows = [dict(row, data_version="unversioned") for row in roster()]
    with pytest.raises(ValueError):
        authorize(path, save_rows(path, rows), data_version="unversioned")


def test_explicit_synthetic_expectations_do_not_shrink_the_impact_profile(tmp_path):
    row = roster()[0]
    path = tmp_path / "example"
    pin = save_rows(path, [row])
    options = dict(frames=1, parents=1, frame_ids=["f0"], panel="synthetic")
    assert authorize(path, pin, **options)["f0"]["dataset_id"] == "mock-v2"
    with pytest.raises(ValueError):
        authorize(path, pin, frame_ids=["f0"], panel="synthetic")
    negative = save_rows(path, [dict(row, eligible_spectrum=False)])
    with pytest.raises(ValueError, match="SHA-256"):
        authorize(path, pin, **options)
    with pytest.raises(ValueError, match="spectrum"):
        authorize(path, negative, **options)
    assert authorize(path, negative, operation="matrix", **options)
    impact = save_rows(path, [dict(row, panel="impact")])
    with pytest.raises(ValueError, match="40"):
        authorize(path, impact, **dict(options, panel="impact"))
