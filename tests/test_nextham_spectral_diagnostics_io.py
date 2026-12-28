# SPDX-License-Identifier: GPL-3.0-only
"""Committed k-pair interoperability and malformed-input regressions."""
import hashlib
import json
import os

import numpy as np
import pytest

from examples.nextham_spectral_diagnostics import main, synthetic_case
from hamgnn.models.nextham.spectral_diagnostics import load_kpair, load_scored_kpair


def _publish(folder, arrays=None, *, scored=False, **fields):
    target, prediction, s, n = synthetic_case("fixture")
    npz = folder / "sample.npz"
    marker = npz.with_suffix(".json")
    payload = dict(H_ref=target, H_pred=prediction, S=s) if arrays is None else arrays
    with npz.open("xb") as stream:
        np.savez(stream, **payload)
    meta = dict(schema="nhg-kpair-v1", panel="synthetic", parent_id="p0", frame_id="f0",
                split="val", model_id="fixture", seed_id="s0", checkpoint_id="analytic",
                k_frac=[0, 0, 0], occupied=n, unit="eV", spin_order=["up", "down"],
                phase="+2pi", basis_id="two_orbital_v1",
                npz_sha256=hashlib.sha256(npz.read_bytes()).hexdigest())
    meta.update(fields)
    if scored:
        meta["record_sha256"] = _canonical(meta)
    # The marker must never be visible until the NPZ is complete.
    temporary = marker.with_suffix(".pending")
    temporary.write_text(json.dumps(meta), encoding="utf-8")
    os.link(temporary, marker)
    return marker


def test_kpair_analytic_cli_round_trip(tmp_path):
    marker = _publish(tmp_path)
    path = tmp_path / "report.json"
    main(["--kpair", str(marker), "--output", str(path)])
    report = json.loads(path.read_text())
    assert report["input"] == json.loads(marker.read_text())
    assert report["verification"] == dict(verified=False, status="legacy_unverified")
    assert report["score_comparison"]["status"] == "not_checked"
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


# This builder knows only the interchange contract. It does not call a reader
# helper to create its expected digests, or require the B branch at import time.
def _canonical(meta):
    body = {key: value for key, value in meta.items() if key != "record_sha256"}
    encoded = json.dumps(body, separators=(",", ":"), ensure_ascii=True,
                         allow_nan=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _replace(marker, meta, *, reseal=False):
    if reseal:
        meta["record_sha256"] = _canonical(meta)
    marker.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def _scored(folder, arrays=None, **fields):
    if arrays is None:
        h = np.stack((np.diag([-2., 1.]), np.diag([-1., 2.])))
        arrays = dict(H_ref=h, H_pred=h, S=np.eye(2))
    params = dict(dataset_id="sample-v1", exposure="seen", eligible_spectrum=True,
                  degeneracy_tol_ev=1e-8, prediction_sha256="a" * 64, label_sha256="b" * 64,
                  seed_id="B1")
    params.update(fields)
    marker = _publish(folder, arrays, scored=True, **params)
    return marker, json.loads(marker.read_text())


def _receipt(meta):
    row = {k: meta[k] for k in ("dataset_id", "panel", "parent_id", "frame_id", "model_id",
                               "seed_id", "checkpoint_id", "split", "exposure", "basis_id",
                               "prediction_sha256", "label_sha256", "eligible_spectrum")}
    point = {k: meta[k] for k in ("k_frac", "npz_sha256", "record_sha256")}
    spectrum = dict(status="ok", occupied=meta["occupied"], points=[point],
                    degeneracy_tol_ev=meta["degeneracy_tol_ev"])
    intent = dict(row, occupied=meta["occupied"], k_frac=point["k_frac"],
                  degeneracy_tol_ev=meta["degeneracy_tol_ev"])
    score = dict(row, schema="nhg-score-v1", eligible_matrix=True, reason_codes=[],
                 init_seed=19, order_seed=23, spectrum=spectrum)
    return score, intent


def _freeze(folder, *rows):
    file = folder / "frames.jsonl"
    payload = "".join(json.dumps(row) + "\n" for row in rows).encode()
    file.write_bytes(payload)
    return dict(receipt=file, receipt_sha256=hashlib.sha256(payload).hexdigest())


def test_verified_status_and_legacy_downgrade(tmp_path):
    marker, meta = _scored(tmp_path, note="Γ")
    score, intent = _receipt(meta)
    trusted = _freeze(tmp_path, score)
    digest = score["spectrum"]["points"][0]["record_sha256"]
    # The incident record uses S=I, independently of the older overlap fixture.
    assert load_kpair(marker, expected_record_sha256=digest).verified
    assert not load_kpair(marker).verified
    intent_file = tmp_path / "intent.json"
    intent_file.write_text(json.dumps(intent))
    for i, (args, expected) in enumerate([
        ([], "self_checked_unverified"),
        (["--expected-record-sha256", digest], "receipt_verified"),
        (["--score-receipt", str(trusted["receipt"]), "--receipt-sha256",
          trusted["receipt_sha256"], "--intent", str(intent_file)], "receipt_verified"),
    ]):
        output = tmp_path / f"score{i}.json"
        main(["--kpair", str(marker), "--output", str(output)] + args)
        result = json.loads(output.read_text())
        assert result["input"] == {k: v for k, v in meta.items() if k != "note"}
        assert result["verification"] == dict(status=expected, verified=bool(args))
        assert result["score_comparison"]["status"] == "not_checked"
        row = result["diagnostics"]["rows"]["D0"]
        assert row["gap_ev"] == row["margin_ev"] == 2.
        assert row["spin_up"] == 1 and row["leakage"]["states"] == 0.
    for key in ("dataset_id", "exposure", "eligible_spectrum", "degeneracy_tol_ev",
                "prediction_sha256", "label_sha256", "record_sha256"):
        del meta[key]
    _replace(marker, meta)
    assert load_kpair(marker).verification == "legacy_unverified"
    with pytest.raises(ValueError, match="legacy"):
        load_kpair(marker, expected_record_sha256=digest)


@pytest.mark.parametrize("field,value", [
    ("occupied", 1), ("k_frac", [.173, 0, 0]), ("dataset_id", "other"),
    ("basis_id", "other-order"), ("prediction_sha256", "7"*64), ("label_sha256", "6"*64),
    ("frame_id", "f1"), ("model_id", "peer"), ("seed_id", "B2"), ("parent_id", "p1"),
    ("split", "train"), ("exposure", "unknown"), ("checkpoint_id", "other"),
    ("note", "changed"), ("npz_sha256", "c"*64),
])
def test_metadata_mutation_and_self_reseal_fail_before_payload(tmp_path, field, value):
    marker, meta = _scored(tmp_path)
    expected = meta["record_sha256"]
    # With the payload unavailable a late integrity check would raise FileNotFoundError.
    marker.with_suffix(".npz").rename(tmp_path / "unavailable")
    meta[field] = value
    _replace(marker, meta)
    for options in ({}, {"expected_record_sha256": expected}):
        with pytest.raises(ValueError, match="internal record_sha256"):
            load_kpair(marker, **options)
    _replace(marker, meta, reseal=True)
    with pytest.raises(ValueError, match="expected_record_sha256"):
        load_kpair(marker, expected_record_sha256=expected)


@pytest.mark.parametrize("missing", [
    "dataset_id", "exposure", "eligible_spectrum", "degeneracy_tol_ev",
    "prediction_sha256", "label_sha256", "record_sha256",
])
def test_partial_extension_is_never_legacy(tmp_path, missing):
    marker, meta = _scored(tmp_path)
    del meta[missing]
    _replace(marker, meta)
    with pytest.raises(ValueError, match="partial"):
        load_kpair(marker)


@pytest.mark.parametrize("fields", [
    {"dataset_id": ""}, {"dataset_id": "../other"}, {"exposure": "hidden"}, {"eligible_spectrum": 1},
    {"eligible_spectrum": False}, {"degeneracy_tol_ev": "1e-8"}, {"degeneracy_tol_ev": 1e-6},
    {"prediction_sha256": "abc"}, {"label_sha256": "B"*64}, {"seed_id": 19},
])
def test_internally_signed_but_unsupported_scored_record(tmp_path, fields):
    marker, meta = _scored(tmp_path, **fields)
    for options in ({}, {"expected_record_sha256": meta["record_sha256"]}):
        with pytest.raises(ValueError):
            load_kpair(marker, **options)


def test_distinct_valid_pairs_cannot_be_swapped(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    a, left = _scored(tmp_path / "a", k_frac=[.173, 0, 0])
    b, right = _scored(tmp_path / "b", k_frac=[-.173, 0, 0])
    assert left["npz_sha256"] == right["npz_sha256"]
    for marker, expected, other in ((a, left, right), (b, right, left)):
        assert load_kpair(marker, expected_record_sha256=expected["record_sha256"]).verified
        with pytest.raises(ValueError, match="expected_record"):
            load_kpair(marker, expected_record_sha256=other["record_sha256"])


@pytest.mark.parametrize("name", ["H_ref", "H_pred", "S"])
@pytest.mark.parametrize("defect", [1e-10, 5e-10])
def test_absolute_hermiticity_at_file_boundary(tmp_path, name, defect):
    t, h, s, _ = synthetic_case("fixture")
    arrays = {k: v.astype(complex) for k, v in dict(H_ref=t, H_pred=h, S=s).items()}
    # An imaginary component tests conjugation and avoids cancellation in the defect.
    arrays[name][..., 0, 1] += 1j * defect
    marker, meta = _scored(tmp_path, arrays)
    if defect > 1e-10:
        with pytest.raises(ValueError, match="Hermiticity"):
            load_kpair(marker, expected_record_sha256=meta["record_sha256"])
    else:
        pair = load_kpair(marker, expected_record_sha256=meta["record_sha256"])
        np.testing.assert_array_equal(dict(zip(arrays, list(pair)[1:]))[name], arrays[name])


def test_verified_payload_change_fails_before_decoding(tmp_path, monkeypatch):
    marker, meta = _scored(tmp_path)
    marker.with_suffix(".npz").write_bytes(b"changed bytes")
    monkeypatch.setattr(np, "load", lambda *a, **kw: pytest.fail("decoded a modified NPZ"))
    with pytest.raises(ValueError, match="npz_sha256 mismatch"):
        load_kpair(marker, expected_record_sha256=meta["record_sha256"])


def test_select_receipt_by_intent_and_reject_an_ambiguous_join(tmp_path):
    marker, meta = _scored(tmp_path)
    score, intent = _receipt(meta)
    different = dict(score, seed_id="B2")
    # Both rows have the same numeric initialization and ordering seeds.
    verified = load_scored_kpair(marker, intent=intent, **_freeze(tmp_path, different, score))
    assert verified.verified
    with pytest.raises(ValueError, match="no matching"):
        load_scored_kpair(marker, intent=intent, **_freeze(tmp_path, different))
    with pytest.raises(ValueError, match="duplicate"):
        load_scored_kpair(marker, intent=intent, **_freeze(tmp_path, score, score))
    with pytest.raises(ValueError, match="duplicate"):
        load_scored_kpair(marker, intent=intent, **_freeze(tmp_path, score, dict(score, parent_id="alt")))
    score["spectrum"]["points"] *= 2
    with pytest.raises(ValueError, match="duplicate"):
        load_scored_kpair(marker, intent=intent, **_freeze(tmp_path, score))


@pytest.mark.parametrize("key,other", [
    ("dataset_id", "other"), ("panel", "impact"), ("split", "train"), ("exposure", "unknown"),
    ("parent_id", "p1"), ("frame_id", "f1"), ("model_id", "other"), ("seed_id", "23"),
    ("checkpoint_id", "alt"), ("basis_id", "reordered"), ("occupied", 1), ("k_frac", [.1, 0, 0]),
    ("label_sha256", "9"*64), ("prediction_sha256", "8"*64), ("degeneracy_tol_ev", 1e-6),
    ("eligible_spectrum", False),
])
def test_external_intent_must_match_every_operand(tmp_path, key, other):
    marker, meta = _scored(tmp_path)
    score, intent = _receipt(meta)
    intent[key] = other
    with pytest.raises(ValueError):
        load_scored_kpair(marker, intent=intent, **_freeze(tmp_path, score))


def test_receipt_operand_check_is_independent_of_pair_digest(tmp_path):
    marker, meta = _scored(tmp_path)
    score, intent = _receipt(meta)
    score["label_sha256"] = intent["label_sha256"] = "0" * 64
    frozen = _freeze(tmp_path, score)
    with pytest.raises(ValueError, match="receipt mismatch for label_sha256"):
        load_scored_kpair(marker, intent=intent, **frozen)
    frozen["receipt"].write_bytes(b"invalid")
    with pytest.raises(ValueError, match="frozen score receipt digest"):
        load_scored_kpair(marker, intent=intent, **frozen)
    with pytest.raises(ValueError, match="independent"):
        load_scored_kpair(marker, intent=marker, **frozen)


def test_duplicate_nested_json_key_and_partial_cli(tmp_path):
    marker, _ = _scored(tmp_path)
    text = marker.read_text().replace("{", '{"extra":{"id":1,"id":2},', 1)
    marker.write_text(text)
    with pytest.raises(ValueError, match="duplicate"):
        load_kpair(marker)
    for args in (["--expected-record-sha256", "9"*64],
                 ["--kpair", str(marker), "--score-receipt", "incomplete"]):
        with pytest.raises(SystemExit, match="2"):
            main(args)


def test_identity_overlap_filling_attack_changes_gap_only_in_unverified_legacy_mode(tmp_path):
    from hamgnn.models.nextham.spectral_diagnostics import diagnose

    h = np.stack([np.diag([-2., 1.]), np.diag([-1., 2.])])
    marker = _publish(tmp_path, dict(H_ref=h, H_pred=h, S=np.eye(2)))
    original = json.loads(marker.read_text())
    for n, gap in ((2, 2.), (1, 1.)):
        _replace(marker, dict(original, occupied=n))
        pair = load_kpair(marker)
        assert not pair.verified
        assert pair.metadata["npz_sha256"] == original["npz_sha256"]
        assert diagnose(*pair[1:], occupied=pair[0]["occupied"])["rows"]["D0"]["gap_ev"] == gap
        with pytest.raises(ValueError, match="legacy"):
            load_kpair(marker, expected_record_sha256="e" * 64)


def test_complex_scored_pair_with_both_k_signs_and_translated_self_image(tmp_path):
    import scipy.linalg as la
    import torch
    from torch_geometric.data import Data

    from hamgnn.models.nextham.reciprocal import assemble_pair
    from hamgnn.models.nextham.spectral_diagnostics import diagnose

    graph = Data(z=torch.tensor([1, 2]), reference_unit="eV",
                 reference_orbitals=torch.ones(2, 1, dtype=torch.bool),
                 edge_index=torch.tensor([[0, 1, 0, 0], [1, 0, 0, 0]]),
                 cell_shift=torch.tensor([[1, 0, 0], [-1, 0, 0], [1, 0, 0], [-1, 0, 0]]),
                 inv_edge_idx=torch.tensor([1, 0, 3, 2]),
                 Son=torch.ones(2, 1, dtype=torch.double),
                 Soff=torch.tensor([[.15], [.15], [.03], [.03]], dtype=torch.double))
    h = torch.tensor([[-2., -1.], [1., 2.], [.5, .1], [.5, .1],
                      [.2, -.1], [.2, -.1]], dtype=torch.double).unsqueeze(-1)
    p = h.clone()
    p[2:4, 0] += .2
    pairs = []
    for k in (.173, -.173):
        folder = tmp_path / str(k)
        folder.mkdir()
        matrices = assemble_pair(graph, h, p, [k, 0., 0.])
        arrays = {key: a.numpy() for key, a in zip(("H_ref", "H_pred", "S"), matrices)}
        marker, meta = _scored(folder, arrays, k_frac=[k, 0., 0.])
        score, intent = _receipt(meta)
        pairs.append((marker, score, intent))
    (a, left, x), (b, right, y) = pairs
    left["spectrum"]["points"].insert(0, right["spectrum"]["points"][0])
    receipt = _freeze(tmp_path, left)
    plus = load_scored_kpair(a, intent=x, **receipt)
    minus = load_scored_kpair(b, intent=y, **receipt)
    for k, pair in ((.173, plus), (-.173, minus)):
        _, t, pred, s = pair
        phase = np.exp(2j * np.pi * k)
        assert s[0, 0] == pytest.approx(1 + .06 * phase.real)
        assert s[0, 1] == pytest.approx(.15 * phase)
        assert t[0, 0, 0] == pytest.approx(-2 + .4 * phase.real)
        assert pred[0, 0, 1] == pytest.approx(.7 * phase)
        result = diagnose(t, pred, s, occupied=pair.metadata["occupied"])
        levels = np.sort(np.concatenate([la.eigvalsh(block, s) for block in pred]))
        np.testing.assert_allclose(result["predicted_levels_ev"], levels, atol=1e-12, rtol=0.)
        assert not result["orbital_groups_available"] and not result["error_parts_available"]
    for first, second in zip(plus[1:], minus[1:]):
        np.testing.assert_allclose(first, second.conj(), atol=1e-14, rtol=0.)
    with pytest.raises(ValueError, match="expected_record"):
        load_scored_kpair(a, intent=y, **receipt)


@pytest.mark.parametrize("stored,query", [(0., -0.), (-0., 0.), (0, 0.), (0., 0), (0, -0.), (-0., 0)])
def test_select_numerically_then_bind_the_frozen_coordinate(tmp_path, stored, query):
    k = [-.25, stored, stored]
    marker, meta = _scored(tmp_path, k_frac=k)
    row, intent = _receipt(meta)
    intent["k_frac"] = [-.25, query, query]
    pinned = _freeze(tmp_path, row)
    pair = load_scored_kpair(marker, intent=intent, **pinned)
    assert pair.verified and json.dumps(pair.metadata["k_frac"]) == json.dumps(k)
    with pytest.raises(ValueError, match="no matching spectrum point"):
        load_scored_kpair(marker, intent=dict(intent, k_frac=[-.251, 0., 0.]), **pinned)
    points = row["spectrum"]["points"]
    points.append(dict(points[0], k_frac=intent["k_frac"]))
    other = tmp_path / "duplicate"
    other.mkdir()
    with pytest.raises(ValueError, match="duplicate spectrum point"):
        load_scored_kpair(marker, intent=intent, **_freeze(other, row))
    points.pop()
    points[0]["k_frac"] = intent["k_frac"]
    tampered = tmp_path / "tampered"
    tampered.mkdir()
    changed = _freeze(tampered, row)
    with pytest.raises(ValueError, match="receipt digest mismatch"):
        load_scored_kpair(marker, intent=intent, receipt=changed["receipt"],
                          receipt_sha256=pinned["receipt_sha256"])
    with pytest.raises(ValueError, match="receipt mismatch for k_frac"):
        load_scored_kpair(marker, intent=intent, **changed)


def _analytic_pair(folder):
    marker, meta = _scored(folder, dict(zip(("H_ref", "H_pred", "S"), synthetic_case("fixture")[:3])))
    score, intent = _receipt(meta)
    score["spectrum"]["points"][0].update(
        reference_gap_ev=2., prediction_gap_ev=2., margin_ev=2.,
        reference_up=[1, 1], prediction_up=[1, 1])
    return load_scored_kpair(marker, intent=intent, **_freeze(folder, score))


def test_isospectral_verified_mutation_requires_explicit_array_diagnosis(tmp_path):
    from hamgnn.models.nextham.spectral_diagnostics import diagnose, diagnose_kpair

    pair = _analytic_pair(tmp_path)
    meta, t, h, s = pair
    before = diagnose_kpair(pair)
    assert pair.verified and before["score_comparison"]["status"] == "agree"
    assert before["rows"]["D0"]["leakage"]["states"] < 1.e-12
    w, v = np.linalg.eigh(s)
    root = (v * np.sqrt(w)) @ v.T
    transform = np.linalg.solve(root, np.diag([-1., 1.]) @ root)
    h[:] = transform.T @ t @ transform
    raw = diagnose(t, h, s, occupied=meta["occupied"])
    assert raw["score_comparison"]["status"] == "not_checked"
    assert raw["rows"]["D0"]["leakage"]["states"] == pytest.approx(2.)
    assert raw["events"]["leakage_event"] and raw["events"]["projected_risk"]
    assert not pair.verified
    with pytest.raises(ValueError, match="modified"):
        diagnose_kpair(pair)


@pytest.mark.parametrize("field", ["target", "prediction", "overlap", "k_frac", "spin_order", "occupied"])
@pytest.mark.parametrize("with_score", [False, True])
def test_stale_verified_identity_or_values_are_refused(tmp_path, field, with_score):
    from hamgnn.models.nextham.spectral_diagnostics import diagnose_kpair

    if with_score:
        pair = _analytic_pair(tmp_path)
    else:
        marker, meta = _scored(tmp_path)
        pair = load_kpair(marker, expected_record_sha256=meta["record_sha256"])
    assert pair.verified
    if field in ("target", "prediction", "overlap"):
        getattr(pair, field)[..., 0, 0] += .01
    elif field == "occupied":
        pair.metadata["occupied"] = 1
    elif field == "spin_order":
        pair.metadata["spin_order"].reverse()
    else:
        pair.metadata["k_frac"][1] = -0.
    assert not pair.verified
    with pytest.raises(ValueError, match="modified"):
        diagnose_kpair(pair)
