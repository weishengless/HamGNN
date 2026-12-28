# SPDX-License-Identifier: GPL-3.0-only
"""A verified B to C pair is addressed by the frozen score, never by its own header."""
import hashlib
import json

import pytest
import torch

from hamgnn.models.nextham.prediction_io import write_kpair
from hamgnn.models.nextham.scoring import score_prediction
from test_nextham_inference_io import FRAME, R2, store
from test_nextham_scoring import dimer


def checksum(payload):
    return hashlib.sha256(payload).hexdigest()


def digest(record):
    fields = {key: v for key, v in record.items() if key != "record_sha256"}
    return checksum(json.dumps(fields, sort_keys=True, separators=(",", ":"), ensure_ascii=True,
                               allow_nan=False).encode("utf-8"))


def krow(tmp_path, graph=None, **options):
    graph = dimer() if graph is None else graph
    path = tmp_path / "p.json"
    store(path, graph, unit="eV")
    return score_prediction(path, graph, frame=FRAME, kpair_dir=tmp_path / "pairs", **options)


def test_score_receipt_has_ordered_physical_identity(tmp_path):
    row = krow(tmp_path, occupied=2, kpoints=[[.25, 0., 0.], [0, 0, 0]])
    for point in row["spectrum"]["points"]:
        path = tmp_path / "pairs" / point["kpair"]
        header = json.loads(path.read_text())
        assert digest(header) == point["record_sha256"] == header["record_sha256"]
        assert checksum(path.with_suffix(".npz").read_bytes()) == header["npz_sha256"] == point["npz_sha256"]
        for k in ("dataset_id", "panel", "parent_id", "frame_id", "split", "exposure",
                  "eligible_spectrum", "model_id", "seed_id", "checkpoint_id", "basis_id",
                  "prediction_sha256", "label_sha256"):
            assert header[k] == row[k]
        assert header["eligible_spectrum"] is True
        assert header["occupied"] == 2 and header["degeneracy_tol_ev"] == 1e-8
        assert header["k_frac"] == point["k_frac"]
    other = dimer()
    other.Son *= 1.1
    changed = score_prediction(tmp_path / "p.json", other, frame=FRAME, occupied=2)
    assert changed["prediction_sha256"] == row["prediction_sha256"]
    assert changed["label_sha256"] != row["label_sha256"]


def test_legacy_helper_has_no_invented_provenance(tmp_path):
    g = dimer()
    h = g.Hon.view(2, 2, 2)
    meta = write_kpair(tmp_path / "legacy.json", h, h, g.Son.view(2, 2), frame=FRAME, source=R2,
                       occupied=2, k_frac=[0., 0., 0.], basis_id="two_orbital_v1")
    assert not (set(meta) & {"record_sha256", "prediction_sha256", "label_sha256", "dataset_id",
                            "eligible_spectrum", "exposure", "degeneracy_tol_ev"})


@pytest.mark.parametrize("name", ["H_ref", "H_pred", "S"])
@pytest.mark.parametrize("dtype", [torch.double, torch.complex128])
def test_exact_kpair_hermiticity_guard(tmp_path, name, dtype):
    g = dimer()
    h = g.Hon.view(2, 2, 2).to(dtype)
    arrays = dict(H_ref=h.clone(), H_pred=h.clone(), S=g.Son.view(2, 2).to(dtype))
    arrays[name][..., 0, 1] += 5.e-10
    with pytest.raises(ValueError, match="invalid kpair"):
        write_kpair(tmp_path / "bad.json", *arrays.values(), frame=FRAME, source=R2,
                    occupied=2, k_frac=[0., 0., 0.], basis_id="two_orbital_v1")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("options", [
    dict(prediction_sha256="a"*64), dict(label_sha256="b"*64),
    dict(prediction_sha256="a"*64, label_sha256="B"*64),
    dict(degeneracy_tol_ev=1.e-6),
])
def test_reject_incomplete_or_nonstandard_writer_options(tmp_path, options):
    g = dimer()
    h = g.Hon.view(2, 2, 2)
    with pytest.raises(ValueError):
        write_kpair(tmp_path / "bad.json", h, h, g.Son.view(2, 2), frame=FRAME, source=R2,
                    occupied=2, k_frac=[0., 0., 0.], basis_id="two_orbital_v1", **options)
    assert not list(tmp_path.iterdir())


def doublet(delta=5.e-7, same=False):
    g = dimer()
    g.Son = torch.eye(2, dtype=torch.double).reshape(1, 4)
    levels = [[-1., -1. + delta], [1., 2.]] if same else [[-1., 1.], [-1. + delta, 2.]]
    g.Hon = torch.diag_embed(torch.tensor(levels, dtype=torch.double)).reshape(1, 2, 4)
    return g


def test_local_tolerance_is_distinct_from_export(tmp_path):
    g = doublet()
    p = tmp_path / "p.json"
    store(p, g, unit="eV")
    local = score_prediction(p, g, frame=FRAME, occupied=1, degeneracy_tol=1e-6)
    point, = local["spectrum"]["points"]
    assert point["reference_up"] == [0, 1] and point["margin_ev"] is None
    out = tmp_path / "pairs"
    with pytest.raises(ValueError, match="tolerance"):
        score_prediction(p, g, frame=FRAME, occupied=1, degeneracy_tol=1e-6, kpair_dir=out)
    assert not out.exists()
    shared = score_prediction(p, g, frame=FRAME, occupied=1, kpair_dir=out)
    point, = shared["spectrum"]["points"]
    assert point["reference_up"] == [1, 1] and point["margin_ev"] == pytest.approx(5.e-7, abs=1.e-14)


@pytest.mark.parametrize("delta", [0., 9.e-9, 1.1e-8])
@pytest.mark.parametrize("same", [True, False])
def test_boundary_ties(tmp_path, same, delta):
    row = krow(tmp_path, graph=doublet(delta, same), occupied=1)
    point, = row["spectrum"]["points"]
    ambiguous = not same and delta < 1e-8
    assert point["reference_up"] == point["prediction_up"] == ([0, 1] if ambiguous else [1, 1])
    if ambiguous:
        assert point["margin_ev"] is None
    else:
        assert point["margin_ev"] == pytest.approx(delta, abs=1.e-14, rel=0)


def test_select_from_independent_frozen_receipt(tmp_path):
    from hamgnn.models.nextham.score_receipt import select_record_sha256

    row = krow(tmp_path, occupied=2, kpoints=[[0., 0., 0.], [.25, 0., 0.]])
    receipt = tmp_path / "trusted.jsonl"
    original = (json.dumps(row) + "\n").encode()
    receipt.write_bytes(original)
    args = dict(frame=FRAME, source=R2, occupied=2, k_frac=[0, 0, 0], basis_id=row["basis_id"],
                prediction_sha256=row["prediction_sha256"], label_sha256=row["label_sha256"],
                receipt_sha256=checksum(original))
    expected = row["spectrum"]["points"][0]["record_sha256"]
    assert select_record_sha256(receipt, **args) == expected
    for change in (dict(occupied=1), dict(k_frac=[.1, 0., 0.]), dict(basis_id="other"),
                   dict(label_sha256="0"*64), dict(prediction_sha256="1"*64),
                   dict(degeneracy_tol_ev=1e-6), dict(receipt_sha256="2"*64),
                   dict(frame=dict(FRAME, split="regression")), dict(frame=dict(FRAME, panel="external")),
                   dict(frame=dict(FRAME, parent_id="p1")), dict(frame=dict(FRAME, frame_id="f1")),
                   dict(frame=dict(FRAME, dataset_id="d1")), dict(frame=dict(FRAME, exposure="unknown")),
                   *(dict(source=dict(R2, **{field: "other"})) for field in R2)):
        with pytest.raises(ValueError):
            select_record_sha256(receipt, **dict(args, **change))
    # Replacing an incoming header and recomputing it cannot change the expected digest.
    header = tmp_path / "pairs/k0000.json"
    incoming = json.loads(header.read_bytes())
    for change in (dict(occupied=1), dict(k_frac=[.4, 0, 0]), dict(dataset_id="another")):
        changed = dict(incoming, **change)
        changed["record_sha256"] = digest(changed)
        header.write_text(json.dumps(changed))
        assert select_record_sha256(receipt, **args) == expected != changed["record_sha256"]
    duplicate = json.loads(original)
    duplicate["spectrum"]["points"] *= 2
    no_key = json.loads(original)
    del no_key["spectrum"]["points"][0]["npz_sha256"]
    for invalid in (original * 2, json.dumps(duplicate).encode(), json.dumps(no_key).encode(),
                    original.replace(b'"occupied": 2', b'"occupied": 2, "occupied": 2'),
                    original.replace(expected.encode(), b'0'*64)):
        receipt.write_bytes(invalid)
        with pytest.raises(ValueError):
            select_record_sha256(receipt, **dict(args, receipt_sha256=checksum(invalid)))


def test_reject_duplicate_prediction_json_before_arrays(tmp_path):
    from hamgnn.models.nextham.prediction_io import read_prediction
    path = tmp_path / "duplicate.json"
    store(path)
    path.write_text('{"frame_id":"f0",' + path.read_text()[1:])
    with pytest.raises(ValueError, match="duplicate JSON key"):
        read_prediction(path)


def test_frozen_synthetic_fixture_is_separate_and_replayable(tmp_path):
    from examples.nextham_kpair_fixture import export_fixture
    from hamgnn.models.nextham.score_receipt import select_record_sha256

    out = tmp_path / "run"
    pin = export_fixture(out)
    receipt = out / "frozen/frames.jsonl"
    assert checksum(receipt.read_bytes()) == pin
    rows = [json.loads(line) for line in receipt.read_text().splitlines()]
    assert len(rows) == 8 and all(row["input_status"] == "pinned" for row in rows)
    assert sum(len(row["spectrum"]["points"]) for row in rows) == 9
    for row in rows:
        frame = dict(row, schema="nhg-frame-v1")
        for point in row["spectrum"]["points"]:
            selected = select_record_sha256(
                receipt, receipt_sha256=pin, frame=frame, source=row, k_frac=point["k_frac"],
                basis_id=row["basis_id"], occupied=row["spectrum"]["occupied"],
                prediction_sha256=row["prediction_sha256"], label_sha256=row["label_sha256"])
            file = out / "incoming" / row["frame_id"] / point["kpair"]
            assert selected == json.loads(file.read_text())["record_sha256"]
    with pytest.raises(FileExistsError):
        export_fixture(out)


@pytest.mark.parametrize("negative_zero", [True, False])
def test_signed_zero_selects_the_frozen_representation(tmp_path, negative_zero):
    from hamgnn.models.nextham.score_receipt import select_record_sha256

    plus = [.25, 0., 0.]
    spellings = [[-.25, 0., 0.], [-x for x in plus]]
    row = krow(tmp_path, occupied=2, kpoints=[plus, spellings[negative_zero]])
    point = row["spectrum"]["points"][1]
    receipt = tmp_path / "trusted.jsonl"
    original = (json.dumps(row) + "\n").encode()
    receipt.write_bytes(original)
    args = dict(frame=FRAME, source=R2, occupied=2, basis_id=row["basis_id"],
                prediction_sha256=row["prediction_sha256"], label_sha256=row["label_sha256"])

    def select(k, pin=checksum(original)):
        return select_record_sha256(receipt, receipt_sha256=pin, k_frac=k, **args)

    for k in spellings:
        assert select(k) == point["record_sha256"]
    assert receipt.read_bytes() == original
    for k in ([-.251, 0., 0.], [-.25, False, 0.], [-.25, 0., float("nan")]):
        with pytest.raises(ValueError):
            select(k)
    for pin in ("0" * 64, "bad"):
        with pytest.raises(ValueError):
            select(spellings[0], pin)
    other = dict(point, k_frac=spellings[not negative_zero])
    row["spectrum"]["points"].append(other)
    receipt.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="duplicate k"):
        select(spellings[0], checksum(receipt.read_bytes()))
    # Changing the spelling inside the score also requires a new record digest.
    row["spectrum"]["points"] = [other]
    receipt.write_text(json.dumps(row))
    with pytest.raises(ValueError, match="record digest"):
        select(point["k_frac"], checksum(receipt.read_bytes()))


def test_exact_selection_never_rounds_an_integer_into_another_point(tmp_path):
    from hamgnn.models.nextham.score_receipt import select_record_sha256

    row = krow(tmp_path, occupied=2, kpoints=[[2.**53, 0., 0.]])
    receipt = tmp_path / "trusted.jsonl"
    receipt.write_text(json.dumps(row))
    args = dict(frame=FRAME, source=R2, occupied=2, basis_id=row["basis_id"],
                prediction_sha256=row["prediction_sha256"], label_sha256=row["label_sha256"],
                receipt_sha256=checksum(receipt.read_bytes()))
    point, = row["spectrum"]["points"]
    assert select_record_sha256(receipt, k_frac=[2**53, 0, 0], **args) == point["record_sha256"]
    with pytest.raises(ValueError, match="k point"):
        select_record_sha256(receipt, k_frac=[2**53 + 1, 0, 0], **args)
    with pytest.raises(ValueError, match="fractional k"):
        select_record_sha256(receipt, k_frac=[10**400, 0, 0], **args)


def test_periodic_minus_query_and_frozen_zero_are_distinct(tmp_path):
    from examples.nextham_kpair_fixture import export_fixture
    from hamgnn.models.nextham.score_receipt import select_record_sha256

    root = tmp_path / "nine"
    pin = export_fixture(root)
    frozen = root / "frozen"
    receipt = frozen / "frames.jsonl"
    intent = json.loads((frozen / "periodic-1.json").read_bytes())
    args = dict(frame=dict(intent, schema="nhg-frame-v1"), source=intent, occupied=intent["occupied"],
                basis_id=intent["basis_id"], label_sha256=intent["label_sha256"],
                prediction_sha256=intent["prediction_sha256"])
    original = receipt.read_bytes()
    expected = json.loads((frozen / "expected.json").read_bytes())["periodic-1"]
    negated = [-v for v in [.25, 0., 0.]]
    assert select_record_sha256(receipt, receipt_sha256=pin, k_frac=negated, **args) == expected
    # Change only the point spelling. Retain the original record digest and pair bytes.
    bad = tmp_path / "repinned.jsonl"
    old = b'"k_frac":[-0.25,0.0,0.0]'
    assert original.count(old) == 1
    bad.write_bytes(original.replace(old, b'"k_frac":[-0.25,-0.0,-0.0]'))
    with pytest.raises(ValueError, match="record digest"):
        select_record_sha256(bad, receipt_sha256=checksum(bad.read_bytes()), k_frac=negated, **args)
    assert receipt.read_bytes() == original
