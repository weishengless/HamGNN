# SPDX-License-Identifier: GPL-3.0-only
"""Verify source bytes, independent references and magnetic assignments across order changes."""
import hashlib
import json

import numpy as np
import pytest
import torch

from examples.nextham_smoke import synthetic_graph
from hamgnn.models.nextham.input_evidence import (
    input_fingerprints, load_input_map, physical_h_digest,
)
from hamgnn.models.nextham.prediction_io import read_prediction
from hamgnn.models.nextham.records import frame_fields, record_digest
from hamgnn.models.nextham.scoring import score_prediction
from test_nextham_inference import MOMENTS, geometry
from test_nextham_inference_a14 import save_rows
from test_nextham_inference_io import FRAME, R2, store


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs(root, *, permute=False, frame=FRAME):
    g = geometry()
    g.atom_ids = torch.tensor([31, 73])
    labels = synthetic_graph()
    labels.atom_ids = g.atom_ids.clone()
    labels.Son, labels.Soff = labels.Sgon * 1.1, labels.Sgoff * .8
    for key in ("Hon0", "Hoff0", "Sgon", "Sgoff", "h0_independent", "spin_length", "spin_vec"):
        del labels[key]
    moments = np.array(MOMENTS)
    h = torch.cat([labels.Hon, labels.Hoff])
    if permute:
        moments = moments[::-1].copy()
        for name in ("z", "pos", "reference_orbitals", "atom_ids", "Hon0", "Sgon"):
            g[name] = g[name].flip(0)
        g.edge_index = 1 - g.edge_index
        h[:2] = h[:2].flip(0)
    np.savez(root / "g.npz", graph={0: g})
    np.savez(root / "l.npz", graph={0: labels})
    np.save(root / "m.npy", moments)
    row = dict(frame_id=frame["frame_id"], dataset_id=frame["dataset_id"],
               frame_sha256=record_digest(frame_fields(frame)),
               graph="g.npz", moments="m.npy", labels="l.npz",
               graph_sha256=sha(root / "g.npz"), moments_sha256=sha(root / "m.npy"),
               labels_sha256=sha(root / "l.npz"), **input_fingerprints(g, moments),
               external=[dict(**R2, h_sha256=physical_h_digest(h, "Hartree"))])
    return row, h


def registered(root, row, frame=FRAME):
    path = root / "map.jsonl"
    pin = save_rows(path, [row])
    return load_input_map(path, map_sha256=pin, frames=[frame])[frame["frame_id"]]


@pytest.mark.parametrize("permute", [True, False])
def test_verified_inputs_are_joined_by_id(tmp_path, permute):
    row, h = inputs(tmp_path, permute=permute)
    binding = registered(tmp_path, row)
    packet = binding.load_inputs(FRAME)
    path = tmp_path / "p.json"
    store(path, packet.graph, h, inputs=packet)
    meta = read_prediction(path).metadata
    proof = meta["input_evidence"]
    assert all(proof[k] == row[k] for k in ("atom_order_sha256", "signed_moments_sha256",
                                           "h0_sg_sha256", "graph_sha256", "moments_sha256"))
    assert str(tmp_path) not in path.read_text() and "g.npz" not in path.read_text()
    report = score_prediction(path, binding.load_labels(FRAME), frame=FRAME)
    assert report["matrix"]["all"]["both"]["mae_ev"] == 0.
    assert report["input_status"] == "pinned"
    with pytest.raises(ValueError, match="evidence"):
        score_prediction(path, synthetic_graph(), frame=FRAME)
    with pytest.raises(ValueError, match="external"):
        store(tmp_path / "wrong.json", packet.graph, h.flip(1), inputs=packet)


@pytest.mark.parametrize("name", ["graph", "moments", "labels"])
def test_pin_precedes_archive_decode(tmp_path, name, monkeypatch):
    row, _ = inputs(tmp_path)
    binding = registered(tmp_path, row)
    (tmp_path / row[name]).write_bytes(b"changed")
    monkeypatch.setattr(np, "load", lambda *a, **k: pytest.fail("decoded before digest check"))
    with pytest.raises(ValueError, match="SHA-256"):
        (binding.load_labels if name == "labels" else binding.load_inputs)(FRAME)


def test_untrusted_map_or_join_key(tmp_path):
    row, _ = inputs(tmp_path)
    path = tmp_path / "map.jsonl"
    pin = save_rows(path, [row])
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="SHA-256"):
        load_input_map(path, map_sha256=pin, frames=[FRAME])
    for records in ([row, row], [dict(row, frame_id="different")], [dict(row, dataset_id="v2")],
                    [dict(row, frame_sha256="a"*64)], [dict(row, grant_sha256="a"*64)]):
        with pytest.raises(ValueError):
            load_input_map(path, map_sha256=save_rows(path, records), frames=[FRAME])


def test_reject_magnetic_or_permutation_mismatch_even_with_new_file_hash(tmp_path):
    row, _ = inputs(tmp_path)
    flipped = -np.asarray(MOMENTS)
    np.save(tmp_path / "m.npy", flipped)
    row["moments_sha256"] = sha(tmp_path / "m.npy")
    with pytest.raises(ValueError, match="signed_moments"):
        registered(tmp_path, row).load_inputs(FRAME)
    row, _ = inputs(tmp_path, permute=True)
    np.save(tmp_path / "m.npy", MOMENTS)
    row["moments_sha256"] = sha(tmp_path / "m.npy")
    with pytest.raises(ValueError, match="signed_moments"):
        registered(tmp_path, row).load_inputs(FRAME)


def test_unchanged_geometry_does_not_authorize_another_spin_state(tmp_path):
    row, h = inputs(tmp_path)
    original = registered(tmp_path, row)
    packet = original.load_inputs(FRAME)
    path = tmp_path / "p.json"
    store(path, packet.graph, h, inputs=packet)
    np.save(tmp_path / "m.npy", -packet.moments)
    row.update(input_fingerprints(packet.graph, -packet.moments))
    row["moments_sha256"] = sha(tmp_path / "m.npy")
    other = registered(tmp_path, row)
    with pytest.raises(ValueError, match="evidence"):
        score_prediction(path, other.load_labels(FRAME), frame=FRAME)


def test_revalidate_loaded_operands_at_publication(tmp_path):
    row, h = inputs(tmp_path)
    binding = registered(tmp_path, row)
    for key in ("Hon0", "Hoff0", "Sgon", "Sgoff", "atom_ids"):
        packet = binding.load_inputs(FRAME)
        packet.graph[key].add_(1)
        with pytest.raises(ValueError):
            store(tmp_path / "bad.json", packet.graph, h, inputs=packet)
    packet = binding.load_inputs(FRAME)
    packet.moments[:] *= -1
    with pytest.raises(ValueError, match="signed_moments"):
        store(tmp_path / "bad.json", packet.graph, h, inputs=packet)
    assert not (tmp_path / "bad.npz").exists()


def test_failed_full_audit_precedes_any_locator(tmp_path):
    from hamgnn.models.nextham.input_evidence import load_a14_inputs
    from test_nextham_inference_a14 import roster

    rows = roster()
    rows[-1]["approved_development"] = False
    path = tmp_path / "release"
    with pytest.raises(ValueError, match="approved"):
        load_a14_inputs(path, manifest_sha256=save_rows(path, rows), data_version="mock-v2", panel="synthetic",
                        frame_ids=["f0"], operation="matrix", input_map=tmp_path / "unread",
                        map_sha256="0"*64)


def test_pinned_map_cannot_simply_add_a_dataset_id(tmp_path):
    from test_nextham_inference_a14 import authorize, roster

    path = tmp_path / "release"
    pin = save_rows(path, roster())
    frame = authorize(path, pin)["f0"]
    row, _ = inputs(tmp_path, frame=frame)
    with pytest.raises(ValueError, match="grant"):
        registered(tmp_path, dict(row, grant_sha256=pin), frame)


def test_swap_mutated_label_or_false_reference(tmp_path):
    row, h = inputs(tmp_path)
    binding = registered(tmp_path, row)
    packet = binding.load_inputs(FRAME)
    path = tmp_path / "accepted.json"
    store(path, packet.graph, h, inputs=packet)
    altered = binding.load_labels(FRAME)
    altered.graph.Hon.neg_()
    with pytest.raises(ValueError, match="label evidence"):
        score_prediction(path, altered, frame=FRAME)
    packet.graph.h0_independent = False
    with pytest.raises(ValueError, match="independent"):
        store(tmp_path / "bad.json", packet.graph, h, inputs=packet)


def test_map_join_cli_rejects_unsigned_or_conflicting_inputs(tmp_path, monkeypatch):
    import sys
    from examples import nextham_predict

    row, _ = inputs(tmp_path)
    map_path = tmp_path / "private.jsonl"
    pin = save_rows(map_path, [row])
    public = tmp_path / "frames.jsonl"
    save_rows(public, [FRAME])
    args = ["predict", "--checkpoint", "synthetic.pt", "--manifest", str(public),
            "--output-dir", str(tmp_path / "out"), "--input-map", str(map_path)]
    monkeypatch.setattr(sys, "argv", args)
    with pytest.raises(ValueError, match="pin"):
        nextham_predict.main()
    args += ["--input-map-sha256", pin]
    save_rows(public, [dict(FRAME, graph="unexpected.npz")])
    with pytest.raises(ValueError, match="locator"):
        nextham_predict.main()
    assert not (tmp_path / "out").exists()


def test_input_proof_cannot_be_reused_with_other_ordered_ids(tmp_path):
    """Even a self-consistent file must match the atoms in the pinned input evidence."""
    from hamgnn.models.nextham.records import array_digest

    row, h = inputs(tmp_path)
    packet = registered(tmp_path, row).load_inputs(FRAME)
    path = tmp_path / "swapped.json"
    store(path, packet.graph, h, inputs=packet)
    binary = path.with_suffix(".npz")
    with np.load(binary, allow_pickle=False) as data:
        arrays = dict(data)
    arrays["atom_ids"] = arrays["atom_ids"][::-1].copy()
    np.savez(binary, **arrays)
    meta = json.loads(path.read_text())
    meta["npz_sha256"] = sha(binary)
    meta["geometry_sha256"] = array_digest({k: v for k, v in arrays.items() if k not in ("H", "mask")})
    meta["record_sha256"] = record_digest(meta)
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="atom order"):
        read_prediction(path, frame=FRAME)


def test_input_map_with_unmatched_moment_annotation(tmp_path):
    row, _ = inputs(tmp_path)
    g = geometry()
    g.atom_ids = torch.tensor([31, 73])
    g.signed_moments_sha256 = "0" * 64
    np.savez(tmp_path / "g.npz", graph={0: g})
    row["graph_sha256"] = sha(tmp_path / "g.npz")
    with pytest.raises(ValueError, match="signed_moments"):
        registered(tmp_path, row).load_inputs(FRAME)


def test_inference_and_matrix_approvals_are_not_interchangeable(tmp_path):
    from hamgnn.models.nextham.input_evidence import load_a14_inputs
    from test_nextham_inference_a14 import authorize, roster

    manifest, private = tmp_path / "release", tmp_path / "inputs"
    pin = save_rows(manifest, roster())
    frame = authorize(manifest, pin)["f0"]
    row, h = inputs(tmp_path, frame=frame)
    args = dict(manifest_sha256=pin, data_version="mock-v2", panel="synthetic", frame_ids=["f0"], input_map=private,
                map_sha256=save_rows(private, [dict(row, grant_sha256=pin)]))
    (_, predict), = load_a14_inputs(manifest, operation="inference", **args)
    (_, matrix), = load_a14_inputs(manifest, operation="matrix", **args)
    with pytest.raises(ValueError, match="labels"):
        predict.load_labels(frame)
    with pytest.raises(ValueError, match="inference"):
        matrix.load_inputs(frame)
    packet = predict.load_inputs(frame)
    path = tmp_path / "p.json"
    store(path, packet.graph, h, frame=frame, inputs=packet)
    with pytest.raises(ValueError, match="matrix-only"):
        score_prediction(path, matrix.load_labels(frame), frame=frame, occupied=51)


def test_graph_and_label_eligibility_do_not_imply_each_other(tmp_path):
    row, _ = inputs(tmp_path)
    files = registered(tmp_path, row)
    (tmp_path / "l.npz").write_bytes(b"offline labels")
    assert files.load_inputs(FRAME).graph.atom_ids.tolist() == [31, 73]
    with pytest.raises(ValueError, match="SHA-256"):
        files.load_labels(FRAME)


@pytest.mark.parametrize("swap", [False, True])
def test_separately_pinned_scores_must_describe_the_same_magnetic_state(tmp_path, swap):
    """Matching labels alone cannot identify the signed model inputs."""
    from hamgnn.models.nextham.scoring import pair_scores, aggregate_scores

    results = []
    for index, model in enumerate(("r2", "nextham4")):
        row, h = inputs(tmp_path, permute=bool(index and not swap))
        source = dict(R2, model_id=model, checkpoint_id=f"frozen-{index}")
        h_input = h.flip(1) if index and swap else h
        if index and swap:
            original = registered(tmp_path, row).load_inputs(FRAME)
            swapped = -np.array(MOMENTS)
            np.save(tmp_path / "m.npy", swapped)
            row["moments_sha256"] = sha(tmp_path / "m.npy")
            row.update(input_fingerprints(original.graph, swapped))
        row["external"] = [dict(source, h_sha256=physical_h_digest(h_input, "Hartree"))]
        files = registered(tmp_path, row)
        packet = files.load_inputs(FRAME)
        path = tmp_path / f"{model}.json"
        store(path, packet.graph, h_input, inputs=packet, source=source)
        results.append(score_prediction(path, files.load_labels(FRAME), frame=FRAME))
    assert results[0]["label_sha256"] == results[1]["label_sha256"]
    if swap:
        with pytest.raises(ValueError, match="magnetic"):
            pair_scores(results)
        with pytest.raises(ValueError, match="identity"):
            aggregate_scores(results)
    else:
        assert len(pair_scores(results)) == 1
        assert len(aggregate_scores(results)) == 2


@pytest.mark.parametrize("tag", ["seen", "unknown", "absent"])
def test_fresh_a14_label_registration_cannot_override_exposure(tmp_path, tag):
    from hamgnn.models.nextham.input_evidence import load_a14_inputs
    from test_nextham_inference_a14 import authorize, roster

    manifest, private = tmp_path / "release", tmp_path / "inputs"
    pin = save_rows(manifest, roster())
    frame = authorize(manifest, pin)["f0"]
    row, h = inputs(tmp_path, frame=frame)
    # Repin the actual archives and the entire private map for every tag.
    for key, value in (("graph", "absent"), ("labels", tag)):
        path = tmp_path / row[key]
        with np.load(path, allow_pickle=True) as data:
            graph = data["graph"].item()[0]
        graph.label_exposure = value
        np.savez(path, graph={0: graph})
        row[key + "_sha256"] = sha(path)
    args = dict(manifest_sha256=pin, data_version="mock-v2", panel="synthetic", frame_ids=["f0"],
                input_map=private, map_sha256=save_rows(private, [dict(row, grant_sha256=pin)]))
    (_, predict), = load_a14_inputs(manifest, operation="inference", **args)
    (_, score), = load_a14_inputs(manifest, operation="spectrum", **args)
    packet = predict.load_inputs(frame)
    path = tmp_path / "p.json"
    store(path, packet.graph, h, frame=frame, inputs=packet)
    pairs = tmp_path / "pairs"
    if tag != "seen":
        with pytest.raises(ValueError, match="label_exposure"):
            score.load_labels(frame)
        assert not pairs.exists()
        return
    labels = score.load_labels(frame)
    assert all(k in labels.graph for k in ("Hon", "Hoff", "Son", "Soff"))
    good = score_prediction(path, labels, frame=frame, occupied=51, kpair_dir=tmp_path / "ok")
    assert good["input_status"] == "pinned" and good["matrix"]["all"]["both"]["mae_ev"] == 0.
    labels.graph.label_exposure = "absent"
    with pytest.raises(ValueError, match="label_exposure"):
        score_prediction(path, labels, frame=frame, occupied=51, kpair_dir=pairs)
    assert not pairs.exists()


def test_removing_a_verified_label_tag_is_not_legacy_input(tmp_path):
    row, h = inputs(tmp_path)
    archive = tmp_path / "l.npz"
    with np.load(archive, allow_pickle=True) as data:
        labels = data["graph"].item()[0]
    labels.label_exposure = FRAME["exposure"]
    np.savez(archive, graph={0: labels})
    row["labels_sha256"] = sha(archive)
    files = registered(tmp_path, row)
    packet = files.load_inputs(FRAME)
    path = tmp_path / "p.json"
    store(path, packet.graph, h, inputs=packet)
    verified = files.load_labels(FRAME)
    del verified.graph["label_exposure"]
    with pytest.raises(ValueError, match="label evidence"):
        score_prediction(path, verified, frame=FRAME)
