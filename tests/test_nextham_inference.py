# SPDX-License-Identifier: GPL-3.0-only
"""Check independent v2 predictions against the validation forward."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
import torch
from e3nn import o3

from examples import nextham_train as train
from examples.nextham_smoke import synthetic_graph
from hamgnn.models.nextham.inference import load_nextham_checkpoint
from hamgnn.models.nextham.representation import _DEFAULT_HIDDEN
from hamgnn.models.overlap_reference import HARTREE_TO_EV
from test_nextham_checkpoints import small_config
from test_nextham_symmetry import _iodine


def geometry():
    graph = synthetic_graph()
    for key in ("Hon", "Hoff", "spin_length", "spin_vec"):
        del graph[key]
    return graph


MOMENTS = [.61, -.34]


def experiment(root, coefficient, path):
    np.save(root / "moments.npy", MOMENTS)
    cfg = small_config(root, coefficient_ev=coefficient, moments=root / "moments.npy")
    cfg = replace(cfg, saturation=1.25, epochs=1, model=dict(
        cfg.model, num_layers=2, trace_hidden=8, trace_dim=4,
        irreps_hidden=[(m, str(ir)) for m, ir in o3.Irreps(_DEFAULT_HIDDEN)]))
    # One update exercises saved weights and the training-only fitted reference.
    train.run(cfg, path, grouped=True, orbital_maps=True, chunk_size=9)
    data, meta = train._data_and_meta(cfg)
    state = train._load(path, meta)
    model = train.make_model(data, cfg)
    train._restore_weights(model, state["model"])
    train._training_execution(model)
    with torch.no_grad():
        expected = train.loss_components(model.eval(), data.prepare(1), cfg)[0]
    np.savez(cfg.split, train_idx=[1, 0], val_idx=[2])
    with pytest.raises(ValueError, match="split mismatch"):
        train.run(cfg, path, resume=True)
    return expected, model[1].overlap_reference.coefficient


@pytest.fixture(scope="module", params=[-2.125, None], ids=["fixed", "fitted"])
def run(request, tmp_path_factory):
    path = tmp_path_factory.mktemp("independent") / "model.pt"
    with torch.random.fork_rng(devices=[]), torch.jit.optimized_execution(False):
        with TemporaryDirectory(dir=path.parent) as original:
            expected, saved = experiment(Path(original), request.param, path)
        assert not Path(original).exists()
        predictor = load_nextham_checkpoint(path)
        yield path, original, expected, saved, predictor


def test_independent_matches_validation(run):
    path, _, expected, saved, predictor = run
    assert saved != 0. and not torch.equal(expected[:, 0], expected[:, 1])
    graph = geometry()
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = predictor.predict(graph, signed_moments=MOMENTS)
    assert torch.equal(expected, actual) and not actual.requires_grad
    assert predictor.provenance["coefficient_ev"] == saved
    assert predictor.provenance["execution"]["chunk_size"] == 4
    assert predictor.provenance["execution"]["grouped"] is False
    assert predictor.provenance["execution"]["orbital_maps"] is False
    assert predictor.provenance["model_id"] == "nextham2"
    assert torch.load(path, weights_only=True)["execution"]["requested"]["chunk_size"] == 9


def test_no_label_dependence_and_symmetries(run):
    _, _, expected, _, predictor = run
    g = synthetic_graph()
    for key in ("Hon", "Hoff", "Son", "Soff", "spin_vec", "spin_length", "fermi_energy",
                "total_energy", "spectrum", "max_scf", "dSoff"):
        g[key] = torch.tensor(float("nan"))
    with torch.inference_mode():
        h = predictor.predict(g, signed_moments=MOMENTS)
    assert torch.equal(h, expected)
    assert torch.equal(h, predictor.predict(g, signed_moments=-torch.tensor(MOMENTS)).flip(1))
    zero = predictor.predict(g, signed_moments=[0, 0])
    assert torch.equal(zero[:, 0], zero[:, 1])
    reverse = torch.cat((torch.arange(2), 2 + g.inv_edge_idx))
    assert torch.equal(h, h[reverse].unflatten(-1, (26, 26)).mT.flatten(-2))


def test_units_edges_and_wrapping(run):
    _, _, expected, _, predictor = run
    g = geometry()
    g.reference_unit = "eV"
    g.Hon0 *= HARTREE_TO_EV
    g.Hoff0 *= HARTREE_TO_EV
    ev = predictor.predict(g, signed_moments=MOMENTS)
    torch.testing.assert_close(ev / HARTREE_TO_EV, expected, atol=1e-5, rtol=1e-5)
    g = geometry()
    t = torch.tensor([[1, 0, 0], [0, 0, 0]])
    i, j = g.edge_index
    g.pos += t.float() @ g.cell[0]
    g.cell_shift += t[i] - t[j]
    g.nbr_shift = g.cell_shift.float() @ g.cell[0]
    order = torch.tensor([3, 1, 0, 2])
    g.edge_index = g.edge_index[:, order]
    for key in ("cell_shift", "nbr_shift", "Hoff0", "Sgoff"):
        g[key] = g[key][order]
    g.inv_edge_idx = order.argsort()[g.inv_edge_idx[order]]
    h = predictor.predict(g, signed_moments=MOMENTS)
    torch.testing.assert_close(h, expected[torch.cat((torch.arange(2), 2 + order))],
                               atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("images", [[], [[1, 0, 0], [-1, 0, 0]]])
def test_known_species_subset_and_translated_self_images(run, images):
    g = _iodine(10 * torch.eye(3), torch.tensor(images, dtype=torch.long).reshape(-1, 3),
                torch.eye(26))
    h = run[-1].predict(g, signed_moments=[1.])
    assert h.shape == (1 + len(images), 2, 26**2) and torch.isfinite(h).all()
    if images:
        assert h[1].count_nonzero() and torch.equal(h[1], h[2].view(2, 26, 26).mT.flatten(1))


def test_reject_invalid_geometry(run):
    predict = run[-1].predict
    for name in ("h0_independent", "reference_unit", "Hon0", "Hoff0", "Sgon", "Sgoff",
                 "cell", "cell_shift", "inv_edge_idx"):
        g = geometry()
        del g[name]
        with pytest.raises(ValueError):
            predict(g, signed_moments=MOMENTS)
    for name, value in (("h0_independent", 1), ("h0_independent", torch.tensor([True, True])),
                        ("reference_unit", "Ha"), ("z", torch.tensor([24, 8])),
                        ("batch", torch.tensor([0, 1])), ("reference_orbitals", torch.ones(2, 26).bool()),
                        ("reference_orbitals", torch.ones(2, 27).bool())):
        g = geometry()
        g[name] = value
        with pytest.raises(ValueError):
            predict(g, signed_moments=MOMENTS)
    for moments in ([1], [1., float("nan")], [True, False], [1e100, -1e100]):
        with pytest.raises(ValueError, match="moment"):
            predict(geometry(), signed_moments=moments)


def test_reject_legacy_or_inconsistent_checkpoint(run, tmp_path):
    original = torch.load(run[0], map_location="cpu", weights_only=True)
    path = tmp_path / "invalid.pt"
    meta, weights = original["meta"], original["model"]
    cfg = meta["config"]
    key = "1.overlap_reference._extra_state"
    extra = weights[key]

    def reject(state):
        torch.save(state, path)
        with pytest.raises(ValueError):
            load_nextham_checkpoint(path)

    for state in (weights, dict(step=2560, model=weights, buffers={}), {}, dict(meta=meta)):
        reject(state)
    for change in (dict(version=1), dict(version=2.), dict(version=3), dict(model_semantics="?"),
                   dict(exchange_mode="cell"), dict(radii={}), dict(basis={24: [0, 0]}),
                   dict(radii={24: 8., 53: 9.}), dict(nao_max=False)):
        reject(dict(original, meta=dict(meta, **change)))
    for change in (dict(cutoff=0.), dict(saturation=float("nan")), dict(width=True),
                   dict(model=dict(irreps_hidden=[[True, "0e"]])), dict(model=dict(num_heads=0)),
                   dict(model=dict(soc_switch=True)), dict(model=dict(edge_chunk_size=0)),
                   dict(soc_switch=True), dict(unit="Ry")):
        reject(dict(original, meta=dict(meta, config=dict(cfg, **change))))
    for change in (dict(mode="legacy"), dict(ready=False), dict(ready=1), dict(orbitals={}),
                   dict(convention="no taper"), dict(coefficient=None), dict(coefficient=float("inf")),
                   dict(unit="Hartree"), dict(residual_unit="Ha"), dict(taper=None),
                   dict(taper=dict(extra["taper"], width=True))):
        reject(dict(original, model=dict(weights, **{key: dict(extra, **change)})))
    if cfg["coefficient_ev"] is not None:
        reject(dict(original, model=dict(weights, **{key: dict(extra, coefficient=0.)})))
    reject(dict(original, model={k: v for k, v in weights.items() if k != key}))
    name = "0.blocks.0.norm_node.weight"
    for value in (weights[name].half(), weights[name].double(), weights[name] * float("nan")):
        reject(dict(original, model=dict(weights, **{name: value})))


def test_check_complete_tensor_layout_before_forward(run, tmp_path):
    state = torch.load(run[0], map_location="cpu", weights_only=True)
    path = tmp_path / "bad-layout.pt"
    key = "0.blocks.0.norm_edge.weight"
    if state["meta"]["config"]["coefficient_ev"] is None:
        state["model"].pop(key)
    else:
        state["model"][key] = state["model"][key][:1]
    torch.save(state, path)
    with pytest.raises(ValueError, match="weight keys|shape"):
        load_nextham_checkpoint(path).predict(geometry(), signed_moments=MOMENTS)


def test_unused_trailing_shells_do_not_determine_width_or_precision(tmp_path):
    # Both species use 13 slots within a 26-slot model. The highest active
    # index plus one (14) is itself a legal, but different, OpenMX layout.
    graph = synthetic_graph()
    graph.z = torch.tensor([8, 17])
    graph.reference_orbitals[:, 2] = False
    graph.reference_orbitals[:, 14:] = False
    np.savez(tmp_path / "graphs.npz", graph={0: graph, 1: graph.clone()})
    np.savez(tmp_path / "split.npz", train_idx=[0], val_idx=[1])
    np.save(tmp_path / "r.npy", [7., 8.])
    cfg = train.Config(tmp_path / "graphs.npz", tmp_path / "split.npz", tmp_path / "r.npy",
                       16., 1., coefficient_ev=-.98765432101234,
                       model=dict(num_layers=1, num_heads=1, lmax=1, num_radial=4, radial_hidden=4))
    checkpoint = tmp_path / "double.pt"
    data, meta = train._data_and_meta(cfg)
    previous = torch.get_default_dtype()
    with torch.random.fork_rng(devices=[]), torch.jit.optimized_execution(False):
        try:
            torch.set_default_dtype(torch.float64)
            model = train.make_model(data, cfg).eval()
            train._save(checkpoint, meta=meta, epoch=0, model=model.state_dict())
            item = data.prepare(1)
            with torch.no_grad():
                expected = train.loss_components(model, item, cfg)[0]
        finally:
            torch.set_default_dtype(previous)
        predictor = load_nextham_checkpoint(checkpoint)
        truncated = graph.clone()
        truncated.reference_orbitals = truncated.reference_orbitals[:, :14]
        with pytest.raises(ValueError, match="reference|shape|weight keys"):
            predictor.predict(truncated, signed_moments=item.moments)
        actual = predictor.predict(graph, signed_moments=item.moments)
        assert actual.dtype == expected.dtype == torch.float64 and torch.equal(actual, expected)
        assert predictor.provenance["coefficient_ev"] == cfg.coefficient_ev
        assert torch.get_default_dtype() == previous


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_native_prediction_under_outer_autocast(run):
    path = run[0]
    # Compare the same CUDA execution through ambient AMP and plain evaluation.
    gpu = load_nextham_checkpoint(path, device="cuda")
    graph = geometry()
    precision = torch.get_float32_matmul_precision()
    with torch.autocast("cuda", dtype=torch.float16):
        actual = gpu.predict(graph, signed_moments=MOMENTS)
    native = gpu.predict(graph, signed_moments=MOMENTS)
    assert torch.get_float32_matmul_precision() == precision
    assert actual.is_cuda and actual.dtype == torch.float32
    torch.testing.assert_close(actual, native, atol=5e-5, rtol=0.)
    assert gpu.provenance["execution"]["amp"] is False
    assert gpu.provenance["execution"]["tf32"] is False
