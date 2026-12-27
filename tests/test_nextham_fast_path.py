# SPDX-License-Identifier: GPL-3.0-only
"""Compare real collinear training steps from the same CPU checkpoint."""
from copy import deepcopy
from unittest.mock import patch

import pytest
import torch
from e3nn import o3

from examples import nextham_train as training
from examples.nextham_smoke import synthetic_graph
from hamgnn.models.nextham.comparison import (
    compare_gradients, compare_updates, gradient_snapshot, parameter_snapshot,
)
from hamgnn.models.nextham.grouped import GroupedProduct
from hamgnn.models.nextham.grouped_linear import GroupedLinear
from hamgnn.nn.tensor_decomposition import Rotate


def _crystal():
    g = synthetic_graph()
    g.Son, g.Soff = 1.1 * g.Sgon, .8 * g.Sgoff
    # Give even the high-order f-orbital paths nontrivial inputs. Preserve
    # Hermiticity, the missing Cr s slot and the two identical H0 copies.
    atom = torch.arange(len(g.z))
    reverse = torch.cat((atom, len(atom) + g.inv_edge_idx))
    active = g.reference_orbitals[torch.cat((atom, g.edge_index[0]))]
    x = .005 * torch.randn(6, 26, 26, generator=torch.Generator().manual_seed(77))
    x = (x + x[reverse].mT) * active[:, :, None] * active[reverse, None, :]
    g.Hon0 += x[:2].flatten(1)[:, None]
    g.Hoff0 += x[2:].flatten(1)[:, None]
    return g


def _rewrap(g):
    # Translate I by one lattice vector. The two Cr-I bonds swap which
    # one has zero image index, but their physical displacements stay fixed.
    translated = g.clone()
    shifts = torch.tensor([[0, 0, 0], [-1, 0, 0]])
    src, dst = g.edge_index
    translated.pos += shifts.float() @ g.cell[0]
    translated.cell_shift += shifts[src] - shifts[dst]
    translated.nbr_shift = translated.cell_shift.float() @ g.cell[0]
    return translated


def _rotate(g):
    matrix = o3.angles_to_matrix(*torch.tensor([.4, .7, 1.1]))
    shells = [0, 0, 0, 1, 1, 2, 2, 3]
    rotation = Rotate(g.pos.dtype)

    def transform(x):
        blocks = x.unflatten(-1, (26, 26))
        return rotation.rotate_openmx_H_full(blocks, matrix, shells, shells).flatten(-2)

    rotated = g.clone()
    for name in ("pos", "cell", "nbr_shift"):
        rotated[name] = g[name] @ matrix
    for name in ("Hon0", "Hoff0", "Sgon", "Sgoff", "Hon", "Hoff", "Son", "Soff"):
        rotated[name] = transform(g[name])
    return rotated, transform


def _step(model, item, cfg):
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    optimizer.zero_grad(set_to_none=True)
    pos = item.graphs.environment.pos.requires_grad_()
    item.moments.requires_grad_()
    pos.grad = item.moments.grad = None
    h, matrix, terms, _, _ = training.loss_components(model, item, cfg)
    loss = training.total_loss(matrix, terms, cfg)
    assert terms["frontier"] > 0 and loss > matrix
    metrics = (matrix.item(), terms["frontier"].item(), loss.item())
    loss.backward()
    gradients = gradient_snapshot(model)
    for name, grad in gradients.items():
        assert grad is not None and grad.norm() > 0, name
    inputs = (pos.grad.clone(), item.moments.grad.clone())
    assert all(g.isfinite().all() and g.norm() > 0 for g in inputs)
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    assert norm > 1.  # Clipping must actually change this update.
    optimizer.step()
    return h.detach(), metrics, gradients, inputs, norm, parameter_snapshot(model)


@torch.inference_mode()
def _check_symmetries(model, data, cfg, h, transform):
    item = data.prepare(0)
    g = data.graph(0)
    assert h.shape == (6, 2, 26**2)
    assert not h.masked_select(~item.mask[:, None]).count_nonzero()
    blocks = h.unflatten(-1, (26, 26))
    reverse = torch.cat((torch.arange(2), 2 + g.inv_edge_idx))
    torch.testing.assert_close(blocks, blocks[reverse].mT)
    splitting = h[:, 0] - h[:, 1]
    assert splitting[:2].norm() > 0 and splitting[4:].norm() > 0

    def predict(example, sign=1):
        return training.continuous_collinear(*model, example.graphs, sign * example.moments,
                                            saturation=cfg.saturation, exchange_mode="periodic")

    torch.testing.assert_close(predict(item, -1), h.flip(1))
    torch.testing.assert_close(predict(data.prepare(1)), h)
    torch.testing.assert_close(predict(data.prepare(2)), transform(h), rtol=1e-4, atol=1e-4)


def test_fast_path_matches_native_periodic_training_step(request):
    threads = torch.get_num_threads()
    request.addfinalizer(lambda: torch.set_num_threads(threads))
    torch.set_num_threads(1)
    cfg = training.Config(
        "graphs.npz", "split.npz", "radii.npy", cutoff=16., width=1., coefficient_ev=-12.,
        occupied=51, kpoint=[.25, 0., 0.], frontier=2, weights={"frontier": .001},
        model=dict(num_layers=2, num_heads=2, lmax=2, num_radial=4, radial_hidden=8,
                   trace_hidden=8, trace_dim=4),
    )
    g = _crystal()
    rotated, transform = _rotate(g)
    data = training.TrainingData([g, _rewrap(g), rotated], dict(train_idx=[0], val_idx=[1, 2]),
                                 radii=[8., 8.], cutoff=cfg.cutoff, width=cfg.width)
    with torch.random.fork_rng(devices=[]), torch.jit.optimized_execution(False):
        torch.manual_seed(31)
        model = training.make_model(data, cfg)
        checkpoint = deepcopy(model.state_dict())
        initial = parameter_snapshot(model)
        item = data.prepare(0)
        native_calls, grouped_calls, linear_calls = [], [], []
        for block in model[0].blocks:
            for tp in (block.message_tp, block.value_tp):
                tp.register_forward_pre_hook(lambda _, args: native_calls.append(len(args[0])))
        expected, ref_metrics, ref_grads, ref_inputs, ref_norm, ref_after = _step(model, item, cfg)
        assert native_calls == [6] * 4
        native_calls.clear()

        model.load_state_dict(checkpoint, strict=True)
        training.configure_execution(model, grouped=True, orbital_maps=True,
                                     retain_activations=True, chunk_size=2)
        assert model.state_dict().keys() == checkpoint.keys()
        for tp in model.modules():
            if isinstance(tp, GroupedProduct):
                tp.register_forward_pre_hook(lambda _, args: grouped_calls.append(len(args[0])))
            if isinstance(tp, GroupedLinear):
                tp.register_forward_pre_hook(lambda _, args: linear_calls.append(len(args[0])))
        maps = model[1]._orbital_maps
        with patch.object(maps, "matrix", wraps=maps.matrix) as matrix, \
                patch.object(maps, "coupling", wraps=maps.coupling) as coupling:
            h, metrics, grads, inputs, norm, after = _step(model, item, cfg)
        assert matrix.call_count == 4 and coupling.call_count == 2
        # Two products and three projections per block, three chunks, no replay.
        assert not native_calls and grouped_calls == [2] * 12
        assert linear_calls == [2] * 18
        torch.testing.assert_close(h, expected, rtol=1e-4, atol=2e-6)
        assert metrics == pytest.approx(ref_metrics, rel=1e-5)
        torch.testing.assert_close(inputs, ref_inputs, rtol=1e-4, atol=2e-6)
        torch.testing.assert_close(norm, ref_norm, rtol=1e-4, atol=0.)
        errors = compare_gradients(ref_grads, grads)
        assert set(errors) == {"encoder", "attention", "trace", "head", "all"}
        assert max(errors.values()) < 1e-4, errors
        assert any(not torch.equal(initial[k], ref_after[k]) for k in initial)
        assert compare_updates(initial, ref_after, after) < 1e-3

        model.load_state_dict(checkpoint, strict=True)
        _check_symmetries(model.eval(), data, cfg, h, transform)
