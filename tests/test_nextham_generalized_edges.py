# SPDX-License-Identifier: GPL-3.0-only
"""Generalized band edges at fixed physical overlap, including blind spots."""
import math

import numpy as np
import pytest
import scipy.linalg as la
import torch

from hamgnn.models.nextham.band_edges import band_edges
from hamgnn.models.nextham.subspace import SubspaceReference


def _dimer_swap():
    # In each dimer S has diagonal 1 and off-diagonal .999. Swap the
    # energies of the two weak antisymmetric modes only in the up spin.
    modes = torch.tensor([[1, 1, 0, 0], [-1, 1, 0, 0],
                          [0, 0, 1, 1], [0, 0, 1, -1]], dtype=torch.double) / math.sqrt(2)
    weights = modes.new_tensor([.001, 1.999, 1.999, .001])
    overlap = (modes * weights) @ modes.T
    levels = modes.new_tensor([[-3, -1, 1, 3], [-4, -2, 2, 4]])
    swapped = levels.clone()
    swapped[0, [0, 3]] = levels[0, [3, 0]]

    def blocks(energies):
        return modes @ torch.diag_embed(weights * energies) @ modes.T

    return levels, overlap, blocks(levels), blocks(swapped)


def _occupied_leakage(target, prediction, overlap):
    # Occupied spaces are S-orthonormal. Compare them independently of
    # the training eigensolver and of arbitrary eigenvector signs.
    s = overlap.numpy()
    leakage = 0.
    for x, y in zip(target, prediction):
        c = la.eigh(x.numpy(), s)[1][:, :2]
        d = la.eigh(y.numpy(), s)[1][:, :2]
        leakage += 2 - la.norm(c.conj().T @ s @ d, "fro")**2
    return leakage


def test_equal_spectra_and_frontier_can_hide_an_occupied_state_swap():
    levels, overlap, target, prediction = _dimer_swap()
    rms_mev = 1e3 * (prediction - target).square().mean().sqrt().item()
    assert rms_mev == pytest.approx(1.5, abs=1e-12)
    ref = SubspaceReference(target, overlap, occupied=4, frontier=2)
    energies = ref.predicted_energies(prediction)
    for actual in (ref.target_energies, energies):
        torch.testing.assert_close(actual, levels, atol=1e-11, rtol=0)
    edge = band_edges(ref.target_energies, energies, 4)
    assert edge.target_up == ref.describe(energies).spin_up == 2
    assert edge.margin_ev == pytest.approx(2., abs=1e-11)
    assert ref.describe(energies).gap_ev == pytest.approx(2., abs=1e-11)
    assert edge.loss.item() < 1e-20
    assert ref.frontier_loss(prediction).item() < 1e-20
    assert abs(_occupied_leakage(target, prediction, overlap) - 1) < 1e-10
    losses = {k: v.item() for k, v in ref.losses(prediction).items()}
    assert losses == pytest.approx({"pp": 4.5, "qq": 4.5, "pq": 0.}, abs=1e-10)


@pytest.mark.parametrize("amplitude", [0., 2e-9, 1e-7])
def test_tied_opposite_edge_derivatives_can_cancel_at_positive_loss(amplitude):
    target = torch.tensor([[-1., 1.], [-1., 1.]], dtype=torch.double)
    prediction = (target * amplitude).requires_grad_()
    loss = band_edges(target, prediction, 2).loss
    assert loss.item() == pytest.approx((1 - amplitude)**2, abs=1e-14)
    gradient, = torch.autograd.grad(loss, prediction)
    # Same-spin levels within 1e-8 eV share a surrogate gradient.
    if amplitude <= 2e-9:
        assert gradient.count_nonzero() == 0
    else:
        assert gradient.norm().item() == pytest.approx(1 - amplitude, abs=1e-14)


def _problems(count):
    rng = np.random.default_rng(20261226)
    for trial in range(count):
        n = 2 + (trial // 2) % 8

        def draw():
            x = rng.normal(size=(n, n))
            return x + 1j * rng.normal(size=(n, n)) if trial % 2 else x

        def hermitian():
            a = draw()
            return (a + a.conj().T) / 2

        a = draw()
        overlap = a @ a.conj().T + np.eye(n)
        target, prediction, direction = (np.stack([hermitian(), hermitian()]) for _ in range(3))
        occupied = 1 + trial % (2 * n - 1)
        yield overlap, target, prediction, direction, occupied


_LIMITS = dict(target_ev=1e-12, prediction_ev=1e-12, loss_ev2=1e-12,
               margin_ev=1e-12, gradient=1e-10, directional=1e-6)


def _compare_edges(problem, projections):
    overlap, target, prediction, direction, occupied = problem
    n = len(overlap)

    def solve(blocks):
        pairs = [la.eigh(block, overlap, driver="gvd") for block in blocks]
        values, vectors = zip(*pairs)
        return np.stack(values), np.stack(vectors)

    et, _ = solve(target)
    ep, vectors = solve(prediction)
    # The finite-difference comparison excludes the surrogate-gradient
    # regime. All draws must have unique target filling and isolated bands.
    assert np.diff(np.sort(et, axis=None))[occupied - 1] > 1e-8
    assert np.min(np.diff(ep, axis=1)) > 1e-8
    up = int(np.count_nonzero(np.argsort(et, axis=None)[:occupied] < n))
    counts = (up, occupied - up)
    filled = [(spin, c - 1) for spin, c in enumerate(counts) if c]
    empty = [(spin, c) for spin, c in enumerate(counts) if c < n]
    margin = min(ep[i] for i in empty) - max(ep[i] for i in filled)
    ranks = sorted(filled + empty)

    def offsets(energies):
        return np.array([energies[i] - et[i] for i in ranks])

    # An isolated level has dE = v† dH v at fixed S. Use one mean across
    # the available edges of both spins and keep the target ranks fixed.
    delta = offsets(ep)
    derivative = np.zeros_like(prediction)
    for (spin, rank), weight in zip(ranks, 2 * (delta - delta.mean()) / len(ranks)):
        v = vectors[spin, :, rank]
        derivative[spin] += weight * np.outer(v, v.conj())
    step = 1e-5
    plus = offsets(solve(prediction + step * direction)[0])
    minus = offsets(solve(prediction - step * direction)[0])
    difference = (np.var(plus) - np.var(minus)) / (2 * step)

    ref = SubspaceReference(torch.from_numpy(target), torch.from_numpy(overlap),
                            occupied=occupied, projections=projections)
    h = torch.from_numpy(prediction).requires_grad_()
    energies = ref.predicted_energies(h)
    edge = band_edges(ref.target_energies, energies, occupied)
    grad = torch.autograd.grad(edge.loss, h)[0].numpy()
    return edge.target_up, up, {
        "target_ev": np.max(abs(ref.target_energies.numpy() - et)),
        "prediction_ev": np.max(abs(energies.detach().numpy() - ep)),
        "loss_ev2": abs(edge.loss.item() - np.var(delta)),
        "margin_ev": abs(edge.margin_ev - margin),
        "gradient": np.max(abs(grad - derivative)),
        "directional": abs(np.vdot(grad, direction).real - difference),
    }


@pytest.mark.parametrize("problem", _problems(6), ids=lambda p: f"{p[0].dtype}-{len(p[0])}")
@pytest.mark.parametrize("projections", [True, False])
def test_generalized_edges_match_scipy_and_hermitian_derivatives(problem, projections):
    actual_up, expected_up, errors = _compare_edges(problem, projections)
    assert actual_up == expected_up
    for field, limit in _LIMITS.items():
        assert errors[field] < limit, (field, errors)
