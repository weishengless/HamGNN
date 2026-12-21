# SPDX-License-Identifier: GPL-3.0-only
"""Target spin ranks, signed crossings and gradients at spectral ties."""
import pytest
import torch

from hamgnn.models.nextham.band_edges import EdgeResult, band_edges


def levels(up, down):
    return torch.tensor([up, down], dtype=torch.double)


def test_crossing_keeps_target_counts_and_only_differentiates_predicted_edges():
    target = levels([-8, -2, 4, 10], [-5, 1, 5, 8]).requires_grad_()
    prediction = levels([-7, 2, 6, 12], [-6, -2, 9, 11]).requires_grad_()
    result = band_edges(target, prediction, occupied=3)
    # Joint refilling would instead give one up level and a positive gap.
    assert result.target_up == 2
    assert result.margin_ev == -4.
    assert isinstance(result.margin_ev, float)
    # Edge errors are (4, 2, -1, -3) eV with common mean .5 eV.
    assert result.loss.ndim == 0 and result.loss.item() == pytest.approx(7.25)
    result.loss.backward()
    assert target.grad is None
    expected = levels([0, 1.75, .75, 0], [-.75, -1.75, 0, 0])
    torch.testing.assert_close(prediction.grad, expected)
    assert torch.autograd.gradcheck(lambda x: band_edges(target, x, 3).loss, prediction)


def test_one_common_shift_preserves_relative_spin_offsets():
    target = levels([-4, 2], [-3, 1])
    assert band_edges(target, target + 7, 2).loss == 0
    shifted = target + levels([2], [-2])
    assert band_edges(target, shifted, 2).loss == 4
    assert band_edges(target, shifted + 7, 2).loss == 4


def test_single_orbital_spin_swap_preserves_joint_gap_but_reverses_margin():
    target = levels([-1], [1])
    prediction = target.flip(0).requires_grad_()
    result = band_edges(target, prediction, 1)
    assert result.target_up == 1 and result.margin_ev == -2.
    assert result.loss.item() == 4.
    result.loss.backward()
    torch.testing.assert_close(prediction.grad, levels([2], [-2]))


@pytest.mark.parametrize("occupied, up, margin, mse", [
    (1, 1, 6., 32 / 9), (2, 2, 1., 4.), (3, 2, 5., 26 / 9),
])
def test_empty_or_full_spin_only_uses_available_edges(occupied, up, margin, mse):
    target = levels([-5, -3], [2, 4])
    prediction = levels([-6, 0], [1, 6])
    for count in (up, occupied - up):
        result = band_edges(target, prediction, occupied)
        assert result.target_up == count
        assert result.margin_ev == margin
        assert result.loss.item() == pytest.approx(mse)
        target, prediction = target.flip(0), prediction.flip(0)


@pytest.mark.parametrize("spacing", [0., 5e-9])
def test_only_ambiguous_target_spin_counts_are_skipped(spacing):
    target = levels([-4, -1, 2], [-1 + spacing, 3, 4])
    prediction = levels([-5, -2, 3], [1, 4, 5])
    assert band_edges(target, prediction, 2) == EdgeResult(None, None, None)
    if spacing:
        assert band_edges(target, prediction, 2, degeneracy_tol=0).target_up == 2
    # Filling the entire mixed-spin group is unambiguous.
    assert band_edges(target, prediction, 3).target_up == 2
    same_spin = levels([-4, -1, -1], [0, 3, 4])
    result = band_edges(same_spin, same_spin, 2)
    assert (result.target_up, result.margin_ev, result.loss.item()) == (2, 0., 0.)


def test_exact_tie_gives_isotropic_matrix_gradient_within_one_spin():
    target = levels([-5, 0, 1], [-3, 4, 8])
    h = torch.diag_embed(levels([-1, -1, -1], [-1, 5, 9])).to(torch.complex128)
    prediction = torch.linalg.eigvalsh(h.requires_grad_())
    result = band_edges(target, prediction, 3)
    assert result.margin_ev == 0. and result.loss.item() == 2.5
    result.loss.backward()
    # Both up edges contribute to the threefold tie. The down level at
    # the same energy belongs to a different block and keeps its gradient.
    expected = levels([-.5, -.5, -.5], [1, .5, 0])
    torch.testing.assert_close(h.grad, torch.diag_embed(expected).to(h))


def test_near_ties_use_consecutive_spacings_and_keep_exact_forward_values():
    target = levels([-5, 0, 1], [-3, 4, 8])
    prediction = levels([-1, -.875, -.75], [-1, 5, 9]).requires_grad_()
    exact = band_edges(target, prediction, 3, degeneracy_tol=0)
    grouped = band_edges(target, prediction, 3, degeneracy_tol=.125)
    assert grouped.margin_ev == exact.margin_ev == .125
    assert grouped.loss.item() == exact.loss.item()
    raw, = torch.autograd.grad(exact.loss, prediction)
    shared, = torch.autograd.grad(grouped.loss, prediction)
    assert raw[0, 0] == 0 and shared[0, 0] != 0
    torch.testing.assert_close(shared[0], raw[0].mean().expand(3))
    torch.testing.assert_close(shared[1], raw[1])


def test_reject_invalid_spectra_and_filling():
    target = levels([-4, 1], [-2, 3])
    for bad in (target[0], target.long(), target.to(torch.complex128),
                target[:, :1], target.flip(1), target * float("nan")):
        with pytest.raises(ValueError):
            band_edges(target, bad, 1)
        with pytest.raises(ValueError):
            band_edges(bad, target, 1)
    for count in (0, 4, True, 1.5):
        with pytest.raises(ValueError, match="occupied"):
            band_edges(target, target, count)
    for tol in (-1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="degeneracy_tol"):
            band_edges(target, target, 1, degeneracy_tol=tol)
