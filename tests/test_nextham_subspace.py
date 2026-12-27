# SPDX-License-Identifier: GPL-3.0-only
"""Target-only generalized eigensolves and joint collinear supervision."""
import pytest
import torch

from hamgnn.models.nextham.subspace import SubspaceReference


def diagonal(up, down):
    return torch.diag_embed(torch.tensor([up, down], dtype=torch.double))


def generalized():
    # These are H = L A L† and S = L L† with known whitened matrices A.
    lower = torch.tensor([[2, 0, 0], [1j, 1, 0], [1, 2-1j, 2]], dtype=torch.complex128)
    levels = diagonal([-6, -2, 2], [-4, 3, 5]).to(lower)
    error = torch.tensor([
        [[1, 1+2j, 2j], [1-2j, -1, -2+3j], [-2j, -2-3j, 2]],
        [[2, 2j, 3], [-2j, 1, 4j], [3, -4j, -2]],
    ], dtype=lower.dtype)
    return lower @ levels @ lower.mH, lower @ (levels + error) @ lower.mH, lower @ lower.mH


def test_complex_whitening_joint_cut_and_entry_counts():
    target, prediction, overlap = generalized()
    ref = SubspaceReference(target, overlap, occupied=2, conduction=1)
    assert ref.p_counts == (2, 1)
    assert ref.target_spectrum.gap_ev == pytest.approx(2.)
    assert ref.target_spectrum.spin_up == 1
    assert max(ref.losses(target).values()) < 1e-24
    # Sum |Re|²+|Im|². PP and QQ each have 4+1 entries. PQ has 2+2.
    terms = ref.losses(prediction)
    assert set(terms) == {"pp", "qq", "pq"}
    assert terms["pp"].item() == pytest.approx(16 / 5)
    assert terms["qq"].item() == pytest.approx(41 / 5)
    assert terms["pq"].item() == pytest.approx(30 / 4)
    flipped = SubspaceReference(target.flip(0), overlap, occupied=2, conduction=1)
    assert flipped.p_counts == (1, 2)
    torch.testing.assert_close(flipped.losses(prediction.flip(0)), terms)


def test_no_fitted_common_or_spin_dependent_shift():
    h = diagonal([-3, -1, 0], [-2, 2, 4])
    s = torch.eye(3, dtype=h.dtype)
    ref = SubspaceReference(h, s, occupied=3)
    assert ref.target_spectrum.spin_up == 2
    shifted = h + torch.stack((2 * s, -2 * s))
    assert ref.spectrum(shifted).spin_up == 1
    for prediction in (h + 2 * s, shifted):
        losses = ref.losses(prediction)
        assert losses["pp"] == losses["qq"] == pytest.approx(12 / 5)
        assert losses["pq"] == 0


def test_joint_ties_expand_p_and_report_ambiguous_spin_counts():
    h = diagonal([-2, -1, -1 + 1e-9, 3], [-1, -1 + 3e-9, 2, 4])
    s = torch.eye(4, dtype=h.dtype)
    ref = SubspaceReference(h, s, occupied=2)
    assert ref.p_counts == (3, 2)
    assert ref.target_spectrum.gap_ev == 0
    assert ref.target_spectrum.spin_up is None
    assert ref.target_spectrum.spin_up_range == (1, 2)
    exact = SubspaceReference(h, s, occupied=2, degeneracy_tol=0)
    assert exact.p_counts == (2, 1)
    same_spin = diagonal([-3, -1, -1, 4], [0, 1, 2, 3])
    assert ref.spectrum(same_spin).spin_up == 2


def test_frontier_uses_target_ranks_and_whole_degenerate_groups():
    h = diagonal([-6, -2, -2, 4, 4], [-3, -2, 9, 10, 11])
    ref = SubspaceReference(h, torch.eye(5, dtype=h.dtype), occupied=5, conduction=4, frontier=1)
    # Ranks 5 and 6 widen to ranks 3..7, four up and one down. Large
    # shifts outside the target window reorder the prediction only.
    pred = h.to(torch.complex128)
    pred[0, 0, 0] += 100
    pred[1, 2, 2] -= 100
    pred[0, 1, 4], pred[0, 4, 1] = 2j, -2j
    pred[1, 1, 1] += 3
    assert ref.frontier_loss(pred) == pytest.approx((2 * 4 + 9) / (16 + 1))
    # Any unitary mixing within a tied eigenspace gives the same losses.
    unitary = torch.eye(5, dtype=pred.dtype).repeat(2, 1, 1)
    unitary[0, 1:3, 1:3] = pred.new_tensor([[1, 1j], [1j, 1]]) / 2**0.5
    rotated = unitary.mH @ pred @ unitary
    torch.testing.assert_close(ref.frontier_loss(rotated), ref.frontier_loss(pred))
    torch.testing.assert_close(ref.losses(rotated), ref.losses(pred))


def test_cached_reference_no_training_eigensolves_and_complex_gradients(monkeypatch):
    target, pred, overlap = generalized()
    target.requires_grad_()
    overlap.requires_grad_()
    pred.requires_grad_()
    ref = SubspaceReference(target, overlap, occupied=2, frontier=1)
    with torch.inference_mode():
        cached = SubspaceReference(target.clone(), overlap.clone(), occupied=2, frontier=1)

    def unexpected(*args, **kwargs):
        pytest.fail("loss should reuse the detached target basis")

    monkeypatch.setattr(torch.linalg, "eigh", unexpected)
    monkeypatch.setattr(torch.linalg, "eigvalsh", unexpected)
    for reference in (ref, cached):
        (sum(reference.losses(pred).values()) + reference.frontier_loss(pred)).backward()
        assert pred.grad.isfinite().all() and pred.grad.abs().sum() > 0
        assert target.grad is None and overlap.grad is None
        pred.grad = None

    def objective(matrix):
        h = (matrix + matrix.mH) / 2
        return (*ref.losses(h).values(), ref.frontier_loss(h))

    assert torch.autograd.gradcheck(objective, pred, fast_mode=True)


@pytest.mark.parametrize("phase", [1., 1j])
@pytest.mark.parametrize("projections", [False, True])
def test_generalized_energies_and_gradients(phase, projections):
    dtype = torch.complex128 if phase == 1j else torch.double
    lower = torch.tensor([[2, 0], [phase, 1.5]], dtype=dtype)

    def hamiltonian(center, radius):
        block = torch.tensor([[center, radius * phase],
                              [radius * phase.conjugate(), center]], dtype=dtype)
        return lower @ block @ lower.mH

    target = torch.stack((hamiltonian(-1, 2), hamiltonian(1, 1))).requires_grad_()
    pred = torch.stack((hamiltonian(1, 2), hamiltonian(1, 3))).requires_grad_()
    overlap = (lower @ lower.mH).requires_grad_()
    ref = SubspaceReference(target, overlap, occupied=2, conduction=1, projections=projections)
    torch.testing.assert_close(ref.target_energies, torch.tensor([[-3., 1.], [0., 2.]], dtype=torch.double))
    assert not ref.target_energies.requires_grad
    assert ref.p_counts == (2, 1)
    assert ref.target_spectrum == ref.describe(ref.target_energies)
    energies = ref.predicted_energies(pred)
    torch.testing.assert_close(energies, torch.tensor([[-1., 3.], [-2., 4.]], dtype=torch.double))
    summary = ref.describe(energies)
    assert summary.gap_ev == pytest.approx(4.)
    assert summary.spin_up == 1
    (energies - ref.target_energies).square().mean().backward()
    assert pred.grad.isfinite().all() and pred.grad.abs().sum() > 0
    assert target.grad is None and overlap.grad is None
    assert torch.autograd.gradcheck(
        lambda x: ref.predicted_energies((x + x.mH) / 2), pred, fast_mode=True
    )


@pytest.mark.parametrize("projections", [False, True])
def test_energy_solve_counts_and_inference_cache(monkeypatch, projections):
    target, pred, overlap = generalized()
    pred.requires_grad_()
    calls = []
    eigvalsh = torch.linalg.eigvalsh

    def recorded(matrix):
        calls.append((matrix.shape, torch.is_grad_enabled()))
        return eigvalsh(matrix)

    def unexpected(*args, **kwargs):
        pytest.fail("unexpected decomposition")

    monkeypatch.setattr(torch.linalg, "eigvalsh", recorded)
    if not projections:
        monkeypatch.setattr(torch.linalg, "eigh", unexpected)
    with torch.inference_mode():
        ref = SubspaceReference(target.clone(), overlap.clone(), occupied=2, projections=projections)
    assert calls == ([] if projections else [(target.shape, False)])
    calls.clear()
    monkeypatch.setattr(torch.linalg, "eigh", unexpected)
    monkeypatch.setattr(torch.linalg, "cholesky_ex", unexpected)
    energies = ref.predicted_energies(pred)
    summary = ref.describe(energies)
    energies.sum().backward()
    assert pred.grad.isfinite().all()
    assert calls == [(pred.shape, True)]
    diagnostic = ref.spectrum(pred)
    assert diagnostic.gap_ev == pytest.approx(summary.gap_ev, abs=1e-12)
    assert diagnostic.spin_up_range == summary.spin_up_range
    assert calls == [(pred.shape, True), (pred.shape, False)]
    with torch.inference_mode():
        assert ref.spectrum(pred) == diagnostic


def test_spectra_only_preserve_ties_and_reject_projection_losses():
    h = diagonal([-2, -1, -1 + 1e-9, 3], [-1, -1 + 3e-9, 2, 4])
    s = torch.eye(4, dtype=h.dtype)
    full = SubspaceReference(h, s, occupied=2)
    ref = SubspaceReference(h, s, occupied=2, frontier=1, projections=False)
    assert ref.p_counts == full.p_counts
    assert ref.target_spectrum == full.target_spectrum
    assert ref.describe(ref.target_energies).spin_up_range == (1, 2)
    for loss in (ref.losses, ref.frontier_loss):
        with pytest.raises(ValueError, match="projections=True"):
            loss(h)
    for invalid in (h, h.diagonal(dim1=-2, dim2=-1).to(torch.complex128),
                    torch.full((2, 4), float("nan"))):
        with pytest.raises(ValueError, match="energies"):
            ref.describe(invalid)


@pytest.mark.parametrize("conduction", [0, 2])
def test_empty_spin_blocks_have_finite_zero_loss(conduction):
    h = diagonal([-3, -2], [1, 2])
    ref = SubspaceReference(h, torch.eye(2, dtype=h.dtype), occupied=2, conduction=conduction)
    losses = ref.losses(h.clone().requires_grad_())
    assert losses["pq"] == 0 and losses["pq"].requires_grad
    if conduction:
        assert losses["qq"] == 0 and losses["qq"].requires_grad


@pytest.mark.parametrize("options", [
    dict(occupied=0), dict(occupied=4), dict(occupied=True), dict(occupied=1, conduction=-1),
    dict(occupied=3, conduction=2), dict(occupied=1, degeneracy_tol=float("nan")),
    dict(occupied=1, frontier=2), dict(occupied=3, frontier=2), dict(occupied=1, frontier=0),
    dict(occupied=1, projections="false"),
])
def test_invalid_partition(options):
    with pytest.raises(ValueError):
        SubspaceReference(diagonal([1, 2], [3, 4]), torch.eye(2, dtype=torch.double), **options)


def test_reject_bad_overlap_nonhermitian_or_nonfinite_matrices():
    h = diagonal([0, 2], [1, 3])
    s = torch.eye(2, dtype=h.dtype)
    with pytest.raises(ValueError, match="positive definite"):
        SubspaceReference(h, torch.ones_like(s), occupied=2)
    with pytest.raises(ValueError, match="shared"):
        SubspaceReference(h, torch.stack((s, s)), occupied=2)
    ref = SubspaceReference(h, s, occupied=2)
    with pytest.raises(ValueError, match="frontier"):
        ref.frontier_loss(h)
    h[0, 1, 0] += 1
    with pytest.raises(ValueError, match="Hermitian"):
        SubspaceReference(h, s, occupied=2)
    h[0, 1, 0] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        ref.losses(h)
