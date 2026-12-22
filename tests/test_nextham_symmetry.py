# SPDX-License-Identifier: GPL-3.0-only
"""Full-depth checks that do not depend on an orbital rotation routine."""
import pytest
import torch
from torch_geometric.data import Data

from hamgnn.models.continuous_collinear import continuous_collinear, prepare_graphs
from hamgnn.models.hamgnn_output import HamGNNPlusPlusOut
from hamgnn.models.nextham import NextHAMRepresentation


@pytest.fixture(params=[torch.float32, torch.float64])
def precision(request):
    # Build the Clebsch-Gordan coefficients in the requested precision too.
    previous, threads = torch.get_default_dtype(), torch.get_num_threads()
    try:
        torch.set_default_dtype(request.param)
        torch.set_num_threads(1)
        with torch.random.fork_rng(devices=[]), torch.jit.optimized_execution(False):
            yield 1e-4 if request.param == torch.float32 else 3e-9
    finally:
        torch.set_default_dtype(previous)
        torch.set_num_threads(threads)


def _model(seed, cutoff, coefficient, taper=None):
    torch.manual_seed(seed)
    rep = NextHAMRepresentation(cutoff=cutoff)
    ir = rep.irreps_node_features
    head = HamGNNPlusPlusOut(
        ir, ir, nao_max=26, ham_only=True, soc_switch=False, spin_constrained=True,
        collinear_spin=True, overlap_reference=dict(
            mode="fixed", coefficient=coefficient, unit="eV", residual_unit="eV", taper=taper,
        ),
    )
    return torch.nn.ModuleList([rep, head])


def _iodine(cell, images, orbitals):
    n = len(images)
    return Data(
        z=torch.tensor([53]), pos=torch.zeros(1, 3), cell=cell,
        batch=torch.zeros(1, dtype=torch.long), node_counts=torch.tensor([1]),
        edge_index=torch.zeros(2, n, dtype=torch.long), cell_shift=images,
        inv_edge_idx=torch.arange(n).flip(0), nbr_shift=images.to(cell) @ cell,
        reference_orbitals=torch.ones(1, 26, dtype=torch.bool),
        h0_independent=True, reference_unit="eV",
        Hon0=(-4.125 * orbitals).reshape(1, -1), Hoff0=(-.25 * orbitals).reshape(1, -1).repeat(n, 1),
        Sgon=torch.eye(26).reshape(1, -1), Sgoff=(.023 * orbitals).reshape(1, -1).repeat(n, 1),
    )


def test_spherical_f_shell_and_its_parameter_derivatives(precision):
    model = _model(17, 16., 0.)
    site = _iodine(48 * torch.eye(3), torch.empty(0, 3, dtype=torch.long), torch.eye(26))
    graph = prepare_graphs(site, torch.arange(0), torch.tensor([8.]), 16., 1., single_graph=True)
    h = continuous_collinear(*model, graph, torch.zeros(1), 1., exchange_mode="periodic")
    # With no preferred direction the unique f shell must be scalar for
    # every choice of parameters. Differentiate a fixed entry in each spin.
    f = h[0].reshape(2, 26, 26)[:, 19:, 19:].double()
    defect = f - f.diagonal(dim1=-2, dim2=-1).mean(-1)[:, None, None] * torch.eye(7)
    assert defect.abs().max() < precision
    params = [p for p in model.parameters() if p.requires_grad and p.numel()]
    # Allow for FP32 accumulation through the three inner gradient updates.
    grad_tol = max(precision, 512 * torch.finfo(h.dtype).eps * h.detach().abs().max().item())
    for spin in range(2):
        grads = torch.autograd.grad(defect[spin, 4, 4], params, retain_graph=spin == 0,
                                    allow_unused=True)
        peaks = torch.stack([g.abs().max() for g in grads if g is not None])
        assert peaks.max() < grad_tol


@torch.no_grad()
def test_periodic_chain_spectrum_under_axis_cycle(precision):
    model = _model(33713, 4.15, -.78, taper=dict(radii={53: 1.8}, width=.90)).eval()
    # Only s1 contributes to H0. All input blocks are unchanged by rotation.
    s = torch.zeros(26, 26)
    s[0, 0] = 1.
    images = torch.tensor([[1, 0, 0], [-1, 0, 0]])
    cell = torch.diag(torch.tensor([3.125, 9., 11.]))

    def levels(lattice):
        data = _iodine(lattice, images, s)
        graph = prepare_graphs(data, torch.arange(2), torch.tensor([1.8]), 4.15, .90)
        h = continuous_collinear(*model, graph, torch.tensor([.67]), 1., exchange_mode="periodic")
        on, plus, minus = h.double().reshape(3, 2, 26, 26)
        spectra = []
        for k in (0., .173):
            phase = torch.exp(torch.tensor(2j * torch.pi * k, dtype=torch.complex128))
            hk = on + phase * plus + phase.conj() * minus
            torch.testing.assert_close(hk, hk.mH, atol=1e-12, rtol=0)
            # Whiten the positive diagonal physical overlap, distinct from Sg.
            inv = (1 + .02 * phase.real * s.double().diagonal()).rsqrt()
            spectra.append(torch.linalg.eigvalsh(inv[:, None] * hk * inv))
        return torch.stack(spectra)

    torch.testing.assert_close(levels(cell), levels(cell[:, [2, 0, 1]]), rtol=0, atol=precision)
