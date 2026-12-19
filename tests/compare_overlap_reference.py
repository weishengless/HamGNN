# SPDX-License-Identifier: GPL-3.0-only
"""Matched CPU smoke comparison on a synthetic periodic chain.

Run from the checkout with PYTHONPATH=. python tests/compare_overlap_reference.py
The He basis and filling specify the mask and electron count only. All energies,
spins and lengths are synthetic. No ranking is asserted.
"""
from copy import copy, deepcopy
from math import exp

import numpy as np
from e3nn import o3
from easydict import EasyDict
from scipy.linalg import block_diag, eigh
import torch
from torch_geometric.data import Batch, Data

from hamgnn.config.config_parsing import config_default_representation_nets
from hamgnn.models.hamgnn_conv import HamGNNConvE3
from hamgnn.models.hamgnn_output import HamGNNPlusPlusOut


ORBITALS = torch.tensor([0, 1, 3, 4, 5])  # He, OpenMX nao_max=14
SEED, STEPS, LR = 17, 32, .01


def blocks(onsite, hopping):
    """Pad one onsite and its +1 and -1 image blocks in head order."""
    out = torch.zeros(3, 14, 14)
    out[:, ORBITALS[:, None], ORBITALS] = torch.stack((onsite, hopping, hopping.T))
    return out.flatten(1)


def active(x):
    return x.unflatten(-1, (14, 14))[..., ORBITALS[:, None], ORBITALS]


def chain(spacing):
    r = exp(1.8 - spacing)
    s = torch.eye(5)
    s[0, 1] = s[1, 0] = .12
    sg = blocks(s, .04 * r * torch.eye(5))
    onsite = torch.diag(torch.tensor([-1., .35, 1.7, 1.7, 1.7]))
    onsite[0, 1] = onsite[1, 0] = .1 * r
    hopping = torch.diag(torch.tensor([-.12, -.10, .04, -.02, -.02]))
    hopping[0, 2], hopping[2, 0] = .07, -.07
    h0 = blocks(onsite, r * hopping)[:, None].repeat(1, 2, 1)

    # A shared offset, nonlinear geometry correction and spin splitting.
    correction = blocks(.06 * r**2 * s, -.03 * r**2 * torch.eye(5))
    exchange = blocks(torch.diag(torch.tensor([.14, -.08, .05, .05, .05])), .01 * hopping)
    h = h0 + (1.5 * sg + correction)[:, None] + exchange[:, None] * torch.tensor([[1.], [-1.]])
    shift = torch.tensor([[1, 0, 0], [-1, 0, 0]])
    return Data(
        z=torch.tensor([2]), pos=torch.zeros(1, 3), node_counts=torch.tensor([1]),
        edge_index=torch.zeros(2, 2, dtype=torch.long), inv_edge_idx=torch.tensor([1, 0]),
        cell_shift=shift, nbr_shift=spacing * shift,
        spin_length=torch.ones(1), spin_vec=torch.tensor([[0., 0., 1.]]),
        reference_unit="eV", h0_independent=True,
        reference_orbitals=torch.isin(torch.arange(14), ORBITALS)[None],
        Hon0=h0[:1], Hoff0=h0[1:], Sgon=sg[:1], Sgoff=sg[1:],
        Son=sg[:1], Soff=sg[1:], Hon=h[:1], Hoff=h[1:],
    )


def split(graphs):
    target = active(torch.stack([torch.cat((g.Hon, g.Hoff)) for g in graphs]))
    batch = Batch.from_data_list(graphs)
    # The legacy head expects placeholders. Keep all labels out of forward().
    batch.Hon = torch.zeros_like(batch.Hon)
    batch.Hoff = torch.zeros_like(batch.Hoff)
    return batch, target


def predict(model, head, batch):
    graph = copy(batch)
    h = head(graph, model(graph))["hamiltonian"]
    h = active(h.unflatten(0, (-1, 3)))
    # Give the legacy heads the same final Hermitian projection as the new head.
    if head.overlap_reference is None:
        h = .5 * (h + h[:, [0, 2, 1]].mT)
    return h


def spectral_errors(g, target, prediction):
    """Two occupied states across both spins. No energy alignment or gap clipping."""
    k = np.linspace(0., np.pi, 9)
    phase = np.exp(1j * np.outer(k, [0, 1, -1]))
    s = active(torch.cat((g.Sgon, g.Sgoff))).numpy()
    metric = [block_diag(sk, sk) for sk in np.tensordot(phase, s, axes=1)]

    def solve(h):
        hk = np.tensordot(phase, h.numpy(), axes=1)
        pairs = [eigh(block_diag(*spin), sk) for spin, sk in zip(hk, metric)]
        return map(np.stack, zip(*pairs))

    def gap(e):
        return e[:, 2].min() - e[:, 1].max()

    e, u = solve(target)
    p, v = solve(prediction)
    # Mean squared principal cosine per two-band subspace at the true edge k.
    scores = []
    for i, bands in [(e[:, 1].argmax(), slice(0, 2)), (e[:, 2].argmin(), slice(2, 4))]:
        overlap = u[i, :, bands].conj().T @ metric[i] @ v[i, :, bands]
        scores.append(np.linalg.norm(overlap)**2 / 2)
    return abs(gap(p) - gap(e)), np.mean(scores)


def main():
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    train = [chain(a) for a in (1.55, 1.70, 1.85, 2.)]
    test = [chain(a) for a in (1.62, 1.92)]
    batch, y = split(train)
    held_out, truth = split(test)
    channels = "14x0e+16x1o+5x1e+4x2o+11x2e+4x3o+1x3e+1x4e"
    config = EasyDict(deepcopy(config_default_representation_nets))
    config.HamGNN_pre.update(dict(cutoff=3., num_types=3, num_layers=1, num_radial=5,
                                  radial_MLP=[8], irreps_node_features=channels,
                                  irreps_edge_sh="0e+1o+2e"))
    irreps = o3.Irreps(channels)
    initial = HamGNNConvE3(config), HamGNNPlusPlusOut(
        irreps, irreps, nao_max=14, ham_only=True, soc_switch=False, spin_constrained=True,
        collinear_spin=True, calculate_sparsity=False, zero_point_shift=False,
        overlap_reference={"mode": "fit", "unit": "eV", "residual_unit": "eV"})

    print(f"Synthetic chain, seed {SEED}, {STEPS} full-batch Adam steps, lr={LR}")
    print("method     c (eV)  RMSE (eV)  gap MAE (eV)  edge overlap")
    for mode in ("direct H", "H0", "H0+cS"):
        model, head = deepcopy(initial)
        c = "-"
        if mode == "H0+cS":
            c = f"{head.overlap_reference.fit(train):.5f}"
        else:
            head.overlap_reference = None
            head.add_H0 = mode == "H0"
        optimizer = torch.optim.Adam([*model.parameters(), *head.parameters()], lr=LR)
        for _ in range(STEPS):
            optimizer.zero_grad()
            (predict(model, head, batch) - y).square().mean().backward()
            optimizer.step()
        with torch.no_grad():
            pred = predict(model.eval(), head.eval(), held_out)
            torch.testing.assert_close(pred, pred[:, [0, 2, 1]].mT)
            rmse = (pred - truth).square().mean().sqrt()
            gap, score = np.mean([spectral_errors(*row) for row in zip(test, truth, pred)], axis=0)
            print(f"{mode:8}  {c:>7}  {rmse:9.6f}  {gap:12.6f}  {score:12.6f}")


if __name__ == "__main__":
    main()
