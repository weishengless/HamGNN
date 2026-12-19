# SPDX-License-Identifier: GPL-3.0-only
"""Physical collinear spectrum and target regressions for independent OpenMX inputs."""
import sys

import numpy as np
import pytest
import torch
import yaml
from e3nn import o3
from torch_geometric.data import Batch, Data

from hamgnn.models.hamgnn_output import HamGNNPlusPlusOut
from hamgnn.models.Model import Model


CHANNELS = o3.Irreps("16x0e+4x0o+16x1o+8x1e+8x2o+12x2e+8x3o+2x3e+2x4e")
K_PATH = [[0., 0., 0.], [.5, 0., 0.]]


def site(z=2, size=5):
    # A single site with opposite periodic images and zero hopping.
    active = torch.arange(13) < size
    energies = torch.zeros(13)
    energies[:size] = torch.tensor([0., 1., 5., 6., 7.])[:size]
    overlap = torch.diag(active.float()).reshape(1, -1)
    h0 = torch.diag(energies).reshape(1, 1, -1).repeat(1, 2, 1)
    shift = torch.tensor([[1, 0, 0], [-1, 0, 0]])
    return Data(
        z=torch.tensor([z]), node_counts=torch.tensor([1]), pos=torch.zeros(1, 3),
        cell=4 * torch.eye(3)[None], cell_shift=shift, nbr_shift=4 * shift.float(),
        edge_index=torch.zeros(2, 2, dtype=torch.long), inv_edge_idx=torch.tensor([1, 0]),
        spin_vec=torch.tensor([[0., 0., 1.]]), spin_length=torch.ones(1),
        h0_independent=True, reference_unit="Hartree", reference_orbitals=active[None],
        Hon0=h0, Hoff0=torch.zeros(2, 2, 169), Hon=h0.clone(), Hoff=torch.zeros(2, 2, 169),
        Sgon=overlap, Sgoff=torch.zeros(2, 169), Son=overlap.clone(), Soff=torch.zeros(2, 169),
    )


def head(size, *, bands=True, reciprocal=False):
    return HamGNNPlusPlusOut(
        CHANNELS, CHANNELS, nao_max=13, ham_only=True, soc_switch=False, spin_constrained=True,
        collinear_spin=True, calculate_band_energy=bands, k_path=K_PATH, num_k=2,
        export_reciprocal_values=reciprocal, get_nonzero_mask_tensor=True,
        overlap_reference=dict(mode="fixed", coefficient=0., unit="Hartree",
                               basis_overrides={2: list(range(size))}),
    )


def features(batch):
    return dict(node_attr=torch.randn(len(batch.z), CHANNELS.dim, requires_grad=True),
                edge_attr=torch.randn(batch.edge_index.size(1), CHANNELS.dim, requires_grad=True))


@pytest.mark.parametrize("reciprocal", [False, True])
def test_joint_filling_and_both_spin_targets(reciprocal):
    model = head(5, reciprocal=reciprocal)
    for parameter in model.parameters():
        torch.nn.init.zeros_(parameter)
    graph = site()
    # The down eigenvectors permute the first two orbitals. Two electrons
    # occupy the up states at 0 and 1. The first empty state is at 4.
    graph.Hon[0, 1].view(13, 13).diagonal()[:5] = torch.tensor([8., 4., 9., 10., 11.])
    batch = Batch.from_data_list([graph])
    output = model(batch, features(batch))
    assert output["band_gap"].item() == pytest.approx(1.)
    assert batch.band_gap.item() == pytest.approx(3.)
    assert output["band_gap_valid"].all() and batch.band_gap_valid.all()
    assert output["wavefunction"].shape == batch.wavefunction.shape
    psi = batch.wavefunction.reshape(2, 2, 5, 5).abs()
    torch.testing.assert_close(psi[0, 0], torch.eye(5))
    torch.testing.assert_close(psi[1, 0], torch.eye(5)[[1, 0, 2, 3, 4]])
    for key in ("wavefunction", "band_gap"):
        loss = dict(prediction=key, target=key, metric=torch.nn.L1Loss(), loss_weight=1.)
        module = Model(torch.nn.Identity(), model, [loss], [])
        actual = module.calculate_loss(batch, output, "training", row_metrics=[])
        expected = (output[key] - batch[key]).abs().mean()
        assert expected > 0
        torch.testing.assert_close(actual, expected)


def test_ragged_reciprocal_export_and_full_basis():
    graphs = [site(2, 1), site(1, 5)]
    for graph in graphs:
        graph.dSon = torch.zeros(1, 169, 3)
        graph.dSoff = torch.zeros(2, 169, 3)
        graph.dSon[0, 0, 0] = .25
    model = head(1, reciprocal=True)
    for parameter in model.parameters():
        torch.nn.init.zeros_(parameter)
    batch = Batch.from_data_list(graphs)
    output = model(batch, features(batch))
    assert output["orbital_counts"].tolist() == output["band_counts"].tolist() == [1, 5]
    assert output["band_gap_valid"].tolist() == batch.band_gap_valid.tolist() == [False, True]
    assert torch.isnan(output["band_gap"][0])
    assert output["HK"].shape == output["wavefunction"].shape == (4, 2, 5, 5)
    assert output["SK"].shape == (2, 2, 5, 5)
    assert output["dSK"].shape == (2, 2, 5, 5, 3)
    assert output["dSK"][0, 0, 0, 0, 0].real.item() == pytest.approx(.25)
    assert output["SK"][0, :, 1:].count_nonzero() == 0
    assert output["wavefunction"][[0, 2], :, 1:].count_nonzero() == 0
    assert output["band_energy"].shape == (12, 2)
    torch.testing.assert_close(output["wavefunction"], batch.wavefunction)
    torch.testing.assert_close(output["band_energy"], batch.band_energy)
    for i, (graph, size) in enumerate(zip(graphs, (1, 5))):
        single = Batch.from_data_list([graph])
        individual = model(single, features(single))
        for key in ("HK", "wavefunction"):
            torch.testing.assert_close(output[key][[i, i + 2], :, :size, :size], individual[key])
        for key in ("SK", "dSK"):
            torch.testing.assert_close(output[key][i, :, :size, :size], individual[key][0])


def test_invalid_target_padding_has_no_effect_on_loss_or_gradients():
    clean = Batch.from_data_list([site(2, 1), site(1, 5)])
    noisy = clean.clone()
    noisy.Hon[0, :, 1:] = float("nan")
    noisy.Hoff[:2, :, 1:] = float("inf")
    model = head(1, bands=False)
    spec = dict(prediction="hamiltonian", target="hamiltonian")
    trainer = Model(torch.nn.Identity(), model,
                    [dict(**spec, metric=torch.nn.MSELoss(), loss_weight=1.)],
                    [dict(**spec, metric=torch.nn.L1Loss())])
    x = features(clean)

    def evaluate(batch):
        out = model(batch, x)
        assert out["mask"].sum((1, 2)).tolist() == [2, 2, 2, 50, 50, 50]
        rows = []
        loss = trainer.calculate_loss(batch, out, "training", row_metrics=rows)
        trainer.log_metrics(batch, out, "validation", row_metrics=rows)
        return loss, torch.tensor(rows[-1][1]), *torch.autograd.grad(loss, tuple(x.values()))

    for actual, expected in zip(evaluate(noisy), evaluate(clean)):
        assert torch.isfinite(actual).all()
        torch.testing.assert_close(actual, expected)
    assert torch.isinf(noisy.Hoff[0, 0, 1])  # Preserve the caller's original blocks.


@pytest.mark.parametrize("size", [1, 5])
def test_cli_keeps_raw_bands_and_handles_undefined_gaps(tmp_path, monkeypatch, capsys, size):
    from DFT_interfaces.openmx import band_cal

    graph = site(2, size)
    graph.reference_unit = "eV"
    graph.Hon[0, 1].view(13, 13).diagonal()[:size] = torch.tensor([4., 8., 9., 10., 11.])[:size]
    blocks = torch.cat([graph.Hon, graph.Hoff]).numpy()
    for key in ("Hon", "Hoff", "Son", "Soff"):
        del graph[key]
    np.savez(tmp_path / "graphs.npz", graph={0: graph})
    np.save(tmp_path / "h.npy", blocks)
    config = dict(nao_max=13, graph_data_path=str(tmp_path / "graphs.npz"),
                  hamiltonian_path=str(tmp_path / "h.npy"), nk=2, save_dir=str(tmp_path),
                  strcture_name="site", spin_colinear=True, auto_mode=False, k_path=K_PATH,
                  label=["G", "X"])
    path = tmp_path / "config.yml"
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(sys, "argv", ["band_cal.py", "--config", str(path)])
    band_cal.main()
    log = capsys.readouterr().out
    assert ("Joint band gap unavailable" if size == 1 else "Joint band gap = 3.0 eV") in log
    for spin in range(2):
        bands = np.loadtxt(tmp_path / f"band_spin{spin}_1.dat")
        assert bands.shape == (size * 2, 2)
        assert bands[0, 1] == pytest.approx(4. * spin)
