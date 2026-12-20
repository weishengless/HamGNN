# SPDX-License-Identifier: GPL-3.0-only
"""Collinear reference integration, using real heads, band solver and Lightning."""
from pathlib import Path
import sys

import numpy as np
import pytest
import torch
import yaml
from e3nn import o3
from torch_geometric.data import Batch, Data

from hamgnn.config.config_parsing import config_default_representation_nets, load_config
from hamgnn.data.graph_data import graph_data_module
from hamgnn.main import build_hamgnn_model
from hamgnn.models.Model import Model
from hamgnn.models.continuous_collinear import collinear_blocks, prepare_graphs
from hamgnn.models.hamgnn_output import HamGNNPlusPlusOut
from hamgnn.models.overlap_reference import HARTREE_TO_EV


CHANNELS = o3.Irreps(config_default_representation_nets["HamGNN_pre"]["irreps_node_features"])
TAPER = {"width": 1., "radii": {"6": 1.5}}


def example(c=-.125, *, labels=True):
    # 2 carbons, two images of one bond, 13 valid orbitals on each atom.
    eye = torch.eye(13).flatten()
    shifts = torch.tensor([[0, 0, 0], [0, 0, 0], [-1, 0, 0], [1, 0, 0]])
    h0 = torch.diag(torch.linspace(-1., 1., 13)).flatten()
    graph = Data(
        z=torch.tensor([6, 6]), cell=4 * torch.eye(3)[None], node_counts=torch.tensor([2]),
        pos=torch.tensor([[0., 0., 0.], [1.5, 0., 0.]]), cell_shift=shifts,
        nbr_shift=shifts.float() * 4, edge_index=torch.tensor([[0, 1, 0, 1], [1, 0, 1, 0]]),
        inv_edge_idx=torch.tensor([1, 0, 3, 2]),
        spin_length=torch.ones(2), spin_vec=torch.tensor([[0., 0., 1.], [0., 0., -1.]]),
        reference_orbitals=torch.ones(2, 13, dtype=torch.bool),
        reference_unit="Hartree", h0_independent=True,
        Hon0=h0.repeat(2, 2, 1), Hoff0=(.05 * eye).repeat(4, 2, 1),
        Sgon=eye.repeat(2, 1), Sgoff=eye * torch.tensor([[.15], [.15], [.06], [.06]]),
    )
    if labels:
        graph.Son, graph.Soff = graph.Sgon.clone(), graph.Sgoff.clone()
        graph.Hon = graph.Hon0 + c * graph.Son[:, None]
        graph.Hoff = graph.Hoff0 + c * graph.Soff[:, None]
    return graph


def head(reference=None, **kwargs):
    args = dict(nao_max=13, ham_only=True, soc_switch=False, spin_constrained=True,
                collinear_spin=True, overlap_reference=reference)
    return HamGNNPlusPlusOut(CHANNELS, CHANNELS, **{**args, **kwargs})


def features(batch):
    return {"node_attr": torch.randn(len(batch.z), CHANNELS.dim),
            "edge_attr": torch.randn(batch.edge_index.size(1), CHANNELS.dim)}


@pytest.mark.parametrize("options", [
    {"add_H0": True}, {"zero_point_shift": True}, {"soc_switch": True},
    {"collinear_spin": False}, {"spin_constrained": False}, {"ham_only": False},
    {"use_learned_weight": False}, {"symmetrize": False},
])
def test_conflicting_settings_fail_before_training(options):
    with pytest.raises(ValueError, match="overlap_reference"):
        head({"mode": "fit"}, **options)


def test_opt_in_only_and_batched_label_free_reconstruction():
    torch.manual_seed(321)
    legacy = head()
    assert not any("overlap_reference" in k for k in legacy.state_dict())
    old = head()
    old.load_state_dict(legacy.state_dict(), strict=True)
    model = head({"mode": "fit", "unit": "Hartree"})
    model.overlap_reference.fit([example()])
    pair = Batch.from_data_list([example(), example(50.)])
    unlabeled = Batch.from_data_list([example(labels=False), example(labels=False)])
    x = features(pair)
    with torch.no_grad():
        y = model(pair, x)["hamiltonian"]
        without = model(unlabeled, x)
    torch.testing.assert_close(y, without["hamiltonian"])
    assert torch.isfinite(without["sparsity_ratio"])
    assert "hamiltonian" not in unlabeled and "Hon" not in unlabeled
    inv = torch.tensor([0, 1, 3, 2, 5, 4])
    for crystal in y.reshape(2, 6, 2, 13, 13):
        torch.testing.assert_close(crystal, crystal[inv].transpose(-1, -2))
    assert not torch.equal(y, pair.hamiltonian)


@torch.no_grad()
def test_nonzero_residual_converts_with_graph_units_on_both_paths():
    torch.manual_seed(219)
    saved = head(dict(mode="fixed", coefficient=.25, unit="eV")).state_dict()
    model = head(dict(mode="fit", residual_unit="eV"))
    model.load_state_dict(saved)
    assert model.overlap_reference.residual_unit == "Hartree"
    ha, ev = example(labels=False), example(labels=False)
    ev.reference_unit = "eV"
    ev.Hon0 *= HARTREE_TO_EV
    ev.Hoff0 *= HARTREE_TO_EV
    x = features(ha)

    def predictions(graph):
        batch = Batch.from_data_list([graph])
        pairs = prepare_graphs(batch, torch.arange(4), torch.full((2,), 2.), 4., 1.)
        continuous = collinear_blocks(model, pairs, x, torch.tensor([1., -1.]))
        native = model(batch, x)["hamiltonian"]
        return native, continuous

    on, off = model.overlap_reference.blocks(ha)
    baseline = torch.cat((on, off)).expand(-1, 2, -1)
    for in_ha, in_ev in zip(predictions(ha), predictions(ev)):
        assert not torch.allclose(in_ha[:2], baseline[:2])
        assert not torch.allclose(in_ha[2:], baseline[2:])
        torch.testing.assert_close(in_ev, in_ha * HARTREE_TO_EV, atol=2e-5, rtol=2e-5)


def test_physical_bands_inference_and_reciprocal_export():
    model = head({"mode": "fixed", "coefficient": -.125, "unit": "Hartree"},
                 calculate_band_energy=True, num_k=2, band_num_control=2,
                 k_path=[[0., 0., 0.], [.5, 0., 0.]])
    for p in model.parameters():
        torch.nn.init.zeros_(p)
    labeled = Batch.from_data_list([example()])
    x = features(labeled)
    pred = model(labeled, x)
    torch.testing.assert_close(pred["hamiltonian"], labeled.hamiltonian)
    torch.testing.assert_close(pred["band_energy"], labeled.band_energy)
    # H0 + cS produces a uniform shift, including away from Gamma.
    baseline = model.calculate_band_energies(labeled.Hon0[:, 0], labeled.Hoff0[:, 0], labeled)[0]
    torch.testing.assert_close(pred["band_energy"], baseline.repeat(2, 1) - .125)
    fresh = Batch.from_data_list([example(labels=False)])
    model.export_reciprocal_values = True
    exported = model(fresh, x)
    assert exported["dSK"] is None
    torch.testing.assert_close(exported["band_energy"], pred["band_energy"])
    torch.testing.assert_close(exported["HK"], exported["HK"].mH)
    assert "band_energy" not in fresh
    # The two offsite images at Gamma contribute to the same matrix entry.
    assert exported["HK"][0, 0, 0, 13].real.item() == pytest.approx(.10 - .125 * .21)
    fresh.dSon = torch.zeros(2, 169, 3)
    fresh.dSoff = torch.zeros(4, 169, 3)
    assert torch.count_nonzero(model(fresh, x)["dSK"]) == 0


def test_continuous_selected_image_taper_and_derivatives():
    batch = Batch.from_data_list([example(labels=False)])
    batch.pos.requires_grad_()
    batch.dSoff = torch.arange(4., dtype=batch.pos.dtype)[:, None, None].expand(-1, 169, 3)
    # Select the second image only, in reverse order. It has a gate of 1/2.
    selected = prepare_graphs(batch, torch.tensor([3, 2]), torch.full((2,), 1.5), 4., 1.)
    torch.testing.assert_close(selected.output.dSoff, batch.dSoff[[3, 2]])
    model = head(dict(mode="fixed", coefficient=1., unit="Hartree", taper=TAPER))
    for p in model.parameters():
        torch.nn.init.zeros_(p)
    y = collinear_blocks(model, selected, features(batch), torch.ones(2))
    assert y[0, 0, 0].item() == pytest.approx(0.)
    assert y[2, 0, 0].item() == pytest.approx(.5 * (.05 + .06))
    torch.testing.assert_close(y[:, 0], y[:, 1])
    dy, = torch.autograd.grad(y[2, 0, 0], batch.pos)
    assert dy[1, 0].item() == pytest.approx(1.875 * .11)
    # A larger support radius gives a unit gate at the same distance.
    selected = prepare_graphs(batch, torch.tensor([3, 2]), torch.full((2,), 1.75), 4., 1.)
    with pytest.raises(ValueError, match="envelope"):
        collinear_blocks(model, selected, features(batch), torch.ones(2))


def test_periodic_exchange_adds_tapered_reference_once():
    torch.manual_seed(413)
    batch = Batch.from_data_list([example(labels=False)])
    batch.pos.requires_grad_()
    rows = torch.tensor([3, 0, 2, 1])
    pairs = prepare_graphs(batch, rows, torch.full((2,), 1.5), 4., 1.)
    x = features(batch)
    spin = torch.tensor([.75, -.25], requires_grad=True)
    c = -.125
    model = head(dict(mode="fixed", coefficient=c, unit="Hartree", taper=TAPER)).eval()
    h = collinear_blocks(model, pairs, x, spin, exchange_mode="periodic")

    # Reuse the same learned weights to isolate the geometry contribution.
    model.overlap_reference = None
    residual = collinear_blocks(model, pairs, x, spin, exchange_mode="periodic")
    assert not torch.allclose(residual, collinear_blocks(model, pairs, x, spin))

    # The two images at distances 2.5 and 1.5 have gates 1/2 and 1.
    gate = torch.tensor([.5, 1., .5, 1.])[:, None, None]
    on = batch.Hon0 + c * batch.Sgon[:, None]
    off = batch.Hoff0[rows] + c * batch.Sgoff[rows, None]
    torch.testing.assert_close(h, residual + torch.cat((on, gate * off)))

    splitting = h[:, 0] - h[:, 1]
    ds, = torch.autograd.grad(splitting.square().sum(), spin, retain_graph=True)
    assert torch.isfinite(ds).all() and ds.abs().max() > 0
    dr, = torch.autograd.grad(h[2, 0, 0] - residual[2, 0, 0], batch.pos)
    slope = 1.875 * (.05 + c * .06)
    torch.testing.assert_close(dr[:, 0], dr.new_tensor([-slope, slope]))


def test_fit_split_and_lightning_checkpoint(tmp_path):
    import lightning.pytorch as pl
    from lightning.pytorch.loggers import CSVLogger

    cfg = tmp_path / "config.yml"
    cfg.write_text("""
representation_nets:
  HamGNN_pre:
    num_layers: 1
    num_types: 8
    num_radial: 4
    radial_MLP: [8]
    irreps_node_features: 16x0e+4x0o+16x1o+8x1e+8x2o+12x2e+8x3o+2x3e+2x4e
    irreps_edge_sh: 0e+1o+2e
output_nets:
  HamGNN_out:
    nao_max: 13
    collinear_spin: true
    spin_constrained: true
    zero_point_shift: false
    add_H0: false
    overlap_reference:
      mode: fit
      unit: Hartree
""")
    config = load_config(str(cfg))
    net, out, _ = build_hamgnn_model(config)
    model_args = dict(representation=net, output=out, losses=config.losses_metrics.losses,
                      validation_metrics=config.losses_metrics.metrics)
    model = Model(**model_args)
    split = tmp_path / "indices.npz"
    np.savez(split, train_idx=[1, 3], val_idx=[2], test_idx=[0])
    data = graph_data_module([example(3.), example(-.25), example(6.), example(-.5)],
                             split_file=str(split), batch_size=2, num_workers=0)
    opts = dict(accelerator="cpu", devices=1, max_epochs=1, limit_val_batches=0,
                logger=CSVLogger(str(tmp_path)), enable_progress_bar=False, enable_checkpointing=False)
    trainer = pl.Trainer(**opts)
    trainer.fit(model, datamodule=data)
    assert out.overlap_reference.coefficient == pytest.approx(-.375)
    path = tmp_path / "weights.ckpt"
    trainer.save_checkpoint(path)
    clean = Batch.from_data_list([example(labels=False)])
    expected = model.eval()(clean.clone())["hamiltonian"].detach()
    net2, out2, _ = build_hamgnn_model(config)
    model_args.update(representation=net2, output=out2)
    loaded = Model.load_from_checkpoint(path, **model_args).eval()
    torch.testing.assert_close(loaded(clean.clone())["hamiltonian"], expected)
    assert out2.overlap_reference.coefficient == pytest.approx(-.375)
    altered = graph_data_module([example(50.)] * 4, split_file=str(split), batch_size=2, num_workers=0)
    pl.Trainer(**opts).fit(loaded, datamodule=altered, ckpt_path=str(path))
    assert out2.overlap_reference.coefficient == pytest.approx(-.375)
    # The CLI test path exports predictions without inventing labels.
    test_data = graph_data_module([example(labels=False)], num_workers=0, test_mode=True)
    trainer.test(loaded, datamodule=test_data)
    exported = np.load(Path(opts["logger"].log_dir) / "prediction_hamiltonian.npy")
    np.testing.assert_allclose(exported, expected.numpy(), atol=1e-6)


def test_config_orbital_mapping_and_reload(tmp_path):
    path = tmp_path / "orbitals.yaml"
    path.write_text("""
output_nets:
  HamGNN_out:
    overlap_reference:
      mode: fixed
      coefficient: 0.1
      basis_overrides:
        6: [0, 2, 3, 4]
      taper:
        width: 1.0
        radii: {6: 1.5}
""")
    args = load_config(str(path)).output_nets.HamGNN_out.overlap_reference
    model = head(args)
    assert model.basis_def[6] == [0, 2, 3, 4]
    x = example(labels=False)
    x.reference_orbitals[:, [1, *range(5, 13)]] = False
    model.overlap_reference.blocks(x)
    with pytest.raises(ValueError, match="mapping"):
        head(dict(mode="fit")).load_state_dict(model.state_dict())
    with pytest.raises(ValueError, match="whole"):
        head(dict(mode="fit", basis_overrides={6: [0, 2, 3]}))


def test_band_cli_reads_physical_h_and_unlabelled_geometry(tmp_path, monkeypatch):
    from DFT_interfaces.openmx import band_cal

    data = example()
    physical = torch.cat([data.Hon, data.Hoff]).numpy()
    path = tmp_path / "geometry.npz"
    np.savez(path, graph={0: example(labels=False)})
    np.save(tmp_path / "pred.npy", physical)
    cfg = dict(nao_max=13, graph_data_path=str(path), hamiltonian_path=str(tmp_path / "pred.npy"),
               nk=2, save_dir=str(tmp_path), strcture_name="synthetic", spin_colinear=True,
               auto_mode=False, k_path=[[0., 0., 0.], [.5, 0., 0.]], label=["G", "X"])
    config = tmp_path / "band.yml"
    config.write_text(yaml.safe_dump(cfg))
    monkeypatch.setattr(sys, "argv", ["band_cal.py", "--config", str(config)])
    band_cal.main()
    for spin in range(2):
        bands = np.loadtxt(tmp_path / f"band_spin{spin}_1.dat")
        # Gamma: lowest H0 onsite -1, hopping .10, overlap off-diagonal .21.
        expected = min((-1 + s * .10) / (1 + s * .21) for s in (-1, 1)) - .125
        assert bands[0, 1] == pytest.approx(expected * HARTREE_TO_EV, abs=2e-5)
