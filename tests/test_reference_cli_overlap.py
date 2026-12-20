# SPDX-License-Identifier: GPL-3.0-only
"""The independent OpenMX CLI and the model use the same H and S checks."""
import sys

import numpy as np
import pytest
import yaml

from DFT_interfaces.openmx import band_cal
from test_reference_inputs import dimer
from test_reference_spectra import K_PATH


@pytest.fixture(params=["S", "Sg"])
def overlap_graph(request):
    graph = dimer()
    graph.reference_unit = "eV"
    if request.param == "Sg":
        del graph.Son, graph.Soff
    onsite = graph[request.param + "on"]
    onsite[1, 1] = onsite[1, 13] = .5
    return graph, request.param


def run_cli(graph, tmp_path, monkeypatch, external=None):
    np.savez(tmp_path / "graph.npz", graph={0: graph})
    if external is not None:
        np.save(tmp_path / "h.npy", external)
    config = dict(nao_max=13, graph_data_path=str(tmp_path / "graph.npz"),
                  hamiltonian_path=None if external is None else str(tmp_path / "h.npy"),
                  nk=2, save_dir=str(tmp_path),
                  strcture_name="dimer", spin_colinear=True, auto_mode=False,
                  k_path=K_PATH, label=["G", "X"])
    path = tmp_path / "band.yml"
    path.write_text(yaml.safe_dump(config))
    monkeypatch.setattr(sys, "argv", ["band_cal.py", "--config", str(path)])
    band_cal.main()


def test_cli_preserves_dimer_overlap_and_ignores_padding(overlap_graph, tmp_path, monkeypatch):
    graph, prefix = overlap_graph
    graph[prefix + "on"][:, -1] = float("nan")
    graph[prefix + "off"][:, -1] = float("inf")
    run_cli(graph, tmp_path, monkeypatch)
    bands = np.loadtxt(tmp_path / "band_spin0_1.dat")
    assert bands.shape == (20, 2)
    assert bands[::2, 1].max() == pytest.approx(11.033223, abs=1e-5)


@pytest.mark.parametrize("kind,fault", [
    ("on", "spin"), ("off", "rows"), ("on", "nonfinite"),
    ("off", "asymmetric"), ("on", "missing"), ("off", "missing"),
])
def test_cli_rejects_malformed_overlap_before_solving(overlap_graph, kind, fault, tmp_path, monkeypatch):
    graph, prefix = overlap_graph
    field = prefix + kind
    if fault == "spin":
        graph[field] = graph[field][:, None].repeat(1, 2, 1)
    elif fault == "rows":
        graph[field] = graph[field][:1]
    elif fault == "nonfinite":
        graph[field][0, 0] = float("nan")
    elif fault == "asymmetric":
        graph[field][0, 0] = .5
    else:
        del graph[field]

    monkeypatch.setattr(band_cal, "eigh", lambda *args, **kwargs: pytest.fail("unexpected solve"))
    with pytest.raises(ValueError, match=field):
        run_cli(graph, tmp_path, monkeypatch)


def test_cli_checks_periodic_reverse_indices(tmp_path, monkeypatch):
    graph = dimer()
    graph.inv_edge_idx.zero_()
    with pytest.raises(ValueError, match="inv_edge_idx"):
        run_cli(graph, tmp_path, monkeypatch)


@pytest.mark.parametrize("external", [False, True])
@pytest.mark.parametrize("field,row,slot,value", [
    ("Hoff", 0, 0, 2.), ("Hoff", 1, 0, 2.),
    ("Hon", 0, 1, .25), ("Hon", 1, 0, float("nan")), ("Hoff", 1, 0, float("inf")),
])
def test_cli_validates_physical_h_before_solving(field, row, slot, value, external, tmp_path, monkeypatch):
    graph = dimer()
    graph.reference_unit = "eV"
    graph[field][row, 0, slot] = value
    blocks = None
    if external:
        blocks = np.concatenate([graph.Hon, graph.Hoff])
        del graph.Hon, graph.Hoff
    monkeypatch.setattr(band_cal, "eigh", lambda *args, **kwargs: pytest.fail("unexpected solve"))
    with pytest.raises(ValueError, match=field):
        run_cli(graph, tmp_path, monkeypatch, blocks)


@pytest.mark.parametrize("field,fault", [
    ("Hon", "spin"), ("Hoff", "rows"), ("Hoff", "missing"),
])
def test_cli_rejects_malformed_graph_h(field, fault, tmp_path, monkeypatch):
    graph = dimer()
    if fault == "spin":
        graph.Hon = graph.Hon.transpose(1, 2).contiguous()
    elif fault == "rows":
        graph.Hoff = graph.Hoff[:1]
    else:
        del graph.Hoff
    monkeypatch.setattr(band_cal, "eigh", lambda *args, **kwargs: pytest.fail("unexpected solve"))
    with pytest.raises(ValueError, match=field):
        run_cli(graph, tmp_path, monkeypatch)


@pytest.mark.parametrize("external", [False, True, "swapped"])
def test_cli_masks_padding_on_selected_h_source(external, tmp_path, monkeypatch):
    graph = dimer()
    graph.reference_unit = "eV"
    graph.Hon[:, :, -1] = float("nan")
    graph.Hoff[:, :, -1] = float("inf")
    blocks = None
    if external:
        blocks = np.concatenate([graph.Hon, graph.Hoff])
        if external == "swapped":
            blocks = blocks.astype(blocks.dtype.newbyteorder("S"))
        graph.Hoff[0, 0, 0] = 2.  # Unused labels must not override the export.
    run_cli(graph, tmp_path, monkeypatch, blocks)
    for spin in range(2):
        bands = np.loadtxt(tmp_path / f"band_spin{spin}_1.dat")
        assert bands[::2, 1].max() == pytest.approx(8. + spin)
