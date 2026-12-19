# SPDX-License-Identifier: GPL-3.0-only
"""Synthetic native OpenMX payloads, including two images of the same pair."""
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import struct
import subprocess

import numpy as np
import pytest
import torch
import yaml
from torch_geometric.data import Batch

from DFT_interfaces.openmx.magnetism import cli
from DFT_interfaces.openmx.magnetism.config import ConfigError
from DFT_interfaces.openmx.magnetism.graph_data import build_collinear_graph
from hamgnn.models.overlap_reference import OverlapReference


DAT = """
scf.SpinPolarization On
scf.SpinOrbit.Coupling off
<Definition.of.Atomic.Species
H   H6.0-s1p1 H_PBE19
He  He8.0-s1  He_PBE19
Definition.of.Atomic.Species>
Atoms.SpeciesAndCoordinates.Unit AU
<Atoms.SpeciesAndCoordinates
1 H  0 0 0  0.7 0.3
2 He 1 0 0  0.5 1.5
Atoms.SpeciesAndCoordinates>
Atoms.UnitVectors.Unit AU
<Atoms.UnitVectors
 4 1 0
 0 5 0
 0 0 6
Atoms.UnitVectors>
"""
STD = "MD= 1  SCF= 3\nUtot = -8.123"
BASIS = {"H": {"basis": [0, 3, 4, 5], "spin": [0.5, 0.5]}, "He": {"basis": [0], "spin": [1., 1.]}}


def payload(reference=False):
    def sites(v):
        return [(np.eye(4) * v).ravel().tolist(), [v]]

    def edges(v):
        return [[v, 0, 0, 0], [v, 0, 0, 0], [0, v, 0, 0], [0, v, 0, 0]]

    channels = [2.] if reference else [3., 4.]
    return dict(
        cell=[[4, 1, 0], [0, 5, 0], [0, 0, 6]],
        pos=[[0, 0, 0], [1, 0, 0]], edge_index=[[0, 1, 0, 1], [1, 0, 1, 0]],
        inv_edge_idx=[1, 0, 3, 2],
        cell_shift=[[0, 0, 0], [0, 0, 0], [1, 0, 0], [-1, 0, 0]],
        nbr_shift=[[0, 0, 0], [0, 0, 0], [4, 1, 0], [-4, -1, 0]],
        Hon=[sites(v) for v in channels], Hoff=[edges(v / 10) for v in channels],
        Son=sites(1. if reference else 1.1), Soff=edges(.07 if reference else .03),
    )


def pack(h0, **kwargs):
    return build_collinear_graph(DAT, STD, payload(), BASIS, 14, h0_payload=h0, independent_reference=True, **kwargs)


def test_independent_reference_has_own_overlap_and_initial_spins():
    h0 = payload(True)
    g = pack(h0)
    assert g.h0_independent is True and g.reference_unit == "Hartree"
    assert g.reference_orbitals.dtype == torch.bool and g.reference_orbitals.shape == (2, 14)
    assert g.reference_orbitals[0].nonzero().flatten().tolist() == [0, 3, 4, 5]
    assert g.reference_orbitals[1].nonzero().flatten().tolist() == [0]
    assert g.Hon0.shape == (2, 2, 196) and g.Hoff0.shape == (4, 2, 196)
    assert g.Sgon.shape == (2, 196) and g.Sgoff.shape == (4, 196)
    torch.testing.assert_close(g.Hon0[:, 0], g.Hon0[:, 1])
    torch.testing.assert_close(g.Hoff0[:, 0], g.Hoff0[:, 1])
    assert g.Sgon[0, 0] == 1. and g.Son[0, 0] == 1.1
    assert g.Sgoff[2, 3 * 14] == .07 and g.Soff[2, 3 * 14] == .03
    torch.testing.assert_close(g.spin_length * g.spin_vec[:, 2], torch.tensor([.4, -1.]))
    assert g.cell_shift[:, 0].tolist() == [0, 0, 1, -1]
    assert g.Hoff0[2, 1, 3 * 14] == g.Hoff0[3, 1, 3] == .2
    unlabelled = build_collinear_graph(
        DAT, None, None, BASIS, 14, h0_payload=h0, independent_reference=True, reference_only=True,
    )
    labels = {"Hon", "Hoff", "Son", "Soff", "max_scf", "total_energy"}
    assert set(g.keys()) - labels == set(unlabelled.keys())
    for key, value in unlabelled.items():
        if torch.is_tensor(value):
            torch.testing.assert_close(value, g[key])
    batch = Batch.from_data_list([unlabelled, unlabelled])
    assert batch.h0_independent.tolist() == [True, True]
    assert batch.reference_unit == ["Hartree"] * 2
    assert batch.reference_orbitals.shape == (4, 14)
    ref = OverlapReference(mode="fixed", coefficient=.25, unit="Hartree")
    onsite, offsite = ref.blocks(batch)
    torch.testing.assert_close(onsite[:, 0], batch.Hon0[:, 0] + .25 * batch.Sgon)
    torch.testing.assert_close(offsite[:, 0], batch.Hoff0[:, 0] + .25 * batch.Sgoff)


def test_tolerate_roundoff_but_use_exactly_one_shared_channel():
    h0 = payload(True)
    for key in ("Hon", "Hoff"):
        h0[key].append(deepcopy(h0[key][0]))
        h0[key][1][0][0] += 1e-10
    graph = pack(h0)
    assert torch.equal(graph.Hon0[:, 0], graph.Hon0[:, 1])
    h0["Hoff"][1][1][0] += .1
    with pytest.raises(ConfigError, match="both spins"):
        pack(h0)


def test_compact_openmx_basis_has_two_s_slots_before_p():
    basis = {**BASIS, "H": {"basis": [0, 2, 3, 4]}}
    g = build_collinear_graph(DAT, STD, payload(), basis, 13, h0_payload=payload(True), independent_reference=True)
    assert g.reference_orbitals[0].nonzero().flatten().tolist() == [0, 2, 3, 4]
    assert g.Sgoff[2, 2 * 13] == .07


def test_case_insensitive_openmx_keywords_and_trailing_whitespace():
    text = (DAT.replace("Definition.of.Atomic.Species", "definition.of.atomic.species")
            .replace("Atoms.", "atoms.").replace("Unit AU", "unit AU  \t"))
    build_collinear_graph(text, STD, payload(), BASIS, 14, h0_payload=payload(True), independent_reference=True)
    # Same orbital count, different order. Lowercase keys must still trigger the PAO check.
    with pytest.raises(ConfigError, match="PAO"):
        build_collinear_graph(text.replace("s1p1", "s4"), STD, payload(), BASIS, 14,
                              h0_payload=payload(True), independent_reference=True)


@pytest.mark.parametrize("name", ["Son", "Sgon"])
def test_zero_overlap_from_incomplete_read(name):
    scf, geometry = payload(), payload(True)
    (geometry if name == "Sgon" else scf)["Son"][0][-1] = 0.
    with pytest.raises(ConfigError, match=f"{name} requires a positive diagonal"):
        build_collinear_graph(DAT, STD, scf, BASIS, 14, h0_payload=geometry, independent_reference=True)
    # Preserve legacy handling of graphs without independent reference data.
    build_collinear_graph(DAT, STD, scf, BASIS, 14)


@pytest.mark.parametrize("name,spin", [
    ("Hon", 0), ("Hon", 1), ("Hoff", 0), ("Hoff", 1), ("Son", None), ("Soff", None),
])
def test_reject_asymmetric_physical_blocks(name, spin):
    scf = payload()
    blocks = scf[name] if spin is None else scf[name][spin]
    blocks[0][1 if name.endswith("on") else 0] = .8
    with pytest.raises(ConfigError, match=f"SCF {name}.*Hermitian"):
        build_collinear_graph(DAT, STD, scf, BASIS, 14, h0_payload=payload(True), independent_reference=True)
    # Strict checks only apply to the new mode.
    build_collinear_graph(DAT, STD, scf, BASIS, 14)


@pytest.mark.parametrize("source", ["H0", "SCF"])
def test_lattice_axis_without_periodic_images(source):
    scf, geometry = payload(), payload(True)
    selected = geometry if source == "H0" else scf
    # No stored image samples the vacuum axis. The translations still agree.
    selected["cell"][2][2] = 20
    with pytest.raises(ConfigError, match="lattice"):
        build_collinear_graph(DAT, STD, scf, BASIS, 14, h0_payload=geometry, independent_reference=True)
    # Direct Python callers with old reader payloads retain a warned fallback.
    del selected["cell"]
    with pytest.warns(RuntimeWarning, match=f"{source} payload has no cell"):
        build_collinear_graph(DAT, STD, scf, BASIS, 14, h0_payload=geometry, independent_reference=True)


@pytest.fixture(scope="module")
def native_reader(tmp_path_factory):
    compiler = shutil.which("cc")
    if compiler is None:
        pytest.skip("A C compiler is required to test read_openmx")
    source = Path(__file__).resolve().parents[1] / "DFT_interfaces/openmx/openmx_postprocess/read_openmx.c"
    reader = tmp_path_factory.mktemp("openmx") / "read_openmx"
    subprocess.run([compiler, "-std=c99", "-O2", source, "-o", reader], check=True)
    return reader


def _native_header(endian, spin):
    # OpenMX v3, one atom, one s orbital, no periodic neighbors.
    return (
        struct.pack(endian + "7i", 1, 12 + spin, 1, 0, 0, 0, 1)
        + bytes(4 * 8 + 4 * 4)  # atv and atv_ijk
        + struct.pack(endian + "4i", 1, 0, 1, 0)  # orbitals, FNAN, natn, ncn
        + struct.pack(endian + "12d", 0, 4, 1, 0, 0, 0, 5, 0, 0, 0, 0, 6)
        + bytes((12 + 4) * 8)  # rtv, Gxyz
    )


def test_native_reader_requires_complete_hamiltonian_and_overlap(tmp_path, native_reader):
    reader, path = native_reader, tmp_path / "overlap.scfout"
    for endian in ("<", ">"):
        record = _native_header(endian, 0) + struct.pack(endian + "2d", -0.125, 1.)
        path.write_bytes(record)
        hs = cli._read_fresh(reader, path)
        assert hs["Hon"] == [[[-0.125]]] and hs["Son"] == [[1.]]
        assert hs["cell"] == [[4, 1, 0], [0, 5, 0], [0, 0, 6]]
        for end in (5, 30, -9, -1):
            path.write_bytes(record[:end])
            with pytest.raises(ConfigError, match="Short read in SCFOUT"):
                cli._read_fresh(reader, path)

        # Noncollinear records require the angular momentum block after D_OLP.
        nc = _native_header(endian, 3) + struct.pack(endian + "8d", *([0.] * 7), 1.)  # H, iH, S
        tail = struct.pack(endian + "6d", 0., 0., 0., .9, .8, .7)
        for end in (0, 23, 40, 47):
            path.write_bytes(nc + tail[:end])
            with pytest.raises(ConfigError, match="Short read in SCFOUT"):
                cli._read_fresh(reader, path)
        path.write_bytes(nc + tail)
        assert cli._read_fresh(reader, path)["Lon"] == [[[.9, .8, .7]]]


@pytest.fixture
def inference_config(tmp_path):
    single_atom = DAT.replace("1 H  0 0 0  0.7 0.3\n2 He 1 0 0  0.5 1.5", "1 He 0 0 0  1 1")
    (tmp_path / "openmx.dat").write_text(single_atom)
    settings = dict(independent_reference=True, reference_only=True,
                    scfout_file_name="openmx.scfout", h0_scfout_file_name="overlap.scfout")
    return dict(species={"overrides": BASIS}, graph_data=settings)


@pytest.mark.parametrize("alias", ["same_path", "symlink", "hardlink"])
@pytest.mark.parametrize("dry_run", [False, True])
def test_reference_only_rejects_explicit_target_alias(tmp_path, inference_config, alias, dry_run):
    settings = inference_config["graph_data"]
    target = tmp_path / settings["scfout_file_name"]
    h0 = tmp_path / settings["h0_scfout_file_name"]
    # Equal SCF spin channels would otherwise pass the geometry-only checks.
    target.write_bytes(_native_header("<", 1) + struct.pack("<3d", -.75, -.75, 1.))
    if alias == "same_path":
        settings["h0_scfout_file_name"] = target.name
    elif alias == "symlink":
        h0.symlink_to(target.name)
    else:
        os.link(target, h0)
    with pytest.raises(ConfigError, match="different files"):
        cli._pack_graph_for_root(tmp_path, inference_config, "collinear", None, 14, dry_run=dry_run)


@pytest.mark.parametrize("target", ["missing", "distinct", "unspecified"])
def test_reference_only_needs_no_target(tmp_path, native_reader, inference_config, target):
    settings = inference_config["graph_data"]
    geometry = tmp_path / "geometry.scfout"
    geometry.write_bytes(_native_header("<", 0) + struct.pack("<2d", -.125, 1.))
    (tmp_path / settings["h0_scfout_file_name"]).symlink_to(geometry.name)
    if target == "distinct":
        (tmp_path / settings["scfout_file_name"]).write_bytes(b"must not be read")
    elif target == "unspecified":
        # Discovering geometry.scfout as a target would falsely reject this link.
        del settings["scfout_file_name"]
    args = (tmp_path, inference_config, "collinear", native_reader, 14)
    assert cli._pack_graph_for_root(*args, dry_run=True) == tmp_path
    graph = cli._pack_graph_for_root(*args)
    assert graph.h0_independent and "Hon" not in graph
    assert graph.Hon0[0, :, 0].tolist() == [-.125, -.125]


def test_legacy_fallback_is_unmarked_and_opt_in_rejects_copies():
    graph = build_collinear_graph(DAT, STD, payload(), BASIS, 14)
    assert torch.equal(graph.Hon0, graph.Hon) and torch.equal(graph.Hoff0, graph.Hoff)
    assert "h0_independent" not in graph and "Sgon" not in graph
    with pytest.raises(ConfigError, match="independent"):
        pack(None)
    copied = payload()
    copied["Hon"].pop()
    copied["Hoff"].pop()
    with pytest.raises(ConfigError, match="duplicates"):
        pack(copied)
    # The tiny difference vanishes in the saved float32 tensors.
    copied["Hon"][0][0][0] += 1e-10
    with pytest.raises(ConfigError, match="duplicates"):
        pack(copied)
    copied["Hon"][0][0][0] += 1e-5
    pack(copied)
    with pytest.raises(ConfigError, match="initial"):
        pack(payload(True), spin_length=[0., 0.], spin_vec=[[0., 0., 0.]] * 2)


@pytest.mark.parametrize("key,value,match", [
    ("pos", [[0, 0, 0], [1.2, 0, 0]], "pos"),
    ("h0_independent", False, "independent"),
    ("cell", np.eye(3).tolist(), "lattice"),
    ("z", [2, 1], "atom order"),
    ("species", ["He", "H"], "atom order"),
    ("basis", [[0, 3, 5, 4], [0]], "orbital order"),
    ("inv_edge_idx", [3, 2, 1, 0], "reverse edges"),
    ("cell_shift", [[0, 0, 0]] * 4, "Duplicate"),
    ("nbr_shift", [[0, 0, 0]] * 4, "nbr_shift"),
    ("Son", [[1], [1]], "block size"),
    ("energy_unit", "eV", "Hartree"),
    ("iHon", [], "SOC"),
])
def test_invalid_reference_payloads(key, value, match):
    h0 = payload(True)
    h0[key] = value
    with pytest.raises(ConfigError, match=match):
        pack(h0)


def test_wrong_image_even_with_consistent_inverse_and_cartesian_shifts():
    h0 = payload(True)
    for key in ("cell_shift", "nbr_shift"):
        h0[key] = h0[key][2:] + h0[key][:2]
    with pytest.raises(ConfigError, match="cell_shift"):
        pack(h0)
    with pytest.raises(ConfigError, match="basis"):
        build_collinear_graph(DAT, STD, payload(), {**BASIS, "H": {"basis": [0, 1, 4, 5]}}, 14,
                              h0_payload=payload(True), independent_reference=True)


@pytest.mark.parametrize("before,after,match", [
    ("Coupling off", "Coupling on", "SOC"),
    ("2 He 1", "3 He 1", "indices"),
    ("0 0 6", "0 0 0", "lattice"),
])
def test_reject_bad_openmx_input(before, after, match):
    with pytest.raises(ConfigError, match=match):
        build_collinear_graph(DAT.replace(before, after), STD, payload(), BASIS, 14,
                              h0_payload=payload(True), independent_reference=True)


def test_bad_reverse_block_and_zero_edges():
    h0 = payload(True)
    h0["Soff"][0][0] += 1
    with pytest.raises(ConfigError, match="Hermitian"):
        pack(h0)
    h0.update(edge_index=[[], []], cell_shift=[], inv_edge_idx=[], nbr_shift=[], Soff=[], Hoff=[[]])
    graph = build_collinear_graph(DAT, None, None, BASIS, 14, h0_payload=h0,
                                  independent_reference=True, reference_only=True)
    assert graph.Hoff0.shape == (0, 2, 196)
    assert graph.Sgoff.shape == (0, 196)
    assert graph.nbr_shift.shape == graph.cell_shift.shape == (0, 3)


def test_cli_label_free_and_isolated_reader(tmp_path):
    # Behave like read_openmx, including a successful exit without HS.json.
    reader = tmp_path / "reader"
    reader.write_text('#!/bin/sh\nif test -s "$1"; then cp "$1" HS.json; fi\n')
    reader.chmod(0o755)
    (tmp_path / "openmx.dat").write_text(DAT)
    h0 = tmp_path / "geom.scfout"
    h0.write_text(json.dumps(payload(True)))
    settings = dict(independent_reference=True, reference_only=True, h0_scfout_file_name=h0.name,
                    nao_max=14, read_openmx=str(reader))
    config = dict(inputs={"patterns": [str(tmp_path)]}, outputs={"directory": str(tmp_path)},
                  species={"overrides": BASIS}, graph_data=settings)
    path = tmp_path / "config.yml"
    path.write_text(yaml.safe_dump(config))
    assert cli.main(["pack-graph-data", "--config", str(path), "--dry-run"]) == 0
    assert cli.main(["pack-graph-data", "--config", str(path)]) == 0
    with np.load(tmp_path / "graph_data.npz", allow_pickle=True) as data:
        g = data["graph"].item()[0]
    assert "Hon" not in g and g.h0_independent

    old_reader = payload(True)
    del old_reader["cell"]
    h0.write_text(json.dumps(old_reader))
    with pytest.raises(ConfigError, match="Missing cell.*Rebuild read_openmx"):
        cli._pack_graph_for_root(tmp_path, config, "collinear", reader, 14)
    h0.write_text(json.dumps(payload(True)))

    settings["reference_only"] = False
    (tmp_path / "openmx.std").write_text(STD)
    (tmp_path / "openmx.out").write_text("Mulliken populations\n Up spin Down spin\n 1 H 8 1 9 7\n 2 He 0 2 2 -2")
    (tmp_path / "openmx.scfout").write_text(json.dumps(payload()))
    train = cli._pack_graph_for_root(tmp_path, config, "collinear", reader, 14)
    torch.testing.assert_close(train.spin_length, g.spin_length)
    settings["scfout_file_name"] = h0.name
    with pytest.raises(ConfigError, match="different files"):
        cli._pack_graph_for_root(tmp_path, config, "collinear", reader, 14, dry_run=True)
    settings["scfout_file_name"] = "openmx.scfout"
    (tmp_path / "HS.json").write_text(json.dumps(payload(True)))
    h0.write_text("")
    with pytest.raises(ConfigError, match="HS.json"):
        cli._pack_graph_for_root(tmp_path, config, "collinear", reader, 14)


@pytest.mark.parametrize("options,mode", [
    (dict(independent_reference=True), "collinear"),
    (dict(independent_reference="false"), "collinear"),
    (dict(reference_only=True), "collinear"),
    (dict(independent_reference=True, h0_scfout_file_name="H0.scfout"), "non_collinear"),
])
def test_invalid_cli_options(options, mode):
    with pytest.raises(ConfigError):
        cli._reference_options({"graph_data": options}, mode)
