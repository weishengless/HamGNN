# SPDX-License-Identifier: GPL-3.0-only
"""Verify the requested frame even when H0, S0 and their archive agree."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import graph_data_gen_abacus as gen


def log(x):
    return f"""READING UNITCELL INFORMATION
lattice constant (Bohr) = 1
reading atom type 1
atom label = Si
L=0, number of zeta = 2
L=1, number of zeta = 2
L=2, number of zeta = 1
number of atoms for this type = 2
valence electrons = 4
Lattice vectors: Cartesian
10 0 0
0 10 0
0 0 10
DIRECT COORDINATES
Si1 0 0 0
Si2 {x} 0 0
Finish Time
"""


def stru(x):
    return ("ATOMIC_SPECIES\nSi 28 Si.upf\nNUMERICAL_ORBITAL\nSi_2s2p1d.orb\n"
            "LATTICE_CONSTANT\n1\nLATTICE_VECTORS\n10 0 0\n0 10 0\n0 0 10\n"
            f"ATOMIC_POSITIONS\nDirect\nSi\n0\n2\n0 0 0\n{x} 0 0\n")


def write_export(out):
    archive = out / "get_H0-v311-h0lite-provenance/run/running_h0lite.log"
    archive.parent.mkdir(parents=True)
    archive.write_text(log(0.3))
    files = {"h0rs1_nao.csr": "H", "s0r_nao.csr": "S"}
    record = dict(status="complete", nspin=1, generator="ABACUS-3.11-H0Lite-native-fft-v4",
                  outputs=dict.fromkeys(files, {}), provenance_archive="run")
    (out / "get_H0-v311-strict.json").write_text(json.dumps(record))
    rows = " ".join(map(str, [0] + [2]*13 + [4]*13))
    for name, label in files.items():
        (out / name).write_text(
            "# Ionic Step 1\n"
            f"# print {label} matrix in real space (test)\n"
            "1 # number of spin directions\n1 # spin index\n"
            "26 # number of localized basis\n1 # number of Bravais lattice vector R\n"
            "test\n0.5291770\n10 0 0\n0 10 0\n0 0 10\nSi\n2\nDirect\n0 0 0\n0.3 0 0\n"
            "# CSR Format\n#---\n0 0 0 4\n # CSR values\n1 .1 .1 1\n"
            f" # CSR column indices\n0 13 0 13\n # CSR row pointers\n{rows}\n")


class TestExportFrame(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root / "OUT.ABACUS"
        write_export(self.out)
        self.inp = self.root / "INPUT"
        self.inp.write_text("INPUT_PARAMETERS\nnspin 1\n")
        self.s = self.root / "STRU"
        self.scf = self.out / "running_scf.log"
        self.addCleanup(gen.configure_basis, gen.NAO_MAX)
        gen.configure_basis(13)
        settings = patch.multiple(gen, INPUT_FILE_PATHS=[str(self.inp)],
                                  SKIP_DFT_HAMILTONIAN=True, OUTPUT_FORMAT="npz")
        settings.start()
        self.addCleanup(settings.stop)

    def check_frame(self, accepted, diagnostic='atomic-position mismatch'):
        for fast in (False, True) if importlib.util.find_spec("_fast_h0") else (False,):
            with self.subTest(fast=fast), patch.object(gen, "FAST_H0", fast):
                with contextlib.redirect_stdout(io.StringIO()) as output:
                    _, ok, graph, _ = gen.generate_graph((0, str(self.out)))
                self.assertEqual(ok, accepted, output.getvalue())
                if ok:
                    self.assertEqual(graph.pos[1, 0].item(), 3.0)
                else:
                    self.assertIn(diagnostic, output.getvalue())
                    self.assertIsNone(graph)

    def test_current_structure_and_scf_disagree_with_old_export(self):
        self.s.write_text(stru(0.4))
        self.scf.write_text(log(0.4))
        self.check_frame(False)

    def test_use_declared_structure_without_scf(self):
        self.inp.write_text("INPUT_PARAMETERS\nstru_file actual.stru\n")
        self.s.write_text(stru(0.3))
        (self.root / "actual.stru").write_text(stru(0.4))
        self.check_frame(False)

    def test_periodic_image_matches_despite_stale_scf(self):
        self.s.write_text(stru(1.3))
        self.scf.write_text(log(0.4))
        self.check_frame(True)

    def test_log_only_case_still_checks_geometry(self):
        self.scf.write_text(log(0.3))
        self.check_frame(True)
        self.scf.write_text(log(0.4))
        self.check_frame(False)

    def test_standalone_export_without_scf(self):
        self.s.write_text(stru(0.3))
        self.check_frame(True)
        self.s.unlink()
        self.check_frame(False, "Cannot verify H0Lite frame")

    def test_explicit_missing_structure_does_not_fall_back(self):
        self.inp.write_text("INPUT_PARAMETERS\nstru_file missing.stru\n")
        self.s.write_text(stru(0.3))
        self.scf.write_text(log(0.3))
        self.check_frame(False, "missing.stru")

    def test_nonfinite_positions_are_not_a_match(self):
        self.s.write_text(stru("nan"))
        self.check_frame(False, "Non-finite positions")

    def test_old_archive_using_scf_valences_still_checks_current_frame(self):
        archive = self.out / "get_H0-v311-h0lite-provenance/run/running_h0lite.log"
        archive.write_text(log(0.3).replace("valence electrons = 4\n", ""))
        self.scf.write_text(log(0.3))
        self.s.write_text(stru(0.3))
        self.check_frame(True)
        self.s.write_text(stru(0.4))
        self.check_frame(False)
