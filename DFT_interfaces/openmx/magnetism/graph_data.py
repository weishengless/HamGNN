from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Iterable
import warnings

import numpy as np
import torch
from pymatgen.core.periodic_table import Element
from torch_geometric.data import Data

from DFT_interfaces.openmx.magnetism.config import ConfigError


AU_TO_ANG = 0.5291772083
PATTERN_TOTAL_ENERGY = re.compile(
    r'(?:total\s+energy|Utot)\s*[=:]\s*(\-?\d+\.?\d*(?:[Ee][+\-]?\d+)?)',
    re.IGNORECASE,
)
PATTERN_MD = re.compile(r"MD= 1  SCF=(\W*)(\d+)")
NUMBER = r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[Ee][+-]?\d+)?"
PATTERN_LATT = re.compile(
    r"^[ \t]*<Atoms\.UnitVectors\b[^\n]*" + rf"\s+({NUMBER})" * 9 + r"\s+Atoms\.UnitVectors>",
    re.I | re.M,
)
PATTERN_UNIT_DECLARATION = r"^[ \t]*{key}[ \t]+([^\s#]+)[ \t]*(?:#.*)?\r?$"
PATTERN_COOR = re.compile(
    r"^[ \t]*(\d+)[ \t]+(\w+)" + rf"[ \t]+({NUMBER})" * 5 + r"(?=\s|$)", re.MULTILINE
)
PATTERN_MULLIKEN_HEADER = re.compile(r"^\s*Mulliken populations\s*$", re.MULTILINE)
PATTERN_COL_ATOM_LINE = re.compile(
    r"^\s+(\d+)\s+\w+\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.eE+\-]+)\s*$"
)
PATTERN_NC_ATOM_LINE = re.compile(
    r"^\s+(\d+)\s+\w+\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s*$"
)


def basis_mask(nao_max, source_basis, target_basis):
    nao_max = int(nao_max)
    src = np.asarray(list(source_basis), dtype=int)
    tar = np.asarray(list(target_basis), dtype=int)

    if np.any(src < 0) or np.any(src >= nao_max) or np.any(tar < 0) or np.any(tar >= nao_max):
        raise ConfigError(f"Basis index outside nao_max={nao_max} in source_basis={list(src)} target_basis={list(tar)}.")

    mask = np.zeros((nao_max, nao_max), dtype=bool)
    mask[src[:, None], tar[None, :]] = True
    return mask.reshape(-1)


def parse_scf_iterations(std_text):
    matches = PATTERN_MD.findall(std_text.strip())
    if not matches:
        raise ConfigError("Could not parse SCF iteration count from OpenMX stdout text. Expected lines matching 'MD= 1  SCF='.")
    return int(matches[-1][-1])


def parse_energy(std_text):
    text = std_text.strip()
    total_energy_matches = PATTERN_TOTAL_ENERGY.findall(text)
    if total_energy_matches:
        return float(total_energy_matches[-1])

    raise ConfigError(
        "Could not parse final total energy from OpenMX stdout text. "
        "Expected a line matching 'total energy' or 'Utot.'."
    )


def should_skip_scf(max_scf, threshold):
    return int(max_scf) > int(threshold)


def parse_mulliken_spins(out_text: str, num_atoms: int, mode: str = "collinear"):
    if mode not in ("collinear", "non_collinear"):
        raise ConfigError(f"Unsupported mode '{mode}' for Mulliken parsing.")

    mulliken_match = PATTERN_MULLIKEN_HEADER.search(out_text)
    if not mulliken_match:
        raise ConfigError("Could not find 'Mulliken populations' section in .out file.")

    lines = out_text[mulliken_match.end():].split('\n')
    summary_header_idx = None
    for i, line in enumerate(lines):
        if "Up spin" in line and "Down spin" in line:
            summary_header_idx = i
            break
        if mode == "non_collinear" and re.match(r"^\s+Up\s+Down\s+Sum\s+Diff", line):
            summary_header_idx = i
            break

    if summary_header_idx is None:
        raise ConfigError("Could not find Mulliken per-atom summary header in .out file.")

    spin_length = []
    spin_vec = []
    for line in lines[summary_header_idx + 1:]:
        stripped = line.strip()
        if not stripped or stripped.startswith("Sum of MulP"):
            break
        if mode == "non_collinear":
            m = PATTERN_NC_ATOM_LINE.match(line)
            if m is None:
                break
            diff = float(m.group(5))
            theta_deg = float(m.group(6))
            phi_deg = float(m.group(7))
            theta = np.radians(theta_deg)
            phi = np.radians(phi_deg)
            spin_length.append(abs(diff))
            spin_vec.append([
                float(np.sin(theta) * np.cos(phi)),
                float(np.sin(theta) * np.sin(phi)),
                float(np.cos(theta)),
            ])
        else:
            m = PATTERN_COL_ATOM_LINE.match(line)
            if m is None:
                break
            up = float(m.group(2))
            down = float(m.group(3))
            diff = up - down
            spin_length.append(abs(diff))
            if abs(diff) < 1e-12:
                spin_vec.append([0.0, 0.0, 0.0])
            else:
                spin_vec.append([0.0, 0.0, 1.0 if diff >= 0 else -1.0])

    if not spin_length:
        raise ConfigError("No Mulliken per-atom summary lines found in .out file.")
    if len(spin_length) != num_atoms:
        raise ConfigError(
            f"Mulliken atom count {len(spin_length)} does not match expected {num_atoms}."
        )

    return np.asarray(spin_length, dtype=float), np.asarray(spin_vec, dtype=float)


def _as_integer_valued_array(values, field_name):
    arr = np.asarray(values)
    if np.issubdtype(arr.dtype, np.integer):
        return arr.astype(int, copy=False)
    if not np.issubdtype(arr.dtype, np.number):
        raise ConfigError(f"HS payload {field_name} must contain integer values.")
    if not np.all(np.isfinite(arr)) or not np.all(np.equal(arr, np.floor(arr))):
        raise ConfigError(f"HS payload {field_name} must contain integer values.")
    return arr.astype(int)


def validate_hs_payload(payload, mode):
    if not isinstance(payload, dict):
        raise ConfigError("HS payload must be a mapping loaded from HS.json.")

    common = {"pos", "edge_index", "inv_edge_idx", "nbr_shift", "cell_shift", "Hon", "Hoff", "Son", "Soff"}
    mode_specific = {
        "collinear": set(),
        "non_collinear": {"iHon", "iHoff", "Lon", "Loff"},
    }
    if mode not in mode_specific:
        raise ConfigError(f"Unsupported HS payload mode '{mode}'.")

    required = common | mode_specific[mode]
    missing = sorted(required.difference(payload))
    if missing:
        raise ConfigError(f"Missing HS payload keys for mode '{mode}': {', '.join(missing)}")

    edge_index = _as_integer_valued_array(payload["edge_index"], "edge_index")
    if edge_index.ndim != 2:
        raise ConfigError("HS payload edge_index must have shape [2, num_edges].")
    if edge_index.shape[0] != 2:
        raise ConfigError("HS payload edge_index must have shape [2, num_edges].")

    inv_edge_idx = _as_integer_valued_array(payload["inv_edge_idx"], "inv_edge_idx")
    num_edges = edge_index.shape[1]
    if inv_edge_idx.shape != (num_edges,):
        raise ConfigError("HS payload inv_edge_idx length must match edge_index column count.")

    pos = np.asarray(payload["pos"], dtype=float)
    if pos.ndim != 2 or pos.shape[1] != 3:
        raise ConfigError("HS payload pos must have shape [num_atoms, 3].")

    num_atoms = pos.shape[0]
    if np.any(edge_index < 0) or np.any(edge_index >= num_atoms):
        raise ConfigError("HS payload edge_index contains atom indices outside the pos array.")
    if np.any(inv_edge_idx < 0) or np.any(inv_edge_idx >= num_edges):
        raise ConfigError("HS payload inv_edge_idx contains values outside the edge_index column range.")

    reverse_edges = edge_index[:, inv_edge_idx]
    if not np.array_equal(reverse_edges[0], edge_index[1]) or not np.array_equal(reverse_edges[1], edge_index[0]):
        raise ConfigError("HS payload inv_edge_idx must map each edge to its reverse edge in edge_index.")

    nbr_shift = np.asarray(payload["nbr_shift"], dtype=float)
    cell_shift = _as_integer_valued_array(payload["cell_shift"], "cell_shift")
    # read_openmx emits plain [] for both shift tables on isolated structures.
    if mode == "collinear" and num_edges == 0 and nbr_shift.shape == cell_shift.shape == (0,):
        return
    if nbr_shift.ndim != 2 or nbr_shift.shape != (num_edges, 3):
        raise ConfigError("HS payload nbr_shift must have shape [num_edges, 3].")

    if cell_shift.ndim != 2 or cell_shift.shape != (num_edges, 3):
        raise ConfigError("HS payload cell_shift must have shape [num_edges, 3].")
    if not np.array_equal(cell_shift[inv_edge_idx], -cell_shift):
        raise ConfigError("HS payload cell_shift must negate across reverse edges referenced by inv_edge_idx.")
    if not np.allclose(nbr_shift[inv_edge_idx], -nbr_shift, atol=1e-6, rtol=1e-6):
        raise ConfigError("HS payload nbr_shift must negate across reverse edges referenced by inv_edge_idx.")


def _validate_payload_positions(payload_pos, parsed_coords):
    pos = np.asarray(payload_pos, dtype=float)
    coords = np.asarray(parsed_coords, dtype=float)
    if pos.shape != coords.shape:
        raise ConfigError("HS payload pos shape does not match parsed .dat coordinates.")
    if not np.allclose(pos, coords, atol=1e-6, rtol=1e-6):
        raise ConfigError("HS payload pos does not match parsed .dat coordinates.")


def symmetrize_hon(values, nao_max, sign="+"):
    if sign not in {"+", "-"}:
        raise ConfigError("sign must be '+' or '-'.")
    arr = np.asarray(values, dtype=float)
    expected = int(nao_max) ** 2
    if arr.ndim != 2 or arr.shape[1] != expected:
        raise ConfigError(f"Hon values must have shape [n, {expected}] for nao_max={nao_max}.")
    arr = arr.reshape(-1, int(nao_max), int(nao_max))
    if sign == "+":
        arr = 0.5 * (arr + arr.transpose(0, 2, 1))
    else:
        arr = 0.5 * (arr - arr.transpose(0, 2, 1))
    return arr.reshape(-1, expected)


def symmetrize_hoff(values, inv_edge_idx, nao_max, sign="+"):
    if sign not in {"+", "-"}:
        raise ConfigError("sign must be '+' or '-'.")
    arr = np.asarray(values, dtype=float)
    inv_edge_idx = np.asarray(inv_edge_idx, dtype=int)
    expected = int(nao_max) ** 2
    if arr.ndim != 2 or arr.shape[1] != expected:
        raise ConfigError(f"Hoff values must have shape [n, {expected}] for nao_max={nao_max}.")
    if len(inv_edge_idx) != len(arr):
        raise ConfigError("inv_edge_idx length must match number of off-site blocks.")
    if np.any(inv_edge_idx < 0) or np.any(inv_edge_idx >= len(arr)):
        raise ConfigError("inv_edge_idx contains values outside the off-site block range.")
    arr = arr.reshape(-1, int(nao_max), int(nao_max))
    if sign == "+":
        arr = 0.5 * (arr + arr[inv_edge_idx].transpose(0, 2, 1))
    else:
        arr = 0.5 * (arr - arr[inv_edge_idx].transpose(0, 2, 1))
    return arr.reshape(-1, expected)


def _parse_dat_text(dat_text: str, *, initial_spins=False):
    text = dat_text.strip()
    atom_block = re.search(
        r"^[ \t]*<Atoms\.SpeciesAndCoordinates\b(.*?)Atoms\.SpeciesAndCoordinates>", text, re.I | re.M | re.S
    )
    species_and_coordinates = PATTERN_COOR.findall(atom_block[1] if atom_block else text)
    if not species_and_coordinates:
        raise ConfigError("Could not parse Atoms.SpeciesAndCoordinates from OpenMX .dat text.")

    latt_match = PATTERN_LATT.findall(text)
    if not latt_match:
        raise ConfigError("Could not parse Atoms.UnitVectors from OpenMX .dat text.")

    cell_scale = _unit_scale_from_dat_text(text, "Atoms.UnitVectors.Unit", field_name="Atoms.UnitVectors")
    coord_scale = _unit_scale_from_dat_text(
        text,
        "Atoms.SpeciesAndCoordinates.Unit",
        field_name="Atoms.SpeciesAndCoordinates",
    )

    species = [item[1] for item in species_and_coordinates]
    try:
        z = np.asarray([Element[symbol].Z for symbol in species], dtype=int)
    except KeyError as exc:
        raise ConfigError(
            f"Invalid species token '{exc.args[0]}' in OpenMX .dat Atoms.SpeciesAndCoordinates section. "
            "Expected a valid element symbol."
        ) from exc

    cell = np.asarray([float(value) for value in latt_match[0]], dtype=float).reshape(3, 3) * cell_scale
    coords = np.asarray([item[2:5] for item in species_and_coordinates], dtype=float) * coord_scale
    if initial_spins:
        atom_count = re.search(r"^\s*Atoms\.Number\s+(\d+)\b", text, re.I | re.M)
        if atom_count and int(atom_count[1]) != len(species):
            raise ConfigError("Parsed .dat coordinates do not match Atoms.Number.")
        if not atom_block or any(int(row[0]) != i for i, row in enumerate(species_and_coordinates, 1)):
            raise ConfigError("Independent reference requires ordered .dat atom indices starting at 1.")
        if not np.isfinite(coords).all() or not np.isfinite(cell).all() or np.linalg.matrix_rank(cell) != 3:
            raise ConfigError("Independent reference requires finite coordinates and a non-singular lattice.")
        moments = np.asarray([float(row[5]) - float(row[6]) for row in species_and_coordinates])
        if not np.isfinite(moments).all():
            raise ConfigError("Initial spin populations must be finite.")
        spin_vec = np.zeros((len(species), 3))
        spin_vec[:, 2] = np.sign(moments)
        return species, z, coords, cell, np.abs(moments), spin_vec
    return species, z, coords, cell


def _unit_scale_from_dat_text(dat_text: str, unit_key: str, field_name: str) -> float:
    match = re.search(PATTERN_UNIT_DECLARATION.format(key=re.escape(unit_key)), dat_text, re.I | re.M)
    if not match:
        raise ConfigError(
            f"Missing {unit_key} declaration in OpenMX .dat text. "
            f"Declare units explicitly for {field_name}."
        )

    declared_unit = match.group(1).strip().lower()
    if declared_unit == "ang":
        return 1.0
    if declared_unit in {"au", "bohr"}:
        return AU_TO_ANG

    raise ConfigError(
        f"Unsupported {unit_key} value '{match.group(1)}' in OpenMX .dat text. "
        "Supported units are Ang and AU/Bohr."
    )


def _species_basis(species: Iterable[str], species_settings: dict[str, dict[str, Any]]):
    resolved = []
    for symbol in species:
        settings = species_settings.get(symbol)
        if settings is None:
            raise ConfigError(f"Missing species settings for '{symbol}'.")
        basis = settings.get("basis")
        if basis is None:
            raise ConfigError(f"Species settings for '{symbol}' must include 'basis'.")
        resolved.append(list(basis))
    return resolved


def _build_spin_from_species(species: Iterable[str], species_settings: dict[str, dict[str, Any]], spin_vectors=None):
    if spin_vectors is not None:
        spin_vec = np.asarray(spin_vectors, dtype=float)
        if spin_vec.ndim != 2 or spin_vec.shape[1] != 3:
            raise ConfigError("spin_vectors must have shape [num_atoms, 3].")
        if spin_vec.shape[0] != len(list(species)):
            raise ConfigError("spin_vectors atom count must match the number of atoms.")
        if not np.all(np.isfinite(spin_vec)):
            raise ConfigError("spin_vectors must contain only finite values.")
        spin_length = np.linalg.norm(spin_vec, axis=1)
        nonzero = spin_length > 0.0
        spin_vec = spin_vec.copy()
        spin_vec[nonzero] = spin_vec[nonzero] / spin_length[nonzero, None]
        return spin_length, spin_vec

    spin_length = []
    spin_vec = []
    for symbol in species:
        spin = species_settings[symbol].get("spin")
        if not isinstance(spin, (list, tuple)) or len(spin) != 2:
            raise ConfigError(f"Species settings for '{symbol}' must include a two-value 'spin' entry.")
        moment = float(spin[0]) - float(spin[1])
        spin_length.append(abs(moment))
        if abs(moment) < 1e-12:
            spin_vec.append([0.0, 0.0, 0.0])
        else:
            spin_vec.append([0.0, 0.0, 1.0 if moment >= 0 else -1.0])
    return np.asarray(spin_length, dtype=float), np.asarray(spin_vec, dtype=float)


def _fill_blocks(blocks, basis_pairs, nao_max):
    if len(blocks) != len(basis_pairs):
        raise ConfigError(f"HS block count mismatch: got {len(blocks)} blocks but expected {len(basis_pairs)}.")
    filled = np.zeros((len(blocks), int(nao_max) ** 2), dtype=float)
    for index, (values, (source_basis, target_basis)) in enumerate(zip(blocks, basis_pairs)):
        mask = basis_mask(nao_max, source_basis, target_basis)
        arr = np.asarray(values, dtype=float).reshape(-1)
        if arr.size != int(mask.sum()):
            raise ConfigError(
                f"HS block size mismatch at index {index}: got {arr.size} values but expected {int(mask.sum())}."
            )
        filled[index, mask] = arr
    return filled


def _collinear_basis_pairs(z, edge_index, species_basis):
    on_site = [(basis, basis) for basis in species_basis]
    off_site = [
        (species_basis[int(edge_index[0, idx])], species_basis[int(edge_index[1, idx])])
        for idx in range(edge_index.shape[1])
    ]
    return on_site, off_site


def _build_collinear_hamiltonians(payload, species_basis, edge_index, nao_max):
    spins = payload["Hon"]
    if len(spins) != 2 or len(payload["Hoff"]) != 2:
        raise ConfigError("Collinear HS payload must provide two spin channels for Hon and Hoff.")

    on_site_pairs, off_site_pairs = _collinear_basis_pairs(None, edge_index, species_basis)
    hon = []
    hoff = []
    for channel in range(2):
        hon.append(_fill_blocks(payload["Hon"][channel], on_site_pairs, nao_max))
        hoff.append(_fill_blocks(payload["Hoff"][channel], off_site_pairs, nao_max))
    son = _fill_blocks(payload["Son"], on_site_pairs, nao_max)
    soff = _fill_blocks(payload["Soff"], off_site_pairs, nao_max)
    return np.stack(hon, axis=1), np.stack(hoff, axis=1), son, soff


def _build_non_collinear_hamiltonians(payload, species_basis, edge_index, nao_max):
    if len(payload["Hon"]) != 4 or len(payload["Hoff"]) != 4:
        raise ConfigError("Non-collinear HS payload must provide four real Hamiltonian channels.")
    if len(payload["iHon"]) != 3 or len(payload["iHoff"]) != 3:
        raise ConfigError("Non-collinear HS payload must provide three imaginary Hamiltonian channels.")

    on_site_pairs, off_site_pairs = _collinear_basis_pairs(None, edge_index, species_basis)
    num_atoms = len(species_basis)
    num_edges = edge_index.shape[1]
    num_blocks = num_atoms + num_edges

    hks = np.zeros((num_blocks, 4, int(nao_max) ** 2), dtype=float)
    ihks = np.zeros((num_blocks, 3, int(nao_max) ** 2), dtype=float)
    son = _fill_blocks(payload["Son"], on_site_pairs, nao_max)
    soff = _fill_blocks(payload["Soff"], off_site_pairs, nao_max)
    overlap = np.vstack([son, soff])
    lon = _fill_vector_blocks(payload["Lon"], on_site_pairs, nao_max)
    loff = _fill_vector_blocks(payload["Loff"], off_site_pairs, nao_max)

    for channel in range(4):
        hks[:num_atoms, channel, :] = _fill_blocks(payload["Hon"][channel], on_site_pairs, nao_max)
        hks[num_atoms:, channel, :] = _fill_blocks(payload["Hoff"][channel], off_site_pairs, nao_max)
    for channel in range(3):
        ihks[:num_atoms, channel, :] = _fill_blocks(payload["iHon"][channel], on_site_pairs, nao_max)
        ihks[num_atoms:, channel, :] = _fill_blocks(payload["iHoff"][channel], off_site_pairs, nao_max)

    doubled = 2 * int(nao_max)
    h_real = np.zeros((num_blocks, doubled, doubled), dtype=float)
    h_real[:, :nao_max, :nao_max] = hks[:, 0, :].reshape(-1, nao_max, nao_max)
    h_real[:, :nao_max, nao_max:] = hks[:, 2, :].reshape(-1, nao_max, nao_max)
    h_real[:, nao_max:, :nao_max] = hks[:, 2, :].reshape(-1, nao_max, nao_max)
    h_real[:, nao_max:, nao_max:] = hks[:, 1, :].reshape(-1, nao_max, nao_max)

    h_imag = np.zeros((num_blocks, doubled, doubled), dtype=float)
    h_imag[:, :nao_max, :nao_max] = ihks[:, 0, :].reshape(-1, nao_max, nao_max)
    h_imag[:, :nao_max, nao_max:] = (hks[:, 3, :] + ihks[:, 2, :]).reshape(-1, nao_max, nao_max)
    h_imag[:, nao_max:, :nao_max] = -(hks[:, 3, :] + ihks[:, 2, :]).reshape(-1, nao_max, nao_max)
    h_imag[:, nao_max:, nao_max:] = ihks[:, 1, :].reshape(-1, nao_max, nao_max)

    return h_real.reshape(num_blocks, doubled * doubled), h_imag.reshape(num_blocks, doubled * doubled), overlap, son, soff, lon, loff


def _fill_vector_blocks(blocks, basis_pairs, nao_max):
    if len(blocks) != len(basis_pairs):
        raise ConfigError(f"Vector HS block count mismatch: got {len(blocks)} blocks but expected {len(basis_pairs)}.")
    filled = np.zeros((len(blocks), int(nao_max) ** 2, 3), dtype=float)
    for index, (values, (source_basis, target_basis)) in enumerate(zip(blocks, basis_pairs)):
        mask = basis_mask(nao_max, source_basis, target_basis)
        arr = np.asarray(values, dtype=float)
        if arr.ndim != 2 or arr.shape[1] != 3 or arr.shape[0] != int(mask.sum()):
            raise ConfigError(
                f"Vector HS block size mismatch at index {index}: got shape {arr.shape}, expected ({int(mask.sum())}, 3)."
            )
        filled[index, mask, :] = arr
    return filled


def _reference_orbitals(dat_text, species, species_basis, nao_max):
    # _fill_blocks uses a boolean mask, so a duplicate or permuted list would
    # silently lose the ordering of the reader's row-major OpenMX blocks.
    if nao_max < 1:
        raise ConfigError("nao_max must be positive.")
    orbitals = np.zeros((len(species), nao_max), dtype=bool)
    block = re.search(
        r"^[ \t]*<Definition\.of\.Atomic\.Species\b(.*?)Definition\.of\.Atomic\.Species>",
        dat_text, re.I | re.M | re.S,
    )
    if block:
        paos = dict(re.findall(r"^[ \t]*(\w+)[ \t]+(\S+)", block[1], re.M))
    for i, (symbol, basis) in enumerate(zip(species, species_basis)):
        indices = _as_integer_valued_array(basis, "basis")
        if (indices.ndim != 1 or not len(indices) or indices[0] < 0 or indices[-1] >= nao_max
                or (np.diff(indices) <= 0).any()):
            raise ConfigError(f"Expected strictly increasing valid basis slots for {symbol}.")
        if block:
            shells = paos.get(symbol, "").split("-")[-1]
            match = re.fullmatch(r"(?:s(\d+))?(?:p(\d+))?(?:d(\d+))?(?:f(\d+))?", shells)
            if not match or not shells:
                raise ConfigError(f"Missing or unsupported OpenMX PAO declaration for {symbol}.")
            # HamGNN places s, p, d and f shells in fixed slots, including gaps.
            slots = []
            capacities = (2, 2, 1, 0) if nao_max == 13 else (3, 2, 2, 1)
            start = 0
            for count, width, capacity in zip(match.groups("0"), (1, 3, 5, 7), capacities):
                if int(count) > capacity:
                    raise ConfigError(f"Unsupported OpenMX PAO shell count for {symbol}.")
                slots.extend(range(start, start + width * int(count)))
                start += width * capacity
            if slots != basis:
                raise ConfigError(f"Configured basis for {symbol} does not match .dat PAO {shells}.")
        orbitals[i, indices] = True
    return orbitals


def _check_reference_mapping(payload, geometry, species, z, species_basis, cell):
    """Check each reader's own mapping, then require identical directed rows."""
    validate_hs_payload(payload, mode="collinear")
    if "iHon" in payload or "iHoff" in payload:
        raise ConfigError("Independent reference requires collinear OpenMX without SOC.")
    # Native read_openmx omits species and slot metadata. Check it when
    # provided by callers, in addition to .dat, positions and block sizes.
    if "z" in payload and not np.array_equal(payload["z"], z):
        raise ConfigError("HS payload z does not match .dat atom order.")
    if "species" in payload and not np.array_equal(payload["species"], species):
        raise ConfigError("HS payload species does not match .dat atom order.")
    if "basis" in payload and (len(payload["basis"]) != len(species_basis) or any(
        not np.array_equal(row, expected) for row, expected in zip(payload["basis"], species_basis)
    )):
        raise ConfigError("HS payload basis does not match configured orbital order.")
    if any(payload.get(key, "Hartree") != "Hartree" for key in ("energy_unit", "reference_unit")):
        raise ConfigError("OpenMX HS payload energies must be in Hartree.")
    if "cell" not in payload:
        # Older Python producers may only supply the translations they use.
        # These cannot constrain the lattice along e.g. a slab's vacuum axis.
        source = "H0" if payload is geometry else "SCF"
        warnings.warn(
            f"{source} payload has no cell. Cannot verify the full lattice against the .dat file. "
            "Supply a 3x3 cell in Bohr to enable verification.",
            RuntimeWarning, stacklevel=3,
        )
    elif (np.shape(payload["cell"]) != (3, 3)
          or not np.allclose(payload["cell"], cell, atol=1e-6, rtol=1e-6)):
        raise ConfigError("HS payload cell does not match the .dat lattice in Bohr.")
    if payload is not geometry:
        for key in ("edge_index", "inv_edge_idx", "cell_shift"):
            if not np.array_equal(payload[key], geometry[key]):
                raise ConfigError(f"H0 {key} does not match the Hamiltonian payload.")
        for key in ("pos", "nbr_shift"):
            if (np.shape(payload[key]) != np.shape(geometry[key])
                    or not np.allclose(payload[key], geometry[key], atol=1e-6, rtol=0)):
                raise ConfigError(f"H0 {key} does not match the Hamiltonian payload.")
        return

    edges = np.asarray(payload["edge_index"], dtype=int)
    inverse = np.asarray(payload["inv_edge_idx"], dtype=int)
    images = np.asarray(payload["cell_shift"], dtype=int).reshape(-1, 3)
    shifts = np.asarray(payload["nbr_shift"], dtype=float).reshape(-1, 3)
    if not np.array_equal(inverse[inverse], np.arange(len(inverse))):
        raise ConfigError("inv_edge_idx must be an involution.")
    if len(np.unique(np.column_stack((edges.T, images)), axis=0)) != len(inverse):
        raise ConfigError("Duplicate directed edge and periodic image.")
    if not np.allclose(shifts, images @ cell, atol=1e-6, rtol=1e-6):
        raise ConfigError("nbr_shift must equal cell_shift times the lattice in Bohr.")
    pos = np.asarray(payload["pos"], dtype=float)
    distances = np.linalg.norm(pos[edges[1]] + shifts - pos[edges[0]], axis=1)
    if not np.isfinite(distances).all() or (distances == 0).any():
        raise ConfigError("Off-site edges require finite, nonzero displacement.")


def _check_hermitian_blocks(hon, hoff, son, soff, inv, nao_max, source):
    """Check each spin and the overlap before a solver can discard a triangle."""
    for name, blocks, reverse in (
        ("Hon", hon, slice(None)), ("Hoff", hoff, inv),
        ("Son", son, slice(None)), ("Soff", soff, inv),
    ):
        matrix = blocks.reshape(*blocks.shape[:-1], nao_max, nao_max)
        if (not np.isfinite(matrix).all()
                or not np.allclose(matrix, matrix[reverse].swapaxes(-1, -2), atol=1e-7, rtol=1e-6)):
            raise ConfigError(f"{source} {name} must be finite and Hermitian across reverse pairs.")


def _independent_blocks(payload, species_basis, edge_index, nao_max):
    if len(payload["Hon"]) == len(payload["Hoff"]) == 1:
        payload = {**payload, "Hon": 2 * list(payload["Hon"]), "Hoff": 2 * list(payload["Hoff"])}
    hon, hoff, son, soff = _build_collinear_hamiltonians(payload, species_basis, edge_index, nao_max)
    for h in (hon, hoff):
        if not np.allclose(h[:, 0], h[:, 1], atol=1e-8, rtol=1e-7):
            raise ConfigError("Independent H0 must be shared by both spins.")
        h[:, 1] = h[:, 0]
    inv = np.asarray(payload["inv_edge_idx"], dtype=int)
    _check_hermitian_blocks(hon[:, 0], hoff[:, 0], son, soff, inv, nao_max, "Independent")
    return hon, hoff, son, soff


def build_collinear_graph(
    dat_text, std_text, hs_payload, species_settings, nao_max, h0_payload=None, spin_length=None, spin_vec=None,
    *, independent_reference=False, reference_only=False,
):
    """Pack a labelled graph or a geometry-only graph for independent-reference inference."""
    if not isinstance(independent_reference, bool) or not isinstance(reference_only, bool):
        raise ConfigError("independent_reference and reference_only must be booleans.")
    if reference_only and (not independent_reference or hs_payload is not None or std_text is not None):
        raise ConfigError("reference_only requires independent_reference and no SCF payload or stdout.")
    if independent_reference:
        if (not isinstance(h0_payload, dict) or h0_payload is hs_payload
                or h0_payload.get("h0_independent", True) is not True):
            raise ConfigError("An independent geometry-only H0 payload is required.")
        if not reference_only and not isinstance(std_text, str):
            raise ConfigError("Labelled graphs require SCF stdout. Use reference_only for inference.")
        if spin_length is not None or spin_vec is not None:
            raise ConfigError("Independent reference uses only initial .dat spins.")
        if re.search(r"^\s*scf\.(SpinOrbit\.Coupling\s+on|SpinPolarization\s+nc)\b", dat_text, re.I | re.M):
            raise ConfigError("Independent reference requires collinear OpenMX without SOC.")
        species, z, coords, cell, spin_length, spin_vec = _parse_dat_text(dat_text, initial_spins=True)
        geometry = h0_payload
    else:
        species, z, coords, cell = _parse_dat_text(dat_text)
        geometry = hs_payload
        validate_hs_payload(geometry, mode="collinear")

    nao_max = int(nao_max)
    species_basis = _species_basis(species, species_settings)
    extra = {}
    if independent_reference:
        orbitals = _reference_orbitals(dat_text, species, species_basis, nao_max)
        for payload in ([geometry] if reference_only else [geometry, hs_payload]):
            _check_reference_mapping(payload, geometry, species, z, species_basis, cell / AU_TO_ANG)
    if len(geometry["pos"]) != len(species):
        raise ConfigError("HS payload atom count does not match parsed .dat species count.")
    pos = np.asarray(geometry["pos"], dtype=float)
    _validate_payload_positions(pos * AU_TO_ANG, coords)

    edge_index = np.asarray(geometry["edge_index"], dtype=int)
    inv_edge_idx = np.asarray(geometry["inv_edge_idx"], dtype=int)
    if not reference_only:
        hon, hoff, son, soff = _build_collinear_hamiltonians(hs_payload, species_basis, edge_index, nao_max)
        if independent_reference:
            _check_hermitian_blocks(hon, hoff, son, soff, inv_edge_idx, nao_max, "SCF")
        extra.update(
            total_energy=torch.tensor([parse_energy(std_text)], dtype=torch.float32),
            max_scf=torch.tensor([parse_scf_iterations(std_text)], dtype=torch.long),
            Hon=torch.tensor(hon, dtype=torch.float32),
            Hoff=torch.tensor(hoff, dtype=torch.float32),
            Son=torch.tensor(son, dtype=torch.float32),
            Soff=torch.tensor(soff, dtype=torch.float32),
        )
    if independent_reference:
        hon0, hoff0, sgon, sgoff = _independent_blocks(h0_payload, species_basis, edge_index, nao_max)
        # Older native readers can emit zero-filled overlap blocks after a short read.
        overlaps = {"Sgon": sgon}
        if not reference_only:
            overlaps["Son"] = son
        for name, blocks in overlaps.items():
            diagonal = blocks.reshape(-1, nao_max, nao_max).diagonal(axis1=1, axis2=2)
            if (diagonal[orbitals] <= 0).any():
                raise ConfigError(f"{name} requires a positive diagonal on every valid orbital.")
        extra.update(
            Sgon=torch.tensor(sgon, dtype=torch.float32),
            Sgoff=torch.tensor(sgoff, dtype=torch.float32),
            reference_orbitals=torch.tensor(orbitals, dtype=torch.bool),
            reference_unit="Hartree",
            h0_independent=True,
        )
    elif h0_payload is None:
        hon0, hoff0 = hon.copy(), hoff.copy()
    else:
        validate_hs_payload(h0_payload, mode="collinear")
        h0_edge_index = np.asarray(h0_payload["edge_index"], dtype=int)
        if not np.array_equal(h0_edge_index, edge_index):
            raise ConfigError("H0 HS payload edge_index does not match the Hamiltonian payload.")
        hon0, hoff0, _, _ = _build_collinear_hamiltonians(
            h0_payload, species_basis, edge_index, int(nao_max)
        )
    if spin_length is None or spin_vec is None:
        spin_length, spin_vec = _build_spin_from_species(species, species_settings)

    # Compare the actual stored values. Distinct reader doubles may round to
    # identical graph tensors, including an entire copied SCF spin channel.
    hon0 = torch.tensor(hon0, dtype=torch.float32)
    hoff0 = torch.tensor(hoff0, dtype=torch.float32)
    if independent_reference and not reference_only and any(
        torch.equal(hon0[:, 0], extra["Hon"][:, s]) and torch.equal(hoff0[:, 0], extra["Hoff"][:, s])
        for s in range(2)
    ):
        raise ConfigError("H0 duplicates an SCF target spin channel.")

    return Data(
        z=torch.LongTensor(z),
        cell=torch.tensor(cell[None, :, :] / AU_TO_ANG, dtype=torch.float32),
        pos=torch.tensor(pos, dtype=torch.float32),
        node_counts=torch.tensor([len(z)], dtype=torch.long),
        edge_index=torch.tensor(edge_index, dtype=torch.long),
        inv_edge_idx=torch.tensor(inv_edge_idx, dtype=torch.long),
        nbr_shift=torch.tensor(geometry["nbr_shift"], dtype=torch.float32).reshape(-1, 3),
        cell_shift=torch.tensor(geometry["cell_shift"], dtype=torch.long).reshape(-1, 3),
        Hon0=hon0,
        Hoff0=hoff0,
        spin_length=torch.tensor(spin_length, dtype=torch.float32),
        spin_vec=torch.tensor(spin_vec, dtype=torch.float32),
        **extra,
    )


def build_non_collinear_graph(
    dat_text, std_text, hs_payload, species_settings, nao_max, spin_vectors=None, h0_payload=None,
    spin_length=None, spin_vec=None
):
    validate_hs_payload(hs_payload, mode="non_collinear")
    species, z, coords, cell = _parse_dat_text(dat_text)
    if len(hs_payload["pos"]) != len(species):
        raise ConfigError("HS payload atom count does not match parsed .dat species count.")
    pos = np.asarray(hs_payload["pos"], dtype=float)
    _validate_payload_positions(pos * AU_TO_ANG, coords)

    edge_index = np.asarray(hs_payload["edge_index"], dtype=int)
    inv_edge_idx = np.asarray(hs_payload["inv_edge_idx"], dtype=int)
    species_basis = _species_basis(species, species_settings)
    total_energy = parse_energy(std_text)
    max_scf = parse_scf_iterations(std_text)
    hon, ihon, overlap, son, soff, lon, loff = _build_non_collinear_hamiltonians(
        hs_payload, species_basis, edge_index, int(nao_max)
    )
    num_atoms = len(species)
    if h0_payload is None:
        hon0 = hon[:num_atoms].copy()
        hoff0 = hon[num_atoms:].copy()
        ihon0 = ihon[:num_atoms].copy()
        ihoff0 = ihon[num_atoms:].copy()
    else:
        validate_hs_payload(h0_payload, mode="non_collinear")
        h0_edge_index = np.asarray(h0_payload["edge_index"], dtype=int)
        if not np.array_equal(h0_edge_index, edge_index):
            raise ConfigError("H0 HS payload edge_index does not match the Hamiltonian payload.")
        h0_hon, h0_ihon, _, _, _, h0_lon, h0_loff = _build_non_collinear_hamiltonians(
            h0_payload, species_basis, edge_index, int(nao_max)
        )
        hon0 = h0_hon[:num_atoms]
        hoff0 = h0_hon[num_atoms:]
        ihon0 = h0_ihon[:num_atoms]
        ihoff0 = h0_ihon[num_atoms:]
        lon, loff = h0_lon, h0_loff
    if spin_length is None or spin_vec is None:
        spin_length, spin_vec = _build_spin_from_species(species, species_settings, spin_vectors=spin_vectors)

    return Data(
        z=torch.LongTensor(z),
        cell=torch.tensor(cell[None, :, :] / AU_TO_ANG, dtype=torch.float32),
        total_energy=torch.tensor([total_energy], dtype=torch.float32),
        max_scf=torch.tensor([max_scf], dtype=torch.long),
        pos=torch.tensor(pos, dtype=torch.float32),
        node_counts=torch.tensor([len(z)], dtype=torch.long),
        edge_index=torch.tensor(edge_index, dtype=torch.long),
        inv_edge_idx=torch.tensor(inv_edge_idx, dtype=torch.long),
        nbr_shift=torch.tensor(np.asarray(hs_payload["nbr_shift"], dtype=float), dtype=torch.float32),
        cell_shift=torch.tensor(np.asarray(hs_payload["cell_shift"], dtype=int), dtype=torch.long),
        Hon=torch.tensor(hon[:num_atoms], dtype=torch.float32),
        Hoff=torch.tensor(hon[num_atoms:], dtype=torch.float32),
        iHon=torch.tensor(ihon[:num_atoms], dtype=torch.float32),
        iHoff=torch.tensor(ihon[num_atoms:], dtype=torch.float32),
        Hon0=torch.tensor(hon0, dtype=torch.float32),
        Hoff0=torch.tensor(hoff0, dtype=torch.float32),
        iHon0=torch.tensor(ihon0, dtype=torch.float32),
        iHoff0=torch.tensor(ihoff0, dtype=torch.float32),
        overlap=torch.tensor(overlap, dtype=torch.float32),
        Son=torch.tensor(son, dtype=torch.float32),
        Soff=torch.tensor(soff, dtype=torch.float32),
        Lon=torch.tensor(lon, dtype=torch.float32),
        Loff=torch.tensor(loff, dtype=torch.float32),
        spin_length=torch.tensor(spin_length, dtype=torch.float32),
        spin_vec=torch.tensor(spin_vec, dtype=torch.float32),
    )


def save_graphs_npz(graphs, output_file):
    output_path = Path(output_file)
    np.savez(output_path, graph=graphs)
