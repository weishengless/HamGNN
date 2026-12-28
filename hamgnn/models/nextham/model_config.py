# SPDX-License-Identifier: GPL-3.0-only
"""Forward identity and construction shared by the v2 trainer and predictor."""
import torch
from e3nn import o3

from ..hamgnn_output import HamGNNPlusPlusOut
from .representation import NextHAMRepresentation


# Bump the format for a new file schema, and the semantics whenever the
# same weights would implement a different forward function.
FORMAT_VERSION = 2
MODEL_SEMANTICS = "periodic-collinear-v2/smooth-nonscalar-rms-eps1e-5"


def model_config(model):
    """Encode ordered hidden irreps as YAML-safe pairs without simplifying them."""
    if "irreps_hidden" not in model:
        return model
    value = model["irreps_hidden"]
    try:
        if isinstance(value, (str, o3.Irrep)):
            irreps = o3.Irreps(value)
        elif isinstance(value, (list, tuple)):  # includes o3.Irreps
            terms = []
            for term in value:
                if isinstance(term, (str, o3.Irrep)):
                    term = (1, term)
                if not isinstance(term, (list, tuple)):
                    raise ValueError
                mul, ir = term
                # e3nn 0.5 expects a tuple for (degree, parity), even in YAML.
                terms.append((mul, tuple(ir) if isinstance(ir, list) else ir))
            irreps = o3.Irreps(terms)
        else:
            raise ValueError
    except (AssertionError, TypeError, ValueError) as exc:
        raise ValueError("invalid model.irreps_hidden") from exc
    # bool is an int subclass and compares equal to 0 or 1 in metadata.
    if not irreps.count("0e") or any(
            type(m) is not int or m < 0 or type(ir.l) is not int or ir.l < 0
            or type(ir.p) is not int or ir.p not in (-1, 1) for m, ir in irreps):
        raise ValueError("invalid model.irreps_hidden")
    if isinstance(value, str):
        return model
    return dict(model, irreps_hidden=[[m, str(ir)] for m, ir in irreps])


def build_model(*, nao_max, basis_def, radii, cutoff, width, coefficient_ev, model):
    """Construct the periodic example model without fitting or loading any data."""
    rep = NextHAMRepresentation(cutoff=cutoff, nao_max=nao_max,
                                basis_def=basis_def, **model_config(model))
    reference = dict(basis_overrides=basis_def, unit="eV", residual_unit="eV",
                     taper=dict(width=width, radii=radii))
    if coefficient_ev is not None:
        reference.update(mode="fixed", coefficient=coefficient_ev)
    head = HamGNNPlusPlusOut(
        rep.irreps_node_features, rep.irreps_node_features, nao_max=nao_max,
        ham_only=True, spin_constrained=True, collinear_spin=True, soc_switch=False,
        overlap_reference=reference,
    )
    return torch.nn.ModuleList([rep, head])
