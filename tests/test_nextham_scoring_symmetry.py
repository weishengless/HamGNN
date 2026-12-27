# SPDX-License-Identifier: GPL-3.0-only
"""Both physical operands use one absolute Hermiticity guard and FP64 projection."""
import pytest
import torch

from examples.nextham_smoke import synthetic_graph
from hamgnn.models.nextham.scoring import score_prediction
from hamgnn.models.overlap_reference import HARTREE_TO_EV
from test_nextham_inference_io import FRAME, store
from test_nextham_scoring import dimer, line


@pytest.mark.parametrize("unit,scale", [("eV", 1.), ("Hartree", HARTREE_TO_EV)])
@pytest.mark.parametrize("region", ["onsite", "near", "far", "self-image"])
def test_absolute_guard_and_equal_projection(tmp_path, unit, scale, region):
    g = dimer() if region == "onsite" else line()
    g.Son = torch.eye(g.reference_orbitals.size(1), dtype=torch.double).reshape(1, -1).repeat(len(g.z), 1)
    g.Soff = torch.zeros(len(g.inv_edge_idx), g.Son.size(1), dtype=torch.double)
    if region == "onsite":
        left, right = (0, 0, 1), (0, 0, 2)
        block = g.Hon
    else:
        index = {"near": 0, "far": 2, "self-image": 4}[region]
        left, right = (index, 0, 0), (index+1, 0, 0)
        block = g.Hoff
    block[left], block[right] = 100., 100.0009
    g.reference_unit = unit
    g.Hon /= scale
    g.Hoff /= scale
    file = tmp_path / "test.json"
    with pytest.raises(ValueError, match="Hermitian"):
        store(file, g, unit=unit)
    assert not file.exists() and not file.with_suffix(".npz").exists()
    block[right] = 100.000002 / scale
    store(file, g, unit=unit)
    report = score_prediction(file, g, frame=FRAME, occupied=2)
    residual = report["pre_projection_max_abs_ev"]
    assert residual["label"] == residual["prediction"]
    assert residual["label"]["all"] == pytest.approx(2.e-6, rel=0., abs=1e-13)
    group = "onsite" if region == "onsite" else "offsite"
    assert residual["label"][group] == residual["label"]["all"]
    for channels in report["matrix"].values():
        for metric in channels.values():
            if metric["count"]:
                assert metric["mae_ev"] == metric["rmse_ev"] == metric["max_abs_ev"] == 0.
    assert report["spectrum"]["points"][0]["gap_error_ev"] == 0.
    block[right] = 100.0009 / scale
    with pytest.raises(ValueError, match="Hermitian"):
        score_prediction(file, g, frame=FRAME)


def test_projection_preserves_mask_and_denominators(tmp_path):
    g = synthetic_graph()
    g.Hon = g.Hon.double()
    g.Hoff = g.Hoff.double()
    g.Hoff[0, 0, 0] += 1.e-6 / HARTREE_TO_EV
    path = tmp_path / "pred.json"
    store(path, g)
    row = score_prediction(path, g, frame=FRAME)
    for name, n in {"onsite": 1301, "near": 1300, "far": 1300, "all": 3901}.items():
        channels = row["matrix"][name]
        assert channels["both"]["count"] == 2*n
        for key in ("up", "down", "C", "D"):
            assert channels[key]["count"] == n and channels[key]["mae_ev"] == 0.
    g.Hon[0, 0, 2] = 1.
    with pytest.raises(ValueError, match="padding"):
        score_prediction(path, g, frame=FRAME)


def test_fp32_roundoff_is_projected_in_double(tmp_path):
    g = dimer()
    g.Hon, g.Hoff = g.Hon.float(), g.Hoff.float()
    g.Hon[0, 0, 1] = torch.nextafter(g.Hon[0, 0, 2], torch.tensor(0.))
    path = tmp_path / "float.json"
    store(path, g, unit="eV")
    row = score_prediction(path, g, frame=FRAME)
    assert row["matrix"]["all"]["both"]["mae_ev"] == 0.
    assert 0 < row["pre_projection_max_abs_ev"]["prediction"]["all"] < 3.e-6
