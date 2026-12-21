# SPDX-License-Identifier: GPL-3.0-only
"""Fixed edge calibration on small, independently checkable batches."""
import json
import math
import weakref

import pytest
import torch

from hamgnn.models.nextham.calibration import calibrate_edges


def _snapshot(*values):
    return {"p": torch.tensor(values, dtype=torch.float64)}


@pytest.mark.parametrize("cap,weight,capped", [(.1, .0025, False), (.001, .001, True)])
def test_ratio_of_mean_vectors_with_opposing_components(cap, weight, capped):
    # Mean matrix = (3,4), mean edge = (0,100), despite large individual norms.
    pairs = [(_snapshot(5, 4), _snapshot(-200, 500)), (_snapshot(1, 4), _snapshot(200, -300))]
    result = calibrate_edges(iter(pairs), target_ratio=.05, max_weight=cap)
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    assert result == pytest.approx(dict(structures=2, target_ratio=.05, max_weight=cap,
                                        matrix_norm=5., edge_norm=100., cosine=.8,
                                        edge_weight=weight, achieved_ratio=20 * weight, capped=capped))
    assert result["capped"] is capped
    assert pairs[0][0]["p"].tolist() == [5., 4.]
    assert pairs[0][1]["p"].tolist() == [-200., 500.]


def test_none_is_zero_even_when_used_in_only_one_loss_or_structure():
    m = {"x": torch.tensor(6.), "y": None, "z": None}
    e = {"z": None, "y": torch.tensor(8.), "x": torch.tensor(-6.)}
    unused = dict.fromkeys(m)
    result = calibrate_edges([(m, unused), (unused, e)], target_ratio=.1, max_weight=1.)
    assert result["matrix_norm"] == 3.
    assert result["edge_norm"] == 5.
    assert result["cosine"] == pytest.approx(-.6)
    assert result["edge_weight"] == pytest.approx(.06)


def test_streaming_fp64_sum_releases_inputs_and_preserves_producer_autograd():
    def batches():
        for scale in (2 ** 27, 1, -(2 ** 27)):
            x = torch.ones(1, requires_grad=True)
            grad, = torch.autograd.grad(scale * x.square().sum(), x, create_graph=True)
            ref = weakref.ref(grad)
            yield {"p": grad}, _snapshot(-1)
            del grad
            assert ref() is None

    result = calibrate_edges(batches(), target_ratio=.15, max_weight=.5)
    assert result["matrix_norm"] == pytest.approx(2 / 3)
    assert result["edge_weight"] == pytest.approx(.1)
    assert result["cosine"] == pytest.approx(-1.)


@pytest.mark.parametrize("key", ["target_ratio", "max_weight"])
@pytest.mark.parametrize("bad", [0., -.01, math.inf, math.nan, True, None])
def test_invalid_bounds_fail_before_consuming_data(key, bad):
    opts = dict(target_ratio=.1, max_weight=.01)
    opts[key] = bad
    with pytest.raises(ValueError, match=key):
        calibrate_edges(None, **opts)


@pytest.mark.parametrize("pairs,error", [
    ([], "training structure"),
    ([({}, {})], "nonempty"),
    ([(_snapshot(1), _snapshot(2)), (_snapshot(-1), _snapshot(2))], "nonzero"),
    ([(_snapshot(1), _snapshot(2)), (_snapshot(1), _snapshot(-2))], "nonzero"),
    ([(_snapshot(1), {"p": None})], "nonzero"),
    ([(_snapshot(1), {"x": torch.ones(1)})], "keys"),
    ([(_snapshot(1), _snapshot(2)), ({"x": None}, _snapshot(2))], "keys"),
    ([(_snapshot(1), _snapshot(1, 2))], "shape"),
    ([(_snapshot(1), _snapshot(2)), ({"p": torch.ones(1, 1)}, {"p": None})], "shape"),
    ([(_snapshot(math.nan), _snapshot(2))], "finite"),
    ([(_snapshot(1), _snapshot(math.inf))], "finite"),
    ([(_snapshot(1), {"p": torch.tensor([1j])})], "real"),
])
def test_invalid_or_cancelling_gradients(pairs, error):
    with pytest.raises(ValueError, match=error):
        calibrate_edges(pairs, target_ratio=.1, max_weight=.01)
