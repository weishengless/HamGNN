# SPDX-License-Identifier: GPL-3.0-only
"""Controls for the magnetic smoke example, using one set of CPU weights."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from examples import nextham_smoke as smoke


def test_smoke_exchange_controls(monkeypatch, tmp_path, capsys, request):
    threads = torch.get_num_threads()
    request.addfinalizer(lambda: torch.set_num_threads(threads))
    torch.set_num_threads(1)
    args = SimpleNamespace(device="cpu", steps=0, full=False, npz=None, moments=None,
                           radius=None, radii=None, cutoff=16., width=1., saturation=1.,
                           edge_chunk_size=None)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        data, _, radii = smoke.load_inputs(args)
        rep, head = smoke.make_model(data, radii, args)
        monkeypatch.setattr(smoke, "make_model", lambda *_: (rep, head))
        smoke.run(args)

        args.moments = tmp_path / "zero.npy"
        np.save(args.moments, np.zeros(len(data.z)))
        smoke.run(args)
        assert "max_spin_splitting=0 " in capsys.readouterr().out

        # The original magnetic moments must expose a broken exchange path.
        args.moments = None
        monkeypatch.setattr(head, "construct_j_coupling_matrix",
                            lambda x: x.new_zeros((len(x), head.nao_max, head.nao_max)))
        with pytest.raises(AssertionError, match="nonzero spin splitting"):
            smoke.run(args)
