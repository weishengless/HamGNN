"""CPU regressions for the spin-shared OpenMX reference and its fit."""
import pytest
import torch
from torch import distributed as dist
from torch.utils.data import Subset
from torch_geometric.data import Batch, Data

from hamgnn.models.continuous_collinear import prepare_graphs
from hamgnn.models.overlap_reference import HARTREE_TO_EV, OverlapReference


TAPER = {"width": 1., "radii": {"1": 1., "8": 1.}}
BASIS = {1: [0], 8: [0, 1]}


def graph(c=1.375, *, tapered=False, unit="eV"):
    """Two sites, three valid orbitals and two distinct periodic bond pairs."""
    def fp(values):
        return torch.tensor(values, dtype=torch.double)

    def edges(first, second):
        x, y = fp(first).view(2, 2), fp(second).view(2, 2)
        return torch.stack((x, x.T, y, y.T)).flatten(1)

    g = Data(
        z=torch.tensor([1, 8]), node_counts=torch.tensor([2]),
        pos=fp([[0., 0., 0.], [1.5, 0., 0.]]),
        edge_index=torch.tensor([[0, 1, 0, 1], [1, 0, 1, 0]]),
        inv_edge_idx=torch.tensor([1, 0, 3, 2]),
        cell_shift=torch.tensor([[0, 0, 0]] * 2 + [[-1, 0, 0], [1, 0, 0]]),
        nbr_shift=fp([[0., 0., 0.]] * 2 + [[-3.5, 0., 0.], [3.5, 0., 0.]]),
        reference_orbitals=torch.tensor([[True, False], [True, True]]),
        reference_unit=unit, h0_independent=True,
        Sgon=fp([[1., 0., 0., 0.], [1., .04, .04, 1.]]),
        Sgoff=edges([.1, .02, 0., 0.], [.15, -.03, 0., 0.]),
        Hon0=fp([[-.6, 0., 0., 0.], [.3, .1, .1, -.2]]),
        Hoff0=edges([.2, -.1, 0., 0.], [.13, .3, 0., 0.]),
    )
    f = fp([.5, .5, 0., 0.])[:, None, None] if tapered else 1.
    g.Hon0 = g.Hon0[:, None].repeat(1, 2, 1)
    spins = fp([c + .23, c - .23])[None, :, None]
    g.Hon = g.Hon0 + spins * g.Sgon[:, None]
    g.Hoff = f * (g.Hoff0[:, None] + spins * g.Sgoff[:, None])
    return g


def select(g, rows):
    g = g.clone()
    g.edge_index = g.edge_index[:, rows]
    for name in ("cell_shift", "nbr_shift", "Sgoff", "Hoff0", "Hoff"):
        g[name] = g[name][rows]
    del g.inv_edge_idx
    return g


@pytest.mark.parametrize("taper", [None, TAPER])
def test_fit_reconstruction_and_padding(taper):
    g = graph(tapered=taper is not None)
    g.Sgon[0, 1:] = float("nan")
    g.Hon0[0, :, 1:] = 1234.
    g.Hon[0, :, 1:] = -999.
    g.Hoff[0, :, 2:] = float("inf")
    ref = OverlapReference(taper=taper, basis_def=BASIS, nao_max=2)
    assert ref.fit([g]) == pytest.approx(1.375, abs=1e-14)
    on, off = ref.blocks(g)
    assert on.shape == (2, 1, 4) and off.shape == (4, 1, 4)
    assert on[0, 0, 1:].count_nonzero() == 0 and off[0, 0, 2:].count_nonzero() == 0
    truth = graph(tapered=taper is not None)
    residual = on.new_tensor([.23, -.23])[None, :, None]
    f = on.new_tensor([.5, .5, 0., 0.])[:, None, None] if taper else 1.
    torch.testing.assert_close(on + residual * truth.Sgon[:, None], truth.Hon)
    torch.testing.assert_close(off + f * residual * truth.Sgoff[:, None], truth.Hoff)
    h = off.view(4, 2, 2)
    torch.testing.assert_close(h, h[g.inv_edge_idx].transpose(-1, -2))


@pytest.mark.parametrize("rows", [[0, 1, 2, 3], [3, 0], [0, 1, 3]])
def test_reverse_pair_weights_include_periodic_image(rows):
    # A local perturbation makes the fit sensitive to the relative weight of
    # the two periodic pairs and the onsite blocks.
    g = graph(c=.4)
    g.Hoff[:2] += 3 * g.Sgoff[:2, None]
    total = g.Sgon.square().sum() + g.Sgoff.square().sum()
    expected = .4 + 3 * g.Sgoff[:2].square().sum().item() / total.item()
    assert OverlapReference().fit([select(g, rows)]) == pytest.approx(expected, abs=1e-14)


def test_fp64_fit_starts_before_geometry_and_spin_arithmetic():
    g = graph()
    g.pos[1, 0] = 1.4307
    g.Hon0[:, 0] += 1e-7
    g.apply(lambda x: x.float() if torch.is_tensor(x) and x.is_floating_point() else x)
    promoted = g.clone().apply(lambda x: x.double() if torch.is_tensor(x) and x.is_floating_point() else x)
    expected = OverlapReference(taper=TAPER).fit([promoted])
    ref = OverlapReference(taper=TAPER)
    assert ref.fit([g]) == pytest.approx(expected, abs=1e-14)
    assert g.pos.dtype == g.Hon0.dtype == ref.blocks(g)[1].dtype == torch.float32


def test_train_split_only_label_free_checkpoint_and_units(tmp_path):
    train = graph(c=.13754, tapered=True, unit="Hartree")
    validation = graph(c=-30.)
    split = Subset([validation, train], [1])
    ref = OverlapReference(taper=TAPER)
    expected = .13754 * HARTREE_TO_EV
    assert ref.fit(split) == pytest.approx(expected, abs=1e-14)
    validation.Hon.fill_(float("nan"))
    assert OverlapReference(taper=TAPER).fit(split) == ref.coefficient
    path = tmp_path / "reference.pt"
    torch.save(ref.half().state_dict(), path)
    restored = OverlapReference(mode="fixed", coefficient=-1., unit="Hartree")
    restored.load_state_dict(torch.load(path, weights_only=True))
    assert restored.get_extra_state() == ref.get_extra_state()
    assert restored.coefficient == pytest.approx(expected, abs=1e-14)
    del train.Hon, train.Hoff
    assert restored.fit([train]) == ref.coefficient
    fixed = OverlapReference(mode="fixed", coefficient=.13754, unit="Hartree", taper=TAPER)
    torch.testing.assert_close(restored.blocks(train), fixed.blocks(train))
    train.reference_unit = "eV"
    train.Hon0 *= HARTREE_TO_EV
    train.Hoff0 *= HARTREE_TO_EV
    torch.testing.assert_close(restored.blocks(train), fixed.blocks(train))


def test_distributed_unpadded_partitions_and_separate_fp64_reductions(monkeypatch):
    data = [graph(c=1.), graph(c=10.), graph(c=7.)]
    data[1].Sgon *= 2
    data[1].Hon *= 2
    data[1].Hon -= data[1].Hon0
    expected = OverlapReference().fit(data)
    monkeypatch.setattr(dist, "is_initialized", lambda: True)
    monkeypatch.setattr(dist, "get_world_size", lambda: 2)
    monkeypatch.setattr(dist, "get_rank", lambda: 0)
    terms = []

    def capture(value, op):
        assert value.ndim == 0 and value.dtype == torch.double and op == dist.ReduceOp.SUM
        terms.append(value.clone())

    monkeypatch.setattr(dist, "all_reduce", capture)
    assert OverlapReference().fit(data, device="cpu") == pytest.approx(4.)
    assert len(terms) == 2
    monkeypatch.setattr(dist, "get_rank", lambda: 1)
    monkeypatch.setattr(dist, "all_reduce", lambda value, op: value.add_(terms.pop(0)))
    assert OverlapReference().fit(data, device="cpu") == pytest.approx(expected, abs=1e-14)
    assert not terms


def test_checkpoint_restores_residual_unit_independently_of_coefficient():
    ref = OverlapReference(mode="fixed", coefficient=1., unit="Hartree", residual_unit="eV")
    state = ref.state_dict()
    restored = OverlapReference()
    restored.load_state_dict(state)
    assert restored.unit == "Hartree" and restored.residual_unit == "eV"
    assert restored.residual_scale(graph(unit="Hartree")) == pytest.approx(1 / HARTREE_TO_EV)
    state["_extra_state"].pop("residual_unit")
    legacy = OverlapReference(residual_unit="eV")
    legacy.load_state_dict(state)
    assert legacy.residual_unit == "eV"
    with pytest.raises(ValueError, match="unit"):
        OverlapReference(residual_unit="Ry")


def test_periodic_images_checked_against_each_batched_cell():
    a, b = graph(), graph()
    a.cell = 3.5 * torch.eye(3)[None]
    b.cell = 7. * torch.eye(3)[None]
    b.nbr_shift *= 2.
    ref = OverlapReference(mode="fixed", coefficient=0.)
    ref.blocks(Batch.from_data_list([a, b]))
    b.nbr_shift /= 2.  # still pairwise opposite, but matches the wrong cell
    with pytest.raises(ValueError, match="nbr_shift"):
        ref.blocks(Batch.from_data_list([a, b]))


def test_units_convert_per_structure_but_batches_require_one_unit():
    a, b = graph(c=.25, unit="Hartree"), graph(c=.25 * HARTREE_TO_EV)
    assert OverlapReference(unit="Hartree").fit([a, b]) == pytest.approx(.25, abs=1e-14)
    with pytest.raises(ValueError, match="reference_unit"):
        OverlapReference("fixed", 0.).blocks(Batch.from_data_list([a, b]))


def test_taper_matches_continuous_envelope_and_preserves_gradient():
    g = graph(tapered=True)
    g.pos.requires_grad_()
    graphs = prepare_graphs(g, torch.arange(4), torch.ones(2), 4., 1.)
    ref = OverlapReference("fixed", 1.375, taper=TAPER)
    _, off = ref.blocks(g, envelope=graphs.envelope)
    torch.testing.assert_close(off, ref.blocks(g)[1])
    value = g.Hoff0[0, 0] + 1.375 * g.Sgoff[0, 0]
    assert off[0, 0, 0].item() == pytest.approx(.5 * value.item())
    grad, = torch.autograd.grad(off[0, 0, 0], g.pos)
    torch.testing.assert_close(grad[1, 0], -1.875 * value)
    with pytest.raises(ValueError, match="envelope"):
        ref.blocks(g, envelope=graphs.envelope.square())


def test_pyg_batch_local_inverses_and_empty_edges():
    a, b = graph(), graph()
    b.Hon0 = b.Hon0 * 2
    empty = select(a, [])
    empty.inv_edge_idx = torch.empty(0, dtype=torch.long)
    ref = OverlapReference("fixed", 2.)
    assert ref.blocks(empty)[1].shape == (0, 1, 4)
    parts = [ref.blocks(g) for g in [a, empty, b]]
    data = Batch.from_data_list([a, empty, b])
    torch.testing.assert_close(ref.blocks(data), tuple(torch.cat(blocks) for blocks in zip(*parts)))
    data.h0_independent[1] = False
    with pytest.raises(ValueError, match="independent"):
        ref.blocks(data)


def test_uniform_shift_of_generalized_spectrum_requires_untapered_overlap():
    g = graph()

    def assemble(on, off):
        a, b = on.reshape(2, 2, 2)
        ab = off.reshape(4, 2, 2)[::2].sum(0)
        top = torch.cat((a[:1, :1], ab[:1]), 1)
        bottom = torch.cat((ab[:1].T, b), 1)
        return torch.cat((top, bottom))

    inv = torch.linalg.inv(torch.linalg.cholesky(assemble(g.Sgon, g.Sgoff)))

    def spectrum(c, taper):
        h = assemble(*OverlapReference("fixed", c, taper=taper).blocks(g))
        return torch.linalg.eigvalsh(inv @ h @ inv.T)

    torch.testing.assert_close(spectrum(.3, None), spectrum(0., None) + .3)
    assert not torch.allclose(spectrum(.3, TAPER), spectrum(0., TAPER) + .3)


@pytest.mark.parametrize("name", ["h0_independent", "reference_unit", "reference_orbitals",
                                  "Sgon", "Sgoff", "Hon0", "Hoff0", "cell_shift"])
def test_refuse_missing_geometry_inputs(name):
    g = graph()
    del g[name]
    with pytest.raises(ValueError, match=name):
        OverlapReference("fixed", 0.).blocks(g)


def test_invalid_geometry_and_orbitals():
    g = graph()
    ref = OverlapReference("fixed", 0., basis_def=BASIS, nao_max=2)
    with pytest.raises(ValueError, match="spin"):
        g.Hon0[0, 0, 0] += 1.
        ref.blocks(g)
    with pytest.raises(ValueError, match="Hermitian"):
        g = graph()
        g.Sgoff[1, 0] += 1.
        ref.blocks(g)
    with pytest.raises(ValueError, match="basis_def"):
        g = graph()
        g.reference_orbitals[0, 1] = True
        ref.blocks(g)
    with pytest.raises(ValueError, match="reverse"):
        g = graph()
        g.inv_edge_idx = g.inv_edge_idx.flip(0)
        ref.blocks(g)
    with pytest.raises(ValueError, match="duplicate"):
        ref.blocks(select(graph(), [0, 0, 1]))
    with pytest.raises(ValueError, match="finite"):
        g = graph()
        g.Hoff0[0, 0] = float("nan")
        ref.blocks(g)


def test_invalid_config_and_fit_fail_before_marking_ready():
    with pytest.raises(ValueError, match="coefficient"):
        OverlapReference("fixed")
    with pytest.raises(ValueError, match="unit"):
        OverlapReference(unit="Ry")
    ref = OverlapReference()
    with pytest.raises(ValueError, match="before prediction"):
        ref.blocks(graph())
    bad = graph()
    del bad.Hoff
    with pytest.raises(ValueError, match="Hoff"):
        ref.fit([graph(c=100.), bad])
    g = graph()
    g.Sgon.zero_()
    g.Sgoff.zero_()
    for split in ([], [g]):
        with pytest.raises(ValueError, match="zero denominator"):
            ref.fit(split)
    assert not ref.ready
    assert ref.fit([graph()]) == pytest.approx(1.375)


@pytest.mark.parametrize("unit,scale", [("Hartree", 1.), ("eV", HARTREE_TO_EV)])
def test_energy_and_overlap_hermiticity_use_different_units(unit, scale):
    g = graph(unit=unit)
    for name in ("Hon0", "Hoff0", "Hon", "Hoff"):
        g[name] *= scale
    # A small one-sided perturbation of the SCF target also passes the fit.
    g.Hon[1, :, 1] = 5e-8 * scale
    g.Hon[1, :, 2] = 0.
    OverlapReference().fit([g])
    g.Hon[1, :, 1] = 5e-7 * scale
    with pytest.raises(ValueError, match="Hon must be Hermitian"):
        OverlapReference().fit([g])

    # The geometric overlap is dimensionless in both representations.
    g.Sgon[1, 1:3] = torch.tensor([5e-7, 0.])
    ref = OverlapReference(mode="fixed", coefficient=0.)
    ref.blocks(g)
    g.Sgon[1, 1] = 2e-6
    with pytest.raises(ValueError, match="Sgon must be Hermitian"):
        ref.blocks(g)
