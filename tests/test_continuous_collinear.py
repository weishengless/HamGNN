"""CPU regressions for external graphs, periodic output rows and collinear spin."""
from copy import deepcopy
import pickle
from types import SimpleNamespace

import pytest
import torch
from torch_geometric.data import Data

from hamgnn.models.continuous_collinear import (
    _exchange, _quintic, collinear_blocks, continuous_collinear,
    prepare_graphs, smooth_moment,
)


def sample(distance=3.0):
    return Data(
        z=torch.tensor([6, 8, 1]),
        pos=torch.tensor([[0., 0., 0.], [1., 0., 0.], [0., distance, 0.]]),
        node_counts=torch.tensor([3]),
        batch=torch.zeros(3, dtype=torch.long),
        edge_index=torch.tensor([[0, 1, 0, 2, 0, 1], [1, 0, 2, 0, 1, 0]]),
        inv_edge_idx=torch.tensor([1, 0, 3, 2, 5, 4]),
        cell_shift=torch.tensor([[0, 0, 0]] * 4 + [[-1, 0, 0], [1, 0, 0]]),
        nbr_shift=torch.tensor([[0., 0., 0.]] * 4 + [[-3., 0., 0.], [3., 0., 0.]]),
    )


def graphs(data, rows, **kwargs):
    return prepare_graphs(data, torch.tensor(rows), torch.full((3,), 1.5), 4., 1., **kwargs)


def test_saturated_odd_response_and_two_flat_derivatives():
    m = torch.tensor([-2., -1., -.5, -.1, 0., .1, .5, 1., 2.], dtype=torch.double,
                     requires_grad=True)
    a = smooth_moment(m, 1.)
    torch.testing.assert_close(a, -smooth_moment(-m, 1.))
    torch.testing.assert_close(a[[0, 1, 2, 4, 6, 7, 8]],
                               m.new_tensor([-1., -1., -.5, 0., .5, 1., 1.]))
    first, = torch.autograd.grad(a.sum(), m, create_graph=True)
    second, = torch.autograd.grad(first.sum(), m)
    mask = (m.abs() >= 1) | (m == 0)
    assert (first[mask] == 0).all() and (second[mask] == 0).all()
    assert (first[~mask] > 0).all()
    assert torch.autograd.gradcheck(_quintic, m)
    with pytest.raises(ValueError):
        smooth_moment(m, 0.)


def test_select_images_in_output_order_and_preserve_input():
    data = sample()
    data.edge_index = data.edge_index.int()
    before = data.clone()
    g = graphs(data, [5, 0, 4, 1])
    assert g.environment.edge_index.dtype == g.output.edge_index.dtype == torch.long
    assert data.edge_index.dtype == torch.int32
    assert g.output.inv_edge_idx.tolist() == [2, 3, 0, 1]
    assert g.output.cell_shift[:, 0].tolist() == [1, 0, -1, 0]
    assert g.environment.hamgnn_message_envelope.tolist() == [1.] * 6
    assert "hamgnn_message_envelope" not in data
    for k, v in before.items():
        assert torch.equal(data[k], v)
    with pytest.raises(ValueError, match="reverse edges"):
        data.cell_shift[5, 0] = 2
        graphs(data, [1, 0])


@pytest.mark.parametrize("bad", [[0], [0, 1, 1], [-1, 4], [0, 6]])
def test_reject_broken_output_mapping(bad):
    with pytest.raises(ValueError):
        graphs(sample(), bad)


@pytest.mark.parametrize("rows", [[0, 1], list(range(6))])
def test_reject_duplicate_environment_image_even_when_unselected(rows):
    data = sample()
    data.cell_shift[4:] = 0
    data.nbr_shift[4:] = 0
    with pytest.raises(ValueError, match="duplicate directed periodic edge"):
        graphs(data, rows)


@pytest.mark.parametrize("batched", [False, True])
def test_check_cartesian_shifts_against_supplied_cell(batched):
    data = sample()
    cell = torch.tensor([[3., .5, 0.], [0., 4., 0.], [0., 0., 5.]])
    data.cell = cell[None] if batched else cell
    data.nbr_shift = data.cell_shift.float() @ cell
    graphs(data, [0, 1, 4, 5])  # same atoms, distinct images
    # The two shifts still cancel, but they describe the wrong lattice.
    data.nbr_shift[4:, 1] = 0
    with pytest.raises(ValueError, match="nbr_shift"):
        graphs(data, [0, 1])


def test_different_pair_and_environment_limits():
    data = sample(3.5)
    result = graphs(data, [0, 1, 4, 5])
    assert result.environment.hamgnn_message_envelope.tolist() == [1., 1., .5, .5, 1., 1.]
    with pytest.raises(ValueError, match="single_graph"):
        graphs(data, [0, 1], single_graph=True)
    data = sample(2.5)
    shared = graphs(data, list(range(6)), single_graph=True)
    torch.testing.assert_close(shared.envelope, shared.environment.hamgnn_message_envelope)
    assert shared.envelope[2] == .5
    data = sample(3.)
    pair = graphs(data, list(range(6)))
    assert pair.envelope[2] == 0 and pair.environment.hamgnn_message_envelope[2] == 1


def test_exchange_groups_incoming_images_separately():
    data = sample()
    moment = torch.tensor([.4, -.5, .75])
    j = torch.arange(12.).reshape(6, 2)
    local = torch.arange(6.).reshape(3, 2)
    onsite, offsite = _exchange(data, moment, local, j)
    # Independent loop over the reference head's source/destination convention.
    src, dst = data.edge_index
    for i in range(3):
        expected = local[i] * moment[i]
        for k in range(6):
            if src[k] == i:
                expected += j[k] * moment[dst[k]]
            if dst[k] == i and not data.cell_shift[k].any():
                expected += j[k] * moment[src[k]]
        torch.testing.assert_close(onsite[i], expected)
    for e in range(6):
        a, b = src[e], dst[e]
        expected = local[a] * moment[a]
        if not data.cell_shift[e].any():
            expected += local[b] * moment[b]
        for k in range(6):
            if src[k] == a:
                expected += j[k] * moment[dst[k]]
            if dst[k] == b and torch.equal(data.cell_shift[k], data.cell_shift[e]):
                expected += j[k] * moment[src[k]]
        torch.testing.assert_close(offsite[e], expected)


def scalar_head():
    # Constant nonzero offsite term exposes a missing final gate.
    def one(x):
        return x * 0 + 1
    return SimpleNamespace(
        collinear_spin=True, spin_constrained=True, soc_switch=False, ham_only=True,
        calculate_band_energy=False, add_H0=False, zero_point_shift=False,
        add_quartic=False, use_learned_weight=True, nao_max=1,
        validate_elements_in_basis_def=lambda g: None,
        hamiltonian_irreps_dimensions=torch.tensor([1]),
        merge_tensor_components=lambda blocks: blocks[0],
        reorder_matrix=lambda x: x, symmetrize_onsite_hamiltonian=lambda x: x,
        symmetrize_offsite_hamiltonian=lambda x, inv: .5 * (x + x[inv]),
        apply_orbital_masks_to_hamiltonians=lambda x, y, g: (x, y),
        onsite_hamiltonian_network=one, offsite_hamiltonian_network=one,
        onsite_weight_network=one, offsite_weight_network=one,
        onsite_J_network=one, offsite_J_network=lambda x: x,
        construct_j_coupling_matrix=lambda t: t,
    )


def test_removing_zero_pair_leaves_onsites_and_other_bonds_unchanged():
    data = sample()
    all_edges = graphs(data, list(range(6)))
    fewer = graphs(data, [0, 1, 4, 5])
    m = torch.tensor([.25, -.4, .9], requires_grad=True)
    features = {"node_attr": torch.ones(3, 1),
                "edge_attr": torch.arange(6.).reshape(6, 1).requires_grad_()}
    h = scalar_head()
    x = collinear_blocks(h, all_edges, features, m)
    y = collinear_blocks(h, fewer, features, m)
    torch.testing.assert_close(x[[0, 1, 2, 3, 4, 7, 8]], y)
    assert torch.count_nonzero(x[5:7]) == 0
    torch.testing.assert_close(x[3:], x[3:][data.inv_edge_idx])
    torch.testing.assert_close(collinear_blocks(h, all_edges, features, -m), x.flip(1))
    x[:, 0].sum().backward()
    assert torch.isfinite(m.grad).all() and m.grad.abs().sum() > 0
    assert torch.count_nonzero(features["edge_attr"].grad[2:4]) == 0
    h.soc_switch = True
    with pytest.raises(ValueError):
        collinear_blocks(h, all_edges, features, m)


def representation(channels="4x0e+2x1o+2x2e", *, lite_mode=False, use_kan=False):
    from easydict import EasyDict
    from hamgnn.config.config_parsing import config_default_representation_nets
    from hamgnn.models.hamgnn_conv import HamGNNConvE3

    config = EasyDict(deepcopy(config_default_representation_nets))
    config.HamGNN_pre.update(dict(cutoff=4., num_types=10, num_layers=2, num_radial=5,
                                  radial_MLP=[8], irreps_node_features=channels,
                                  lite_mode=lite_mode, use_kan=use_kan,
                                  irreps_edge_sh="0e+1o+2e", legacy_edge_update=False))
    return HamGNNConvE3(config)


def test_real_convolutions_drop_environment_edge_at_cutoff():
    torch.manual_seed(19)
    model = representation()
    data = sample(4.)
    data.pos.requires_grad_(True)
    both = graphs(data, [0, 1, 4, 5])
    fewer = graphs(both.output, [0, 1, 2, 3])
    assert both.environment.hamgnn_message_envelope[2] == 0
    a = model(both.environment)
    b = model(fewer.environment)
    torch.testing.assert_close(a["node_attr"], b["node_attr"])
    torch.testing.assert_close(a["edge_attr"][both.rows], b["edge_attr"])
    a["node_attr"].square().sum().backward()
    assert torch.isfinite(data.pos.grad).all()
    assert "node_features" not in data


def test_single_graph_message_gate_is_active_inside_radial_cutoff():
    torch.manual_seed(23)
    model = representation()
    data = sample(3.)
    rows = torch.arange(6)
    both = graphs(data, rows.tolist(), single_graph=True)
    keep = [0, 1, 4, 5]
    reduced = graphs(data, keep).output
    fewer = graphs(reduced, list(range(4)), single_graph=True)
    # PAO support is 3 but the representation cutoff is 4. The radial
    # features on the removed pair are still nonzero in the control.
    control = both.environment.clone()
    del control.hamgnn_message_envelope
    a, b = model(both.environment), model(fewer.environment)
    torch.testing.assert_close(a["node_attr"], b["node_attr"])
    torch.testing.assert_close(a["edge_attr"][keep], b["edge_attr"])
    assert not torch.equal(model(control)["node_attr"], a["node_attr"])

    # Only the gate depends on the radii. The derivative at 2.5 must reach
    # the convolution even without evaluating the Hamiltonian head.
    radii = torch.full((3,), 1.5, requires_grad=True)
    inside = prepare_graphs(sample(2.5), rows, radii, 4., 1., single_graph=True)
    loss = model(inside.environment)["node_attr"].square().sum()
    grad, = torch.autograd.grad(loss, radii)
    assert torch.isfinite(grad).all() and grad[2] != 0


@pytest.mark.parametrize("lite_mode,use_kan", [(False, False), (True, False), (True, True)])
def test_real_head_after_last_environment_pair_disappears(lite_mode, use_kan):
    from e3nn import o3
    from hamgnn.models.hamgnn_output import HamGNNPlusPlusOut

    torch.manual_seed(29)
    channels = "14x0e+16x1o+5x1e+4x2o+11x2e+4x3o+1x3e+1x4e"
    model = representation(channels, lite_mode=lite_mode, use_kan=use_kan)
    irreps = o3.Irreps(channels)
    head = HamGNNPlusPlusOut(irreps, irreps, nao_max=14, ham_only=True, soc_switch=False,
                             spin_constrained=True, collinear_spin=True, calculate_sparsity=False)

    def evaluate(edges):
        data = Data(
            z=torch.tensor([6, 8]), node_counts=torch.tensor([2]),
            batch=torch.zeros(2, dtype=torch.long),
            pos=torch.tensor([[0., 0., 0.], [3., 0., 0.]], requires_grad=True),
            edge_index=torch.tensor([[0, 1], [1, 0]])[:, :edges],
            inv_edge_idx=torch.tensor([1, 0])[:edges],
            cell_shift=torch.zeros(edges, 3, dtype=torch.long),
            nbr_shift=torch.zeros(edges, 3),
        )
        g = prepare_graphs(data, torch.arange(edges), torch.full((2,), 1.5),
                           4., 1., single_graph=True)
        h = continuous_collinear(model, head, g, torch.tensor([.5, -.5]), saturation=1.)
        assert h.shape == (2 + edges, 2, 196)
        assert torch.isfinite(h).all() and torch.count_nonzero(h[2:]) == 0
        grad, = torch.autograd.grad(h[:2].square().sum(), data.pos, allow_unused=True)
        return h[:2].detach(), torch.zeros_like(data.pos) if grad is None else grad

    retained, at_cutoff = evaluate(2)
    isolated, outside = evaluate(0)
    torch.testing.assert_close(isolated, retained)
    torch.testing.assert_close(at_cutoff, torch.zeros_like(at_cutoff))
    torch.testing.assert_close(outside, at_cutoff)


def test_native_head_parity_inside_plateau_and_spin_reversal():
    from e3nn import o3
    from hamgnn.config.config_parsing import config_default_representation_nets
    from hamgnn.models.hamgnn_output import HamGNNPlusPlusOut

    torch.manual_seed(37)
    data = sample(2.)
    both = graphs(data, list(range(6)))
    channels = o3.Irreps(config_default_representation_nets["HamGNN_pre"]["irreps_node_features"])
    head = HamGNNPlusPlusOut(channels, channels, nao_max=14, ham_only=True, soc_switch=False,
                             spin_constrained=True, collinear_spin=True, calculate_sparsity=False)
    features = {"node_attr": torch.randn(3, channels.dim),
                "edge_attr": torch.randn(6, channels.dim)}
    spins = torch.tensor([1., -1., 0.])

    # The stock training head needs target placeholders. The new interface
    # above runs on the geometry alone.
    stock = data.clone()
    stock.Hon, stock.Hoff = torch.zeros(3, 2, 196), torch.zeros(6, 2, 196)
    stock.Son, stock.Soff = torch.zeros(3, 196), torch.zeros(6, 196)
    stock.spin_length = spins.abs()
    stock.spin_vec = torch.zeros(3, 3)
    stock.spin_vec[:, 2] = spins
    raw = head(stock, features)["hamiltonian"].reshape(-1, 2, 14, 14)
    rev = torch.cat([torch.arange(3), 3 + data.inv_edge_idx])
    expected = .5 * (raw + raw[rev].transpose(-1, -2))

    class Frozen:
        build_internal_graph = False
        cutoff = 4.

        def __call__(self, graph):
            return features

    result = continuous_collinear(Frozen(), head, both, spins, saturation=1.)
    torch.testing.assert_close(result, expected.flatten(2))
    explicit = continuous_collinear(Frozen(), head, both, spins, saturation=1., exchange_mode="cell")
    torch.testing.assert_close(explicit, result, rtol=0, atol=0)
    reversed_spin = continuous_collinear(Frozen(), head, both, -spins, saturation=1.)
    torch.testing.assert_close(result, reversed_spin.flip(1))
    empty = prepare_graphs(data, torch.empty(0, dtype=torch.long), torch.full((3,), .25), 4., .5)
    isolated = continuous_collinear(Frozen(), head, empty, spins, saturation=1.)
    assert isolated.shape == (3, 2, 196)
    result.square().mean().backward()
    grads = [p.grad for p in head.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_invalid_inputs_and_mismatched_radii():
    data = sample()
    with pytest.raises(ValueError, match="cutoffs"):
        continuous_collinear(SimpleNamespace(cutoff=5.), scalar_head(),
                             graphs(data, [0, 1]), torch.ones(3), 1.)
    with pytest.raises(ValueError, match="finite"):
        smooth_moment(torch.tensor([float("nan")]), 1.)
    with pytest.raises(ValueError, match="structure"):
        graphs(Data(**{**data.to_dict(), "node_counts": torch.tensor([2, 1])}), [0, 1])
    with pytest.raises(ValueError, match="support"):
        prepare_graphs(data, torch.tensor([0, 1]), torch.ones(3) * 3, 4., 1.)
    data.cell_shift = data.cell_shift.float()
    data.cell_shift[[4, 5], 0] *= .5
    with pytest.raises(ValueError, match="integer"):
        graphs(data, [0, 1])


def test_no_output_edges_still_has_onsite_exchange():
    rows = torch.empty(0, dtype=torch.long)
    graph = prepare_graphs(sample(), rows, torch.full((3,), .25), 4., .5)
    features = {"node_attr": torch.ones(3, 1), "edge_attr": torch.ones(6, 1)}
    m = torch.tensor([-.5, 0., .5])
    h = collinear_blocks(scalar_head(), graph, features, m)
    assert h.shape == (3, 2, 1)
    torch.testing.assert_close(h[:, 0, 0], 1 + m)
    torch.testing.assert_close(h[:, 1, 0], 1 - m)


@pytest.mark.parametrize("early", [True, False])
@pytest.mark.parametrize("single_graph", [True, False])
def test_fresh_gate_derivatives_across_forwards(early, single_graph):
    # Probe the taper midpoint of each gate. A live radial term would still
    # produce a plausible derivative if the envelope had been detached.
    class Probe:
        cutoff = 4.
        build_internal_graph = False

        def __call__(self, graph):
            src, dst = graph.edge_index
            r = (graph.pos[dst] - graph.pos[src] + graph.nbr_shift).norm(dim=-1)
            return {"node_attr": graph.pos[:, :1],
                    "edge_attr": (r * graph.hamgnn_message_envelope)[:, None]}

    def prepare(distance):
        d = sample()
        d.pos = d.pos.double()
        d.pos[2, 1] = distance
        d.pos.requires_grad_(early)
        g = graphs(d, list(range(6)), single_graph=single_graph)
        d.pos.requires_grad_()
        return d, g

    def evaluate(g):
        blocks = continuous_collinear(Probe(), scalar_head(), g, torch.ones(3), 1.)
        # The onsite exchange probes message edges, the bond the output gate.
        return blocks[0, 0, 0] + blocks[5, 0, 0]

    d, g = prepare(2.5)
    step = 1.e-5
    with torch.no_grad():
        diff = (evaluate(prepare(2.5 + step)[1]) - evaluate(prepare(2.5 - step)[1])) / (2 * step)
    assert diff.abs() > 1.
    for _ in range(2):
        dy = torch.autograd.grad(evaluate(g), d.pos)[0][2, 1]
        torch.testing.assert_close(dy, diff, atol=1.e-7, rtol=1.e-7)


def test_prepared_rows_are_independent_of_caller_buffer():
    rows = torch.arange(4)
    pair = prepare_graphs(sample(), rows, torch.full((3,), 1.5), 4., 1.)
    rows.copy_(torch.tensor([2, 3, 0, 1]))
    assert pair.rows.tolist() == [0, 1, 2, 3]


def test_reject_integer_positions_and_wrapped_inverse_images():
    d = sample()
    d.pos = d.pos.long()
    with pytest.raises(ValueError, match="floating point positions"):
        graphs(d, [0, 1])
    d = sample()
    d.cell_shift = d.cell_shift.byte()
    with pytest.raises(ValueError, match="reverse edges"):
        graphs(d, [0, 1])


def test_periodic_matches_cell_when_all_output_pairs_have_zero_shift():
    pair = graphs(sample(2.5), [0, 1, 2, 3])
    features = {"node_attr": torch.ones(3, 1), "edge_attr": torch.arange(6.).reshape(6, 1)}
    spin = torch.tensor([.75, -.5, .25])
    head = scalar_head()
    default = collinear_blocks(head, pair, features, spin)
    periodic = collinear_blocks(head, pair, features, spin, exchange_mode="periodic")
    torch.testing.assert_close(periodic, default)


def test_periodic_blocks_count_each_directed_image_and_differentiate():
    # 0 and 1 interact twice (two images). 0 and 2 interact once.
    pair = graphs(sample(2.), list(range(6)))
    head = scalar_head()
    head.offsite_J_network = torch.nn.Linear(1, 1, bias=False).double()
    with torch.no_grad():
        head.offsite_J_network.weight.fill_(1.)
    moment = torch.tensor([1., -.5, .25], dtype=torch.double, requires_grad=True)
    edge = torch.arange(1., 7., dtype=torch.double).view(-1, 1).requires_grad_()
    features = {"node_attr": edge.new_ones(3, 1), "edge_attr": edge}
    h = collinear_blocks(head, pair, features, moment, exchange_mode="periodic")

    # For atom 0 the four 0–1 couplings total 14, the two 0–2 ones total 7.
    # The diagonal exchange is 1 - 14/2 + 7/4. Pair values are Hermitian.
    signed = edge.new_tensor([-4.25, 13.5, 7.25, 4.875, 4.875, 2.125, 2.125, 4.875, 4.875])
    torch.testing.assert_close(h[:, 0, 0], 1 + signed)
    torch.testing.assert_close(h[:, 1, 0], 1 - signed)

    # Use inequivalent diagonal and off-diagonal terms in the scalar loss.
    loss = h[0, 0, 0] + 2 * h[3, 0, 0] - h[5, 0, 0]
    dm, de, dw = torch.autograd.grad(loss, (moment, edge, head.offsite_J_network.weight))
    torch.testing.assert_close(dm, edge.new_tensor([12.5, 23., 9.5]))
    torch.testing.assert_close(de[:, 0], edge.new_tensor([.25, .25, -.125, -.125, .25, .25]))
    torch.testing.assert_close(dw, edge.new_tensor([[2.625]]))


def test_continuous_periodic_exchange_preserves_wrapped_cell_outputs_and_gradients():
    from easydict import EasyDict
    from hamgnn.config.config_parsing import config_default_representation_nets
    from hamgnn.models.hamgnn_conv import HamGNNConvE3
    from hamgnn.models.hamgnn_output import HamGNNPlusPlusOut

    torch.manual_seed(729)
    config = EasyDict(deepcopy(config_default_representation_nets))
    config.HamGNN_pre.update(dict(cutoff=4., num_types=10, num_layers=2, num_radial=5,
                                  radial_MLP=[8], legacy_edge_update=False,
                                  irreps_node_features="14x0e+16x1o+5x1e+4x2o+11x2e+4x3o+1x3e+1x4e",
                                  irreps_edge_sh="0e+1o+2e+3o+4e"))
    model = HamGNNConvE3(config).eval()
    channels = model.irreps_node_features
    head = HamGNNPlusPlusOut(channels, channels, nao_max=14, ham_only=True, soc_switch=False,
                             spin_constrained=True, collinear_spin=True, calculate_sparsity=False).eval()
    a = sample(2.5)
    a.cell = 3. * torch.eye(3)
    b = a.clone()
    shifts = torch.zeros_like(a.pos, dtype=torch.long)
    shifts[1, 0] = 1
    src, dst = a.edge_index
    b.pos += 3. * shifts
    b.cell_shift += shifts[src] - shifts[dst]
    b.nbr_shift += 3. * (shifts[src] - shifts[dst])
    torch.testing.assert_close(a.pos[dst] + a.nbr_shift - a.pos[src],
                               b.pos[dst] + b.nbr_shift - b.pos[src])
    spin = torch.tensor([.3, -.7, .5], requires_grad=True)
    params = tuple(p for net in (model, head) for p in net.parameters() if p.requires_grad)

    def run(crystal):
        crystal.pos.requires_grad_()
        pair = graphs(crystal, [4, 5, 2, 3, 0, 1])
        h = continuous_collinear(model, head, pair, spin, 1., exchange_mode="periodic")
        loss = (h[:, 0].square() + .5 * h[:, 1].square()).sum()
        return h, torch.autograd.grad(loss, (spin, crystal.pos, *params), allow_unused=True)

    h, grad = run(a)
    rewrapped, other = run(b)
    assert h.shape == (9, 2, 196)
    torch.testing.assert_close(h, rewrapped)
    assert all(x is not None and x.abs().max() > 0 for x in grad[:2])
    assert any(x is not None and x.abs().max() > 0 for x in grad[2:])
    for x, y in zip(grad, other):
        assert (x is None) == (y is None)
        if x is not None:
            torch.testing.assert_close(x, y)


def test_unknown_exchange_mode_cannot_silently_select_checkpoint_convention():
    pair = graphs(sample(2.), list(range(6)))
    features = {"node_attr": torch.ones(3, 1), "edge_attr": torch.ones(6, 1)}
    with pytest.raises(ValueError, match="exchange_mode"):
        collinear_blocks(scalar_head(), pair, features, torch.ones(3), exchange_mode="perodic")


@pytest.mark.parametrize("early", [True, False])
def test_reusing_periodic_topology_rebuilds_translation_gradients(early):
    data = sample()
    # The selected images have length 2.5, halfway through the PAO taper.
    data.nbr_shift[4:, 0] = torch.tensor([-3.5, 3.5])
    data.nbr_shift.requires_grad_(early)
    pair = graphs(data, [5, 4])
    data.nbr_shift.requires_grad_()

    expected = torch.zeros_like(data.nbr_shift)
    expected[4:, 0] = torch.tensor([1.875, -1.875])
    for _ in range(2):
        torch.testing.assert_close(pair.output.nbr_shift, data.nbr_shift[[5, 4]])
        derivative, = torch.autograd.grad(pair.envelope.sum(), data.nbr_shift)
        torch.testing.assert_close(derivative, expected)


@pytest.mark.parametrize("legacy", [True, False])
def test_cached_topology_uses_live_periodic_shifts(legacy):
    data = sample()
    data.nbr_shift[4:, 0] = torch.tensor([-3.5, 3.5])
    pair = graphs(data, [5, 4])
    if legacy:
        # The previous pickle stored a materialized output view under "output".
        pair.__dict__["output"] = pair.output
        del pair._output
    restored = pickle.loads(pickle.dumps(pair))
    shifts = restored.environment.nbr_shift.requires_grad_()
    expected = torch.zeros_like(shifts)
    expected[4:, 0] = torch.tensor([1.875, -1.875])
    for _ in range(2):
        torch.testing.assert_close(restored.output.nbr_shift, shifts[[5, 4]])
        torch.testing.assert_close(restored.envelope, torch.full((2,), .5))
        grad, = torch.autograd.grad(restored.envelope.sum(), shifts)
        torch.testing.assert_close(grad, expected)
