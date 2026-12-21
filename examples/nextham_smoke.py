# SPDX-License-Identifier: GPL-3.0-only
"""Run from the checkout with python -m examples.nextham_smoke.

For a trusted OpenMX archive, add --npz graph_data.npz --index 0
--radii radii.npy --cutoff 16 --width 1 --device cuda. Lengths are in Bohr.
The default uses two smaller transformer blocks, one TraceGrad update and fresh weights.
Use --full for the default model size or --steps 0 for inference only.
The reported MAE is on the selected structure, with no held-out evaluation.
"""
import argparse
import sys

import numpy as np
import torch
from torch_geometric.data import Data

from hamgnn.models.continuous_collinear import continuous_collinear, prepare_graphs
from hamgnn.models.hamgnn_output import HamGNNPlusPlusOut
from hamgnn.models.nextham import NextHAMRepresentation


def synthetic_graph():
    """Two atoms with two distinct image pairs and 25 active Cr slots."""
    valid = torch.ones(2, 26, dtype=torch.bool)
    valid[0, 2] = False  # Cr s2p2d2f1 in the padded OpenMX basis
    cell = torch.diag(torch.tensor([16., 32., 32.]))
    images = torch.tensor([[0, 0, 0], [0, 0, 0], [-1, 0, 0], [1, 0, 0]])
    onsite = torch.diag_embed(valid.float()).flatten(1)
    hop = torch.diag(valid[0].float())
    hop[0, 3] = .2
    bonds = torch.stack((hop, hop.T, .3 * hop, .3 * hop.T)).flatten(1)
    h0 = -.2 * onsite[:, None].repeat(1, 2, 1)
    t0 = -.01 * bonds[:, None].repeat(1, 2, 1)
    return Data(
        z=torch.tensor([24, 53]), pos=torch.tensor([[0., 0., 0.], [5., .2, .3]]),
        node_counts=torch.tensor([2]), cell=cell[None],
        edge_index=torch.tensor([[0, 1, 0, 1], [1, 0, 1, 0]]),
        inv_edge_idx=torch.tensor([1, 0, 3, 2]), cell_shift=images, nbr_shift=images.float() @ cell,
        spin_length=torch.tensor([.75, .25]), spin_vec=torch.tensor([[0., 0., 1.], [0., 0., -1.]]),
        reference_unit="Hartree", h0_independent=True, reference_orbitals=valid,
        Hon0=h0, Hoff0=t0, Sgon=onsite, Sgoff=.02 * bonds,
        Hon=h0 + onsite[:, None] * torch.tensor([[.04], [.02]]),
        Hoff=t0 + .002 * bonds[:, None],
    )


def atom_vector(path, n):
    values = np.load(path, allow_pickle=False)
    if values.shape != (n,) or values.dtype.kind not in "fiu" or not np.isfinite(values).all():
        raise ValueError(f"{path} must contain {n} finite real values in graph atom order")
    return torch.as_tensor(values, dtype=torch.float32)


def load_inputs(args):
    if args.npz:
        from hamgnn.data.graph_data import NPZGraphDataset

        data = NPZGraphDataset(args.npz)[args.index]
    else:
        data = synthetic_graph()
    if "reference_orbitals" not in data or "h0_independent" not in data:
        raise ValueError("pack the OpenMX graph with independent_reference enabled")
    n = len(data.z)
    data.batch = torch.zeros(n, dtype=torch.long)
    data.node_counts = torch.as_tensor(data.node_counts).reshape(-1)
    if args.moments:
        moments = atom_vector(args.moments, n)
    else:
        if "spin_length" not in data or "spin_vec" not in data:
            raise ValueError("supply --moments for graphs without initial spin metadata")
        moments = (data.spin_length * data.spin_vec[:, 2]).float()
    if not torch.count_nonzero(moments):
        print("All moments vanish. Supply --moments to exercise magnetic exchange.", file=sys.stderr)
    radius = args.radius if args.radius is not None else args.cutoff / 2
    radii = atom_vector(args.radii, n) if args.radii else torch.full((n,), radius)
    if (radii > args.cutoff / 2).any():
        raise ValueError("use a cutoff at least twice the largest PAO radius")
    return data, moments, radii


def make_model(data, radii, args):
    # The overlap reference uses one basis and taper radius per atomic number.
    slots, sizes = {}, {}
    for z, active, radius in zip(data.z.tolist(), data.reference_orbitals, radii.tolist()):
        indices = active.nonzero().flatten().tolist()
        if z in slots and (slots[z] != indices or sizes[z] != radius):
            raise ValueError(f"inconsistent orbital slots or radii for Z={z}")
        slots[z], sizes[z] = indices, radius
    d = data.reference_orbitals.size(1)
    options = {} if args.full else dict(num_layers=2, num_heads=2, lmax=2, num_radial=8,
                                        radial_hidden=16, trace_hidden=16, trace_dim=8)
    rep = NextHAMRepresentation(cutoff=args.cutoff, nao_max=d, basis_def=slots,
                                edge_chunk_size=args.edge_chunk_size, **options)
    reference = dict(basis_overrides=slots, taper=dict(width=args.width, radii=sizes),
                     unit="eV", residual_unit="eV")
    if not args.steps:
        reference.update(mode="fixed", coefficient=0.)
    head = HamGNNPlusPlusOut(
        rep.irreps_node_features, rep.irreps_node_features, nao_max=d,
        ham_only=True, spin_constrained=True, collinear_spin=True, soc_switch=False,
        overlap_reference=reference,
    )
    if args.steps:
        head.overlap_reference.fit([data])
    return rep, head


def run(args):
    torch.manual_seed(17)
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in this PyTorch environment")
        torch.cuda.reset_peak_memory_stats(device)
    else:
        torch.set_num_threads(1)
    data, moments, radii = load_inputs(args)
    magnetic_fixture = args.npz is None and args.moments is None
    if args.steps and ("Hon" not in data or "Hoff" not in data):
        raise ValueError("training requires Hon and Hoff, use --steps 0 for geometry-only inference")
    print(f"active_orbitals={dict(zip(data.z.tolist(), data.reference_orbitals.sum(1).tolist()))} "
          f"positive_moments={int((moments > 0).sum())} negative_moments={int((moments < 0).sum())}",
          flush=True)
    rep, head = make_model(data, radii, args)
    n, d = data.reference_orbitals.shape
    if args.steps:
        valid = data.reference_orbitals
        src, dst = data.edge_index
        mask = torch.cat((valid[:, :, None] & valid[:, None, :],
                          valid[src, :, None] & valid[dst, None, :])).flatten(1)
        active = 2 * mask.sum().item()
        padding = ~mask[:, None].to(device)
        target = torch.cat((data.Hon, data.Hoff)).to(device)

        def mae(h):
            # Boolean indexing allocates a large list of coordinates on CUDA.
            delta = (h - target).masked_fill_(padding, 0.)
            return delta.abs().sum() / active

    # Only independent geometry inputs go to the representation and readout.
    for key in ("Hon", "Hoff", "Son", "Soff", "dSon", "dSoff", "spin_length", "spin_vec",
                "total_energy", "max_scf"):
        if key in data:
            del data[key]
    data, moments = data.to(device), moments.to(device)
    rows = torch.arange(data.edge_index.size(1), device=device)
    graphs = prepare_graphs(data, rows, radii.to(device), args.cutoff, args.width, single_graph=True)
    model = torch.nn.ModuleList([rep, head]).to(device)
    count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"device={device} atoms={n} edges={len(rows)} nao_max={d} layers={len(rep.blocks)} "
          f"features={rep.irreps_node_features.dim} trainable_parameters={count} "
          f"c={head.overlap_reference.coefficient:.6g} eV", flush=True)

    def predict(spins):
        h = continuous_collinear(rep, head, graphs, spins, saturation=args.saturation,
                                 exchange_mode="periodic")
        if not torch.isfinite(h).all():
            raise FloatingPointError("nonfinite Hamiltonian")
        return h

    if args.steps:
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        for step in range(args.steps):
            optimizer.zero_grad(set_to_none=True)
            loss = mae(predict(moments))
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite MAE")
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True).item()
            if magnetic_fixture and step == 0 and norm == 0.:
                raise AssertionError("the magnetic fixture requires a nonzero initial gradient norm")
            optimizer.step()
            print(f"step={step+1} MAE={loss.item():.6g} {data.reference_unit} grad_norm={norm:.6g}")

    model.eval()
    with torch.inference_mode():
        h = predict(moments)
        if args.steps:
            print(f"final_MAE={mae(h).item():.6g} {data.reference_unit}")
        reverse = torch.cat((torch.arange(n, device=device), n + data.inv_edge_idx))
        transposed = h[reverse].unflatten(-1, (d, d)).mT.flatten(-2)
        flipped = predict(-moments).flip(1)
        splitting = (h[:, 0] - h[:, 1]).abs().max().item()
        print(f"max_spin_splitting={splitting:.6g} "
              f"max_spin_reversal_error={(h - flipped).abs().max().item():.3g} "
              f"max_hermitian_error={(h - transposed).abs().max().item():.3g} {data.reference_unit}")
        torch.testing.assert_close(h, flipped, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(h, transposed)
        # Identical spin channels also pass both symmetry checks.
        if magnetic_fixture and splitting == 0.:
            raise AssertionError("the magnetic fixture requires nonzero spin splitting")
    if sys.platform != "win32":
        import resource

        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        print(f"peak_RSS_MiB={rss / (2**20 if sys.platform == 'darwin' else 1024):.1f}")
    if device.type == "cuda":
        print(f"peak_cuda_allocated_MiB={torch.cuda.max_memory_allocated(device) / 2**20:.1f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--npz", help="trusted graph_data.npz archive (loads pickled graph objects)")
    parser.add_argument("--index", type=int, default=0, help="zero-based graph index")
    parser.add_argument("--device", default="cpu", help="cpu, cuda or cuda:N")
    parser.add_argument("--moments", help="signed moments [N] .npy, defaults to initial graph spins")
    parser.add_argument("--saturation", type=float, default=1.)
    parser.add_argument("--cutoff", type=float, default=16.)
    parser.add_argument("--width", type=float, default=1.)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--radius", type=float, help="uniform PAO radius for all atoms")
    group.add_argument("--radii", help="PAO radii [N] .npy in atom order, constant per element")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--edge-chunk-size", type=int, help="maximum rows per attention tensor product")
    parser.add_argument("--steps", type=int, default=1, help="Adam steps, 0 skips fitting and sets c=0")
    args = parser.parse_args()
    if args.steps < 0 or args.index < 0:
        parser.error("--steps and --index must be nonnegative")
    if args.npz and args.radius is None and args.radii is None:
        parser.error("supply the PAO radii from your OpenMX basis using --radii or --radius")
    run(args)


if __name__ == "__main__":
    main()
