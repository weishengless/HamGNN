# NextHAM for collinear OpenMX graphs

This experimental Python API replaces the representation in
[the external-graph collinear model](../README.md#smooth-collinear-blocks-on-external-graphs-python-api).
It keeps the existing OpenMX packer, orbital masks, PAO edge selection,
exchange implementation, Hermitian projection and optional overlap reference.
For single-structure inference from a v2 checkpoint, see the
[standard YAML entry point](nextham_inference.md#predict-one-registered-frame-with-the-standard-yaml-entry-point).

For held-out evaluation, checkpointing and optional reciprocal-space
supervision, see [the single-device training example](nextham_training.md).

## Run a first calculation

From a checkout in the HamGNN environment, run the two-layer example
and then the four-layer version.

```bash
export OMP_NUM_THREADS=1
python -m pytest -q tests/test_nextham*.py
python -m examples.nextham_smoke --steps 2
python -m examples.nextham_smoke --full --steps 2 --edge-chunk-size 3
```

Both examples start from fresh weights. They fit a single synthetic periodic
Cr–I graph, report masked matrix MAE in the graph's energy unit and check
finite gradients, spin reversal and Hermiticity. With the built-in moments
of +0.75 and −0.25, the example also requires a nonzero initial gradient
norm during training and distinct spin channels even with `--steps 0`.
Identical channels would pass the reversal check alone. External graphs and
moment arrays may legitimately give zero splitting. These checks measure
implementation behavior. They cannot establish material accuracy.

## Choosing FP32 for training

The [five-seed CrOCl study](https://github.com/weishengless/HamGNN/pull/7#issuecomment-8074347427)
supports opt-in FP32 **matrix fitting** with the four-layer representation
(`trace_hidden=130`). It used per-structure masked MSE in eV², AdamW,
gradient clipping at 1, and no AMP or TF32. The Adam + MAE example above
only checks the interface. Elementwise MAE was more sensitive to small
changes in the signs of residuals in repeated short runs.

- At equal updates the port had lower mean development MAE than two-layer
  R2 in all five pairs. R2 did better at equal training time. The port used
  less peak GPU memory per rank. Try `edge_chunk_size=4096` first if it
  fits. Smaller chunks can save memory at substantial cost in step time.
- Check onsite and offsite errors separately. The lower overall MAE hid
  [larger onsite errors](https://github.com/weishengless/HamGNN/issues/12).
  No previously unseen test trajectories were available. Validate spectra,
  occupations and spin splittings against independent labels before using
  a checkpoint for band or dynamics calculations.
- [Known FP32 sensitivity](https://github.com/weishengless/HamGNN/pull/7#discussion_r5012566445)
  is most visible near initialization. Even a cyclic permutation of axes
  can change aligned matrix entries and optimizer updates. Restoring the
  same seed and data order does not guarantee repeatable local predictions.
  Check multiple seeds and individual blocks, especially for fine spectra.

Run the small six-image iodine regression on CPU to inspect the signed
transverse p splitting, aligned p diagonals and actual AdamW updates.
The test uses a promoted MSE reduction to isolate model arithmetic.
It reports the 0.1 meV FP32 alert even when it passes. Its separate
100 meV FP32 ceiling catches the large amplification seen before the
normalization fix. That ceiling applies only to this synthetic regression.

```bash
python -m pytest -q -s tests/test_nextham_symmetry.py -k strained_iodine
```

## Test a real graph

Use a trusted OpenMX `graph_data.npz` built with
[`independent_reference: true`](../DFT_interfaces/openmx/magnetism/README.md#independent-collinear-reference).
The repository loader deserializes Python objects. The example reads one
structure by its zero-based index. Adapt the paths, cutoff and width to the
actual basis. The numbers in this command are illustrative.

```bash
python -m examples.nextham_smoke --device cuda --npz graph_data.npz --index 0 \
    --radii radii.npy --moments signed_moments.npy --cutoff 20 --width 1 \
    --edge-chunk-size 256 --steps 2
```

- Supply a numeric `[N]` array of PAO radii in Bohr in atom order, constant
  within each element. Use `--radius` only for a common radius. Set the
  cutoff to at least twice the largest radius. Use the same taper as in
  training. The example treats the supplied directed graph as the PAO graph.
- Supply a numeric `[N]` array of **signed** moments in the same order.
  Omitting it uses the initial graph moments. Equal spin populations yield
  zero, which cannot test a Néel splitting. For C200 check the actual
  sublattices, set Cr to the prescribed +3 and −3 if appropriate, and check
  that Cr has slots 0, 1 and 3 through 25 in the 26-slot basis. The example
  takes basis overrides from the graph. It cannot restore missing orbitals.
- The labelled check fits the shared overlap coefficient on this one graph.
  `--steps 0` accepts a geometry-only graph and sets that coefficient to
  zero. It checks inference with newly initialized weights. No trained
  checkpoint or predictions are saved. For a scientific fit, estimate the
  coefficient on the training split only and keep it fixed for validation.
- `--full` selects the four-layer variant. Start small on large structures.
  `--edge-chunk-size` limits rows per call to the two attention tensor
  products, `message_tp` and `value_tp`. Training recomputes those activations
  during backward. On the synthetic graph, four bonds and two temporary
  onsite loops give two chunks of three rows at size three. TraceGrad still
  processes all six rows at once. Attention normalization spans all incoming
  edges per atom, and the final readout processes all selected blocks together.

## Reuse a model in Python

Given a compatible collinear `head`, prepared `graphs`, the graph cutoff
and a signed moment tensor on the same device, the following computes the
two spin channels. Use the same irreps for both head inputs. The default
690-component representation includes all channels required for the
26-slot OpenMX head. The complete example constructs the head and graph.

```python
from hamgnn.models.nextham import NextHAMRepresentation
from hamgnn.models.continuous_collinear import continuous_collinear

representation = NextHAMRepresentation(
    cutoff=graphs.cutoff, nao_max=head.nao_max,
    basis_def=head.basis_def, edge_chunk_size=256,
).to(signed_moments.device)
blocks = continuous_collinear(
    representation, head, graphs, signed_moments,
    saturation=1.0, exchange_mode="periodic",
)
```

Keep both directions of every selected image. With an extended environment
graph, supply an independent H0 and geometry overlap in environment row
order, including any extra rows. The head selects the requested PAO rows.
Only zero-image onsite loops are added internally. Periodic self-images
remain separate bonds. The envelope acts inside attention normalization
and on the values so a departing neighbor contributes smoothly. Smooth
message weights do not supply derivatives of externally tabulated H0 or Sg.

## Relation to upstream

Adapted from [NextHAM at 4397dc4](https://github.com/DavidYin94/NextHAM/tree/4397dc4933510d9d568f7a36f7d68e4904be0a6e)
and [Yin et al., ICLR 2026](https://arxiv.org/abs/2509.19877).
The upstream MIT notice is included in the package. We keep the Gaussian
distance expansion, H0-based node and edge initialization, multi-head
equivariant attention, direct edge updates and intermediate TraceGrad updates.

The port uses one shared model across distances, with equivariant final node
and edge features through angular momentum six. The radial basis scales with
the graph cutoff. TraceGrad differentiates through the norm scale. The
existing collinear head predicts independent spin splitting and adds the
reference once. It uses one spin-shared H0 as input in eV and returns the
assembled Hamiltonian in the graph unit. Keep the head's `add_H0` disabled.

The Transformer keeps centered normalization for invariant scalars. For
each other irrep type in a row, let `v = mean(x²)` and `eps = 1e-5`.
The usual RMS gain `s = 1 / sqrt(v + eps)` becomes
`s + (1 - s) * exp(-v / eps)` before the learned weight. At zero the
gain is one, so repeated normalizations no longer multiply roundoff in
symmetry-forbidden channels by about 316 each. For `v` well above
`eps` the original gain is recovered. This smooth interpolation uses
the same invariant for all components and preserves position gradients.

Earlier bare state dictionaries still load, but predictions can change.
Use the original revision for historical comparisons. The training example
requires [explicit v1 migration](nextham_training.md#checkpoint-identity-and-migration).

This variant targets collinear calculations without SOC. The upstream
ABACUS SOC weights, four separate distance models and auxiliary trace objective
are outside this implementation. The training example adapts the subspace
loss to joint collinear filling and a physical OpenMX overlap. Store the
model configuration, orbital masks, saturation, taper, energy units and
exchange convention alongside any weights you train.
