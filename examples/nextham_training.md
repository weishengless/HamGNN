# Training the collinear NextHAM model on OpenMX graphs

Use this example from a checkout in the HamGNN environment. It trains the
[periodic exchange model](nextham.md) on one CPU or GPU and evaluates a
separate validation split. The standard HamGNN Lightning entry point and its
checkpoints are unchanged. This example has its own YAML and checkpoint format.

## Prepare the inputs

Start with [nextham_crocl.yaml](nextham_crocl.yaml). Paths in the YAML
are relative to the working directory. Load only trusted files. The existing
OpenMX NPZ loader unpickles Python objects.

| Key | Expected input |
| --- | --- |
| `npz` | A small `graph_data.npz`, or a UTF-8 `.txt` list of one-structure NPZ files. Paths inside the list are relative to the list file. Blank and `#` comment lines are skipped. |
| `split` | NPZ containing disjoint nonempty integer arrays `train_idx` and `val_idx`. Optional `test_idx` is checked for overlap and excluded from training and evaluation. |
| `radii` | Numeric `.npy` of shape `[N]`, in Bohr and in atom order. Supply one consistent radius per element. |
| `moments` | Signed initial moments in a numeric `.npy`, shape `[N]` or `[number_of_graphs,N]`. Omit for initial `spin_length * spin_vec[:,2]` in each graph. |
| `coefficient_ev` | Shared c in eV for the tapered H₀ + c Sg reference. Set to `null` to fit on training structures once. |
| `model` | Keyword arguments to `NextHAMRepresentation`. The graph provides its basis and padded orbital width. The top-level `cutoff` is in Bohr. |

Indices start at zero in manifest order or the archive's dataset order.
Dictionary keys in an NPZ can differ from these indices. The monolithic
loader deserializes the entire archive. For a large trajectory, use the
manifest to load one structure at a time and leave excluded files unopened.
Separate correlated frames by trajectory when constructing a development
split. An index check alone cannot identify correlated or duplicate samples.

Pack labelled collinear graphs with
[`independent_reference: true`](../DFT_interfaces/openmx/magnetism/README.md#independent-collinear-reference).
Keep the onsite blocks and both directions of every PAO image in graph order.
Use a common atom count, species basis and orbital slots across structures.
For shared moments, verify that magnetic sublattices keep their row order.
An element sequence check cannot detect permutations of two Cr sites.
The model receives geometry, H₀, Sg and initial moments. The SCF Hamiltonian
and physical overlap stay separate. Only spectral calculations need the
physical `Son` and `Soff` fields. Sg is never substituted for S there.

The C200 example assumes 32 Cr, 32 O and 32 Cl atoms, with 25/13/13 active
orbitals in 26 slots and radii of 8/7/8 Bohr. Cr uses slots 0, 1 and 3–25.
Check the 16 positive and 16 negative Cr moments (±3) and the 64 zeros in
your actual atom order. Saturation 1 maps ±3 to ±1. The four-layer model
with `trace_hidden: 130` has 3,000,962 trainable parameters. Chunk size 256
limits attention tensor products only.

## Run a paired pilot

Use a small, fixed subset first, for example four training structures and
two validation structures from different trajectories. Use one process
per run (under Slurm, `srun -n 1`). Set the device to `cpu` for small tests.

```bash
export OMP_NUM_THREADS=1
python -m pytest -q tests/test_nextham*.py
cp examples/nextham_crocl.yaml baseline.yaml
# Adjust paths and filling. Use one warm-up step for a two-update pilot.
python -m examples.nextham_train --config baseline.yaml --device cuda \
    --checkpoint runs/matrix.pt > matrix.log
```

For a second run copy the edited YAML to `frontier.yaml`. Keep the same
seed, training rows, step schedule and top-level `frontier: 8`. Change only
the nested weights, for example to the following exploratory setting.

```yaml
weights: {pp: 0., qq: 0., pq: 0., frontier: 0.0001}
```

```bash
python -m examples.nextham_train --config frontier.yaml --device cuda \
    --checkpoint runs/frontier.pt > frontier.log
python -m examples.nextham_train --config frontier.yaml --device cuda \
    --checkpoint runs/frontier.pt --evaluate
grep '^{' frontier.log > frontier.jsonl
```

The loader prints plain text alongside the JSON events. Compare validation
`mae_mev`, `spacing_mae_mev` and the per-structure `spacing` records at the
same update count. Inspect the raw squared losses, pre-clipping gradient
norms, peak CUDA allocation and wall time. A short pilot checks execution
and scale. Select weights on a development split before any blind test.

The model runs in FP32 with TF32 and AMP disabled. Each update averages
per-structure gradients sequentially, including the actual count in the
last partial group, then clips the global norm to 1 and applies AdamW.
Training metrics average the values seen during the epoch. Validation uses
fixed weights before training, at `validate_every` epochs and at the last
requested epoch. With 1,024 training rows and four structures per update
there are 256 updates per epoch. The supplied two-epoch schedule warms up
for 384 updates and then decays to the floor. Shorter runs can finish
during warm-up. This runner uses the native operators on one device.
It does not reproduce the four-rank scheduling or local fused contractions
of the earlier experiment.

A fresh run refuses an existing checkpoint. Each completed epoch atomically
replaces the last checkpoint, including the optimizer, reference and split.
Use `--stop-after 1` to interrupt at epoch 1 without changing the schedule,
then repeat the original command with `--resume` and no stop limit.
`--evaluate` reads the same checkpoint without updating it. Keep the config
and files fixed. The resume check includes selected paths, sizes and
modification times, radii and supplied moments. It does not hash the large
graph payloads. Keep a distinct checkpoint path for each experiment.

### Checkpoint identity and migration

Format 2 records a separate model semantics ID for periodic exchange and
the [smooth non-scalar normalization](nextham.md#relation-to-upstream).
Identical parameter names and shapes cannot detect this change. Ordinary
loads reject v1, missing or unknown versions and incompatible semantics.
Keep the same execution policy and environment for a restart comparison.

To reuse a trusted v1 example checkpoint, supply the original configuration
and files and a **new** destination. Only this explicit mode accepts v1.

```bash
python -m examples.nextham_train --config baseline.yaml \
    --migrate-v1-from legacy.pt --checkpoint runs/migrated.pt --stop-after 0
```

Migration loads compatible model weights and the reference coefficient,
validates at epoch zero under the new semantics and starts a new AdamW
and schedule. With `--stop-after 0` the new file contains the unchanged
weights and an empty optimizer state. Omit the stop limit to train
immediately, or use `--resume` later on the new file. The origin includes the source path, SHA-256, format, epoch
and destination semantics. A v1 file cannot identify the original forward
rule. Use its original revision for historical comparisons.

## What the spectral terms measure

The default training loss is mean squared error in eV² over active entries
of both spins, including the two directions of every bond. Each structure
has equal weight. The optional terms add their individually weighted mean
squared errors to this value. All use a fixed energy zero shared by both
spins. No energy offsets are fitted to the predictions.

At a single fractional reciprocal coordinate, the code sums all periodic
images with phase exp(+2πi k·R) in active orbital order. It solves the
target generalized eigenproblem in complex128 using the positive-definite
physical S. For each spin, C contains S-orthonormal target eigenvectors.
The error matrix is C† H_pred C − diag(E_target). Gradients flow through
the predicted blocks. Only diagnostics diagonalize predictions.

- `occupied` is the filling across both spins. Set it to `null` and leave
  all weights zero to skip spectral work entirely. With a filling and zero
  weights, spectral work runs only for validation.
- `pp`, `qq` and `pq` adapt the [NextHAM subspace objective](https://github.com/DavidYin94/NextHAM/blob/4397dc4933510d9d568f7a36f7d68e4904be0a6e/train_val.py).
  P includes the lowest `occupied + conduction` target levels jointly.
  Q contains the rest. Each term averages squared complex moduli over
  actual entries in both spin blocks. PQ is counted once.
- `frontier` adds an experimental local projection. A window of M selects
  joint target ranks N−M+1 through N+M, where N is the filling. The term
  averages the squared error within the selected same-spin blocks. This
  reduces dilution by remote states. A state outside this target window
  can still move into the predicted gap.
- The P cutoff and both window boundaries expand through ties within
  `degeneracy_tol` eV. Spin-up counts are inclusive ranges, for example
  `[432,432]` for a unique count. Ties across spins can widen that range.
- For the example, `occupied: 864` and Γ measure level 865 minus level 864
  after independently sorting target and predicted joint spectra. This
  local spacing cannot determine the indirect gap. Verify the filling for
  each material and valence convention.

The target basis is recomputed per structure, avoiding a dataset-sized
cache. A single complex128 two-spin basis at 1,632 orbitals per spin takes
about 81 MiB before eigensolver workspace and autograd. Spectral calculation
cost is independent of attention chunk size. The pilot is intended to
measure that cost and the sensitivity of the spacing to the new terms.
