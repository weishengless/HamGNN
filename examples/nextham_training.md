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
during warm-up. This runner defaults to the native operators on one device.
See [execution policies](#compare-execution-policies) for optional grouped
operations. The earlier four-rank scheduling remains outside this example.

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
squared errors to this value. The matrix and projection losses preserve
the absolute energy reference. Only the new edge loss removes one common
shift across both spins.

At a fractional reciprocal coordinate the code sums all periodic images
with phase exp(+2πi k·R) in active orbital order. The runner assembles
the target and prediction together with a shared positive-definite
physical S. It uses float64 at exactly Γ and complex128 elsewhere. The
standalone `assemble_k` API still returns complex128. For projections,
C contains S-orthonormal target eigenvectors per spin. The error matrix
is C† H_pred C − diag(E_target). Gradients flow through the prediction.
Training solves the predicted spectrum only when `weights.edges` is
positive. Without projections the solver skips target eigenvectors.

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
- `edges` compares ranked energies in both spin channels. It targets the
  last occupied and first unoccupied levels of each spin using the
  **target** spin counts. See the example below.
- The P cutoff and both window boundaries expand through ties within
  `degeneracy_tol` eV. Spin-up counts are inclusive ranges, for example
  `[432,432]` for a unique count. Ties across spins can widen that range.
- For the example, `occupied: 864` and Γ measure level 865 minus level 864
  after independently sorting target and predicted joint spectra. This
  local spacing cannot determine the indirect gap. Verify the filling for
  each material and valence convention.

## Detect spin crossings at the filling

Take the lowest N target levels over both spins. If this includes 432
up and 432 down, compare ranks 432 and 433 of each spin in the complete
target and predicted spectra. An empty or full spin contributes the
single available edge. Let e be the vector of predicted minus target
edge energies in eV. The new loss is `mean((e - mean(e))**2)`. Subtracting
a single mean keeps the relative shift between spins observable. The
default weight is zero. This extension is experimental.

For example, if the target has one up level at −1 eV and one down level
at +1 eV and the predicted spins are swapped, both sorted spacings are
2 eV at filling one. The signed margin is −2 eV and the edge loss is
4 eV². Read these JSON fields together.

| Field | Interpretation |
| --- | --- |
| `prediction_mev` | Adjacent spacing after independently sorting the joint prediction. Always nonnegative. |
| `margin_mev` | Lowest predicted empty level minus highest predicted filled level at **target** spin counts. A negative value means those sectors overlap. |
| `edge_rmse_mev` | RMS centered edge error for one structure, including when the training weight is zero. |
| `spin_mismatch_fraction` | Validation fraction with disjoint target and predicted spin-up count ranges. Overlapping ranges may include ties. |

If a tied target permits multiple spin counts, the margin and edge RMSE
are null. A nonzero edge weight raises an error for that structure.
In the predicted spectrum, consecutive same-spin levels within
`degeneracy_tol` share the gradient equally. This symmetric choice at
exact ties is a gradient approximation for near ties. The forward loss
always uses the actual ranked energies. This objective cannot guarantee
the correct band character or an indirect gap. In the
[nonorthogonal dimer regression](../tests/test_nextham_generalized_edges.py),
exchanging two distant states leaves the spectrum, edge loss and frontier
window unchanged but removes an entire state from the occupied subspace.
A positive edge loss may also have a zero surrogate gradient at a tie.

## Compare runs starting from one checkpoint

Keep the original `matrix.yaml` and checkpoint from the matrix pilot.
Copy the YAML to `edges.yaml` and change only the mapping below. The
example weight is a scale probe. Use fresh output paths.

```yaml
weights: {pp: 0., qq: 0., pq: 0., frontier: 0., edges: 0.0001}
```

```bash
for name in matrix edges; do
    time python -m examples.nextham_train --device cuda --config "$name.yaml" \
        --init-from matrix.pt --checkpoint "runs/$name-next.pt" \
        --profile --no-jit-opt > "$name-next.log"
done
```

`--init-from` loads the model and reference coefficient, resets AdamW,
and restarts the epoch counter, shuffle and learning-rate schedule. The
source must use the current format and model semantics. Its metadata
must match except for valid loss weights. The new checkpoint
records its origin. `--resume` restores the optimizer and requires the
entire original configuration. To evaluate a current-format stage 3
checkpoint use its unmodified YAML, including the exact weights mapping.
Adding even a zero weight changes that mapping. Migrate a v1 source in
a separate run with its original weights before changing the objective.

`--profile` synchronizes the selected CUDA device at stage boundaries.
The `timing` record reports cumulative seconds and call counts. Compare
`setup.*`, the first evaluation (`initial.*`), `train.*` and later
`validation.*` separately. The first backward can include compilation.
Stage totals exclude process startup, imports and some logging overhead.
Use wall time as well. `--no-jit-opt` disables TorchScript runtime
optimization for this invocation. Keep both flags identical within a
comparison and measure their cost before using them for longer runs.

## Sample training k points

The optional list below adapts [NextHAM's one-point sampling](https://github.com/DavidYin94/NextHAM/blob/4397dc4933510d9d568f7a36f7d68e4904be0a6e/train_val.py#L270-L282).
Start a fresh run when changing the list.

```yaml
kpoint: [0., 0., 0.]
train_kpoints: [[0., 0., 0.], [0.25, 0., 0.], [0., 0.25, 0.]]
```

Python callers can use lists or tuples for each coordinate triple.
The trainer validates all three numbers before storing the triples as
lists in the checkpoint and YAML. The training mesh remains an ordered
list. Omitting it keeps the original fixed-point schema.

Each spectral training visit draws one entry uniformly with replacement.
Only the selected point is assembled. The epoch seed and shuffled visit
order reproduce the draws on restart. The `sample` event pairs dataset
indices with zero-based list indices. Omit the list to keep training
and validation at `kpoint`. Validation always uses `kpoint`, so changing
the training list cannot turn this single-point diagnostic into a
Brillouin-zone average. Verify the filling and the spin-count convention
at every chosen point. These coordinates are illustrative.

## Compare execution policies

Use the benchmark to check one training structure before a longer run.
Run from the same working directory as the pilot, with a trusted checkpoint
and the matching inputs. Metadata follows the `--init-from` rules above.

```bash
python -m examples.nextham_benchmark --device cuda \
    --config edges.yaml --checkpoint matrix.pt \
    --grouped --orbital-maps --chunk-size 1024 --repeats 3 --alignment
```

Both the benchmark and `examples.nextham_train` accept these optional flags.
With no flags the trainer uses the original operators and YAML chunk size.
The benchmark runs the requested candidate and refuses timing unless the
effective execution differs from native. It counts attention rows including
onsite loops. For example, 256 and 1024 each give one replayed chunk for
seven rows. Retaining activations alone has no effect without chunking.

| Flag | Effect |
| --- | --- |
| `--grouped` | Group the attention tensor product and per-head projections by irrep, using the existing weights. |
| `--orbital-maps` | Apply precomputed transforms for OpenMX H and W blocks and scalar J indices. |
| `--chunk-size N` | Override the number of attention rows per chunk. Larger chunks can increase peak memory. Attention normalization still spans the full neighborhood. |
| `--retain-activations` | Skip backward recomputation for chunked attention. This can cost substantial memory. Measure the default first. |

**FP32 restriction.** In the four-layer [strained iodine test](../tests/test_nextham_iodine.py)
grouping, changing the attention partition and using orbital maps can
each exceed the limits below. Even at fixed geometry a change in the
initial moment can make a maps-only AdamW step fail while H, loss and
gradient differences pass. The exact errors depend on the device and
numerical libraries.

The FP32 trainer treats `--grouped`, `--orbital-maps` and a change to
the configured chunk size as benchmark-only. Any such request selects
the complete native policy (original readout and attention, YAML chunk
size, replay when chunked). This applies to fresh
runs, resume, initialization, migration and evaluation before the first
forward. The setup event and checkpoint record the actual execution flags
and, on fallback, the requested policy and reason. To choose a different
native chunk size for a new experiment set it in the model configuration
and establish a new baseline. Check memory before doing so.

The raw `configure_execution` hook remains available for controlled
numerical comparisons. A passing benchmark applies only to that graph,
model state, device, precision and policy. It cannot authorize grouping
or orbital maps on a different graph or after another optimizer step.

These options leave the YAML, parameter keys and optimizer layout unchanged.
The trainer records the execution choices in the checkpoint for reference.
Pass the flags again to use them on resume, evaluation or initialization.
To isolate the effect of grouping and maps, omit the chunk override.

The benchmark defaults to the first training index. Use `--index` for
another dataset index in `train_idx`. Both paths use the same prepared
graph, fixed `kpoint` (even with `train_kpoints`) and model weights with
TorchScript runtime optimization disabled. Each warm-up takes one fresh
AdamW step at the initial scheduled learning rate, clips the gradient
norm to 1 and restores the original parameters. No checkpoint is written.
A finite positive native loss, a nonzero finite gradient and a finite
nonzero native parameter update are required. The pre-clipping norm
alone cannot detect an AdamW step rounded to zero. The `parity` event
reports the native update norm and must pass all four checks before
timing proceeds.

| Error | Limit |
| --- | --- |
| Maximum absolute Hamiltonian difference | 5e-5 Ha |
| Absolute loss difference divided by native loss | 1e-4 |
| Relative L2 gradient difference before clipping, globally and for each of encoder, attention, trace and head | 1e-3 |
| L2 difference between updates divided by the native update norm | 5e-3 |

Timing requires at least three paired repetitions. With one or two,
the benchmark checks parity and skips timing. A requested `--alignment`
pass still runs on the candidate if parity passes. A failed comparison
blocks both timing and alignment. Each timed repetition measures both
policies and alternates which runs first.
`native` and `candidate` report synchronized forward, objective, backward
and clipping times, excluding setup, data loading, policy switches and
optimizer updates. `peak_cuda_mib` is the maximum allocated CUDA memory
during those steps, including resident tensors. `native_over_candidate`
above 1 means a shorter candidate median on this structure.

With nonzero spectral weights, `--alignment` adds an untimed candidate
pass. It reports the ratio of the weighted spectral gradient norm to the
matrix gradient norm and their cosine before clipping. A zero denominator
gives `null`. These are local diagnostics at the starting weights. Check
validation spin counts and signed margins separately over training.

## Calibrate a fixed edge weight and run matched training

Use `examples.nextham_pilot` to test whether a stronger edge signal helps
the spin occupations over several updates. Start with the **original
matrix-only YAML and its checkpoint** in their original working directory.
Both must pass the trainer's full metadata check, including schedule,
weights, split, source signature and basis. Set `occupied` in the source
experiment and use a single fixed `kpoint`. No reference is refitted.

```bash
set -euo pipefail
export OMP_NUM_THREADS=1
out=$(mktemp -d ./paired.XXXXXX)
echo "$out"
python -m examples.nextham_pilot --device cuda \
    --config matrix.yaml --checkpoint matrix.pt --output-dir "$out/runs" \
    --epochs 6 --lr 1e-4 --target-ratio 0.05 --max-weight 0.003 | tee "$out/pilot.log"
```

The pilot takes one process and requires a new output directory. It uses
the same execution options for both arms and disables TorchScript runtime
optimization. With four training structures and `structures_per_step: 4`,
six epochs give six updates per arm. Larger splits cost more. The same
[FP32 restrictions](#compare-execution-policies) apply before calibration.
Even a request for just `--orbital-maps` in FP32 selects the native
readout and attention before the first calibration batch. Calibration
and both arms use that policy throughout. The pilot event and both
checkpoints record the requested flags, actual policy and fallback reason.

### How calibration works

Before validation or any optimizer step, the pilot visits the first
shuffled **training** batch in the trainer's actual order. For each
structure it computes separate unclipped gradients of the matrix MSE
and the unweighted centered edge MSE. It accumulates the two vectors
in FP64 on CPU and releases the graph before loading the next structure.
Only the mean vectors enter the calibration, so gradients from different
structures can cancel.

Let M and E be their respective L2 norms. The fixed edge coefficient is
`min(max_weight, target_ratio * M / E)`. The `calibration` record reports
both norms, the cosine between the means, the training indices, the chosen
weight, whether the cap applied and the achieved ratio `weight * E / M`.
The 5% target and 0.003 cap above are exploratory settings. This ratio
applies only before clipping at the starting weights. AdamW rescaling and
subsequent updates can change the influence of the two losses. A zero mean
gradient or ambiguous training filling cannot define this experiment.

### Reading the results

Each arm reloads the original weights and starts fresh AdamW with the
same constant learning rate, clipping, weight decay and shuffled batches.
Only `weights.edges` differs. The matrix arm runs first. The second arm
emits `paired` records for epoch zero and every completed epoch. Check
initial agreement, then compare the same epochs. `delta` is edges minus
matrix. Negative deltas indicate lower errors than the control.
Each `update` includes the arm and pre-clipping gradient norm.

| Field | Meaning |
| --- | --- |
| `mae_mev` | Mean validation matrix MAE across structures. |
| `up_count_mae` | Mean minimum distance in states between the two allowed spin-up count ranges. Overlap gives zero. |
| `spin_mismatch_fraction` | Fraction of structures with disjoint ranges. |
| `margin_mae_mev` | Mean absolute error between the signed predicted margin at target spin counts and the target spacing. Only unique target counts enter. |
| `margin_structures` | Number of structures contributing to the margin error. With zero contributors the error and delta are null. |
| `spacing_mae_mev` | Mean absolute error of the independently sorted joint spacing. |
| `by_index` | Target counts and spacing, each arm's predicted counts, spacing, signed margin and centered edge RMSE. |

Both arms use common, unweighted validation diagnostics. A tied target
with ambiguous spin counts retains its count range and spacing, with null
margin and edge RMSE. The standard trainer with positive `weights.edges`
requires unambiguous targets wherever it evaluates the weighted objective.
Keep this in mind when re-evaluating such splits.

Python callers can supply `model.irreps_hidden` as an ordered sequence
of e3nn terms. The checkpoint and YAML both use lists of
`[multiplicity, irrep]` pairs, for example `[[32, "0e"], [24, "1o"]]`.
When reading older checkpoints the trainer accepts equivalent tuple
pairs. It preserves term order, multiplicity, degree and parity, including
repeated or zero-multiplicity terms. String configurations retain their
original spelling. No other model fields are normalized.

The output directory contains `matrix.yaml`, `edges.yaml`, `matrix.pt`
and `edges.pt`. Checkpoints use the trainer's format and save the latest
completed epoch, optimizer, source and calibration. Keep the working
directory unchanged and pass the execution flags again for evaluation.
For example, run the following for an unambiguous development split.

```bash
python -m examples.nextham_train --device cuda --evaluate --no-jit-opt \
    --config "$out/runs/edges.yaml" --checkpoint "$out/runs/edges.pt"
```

To finish an interrupted **single arm** use its saved YAML and checkpoint
with `examples.nextham_train --resume --no-jit-opt` and the same execution
flags. This preserves its source, calibration and fixed coefficient while
advancing the epoch and AdamW state. It does not regenerate paired reports.
The ordinary trainer's rules for ambiguous validation labels still apply.
Starting a different experiment with `--init-from` or `--migrate-v1-from`
does not transfer the source calibration.
