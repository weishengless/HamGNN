# Standalone collinear OpenMX inference and scoring

Use a trusted [example trainer](nextham_training.md) v2 checkpoint for new
structures. Prediction needs geometry, independent H₀ and Sg, and signed **initial**
moments. Scoring is a separate process that only sees finished physical predictions
and labelled structures. Both programs operate on one structure at a time.

## Reproduce a small CPU run

Run these blocks in one Bash session in the checkout, using the HamGNN environment.
The example creates a temporary directory, runs a single synthetic update with
a fitted reference and scores the validation graph. The two-layer transformer
here is a test fixture. The convolutional HamGNN R2 enters through the physical
block importer below.

```bash
set -euo pipefail
umask 077
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CASE_DIR="$(mktemp -d)"
python - <<'PY'
import json, os
from pathlib import Path
import numpy as np
import yaml
from examples.nextham_smoke import synthetic_graph

root = Path(os.environ["CASE_DIR"])
old = root / "synthetic-training"
old.mkdir()
v = synthetic_graph()
v.Son, v.Soff = 1.1 * v.Sgon, .8 * v.Sgoff
t = v.clone()
t.Hon[:, 0] += .01 * t.Sgon
np.savez(old / "graphs.npz", graph={0: t, 1: v})
np.savez(old / "split.npz", train_idx=[0], val_idx=[1])
np.save(old / "radii.npy", [8., 8.])
np.save(old / "initial.npy", [.61, -.34])
cfg = dict(npz=str(old / "graphs.npz"), split=str(old / "split.npz"),
           radii=str(old / "radii.npy"), moments=str(old / "initial.npy"),
           cutoff=16., width=1., saturation=1.25, seed=209, coefficient_ev=None,
           model=dict(num_layers=2, num_heads=1, lmax=1, num_radial=4, radial_hidden=4,
                      trace_hidden=8, trace_dim=4, edge_chunk_size=4))
(old / "input.yaml").write_text(yaml.safe_dump(cfg), encoding="utf-8")
g = v.clone()
for key in ("Hon", "Hoff", "Son", "Soff", "spin_length", "spin_vec"):
    del g[key]
np.savez(root / "geometry.npz", graph={0: g})
np.save(root / "initial.npy", [.61, -.34])
for key in ("Hon0", "Hoff0", "Sgon", "Sgoff", "h0_independent", "spin_length", "spin_vec"):
    del v[key]
np.savez(root / "labels.npz", graph={0: v})
frame = dict(schema="nhg-frame-v1", dataset_id="demo-v1", panel="synthetic",
             parent_id="p0", frame_id="f0", split="val", exposure="seen",
             eligible_matrix=True, eligible_spectrum=True, reason_codes=[])
(root / "frame.json").write_text(json.dumps(frame), encoding="utf-8")
for name, files in (("predict", dict(graph="geometry.npz", moments="initial.npy")),
                    ("score", dict(labels="labels.npz"))):
    (root / (name + ".jsonl")).write_text(json.dumps(dict(frame, **files)) + "\n",
                                        encoding="utf-8")
PY
python -m examples.nextham_train --device cpu --no-jit-opt \
    --config "$CASE_DIR/synthetic-training/input.yaml" --checkpoint "$CASE_DIR/model.pt"
# Only move the newly generated, disposable synthetic inputs.
mv "$CASE_DIR/synthetic-training" "$CASE_DIR/offline"
python -m examples.nextham_predict --checkpoint "$CASE_DIR/model.pt" --no-jit-opt \
    --frame "$CASE_DIR/frame.json" --graph "$CASE_DIR/geometry.npz" \
    --moments "$CASE_DIR/initial.npy" --output-dir "$CASE_DIR/pred"
python -m examples.nextham_score --predictions "$CASE_DIR/pred" \
    --frame "$CASE_DIR/frame.json" --labels "$CASE_DIR/labels.npz" \
    --occupied 51 --kpoint 0 0 0 --kpoint .125 0 0 --strict-spectrum \
    --export-frame f0 --output-dir "$CASE_DIR/scored"
```

Use the JSONL variant for trajectories. Each nonblank UTF-8 line carries the
same public frame fields, plus private file locators relative to that manifest.
The first pass checks the small records for duplicate IDs before opening any NPZ.
Only the current graph and its calculation need to fit in memory.

```bash
python -m examples.nextham_predict --checkpoint "$CASE_DIR/model.pt" --no-jit-opt \
    --manifest "$CASE_DIR/predict.jsonl" --output-dir "$CASE_DIR/batch"
python -m examples.nextham_score --predictions "$CASE_DIR/batch" \
    --manifest "$CASE_DIR/score.jsonl" --occupied 51 --kpoint 0 0 0 \
    --output-dir "$CASE_DIR/batch-scored"
python - <<'PY'
import json, os
from pathlib import Path
from hamgnn.models.nextham.prediction_io import read_prediction
import torch

root = Path(os.environ["CASE_DIR"])
a, b = [read_prediction(root / name / "f0.json") for name in ("pred", "batch")]
assert torch.equal(a.h, b.h)
report = json.loads((root / "scored/frames.jsonl").read_text())
print(report["matrix"]["all"]["both"], report["spectrum"])
PY
```

For CUDA use `--device cuda` on the predictor within a GPU allocation. Keep the
same device and JIT setting for comparisons. The independent scorer runs on CPU.

## Checkpoint and graph contract

```python
from hamgnn.models.nextham.inference import load_nextham_checkpoint
from hamgnn.models.nextham.prediction_io import write_prediction
from hamgnn.models.nextham.scoring import score_prediction

predictor = load_nextham_checkpoint(checkpoint_path, device="cpu")
h = predictor.predict(graph, signed_moments=initial_moments)
write_prediction(path, graph, h, frame=frame, provenance=predictor.provenance)
report = score_prediction(path, labels, frame=frame, source=predictor.provenance,
                          occupied=51, kpoints=[[0., 0., 0.]])
```

* Use a trusted example checkpoint with periodic collinear v2 semantics.
  Restricted CPU deserialization reads the container, including any optimizer
  tensors inside. It never constructs or restores an optimizer, follows file
  paths in the configuration, constructs training data or calls `fit`. The
  prediction process retains only forward inputs and weights. Fixed c must
  agree with the configuration. A fitted c must already be finite and ready.
  Keep the original metadata intact. V1 needs the trainer's explicit migration.
  Bare weights, historical cluster checkpoints, SOC and unknown forward
  semantics are unsupported. The original resume checks still apply to training.
* Use a PyG `Data` object or a **trusted**, single-structure OpenMX NPZ readable
  by `NPZGraphDataset`. Its object loader unpickles the whole archive, including
  any labels present. For complete file-level separation pack geometry-only
  archives. The forward whitelist excludes physical H, physical S, SCF moments,
  spin labels, Fermi levels and target spectra even if present.
* Supply int64 `z[N]`, real `pos[N,3]`, row-vector `cell[3,3]` or `cell[1,3,3]`,
  int64 `edge_index[2,E]` and `inv_edge_idx[E]`, integer `cell_shift[E,3]`,
  and real `nbr_shift[E,3] = cell_shift @ cell`. All lengths are in Bohr.
  Provide a complete single directed PAO graph with one reverse per image.
  Zero-image self edges duplicate onsite blocks and are invalid. Translated
  self images are ordinary bonds. A cell may be omitted only for zero shifts.
* `reference_orbitals[N,d]` is a boolean mask in padded OpenMX order. The first
  graph supplies d, even if the last slots are empty. The stored orbital map
  and full model state must match that width before forwarding. Later graphs
  can have different atom counts and subsets of the saved elements. Unknown
  elements and changed slots fail. Radii are expanded by Z.
* Require explicit `reference_unit` of `eV` or `Hartree` and a true
  `h0_independent` from a verified geometry export. Never infer independence
  from the array name. Validate upstream receipts separately. Use independent
  `Hon0[N,d²]`, `Hoff0[E,d²]`, dimensionless `Sgon[N,d²]`, `Sgoff[E,d²]`.
  A singleton channel is allowed. Duplicated H₀ spin channels must agree.
  Provide signed initial moments in graph order as a real vector of length N
  (numeric `.npy` for the CLI). No fallback reads SCF spins.
* The forward uses the saved radial and saturation scales, native attention
  chunks and readout, periodic exchange and the existing Hermitian projection.
  TraceGrad still differentiates its internal potential under `no_grad`.
  No grouped kernels, orbital maps, chunk override, AMP or TF32 are enabled.
  Model construction preserves the stored floating precision. Use a single
  inference process per device. PyTorch precision settings are restored on
  exit but can affect concurrent threads during the call.

## Identity, physical blocks and safe retry

A frame uses the fields shown in the demo. Add a stable anonymous `dataset_id`
to the public `nhg-frame-v1` fields before joining private locators. Give each
frame one unique ID per data version. Identifiers start with an ASCII letter
or digit and otherwise contain only letters, digits, underscores, dots, plus
or minus signs. This development workflow rejects the sealed `test` split.
The CLI accepts one version per invocation. Predictions retain model, seed and
checkpoint identity. The example predictor uses model depth, the configured
seed and a SHA-256 of the actual checkpoint bytes.

A `nhg-prediction-v1` record consists of `<frame_id>.json` and a sibling NPZ.
The NPZ contains the geometry fields, boolean `mask[N+E,d²]`, optional stable
int64 `atom_ids[N]` and the **physical** real `H[N+E,2,d²]`. Rows are atoms
then directed edges. Spins are up then down. Flattened blocks use row-major
order with zero padding. H is in the recorded energy unit. The reference
f(H₀ + c Sg) has already been added exactly once. The JSON carries geometry,
basis and payload digests. The reader checks the record and NPZ digests before
loading numeric arrays with `allow_pickle=False`. Digests check consistency.
They do not establish the provenance of an untrusted input.

Use the same interface for a separately reconstructed R2 Hamiltonian, after
checking the source's units, checkpoint and directed-row mapping.

```python
from hamgnn.models.nextham.prediction_io import import_physical_h

source = dict(model_id="r2", seed_id="B1", checkpoint_id=checkpoint_digest)
import_physical_h(path, graph, h_physical, frame=frame, source=source,
                  unit="Hartree", spin_order=["up", "down"],
                  layout="onsite_then_directed", quantity="physical_H")
```

The importer validates the declared conventions, masks, finiteness and symmetry.
The caller must independently establish that an external tensor has already been
reconstructed. Do not add a reference, fit a shift or apply a second taper.
A v2 pilot with a numeric seed and an older B1 experiment are different runs.

Use new output directories and a filesystem with same-directory hard links.
Complete the binary file first, then publish the verified JSON as the commit
marker. A crash can leave an unpaired NPZ. It cannot be scored. An existing
name always fails closed. For a retry use a new directory and the original
manifest or just the unfinished frame IDs. The predictor writes
`.complete.json` only after all frames succeed. Individual committed pairs
remain usable after interruption.

## Reading scores

Use `--paired` with repeated `--predictions` for historical R2 and four-layer
comparisons. The optional `pairs.jsonl` joins by data version, panel, split,
exposure, parent, frame and seed. It retains both checkpoint IDs, checks the
ordered label operands and matches spectra by fractional coordinates. A missing
partner, duplicate key or changed filling fails. `mae_delta_ev` is four-layer
minus R2 MAE per group and channel. The same join is available as
`pair_scores(rows)` on the scalar reports.

Supply the independent label graph with the same registered geometry and
`Hon[N,2,d²]`, `Hoff[E,2,d²]` in its own `reference_unit`, up then down.
The scorer selects the prediction by frame ID and checks the full identity.
Use repeated `--predictions` directories for more models or seeds. Each directory
represents one source. The default requires stable atom order. To permit atom
permutations provide the same unique `atom_ids` on both sides. A position change
must be an integer translation in the same cell (residual ≤ 1e-5 Bohr).
For predicted atom wraps t the label key is (i, j, R + tⱼ − tᵢ), after remapping
the atom IDs. Missing, duplicated or contradictory images fail. The scorer does
not infer crystallographic basis changes or nearest-neighbour permutations.

`frames.jsonl` gives one report per frame and prediction. The following
statistics measure whether the physical matrix entries themselves agree
without shifting the energy zero. For a signed error e = prediction − label
in eV, each active entry contributes once per spin, onsite atom or directed
image. The mask excludes padded slots. With n entries, the signed mean is
Σe/n, MAE is Σ|e|/n and RMSE is √(Σe²/n). Each group records the sums, n,
the maximum absolute error and the linearly interpolated 95th percentile of
|e|. Empty groups have zero count and null estimates.

* `all`, `onsite`, `near` and `far` each report `both`, `up`, `down`, `C`
  and `D`. Use the full image displacement times the repository's `au2ang`.
  Near means strictly below 4 Å. The threshold is a reporting convention.
  C = (H↑ + H↓)/2 and D = (H↑ − H↓)/2 count one scalar per orbital pair.
  Full splitting is 2D. In the line fixture the only errors are +2 and −1 eV
  on a 3 Å pair in both directions. The pooled MAE is 6/16 eV, the near D
  error is 1.5 eV and the 4 Å and 7 Å rows have zero error.
* `summary.json` separates version, panel, split, exposure and model.
  `pooled` divides additive totals by total entries. `equal_frame` averages
  each frame statistic over contributing frame/seed observations.
  `equal_parent_seed` first averages frames per parent within each seed,
  then parents per seed, then seeds equally. Empty groups do not vote.
  The last two average per-frame RMSEs and per-frame tail statistics.
  The pooled maximum is exact. No pooled quantile is inferred from frame quantiles.

Pass `--occupied` explicitly for spectra, with repeatable fractional `--kpoint`
(default Γ). Physical `Son[N,d²]` and `Soff[E,d²]` are dimensionless. Sg cannot
replace them. The scorer converts both H operands to eV once and calls
`assemble_pair`, `SubspaceReference` and `band_edges`. Missing physical S or
an ineligible spectral row gives an unavailable status. `--strict-spectrum`
or a requested export makes this a failure. Invalid overlap data fail validation.

The joint spacing at filling q is level q+1 minus level q in the sorted
two-spin spectrum of each matrix. Both allowed up-count ranges are reported.
The signed margin uses the predicted lowest empty minus highest occupied
energy **at reference spin counts**. A negative value signals a crossing.
Edge RMSE subtracts the common mean of the available spin-edge errors before
taking their root mean square. A reference tie with ambiguous counts leaves
both quantities null. Consecutive levels within the trainer's default
1e-8 eV tolerance are grouped. A local spacing alone cannot establish an
indirect gap, state identity or model accuracy on independent data.

`--export-frame ID` writes selected `nhg-kpair-v1` files under the relative
`kpair_directory` in the frame record. Each UTF-8 JSON identifies the frame,
source, fractional k, joint filling, active basis and binary SHA-256. Check
the digest before loading. The NPZ holds only `H_ref` and `H_pred` [2,D,D]
in eV and physical `S` [D,D], float64 at Γ and complex128 elsewhere, phase
exp(+2πi k·R). The basis fingerprint uses atomic numbers and masks in label
order. Enumerate atoms first, then ascending active OpenMX slots. No full
spectral arrays are written by default.

```bash
python -m pytest -q tests/test_nextham_inference*.py tests/test_nextham_scoring*.py
```
