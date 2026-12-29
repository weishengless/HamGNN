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

## Predict one registered frame with the standard YAML entry point

Copy [nextham_predict.yaml](nextham_predict.yaml) and set the v2 checkpoint,
public `nhg-frame-v1` JSON, private input map and its independent SHA-256
as described under [pinned operation](#choose-the-evidence-level). The
unverified demo above does not supply this registration. Resolve YAML paths
from the working directory and graph and moment paths from the map directory.
Use a separate output directory per checkpoint.

```bash
HamGNN2.0 --config nextham_predict.yaml
# Equivalent from the checkout: python -m hamgnn.main --config nextham_predict.yaml
```

With `setup.GNN_Net: NextHAM` and `setup.stage: predict`,
`build_hamgnn_model(config)` returns the same v2 predictor used by the
standalone CLI. The checkpoint determines the architecture, precision, basis,
periodic exchange and reference coefficient. Generic representation, output
and precision defaults do not override it. For one GPU set `accelerator: gpu`
and `num_gpus: 1` or a single visible index such as `num_gpus: [0]`.
The entry writes `<frame_id>.json` and `<frame_id>.npz` in `prediction.output_dir`
without replacing existing files. The pair contains physical H in the graph
unit and the registered evidence. Pass that directory to the separate scoring
CLI with `--predictions`.

Keep each trusted geometry-only NPZ physically separate from labels and
sealed test data. Loading an object archive decodes its contents. The entry
rejects test requests before looking up inputs, bypasses dataset splits and
Lightning, and never opens the map's label files. Fit, test and Lightning
checkpoint loading/resume are unsupported for this entry. Use the standalone
CLI for multi-frame requests or the separately authorized A14 roster.

## Checkpoint and graph contract

```python
from hamgnn.models.nextham.inference import load_nextham_checkpoint
from hamgnn.models.nextham.prediction_io import write_prediction
from hamgnn.models.nextham.scoring import score_prediction

predictor = load_nextham_checkpoint(checkpoint_path, device="cpu")
h = predictor.predict(graph, signed_moments=initial_moments, frame=frame)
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

## Choose the evidence level

The small demo above exercises the **unverified** path. It checks embedded
tags, graph consistency and the physical layout. A locator or a digest
carried by the input itself cannot establish which magnetic state was
authorized. Pre-R1 predictions without evidence remain unverified. Use
trusted object archives even when digests are pinned. The checks bind files
to an independent registration and do not make unpickling arbitrary files safe.

For **pinned** operation keep a public frame request and a private JSONL
input map separate. Give both programs the same independently obtained
`--input-map-sha256` and `--input-map`. Use `--frame` or `--manifest` with
only the public fields and omit direct path flags. The caller supplies
the map pin from a trusted registration outside the incoming files. Do not
create it afresh from a prediction request. The original bytes, including
line endings, are significant. Duplicate JSON keys are invalid.

Each map row has a unique `frame_id` and binds the following fields.

| Field | Registration |
| --- | --- |
| `dataset_id`, `frame_id`, `frame_sha256` | Data version and frame ID, plus `record_digest(frame_fields(frame))` from `hamgnn.models.nextham.records` |
| `graph`, `moments`, `graph_sha256`, `moments_sha256` | Trusted graph NPZ and numeric initial-moment NPY locators relative to the map and their exact byte digests |
| `labels`, `labels_sha256` | Optional pair for later scoring. Prediction opens neither the label file nor its contents |
| `atom_order_sha256`, `h0_sg_sha256`, `signed_moments_sha256` | Source order, exact reference inputs and signed magnetic state from `input_fingerprints(graph, signed_moments)` |
| `canonical_h0_sg_sha256` | Existing primary-cell digest checked for each arm. Older maps remain usable for replay |
| `periodic_h0_sg_sha256` | Additional output of the same function for graphs with inter-site edges. Include it when registering both arms for wrap-invariant comparisons |
| `external` | Optional list of externally reconstructed predictions with model, seed and checkpoint IDs and `h_sha256 = physical_h_digest(h, unit)` |
| `grant_sha256` | Only for the approved A14 profile. Must equal the separately pinned original roster digest |

Use the two digest helpers in `hamgnn.models.nextham.input_evidence` during
registration on known-good sources. Register stable, unique int64 `atom_ids`
in both graphs. A source-order hash covers the IDs, atomic numbers, positions
and slots. A separate fingerprint covers the independent inputs, topology
and energy unit. The signed vector is bound to atom IDs in sorted ID order.
A consistent permutation needs its corresponding registered graph order and
file digests. Moving just the graph or flipping a magnetic state fails the
assignment check. The verified loader hashes both input files before decoding
the same in-memory bytes. Scoring reads the pinned labels separately.
Predictions carry only digests of this evidence. Keep the private mapping,
original approvals and upstream provenance for audit.

```python
from hamgnn.models.nextham.input_evidence import load_input_map

files = load_input_map(map_path, map_sha256=trusted_map_hash,
                       frames=[frame])[frame["frame_id"]]
packet = files.load_inputs(frame)
h = predictor.predict(packet.graph, signed_moments=packet.moments,
                      frame=frame, inputs=packet)
write_prediction(path, packet.graph, h, frame=frame,
                 provenance=predictor.provenance, inputs=packet)
# In the independent score process, reload files from the same pinned map.
report = score_prediction(path, files.load_labels(frame), frame=frame, occupied=51)
```

For external physical predictions pass `inputs=packet` to
`import_physical_h` as well. The importer checks the registered source and
tensor digest. An external compact cache can contain only one orientation
per image. Expand the verified active slots, create the transpose for each
missing reverse (j,i,−R) and prove the complete directed row order and
inverse indices before import. Never double a zero-image onsite block.
The verified path cannot infer a missing orientation from the shape alone.

### A14 development preflight

Preserve the original anonymous release bytes. Use `--a14-manifest` with
the separately trusted `--a14-sha256` and `--data-version`, a pinned
private map and repeatable `--frame-id` selectors. Do not add fields to
the anonymous rows. The default `--a14-panel impact` requires exactly 40
frames and eight parents. Only an explicit `--a14-panel synthetic` can use
different separately pinned `--a14-frames` and `--a14-parents` counts.
The loader checks every row before opening the map, including unselected
rows, and rejects conflicting provenance or eligibility reasons. It requires
`approved_development`, historical role `development`, split `regression`,
seen exposure and seen label exposure, structural eligibility and no
independent eligibility. The approved profile requires both `eligible_inference`
and `eligible_matrix` throughout the roster. Spectra additionally require
`eligible_spectrum`. Only the internal projection maps `data_version` to
`dataset_id`. Adding a dataset ID to a release cannot authorize it.

The Python entry points are `a14.preflight_a14` for the public check and
`input_evidence.load_a14_inputs` for the checked join. The latter returns
(frame, files) pairs in the requested order. Give it the same pins and
`operation="inference"`, `"matrix"` or `"spectrum"`. For a separately
registered single-row fixture also pass `panel="synthetic", frames=1, parents=1`.
Approval for one
operation does not imply another. The synthetic regression in
`tests/test_nextham_inference_a14.py` requires no private data.

## Identity, physical blocks and safe retry

A general request uses the public fields in the demo, including a stable
anonymous `dataset_id`. A14 has its own admission path above. Give each
frame one unique ID per data version. Identifiers start with an ASCII letter
or digit and otherwise contain only letters, digits, underscores, dots, plus
or minus signs. This development workflow rejects the sealed `test` split.
The CLI accepts one version per invocation. Predictions retain model, seed and
checkpoint identity. The example predictor uses model depth, the configured
seed and a SHA-256 of the actual checkpoint bytes. Embedded frame and
exposure tags must agree before inference, publication and scoring.
On the geometry path, `label_exposure="absent"` can describe a file without
labels. On a scoring graph the tag, when supplied, must equal the frame's
exposure at both load and use. Legacy untagged graphs remain usable.
For matched runs use an explicit `seed_id` such as `B1`. Numeric
`initialization_seed` and `order_seed` values are separate metadata.
The v2 trainer's numeric seed identifier alone cannot define a paired run.
For a native run, freeze an independent mapping from each pairing ID to
the two original (model ID, checkpoint digest, native seed ID, initialization
seed, order seed) tuples, with the corresponding input map pins. Verify
that mapping against the run records before joining by pairing ID in a
separate analysis. Keep the checkpoints, predictions and receipts intact.
`pair_scores` accepts already assigned pairing IDs and rejects numeric seed
IDs. Equal RNG seeds confer no pairing authority.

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
ordered label operands and matches spectra by fractional coordinates.
Pinned scores also carry the signed-moment assignment digest. Aggregation
and pairing reject a different magnetic state at the same geometry, even
when both scores have valid independent pins. A missing
partner, duplicate key or changed filling fails. `mae_delta_ev` is four-layer
minus R2 MAE per group and channel. The same join is available as
`pair_scores(rows)` on the scalar reports.

### Matched inputs for E2/E3

E1 replay and legacy summaries default to `input_check="descriptive_only"`.
Both reducers reject conflicting magnetic assignments or conflicting known
H₀/Sg hashes, even in this mode. For E2/E3 use `--require-matched-inputs`
with an independently pinned input map. Add `--paired` to require both arms
per frame and pairing ID. The single-map CLI checks the same registration
for all predictions of a frame.

For separately scored arms, first authenticate each frozen score file by
its independent pin. Resolve the registration by the intended run and frame,
using the original trusted `load_input_map` or A14 scoring preflight for each
run. For example, with one dataset and `maps_by_run` containing those results,

```python
from hamgnn.models.nextham.scoring import aggregate_scores, pair_scores

def registration_for(row):
    key = (row["model_id"], row["seed_id"], row["checkpoint_id"])
    return maps_by_run[key][row["frame_id"]]

pairs = pair_scores(rows, registration_for=registration_for)
summary = aggregate_scores(rows, registration_for=registration_for)
```

`input_check="registered"` requires the frame, input map pin, signed moments
and canonical reference digest to agree with each arm's independent registration.
Missing evidence fails. Each prediction verifies the digest on the actual
registered graph. The scorer checks the prediction evidence against that map
without reopening geometry. A claim in a score alone cannot enable this mode.
The digest orders atoms by stable ID and directed images by both IDs and
integer translation relative to primary-cell representatives. It binds
elements, active slot order, the H₀ unit and the exact active H₀ and
dimensionless Sg values, including dtype. Padding is ignored. Identical spin
copies of H₀ count once. Use the same units and precision in both registrations.
Ordered label identity and periodic alignment remain separate requirements.
The aggregate checks consistent inputs across observations of the same frame.
Only the paired join checks partner coverage.

#### Comparing periodic registrations

For a translation of site i by integer row wᵢ, add wᵢ − wⱼ to the stored
shift for i → j and recompute the Cartesian shift. Scoring verifies the
integer translation against the authorized label geometry, then checks
R + wⱼ − wᵢ in label order and the exact reverse map. The cell tolerance
remains 1e-6 Bohr with zero relative slack. The Cartesian residual must
stay within 1e-5 Bohr.

Independent FP32 positions near a cell face can pass these checks yet
fall on opposite sides of a primary-cell rounding boundary. For registered
comparisons the additional digest uses integer shifts only. In each connected
component, set the offset of the site with the smallest stable atom ID
to zero and push it onto a last-in, first-out stack. Pop site i and scan
all its outgoing neighbours in increasing stable ID order. For each
unassigned neighbour j, take the lexicographically first image R of
i → j, assign tⱼ = tᵢ − R immediately and push j onto the stack. Keep
that first assignment. Finish scanning i before popping the next site.
Repeat until the stack is empty.

Hash **all** directed images as (IDᵢ, IDⱼ, R + tⱼ − tᵢ), with the same
active blocks, units and slots as before. A wrap adds the same vector to
all images of an ordered pair, preserving their order. The offsets then
change by wᵢ minus the root translation. These changes cancel on every
edge, preserving parallel images, translated self images and cycle shifts.

Prediction recomputes this proof from the registered inputs without reading
labels. Both reducers take it only from the independently pinned map returned
by `registration_for`. Neither reducer reopens the graph or trusts an extra
score field. Existing file, source-order and primary-cell pins remain
mandatory wherever previously required. Unregistered descriptive replay
keeps its original checks.

#### Replaying primary-cell evidence

The FP64 fractional solve can put a coordinate just below an integer even
at an exact face. For the image index alone, check the Cartesian displacement
of moving each candidate component to its nearest integer. Check the full
reconstructed position as well. Both checks use the maximum absolute
component in Bohr. The roundoff allowance is eight times the position
dtype's machine epsilon times the larger of the maximum absolute cell
entry and the site's maximum absolute coordinate. This allows for packing,
a three-term dot product, translation and the solve, with an upper bound of
the existing 1e-5 Bohr alignment limit. Other components keep their ordinary
floor. No positions, values or directed shifts in the source are changed.
The scorer still checks the actual displacement against the label geometry
and requires the exact directed image set and reverse map.

When an independently pinned R2 map differs only because the earlier
uncorrected floor chose another image,
the loader requires the exact stored-order digest and a reproduction of the
old comparison digest. It warns and retains the old pin throughout replay.
An unreproducible pin fails. Maps without the additional proof use the
original primary-cell digest. The two comparison digests are distinct.
To compare a legacy arm with a newly registered inter-site graph, register
both original inputs under the same convention. Keep old maps, predictions
and scores intact.

### Matrix and spectral outputs

Supply the independent label graph with the same registered geometry and
`Hon[N,2,d²]`, `Hoff[E,2,d²]` in its own `reference_unit`, up then down.
The scorer selects the prediction by frame ID and checks the full identity.
Both operands require zero padding. Before projection the importer and
scorer enforce an absolute 3e-6 eV bound on H minus its reverse transpose,
including onsite blocks, with no relative slack. Both operands are averaged
with their reverse transpose in FP64. The score reports maximum defects
in eV under `pre_projection_max_abs_ev` for each operand and region.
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
  `equal_parent_seed` summarizes matrices only. A spectral benchmark would
  require a separate k → frame → window → parent → seed reduction.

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

### Freeze the score independently of the incoming pair

The shared v1 tolerance is exactly 1e-8 eV. A different
`--degeneracy-tol` is valid for local scoring only. Export rejects it before
publishing any pair. At the binary boundary every matrix must be finite
and have maximum absolute Hermiticity defect ≤ 1e-10 with no relative slack.

Every scored sidecar includes the dataset, exposure, positive spectral
eligibility, degeneracy tolerance and the prediction and label digests
from its score. The prediction digest binds its metadata and NPZ, including
the source evidence on a pinned run. The label digest includes ordered
geometry, orbitals, physical H and physical S before the first export.
The SHA-256 of the entire header except `record_sha256`, including
`npz_sha256`, uses UTF-8 JSON with sorted keys, compact separators,
ASCII escaping and no nonfinite values. Both digests appear on the matching
spectrum point in `frames.jsonl`. The low-level synthetic writer can still
produce the legacy format when neither operand digest is available.

Freeze the exact `frames.jsonl` bytes outside the transfer directory.
Select the expected record digest independently using
`score_receipt.select_record_sha256` with the trusted receipt pin, frame,
source, k, filling, basis and both operand digests. The selector rejects
missing and ambiguous matches. Numerical coordinate equality is exact,
so either sign of zero selects the same point. Digest reconstruction uses
the selected point's frozen representation. Never take an expected digest from the
arriving sidecar. Verification against the receipt identifies a specific
export. The separate score field `input_status` describes whether the
upstream input map was pinned.

The following self-contained producer creates an analytic nonorthogonal
example, complex ±k pairs with a periodic self image, and filling ties.
Keep the printed receipt digest with the independently held producer
intents. Only transfer the `incoming` directory as pair data.

```bash
python -m examples.nextham_kpair_fixture --output-dir demo-pairs
```

On a checkout containing the compatible C reader, supply the producer's
receipt pin through `RECEIPT_SHA256`. The B branch has no reader dependency.

```bash
python -m examples.nextham_spectral_diagnostics \
    --kpair demo-pairs/incoming/analytic/k0000.json \
    --score-receipt demo-pairs/frozen/frames.jsonl \
    --receipt-sha256 "$RECEIPT_SHA256" \
    --intent demo-pairs/frozen/analytic-0.json
```

The direct C option `--expected-record-sha256` instead accepts the single
independently selected digest. The legacy two-orbital pair lacks the
extension and can only run as unverified input.

```bash
python -m pytest -q tests/test_nextham_inference*.py tests/test_nextham_scoring*.py
```

### Reproduce the synthetic filling boundary

```bash
python -m examples.nextham_boundary_fixture --output-dir boundary-pairs
```

Both producers emit `frozen/expected.json` keyed by the intent file stem.
The boundary command creates a separate set of 12 Γ pencils. Give a reader
the first printed pin for `frozen/frames.jsonl`, the intent (for example
`frozen/cross-threshold-0.json`) and its `incoming/cross-threshold/k0000.json`.
The score preserves both raw gaps in eV, both occupied up ranges and the
nullable predicted margin evaluated at the reference counts. A common
orthogonal rotation uses the eleventh QR factor of successive 3×3 normal
draws with NumPy seed 110. In the cross-spin controls, S = I₃, N = 1 and
the down levels are (0, 1, 2) eV plus δ. At δ = 9e-9 eV the up range is
[0, 1] and the margin is undefined. At δ = 1.1e-8 eV it is [1, 1] with a
positive margin. The raw count at δ = 1e-8 eV can depend on rounding.

`frozen/classifications.json` keeps the raw result at τ = 1e-8 eV. For
these small synthetic inputs only, it diagnoses sensitivity at τ ± 1e-12 eV.
For each pencil it follows consecutive joint-level spacings through both
sides of the filling, including chains. `after_level` is one-based and
`distance_ev` is spacing minus τ. `affected` lists only decisions that
change between the two brackets. A same-spin tie can make a projector
ambiguous while leaving its spin counts and the margin defined. A tie in
the prediction alone cannot invalidate reference counts. This diagnostic
leaves the solver, file tolerance and historical scores unchanged.

The producer reports cross-solver comparison as `not_checked`. Use the
second printed pin only for the deliberate negative control
`frozen/inconsistent.jsonl` with `unrelated-0.json` and the `unrelated`
pair. Its prediction gap is increased by 0.001 eV. The file identity still
verifies, but an independent solve must reject the scalar even though a
different part of the spectrum contains a threshold tie.

### Export the 15 additional Γ controls

```bash
python -m examples.nextham_r3_fixture --output-dir r3-pairs
```

Use a fresh directory. Capture the two stdout lines labelled
`double_receipt_sha256` and `events_receipt_sha256` outside the incoming
pairs. Each of `double/` and `events/` contains its own `frozen/frames.jsonl`,
producer intents, `frozen/expected.json` and `incoming/<frame>/k0000.json`
with a sibling NPZ. Supply the pin for that cohort and the corresponding
intent to the independent reader. The digest-only route verifies identity.
A scalar comparison requires a second solve and the frozen score.

* `doublelink1` through `doublelink10` use ten successive QR rotations from
  seed 110. At N = 2 the central 2e-9 eV spacing has two neighbours at
  τ = 1e-8 eV. Their computed order may differ across solvers. Inspect
  `double/frozen/classifications.json` for each adjacent spacing, its
  signed distance to τ, the raw up ranges, the nullable margin and both
  endpoints of the τ ± 1e-12 eV bracket. These are producer diagnostics.
  No link is adjusted and no field is added to a v1 sidecar.
* `unit0` and `unit1` use unit-diagonal overlaps with off-diagonals ±0.25.
  The analytic projected separation is zero and occupied leakage is
  0.5 states at N = 2. Scalar agreement alone cannot verify the projectors.
* `d5angle0`, `d5angle5` and `d5angle25` use the same nonorthogonal
  two-orbital pencils under three rotations. The joint filling is N = 1
  and the direct gap is 2 + 1e-8 eV. The independent reader tests the
  hybrid operators separately.
