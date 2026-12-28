# Offline spectral diagnostics for collinear OpenMX matrices

Check whether states outside a target frontier can enter the occupied
subspace. This is an offline, **label-dependent** analysis of a single
fractional k point. It never updates a model. A local separation does not
establish an indirect band gap or the correctness of the occupied states.

## Run a counterexample

From the repository root in the HamGNN environment, run

```bash
python -m examples.nextham_spectral_diagnostics --case minus --output minus.json
python -m examples.nextham_spectral_diagnostics --case plus
python -m examples.nextham_spectral_diagnostics --case high
python -m examples.nextham_spectral_diagnostics --case fixture
python -m pytest -q tests/test_nextham_spectral_diagnostics*.py \
    tests/test_nextham_intrusion.py tests/test_nextham_generalized_edges.py
```

The default is CPU. Use `--device cuda` on an allocated GPU. A report goes
to stdout unless a new output file is requested. Its `diagnostics` object
contains compact measurements, without eigenvectors or full matrices.

The ten-orbital example uses an overlap dimer with eigenvalues 1.999 and
0.001. An up-spin perturbation of ±0.0101 eV along the weak direction
moves the corresponding generalized level by ±10.1 eV. Both signs have
0.714177849 meV RMS over all 200 PAO entries, QQ MSE 2.0402 eV² over
50 same-spin entries, and zero PP, PQ and 8+8 MSE up to roundoff. The
eight-state window on each side excludes the affected reference level.

| Case | Joint spacing g (eV) | Signed margin m (eV) | b−a (eV) | Occupied up | Leakage (states) |
|---|---:|---:|---:|---:|---:|
| `plus` | 1 | 1 | 1 | 5 | 0 |
| `minus` | 0.1 | 0.1 | −0.1 | 5 | 1 |
| `high`, same negative perturbation along the strong direction | 1 | 1 | 1 | 5 | 0 |
| `fixture`, identical two-orbital pair | 2 | 2 | 2 | 1 | 0 |

For `minus` an empty up state at 10 eV moves to −0.1 eV and displaces the
state at 0. The up count stays correct. The narrow separation stays at
+1 eV. Even a positive signed margin can therefore hide a state exchange.

## Verified spectral intake

Use the digest of the **intended** spectrum point from an independently
frozen B score. A digest copied from an incoming header cannot detect
substitution by another complete, valid sample. No B import is required.

```bash
python -m examples.nextham_spectral_diagnostics --kpair sample.json \
    --expected-record-sha256 "$EXPECTED_RECORD_SHA256"
```

Alternatively, let C select the matching point from a pinned `frames.jsonl`.
Keep the score, its trusted file digest and the intended identity separate
from the incoming files.

```bash
python -m examples.nextham_spectral_diagnostics --kpair sample.json \
    --score-receipt frozen/frames.jsonl --receipt-sha256 "$SCORES_SHA256" \
    --intent frozen/intent.json
```

The intent JSON contains `dataset_id`, `panel`, `split`, `exposure`, `parent_id`,
`frame_id`, `seed_id`, `model_id`, `checkpoint_id`, `k_frac`, `occupied`,
`basis_id`, `prediction_sha256`, `label_sha256`, `eligible_spectrum=true`
and `degeneracy_tol_ev=1e-8`. Use the paired seed designation such as
`B1`, never an initialization or order seed in its place. Construct the
intent from the authorized request and independently checked operands.
Do not include NPZ or record digests in the intent. The reader requires
one score row for the sample, one point for k, an eligible successful
spectrum, and agreement on all identity fields, filling, basis, operands
and tolerance. Missing or duplicate matches fail. The JSON marker supplied
to the reader selects its sibling NPZ. Row order and file locators in
the score do not select the payload.

```python
import os
from hamgnn.models.nextham.spectral_diagnostics import (
    SpectralReference, diagnose_kpair, load_kpair, load_scored_kpair,
)

if "EXPECTED_RECORD_SHA256" in os.environ:
    pair = load_kpair("sample.json", expected_record_sha256=os.environ["EXPECTED_RECORD_SHA256"])
else:
    pair = load_scored_kpair("sample.json", receipt="frozen/frames.jsonl",
                             receipt_sha256=os.environ["SCORES_SHA256"], intent="frozen/intent.json")
assert pair.verified
meta, target, predicted, overlap = pair
result = diagnose_kpair(pair)
comparison = result["score_comparison"]
if comparison["status"] == "mismatch":
    raise ValueError(comparison["mismatches"])
print(comparison["status"], comparison["affected_decisions"])
print(result["rows"]["D0"]["leakage"])
print(result["events"])
# Array-only diagnostics can reuse a reference at exactly the same k point.
# Unpacking the arrays alone discards the score evidence.
ref = SpectralReference(target, overlap, occupied=meta["occupied"])
report = ref.diagnose(predicted)
```

The loader returns a four-element sequence with the original metadata.
`pair.verification` and the CLI's separate `verification.status` distinguish
the following cases.

| Status | What was checked | `verified` |
|---|---|---|
| `receipt_verified` | Internal record, independent expected record digest and payload | true |
| `self_checked_unverified` | Complete R1 record and payload, no external receipt | false |
| `legacy_unverified` | Original v1 layout and payload only | false |
| `synthetic` | CLI-generated in-memory example | false |

Keep three results separate. Intake checks the files. `score_comparison`
checks the five numbers at the intended filling. `events.reliability`
assesses the two physical event signs. A change of eigenvectors can keep
the entire spectrum fixed while moving two states into the empty space.

**Editing in Python.** `pair.verification` records the original read.
For a verified pair, `pair.verified` also checks a local fingerprint of
the current metadata, three arrays (including shape and dtype) and
selected score. A content change makes it false. `diagnose_kpair(pair)`
then raises before solving, including for edits through unpacked arrays
or nested lists. The check costs one linear read of the operands.
Keep the verified instance stable during use. This guards against
accidental edits, without providing synchronization with concurrent writers.
For a deliberate intervention, copy the array and use the raw API.

```python
from hamgnn.models.nextham.spectral_diagnostics import diagnose

meta, target, predicted, overlap = pair
trial = predicted.copy()
trial[0, 0, 0] += 0.01
intervention = diagnose(target, trial, overlap, occupied=meta["occupied"])
assert intervention["score_comparison"]["status"] == "not_checked"
```

A scored `nhg-kpair-v1` header adds all seven fields `dataset_id`, `exposure`,
`eligible_spectrum`, `degeneracy_tol_ev`, `prediction_sha256`, `label_sha256`
and `record_sha256`. Partial extensions, duplicate JSON keys, unsupported
tolerances and sealed test roles are errors. The label digest links the
score to the ordered geometry, active slots, physical H and physical S.
The prediction digest links back to B's prediction record. Validate any
input grant and ordered atom and moment evidence at the source. Checking
the receipt only establishes consistency with that trusted record.

The record digest uses SHA-256 of the UTF-8 bytes of
`json.dumps(fields, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)`.
Include the entire header, including `npz_sha256`, except `record_sha256`
itself. The reader checks both record digests before opening the NPZ,
then hashes the actual sibling NPZ bytes before decoding. Only
`H_ref`, `H_pred` and `S` are accepted with `allow_pickle=False`. Each
matrix must be finite and have max |X−X†| ≤ 10⁻¹⁰ with zero relative
slack. Changing only N from 2 to 1 in the identity-overlap example can
change g from 2 to 1 eV. A legacy file cannot establish the intended N.
A verified read rejects legacy and stripped records.

### Compare the independent numerical score

`pair.verified` describes the record and payload only. `load_scored_kpair`
preserves the five numerical fields of the independently matched point in
`pair.score_point`. No new sidecar fields are needed. Pass the **pair** to
`diagnose_kpair`. The Python result and the CLI JSON both expose
`score_comparison` separately from byte verification. When a CLI comparison
fails, the command first emits the report and then exits with a nonzero
status. For a Python caller, treat `mismatch` as a failed comparison.

| Numerical status | Meaning |
|---|---|
| `not_checked` | No independent numerical evidence. Applies to array-only, legacy, digest-only and older receipts without these fields. |
| `agree` | Both spacings, count intervals, projector decisions, margin availability and every defined margin agree. |
| `boundary_uncertain` | A decision can switch in the local bracket. No unexplained discrepancy was found. |
| `mismatch` | At least one scalar exceeds its budget or a decision is incompatible. This takes priority over sensitivity elsewhere. |

The required group is `reference_gap_ev`, `prediction_gap_ev`,
`reference_up`, `prediction_up` and nullable `margin_ev`. Reject partial
groups, malformed ranges and non-finite values. A k query matches by
exact numerical value, so `0`, `0.0` and `-0.0` select the same point.
Duplicate numerical matches fail. Once selected, the frozen coordinate
must have the same canonical JSON representation as the authenticated
header. Changing a zero there invalidates the binding even with a new
outer file hash. A different physical k, however close, cannot match. Read `producer`, `consumer`, `checks` and
`mismatches` for the operands, absolute errors and reasons.

The raw rule connects consecutive joint spacings ≤ τ = 10⁻⁸ eV. For the
synthetic comparison, vary τ by ±10⁻¹² eV for **reporting only**. Inspect
the reference and prediction separately. The `links` span the entire
cluster that can touch the filling at the upper tolerance, and always
include the N/N+1 spacing. Distances are spacing minus τ in eV. The
`lower`, `raw`, `upper` and intermediate `transitions` records show which
count intervals and projector decisions are jointly attainable. A
same-spin tie can change projector uniqueness alone. A further link in
a chain can change counts while the central spacing stays tied. A
remote tie cannot excuse a local discrepancy.

**Nearly simultaneous links.** Consider a 2 × 10⁻⁹ eV same-spin
spacing at the cut, flanked by two cross-spin spacings at τ. Adding
the left link first can give [1,2] and adding the right first can give
[0,1]. A single threshold sweep sees at most one intermediate order.

Where multiple local links can switch, inspect `link_order`. In a
verified comparison the FP64 level scale is η = 8 D ε κ(S) max |E|,
where ε is binary64 machine epsilon. This normwise estimate allows for
complex arithmetic, dot products of length D and amplification by both
metric factors. The ordering estimate is 4η because two differences
involve four levels. Unresolved order triggers an independent CPU `eigvalsh`
replay of the verified pencil in its native real or complex precision.
No link outside the original bracket can switch to justify a new state.

The replay reports its raw result, local spacings and signed distances.
A new range must occur together with its projector decision at τ in that
replay. It also requires consistent level differences (≤ η), aligned
local ranks, unchanged bracket endpoints and a witnessed inversion
within 4η. Opposite spins may exchange ranks inside a block that stays
tied throughout **both** sweeps. Compare cumulative up counts at both
outer edges and at every internal cut where either spacing exceeds
τ − 10⁻¹² eV. This preserves spin multiplicities and order between
blocks, including when only one solver can split a link.
See `replay_consistent` and `added_state`. For distinct links
at τ + 2 × 10⁻¹³ and τ + 6 × 10⁻¹³ eV in the three-orbital control,
[1,2] remains attainable and [0,1] fails. The direct result, scalar
budget and original tolerance sweep stay intact.

Flag affected decisions even when B and C round the same way. Whether a
margin exists follows only the reference count interval. If the producer
has a justified singleton and the consumer's raw count is ambiguous,
independently evaluate the predicted margin at that admissible reference
count and record it as `compared_to_ev`. Keep the raw null value. Compare
both gaps and all available margins with an absolute 10⁻¹² eV budget
and zero relative slack. This fixed budget covers rounding in small
eV-scale double-precision examples. It is independent of the observed
difference and of the internal solver checks. A legitimate null margin
remains unavailable for the scalar test. `counts` separates definite
checks, uncertain decisions and unavailable scalars. With no score,
`not_checked` counts the untested point instead.

## Physical arrays and legacy fixture

`H_ref` and `H_pred` are final [2,D,D] eV arrays or tensors in up/down order.
`S` is one dimensionless physical [D,D] matrix shared across spins. Pass
float64 or complex128. Operators are evaluated in complex128 on the device
of S, eigenvalues in float64. Use the same active PAOs and energy zero
throughout. When starting with directed OpenMX graph blocks, use
`reciprocal.assemble_pair` to check reverse images and assemble once with
exp(+2πi k·R). Never add H₀, shift, taper, or substitute a geometric
reference overlap at this stage.

The old command `python -m examples.nextham_spectral_diagnostics --kpair sample.json`
remains available for explicitly unverified diagnostics. The following
example preserves the original nonorthogonal v1 fixture. Use an empty
directory. Finish the NPZ first, then publish JSON last without overwriting
an existing name. For scored exports use the B writer.

```python
from pathlib import Path
import hashlib
import json
import os
from tempfile import NamedTemporaryFile
import numpy as np
from examples.nextham_spectral_diagnostics import synthetic_case

target, predicted, overlap, n = synthetic_case("fixture")
path = Path("sample.npz")
with path.open("xb") as stream:
    np.savez(stream, H_ref=target, H_pred=predicted, S=overlap)
metadata = dict(schema="nhg-kpair-v1", panel="synthetic", parent_id="p0",
                frame_id="f0", split="val", model_id="fixture", seed_id="s0",
                checkpoint_id="analytic", k_frac=[0, 0, 0], occupied=n,
                unit="eV", spin_order=["up", "down"], phase="+2pi",
                basis_id="two_orbital_v1",
                npz_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8") as pending:
    print(json.dumps(metadata, indent=2), file=pending)
    pending.flush()
    os.link(pending.name, path.with_suffix(".json"))
```

For this fixture, S has diagonal 1 and off-diagonal 0.2. The two normalized
symmetric and antisymmetric directions give energies (−2, 1) and (−1, 2)
in the two spins. For material input the basis order is atom-major then
increasing active OpenMX slot. `occupied` is the joint count N. An empty
or full joint space has no adjacent levels and is rejected. Either spin
may individually be empty or full.

## How to read the result

* `rows` keeps the reference and one record per intervention. Every solve
  ranks the two spins jointly, with one-based ranks and no spin mixing.
  `gap_ev` is g = E(N+1)−E(N) after refilling. `margin_ev` is m = the lowest
  first empty level minus the highest last occupied level **at the reference
  spin counts**. Omit missing edges of an empty or full spin. Signed errors
  subtract the reference gap. Take their absolute values before averaging
  for MAE. Count `wrong_up` and `negative_margin` separately.
* `window=(first,last)` selects inclusive energy ranks, by default N−10…N+10
  within the spectrum. `fixed_window` uses exactly those ranks. `window` in
  each row expands both boundaries through ties of either spectrum until
  stable. Both return the count and mean absolute rank error. The centered
  version removes the single mean rank error before taking absolute values.
  The default N=864 window is 854–874. `frontier=8` instead selects reference
  ranks 857–872 for the restricted projection, expanding full ties. The
  default frontier shrinks for smaller systems.
* Consecutive levels separated by at most 10⁻⁸ eV form one cluster.
  `spin_up_range` gives all allowed up counts. A crossing tie sets
  `ambiguous` even if it is entirely within one spin. `count_certain`
  tests whether the interval is a singleton. `projector_unique` requires
  a unique occupied subspace. A nonunique reference projector suppresses
  P/Q interventions, profiles and leakage. A nonunique predicted projector
  suppresses leakage. The sorted spacing remains defined.
* `definite_count_conflict` is true for disjoint intervals. `wrong_up`
  is true for disjoint intervals, false for identical singletons, and
  null for other overlaps. `negative_margin` follows the sign whenever
  reference counts are unique, independently of either projector. For
  the original event denominators use `historical_wrong_up` and
  `historical_negative_margin`. Both are null for a tied filling on
  either side. Exclude unknowns when counting events.

### Full-space blocks and state identity

The generalized reference vectors U satisfy H U = S U Λ and U† S U = I.
P contains every occupied reference state and Q the entire complement
(`conduction=0`). Form X = U†(H_pred−H_ref)U. All rows start at the complete
Λ. D0 adds X, D1 adds PP, D2 adds QQ, D3 adds PQ and QP, D4 adds PP and QQ.
The isolated effects need not add. `block_errors` pools squared moduli over
actual same-spin entries and counts PQ once. Empty blocks report zero entries.

`edges` reports a = max eig(ΛP + XPP), b = min eig(ΛQ + XQQ), the spin
multiplicities of their extremal clusters, a−E(N), E(N+1)−b, and the extrema
of pure XPP and XQQ. Restricting the reference basis to the frontier gives
a second pair. `possible_miss` means the restricted separation is positive
while b−a ≤ 0. This is a risk flag. Check actual leakage before identifying a
change in the occupied space.

`leakage.states` measures the reference empty-state weight of the actual
predicted first N states, Σσ ‖UQ† S Ûocc‖²_F. Its complement is N minus
the corresponding P weight. The report includes both spin contributions,
the fraction of N and the excess above |Δn↑|. D1, D2 and D4 independently
count selected Q states. `states` groups the predicted window by complete
clusters. It and the P/Q extrema report mean projector weights inside and
outside the reference frontier and the largest contributing reference cluster.

Pass `orbital_groups` with one of `Cr-d`, `Cr-f`, `O-p`, `Cl-p` or `other` for
each active orbital to get weights from S¹ᐟ² times PAO coefficients. Pass
`error_parts={"onsite": ..., "near": ..., "far": ...}` to `diagnose` to
measure signed contributions at fixed extremizing vectors. Assemble each
term from ΔH in real space before summing images. Use zero-image onsite,
other images below 4 Å, and all remaining images, respectively. The three
matrices must sum to ΔH(k). Missing optional inputs produce null fields.

### Independent event labels

`events.projected_risk` tests b−a ≤ 0. `events.leakage_event` tests at
least 0.5 state equivalents of actual D0 leakage. The latter is an
illustrative screen. Each label is null when its own measurement is
unavailable. They coincided on the original nine synthetic cases.

| Case | b−a (eV) | Leakage (states) | Risk | Leakage event |
|---|---:|---:|---|---|
| `strong-pq` | +2 | 0.5527864045 | false | true |
| `inverted-qq` | −1 | 0.1203716988 | true | false |

Strong mixing can transfer weight without a projected inversion.
Coupling can also repel a low Q direction without transferring half a
state. Run `python -m examples.nextham_spectral_diagnostics_controls` to
see the two confusion tables for the original nine and extended eleven
cases. Each table counts TP, FN, FP and TN separately. The reference-free
pair test flags a normalized two-PAO overlap eigenvalue ratio ≤ 10⁻³.
The minimum-mode test checks whether the lowest S cluster at relative
s ≤ 10⁻³ has a predicted Rayleigh energy below the Nth diagonal H/S
quotient. The label-dependent narrow test flags b8−a8 ≤ 0. These are
synthetic failure cases. None establishes generalization.

The raw booleans retain the historical inequalities exactly. Inspect
`risk_boundary` for the signed distance b−a in eV and `leakage_boundary`
for leakage minus 0.5 in states. A distance within ±10⁻¹² eV or ±10⁻¹⁰
states, respectively, is `boundary_uncertain`. The first band allows for
roundoff when subtracting two projected eV-scale extrema. The second
allows for accumulation of probability sums over the occupied space,
well inside the 10⁻⁸ identity check. These reporting bands are specific
to the synthetic controls. They do not move the event thresholds.

**Projector conditioning.** A small residual can coexist with a large
error in the direction of a nearly degenerate eigenvector. In
`events.reliability`, `reference` and `prediction` give separate up and
down estimates. With κ = λ_max(S)/λ_min(S), measured worst normalized
original residual r and S-orthogonality defect o, use the relative
error scale D [κ max(8ε, 2r) + o]. Here 8ε allows for complex products,
2r for both terms in the residual normalization, and D accounts for
dot-product length and conversion of entrywise defects to norm scales.
Multiply by the largest absolute energy in each spin to get η in eV.
These estimates describe conditioning and carry no formal error guarantee.

For a same-spin occupied–empty gap Δ > 2η the estimated sine of the
subspace angle is η/(Δ−η), using the separation from the opposite exact
subspace. Empty/full spin spaces have zero rotation. An unresolved angle
has no finite estimate in the report.

For b−a, `rotation_error_ev` is twice the maximum over spins of the
predicted spectral width times the reference sine. The projection of a
common level cS also contributes c U†SU. A normalization defect can
therefore move the projected edges even when the spectral width is tiny.
For a unit coefficient vector the metric normalization error is bounded
by D o. Use the existing relative error scale above, including the
matrix-product roundoff term, times the largest absolute predicted
energy at the native zero. Count this once per edge in
`projection_error_ev`. Their sum is the risk `error_estimate` used to
decide whether the original sign needs more evidence. Both the signed
distance and the fixed reporting band stay unchanged.

For L = N − tr(P_ref P_pred),
sum the two sine estimates per spin weighted by the smallest of the
occupied and empty ranks of both pencils. This uses the zero trace of
a change of projector at fixed rank. Only leakage needs the prediction
projector. A missing required partition stays unavailable.

Read the `risk` and `leakage` entries for units, `error_estimate`,
`method`, `replay_distance` and `reliable_sign`. Points in the fixed
bands remain uncertain. Outside the bands, a sign that the estimated
projector error could reverse requires additional evidence. On exactly
Hermitian pencils with D ≤ 16 an independent 80-digit `mpmath` Cholesky
solve checks the same partition and sign against the same band. The
dimension cap limits the cost of this extra dense calculation only.
A conflicting, borderline or unresolved sign stays `boundary_uncertain`
and contributes zero to the definite denominator. None of this changes
the original solve, raw distance or historical Boolean.

The controls CLI reports the historical nine, extended eleven, boundary
cohort and a separate `small_gap` cohort. The latter covers both pencil
orientations, the identity and two diagonal metrics, plus controls
with a signed diagonal bias. Each summary retains `definite_counts`
for each alarm alongside counts of uncertain and unavailable labels, separately for each
event. The raw tables include borderline signs for replay. Neither table
treats missing leakage as zero. At an analytic separation of zero and
leakage of half a state, rotating the basis can flip either raw boolean
while leaving both decisions uncertain.

### Conditioning and numerical acceptance

In the eigenbasis of S = V diag(s) V†, let F be V†ΔH V divided entrywise
by √(sᵢsⱼ). `overlap` reports the unscaled and scaled Frobenius norms
over both spins and LL, LR+RL, RR shares of each squared norm. Shares and
amplification are null for zero error. Select L by s/s_max ≤ 10⁻⁴, 10⁻³
or 10⁻² (`s4`, `s3`, `s2`). The original comparison is `raw_rank`.
`distance_to_threshold` is the smallest absolute distance in s/s_max.
Include the cutoff in the adjacent-tie rule (10⁻¹² in these ratios).
If a ratio touches it, include the entire connected `boundary_cluster`
even when the exact comparison returned zero directions. The cluster
records one-based inclusive bounds and its range of ratios.

The main `rank` includes the boundary cluster. For a borderline result
`excluded` repeats the calculation without the cluster. Both selections
have their own high-tail control, expanded through ties. Read `high_rank`,
`rank_difference` and `rank_mismatch` for each. In each case `rows` maps
mask names to entries in the report. Exclusion names end in `_exclude`,
including the primary shifted controls. `rank_sensitive` signals
alternative selections. `outcome_sensitive` compares g and m within
10⁻⁷ eV, count intervals and ambiguity exactly, and available leakage
within 10⁻⁸ states. `sensitive_rows` lists the affected masks. Without
a boundary alternative, outcome sensitivity is null.

For S = diag(0.001, 1), reference up (10, −2), down (3, −1) eV and
predicted up (−1.1, −2), fill N = 2. Construct H by multiplying each
level by its overlap eigenvalue. D0 has g = 0.1 eV. Removing errors
touching the borderline direction gives 4 eV with inclusion and
0.1 eV with exclusion, independently of a simultaneous basis rotation.

Keep the entire transformed reference. With R = I−L, `remove` adds RFR,
`touch` adds F−RFR, and `s3_high` uses the high tail in place of L.
All directions of S remain present. The `c` suffix repeats a mask on X−cI
or F−cI and restores cI globally. Here c is the joint mean diagonal of X on
the tie-expanded **reference** window. This checks sensitivity to the
energy zero. It is unrelated to any geometric reference coefficient.

For complete predictions, project the original H_pred directly into
the reference basis U and the full Löwdin basis W = V diag(s⁻¹ᐟ²).
Solving from a sum of the reference and a nearly opposite error can
destroy relative accuracy in a small spin block. Independently verify
the additive identities against Λ + X and W†H_ref W + F in eV with
10⁻⁷ eV absolute slack. Before restricting to P, Q or a frontier,
check the raw projection and X for Hermiticity with the original 10⁻¹⁰
limit. Evaluate restricted forms as ½(⟨u,Hv⟩ + ⟨Hu,v⟩). This gives
real Rayleigh quotients and conjugate matrix elements even when the
compression itself is nearly zero. The maxima before and during assembly
are `restriction_non_hermiticity_ev` and `restriction_assembly_ev`.
The direct full-space and original-pencil checks still use the unmodified
operators. D5 retains direct predicted entries where the
mask keeps the error and shifted reference entries elsewhere. Inspect
`checks.D5_non_hermiticity_ev` for the raw assembled mask defect.
A defect above 10⁻¹⁰ fails before forming the Hermitian bilinear form.
Tiny hybrids can be sensitive even to smaller rounding skew.
`D5_assembly_ev` reports the largest entry change. The solve and
physical backcheck use the identical checked operator, with maxima
`D5_hybrid_residual` and `D5_hybrid_S_orthogonality` in PAO space.

The unshifted physical pencils are checked again after back-transformation.
Their worst residual and orthogonality defects are reported separately
in `checks.original_pencil_residual` and
`checks.original_pencil_S_orthogonality`.

The solver checks native finiteness, Hermiticity (max absolute defect
10⁻¹⁰), positive definiteness, and all eigenpair residuals. The residual
for (λ,u) is ‖Hu−λSu‖₂ / [(‖H‖F + |λ|‖S‖F) ‖u‖₂], using zero for an exact
zero pencil numerator and denominator. Both this ratio and the maximum
entrywise error of U† S U are bounded by 10⁻¹⁰. Direct Cholesky, projected
D0 and Löwdin spectra must agree within 10⁻⁷ eV on window ranks, g and m.
The same slack applies to D3 g,m ≥ g_ref, D0 b−a ≤ m ≤ g and
max eig(XPP)−min eig(XQQ) ≥ g_ref−g. D3 must preserve unambiguous counts.
Probability sums, zero leakage, the complement identity and integer
control use 10⁻⁸ absolute tolerance. `checks` reports worst defects.
Keep failures and their exceptions in the audit denominator. There is no
regularization, clipping, basis deletion or automatic retry with looser limits.

The dense reference cache uses O(D²) memory. The solves take O(D³) work
per k point and per retained intervention. Stream one reference position
at a time and reuse it across predictions. All masks, leakage and
reference-subspace screens require labels. They do not qualify a deployment
or supply a label-free correction.
