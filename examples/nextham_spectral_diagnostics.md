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

## Input and output

```python
from hamgnn.models.nextham.spectral_diagnostics import (
    SpectralReference, diagnose, load_kpair,
)

meta, target, predicted, overlap = load_kpair("sample.json")
result = diagnose(target, predicted, overlap, occupied=meta["occupied"])
print(result["rows"]["D0"]["leakage"])
print(result["edges"])  # None when the reference filling cuts a tie

# For several predictions at exactly the same k point, cache the reference.
ref = SpectralReference(target, overlap, occupied=meta["occupied"])
report = ref.diagnose(predicted)
```

`H_ref` and `H_pred` are final [2,D,D] eV arrays or tensors in up/down order.
`S` is one dimensionless physical [D,D] matrix shared across spins. Pass
float64 or complex128. Operators are evaluated in complex128 on the device
of S, eigenvalues in float64. Use the same active PAOs and energy zero
throughout. When starting with directed OpenMX graph blocks, use
`reciprocal.assemble_pair` to check reverse images and assemble once with
exp(+2πi k·R). Never add H₀, shift, taper, or substitute a geometric
reference overlap at this stage.

For file input, use `python -m examples.nextham_spectral_diagnostics --kpair sample.json`.
Supply UTF-8 JSON and a same-stem NPZ with exactly `H_ref`, `H_pred` and `S`.
The producer finishes the NPZ first, computes its lowercase SHA-256 and
atomically publishes the JSON last. Only read a completed pair from a known
producer. The reader checks the digest before loading with `allow_pickle=False`.
The digest checks bytes. The caller must separately check data version,
eligibility, identity and the declared basis order against the producer.
The reader rejects sealed test input.

The following example publishes the small analytic fixture in a fresh folder.

```python
from pathlib import Path
import hashlib
import json
import numpy as np
from examples.nextham_spectral_diagnostics import synthetic_case

target, predicted, overlap, n = synthetic_case("fixture")
path = Path("sample.npz")
with path.open("xb") as stream:
    np.savez(stream, H_ref=target, H_pred=predicted, S=overlap)
metadata = dict(schema="nhg-kpair-v1", panel="synthetic", parent_id="p0",
                frame_id="f0", split="val", model_id="fixture", seed_id="s0",
                checkpoint_id="analytic", k_frac=[0., 0., 0.], occupied=n,
                unit="eV", spin_order=["up", "down"], phase="+2pi",
                basis_id="two_orbital_v1",
                npz_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
pending = path.with_suffix(".pending")
pending.write_text(json.dumps(metadata), encoding="utf-8")
pending.replace(path.with_suffix(".json"))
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
  `ambiguous` even if it is entirely within one spin. Use only definite
  observations for event counts. A nonunique reference projector suppresses
  P/Q interventions, profiles and leakage. A nonunique predicted projector
  suppresses its leakage and occupation events. Null results have **no**
  denominator. A sorted spacing remains defined. If the reference count
  itself is not unique, the signed margin is also null.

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

### Conditioning and numerical acceptance

In the eigenbasis of S = V diag(s) V†, let F be V†ΔH V divided entrywise
by √(sᵢsⱼ). `overlap` reports the unscaled and scaled Frobenius norms
over both spins and LL, LR+RL, RR shares of each squared norm. Shares and
amplification are null for zero error. Select L by s/s_max ≤ 10⁻⁴, 10⁻³
or 10⁻² (`s4`, `s3`, `s2`). Complete adjacent ratio ties within 10⁻¹².
The same-rank high tail may grow to complete a cluster. Both ranks and
their difference are recorded.

Keep the entire transformed reference. With R = I−L, `remove` adds RFR,
`touch` adds F−RFR, and `s3_high` uses the high tail in place of L.
All directions of S remain present. The `c` suffix repeats a mask on X−cI
or F−cI and restores cI globally. Here c is the joint mean diagonal of X on
the tie-expanded **reference** window. This checks sensitivity to the
energy zero. It is unrelated to any geometric reference coefficient.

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
