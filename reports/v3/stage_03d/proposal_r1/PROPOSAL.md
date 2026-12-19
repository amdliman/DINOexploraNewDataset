# Stage 3D · Proposal r1 · A probe-correlation third channel for IMG

**Design only · 2026-12-18 · git `500f6ac` · status: PROPOSAL_ONLY_NOT_APPROVED**

Authority: [V3.7 design prompt](../../../../prompts/V3_7_Probe_Conditioned_IMG_Design.md). Nothing here has been
frozen, implemented, simulated, trained, inferred, rescored or submitted. Held-out data was not opened, and no array
was read. DINO stays closed for the tested recipes, and IMG stays the working baseline. Stage 3C-2, Stage 4 and
Stage 5 are untouched.

Machine-readable records in this folder: [matrix.json](matrix.json) holds the comparisons, branches, endpoints and
stopping rules. [sources.json](sources.json) pins the revision, paths and digests, separates metadata checked now from
deferred numerical checks, and lists missing inputs. [inventory.json](inventory.json) holds the 31 metadata checks
(28 PASS, 0 FAIL, 3 INFO). [build_proposal_3d_r1.py](build_proposal_3d_r1.py) regenerates all three; it reads only
paths, sizes, manifests, small JSON/CSV files and selected parquet columns.

---

## 1. Decision requested

Approve, amend or reject this design. Approval would authorize freezing r1 and writing the code, fixtures, checker,
notebook and launcher for review. It would **not** authorize a job.

Iman's decisions are needed on six points. The recommended choice comes first in each.

1. **Experiment size.** Four new fits: IMG-Fixed and IMG-Angle, each with seeds h0 and h1. Reuse IMG h0/h1 after the
   parity tests (§7). The alternative is a two-fit screen with IMG-Angle only (§3).
2. **Effective angle at inference.** Treat the calibrated effective semiangle (1.05/2.10/4.20 mrad for `alpha105_E`)
   as available. The locked decoder mask already uses it. The D-cal diagnostic measures what the nominal angle would
   cost.
3. **The +0.03 intensity-weighted recall gain.** Report it as a label at B50, not as a requirement for ADVANCE (§8.3).
4. **The new 50 FP/frame main budget,** with 25 and 100 for sensitivity and 650 as a diagnostic.
5. **Scaling T.** One shared asinh scaling fitted on clean training responses (§5.4).
6. **Audit tolerances.** τ_round = 1e-5 and τ_info = 1e-2 (§6.3).

## 2. Rationale

At 650 FP/frame, 78.2% of IMG's missed weakest-quarter references had no decoded candidate within 2 px. Across the
complete list, 62.5% of all weak references lacked a nearby candidate. Candidate generation, not ranking, is the
largest loss for this decoder. A correlation of the linear frame with a vacuum-probe kernel concentrates each
disk's intensity at its center. It is the classical Bragg-disk detector, so it may supply weak-peak evidence that
IMG's log-windowed image lacks. Three kernels with different acquisition requirements answer the scientific
question, **how much information is needed**. One fixed template needs nothing. An angle-keyed template needs one
calibrated scalar per optical setting. The actual probe needs a vacuum measurement. The metadata already shows that
in this simulation the actual probe should equal the angle template to roundoff at every evaluated view (§4), so the
expected design is IMG, IMG-Fixed and IMG-Angle, without a matched-probe claim. Only the third input channel changes.
Network, targets, training data, order, initialization, decoding and scoring stay identical to IMG.

## 3. The smallest informative experiment

**Four new fits.** Train IMG-Fixed h0/h1 and IMG-Angle h0/h1, and reuse IMG h0/h1. Score 24 new arm-seed-condition
partitions plus 2 D-cal partitions. A label-free input audit runs inside the same job before any fit, and its branch is
sealed. Expected cost is **1.25–1.7 A100-h** (75–100 min). The worst plausible case is 1.7–2.25 A100-h (§11).

- **Why not fewer?** The primary rule needs both paired seed differences, so each trained arm needs h0 and h1. A
  two-fit screen (IMG-Angle only) can show whether a probe channel is worth advancing. It cannot separate disk-size
  adaptation from generic filtering, which is the scientific question. Adding IMG-Fixed later would repeat about 40
  minutes of setup, features, audit, parity and checking. Four fits now cost about 0.35 A100-h more than two.
- **Why not six?** All 1,575 training frames are aberration-free baseline views with one probe per angle (D-04). By
  construction, IMG-Matched and IMG-Angle therefore receive identical training tensors. Audit A1 must confirm this
  bitwise before the fit is shared. A separate Matched fit (branch B3) cannot arise with the locked training set.
- **Matched costs no fit.** If the audit finds matched evaluation inputs distinguishable (branch B2), the IMG-Angle
  weights are scored with the matched input as an inference-time swap.

## 4. What the metadata already shows (checked now)

Check IDs refer to [inventory.json](inventory.json). These checks read only HDF5 attributes and manifests, not
probe arrays.

| Set | Views | Probe sums (aberration-free reference) | Aberrations |
|---|---|---|---|
| IMG training (D-03, D-04) | 1,575 = 21 families × 3 angles × 25 depths, 63 stacks | one sum per angle: 18.3512 (1), 75.1756 (2), 311.8667 (4 mrad); effective = nominal | none |
| Training-split `alpha105_E` library (D-05) | 63 stacks at 1.05/2.10/4.20 mrad | one sum per angle; +11.7%, +10.9%, +11.4% vs nominal | none |
| Training-split aberrated views (D-06, not used for training) | defocus ±, astig_D | max relative difference vs baseline 3.1e-7 | C10 or C12 |
| Development nominal: `clean`, `nominal_counted` (D-07) | 525, 7 families | relative difference 0.0 vs training | none |
| Development challenge (D-08, D-09, D-10) | 4 × 525 | `alpha105_E` 0.0 vs library; astig_D ≤ 3.8e-7, defocus ≤ 2.7e-7 vs baseline | as configured |

- **Physics.** The saved `dataProbe` is the max-normalized entrance-plane intensity |A_α(q)|² of a soft aperture
  (source facts S-01). Defocus (C10) and astigmatism (C12) are phase-only, so they cannot change it. The probe sums
  agree with this to float32 roundoff. The 21 distinct astig_D sums per angle are per-specimen azimuths φ12 (D-15),
  which is a specimen-linked simulator field. Equal sums suggest that the field does not reach the intensity. The audit
  must test this on arrays.
- **Angle is what varies.** Disk radius in pixels is α/(λ·dq) = 2.540·α[mrad] at 300 keV and dq = 0.02 Å⁻¹. That
  gives 2.54, 5.08 and 10.16 px at 1, 2 and 4 mrad, and 2.67, 5.33 and 10.67 px for `alpha105_E`. These values
  reproduce A7's direct-beam radius 1 + r = 6.0794 px at 2 mrad (X-01). The fixed 2 mrad kernel is twice the true
  radius at 1 mrad and half at 4 mrad, so Fixed and Angle differ strongly there and are identical at 2 mrad.
- **Generators differ.** Training stacks came from `archive:rho_grid_v1` (A100-PCIE), development stacks from
  `pilot-generator-v1` (A100-SXM4) (D-14). The aberration-free probe sums are equal anyway. The audit's positive
  control (§6.4) must show this on arrays before any matched-probe reading.
- **Expected branch: B1.** Matched is redundant with Angle at every evaluated view. That ends any claim of
  exposure-specific information. Only a variant that adapts to the acquisition angle can be useful.
- **Prior risk at 4 mrad.** Median reference spacing is 8.33 px at every angle. It falls below the disk diameter for
  82% of references at 2 mrad and 97% at 4 mrad. As a stand-alone detector, the V2 disk template scored IR-AP 0.048
  at 4 mrad, below the mean map's 0.079 ([V3 status](../../../../V3_STAGE_STATUS.md), Stage 2A verified result). The
  network may still combine the channel usefully, but a gain concentrated at 1–2 mrad would not be surprising.

## 5. Arms and formulas

### 5.1 Measured frame and baseline input

M is the linear frame `dataMeas[:, :, slot]` (256×256 detector pixels). For `clean` it is the clean plane. For a
counted condition it is the keyed count draw `key_rng("physical-transfer-evaluation", 20261209, condition,
logical_id)` at dose 3,776,776. This is the existing realization that produced IMG's input. Every arm uses this M.
A counted frame's feature is never computed from its clean parent.

X = (X1, X2, X3) = `views.preprocess(M)`. It is the log window w = clip(log(1 + M/o) / log(1 + L/o), 0, 1) with
o = 7.55e-5 and L = 2.02, copied to three channels, each normalized with its own ImageNet mean and standard deviation.

| Arm | Input | Question |
|---|---|---|
| IMG | (X1, X2, X3) | existing detector (reused) |
| IMG-Fixed | (X1, X2, Z(M, P_fixed)) | can generic filtering help? |
| IMG-Angle | (X1, X2, Z(M, P_angle)) | does adapting the kernel to the acquisition angle help beyond fixed filtering? |
| IMG-Matched | (X1, X2, Z(M, P_matched)) | does the actual probe help beyond the angle? B2 only, as an inference swap |

Dose, image normalization, decode mask, labels and targets never change with the kernel. Channels 1–2 of every
variant must equal X1–X2 bitwise, and IMG's input must equal X bitwise.

### 5.2 Correlation C

C(M, P) = `v2.controls.hybrid_response(M, P)`, unchanged, in float64:

    K = ifftshift(P / ΣP)                      unit-sum kernel; detector pixel (128, 128) moves to FFT index 0
    c = FFT2(M) · conj(FFT2(K))
    C = Re IFFT2( c / max(|c|, tiny)^0.15 )    hybrid correlation, power 0.85; zero coefficients stay zero

The correlation is circular, so a disk centered at pixel p peaks at p, and disks near an edge wrap. Fixtures F1–F4
(§6.5) pin this behavior.

### 5.3 Kernels

- **P_fixed.** The training-split baseline `dataProbe` at 2.00 mrad is used for every frame. P0 = P_α=2.00 bitwise
  (same array).
- **P_angle.** One standard template per calibrated effective semiangle, taken from the training split only:
  - The baseline views give 1.00/2.00/4.00 mrad, and the `alpha105_E` training views give 1.05/2.10/4.20 mrad.
  - Template: the `dataProbe` of the first stack in sorted (family_id, view uuid) order at that angle.
  - Audit A1 requires all 21 training stacks at that angle to equal it within τ_round. Otherwise the template is
    ill-defined, and the run goes to B0.
  - Key: the view's `semiangle_effective_mrad`, matched exactly to the library key at 1e-9 mrad. A missing key
    stops the run. No rounding to the nearest nominal angle, specimen information, or lookup from the evaluated
    exposure's own probe.
  - Calibration anchors: one sampling (dq = 0.02 Å⁻¹), energy (300 keV), center (128, 128), 256×256 crop and
    soft-aperture generator for every view (D-13, S-01). The audit also checks that the half-height radius r50 of
    each template's azimuthal profile is within 0.5 px of α/(λ·dq).
  - On the 2 mrad training frames P_angle = P_fixed, so Fixed and Angle differ only on 1 and 4 mrad frames and on
    `alpha105_E`.
- **P_matched.** The evaluated view's own `dataProbe`, read from the same HDF5 stack as its `dataMeas`, with the same
  probe key (D-13). It never uses target data, family identity, thickness or a hidden simulator field. The same-angle
  swaps (§6.4) test whether a specimen-linked field (astig φ12) reaches the input.
- **P_nominal** (D-cal only). The training baseline template at the view's nominal angle, used in place of P_angle
  on `alpha105_E`.

**How an experimental user would obtain them.** A vacuum probe is recorded once per optical setting (condenser
aperture, convergence, camera length, energy). It comes from a vacuum region of the scan or a separate vacuum
acquisition. In the installed py4DSTEM 0.14.16, `DataCube.get_vacuum_probe(ROI=...)` averages aligned patterns over a
vacuum region (`datacube/datacube.py:514`), and `get_probe_size` returns the disk radius (`datacube.py:618`). The
effective semiangle follows as α = r·dq·λ from the same measurement or from an aperture calibration table, so it is
per setting, not per frame. No per-frame probe exists at the specimen position.

A measured vacuum disk carries aperture shape and edge, detector point-spread, partial-coherence blur and uncorrected
descan. None of these are simulated here. **This simulation therefore cannot establish the deployable value of measured
probes.** Any matched-probe result would be simulation-only, and the instrument calibration of α_eff is listed as a
missing input in [sources.json](sources.json).

### 5.4 Scaling T: one signed transform shared by every arm, evaluation and swap

    Z = T(C) = asinh(C / s) / a,  cast once to float32

- s = median |C| over every pixel of the pooled clean training responses {C(M_i, P_fixed)} ∪ {C(M_i, P_angle)},
  i = 1…1,575 (3,150 maps, float64; the 525 identical 2 mrad pairs are included twice by definition).
- a = root-mean-square of asinh(C/s) over the same population.
- **Behavior.** T is odd and keeps the sign. It is linear for |C| ≪ s and logarithmic for large |C|, so the direct
  beam and strong disks do not swamp weak peaks, as the log window does for X. Z has unit RMS on training data, close
  to the scale of the normalized X channels.
- **No clipping.** asinh is finite for finite input. The audit reports the fraction of |Z| > 10 per condition.
- **Zero-scale and non-finite handling.** If s or a is not finite and > 0, or any C or Z is not finite, the run
  stops before any fit (B0).
- **Same constants everywhere.** s and a are computed once, from training inputs alone, before any evaluation frame is
  read. They are written to the receipt, and every arm and evaluation input uses them, including the D-cal and
  Matched swaps.

### 5.5 Training is otherwise IMG's

| Item | Value |
|---|---|
| Network | `readout.ImageHead`, 56,516 parameters, unchanged |
| Training frames | 1,575 clean slot-0 baseline views from 21 V1 training families |
| Targets | center, offset and strength targets from stage03a, unchanged |
| Optimization | V1 FreshFit AdamW, losses and masks from stage03a, batch 64, 1,250 updates |
| Checkpoint read | e050 only |
| Seeds | h0: probe 17 / order 29; h1: probe 19 / order 31 |
| Augmentation | none (stage03a uses no geometric augmentation, so Z is computed once per frame) |

Each new fit shares IMG's initial state digest, batch-order digest and target tensors (audit A1). Decoding, NMS,
refinement, the effective-angle geometric mask and the inclusive 2 px match radius stay fixed.

## 6. Label-free input audit (first step of an approved run, before any fit)

The audit reads no reference, target or prediction. Its metrics and branch go to `audit/branch_receipt.json`, which is
hashed before the first fit. The fit list is generated from the receipt. **Branch rules are locked here, before any
outcome exists.**

### 6.1 Populations

The audit covers the clean training inputs (1,575) and each development condition (525 each) separately.

### 6.2 Metrics

- **Kernels.** For unit-sum kernels: relative L2 ‖Ka − Kb‖/‖Kb‖, Pearson correlation, the azimuthal radial profile
  about (128, 128) in 0.5 px bins with its half-height radius r50, and the centroid offset from (128, 128).
- **Responses on the same M.** Per-frame relative L2 of C(M, Pa) − C(M, Pb), over all pixels and inside the
  effective-angle geometric mask; Pearson correlation.
- **Final inputs.** For the float32 channel-3 tensors: exact equality (`torch.equal`), max |ΔZ| and relative L2.

### 6.3 Tolerances

| Name | Value | Basis |
|---|---|---|
| τ_round | 1e-5 relative L2 | Probes are stored as max-normalized float32 (2⁻²⁴ ≈ 6e-8), and the generator's float32 FFT path is accurate to about 1e-6 relative. The observed spread of probe sums at a fixed angle is ≤ 3.8e-7 (D-06, D-09). This gives ≥ 10× headroom. |
| τ_info | 1e-2 relative L2 (95th percentile over frames) | The smallest physical kernel change in the data is the 5% angle change of `alpha105_E`. For ideal unit-sum disks of radius r and 1.05r, relative L2 = √0.093 ≈ 0.30. τ_info sits 30× below that and 1,000× above τ_round. |
| r50 | 0.5 px of α/(λ·dq) | Catches a wrong angle mapping (2 vs 4 mrad is 5 px); 1.00 vs 1.05 is caught by the positive control |
| centroid | 0.05 px | FFT-origin error would be ≥ 0.5 px |

Each comparison is classified as one of four outcomes:

| Class | Rule |
|---|---|
| identical | every frame's tensors are bitwise equal |
| redundant | max relative L2 ≤ τ_round |
| distinguishable | 95th-percentile relative L2 ≥ τ_info |
| ambiguous | anything else; reported, and treated as not distinguishable for any claim |

### 6.4 Audit items

| ID | Check | Expected | Consequence of failure |
|---|---|---|---|
| A1 | Training tensors: channels 1–2 = X1–X2 bitwise. Matched vs Angle on all 1,575 training frames is identical. Templates unique within τ_round across the 21 stacks per angle. Targets, order, initialization and settings equal IMG's. | pass | B0, or no shared fit |
| A2 | Fixed vs Angle on 1 and 4 mrad training inputs | distinguishable | B4 (Fixed only) |
| A3 | Matched vs Angle per development condition | redundant | if distinguishable: B2 |
| A4 | **Generator positive control.** Each aberration-free development view (clean and nominal_counted at 1/2/4, `alpha105_E` at 1.05/2.10/4.20) has its own probe within τ_round of the library template at its effective angle | redundant | a generator mismatch: no matched claim (B1/B4); Fixed and Angle unaffected |
| A5 | **Same-angle swaps.** astig_D probe ↔ next specimen's (sorted uuid) at the same angle; defocus_p_B ↔ defocus_m_C at the same angle and logical frame; library nominal probe ↔ each aberrated view's own probe | redundant | If a swap is distinguishable, a specimen-linked field reaches the input. Flag it as possible leakage, and make no matched claim unless A4 passed and the swap pattern follows the optics |
| A6 | Count parity: preprocess(M) = existing X bitwise, every counted frame | pass | B0 |
| A7 | D-cal: P_nominal vs P_angle on `alpha105_E` | distinguishable (expected about 0.3) | reported |
| A8 | Finite values; float64 computation bitwise repeatable on a rerun of 16 frames; the s and a constants; fraction of \|Z\| > 10 | pass | B0 |

### 6.5 Fixtures (synthetic, before real data)

- **F1.** An integer-translated soft disk puts the response maximum at the translated pixel.
- **F2.** A Fourier-shifted disk (0.5, 0.25 px) gives a parabolic peak within 0.05 px.
- **F3.** A disk straddling the border wraps around to the circularly wrapped location.
- **F4.** The FFT origin: ifftshift maps index 128 to 0, and the kernel centroid lies within 0.05 px of (128, 128).
- **F5.** T is odd, monotone and finite, with T(0) = 0, and the float32 cast is exact for representable values.
- **F6.** Zero-scale and non-finite inputs raise before any fit.

### 6.6 Branch rule

The rule is applied in order.

| Branch | Evidence | Design | New fits | Primary contrast |
|---|---|---|---|---|
| B0 | pin or digest mismatch, leakage, failed A6, failed fixture, non-unique template, non-finite or zero scale | document the blocker, retain IMG, stop before fits | 0 | — |
| B2 | A4 passed and A3 distinguishable in ≥ 1 condition | Fixed and Angle trained; Matched = Angle weights with matched inputs, scored where distinguishable | 4 | IMG-Matched − IMG (inference swap) |
| B4 | A2 not distinguishable | IMG and IMG-Fixed only | 2 | IMG-Fixed − IMG |
| **B1 (expected)** | otherwise | IMG, IMG-Fixed, IMG-Angle; matched claim omitted | **4** | **IMG-Angle − IMG** |
| B3 | distinct Angle and Matched training tensors | all four arms, paired starts | 6 | IMG-Matched − IMG |

B3 cannot occur with the locked training set and is listed for completeness. An IMG reuse parity failure (§7.1) is
not B0: it triggers the refit fallback. The primary contrast follows V3.7's priority (Matched if distinguishable and
controlled, then Angle, then Fixed). It is fixed by the receipt and never switched after outcomes.

## 7. Training and evaluation held constant

### 7.1 IMG reuse and parity

| Seed | Source | Fit | Status |
|---|---|---|---|
| h0 | `reports/v3/stage_03a/verified_job63381268` | `IMG` | 3C's refit `IMG_h0` equals it bitwise: `epoch_050.pt` sha `4b499545…` in both, state digests equal (R-IMG-identity) |
| h1 | `reports/v3/stage_03c/verified_job63426720` | `IMG_h1` | `epoch_050.pt` sha `e572738a…` |

Both snapshots list and contain 39 files per fit (R-IMG-h0, R-IMG-h1). Checkpoints were not loaded.

| ID | Parity test (in the approved run) |
|---|---|
| R1 | IMG training inputs rebuilt from the same frames. Training-order sha256, initial state and e050 batch-order digests equal `heads/IMG*/fit.json`. |
| R2 | 25-update prefix replay of IMG h0 and h1: every per-update `state_sha256` equals `history.csv`. |
| R3 | e050 inference replay of the saved h0/h1 states on all six conditions: decoded candidates bitwise equal to `candidates/IMG*/e050/<condition>.parquet`. |
| R4 | Reused partition files re-hashed against the snapshot manifests; scorer version and metric specification equal. |

R2 and R3 need the same GPU type as jobs 63381268 and 63426720 (A100-SXM4-40GB; both launchers used `gpu&hbm40g`). Job
63426720 bitwise-reproduced job 63407028 on another node, so same-type nodes are expected to agree.

**Fallback.** If any of R1–R4 fails, refit IMG h0/h1 in the job (+2 fits, +12 partitions, about +0.35–0.4 A100-h)
and use the refits for every contrast. Reused and refitted IMG are never mixed.

The IMG training-image tensor digest was never recorded (listed as missing). The R2 prefix replay proves the same
inputs and states instead.

### 7.2 Evaluation

- **Frames.** The same 525 frames from 7 open development families in each of 6 conditions, with 1A frame identity
  checked (D-11).
- **Composite.** `clean` and `nominal_counted` are reported separately. The physical composite weights
  `defocus_p_B`, `defocus_m_C`, `astig_D` and `alpha105_E` by 1/6, 1/6, 1/3 and 1/3 inside every draw.
- **Uncertainty.**
  - Unit of sampling: family. Uncertainty comes from the 2,000 pinned paired whole-family resamples in
    `reports/v2/physical_transfer/job_62941819/family_weights.npz`.
  - Within each draw, the h0 and h1 paired differences are averaged. 95% percentile intervals are conditional on
    these two seeds.
  - Reported alongside: both seed points, each family and undefined-draw counts.
- **Held-out data.** Fresh validation/test families and retired V1 test rows are never loaded. V1 manifest reads
  filter `split in (train, validation)`.

## 8. Endpoints and decision rules (locked before outcomes)

### 8.1 Primary

e050 physical-composite, frame-balanced, linear IR-AP at 2 px (`irap_px2__frame_balanced__linear`), as the branch's
primary contrast versus IMG.

### 8.2 Outcome labels

**ADVANCE** requires all of the following:

1. IR-AP gain ≥ +0.010.
2. Both paired seed differences > 0.
3. IR-AP 95% lower bound > 0.
4. AP difference lower bound > −0.010.
5. At B50: weakest-quarter recall difference lower bound > −0.03.
6. At B50: strongest-tenth recall difference lower bound > −0.03.
7. At B50: MAE difference on common true positives, upper bound < +0.05 px.
8. The B50 point row is rate-matched and not exhausted.

**NO_MEANINGFUL_GAIN** applies when the IR-AP upper bound is < +0.010, which rules out the target for this protocol.

**INCONCLUSIVE** covers everything else, including a positive primary result with a failed safeguard. A wide interval
leaves the question open.

If the primary is not ADVANCE, the recommendation is to retain IMG.

### 8.3 Justification of each criterion (before any result)

- **+0.010 IR-AP.** The project's minimum meaningful gain, used unchanged in Stages 3B and 3C.
- **AP lower bound −0.010 and weakest-quarter recall lower bound −0.03.** Fixed by V3.7.
- **Strongest-tenth recall lower bound −0.03.** The same margin, applied symmetrically, so a gain cannot come from
  trading away strong peaks. IMG's B50 strongest-tenth recall is 0.3602.
- **Localization: MAE upper bound +0.05 px.** About 7% of IMG's B50 MAE of 0.7397 px (replay r3
  [REPORT](../../stage_03c_replay/verified_job63454506/REPORT.md)). At a 50 px reflection radius this is about 0.1%
  strain error, so it protects localization while ignoring changes below a twentieth of a pixel. Common-TP count and
  coverage are reported with it.
- **Excess false calls.** These are controlled by construction. Achieved-rate differences must be ≤ max(1, 0.002·B)
  FP/frame in every paired cell. Otherwise the cell is flagged unmatched and is not decisive.
- **Practical recall label at B25/B50/B100.** PRACTICAL_GAIN requires an intensity-weighted recall gain ≥ +0.03, both
  seeds > 0, a lower bound > 0, and rate matching without exhaustion. NO_PRACTICAL_GAIN applies when the upper bound is
  < +0.03; UNRESOLVED otherwise. IMG's B50 value is 0.3057, so +0.03 is about 10% relative.
  - **Recommendation: not mandatory for ADVANCE.** IR-AP is threshold-free and was the registered criterion in 3B and
    3C. B50 is a new operating point that has not been reviewed. Making a single new cutoff decisive would make
    promotion depend on that choice.
  - If Iman makes it mandatory, ADVANCE additionally requires PRACTICAL_GAIN at B50.
- **50 FP/frame.** This is a new choice, subject to review. It sits between IMG's B25 and B100 rows (precision
  0.52), and it is the budget whose weak recall (0.0426) V3.7 names as the reference row.

### 8.4 Secondary contrasts and attribution

| ID | Contrast | Role (B1 expected) | Claim rule |
|---|---|---|---|
| C1 | IMG-Angle − IMG | primary | §8.2 |
| C2 | IMG-Fixed − IMG | control: generic filtering | Filtering is sufficient if C2 meets every ADVANCE criterion and C3 has no positive lower bound |
| C3 | IMG-Angle − IMG-Fixed | secondary | Incremental angle claim: IR-AP lower bound > 0 and both seed points > 0 |
| C4–C6 | Matched − IMG, − Fixed, − Angle | B2/B3 only | Matched claim: lower bounds > 0 for C5 and C6, plus a same-angle comparison that passed A4/A5. In B2 the effect is an inference swap, not learned |
| D-cal | IMG-Angle[P_nominal] − IMG-Angle on `alpha105_E` | diagnostic | Never a matched-probe claim |

**Multiplicity.** There is one primary contrast, and the receipt fixes it. Secondaries are interpreted only after a
primary ADVANCE (gatekeeping); otherwise they are descriptive. A secondary win never replaces a failed primary.

### 8.5 Recommendation map

| Outcome | Recommendation |
|---|---|
| Primary NO_MEANINGFUL_GAIN or INCONCLUSIVE | Retain IMG and report the mechanism |
| B1 primary ADVANCE + C3 increment | Recommend IMG-Angle (angle-conditioned detector) |
| B1 primary ADVANCE, no C3 increment, C2 meets every ADVANCE criterion | Recommend the simpler IMG-Fixed |
| B1 primary ADVANCE, no C3 increment, C2 not advancing | Recommend IMG-Angle; attribution to angle versus filtering unresolved |
| B2 primary ADVANCE + C5, C6 | The matched input helps beyond angle and filtering, in simulation, as an inference swap; otherwise read as B1 |
| B4 primary ADVANCE | Recommend IMG-Fixed |

Every case is limited to simulation. There is no exposure-specific claim outside B2/B3.

### 8.6 Known-answer checks

The reused IMG partitions must reproduce replay r3's IMG rows exactly: B50 weak recall 0.0426, intensity-weighted
recall 0.3057, and END weak recall 0.3752 at 1,374.6 FP/frame
([REPORT](../../stage_03c_replay/verified_job63454506/REPORT.md)).

## 9. Distinguishing new detections from extra guesses

1. **Candidate generation.**
   - Full list: the fraction of weakest-quarter references (replay r3 definition) with any refined post-NMS candidate
     within 2 px, with list lengths and FP/frame.
   - Equal count: the same coverage at K = 100, 800 and each pair's per-frame minimum list length. Candidates are
     ordered by float32 score descending, with ties broken stably by the stored decoder rank. When a list is shorter
     than K, both arms of the pair are truncated to the shorter length in that frame; the number of frames and
     candidates affected is reported.
   - One-to-one recall (ranked greedy matching) is reported alongside, because one candidate can cover several
     references geometrically.
2. **Operating points.** These follow replay r3
   ([replay03c.py](../../../../src/dinoexplora_pilot/v3/replay03c.py)) at B25, B50, B100, B650 and END:
   - Ranked greedy matching runs across all references before stratification.
   - Caps are recomputed per arm, condition, seed and draw. Whole tied-score groups and FP-only levels are kept.
   - The rate tolerance is max(1, 0.002·B), with exhausted and unmatched cells flagged.
   - Each row reports the achieved rate, precision, count recall, intensity-weighted recall, strongest-tenth and
     weakest-quarter recall, and MAE on common true positives with their count and coverage.
   - Cutoffs come from development labels and cannot be deployed.
3. **Mechanism.**
   - Counts are rebuilt for missing-candidate, low-ranking and competing-assignment misses, plus weak references
     recovered and lost relative to IMG, at 1, 2 and 4 mrad under the pooled cutoffs, with each subgroup's achieved
     FP rate.
   - **Overlap diagnostic.** The nearest-neighbor reference spacing divided by the calibrated disk diameter 2·r(α_eff),
     binned as [0, 1), [1, 1.5), [1.5, 2) and [2, ∞). The 4 mrad bin [0, 1) is reported separately.
   - **Mechanism credit** requires lower bounds > 0 for all three: weakest-quarter END coverage, equal-count coverage
     at the paired minimum length, and weakest-quarter recall at B50. B100 and B650 are reported. A longer list alone
     earns no credit.
4. **Figure for a future report.**
   - Matched-FP recall curves (5–1,000 FP/frame, log axis) for IMG, IMG-Fixed and IMG-Angle, seed means, physical
     composite and per angle.
   - Identical crops of four predetermined `nominal_counted` frames, chosen before outcomes. For each of 1, 2 and 4
     mrad, the frame with the smallest sha256("stage3d-figure-r1" | logical_id) is used. The crowded 4 mrad frame is
     the one with the most A7 references, ties broken by the same hash.
   - Recovered, lost and spurious centers at B50 are marked.

## 10. Failure cases

| Failure | Detection | Handling |
|---|---|---|
| Probe or template not unique at an angle | A1 | B0 |
| Generator mismatch between training library and development probes | A4 | No matched claim; Fixed/Angle stand |
| Specimen field (astig φ12) leaks into the matched input | A5 | No matched claim; flagged |
| Wrong angle mapping or FFT origin | r50, centroid, F1–F4 | B0 |
| Counted frame not the existing realization | A6 | B0 |
| T degenerate (zero or non-finite scale) | A8, F6 | B0 |
| IMG reuse parity fails | R1–R4 | refit IMG h0/h1 (+0.35–0.4 A100-h) |
| Channel 3 harms strong peaks or localization | strongest-tenth and MAE safeguards | no ADVANCE |
| Gain only from longer lists | equal-count coverage, rate matching | no mechanism credit |
| Gain only at 1–2 mrad | per-angle rows | reported; the composite decides |
| Angle templates (trained at 1/2/4) do not transfer to 1.05/2.10/4.20 | `alpha105_E` rows, D-cal | reported; composite decides |
| Node or GPU type differs | R2/R3 | refit fallback; the GPU type is recorded |

## 11. Costs (planning only; no allocation is authorized)

### 11.1 Historical anchors

| Item | Measured | Source |
|---|---|---|
| IMG fit, 1,250 updates | 512.5 s (3A); 510.7 / 510.4 s for IMG_h0 / IMG_h1 (3C) | `stage_03a/verified_job63381268/resources.json`; `stage_03c/verified_job63426720/decision_inputs.json`; V3 status 3C run, "fits 510–517 s" |
| Scoring | 0.27 min/partition (3A: 72 partitions + 78 light tasks in 19.5 min); 0.46 min/partition (3C: 108 + 1 reuse in about 50 min), 16 workers | V3 status, 3A and 3C run records |
| Predictions | 2.5 min for 7 fits (3A); about 23 s per fit for 6 conditions (3C) | same |
| Operating-point replay | 44 partitions in 2.6 min CPU, MaxRSS 21 GB | V3 status, replay r3 |
| Notebook + checker | about 5 min (3A) | V3 status 3A |
| Peak memory | GPU 16.1 GB, host 11.5 GB (3A); 16.8 GB, 10.8 GB (3C) | same |
| Evidence | 1.71 GB (3A), 3.25 GB (3C) | same |
| IMG inference | 0.63 ms/frame, 3.69 GMAC | V3 status 3C |
| Stage 3C spend | 5.84 A100-h over three runs | V3 status 3C |

### 11.2 Branch B1 (expected), by step

| Step | Estimate |
|---|---|
| Pins, digests, fixtures F1–F6 | 3–5 min |
| Feature preparation: HDF5 reads and count draws; about 16,000 float64 correlations (3 FFTs of 256², about 10 ms each on one core) across 16 workers | 5–8 min |
| Audit A1–A8 and sealed receipt | 2–4 min |
| IMG parity R1–R4 | 2–3 min |
| 4 fits × 8.5 min | 34–35 min |
| Predictions (4 fits + D-cal) | 2–3 min |
| Scoring: 26 partitions at 0.27–0.46 min, including the 2,000-draw uncertainty | 7–12 min |
| Operating points, equal-count coverage, mechanism, contrasts | 3–6 min |
| Summary, notebook, independent checker, seal | 15–25 min |
| **Total** | **75–100 min ≈ 1.25–1.7 A100-h** |

### 11.3 By branch

| Branch / option | New fits | New partitions | Elapsed | A100-h |
|---|---:|---:|---|---|
| **B1 (expected, recommended)** | 4 | 26 | 75–100 min | **1.25–1.7** |
| B2 | 4 | 26 + 6–12 swaps | 80–110 min | 1.35–1.85 |
| B4, or the 2-fit Angle-only screen | 2 | 14 | 55–80 min | 0.9–1.35 |
| B3 (not applicable) | 6 | 38 | 95–125 min | 1.6–2.1 |
| IMG refit fallback (add to any) | +2 | +12 | +20–25 min | +0.35–0.4 |
| Worst plausible: B2 + fallback | 6 | about 50 | 100–135 min | 1.7–2.25 |
| B0 stop | 0 | 0 | 15–25 min | 0.25–0.4 |

### 11.4 Memory, storage and resource plan

- **Memory.** GPU at most 17 GB, as for IMG fits in 3A/3C. Host: the main process stays at or below 16 GB, holding
  channel-3 tensors of about 0.8 GB per kernel set. Scoring and replay workers reach about 21 GB (replay MaxRSS).
- **Storage.** Run evidence is 0.8–1.5 GB: states, candidates, partitions, audit metrics and receipt. Channel-3
  tensors are not stored; only their digests are kept. The verified read-only copy holds the same amount, so the
  total is at most 3 GB on `$SCRATCH`.
- **Resource plan** (for a later, separate approval). One A100-SXM4-40GB (`gpu&hbm40g`, required for R2/R3 parity),
  32 CPUs, shared QOS, account **m5483_g**, 3 h wall limit (worst plausible 2.25 h).
  - The replay's one-time CPU `m5483` exception has expired.
  - Running the audit as a separate CPU job would need a new account decision, so it is planned as the first step of
    the GPU job.
- **End-to-end latency** (future measurement, descriptive, not a decision criterion):
  - Measured on the job's A100 node, per frame: preprocess X; correlation in numpy float64 on one CPU core (the
    production path); a torch float64 GPU correlation (measurement only); T; IMG forward; decode with mask, NMS and
    refinement.
  - Batch 1 and batch 64; median and p95 over the 525 clean frames after 3 warm-up frames.
  - Reported against IMG's 0.63 ms/frame forward pass.

## 12. Independent verification plan

### 12.1 Inside the future job

A separate checker module does not import the production feature or audit code. It must pass before the run is
sealed.

| ID | Check |
|---|---|
| V1 | Re-derive every pin and input digest. Confirm that the manifest reads filtered out test rows and that no fresh family was opened. |
| V2 | Re-implement the hybrid correlation and T independently. Recompute Z for a keyed sample of 64 frames per condition and 64 training frames per trained arm; max \|ΔZ\| ≤ 1e-6 against production. |
| V3 | Recompute the audit classes from the stored metrics and reproduce the branch and fit list from the receipt. |
| V4 | Replay the first 25 updates of IMG-Angle h0; state digests must equal `history.csv`. |
| V5 | Re-decode and re-score two keyed partitions from stored predictions with the V1 scorer; tables bitwise equal. |
| V6 | Recompute the primary contrast and its 2,000-draw interval through a separate code path; agreement within 1e-12. |
| V7 | Recompute one arm-condition's B50 operating row with the replay r3 machinery; equal. |
| V8 | Known-answer rows (§8.6) reproduced from the reused IMG partitions. |

### 12.2 After the job, by the agent

1. Copy the evidence to a read-only `verified_<host>_<UTC>` snapshot with `SHA256SUMS`.
2. Re-hash it and re-run the checker on CPU.
3. Re-execute the stage-check notebook, then compare its tables with `decision_inputs.json`.
4. Record the result in V3 status with the five handoff fields. Iman re-runs the notebook in VS Code.

## 13. After approval (not started)

1. Freeze r1 as `reports/v3/stage_03d/freeze_r1/`, with locked parameters, the receipt schema and SHA256SUMS.
2. Implement, for review:
   - `src/dinoexplora_pilot/v3/stage03d.py`: features, audit, fits through stage03a's fit path with a channel-3
     override, scoring through the existing scorer and replay r3.
   - `fixtures03d.py` (F1–F6) and `check03d.py` (V1–V8).
   - A stage-check notebook and `slurm/v3_stage03d.sbatch` with account `m5483_g` and `gpu&hbm40g`.
3. Run bounded CPU checks on the login node: fixtures on synthetic arrays, lint and a dry run of the matrix. No real
   arrays or GPU work.
4. Iman submits the job. The agent never calls sbatch, salloc or srun.

## 14. Limits

- Simulated data, one dose (3,776,776), seven reused development families and A7 reference heights.
- An ideal soft-aperture probe with no detector point-spread, aperture irregularity, ellipticity, descan or partial
  coherence.
- Two seeds; intervals are conditional on them.
- Center detection only. The run says nothing about diffuse-order recovery, indexing accuracy or experimental
  confirmation.
- B50 cutoffs come from development labels.
- A matched-probe result, if B2 ever occurred, would be simulation-only.

## 15. Static validation of this proposal

- **Metadata inventory.** 28 PASS, 0 FAIL, 3 INFO (G-02 working tree, D-14 generator provenance, D-15 per-specimen
  φ12). Run with `CUDA_VISIBLE_DEVICES=` on the login node in about 8 s. It read no arrays, and the V1 manifest was
  filtered to train/validation.
- **Lint.** `ruff check --line-length 120` is clean on the builder.
- **Consistency.** M-01 checks that matrix.json has 38 B1 partitions (24 new + 12 reused IMG + 2 D-cal), at most 12
  B2 swap partitions, composite weights summing to 1, and 4 new fits. This document's counts, thresholds and branch
  rules match [matrix.json](matrix.json).
- **Unrun.** Every numerical check in §6, §7.1 and §12 is deferred to an approved run.
