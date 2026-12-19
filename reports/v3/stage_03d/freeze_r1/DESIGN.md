# Stage 3D · Frozen protocol r1 · A probe-correlation third channel for IMG

**Frozen 2026-12-18, before any Stage 3D code, job or outcome exists · protocol ID `3D-F1` · git `c936576` + this
folder · amends [proposal r1](../proposal_r1/PROPOSAL.md) as approved in V3.8**

This folder controls the future run. It is written once, sealed read-only with `SHA256SUMS`, and never overwritten.
Machine-readable rules are in [matrix.json](matrix.json), [decision_rules.json](decision_rules.json) and
[receipt_schema.json](receipt_schema.json); pins are in [sources.json](sources.json); every change from proposal r1 is
in [AMENDMENTS.md](AMENDMENTS.md). Where this document and a JSON file could disagree, the generator
`verification/v3_stage03d_freeze_r1.py` checks them against each other before sealing. The runtime configuration pins
this folder through `stage03d.freeze.sha256sums_sha256`. A design change after any outcome needs a new revision and a
PI decision. Implementation and runtime evidence are pinned separately (plan fingerprint, receipts, job snapshot).

## 0. Authority and scope

- **Approval (Iman, 2026-12-18, verbatim).** "I approve the V3.8 amendments. Read and fully implement:
  prompts/V3_8_Stage_3D_Implementation.md Follow all instructions, freeze the corrected protocol, implement the code
  and perform the permitted static and synthetic checks. Stop before submitting any job."
- **Authorized now.** This freeze, the implementation, static checks, lint, tiny synthetic CPU fixtures and a dry run
  of the matrix with synthetic inputs.
- **Not authorized now.** Real-data arrays, checkpoints, simulation, training, inference, rescoring, GPU work,
  allocation or submission. Execution needs Iman's separate decision. The agent never calls `sbatch`, `srun` or
  `salloc`.
- **Closed and preserved.** The DINO investigation is closed for the tested protocols. All earlier results stand,
  including the verified replay r3 ([REPORT](../../stage_03c_replay/verified_job63454506/REPORT.md)). No new SSL,
  Stage 3C-2, Stage 4, Stage 5, reserved families or retired test data.

## 1. Question and arms

Can IMG find more weak Bragg centers at a comparable false-positive burden when its third input channel carries a
probe correlation of the measured frame? The design separates a fixed filter, the effective convergence angle and
any extra information in the actual vacuum probe.

| Arm | Input (channels 1, 2, 3) | Training | Question |
|---|---|---|---|
| IMG | X1, X2, X3 | reused h0/h1 after parity (§7) | baseline |
| IMG-Fixed | X1, X2, Z(M, P_fixed) | new, h0/h1 | can generic filtering help? |
| IMG-Angle | X1, X2, Z(M, P_angle) | new, h0/h1 | does the acquisition angle help beyond fixed filtering? |
| IMG-Matched | X1, X2, Z(M, P_matched) | none: IMG-Angle weights (B2 only) | does the actual probe help beyond the angle? inference-time swap |
| D-cal | X1, X2, Z(M, P_nominal) on `alpha105_E` | none: IMG-Angle weights | kernel sensitivity only (diagnostic) |

Seeds: h0 = probe 17 / order 29, h1 = probe 19 / order 31 (IMG's). Every ordinary arm has two seeds and six
conditions.

## 2. Data and reproducibility

- **Measured frame M.** `dataMeas[:, :, depth_index]` of the view's own stack (256 × 256). `clean`: the clean plane.
  Counted conditions: the original keyed realization,
  `key_rng("physical-transfer-evaluation", 20261209, condition, logical_id)` with
  `count_frame(plane, probe_sum, 3776776.235382502, rng)`, where `probe_sum` is the original view's own `dataProbe`
  sum (manifest = file). The dose is the archived float `3776776.235382502` (1A provenance), recomputed by
  `dose_quantile` and required equal. This is the realization that produced IMG's input
  ([physical_transfer_data.py L166–176](../../../../src/dinoexplora_pilot/v2/physical_transfer_data.py)).
- **What a kernel may change.** Only channel 3 of the non-IMG arms. The measured image, noise draw, masks, labels,
  targets, decode mask (effective angle) and dose never depend on the kernel. IMG's input X = `views.preprocess(M)`
  is preserved bitwise; channels 1–2 of every arm equal X1–X2 bitwise.
- **Frames.** Training: the 1,575 clean frames of the pinned probe frame table (split `train`, 21 V1 families), in
  sorted `frame_id` order. Development: the same 525 frames of 7 open families in each of `clean`,
  `nominal_counted`, `defocus_p_B`, `defocus_m_C`, `astig_D`, `alpha105_E`, in 1A frame order.
- **Held-out data.** Every V1 manifest read filters `split in (train, validation)`. Fresh validation and test
  families and retired V1 test rows are never loaded.

## 3. Channel 3

**Correlation (r1 §5.2, unchanged).** C(M, P) = `v2.controls.hybrid_response(M, P)` in float64:
K = ifftshift(P / ΣP); c = FFT2(M)·conj(FFT2(K)); C = Re IFFT2(c / max(|c|, tiny)^0.15). Circular; detector pixel
(128, 128) is the FFT origin.

**Kernels (r1 §5.3, unchanged).**

- **Library.** One template per effective semiangle key, from the training split only: 1.00/2.00/4.00 mrad from the
  training baseline stacks; 1.05/2.10/4.20 mrad from the training `alpha105_E` stacks. Template = the `dataProbe` of
  the first stack in sorted (`family_id`, `uuid`, `path`) order at that key. A view's key is its
  `semiangle_effective_mrad`, matched to exactly one library key within 1e-9 mrad; a missing key stops the run (B0).
- **P_fixed** = the 2.00 mrad template (the same array) for every frame.
- **P_angle** = the template at the view's key. On 2 mrad training frames P_angle = P_fixed.
- **P_matched** = the evaluated view's own `dataProbe` (same stack and probe key as its `dataMeas`).
- **P_nominal** (D-cal) = the template at the view's `nominal_alpha_mrad`, used on `alpha105_E` in place of P_angle.

**Calibration.** The effective angle is treated as known in simulation (1.05/2.10/4.20 mrad on `alpha105_E`). D-cal
keeps the effective-angle decoder mask and changes only the kernel: it tests kernel sensitivity, not calibration. An
experimental calibration of α_eff remains unverified and is a missing input.

**Scaling T (r1 §5.4, unchanged).** Z = asinh(C/s)/a, cast once to float32. s = median |C| and a = RMS of
asinh(C/s), both over every pixel of the pooled clean training responses {C(M_i, P_fixed)} ∪ {C(M_i, P_angle)},
i = 1…1,575: 3,150 maps in float64, the identical 2 mrad pairs counted twice. s and a are computed once from training
inputs before any development frame is read, written to the receipt, and used for every arm, condition, D-cal and
swap. The run stops (B0) unless s and a are finite and > 0 and every C and Z is finite. No clipping.

## 4. Run order (what is read when)

| Step | Reads | Writes | Gate |
|---|---|---|---|
| 0 Pins | freeze, configuration, snapshots, manifests, implementation digests | `plan.json` | any mismatch: B0 (failure record) |
| 1 Fixtures | synthetic arrays only | `fixtures.csv` | any failure: B0 |
| 2 Label-free audit | probe frame table (identity columns), V1 manifest (train/validation), challenge manifest, 1A frame tables (identity columns), HDF5 stacks | `audit/`, **sealed** `audit/branch_receipt.json` | branch rule §6 |
| 3 Parity | production inputs (labels allowed now), 3A/3C fit records, archived states and candidates | `parity/` | §7: integrity failure stops |
| 4 Fits | training inputs and targets | `heads/` | — |
| 5 Fit check | — | `fit_check.json` | 25-update replay equal |
| 6 Predictions | e050 states | `candidates/`, `aliases.csv`, latency | — |
| 7 Scoring | candidates, references | `partitions/` | unchanged scorer |
| 8 Operating analysis | partitions, candidates | `operating/`, `coverage/` | replay r3 parity per partition |
| 9 Summary | evidence | tables, `decision_inputs.json`, `REPORT.md` | three conclusions §11 |

**Before the receipt is sealed** no target, reference, label, prediction, candidate, checkpoint or outcome column is
read. The 1A frame tables and the probe frame table are read with an explicit identity column list. **The receipt
is sealed before any fitting**, including the parity prefix replay. The receipt's single branch applies to the whole
run and is never changed after outcomes.

## 5. Label-free input audit

### 5.1 Populations

T = 1,575 training frames. D_c = 525 frames of condition c (six populations). Library stacks: 21 per training key.
Aberration-free development stacks: 21 nominal (`clean`/`nominal_counted` share them) and 21 `alpha105_E`.

### 5.2 Metrics (all in float64)

- **Kernel level.** Unit-sum kernels K = P/ΣP (unshifted). rel L2(Ka, Kb) = ‖Ka − Kb‖₂ / ‖Kb‖₂, b = the reference
  (template). Pearson r over all 65,536 pixels. Radial profile: mean of K over pixels in 0.5 px bins of distance from
  (128, 128); r50 = the first radius at which the profile falls to half its maximum, by linear interpolation between
  bin centres. Centroid offset = ‖ΣK·(row, col) − (128, 128)‖₂.
- **Response level** (reported only, no branch role). Per frame on the same M: rel L2 of C(M, Pa) − C(M, Pb) over all
  pixels and inside the effective-angle geometric mask; Pearson r.
- **Final-channel level.** Per frame on the same M, the float32 channel-3 tensors Za and Zb: `torch.equal`
  (bitwise), max |Za − Zb| and rel L2 = ‖Za − Zb‖₂ / ‖Zb‖₂ over all 65,536 pixels (float64 accumulation), b = the
  reference arm named second in the comparison. A zero denominator is invalid input (B0).
- **Percentile convention.** p95 = `numpy.percentile(values, 95)` with linear interpolation over the population's
  frames (or stacks); max = `numpy.max`. Each population is classified separately.

### 5.3 Tolerances and classes (V3.8 decision "Audit")

| Name | Value |
|---|---|
| τ_round | max rel L2 ≤ 1e-5 |
| τ_info | p95 rel L2 ≥ 1e-2 |
| r50 | within 0.5 px of α/(λ·dq), λ from the manifest energy (relativistic), dq from `q_step_inv_A` |
| centroid | ≤ 0.05 px |

Classes, first match wins: **identical** (every member bitwise equal), **redundant** (max ≤ τ_round),
**distinguishable** (p95 ≥ τ_info), **ambiguous** (anything else; reported and treated as not distinguishable for
any claim). Equal probe sums alone never establish equality.

### 5.4 Audit items and how each drives the branch

| ID | Level | Population | Comparison (a vs reference b) | Drives |
|---|---|---|---|---|
| A1-ch | final | T and every D_c | channels 1–2 of each arm = X1–X2; IMG input = X | any difference: B0 |
| A1-tmpl | kernel | 21 stacks per training key | stack probe vs template | not identical/redundant at any key: B0 |
| A1-train | final | T | Matched vs Angle | not **identical**: B3 |
| A2 | final | T at 1 and 4 mrad (1,050 frames) | Angle vs Fixed | not distinguishable: B4 |
| A3 | final | each D_c | Matched vs Angle | distinguishable in ≥ 1 condition: B2 candidate |
| A4 | kernel | 21 nominal + 21 `alpha105_E` development stacks | own probe vs template at its key | must be identical/redundant for B2 |
| A5a | final | D_`astig_D` | own probe vs the `astig_D` probe of the next specimen (cyclic in sorted `family_id`) at the same nominal angle | must be identical/redundant for B2 |
| A5b | final | D_`defocus_p_B` and D_`defocus_m_C`, each | own probe vs the opposite-sign defocus view's probe of the same logical frame | both must be identical/redundant for B2 |
| A6 | input | every counted D_c | preprocess(M) vs the production `evaluation_images` input, bitwise | any difference: B0 |
| A7 | final | D_`alpha105_E` | Nominal vs Angle (D-cal) | reported (expected distinguishable) |
| A8 | values | all | finite C and Z; s, a finite > 0; 16 keyed frames recomputed bitwise; share of \|Z\| > 10 | failure: B0 |
| A9 | geometry | every template | r50, centroid | failure: B0 |
| A10 | integrity | inputs | splits ⊂ {train, validation}; 21 + 7 disjoint families; 1,575 / 525 frames; manifest and challenge digests; every stack file SHA-256 = manifest | failure: B0 |

The response-level metrics are descriptive. Only the kernel, input and final-channel items above decide the branch.

### 5.5 Receipt

`audit/branch_receipt.json` follows [receipt_schema.json](receipt_schema.json). It holds the freeze and
implementation fingerprints, every audit class with its max, p95 and n, s and a, the branch, the reasons, the fit
list, the partition IDs, the aliases and the primary contrast. Its SHA-256 is sealed in the `audit` step receipt
before step 3. A resume re-reads it and requires the same digest.

## 6. Branch rule (applied in order B0 → B3 → B4 → B2 → B1; one branch per run)

| Order | Branch | Evidence | Action and primary contrast | Fits | Logical evaluation partitions |
|---|---|---|---|---:|---:|
| 1 | B0 | failed pin, fixture, A1-ch, A1-tmpl, A6, A8, A9 or A10; a missing library key; data leakage | stop with a failure record; retain IMG | 0 | 0 |
| 2 | B3 | A1-train not identical | **stop for review** (disabled: no automatic six-fit expansion) | 0 | 0 |
| 3 | B4 | A2 not distinguishable | IMG-Fixed − IMG; the independent fit check uses IMG-Fixed h0 | 2 | **24** = 12 IMG + 12 Fixed (Angle and D-cal omitted) |
| 4 | B2 | A3 distinguishable in ≥ 1 condition and A4 identical/redundant and A5a, A5b identical/redundant | IMG-Matched − IMG (inference-time swap with Angle weights) | 4 | **50** = 38 B1 rows + 12 Matched |
| 5 | **B1 (expected)** | otherwise | IMG-Angle − IMG; IMG-Fixed included; no exposure-specific claim | 4 | **38** = 12 IMG + 12 Fixed + 12 Angle + 2 D-cal |

- **Leakage** means data-split or label leakage into an arm used by the run (an evaluation frame or family in
  training, a test row, a label or target as an input, P_matched read from anywhere but the view's own stack).
- When A3 is distinguishable but A4 or A5 fails, the branch is B1 and the receipt records "matched attribution
  withheld" with the failing item (generator difference or specimen-linked setting).
- **Aliases (B2, and any partition).** A partition is aliased to another only if its model weights and its complete
  evaluation tensors (all 525 frames, all three channels) are bitwise identical; it is then not rescored and inherits
  the other's evidence. Every alias is logged in the receipt and `aliases.csv`. All other rows are scored, including
  rows with small differences. The full physical composite is always retained.
- **Partition counts** are logical: an aliased partition counts once in its branch total.

## 7. Parity after the receipt (separate step)

| ID | Test | Exact inputs | Tolerance |
|---|---|---|---|
| P1 X parity | audit X equals the production inputs: training (`run.images["train"]`) and each condition (`load_inputs`) | 1,575 + 6 × 525 tensors | bitwise |
| R1 | training frame order `fingerprint(ids)` equals `order_sha256` of 3A `inputs.json` and 3C `inputs.json`; the rebuilt targets and constants equal 3A's record (`frames`, `order_sha256`, `s_train`, `pos_weight`, `S_pixels`, `B_pixels`, `S_mismatch_*`, `references_train`, `I_ref_floor`, `perfect_offsets_real_ok`, `probe_seed`, `order_seed`, `batch`, `optimizer`); `ro.start("IMG", seed)` digest equals `initial_state` and the recomputed e050 batch-order digest equals `batch_order["50"]` of 3A `heads/IMG/fit.json` (h0) and 3C `heads/IMG_h1/fit.json` (h1) | verified snapshots | exact |
| R2 | 25-update prefix replay of IMG h0 and h1: per-update `state_sha256` equals the snapshot `history.csv` | e050 fit history | exact |
| R3 | e050 inference replay of the saved IMG h0/h1 states on the six conditions: decoded candidates equal the snapshot `candidates/<fit>/e050/<condition>.parquet` | states + P1 inputs | bitwise |
| R4 | every reused partition file re-hashed against its snapshot `SHA256SUMS`; metric specification and scorer module digest equal; one reused partition rescored equal | 12 IMG partitions | ≤ 1e-12 |
| KA | the IMG operating rows recomputed in step 8 equal replay r3's `rules.npz` for every shared key (B25, B50, B100, B650, R050, END) | replay r3 snapshot | bitwise (NaN = NaN) |

A prefix replay alone cannot certify every training pixel; P1 and R1 carry that weight. Four-decimal report values
are display checks only.

**Integrity failures stop the run** with a failure record: a bad digest, wrong order, changed scorer, a count or
input mismatch, or any unexplained parity failure. **Reuse limitation (predeclared).** If, and only if, R2 or R3
fails while P1, R1, R4 and the GPU type check pass, and the run's approval explicitly enables
`stage03d.img_reuse_limitation.allow_refit` (default `false`), IMG h0 and h1 are refitted together in the job
(+2 fits, +12 partitions, about +0.35–0.4 A100-h) and the refits replace the archive for every contrast. Reused and
refitted IMG are never mixed. Otherwise the run stops.

## 8. Fits, predictions and scoring (r1 §5.5, §7, unchanged)

`readout.ImageHead` (56,516 parameters), 1,575 clean training frames, stage03a targets and losses, V1 FreshFit
AdamW, batch 64, 1,250 updates (50 epochs × 25), no augmentation, e050 checkpoint only, IMG's paired seeds and
order. Each new fit shares IMG's initial state and batch order. The independent fit check replays the first 25
updates of IMG-Angle h0 (B1, B2) or IMG-Fixed h0 (B4) and requires equal state digests. Decoding, NMS, refinement,
the effective-angle geometric mask and the inclusive 2 px radius are unchanged. Scoring uses the unchanged
Stage 3A full-partition scorer.

## 9. Evaluation and uncertainty

Same 7 open development families and 525 frames per condition. Physical composite = `defocus_p_B` 1/6,
`defocus_m_C` 1/6, `astig_D` 1/3, `alpha105_E` 1/3 inside every draw; `clean` and `nominal_counted` reported
separately. Unit of sampling: family. 2,000 pinned paired whole-family draws
(`reports/v2/physical_transfer/job_62941819/family_weights.npz`); within each draw the h0 and h1 paired differences
are averaged; 95% percentile intervals over draws 1…2,000 with undefined (NaN) draws excluded and counted. Reported:
points, intervals, both seed points, seven single-family values and undefined-draw counts.

## 10. Operating points, coverage and mechanism

- **Operating rules.** Replay r3 machinery unchanged: ranked greedy matching over all references before
  stratification, caps per arm/condition/seed/draw, whole tied-score groups, FP-only levels, every replicated frame
  counted, rate tolerance max(1, 0.002·B). Budgets **B50 (main development budget)**, B25 and B100 (sensitivity),
  B650 (diagnosis) and END (complete list); R050 (score ≥ 0.5) is reported as before. Development cutoffs are not
  deployable.
- **Rate matching.** A contrast is rate-matched at B when every paired cell (2 seed pairs × 4 physical conditions)
  has |rate difference| ≤ max(1, 0.002·B) at the point row and no cell is exhausted.
- **Common-TP localization.** MAE on references found by both arms at each arm's own per-draw cutoff
  (replay r3 matched coverage), with the common count and share.
- **Weakest-quarter coverage.** (a) Complete list: share of weakest-quarter references with any candidate within
  2 px = 1 − `END|all|cat_weak_generation`. (b) Equal count: for a pair of arms and frame f,
  K_f = min(K, L_left(f), L_right(f)) with K ∈ {100, 800} (diagnostic) and K_f = min(L_left(f), L_right(f)) (the
  paired per-frame minimum, decisive); a reference is covered when a candidate of rank < K_f lies within 2 px
  (candidates in stored rank order: float32 score descending, ties by decoder rank). Pooled share per draw =
  Σ multiplicity × covered / Σ multiplicity × references, as for recall; truncated frames and candidates are counted.
  (c) One-to-one weakest-quarter recall at B50.
- **Transitions.** Recovered (found by the arm, not by IMG), lost and both/neither at B50 (point row), by angle and
  by overlap bin of d_nn / (2 r(α_eff)): [0, 1), [1, 1.5), [1.5, 2), [2, ∞), with d_nn the nearest other reference in
  the frame and r(α) = α/(λ·dq). Spurious peaks: retained FP per frame at B50 by angle.
- **Figures (predetermined).** Matched-FP recall curves (5–1,000 FP/frame, log axis), composite and per angle, seed
  means. Crops: rows and columns [64, 192) of four `nominal_counted` frames: for each of 1, 2 and 4 mrad the frame with
  the smallest sha256(`"stage3d-figure-r1|" + logical_id`), and the crowded 4 mrad frame with the most A7 references
  (ties by the same hash), with recovered, lost and spurious centers at B50.
- **Latency** (descriptive): preprocess, numpy float64 correlation, torch float64 GPU correlation, T, IMG forward
  and decode; batch 1 and 64; median and p95 over the 525 clean frames after 3 warm-ups.

## 11. Three separate conclusions (V3.8 §4)

Each is computed for every "arm − IMG" contrast; the branch's primary contrast decides. Bounds are on paired
differences; "LB"/"UB" are the 95% interval bounds.

**1. Overall detection (r1 §8.2, all eight criteria).** ADVANCE requires: (1) composite frame-balanced linear IR-AP
at 2 px gain ≥ +0.010; (2) both seed differences > 0; (3) LB > 0; (4) AP LB > −0.010; (5) B50 weakest-quarter recall
LB > −0.03; (6) B50 strongest-tenth recall LB > −0.03; (7) B50 common-TP MAE difference UB < +0.05 px; (8) B50
rate-matched and unexhausted. NO_MEANINGFUL_GAIN when the IR-AP UB < +0.010. INCONCLUSIVE otherwise.

**2. Practical intensity-weighted benefit.** At B50: PRACTICAL_GAIN when the intensity-weighted recall gain
≥ +0.03, both seeds > 0, LB > 0 and B50 rate-matched and unexhausted; NO_PRACTICAL_GAIN when the UB < +0.03 with rates
matched and unexhausted; UNRESOLVED otherwise. The same label is reported at B25 and B100 (sensitivity). This
conclusion is independent of the IR-AP screen.

**3. Weak-peak recovery.** WEAK_RECOVERY when all three weakest-quarter gains (§10 a, b, c) have LB > 0, with (c)
requiring B50 rate-matched and unexhausted; NO_WEAK_RECOVERY_SHOWN otherwise. K = 100 and 800 are diagnostics. IMG's
B50 weakest-quarter recall is about 0.0426, so passing the −0.03 safeguard alone allows a substantial loss.

**Recommendation.** Keep IMG if the primary is not ADVANCE. A replacement is recommended **for weak peaks** only when
the recommended arm passes both the overall and the weak-recovery rules against IMG; an overall gain without weak
recovery is reported explicitly as such. Secondary contrasts are interpreted only after a primary ADVANCE
(gatekeeping); a secondary never replaces a failed primary.

| Branch / outcome | Recommendation |
|---|---|
| primary not ADVANCE | retain IMG |
| B1 ADVANCE and C3 supported | IMG-Angle (angle benefit attributed) |
| B1 ADVANCE, C3 not supported, C2 meets every overall criterion | the simpler IMG-Fixed |
| B1 ADVANCE, C3 not supported, C2 not ADVANCE | IMG-Angle; angle versus filtering unresolved |
| B2 ADVANCE, C5 and C6 supported, A4/A5 valid | IMG-Matched as an inference-time swap (simulation only) |
| B2 ADVANCE otherwise | read as B1 with C1 as the gatekept overall label |
| B4 ADVANCE | IMG-Fixed |

Contrasts: C1 Angle − IMG, C2 Fixed − IMG, C3 Angle − Fixed, C4 Matched − IMG, C5 Matched − Fixed, C6 Matched − Angle,
D-cal = D-cal − Angle on `alpha105_E` (diagnostic, never a matched claim). **Support** = IR-AP LB > 0 and both seed
points > 0. Angle attribution needs C3 support; Matched attribution needs C5 and C6 support and a valid same-angle
control (A4, A5). Lack of a significant increment leaves attribution unresolved. All conclusions are limited to the
simulated single-dose A7 task on the reused families.

## 12. Known answers

V8: the reused IMG h0/h1 operating rows equal replay r3's `rules.npz` at full precision (KA above). Display check
only: B50 weakest-quarter recall 0.0426, intensity-weighted recall 0.3057, strongest-tenth 0.3602, precision 0.5236,
MAE 0.7397 px; END weakest-quarter recall 0.3752 at 1,374.6 FP/frame (replay r3 REPORT, 4 decimals).

## 13. Failure handling

| Failure | Detected by | Handling |
|---|---|---|
| pin, digest, manifest, fixture, leakage, invalid input | step 0–2 | B0: failure record, stop |
| template not unique, wrong angle mapping or FFT origin | A1-tmpl, A9 | B0 |
| counted frame not the original realization | A6, P1 | B0 / stop |
| degenerate T | A8 | B0 |
| Matched training input differs from Angle's | A1-train | B3: stop for review |
| generator mismatch or specimen-linked probe field | A4, A5 | no matched claim; B1 |
| IMG reuse parity | P1, R1–R4, KA | stop; refit only under the predeclared limitation |
| gain only from longer lists | equal-count coverage, rate matching | no weak-recovery conclusion |
| harm to strong peaks or localization | criteria 6, 7 | no ADVANCE |

## 14. Resources (planning; no allocation authorized)

One A100-SXM4-40GB (`gpu&hbm40g`, needed for R2/R3), 32 CPUs, QOS `shared`, account **m5483_g**, wall limit 3 h 30
min. The replay's one-time CPU `m5483` exception has expired and is not used. Estimates are refreshed in the V3
status handoff for this freeze (B1 expected about 1.35–1.8 A100-h; worst plausible B2 with the refit about 2.4).

## 15. Independent verification (branch-aware)

A checker that never imports `dinoexplora_pilot` runs in the job before sealing.

| ID | Check | Branches |
|---|---|---|
| V1 | pins and input digests; manifest reads filtered; no fresh family or test row | all |
| V2 | independent correlation, T, count draw and key derivation; Z of 64 keyed frames per condition and 64 training frames per trained arm within 1e-6 of production; M digests equal | all with a receipt |
| V3 | audit classes recomputed from the stored metrics; branch, fit list, partitions and aliases rebuilt from the receipt | all |
| V4 | the 25-update fit-check record (Angle h0, or Fixed h0 in B4) and its batch order recomputed | B1, B2, B4 |
| V5 | two keyed partitions re-matched and re-scored from stored candidates | B1, B2, B4 |
| V6 | primary contrast and interval recomputed by a separate path (1e-12) | B1, B2, B4 |
| V7 | one arm-condition's B50 row recomputed with the replay checker | B1, B2, B4 |
| V8 | known-answer rows | B1, B2, B4 |
| V9 | the three conclusions and the recommendation rebuilt by rule | B1, B2, B4 |

B0 and B3 runs verify V1–V3 and the stop record only. After the job the agent copies the evidence to a read-only
`verified_<host>_<UTC>` snapshot, re-runs the checker and records the five handoff fields; Iman re-runs the notebook.

## 16. Limits

Simulated data, one dose, seven reused development families, A7 reference heights; an ideal soft-aperture probe
without detector point-spread, aperture irregularity, ellipticity, descan or partial coherence; two seeds (intervals
conditional on them); center detection only; development cutoffs; any matched-probe result simulation-only.
