# Stage 5A proposal r1 · Independent validation of the DINO SSL result

**Design only · 2026-12-19 · git `7beb229` (evidence baseline `2347768`) · prompt
[`V3_9_Stage_5A_Readiness.md`](../../../../prompts/V3_9_Stage_5A_Readiness.md) (sha256 `e6ec1269…1680`)**

This proposal authorizes nothing. No reserved data was opened, nothing was generated, loaded, fitted or scored,
and no job was submitted. The companion files are the [development summary](DEVELOPMENT_SUMMARY.md), the
[draft lock](validation_lock.DRAFT.json) (`DRAFT_NOT_AUTHORIZED`) and the [inventory](inventory.json), which
holds every check, digest and calculation quoted here. Inventory checks: 47 PASS, 0 FAIL, 4 INFO.

## 1. Recommendation: proceed with the design, and decide the thresholds first

**Proceed:** approve this design for implementation as the master's bounded-negative confirmation route (§ 8.8,
last bullet). The reasons:

- **Low cost.** The three jobs are estimated at about 2.1–3.4 A100-h in total, against the spend recorded
  on Stages 3B, 3C-1 and 3D together (0.82 + 5.84 + 1.03 = 7.7 A100-h).
- **Useful power.** With 14 fresh families and spread like development, the planned contrast separates
  +0.010 from the development estimate (+0.0021) with ≥ 95% probability (§ 5).
- **Nothing else is needed.** It uses only the archived models: no refit, no tuning, no new training.
- **It answers the open question.** The negative result rests on seven families that also informed every V3
  design choice. Whether it holds on materials that never influenced development is still open.

**Main cost of proceeding:** the 14 fresh-validation families become used. After Stage 5A they cannot serve as
independent validation for any later detector choice informed by these results. A new IMG-derived candidate
aimed at weak peaks is the most likely example. The 28 fresh-test families stay sealed either way.

**Defer** is the reasonable alternative if Iman expects to propose such a candidate soon. In that case the 14
families would be worth more as that candidate's validation set. The development conclusion then stays a
development conclusion. **Stop** is not recommended: the proposed design is cheap and the question is not
answered by development evidence.

## 2. Question and scope

> On 14 fresh material families that never influenced development, does the archived physical SSL u500 recipe
> improve Bragg-center detection by at least +0.010 composite IR-AP over original DINO under the identical
> H1/e020 readout, with each encoder's own archived head?

- **Tested:** the archived encoders and heads, unchanged. The materials are unseen; optics and dose are the
  same as development. The challenge conditions are the five optical settings used for SSL views, so this tests
  material generalization, not optical generalization.
- **Not tested:** refits, tuning or winner selection. Also excluded: hybrids, probe channels, H2, alternate
  budgets, unseen optics (extension E1, § 13), end-to-end fine-tuning, experimental data, diffuse order and
  dose response.
- **Independence:** only the 14 `fresh_validation` families of cohort `v2-cohort-v2` (2 per crystal system).
  The 7 open development families and the 14 retired V1 test families are excluded. The 28 fresh-test families
  stay sealed.

## 3. What could change the conclusion

| Validation outcome | Meaning for the DINO conclusion |
|---|---|
| **NO_MEANINGFUL_GAIN** (U < +0.010) on valid evidence | The bounded negative holds on independent materials **for this protocol**. The development summary's scope limits remain. |
| **INCONCLUSIVE** (U ≥ +0.010 without ADVANCE) | Independent evidence cannot exclude a +0.010 gain. The development reading stands as development-only. Larger fresh-family spread is the likely cause (§ 5). |
| **ADVANCE** (all of A1–A11) | Contradicts development. It requires weighted recall at op 0.5 to rise by ≥ +0.03, against −0.0058 [−0.0101, −0.0030] in development, so it is implausible. It would trigger a separate final-test lock, never an automatic test. |
| **INVALID** (an integrity gate fails or a row is missing) | No reading. The design is repaired under a new protocol version. |
| Identity finding (e.g. a fresh family linked to a project 17 or V1–V3 selection record) | Stop before scoring. The independence claim is void until Iman decides. |

This design cannot change the untested scope items listed in § 2. The development tables are not revised by
any validation result. They stay as recorded and are reported beside the validation tables, never pooled.

## 4. Design

**Detectors (12 archived instances, each with its own head):**

- **DINO:** original, physical s0/s1 and Poisson-only s0/s1, each read at block 2 by its own H1/e020 (primary)
  and H0/e050 (historical) head. That makes 10 instances. Heads use seeds 17/29 from Stages 3A and 3B.
- **IMG:** IMG_h0/e050 (seeds 17/29, Stage 3A) and IMG_h1/e050 (seeds 19/31, Stage 3C), 2 instances.

**Inputs:** 1,050 frames per condition, from 14 families × 3 nominal angles (1/2/4 mrad) × 25 depths, with no
subsampling. There are six conditions:

- clean and nominal counted, from the existing field-0 fresh-validation stacks;
- the four physical conditions, defocus_p_B (weight 1/6), defocus_m_C (1/6), astig_D (1/3) and alpha105_E
  (1/3), which must be generated (§ 7).

Counts use the development realization, `key_rng("physical-transfer-evaluation", 20261209, condition,
logical_id)` at 3.78 × 10⁶ e⁻/frame. Labels are A7 at each view's effective semiangle.

**Matrix:** 12 detectors × 6 conditions = **72 rows** (`5A-R01` … `5A-R72`), each `PENDING_NOT_RUN`, with
pinned head and encoder digests. That is 75,600 detector-frame evaluations.

**Comparison hierarchy (gatekeeping):**

| Order | Comparison | Role |
|---|---|---|
| 0 | Integrity: identity receipt, generation seal, development parity, 72/72 rows | Gate; otherwise INVALID |
| 1 | physical − original, H1/e020, composite IR-AP, seed-paired | **Primary** |
| 2 | AP, weakest quarter, weighted recall, clean, nominal counted, localization (same contrast) | ADVANCE requirements |
| 3 | physical − Poisson-only, H1/e020 | Read only if the primary is ADVANCE |
| 4 | Poisson-only − original, H1/e020 | Adaptation only; reported |
| 5 | H0/e050 contrasts | Historical, descriptive |
| 6 | IMG_h0 and IMG_h1 absolute scores; IMG − original | Benchmark gap; not an SSL effect |
| 7 | 50 FP/frame practical use (development-locked cutoffs) | Separate label |
| 8 | Per condition, per angle, label-matched B25/B50/B100 curves, system-stratified sensitivity | Descriptive |

**Decision function:** `stage1_reading` (`src/dinoexplora_pilot/v3/stage03b.py` lines 196–260), unchanged
for A1–A7 and extended by A8–A11:

| ID | Requirement | Value | Status |
|---|---|---|---|
| — | NO_MEANINGFUL_GAIN if primary U < | +0.010 | locked (3B) |
| A1–A3 | primary estimate ≥ +0.010, both seeds > 0, L > 0 | | locked (3B) |
| A4 | AP L > | −0.010 | locked (3B) |
| A5 | weakest-quarter recall at op 0.5, L > | −0.03 | locked (3B) |
| A6–A7 | weighted recall at op 0.5: estimate ≥ +0.03 and L > 0 | | locked (3B) |
| A8 | clean IR-AP, L > | −0.010 | **proposed, pending Iman** |
| A9 | nominal counted IR-AP, L > | −0.010 | **proposed, pending Iman** |
| A10 | common-TP MAE at op 0.5, composite, U < | +0.05 px | **proposed, pending Iman** |
| A11 | common-TP coverage, every seed and condition | ≥ 0.8 | **proposed, pending Iman** |

A8–A11 can only block ADVANCE. They cannot turn a NO_MEANINGFUL_GAIN into anything else. Any undefined
decision quantity gives INCONCLUSIVE, and no draws are added.

**Practical use:** 12 fixed score cutoffs at a composite 50 FP/frame, calibrated on the 7 development families
in job 5A-1. Each cutoff sits on a distinct score and never splits a tied block. They are applied unchanged to
validation and reported under a separate label. Label-matched curves on validation are descriptive and are
never called deployable.

**Resampling:** families are the unit and are resampled whole, with identical multiplicities across arms, seeds,
angles, depths and conditions. Pooled metrics are recomputed inside each draw. Seed differences are averaged
inside each draw. Intervals are the 2.5/97.5 percentiles.

- **Primary matrix:** purpose `v3-stage05a-fresh-validation-r1`, seed 20261219, 2,000 multinomial draws, row 0
  all ones, then 14 single-family indicator rows. The columns are the 14 family IDs sorted ascending, from the
  identity receipt. The weights are already drawn and pinned: sha256 `bfa2e20e…8ba8`.
- **Sensitivity matrix:** stratified by crystal system (two picks per system), sha256 `47c70a5b…b31d`. It is
  descriptive, with a Rao–Wu rescaled interval beside it.

The draw count and seed are fixed, and nothing is re-run with more draws.

## 5. Statistical feasibility

The development primary is +0.002132. Its seven-family bootstrap SD is 0.001526, and its half-width is
0.00292, asymmetric: +0.00215 above, −0.00369 below. The table assumes the fresh families' contrast SD equals
k × development × √(7/n), with a normal approximation. Probabilities are P(NO_MEANINGFUL_GAIN), except the last
column, which is P(A1 and A3 hold).

| Families | Spread k | Half-width | Expected U if true = dev | 80% MDE | P(NMG \| true +0.0021) | P(NMG \| true +0.005) | P(NMG \| true +0.010) | P(primary meets \| +0.010) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 7 (development) | 1 | 0.0030 | +0.0051 | 0.0043 | 1.00 | 0.91 | 0.025 | 0.50 |
| **14** | **1** | **0.0021** | **+0.0042** | **0.0030** | **1.00** | **1.00** | **0.025** | **0.50** |
| 14 | 2 | 0.0042 | +0.0064 | 0.0061 | 0.95 | 0.64 | 0.025 | 0.50 |
| 14 | 3 | 0.0063 | +0.0085 | 0.0091 | 0.68 | 0.34 | 0.025 | 0.50 |
| 14 | 4 | 0.0085 | +0.0106 | 0.0121 | 0.45 | 0.21 | 0.025 | 0.50 |
| 28 (reference only) | 1 | 0.0015 | +0.0036 | 0.0021 | 1.00 | 1.00 | 0.025 | 0.50 |
| 28 (reference only) | 4 | 0.0060 | +0.0081 | 0.0086 | 0.73 | 0.37 | 0.025 | 0.50 |

- **Known-answer check:** the prompt's illustration reproduces. 0.00292 × √(7/14) = 0.00207, and at 4× the
  upper bound is ≈ +0.0104.
- **The decisive unknown is the fresh-family spread.** The 14-family U stays below +0.010 for spread up to
  about **3.7×** development (SD basis; 3.8× on the half-width basis). At 28 families the limit is 5.3×. The
  seven-family SD is itself uncertain by about ×0.64–×2.2 (chi-square, 6 df), before any extra heterogeneity
  across seven crystal systems.
- **Error control:** if the true gain is +0.010, a false NO_MEANINGFUL_GAIN occurs in 2.5% of repetitions by
  construction of the upper bound. If the true gain equals the development estimate and spread is ≤ 2×,
  NO_MEANINGFUL_GAIN is returned in ≥ 95% of repetitions. At 4× spread, INCONCLUSIVE becomes the more likely
  outcome (55%).
- **ADVANCE is not a realistic outcome.** Development weighted recall at op 0.5 is −0.0058, with SD 0.0019 at
  7 families and an expected half-width of 0.0027 at 14. A6 needs a gain of +0.03.
- **Secondary precision at 14 families (half-width, k = 1):**

  | Contrast | Development estimate | Half-width at 14 families |
  |---|---:|---:|
  | Poisson-only − original | +0.0027 | ±0.0021 |
  | physical − Poisson-only | −0.0006 | ±0.0002 |
  | AP | +0.0013 | ±0.0010 |
  | weakest quarter | −0.0126 | ±0.0013 |
  | clean | −0.0007 | ±0.0028 |
  | nominal counted | +0.0009 | ±0.0020 |

- **Why 14, not 28:** the 28 families are the one-time final test. Using them now would spend the final test
  on a comparison that development already reads as negative.
- **Limits:** the intervals are conditional on the two SSL seeds and do not cover seed-to-seed variance. Frames
  inside a family are correlated, and only the family is treated as independent. The normal approximation is
  rough at 7 families.

## 6. Checkpoint availability

Full-byte verification: each file was hashed by streamed SHA-256, without deserialization. No checkpoint was
loaded.

| Artifact | Files | Result |
|---|---:|---|
| DINO heads H1/e020 and H0/e050: Stage 3A original; Stage 3B physical s0/s1, Poisson-only s0/s1 | 10 | Present, ~1.19 MB each. File digests match the fit receipt, the verified snapshot manifest and the prompt prefixes. Folders are read-only. |
| IMG_h0/e050 (3A), IMG_h1/e050 (3C) | 2 | Present; digests match receipt and manifest. |
| Original DINOv3 ViT-S/16 weights (`12_DINO/weights/…-08c60483.pth`) | 1 | Present, 86.5 MB. File `08c60483…`; state digest `8c03a861…` recorded. |
| SSL encoders u500 (`outputs/runs/v2/physical_transfer/job_62941819/{physical,poisson_only}_s{0,1}/encoder_500.pt`) | 4 | Present, 88.7 MB each. File digests match V2 `encoders.json` (`831433bd…`) and `snapshots.json`. |
| Snapshot manifests (1A, 3A, 3B, 3C, replay r3, 3D) | 6 | SHA256SUMS digests equal their recorded pins. Member files are checked by manifest only, except the 12 heads. |
| DINOv3 code | — | Commit `6876159a…` matches the README pin. |

Tensor-state digests are copied from receipts here. Re-deriving them requires loading, which is deferred to job
5A-1 (check P-3).

**Risk:** the four SSL encoders are group-writable (`rw-rw----`) on `$SCRATCH`, which is not backed up and is
purgeable. Copying them into a read-only verified folder before implementation would protect the only copies.
That is a small file copy, not done in this session.

## 7. Missing inputs and generation (priced, not started)

The V2 bulk job 62815247 produced the fresh-validation field-0 stacks at baseline optics only. By record that is
42 stacks and 1,050 labelled views, verified 26/26 on 2026-12-07; their presence was not re-checked here. The
four physical challenge conditions were never generated for these families.

Job 5A-2 would generate them with the development recipe (`generate_challenge`, `physical_transfer_data.py`
lines 90–127):

- **Recipe:** V1 generator, master seed 20261129, quartet draw 0, rho 0.95. Fields 1 (defocus ±), 2 (astig_D)
  and 3 (alpha105_E), each with its own frozen-phonon salt.
- **Volume:** 42 fields, 168 stacks, 4,200 views, ≈3.35 GB of stacks (≈3.5 GB with labels and manifests).
- **Location:** written under the V3 data root (`…/dinov3_explora_physical_views_v3/stage05a/fresh_validation_challenge_r1`).
- **Integrity:** the challenge geometry equals the nominal field, the atomic field is never reused, alpha105_E
  uses 1.05 × the nominal angle, and A7 labels are computed at the effective angle. Stack digests are sealed
  before any model reads them.
- **Isolation:** a new, role-locked loader requires the identity receipt. No development loader, manifest or
  cache is pointed at reserved data.

## 8. Jobs and cost (estimates; none launched)

Each job runs on `gpu_shared` with one A100-SXM4-40GB (`gpu&hbm40g`) and 32 CPUs, under account `m5483_g`.
Each needs its own approval and launch by Iman.

| Job | Content | Reads reserved data | Wall | A100-h |
|---|---|---|---:|---:|
| **5A-1** development readiness | pins; bitwise candidate parity (12 detectors × 6 conditions, keyed panel); 12 development partitions re-scored exactly; tensor-state re-derivation; 50 FP/frame cutoffs on development; checker; seal | **no** | 18–28 min | 0.30–0.47 |
| **5A-2** fresh inputs | identity gate (fail-closed) → 168 stacks generated → labels → integrity → checker → seal; no model | yes (identity and stacks) | 18–32 min | 0.29–0.53 |
| **5A-3** evaluation | re-verify pins and seals; inference (5 encoders, 2 IMG); 72 partitions scored (60–91 min); localization; practical-use and descriptive analysis; decision; notebook; checker; seal | yes | 90–146 min | 1.50–2.43 |
| **Total** | | | ≈ 2.1–3.4 h | **2.1–3.4** |

- **Basis:**
  - Scoring: 0.46–0.48 min per 525-frame partition in 3B, 3C and 3D (74 partitions in 34.9 min, 109 in 50.1
    min, 26 in 12.6 min), scaled by 1.8–2.6× for 1,050 frames.
  - Generation: 1.24 s per stack at the development challenge rate, up to the bulk-measured 3.81 s per field.
  - Labels: A7 at 0.116–0.18 s per frame.
- **Peaks:** host 16–32 GB; GPU 27 GB during generation (CuPy pool) and 5–17 GB during inference. Evidence is
  ≈4–6 GB for 5A-3.
- **Contingency:** one failed and resumed 5A-3 adds 0.8–2.6 A100-h. For comparison, 3C needed three runs and
  5.84 A100-h against a 2.4–3.0 estimate; 3B matched its estimate exactly.
- **Not checked:** the `m5483_g` balance. Implementation time (code, fixtures, CPU tests) needs no GPU.
- **For reference only:** the 28-family final test is ≈3.5–5.5 A100-h (420 stacks, 151,200 evaluations).
  Extension E1 would add 0.25–0.45 A100-h.

## 9. Preflight checks deferred to approved jobs

These checks need the reserved role, registry or stack files, so none were run here. Every failure stops the
job before any stack or label is read, unless noted. The full text is in the draft lock under `deferred_checks`.

| ID | Job | Check |
|---|---|---|
| I-1 | 5A-2 | Cohort files hash to the V2 records: roles `62186802…43ce`, families `8984eb22…676e`, entity membership `26750223…be9a`, entities `6743e366…96ad4`. |
| I-2 | 5A-2 | Exactly 14 `fresh_validation` families, 2 per crystal system. |
| I-3 | 5A-2 | Zero shared key values or entity links with every other role group (V1 train, V1 validation, retired V1 test, expansion, orientation pools, fresh test). |
| I-4 | 5A-2 | Zero members in project 17's training split. Membership in its validation or test splits is recorded; any selection use there is reported to Iman before scoring. |
| I-5 | 5A-2 | No relative of the 14 in any V1/V2/V3 training, head-fit, calibration, threshold or selection record. |
| I-6 | 5A-2 | Retired V1 test families absent from every 5A manifest. |
| A-1 | 5A-2 | 42 field-0 stacks present with job 62815247 digests; 1,050 label records read through a role filter. Regeneration needs approval. |
| A-2 | 5A-2 | Generator version, backend and device of the field-0 stacks match development (recorded; Iman decides before scoring). |
| G-1, R-1 | 5A-2 | Generation integrity sealed; the loader refuses any stack without its sealed digest. |
| P-1–P-3 | 5A-1 | Bitwise candidate parity, exact metric parity (abs diff ≤ 1e-12) and re-derived tensor-state digests. |

## 10. Failure handling

| Event | Action |
|---|---|
| Identity gate fails | Stop before any reserved array is read; no verdict; a new grouping needs Iman's approval. |
| Field-0 stacks or labels missing or changed | Stop and report. Regenerating with the same recipe needs approval. Families are never substituted. |
| Generation job error | Resume the same registered run from its receipts. |
| Generation integrity fails | Stop before scoring; versioned repair; no outcome exists yet. |
| Development parity fails (5A-1) | Stop before validation; diagnose with development data only. |
| Required arm, head or partition missing | No verdict; no substitute seed, epoch or head. |
| Scoring or summary crash | Resume under the same plan fingerprint; completed steps are reused only if identical. |
| Checker fails after scoring | Keep the evidence and repair the checker only. A production change needs a versioned replay reported beside the original. |
| Engineering bug found after outcomes are seen | Versioned replay; both are reported; the corrected result is labelled post hoc; Iman decides. |
| Undefined decision quantity | INCONCLUSIVE; no extra draws. |
| Any reading, including ADVANCE | No automatic final test. |

## 11. Reporting and selection data

- Validation tables are reported separately from development tables and never pooled. All 72 rows, every
  contrast and every failure are shown with equal visibility.
- **Any change informed by validation turns the 14 families into selection data for that change.** That covers
  thresholds, readout, head, metric, family exclusion and analysis. The changed protocol gets a new ID and
  cannot be called independent.
- Simulation, single dose, seen optics and two SSL seeds are stated with every result.
- Once IMG is scored on these families, they are no longer independent for any later IMG-derived selection.

## 12. Future independent verification and preserving the final test

The 28 fresh-test families stay unmaterialized and unlabelled during Stage 5A. They are the only remaining
independent verification set, and they are used once.

| 5A reading | Final test |
|---|---|
| NO_MEANINGFUL_GAIN | Not spent on this comparison. Kept for a future, separately locked candidate. |
| INCONCLUSIVE | No automatic escalation. Iman decides whether the same locked comparison merits the one-time 28-family test. |
| ADVANCE | A final-test lock (models, inputs and rules unchanged from this lock) is written, hashed and approved before any fresh-test generation. |
| INVALID | Repair and re-validate under a new protocol version; the final test is untouched. |

Nothing learned on validation is tuned into a model or rule that is later tested on the 28 families. A
validation run (5A-1 to 5A-3) and a later one-time final test each need separate approval.

## 13. Extension E1: unseen optics (not proposed for this lock)

E1 would add one optical setting absent from the SSL views (e.g. threefold astigmatism), chosen and locked
before any validation outcome. It would cover 14 families × 3 angles and 12 partitions, and would be
descriptive, outside the primary comparison, at +0.25–0.45 A100-h. It is listed so it can be added before the
lock is activated. It cannot be added afterwards.

## 14. Readiness

**Verdict:** the design is statistically feasible and all 17 checkpoints are available and byte-verified. It is
**not ready to execute.**

**Blockers, in order:**

1. **Iman's approval** of the design and of the proposed values A8–A11, and the proceed-or-defer choice.
2. **Stage 5A code is not written:** role-locked loader, identity gate, generation wrapper, calibration,
   decision extension, independent checker, notebook section and launchers. Fixtures and CPU tests follow.
3. **Job 5A-1** (development only): parity, the 12 cutoffs and the tensor-state re-derivation.
4. **Job 5A-2:** identity receipt and the four challenge conditions (missing inputs).
5. **Issuing an active `validation_lock.json`** in a new folder, after 1–4, and job 5A-3.

**Unknowns:** stated explicitly in the draft lock under `unknowns`. They include the presence of the field-0
stacks today, the fresh family identities and any project 17 relation, generator parity, the cutoffs, the
re-derived state digests and the common-TP localization.
