# Stage 3C proposal r1: does frozen DINO add information to a competent image detector?

**Status: proposal only. Not approved, no 3C code, no job.** Written 2026-12-17 after the Stage 3B verification
(V3.4 amendment Section 3; `prompts/V3_4_Stage_3B_IMG_Stage_3C_Amendment.md`, sha256 `2f14c3ab…`). Approved and done:
Stage 3B, verified as `reports/v3/stage_03b/verified_job63389149/`. Everything below needs Iman's approval of a frozen
design and budget before any code or fit. The machine-readable form is `matrix.json` in this folder.

## 1. What 3A and 3B established (verified evidence)

All numbers are composite (physical_mean) frame-balanced linear IR-AP at 2 px on the seven open development families,
with 95% whole-family intervals.

- **The token readouts plateau near 0.22.** The best locked readout, H\* = H1/e020, reaches 0.2198 on the original
  encoder. All four archived SSL encoders reach 0.2217 to 0.2229 (Stage 3B).
- **SSL adds nothing meaningful under any locked readout.** Physical − original is:
  - +0.0021 [−0.0016, +0.0043] under H1/e020;
  - +0.0022 under H0/e020;
  - +0.0002 under H0/e050.

  All three readings are NO_MEANINGFUL_GAIN.
- **The offset branch helps every encoder equally.** H1 − H0 at e020 is +0.017 (7/7) for all five encoders. The
  matched-budget head-by-encoder interaction is −0.0001 [−0.0015, +0.0012]. A better token readout did not reveal a
  hidden SSL gain.
- **The SSL encoders change the angles slightly.** At 1 mrad they gain +0.004. At 4 mrad they lose −0.0036
  [−0.0083, −0.0009] (0/7). Their 4 mrad content margin does not change.
- **The encoder-free IMG is the strongest model.** IMG is a 56,516-parameter dilated FCN on the model input. It
  reaches 0.317 (e020) and 0.334 (e050).
  - At 4 mrad clean it beats H1/e020 by +0.21 (7/7), and its own-vs-control content margin is +0.238.
  - At 1 mrad it is not better (−0.012 to −0.025).
  - Its 4 mrad performance rises strongly from e020 to e050: 0.167 → 0.284 (clean).
- **The token FCNs (H3c/H3/H3m) overfit, so they cannot settle the question.** H3 squeezes 384 channels into 32 and
  then upsamples ×16 bilinearly. Their failure does not show that DINO tokens lack the information. Stage 2B found
  that at 4 mrad the median Bragg spacing (8.3 px) is about half the 16 px patch.

The open question (amendment 1, 3.1) is whether DINO adds task-relevant information *beyond* a competent
high-resolution image detector. The question is not whether DINO can be made to win.

## 2. Hypotheses and what the design can show

| Hypothesis | Meaning | What would support it here |
|---|---|---|
| H-A | useful sub-token information is lost or hard to reach in frozen DINO tokens | hybrid adds nothing over IMG; 3C-M shows the per-patch information drop at patch embedding or contextualization |
| H-B | DINO keeps the information but the tested readouts cannot extract it | hybrid beats IMG and both controls, especially where token readouts failed |
| H-C | DINO supplies complementary specimen/context/optical information when a CNN keeps pixel geometry | hybrid beats IMG and the random-patch control, and needs frame-matched tokens (beats wrong-frame) |
| H-D | physical SSL improves invariance without better Bragg recovery than the Poisson control | physical hybrid ≈ Poisson hybrid on IR-AP; any physical-specific effect confined to robustness diagnostics |

These hypotheses can hold together. A successful hybrid shows utility under this design. It does not show that DINO
alone preserves every pixel detail. A failed hybrid does not show that the information is absent.

## 3. Design (one architecture, fixed before any new result)

### 3.1 Hybrid = IMG body + zero-initialized token injection

```
model input x [B,3,256,256] ── conv d1 ─ GELU ─ conv d1 ─ GELU ─ conv d2 ─ GELU ──(+)── conv d4 ─ … ─ conv d1 ─ 1×1 → 4 outputs
                                                                                  ▲
frozen block-2 tokens z [B,384,16,16] ── P: 1×1 conv 384→32 (zero init) ── U16 ──┘
```

- **Pixel pathway.** This is exactly IMG: V2's ImageFCN body, 7 dilated 3×3 convolutions of width 32 (dilations
  1, 1, 2, 4, 8, 16, 1), then a 1×1 convolution to the 4 outputs (centre logit, 2 offsets, strength).
  - Same model-input transform, labels, losses, decoding and output semantics as 3A's IMG.
  - The full-resolution path stays; nothing is compressed into or reconstructed from tokens.
- **Token pathway.** Frozen block-2 tokens (0-based block 2, normalized as V2's `get_intermediate_layers(norm=True)`,
  as all 3A/3B readouts use).
  - P is a learned 1×1 projection 384 → 32 (12,320 parameters).
  - U16 is 3A's fixed bilinear ×16 upsampling (`Upsample16`, align_corners=False).
- **Injection.** The projected tokens are added to the feature map after the third convolution and its GELU. There
  the receptive field is 9 px, smaller than one patch. The wide-context layers (d4, d8, d16) come after, so they can
  combine pixel features with token context.
  - There is one injection point and no gating search.
- **Spatial alignment.** Token (i, j) covers rows 16i…16i+15 and columns 16j…16j+15 of the same 256×256 model input
  that IMG reads.
  - U16 places its value at the patch centre (16i+7.5, 16j+7.5) and interpolates linearly between centres.
  - Nearest-neighbour upsampling was rejected. It would write the 16 px grid into the features as hard edges, and
    3A showed that grid tying already dominates H0's maxima.
- **Near-zero start, exactly.** P is zero-initialized, so at step 0 the hybrid computes IMG's function bitwise.
  - The IMG body and output layer use IMG's keyed start for the same head seed, and the batch order is the same.
  - Every difference from IMG therefore comes from what the token branch learns.
  - The gradient into P is not zero (it is proportional to the tokens), so the branch does learn.
- **Parameters.**
  - IMG: 56,516 trainable.
  - Hybrid: 68,836 trainable (+12,320, +21.8%).
  - Frozen DINOv3 ViT-S/16 on the block-2 path: 5.63 M of 21.6 M (patch embedding, register/class tokens, blocks
    0–2, final norm).
- **Inference cost (estimate; the job measures it).** IMG is about 3.69 GMAC per 256×256 frame. DINO up to block 2
  adds about 1.62 GMAC, and the token branch adds less than 0.05 GMAC. The hybrid is about 1.45× IMG.

### 3.2 Arms (all on the same 1,575 training frames, the same targets and the same recipe)

| ID | Arm | Features into P | Stage | Fits |
|---|---|---|---|---|
| IMG | IMG baseline | none (no token branch) | 3C-1 | h0 = 3A's IMG (reused after a parity refit), h1 new |
| HYB-orig | IMG + original DINO | original block 2 | 3C-1 | h0, h1 |
| HYB-wf | wrong-frame control | original block 2 of the frozen donor frame | 3C-1 | h0, h1 |
| HYB-rp | capacity/feature control | frozen random patch embedding of the same image | 3C-1 | h0, h1 |
| HYB-phys | IMG + physical SSL | physical s0 / s1 block 2 | 3C-2 | 2 encoders × h0, h1 |
| HYB-pois | IMG + Poisson-only SSL | Poisson s0 / s1 block 2 | 3C-2 | 2 encoders × h0, h1 |

**Controls**

- **HYB-wf, a separately trained control.** Each training and development frame receives the tokens of its donor
  frame. The donor map is V2 Stage 1's frozen family derangement
  (`reports/v2/stage_01/verified_login36_20261206T145459Z/derangement.csv`, sha256 `e795ecad…`; 21 train and 7
  validation families), applied through V2's `donor_frames`: the donor family's frame at the same nominal
  convergence angle and depth, with an equal effective angle.
  - This matches angle, depth and optics without target information.
  - The donor is always in the same split, so no split is crossed.
  - The frame's own targets are used and the donor's targets never are.
- **Inference-only reliance diagnostic.** Each trained real hybrid is also evaluated with its donor frames' tokens
  (e050, clean plus the four composite conditions for HYB-orig; clean for the SSL hybrids). This measures how much a
  trained hybrid relies on frame-matched tokens.
  - It is not a capacity-controlled training comparison.
  - It is never used for selection.
- **HYB-rp, the active, parameter-matched image-only control.** A frozen, keyed random patch embedding,
  Conv2d(3, 384, 16, stride 16), has the shape of DINO's own patch embedding. Its output passes through a non-affine
  per-token LayerNorm, matching the normalized scale of DINO tokens, and then into the same P, U16 and injection.
  - It has the same 68,836 trainable parameters and a 384-d patch-level frozen feature of the same image.
  - It separates "an added patch-level pathway" from "DINO's pretrained representation".
- **Zero-feature fusion: not proposed.** With zero tokens the zero-initialized P receives no gradient. The arm then
  reduces to IMG plus a 32-parameter bias. It duplicates IMG, as the amendment warns, and would cost about 0.5 A100-h.

### 3.3 Recipe, seeds, budget

- **Recipe.** The registered FreshFit recipe as for 3A's IMG: AdamW (lr 1e-3, betas 0.9/0.999, eps 1e-8, weight
  decay 0), batch 64, 25 updates per epoch, 3A's losses, pos_weight, s_train and precision. Tokens are frozen and the
  encoders are digest-checked before and after.
- **Head seeds.**
  - h0 = (probe 17, order 29) is 3A's IMG.
  - h1 = (probe 19, order 31) is new and declared now.
  - Encoder seeds (s0, s1) are separate from head seeds. Every hybrid arm has both head seeds.
- **Budget.** The primary budget is e050, with the e020 state of the same run as a registered secondary.
  - IMG is still learning at e020, especially at 4 mrad (clean 0.167 → 0.284 by e050).
  - At e020 a hybrid gain could be faster convergence rather than added information.
  - Scoring both budgets separates the two. It costs about 0.3–0.4 A100-h per stage; dropping e020 scoring is a
    listed saving.
  - **This choice is Iman's** (the amendment's example is e020).
- **Tokens and data.**
  - **Original training tokens:** the V2 feature cache, already verified equal in 3A/3B.
  - **SSL tokens:** re-extracted in the job (about 7 s per encoder in 3B) and identity-checked. A one-epoch H0 refit
    must reproduce the first 25 archived per-update records bitwise.
  - **Development tokens:** computed per condition, as in 3B.

### 3.4 Evaluation (unchanged protocol)

- **Protocol.** Six conditions, the composite weights (1/6, 1/6, 1/3, 1/3), 2 px and 0.05 Å⁻¹ matching, the registered
  decoding (no second NMS), the 0.5 operating threshold, 2,000 whole-family draws plus 7 family rows, and metric
  specification `4b2ac82c…`.
- **Reported quantities.** AP, IR-AP, weighted recall at precision 0.25, fixed-threshold precision and recall,
  FP/frame, and strongest-10% and weakest-quarter recall, all reported per angle (1/2/4 mrad).
- **4 mrad and failure modes.** 4 mrad clean own / wrong-frame / mean-map margins, grid tying, visibility and overlap
  strata, conditional localization and coverage, and collision and out-of-mask audits.
- **Strength (secondary).** IMG and the hybrids carry a strength output. S1–S3, MAE, Spearman, TP/FP strength and
  A_int are reported separately. Strength is never a primary endpoint.

## 4. Decision rules, registered before any fit

- **Primary endpoint.** Composite frame-balanced linear IR-AP@2px at e050, with 95% whole-family percentile
  intervals over 2,000 draws.
  - Head seeds are paired (h0 with h0, h1 with h1) and averaged inside every draw.
  - For SSL arms, encoder seeds are paired (s0 with s0) and averaged.
  - Every seed member is reported.
- **Planning delta and guards.** The planning delta is +0.010. The guards are an AP lower bound above −0.010 and a
  weakest-quarter recall lower bound above −0.03.

**D: DINO incremental value** (3C-1). Three contrasts:
- Δ_IMG = HYB-orig − IMG;
- Δ_rp = HYB-orig − HYB-rp;
- Δ_wf = HYB-orig − HYB-wf.

The readings are:
- **DINO_ADDS_VALUE** requires all of the following:
  - Δ_IMG ≥ +0.010, with both head-seed differences above zero and a lower bound above 0;
  - the lower bounds of Δ_rp and Δ_wf above 0;
  - both guards holding against IMG.
- **NO_MEANINGFUL_GAIN** if the upper bound of Δ_IMG is below +0.010.
- **INCONCLUSIVE** otherwise. It carries a label when the Δ_IMG criteria hold:
  - *CAPACITY_EXPLAINED* if the interval of Δ_rp includes 0;
  - *CONTEXT_ONLY* if Δ_rp holds but the interval of Δ_wf includes 0, so the gain does not need frame-matched tokens.

**S: SSL incremental value** (3C-2). This is the Stage 1 hierarchy exactly as in 3B, applied to HYB-phys − HYB-orig.
- **ADVANCE** requires all of the following:
  - a gain of at least +0.010, with both encoder-seed differences above zero and a lower bound above 0;
  - both guards holding;
  - intensity recall at the operating point of at least +0.03, with a lower bound above 0.
- **NO_MEANINGFUL_GAIN** if the upper bound is below +0.010.
- **INCONCLUSIVE** otherwise.

HYB-pois − HYB-orig is the registered adaptation contrast and is read with the same rule.

**P: physics-specific value** (3C-2). HYB-phys − HYB-pois, with encoder seeds and head seeds paired, read with the
same rule.

**Multiplicity and diagnostics.**
- Only the registered contrasts D, S (physical and Poisson) and P can produce a positive reading.
- Per-angle, per-condition, e020, strength, strata and reliance results are labelled diagnostics.
- A claim that a hybrid recovers 4 mrad content beyond IMG needs two lower bounds above zero: the 4 mrad clean content
  margin difference and the paired 4 mrad clean IR-AP improvement.
- A point gain, or an interval that merely includes zero, is neither superiority nor equivalence.
- An INCONCLUSIVE reading leads only to the smallest discriminating follow-up, such as more head seeds for that
  contrast, or to a stop. There is no re-tuning.

**After 3C (amendment 3.4).** Stages 4 and 5 stay frozen until Iman decides.
- **DINO_ADDS_VALUE:** further SSL work only through an approved protocol revision with the complementary
  architecture and a later independent evaluation.
- **NO_MEANINGFUL_GAIN within informative intervals:** prioritize strong image-based representations, smaller-patch
  or domain-specific encoders, or CNN SSL in a separately approved study.
- **INCONCLUSIVE:** the smallest discriminating follow-up, or stop.

## 5. Optional mechanism diagnostic 3C-M (bundled with 3C-1 if approved)

The question is where the per-patch Bragg-centre information is lost: at patch embedding, during contextualization,
or not reachable by a simple probe.

- **Probe.** The registered H0 probe, a 1×1 conv 384 → 256 followed by `pixel_shuffle(16)`. It predicts a 16×16
  within-patch centre-occupancy map per token, which is exactly the within-patch target. It uses the FreshFit recipe,
  50 epochs and head seed h0.
- **Features of the original encoder (all 384-d per patch, per-token normalized):**
  1. a frozen random patch embedding of the raw 16×16×3 pixels (the HYB-rp feature);
  2. DINO's patch embedding (before any block);
  3. block 2 (existing H0/e050 evidence, reused);
  4. block 11 (one deeper layer).
- **Tests.**
  - real vs wrong-frame features at inference;
  - 4 mrad overlap and visibility strata, and 4 mrad content margins;
  - a half-patch shift test on clean frames: the input shifted by (8, 8) px, coordinates remapped, scored on the
    common support excluding a 16 px border, with IMG as the convolutional reference.
- **Readings (diagnostic, not registered endpoints).**
  - Patch embedding ≈ random and both > block 2: contextualization loses, or hides, linearly accessible within-patch
    information.
  - Random > patch embedding: DINO's patch embedding keeps less centre information than a random subspace of the same
    dimension.
  - All ≪ IMG and the shift test fails: within-patch position is not linearly decodable from these features. This
    does not show that it is absent.
- **Cost.** Three H0 fits of about 10 s each, token extraction and about 26 partitions: about +0.25 A100-h.

## 6. Staging, resources, storage

| Option | Content | GPU estimate | Request |
|---|---|---|---|
| **A (recommended)**: 3C-1 then 3C-2 | 3C-1: IMG parity refit + IMG h1 + HYB-orig, HYB-wf, HYB-rp (8 fits) | ≈ 2.3–2.6 A100-h (+0.25 with 3C-M) | 4 h, 1 A100 40 GB, shared QOS, m5483_g |
| | 3C-2: HYB-phys, HYB-pois (8 fits) | ≈ 2.3–2.7 A100-h | 4 h |
| B: one job | all 16 fits | ≈ 4.6–5.0 A100-h | 7 h |

- **Basis.** The estimates come from measured 3A/3B rates and will be re-estimated after implementation, as for 3B:
  - IMG 50 epochs = 512 s in 3A; a hybrid is estimated at 9–10 min;
  - scoring about 0.46 min per partition with 16 workers (3B: 76 in 34.9 min);
  - inputs about 2 min;
  - notebook, checker and summary about 10 min.
- **Partition counts.**
  - 3C-1: 84 partitions (7 new fits × 6 conditions × 2 budgets) + 10 reliance partitions + 28 light controls.
  - 3C-2: 96 + 8 + 32.
- **Storage.** About 3–4 GB per stage on `$SCRATCH`. No new caches are kept: SSL tokens are recomputed in seconds.
- **Option A's stop/advance rule.** 3C-2 runs only after 3C-1 passes verification. It does not run if D =
  NO_MEANINGFUL_GAIN within an informative interval (upper bound below +0.010); in that case the study stops and
  reports.
  - Rationale: the original tokens add nothing to IMG, and 3B found the SSL tokens within 0.004 composite IR-AP of
    the original under every readout, with near-identical seeds. A further SSL comparison would then need a new approval.
  - Otherwise 3C-2 runs unchanged, with all four SSL encoders and no selection.
  - Iman may instead choose B, or A with 3C-2 unconditional.
- **Possible savings, not taken.** Skipping e020 scoring saves about 0.3–0.4 A100-h per stage. Concurrent fits on one
  GPU are not proposed, because of the risk to bitwise parity.

## 7. Reuse, pins, checks, data protection

- **Pinned sources:**
  - verified 3A snapshot (`SHA256SUMS` `ad3e837a…`; IMG/e020 and IMG/e050 evidence);
  - verified 3B snapshot (`verified_job63389149`, `SHA256SUMS` `a3d63baf…`);
  - 1A snapshot (`bbaa7ee6…`) and freeze r2 (`8ac0dcb3…`);
  - V2 archive (`encoders.json` `831433bd…`, `plan.json` `74afe23f…`) with the five encoder digests;
  - DINOv3 weights `08c60483…`;
  - the original's block-2 training cache;
  - `family_weights.npz` `9d742967…` and the frozen derangement `e795ecad…`.
- **Reuse.** 3A's IMG h0 evidence is reused only after an in-job refit reproduces its per-update history and states
  bitwise. This is the known answer, like 3B's H0 parity.
- **Fixtures before real data:**
  - the zero-initialized hybrid equals IMG's output bitwise at the start;
  - U16 places token centres at 16k+7.5;
  - the derangement has no fixed points, keeps angle and depth, stays within its split and equals `derangement.csv`;
  - the random patch embedding is deterministic and digest-pinned;
  - no target enters any feature;
  - seed pairing and the D/S/P readings agree with hand-computed cases.
- **In-job checks.**
  - **Encoders and outputs:** encoder digests and frozen state; token identity (original = cache; SSL by the
    one-epoch H0 check); finite maps.
  - **Fits:** all updates and states saved.
  - **Scoring:** reuse rescoring bitwise; anchors inside the decode masks.
  - **Afterwards:** the independent checker (`python -I`, no production imports) rebuilds the D/S/P contrasts and
    readings; notebook Section 6C replay; then the seal.
- **Data.**
  - Only the 1,575 training frames and the seven open development families are used. These families already informed
    diagnosis, design and selection.
  - Fresh validation and test frames stay untouched.
  - One dose (3.78e6 electrons).
  - I_ref is the potential-derived A7 peak height.

## 8. Candidate interpretations

| D | Supporting pattern | Reading |
|---|---|---|
| DINO_ADDS_VALUE | HYB-orig > IMG, > HYB-rp, > HYB-wf | frozen DINO adds complementary, frame-specific information usable beside a pixel pathway (H-C; H-B where token heads failed). Utility under this design only |
| INCONCLUSIVE (CONTEXT_ONLY) | HYB-orig ≈ HYB-wf > IMG | gain from generic DINO statistics or regularization, not frame-specific content |
| INCONCLUSIVE (CAPACITY_EXPLAINED) | HYB-orig ≈ HYB-rp > IMG | gain from an added patch-level pathway, not pretraining |
| NO_MEANINGFUL_GAIN | upper bound of Δ_IMG < +0.010 | under this design DINO adds nothing beyond a competent image detector (consistent with H-A or redundancy). Not proof that the tokens lack the information |

For S and P: both NO_MEANINGFUL_GAIN, with physical ≈ Poisson, would be consistent with H-D or with no SSL effect. An
ADVANCE on S without P would point to adaptation in general rather than to physics.

## 9. Decisions for Iman

1. Approve, change or reject the hybrid architecture: the injection point, zero-initialized P and U16.
2. Choose the primary budget: e050 (recommended) or e020.
3. Choose option A (staged, with the stop rule), A with 3C-2 unconditional, or B (one job).
4. Include 3C-M or not.
5. Confirm the second head seed (probe 19, order 31) and that zero-feature fusion is dropped.

On approval, the next session freezes this design (a new proposal revision with digests), implements 3C-1, runs the
CPU checks and hands over one sbatch command. No 3C code exists now.

## 10. Caveats

- These are supervised readouts and hybrids on frozen, archived encoders. No new SSL is run.
- The seven development families informed diagnosis, design and selection. Seven families bound every interval.
- The SSL seed pairs are near-identical encoders: their H0 training losses agree to about 1e-5. Encoder-seed agreement
  therefore says little about variation across SSL runs.
- IMG and the hybrids are not budget-matched to the token heads. IMG gaps are benchmarks, not causal effects.
- One dose; potential-derived strength labels.
