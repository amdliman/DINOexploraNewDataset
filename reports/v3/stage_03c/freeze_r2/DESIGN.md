# Stage 3C design freeze r2: Stage 3C-1 (hybrid IMG + frozen DINO) and 3C-M (mechanism diagnostic)

- **Status:** APPROVED DESIGN, FROZEN before any Stage 3C fit or result (2026-12-17).
- **Authority:** `prompts/V3_5_Stage_3C1_Hybrid_IMG_DINO_Mechanism_Approved_Amendment.md`
  (sha256 `3765b70a531bc664b152cdda5e8e16550a20559de7f2aacad2ea5af0a3a1c2ac`), Iman's decisions 1-5.
- **Builds on:** `reports/v3/stage_03c/proposal_r1/` (PROPOSAL.md `1e63feb5...`, matrix.json `c786340b...`). r1 stays
  unchanged; Section 2 lists every scoped difference.
- **Authorized here:** Stage 3C-1 (8 fits), 3C-M, and the bounded diagnostics 4.1-4.3 of the amendment.
  **Not authorized:** 3C-2 (SSL-token hybrids), Stages 4-5, new SSL, any fresh validation, test or independent holdout
  frame. 3C-2 waits for Iman's decision after 3C-1 is verified, whatever the reading of D (human gate, Option A).
- **Rule:** nothing in this file changes after any Stage 3C development result is seen. A change needs a new revision
  (r3) approved by Iman before the job that uses it.
- **Machine-readable copy:** `matrix.json` (same folder); pinned sources: `sources.json`; seal: `SHA256SUMS`.

## 1. Question

Does frozen DINOv3 information add detection value to a competent full-resolution image detector (IMG, the Stage 3A
benchmark that every frozen-token readout trailed by more than 0.1 composite IR-AP), at matched training, data and
decoding? Two alternatives must be excluded before a gain can be credited to DINO's frame-specific content:
(a) extra trainable capacity or input statistics of a second branch (random patch control, HYB-rp), and
(b) geometry-level priors that do not depend on the frame (wrong-frame control, HYB-wf: donor frames of another family
at the same condition, nominal angle, depth and effective semiangle).

Hypotheses (not conclusions): H_D: HYB-orig > IMG by at least the planning delta and above both controls.
H_0: no meaningful gain (upper bound below the planning delta).

## 2. Scoped differences from proposal r1 (all approved in the V3.5 amendment unless marked "r2 detail")

| # | r1 | r2 (this freeze) |
|---|----|------------------|
| 1 | Primary budget for Iman to choose | e050 primary; e020 a registered secondary diagnostic from the same runs |
| 2 | Option A advance rule: 3C-2 runs automatically unless D = NO_MEANINGFUL_GAIN | Human gate: implement and verify 3C-1 + 3C-M only; 3C-2 needs Iman's decision |
| 3 | 3C-M optional | 3C-M included |
| 4 | Zero-feature training arm discussed (rejected in r1 too) | Dropped; replaced by an inference-only zeroed-injection ablation of trained HYB-orig (Section 7.2) |
| 5 | Labels CAPACITY_EXPLAINED / CONTEXT_ONLY | CAPACITY_NOT_RULED_OUT / FRAME_SPECIFIC_VALUE_NOT_ESTABLISHED; a clearly negative control contrast is reported with its direction (RANDOM_PATCH_CONTROL_HIGHER / WRONG_FRAME_CONTROL_HIGHER), never as equivalence |
| 6 | Reliance diagnostic: donor tokens only | Three inference variants on 5 conditions (own z, donor z, zeroed injection), both seeds, kept apart from the full-input wrong-frame and mean-map controls |
| 7 | No branch telemetry | Registered telemetry (Section 7.1) with a non-interference fixture and replay |
| 8 | No seed-similarity diagnostic | Archived SSL seed similarity (Section 7.3), no SSL training |
| 9 | 3C-M: patch embedding with "per-token LayerNorm" | r2 detail: two DINO patch-embedding features: M-pe with the encoder's final affine LayerNorm (the `norm=True` convention of every Stage 3 token) and M-pe-na with a non-affine LayerNorm matched to the random embedding; the normalization confound is identified by M-pe vs M-pe-na |
| 10 | 3C-M block 2 "reuse H0/e050" | r2 detail: reuse only after a bitwise H0 block-2 refit (history, e050 state) and bitwise clean candidates |
| 11 | 4 mrad recovery: content margin and IR-AP | r2 detail: the margin is own - max(wrong frame, mean map) of clean 4 mrad IR-AP at 2 px in the decoded (refined) mode, the 3B definition; both HYB-orig - IMG differences (head-seed paired) need lower bounds > 0 |
| 12 | Inference cost: analytic GMAC only | r2 detail: also measured on the A100; the as-implemented extraction runs all 12 blocks (V2 `get_intermediate_layers`), recorded next to the 3-block analytic cost |
| 13 | 3C-1 A100-h 2.3-2.6 (plus 0.25 for 3C-M) | Re-estimate 2.4-3.0 A100-h for 3C-1 + 3C-M + diagnostics, 4 h request (Section 10) |

Nothing else changes: architecture, arms, seeds, training frames, recipe, evaluation protocol, metric code, decoder,
matching tolerances, threshold, composite weights, resampling and the D rule's thresholds are r1's.

## 3. Architecture (decision 1)

- **IMG** (Stage 3A `readout.ImageHead`, 56,516 trainable): model input `x [B,3,256,256]` -> 7 dilated 3x3
  convolutions of width 32 with GELU, dilations 1,1,2,4,8,16,1 -> 1x1 convolution 32 -> 4 (centre logit, two offsets
  `3 tanh`, strength `softplus`). Start: `readout.start("IMG", probe_seed)` (keyed by `init_key("IMG")`).
- **HYB** (`v3/hybrid.HybridHead`, 68,836 trainable = IMG + P 12,320): the same body and output, plus frozen tokens
  `z [B,384,16,16]` -> P = 1x1 convolution 384 -> 32 with **weight and bias exactly zero** at the start -> the fixed
  bilinear x16 upsampling of Stage 3A (`Upsample16`, `align_corners=False`; token (i, j) is centred at pixel
  (16 i + 7.5, 16 j + 7.5)) -> **added to the feature after conv 3 + GELU** (receptive field 9 px), before the
  wide-context layers. Body and output start as IMG's of the same probe seed, so the hybrid computes IMG's function
  bitwise at the start; P receives a nonzero gradient at the first update.
- **Tokens** of HYB-orig and HYB-wf: original DINOv3 ViT-S/16, 0-based block 2, `get_intermediate_layers(norm=True,
  reshape=True)` (V2 `features.extract_layers`, TF32 feature scope), frozen and in eval mode, no encoder gradient.
- **HYB-rp features:** a frozen keyed random `Conv2d(3, 384, 16, stride=16)` (PyTorch default initialization under the
  torch seed `hybrid.rp_seed(RP_KEY, 0)`; state digest `58fc983cab0fe3a63bba725b0828d60705950c1505fbe436e0f7c9d17c06b694`;
  295,296 frozen parameters) of the same model input, then a non-affine per-token LayerNorm over the 384 channels
  (eps 1e-5, equal to the encoder's final LayerNorm eps), computed in the IEEE FP32 head scope.
- **Inference cost:** analytic per 256 x 256 frame: IMG 3.69 GMAC, token branch 0.039, DINO to block 2 (patch
  embedding + 3 blocks) 1.62, all 12 blocks 6.25; HYB with a truncated encoder 5.35, as implemented (12 blocks
  extracted) 9.98. Frozen encoder parameters on the block-2 path 5,626,752 of 21,614,992. Also measured (Section 7.4).

## 4. Matrix, recipe, features and donors (decisions 2, 5)

| Fit | Arm | Head seed (probe, order) | Training and development features | Status |
|-----|-----|--------------------------|-----------------------------------|--------|
| IMG_h0 | IMG | h0 = (17, 29) | none | bitwise parity refit of Stage 3A IMG; 3A evidence reused |
| IMG_h1 | IMG | h1 = (19, 31) | none | new |
| HYB-orig_h0, _h1 | HYB-orig | h0, h1 | block 2 of the same frame | new |
| HYB-wf_h0, _h1 | HYB-wf | h0, h1 | block 2 of the donor frame (train and development) | new, separately trained wrong-frame control |
| HYB-rp_h0, _h1 | HYB-rp | h0, h1 | frozen random patch embedding of the same input | new, parameter-matched image-only control |

- **8 fits** (7 new); every fit on the same 1,575 registered training frames, Stage 3A dense targets, `pos_weight` and
  `s_train`; FreshFit recipe: AdamW lr 1e-3, betas (0.9, 0.999), eps 1e-8, weight decay 0, batch 64, 25 updates per
  epoch, 50 epochs (1,250 updates), constant learning rate, losses = IMG's four components (centre BCE with
  `pos_weight`, offset, strength positive, strength background; coefficients 1); batch order
  `probe.probe_order(train_ids, order_seed, epoch)`. No tuning, no early stopping. States saved after every epoch;
  e020 = state after 500 updates, e050 = after 1,250.
- **Pins:** the Stage 3A inputs record (frames, order, `s_train`, `pos_weight`, S/B pixels, references, floors), V2
  feature cache `d9c99724c5c53a0f` (training tokens of blocks 2 and 11 must equal it, max |diff| <= 1e-4), original
  encoder state digest (V2 archive), DINOv3 weights file sha256 `08c60483bc63...`.
- **Donors:** frozen V2 derangement (`reports/v2/stage_01/verified_login36_20261206T145459Z/derangement.csv`, sha256
  `e795ecad...`; 21 training families, 7 validation families, no fixed point). Frame rule (V2
  `controls.donor_frames`): the donor family's frame at the same nominal angle and depth, with equal effective
  semiangle, within the same split. Training: z_i = z(donor_train(i)). Development: under each condition, the donor
  frame of that condition (`base.donor_index`, the same frame order in every condition). Donor targets are never used.
  The job verifies per split and condition: no fixed point, donor family = derangement family, equal nominal angle,
  depth and effective semiangle, same split; any mismatch is reported as a FAIL and the design is not changed.

## 5. Evaluation (unchanged protocol)

Six conditions (clean, nominal_counted, defocus_p_B, defocus_m_C, astig_D, alpha105_E) of the seven open development
families (525 frames each); composite `physical_mean` with weights defocus_p_B 1/6, defocus_m_C 1/6, astig_D 1/3,
alpha105_E 1/3; registered masks, metric code (metric spec `4b2ac82c...`), decoder (V1 maxima, refined coordinates =
anchor + offset, no second NMS), matching at 2 px and 0.05 A^-1, operating threshold 0.5; 2,000 paired whole-family
resamples (row 0 point, 7 single-family rows appended); 95% percentile intervals. Head seeds are reported individually
and as paired averages: in every draw the contrast is the mean over h0 and h1 of the same-seed differences. All seven
family effects are reported.

- Full Stage 1 partitions: 7 new fits x {e020, e050} x 6 conditions = 84; IMG_h0 from the Stage 3A snapshot (one
  partition, IMG/e050 clean, rescored here bitwise).
- Content controls (refined mode, clean): wrong frame (donor frame's own candidates, full input) and mean training map
  per (angle, depth) cell for each new fit and budget = 28; IMG_h0's from Stage 3A.

## 6. Registered decision rule D (e050 primary; e020 the same rule, labelled diagnostic)

Primary metric: composite frame-balanced linear IR-AP at 2 px (`irap_px2__frame_balanced__linear`). Contrasts,
head-seed paired and averaged inside each of the 2,000 family draws:
Delta_IMG = HYB-orig - IMG, Delta_rp = HYB-orig - HYB-rp, Delta_wf = HYB-orig - HYB-wf.
Guards (HYB-orig - IMG, composite): AP at 2 px (`ap_px2`) lower bound > -0.010; weakest-quarter recall at the operating
point (`recall_weakest_group_op_px2`) lower bound > -0.03. Planning delta +0.010.

- **DINO_ADDS_VALUE:** Delta_IMG estimate >= +0.010, both head-seed differences > 0 and lower bound > 0; Delta_rp lower
  bound > 0; Delta_wf lower bound > 0; both guards hold.
- **NO_MEANINGFUL_GAIN:** Delta_IMG upper bound < +0.010.
- **INCONCLUSIVE:** otherwise. When the Delta_IMG criteria hold, labels name the unmet control:
  CAPACITY_NOT_RULED_OUT (Delta_rp interval includes 0) or RANDOM_PATCH_CONTROL_HIGHER (Delta_rp upper bound < 0);
  if Delta_rp holds, FRAME_SPECIFIC_VALUE_NOT_ESTABLISHED (Delta_wf interval includes 0) or WRONG_FRAME_CONTROL_HIGHER
  (upper bound < 0); GUARD_NOT_MET:<guards>. An interval containing zero never means equivalence; NaN never meets a
  criterion; meeting the planning delta does not show that the true gain exceeds +0.010.
- **4 mrad recovery beyond IMG** (claim only): HYB-orig - IMG of the clean 4 mrad content margin (Section 2, #11) and of
  clean 4 mrad IR-AP at 2 px both have lower bounds > 0.
- **Multiplicity:** only D at e050 can give a positive reading. e020, per-condition and per-angle rows, strength,
  strata, telemetry, reliance ablations, seed similarity and 3C-M are diagnostic and never select or rescue a reading.
- **Follow-up:** INCONCLUSIVE leads only to the smallest discriminating follow-up or a stop, decided by Iman; no
  re-tuning.

## 7. Bounded diagnostics (amendment Section 4; diagnostic only)

### 7.1 Branch telemetry (every hybrid fit; no recipe change)

- Per update (`history.csv`): `grad_norm_projection` (P's gradient norm before the AdamW step, from the same
  `MultiFit` record as every group norm), `projection_weight_l2` and `projection_bias_l2` after the step.
- Checks: all history values finite; the state digest changes at every update; P's weight norm > 0 after update 1.
- Cadence 0, 25, 125, 500 (= e020), 1,000 and 1,250 (= e050) updates (state after that many updates; the 0 row is the
  start): on the 64 fixed Stage 3A gradient-audit training frames (batches a and b, purpose
  `v3-stage03a-gradient-audit`) with the arm's own features, per example: RMS of `U16(P(z))` and RMS of the CNN
  feature immediately before the addition (each over 32 x 256 x 256 values, float64), ratio = numerator / denominator
  when the denominator > 1e-12, otherwise undefined (NaN, counted). Computed under `no_grad` in the head scope without
  mode changes, optimizer, RNG or batch-order access. At update 0 every numerator is exactly 0.
- First step: the hybrid start's outputs (centre logits, offsets, strength) on audit batch a equal the IMG start of
  the same probe seed bitwise; P's gradient norm at update 1 is finite and > 0. Reported (not gating): body and output
  after update 1 equal the same-seed IMG fit after update 1 (expected, because P = 0 passes the gradient unchanged).
- Non-interference: a CPU fixture (telemetry and audit on vs off give the same per-update states) and an in-job
  replay of HYB-orig_h0's first 25 updates without telemetry or audit that must reproduce its per-update state digests
  bitwise.
- The Stage 3A gradient audit (groups body and projection; two batches of 32; same milestones) runs for every fit as
  in 3A (for IMG it is part of the parity); no imbalance gate in 3C.

### 7.2 Inference ablations of trained HYB-orig (e050, h0 and h1)

Conditions clean, defocus_p_B, defocus_m_C, astig_D, alpha105_E; variants (a) own x / own z, (b) own x / donor z
(token-only wrong frame: the donor frame's block-2 tokens under the same condition), (c) own x / injection set to zero
after projection and upsampling (bias removed too). Each variant is decoded with the registered decoder (refined
coordinates) and scored on the frame's own references by the same light task (30 tasks), so all three share one
scoring path. Reported: metrics by angle, (a) - (b) and (a) - (c) head-seed paired, per condition and on the composite
of the four physical conditions. Kept separate from the full-input wrong-frame content control and the mean-map control.

### 7.3 Archived SSL seed similarity (no SSL training)

Encoders: original, early_physical_s0_u500 / s1, early_poisson_only_s0_u500 / s1 (V2 archive, digests pinned by the
archive's `encoders.json`). Pairs: physical s0 vs s1, Poisson s0 vs s1; optional each vs original. Per state tensor:
identity, shape, dtype, float64 L2 of A - B, A, B, O, A - O, B - O; `adapted` = differs from the original in A or B;
non-floating tensors (buffers) compared for equality only. Pooled (root-sum-square) over all floating tensors and over
adapted ones: ||A - B|| / ||O|| and ||A - B|| / ((||A - O|| + ||B - O||) / 2) (explicit denominators; 0/0 = NaN); per
layer (patch_embed, block_00..11, norm, others). Token similarity on fixed examples (blocks 2 and 11; the 64 audit
training frames and every 8th clean development frame, 66 frames): per-token cosine and normalized difference
||a - b|| / sqrt((||a||^2 + ||b||^2) / 2), summarized by mean, 5/50/95% quantiles, min and max.

### 7.4 Inference cost

Mean seconds per frame on the A100 (batch 64, the 525 clean frames, one warm-up pass, CUDA synchronized): IMG head,
HYB head (tokens given), block-2 extraction as implemented (12 blocks), random patch features; analytic GMAC of
Section 3 alongside.

## 8. Mechanism diagnostic 3C-M (decision 4; diagnostic only)

- Probe: registered H0 (1x1 conv 384 -> 256 + `pixel_shuffle(16)`, V1 `canonical_head(17)`), centre loss only,
  FreshFit as Section 4, order seed 29, head seed h0, e050; the same 1,575 training frames. No nonlinear probe.
- Features (original encoder unless random):
  M-rp = HYB-rp features; M-pe = `encoder.norm(encoder.patch_embed(x))` (pre-transformer patch tokens, before class and
  storage tokens and any block; the encoder's final affine LayerNorm = the `norm=True` meaning); M-pe-na =
  non-affine LayerNorm (eps 1e-5) of `encoder.patch_embed(x)`; M-b2 = block 2 `norm=True` (Stage 3A H0/e050, reused only
  after the bitwise refit of Section 2, #10); M-b11 = block 11 `norm=True` (training tokens equal to the V2 cache).
- Normalization confound: M-rp vs M-pe-na differ only in the projection weights (random vs pretrained; same
  normalization); M-pe vs M-pe-na differ only in the affine scale and shift, which a linear probe can absorb as a
  reparametrization but which change AdamW's trajectory; M-pe vs M-b2 vs M-b11 add transformer depth.
- Evidence: full partitions of the 4 new probes on the 6 conditions (24); wrong-frame and mean-map controls (anchor
  mode, clean; 8); 1/2/4 mrad rows; weak/strong quarters; Stage 2A visibility tags and nearest-reference separation
  (overlap) strata from the saved matches; content margins; the IMG_h0 anchor-mode reference from Stage 3A.
- Half-patch shift: clean development frames shifted by (8, 8) px (`shift_tensor`, content moves to +8; vacated band =
  preprocessed zero intensity), features recomputed, maps moved back (`unshift_2d`); common support
  S = mask(alpha_eff) AND mask at p + (8, 8) (`support_2d`) AND rows and columns in [16, 240) (16 px border excluded);
  both the unshifted and the shifted-back maps decoded on S with V1 `candidates` (integer anchors), scored on the
  references whose nearest pixel lies on S (12 light tasks: 5 probes + IMG_h0 e050, unshifted and shifted).
  Response = shifted - unshifted, paired within family draws; IMG is the translation-equivariant reference.
- Comparisons (paired within draws, single seed): rp - pe-na, pe - pe-na, rp - pe, pe - b2, b2 - b11, pe - b11, and each
  probe - IMG_h0 (anchor mode).

## 9. Engineering checks (production checks; the job records PASS/FAIL, Iman's verification decides)

Pins (amendment, this freeze, proposal r1, the verified 1A/3A/3B snapshots, derangement, V2 archive, DINOv3 weights,
feature cache, random patch digest); inputs equal Stage 3A's sealed record; training tokens equal the V2 cache; IMG_h0
known answer (start digest, every per-update history column, 50 epoch states, audit files, candidate tables of 6
conditions x 2 budgets, one rescored partition: all bitwise); H0 block-2 refit (history, e050 state, clean
candidates bitwise); deterministic random features; alignment (U16 centres), donor/derangement fixtures and in-job
donor checks; initial function and first-step gradient; encoder digest, eval mode and no gradient before and after
every GPU pass; all updates and states saved; finite histories and maps; anchors inside decode masks; receipts bound
to the plan fingerprint (identical resume only); an independent checker (`python -I`, no production import) that
rebuilds the D contrasts and readings from the saved draws and audits the diagnostics; notebook Section 6C replay;
SHA256SUMS seal and read-only snapshot. The IMG_h0 and H0 block-2 parities are hard preconditions: the job stops if
either fails (the reuse would be invalid).

## 10. Resources (re-estimated after implementation; Iman submits)

1 A100 40 GB (`gpu&hbm40g`), shared QOS, account m5483_g, 32 CPUs, 16 scoring workers, **4 h request**.
Estimate: inputs 3-5 min; fits: IMG 2 x 8.5 min, hybrids 6 x 9.5-10.5 min, 3C-M probes and H0 refit ~2 min, replay
~0.5 min (78-83 min); predictions, decoding, mean maps, ablations, shift maps and cost ~12-15 min; seed similarity
~2-3 min; scoring 108 full partitions + 1 reuse + 78 light tasks at 0.27-0.46 min per partition (32-55 min); summary
~5 min; notebook and checker ~8-12 min. **Total about 2.4-3.0 A100-h** (r1: 2.3-2.6 for 3C-1 plus 0.25 for 3C-M; the
amendment's 2.55-2.85 before diagnostics): not materially more. Evidence ~3-4 GB in `reports/v3/stage_03c/job_<id>/`.
Basis: Stage 3A IMG fit 512 s (job 63381268), 3A scoring 72 partitions in 19.5 min, 3B 72 + 2 in ~38 min.

## 11. Uncertainties and limits

- The development families already informed diagnosis and design; 7 families bound the resampling; two head seeds
  estimate seed variation poorly. Nothing here touches fresh validation or test frames.
- Bitwise IMG parity depends on deterministic cuDNN kernels in this environment; a failure stops the job early.
- HYB-rp controls capacity and input statistics with an image-only random feature; it does not control every property
  of DINO tokens (e.g. their spectrum). HYB-wf keeps geometry-level priors (same condition, angle, depth, effective
  semiangle), so Delta_wf isolates frame-specific information only.
- A positive D would be a development-family result for this protocol and dose, not a held-out claim.
- 3C-M probes use one seed; their readings are descriptive.

## 12. Sources

See `sources.json` (paths and digests of the amendment, the master prompt, V3.4, proposal r1, the 1A/2C/3A/3B
snapshots, derangement, V2 archive, DINOv3 weights and the V2 feature cache key).
