# V3.3 master-prompt amendment — December 17, 2026

This is a prospective amendment to `prompts/DINOv3_ExPLoRA_V3_Intensity_Aware_Physics_Guided_Staged_Agent_Prompt_Rev2.md`. Apply it with the accompanying `apply_v3_3_master_prompt.py` from the repository root, or have the coding agent merge the sections into the existing master prompt. Preserve the filename and all unmodified sections. The existing Stage 1/2 evidence is not invalidated. No new GPU evidence is claimed.

<!-- SECTION_7_START -->
## 7. Stage 3 — Develop a reliable intensity-aware frozen-encoder readout

**Prerequisite:** verified Stages 1–2. This is supervised downstream probing, not SSL. No gradients from `dataPots` may enter DINOv3 or any future SSL objective. All encoders remain frozen/eval. Verify unchanged parameter/buffer digests. Use identical labels, architecture-specific starts, seeds, batch order, precision, feature extraction, optimizer and update budgets across original and SSL-adapted encoders for each matched comparison.

### 7.0. Resume from Stage 2C and revise the freeze

Read `reports/v3/stage_02c/freeze_r1/readout_proposal.json`, REPORT.md, evidence table, source digests and seal, and the current `V3_STAGE_STATUS.md`. Stage 1A/1B returned NO_MEANINGFUL_GAIN; 2A returned NO_REPAIR_NEEDED; 2B returned PRIORITIZE_READOUT. At 4 mrad, block-2 Poisson cross-family retrieval was 0.978 versus 1/7 chance, while H0's clean content margin was near zero. About 36% of H0 maxima occupied 16 training-defined sub-token offsets, versus 6.25% uniform. The image FCN achieved AP 0.129 versus H0's 0.109 (20 epochs) and 0.118 versus 0.094 at 2 mrad. Verify these historical anchors from sealed evidence rather than hard-coding them. Absolute AP remains low; previous larger spatial heads overfit under the historical recipe.

**Interpretation:** the readout is a leading hypothesis, not the established exclusive bottleneck. Frame discrimination does not prove that exact Bragg centers or strengths are encoded and accessible; retrieval can exploit other image attributes. Raster-oracle success tests the decoder under ideal input, not all neural prediction failure modes. Neither a negative H3 result nor successful new-head training alone establishes a conclusion about SSL representation quality.

**Freeze revision:** create `reports/v3/stage_02c/freeze_r2/` before implementing Stage 3A. Preserve r1 and all prior snapshots unchanged. Carry forward every r1 numerical specification, fixture, control, identity, output and condition not explicitly superseded below. Save revised JSON, REPORT, change log, evidence/source references and hashes, revised cost, and SHA256SUMS. Update status, session prompt, config and verifier to pin r2. This amendment authorizes only the scoped changes below. Do not rerun completed stages. No Stage 3B/4 implementation or SSL in the current session.

### 7.1. Heads, targets and causal contrasts

Use the original DINOv3 ViT-S/16 frozen encoder, 256 x 256 inputs, and normalized patch tokens of blocks 2/5/8/11 as specified in r1. Preserve the historical preprocessing, calibration, eligible mask, center target, decoder and feature-cache checks.

| Head | Definition and role |
|---|---|
| H0 | Historical block-2 affine 384-to-256 pixel-shuffle center-only head (98,560 parameters). Exact e020/e050 parity with archived states, scores and candidates. |
| H1 | H0 plus independent offset branch (295,680). Center outputs equal H0 bitwise. |
| H2 | H1 plus independent nonnegative dense strength branch (394,240). Centers and offsets equal H1 bitwise. |
| H3c | NEW center-only control: identical H3 projection, interpolation, FCN and initialization, including four-channel output tensor (77,188 total). Train center BCE only; ignore unused offset/strength rows for all decoding, metrics and selection. Report active and total parameters separately. |
| H3 | r1 block-2 token FCN: four independent 384-to-8 projections, concatenate to 32 channels, deterministic bilinear x16, V2 image-FCN body and four outputs (77,188). Joint center, offset and strength supervision. |
| H3m | H3 with inputs from blocks 2/5/8/11 (77,188), same architecture and initial parameters. |
| IMG | r1 image-only FCN with the same multitask outputs (56,516); diagnostic, not selectable. |
| H0-SA | r1 shift-averaged H0, no training, compare on common support; diagnostic, not selectable. |

Require exact H0 historical parity, H1/H2 output identities, H3c/H3/H3m bitwise equal initial states and matched batch order and budgets. For H3c unused output metrics are NOT_APPLICABLE. Keep all r1 checks and add independent verification of these new identities.

Required paired contrasts at the same epoch budget, masks, frames and family draws:

- H3c vs H0: effect of new center-only spatial architecture under the fixed recipe.
- H3 vs H3c: effect of auxiliary supervision on **integer-anchor center maps using the same decoder**; additionally compare fully decoded predictions (which include offset refinement). Do not attribute all refined-coordinate improvement to shared multitask features.
- H3m vs H3: effect of replacing repeated block-2 inputs with multi-layer inputs at fixed capacity and start.
- H1 vs H0: offset refinement only. H2 vs H1: strength availability, not improved center detection by construction.
- H3/H3m vs H2: complete readout design comparison (different trunk, sharing and capacity), not an isolated trunk effect.
- H3 vs IMG: token-input vs measurement-input diagnostic, not an exactly parameter-matched test or proof of representation sufficiency. H0-SA vs H0 tests grid-phase sensitivity on identical support.

H3 compression from 384 to 32 projected channels and bilinear interpolation can discard sub-token information. More pixels do not create new physical information; shared convolution weights do not guarantee equivariance or eliminate grid bias. Interpret negative results accordingly. No additional decoder, image/probe skip, higher resolution, translation augmentation or end-to-end encoder training in 3A without separate approval.

**Targets:** preserve r1 Gaussian center target (sigma 1 px, 3 sigma support), V1 masked BCE/positive weight and eligibility. Dense offsets on eligible pixels within 3 px of an accepted A7 reference; nearest-reference Euclidean assignment, ties by lower reference index; reference minus integer anchor, bounded at 3 px per component. Audit contested pixels, unowned references and anchor collisions by angle, family, separation and strength. Dense strength target on the same positive set is log1p(I_ref / s_train), zero on eligible background; s_train is the median accepted training-reference strength only. Use softplus and the same inverse transform. Distinguish confidence from strength; rank AP candidates by confidence. No ground-truth strength, coordinates or label-dependent scaling at inference. I_ref is potential-derived A7 peak strength, not calibrated measured diffraction intensity.

**Decode:** keep historical local maxima, NMS radius 3 px and threshold 0.5 before offset refinement; read offsets and strength at the integer anchor. Preserve both integer anchors and float decoded coordinates; verify serialization for pixel/q-space matching, including a case crossing the 2 px tolerance. Audit exact duplicates, newly introduced close pairs within the NMS radius, out-of-mask/out-of-bounds refined coordinates, and their FP/unmatched consequences, with denominators. Freeze the diagnostic boundary/collision policy before inference; do not silently clamp or add second NMS. If validity demands a decoding change, version and seek approval rather than modifying the baseline. Include fixtures for perfect representable offsets, assignment collisions, ties, zero-positive/background sets, distinct confidence and strength, and floating-point serialization.

### 7.2. Fitting, gradient audit and compute limits

Use the r1 1,575 clean training frames, 525 open-development frames per condition (7 families x 6 conditions), and all r1 identity/split checks. Exclude fresh validation/test. Retain AdamW constant lr 1e-3, zero weight decay, batch 64 with keyed order/tail, original precision, one fit to 50 epochs with exact prefix at 20, no tuning or early stopping. Maintain the training feature-cache identity and all historical parity requirements.

Use r1 masked BCE plus separately normalized SmoothL1 (beta 1) positive offsets, positive log-strength and eligible background-strength losses. Document denominators, zero-set handling and physical units. H0/H3c center only, H1 center + offsets, H2/H3/H3m/IMG all four. Start with all active coefficients 1. Independent H1/H2 branches do not constitute shared multitask feature learning.

**New training-only gradient audit:** for H3/H3m/IMG compute each unweighted loss component's gradient with respect to the same named shared FCN-body parameters. Record norms, weighted norms, ratios to center and pairwise cosine similarities (zero norm means undefined). Optionally audit token projections separately; H3c provides center-only reference. Use small fixed train-only batches and registered update milestones (e.g. before updates 1, 26, 126 and 501); record IDs, steps, masks, losses, parameter names and dot products. Use autograd.grad or equivalent without altering optimizer gradients, buffers, RNG, batch order or checkpoints. Retain ordinary per-update logging; do not multiply expensive gradient audits across every update.

Keep equal weights locked for the first comparison. Flag nonfinite gradients (validity failure), persistent auxiliary/center norm ratios above 10, or below 0.1 with a near-inactive task. These are diagnostics, not a rule for automatic reweighting; negative cosine alone does not prove harm. If severe imbalance is identified in training-only evidence, propose one deterministic train-only correction before examining development performance; obtain Iman's approval, seal a new revision and apply consistently across matched arms. Otherwise finish the registered equal-weight run if valid. No development-driven weight adjustment, broad weight search or silent changes.

Retain all r1 preflight, receipt/resume, feature-cache, independent verification, notebook and seal requirements. Update the cost for H3c fit/scoring and gradient audit; r1's 1.7–2.1 A100-hour estimate is historical only. Use one A100 40 GB; if the full revised job cannot fit with margin, divide it into registered resumable work units without changing the matrix or using partial development outcomes to alter remaining work. Iman submits every job. No real-data fits, DINO inference or GPU use by the coding agent.

### 7.3. Selection, strength endpoint and mechanism reporting

Keep frame-balanced linear IR-AP@2px on the Stage 1 physical-challenge composite as primary; preserve r1 weights, whole-family paired draws and masks. Evaluate 12 selectable head/budget combinations (H0/H1/H2/H3c/H3/H3m x 20/50), plus IMG and H0-SA. Select on original DINO only, before adapted-encoder comparisons.

Retain r1 gates:

1. Validity: fixtures, H0 parity, branch/start identities, frozen encoder, finite gradients/predictions and verified evidence.
2. Content: clean all-angle integer-anchor IR-AP margin above max(wrong-frame, mean-training-map), paired 95% family interval above zero and at least 4/7 families positive. Report refined-coordinate content controls where feasible, applying donor offsets consistently without target leakage.
3. AP noninferiority: composite AP difference vs H0 e050, paired lower 95% family bound above -0.010.
4. Localization: composite median matched error at 2 px no greater than H0 e050. Also report coverage, conditional error and unconditional reference recall at 0.5/1/2 px and 0.05 inverse Angstrom. Flag a median improvement accompanied by lost coverage rather than claiming better localization.

**Primary detector H\*:** highest composite IR-AP among passing candidates. Tie set: candidates whose paired difference from top has 95% family interval including zero (pragmatic tie, not equivalence). Prefer highest weighted recall at precision 0.25; within 0.005 of best prefer simpler architecture, then shorter budget. Register complexity order H0, H1, H2, H3c, H3, H3m (architecture order, not parameter count). H1 beats H2 in a detection tie at the same budget. If none passes retain H0 e050 and report fallback. No strength, 4 mrad-only performance, IMG or H0-SA used to choose H*.

**Separate strength-capable H_I:** eligible H2/H3/H3m at 20/50, require detector gates plus r1 strength gates: paired family interval for matched log-MAE improvement over constant training-median predictor above zero; matched Spearman interval above zero; median FP predicted strength below median TP predicted strength. If no eligible passing model, set H_I null and mark LIMITED/NOT_ESTABLISHED. Among passing strength heads use the same primary detector ranking/tie hierarchy restricted to those heads. H2 must not be discarded simply because its detection is identical to H1. Report calibration, TP/FP strengths, FP counts, coverage, missing/zero strengths and A_int components; vanishing FP strength cannot excuse many false centers. A_int is unavailable for heads lacking actual predicted strength. Keep H* and H_I identities, budgets, gates, tie sets and decision reasons distinct in head_selection.json. Passing strength gates on development is provisional.

**Mechanism diagnostics, not selection:** report 4 mrad clean content margin and paired improvement vs H0, own/wrong/mean-map scores by family and visibility stratum; 16x16 grid-offset histograms, top-16 concentration, boundary bias, H0-SA common-support shift response; strongest-10% and weakest-quarter recall; FP/frame, precision, collision and coverage audits. A positive paired 4 mrad content margin and positive paired improvement over H0 (intervals above zero) support recovery; report magnitudes and uncertainty, not practical adequacy by default. If H* improves composite but not 4 mrad, explicitly say that mechanism remains unresolved. Distinguish reduced grid bias from real content recovery. Report all-eligible results first and visibility strata as diagnostics; do not remove hard labels.

Report all Stage 1 metrics, all six conditions and composite, angle strata, confidence/strength calibration, matched log/linear MAE, small-value exclusion policy, Spearman, coverage, conditional localization, A_int when valid, false/missed peak plots and representative isolated/overlapping patterns. Use available dose/optics evidence, do not imply generalization beyond the tested dose. The same seven open development families informed diagnosis/design/selection; winner scores may be optimistic. Family-level intervals and multiple candidates do not establish independent confirmation.

### 7.4. Outputs and subsequent stages

Keep every r1 output: head_protocol.json, head_fits.csv, learning_curves.csv, head_parameter_audit.csv, target_audit.csv, score_calibration.csv, strength_calibration.csv, decoder_fixtures.csv, scores.csv, contrasts.csv, content_margins.csv, mechanism.csv, head_selection.json, frozen weights and digests, raw candidate/match/reference tables, figures, executed notebook, report and SHA256SUMS. Add task_gradient_audit.csv, offset_collision_audit.csv, and explicit H3c integer-anchor and refined-coordinate contrasts. Independently reconstruct selection and key metrics from saved evidence without production imports. No unrun check is PASS.

**V3-03A:** implement only revised r2, hand off user job, stop; verify returned evidence and both selections before continuation. Report costs and remaining limitations.

**V3-03B:** only after Iman continues, use five archived Stage 1A encoders (original; physical seeds 0/1; Poisson seeds 0/1, 500 updates). Retain H0 e050 on all encoders; refit locked H* at selected budget, same starts/order/labels/optimizer/precision for each encoder. If H* is e020, include H0 e020 matched-budget diagnostic (reuse exact verified fits). Compare physical-original, Poisson-original, physical-Poisson and within-encoder head effects; retain Stage 1 hierarchy, +0.010 primary planning delta, AP and weakest-quarter guards. If a distinct H_I is valid, propose a separately approved, budgeted matched comparison on all five encoders, reusing exact fits where possible. Never substitute H_I for primary H* or compare unmatched arms. If deferred/unavailable, mark explicitly. No 3B result may retrospectively change the selections. No SSL yet.

**V3-03C:** lock H0/H* for Stage 4, record separate strength status/protocol and distinguish head improvement from representation improvement. Negative evidence means no meaningful gain under these tested recipes/readouts, not proof all SSL or embeddings are inadequate. If no usable head exists, document limitation and seek a bounded decision before more SSL. Stage 4/5 retain H* as sole primary readout; distinct H_I is secondary, predeclared, matched and separately approved/budgeted. Stage 5 confirms generalization; do not tune on holdouts.

---
<!-- SECTION_7_END -->

<!-- SECTION_11_START -->
## 11. Immediate task — resume at Stage 3A (December 17, 2026)

Do not restart Stage 1. Read current local V3_STAGE_STATUS.md, sealed 2C freeze_r1 JSON/report, Stage 3A session prompt and Section 7. Verify worktree identity without resetting or discarding local edits. Verify evidence paths and hashes for Stage 1A job63282574, 1B job63290017, 2A job63305208, 2B job63313377, and 2C freeze_r1.

1. Seal freeze_r2 as specified in Section 7, preserving r1. Record changes, exact gates/gradient/collision rules and revised cost; update the handoff/status and config/verifier digest. This revision authorizes these scoped changes only.
2. Implement Stage 3A only in V3 namespace; add H3c, shared-task gradient audit, collision/coverage audit and separate detector/strength selection. Preserve other frozen r1 requirements. Reconcile any partial local implementation without deleting unrelated edits.
3. Run inexpensive CPU checks only locally. Include real-data/GPU preflight, fits, scoring, notebook replay, independent checker and seal in Iman's user-run job. Save status and next verification handoff.
4. Provide one exact runnable sbatch command (or first registered work unit if necessary), expected evidence paths, cost estimate and pending checks. STOP. Iman executes and returns evidence; verify before continuing. Do not implement 3B or any SSL now.

---

## Revision note (V3.3)

Retain the Rev2 filename for compatibility. The December 17 Stage 3A review adds H3c, separate strength selection, shared-task gradient diagnostics, collision/coverage checks and cautious interpretation. Earlier completed procedures and future SSL/holdout design remain unchanged except explicitly clarified. This is a protocol revision, not new GPU evidence.

---
<!-- SECTION_11_END -->
