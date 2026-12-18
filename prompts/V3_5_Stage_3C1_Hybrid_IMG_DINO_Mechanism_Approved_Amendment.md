# V3.5 — Approved Stage 3C-1: hybrid IMG–DINO and mechanism diagnostic
Date: 2026-12-17. Forward-only execution amendment. Stage 3B is verified; Stage 3C-1 and 3C-M are authorized under the following refinements. Stage 3C-2, Stages 4–5, new SSL and independent holdout evaluation are NOT authorized.

## 0. Read first; precedence and worktree protection

Read the following in the local repository:
- `prompts/DINOv3_ExPLoRA_V3_Intensity_Aware_Physics_Guided_Staged_Agent_Prompt_Rev2.md` (master).
- `prompts/V3_4_Stage_3B_IMG_Stage_3C_Amendment.md`.
- `V3_STAGE_STATUS.md`, including Stage 3B verification and Stage 3C handoff.
- `reports/v3/stage_03b/verified_job63389149/agent_checks/decision.json`.
- `reports/v3/stage_03c/proposal_r1/PROPOSAL.md` and `matrix.json`.
- The pinned earlier sealed evidence and protocol identified by proposal_r1.

This amendment approves the r1 proposal subject to the decisions and scoped corrections below. It supersedes the previous immediate-task pointer and the r1 automatic advance rule; otherwise retain the registered architecture, recipes, controls, metric definitions, evidence requirements and split protections. Do not reopen Stage 3A head selection or change any sealed earlier result. Check local/remote identity and git status before any edit or sync. Preserve uncommitted local work; never reset, force-pull, discard, overwrite or stash unrelated changes. If a conflict blocks safe integration, report it. Create a versioned r2 freeze of the approved Stage 3C design and machine-readable matrix (retain proposal_r1 unchanged). Update the master prompt current-task pointer and status with the new amendment path and freeze fingerprint. Record every scoped difference from r1, exact decision rules, diagnostics, sources, resource estimate and any remaining uncertainty. Do not change the design after examining new development results.

## 1. Accepted Stage 3B evidence and research question

Job 63389149 verified: all production (10/10), independent (31/31) and agent checks (8/8) passed; 1,422 checksums match. Runtime about 49 min / 0.82 A100-h. No new SSL was performed.

Physical minus original composite frame-balanced linear IR-AP@2px:
- H1/e020 primary +0.0021 [−0.0016,+0.0043], 5/7 families.
- H0/e020 +0.0022 [−0.0017,+0.0049].
- H0/e050 +0.0002 [−0.0026,+0.0016].
- Matched-budget head-by-encoder interaction −0.0001 [−0.0015,+0.0012].
- Physical minus Poisson under H1 −0.0006 [−0.0009,−0.0004].

All archived SSL encoders show NO_MEANINGFUL_GAIN under the locked readouts and +0.010 planning delta. Offsets improve all encoders similarly. At 4 mrad the physical SSL composite difference is −0.0036 (0/7); no encoder recovers missing frame-specific content. Fixed-threshold false positives decrease together with recall; weakest-quarter recall drops by about 0.0126. This is consistent with a calibration shift, not established better detection. IMG/e050 remains the strong benchmark (0.334 composite IR-AP, approximately +0.11 over the token heads). IMG clean 4 mrad IR-AP improves from 0.167 at e020 to 0.284 at e050. The two SSL seeds in each arm give almost identical H0 training losses, but loss similarity alone does not prove encoder identity. The findings bound these archived u500 checkpoints and tested recipes, not SSL in general.

We now ask: does frozen pretrained DINO contribute task-relevant complementary information beyond a competent image-only CNN? The objective is not to force DINO to win. Distinguish inaccessible sub-token spatial information, readout limitations, complementary contextual information, and invariance that does not aid Bragg localization. A null hybrid result is not proof that all DINO or SSL representations lack information.

## 2. Five approved decisions

1. **Architecture:** approve proposal_r1's full-resolution IMG plus residual token injection. Keep IMG's 7 dilated 3×3 convolutions of width 32 (dilations 1,1,2,4,8,16,1), then 1×1 output of centre, two offsets and strength. Frozen normalized block-2 (0-based) DINO tokens [B,384,16,16] → zero-initialized 1×1 projection P (384→32, weight and bias zero) → fixed bilinear U16 (align_corners=False), added after conv 3 + GELU, before wider-context layers. The image pathway remains full-resolution. No architecture, layer or fusion-point search. Trainable parameters: IMG 56,516; hybrid 68,836. Measure inference cost including frozen encoder. Token centers at 16i+7.5 in matching detector coordinates.
2. **Budget:** e050 primary; retain e020 checkpoint/scoring as a registered secondary diagnostic from the same training run. Do not choose a winner by e020. The training budget is justified by IMG's substantial late improvement at 4 mrad.
3. **Staging:** approve Option A with a stricter human decision gate: implement 3C-1 and 3C-M ONLY. Verify and report before any 3C-2 implementation or execution. A positive result supports a later request for 3C-2; it is not automatic authorization. Inconclusive results require the smallest discriminating follow-up or stop. A negative original-DINO result generally supports stopping the current hybrid investigation, not a universal claim against SSL.
4. **Mechanism:** include optional 3C-M as an approved scientific diagnostic.
5. **Seeds/controls:** accept h0 = (probe 17, order 29), h1 = (probe 19, order 31) for all 3C-1 training arms. Drop separate zero-feature TRAINING arm; retain the bitwise parity fixture and add inference-only zeroed-injection ablation. Retain separately trained wrong-frame and active capacity-matched random-patch controls.

## 3. Authorized 3C-1 matrix and invariants

| Arm | Feature input | Head seeds |
|---|---|---|
| IMG | No token branch; h0 parity refit/reuse | h0, h1 |
| HYB-orig | Frozen original DINO block-2 tokens | h0, h1 |
| HYB-wf | Frozen original tokens from registered donor frames during training and evaluation | h0, h1 |
| HYB-rp | Frozen keyed random Conv2d(3,384,16,stride=16) patch embedding of same model input, non-affine per-token LayerNorm | h0, h1 |

Eight fits including IMG parity refit. Same 1,575 training frames, registered FreshFit recipe, AdamW, batch size 64, 25 updates/epoch, centre/offset/strength targets and losses, preprocessing, precision, optimizer, head starts and batch order matched by head seed. No tuning. Pin original cache and DINO digest; confirm frozen eval mode and no encoder gradients. Donor mapping must stay within split, match registered conditions/angle/depth and never use donor targets. Verify donor feasibility for every condition; report any mismatch rather than silently changing mappings. Random-feature arm matches trainable parameter count and pathway, not total frozen compute or feature distribution; pin the random embedding and report that one random basis does not span all such alternatives.

Preserve all six evaluation conditions, original composite weights and masks, metric code, decoder/no-second-NMS rule, 2 px and 0.05 inverse Angstrom matching, threshold 0.5, paired whole-family draws, family rows, data/seed conventions, and all registered endpoints. The seven open development families have informed design; no fresh validation/test access. No more data, optical conditions or doses are authorized. Strength is secondary and I_ref is potential-derived A7 peak height, not calibrated measured intensity.

Reuse cached features and sealed IMG scores only with exact provenance/identity and proposal_r1 parity requirements. Record actual cost, parameter counts and storage. Keep h0/h1 individual results, paired differences, and averaged head-seed contrasts. Two head seeds are not a reliable estimate of population-level seed variance; show their individual effects and family intervals conditional on these seeds. Do not treat frames or seed-family combinations as independent replicates. Report all seven family effects, all eligible peaks before strata, and original protocol caveats.

## 4. Approved additional low-cost diagnostics

Register exact measurement cadence, sample set and handling of near-zero denominators before execution. Use deterministic training-only examples and existing training telemetry wherever possible. Do not let diagnostics change the recipe or select a checkpoint.

### 4.1 Branch learning and contribution

On the hybrid arms, monitor at initialization and fixed training updates/checkpoints (reuse Stage 3A audit cadence where feasible, e.g. 0,25,125,500,1000,1250, plus e020/e050 as appropriate):
- P weight and bias L2 norms, gradient norm before optimizer step (unscaled if mixed precision), finite values and nonzero-gradient/parameter-update checks.
- RMS or L2 of U16(P(z)) relative to the CNN feature immediately before addition on matched training examples. Report numerator, denominator, ratio with defined epsilon/zero handling and per-example variation, not just an aggregate.
- For the first optimization step verify P receives a meaningful nonzero gradient and the hybrid output is exactly IMG at initialization for the same head seed. Record actual movement away from zero; do not impose arbitrary new performance gates on a small contribution.
- Instrument without mutating model/optimizer/RNG or batch order; add a fixture for audit noninterference. No loss weight changes, branch rescaling, new gates or tuning based on diagnostics.

Interpretation: a near-zero branch may indicate the hybrid learned to ignore the features or that optimization did not exploit them. A nonzero branch is not proof of useful information; rely on paired performance and intervention controls.

### 4.2 Inference-only ablations and distinct wrong-frame controls

For trained HYB-orig at e050 evaluate on the registered clean and four physical-composite conditions, both head seeds:
- own x and own z (normal);
- own x and donor z (token-only wrong-frame; pixel input unchanged);
- own x and injection tensor set exactly to zero AFTER projection/upsampling (removes bias too, retains trained CNN body).

Reuse proposal_r1's inference-only reliance evaluations. Zero injection is not the separately trained IMG baseline; it is an intervention on a hybrid whose CNN weights may have co-adapted to DINO. Do not train another zero-feature arm. If full rescoring materially exceeds estimate, predeclare a deterministic reduced diagnostic scope (at minimum clean and all angles, with 4 mrad highlighted) before any new results, record cost and rationale; do not silently omit or select favorable cases.

Distinguish these from the full-input wrong-frame content control (predictions generated from donor image and its corresponding features evaluated against target-frame labels, with the original registered donor/mean-map methodology). Keep token-only ablation margins and full-input content margins separately named in tables, plots and code. Mean-training-map remains a registered full-input content control. Inference ablations are diagnostic, never selection endpoints; a performance drop measures reliance under that intervention, not necessarily causally unique DINO information.

### 4.3 Archived SSL seed similarity

Use archived checkpoints/tokens where feasible; no SSL training or extra broad encoder evaluation. Directly quantify pairwise differences for physical s0 vs s1, Poisson s0 vs s1, and optionally original/physical/Poisson comparisons. Report tensor identities/digests and parameter relative L2 distance (denominator convention explicit), per-layer differences, cosine or normalized token differences on fixed matched training/open-dev examples (same preprocessing and token layer). Exclude non-floating buffers from floating distance and record their identities separately. Verify same architecture and tensor alignment; distinguish trainable/adapted tensors from frozen base tensors so a global distance does not obscure changes. Report all and adapted-only norms when possible. If checkpoints/caches are unavailable, state what could not be measured and do not infer encoder equivalence from downstream loss similarity. Keep this bounded and diagnostic.

## 5. Approved 3C-M mechanism experiment

Use proposal_r1's matched H0 probe (1×1 384→256 followed by pixel_shuffle(16)), within-patch centre occupancy target, same FreshFit recipe, e050, h0. Compare frozen random patch embedding, original DINO initial patch embedding (before transformer blocks), block 2, and block 11. Reuse exact block-2/e050 only when probe, inputs, normalization, target and scoring identity are verified. Use consistent per-token normalization and explicitly document what norm=True means for intermediate transformer layers and the pre-transformer features. If the normalization convention differs, identify the confound; match it or label an explicitly different diagnostic, without altering sealed H0. Verify shape/order/patch centers, absence of target leakage, and comparable initialization. No encoder gradients or layer search.

Evaluate own vs donor features, 1/2/4 mrad (especially 4), weak/strong peaks, overlap and visibility strata, full-input content margins. Perform registered half-patch shift (8,8) px on clean examples with correct coordinate remapping, identical common support and border exclusion; include IMG convolutional reference and report exact padding/support convention. Avoid interpreting interpolation artifacts or unequal masks as information loss.

Possible readings:
- Random > learned patch embedding: learned projection may expose less task-relevant within-patch information to this probe than the tested random projection.
- Initial patch > block 2/11: contextualization may obscure linearly accessible position information.
- All token probes poor relative to IMG: the tested linear probes do not readily extract localization information; not proof of absence.
- Hybrid gains above all controls: complementary task-relevant value under this tested recipe; not proof DINO alone preserves all spatial detail.

Report the paired family intervals and effect sizes. Mechanism results are diagnostic and cannot change the registered primary decision. Keep cost bounded (~0.25 A100-h as estimated); do not expand to nonlinear probe searches or reconstruction training.

## 6. Registered decisions and reporting

Keep proposal_r1's primary composite frame-balanced linear IR-AP@2px at e050, +0.010 planning delta, AP guard (lower bound > −0.010), weakest-quarter recall guard (lower bound > −0.03), family-paired 95% percentile intervals with 2,000 draws, head seeds paired and averaged inside each draw. Retain e020, per-condition/angle, strength, reliance, mechanism, collision and localization outcomes as diagnostics. No retrospective metric or threshold choice.

D contrasts:
- Δ_IMG = HYB-orig − IMG
- Δ_rp = HYB-orig − HYB-rp
- Δ_wf = HYB-orig − HYB-wf

DINO_ADDS_VALUE requires Δ_IMG point estimate ≥ +0.010, both paired head-seed point differences > 0, its lower bound > 0, Δ_rp and Δ_wf lower bounds > 0, and both guards against IMG. NO_MEANINGFUL_GAIN if Δ_IMG upper bound < +0.010. Otherwise INCONCLUSIVE. The planning delta is a point-effect threshold, not proof that the true gain exceeds +0.010; report that distinction. Preserve the intersection of requirements rather than claiming success from one favorable contrast.

Replace r1 labels CAPACITY_EXPLAINED and CONTEXT_ONLY with cautious labels CAPACITY_NOT_RULED_OUT and FRAME_SPECIFIC_VALUE_NOT_ESTABLISHED when corresponding control intervals include zero and the preceding conditions in r1 hold. An interval containing zero does not demonstrate equivalence or explain a mechanism. If control lower bounds fail for other reasons, including a clearly negative contrast, report exact direction and intervals, and do not label it equivalence. Retain any other r1 guards and hierarchy. For 4 mrad recovery beyond IMG require both the lower bound on clean content-margin difference and the lower bound on clean IR-AP difference above zero; report magnitudes and practical adequacy separately.

Report all primary/secondary metrics per the proposal: AP, IR-AP, intensity-weighted recall, recall at fixed precision, fixed-threshold precision/recall and FP/frame, strongest-10% and weakest-quarter recall, coverage and conditional/unconditional localization, grid tying, close pairs/collisions/out-of-mask, strength calibration/log and linear MAE/Spearman/TP-FP strengths/A_int as applicable. Include training and development curves, branch diagnostics, side-by-side diffraction overlays, seed/family tables and confidence-interval plots. Distinguish ranking improvements from score calibration, supervised head performance from SSL effects, and strength proxy from experimental intensity. No claim of dose generalization (one dose) or independent generalization (reused open development).

## 7. Staged next decision — NOT authorization for 3C-2

After successful independent verification of 3C-1 plus 3C-M:
- DINO_ADDS_VALUE: propose 3C-2 with all four archived SSL encoders and paired h0/h1, same frozen architecture and budget, physical/original, Poisson/original and physical/Poisson contrasts under r1's S/P rules. Wait for explicit approval.
- INCONCLUSIVE: identify smallest discriminating follow-up (or stop); do not automatically run SSL arms. Quantify uncertainty and control outcomes.
- NO_MEANINGFUL_GAIN with informative upper bound: generally stop current hybrid investigation; recommend a bounded next research direction such as high-resolution CNN-based SSL, smaller patches, or domain-specific representations. Do not conclude adapted DINO could never complement IMG. If evidence warrants a specific exception, propose it for approval, not execution.

No new SSL, broad tuning, independent holdout, Stage 4 or Stage 5 now. A later research direction requires its own approved forward protocol revision; existing H* and H_I selections remain unchanged. The eventual flow-matching model should use independently validated representations, not automatically DINO.

## 8. Engineering, resources and handoff

Implement only 3C-1 + 3C-M in the existing V3 pipeline. Follow r1's pins, known-answer IMG h0 refit/parity, deterministic random features, alignment/derangement and gradient/initial-function fixtures, exact cache identities, finite outputs, receipts/resumability, no-import independent checker, notebook Section 6C replay and SHA256 seal. Extend independent verification to reconstruct primary D decisions and audit new diagnostics from saved evidence. Do not invent passing checks. Save enough evidence for verification while avoiding redundant huge dumps; define output schema and exact paths. No modification of sealed snapshots.

Estimated 3C-1 + 3C-M: 2.55–2.85 A100-h before additional diagnostics (one A100 40 GB, nominal 4 h request, ~3–4 GB scratch per stage as r1 estimate). Re-estimate including inference ablation scoring, seed diagnostic, branch telemetry and storage; if new work materially increases cost or cannot fit safely, report a bounded registered plan and obtain approval for material scope/budget change. Use current Perlmutter configuration and existing project account/QOS conventions; verify availability rather than assuming. Only Iman submits GPU jobs. Agent runs inexpensive local CPU checks; GPU/real-data preflight, fits, scoring, notebook, independent checks and seal in user-run allocation. If needed split into registered resumable units, not outcome-adaptive ones.

Return:
- precise list of changes and updated r2 freeze/matrix, fingerprints, source pins, status and next authorized action;
- CPU tests actually executed and pending GPU checks;
- working directory and exact one-copy-paste sbatch command (or first work unit) with expected wall time, A100-hours and resource/storage requirements;
- expected evidence folder, notebook, main metrics and decision files, logs and what Iman must send back.

STOP after implementation/preparation. After Iman runs the job, verify sealed evidence and independently reconstruct decisions, summarize scientific findings in plain language with numbers, explain all limitations, preserve snapshot and update the status. STOP again for Iman's decision about 3C-2 or an alternative. Do not continue automatically.

## 9. Immediate instruction

Read this V3.5 amendment with the master, V3.4 and proposal_r1. Freeze the approved r2 design before new results. Implement Stage 3C-1 + 3C-M only, including the bounded additional diagnostics. Provide Iman the exact command to execute and wait for verification. Preserve all earlier work and protocols.
