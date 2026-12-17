# V3.4 — Stage 3B authorization and Stage 3C IMG/DINO investigation
**Date:** 2026-12-17  
**Scope:** Forward-only amendment to the V3.3 master prompt. Iman approves proceeding with Stage 3B and requests a bounded Stage 3C design after its verification. This document is an execution handoff, not new experimental evidence.

## 0. Read first and precedence
Read these files from the current local repository:
- `prompts/DINOv3_ExPLoRA_V3_Intensity_Aware_Physics_Guided_Staged_Agent_Prompt_Rev2.md` (master, V3.3 despite filename), especially Sections 7, 8–11.
- `V3_STAGE_STATUS.md`, including the verified Stage 3A result.
- `reports/v3/stage_02c/freeze_r2/` (registered Stage 3A design).
- `reports/v3/stage_03a/verified_job63381268/agent_checks/decision.json` and its sealed evidence.
- The verified Stage 1A, 1B, 2A and 2B snapshots referenced by the status/master.

This amendment supersedes the completed Stage 3A immediate task in master Section 11 and adds the following scoped instructions to Sections 7.4 (V3-03B/C) and the subsequent stage transition. Every other frozen design, metric, split, gate, comparison and holdout rule remains binding. Do not replace historical results, alter freeze_r2, or reopen H* selection. Check git status and local/remote identity before editing; never reset, discard, overwrite or stash unrelated work without approval. Reconcile any uncommitted verified Stage 3A work nondestructively. Do not assume that a remote file is newer than the local evidence. Record the amendment path/version in the local status and master prompt's current-task pointer, preserving previous instructions as history. If conflicts prevent safe integration, report them rather than forcing a pull.

## 1. Accepted Stage 3A findings and scientific motivation
Engineering passed (job 63381268); the registered choice is H* = H1/e020, H_I = H2/e020 (PROVISIONAL), 4 mrad mechanism UNRESOLVED. Preserve these decisions.
- Composite frame-balanced linear IR-AP@2px: H0/e050 0.211229, H1/e020 0.219777, difference +0.008549 [−0.000985, +0.020419] (6/7 families): pragmatic tie, not established superiority. AP improves +0.0080 [+0.0032,+0.0150]. Same-budget offset effect at e020 +0.0174 [+0.0085,+0.0254].
- H1's gain concentrates at 2 mrad; at 4 mrad clean its IR-AP change is −0.0031 [−0.0085,+0.0049] and its anchor content margin remains −0.0108 [−0.0418,+0.0116]. Offsets do not recover missing frame-specific content.
- IMG, an encoder-free 56,516-parameter FCN, reaches composite IR-AP 0.317/0.334 (e020/e050). At 4 mrad clean IMG/e050 exceeds H0/e050 by +0.204 [+0.106,+0.309] (7/7); its own-vs-control margin is +0.238 [+0.144,+0.338]. It is a strong supervised diagnostic baseline, not a selectable Stage 3A candidate.
- H3c/H3/H3m overfit under the registered recipe; H3 compresses 384 channels to 32 then interpolates spatially by 16. This does not establish that DINO tokens lack the necessary information.
- Stage 2B found that at 4 mrad median Bragg-center spacing is 8.33 pixels, compared with 16-pixel DINO patches. Tokens show frame specificity but that is not proof of sub-token localization or target-strength information.
- H_I improves matched log-MAE over a constant predictor, but has large absolute error and substantial false-positive burden. I_ref is the potential-derived A7 peak-height proxy, not calibrated measured diffraction intensity.
- Stage 1A (H0) found physical−original +0.00021, Poisson−original +0.00033, physical−Poisson −0.00012 in composite IR-AP; none establish the registered +0.010 meaningful gain.

The goal is to determine whether DINO/SSL adds task-relevant information beyond a competent high-resolution image-only detector, not to force DINO to win. The Stage 3A result warrants investigation, not a retrospective change to the registered outcome. All numbers above are from existing verified summaries; rederive/pin exact values in implementation where needed.

## 2. Stage 3B — authorized implementation now
Implement only Stage 3B in this session. Use the five Stage 1A archived encoders at u500 (original DINO, physical s0/s1, Poisson-only s0/s1). No new SSL or encoder optimization.

### 2.1 Registered matrix
| Arm | Encoders | Purpose |
|---|---|---|
| H0/e050 | all five | historical reference; reuse exact verified Stage 1A evidence |
| H0/e020 | all five | matched-budget diagnostic; reuse only when identity verified |
| H1/e020 | all five | locked primary H* |
| H2/e020 | all five | separately approved secondary H_I if incremental cost negligible |
| IMG/e020 and IMG/e050 | encoder-free; use archived Stage 3A | fixed supervised external-to-DINO benchmark; not selectable |

H2 is authorized as a matched secondary comparison if its incremental cost is negligible (target at most ~0.1 A100-h additional; if greater or requiring material changes to the job, report and defer for approval). H2's detector branches must equal H1 bitwise wherever the registered identities apply. Never replace the primary detector with H2, invent a strength metric for H0/H1, or run H2 for only favorable encoders. If deferred, record why. Reuse the IMG outputs without retraining or tuning; verify masks, partitions and scoring compatibility, otherwise label noncomparable and propose a fix rather than silently comparing.

### 2.2 Design invariants and analysis
Use the registered FreshFit recipe, same training frames, labels, batch order, initialization, optimizer, precision, head architecture, decoding, coordinate/matching conventions, six conditions, original composite weights, all masks and family draws. Freeze encoder weights and verify identity. Use the Stage 1 contrast hierarchy, +0.010 planning delta and AP/weakest-quarter guards exactly as registered. Use the original paired whole-family inference scheme and report individual SSL seeds as well as paired seed averages; do not interpret seven families or two seeds as a large independent sample. Keep all-eligible outcomes primary. No fresh validation/test data, no development-driven hyperparameter changes, no modification to frozen thresholds/gates.

Required contrasts: physical−original, Poisson−original, physical−Poisson under each locked detector; H1−H0 within encoder at e020; H1/e020 versus historical H0/e050 separately; the head-by-encoder interaction (e.g., [physical H1−original H1]−[physical H0 e020−original H0 e020]) as a prespecified diagnostic, using paired family draws. Do not infer interaction merely from differing significance across arms. Evaluate H_I separately using its registered strength metrics and report the reference convention and FP burden.

Report:
- composite and per-condition AP, IR-AP, weighted recall at precision 0.25, fixed-threshold precision/recall, FP/frame, strongest-10% and weakest-quarter recall;
- 1/2/4 mrad separate outcomes, with 4 mrad clean own/wrong-frame/mean-map content margins, paired comparisons, grid tying, visibility/overlap strata and the previous mechanism criteria (diagnostic, not a new selection endpoint);
- conditional localization, unconditional reference recall and coverage at registered tolerances; collision/close-pair and out-of-mask audit (do not add second NMS or change decoding);
- strength calibration, matched log/linear MAE, Spearman, TP/FP strengths and A_int only for valid strength heads, if H2 included;
- benchmark IMG/e020/e050 alongside DINO arms at corresponding budgets; report absolute gaps and paired family intervals where comparable; do not interpret unmatched capacity or budgets as an isolated causal effect;
- tables, family/seed uncertainty, representative diffraction overlays with isolated/overlapping reflections, and plain-language conclusions. Distinguish offset improvement from representation improvement and frame specificity from physical peak recovery.

### 2.3 Implementation, execution and verification
Follow existing V3 conventions rather than building a parallel pipeline. Pin upstream seals, identities, exact config, metric/selection code, receipts/resume behavior and expected outputs. Add CPU fixtures and independent recomputation checks; require GPU/data preflight in the user-run job. Include real-data execution, notebook replay with saved outputs, verification and seals in the user's run. Reuse exact cached features, fits and partitions whenever justified by hashes/provenance. Record which are reused vs newly computed. Do not do expensive real-data inference or GPU execution in the coding-agent environment; Iman submits jobs.

Budget target: approximately 1 A100-hour on one A100 40 GB, request ~2 hours if preflight/estimated scope permits. Re-estimate after implementing (including secondary endpoints and scoring). If needed divide into registered resumable work units without adapting to interim development results. Do not launch a broader experiment to fill the allocation.

Return the exact working directory and one runnable sbatch command, expected `reports/v3/stage_03b/job_<id>/` outputs (or the repo's documented consistent name), notebook, verification instructions, estimated time/cost, CPU checks actually run, pending GPU checks and what Iman must return. Update `V3_STAGE_STATUS.md` and the session handoff. STOP for Iman's execution. On a later session verify the returned job, seal a read-only verified snapshot and update the status. Do not claim a job succeeded before verification.

## 3. Stage 3C — prepare a proposal only after 3B is verified
The following defines the requested investigation, not authorization to implement/train it. Do not start 3C code, GPU jobs or new SSL until Iman approves a concrete frozen design and budget. Stage 3C extends the existing readout-vs-representation question; do not change the original Stage 3A winner. Keep the master prompt's remaining Stage 4/5 requirements unless Iman later approves a registered revision.

### 3.1 Scientific hypotheses
H-A: useful sub-token information is lost or difficult to access in frozen DINO tokens.
H-B: DINO preserves useful information but the tested readouts cannot extract it.
H-C: DINO supplies complementary specimen/context/optical-robustness information when a CNN retains pixel-level geometry.
H-D: physical SSL improves invariance without improving Bragg-center recovery beyond the matched Poisson control.
These are nonexclusive hypotheses. Neither a failed decoder nor good frame-retrieval similarity resolves them. A successful hybrid shows utility under the tested design, not that DINO alone preserves every relevant pixel detail.

### 3.2 Small, controlled experiment to propose
Start from the successful IMG body, preserving its high-resolution pathway and the same model-input transform, labels, losses and output semantics (center, offset, strength). Add a simple frozen-DINO conditioning/fusion path: e.g., learned low-dimensional projection with token-grid conditioning or residual modulation of the image features, retaining a direct pixel-level pathway and a well-defined near-zero initial contribution. Do not repeat H3's compression+bilinear reconstruction as the sole localization pathway. Choose one architecture before looking at new development results; explain spatial alignment, patch coordinates, layer choice and parameter counts. Avoid broad searches.

Propose these arms, with matching head seeds, budgets, data, optimizer, initialization conventions and evaluation:
1. IMG (reproduce/archive exact original baseline where appropriate).
2. IMG + original frozen DINO.
3. IMG + physical SSL frozen DINO (both archived seeds).
4. IMG + Poisson-only SSL frozen DINO (both archived seeds).
5. Same hybrid with wrong-frame/shuffled DINO features as a negative control. Specify deterministic train and inference mappings, with no target leakage and no crossing splits. Where useful match angle/optical condition without target information. Distinguish a separately trained shuffled-feature control from inference-only shuffling of a trained hybrid (complementary reliance diagnostic, not a capacity-controlled training comparison).
6. Capacity-matched IMG or a matched active image-only auxiliary branch, plus a zero-feature fusion diagnostic if affordable. A zeroed input alone may disable effective trainable capacity and is not by itself a sufficient parameter-matched control.

Use archived token caches if valid. No new DINO training. Propose a small number of registered matched seeds (at least two head seeds if feasible; otherwise justify a staged plan and distinguish encoder seeds from head seeds); one predeclared primary training budget, e.g. e020, with e050 only if justified and registered. Reuse baseline evidence only when training/seed/budget identity holds. If cost is too high, propose staged matched subsets with explicit stop/advance criteria rather than testing only favorable SSL arms. Report trainable and total parameters separately and incremental inference cost including the frozen encoder. Account for CNN training and token extraction.

### 3.3 Optional mechanism diagnostic (bounded, proposal only)
Compare initial patch embeddings (before transformer contextualization), block-2 tokens and at most one deeper layer under a common low-capacity matched probe. Consider within-patch Bragg-center occupancy/offset or a defined intensity-aware local target, using existing train/open-dev families and identical labels/controls. Alternatively test reconstruction of measured local pixel detail as a distinct diagnostic; reconstruction alone is not Bragg-center evidence. Evaluate real-vs-shuffled features, sub-patch shifts with consistent coordinate remapping and valid common support, and 4 mrad overlap/visibility strata. Specify whether information was lost at patch embedding, contextualization, or could not be recovered by the tested probe; avoid making a causal claim that exceeds the comparisons. Do not add an expensive reconstruction experiment if a simple diagnostic suffices.

### 3.4 Decision rules to register before new fits
Keep composite frame-balanced linear IR-AP@2px as primary, +0.010 planning delta as the default minimum meaningful improvement, existing AP/weakest-quarter guards and family-paired intervals. Define exact success/inconclusive/no-meaningful-gain rules in the proposal using the registered hierarchy; a point gain alone or an interval merely including zero is not proof of superiority/equivalence. Report 4 mrad clean content margin and paired improvement (both lower bounds above zero for evidence of recovery) with all-angle and per-angle results, collision/coverage and FP burden.

Separate three comparisons:
- **DINO incremental value:** matched original-DINO hybrid vs strong IMG and capacity/feature controls.
- **SSL incremental value:** physical hybrid vs original hybrid; Poisson hybrid vs original hybrid.
- **Physics-specific value:** physical vs matched Poisson hybrids, averaged over archived encoder seeds, with per-seed results.
Compare against matched controls, not the weakest DINO baseline. Predeclare contrasts, multiplicity/interpretation, operating points, effect sizes and treatment of uncertain outcomes. Keep strength secondary, with absolute errors and calibration separated from A_int. If improvements are confined to 4 mrad or other diagnostics, label them explicitly and do not silently redefine the primary endpoint.

If DINO adds meaningful value, propose further SSL work using the complementary architecture only through an approved forward protocol revision and a subsequent independent evaluation. If DINO adds no meaningful value within informative intervals, prioritize strong image-based representations, smaller-patch or domain-specific encoders, or CNN SSL in a separately approved study. If inconclusive, propose only the smallest discriminating follow-up or stop. Do not abandon DINO universally or claim IMG generalization from these open-dev results. Keep Stage 4/5 frozen until Iman decides whether to revise their readout/architecture. Eventually use the best independently validated representation for downstream flow matching, not automatically DINO.

### 3.5 Proposal deliverables and stop
After 3B verification, produce a readable Stage 3C proposal and machine-readable matrix/decision rules, identifying exact sources, controls, expected GPU hours/storage, seeds, trainable/total parameters, cached evidence, checks, data/split protections and candidate interpretations. Explicitly separate approved 3B from proposed 3C. Keep old seals immutable. Report that development families have already informed diagnosis/design/selection, one dose was tested and strength labels are potential-derived; fresh independent validation/test must remain untouched. Wait for Iman's explicit approval of the design before coding or training 3C.

## 4. Immediate action
Read this amendment and the master prompt; check the current worktree and evidence pins; implement and prepare **Stage 3B only**. Iman has approved the registered five-encoder matrix and conditionally the matched secondary H2 endpoint. Do not execute GPU jobs yourself. After the user-run job, verify and explain the result, then propose Stage 3C and STOP. No new SSL, no independent holdout, no retroactive re-selection, and no broad tuning.
