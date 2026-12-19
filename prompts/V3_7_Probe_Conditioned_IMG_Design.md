# V3.7 · Can a probe correlation channel help IMG find weak Bragg centers?

**Stage 3D · Proposal r1 · December 18, 2026 · Design only**

Write one costed protocol for review. The practical question is whether the image detector can find more true centers at the same false-positive burden. The scientific question is how much information is needed to achieve that gain. A single fixed template, the convergence angle and the actual vacuum probe have very different acquisition requirements.

**Stop after the proposal.** Read code, existing reports and permitted metadata. Do not implement the experiment, run numerical audits on arrays, simulate, train, infer, rescore, submit a job or open reserved data. No Stage 3C-2, new DINO work, Stage 4 or Stage 5. Iman reviews the design and decides whether to proceed.

## 1. Start from the verified result

Work in `/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset`. Check the current branch, status and any existing proposal. Preserve staged and unstaged work. Read [V3 status](../V3_STAGE_STATUS.md), the [replay report](../reports/v3/stage_03c_replay/verified_job63454506/REPORT.md), its [verification decision record](../reports/v3/stage_03c_replay/verified_job63454506/agent_checks/decision.json) and [freeze r3, sections 4–5](../reports/v3/stage_03c/freeze_r3/DESIGN.md). Use [alternatives, sections 1, 2 and 4](Bragg_Detection_Alternatives.md) as background. This prompt updates the proposed arms and the angle-only stopping rule for future work. Keep every sealed result and protocol intact. Use the [master prompt](DINOv3_ExPLoRA_V3_Intensity_Aware_Physics_Guided_Staged_Agent_Prompt_Rev2.md) for the execution and split rules.

- **DINO is closed for the tested recipes.** Stage 3B physical SSL minus original was +0.0021 composite IR-AP (95% family interval −0.0016 to +0.0043), below the +0.010 target. The separate 3C-1 hybrid remains inconclusive. Keep IMG as the working baseline.
- **Why test the input?** At 650 false positives (FP) per frame, 78.2% of IMG's missed weakest-quarter references had no decoded candidate within 2 px. This was the largest category in all seven families. Even across the complete list, 62.5% of **all** weak references lacked a nearby candidate. These percentages have different denominators. They describe this decoder and cannot establish physical invisibility.
- **Why control the number of calls?** At 50 FP/frame, IMG's weak recall was 0.0426 and intensity-weighted recall was 0.3057. The complete list reached 0.3752 weak recall at about 1,375 FP/frame. Use those rows as checks on metric definitions. B650 remains a diagnostic.

## 2. Change only the third input channel

Use the same linear measured frame $M$ in every arm, including exactly the same count realization. Write $(X_1,X_2,X_3)$ for the actual [preprocessed IMG tensor](../src/dinoexplora_pilot/views.py#L124-L145). The three copies of the log-windowed image receive channel-specific means and standard deviations. Require bitwise parity for the full baseline and for channels 1 and 2 of every variant.

| Arm | Model input | What the comparison tests |
|---|---|---|
| IMG | $(X_1,X_2,X_3)$ | Existing full-resolution detector |
| IMG-Fixed | $(X_1,X_2,Z(M,P_0))$ | Can generic filtering help? |
| IMG-Angle | $(X_1,X_2,Z(M,P_\alpha))$ | Does adapting the disk size to the acquisition angle help beyond fixed filtering? |
| IMG-Matched | $(X_1,X_2,Z(M,P_{\mathrm{actual}}))$ | Does the actual probe help beyond what the angle explains? |

Use $Z(M,P)=T(C(M,P))$, with the existing [hybrid_response](../src/dinoexplora_pilot/v2/controls.py#L153-L178) on linear data, centered unit-sum kernel and exponent 0.15. This is Fourier correlation. Specify one shared, signed-response scaling $T$ with constants fitted on training inputs alone. Document its formula, population, precision, clipping and zero-scale handling. Use identical scaling in every comparison, including swaps. Never compute a noisy frame's feature from its clean parent. Never change the dose, mask, image normalization or labels when changing the kernel.

- **Fixed** uses one deterministic nominal 2 mrad training template across all frames. Require $P_0=P_{\alpha=2.00}$.
- **Angle** uses one standard template per effective semiangle, with everything else held fixed. Define a reproducible reference-aperture or instrument calibration rule anchored to training data. Account for sampling, energy, centering, cropping and aperture edges. The nominal settings are 1, 2 and 4 mrad. For `alpha105_E` use 1.05, 2.10 and 4.20 mrad if that calibration is available at inference. No rounding to the nearest nominal setting, specimen-specific information or lookup from the evaluated exposure's probe.
- **Matched** uses only the correctly paired vacuum `dataProbe` for the actual view. Explain how an experimental user would obtain it and what is available per scan versus per frame. Audit identifiers, pairing, angle, orientation and any specimen-linked simulation settings. Exclude target data, family identity, thickness and hidden simulator fields from the inputs. If experimental probe availability is unknown, flag it and separate a simulation-only test from a deployable claim.

## 3. Check whether the comparison is identifiable before spending GPU time

The [simulation](../src/dinoexplora_pilot/physics.py#L312-L331) saves the [peak-normalized entrance diffraction intensity](../src/dinoexplora_pilot/physics.py#L490-L499). In the ideal coherent, phase-only case at fixed aperture,

$$
P(\mathbf q)=\left|A_\alpha(\mathbf q)e^{-i\chi(\mathbf q)}\right|^2
            =\left|A_\alpha(\mathbf q)\right|^2.
$$

Defocus or astigmatism can change the specimen image while leaving this vacuum intensity essentially unchanged. [Different probe hashes](../reports/stage_03/verified_job62515410/independent_check/probe_sums.txt) alone cannot establish meaningful variation. A gain over a 2 mrad filter at 4 mrad could be explained entirely by the disk radius.

Design a **label-free check for a later approved run**. Separate clean training inputs from each open development condition. Compare normalized kernels, responses on the **same** $M$ and final model inputs within and across effective angles. Include a same-angle probe swap where supported, a translated-disk fixture, FFT origin, wraparound, finite values and precision checks. Specify relative L2, correlation, radial profile or radius, exact tensor equality and numerical tolerances justified by roundoff and calibration. Check that a systematic mismatch between template generators cannot masquerade as exposure-specific information. Lock the branch rules before viewing model outcomes.

| Evidence from that check | Required design branch |
|---|---|
| The actual probe is unavailable, unreliable or redundant at fixed angle | Omit the unique matched-probe claim. Keep IMG, Fixed and Angle if effective angle is usable. |
| Angle and Matched inputs are identical during training but differ at evaluation | Train once per seed and evaluate both inputs with the same weights. Measure the effect of swapping only the probe input at inference. |
| Meaningful within-angle variation survives into distinct training inputs | Include all four arms and pair their starts. Establish that matching helps beyond Angle and Fixed. |
| Only a common filter is usable | Limit the question to Fixed versus IMG if the filter is reproducible. |
| No reliable comparison remains, or there is leakage | Document the blocker, retain IMG and stop. |

Merge equivalent evaluations. Share a fit only after exact equality of all training tensors, targets, order, initialization and training settings. When differences fall below tolerance, drop the redundant arm explicitly. Variability only across angles can support a useful **angle-conditioned detector**. It ends the claim of additional exposure-specific information.

## 4. Hold training and evaluation constant

Trace the exact [IMG head](../src/dinoexplora_pilot/v3/readout.py#L196-L211), [training recipe](../src/dinoexplora_pilot/v3/stage03a.py), [seed parity](../src/dinoexplora_pilot/v3/stage03c.py) and [configuration](../configs/pilot_v3.yaml). Record any discrepancy before proposing a change.

- Use the unchanged 56,516-parameter network, center, offset and strength targets, 1,575 clean training frames from 21 families, paired h0/h1 starts and order seeds (17/29 and 19/31), batch 64, original AdamW schedule, losses, masks and 1,250 updates. Use e050 only. Keep decoding, nonmaximum suppression, refinement and the inclusive 2 px match radius fixed.
- Reuse verified IMG h0/h1 results only after checking the identities of the data, recipe, states, decoding, predictions and scoring against jobs 63381268 and 63426720. Specify exact parity tests and a fallback cost for missing evidence. Do not load checkpoints now.
- Use the same 525 frames from seven open development families in each condition. Report `clean` and `nominal_counted` separately. Combine `defocus_p_B`, `defocus_m_C`, `astig_D` and `alpha105_E` with weights 1/6, 1/6, 1/3 and 1/3 inside every draw.
- Reuse the pinned 2,000 paired whole-family resamples. Average paired seed differences inside each draw. Report 95% intervals, both seeds, each family and undefined counts. Intervals are conditional on these two seeds.

## 5. Specify what would change our decision

**Primary endpoint.** Use e050 physical-composite, frame-balanced linear IR-AP at 2 px. Declare one primary contrast against IMG from the input audit alone. Prioritize Matched when distinguishable and properly controlled, otherwise Angle, then Fixed. Never switch after seeing outcomes. Predeclare the remaining contrasts as controls or secondary analyses. State how multiple comparisons limit claims.

| Question | Evidence required in the proposal |
|---|---|
| Is the proposed detector worth advancing? | Versus IMG, require IR-AP gain ≥ +0.010, both paired seed differences positive and lower 95% bound > 0. Require the AP difference lower bound > −0.010. At the chosen operating rule require the weakest-quarter recall difference lower bound > −0.03. |
| Is generic filtering sufficient? | Show Fixed − IMG. If the more complex inputs lack convincing incremental benefit, favor the simpler filter only if it also clears the IMG safeguards. |
| Is the angle useful? | Show Angle − IMG and Angle − Fixed. Require a positive paired lower bound against Fixed for an incremental angle claim. |
| Is the actual probe useful beyond angle? | Show Matched − IMG, Matched − Fixed and Matched − Angle. Require positive paired lower bounds against **both** controls on the primary metric and a defensible same-angle comparison. Explain whether the effect is learned or comes only from an inference swap. |

Propose **50 FP/frame** as the main practical comparison, with 25 and 100 for sensitivity. Label this choice as new and subject to review. Set explicit numerical acceptance criteria for localization, excess false calls, candidate coverage and practical recall. State whether the project's +0.03 intensity-weighted recall gain is mandatory. Justify each choice before any new result. An upper bound below +0.010 rules out that target for this protocol. A wide interval leaves the question open. Retain IMG if the primary comparison or practical safeguards fail. A secondary win cannot replace a failed primary.

### How to distinguish new detections from extra guesses

1. **Candidate generation.** For weak references, measure the fraction with any refined candidate within 2 px over the complete post-NMS list. Report list lengths and FP/frame. Repeat at equal proposal counts per frame. Predeclare a common top-K rule, short-list handling, deterministic tie policy and how many frames are affected. Also report one-to-one recall, since one nearby candidate may cover multiple references geometrically.
2. **Operating points.** Follow [replay r3](../src/dinoexplora_pilot/v3/replay03c.py). Use ranked greedy matching across all references before stratifying. Recompute caps per arm, condition, seed and family draw. Keep entire tied-score groups and FP-only levels. Require rate differences ≤ max(1, 0.002 × budget) in every paired cell. Flag exhausted and unmatched comparisons. Report achieved rates, precision, count recall, intensity-weighted recall, strongest-tenth and weakest-quarter recall, and coordinate MAE on common true positives with their count and coverage. Development-label cutoffs cannot be deployed.
3. **Mechanism.** Rebuild missing-candidate, low-ranking and competing-assignment counts, including weak peaks recovered and lost relative to IMG. Report 1, 2 and 4 mrad under the pooled cutoffs, with each subgroup's actual FP rate. Prespecify an overlap diagnostic using reference spacing relative to the calibrated disk diameter. Pay particular attention to 4 mrad. A longer list alone cannot establish better candidate generation. Require improved full-list and count-controlled weak coverage with useful recall at matched FP burden to credit this mechanism.

Plan a compact figure for a future report with matched-FP recall curves and identical crops of predetermined development frames, including a crowded 4 mrad case. Mark recovered, lost and spurious centers. Choose examples by a reproducible rule independent of outcomes.

Limit all conclusions to simulated data, one dose, reused families and A7 reference heights. Separate center detection from diffuse-order recovery, indexing accuracy and experimental confirmation.

## 6. Deliver one proposal and stop

Create `reports/v3/stage_03d/proposal_r1/` for this new design. Reconcile any existing draft before writing. Leave earlier freezes and verification snapshots untouched.

- **`PROPOSAL.md`** should start with the decision requested, a one-paragraph rationale and the smallest informative experiment. Include formulas, the input checks and branches, outcome rules, failure cases, costs and independent verification plan.
- **`matrix.json`** should map comparisons to input sources, training identities, seeds, conditions, endpoints, controls, budgets and stopping rules. Mark shared fits and separate evaluations.
- **`sources.json`** should pin the revision, paths, available digests and evidence for reuse. Distinguish metadata checked now from numerical checks deferred to a future approved run. Identify missing inputs explicitly.

Estimate two, four or six new fits as applicable if IMG is reusable, plus the fallback for refitting IMG. Use historical timings with citations. Include feature preparation, inference, scoring, uncertainty estimates, independent checks, storage, peak memory, elapsed time and A100-hours. Include end-to-end latency with correlation in the future measurement plan. The replay's one-time CPU account exception has expired. Follow the standing `m5483_g` rule for planning. No allocation is authorized.

Check the proposal for internal consistency and update [V3 status](../V3_STAGE_STATUS.md) with the five handoff fields covering implementation, static validation, runtime testing, scientific validation and PI approval. Mark unrun checks and pending approval explicitly. Return the file paths, the recommended branch or unresolved availability check, the cost range and the decision needed from Iman. **Stop before freezing, coding or running the experiment.**
