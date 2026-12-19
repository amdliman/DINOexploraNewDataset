# Stage 3D · Freeze and implement the probe comparison for review

**V3.8 · December 18, 2026 · VS Code session prompt**

**Start only when Iman asks you to implement V3.8.** His instruction activates the amendments below for the protocol freeze, code and synthetic checks. Publishing this file alone grants no approval. **Stop before any scientific run.** Iman will review the implementation and decide separately whether to submit a job.

## 1. Recover the project state

Work in `/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset`. Check `git status` and the fetched `origin/main`. Preserve all local edits, staged files and untracked work, especially the proposal builder. Reconcile any newer implementation or freeze before writing. Never overwrite a sealed revision.

Read [V3 status](../V3_STAGE_STATUS.md), [proposal r1](../reports/v3/stage_03d/proposal_r1/PROPOSAL.md), [matrix](../reports/v3/stage_03d/proposal_r1/matrix.json), [sources](../reports/v3/stage_03d/proposal_r1/sources.json) and [inventory](../reports/v3/stage_03d/proposal_r1/inventory.json). The proposal was committed in [b0574c4](https://github.com/amdliman/DINOexploraNewDataset/commit/b0574c441adcad4446a3f0c7477c7a6f6615fc84). Its design task is complete. On activation, this prompt supersedes the proposal-only stopping point in [V3.7](V3_7_Probe_Conditioned_IMG_Design.md) and [master section 11](DINOv3_ExPLoRA_V3_Intensity_Aware_Physics_Guided_Staged_Agent_Prompt_Rev2.md). Keep the master's execution, split and evidence rules and all unamended r1 methods.

The question is whether IMG can find more weak Bragg centers at a comparable false-positive burden. Separate the value of a fixed filter, the effective convergence angle and any extra information in the actual vacuum probe. The DINO investigation is closed for the tested protocols. Preserve all previous results, including the [verified replay](../reports/v3/stage_03c_replay/verified_job63454506/REPORT.md).

## 2. Record the six decisions in the freeze

| Choice | Instruction |
|---|---|
| Fits | Plan four new fits in the expected branch. Train IMG-Fixed and IMG-Angle with paired h0/h1 starts. Reuse IMG only after the parity checks. |
| Calibration | Treat effective angle as known in simulation. For `alpha105_E` use 1.05, 2.10 and 4.20 mrad. Retain D-cal with the nominal template and unchanged effective-angle decoder mask. It tests kernel sensitivity only. Experimental calibration remains unverified. |
| Weighted recall | Require a +0.03 absolute gain for a practical intensity-weighted benefit. Evaluate overall advancement separately. |
| Operating points | B50 means 50 false positives per frame and is the main development budget. Report B25 and B100 for sensitivity and B650 for diagnosis. Development cutoffs cannot be deployed. |
| Scaling | Keep r1 section 5.4. Fit one signed `asinh(C/s)/a` transform on the pooled 3,150 clean training response maps. Keep both copies of 2 mrad pairs. Use the same constants everywhere, including swaps. |
| Audit | Use maximum relative L2 ≤ `1e-5` for roundoff and 95th percentile ≥ `1e-2` for distinguishability. Preserve the intermediate class as ambiguous. Require bitwise-identical training inputs and identical fit settings before sharing weights. |

## 3. Correct the protocol before implementation

Preserve `proposal_r1/` unchanged. Write the amended protocol under `reports/v3/stage_03d/freeze_r1/` if unused. Include the design, amendment log, corrected machine-readable matrix, source pins, branch receipt schema, decision rules and SHA256SUMS. Reconcile every rule across the files and seal the design before implementing the experiment. Pin later implementation and runtime evidence separately.

### Data and reproducibility

- Use [the exact archived dose](../reports/v3/stage_01/verified_job63282574/provenance.json) `3776776.235382502`, seed `20261209`, the original keyed [count realization](../src/dinoexplora_pilot/v2/physical_transfer_data.py#L166-L176) and the original view's probe sum. A substituted kernel must never change the measured image, noise draw, masks or labels. Preserve IMG bitwise and change only channel 3 in the other arms.
- Correct R1. Read `order_sha256` from the verified [3A inputs](../reports/v3/stage_03a/verified_job63381268/inputs.json) and [3C inputs](../reports/v3/stage_03c/verified_job63426720/inputs.json). Compare initialization and e050 batch-order digests with the corresponding head's `fit.json`. Keep R2's 25-update check, R3's candidate replay and R4's manifest and scorer checks. A prefix replay alone cannot certify every training pixel.
- Compare against full-precision replay tables or rebuild from sealed inputs. The four-decimal report values are display checks only. Record the exact inputs and tolerance for each test.
- Reconcile the status digest in `sources.json` against the versions at `500f6ac` and `b0574c4`. Record any unverified intermediate hash as such. Pin immutable revisions and file digests for the new freeze, including this prompt. Keep the live status and index free to change without circular hashes.
- Locate `build_proposal_3d_r1.py` on Perlmutter. The [ignore rules](../.gitignore) exclude Python files under reports. Preserve the original, check its recorded digest and put a reproducible, path-correct copy under `verification/` for version control. If unavailable, record the gap and distinguish any reconstruction. Do not regenerate historical evidence. Verify the staged or proposed file list excludes bulk outputs and unrelated edits.

### Branch selection in the future job

In the later, separately approved job, run the input audit before loading any targets, references, predictions or checkpoints. Seal the label-free receipt before any fitting, including prefix replay. Move A1's target, order and initialization checks to a separate parity step after branch selection. Freeze how each kernel, response and final channel metric drives the branch, including denominators, percentile conventions and ambiguous cases. Compare final float32 channels on the same measured frame. Equal probe sums alone do not establish equality.

| Branch | Action and primary contrast | Logical evaluation partitions |
|---|---|---|
| B0 | Stop with a failure record for compromised integrity, leakage, failed required checks or invalid inputs. | 0 |
| B1, expected | IMG-Angle minus IMG. Include IMG-Fixed. Omit exposure-specific claims if Matched is redundant or ambiguous. | 38 = 12 IMG + 12 Fixed + 12 Angle + 2 D-cal |
| B2 | IMG-Matched minus IMG. Use Angle weights with the matched input only if training identity is exact, A3 shows a distinguishable evaluation condition and A4/A5 support a clean comparison. | 50 = all B1 rows + 12 Matched |
| B3 | Distinct Matched training inputs contradict the locked design. Stop for review. No automatic six-fit expansion. | 0 |
| B4 | If only the fixed filter is informative, compare IMG-Fixed minus IMG. Use Fixed in the independent fit check. | 24 = 12 IMG + 12 Fixed. Omit Angle and D-cal. |

Each ordinary arm has two seeds and six conditions. Explicitly add B4 rows and disable B3 in the new matrix. Apply the receipt's single branch to the entire run. In B2, alias a partition only if its model and complete evaluation tensors are exactly identical. Score all other rows, including small differences. Retain the full composite and log every alias. Label the matched comparison as an inference-time swap. If generator differences or specimen-linked settings confound the swap, withhold that attribution. Never change the primary after seeing outcomes.

Separate failed integrity checks from a genuine inability to reuse an archive. A bad digest, wrong order, changed scorer, count mismatch or unexplained parity failure must stop the run. Permit an IMG refit only for an explicitly predeclared and separately costed reuse limitation covered by the eventual job approval, with all common inputs and methods verified. Refit both seeds together if permitted. Never mix refitted and reused baselines.

## 4. Report three separate conclusions

For the future job, keep the 56,516-parameter IMG head, 1,575 clean training frames, paired seeds, order, losses, 1,250 updates, e050 checkpoint and original decoder. Use the same seven open development families and 525 frames per condition. Keep the four physical weights 1/6, 1/6, 1/3 and 1/3 in r1 order, with clean and nominal-counted reported separately. Use 2,000 paired whole-family draws and average the paired h0/h1 differences inside each draw. Show point estimates, 95% intervals, both seeds, family results and the number of draws with undefined metrics.

1. **Overall detection.** Apply all eight r1 section 8.2 criteria. Require composite frame-balanced linear IR-AP at 2 px to gain at least +0.010 with both seeds positive and lower bound above zero. Require AP lower bound above −0.010. At B50 require weak and strong recall lower bounds above −0.03, common-TP MAE upper bound below +0.05 px and matched, unexhausted rates. These bounds apply to paired differences. Retain the registered no-meaningful-gain and inconclusive rules.
2. **Practical intensity-weighted benefit.** At B50 require weighted recall gain ≥ +0.03, both seeds positive, lower bound above zero and matched, unexhausted rates. Repeat the label at B25 and B100. This conclusion is independent of the IR-AP screen.
3. **Weak-peak recovery.** Require positive lower bounds for all three weakest-quarter gains in r1 section 9. Measure complete-list geometric coverage, equal-count coverage at the paired per-frame minimum length and one-to-one recall at matched B50. Keep the K = 100 and 800 diagnostics. IMG's B50 weak recall is about 0.0426. Passing the −0.03 safeguard alone allows a substantial loss.

Keep IMG if the primary fails. Recommend a replacement specifically for weak peaks only when the proposed replacement passes both the overall and weak-recovery rules against IMG. Report any overall gain without weak recovery explicitly. Preserve r1's secondary comparison hierarchy. Attribute an angle benefit only with support over Fixed. Attribute a Matched benefit only with support over both Angle and Fixed and a valid same-angle control. Lack of a significant increment leaves attribution unresolved.

Retain [replay r3](../reports/v3/stage_03c/freeze_r3/DESIGN.md) matching, whole score ties, FP-only levels, per-draw cutoffs and rate tolerances. Report precision, achieved FP/frame, common-TP counts, localization and recovered, lost and spurious peaks by angle and overlap. Include the predetermined crops and curves in r1 section 9, particularly crowded 4 mrad cases. Limit conclusions to the simulated single-dose A7 task on reused families.

## 5. Implement and hand back for review

- Implement the stage, independent checker, fixtures, notebook, configuration and launcher in the existing V3 structure. Keep the notebook and launcher on the same production path. Preserve r1 sections 11–12, with branch-aware verification. Bind receipts and resume checks to the amended freeze and implementation fingerprints.
- Run only static checks, lint, tiny synthetic CPU fixtures and a dry run of the matrix with synthetic inputs. Verify all branches, unique keys, aliases, exact counts, the locked primary contrast, failure paths and decision boundaries. Include a case where IR-AP passes but weak recall deteriorates. Check that the notebook parses and the launcher passes shell syntax validation.
- Plan for `m5483_g`. Refresh the time, storage, memory and A100-hour estimates against the original 1.25–1.7 expected and 2.25 worst plausible A100-hours. Identify any change in scope or cost. Do not use the expired CPU-account exception.
- Update [V3 status](../V3_STAGE_STATUS.md) with implementation, static validation, runtime testing, scientific validation and PI approval. Distinguish approval to implement from pending approval to run. Return changed paths, freeze identifiers, checks passed and pending, unresolved assumptions, resource estimates, expected evidence paths and one **unexecuted** launch command for Iman if ready.

**Stop here.** No real-data arrays, checkpoints, simulation, training, inference, rescoring, GPU work, allocation or submission in this session. Do not call `sbatch`, `srun` or `salloc`. No new SSL, Stage 3C-2, Stage 4, Stage 5, reserved families or retired test data. Wait for Iman's separate decision on execution.
