# Stage 3C · One CPU replay of saved Bragg-center predictions

**V3.6 session prompt · December 18, 2026 · Proposed r3**

**Current session** — give the PI the [existing decision](V3_6_DINO_Decision_and_Bragg_Detection_Plan.md) first. Prepare the r3 design, evidence inventory and cost below. Stop before implementation unless Iman has explicitly approved the replay design. The proposal includes an additional direct check of the five archived encoders so that the hybrid experiment does not stand in for an SSL comparison.

**Primary diagnostic** — when IMG and the same-frame hybrid operate under the same false-positive cap, how much weakest-quarter recall does the hybrid gain or lose? The controlled DINO comparison is a separate secondary analysis under the identical cap. Neither changes the original registered conclusions.

**Why this replay is worth considering.** The saved ranked score bins imply about 173 true detections and 659 false positives per frame for the hybrid at 0.5. At 0.4 the same model gives about 194 and 852. IMG at 0.5 gives about 188 and 875. These are exploratory sums of `candidates × tp_fraction` and the remaining candidates, taken over retained bins in each `extras.json`, divided by frames and combined with the registered condition and seed weights. The totals do not identify recovered weak peaks. Do not adopt 0.4 or infer an equal-budget advantage from this example.

## 1. Work boundary and expected handoff

Work from `/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset`. Start with [status](../V3_STAGE_STATUS.md), [master](DINOv3_ExPLoRA_V3_Intensity_Aware_Physics_Guided_Staged_Agent_Prompt_Rev2.md) sections 3, 5, 10 and 11, [V3.5](V3_5_Stage_3C1_Hybrid_IMG_DINO_Mechanism_Approved_Amendment.md), [freeze r2](../reports/v3/stage_03c/freeze_r2/DESIGN.md), [3B decision](../reports/v3/stage_03b/verified_job63389149/agent_checks/decision.json) and [3C reuse record](../reports/v3/stage_03c/verified_job63426720/reuse_record.json). Check the local branch, status, staged changes and any newer results before editing. Do not reset, force-sync, discard, stash, stage or commit unrelated work. Do not submit any job.

At the design handoff, create or reconcile `reports/v3/stage_03c/proposal_r3/` with a concise `PROPOSAL.md`, `matrix.json` and `sources.json`. Include the answer on current SSL, the exact comparisons, input mapping, missing files, test plan, code paths, output schema, schedule, expected CPU time, memory, storage, allocation type and stop conditions. Update the status and report one next action. No unrun check gets a pass. Use lightweight path, manifest and metadata checks only. Leave bulk reads for Iman's allocation.

Do not change the V1/V2 archives, earlier freezes, selections, recipes, candidate sets, masks, cutoffs or results. No new inference, training, simulation, 3C-2, Stage 4, Stage 5, holdouts or checkpoint search. If a source is unavailable, preserve the decision from existing evidence and report the affected comparison. No substitute checkpoint or partial-seed result.

## 2. Inventory and pairing

Propose **44 stored partitions** across four physical conditions, 525 frames per condition, seven open development families, one dose. The same families appear in several stages. There are seven sampling units. Keep panels A and B separate.

| Panel | Saved models | Snapshot root under `reports/v3/` | Fit and epoch | Partitions |
|---|---|---|---|---:|
| A · primary | IMG h0 | `stage_03a/verified_job63381268/` | `IMG/e050` | 4 |
| A | IMG h1 | `stage_03c/verified_job63426720/` | `IMG_h1/e050` | 4 |
| A | Same-frame and trained wrong-frame hybrids | `stage_03c/verified_job63426720/` | `HYB-orig_h0`, `HYB-orig_h1`, `HYB-wf_h0`, `HYB-wf_h1` at `e050` | 16 |
| B · direct SSL check | Shared original DINO | `stage_03a/verified_job63381268/` | `H1/e020` | 4 |
| B | Two physical and two Poisson encoders | `stage_03b/verified_job63389149/encoders/<model>/` | `H1/e020` | 16 |

Use exactly `early_physical_s0_u500`, `early_physical_s1_u500`, `early_poisson_only_s0_u500` and `early_poisson_only_s1_u500` for the last row. Panel A pairs head seeds h0 and h1. Panel B pairs SSL seeds s0 and s1 with a single common head seed. Share the original within each difference. Never pair h0 with s0 or h1 with s1. No SSL-adapted hybrid exists here. HYB-wf was trained with matched donor tokens. It differs from swapping tokens at inference or replacing the whole frame.

For each root use `candidates/<fit>/<epoch>/<condition>.parquet` and `partitions/<fit>/<epoch>/<condition>/{events.parquet,matches.parquet,metrics.json,draws.npz,extras.json}`. The 3B paths are covered by the parent 3B snapshot manifest. Inspect [3A serialization](../src/dinoexplora_pilot/v3/stage03a.py), [3B reuse](../src/dinoexplora_pilot/v3/stage03b.py) and [3C scoring](../src/dinoexplora_pilot/v3/stage03c.py).

- From `reports/v3/stage_01/verified_job63282574/evidence/` use `original/<condition>/frames.parquet` and `references/<condition>.parquet`. Verify ordered logical IDs, view IDs, family indices, reference counts, angle, depth and masks. Use each condition's own references. Never align references across conditions by row.
- Use `reports/v2/physical_transfer/job_62941819/family_weights.npz` with its digest from the 1A provenance. Validate family order and shape (2001, 7), all-ones point row and 2,000 paired whole-family multiplicities. See [load_base](../src/dinoexplora_pilot/v3/stage02.py). Avoid loading unrelated data.
- Pin the full local SHA-256 of each source manifest and verify every consumed file against it during the job. Check earlier pins in [the configuration](../configs/pilot_v3.yaml). The 3C snapshot manifest digest begins `54f8595ae74b4be4`. Record the full verified value locally. Never treat a prefix as a full digest.
- GitHub stores summary files. Individual candidate, match and draw files live on Perlmutter. Never infer weak hits from score-bin totals alone.

## 3. Exact analysis

### Establish historical parity

1. Join candidate scores and events one-to-one on condition, fit, epoch, frame index and rank. Preserve original score precision, tie order, nonmaximum suppression and the stored refined row and column. Validate a complete rank sequence per frame. A nonnegative `ref_px2` is a **global row in that condition's reference table**. Check that it belongs to the same frame. Negative one marks an FP. Check one-to-one assignments before any stratification.
2. Reproduce the registered 0.5 operating point using `op_px2` maximum-cardinality, minimum-distance matches. Separately reconstruct ranked AP, IR-AP and the ranked result at 0.5 with greedy nearest-unmatched matches. Use [detection.py](../src/dinoexplora_pilot/detection.py), [scoring.py](../src/dinoexplora_pilot/v3/scoring.py) and [metrics.py](../src/dinoexplora_pilot/v3/metrics.py). Never mix the two matchers in a difference attributed to threshold choice.
3. Compare integer counts exactly and unrounded saved metrics within 1e-9. Rebuild the requested comparisons from the four weighted conditions. Check against the full-precision decision inputs and the rounded [V3.6 table](V3_6_DINO_Decision_and_Bragg_Detection_Plan.md) where applicable. The random-patch row remains historical context outside the 44 partitions.

### Evaluate common false-positive caps

Use **650 FP/frame** as the single primary diagnostic cap, near the original hybrid's 659.4. Use 100 and 850 as descriptive comparisons, and show complete curves over common support. These retrospective caps are for diagnosis. Never present 650 false calls as acceptable for use in the microscope.

For each arm, seed, condition and draw, pool ranked events in descending score order. Preserve the original within-frame matching order. Make one indivisible group per exact score. For a cap B, retain the longest prefix whose cumulative FP count is at most B times the number of frames in that draw. Count every frame, including empty ones. A zero-length prefix is valid. Use every score group, including FP-only groups. The AP optimization in `RankedLevels` drops some groups and cannot return exact budget cutoffs. Keep groups with zero draw multiplicity out of threshold reporting. Do not interpolate, split ties, optimize recall or fit a calibration model.

Report cutoff, retained count, achieved FP/frame, count precision and recall, strength-weighted recall, strongest-tenth and weakest-quarter recall. Include performance at the end of the full list. Report empty denominators as undefined with counts. Flag an exhausted list and the achieved rate difference for each comparison. If a tie or saturation leaves materially unequal rates, state that limitation and show the neighboring attainable points. Predefine that tolerance in the proposal before scoring.

For angles 1, 2 and 4 mrad, retain the pooled cutoff for the given model, seed, condition and draw. Report achieved rates in each stratum. Angle results are descriptive. These data-dependent cutoffs use development labels and cannot serve as deployed thresholds.

### Explain every missed weak reference

Use the original within-frame percentile `(rank_in_frame + 0.5) / n`, zero-based descending A7 strength, ties by A7 ordinal. Weak means above 0.75, strong means at most 0.10. Match all strengths first. Use an inclusive Euclidean radius of 2 px. For each weak reference at the primary cap, and separately for ranked matching at 0.5, apply the first matching row.

| Order | Category | Definition |
|---|---|---|
| 1 | Found | A retained ranked match identifies this reference. |
| 2 | No nearby candidate | No saved refined center anywhere in the complete list lies within 2 px. |
| 3 | Below cutoff | At least one candidate lies within 2 px, all outside the retained prefix. |
| 4 | Competing assignment | At least one retained candidate lies within 2 px and each such candidate was assigned to another reference. Any unexplained case fails the check. |

Prove that the four fractions sum to one. For each contrast, the recall difference equals the negative sum of the three miss-fraction differences. Show both directions of the reference-level transitions, so a small net change cannot hide substantial churn. For IMG and the same-frame hybrid, break out 4 mrad. Distinguish geometric coverage, complete-list matched recall and retained recall. A nearby peak can arise by chance in a crowded pattern. Missing coverage is specific to the saved decoder and does not prove physical invisibility.

### Rebuild intervals and keep the comparisons separate

Within each draw recompute counts, cap cutoffs, denominators and recalls using the same family multiplicities on both sides. Preserve pooled count recall by stratum. For weighted recall use `frame_balanced__linear`, normalizing A7 strengths within eligible frames and weighting eligible frames equally inside each eligible family. Apply condition weights of 1/6 each for `defocus_p_B` and `defocus_m_C`, and 1/3 each for `astig_D` and `alpha105_E`. Average paired seed differences inside each draw. Report the original point row, 2.5th and 97.5th percentiles, number of valid draws, both seed effects and all seven single-family effects. Do not average family APs to reconstruct pooled AP or treat the seeds as additional families.

- **A, primary** — weakest-quarter recall, HYB-orig minus IMG at 650. Show the same contrast at ranked 0.5 and its change at the common cap. HYB-orig minus HYB-wf tests whether correct tokens help beyond matched donor cues.
- **B, secondary** — physical minus original, Poisson minus original, physical minus Poisson under H1/e020 at the same cap. Highlight weighted and weak recall, precision, coverage and error composition. Keep the registered IR-AP decision at the top of the report.

## 4. Decision and stop

At 650 compare the paired weak-recall interval in A with −0.03 as a descriptive reference. If its upper end is below −0.03, a loss of that size persists. If its lower end exceeds −0.03, the data bound the loss within that margin at this cap. Otherwise it remains unresolved. Use the paired change from ranked 0.5 to quantify how much of the observed gap depends on the operating point. Report residual differences, ties and saturation. No equivalence claim. The original guard belongs only to the registered operating point.

Give the PI the answer in one paragraph, the two comparison tables, a recall-versus-FP plot, a family plot and a weak-miss breakdown. Recommend exactly one next action using [the alternatives](Bragg_Detection_Alternatives.md). Preserve 3B and 3C-1 decisions and stop. No replay metric rescues a previous decision.

## 5. Implementation only after explicit approval

- Before examining new outcomes, write the approved design, matrix, pins and checksum inventory to a new `reports/v3/stage_03c/freeze_r3/`. Record differences from r2 and the original 24-partition proposal. Do not overwrite an existing freeze. Use a separate run root such as `reports/v3/stage_03c_replay/job_<original_id>/`. A resume must match the original plan and source fingerprints.
- Reuse the V3 CLI, root guards, receipts, config conventions and master notebook in replay mode. Add one CPU action and one launcher. No encoder load. Read projected columns one partition at a time, use exact per-family cumulative counts and a bounded search over prefix levels, and avoid allocating an events-by-draws matrix. Use a spatial index for nearby-candidate queries. Verify the independent checker can read the sealed inputs without production imports.
- Run only lightweight static checks and tiny synthetic CPU tests locally. Stage 1B held an idle GPU on `m5483_g`. Verify the available CPU account and queue before quoting a command. State separately CPU wall time, any billed GPU reservation, memory and storage. Do not assume access to a CPU allocation, change the account silently or run a full replay on a login node.
- Save the plan, manifest, parity checks, per-partition scores and achieved cutoffs, family and seed effects, paired draws, error categories and transitions, figures, report, executed notebook, resource measurements, independent checks and checksum seal. Use [the verification prompt](v3_stage03c_replay_verify_session_prompt.md) to define acceptance tests. Hand Iman one command, estimated cost and output path. Stop for the user-run job.
