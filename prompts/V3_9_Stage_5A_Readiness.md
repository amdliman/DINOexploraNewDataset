# V3.9 · Keep IMG and plan independent validation of the DINO result

**December 19, 2026 · VS Code handoff after Stage 3D · Planning only**

**Decision.** Retain the existing full-resolution IMG detector. Close development of the tested SSL, frozen-token hybrid and probe-channel approaches for this study. Skip the Stage 4 search. The next scientific question is whether the small effect of physical SSL fine-tuning persists on material families that have never influenced development.

**Your assignment when Iman invokes this prompt** is to finish the development summary and prepare one reviewable Stage 5A validation plan using existing development evidence. Answer whether the archived comparison is feasible, what it would cost and whether the planned sample can distinguish the project's +0.010 gain. Finish the whole planning package in this session. **No validation or test data access, no new fits, no job.**

## 1. Establish what has already been answered

Work in `/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset`. Check the live branch and worktree, preserve local changes and reconcile any newer evidence. Read [V3 status](../V3_STAGE_STATUS.md), the [independent confirmation brief](DINO_Independent_Confirmation_Proposal.md) and the [master prompt](DINOv3_ExPLoRA_V3_Intensity_Aware_Physics_Guided_Staged_Agent_Prompt_Rev2.md), sections 8.8 and 9. The earlier immediate tasks through V3.8 are finished. This planning handoff supersedes their launch instructions. Use the master's route for confirming a bounded negative result. Iman must approve that route separately before any access to reserved families.

Use [commit 2347768](https://github.com/amdliman/DINOexploraNewDataset/commit/23477685067bbbca580144b85fc5355ff08016c1) as the evidence baseline. Job 63479229 was sealed by resume 63488917. The [agent verification](../reports/v3/stage_03d/verified_job63479229/agent_checks/decision.json) supersedes the pending text in the generated job report and notebook cover. Do not resume the job or edit its frozen evidence.

| Development question | Recorded finding | Decision |
|---|---|---|
| [3B · Did the tested SSL adaptation help?](../reports/v3/stage_03b/verified_job63389149/decision_inputs.json) | H1/e020 physical minus original IR-AP +0.00213 [−0.00156, +0.00429]. Physical minus Poisson-only −0.00061 [−0.00088, −0.00041]. | The upper bound is below +0.010. No practically meaningful gain under the tested protocol. |
| [3C-1 · Do original tokens improve IMG?](../reports/v3/stage_03c/verified_job63426720/agent_checks/decision.json) | Hybrid minus IMG +0.0172 [−0.0050, +0.0447]. The wrong-frame control was competitive. | Inconclusive. Leave 3C-2 closed. |
| [Replay · Where does IMG miss weak references?](../reports/v3/stage_03c_replay/verified_job63454506/REPORT.md) | At 50 FP/frame IMG recovers 4.26% of the weakest quarter. Across the complete list, 62.48% of weak references lack a nearby candidate. | IMG is the benchmark. Weak-peak recovery remains a major limitation. |
| [3D · Does probe correlation help?](../reports/v3/stage_03d/verified_job63479229/decision_inputs.json) | Angle minus IMG IR-AP −0.0184 [−0.0484, +0.0059]. At 50 FP/frame weighted recall changes by −0.0101, weak recall by −0.0112 across the seven development families, and common-TP MAE by +0.0562 px. | [Frozen decision](../reports/v3/stage_03d/freeze_r1/decision_rules.json) is **RETAIN_IMG**. |

[Branch B1](../reports/v3/stage_03d/verified_job63479229/audit/branch_receipt.json) found identical or numerically redundant matched inputs at fixed effective angle. No separate matched arm ran. Weak recall dropped from 0.0426 to 0.0313 and declined in all seven families. B100 weighted recall remains unresolved. Fixed minus IMG is inconclusive overall and descriptive. Preserve those qualifications.

**Reproduction targets.** These point estimates come from 68 committed `metrics.json` files, comprising 30 H1, 12 IMG, 24 probe-arm and two D-cal partitions. For each seed, weight the four physical conditions as in section 3 and then average seeds. Keep the shared original once. Use unrounded metrics for decisions.

| Pipeline | Clean IR-AP | Nominal counted IR-AP | Physical composite IR-AP |
|---|---:|---:|---:|
| Original DINO, H1/e020 | 0.22935 | 0.22599 | 0.21978 |
| Physical SSL u500, H1/e020 | 0.22860 | 0.22686 | 0.22191 |
| Poisson-only SSL u500, H1/e020 | 0.22922 | 0.22775 | 0.22252 |
| IMG/e050 | 0.34206 | 0.33475 | 0.33318 |
| IMG-Angle/e050 | 0.31785 | 0.31501 | 0.31481 |
| IMG-Fixed/e050 | 0.31585 | 0.31403 | 0.31190 |

D-cal is separate. The nominal template minus the effective template on `alpha105_E` is −0.00273. The difference between IMG and H1 compares complete detectors with different architectures and budgets. Only the matched DINO comparisons isolate the SSL effect. Stage 3B tested self-supervised adaptation followed by a frozen encoder and supervised head. End-to-end supervised DINO fine-tuning, experimental transfer and diffuse-order recovery remain untested.

## 2. Protect the independent families

Use only source code, existing reports, development summaries and metadata for archived models. Check the exact paths, sizes and manifest entries of the archived model files on Perlmutter. Do not load checkpoints or open images, reference arrays, candidate tables, mixed-role manifests, fresh-family directories or any reserved rows in this session. No simulation, inference, rescoring, GPU allocation or job submission. Small local calculations on already published summary numbers are permitted.

- Use the [V2 cohort correction](../V2_STAGE_STATUS.md?plain=1#L901-L918) and [bulk generation report](../V2_STAGE_STATUS.md?plain=1#L370-L385). The revised `v2-cohort-v2` replaced 31 holdout families that overlapped earlier training. Plan independent checks of family membership, related materials, orientations, parents, prior training and any previous selection use, including project 17. Specify an identity check that blocks future data reads if the split cannot be verified. Exclude all 14 retired V1 test families. Distinguish them from the 14 fresh validation families.
- Historical counts are 14 fresh validation families, two per crystal system, with 42 nominal stacks and 1,050 labeled frames. These are distinct from V1's seven open development families named `validation`. The 28 fresh test families are reserved for a separately approved final lock. Keep both sets sealed.
- Treat counts as historical expectations. Use deterministic selection rules in the draft. List role, identity, data availability and leakage checks deferred to an approved preflight. Do not inspect holdouts to fill missing fields or claim independent validation already exists.

## 3. Define the one proposed evaluation

**Primary question.** On fresh families, does the archived physical SSL u500 recipe improve Bragg-center detection by at least the prespecified +0.010 composite IR-AP relative to original DINO under the identical H1/e020 readout protocol? Use the exact trained heads belonging to each encoder. No refitting, tuning, winner selection or added training.

The links below point to the saved fit receipts. Each short value is a **checkpoint file SHA-256 prefix**. Record the full file hash, tensor-state digest, configuration and encoder identity separately. A receipt records what was written. Confirm present-day file availability independently.

| Model | H1/e020, primary | H0/e050, historical | IMG/e050, benchmark |
|---|---|---|---|
| original | [360314ba1f37](../reports/v3/stage_03a/verified_job63381268/receipts/fit_H1.json) | [b20fc4a049f4](../reports/v3/stage_03a/verified_job63381268/receipts/fit_H0.json) | — |
| early_physical_s0_u500 | [d80be1151a4f](../reports/v3/stage_03b/verified_job63389149/encoders/early_physical_s0_u500/receipts/fit_H1.json) | [2dd2dc6f8373](../reports/v3/stage_03b/verified_job63389149/encoders/early_physical_s0_u500/receipts/fit_H0.json) | — |
| early_physical_s1_u500 | [1435d42f9703](../reports/v3/stage_03b/verified_job63389149/encoders/early_physical_s1_u500/receipts/fit_H1.json) | [481a1796150d](../reports/v3/stage_03b/verified_job63389149/encoders/early_physical_s1_u500/receipts/fit_H0.json) | — |
| early_poisson_only_s0_u500 | [95cc8a578047](../reports/v3/stage_03b/verified_job63389149/encoders/early_poisson_only_s0_u500/receipts/fit_H1.json) | [3eb1ba8dfcb0](../reports/v3/stage_03b/verified_job63389149/encoders/early_poisson_only_s0_u500/receipts/fit_H0.json) | — |
| early_poisson_only_s1_u500 | [ab3a2e307e31](../reports/v3/stage_03b/verified_job63389149/encoders/early_poisson_only_s1_u500/receipts/fit_H1.json) | [6a2fc862c933](../reports/v3/stage_03b/verified_job63389149/encoders/early_poisson_only_s1_u500/receipts/fit_H0.json) | — |
| IMG h0 | — | — | [4b499545d223](../reports/v3/stage_03a/verified_job63381268/receipts/fit_IMG.json) |
| IMG h1 | — | — | [e572738a27e1](../reports/v3/stage_03c/verified_job63426720/receipts/fit_IMG_h1.json) |

- **Matched comparisons.** Pair physical and Poisson-only seeds s0/s1, each against the same original, with the shared supervised head seed. Compare physical versus Poisson-only to test added value from physical views. H0 is secondary. Keep IMG h0/h1 separate from SSL seeds and report both. No hybrids, probe channels, H2, alternate budgets or new detector search.
- **Inputs.** Same frames, counted realizations and condition-specific A7 masks for all arms. Keep clean and nominal counted separate. Use [the exact dose and seed](../reports/v3/stage_01/verified_job63282574/provenance.json) `3776776.235382502` and `20261209` with the archived per-condition, per-logical-ID key. Preserve effective-angle calibration, field pairing, decoder, refinement, ties, ranking and eligibility semantics. Plan parity against development answers before future validation scoring.
- **Composite.** Within each draw use `defocus_p_B` and `defocus_m_C` each at 1/6, `astig_D` and `alpha105_E` each at 1/3. The historical 42 stacks document nominal generation only. Price any missing challenge generation separately, using the [challenge construction](../src/dinoexplora_pilot/v2/physical_transfer_data.py#L90-L127) as a reference and preserving the new split. Never point a development loader at reserved data. If a condition is unavailable, flag the comparison as blocked and price a remedy. Keep every original weight. Distinguish unseen materials from unseen optics. Discuss a genuinely new optical setting only as a separately costed extension outside the primary comparison.
- **Scale check.** For 14 × 3 × 25 = 1,050 frames per condition, cost six conditions and 12 detector instances, or 72 logical partitions and 75,600 detector-frame evaluations. Reuse each encoder's features across compatible heads. Price feature extraction, generation, labels, checking, scoring, storage, peak memory, timing and A100-hours separately. Use historical rates with uncertainty and state assumptions. Plan against the standing `m5483_g` account. No allocation is requested.

## 4. Specify the decision before any new outcome

1. Follow the [3B decision function](../src/dinoexplora_pilot/v3/stage03b.py#L196-L260). Estimate the physical-minus-original difference in frame-balanced linear IR-AP at 2 px. Resample whole families in paired draws, using the same family multiplicities for all arms, depths and conditions. Recompute pooled metrics inside draws, then combine conditions and paired seeds. Specify the new draw seed, number of draws, percentile intervals and undefined-draw rules. Do not reuse seven-family weights. Report a crystal-system-balanced sensitivity analysis reflecting the planned two families per system.
2. For valid evidence, an upper 95% bound below +0.010 supports `NO_MEANINGFUL_GAIN` under the tested protocol. Use `ADVANCE` only for an estimate ≥ +0.010, both paired seed gains positive, a lower bound above zero and all requirements in step 3. For other valid outcomes report `INCONCLUSIVE`. Only a lower bound above +0.010 supports a gain exceeding that target throughout the interval. Failed integrity or missing required arms give no scientific verdict. Attribute added physical-view value only after the primary passes and physical minus Poisson has both seeds positive and a positive lower bound.
3. Preserve the 3B AP and weakest-quarter difference lower bounds above −0.010 and −0.03 respectively, and the +0.03 weighted-recall gain with a positive lower bound under the historical 0.5 operating rule. Specify the clean, nominal and localization safeguards, including common-TP counts and coverage, before approval. Use the 3B maximum-cardinality matcher at 0.5 and keep the ranked greedy matcher for IR-AP and budget curves.
4. Address practical use separately. For a future fixed-threshold analysis, specify one threshold per detector and seed derived only from open development for a 50 FP/frame target. Specify how to pool the four weighted development conditions, handle ties and report unattainable budgets. In the draft, give the selection algorithm and mark any uncomputed cutoffs pending. Before any future validation access, a separately approved development calibration must lock the actual numerical cutoffs. Apply them unchanged across validation conditions. Report achieved FP/frame, precision and count, weighted, strongest-tenth and weakest-quarter recall. Never adjust thresholds on validation. Label-matched B25/B50/B100 curves are descriptive. Do not call their cutoffs deployable. Show 1, 2 and 4 mrad with actual subgroup burdens.
5. Use the existing seven-family uncertainty to assess precision for 14 families and separately 28. Give a transparent sensitivity range for increased heterogeneity and a changed true effect. For a rough scale check only, the half-width of the 3B interval is 0.00292. Scaling by the square root of 7/14 gives about 0.00207. At four times that spread and the same point estimate, an illustrative upper endpoint is about +0.0104. Treat this only as a sensitivity illustration. State why reused families, non-linear pooled ranking and only two SSL seeds limit it. Do not average single-family AP values to reconstruct pooled AP.

## 5. Deliver and stop

Create `reports/v3/stage_05a/proposal_r1/`, first checking for existing work. Deliver the following in one pass.

- **`DEVELOPMENT_SUMMARY.md`** — a one-page answer for Iman with source links, the evidence table, the weak-peak limitation and the precise scope of the DINO conclusion.
- **`PROPOSAL.md`** — a costed design with an explicit recommendation to proceed, defer or stop. Identify what could change the conclusion. Plan to report the 14-family evaluation separately from development. Any change informed by validation makes it selection data for that change. Include a future independent verification plan, exact failure handling and criteria for preserving the final test. If data generation is necessary, price it without starting it.
- **`validation_lock.DRAFT.json`** — mark it `DRAFT_NOT_AUTHORIZED`. Include the full model and input specifications, comparison hierarchy, 72 expected rows, sampling, thresholds and deferred checks. Keep unknowns explicit. Do not issue an active validation lock.
- **`inventory.json`** — list checked paths, metadata, digests, missing artifacts, provenance and evidence for costs. Distinguish file presence from full byte verification. Check matrix counts, arm coverage, arithmetic, links and JSON consistency without opening any restricted data.

Update the live [status](../V3_STAGE_STATUS.md) with the five handoff fields covering implementation, static validation, runtime testing, scientific validation and PI approval. Explicitly mark runtime and scientific validation of Stage 5A as unrun. Keep historical records, seals and the executed notebook intact. Return the paths, readiness verdict, remaining blockers, estimated cost and **one decision for Iman**. No launcher or execution command. If confirmation is infeasible, retain the development conclusion and explain the precise reason. A future validation run and a later one-time final test each require separate approval.
