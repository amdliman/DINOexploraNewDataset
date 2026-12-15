# Stage status: DINOv3 + ExPLoRA physical-views pilot

- **Prompt:** `prompts/DINOv3_ExPLoRA_4DSTEM_Physical_Views_Staged_Agent_Prompt.md`
- **Environment:** `/pscratch/sd/i/iman/0_conda/DINOexploraNewDataset`
- **Kernel:** **DINOexploraNewDataset** (`dinoexplora-newdataset`)
- **Configuration:** `configs/pilot.yaml`

| Stage | Deliverable | State | Evidence | Next action |
| --- | --- | --- | --- | --- |
| 0 | Source audit, single environment and checkpoint | verified | `reports/stage_00/verified_job62375685/` (read-only, `SHA256SUMS`), `reports/stage_00.json` | None. Iman decides when to archive the frozen copy. |
| 1 | Frozen material groups, eligible views and budget | verified | `reports/stage_01/verified_login31_20261201T211657Z/` (read-only, `SHA256SUMS`), `reports/stage_01.json` | None. Iman decides when to archive the frozen copy. |
| 2 | Generator, manifest and archive parity | verified | `reports/stage_02/verified_job62507425/` (read-only, `SHA256SUMS`), `reports/stage_02.json`, `$PILOT/smoke/` | None. Iman decides when to archive the frozen copy. |
| 3 | `dataPots` and A7 controls | verified | S3-01..S3-03: `reports/stage_03/verified_login16_20261203T164059Z/`; S3-04/S3-05: `reports/stage_03/verified_job62515410/` (both read-only, `SHA256SUMS`), `reports/stage_03.json`, `$PILOT/clean/`, `$PILOT/labels/` | None. Iman decides when to archive the frozen copies. |
| 4 | Four realized inputs at the trainer boundary | verified | `reports/stage_04/verified_login16_20261203T211842Z/` (read-only, `SHA256SUMS`), `reports/stage_04.json` | None. Iman decides when to archive the frozen copy. |
| 5 | Trainable parameters, SSL loss and EMA | verified | `reports/stage_05/verified_job62560639/` (read-only, `SHA256SUMS`), `reports/stage_05.json`; SSL run pins in `configs/pilot.yaml` `budget.ssl_run` | None. Iman decides when to archive the frozen copy. |
| 6 | One-layer detector, scoring and baseline | verified | `reports/stage_06/verified_job62568184/` (read-only, `SHA256SUMS`), `reports/stage_06.json`; measured `budget.assumptions` in `configs/pilot.yaml`. Probe-budget diagnostic: `reports/stage_06_probe_budget/verified_job62573618/` (read-only, `SHA256SUMS`) | None. The diagnostic's outcome is to keep the prescribed 5-epoch probe (see below). Iman decides when to archive the frozen copies. |
| 7 | Matched pilot, selection and locked evaluation | verified | `reports/stage_07/verified_job62631789/` (locked test and the full final report; read-only, `SHA256SUMS`, with `independent_check/`). Earlier jobs: `reports/stage_07/job_62608512/` (plan, protocol, baseline), `job_62613191/` (cycle 1), `job_62616733/` (restart, cycle 2, selection), all read-only with `SHA256SUMS`. Run state `outputs/runs/pilot-v1/` (selection lock, `locked_test/`, test exports). | None for Stage 7: the test holdout is spent and locked. Iman decides when to archive the frozen copies. |
| 8 | Paired scores, visual comparisons and interpretation | verified | `reports/stage_08/verified_login36_20261206T005103Z/` (read-only, `SHA256SUMS`, with `independent_check/`), `reports/stage_08.json` | None for Stage 8. Expanding the experiment is Iman's decision (see "Verification of the Stage 8 review"). Iman decides when to archive the frozen copy. |

## Stage 8 check IDs

| ID | Status | Evidence (written by `stage08.write_report`) |
| --- | --- | --- |
| S8-01 | PASS (login36, 2026-12-06 00:51 UTC; agent-verified 2026-12-05). Identity 9/9, validation choices 44/44, test checks 41/41, fit 35/35, matched inputs 8/8, clock 49/49, schedule endpoints 4/4. Test F1@0.5 and AP recomputed from the Parquet = `test.json` 5/5. | `reports/stage_08/verified_login36_20261206T005103Z/{identity_checks, validation_choices, test_checks, fit_checks, matched_inputs, clock_checks, schedule_endpoints, test_metrics}.csv`, `run/` |
| S8-02 | PASS (agent-verified). Absolute metrics for 5 models; panel rows 56/56 (18 panels); figure checks 34/34; 26 figures. | `reports/stage_08/verified_login36_20261206T005103Z/{test_metrics, validation_metrics, panel_reconciliation, figure_reconciliation}.csv`, `figures/` |
| S8-03 | PASS (agent-verified). 3 contrasts × (seed 0, seed 1, mean), 14 groups, 2,000 draws: no interval excludes 0; the seeds agree in sign for all three. Independent check 30/30. | `reports/stage_08/verified_login36_20261206T005103Z/{contrasts, group_effects, group_counts, group_metrics, depth_curves, threshold_sweep, threshold_contrasts, head_sanity, patch_change}.csv`, `conclusion.md`, `figures/*aggregate*`, `independent_check/` |

## Verification of the Stage 8 review (2026-12-05)

Iman ran `notebooks/stage08_results_review.ipynb` with nbconvert on login36. `stage_08.json` was written at 2026-12-06 00:51:03 UTC. The package took 114 s after the imports, far less than the 15–25 min estimated. All 10 cells ran; the only stderr is the `cupyx` import notice. The evidence is frozen read-only in `reports/stage_08/verified_login36_20261206T005103Z/`: 114 files, with `SHA256SUMS`, `stage_08.json` and `independent_check/`.

**Agent checks**

- **Independent check: 30/30 pass** (`independent_check/verify_stage08.py`). It imports no `dinoexplora_pilot` code and reads the Parquet tables directly. It reproduces:
  - per-model TP/FP/FN (frame table = rows of the matches, primary candidates and references), F1 and AP;
  - the 9 point contrasts and ΔAP, equal to `contrasts.csv` and to the Stage 7 independent `test_contrasts_point.csv`;
  - the bootstrap rebuilt from the declared SHA-256 stream one draw at a time: all 18 intervals and shares > 0 agree within 1e-12;
  - the 126 group ΔF1 and ΔAP, and the 75 depth cells × 5 models (points and bands), exact;
  - the validation sweep: ranked TP/FP from the AP events for all 5 models; primary TP/FP/FN at 9 thresholds for 2 models with an independent maximum-cardinality matcher (KD-tree pairs, components, Hungarian); the reference sweep = the verified Stage 6 `threshold_sweep.csv`.
- **Byte identity.** The re-rendered Stage 6 figure CSVs (`head_fit`, `counts_ranking`) and the Stage 7 `learning_selection` CSV are byte-identical to the verified Stage 6/7 copies. All 38 copied panel files are byte-identical to the Stage 7 verified figures.
- **Read-only.** The run directory is unchanged: the review's own snapshot check, and no run file modified in the hour before the report. Nothing outside `reports/stage_08/` and `reports/stage_08.json` was written during the run.
- **Figures.** All 8 aggregates were inspected. The forest shows each group's dot and the intervals; the depth panels show the paired ΔF1 bands much narrower than the unpaired P/R/F1 bands. In the threshold figure the ranked-matcher lines lie on the primary ones, because the two matchers differ by at most 2 TP at any cut.

**Results** (clean test, 1,050 frames, 14 groups; the floor is each model's own content-free mean map)

| Model | F1@0.5 | Floor F1 | AP | Floor AP |
| --- | --- | --- | --- | --- |
| pretrained · step 0 | 0.15878 | 0.16615 | 0.07358 | 0.07516 |
| poisson_only · seed 0 · epoch 10 | 0.16077 | 0.16591 | 0.07431 | 0.07342 |
| physical_fixed · seed 0 · epoch 5 | 0.16057 | 0.16628 | 0.07437 | 0.07392 |
| poisson_only · seed 1 · epoch 5 | 0.16067 | 0.16677 | 0.07419 | 0.07442 |
| physical_fixed · seed 1 · epoch 5 | 0.16054 | 0.16667 | 0.07432 | 0.07413 |

| Contrast (ΔF1@0.5) | Seed 0 | Seed 1 | Seed mean [95% interval] | Resamples > 0 |
| --- | --- | --- | --- | --- |
| `physical_fixed − pretrained` (primary) | +0.00179 | +0.00176 | +0.00177 [−0.00035, +0.00361] | 94.8% |
| `physical_fixed − poisson_only` (primary) | −0.00020 | −0.00013 | −0.00017 [−0.00037, +0.00001] | 3.2% |
| `poisson_only − pretrained` (context) | +0.00199 | +0.00189 | +0.00194 [−0.00022, +0.00383] | 96.1% |

**Reading** (the rule-based statements are in `conclusion.md`; this is the agent's reading of the same tables)

- **No contrast is resolved at this pilot size.** All three intervals include 0, and the seeds agree in sign.
- **The physical views add nothing over Poisson-only.** `physical_fixed − poisson_only` is −0.00017. Its interval reaches +0.00001, and only 3% of resamples are above 0. On validation the same contrast was +0.00002.
- **Both adapted arms move the same way, group by group.** Their effects against `pretrained` correlate at 0.994 across the 14 groups (8 of 14 positive for each). `physical_fixed − poisson_only` stays within ±0.0014 in every group.
  - The largest group effect is PrN: −0.0094 for `physical_fixed` and −0.0095 for `poisson_only`.
  - Whatever SSL adaptation changes is common to both view families.
- **The operating point is at the position-prior level.**
  - Every model's test F1@0.5 is 0.005–0.007 below its own mean-map floor. Test AP is within 0.0016 of the floor.
  - On validation, every model's F1 peaks at threshold 0.6 (≈ 0.168). There the adapted-minus-pretrained gains shrink to +0.0002 and −0.0001, so the +0.002 at 0.5 depends on that operating point.
  - Matched localization errors are close to a uniform position in the 2 px disk (median 1.31 px against 1.41 px for chance). Recall rises with I_G (0.36 → 0.51) identically for every model.
- **The encoders did change.** The selected encoders' patch-token change has a median of 0.38–0.42, against a repeatability floor of exactly 0. The one-layer, 5-epoch probe at 0.5 does not turn that change into a detection difference. This is the limit the Stage 6 probe-budget diagnostic anticipated.
- **Decision.** Expanding the experiment is Iman's decision. It rests on label fidelity (Stage 3), the evidence above (2 seeds × 14 groups, clean only; `physical_pool8` and the stress regime not run) and the marginal cost. Any change to the probe or detector would need a new independent test holdout, because this one is spent.

## Stage 8: implementation session (2026-12-05)

Stage 8 is a CPU review of the saved run `outputs/runs/pilot-v1/` in `review_saved_run` mode. It opens the run read-only and writes `reports/stage_08/` (plus `reports/stage_08.json` beside it, like every stage). It never opens a raw test HDF5 stack: it uses the Parquet exports and the post-lock panels. Nothing is fitted, decoded or thresholded on the test split. **No stress regime and no `physical_pool8` arm were run.** The review says so, checks it, and adds neither. The full review was **not** run by the agent (as instructed); Iman runs it.

**Files changed**

| File | Change |
| --- | --- |
| `src/dinoexplora_pilot/stage08.py` | New. The review in steps: `open_review`, `selection_checks` (S8-01), `absolute_metrics`, `paired_contrasts`, `diagnostics`, `render_figures`, `reconcile` (S8-02), `conclusion`, `write_report`, and `run_review` for all of them. Pure, tested helpers: `contrast_pairs`, `bootstrap_weights`, `pooled_f1`, `contrast_table`, `depth_table`, `group_counts`, `group_metrics`, `frame_scores`, `validation_sweep`, `row_counts`, `schedule_endpoints`, `patch_change`, the five figure functions, `panel_reconciliation`, `figure_reconciliation`, `conclusion_lines`. |
| `notebooks/stage08_results_review.ipynb` | New. A thin wrapper: the first code cell holds the parameters (`CONFIG`, `REPORTS`, `RUN_ID`, `MODE = "review_saved_run"`, `BOOTSTRAP = {"draws": 2000, "seed": 0}`), then one cell per step; the last cell prints the check table and writes `checks.csv`. Outputs cleared. |
| `tests/test_stage08.py` | New: 15 CPU tests on toy tables (below). |
| `configs/pilot.yaml` | New section `review: stage7_verified` (the verified Stage 7 folder). It is outside `config_identity`, so the plan fingerprint `dd3692ef6e37…` is unchanged. |

No CLI action was added: the notebook is the deliverable, and `stage08.run_review()` runs the whole review from Python. Stage 6 and Stage 7 code is reused unchanged.

**Design**

- **Opening.** `open_review` refuses any mode other than `review_saved_run`, and a bootstrap other than `detector.bootstrap` (2,000 draws, seed 0, declared with the run plan). It needs the selection lock, `test_inputs.json` and the scored-model records. It clears only its own outputs (`reports/stage_08/*.csv`, `conclusion.md`, `figures/`, `run/`). It snapshots every run file (path, size, modification time) and copies the run's small records to `run/` with the Stage 7 function. `write_report` then checks that the run directory is unchanged.
- **S8-01** reuses the Stage 7 readers on the saved run:
  - `winner_checks`: metrics recomputed from the validation Parquet, ranking = `best.json`, and the best encoder and head reloaded on the CPU;
  - `locked_checks`: the lock precedes the opening; identical inputs; locked F1@0.5 and AP recomputed from the six tables = `test.json`;
  - `fit_checks`, `matched_inputs`, `clock_checks`, and new `schedule_endpoints`: logged updates 0..499, evaluated milestones 250/500, and the first/last logged `lr`, `last_layer_lr`, `teacher_temp` and `momentum` against the schedules rebuilt from the configuration.

  New `identity_checks` covers:
  - the run records equal the verified Stage 7 copies (SHA-256);
  - the protocol equals the verified Stage 6 protocol;
  - the original ViT-S/16 rebuilt on the CPU = the locked reference encoder = `baseline.json` = `stage_06.json` = the reference's test record;
  - the reference head reloads under the run protocol and equals the Stage 6 head;
  - the reference's validation metrics recomputed = `baseline.json` = Stage 6 = the lock;
  - the frame identities of all 9 validation evaluations = the Stage 6 validation export;
  - 14 held-out groups, each one formula and one specimen with one frame per α × depth cell;
  - the exported arms and regimes are the declared ones (clean only; `physical_pool8` absent);
  - later, the run directory unchanged.
- **S8-02.** `test_metrics` gives, per model, the absolute micro P/R/F1@0.5, ranked AP at 2 px, median error, eligible-pixel loss and recall per I_G bin, beside its own mean-map floor and its validation scores. It is recomputed from the six tables with `metrics_from_tables` and compared with `test.json`.
  - **Panels.** Every row of the 18 seeded test panels (copied, not redrawn, because redrawing needs the raw stacks) is reconciled with the Parquet tables:
    - the row's label names a locked model of that seed. An adapted row's epoch and update, parsed from the label, equal its `best.json`, the lock and the panel count table. The reference row is step 0 with the original encoder's state;
    - its counts, every plotted prediction (rank, pixel, float32 score, matched reference, distance) and every plotted A7 center equal the tables;
    - the frame's label and target digests equal `test_frames.parquet`;
    - coverage: 9 frames × 3 rows per seed.
  - **Aggregates.** Each figure's CSV is checked against values recomputed independently of the frame tables the bootstrap pools: per-frame counts from the row-level tables, each group's metrics from its own tables, and the validation sweep at 0.5 against each validation export. As a cross-check of the Parquet → `FrameScore` rebuild, the reference's whole validation sweep is compared with the verified Stage 6 `threshold_sweep.csv`.
- **S8-03 bootstrap.** The unit is `family_id`: the 14 held-out leakage groups, each one formula and one specimen. The weights matrix (2,000 × 14) comes from `stream_rng("evaluation", 0, 0, "stage08-group-bootstrap")`, and the same resamples serve every model, contrast, seed and depth cell. Each resample pools the group TP/FP/FN and recomputes each model's micro-F1. Paired differences are taken inside the resample, and the seed mean averages the two seeds' differences inside it.
  - Reported per contrast and per seed/mean: group count, draws, point ΔF1, 95% percentile interval, share of resamples above 0, resolution (`positive`/`negative`/`spans 0`), seed agreement in sign, and ΔAP (point estimate).
  - `group_effects` gives each group's paired ΔF1 and ΔAP. The contrasts are read from `run_plan.json`: primary `physical_fixed - pretrained` and `physical_fixed - poisson_only`, context `poisson_only - pretrained`.
- **Diagnostics.**
  - The mean-map floor of every model (validation and test).
  - The pretrained head's sanity: train/validation from the verified Stage 6 exports, and the test, with the Stage 6 fit loss.
  - PR curves with AP and the 0.5 operating point.
  - Score-threshold sensitivity on **validation only**: the Stage 6 primary sweep on `FrameScore`s rebuilt from the Parquet, and the ranked matcher at the same cut (a prefix of its greedy matches), with each contrast's ΔF1 per threshold.
  - The patch-token change of each evaluation against its repeatability floor, beside validation ΔF1.
- **Figures** (`reports/stage_08/figures/`, each PNG with a compact CSV; colors by arm, line style by seed, labels with the actual milestone):
  - `test_paired_seed0-1_selected_aggregate_forest` (intervals and one dot per group);
  - `…_detection_by_depth` (P, R, F1 per α and depth with group-bootstrap bands, and the contrasts' seed-mean ΔF1);
  - `…_weak_peaks_localization`;
  - `…_counts_ranking_floor`;
  - `validation_paired_seed0-1_selected_aggregate_threshold_sensitivity`;
  - re-rendered from saved tables with the Stage 6/7 functions: `train_pretrained_step0_head_fit_aggregate`, `trainval_pretrained_step0_counts_ranking_aggregate` and `validation_paired_seed0-1_allmilestones_aggregate_learning_selection`;
  - the 18 copied test panels and their 2 count tables.
- **Conclusion** (`conclusion.md` and `stage_08.json`): fixed rules in `conclusion_lines`, written before the numbers were seen.
  - The scope: 2 seeds, 14 groups, clean only, `physical_pool8` and stress not run.
  - Each contrast's seed-mean interval with a verdict ("excludes 0" or "this pilot does not resolve its sign"), per-seed results and seed agreement.
  - Whether every model sits below its own mean-map floor.
  - Validation threshold sign stability.
  - The patch-token change against its floor.
  - The expansion decision left to Iman.
- **Status.** A row is FAIL if any of its checks fails, PENDING if evidence is missing, PASS otherwise. Stage 8 is a CPU stage, so PASS is allowed on the CPU.

**Departures** (also in `reports/stage_08.json`):

1. The resampling unit is `family_id`. The stream key is `('evaluation', 0, 0, 'stage08-group-bootstrap')`.
2. The seed-mean point estimate is the mean of the seeds' pooled-F1 differences. Its interval is the percentile interval of the seed-mean difference over the shared resamples.
3. ΔAP is a point estimate (per seed, seed mean and group), with no bootstrap interval; the declared uncertainty design covers pooled F1.
4. The threshold sensitivity uses the locked models' validation exports only.
5. The seeded test panels are copied post-lock PNGs, reconciled numerically rather than redrawn.
6. The pretrained head's sanity figures are re-rendered with the Stage 6 functions, and the learning figure with the Stage 7 function.
7. `reports/stage_08.json` sits beside `reports/stage_08/`, by the project convention.

**Agent checks** (quick checks only; the review itself was not run)

- `ruff` is clean on `stage08.py`, `tests/test_stage08.py` and the notebook.
- `tests/test_stage08.py`: 15 passed in about 21 s. The tests cover:
  - the bootstrap weights (rows sum to 14, deterministic, 2-group compositions 1/4, 1/2, 1/4);
  - a known answer: counts proportional to (2, 1, 1) against (1, 1, 1) give ΔF1 = 1/6 with a collapsed interval; identical models give Δ = 0, "spans 0";
  - the weights-matrix bootstrap equals direct one-draw-at-a-time group resampling, including the seed mean;
  - hand-computed depth cells;
  - the Parquet → `FrameScore` → `export_tables` round trip, exact for all six tables;
  - the validation sweep at 0.5 equals the export, and the ranked TP at 0 equals `ranked_tp`;
  - all five figures rendered and reconciled, with a moved group dot detected;
  - panel reconciliation against panels written by the real `stage06.panel_figure`, with a one-ULP score change, a wrong epoch label and a wrong reference encoder each detected;
  - the schedule endpoints, the QA join of the seedless reference, the conclusion rules, and the refusals of `open_review`.
- The existing `test_plan.py`, `test_reporting.py` and `test_detection.py` still pass (22).
- Read-only inspections of the saved run:
  - the Parquet schemas and record keys that the code reads;
  - candidate scores are float32 end to end, so the validation sweep at 0.5 must reproduce the export exactly;
  - the run's plan, protocol, lock, baseline, jobs, `best` and `latest` files are byte-identical (`cmp`) to the verified Stage 7 copies.

**Command for Iman** (CPU, no Slurm job). Either open `notebooks/stage08_results_review.ipynb` in VS Code with the **DINOexploraNewDataset** kernel, then **Run All** and save; or, from a login-node terminal:

```bash
cd /pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
/pscratch/sd/i/iman/0_conda/DINOexploraNewDataset/bin/jupyter nbconvert --to notebook --execute \
  --ExecutePreprocessor.kernel_name=dinoexplora-newdataset \
  --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.startup_timeout=1800 \
  --output-dir reports/stage_08 --output stage08_results_review.executed.ipynb \
  notebooks/stage08_results_review.ipynb
```

**Expected.**

- **Time.** 10–20 min of imports over Lustre, then about 15–25 min of review. The slowest parts:
  - the 4 CPU encoder reloads;
  - reading 10 test/validation exports (about 2.5 M test candidates per model);
  - 70 per-group metric recomputations;
  - the 5-model × 9-threshold validation sweep.
- **Memory.** A few GB.
- **Printed.** The lock table (pretrained step0; poisson_only_seed0 epoch010; physical_fixed_seed0, poisson_only_seed1 and physical_fixed_seed1 epoch005). Then the test F1@0.5 per model, equal to Stage 7: 0.15878, 0.16077, 0.16057, 0.16067, 0.16054.
  - The contrast point estimates should equal the Stage 7 independent check: seed means `physical_fixed − pretrained` +0.00177, `physical_fixed − poisson_only` −0.00017, `poisson_only − pretrained` +0.00194.
  - The intervals are not known before the run.
- **Rows.**
  - `identity_checks` 9/9.
  - `panel_reconciliation` 56/56 (2 × (27 rows + 1 coverage)).
  - `figure_reconciliation` 34/34.
  - S8-01, S8-02 and S8-03 PASS. If a row fails, return the outputs as they are; do not re-run selectively.

**Files to return.**

- `reports/stage_08/`, including:
  - `stage08_results_review.executed.ipynb` (or the notebook saved from VS Code);
  - `checks.csv`, `conclusion.md`, the 22 tables;
  - `figures/`, with 8 aggregates and the 18 copied panels;
  - `run/`.
- `reports/stage_08.json`.

**Points for verification** (agent, after the run).

- Recompute the contrasts' point estimates and a few group effects independently from the Parquet exports.
- Check that the 2,000-draw intervals are reproducible from `group_counts.csv` and the declared stream.
- Look at every figure against its CSV.
- Confirm "run directory unchanged" and that nothing outside `reports/stage_08/` and `reports/stage_08.json` changed.
- Read the conclusion against the numbers.
- Expanding the experiment remains Iman's decision.

## Stage 7 check IDs

| ID | Status | Evidence (written by `stage07.write_report`) |
| --- | --- | --- |
| S7-01 | PASS (job 62616733; agent-verified 2026-12-04). 4/4 runs at update 500/500; matched inputs 8/8; clock checks 49/49; fit checks 35/35; boundary checks 120/120, all bitwise, with a later-job restart for 4/4 runs. | `reports/stage_07/job_62616733/{run_status, matched_inputs, clock_checks, fit_checks, restart_checks}.csv`, `run/` |
| S7-02 | PASS (job 62616733; agent-verified 2026-12-04). Winner reconstruction 44/44; snapshot reload/readback 8/8, bitwise; panel counts 108/108; 37 figures. | `reports/stage_07/job_62616733/{milestone_metrics, ranking, winner_checks, reload_checks, panel_counts, head_fit, qa_change_summary, qa_similarity_summary, ssl_log}.csv`, `figures/` |
| S7-03 | PASS (job 62631789; agent-verified 2026-12-05). The lock (`a7e0160317dc…`, 22:30:46.289 UTC) precedes the test opening (22:30:46.301) and the first test score (22:33:06). 5 models on the 1,050 frozen test frames with one frame-ID, encoder-input and target digest. Test checks 41/41; the independent check passes 69/69. | `reports/stage_07/verified_job62631789/{selection_lock, test_metrics, test_checks, test_panel_counts}.csv`, `run/selection_lock.json`, `run/locked_test/`, `figures/test_paired_seed*_selected_*`, `independent_check/` |

### Jobs of 2026-12-04 (agent check)

- **Job 62596327 (`run_one_cycle`), nid001817, FAILED 1:0 after 4 min 36 s.** nbconvert's Jupyter kernel did not answer within the default 60 s start-up timeout (`RuntimeError: Kernel didn't respond in 60 seconds`). No package code ran and nothing was written. The only trace is `reports/stage_07/stage07-pilot_62596327.out`.
  - Fix: `slurm/stage07_pilot.sbatch` now passes `--ExecutePreprocessor.startup_timeout=600`. Nothing else changed.
- **Job 62608512 (`resume`), nid001145 (A100-SXM4-40GB), COMPLETED 0:0 in 3 min 2 s.** The notebook ran with 0 errors. The snapshot `reports/stage_07/job_62608512/` (read-only) passes `sha256sum -c`, 26/26 files. With nothing committed, the job did what `resume` is designed to do:
  - **Plan.** It wrote `outputs/runs/pilot-v1/run_plan.json` with SHA-256 `dd3692ef6e37…`, as predicted by the CPU dry run. All 9 plan clock checks pass against the frozen Stage 1 plan.
  - **Protocol.** `8221c9bfb60f…` on the A100: it equals the verified Stage 6 protocol, so `gpu&hbm40g` works.
  - **Preflight.** On disposable state: 0.324 s per update, BF16, peak 6.54 GB allocated (7.52 GB reserved). The loader needs 0.90 s warm and 3.10 s cold per batch, so 3 / 10 workers keep up; 8 are configured.
  - **Step-0 baseline.** The verified Stage 6 head (`efce2bb6…`) was reused, and the Stage 6 validation scores were **reproduced exactly**: metrics and per-frame TP/FP/FN/candidates. The encoder is `8c03a861…`. Feature extraction took 5.2 s and scoring 10.8 s.
    - Validation F1@0.5 0.1621 (P 0.102, R 0.401) and AP 0.0654.
    - Its **mean-map floor**: F1@0.5 0.1625 (P 0.104, R 0.369) and AP 0.0636. The pretrained head's F1 is at the content-free floor, and its AP is 0.002 above it. This matches the probe-budget diagnostic.
  - **QA repeatability floor.** Exactly 0 on all 252 training-QA frames (the original encoder repeated in TF32), with no zero denominators.
  - **Refusal.** It then stopped with `nothing committed to resume; use run_one_cycle`; no run state was created. The job record says `stopped`. All S7 rows are PENDING and none fails.

  The plan, protocol and baseline are reused by the next jobs: the plan and protocol are checked, not rewritten, and the baseline is idempotent.
- **Job 62613191 (`run_one_cycle`), nid001701 (A100-SXM4-40GB), COMPLETED 0:0 in 50 min 4 s.** The notebook ran 5/5 code cells with 0 errors. The snapshot `reports/stage_07/job_62613191/` (read-only) passes `sha256sum -c`, 78/78 files.
  - Plan `dd3692ef6e37…` and protocol `8221c9bfb60f…` checked, not rewritten. Preflight 0.329 s per update, peak 6.54 GB.
  - Each of the 4 runs trained updates 0–249 at 0.36–0.41 s per update (data wait ≤ 0.05 s after the first epoch, so 8 workers keep up), committed update 250, and evaluated epoch 5 in 14–26 s. Same-process reload after commit: 13/13 per run, bitwise.
  - Timing: the package ran 1,312 s (22 min). About 26 min passed between the job start and the package start; job 62616733 needed under 2 min for the same steps, so this was cold-node start-up, not the code.
  - S7-01/S7-02 PENDING, as expected (update 250 of 500; no later-job restart yet).
- **Job 62616733 (`resume`), nid001120 (A100-SXM4-40GB), COMPLETED 0:0 in 12 min 33 s.** The notebook ran 5/5 code cells with 0 errors. The snapshot `reports/stage_07/job_62616733/` (read-only) passes `sha256sum -c`, 118/118 files. The live `reports/stage_07/` tables equal the snapshot.
  - **Restart.** In a new process on a different node, every run reproduced its committed boundary at update 250: update index, model and AdamW digests, the next batch's IDs, signs, doses, views and realized tensors, the next update's loss and terms, and the EMA tokens on the 8 QA frames. All 120 boundary checks pass, and all 44 numeric ones are **bitwise** (relative difference 0), so the tolerance question raised in "Points for verification" did not arise.
  - **Selection.** All 4 runs are final at update 500. Agent re-check: winners recomputed independently from the Parquet `frames` tables (micro-F1 from summed TP/FP/FN, then the earlier epoch on ties) equal `best.json` for all 4 runs, and the `best/encoder.pt` and `best/head.pt` file hashes equal `best.json`. Winners: `poisson_only` seed 0 epoch 10; `physical_fixed` seed 0, `poisson_only` seed 1 and `physical_fixed` seed 1 epoch 5.
  - S7-01 PASS, S7-02 PASS, S7-03 PENDING.
- **Job 62631789 (`locked_test`), nid001241 (A100-SXM4-40GB), COMPLETED 0:0 in 8 min 17 s** (14:27:44–14:36:01 PST). See "Verification of `locked_test`, job 62631789" below.

### Verification of `locked_test`, job 62631789 (2026-12-05)

- **Run.** nbconvert executed the notebook: 5/5 code cells, 0 errors. The package ran 337 s (22:30:01–22:35:36 UTC):
  - lock;
  - test opening, 140 s (A7 records for 42 stacks);
  - 25 s per model;
  - panels and report.

  Node start-up took under 3 min.
- **Snapshot.** `reports/stage_07/job_62631789/` (read-only): 168/168 files pass `sha256sum -c`. The live `reports/stage_07/` tables, figures and run records, `reports/stage_07.json` and the notebook are byte-identical to it.
- **Frozen copy.** `reports/stage_07/verified_job62631789/` holds the job's files with their `job_SHA256SUMS`, the job log, and `independent_check/` (script, log, outputs). A new `SHA256SUMS` covers all 179 files.
- **Report rows.** S7-01 PASS, S7-02 PASS, S7-03 PASS. The S7-03 test checks pass 41/41, and the test panels show 2 seeds × 9 sealed frames × 3 models with counts 54/54.
- **Independent check: 69/69 passed** (`independent_check/verify_stage07_test.py`, CPU, 203 s).
  - What it uses: hashlib/h5py/numpy/pandas; the original 17_DINOexplora A7 (`3c4c4b9d…`), target code (`7880fbb5…`) and `execution.fingerprint`; read-only SQLite. The Stage 4-verified `views` (stack reads and preprocessing) is used only for the encoder-input digest. Nothing else is imported from `dinoexplora_pilot`.
  - **Lock.**
    - `lock_sha256` equals the original fingerprint of the content.
    - The plan (`dd3692ef6e37…`), protocol (`8221c9bfb60f…`) and decoding (0.5 / 3 px / 2 px) are the run's.
    - Each winner equals a ranking recomputed from the validation Parquet tables, `best.json` and the lock.
    - The encoder, head and mean-map files on disk equal the lock, for the 4 winners and for the pretrained baseline.
  - **Order.** Locked < opened < first score; exactly one `locked_test` job, which was CUDA on the A100.
  - **Test inputs.**
    - The 1,050 frames are the frozen Stage 1 test frames (14 specimens, 14 families, 3 α × 25 depths), with split, α and depth equal to the frozen ones.
    - Each view is the manifest's slot-0 baseline generated view; 42/42 stack files equal the manifest SHA-256.
    - The 9 sealed panels match the Stage 1 digest.
  - **A7.**
    - All **1,050 test records are bitwise equal to the original A7** (centers, z, I_G, ranks, ignore mask, plane); 453,056 accepted centers, no empty frame.
    - The eligible pixels, positive mass and target digest re-derived with the original target code equal the record.
    - The run-local cache has the Stage 3 identity, and the shared Stage 3 cache still holds no test record.
  - **Identical inputs.** The encoder-input digest re-derived from the stack bytes (`503c7345cbba…`) equals every model's record, as do the frame-ID and target digests.
  - **Exports.** For each of the 5 models:
    - six tables in the locked partition;
    - frame identities equal `test_frames.parquet`;
    - the references equal the original A7 centers;
    - TP + FN equals the accepted centers per frame;
    - F1, P, R, AP and loss recomputed from the Parquet equal `test.json` exactly (difference 0).

**Clean test results** (1,050 frames, 14 groups, 453,056 A7 centers; point estimates only: Stage 8 adds the group bootstrap)

| Model (validation winner) | F1@0.5 | Mean-map floor F1 | AP | Floor AP | P | R | Loss |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `pretrained`, step 0 | 0.15878 | 0.16615 | 0.07358 | 0.07516 | 0.0976 | 0.4252 | 1.40986 |
| `poisson_only` seed 0 (epoch 10) | 0.16077 | 0.16591 | 0.07431 | 0.07342 | 0.0989 | 0.4286 | 1.40948 |
| `poisson_only` seed 1 (epoch 5) | 0.16067 | 0.16677 | 0.07419 | 0.07442 | 0.0989 | 0.4280 | 1.41002 |
| `physical_fixed` seed 0 (epoch 5) | 0.16057 | 0.16628 | 0.07437 | 0.07392 | 0.0989 | 0.4274 | 1.40982 |
| `physical_fixed` seed 1 (epoch 5) | 0.16054 | 0.16667 | 0.07432 | 0.07413 | 0.0988 | 0.4272 | 1.41022 |

| Contrast (clean test, point) | ΔF1 seed 0 | ΔF1 seed 1 | ΔF1 mean | ΔAP mean |
| --- | --- | --- | --- | --- |
| `physical_fixed − pretrained` (primary) | +0.00179 | +0.00176 | +0.00177 | +0.00077 |
| `physical_fixed − poisson_only` (primary) | −0.00020 | −0.00013 | −0.00017 | +0.00010 |
| `poisson_only − pretrained` (context) | +0.00199 | +0.00189 | +0.00194 | +0.00067 |

- The test repeats the validation picture.
  - Both adapted arms are about +0.002 F1 over `pretrained`.
  - `physical_fixed` and `poisson_only` are within 0.0002 F1 of each other, with the same sign in both seeds.
- **Every model's test F1 is below its own content-free mean-map floor**, by 0.005–0.007. Every model has precision about 0.10, with about 9 false positives per true positive.
- AP is within ±0.002 of the floor.
- The interpretation (group uncertainty, the head and threshold, the patch-token change) belongs to Stage 8. The likely reading, already raised by the Stage 6 probe-budget diagnostic, is that the 5-epoch one-layer probe limits what this comparison can resolve.
- The test holdout is now spent. A change to the probe or detector prompted by these scores would need a new independent holdout.

### Observation for Iman before `locked_test`

The pipeline is verified, but on validation the detector does not separate the arms, and it barely separates them from the content-free floor:

| Model (validation winner) | F1@0.5 | Mean-map floor F1 | AP | Floor AP |
| --- | --- | --- | --- | --- |
| `pretrained`, step 0 | 0.1621 | 0.1625 | 0.0654 | 0.0636 |
| `poisson_only` seed 0 / 1 | 0.1642 / 0.1642 | 0.1646 / 0.1642 | 0.0641 / 0.0642 | 0.0604 / 0.0611 |
| `physical_fixed` seed 0 / 1 | 0.1642 / 0.1643 | 0.1644 / 0.1655 | 0.0642 / 0.0643 | 0.0603 / 0.0615 |

- Primary contrast on validation, `physical_fixed − poisson_only`: ΔF1 −0.00004 (seed 0) and +0.00008 (seed 1); ΔAP +0.00013 and +0.00010.
- Both arms vs `pretrained`: ΔF1 ≈ +0.002, and every winner sits at or just below its own mean-map floor.
- **The encoder did change.** The median patch-token change is 0.38 at epoch 5 and 0.43 at epoch 10 (repeatability floor exactly 0). The fresh heads fit slightly better than `pretrained` (5-epoch training loss 1.242 vs 1.249). The 5-epoch probe passes almost none of this change on to detection, as the Stage 6 probe-budget diagnostic predicted.
- **The decision is Iman's.** The prompt runs the locked test as declared and interprets a weak head in Stage 8. `locked_test` spends the test holdout: after it, a change to the probe or detector would need a new independent holdout. Any change to the evaluation design therefore has to be made before that job.

## Stage 7: implementation session, unit 7b (2026-12-04)

Unit 7b is the selection lock, `locked_test` (S7-03) and `review_saved_run`. It was implemented after jobs A and B were verified. At the time of this session no test frame had been opened: the dry run below used validation frames relabelled as test. (`locked_test` then ran as job 62631789; see "Verification of `locked_test`, job 62631789".)

**Files changed**

| File | Change |
| --- | --- |
| `src/dinoexplora_pilot/pilot.py` | <ul><li>New section "Unit 7b": `locked_models`, `lock_selection`, `pair_test_views`, `locked_test_views`, `locked_panel_ids`, `target_digest`, `input_digest`, `open_test`, `score_locked`, `locked_panels`, `locked_test`, and `LockError`.</li><li>`run_action`: the new actions `locked_test` (every planned arm and seed, no subset) and `review_saved_run`; the Stage 5 SSL preflight now runs only for `run_one_cycle`/`resume`.</li><li>Departures 7 and 8.</li><li>`run_plan` and everything it reads are unchanged, so the plan stays `dd3692ef6e37…`.</li></ul> |
| `src/dinoexplora_pilot/stage07.py` | <ul><li>`read_lock`, `lock_table`, `locked_records`, `locked_metrics`, `locked_panel_counts`, `locked_checks`; `s7_03_row` now checks the evidence.</li><li>4 new tables: `selection_lock`, `test_metrics`, `test_checks`, `test_panel_counts`.</li><li>`panel_counts` (S7-02) reads only the validation panels.</li><li>`run/` also copies the lock and the test records.</li><li>`stage_07.json` gains `selection_lock`, `test` and a `next_action` that follows the run state.</li></ul> |
| `__main__.py` | Actions `locked_test` and `review_saved_run`. |
| `slurm/stage07_pilot.sbatch` | `case run_one_cycle \| resume \| locked_test`; the end-of-job summary also prints the lock and the test metrics. Nothing else changed. |
| `notebooks/DINOv3_ExPLoRA_Physical_Views.ipynb` | Action list and table, the lock and test metrics in the results cells, the S7-03 description. Outputs cleared (the executed copies stay in the job snapshots). |
| `tests/test_pilot.py` | 2 new tests: <ul><li>the lock is refused until every run is final, then written once; a changed decoding setting, `best/head.pt` or winner is refused;</li><li>one generated nominal view per frozen test frame.</li></ul> |

**Design**

- **Selection lock.** `locked_test` first writes `outputs/runs/pilot-v1/selection_lock.json`, before anything about the test split is read.
  - Content: run ID, plan and protocol SHA-256, selection rule, arms (reference, adapted, optional not run), seeds, contrasts, decoding settings, baseline identity, and 5 models.
    - The models are `pretrained` (step 0: the baseline head and mean map) and each arm × seed validation winner.
    - Each model records its milestone, epoch, update and label; the file SHA-256 of its encoder, head and mean training map; its encoder and head state SHA-256; and its validation F1, AP and loss.
  - `lock_sha256` is the fingerprint of the content; `locked_utc` has microseconds.
  - It is refused (`LockError`, nothing written) unless every run is at update 500, with both milestones evaluated and a final `best.json` that equals both the ranking recomputed from `metrics.json` and its own files.
  - A later call recomputes the content. If anything differs, it refuses and names the keys, so the selection cannot change after the lock.
- **Opening the test** (`open_test`, only after the lock).
  - Views: the clean generated nominal view (slot 0, baseline role) of each of the 1,050 frozen Stage 1 test frames, from the published clean manifest. The manifest SHA-256 is checked against `views.clean_manifest_sha256`, and each view's split, sim ID, α and depth must equal its frozen frame.
  - A7 records are derived inside the action into a run-local cache, `locked_test/labels/`; the verified shared A7 cache is not written. Each record is read back and its digest checked.
  - Targets and eligibility are the Stage 6 ones; the eligible pixels must equal the label table. The loss uses the train-only `pos_weight`, and the strata the train-defined I_G edges.
  - Panels are the sealed Stage 1 test panels (`sealed/test_panels.csv`, SHA-256 checked against the frozen plan), populated frames only.
  - `locked_test/test_frames.parquet` and `test_inputs.json` (opening time, lock, frame, label and target digests, panel IDs, A7 cache summary) are written the first time. A later call must re-derive the same table.
- **Scoring** (`score_locked`, per model; `locked_test/<model>/test.json` is written last, so a re-run skips finished models).
  - The encoder, head and mean-map digests must equal the lock. The head is the model's own validation head: **nothing is fitted after the lock**.
  - Feature extraction, heatmaps, decoding and matching are the Stage 6 code, unchanged.
  - Outputs:
    - the six Parquet tables under `exports/run=pilot-v1/split=test/arm=<arm>/seed=<k>/milestone=<m>/regime=clean/`, read back;
    - `frame_counts.csv` (per-frame counts and loss);
    - the mean-map floor (reporting only);
    - the heatmaps of the panel frames.
  - The record holds the digests of the frame IDs, the encoder inputs (preprocessed batches in extraction order) and the targets. Identical inputs across models are therefore proved, not assumed.
- **Test panels** (`locked_panels`). Per seed: `pretrained` plus each arm's own winner for that seed, each row labelled with its actual milestone (`figures/test_paired_seed<k>_selected_<frame>_panel.png`). Each row is re-scored from its saved heatmap and compared with the exported table.
- **`review_saved_run`.** Rebuilds `reports/stage_07/` from the saved run on the CPU, with no write to the run directory and no job record. It adds no evidence: rows still pass only on the GPU jobs' records.
- **S7-03 passes only if all of these hold:**
  - the lock fingerprint, plan and protocol match, and all 5 models are locked;
  - per run: locked milestone = recomputed ranking = `best.json`, and the `best` files are unchanged;
  - the test frames are the frozen Stage 1 test frames, the frame table is the one recorded when the test was opened, and the lock precedes the opening;
  - per model:
    - scored after the lock, under the same lock;
    - milestone, encoder, head and mean map equal the lock;
    - identical inputs (frame IDs, encoder inputs, targets);
    - exported frame identities equal the frame table;
    - complete export: F1@0.5 and AP recomputed from the six tables equal `test.json`, in the expected directory;
  - every sealed panel frame × model has equal counts, for each seed;
  - every job ran on the A100-SXM4-40GB.

**Departures** (also in `reports/stage_07.json`):

7. `locked_test` derives the test frames' A7 records inside the action into a run-local label cache (`<run>/locked_test/labels/`), so the verified Stage 3 cache stays unchanged. The test targets and strata use the train-only weight and the train-defined I_G edges, and each locked model's mean-map floor is scored beside it.
8. `review_saved_run` in Stage 7 rebuilds the Stage 7 report read-only on the CPU from the saved run. Stage 8 adds the group-bootstrap contrasts and the aggregate figures.

**Agent dry run** (development only: CPU FP32 on login29, scratchpad; not evidence)

- **Tests.** `tests/test_pilot.py`: 12 tests pass (2 new). Full CPU suite: 138 passed, 1 GPU test skipped. `ruff` is clean on the changed files.
- **Subset.** The unit 7a subset: 2 specimens × 3 QA depths, so 4 updates per run; 25 train and 13 validation probe frames with the subset's own weight. The test split is replaced by 12 *validation* frames relabelled `test` (2 of them as panels), so **no real test frame was read**. Each action ran as a separate process:
  1. `run_one_cycle`: all 4 runs at update 2.
  2. `locked_test` before the runs were final: refused (`the selection cannot be locked: poisson_only/seed0 is not final (update 2 of 4, evaluated ['epoch001'])`, and the same for the other three runs). No `selection_lock.json` and no `locked_test/` were written.
  3. `resume`: 4/4 runs final, boundary checks 120/120.
  4. `locked_test`: lock `5caebc83a4ba` written at 20:25:28.524 UTC; test opened at 20:25:28.572 (12 A7 records derived into the run-local cache in 2.1 s).
     - The first score then stopped on a bug: `KeyError: 'mean_map_file_sha256'` in `score_locked`.
     - **Fixed:** the head and mean-map file digests are now measured once, checked against the lock and recorded.
  5. `locked_test` again, after the fix, on the state the crash left:
     - the lock and its opening time were reused; the 12 records came from the cache, and the frame table matched;
     - all 5 models were scored, with readback equal 5/5;
     - 4 test panels, counts 12/12.
  6. `locked_test` once more: it reported the committed results; nothing was re-scored and no panel was redrawn.
  7. `review_saved_run` into a separate reports directory: the package took 8 s. All 4 new tables and the run records (`selection_lock.json`, `locked_test/*`) are present, and the run directory is unchanged (file list, sizes and modification times).
  8. Tamper test: one byte was appended to the locked `physical_fixed/seed1/best/head.pt`.
     - `locked_test` refused (`physical_fixed/seed1: best.json … differs from the recomputed winner … or from its own files`), and no test record changed.
     - `review_saved_run` then showed S7-03 FAIL on "best files unchanged since the lock" (head `481bd44d…` → `74388b49…`) and S7-02 FAIL on the winner's head digest.
     - The file was restored afterwards.
- **S7-03 checks: 40/41 pass.** The only failure is the one the subset forces: "test frames = the frozen Stage 1 test frames" (12 relabelled frames, not 1,050). S7-01 fails only on the rows the subset forces, as in unit 7a: 5 Stage 1 clock rows, and 125 vs 5 head updates. On the CPU every row would be PENDING anyway.
- **Time.** In the subset `locked_test` the package itself ran 246 s. Each process also spent 10–20 min importing over Lustre on the busy login node; a compute node is not expected to show this.

**Decision for Iman first.** `locked_test` spends the test holdout once (see "Observation for Iman before `locked_test`"). Up to that job nothing is locked, and the evaluation design can still change. After it, the lock refuses any changed selection, decoding setting or `best` file, and a changed probe or detector would need a new holdout.

**Command for Iman** (only if the test holdout is to be spent now). Close the notebook in VS Code first. Do not re-run or save it after the job.

```bash
cd /pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
sbatch slurm/stage07_pilot.sbatch locked_test
```

**Expected.**

- `baseline: reusing the pretrained head (protocol 8221c9bfb60f)` with validation F1@0.5 0.1621, as in jobs A and B. There is no SSL preflight and no training.
- `selection lock <sha> (<time>): pretrained step0, poisson_only_seed0 epoch010, physical_fixed_seed0 epoch005, poisson_only_seed1 epoch005, physical_fixed_seed1 epoch005`.
- `test opened <time>: 1050 frames (14 specimens), … A7 centers, 9 sealed panel frames`.
- For each of the 5 models, `test F1@0.5 … (mean-map floor …), AP … (floor …)`; then `locked test complete: 5 models on 1050 frames; 18 new panels`.
- S7-01 PASS, S7-02 PASS, S7-03 PASS.
- **Time.**
  - Package: about 15–20 min. That covers A7 records for 42 stacks; for each model, extraction, scoring and the floor on 1,050 frames (about 1–2 min); 18 panels; and the report.
  - Node start-up: 2–26 min in jobs A and B. The 1:30:00 limit leaves margin.
  - If the job is interrupted, the same command resumes: the lock and the opened frame table are reused, and finished models are not re-scored.
- **Storage.** About 0.4 GB of test exports, plus the run-local A7 cache.

**Files to return.**

- `reports/stage_07/job_<jobid>/`, with `SHA256SUMS`:
  - the executed notebook;
  - the 20 tables, including `selection_lock`, `test_metrics`, `test_checks` and `test_panel_counts`;
  - `checks.csv` and `stage_07.json`;
  - `run/`, including `selection_lock.json` and `locked_test/`;
  - `figures/`, with the 18 test panels.
- `reports/stage_07/stage07-pilot_<jobid>.out`.

**Points for verification** (agent, after the job).

- The lock time precedes the test opening and every test score. The locked winners and digests equal the `best.json` files verified after job B.
- One frame-ID, encoder-input and target digest is shared by all 5 models.
- Test metrics recomputed independently from the Parquet exports (micro-F1 from summed TP/FP/FN; AP from the events).
- The test A7 records: spot-check them against the original A7 code, as in the Stage 3 independent check, since they are new records.
- Then Stage 8 (paired scores, bootstrap contrasts, interpretation). Stage 8 does not reopen the test.

## Stage 7: implementation session, unit 7a (2026-12-03)

Stage 7 is too large for one session. **Unit 7a** is the matched pilot up to validation selection:

- plan;
- allocation check and preflight;
- `run_one_cycle` / `resume` with the commit and restart test;
- milestone evaluation with the mean-map floor and the patch-token change;
- ranking and `best`;
- paired panels;
- the S7-01/S7-02 report.

**Unit 7b** is the selection lock, `locked_test` (S7-03) and `review_saved_run`; see the end of this section.

**Files added or changed**

| File | What it holds |
| --- | --- |
| `src/dinoexplora_pilot/pilot.py` (new) | The operator. <ul><li>`settings`, `run_plan`/`write_plan`: `run_plan.json` is written once before the first update; a later call with a different plan raises `PlanMismatch`, naming the sections that differ.</li><li>`allocation`: GPU model and CPUs checked before any write.</li><li>`train_cycle` (Stage 4 sampler, Stage 5 `SSLTrainer`, DataLoader of `StepDataset`).</li><li>`commit_latest`, `restore`, `boundary_probe`, `compare_probe`; `save_snapshot`/`load_encoder`.</li><li>`evaluate_encoder` (fresh head, clean validation, exports, mean-map floor); `qa_change`/`qa_similarity`/`qa_summary`.</li><li>`rank_milestones`, `update_best`; `paired_baseline`; `milestone_panels`.</li><li>`run_one`, `run_action`.</li></ul> |
| `src/dinoexplora_pilot/stage07.py` (new) | `write_report`: rebuilds `reports/stage_07/` from the saved run, read-only on the CPU. It writes 16 tables, `run/` record copies and figures (the learning-and-selection aggregate plus the paired panels), and the S7-01..S7-03 rows. |
| `__main__.py` | New actions `pilot_plan`, `run_one_cycle`, `resume`; options `--run-id`, `--device`, `--arms`, `--seeds`. |
| `configs/pilot.yaml` | New section `pilot` (appended; nothing else changed): <ul><li>`run_id: pilot-v1`, `runs_dir: …/outputs/runs`, `optional_arms: [physical_pool8]`;</li><li>`allocation.gpu_name: NVIDIA A100-SXM4-40GB`;</li><li>`baseline` (verified Stage 6 directory, protocol `8221c9bf…`, head `efce2bb6…`);</li><li>`qa` (2 mrad, depths 60/260/500 Å, seed 0, epoch key −1);</li><li>`restart` (8 QA frames, relative tolerance 1e-6).</li></ul> |
| `tests/test_pilot.py` (new) | 10 CPU tests (toy dataset, reduced DINO head): <ul><li>settings refusals; horizon, milestones and partitions; allocation messages;</li><li>matched IDs, signs and doses across `poisson_only`, `physical_fixed` and `physical_pool8` (two fields per role); seeds differ;</li><li>plan written once, a changed plan refused, and the plan-only report;</li><li>ranking tie rules; QA change, floor and zero denominator; a skipped update stops the cycle;</li><li>commit → restore reproduces the boundary, and the restored trainer continues bit-identically; corrupt checkpoint and state refused; snapshot reload;</li><li>the report's matched-inputs check flags an edited dose.</li></ul> |
| `notebooks/DINOv3_ExPLoRA_Physical_Views.ipynb` (new) | The operator notebook, a thin CLI wrapper. <ul><li>The first code cell holds `ACTION` (default `plan`, or `PILOT_ACTION`), config, run ID, arms, seeds and device, and the dataset root/version and budgets, which are checked against the config.</li><li>It runs `sys.executable -m dinoexplora_pilot <action> …`; outside Slurm a GPU action only prints the `sbatch` command.</li><li>It shows the committed outputs, and the last cell writes and prints the check table.</li></ul> |
| `slurm/stage07_pilot.sbatch` (new) | <ul><li>Resources: `m5483_g`, `gpu&hbm40g`, shared QOS, 1 GPU, 32 CPUs, 1:30:00, `--dependency=singleton`.</li><li>The action (`run_one_cycle` \| `resume`) is the first argument and is exported as `PILOT_ACTION`.</li><li>Executes the notebook in place, then snapshots `reports/stage_07/{*.csv, figures, run}`, `reports/stage_07.json` and the executed notebook into a read-only `reports/stage_07/job_<jobid>/` with `SHA256SUMS`.</li><li>The snapshot is sealed only if every file was written by the job.</li></ul> |
| `reports/stage_07/` | Created empty, so that the job's log path exists. |

**Design**

- **Plan** (`outputs/runs/pilot-v1/run_plan.json`, written before the first update). It records:
  - arms with their descriptions, `physical_pool8` as optional and not run;
  - SSL seeds 0 and 1: 4 runs, equal to the Stage 1 declared 4, so both seeds fit;
  - probe seed 17, order seed 29;
  - horizon 2 cycles × 5 epochs × 50 updates = 500 (tail 7), milestones epoch 5 / update 250 and epoch 10 / update 500;
  - SSL model, pairs, peak LR and schedule digest; sampler fingerprints;
  - probe budget (125 updates per fit) and the baseline-reuse rule;
  - selection rule; metrics, including the floor as reporting only; the primary contrasts; the locked-test design; the QA design;
  - configuration fingerprints.

  On the real training manifest (CPU, scratch run directory) its SHA-256 is `dd3692ef6e37…`. The real run must write the same plan, since the run directory is not part of it. The cost estimate from `budget.assumptions` sits beside the plan, outside the fingerprint: SSL 0.17 GPU-h for all 4 runs; storage 2.4 GB `latest` + 1.0 GB snapshots and `best` + 0.33 GB validation exports.
- **Matching.** Every view draw is keyed (`stream_rng`), so for one seed the arms share each update's logical IDs, occurrences, positions, signs and slot doses; only the fields and their counts differ. `build_ssl_model(cfg, seed)` gives the same initial student and teacher in every arm. Schedules are built once for S = 500, and only applied updates advance the clock.
- **One call = one cycle per run.**
  - `run_action` checks the allocation (A100-SXM4-40GB, CPUs ≥ 8 workers + 1). On a mismatch it prints the affected settings and stops before any write.
  - It then writes or checks the plan, runs the Stage 5 preflight on disposable state (`jobs/<job>_preflight.csv`), fixes the run's probe protocol (written once, refused if it changes), and prepares the baseline.
  - Per seed and arm, `run_one`:
    1. restores `latest`;
    2. reproduces the committed boundary in this new process;
    3. completes any pending evaluation;
    4. trains the next cycle;
    5. writes the cycle's SSL log and realized inputs, the EMA snapshot and the boundary probe;
    6. commits `latest.json` atomically (it names the checkpoint and its SHA-256);
    7. reloads the committed file in the same process and compares;
    8. evaluates the milestone.
  - A run already at update 500 only reports its committed result.
- **Checkpoint.** Model state (student and EMA backbones with LoRA deltas, DINO heads), AdamW, update index and the torch CPU/CUDA generator states. Its metadata carries:
  - plan, schedule, sampler, protocol and configuration digests;
  - the precision, and a note that BF16 needs no scaler;
  - the job, and the boundary probe.
- **Boundary probe** (the restart test):
  - model and AdamW digests;
  - the next batch's ID, sign, dose, view and realized-tensor digests;
  - the next update's loss and terms, computed without a step;
  - EMA patch tokens on 8 QA frames.

  Losses and tokens must agree within 1e-6 relative; bitwise equality is also recorded.
- **Milestone evaluation.**
  1. The EMA backbone is saved as a full snapshot, then reloaded from disk; on the panel frames its features are compared with the live teacher's.
  2. A copy of the canonical head gets a fresh fit (`budget.probe` unchanged).
  3. It is scored on the 525 clean validation frames, with the six Stage 6 Parquet tables under `exports/run=pilot-v1/split=validation/arm=<arm>/seed=<k>/milestone=<m>/regime=clean/`, read back.
  4. The head's mean training map is scored with the same decoder and matchers: the content-free floor, reported only.
  5. QA:
     - `|Z_EMA − Z_orig|_F/|Z_orig|_F` per frame and slot on the 63 training-QA quartets (252 frames), with the original encoder repeated as the floor;
     - CLS cosine of positive and different-specimen pairs;
     - same-grid patch cosine and top-1 match.

  `metrics.json` is written last, as the completion mark.
- **Baseline.** The protocol is recomputed on the job's device; the Stage 6 head is reused only when it equals `8221c9bf…`. Its validation scores must then reproduce Stage 6 exactly: the metrics and the per-frame TP/FP/FN/candidates. Otherwise `pretrained` is fitted once under the run protocol.
- **Selection.** Within each arm and seed: highest validation F1@0.5, then lower eligible-pixel loss, then the earlier epoch (`ranking.csv`). `best/` holds the full EMA snapshot, its exact fresh head and `best.json` (rule, metrics, floor, digests, baseline identity).
- **Panels.** For each seed and milestone, once both arms are evaluated: `pretrained · SSL step 0` plus one row per arm on the same 18 seeded validation frames. Each row is re-scored from its saved heatmap, and its TP/FP/FN must equal the exported table.
- **Report** (`stage07.write_report`, read-only).
  - S7-01:
    - matched inputs per seed, cycle and arm, from the realized-input Parquet and the logged digests, and each epoch visits every identity once;
    - the plan clock against the frozen Stage 1 plan, and every logged update against the plan (applied, clock = batch index, epoch, examples and tail, schedule values);
    - every fit's protocol and its 125 updates in the verified Stage 6 batch order;
    - every boundary check.
  - S7-02:
    - the ranking recomputed from `metrics.json`;
    - `best` file digests;
    - `best` head and encoder reloaded on the CPU to the winner's state digests;
    - metrics recomputed from the Parquet exports;
    - floor and QA present; reload; panel counts; the aggregate figure.
  - A row passes only on evidence from jobs on the planned GPU, with every run final and a later-job restart for every run; otherwise it is PENDING.
- **Locked test.** No code in unit 7a opens a test frame.

**Departures** (also in `reports/stage_07.json`):

1. Every run job checks the allocation and repeats the Stage 5 production preflight on disposable state before touching committed state. This replaces a separate `verify_model` call.
2. A skipped SSL update stops the cycle without committing, so the arms never diverge in their stream or clock.
3. The commit point is the atomic replacement of `latest.json`. An interrupted cycle is re-run from the previous boundary.
4. Each milestone is evaluated from its snapshot reloaded from disk. A pending evaluation is completed by the next call (idempotent).
5. The training-QA quartets are `physical_fixed` quartets of every training specimen at 2 mrad and 60/260/500 Å, realized once with seed 0 and an off-schedule epoch key, identical for every arm and seed. Tokens come from `forward_features`.
6. `--dependency=singleton` serializes the run jobs.

**Agent dry runs** (development only: CPU FP32, login31, scratchpad; not evidence)

- **Tests.** The 10 new tests pass. The full CPU suite passes 136, with 1 GPU test skipped. `ruff` is clean on the new files. Five findings remain in files this session did not touch (`stage00.py` ×3 ISC004, `environment.py` PLR0402, `tests/test_backbone.py` FURB192); they are left as they are.
- **Real plan.** `pilot_plan` on the real manifest, in a scratch run directory: 2 s, `dd3692ef6e37…`. All 9 plan clock checks pass against the frozen Stage 1 plan: 50 updates per epoch, 10 epochs, 500 updates, tail 7, milestones (5, 250) and (10, 500), 125 head updates, 4 ≤ 4 runs, and the schedule digest.
- **Subset pilot.** The driver patches the training manifest down to 2 specimens × 3 QA depths (batch 4: 2 updates per epoch, 1-epoch cycles) and the probe frames to 25 train and 13 validation frames (2 panels), with the subset's own weight.
  - Run as separate processes: `run_one_cycle` (90 s), `resume` (97 s), `resume` again (39 s).
  - Matched inputs 8/8: equal IDs, signs and doses, 18 of 24 views different. Boundary checks 136/136: 68 in the same process and 68 in later processes. Loss, terms and EMA tokens were bitwise equal after restart.
  - Winner reconstruction 44/44. Snapshot reload bitwise 8/8. Panel counts 24/24.
  - An evaluation whose `metrics.json` was removed was redone by the next call, with identical metrics and head.
  - A completed run only reports its committed result.
  - A CUDA request on login31 (A100-PCIE-40GB) was refused before any write: the run directory was unchanged.
  - The only failing rows are those the subset forces: 5 Stage 1 clock rows, and 125 vs 5 head updates with the Stage 6 batch order.
  - The reuse branch was forced on the subset: the Stage 6 head loads (`efce2bb6…`), encoder `8c03a861…`, and "not reproduced" is reported, as it must be for a subset.
  - Metrics recomputed from the verified Stage 6 validation exports equal `stage_06.json` under the pilot's comparison. So the GPU job should reproduce the baseline exactly.
- **Notebook.** A scratch copy ran with nbconvert. `pilot_plan`: exit 0, report written, S7 rows PENDING. `run_one_cycle` outside Slurm: printed the `sbatch` command and ran nothing.
- **Bug fixed before handover.** `restore` now loads the checkpoint on the CPU. Loading it to CUDA would have handed `torch.set_rng_state` a CUDA tensor; this would have failed only on the GPU.

**Command for Iman.** Close the notebook in VS Code. Submit the batch jobs and nothing else. Do not re-run or save the notebook in VS Code afterwards.

```bash
cd /pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
sbatch slurm/stage07_pilot.sbatch run_one_cycle
# after that job has ended:
sbatch slurm/stage07_pilot.sbatch resume
```

**Expected.** About 25 min per job (initial estimate); the 1:30:00 limit leaves margin.

- **Job A.**
  - `baseline: reusing the pretrained head (protocol 8221c9bfb60f)` with validation F1@0.5 0.1621 and AP 0.0654, as in Stage 6.
  - For each of the 4 runs: `committed update 250`, the epoch-5 validation F1/AP beside the floor.
  - S7-01 and S7-02 stay PENDING (update 250 of 500; no later-job restart yet).
- **Job B.**
  - Each run: `restored update 250; restart checks 13/13 passed`, then `committed update 500` and the epoch-10 evaluation.
  - S7-01 PASS, S7-02 PASS, S7-03 PENDING.

**Files to return** (after each job):

- `reports/stage_07/job_<jobid>/`: the executed notebook, the 16 tables, `checks.csv`, `stage_07.json`, `run/` and `figures/`, with `SHA256SUMS`;
- `reports/stage_07/stage07-pilot_<jobid>.out`.

The run itself stays in `outputs/runs/pilot-v1/` (about 4 GB).

**Points for verification**

- **Restart and reload tolerance.** The restart and reload checks use 1e-6 relative, and were bitwise on the CPU. On the A100, the BF16 next-update loss and the TF32 tokens are expected to be bitwise too: same GPU model, shapes and kernels. If only those rows differ, by a small amount, while every state digest matches, the cause is kernel non-determinism, not a restart error. That would be reported to Iman, not loosened silently.
- **Untested on the GPU:**
  - loader throughput with 8 workers inside the cycle (the Stage 5 preflight measured one process);
  - the host memory of 8 stack caches;
  - the runtime estimate.

**Unit 7b: next file, symbols and command** (done on 2026-12-04; see "Stage 7: implementation session, unit 7b")

- `src/dinoexplora_pilot/pilot.py`:
  - `lock_selection(s, plan)`: refuses unless every run is final; writes `<run>/selection_lock.json` once, with the winners, `best` digests, arm choices, decoding settings, plan and protocol SHA-256 and the time;
  - `locked_test(ctx)`: lock first, then derive the test A7 lists and frames inside the action, and score `pretrained` plus each arm's winner per seed on identical clean test frames. It writes the full Stage 6 Parquet tables under `split=test`, per-frame counts and losses, and seeded test panels labeled with the actual milestone;
  - add both to `ACTIONS`, plus `review_saved_run` (read-only CPU reconstruction).
- `src/dinoexplora_pilot/stage07.py`: replace `s7_03_row` with the S7-03 checks:
  - lock time < first test-score time;
  - identical test inputs across models (frame IDs, input and target digests);
  - complete exports.
- Update `__main__.py`, the notebook's action list and the sbatch `case` to accept `locked_test`.
- Start command for the next session: read `STAGE_STATUS.md`, the Stage 7 section of the prompt, and `src/dinoexplora_pilot/pilot.py` (`run_action`, `rank_milestones`, `update_best`). Implement unit 7b only after Iman's jobs A and B are verified.

## Stage 6 check IDs

| ID | Status | Evidence (written by the notebook) |
| --- | --- | --- |
| S6-01 | PASS (verified). 12/12 on the GPU: <ul><li>Head: one `Conv2d(384, 256, 1)` with bias, 98,560 trainable parameters; backbone frozen (0 trainable encoder tensors, eval mode).</li><li>Placement: patch (2, 7) channel 59 lands only at (35, 123); pixel shuffle equals the explicit map for all 65,536 pairs.</li><li>Two fresh heads bit-identical to the canonical head, no shared storage. Head B stepped alone equals head A bitwise (max \|A − B\| 0).</li><li>Masked loss vs explicit float64: 1.6e-8 relative (3,887,677 eligible pixels). Ignored pixels: same loss, zero gradient. Empty reference list: \|diff\| 1.9e-8. Both refusals raise.</li><li>Head-only update: head A changes, everything else bit-identical. AdamW first step within 2.1e-9 (≤ 1e-7).</li></ul> | `reports/stage_06/verified_job62568184/{detector_checks, head_fit}.csv`, `heads/` |
| S6-02 | PASS (verified). 13/13 after writing and reading the production Parquet: <ul><li>refs (10,10), (10,20) vs preds (10,11), (11,10), (40,40): TP 1, FP 2, FN 1, F1 0.4; AP 0.5;</li><li>ties, maximum cardinality, empty frames, a candidate below 0.5, pooled micro F1 0.5 and AP 0.256;</li><li>decoder: plateau, NMS radius, inclusive threshold, equal scores, geometry first.</li></ul> | `reports/stage_06/verified_job62568184/fixture_checks.csv`, `fixtures/{matching,decoder}/*.parquet` |
| S6-03 | PASS (verified). <ul><li>Features FP32 with TF32 matmul/conv, autocast off, flags restored on exit. The grid equals `x_norm_patchtokens` (max diff 0).</li><li>125 head updates = 5 × (24 × 64 + 39), in the keyed order, as the Stage 1 plan.</li><li>Probe protocol (SHA-256 `8221c9bf…`) fixed at 02:25:04 UTC, before the validation export (02:25:49).</li><li>Six zstd Parquet tables per split, read back; every metric recomputed from them equals the in-memory value.</li><li>18 panels and 4 aggregates, each with its CSV.</li></ul> Baseline and flags under "Verification" below. | `reports/stage_06/verified_job62568184/{precision_checks, precision_changes, fit_checks, head_fit, export_checks, export_sizes, metrics, threshold_sweep, depth_curves, panel_counts, budget_measurements}.csv`, `probe_protocol.json`, `exports/`, `heads/`, `figures/` |

**Verification (2026-12-03).** The evidence is sbatch job 62568184 on nid002408 (A100-SXM4-40GB), 18:20:16–18:26:56 PST (6 min 40 s), state COMPLETED 0:0.

- **Run.** nbconvert executed the notebook: 11 code cells, 0 errors, cells 02:20:47–02:26:47 UTC.
- **Snapshot.** The batch script copied the evidence to the read-only `reports/stage_06/job_62568184/`, where 87/87 files pass `sha256sum -c`. The live `reports/stage_06/` files, `reports/stage_06.json` and the notebook are byte-identical to it, so nothing overwrote them. `reports/stage_06.json` is left unchanged, as for Stage 5.
- **Frozen copy.** `reports/stage_06/verified_job62568184/` holds:
  - the job's files with their `job_SHA256SUMS`, and the job log;
  - `independent_check/`: the script, its log and outputs; `diagnostics/` (position prior and orientation, below); and `budget_recompute/` (the Stage 1 estimates with the measured assumptions).

  A new `SHA256SUMS` covers all 102 files.

The independent check, `independent_check/verify_stage06.py` (CPU, 335 s, 16 threads, peak RSS 4.8 GB), passes **33/33**. It imports nothing from `probe`, `detection` or `stage06`. It uses only `config.load_config`, the `labels` dataclasses, the Stage 3-verified `probe_targets` (mask and targets), the Stage 4-verified `views` (stack reads and preprocessing), the vendored DINOv3 and torch. It has its own:
- decoder, and exact primary matcher (linear assignment per connected component);
- greedy ranked matcher and pooled AP;
- keyed RNG and A7 SQLite reader;
- CPU FP32 features, a fit replay with hand-written AdamW, and a bootstrap.

- **Provenance (6/6).**
  - The snapshot equals its `SHA256SUMS`, and the source SHA-256 of the 7 modules at run time equal the current files.
  - The notebook ran on nid002408 with CUDA, 0 errors; `checks.csv` = `stage_06.json` = the notebook output.
  - The pinned input digests equal the current files and config.
  - No test frame: the exported frames are the Stage 3 probe frames, which are the Stage 1 train/validation IDs (1,575 / 525).
- **S6-01 (4/4).**
  - Saved heads: 98,560 parameters; the digests equal the files and `stage_06.json`.
  - The canonical head, re-drawn on the CPU from SHA-256(`pilot-probe-head-init-v1:17`) (seed 8939082914788152354), equals the saved one.
  - The check's own placement map equals pixel shuffle.
  - The recorded GPU sub-checks are within their tolerances.
- **S6-02 (3/3).**
  - The matching fixtures, recomputed from the exported Parquet with the check's own matchers, give the hand values.
  - The check's own decoder on re-made heatmaps gives the hand lists, and these equal the exported candidates and primary flags.
- **S6-03 (20/20).**
  - **Protocol and precision.** The protocol hash and recipe equal the spec. TF32 vs IEEE features over 64 frames: median 1.6e-3, max 3.7e-3 relative. One Poisson count at the p50 dose changes them by a median of 0.11 (min 0.051).
  - **Fit.** 125 updates; every batch digest equals the check's own keyed order.
  - **Inputs.** The check's own A7 reader matches the Stage 3 label digests and accepted counts for all 2,100 records, and the eligible pixels match Stage 3 for every frame.
  - **Fit replay.** A replay on CPU FP32 features with the check's own loss and AdamW matches the GPU fit: per-update loss within 3.9e-5 relative (≤ 5e-4); the learned update differs by 0.25% of its norm (≤ 5%).
  - **Exports.**
    - Layout, compression and row groups are as specified.
    - The frame index equals the Stage 3 probe frames.
    - The references equal the check's own A7 read, with I_G edges at the training quartiles.
    - The candidate lists (4,972,174) are ordered, eligible and ≥ 3 px apart.
  - **Saved head on the check's own CPU FP32 features and decoder.**
    - 99.55% of candidates fall at the same pixel (≥ 99%), and the 99.9th percentile of |Δ score| is 1.9e-3. TF32 accounts for the rest.
    - F1@0.5 agrees within 1e-4.
    - The float64 eligible-pixel loss matches the export: pooled within 4.1e-5 relative.
  - **Metrics.** The check's own recomputation reproduces:
    - the primary matcher, per frame (TP/FP/FN and minimum total distance), and every ranked AP event;
    - the pooled metrics and full PR curves;
    - 14 strata rows, the 18-row threshold sweep with its flag, and 150 depth-curve rows with 2,000 own bootstrap draws.
  - **Panels and budget.** 18/18 panels agree with the exported tables, and the budget measurements equal the file sizes, row counts and recorded timings.
- **Figures.** The 4 aggregates and one validation panel were viewed with their CSVs. The other 17 panels are checked numerically, as above.

**Pretrained baseline** (GPU, the evidence; the CPU preview in the implementation session below agrees within 0.001):

| Split | F1@0.5 | P | R | AP | Median error (px) | Loss | Predictions / references per frame |
| --- | --- | --- | --- | --- | --- | --- | --- |
| train | 0.179 | 0.109 | 0.514 | 0.099 | 1.08 | 1.244 | 1,730 / 366 |
| validation | 0.162 | 0.102 | 0.401 | 0.065 | 1.27 | 1.519 | 1,906 / 483 |

- **Weak-detection flag fires:** validation F1@0.5 is 0.162, below 0.5. It is flat across α (validation F1 0.166 / 0.163 / 0.158 at 1 / 2 / 4 mrad) and across depth.
- **No operating-point flag.** The best sweep threshold is 0.6 (train 0.208, validation 0.168). Both gains are below 0.05.

**Measured budget** (`configs/pilot.yaml` `budget.assumptions`, from `budget_measurements.csv`; `ssl_seconds_per_example`, `checkpoint_bytes` and `snapshot_bytes` unchanged):

| Assumption | Was | Pinned | Basis |
| --- | --- | --- | --- |
| `feature_seconds_per_frame` | 0.002 | 0.00133 | Encoder forward only, TF32, batch 64, 2,100 frames. Input read and preprocessing take another 0.0025 s/frame. |
| `head_seconds_per_update` | 0.05 | 0.00627 | Mean of updates 2..125 on cached features |
| `scoring_seconds_per_frame` | 0.05 | 0.0137 | CPU decode + both matchers, one process |
| `candidates_per_frame` | 1,000 | 2,370 | Training frames (validation 2,361) |
| `references_per_frame` | 443 | 366 | Training frames (validation 483) |
| `bytes_per_row` (candidates / references / matches / AP events / PR curve) | 17 / 35 / 9 / 7 / 12 | 6.27 / 16.19 / 9.34 / 5.51 / 14.13 | zstd Parquet, train + validation export |

The Stage 1 plan functions with these values (frozen Stage 1 files unchanged; `independent_check/budget_recompute/`):

| Estimate | Was | Now |
| --- | --- | --- |
| Head fits, GPU | 0.055 GPU-h | 0.028 GPU-h |
| Scoring forwards, GPU | 0.006 GPU-h | 0.004 GPU-h |
| Scoring decode + matching, CPU | 0.160 CPU-h | 0.044 CPU-h |
| Exports, milestone validation + clean test | 0.555 GB | 0.705 GB |
| Exports, Stage 6 train frames | 0.087 GB | 0.111 GB (measured 0.095) |

The export estimate stays above the measurement because it counts `matches` at references per frame and `pr_curve` at candidates per frame. The measured rows per frame are 190 and 1,852.

**Observations for Iman** (informational; they change no row):

- **The fitted head is mostly a fixed spatial map.** On each frame, the mean training logit map explains a median 83% of the logit variance (R² 0.835 train, 0.832 validation). The panels show the same thing: a heatmap near 0.5 with row and column stripes. Median Pearson correlation of logits with:

  | Split | Own target | Mean map (content-free) | Another specimen's target |
  | --- | --- | --- | --- |
  | train | 0.133 | 0.120 | 0.098 |
  | validation | 0.064 | 0.072 | 0.095 |

  On validation, the head predicts its own frame no better than the content-free map does. The small edge on training frames is memorized lattice positions. Table: `independent_check/diagnostics/outputs/position_prior.csv`.
- **The input/target pairing is right.** At 1 mrad, the input window correlates with its target as stored (median 0.231), far more than transposed (0.056) or shifted by 8 px (0.010). At 2 and 4 mrad, the raw window correlates with no orientation (≤ 0.08), so the test is uninformative there. Log: `independent_check/diagnostics/orientation.log`.
- **Conclusion.** The weakness is a property of the prescribed frozen-feature linear probe at this budget (125 updates at lr 1e-3; loss 1.34 → 1.25), not a scoring bug. The independent replay reproduces it.
  - With the baseline near a position prior, Stage 7 arm differences are measured from a floor, and the probe may be too insensitive to show them.
  - Keeping the prescribed probe keeps the pre-registered protocol. Changing its budget (epochs, LR) changes the protocol for every arm, and has to happen before Stage 7.
  - A cheap test before deciding: refit the head with a larger budget on the cached pretrained features. If the frozen features carry atom positions, validation AP should rise well above the mean-map level.
- **GPU-only behaviour, now exercised.** Heads A and B are bitwise equal (deterministic cuDNN), the AdamW first step is within 2.1e-9, and the patch tokens are exact (0).

**Next action.** Stage 6 is verified. Iman agreed to run the probe-budget diagnostic below before deciding whether to keep the prescribed probe. Stage 7 (matched pilot, selection and locked evaluation) follows that decision, in a new session.

## Stage 6 diagnostic: probe budget (2026-12-03)

**Why.** After the Stage 6 verification, Iman agreed to test the probe budget before deciding on the weak-detection flag. The evidence behind the question:

- **Stage 6.** Validation F1@0.5 is 0.162 and AP 0.065, and the head is mostly a fixed spatial map (see "Observations for Iman" above).
- **17_DINOexplora moderate-01.** It used the same head and recipe on 52,350 frames, with one fresh-fit epoch of 818 updates. Validation micro-F1 was 0.16978 for the original encoder and 0.16981 for the adapted one, with fit loss 1.27 (`17_DINOexplora/outputs/runs/moderate-01/{candidates,fresh_fits}.csv`). So 6.5× our update budget did not lift the floor there, and the paired difference was 3e-5.
- **The prompt.** It fixes the probe recipe (LR 1e-3, five epochs) and anticipates a weak head in Stage 8. Changing it would be a recorded departure: `budget.probe`, an amendment of the frozen Stage 1 plan's head-update count, and a Stage 6 re-run.

**Files added or changed**

| File | What it holds |
| --- | --- |
| `src/dinoexplora_pilot/probe_budget.py` (new) | <ul><li>`settings`, `protocols`: the probe protocol SHA-256 of each budget (the Stage 6 protocol with only the epochs changed).</li><li>`fit_budgets`: one fresh fit per budget with the verified `fit_fresh`.</li><li>`heatmaps`, `score_maps` (also scores one map shared by every frame), `position_stats`, `evaluate_budget`, `score_budgets`.</li><li>`reproduction_checks`, `plateau_budget`, `decision`.</li><li>`budget_figure`, `heatmap_figure`, `save_tables`, `write_summary`, `run_diagnostic`.</li></ul> `probe.py`, `detection.py` and `stage06.py` are unchanged. |
| `configs/pilot.yaml` | New `detector.budget_diagnostic`: budgets `[5, 20, 50, 100]` epochs, `plateau_fraction` 0.9, `ap_gate` 0.10, and the verified Stage 6 folder, protocol and head digests. `budget.probe` is unchanged. |
| `__main__.py` | New action `probe_budget` (CLI equivalent of the notebook; `--device cpu` gives PENDING). |
| `tests/test_probe_budget.py` (new) | 13 CPU tests: settings and refusals; the plateau and decision rules (supported, below the gate, not above the mean map, already leveled); reproduction checks (pass, loss drift, protocol and prefix divergence); position statistics; a shared map scores like the same map repeated. |
| `notebooks/stage06_probe_budget_diagnostic.ipynb` (new) | The GPU notebook (kernel `dinoexplora-newdataset`), a thin step-by-step caller of `probe_budget`. |
| `slurm/stage06_probe_budget.sbatch` (new) | Account `m5483_g`, shared QOS, 1 GPU, 32 CPUs, 40 min; log `reports/stage_06_probe_budget/%x_%j.out`. It executes the notebook in place, copies the tables, `summary.json`, heads, figures and the executed notebook into a read-only `reports/stage_06_probe_budget/job_<jobid>/` with `SHA256SUMS` (refusing files older than the job), and prints the checks, metrics and decision. |
| `reports/stage_06_probe_budget/` | Created empty, so that the job's log path exists. |

**Design**

- **Fits.** Budgets of 5 (prescribed), 20, 50 and 100 epochs, i.e. 125, 500, 1,250 and 2,500 updates. Each is a fresh fit: a copy of the canonical head, a new AdamW (lr 1e-3, constant) and the protocol's keyed epoch order, on the Stage 6 features (TF32, batch 64). Nothing else changes.
- **Scoring.** Every head is scored on all train (1,575) and validation (525) frames with the Stage 6 decoder and both matchers. Its content-free **mean map** (the mean of its own training heatmaps, decoded with each frame's geometry) is scored the same way.
- **Position statistics.** Per frame, on eligible pixels: the share of the heatmap's variance explained by the mean map, and the Pearson correlation of the heatmap and of the mean map with the frame's Gaussian A7 target. These are on the score scale, so the 5-epoch values differ slightly from the logit-scale Stage 6 diagnostic.
- **Inputs.** Read exactly as in Stage 6 (`load_inputs`, `build_targets`): train and validation only, locked-test frames never read, the A7 cache read-only. Nothing is written under `reports/stage_06/`.

**Decision rule**, pre-declared in `detector.budget_diagnostic` and the notebook's first cell:

1. **Leveled-off budget** (training frames only): the smallest tested budget whose pooled training loss has made ≥ 90% of the drop from 5 to 100 epochs.
2. **Gate** at that budget (validation): AP ≥ 0.10 and above its mean map's AP.
3. A larger budget is supported only if the leveled-off budget is above 5 epochs and passes the gate; otherwise the prescribed 5 epochs are kept. Iman decides; nothing changes automatically.

**Integrity checks** (`checks.csv`; PASS/FAIL on CUDA, PENDING elsewhere):

- the 5-epoch probe protocol equals the verified Stage 6 protocol (`8221c9bf…`);
- the 5-epoch fit uses the verified Stage 6 batches, with losses within 1e-5 relative; its final head is compared with the verified one (`efce2bb6…`, bitwise expected);
- every larger fit equals the 5-epoch fit after its first 125 updates.

**Agent dry run** (development only: CPU FP32, login node, scratchpad; not evidence). A scratch config with budgets `[5, 6]` keeps CPU time short.

- **Tests.** The 13 new tests pass, and the full CPU suite passes 126, with 1 GPU test skipped.
- **Two runs agree.** `run_diagnostic(device="cpu")` took 6 min 0 s (peak RSS 5.2 GB); the notebook copy, run with nbconvert, took 6 min 32 s, with 8/8 code cells and no errors. Every table, head and figure is byte-identical between them, apart from the timing columns, paths and `written_utc`.
- **Checks as expected off CUDA** (status PENDING):
  - The 5-epoch protocol is `f66a2bd7…`, the same hash as the Stage 6 CPU dry run. The per-budget protocol therefore reproduces Stage 6 exactly on the same backend; on the GPU it must give `8221c9bf…`.
  - The 5-epoch fit uses the same 125 batches. Its loss differs from the GPU fit by at most 3.8e-5 relative, which is the TF32-vs-IEEE feature difference also seen in the Stage 6 independent replay, so this row passes only on the GPU.
  - The 6-epoch fit equals the 5-epoch fit after 125 updates.
- **5-epoch metrics.** These equal the Stage 6 baseline: validation F1@0.5 0.1621 and AP 0.0654. Its content-free mean map already scores validation F1 0.1625 and AP 0.0636, and the panel's heatmaps look almost identical to the mean map. The R² to the mean map is 0.83 on the score scale.
- **Timing.** CPU head update 0.14 s (GPU 0.006 s); CPU scoring 57 s per budget for both splits, head and mean map.

**Command for Iman.** Close the notebook in VS Code, then submit the batch job. Do not re-run or save the notebook in VS Code afterwards; the job executes it.

```bash
cd /pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
sbatch slurm/stage06_probe_budget.sbatch
```

The job log ends with the three checks, F1@0.5 and AP for each budget, split and predictor, and the rule's outcome.

**Files to return:**

- `reports/stage_06_probe_budget/job_<jobid>/`, written by the job: the executed notebook, the 6 tables, `summary.json`, `heads/`, `figures/`, `SHA256SUMS`.
- `reports/stage_06_probe_budget/stage06-probe-budget_<jobid>.out`.

**Next action.** Iman submits the job. The agent then verifies it with independent code (as for Stage 6: its own features, decoder and matchers on the saved heads) and records the outcome. Iman decides the probe budget. If a larger budget is chosen, `budget.probe.epochs`, the Stage 1 plan's head-update count and the Stage 6 baseline must be redone before Stage 7.

### Probe-budget diagnostic: verification of job 62573618 (2026-12-03)

**Evidence.** `reports/stage_06_probe_budget/verified_job62573618/` (read-only; `SHA256SUMS` lists 25 files). It holds:

- the job snapshot, with the job's own hashes as `job_SHA256SUMS` (16/16 match);
- the job log `stage06-probe-budget_62573618.out`;
- `independent_check/`: `verify_probe_budget.py`, its log and `outputs/`.

The job ran on nid001208 (A100, TF32 features). The notebook took 6 min, with 8/8 code cells and no errors. The original snapshot `reports/stage_06_probe_budget/job_62573618/` is unchanged.

**Integrity checks** (`checks.csv`): 3/3 True.

- The 5-epoch protocol is `8221c9bf…`, the Stage 6 protocol.
- The 5-epoch fit has the same 125 batches as Stage 6, with a loss difference of 0, and its head is bitwise equal to the verified Stage 6 head (`efce2bb6…`).
- The 20-, 50- and 100-epoch fits each pass through that head after 125 updates.

**Independent check: 19/19 passed** (CPU FP32, 442 s). `independent_check/verify_probe_budget.py` imports nothing from `probe`, `detection`, `stage06` or `probe_budget`. Its decoder, matchers, AP, keyed order and head digest are copied verbatim from the Stage 6 independent check.

| Part | What was recomputed | Result |
| --- | --- | --- |
| A. Provenance | Snapshot hashes; the 8 source files; notebook cells and host; checks = `summary.json` = notebook; the rule = `detector.budget_diagnostic` = the values typed into the script, with `budget.probe.epochs` still 5; the pinned inputs; the scored frame IDs = Stage 3 probe frames = Stage 1 train/validation IDs (1,575 + 525) | all equal; no test frame |
| B. Fits | Every batch of all four fits from its own keyed order (125, 500, 1,250 and 2,500 updates). Each shorter fit's per-update losses and head states are a bitwise prefix of the 100-epoch fit. Each saved head's digest = file = `summary.json` = the last update. Each budget's protocol is rebuilt from the Stage 6 protocol by changing only the epochs, updates per fit and per-epoch order digests. | all equal |
| C. Replay | Own A7 reader (2,100 records = Stage 3 digests) and own CPU features. The 2,500-update fit is replayed with a hand-written AdamW. | per-update loss within 1.0e-4 relative; learned update within 0.25%, 0.29%, 0.34% and 0.40% of the saved 5-, 20-, 50- and 100-epoch heads |
| D. Scoring | Every saved head and its mean training map, re-scored with own heatmaps, decoder and matchers (16 rows) | \|ΔF1\| ≤ 0.0004, \|ΔAP\| ≤ 0.0003, eligible-pixel loss within 5.5e-5 relative; per-frame counts sum to the pooled tables; position-statistic medians within 0.0006 |
| E. Decision | The rule applied to the recorded values and to own values | both give leveled-off budget 100, larger budget not supported, = `decision.csv` |
| F. Figures | Aggregate figure CSV against the fit history and metrics | equal; both PNGs viewed |

**Results** (pooled over all frames; the mean map is that head's mean training heatmap, scored the same way):

| Epochs (updates) | Loss, train | Loss, validation | Train F1 / AP | Validation F1 / AP | Validation mean map F1 / AP | Validation R² to mean map | Validation corr. with own target (mean map) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 5 (125), prescribed | 1.244 | 1.519 | 0.179 / 0.099 | 0.162 / 0.065 | 0.163 / 0.064 | 0.83 | 0.064 (0.071) |
| 20 (500) | 1.202 | 1.537 | 0.211 / 0.119 | 0.159 / 0.054 | 0.163 / 0.057 | 0.69 | 0.061 (0.071) |
| 50 (1,250) | 1.179 | 1.574 | 0.226 / 0.131 | 0.157 / 0.051 | 0.146 / 0.049 | 0.60 | 0.055 (0.069) |
| 100 (2,500) | 1.164 | 1.590 | 0.231 / 0.139 | 0.155 / 0.049 | 0.147 / 0.048 | 0.53 | 0.053 (0.071) |

R² and correlations are per-frame medians on eligible pixels (`position_stats.csv`).

**Outcome of the pre-declared rule.** Keep the prescribed 5 epochs.

- The training loss falls 0.0796 from 5 to 100 epochs. By 20 epochs it has made 53% of that drop, and by 50 epochs 81%, so the leveled-off budget is 100.
- At 100 epochs, validation AP is 0.049: below the 0.10 gate, though above its mean map (0.048).
- No budget clears the gate. The highest validation AP is 0.065, at the prescribed 5 epochs.

**Interpretation** (informational):

- **More updates fit the training frames.** Train AP rises 0.099 → 0.139. The heatmaps move away from the mean map (train R² 0.83 → 0.57), and their correlation with the frame's own target rises from 0.133 to 0.196 on training frames.
- **None of it transfers.** On validation, AP falls 0.065 → 0.049 and the loss rises 1.52 → 1.59. Correlation with the frame's own target falls 0.064 → 0.053, below the content-free map's (0.069–0.071) at every budget. The extra fit memorizes the training specimens' lattices.
- **Undertraining is ruled out.** The weak Stage 6 head is not an under-trained probe: the frozen last-layer ViT-S/16 patch features, read by one linear layer, carry little Bragg-position information that transfers to unseen specimens. This agrees with 17_DINOexplora, where 818 updates gave the same F1 of about 0.17.
- **Consequence for Stage 7.** Each arm's fresh head starts from a floor near the position prior: validation F1 0.162 for `pretrained`, against 0.163 for its mean map. An arm gains only if SSL adaptation adds position information that transfers to validation frames. Stage 8 has to read the paired differences against this floor, as the prompt anticipates.

**Next action.** Iman confirms keeping the prescribed probe (`budget.probe` unchanged). Then, in a new session, implement Stage 7 (matched pilot, selection and locked evaluation), reusing the Stage 6 pretrained baseline where its protocol fingerprint matches.

## Stage 6: implementation session (2026-12-03)

**Files added or changed**

| File | What it holds |
| --- | --- |
| `src/dinoexplora_pilot/probe.py` (new) | The detector and its fit. Port of 17_DINOexplora `probe.py` (SHA-256 `729145d4…`). <ul><li>`Detector`: `Conv2d(384, 256, 1)` + `pixel_shuffle(16)` + sigmoid, 98,560 parameters.</li><li>The canonical head is drawn on the CPU in a forked RNG keyed by SHA-256(`pilot-probe-head-init-v1:17`).</li><li>Precision scopes: `feature_scope` (TF32 matmul/conv on CUDA, IEEE on the CPU, autocast off) and `head_scope` (IEEE, deterministic cuDNN). Both restore every flag.</li><li>`patch_features`: the final-norm patch grid. `masked_bce_sum` refuses an all-masked batch.</li><li>`probe_order`: keyed epoch permutations. `check_weight` refuses a foreign or zero-positive-mass weight.</li><li>`FreshFit` and `fit_fresh`; `predict` (heatmaps and per-frame eligible-pixel losses).</li><li>`probe_protocol`.</li></ul> |
| `src/dinoexplora_pilot/detection.py` (new) | Scoring. Port of 17_DINOexplora `detection.py` (SHA-256 `8fe4bda6…`). <ul><li>Unchanged: `decode_centers`, the primary matcher and the micro counts.</li><li>New: `candidates` (decode at threshold 0), the ranked-AP matcher, pooled AP with the full PR curve, `score_frame`, `export_tables`, zstd Parquet `write_exports`/`read_exports`, and `metrics_from_tables`, which recomputes every metric from the tables.</li></ul> No torch. |
| `src/dinoexplora_pilot/labels.py` | `LabelCache.open(..., read_only=True)` opens the A7 cache with SQLite `mode=ro`, for consumers of verified labels. |
| `src/dinoexplora_pilot/stage06.py` (new) | The check: <ul><li>inputs and targets;</li><li>extraction;</li><li>S6-01 `detector_checks`; S6-02 `fixture_checks`; S6-03 `precision_check`, `fit_checks`, `evaluate`, `export_checks`;</li><li>strata, threshold sweep, family bootstrap;</li><li>22 figures, budget measurements, heads, flags, the S6 rows and `run_verify`.</li></ul> |
| `__main__.py` | New action `verify_detector` (CLI equivalent of the notebook; `--device cpu` gives PENDING rows). |
| `configs/pilot.yaml` | New section `detector`: <ul><li>pinned input digests;</li><li>AdamW, decode/match settings, I_G quantiles;</li><li>bootstrap (2,000 draws, seed 0) and the Parquet row-group bound;</li><li>`check`: threshold sweep, flags, tolerances (`loss_rel` 1e-5, `adamw_abs` 1e-7) and 64 precision frames.</li></ul> `budget.assumptions` is unchanged until the GPU measurements exist. |
| `tests/test_probe.py`, `tests/test_detection.py` (new) | 18 CPU tests: <ul><li>parameter count, placement and pixel-shuffle map;</li><li>canonical head reproducible;</li><li>masked BCE vs float64, ignored pixels inert, refusals;</li><li>keyed order and tail; isolated fits and the AdamW first step; scopes restored;</li><li>the five decoder fixtures; both matchers; ranked AP;</li><li>Parquet round trip, and all S6-02 fixtures.</li></ul> Synthetic features only. |
| `notebooks/stage06_detector_scoring_check.ipynb` (new) | The GPU check notebook (kernel `dinoexplora-newdataset`), a thin step-by-step caller of `stage06`. |
| `slurm/stage06_detector_scoring.sbatch` (new) | Account `m5483_g`, shared QOS, 1 GPU, 32 CPUs, 45 min; log `reports/stage_06/%x_%j.out`. <ul><li>Executes the notebook in place.</li><li>Copies tables, JSON, exports, fixtures, heads, figures, `stage_06.json` and the executed notebook into `reports/stage_06/job_<jobid>/`.</li><li>Refuses to seal the snapshot if any copied file predates the job, then writes `SHA256SUMS` and makes it read-only.</li></ul> |
| `reports/stage_06/` | Created empty, so that the job's log path exists. |

**Design**

- **Inputs, train and validation only.**
  - Pinned by SHA-256: `frames.parquet` and `target_weight.json` (Stage 3 job 62515410); `panels.csv`, `plan.json` and `frames.csv` (Stage 1).
  - The probe frames must be exactly the Stage 1 train/validation frame IDs. Only the `frame_id` and `split` columns of `frames.csv` are read; `sealed/` is never opened.
  - Every A7 record is read from the read-only cache and must equal its Stage 3 label and plane digests.
  - The train-only weight is re-derived from the same records with `measure_training_mass` and must equal the saved one field by field (pos_weight 25.785448578526985).
- **Targets.** `probe_targets.supervision`: Gaussians σ = 1 px, support 3σ; eligible = geometric mask at α_eff minus the ignore mask. Each frame's eligible count must equal Stage 3's.
- **Features.** Final-block patch tokens after the final norm (`get_intermediate_layers(n=1, reshape=True, norm=True)`) → `[B, 384, 16, 16]`. They are extracted once per split in sorted frame order, in batches of 64, under the feature scope, and reused by all epochs and by scoring.
- **Fit.**
  - Each fresh fit deep-copies the canonical head and gets its own AdamW (lr 1e-3, betas 0.9/0.999, eps 1e-8, weight decay 0, constant LR).
  - Loss: masked `BCEWithLogits(pos_weight)` summed over eligible pixels / eligible pixels of the batch.
  - 5 epochs × (24 × 64 + 39) = 125 updates. Epoch order: stream `order`, seed 29, key (`probe-fit`, epoch), over the sorted training IDs.
- **Probe protocol.** `probe_protocol.json` and its SHA-256 are written before any validation frame is scored. It holds:
  - backbone identity, features, extraction backend/precision/flags, preprocessing;
  - head and canonical digest, optimizer, budget and per-epoch order digests;
  - loss, target, training weight, scoring and AP rules, I_G edges, input digests.

  The encoder is recorded beside the protocol (in `stage_06.json` `baseline`), not in it, so each Stage 7 arm can match the same protocol.
- **Scoring.**
  - Decoding at threshold 0 keeps every eligible post-NMS maximum; the primary predictions are its prefix with score ≥ 0.5.
  - Primary matcher (maximum cardinality, then minimum total distance, ≤ 2 px) gives micro P/R/F1.
  - Ranked matcher (greedy nearest unmatched, equal distances to A7 order) gives pooled AP and the full PR curve.
- **Exports.** Six zstd Parquet tables per split, in row groups ≤ 1,000,000, under `exports/run=stage06_baseline/split=<split>/arm=pretrained/milestone=step0/regime=clean/`:
  - `frames`: identity (target, label and plane digests, α_eff, beam radius, strata) plus per-frame counts and eligible-pixel loss;
  - `candidates`, `references`, `matches`, `ap_events`;
  - `pr_curve` (full resolution).

  The metrics are recomputed from the read-back files and must equal the in-memory ones.
- **Strata and diagnostics.** α, depth band, and four I_G bins with edges at the training quartiles (10.503, 27.652, 73.975). Depth curves carry 95% bands from 2,000 whole-family bootstrap resamples. A threshold sweep (0.1–0.9) is the operating-point diagnostic.
- **Flags for Iman** (they decide no row): validation F1@0.5 < 0.5, or a gain > 0.05 F1 at another threshold.
- **Figures.**
  - 18 panels `{split}_pretrained_step0_<frame_id>_panel` (Stage 1 seeded list, 4 registered columns, row label `pretrained · SSL step 0` with TP/FP/FN).
  - 4 aggregates: `trainval_pretrained_step0_{detection_by_depth, weak_peaks_localization, counts_ranking}_aggregate`, `train_pretrained_step0_head_fit_aggregate`.

  Each has a source CSV. The PR-curve CSV is a labelled sample; the full curve is in Parquet.

**Agent dry run** (development only: CPU FP32, login09, scratchpad; not evidence)

- **Tests.** The 18 new tests pass. The full CPU suite passes 113/113, with the GPU test deselected.
- **`run_verify(device="cpu")`.** 254 s, peak RSS 4.6 GB. Every sub-check passed; the rows are `PENDING` by design off CUDA.
  - S6-01: 12/12, and fit update 0 = isolated head A. Masked loss vs float64: 6.0e-8 relative.
  - S6-02: 13/13.
  - S6-03: precision 3/3 (patch grid = `x_norm_patchtokens` exactly), fit 4/4, exports 6/6, panels 18/18 counts match.
- **Notebook.** A scratch copy (`DEVICE = "cpu"`, scratch `REPORTS`) ran end to end with nbconvert: 11 code cells, no errors, 308 s inside the notebook (11 min including kernel start-up and imports on login09). Compared with the separate `run_verify` process, every export, head, figure and metric is byte-identical, and so is the protocol SHA-256 (`f66a2bd7…`). Only paths, timings and the protocol's `fixed_utc` differ.
- **Baseline preview** (CPU FP32, for orientation only):

  | Split | F1@0.5 | P | R | AP | Median error (px) | Loss | Predictions / references per frame |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | train | 0.180 | 0.109 | 0.514 | 0.099 | 1.08 | 1.244 | 1,730 / 366 |
  | validation | 0.162 | 0.102 | 0.401 | 0.065 | 1.27 | 1.519 | 1,906 / 483 |

  - The weak-detection flag fires.
  - The best sweep F1 is at threshold 0.6: train 0.208, validation 0.168. Both gains are below 0.05, so no operating-point flag.
  - The training loss falls only from 1.32 to 1.25 over 125 updates, and the heatmaps stay near 0.5 almost everywhere. That is where an uninformative head sits under the balanced positive weight, so the 0.5 threshold keeps about 1,700 NMS-separated maxima per frame.
  - With that density, part of the recall within 2 px is geometric and not detection skill.
  - The curves are flat across depth and α.
- **Budget, CPU values for orientation** (the GPU job measures the real ones):
  - candidates per training frame: 2,370 (assumed 1,000); references: 366 (assumed 443);
  - zstd bytes per row: candidates 6.3, references 16.2, matches 9.4, AP events 5.5, PR curve 14.1 (assumed 17 / 35 / 9 / 7 / 12);
  - CPU scoring 0.016 s per frame (assumed 0.05);
  - train + validation exports: 131 MB.

**Command for Iman.** Close the notebook in VS Code, then submit the batch job. Do not re-run or save the notebook in VS Code afterwards; the job executes it.

```bash
cd /pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
sbatch slurm/stage06_detector_scoring.sbatch
```

The job log ends with `S6-01,PASS`, `S6-02,PASS` and `S6-03,PASS`.

**Files to return:**

- `reports/stage_06/job_<jobid>/`, written by the job: the executed notebook, the 15 tables, `checks.csv`, `probe_protocol.json`, `exports/`, `fixtures/`, `heads/`, `figures/`, `stage_06.json`, `SHA256SUMS`.
- `reports/stage_06/stage06-detector-scoring_<jobid>.out`.

**Departures** (also in `reports/stage_06.json`):

1. The canonical head is drawn on the CPU from `torch.manual_seed` of SHA-256(`pilot-probe-head-init-v1:<probe_seed>`) in a forked RNG. 17_DINOexplora seeded it with `probe_seed` itself.
2. Each epoch's order is a keyed permutation of the sorted training IDs (`stream_rng("order", 29, 0, "probe-fit", epoch)`), identical for every fresh fit. 17_DINOexplora used `SeedSequence([order_seed, phase, epoch])`.
3. Frozen features are extracted once per encoder in a fixed layout and reused by all epochs and by scoring. The frozen encoder is deterministic in eval mode, so this equals re-extraction under the same layout.
4. Constant LR without a scheduler object. The head runs in IEEE FP32 with autocast off and deterministic cuDNN.
5. One decode at threshold 0 exports every candidate. The primary predictions are its prefix with score ≥ 0.5, because greedy NMS visits them first and lower scores cannot suppress them.
6. Weak-peak strata: four I_G bins at the 25/50/75% quantiles of all accepted training centers, fixed in the protocol.
7. Stage 6 panels have the single `pretrained` row; Stage 7 adds arm rows with the same function.
8. The A7 cache is opened read-only, and every record must equal the verified Stage 3 digest.

**Points for verification:**

- **GPU-only behaviour.** Three checks have only been exercised on the CPU:
  - head B equal to head A, and fit update 0 equal to head A, which rely on deterministic cuDNN for the head;
  - the AdamW first-step tolerance (1e-7);
  - the patch-token equality (1e-5 relative; exactly 0 on the CPU).

  The TF32-vs-IEEE feature change is informational. On the CPU both are IEEE (0); one Poisson count at the p50 dose changes features by 0.13 relative.
- **`budget.assumptions`.** At verification, the agent replaces `feature_seconds_per_frame`, `head_seconds_per_update`, `scoring_seconds_per_frame`, `candidates_per_frame`, `references_per_frame` and `bytes_per_row` with the job's `budget_measurements.csv`, and recomputes the Stage 1 cost and export estimates from them.
- **Weak detection.** Expect the flag. Whether to change the probe before the SSL runs is Iman's decision; the prescribed recipe is implemented unchanged.

**Next action.** Iman submits the batch job above. The agent then verifies S6-01..S6-03 from `reports/stage_06/job_<jobid>/` with independent code, freezes a verified copy, and updates `budget.assumptions`. If all three pass, Stage 7 is the next ready stage.

## Stage 5 check IDs

| ID | Status | Evidence (written by the notebook) |
| --- | --- | --- |
| S5-01 | PASS (verified). <ul><li>Features: 60/60 blocks bitwise equal to the original on 16 real frames, for student (train and eval), teacher, reloaded student and reloaded teacher.</li><li>5/5 encoders have RoPE augmentation None, dropout and drop-path 0, and identical grids.</li><li>Trainable set: 114 tensors = rule set (backbone 2,335,488 values, head 22,352,128), with 113 frozen; optimizer membership is exact.</li><li>Checkpoint: 188/188 tensors equal.</li><li>LoRA: B = 0 and delta 0.</li></ul> | `reports/stage_05/verified_job62560639/{determinism, step0_features, parameters, parameter_summary, optimizer_groups, lora_init}.csv` |
| S5-02 | PASS (verified). 17/17 terms at step 0 (32 examples) and at step 49 (7 examples), with GPU features: <ul><li>Sinkhorn: max abs 6.1e-11; row sums within 1.3e-7;</li><li>pair cross-entropies and KoLeo: ≤ 1.3e-7 relative;</li><li>DINOv3 global/local terms, DINO and total: ≤ 5.8e-7;</li><li>KoLeo neighbors identical;</li><li>the 8-pair diagonal contrast differs by 3.3e-4 to 4.6e-4.</li></ul> | `reports/stage_05/verified_job62560639/{loss_terms, loss_pairs, check_inputs}.csv`, `figures/train_physical_fixed_seed0_step0-49_loss_terms` |
| S5-03 | PASS (verified). Permitted update 30 (LR 1.767e-4, m 0.99405, teacher temperature 0.05216), 13/13: <ul><li>113 frozen tensors bit-identical; 23 zero-gradient tensors unchanged; 91 changed;</li><li>teacher equals the EMA of the post-step student within FP32 rounding on 114/114 tensors (max 8.6e-7); the pre-step EMA leaves that bound on 91/91;</li><li>targets equal the pre-step teacher's exactly (0; the post-step teacher's differ by 7.2e-6);</li><li>K slice bit-identical.</li></ul> Skipped update (NaN), 6/6: clock 31 → 31, with student, teacher and AdamW state unchanged. Schedules 8/8, bitwise equal to DINOv3's `CosineScheduler`. | `reports/stage_05/verified_job62560639/{update_checks, update_tensors, skipped_checks, update_metrics, schedule_checks}.csv`, `ssl_schedules.parquet`, `figures/train_physical_fixed_seed0_update30_parameter_update`, `figures/train_paired_seed0_ssl_schedules_aggregate` |
| Preflight (informational) | Recorded on nid001600 (A100-SXM4-40GB): <ul><li>0.316 s per BF16 update (mean of 4 timed);</li><li>data per batch in one process: 1.09 s warm, 3.24 s cold;</li><li>peak GPU memory: 7.06 GB allocated, 8.04 GB reserved, of 42.4 GB.</li></ul> The pins are under "Verification" below. | `reports/stage_05/verified_job62560639/preflight.csv`, `stage_05.json` (`preflight`) |

**Verification (2026-12-03).** The evidence is sbatch job 62560639 on nid001600 (A100-SXM4-40GB), 16:52:58–16:58:31 PST, state COMPLETED 0:0.

- **Run.** nbconvert executed the notebook: 7 code cells, 0 errors, cells 00:54:15–00:58:03 UTC.
- **Snapshot.** The batch script copied the evidence to the read-only `reports/stage_05/job_62560639/`, where 25/25 files pass `sha256sum -c`. The live `reports/stage_05/` files and the notebook are byte-identical to it, so no later run overwrote them.
- **Frozen copy.** `reports/stage_05/verified_job62560639/` holds the job's files with their `job_SHA256SUMS`, the job log, and `independent_check/`. That folder contains the script, its log and outputs, and the agent's CPU FP32 run of the production code, used as a reference. A new `SHA256SUMS` covers all 60 files.

The independent check, `independent_check/verify_stage05.py` (CPU, 19 min), passes **25/25**. It imports nothing from `backbone`, `lora`, `ssl` or `stage05`; it uses only `config.load_config`, the Stage 4-verified `views` (to regenerate batches), the vendored DINOv3 and torch. Its GPU criteria compare each GPU deviation with a CPU BF16 measurement of the same quantity. They were fixed on login09 run 1, before job 62560639 ran.

- **Provenance (4/4).**
  - The SHA-256 of `backbone`, `lora`, `ssl`, `stage05` and `views` at run time equal the current files.
  - `fingerprint.model` equals the current config.
  - Host and GPU are read from the saved outputs.
  - `checks.csv` = `stage_05.json` = the notebook output.
- **S5-01 (9/9).**
  - Checkpoint SHA-256, and 12 all-zero qkv bias masks.
  - Trainable set: re-derived by rule from the hub's parameter names (114 trainable, 113 frozen), with value counts from shapes.
  - Optimizer groups, and 188 checkpoint tensors.
  - Features: 60/60 bitwise equal.
  - RoPE: None. The controls (hub default `rescale_coords` = 2, and an augmented copy) differ.
  - LoRA A statistics reproduced from the seeded initialization scheme (max 1.2e-7).
- **S5-02 (4/4).**
  - Batches 0 and 49 were regenerated with `QuartetSampler`. 156/156 realized tensors hash to the saved SHA-256.
  - The check's own float64 Sinkhorn, cross-entropies and KoLeo vs the production code in CPU FP32: ≤ 4.8e-6 relative for CE/DINO/total, ≤ 3.5e-6 for KoLeo.
  - GPU BF16 values vs float64 (max 9.8e-5 for CE/DINO/total, 1.0e-2 for KoLeo) are within 3× the deviation of a CPU BF16-autocast forward on the same inputs (1.3e-4 and 6.5e-3).
  - Saved table: 34/34 rows pass.
- **S5-03 (8/8).**
  - Schedules from the formulas equal DINOv3's `CosineScheduler` (max |d| 0).
  - Saved update tables: groups of 113/23/91 tensors; 13/13 permitted and 6/6 skipped.
  - The check's own replay of update 30 (its own LoRA class, torch AdamW, per-module clipping and EMA) leaves 23 tensors unchanged and changes 91.
  - CPU FP32 production vs a float64 replay: the gradient deviation is 3.1e-4 of the module norm, and the step deviation is 0.018 of Adam's largest step. An independent FP32 replay deviates by the same amount (3.3e-4 and 0.021).
  - The GPU BF16 update vs the FP32 replay (0.024 and 0.10) is within 3× a CPU BF16 replay (0.016 and 0.14).
  - Update metrics: the CPU FP32 values agree within 3.8e-6. The GPU values are within max(3× CPU BF16, 2·2⁻⁸); the largest is the backbone gradient norm at 6.3e-3.
- **Figures.** All 3 PNGs were reviewed with their CSVs.

**Pinned SSL run settings** (`configs/pilot.yaml` `budget.ssl_run`, with the existing `budget.ssl` and `model.optim.precision`), from the nid001600 preflight:

| Setting | Pin | Basis |
| --- | --- | --- |
| Backend | CUDA, 1 GPU (A100-SXM4-40GB, shared QOS) | The preflight node |
| Precision | BF16 autocast for forward passes. FP32 master weights; Sinkhorn targets and losses in FP32 with IEEE matmuls. | `model.optim.precision: bf16` |
| Microbatch × accumulation | 32 × 1 (effective batch 32) | 7.06 GB peak allocated, 8.04 GB reserved, of 42.4 GB |
| Loader workers | 8 | 0.316 s per update. One loader process takes 1.09 s per batch warm and 3.24 s cold, so 4 workers keep up warm and 11 cold. Each worker caches up to 2.06 GB of stacks (16.5 GB for 8). |

The measured 0.316 s per update (0.00986 s per example) agrees with the planning assumption `ssl_seconds_per_example` = 0.00978 within 1%. That is 2.6 min of updates for each 500-update run.

**Observations to carry forward:**

- **BF16 gradient noise.** Two block-0 tensors have small, cancellation-dominated gradients:

  | Tensor | float64 gradient norm | GPU inflation | CPU BF16 inflation |
  | --- | --- | --- | --- |
  | `norm1.bias` | 1.4e-3 | 10.4× | 5.4× |
  | LoRA `B_q` | 1.5e-5 | 8.4× | 4.9× |

  Every other tensor stays within 1.8×. Adam normalizes step size, so these tensors take noise-driven steps of normal size. BF16 is the prescribed recipe and is kept. If block-0 LayerNorm or LoRA drift in Stage 7 looks like noise, this is the first suspect. Table: `independent_check/outputs/observation_bf16_gradient_noise.csv`.
- **Backward not bitwise reproducible on the GPU.** In the two login09 runs, the forward pass and every table except the update tables were byte-identical. The backbone gradient norm differed by 2e-4 relative. Reruns of training will therefore diverge slightly, and arms are compared across seeds, not by bit equality.
- **Initial state.** The teacher is nearly uniform: entropy 10.88 nats, against ln 65,536 = 11.09. Its argmax lands on 61 distinct prototypes for 32 examples. The loss is 11.25 ≈ DINO 11.08 + 0.1 (R0 + R1). Stage 7's diagnostics (teacher entropy, prototypes used) start from these values.
- **Earlier runs.** All passed: `salloc` on nid200401, login09 twice, and job 62558736. Their files were overwritten, except the 62558736 log and the agent's copy of login09 run 1. That copy also passes 25/25 under the final criteria: its run gave 24/25, and the update-metrics check was re-evaluated from its saved output after the BF16 floor was added.

**Next action.** Stage 5 is verified. In a new session, implement Stage 6: one-layer detector, scoring and baseline, with `notebooks/stage06_detector_scoring_check.ipynb` (GPU).

## Stage 5: implementation session (2026-12-03)

**Files added or changed**

| File | What it holds |
| --- | --- |
| `src/dinoexplora_pilot/backbone.py` | Adds `build_backbone`, which wraps the unchanged Stage 0 `load_pretrained`. The hub sets `rescale_coords = 2`; `build_backbone` sets RoPE `rescale_coords`, `shift_coords` and `jitter_coords` to None on construction and again through a `load_state_dict` post-hook after every load, and refuses any nonzero dropout or drop-path. Also adds `fix_rope` and `stochastic_settings`. |
| `src/dinoexplora_pilot/lora.py` (new) | `LoRAQKV`: rank-32 LoRA on the Q and V rows of DINOv3's fused `LinearKMaskedBias`. It adopts that layer's weight, bias and bias mask, computes K by exactly the pretrained operation, draws A Kaiming-uniform (a = √5) on the CPU, sets B = 0 and refuses double wrapping. `apply_explora` applies the whole scheme. Ported from 17_DINOexplora `lora.py` (SHA-256 `17d84a71…`). |
| `src/dinoexplora_pilot/ssl.py` (new) | Everything needed for one SSL update: <ul><li>the DINO head;</li><li>teacher targets (DINOv3 FP32 three-iteration Sinkhorn–Knopp);</li><li>the six-pair DINO + KoLeo combination;</li><li>`SSLModel` (student, deep-copied teacher in eval mode, EMA);</li><li>seeded `build_ssl_model`;</li><li>AdamW with a separate prototype group;</li><li>the schedules;</li><li>the KoLeo pool guard and per-update diagnostics;</li><li>`SSLTrainer`: boundary check, one update, per-module clipping, skip on any non-finite value.</li></ul> |
| `src/dinoexplora_pilot/stage05.py` (new) | The check: <ul><li>S5-01: RoPE/determinism table, per-block feature equality, the parameter, optimizer and LoRA tables, and the reloaded copy;</li><li>S5-02: explicit float64 Sinkhorn, cross-entropy and KoLeo;</li><li>S5-03: permitted and skipped updates, and schedules against DINOv3's `CosineScheduler`;</li><li>the preflight, 3 figures, the S5 rows and `run_verify`.</li></ul> |
| `__main__.py` | New action `verify_model` (the CLI equivalent of the notebook; `--device cpu` gives PENDING rows). |
| `configs/pilot.yaml` | New section `model`: `adapter`, `head`, `ssl` and `optim` (the Stage 5 recipe), plus `check` (arm `physical_fixed`, batches 0 and 49, 4 feature examples, update index 30, 5 preflight updates, tolerances `loss_rel` 1e-5, `einsum_rel` 5e-5, `sinkhorn_abs` 1e-6). |
| `tests/test_lora.py`, `tests/test_ssl.py` | 9 CPU tests: <ul><li>LoRA at B = 0 is bitwise the pretrained layer, and K stays fixed when B ≠ 0;</li><li>the trainable set (2,335,488 backbone values) is exact;</li><li>RoPE stays off after a reload;</li><li>Sinkhorn and the six-pair + KoLeo total match float64, with the 2:4 weighting and diagonal exclusion discriminated;</li><li>schedules equal DINOv3's;</li><li>BF16 is refused off CUDA and the TF32 flags are restored;</li><li>a single-example KoLeo pool is refused;</li><li>initial student/teacher equal the original, and optimizer membership is exact;</li><li>a permitted update and a skipped update on toy batches.</li></ul> Model tests use a **reduced-head fixture** (64 prototypes, labeled as such), never used by the notebook. |
| `notebooks/stage05_explora_model_check.ipynb` | The GPU check notebook (kernelspec `dinoexplora-newdataset`), a thin caller of `stage05`. |
| `slurm/stage05_model_check.sbatch` | Batch alternative: account `m5483_g`, shared QOS, 1 GPU, 32 CPUs, 45 min, log to `reports/stage_05/`. |

**Design**

- **Backbone and original.** The checkpoint is strict-loaded, with every tensor first set to NaN and finite afterwards. The original is a separate `build_backbone` instance, frozen and in eval mode, and its state digest is checked unchanged after the update.
- **Trainable set (114 tensors).**
  - Backbone, 2,335,488 values:
    - LoRA A/B on Q and V of blocks 0–10: 540,672;
    - LayerNorms of blocks 0–10: 16,896;
    - block 11: 1,775,232;
    - final norm: 768;
    - CLS + 4 storage tokens: 1,920.
  - Head, 22,352,128 values: MLP 5,509,376; prototypes v 16,777,216 + g 65,536.
  - Frozen (113 tensors, 19.8 M values): patch embedding, mask token, and qkv/proj/MLP/LayerScale of blocks 0–10.
  - The checkpoint's qkv `bias_mask` is all zero in every block. Block 11's qkv bias is therefore trainable but gets an exactly zero gradient, and is reported as its own group.
- **Head.** DINOv3 `DINOHead` 384 → 2048 → 2048 → 256 (L2-normalized bottleneck), with `init_weights`. The prototype layer is weight-normalized, with g starting at 1, as in ExPLoRA's head (17_DINOexplora `build_head`).
- **Initial model.** LoRA A and the head are drawn on the CPU under `fork_rng`, seeded by SHA-256(`pilot-ssl-init-v1:<seed>`). One seed therefore gives the same initial model on every device and in every arm.
- **Teacher.** A deep copy of student backbone and head, `requires_grad` off. It stays in eval mode under `model.train()`, and its targets come under `no_grad`. After each successful update, `T ← mT + (1 − m)S` runs from the post-step student over the trainable counterparts only. Frozen tensors are equal in both models and stay bit-identical.
- **Objective.** Teacher slots 0–1 and student slots 0–3 come from one realized tensor via `encoder_inputs`.
  - DINOv3 `DINOLoss` gives the global term (`ignore_diagonal`, pairs (0,1), (1,0)) and the local term (4 pairs), weighted 2/6 and 4/6. That equals the six-pair mean.
  - KoLeo is DINOv3 `KoLeoLoss` on each global slot's pre-head student CLS batch. The total is DINO + 0.1 (R0 + R1).
  - A per-pair cross-entropy diagnostic is logged.
- **Optimizer and schedules.** AdamW with β 0.9/0.999, weight decay 0, and two groups (student; `dino_head.last_layer` for the freeze). The gradient norm is clipped at 3 for the backbone and for the head separately. Peak LR is 1e-3·√(32/1024) = 1.7678e-4. For S = 500 updates:
  - LR warm-up `round(0.05 S)` = 25 updates (LR 0 at update 0, as DINOv3's `linspace`), then cosine decay to 1e-6;
  - prototype freeze `round(0.015 S)` = 8 updates;
  - teacher temperature 0.04 → 0.07 over `round(0.15 S)` = 75 updates;
  - EMA momentum cosine 0.994 → 1.

  The arrays are bitwise equal to DINOv3's `CosineScheduler` and are archived in `ssl_schedules.parquet`.
- **Precision.** Encoder and head forward passes run under CUDA BF16 autocast, with FP32 master weights. Sinkhorn–Knopp, the cross-entropies and KoLeo run in FP32 with IEEE matmuls; TF32 is set through torch 2.14's `fp32_precision` API and restored. The checks' feature comparisons are FP32 with TF32 off.
- **Skipped update.** Any non-finite loss, term, gradient norm or diagnostic (one host sync per update) clears the gradients and returns `applied = False`. There is then no optimizer step, no EMA and no clock advance; schedules are indexed by successful updates.
- **KoLeo pools.** The trainer requires ≥ 2 distinct logical examples in each global slot and names the logical ID otherwise. The epoch tail (step 49) has 7.

**Agent dry run** (development only, CPU FP32, login node, scratchpad; not evidence). `run_verify(device="cpu")` ran twice (142 s, peak RSS 14 GB). All sub-checks passed, and the rows are `PENDING` by design off CUDA. The full CPU suite passes 95/95 (the GPU test is deselected).

| Check | Result |
| --- | --- |
| S5-01 | <ul><li>Encoders: 5/5 with RoPE None, identical train/eval/repeated grids, dropout and drop-path 0. Controls: the hub default `rescale_coords` = 2, and an augmented copy gives different repeated grids.</li><li>Features: 60/60 blocks bitwise equal for student (train and eval), teacher, reloaded student and reloaded teacher vs the original (16 real frames).</li><li>Trainable set: 114 tensors = rule set, and optimizer membership is exact.</li><li>Checkpoint: 188/188 tensors equal in student and teacher.</li><li>LoRA: B = 0 and delta 0 in 11 blocks.</li><li>Reload: state bit-identical.</li></ul> |
| S5-02 | 17/17 terms per batch, at step 0 (32 examples) and step 49 (7 examples): <ul><li>Sinkhorn max abs 6e-11, row sums 1.2e-7;</li><li>pair cross-entropies and KoLeo ≤ 1.0e-7 relative;</li><li>DINOv3 global, local, DINO and total terms ≤ 4.8e-6 (FP32 einsum over B × 65,536 products);</li><li>neighbors identical;</li><li>the 8-pair contrast with the diagonal differs by 3.1e-4 to 4.5e-4.</li></ul> |
| S5-03 permitted (update 30, LR 1.767e-4, m 0.99405, teacher temperature 0.05216) | 13/13. <ul><li>113 frozen tensors: no gradient, bit-identical to the checkpoint.</li><li>23 zero-gradient tensors (22 LoRA A, block-11 qkv bias): unchanged.</li><li>91 other trainable tensors: changed in student and teacher.</li><li>EMA of the post-step student: within FP32 rounding on 114/114 tensors (max 8.6e-7). The pre-step EMA leaves the bound on 91/91 changed tensors.</li><li>Targets: equal to the saved pre-step teacher's (0); the post-step teacher's differ by 2.4e-6.</li><li>K slice: bit-identical, while Q and V change.</li><li>AdamW: 114 states.</li></ul> |
| S5-03 skipped (NaN in the head output) | 6/6: student, teacher and AdamW state bit-identical, clock 31 → 31, gradients cleared. |
| Schedules | 8/8, including bitwise equality with DINOv3's `CosineScheduler`. |
| Preflight (CPU, informational) | 13.7 s per FP32 update. Data takes 2.8 s cold and 0.97 s warm per batch in one process. |

A scratch copy of the notebook (with `DEVICE = "cpu"` and a scratch `REPORTS`) was run end to end with nbconvert: 7 code cells, no errors, 137 s. Its 15 data tables and the schedule parquet are byte-identical to the separate `run_verify` process, except `preflight.csv` (timings) and `checks.csv` (paths).

Calibration changes made from the dry run:

- **Separate einsum tolerance.** DINOv3's einsum terms get their own tolerance, `einsum_rel` = 5e-5: about 10× the CPU deviation and about 6× below the diagonal contrast.
- **Element-wise EMA timing check.** It used to compare maximum errors, where the smallest margin was 2.2×. It now requires every changed tensor to have elements outside the rounding bound under the pre-step EMA.

A 2:4 weighting error would be only about 2.6e-5 here; the unit test with random logits checks the weighting instead.

**Runs so far (2026-12-03).** All three rows passed in each of the following runs:

- `salloc` + nbconvert on nid200401;
- VS Code on login09, twice (A100-PCIE-40GB);
- sbatch job 62558736 on nid001361 (A100-SXM4-40GB).

Both compute-node runs were overwritten by the later VS Code runs on login09, which rewrite `reports/stage_05/` and the notebook. Only the job log `reports/stage_05/stage05-model-check_62558736.out` survives. The agent keeps a copy of the first login09 run's files for verification. The preflight needs a compute node, so the batch script now also copies each job's evidence to a read-only `reports/stage_05/job_<jobid>/` with `SHA256SUMS`.

**Command for Iman.** Run it as a batch job only, with the notebook closed in VS Code. Do not run or save it in VS Code afterwards; the job executes it.

```bash
cd /pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
sbatch slurm/stage05_model_check.sbatch
```

The job log ends with `S5-01,PASS`, `S5-02,PASS` and `S5-03,PASS`.

**Files to return:**

- `reports/stage_05/job_<jobid>/` (written by the job: the executed notebook, all tables, the schedule parquet, figures, `checks.csv`, `stage_05.json`, `SHA256SUMS`) and `reports/stage_05/stage05-model-check_<jobid>.out`
- the same files are also written to their usual places, where a later interactive run can overwrite them:
  - `reports/stage_05/{check_inputs, determinism, step0_features, parameters, parameter_summary, optimizer_groups, lora_init, loss_terms, loss_pairs, update_tensors, update_checks, skipped_checks, update_metrics, schedule_checks, preflight}.csv`
  - `reports/stage_05/ssl_schedules.parquet`
  - `reports/stage_05/figures/{train_paired_seed0_ssl_schedules_aggregate, train_physical_fixed_seed0_step0-49_loss_terms, train_physical_fixed_seed0_update30_parameter_update}.{png,csv}`
  - `reports/stage_05/checks.csv` and `reports/stage_05.json`

**Departures** (also in `reports/stage_05.json`):

1. The prototype layer is weight-normalized (ExPLoRA/DINOv2 head, g trainable from 1). DINOv3's own head has a plain last layer.
2. The EMA covers the student's trainable tensors only. Frozen tensors are equal in both models and stay bit-identical, instead of being averaged with themselves.
3. The initial model is drawn on the CPU from a forked RNG keyed by the SSL seed, so it is identical across devices and arms.
4. One update uses one microbatch (effective batch 32, accumulation 1). Each Sinkhorn–Knopp and KoLeo pool is the update's batch, including 7-example epoch tails. The trainer refuses other budgets and single-example pools.
5. Schedule lengths use Python `round` of the horizon fractions (25 / 8 / 75 for S = 500), and the first update's LR is 0, as DINOv3's `CosineScheduler`.
6. A skipped update clears gradients and advances nothing. Which batch the next attempt uses is a Stage 7 decision.
7. Forward passes use BF16 autocast; targets and losses are FP32 with TF32 off.

**Points for verification:**

- **No GPU numbers yet.** `einsum_rel` and the "targets from the pre-step teacher" tolerance (1e-6, absolute on targets) were calibrated on the CPU. The GPU run checks them under BF16 autocast. The pre-step recomputation is expected to be bitwise, as it was on the CPU.
- **LoRA A in the teacher.** The teacher's LoRA A tensors change by FP32 rounding (≈ 3e-8 relative) although the student's do not. `m·x + (1 − m)·x` is not exactly `x` in FP32, the same as in DINOv3's EMA, and it lies within the rounding bound.
- **Preflight pins.** The agent pins backend, precision, microbatch, accumulation and loader workers from the GPU preflight. Each loader worker holds its own stack cache (Stage 4: 2.06 GB for all training stacks).

**Next action.** Iman runs and saves the notebook on one GPU. The agent then verifies S5-01..S5-03 from the saved evidence with independent code and pins the SSL run settings. If all three pass, Stage 6 (one-layer detector, scoring and baseline) is the next ready stage.

## Stage 4 check IDs

| ID | Status | Evidence (written by the notebook) |
| --- | --- | --- |
| S4-01 | PASS (verified). Toy: 96/96 inputs routed, and both arms pass. Real quartet: 16/16 routed, replay 16/16, fresh on revisit 8/8. Real replay: 9/9 batches (in process, fresh sampler, 2 DataLoader workers). Schedule 7/7. Boundary faults caught 8/8; invalid inputs rejected 13/13, each with its ID. | `reports/stage_04/verified_login16_20261203T211842Z/{toy_routing, toy_summary, boundary_faults, invalid_inputs, quartet_views, replay, dose_summary}.csv`, `figures/toy_paired_seed0_routing_contact`, `figures/train_paired_seed0_<uuid>_a2_d260_contact` |
| S4-02 | PASS (verified). Dose metrics 8/8 (p10/p50/p90 within 4 SE, KS 0.0025 < 0.0078). Count moments 44/44 bins. Total z mean +0.045, SD 1.009 over 1,323 views. Probe sums equal the manifest in 15/15 α × role groups. Retrieval recorded for 1,134/1,134 queries: hit rate 1.00 everywhere; p10 rival/own 1.72/1.72/1.92 (physical) vs 2.89/3.02/2.91 (Poisson-only). | `reports/stage_04/verified_login16_20261203T211842Z/{dose_summary, dose_quantiles, count_moments, count_totals, probe_sums, subset_views, retrieval, input_space_summary}.csv`, `dose_schedule.parquet`, `figures/train_paired_seed0_{dose_aggregate, <uuid>_a2_d260_count_moments, input_space_aggregate}` |

**Verification (2026-12-03).** Iman ran the notebook twice on login16, both times on the project interpreter.

- **First run:** `nbconvert`, 21:08–21:11 UTC (179 s). The second run overwrote its report files.
- **Second run:** VS Code, 21:15–21:18 UTC, 194 s. Its saved outputs and the report files are the evidence.

All 9 code cells executed without errors. The agent re-checked everything on CPU with independent code (`independent_check/verify_stage04.py`, 166 s). It uses hashlib/h5py/numpy/pandas, plus torch only for the float32 model-input arithmetic, and imports nothing from `dinoexplora_pilot`. Every input was re-derived from the specification and the HDF5 bytes, after checking each file's SHA-256 against the manifest.

- **Code identity.** The SHA-256 of `views.py`, `counting.py` and `stage04.py` equal `stage_04.json`. The last source or config edit was at 20:50:37 UTC, before both runs. The clean manifest is the Stage 3 verified one (`0a230f49…`).
- **Schedule.** All 126,000 rows (2 arms × 500 updates × 32 examples × 4 slots) were re-derived from the keyed streams. They equal `dose_schedule.parquet` in every column, with doses bitwise equal. Each key is visited once per epoch, signs are 788/787 per epoch and 5/5 per key, and order, signs and doses are matched across arms.
- **Real quartet.** 16/16 realized tensors were rebuilt bit for bit: SHA-256, dose, sign, view, role, clean plane and exact counted total all match. All 8 slots are fresh at epoch 1, and slot 0 is the same tensor in both arms.
- **Input-space subset.** 1,512 views (1,323 distinct) were rebuilt from 300 stacks. SHA-256, view, role, dose, counted total and probe sum (file = manifest = saved) match on 1,512/1,512. Certificates agree within 1e-9. All 1,134 retrieval distances agree within 1e-12, with the same rival and hit.
- **Count moments.** 44/44 bins (200 realizations × 2 roles) agree within 1e-9, and all lie within 5 SE.
- **Toy routing.** 96/96 toy tensors were rebuilt from the frame of their assigned role (frames re-derived from the toy specification) and hash to the saved tensors. Faults: 6/6 rejected naming the ID, and 2/2 controls accepted. Invalid inputs: 13/13 rejected with the ID as message prefix.
- **Reproducibility.** 24 of the 26 report files (all but two tables, the schedule and all 5 figure PNG/CSV pairs) are byte-identical to the agent's two dry runs. `checks.csv` and `invalid_inputs.csv` differ only in directory paths.
- **Figures.** All 5 PNGs were reviewed with their CSVs.

**Observations to carry forward:**

- **Input space.** Every query finds its own specimen (hit rate 1.00) in every slot, arm, α and depth. Physical views are about 2× farther from slot 0 than Poisson-only views, and the distance grows with depth. So they are larger perturbations that still stay nearest to their own specimen.
- **Certificates** on 1,512 real views: dispersion 0.957–1.042, decoded mean ratio 0.9986–1.0015, max integer residual 9.0e-4, max channel spread 8.2e-8.
- **Stack cache.** The 315 training stacks take 2.06 GB as float32, so the configured 2.5 GB cache per worker holds all of them after the first epoch. Each DataLoader worker keeps its own copy, which matters when choosing the worker count for training.
- **Notebook kernelspec.** As in Stages 2–3, the saved kernelspec reads `python3` (VS Code interpreter selection), although the notebook ran on the project interpreter. The cell execution metadata come from the nbconvert run, and the outputs from the VS Code run.

**Next action.** Stage 4 is verified. In a new session, implement Stage 5: the ExPLoRA student, EMA teacher and SSL loss, with `notebooks/stage05_explora_model_check.ipynb` (GPU).

## Stage 4: implementation session (2026-12-03)

**Files added or changed**

| File | What it holds |
| --- | --- |
| `src/dinoexplora_pilot/views.py` | The online sampler and the trainer boundary, covering: <ul><li>keyed generators (`stream_rng`) and the one model-input transform (`preprocess`: fixed log window, 3 channels, ImageNet mean/std), with its inverse for checks;</li><li>a verified, byte-limited LRU cache of whole clean stacks (`StackCache`);</li><li>`QuartetSampler`: order, signs, slot assignment, doses and realization for `poisson_only`, `physical_fixed` and `physical_pool8`;</li><li>`StepDataset` for a `DataLoader`;</li><li>`verify_batch` and `encoder_inputs`, the trainer boundary that Stage 5 will call.</li></ul> |
| `src/dinoexplora_pilot/stage04.py` | The check: the toy dataset of distinguishable frames, routing, injected faults, invalid inputs, the real quartet, replay, the horizon schedule and dose law, count moments, the input-space comparison, 5 figures, the S4 rows and `run_verify`. |
| `__main__.py` | New action `verify_views` (the CLI equivalent of the notebook). |
| `configs/pilot.yaml` | New section `views`: the verified clean-manifest SHA-256, the dose range [3e6, 3e7], the cache size, and check settings (quartet `f248f1b7` ThB6 2 mrad 260 Å, subset depths 60/260/500 Å, moments, 2 loader workers, toy batch 4). |
| `tests/test_views.py` | 10 CPU tests: keyed streams; the window and ImageNet constants equal `smoke`'s and dinov3's; decoding back to integer counts; order, singleton tail and sign balance; toy routing in both arms; replay across cache and workers; every fault and invalid input named; the LRU bound; `physical_pool8` keyed choice; refusals; count moments passing one draw and failing two. |
| `notebooks/stage04_view_sampler_check.ipynb` | The CPU check notebook (kernelspec `dinoexplora-newdataset`). It is a thin caller of `stage04`. |

**Design**

- **Logical stream.** The 1,575 training keys (21 specimens × 3 α × 25 depths) are permuted per epoch by the keyed `order` stream.
  - Batches are slices of 32, giving 50 updates per epoch; the last batch has 7 keys.
  - A singleton tail would be paired with the epoch's first key as occurrence 1; it does not occur at 1,575/32.
  - The order is identical for every arm at one seed.
- **Slots.**
  - `physical_fixed`: slot 0 is the baseline (field 0); slot 1 is defocus_p_B or defocus_m_C (field 1) by the visit's sign; slot 2 is astig_D (field 2); slot 3 is alpha105_E (field 3).
  - `poisson_only`: four reads of the slot-0 view.
  - `physical_pool8`: needs ≥ 2 candidates per slot and role and both signs on every slot-1 field, and picks one by a keyed draw per visit.
  - Every key's structure is checked when the sampler is built.
- **Signs.** A keyed random half split of the keys is flipped every epoch and occurrence. That gives 788/787 per epoch and exactly 5/5 per key over the 10 epochs.
- **Doses and counts.** One log-uniform dose per slot and visit on [3e6, 3e7] e⁻/frame, and one exact Poisson draw (`counting.count_frame` from Stage 3) at s = D / ΣP of the view's own probe.
  - Both are keyed by (seed, rank, epoch, occurrence, logical ID, slot), not by arm. Doses therefore match across arms, and slot 0 is the same realized tensor in both arms.
  - Batches replay bitwise whatever the batch layout or worker count.
- **Clean reads.** Each stack is read whole from bytes whose SHA-256 equals the manifest, then validated:
  - shape, finite and nonnegative values;
  - probe sum equal to the manifest;
  - `thicknesses[depth_index] == depth_A`;
  - a nonzero plane.

  The manifest itself is accepted only with the configured SHA-256.
- **Trainer boundary.** `encoder_inputs(batch)` returns `x[:2]` (teacher globals) and `x[:4]` (student), views of one tensor. Before that, `verify_batch` checks three things:
  - every realized tensor still has its recorded SHA-256;
  - each view's certificate, decoded from the model input itself, holds within 8 SE: decoded counts / expected, dispersion (≈ 1 for one draw, ≈ 2 for two), integer residual of low counts ≤ 0.01, identical channels and total-count z;
  - each example's slots are the arm's assignment (physical: 4 distinct views, fields, clean planes and tensors in role order; poisson: one view and 4 distinct tensors).

  Failures raise `ViewError` naming the view or logical ID.

**Agent dry run** (development only, CPU, login node, scratchpad, not evidence). `run_verify` took 186 s with a peak RSS of 3.7 GB, and both rows pass. A scratch copy of the notebook also ran end to end: 9 code cells, no errors, 479 s while sharing the CPU with the test suite. Its 14 data tables and the schedule parquet are byte-identical to the `run_verify` run, which was a separate process. The full CPU suite passes 86/86 (the GPU test is deselected).

| Check | Result |
| --- | --- |
| Toy routing (2 arms × 2 epochs, batch 4) | 96/96 views show their assigned role. Every batch passes the boundary, teacher = student globals, every revisit is fresh (tensor and dose), signs alternate, order/signs/doses are matched, and slot 0 is the same across arms. |
| Boundary faults | 8/8. Both controls pass. A second draw after sampling or inside the sampler, a second log window, slots 1–3 routed to the slot-0 frame, four copies of one tensor, and a one-channel input are each rejected with the view or logical ID. For example, the second draw inside the sampler gives dispersion 1.99. |
| Invalid inputs | 13/13 rejected, each naming its ID: NaN or negative `dataMeas`, file bytes ≠ manifest, probe sum ≠ manifest (1 ULP), dark probe, depth axis, detector shape, empty plane, one field in two slots, missing sign, two candidates in `physical_fixed`, dose 0, unknown key. |
| Real quartet (ThB6 2 mrad 260 Å, epochs 0–1) | 16/16 views routed and match independent h5py reads (plane, depth, probe sum). Replay is 16/16, and 8/8 slot tensors are fresh at epoch 1. The epoch-0 sign is defocus_m_C and epoch 1 is defocus_p_B. Total z is within ±1.4. |
| Real replay | 9/9 batches (32 examples) identical in process, with a fresh sampler and cache, and with 2 DataLoader workers. |
| Schedule (10 epochs, 500 updates) | Each key is visited once per epoch. Signs are 788/787 per epoch and 5/5 per key. Slots 0/2/3 hold 1,575 of their role per epoch, and `poisson_only` is baseline only. |
| Dose law (63,000 slot doses) | Log-dose fraction p10/p50/p90 = 0.1014/0.5008/0.9012 (within 4 SE). KS D = 0.0025 (critical 0.0078). Max slot-dose correlation is 0.016 (bound 0.032). 10 distinct doses per key and slot. Identical across arms. |
| Count moments (200 realizations at 9.49e6 e⁻) | 44/44 λ bins (1e-3 to 2e4): mean/λ and variance/λ within 5 SE of 1, with max \|z\| = 2.8. For λ ≥ 1, the mean is within 0.05% and the variance within 0.7%. |
| Total counts and probe sums | 1,323 distinct real views: z mean +0.045, SD 1.009, max 3.18. Probe sums equal the manifest in 15/15 α × role groups; alpha105_E is 1.109–1.117 × baseline. |
| Input space (21 specimens × 3 α × 3 depths) | All 1,134 queries recorded. Hit rate 1.00 in every slot and arm. p10 rival/own is 1.72/1.72/1.92 for physical slots 1/2/3 and 2.89/3.02/2.91 for poisson. Own distance is about 2× larger for physical than for poisson, and the physical own distance grows with depth. No α cell falls below the noise-study criteria. |

**Command for Iman.** On a login node (CPU, about 3–8 min, about 3.7 GB), open `notebooks/stage04_view_sampler_check.ipynb` in VS Code, select the kernel **DINOexploraNewDataset**, run all cells and save. The command-line equivalent (close the notebook in VS Code first):

```bash
cd /pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
/pscratch/sd/i/iman/0_conda/DINOexploraNewDataset/bin/jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=dinoexplora-newdataset --ExecutePreprocessor.timeout=3600 \
    notebooks/stage04_view_sampler_check.ipynb
```

The last cell should print `S4-01 PASS` and `S4-02 PASS`.

**Files to return:**

- the executed and saved `notebooks/stage04_view_sampler_check.ipynb`
- written automatically:
  - `reports/stage_04/{toy_routing, toy_summary, boundary_faults, invalid_inputs, quartet_views, replay, dose_summary, dose_quantiles, count_moments, count_totals, probe_sums, subset_views, retrieval, input_space_summary}.csv`
  - `reports/stage_04/dose_schedule.parquet`
  - `reports/stage_04/figures/{toy_paired_seed0_routing_contact, train_paired_seed0_f248f1b7-8c86-494a-95d6-7f4b0379156a_a2_d260_contact, train_paired_seed0_dose_aggregate, train_paired_seed0_f248f1b7-8c86-494a-95d6-7f4b0379156a_a2_d260_count_moments, train_paired_seed0_input_space_aggregate}.{png,csv}`
  - `reports/stage_04/checks.csv` and `reports/stage_04.json`

**Departures** (also in `reports/stage_04.json`):

1. Counting runs on CPU in the data path with NumPy's exact Poisson sampler (`counting.count_frame`, verified in Stage 3), with one keyed generator per view. 17_DINOexplora's CUDA PTRS sampler is not used.
2. Dose and count keys leave out the arm, so slot 0 of `poisson_only` and `physical_fixed` is the same realized tensor at one seed.
3. The sign schedule is a keyed half split flipped every epoch; `poisson_only` records the same signs.
4. The SSL streams are keyed by the SSL seed. `budget.order_seed` (29) and `probe_seed` (17) stay with the Stage 6 probe.
5. The trainer-boundary instrument (per-view SHA-256, decoded certificate at 8 SE, slot identities) is this project's own; violations raise `ViewError`.
6. Clean stacks are read whole and verified, then kept in a per-process LRU cache bounded by bytes.
7. `physical_pool8` is implemented but tested on toy pools only; no 8-field pool exists.
8. The input-space comparison is RMS fixed-window distance plus slot-0 retrieval across the 21 training specimens. The noise study's criteria are reported, not required.

**Next action.** Iman runs and saves the notebook. The agent then verifies S4-01/S4-02 from the saved evidence with independent code. If both pass, Stage 5 (trainable parameters, SSL loss and EMA) is the next ready stage.

## Stage 3 check IDs

| ID | Status | Evidence |
| --- | --- | --- |
| S3-01 | PASS (verified). Legacy P46204 278/278 and P37236 579/579: ranks exact, 0 ULP. Optics: one target for 354/354 views; labels identical in 54/54 same-α views; at 1.05 α, 0 lost and 0 gained; synthetic annulus 3/3. Recomputation: 200/200 planes, 0 count changes. | `verified_login16_20261203T164059Z/{legacy_fixtures, optics, optics_changes, synthetic_annulus, recomputation}.csv` |
| S3-02 | PASS (verified). Provenance ok in 4/4 specimen×source groups. Regression rel. L2 0.025650. Drift is reported over 450 common-geometry and 150 own-geometry frame pairs, with 0 review items. | `verified_login16_20261203T164059Z/{thermal_*, quartet_summary}.csv`, `figures/train_thermal_*` |
| S3-03 | PASS (verified). 12/12 views × 6 realizations give one target, center list, mask and record each. Mispairs caught 7/7, and the control passes. | `verified_login16_20261203T164059Z/{noise, noise_summary, mispair}.csv` |
| S3-04 | PASS (verified). Job 62515410: 63/63 held-out stacks; for each specimen, one field (digest rebuilt with the original sampler), one `dataPots` stack and one potential across 1, 2 and 4 mrad. Archive training stacks: 315/315 checksum-verified. Slot-0 views equal the 3,150 frozen frames. The baseline probe is bitwise equal to the archive baseline probe. Clean manifest: 9,450 views, 378 stacks, SHA-256 `0a230f498416bfe0…`. | `verified_job62515410/{generate_pilot.json, pilot_stacks.csv, stage03-pilot_62515410.out, clean_dataset/}`, `independent_check/{generated_stacks, archive_references}.csv` |
| S3-05 | PASS (verified). Labelled frames: train 1,575, validation 525, test 0. All 2,100 records are bitwise equal to the original A7. **pos_weight = 25.785448578526985** (training frames only), reproduced exactly with the original target code. Training-ID digest `2fec6f2068c9baff…`, label-selection digest `0d539e009a9cf3f0…`. | `verified_job62515410/{probe_frames.csv, probe_summary.csv, target_weight.json, probe_labels/, figures/}`, `independent_check/probe_frames_vs_independent.csv` |

**Verification (2026-12-03).** Iman ran the notebook twice on login16, both times on the project interpreter.

- **First run:** `nbconvert`, 16:19–16:24 UTC. It filled the A7 cache.
- **Second run:** VS Code, 16:38–16:41 UTC, 156 s. It reused the cache. Its saved outputs and the report files are the evidence.

All 10 code cells executed without errors. The agent re-checked everything on CPU with independent code: h5py/numpy/scipy, the original 17_DINOexplora `a7.py` (`3c4c4b9d…`) loaded by file path, and direct SQLite reads. Nothing was imported from `dinoexplora_pilot`. The script and its outputs are in `verified_…/independent_check/`.

- **Code identity.** The SHA-256 of `a7.py`, `labels.py`, `counting.py` and `stage03.py` equal `stage_03.json`. No source changed after 16:11 UTC, which is before both runs.
- **Provenance.** All 64 stacks were re-read from HDF5. Target digest = manifest, `thicknesses[depth_index]` = depth, field ID = field digest, and probe sums are equal.
- **A7 cache.** 956/956 records (555,193 centers) are bitwise equal to the original A7 on their own planes, including centers, z, $I_G$, ranks and ignore mask.
- **Optics.** On every archive target × depth × α (600 cases), 0 eligible candidates fall in the 1.05 α annulus, and labels and masks are identical. The nearest eligible center beyond the beam equals `optics.csv`.
- **Thermal.** All 600 `thermal_pairs` rows were reproduced with an independent matcher: counts and recalls are identical, and the rel. L2 difference is 0.0.
- **Recomputation.** 200/200 planes are equal to `recomputation.csv`.
- **Noise.** The 72 label digests equal the original A7's, and the expected counts were recomputed from the files. Count z: mean −0.08, SD 1.01, max 3.49.
- **Legacy fixtures.** The original A7 also gives ranks exact and values bitwise equal to the fixture.
- **Figures.** All 8 PNGs and their CSVs were reviewed.

**Observations to carry forward:**

- **Beam annulus.** No real ThB6 or C3N4 center lies in a 1.05 α beam annulus, so only the synthetic center exercises the beam-mask rule. Held-out specimens may differ.
- **Thermal drift.** Rel. L2 is 0.016–0.051, largest at thin depths. Recall is ≥ 0.957 and precision ≥ 0.977. Strong-peak recall is 1.000, so every gained or lost center is weak and peripheral. Nothing needs review before training.
- **A7 cache.** At verification it holds 956 frames: 756 archive plus 200 regenerated targets from the recomputation check. It is 34.75 MB, SHA-256 `6c6c47be06b59148…`. `prepare_probes` will add records to it.
- **Notebook kernelspec.** It reads `python3`, from VS Code's interpreter selection, as in Stage 2. Picking the **DINOexploraNewDataset** kernel avoids this.

**Next action (still Stage 3).** In a new session, implement two commands:

1. `python -m dinoexplora_pilot generate_pilot`: one native thermal field per held-out specimen, reused across the 3 α (21 potentials, 63 stacks), as a GPU batch job for Iman.
2. `prepare_probes`: the train/validation A7 caches through `labels.LabelCache`, plus the train-only target weight.

Stage 4 starts once both are verified.

## Stage 3: generate_pilot and prepare_probes session (2026-12-03)

**Files added or changed**

| File | What it holds |
| --- | --- |
| `src/dinoexplora_pilot/pilot_data.py` | `run_generate_pilot` (GPU job) and `run_prepare_probes` (CPU). Covers the input and identity checks, held-out generation through `generate.generate_group`, the clean manifest, probe-frame selection, labelling through `labels.LabelCache`, the figures, the S3-04/S3-05 rows and a report merge that keeps the verified S3-01..S3-03 rows. |
| `src/dinoexplora_pilot/probe_targets.py` | Port of `explora4d.probe_targets` (`7880fbb5…`, in the Stage 0 audit). `TargetConfig`, `geometric_mask`, `eligibility_mask` and `build_target` are unchanged. `measure_training_mass` reads each record from the cache by its view key. Stage 6 reuses this module. |
| `__main__.py` | New actions `generate_pilot` and `prepare_probes`. |
| `configs/pilot.yaml` | New `generation.pilot` (root `clean`, field 0, `baseline`) and `labels.probe` (output directory, splits train/validation, target σ = 1 px, support 3σ). |
| `slurm/stage03_generate_pilot.sbatch` | `m5483_g`, shared QOS, 1 GPU, 32 CPUs, 30 min. Log: `reports/stage_03/stage03-pilot_<jobid>.out`. |
| `tests/test_probe_targets.py`, `tests/test_pilot_data.py` | 10 CPU tests: the ported mask/target tests, the weight (missing record, zero mass, non-train and repeated frames), each named generation-check failure, probe-frame selection and the test-split refusal, and the report merge. The full CPU suite passes 76/76. |
| `reports/stage_03.json`, `reports/stage_03/checks.csv` | S3-04 and S3-05 added as PENDING; S3-01..S3-03 and the `verification` field are unchanged. |

**Design**

- **Held-out field.** Each validation/test specimen uses field 0 (stream `slot-0`) of its own partial-thermal pool: master seed 20261129, draw 0, ρ = 0.95. That is exactly the recipe of the training slot-0 probe frames.
  - Every stream seed contains the uuid, so each specimen is independently seeded.
  - One potential and one `dataPots` stack per specimen are reused for 1, 2 and 4 mrad, giving 21 potentials and 63 stacks under `$PILOT/clean/sim/`.
  - No held-out specimen is in a dev/QA list, so no existing corrected-recipe stack can be reused.
- **Guard.** `generate_pilot` refuses to run unless S3-01..S3-03 are PASS in `reports/stage_03.json`.
- **Clean manifest** `$PILOT/clean/manifest.parquet` (`pilot-manifest-v1`). It holds the 63 generated stacks and the 315 archive training quartet stacks: slots 0–3 with both defocus signs, without the same-field audit controls. That is 9,450 views.
  - The archive stacks are checksum-verified references; nothing is copied.
  - The job checks that the slot-0 views are exactly the 3,150 frozen Stage 1 frames (same split and sim ID), that each held-out specimen has one field and one target, and that probe sums match the training baseline per α to 1e-6.
  - The manifest is published only if every check passes.
- **Probe labels.** `prepare_probes` reads the manifest only if its SHA-256 equals the one in the job record.
  - It selects one slot-0 baseline view per frozen frame: train from the archive, validation from the generated stacks. Requesting test raises an error; locked-test labels stay inside `locked_test`.
  - Each stack file is read once. Every view's optics are checked against its condition file, its target stack against the manifest digest, and its labels against target, depth and effective α.
  - Every record is then re-read from the cache and compared.
  - The A7 cache is the Stage 3 file `a7-3cf178b527650f8a.sqlite3`, whose identity is unchanged.
- **Train-only weight.** `pos_weight = Σ M(1 − Y) / Σ MY` over all 1,575 training frames, computed from records re-read from the cache.
  - Y is the maximum of unit Gaussians (σ = 1 px, support ≤ 3σ) at the accepted centers.
  - M is A7's inclusive edge and strict beam cut, evaluated at the view's effective α, minus the ignore mask.
  - The record carries the frame-ID and label-selection digests that Stage 6 must match.

**Agent dry run** (development only, CPU, login16, scratchpad, not evidence):

| Part | Result |
| --- | --- |
| `generate_pilot` glue (GPU propagation stubbed with one smoke stack) | Loaded 42 XYZ files, verified 315/315 archive stacks (SHA-256 and sidecars), built 9,450 views, matched 3,150/3,150 slot-0 frames, and the manifest validated, all in 36.7 s. The only failures were the two parts the stub must fail (one field/target per specimen, probe sums), so nothing was published. |
| `prepare_probes` on the real training frames (train-only manifest) | S3-05 PASS in 214 s: 1,575 frames (1,425 new records, 150 reused from the audit), 0 empty, accepted centers per frame median 290 (range 112–762), every record re-read identical. |
| Train-only weight | **pos_weight = 25.785448578526985**: 95,650,132 eligible px, positive mass 3,570,973.68, 576,791 accepted centers, mean I_G 84.65. Training-ID digest `2fec6f2068c9baff…`, label-selection digest `0d539e009a9cf3f0…`. A7 on CPU is deterministic, so Iman's run should reproduce these exactly. |
| Figures | The train panel (9 seeded frames, `dataPots` + A7 + Gaussian target) and the count-vs-depth aggregate render correctly. |

**Commands for Iman**

1. GPU job (queue time plus about 5 min; about 180 GPU-s projected from the Stage 2 timings):

   ```bash
   cd /pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
   sbatch slurm/stage03_generate_pilot.sbatch
   ```

   The log should end with `S3-04 PASS`. A rerun after an interruption reuses every complete stack.

2. After the job, on a login node (CPU, about 5–7 min):

   ```bash
   cd /pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
   /pscratch/sd/i/iman/0_conda/DINOexploraNewDataset/bin/python -m dinoexplora_pilot prepare_probes \
       --config configs/pilot.yaml 2>&1 | tee reports/stage_03/prepare_probes_stdout.txt
   ```

   The output should end with `S3-05 PASS`.

**Files to return** (all written automatically):

- `reports/stage_03/stage03-pilot_<jobid>.out`, `reports/stage_03/generate_pilot.json`, `reports/stage_03/pilot_stacks.csv`
- `$PILOT/clean/manifest.parquet`, `$PILOT/clean/manifest.json` and the 63 stacks under `$PILOT/clean/sim/`
- `reports/stage_03/prepare_probes_stdout.txt`, `reports/stage_03/{probe_frames, probe_summary}.csv`, `reports/stage_03/target_weight.json`
- `reports/stage_03/figures/{train,validation}_probe_labels_panels.{png,csv}`, `reports/stage_03/figures/trainval_probe_label_counts_aggregate.{png,csv}`
- `$PILOT/labels/probe/{frames.parquet, target_weight.json}` and the A7 cache `$PILOT/labels/a7/a7-3cf178b527650f8a.sqlite3` (about 2,900 frames, about 83 MB after the run)
- `reports/stage_03/checks.csv` and `reports/stage_03.json` (S3-04 and S3-05 filled in)

**Departures** (also in `reports/stage_03.json`):

1. The held-out field is field 0 of each specimen's own (20261129, draw 0, ρ 0.95) pool, i.e. the training slot-0 recipe.
2. The clean manifest leaves out the same-field audit controls. Test views are listed for identity only, and `prepare_probes` never reads their targets.
3. S3-04 (`generate_pilot`) and S3-05 (`prepare_probes`) are added to Stage 3's Done-when list so that both deliveries are verified before Stage 4.
4. The probe targets port the 17_DINOexplora rule unchanged: σ 1 px, support 3σ, A7 edge/beam mask at integer pixel centers at the effective α, minus the ignore mask.

**Verification (2026-12-03).** Iman ran both commands, and both passed:

- **`generate_pilot`:** job 62515410 on nid001204 (A100-SXM4-40GB), COMPLETED with exit 0 in 2 min 34 s. Wall time 113 s: 48.9 GPU-s for potentials, 34.6 GPU-s for stacks.
- **`prepare_probes`:** login16, project interpreter, 352 s. It wrote 1,950 new A7 records and reused 150.

The agent re-checked everything on CPU with independent code:

- h5py/numpy/pandas, and read-only SQLite reads.
- The original reference code, loaded from its own files:
  - 18_GenerateData `partial_thermal.py` (`801e4bdf…`), the archive sampler and specimen loader;
  - 17_DINOexplora `a7.py` (`3c4c4b9d…`);
  - 17_DINOexplora `probe_targets.py` (`7880fbb5…`).
- Nothing was imported from `dinoexplora_pilot`.

Test stacks got identity checks only: no A7, images or frame statistics. The script and its outputs are in `verified_job62515410/independent_check/`.

- **Code identity.** The SHA-256 of all 7 recorded sources equal the job record, and `prepare_probes` recorded the same. No source changed after the job started. The config, `uv.lock`, frozen `split.csv`/`frames.csv`, archive `run_manifest.json` and the 5 condition files equal the recorded inputs.
- **Clean manifest.** Its bytes equal the job record. It has 9,450 unique views, 378 stacks, 105 fields and 2,625 targets.
  - The slot-0 baseline views join the 3,150 frozen frames one-to-one, with equal split, sim ID, depth and α.
  - All 1,575 training frames carry all 5 quartet roles.
- **Generated stacks.** All 63 were checked (21 validation, 42 test):
  - file SHA-256 = manifest = sidecar, and the `dataPots` digest = `targets_sha256`;
  - the field digest, rebuilt from the original sampler, equals the manifest and the sidecar;
  - the stream seeds, thicknesses and q grid are equal;
  - each specimen has one `dataPots` stack, one field and one potential across the 3 α.
- **Probes.** Manifest probe sums equal `dataProbe.sum(dtype=float64)` on 378/378 stacks. At each α, the generated baseline probe is bitwise equal to the archive baseline probe. The archive has 25 distinct probes per α: baseline, defocus ±, 1.05 α, and 21 astigmatism azimuths (one per specimen).
- **Archive references.** For 315/315 stacks, the file SHA-256, `dataPots` digest, field digest and entry identity equal `run_manifest.json`.
- **Probe frames.** There are 2,100 frames (train 1,575, validation 525, test 0), each the manifest's slot-0 baseline view.
  - The original A7 was re-run on every plane. 2,100/2,100 cache records and `probe_frames.csv` rows are bitwise equal: centers, z, $I_G$, ranks, ignore mask, plane and label digests, and beam radius.
  - No frame is empty.
- **Training weight.** With the original `build_target`/`eligibility_mask`, eligible pixels and positive mass are equal on all 2,100 frames.
  - `pos_weight`, both training digests and the A7 identity key are reproduced exactly.
  - Mean $I_G$ differs by 1.5e-15 relative, from summation order over bitwise-equal values (`independent_check/NOTES.txt`).
- **A7 cache.** 2,906 frames, 1,298,565 centers, 84,066,304 bytes, SHA-256 `00b0b8898ae95e57…`. It holds no test-split target.
- **Figures.** The train and validation probe panels and the count aggregate were reviewed with their CSVs.

**Observations to carry forward:**

- **Validation count medians.** Validation frames have more accepted centers than training frames: the median of specimen medians is 482 vs 288.
  - This reflects which materials are in validation. Validation specimen medians (244–728) lie inside the training range (114–742), and 9 of the 21 training specimens exceed 400.
  - Counts are flat with depth and α in both splits.
  - Pooled validation metrics will weight the denser specimens more, so per-specimen breakdowns can be read alongside them.
- **A7 cache.** Later stages will add records to the cache, so its SHA-256 at verification is recorded above.

**Next action.** Stage 3 is verified. In a new session, implement Stage 4: the online sampler, `verify_views` and `notebooks/stage04_view_sampler_check.ipynb`.

## Stage 3: implementation session (2026-12-03)

**Files added or changed**

| File | What it holds |
| --- | --- |
| `src/dinoexplora_pilot/a7.py` | Port of `explora4d.a7` (`3c4c4b9d…`, as in the Stage 0 audit). The algorithm, constants and their order are unchanged. New: `candidates()`, the refined maxima with z and $I_G$ before the decision; `detect_a7` = `candidates` + `accepted_sites`. |
| `src/dinoexplora_pilot/labels.py` | The A7 label cache, adapted from `a7_cache.py` (`b4805c3b…`): SQLite with frame-atomic commits, plus view/label pairing (`read_target_stack`, `verify_pairing`, `check_view_optics`, `PairingError`). |
| `src/dinoexplora_pilot/counting.py` | `count_frame`: exact Poisson, $s=D/\sum P$, float64 then float32. Also `dose_quantile` for the log-uniform dose law. Stage 4 will reuse both. |
| `src/dinoexplora_pilot/stage03.py` | The audit: legacy fixtures, the optics, recomputation and synthetic-annulus checks, the thermal provenance, pairs and summaries, noise and mispairing, the figures, the S3 rows and `run_audit`. |
| `__main__.py` | New action `audit_labels` (the CLI equivalent of the notebook). |
| `configs/pilot.yaml` | New section `labels`: cache directory, the frozen smoke manifest, audit settings and legacy fixture identities. |
| `tests/fixtures/a7_expected.csv.gz` | A byte-identical copy of 17_DINOexplora's fixture (`5d931e15…`). |
| `tests/test_a7.py`, `tests/test_labels.py` | 27 CPU tests: the ported A7 math, the candidates refactor, the synthetic annulus, cache round trip and reuse, pairing refusals, the matcher (count first, then distance) and counting. |
| `notebooks/stage03_label_audit_check.ipynb` | The CPU check notebook. Its kernelspec is `dinoexplora-newdataset`. |

**Design**

- **Cache key.** Each record is keyed by four things:
  - the stored `dataPots` stack SHA-256 (the manifest's `targets_sha256`, so a regenerated copy gets its own records);
  - the depth index and depth in Å;
  - the effective α;
  - the energy.

  The cache namespace is the A7 source and parameters, the py4DSTEM maxima source, the detector grid and the numpy/scipy/py4DSTEM versions. The file is `$PILOT/labels/a7/a7-<identity16>.sqlite3`. Each record stores the ordered (rank, row, col, z, $I_G$), an empty list where nothing is accepted, and the packed ignore mask.
- **Reads.** Every label lookup reads the view's own file and proves that the stack digest equals `targets_sha256` and that `thicknesses[depth_index] == depth_A`. A stored record is reused only if the plane digest also matches.
- **Optics control.** It compares the field-0 baseline with the 4 same-field audit stacks at 3 α and 60/260/500 Å, and 1.05 α against baseline at all 25 depths. A7 runs independently on each view's own plane. Every gain or loss at 1.05 α must be an eligible candidate in $(r_{DB}(\alpha), r_{DB}(1.05\alpha)]$, and every ignore-mask change must be such a candidate's pixel.
- **Thermal control.** Quartet fields 1–3 are compared against field 0 at every depth and α.
  - `common` geometry evaluates all targets at nominal α.
  - `own` adds slot 3 at 1.05 α, i.e. the actual quartet labels.
  - Matching is one-to-one within 2 px: maximum count first, then minimum total distance.
- **Noise control.** It uses the baseline and 1.05 α views of field 0 at 2 mrad and 3 depths, for both specimens. Each is counted at p10/p50/p90 doses with 2 replicas, and the labels are re-read through the cache for every realization.
- **Mispairing control.** It runs on the ThB6 regression frame and has 7 swaps plus 1 correct control:
  - field labels;
  - file pointer;
  - depth index;
  - neighbouring-depth labels;
  - nominal α recorded on an `alpha105_E` view (caught against its condition file);
  - nominal-α labels on that view;
  - effective α recorded on a baseline view.

**Agent dry run (development only, CPU, scratchpad, not evidence).** All three rows passed, and the full CPU suite passed 66/66 tests.

| Check | Result |
| --- | --- |
| Legacy fixtures | P46204 278/278 and P37236 579/579. Ranks exact, 0 ULP in every column. Provenance (copy, original export, ordered digests) ok. |
| Optics | One target for all 354 views. Labels identical in 54/54 same-α views. At 1.05 α: 0 lost and 0 gained at all 150 depth×α×specimen frames. |
| Synthetic annulus | 3/3: accepted at α and ignored at 1.05 α, at radii 3.61, 6.32 and 11.31 px. |
| Recomputation (this environment vs archive, 200 planes) | Plane rel ≤ 1.4e-8. Matched shift ≤ 4.9e-7 px. z rel ≤ 3.4e-6. Count changes 0. |
| Thermal provenance | 4/4 specimen×source groups ok: digests, sidecars and field IDs agree, with 4 fields, 4 targets and one target per field. |
| Thermal drift (450 frame pairs, common geometry) | Rel. L2 0.016–0.051, highest at the thinnest depths. Recall 0.957–1.000, precision 0.977–1.000, median shift 0.012 px (max 0.37). Strong-peak recall is 1.000 everywhere, so every gained or lost center is weak and sits near the detector edge. |
| Regression | ThB6 260 Å, field 1 vs 0 rel. L2 = 0.025650 (expected 0.025650). |
| Noise | 12/12 views × 6 realizations: one target, one center list, one mask and one record per view. Cache = fresh A7. All counted frames distinct. Count z mean −0.08, SD 1.01, max 3.49. |
| Mispairing | 7/7 caught, and the control passes. |
| Cache | 756 frames, 438,916 centers, 27.5 MB, about 36 KB/frame. Train + validation (2,100 frames) ≈ 76 MB. |

First-run time was about 5–6 min on a login node: optics 111 s, thermal 126 s, recomputation 44 s.

**Observation to review.** On ThB6 and C3N4, no eligible center lies in any beam annulus. The nearest eligible center beyond the beam is at 8.95 px, the first-order reflections, at every depth and field. So 1.05 α labels equal nominal labels on these specimens, and the real-data beam-mask accounting is empty; the synthetic center exercises the rule. Held-out specimens with other lattice spacings can still have annulus centers, and the cache keys on effective α for that reason.

**Command for Iman.** On a login node (CPU, about 6–8 min), open `notebooks/stage03_label_audit_check.ipynb` in VS Code, select the kernel **DINOexploraNewDataset**, run all cells and save. The command-line equivalent (close the notebook in VS Code first):

```bash
cd /pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset && mkdir -p reports/stage_03
/pscratch/sd/i/iman/0_conda/DINOexploraNewDataset/bin/jupyter nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=dinoexplora-newdataset --ExecutePreprocessor.timeout=3600 \
    notebooks/stage03_label_audit_check.ipynb
```

**Files to return:**

- the executed and saved `notebooks/stage03_label_audit_check.ipynb`
- written automatically:
  - `reports/stage_03/{legacy_fixtures, optics, optics_changes, synthetic_annulus, recomputation, thermal_stacks, thermal_provenance, thermal_pairs, thermal_summary, quartet_summary, noise, noise_summary, mispair}.csv`
  - `reports/stage_03/checks.csv` and `reports/stage_03.json`
  - `reports/stage_03/figures/train_{legacy_a7_fixtures, optics_<uuid>_a2_d260, thermal_<uuid>_a2_d260, thermal_drift_aggregate, noise_<uuid>_a2_d260}.{png,csv}`
  - the A7 cache `$PILOT/labels/a7/a7-<identity16>.sqlite3`

**Departures** (also in `reports/stage_03.json`):

1. The A7 port adds `candidates()`; `detect_a7` is unchanged in behaviour.
2. The cache key uses the target digest and effective α instead of 17_DINOexplora's frame ID (format 2).
3. The thermal control at fixed optics compares the four quartet fields' targets at the common nominal α. A target does not depend on optics, as the optics control verifies.
4. Weak means below the reference frame's median $I_G$.
5. The noise control uses the p10/p50/p90 doses with 2 replicas.
6. Recomputation parity uses 0.01 px agreement and a 1e-3 borderline rule for flips.

**Next action.** Iman runs and saves the notebook. The agent then verifies S3-01..S3-03 from the saved evidence. If they pass, the next session (still Stage 3) adds `python -m dinoexplora_pilot generate_pilot`, which generates one native thermal field per held-out specimen, reused across the 3 α: 21 potentials and 63 stacks, as a GPU batch job. It also adds `prepare_probes`, which writes the train/validation A7 caches through `labels.LabelCache` and computes the train-only target weight. Stage 4 follows once those are verified.

## Stage 2 check IDs

| ID | Status | Evidence |
| --- | --- | --- |
| S2-01 | PASS (verified). 216/216 checks are within 5 standard errors; the worst is 0.53 of its tolerance. They cover ThB6 and C3N4 at ρ = 0.95 and the controls ρ = 0 and 1. | `verified_job62507425/field_statistics.csv` |
| S2-02 | PASS (verified). Field digests: 40/40 equal the archive. All 10 rebuilt stacks are within the archive tolerances; the worst log-image L2 is 3.69e-6 and the worst `dataPots` relative error 8.18e-9. Probes are bitwise equal. | `verified_job62507425/{field_digests,parity}.csv` |
| S2-03 | PASS (verified). The manifest has 1,600 views and 64 stacks. All 5 candidates of each smoke specimen resolve to their own file, field and target. The restart passes wrote and reused 10/0, 0/10 and 1/9 stacks, and the stale temporary file was removed. | `verified_job62507425/{restart.csv, smoke_dataset/, figures/}` |

**Verification (2026-12-03).** Job 62507425 ran on nid001241 (A100-SXM4-40GB) and took 71 s. Iman then ran the notebook on login16: 8/8 cells executed with no errors. The agent re-checked everything on CPU with independent code, without calling the job's comparison functions:

- **Code identity.** The SHA-256 of `physics.py`, `fields.py` and the config equal the job record, and no source changed after the job.
- **S2-01.** Recomputed exactly (difference 0.0).
- **S2-02.** Recomputed from the raw HDF5 files. It matches `parity.csv` to 8e-19.
  - All 10 stacks are within tolerance.
  - The axes, `sim_id`, effective α, aberrations and field digest equal the archive entries.
- **cuFFT difference.** The CUDA 13.0 vs 13.5 difference (Stage 0, departure 1) has no measurable effect: rebuilt vs archive gives at most 3.7e-6 / 8.2e-9 (image / targets). Two repeats of the same input give 3.4e-6 / 6.4e-9 in this environment and 3.5e-6 / 6.4e-9 in the archive.
- **S2-03.** Re-reading all 64 manifest files gave 0 mismatches in target digest, target ID, probe sum or file SHA-256. The 250 generated views pair with archive views of the same `field_id` under distinct candidate IDs, and no temporary files remain.

**Observations to carry forward:**

- **GPU results are not bitwise repeatable.** The same input repeated gives a 3.4e-6 image difference, and 0/10 targets are bitwise equal to the archive. A regenerated stack therefore gets a new `dataPots` digest, so label caches must key on the stored file's target digest.
- **Memory and time.**
  - The peak CuPy pool was 27.0 GB for C3N4, so 40 GB A100s are enough.
  - A potential (with targets) takes 5.5 s on average, including warm-up, and a stack takes 0.97 s.
  - Held-out generation is projected at 176 GPU-s.
- **Notebook kernelspec.** The saved notebook's kernelspec reads `python3`, although it ran on the project interpreter. That comes from VS Code selecting the interpreter directly; picking the `DINOexploraNewDataset` kernel avoids it.

**Frozen identities:** smoke manifest SHA-256 `b6adbf4e884263bd…` (1,600 views, 64 stacks), at `$PILOT/smoke/manifest.parquet`, with a copy in the frozen directory.

**Next ready stage:** Stage 3 (Stage 2 verified 2026-12-03). Start it in a new session with: "Read `STAGE_STATUS.md` and the next ready stage in this prompt. Implement that stage and give me the exact cell or command to run and the files to save."

The first action is to port `explora4d.a7.detect_a7` and its reference fixtures from `$PREV/src/explora4d/{a7,a7_cache,verify_a7}.py`, into `src/dinoexplora_pilot/a7.py`. That covers the py4DSTEM maxima, the ring median/MAD z-score, $I_G$, the edge cut and the effective-α beam radius, together with the cache keyed by the stored target digest, depth, effective α, grid/energy and A7 version. Then build `notebooks/stage03_label_audit_check.ipynb` (CPU) with the three training-only controls:

- **Optics only:** use the archive's same-field audit stacks; this includes the ThB6 `alpha105_E` beam-mask case.
- **Thermal only:** use fields 0–3 at fixed optics.
- **Noise only:** count the same frame at three doses, run the mispair-detection tests, and reproduce the legacy fixtures P46204 (278 centers) and P37236 (579 centers).

After the audit passes, give Iman `generate_pilot` (one native thermal field per held-out specimen, reused across the 3 α) and `prepare_probes`.

## Stage 2: implementation session (2026-12-01)

**Files added or changed**

| File | What it holds |
| --- | --- |
| `src/dinoexplora_pilot/physics.py` | Port of the abTEM recipe and training-file writer from `abTEM_simulation.py` (`77eb2016…`) and `training_utils.py` (`c913b9b3…`). Arrays, constants and their order are unchanged. |
| `src/dinoexplora_pilot/fields.py` | Port of the archive sampler from `partial_thermal.py` (`801e4bdf…`), plus `field_statistics` for S2-01. |
| `src/dinoexplora_pilot/generate.py` | The resumable generator, archive indexer, view-level manifest builder, validator and atomic publisher. |
| `src/dinoexplora_pilot/smoke.py` | The `generate_smoke` job. |
| `src/dinoexplora_pilot/stage02.py` | The CPU review used by the notebook: slot re-resolution, contact sheets and the S2 rows. |
| `__main__.py` | New action `generate_smoke`. |
| `configs/pilot.yaml` | New sections `stage1` (frozen copy and digests) and `generation` (smoke specimens, parity field, restart probe, archive tolerances). |
| `configs/conditions/*.json` | Byte-identical copies of the five archive condition files; the job checks them against the archive record. |
| `slurm/stage02_generate_smoke.sbatch` | The smoke job: `m5483_g`, shared QOS, 1 GPU, 32 CPUs, 30 min. |
| `notebooks/stage02_smoke_generation_check.ipynb` | The CPU check notebook. |
| `tests/test_fields.py` and `tests/test_generate.py` | 11 CPU tests, including an end-to-end CPU abTEM generator test: write, reuse, interrupted rewrite, corrupted file and identity refusal. |

**Design.**

- **Layout and resume.** Generated stacks use the archive layout `sim/<uuid>/draw<d>/rho<ρ>/field<k>/<condition>/<sim_id>_training.h5`. Each stack has a JSON sidecar that is written last.
  - A stack is reused only if its sidecar identity matches and the file's size and SHA-256 match. The identity covers the XYZ, sampler, field, optics, recipe and the SHA-256 of `physics.py` and `fields.py`.
  - A sidecar with a different identity is refused.
- **Potentials.** Each field's potential and `dataPots` are built once and reused for all of its optics.
- **Manifest.** There is one row per physical view (one stack at one depth). It carries logical, pool, field, candidate, view and target IDs, plus paths and dataset keys, digests, optics, probe sum, calibration and a pairing status. It is published as Zstandard Parquet through a temporary file, a read-back comparison and `os.replace`.

**What the smoke job does.** It runs in one GPU job, writes stacks under `$PILOT/smoke/` and evidence under `reports/stage_02/`.

1. **S2-01 statistics.** For ThB6 and C3N4 it computes the S2-01 statistics at ρ = 0.95, 0 and 1.
2. **Field digests.** It compares the field digests for all 5 archived ρ with `run_manifest.rng.field_digests`.
3. **Generation and restart.** It rebuilds the 4 quartet fields of both specimens at 2 mrad: 8 potentials and 10 stacks. It then reruns unchanged, and reruns again after deleting the sidecar of ThB6 field 2 `astig_D` and leaving a stale temporary file.
4. **Parity.** It compares all 10 stacks with the archive, plus an in-memory repeat of the primary field.
5. **Manifest.** It publishes the smoke manifest: the 10 generated stacks and 54 checksum-verified archive stacks (all 3 α × 9 stacks per specimen).

**Agent dry run (development only, CPU, scratchpad, not evidence):**

| Check | Result |
| --- | --- |
| Field digests in this environment | 40/40 equal the archive (2 specimens × 5 ρ × 4 slots) |
| S2-01 statistics | 216/216 within 5 SE; the worst is 0.53 of its tolerance |
| Archive references | 54/54 verified |
| Manifest | 1,350 views published and validated |
| ThB6 regression | Target `84525cea81cbd8c2` shared by baseline and `alpha105_E`; probe sums 75.175575 and 83.378609; field 1 defocus target `29db4c000a3f3047` |
| Contact sheet | Rendered |
| Notebook on synthetic evidence | Writes all three rows |

The GPU steps (potentials, propagation, parity) have not been run.

**Command for Iman.** First the GPU job (queue time plus about 3–6 min):

```bash
cd /pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset && mkdir -p reports/stage_02
sbatch slurm/stage02_generate_smoke.sbatch
```

When it finishes, run `notebooks/stage02_smoke_generation_check.ipynb` on a login node (CPU, about 1 min), using the DINOexploraNewDataset kernel in VS Code, and save it. The command-line equivalent is in its first cell.

**Files to return:**

- `reports/stage_02/stage02-smoke_<jobid>.out`
- the executed and saved `notebooks/stage02_smoke_generation_check.ipynb`
- these are written automatically:
  - `reports/stage_02/{field_statistics,field_digests,parity,restart,stacks}.csv`, `smoke_job.json`, `checks.csv` and `figures/train_smoke_<uuid>_a2_contact.{png,csv}`
  - `reports/stage_02.json`
  - `$PILOT/smoke/{manifest.parquet,manifest.json}` with the stacks under `sim/`

**Departures** (also in `reports/stage_02.json`):

1. The smoke rebuilds all 4 quartet fields of 2 specimens at 2 mrad (10 stacks) and requires parity on all of them; ThB6 field 0 baseline is the named primary field.
2. The generator is single-worker: held-out generation is only 21 potentials and 63 stacks.
3. Editing `physics.py` or `fields.py` changes the stack identity, so reuse is refused and a new dataset version is needed.
4. The CPU target route uses the NumPy `legacy_targets` port (CPU tests only).
5. Candidate IDs include the generator.

**If S2-02 fails** on the CUDA 13.0 versus 13.5 cuFFT difference (Stage 0, departure 1), the parity table gives the measured errors per stack. Pause dependent work and diagnose before Stage 3.

**Next action:** Iman runs the job and the notebook. The agent then verifies S2-01..S2-03 from the saved evidence. Stage 3 (port A7, label audit, then `generate_pilot`) follows once Stage 2 is verified.

## Stage 1 check IDs

| ID | Status | Evidence |
| --- | --- | --- |
| S1-01 | PASS (verified). No formula, `mat_id`, XYZ hash, composition or family is shared between any two splits. The frozen digests are listed below. | `verified_login31_20261201T211657Z/{split, specimens, frames, panels, strata, leakage, xyz_verification}.csv` |
| S1-02 | PASS (verified). The CLI ran on the project interpreter, 567/567 archive files are present at their recorded size, and the budget matches the prompt. | `verified_login31_20261201T211657Z/{costs, export_estimates, train_quartets, quartet_coverage}.csv, plan.json` |

The S1-01 result in detail:

- **Groups:** 21/7/14; the train groups are the archive cohort.
- **Frames:** 1575/525/1050.
- **Per crystal system:** 3 train, 1 validation and 2 test groups, with no missing strata.
- **Structures:** 42/42 XYZ files verified.
- **Panels:** 9/9 strata populated in each split.

The S1-02 budget values:

- **New data:** 21 potentials and 63 stacks, 1.256 GB.
- **SSL:** 50 updates per epoch, milestones at 250 and 500.
- **Head fits:** 9 fits × 125 = 1,125 updates.
- **Scoring:** 9,975 frame evaluations.
- **Peak storage:** about 7.6 GB.

**Frozen identities (SHA-256 prefixes):**

| Table | SHA-256 prefix |
| --- | --- |
| `split.csv` | `d769d3c092a5a342` |
| `frames.csv` | `8a4fc1541ae63eff` |
| `panels.csv` | `3d387013bc250301` |
| `sealed/test_panels.csv` | `7b055c4f7dee5a7d` |

Later stages read the split and frames from the frozen copy and check these digests. Do not open the sealed test panel before `locked_test`.

**Verification (2026-12-01).** Iman ran the plan on login31 (written 21:16:57 UTC), and the agent recomputed the results independently on CPU without using `plan.py`:

- **Integrity:** all 12 table digests match their files, every table is byte-identical to the agent's dry run, and all 8 inputs are unchanged.
- **Families:** scipy connected components on the raw catalog and XYZ manifest give 950 families, the same partition as the saved one.
- **Leakage:** recomputed from raw key values, 0 values are shared, and every family stays within one split.
- **Dev/QA:** none of the 62 dev/QA uuids is in a test family.
- **Frames:** every selected specimen has the full 3 α × 25 depth grid, and the sim IDs match the catalog.
- **Files:** 567/567 archive files re-checked at their recorded size, and 42/42 XYZ files re-hashed.
- **Budget:** recomputed from first principles; it matches.

## Stage 1: implementation session (2026-12-01)

**Files added or changed**

- `src/dinoexplora_pilot/plan.py`: the plan itself. It forms the leakage families, picks the split representatives and the display panels, indexes the archive quartets, verifies the selected XYZ files, and builds the budget and cost tables.
- `src/dinoexplora_pilot/__main__.py`: `python -m dinoexplora_pilot plan --config configs/pilot.yaml`. Later stages add their actions here.
- `configs/pilot.yaml`: new sections `sources`, `cohort`, `dev_qa`, `quartet` and `budget`. Assumptions are labelled in `budget.assumptions`.
- `tests/test_plan.py`: 9 CPU tests on synthetic catalogs. They check transitive families, families kept whole, dev/QA kept out of test, independence from row order, reporting of short strata, empty panel strata, the prompt's budget numbers (50/250/500, 125/1125, 9975) and the generation counts (21/63).

**Policy as implemented**

- **Leakage family.** A family is the transitive closure of uuids that share any of `pretty_formula`, `mat_id`, corrected-XYZ SHA-256 or reduced composition (from `atomic_numbers`). This gives 950 families from 1,000 uuids. The 10 duplicate `mat_id` pairs also have identical XYZ hashes. Composition adds no merges beyond the formula.
- **Train.** The 21 archive specimens (draw 0, ρ = 0.95), each in its own family.
- **Held-out selection.**
  - Representative: the eligible family member with the lowest keyed SHA-256 rank (seed 0).
  - Stratum: the representative's catalog `space_group_system`.
  - Order: within each system, families are ranked by keyed hash. Test takes the first 2 with no dev/QA member, then validation takes the next 1.
- **Eligibility.** All 3 α present, the nominal recipe, a consistent catalog, the XYZ listed with a matching `mat_id`, and the **same crystal system in the catalog and the corrected-XYZ symmetry check**. 9 specimens fail this last condition.
- **Dev/QA, kept out of test only.** 62 uuids: `pilot_uuids.txt` (21), `throughput_uuids.txt` (gate 4, 40) and the A7 fixture specimens of P46204 and P37236.
- **Panels.** One frame per split × α × depth band (20–80, 100–300, 320–500 Å), chosen by keyed rank with seed 0. The test panel is written to `reports/stage_01/sealed/test_panels.csv`; only its SHA-256 is printed. Do not open it before `locked_test`.

**Agent dry run (development only, scratchpad output, not evidence).** It took 4.6 s on a login node, and both checks passed:

- Shared key values between splits: 0.
- Groups 21/7/14 and frames 1575/525/1050, with no missing strata.
- XYZ files: 42/42 have matching SHA-256 and atom counts, with σ = 0.078 Å throughout.
- Archive files: 567/567 present at the recorded size. That is 315 quartet stacks and 252 same-field audit stacks, giving 126 eligible quartets.
- New data: 21 potentials and 63 stacks, 1.26 GB. Including the smoke run it is 1.455 GB and about 0.04 GPU-h.
- Training budget: SSL 4 runs × 500 updates; 9 fresh fits × 125 = 1,125 head updates; 9,975 frame evaluations.
- Peak storage: about 7.6 GB.

Two runs gave byte-identical tables.

**Command for Iman** (login node, CPU, under 1 min):

```bash
cd /pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset && mkdir -p reports/stage_01
/pscratch/sd/i/iman/0_conda/DINOexploraNewDataset/bin/python -m dinoexplora_pilot plan --config configs/pilot.yaml 2>&1 | tee reports/stage_01/plan_stdout.txt
```

**Expected outputs:**

- In `reports/stage_01/`: `plan.json`, `split.csv`, `specimens.csv`, `frames.csv`, `panels.csv`, `sealed/test_panels.csv`, `strata.csv`, `leakage.csv`, `train_quartets.csv`, `quartet_coverage.csv`, `xyz_verification.csv`, `costs.csv`, `export_estimates.csv`, `checks.csv` and `plan_stdout.txt`.
- `reports/stage_01.json`.
- Exit code 0 when S1-01 and S1-02 both pass.

**Departures** (also in `reports/stage_01.json`):

1. The dev/QA definition above.
2. The 9 specimens whose crystal system differs between the catalog and the XYZ are not eligible as held-out representatives.
3. Generation timing uses the archive's A100-PCIE-40GB numbers.
4. Fit, scoring and export sizes are assumptions until the Stage 6 export.
5. The smoke scope is an upper bound until Stage 2.
6. Stage 1 checks only that archive files exist with the recorded size; their SHA-256 is verified in Stage 2.

**Next ready stage:** Stage 2 (Stage 1 verified 2026-12-01). Start it in a new session with: "Read `STAGE_STATUS.md` and the next ready stage in this prompt. Implement that stage and give me the exact cell or command to run and the files to save."

The first action is to port the archive sampler with provenance, from `$SIM/scripts/partial_thermal.py`: `group_normals`, `displacements`, `displace` and `field_digest`. Then add the action `python -m dinoexplora_pilot generate_smoke --config configs/pilot.yaml`, with `slurm/stage02_generate_smoke.sbatch` (account `m5483_g`) and `notebooks/stage02_smoke_generation_check.ipynb`. The smoke run covers the following:

- **S2-01:** the σ-normalized per-axis variance, cross-field correlation and pairwise RMS against $\sqrt{2(1-\rho)}$, with toy controls at ρ = 0 and ρ = 1.
- **S2-02:** rebuild one archived training field (ThB6, draw 0, ρ = 0.95, 2 mrad) under `$PILOT/smoke/`. Its field digest, `dataMeas` and `dataPots` are then compared with the archive's repeatability floor (max-abs 3.2e-9, log-image L2 3.5e-6).
- **S2-03:** resolve all four slots for the 2 training specimens, and test a rerun that reuses the completed files.

The plan reads the split and frames from the frozen Stage 1 copy and checks the digests above.

## Stage 0 check IDs

| ID | Status | Evidence |
| --- | --- | --- |
| S0-01 | PASS (verified): 45/45 reference digests match, including the weights. The agent's own CPU recompute also gives 45/45. | `verified_job62375685/{source_audit.md, source_hashes.csv}` |
| S0-02 | PASS (verified): all 9 parts pass. 156 locked = 156 installed, both uv checks return 0, exactly one kernelspec uses the environment, all module origins are correct, DINOv3 is at the pin, the strict load sets 188 tensors, and 19/19 CPU tests pass. | `verified_job62375685/{environment_evidence.json, pytest_cpu.xml}` |
| S0-03 | PASS (verified): job 62375685 on nid200272 (A100-SXM4-80GB), PID 874414. torch, CuPy and abTEM all pass. All 8 CUDA runtime libraries come from the environment. The error figures are identical to run 1. | `verified_job62375685/environment_evidence.json → gpu` |

**Verification (2026-12-01).** Run 2 (job 62375685) is complete and consistent. The notebook executed 10/10 code cells with no errors, and `checks.csv` and `stage_00.json` agree. Run 1 (job 62375188) is kept in `reports/stage_00/run1_job62375188/` as the superseded run with the false S0-02 failure.

## Review of run 1 (job 62375188, 2026-12-01)

Agent review, reading the saved evidence:

- **Environment build.** The setup script installed 156 packages and `uv pip check` reported all installed packages compatible. It registered `dinoexplora-newdataset` → `/pscratch/sd/i/iman/0_conda/DINOexploraNewDataset/bin/python`.
- **S0-01.** 45/45 reference digests match, including the weights `08c60483…`.
- **S0-02 parts that passed:**
  - The interpreter is the environment's `bin/python` (Python 3.12.12).
  - `.vscode` points at it.
  - All 17 reported modules come from the project `src/`, the vendored DINOv3 or the environment's site-packages.
  - 156 locked = 156 installed, with no mismatches, missing or extra packages; `uv lock --check` and `uv pip check` both return 0.
  - DINOv3 is at `6876159a…` with a clean tree.
  - PyArrow writes and reads Zstandard Parquet.
  - The strict load set 188 tensors (21,601,152 parameters, 4 storage tokens); the only cast is `rope_embed.periods` bf16 → fp32.
  - 17/17 CPU tests pass.
- **S0-02 kernelspec failure.** `argv[0]` and the display name were correct. The "kernelspecs pointing into this env" scan resolved `bin/python` through its symlink to uv's managed CPython outside the prefix, and so found none. Fixed in `environment.kernels_using_env`, which compares `argv[0]` as written. Regression tests: `test_kernelspec_scan_does_not_follow_the_interpreter_symlink` and `test_project_kernel_is_the_only_one_using_the_environment`. Recomputed on CPU after the fix: `kernelspecs_using_this_env = ['dinoexplora-newdataset']`, ok.
- **S0-03.**
  - The torch float32 matmul had a relative error of 1.2e-7 against float64.
  - The CuPy complex64 FFT had a relative error of 2.2e-7; cuFFT reported 12000.
  - abTEM built its potential and patterns as CuPy arrays: shape (1, 64, 64), finite, total 0.991.
  - All three ran in one PID.
  - Eight CUDA runtime libraries were mapped, each once, all from the environment's `nvidia/cu13/lib`.
  - CuPy's own CUDA runtime is statically linked (13.2), as recorded in departure 4 of the source audit.
- **Observations.** NERSC sets `PYTHONPATH=/opt/nersc/pymon` (usage monitor); module origins are unaffected. The only stderr was third-party docstring `SyntaxWarning`s (colorspacious, py4DSTEM) and CuPy's "rawkernel is experimental" notice.
- **Also changed.**
  - The departures list is now written into `reports/stage_00.json` by the notebook.
  - pytest and uv output is saved without ANSI colour codes.
  - All jobs use account `m5483_g`.

**Rerun.** Done as job 62375685: all three checks pass and 19 CPU tests passed (see Verification above).

## Session 2026-12-01: Stage 0 implementation

**Files added** (the existing `prompts/` and `bikhod/` are untouched):

- `pyproject.toml`
- `uv.lock`: resolved jointly with uv 0.9.27; 156 packages
- `setup_DINOexploraNewDataset_env.sh`
- `.vscode/settings.json`
- `configs/pilot.yaml`
- `third_party/dinov3/`: official clone at `6876159a11b4df116f30f667f8c9888617df0751`
- `src/dinoexplora_pilot/`: `config`, `reporting`, `audit`, `environment`, `backbone`, `gpu`, `stage00`
- `tests/`: `test_reporting`, `test_audit`, `test_environment`, `test_backbone`, `test_gpu`
- `notebooks/stage00_environment_check.ipynb`
- `slurm/stage00_environment_check.sbatch`
- `reports/stage_00/{source_audit.md, source_hashes.csv, checks.csv}` and `reports/stage_00.json`

**Commands for Iman**

1. Build the environment on a login node, about 5–15 min (first run copies the CUDA wheels from the uv cache):

   ```bash
   bash /pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset/setup_DINOexploraNewDataset_env.sh
   ```

   Expected last lines: `Kernel dinoexplora-newdataset (DINOexploraNewDataset) uses /pscratch/sd/i/iman/0_conda/DINOexploraNewDataset/bin/python`, the interpreter and module paths, then `Environment ready.`

2. Optional quick CPU test run on a login node, about 1–2 min:

   ```bash
   cd /pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
   /pscratch/sd/i/iman/0_conda/DINOexploraNewDataset/bin/python -m pytest -q -m "not gpu"
   ```

3. Run the full Stage 0 check in a GPU allocation:

   ```bash
   salloc -A m5483_g -C gpu -q shared_interactive -N 1 -n 1 -c 32 -G 1 -t 00:30:00
   # on the compute node:
   cd /pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
   /pscratch/sd/i/iman/0_conda/DINOexploraNewDataset/bin/jupyter nbconvert --to notebook --execute --inplace \
       --ExecutePreprocessor.kernel_name=dinoexplora-newdataset --ExecutePreprocessor.timeout=1800 \
       notebooks/stage00_environment_check.ipynb
   ```

   Batch alternative: `sbatch /pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset/slurm/stage00_environment_check.sbatch`. Its log goes to `reports/stage_00/stage00-env-check_<jobid>.out`.

**Expected outputs:** the executed `notebooks/stage00_environment_check.ipynb`, plus `reports/stage_00/checks.csv`, `reports/stage_00.json`, `reports/stage_00/environment_evidence.json` and `reports/stage_00/pytest_cpu.xml`.

**Departures recorded** (see `reports/stage_00/source_audit.md` §5–6):

1. The CUDA wheel set is torch's `cuda-toolkit` 13.0.3 (cuFFT 12.0.0.61) rather than the simulator's 13.5.0 (cuFFT 12.5.0.14). S2-02 must measure the numerical effect on the archive field.
2. NumPy is 2.5.4 and pandas 3.1.1, whereas the simulator ran 2.5.3 and 3.0.6.
3. Five non-numerical utility packages resolved one patch newer than either reference lock.
4. Every project job uses Slurm account `m5483_g` (Iman, 2026-12-01).
5. CuPy links its CUDA runtime statically (13.2), while PyTorch uses the environment's `libcudart` 13.0.96. Both share the environment's cuFFT 12.0.0.61.

**Next ready stage:** Stage 1 (Stage 0 verified 2026-12-01). Start it in a new session with: "Read `STAGE_STATUS.md` and the next ready stage in this prompt. Implement that stage and give me the exact cell or command to run and the files to save." Its first action is to add `src/dinoexplora_pilot/plan.py` and `src/dinoexplora_pilot/__main__.py` providing `python -m dinoexplora_pilot plan --config configs/pilot.yaml`. That command reads `master_simulation.pkl`, `$XYZ/manifest.csv` and `$ARCHIVE/run_manifest.json`. It forms leakage families (`pretty_formula`, `mat_id`, structure identity) and freezes 7 validation and 14 test groups by `space_group_system` with split seed 0. It writes the split, panel IDs and cost tables to `reports/stage_01/`.
