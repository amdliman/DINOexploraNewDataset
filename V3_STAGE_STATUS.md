# V3 stage status

Master prompt: `prompts/DINOv3_ExPLoRA_V3_Intensity_Aware_Physics_Guided_Staged_Agent_Prompt_Rev2.md` (V3.2).
Updated 2026-12-17: Stages 1A, 1B, 2A and 2B verified (jobs 63282574, 63290017, 63305208 and 63313377, the last
sealed by its resume 63316669). Stage 2B decision: PRIORITIZE_READOUT. Stage 2C done from saved evidence (no job):
the Stage 3 readout design is frozen in `reports/v3/stage_02c/freeze_r1/`. Stage 3A implementation waits for Iman's
review of that freeze and `continue`.

## State

| Stage | Engineering | Scientific decision | Notes |
|---|---|---|---|
| 1A | **PASS, verified** (job 63282574 → `verified_job63282574/`); earlier jobs 63277464 and 63278370 failed (two bugs, fixed) | **NO_MEANINGFUL_GAIN** (this protocol) | result below |
| 1B | **PASS, verified** (job 63290017 → `verified_job63290017/`) | **NO_MEANINGFUL_GAIN** (every bounded archived protocol below +0.010) | result below |
| 2A | **PASS, verified** (job 63305208 → `verified_job63305208/`) | **NO_REPAIR_NEEDED** (bottlenecks ranked: 4 mrad content, then low measured evidence) | result below |
| 2B | **PASS, verified** (job 63313377, sealed by resume 63316669 → `verified_job63313377/`) | **PRIORITIZE_READOUT** (4 mrad: tokens frame-specific, readout not; maxima tied to the token grid) | result below |
| 2C | **PASS** (design freeze from saved evidence, no allocation; `reports/v3/stage_02c/freeze_r1/`, sealed) | design frozen: H0 → H1 → H2 → H3/H3m, IMG control, H0-SA diagnostic | awaiting Iman's review; section below |
| 3–5 | not started | — | |

Prepared code ≠ completed run ≠ verified evidence. 1A becomes verified only after the agent checks the sealed
`reports/v3/stage_01/job_<id>/` and snapshots it to `reports/v3/stage_01/verified_job<id>/`.

## Identities

- git HEAD `28ccdd4`; all V3 files are new and uncommitted (nothing committed in this session). The working tree had
  five deleted V1/V2 prompt files before this session; they were left as found.
- `configs/pilot_v3.yaml` sha256 `a94a6dc1…` (with the `stage02b` section; `be4d068f…` for the 2A job,
  `811974b5…` for the 1B job, `b9a71342…` for the 1A job); pinned V2 config `configs/pilot_v2.yaml` sha256 `3c6ba1b6…` (checked on load).
- Source: `reports/v2/physical_transfer/job_62941819`: plan fingerprint `35c51018…`, readout protocol `a323ba71…`,
  trajectory inventory `4caa9b38…`, `family_weights.npz` sha256 `9d742967…` (2001 × 7, row 0 all ones).
- Metric version `v3-metrics-1`; `metric_spec` fingerprint `4b2ac82c…`; primary estimand `frame_balanced__linear`.
- Stage 2C freeze r1: `reports/v3/stage_02c/freeze_r1/SHA256SUMS` sha256 `d03991cd…`; `readout_proposal.json`
  sha256 `f1dee4d4…`. Stage 3A must pin the `SHA256SUMS` digest.

## Implemented in session 1 (files)

- `configs/pilot_v3.yaml`: V3 roots, read-only V1/V2 roots, Stage 1 matrix, locked metric settings, panels, budget.
- `src/dinoexplora_pilot/v3/`
  - `common.py`: config loader and `V3Roots.guard` (refuses V1/V2 roots, outside paths, symlink escape); atomic writes.
  - `metrics.py`: strength weights and estimands, IR-AP and ranked curves under family multiplicities, threshold
    curves, distance-ordered (paper-aligned) matcher, strata, localization, `A_int` (applicable only with a strength
    head), and `specification`.
  - `scoring.py`: per-frame V2 decode and matchers (2 px, calibrated 0.05 Å⁻¹, distance-ordered, sweep); per-partition
    metrics with draws.
  - `fixtures.py`: 95 hand-computed fixtures.
  - `stage01.py`: the Stage 1A action (identities, inventory, calibration, replay, parity, head-study cross-check,
    canonical Parquet evidence, summary, contrasts, report, resume receipts).
  - `report.py`: notebook loaders and figures.
  - `__main__.py`: `python -m dinoexplora_pilot.v3 {fixtures,reevaluate}`.
- `notebooks/v3/DINOv3_V3_Intensity_Aware_SSL_Assessment.ipynb`: master notebook with quick start, replay mode and
  Sections 1–4 from saved evidence (5–10 marked PENDING).
- `verification/v3_check_stage01.py`: independent checker (`python -I`, numpy/pandas/pyarrow/scipy only).
- `slurm/v3_stage01_reevaluate.sbatch`: scoring → notebook (replay) → checker → seal; failure propagates.
- `tests/test_v3_metrics.py`: fixtures, guards, contrasts, composite, conclusion changes, parity, checker independence.
- `prompts/v3_stage01_session_prompt.md`: handoff for the verification session.

## Agent checks run (login node, CPU only, `CUDA_VISIBLE_DEVICES=`)

- ruff clean on `src/dinoexplora_pilot/v3`, `verification/`, `tests/test_v3_metrics.py`. pytest `tests/test_v3_metrics.py`: 8 passed.
  Fixtures: 95/95 PASS.
- Offline dry run of one partition through the production scorer, from the head-study export (original encoder, clean,
  with coordinates; no DINO, no GPU; 60 s on 8 processes). Against archived job 62941819 original/clean: 992,241
  events with float32 scores bitwise equal, ranked flags, frame counts, AP 0.11347009793844617 and all 2,001 AP draws
  equal. Head-study cross-check PASS. Raw equal-weight IR-AP = AP and raw equal R_I = count recall exactly.
  - *Preview only (the job recomputes it):* original/clean has frame-balanced IR-AP 0.2212 and frame-balanced R_I@0.5
    0.5638, against count recall 0.4138. Precision@0.5 is 0.125 (1,395 FP/frame). Top-10 recall is 0.780 and
    weakest-quarter recall 0.319. AP at 0.05 Å⁻¹ (2.5 px) is 0.1826.
- Mock 30-partition job in scratch (copies of that partition). This exercised summary/REPORT, the notebook replay (no
  errors, 20 figures) and the checker. The checker passed original/clean with zero reconstruction difference and 5/5
  dense rematches, and correctly failed the 29 mismatched copies (141 s).
- Not run by the agent: GPU replay, DINO forward passes, physical-condition inputs, the 29 other partitions.

## Attempt log

- 2026-12-15, job 63277464 (nid001365): FAILED after 2 m 43 s, before any partition was scored. Fixtures 95/95 and inputs
  passed. `V3-01A-calibration` failed 0/18 because `calibration_audit` compared the manifest step with
  `.eq(0.02)`. The archive stores `q_step_inv_A = 0.019999999999999997` (a float mean of `np.diff(qx)`, 1 ulp low).
  The file axes passed 18/18. Fixed: `np.allclose(..., atol=1e-9)`, the same tolerance as the axis check.
  The fix changes the `v3/stage01.py` hash in the plan, so `job_63277464/` cannot be resumed. Leave it as the failure
  record and submit a fresh run (below).
- 2026-12-15, job 63278370 (nid002129): scoring PASSED. All 8 engineering checks passed, with parity on 78/78
  partitions (30 primary + 24 u250 + 24 archived; scoring 41.2 min, 30 s median per partition, evidence 1.34 GB, above
  the 0.6 GB estimate). The replay notebook then FAILED in the panel cell. `report.fig_panel` read `panel_heatmaps.npz`
  by frame ID with `/`, but `_save_partition` stores the keys with `|`. Fixed in `report.py`. Agent CPU check on a
  temporary copy (deleted afterwards): the notebook then ran clean (16 cells, 20 figures, 0 errors), and the
  independent checker passed every check in 156 s (780 file digests, 30/30 primary partitions, 3,808 contrast
  rows, max |diff| 0). `v3/report.py` is hashed into the plan, so this folder cannot be resumed either. Keep it as
  the record and submit a fresh run (expected ≈ 48 min: ≈ 2.5 min inputs, 41 min scoring, < 1 min notebook,
  ≈ 3 min checker).
- 2026-12-15, job 63282574 (nid001097): COMPLETED in 42 m 41 s. Exit 0, all 8 engineering checks PASS (78/78
  partitions in parity), independent checker PASS in 97 s, folder sealed (918 files).
- 2026-12-15, job 63290017 (Stage 1B): COMPLETED in 1 h 20 min; verified (section below).
- 2026-12-15, job 63313377 (Stage 2B, nid003365): FAILED after 25 min 45 s, in the independent checker only.
  - `represent` passed all 8 V3-2B checks in 19.8 min:
    - inputs ~2.5 min; encoder passes 87 s (original) and 57 s each;
    - layer heads ~20 s; scoring 117 tasks in 11.7 min;
    - peak GPU memory 6.4 GB, host 12.2 GB, evidence 0.84 GB.
  - The notebook ran with 0 errors and exported all 11 figures.
  - The checker passed 35/36 checks in 248 s. It failed `layer identities (production)`, which expected
    3·B + 1 + B = 17 rows; production correctly writes 3·B + 1 = 13 (B token, 1 export, B mean-map and B AP rows).
    All 13 rows pass, with token, mean-map and AP differences of exactly 0. The smoke run could not catch this
    because its identity table was a 2-row stand-in.
  - Fixed in `verification/v3_check_stage02b.py`: the checker now requires exactly that row set. The checker is not
    in the plan fingerprint, so the run resumes: every step is reused from its 9 receipts, then the summary,
    notebook and checker re-run. The first run's timings stay in `slurm_63313377.out`; `resources.json` is
    rewritten by the resume.
- 2026-12-15, job 63316669 (Stage 2B resume of 63313377, nid001056): COMPLETED in 6 min 31 s, exit 0. `represent`
  reused all 9 receipts (0.5 min). The notebook ran with 0 errors; the independent checker passed 36/36 in 240 s;
  folder sealed (286 files). Verified (section below).
- 2026-12-15, job 63305208 (Stage 2A, nid001169): COMPLETED in about 18 min. `diagnose` took 15.1 min, with replay
  49 s over 30 partitions. The notebook took under 1 min, the checker 137 s. Exit 0, all 10 engineering checks PASS,
  the independent checker 29/29, folder sealed (240 files). Verified (section below).

## Stage 1A verified result (job 63282574)

Verified by the agent on 2026-12-15 from the sealed folder only. Snapshot: `reports/v3/stage_01/verified_job63282574/`
(job files, `job_SHA256SUMS`, the job's `independent_check/`, and `agent_checks/`; 923 files, new `SHA256SUMS`,
read-only).

- Job checksums: 918/918 OK. The job's no-import checker passed every check: fixtures, digests, identities, 30/30
  partition reconstructions with dense rematches, composite, 3,808 contrast rows and the notebook.
- Agent recomputation (`agent_checks/agent_recompute_stage01.py`, numpy/pandas only, `python -I`): from the raw
  candidate/match/reference Parquet of all 30 primary partitions, AP and tp/fp/fn equal the V2 `result.json`
  (|dAP| ≤ 1e-9). IR-AP, R_I, precision, FP/frame and strong/weak/top-10 recall equal `scores.csv` (max |diff|
  3.5e-15). The physical composite and the three primary contrasts (3 metrics each) rebuilt from `draws.npz`
  equal `contrasts.csv` to 1e-9.

Physical-challenge composite at u500 (2 px; IR-AP and R_I are frame-balanced linear):

| Model | AP | IR-AP | R_I@0.5 | Precision@0.5 | FP/frame | Strongest-10% recall | Weakest-quarter recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 0.10653 | 0.21123 | 0.54988 | 0.12175 | 1383.6 | 0.6224 | 0.3048 |
| Physical s0 | 0.10743 | 0.21167 | 0.54648 | 0.12227 | 1363.2 | 0.6193 | 0.2980 |
| Physical s1 | 0.10722 | 0.21121 | 0.54640 | 0.12222 | 1364.0 | 0.6192 | 0.2982 |
| Poisson s0 | 0.10771 | 0.21194 | 0.54669 | 0.12232 | 1363.5 | 0.6195 | 0.2984 |
| Poisson s1 | 0.10737 | 0.21118 | 0.54652 | 0.12228 | 1363.9 | 0.6194 | 0.2986 |

Paired contrasts (seed mean, 95% whole-family interval over 2,000 draws, conditional on seeds 0 and 1):

| Contrast | IR-AP | AP | R_I@0.5 | Weakest-quarter recall | FP/frame |
|---|---|---|---|---|---|
| physical − original | +0.00021 [−0.00257, +0.00165] | +0.00080 [−0.00060, +0.00158] | −0.00344 [−0.00842, +0.00005] | −0.00668 [−0.01087, −0.00218] | −20.0 [−36.1, −2.2] |
| Poisson − original | +0.00033 [−0.00273, +0.00202] | +0.00101 [−0.00045, +0.00181] | −0.00328 [−0.00866, +0.00047] | — | −19.9 [−37.2, −1.1] |
| physical − Poisson | −0.00012 [−0.00060, +0.00028] | −0.00021 [−0.00035, −0.00006] | −0.00017 [−0.00054, +0.00031] | −0.00041 [−0.00093, +0.00042] | −0.1 [−1.4, +1.2] |

Decision under the locked hierarchy: **NO_MEANINGFUL_GAIN** for this protocol (H0 block-2 50-epoch heads, early
u500 encoders, 7 open development families, physical composite). The physical − original IR-AP interval lies
entirely below the +0.010 target, and the seed differences are not both positive. There is no intensity-recall gain
(planning +0.03). Guards hold: AP does not degrade, and weakest-quarter recall falls by 0.007, inside the −0.03
margin. Physical views add nothing over matched Poisson.

- Reading versus AP: the headline conclusion does not change. Both metrics show no meaningful gain. The new metrics add
  one pattern that AP hid: both adapted arms emit about 20 fewer false positives per frame (≈1.5%) and recover
  slightly fewer weak references (−0.007). Physical and Poisson show this equally, so it is an adaptation effect,
  not a physical-view effect. AP's small physical − Poisson deficit (−0.0002, interval below zero) does not hold
  under IR-AP (interval includes zero). 67 of 126 reading cells change in `conclusion_changes.csv`, all at effect
  sizes below 0.01.
- Intensity diagnostics: every model recovers strong peaks about twice as often as weak ones. Composite
  strongest-10% recall is ≈0.62 and weakest-quarter recall ≈0.30. R_I (0.55) is above count recall (0.40), and
  IR-AP (0.21) is about twice AP (0.11). The detector finds the strong peaks and misses mostly weak ones. Absolute
  performance is low under every encoder: precision 0.12 and ≈1,360–1,380 FP/frame at threshold 0.5.
- Caveats: exploratory retrospective metrics defined after the V2 result; I_ref is a potential-derived peak height,
  not calibrated intensity; intervals are conditional on 2 seeds and 7 families; H0 readout only.
- Evidence is 1.34 GB per job (estimate 0.6 GB); the three Stage 1A job folders together hold ≈2.7 GB plus the
  snapshot.

## Stage 1A launch command (done: job 63282574)

```
sbatch slurm/v3_stage01_reevaluate.sbatch
```

- Resources: account m5483_g, `gpu&hbm40g`, shared QOS, 1 A100 40 GB, 32 CPUs, 2 h limit.
- Estimate (V3 estimate, scaled from measured rates): about 10 min input loading and checks. Then about 1 min per
  partition: block-2 extraction, head, 16-process decode/matching (~12 s), metrics with 2,001 draws (~30 s, measured
  on CPU), parity and Parquet. That is about 30 min for the 30 primary partitions. The 4 u250 models (24 partitions)
  run only if measured time × 1.5 fits the 80-min scoring budget (likely). The 4 archived models are likely deferred
  to 1B. Then summary ~3 min, notebook ~2 min, checker ~3–5 min. Expected total 45–75 min, ≈0.75–1.25 A100-h.
  Evidence about 0.5–0.9 GB (~15 MB of Parquet per partition).
- Output: `reports/v3/stage_01/job_<id>/`, with `REPORT.md`, `stage.json`, `checks.csv` and
  `DINOv3_V3_Intensity_Aware_SSL_Assessment.executed.ipynb`. It also holds `figures/`, `independent_check/`
  (`checks.csv`, `partitions.csv`, `log.txt`), `slurm_<id>.out` and `SHA256SUMS` (sealed read-only on success).
  The Slurm log is at `reports/v3/stage_01/v3-stage01-reevaluate_<id>.out`.
- On failure the folder stays writable with a failure section in `REPORT.md`. Resume the identical registered run
  with `sbatch slurm/v3_stage01_reevaluate.sbatch <original_id>`; completed partitions are reused only under the
  same plan fingerprint.
- Iman returns: the job ID only. Submit with sbatch; do not re-run or save the executed notebook in VS Code.

## Stage 1A checks (done: all PASS in job 63282574)

`V3-01A-fixtures`, `-inputs` (identities, dose, labels, challenge manifest, family draws, 31,104,362 archived
candidates), `-calibration` (files + manifests), `-parity` (30/30 primary partitions: frame order/counts, float32
scores, ranked flags, AP and draws; preflight = original on all 6 conditions, stops on failure), `-crosscheck`
(original/clean vs head-study coordinates and ordinals), `-integrity`, `-consistency`, `-contrasts`; then the
independent checker (hand cases, digests, identities, 30 partition reconstructions with sampled draws, dense
rematch, composite, every contrast row, notebook).

## Stage 1A verification-session tasks (done)

Read `job_<id>/` (not live files). Confirm `exit_status`, the checker and the checks. Recompute a few summaries.
Report the five latest-model rows (AP, IR-AP, R_I, precision, FP/frame, strong/weak recall) with paired intervals,
and whether the reading changes from AP. Give a plain-language decision. Under the locked hierarchy, a +0.010 IR-AP
gain is needed to advance; an interval below it means NO_MEANINGFUL_GAIN for this protocol; spanning both means
INCONCLUSIVE. Snapshot to `verified_job<id>/` with the checker log. Then stop and wait for `continue`.

## Stage 1B verified result (job 63290017)

Verified by the agent on 2026-12-15 from the sealed folder only. Snapshot: `reports/v3/stage_01b/verified_job63290017/`
(job files, `job_SHA256SUMS`, the job's `independent_check/`, and `agent_checks/`; 1,644 files, new `SHA256SUMS`,
read-only).

- Run: COMPLETED, exit 0, 1 h 20 min (scoring 67 min at 27.5 s median per fit; checker 11 min); evidence 2.2 GB.
  Slurm MaxRSS of the scoring step was 7.2 GB; `resources.json` reports 2.07 GB because it measures the main process
  only (`RUSAGE_SELF`). The log banner's "8 CPUs" is `nproc` under `OMP_NUM_THREADS=8`; Slurm allocated 32.
- Job checksums: 1,638/1,638 OK. All 8 V3-01B checks PASS. The no-import checker passed 24/24:
  - 145/145 fit reconstructions with archive parity and rematches;
  - 255/255 contrasts (17,340 rows) rebuilt with diff 0, AP rows equal to the archive within 6.9e-18;
  - 5/5 identities, the derived tables, and the notebook (0 errors, all 9 figures).
- Agent spot checks (`agent_checks/agent_check_1b.py`, numpy/pandas only, `python -I`): 32/32 PASS.
  - Two fits were recomputed from the raw Parquet tables: `head_study/physical_s0/spatial_early/e050` and
    `stage_05/job_62884692/core-f63-p63-u2000-global-physical-s1/u002000`. For both, tp/fp/fn and AP equal the
    archived `result.json`, and frame-balanced IR-AP and R_I@0.5 equal `scores.csv` (|diff| ≤ 3e-16).
  - Four contrasts were rebuilt:
    - head study: SSL − original and physical − Poisson at spatial_early e50;
    - Stage 5 job_62884692 fixed_2000: physical global − Poisson global, and physical global − pretrained.
  - For each, the archive's own pairing reproduces the archived AP row. The same pairing applied to
    `partitions/*/draws.npz` equals `contrasts.csv` for AP, IR-AP and R_I@0.5 (to 1e-12).
- Coverage: 145/145 fits (head study 45, Stage 5 100) and 255/255 registered contrasts; no row skipped. These
  archives hold clean frames only.

**Decision: NO_MEANINGFUL_GAIN. The 1A conclusion stands.**

Conventions: 2 px; IR-AP and R_I@0.5 are frame-balanced linear; values are seed means with 95% whole-family
intervals, read against 0 and the +0.010 planning delta.

The head study uses development-selected encoders, so it is not independent evidence. SSL − original, IR-AP:

| Readout | Views | 5 epochs | 20 epochs | 50 epochs |
|---|---|---|---|---|
| linear_early (H0) | physical | +0.0039 [+0.0013, +0.0079] | +0.0025 [−0.0000, +0.0051] | +0.0047 [+0.0012, +0.0083] |
| linear_early (H0) | Poisson | +0.0026 [+0.0008, +0.0054] | +0.0009 [−0.0014, +0.0031] | +0.0029 [+0.0001, +0.0055] |
| spatial_early | physical | +0.0017 [−0.0026, +0.0102] | −0.0004 [−0.0079, +0.0072] | +0.0081 [−0.0009, +0.0184] |
| spatial_early | Poisson | +0.0047 [+0.0004, +0.0113] | +0.0039 [−0.0057, +0.0135] | −0.0032 [−0.0096, +0.0022] |
| spatial_early_late | physical | −0.0038 [−0.0106, +0.0235] | −0.0001 [−0.0123, +0.0232] | −0.0117 [−0.0373, +0.0028] |
| spatial_early_late | Poisson | −0.0042 [−0.0114, +0.0223] | +0.0087 [−0.0045, +0.0266] | −0.0007 [−0.0186, +0.0078] |

- **H0:** every interval lies entirely below +0.010, so the reading is NO_MEANINGFUL_GAIN at 5, 20 and 50 epochs.
  - AP changes by +0.0002 to +0.0015.
  - R_I@0.5 is slightly lower (−0.0011 to −0.0035); 5 of 6 intervals lie below zero.
- **Physical − Poisson under H0:** IR-AP +0.0013 [+0.0004, +0.0026], +0.0016 [+0.0007, +0.0024] and +0.0018
  [+0.0004, +0.0034], with both seeds positive. This is a small, consistent edge of about a sixth of the planning delta.
- **The archive's registered primary** (spatial_early_late, e50, physical):
  - AP −0.0097 [−0.0172, −0.0025];
  - IR-AP −0.0117 [−0.0373, +0.0028];
  - R_I@0.5 −0.0334 [−0.0561, −0.0093].
- **8 wide spatial-readout cells:** their intervals span +0.010, so each is individually inconclusive. None has an
  estimate ≥ +0.010 with an interval above zero.
  - These readouts reach only 0.086–0.177 IR-AP, against 0.221 for original H0 at 50 epochs. No follow-up is
    proposed; readout choice is Stage 3 work.
  - spatial_early e50 physical − Poisson is +0.0113 [+0.0011, +0.0212] with both seeds positive. Its physical −
    original step is not met, however (+0.0081 [−0.0009, +0.0184]).

Stage 5 fixed-update cells: 48 IR-AP cells, covering physical − pretrained and physical − Poisson × global and
global+patch × 21 and 63 families × 500- and 2000-update schedules, at every milestone.

- Every IR-AP upper bound is below +0.010, so every protocol reads NO_MEANINGFUL_GAIN. The largest upper bound is
  +0.0053 (21 families, 2000-update schedule, u2000, patch − pretrained).
- Versus pretrained:
  - physical global − pretrained is negative in all 12 cells, and 6 intervals lie below zero;
  - physical patch − pretrained ranges from −0.0002 to +0.0025, and no interval lies above zero.
- Physical − Poisson: 7 cells at 1000–2000 updates lie above zero (+0.0010 to +0.0019); 3 early cells lie below zero.
- R_I@0.5 versus pretrained is negative in all 24 cells, with 14 intervals below zero. It falls with longer training,
  reaching −0.0047 at u2000. This is at the historical fixed 0.5 score threshold, not at matched precision.
- The development-selected checkpoint and trajectory rows are kept separately in `contrasts.csv`; none changes this
  reading.

AP versus IR-AP:

- IR-AP never reverses the sign of an AP reading. 60 of 255 IR-AP readings differ from AP:
  - 55 move toward positive: 21 from "includes zero" to "above zero", and 34 from "below zero" to "includes zero";
  - 5 move the other way.
- Over the six tracked metrics, 782 of 1,530 readings differ. Most come from operating-point metrics: FP/frame 168,
  weakest-group recall 150, precision 149, R_I@0.5 137, top-10 recall 118.
- Rankings: AP and IR-AP pick the same top fit in 13 of 21 groups (median Kendall τ 0.89). At 1000 and 2000 updates of
  the 63-family 2000-update schedule, AP ranks the pretrained encoder first, while IR-AP ranks global+patch physical
  seed 1 first (0.2107 vs 0.2087).

Plain-language reading. Intensity weighting tilts the archived comparisons slightly toward the adapted encoders and
toward physical views, by about 0.001–0.005 IR-AP. That is far short of the +0.010 needed to advance. Every archived
protocol whose interval is narrow enough lies below the target; the remaining wide cells come from low-scoring spatial
readouts.

Caveats:
- retrospective and exploratory;
- clean development frames only, 7 families and 2 seeds;
- I_ref is a potential-derived peak height, not calibrated intensity.

## Stage 1B implementation (2026-12-15; run as job 63290017)

### Scope

The inventory is enumerated from the archive folders; nothing is selected by the new metrics.

- **Head study, job 62923659: 45 fits.** 5 encoders: original, plus physical s0/s1 and Poisson s0/s1, which are the
  development-selected checkpoints of Stage 5 job 62840463. Each has 3 readouts (`linear_early`, `spatial_early`,
  `spatial_early_late`) fitted for 5, 20 and 50 epochs. There are 75 registered contrasts: SSL − original,
  physical − Poisson, head − linear_early, head − spatial_early, longer − preceding fit, and change in SSL gain
  versus linear head.
- **Stage 5, jobs 62821461, 62840463, 62879096, 62884692: 100 fits.** Every saved milestone of every run (21/63
  families, 500/2,000-update schedules, global or global+patch, physical or Poisson, seeds 0 and 1), plus each job's
  own step-0 fit; all use the 500-update `linear_early` head. There are 180 registered contrasts: fixed update,
  development-selected checkpoints, trajectory, family count and schedule.
- **Clean development frames only** (525 frames, 253,815 references); these archives evaluated no physical-challenge
  conditions. No GPU is needed: every fit already holds its post-NMS candidates with coordinates.
- No rows were deferred from 1A: job 63282574 scored all 78 physical-transfer partitions.

### Method

- The base is the verified 1A snapshot, pinned by the digest of its `SHA256SUMS`. It supplies the frames,
  calibration, canonical clean references, I_G edges and the family draws of job 62941819. Every archive's frames and
  references must equal the base exactly.
- Each fit is rematched by the Stage 1A `scoring.match_frame` on its archived float64 scores. The rematch must
  reproduce the archive exactly: scores and coordinates, ranked flags, A7 ordinals and distances, operating matches,
  frame counts, totals, AP and all 2,001 AP draws (atol 1e-9). Pretrained rows run first; a parity failure there
  stops the job (the preflight).
- Every V3 metric is computed with whole-family draws. Each registered contrast is rebuilt for every metric from the
  archive's own seed pairing, and its AP row must equal the archived contrast table. Selection labels are kept:
  development-selected encoders (head study), and fixed update, development-selected checkpoints or trajectory
  (Stage 5).
- Identities: head-study pretrained `linear_early` e050 equals 1A original/clean, and head-study pretrained
  `linear_early` e020 equals each Stage 5 job's step-0 fit, on all point metrics.

### Files (new or changed for 1B)

- `src/dinoexplora_pilot/v3/stage01b.py` (new): the `rescore` action.
- `scoring.py`: `assemble(..., score_dtype)`. The float32 default is unchanged; these archives use float64.
- `stage01.py`: evidence keeps the archive's score precision.
- `report.py`: Stage 1B loader and figures; `save` never writes into a sealed job.
- `__main__.py`: the `rescore` action.
- `configs/pilot_v3.yaml`: the `stage01b` section (base snapshot and digest, archives, expected counts, identities,
  workers).
- Master notebook: quick start for 1B, `V3_REPORT_DIR_1B`, the verified 1A decision in Section 1, new Section 4B
  (checks, parity, identities, tradeoff, strong/weak recall, head study by epoch, head-study and Stage 5 forests,
  Stage 5 trajectories, conclusion changes, rankings).
- `verification/v3_check_stage01b.py` (new): `python -I`, no production imports. It loads `v3_check_stage01.py` by
  path, re-enumerates the archive, and derives the contrast pairing independently.
- `slurm/v3_stage01b_rescore.sbatch` (new): rescore → notebook replay (1A from the sealed `job_63282574`, 1B from this
  job) → checker → seal.
- `tests/test_v3_stage01b.py` (new, 8 tests); `prompts/v3_stage01b_session_prompt.md` (new).

### Agent checks (login node, CPU only, `CUDA_VISIBLE_DEVICES=`)

- ruff clean. pytest `tests/test_v3_metrics.py` and `tests/test_v3_stage01b.py`: 16 passed. Fixtures: 95/95.
- Archive audit:
  - Both archives' references are bitwise equal to the 1A clean references.
  - Every Stage 5 `family_weights.npz` equals job 62941819's.
  - The head-study pairing rule reproduces all 75 archived contrasts (max diff 6.9e-18).
  - The Stage 5 archived terms reproduce all 540 archived rows.
- Smoke run of the production path on 11 real fits: 6 head study, plus 5 Stage 5 fits from job 62821461. The scratch
  copy under `outputs/runs/v3/` was deleted afterwards.
  - All 8 V3-01B checks PASS: 11/11 parity; identities 2/2 equal over 88 metrics (diff 0); 7/7 rebuilt contrasts
    equal the archive (diff 0).
  - 7.2 min (33.6 s median per fit), 1.6 GB peak memory, 16 MB of evidence per fit.
  - Notebook replay: 26 s, 9 Stage 1B figures, no errors; the sealed 1A job was untouched.
  - Independent checker: PASS in 73 s, after one fix. A one-fit ranking group (it occurs only in the subset) has an
    undefined Kendall tau on both sides; NaN is now treated as equal to NaN.
- *Preview only (11 fits; the job recomputes everything):*
  - Head study, `linear_early` e050, SSL − original IR-AP: +0.0047 [+0.0012, +0.0083] physical and
    +0.0029 [+0.0001, +0.0055] Poisson.
  - Stage 5 job 62821461 u500, physical global − pretrained IR-AP: −0.0019 [−0.0035, −0.0002].

### Launch command (done: job 63290017)

```
sbatch slurm/v3_stage01b_rescore.sbatch
```

- Resources: account m5483_g, `gpu&hbm40g`, shared QOS, 32 CPUs, 3 h limit. The job holds one GPU but does not use
  it: the account is a GPU allocation and the shared QOS needs a GPU.
- Estimate, from the smoke measurements: inputs ~1 min; 145 fits × ~35 s ≈ 85 min; summary ~3 min; notebook ~1 min;
  checker ~15 min. Total ≈ 1.75 h. Evidence ≈ 2.3 GB.
- Output: `reports/v3/stage_01b/job_<id>/`. It holds `REPORT.md`, `stage.json`, `checks.csv`, `archive_inventory.csv`,
  `archive_parity.csv`, `identity_checks.csv`, `scores.csv`, `contrasts.csv`, `contrast_parity.csv`,
  `conclusion_changes.csv` and `rankings.csv`. It also holds `figures/`, `independent_check/`,
  `DINOv3_V3_Intensity_Aware_SSL_Assessment.executed.ipynb`, `slurm_<id>.out` and `SHA256SUMS` (sealed read-only on
  success). The Slurm log is at `reports/v3/stage_01b/v3-stage01b-rescore_<id>.out`.
- On failure the folder stays writable. Resume the identical registered run with
  `sbatch slurm/v3_stage01b_rescore.sbatch <original_id>`; completed fits are reused only under the same plan
  fingerprint.
- Iman returns: the job ID only. Submit with sbatch; do not re-run or save the executed notebook in VS Code.

### Job checks (done: all PASS in job 63290017)

- The eight engineering checks: `V3-01B-fixtures`, `-inputs`, `-references`, `-parity` (145/145), `-identity`,
  `-integrity`, `-consistency` and `-contrast-parity` (255/255).
- Then the independent checker:
  - hand cases, digests, the pinned snapshot and the inventory;
  - 145 fit reconstructions with archive AP and rematches;
  - every contrast row with its independent pairing;
  - identities, the derived tables, the notebook and the figures.

### Verification-session tasks (done)

Follow `prompts/v3_stage01b_session_prompt.md`.

- Read the sealed folder and spot-check one fit per archive and one contrast per archive.
- Report coverage. Report the head-study contrasts for each readout separately (development-selected encoders: not
  independent evidence). Report the Stage 5 fixed-update contrasts apart from the development-selected rows.
- Report whether AP and IR-AP rank the fits differently.
- Give a plain-language update of the retrospective conclusion.
- Snapshot to `verified_job<id>/`, update this file and stop.

### Open question for Iman (for later CPU-only jobs)

Stage 1B ran on the GPU account's shared slot with one GPU held idle (1 h 20 min). Is a CPU allocation available
(for example `m5483` on CPU nodes) for later CPU-only jobs?


## Stage 2A verified result (job 63305208)

Verified by the agent on 2026-12-15 from the sealed folder only. Snapshot: `reports/v3/stage_02/verified_job63305208/`
holds the job files, `job_SHA256SUMS`, the job's `independent_check/` and `agent_checks/`. It has 247 files, a new
`SHA256SUMS` (sha256 `deea0ca3…`) and is read-only.

- Run: COMPLETED, exit 0, ≈ 18 min on 1 A100 (peak GPU memory 1.27 GB, host 8.6 GB, evidence 0.33 GB). The banner's
  "8 CPUs" is `nproc` in the batch shell; the `srun` step had 32 CPUs and used 16 workers.
- Warnings in the log: only nbformat `MissingIDFieldWarning` and the kernel TCP notice.
- Job checksums: 240/240 OK. All 10 V3-02A/B checks PASS.
  - fixtures 113/113;
  - replay 30/30 partitions bitwise equal to the 1A candidates;
  - A7, inputs and targets 3150/3150;
  - alignment 90/90;
  - exact oracle AP = R = 1 in all 6 conditions;
  - 1,523,671 visibility rows;
  - controls equal the 1A draws, |diff| 0.
- Independent no-import checker: 29/29 PASS in 137 s.
  - 36 raw views rebuilt;
  - categories 30/30 own and 6/6 wrong-frame;
  - NMS sweep, mean maps and the raster oracle with 0 diffs;
  - control draws ≤ 3.3e-15;
  - `control_scores.csv`, `control_margins.csv` and `failure_summary.csv` rebuilt with 0 differing rows;
  - notebook: 0 errors, rendered from this job, 13/13 figures.
- Agent spot checks (`agent_checks/agent_check_2a.py`, `python -I`, CPU): 6/6 PASS.
  - Visibility by hand: three references per nominal angle on one clean frame, recomputed with pixel loops from
    `dataMeas`: aperture count and mean, annulus median, `snr_dose`. All equal `visibility.parquet`, worst relative
    difference 0.
  - The counted `snr_dose` equals the clean one on every row. The tag rule holds on all 1,523,671 rows.
  - One reference per error category (original head, clean) was traced through the 1A candidates, the replayed
    suppressed maxima and the 1A op matches, then re-categorized by hand: 8/8 agree.
  - The 4 mrad margin head − max(wrong frame, mean map) was rebuilt from `controls/*.npz`: 140 rows, |diff| 0.
  - The family resampling reproduces a saved `failure_summary.csv` interval exactly.
  - `agent_contrasts.csv` adds contrasts with 95% family intervals:
    - own minus wrong-frame shares;
    - recall by tag and by token boundary;
    - SSL − original;
    - tag shares;
    - strongest-group evidence by family;
    - token-boundary shares of TP and FP;
    - same-pixel coincidence with the mean map and the donor;
    - image FCN versus the head's chance controls.

**Decision: NO_REPAIR_NEEDED.** Alignment, matching, calibration and the oracle ceilings pass, so nothing must be
repaired before neural comparisons.

Bottlenecks ranked by measured evidence. Values are for the original head, clean frames and 2 px matching. Intervals
are 95% family intervals; k/7 counts single-family draws above zero.

| Rank | Bottleneck | Key evidence |
|---|---|---|
| 1 | no frame-specific content at 4 mrad, reduced at 2 mrad | IR-AP head − max(wrong frame, mean map): +0.345 [+0.251, +0.459] 7/7 (1 mrad); +0.131 [+0.076, +0.194] 7/7 (2 mrad); +0.001 [−0.025, +0.025] 3/7 (4 mrad) |
| 2 | low measured evidence for most references; strength inversion at 4 mrad | 69.4% [63.8, 72.6] low evidence; recall on them equals the donor frame's (+0.012 [−0.014, +0.034] 4/7) |
| 3 | permissive operating point: recall@0.5 is mostly chance coverage | 1,395 FP/frame, precision 0.125; the donor frame matches 32.5% of references (own 41.4%) |
| 4 | token-grid bias of the head's maxima (secondary) | 45% of FPs and 51% of TPs on token-boundary pixels vs 22% of eligible pixels |
| 5 | decoder, NMS, matching: not limiting | every oracle AP = R = 1; NMS 0 vs 3 px: IR-AP −0.003 |
| 6 | targets across optics, alignment: not limiting | 97% of references survive each view; misalignment detected 60/60 |

1. **Content at 4 mrad.** The head scores like a frame from another family.
   - Matched share, own − wrong-frame donor: +0.185 [+0.144, +0.249] (1 mrad), +0.073 [+0.048, +0.099] (2 mrad),
     +0.006 [−0.035, +0.050] 3/7 (4 mrad; 84,433 references).
   - Physical mean at 4 mrad: IR-AP margin −0.002 [−0.017, +0.014] 2/7.
   - The 4 mrad candidates still depend on the input: median 26% of primary candidates share a pixel with the mean
     map and 13% with the donor's candidates. They vary with the input but carry no reference-specific signal.
   - The clean-only image FCN beats its own wrong frame at 4 mrad by +0.087 [+0.040, +0.146] 7/7. Against the head's
     controls it is +0.041 [−0.028, +0.114] 4/7, which is unresolved.
   - Why 4 mrad recall is lower:
     - Overlap: the median spacing is 8.33 px at every angle, while the disk diameter is 5.1, 10.2 and 20.3 px. The
       spacing is below the diameter for 82% of references at 2 mrad and 97% at 4 mrad, and below the radius for 82%
       at 4 mrad.
     - The evidence share collapses: 0.247 [0.205, 0.321] at 1 mrad, 0.024 [0.015, 0.039] at 4 mrad. Spearman of
       I_ref vs measured contrast is 0.40 at 1 mrad and 0.07 at 4 mrad.
     - The disk template falls below the mean map (IR-AP 0.048 vs 0.079).
     - The chance level rises: the mean map's operating weighted recall is 0.390 at 1 mrad and 0.470 at 4 mrad.
2. **Measured evidence** (253,815 references).
   - Tag shares: low evidence 0.694 (0.579, 0.742 and 0.762 at 1, 2 and 4 mrad); evidence 0.122 [0.099, 0.167];
     mixed 0.184.
   - Recall, own vs donor frame:
     - evidence 0.786 vs 0.339, +0.448 [+0.380, +0.495] 7/7;
     - mixed +0.138 [+0.112, +0.168] 7/7;
     - low evidence 0.330 vs 0.318, +0.012 [−0.014, +0.034] 4/7.
   - The head's frame-specific recall therefore comes from the 31% of references with some measured evidence.
   - Strength inversion in the strongest-I_ref group:
     - evidence share 0.735, 0.409 and 0.109 at 1, 2 and 4 mrad (4 mrad family median 0.134, range 0.059–0.320);
     - low-evidence share 0.094, 0.386 and 0.446;
     - top 10 per frame at 4 mrad: 20.5% evidence.
   - In the hand-checked frames, positions and I_ref are identical at 1, 2 and 4 mrad (potential-derived labels).
3. **Operating point.** At threshold 0.5:
   - FP/frame is 1,395 [1,321, 1,462] and precision 0.125 [0.097, 0.158].
   - The 2–3 px coordinate category holds 30.8% of references (28.1% of I_ref) and sits at or below chance: own −
     wrong is −0.025 [−0.042, −0.007]. It is not a near-miss localization signal.
   - Below threshold: 3.6%.
4. **Token grid.** Token-boundary pixels are those whose row or column lies within 0.5 px of a 16 px edge.
   - FP enrichment there is 2.0 at every angle.
   - Frame-specific recall (own − wrong) is +0.066 [+0.038, +0.115] within 1 px of a boundary and +0.098 [+0.068,
     +0.130] away from one.
   - FPs are not enriched near the beam (1.1) or edge (0.6), nor at template-evidence sites (0.8–1.1).
5. **Decoder.**
   - The exact, exact-rounded (at 1 px), raster (3 px NMS) and offset oracles all give AP = R = 1 at 2 px.
   - The raster ceiling at 4, 5 and 6 px NMS is 0.9999, 0.9993 and 0.9977. At 8 px it is 0.874: 0.42 for spacing
     below 6 px and 0.48 for 6–7 px.
   - Head IR-AP is 0.2183 at 0 and 2 px, 0.2212 at 3 px, 0.2159 at 4 px and 0.2061 at 5 px.
   - Shares of references: NMS-suppressed 0.76% [0.67, 0.84]; competed 0.01%.
6. **Targets.**
   - Median shift 0.018 px and Spearman of I 0.999 in every physical view.
   - A wrong-depth swap changes template AP by +0.0001, as expected because positions do not depend on depth.

SSL heads. Matched share, SSL − original:

- −0.003 [−0.006, −0.001] overall;
- −0.007 [−0.011, −0.003] at 2 mrad;
- +0.002 [−0.002, +0.006] at 4 mrad.

The SSL heads' IR-AP content margins (head − max(wrong frame, mean map)) are within 0.0075 of the original's in
every cell. At 4 mrad they are 0.001–0.008 lower, and over every margin comparison the bound is 0.0101. No SSL
head changes a bottleneck.

Proposal for Stage 2B (proposal only; Iman decides):

1. Readout layers 2/5/8/11 and the bounded input-representation inventory, scored at 2 and 4 mrad by the content
   margin and split by evidence tag. Pair this with two-view test (c), different structures at the same detector
   coordinates. Together they show whether any layer or transform carries the 4 mrad content that block 2 lacks.
2. Patch-grid audit with padded 1/5/8/16 px translations: do maxima follow the content or stay on token-boundary
   pixels?
3. Defer decoder and NMS changes.

For 2C: keep the all-eligible-reference results and add predeclared evidence-stratified results (master prompt 6.4).

Caveats:

- Retrospective diagnostics on the seven open development families, which also selected the encoders.
- One dose.
- Tags mean "low evidence under this diagnostic". Under disk overlap the annulus includes neighbouring disks, so the
  4 mrad low-evidence share is partly a property of the diagnostic. The FCN's 4 mrad margin shows the image holds
  information the template proxy misses.
- I_ref is a potential-derived peak height.
- recall@0.5 is at the historical threshold.
- Spacing and overlap bins dominated by one or two families have intervals that reflect family membership.

## Stage 2A implementation (2026-12-15; run as job 63305208)

### Scope

Stage 2A answers master prompt Sections 6.1, 6.2 (oracles and decoder sweep) and 6.3 (controls) on the verified
Stage 1A partitions: five primary heads (original, physical s0/s1, Poisson s0/s1; H0 block-2 linear/pixel-shuffle,
50 epochs) × six conditions (clean, nominal_counted, defocus_p_B, defocus_m_C, astig_D, alpha105_E), 525 open
development frames each (7 families). It trains nothing and makes no SSL claim; it ranks the bottlenecks by measured
evidence. One sbatch job runs everything.

Deferred to **Stage 2B** (not started): the patch-grid audit (16×16 offset bias, padded 1/5/8/16 px input
translations), readout-layer dependence (blocks 2/5/8/11), the input-representation inventory and the paired two-view
feature diagnostic. **2C** (freezing the Stage 3 design) follows 2B.

### Method (one allocation, four resumable passes, receipts bound to the plan fingerprint)

1. **Replay (A100, inference only).** Each head's heatmaps on every condition. Every pre-NMS maximum, suppressed at
   the historical 3 px, must reproduce the 1A candidates bitwise (`V3-02A-replay`). The removed maxima are kept with
   the rank of their suppressor. Each head's **mean training heatmap** per (nominal angle, depth) cell (21 training
   families) is decoded per effective geometry.
2. **Measurement (CPU, 16 workers, one task per stack file).**
   - A7 recomputed from `dataPots` against every label digest.
   - Every model input rebuilt (clean plane, or the keyed counted realization at dose 3.78e6, seed 20261209) against
     the replay's input digest. Bitwise match is recorded; a fallback compares the float64 sum and a fixed
     random-sign sum (tolerance 0.1, above any 1-ulp drift).
   - Per reference: aperture signal (1.5 px) above the eligible annulus median (r_d+1 … r_d+3 px), expected Poisson
     SNR at the dose (`snr_dose`), realized SNR on counted frames, template robust z, nearest significant template
     maximum (z ≥ 3), nearest-reference spacing and overlap ratio (spacing / disk diameter), beam/edge/token-boundary
     distances. Tag: evidence (SNR ≥ 5 and a significant template maximum within 2 px), mixed (one), low_evidence
     (neither), meaning "low evidence under this diagnostic".
   - Template misalignment tests (swap, row/col shifts 3/5/8/16 px, wrong depth, wrong family, nominal view).
   - Oracles: exact, rounded, rasterized Gaussian target through the real decoder at NMS 3/4/5/6/8 px, and perfect
     subpixel offsets; tolerances 0.5/1/2 px.
   - False-positive context of the original head against all eligible pixels, and target survival (clean references
     with a one-to-one partner within 1 px in each physical view).
3. **Controls (CPU).** Light key metrics with whole-family draws, all angles and each angle: heads; the wrong-frame
   donor (frozen V2 derangement: another family, same angle, depth and effective α); mean training map; V2
   vacuum-probe template (rebuilt; clean equals the V2 export); V2 image-only FCN (clean, archived export) and its
   wrong frame. NMS sweep 0/2/3/4/5 px on the original head's actual pre-NMS maxima. Error category and flags of
   every reference: every head with its own candidates, and the original head with its wrong-frame donor (chance
   level).
4. **Summary.** Margins (head − wrong frame, − mean map, − max of both, − template, − FCN), failure summary (share of
   references, of `I_ref` and of frame-balanced weight per category, with intervals), recall by factor (spacing,
   overlap, depth, template z, tag, rank bin, angle, family), strength versus visibility, FP context, survival and the
   bottleneck table. `decision.json` is REPAIR if alignment or oracle checks fail, else PENDING for the agent.

Categories, in order (first wins): matched → competed (a primary candidate within 2 px went to another reference) →
below_threshold → coordinate (2–3 px only) → nms_suppressed → no_max_low_evidence / no_max_mixed / no_max_visible.
Flags: competing reference ≤ 4 px, near beam < 2 px, near edge < 4 px, token boundary < 1 px.

### Files (new or changed for 2A)

- `src/dinoexplora_pilot/v3/stage02.py` (new): the `diagnose` action.
- `src/dinoexplora_pilot/v3/diagnostics.py` (new): decoder sites and NMS, raw stacks, visibility proxies, categories,
  FP classes, oracles, light metrics, survival.
- `src/dinoexplora_pilot/v3/fixtures02.py` (new): 18 hand-computed Stage 2A fixtures (with the 95 metric fixtures:
  113 run first in the job).
- `stage01.py`: `load_inputs(..., keep_train=False)`; `keep_train=True` keeps the 1,575 training inputs for the mean
  maps. The default (1A/1B behavior) is unchanged.
- `report.py`: the Stage 2A loader and figures (categories, margins, decoder/oracles, factors, FP context, tags,
  strength-versus-SNR hexbins, pre/post-NMS panels).
- `__main__.py`: the `diagnose` action.
- `configs/pilot_v3.yaml`: the `stage02` section (base snapshot and digest, V2 exports, models, conditions, decoder
  sweep, locked visibility and category settings, misalignment, factors, workers 16).
- Master notebook: quick start for 2A, `V3_REPORT_DIR_2A`, Section 5 (checks and alignment, strength versus
  evidence, categories, margins, decoder and oracles, factors, FP context, NMS panels, survival, bottlenecks).
- `verification/v3_check_stage02.py` (new): `python -I`, no production imports; loads `v3_check_stage01.py` by path.
- `slurm/v3_stage02_diagnose.sbatch` (new): diagnose → notebook replay (1A, 1B from their sealed jobs) → checker →
  seal.
- `tests/test_v3_stage02.py` (new, 8 tests); `prompts/v3_stage02_session_prompt.md` (new);
  `reports/v3/stage_02/` (empty folder for the Slurm log).

### Agent checks (login node, CPU only, `CUDA_VISIBLE_DEVICES=`)

- ruff clean (`src/dinoexplora_pilot/v3`, `verification/`, the new tests). pytest `tests/test_v3_metrics.py`,
  `tests/test_v3_stage01b.py`, `tests/test_v3_stage02.py`: 24 passed. Fixtures 113/113 PASS.
- CLI path without a GPU (throwaway run ID, deleted afterwards): fixtures pass, then the run stops at the GPU check
  with a readable failure report.
- The checker's own decoder equals production on all 90 real 1A panel heatmaps (pre-NMS maxima, and the 3 px decode
  equals the 1A candidates) and on 200 plateau-heavy synthetic fields.
- Full-size head path, original/clean: all 7 light metrics equal the 1A draws (max |diff| 0).
- CPU smoke of passes 2–4 on 3 families × clean/nominal_counted/astig_D (original head; stand-in replay: no suppressed
  maxima, mean maps from 1A panel heatmaps), 142 s on 8 workers:
  - every check passes except `V3-02B-controls`, which must fail on a subset (its draws cannot equal full 1A draws);
  - A7 675/675, inputs 675/675 bitwise, targets 675/675; alignment 45/45 (template candidates equal the V2 export,
    224,524 candidates, |diff| 0; FCN rematch equals its export); exact oracle AP = R = 1.
  - Notebook replay against it (1A, 1B sealed jobs untouched): 29 code cells, no errors.
  - Independent checker: 38 s. Everything passes except the five checks a subset must fail (job status, production
    checks, locked settings, head draws versus 1A, figures not exportable outside `reports/v3`). Three planted
    faults (one category, one margin, one visibility value) are all detected.
- One fix found by the tests: the fallback input-moment check used index weights, which a 1-px roll of a random
  field moves by only 0.06. It now uses fixed random signs.
- *Preview only (smoke, 3 of 7 families, original head; the job recomputes everything, and these are not evidence):*
  - clean, share of references: matched 0.44 (wrong-frame donor 0.37), coordinate 0.31 (0.33), no maximum with low
    evidence 0.16 (0.16), below threshold 0.04. The donor's high "matched" share reflects ~1,900 candidates per frame.
  - Content margin IR-AP, head − max(wrong frame, mean map): +0.16 all angles, +0.37 at 1 mrad, −0.001 at 4 mrad.
  - Low-evidence share of references 0.63 (0.75 at 4 mrad); 25% of each frame's 10 strongest references at 4 mrad
    are low evidence. Spearman(I_ref, snr_dose) 0.25 (0.10 at 4 mrad).
  - FPs within 1 px of a 16-px token boundary: 45% of FPs, enrichment 2.0 over eligible pixels.
  - Raster-oracle ceiling at NMS 3 px: recall 1.000 (0.997 at 5–8 px). Target survival astig_D vs clean: 0.97.
  - The smoke's NMS sweep below 3 px is not informative (stand-in replay has no suppressed maxima).

### Launch command (done: job 63305208)

```
cd /pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
sbatch slurm/v3_stage02_diagnose.sbatch
```

- Resources: account m5483_g, `gpu&hbm40g`, shared QOS, 1 A100 40 GB, 32 CPUs, 2 h limit.
- Estimate: inputs with training frames ~4 min; replay ~1–2 min per model (5); measurement ~2–4 min; controls ~3–8
  min; summary ~3 min; notebook ~3 min; checker ~5 min. Total ≈ 35–50 min, ≈ 0.6–0.85 A100-hours. Evidence ≈ 0.5 GB.
- Output `reports/v3/stage_02/job_<id>/`: `REPORT.md`, `stage.json`, `decision.json`, `checks.csv`, `fixtures.csv`,
  `plan.json`, `provenance.json`, `resources.json`, `inputs.parquet`, `replay_parity.csv`, `replay/<model>/`,
  `receipts/`, `alignment_checks.csv`, `misalignment.csv`, `visibility.parquet`, `measurement/`, `oracle_limits.csv`,
  `oracle_by_factor.csv`, `decoder_sweep.csv`, `decoder_sweep_frames.parquet`, `control_scores.csv`,
  `control_margins.csv`, `controls/`, `failure_categories.parquet`, `failure_distances.parquet`,
  `failure_summary.csv`, `recall_by_factor.csv`, `fp_context.csv`, `strength_visibility.csv`, `target_survival.csv`,
  `bottleneck_evidence.csv`, `figures/` (13 Stage 2A figures), `independent_check/`, the executed notebook,
  `slurm_<id>.out`, `exit_status_<id>.txt` and `SHA256SUMS` (sealed read-only on success). Slurm log:
  `reports/v3/stage_02/v3-stage02-diagnose_<id>.out`.
- On failure the folder stays writable. Resume the identical run with `sbatch slurm/v3_stage02_diagnose.sbatch
  <original_id>`; completed steps are reused only under the same plan fingerprint (any `v3/*.py` change needs a fresh
  run).
- Iman returns: the job ID only. Submit with sbatch; do not re-run or save the executed notebook in VS Code.

### Job checks (done: all PASS in job 63305208)

- Ten engineering checks: `V3-02A-fixtures`, `-inputs`, `-replay` (30/30 bitwise), `-labels`, `-alignment`,
  `-oracles`; `V3-02B-visibility`, `-controls` (head draws equal 1A), `-categories` (matched counts equal 1A
  `tp_op_px2`), `-integrity`.
- Independent checker: receipts and pins; replay suppression and panel pre-NMS maxima; 36 sampled views from the raw
  stacks (identities, own counting, template, every proxy and tag); every category and flag (30 own tables + 6
  wrong-frame tables); NMS sweep; mean maps; raster and exact oracles; clean control draws; misalignment; template
  parity; head draws versus 1A; `control_scores.csv`, `control_margins.csv` and `failure_summary.csv` rebuilt; the
  notebook and figures.

### Verification-session tasks (done)

Followed `prompts/v3_stage02_session_prompt.md`: verify the sealed folder, spot-check, rank the bottlenecks by
measured evidence with denominators and intervals, snapshot to `verified_job<id>/`, update this file and stop. Stage
2B starts only after Iman's `continue`.


## Stage 2B verified result (job 63313377)

Verified by the agent on 2026-12-16 from the sealed folder only. Snapshot: `reports/v3/stage_02b/verified_job63313377/`
holds the job files (with both Slurm logs and exit statuses), `job_SHA256SUMS`, the job's `independent_check/` and
`agent_checks/`. It has 292 files (815 MB), a new `SHA256SUMS` (sha256 `0d6ba4cb…`) and is read-only.

- Runs:
  - First run, job 63313377 on 1 A100: production 8/8 PASS in 19.8 min (peak GPU memory 6.4 GB, host 12.2 GB,
    evidence 0.84 GB). The checker failed 35/36 on its own row-count bug.
  - Resume, job 63316669: COMPLETED in 6 min 31 s, exit 0, all 9 receipts reused. `resources.json` holds the
    resume's numbers; the first run's timings are in `slurm_63313377.out`.
- Warnings in the logs: only nbformat `MissingIDFieldWarning` and the kernel TCP notice.
- Job checksums: 285/285 OK. All 8 V3-2B checks PASS: fixtures 145/145; replay parity 525/525 frames for each of
  the 5 encoders on clean and counted; tokens of blocks 2/5/8/11 bitwise equal the V2 cache; layer identities 13/13.
- Independent no-import checker: 36/36 PASS in 240 s. It rebuilt every summary table with 0 differing rows and
  recomputed the token panel in float64. Notebook: 53 cells, 0 errors, rendered from this job, 11/11 `2b_*` figures.
- Agent spot checks (`agent_checks/agent_check_2b.py`, `python -I`, numpy/pandas, CPU, 20 s): 11/11 PASS.
  - Panel tokens by hand with per-token loops from `panel_grids_b02.npz` (original, block 2), for poisson,
    optics_same_field and translate_row_16. The donor comes from V2's derangement table and validity from the beam
    cut. Over 1,785, 1,785 and 1,673 valid tokens, the worst |diff| is 3e-8, with 0 top-1/xfam flips. The panel
    means equal the per-frame aggregates (420 groups).
  - Translation tracing by brute force (first 100 base primary maxima, radius 1 px): row_8 and row_16 525/525
    frames equal `response.csv`.
  - Layers: head and wrong-frame clean AP equal V2's `control_metrics.csv` at blocks 2/5/8/11 (|diff| ≤ 1.4e-17).
    All 1,680 `layer_margins.csv` rows were rebuilt from `scoring/` (physical mean built per draw, plus the block-2
    contrasts) with |diff| 0 and the same families-positive counts.
  - Offsets: primary, TP and FP counts of the original head on clean frames, from the 1A candidate and op_px2 match
    tables, all and per angle: 12 vectors of 256, 0 difference (837,303 primary; 105,019 TP).

**Decision: PRIORITIZE_READOUT.** Master prompt 6.3 rule: the tokens differ by specimen and pass the position
controls, but no readout beats the wrong-frame and mean-map controls at 4 mrad. 2C should target the readout first,
then observability, not the SSL objective or the input transform. Nothing must be repaired.

Values are for the original encoder, clean frames and 2 px matching. Intervals are 95% family intervals; k/7 counts
single-family draws above zero. xfam is cross-family retrieval among the 7 frames of an (angle, depth) cell (chance
0.143).

| Rank | Bottleneck | Key evidence |
|---|---|---|
| 1 | sub-token readout of block-2 tokens at 4 mrad; maxima tied to the 16 px grid | head − max(wrong, mean) IR-AP at 4 mrad −0.011 [−0.042, +0.012] 1/7, while the same tokens give Poisson xfam 0.978 [0.970, 0.986]; 8 px shift at 4 mrad: 28% of maxima follow, 37% stay |
| 2 | deeper blocks with the archived affine readout: mean-map level | blocks 5/8/11 margin −0.009, −0.012, −0.017 (all angles; 1–2 of 7), yet their token content margins exceed block 2's |
| 3 | low measured evidence and overlap at 4 mrad (2A) | Spearman(I_ref, linear contrast) 0.07; 76% low evidence; frame-specific recall only on evidence and mixed references |
| 4 | input representation: not limiting | ceiling share 0; Spearman(window, linear contrast) 0.94–0.99 |
| 5 | SSL objective: not limiting at this readout | SSL − original on block-2 nuisance xfam ≤ 0.013; shift effects ≤ 0.0042 IR-AP |

1. **Readout at 4 mrad.** Content margin (IR-AP, head − max(wrong frame, mean map); 84,693, 84,689 and 84,433
   references at 1, 2 and 4 mrad):
   - block 2: +0.330 [+0.237, +0.447] 7/7, +0.122 [+0.055, +0.199] 7/7, −0.011 [−0.042, +0.012] 1/7. Counted
     frames give −0.010 at 4 mrad and the physical mean −0.006 [−0.027, +0.009] 2/7.
   - Recall, own − wrong, at 4 mrad:
     - evidence +0.127 [+0.086, +0.174] 7/7 (2,042 references);
     - mixed +0.063 [+0.020, +0.111] 6/7 (18,076);
     - low evidence −0.022 [−0.055, +0.015] 2/7 (64,315).
   - The same block-2 tokens are frame-specific at 4 mrad (xfam):
     - Poisson 0.978 [0.970, 0.986] 7/7 (evidence tokens 1.000, background 0.948 [0.915, 0.977]);
     - astigmatism 0.902; counting 0.869 [0.813, 0.918]; optics_same_field 0.812 [0.785, 0.847].

     Poisson content margin 0.043 [0.036, 0.050] 7/7 (evidence 0.106, background 0.022).
   - Grid tying of the head's maxima (first 100 primary per frame, 525 frames, 1/2/4 mrad):
     - 8 px rows: follow 0.52/0.35/0.28, stay 0.16/0.27/0.37;
     - 8 px columns: follow 0.50/0.28/0.23, stay 0.20/0.33/0.43;
     - 5 px: follow 0.53–0.68;
     - 16 px: follow 0.992–0.995.
   - Median map correlation, content-following vs position-locked: 1 px 0.81 vs 0.88–0.89; 8 px 0.43–0.45 vs
     0.30–0.40; 16 px 0.99 vs 0.32–0.36.
   - Token-boundary share: eligible pixels 0.224; references 0.309 [0.211, 0.454]; primary 0.459 [0.448, 0.468];
     first 100 0.639 [0.599, 0.677] (4 mrad 0.708); TP 0.508; FP 0.452. The 16 training-defined top offsets hold
     0.359 [0.320, 0.396] of primaries (uniform 0.0615). Wrong-frame recall is also highest on boundary pixels
     (0.482 vs own 0.529 within 0.5 px; at 4 mrad 0.513 vs 0.497).
   - Shift minus unshifted IR-AP at 4 mrad: row_5 −0.025 [−0.056, −0.006] 1/7, row_8 −0.017 [−0.039, −0.003],
     col_8 −0.015 [−0.036, −0.001]. Whole-token shifts change it by at most 0.0034. FP/frame rises by +8 to +39
     under every shift; the interval is above zero in 28 of 32 shift × angle cells.
   - Why: at 4 mrad a disk spans 1.27 tokens and the median spacing is 8.33 px (0.52 tokens), so one token holds
     several references. A per-token linear head must place them all from one 384-d vector. 2A's pixel-resolution
     image FCN beats its own wrong frame at 4 mrad (+0.087 [+0.040, +0.146] 7/7).
2. **Deeper blocks** (V2 affine heads, 20 epochs):
   - Content margin at all angles: block 5 −0.009 [−0.038, +0.006] 1/7; block 8 −0.012 [−0.050, +0.006] 2/7;
     block 11 −0.017 [−0.056, +0.005] 1/7. Minus block 2's at 1 mrad: −0.338, −0.330, −0.337 (all 0/7).
   - Clean AP: head 0.1093/0.0569/0.0565/0.0544 at blocks 2/5/8/11; per-cell mean map 0.0574/0.0568/0.0565/0.0557.
   - Evidence recall at 4 mrad, own − wrong: +0.029, +0.041, −0.021 (intervals include 0).
   - Their tokens carry more content: Poisson content margin at 4 mrad 0.064, 0.090, 0.099 (block 2: 0.043). This
     readout learns only the mean pattern from them.
3. **Observability** (from 2A, seen again in the measured pattern):
   - Spearman(I_ref, linear contrast) 0.40/0.13/0.07 at 1/2/4 mrad; against the window contrast 0.33/0.06/−0.004.
   - The median 4 mrad reference has window contrast −0.003.
4. **Input representation.**
   - The chain: log window, three identical channels (1.2e-7), native 256 × 256, 0.32 Å⁻¹ per token.
   - Ceiling share 0 everywhere. Floor share 0.4–0.5% clean; 23–24% counted (zero counts).
   - Median window value 0.017/0.059/0.149 at 1/2/4 mrad. No aperture clipping.
   - Spearman(window, linear contrast) 0.989/0.975/0.943 clean and 0.988/0.970/0.930 counted. The order loss is
     already in the linear pattern, so no transform comparison is proposed.
5. **SSL and position controls.**
   - Position-only controls pass. stay_row_16 top-1 0.020 [0.018, 0.022] at 4 mrad; translate_row_16 top-1 1.000.
   - The blank input's similarity is 0.654 [0.621, 0.693] (background 0.787, evidence 0.246).
   - shuffled_content top-1 0.194: a patch in a new context is rarely recognized.
   - SSL − original, block 2, over every nuisance pair and angle: xfam within 0.013, content margin within 0.015.
     Poisson xfam at 4 mrad +0.0053 [+0.0033, +0.0074] 7/7 for both arms; physical − Poisson-only −0.0000.
     optics_same_field xfam at 4 mrad: block 2 +0.003; blocks 5–11 −0.004 to −0.009.
   - The largest SSL changes:
     - block 11 counting content margin +0.053 [+0.045, +0.061] 7/7 (1 mrad, physical);
     - block-2 shuffled-content s_match −0.104 [−0.107, −0.101].
   - Token statistics (block 2): local variance 0.244 → 0.389–0.396; effective rank 53.8 → 48.8–50.0; Gram drift
     0.22–0.23 (block 11: 0.06–0.07).
   - Shift effects, arm − original: IR-AP within 0.0042, recall within 0.0073.

Proposal for Stage 2C (proposal only; Iman decides):

1. Freeze a small readout comparison on frozen encoders, with no new SSL:
   - the H0 linear head as baseline;
   - one sub-token readout that sees neighbouring tokens (a small convolutional upsampling decoder on block-2 tokens);
   - one that also takes blocks 5/8/11;
   - H0's 50 epochs each, on the original encoder and one SSL arm (both seeds);
   - 2A's pixel-resolution image FCN as the measurement-information control.
2. As a no-training check of grid tying, average H0 heatmaps over half-token (8 px) shifted inputs, undo each shift,
   and score with the same protocol.
3. Selection criterion: the 4 mrad IR-AP margin over max(wrong frame, mean map), with FP/frame. Report all-eligible
   and evidence/mixed/low-evidence results side by side (master prompt 6.4).
4. Keep the preprocessing, decoder, NMS and matcher unchanged; 2A found them not limiting.

Caveats:

- Retrospective diagnostics on the seven open development families, which also selected the encoders; one dose.
- V2's layer heads are 20-epoch affine heads, while H0 is the 50-epoch block-2 head. The deeper-block result holds
  for that readout only.
- Tags mean "low evidence under this diagnostic"; I_ref is a potential-derived peak height.
- A feature diagnostic does not replace the matched head endpoint. xfam measures frame specificity among same-cell
  frames, not sub-token disk localization. The panel tokens come from one depth (260 Å).
- The 1 px tracing cannot separate follow from stay (see Open issues); use the 1 px map correlations.
- Translation and boundary statistics use the historical decoder's integer-pixel candidates.


## Stage 2B implementation (2026-12-15; run as job 63313377, resumed as 63316669)

### Scope

Stage 2B answers the representation and readout parts of master prompt 6.2 and the paired two-view feature
diagnostic of 6.3:

- the patch-grid audit;
- readout-layer dependence;
- the input-representation inventory.

It runs on the verified Stage 1A partitions and the Stage 2A evidence tags: 525 open development frames (7 families),
six conditions. The models are:

- the five primary encoders (original, physical s0/s1, Poisson s0/s1), each with its 50-epoch block-2 H0 head;
- V2 Stage 2's archived affine heads on blocks 2/5/8/11 of the original encoder (20 epochs; V2 has no layer heads
  for the SSL encoders).

Inference only: no head is fitted, no encoder is trained, and there is no SSL claim. One sbatch job runs it all.
**2C** (the frozen Stage 3 design and `readout_proposal.json`) follows only after verification and Iman's `continue`.

Recorded choices:

- Translations are scored on clean frames.
- The SSL encoders' blocks 5/8/11 get feature statistics only, because no trained heads exist for them.
- Preprocessing is audited, not changed. A bounded transform comparison is proposed only if the audit shows severe
  loss; 2C decides.
- Teacher–student agreement (6.2) is not measured: 2B loads only the encoders Stage 1A scored.

### Method (one allocation, resumable passes, receipts bound to the plan fingerprint)

1. **Inputs and views (CPU).** The 1A clean and nominal-counted inputs, plus:
   - a second keyed count (`v3-stage02b-second-count`, same dose and seed);
   - the clean planes of the four physical views, checked for the same structure and depth, with defocus_p_B and
     m_C sharing their thermal field;
   - padded 1/5/8/16 px row and column shifts (fill = the model input of zero intensity, never wrapped);
   - V2's block shuffle (seed 0).

   Per-view moments are saved in `views.parquet`. The nominal views must equal the 2A input moments.
2. **Preprocessing audit (CPU).**
   - The exact chain: log window `clip(log1p(I/o)/log1p(L/o), 0, 1)` with o = 7.55e-5 and L = 2.02, three identical
     channels, ImageNet normalization, native 256 × 256, 16 px tokens = 0.32 Å⁻¹.
   - Floor and ceiling shares, window and linear quantiles, and histograms per condition and angle on eligible pixels.
   - Each reference's aperture contrast in the window domain (2A's aperture and annulus), with Spearman against
     `I_ref` and against 2A's linear contrast.
3. **Encoder passes (A100, one per primary encoder; tokens at blocks 2/5/8/11).**
   - *Replay*: H0 on clean and nominal-counted frames must decode to the 1A candidates bitwise.
   - *Training offsets*: H0's primary candidates on the 1,575 training frames define its top-16 sub-patch offsets.
   - *Translations*: each shifted heatmap is decoded on the shifted common support (eligible at p and at p + k e for
     every registered shift). The first 100 primary maxima are traced: *follow* means a maximum within 1 px of c + k e;
     otherwise *stay* means one within 1 px of c; else *neither*. Map correlations are recorded for follow and stay.
   - *Two-view features*: 20 pairs (`stage02b.pair_specs`):
     - identity;
     - optics on the same field (defocus_p_B vs m_C);
     - field plus optics, nominal vs each physical role;
     - Poisson (r1 vs r2) and counting (clean vs r1);
     - `stay_<shift>` (same detector token) for every shift, and `translate_{row,col}_16` (the token that holds the
       content);
     - shuffled content and shuffled position.

     Per valid token (float64 cosines):
     - `s_match`, compared with a donor frame (frozen V2 derangement: another family, same angle, depth and α);
     - `s_cellmax`, the best of the other 6 frames of the (angle, depth) cell, used for 7-way cross-family
       retrieval `xfam` (chance 1/7);
     - a keyed token derangement, and `s_blank` (the zero-intensity input: a position-only control);
     - `s_mean`, the cell's mean training input;
     - within-frame `top1` (chance 1/256), `margin_pos`, and `content_margin` = s_match − max(s_donor, s_mean).

     Strata: all, evidence-tagged reference tokens, reference tokens, background. There are also per-frame token
     statistics: effective rank, local variance, spatial-neighbour share, and Gram drift against the original.
     A 7-frame panel (4 mrad, 260 Å) saves every per-token value for 3 (encoder, block) pairs.
4. **Layer heads (A100, original encoder).** The V2 affine heads (block 2/5/8/11, e020), each with its mean training
   map per (angle, depth) cell decoded per effective geometry. Identities:
   - tokens equal the V2 feature cache (≤ 1e-4, plus a count of bitwise frames);
   - block 2 reproduces V2's exported candidates;
   - each mean map equals V2's (≤ 1e-5);
   - clean AP equals V2's `control_metrics.csv` (≤ 1e-6; verified on CPU for b02: 0.10931151035965064).
5. **Offsets (CPU).** 256-offset counts of references, eligible pixels and the 1A candidates (all, primary,
   first 100, TP and FP at the operating point). Shares on token-boundary offsets, on the training top-16 and on V2's
   published top-16, against the uniform share. Recall by distance to the nearest token boundary, from the 2A
   `matched` category, with TP distances.
6. **Scoring and summary (CPU, 16 workers).** Light key metrics with whole-family draws:
   - layer heads, wrong-frame donor and mean map; recall by evidence tag;
   - every translation on the common support, with the references moved with the content.

   The summary builds `layer_scores`, `layer_margins`, `layer_recall_by_tag`, the translation scores, contrasts and
   response, `patch_offsets`, `patch_offset_shares`, `boundary_recall`, `feature_diagnostics`, `feature_contrasts`
   (arm − original, physical − Poisson), `feature_stats` and `representation_evidence.csv` (Q1–Q4, Q6).
   `decision.json` stays PENDING for the agent.

Checks: `V3-2B-fixtures`, `-inputs`, `-preprocessing`, `-replay`, `-layers`, `-translation`, `-features`, `-integrity`.

### Files (new or changed for 2B)

- `src/dinoexplora_pilot/v3/stage02b.py` (new): the `represent` action.
- `src/dinoexplora_pilot/v3/representation.py` (new): shifts, supports, correspondences, strata, derangement, pair
  statistics, token statistics, offsets, displacement, map correlations, window inverse.
- `src/dinoexplora_pilot/v3/fixtures02b.py` (new): 32 hand-computed fixtures; the job runs 145 (with the 2A and
  metric fixtures).
- `__main__.py`: the `represent` action. `configs/pilot_v3.yaml`: the `stage02b` section (2A snapshot and digest,
  V2 layer heads with state digests, feature cache key, shifts, pairs, panel, patch, preprocessing, workers 16).
- `report.py`: the Stage 2B loader and 11 figures.
- Master notebook: quick start for 2B, `V3_REPORT_DIR_2B`, Section 5B (checks and identities, layers, patch grid,
  translations, input representation, features, evidence table). 2A is marked verified there.
- `verification/v3_check_stage02b.py` (new): `python -I`, no production imports; loads the 2A and 1A checkers by
  path.
- `slurm/v3_stage02b_represent.sbatch` (new): represent → notebook replay (1A, 1B, 2A from their sealed jobs) →
  checker → seal.
- `tests/test_v3_stage02b.py` (new, 14 tests); `prompts/v3_stage02b_session_prompt.md` (new);
  `reports/v3/stage_02b/` (empty folder for the Slurm log).

### Agent checks (login node, CPU only, `CUDA_VISIBLE_DEVICES=`)

- ruff clean (`src/dinoexplora_pilot/v3`, `verification/`, the V3 tests). pytest of the four V3 test files: 38 passed.
  Fixtures 145/145 PASS (32 Stage 2B).
- The tests check the checker's reimplementations against production on synthetic data, with exact or ≤ 1e-6
  agreement:
  - token validity, common supports, padded tokens, correspondences;
  - block permutation and token derangement;
  - model input, shifted and shuffled inputs, strata;
  - per-token pair statistics (three correspondence kinds) and token statistics;
  - translation tracing, the candidate-table round trip, TP distances.

  Two precision fixes came from these tests: similarities in float64, and `nn_spatial` in float64.
- Production views versus the checker on 3 frames from the raw stacks: all 15 views (r2 count, four clean physical
  views, 8 shifts, shuffle) agree to ≤ 7e-7 per pixel and ≤ 1e-3 in the moments (tolerance 0.1). Reference window
  contrast on the same frames, clean and counted: ≤ 5e-8 (tolerance 1e-5), clipped counts equal.
- CLI without a GPU (throwaway run ID, deleted afterwards): fixtures 145/145, then a readable failure at the GPU check.
- CPU smoke of the CPU passes (block 2; clean and nominal_counted; shifts 8/16 px; 4 workers; 428 s), using stand-in
  encoder outputs built from the 1A candidates:
  - offsets, scoring and summary ran;
  - translations PASS with 0 candidates outside the support;
  - a shifted copy of the candidates gives metric deltas of exactly 0;
  - the layer b02 clean AP equals the 1A original AP (0.11347009793844617);
  - integrity PASS.
  - The independent checker on it (153 s) passes every check the stand-ins allow: layer and translation draws
    (≤ 7.4e-15), tag recall, supports, TP counts, offsets from the 1A candidates, boundary recall, and all summary
    tables rebuilt with 0 differing rows. It correctly fails the stand-ins: receipts, H0-for-V2 layer identities,
    random view moments and training offsets, NaN window values, constant tracing rows, missing panel grids.
- Notebook replay against the smoke folder (1A, 1B, 2A from their sealed jobs, untouched; no figures saved): 0 errors.
  All 11 Stage 2B figures were rendered and inspected; three used synthetic inputs (histogram, window contrast,
  token panel). Fixes from that review: x limits, legends below the panels, panel titles.
- Not run by the agent: any DINO forward pass, the V2 layer heads, the real views, translations and features.

### Launch command (done: job 63313377, resumed as 63316669)

```
cd /pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
sbatch slurm/v3_stage02b_represent.sbatch 63313377
```

This is the resume of job 63313377 after the checker fix: same folder, all steps reused, about 10–15 min. The original
first submission was `sbatch slurm/v3_stage02b_represent.sbatch`.

- Resources: account m5483_g, `gpu&hbm40g`, shared QOS, 1 A100 40 GB, 32 CPUs, 2 h 30 min limit.
- Estimate ≈ 55–75 min (≈ 1.0–1.25 A100-hours):
  - inputs with training frames and views ~6 min; preprocessing ~2 min;
  - 5 encoder passes ~4–6 min each; layer heads ~5 min;
  - offsets ~1 min; scoring ~10–15 min; summary ~3 min;
  - notebook ~3 min; checker ~5–8 min.

  Evidence ≈ 1 GB.
- Output `reports/v3/stage_02b/job_<id>/`:
  - records and reports: `REPORT.md`, `stage.json`, `decision.json`, `checks.csv`, `fixtures.csv`, `plan.json`,
    `provenance.json`, `resources.json`, `receipts/`;
  - inputs and preprocessing: `views.parquet`, `preprocessing_audit.json`, `preprocessing_{stats,hist,contrast}.csv`,
    `reference_window.parquet`, `replay_parity.csv`;
  - per encoder, `encoders/<model>/`: `feature_frames.parquet`, `panel_tokens.parquet`, `panel_grids_bXX.npz`,
    `token_stats.parquet`, `train_offsets.csv`, `translation/`;
  - layer heads: `layers/`, `layer_identity.csv`, `layer_scores.csv`, `layer_margins.csv`,
    `layer_recall_by_tag.csv`;
  - scoring and translations: `scoring/`, `translation_{scores,contrasts,response}.csv`;
  - patch grid: `patch_offsets.csv`, `patch_offset_shares.csv`, `boundary_recall.csv`;
  - features: `feature_{diagnostics,contrasts,stats}.csv`, `representation_evidence.csv`;
  - `figures/` (11 Stage 2B figures), `independent_check/`;
  - job records: the executed notebook `DINOv3_V3_Intensity_Aware_SSL_Assessment.executed.ipynb`,
    `slurm_<id>.out`, `exit_status_<id>.txt`, `SHA256SUMS` (sealed read-only on success).

  The Slurm log is `reports/v3/stage_02b/v3-stage02b-represent_<id>.out`.
- On failure the folder stays writable. Resume the identical run with `sbatch slurm/v3_stage02b_represent.sbatch
  <original_id>`. Completed steps are reused only under the same plan fingerprint; any `v3/*.py` change needs a fresh
  run.
- Iman returns: the job ID only. Submit with sbatch; do not re-run or save the executed notebook in VS Code.

### Job checks (done: production 8/8 PASS; independent checker 36/36 after the resume)

- The eight V3-2B checks above. Replay parity must pass before any feature or translation is used.
- Independent checker:
  - receipts and pins (1A, 2A and V2 snapshots, V2 feature cache key);
  - nominal views against the 2A inputs;
  - sampled views from the raw stacks, plus window contrast;
  - layer identities, b02 export, AP versus V2, layer draws and tag recall;
  - translation supports, tracing, draws and TP counts;
  - the token panel recomputed in float64, feature aggregates and token statistics;
  - offsets, boundary recall and the preprocessing audit;
  - every summary table rebuilt, and the identity pair;
  - the notebook and the 11 figures.

### Verification-session tasks (done)

Followed `prompts/v3_stage02b_session_prompt.md`: verify the sealed folder, spot-check, rank the representation and
readout bottlenecks by measured evidence with denominators and intervals, snapshot to `verified_job<id>/`, update this
file and stop. Stage 2C starts only after Iman's `continue`.


## Stage 2C design freeze (r1, 2026-12-17; no job)

Master prompt 6.4, V3-02C: freeze a small Stage 3 detector design, training budget, comparison set and selection
criteria from the evidence, without new SSL. Done entirely from the verified 1A/1B/2A/2B snapshots and the V2
head-study and Stage 2 design archives, so no allocation was needed.

Folder `reports/v3/stage_02c/freeze_r1/` (sealed read-only, `SHA256SUMS` sha256 `d03991cd…`):

- `readout_proposal.json`: the frozen design. It covers heads, targets, losses, training, decoding, evaluation,
  controls, the selection rule, the strength endpoint, fixtures, checks, outputs, the 3A estimate, the 3B plan,
  deferrals, changes from the 2B proposal and caveats. Every claim cites evidence IDs.
- `design_evidence.csv`: 180 cited quantities, each with source file and digest. `design_sources.json` holds the
  digests of the 14 files read and each snapshot's `SHA256SUMS`.
- `design_evidence.py` (`python -I`, numpy/pandas) builds the table. It checks every file against its seal, checks
  the unsealed V2 head-study AP against the 1B inventory, and fails if the proposal cites an unknown ID.
  `design_evidence.log`: 180 rows, every cited ID present.
- `REPORT.md`: readable summary.

Evidence that decided the design:

- **The readout is the 4 mrad bottleneck** (2A/2B). See the Stage 2B section.
- **Two earlier spatial readouts overfit under V1's protocol**, which Stage 3 keeps:
  - head-study `spatial_early`, 201k parameters: development loss 1.52 → 1.70 by e50; IR-AP 0.166 vs H0's 0.221;
  - V2 Stage 2 token decoders, 442k/656k parameters: 1.47/1.48 → 2.03/2.21 by e20; AP 0.024/0.032.
- **V2's 56k-parameter image-only FCN did not overfit and beat H0.** AP was 0.129 vs 0.109 overall and 0.118 vs
  0.094 at 2 mrad, with no grid tying (0.070 of primaries on V1's top-16 offsets; uniform 0.0625).

Frozen Stage 3A design (original encoder only; 1,575 clean training frames; V1 FreshFit unchanged; each head read
at 20 and 50 epochs; no tuning):

| Head | What changes | Parameters | Role |
|---|---|---:|---|
| H0 | historical block-2 affine head; must reproduce head-study e020/e050 digests and AP | 98,560 | baseline, candidate |
| H1 | + separate offset branch (≤ 3 px, dense within the 3 px target support); centre identical to H0 | 295,680 | candidate |
| H2 | + separate dense strength map (log1p(I/s_train), background term) | 394,240 | candidate |
| H3 | block-2 tokens → 4 × 1 × 1 (384 → 8) → fixed bilinear ×16 → V2 image-FCN body → 4 outputs | 77,188 | candidate |
| H3m | H3 on blocks 2/5/8/11 (identical start and size) | 77,188 | candidate |
| IMG | V2 image-FCN body on the model input, same outputs and losses | 56,516 | control |
| H0-SA | H0 e050 averaged over 0/8 px shifted inputs, clean, common support | 0 | diagnostic |

Selection rule: master prompt 7.3, frozen in full in the proposal. Among (H0, H1, H2, H3, H3m) × (e20, e50), keep
candidates that pass four gates:

1. validity;
2. clean content margin with its interval above 0 and ≥ 4/7 families positive;
3. composite AP lower bound above H0 e050 − 0.010;
4. median matched error ≤ H0's.

The highest composite IR-AP wins. Ties (paired interval includes 0) go to weighted recall at precision 0.25, then
lower complexity, then the shorter budget. If nothing passes, H0 e050 stays.

The strength endpoint is *established* only if it beats the constant s_train predictor and has positive Spearman,
with FP strength below TP strength; otherwise it is *limited*. Stage 3B refits H0 and H* on the five 1A encoders
under the Stage 1 locked hierarchy.

Choices Iman should confirm (each departs from the 2B proposal or the master prompt's examples):

1. **H3 trunk.** H3 is the image-FCN body on interpolated tokens, not the "small upsampling decoder" 2B proposed
   (that decoder overfit in V2).
2. **Selection endpoint.** Composite IR-AP is the selection endpoint; the 4 mrad margin and FP/frame are reported
   but do not select.
3. **Offsets.** Offsets are dense within 3 px of a reference, not only at the nearest-integer anchor (±0.5 px).
4. **Strength.** Strength is a dense map with a background term, not a conditional branch at positive anchors.
5. **Weights.** Loss weights are all 1, without a grid.

Estimate for the 3A job: ≈ 1.7–2.1 h on one A100 40 GB (3 h limit), ≈ 1.3–1.6 GB of evidence. The 3A code is not
written yet; the next session implements it after Iman's `continue`. Handoff: `prompts/v3_stage03a_session_prompt.md`.


## Open issues and notes

- 2B translation tracing at 1 px cannot separate follow from stay: the 1 px tracing radius equals the shift, so a
  maximum that stays put counts as following (`representation.displacement`, `follow_px: 1.0`). The 1 px map
  correlations (content-following 0.81 vs position-locked 0.88–0.89) carry the 1 px result. A later run could use a
  radius below k/2 for small shifts; the 5, 8 and 16 px rows are unaffected.
- The 2B mean-map control is per (angle, depth) cell, as in 2A. V2's `control_metrics.csv` uses the global mean
  training map (block-2 AP 0.0612 vs 0.0574 per cell). No ranking changes.

- Cosmetic, for a later report change (not worth a fresh 2B run, because `report.py` is in the plan fingerprint):
  in `fig_2b_token_panel`, `s_match` uses a fixed 0–1 scale. For near-identical pairs (Poisson) it saturates, so a
  data-driven lower limit would show the structure.
- Visibility and overlap proxies (`I_meas`, `visibility_tag`) stay empty columns in the 1A evidence. Stage 2A computed
  them in its own `visibility.parquet` (verified in `verified_job63305208/`; the 1A snapshot is never rewritten).
- `A_int` is NOT_APPLICABLE for H0 (no predicted strength).
- All five counted conditions use one dose (3.78e6 e⁻), so no dose response is possible in 1A.
- The q-space tolerance (0.05 Å⁻¹ = 2.5 px) is looser than 2 px, so q005 metrics are not directly comparable to px2
  metrics.
