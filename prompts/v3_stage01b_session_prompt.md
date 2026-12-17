# V3 Stage 1B handoff

Work in `/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset`. I submit every job. Stage 1A is verified
(`reports/v3/stage_01/verified_job63282574/`, NO_MEANINGFUL_GAIN). The Stage 1B code is implemented. This session
either verifies my Stage 1B job or, if I have not run it yet, gives me the command again and stops.

## Read first

1. `V3_STAGE_STATUS.md`: state, identities, the Stage 1B section (scope, next command, pending checks).
2. The master prompt `prompts/DINOv3_ExPLoRA_V3_Intensity_Aware_Physics_Guided_Staged_Agent_Prompt_Rev2.md`:
   Sections 3 (operating rules), 5.5–5.6 (retrospective comparison, deliverables, acceptance) and 10 (handoff format).
3. Only then the relevant code: `src/dinoexplora_pilot/v3/stage01b.py`, `verification/v3_check_stage01b.py` and
   `slurm/v3_stage01b_rescore.sbatch`.

## If I give a job ID: verify Stage 1B

- Read the sealed `reports/v3/stage_01b/job_<id>/`, not live files.
  - Confirm `exit_status_<id>.txt`, `SHA256SUMS`, `stage.json`, `checks.csv` (all eight V3-01B checks) and
    `independent_check/{checks.csv,partitions.csv,log.txt}`.
  - Check the executed notebook for errors and that section 4B shows this job.
  - Read `slurm_<id>.out` for warnings and timings (`run_matrix.csv`, `resources.json`).
- Independently spot-check from the canonical Parquet tables and the archives:
  - one head-study fit and one Stage 5 milestone: AP and tp/fp/fn against the archived `result.json`, and
    frame-balanced IR-AP and R_I@0.5 against `scores.csv`;
  - one head-study contrast and one Stage 5 fixed-update contrast, rebuilt from `partitions/*/draws.npz` with the
    archive's own pairing.
  Write small agent checks under `agent_checks/`.
- Report:
  - coverage: 45 head-study and 100 Stage 5 fits, with any missing row and its reason;
  - head study, each readout separately: SSL − original and physical − Poisson at 5, 20 and 50 epochs (AP,
    frame-balanced IR-AP, R_I@0.5), with seeds, interval and reading against 0 and +0.010. These encoders were
    selected on the same development frames, so this is not independent evidence;
  - Stage 5 fixed-update contrasts (physical − pretrained and physical − Poisson; global and global+patch; 21 and
    63 families; 500- and 2,000-update schedules), kept apart from the development-selected checkpoint rows;
  - whether count AP and IR-AP rank the fits differently (`rankings.csv`) and how many readings change
    (`conclusion_changes.csv`);
  - a plain-language update of the retrospective conclusion from 1A. Read every cell under the locked hierarchy
    (+0.010 IR-AP to advance). This is exploratory evidence on clean development frames, seven families, two
    seeds, H0-type readouts.
- Snapshot to `reports/v3/stage_01b/verified_job<id>/`:
  - `cp -rp` the job folder, then `chmod -R u+w` the copy;
  - rename the job's `SHA256SUMS` to `job_SHA256SUMS`;
  - add `agent_checks/` with `decision.json` (fields `stage`, `job`, `scientific_decision`, `summary`, `caveats`);
  - write a new `SHA256SUMS`, then `chmod -R a-w`.
  - Use literal absolute paths in `find`/`du`.
- Update `V3_STAGE_STATUS.md`, then stop. Do not start Stage 2 until I say `continue`.

## If the job failed

Read `REPORT.md` (failure section), `checks.csv` and the Slurm log. A parity failure on a pretrained row stops the
run early (the preflight). Repair the cause in V3 code only, keeping V1/V2 and the verified 1A snapshot read-only.
Run ruff, `tests/test_v3_metrics.py`, `tests/test_v3_stage01b.py` and the 95 fixtures with `CUDA_VISIBLE_DEVICES=`.
Give me the resume command `sbatch slurm/v3_stage01b_rescore.sbatch <original_id>`. Any change to a `v3/*.py` file
alters the plan fingerprint. In that case give me a fresh `sbatch slurm/v3_stage01b_rescore.sbatch` instead and say
why.

## Rules

- Never call `sbatch`, `salloc` or `srun`, and never use the login-node GPU.
- No DINO forward passes, training, simulation or large scans on the login node.
- Use `-A m5483_g` on every launcher. Put `%matplotlib inline` after package imports.
- Commit only when I ask.
