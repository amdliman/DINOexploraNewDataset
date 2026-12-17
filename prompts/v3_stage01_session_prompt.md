# V3 Stage 1 handoff

Work in `/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset`. I submit every job. The Stage 1A code is
implemented. This session either verifies my Stage 1A job or, if I have not run it yet, gives me the command again and
stops.

## Read first

1. `V3_STAGE_STATUS.md`: state, identities, next command, pending checks and the costed 1B plan.
2. The master prompt `prompts/DINOv3_ExPLoRA_V3_Intensity_Aware_Physics_Guided_Staged_Agent_Prompt_Rev2.md`:
   Sections 3 (operating rules), 5 (Stage 1 metrics, deliverables and acceptance) and 10 (handoff format).
3. Only then the relevant code: `src/dinoexplora_pilot/v3/{stage01,scoring,metrics}.py`,
   `verification/v3_check_stage01.py` and `slurm/v3_stage01_reevaluate.sbatch`.

## If I give a job ID: verify Stage 1A

- Read the sealed `reports/v3/stage_01/job_<id>/`, not live files.
  - Confirm `exit_status_<id>.txt`, `SHA256SUMS`, `stage.json`, `checks.csv` (every V3-01A check) and
    `independent_check/{checks.csv,partitions.csv,log.txt}`.
  - Check the executed notebook for errors.
  - Read `slurm_<id>.out` for warnings, timings and which optional rows ran (`run_matrix.csv`).
- Independently spot-check from the canonical Parquet tables:
  - one physical partition's IR-AP and R_I@0.5;
  - one panel frame's matches;
  - one contrast row from `partitions/*/draws.npz`.
  Write small agent checks under `agent_checks/`.
- Report:
  - the five latest-model rows on the physical composite and on clean: AP, frame-balanced IR-AP and R_I@0.5,
    precision, FP/frame, top-K and weakest-quarter recall;
  - the paired contrasts physical − original, Poisson − original and physical − Poisson, each with seeds, estimate,
    95% interval and its reading against 0 and +0.010;
  - whether the AP-based reading changes (`conclusion_changes.csv`);
  - a plain-language decision under the locked hierarchy (ADVANCE / NO_MEANINGFUL_GAIN / INCONCLUSIVE; exploratory,
    seven families).
- Snapshot to `reports/v3/stage_01/verified_job<id>/`:
  - `cp -rp` the job folder, then `chmod -R u+w` the copy;
  - rename the job's `SHA256SUMS` to `job_SHA256SUMS`;
  - add `agent_checks/`;
  - write a new `SHA256SUMS`, then `chmod -R a-w`.
  - Use literal absolute paths in `find`/`du`.
- Update `V3_STAGE_STATUS.md`, then stop. Do not implement 1B or Stage 2 until I say `continue`.

## If the job failed

Read `REPORT.md` (failure section), `checks.csv` and the Slurm log. Repair the cause in V3 code only, keeping V1/V2
read-only. Run ruff, `tests/test_v3_metrics.py` and the 95 fixtures with `CUDA_VISIBLE_DEVICES=`. Give me the resume
command `sbatch slurm/v3_stage01_reevaluate.sbatch <original_id>`. If the code change alters the plan fingerprint, give
me a fresh `sbatch slurm/v3_stage01_reevaluate.sbatch` instead and say why.

## Rules

- Never call `sbatch`, `salloc` or `srun`, and never use the login-node GPU.
- No DINO forward passes, training, simulation or large scans on the login node.
- Use `-A m5483_g` on every launcher. Put `%matplotlib inline` after package imports.
- Commit only when I ask.
