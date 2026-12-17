# V3 Stage 2A handoff

Work in `/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset`. I submit every job. Stages 1A and 1B are verified
(`reports/v3/stage_01/verified_job63282574/`, `reports/v3/stage_01b/verified_job63290017/`, both
NO_MEANINGFUL_GAIN). The Stage 2A code is implemented. This session either verifies my Stage 2A job or, if I have not
run it yet, gives me the command again and stops.

## Read first

1. `V3_STAGE_STATUS.md`: state, identities, the Stage 2A section (scope, method, next command, pending checks).
2. The master prompt `prompts/DINOv3_ExPLoRA_V3_Intensity_Aware_Physics_Guided_Staged_Agent_Prompt_Rev2.md`:
   Sections 3 (operating rules), 6.1–6.4 (Stage 2 diagnosis, controls, outputs, acceptance V3-02A/B) and 10
   (handoff format).
3. Only then the relevant code: `src/dinoexplora_pilot/v3/stage02.py`, `src/dinoexplora_pilot/v3/diagnostics.py`,
   `verification/v3_check_stage02.py` and `slurm/v3_stage02_diagnose.sbatch`.

## If I give a job ID: verify Stage 2A

- Read the sealed `reports/v3/stage_02/job_<id>/`, not live files.
  - Confirm `exit_status_<id>.txt`, `SHA256SUMS`, `stage.json`, `decision.json`, `checks.csv` (all ten V3-02A/B
    checks) and `independent_check/{checks.csv,views.csv,summary.json,log.txt}`.
  - Check the executed notebook for errors, that Section 5 shows this job, and the 13 figures in `figures/`.
  - Read `slurm_<id>.out` for warnings and timings (`resources.json`, replay parity seconds).
- Independently spot-check from the saved tables and the raw stacks. Write small agent checks under
  `agent_checks/`:
  - one frame per nominal angle: recompute the aperture signal, annulus background and `snr_dose` of three
    references by hand from `dataMeas` and compare with `visibility.parquet`;
  - one reference of each error category on the original head, traced through its candidates, suppressed maxima
    and the 1A operating matches;
  - the 4 mrad content margin (IR-AP, head − max(wrong frame, mean map)) rebuilt from `controls/*.npz`.
- Report, ranking the bottlenecks by measured evidence. Give denominators and 95% family intervals throughout:
  1. alignment, misalignment and oracle results (a REPAIR decision is a documented bottleneck to repair before any
     neural comparison); exact, rasterized and offset ceilings against NMS radius and reference spacing;
  2. error categories of the original head per condition and angle, as shares of references and of `I_ref`, against
     the wrong-frame chance level; how the SSL heads differ from the original;
  3. content margins by angle (head − wrong frame, − mean map, − template, − image FCN), and why 4 mrad recall is
     lower;
  4. measured evidence: the low-evidence share, whether the strongest references carry strong measured evidence
     (strength versus SNR and template z), and any inversion;
  5. the decoder sweep (pre/post-NMS), and the competed and NMS-suppressed shares;
  6. FP context (token boundaries, near references, beam and edge) and target survival across optics;
  7. what Stage 2B should test first (patch grid, readout layers, input representation, two-view features), as a
     proposal only.
  Caveats: retrospective diagnostics on seven open development families; development-selected encoders; one dose;
  the proxies mean "low evidence under this diagnostic"; `I_ref` is a potential-derived peak height.
- Snapshot to `reports/v3/stage_02/verified_job<id>/`:
  - `cp -rp` the job folder, then `chmod -R u+w` the copy;
  - rename the job's `SHA256SUMS` to `job_SHA256SUMS`;
  - add `agent_checks/` with `decision.json` (fields `stage`, `job`, `scientific_decision`, `summary`, `caveats`);
  - write a new `SHA256SUMS`, then `chmod -R a-w`.
  - Use literal absolute paths in `find`/`du`.
- Update `V3_STAGE_STATUS.md`, then stop. Do not start Stage 2B until I say `continue`.

## If the job failed

Read `REPORT.md` (failure section), `checks.csv` and the Slurm log. A replay parity failure stops the run before the
CPU passes. Repair the cause in V3 code only, keeping V1/V2 and the verified 1A snapshot read-only. Run ruff,
`tests/test_v3_metrics.py`, `tests/test_v3_stage01b.py`, `tests/test_v3_stage02.py` and the 113 fixtures with
`CUDA_VISIBLE_DEVICES=`. Give me the resume command `sbatch slurm/v3_stage02_diagnose.sbatch <original_id>`. Any
change to a `v3/*.py` file (or to the pinned V1/V2 modules) alters the plan fingerprint. In that case give me a fresh
`sbatch slurm/v3_stage02_diagnose.sbatch` instead and say why.

## Rules

- Never call `sbatch`, `salloc` or `srun`, and never use the login-node GPU.
- No DINO forward passes, training, simulation or large scans on the login node.
- Use `-A m5483_g` on every launcher. Put `%matplotlib inline` after package imports.
- Commit only when I ask.
