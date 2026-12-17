# V3 Stage 2B handoff

Work in `/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset`. I submit every job.

Earlier stages are verified:

- Stage 1A: `reports/v3/stage_01/verified_job63282574/`, NO_MEANINGFUL_GAIN.
- Stage 1B: `reports/v3/stage_01b/verified_job63290017/`, NO_MEANINGFUL_GAIN.
- Stage 2A: `reports/v3/stage_02/verified_job63305208/`, NO_REPAIR_NEEDED. Its bottlenecks rank 4 mrad content
  first, then low measured evidence.

The Stage 2B code is implemented. This session either verifies my Stage 2B job or, if I have not run it yet, gives me
the command again and stops.

## Read first

1. `V3_STAGE_STATUS.md`: state, identities, the Stage 2A result and the Stage 2B section (scope, method, next
   command, pending checks).
2. The master prompt `prompts/DINOv3_ExPLoRA_V3_Intensity_Aware_Physics_Guided_Staged_Agent_Prompt_Rev2.md`:
   Sections 3 (operating rules), 6.2–6.4 (patch grid, readout dependence, input representation, the two-view feature
   diagnostic, outputs and acceptance) and 10 (handoff format).
3. Only then the relevant code: `src/dinoexplora_pilot/v3/stage02b.py`, `src/dinoexplora_pilot/v3/representation.py`,
   `verification/v3_check_stage02b.py` and `slurm/v3_stage02b_represent.sbatch`.

## If I give a job ID: verify Stage 2B

The first run is job 63313377, and its production steps passed (see the attempt log in `V3_STAGE_STATUS.md`). The
resume `sbatch slurm/v3_stage02b_represent.sbatch 63313377` gets a new Slurm ID but writes into the same folder,
`reports/v3/stage_02b/job_63313377/`. That folder holds `exit_status_<id>.txt` and `slurm_<id>.out` for both IDs.
Verify that folder and snapshot it as `verified_job63313377/`.

- Read the sealed `reports/v3/stage_02b/job_<id>/`, not live files.
  - Confirm `exit_status_<id>.txt`, `SHA256SUMS`, `stage.json`, `decision.json` and `checks.csv` (all eight V3-2B
    checks).
  - Confirm `independent_check/{checks.csv,summary.json,log.txt}`.
  - Check the executed notebook: no errors, Section 5B shows this job, and the 11 `2b_*` figures are in `figures/`.
  - Read `slurm_<id>.out` and `resources.json` for warnings, pass timings and GPU and host memory.
- Independently spot-check from the saved tables and grids. Write small agent checks under `agent_checks/`
  (`python -I`, numpy/pandas only):
  - Panel tokens: for a few tokens of the panel frame, recompute `s_match`, `s_donor`, `s_cellmax`, `xfam` and
    `content_margin` by hand from `encoders/original/panel_grids_b02.npz`. Compare with `panel_tokens.parquet`.
  - Translations: trace three of the original head's maxima from `translation/base.parquet` into `row_8.parquet`
    and `row_16.parquet` (follow, stay or neither). Compare with `response.csv`.
  - Layers: blocks 5/8/11 clean AP in `layer_scores.csv` against V2's `control_metrics.csv`. Rebuild the 4 mrad
    margin (IR-AP, head − max(wrong frame, mean map)) from `scoring/`.
  - Offsets: TP offset counts of the original head on clean frames, from the 1A candidate and match tables, against
    `patch_offsets.csv`.
- Report, ranking the representation and readout bottlenecks by measured evidence. Give denominators and 95% family
  intervals throughout:
  1. Identities: replay parity, tokens against the V2 cache, the b02 export, layer AP and mean maps against V2.
  2. Readout layers: which block carries specimen content beyond the wrong-frame and mean-map controls, by angle
     (especially 4 mrad) and by Stage 2A evidence tag.
  3. Patch grid:
     - offset enrichment of references against candidates, TP and FP;
     - recall by token-boundary distance;
     - translations: follow, stay or neither at 1/5/8/16 px, the metric deltas, and SSL against the original.
  4. Input representation: window fill and clipping; whether the window contrast keeps the strength order; whether
     the information loss is severe enough to propose a bounded training-only transform comparison.
  5. Two-view features:
     - nuisance pairs against structural discrimination at fixed coordinates (`xfam` against chance 1/7, content
       margin);
     - evidence tokens against background, by block;
     - the original against the SSL arms, from `feature_contrasts.csv`;
     - the position-only controls: blank, shuffled, stay.
  6. What the Stage 2C design freeze should address first, as a proposal only.

  Caveats:
  - retrospective diagnostics on the seven open development families, which also selected the encoders;
  - one dose;
  - V2's layer heads are 20-epoch affine heads, while H0 is the 50-epoch block-2 head;
  - the tags mean "low evidence under this diagnostic", and `I_ref` is a potential-derived peak height;
  - a feature diagnostic does not replace the matched head endpoint.
- Snapshot to `reports/v3/stage_02b/verified_job<id>/`:
  - `cp -rp` the job folder, then `chmod -R u+w` the copy;
  - rename the job's `SHA256SUMS` to `job_SHA256SUMS`;
  - add `agent_checks/` with `decision.json` (fields `stage`, `job`, `scientific_decision`, `summary`, `caveats`);
  - write a new `SHA256SUMS`, then `chmod -R a-w`.
  - Use literal absolute paths in `find`/`du`.
- Update `V3_STAGE_STATUS.md`, then stop. Do not start Stage 2C until I say `continue`.

## If the job failed

1. Read `REPORT.md` (failure section), `checks.csv` and the Slurm log. A replay parity or layer identity failure
   stops the run before the features are used.
2. Repair the cause in V3 code only. Keep V1/V2 and the verified 1A and 2A snapshots read-only.
3. Run ruff, the four V3 test files (`tests/test_v3_metrics.py`, `tests/test_v3_stage01b.py`,
   `tests/test_v3_stage02.py`, `tests/test_v3_stage02b.py`) and the 145 fixtures, with `CUDA_VISIBLE_DEVICES=`.
4. Give me the resume command `sbatch slurm/v3_stage02b_represent.sbatch <original_id>`. Any change to a `v3/*.py`
   file (or to the pinned V1/V2 modules) alters the plan fingerprint. In that case give me a fresh
   `sbatch slurm/v3_stage02b_represent.sbatch` instead and say why.

## Rules

- Never call `sbatch`, `salloc` or `srun`, and never use the login-node GPU.
- No DINO forward passes, training, simulation or large scans on the login node.
- Use `-A m5483_g` on every launcher. Put `%matplotlib inline` after package imports.
- Commit only when I ask.
