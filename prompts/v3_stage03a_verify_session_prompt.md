# V3 Stage 3A verification handoff

Work in `/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset`. I submit every job.

## Status

Earlier stages are verified:

| Stage | Snapshot | Decision |
|---|---|---|
| 1A | `reports/v3/stage_01/verified_job63282574/` | NO_MEANINGFUL_GAIN |
| 1B | `reports/v3/stage_01b/verified_job63290017/` | NO_MEANINGFUL_GAIN |
| 2A | `reports/v3/stage_02/verified_job63305208/` | NO_REPAIR_NEEDED |
| 2B | `reports/v3/stage_02b/verified_job63313377/` | PRIORITIZE_READOUT |

The Stage 3 readout design is frozen in `reports/v3/stage_02c/freeze_r2/`. Its `SHA256SUMS` has sha256
`8ac0dcb3…`. It is the V3.3 revision of `freeze_r1/`.

The Stage 3A code implements r2 and passed its CPU checks. This session does one of two things:
- if I give a job ID, it verifies my Stage 3A job;
- if I have not run the job yet, it gives me the command again and stops.

## Read first

1. `V3_STAGE_STATUS.md`. Read the state table, the identities, the Stage 2C r2 section and the Stage 3A section. The
   Stage 3A section covers scope, method, launch, HOLD, pending checks and the record.
2. `reports/v3/stage_02c/freeze_r2/readout_proposal.json` and its `REPORT.md`. The JSON is authoritative for gates,
   selection, contrasts and caveats.
3. The master prompt, `prompts/DINOv3_ExPLoRA_V3_Intensity_Aware_Physics_Guided_Staged_Agent_Prompt_Rev2.md` (V3.3).
   Read these sections:
   - 3: operating rules;
   - 7.0–7.5: Stage 3;
   - 10: handoff format.
4. Only then the code:
   - `src/dinoexplora_pilot/v3/stage03a.py`;
   - `src/dinoexplora_pilot/v3/readout.py`;
   - `verification/v3_check_stage03a.py`;
   - `slurm/v3_stage03a_readout.sbatch`.

## If I give a job ID: verify Stage 3A

The job writes `reports/v3/stage_03a/job_<id>/`. A resume gets a new Slurm ID but writes into the original folder,
which then holds `exit_status_<id>.txt` and `slurm_<id>.out` for every ID. Verify that folder and snapshot it as
`verified_job<original_id>/`.

### Exit status 3: HOLD

The gradient-audit gate stopped the job after the fits, so no development quantity exists.

1. Read `imbalance_gate.json`, `task_gradient_audit.csv` and `REPORT.md`.
2. Report the flagged heads, components, ratios and milestones.
3. Give me two options:
   - finish the registered equal-weight run, with
     `sbatch slurm/v3_stage03a_readout.sbatch <original_id> "<approval text>"`;
   - make one deterministic training-only correction. This needs `freeze_r3/` and a new job.
4. Stop and wait for my choice. Do not look at any development quantity.

### Steps

1. **Read the sealed folder, not live files.**
   - Confirm `exit_status_<id>.txt`, `SHA256SUMS`, `stage.json`, `decision.json` and `checks.csv`. All 11 `V3-03A`
     checks must be there.
   - Confirm `independent_check/{checks.csv,summary.json,log.txt}`.
   - Check the executed notebook: no errors, Section 6 shows this job, and the 7 `3a_*` figures are in `figures/`.
   - Read `slurm_<id>.out` and `resources.json`. Look for warnings, step timings, GPU and host memory, and the actual
     A100-h against the 2.2–2.8 estimate.
2. **Spot-check independently from the saved evidence.** Write small agent checks under `agent_checks/`. Use
   `python -I` with numpy, pandas and scipy; use torch only to read states on the CPU. Make each check:
   - **H0 parity.**
     - The e020 and e050 state digests are `65cabfdf…` and `34efa344…`.
     - The e050 clean AP is 0.11347009793844619 in `scores.csv`.
     - H0's clean candidates equal the 1A snapshot's.
   - **Branch identities, from `heads/*/epoch_*.pt`.**
     - The H1 and H2 centre parameters equal H0's.
     - H3c, H3 and H3m have equal `epoch_000` states.
     - H3c's 99 unused output rows are unchanged at e050.
   - **Gradient audit.** Recompute two ratios and one cosine from the norms and dot products in
     `task_gradient_audit.csv`. Re-apply the high and low flag rules by hand.
   - **One selection quantity.** Rebuild the composite IR-AP of H\* and of H0 e050 from `partitions/`. Rebuild their
     paired contrast from the family draws. Compare with `contrasts.csv`.
   - **Content gate in anchor mode.** For H\* and one failing candidate, rebuild the clean all-angle margin over
     max(wrong frame, mean map) from `scoring/`.
   - **Strength.** For H_I (or H2 e050, if H_I is null), on clean frames, recompute the following from the saved
     matches:
     - matched log-MAE against the constant s_train predictor;
     - Spearman;
     - median FP and median TP strength.
   - **Collision audit.** Check the denominators and TP/FP consequences of duplicates, close pairs and points out of
     bounds or out of mask for one offset head.
3. **Re-apply both selections by hand** from `head_selection.json`, the gate table and `contrasts.csv`.
   - The detector order is: G1–G4, then top composite IR-AP, then the paired tie set, then rp25 within 0.005, then
     complexity H0 < H1 < H2 < H3c < H3 < H3m, then the shorter budget. If nothing passes, the fallback is H0 e050.
   - H_I uses S1–S3 with the same ranking, restricted to H2, H3 and H3m. Its status is PROVISIONAL, LIMITED or
     NOT_ESTABLISHED.
4. **Report** in plain language with numbers. Give denominators, 95% whole-family intervals, and the 7 family values
   where they decide something:
   1. **Validity:**
      - fixtures, including the GPU audit side-effect fixture;
      - H0 parity, branch and start identities, encoder digests;
      - the feature cache, `S` identity and the real-frame perfect offsets;
      - the gradient audit and the gate decision.
   2. **Fits:**
      - learning curves and development loss, e020 against e050. These are recorded only and never select.
      - Say whether any spatial head overfits as the earlier spatial readouts did.
   3. **Detector H\*:**
      - G1–G4 for all 12 candidates, with the reason each one fails;
      - the top candidate, the tie set and the tie-break path;
      - the selected head and budget, or the fallback;
      - the localization flag: a median improvement with lost coverage.
   4. **Strength H_I:**
      - S1–S3;
      - calibration, TP and FP strengths, FP counts, coverage, missing or zero strengths;
      - A_int only where it is valid.
      - Development passing is PROVISIONAL.
   5. **Paired contrasts** (7.1), on the composite and on each condition and angle:
      - H3c − H0;
      - H3 − H3c, integer-anchor and decoded. Do not attribute refined-coordinate gains to shared features.
      - H3m − H3;
      - H1 − H0;
      - H2 − H1. This must be exactly 0 for detection.
      - H3 − H2 and H3m − H2, as complete designs;
      - H3 − IMG, a diagnostic;
      - H0-SA − H0.
   6. **Mechanism (not selection):**
      - the 4 mrad clean content margin of H\* and its paired improvement over H0;
      - the 16 × 16 grid-offset shares and the top-16 concentration against 0.0625 uniform;
      - the H0-SA shift response, boundary bias, and strongest-10% and weakest-quarter recall;
      - FP per frame, collisions and coverage.

      Recovery is *supported* only if both the paired 4 mrad margin and the paired improvement have intervals above
      0. If H\* improves the composite but not 4 mrad, say that the mechanism remains unresolved. Keep reduced grid
      bias separate from content recovery.
   7. **Caveats:**
      - these are supervised readouts, not an SSL result;
      - the same seven open development families informed diagnosis, design and selection, so winner scores may be
        optimistic;
      - there is one dose;
      - `I_ref` is a potential-derived A7 peak height;
      - H3's 384 → 32 compression and bilinear ×16 can discard sub-token information;
      - H_I passing on development is provisional.
   8. **Stage 3B, as a proposal only** (master prompt 7.4):
      - the five 1A encoders;
      - H0 e050 plus the locked H\* at its budget;
      - H0 e020 as a diagnostic if H\* is e020;
      - any H_I comparison only through a separately approved, budgeted proposal;
      - a resource estimate.

### Snapshot and record

1. **Snapshot** to `reports/v3/stage_03a/verified_job<id>/`:
   - `cp -rp` the job folder, then `chmod -R u+w` the copy;
   - rename the job's `SHA256SUMS` to `job_SHA256SUMS`;
   - add `agent_checks/` with `decision.json`. Its fields are:
     - `stage`, `job`;
     - `scientific_decision`, one of `HEAD_SELECTED` or `FALLBACK_H0`;
     - `detector`, `strength`, `strength_status`;
     - `mechanism_4mrad`, one of `RECOVERY_SUPPORTED` or `UNRESOLVED`;
     - `summary`, `caveats`;
   - write a new `SHA256SUMS`, then `chmod -R a-w`;
   - use literal absolute paths in `find`/`du`.
2. **Update `V3_STAGE_STATUS.md`:**
   - add the verified result section;
   - update the state table;
   - fill the five record fields (Implementation, Static validation, Runtime testing, Scientific validation, PI
     approval) and **Next authorized action**.
3. **Stop.** Do not implement Stage 3B until I say `continue`.

## If the job failed

1. Read `REPORT.md` (the failure section), `checks.csv` and the Slurm log. These failures stop the run before any
   score is used:
   - H0 parity;
   - an identity;
   - the feature cache;
   - a fixture.
2. Repair the cause in V3 code only. Keep V1/V2, freeze r1/r2 and the verified snapshots read-only.
3. Re-run the local checks with `CUDA_VISIBLE_DEVICES=`:
   - ruff;
   - the five V3 test files: `tests/test_v3_metrics.py`, `tests/test_v3_stage01b.py`, `tests/test_v3_stage02.py`,
     `tests/test_v3_stage02b.py` and `tests/test_v3_stage03a.py`;
   - the 51 CPU fixtures.
4. Give me the resume command `sbatch slurm/v3_stage03a_readout.sbatch <original_id>`. A change to any `v3/*.py`
   file (or to the pinned V1/V2 modules) alters the plan fingerprint. In that case give me a fresh
   `sbatch slurm/v3_stage03a_readout.sbatch` instead and say why. A change to the design itself needs `freeze_r3/`
   and my approval.

## Rules

- Never call `sbatch`, `salloc` or `srun`, and never use the login-node GPU.
- No DINO forward passes, fits, simulation or large scans on the login node.
- Use `-A m5483_g` on every launcher.
- Put `%matplotlib inline` after the package imports.
- Run Python from the project root.
- Commit only when I ask.
