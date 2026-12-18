# V3 Stage 3C-1 + 3C-M verification handoff

> **Historical handoff.** Job 63426720 has been verified. Follow the [V3.6 session index](README.md) for the next task. Do not resubmit or resume this job from the commands below.

Work in `/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset`. I submit every job.

## Status

Earlier stages are verified:

| Stage | Snapshot | Decision |
|---|---|---|
| 1A | `reports/v3/stage_01/verified_job63282574/` | NO_MEANINGFUL_GAIN |
| 1B | `reports/v3/stage_01b/verified_job63290017/` | NO_MEANINGFUL_GAIN |
| 2A | `reports/v3/stage_02/verified_job63305208/` | NO_REPAIR_NEEDED |
| 2B | `reports/v3/stage_02b/verified_job63313377/` | PRIORITIZE_READOUT |
| 3A | `reports/v3/stage_03a/verified_job63381268/` | HEAD_SELECTED: H\* = H1/e020, H_I = H2/e020 (PROVISIONAL) |
| 3B | `reports/v3/stage_03b/verified_job63389149/` | NO_MEANINGFUL_GAIN (all three locked detectors) |

The V3.5 amendment `prompts/V3_5_Stage_3C1_Hybrid_IMG_DINO_Mechanism_Approved_Amendment.md` (sha256 `3765b70a…`)
authorizes Stage 3C-1 + 3C-M only, under the sealed design freeze r2 (`reports/v3/stage_03c/freeze_r2/`, SHA256SUMS
sha256 `1869d1b9…`). The code passed its CPU checks; see the Stage 3C-1 section of `V3_STAGE_STATUS.md`. This
session does one of two things:
- if I give a job ID, it verifies my Stage 3C-1 job, explains it and stops for my 3C-2 decision;
- if I have not run the job yet, it gives me the command again and stops.

## Read first

1. `V3_STAGE_STATUS.md`: the state table, identities, the Stage 3B verified result and the Stage 3C-1 section.
2. The amendment and `freeze_r2/DESIGN.md` (Sections 3–9: architecture, matrix, evaluation, the D rule,
   diagnostics, 3C-M, engineering checks).
3. The master prompt `prompts/DINOv3_ExPLoRA_V3_Intensity_Aware_Physics_Guided_Staged_Agent_Prompt_Rev2.md`:
   Section 3 (operating rules), 7.4, 10 (handoff format) and 11.
4. Then the code: `src/dinoexplora_pilot/v3/stage03c.py`, `hybrid.py`, `verification/v3_check_stage03c.py`,
   `slurm/v3_stage03c_hybrid.sbatch`.

## If I give a job ID: verify Stage 3C-1

The job writes `reports/v3/stage_03c/job_<id>/`. A resume gets a new Slurm ID but writes into the original folder.
Verify that folder and snapshot it as `verified_job<original_id>/`.

### Steps

1. **Read the sealed folder, not live files.**
   - `exit_status_<id>.txt`, `SHA256SUMS`, `stage.json`, `decision.json`, `checks.csv` (all 12 `V3-03C` checks).
   - `independent_check/{checks.csv,summary.json,log.txt}` (first end-to-end run of this checker: read every row).
   - The executed notebook: no errors, Section 6C shows this job, and the 8 `3c_*` figures are in `figures/`.
   - `slurm_<id>.out`, `resources.json`: warnings, step and fit timings, memory, the actual A100-h against the
     2.4–3.0 estimate.
2. **Spot-check independently from the saved evidence** under `agent_checks/` (`python -I`; numpy, pandas, scipy;
   torch only to read states on the CPU):
   - **Known answers:** IMG_h0 `history.csv` equals 3A IMG's row by row (all columns but `seconds`) and its e050
     state digest equals 3A's; M-b2 likewise against 3A H0; `parity.csv` 27/27.
   - **Zero start:** from `heads/HYB-*/epoch_*.pt` and the starts, P's weight and bias are zero at the start and
     nonzero after update 1 (`fit.json` `first_step`); `branch_rms.csv` numerator exactly 0 at update 0.
   - **Controls are what they claim:** HYB-wf tokens come from the derangement donor (same split, condition, angle,
     depth, never its targets; `donor_checks.csv`); the random patch digest `58fc983c…`.
   - **The primary contrast:** rebuild HYB-orig − IMG composite IR-AP at e050 from `partitions/` (IMG_h0 from the 3A
     snapshot), both head seeds, the 2000 resamples and 7 family rows; its interval and seed points; the same for
     Delta_rp and Delta_wf, the AP and weakest-quarter guards; compare with `decision_inputs.json`.
   - **4 mrad recovery:** the clean margin and IR-AP differences at e050 from the draws.
   - **One ablation and one probe comparison** from `scoring/` (own − zero injection; M-pe − M-pe-na).
3. **Re-apply the D rule by hand** (freeze r2 Section 6) at e050 (primary) and e020 (diagnostic).
4. **Report** in plain language with numbers, denominators, 95% family intervals, both head seeds and the 7 family
   values where they decide something:
   1. validity: fixtures, receipts, pins, IMG_h0 and M-b2 parity, zero start, donors, frozen encoder, replay,
      telemetry completeness, finite maps, scoring counts;
   2. composite and per-condition AP, IR-AP, rp25, precision, recall, FP/frame, weakest-quarter recall per arm;
      1/2/4 mrad separately;
   3. the D contrasts and reading (e050), e020 as a diagnostic; what an INCONCLUSIVE label means;
   4. 4 mrad: margins, IR-AP, recovery beyond IMG; frame specificity is not physical recovery unless IR-AP improves;
   5. telemetry (does the branch carry signal?), reliance (donor tokens, zeroed injection), inference cost including
      the frozen encoder;
   6. 3C-M: random patch vs patch embedding (affine / non-affine LN) vs block 2 vs block 11, and the shift test;
      the normalization confound;
   7. archived SSL seed similarity (context for 3C-2 seeds only);
   8. caveats: supervised heads on the frozen original encoder; two head seeds; the seven open development families
      also informed Stages 2–3B; one dose; an interval containing zero is never equivalence.
5. **Do not implement 3C-2.** State what the evidence implies for Iman's 3C-2 decision (Option A, human gate).

### Snapshot and record

1. **Snapshot** to `reports/v3/stage_03c/verified_job<id>/`: `cp -rp` the job folder, `chmod -R u+w` the copy,
   rename the job's `SHA256SUMS` to `job_SHA256SUMS`, add `agent_checks/` with `decision.json` (`stage`, `job`,
   `scientific_decision` per budget, `primary_budget`, `labels`, `recovery_4mrad`, `summary`, `caveats`), write a
   new `SHA256SUMS`, then `chmod -R a-w`. Use literal absolute paths in `find`/`du`.
2. **Update `V3_STAGE_STATUS.md`:** the verified result, the state table, the five record fields and
   **Next authorized action**.
3. **Stop.** 3C-2 needs Iman's decision.

## If the job failed

1. Read `REPORT.md` (failure section), `checks.csv` and the Slurm log. IMG_h0 or M-b2 parity, inputs, fixtures and
   pins stop the run before any score is used.
2. Repair the cause in V3 code only; V1/V2, freeze r2, proposal r1 and every verified snapshot stay read-only. A
   design change needs Iman's approval and a new freeze revision.
3. Re-run the local checks with `CUDA_VISIBLE_DEVICES=`: ruff, the V3 test files (including
   `tests/test_v3_stage03c.py`), the fixtures.
4. Give me `sbatch slurm/v3_stage03c_hybrid.sbatch <original_id>` to resume. A change to any `v3/*.py` file alters
   the plan fingerprint; then give me a fresh `sbatch slurm/v3_stage03c_hybrid.sbatch` and say why.

## Rules

- Never call `sbatch`, `salloc` or `srun`, and never use the login-node GPU.
- No DINO forward passes, fits or large scans on the login node.
- Use `-A m5483_g` on every launcher. Put `%matplotlib inline` after the package imports. Run Python from the
  project root. Commit only when I ask.
