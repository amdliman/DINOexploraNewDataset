# V3 Stage 3B verification handoff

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

The V3.4 amendment `prompts/V3_4_Stage_3B_IMG_Stage_3C_Amendment.md` (sha256 `2f14c3ab…`) authorizes Stage 3B
only. The Stage 3B code passed its CPU checks; see the Stage 3B section of `V3_STAGE_STATUS.md`. This session does
one of two things:
- if I give a job ID, it verifies my Stage 3B job, explains it, proposes Stage 3C and stops;
- if I have not run the job yet, it gives me the command again and stops.

## Read first

1. `V3_STAGE_STATUS.md`: the state table, identities, the Stage 3A verified result and the Stage 3B section.
2. The amendment (Sections 2.1–2.3 for 3B, Section 3 for the 3C proposal, Section 4 for the scope of this work).
3. The master prompt `prompts/DINOv3_ExPLoRA_V3_Intensity_Aware_Physics_Guided_Staged_Agent_Prompt_Rev2.md`:
   Section 3 (operating rules), 7.4 (3B and 3C), 9.1 (the Stage 1 decision hierarchy), 10 (handoff format) and 11.
4. Then the code: `src/dinoexplora_pilot/v3/stage03b.py`, `verification/v3_check_stage03b.py`,
   `slurm/v3_stage03b_encoders.sbatch`.

## If I give a job ID: verify Stage 3B

The job writes `reports/v3/stage_03b/job_<id>/`. A resume gets a new Slurm ID but writes into the original folder.
Verify that folder and snapshot it as `verified_job<original_id>/`.

### Steps

1. **Read the sealed folder, not live files.**
   - `exit_status_<id>.txt`, `SHA256SUMS`, `stage.json`, `decision.json`, `checks.csv` (all 10 `V3-03B` checks).
   - `independent_check/{checks.csv,summary.json,log.txt}`.
   - The executed notebook: no errors, Section 6B shows this job, and the 11 `3b_*` figures are in `figures/`.
   - `slurm_<id>.out`, `resources.json`: warnings, step timings, memory, the actual A100-h against the 0.8–0.9
     estimate, and the measured H2 increment against the 0.1 A100-h target.
2. **Spot-check independently from the saved evidence** under `agent_checks/` (`python -I`; numpy, pandas, scipy;
   torch only to read states on the CPU):
   - **H0 parity of one SSL encoder:** its `heads/H0/history.csv` equals the archived V2 `fit_history.csv` row by
     row, and the last state equals `fit.json` `head_state` (pinned in `configs/pilot_v3.yaml` `stage03b.models`).
   - **H0/e050 = Stage 1A:** one SSL encoder's composite IR-AP from the 1A partitions equals `scores.csv`; the 1A
     reading physical − original +0.00021 [−0.00257, +0.00165] reappears under H0/e050 in `encoder_contrasts.csv`.
   - **Branch identities** from `heads/*/epoch_*.pt` of one SSL encoder: the H1 and H2 centre parameters equal H0's
     at e020; H2's offset parameters equal H1's.
   - **The primary contrast:** rebuild physical − original composite IR-AP under H1/e020 from `partitions/` (both
     seeds, the 2000 resamples and 7 family rows), and its interval and seed points; compare with
     `decision_inputs.json`.
   - **One interaction:** [physical − original | H1/e020] − [same | H0/e020] from the draws.
   - **Strength:** H2/e020 matched log-MAE against `s_train` and Spearman for one SSL encoder on clean frames, from
     the saved matches; its FP burden.
   - **Reuse:** the original's six controls equal 3A's `scoring/` files; `reuse_rescoring.csv` all exact; IMG
     comparability as recorded.
3. **Re-apply the Stage 1 hierarchy by hand** for each locked detector (planning delta +0.010 with positive seeds
   and a lower bound above 0; AP guard −0.010 and weakest-quarter guard −0.03 as lower bounds; intensity recall
   +0.03; then physical − Poisson). H1/e020 is primary; the others are context.
4. **Report** in plain language with numbers, denominators, 95% family intervals, both seeds and the 7 family values
   where they decide something (amendment 2.2):
   1. validity: fixtures, receipts, pins, H0 parity per encoder, identities, frozen encoders, reuse, IMG
      comparability;
   2. composite and per-condition AP, IR-AP, rp25, precision, recall, FP/frame, strongest-10% and weakest-quarter
      recall per encoder and detector; 1/2/4 mrad separately;
   3. the three encoder contrasts under each detector and the Stage 1 readings;
   4. H1 − H0 within each encoder (offset improvement) and the head-by-encoder interactions (representation
      improvement): keep the two apart;
   5. the 4 mrad clean own/wrong/mean margins, grid tying, visibility and overlap strata; frame specificity is not
      physical peak recovery unless IR-AP also improves;
   6. conditional localization, unconditional recall and coverage; collision, close-pair and out-of-mask audits;
   7. H_I separately: strength calibration, MAE, Spearman, TP/FP strengths, A_int, FP burden; never a substitute for
      H\*;
   8. IMG gaps with paired intervals (or NONCOMPARABLE), as a benchmark, not a causal effect;
   9. representative overlays (isolated 1 mrad and overlapping 4 mrad disks);
   10. caveats: supervised readouts on archived encoders, not new SSL; the seven open development families also
       informed Stages 2–3A; two seeds; one dose; `I_ref` is a potential-derived A7 peak height.
5. **Propose Stage 3C only** (amendment Section 3): hypotheses H-A to H-D; arms IMG, IMG+original DINO,
   IMG+physical (both seeds), IMG+Poisson (both seeds), a wrong-frame/shuffled-DINO control and capacity-matched IMG /
   zero-feature fusion; the optional patch-embedding/block-2/deeper diagnostic; registered decision rules for DINO,
   SSL and physics-specific value; resources; a readable proposal plus a machine-readable matrix. No 3C code.

### Snapshot and record

1. **Snapshot** to `reports/v3/stage_03b/verified_job<id>/`: `cp -rp` the job folder, `chmod -R u+w` the copy,
   rename the job's `SHA256SUMS` to `job_SHA256SUMS`, add `agent_checks/` with `decision.json` (`stage`, `job`,
   `scientific_decision` per locked detector, `primary_detector`, `img_comparable`, `h2_increment_A100_h`,
   `summary`, `caveats`), write a new `SHA256SUMS`, then `chmod -R a-w`. Use literal absolute paths in `find`/`du`.
2. **Update `V3_STAGE_STATUS.md`:** the verified result, the state table, the five record fields and
   **Next authorized action**.
3. **Stop.** Stage 3C needs Iman's approval of the proposal.

## If the job failed

1. Read `REPORT.md` (failure section), `checks.csv` and the Slurm log. Parity, identity, encoder, input, fixture and
   reuse failures stop the run before any score is used.
2. Repair the cause in V3 code only; V1/V2, freeze r1/r2 and every verified snapshot stay read-only.
3. Re-run the local checks with `CUDA_VISIBLE_DEVICES=`: ruff, the V3 test files (including
   `tests/test_v3_stage03b.py`), the fixtures.
4. Give me `sbatch slurm/v3_stage03b_encoders.sbatch <original_id>` to resume. A change to any `v3/*.py` file alters
   the plan fingerprint; then give me a fresh `sbatch slurm/v3_stage03b_encoders.sbatch` and say why.

## Rules

- Never call `sbatch`, `salloc` or `srun`, and never use the login-node GPU.
- No DINO forward passes, fits or large scans on the login node.
- Use `-A m5483_g` on every launcher. Put `%matplotlib inline` after the package imports. Run Python from the
  project root. Commit only when I ask.
