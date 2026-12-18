# V3 Stage 3B handoff

**Done 2026-12-17.** Stage 3B is implemented under the V3.4 amendment and passed its CPU checks (see the Stage 3B
section of `V3_STAGE_STATUS.md`). The next session verifies Iman's job with
`prompts/v3_stage03b_verify_session_prompt.md`. This prompt stays as the implementation record.

Work in `/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset`. I submit every job.

Earlier stages are verified: 1A and 1B NO_MEANINGFUL_GAIN; 2A NO_REPAIR_NEEDED; 2B PRIORITIZE_READOUT; 3A
HEAD_SELECTED (`reports/v3/stage_03a/verified_job63381268/`: H\* = H1/e020, H_I = H2/e020 PROVISIONAL, 4 mrad
unresolved, IMG strongest). The amendment `prompts/V3_4_Stage_3B_IMG_Stage_3C_Amendment.md` (sha256 `2f14c3ab…`)
approves the five-encoder matrix and, conditionally, the matched secondary H2 endpoint.

This session implements Stage 3B only, hands me one `sbatch` command and stops. No new SSL, no independent holdout,
no retroactive re-selection, no broad tuning.

## Read first

1. `V3_STAGE_STATUS.md`: the state table, identities and the Stage 3A verified result.
2. The amendment (Sections 2.1–2.3 and 4).
3. The master prompt (Sections 3, 7.4, 9.1, 10 and 11).
4. The code to reuse: `v3/stage03a.py` (fits, predictions, decoding, partitions, controls, `Evidence`),
   `v3/stage02.py` (pins, intervals, receipts), `v3/stage01.py` (inputs, archived encoders), `report.py`, the
   3A checker.

## Implement (V3 namespace only; V1/V2, freeze r1/r2 and every verified snapshot stay read-only)

- `configs/pilot_v3.yaml` `stage03b`: amendment pin, 3A snapshot and selections, V2 pins of the five encoders and
  their archived H0 fits, the matrix, the Stage 1 decision rules, the H2 increment target.
- `v3/stage03b.py`, `v3/fixtures03b.py` and the `encoders` action: per SSL encoder, H0 refit to 50 epochs under
  exact parity with its archived history (the e020 head is its prefix), H1/H2 to 20 epochs, predictions, 72
  partitions; the original and IMG reused from the 3A snapshot (rescored and mask-checked); H0/e050 draws reused from
  1A; seed-paired contrasts, head effects, interactions, IMG gaps, strength, mechanism and strata; the Stage 1
  reading per detector; receipts and resume.
- `report.py` and the notebook Section 6B; `verification/v3_check_stage03b.py` (`python -I`);
  `slurm/v3_stage03b_encoders.sbatch` (`-A m5483_g`, `gpu&hbm40g`, shared, 1 A100, 32 CPUs, 2 h);
  `tests/test_v3_stage03b.py`; the verification session prompt.

## Agent checks before the handoff (login node, CPU only, `CUDA_VISIBLE_DEVICES=`)

- ruff; the V3 tests; the fixtures; a dry run of the pins and plan.
- A CPU dry run on the real 1A/3A evidence with the SSL encoders stood in by the original's partitions; the
  independent checker on that mock job; a notebook replay. Scratch runs stay in the session scratchpad.
- No DINO forward passes, no fits on real data, no GPU.

## Rules

- Never call `sbatch`, `salloc` or `srun`, and never use the login-node GPU.
- `%matplotlib inline` goes after the package imports. Use literal absolute paths in `find`/`du`.
- Commit only when I ask.
