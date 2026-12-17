# V3 Stage 3A handoff

**Done 2026-12-17.** Freeze r2 is sealed and Stage 3A is implemented against it (see the Stage 3A section of
`V3_STAGE_STATUS.md`). The next session verifies Iman's job with `prompts/v3_stage03a_verify_session_prompt.md`.
This prompt stays as the implementation record, updated to r2.

Work in `/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset`. I submit every job.

Earlier stages are verified:

- 1A `reports/v3/stage_01/verified_job63282574/` and 1B `reports/v3/stage_01b/verified_job63290017/`: both
  NO_MEANINGFUL_GAIN.
- 2A `reports/v3/stage_02/verified_job63305208/`: NO_REPAIR_NEEDED.
- 2B `reports/v3/stage_02b/verified_job63313377/`: PRIORITIZE_READOUT.
- 2C froze the Stage 3 readout design in `reports/v3/stage_02c/freeze_r1/` (sealed; `SHA256SUMS` sha256
  `d03991cd…`). The V3.3 amendment revised it as `reports/v3/stage_02c/freeze_r2/` (sealed; `SHA256SUMS` sha256
  `8ac0dcb3…`), which is authoritative. r1 stays unchanged.

This session implements Stage 3A exactly as frozen in r2, then hands me one `sbatch` command and stops. Any further
change to the freeze needs `freeze_r3/` and my approval (never edit r1 or r2).

## Read first

1. `V3_STAGE_STATUS.md`: the state table, identities and the Stage 2C r1 and r2 sections.
2. `reports/v3/stage_02c/freeze_r2/readout_proposal.json` (authoritative), its `REPORT.md` and `change_log.json`.
3. The master prompt `prompts/DINOv3_ExPLoRA_V3_Intensity_Aware_Physics_Guided_Staged_Agent_Prompt_Rev2.md` (V3.3):
   Sections 3 (operating rules), 7.0–7.5 (Stage 3) and 10 (handoff format).
4. Then the code to reuse:
   - `src/dinoexplora_pilot/probe.py` (`Detector`, `canonical_head`, `FreshFit`, `masked_bce_sum`);
   - `probe_targets.py` (`build_target`, `eligibility_mask`, `measure_training_mass`);
   - `v2/readouts.py` (`ImageFCN`, `INIT_SCHEME`, `init_seed`) and `v2/stage02.py` (`fit_readout`, `predict`);
   - `v2/head_study.py` (paired starts, parity with archived fits), `v2/features.py` (the block cache);
   - `v3/stage01.py` (inputs, partitions, evidence), `v3/scoring.py` (`match_frame` takes float coordinates),
     `v3/metrics.py` (`intensity_accuracy` for A_int), `v3/stage02.py` and `v3/stage02b.py` (wrong-frame and
     mean-map controls, padded shifts, common supports, evidence tags).

## Implement (V3 namespace only; V1/V2 and every verified snapshot stay read-only)

- `configs/pilot_v3.yaml`: a `stage03a` section with the pinned freeze digest, the heads, budgets, losses, s_train
  rule, shifts for H0-SA, workers and the output root `reports/v3/stage_03a/`.
- `src/dinoexplora_pilot/v3/readout.py`: H1/H2 branches, the token FCN (H3c/H3/H3m) with the fixed bilinear
  matrices, the IMG head with 4 outputs, keyed starts, dense targets with the frozen tie rule and counts, the losses,
  the training-only gradient audit, decode with float coordinates and strength.
- `src/dinoexplora_pilot/v3/stage03a.py` and the `readout` action in `__main__.py`. It writes the master prompt 7.3
  outputs listed in the proposal, the imbalance gate (HOLD = exit 3), `head_selection.json` with separate H* and
  H_I records by the frozen rules, receipts and resume.
- `src/dinoexplora_pilot/v3/fixtures03a.py`: the fixtures listed in the proposal, run first in the job.
- `report.py` and the master notebook Section 6: learning curves, scores and contrasts, content margins and their
  4 mrad mechanism, grid-tying shares, H0-SA, offsets and localization, strength calibration, selection.
- `verification/v3_check_stage03a.py` (`python -I`, no production imports).
- `slurm/v3_stage03a_readout.sbatch`: `-A m5483_g`, `gpu&hbm40g`, shared QOS, 1 A100, 32 CPUs, 4 h (r2 cost). It
  runs readout → notebook replay → checker → seal, and propagates any failure.
- `tests/test_v3_stage03a.py`; then the session prompt for verifying 3A.

## Agent checks before the handoff (login node, CPU only, `CUDA_VISIBLE_DEVICES=`)

- ruff; the V3 tests; all fixtures.
- Tiny CPU checks of the heads (shapes, parameter counts against the proposal, bitwise-equal H3/H3m starts,
  deterministic backward on CPU).
- No DINO forward passes, no fits on real data, no GPU.
- If a CPU smoke of the scoring path is useful, use stand-in heatmaps built from 1A candidates, as in 2A/2B, and
  delete the scratch run afterwards.

## Rules

- Never call `sbatch`, `salloc` or `srun`, and never use the login-node GPU.
- `%matplotlib inline` goes after the package imports.
- Use literal absolute paths in `find`/`du`.
- Commit only when I ask.
