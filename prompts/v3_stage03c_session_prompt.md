# V3 Stage 3C-1 + 3C-M handoff

> **Historical handoff.** Job 63426720 has been verified. Follow the [V3.6 session index](README.md) for the next task. Do not resubmit or resume this job from the commands below.

**Done 2026-12-17.** Stage 3C-1 + 3C-M is implemented under the V3.5 amendment and design freeze r2, and passed its
CPU checks (see the Stage 3C-1 section of `V3_STAGE_STATUS.md`). The next session verifies Iman's job with
`prompts/v3_stage03c_verify_session_prompt.md`. This prompt stays as the implementation record.

Work in `/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset`. I submit every job.

Earlier stages are verified: 1A and 1B NO_MEANINGFUL_GAIN; 2A NO_REPAIR_NEEDED; 2B PRIORITIZE_READOUT; 3A
HEAD_SELECTED (H\* = H1/e020, H_I = H2/e020 PROVISIONAL, IMG strongest); 3B NO_MEANINGFUL_GAIN under every locked
detector (`reports/v3/stage_03b/verified_job63389149/`). The amendment
`prompts/V3_5_Stage_3C1_Hybrid_IMG_DINO_Mechanism_Approved_Amendment.md` (sha256 `3765b70a…`) approves Stage 3C-1
(IMG vs IMG + zero-initialized frozen block-2 DINO, wrong-frame and random-patch controls, head seeds h0/h1, e050
primary) and 3C-M, with bounded diagnostics. Not authorized: 3C-2, Stages 4–5, new SSL, the independent holdout.

## What was done

1. **Freeze r2** sealed before any 3C result: `reports/v3/stage_03c/freeze_r2/` (`DESIGN.md`, `matrix.json`,
   `sources.json`, the builder; SHA256SUMS sha256 `1869d1b9…`), every scoped difference from proposal r1 recorded
   (DESIGN.md Section 2). Proposal r1 unchanged.
2. **Code (V3 namespace only):** `configs/pilot_v3.yaml` `stage03c`; `v3/hybrid.py`, `v3/stage03c.py`,
   `v3/fixtures03c.py`, the `hybrid` action; `report.py` (`load_job_3c`, 8 `fig_3c_*`); notebook Section 6C;
   `verification/v3_check_stage03c.py`; `slurm/v3_stage03c_hybrid.sbatch`; `tests/test_v3_stage03c.py`.
3. **Records:** the master prompt's V3.5 pointers and Section 11; `V3_STAGE_STATUS.md`.
4. **CPU checks:** ruff clean; 96 V3 tests; 48/48 fixtures; pins and plan on the real files; a CPU smoke of the fit
   loop; the parity helpers on the sealed 3A records; synthetic summary tables, D reading, figures and notebook 6C.
   Three bugs found and fixed before handoff (see the status file).

## Command for Iman

```
cd /pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
sbatch slurm/v3_stage03c_hybrid.sbatch
```

1 A100 40 GB, 32 CPUs, shared QOS, account m5483_g, 4 h limit; about 2.4–3.0 A100-h; evidence about 3.5 GB in
`reports/v3/stage_03c/job_<id>/`. Return the job ID only.

## Rules

- Never call `sbatch`, `salloc` or `srun`, and never use the login-node GPU.
- Use `-A m5483_g` on every launcher. Put `%matplotlib inline` after the package imports. Run Python from the
  project root. Commit only when I ask.
