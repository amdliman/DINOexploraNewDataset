# Stage 1A: intensity-aware rescoring of the latest physical-transfer encoders (job 62941819)

Run `job_63277464`, written 2026-12-15 13:01:58 PST.

## Engineering checks

| Check | Status | Expected | Observed |
|---|---|---|---|
| V3-01A-fixtures | PASS | every hand-computed fixture | 95/95 |
| V3-01A-inputs | PASS | plan, encoder states, head fits, challenge manifest, family draws, dose and labels match the archive | primary recoverable: True; 31,104,362 archived candidates |
| V3-01A-calibration | FAIL | row->qx, col->qy, origin 128, 0.02 /A per px in files and manifests | 0/18 files |
| V3-01A-parity | PENDING | historical parity | not run |
| V3-01A-crosscheck | PENDING | head-study coordinates | not run |
| V3-01A-integrity | PENDING | canonical keys | not run |
| V3-01A-consistency | PENDING | equal-weight identities | not run |
| V3-01A-contrasts | PENDING | paired contrasts | not run |

## Failure

```
Traceback (most recent call last):
  File "/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset/src/dinoexplora_pilot/v3/stage01.py", line 864, in reevaluate
    summary = _execute(cfg, Path(config), roots, out, checks, budget_minutes, workers)
              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset/src/dinoexplora_pilot/v3/stage01.py", line 947, in _execute
    require(calibration.ok.all(), "reciprocal calibration differs from the archive convention")
  File "/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset/src/dinoexplora_pilot/v3/common.py", line 51, in require
    raise ValueError(message)
ValueError: reciprocal calibration differs from the archive convention
```

Expensive work stopped. Repair the cause above, then resume the same registered run with `sbatch slurm/v3_stage01_reevaluate.sbatch 63277464`.
