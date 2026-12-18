# Stage 3C-1: frozen DINO tokens added to the image detector, with controls and the 3C-M diagnostic (V3.5)

Run `job_63397116`, written 2026-12-17 21:09:32 PST.

Supervised heads only (labels supervise every head); frozen original DINOv3 encoder; no SSL. Design freeze r2 (`reports/v3/stage_03c/freeze_r2`).

## Engineering checks

| Check | Status | Expected | Observed |
|---|---|---|---|
| V3-03C-fixtures | PASS | every 3C fixture, the CPU 3A fixtures and the Stage 1 metric fixtures | 194/194 |
| V3-03C-inputs | PASS | amendment, freeze r2, proposal r1, 1A/3A/3B snapshots, derangement, DINOv3 weights, V2 archive and random patch as pinned; training frames, targets and constants equal Stage 3A's sealed record; block-2 and block-11 training tokens = V2 cache | 15/15 fields equal 3A; cache max |diff| 0.0e+00 |
| V3-03C-parity | PENDING | see REPORT.md | not run |
| V3-03C-donors | PENDING | see REPORT.md | not run |
| V3-03C-init | PENDING | see REPORT.md | not run |
| V3-03C-encoder | PENDING | see REPORT.md | not run |
| V3-03C-fits | PENDING | see REPORT.md | not run |
| V3-03C-maps | PENDING | see REPORT.md | not run |
| V3-03C-scoring | PENDING | see REPORT.md | not run |
| V3-03C-telemetry | PENDING | see REPORT.md | not run |
| V3-03C-diagnostics | PENDING | see REPORT.md | not run |
| V3-03C-summary | PENDING | see REPORT.md | not run |

## Failure

```
Traceback (most recent call last):
  File "/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset/src/dinoexplora_pilot/v3/stage03c.py", line 1761, in hybrid
    summary = _execute(cfg, Path(config), roots, out, checks, workers)
              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset/src/dinoexplora_pilot/v3/stage03c.py", line 1948, in _execute
    paths, record = seed_similarity(job, td)
                    ^^^^^^^^^^^^^^^^^^^^^^^^
  File "/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset/src/dinoexplora_pilot/v3/stage03c.py", line 962, in seed_similarity
    rows = hy.tensor_distances(states[a], states[b], states["original"])
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset/src/dinoexplora_pilot/v3/hybrid.py", line 441, in tensor_distances
    raise ValueError("state keys differ: the encoders are not the same architecture")
ValueError: state keys differ: the encoders are not the same architecture
```

Expensive work stopped. Repair the cause above, then resume the same registered run with `sbatch slurm/v3_stage03c_hybrid.sbatch 63397116`.
