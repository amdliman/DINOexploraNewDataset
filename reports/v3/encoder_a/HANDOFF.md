# Round A implementation for PI review

The endpoint is the paired difference in physical-challenge IR-AP between archived physical SSL and original DINO, with seven labeled families for each fresh H1 fit. The three training panels each contain one family from each of seven crystal systems. Evaluation uses the same seven open development families in every cell. All four adapted encoders had unlabeled exposure to the full original training cohort. The intervention changes the labels available to the downstream probe.

The frozen [protocol](freeze_r1/protocol.json) identifies the panels, frame ordering, assay, controls and thresholds. The [implementation manifest](freeze_r1/implementation.json) pins the executable sources and configuration against Git base `e61190d`. The [CPU verification record](verification.json) describes the implementation tests. The Stage 5A proposal remains a paused draft.

## Work in one allocation

- Run 45 H1 fits for exactly 500 updates, including keyed short tail batches. Save the 180-update prefix during each of the 15 seven-family fits. Report the order digest, individual frame exposures and effective epochs for each fit and prefix.
- Compute 270 new condition scores. Reuse five H1/e020 heads across 30 full-label cells after state, decoded-candidate, ranked-match, operating-point and score parity checks. Reconstruct the historical Stage 3B decision separately.
- Fit 15 structural ridge probes and 30 acquisition classifiers. Measure structural discrimination against the coordinate prior and different-family donor. Reuse sealed Stage 2B nuisance, rank and Gram evidence. Rematch the full-label H1 predictions on signed 6 px and 16 px shifts, with common beam/edge support, a top-100 limit and the same donor at matched angle and depth.
- Recompute pooled metrics within 2,000 whole-family draws. Pair conditions, SSL seeds and training panels inside each draw. Replay whole score ties at 25, 50 and 100 FP/frame. Apply the registered B50 rate and exhaustion checks to each paired physical condition before awarding a win. The archived tolerance is 1 FP/frame at B50. Record the fraction of usable bootstrap draws separately.
- Verify the primary and noise-only contrasts independently from saved events, including all uncertainty draws, the guards and the spatial stopping rule. The [notebook](../../../notebooks/v3/Round_A.ipynb) uses the same saved decision, tables and figures. The job seals its output only after notebook execution and independent verification succeed.

## Resource estimate

Plan for **2–5 A100-hours** including the CPU work performed while the GPU is reserved. The launcher requests **one 40 GB A100, 32 logical CPUs, shared QOS, eight hours on `m5483_g`**. The expected range is an extrapolation. Node I/O, dense-label preparation, the score distribution and the number of distinct per-draw FP thresholds affect wall time.

| Component | Estimated wall hours | Basis |
|---|---:|---|
| Input checks, read/preprocess, token extraction and identity | 0.15–0.40 | 65,625 input-encoder frames including shifts and sign pairs. The archived original and adapted caches measured 0.71–0.85 s of forward time per 1,575 frames. Input realization, checkpoint reads, transfers and hashing dominate this item. |
| Subset targets and 22,500 H1 updates | 0.12–0.35 | Four 3B H1 fits of 500 updates took 6.50–6.58 s each. The 45 raw fits project to about five minutes, before per-subset target construction and bookkeeping. |
| Decode, score, replay and aggregate | 0.95–2.10 | 3B measured 7.6–8.4 s for H1 predictions per six-condition set. Its more extensive scorer processed 74 cells in 34.9 min with 16 workers. The replay measured a median of 27.7 s and a maximum of 79.5 s per detailed partition. Round A uses eight concurrent workers, 120 detailed cells, 180 point-only cells and paired common-TP error. |
| Ridge, spatial comparisons and controls | 0.35–1.00 | 2B measured 57–87 s per encoder for its representation pass. The additional uncertainty covers the new dense multi-output regressions, sorting occupancy scores, and 40 shifted full-label decodes with correct/donor rematching. |
| Independent verification, notebook and seal | 0.33–0.80 | The earlier independent replay checker took up to 32.5 s per partition. Round A independently integrates all 2,000 draws over 60 seven-family physical cells and checks receipts, spatial counts and decision rules. |

Peak estimates are **6–12 GB GPU memory, 22–46 GB host memory and 3–7 GB incremental scratch** including transient decoded tables. The 3B job measured 4.92 GB GPU, 10.48 GB parent RSS and 2.43 GB retained evidence. A 525-frame FP32 token grid is 206 MB. The largest transient candidate spool holds one encoder's 54 new partitions, about 0.8 GB at the archived 15 MB per decoded clean partition. Detailed ranked events and reference hits are retained for reconstruction. The launcher uses eight scoring workers within the single-GPU share. Account balance was not queried. [NERSC shared GPU limits](https://docs.nersc.gov/jobs/policy/)

Measured rate records are the [original cache](../../v2/stage_02/verified_job62758370/feature_cache/pretrained/meta.json), [adapted cache](../../v2/stage_02/verified_job62760694/feature_cache/physical_fixed_seed0_epoch010/meta.json), [3B resources](../stage_03b/verified_job63389149/resources.json), [3B scoring log](../stage_03b/verified_job63389149/slurm_63389149.out), [2B resources](../stage_02b/verified_job63313377/resources.json), [replay resources](../stage_03c_replay/verified_job63454506/resources.json) and [checker timing](../stage_03c_replay/verified_job63454506/independent_check/summary.json).

## PI launch

From the repository root:

```bash
sbatch slurm/v3_encoder_a.sbatch
```

The job writes `reports/v3/encoder_a/job_<id>/`. Start with `REPORT.md`, `decision.json`, `Round_A.executed.ipynb` and `independent_check/summary.json`. The folder includes the two figures, `run_matrix.csv`, all family/panel/seed contrasts, absolute scores, FP-rate replay and diagnostic tables, resource records and `SHA256SUMS`. A failed job stays writable and prints its resume command. The optional launcher argument is the original numeric job ID. The freeze fingerprint and per-unit receipts govern reuse. A completed seal prevents reopening the run.

**Next authorized action** — Iman reviews the frozen implementation and decides whether to launch Round A.
