# V3.11 · Does fine-tuning DINO make Bragg spots easier to locate?

**Recommendation to Iman · Accept `STOP` after Round A.** Keep original DINOv3 as the encoder reference. Neither tested self-supervised adaptation delivered the prespecified useful gain. The data do not justify Round B. Stage 5A stays paused.

**Physical SSL did not make up for fewer labeled families.** With original DINO frozen, training the head on seven families instead of 21 cost 0.06417 IR-AP. Switching to physical SSL at seven families left a gap of 0.06486 to that same 21-family reference.

## What the experiment established

The adapted encoders had already seen all 21 training families without Bragg labels. Round A kept each encoder frozen and trained a fresh copy of the same small H1 head for 500 updates. Only this head saw Bragg labels. It predicted centers and offsets from normalized block-2 features. The 21-family comparison reuses [Stage 3B](../reports/v3/stage_03b/verified_job63389149/REPORT.md).

Higher intensity-recall average precision (IR-AP) is better. Differences below use the four registered physical conditions and a 2-pixel localization tolerance. Brackets give paired 95% family intervals.

| Labeled training families | Comparison | Change in IR-AP |
|---|---|---:|
| **7 vs 7, primary** | **Physical SSL − original** | **−0.00068 [−0.00228, +0.00062]** |
| 7 vs 7 | Poisson-only SSL − original | −0.00025 [−0.00202, +0.00116] |
| 7 vs 7 | Physical SSL − Poisson-only SSL | −0.00044 [−0.00063, −0.00023] |
| 21 vs 21 | Physical SSL − original | +0.00213 [−0.00156, +0.00429] |
| 21 vs 21 | Poisson-only SSL − original | +0.00275 [−0.00093, +0.00494] |
| 7 vs 21 | Physical SSL − full-label original | −0.06486 [−0.09120, −0.04575] |
| 7 vs 21 | Original − full-label original | −0.06417 [−0.09124, −0.04470] |

- For both adaptations at seven and 21 families, the upper bounds versus original DINO fall below the prespecified **+0.010**. At seven families the physical effect was negative in all three training subsets and both SSL seed averages. Small effects remain possible.
- The direct comparison at seven families slightly favors **Poisson-only SSL**. At 50 false positives per frame, the change in intensity-weighted recall for physical SSL versus original was −0.00351 [−0.00473, −0.00220].
- To claim **seven families could substitute for 21**, the lower bound had to exceed **−0.010** and the safeguards had to pass. Even the upper bounds were below −0.044. This rules out the proposed substitution here.

## What the tokens preserved

At 4 mrad, tokens at the same location identified the correct specimen among seven across independent Poisson draws **97.8%** of the time for original DINO and **98.3%** for physical SSL. Can the head also place the correct spots within two pixels?

With the 21-family head on clean data, **M(k)** measures how much more recall the top 100 predictions give on the correct frame than on a different family's frame matched by angle and depth. Both sets of predictions are scored against the same reference spots after undoing a shift of *k* pixels. The unshifted advantage **M(0)** shrank with angle.

| Encoder | 1 mrad | 2 mrad | 4 mrad |
|---|---:|---:|---:|
| Original | +11.12 pp | +5.22 pp | +0.87 pp |
| Physical SSL | +11.10 pp | +5.08 pp | +0.82 pp |

Values are percentage points of recall above the donor control. At 4 mrad the head gained less than one point from the correct frame with either encoder.

The seven-family noise test showed no clear improvement. Physical SSL changed the clean-to-counted IR-AP drop by +0.00147 [−0.00015, +0.00354], where positive means a larger loss. These diagnostics do not establish useful denoising or identify the cause of the localization difficulty.

## Why Round B stays closed

Round B would train the encoder to track positions inside a 16-pixel patch. The [registered rule](../reports/v3/encoder_a/freeze_r1/protocol.json) required positive lower bounds for **both** M(0) and **M(16) − M(6)** in **both** encoders, averaged across angles. A positive gap would mean a six-pixel shift lost more frame-specific information than a full-patch shift.

| Encoder | M(0) [95%] | M(16) − M(6) [95%] |
|---|---:|---:|
| Original | +0.05738 [+0.04374, +0.08670] | −0.00143 [−0.00359, +0.00025] |
| Physical SSL | +0.05665 [+0.04240, +0.08677] | −0.00163 [−0.00377, +0.00005] |

Both encoders passed the first test. Neither passed the shift test. Even the small positive gaps at 4 mrad had intervals spanning zero. The results leave the proposed mechanism unproven.

**The results are exploratory.** Evaluation used seven separate development families reused across studies, one simulated counting dose and potential-derived A7 references. The 2,000 resamples quantify family variation conditional on the chosen subsets and seeds. Conclusions apply to these archived adaptations and H1. Other objectives, supervised end-to-end tuning, independent materials and experimental data remain untested by this comparison.

## Evidence and VS Code handoff

This review covers [commit c7b01a0](https://github.com/amdliman/DINOexploraNewDataset/commit/c7b01a05daa5a0d478166d4e469f8303497ec0a3) for job `63501564`. The [report](../reports/v3/encoder_a/job_63501564/REPORT.md), [decision data](../reports/v3/encoder_a/job_63501564/decision.json) and [independent check](../reports/v3/encoder_a/job_63501564/independent_check/summary.json) agree. The checker reports 60 primary condition cells and 2,000 family draws. This review reapplied the [V3.10 rules](V3_10_DINO_Encoder_Decision.md) to the published summaries and checked the 49 [frozen file hashes](../reports/v3/encoder_a/freeze_r1/SHA256SUMS) and the [manifest hash](../reports/v3/encoder_a/job_63501564/freeze.sha256.txt). The bulk predictions and executed notebook were outside this GitHub review.

**This review leaves PI sign-off with Iman.** Use the following documentation steps only when he explicitly accepts the result.

1. Fetch `origin/main` safely and preserve all local changes. Read the current [stage status](../V3_STAGE_STATUS.md). If acceptance is already recorded, report that and stop.
2. Record Iman's actual acceptance and date in the active PI approval and next-action fields of `V3_STAGE_STATUS.md`. Retain job `63501564`, the registered `STOP` decision and the earlier history. State that this encoder investigation is closed and no further run is authorized.
3. Return the short status diff and stop. Preserve the freeze, sealed outputs, notebooks and Stage 5A draft. Keep the expanded training pool, retired V1 test and all fresh validation and test families closed. Do not rerun A, implement B, start a detector study or launch any job.
