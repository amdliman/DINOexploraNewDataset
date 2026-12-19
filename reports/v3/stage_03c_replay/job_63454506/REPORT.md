# Stage 3C replay r3: common false-positive budgets, error anatomy and the direct SSL check (saved predictions)

Run `job_63454506`, written 2026-12-18 17:24:00 PST. Protocol `3C-R3` (freeze `reports/v3/stage_03c/freeze_r3`). Retrospective and descriptive: development labels set every cap cutoff; none is a deployable threshold.

## Registered conclusions (unchanged by this replay)

- 3B H1/e020 physical − original IR-AP +0.0021 [−0.0016, +0.0043]: **NO_MEANINGFUL_GAIN**.
- 3C-1 e050 HYB-orig − IMG IR-AP +0.0172 [−0.0050, +0.0447], weakest-quarter guard −0.0598 [−0.0823, −0.0451]: **INCONCLUSIVE**.

## Engineering checks

| Check | Status | Expected | Observed |
|---|---|---|---|
| V3-3CR-fixtures | PASS | every replay fixture | 13/13 |
| V3-3CR-pins | PASS | freeze r3 SHA256SUMS and files; configuration = frozen rules; 1A/3A/3B/3C manifests; family resamples (= 1A provenance); both decision_inputs.json | freeze 6d9713d3bf43; stage01a bbaa7ee62814, stage03a ad3e837aaae0, stage03b a3d63bafeea5, stage03c 54f8595ae74b |
| V3-3CR-inputs | PASS | every consumed file re-hashed and equal to its snapshot manifest | 231/231 files |
| V3-3CR-parity | PASS | joins, ranks, global rows, ranked and op_px2 rematch, strata, registered metrics (1e-9) | 44/44 partitions; failed panels none |
| V3-3CR-decision-parity | PASS | 3B H1/e020 (6) and 3C e050 (4) decision inputs: estimate, bounds, seeds within 1e-9, families exact | 10/10 equal (delta_rp not applicable); max |diff| 0.0e+00 |
| V3-3CR-invariants | PASS | greedy TP <= op TP at 0.5 in every frame; no competing-assignment exception; categories sum to 1 and found = recall in every cell | greedy > op in 0 frames; 0 exceptions; max identity gap 2.2e-16 |
| V3-3CR-caps | PASS | achieved rate <= B; next group > B unless exhausted; cutoff >= last group score; the evaluated rate equals the bisection's | 44/44 partitions |
| V3-3CR-integrity | PASS | one receipt per partition bound to the plan; every summary table written | 44/44 receipts; missing tables none |

## Panel A at the primary cap (descriptive)

- Weakest-quarter recall, HYB-orig − IMG at B650: -0.0064 [-0.0208, +0.0137] (seeds -0.0093, -0.0034; 1/7 families positive): **LOSS_BOUNDED_WITHIN_0.03** against −0.03. Rate-matched at the point row: True (100.0% of draws) .
- Same matcher at ranked 0.5: -0.0598 [-0.0823, -0.0451]; change cap − 0.5: +0.0534 [+0.0369, +0.0722]; share of the 0.5 gap removed at matched burden: 0.89.

## Panel B: does physical SSL improve detection at practical FP rates?

| Budget | Physical − original, intensity-weighted recall | Seeds | Rate-matched | Reading | Physical − Poisson | Physical-specific |
|---|---|---|---|---|---|---|
| B25 | -0.0020 [-0.0038, -0.0000] | -0.0019, -0.0021 | True (100%)  | **NO_PRACTICAL_GAIN** | -0.0005 [-0.0010, +0.0002] | False |
| B50 | -0.0021 [-0.0048, -0.0002] | -0.0020, -0.0021 | True (100%)  | **NO_PRACTICAL_GAIN** | -0.0006 [-0.0010, -0.0001] | False |
| B100 | -0.0019 [-0.0049, +0.0003] | -0.0018, -0.0021 | True (100%)  | **NO_PRACTICAL_GAIN** | -0.0001 [-0.0005, +0.0003] | False |

**Answer: NO** (YES only if every practical budget reads PRACTICAL_GAIN). The registered 3B decision stays NO_MEANINGFUL_GAIN.

## Operating points (physical composite; seed means; point estimates, intervals in operating.csv)

| Arm | Rule | FP/frame | Recall | Intensity-weighted | Strongest 10% | Weakest 25% | Precision | MAE px |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A:IMG:mean | B25 | 25.0 | 0.0851 | 0.2583 | 0.2946 | 0.0275 | 0.6222 | 0.6654 |
| A:IMG:mean | B50 | 50.0 | 0.1136 | 0.3057 | 0.3602 | 0.0426 | 0.5236 | 0.7397 |
| A:IMG:mean | B100 | 100.0 | 0.1506 | 0.3603 | 0.4341 | 0.0618 | 0.4216 | 0.8201 |
| A:IMG:mean | B650 | 650.0 | 0.3374 | 0.5477 | 0.6481 | 0.2011 | 0.2008 | 1.0340 |
| A:IMG:mean | B850 | 850.0 | 0.3833 | 0.5806 | 0.6746 | 0.2496 | 0.1791 | 1.0621 |
| A:IMG:mean | R050 | 874.7 | 0.3886 | 0.5837 | 0.6777 | 0.2572 | 0.1772 | 1.0640 |
| A:IMG:mean | END | 1374.6 | 0.4783 | 0.6461 | 0.7409 | 0.3752 | 0.1441 | 1.1019 |
| A:HYB-orig:mean | B25 | 25.0 | 0.0923 | 0.2726 | 0.3410 | 0.0209 | 0.6409 | 0.6992 |
| A:HYB-orig:mean | B50 | 50.0 | 0.1253 | 0.3319 | 0.4252 | 0.0334 | 0.5478 | 0.7720 |
| A:HYB-orig:mean | B100 | 100.0 | 0.1665 | 0.3950 | 0.5103 | 0.0516 | 0.4460 | 0.8479 |
| A:HYB-orig:mean | B650 | 650.0 | 0.3550 | 0.5759 | 0.7062 | 0.1948 | 0.2090 | 1.0460 |
| A:HYB-orig:mean | B850 | 850.0 | 0.3998 | 0.6048 | 0.7291 | 0.2525 | 0.1854 | 1.0708 |
| A:HYB-orig:mean | R050 | 659.4 | 0.3571 | 0.5770 | 0.7069 | 0.1974 | 0.2076 | 1.0471 |
| A:HYB-orig:mean | END | 1261.5 | 0.4740 | 0.6540 | 0.7708 | 0.3518 | 0.1539 | 1.1014 |
| A:HYB-wf:mean | B25 | 25.0 | 0.0865 | 0.2580 | 0.3180 | 0.0186 | 0.6256 | 0.7077 |
| A:HYB-wf:mean | B50 | 50.0 | 0.1207 | 0.3249 | 0.4184 | 0.0307 | 0.5386 | 0.7784 |
| A:HYB-wf:mean | B100 | 100.0 | 0.1628 | 0.3946 | 0.5206 | 0.0489 | 0.4406 | 0.8515 |
| A:HYB-wf:mean | B650 | 650.0 | 0.3478 | 0.5770 | 0.7203 | 0.1951 | 0.2057 | 1.0465 |
| A:HYB-wf:mean | B850 | 850.0 | 0.3924 | 0.6062 | 0.7426 | 0.2498 | 0.1826 | 1.0729 |
| A:HYB-wf:mean | R050 | 746.2 | 0.3697 | 0.5916 | 0.7318 | 0.2210 | 0.1934 | 1.0603 |
| A:HYB-wf:mean | END | 1277.3 | 0.4713 | 0.6567 | 0.7842 | 0.3554 | 0.1516 | 1.1075 |
| B:original:shared | B25 | 25.0 | 0.0467 | 0.1870 | 0.2454 | 0.0080 | 0.4749 | 0.9096 |
| B:original:shared | B50 | 50.0 | 0.0671 | 0.2343 | 0.3102 | 0.0143 | 0.3936 | 0.9543 |
| B:original:shared | B100 | 100.0 | 0.0956 | 0.2867 | 0.3803 | 0.0254 | 0.3162 | 1.0060 |
| B:original:shared | B650 | 650.0 | 0.2678 | 0.4792 | 0.5900 | 0.1373 | 0.1662 | 1.1518 |
| B:original:shared | B850 | 850.0 | 0.3143 | 0.5157 | 0.6216 | 0.1817 | 0.1518 | 1.1699 |
| B:original:shared | R050 | 1397.4 | 0.4203 | 0.5825 | 0.6716 | 0.3144 | 0.1271 | 1.2005 |
| B:original:shared | END | 1834.7 | 0.4819 | 0.6104 | 0.6888 | 0.4262 | 0.1128 | 1.2135 |
| B:physical:mean | B25 | 25.0 | 0.0480 | 0.1850 | 0.2441 | 0.0078 | 0.4816 | 0.9137 |
| B:physical:mean | B50 | 50.0 | 0.0684 | 0.2323 | 0.3070 | 0.0140 | 0.3984 | 0.9565 |
| B:physical:mean | B100 | 100.0 | 0.0971 | 0.2848 | 0.3753 | 0.0252 | 0.3197 | 1.0087 |
| B:physical:mean | B650 | 650.0 | 0.2692 | 0.4784 | 0.5864 | 0.1346 | 0.1670 | 1.1551 |
| B:physical:mean | B850 | 850.0 | 0.3152 | 0.5149 | 0.6191 | 0.1795 | 0.1521 | 1.1732 |
| B:physical:mean | R050 | 1355.3 | 0.4124 | 0.5767 | 0.6669 | 0.3018 | 0.1284 | 1.2009 |
| B:physical:mean | END | 1807.3 | 0.4758 | 0.6055 | 0.6854 | 0.4196 | 0.1130 | 1.2143 |
| B:poisson_only:mean | B25 | 25.0 | 0.0483 | 0.1854 | 0.2451 | 0.0079 | 0.4832 | 0.9120 |
| B:poisson_only:mean | B50 | 50.0 | 0.0687 | 0.2328 | 0.3078 | 0.0141 | 0.3994 | 0.9556 |
| B:poisson_only:mean | B100 | 100.0 | 0.0974 | 0.2849 | 0.3758 | 0.0254 | 0.3204 | 1.0084 |
| B:poisson_only:mean | B650 | 650.0 | 0.2695 | 0.4783 | 0.5865 | 0.1352 | 0.1671 | 1.1549 |
| B:poisson_only:mean | B850 | 850.0 | 0.3155 | 0.5148 | 0.6193 | 0.1800 | 0.1523 | 1.1732 |
| B:poisson_only:mean | R050 | 1353.4 | 0.4124 | 0.5765 | 0.6669 | 0.3017 | 0.1285 | 1.2005 |
| B:poisson_only:mean | END | 1805.8 | 0.4758 | 0.6054 | 0.6854 | 0.4192 | 0.1131 | 1.2139 |

## Weakest-quarter misses (fractions of weak references; composite, seed means)

| Arm | Rule | Found | Candidate generation | Confidence ranking | Competing |
|---|---|---:|---:|---:|---:|
| A:IMG:mean | B100 | 0.0618 | 0.6248 | 0.3134 | 0.0000 |
| A:IMG:mean | B650 | 0.2011 | 0.6248 | 0.1740 | 0.0000 |
| A:IMG:mean | R050 | 0.2572 | 0.6248 | 0.1180 | 0.0000 |
| A:IMG:mean | END | 0.3752 | 0.6248 | 0.0000 | 0.0000 |
| A:HYB-orig:mean | B100 | 0.0516 | 0.6482 | 0.3002 | 0.0000 |
| A:HYB-orig:mean | B650 | 0.1948 | 0.6482 | 0.1570 | 0.0000 |
| A:HYB-orig:mean | R050 | 0.1974 | 0.6482 | 0.1543 | 0.0000 |
| A:HYB-orig:mean | END | 0.3518 | 0.6482 | 0.0000 | 0.0000 |
| A:HYB-wf:mean | B100 | 0.0489 | 0.6446 | 0.3065 | 0.0000 |
| A:HYB-wf:mean | B650 | 0.1951 | 0.6446 | 0.1603 | 0.0000 |
| A:HYB-wf:mean | R050 | 0.2210 | 0.6446 | 0.1344 | 0.0000 |
| A:HYB-wf:mean | END | 0.3554 | 0.6446 | 0.0000 | 0.0000 |
| B:original:shared | B100 | 0.0254 | 0.5738 | 0.4007 | 0.0000 |
| B:original:shared | B650 | 0.1373 | 0.5738 | 0.2889 | 0.0000 |
| B:original:shared | R050 | 0.3144 | 0.5738 | 0.1117 | 0.0000 |
| B:original:shared | END | 0.4262 | 0.5738 | 0.0000 | 0.0000 |
| B:physical:mean | B100 | 0.0252 | 0.5803 | 0.3944 | 0.0000 |
| B:physical:mean | B650 | 0.1346 | 0.5803 | 0.2850 | 0.0000 |
| B:physical:mean | R050 | 0.3018 | 0.5803 | 0.1178 | 0.0000 |
| B:physical:mean | END | 0.4196 | 0.5803 | 0.0000 | 0.0000 |
| B:poisson_only:mean | B100 | 0.0254 | 0.5808 | 0.3938 | 0.0000 |
| B:poisson_only:mean | B650 | 0.1352 | 0.5808 | 0.2840 | 0.0000 |
| B:poisson_only:mean | R050 | 0.3017 | 0.5808 | 0.1175 | 0.0000 |
| B:poisson_only:mean | END | 0.4192 | 0.5808 | 0.0000 | 0.0000 |

## Closing recommendation (freeze Section 5.3; rule output, PENDING verification)

- IMG weak-miss shares at B650: generation 0.782, ranking 0.218, competing 0.000; largest category by family: generation, generation, generation, generation, generation, generation, generation.
- Step (a): **matched-probe input comparison (alternatives Section 2)**. rule output; a separate PI decision is required before any experiment.

Scope: seven reused development families, one dose, simulated data, an A7 reference-strength proxy, no independent or experimental confirmation. Recalled weak A7 peaks are not evidence of diffuse-order recovery. The scientific decision is PENDING until the agent verifies this job.
