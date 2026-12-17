# Stage 2B: readout layers, patch grid, input representation and two-view features of the Stage 1A encoders

Run `job_63313377`, written 2026-12-15 23:14:49 PST.

## Engineering checks

| Check | Status | Expected | Observed |
|---|---|---|---|
| V3-2B-fixtures | PASS | every hand-computed fixture | 145/145 |
| V3-2B-inputs | PASS | pinned identities (resumed run; inputs not reloaded) | 140 pinned files |
| V3-2B-preprocessing | PASS | three identical channels (<= 1e-6), window in [0, 1], one window row per reference | channel max |diff| 1.2e-07 |
| V3-2B-replay | PASS | 10 partitions: H0 on block 2 of the 4-block extraction decodes to the 1A candidates | 10/10 |
| V3-2B-layers | PASS | V2 cache tokens (<= 1e-4), V2 AP (<= 1e-6), V2 mean maps (<= 1e-5), block-2 export candidates | 13/13 |
| V3-2B-translation | PASS | every shifted candidate inside the shifted common support; references kept on the support | 0 candidates outside; 229,800/253,815 clean references on the support |
| V3-2B-features | PASS | identity pair s_match = 1; finite similarity and retrieval for every encoder, block, pair and angle | identity |s_match - 1| <= 0.00e+00; finite True |
| V3-2B-integrity | PASS | feature rows, translation and layer candidate files, scoring draws | complete |

## Predeclared decision quantities (estimate [95% family interval], families > 0)

| Question | Quantity | Estimate [95%] | Families > 0 |
|---|---|---|---|
| Q1 | IR-AP head - max(wrong frame, mean map), block 2, clean, angle all | +0.1307 [+0.0879, +0.1843] | 7/7 |
| Q1 | IR-AP head - max(wrong frame, mean map), block 2, clean, angle 4 | -0.0108 [-0.0418, +0.0116] | 1/7 |
| Q1 | IR-AP head - max(wrong frame, mean map), block 5, clean, angle all | -0.0089 [-0.0378, +0.0060] | 1/7 |
| Q1 | IR-AP head - max(wrong frame, mean map), block 5, clean, angle 4 | -0.0126 [-0.0446, +0.0055] | 1/7 |
| Q1 | IR-AP head - max(wrong frame, mean map), block 8, clean, angle all | -0.0124 [-0.0498, +0.0058] | 2/7 |
| Q1 | IR-AP head - max(wrong frame, mean map), block 8, clean, angle 4 | -0.0205 [-0.0662, +0.0033] | 1/7 |
| Q1 | IR-AP head - max(wrong frame, mean map), block 11, clean, angle all | -0.0168 [-0.0555, +0.0051] | 1/7 |
| Q1 | IR-AP head - max(wrong frame, mean map), block 11, clean, angle 4 | -0.0221 [-0.0651, +0.0014] | 1/7 |
| Q2 | 7-way cross-family retrieval (chance 1/7), poisson, block 2, 4 mrad, all tokens | +0.9777 [+0.9696, +0.9856] | 7/7 |
| Q2 | 7-way cross-family retrieval (chance 1/7), optics_same_field, block 2, 4 mrad, all tokens | +0.8115 [+0.7848, +0.8465] | 7/7 |
| Q2 | 7-way cross-family retrieval (chance 1/7), counting, block 2, 4 mrad, all tokens | +0.8687 [+0.8133, +0.9184] | 7/7 |
| Q2 | within-frame top-1 retrieval (chance 1/256), poisson, block 2, 4 mrad | +0.9751 [+0.9636, +0.9863] | 7/7 |
| Q3 | content margin s_match - max(s_donor, s_mean), poisson, block 2, 4 mrad | +0.0427 [+0.0356, +0.0504] | 7/7 |
| Q3 | position-only similarity s_blank, identity, block 2, 4 mrad | +0.6521 [+0.6199, +0.6893] | 7/7 |
| Q2 | 7-way cross-family retrieval (chance 1/7), poisson, block 5, 4 mrad, all tokens | +0.9700 [+0.9585, +0.9800] | 7/7 |
| Q2 | 7-way cross-family retrieval (chance 1/7), optics_same_field, block 5, 4 mrad, all tokens | +0.8105 [+0.7781, +0.8468] | 7/7 |
| Q2 | 7-way cross-family retrieval (chance 1/7), counting, block 5, 4 mrad, all tokens | +0.8971 [+0.8492, +0.9389] | 7/7 |
| Q2 | within-frame top-1 retrieval (chance 1/256), poisson, block 5, 4 mrad | +0.9518 [+0.9339, +0.9680] | 7/7 |
| Q3 | content margin s_match - max(s_donor, s_mean), poisson, block 5, 4 mrad | +0.0636 [+0.0538, +0.0747] | 7/7 |
| Q3 | position-only similarity s_blank, identity, block 5, 4 mrad | +0.6797 [+0.6570, +0.7009] | 7/7 |
| Q2 | 7-way cross-family retrieval (chance 1/7), poisson, block 8, 4 mrad, all tokens | +0.9520 [+0.9449, +0.9584] | 7/7 |
| Q2 | 7-way cross-family retrieval (chance 1/7), optics_same_field, block 8, 4 mrad, all tokens | +0.7128 [+0.6631, +0.7630] | 7/7 |
| Q2 | 7-way cross-family retrieval (chance 1/7), counting, block 8, 4 mrad, all tokens | +0.9133 [+0.8752, +0.9473] | 7/7 |
| Q2 | within-frame top-1 retrieval (chance 1/256), poisson, block 8, 4 mrad | +0.8887 [+0.8675, +0.9081] | 7/7 |
| Q3 | content margin s_match - max(s_donor, s_mean), poisson, block 8, 4 mrad | +0.0895 [+0.0798, +0.1004] | 7/7 |
| Q3 | position-only similarity s_blank, identity, block 8, 4 mrad | +0.6868 [+0.6747, +0.6982] | 7/7 |
| Q2 | 7-way cross-family retrieval (chance 1/7), poisson, block 11, 4 mrad, all tokens | +1.0000 [+1.0000, +1.0000] | 7/7 |
| Q2 | 7-way cross-family retrieval (chance 1/7), optics_same_field, block 11, 4 mrad, all tokens | +0.9792 [+0.9632, +0.9930] | 7/7 |
| Q2 | 7-way cross-family retrieval (chance 1/7), counting, block 11, 4 mrad, all tokens | +0.9415 [+0.8955, +0.9818] | 7/7 |
| Q2 | within-frame top-1 retrieval (chance 1/256), poisson, block 11, 4 mrad | +0.8877 [+0.8730, +0.9014] | 7/7 |
| Q3 | content margin s_match - max(s_donor, s_mean), poisson, block 11, 4 mrad | +0.0987 [+0.0849, +0.1107] | 7/7 |
| Q3 | position-only similarity s_blank, identity, block 11, 4 mrad | +0.3581 [+0.3473, +0.3696] | 7/7 |
| Q4 | share of traced maxima that follow, row_8 | +0.3844 [+0.3541, +0.4142] | 7/7 |
| Q4 | FP on token-boundary pixels, row_8 | +0.4605 [+0.4381, +0.4775] | 7/7 |
| Q4 | share of traced maxima that follow, col_8 | +0.3372 [+0.3151, +0.3578] | 7/7 |
| Q4 | FP on token-boundary pixels, col_8 | +0.4627 [+0.4391, +0.4811] | 7/7 |
| Q4 | share of traced maxima that follow, row_16 | +0.9934 [+0.9916, +0.9950] | 7/7 |
| Q4 | FP on token-boundary pixels, row_16 | +0.4540 [+0.4320, +0.4727] | 7/7 |
| Q4 | FP on token-boundary pixels, unshifted | +0.4584 [+0.4360, +0.4775] | 7/7 |
| Q4 | IR-AP shift minus unshifted, row_1 | -0.0099 [-0.0232, +0.0026] | 2/7 |
| Q4 | IR-AP shift minus unshifted, row_5 | -0.0077 [-0.0332, +0.0118] | 5/7 |
| Q4 | IR-AP shift minus unshifted, row_8 | -0.0126 [-0.0407, +0.0094] | 4/7 |
| Q4 | IR-AP shift minus unshifted, row_16 | -0.0019 [-0.0025, -0.0015] | 0/7 |
| Q6 | physical minus original, cross-family retrieval, poisson, block 2, 4 mrad | +0.0053 [+0.0033, +0.0074] | 7/7 |
| Q6 | poisson_only minus original, cross-family retrieval, poisson, block 2, 4 mrad | +0.0053 [+0.0034, +0.0075] | 7/7 |
| Q6 | physical minus original, cross-family retrieval, poisson, block 11, 4 mrad | -0.0000 [-0.0001, +0.0000] | 0/7 |
| Q6 | poisson_only minus original, cross-family retrieval, poisson, block 11, 4 mrad | -0.0000 [-0.0001, -0.0000] | 0/7 |

Retrospective, inference-only diagnostics on the seven open development families with the development-selected encoders. Strata use the clean nominal references and Stage 2A tags ('low evidence under this diagnostic'). The optics pairs other than defocus_p_B/m_C also change the thermal field (rho 0.95). I_ref is a potential-derived peak height. The scientific reading stays PENDING until the agent has verified this evidence.
