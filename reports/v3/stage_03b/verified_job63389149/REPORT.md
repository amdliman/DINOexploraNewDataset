# Stage 3B: the archived Stage 1A encoders under the locked Stage 3A readouts (V3.4)

Run `job_63389149`, written 2026-12-17 17:06:17 PST.

Supervised readouts on frozen encoder tokens (labels supervise every head). The SSL encoders are the archived Stage 1A checkpoints; no SSL was run here.

## Engineering checks

| Check | Status | Expected | Observed |
|---|---|---|---|
| V3-03B-fixtures | PASS | every 3B fixture, the CPU 3A fixtures and the Stage 1 metric fixtures | 167/167 |
| V3-03B-inputs | PASS | amendment, freeze r2, 1A/2A/2B/3A snapshots and the V2 archive as pinned; training frames, targets and constants equal Stage 3A's sealed record; original block-2 tokens = V2 cache | 15/15 fields equal 3A; cache block 2 max |diff| 0.0e+00 |
| V3-03B-parity | PASS | per SSL encoder: H0 start, batch orders, the archived 50-epoch state and per-update history; the 1A candidates and draws on six conditions | 84/84 |
| V3-03B-identity | PASS | per SSL encoder: H1/H2 centre = H0 and H2 offset = H1 (every update, maps, candidates) | 164/164 |
| V3-03B-encoder | PASS | each encoder's archived digest, eval mode and no gradients at every recorded point | 33/33 recorded states |
| V3-03B-fits | PASS | per SSL encoder: H0 1,250 and H1/H2 500 finite updates with every epoch state and the registered batch order | 12/12 complete |
| V3-03B-reuse | PASS | Stage 3A protocol, metric specification, weights and versions unchanged; its H1/e020 and IMG/e020 clean partitions and the original's controls rescored bitwise; anchors inside the decode masks | 27/27; IMG comparable |
| V3-03B-integrity | PASS | sealed partitions, controls and candidate tables | 72/72 partitions, 30/30 controls, 108/108 candidate tables |
| V3-03B-consistency | PASS | light AP, IR-AP and operating recalls equal the full partition metrics (<= 1e-9) | max |diff| 0.0e+00 over 72 partitions |
| V3-03B-summary | PASS | every table; the Stage 1 reading of the three locked detectors; finite maps; H2 on all five encoders | H0/e020 NO_MEANINGFUL_GAIN; H0/e050 NO_MEANINGFUL_GAIN; H1/e020 NO_MEANINGFUL_GAIN; non-finite map values 0; H2 increment 0.023 A100-h |

## Composite IR-AP @ 2 px (frame-balanced, linear)

| Encoder | H0/e020 | H0/e050 | H1/e020 | IMG/e020 | IMG/e050 |
|---|---|---|---|---|---|
| original | 0.2024 | 0.2112 | 0.2198 | - | - |
| early_physical_s0_u500 | 0.2047 | 0.2117 | 0.2221 | - | - |
| early_physical_s1_u500 | 0.2044 | 0.2112 | 0.2217 | - | - |
| early_poisson_only_s0_u500 | 0.2056 | 0.2119 | 0.2229 | - | - |
| early_poisson_only_s1_u500 | 0.2050 | 0.2112 | 0.2221 | - | - |
| IMG | - | - | - | 0.3173 | 0.3335 |

## Stage 1 hierarchy per locked detector (physical composite; H1/e020 is primary)

| Detector | physical - original | Poisson - original | physical - Poisson | Reading |
|---|---|---|---|---|
| H0/e020 | +0.0022 [-0.0017, +0.0049] (seeds +0.0023, +0.0020) | +0.0029 [-0.0013, +0.0057] (seeds +0.0032, +0.0026) | -0.0007 [-0.0010, -0.0004] (seeds -0.0008, -0.0006) | NO_MEANINGFUL_GAIN (the physical - original IR-AP upper bound lies below the planning delta) |
| H0/e050 | +0.0002 [-0.0026, +0.0016] (seeds +0.0004, -0.0000) | +0.0003 [-0.0027, +0.0020] (seeds +0.0007, -0.0001) | -0.0001 [-0.0006, +0.0003] (seeds -0.0003, +0.0000) | NO_MEANINGFUL_GAIN (the physical - original IR-AP upper bound lies below the planning delta) |
| H1/e020 | +0.0021 [-0.0016, +0.0043] (seeds +0.0023, +0.0019) | +0.0027 [-0.0009, +0.0049] (seeds +0.0031, +0.0024) | -0.0006 [-0.0009, -0.0004] (seeds -0.0008, -0.0004) | NO_MEANINGFUL_GAIN (the physical - original IR-AP upper bound lies below the planning delta) |

## Head effects and head-by-encoder interactions (composite IR-AP)

- original H1/e020 - H0/e020: +0.0174 [+0.0085, +0.0254] (seeds +0.0174)
- early_physical_s0_u500 H1/e020 - H0/e020: +0.0174 [+0.0094, +0.0244] (seeds +0.0174)
- early_physical_s1_u500 H1/e020 - H0/e020: +0.0173 [+0.0094, +0.0243] (seeds +0.0173)
- early_poisson_only_s0_u500 H1/e020 - H0/e020: +0.0173 [+0.0092, +0.0244] (seeds +0.0173)
- early_poisson_only_s1_u500 H1/e020 - H0/e020: +0.0172 [+0.0091, +0.0242] (seeds +0.0172)
- physical H1/e020 - H0/e020: +0.0173 [+0.0094, +0.0243] (seeds +0.0174, +0.0173)
- poisson_only H1/e020 - H0/e020: +0.0172 [+0.0092, +0.0243] (seeds +0.0173, +0.0172)
- interaction physical - original | H1/e020 vs H0/e020: -0.0001 [-0.0015, +0.0012] (seeds -0.0000, -0.0001)
- interaction physical - original | H1/e020 vs H0/e050: +0.0019 [+0.0007, +0.0030] (seeds +0.0019, +0.0020)
- interaction poisson_only - original | H1/e020 vs H0/e020: -0.0001 [-0.0015, +0.0011] (seeds -0.0001, -0.0002)
- interaction poisson_only - original | H1/e020 vs H0/e050: +0.0024 [+0.0014, +0.0033] (seeds +0.0024, +0.0024)
- interaction physical - poisson_only | H1/e020 vs H0/e020: +0.0001 [-0.0002, +0.0003] (seeds +0.0001, +0.0001)
- interaction physical - poisson_only | H1/e020 vs H0/e050: -0.0005 [-0.0010, -0.0000] (seeds -0.0005, -0.0005)

## IMG benchmark gaps (composite IR-AP; paired family intervals)

- IMG/e020 - H0/e050 (original): +0.1061 [+0.0274, +0.2031] (seeds +0.1061)
- IMG/e020 - H0/e050 (physical): +0.1059 [+0.0287, +0.2022] (seeds +0.1056, +0.1061)
- IMG/e020 - H0/e050 (poisson_only): +0.1057 [+0.0283, +0.2023] (seeds +0.1054, +0.1061)
- IMG/e020 - H1/e020 (original): +0.0975 [+0.0230, +0.1920] (seeds +0.0975)
- IMG/e020 - H1/e020 (physical): +0.0954 [+0.0223, +0.1892] (seeds +0.0952, +0.0956)
- IMG/e020 - H1/e020 (poisson_only): +0.0948 [+0.0217, +0.1884] (seeds +0.0944, +0.0952)
- IMG/e050 - H0/e050 (original): +0.1223 [+0.0387, +0.2317] (seeds +0.1223)
- IMG/e050 - H0/e050 (physical): +0.1221 [+0.0405, +0.2306] (seeds +0.1218, +0.1223)
- IMG/e050 - H0/e050 (poisson_only): +0.1219 [+0.0404, +0.2306] (seeds +0.1216, +0.1223)
- IMG/e050 - H1/e020 (original): +0.1137 [+0.0289, +0.2214] (seeds +0.1137)
- IMG/e050 - H1/e020 (physical): +0.1116 [+0.0288, +0.2182] (seeds +0.1114, +0.1118)
- IMG/e050 - H1/e020 (poisson_only): +0.1110 [+0.0283, +0.2175] (seeds +0.1106, +0.1114)

## Secondary strength endpoint H2/e020 (H_I, PROVISIONAL)

Measured H2 increment 0.023 A100-h (target <= 0.1 A100-h).

- original: S1 True (log-MAE improvement +0.1455), S2 True (Spearman +0.601), S3 True; FP/frame 1397.4
- early_physical_s0_u500: S1 True (log-MAE improvement +0.1506), S2 True (Spearman +0.606), S3 True; FP/frame 1354.6
- early_physical_s1_u500: S1 True (log-MAE improvement +0.1507), S2 True (Spearman +0.606), S3 True; FP/frame 1355.9
- early_poisson_only_s0_u500: S1 True (log-MAE improvement +0.1501), S2 True (Spearman +0.605), S3 True; FP/frame 1352.9
- early_poisson_only_s1_u500: S1 True (log-MAE improvement +0.1503), S2 True (Spearman +0.605), S3 True; FP/frame 1353.9

All five encoders, the controls and IMG are scored on the seven open development families that also informed diagnosis, design and the Stage 3A selection; two SSL seeds and seven families are not a large independent sample. I_ref is a potential-derived A7 peak height at one dose. The scientific reading stays PENDING until the agent has verified this evidence.
