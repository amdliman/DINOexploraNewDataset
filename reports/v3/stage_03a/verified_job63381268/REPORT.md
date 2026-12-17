# Stage 3A: frozen-encoder readout study on the original DINOv3 encoder (freeze r2)

Run `job_63381268`, written 2026-12-17 14:07:18 PST.

Supervised readouts on frozen original-DINOv3 tokens (labels supervise every head; this is not an SSL result).

## Engineering checks

| Check | Status | Expected | Observed |
|---|---|---|---|
| V3-03A-fixtures | PASS | every 3A fixture (CPU and the GPU audit side effects) and the Stage 1 metric fixtures | 149/149 |
| V3-03A-inputs | PASS | freeze r2 seal and proposal; 1A, 2A and 2B snapshots; dose and donors; training tokens equal the V2 cache (<= 1e-4) | 131 pinned files; cache blocks 2: 0.0e+00 (1575 bitwise), 5: 0.0e+00 (1575 bitwise), 8: 0.0e+00 (1575 bitwise), 11: 0.0e+00 (1575 bitwise); s_train 27.6523 |
| V3-03A-parity | PASS | H0 start, e020/e050 states and batch orders, archived per-update history, 1A candidates on 6 conditions, clean AP (1e-9), 1A draws | 24/24 |
| V3-03A-identity | PASS | H3c/H3/H3m starts; H1/H2 centre = H0 and H2 offset = H1 (every update, maps, candidates); H3c unused rows | 68/68 |
| V3-03A-encoder | PASS | encoder digest, eval mode and no gradients unchanged | 17/17 recorded states |
| V3-03A-fits | PASS | every fit 1,250 finite updates with 50 saved states and the same batch order (invalid FCN fits recorded for G1) | 7/7 complete |
| V3-03A-integrity | PASS | sealed partitions, light tasks and candidate tables | 72/72 partitions, 78/78 light tasks, 84/84 candidate tables |
| V3-03A-consistency | PASS | light AP, IR-AP and operating recalls equal the full partition metrics (<= 1e-9) | max |diff| 0.00e+00 over 72 partitions |
| V3-03A-gradient | PASS | every milestone x batch audited; H3c and H3 centre-gradient norms equal at 0 updates; audits leave parameters and AdamW moments bitwise unchanged (GPU fixture) | missing none; identity at 0 True; side effects True |
| V3-03A-audits | PASS | S equals V1's positive target set (training and clean development); target audit; decode audit of every offset-head partition; perfect offsets on 3 real training frames (<= 1e-6 px, float32) | S mismatch 0/0 px; decode audits 48/48; real-frame offsets on 3 frames: max 1.9e-08 px, references reached 2012/2012 |
| V3-03A-selection | PASS | 12 candidates with every gate value; H* and H_I records with identities (pure rules) | H* H1/e020; H_I H2/e020 (PROVISIONAL) |

## Candidates (composite, decoded; gates G1-G4)

| Candidate | IR-AP | rp25 | G1 | G2 margin [low] fam+ | G3 AP - H0 e050 [low] | G4 median px | Pass |
|---|---|---|---|---|---|---|---|
| H0/e020 | 0.2024 | 0.3155 | True | +0.1307 [+0.0879] 7/7 | -0.0004 [-0.0062] | 1.234 (H0 1.234) | no |
| H0/e050 | 0.2112 | 0.3113 | True | +0.1490 [+0.1079] 7/7 | +0.0000 [+0.0000] | 1.234 (H0 1.234) | yes |
| H1/e020 | 0.2198 | 0.3452 | True | +0.1307 [+0.0879] 7/7 | +0.0080 [+0.0032] | 1.228 (H0 1.234) | yes |
| H1/e050 | 0.2267 | 0.3401 | True | +0.1490 [+0.1079] 7/7 | +0.0073 [+0.0023] | 1.235 (H0 1.234) | no |
| H2/e020 | 0.2198 | 0.3452 | True | +0.1307 [+0.0879] 7/7 | +0.0080 [+0.0032] | 1.228 (H0 1.234) | yes |
| H2/e050 | 0.2267 | 0.3401 | True | +0.1490 [+0.1079] 7/7 | +0.0073 [+0.0023] | 1.235 (H0 1.234) | no |
| H3c/e020 | 0.0091 | nan | True | -0.0049 [-0.0270] 1/7 | -0.1011 [-0.1169] | 1.347 (H0 1.234) | no |
| H3c/e050 | 0.0408 | 0.0226 | True | +0.0197 [-0.0024] 4/7 | -0.0823 [-0.0962] | 1.311 (H0 1.234) | no |
| H3/e020 | 0.0252 | 0.0320 | True | -0.0071 [-0.0509] 1/7 | -0.0948 [-0.1136] | 1.337 (H0 1.234) | no |
| H3/e050 | 0.0476 | 0.0623 | True | +0.0177 [+0.0040] 5/7 | -0.0816 [-0.0978] | 1.357 (H0 1.234) | no |
| H3m/e020 | 0.0019 | nan | True | -0.0080 [-0.0229] 1/7 | -0.1048 [-0.1209] | 1.394 (H0 1.234) | no |
| H3m/e050 | 0.0156 | nan | True | -0.0034 [-0.0145] 2/7 | -0.0933 [-0.1070] | 1.382 (H0 1.234) | no |

## Selections

- **H\*** (detector): `H1/e020`. top composite IR-AP H1/e020; tie set ['H1/e020', 'H2/e020', 'H0/e050']; best rp25 0.3452; within 0.005 of it ['H1/e020', 'H2/e020']; lowest complexity, then shorter budget: H1/e020
- **H_I** (strength): `H2/e020`, status **PROVISIONAL**. selected on open development (provisional): top composite IR-AP H2/e020; tie set ['H2/e020']; best rp25 0.3452; within 0.005 of it ['H2/e020']; lowest complexity, then shorter budget: H2/e020

Selected on the seven open development families that also informed diagnosis and design; a winner's scores may be optimistic. I_ref is a potential-derived A7 peak height at one dose. The scientific reading stays PENDING until the agent has verified this evidence.
