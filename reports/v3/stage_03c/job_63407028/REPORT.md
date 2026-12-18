# Stage 3C-1: frozen DINO tokens added to the image detector, with controls and the 3C-M diagnostic (V3.5)

Run `job_63407028`, written 2026-12-18 01:57:29 PST.

Supervised heads only (labels supervise every head); frozen original DINOv3 encoder; no SSL. Design freeze r2 (`reports/v3/stage_03c/freeze_r2`).

## Engineering checks

| Check | Status | Expected | Observed |
|---|---|---|---|
| V3-03C-fixtures | PASS | every 3C fixture, the CPU 3A fixtures and the Stage 1 metric fixtures | 195/195 |
| V3-03C-inputs | PASS | amendment, freeze r2, proposal r1, 1A/3A/3B snapshots, derangement, DINOv3 weights, V2 archive and random patch as pinned; training frames, targets and constants equal Stage 3A's sealed record; block-2 and block-11 training tokens = V2 cache | 15/15 fields equal 3A; cache max |diff| 0.0e+00 |
| V3-03C-parity | FAIL | IMG_h0 = Stage 3A IMG (start, states, history, audit, 12 candidate tables) and M-b2 = Stage 3A H0 (start, e050, history, 6 candidate tables), bitwise; Stage 3A IMG/e050 clean rescored bitwise | 21/27 parity rows; reuse rescoring 5/5 |
| V3-03C-donors | PASS | training and development donors: same set, no fixed point, frozen derangement, equal angle, depth and effective semiangle; clean frame order under every condition | 48/48 |
| V3-03C-init | PASS | every hybrid starts as IMG of its seed (outputs bitwise, IMG part digest, P = 0), P's update-1 gradient finite and > 0, P nonzero after update 1; random patch digest; 25-update replay without telemetry or audit equal | 6/6 hybrids; random patch equal; replay equal |
| V3-03C-encoder | PASS | original encoder frozen, eval mode and its archived digest before and after every fit and pass | 15/15 |
| V3-03C-fits | PASS | 8 fits, the H0 refit and 4 probes: 1,250 updates, 50 saved states, finite records, the state changes every update | 13/13 |
| V3-03C-maps | PASS | finite maps and decoded anchors inside every decode mask | non-finite 0; outside 0 |
| V3-03C-scoring | PASS | 108 full partitions and 78 light tasks sealed | 108 partitions; 78 light tasks |
| V3-03C-telemetry | PASS | every hybrid: 6 milestones x 64 frames, numerator exactly 0 at update 0 and finite everywhere, P norms and gradient finite every update | all complete; undefined ratios 0 |
| V3-03C-diagnostics | PASS | inference ablations (2 seeds x 3 variants x 5 conditions), 3C-M probes and shift test, seed similarity (2 seed pairs + 4 vs original), inference cost | reliance rows 1512; shift rows 672; seed pairs 6 |
| V3-03C-summary | PASS | every table; D at e050 (primary) and e020 (diagnostic); 4 mrad recovery | e020 NO_MEANINGFUL_GAIN; e050 INCONCLUSIVE |

## Composite IR-AP @ 2 px (frame-balanced, linear)

| Fit | e020 | e050 |
|---|---|---|
| IMG_h0 | 0.3173 | 0.3335 |
| IMG_h1 | 0.3137 | 0.3329 |
| HYB-orig_h0 | 0.2992 | 0.3474 |
| HYB-orig_h1 | 0.2895 | 0.3533 |
| HYB-wf_h0 | 0.3032 | 0.3663 |
| HYB-wf_h1 | 0.3199 | 0.3375 |
| HYB-rp_h0 | 0.3159 | 0.3145 |
| HYB-rp_h1 | 0.3223 | 0.3284 |
| IMG_mean | 0.3155 | 0.3332 |
| HYB-orig_mean | 0.2943 | 0.3504 |
| HYB-wf_mean | 0.3116 | 0.3519 |
| HYB-rp_mean | 0.3191 | 0.3215 |

## Registered D reading (physical composite; head seeds paired)

| Budget | Delta_IMG | Delta_rp | Delta_wf | AP guard | weakest guard | Reading |
|---|---|---|---|---|---|---|
| e020 (secondary diagnostic) | -0.0212 [-0.0392, -0.0001] (seeds -0.0181, -0.0242) | -0.0248 [-0.0664, +0.0180] (seeds -0.0167, -0.0328) | -0.0172 [-0.0395, -0.0002] (seeds -0.0040, -0.0305) | -0.0232 | -0.0808 | **NO_MEANINGFUL_GAIN**  (the Delta_IMG upper bound lies below the planning delta) |
| e050 (primary) | +0.0172 [-0.0050, +0.0447] (seeds +0.0139, +0.0204) | +0.0289 [-0.0146, +0.0770] (seeds +0.0329, +0.0249) | -0.0016 [-0.0223, +0.0175] (seeds -0.0189, +0.0157) | -0.0049 | -0.0823 | **INCONCLUSIVE**  (Delta_IMG criteria (estimate >= delta, both seeds > 0, lower bound > 0) not all met; Delta_rp lower bound -0.0146 <= 0; Delta_wf lower bound -0.0223 <= 0; weakest guard) |

## 4 mrad recovery beyond IMG (HYB-orig - IMG, clean)

- e020: margin -0.0246 [-0.0603, +0.0019], IR-AP -0.0275 [-0.0657, -0.0004]; recovery not supported
- e050: margin +0.0372 [-0.0163, +0.1149], IR-AP +0.0395 [-0.0145, +0.1170]; recovery not supported

## Diagnostics (never endpoints)

- HYB-orig e050 own - donor_tokens (composite IR-AP, 4 physical conditions): +0.0127 [+0.0003, +0.0315] (seeds +0.0095, +0.0158)
- HYB-orig e050 own - zero_injection (composite IR-AP, 4 physical conditions): +0.0787 [+0.0487, +0.1077] (seeds +0.0449, +0.1125)
- 3C-M clean IR-AP M-b11 - IMG_h0: -0.2691 [-0.4153, -0.1569] (seeds -0.2691)
- 3C-M clean IR-AP M-b2 - IMG_h0: -0.1101 [-0.2178, -0.0279] (seeds -0.1101)
- 3C-M clean IR-AP M-b2 - M-b11: +0.1590 [+0.1218, +0.2035] (seeds +0.1590)
- 3C-M clean IR-AP M-pe - IMG_h0: -0.2204 [-0.3717, -0.1141] (seeds -0.2204)
- 3C-M clean IR-AP M-pe - M-b11: +0.0487 [+0.0237, +0.0827] (seeds +0.0487)
- 3C-M clean IR-AP M-pe - M-b2: -0.1103 [-0.1574, -0.0690] (seeds -0.1103)
- 3C-M clean IR-AP M-pe - M-pe-na: -0.0030 [-0.0056, +0.0001] (seeds -0.0030)
- 3C-M clean IR-AP M-pe-na - IMG_h0: -0.2174 [-0.3683, -0.1112] (seeds -0.2174)
- 3C-M clean IR-AP M-rp - IMG_h0: -0.2396 [-0.3930, -0.1281] (seeds -0.2396)
- 3C-M clean IR-AP M-rp - M-pe: -0.0192 [-0.0327, -0.0051] (seeds -0.0192)
- 3C-M clean IR-AP M-rp - M-pe-na: -0.0222 [-0.0363, -0.0086] (seeds -0.0222)

Every fit, control and probe is scored on the seven open development families that also informed diagnosis and design; two head seeds and seven families are not a large independent sample. The scientific reading stays PENDING until the agent has verified this evidence; 3C-2 waits for Iman's decision.
