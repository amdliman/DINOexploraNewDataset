# Stage 3D: a probe-correlation third channel for IMG (fixed filter, effective angle, actual probe)

Run `job_63479229`, written 2026-12-19 09:06:51 PST.

Protocol `3D-F1` (freeze r1, `reports/v3/stage_03d/freeze_r1`). Supervised IMG heads only; simulated single-dose A7 task on the seven open development families.

## Engineering checks

| Check | Status | Expected | Observed |
|---|---|---|---|
| V3-03D-fixtures | PASS | every 3D, replay r3 and Stage 1 metric fixture | 135/135 |
| V3-03D-pins | PASS | freeze r1 SHA256SUMS and files; configuration = frozen rules; prompt; 1A/3A/3C/replay snapshots; probe frames; challenge; family resamples; reused IMG records | freeze 8b782d70d56f |
| V3-03D-audit | PASS | label-free audit: tables, kernels, channel 3, classes, A1-A10 | s 3.406e-05, a 2.055; A4 identical; A1-train identical; A2 distinguishable; A3/clean identical; A3/nominal_counted identical; A3/defocus_p_B redundant; A3/defocus_m_C redundant; A3/astig_D redundant; A3/alpha105_E identical; A5a redundant; A5b/defocus_p_B redundant; A5b/defocus_m_C redundant; A7 distinguishable |
| V3-03D-receipt | PASS | receipt sealed before any label, prediction, checkpoint or fit; frozen schema | branch B1: A1-train identical, A2 distinguishable, A3 not distinguishable in any condition |
| V3-03D-parity | PASS | P1 inputs bitwise; R1 order/record/start/batch order; R4 files, specification, rescoring; R2 prefix replay; R3 candidates | 37 tests; IMG reused |
| V3-03D-fits | PASS | 1,250 updates; finite; IMG's start and e050 batch order per seed; the state changes every update | 4 fits: IMG-Fixed_h0 504 s, IMG-Fixed_h1 505 s, IMG-Angle_h0 506 s, IMG-Angle_h1 505 s |
| V3-03D-fit-check | PASS | 25-update replay of the checked fit equals its history | IMG-Angle_h0 |
| V3-03D-predict | PASS | every scored partition decoded; finite maps; anchors inside the effective-angle mask; aliases logged | 26 tables, 0 aliases |
| V3-03D-scoring | PASS | every scored partition sealed with the unchanged Stage 3A scorer | 26/26 (0 this run) |
| V3-03D-operating | PASS | replay r3 parity (joins, rematch, metrics 1e-9), caps, invariants and coverage ranks per partition | 38/38 |
| V3-03D-known-answers | PASS | IMG h0/h1 rules and registered draws = replay r3 bitwise (shared keys, 4 physical conditions) | 16/16 |
| V3-03D-integrity | PASS | every registered table written; receipts bound to the plan | missing none |

## Branch B1 (receipt); primary C1

Matched claim: {'allowed': False, 'why': 'Matched redundant or ambiguous: no exposure-specific claim'}; aliases: 0; IMG reused after parity.

| Contrast | IR-AP | Overall | Practical B50 (B25, B100) | Weak recovery |
|---|---|---|---|---|
| C1 | -0.0184 [-0.0484, +0.0059] | **NO_MEANINGFUL_GAIN** (1_irap_gain_0.010, 2_both_seeds_positive, 3_irap_low_above_0, 4_ap_low_above_-0.010, 6_b50_strong_low_above_-0.03, 7_b50_mae_high_below_0.05) | NO_PRACTICAL_GAIN (NO_PRACTICAL_GAIN, UNRESOLVED) | NO_WEAK_RECOVERY_SHOWN |
| C2 | -0.0213 [-0.0665, +0.0185] | **INCONCLUSIVE** (1_irap_gain_0.010, 2_both_seeds_positive, 3_irap_low_above_0, 4_ap_low_above_-0.010, 6_b50_strong_low_above_-0.03, 7_b50_mae_high_below_0.05) | NO_PRACTICAL_GAIN (NO_PRACTICAL_GAIN, NO_PRACTICAL_GAIN) | NO_WEAK_RECOVERY_SHOWN |

Recommendation (by rule): **RETAIN_IMG** — primary not ADVANCE: retain IMG; attribution none; 

The scientific reading stays PENDING until the agent has verified this evidence; development cutoffs are not deployable.
