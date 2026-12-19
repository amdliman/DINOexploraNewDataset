# Stage 3D · Amendment log · proposal r1 → freeze r1

Source of every PI amendment: [V3.8](../../../../prompts/V3_8_Stage_3D_Implementation.md) (approved by Iman on
2026-12-18). Rows marked **agent clarification** are interpretations the agent had to make to turn a V3.8 rule into
an executable one; they are flagged for Iman's review and do not loosen any V3.8 rule. Proposal r1 itself is
unchanged ([PROPOSAL.md](../proposal_r1/PROPOSAL.md), committed in `b0574c4`).

## 1. The six recorded decisions (V3.8 §2)

| Decision | Proposal r1 | Freeze r1 |
|---|---|---|
| Fits | 4 new fits in B1 (recommended) | **Adopted:** IMG-Fixed and IMG-Angle with paired h0/h1 starts; IMG reused only after parity (§7) |
| Calibration | α_eff known in simulation; D-cal diagnostic | **Adopted:** 1.05/2.10/4.20 mrad on `alpha105_E`; D-cal keeps the nominal template and the unchanged effective-angle decoder mask (kernel sensitivity only); experimental calibration unverified |
| Weighted recall | PRACTICAL_GAIN label at B25/B50/B100, **not mandatory** for ADVANCE | **Changed:** a practical intensity-weighted benefit **requires** a +0.03 absolute gain at B50 (both seeds > 0, LB > 0, matched unexhausted rates); B25/B100 repeated; evaluated separately from overall advancement (§11 conclusion 2) |
| Operating points | B50 proposed as the new main budget | **Adopted:** B50 = 50 FP per frame, main development budget; B25/B100 sensitivity; B650 diagnosis; cutoffs not deployable |
| Scaling | r1 §5.4 | **Adopted unchanged:** one signed asinh(C/s)/a on the pooled 3,150 clean training maps, both copies of the 2 mrad pairs, the same constants everywhere including swaps |
| Audit | τ_round 1e-5, τ_info 1e-2, ambiguous class | **Adopted:** plus bitwise-identical training inputs and identical fit settings before any weight sharing |

## 2. Protocol corrections (V3.8 §3)

| ID | Proposal r1 | Freeze r1 | Source |
|---|---|---|---|
| X1 | Dose quoted as 3,776,776 | Exact archived float `3776776.235382502` (1A provenance), seed `20261209`, original keyed realization and the original view's probe sum; a kernel never changes M, the noise draw, masks or labels; IMG preserved bitwise, only channel 3 changes | §3 Data |
| X2 | R1: "training-order sha256, initial state and e050 batch-order digests equal `heads/IMG*/fit.json`" | `order_sha256` is read from 3A and 3C `inputs.json` (it is not in `fit.json`); initialization and e050 batch-order digests from the corresponding head's `fit.json`; R2, R3, R4 kept; P1 (bitwise X parity) added because a prefix replay alone cannot certify every training pixel | §3 Data |
| X3 | Known answers quoted at four decimals | Compared with replay r3's full-precision `rules.npz` (bitwise); four decimals are display checks | §3 Data |
| X4 | A1 mixed label-free input checks with target, order and initialization checks | A1 split: A1-ch, A1-tmpl, A1-train stay in the label-free audit; target, order and initialization checks move to the parity step after the receipt (R1) | §3 Branch selection |
| X5 | Receipt sealed "before the first fit" | Audit runs before any target, reference, prediction or checkpoint is loaded; the receipt is sealed before any fitting **including the parity prefix replay** | §3 Branch selection |
| X6 | Metric definitions without denominators or percentile convention | rel L2 denominator = the reference arm named second; p95 = linear-interpolation percentile over the population's frames; each population classified separately; the final float32 channels compared on the same M; equal probe sums never establish equality; response metrics descriptive only | §3 Branch selection |
| X7 | B3: 6 fits, all four arms | **B3 disabled:** distinct Matched training inputs stop the run for review; 0 partitions; no automatic six-fit expansion | §3 table |
| X8 | B4: 2 fits, 14 partitions | **B4 rows added:** 24 = 12 IMG + 12 Fixed; Angle and D-cal omitted; the independent fit check uses IMG-Fixed h0 | §3 table |
| X9 | B1: 4 fits; matrix 38 partitions, costed as 26 new | Unchanged count, stated as **38 logical partitions** = 12 IMG + 12 Fixed + 12 Angle + 2 D-cal; the operating analysis covers all 38 | §3 table |
| X10 | B2: 26 + 6–12 swaps | **50** = all B1 rows + 12 Matched; Angle weights only if training identity is exact; alias only on bitwise-identical model and complete evaluation tensors; all other rows scored; every alias logged; labelled an inference-time swap; attribution withheld under generator or specimen-linked confounding | §3 table |
| X11 | IMG parity failure → automatic refit fallback | Integrity failures (bad digest, wrong order, changed scorer, count mismatch, unexplained parity failure) **stop** the run. A refit is allowed only under the predeclared reuse limitation (R2/R3 failure with P1, R1, R4 and the GPU type passing) when the job approval enables it (`allow_refit`, default `false`); both seeds refitted together; never mixed | §3 last paragraph |
| X12 | Single "mechanism credit" rule | Three separate conclusions: overall detection, practical intensity-weighted benefit, weak-peak recovery (§11) | §4 |
| X13 | Recommendation on ADVANCE alone | A replacement is recommended **for weak peaks** only if it passes both the overall and the weak-recovery rules; an overall gain without weak recovery is reported explicitly | §4 |
| X14 | Status digest of V3 status in `sources.json` | Reconciled (see [sources.json](sources.json) `reconciliation`): the 500f6ac version `7df20597…`, the b0574c4 version `87364693…`, and the proposal's recorded `9a58f3ce…` reproduced exactly as an intermediate (uncommitted) text: the b0574c4 status with the earlier build's digests | §3 Data |
| X15 | Proposal builder only in the git-ignored proposal folder | Original preserved (`2110748d…`, equal to the recorded digest); path-correct copy `verification/v3_build_proposal_3d_r1.py`; a rebuild into a scratch folder reproduced `matrix.json` and the inventory except git HEAD, timestamps and two live-file digests | §3 Data |

## 3. Agent clarifications (flagged for review)

| ID | Rule as executed | Why |
|---|---|---|
| K1 | Branch order B0 → B3 → B4 → B2 → B1 | V3.8 lists the branches without an order; integrity first, then the design contradiction, then informativeness |
| K2 | B3 is triggered when Matched and Angle training channels are not **bitwise identical** on all 1,575 frames (redundant is not enough) | "Require bitwise-identical training inputs ... before sharing weights"; the metadata suggests identity (one probe-sum value per training angle) but arrays were never read |
| K3 | A5 "supports a clean comparison" = the specimen swap (A5a) and the defocus-sign swap (A5b) are identical or redundant | A distinguishable swap means a specimen-linked or non-optical difference reaches the input |
| K4 | A4/A5 failure with A3 distinguishable gives B1 with "matched attribution withheld", not B0 | Matched is not used in B1, so the comparison it would confound is not run |
| K5 | "Leakage" (B0) = data-split or label leakage into an arm used by the run | Distinguishes it from the specimen-linked probe field, handled by A5 |
| K6 | The general alias rule applies to every partition (it can only trigger for Matched in practice) | Same evidence, logged once |
| K7 | V4 (25-update replay of the checked fit) runs in the production job; the independent checker verifies its record and recomputes the batch order and key derivations | The checker must not import training code |
| K8 | Practical label is UNRESOLVED when B50 rates are unmatched or exhausted | A rate-mismatched comparison is not decisive in either direction |
| K9 | Weak-recovery (c) requires B50 rate-matched and unexhausted ("matched B50") | V3.8 wording "one-to-one recall at matched B50" |
| K10 | Equal-count coverage is a pooled multiplicity-weighted share, like replay r3 recall | Same estimator as the other recall rows |
| K11 | Spurious peaks are reported by angle (FP per frame at B50); overlap bins apply to references | A false positive has no reference spacing |
| K12 | Crops use rows and columns [64, 192) of the predetermined frames | "Identical crops" needs a fixed window |
| K13 | Wall limit 3 h 30 min (r1: 3 h) | Refreshed worst plausible ≈ 2.4 h (separate parity step, R3 replay, operating analysis on six conditions) |
| K14 | Budgets B25, B50, B100, B650; R050 and END always present | Replay r3 machinery always computes R050 and END; B850 dropped (not in V3.8) |
