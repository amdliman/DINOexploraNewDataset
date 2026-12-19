# Development summary · What the seven development families answered

**Stage 5A proposal r1 · 2026-12-19 · git `7beb229` · evidence baseline [`2347768`](https://github.com/amdliman/DINOexploraNewDataset/commit/23477685067bbbca580144b85fc5355ff08016c1)**

All numbers below come from verified development evidence on the seven open families (V1 split `validation`).
No fresh-validation or fresh-test family was opened. The [inventory](inventory.json) reproduces every value quoted
here (checks R-01 to R-04, C-01 and C-02).

## Answer

1. **The tested physical SSL adaptation gave no practically meaningful gain.** Under the locked H1/e020 readout,
   physical u500 minus original DINO is **+0.0021 composite IR-AP [−0.0016, +0.0043]**. Both seeds are positive
   (+0.0023, +0.0019) and 5 of 7 families are positive. The upper bound lies below the +0.010 planning gain.
2. **Physical views added nothing beyond counting noise.** Physical minus Poisson-only is −0.00061
   [−0.00088, −0.00041], 0 of 7 families positive. Adaptation itself (Poisson-only minus original, +0.0027
   [−0.0009, +0.0049]) is also below the target.
3. **IMG stays the detector benchmark, unchanged.** Neither the frozen-token hybrid (inconclusive) nor a probe
   channel (worse at matched false-positive burden) improved it.
4. **Weak peaks remain the main limitation.** At 50 FP/frame IMG recovers 4.26% of the weakest quarter of
   references. In its complete candidate list 62.48% of weak references have no candidate within 2 px.

## Evidence

| Development question | Recorded finding | Decision |
|---|---|---|
| [3B · Did the tested SSL adaptation help?](../../stage_03b/verified_job63389149/decision_inputs.json) | H1/e020 physical − original IR-AP +0.00213 [−0.00156, +0.00429]; physical − Poisson-only −0.00061 [−0.00088, −0.00041]. At the 0.5 operating point weighted recall −0.0058 [−0.0101, −0.0030] and weakest-quarter recall −0.0126 [−0.0144, −0.0108]. | **NO_MEANINGFUL_GAIN** under all three locked detectors (H1/e020, H0/e020, H0/e050). |
| [Replay r3 · Does SSL help at practical burdens?](../../stage_03c_replay/verified_job63454506/REPORT.md) | Physical − original intensity-weighted recall at 25/50/100 FP/frame: −0.0020, −0.0021, −0.0019; upper bounds ≤ +0.0003. | **NO_PRACTICAL_GAIN** at every budget. |
| [3C-1 · Do original tokens improve IMG?](../../stage_03c/verified_job63426720/agent_checks/decision.json) | Hybrid − IMG +0.0172 [−0.0050, +0.0447]; hybrid − wrong-frame control −0.0016 [−0.0223, +0.0175]; weakest-quarter guard fails. | **INCONCLUSIVE**; 3C-2 stays closed. |
| [Replay r3 · Where does IMG miss weak references?](../../stage_03c_replay/verified_job63454506/REPORT.md) | At 50 FP/frame IMG recovers 4.26% of the weakest quarter; 62.48% of weak references lack a candidate in the complete list. | IMG is the benchmark; candidate generation limits weak-peak recall. |
| [3D · Does probe correlation help IMG?](../../stage_03d/verified_job63479229/decision_inputs.json) | Angle − IMG IR-AP −0.0184 [−0.0484, +0.0059]. At 50 FP/frame weighted recall −0.0101, weak recall −0.0112 (lower in all seven families), common-TP MAE +0.0562 px. | [Frozen rule](../../stage_03d/freeze_r1/decision_rules.json): **RETAIN_IMG**. |

The [branch receipt](../../stage_03d/verified_job63479229/audit/branch_receipt.json) found the actual probe
identical or redundant to the effective-angle template (B1), so no matched-probe arm ran. B100 weighted recall
stayed unresolved, and Fixed − IMG is inconclusive and descriptive. The [agent decision
record](../../stage_03d/verified_job63479229/agent_checks/decision.json) supersedes the pending text on the
generated 3D report and notebook cover.

## Development scores (composite IR-AP, frame-balanced linear, 2 px)

Reproduced from 68 committed `metrics.json` files (30 H1, 12 IMG, 24 probe arm, 2 D-cal). Each seed weights
`defocus_p_B` and `defocus_m_C` at 1/6 and `astig_D` and `alpha105_E` at 1/3, and seeds are then averaged.

| Pipeline | Clean | Nominal counted | Physical composite |
|---|---:|---:|---:|
| Original DINO, H1/e020 | 0.22935 | 0.22599 | 0.21978 |
| Physical SSL u500, H1/e020 | 0.22860 | 0.22686 | 0.22191 |
| Poisson-only SSL u500, H1/e020 | 0.22922 | 0.22775 | 0.22252 |
| IMG/e050 (h0, h1) | 0.34206 | 0.33475 | 0.33318 |
| IMG-Angle/e050 | 0.31785 | 0.31501 | 0.31481 |
| IMG-Fixed/e050 | 0.31585 | 0.31403 | 0.31190 |

D-cal (nominal minus effective template on `alpha105_E`) is −0.00273. IMG against H1 compares complete
detectors with different architectures and training budgets. Only the matched DINO rows isolate the SSL effect.

## Scope of the DINO conclusion

- **It holds for** DINOv3 ViT-S/16 (LVD-1689M weights) after 500 ExPLoRA-style SSL updates on 21 families
  (`early_global_patch`), with physical or Poisson-only views. It covers a frozen encoder read at block 2 by the
  archived supervised heads (H1/e020 primary, H0 historical). Scoring is IR-AP at 2 px on simulated 4D-STEM at
  one dose (3.78 × 10⁶ e⁻/frame), 1/2/4 mrad and the five optical settings used during SSL.
- **It rests on** seven development families that also informed the head selection, the decoder and the 3B–3D
  designs, and on two SSL seeds. Intervals resample families conditional on those seeds.
- **It does not show** that SSL cannot help in general. End-to-end supervised fine-tuning, other recipes or
  longer schedules (the Stage 4 search was skipped in V3.9), unseen optics, other doses, experimental data and diffuse-order
  recovery remain untested.
- **It is not yet independent.** Whether the bounded negative holds on materials that never influenced
  development is the Stage 5A question. See the [proposal](PROPOSAL.md).
