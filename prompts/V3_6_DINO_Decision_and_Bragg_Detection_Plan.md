# V3.6 · Does DINO fine-tuning help Bragg-center detection?

**December 18, 2026 · Decision from existing evidence and instructions for the next session**

The tested physical SSL recipe improves the primary score by **0.0021** over original DINO. The upper end of the paired 95% interval is **0.0043**, below the project's **0.010** target. Use original DINO for controlled representation comparisons. Use the full-resolution image CNN, IMG, as the practical benchmark. Stop spending GPU time on the current hybrid and archived ExPLoRA recipes by default.

This is a development decision for simulated diffraction. No independent confirmation or experimental generalization has been established. A publishable result can be bounded and negative.

## 1. Answer four different questions

| Question | Comparison that answers it | Current answer |
|---|---|---|
| Did SSL adaptation improve localization? | Same detector, labels and budget on physical SSL versus original DINO. Also inspect Poisson-only versus original. | **NO_MEANINGFUL_GAIN** under H1/e020, H0/e020 and H0/e050. |
| Did physical variation add value beyond counting noise? | Physical SSL versus matched Poisson-only SSL | No practically useful advantage in the locked study. The small difference favors Poisson under H1. |
| Do original DINO tokens add useful information to a full-resolution detector? | Same-frame hybrid versus IMG and both separately trained controls | **INCONCLUSIVE** at e050. The weak-peak guard failed. |
| Which representation should we develop for the application? | Compare full detectors at the same false-positive burden, on the same inputs, with strength and localization checks | Use IMG as the baseline. No model is ready for an experimental performance claim. |

“Fine-tuning” here means the archived self-supervised adaptation, followed by a supervised head on a frozen encoder. End-to-end task-supervised tuning of DINO, label efficiency, downstream flow matching and experimental transfer are separate, untested questions. Never use one to fill a gap in another.

## 2. Evidence that settles the current question

Use the [Stage 3B decision](../reports/v3/stage_03b/verified_job63389149/agent_checks/decision.json) for the adaptation claim. H1/e020, the selected H*, uses block 2 and a learned offset. All five encoders used the same head training protocol. Two SSL seeds per arm share one original reference and one head seed. Intervals resample whole development families.

| Physical composite IR-AP at 2 px | Physical − original [95%] | Poisson − original [95%] | Physical − Poisson [95%] |
|---|---|---|---|
| H1/e020, primary | +0.0021 [−0.0016, +0.0043] | +0.0027 [−0.0009, +0.0049] | −0.0006 [−0.0009, −0.0004] |
| H0/e020 | +0.0022 [−0.0017, +0.0049] | +0.0029 [−0.0013, +0.0057] | −0.0007 [−0.0010, −0.0004] |
| H0/e050 | +0.0002 [−0.0026, +0.0016] | +0.0003 [−0.0027, +0.0020] | −0.0001 [−0.0006, +0.0003] |

The matched comparison also gives −0.0058 [−0.0101, −0.0030] for physical minus original strength-weighted recall at 0.5, and −0.0126 [−0.0144, −0.0108] for weakest-quarter recall. The latter passes the −0.03 guard but moves in the wrong direction.

The practical bound comes from comparing the **upper interval endpoint** with +0.010. Merely crossing zero would leave open a useful gain. Keep the original 3B hierarchy, including AP and weak-recall guards and the +0.03 weighted-recall requirement for advancement. A small favorable effect can still fall below the planning target.

### How the project reached this point

- [V1 pilot](../STAGE_STATUS.md) used 14 test groups once. Physical minus pretrained F1 at 0.5 was +0.00177 [−0.00035, +0.00361]. Performance was close to each model's mean-map control. That test is spent.
- [V2](../V2_STAGE_STATUS.md) found block 2 more useful than late blocks for this detector. The 21/63-family, global/masked-patch and 500/2,000-update comparisons and the early-coordinate objective changed representations. Job 62941819 gave +0.00080 count AP for physical versus original. Historical orientation rows still marked pending are not evidence.
- [Stages 1A and 1B](../V3_STAGE_STATUS.md) tested whether count AP hid a strength benefit. The 1A physical difference was +0.00021 IR-AP. The 1B clean-only archive covered 145 fits. Across 48 fixed-update comparisons the largest upper bound was +0.0053. Some other spatial-head comparisons were too uncertain to resolve. These analyses reuse data and checkpoints.
- Stages 2A and 2B verified label alignment and scoring, then found a spatial limitation. At 4 mrad the nominal disk diameter was about 20.3 px, median reference spacing 8.33 px and token width 16 px. A token can distinguish two frames while the tested readout cannot place their individual peaks. Low local contrast under overlap is an imperfect visibility proxy.
- [Stage 3A](../reports/v3/stage_03a/verified_job63381268/agent_checks/decision.json) selected H1/e020 and a separate provisional strength head H2/e020. Offsets improved the score by about 0.017 at a matched budget for all encoders. The physical SSL interaction with that improvement was −0.0001 [−0.0015, +0.0012]. Four-shift averaging helped H0 on clean common support overall (+0.0885) but gave −0.0016 at 4 mrad. It was a diagnostic.
- [Stage 3C-1 and 3C-M](../reports/v3/stage_03c/verified_job63426720/agent_checks/decision.json) evaluated original frozen DINO only. The half-patch shift reduced linear block-2 IR-AP by about 0.032 on clean common support. IMG barely changed. The inference-time token swap reduced the trained hybrid's score by 0.0127 [0.0003, 0.0315]. This shows reliance. The separately trained matched donor control retained angle, depth and acquisition cues and scored comparably. Unique same-frame benefit remains unresolved.

### What we gain and lose in detection

These descriptive point estimates are reconstructed from 52 saved condition-level `metrics.json` files at [359a7d2](https://github.com/amdliman/DINOexploraNewDataset/commit/359a7d2c004b8b5e3424067dc9c5faad9458ef7d). The two groups answer different questions. Detector architecture, head budget and seed counts differ between groups.

| Detector and input | IR-AP | AP | P@100 | Weighted recall at ≥50% precision | Strongest 10% recall at 0.5 | Weakest 25% recall at 0.5 | FP/frame at 0.5 |
|---|---:|---:|---:|---:|---:|---:|---:|
| H1/e020 · original | 0.2198 | 0.1146 | 0.3645 | 0.1725 | 0.6716 | 0.3144 | 1397.4 |
| H1/e020 · physical | 0.2219 | 0.1159 | 0.3638 | 0.1749 | 0.6669 | 0.3018 | 1355.3 |
| H1/e020 · Poisson | 0.2225 | 0.1162 | 0.3644 | 0.1765 | 0.6669 | 0.3017 | 1353.4 |
| IMG/e050 | 0.3332 | 0.1763 | 0.4647 | 0.3176 | 0.6777 | 0.2572 | 874.7 |
| Hybrid/e050 · correct frame | 0.3504 | 0.1885 | 0.5006 | 0.3617 | 0.7069 | 0.1974 | 659.4 |
| Hybrid/e050 · wrong frame | 0.3519 | 0.1838 | 0.4846 | 0.3524 | 0.7318 | 0.2210 | 746.2 |
| Hybrid/e050 · random patches | 0.3215 | 0.1684 | 0.4423 | 0.3023 | 0.6715 | 0.2488 | 907.7 |

Combine conditions first with the registered weights and average the relevant seeds. P@100 uses the first 100 ranked candidates per frame. Weighted recall at ≥50% precision is a descriptive maximum over score levels within each partition. A score cutoff of 0.5 gives very different false-positive rates. A7 strength is derived from the potential in `dataPots`. An A7-weak peak need not be weak in `dataMeas`, and this group alone cannot stand in for weak superlattice or diffuse order.

At e050 the hybrid minus IMG difference was +0.0172 [−0.0050, +0.0447], positive in three of seven families. The difference against wrong-frame was −0.0016 [−0.0223, +0.0175] with opposite seed signs, and against random patches +0.0289 [−0.0146, +0.0770]. Weak recall declined in all seven families, with a composite difference of −0.0598 [−0.0823, −0.0451]. The hybrid cost 1.17 versus 0.63 ms/frame as implemented. Keep the [registered decision](../reports/v3/stage_03c/freeze_r2/DESIGN.md) unchanged. No equivalence claim follows. The two archived SSL seeds produced very similar block-2 tokens within each arm, which indicates reproducibility within this pair. It cannot answer what an adapted hybrid would do.

## 3. Finish the investigation

1. **Answer now.** Give the PI the four answers above before discussing implementation. Write a short, source-linked decision record in the new proposal directory even if the bulk archives are unavailable. Preserve the old results. No new GPU run is necessary for this conclusion.
2. **One proposed CPU replay.** Follow [the replay handoff](Stage_3C_Weak_Peak_Replay_Proposal.md). It asks whether the fixed cutoff hides useful recovery at a matched false-positive burden and where peaks are lost. Track the five archived encoders directly, separately from the hybrid controls. These are retrospective diagnostics. Do not move the original threshold or promote a candidate on a favorable subset.
3. **Close.** After verification, or if Iman elects to skip the replay, close the tested SSL question. Recommend one next action from [the detector alternatives](Bragg_Detection_Alternatives.md) or keep IMG. Even an inconclusive diagnostic ends this sequence. No additional seeds, checkpoint search, 4 mrad rescue run, automatic 3C-2 or Stage 4 sweep.
4. **Only if independent confirmation matters.** Use the [independent confirmation brief](DINO_Independent_Confirmation_Proposal.md) under master Section 9 only after a separate PI decision. Predeclare the single physical-versus-original H1/e020 contrast, the same Poisson control, the +0.010 target and guards. Include IMG as an application reference. Estimate precision before accessing fresh data. Verify the split registry and legacy relatives. Preserve the 14 fresh validation and 28 final-test families until separate locks and PI approval. An unresolved interval stays unresolved. This is an optional independent study.

## 4. Authority and reporting

This forward amendment supersedes only older instructions to launch, repeat or advance completed work. [Master](DINOv3_ExPLoRA_V3_Intensity_Aware_Physics_Guided_Staged_Agent_Prompt_Rev2.md) sections 3, 5, 7 and 9 retain their existing operational, metric and split protections. The V3.3–V3.5 amendments, sealed designs and verified jobs remain historical evidence. Checking out this document confers no compute or holdout approval. Treat local developments newer than the recorded evidence explicitly.

Every handoff must state the evidence used, scientific decision, uncertainty, cost, scope of approval, and exactly one next action or a reason to stop. State what was verified locally and what still requires a user-run allocation. Keep calculations and reproducible paths available behind a concise PI-facing summary.
