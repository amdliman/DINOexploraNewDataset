# Does the tested DINO SSL adaptation help Bragg-center detection?

**Decision record from existing evidence · 2026-12-18 · git `8579986` · no new job**

The tested self-supervised adaptation of DINOv3 gives **no practically meaningful gain** in Bragg-center localization. Retain original DINO as the scientific reference and IMG, the full-resolution image CNN, as the working detector benchmark. The separate study that added frozen original DINO tokens to IMG is **inconclusive**, and it pays a clear cost in weak peaks at its fixed cutoff.

Sources: [3B decision](../../stage_03b/verified_job63389149/agent_checks/decision.json) (sha256 `9c7b0bfe…`), [3C-1 decision](../verified_job63426720/agent_checks/decision.json) (`6d345803…`), [V3.6 plan](../../../../prompts/V3_6_DINO_Decision_and_Bragg_Detection_Plan.md) (`a43b8a9c…`). Full digests are in [sources.json](sources.json).

## Four questions, four answers

| Question | Comparison | Answer |
|---|---|---|
| Did SSL adaptation improve localization? | Physical SSL minus original DINO, same locked detector, labels and budget (3B) | **NO_MEANINGFUL_GAIN** under H1/e020 (primary), H0/e020 and H0/e050 |
| Did physical views add value beyond counting noise? | Physical SSL minus matched Poisson-only SSL (3B) | No. The difference is tiny and slightly favors Poisson |
| Do original DINO tokens add useful information to IMG? | Same-frame hybrid minus IMG, wrong-frame and random-patch controls (3C-1) | **INCONCLUSIVE** at e050. Weak-peak guard fails |
| Which representation should be developed? | Full detectors at matched burden | IMG as baseline. No model is ready for an experimental claim |

## The numbers

Composite = physical conditions weighted 1/6, 1/6, 1/3, 1/3 (defocus ±, astigmatism, +5% angle). Endpoint = frame-balanced linear IR-AP at 2 px. Intervals = 95% percentiles over 2,000 whole-family draws of the seven open development families, with seeds paired inside each draw.

**Stage 3B (adaptation), job 63389149.**

| Detector | Physical − original | Poisson − original | Physical − Poisson |
|---|---|---|---|
| H1/e020 (primary) | +0.0021 [−0.0016, +0.0043]; seeds +0.0023/+0.0019; 5/7 families | +0.0027 [−0.0009, +0.0049]; 6/7 | −0.0006 [−0.0009, −0.0004]; 0/7 |
| H0/e020 | +0.0022 [−0.0017, +0.0049] | +0.0029 [−0.0013, +0.0057] | −0.0007 [−0.0010, −0.0004] |
| H0/e050 | +0.0002 [−0.0026, +0.0016] | +0.0003 [−0.0027, +0.0020] | −0.0001 [−0.0006, +0.0003] |

- **What +0.010 means.** It is the project's predeclared smallest useful gain in composite IR-AP. Every upper bound above (at most +0.0057) is below it, so a gain of that size is excluded *within this protocol*. Gains up to about +0.004 are not excluded, and this is not a claim of equivalence or zero effect.
- **Guards at the fixed 0.5 cutoff (H1/e020).** AP +0.0013 [−0.0005, +0.0024]. The strength-weighted recall criterion fails at −0.0058 [−0.0101, −0.0030] against the required +0.03. Weakest-quarter recall is −0.0126 [−0.0144, −0.0108]. That passes the −0.03 guard but moves the wrong way. The SSL encoders fire slightly fewer detections (FP/frame 1353–1356 against 1397) while ranked metrics hold, which looks like a calibration shift rather than better detection.
- **The better readout reveals no hidden gain.** The offset head (H1) improves every encoder by the same +0.017. The representation × readout interaction is −0.0001 [−0.0015, +0.0012].
- **By angle.** Small gain at 1 mrad (+0.0044 [−0.0026, +0.0097]), small loss at 4 mrad (−0.0036 [−0.0083, −0.0009], 0/7). IMG/e050 leads every encoder by +0.111 to +0.114 (+0.17 at 4 mrad).

**Stage 3C-1 (frozen original DINO + IMG), job 63426720.**

| e050 contrast | Estimate [95%] | Seeds | Families > 0 |
|---|---|---|---|
| HYB-orig − IMG | +0.0172 [−0.0050, +0.0447] | +0.0139/+0.0204 | 3/7 |
| HYB-orig − wrong-frame hybrid | −0.0016 [−0.0223, +0.0175] | −0.0189/+0.0157 | 5/7 |
| HYB-orig − random-patch hybrid | +0.0289 [−0.0146, +0.0770] | +0.0329/+0.0249 | 6/7 |
| Weakest-quarter recall guard | −0.0598 [−0.0823, −0.0451] | −0.0487/−0.0709 | 0/7 (fails) |

- The interval neither shows a gain (lower bound ≤ 0) nor excludes one of planning size (upper bound +0.0447). Three families carry the mean.
- A hybrid trained on another frame's tokens scores the same, so frame-specific value of DINO tokens is not established.
- At the 0.5 cutoff the hybrid is more precise (FP/frame 659 against 875) but loses weak peaks (weakest-quarter recall 0.197 against 0.257). Whether that loss is a ranking problem or only an operating-point shift is what the proposed CPU replay would measure.
- The hybrid costs 1.17 against 0.63 ms/frame.

## Scope and limits

- Seven open development families, also used in Stages 1–3. One dose (3.78e6 e⁻/frame). Simulated diffraction. Reference strength from the `dataPots` A7 potential.
- Supervised heads on frozen encoders after the archived SSL recipe (u500). End-to-end tuning, label efficiency, flow matching and experimental transfer were not tested.
- Two SSL seeds share one head seed. Their block-2 tokens are nearly identical, so intervals are conditional on these runs.
- No independent families have been opened. The 14 fresh-validation and 28 final-test families stay reserved.

**Verdict.** Close the tested SSL question as NO_MEANINGFUL_GAIN for this protocol. No new GPU run is needed for this conclusion. The registered 3B and 3C-1 decisions stand unchanged.
