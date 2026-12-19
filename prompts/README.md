# Start here for Bragg-center detection

**V3.7 · December 18, 2026 · Stage 3D proposal only**

Read [V3_7_Probe_Conditioned_IMG_Design.md](V3_7_Probe_Conditioned_IMG_Design.md) and [V3 status](../V3_STAGE_STATUS.md). Write one costed proposal for improving weak-peak detection with the existing full-resolution IMG model. The proposal should distinguish the value of generic filtering, the convergence angle and the actual probe. First establish which of those distinctions the data could support.

## Give the VS Code agent this instruction

> Work in `/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset`. Fetch `origin/main` and preserve my local edits. Follow `prompts/V3_7_Probe_Conditioned_IMG_Design.md`. Prepare Stage 3D proposal r1 with the input audit plan, comparison matrix, decision rules, source inventory and costs. Update `V3_STAGE_STATUS.md`. Stop for my review before implementation, numerical experiments, jobs or holdout access.

## Why this is the next task

- **The DINO investigation is closed for the tested protocols.** Stage 3B found no useful SSL gain against the +0.010 IR-AP target. At 25, 50 and 100 FP/frame, the upper bounds for the physical SSL gain in intensity-weighted recall were at most +0.0003 against the +0.03 planning value. Original DINO remains the scientific reference.
- **IMG stays the benchmark.** The separate 3C-1 hybrid comparison remains inconclusive. At a common 650 FP/frame, the weak-recall difference shrank to −0.006 [−0.021, +0.014]. The wrong-frame control matched the strong-peak gain.
- **The [verified replay](../reports/v3/stage_03c_replay/verified_job63454506/REPORT.md) identified missing candidates.** At 650 FP/frame, 78.2% of IMG's missed weak peaks lacked a nearby candidate anywhere in the list. This was the largest category in all seven families. The proposal should test whether a probe input helps at practical FP rates.

[Master prompt](DINOv3_ExPLoRA_V3_Intensity_Aware_Physics_Guided_Staged_Agent_Prompt_Rev2.md), Section 11, points to V3.7. It replaces the immediate V3.6 task and refines [the earlier three-arm idea](Bragg_Detection_Alternatives.md) for this proposal. An angle-only effect ends the exposure-specific claim. It can still justify evaluating a simpler angle-based filter. Preserve all verified results. An existing local draft should be reconciled with the current status before writing. Job 63454506 and its resume 63459764 are complete.

## Earlier work

| Record | Purpose |
|---|---|
| [V1](../STAGE_STATUS.md) and [V2](../V2_STAGE_STATUS.md) | Original physical-view pilot, consumed test, readout study, SSL scaling and physical transfer |
| [1A](v3_stage01_session_prompt.md) and [1B](v3_stage01b_session_prompt.md) | Intensity-aware rescoring |
| [2A](v3_stage02_session_prompt.md) and [2B](v3_stage02b_session_prompt.md) | Visibility, overlap, controls and token-grid diagnostics |
| [V3.3](V3_3_Master_Prompt_Amendment.md), [3A implementation](v3_stage03a_session_prompt.md) and [verification](v3_stage03a_verify_session_prompt.md) | Detector and strength readout selection |
| [V3.4](V3_4_Stage_3B_IMG_Stage_3C_Amendment.md), [3B implementation](v3_stage03b_session_prompt.md) and [verification](v3_stage03b_verify_session_prompt.md) | Five frozen encoders under identical head protocols |
| [V3.5](V3_5_Stage_3C1_Hybrid_IMG_DINO_Mechanism_Approved_Amendment.md), [3C implementation](v3_stage03c_session_prompt.md) and [verification](v3_stage03c_verify_session_prompt.md) | Frozen original DINO with IMG, trained controls and mechanism probes |
| [V3.6 decision](V3_6_DINO_Decision_and_Bragg_Detection_Plan.md), [replay proposal](Stage_3C_Weak_Peak_Replay_Proposal.md) and [verification](v3_stage03c_replay_verify_session_prompt.md) | Completed CPU replay of saved predictions and decision on the tested DINO approaches |
| [Independent confirmation brief](DINO_Independent_Confirmation_Proposal.md) | Reserved for a separate decision about unseen families. No validation or test access. |

The [V1 specification](https://github.com/amdliman/DINOexploraNewDataset/blob/28ccdd4698c1bbb797eb1cb3c8c2675276971f98/prompts/DINOv3_ExPLoRA_4DSTEM_Physical_Views_Staged_Agent_Prompt.md), [V2 specification](https://github.com/amdliman/DINOexploraNewDataset/blob/28ccdd4698c1bbb797eb1cb3c8c2675276971f98/prompts/DINOv3_ExPLoRA_4DSTEM_Physical_Views_V2_SSL_Localization_Staged_Agent_Prompt.md) and [V2 session handoffs](https://github.com/amdliman/DINOexploraNewDataset/tree/28ccdd4698c1bbb797eb1cb3c8c2675276971f98/prompts) are available in Git history. Use them for context without restoring old instructions into the active branch.
