# Start here for Bragg-center detection

**V3.9 · December 19, 2026 · After verified Stage 3D**

**Keep IMG unchanged.** The [verified 3D decision](../reports/v3/stage_03d/verified_job63479229/agent_checks/decision.json) closed the probe-channel comparison. Job 63479229 and resume 63488917 are complete. The angle-based channel reduced weak-peak recall at 50 false positives per frame in all seven development families.

The [3B result](../reports/v3/stage_03b/verified_job63389149/decision_inputs.json) bounds the improvement from the tested physical DINO adaptation below the project's +0.010 target on those families. The separate frozen-token hybrid remains inconclusive. The priority is to assess whether the DINO finding generalizes to new materials.

## Next VS Code session

Follow [V3_9_Stage_5A_Readiness.md](V3_9_Stage_5A_Readiness.md) when Iman requests the next step. Use the [current status](../V3_STAGE_STATUS.md) for verified evidence. The [master prompt](DINOv3_ExPLoRA_V3_Intensity_Aware_Physics_Guided_Staged_Agent_Prompt_Rev2.md) governs data separation and execution. The earlier development and launch instructions are historical.

> Fetch `origin/main` and preserve my edits. Follow `prompts/V3_9_Stage_5A_Readiness.md` for planning only. Complete the development summary and prepare one costed Stage 5A validation proposal using archived models. Stop for my review before opening any reserved data, training or submitting jobs.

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
| [V3.7 design](V3_7_Probe_Conditioned_IMG_Design.md), [V3.8 implementation](V3_8_Stage_3D_Implementation.md) and [3D decision](../reports/v3/stage_03d/verified_job63479229/agent_checks/decision.json) | Completed comparison of fixed and angle-based probe inputs. IMG retained. |
| [Independent confirmation brief](DINO_Independent_Confirmation_Proposal.md) | Methodological background for V3.9. Validation and final test access each require separate approval. |

The [V1 specification](https://github.com/amdliman/DINOexploraNewDataset/blob/28ccdd4698c1bbb797eb1cb3c8c2675276971f98/prompts/DINOv3_ExPLoRA_4DSTEM_Physical_Views_Staged_Agent_Prompt.md), [V2 specification](https://github.com/amdliman/DINOexploraNewDataset/blob/28ccdd4698c1bbb797eb1cb3c8c2675276971f98/prompts/DINOv3_ExPLoRA_4DSTEM_Physical_Views_V2_SSL_Localization_Staged_Agent_Prompt.md) and [V2 session handoffs](https://github.com/amdliman/DINOexploraNewDataset/tree/28ccdd4698c1bbb797eb1cb3c8c2675276971f98/prompts) are available in Git history. Use them for context without restoring old instructions into the active branch.
