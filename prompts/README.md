# Start here · DINO as an encoder for Bragg localization

**V3.10 · December 19, 2026 · One required experiment, one conditional follow-up**

**Does a fine-tuned DINO representation let the same small probe learn from fewer labeled materials?** Compare the original encoder with the archived physical and Poisson-only adaptations. The primary comparison uses seven labeled training families. Seven separate development families provide the evaluation.

## Next VS Code session

Read [V3_10_DINO_Encoder_Decision.md](V3_10_DINO_Encoder_Decision.md) and [V3 status](../V3_STAGE_STATUS.md). V3.10 controls the active task when Iman requests Round A. Preserve [V3.9](V3_9_Stage_5A_Readiness.md) planning as a draft. Stage 5A is paused and all holdouts stay closed. The [master prompt](DINOv3_ExPLoRA_V3_Intensity_Aware_Physics_Guided_Staged_Agent_Prompt_Rev2.md) supplies execution and split rules.

> Fetch `origin/main`, preserve my local edits and follow `prompts/V3_10_DINO_Encoder_Decision.md`. Implement Round A only, including its checks and one resumable launcher. Return the cost estimate and one command for me to run. Do not submit a job, implement B or access reserved data.

**After A** · Stop if the result answers the question favorably or the proposed spatial failure is unsupported. Only a verified A meeting the stated conditions and a direct request from Iman activate B. Stop after B regardless of outcome.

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
| [V3.9 readiness](V3_9_Stage_5A_Readiness.md) and [independent confirmation brief](DINO_Independent_Confirmation_Proposal.md) | Draft planning retained. Independent validation and testing remain paused. |

The [V1 specification](https://github.com/amdliman/DINOexploraNewDataset/blob/28ccdd4698c1bbb797eb1cb3c8c2675276971f98/prompts/DINOv3_ExPLoRA_4DSTEM_Physical_Views_Staged_Agent_Prompt.md), [V2 specification](https://github.com/amdliman/DINOexploraNewDataset/blob/28ccdd4698c1bbb797eb1cb3c8c2675276971f98/prompts/DINOv3_ExPLoRA_4DSTEM_Physical_Views_V2_SSL_Localization_Staged_Agent_Prompt.md) and [V2 session handoffs](https://github.com/amdliman/DINOexploraNewDataset/tree/28ccdd4698c1bbb797eb1cb3c8c2675276971f98/prompts) are available in Git history. Use them for context without restoring old instructions into the active branch.
