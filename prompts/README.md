# Start here · DINO as an encoder for Bragg localization

**V3.11 · December 19, 2026 · Round A complete · Registered decision `STOP`**

[Read the scientific review and VS Code handoff](V3_11_Round_A_Review_and_Closeout.md) · [Stage status and PI sign-off](../V3_STAGE_STATUS.md)

Neither physical nor Poisson-only SSL met the +0.010 IR-AP target at seven or 21 labeled training families. Physical SSL did not close the gap between seven and 21 families. The spatial test did not qualify Round B. Original DINO remains the encoder reference.

## Next VS Code session

Use the [Round A review](V3_11_Round_A_Review_and_Closeout.md) for the result and the [stage record](../V3_STAGE_STATUS.md) for authorization. Only an explicit acceptance from Iman calls for a documentation update. Preserve local work, the Stage 5A draft and sealed outputs. Keep reserved data closed. No new experiment or job is authorized.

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
| [V3.10 protocol](V3_10_DINO_Encoder_Decision.md), [Round A report](../reports/v3/encoder_a/job_63501564/REPORT.md) and [independent check](../reports/v3/encoder_a/job_63501564/independent_check/summary.json) | Completed test of frozen encoders at different label budgets. Round B did not qualify. |

The [V1 specification](https://github.com/amdliman/DINOexploraNewDataset/blob/28ccdd4698c1bbb797eb1cb3c8c2675276971f98/prompts/DINOv3_ExPLoRA_4DSTEM_Physical_Views_Staged_Agent_Prompt.md), [V2 specification](https://github.com/amdliman/DINOexploraNewDataset/blob/28ccdd4698c1bbb797eb1cb3c8c2675276971f98/prompts/DINOv3_ExPLoRA_4DSTEM_Physical_Views_V2_SSL_Localization_Staged_Agent_Prompt.md) and [V2 session handoffs](https://github.com/amdliman/DINOexploraNewDataset/tree/28ccdd4698c1bbb797eb1cb3c8c2675276971f98/prompts) are available in Git history. Use them for context without restoring old instructions into the active branch.
