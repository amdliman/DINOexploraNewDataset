# Start here for Bragg-center detection

**V3.6 · December 18, 2026 · After verified replay job 63454506 (DINO investigation closed)**

The current answer is **no practically meaningful benefit from the tested DINOv3 SSL fine-tuning recipes** under the locked detectors on open development data. The verified CPU replay confirms this at practical false-positive rates. At 25, 50 and 100 FP/frame, physical − original intensity-weighted recall is −0.002, with every upper bound ≤ +0.0003 against the +0.03 planning value. Keep original DINO as the scientific reference and full-resolution IMG as the working detector benchmark. The separate experiment that added frozen original DINO to IMG stays inconclusive. At a common 650 FP/frame its weak-peak loss shrinks to −0.006 [−0.021, +0.014], and its strong-peak gain is matched by the wrong-frame control.

**Waiting on Iman:** the replay's predeclared rule recommends the matched-probe input comparison ([alternatives §2](Bragg_Detection_Alternatives.md)). 78% of IMG's weak misses at 650 FP/frame are candidate-generation failures, the largest category in all 7 families. Choose (1) a registered, costed proposal for that comparison (design only), or (2) retain IMG and stop. See [V3 status](../V3_STAGE_STATUS.md), section "Stage 3C replay r3 verified result".

## Give the VS Code agent this instruction (only after choosing option 1)

> Work in `/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset`. Read this index, the current status (section "Stage 3C replay r3 verified result") and the alternatives, sections 1, 2 and 4. Write one registered, costed proposal for the matched-probe input comparison against unchanged IMG, with the fixed-probe control. Lock the probe-availability and response checks, the primary and stopping criteria, the training protocol and the cost before any fit. Preserve prior results and my local edits. Stop at the design handoff. Do not submit jobs, train models or open holdouts.

## Choose the session by the evidence available

| Starting point | Read and do | End of session |
|---|---|---|
| First visit after 3C-1 | [Decision and evidence](V3_6_DINO_Decision_and_Bragg_Detection_Plan.md), then [replay proposal](Stage_3C_Weak_Peak_Replay_Proposal.md), sections 1–4 | Written answer, checked inventory and costed proposal. No job needed to give the answer. |
| Iman explicitly approves the CPU replay design | [Replay proposal](Stage_3C_Weak_Peak_Replay_Proposal.md), including section 5 | Freeze the reviewed r3 before scoring. Implement, test on tiny fixtures and hand Iman one CPU command. |
| Iman returns a replay job ID | [Replay verification](v3_stage03c_replay_verify_session_prompt.md) | **Done:** job 63454506 verified (`reports/v3/stage_03c_replay/verified_job63454506/`). Do not repeat. |
| Iman chooses the matched-probe proposal (option 1) | [Alternatives](Bragg_Detection_Alternatives.md), sections 1, 2 and 4, and the verified replay section in [V3 status](../V3_STAGE_STATUS.md) | One registered, costed design. No fits, no job. |
| Iman requests a conclusion on new families | [Independent confirmation brief](DINO_Independent_Confirmation_Proposal.md) | Plan a locked comparison. Do not open reserved data. |
| Iman requests a different alternative detector design | [Alternatives](Bragg_Detection_Alternatives.md) | Propose one experiment justified by the measured errors. No automatic training. |

If an approved local design or a newer job already exists, reconcile its identity with [V3 status](../V3_STAGE_STATUS.md) and skip completed work. A generic request to continue applies only within the current scope. A previous launch command is historical. The earlier prompts asking for job 63426720 and for the replay verification (job 63454506) have been fulfilled.

The [master prompt](DINOv3_ExPLoRA_V3_Intensity_Aware_Physics_Guided_Staged_Agent_Prompt_Rev2.md) retains the execution, evidence, metric and holdout rules. V3.6 updates the next task only. No Stage 3C-2, Stage 4 training, Stage 5 access or new model experiment is authorized by this index. Iman runs scientific jobs.

## Earlier work

| Record | Purpose |
|---|---|
| [V1](../STAGE_STATUS.md) and [V2](../V2_STAGE_STATUS.md) | Original physical-view pilot, consumed test, readout study, SSL scaling and physical transfer |
| [1A](v3_stage01_session_prompt.md) and [1B](v3_stage01b_session_prompt.md) | Intensity-aware rescoring |
| [2A](v3_stage02_session_prompt.md) and [2B](v3_stage02b_session_prompt.md) | Visibility, overlap, controls and token-grid diagnostics |
| [V3.3](V3_3_Master_Prompt_Amendment.md), [3A implementation](v3_stage03a_session_prompt.md) and [verification](v3_stage03a_verify_session_prompt.md) | Detector and strength readout selection |
| [V3.4](V3_4_Stage_3B_IMG_Stage_3C_Amendment.md), [3B implementation](v3_stage03b_session_prompt.md) and [verification](v3_stage03b_verify_session_prompt.md) | Five frozen encoders under identical head protocols |
| [V3.5](V3_5_Stage_3C1_Hybrid_IMG_DINO_Mechanism_Approved_Amendment.md), [3C implementation](v3_stage03c_session_prompt.md) and [verification](v3_stage03c_verify_session_prompt.md) | Frozen original DINO with IMG, trained controls and mechanism probes |

The [V1 specification](https://github.com/amdliman/DINOexploraNewDataset/blob/28ccdd4698c1bbb797eb1cb3c8c2675276971f98/prompts/DINOv3_ExPLoRA_4DSTEM_Physical_Views_Staged_Agent_Prompt.md), [V2 specification](https://github.com/amdliman/DINOexploraNewDataset/blob/28ccdd4698c1bbb797eb1cb3c8c2675276971f98/prompts/DINOv3_ExPLoRA_4DSTEM_Physical_Views_V2_SSL_Localization_Staged_Agent_Prompt.md) and [V2 session handoffs](https://github.com/amdliman/DINOexploraNewDataset/tree/28ccdd4698c1bbb797eb1cb3c8c2675276971f98/prompts) are available in Git history. Use them for context without restoring old instructions into the active branch.
