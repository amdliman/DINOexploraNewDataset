# Verify the Stage 3C CPU replay and close the DINO assessment

Use this handoff only for a returned **r3 replay** job. Job 63426720 is the completed r2 training experiment. Do not relaunch it. If no replay job exists, follow the [current index](README.md). Iman runs the scientific jobs.

Read [V3 status](../V3_STAGE_STATUS.md), the approved local r3 freeze, [replay design](Stage_3C_Weak_Peak_Replay_Proposal.md), [V3.6 decision](V3_6_DINO_Decision_and_Bragg_Detection_Plan.md) and both original decision records for [3B](../reports/v3/stage_03b/verified_job63389149/agent_checks/decision.json) and [3C-1](../reports/v3/stage_03c/verified_job63426720/agent_checks/decision.json). The frozen design controls the actual run. Disclose any deviation from the proposal.

## Verify the job before interpreting it

1. Resolve any resumed Slurm ID to the original output directory. Check exit status, code and configuration fingerprints, full input hashes, frozen matrix, receipts, logs, resource use, notebook identity and errors, independent checker output and checksums. Confirm no training, inference or reserved data access. Record whether any GPU time was billed.
2. Verify the planned partition set. The proposed matrix has 24 image/hybrid and 20 H1 partitions, each with 525 frames. IMG h0 and original H1 come from 3A. Verify both from their source paths. Confirm the four archived encoders, seven development family IDs in the exact order, condition-specific labels, candidate ranks, global reference rows and the two distinct seed schemes.
3. Require an independent checker in the allocation, using saved inputs and no production imports. Recompute the primary contrasts and percentiles from source events and candidate scores. Check scoring assignments from coordinates on a deterministic sample spanning both panels, every angle, seed and condition. Include direct comparisons with the full-precision 3B and 3C records. Verify integer counts exactly and unrounded metrics to 1e-9, or report the specific failed check. Compare rounded displays only at their displayed precision.
4. Independently audit the saved point row, a draw with an omitted and a repeated family, and a single-family draw. Check that each cutoff admits the entire selected tie group, and that the next active group would exceed the cap unless the list is exhausted. Verify achieved rates and support flags, including 4 mrad at the pooled cutoff. Compare the same matcher on both sides of any threshold change.
5. Rebuild at least one example of each observed weak-reference category and one transition in each direction from the coordinates and reference IDs. Check the sum of categories and the recall-difference identity for every reported cell. Verify empty categories explicitly. Run expensive audits in the allocated job. Use only small saved outputs for local spot checks.
6. On failure keep the failed evidence and report the first causal issue. Do not interpret incomplete comparisons. Provide a scoped repair plan. A resume requires identical fingerprints. A scientific design change requires a new version and PI decision.

## Fixtures that should catch subtle errors

Include these deterministic cases in the job tests before processing data.

| Case | Expected result |
|---|---|
| One frame, ordered events at scores 0.9 TP, 0.8 FP, 0.7 FP, 0.7 TP and cap 1 FP/frame | Keep the first two. The tied pair cannot be split. The FP-only level consumes the budget. |
| One frame, two FPs tied at the top and a cap of 1 | Empty prefix. Recall is zero for a nonempty reference set. Precision is undefined. |
| One candidate equidistant from two eligible references | The ranked matcher uses the earlier A7 ordinal. A single candidate cannot recover both. |
| Retained candidate assigned to a strong reference with a weak neighbor within 2 px | Count the weak miss as a competing assignment, even if another candidate lies below cutoff. Filtering to weak labels first would be wrong. |
| Candidate exactly 2 px away versus just beyond it, with no competing edges | The first is inside the geometric tolerance. The second is outside. |
| A reference at global row zero, an FP coded −1 and multiple frames | Row zero remains valid. The sentinel cannot index the last reference. |
| Repeated family, absent family and one frame with no detections | Recompute the weighted cutoff and include every replicated frame in the FP denominator. Exclude absent-family scores from cutoff reporting. |
| Strictly increasing score transform that preserves all ranks and ties, such as halving finite fixture scores | Ranked AP, IR-AP and matched-cap results stay unchanged. The numeric 0.5 cutoff can change recall. |
| No weak references or zero total A7 strength | Mark the affected rate undefined, apply the original eligible-frame rule, and report defined draw counts. |

## Required final answer to Iman

Lead with a plain-language decision on each line of evidence.

- **Adaptation.** State the original 3B H1/e020 physical-versus-original effect, interval and +0.010 target. Keep the Poisson comparison separate. Then report the r3 matched-cap diagnostics for the five archived encoders.
- **Detector choice.** Show IMG, same-frame and trained wrong-frame hybrids at ranked 0.5 and the primary cap. Report the paired weak-recall gap, change in the gap, achieved FP rates, uncertainty and remaining coverage or ranking losses. Preserve the registered r2 verdict.
- **Scientific scope.** Name the reused families, single dose, reference-strength proxy and missing independent or experimental confirmation. Do not interpret recalled weak A7 peaks as demonstrated diffuse-order recovery.
- **Recommendation.** Use [the alternatives](Bragg_Detection_Alternatives.md) to select one proposed next step or keep IMG. Say which observed error the proposed intervention would address and what result would stop it. No sweep or automatic promotion.

Preserve the sealed job and create a new verified snapshot only after checks pass. Record the run seal, verification evidence, decision and limitations. Update the status, current prompt pointer and final notebook conclusion using existing project conventions. Keep the five record fields distinct. Mark unrun sections deferred. End this investigation even if the diagnostic remains inconclusive. Await a separate PI decision for any proposed experiment.
