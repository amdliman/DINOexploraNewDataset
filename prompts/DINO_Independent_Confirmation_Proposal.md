# Would the tested adaptation help on unseen material families?

**Optional design brief · No holdout access authorized.** Use only if Iman asks for independent confirmation of the bounded DINO finding. An answer about the seven open development families already exists. The [CPU replay](Stage_3C_Weak_Peak_Replay_Proposal.md) can explain missed peaks but cannot supply independent families.

## 1. Define one claim before opening any data

Follow the [master](DINOv3_ExPLoRA_V3_Intensity_Aware_Physics_Guided_Staged_Agent_Prompt_Rev2.md), sections 8.8 and 9, including its provision for an explicitly approved bounded negative result. Propose one fixed Stage 5 comparison without a new SSL sweep or a new head selection.

- **Primary effect** is physical u500 minus original DINO using the frozen H1/e020 heads from 3B and 3A, evaluated on the physical composite with frame-balanced linear IR-AP at 2 px. Use the exact trained weights, preprocessing, reference construction and eligibility rules. Verify every head and encoder hash. Use H0 as the historical secondary readout under the master rules.
- **Controls** are Poisson-only u500 versus original and physical versus Poisson-only. Pair SSL seeds 0 and 1 within each family draw. Use the shared original once. Include frozen IMG/e050 as a detector benchmark. Report its two head seeds separately. It answers a different question. No adapted hybrid, model search or substitution of the best seed.
- **Scope** is performance conditional on these archived runs. Two seeds and a single H1 initialization cannot establish general training stability. Never duplicate seeds to meet a sample-size goal.

## 2. Protect the independent families

Use the revised `v2-cohort-v2` registry and roles, documented in [V2 status](../V2_STAGE_STATUS.md) under the verification of Stage 3 data planning. The initial cohort had 31 holdout families overlapping earlier project training. The revised cohort excluded those overlaps. Verify the actual role hashes, related structures, orientations, parent IDs, previous training and prior use again under the approved lock. Never recycle the 14 spent V1 test groups.

V2 reports 1,050 labeled frames for 14 fresh validation families and 28 reserved final-test families. Existing labels do not establish that all challenge views exist. Do not access reserved frames or outcomes while designing. Use historical metadata to estimate the cost of any missing conditions and of the independent scorer. Check feasibility before materialization. If a required regime is unavailable, request a revised design before seeing any fresh results.

## 3. Avoid an open-ended sequence

1. **Design only.** With development-only evidence, estimate the likely interval width for the planned family count. State assumptions and sensitivity to heterogeneity. Avoid treating depths, views or seeds as new material families. If the design cannot distinguish the proposed effect sizes, say so before spending the holdout.
2. **Validation only after approval.** Write and hash the validation lock first. Include contrast order, fixed condition weights, frame IDs or deterministic selection rules, dose, paired realizations, masks, heads, reference and input pipeline, tie policy, operating point, guard tolerances, missing-data handling and procedures for new simulations. Use validation for a predeclared feasibility or calibration role. Any choice informed by validation makes that set development data for that choice. Report its results separately.
3. **One final test only after separate approval.** Freeze and verify a final selection and input plan before materializing the reserved test. Preserve the locked model identities. Hash realized inputs and labels before scoring. Run all arms on identical inputs. Apply whole-family paired resampling, retain full-precision decisions, and report all planned outcomes including failures. Predeclare hierarchical testing or multiplicity control for additional confirmatory claims.

## 4. State the result that the data support

For the primary effect, distinguish the following outcomes under the frozen rule. L and U are the lower and upper 95% family interval endpoints.

| Outcome | Interpretation |
|---|---|
| U below +0.010 | The interval excludes the project's target gain for this tested pipeline. Report possible smaller gains or harm. |
| Estimate at least +0.010, L above zero, both seed effects positive, all locked guards and recall requirements pass | Evidence of benefit meeting the point target. Only L above +0.010 supports a lower bound above that target. |
| Other valid result | State the unresolved gain or failed guard and its size. Keep the decision inconclusive where appropriate. |
| Invalid evidence, split contamination or missing required control | No scientific reading until the failure has been accounted for. |

Credit physical variation separately only if the locked physical-versus-Poisson test supports it. Report simulation, dose and hardware scope. Preserve all locks. No retuning on the final test, even if the answer remains inconclusive.
