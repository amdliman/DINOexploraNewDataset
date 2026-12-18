# Choose the next Bragg detector from the measured error

**V3.6 · Research options for a later PI decision.** This document authorizes no implementation, training or holdout access. Select one proposal or retain IMG. Do not schedule a series of experiments.

## 1. Start with the end use

The immediate task is to recover eligible A7 centers and reference strength from a measured diffraction pattern. Keep full spatial resolution for the baseline. A detector that recovers strong centers for indexing may still miss scientific features of interest. Report both strong and weak recovery, false calls and coordinate error. A dedicated weak-order claim requires references for that physical phenomenon.

Use the [CPU replay](Stage_3C_Weak_Peak_Replay_Proposal.md) if available. Examine **IMG's own errors** as well as differences against the hybrid. A deficit confined to the hybrid is a reason to keep IMG. Avoid redesigning IMG to fix a hybrid-only failure.

| Evidence | One recommended action | How to tell whether it worked |
|---|---|---|
| Most of the weak-recall gap shrinks under a common FP cap, with comparable coverage | Keep IMG. If a concrete application requires it, lock a useful IMG operating rule. | Check achieved precision, FP/frame, strong and weak recall on disjoint data with the threshold frozen. |
| IMG produces nearby candidates but ranks true peaks below many false calls | Compare one candidate reranker with the unchanged IMG order. | Better recall at a shared burden, a better ranked score and preserved weak recovery. |
| IMG lacks nearby candidates, especially at 4 mrad under overlap | Prioritize the matched-probe input comparison below. | Higher complete-list geometric coverage and ranked accuracy without an uncontrolled rise in false calls. |
| Most losses come from competing assignments | Inspect neighboring predicted coordinates and reference separations. Test one local refinement rule only if a repeatable decoding mechanism is demonstrated. | Reduced competition with preserved close-pair recall. Stage 2A found little benefit from varying NMS alone. |
| The pattern is unstable across families or the current detector already satisfies the specified use | Retain IMG and document what remains unresolved. | No extra job. |

If evidence is mixed, quantify the miss fractions and their variation across families. Prefer the least expensive change supported by the errors. If the replay is skipped and Iman wants a new detector proposal, the matched-probe comparison is the first choice because it tests an available physical input with the existing architecture.

## 2. First model proposal if coverage is limiting

**Does knowing the probe shape improve recovery of overlapping spots?** The working image CNN has seven full-resolution dilated layers and about 56,500 trainable parameters. Its three input channels are copies of the same processed image to numerical precision. Test one change to that input.

Let X be the current processed single image channel, M the linear measured frame for the exact condition and count realization, and P the centered vacuum probe available for that exposure. Let C(M,P) be the full response from [hybrid_response](../src/dinoexplora_pilot/v2/controls.py#L153-L178) with its historical exponent 0.15. This function implements hybrid Fourier correlation. It has no DINO dependency. Normalize responses with one locked training-only procedure applied identically to both correlation arms.

| Arm | Three channels | Meaning |
|---|---|---|
| IMG | X, X, X | Existing detector baseline |
| Fixed probe | X, X, C(M,P₀) | Generic filtering of the same measured image. Use one predetermined nominal 2 mrad training probe across all frames. |
| Matched probe | X, X, C(M,P) | Filtering informed by acquisition geometry |

Before fitting, establish that the probe exists or can be supplied at the intended inference site. Check centering, support, FFT origin, count normalization, physically correct pairing, effective angle and training/view provenance. Test a translated synthetic disk. Never use the clean parent to calculate a feature for a noisy evaluation frame. Never pass target-derived information, family IDs, unavailable thickness or class labels into the detector. Check for family-specific metadata leakage. Measure how much P and C vary within and across angles. If the templates vary essentially only with angle, describe any benefit as angle conditioning. If the two response channels are indistinguishable throughout, skip the redundant comparison and report the limitation.

Use the same starts, head seeds h0/h1, 1,575 training views, frame order, training targets, batch size, 1,250 updates, losses, optimizer, decoding, masks and scoring across arms. Verify IMG reuse by exact identity. The proposed minimum is four new fits if both baseline seeds can be reused. Do not give an augmented arm more training data. Log the cost of generating C and the end-to-end inference rate. Use six conditions with the same four-condition physical composite. Freeze the primary matched-minus-IMG comparison first, then the matched-minus-fixed control. Report fixed-minus-IMG as context. If both filtered models improve similarly, credit the added feature and withhold a claim about choosing the correct probe.

The [Munshi et al. FCU-Net study](https://doi.org/10.1038/s41524-022-00939-9) motivates using the vacuum probe and diffraction pattern together. This proposal retains the current CNN and center labels. It does not reproduce their network or evaluation. Stage 2A found a weak standalone template at 4 mrad. The hypothesis here concerns the information added to a full-resolution learned detector.

## 3. Lower-cost proposal if ranking is limiting

Keep every post-NMS candidate, refined coordinate and detector weight fixed. Test one interpretable reranker against the original center score on the same candidates. An example is a regularized logistic model using the center logit, the model's own predicted log strength and local measured contrast. Define the contrast and feature scaling in advance. Exclude true A7 strength, target coordinates, simulated thickness and family identifiers from features.

Use out-of-family training predictions to fit the reranker. If these do not exist, cost the required training-only cross-fitting before proposing this route. Preserve all seven development families for evaluation. Use a fixed training-only labeling and duplicate policy. The reranker must apply to new frames using inference inputs alone. Rerun greedy assignment after any reordering. Check that geometric coverage remains identical. Report losses in weak peaks explicitly because a strength predictor may favor strong peaks.

For a pure cutoff problem, skip the reranker. Select one threshold on permitted calibration data for an agreed precision or FP requirement. Freeze it before independent evaluation and report the actual achieved rate. A monotone calibration preserving the order and ties cannot improve ranked AP. Neither a descriptive FP cap nor a precision target chosen by looking at evaluation labels is a deployable rule.

## 4. What to lock before approving one alternative

- **Reference and endpoint.** Same IMG benchmark, frame-balanced linear IR-AP at 2 px, identical pooled count precision convention, whole-family resampling, matched head seeds and physical weights. Use matched-budget comparisons on identical support. Include IMG's own per-angle results and report clean and counted nominal separately.
- **Proposed screen for a new detector.** Use the existing +0.010 IR-AP planning effect, positive seed differences and lower 95% bound above zero versus IMG. Require AP lower bound above −0.010 and weakest-quarter recall lower bound above −0.03 at a predeclared operating rule. Lock the application FP or precision requirement, localization tolerance, and whether the project's +0.03 weighted-recall criterion is required before a new job. For a specific matched-probe claim require a positive paired interval versus fixed probe as well. No retrospective changes to 3B or 3C.
- **Stop.** An upper bound below the planning effect rules out that target within this protocol. A wide interval, failed guard or unproven causal control prevents promotion. Keep IMG unless a credible improvement passes the approved criteria. Report the mechanism even if the proposal fails.
- **Scientific usefulness.** Include coordinate error at matched coverage, FP/frame, recovery of top and weak references, failures by family and angle, and inference cost. If downstream indexing is the intended application and ground truth is available, predefine a blind lattice-fit success rate and reciprocal-vector errors. Distinguish oracle-assisted indexing. Use calibrated strain truth for strain claims. See [AutoDisk](https://doi.org/10.1016/j.ultramic.2022.113513) for a related detection-to-lattice workflow.
- **Training and confirmation.** Keep the existing development/validation/test boundary intact. Estimate all fits, scoring, independent checks and memory before seeking approval. Any independent validation, experimental comparison or test requires its own lock.

## 5. When a new SSL question would be justified

If the goal becomes **reducing the number of labeled training families**, consider one separate study of dense SSL with a full-resolution CNN. Compare the same detector trained from scratch, after noise-only pretraining, and after registered physical-view pretraining. Use identical labeled family subsets, paired starts for the downstream task, identical downstream updates and a matched unlabeled corpus for the two SSL arms. Predeclare one label budget and report total compute. Match corresponding reciprocal coordinates on valid shared support. Keep `dataPots`, A7 and family identity targets out of SSL. Preserve a full-label supervised reference.

If Iman specifically wants to distinguish a DINO readout limitation from an SSL limitation, one separate inference-only proposal could apply the existing Stage 3A four-shift H0 averaging to **all five** archived encoders, using identical common support for shifted and unshifted comparisons. The relevant effect is adapted minus original **after the same averaging**, plus its interaction with averaging. The known original-only gain is not evidence of SSL. Do not substitute this diagnostic for H*, rerun hybrid training or pursue it by default.

A supervised DINO fine-tune would answer a new question under a different protocol. A flow-matching model would need its own matched downstream baseline and independently verified benefit. Neither is a condition for closing V3.
