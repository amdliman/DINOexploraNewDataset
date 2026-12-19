# Stage 3C replay · frozen protocol r3 (PI-amended)

**Frozen 2026-12-18, before any replay code, job or outcome exists · git `8579986` + uncommitted proposal_r3 · protocol ID `3C-R3`**

This folder controls the run. It is written once, sealed read-only with `SHA256SUMS`, and never overwritten. A design change after any r3 outcome is seen needs a new revision and a PI decision. The runtime configuration pins this folder through `stage03c_replay.freeze.sha256sums_sha256`.

## 0. Authority and what this replay cannot change

- **Approval (Iman, 2026-12-18, verbatim scope).** "I approve the proposed r3 replay with the following refinements." The refinements are listed as A1–A8 in Section 1. Implementation, lightweight checks and an exact submission command are authorized. Iman submits the job.
- **Registered conclusions stay as recorded.** 3B (H1/e020 physical − original IR-AP +0.0021 [−0.0016, +0.0043], below the +0.010 planning effect): `NO_MEANINGFUL_GAIN`. 3C-1 (e050 HYB-orig − IMG IR-AP +0.0172 [−0.0050, +0.0447]; weakest-quarter guard −0.0598 [−0.0823, −0.0451]): `INCONCLUSIVE`. See [DECISION.md](../proposal_r3/DECISION.md). No replay metric rescues, revises or replaces them. The −0.03 guard stays attached to the registered operating point.
- **Not authorized.** Training, inference, simulation, checkpoint access or search, threshold adoption, new SSL, 3C-2, Stage 4/5, independent validation or testing, holdout access. Caps and per-draw cutoffs use development labels and are never deployable thresholds.

## 1. Changes from proposal r3 (PI amendments A1–A8)

| ID | Proposal r3 | Frozen r3 |
|---|---|---|
| A1 | 650 FP/frame primary; 44 partitions | Unchanged |
| A2 | Descriptive caps 100 and 850; curve 0 to the common maximum in steps of 10 | Secondary budgets **25, 50, 100, 850** FP/frame. **Complete** recall-versus-FP curves for every partition from 0 to the end of its list (Section 4.3) |
| A3 | Count, weighted, strongest-tenth and weakest-quarter recall; precision | The same at every budget, plus **localization error with matched coverage** (Section 4.5) |
| A4 | Weak-miss categories at 650 and ranked 0.5 | Named **candidate-generation failure**, **confidence-ranking failure** and **competing assignment**. Evaluated for the weakest quarter, the strongest tenth and all references, at every budget, at ranked 0.5 and at the end of the list (Section 4.6) |
| A5 | Panel B descriptive at the caps | An explicit, predeclared answer to whether physical SSL improves downstream detection at **practical FP rates 25, 50 and 100**, beside the unchanged registered 3B decision (Section 5.2) |
| A6 | CPU `m5483` proposed, account undecided | **One-time exception:** CPU account `m5483`, QoS `shared`, for this replay only. Iris checked before freezing (Section 7). No automatic switch to the GPU account |
| A7 | One recommendation from the alternatives | After verification the DINO investigation closes with **exactly one** next research direction chosen by the predeclared rule in Section 5.3 |
| A8 | — | Restated: no new SSL training, 3C-2, or independent validation or testing |

**Differences from freeze r2 and the original handoff.** r2 trained and scored the 3C-1 fits. r3 trains nothing and reads only saved predictions. The original replay handoff had 24 panel A partitions. V3.6 added the 20 panel B partitions (five archived H1/e020 encoders) so that the hybrid study does not stand in for an SSL comparison.

## 2. Matrix: 44 partitions in two panels

Four physical conditions × 525 frames, seven open development families, one dose. Composite weights: `defocus_p_B` 1/6, `defocus_m_C` 1/6, `astig_D` 1/3, `alpha105_E` 1/3. The family is the sampling unit. Every path and manifest digest is in [matrix.json](matrix.json).

| Panel | Arm | Seeds | Source snapshot (`reports/v3/…`) | Fit/epoch | Partitions |
|---|---|---|---|---|---:|
| A | IMG | h0 | `stage_03a/verified_job63381268` | `IMG/e050` | 4 |
| A | IMG | h1 | `stage_03c/verified_job63426720` | `IMG_h1/e050` | 4 |
| A | HYB-orig (same frame) | h0, h1 | `stage_03c/verified_job63426720` | `HYB-orig_h*/e050` | 8 |
| A | HYB-wf (trained wrong frame) | h0, h1 | `stage_03c/verified_job63426720` | `HYB-wf_h*/e050` | 8 |
| B | original DINO | shared | `stage_03a/verified_job63381268` | `H1/e020` | 4 |
| B | physical SSL | s0, s1 | `stage_03b/verified_job63389149/encoders/early_physical_s{0,1}_u500` | `H1/e020` | 8 |
| B | Poisson-only SSL | s0, s1 | `stage_03b/verified_job63389149/encoders/early_poisson_only_s{0,1}_u500` | `H1/e020` | 8 |

- **Pairing.** Panel A pairs head seeds: HYB_h0 − IMG_h0 and HYB_h1 − IMG_h1. Panel B pairs SSL seeds under one common head seed: physical_s{0,1} − original, Poisson_s{0,1} − original, and physical_s{0,1} − Poisson_s{0,1}. The original is shared. h0 is never paired with s0, and the panels are never pooled.
- **Excluded.** HYB-rp (historical context), the clean and nominal-counted conditions, and the e020 hybrids. No SSL-adapted hybrid exists.
- **Shared inputs.** From 1A `stage_01/verified_job63282574`: `evidence/original/<condition>/frames.parquet` and `evidence/references/<condition>.parquet`. Each condition uses its own references, which are never aligned across conditions by row. Family resamples come from `reports/v2/physical_transfer/job_62941819/family_weights.npz` (sha256 `9d742967…`, equal to the 1A provenance pin): shape (2001, 7), with an all-ones point row and whole-family multiplicities.
- **Matching coordinates.** All 44 fits have offset heads. The 3A, 3B and 3C scoring matched the stored float32 refined `row`/`col`, as float64, against the float64 A7 reference `row`/`col`. The replay uses exactly these.

## 3. Historical parity (every partition; any failure stops that panel)

1. **Joins.** Join candidates to events one-to-one on (frame, rank). Require 525 frames, a complete rank sequence 0…n−1 per frame, and non-increasing float32 scores within each frame. `primary` must equal score ≥ 0.5. Each `ref_px2 ≥ 0` must be a global row of this condition's reference table inside the same frame, and no reference may be used twice. −1 marks an FP, and row 0 is valid.
2. **Rematch.** Use the unchanged V2 functions on every frame. `detection.ranked_matches` (greedy nearest-unmatched, inclusive 2 px, ties to the earlier A7 ordinal) must reproduce `ref_px2` exactly and `dist_px2` as float32. `detection.match_centers` on the ≥ 0.5 prefix (maximum cardinality, then minimum distance) must reproduce the `op_px2` rows of `matches.parquet` exactly.
3. **Metrics.** Recompute from the stored events and the pinned multiplicities, at the point row and all 2,000 draws:
   - op-0.5 recall, precision, FP/frame, frame-balanced linear weighted recall, and strongest/weakest-group recall;
   - ranked AP (`v2.metrics.LevelAP`), IR-AP, final recall and recall at precision 0.25/0.5 (`metrics.RankedLevels`).

   Integer counts in `metrics.json` must match exactly. Floats must lie within 1e-9 of `metrics.json` and `draws.npz` (NaN equals NaN).
4. **Decision parity.** The paired composites must reproduce, within 1e-9 (estimate, bounds and seed points) and with exact `families_positive`:
   - all six H1/e020 contrasts in `stage_03b/verified_job63389149/decision_inputs.json` (primary, ap, weakest, intensity_recall, poisson, physical_poisson);
   - the e050 `delta_IMG`, `delta_wf`, `ap` and `weakest` contrasts in `stage_03c/verified_job63426720/decision_inputs.json`.

   `delta_rp` uses HYB-rp, which lies outside the matrix, so it is marked not applicable.
5. **Strata.** Weak and strong flags recomputed by `metrics.strength_strata` (within-frame descending A7 rank, ties by ordinal, percentile (rank + 0.5)/n, weak > 0.75, strong ≤ 0.10) must equal the 1A reference columns `weakest_group` and `strongest_group`.
6. **Invariant.** In every frame, greedy TP at 0.5 ≤ op TP at 0.5. The two matchers are never mixed in one contrast. Every budget, curve and category below uses the greedy ranked matches, which are prefix-consistent. The registered op-0.5 point is reported beside them as history.

## 4. Operating rules and quantities

### 4.1 Rules

| Rule | Cutoff | Role |
|---|---|---|
| `B650` | Common FP cap 650 FP/frame | **Primary** diagnostic |
| `B25`, `B50`, `B100` | Common FP caps | Secondary; the **practical** budgets for Section 5.2 |
| `B850` | Common FP cap | Secondary, descriptive |
| `R050` | Score ≥ 0.5, greedy ranked matches | Same-matcher reference for the fixed cutoff |
| `END` | The complete list | Geometric and matched ceiling |

### 4.2 Cap cutoff (applied per arm, seed, condition and draw)

- **Prefix.** Pool all events in descending score. Make one indivisible group per exact float32 score, so that ties within and across frames are never split. Retain the longest prefix whose cumulative FP count is at most B × N, where N counts every replicated frame in the draw, including frames without detections. An empty prefix is valid, and FP-only groups count.
- **Reported cutoff.** The lowest retained score among events of families with positive draw multiplicity (+∞ for an empty prefix). Absent-family events never set a cutoff. There is no interpolation, tie splitting, recall optimisation or calibration fit.
- **Computation.** Per family, cumulative counts are taken over that family's own sorted events and located by score search. The cutoff group comes from a bisection on the monotone pooled FP count. No events × draws matrix is built.
- **Flags.** Achieved FP/frame is ≤ B by construction. Each cell records the next attainable rate (the group after the cutoff, which must exceed B) or, when the whole list stays within B, the flag *exhausted*. An exhausted point row gives no reading.
- **Rate match.** τ_B = max(1.0, 0.002·B) FP/frame, which gives 1.0 at 25, 50 and 100, 1.3 at 650 and 1.7 at 850. A contrast cell (one seed pair and one condition) is rate-matched in a draw when the two achieved rates differ by at most τ_B. A contrast is rate-matched in a draw when all eight of its cells are. The report gives the share of rate-matched draws. If the point row is not rate-matched, the cell is labelled *tie-limited* and both arms' next attainable rates are shown.

### 4.3 Complete curves (A2)

At the point row of every partition, the rules are evaluated at every integer FP/frame from 0 to 100, every 10 FP/frame from 110 to 2,000, and at the end of the list. Points beyond a list's end are flagged as exhausted. Composite curves (seed means, condition-weighted) are drawn only where no component is exhausted.

### 4.4 Quantities at every rule (point row, 2,000 draws, 7 single-family rows)

Retained count, TP, FP, achieved FP/frame, count precision (undefined when nothing is retained) and count recall. Intensity-weighted recall uses `frame_balanced__linear` from `metrics.reference_weights`, with the eligible-frame rule unchanged. Strongest-tenth and weakest-quarter count recall are also computed. Empty denominators are undefined, and the number of defined draws is reported.

**Angles.** 1, 2 and 4 mrad keep the pooled cutoff and report their own achieved rate, recall, weakest-quarter recall, intensity-weighted recall and weak-miss categories. These are descriptive.

### 4.5 Localization with matched coverage (A3)

- **Per arm.** The Euclidean error in px of each retained greedy match: refined candidate minus A7 reference, recomputed in float64. MAE and RMSE are reported with intervals. Median and 90th percentile are reported at the point row. TP count and recall are always shown beside them.
- **Matched coverage.** For each contrast cell, the error is computed over the references found by **both** arms, each at its own cutoff in the same draw. The report gives each arm's MAE on that common set, their difference, the common count and its share of the references. Composites are condition-weighted inside each draw, and seed pairs are averaged. No localization tolerance has been locked, so the reading is descriptive.

### 4.6 Every missed reference (A4)

For each reference r, s_found is the score of its ranked match, and s_near is the highest score of any candidate within an inclusive 2 px in the complete list. All strengths are matched first, and only then are references stratified. At cutoff c, the first matching row applies:

| Order | Category | Rule |
|---|---|---|
| 1 | Found | s_found ≥ c |
| 2 | **Candidate-generation failure** | No candidate lies within 2 px anywhere in the complete list |
| 3 | **Confidence-ranking failure** | s_near < c: every nearby candidate scores below the cutoff |
| 4 | **Competing assignment** | Otherwise: at least one retained nearby candidate, each assigned to another reference |

- **Validity check.** Every candidate within 2 px of r that is ranked before r's found candidate (or every such candidate, if r is never found) must carry `ref_px2 ≥ 0` and ≠ r. Any exception fails the job.
- **Scope.** All references, the weakest quarter and the strongest tenth, at every rule. At `END` the ranking category is empty by construction.
- **Identities checked in every reported cell.** The four fractions sum to 1. Found equals the stratum's recall exactly. For each contrast, Δrecall = −Σ Δ(miss fractions).
- **Transitions.** At the point row, per seed pair, condition and rule, transitions are counted in both directions: found by A and missed by B, and the reverse. Net change therefore cannot hide churn. IMG's own error composition is reported, not only the differences, with a 4 mrad breakdown for IMG and HYB-orig.
- **Caveat.** A nearby candidate can occur by chance in a crowded pattern. Missing coverage is specific to the saved decoder and does not prove a peak is physically invisible. Recalled weak A7 peaks are not evidence of diffuse-order recovery.

### 4.7 Intervals and contrasts

- **Within each draw.** Counts, cutoffs, denominators and recalls are recomputed with the same family multiplicities on both sides. Conditions are combined with the composite weights, and then paired seed differences are averaged.
- **Reported per contrast.** The point row, the 2.5th and 97.5th percentiles of the 2,000 draws, the number of defined draws, both seed points, and `families_positive` from the seven single-family indicator rows. Pooled AP is never rebuilt from family values, and seeds are never counted as families.
- **Panel A.**
  - Primary: weakest-quarter recall, HYB-orig − IMG at `B650`.
  - The same contrast at `R050`, and the paired change `B650` − `R050`.
  - HYB-orig − HYB-wf at both points, and HYB-wf − IMG as context.
  - Every quantity in Section 4.4–4.6 at every rule.
- **Panel B.** Physical − original, Poisson − original and physical − Poisson under H1/e020, for every quantity at every rule. The registered 3B IR-AP decision is shown first.

## 5. Readings (computed by the job; the scientific decision stays PENDING until verification)

### 5.1 Panel A at 650 (descriptive)

Let [L, U] be the paired weakest-quarter recall interval of HYB-orig − IMG at `B650`, read against the −0.03 reference:

- U < −0.03: `LOSS_PERSISTS_AT_MATCHED_BURDEN`;
- L > −0.03: `LOSS_BOUNDED_WITHIN_0.03`;
- otherwise `UNRESOLVED`.

The report also gives the share of the `R050` gap removed at matched burden, 1 − Δ(B650)/Δ(R050), with the paired interval of the change, and it reports ties, rate matching and exhaustion. There is no equivalence claim.

### 5.2 Panel B at practical FP rates (A5)

At each of `B25`, `B50` and `B100`, physical − original intensity-weighted recall (the project's planning value is +0.03 absolute) is read as follows:

| Reading | Rule |
|---|---|
| `PRACTICAL_GAIN` | estimate ≥ +0.03, both seed points > 0, lower bound > 0, point row rate-matched and not exhausted |
| `NO_PRACTICAL_GAIN` | upper bound < +0.03 |
| `UNRESOLVED` | otherwise |

- **Physical views specifically.** Physical − Poisson is supported at a budget only if both seed points are > 0 and the lower bound is > 0.
- **Overall answer.** The question is whether physical SSL improves downstream detection at practically relevant FP rates. The answer is **YES** if all three budgets read `PRACTICAL_GAIN`, **NO** if all three read `NO_PRACTICAL_GAIN`, and **MIXED** otherwise, with the per-budget readings shown.
- **Also reported, without a gate.** Count recall, weakest-quarter recall (−0.03 reference), strongest-tenth recall, precision and localization at matched coverage.
- **Status.** This is exploratory. A YES would need its own locked confirmation. It cannot revise the registered 3B `NO_MEANINGFUL_GAIN`.

### 5.3 Closing recommendation: exactly one (A7)

The rule uses IMG's own weakest-quarter misses at `B650`: the composite point row, averaged over h0 and h1. Let g, r and c be the generation, ranking and competing shares of those misses, which sum to 1.

| Step | Condition | Recommendation |
|---|---|---|
| (a) | The largest share is ≥ 0.50, and the same category is largest in ≥ 5 of the 7 single-family rows | The mapped action:<br>• g → the matched-probe input comparison ([alternatives §2](../../../../prompts/Bragg_Detection_Alternatives.md));<br>• r → one candidate reranker against the unchanged IMG order (§3);<br>• c → an inspection of neighbouring predicted coordinates and reference separations (decoding; §1 row 4) |
| (b) | Otherwise (mixed or unstable) | The least expensive mapped action among categories with a share ≥ 0.25. Cost order: decoding inspection < reranker < matched-probe |
| (c) | IMG has no weak misses | Retain IMG; no new experiment |

- **Context only.** The same composition at `B25`, `B50` and `B100` and the 4 mrad breakdown are reported, but they do not change the choice.
- **Detector status.** In every case IMG remains the working detector and original DINO the scientific reference. The hybrid is not pursued.
- **Authority.** The rule's output is a recommendation for a separate PI decision and authorizes nothing.

## 6. Engineering acceptance (the job's checks)

| Check | Pass condition |
|---|---|
| Fixtures | The nine verification-prompt cases, a bisection-versus-brute-force property test, and synthetic parity cases (draws that omit and repeat a family; a single-family draw). All must pass before any data is read |
| Pins | This freeze's `SHA256SUMS`; the 1A, 3A, 3B and full 3C manifest digests; `family_weights.npz` and its 1A provenance entry; both decision_inputs files |
| Inputs | Every consumed file is re-hashed and equals its snapshot manifest entry (1.15 GB) |
| Parity | Section 3, items 1–3 and 5, in all 44 partitions |
| Decision parity | Section 3, item 4 |
| Invariants | Greedy ≤ op; zero competing-assignment exceptions; category sums, found = recall, and the Δ identity in every reported cell |
| Caps | Every cutoff admits whole groups; the next group with a present family exceeds B unless exhausted; achieved rates ≤ B |
| Integrity | Outputs complete; one receipt per partition bound to the plan fingerprint |

**Independent checker** (`python -I`, numpy/pandas/pyarrow/scipy only, no production imports):

- recomputes the primary contrast and the panel B practical contrasts and their percentiles from source events and candidate scores, using a dense cumulative algorithm that differs from the job's bisection;
- rematches a deterministic frame sample across both panels and every angle, seed and condition with its own greedy matcher;
- audits the point row, a draw with an omitted and a repeated family, and a single-family draw;
- rebuilds one example of each observed category and one transition in each direction;
- compares the full-precision 3B and 3C decision inputs.

## 7. Resources and allocation (A6)

| Item | Value |
|---|---|
| Account, QoS | `m5483` (CPU), `shared`. **One-time exception** to the standing `m5483_g` rule, approved by Iman 2026-12-18 for this replay only. No automatic switch to the GPU account |
| Iris (2026-12-18 22:18 UTC, `iris project m5483`) | m5483: 0.0 charged of 100.0 allocated node-hours. m5483_g: 7.1 of 100.0 |
| Request | `--constraint=cpu`, 1 task, 32 logical CPUs (16 physical cores), `--mem=62464M` (32 × 1952 MB, so memory does not raise the charge), 2 h limit, 16 single-threaded workers |
| Charge ([NERSC policy](https://docs.nersc.gov/jobs/policy/): shared charges ⌈½·max(⌈mem/1952 MB⌉, CPUs)⌉ physical cores) | 16/128 node × wall time. **≈ 0.06–0.13 CPU node-hours** for 0.5–1 h, ≤ 0.25 at the limit. No GPU billed |
| Wall time | 25–60 min. Measured bases: 1B rematch median 27.5 s/partition; 3C scoring 7.3 worker-min/partition, including heatmap decoding and about ten matchers |
| Memory | ≤ 28 GB peak expected (about 1–1.5 GB per worker, plus about 4 GB for the parent) |
| Storage | About 0.3–0.6 GB in the run root, and the same again for the verified snapshot |

## 8. Stop conditions

| Trigger | Action |
|---|---|
| Fixture failure | Stop before reading data; readable failure report |
| A pin, manifest or file digest differs | Stop and report the identity. No substitute checkpoint, partition or seed |
| Parity fails in a partition | Stop that panel. Do not interpret it. Report the first causal mismatch |
| An unexplained weak miss, a category sum ≠ 1, or a failed recall identity | FAIL the job |
| Rate mismatch beyond τ_B, or an exhausted list | Not a failure. Flag it, show the neighbouring points, and give no reading for that cell |
| Interrupted run | Resume only with an identical plan and source fingerprints |
| Any design change after r3 outcomes are seen | New revision and PI decision |
