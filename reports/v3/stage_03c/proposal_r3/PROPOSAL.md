# Stage 3C replay r3 · one CPU replay of saved Bragg-center predictions

**Proposal only · 2026-12-18 · git `8579986` · status PROPOSAL_ONLY_NOT_APPROVED**

No freeze, code, job or new result exists for r3. Approval of this design authorizes only writing `freeze_r3/`, the implementation and tiny CPU tests. Iman runs the job.

## 0. The answer that does not need this replay

The tested DINO SSL adaptation gives **no practically meaningful gain** (3B H1/e020 physical − original +0.0021 [−0.0016, +0.0043], below the +0.010 target). The frozen-DINO + IMG hybrid is **inconclusive** (3C-1 e050 +0.0172 [−0.0050, +0.0447]; weak-peak guard −0.0598 [−0.0823, −0.0451]). See [DECISION.md](DECISION.md). Nothing in r3 can change these registered readings.

## 1. Question and scope

- **Primary diagnostic (panel A).** IMG and the same-frame hybrid run under the same false-positive cap of 650 FP/frame. How much weakest-quarter recall does the hybrid gain or lose there, and how much of the gap at the fixed 0.5 cutoff is an operating-point effect?
- **Secondary diagnostic (panel B).** The five archived H1/e020 encoders under the same caps. This is a direct SSL check that the hybrid study cannot stand in for.
- **Error anatomy.** For every missed weak reference, the replay records whether a candidate was never produced near it, was produced but scored below the cutoff, or was retained but assigned to another reference.
- **Boundaries.** Retrospective and descriptive only. No training, inference, simulation, checkpoint access, threshold adoption, holdout access, 3C-2 or Stage 4. Caps and per-draw cutoffs use development labels and are never deployable thresholds. 650 FP/frame is a matching point, not an acceptable microscope operating rate.

## 2. Matrix: 44 partitions, two separate panels

Four physical conditions × 525 frames, seven open development families, one dose. Composite weights: `defocus_p_B` 1/6, `defocus_m_C` 1/6, `astig_D` 1/3, `alpha105_E` 1/3. The sampling unit is the family. Every path and manifest digest is in [matrix.json](matrix.json).

| Panel | Arm | Seeds | Source snapshot (`reports/v3/…`) | Fit/epoch | Partitions | Candidates/frame |
|---|---|---|---|---|---:|---:|
| A | IMG | h0 | `stage_03a/verified_job63381268` | `IMG/e050` | 4 | 1545–1673 (h0 and h1) |
| A | IMG | h1 | `stage_03c/verified_job63426720` | `IMG_h1/e050` | 4 | |
| A | HYB-orig (same frame) | h0, h1 | `stage_03c/verified_job63426720` | `HYB-orig_h*/e050` | 8 | 1450–1535 |
| A | HYB-wf (trained wrong frame) | h0, h1 | `stage_03c/verified_job63426720` | `HYB-wf_h*/e050` | 8 | 1478–1538 |
| B | original DINO | shared | `stage_03a/verified_job63381268` | `H1/e020` | 4 | 2067–2070 |
| B | physical SSL | s0, s1 | `stage_03b/verified_job63389149/encoders/early_physical_s{0,1}_u500` | `H1/e020` | 8 | 2035–2040 |
| B | Poisson-only SSL | s0, s1 | `stage_03b/verified_job63389149/encoders/early_poisson_only_s{0,1}_u500` | `H1/e020` | 8 | 2033–2039 |

- **Pairing.** Panel A pairs head seeds (HYB_h0 − IMG_h0, HYB_h1 − IMG_h1). Panel B pairs SSL seeds with one common head seed: physical_s0 − original and physical_s1 − original, and physical_s0 − Poisson_s0 and physical_s1 − Poisson_s1. The original is shared. h0 is never paired with s0, and the two panels are never pooled.
- **Excluded.** HYB-rp (random patches) remains historical context outside the 44. The clean and nominal-counted conditions and the e020 hybrids are also excluded. No SSL-adapted hybrid exists.
- **Shared inputs** (1A snapshot `stage_01/verified_job63282574`): `evidence/original/<condition>/frames.parquet` and `evidence/references/<condition>.parquet`. Each condition uses its own references. They are never aligned across conditions by row: the reference counts are 253,839, 253,839, 254,663 and 253,700, and three conditions have view IDs that differ from defocus_p_B. Family resamples come from `reports/v2/physical_transfer/job_62941819/family_weights.npz`.

## 3. Inventory (checked 2026-12-18, login node, metadata only)

[inventory_r3.py](inventory_r3.py) → [inventory.json](inventory.json): **445/445 PASS**. Nothing is missing.

- **Manifests.** Full SHA-256 of each `SHA256SUMS`: 1A `bbaa7ee6…`, 3A `ad3e837a…`, 3B `a3d63baf…` (all equal the pins in `configs/pilot_v3.yaml`). 3C is `54f8595ae74b4be4edf4f3362ba4674e4bd81c82e12fa218852d4109b2d0757d`, the first full value on record; it matches the recorded prefix.
- **Partitions.** All 44 × 6 files are present and listed in their snapshot manifest. These are `candidates/<fit>/<epoch>/<cond>.parquet` and `partitions/<fit>/<epoch>/<cond>/{events,matches}.parquet, metrics.json, draws.npz, extras.json`. The 3B paths are covered by the parent 3B manifest. Small JSON files were re-hashed and equal the manifest. Footers show that candidate rows equal event rows and the audit count, with 525 frames, and that the reference count equals the 1A table for that condition. `draws.npz` holds 2,001 rows. The total is 40,779,828 events, at most 1,086,957 per partition, in 1.15 GB of inputs.
- **Shared inputs.** The four frame tables have identical logical order, families, angles and depths. Their `n_references` sum to each reference table. There are 7 families × 75 frames, at angles {1, 2, 4} mrad. `family_weights.npz` sha256 `9d742967…` equals the 1A provenance pin. It is shaped (2001, 7) with an all-ones point row and whole-family integer multiplicities (rows sum to 7, max 5, 1,991 draws omit a family). Family order equals the 1A `family_index` order.
- **Known answers.** The V3.6 descriptive table (7 arms × 7 columns, 52 `metrics.json`) is rebuilt at display precision. The proposal's exploratory bin totals are reproduced: hybrid ≥0.5 gives 172.8 TP and 659.4 FP per frame, hybrid ≥0.4 gives 193.7 and 852.1, and IMG ≥0.5 gives 188.0 and 874.7.
- **Not checked here (job steps).** Bulk-file re-hashing, candidate/event joins, rank sequences, `ref_px2` frame membership, matcher parity, strength percentiles.

## 4. Analysis (to be sealed unchanged in `freeze_r3/`)

### 4.1 Historical parity first (every partition; any failure stops that panel)

1. Join candidates to events one-to-one on (frame, rank). Require a complete 0…n−1 rank sequence per frame and descending float32 scores within each frame. `primary` must equal score ≥ 0.5 and form a prefix. Each `ref_px2 ≥ 0` must be a global row of this condition's reference table inside the same frame, with no reference used twice. −1 marks an FP, and row 0 is valid.
2. Rematch every frame from the stored refined coordinates with the unchanged V2 functions: `detection.ranked_matches` (greedy nearest-unmatched, 2 px) must reproduce `ref_px2` exactly, and `detection.match_centers` on the 0.5 prefix (maximum cardinality, minimum distance) must reproduce the `op_px2` rows of `matches.parquet` exactly.
3. Recompute from the stored events and multiplicities, at the point row and all 2,000 draws: op-0.5 recall, precision, FP/frame, weakest/strongest-group recall and frame-balanced weighted recall; ranked AP, IR-AP and final recall (through `metrics.RankedLevels`). Integer counts must match exactly, and floats within 1e-9 of `metrics.json` and `draws.npz`. The composites must then match the full-precision 3B and 3C decision inputs to 1e-9 and the V3.6 table at display precision.
4. Invariant: greedy TP at 0.5 ≤ op TP at 0.5 in every frame. The two matchers are never mixed in one contrast. Threshold and cap comparisons use the greedy ranked matches, which are prefix-consistent. The registered op-0.5 point is reported beside them as history.

### 4.2 Common false-positive caps

- **Caps.** 650 FP/frame primary. 100 and 850 descriptive. A point-row curve covers 0 FP/frame to the largest rate attained by every arm, in steps of 10.
- **Cutoff rule.** Applied per arm, seed, condition and draw. Pool events in descending score, one indivisible group per exact float32 score (ties across and within frames are never split, and within-frame rank order is kept). Retain the longest prefix whose cumulative FP count ≤ B × (frames in the draw), where the frames include every replicated frame, including frames without detections. An empty prefix is valid. FP-only groups count. The reported cutoff is the lowest retained score among groups with positive draw multiplicity. No interpolation, tie splitting, recall optimisation or calibration fit.
- **Computation.** Exact per-family cumulative counts over each family's own sorted events, mapped through score search. The cutoff comes from a binary search on the monotone pooled FP count (about 20 steps × 7 families per draw). No events × draws matrix is built.
- **Per cell.** Cutoff, retained count, achieved FP/frame, count precision and recall, frame-balanced weighted recall (`metrics.reference_weights`, eligible-frame rule unchanged), strongest-tenth (percentile ≤ 0.10) and weakest-quarter (> 0.75) count recall. The same quantities are given at the end of the list and at ranked 0.5. Empty denominators are reported as undefined with counts.
- **Rate-match tolerance (predefined).** By construction each arm's achieved rate is ≤ B. A contrast is rate-matched in a draw when the two achieved rates differ by at most τ_B = max(1.0, 0.002·B) FP/frame (1.0, 1.3 and 1.7 at caps 100, 650 and 850). Report the share of rate-matched draws. If the point row is not rate-matched, label the cell *tie-limited* and show the next attainable group for both arms.
- **Exhausted lists.** If an arm's full list stays below B in a draw, flag the cell *exhausted* and report end-of-list values. An exhausted point row gives no reading. At the point row, full lists hold 1,225–1,836 FP/frame per partition (from the saved final count recall), so exhaustion at 850 is not expected. It could still occur in a resampled draw and would be flagged.
- **Angles.** 1, 2 and 4 mrad keep the pooled cutoff. Each reports its achieved rate. The angle results are descriptive.

### 4.3 Every missed weak reference

Strength order is the within-frame descending A7 rank with ties broken by A7 ordinal. Percentile is (rank + 0.5)/n. All strengths are matched first, and only then are weak references counted (filtering to weak labels first would be wrong). The radius is an inclusive 2 px. For each weak reference r: s_found = score of its ranked match, and s_near = highest score of any candidate within 2 px in the complete list. At cutoff c, the first matching category applies:

| Order | Category | Rule |
|---|---|---|
| 1 | Found | s_found ≥ c |
| 2 | No nearby candidate | s_near does not exist |
| 3 | Below cutoff | s_near < c |
| 4 | Competing assignment | otherwise; every candidate within 2 px scoring above s_found (or all, if never found) must carry `ref_px2` ≥ 0 and ≠ r. Any exception fails the job |

- The categories are evaluated at cap 650 and at ranked 0.5 for all arms. The 4 mrad breakdown covers IMG and HYB-orig. Nearby queries use a `scipy.spatial.cKDTree` per frame.
- Checks: the four fractions sum to 1, and for each contrast Δrecall = −Σ Δ(miss fractions), in every reported cell.
- Three separate quantities are reported: geometric coverage (1 − no-nearby), complete-list matched recall and retained recall.
- Transitions are counted in both directions per seed pair and condition (found by A and missed by B, and the reverse), so that net change cannot hide churn. IMG's own error composition is reported, not only differences.
- Caveat: a nearby candidate can occur by chance in a crowded pattern. Missing coverage is specific to the saved decoder and does not prove the peak is physically invisible.

### 4.4 Intervals and contrasts

- Inside each draw, recompute counts, cutoffs, denominators and recalls with the same family multiplicities on both sides. Combine conditions with the composite weights first, then average paired seed differences.
- Report the point row, the 2.5th and 97.5th percentiles of the 2,000 draws, the number of valid draws, both seed effects and all seven single-family effects (indicator rows). Pooled AP is never rebuilt from family APs, and seeds are never counted as families.
- **Panel A, primary.** Weakest-quarter recall, HYB-orig − IMG at cap 650.
- **Panel A, beside it.** The same contrast at ranked 0.5, and the paired change from cap to 0.5. HYB-orig − HYB-wf (correct tokens beyond matched donor cues) at both points, plus HYB-wf − IMG as context.
- **Panel B.** Physical − original, Poisson − original and physical − Poisson under H1/e020 at the same caps. Each gives weighted and weak recall, precision, coverage and error composition. The registered 3B IR-AP decision stays at the top of the report.

## 5. Descriptive reading at 650 and stop

- Panel A paired weak-recall interval [L, U] against the −0.03 reference:
  - U < −0.03: a loss of that size persists at matched burden.
  - L > −0.03: the loss is bounded within 0.03 at this cap.
  - Otherwise it remains unresolved.
- Report the change from ranked 0.5 as the share of the gap that depends on the operating point. Report residual ties and saturation.
- No equivalence claim. The −0.03 guard remains attached only to the registered operating point, and no replay metric rescues or revises 3B or 3C-1.
- Then recommend exactly one action from [the alternatives](../../../../prompts/Bragg_Detection_Alternatives.md):
  - most of the gap shrinks with comparable coverage → keep IMG;
  - IMG ranks true peaks below false calls → one reranker;
  - IMG lacks nearby candidates at 4 mrad → the matched-probe input comparison;
  - competing assignments dominate → inspect decoding.
- Stop after that. Even an inconclusive diagnostic ends this sequence.

## 6. Tests (job preflight; tiny ones also run locally)

The nine fixtures of the [verification prompt](../../../../prompts/v3_stage03c_replay_verify_session_prompt.md) run before any data is read:

- the tie that cannot be split;
- an FP-only top group giving an empty prefix;
- equidistant references resolved by A7 ordinal;
- competing assignment with a weak neighbour;
- the inclusive 2 px edge;
- global row 0 and the −1 sentinel;
- repeated and absent families with an empty frame;
- an order-preserving score transform;
- no weak references.

Parity fixtures follow:

- rematch of one known 3A H1 frame and one 3C hybrid frame;
- a draw with an omitted and a repeated family;
- a single-family draw.

The independent checker (`python -I`, numpy/pandas/pyarrow/scipy, no production imports) does three things:

- recomputes the primary and panel B contrasts from source events and candidate scores;
- rematches a deterministic sample from coordinates across both panels and every angle, seed and condition;
- rebuilds one example of each observed category and one transition in each direction.

## 7. Implementation after approval (not started)

| Path | Change |
|---|---|
| `reports/v3/stage_03c/freeze_r3/` | `DESIGN.md`, `matrix.json`, `sources.json`, `build_freeze_r3.py`, `SHA256SUMS`, read-only. Records the differences from r2 and from the original 24-partition handoff (panel B added in V3.6). Written before any new outcome is seen, and never overwritten |
| `src/dinoexplora_pilot/v3/replay03c.py` | New CPU action: pins, inputs, parity, caps, categories, contrasts, report. No encoder import |
| `src/dinoexplora_pilot/v3/fixtures03c_replay.py` | Fixtures above |
| `src/dinoexplora_pilot/v3/__main__.py`, `report.py` | Add the `replay` action and replay figures (new functions only) |
| `configs/pilot_v3.yaml` | New `stage03c_replay` section (freeze r3 pin, snapshot pins, caps, τ_B, workers) |
| `notebooks/v3/DINOv3_V3_Intensity_Aware_SSL_Assessment.ipynb` | Section 6D in replay mode |
| `verification/v3_check_stage03c_replay.py`, `tests/test_v3_stage03c_replay.py` | Independent checker and unit tests |
| `slurm/v3_stage03c_replay.sbatch` | CPU launcher with root guards, receipts, identical-fingerprint resume and read-only seal |

Reused unchanged: `detection.ranked_matches`, `detection.match_centers`, `metrics.reference_weights`, `metrics.within_frame_rank`, `metrics.strength_strata`, `metrics.RankedLevels` (parity only), and the `stage02.load_base` pattern for the pinned family weights. Digests at `8579986` are in [sources.json](sources.json).

**Run root** `reports/v3/stage_03c_replay/job_<id>/` contains:

- records: `plan.json`, `stage.json`, `checks.csv`, `fixtures.csv`, `inputs.json` (every consumed file re-hashed against its manifest), `parity.csv`;
- results: `caps.parquet` (per partition, cap and draw: cutoff, achieved FP/frame, counts and recalls), `curves.csv`, `weak_refs.parquet` (per weak reference and partition: s_found, s_near and category at 650 and 0.5), `categories.csv`, `transitions.csv`, `contrasts.csv`, `contrast_draws.npz`, `family_effects.csv`;
- evidence: `figures/` (recall versus FP/frame, family effects, weak-miss bars), `REPORT.md` (reading PENDING), the executed notebook, `resources.json`, `independent_check/`, `SHA256SUMS`.

## 8. Cost and allocation

| Step | Estimate | Basis |
|---|---|---|
| Fixtures, pins, re-hash 1.2 GB, 1A inputs | 3–6 min | 3C inputs step; Lustre read |
| Parity + caps + categories, 44 partitions on 16 workers | 5–20 min | 1B rematch from Parquet: median 27.5 s/partition (job 63290017); upper bound uses 3C full scoring at 7.3 worker-min/partition (job 63426720), which also decoded heatmaps and ran about 10 matchers |
| Contrasts, family/seed effects, transitions, figures, report | 3–6 min | 2,000 draws × ~30 contrasts |
| Notebook (replay mode) | 3–5 min | 3C notebook and seal took about 4 min |
| Independent checker | 10–25 min | Recomputes caps from events for all 44 partitions; sampled coordinate rematch |
| **Total** | **25–60 min** | request a 2 h limit |

- **Memory.** About 1–1.5 GB per worker (≤ 1.09M events × ~16 columns, per-family cumulative arrays, KD-trees), plus about 4 GB for the parent: ≤ 28 GB peak. Request 64 GB. For comparison, 3C measured 10.8 GB in the main process and 1B a Slurm MaxRSS of 7.2 GB.
- **Storage.** About 0.2–0.5 GB in the job folder, and about the same again for the verified snapshot. All on `$SCRATCH`.
- **Allocation (proposed).** CPU node, account **`m5483`**, QoS `shared`, 32 logical CPUs (16 physical cores, 16 single-threaded workers), 64 GB, 2 h limit. `sacctmgr` (2026-12-18) shows a `m5483` association with `shared`, `debug`, `regular`, `interactive` and `holiday_cpu`. It is Iman's default account. Per [NERSC Queues and Charges](https://docs.nersc.gov/jobs/policy/), CPU `shared` allows up to half a node and 48 h, and charges only the fraction of node resources used, at charge factor 1. Expected charge is about 1/8 node × 0.5–1 h ≈ **0.06–0.13 CPU node-hours** (≤ 0.25 at the full limit). **No GPU is billed.** The remaining `m5483` CPU balance was not checked (Iris). The exact `--constraint=cpu` and `--mem` lines are confirmed against the docs when the launcher is written.
- **Needs Iman's explicit choice.** Since 2026-12-01 the project rule has been to submit every job on `m5483_g`. Using the CPU account `m5483` departs from that rule, so it is proposed here, not assumed. If Iman keeps `m5483_g`, the job runs as 1B did: GPU `shared`, one idle A100, 32 CPUs. That bills about 0.25 GPU node-hours per hour (≈ 0.13–0.25 for 0.5–1 h) for no computational benefit.
- **Not recommended.** The idle-GPU route above, unless the rule is kept. `holiday_cpu` (50% discount, Dec 17, 2026–Jan 4, 2027) is an option only if Iman chooses it. The account and QoS are never changed silently.

## 9. Stop conditions

| Trigger | Action |
|---|---|
| Fixture failure | Stop before reading data; readable failure report |
| A pin, manifest or file digest differs | Stop; report the identity; no substitute checkpoint, partition or seed |
| Parity fails in a partition | Stop that panel; do not interpret it; report the first causal mismatch |
| An unexplained weak miss, a category sum ≠ 1, or the recall identity fails | FAIL the job |
| Rate mismatch beyond τ_B, or an exhausted list | Not a failure: flag, show neighbouring points, give no reading for that cell |
| Interrupted run | Resume only with identical plan and source fingerprints |
| Any design change after r3 outcomes are seen | New version and PI decision |

## 10. What Iman decides

1. **Approve r3 as written.** The next session writes `freeze_r3/`, implements the replay, runs ruff, unit tests and fixtures locally, and hands over one CPU `sbatch` command.
2. **Approve with changes**, for example the caps, τ_B or the panel B scope.
   - With either approval, choose the account: CPU `m5483` `shared` (proposed) or the standing `m5483_g` with an idle GPU.
3. **Skip the replay.** Close the SSL question on the existing evidence and keep IMG, or choose one alternative from the detector-alternatives document without the replay's error evidence (the matched-probe comparison is the default there).
