# V3 Stage 2C — frozen Stage 3 readout design (freeze r2)

Written 2026-12-17 from verified evidence only, with no job and no new SSL. `V3-02C`: **PASS (r2)**.

r2 is the V3.3 revision of `freeze_r1/` (SHA256SUMS `d03991cd…`). It applies the amendment's scoped changes only.
Every r1 specification that the amendment does not supersede carries over unchanged, and the builder checks this
for every leaf of the JSON. r1 stays sealed and untouched. Stage 3A implements r2. Any further change needs
`freeze_r3/` and Iman's approval.

Files:

| File | Content |
|---|---|
| `readout_proposal.json` | the frozen r2 design (r1 plus the registered changes) |
| `change_log.json` | 31 changes: for each, the JSON path, the amendment section, the reason, and the r1 and r2 values |
| `anchor_check.csv` | the amendment's quoted anchors against the re-derived sealed evidence |
| `sources.json` | r1 seal, the five snapshot seals with file counts, r1's source digests, amendment and master-prompt digests |
| `build_freeze_r2.py` | the builder (`python -I`, numpy/pandas, CPU) |
| `build.log` | the builder's log |
| `SHA256SUMS` | the seal |

## What the builder verified (no hard-coded anchors)

- **r1 seal.** All 6 sealed files match `SHA256SUMS` (`d03991cd…`), and `readout_proposal.json` is `f1dee4d4…`.
- **Snapshots.** Each of the five verified snapshots r1 read matches the seal digest r1 recorded. Every file in each
  one matches its own `SHA256SUMS`:

  | Snapshot | Job | Files |
  |---|---|---:|
  | 1A | 63282574 | 923 |
  | 1B | 63290017 | 1,644 |
  | 2A | 63305208 | 247 |
  | 2B | 63313377 | 291 |
  | V2 Stage 2 | 62758370 | 98 |

- **Evidence table.** r1's evidence table, rebuilt in memory by r1's own sealed `design_evidence.py`, is byte-identical
  to the sealed `design_evidence.csv` (180 rows). r1's source digests are unchanged.
- **Amendment anchors.** All 10 checks agree, within the rounding the amendment uses (`anchor_check.csv`):

  | Anchor | Sealed value |
  |---|---|
  | Poisson cross-family retrieval, 4 mrad, block 2 | 0.9777 [0.9696, 0.9856], chance 1/7 |
  | H0 clean content margin, 4 mrad | +0.0012 [−0.0248, +0.0248] (2A); −0.0108 [−0.0418, +0.0116] (2B). Both intervals include 0. |
  | H0 maxima on the 16 training-defined offsets | 0.3586 [0.3196, 0.3962] |
  | Image FCN vs H0, AP at 20 epochs | 0.1285 vs 0.1093 |
  | Image FCN vs H0, AP at 2 mrad | 0.1177 vs 0.0943 |

## What changed from r1 (V3.3 amendment, Section 7)

| Area | r1 | r2 |
|---|---|---|
| Heads | H0, H1, H2, H3, H3m (+ IMG, H0-SA) | adds **H3c**: H3's network trained on the centre loss only. 77,188 total and 77,089 active parameters; its 99 unused output rows stay at their start. H3c, H3 and H3m have bitwise-equal starts. |
| Contrasts | H3 − H2 "isolates the trunk" | the full paired set listed below; H3 − H2 is a complete-design comparison, not a trunk effect |
| Targets | dense offsets and strength | adds the ±3 px bound, zero-set handling, the s_train rule and a collision audit (by angle, family, separation and strength quarter) |
| Losses | weights 1, no grid | weights 1 **locked**, plus a training-only gradient audit with a hold gate |
| Decoding | anchor + offset, float32 | adds two coordinate modes, a frozen no-clamp / no-second-NMS policy, and an audit of duplicates, close pairs and out-of-bounds/out-of-mask points |
| Selection | 10 candidates | 12 candidates, complexity order H0 < H1 < H2 < H3c < H3 < H3m, an explicit tie hierarchy, and a coverage flag |
| Strength | "established if" | a separate **H_I** record with its own gates and a status of PROVISIONAL, LIMITED or NOT_ESTABLISHED |
| Stage 3B / 3C | H0 + H* | five encoders; an H0 e020 diagnostic when H* is e020; H_I only through a separately approved comparison; 3C lock rules |
| Cost | 1.7–2.1 A100-h | 2.2–2.8 A100-h, 4 h request (r1's figure is kept for history) |

### Heads and paired contrasts

All contrasts use the same budget, frames, masks, references and 2,001 whole-family draws, and are reported for the
composite and each condition.

| Contrast | Coordinates | Reading |
|---|---|---|
| H3c − H0 | integer | new centre-only spatial architecture under the fixed recipe |
| H3 − H3c | integer anchors | auxiliary supervision, through the same decoder |
| H3 − H3c | decoded vs integer | also includes offset refinement, so it is not attributed to shared features alone |
| H3m − H3 | both | multi-layer inputs at fixed capacity and start |
| H1 − H0 | decoded vs integer | offset refinement only |
| H2 − H1 | decoded | strength availability only; the detection difference is exactly 0 (checked) |
| H3 − H2, H3m − H2 | decoded | complete readout design (trunk, sharing and capacity all differ) |
| H3 − IMG | both | token input vs measurement input; a diagnostic, not a parameter-matched test |
| H0-SA − H0 | integer, clean | grid-phase sensitivity on the common support |

### Decoding policy (frozen before inference)

- **Decoder.** Unchanged: local maxima, 3 px NMS, threshold 0.5 on the centre map. Offsets and strength are read at
  the integer anchor.
- **Stored coordinates.** Refined row/col = anchor + offset, stored as float32 beside the int16 anchor and matched as
  stored.
- **Two modes.**
  - *Anchor* mode uses every head's integer anchors. The content gate G2 uses it for all heads.
  - *Decoded* mode uses refined coordinates for H1, H2, H3, H3m and IMG, and the anchors for H0 and H3c. Selection
    uses it.
- **No repairs.** There is no clamping, no second NMS and no deduplication. Problems go to
  `offset_collision_audit.csv`, with denominators and TP/FP consequences:
  - exact float32 duplicates;
  - new pairs closer than 3 px;
  - refined points out of bounds or out of the mask.
- **Content controls.** Refined content controls (the donor's own offsets; per-cell mean centre and offset maps) are
  reported, not gated.

### Gradient audit and hold gate (training only)

- **What is audited.** H3, H3m and IMG, with H3c as the centre-only reference.
  - Gradients come from `torch.autograd.grad` of each unweighted component loss.
  - Parameters: the seven dilated body convolutions, with the projections reported separately.
- **When.** After 0, 25, 125, 500, 1,000 and 1,250 updates.
- **Batches.** Two fixed 32-frame training batches, from a keyed permutation.
- **Recorded.** Norms, weighted norms, ratios to the centre gradient, dot products and cosines. The audit writes no
  optimizer state, gradients, RNG state, batch order or checkpoints; a preflight fixture on the GPU checks this
  bitwise.
- **Flags.** A nonfinite value is a validity failure.
  - *High:* the ratio is above 10 at every milestone from 125 updates on.
  - *Low:* the ratio is below 0.1 there, and the task's audit loss at 1,250 updates is still ≥ 0.9 × its start value.
  - A negative cosine alone raises no flag.
- **Hold.** A high or low flag on H3, H3m or IMG makes the job **hold after the fits**, before any development
  quantity is computed. Iman then chooses one of two paths:
  - approve one proposed training-only correction, which becomes a new sealed revision and a new job; or
  - approve finishing the equal-weight run. The approval text is recorded and the sealed fits are reused.
- **Development loss.** Computed after the gate from the saved per-epoch states; it never stops training or selects.

### Selection (12 candidates; IMG and H0-SA not selectable)

- **Gates.**
  - G1 validity: fixtures, H0 parity, branch and start identities, H3c's unused rows unchanged, a frozen encoder,
    finite values, verified evidence.
  - G2 content: clean, all angles, integer anchors. The IR-AP margin over max(wrong frame, mean map) must have its
    interval above 0, with ≥ 4/7 families positive.
  - G3 AP non-inferiority: composite AP − H0 e050, lower bound above −0.010.
  - G4 localization: composite median error ≤ H0 e050's. A candidate whose median error improves while its op_px2
    coverage falls is flagged "median improved with lost coverage".
- **H\* (the detector).**
  1. The highest composite IR-AP (decoded) wins.
  2. The tie set holds the candidates whose paired difference from the top has an interval that includes 0.
  3. Within it, b = the best weighted recall at precision 0.25; candidates within 0.005 of b remain. An unattainable
     value counts as −∞.
  4. The lower complexity wins, then the shorter budget.

  H1 beats H2 in a detection tie. If nothing passes, H0 e050 stays as the fallback.
- **H_I (strength).** Considered only among H2, H3 and H3m at 20 and 50 epochs that pass G1–G4.
  - S1: matched log-MAE improves on the constant s_train predictor, with the paired interval above 0.
  - S2: weighted Spearman, recomputed in each draw, has its interval above 0.
  - S3: the composite of (median TP − median FP predicted strength) is above 0.
  - The same ranking hierarchy picks among the passing heads.
  - Status: PROVISIONAL if one is selected; LIMITED if detector-eligible heads all fail S1–S3; NOT_ESTABLISHED if no
    strength head passes the detector gates.
  - A_int (paper_inspired_v1, and the 2 px variant) is reported only for heads that predict strength.
- **Mechanism endpoints.** Reported, never selected on: the 4 mrad margin and its paired improvement over H0,
  grid-offset histograms, top-16 concentration, the boundary share, the H0-SA response, and the strength-quartile
  recalls. If H\* improves the composite but not 4 mrad, the mechanism stays unresolved.

### Outputs and cost

- **Outputs.** All of r1's outputs, plus `task_gradient_audit.csv`, `offset_collision_audit.csv` and
  `imbalance_gate.json`. `head_selection.json` keeps H\* and H_I as separate records.
- **Cost.** One user job on one A100 40 GB with 32 CPUs, about 2.2–2.8 h (4 h requested, shared QOS):

  | Step | Time |
  |---|---|
  | Inputs | 10–12 min |
  | Seven fits with audits | 40–50 min |
  | Development loss | 4–6 min |
  | Predictions | ~5 min |
  | 72 full partitions | 30–40 min |
  | About 90 light tasks | 8–10 min |
  | Summary, notebook and checker | 25–30 min |

  Evidence is about 2.5–3.5 GB. Registered resumable receipts let a timeout resume the same plan without changing
  the matrix.

## Interpretation and caveats

- The readout is a leading hypothesis, not an established exclusive bottleneck. Frame retrieval does not prove that
  exact centres or strengths are accessible.
- A negative H3 result, or a successful new head, says nothing by itself about SSL quality.
- H3 compresses 384 → 32 channels and interpolates, so it can lose sub-token information. More pixels add no
  physical information, and shared convolutions do not guarantee equivariance.
- The 12 candidates use the 7 open development families that also drove diagnosis and design, so the winner's
  score is optimistic until Stage 5. Strength gates passed on development are provisional.
- I_ref is a potential-derived peak height, not calibrated intensity, and there is one dose.
- No hyperparameter search, so H3/H3m may overfit. IMG is image-only, so it is not a frozen-embedding probe.
