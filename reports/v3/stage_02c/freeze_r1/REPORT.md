# V3 Stage 2C — frozen Stage 3 readout design (freeze r1)

Written 2026-12-17 from verified evidence only; no job and no new SSL. `V3-02C`: **PASS**. Iman reviews this freeze
before Stage 3A is implemented; a change becomes `freeze_r2/`, and r1 stays as sealed.

Files: `readout_proposal.json` (the frozen design), `design_evidence.csv` (180 cited quantities, each with its source
file and digest), `design_sources.json` (digests of the 14 files read and of each snapshot's `SHA256SUMS`),
`design_evidence.py` (`python -I`, numpy/pandas; checks every file against its seal and every evidence ID the
proposal cites), `SHA256SUMS`.

## What the evidence says

- **Nothing to repair.** The decoder, NMS and matcher are not limiting: the raster oracle reaches AP 1.
- **The readout is the limit at 4 mrad.**
  - H0's content margin (IR-AP, head − max(wrong frame, mean map), clean): +0.345 at 1 mrad, +0.131 at 2 mrad,
    +0.001 [−0.025, +0.025] at 4 mrad (2A; 2B: −0.011).
  - The same block-2 tokens are frame-specific at 4 mrad: Poisson cross-family retrieval 0.978 against chance 0.143.
- **H0's maxima are tied to the token grid.** 36% of primary candidates sit on 16 training-defined offsets (uniform
  6.2%). At 4 mrad an 8 px input shift leaves 37% of maxima in place and moves only 28% with the content.
- **Earlier spatial readouts overfit under the V1 protocol.**

  | Readout | Parameters | Development loss | Result |
  |---|---:|---|---|
  | `spatial_early` (3 × 3 token context) | 201k | 1.52 (e5) → 1.70 (e50) | IR-AP 0.166 vs H0's 0.221 at e50 |
  | Token decoders (block 11; blocks 2/5/8/11) | 442k / 656k | 1.47 / 1.48 → 2.03 / 2.21 (e20) | AP 0.024 / 0.032 |

- **The small image FCN works.** It has 56k parameters and 67 px of receptive field at full resolution. Its
  development loss only drifted, 1.50 → 1.58. It beat H0 on AP: 0.129 vs 0.109 at 20 epochs, and 0.118 vs 0.094 at
  2 mrad. It shows no grid tying: 0.070 of its candidates sit on V1's top-16 offsets, against a uniform share of 0.0625.
- **Offsets will not raise AP@2px much.** References 2–3 px from a candidate are at chance (0.308 own vs 0.333
  wrong-frame share).

## Frozen Stage 3A design (original encoder only)

All heads: 1,575 clean training frames. Training uses V1's protocol unchanged: AdamW at constant lr 1e-3, no weight
decay, batch 64, the same keyed batch order. Each head is read at 20 and 50 epochs, with no tuning or early stopping.
Evaluation: 525 development frames × 6 conditions, the Stage 1 metrics and 2,001 family draws. The decoder, NMS
(3 px), matcher, 0.5 threshold and preprocessing are unchanged.

| Head | Change from the previous head | Parameters | Role |
|---|---|---:|---|
| H0 | historical block-2 affine pixel-shuffle head (must reproduce the head-study fits bitwise) | 98,560 | baseline, candidate |
| H1 | + separate offset branch (Δrow, Δcol ≤ 3 px); centre map identical to H0 | 295,680 | candidate |
| H2 | + separate dense strength map (softplus, log1p(I / s_train)) with a background term | 394,240 | candidate |
| H3 | trunk: block-2 tokens → 4 × (1 × 1, 384 → 8) → bilinear ×16 → V2's image-FCN body → 4 outputs | 77,188 | candidate |
| H3m | H3 with blocks 2/5/8/11 instead of block 2 four times; identical start and size | 77,188 | candidate |
| IMG | V2's image-FCN body on the model input, same 4 outputs and losses | 56,516 | control, not selectable |
| H0-SA | H0 e050 averaged over 0/8 px row and column input shifts, clean, common support | 0 | diagnostic, not selectable |

- **Targets.**
  - Centre: the unchanged V1 Gaussian (σ 1 px, 3σ support) with V1's `pos_weight`.
  - Offsets and strength are dense on every pixel within 3 px of a reference. Each pixel takes its nearest
    reference; exact ties go to the lower index.
  - Strength is 0 on the eligible background.
  - s_train is the median training I_ref.
- **Losses.** L = BCE_centre + L_off + L_I + L_I,bg, all weights 1. The offset and strength terms are SmoothL1
  (β = 1), each averaged over its own pixel set. Every component and each branch's gradient norm is logged per
  update.
- **Coordinates.** Candidates keep their integer anchor plus float32 row/col.

## Selection rule (frozen)

The candidates are (H0, H1, H2, H3, H3m) × (20, 50 epochs), 10 in all. Each must pass four gates:

1. **Validity:** fixtures, H0 parity, the identities, an unchanged encoder.
2. **Content:** clean IR-AP margin over max(wrong frame, mean map), interval above 0 and ≥ 4/7 families positive.
3. **AP non-inferiority:** composite AP vs H0 e050, lower bound above −0.010.
4. **Localization:** composite median matched error ≤ H0 e050's.

Among passing candidates the highest composite IR-AP wins. Candidates whose paired IR-AP difference from the top
includes 0 are ties. Ties go to the higher weighted recall at precision 0.25. If that differs by less than 0.005, the
simpler head wins, then the shorter budget. If nothing passes, H0 e050 stays.

Strength results, the 4 mrad margin and FP/frame are reported but not used for selection.

**Strength endpoint** (H2, H3, H3m). It is *established* only if all three hold:

- matched log-MAE beats the constant s_train predictor, with the interval above 0;
- matched Spearman is above 0;
- median FP strength is below median TP strength.

Otherwise it is *limited* and stays exploratory.

**Stage 3B** (after 3A is verified). H0 and H* are refitted identically on the five Stage 1A encoders and compared
with the Stage 1 locked hierarchy (+0.010 IR-AP planning delta), reading the sealed 3A selection.

**Estimate for the 3A job:** ≈ 1.7–2.1 h on one A100 40 GB (3 h limit), ≈ 1.3–1.6 GB of evidence.

## Changes from the Stage 2B proposal

1. **H3 trunk.** 2B proposed a small upsampling decoder. H3 instead uses the image-FCN body on interpolated tokens,
   because the token decoders and token-context heads overfit and the FCN body did not.
2. **Selection.** 2B proposed selecting on the 4 mrad margin. The rule above follows master prompt 7.3 on composite
   IR-AP. One angle stratum could favour a head that is worse overall, so the 4 mrad margin is reported instead.
3. **Encoders.** 3A uses the original encoder only; the SSL encoders enter in 3B.
4. **Shift averaging.** It runs inside the 3A job as H0-SA.
5. **Outputs.** H1 and H2 are added (master prompt 7.1).

## Caveats

- One set of 7 development families serves diagnosis, design and selection, with 10 candidates. The selected score
  is optimistic until Stage 5.
- There is no hyperparameter search, so H3/H3m may still overfit.
- I_ref is a potential-derived peak height, and there is one dose.
- IMG is image-only, so it is not a frozen-embedding probe.
