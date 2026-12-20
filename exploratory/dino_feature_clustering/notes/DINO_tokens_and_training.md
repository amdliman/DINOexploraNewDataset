# DINOv3 tokens: what they are, how they were trained, and what is frozen where

Notes from the working session on `DINOexploraNewDataset` and the feature study in this folder. The model throughout
is DINOv3 ViT-S/16: 12 transformer blocks, 384 values per token, 16 × 16 pixel patches.

## 1. The tokens

For one 256 × 256 frame the model works with 261 tokens of 384 values each.

| Token | Count | What it is | Used for |
|---|---:|---|---|
| Patch token | 256 | One per 16 × 16 pixel patch, a 16 × 16 grid | Local content. Read by the detection head and by most of the analysis here. |
| CLS token | 1 | A learned vector placed in front of the patch tokens | One summary of the whole frame. |
| Register tokens (the repo calls them storage tokens) | 4 | Learned vectors next to the CLS token | Scratch space for global information. Dropped at the output. |
| Mask token | 1 | A learned vector, all zeros in this checkpoint | Replaces hidden patches during self-supervised training only. |

How they flow through the model:

1. The patch embedding, a 16 × 16 convolution, turns each patch of pixels into one patch token.
2. The CLS and register tokens are placed in front: 1 + 4 + 256 = 261 tokens.
3. All 261 pass through the 12 blocks. In each block every token attends to every other.
4. The output is `[B, 261, 384]`. With the CLS and register tokens removed and the rest reshaped, it is the
   `[B, 384, 16, 16]` grid that the head reads.

Position is not a token. DINOv3 uses rotary position encoding inside the attention of every block.

## 2. How the original DINOv3 trained them

Training used no labels. A student network learns to match a teacher network on different views of the same image.

- **Student and teacher.** The student is trained by gradient descent. The teacher is a moving average of the student.
- **Views.** Each image gives two large crops and several small ones. The teacher sees the large crops only.
- **Data.** About 1.7 billion unlabeled natural images (the `lvd1689m` in the checkpoint name).

| Token | Trained by | What that teaches it |
|---|---|---|
| CLS | DINO loss: the student's CLS output for one view must match the teacher's for another view | A summary of the image that does not depend on the crop |
| CLS | KoLeo term: pushes the CLS vectors of different images apart | Images spread out in feature space |
| Patch tokens | iBOT loss: some patches are hidden from the student, which must predict the teacher's patch tokens there | Local content, read from the surrounding context |
| Patch tokens | Gram anchoring (new in DINOv3): similarities between patch tokens are kept close to an earlier checkpoint | Patch features that do not degrade during long training |
| Mask token | iBOT loss, as the placeholder for a hidden patch | A learned "unknown patch" |
| Register tokens | No loss of their own | A place for global information |

Two notes:

- The repo's `src/dinoexplora_pilot/ssl.py` confirms the list of losses: it describes DINOv3's objective as DINO,
  iBOT, KoLeo and Gram terms.
- The small ViT-S/16 was, as far as I recall from the DINOv3 paper, distilled from a much larger model trained with
  those losses. This was not rechecked during the session.

**Consequence for diffraction.** Both main losses reward being unchanged under cropping and augmentation, and
predicting content from context. Neither rewards knowing where a small bright spot sits inside a 16-pixel patch.

## 3. What is frozen and what is trained, in each setting

| Part of the model | Repo: SSL fine-tuning | Repo: detection head training | Feature study in this folder |
|---|---|---|---|
| Patch embedding | Frozen | Frozen | Frozen |
| CLS and register tokens | Trained | Frozen | Frozen |
| Mask token | Frozen | Frozen | Frozen |
| Blocks 0–10, original weights | Frozen | Frozen | Frozen |
| Blocks 0–10, LoRA on Q and V (rank 32) | Trained | Frozen | Not present |
| LayerNorms | Trained | Frozen | Frozen |
| Block 11 | Trained in full | Frozen | Frozen |
| Detection head | Not present | Trained | Not present |

- **Repo, SSL fine-tuning** (`lora.py`, `ssl.py`): about 2.3 million backbone values are trained and 19.8 million
  are frozen. The detection labels play no part.
- **Repo, head training** (`probe.py`, `v3/readout.py`): the whole encoder is frozen and only the head learns, so
  the Bragg labels never reach the encoder.
- **Feature study here**: the pretrained encoder exactly as downloaded. The only fitted things sit outside the
  model: PCA, k-means, UMAP, and linear regressions.

Patch tokens are outputs, not weights. What can be frozen is the patch embedding that creates them and the blocks
that transform them.

## 4. The repo's detection head

The head used in the repo's final comparison, H1 (`BranchHead` in `v3/readout.py`), reads block-2 patch tokens.

```
block-2 tokens [B, 384, 16, 16]
   ├── centre branch: 1×1 conv 384 → 256, pixel_shuffle(16)          → [B, 1, 256, 256]  centre logit per pixel
   └── offset branch: 1×1 conv 384 → 512, pixel_shuffle(16), 3·tanh  → [B, 2, 256, 256]  (row, col) shift, ±3 px
```

- 295,680 parameters, no hidden layers, no non-linearity between token and prediction.
- Each token is decoded alone: a 1 × 1 convolution cannot use neighbouring tokens.
- Loss: positive-weighted binary cross-entropy on the centre map plus SmoothL1 on the offsets.

## 5. What the feature study found about the tokens

Pretrained encoder, 34 crystals, 2,500 clean frames, scored on crystals held out of every fit.

- **Patch tokens mostly encode brightness and position.** With 12 clusters of block-2 tokens, membership explains 79%
  of patch intensity and 53% of distance from the pattern centre, and 12% of the number of labelled Bragg centres.
- **Counting Bragg centres is a position effect.** Patch position alone predicts the number of strong centres in a
  patch with R² 0.51; block-2 tokens give 0.50, and add 0.03 on top of position.
- **Where a centre sits inside its patch is readable only from early blocks.** R² for the row and column offset:
  0.26 and 0.22 from block 2, 0.24 and 0.12 from block 5, 0.07 and 0.07 from block 8, about zero from block 11.
- **Whole frames are organized by convergence angle and thickness.** Angle 97% accuracy and thickness R² 0.91 from the
  mean block-2 token.
- **The CLS token keeps similar frames together best.** In the full feature space it keeps 71% of a frame's nearest
  frames by pixel distance; fused blocks plus CLS keep 73 to 75%.
- **In block 2, five of the 384 features carry about 90% of the variance.** Standardizing before PCA or before
  computing distances changes results substantially.

## 6. Would fine-tuning the encoder, patch embedding included, help?

Probably yes for locating Bragg spots, on one condition. This is a judgment; nothing here tested it.

- **For:** the spot-position signal is weak and sits at the start of the model, which is what fine-tuning the patch
  embedding and the first blocks would change. The repo found the pretrained patch embedding only slightly better
  than a random one for this task (0.111 against 0.092), and a small CNN on the raw image beats every DINO head
  (0.33 against 0.22).
- **Condition:** the training signal must reward position. The repo's self-supervised loss rewards invariance and
  moved the detection score by at most 0.003. A supervised signal (the detection loss, or physical quantities such
  as disk coverage and centre position) would have to reach the encoder.
- **Not fixed by it:** the 16-pixel patch, with spots about 8 pixels apart. A smaller stride or a larger input
  addresses that, and should be done together with fine-tuning.
- **Risks:** over-fitting on few crystals, and damaging the frame-level features that work now. A low learning rate
  on the encoder, or unfreezing only the patch embedding and blocks 0 to 2, limits both.
- **A small test:** unfreeze the patch embedding and blocks 0 to 2, train them with a linear read-out on the position
  and disk targets using 24 crystals, and score the 10 held-out crystals against the frozen baseline.

## Sources

- Repo code: `src/dinoexplora_pilot/lora.py`, `ssl.py`, `views.py`, `probe.py`, `v2/features.py`, `v2/patch.py`,
  `v3/readout.py`; trainable-parameter table in `STAGE_STATUS.md` (Stage 5).
- Repo results quoted in section 6: `V3_STAGE_STATUS.md` (Stage 3C-M) and
  `prompts/V3_6_DINO_Decision_and_Bragg_Detection_Plan.md`.
- Feature-study numbers: `outputs/analysis/metrics.json`, `metrics_readouts.json`, `metrics_neighbours.json`.
- Section 2 is from general knowledge of the DINOv3 method, cross-checked against the repo's `ssl.py` where noted.
