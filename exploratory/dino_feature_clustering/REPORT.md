# DINO patch-token features against diffraction content

**Exploratory analysis for Iman's review. It is outside the registered V3 protocol.** It trains no encoder and no
detection head, uses no registered endpoint, and does not change any V3 decision. It was run off Perlmutter on a
separately obtained copy of archive files, with the public pretrained encoder only.

## Question

The detection head reads a `[B, 384, 16, 16]` grid of block-2 patch tokens. If those tokens are reduced to a few
dimensions and clustered, do the clusters correspond to what is physically in the frame: the direct beam, the
Bragg disks, the crystal, the convergence angle, the thickness?

## Findings

1. **Patch clusters follow brightness and position, not Bragg centers.** With 12 clusters, membership explains
   79% of the variance in patch intensity and
   53% in distance from the pattern center, but
   12% in the number of labeled centers. Clusters made from
   patch position alone reach 16% on centers.
2. **Position explains most of what a token predicts about how many centers its patch holds.** For the strongest
   10% of centers per frame, a linear read-out scores R² 0.51 from
   patch position alone, 0.50 from block-2 tokens and
   0.54 from both. Across 5 crystal splits the tokens add
   0.032 [0.004, 0.046] to position. For all labeled centers the three figures are
   0.25, 0.27 and 0.29.
3. **Block-2 tokens carry part of a center's position inside its patch, and deeper blocks lose it.** For a single
   strong center the row and column offsets are read out with R² 0.26 and
   0.22 from block 2, 0.24 and
   0.12 from block 5, 0.07 and
   0.07 from block 8, and -0.03 and
   0.02 from block 11. Position alone gives -0.06 and
   0.06, and the patch's raw pixels 0.10 and
   0.02.
4. **Frame-level features follow convergence angle and thickness.** From the mean block-2 token, held-out angle
   accuracy is 0.97 and thickness R² is 0.91; pooled
   raw pixels give 0.90 and 0.37.
5. **Crystal identity carries across convergence angles only weakly.** With the mean block-2 token the nearest
   frame is the same crystal 77% of the time, but among frames at another
   angle only 3% (chance 3%). The CLS token reaches
   22%. In the full standardized feature space the best set reaches
   34%, against 22% from the frames' own pixels; after PCA to 20
   dimensions the best is 24%.
6. **Similar frames sit together in feature space, each reduction loses part of that, and combining blocks helps
   a little only before the reduction.** The standardized CLS token keeps 71% of a frame's
   pixel neighbors in 384 dimensions, 66% after PCA to 20 and
   57% after UMAP to two. Standardizing matters for early blocks
   (block 2 after PCA: 36% to 54%). In the full space the best
   combination (block 2 + CLS) keeps 75% against 71% for the best
   single set; after PCA to 20 dimensions the two are level (65% and 66%).
7. **A reduction aligned with the physics explains every physical quantity better than PCA of block 2, on held-out
   crystals.** With 12 clusters, thickness goes from 5% to
   60%, the scattered fraction from 2% to
   50%, disk overlap from 35% to
   56% and radius from 54% to
   77%. Standardizing and combining four blocks, with no supervision, already takes
   thickness to 49%. Radius, center counts and kinematic intensity are still explained
   better by patch position alone.
8. **For Bragg position the best blocks are 2 + 3 + 4; the last block is best for the physics.** Over all twelve
   blocks, position inside the patch is read best from block 3 alone (0.25) and
   slightly better from 2 + 3 + 4 together (0.27); it is nearly gone by block 6 and
   is 0.04 at block 11. Bragg content and scattering are best from all twelve blocks
   (0.61 and 0.76). The earlier sections
   use blocks 2, 5, 8 and 11, chosen before this search; blocks 2 + 5 + 8 score
   0.24 on Bragg position.
9. **The best blocks for the center do not change with the condition; the condition decides how well it is read.**
   Scored separately by convergence angle, thickness, scattering regime and disk overlap, blocks 2 + 3 + 4 are best
   or within 0.023 of the best set in all 22 bins. Their read-out falls from 0.44 on near-kinematic
   frames to 0.08 on dynamical frames, and from 0.34 without disk overlap to 0.09 with it. The
   lowest error is 4.6 px against 6.2
   px for a constant guess.
10. **No 2-D map shows where a Bragg center sits; frame maps can be trusted, patch maps only coarsely.** For
   patches with one strong center, the 15 nearest patches predict the center offset with R²
   0.20 in the full features of blocks 2 + 3 + 4 and 0.12 in those of
   blocks 2 + 5 + 8 + 11. After UMAP to two dimensions the best map gives 0.05 and the maps
   of blocks 2 + 5 + 8 + 11 give -0.08, the level of no information (-0.07). Patch maps
   keep 4% to 8% of a point's feature-space neighbors and two seeds share
   9% to 26% of them; frame maps keep 62% to 73% and seeds share
   77% to 83%.
11. **The frame maps follow crystal structure only weakly.** A frame's nearest frame of another crystal at the same
   convergence angle has the same crystal system in 0.20 to 0.29 of cases across the 20 frame maps,
   against 0.14 with the structure labels shuffled among crystals (95th percentile
   0.22); only the final CLS token is clearly above
   (0.29). It has the same lattice in 0.16 to 0.20 of cases against
   0.06 (95th percentile 0.12), and three pairs of crystals give
   59% to 76% of those matches.

## Points for review

- **Reserved data.** The split registry is on Perlmutter and was not consulted. This analysis read frames and
  potential-derived labels for 34 archive crystals. 1 of them
  (`0637dad1`) is in the
  V1 held-out list of `reports/stage_03/generate_pilot.json`, and 4 in total are named somewhere in
  the repository's tracked text. The other 30 are not named there, which does not show
  that they are unreserved. The full list is in the appendix so it can be checked against the registry.
- **Encoder identity.** The encoder is the `timm` port of the pretrained ViT-S/16
  (`vit_small_patch16_dinov3.lvd1689m`), not the project checkpoint, and it was not compared with it.
  The physical-SSL and Poisson-only encoders were not available, so nothing here compares adaptations.
- **Convergence angle.** The files do not store it. It was assigned as 1, 2 or 4 mrad from the probe size.

## Changes since the first version

- **Findings 2 and 3 are replaced.** The first version said that tokens recover the strong-center count with R²
  0.50 against 0.18 from
  position alone, and a center's position inside its patch with R² 0.07 and
  0.17. Those came from nearest neighbors on unstandardized features with a
  15-neighbor position control. With a linear read-out and one indicator per position, position alone scores
  0.51 on the count, and block 2 scores 0.26 and
  0.22 on the offsets.
- **Finding 5 is reworded and findings 6, 7 and 8 are new**, from a study of frame neighbors with standardized
  features, a study of thirteen physical quantities, and a search over all twelve transformer blocks.
- **Findings 9 and 10 are new**, added after the second version: the center and intensity read-outs scored
  separately by convergence angle, thickness, scattering regime and disk overlap, and UMAP maps for the block sets
  that read the center best, with three seeds and two distances.
- **Finding 11 is new**, with the crystal structures in the appendix: the catalog structure of each crystal became
  available after the third version, and the frame maps were compared with it.
- **The first-version nearest-neighbor tables are kept** and marked as scale-dependent.

## Data

| Item | Value |
|---|---|
| Source | Archive files `unrotated_h5_000001-000100.zip` (100 files) |
| Frames | 2,500 of 256 × 256: 34 crystals, three convergence angles, 25 thicknesses (20 to 500 Å) |
| Frames per angle | 1 mrad: 825, 2 mrad: 825, 4 mrad: 850 |
| Labels | Rule A7 from this repository's `a7.py`, applied unchanged to each `dataPots` plane |
| Labeled centers | 1,179,961; per frame median 450, range 170 to 1022 |
| Patches holding a center | 85% of 640,000 |

One crystal has a single file in this archive; its other two are in the next archive.

## Method

- **Preprocessing:** the repository's rule (`views.preprocess`): fixed log window, three identical channels, ImageNet
  normalization. Clean frames, no counting noise.
- **Features:** patch tokens of blocks 2, 5, 8 and 11 after the final LayerNorm, CLS and register tokens removed.
  The main analysis uses block 2.
- **Split:** 10 crystals are held out. PCA and k-means are fitted on the other
  24 and applied unchanged to all. Scores are for the held-out crystals unless stated.
- **Reduction and clustering:** PCA to 50 dimensions for patches (99.2%
  of the variance) and 20 for frames, then k-means. UMAP is used for the pictures only.
- **Read-outs:** 15 nearest neighbors in the full feature space, from 60,000 tokens of
  fit crystals to 20,000 tokens of held-out crystals.
- **Controls:** the same pipeline on the 256 raw pixels of each patch, and on the patch position (row, column) alone.
- **Scores:** R² and η² are the share of variance recovered (η² from cluster membership alone). AMI is 0 for
  chance agreement and 1 for identical partitions. Balanced accuracy is 0.5 at chance.

## Results

### What the patch clusters look like

Each patch is painted with the cluster of its token (k = 12; cluster 0 is the brightest group). The same crystal
at 260 Å is shown at 1, 2 and 4 mrad. The cyan dots in the first panel are the labeled centers.

![Cluster overlay, 1 mrad](figures/overlay_1mrad.png)
![Cluster overlay, 2 mrad](figures/overlay_2mrad.png)
![Cluster overlay, 4 mrad](figures/overlay_4mrad.png)

The clusters form the direct beam, then rings and outer sectors. As the angle grows and the frame brightens, the
brighter clusters spread outward.

### What the patch clusters follow (k = 12, held-out crystals)

| Features | Intensity (η²) | Radius (η²) | Number of centers (η²) | Angle (AMI) | Same cluster as most common at that position |
| :--- | ---: | ---: | ---: | ---: | ---: |
| DINO block 2 | 0.791 | 0.532 | 0.117 | 0.065 | 0.601 |
| raw pixels | 0.976 | 0.362 | 0.079 | 0.163 | 0.360 |
| position only | 0.345 | 0.659 | 0.162 | -0.000 | 1.000 |

Token clusters are more tied to position than raw-pixel clusters: 60%
of held-out tokens fall in the cluster most common at their position, against
36% for raw pixels.

| Colored by cluster | Colored by distance from center |
|---|---|
| ![](figures/patches_cluster.png) | ![](figures/patches_radius.png) |

| Colored by patch intensity | Colored by number of labeled centers |
|---|---|
| ![](figures/patches_intensity.png) | ![](figures/patches_centres.png) |

UMAP of 40,000 patch tokens drawn at random. Intensity and radius vary smoothly across the map; the
number of labeled centers does not.

### What one token predicts (linear read-out)

Ridge regression on standardized features, from 200,000 tokens of fit crystals to
100,000 tokens of held-out crystals, over 5 crystal splits. Entries are R², mean
with the range over splits in brackets. "Position only" is one indicator per patch position, which is the mean of
each position. Strong centers are the strongest 10% of each frame's centers by the
rule's strength `I_G`. The offset columns use patches that hold exactly one strong center (6,428 to
9,601 test tokens per split).

| Features | All centers, count | Strong centers, count | Row offset in patch | Column offset in patch |
| :--- | ---: | ---: | ---: | ---: |
| position only | 0.252 [0.208, 0.299] | 0.509 [0.458, 0.589] | -0.058 [-0.227, 0.075] | 0.059 [-0.140, 0.257] |
| DINO block 2 | 0.272 [0.224, 0.314] | 0.496 [0.447, 0.531] | 0.258 [0.224, 0.304] | 0.217 [0.138, 0.290] |
| DINO block 5 | 0.297 [0.253, 0.343] | 0.504 [0.472, 0.538] | 0.242 [0.222, 0.271] | 0.119 [0.009, 0.208] |
| DINO block 8 | 0.309 [0.259, 0.346] | 0.510 [0.472, 0.540] | 0.074 [0.028, 0.116] | 0.074 [-0.046, 0.205] |
| DINO block 11 | 0.330 [0.276, 0.377] | 0.512 [0.479, 0.537] | -0.027 [-0.076, 0.021] | 0.024 [-0.129, 0.174] |
| DINO blocks 2 + 5 | 0.300 [0.237, 0.350] | 0.527 [0.480, 0.562] | 0.257 [0.233, 0.281] | 0.190 [0.110, 0.259] |
| DINO blocks 2 + 11 | 0.336 [0.281, 0.380] | 0.534 [0.494, 0.564] | 0.194 [0.180, 0.215] | 0.168 [0.066, 0.254] |
| DINO blocks 2 + 5 + 8 + 11 | 0.348 [0.300, 0.381] | 0.553 [0.513, 0.579] | 0.153 [0.126, 0.197] | 0.118 [-0.015, 0.233] |
| raw pixels | 0.073 [0.050, 0.096] | 0.267 [0.213, 0.299] | 0.095 [0.066, 0.114] | 0.024 [-0.038, 0.095] |

What each feature set adds when it is given together with the position indicators (paired by split):

| Added to position | All centers, count | Strong centers, count |
| :--- | ---: | ---: |
| DINO block 2 | 0.036 [0.014, 0.058] | 0.032 [0.004, 0.046] |
| DINO block 5 | 0.051 [0.030, 0.081] | 0.045 [0.011, 0.069] |
| DINO block 8 | 0.059 [0.039, 0.089] | 0.035 [0.001, 0.055] |
| DINO block 11 | 0.081 [0.003, 0.138] | 0.039 [-0.021, 0.078] |
| DINO blocks 2 + 5 | 0.052 [0.024, 0.083] | 0.053 [0.007, 0.083] |
| DINO blocks 2 + 11 | 0.083 [0.003, 0.140] | 0.053 [-0.013, 0.094] |
| DINO blocks 2 + 5 + 8 + 11 | 0.097 [0.010, 0.152] | 0.067 [-0.009, 0.117] |
| raw pixels | -0.005 [-0.010, -0.003] | -0.001 [-0.017, 0.008] |

Position explains the counts, because strong centers sit near the pattern center (median radius 34 px,
against 85 px for all centers). Tokens add a few hundredths, and raw pixels add nothing. The offset is
where tokens differ from position: it is readable from block 2 and fades through blocks 5 and 8 to nothing at
block 11.

Concatenating the tokens of several blocks raises the counts a little and lowers the offsets: all four blocks together score 0.55 on the strong-center count and 0.15 and 0.12 on the offsets, against 0.50, 0.26 and 0.22 for block 2 alone. Block 2 is contained in every combination, so the lower offsets show the read-out fitting worse with more inputs on the same tokens, not information being lost.

> **Read the two nearest-neighbor tables below with care; the linear read-out above is the one to rely on.**
> They use distances between unstandardized features, and five of the 384 block-2 features carry
> 90% of the variance. Standardizing changes the block-2 strong-center count from R² 0.50
> to 0.27 and the offsets from 0.07 and 0.17 to
> 0.21 and 0.20. Their "position only" row uses 15 neighbors among about 230
> tokens per position, which understates position: it shows 0.18 on the
> strong-center count where one indicator per position gives 0.51.

### What one token predicts, all labeled centers (nearest neighbors)

| Features | Number of centers (R²) | Has a center (balanced acc.) | Row offset in patch (R²) | Column offset in patch (R²) | Patch intensity (R²) | Radius (R²) | Angle (acc.) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DINO block 2 | 0.223 | 0.515 | -0.081 | -0.042 | 0.972 | 0.926 | 0.827 |
| raw pixels | 0.047 | 0.505 | -0.059 | -0.056 | 0.996 | 0.336 | 0.464 |
| position only | 0.234 | 0.538 | -0.115 | -0.109 | 0.393 | 1.000 | 0.331 |

The offset columns use the 5,237 held-out test tokens that hold exactly one center.

### What one token predicts, strongest centers only (nearest neighbors)

The strongest 10% of each frame's centers by the rule's strength `I_G`.
11.1% of held-out patches hold one. The offset columns use
1,377 test tokens, so they are the least certain numbers here.

| Features | Number of strong centers (R²) | Has a strong center (balanced acc.) | Row offset in patch (R²) | Column offset in patch (R²) |
| :--- | ---: | ---: | ---: | ---: |
| DINO block 2 | 0.498 | 0.796 | 0.066 | 0.168 |
| DINO block 11 | 0.529 | 0.783 | -0.055 | 0.103 |
| raw pixels | 0.245 | 0.624 | 0.143 | 0.156 |
| position only | 0.183 | 0.799 | -0.374 | -0.230 |

Position alone predicts whether a patch has a strong center as well as the token does.

### By transformer block (all labeled centers, nearest neighbors)

| Block | Number of centers (R²) | Patch intensity (R²) | Radius (R²) | Angle (acc.) | Row offset (R²) | Column offset (R²) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| block 2 | 0.223 | 0.972 | 0.926 | 0.827 | -0.081 | -0.042 |
| block 5 | 0.268 | 0.959 | 0.939 | 0.840 | -0.079 | -0.049 |
| block 8 | 0.286 | 0.910 | 0.959 | 0.809 | -0.090 | -0.057 |
| block 11 | 0.366 | 0.879 | 0.939 | 0.935 | -0.099 | -0.092 |

The count R² rises with depth while intensity R² falls. The linear read-out shows the same rise in the count,
together with the loss of the within-patch offset.

### Frame level

| Features | Angle (acc.) | Thickness (R²) | Nearest frame is same crystal | Nearest frame at another angle is same crystal |
| :--- | ---: | ---: | ---: | ---: |
| mean block-2 token | 0.973 | 0.909 | 0.772 | 0.034 |
| CLS token | 0.957 | 0.850 | 0.991 | 0.221 |
| raw pixels (16x16 pooled) | 0.901 | 0.369 | 0.922 | 0.088 |

Chance for the last two columns is 0.029. Angle and thickness are read from fit crystals to held-out
crystals; the two retrieval columns use all frames.

| All frames, colored by angle | 1 mrad, colored by thickness |
|---|---|
| ![](figures/frames_block2_angle.png) | ![](figures/frames_block2_1mrad_thickness.png) |

| 1 mrad, mean block-2 token, colored by crystal | 1 mrad, CLS token, colored by crystal |
|---|---|
| ![](figures/frames_block2_1mrad_crystal.png) | ![](figures/frames_cls_1mrad_crystal.png) |

Within one angle each crystal traces a strand ordered by thickness.

### Do similar frames sit together, and does combining blocks help?

"Similar frames" are a frame's 10 nearest frames by raw pixel distance. *Pixel neighbors kept* is the share
of those that are also among the 10 nearest in a feature space (chance 0.004).
A frame is represented by its mean patch token from one or more blocks, or by the CLS token. Standardization and
PCA are fitted on the fit crystals. Numbers are means over 5 crystal splits, with the range in
brackets where shown; the UMAP rows use one split and 3 UMAP seeds.

**Effect of the reduction.**

| Features | Space | Pixel neighbors kept | Nearest frame is same crystal | Same crystal at another angle |
| :--- | ---: | ---: | ---: | ---: |
| Mean block-2 token | 384 dims | 0.373 | 0.772 | 0.034 |
| Mean block-2 token | PCA 20 dims | 0.364 | 0.742 | 0.033 |
| Mean block-2 token | UMAP 2 dims | 0.225 | 0.294 | 0.033 |
| Mean block-2 token, standardized | 384 dims | 0.677 | 0.965 | 0.084 |
| Mean block-2 token, standardized | PCA 20 dims | 0.542 | 0.923 | 0.076 |
| Mean block-2 token, standardized | UMAP 2 dims | 0.371 | 0.493 | 0.050 |
| CLS token | 384 dims | 0.702 | 0.991 | 0.221 |
| CLS token | PCA 20 dims | 0.649 | 0.975 | 0.164 |
| CLS token | UMAP 2 dims | 0.555 | 0.756 | 0.062 |
| CLS token, standardized | 384 dims | 0.710 | 0.992 | 0.272 |
| CLS token, standardized | PCA 20 dims | 0.657 | 0.978 | 0.196 |
| CLS token, standardized | UMAP 2 dims | 0.568 | 0.780 | 0.058 |

Each reduction loses some of the neighborhoods. PCA to 20 dimensions takes the standardized CLS token from
0.710 to 0.657 pixel neighbors kept, and the standardized block-2 token from
0.677 to 0.542. UMAP to two dimensions loses more: for the standardized CLS token the
nearest frame is the same crystal 98% of the time in 20 dimensions and
78% in the 2-D map. Adjacent points in the UMAP figures
are therefore not reliable evidence of the same crystal. With PCA to 10, 20 and
50 dimensions, the same-crystal score of the standardized CLS token is
0.942, 0.978 and 0.986.

**Effect of standardizing.** In the mean block-2 token, five of the 384 features carry
92% of the variance (block 5:
79%, block 8:
41%, block 11:
6%, CLS:
5%). After PCA to 20 dimensions, scaling each
feature to unit variance raises block 2 from 0.364 to 0.542 pixel neighbors kept and
from 0.742 to 0.923 same-crystal. For the CLS token the change
is 0.649 to 0.657.

**Effect of combining blocks.** In the full standardized feature space:

| Features (standardized, all dimensions) | Input dims | Pixel neighbors kept | Nearest frame is same crystal | Same crystal at another angle | Thickness (R²) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Mean block 2 | 384 | 0.677 [0.676, 0.677] | 0.965 [0.965, 0.966] | 0.084 [0.083, 0.084] | 0.921 [0.911, 0.936] |
| Mean block 5 | 384 | 0.683 [0.683, 0.684] | 0.992 [0.991, 0.992] | 0.327 [0.325, 0.331] | 0.949 [0.944, 0.956] |
| Mean block 8 | 384 | 0.646 [0.646, 0.646] | 0.986 [0.986, 0.986] | 0.305 [0.302, 0.307] | 0.939 [0.932, 0.944] |
| Mean block 11 | 384 | 0.667 [0.667, 0.667] | 0.983 [0.983, 0.984] | 0.276 [0.275, 0.278] | 0.913 [0.908, 0.919] |
| CLS token | 384 | 0.710 [0.709, 0.710] | 0.992 [0.992, 0.992] | 0.272 [0.270, 0.275] | 0.878 [0.856, 0.898] |
| Mean blocks 2 + 5 | 768 | 0.718 [0.718, 0.718] | 0.988 [0.988, 0.989] | 0.236 [0.234, 0.239] | 0.951 [0.945, 0.961] |
| Mean blocks 2 + 11 | 768 | 0.719 [0.719, 0.720] | 0.984 [0.984, 0.984] | 0.243 [0.241, 0.245] | 0.927 [0.921, 0.937] |
| Mean blocks 2 + 5 + 8 + 11 | 1536 | 0.716 [0.716, 0.717] | 0.991 [0.991, 0.992] | 0.332 [0.330, 0.334] | 0.947 [0.941, 0.956] |
| Mean block 2 + CLS | 768 | 0.751 [0.751, 0.751] | 0.989 [0.988, 0.989] | 0.251 [0.250, 0.254] | 0.912 [0.900, 0.920] |
| Mean blocks 2 + 5 + 8 + 11 + CLS | 1920 | 0.733 [0.732, 0.733] | 0.993 [0.993, 0.993] | 0.343 [0.342, 0.346] | 0.942 [0.939, 0.950] |
| Raw pixels (reference) | 65536 | 1.000 by definition | 0.985 | 0.222 | not run |

After PCA to 20 dimensions:

| Features (standardized, PCA to 20 dimensions) | Input dims | Pixel neighbors kept | Nearest frame is same crystal | Same crystal at another angle | Thickness (R²) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Mean block 2 | 384 | 0.542 [0.539, 0.547] | 0.923 [0.917, 0.926] | 0.076 [0.071, 0.079] | 0.927 [0.918, 0.946] |
| Mean block 5 | 384 | 0.574 [0.569, 0.580] | 0.968 [0.966, 0.970] | 0.234 [0.220, 0.247] | 0.953 [0.946, 0.961] |
| Mean block 8 | 384 | 0.541 [0.539, 0.544] | 0.933 [0.932, 0.937] | 0.226 [0.210, 0.235] | 0.939 [0.931, 0.943] |
| Mean block 11 | 384 | 0.602 [0.600, 0.604] | 0.950 [0.948, 0.952] | 0.202 [0.194, 0.208] | 0.916 [0.907, 0.928] |
| CLS token | 384 | 0.657 [0.655, 0.660] | 0.978 [0.976, 0.980] | 0.196 [0.188, 0.202] | 0.883 [0.863, 0.908] |
| Mean blocks 2 + 5 | 768 | 0.556 [0.547, 0.564] | 0.951 [0.947, 0.952] | 0.179 [0.170, 0.190] | 0.955 [0.951, 0.969] |
| Mean blocks 2 + 11 | 768 | 0.595 [0.589, 0.601] | 0.941 [0.940, 0.942] | 0.200 [0.183, 0.216] | 0.927 [0.918, 0.937] |
| Mean blocks 2 + 5 + 8 + 11 | 1536 | 0.581 [0.578, 0.584] | 0.950 [0.948, 0.953] | 0.228 [0.220, 0.242] | 0.949 [0.937, 0.958] |
| Mean block 2 + CLS | 768 | 0.648 [0.643, 0.654] | 0.951 [0.950, 0.954] | 0.199 [0.187, 0.204] | 0.911 [0.887, 0.925] |
| Mean blocks 2 + 5 + 8 + 11 + CLS | 1920 | 0.618 [0.615, 0.622] | 0.960 [0.957, 0.962] | 0.240 [0.230, 0.255] | 0.944 [0.935, 0.954] |
| Raw pixels (reference) | 65536 | 1.000 by definition | 0.985 | 0.222 | not run |

Best single set against best combination (standardized features):

| Score | Space | Best single set | Best combination | Comparison |
| :--- | ---: | ---: | ---: | ---: |
| Pixel neighbors kept | all dimensions | CLS token, 0.710 [0.709, 0.710] | Mean block 2 + CLS, 0.751 [0.751, 0.751] | combination higher in every split |
| Nearest frame is same crystal | all dimensions | CLS token, 0.992 [0.992, 0.992] | Mean blocks 2 + 5 + 8 + 11 + CLS, 0.993 [0.993, 0.993] | combination higher in every split |
| Same crystal at another angle | all dimensions | Mean block 5, 0.327 [0.325, 0.331] | Mean blocks 2 + 5 + 8 + 11 + CLS, 0.343 [0.342, 0.346] | combination higher in every split |
| Thickness (R²) | all dimensions | Mean block 5, 0.949 [0.944, 0.956] | Mean blocks 2 + 5, 0.951 [0.945, 0.961] | ranges overlap |
| Pixel neighbors kept | PCA to 20 dimensions | CLS token, 0.657 [0.655, 0.660] | Mean block 2 + CLS, 0.648 [0.643, 0.654] | combination lower in every split |
| Nearest frame is same crystal | PCA to 20 dimensions | CLS token, 0.978 [0.976, 0.980] | Mean blocks 2 + 5 + 8 + 11 + CLS, 0.960 [0.957, 0.962] | combination lower in every split |
| Same crystal at another angle | PCA to 20 dimensions | Mean block 5, 0.234 [0.220, 0.247] | Mean blocks 2 + 5 + 8 + 11 + CLS, 0.240 [0.230, 0.255] | ranges overlap |
| Thickness (R²) | PCA to 20 dimensions | Mean block 5, 0.953 [0.946, 0.961] | Mean blocks 2 + 5, 0.955 [0.951, 0.969] | ranges overlap |

Combining blocks gives small gains before the reduction and none after it. In the full space the best combination
keeps 0.751 of the pixel neighbors against 0.710 for the best single set, and links a
crystal across convergence angles 34% of the time against 33%. After
PCA to 20 dimensions the corresponding pairs are 0.648 against 0.657 and
24% against 23%. The frames' own pixels link a crystal across angles
22% of the time.

### Which representation explains the physical quantities

`dataPots` is the magnitude of the Fourier transform of the specimen potential near qz = 0, so its square blurred by
the probe is the kinematic (single-scattering) pattern of a frame. From it and from the labeled centers, thirteen
physical quantities were built for every patch: where the patch is, what Bragg centers and probe-sized disks it
holds, how many disks overlap in it, its kinematic intensity, its measured intensity relative to the kinematic one,
and four quantities of the whole frame (thickness, convergence angle, the share of intensity scattered out of the
direct beam, and the correlation of the measured with the kinematic pattern).

Three reductions of the same patches are compared, each followed by 12 k-means clusters fitted on fit crystals:

- **Block 2, PCA:** the reduction of the first version of this report.
- **Four blocks, standardized, PCA:** tokens of blocks 2, 5, 8 and 11 together, each feature scaled to unit variance.
- **Four blocks, physics-aligned:** a ridge regression from those features onto the thirteen quantities, fitted on
  fit crystals; the reduced space is the thirteen predicted quantities. This is a supervised reduction, so only its
  held-out scores mean anything. For the interactive pages the ridge penalty (100000) was chosen inside the fit crystals, by fitting on 18 of them and scoring on the other 6.

Share of each quantity's variance explained by the 12 clusters (η²), held-out crystals, mean of
3 crystal splits:

| Quantity | Block 2, PCA (first version) | Four blocks, standardized, PCA | Four blocks, physics-aligned | Raw pixels, aligned (control) | Position only (control) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Radius | 0.541 | 0.659 | 0.775 | 0.402 | 0.985 |
| Bragg center count | 0.116 | 0.154 | 0.237 | 0.080 | 0.273 |
| Strong center count | 0.391 | 0.357 | 0.501 | 0.343 | 0.546 |
| Bragg disk coverage | 0.574 | 0.518 | 0.689 | 0.637 | 0.511 |
| Disk overlap | 0.350 | 0.254 | 0.564 | 0.479 | 0.255 |
| Overlapping disks per pixel | 0.229 | 0.322 | 0.569 | 0.391 | 0.108 |
| Intensity | 0.797 | 0.641 | 0.806 | 0.973 | 0.474 |
| Kinematic intensity | 0.610 | 0.674 | 0.804 | 0.483 | 0.921 |
| Excess over kinematic | 0.236 | 0.230 | 0.388 | 0.339 | 0.485 |
| Thickness | 0.049 | 0.486 | 0.597 | 0.095 | 0.000 |
| Convergence angle | 0.215 | 0.589 | 0.705 | 0.431 | 0.000 |
| Scattered fraction | 0.023 | 0.355 | 0.502 | 0.051 | 0.000 |
| Agreement with kinematic pattern | 0.031 | 0.310 | 0.388 | 0.068 | 0.000 |

Linear read-out of each quantity from the reduced space (R²), same crystals and splits:

| Quantity | Block 2, PCA (first version) | Four blocks, standardized, PCA | Four blocks, physics-aligned | Raw pixels, aligned (control) | Position only (control) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Radius | 0.828 | 0.955 | 0.988 | 0.384 | 1.000 |
| Bragg center count | 0.201 | 0.306 | 0.374 | 0.060 | 0.245 |
| Strong center count | 0.416 | 0.457 | 0.570 | 0.277 | 0.500 |
| Bragg disk coverage | 0.587 | 0.634 | 0.729 | 0.528 | 0.505 |
| Disk overlap | 0.376 | 0.382 | 0.549 | 0.319 | 0.245 |
| Overlapping disks per pixel | 0.455 | 0.588 | 0.656 | 0.323 | 0.099 |
| Intensity | 0.958 | 0.866 | 0.992 | 1.000 | 0.455 |
| Kinematic intensity | 0.825 | 0.905 | 0.938 | 0.462 | 0.925 |
| Excess over kinematic | 0.393 | 0.471 | 0.725 | 0.202 | 0.438 |
| Thickness | 0.615 | 0.903 | 0.949 | 0.039 | -0.001 |
| Convergence angle | 0.854 | 0.887 | 0.968 | 0.276 | -0.002 |
| Scattered fraction | 0.368 | 0.463 | 0.627 | -0.116 | -0.147 |
| Agreement with kinematic pattern | 0.341 | 0.470 | 0.349 | 0.005 | -0.015 |

The aligned reduction scores above the first version on 13 of the 13 quantities. Against patch
position alone it is higher for Bragg disk coverage, disk overlap, overlapping disks per pixel, intensity, thickness, convergence angle, scattered fraction, agreement with kinematic pattern, and lower for radius, Bragg center count, strong center count, kinematic intensity, excess over kinematic. The second
group varies mostly with distance from the pattern center, so no features are needed for it. The excess over the
kinematic intensity is in that group, which makes it a weak indicator of double scattering in particular; it also
cannot separate double scattering from thermal diffuse scattering.

### Which transformer blocks to read, alone or combined

All twelve blocks were extracted. At patch level a linear read-out (ridge on standardized tokens, with the penalty
chosen inside the fit crystals for every combination) is scored on held-out crystals over 3
crystal splits, for three goals:

- **Bragg position:** where a single strong center sits inside its patch (mean of the row and column R²).
- **Bragg content:** center counts, disk coverage, disk overlap, overlapping disks.
- **Scattering:** kinematic intensity, excess over kinematic, scattered fraction, agreement with the kinematic
  pattern, thickness.

Every combination of one, two or three blocks was evaluated (298
combinations), then blocks were added one at a time up to 8, and all twelve together.

Each block alone:

| Block | Bragg position | Bragg content | Scattering | Overall |
| :--- | ---: | ---: | ---: | ---: |
| 0 | 0.161 | 0.441 | 0.457 | 0.353 |
| 1 | 0.189 | 0.473 | 0.587 | 0.416 |
| 2 | 0.229 | 0.496 | 0.616 | 0.447 |
| 3 | 0.247 | 0.499 | 0.630 | 0.459 |
| 4 | 0.227 | 0.502 | 0.642 | 0.457 |
| 5 | 0.161 | 0.505 | 0.644 | 0.437 |
| 6 | 0.084 | 0.510 | 0.653 | 0.416 |
| 7 | 0.064 | 0.508 | 0.653 | 0.408 |
| 8 | 0.054 | 0.505 | 0.653 | 0.404 |
| 9 | 0.042 | 0.512 | 0.649 | 0.401 |
| 10 | 0.044 | 0.520 | 0.652 | 0.405 |
| 11 | 0.037 | 0.537 | 0.707 | 0.427 |
| Patch position only | -0.078 | 0.321 | 0.241 | 0.161 |

Best combinations, with the range over splits in brackets:

| Goal | Best single block | Best pair | Best three | All twelve |
| :--- | ---: | ---: | ---: | ---: |
| Bragg position | 3: 0.247 [0.211, 0.297] | 2 + 3: 0.260 [0.228, 0.310] | 2 + 3 + 4: 0.266 [0.235, 0.315] | 0.253 [0.211, 0.320] |
| Bragg content | 11: 0.537 [0.515, 0.559] | 6 + 11: 0.562 [0.543, 0.582] | 3 + 6 + 11: 0.575 [0.558, 0.593] | 0.606 [0.596, 0.620] |
| Scattering | 11: 0.707 [0.686, 0.734] | 2 + 11: 0.732 [0.713, 0.757] | 1 + 10 + 11: 0.741 [0.725, 0.763] | 0.757 [0.738, 0.778] |
| Overall | 3: 0.459 [0.449, 0.465] | 3 + 11: 0.512 [0.500, 0.522] | 2 + 3 + 11: 0.522 [0.509, 0.532] | 0.539 [0.528, 0.551] |

Position information peaks at block 3 and falls to 0.04 at block 11. Combining helps it only
slightly: 2 + 3 + 4 gives 0.266 against 0.247 for
block 3 alone, and that difference is smaller than the spread between splits. Adding further blocks lowers it
again (0.259 with 8 blocks). Bragg content and scattering improve
with depth and with more blocks. No combination is best for every goal.

At frame level a frame is described by 24 parts: the mean patch token and the CLS token after each block. Every
combination of one, two or three parts was evaluated (2,324), then parts were
added one at a time:

| Score | Best single part | Best pair | Best three | All 24 parts |
| :--- | ---: | ---: | ---: | ---: |
| Similar frames kept as neighbors | mean of block 0: 0.727 | mean of block 0 + CLS of block 11: 0.795 | mean of block 0 + CLS of block 5 + CLS of block 11: 0.796 | 0.751 |
| Nearest frame is same crystal | mean of block 5: 0.992 | mean of block 5 + CLS of block 4: 0.996 | mean of block 0 + CLS of block 5 + CLS of block 11: 0.997 | 0.991 |
| Same crystal at another angle | mean of block 7: 0.350 | mean of block 6 + CLS of block 9: 0.376 | mean of block 5 + mean of block 7 + CLS of block 9: 0.393 | 0.326 |
| Thickness (R²) | mean of block 5: 0.949 | mean of block 2 + mean of block 5: 0.954 | mean of block 5 + CLS of block 2 + CLS of block 9: 0.954 | 0.949 |
| Scattered fraction (R²) | CLS of block 3: 0.498 | mean of block 0 + CLS of block 3: 0.558 | CLS of block 1 + CLS of block 2 + CLS of block 11: 0.556 | 0.450 |

The best pair for keeping similar frames together is mean of block 0 + CLS of block 11
(79% of pixel neighbors kept).

### Center position and intensity, scored by condition

Step 14 scores each block set once, over all held-out patches. Here the same read-out (same splits, penalty chosen
inside the fit crystals) is scored separately in bins of the held-out patches, for the patches that hold exactly
one strong center. The fit is never split, only the scoring. 21 block sets were scored: the twelve single
blocks and nine combinations, among them the best sets of step 14 for Bragg position. On all held-out patches the
numbers equal those of step 14.

The frame-level bins are the convergence angle, the thickness, the agreement of the measured pattern with the
kinematic pattern (high is close to kinematic, low is dynamical) and the scattered fraction, the last two in thirds
of the frames. The patch-level bins are the excess of the measured over the kinematic intensity, in thirds, and the
share of the patch covered by two or more disks.

Center position, as R² (mean of row and column) and as the error in pixels for row and column together:

| Condition | Held-out patches | Block 3 | Blocks 2 + 3 + 4 | All twelve | Best set | Error of 2 + 3 + 4 (px) | Error of a constant (px) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| All | 12403 | 0.247 | 0.266 | 0.253 | 2 + 3 + 4: 0.266 | 5.28 | 6.18 |
| Angle: 1 mrad | 4025 | 0.288 | 0.303 | 0.294 | 2 + 3 + 4: 0.303 | 5.14 | 6.17 |
| Angle: 2 mrad | 4043 | 0.267 | 0.292 | 0.273 | 2 + 3 + 4 + 11: 0.293 | 5.16 | 6.14 |
| Angle: 4 mrad | 4335 | 0.189 | 0.205 | 0.195 | 2 + 3 + 8: 0.206 | 5.53 | 6.23 |
| Thickness: 20-160 Å | 3927 | 0.332 | 0.350 | 0.337 | 2 + 3 + 8: 0.354 | 4.99 | 6.22 |
| Thickness: 180-340 Å | 4523 | 0.219 | 0.234 | 0.224 | 2 + 3 + 4 + 11: 0.237 | 5.39 | 6.18 |
| Thickness: 360-500 Å | 3953 | 0.195 | 0.216 | 0.201 | 2 + 3 + 4: 0.216 | 5.44 | 6.15 |
| Kinematic agreement: high (≥ 0.71, near kinematic) | 4491 | 0.410 | 0.438 | 0.406 | 2 + 3 + 4: 0.438 | 4.63 | 6.20 |
| Kinematic agreement: middle (0.54 to 0.71) | 4605 | 0.214 | 0.225 | 0.212 | 2 + 3 + 4: 0.225 | 5.47 | 6.23 |
| Kinematic agreement: low (< 0.54, dynamical) | 3306 | 0.071 | 0.085 | 0.101 | 1 + 2 + 3 + 4 + 7 + 10 + 11: 0.107 | 5.82 | 6.09 |
| Scattered fraction: low (< 0.54) | 6060 | 0.296 | 0.316 | 0.305 | 2 + 3 + 8: 0.319 | 5.10 | 6.22 |
| Scattered fraction: middle (0.54 to 0.76) | 4298 | 0.191 | 0.214 | 0.199 | 2 + 3 + 4: 0.214 | 5.37 | 6.07 |
| Scattered fraction: high (≥ 0.76) | 2044 | 0.171 | 0.169 | 0.160 | 1 + 2 + 3 + 4 + 7 + 10 + 11: 0.173 | 5.70 | 6.22 |
| Excess over kinematic: low (< -0.94, below kinematic) | 4607 | 0.196 | 0.203 | 0.220 | 1 + 2 + 3 + 4 + 7 + 10 + 11: 0.226 | 5.72 | 6.41 |
| Excess over kinematic: middle (-0.94 to -0.20) | 3692 | 0.240 | 0.260 | 0.247 | 2 + 3 + 4: 0.260 | 5.34 | 6.27 |
| Excess over kinematic: high (≥ -0.20, above kinematic) | 4103 | 0.324 | 0.354 | 0.306 | 2 + 3: 0.358 | 4.67 | 5.82 |
| Disk overlap: none | 8442 | 0.313 | 0.337 | 0.326 | 2 + 3 + 8: 0.337 | 5.08 | 6.25 |
| Disk overlap: up to 0.25 | 1982 | 0.113 | 0.106 | 0.097 | 3: 0.113 | 5.82 | 6.20 |
| Disk overlap: above 0.25 | 1979 | 0.075 | 0.092 | 0.062 | 2 + 3: 0.101 | 5.54 | 5.84 |
| 4 mrad, disk overlap: none | 1195 | 0.331 | 0.354 | 0.374 | all twelve: 0.374 | 5.43 | 6.75 |
| 4 mrad, disk overlap: up to 0.25 | 1169 | 0.166 | 0.166 | 0.154 | 2 + 3: 0.174 | 5.71 | 6.35 |
| 4 mrad, disk overlap: above 0.25 | 1971 | 0.076 | 0.092 | 0.063 | 2 + 3: 0.102 | 5.54 | 5.84 |

- **The best blocks do not change with the condition.** Blocks 2 + 3 + 4 are best or within 0.023 of the best
  set in every bin, and block 3 is the best single block in 20 of the 22 bins.
- **The condition matters far more than the block set.** The read-out goes from 0.44 on near-kinematic
  frames to 0.08 on dynamical frames, from 0.35 on the thinnest third to 0.22 on the
  thickest, and from 0.34 without disk overlap to 0.09 with more than a quarter of the patch
  overlapped. The three splits agree on the direction of each.
- **The lower score at 4 mrad is the overlap.** 4 mrad patches without overlap score 0.35, and those
  with more than a quarter overlapped score 0.09.
- **The ranking of the top sets is not established.** Differences between block sets inside a bin are smaller than
  the spread between splits (blocks 2 + 3 + 4 on all patches: 0.24 to 0.32).
- **The center is not located well in any condition.** The lowest error is 4.6 px
  against 6.2 px for a constant guess, inside a 16 px patch.

Patch intensity (mean of the model input in the patch), as R²:

| Condition | Block 0 | Block 11 | Blocks 0 + 1 + 2 | Blocks 2 + 3 + 4 | All twelve |
| :--- | ---: | ---: | ---: | ---: | ---: |
| All | 0.995 | 0.964 | 0.999 | 0.992 | 0.999 |
| Angle: 1 mrad | 0.957 | 0.748 | 0.988 | 0.944 | 0.989 |
| Angle: 2 mrad | 0.992 | 0.905 | 0.998 | 0.982 | 0.997 |
| Angle: 4 mrad | 0.992 | 0.947 | 0.998 | 0.988 | 0.998 |
| Kinematic agreement: high (≥ 0.71, near kinematic) | 0.995 | 0.960 | 0.998 | 0.992 | 0.998 |
| Kinematic agreement: middle (0.54 to 0.71) | 0.996 | 0.966 | 0.999 | 0.993 | 0.999 |
| Kinematic agreement: low (< 0.54, dynamical) | 0.995 | 0.960 | 0.999 | 0.991 | 0.998 |
| Disk overlap: none | 0.993 | 0.945 | 0.998 | 0.988 | 0.998 |
| Disk overlap: up to 0.25 | 0.992 | 0.935 | 0.998 | 0.987 | 0.998 |
| Disk overlap: above 0.25 | 0.993 | 0.937 | 0.997 | 0.988 | 0.998 |

Blocks 0 + 1 + 2 and all twelve read the intensity at R² 0.99 or more in every bin shown. Later blocks alone lose
it for the smallest disks. This quantity is the brightness of the patch, not the integrated intensity of a disk, and no
position control was run for it.

The bins are not independent: thickness, scattered fraction and kinematic agreement are correlated, and overlap is
tied to the convergence angle. The excess over kinematic cannot separate double scattering from thermal diffuse
scattering.

### UMAP maps for the block sets that read the center best

The maps on the pages use blocks 2, 5, 8 and 11, which were chosen before the block search, with one seed and
Euclidean distance. Here the maps are redrawn for the sets that read the position of a Bragg center best
(block 3, blocks 2 + 3, 2 + 3 + 4, 2 + 3 + 8 and 2 + 3 + 4 + 8), for the best set on dynamical frames
(1 + 2 + 3 + 4 + 7 + 10 + 11), for all twelve blocks, and for blocks 2, 5, 8 and 11 under the same settings. Tokens
are standardized, reduced with PCA to 50 dimensions and mapped with UMAP (15 neighbors,
min_dist 0.1), with Euclidean and with cosine distance and 3 seeds each. Three
populations are mapped: the 40,000 patches the pages draw, 20,000 patches
that hold exactly one strong center, and the 2,500 frames.

**Does a map place patches by where the center sits?** For the patches with one strong center, the offset of the
center inside its patch is predicted as the mean over the 15 nearest patches of the fit
crystals and scored on held-out crystals (R², mean of row and column, 3 splits). Neighbors are
taken in the full standardized features, in the 50 dimensions given to UMAP, and in the 2-D map. A map with no
information about the offset scores about -0.07, because averaging 15 unrelated neighbors
adds noise.

| Block set | Linear read-out (step 14) | 15 neighbors, full features | 15 neighbors, 50 dimensions | 15 neighbors, 2-D map (Euclidean) | 15 neighbors, 2-D map (cosine) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Block 3 | 0.247 | 0.189 | 0.179 | -0.016 | -0.011 |
| Blocks 2 + 3 | 0.260 | 0.199 | 0.192 | 0.015 | 0.028 |
| Blocks 2 + 3 + 4 | 0.266 | 0.201 | 0.187 | 0.029 | 0.034 |
| Blocks 2 + 3 + 8 | 0.264 | 0.192 | 0.201 | -0.004 | 0.043 |
| Blocks 2 + 3 + 4 + 8 | 0.265 | 0.189 | 0.189 | 0.035 | 0.051 |
| Blocks 1 + 2 + 3 + 4 + 7 + 10 + 11 | 0.258 | 0.181 | 0.176 | 0.003 | 0.040 |
| All twelve | 0.253 | 0.145 | 0.135 | -0.049 | -0.023 |
| Blocks 2 + 5 + 8 + 11 (current pages) | not scored | 0.118 | 0.115 | -0.079 | -0.096 |

- **The block choice matters for neighborhoods.** In the full features, neighbors predict the offset with
  0.20 for blocks 2 + 3 + 4 and 0.12 for blocks 2 + 5 + 8 + 11.
- **PCA to 50 dimensions keeps it; UMAP to two dimensions loses it.** The best map
  (blocks 2 + 3 + 4 + 8, cosine) scores 0.05. The maps of
  blocks 2 + 5 + 8 + 11 score -0.08 and -0.10, the level of no
  information.
- No 2-D map therefore shows where a Bragg center sits. The read-out, not the map, is the way to see it.

![](figures/umap_blocks_single_row.png)

*Patches with one strong center, colored by the row offset of the center in its patch (Euclidean, seed 0).
Colors are mixed throughout every panel.*

**How far can the maps be trusted?** Share of a point's 10 nearest neighbors that are also among its 10 nearest in
the map, over all block sets and both distances:

| Maps of | Points | Feature-space neighbors kept | Pixel neighbors kept | Neighbors shared by two seeds |
| :--- | ---: | ---: | ---: | ---: |
| Sampled patches | 40,000 | 4% to 8% | 1% to 2% | 9% to 26% |
| Patches with one strong center | 20,000 | 17% to 26% | not scored | 20% to 39% |
| Frames | 2,500 | 62% to 73% | 51% to 67% | 77% to 83% |

- **Patch maps are reliable only at coarse scale.** They keep few of a patch's nearest neighbors, and two seeds
  agree on few of them, so fine structure in a patch map should not be read. Coarse structure holds: the nearest
  point in the map shares the convergence angle in 58% to 74% of cases, against about a
  third by chance.
- **Frame maps hold up much better.** With cosine distance they keep more pixel neighbors than with Euclidean distance in
  10 of 10 frame descriptions. The best frame map (mean of block 0 + final CLS,
  cosine) keeps 67% of pixel neighbors, and its nearest frame is the same
  crystal 85% of the time. The best frame map on the pages kept 56%.

| Frame described by | Pixel neighbors kept (Euclidean) | Pixel neighbors kept (cosine) | Nearest is same crystal (Euclidean) | Nearest is same crystal (cosine) |
| :--- | ---: | ---: | ---: | ---: |
| Mean token, block 3 | 0.516 | 0.560 | 0.683 | 0.715 |
| Mean token, blocks 2 + 3 | 0.507 | 0.551 | 0.651 | 0.700 |
| Mean token, blocks 2 + 3 + 4 | 0.515 | 0.570 | 0.674 | 0.724 |
| Mean token, blocks 2 + 3 + 8 | 0.514 | 0.554 | 0.670 | 0.699 |
| Mean token, blocks 2 + 3 + 4 + 8 | 0.530 | 0.574 | 0.679 | 0.725 |
| Mean token, blocks 1 + 2 + 3 + 4 + 7 + 10 + 11 | 0.535 | 0.565 | 0.697 | 0.717 |
| Mean token, all twelve | 0.537 | 0.569 | 0.683 | 0.720 |
| Mean token, blocks 2 + 5 + 8 + 11 (current pages) | 0.540 | 0.576 | 0.701 | 0.741 |
| Mean of block 0 + final CLS | 0.641 | 0.672 | 0.816 | 0.851 |
| Final CLS | 0.608 | 0.619 | 0.817 | 0.833 |

![](figures/umap_blocks_frames_thickness.png)

*Frames, colored by thickness (cosine, seed 0). Strands run from thin to thick in every panel.*

Other UMAP settings, for blocks 2 + 3 + 4:

| Setting (Euclidean, seed 0) | Sampled patches: feature neighbors kept | One strong center: feature neighbors kept | One strong center: offset R² from the map |
| :--- | ---: | ---: | ---: |
| neighbors 15, min_dist 0.0 | 0.054 | 0.238 | 0.049 |
| neighbors 15, min_dist 0.1 (default, seed 0) | 0.045 | 0.212 | 0.035 |
| neighbors 15, min_dist 0.5 | 0.026 | 0.115 | -0.042 |
| neighbors 50, min_dist 0.1 | 0.033 | 0.125 | -0.023 |

A smaller min_dist keeps slightly more neighbors; more neighbors or a larger min_dist keep fewer. The maps and the
page `umap_blocks.html` that shows them side by side are with the interactive pages, not in this folder. The page
`umap_interactive.html` (`17_umap_interactive.py`) draws the same saved maps one at a time, with a menu for the
block set, distance, seed and coloring; hovering a point shows its frame and clicking lists its nearest points.
Its colorings include the crystal system and the lattice of the space group, for the crystals where they are known.
### Crystal structure against the frame maps

The catalog structure of each crystal (appendix) was compared with the 2-D frame maps of the previous section. For
every frame, the nearest frame of a different crystal at the same convergence angle was taken, and the share of frames
for which that crystal has the same crystal system, or the same lattice (crystal system with the centering of the space
group), was counted. The reference shuffles the structure labels among the 34 crystals
2,000 times, which keeps the neighbors and the class sizes. Values are means of three seeds.

| Frames described by | Crystal system (Euclidean) | Crystal system (cosine) | Lattice (Euclidean) | Lattice (cosine) |
| :--- | ---: | ---: | ---: | ---: |
| Block 3 | 0.232 | 0.211 | 0.180 | 0.177 |
| Blocks 2 + 3 | 0.232 | 0.198 | 0.197 | 0.161 |
| Blocks 2 + 3 + 4 | 0.231 | 0.213 | 0.191 | 0.184 |
| Blocks 2 + 3 + 8 | 0.237 | 0.206 | 0.192 | 0.178 |
| Blocks 2 + 3 + 4 + 8 | 0.224 | 0.219 | 0.189 | 0.187 |
| Blocks 1 + 2 + 3 + 4 + 7 + 10 + 11 | 0.230 | 0.213 | 0.195 | 0.173 |
| All twelve | 0.212 | 0.203 | 0.179 | 0.168 |
| Blocks 2 + 5 + 8 + 11 | 0.235 | 0.233 | 0.183 | 0.185 |
| Mean of block 0 + final CLS | 0.254 | 0.240 | 0.195 | 0.168 |
| Final CLS | 0.280 | 0.290 | 0.177 | 0.185 |
| Labels shuffled among crystals, mean | 0.141 | 0.141 | 0.059 | 0.059 |
| Labels shuffled among crystals, 95th percentile | 0.220 | 0.221 | 0.116 | 0.117 |

- **Crystal system: weak.** 0.20 to 0.29 across the 20 maps, against 0.14 for
  shuffled labels (95th percentile 0.22). 8 of the 20 maps are above
  the 95th percentile in all three seeds. The final CLS token is the clearest
  (0.28 and 0.29).
- **Lattice: above the shuffled level in every map.**
  0.16 to 0.20, against 0.06 (95th percentile 0.12).
- **A few pairs of crystals give most of it.** Three pairs give 59% to 76% of the
  same-lattice matches of a map. The most frequent pair in 19 of the 20 maps is ScSn3 and BaTh3 (crystals 5 and 14, both I4/mmm).
- In 71% to 80% of cases a frame's nearest other crystal has a different crystal system,
  so the maps do not arrange the frames by structure.

Limits: 34 crystals in 7 crystal systems and 13 lattices, so each class has few crystals. Every map
is fitted on all crystals, and nothing is predicted for held-out crystals. Only the 2-D maps were scored, not the
features. The structure is the catalog phase, which for one crystal differs from the corrected-structure manifest
(appendix). The page `findings.html`, with the interactive pages, charts these numbers.

## Relation to the registered results

- A center's position inside its patch is partly readable from block 2 (R² 0.26 and
  0.22) and not from block 11 (-0.03 and
  0.02). That ordering matches the registered finding that block 2 reads the frame
  and later blocks do not, and its modest size fits Stage 2B (`PRIORITIZE_READOUT`: maxima tied to the token grid).
- The strong position and angle content of the tokens fits the Stage 3C result that a wrong-frame control matched
  the hybrid's gain through angle, depth and acquisition cues.
- Nothing here bears on the physical-SSL versus original comparison, which needs the archived encoders.

## Limits

- The clusters and the nearest-neighbor tables use unstandardized tokens, whose distances are set by a few
  high-variance features. They describe the dominant structure of the tokens, which is brightness and position, and
  not everything the tokens hold.
- The clusters and the nearest-neighbor tables use one split of 34 crystals; the linear read-outs and
  the frame-neighbor study use five. Clean frames only, one simulated data source.
- Cluster agreement depends on k; the tables for k = 5 to 20 are in `results/metrics.json`.
- UMAP distorts distances. Two neighbor settings (15 and 50) were run;
  the figures use 15.
- The crystal label is the archive folder. Crystal system and formula are known for 34 of the
  34 crystals (appendix). They were added after the analyses, and only the frame maps are compared with
  them (finding 11).

## Reproduce

See `README.md`. The scripts in `scripts/` run in order on CPU; feature extraction took about seven minutes
and the analysis about thirteen on four cores. The interactive pages (67 MB with the frame images) are built by
`scripts/04_html.py` and are not in this folder.

## Appendix: crystals used

The crystal number used in the pages is the row number below. The diffraction files carry no structure metadata, so the structures were added after the analyses; only the frame maps are compared with them (finding 11). The crystal system is known for 34 of 34 crystals and the space group for 34 (`scripts/18_crystals.py`, `results/crystals.csv`). 34 rows are the catalog phase from the Stage 1 specimen table of the registered pipeline, joined by folder UUID and supplied to this analysis as a table; 3 of them (1, 16, 20) could be checked here against a second source (the dataset's own `simulation_dataframe.pkl` for the crystal, or a catalog row in this repository's tracked text) and agree. Space-group symbols are the international short symbols.

| # | Crystal (archive folder) | Formula | Crystal system | Space group | Point group | Materials Project ID | Files | Role here | Named in repository |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | `003a8d21-79d0-47bc-8865-30a20b06b8e3` | Al6Cd4TeO12 | cubic | I-43m (217) | -43m | mp-9535 | 3 | fit | no |
| 1 | `00b75a97-8e0c-4780-8395-ed8f23b0a9f7` | Co3(O2F)2 | monoclinic | Cm (8) | m | mp-780690 | 3 | fit | no |
| 2 | `00fa9deb-c82f-4a5d-9610-03d57303d901` | Cu3As4 | orthorhombic | Immm (71) | mmm | mp-1181754 | 3 | held out | no |
| 3 | `01332155-1c1b-4eee-9587-f39d587ea7bc` | VCl3O | orthorhombic | Pnma (62) | mmm | mp-22938 | 3 | fit | no |
| 4 | `01455b48-084c-468f-a04b-e3d859cd32cd` | TbNbO4 | tetragonal | P4/nbm (125) | 4/mmm | mp-780033 | 3 | held out | no |
| 5 | `015d53e0-89a8-4344-b418-7f678586ce74` | ScSn3 | tetragonal | I4/mmm (139) | 4/mmm | mp-981383 | 3 | fit | no |
| 6 | `01612794-2720-4a1d-963c-6d9c2622a149` | V5B6 | orthorhombic | Cmmm (65) | mmm | mp-1206441 | 3 | fit | no |
| 7 | `01d19623-f729-4c66-bbe4-cbda8dae052d` | SrMg | cubic | F-43m (216) | -43m | mp-1094336 | 3 | fit | no |
| 8 | `01ea7588-1916-47d7-a9e2-62d9dd3cccad` | Nd2Ir7 | trigonal | R-3m (166) | -3m | mp-1188750 | 3 | fit | no |
| 9 | `01ef6eec-71f3-498b-961a-1ca2758d1c90` | Ba2PPd2 | orthorhombic | Pnma (62) | mmm | mp-685613 | 3 | fit | no |
| 10 | `034fd6e0-e789-4b53-82f9-3244659928eb` | GaN | hexagonal | P63/mmc (194) | 6/mmm | mp-1007824 | 3 | held out | no |
| 11 | `037cdc8f-49c3-4c0d-b9a2-4e12c908001d` | Mo2H12C4N2O15 | monoclinic | P21/c (14) | 2/m | mp-655025 | 3 | held out | no |
| 12 | `039ec774-a031-4ad8-a133-5e08b70eab05` | Zr4Ru2N | cubic | Fd-3m (227) | m-3m | mp-1193127 | 3 | fit | no |
| 13 | `047861f7-2733-425c-a19d-5b1f6a3e0a7b` | BeF2 | hexagonal | P6/mmm (191) | 6/mmm | mp-975644 | 3 | fit | no |
| 14 | `04a6f2c1-f9ff-4994-9ad8-7e99e701b76c` | BaTh3 | tetragonal | I4/mmm (139) | 4/mmm | mp-984796 | 3 | fit | no |
| 15 | `04fd64a6-ac13-4055-9c96-734dd3b1c726` | FeCuSe2 | tetragonal | P-42m (111) | -42m | mp-505244 | 3 | fit | no |
| 16 | `054903ca-f968-4b39-b520-db2c2bf3c3a1` | Cr5Ge3 | tetragonal | I4/mcm (140) | 4/mmm | mp-568324 | 3 | fit | yes |
| 17 | `0576692f-a212-4af8-a22b-cf855026e326` | Mn8Ga5 | cubic | I-43m (217) | -43m | mp-1194466 | 3 | fit | no |
| 18 | `05f1e3e2-a031-4b75-b5e9-2ebcdb3ab89a` | Zr6Ni23 | cubic | Fm-3m (225) | m-3m | mp-1194271 | 3 | fit | no |
| 19 | `0619bd36-9a94-4c24-971f-909899bcc56b` | SrP2 | monoclinic | P21/c (14) | 2/m | mp-1105302 | 3 | held out | no |
| 20 | `0637dad1-5d03-470a-b693-166b0f3c53bf` | In2CuTe3Br | triclinic | P1 (1) | 1 | mp-1224103 | 3 | fit | V1 held-out list |
| 21 | `0659cd7b-a73f-4afc-acba-c5e8ad915e08` | NaCl3 | orthorhombic | Pnma (62) | mmm | mp-1189265 | 3 | fit | no |
| 22 | `06f3c795-30ce-4762-b05d-1eab8c3b9ac7` | NaHF2 | monoclinic | C2 (5) | 2 | mp-1179886 | 3 | fit | yes |
| 23 | `07240608-109d-4fae-8ac0-79e31609dda1` | BaMgV2CuO8 | orthorhombic | Iba2 (45) | mm2 | mp-1228071 | 3 | held out | no |
| 24 | `072a4f00-fd22-4d9f-a195-b1b4446e6cfd` | Be3Si3(MoO6)2 | monoclinic | P21/c (14) | 2/m | mp-1265872 | 3 | fit | no |
| 25 | `0757c296-192e-44d8-bec3-0bf7e5e8a8b6` | LiMnF3 | trigonal* | P3 (143) | 3 | mp-758779 | 3 | held out | no |
| 26 | `084c0291-f6c0-4a3c-b8e9-f84d615feca8` | Ho6Mn4Al43 | hexagonal | P63/mcm (193) | 6/mmm | mp-1212458 | 3 | held out | no |
| 27 | `084f1552-f266-42ac-9f76-ba9978201a86` | CrBiO4 | tetragonal | I41/amd (141) | 4/mmm | mp-775434 | 3 | fit | no |
| 28 | `0853fce4-8ea1-4738-870d-0359b275db55` | Ta11(SiSe4)2 | orthorhombic | Pnnm (58) | mmm | mp-1208587 | 3 | fit | no |
| 29 | `08570bfc-8883-421f-93b5-7bd83c5d1e4b` | GaPd | trigonal | R-3m (166) | -3m | mp-1224802 | 3 | fit | yes |
| 30 | `0891936e-a018-426d-80f1-139fc9860c97` | CeUB8 | orthorhombic | Cmmm (65) | mmm | mp-1226540 | 3 | fit | no |
| 31 | `08aff940-2225-4b7a-9e4a-8a873cd62541` | HfSiOs | hexagonal | P-62m (189) | -6m2 | mp-1079323 | 3 | fit | no |
| 32 | `091332fd-46a5-4d86-881c-52e3c3811ba1` | Zr2N2O | triclinic | P1 (1) | 1 | mp-775849 | 3 | held out | no |
| 33 | `0930ce6b-9aec-4f09-a242-f4f5847b6734` | Mg30AlCuO32 | tetragonal | P4/mmm (123) | 4/mmm | mp-1038310 | 1 | held out | no |

\* Crystal 25: the row gives the catalog phase. Second assignment, corrected-structure manifest: triclinic, P1 (1), point group 1.
