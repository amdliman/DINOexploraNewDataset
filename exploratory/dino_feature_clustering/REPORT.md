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
- The crystal label is the archive folder. Space group and composition were not available.

## Reproduce

See `README.md`. The scripts in `scripts/` run in order on CPU; feature extraction took about seven minutes
and the analysis about thirteen on four cores. The interactive pages (67 MB with the frame images) are built by
`scripts/04_html.py` and are not in this folder.

## Appendix: crystals used

| # | Crystal (archive folder) | Files | Role here | Named in repository |
| :--- | ---: | ---: | ---: | ---: |
| 0 | `003a8d21-79d0-47bc-8865-30a20b06b8e3` | 3 | fit | no |
| 1 | `00b75a97-8e0c-4780-8395-ed8f23b0a9f7` | 3 | fit | no |
| 2 | `00fa9deb-c82f-4a5d-9610-03d57303d901` | 3 | held out | no |
| 3 | `01332155-1c1b-4eee-9587-f39d587ea7bc` | 3 | fit | no |
| 4 | `01455b48-084c-468f-a04b-e3d859cd32cd` | 3 | held out | no |
| 5 | `015d53e0-89a8-4344-b418-7f678586ce74` | 3 | fit | no |
| 6 | `01612794-2720-4a1d-963c-6d9c2622a149` | 3 | fit | no |
| 7 | `01d19623-f729-4c66-bbe4-cbda8dae052d` | 3 | fit | no |
| 8 | `01ea7588-1916-47d7-a9e2-62d9dd3cccad` | 3 | fit | no |
| 9 | `01ef6eec-71f3-498b-961a-1ca2758d1c90` | 3 | fit | no |
| 10 | `034fd6e0-e789-4b53-82f9-3244659928eb` | 3 | held out | no |
| 11 | `037cdc8f-49c3-4c0d-b9a2-4e12c908001d` | 3 | held out | no |
| 12 | `039ec774-a031-4ad8-a133-5e08b70eab05` | 3 | fit | no |
| 13 | `047861f7-2733-425c-a19d-5b1f6a3e0a7b` | 3 | fit | no |
| 14 | `04a6f2c1-f9ff-4994-9ad8-7e99e701b76c` | 3 | fit | no |
| 15 | `04fd64a6-ac13-4055-9c96-734dd3b1c726` | 3 | fit | no |
| 16 | `054903ca-f968-4b39-b520-db2c2bf3c3a1` | 3 | fit | yes |
| 17 | `0576692f-a212-4af8-a22b-cf855026e326` | 3 | fit | no |
| 18 | `05f1e3e2-a031-4b75-b5e9-2ebcdb3ab89a` | 3 | fit | no |
| 19 | `0619bd36-9a94-4c24-971f-909899bcc56b` | 3 | held out | no |
| 20 | `0637dad1-5d03-470a-b693-166b0f3c53bf` | 3 | fit | V1 held-out list |
| 21 | `0659cd7b-a73f-4afc-acba-c5e8ad915e08` | 3 | fit | no |
| 22 | `06f3c795-30ce-4762-b05d-1eab8c3b9ac7` | 3 | fit | yes |
| 23 | `07240608-109d-4fae-8ac0-79e31609dda1` | 3 | held out | no |
| 24 | `072a4f00-fd22-4d9f-a195-b1b4446e6cfd` | 3 | fit | no |
| 25 | `0757c296-192e-44d8-bec3-0bf7e5e8a8b6` | 3 | held out | no |
| 26 | `084c0291-f6c0-4a3c-b8e9-f84d615feca8` | 3 | held out | no |
| 27 | `084f1552-f266-42ac-9f76-ba9978201a86` | 3 | fit | no |
| 28 | `0853fce4-8ea1-4738-870d-0359b275db55` | 3 | fit | no |
| 29 | `08570bfc-8883-421f-93b5-7bd83c5d1e4b` | 3 | fit | yes |
| 30 | `0891936e-a018-426d-80f1-139fc9860c97` | 3 | fit | no |
| 31 | `08aff940-2225-4b7a-9e4a-8a873cd62541` | 3 | fit | no |
| 32 | `091332fd-46a5-4d86-881c-52e3c3811ba1` | 3 | held out | no |
| 33 | `0930ce6b-9aec-4f09-a242-f4f5847b6734` | 1 | held out | no |
