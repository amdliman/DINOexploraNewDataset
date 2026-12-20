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
2. **A token tells how many strong spots its patch holds, but barely where they are.** For the strongest
   10% of centers per frame, nearest neighbors in token space recover the count with
   R² 0.50, against 0.24 from the patch's raw pixels and
   0.18 from position alone. The position of a single strong center inside its patch
   is recovered with R² 0.07 (row) and 0.17 (column).
3. **Over all labeled centers, tokens add nothing beyond position.** Count R² is 0.22 from
   tokens and 0.23 from position alone. Most labeled centers come from the potential and are
   faint in the measured frame.
4. **Frame-level features follow convergence angle and thickness.** From the mean block-2 token, held-out angle
   accuracy is 0.97 and thickness R² is 0.91; pooled
   raw pixels give 0.90 and 0.37.
5. **Crystal identity does not carry across convergence angles.** The nearest frame is the same crystal
   77% of the time, but among frames at another angle only
   3% (chance 3%). The CLS token reaches
   22%.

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

### What one token predicts, all labeled centers

| Features | Number of centers (R²) | Has a center (balanced acc.) | Row offset in patch (R²) | Column offset in patch (R²) | Patch intensity (R²) | Radius (R²) | Angle (acc.) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DINO block 2 | 0.223 | 0.515 | -0.081 | -0.042 | 0.972 | 0.926 | 0.827 |
| raw pixels | 0.047 | 0.505 | -0.059 | -0.056 | 0.996 | 0.336 | 0.464 |
| position only | 0.234 | 0.538 | -0.115 | -0.109 | 0.393 | 1.000 | 0.331 |

The offset columns use the 5,237 held-out test tokens that hold exactly one center.

### What one token predicts, strongest centers only

The strongest 10% of each frame's centers by the rule's strength `I_G`.
11.1% of held-out patches hold one. The offset columns use
1,377 test tokens, so they are the least certain numbers here.

| Features | Number of strong centers (R²) | Has a strong center (balanced acc.) | Row offset in patch (R²) | Column offset in patch (R²) |
| :--- | ---: | ---: | ---: | ---: |
| DINO block 2 | 0.498 | 0.796 | 0.066 | 0.168 |
| DINO block 11 | 0.529 | 0.783 | -0.055 | 0.103 |
| raw pixels | 0.245 | 0.624 | 0.143 | 0.156 |
| position only | 0.183 | 0.799 | -0.374 | -0.230 |

Position alone predicts whether a patch has a strong center as well as the token does, because strong centers sit
near the pattern center (median radius 34 px, against 85 px for all centers). The token's
advantage is in the count.

### By transformer block (all labeled centers)

| Block | Number of centers (R²) | Patch intensity (R²) | Radius (R²) | Angle (acc.) | Row offset (R²) | Column offset (R²) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| block 2 | 0.223 | 0.972 | 0.926 | 0.827 | -0.081 | -0.042 |
| block 5 | 0.268 | 0.959 | 0.939 | 0.840 | -0.079 | -0.049 |
| block 8 | 0.286 | 0.910 | 0.959 | 0.809 | -0.090 | -0.057 |
| block 11 | 0.366 | 0.879 | 0.939 | 0.935 | -0.099 | -0.092 |

The count R² rises with depth while intensity R² falls. This is a nearest-neighbor count read-out, not the linear
2-pixel localization of the registered studies, so it does not contradict the finding that block 2 serves the
detection head best.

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

## Relation to the registered results

- The weak sub-patch position signal (R² at most 0.17) points the
  same way as Stage 2B (`PRIORITIZE_READOUT`: maxima tied to the token grid) and the half-patch shift losses of
  Stage 3C-M.
- The strong position and angle content of the tokens fits the Stage 3C result that a wrong-frame control matched
  the hybrid's gain through angle, depth and acquisition cues.
- Nothing here bears on the physical-SSL versus original comparison, which needs the archived encoders.

## Limits

- Nearest-neighbor read-outs are a coarse probe. A low score shows the information is not close to the surface,
  not that it is absent.
- One seed, one split of 34 crystals, clean frames only, one simulated data source.
- Cluster agreement depends on k; the tables for k = 5 to 20 are in `results/metrics.json`.
- UMAP distorts distances. Two neighbor settings (15 and 50) were run;
  the figures use 15.
- The crystal label is the archive folder. Space group and composition were not available.

## Reproduce

See `README.md`. The five scripts in `scripts/` run in order on CPU; feature extraction took about seven minutes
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
