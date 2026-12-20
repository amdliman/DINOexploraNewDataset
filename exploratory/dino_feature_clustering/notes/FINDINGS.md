# Findings log

One entry per finished task, newest last. Each entry says what was done, what was found, and where the numbers are.
Everything uses the pretrained DINOv3 ViT-S/16 (timm `vit_small_patch16_dinov3.lvd1689m`), frozen, on 2,500 clean
simulated 4D-STEM frames (34 crystals, three convergence angles, 25 thicknesses). Unless stated, scores are on
crystals held out of every fit.

Paths are relative to `/mnt/data/dino_feature_clustering/`.

---

## 1. First analysis: reduce, cluster and map block-2 patch tokens

**Done.** Block-2 patch tokens `[B, 384, 16, 16]` reduced with PCA, clustered with k-means, drawn with UMAP; scored
against Bragg centres (rule A7 on `dataPots`), intensity, position, angle, thickness. Interactive pages built.

**Found.**
- Patch clusters follow brightness and position. With 12 clusters: 79% of patch intensity, 53% of radius, 12% of
  the Bragg centre count.
- Frame features follow convergence angle (0.97 accuracy) and thickness (R² 0.91).
- The same crystal at another convergence angle is not nearby (3%, chance 3%).

**Files.** `scripts/01_labels.py` to `04_html.py`; `outputs/analysis/metrics.json`; pages in `outputs/html/`.

## 2. Correction: nearest-neighbour read-outs were misleading

**Done.** Rechecked the patch-level read-outs with a linear read-out on standardized features and a full position
control (one indicator per patch position), over five crystal splits.

**Found.**
- In block 2, five of the 384 features carry about 90% of the variance, so unscaled distances reflect mostly those.
- The first position control (15 neighbours) understated position. Position alone predicts the strong-centre count
  with R² 0.51; block-2 tokens give 0.50 and add 0.03 on top.
- Where a strong centre sits inside its patch **is** readable from block 2: R² 0.26 (row) and 0.22 (column). The first
  version of the report said "barely".

**Files.** `scripts/08_readouts.py`; `outputs/analysis/metrics_readouts.json`.

## 3. Do similar frames sit together, and does standardizing matter

**Done.** Frame-level study over five splits: full space, PCA, UMAP; with and without standardizing; block
combinations from blocks 2, 5, 8, 11 and the CLS token.

**Found.**
- Standardizing matters for early blocks: block 2 after PCA goes from 36% to 54% of pixel neighbours kept.
- Each reduction loses neighbourhoods: standardized CLS keeps 71% in 384 dimensions, 66% after PCA to 20, 57% after
  UMAP to 2.
- Combining blocks helps a little before reduction (block 2 + CLS 75% against CLS 71%) and not after PCA to 20.

**Files.** `scripts/07_neighbours.py`; `outputs/analysis/metrics_neighbours.json`.

## 4. Fused blocks 2 + 5 + 8 + 11

**Done.** Same pages for the four blocks concatenated and standardized (`outputs/html/b2_5_8_11/`).

**Found.** At 12 clusters: intensity 63%, radius 64%, centre count 16%; 40% of patches fall in the cluster most
common at their position, against 60% for block 2. Clusters form nested regions that follow the pattern.

**Files.** `scripts/09_variant.py`; `outputs/analysis/b2_5_8_11/`.

## 5. Physical quantities and the physics-aligned reduction

**Done.** Thirteen physical quantities per patch, built from the simulation files. `dataPots` squared and blurred by
the probe is the kinematic pattern; comparing it with the measured frame gives the scattered fraction and the
agreement with the kinematic pattern. A supervised reduction (ridge regression onto the thirteen quantities,
fitted on the fit crystals) was compared with PCA.

**Found.**
- The dynamical transition is captured: scattered fraction 7% at 20 Å and 75% at 500 Å; agreement with the
  kinematic pattern 0.89 at 20 Å and 0.50 at 500 Å.
- Share explained by 12 clusters, first pages → physics-aligned four blocks: thickness 5% → 60%, scattered fraction
  2% → 50%, overlapping disks 23% → 57%, disk overlap 35% → 56%, radius 54% → 78%, centre count 12% → 24%.
- Standardizing and fusing four blocks with plain PCA, no labels, already gives thickness 49%.
- Patch position alone still explains radius, centre counts, kinematic intensity and the excess over kinematic
  better than any feature set. The excess over kinematic is therefore a weak indicator of double scattering, and
  it cannot be separated from thermal diffuse scattering.

**Files.** `scripts/10_physics.py`, `11_aligned.py`; `outputs/analysis/physics_targets.npz`, `metrics_physics.json`,
`physics/`; pages `outputs/html/physics/` and `outputs/html/compare.html`.

## 6. Do neighbours in the 2-D maps show similar images

**Done.** Scored the UMAP maps the pages draw; added a click-for-neighbours gallery to the frames and patches pages.

**Found.**
- Frames, pixel neighbours kept in the 2-D map: block 2 22%, fused four blocks 44%, fused plus CLS 48%, CLS 56%.
- Nearest frame in every map shares the convergence angle (99% or more) and is typically the next thickness step.
- Patches: neighbours share physical context (angle, radius, thickness), not raw pixel appearance (about 1%).

**Files.** `scripts/12_map_neighbours.py`; `outputs/analysis/metrics_maps.json`.

## 7. All twelve blocks: which to read, alone or combined

**Done.** Extracted blocks 0 to 11 and the CLS token after each. Patch level: every combination of one, two or three
blocks (298), forward selection to eight, and all twelve; ridge penalty chosen inside the fit crystals for every
combination; three splits. Frame level: every combination of one, two or three of 24 parts (2,324), forward
selection to eight.

**Found, patch level (R², three splits).**

| Block | Bragg position | Bragg content | Scattering |
|---|---:|---:|---:|
| 0 | 0.16 | 0.44 | 0.46 |
| 1 | 0.19 | 0.47 | 0.59 |
| 2 | 0.23 | 0.50 | 0.62 |
| 3 | 0.25 | 0.50 | 0.63 |
| 4 | 0.23 | 0.50 | 0.64 |
| 5 | 0.16 | 0.51 | 0.64 |
| 6 | 0.08 | 0.51 | 0.65 |
| 7 | 0.06 | 0.51 | 0.65 |
| 8 | 0.05 | 0.51 | 0.65 |
| 9 | 0.04 | 0.51 | 0.65 |
| 10 | 0.04 | 0.52 | 0.65 |
| 11 | 0.04 | 0.54 | 0.71 |
| Position only | −0.08 | 0.32 | 0.24 |

- **Bragg spot position: blocks 2 + 3 + 4 together are best (0.266)**; the best pair is 2 + 3 (0.260) and the best
  single block is block 3 (0.247). Adding further blocks lowers it (all twelve: 0.253). The spread between splits
  is large (block 3: 0.21 to 0.30), so the gain from combining is small.
- For blocks 2 + 3 + 4 the row offset is read with R² 0.31 and the column offset with 0.22.
- Position information peaks at block 3 and is nearly gone by block 6. Blocks 0 and 1 hold less than blocks 2 to 4.
- Bragg content and scattering improve with depth and with more blocks: all twelve give 0.61 and 0.76.
- Overall: block 3 alone 0.46; 3 + 11 0.51; 2 + 3 + 11 0.52; all twelve 0.54.
- The four blocks used earlier (2, 5, 8, 11) were chosen before this search and were not scored together in it.
  Three of them, 2 + 5 + 8, give 0.24 on Bragg position against 0.27 for 2 + 3 + 4, and 0.50 overall against 0.52
  for 2 + 3 + 11.

**Found, frame level.**
- Similar frames kept as neighbours: mean of block 0 with the final CLS token 80% (previous best 75%).
- Same crystal at another angle: mean of blocks 5 and 7 with the CLS of block 9, 39% (previous best 34%).
- Thickness: R² 0.95 from the mean of block 5 alone.

**Files.** `scripts/13_extract_all.py`, `14_blocks.py`; `outputs/analysis/metrics_blocks.json`; page
`outputs/html/blocks.html`.

---

## Standing limits

- Pretrained encoder only. The repo's fine-tuned encoders were not available, so nothing here says whether SSL
  adaptation changes these results.
- 34 crystals, clean frames, one simulated source. Read-outs are linear; a real detection head was not trained.
- Reserved data: crystal `0637dad1` is on the repo's V1 held-out list; of the 200 crystals downloaded, four are.
  Iman has not yet said which crystals may be used.
- Convergence angle is inferred from the probe size. Crystal means the archive folder.

## What is pushed

- Pull request `amdliman/DINOexploraNewDataset#1` and the public pages show the **first version** (entry 1 only),
  including the patch-level statement that entry 2 corrects.
- Entries 2 to 7 are committed locally on branch `exploratory/dino-feature-clustering` and in `pages_site/`, waiting
  for a go-ahead to push.
