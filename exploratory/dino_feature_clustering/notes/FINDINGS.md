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

## 8. Centre position and intensity read-outs, scored by condition

**Done.** The step-14 read-out (ridge, penalty chosen inside the fit crystals, same three splits) was scored
separately in bins of the held-out patches, for the patches that hold exactly one strong centre (51,556 patches;
about 12,400 held out per split). Twenty-one block sets: the twelve single blocks, 0+1+2, 2+3, 2+3+4, 2+3+8, 3+11,
2+3+11, 2+3+4+11, 1+2+3+4+7+10+11 and all twelve. Bins: convergence angle, thickness, kinematic agreement and
scattered fraction of the frame, excess over kinematic and disk overlap of the patch. The fit is never split, only
the scoring. On all held-out patches the script reproduces step 14 (largest R² difference 1e-7).

**Found, centre position (R², mean of row and column; error in px for row and column together).**

| Condition | Block 3 | 2+3+4 | All twelve | Error of 2+3+4 | Error of a constant |
|---|---:|---:|---:|---:|---:|
| All held-out patches | 0.25 | 0.27 | 0.25 | 5.28 | 6.18 |
| 1 mrad | 0.29 | 0.30 | 0.29 | 5.14 | 6.17 |
| 2 mrad | 0.27 | 0.29 | 0.27 | 5.16 | 6.14 |
| 4 mrad | 0.19 | 0.21 | 0.20 | 5.53 | 6.23 |
| Thickness 20–160 Å | 0.33 | 0.35 | 0.34 | 4.99 | 6.22 |
| Thickness 180–340 Å | 0.22 | 0.23 | 0.22 | 5.39 | 6.18 |
| Thickness 360–500 Å | 0.20 | 0.22 | 0.20 | 5.44 | 6.15 |
| Near kinematic (agreement ≥ 0.71) | 0.41 | 0.44 | 0.41 | 4.63 | 6.20 |
| Middle (0.54 to 0.71) | 0.21 | 0.23 | 0.21 | 5.47 | 6.23 |
| Dynamical (agreement < 0.54) | 0.07 | 0.08 | 0.10 | 5.82 | 6.09 |
| No disk overlap | 0.31 | 0.34 | 0.33 | 5.08 | 6.25 |
| Overlap up to a quarter of the patch | 0.11 | 0.11 | 0.10 | 5.82 | 6.20 |
| Overlap above a quarter | 0.08 | 0.09 | 0.06 | 5.54 | 5.84 |
| 4 mrad, no overlap | 0.33 | 0.35 | 0.37 | 5.43 | 6.75 |
| 4 mrad, overlap above a quarter | 0.08 | 0.09 | 0.06 | 5.54 | 5.84 |

- **The best blocks do not change with the condition.** Blocks 2 + 3 + 4 are best or within 0.023 of the best
  set in every bin, and block 3 is the best single block in 20 of the 22 bins (block 4 in the other two). Block 11 alone is below 0.11 everywhere.
- **The condition matters far more than the block set.** The read-out goes from 0.44 on near-kinematic frames to
  0.08 on dynamical frames, from 0.35 on thin to 0.22 on thick, and from 0.34 without disk overlap to 0.09 with it.
  All three splits agree on the direction of each.
- **The drop at 4 mrad is the overlap.** 4 mrad patches without overlap score 0.35 to 0.37, as high as 1 mrad.
- On dynamical frames and on patches below the kinematic intensity, wider sets score a little higher
  (1+2+3+4+7+10+11: 0.11 against 0.08), but every set is near zero there.
- Differences between block sets inside a bin (0.01 to 0.03) are smaller than the spread between splits (for
  2+3+4 on all patches: 0.24 to 0.32; in the overlap bins 0.02 to 0.25), so the ranking of the top sets is not
  established. The condition effects are.
- **The centre is not located well in any condition.** The best case is 4.6 px against 6.2 px for a constant
  guess, inside a 16 px patch.

**Found, intensity (mean of the model input in the patch).**
- Blocks 0 + 1 + 2 and all twelve give R² 0.997 or more in every bin except 1 mrad (0.988 and 0.989); block 0
  alone gives 0.99 except at 1 mrad (0.96).
- Single later blocks lose it for small disks: at 1 mrad block 3 gives 0.85 and block 11 gives 0.75.
- This target is the brightness of the patch, not the integrated intensity of a disk, and no position control was
  run for it here.

**Limits.** Thickness, scattered fraction and kinematic agreement are correlated (agreement against thickness:
−0.62), and overlap is tied to the convergence angle, so the bins are not independent effects. The excess over
kinematic cannot separate double scattering from thermal diffuse scattering (entry 5).

**Files.** `scripts/15_conditions.py`; `outputs/analysis/metrics_conditions.json`, `conditions_run.log`. In the
report and the pushed branch (finding 9); not in the pages.

## 9. UMAP maps for the block sets that read the Bragg centre best

**Done.** Maps redrawn for block 3, 2+3, 2+3+4, 2+3+8, 2+3+4+8 (best for the centre in entry 7), 1+2+3+4+7+10+11
(best on dynamical frames in entry 8), all twelve, and 2+5+8+11 (the set the pages draw) under the same settings.
Tokens standardized, PCA to 50 dimensions, UMAP with 15 neighbours and min_dist 0.1, Euclidean and cosine distance,
three seeds each. Three populations: the 40,000 patches the pages draw, 20,000 patches with exactly one strong
centre, and the 2,500 frames (mean token of the set; also the mean of block 0 with the final CLS token, and the
final CLS token). 162 maps. For 2+3+4 also 50 neighbours, min_dist 0.0 and 0.5. 2+3+4+7 and 2+3+7 were left out:
they score within 0.002 of 2+3+4+8 and 2+3+8 in entry 7.

**Found, centre position.** Offset of the centre in its patch predicted from the 15 nearest patches of the fit
crystals, scored on held-out crystals (R², mean of row and column, three splits). A map with no information scores
about −0.07.

| Block set | Linear read-out | Neighbours, full features | Neighbours, 50 dims | 2-D map, Euclidean | 2-D map, cosine |
|---|---:|---:|---:|---:|---:|
| 3 | 0.25 | 0.19 | 0.18 | −0.02 | −0.01 |
| 2+3 | 0.26 | 0.20 | 0.19 | 0.02 | 0.03 |
| 2+3+4 | 0.27 | 0.20 | 0.19 | 0.03 | 0.03 |
| 2+3+8 | 0.26 | 0.19 | 0.20 | −0.00 | 0.04 |
| 2+3+4+8 | 0.26 | 0.19 | 0.19 | 0.03 | 0.05 |
| 1+2+3+4+7+10+11 | 0.26 | 0.18 | 0.18 | 0.00 | 0.04 |
| All twelve | 0.25 | 0.15 | 0.14 | −0.05 | −0.02 |
| 2+5+8+11 (pages) | not scored | 0.12 | 0.12 | −0.08 | −0.10 |

- **The block choice matters for neighbourhoods.** Nearest neighbours in the features of the early-block sets
  predict the offset with 0.18 to 0.20, against 0.12 for the pages' set and 0.15 for all twelve.
- **PCA to 50 dimensions keeps it; UMAP to 2-D loses it.** The best map (2+3+4+8, cosine) scores 0.05, and the maps
  of the pages' set are at the no-information level. No 2-D map shows where a Bragg centre sits.
- Cosine distance gives the higher map score in seven of the eight sets, clearly so for 2+3+8 (0.04 to 0.05 over
  seeds against −0.01 to 0.01) and 1+2+3+4+7+10+11.

**Found, how far the maps can be trusted** (share of a point's 10 nearest that stay among its 10 nearest in the map).

| Maps of | Feature-space neighbours kept | Pixel neighbours kept | Shared by two seeds |
|---|---:|---:|---:|
| Sampled patches (40,000) | 4% to 8% | 1% to 2% | 9% to 26% |
| One strong centre (20,000) | 17% to 26% | not scored | 20% to 39% |
| Frames (2,500) | 62% to 73% | 51% to 67% | 77% to 83% |

- **Patch maps are reliable only at coarse scale.** Two seeds agree on few of a patch's neighbours. Coarse structure
  holds: the nearest point shares the convergence angle 58% to 74% of the time, and its radius differs by 14 to
  19 px against 41 px for a random patch.
- **Frame maps hold up much better, and cosine beats Euclidean on all ten frame descriptions** (1 to 6 points more
  pixel neighbours kept).
- **Best frame map:** mean of block 0 with the final CLS token, cosine: 67% of pixel neighbours kept, nearest frame
  is the same crystal 85% of the time. The best frame map on the pages kept 56%.
- **Settings (2+3+4):** min_dist 0.0 keeps slightly more feature neighbours (5.4% against 4.5% on sampled patches);
  50 neighbours (3.3%) and min_dist 0.5 (2.6%) keep fewer.

**Limits.** One sample of patches. PCA is fitted on the mapped points. Every map is fitted on all crystals. The
page draws seed 0 only.

**Files.** `scripts/16_umap_blocks.py`; `outputs/analysis/metrics_umap_blocks.json`, `umap_blocks.npz` (the maps),
`umap_blocks_run.log`; page `outputs/html/umap_blocks.html` (static images; the first interactive version lost its
WebGL plots with nine figures on one page); figures `outputs/figures/umap_blocks_*.png`.

## 10. Interactive page for the UMAP maps

**Done.** `outputs/html/umap_interactive.html` draws the saved step-16 maps (no recomputation) as one Plotly plot at a
time. Menus: points (frames, one-strong-centre patches, sampled patches), block set, distance, seed, colouring. Hover
shows the frame (patch outlined, centre marked for patch maps); click lists the 8 nearest points in the map. Tested
in headless Chromium from disk: all three populations load, hover and click work, no console errors.

**Files.** `scripts/17_umap_interactive.py`; `outputs/html/data/umapi_*.js` (frames 0.8 MB, single centre 5.9 MB,
sampled 11 MB, loaded on demand). Not linked from the index.

## 11. Crystal structure labels: colourings and report appendix

*Superseded in part by entry 13: the structure of all 34 crystals is now known, from a catalog table.*

**Done.** `outputs/crystals.csv` holds formula, Materials Project ID, crystal system, space group and lattice for each
of the 34 crystals, where they can be found. `umap_interactive.html` gained two colourings (crystal system; lattice
from the space group, e.g. cubic F = fcc lattice, cubic I = bcc lattice) and shows formula, system and space group on
hover and in the crystal legend; crystals without an entry are grey. The report appendix gained formula, crystal
system, space group and Materials Project ID columns.

**Found.**
- The diffraction files hold no structure metadata. The simulation dataset keeps it in
  `<crystal folder>/simulation_dataframe.pkl` (47 columns: `mat_id`, `pretty_formula`, `space_group_number`,
  `space_group_symbol`, `space_group_system`, `probeSemiangle`, `rotation_type`, ...). The `unrotated_h5_*` archives
  were packed without it. 117 such files are on this machine (`/mnt/data/sim_diffraction_gdrive`,
  `/mnt/data/DINOV3/dinov3/dummy_data/selected_folders`): crystal 1 and 116 crystals outside the 34. All have the
  same columns and three rows that agree.
- Structure is known for 3 of the 34 crystals: crystal 1 (`00b75a97`) Co3(O2F)2, monoclinic, Cm (8), mp-780690, from
  its pkl; crystal 16 (`054903ca`) Cr5Ge3, tetragonal, mp-568324 and crystal 20 (`0637dad1`) In2CuTe3Br, triclinic,
  mp-1224103, from catalog rows in the repo's tracked text (no space group). The other 31 need the pkl files or
  Iman's catalog (`master_simulation.pkl` on Perlmutter).
- These are Materials Project compounds, so "fcc / bcc / hcp" fits few of them. In the 116 other crystals: 13
  triclinic, 19 monoclinic, 26 orthorhombic, 13 tetragonal, 17 trigonal, 8 hexagonal, 20 cubic (8 F, 5 I, 7 P).
- The stored `probeSemiangle` of crystal 1's three files is 1, 2 and 4 mrad, equal to the angle inferred from the
  probe size; the other 93 crystals on disk also use exactly 1, 2 and 4 mrad.

**Limits.** With 3 of 34 crystals labelled the colourings show almost nothing yet, and nothing is scored against
structure. No search of public copies of the dataset turned up the catalog.

**Files.** `scripts/18_crystals.py`, `17_umap_interactive.py`, `06_report.py`; `outputs/crystals.csv`. To add crystals:
put each pkl in `metadata/<crystal UUID>/`, then rerun steps 18, 17 and 6.

## 12. Findings in charts

*Chart 4 was replaced in entry 13 (the 34 analysed crystals), and a fifth chart was added.*

**Done.** `outputs/html/findings.html`: four Plotly charts of numbers already in `metrics_umap_blocks.json` and
`crystals.csv` (nothing recomputed). (1) Centre-offset R² per block set for the linear read-out, neighbours in the
full features, neighbours in 50 dimensions, and neighbours in the 2-D map with both distances. (2) Range of
neighbours kept and seed agreement for the three kinds of map. (3) The frame map of 2+3+4 (cosine, seed 0) with the
three crystals of known structure coloured. (4) Crystal systems and centering of the 116 other crystals of the
dataset that kept their metadata. Rendered in headless Chromium with no console errors.

**Found.** In the frame map, a crystal's frames sit in three separate places, one per convergence angle: the mean
distance between a crystal's angle groups is 14.8 map units against a spread of 0.85 inside one group.

**Files.** `scripts/19_findings_page.py`. Not linked from the index.

## 13. Catalog structures of all 34 crystals: checked, loaded, and compared with the frame maps

**Done.** The user supplied a table of the catalog phase of the 34 crystals (Materials Project ID, formula, crystal
system, space group, point group), made on Perlmutter from the Stage 1 specimen table and joined by folder UUID. It is
saved as `metadata/catalog_structures.md`. It was checked against everything available here, loaded into
`outputs/crystals.csv`, and the frame maps were scored against it.

**Found, the check.** No disagreement.
- The 34 folder UUIDs, their order and the fit / held-out roles equal the ones analysed.
- The three structures found earlier agree: crystal 1 with its `simulation_dataframe.pkl` (ID, formula, system, space
  group), crystals 16 and 20 with the catalog rows in the repo's tracked text (ID, formula, system).
- For all 34 rows the crystal system, the symbol and the point group follow from the space-group number (spglib 2.8.0).
- Not checkable here: the Materials Project ID, formula and space group of the other 31 rows against a second source.
  The specimen table is on Perlmutter and Materials Project was not queried.
- A look at the data (ad hoc, not in a script): the kinematic pattern of the thinnest frame rotated by 90° correlates
  0.98 to 1.00 with itself for all five cubic crystals and for the three primitive tetragonal ones (4, 15, 33). The
  four body-centred tetragonal crystals (5, 14, 16, 27) give 0.17 to 0.47, and no hexagonal or trigonal crystal is
  six-fold (at most 0.74), so the viewing direction is not always the principal axis and this cannot confirm those
  rows. Among the other crystals only CeUB8 (30, Cmmm) is near four-fold (0.96).
- Crystal 25 (LiMnF3) has two assignments: trigonal P3 in the catalog, triclinic P1 in the corrected-structure
  manifest. The catalog one is used and the other is recorded as a note.

**Found, the crystals.** 2 triclinic, 5 monoclinic, 8 orthorhombic, 7 tetragonal, 3 trigonal, 4 hexagonal, 5 cubic
(3 F-centred, 2 I-centred); 13 lattices. All are compounds; none is an elemental fcc, bcc or hcp metal.

**Found, structure against the frame maps** (20 maps: ten frame descriptions, two distances; mean of three seeds).
For each frame, the nearest frame of a different crystal at the same convergence angle:
- has the same crystal system in 20% to 29% of cases, against 14% with the labels shuffled among crystals (95th
  percentile 22%). Eight of the 20 maps are above the 95th percentile in all three seeds; the final CLS token is
  the clearest (28% and 29%).
- has the same lattice in 16% to 20% of cases, against 6% (95th percentile 12%), in every map.
- Three pairs of crystals give 59% to 76% of the same-lattice matches of a map. The most frequent pair in 19 of the
  20 maps is ScSn3 and BaTh3 (crystals 5 and 14, both I4/mmm).
- So the maps do not arrange frames by structure: in 71% to 80% of cases the nearest other crystal has a different
  crystal system. The signal above chance rests on a few similar pairs.

**Limits.** 34 crystals, few per class. Every map is fitted on all crystals. Only the 2-D maps were scored, not the
features, and no read-out of structure on held-out crystals was run.

**Files.** `metadata/catalog_structures.md`; `scripts/18_crystals.py` (reads the table and stops if two sources
disagree), `20_structure_neighbours.py`, `17_umap_interactive.py`, `19_findings_page.py`, `06_report.py`;
`outputs/crystals.csv`, `outputs/analysis/metrics_structure.json`. Pages `umap_interactive.html` (crystal system and
lattice colourings now cover every crystal) and `findings.html` (charts 3 to 5). Report: new section "Crystal
structure against the frame maps", finding 11, and structure columns in the appendix.

---

## Standing limits

- Pretrained encoder only. The repo's fine-tuned encoders were not available, so nothing here says whether SSL
  adaptation changes these results.
- 34 crystals, clean frames, one simulated source. Read-outs are linear; a real detection head was not trained.
- Reserved data: crystal `0637dad1` is on the repo's V1 held-out list; of the 200 crystals downloaded, four are.
  Iman has not yet said which crystals may be used.
- Convergence angle is inferred from the probe size (confirmed against the stored value for crystal 1 only, entry 11).
  Crystal means the archive folder.
- Crystal structure is the catalog phase from a table supplied by the user (entry 13). Three of the 34 rows could be
  checked against a second source here.

## What is pushed

- Entries 1 to 13 are pushed for Iman's review, on the user's go-ahead (1 to 9 on 20 December 2026, 10 to 13 on
  21 December 2026): branch `exploratory/dino-feature-clustering`, which is pull request
  `amdliman/DINOexploraNewDataset#1` (open, `amdliman` requested as reviewer), and the public pages
  (https://peymanaudioml.github.io/dino-feature-clustering/, with `blocks.html`, `compare.html`, `umap_blocks.html`,
  `umap_interactive.html` and `findings.html`).
- The pages' index does not link to `umap_blocks.html`, `umap_interactive.html` or `findings.html`; the address has to
  be typed or taken from the report.
- The pull request description still describes the first version only; it was not edited.
