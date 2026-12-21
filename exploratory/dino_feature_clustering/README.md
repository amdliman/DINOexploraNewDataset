> This folder is a copy of an analysis that was run outside this repository, on a separate machine. The paths
> below are that machine's. Start with [REPORT.md](REPORT.md).

# DINO patch-token features vs diffraction physics

Reduces the `[B, 384, 16, 16]` patch-token features of DINOv3 ViT-S/16 to a low-dimensional space, clusters them,
and checks the clusters against what is physically in each 4D-STEM diffraction frame. The result is a set of
interactive pages in `outputs/html/`.

This folder is independent of the `DINOexploraNewDataset` clone. It reads that repository's `a7.py` for the
Bragg-center labels and copies its preprocessing constants, and writes nothing into it.

A running log of what each task found is in `notes/FINDINGS.md`.

## Inputs

| Input | Location |
|---|---|
| Diffraction frames | `/opt/dlami/nvme/unrotated_h5_000001-000100/` (100 files, 2,500 frames; instance storage) |
| Encoder | `timm/vit_small_patch16_dinov3.lvd1689m` from the Hugging Face hub (pretrained, not fine-tuned) |
| Labelling rule | `/mnt/data/DINOexploraNewDataset/src/dinoexplora_pilot/a7.py` |

## Steps

```bash
cd /mnt/data/dino_feature_clustering
/mnt/data/envs/py4dstem/bin/python scripts/01_labels.py       # Bragg centers and frame metadata (needs py4DSTEM)
HF_HOME=/mnt/data/hf_cache .venv/bin/python scripts/02_extract.py   # patch tokens of blocks 2, 5, 8, 11 (CPU)
.venv/bin/python scripts/03_analyze.py                         # PCA, k-means, UMAP, scores, controls
.venv/bin/python scripts/05_strong_centres.py                  # optional: read-out for the strongest centres only
.venv/bin/python scripts/07_neighbours.py                      # frame neighbours, standardization, block combinations
.venv/bin/python scripts/08_readouts.py                        # linear read-outs with a full position control
.venv/bin/python scripts/04_html.py                            # interactive pages (adds the step-5 table if present)
.venv/bin/python scripts/09_variant.py                         # optional: same analysis for blocks 2 + 5 + 8 + 11 together
.venv/bin/python scripts/04_html.py --variant b2_5_8_11        # its pages, in outputs/html/b2_5_8_11/
.venv/bin/python scripts/10_physics.py                         # physical quantities per patch; which reduction explains them
.venv/bin/python scripts/11_aligned.py                         # the physics-aligned reduction for every patch
.venv/bin/python scripts/04_html.py --variant physics          # its pages, in outputs/html/physics/
.venv/bin/python scripts/04_html.py                            # again: adds compare.html and the new colourings
.venv/bin/python scripts/12_map_neighbours.py                  # do neighbours in the 2-D maps show similar images?
HF_HOME=/mnt/data/hf_cache .venv/bin/python scripts/13_extract_all.py   # tokens of all twelve blocks
.venv/bin/python scripts/14_blocks.py                          # which blocks, alone or combined, are best (about 40 min)
.venv/bin/python scripts/15_conditions.py                      # centre and intensity read-outs by condition (about 3 min)
.venv/bin/python scripts/16_umap_blocks.py                     # UMAP maps for the best centre block sets (about 40 min)
.venv/bin/python scripts/18_crystals.py                        # crystal structure of each crystal, where it can be found
.venv/bin/python scripts/17_umap_interactive.py                # interactive page for those maps (seconds; reads the saved maps)
.venv/bin/python scripts/20_structure_neighbours.py            # do frames of crystals with the same structure sit together? (1 min)
.venv/bin/python scripts/19_findings_page.py                   # charts of the findings of steps 16 to 20
.venv/bin/python scripts/04_html.py                            # again: adds blocks.html
node scripts/browser/test_pages.js                             # optional: drives every page in headless Chromium
node scripts/browser/make_figures.js                           # static figures for the report
.venv/bin/python scripts/06_report.py                          # review bundle: REPORT.md, figures, results, scripts
```

The two `node` scripts need Playwright with its headless Chromium (`npm install playwright`,
`npx playwright install chromium-headless-shell`) and have this machine's paths written into them.

| Step | Output |
|---|---|
| 1 | `outputs/labels.npz` |
| 2 | `outputs/features/tokens_b{02,05,08,11}.npy`, `cls.npy`, `window.npy` |
| 3 | `outputs/analysis/metrics.json`, `patch.npz`, `frame.npz`, `split.npz` |
| 5 | `outputs/analysis/metrics_strong.json` |
| 7 | `outputs/analysis/metrics_neighbours.json` |
| 8 | `outputs/analysis/metrics_readouts.json` |
| 9 | `outputs/analysis/b2_5_8_11/` |
| 10 | `outputs/analysis/physics_targets.npz`, `metrics_physics.json` |
| 11 | `outputs/analysis/physics/` |
| 12 | `outputs/analysis/metrics_maps.json` |
| 13 | `outputs/features/tokens_b00.npy` to `tokens_b11.npy`, `cls_blocks.npy` |
| 14 | `outputs/analysis/metrics_blocks.json` |
| 15 | `outputs/analysis/metrics_conditions.json` |
| 16 | `outputs/analysis/metrics_umap_blocks.json`, `umap_blocks.npz`, `outputs/html/umap_blocks.html` |
| 18 | `outputs/crystals.csv` |
| 17 | `outputs/html/umap_interactive.html`, `outputs/html/data/umapi_*.js` |
| 20 | `outputs/analysis/metrics_structure.json` |
| 19 | `outputs/html/findings.html` |
| 4 | `outputs/html/` |
| figures | `outputs/figures/` |
| 6 | `review/` |

## Viewing the pages

The `outputs/html/` folder opens straight from disk; keep `img/` and `data/` next to the pages. From a laptop:

```bash
# on this machine
cd /mnt/data/dino_feature_clustering/outputs/html && python3 -m http.server 8000
# on the laptop
ssh -L 8000:localhost:8000 <this-host>      # then open http://localhost:8000
```

## Method

- **Preprocessing:** fixed log window, three identical channels, ImageNet normalization (the repository's rule).
- **Features:** each block's patch tokens after the final LayerNorm, CLS and register tokens removed.
- **Split:** 10 of the 34 crystals are held out. PCA and k-means are fitted on the other 24 and applied to all.
- **Clustering:** k-means in PCA space (50 dimensions for patches, 20 for frames). UMAP is for the pictures only.
- **Controls:** the same pipeline on the raw pixels of each patch, and on the patch position alone.
- **Scores:** linear read-outs on standardized features (step 8, the ones to rely on), nearest-neighbour read-outs
  in the full feature space (steps 3 and 5, which depend on feature scale), and cluster-versus-label agreement.

## Limits

- The encoder is the timm port of the pretrained ViT-S/16. It was not compared with the official checkpoint, which
  is gated, and the repository's fine-tuned encoders are not on this machine.
- The convergence angle is inferred from the probe size (1, 2 or 4 mrad nominal); it is not stored in the files.
- Crystal structure metadata (space group, composition) is not in the diffraction files. `18_crystals.py` collects it
  into `outputs/crystals.csv` from `metadata/catalog_structures.md` (the catalog phase of all 34 crystals, from the
  Stage 1 specimen table of the DINOexploraNewDataset pipeline), and cross-checks the dataset's own
  `<crystal folder>/simulation_dataframe.pkl` and the repository's tracked text where they have the crystal. The
  archives used here were packed without the pkl files.
