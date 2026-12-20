"""Step 6. Assemble the review bundle: the written report with its numbers taken from the saved metrics.

    .venv/bin/python scripts/06_report.py

Writes ``review/``: ``REPORT.md``, ``README.md``, ``figures/``, ``results/`` and ``scripts/``. Every number in the
report is read from ``outputs/analysis/metrics.json`` and ``metrics_strong.json``. The figures are screenshots of
the interactive pages and must already be in ``outputs/figures/``.
"""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "outputs" / "analysis"
FIGURES = ROOT / "outputs" / "figures"
REVIEW = ROOT / "review"
REPO = Path("/mnt/data/DINOexploraNewDataset")


def md_table(header: list[str], rows: list[list], align_first_left: bool = True) -> str:
    def cell(v):
        return f"{v:.3f}" if isinstance(v, float) else str(v)
    sep = [":---" if (i == 0 and align_first_left) else "---:" for i in range(len(header))]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(sep) + " |"]
    lines += ["| " + " | ".join(cell(v) for v in r) + " |" for r in rows]
    return "\n".join(lines)


def repo_overlap(specimens: list[str]) -> tuple[list[str], list[str]]:
    """Crystals named in the repository's V1 held-out list, and crystals named anywhere in its tracked text."""
    held, anywhere = [], []
    pilot = REPO / "reports" / "stage_03" / "generate_pilot.json"
    if pilot.exists():
        listed = set(json.loads(pilot.read_text())["heldout"]["uuids"])
        held = [s for s in specimens if s in listed]
    if (REPO / ".git").exists():
        for s in specimens:
            found = subprocess.run(["git", "-C", str(REPO), "grep", "-l", "-F", s, "origin/main", "--", "*.json", "*.md",
                                    "*.yaml", "*.csv", "*.txt"], capture_output=True, text=True).stdout.strip()
            if found:
                anywhere.append(s)
    return held, anywhere


def main() -> None:
    m = json.loads((ANALYSIS / "metrics.json").read_text())
    st = json.loads((ANALYSIS / "metrics_strong.json").read_text())
    labels = np.load(ROOT / "outputs" / "labels.npz")
    split = np.load(ANALYSIS / "split.npz")
    p, f, s = m["patch"], m["frame"], m["settings"]
    specimens = [str(x) for x in labels["specimens"]]
    held_out = set(int(i) for i in split["held_out"])
    n_frames = len(labels["frame_file"])
    n_centres = len(labels["peak_row"])
    per_frame = np.bincount(labels["peak_frame"], minlength=n_frames)
    files_per = np.bincount([int(labels["frame_specimen"][np.flatnonzero(labels["frame_file"] == i)[0]])
                             for i in range(len(labels["files"]))], minlength=len(specimens))
    in_heldout_list, in_repo = repo_overlap(specimens)
    # Where the strongest 10% of each frame's centres sit, against all centres (the rule of 05_strong_centres.py).
    radius = np.hypot(labels["peak_row"] - 128, labels["peak_col"] - 128)
    pf, strength = labels["peak_frame"].astype(np.int64), labels["peak_I_G"].astype(np.float64)
    order = np.lexsort((-strength, pf))
    rank = np.empty(len(pf), np.int64)
    rank[order] = np.arange(len(pf)) - np.searchsorted(pf[order], np.arange(n_frames))[pf[order]]
    strong_mask = rank < np.ceil(0.10 * per_frame[pf])
    r_all, r_strong = float(np.median(radius)), float(np.median(radius[strong_mask]))

    knn = p["knn_scores"]
    d, px, pos = knn["DINO block 2"], knn["raw pixels"], knn["position only"]
    sd, spx, spos = st["scores"]["DINO block 2"], st["scores"]["raw pixels"], st["scores"]["position only"]
    c12 = {name: per_k["k=12"] for name, per_k in p["clusters"].items()}
    fr = f["sets"]
    b2, cls, raw = fr["mean block-2 token"], fr["CLS token"], fr["raw pixels (16x16 pooled)"]
    chance = b2["retrieval (all frames)"]["chance"]
    same, cross = "same specimen, nearest frame (acc.)", "same specimen, nearest frame at another angle (acc.)"

    knn_cols = [("n centres (R2)", "Number of centers (R²)"), ("has centre (balanced acc.)", "Has a center (balanced acc.)"),
                ("offset row (R2)", "Row offset in patch (R²)"), ("offset col (R2)", "Column offset in patch (R²)"),
                ("intensity (R2)", "Patch intensity (R²)"), ("radius (R2)", "Radius (R²)"), ("angle (acc.)", "Angle (acc.)")]
    t_knn = md_table(["Features"] + [h for _, h in knn_cols], [[name] + [sc[k] for k, _ in knn_cols] for name, sc in knn.items()])
    strong_cols = [("n strong centres (R2)", "Number of strong centers (R²)"),
                   ("has strong centre (balanced acc.)", "Has a strong center (balanced acc.)"),
                   ("offset row (R2)", "Row offset in patch (R²)"), ("offset col (R2)", "Column offset in patch (R²)")]
    t_strong = md_table(["Features"] + [h for _, h in strong_cols],
                        [[name] + [sc[k] for k, _ in strong_cols] for name, sc in st["scores"].items()])
    t_clusters = md_table(
        ["Features", "Intensity (η²)", "Radius (η²)", "Number of centers (η²)", "Angle (AMI)", "Same cluster as most common at that position"],
        [[name, e["held-out"]["eta2 intensity"], e["held-out"]["eta2 radius"], e["held-out"]["eta2 n centres"],
          e["held-out"]["AMI angle"], e["position predictability (held-out)"]] for name, e in c12.items()])
    t_blocks = md_table(
        ["Block", "Number of centers (R²)", "Patch intensity (R²)", "Radius (R²)", "Angle (acc.)", "Row offset (R²)", "Column offset (R²)"],
        [[name, b["knn"]["n centres (R2)"], b["knn"]["intensity (R2)"], b["knn"]["radius (R2)"], b["knn"]["angle (acc.)"],
          b["knn"]["offset row (R2)"], b["knn"]["offset col (R2)"]] for name, b in p["blocks"].items()])
    t_frames = md_table(
        ["Features", "Angle (acc.)", "Thickness (R²)", "Nearest frame is same crystal", "Nearest frame at another angle is same crystal"],
        [[name, e["angle, held-out (acc.)"], e["thickness, held-out (R2)"], e["retrieval (all frames)"][same],
          e["retrieval (all frames)"][cross]] for name, e in fr.items()])
    t_crystals = md_table(
        ["#", "Crystal (archive folder)", "Files", "Role here", "Named in repository"],
        [[i, f"`{u}`", int(files_per[i]), "held out" if i in held_out else "fit",
          "V1 held-out list" if u in in_heldout_list else ("yes" if u in in_repo else "no")] for i, u in enumerate(specimens)])

    report = f"""# DINO patch-token features against diffraction content

**Exploratory analysis for Iman's review. It is outside the registered V3 protocol.** It trains no encoder and no
detection head, uses no registered endpoint, and does not change any V3 decision. It was run off Perlmutter on a
separately obtained copy of archive files, with the public pretrained encoder only.

## Question

The detection head reads a `[B, 384, 16, 16]` grid of block-2 patch tokens. If those tokens are reduced to a few
dimensions and clustered, do the clusters correspond to what is physically in the frame: the direct beam, the
Bragg disks, the crystal, the convergence angle, the thickness?

## Findings

1. **Patch clusters follow brightness and position, not Bragg centers.** With 12 clusters, membership explains
   {100 * c12['DINO block 2']['held-out']['eta2 intensity']:.0f}% of the variance in patch intensity and
   {100 * c12['DINO block 2']['held-out']['eta2 radius']:.0f}% in distance from the pattern center, but
   {100 * c12['DINO block 2']['held-out']['eta2 n centres']:.0f}% in the number of labeled centers. Clusters made from
   patch position alone reach {100 * c12['position only']['held-out']['eta2 n centres']:.0f}% on centers.
2. **A token tells how many strong spots its patch holds, but barely where they are.** For the strongest
   {100 * st['share of centres']:.0f}% of centers per frame, nearest neighbors in token space recover the count with
   R² {sd['n strong centres (R2)']:.2f}, against {spx['n strong centres (R2)']:.2f} from the patch's raw pixels and
   {spos['n strong centres (R2)']:.2f} from position alone. The position of a single strong center inside its patch
   is recovered with R² {sd['offset row (R2)']:.2f} (row) and {sd['offset col (R2)']:.2f} (column).
3. **Over all labeled centers, tokens add nothing beyond position.** Count R² is {d['n centres (R2)']:.2f} from
   tokens and {pos['n centres (R2)']:.2f} from position alone. Most labeled centers come from the potential and are
   faint in the measured frame.
4. **Frame-level features follow convergence angle and thickness.** From the mean block-2 token, held-out angle
   accuracy is {b2['angle, held-out (acc.)']:.2f} and thickness R² is {b2['thickness, held-out (R2)']:.2f}; pooled
   raw pixels give {raw['angle, held-out (acc.)']:.2f} and {raw['thickness, held-out (R2)']:.2f}.
5. **Crystal identity does not carry across convergence angles.** The nearest frame is the same crystal
   {100 * b2['retrieval (all frames)'][same]:.0f}% of the time, but among frames at another angle only
   {100 * b2['retrieval (all frames)'][cross]:.0f}% (chance {100 * chance:.0f}%). The CLS token reaches
   {100 * cls['retrieval (all frames)'][cross]:.0f}%.

## Points for review

- **Reserved data.** The split registry is on Perlmutter and was not consulted. This analysis read frames and
  potential-derived labels for 34 archive crystals. {len(in_heldout_list)} of them
  ({', '.join('`' + u[:8] + '`' for u in in_heldout_list) or 'none'}) {'is' if len(in_heldout_list) == 1 else 'are'} in the
  V1 held-out list of `reports/stage_03/generate_pilot.json`, and {len(in_repo)} in total are named somewhere in
  the repository's tracked text. The other {len(specimens) - len(in_repo)} are not named there, which does not show
  that they are unreserved. The full list is in the appendix so it can be checked against the registry.
- **Encoder identity.** The encoder is the `timm` port of the pretrained ViT-S/16
  (`vit_small_patch16_dinov3.lvd1689m`), not the project checkpoint, and it was not compared with it.
  The physical-SSL and Poisson-only encoders were not available, so nothing here compares adaptations.
- **Convergence angle.** The files do not store it. It was assigned as 1, 2 or 4 mrad from the probe size.

## Data

| Item | Value |
|---|---|
| Source | Archive files `unrotated_h5_000001-000100.zip` (100 files) |
| Frames | {n_frames:,} of 256 × 256: {len(specimens)} crystals, three convergence angles, 25 thicknesses (20 to 500 Å) |
| Frames per angle | {', '.join(f"{int(a)} mrad: {int((labels['frame_alpha_mrad'] == a).sum())}" for a in (1.0, 2.0, 4.0))} |
| Labels | Rule A7 from this repository's `a7.py`, applied unchanged to each `dataPots` plane |
| Labeled centers | {n_centres:,}; per frame median {int(np.median(per_frame))}, range {int(per_frame.min())} to {int(per_frame.max())} |
| Patches holding a center | {100 * float((np.load(ANALYSIS / 'patch.npz')['prop_n_centers'] > 0).mean()):.0f}% of {n_frames * 256:,} |

One crystal has a single file in this archive; its other two are in the next archive.

## Method

- **Preprocessing:** the repository's rule (`views.preprocess`): fixed log window, three identical channels, ImageNet
  normalization. Clean frames, no counting noise.
- **Features:** patch tokens of blocks 2, 5, 8 and 11 after the final LayerNorm, CLS and register tokens removed.
  The main analysis uses block 2.
- **Split:** {len(held_out)} crystals are held out. PCA and k-means are fitted on the other
  {len(specimens) - len(held_out)} and applied unchanged to all. Scores are for the held-out crystals unless stated.
- **Reduction and clustering:** PCA to {s['patch_pca']} dimensions for patches ({100 * p['clusters']['DINO block 2']['pca_explained']:.1f}%
  of the variance) and {s['frame_pca']} for frames, then k-means. UMAP is used for the pictures only.
- **Read-outs:** {p['knn']['k']} nearest neighbors in the full feature space, from {p['knn']['train']:,} tokens of
  fit crystals to {p['knn']['test']:,} tokens of held-out crystals.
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

{t_clusters}

Token clusters are more tied to position than raw-pixel clusters: {100 * c12['DINO block 2']['position predictability (held-out)']:.0f}%
of held-out tokens fall in the cluster most common at their position, against
{100 * c12['raw pixels']['position predictability (held-out)']:.0f}% for raw pixels.

| Colored by cluster | Colored by distance from center |
|---|---|
| ![](figures/patches_cluster.png) | ![](figures/patches_radius.png) |

| Colored by patch intensity | Colored by number of labeled centers |
|---|---|
| ![](figures/patches_intensity.png) | ![](figures/patches_centres.png) |

UMAP of {s['umap_tokens']:,} patch tokens drawn at random. Intensity and radius vary smoothly across the map; the
number of labeled centers does not.

### What one token predicts, all labeled centers

{t_knn}

The offset columns use the {p['knn']['single-centre test tokens']:,} held-out test tokens that hold exactly one center.

### What one token predicts, strongest centers only

The strongest {100 * st['share of centres']:.0f}% of each frame's centers by the rule's strength `I_G`.
{100 * st['held-out patches with a strong centre']:.1f}% of held-out patches hold one. The offset columns use
{st['held-out single-strong-centre tokens']:,} test tokens, so they are the least certain numbers here.

{t_strong}

Position alone predicts whether a patch has a strong center as well as the token does, because strong centers sit
near the pattern center (median radius {r_strong:.0f} px, against {r_all:.0f} px for all centers). The token's
advantage is in the count.

### By transformer block (all labeled centers)

{t_blocks}

The count R² rises with depth while intensity R² falls. This is a nearest-neighbor count read-out, not the linear
2-pixel localization of the registered studies, so it does not contradict the finding that block 2 serves the
detection head best.

### Frame level

{t_frames}

Chance for the last two columns is {chance:.3f}. Angle and thickness are read from fit crystals to held-out
crystals; the two retrieval columns use all frames.

| All frames, colored by angle | 1 mrad, colored by thickness |
|---|---|
| ![](figures/frames_block2_angle.png) | ![](figures/frames_block2_1mrad_thickness.png) |

| 1 mrad, mean block-2 token, colored by crystal | 1 mrad, CLS token, colored by crystal |
|---|---|
| ![](figures/frames_block2_1mrad_crystal.png) | ![](figures/frames_cls_1mrad_crystal.png) |

Within one angle each crystal traces a strand ordered by thickness.

## Relation to the registered results

- The weak sub-patch position signal (R² at most {max(sd['offset row (R2)'], sd['offset col (R2)']):.2f}) points the
  same way as Stage 2B (`PRIORITIZE_READOUT`: maxima tied to the token grid) and the half-patch shift losses of
  Stage 3C-M.
- The strong position and angle content of the tokens fits the Stage 3C result that a wrong-frame control matched
  the hybrid's gain through angle, depth and acquisition cues.
- Nothing here bears on the physical-SSL versus original comparison, which needs the archived encoders.

## Limits

- Nearest-neighbor read-outs are a coarse probe. A low score shows the information is not close to the surface,
  not that it is absent.
- One seed, one split of {len(specimens)} crystals, clean frames only, one simulated data source.
- Cluster agreement depends on k; the tables for k = 5 to 20 are in `results/metrics.json`.
- UMAP distorts distances. Two neighbor settings ({s['umap_neighbors'][0]} and {s['umap_neighbors'][1]}) were run;
  the figures use {s['umap_neighbors'][0]}.
- The crystal label is the archive folder. Space group and composition were not available.

## Reproduce

See `README.md`. The five scripts in `scripts/` run in order on CPU; feature extraction took about seven minutes
and the analysis about thirteen on four cores. The interactive pages (67 MB with the frame images) are built by
`scripts/04_html.py` and are not in this folder.

## Appendix: crystals used

{t_crystals}
"""
    if REVIEW.exists():
        shutil.rmtree(REVIEW)
    (REVIEW / "results").mkdir(parents=True)
    shutil.copytree(FIGURES, REVIEW / "figures")
    shutil.copytree(ROOT / "scripts", REVIEW / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("metrics.json", "metrics_strong.json"):
        shutil.copy(ANALYSIS / name, REVIEW / "results" / name)
    note = ("> This folder is a copy of an analysis that was run outside this repository, on a separate machine. The paths\n"
            "> below are that machine's. Start with [REPORT.md](REPORT.md).\n\n")
    (REVIEW / "README.md").write_text(note + (ROOT / "README.md").read_text())
    (REVIEW / "REPORT.md").write_text(report)
    size = sum(q.stat().st_size for q in REVIEW.rglob("*") if q.is_file())
    print(f"wrote {REVIEW} ({size / 1e6:.1f} MB, {sum(1 for q in REVIEW.rglob('*') if q.is_file())} files)")
    print(f"V1 held-out list: {in_heldout_list}; named in repository: {len(in_repo)} of {len(specimens)}")


if __name__ == "__main__":
    main()
