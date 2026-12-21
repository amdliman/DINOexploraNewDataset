"""Step 6. Assemble the review bundle: the written report with its numbers taken from the saved metrics.

    .venv/bin/python scripts/06_report.py

Writes ``review/``: ``REPORT.md``, ``README.md``, ``figures/``, ``results/`` and ``scripts/``. Every number in the
report is read from ``outputs/analysis/metrics.json`` and ``metrics_strong.json``. The figures are screenshots of
the interactive pages and must already be in ``outputs/figures/``.
"""

import collections
import csv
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


def neighbour_section() -> tuple[str, str, str]:
    """The frame-neighbour study (07_neighbours.py): a report section, finding 6 and a sentence for finding 5."""
    path = ANALYSIS / "metrics_neighbours.json"
    if not path.exists():
        return "", "", ""
    nb = json.loads(path.read_text())
    res, um, st, ref = nb["results"], nb["umap"], nb["settings"], nb["raw pixels (reference)"]
    keys = ["pixel neighbours kept", "same crystal", "same crystal, other angle", "thickness R2"]
    heads = ["Pixel neighbors kept", "Nearest frame is same crystal", "Same crystal at another angle", "Thickness (R²)"]
    names = list(res)
    singles = [n for n in names if "+" not in n]
    combos = [n for n in names if "+" in n]
    spaces = {"full": "all dimensions", "PCA 20": "PCA to 20 dimensions"}

    def rng(v):
        return f"{v['mean']:.3f} [{v['min']:.3f}, {v['max']:.3f}]"

    def label(n):
        return "CLS token" if n == "CLS" else "Mean " + n

    # Effect of the reduction: block 2 and CLS, raw and standardized, in three spaces.
    rows_a = []
    for name in ("block 2", "CLS"):
        for tag in ("raw", "standardized"):
            text = ("Mean block-2 token" if name == "block 2" else "CLS token") + (", standardized" if tag == "standardized" else "")
            for space, title in (("full", "384 dims"), ("PCA 20", "PCA 20 dims")):
                rows_a.append([text, title] + [res[name][tag][space][k]["mean"] for k in keys[:3]])
            rows_a.append([text, "UMAP 2 dims"] + [um[name][tag][k]["mean"] for k in keys[:3]])
    table_a = md_table(["Features", "Space"] + heads[:3], rows_a)

    def combo_table(space):
        rows = [[label(n), res[n]["dims"]] + [rng(res[n]["standardized"][space][k]) for k in keys] for n in names]
        rows.append(["Raw pixels (reference)", 65536, "1.000 by definition", f"{ref['same crystal']:.3f}",
                     f"{ref['same crystal, other angle']:.3f}", "not run"])
        return md_table([f"Features (standardized, {spaces[space]})", "Input dims"] + heads, rows)

    def best(group, key, space):
        value, n = max((res[n]["standardized"][space][key]["mean"], n) for n in group)
        return n, res[n]["standardized"][space][key]

    def verdict(single, combo):
        if combo["min"] > single["max"]:
            return "combination higher in every split"
        if combo["max"] < single["min"]:
            return "combination lower in every split"
        return "ranges overlap"

    rows_c = []
    for space in spaces:
        for h, k in zip(heads, keys):
            (sn, sv), (cn, cv) = best(singles, k, space), best(combos, k, space)
            rows_c.append([h, spaces[space], f"{label(sn)}, {rng(sv)}", f"{label(cn)}, {rng(cv)}", verdict(sv, cv)])
    table_c = md_table(["Score", "Space", "Best single set", "Best combination", "Comparison"], rows_c)

    spread = nb["variance spread"]
    b2r, b2s = res["block 2"]["raw"]["PCA 20"], res["block 2"]["standardized"]["PCA 20"]
    cr, cs, cf = res["CLS"]["raw"]["PCA 20"], res["CLS"]["standardized"]["PCA 20"], res["CLS"]["standardized"]["full"]
    b2f = res["block 2"]["standardized"]["full"]
    same_by_dims = [res["CLS"]["standardized"][f"PCA {d}"]["same crystal"]["mean"] for d in st["pca_dims"]]
    pk, ca = "pixel neighbours kept", "same crystal, other angle"
    (ps_n, ps), (pc_n, pc) = best(singles, pk, "full"), best(combos, pk, "full")
    (qs_n, qs), (qc_n, qc) = best(singles, pk, "PCA 20"), best(combos, pk, "PCA 20")
    (xs_n, xs), (xc_n, xc) = best(singles, ca, "full"), best(combos, ca, "full")
    (ys_n, ys), (yc_n, yc) = best(singles, ca, "PCA 20"), best(combos, ca, "PCA 20")

    section = f"""
### Do similar frames sit together, and does combining blocks help?

"Similar frames" are a frame's {st['k']} nearest frames by raw pixel distance. *Pixel neighbors kept* is the share
of those that are also among the {st['k']} nearest in a feature space (chance {st['chance pixel neighbours']:.3f}).
A frame is represented by its mean patch token from one or more blocks, or by the CLS token. Standardization and
PCA are fitted on the fit crystals. Numbers are means over {len(st['splits'])} crystal splits, with the range in
brackets where shown; the UMAP rows use one split and {len(st['umap_seeds'])} UMAP seeds.

**Effect of the reduction.**

{table_a}

Each reduction loses some of the neighborhoods. PCA to 20 dimensions takes the standardized CLS token from
{cf[pk]['mean']:.3f} to {cs[pk]['mean']:.3f} pixel neighbors kept, and the standardized block-2 token from
{b2f[pk]['mean']:.3f} to {b2s[pk]['mean']:.3f}. UMAP to two dimensions loses more: for the standardized CLS token the
nearest frame is the same crystal {100 * cs['same crystal']['mean']:.0f}% of the time in 20 dimensions and
{100 * um['CLS']['standardized']['same crystal']['mean']:.0f}% in the 2-D map. Adjacent points in the UMAP figures
are therefore not reliable evidence of the same crystal. With PCA to {', '.join(str(d) for d in st['pca_dims'][:-1])} and
{st['pca_dims'][-1]} dimensions, the same-crystal score of the standardized CLS token is
{', '.join(f'{v:.3f}' for v in same_by_dims[:-1])} and {same_by_dims[-1]:.3f}.

**Effect of standardizing.** In the mean block-2 token, five of the 384 features carry
{100 * spread['b2']['share of variance in top 5 features']:.0f}% of the variance (block 5:
{100 * spread['b5']['share of variance in top 5 features']:.0f}%, block 8:
{100 * spread['b8']['share of variance in top 5 features']:.0f}%, block 11:
{100 * spread['b11']['share of variance in top 5 features']:.0f}%, CLS:
{100 * spread['CLS']['share of variance in top 5 features']:.0f}%). After PCA to 20 dimensions, scaling each
feature to unit variance raises block 2 from {b2r[pk]['mean']:.3f} to {b2s[pk]['mean']:.3f} pixel neighbors kept and
from {b2r['same crystal']['mean']:.3f} to {b2s['same crystal']['mean']:.3f} same-crystal. For the CLS token the change
is {cr[pk]['mean']:.3f} to {cs[pk]['mean']:.3f}.

**Effect of combining blocks.** In the full standardized feature space:

{combo_table('full')}

After PCA to 20 dimensions:

{combo_table('PCA 20')}

Best single set against best combination (standardized features):

{table_c}

Combining blocks gives small gains before the reduction and none after it. In the full space the best combination
keeps {pc['mean']:.3f} of the pixel neighbors against {ps['mean']:.3f} for the best single set, and links a
crystal across convergence angles {100 * xc['mean']:.0f}% of the time against {100 * xs['mean']:.0f}%. After
PCA to 20 dimensions the corresponding pairs are {qc['mean']:.3f} against {qs['mean']:.3f} and
{100 * yc['mean']:.0f}% against {100 * ys['mean']:.0f}%. The frames' own pixels link a crystal across angles
{100 * ref[ca]:.0f}% of the time.
"""
    finding = f"""6. **Similar frames sit together in feature space, each reduction loses part of that, and combining blocks helps
   a little only before the reduction.** The standardized CLS token keeps {100 * cf[pk]['mean']:.0f}% of a frame's
   pixel neighbors in 384 dimensions, {100 * cs[pk]['mean']:.0f}% after PCA to 20 and
   {100 * um['CLS']['standardized'][pk]['mean']:.0f}% after UMAP to two. Standardizing matters for early blocks
   (block 2 after PCA: {100 * b2r[pk]['mean']:.0f}% to {100 * b2s[pk]['mean']:.0f}%). In the full space the best
   combination ({pc_n}) keeps {100 * pc['mean']:.0f}% against {100 * ps['mean']:.0f}% for the best
   single set; after PCA to 20 dimensions the two are level ({100 * qc['mean']:.0f}% and {100 * qs['mean']:.0f}%).
"""
    extra = (f" In the full standardized feature space the best set reaches\n"
             f"   {100 * max(xc['mean'], xs['mean']):.0f}%, against {100 * ref[ca]:.0f}% from the frames' own pixels; after PCA to 20\n"
             f"   dimensions the best is {100 * max(yc['mean'], ys['mean']):.0f}%.")
    return section, finding, extra


def physics_section() -> tuple[str, str]:
    """The physical-quantity study (10_physics.py, 11_aligned.py): a report section and finding 7, or empty strings."""
    path = ANALYSIS / "metrics_physics.json"
    if not path.exists():
        return "", ""
    study = json.loads(path.read_text())
    res, cfg = study["results"], study["settings"]
    labels = {"radius": "Radius", "n centres": "Bragg center count", "n strong": "Strong center count",
              "disk coverage": "Bragg disk coverage", "disk overlap": "Disk overlap",
              "disk multiplicity": "Overlapping disks per pixel", "intensity": "Intensity",
              "kinematic intensity": "Kinematic intensity", "excess over kinematic": "Excess over kinematic",
              "thickness": "Thickness", "angle": "Convergence angle", "scattered fraction": "Scattered fraction",
              "kinematic agreement": "Agreement with kinematic pattern"}
    reps = [("block 2, unscaled, PCA (first pages)", "Block 2, PCA (first version)"),
            ("blocks 2 + 5 + 8 + 11, standardized, PCA", "Four blocks, standardized, PCA"),
            ("blocks 2 + 5 + 8 + 11, physics-aligned", "Four blocks, physics-aligned"),
            ("raw pixels, physics-aligned (control)", "Raw pixels, aligned (control)"),
            ("position only (control)", "Position only (control)")]
    targets = cfg["targets"]

    def tab(kind):
        return md_table(["Quantity"] + [label for _, label in reps],
                        [[labels[t]] + [res[name][kind][t]["mean"] for name, _ in reps] for t in targets])

    first, pca4, aligned, position = (res[name]["eta2"] for name in (reps[0][0], reps[1][0], reps[2][0], reps[4][0]))
    better = [t for t in targets if aligned[t]["mean"] > first[t]["mean"]]
    def lower(text):                                          # keep the capital of "Bragg"
        return text if text.startswith("Bragg") else text[0].lower() + text[1:]

    above_position = [lower(labels[t]) for t in targets if aligned[t]["mean"] > position[t]["mean"]]
    below_position = [lower(labels[t]) for t in targets if aligned[t]["mean"] <= position[t]["mean"]]
    chosen = ""
    aligned_metrics = ANALYSIS / "physics" / "metrics.json"
    if aligned_metrics.exists():
        am = json.loads(aligned_metrics.read_text())["settings"]
        chosen = (f" For the interactive pages the ridge penalty ({am['ridge chosen']:g}) was chosen inside the fit crystals, by "
                  f"fitting on {24 - len(am['inner validation crystals'])} of them and scoring on the other "
                  f"{len(am['inner validation crystals'])}.")
    section = f"""
### Which representation explains the physical quantities

`dataPots` is the magnitude of the Fourier transform of the specimen potential near qz = 0, so its square blurred by
the probe is the kinematic (single-scattering) pattern of a frame. From it and from the labeled centers, thirteen
physical quantities were built for every patch: where the patch is, what Bragg centers and probe-sized disks it
holds, how many disks overlap in it, its kinematic intensity, its measured intensity relative to the kinematic one,
and four quantities of the whole frame (thickness, convergence angle, the share of intensity scattered out of the
direct beam, and the correlation of the measured with the kinematic pattern).

Three reductions of the same patches are compared, each followed by {cfg['k']} k-means clusters fitted on fit crystals:

- **Block 2, PCA:** the reduction of the first version of this report.
- **Four blocks, standardized, PCA:** tokens of blocks 2, 5, 8 and 11 together, each feature scaled to unit variance.
- **Four blocks, physics-aligned:** a ridge regression from those features onto the thirteen quantities, fitted on
  fit crystals; the reduced space is the thirteen predicted quantities. This is a supervised reduction, so only its
  held-out scores mean anything.{chosen}

Share of each quantity's variance explained by the {cfg['k']} clusters (η²), held-out crystals, mean of
{len(cfg['splits'])} crystal splits:

{tab('eta2')}

Linear read-out of each quantity from the reduced space (R²), same crystals and splits:

{tab('r2')}

The aligned reduction scores above the first version on {len(better)} of the {len(targets)} quantities. Against patch
position alone it is higher for {', '.join(above_position)}, and lower for {', '.join(below_position)}. The second
group varies mostly with distance from the pattern center, so no features are needed for it. The excess over the
kinematic intensity is in that group, which makes it a weak indicator of double scattering in particular; it also
cannot separate double scattering from thermal diffuse scattering.
"""
    finding = f"""7. **A reduction aligned with the physics explains every physical quantity better than PCA of block 2, on held-out
   crystals.** With {cfg['k']} clusters, thickness goes from {100 * first['thickness']['mean']:.0f}% to
   {100 * aligned['thickness']['mean']:.0f}%, the scattered fraction from {100 * first['scattered fraction']['mean']:.0f}% to
   {100 * aligned['scattered fraction']['mean']:.0f}%, disk overlap from {100 * first['disk overlap']['mean']:.0f}% to
   {100 * aligned['disk overlap']['mean']:.0f}% and radius from {100 * first['radius']['mean']:.0f}% to
   {100 * aligned['radius']['mean']:.0f}%. Standardizing and combining four blocks, with no supervision, already takes
   thickness to {100 * pca4['thickness']['mean']:.0f}%. Radius, center counts and kinematic intensity are still explained
   better by patch position alone.
"""
    return section, finding


def blocks_section() -> tuple[str, str]:
    """The search over all twelve blocks (14_blocks.py): a report section and finding 8, or empty strings."""
    path = ANALYSIS / "metrics_blocks.json"
    if not path.exists():
        return "", ""
    m = json.loads(path.read_text())
    p, f, cfg = m["patch"], m["frame"], m["settings"]
    combos, fc = p["combinations"], f["combinations"]
    goals = list(p["groups"]) + ["overall"]
    blocks = cfg["blocks"]
    all12 = "+".join(str(b) for b in blocks)

    def span(entry, g):
        v = [x[g] for x in entry["groups by split"]]
        return f"{entry['groups'][g]:.3f} [{min(v):.3f}, {max(v):.3f}]"

    def pretty(key):
        return key.replace("mean", "mean of block ").replace("cls", "CLS of block ").replace("+", " + ")

    def best(g, size):
        return max((k for k in combos if k.count("+") == size - 1), key=lambda k: combos[k]["groups"][g])

    def best_frame(x, size):
        return max((k for k in fc if k.count("+") == size - 1), key=lambda k: fc[k][x])

    singles = md_table(["Block", "Bragg position", "Bragg content", "Scattering", "Overall"],
                       [[b] + [combos[str(b)]["groups"][g] for g in goals] for b in blocks]
                       + [["Patch position only"] + [p["position only"]["groups"][g] for g in goals]])
    rows = []
    for g in goals:
        keys = [best(g, k) for k in (1, 2, 3)]
        rows.append([g[0].upper() + g[1:]] + [f"{pretty(k)}: {span(combos[k], g)}" for k in keys] + [span(combos[all12], g)])
    best_patch = md_table(["Goal", "Best single block", "Best pair", "Best three", "All twelve"], rows)
    names = {"pixel neighbours kept": "Similar frames kept as neighbors", "same crystal": "Nearest frame is same crystal",
             "same crystal, other angle": "Same crystal at another angle", "thickness": "Thickness (R²)",
             "scattered fraction": "Scattered fraction (R²)"}
    everything = "+".join(f["parts"])
    best_frames = md_table(["Score", "Best single part", "Best pair", "Best three", "All 24 parts"],
                           [[label] + [f"{pretty(best_frame(x, k))}: {fc[best_frame(x, k)][x]:.3f}" for k in (1, 2, 3)]
                            + [f"{fc[everything][x]:.3f}"] for x, label in names.items()])
    pos1, pos2, pos3 = (best("Bragg position", k) for k in (1, 2, 3))
    e1, e3 = combos[pos1], combos[pos3]
    peak = max(blocks, key=lambda b: combos[str(b)]["groups"]["Bragg position"])
    last = combos[str(blocks[-1])]["groups"]["Bragg position"]
    forward = p["forward"]["Bragg position"]
    knn_best = best_frame("pixel neighbours kept", 2)
    section = f"""
### Which transformer blocks to read, alone or combined

All twelve blocks were extracted. At patch level a linear read-out (ridge on standardized tokens, with the penalty
chosen inside the fit crystals for every combination) is scored on held-out crystals over {len(cfg['splits'])}
crystal splits, for three goals:

- **Bragg position:** where a single strong center sits inside its patch (mean of the row and column R²).
- **Bragg content:** center counts, disk coverage, disk overlap, overlapping disks.
- **Scattering:** kinematic intensity, excess over kinematic, scattered fraction, agreement with the kinematic
  pattern, thickness.

Every combination of one, two or three blocks was evaluated ({sum(1 for k in combos if k.count('+') < 3)}
combinations), then blocks were added one at a time up to {cfg['max forward']}, and all twelve together.

Each block alone:

{singles}

Best combinations, with the range over splits in brackets:

{best_patch}

Position information peaks at block {peak} and falls to {last:.2f} at block {blocks[-1]}. Combining helps it only
slightly: {pretty(pos3)} gives {e3['groups']['Bragg position']:.3f} against {e1['groups']['Bragg position']:.3f} for
block {pos1} alone, and that difference is smaller than the spread between splits. Adding further blocks lowers it
again ({forward[-1]['score']:.3f} with {len(forward[-1]['blocks'])} blocks). Bragg content and scattering improve
with depth and with more blocks. No combination is best for every goal.

At frame level a frame is described by 24 parts: the mean patch token and the CLS token after each block. Every
combination of one, two or three parts was evaluated ({sum(1 for k in fc if k.count('+') < 3):,}), then parts were
added one at a time:

{best_frames}

The best pair for keeping similar frames together is {pretty(knn_best)}
({100 * fc[knn_best]['pixel neighbours kept']:.0f}% of pixel neighbors kept).
"""
    finding = f"""8. **For Bragg position the best blocks are {pretty(pos3)}; the last block is best for the physics.** Over all twelve
   blocks, position inside the patch is read best from block {peak} alone ({e1['groups']['Bragg position']:.2f}) and
   slightly better from {pretty(pos3)} together ({e3['groups']['Bragg position']:.2f}); it is nearly gone by block 6 and
   is {last:.2f} at block {blocks[-1]}. Bragg content and scattering are best from all twelve blocks
   ({combos[all12]['groups']['Bragg content']:.2f} and {combos[all12]['groups']['scattering']:.2f}). The earlier sections
   use blocks 2, 5, 8 and 11, chosen before this search; blocks 2 + 5 + 8 score
   {combos['2+5+8']['groups']['Bragg position']:.2f} on Bragg position.
"""
    return section, finding


def conditions_section() -> tuple[str, str]:
    """Center and intensity read-outs by condition (15_conditions.py): a report section and finding 9, or empty strings."""
    path = ANALYSIS / "metrics_conditions.json"
    if not path.exists():
        return "", ""
    m = json.loads(path.read_text())
    R, bins, names = m["results"], m["bins"], m["settings"]["candidates"]
    all12, top = names[-1], "2+3+4"
    singles = [c for c in names if c.isdigit()]

    def label(b):
        return (b[0].upper() + b[1:]).replace(" A", " Å").replace(">=", "≥")

    def pretty(c):
        return "all twelve" if c == all12 else c.replace("+", " + ")

    def find(prefix):
        return next(b for b in bins if b.startswith(prefix))

    def best(b):
        return max(names, key=lambda c: R[c][b]["r2 centre"])

    rows = [[label(b), int(np.mean(bins[b]["held-out patches by split"])), R["3"][b]["r2 centre"], R[top][b]["r2 centre"],
             R[all12][b]["r2 centre"], f"{pretty(best(b))}: {R[best(b)][b]['r2 centre']:.3f}",
             f"{R[top][b]['centre rmse px']:.2f}", f"{bins[b]['constant-prediction centre rmse px']:.2f}"] for b in bins]
    t_centre = md_table(["Condition", "Held-out patches", "Block 3", "Blocks 2 + 3 + 4", "All twelve", "Best set",
                         "Error of 2 + 3 + 4 (px)", "Error of a constant (px)"], rows)
    shown = [b for b in bins if b == "all" or b.startswith(("angle", "kinematic agreement", "disk overlap"))]
    t_intensity = md_table(["Condition", "Block 0", "Block 11", "Blocks 0 + 1 + 2", "Blocks 2 + 3 + 4", "All twelve"],
                           [[label(b)] + [f"{R[c][b]['r2 intensity']:.3f}" for c in ("0", "11", "0+1+2", top, all12)] for b in shown])
    gap = max(R[best(b)][b]["r2 centre"] - R[top][b]["r2 centre"] for b in bins)
    block3 = sum(max(singles, key=lambda c: R[c][b]["r2 centre"]) == "3" for b in bins)
    by_split = R[top]["all"]["r2 centre by split"]
    kin, dyn = find("kinematic agreement: high"), find("kinematic agreement: low")
    thin, thick = find("thickness: 20"), find("thickness: 360")
    free, over = find("disk overlap: none"), find("disk overlap: above")
    wide_free, wide_over = find("4 mrad, disk overlap: none"), find("4 mrad, disk overlap: above")
    v = lambda b, c=top: R[c][b]["r2 centre"]
    low_error = min(bins, key=lambda b: R[top][b]["centre rmse px"])
    section = f"""
### Center position and intensity, scored by condition

Step 14 scores each block set once, over all held-out patches. Here the same read-out (same splits, penalty chosen
inside the fit crystals) is scored separately in bins of the held-out patches, for the patches that hold exactly
one strong center. The fit is never split, only the scoring. {len(names)} block sets were scored: the twelve single
blocks and nine combinations, among them the best sets of step 14 for Bragg position. On all held-out patches the
numbers equal those of step 14.

The frame-level bins are the convergence angle, the thickness, the agreement of the measured pattern with the
kinematic pattern (high is close to kinematic, low is dynamical) and the scattered fraction, the last two in thirds
of the frames. The patch-level bins are the excess of the measured over the kinematic intensity, in thirds, and the
share of the patch covered by two or more disks.

Center position, as R² (mean of row and column) and as the error in pixels for row and column together:

{t_centre}

- **The best blocks do not change with the condition.** Blocks 2 + 3 + 4 are best or within {gap:.3f} of the best
  set in every bin, and block 3 is the best single block in {block3} of the {len(bins)} bins.
- **The condition matters far more than the block set.** The read-out goes from {v(kin):.2f} on near-kinematic
  frames to {v(dyn):.2f} on dynamical frames, from {v(thin):.2f} on the thinnest third to {v(thick):.2f} on the
  thickest, and from {v(free):.2f} without disk overlap to {v(over):.2f} with more than a quarter of the patch
  overlapped. The three splits agree on the direction of each.
- **The lower score at 4 mrad is the overlap.** 4 mrad patches without overlap score {v(wide_free):.2f}, and those
  with more than a quarter overlapped score {v(wide_over):.2f}.
- **The ranking of the top sets is not established.** Differences between block sets inside a bin are smaller than
  the spread between splits (blocks 2 + 3 + 4 on all patches: {min(by_split):.2f} to {max(by_split):.2f}).
- **The center is not located well in any condition.** The lowest error is {R[top][low_error]['centre rmse px']:.1f} px
  against {bins[low_error]['constant-prediction centre rmse px']:.1f} px for a constant guess, inside a 16 px patch.

Patch intensity (mean of the model input in the patch), as R²:

{t_intensity}

Blocks 0 + 1 + 2 and all twelve read the intensity at R² 0.99 or more in every bin shown. Later blocks alone lose
it for the smallest disks. This quantity is the brightness of the patch, not the integrated intensity of a disk, and no
position control was run for it.

The bins are not independent: thickness, scattered fraction and kinematic agreement are correlated, and overlap is
tied to the convergence angle. The excess over kinematic cannot separate double scattering from thermal diffuse
scattering.
"""
    finding = f"""9. **The best blocks for the center do not change with the condition; the condition decides how well it is read.**
   Scored separately by convergence angle, thickness, scattering regime and disk overlap, blocks 2 + 3 + 4 are best
   or within {gap:.3f} of the best set in all {len(bins)} bins. Their read-out falls from {v(kin):.2f} on near-kinematic
   frames to {v(dyn):.2f} on dynamical frames, and from {v(free):.2f} without disk overlap to {v(over):.2f} with it. The
   lowest error is {R[top][low_error]['centre rmse px']:.1f} px against {bins[low_error]['constant-prediction centre rmse px']:.1f}
   px for a constant guess.
"""
    return section, finding


def umap_section() -> tuple[str, str]:
    """UMAP maps for the block sets that read the center best (16_umap_blocks.py): a section and finding 10, or empty."""
    path = ANALYSIS / "metrics_umap_blocks.json"
    if not path.exists():
        return "", ""
    m = json.loads(path.read_text())
    cfg, S, P, F = m["settings"], m["single centre"], m["sampled patches"], m["frames"]
    k_map, k_in = "centre offset R2, 15 map neighbours", "centre offset R2, 15 neighbours in the 50-dim input"
    k_full, k_lin = "centre offset R2, 15 neighbours in the full features", "centre offset R2, linear read-out (step 14)"
    pages = next(s for s in S if "current pages" in s)
    none = -1 / cfg["knn k for offsets"]

    def name(s):
        if s.isdigit():
            return f"Block {s}"
        return ("Blocks " + s.replace("+", " + ")) if s[0].isdigit() else s[0].upper() + s[1:]

    def spread(table, key, scale=100):
        v = [e[key] for by in table.values() for e in by.values()]
        return f"{scale * min(v):.0f}% to {scale * max(v):.0f}%"

    t_single = md_table(
        ["Block set", "Linear read-out (step 14)", "15 neighbors, full features", "15 neighbors, 50 dimensions",
         "15 neighbors, 2-D map (Euclidean)", "15 neighbors, 2-D map (cosine)"],
        [[name(s), "not scored" if e["euclidean"][k_lin] is None else e["euclidean"][k_lin], e["euclidean"][k_full],
          e["euclidean"][k_in], e["euclidean"][k_map], e["cosine"][k_map]] for s, e in S.items()])
    t_trust = md_table(
        ["Maps of", "Points", "Feature-space neighbors kept", "Pixel neighbors kept", "Neighbors shared by two seeds"],
        [["Sampled patches", f"{cfg['sampled patches']:,}", spread(P, "feature neighbours kept"), spread(P, "pixel neighbours kept"),
          spread(P, "seed agreement")],
         ["Patches with one strong center", f"{cfg['single-centre patches']:,}", spread(S, "feature neighbours kept"), "not scored",
          spread(S, "seed agreement")],
         ["Frames", f"{cfg['frames']:,}", spread(F, "feature neighbours kept"), spread(F, "pixel neighbours kept"),
          spread(F, "seed agreement")]])
    t_frames = md_table(
        ["Frame described by", "Pixel neighbors kept (Euclidean)", "Pixel neighbors kept (cosine)",
         "Nearest is same crystal (Euclidean)", "Nearest is same crystal (cosine)"],
        [[("Mean token, " + name(s)[0].lower() + name(s)[1:]) if s[0].isdigit() or s.startswith("all") else name(s),
          e["euclidean"]["pixel neighbours kept"], e["cosine"]["pixel neighbours kept"],
          e["euclidean"]["nearest: same crystal"], e["cosine"]["nearest: same crystal"]] for s, e in F.items()])
    other = m["other settings"]
    settings = sorted({k.split(" | ", 2)[2] for k in other})
    extra = cfg["sets"][2]
    t_other = md_table(
        ["Setting (Euclidean, seed 0)", "Sampled patches: feature neighbors kept", "One strong center: feature neighbors kept",
         "One strong center: offset R² from the map"],
        [[st.replace("n=", "neighbors ").replace(" | min_dist=", ", min_dist "),
          other[f"sampled patches | {extra} | {st}"]["feature neighbours kept"],
          other[f"single centre | {extra} | {st}"]["feature neighbours kept"],
          other[f"single centre | {extra} | {st}"][k_map]] for st in settings])
    in_map = {(s, d): e[d][k_map] for s, e in S.items() for d in e}
    best_set, best_d = max(in_map, key=in_map.get)
    full = {s: e["euclidean"][k_full] for s, e in S.items()}
    best_full = max(full, key=full.get)
    cosine_wins = sum(e["cosine"]["pixel neighbours kept"] > e["euclidean"]["pixel neighbours kept"] for e in F.values())
    frame_best = max(((s, d) for s, e in F.items() for d in e), key=lambda sd: F[sd[0]][sd[1]]["pixel neighbours kept"])
    fb = F[frame_best[0]][frame_best[1]]
    before = ""
    if (ANALYSIS / "metrics_maps.json").exists():
        old = json.loads((ANALYSIS / "metrics_maps.json").read_text())["frames"]
        before = f" The best frame map on the pages kept {100 * max(e['pixel neighbours kept'] for e in old.values()):.0f}%."
    section = f"""
### UMAP maps for the block sets that read the center best

The maps on the pages use blocks 2, 5, 8 and 11, which were chosen before the block search, with one seed and
Euclidean distance. Here the maps are redrawn for the sets that read the position of a Bragg center best
(block 3, blocks 2 + 3, 2 + 3 + 4, 2 + 3 + 8 and 2 + 3 + 4 + 8), for the best set on dynamical frames
(1 + 2 + 3 + 4 + 7 + 10 + 11), for all twelve blocks, and for blocks 2, 5, 8 and 11 under the same settings. Tokens
are standardized, reduced with PCA to {cfg['pca dims']} dimensions and mapped with UMAP ({cfg['neighbours']} neighbors,
min_dist {cfg['min_dist']}), with Euclidean and with cosine distance and {len(cfg['seeds'])} seeds each. Three
populations are mapped: the {cfg['sampled patches']:,} patches the pages draw, {cfg['single-centre patches']:,} patches
that hold exactly one strong center, and the {cfg['frames']:,} frames.

**Does a map place patches by where the center sits?** For the patches with one strong center, the offset of the
center inside its patch is predicted as the mean over the {cfg['knn k for offsets']} nearest patches of the fit
crystals and scored on held-out crystals (R², mean of row and column, {len(cfg['splits'])} splits). Neighbors are
taken in the full standardized features, in the 50 dimensions given to UMAP, and in the 2-D map. A map with no
information about the offset scores about {none:.2f}, because averaging {cfg['knn k for offsets']} unrelated neighbors
adds noise.

{t_single}

- **The block choice matters for neighborhoods.** In the full features, neighbors predict the offset with
  {full[best_full]:.2f} for {name(best_full)[0].lower() + name(best_full)[1:]} and {full[pages]:.2f} for blocks 2 + 5 + 8 + 11.
- **PCA to 50 dimensions keeps it; UMAP to two dimensions loses it.** The best map
  ({name(best_set)[0].lower() + name(best_set)[1:]}, {best_d}) scores {in_map[(best_set, best_d)]:.2f}. The maps of
  blocks 2 + 5 + 8 + 11 score {in_map[(pages, 'euclidean')]:.2f} and {in_map[(pages, 'cosine')]:.2f}, the level of no
  information.
- No 2-D map therefore shows where a Bragg center sits. The read-out, not the map, is the way to see it.

![](figures/umap_blocks_single_row.png)

*Patches with one strong center, colored by the row offset of the center in its patch (Euclidean, seed 0).
Colors are mixed throughout every panel.*

**How far can the maps be trusted?** Share of a point's 10 nearest neighbors that are also among its 10 nearest in
the map, over all block sets and both distances:

{t_trust}

- **Patch maps are reliable only at coarse scale.** They keep few of a patch's nearest neighbors, and two seeds
  agree on few of them, so fine structure in a patch map should not be read. Coarse structure holds: the nearest
  point in the map shares the convergence angle in {spread(P, 'nearest: same angle')} of cases, against about a
  third by chance.
- **Frame maps hold up much better.** With cosine distance they keep more pixel neighbors than with Euclidean distance in
  {cosine_wins} of {len(F)} frame descriptions. The best frame map ({name(frame_best[0])[0].lower() + name(frame_best[0])[1:]},
  {frame_best[1]}) keeps {100 * fb['pixel neighbours kept']:.0f}% of pixel neighbors, and its nearest frame is the same
  crystal {100 * fb['nearest: same crystal']:.0f}% of the time.{before}

{t_frames}

![](figures/umap_blocks_frames_thickness.png)

*Frames, colored by thickness (cosine, seed 0). Strands run from thin to thick in every panel.*

Other UMAP settings, for blocks {extra.replace('+', ' + ')}:

{t_other}

A smaller min_dist keeps slightly more neighbors; more neighbors or a larger min_dist keep fewer. The maps and the
page `umap_blocks.html` that shows them side by side are with the interactive pages, not in this folder. The page
`umap_interactive.html` (`17_umap_interactive.py`) draws the same saved maps one at a time, with a menu for the
block set, distance, seed and coloring; hovering a point shows its frame and clicking lists its nearest points.
Its colorings include the crystal system and the lattice of the space group, for the crystals where they are known.
"""
    finding = f"""10. **No 2-D map shows where a Bragg center sits; frame maps can be trusted, patch maps only coarsely.** For
   patches with one strong center, the {cfg['knn k for offsets']} nearest patches predict the center offset with R²
   {full[best_full]:.2f} in the full features of {name(best_full)[0].lower() + name(best_full)[1:]} and {full[pages]:.2f} in those of
   blocks 2 + 5 + 8 + 11. After UMAP to two dimensions the best map gives {in_map[(best_set, best_d)]:.2f} and the maps
   of blocks 2 + 5 + 8 + 11 give {in_map[(pages, 'euclidean')]:.2f}, the level of no information ({none:.2f}). Patch maps
   keep {spread(P, 'feature neighbours kept')} of a point's feature-space neighbors and two seeds share
   {spread(P, 'seed agreement')} of them; frame maps keep {spread(F, 'feature neighbours kept')} and seeds share
   {spread(F, 'seed agreement')}.
"""
    return section, finding


def structure_section() -> tuple[str, str]:
    """Crystal structure against the frame maps (20_structure_neighbours.py): a section and finding 11, or empty."""
    path, table_path = ANALYSIS / "metrics_structure.json", ROOT / "outputs" / "crystals.csv"
    if not path.exists() or not table_path.exists():
        return "", ""
    m = json.loads(path.read_text())
    cfg, maps = m["settings"], m["maps"]
    with open(table_path, newline="") as handle:
        crystal = {int(r["number"]): r for r in csv.DictReader(handle)}
    key, top, mean = "same structure, nearest other crystal", "shuffled labels, 95th percentile", "shuffled labels, mean"
    name = lambda s: (("Block " if s.isdigit() else "Blocks ") + s.split(" (")[0].replace("+", " + ")) if s[0].isdigit() else s[0].upper() + s[1:]
    every = [(s, d, e) for s, by in maps.items() for d, e in by.items()]
    table = md_table(["Frames described by", "Crystal system (Euclidean)", "Crystal system (cosine)", "Lattice (Euclidean)", "Lattice (cosine)"],
                     [[name(s), by["euclidean"]["crystal system"][key], by["cosine"]["crystal system"][key],
                       by["euclidean"]["lattice"][key], by["cosine"]["lattice"][key]] for s, by in maps.items()]
                     + [["Labels shuffled among crystals, mean"] + [float(np.mean([e[f][mean] for _, d, e in every if d == dist]))
                                                                    for f in ("crystal system", "lattice") for dist in ("euclidean", "cosine")],
                        ["Labels shuffled among crystals, 95th percentile"] + [float(np.mean([e[f][top] for _, d, e in every if d == dist]))
                                                                               for f in ("crystal system", "lattice") for dist in ("euclidean", "cosine")]])
    span = lambda f: (min(e[f][key] for _, _, e in every), max(e[f][key] for _, _, e in every))
    above = lambda f: sum(1 for _, _, e in every if max(e[f]["p per seed"]) < 0.05)
    ref = lambda f, k: float(np.mean([e[f][k] for _, _, e in every]))
    share = [e["lattice"]["share of matches from the three most frequent pairs"] for _, _, e in every]
    cls = maps["final CLS"]
    pair = lambda a, b: (f"{crystal[a]['formula']} and {crystal[b]['formula']} (crystals {a} and {b}, "
                         + (f"both {crystal[a]['space_group_symbol']}" if crystal[a]['space_group_symbol'] == crystal[b]['space_group_symbol']
                            else f"{crystal[a]['space_group_symbol']} and {crystal[b]['space_group_symbol']}") + ")")
    first = collections.Counter(tuple(e["lattice"]["three most frequent pairs"][0][:2]) for _, _, e in every).most_common(1)[0]
    s_lo, s_hi = span("crystal system")
    l_lo, l_hi = span("lattice")
    n_sys, n_lat = len(cfg["classes"]["crystal system"]), len(cfg["classes"]["lattice"])
    section = f"""### Crystal structure against the frame maps

The catalog structure of each crystal (appendix) was compared with the 2-D frame maps of the previous section. For
every frame, the nearest frame of a different crystal at the same convergence angle was taken, and the share of frames
for which that crystal has the same crystal system, or the same lattice (crystal system with the centering of the space
group), was counted. The reference shuffles the structure labels among the {cfg['crystals']} crystals
{cfg['shuffles']:,} times, which keeps the neighbors and the class sizes. Values are means of three seeds.

{table}

- **Crystal system: weak.** {s_lo:.2f} to {s_hi:.2f} across the {len(every)} maps, against {ref('crystal system', mean):.2f} for
  shuffled labels (95th percentile {ref('crystal system', top):.2f}). {above('crystal system')} of the {len(every)} maps are above
  the 95th percentile in all three seeds. The final CLS token is the clearest
  ({cls['euclidean']['crystal system'][key]:.2f} and {cls['cosine']['crystal system'][key]:.2f}).
- **Lattice: above the shuffled level in {'every map' if above('lattice') == len(every) else f"{above('lattice')} of the {len(every)} maps"}.**
  {l_lo:.2f} to {l_hi:.2f}, against {ref('lattice', mean):.2f} (95th percentile {ref('lattice', top):.2f}).
- **A few pairs of crystals give most of it.** Three pairs give {100 * min(share):.0f}% to {100 * max(share):.0f}% of the
  same-lattice matches of a map. The most frequent pair in {first[1]} of the {len(every)} maps is {pair(*first[0])}.
- In {100 * (1 - s_hi):.0f}% to {100 * (1 - s_lo):.0f}% of cases a frame's nearest other crystal has a different crystal system,
  so the maps do not arrange the frames by structure.

Limits: {cfg['crystals']} crystals in {n_sys} crystal systems and {n_lat} lattices, so each class has few crystals. Every map
is fitted on all crystals, and nothing is predicted for held-out crystals. Only the 2-D maps were scored, not the
features. The structure is the catalog phase, which for one crystal differs from the corrected-structure manifest
(appendix). The page `findings.html`, with the interactive pages, charts these numbers.
"""
    finding = f"""11. **The frame maps follow crystal structure only weakly.** A frame's nearest frame of another crystal at the same
   convergence angle has the same crystal system in {s_lo:.2f} to {s_hi:.2f} of cases across the {len(every)} frame maps,
   against {ref('crystal system', mean):.2f} with the structure labels shuffled among crystals (95th percentile
   {ref('crystal system', top):.2f}); only the final CLS token is clearly above
   ({cls['cosine']['crystal system'][key]:.2f}). It has the same lattice in {l_lo:.2f} to {l_hi:.2f} of cases against
   {ref('lattice', mean):.2f} (95th percentile {ref('lattice', top):.2f}), and three pairs of crystals give
   {100 * min(share):.0f}% to {100 * max(share):.0f}% of those matches.
"""
    return section, finding


def readout_section(st: dict, r_strong: float, r_all: float) -> dict:
    """The linear read-outs (08_readouts.py): corrected findings 2 and 3, their section and the notes that go with them."""
    R = json.loads((ANALYSIS / "metrics_readouts.json").read_text())
    lin, gain, knn, cfg = R["linear"], R["gain over position"], R["knn sensitivity (split 0)"], R["settings"]
    targets = ["n centres", "n strong", "offset row", "offset col"]

    def rng(v):
        return f"{v['mean']:.3f} [{v['min']:.3f}, {v['max']:.3f}]"

    def m(name, target):
        return lin[name][target]["mean"]

    order = (["position only"] + [f"DINO block {b}" for b in (2, 5, 8, 11)]
             + [n for n in lin if n.startswith("DINO blocks") and not n.endswith("position")] + ["raw pixels"])
    table_alone = md_table(["Features", "All centers, count", "Strong centers, count", "Row offset in patch", "Column offset in patch"],
                           [[n] + [rng(lin[n][t]) for t in targets] for n in order])
    table_gain = md_table(["Added to position", "All centers, count", "Strong centers, count"],
                          [[n] + [rng(gain[n][t]) for t in targets[:2]] for n in order[1:]])
    combo_note = ""
    allb = "DINO blocks 2 + 5 + 8 + 11"
    if allb in lin:
        combo_note = (f"\nConcatenating the tokens of several blocks raises the counts a little and lowers the offsets: all four blocks "
                      f"together score {m(allb, 'n strong'):.2f} on the strong-center count and {m(allb, 'offset row'):.2f} and "
                      f"{m(allb, 'offset col'):.2f} on the offsets, against {m('DINO block 2', 'n strong'):.2f}, "
                      f"{m('DINO block 2', 'offset row'):.2f} and {m('DINO block 2', 'offset col'):.2f} for block 2 alone. Block 2 is "
                      f"contained in every combination, so the lower offsets show the read-out fitting worse with more inputs "
                      f"on the same tokens, not information being lost.\n")
    kr, ks = knn["DINO block 2, raw"], knn["DINO block 2, standardized"]
    top5 = R["variance spread"]["DINO block 2"]["share of variance in top 5 features"]
    singles = cfg["single strong test tokens"]
    old = st["scores"]
    g = gain["DINO block 2"]["n strong"]

    finding2 = f"""2. **Position explains most of what a token predicts about how many centers its patch holds.** For the strongest
   {100 * cfg['strong share']:.0f}% of centers per frame, a linear read-out scores R² {m('position only', 'n strong'):.2f} from
   patch position alone, {m('DINO block 2', 'n strong'):.2f} from block-2 tokens and
   {m('DINO block 2 + position', 'n strong'):.2f} from both. Across {len(cfg['splits'])} crystal splits the tokens add
   {g['mean']:.3f} [{g['min']:.3f}, {g['max']:.3f}] to position. For all labeled centers the three figures are
   {m('position only', 'n centres'):.2f}, {m('DINO block 2', 'n centres'):.2f} and {m('DINO block 2 + position', 'n centres'):.2f}.
"""
    finding3 = f"""3. **Block-2 tokens carry part of a center's position inside its patch, and deeper blocks lose it.** For a single
   strong center the row and column offsets are read out with R² {m('DINO block 2', 'offset row'):.2f} and
   {m('DINO block 2', 'offset col'):.2f} from block 2, {m('DINO block 5', 'offset row'):.2f} and
   {m('DINO block 5', 'offset col'):.2f} from block 5, {m('DINO block 8', 'offset row'):.2f} and
   {m('DINO block 8', 'offset col'):.2f} from block 8, and {m('DINO block 11', 'offset row'):.2f} and
   {m('DINO block 11', 'offset col'):.2f} from block 11. Position alone gives {m('position only', 'offset row'):.2f} and
   {m('position only', 'offset col'):.2f}, and the patch's raw pixels {m('raw pixels', 'offset row'):.2f} and
   {m('raw pixels', 'offset col'):.2f}.
"""
    section = f"""### What one token predicts (linear read-out)

Ridge regression on standardized features, from {cfg['train tokens']:,} tokens of fit crystals to
{cfg['test tokens']:,} tokens of held-out crystals, over {len(cfg['splits'])} crystal splits. Entries are R², mean
with the range over splits in brackets. "Position only" is one indicator per patch position, which is the mean of
each position. Strong centers are the strongest {100 * cfg['strong share']:.0f}% of each frame's centers by the
rule's strength `I_G`. The offset columns use patches that hold exactly one strong center ({min(singles):,} to
{max(singles):,} test tokens per split).

{table_alone}

What each feature set adds when it is given together with the position indicators (paired by split):

{table_gain}

Position explains the counts, because strong centers sit near the pattern center (median radius {r_strong:.0f} px,
against {r_all:.0f} px for all centers). Tokens add a few hundredths, and raw pixels add nothing. The offset is
where tokens differ from position: it is readable from block 2 and fades through blocks 5 and 8 to nothing at
block 11.
{combo_note}"""
    knn_note = f"""> **Read the two nearest-neighbor tables below with care; the linear read-out above is the one to rely on.**
> They use distances between unstandardized features, and five of the 384 block-2 features carry
> {100 * top5:.0f}% of the variance. Standardizing changes the block-2 strong-center count from R² {kr['n strong']:.2f}
> to {ks['n strong']:.2f} and the offsets from {kr['offset row']:.2f} and {kr['offset col']:.2f} to
> {ks['offset row']:.2f} and {ks['offset col']:.2f}. Their "position only" row uses 15 neighbors among about 230
> tokens per position, which understates position: it shows {old['position only']['n strong centres (R2)']:.2f} on the
> strong-center count where one indicator per position gives {m('position only', 'n strong'):.2f}.
"""
    relation1 = f"""- A center's position inside its patch is partly readable from block 2 (R² {m('DINO block 2', 'offset row'):.2f} and
  {m('DINO block 2', 'offset col'):.2f}) and not from block 11 ({m('DINO block 11', 'offset row'):.2f} and
  {m('DINO block 11', 'offset col'):.2f}). That ordering matches the registered finding that block 2 reads the frame
  and later blocks do not, and its modest size fits Stage 2B (`PRIORITIZE_READOUT`: maxima tied to the token grid)."""
    changes = f"""## Changes since the first version

- **Findings 2 and 3 are replaced.** The first version said that tokens recover the strong-center count with R²
  {old['DINO block 2']['n strong centres (R2)']:.2f} against {old['position only']['n strong centres (R2)']:.2f} from
  position alone, and a center's position inside its patch with R² {old['DINO block 2']['offset row (R2)']:.2f} and
  {old['DINO block 2']['offset col (R2)']:.2f}. Those came from nearest neighbors on unstandardized features with a
  15-neighbor position control. With a linear read-out and one indicator per position, position alone scores
  {m('position only', 'n strong'):.2f} on the count, and block 2 scores {m('DINO block 2', 'offset row'):.2f} and
  {m('DINO block 2', 'offset col'):.2f} on the offsets.
- **Finding 5 is reworded and findings 6, 7 and 8 are new**, from a study of frame neighbors with standardized
  features, a study of thirteen physical quantities, and a search over all twelve transformer blocks.
- **Findings 9 and 10 are new**, added after the second version: the center and intensity read-outs scored
  separately by convergence angle, thickness, scattering regime and disk overlap, and UMAP maps for the block sets
  that read the center best, with three seeds and two distances.
- **Finding 11 is new**, with the crystal structures in the appendix: the catalog structure of each crystal became
  available after the third version, and the frame maps were compared with it.
- **The first-version nearest-neighbor tables are kept** and marked as scale-dependent.
"""
    return {"finding2": finding2, "finding3": finding3, "section": section, "knn_note": knn_note, "relation1": relation1,
            "changes": changes}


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
    # Crystal structure where 18_crystals.py found it; the diffraction files themselves carry none.
    structure = {}
    if (ROOT / "outputs" / "crystals.csv").exists():
        with open(ROOT / "outputs" / "crystals.csv", newline="") as handle:
            structure = {int(r["number"]): r for r in csv.DictReader(handle)}
    known = [i for i in range(len(specimens)) if structure.get(i, {}).get("crystal_system")]
    with_group = [i for i in known if structure[i]["space_group_symbol"]]
    field = lambda i, k: structure.get(i, {}).get(k) or "unknown"
    t_crystals = md_table(
        ["#", "Crystal (archive folder)", "Formula", "Crystal system", "Space group", "Point group", "Materials Project ID", "Files",
         "Role here", "Named in repository"],
        [[i, f"`{u}`", field(i, "formula"), field(i, "crystal_system") + ("*" if structure.get(i, {}).get("note") else ""),
          f"{structure[i]['space_group_symbol']} ({structure[i]['space_group_number']})" if i in with_group else "unknown",
          field(i, "point_group"), field(i, "mat_id"), int(files_per[i]), "held out" if i in held_out else "fit",
          "V1 held-out list" if u in in_heldout_list else ("yes" if u in in_repo else "no")] for i, u in enumerate(specimens)])
    from_table = [i for i in known if structure[i]["source"].startswith("catalog table")]
    confirmed = [i for i in from_table if "agrees with" in structure[i]["source"]]
    crystal_note = (
        f"The crystal number used in the pages is the row number below. The diffraction files carry no structure metadata, "
        f"so the structures were added after the analyses; only the frame maps are compared with them (finding 11). The crystal "
        f"system is known for {len(known)} of {len(specimens)} crystals and the space group for {len(with_group)} "
        f"(`scripts/18_crystals.py`, `results/crystals.csv`). {len(from_table)} rows are the catalog phase from the Stage 1 "
        f"specimen table of the registered pipeline, joined by folder UUID and supplied to this analysis as a table; "
        f"{len(confirmed)} of them ({', '.join(str(i) for i in confirmed) or 'none'}) could be checked here against a second "
        f"source (the dataset's own `simulation_dataframe.pkl` for the crystal, or a catalog row in this repository's "
        f"tracked text) and agree. Space-group symbols are the international short symbols.")
    crystal_notes = "\n".join(f"\\* Crystal {i}: the row gives the catalog phase. Second assignment, {structure[i]['note']}."
                              for i in known if structure[i].get("note"))

    neighbours, finding6, finding5_extra = neighbour_section()
    ro = readout_section(st, r_strong, r_all)
    physics, finding7 = physics_section()
    blocks_text, finding8 = blocks_section()
    conditions_text, finding9 = conditions_section()
    umap_text, finding10 = umap_section()
    structure_text, finding11 = structure_section()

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
{ro['finding2']}{ro['finding3']}4. **Frame-level features follow convergence angle and thickness.** From the mean block-2 token, held-out angle
   accuracy is {b2['angle, held-out (acc.)']:.2f} and thickness R² is {b2['thickness, held-out (R2)']:.2f}; pooled
   raw pixels give {raw['angle, held-out (acc.)']:.2f} and {raw['thickness, held-out (R2)']:.2f}.
5. **Crystal identity carries across convergence angles only weakly.** With the mean block-2 token the nearest
   frame is the same crystal {100 * b2['retrieval (all frames)'][same]:.0f}% of the time, but among frames at another
   angle only {100 * b2['retrieval (all frames)'][cross]:.0f}% (chance {100 * chance:.0f}%). The CLS token reaches
   {100 * cls['retrieval (all frames)'][cross]:.0f}%.{finding5_extra}
{finding6}{finding7}{finding8}{finding9}{finding10}{finding11}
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

{ro['changes']}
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

{ro['section']}
{ro['knn_note']}
### What one token predicts, all labeled centers (nearest neighbors)

{t_knn}

The offset columns use the {p['knn']['single-centre test tokens']:,} held-out test tokens that hold exactly one center.

### What one token predicts, strongest centers only (nearest neighbors)

The strongest {100 * st['share of centres']:.0f}% of each frame's centers by the rule's strength `I_G`.
{100 * st['held-out patches with a strong centre']:.1f}% of held-out patches hold one. The offset columns use
{st['held-out single-strong-centre tokens']:,} test tokens, so they are the least certain numbers here.

{t_strong}

Position alone predicts whether a patch has a strong center as well as the token does.

### By transformer block (all labeled centers, nearest neighbors)

{t_blocks}

The count R² rises with depth while intensity R² falls. The linear read-out shows the same rise in the count,
together with the loss of the within-patch offset.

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
{neighbours}{physics}{blocks_text}{conditions_text}{umap_text}{structure_text}
## Relation to the registered results

{ro['relation1']}
- The strong position and angle content of the tokens fits the Stage 3C result that a wrong-frame control matched
  the hybrid's gain through angle, depth and acquisition cues.
- Nothing here bears on the physical-SSL versus original comparison, which needs the archived encoders.

## Limits

- The clusters and the nearest-neighbor tables use unstandardized tokens, whose distances are set by a few
  high-variance features. They describe the dominant structure of the tokens, which is brightness and position, and
  not everything the tokens hold.
- The clusters and the nearest-neighbor tables use one split of {len(specimens)} crystals; the linear read-outs and
  the frame-neighbor study use five. Clean frames only, one simulated data source.
- Cluster agreement depends on k; the tables for k = 5 to 20 are in `results/metrics.json`.
- UMAP distorts distances. Two neighbor settings ({s['umap_neighbors'][0]} and {s['umap_neighbors'][1]}) were run;
  the figures use {s['umap_neighbors'][0]}.
- The crystal label is the archive folder. Crystal system and formula are known for {len(known)} of the
  {len(specimens)} crystals (appendix). They were added after the analyses, and only the frame maps are compared with
  them (finding 11).

## Reproduce

See `README.md`. The scripts in `scripts/` run in order on CPU; feature extraction took about seven minutes
and the analysis about thirteen on four cores. The interactive pages (67 MB with the frame images) are built by
`scripts/04_html.py` and are not in this folder.

## Appendix: crystals used

{crystal_note}

{t_crystals}

{crystal_notes}
"""
    if REVIEW.exists():
        shutil.rmtree(REVIEW)
    (REVIEW / "results").mkdir(parents=True)
    shutil.copytree(FIGURES, REVIEW / "figures")
    shutil.copytree(ROOT / "scripts", REVIEW / "scripts", ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("metrics.json", "metrics_strong.json", "metrics_neighbours.json", "metrics_readouts.json",
                 "metrics_physics.json", "metrics_maps.json", "metrics_blocks.json", "metrics_conditions.json",
                 "metrics_umap_blocks.json", "metrics_structure.json"):
        if (ANALYSIS / name).exists():
            shutil.copy(ANALYSIS / name, REVIEW / "results" / name)
    if (ROOT / "outputs" / "crystals.csv").exists():
        shutil.copy(ROOT / "outputs" / "crystals.csv", REVIEW / "results" / "crystals.csv")
    note = ("> This folder is a copy of an analysis that was run outside this repository, on a separate machine. The paths\n"
            "> below are that machine's. Start with [REPORT.md](REPORT.md).\n\n")
    (REVIEW / "README.md").write_text(note + (ROOT / "README.md").read_text())
    if (ROOT / "notes").exists():
        shutil.copytree(ROOT / "notes", REVIEW / "notes")
    (REVIEW / "REPORT.md").write_text(report)
    size = sum(q.stat().st_size for q in REVIEW.rglob("*") if q.is_file())
    print(f"wrote {REVIEW} ({size / 1e6:.1f} MB, {sum(1 for q in REVIEW.rglob('*') if q.is_file())} files)")
    print(f"V1 held-out list: {in_heldout_list}; named in repository: {len(in_repo)} of {len(specimens)}")


if __name__ == "__main__":
    main()
