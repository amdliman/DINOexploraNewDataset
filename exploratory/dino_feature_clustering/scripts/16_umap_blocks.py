"""Step 16. UMAP maps for the block sets that read the Bragg centre best, with seeds, two distances and scores.

    .venv/bin/python scripts/16_umap_blocks.py            # about 40 min on 4 cores
    .venv/bin/python scripts/16_umap_blocks.py --quick    # small smoke test, separate output files
    .venv/bin/python scripts/16_umap_blocks.py --page-only   # rewrite the page from the saved maps

The maps on the pages use blocks 2, 5, 8 and 11, chosen before the block search of step 14, with one seed and
Euclidean distance. This step redraws the maps for the sets step 14 and step 15 found best for the position of a
Bragg centre, and checks how far the maps can be trusted.

Block sets
    3, 2+3, 2+3+4, 2+3+8, 2+3+4+8      best single block, best pair, and the top sets of step 14 for Bragg position
                                       (2+3+4+7 and 2+3+7 score the same to 0.002 and are left out)
    1+2+3+4+7+10+11                    best set of step 15 on dynamical frames
    all twelve
    2+5+8+11                           the set the current pages draw, for comparison under the same settings

Three populations, each standardized per feature (statistics over all tokens) and reduced with PCA to 50
dimensions before UMAP, as on the pages
    sampled patches     the 40,000 patches the pages draw
    single centre       20,000 of the 51,556 patches that hold exactly one strong centre
    frames              the 2,500 frames, as the mean patch token of the set's blocks; also the mean of block 0
                        with the final CLS token (best frame-level set of step 14) and the final CLS token alone

Every map is drawn with Euclidean and with cosine distance, three seeds each (15 neighbours, min_dist 0.1). For
blocks 2+3+4 the settings 50 neighbours, min_dist 0.0 and min_dist 0.5 are drawn as well (Euclidean, seed 0).

Scores (k = 10 neighbours unless stated)
    feature neighbours kept   share of a point's 10 nearest in the full standardized feature space, by the map's
                              own distance, that are among its 10 nearest in the map
    input neighbours kept     the same against the 50-dimensional input UMAP was given
    pixel neighbours kept     the same against the 10 nearest by raw pixels (as step 12)
    seed agreement            share of a point's 10 nearest in the map that are also its 10 nearest in the map of
                              another seed (mean over the three pairs of seeds)
    nearest: ...              what the nearest point in the map shares, against a random other point
    centre offset R2          single-centre patches only: the row and column offset of the centre inside its patch
                              predicted as the mean over the 15 nearest patches of the fit crystals, scored on
                              held-out crystals over the three splits of step 14. Given for the map, for the
                              50-dimensional input and for the full feature space; step 14's linear read-out is
                              quoted beside them.

Outputs: ``outputs/analysis/metrics_umap_blocks.json``, ``outputs/analysis/umap_blocks.npz`` (the maps),
``outputs/html/umap_blocks.html`` (the maps side by side, as images), two figures for the report in
``outputs/figures/``. Scratch files in ``outputs/analysis/tmp_umap/``.
"""

import argparse
import importlib.util
import itertools
import json
import multiprocessing as mp
import os
import shutil
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "outputs" / "features"
ANALYSIS = ROOT / "outputs" / "analysis"
HTML = ROOT / "outputs" / "html"
FIGURES = ROOT / "outputs" / "figures"
ALL = tuple(range(12))
SETS = (("3", (3,)), ("2+3", (2, 3)), ("2+3+4", (2, 3, 4)), ("2+3+8", (2, 3, 8)), ("2+3+4+8", (2, 3, 4, 8)),
        ("1+2+3+4+7+10+11", (1, 2, 3, 4, 7, 10, 11)), ("all twelve", ALL), ("2+5+8+11 (current pages)", (2, 5, 8, 11)))
METRICS = ("euclidean", "cosine")
SEEDS = (0, 1, 2)
NEIGHBORS, MIN_DIST = 15, 0.1
EXTRA_SET = "2+3+4"
EXTRA = ((50, 0.1), (15, 0.0), (15, 0.5))
PCA_DIMS = 50
N_SINGLE = 20_000
K, KNN_K = 10, 15
SPLITS = (0, 1, 2)
N_HELD_OUT = 10
DIM = 384
WORKERS = 4
FRAME_EXTRA = ("mean of block 0 + final CLS", "final CLS")
START = time.time()


def log(message: str) -> None:
    print(f"[{time.time() - START:6.0f} s] {message}", flush=True)


def brute(q: np.ndarray, r: np.ndarray | None, k: int, chunk: int = 1000) -> dict:
    """The k nearest rows of ``r`` to every row of ``q`` by Euclidean and by cosine distance, sharing the products.

    ``r=None`` searches ``q`` itself and leaves each row out of its own neighbours."""
    q = np.ascontiguousarray(q, np.float32)
    itself = r is None
    r = q if itself else np.ascontiguousarray(r, np.float32)
    rsq = np.einsum("ij,ij->i", r, r, dtype=np.float64)
    rnorm = np.sqrt(rsq) + 1e-12
    out = {m: np.empty((len(q), k), np.int32) for m in METRICS}
    for i in range(0, len(q), chunk):
        g = (q[i:i + chunk] @ r.T).astype(np.float64)
        for m, d in (("euclidean", rsq[None, :] - 2 * g), ("cosine", -g / rnorm[None, :])):
            if itself:
                d[np.arange(len(d)), np.arange(i, i + len(d))] = np.inf
            part = np.argpartition(d, k, axis=1)[:, :k]
            order = np.argsort(np.take_along_axis(d, part, 1), axis=1)
            out[m][i:i + chunk] = np.take_along_axis(part, order, 1)
    return out


def knn_map(x: np.ndarray, k: int) -> np.ndarray:
    from sklearn.neighbors import NearestNeighbors
    return NearestNeighbors(n_neighbors=k + 1).fit(x).kneighbors(x, return_distance=False)[:, 1:]


def kept(a: np.ndarray, b: np.ndarray) -> float:
    return float((a[:, :, None] == b[:, None, :]).any(2).mean())


def offset_r2(neighbours_of_test, off: np.ndarray, test: np.ndarray) -> float:
    """R2 (mean of row and column) of the offsets of held-out points predicted as the mean over their neighbours.

    ``neighbours_of_test`` holds, for every held-out point, indices into the fit points."""
    t, p = off[test], off[~test][neighbours_of_test].mean(1)
    return float((1 - ((t - p) ** 2).sum(0) / ((t - t.mean(0)) ** 2).sum(0)).mean())


def run_map(job: tuple) -> tuple:
    """One UMAP map; runs in a worker process."""
    key, z_path, out_path, metric, seed, neighbours, min_dist = job
    import umap
    start = time.time()
    z = np.load(z_path)
    emb = umap.UMAP(n_neighbors=min(neighbours, len(z) - 1), min_dist=min_dist, metric=metric,
                    random_state=seed).fit_transform(z)
    np.save(out_path, emb.astype(np.float32))
    return key, time.time() - start


def key_of(pop: str, name: str, metric: str, seed: int, neighbours: int = NEIGHBORS, min_dist: float = MIN_DIST) -> str:
    return f"{pop}|{name}|{metric}|seed {seed}|n={neighbours}|min_dist={min_dist}"


def summary(rows: list[dict]) -> dict:
    """Mean over seeds, and the range where seeds differ."""
    out = {}
    for k in rows[0]:
        v = [r[k] for r in rows]
        out[k] = float(np.mean(v))
        if len(v) > 1:
            out[k + " (range over seeds)"] = [float(min(v)), float(max(v))]
    return out


VIRIDIS = np.array([[68, 1, 84], [72, 40, 120], [62, 74, 137], [49, 104, 142], [38, 130, 142], [31, 158, 137], [53, 183, 121],
                    [109, 205, 89], [180, 222, 44], [253, 231, 37]], np.float64)


def colours(v: np.ndarray, lo: float, hi: float) -> np.ndarray:
    t = np.clip((np.asarray(v, np.float64) - lo) / (hi - lo), 0, 1) * (len(VIRIDIS) - 1)
    i = np.minimum(t.astype(np.int64), len(VIRIDIS) - 2)
    return (VIRIDIS[i] + (t - i)[:, None] * (VIRIDIS[i + 1] - VIRIDIS[i])).round().astype(np.uint8)


def sheet(panels: list, values: np.ndarray, label: str, lo: float, hi: float, ticks: list | None = None, dot: int = 2,
          cell: int = 330):
    """One image: a grid of maps in two rows, every point drawn, coloured by ``values``, with a colour bar."""
    from PIL import Image, ImageDraw, ImageFont
    font = ImageFont.load_default(size=15)
    small = ImageFont.load_default(size=13)
    ncols, head, pad, bar = int(np.ceil(len(panels) / 2)), 28, 10, 110
    img = np.full((2 * (cell + head), ncols * cell + bar, 3), 255, np.uint8)
    order = np.random.default_rng(1).permutation(len(values))                # drawing order, so no value sits on top
    rgb = colours(values, lo, hi)[order]
    for i, (_, xy) in enumerate(panels):
        r, c = divmod(i, ncols)
        xy = xy[order].astype(np.float64)
        centre, span = (xy.max(0) + xy.min(0)) / 2, (xy.max(0) - xy.min(0)).max() + 1e-9
        u = (xy - centre) / span + 0.5
        px = (c * cell + pad + u[:, 0] * (cell - 2 * pad - dot)).astype(np.int64)
        py = (r * (cell + head) + head + pad + (1 - u[:, 1]) * (cell - 2 * pad - dot)).astype(np.int64)
        for dy in range(dot):
            for dx in range(dot):
                img[py + dy, px + dx] = rgb
    top, bottom, left = head + 30, 2 * (cell + head) - 30, ncols * cell + 30
    ramp = colours(np.linspace(hi, lo, bottom - top), lo, hi)
    img[top:bottom, left:left + 18] = ramp[:, None, :]
    picture = Image.fromarray(img)
    draw = ImageDraw.Draw(picture)
    for i, (title, _) in enumerate(panels):
        r, c = divmod(i, ncols)
        draw.text((c * cell + cell / 2, r * (cell + head) + head / 2), title, fill=(30, 30, 30), font=font, anchor="mm")
    draw.text((left - 12, head + 8), label, fill=(30, 30, 30), font=small)
    for value, text in ticks or [(v, f"{v:g}") for v in np.linspace(lo, hi, 5)]:
        y = bottom - (value - lo) / (hi - lo) * (bottom - top)
        draw.text((left + 24, y), text, fill=(30, 30, 30), font=small, anchor="lm")
    return picture


def write_page(maps: dict, rows_a: np.ndarray, rows_b: np.ndarray, patch_names: list, frame_names: list, off_all: np.ndarray,
               folder: Path, figures: Path | None) -> None:
    """``umap_blocks.html``: the maps of seed 0 side by side, as images. Two of them are also saved as report figures."""
    import base64
    import io
    labels = np.load(ROOT / "outputs" / "labels.npz")
    physics = np.load(ANALYSIS / "physics_targets.npz")
    base = np.load(ANALYSIS / "patch.npz")
    alpha, thick = labels["frame_alpha_mrad"].astype(np.float64), labels["frame_thickness"].astype(np.float64)
    offsets = off_all[rows_b]
    strong = np.minimum(physics["n strong"].reshape(-1)[rows_a], 2).astype(np.float64)
    radius = base["prop_radius"].reshape(-1)[rows_a].astype(np.float64)
    angle_ticks = [(0, "1"), (1, "2"), (2, "4")]
    title = lambda s: f"blocks {s}" if s[0].isdigit() else s

    def grid(pop: str, metric: str, names: list) -> list:
        return [(title(nm), maps[key_of(pop, nm, metric, 0)]) for nm in names]

    single_e, single_c = grid("single centre", "euclidean", patch_names), grid("single centre", "cosine", patch_names)
    sampled_e, sampled_c = grid("sampled patches", "euclidean", patch_names), grid("sampled patches", "cosine", patch_names)
    frames_e, frames_c = grid("frames", "euclidean", frame_names), grid("frames", "cosine", frame_names)
    sections = [
        ("Patches with one strong centre, coloured by the row offset of the centre in its patch (px). Euclidean distance.",
         sheet(single_e, offsets[:, 0], "row offset (px)", 0, 16), "umap_blocks_single_row.png"),
        ("Patches with one strong centre, coloured by the column offset (px). Euclidean distance.",
         sheet(single_e, offsets[:, 1], "column offset (px)", 0, 16), None),
        ("Patches with one strong centre, coloured by the row offset (px). Cosine distance.",
         sheet(single_c, offsets[:, 0], "row offset (px)", 0, 16), None),
        ("Sampled patches, coloured by the number of strong centres (2 = two or more). Euclidean distance.",
         sheet(sampled_e, strong, "strong centres", 0, 2, [(0, "0"), (1, "1"), (2, "2+")]), None),
        ("Sampled patches, coloured by the number of strong centres. Cosine distance.",
         sheet(sampled_c, strong, "strong centres", 0, 2, [(0, "0"), (1, "1"), (2, "2+")]), None),
        ("Sampled patches, coloured by distance from the pattern centre (px). Euclidean distance.",
         sheet(sampled_e, radius, "radius (px)", 0, 180), None),
        ("Sampled patches, coloured by convergence angle (mrad). Euclidean distance.",
         sheet(sampled_e, np.log2(alpha[rows_a // 256]), "angle (mrad)", 0, 2, angle_ticks), None),
        ("Frames, coloured by thickness (A). Euclidean distance.", sheet(frames_e, thick, "thickness (A)", 20, 500, dot=3), None),
        ("Frames, coloured by thickness (A). Cosine distance.", sheet(frames_c, thick, "thickness (A)", 20, 500, dot=3),
         "umap_blocks_frames_thickness.png"),
        ("Frames, coloured by convergence angle (mrad). Cosine distance.",
         sheet(frames_c, np.log2(alpha), "angle (mrad)", 0, 2, angle_ticks, dot=3), None)]
    body = ""
    for heading, picture, name in sections:
        buffer = io.BytesIO()
        picture.save(buffer, format="PNG", optimize=True)
        if figures is not None and name:
            (figures / name).write_bytes(buffer.getvalue())
        body += (f"<h2>{heading}</h2><img alt=\"{heading}\" style=\"max-width:100%\" "
                 f"src=\"data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode()}\">")
    intro = (f"<p>UMAP maps of standardized DINO patch tokens for the block sets that read the position of a Bragg centre best, "
             f"beside the set the other pages use. PCA to {PCA_DIMS} dimensions, then UMAP with {NEIGHBORS} neighbours and min_dist "
             f"{MIN_DIST}; seed 0 is drawn and every point is shown. Scores for every map, three seeds and both distances are in "
             f"<code>metrics_umap_blocks.json</code>.</p><p><a href=\"index.html\">Back to the index</a></p>")
    page = (f"<!doctype html><html><head><meta charset='utf-8'><title>UMAP maps by block set</title>"
            f"<style>body{{font-family:sans-serif;margin:24px;max-width:1500px}}h2{{font-size:16px;margin-top:32px}}</style>"
            f"</head><body><h1>UMAP maps by block set</h1>{intro}{body}</body></html>")
    target = folder / "umap_blocks.html"
    target.write_text(page)
    log(f"page written: {target} ({target.stat().st_size / 1e6:.1f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="small smoke test with separate output files")
    parser.add_argument("--page-only", action="store_true", help="rewrite the page from the saved maps")
    args = parser.parse_args()
    quick = args.quick
    if args.page_only:
        spec14 = importlib.util.spec_from_file_location("blocks14", ROOT / "scripts" / "14_blocks.py")
        b14 = importlib.util.module_from_spec(spec14)
        spec14.loader.exec_module(b14)
        saved = np.load(ANALYSIS / "umap_blocks.npz")
        _, off_all = b14.targets_of_patches(np.load(ROOT / "outputs" / "labels.npz"))
        write_page({k: saved[k] for k in saved.files if "|" in k}, saved["rows_sampled"], saved["rows_single"],
                   [s[0] for s in SETS], [s[0] for s in SETS] + list(FRAME_EXTRA), off_all, HTML, FIGURES)
        return
    tag = "_quick" if quick else ""
    sets = SETS[:3] if quick else SETS
    seeds = SEEDS[:2] if quick else SEEDS
    tmp = ANALYSIS / f"tmp_umap{tag}"
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)

    spec14 = importlib.util.spec_from_file_location("blocks14", ROOT / "scripts" / "14_blocks.py")
    b14 = importlib.util.module_from_spec(spec14)
    spec14.loader.exec_module(b14)
    from sklearn.decomposition import PCA
    from sklearn.neighbors import NearestNeighbors

    labels = np.load(ROOT / "outputs" / "labels.npz")
    physics = np.load(ANALYSIS / "physics_targets.npz")
    base = np.load(ANALYSIS / "patch.npz")
    n = len(labels["frame_file"])
    n_spec = len(labels["specimens"])
    spec, alpha = labels["frame_specimen"].astype(np.int64), labels["frame_alpha_mrad"]
    thick = labels["frame_thickness"].astype(np.float64)
    _, off_all = b14.targets_of_patches(labels)

    rng = np.random.default_rng(0)
    rows_a = base["umap_rows"]
    single = np.flatnonzero(off_all[:, 0] >= 0)
    rows_b = np.sort(rng.choice(single, min(N_SINGLE, len(single)), replace=False))
    if quick:
        rows_a, rows_b = np.sort(rng.choice(rows_a, 3000, replace=False)), np.sort(rng.choice(rows_b, 2500, replace=False))
    union = np.union1d(rows_a, rows_b)
    rows = {"sampled patches": rows_a, "single centre": rows_b}
    pos = {p: np.searchsorted(union, r) for p, r in rows.items()}
    log(f"{len(rows_a)} sampled patches, {len(rows_b)} single-centre patches of {len(single)}")

    # ---- features: one pass for the statistics, the selected patch tokens and the mean token of every frame
    tokens = [np.load(FEATURES / f"tokens_b{b:02d}.npy", mmap_mode="r") for b in ALL]
    d = len(ALL) * DIM
    total, total_sq = np.zeros(d), np.zeros(d)
    raw, frame_mean = [], np.empty((n, d), np.float32)
    for f0 in range(0, n, 25):
        x = np.concatenate([t[f0:f0 + 25].astype(np.float32).reshape(-1, DIM) for t in tokens], 1)
        x64 = x.astype(np.float64)
        total += x64.sum(0); total_sq += (x64 ** 2).sum(0)
        frame_mean[f0:f0 + 25] = x.reshape(-1, 256, d).mean(1)
        inside = union[(union >= f0 * 256) & (union < (f0 + 25) * 256)] - f0 * 256
        raw.append(x[inside])
    mean = total / (n * 256)
    std = np.sqrt(np.maximum(total_sq / (n * 256) - mean ** 2, 0)) + 1e-6
    feats = (np.concatenate(raw) - mean.astype(np.float32)) / std.astype(np.float32)
    del raw
    log(f"features ready {feats.shape}")

    cols_of = lambda blocks: np.concatenate([np.arange(b * DIM, (b + 1) * DIM) for b in blocks])
    standard = lambda v: (v - v.mean(0)) / (v.std(0) + 1e-6)
    cls = np.load(FEATURES / "cls_blocks.npy").astype(np.float32)
    frame_sets = [(name, standard(frame_mean[:, cols_of(blocks)])) for name, blocks in sets]
    frame_sets += [(FRAME_EXTRA[0], standard(np.concatenate([frame_mean[:, :DIM], cls[:, 11]], 1))),
                   (FRAME_EXTRA[1], standard(cls[:, 11]))]

    # ---- reference neighbours and the 50-dimensional inputs
    held_masks = [np.isin(spec, np.random.default_rng(s).permutation(n_spec)[:N_HELD_OUT]) for s in SPLITS]
    reference: dict = {}          # (population, set) -> {"full": {metric: nn}, "input": {metric: nn}}
    offsets = off_all[rows_b]
    test_b = [m[rows_b // 256] for m in held_masks]
    single_reference: dict = {}   # set -> {metric: {"full": r2, "input": r2}}
    inputs = {}
    for pop in ("sampled patches", "single centre", "frames"):
        items = frame_sets if pop == "frames" else [(name, cols_of(blocks)) for name, blocks in sets]
        for i, (name, what) in enumerate(items):
            x = what if pop == "frames" else feats[np.ix_(pos[pop], what)]
            z = PCA(n_components=min(PCA_DIMS, x.shape[1]), random_state=0).fit_transform(x).astype(np.float32)
            path = tmp / f"z_{pop.replace(' ', '_')}_{i}.npy"
            np.save(path, z)
            inputs[(pop, name)] = path
            reference[(pop, name)] = {"full": brute(x, None, K), "input": brute(z, None, K)}
            if pop == "single centre":
                single_reference[name] = {m: {} for m in METRICS}
                for space, v in (("full", x), ("input", z)):
                    r2 = {m: [] for m in METRICS}
                    for test in test_b:
                        near = brute(v[test], v[~test], KNN_K)
                        for m in METRICS:
                            r2[m].append(offset_r2(near[m], offsets, test))
                    for m in METRICS:
                        single_reference[name][m][space] = float(np.mean(r2[m]))
            log(f"{pop}: {name}: neighbours in {x.shape[1]} and {z.shape[1]} dimensions ready")
    del feats

    # ---- pixel neighbours
    window = np.load(FEATURES / "window.npy", mmap_mode="r")
    whole = np.concatenate([window[i:i + 250].astype(np.float32) for i in range(0, n, 250)])
    pix_frames = brute(whole.reshape(n, -1), None, K)["euclidean"]
    patches = whole.reshape(n, 16, 16, 16, 16).transpose(0, 1, 3, 2, 4).reshape(n * 256, 256)
    pix_a = brute(patches[rows_a], None, K)["euclidean"]
    del whole, patches
    log("pixel neighbours ready")

    # ---- the maps
    jobs = []
    for (pop, name), path in inputs.items():
        for metric in METRICS:
            for seed in seeds:
                jobs.append((key_of(pop, name, metric, seed), path, None, metric, seed, NEIGHBORS, MIN_DIST))
        if name == EXTRA_SET and pop != "frames":
            for neighbours, min_dist in EXTRA:
                jobs.append((key_of(pop, name, "euclidean", 0, neighbours, min_dist), path, None, "euclidean", 0, neighbours, min_dist))
    jobs = [(k, str(p), str(tmp / f"emb_{i}.npy"), m, s, nb, md) for i, (k, p, _, m, s, nb, md) in enumerate(jobs)]
    jobs.sort(key=lambda j: j[0].startswith("frames"))                       # the large maps first
    for name in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"                                               # for the workers: one core each
    maps = {}
    with mp.get_context("spawn").Pool(WORKERS) as pool:
        for done, (key, seconds) in enumerate(pool.imap_unordered(run_map, jobs), 1):
            if done % 10 == 0 or done == len(jobs):
                log(f"maps: {done}/{len(jobs)} (last: {key}, {seconds:.0f} s)")
    for key, _, out_path, *_ in jobs:
        maps[key] = np.load(out_path)
    np.savez_compressed(ANALYSIS / f"umap_blocks{tag}.npz", rows_sampled=rows_a, rows_single=rows_b, **maps)
    log("maps saved")

    # ---- scores
    frame_a, frame_b = rows_a // 256, rows_b // 256
    quantities = {"strong centres": physics["n strong"].reshape(-1)[rows_a].astype(np.float64),
                  "radius (px)": base["prop_radius"].reshape(-1)[rows_a].astype(np.float64),
                  "thickness (A)": thick[frame_a]}
    shuffled = rng.permutation(len(rows_a))
    saved14 = json.loads((ANALYSIS / "metrics_blocks.json").read_text())["patch"]["combinations"]

    def score(pop: str, name: str, metric: str, emb: np.ndarray) -> tuple[dict, np.ndarray]:
        near = knn_map(emb, K)
        first = near[:, 0]
        ref = reference[(pop, name)]
        entry = {"feature neighbours kept": kept(near, ref["full"][metric]), "input neighbours kept": kept(near, ref["input"][metric])}
        if pop == "sampled patches":
            entry |= {"pixel neighbours kept": kept(near, pix_a),
                      "nearest: same angle": float((alpha[frame_a[first]] == alpha[frame_a]).mean()),
                      "nearest: same crystal": float((spec[frame_a[first]] == spec[frame_a]).mean())}
            for q, v in quantities.items():
                entry[f"nearest: {q} gap"] = float(np.abs(v[first] - v).mean())
        elif pop == "single centre":
            entry["nearest: same angle"] = float((alpha[frame_b[first]] == alpha[frame_b]).mean())
            r2 = []
            for test in test_b:
                nn = NearestNeighbors(n_neighbors=KNN_K).fit(emb[~test]).kneighbors(emb[test], return_distance=False)
                r2.append(offset_r2(nn, offsets, test))
            entry["centre offset R2, 15 map neighbours"] = float(np.mean(r2))
        else:
            entry |= {"pixel neighbours kept": kept(near, pix_frames), "nearest: same crystal": float((spec[first] == spec).mean()),
                      "nearest: same angle": float((alpha[first] == alpha).mean())}
        return entry, near

    out = {"settings": {"sets": [s[0] for s in sets], "metrics": list(METRICS), "seeds": list(seeds), "neighbours": NEIGHBORS,
                        "min_dist": MIN_DIST, "pca dims": PCA_DIMS, "k": K, "knn k for offsets": KNN_K, "splits": list(SPLITS),
                        "sampled patches": len(rows_a), "single-centre patches": len(rows_b), "frames": n,
                        "chance, neighbours kept": {"sampled patches": K / (len(rows_a) - 1), "single centre": K / (len(rows_b) - 1),
                                                    "frames": K / (n - 1)},
                        "random gaps, sampled patches": {q: float(np.abs(v[shuffled] - v).mean()) for q, v in quantities.items()}},
           "sampled patches": {}, "single centre": {}, "frames": {}, "other settings": {}}
    for (pop, name) in inputs:
        for metric in METRICS:
            scored = [score(pop, name, metric, maps[key_of(pop, name, metric, s)]) for s in seeds]
            entry = summary([e for e, _ in scored])
            entry["seed agreement"] = float(np.mean([kept(a[1], b[1]) for a, b in itertools.combinations(scored, 2)]))
            if pop == "single centre":
                entry["centre offset R2, 15 neighbours in the 50-dim input"] = single_reference[name][metric]["input"]
                entry["centre offset R2, 15 neighbours in the full features"] = single_reference[name][metric]["full"]
                blocks = dict(sets)[name]
                linear = saved14.get(b14.name_of(blocks))
                entry["centre offset R2, linear read-out (step 14)"] = linear["groups"]["Bragg position"] if linear else None
            out[pop].setdefault(name, {})[metric] = entry
        if name == EXTRA_SET and pop != "frames":
            for neighbours, min_dist in EXTRA:
                e, _ = score(pop, name, "euclidean", maps[key_of(pop, name, "euclidean", 0, neighbours, min_dist)])
                out["other settings"][f"{pop} | {name} | n={neighbours} | min_dist={min_dist}"] = e
            e, _ = score(pop, name, "euclidean", maps[key_of(pop, name, "euclidean", 0)])
            out["other settings"][f"{pop} | {name} | n={NEIGHBORS} | min_dist={MIN_DIST} (default, seed 0)"] = e
        log(f"scored {pop}: {name}")
    (ANALYSIS / f"metrics_umap_blocks{tag}.json").write_text(json.dumps(out, indent=1))
    log(f"saved metrics_umap_blocks{tag}.json")

    # ---- tables
    def table(pop: str, columns: list[tuple[str, str]]) -> None:
        print(f"\n{pop} (mean of {len(seeds)} seeds; chance for neighbours kept {out['settings']['chance, neighbours kept'][pop]:.4f})")
        print(f"{'set':28s} {'distance':10s} " + " ".join(f"{h:>12s}" for h, _ in columns))
        for name, by_metric in out[pop].items():
            for metric, e in by_metric.items():
                print(f"{name[:28]:28s} {metric:10s} " + " ".join("         n/a" if e.get(k) is None else f"{e[k]:12.3f}" for _, k in columns))

    table("sampled patches", [("feat. kept", "feature neighbours kept"), ("input kept", "input neighbours kept"),
                              ("pixel kept", "pixel neighbours kept"), ("seed agree", "seed agreement"), ("same angle", "nearest: same angle"),
                              ("centres gap", "nearest: strong centres gap"), ("radius gap", "nearest: radius (px) gap"),
                              ("thick. gap", "nearest: thickness (A) gap")])
    print("random gaps: " + ", ".join(f"{q} {v:.2f}" for q, v in out["settings"]["random gaps, sampled patches"].items()))
    table("single centre", [("feat. kept", "feature neighbours kept"), ("input kept", "input neighbours kept"), ("seed agree", "seed agreement"),
                            ("R2 map", "centre offset R2, 15 map neighbours"), ("R2 input", "centre offset R2, 15 neighbours in the 50-dim input"),
                            ("R2 full", "centre offset R2, 15 neighbours in the full features"),
                            ("R2 linear", "centre offset R2, linear read-out (step 14)")])
    table("frames", [("feat. kept", "feature neighbours kept"), ("input kept", "input neighbours kept"), ("pixel kept", "pixel neighbours kept"),
                     ("seed agree", "seed agreement"), ("same crystal", "nearest: same crystal"), ("same angle", "nearest: same angle")])
    print("\nother settings, blocks " + EXTRA_SET + " (Euclidean, seed 0)")
    for name, e in out["other settings"].items():
        print(f"  {name:72s} " + " | ".join(f"{k.replace('neighbours kept', 'kept')} {v:.3f}" for k, v in e.items()
                                             if "kept" in k or "offset" in k))

    # ---- page: the maps side by side
    write_page(maps, rows_a, rows_b, [s[0] for s in sets], [s[0] for s in frame_sets], off_all, tmp if quick else HTML,
               None if quick else FIGURES)
    if not quick:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
