"""Step 7. Do similar frames sit together after reduction, and does combining blocks help?

    .venv/bin/python scripts/07_neighbours.py

Frame level only (2,500 frames). A frame is represented by its mean patch token from blocks 2, 5, 8 and 11 and by
the final CLS token, alone or concatenated. Each representation is scored in its full space, after PCA and after
UMAP to two dimensions, with and without per-feature standardization.

"Similar frames" are a frame's 10 nearest frames by raw pixel distance (on the log-window model input).

Scores, all on the 2,500 frames unless stated:
    pixel neighbours kept     share of those 10 that are also among the 10 nearest in the feature space
    same crystal              the nearest frame is the same crystal
    same crystal, other angle the nearest frame among those at another convergence angle is the same crystal
    thickness R2              15 nearest neighbours, from fit crystals to held-out crystals
    angle accuracy            15 nearest neighbours, from fit crystals to held-out crystals

Standardization statistics and PCA are fitted on the fit crystals of each split. Five splits of 24 fit and 10
held-out crystals are run (seed 0 is the split of ``03_analyze.py``); tables report the mean and the range.

Output: ``outputs/analysis/metrics_neighbours.json``.
"""

import json
import time
import warnings
from pathlib import Path

import numpy as np
import umap
from sklearn.decomposition import PCA

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "outputs" / "features"
ANALYSIS = ROOT / "outputs" / "analysis"
K, KNN_K = 10, 15
SPLITS = (0, 1, 2, 3, 4)
N_HELD_OUT = 10
PCA_DIMS = (10, 20, 50)
UMAP_SEEDS = (0, 1, 2)
UMAP_NEIGHBORS = 15
SETS = {
    "block 2": ["b2"], "block 5": ["b5"], "block 8": ["b8"], "block 11": ["b11"], "CLS": ["CLS"],
    "blocks 2 + 5": ["b2", "b5"], "blocks 2 + 11": ["b2", "b11"], "blocks 2 + 5 + 8 + 11": ["b2", "b5", "b8", "b11"],
    "block 2 + CLS": ["b2", "CLS"], "blocks 2 + 5 + 8 + 11 + CLS": ["b2", "b5", "b8", "b11", "CLS"],
}
UMAP_SETS = ("block 2", "block 5", "CLS", "blocks 2 + 5 + 8 + 11 + CLS")


def distances(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float64)
    sq = (x ** 2).sum(1)
    d = sq[:, None] + sq[None, :] - 2 * x @ x.T
    np.fill_diagonal(d, np.inf)
    return d


def scores(x: np.ndarray, pix_nn: np.ndarray, spec, alpha, thick, train) -> dict:
    d = distances(x)
    nn = np.argpartition(d, K, axis=1)[:, :K]
    kept = float(np.mean([len(np.intersect1d(a, b)) for a, b in zip(nn, pix_nn)]) / K)
    first = d.argmin(1)
    other = d.copy()
    other[alpha[:, None] == alpha[None, :]] = np.inf
    # Read-outs from fit crystals to held-out crystals.
    sub = d[np.ix_(~train, train)]
    near = np.argpartition(sub, KNN_K, axis=1)[:, :KNN_K]
    t_pred = thick[train][near].mean(1)
    t_true = thick[~train]
    r2 = 1 - ((t_true - t_pred) ** 2).sum() / ((t_true - t_true.mean()) ** 2).sum()
    votes = alpha[train][near]
    a_pred = np.array([np.bincount(v.astype(int)).argmax() for v in votes])
    return {"pixel neighbours kept": kept, "same crystal": float((spec[first] == spec).mean()),
            "same crystal, other angle": float((spec[other.argmin(1)] == spec).mean()),
            "thickness R2": float(r2), "angle accuracy": float((a_pred == alpha[~train].astype(int)).mean())}


def summarize(runs: list[dict]) -> dict:
    return {k: {"mean": float(np.mean([r[k] for r in runs])), "min": float(np.min([r[k] for r in runs])),
                "max": float(np.max([r[k] for r in runs]))} for k in runs[0]}


def main() -> None:
    start = time.time()
    labels = np.load(ROOT / "outputs" / "labels.npz")
    n = len(labels["frame_file"])
    spec, alpha = labels["frame_specimen"].astype(np.int64), labels["frame_alpha_mrad"].astype(np.float64)
    thick = labels["frame_thickness"].astype(np.float64)
    n_spec = len(labels["specimens"])

    window = np.load(FEATURES / "window.npy", mmap_mode="r")
    pix = np.concatenate([window[i:i + 250].astype(np.float32).reshape(-1, 65536) for i in range(0, n, 250)])
    pix_d = distances(pix)
    pix_nn = np.argpartition(pix_d, K, axis=1)[:, :K]
    reference = {"same crystal": float((spec[pix_d.argmin(1)] == spec).mean())}
    other = pix_d.copy()
    other[alpha[:, None] == alpha[None, :]] = np.inf
    reference["same crystal, other angle"] = float((spec[other.argmin(1)] == spec).mean())
    del pix, pix_d, other

    parts = {}
    for block in (2, 5, 8, 11):
        t = np.load(FEATURES / f"tokens_b{block:02d}.npy", mmap_mode="r")
        parts[f"b{block}"] = np.concatenate([t[i:i + 100].astype(np.float32).mean((1, 2)) for i in range(0, n, 100)])
    parts["CLS"] = np.load(FEATURES / "cls.npy").astype(np.float32)

    # How unevenly the variance is spread over the 384 features (why standardization matters).
    spread = {}
    for key, x in parts.items():
        v = np.sort(x.var(0))[::-1]
        spread[key] = {"share of variance in top 5 features": float(v[:5].sum() / v.sum()),
                       "features holding 90% of variance": int(np.searchsorted(np.cumsum(v) / v.sum(), 0.9) + 1)}

    out = {"settings": {"k": K, "knn_k": KNN_K, "splits": list(SPLITS), "held_out": N_HELD_OUT, "pca_dims": list(PCA_DIMS),
                        "umap_seeds": list(UMAP_SEEDS), "umap_neighbors": UMAP_NEIGHBORS, "frames": n,
                        "chance pixel neighbours": K / (n - 1), "chance crystal": 1 / n_spec},
           "raw pixels (reference)": reference, "variance spread": spread, "results": {}, "umap": {}}

    runs: dict[tuple, list[dict]] = {}
    umap_runs: dict[tuple, list[dict]] = {}
    for seed in SPLITS:
        held = np.random.default_rng(seed).permutation(n_spec)[:N_HELD_OUT]
        train = ~np.isin(spec, held)
        for name, keys in SETS.items():
            for standardized in (False, True):
                cols = []
                for k in keys:
                    x = parts[k]
                    cols.append((x - x[train].mean(0)) / (x[train].std(0) + 1e-6) if standardized else x)
                x = np.concatenate(cols, 1)
                tag = "standardized" if standardized else "raw"
                runs.setdefault((name, tag, "full"), []).append(scores(x, pix_nn, spec, alpha, thick, train))
                for dims in PCA_DIMS:
                    z = PCA(n_components=dims, svd_solver="covariance_eigh").fit(x[train]).transform(x)
                    runs.setdefault((name, tag, f"PCA {dims}"), []).append(scores(z, pix_nn, spec, alpha, thick, train))
                    if seed == 0 and dims == 20 and name in UMAP_SETS:
                        for us in UMAP_SEEDS:
                            u = umap.UMAP(n_neighbors=UMAP_NEIGHBORS, min_dist=0.1, random_state=us).fit_transform(z)
                            umap_runs.setdefault((name, tag), []).append(scores(u, pix_nn, spec, alpha, thick, train))
        print(f"[{time.time() - start:5.0f} s] split {seed} done", flush=True)

    for (name, tag, space), r in runs.items():
        out["results"].setdefault(name, {}).setdefault(tag, {})[space] = summarize(r)
        out["results"][name]["dims"] = int(sum(parts[k].shape[1] for k in SETS[name]))
    for (name, tag), r in umap_runs.items():
        out["umap"].setdefault(name, {})[tag] = summarize(r)
    (ANALYSIS / "metrics_neighbours.json").write_text(json.dumps(out, indent=1))

    def row(name, tag, space):
        s = out["results"][name][tag][space]
        return (f"{name:30s} {tag:13s} {space:7s} "
                + " ".join(f"{s[k]['mean']:.3f} [{s[k]['min']:.3f}, {s[k]['max']:.3f}]" for k in
                           ("pixel neighbours kept", "same crystal", "same crystal, other angle", "thickness R2")))
    print("\nfeatures, scaling, space: pixel neighbours kept | same crystal | other angle | thickness R2  (mean [min, max] over splits)")
    for name in SETS:
        for tag in ("raw", "standardized"):
            print(row(name, tag, "PCA 20"))
    print("\nUMAP 2 dims (split 0, three UMAP seeds):")
    for name in UMAP_SETS:
        for tag in ("raw", "standardized"):
            s = out["umap"][name][tag]
            print(f"{name:30s} {tag:13s} " + " ".join(f"{s[k]['mean']:.3f}" for k in
                                                      ("pixel neighbours kept", "same crystal", "same crystal, other angle")))
    print("\nvariance spread:", json.dumps(spread))
    print("raw pixels (reference):", reference)


if __name__ == "__main__":
    main()
