"""Step 11. The physics-aligned reduction for every patch, in the format the page generator reads.

    .venv/bin/python scripts/11_aligned.py

Each patch is represented by its tokens from blocks 2, 5, 8 and 11, standardized (1,536 values). A ridge regression
fitted on the fit crystals maps them onto the thirteen physical quantities of ``10_physics.py``; the reduced space
is the thirteen predicted quantities. Clustering and UMAP then run in that space, with the split, the cluster sizes,
the UMAP settings and the sampled patches of ``03_analyze.py``.

The ridge penalty is chosen inside the fit crystals: 6 of the 24 are set aside, each candidate penalty is fitted on
the other 18 and scored on those 6, and the best one is refitted on all 24. The 10 held-out crystals play no part
in the choice. The regression is solved from per-crystal sums, so no pass needs the 640,000 x 1,536 matrix in
memory.

This is a supervised reduction. Its scores are meaningful only on the held-out crystals.

Outputs in ``outputs/analysis/physics/``: ``metrics.json``, ``patch.npz``, ``frame.npz``, ``split.npz``.
"""

import importlib.util
import json
import shutil
import time
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "outputs" / "features"
BASE = ROOT / "outputs" / "analysis"
OUT = BASE / "physics"
BLOCKS = (2, 5, 8, 11)
CHUNK = 50
ALPHAS = (1e1, 1e2, 1e3, 1e4, 1e5, 1e6)
INNER_VALIDATION = 6            # fit crystals set aside to choose the ridge penalty
SEED = 0


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    A = load("03_analyze")
    P = load("10_physics")
    A.START = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    labels = np.load(ROOT / "outputs" / "labels.npz")
    split = np.load(BASE / "split.npz")
    base_patch = np.load(BASE / "patch.npz")
    built = dict(np.load(BASE / "physics_targets.npz"))
    n = len(labels["frame_file"])
    specimen = labels["frame_specimen"].astype(np.int64)
    fit = split["train"]
    props = {k[len("prop_"):]: base_patch[k] for k in base_patch.files if k.startswith("prop_")}

    # Targets of every patch, in the order of 10_physics.TARGETS.
    ones = np.ones((1, 16, 16), np.float32)
    full = {"radius": props["radius"], "n centres": props["n_centers"].astype(np.float32), "intensity": props["mean_w"],
            "thickness": labels["frame_thickness"].astype(np.float32)[:, None, None] * ones,
            "angle": np.log2(labels["frame_alpha_mrad"]).astype(np.float32)[:, None, None] * ones,
            "scattered fraction": built["scattered fraction"][:, None, None] * ones,
            "kinematic agreement": built["kinematic agreement"][:, None, None] * ones}
    full |= {t: built[t] for t in P.PATCH_TARGETS if t not in full}
    targets = list(P.TARGETS)
    y_all = np.stack([full[t].reshape(-1) for t in targets], 1).astype(np.float64)
    fit_tokens = np.repeat(fit, 256)
    y_mean, y_std = y_all[fit_tokens].mean(0), y_all[fit_tokens].std(0) + 1e-9
    y_all = (y_all - y_mean) / y_std

    tokens = [np.load(FEATURES / f"tokens_b{b:02d}.npy", mmap_mode="r") for b in BLOCKS]
    dims = 384 * len(BLOCKS)

    def chunk(start: int) -> np.ndarray:
        return np.concatenate([t[start:start + CHUNK].astype(np.float32).reshape(-1, 384) for t in tokens], 1)

    # Pass 1: standardization from the fit crystals.
    total, total_sq, count = np.zeros(dims), np.zeros(dims), 0
    for start in range(0, n, CHUNK):
        x = chunk(start)[np.repeat(fit[start:start + CHUNK], 256)].astype(np.float64)
        total += x.sum(0); total_sq += (x ** 2).sum(0); count += len(x)
    mean = total / count
    std = np.sqrt(np.maximum(total_sq / count - mean ** 2, 0)) + 1e-6
    A.log(f"standardization from {count:,} tokens of fit crystals")

    # Pass 2: per-crystal sums X'X, X'Y and Y'Y of the standardized features and targets.
    n_spec = len(labels["specimens"])
    gram = np.zeros((n_spec, dims, dims), np.float32)
    xty = np.zeros((n_spec, dims, len(targets)))
    yty = np.zeros((n_spec, len(targets)))
    for start in range(0, n, CHUNK):
        x = ((chunk(start) - mean) / std).astype(np.float64)
        y = y_all[start * 256:(start + CHUNK) * 256]
        frames = specimen[start:start + CHUNK]
        for c in np.unique(frames):
            rows = np.repeat(frames == c, 256)
            gram[c] += (x[rows].T @ x[rows]).astype(np.float32)
            xty[c] += x[rows].T @ y[rows]
            yty[c] += (y[rows] ** 2).sum(0)
    A.log("per-crystal sums done")

    def solve(crystals, alpha):
        g = gram[crystals].sum(0, dtype=np.float64)
        return np.linalg.solve(g + alpha * np.eye(dims), xty[crystals].sum(0))

    def r2(coef, crystals):
        """R2 of each target on a set of crystals, from their sums (targets are centred on the fit crystals)."""
        g, b, t = gram[crystals].sum(0, dtype=np.float64), xty[crystals].sum(0), yty[crystals].sum(0)
        sse = t - 2 * (coef * b).sum(0) + ((g @ coef) * coef).sum(0)
        return 1 - sse / t

    # The ridge penalty, chosen inside the fit crystals.
    held_out = split["held_out"]
    fit_crystals = np.array([c for c in range(n_spec) if c not in set(held_out.tolist())])
    order = np.random.default_rng(SEED).permutation(fit_crystals)
    inner_val, inner_fit = order[:INNER_VALIDATION], order[INNER_VALIDATION:]
    choice = {}
    for alpha in ALPHAS:
        scores = r2(solve(inner_fit, alpha), inner_val)
        choice[alpha] = float(scores.mean())
        A.log(f"ridge {alpha:g}: mean R2 on the {INNER_VALIDATION} inner crystals {scores.mean():.3f}")
    alpha = max(choice, key=choice.get)
    coef = solve(fit_crystals, alpha)
    held_r2 = r2(coef, held_out)
    A.log(f"chosen ridge {alpha:g}; held-out R2: " + ", ".join(f"{t} {v:.2f}" for t, v in zip(targets, held_r2)))
    del gram

    # Pass 3: the reduced space of every patch (the thirteen predicted quantities, in standardized units).
    z = np.empty((n * 256, len(targets)), np.float32)
    for start in range(0, n, CHUNK):
        x = ((chunk(start) - mean) / std).astype(np.float64)
        z[start * 256:(start + CHUNK) * 256] = (x @ coef).astype(np.float32)

    train = fit_tokens
    test = ~train
    mean_w = props["mean_w"].reshape(-1)
    umap_rows = base_patch["umap_rows"]
    saved = {"umap_rows": umap_rows}
    clusters_metrics = {}
    for k in A.PATCH_K:
        c = A.order_by(A.fit_clusters(z[train], z, k), mean_w, k, train)
        saved[f"clusters_k{k}"] = c.reshape(n, 16, 16).astype(np.uint8)
        clusters_metrics[f"k={k}"] = {
            "held-out eta2": {t: A.eta_squared(y_all[test, i], c[test]) for i, t in enumerate(targets)},
            "position predictability (held-out)": A.position_predictability(c, train, test, k)}
        e = clusters_metrics[f"k={k}"]["held-out eta2"]
        A.log(f"k={k}: held-out eta2 thickness {e['thickness']:.3f}, disk overlap {e['disk overlap']:.3f}, "
              f"scattered fraction {e['scattered fraction']:.3f}, radius {e['radius']:.3f}")
    for nb in A.UMAP_NEIGHBORS:
        saved[f"umap_n{nb}"] = A.embed(z[umap_rows], nb)
        A.log(f"UMAP n_neighbors={nb} done")
    np.savez_compressed(OUT / "patch.npz", **saved, **{f"prop_{k}": v for k, v in props.items()})

    # Frame level: the mean of the predicted quantities over the frame's 256 patches.
    zf_all = z.reshape(n, 256, len(targets)).mean(1)
    frame_alpha = labels["frame_alpha_mrad"].astype(np.float64)
    frame_saved = {}
    subsets = {"all angles": np.ones(n, bool)} | {f"{a:g} mrad": frame_alpha == a for a in (1.0, 2.0, 4.0)}
    set_name = "physics-aligned, mean over the frame's patches"
    for subset_name, mask in subsets.items():
        rows = np.flatnonzero(mask)
        zf = zf_all[rows]
        key = f"{set_name}|{subset_name}"
        frame_saved[f"{key}|rows"] = rows
        for k in A.FRAME_K:
            frame_saved[f"{key}|clusters_k{k}"] = A.fit_clusters(zf[fit[rows]], zf, k).astype(np.uint8)
        for nb in A.UMAP_NEIGHBORS:
            frame_saved[f"{key}|umap_n{nb}"] = A.embed(zf, nb)
    np.savez_compressed(OUT / "frame.npz", **frame_saved)
    A.log("frame level done")

    base_metrics = json.loads((BASE / "metrics.json").read_text())
    metrics = {"settings": base_metrics["settings"] | {
                   "features": "tokens of blocks 2, 5, 8 and 11, standardized, projected onto thirteen physical quantities",
                   "feature dims": dims, "targets": targets, "ridge candidates": list(ALPHAS), "ridge chosen": alpha,
                   "inner validation crystals": inner_val.tolist(), "inner validation mean R2": choice},
               "held-out R2": {t: float(v) for t, v in zip(targets, held_r2)}, "clusters": clusters_metrics}
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=1))
    shutil.copy(BASE / "split.npz", OUT / "split.npz")
    A.log(f"saved {OUT}")


if __name__ == "__main__":
    main()
