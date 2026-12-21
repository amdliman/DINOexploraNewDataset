"""Step 9. The reduction, clustering and maps of ``03_analyze.py`` for the tokens of blocks 2, 5, 8 and 11 together.

    .venv/bin/python scripts/09_variant.py

Each patch is represented by its tokens from the four blocks, concatenated (1,536 values). Every feature is
standardized with the statistics of the fit crystals, because the blocks differ in scale and in the early blocks a
handful of features carry most of the variance. Frames are represented by the mean token of each block, standardized
and concatenated, with and without the CLS token.

The split, the cluster sizes, the UMAP settings and the sampled tokens are those of ``03_analyze.py``, so the pages
built from this step can be compared with the block-2 pages point for point.

Outputs in ``outputs/analysis/b2_5_8_11/``: ``metrics.json``, ``patch.npz``, ``frame.npz``, ``split.npz``
(the format ``04_html.py --variant b2_5_8_11`` reads).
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
NAME = "b2_5_8_11"
OUT = BASE / NAME
BLOCKS = (2, 5, 8, 11)
CHUNK = 50                      # frames per chunk when streaming tokens


def load_base():
    spec = importlib.util.spec_from_file_location("analyze", ROOT / "scripts" / "03_analyze.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.START = time.time()
    return module


def main() -> None:
    A = load_base()
    OUT.mkdir(parents=True, exist_ok=True)
    labels = np.load(ROOT / "outputs" / "labels.npz")
    split = np.load(BASE / "split.npz")
    base_patch = np.load(BASE / "patch.npz")
    n = len(labels["frame_file"])
    alpha = labels["frame_alpha_mrad"].astype(np.float64)
    frame = {"n": n, "specimen": labels["frame_specimen"].astype(np.int64), "alpha": alpha,
             "alpha_code": np.searchsorted(np.array([1.0, 2.0, 4.0]), alpha),
             "thickness": labels["frame_thickness"].astype(np.float32), "train": split["train"]}
    props = {k[len("prop_"):]: base_patch[k] for k in base_patch.files if k.startswith("prop_")}
    umap_rows = base_patch["umap_rows"]
    tokens = [np.load(FEATURES / f"tokens_b{b:02d}.npy", mmap_mode="r") for b in BLOCKS]
    dims = 384 * len(BLOCKS)

    def chunk(start: int) -> np.ndarray:
        """Concatenated tokens of frames ``start`` to ``start + CHUNK``: ``[frames * 256, 1536]`` float32."""
        return np.concatenate([t[start:start + CHUNK].astype(np.float32).reshape(-1, 384) for t in tokens], 1)

    # ---- patch level: standardize, PCA and project, streaming over frames -------------------------------------------
    total, total_sq, count = np.zeros(dims), np.zeros(dims), 0
    for start in range(0, n, CHUNK):
        keep = np.repeat(frame["train"][start:start + CHUNK], 256)
        x = chunk(start)[keep].astype(np.float64)
        total += x.sum(0); total_sq += (x ** 2).sum(0); count += len(x)
    mean = total / count
    std = np.sqrt(np.maximum(total_sq / count - mean ** 2, 0)) + 1e-6
    A.log(f"standardization from {count:,} tokens of fit crystals, {dims} features")

    gram = np.zeros((dims, dims))
    for start in range(0, n, CHUNK):
        keep = np.repeat(frame["train"][start:start + CHUNK], 256)
        x = ((chunk(start)[keep] - mean) / std).astype(np.float64)
        gram += x.T @ x
    values, vectors = np.linalg.eigh(gram / count)
    order = np.argsort(values)[::-1][:A.PATCH_PCA]
    components = vectors[:, order]
    explained = float(values[order].sum() / values.sum())
    z = np.empty((n * 256, A.PATCH_PCA), np.float32)
    for start in range(0, n, CHUNK):
        x = ((chunk(start) - mean) / std).astype(np.float64)
        z[start * 256:(start + CHUNK) * 256] = (x @ components).astype(np.float32)
    A.log(f"PCA {A.PATCH_PCA} dims, explained variance {explained:.3f}")

    token_frame = np.repeat(np.arange(n), 256)
    train = frame["train"][token_frame]
    test = ~train
    mean_w = props["mean_w"].reshape(-1)
    cat_test, con_test = A.patch_label_sets(props, frame, np.flatnonzero(test))
    saved = {"umap_rows": umap_rows, "pca": z[umap_rows]}
    clusters_metrics = {"pca_explained": explained}
    for k in A.PATCH_K:
        c = A.order_by(A.fit_clusters(z[train], z, k), mean_w, k, train)
        saved[f"clusters_k{k}"] = c.reshape(n, 16, 16).astype(np.uint8)
        clusters_metrics[f"k={k}"] = {"held-out": A.cluster_scores(c[test], cat_test, con_test),
                                      "position predictability (held-out)": A.position_predictability(c, train, test, k)}
        e = clusters_metrics[f"k={k}"]
        A.log(f"k={k}: held-out eta2 intensity {e['held-out']['eta2 intensity']:.3f}, radius {e['held-out']['eta2 radius']:.3f}, "
              f"n centres {e['held-out']['eta2 n centres']:.3f}, position {e['position predictability (held-out)']:.3f}")
    for nb in A.UMAP_NEIGHBORS:
        saved[f"umap_n{nb}"] = A.embed(z[umap_rows], nb)
        A.log(f"UMAP n_neighbors={nb} done")
    np.savez_compressed(OUT / "patch.npz", **saved, **{f"prop_{k}": v for k, v in props.items()})
    del z

    # ---- frame level: mean token of each block, standardized and concatenated ---------------------------------------
    fit = frame["train"]
    parts = []
    for t in tokens:
        x = np.concatenate([t[i:i + 100].astype(np.float32).mean((1, 2)) for i in range(0, n, 100)])
        parts.append((x - x[fit].mean(0)) / (x[fit].std(0) + 1e-6))
    cls = np.load(FEATURES / "cls.npy").astype(np.float32)
    cls = (cls - cls[fit].mean(0)) / (cls[fit].std(0) + 1e-6)
    sets = {"mean token, blocks 2 + 5 + 8 + 11": np.concatenate(parts, 1),
            "mean token, blocks 2 + 5 + 8 + 11, with CLS": np.concatenate(parts + [cls], 1)}
    frame_saved = {}
    subsets = {"all angles": np.ones(n, bool)} | {f"{a:g} mrad": frame["alpha"] == a for a in (1.0, 2.0, 4.0)}
    for set_name, x in sets.items():
        for subset_name, mask in subsets.items():
            rows = np.flatnonzero(mask)
            zf, _ = A.fit_pca(x[rows], frame["train"][rows], A.FRAME_PCA)
            key = f"{set_name}|{subset_name}"
            frame_saved[f"{key}|rows"] = rows
            for k in A.FRAME_K:
                frame_saved[f"{key}|clusters_k{k}"] = A.fit_clusters(zf[frame["train"][rows]], zf, k).astype(np.uint8)
            for nb in A.UMAP_NEIGHBORS:
                frame_saved[f"{key}|umap_n{nb}"] = A.embed(zf, nb)
        A.log(f"frame level, {set_name} done")
    np.savez_compressed(OUT / "frame.npz", **frame_saved)

    base_metrics = json.loads((BASE / "metrics.json").read_text())
    metrics = {"settings": base_metrics["settings"] | {"features": "tokens of blocks 2, 5, 8 and 11, concatenated and standardized",
                                                      "feature dims": dims},
               "clusters": clusters_metrics, "reference clusters (block 2)": base_metrics["patch"]["clusters"]["DINO block 2"]}
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=1))
    shutil.copy(BASE / "split.npz", OUT / "split.npz")
    A.log(f"saved {OUT}")


if __name__ == "__main__":
    main()
