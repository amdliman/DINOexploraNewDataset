"""Step 3. Reduce, cluster and score the patch tokens against what is physically in each frame.

    .venv/bin/python scripts/03_analyze.py

Two levels:

- patch level: one point per 16 x 16 patch token (640,000 tokens of 384 values);
- frame level: one point per frame (2,500 frames), from the mean block-2 token and from the final CLS token.

PCA and k-means are fitted on the tokens of the training specimens only and then applied to every specimen, so the
scores on the held-out specimens show whether the clusters carry over to crystals the fit never saw. UMAP is used
for the pictures only; clustering is done in PCA space.

Controls: the same pipeline on the raw pixels of each patch, and on the patch position alone.

Outputs in ``outputs/analysis/``: ``metrics.json``, ``patch.npz``, ``frame.npz``.
"""

import json
import time
import warnings
from pathlib import Path

import numpy as np
import umap
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score, balanced_accuracy_score, r2_score
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "outputs" / "features"
OUT = ROOT / "outputs" / "analysis"
SEED = 0
N_HELD_OUT = 10                      # specimens kept out of every fit
PATCH_K = (5, 8, 12, 16, 20)         # k-means sizes at patch level
FRAME_K = (3, 6, 12, 24)             # k-means sizes at frame level
PATCH_PCA, FRAME_PCA = 50, 20
UMAP_NEIGHBORS = (15, 50)            # two settings: trust only what both show
UMAP_TOKENS = 40_000                 # tokens drawn for the patch-level picture
KNN_TRAIN, KNN_TEST, KNN_K = 60_000, 20_000, 15
BLOCKS = (2, 5, 8, 11)
BLOCK_K = 12                         # k used for the block comparison
WAVELENGTH_A = 12398.4193 / np.sqrt(300000.0 * (300000.0 + 2 * 510998.95))
DQ = 0.02


def log(message: str) -> None:
    print(f"[{time.time() - START:6.0f} s] {message}", flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# Scores
# ---------------------------------------------------------------------------------------------------------------------

def eta_squared(values: np.ndarray, clusters: np.ndarray) -> float:
    """Share of the variance of a continuous quantity explained by cluster membership (0 to 1)."""
    values = values.astype(np.float64)
    total = ((values - values.mean()) ** 2).sum()
    if total == 0:
        return float("nan")
    sums = np.bincount(clusters, weights=values)
    counts = np.bincount(clusters)
    means = np.divide(sums, counts, out=np.zeros_like(sums), where=counts > 0)
    within = ((values - means[clusters]) ** 2).sum()
    return float(1 - within / total)


def cluster_scores(clusters: np.ndarray, categorical: dict, continuous: dict) -> dict:
    out = {}
    for name, labels in categorical.items():
        out[f"AMI {name}"] = float(adjusted_mutual_info_score(labels, clusters))
        out[f"ARI {name}"] = float(adjusted_rand_score(labels, clusters))
    for name, values in continuous.items():
        out[f"eta2 {name}"] = eta_squared(values, clusters)
    return out


def order_by(clusters: np.ndarray, values: np.ndarray, k: int, reference: np.ndarray) -> np.ndarray:
    """Renumber clusters so that 0 has the highest mean of ``values`` over the ``reference`` rows."""
    means = np.array([values[reference & (clusters == c)].mean() if (reference & (clusters == c)).any() else -np.inf
                      for c in range(k)])
    rank = np.empty(k, np.int64)
    rank[np.argsort(-means)] = np.arange(k)
    return rank[clusters]


def fit_clusters(z_train: np.ndarray, z_all: np.ndarray, k: int) -> np.ndarray:
    model = KMeans(n_clusters=k, n_init=3, random_state=SEED).fit(z_train)
    return model.predict(z_all)


def fit_pca(x: np.ndarray, train: np.ndarray, n: int) -> tuple[np.ndarray, float]:
    n = min(n, x.shape[1])
    pca = PCA(n_components=n, svd_solver="covariance_eigh").fit(x[train])
    return pca.transform(x).astype(np.float32), float(pca.explained_variance_ratio_.sum())


def embed(z: np.ndarray, neighbors: int) -> np.ndarray:
    return umap.UMAP(n_neighbors=min(neighbors, len(z) - 1), min_dist=0.1, random_state=SEED).fit_transform(z).astype(
        np.float32)


# ---------------------------------------------------------------------------------------------------------------------
# Patch level
# ---------------------------------------------------------------------------------------------------------------------

def patch_properties(labels, window: np.ndarray) -> dict:
    """What is physically in each patch: Bragg centers, intensity, distance from the centre, direct beam."""
    n = len(labels["frame_file"])
    rows = np.rint(labels["peak_row"]).astype(np.int64) // 16
    cols = np.rint(labels["peak_col"]).astype(np.int64) // 16
    flat = labels["peak_frame"].astype(np.int64) * 256 + rows * 16 + cols
    n_centers = np.bincount(flat, minlength=n * 256).reshape(n, 16, 16)
    strength = np.bincount(flat, weights=labels["peak_I_G"].astype(np.float64), minlength=n * 256).reshape(n, 16, 16)
    # Position of the centre inside its patch, for patches with exactly one centre (-1 elsewhere).
    single = n_centers.reshape(-1)[flat] == 1
    off_row = np.full(n * 256, -1.0, np.float32)
    off_col = np.full(n * 256, -1.0, np.float32)
    off_row[flat[single]] = labels["peak_row"][single] - 16 * rows[single]
    off_col[flat[single]] = labels["peak_col"][single] - 16 * cols[single]

    blocks = window.reshape(n, 16, 16, 16, 16).transpose(0, 1, 3, 2, 4).reshape(n, 16, 16, 256)
    mean_w = np.empty((n, 16, 16), np.float32)
    max_w = np.empty((n, 16, 16), np.float32)
    for start in range(0, n, 100):
        part = blocks[start:start + 100].astype(np.float32)
        mean_w[start:start + 100], max_w[start:start + 100] = part.mean(-1), part.max(-1)

    centre = 16 * np.arange(16) + 7.5
    radius = np.sqrt((centre[:, None] - 128) ** 2 + (centre[None, :] - 128) ** 2).astype(np.float32)
    pixel = np.arange(256)
    pixel_radius = np.sqrt((pixel[:, None] - 128) ** 2 + (pixel[None, :] - 128) ** 2)
    beam = np.zeros((n, 16, 16), np.float32)
    for alpha in np.unique(labels["frame_alpha_mrad"]):
        inside = pixel_radius <= 1 + alpha * 1e-3 / WAVELENGTH_A / DQ          # the labelling rule's beam radius
        share = inside.reshape(16, 16, 16, 16).transpose(0, 2, 1, 3).reshape(16, 16, 256).mean(-1)
        beam[labels["frame_alpha_mrad"] == alpha] = share
    return {"n_centers": n_centers.astype(np.int16), "strength": strength.astype(np.float32), "mean_w": mean_w,
            "max_w": max_w, "radius": np.broadcast_to(radius, (n, 16, 16)).copy(), "beam": beam,
            "off_row": off_row.reshape(n, 16, 16), "off_col": off_col.reshape(n, 16, 16)}


def patch_label_sets(props: dict, frame: dict, rows: np.ndarray) -> tuple[dict, dict]:
    """Categorical and continuous labels of the token rows ``rows`` (flat token indices)."""
    f = rows // 256
    n_centers = props["n_centers"].reshape(-1)[rows]
    categorical = {"has centre": (n_centers > 0).astype(np.int64), "centres 0/1/2/3+": np.minimum(n_centers, 3),
                   "angle": frame["alpha_code"][f]}
    continuous = {"n centres": n_centers, "intensity": props["mean_w"].reshape(-1)[rows],
                  "radius": props["radius"].reshape(-1)[rows], "thickness": frame["thickness"][f]}
    return categorical, continuous


def position_predictability(clusters: np.ndarray, train: np.ndarray, test: np.ndarray, k: int) -> float:
    """Share of held-out tokens whose cluster is the most common training cluster at the same patch position."""
    position = np.arange(len(clusters)) % 256
    table = np.zeros((256, k), np.int64)
    np.add.at(table, (position[train], clusters[train]), 1)
    return float((table.argmax(1)[position[test]] == clusters[test]).mean())


def knn_scores(x_train, x_test, targets_train: dict, targets_test: dict, single_train, single_test) -> dict:
    """Nearest-neighbour read-out from training specimens to held-out specimens, in the full feature space."""
    out = {}
    clf = KNeighborsClassifier(n_neighbors=KNN_K, algorithm="brute", n_jobs=4).fit(x_train, targets_train["has centre"])
    out["has centre (balanced acc.)"] = float(balanced_accuracy_score(targets_test["has centre"], clf.predict(x_test)))
    clf = KNeighborsClassifier(n_neighbors=KNN_K, algorithm="brute", n_jobs=4).fit(x_train, targets_train["angle"])
    out["angle (acc.)"] = float((clf.predict(x_test) == targets_test["angle"]).mean())
    for name in ("n centres", "intensity", "radius"):
        reg = KNeighborsRegressor(n_neighbors=KNN_K, algorithm="brute", n_jobs=4).fit(x_train, targets_train[name])
        out[f"{name} (R2)"] = float(r2_score(targets_test[name], reg.predict(x_test)))
    # Where the centre sits inside the patch, on patches that hold exactly one centre.
    for name in ("offset row", "offset col"):
        reg = KNeighborsRegressor(n_neighbors=KNN_K, algorithm="brute", n_jobs=4).fit(
            x_train[single_train], targets_train[name][single_train])
        out[f"{name} (R2)"] = float(r2_score(targets_test[name][single_test], reg.predict(x_test[single_test])))
    return out


def patch_level(labels, frame: dict, props: dict, window: np.ndarray, metrics: dict) -> None:
    n = frame["n"]
    token_frame = np.repeat(np.arange(n), 256)
    train = frame["train"][token_frame]
    test = ~train
    rng = np.random.default_rng(SEED)
    knn_train = rng.choice(np.flatnonzero(train), KNN_TRAIN, replace=False)
    knn_test = rng.choice(np.flatnonzero(test), KNN_TEST, replace=False)
    umap_rows = np.sort(rng.choice(n * 256, UMAP_TOKENS, replace=False))
    position = np.stack([np.tile(np.repeat(np.arange(16), 16), n), np.tile(np.tile(np.arange(16), 16), n)], 1).astype(
        np.float32)

    def knn_targets(rows):
        categorical, continuous = patch_label_sets(props, frame, rows)
        return {"has centre": categorical["has centre"], "angle": categorical["angle"],
                "n centres": continuous["n centres"].astype(np.float32), "intensity": continuous["intensity"],
                "radius": continuous["radius"], "offset row": props["off_row"].reshape(-1)[rows],
                "offset col": props["off_col"].reshape(-1)[rows]}

    t_train, t_test = knn_targets(knn_train), knn_targets(knn_test)
    single_train, single_test = t_train["offset row"] >= 0, t_test["offset row"] >= 0
    cat_test, con_test = patch_label_sets(props, frame, np.flatnonzero(test))
    cat_train, con_train = patch_label_sets(props, frame, np.flatnonzero(train))
    metrics["patch"] = {"tokens": int(n * 256), "train tokens": int(train.sum()), "held-out tokens": int(test.sum()),
                        "knn": {"train": KNN_TRAIN, "test": KNN_TEST, "k": KNN_K,
                                "single-centre test tokens": int(single_test.sum())},
                        "share of held-out tokens with a centre": float(cat_test["has centre"].mean()),
                        "clusters": {}, "knn_scores": {}, "blocks": {}}
    saved = {"umap_rows": umap_rows}
    mean_w = props["mean_w"].reshape(-1)

    def run(name: str, x: np.ndarray, ks, keep: bool) -> None:
        """PCA, k-means for each k, scores on held-out and training specimens."""
        if x.shape[1] > PATCH_PCA:
            z, explained = fit_pca(x, train, PATCH_PCA)
        else:
            z, explained = x, 1.0
        log(f"{name}: PCA {z.shape[1]} dims, explained variance {explained:.3f}")
        metrics["patch"]["clusters"][name] = {"pca_explained": explained}
        for k in ks:
            c = order_by(fit_clusters(z[train], z, k), mean_w, k, train)
            entry = {"held-out": cluster_scores(c[test], cat_test, con_test),
                     "train": cluster_scores(c[train], cat_train, con_train),
                     "position predictability (held-out)": position_predictability(c, train, test, k)}
            metrics["patch"]["clusters"][name][f"k={k}"] = entry
            if keep:
                saved[f"clusters_k{k}"] = c.reshape(n, 16, 16).astype(np.uint8)
            log(f"{name} k={k}: held-out eta2 n centres {entry['held-out']['eta2 n centres']:.3f}, "
                f"AMI has centre {entry['held-out']['AMI has centre']:.3f}, "
                f"position {entry['position predictability (held-out)']:.3f}")
        if keep:
            saved["pca"] = z[umap_rows]
            for nb in UMAP_NEIGHBORS:
                saved[f"umap_n{nb}"] = embed(z[umap_rows], nb)
                log(f"{name}: UMAP n_neighbors={nb} done")

    # DINO block-2 tokens: the features the repository's detection head reads.
    x = np.load(FEATURES / "tokens_b02.npy", mmap_mode="r").reshape(n * 256, 384).astype(np.float32)
    run("DINO block 2", x, PATCH_K, keep=True)
    metrics["patch"]["knn_scores"]["DINO block 2"] = knn_scores(x[knn_train], x[knn_test], t_train, t_test,
                                                                single_train, single_test)
    log(f"kNN DINO block 2: {metrics['patch']['knn_scores']['DINO block 2']}")
    del x

    # Control 1: the raw pixels of each patch (the model's own input, 256 values).
    pixels = window.reshape(n, 16, 16, 16, 16).transpose(0, 1, 3, 2, 4).reshape(n * 256, 256).astype(np.float32)
    run("raw pixels", pixels, PATCH_K, keep=False)
    metrics["patch"]["knn_scores"]["raw pixels"] = knn_scores(pixels[knn_train], pixels[knn_test], t_train, t_test,
                                                              single_train, single_test)
    log(f"kNN raw pixels: {metrics['patch']['knn_scores']['raw pixels']}")
    del pixels

    # Control 2: the patch position alone (row, column).
    run("position only", position, PATCH_K, keep=False)
    metrics["patch"]["knn_scores"]["position only"] = knn_scores(position[knn_train], position[knn_test], t_train,
                                                                 t_test, single_train, single_test)

    # Other blocks: the same scores at one k, to see where the information is.
    for block in BLOCKS:
        x = np.load(FEATURES / f"tokens_b{block:02d}.npy", mmap_mode="r").reshape(n * 256, 384).astype(np.float32)
        z, explained = fit_pca(x, train, PATCH_PCA)
        c = order_by(fit_clusters(z[train], z, BLOCK_K), mean_w, BLOCK_K, train)
        metrics["patch"]["blocks"][f"block {block}"] = {
            "pca_explained": explained, "clusters held-out": cluster_scores(c[test], cat_test, con_test),
            "position predictability (held-out)": position_predictability(c, train, test, BLOCK_K),
            "knn": knn_scores(x[knn_train], x[knn_test], t_train, t_test, single_train, single_test)}
        log(f"block {block}: kNN {metrics['patch']['blocks'][f'block {block}']['knn']}")
        del x, z

    np.savez_compressed(OUT / "patch.npz", **saved, **{f"prop_{k}": v for k, v in props.items()})


# ---------------------------------------------------------------------------------------------------------------------
# Frame level
# ---------------------------------------------------------------------------------------------------------------------

def retrieval(x: np.ndarray, specimen: np.ndarray, alpha: np.ndarray) -> dict:
    """Does the nearest other frame show the same crystal? Any frame, and frames of another angle only."""
    x = x.astype(np.float64)
    squared = (x ** 2).sum(1)
    d = squared[:, None] + squared[None, :] - 2 * x @ x.T
    np.fill_diagonal(d, np.inf)
    same = float((specimen[d.argmin(1)] == specimen).mean())
    other = d.copy()
    other[alpha[:, None] == alpha[None, :]] = np.inf
    cross = float((specimen[other.argmin(1)] == specimen).mean())
    return {"same specimen, nearest frame (acc.)": same, "same specimen, nearest frame at another angle (acc.)": cross,
            "chance": float(1 / len(np.unique(specimen)))}


def frame_level(frame: dict, window: np.ndarray, metrics: dict) -> None:
    n = frame["n"]
    b2 = np.load(FEATURES / "tokens_b02.npy", mmap_mode="r")
    mean_b2 = np.concatenate([b2[i:i + 100].astype(np.float32).mean((1, 2)) for i in range(0, n, 100)])
    cls = np.load(FEATURES / "cls.npy")
    pooled = window.reshape(n, 16, 16, 16, 16).astype(np.float32).mean((2, 4)).reshape(n, 256)
    sets = {"mean block-2 token": mean_b2, "CLS token": cls, "raw pixels (16x16 pooled)": pooled}
    thickness_bin = np.digitize(frame["thickness"], [120, 220, 320, 420])
    metrics["frame"] = {"frames": n, "train frames": int(frame["train"].sum()),
                        "held-out frames": int((~frame["train"]).sum()), "sets": {}}
    saved = {}
    subsets = {"all angles": np.ones(n, bool)} | {f"{a:g} mrad": frame["alpha"] == a for a in (1.0, 2.0, 4.0)}
    for set_name, x in sets.items():
        entry = {"retrieval (all frames)": retrieval(x, frame["specimen"], frame["alpha"]), "subsets": {}}
        # Read-outs from training specimens to held-out specimens.
        tr, te = frame["train"], ~frame["train"]
        clf = KNeighborsClassifier(n_neighbors=KNN_K).fit(x[tr], frame["alpha_code"][tr])
        entry["angle, held-out (acc.)"] = float((clf.predict(x[te]) == frame["alpha_code"][te]).mean())
        reg = KNeighborsRegressor(n_neighbors=KNN_K).fit(x[tr], frame["thickness"][tr])
        entry["thickness, held-out (R2)"] = float(r2_score(frame["thickness"][te], reg.predict(x[te])))
        for subset_name, mask in subsets.items():
            rows = np.flatnonzero(mask)
            train = frame["train"][rows]
            z, explained = fit_pca(x[rows], train, FRAME_PCA)
            sub = {"frames": int(len(rows)), "pca_explained": explained}
            key = f"{set_name}|{subset_name}"
            for k in FRAME_K:
                c = fit_clusters(z[train], z, k)
                categorical = {"specimen": frame["specimen"][rows], "angle": frame["alpha_code"][rows],
                               "thickness (5 bins)": thickness_bin[rows]}
                continuous = {"thickness": frame["thickness"][rows]}
                sub[f"k={k}"] = {"all": cluster_scores(c, categorical, continuous),
                                 "held-out": cluster_scores(c[~train], {a: b[~train] for a, b in categorical.items()},
                                                            {a: b[~train] for a, b in continuous.items()})}
                if set_name != "raw pixels (16x16 pooled)":
                    saved[f"{key}|clusters_k{k}"] = c.astype(np.uint8)
            if set_name != "raw pixels (16x16 pooled)":
                saved[f"{key}|rows"] = rows
                for nb in UMAP_NEIGHBORS:
                    saved[f"{key}|umap_n{nb}"] = embed(z, nb)
            entry["subsets"][subset_name] = sub
        metrics["frame"]["sets"][set_name] = entry
        log(f"frame level, {set_name}: retrieval {entry['retrieval (all frames)']}, "
            f"thickness R2 {entry['thickness, held-out (R2)']:.3f}, angle acc {entry['angle, held-out (acc.)']:.3f}")
    np.savez_compressed(OUT / "frame.npz", **saved)


# ---------------------------------------------------------------------------------------------------------------------

def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    labels = np.load(ROOT / "outputs" / "labels.npz")
    n = len(labels["frame_file"])
    specimens = len(labels["specimens"])
    held_out = np.sort(np.random.default_rng(SEED).permutation(specimens)[:N_HELD_OUT])
    alpha = labels["frame_alpha_mrad"].astype(np.float64)
    frame = {"n": n, "specimen": labels["frame_specimen"].astype(np.int64), "alpha": alpha,
             "alpha_code": np.searchsorted(np.array([1.0, 2.0, 4.0]), alpha),
             "thickness": labels["frame_thickness"].astype(np.float32),
             "train": ~np.isin(labels["frame_specimen"], held_out)}
    window = np.load(FEATURES / "window.npy", mmap_mode="r")
    log(f"{n} frames, {specimens} specimens, held out {held_out.tolist()}")
    props = patch_properties(labels, window)
    log(f"patch properties: {int((props['n_centers'] > 0).sum())} of {n * 256} patches hold a centre; "
        f"{int((props['n_centers'] == 1).sum())} hold exactly one")

    metrics = {"settings": {"seed": SEED, "held_out_specimens": held_out.tolist(), "patch_k": list(PATCH_K),
                            "frame_k": list(FRAME_K), "patch_pca": PATCH_PCA, "frame_pca": FRAME_PCA,
                            "umap_neighbors": list(UMAP_NEIGHBORS), "umap_tokens": UMAP_TOKENS,
                            "model": "timm vit_small_patch16_dinov3.lvd1689m (pretrained, not fine-tuned)"}}
    frame_level(frame, window, metrics)
    patch_level(labels, frame, props, window, metrics)
    np.savez_compressed(OUT / "split.npz", train=frame["train"], held_out=held_out)
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=1))
    log("saved metrics.json, patch.npz, frame.npz")


if __name__ == "__main__":
    START = time.time()
    main()
