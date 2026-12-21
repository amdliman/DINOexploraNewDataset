"""Step 8. Scale-independent patch-level read-outs, with a full-strength position baseline.

    .venv/bin/python scripts/08_readouts.py

Why this exists. The nearest-neighbour read-outs of ``03_analyze.py`` and ``05_strong_centres.py`` have two weaknesses:

- Distances between raw block-2 tokens are set by a handful of features: five of the 384 carry about 90% of the
  variance. Standardizing the features changes those read-outs substantially.
- Their "position only" control used 15 neighbours on (row, column). About 230 training tokens share each position,
  so 15 of them give a noisy estimate of the position's mean, and the control understated what position explains.

This step uses a linear read-out (ridge regression on standardized features), which does not depend on feature
scale, and a position control that is one indicator per patch position, i.e. the mean of each position.

Feature sets are the tokens of one block, the concatenated tokens of several blocks, and the patch's raw pixels.
For each feature set, alone and together with the position indicators:
    n centres        number of labelled centres in the patch
    n strong         number of the frame's strongest 10% of centres in the patch
    offset row, col  where a single strong centre sits inside its 16 x 16 patch (patches with exactly one)

All scores are R2 on held-out crystals, over five splits of 24 fit and 10 held-out crystals (seed 0 is the split of
``03_analyze.py``). The nearest-neighbour sensitivity to standardization is recorded for split 0.

Output: ``outputs/analysis/metrics_readouts.json``.
"""

import json
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.neighbors import KNeighborsRegressor

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "outputs" / "features"
ANALYSIS = ROOT / "outputs" / "analysis"
SPLITS = (0, 1, 2, 3, 4)
N_HELD_OUT = 10
TRAIN, TEST = 200_000, 100_000
ALPHA = 10.0
TOP = 0.10
BLOCKS = (2, 5, 8, 11)
COMBINATIONS = ((2, 5), (2, 11), (2, 5, 8, 11))          # token vectors of several blocks, concatenated
KNN_TRAIN, KNN_TEST, KNN_K = 60_000, 20_000, 15
TARGETS = ("n centres", "n strong", "offset row", "offset col")


def standardize(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu, sd = a.mean(0), a.std(0) + 1e-6
    return (a - mu) / sd, (b - mu) / sd


def onehot(position: np.ndarray) -> np.ndarray:
    out = np.zeros((len(position), 256), np.float32)
    out[np.arange(len(position)), position] = 1
    return out


def linear(a, b, y, tr, te, single_tr, single_te) -> dict:
    """Ridge read-outs of the four targets; R2 on the held-out tokens."""
    counts = Ridge(alpha=ALPHA).fit(a, np.stack([y["n centres"][tr], y["n strong"][tr]], 1)).predict(b)
    offs = Ridge(alpha=ALPHA).fit(a[single_tr], np.stack([y["offset row"][tr][single_tr], y["offset col"][tr][single_tr]], 1)
                                  ).predict(b[single_te])
    return {"n centres": float(r2_score(y["n centres"][te], counts[:, 0])),
            "n strong": float(r2_score(y["n strong"][te], counts[:, 1])),
            "offset row": float(r2_score(y["offset row"][te][single_te], offs[:, 0])),
            "offset col": float(r2_score(y["offset col"][te][single_te], offs[:, 1]))}


def knn(a, b, y, tr, te, single_tr, single_te) -> dict:
    out = {}
    for name in ("n centres", "n strong"):
        m = KNeighborsRegressor(n_neighbors=KNN_K, algorithm="brute", n_jobs=4).fit(a, y[name][tr])
        out[name] = float(r2_score(y[name][te], m.predict(b)))
    for name in ("offset row", "offset col"):
        m = KNeighborsRegressor(n_neighbors=KNN_K, algorithm="brute", n_jobs=4).fit(a[single_tr], y[name][tr][single_tr])
        out[name] = float(r2_score(y[name][te][single_te], m.predict(b[single_te])))
    return out


def summarize(runs: list[dict]) -> dict:
    return {k: {"mean": float(np.mean([r[k] for r in runs])), "min": float(np.min([r[k] for r in runs])),
                "max": float(np.max([r[k] for r in runs]))} for k in runs[0]}


def main() -> None:
    start = time.time()
    labels = np.load(ROOT / "outputs" / "labels.npz")
    n = len(labels["frame_file"])
    n_spec = len(labels["specimens"])
    token_spec = np.repeat(labels["frame_specimen"].astype(np.int64), 256)

    # Targets for every token.
    frame, strength = labels["peak_frame"].astype(np.int64), labels["peak_I_G"].astype(np.float64)
    order = np.lexsort((-strength, frame))
    count = np.bincount(frame, minlength=n)
    rank = np.empty(len(frame), np.int64)
    rank[order] = np.arange(len(frame)) - np.searchsorted(frame[order], np.arange(n))[frame[order]]
    strong = rank < np.ceil(TOP * count[frame])
    rows = np.rint(labels["peak_row"]).astype(np.int64) // 16
    cols = np.rint(labels["peak_col"]).astype(np.int64) // 16
    flat = frame * 256 + rows * 16 + cols
    y = {"n centres": np.bincount(flat, minlength=n * 256).astype(np.float32),
         "n strong": np.bincount(flat[strong], minlength=n * 256).astype(np.float32),
         "offset row": np.full(n * 256, -1.0, np.float32), "offset col": np.full(n * 256, -1.0, np.float32)}
    single = strong & (y["n strong"][flat] == 1)
    y["offset row"][flat[single]] = labels["peak_row"][single] - 16 * rows[single]
    y["offset col"][flat[single]] = labels["peak_col"][single] - 16 * cols[single]

    window = np.load(FEATURES / "window.npy")                                       # float16, in memory
    pixels = window.reshape(n, 16, 16, 16, 16).transpose(0, 1, 3, 2, 4).reshape(n * 256, 256)
    tokens = {b: np.load(FEATURES / f"tokens_b{b:02d}.npy", mmap_mode="r").reshape(n * 256, 384) for b in BLOCKS}

    runs: dict[str, list[dict]] = {}
    sizes = []
    out = {"settings": {"splits": list(SPLITS), "held_out": N_HELD_OUT, "train tokens": TRAIN, "test tokens": TEST,
                        "ridge alpha": ALPHA, "strong share": TOP, "knn": {"train": KNN_TRAIN, "test": KNN_TEST, "k": KNN_K}},
           "variance spread": {}, "linear": {}, "knn sensitivity (split 0)": {}}

    for seed in SPLITS:
        held = np.random.default_rng(seed).permutation(n_spec)[:N_HELD_OUT]
        train = ~np.isin(token_spec, held)
        rng = np.random.default_rng(100 + seed)
        tr = np.sort(rng.choice(np.flatnonzero(train), TRAIN, replace=False))
        te = np.sort(rng.choice(np.flatnonzero(~train), TEST, replace=False))
        single_tr, single_te = y["offset row"][tr] >= 0, y["offset row"][te] >= 0
        sizes.append({"single strong train": int(single_tr.sum()), "single strong test": int(single_te.sum())})
        pos_tr, pos_te = onehot(tr % 256), onehot(te % 256)
        runs.setdefault("position only", []).append(linear(pos_tr, pos_te, y, tr, te, single_tr, single_te))
        feature_sets = [(f"DINO block {b}", tokens[b]) for b in BLOCKS] + [("raw pixels", pixels)]
        kept = {}
        for name, source in feature_sets:
            a, b = standardize(source[tr].astype(np.float32), source[te].astype(np.float32))
            kept[name] = (a, b)
            runs.setdefault(name, []).append(linear(a, b, y, tr, te, single_tr, single_te))
            runs.setdefault(name + " + position", []).append(
                linear(np.hstack([a, pos_tr]), np.hstack([b, pos_te]), y, tr, te, single_tr, single_te))
            if seed == 0 and name.startswith("DINO"):
                raw = source[tr].astype(np.float32)
                v = np.sort(raw.var(0))[::-1]
                out["variance spread"][name] = {"share of variance in top 5 features": float(v[:5].sum() / v.sum())}
        for blocks in COMBINATIONS:
            name = "DINO blocks " + " + ".join(str(b) for b in blocks)
            a = np.hstack([kept[f"DINO block {b}"][0] for b in blocks])
            b = np.hstack([kept[f"DINO block {b}"][1] for b in blocks])
            runs.setdefault(name, []).append(linear(a, b, y, tr, te, single_tr, single_te))
            runs.setdefault(name + " + position", []).append(
                linear(np.hstack([a, pos_tr]), np.hstack([b, pos_te]), y, tr, te, single_tr, single_te))
        del kept
        print(f"[{time.time() - start:5.0f} s] split {seed} done", flush=True)

    # Nearest-neighbour sensitivity to standardization, on the token sample of 03_analyze.py (split 0).
    train0 = ~np.isin(token_spec, np.random.default_rng(0).permutation(n_spec)[:N_HELD_OUT])
    rng = np.random.default_rng(0)
    tr = np.sort(rng.choice(np.flatnonzero(train0), KNN_TRAIN, replace=False))
    te = np.sort(rng.choice(np.flatnonzero(~train0), KNN_TEST, replace=False))
    single_tr, single_te = y["offset row"][tr] >= 0, y["offset row"][te] >= 0
    for block in (2, 11):
        a, b = tokens[block][tr].astype(np.float32), tokens[block][te].astype(np.float32)
        out["knn sensitivity (split 0)"][f"DINO block {block}, raw"] = knn(a, b, y, tr, te, single_tr, single_te)
        sa, sb = standardize(a, b)
        out["knn sensitivity (split 0)"][f"DINO block {block}, standardized"] = knn(sa, sb, y, tr, te, single_tr, single_te)
    print(f"[{time.time() - start:5.0f} s] nearest-neighbour sensitivity done", flush=True)

    out["linear"] = {name: summarize(r) for name, r in runs.items()}
    # What a feature set adds to the position indicators, split by split (paired differences).
    out["gain over position"] = {
        name: summarize([{t: both[t] - base[t] for t in TARGETS} for both, base in zip(runs[name + " + position"],
                                                                                    runs["position only"])])
        for name in runs if not name.endswith("position") and name != "position only"}
    # What a feature set scores above position on its own, split by split.
    out["alone minus position"] = {
        name: summarize([{t: alone[t] - base[t] for t in TARGETS} for alone, base in zip(runs[name], runs["position only"])])
        for name in runs if not name.endswith("position") and name != "position only"}
    out["settings"]["single strong test tokens"] = [s["single strong test"] for s in sizes]
    (ANALYSIS / "metrics_readouts.json").write_text(json.dumps(out, indent=1))

    print(f"\n{'linear read-out (R2, mean [min, max])':32s} " + " ".join(f"{t:>24s}" for t in TARGETS))
    for name, s in out["linear"].items():
        print(f"{name:32s} " + " ".join(f"{s[t]['mean']:7.3f} [{s[t]['min']:6.3f},{s[t]['max']:6.3f}]" for t in TARGETS))
    print("\ngain of (features + position) over position only, paired by split:")
    for name, g in out["gain over position"].items():
        print(f"{name:32s} " + " ".join(f"{g[t]['mean']:7.3f} [{g[t]['min']:6.3f},{g[t]['max']:6.3f}]" for t in TARGETS))
    print("\nfeatures alone minus position only, paired by split:")
    for name, g in out["alone minus position"].items():
        print(f"{name:32s} " + " ".join(f"{g[t]['mean']:7.3f} [{g[t]['min']:6.3f},{g[t]['max']:6.3f}]" for t in TARGETS))
    print("\nnearest neighbours (split 0):")
    for name, s in out["knn sensitivity (split 0)"].items():
        print(f"{name:32s} " + " ".join(f"{s[t]:7.3f}" for t in TARGETS))
    print("variance spread:", out["variance spread"], "| single strong test tokens:", out["settings"]["single strong test tokens"])


if __name__ == "__main__":
    main()
