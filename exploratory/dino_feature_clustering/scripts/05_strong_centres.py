"""Supplementary check. Repeat the patch-level nearest-neighbour read-out for the strongest Bragg centres only.

    .venv/bin/python scripts/05_strong_centres.py

Most labelled centres come from the simulated potential and have little visible intensity in the measured frame.
This check keeps the strongest 10% of the centres of each frame (by the labelling rule's strength ``I_G``) and asks
whether a token's neighbours predict how many of those its patch holds and where a single one sits in the patch.
Same split, same sampled tokens and same k as ``03_analyze.py``. Output: ``outputs/analysis/metrics_strong.json``.
"""

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, r2_score
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "outputs" / "features"
ANALYSIS = ROOT / "outputs" / "analysis"
SEED, KNN_TRAIN, KNN_TEST, KNN_K, TOP = 0, 60_000, 20_000, 15, 0.10


def main() -> None:
    labels = np.load(ROOT / "outputs" / "labels.npz")
    split = np.load(ANALYSIS / "split.npz")
    n = len(labels["frame_file"])
    frame, strength = labels["peak_frame"].astype(np.int64), labels["peak_I_G"].astype(np.float64)
    # The strongest 10% of each frame's centres.
    order = np.lexsort((-strength, frame))
    start = np.searchsorted(frame[order], np.arange(n))
    count = np.bincount(frame, minlength=n)
    rank = np.empty(len(frame), np.int64)
    rank[order] = np.arange(len(frame)) - start[frame[order]]
    strong = rank < np.ceil(TOP * count[frame])

    rows = np.rint(labels["peak_row"]).astype(np.int64) // 16
    cols = np.rint(labels["peak_col"]).astype(np.int64) // 16
    flat = frame * 256 + rows * 16 + cols
    n_strong = np.bincount(flat[strong], minlength=n * 256)
    single = strong & (n_strong[flat] == 1)
    off_row = np.full(n * 256, -1.0, np.float32)
    off_col = np.full(n * 256, -1.0, np.float32)
    off_row[flat[single]] = labels["peak_row"][single] - 16 * rows[single]
    off_col[flat[single]] = labels["peak_col"][single] - 16 * cols[single]

    # The token samples of 03_analyze.py (same generator, same order of draws).
    train = split["train"][np.repeat(np.arange(n), 256)]
    rng = np.random.default_rng(SEED)
    tr = rng.choice(np.flatnonzero(train), KNN_TRAIN, replace=False)
    te = rng.choice(np.flatnonzero(~train), KNN_TEST, replace=False)

    window = np.load(FEATURES / "window.npy", mmap_mode="r")
    position = np.stack([np.tile(np.repeat(np.arange(16), 16), n), np.tile(np.tile(np.arange(16), 16), n)], 1).astype(
        np.float32)
    sets = {
        "DINO block 2": lambda: np.load(FEATURES / "tokens_b02.npy", mmap_mode="r").reshape(n * 256, 384),
        "DINO block 11": lambda: np.load(FEATURES / "tokens_b11.npy", mmap_mode="r").reshape(n * 256, 384),
        "raw pixels": lambda: window.reshape(n, 16, 16, 16, 16).transpose(0, 1, 3, 2, 4).reshape(n * 256, 256),
        "position only": lambda: position,
    }
    out = {"strong centres": int(strong.sum()), "share of centres": float(strong.mean()),
           "held-out patches with a strong centre": float((n_strong[te] > 0).mean()),
           "held-out single-strong-centre tokens": int((off_row[te] >= 0).sum()), "scores": {}}
    for name, load in sets.items():
        x = load()
        x_tr, x_te = x[np.sort(tr)].astype(np.float32), x[np.sort(te)].astype(np.float32)
        a, b = np.sort(tr), np.sort(te)
        clf = KNeighborsClassifier(n_neighbors=KNN_K, algorithm="brute", n_jobs=4).fit(x_tr, n_strong[a] > 0)
        reg = KNeighborsRegressor(n_neighbors=KNN_K, algorithm="brute", n_jobs=4).fit(x_tr, n_strong[a].astype(np.float32))
        s_tr, s_te = off_row[a] >= 0, off_row[b] >= 0
        scores = {"has strong centre (balanced acc.)": float(balanced_accuracy_score(n_strong[b] > 0, clf.predict(x_te))),
                  "n strong centres (R2)": float(r2_score(n_strong[b], reg.predict(x_te)))}
        for label, target in (("offset row (R2)", off_row), ("offset col (R2)", off_col)):
            r = KNeighborsRegressor(n_neighbors=KNN_K, algorithm="brute", n_jobs=4).fit(x_tr[s_tr], target[a][s_tr])
            scores[label] = float(r2_score(target[b][s_te], r.predict(x_te[s_te])))
        out["scores"][name] = scores
        print(name, {k: round(v, 3) for k, v in scores.items()}, flush=True)
    (ANALYSIS / "metrics_strong.json").write_text(json.dumps(out, indent=1))
    print({k: v for k, v in out.items() if k != "scores"})


if __name__ == "__main__":
    main()
