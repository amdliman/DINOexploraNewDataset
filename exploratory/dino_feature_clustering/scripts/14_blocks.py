"""Step 14. Which transformer blocks, alone or combined, are best?

    .venv/bin/python scripts/14_blocks.py

All twelve blocks (0 to 11) are scored, alone and in combination, at two levels.

Patch level. A linear read-out (ridge regression on standardized token features, with an intercept) predicts fifteen
quantities of a patch, and is scored by R2 on held-out crystals over three crystal splits:

    Bragg position     where a single strong centre sits inside its 16 x 16 patch (row and column offset)
    Bragg content      number of centres, number of strong centres, disk coverage, disk overlap, overlapping disks
    scattering         kinematic intensity, excess over kinematic, scattered fraction, kinematic agreement, thickness
    (also recorded)    radius, intensity, convergence angle

  Every combination of one, two or three blocks is evaluated (298 combinations). From the best triple, blocks are
  then added one at a time, keeping at each step the block that helps most (forward selection up to eight blocks),
  and all twelve together are evaluated. The ridge penalty of every combination is chosen inside the fit crystals
  (18 to fit, 6 to score), so larger combinations are not handicapped by a penalty tuned for smaller ones.

  The regressions are solved from per-crystal sums of products, so the 640,000 x 4,608 feature matrix is never
  held in memory. Features are standardized with statistics of all tokens (no labels are involved in that step).

Frame level. A frame is its mean patch token after each block and its CLS token after each block (24 parts).
Parts are standardized and concatenated; because squared distances add over concatenated parts, the distance
matrix of any combination is the sum of the parts' matrices. Every combination of one, two or three parts is
evaluated (2,324), then forward selection up to eight parts for each score:

    pixel neighbours kept     share of a frame's 10 nearest frames by raw pixels that are among its 10 nearest here
    same crystal, other angle the nearest frame at another convergence angle is the same crystal
    thickness, scattered fraction   15 nearest neighbours, from fit crystals to held-out crystals (R2)

Outputs: ``outputs/analysis/metrics_blocks.json``. Scratch files in ``outputs/analysis/tmp_blocks/`` are removed.
"""

import itertools
import json
import shutil
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.linalg import solve
from sklearn.linear_model import Ridge

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "outputs" / "features"
ANALYSIS = ROOT / "outputs" / "analysis"
TMP = ANALYSIS / "tmp_blocks"
BLOCKS = tuple(range(12))
DIM = 384
SPLITS = (0, 1, 2)
N_HELD_OUT = 10
INNER = 6
ALPHAS = (1e2, 1e3, 1e4, 1e5)
TOP = 0.10
MAX_EXHAUSTIVE = 3
MAX_FORWARD = 8
K, KNN_K = 10, 15
PHYSICAL = ("radius", "n centres", "n strong", "disk coverage", "disk overlap", "disk multiplicity", "intensity",
            "kinematic intensity", "excess over kinematic", "thickness", "angle", "scattered fraction", "kinematic agreement")
OFFSETS = ("offset row", "offset col")
GROUPS = {"Bragg position": OFFSETS,
          "Bragg content": ("n centres", "n strong", "disk coverage", "disk overlap", "disk multiplicity"),
          "scattering": ("kinematic intensity", "excess over kinematic", "scattered fraction", "kinematic agreement", "thickness")}
START = time.time()


def log(message: str) -> None:
    print(f"[{time.time() - START:6.0f} s] {message}", flush=True)


def name_of(blocks) -> str:
    return "+".join(str(b) for b in blocks)


# ---------------------------------------------------------------------------------------------------------------------
# Patch level
# ---------------------------------------------------------------------------------------------------------------------

def targets_of_patches(labels) -> tuple[np.ndarray, np.ndarray]:
    """Physical quantities of every patch ``[N * 256, 13]`` and offsets ``[N * 256, 2]`` (-1 where undefined)."""
    n = len(labels["frame_file"])
    props = np.load(ANALYSIS / "patch.npz")
    built = np.load(ANALYSIS / "physics_targets.npz")
    ones = np.ones((1, 16, 16), np.float32)
    full = {"radius": props["prop_radius"], "n centres": props["prop_n_centers"].astype(np.float32),
            "intensity": props["prop_mean_w"],
            "thickness": labels["frame_thickness"].astype(np.float32)[:, None, None] * ones,
            "angle": np.log2(labels["frame_alpha_mrad"]).astype(np.float32)[:, None, None] * ones,
            "scattered fraction": built["scattered fraction"][:, None, None] * ones,
            "kinematic agreement": built["kinematic agreement"][:, None, None] * ones}
    full |= {t: built[t] for t in PHYSICAL if t not in full}
    y = np.stack([full[t].reshape(-1) for t in PHYSICAL], 1).astype(np.float64)

    frame, strength = labels["peak_frame"].astype(np.int64), labels["peak_I_G"].astype(np.float64)
    order = np.lexsort((-strength, frame))
    count = np.bincount(frame, minlength=n)
    rank = np.empty(len(frame), np.int64)
    rank[order] = np.arange(len(frame)) - np.searchsorted(frame[order], np.arange(n))[frame[order]]
    strong = rank < np.ceil(TOP * count[frame])
    rows = np.rint(labels["peak_row"]).astype(np.int64) // 16
    cols = np.rint(labels["peak_col"]).astype(np.int64) // 16
    flat = frame * 256 + rows * 16 + cols
    n_strong = np.bincount(flat[strong], minlength=n * 256)
    single = strong & (n_strong[flat] == 1)
    off = np.full((n * 256, 2), -1.0)
    off[flat[single], 0] = labels["peak_row"][single] - 16 * rows[single]
    off[flat[single], 1] = labels["peak_col"][single] - 16 * cols[single]
    return y, off


class Sums:
    """Per-crystal sums of products of [standardized features, 1] and targets, for one population of tokens."""

    def __init__(self, name: str, n_crystals: int, n_targets: int) -> None:
        d = len(BLOCKS) * DIM + 1
        self.gram = np.lib.format.open_memmap(TMP / f"gram_{name}.npy", "w+", np.float32, (n_crystals, d, d))
        self.xty = np.zeros((n_crystals, d, n_targets))
        self.yty = np.zeros((n_crystals, n_targets))
        self.ysum = np.zeros((n_crystals, n_targets))
        self.n = np.zeros(n_crystals)

    def add(self, c: int, x: np.ndarray, y: np.ndarray) -> None:
        if len(x) == 0:
            return
        self.gram[c] += x.T @ x
        self.xty[c] += x.T.astype(np.float64) @ y
        self.yty[c] += (y ** 2).sum(0)
        self.ysum[c] += y.sum(0)
        self.n[c] += len(x)

    def total(self, crystals) -> dict:
        g = np.zeros(self.gram.shape[1:])
        for c in crystals:
            g += self.gram[c]
        # Summed in float64, kept in float32 to bound memory; sub-blocks are cast back to float64 when solved.
        return {"g": g.astype(np.float32), "xty": self.xty[crystals].sum(0), "yty": self.yty[crystals].sum(0),
                "ysum": self.ysum[crystals].sum(0), "n": float(self.n[crystals].sum())}


def columns(blocks) -> np.ndarray:
    """Feature columns of a combination of blocks, with the intercept column last."""
    return np.concatenate([np.arange(b * DIM, (b + 1) * DIM) for b in blocks] + [np.array([len(BLOCKS) * DIM])])


def merged(a: dict, b: dict) -> dict:
    """Sums of two disjoint sets of crystals, with the Gram matrix left as a pair to add after sub-setting."""
    return {"g": (a["g"], b["g"]), "xty": a["xty"] + b["xty"], "yty": a["yty"] + b["yty"], "ysum": a["ysum"] + b["ysum"],
            "n": a["n"] + b["n"]}


def sub_gram(g, cols: np.ndarray) -> np.ndarray:
    if isinstance(g, tuple):
        return sub_gram(g[0], cols) + sub_gram(g[1], cols)
    return g[np.ix_(cols, cols)].astype(np.float64)


def fit_and_score(fit: dict, test: dict, cols: np.ndarray, alpha: float) -> np.ndarray:
    """R2 of every target on ``test`` for a ridge fitted on ``fit`` (targets standardized by the fit sums)."""
    mean = fit["ysum"] / fit["n"]
    sd = np.sqrt(np.maximum(fit["yty"] / fit["n"] - mean ** 2, 1e-12))
    g = sub_gram(fit["g"], cols)
    rhs = (fit["xty"][cols] - np.outer(g[:, -1], mean)) / sd                 # the last column is the intercept: X'1
    penalty = alpha * np.eye(len(cols))
    penalty[-1, -1] = 0.0                                             # the intercept is not penalized
    coef = solve(g + penalty, rhs, assume_a="pos")
    gt = sub_gram(test["g"], cols)
    xty = (test["xty"][cols] - np.outer(gt[:, -1], mean)) / sd
    yty = (test["yty"] - 2 * mean * test["ysum"] + test["n"] * mean ** 2) / sd ** 2
    sse = yty - 2 * (coef * xty).sum(0) + ((gt @ coef) * coef).sum(0)
    test_mean = (test["ysum"] / test["n"] - mean) / sd
    return 1 - sse / (yty - test["n"] * test_mean ** 2)


def evaluate(sums: dict, blocks) -> np.ndarray:
    """Held-out R2 of the thirteen physical quantities and the two offsets, with the penalty chosen inside the fit."""
    cols = columns(blocks)
    out = []
    for population in ("all", "single"):
        s = sums[population]
        inner = [fit_and_score(s["inner_fit"], s["inner_val"], cols, a).mean() for a in ALPHAS]
        out.append(fit_and_score(merged(s["inner_fit"], s["inner_val"]), s["test"], cols, ALPHAS[int(np.argmax(inner))]))
    return np.concatenate(out)


def group_scores(r2: dict) -> dict:
    scores = {g: float(np.mean([r2[t] for t in members])) for g, members in GROUPS.items()}
    scores["overall"] = float(np.mean(list(scores.values())))
    return scores


def patch_level(labels, out: dict) -> None:
    n = len(labels["frame_file"])
    n_spec = len(labels["specimens"])
    specimen = labels["frame_specimen"].astype(np.int64)
    y_all, off_all = targets_of_patches(labels)
    tokens = [np.load(FEATURES / f"tokens_b{b:02d}.npy", mmap_mode="r") for b in BLOCKS]
    d = len(BLOCKS) * DIM

    def chunk(f0: int, f1: int) -> np.ndarray:
        return np.concatenate([t[f0:f1].astype(np.float32).reshape(-1, DIM) for t in tokens], 1)

    # Feature statistics over all tokens (no labels involved).
    total, total_sq = np.zeros(d), np.zeros(d)
    for f0 in range(0, n, 25):
        x = chunk(f0, f0 + 25).astype(np.float64)
        total += x.sum(0); total_sq += (x ** 2).sum(0)
    mean = total / (n * 256)
    std = np.sqrt(np.maximum(total_sq / (n * 256) - mean ** 2, 0)) + 1e-6
    mean32, std32 = mean.astype(np.float32), std.astype(np.float32)
    log("feature statistics done")

    acc = {"all": Sums("all", n_spec, len(PHYSICAL)), "single": Sums("single", n_spec, len(OFFSETS))}
    for f0 in range(0, n, 25):                                        # one file, hence one crystal, per step
        frames = specimen[f0:f0 + 25]
        assert (frames == frames[0]).all()
        x = np.concatenate([(chunk(f0, f0 + 25) - mean32) / std32, np.ones((len(frames) * 256, 1), np.float32)], 1)
        rows = slice(f0 * 256, (f0 + 25) * 256)
        acc["all"].add(int(frames[0]), x, y_all[rows])
        keep = off_all[rows, 0] >= 0
        acc["single"].add(int(frames[0]), x[keep], off_all[rows][keep])
        if (f0 // 25 + 1) % 20 == 0:
            log(f"sums of products: {f0 // 25 + 1}/{n // 25} files")
    for a in acc.values():
        a.gram.flush()

    # Self-check of the sums against a direct fit, for block 2 on split 0.
    held0 = np.random.default_rng(0).permutation(n_spec)[:N_HELD_OUT]
    fit0 = np.array([c for c in range(n_spec) if c not in set(held0.tolist())])
    by_sums = fit_and_score(acc["all"].total(fit0), acc["all"].total(held0), columns((2,)), 1e3)
    x2 = (tokens[2].reshape(n * 256, DIM).astype(np.float32) - mean32[2 * DIM:3 * DIM]) / std32[2 * DIM:3 * DIM]
    token_fit = np.repeat(~np.isin(specimen, held0), 256)
    ys = (y_all - y_all[token_fit].mean(0)) / y_all[token_fit].std(0)
    pred = Ridge(alpha=1e3).fit(x2[token_fit], ys[token_fit]).predict(x2[~token_fit])
    direct = 1 - ((ys[~token_fit] - pred) ** 2).sum(0) / ((ys[~token_fit] - ys[~token_fit].mean(0)) ** 2).sum(0)
    worst = float(np.abs(by_sums - direct).max())
    assert worst < 5e-3, f"sums and direct fit disagree by {worst}"
    log(f"self-check: sums reproduce a direct ridge fit (largest R2 difference {worst:.1e})")
    del x2, pred, ys

    # Position-only control: the mean of each patch position on the fit crystals.
    names = PHYSICAL + OFFSETS
    position = np.tile(np.arange(256), n)
    token_spec = np.repeat(specimen, 256)
    control = []
    splits = []
    for seed in SPLITS:
        held = np.random.default_rng(seed).permutation(n_spec)[:N_HELD_OUT]
        fit = np.array([c for c in range(n_spec) if c not in set(held.tolist())])
        order = np.random.default_rng(1000 + seed).permutation(fit)
        splits.append((held, fit, order[INNER:], order[:INNER]))
        tr = np.isin(token_spec, fit)
        scores = []
        for y, mask in ((y_all, np.ones(n * 256, bool)), (off_all, off_all[:, 0] >= 0)):
            a, b = tr & mask, ~tr & mask
            for j in range(y.shape[1]):
                cnt = np.maximum(np.bincount(position[a], minlength=256), 1)
                means = np.bincount(position[a], weights=y[a, j], minlength=256) / cnt
                t = y[b, j]
                scores.append(1 - ((t - means[position[b]]) ** 2).sum() / ((t - t.mean()) ** 2).sum())
        control.append(dict(zip(names, scores)))
    out["patch"]["position only"] = {t: float(np.mean([c[t] for c in control])) for t in names}
    out["patch"]["position only"]["groups"] = group_scores(out["patch"]["position only"])

    results: dict[tuple, list] = {}
    per_split = []
    for seed, (held, fit, inner_fit, inner_val) in zip(SPLITS, splits):
        per_split.append({p: {"test": a.total(held), "inner_fit": a.total(inner_fit), "inner_val": a.total(inner_val)}
                          for p, a in acc.items()})
        log(f"split {seed}: sums over crystal sets ready")

    def run(blocks) -> dict:
        blocks = tuple(sorted(blocks))
        if blocks not in results:
            results[blocks] = [evaluate(s, blocks) for s in per_split]
        r = np.array(results[blocks])
        r2 = dict(zip(names, r.mean(0)))
        return {"r2": {t: float(v) for t, v in r2.items()}, "groups": group_scores(r2),
                "groups by split": [group_scores(dict(zip(names, row))) for row in r]}

    done = 0
    combos = [c for k in range(1, MAX_EXHAUSTIVE + 1) for c in itertools.combinations(BLOCKS, k)]
    for c in combos:
        run(c)
        done += 1
        if done % 50 == 0:
            log(f"patch level: {done}/{len(combos)} combinations")
    table = {name_of(c): run(c) for c in combos}

    # Forward selection from the best triple, for the overall score and for the Bragg position score.
    forward = {}
    for objective in ("overall", "Bragg position"):
        best = max((c for c in combos if len(c) == MAX_EXHAUSTIVE), key=lambda c: table[name_of(c)]["groups"][objective])
        path = [{"blocks": list(best), "score": table[name_of(best)]["groups"][objective]}]
        current = best
        while len(current) < MAX_FORWARD:
            candidates = [tuple(sorted(current + (b,))) for b in BLOCKS if b not in current]
            scored = [(run(c)["groups"][objective], c) for c in candidates]
            score, current = max(scored)
            table[name_of(current)] = run(current)
            for _, c in scored:
                table[name_of(c)] = run(c)
            path.append({"blocks": list(current), "score": score})
            log(f"forward ({objective}): {name_of(current)} -> {score:.4f}")
        forward[objective] = path
    table[name_of(BLOCKS)] = run(BLOCKS)
    log(f"all twelve blocks: {table[name_of(BLOCKS)]['groups']}")
    out["patch"] |= {"targets": list(names), "groups": {g: list(m) for g, m in GROUPS.items()}, "combinations": table,
                     "forward": forward}


# ---------------------------------------------------------------------------------------------------------------------
# Frame level
# ---------------------------------------------------------------------------------------------------------------------

def frame_level(labels, out: dict) -> None:
    n = len(labels["frame_file"])
    n_spec = len(labels["specimens"])
    spec, alpha = labels["frame_specimen"].astype(np.int64), labels["frame_alpha_mrad"]
    thick = labels["frame_thickness"].astype(np.float64)
    scattered = np.load(ANALYSIS / "physics_targets.npz")["scattered fraction"].astype(np.float64)

    def distances(x: np.ndarray) -> np.ndarray:
        x = x.astype(np.float64)
        x = (x - x.mean(0)) / (x.std(0) + 1e-6)
        sq = (x ** 2).sum(1)
        return (sq[:, None] + sq[None, :] - 2 * x @ x.T).astype(np.float32)

    window = np.load(FEATURES / "window.npy", mmap_mode="r")
    pix = np.concatenate([window[i:i + 250].astype(np.float32).reshape(-1, 65536) for i in range(0, n, 250)]).astype(np.float64)
    sq = (pix ** 2).sum(1)
    pix_d = sq[:, None] + sq[None, :] - 2 * pix @ pix.T
    np.fill_diagonal(pix_d, np.inf)
    pix_nn = np.argpartition(pix_d, K, axis=1)[:, :K]
    del pix, pix_d

    parts = {}
    for b in BLOCKS:
        t = np.load(FEATURES / f"tokens_b{b:02d}.npy", mmap_mode="r")
        parts[f"mean{b}"] = distances(np.concatenate([t[i:i + 100].astype(np.float32).mean((1, 2)) for i in range(0, n, 100)]))
    cls = np.load(FEATURES / "cls_blocks.npy")
    for b in BLOCKS:
        parts[f"cls{b}"] = distances(cls[:, b])
    names = list(parts)
    log(f"frame level: {len(names)} distance matrices ready")

    same_angle = alpha[:, None] == alpha[None, :]
    folds = []
    for seed in SPLITS:
        held = np.random.default_rng(seed).permutation(n_spec)[:N_HELD_OUT]
        folds.append(~np.isin(spec, held))
    diag = np.arange(n)

    def score(combo) -> dict:
        d = parts[combo[0]].copy()
        for p in combo[1:]:
            d += parts[p]
        d[diag, diag] = np.inf
        near = np.argpartition(d, K, axis=1)[:, :K]
        kept = float(np.mean([len(np.intersect1d(a, b)) for a, b in zip(near, pix_nn)]) / K)
        same = float((spec[d.argmin(1)] == spec).mean())
        other = np.where(same_angle, np.inf, d)
        cross = float((spec[other.argmin(1)] == spec).mean())
        r2 = {"thickness": [], "scattered fraction": []}
        for train in folds:
            sub = d[np.ix_(~train, train)]
            nb = np.argpartition(sub, KNN_K, axis=1)[:, :KNN_K]
            for key, v in (("thickness", thick), ("scattered fraction", scattered)):
                t, p = v[~train], v[train][nb].mean(1)
                r2[key].append(1 - ((t - p) ** 2).sum() / ((t - t.mean()) ** 2).sum())
        return {"pixel neighbours kept": kept, "same crystal": same, "same crystal, other angle": cross,
                "thickness": float(np.mean(r2["thickness"])), "scattered fraction": float(np.mean(r2["scattered fraction"]))}

    table = {}
    combos = [c for k in range(1, MAX_EXHAUSTIVE + 1) for c in itertools.combinations(names, k)]
    for i, c in enumerate(combos):
        table["+".join(c)] = score(c)
        if (i + 1) % 500 == 0:
            log(f"frame level: {i + 1}/{len(combos)} combinations")
    forward = {}
    for objective in ("pixel neighbours kept", "same crystal, other angle", "thickness", "scattered fraction"):
        best = max((c for c in combos if len(c) == MAX_EXHAUSTIVE), key=lambda c: table["+".join(c)][objective])
        path = [{"parts": list(best), "score": table["+".join(best)][objective]}]
        current = best
        while len(current) < MAX_FORWARD:
            scored = []
            for p in names:
                if p not in current:
                    c = tuple(sorted(current + (p,), key=names.index))
                    table["+".join(c)] = table.get("+".join(c)) or score(c)
                    scored.append((table["+".join(c)][objective], c))
            value, current = max(scored)
            path.append({"parts": list(current), "score": value})
        forward[objective] = path
        log(f"forward ({objective}): " + " | ".join(f"{len(s['parts'])}: {s['score']:.3f}" for s in path))
    everything = tuple(names)
    table["+".join(everything)] = score(everything)
    all_means = tuple(n_ for n_ in names if n_.startswith("mean"))
    table["+".join(all_means)] = score(all_means)
    out["frame"] = {"parts": names, "combinations": table, "forward": forward,
                    "chance": {"pixel neighbours kept": K / (n - 1), "same crystal": 1 / n_spec}}


def main() -> None:
    if TMP.exists():
        shutil.rmtree(TMP)
    TMP.mkdir(parents=True)
    labels = np.load(ROOT / "outputs" / "labels.npz")
    out = {"settings": {"blocks": list(BLOCKS), "splits": list(SPLITS), "held_out": N_HELD_OUT, "alphas": list(ALPHAS),
                        "inner validation crystals": INNER, "max exhaustive": MAX_EXHAUSTIVE, "max forward": MAX_FORWARD},
           "patch": {}}
    saved = ANALYSIS / "metrics_blocks.json"
    previous = json.loads(saved.read_text()) if saved.exists() else {}
    if previous.get("settings") == out["settings"] and "frame" in previous:
        out["frame"] = previous["frame"]                          # the frame-level search is reused when settings match
        log("frame level: reused from the saved results")
    else:
        frame_level(labels, out)
        saved.write_text(json.dumps(out, indent=1))
    patch_level(labels, out)
    (ANALYSIS / "metrics_blocks.json").write_text(json.dumps(out, indent=1))
    shutil.rmtree(TMP)
    log("saved metrics_blocks.json")

    p = out["patch"]
    singles = [name_of((b,)) for b in BLOCKS]
    print("\npatch level, single blocks (held-out R2, mean of three splits)")
    print(f"{'block':>6s} " + " ".join(f"{g:>15s}" for g in list(GROUPS) + ["overall"]) + "   offset row  offset col   n strong  thickness")
    for s in singles:
        e = p["combinations"][s]
        print(f"{s:>6s} " + " ".join(f"{e['groups'][g]:15.3f}" for g in list(GROUPS) + ["overall"])
              + f"   {e['r2']['offset row']:10.3f}  {e['r2']['offset col']:10.3f} {e['r2']['n strong']:10.3f} {e['r2']['thickness']:10.3f}")
    pos = p["position only"]
    print(f"{'pos.':>6s} " + " ".join(f"{pos['groups'][g]:15.3f}" for g in list(GROUPS) + ["overall"]))
    for g in list(GROUPS) + ["overall"]:
        ranked = sorted(p["combinations"].items(), key=lambda kv: -kv[1]["groups"][g])[:6]
        print(f"\nbest combinations for {g}: " + ", ".join(f"{k} ({v['groups'][g]:.3f})" for k, v in ranked))
    f = out["frame"]
    for metric in ("pixel neighbours kept", "same crystal, other angle", "thickness", "scattered fraction"):
        ranked = sorted(f["combinations"].items(), key=lambda kv: -kv[1][metric])[:5]
        print(f"\nframe level, best for {metric}: " + ", ".join(f"{k} ({v[metric]:.3f})" for k, v in ranked))


if __name__ == "__main__":
    main()
