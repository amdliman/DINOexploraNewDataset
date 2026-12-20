"""Step 15. Bragg centre position and intensity read-outs, scored separately for each condition.

    .venv/bin/python scripts/15_conditions.py

Step 14 scores each combination of blocks once, over all held-out patches. This step asks whether the ranking of
block combinations changes with the condition of the frame or the patch. It uses the same read-out as step 14
(ridge regression on standardized token features with an intercept, penalty chosen inside the fit crystals, the
same three crystal splits), on the same population as step 14's Bragg position score: patches that hold exactly
one strong centre (the strongest 10% of labelled centres of a frame).

Targets (three, per patch)
    offset row, offset col   where the strong centre sits inside its 16 x 16 patch (px)
    intensity                mean of the model input (log window) in the patch

Conditions (the held-out patches are split into bins; the fit is never split)
    convergence angle        1, 2, 4 mrad
    thickness                20-160, 180-340, 360-500 A
    kinematic agreement      per frame, thirds: correlation of the measured and the kinematic pattern outside the
                             direct beam. High = close to kinematic, low = dynamical.
    scattered fraction       per frame, thirds: share of the intensity outside the direct-beam disk
    excess over kinematic    per patch, thirds: log ratio of measured to kinematic intensity. This is the only
                             handle on double scattering here and it cannot be separated from thermal diffuse
                             scattering (see step 10).
    disk overlap             per patch: none, up to a quarter of the patch, more. Also within 4 mrad frames only,
                             because overlap hardly occurs at 1 mrad.

Scores per bin: R2 within the bin (against the bin's own mean), the centre error in pixels
(root mean square of the row and column errors together), and that error for a constant prediction.

Output: ``outputs/analysis/metrics_conditions.json``.
"""

import importlib.util
import json
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.linalg import solve

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "outputs" / "features"
ANALYSIS = ROOT / "outputs" / "analysis"

_spec = importlib.util.spec_from_file_location("blocks14", ROOT / "scripts" / "14_blocks.py")
B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(B)

BLOCKS, DIM, SPLITS, N_HELD_OUT, INNER, ALPHAS = B.BLOCKS, B.DIM, B.SPLITS, B.N_HELD_OUT, B.INNER, B.ALPHAS
TARGETS = ("offset row", "offset col", "intensity")
ALPHA_GROUPS = ((0, 1), (2,))          # the penalty is chosen for the two offsets together and for intensity alone
CANDIDATES = [(b,) for b in BLOCKS] + [(0, 1, 2), (2, 3), (2, 3, 4), (2, 3, 8), (3, 11), (2, 3, 11), (2, 3, 4, 11),
                                        (1, 2, 3, 4, 7, 10, 11), BLOCKS]
START = time.time()


def log(message: str) -> None:
    print(f"[{time.time() - START:5.0f} s] {message}", flush=True)


def fit_coef(fit: dict, cols: np.ndarray, alpha: float):
    """Ridge coefficients for standardized targets, as in step 14's ``fit_and_score``."""
    mean = fit["ysum"] / fit["n"]
    sd = np.sqrt(np.maximum(fit["yty"] / fit["n"] - mean ** 2, 1e-12))
    g = B.sub_gram(fit["g"], cols)
    rhs = (fit["xty"][cols] - np.outer(g[:, -1], mean)) / sd
    penalty = alpha * np.eye(len(cols))
    penalty[-1, -1] = 0.0
    return solve(g + penalty, rhs, assume_a="pos"), mean, sd


def main() -> None:
    labels = np.load(ROOT / "outputs" / "labels.npz")
    n = len(labels["frame_file"])
    n_spec = len(labels["specimens"])
    specimen = labels["frame_specimen"].astype(np.int64)
    y_all, off_all = B.targets_of_patches(labels)
    P = B.PHYSICAL
    keep = off_all[:, 0] >= 0
    y = np.column_stack([off_all[keep], y_all[keep, P.index("intensity")]])
    token_spec = np.repeat(specimen, 256)[keep]
    cond = {"angle": np.repeat(labels["frame_alpha_mrad"], 256)[keep],
            "thickness": np.repeat(labels["frame_thickness"], 256)[keep].astype(np.float64),
            "kinematic agreement": y_all[keep, P.index("kinematic agreement")],
            "scattered fraction": y_all[keep, P.index("scattered fraction")],
            "excess over kinematic": y_all[keep, P.index("excess over kinematic")],
            "disk overlap": y_all[keep, P.index("disk overlap")]}
    log(f"{keep.sum()} patches with exactly one strong centre, of {len(keep)}")

    # Standardized features of those patches (statistics over all tokens, as in step 14).
    tokens = [np.load(FEATURES / f"tokens_b{b:02d}.npy", mmap_mode="r") for b in BLOCKS]
    d = len(BLOCKS) * DIM

    def chunk(f0: int, f1: int) -> np.ndarray:
        return np.concatenate([t[f0:f1].astype(np.float32).reshape(-1, DIM) for t in tokens], 1)

    total, total_sq = np.zeros(d), np.zeros(d)
    raw = []
    for f0 in range(0, n, 25):
        x = chunk(f0, f0 + 25)
        x64 = x.astype(np.float64)
        total += x64.sum(0); total_sq += (x64 ** 2).sum(0)
        raw.append(x[keep[f0 * 256:(f0 + 25) * 256]])
    mean = total / (n * 256)
    std = np.sqrt(np.maximum(total_sq / (n * 256) - mean ** 2, 0)) + 1e-6
    x = (np.concatenate(raw) - mean.astype(np.float32)) / std.astype(np.float32)
    del raw
    log(f"features ready {x.shape}")

    # Sums of products per set of crystals, for every split.
    splits = []
    for seed in SPLITS:
        held = np.random.default_rng(seed).permutation(n_spec)[:N_HELD_OUT]
        fit = np.array([c for c in range(n_spec) if c not in set(held.tolist())])
        order = np.random.default_rng(1000 + seed).permutation(fit)
        role = np.full(n_spec, -1)
        role[held], role[order[INNER:]], role[order[:INNER]] = 0, 1, 2          # test, inner fit, inner validation
        splits.append((held, role))
    empty = lambda: {"g": np.zeros((d + 1, d + 1)), "xty": np.zeros((d + 1, len(TARGETS))), "yty": np.zeros(len(TARGETS)),
                     "ysum": np.zeros(len(TARGETS)), "n": 0.0}
    sums = [[empty() for _ in range(3)] for _ in SPLITS]
    for c in range(n_spec):
        rows = token_spec == c
        if not rows.any():
            continue
        xc = np.concatenate([x[rows].astype(np.float64), np.ones((rows.sum(), 1))], 1)
        g, xty, yc = xc.T @ xc, xc.T @ y[rows], y[rows]
        for s, (_, role) in enumerate(splits):
            t = sums[s][role[c]]
            t["g"] += g; t["xty"] += xty; t["yty"] += (yc ** 2).sum(0); t["ysum"] += yc.sum(0); t["n"] += len(yc)
    log("sums of products ready")

    # Bins of the held-out patches.
    third = lambda v: np.quantile(v, [1 / 3, 2 / 3])
    frame_ka = y_all[::256, P.index("kinematic agreement")]
    frame_sf = y_all[::256, P.index("scattered fraction")]
    ka_lo, ka_hi = third(frame_ka)
    sf_lo, sf_hi = third(frame_sf)
    ex_lo, ex_hi = third(cond["excess over kinematic"])
    a, th, ka, sf, ex, ov = (cond[k] for k in ("angle", "thickness", "kinematic agreement", "scattered fraction",
                                                "excess over kinematic", "disk overlap"))
    bins = {"all": np.ones(len(y), bool),
            "angle: 1 mrad": a == 1, "angle: 2 mrad": a == 2, "angle: 4 mrad": a == 4,
            "thickness: 20-160 A": th <= 160, "thickness: 180-340 A": (th > 160) & (th <= 340), "thickness: 360-500 A": th > 340,
            f"kinematic agreement: high (>= {ka_hi:.2f}, near kinematic)": ka >= ka_hi,
            f"kinematic agreement: middle ({ka_lo:.2f} to {ka_hi:.2f})": (ka >= ka_lo) & (ka < ka_hi),
            f"kinematic agreement: low (< {ka_lo:.2f}, dynamical)": ka < ka_lo,
            f"scattered fraction: low (< {sf_lo:.2f})": sf < sf_lo,
            f"scattered fraction: middle ({sf_lo:.2f} to {sf_hi:.2f})": (sf >= sf_lo) & (sf < sf_hi),
            f"scattered fraction: high (>= {sf_hi:.2f})": sf >= sf_hi,
            f"excess over kinematic: low (< {ex_lo:.2f}, below kinematic)": ex < ex_lo,
            f"excess over kinematic: middle ({ex_lo:.2f} to {ex_hi:.2f})": (ex >= ex_lo) & (ex < ex_hi),
            f"excess over kinematic: high (>= {ex_hi:.2f}, above kinematic)": ex >= ex_hi,
            "disk overlap: none": ov == 0, "disk overlap: up to 0.25": (ov > 0) & (ov <= 0.25), "disk overlap: above 0.25": ov > 0.25,
            "4 mrad, disk overlap: none": (a == 4) & (ov == 0), "4 mrad, disk overlap: up to 0.25": (a == 4) & (ov > 0) & (ov <= 0.25),
            "4 mrad, disk overlap: above 0.25": (a == 4) & (ov > 0.25)}

    names = [B.name_of(c) for c in CANDIDATES]
    per_split = {nm: {b: [] for b in bins} for nm in names}
    counts = {b: [] for b in bins}
    constant = {b: [] for b in bins}
    chosen = {nm: [] for nm in names}
    for s, (held, _) in enumerate(splits):
        test_s, fit_s, val_s = sums[s]
        both = B.merged(fit_s, val_s)
        test_rows = np.isin(token_spec, held)
        xt, yt = x[test_rows], y[test_rows]
        masks = {b: m[test_rows] for b, m in bins.items()}
        for b, m in masks.items():
            counts[b].append(int(m.sum()))
            constant[b].append(float(np.sqrt(yt[m][:, :2].var(0).sum())))
        for cand, nm in zip(CANDIDATES, names):
            cols = B.columns(cand)
            inner = np.array([B.fit_and_score(fit_s, val_s, cols, al) for al in ALPHAS])        # [alphas, targets]
            pred = np.empty_like(yt)
            picks = []
            for group in ALPHA_GROUPS:
                al = ALPHAS[int(np.argmax(inner[:, list(group)].mean(1)))]
                picks.append(al)
                coef, mu, sd = fit_coef(both, cols, al)
                p = xt[:, cols[:-1]].astype(np.float64) @ coef[:-1] + coef[-1]
                for j in group:
                    pred[:, j] = mu[j] + sd[j] * p[:, j]
            chosen[nm].append(picks)
            err = yt - pred
            for b, m in masks.items():
                e, t = err[m], yt[m]
                r2 = 1 - (e ** 2).sum(0) / ((t - t.mean(0)) ** 2).sum(0)
                per_split[nm][b].append({"r2 row": float(r2[0]), "r2 col": float(r2[1]), "r2 centre": float(r2[:2].mean()),
                                         "centre rmse px": float(np.sqrt((e[:, :2] ** 2).sum(1).mean())),
                                         "r2 intensity": float(r2[2]), "intensity rmse": float(np.sqrt((e[:, 2] ** 2).mean()))})
        log(f"split {SPLITS[s]} done")

    keys = ("r2 row", "r2 col", "r2 centre", "centre rmse px", "r2 intensity", "intensity rmse")
    table = {nm: {b: {k: float(np.mean([r[k] for r in rs])) for k in keys}
                  | {"r2 centre by split": [r["r2 centre"] for r in rs]} for b, rs in bs.items()}
             for nm, bs in per_split.items()}
    out = {"settings": {"population": "patches with exactly one strong centre", "targets": list(TARGETS), "splits": list(SPLITS),
                        "held_out": N_HELD_OUT, "alphas": list(ALPHAS), "inner validation crystals": INNER,
                        "candidates": names},
           "bins": {b: {"held-out patches by split": counts[b], "constant-prediction centre rmse px": float(np.mean(constant[b]))}
                    for b in bins},
           "penalties chosen (offsets, intensity) by split": chosen, "results": table}
    (ANALYSIS / "metrics_conditions.json").write_text(json.dumps(out, indent=1))
    log("saved metrics_conditions.json")

    # Check against step 14 (same population, splits and penalty rule for the offsets).
    saved = json.loads((ANALYSIS / "metrics_blocks.json").read_text())["patch"]["combinations"]
    worst = max(abs(table[nm]["all"][f"r2 {k}"] - saved[nm]["r2"][f"offset {k}"]) for nm in names if nm in saved for k in ("row", "col"))
    print(f"\nlargest difference from step 14 on the offsets, all held-out patches: {worst:.1e}")

    show = ["0", "2", "3", "4", "11", "0+1+2", "2+3+4", "2+3+11", B.name_of(BLOCKS)]
    short = {B.name_of(BLOCKS): "all 12"}
    for title, key, fmt in (("centre R2 (mean of row and column)", "r2 centre", "{:8.3f}"),
                            ("centre error, px (row and column together)", "centre rmse px", "{:8.2f}"),
                            ("intensity R2", "r2 intensity", "{:8.4f}")):
        print(f"\n{title}")
        print(f"{'condition':58s} {'n':>6s} " + " ".join(f"{short.get(s, s):>8s}" for s in show) + "   best of all candidates")
        for b in bins:
            vals = {nm: table[nm][b][key] for nm in names}
            best = min(vals, key=vals.get) if "rmse" in key else max(vals, key=vals.get)
            print(f"{b[:58]:58s} {int(np.mean(counts[b])):6d} " + " ".join(fmt.format(vals[s]) for s in show)
                  + f"   {short.get(best, best)} ({fmt.format(vals[best]).strip()})")
    print("\nconstant-prediction centre error, px: " + ", ".join(f"{b.split(' (')[0]} {v['constant-prediction centre rmse px']:.2f}"
                                                                 for b, v in out["bins"].items()))


if __name__ == "__main__":
    main()
