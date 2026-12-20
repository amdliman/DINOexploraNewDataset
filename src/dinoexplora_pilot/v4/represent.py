"""Question 1 measurements on frozen encoders: physical targets, fixed probe rows, all-block features and probes.

**Physical targets** follow the friend's ``10_physics.py`` (commit 0f8817b) with this dataset's own calibration:
the kinematic pattern is the probe-blurred ``|dataPots|^2`` with the zero order (r <= 2.5 px) removed, rescaled to the
measured scattered intensity; the direct beam is A7's disk (``direct_beam_radius_px`` = disk radius + 1 px);
scattered fraction = 1 - beam / total; kinematic agreement = correlation of measured and kinematic outside the beam;
kinematic intensity = ``log((k_p + eps) / level)`` and excess over kinematic = ``log((m_p + eps) / (k_p + eps))`` per
patch with ``level`` the mean measured intensity outside the beam and ``eps = 0.05 level``; disk coverage / overlap =
patch share inside >= 1 / >= 2 probe-sized disks around strong centers; disk multiplicity = mean disk count over all
centers. Brightness is the mean model input (log window) of the patch for the evaluated condition.

**Probe rows** (identical for every encoder):

- subset A (primary, conditional): patches holding exactly one of the frame's strongest ``ceil(10%)`` A7 centers
  (by potential-derived ``I_G``); weaker neighbors are retained. A center at ``(r, c)`` belongs to patch
  ``(floor(r / 16), floor(c / 16))`` (half-open pixel support); the offset ``r - 16 * patch_row`` is in [0, 16), and
  is measured from the patch origin so a valid center is never discarded. Targets: row and column offsets, ``log
  I_G``, A7 peak height ``z``, log integrated disk intensity and patch brightness.
- subset B: a keyed fixed sample of geometrically eligible patches per frame: center count, strong count, disk
  coverage, overlap and multiplicity, brightness, kinematic intensity, excess over kinematic.
- frames: thickness, scattered fraction, kinematic agreement (regression) and angle (classification).

**Probes**: ridge with intercept on channels standardized with fit-set statistics; the penalty is chosen by grouped
inner folds (the three fixed seven-family panels) from per-family sufficient statistics, then refitted on all 21
training families and scored on the development rows.

.. code-block:: python

    phys = frame_physics(meas, pots, probe, alpha_eff, peaks)
    rows = probe_rows(frames, refs, phys, cfg)
"""

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch

from dinoexplora_pilot.v4.common import require

PATCH = 16
FEATURE_SETS = ("pre", *[f"b{k}" for k in range(12)], "b234", "b234_11")
FRAME_SETS = ("cls", "mean11", "mean234", "pixels16")
A_TARGETS = ("off_row", "off_col", "log_IG", "a7_z", "log_disk_intensity", "brightness")
B_TARGETS = ("n_centres", "n_strong", "disk_coverage", "disk_overlap", "disk_multiplicity", "brightness",
             "kinematic_intensity", "excess_over_kinematic")
F_TARGETS = ("thickness", "scattered_fraction", "kinematic_agreement")


def patch_mean(a: np.ndarray) -> np.ndarray:
    """``(256, 256) -> (16, 16)`` patch means.

    .. code-block:: python

        patch_mean(np.ones((256, 256))).shape
    """
    return a.reshape(16, PATCH, 16, PATCH).mean((1, 3))


def _convolve(a: np.ndarray, kernel_fft: np.ndarray) -> np.ndarray:
    return np.real(np.fft.ifft2(np.fft.fft2(a) * kernel_fft))


def strong_mask(strength: np.ndarray, fraction: float) -> np.ndarray:
    """The strongest ``ceil(fraction n)`` references (ties: earlier A7 order).

    .. code-block:: python

        strong_mask(np.array([1.0, 5.0, 3.0]), 0.1)   # [False, True, False]
    """
    n = len(strength)
    order = np.lexsort((np.arange(n), -np.asarray(strength, np.float64)))
    out = np.zeros(n, bool)
    out[order[:math.ceil(fraction * n)]] = True
    return out


def frame_physics(meas: np.ndarray, pots: np.ndarray, probe: np.ndarray, alpha_eff: float, peaks: pd.DataFrame,
                  fraction: float, center: tuple[float, float] = (128.0, 128.0)) -> dict[str, Any]:
    """Per-patch and per-frame physical targets of one clean frame (module docstring).

    .. code-block:: python

        phys = frame_physics(meas, pots, probe, 2.0, ref.peaks, 0.10)
    """
    from dinoexplora_pilot.a7 import direct_beam_radius_px

    yy, xx = np.mgrid[:256, :256]
    rad = np.hypot(yy - center[0], xx - center[1])
    disk_radius = direct_beam_radius_px(alpha_eff) - 1.0
    beam = rad <= disk_radius + 1
    outside = ~beam
    probe_fft = np.fft.fft2(np.fft.ifftshift(probe / probe.sum()))
    disk = np.hypot(yy - 128, xx - 128) <= disk_radius
    disk_fft = np.fft.fft2(np.fft.ifftshift(disk.astype(np.float64)))
    m, p = meas.astype(np.float64), pots.astype(np.float64).copy()
    p[rad <= 2.5] = 0
    kin = np.maximum(_convolve(p ** 2, probe_fft), 0)
    scattered = m[outside].sum()
    kin_out = kin[outside].sum()
    kin = kin * (scattered / kin_out) if kin_out > 0 else kin
    level = m[outside].mean()
    eps = 0.05 * level
    mp, kp = patch_mean(m), patch_mean(kin)
    rr, cc = peaks.row.to_numpy(float), peaks.col.to_numpy(float)
    strong = strong_mask(peaks.I_G.to_numpy(float), fraction)
    pr, pc = np.rint(rr).astype(np.int64).clip(0, 255), np.rint(cc).astype(np.int64).clip(0, 255)
    imp_all, imp_strong = np.zeros((256, 256)), np.zeros((256, 256))
    np.add.at(imp_all, (pr, pc), 1)
    np.add.at(imp_strong, (pr[strong], pc[strong]), 1)
    cover = np.rint(_convolve(imp_strong, disk_fft))
    k_corr = np.corrcoef(m[outside], kin[outside])[0, 1] if kin[outside].std() > 0 else np.nan
    # Integrated measured intensity inside the probe-sized disk of each reference.
    integrated = np.array([m[(yy - r) ** 2 + (xx - c) ** 2 <= disk_radius ** 2].sum() for r, c in zip(rr, cc,
                                                                                                         strict=True)])
    flat_all = (np.floor(rr / PATCH).astype(int).clip(0, 15) * 16 + np.floor(cc / PATCH).astype(int).clip(0, 15))
    return {"scattered_fraction": float(1 - m[beam].sum() / m.sum()), "kinematic_agreement": float(k_corr),
            "kinematic_intensity": np.log((kp + eps) / level).astype(np.float32),
            "excess_over_kinematic": np.log((mp + eps) / (kp + eps)).astype(np.float32),
            "disk_coverage": patch_mean((cover >= 1).astype(np.float64)).astype(np.float32),
            "disk_overlap": patch_mean((cover >= 2).astype(np.float64)).astype(np.float32),
            "disk_multiplicity": patch_mean(np.rint(_convolve(imp_all, disk_fft))).astype(np.float32),
            "n_centres": np.bincount(flat_all, minlength=256).reshape(16, 16).astype(np.float32),
            "n_strong": np.bincount(flat_all[strong], minlength=256).reshape(16, 16).astype(np.float32),
            "strong": strong, "integrated": integrated.astype(np.float64), "disk_radius_px": disk_radius}


def overlap_category(fraction: np.ndarray, edges: Sequence[float]) -> np.ndarray:
    """0 none (= 0), 1 low ((0, 25%]), 2 high (> 25%) from the patch share covered by >= 2 strong disks.

    .. code-block:: python

        overlap_category(np.array([0.0, 0.1, 0.5]), [0.0, 0.25])   # [0, 1, 2]
    """
    f = np.asarray(fraction, np.float64)
    return np.where(f <= edges[0], 0, np.where(f <= edges[1], 1, 2)).astype(np.int64)


def reference_overlap(peaks: pd.DataFrame, phys: Mapping[str, Any], edges: Sequence[float]) -> np.ndarray:
    """Overlap category of the patch holding each reference.

    .. code-block:: python

        reference_overlap(ref.peaks, phys, [0.0, 0.25])
    """
    pr = np.floor(peaks.row.to_numpy(float) / PATCH).astype(int).clip(0, 15)
    pc = np.floor(peaks.col.to_numpy(float) / PATCH).astype(int).clip(0, 15)
    return overlap_category(phys["disk_overlap"][pr, pc], edges)


def _keyed(name: str, key: str) -> np.random.Generator:
    return np.random.default_rng(int.from_bytes(hashlib.sha256(f"v4-rows:{name}:{key}".encode()).digest()[:16],
                                                "little"))


def probe_rows(frames: pd.DataFrame, refs: Mapping[str, Any], phys: Mapping[str, Mapping[str, Any]],
               cfg: Mapping[str, Any], per_frame_b: int = 24) -> dict[str, pd.DataFrame]:
    """Subset A and B row tables (frame, patch, targets, strata) for these frames, independent of any encoder.

    Brightness is filled per condition from the model input (:func:`add_brightness`).

    .. code-block:: python

        rows = probe_rows(pop.train, refs, phys, cfg)
    """
    from dinoexplora_pilot.v4.sampler import eligible_patches

    rep = cfg["representation"]
    a_rows, b_rows = [], []
    for i, fr in enumerate(frames.to_dict("records")):
        fid = fr["frame_id"]
        ref, ph = refs[fid], phys[fid]
        p = ref.peaks
        strong = ph["strong"]
        pr = np.floor(p.row.to_numpy(float) / PATCH).astype(int)
        pc = np.floor(p.col.to_numpy(float) / PATCH).astype(int)
        flat = pr * 16 + pc
        counts = np.bincount(flat[strong], minlength=256)
        common = {"frame": i, "frame_id": fid, "family_id": fr["family_id"], "alpha": int(fr["nominal_alpha_mrad"]),
                  "depth_A": int(fr["depth_A"]), "kinematic_agreement": ph["kinematic_agreement"]}
        for k in np.flatnonzero(strong):
            if counts[flat[k]] != 1:
                continue
            a_rows.append(common | {"patch": int(flat[k]), "off_row": float(p.row.iloc[k] - PATCH * pr[k]),
                                    "off_col": float(p.col.iloc[k] - PATCH * pc[k]),
                                    "log_IG": float(np.log(p.I_G.iloc[k])), "a7_z": float(p.z.iloc[k]),
                                    "log_disk_intensity": float(np.log(max(ph["integrated"][k], 1e-30))),
                                    "overlap": float(ph["disk_overlap"].ravel()[flat[k]])})
        eligible = np.flatnonzero(eligible_patches(float(fr["alpha_eff_mrad"])))
        pick = np.sort(_keyed("B", fid).choice(eligible, min(per_frame_b, len(eligible)), replace=False))
        for k in pick:
            b_rows.append(common | {"patch": int(k), **{t: float(ph[t].ravel()[k]) for t in B_TARGETS
                                                        if t != "brightness"},
                                    "overlap": float(ph["disk_overlap"].ravel()[k])})
    a, b = pd.DataFrame(a_rows), pd.DataFrame(b_rows)
    for t in (a, b):
        t["overlap_bin"] = overlap_category(t.overlap.to_numpy(), rep["overlap_edges"])
        t["depth_bin"] = np.digitize(t.depth_A, [lo for lo, _ in rep["depth_bins_A"]][1:])
    require(len(a) > 0 and len(b) > 0, "empty probe rows")
    require(((a.off_row >= 0) & (a.off_row < PATCH) & (a.off_col >= 0) & (a.off_col < PATCH)).all(),
            "a center offset lies outside its half-open patch")
    return {"A": a, "B": b}


def add_brightness(rows: pd.DataFrame, windows: np.ndarray) -> pd.Series:
    """Mean model input (log window) of each row's patch.

    .. code-block:: python

        rows["A"]["brightness"] = add_brightness(rows["A"], windows)
    """
    means = windows.reshape(len(windows), 16, PATCH, 16, PATCH).mean((2, 4)).reshape(len(windows), 256)
    return pd.Series(means[rows.frame.to_numpy(), rows.patch.to_numpy()], index=rows.index)


# ---------------------------------------------------------------------------------------------------------------------
# Features
# ---------------------------------------------------------------------------------------------------------------------


@torch.no_grad()
def block_outputs(encoder: torch.nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, list[torch.Tensor], torch.Tensor]:
    """Pre-transformer patch tokens ``(B, 256, D)``, normalized patch outputs of blocks 0-11 (registers and CLS
    dropped) and the final normalized CLS token.

    .. code-block:: python

        pre, blocks, cls = block_outputs(encoder, x)
    """
    tokens, rope_hw = encoder.prepare_tokens_with_masks(x, None)
    n_prefix = 1 + encoder.n_storage_tokens
    pre = tokens[:, n_prefix:]
    rope = encoder.rope_embed(H=rope_hw[0], W=rope_hw[1]) if encoder.rope_embed is not None else None
    outs = []
    for block in encoder.blocks:
        tokens = block(tokens, rope)
        outs.append(encoder.norm(tokens))
    return pre, [o[:, n_prefix:] for o in outs], outs[-1][:, 0]


@dataclass
class Extracted:
    """Features of one frame set under one condition for one encoder.

    ``rows[name][set]`` are float32 ``(n_rows, d)`` arrays; ``frames[set]`` per-frame descriptors; ``head_a`` /
    ``head_b`` the head inputs ``(N, 1152 | 384, 16, 16)`` (float16, on the extraction device) when requested.

    .. code-block:: python

        ex.rows["A"]["b234"].shape
    """

    rows: dict[str, dict[str, np.ndarray]]
    frames: dict[str, np.ndarray]
    head_a: torch.Tensor | None
    head_b: torch.Tensor | None


@torch.no_grad()
def extract(encoder: torch.nn.Module, windows: np.ndarray, rows: Mapping[str, pd.DataFrame], device: torch.device,
            batch: int, keep_head: bool, blocks_a: Sequence[int], block_b: int, tf32: bool) -> Extracted:
    """Run the frozen encoder over windows ``(N, 256, 256)`` and keep only the requested rows and maps.

    .. code-block:: python

        ex = extract(encoder, windows, rows, device, 64, True, (2, 3, 4), 11, True)
    """
    from dinoexplora_pilot.v4.sampler import normalize

    n = len(windows)
    want = {name: (t.frame.to_numpy(), t.patch.to_numpy()) for name, t in rows.items()}
    out_rows = {name: {s: [] for s in FEATURE_SETS} for name in rows}
    frames = {s: [] for s in FRAME_SETS}
    head_a = head_b = None
    if keep_head:
        head_a = torch.empty((n, 384 * len(blocks_a), 16, 16), dtype=torch.float16, device=device)
        head_b = torch.empty((n, 384, 16, 16), dtype=torch.float16, device=device)
    saved = torch.backends.cuda.matmul.fp32_precision
    torch.backends.cuda.matmul.fp32_precision = "tf32" if tf32 else "ieee"
    try:
        for begin in range(0, n, batch):
            end = min(n, begin + batch)
            x = normalize(torch.from_numpy(np.ascontiguousarray(windows[begin:end])).float().to(device))
            pre, blocks, cls = block_outputs(encoder, x)
            per_set = {"pre": pre, **{f"b{k}": blocks[k] for k in range(12)}}
            per_set["b234"] = torch.cat([blocks[k] for k in blocks_a], dim=-1)
            per_set["b234_11"] = torch.cat([per_set["b234"], blocks[block_b]], dim=-1)
            frames["cls"].append(cls.float().cpu().numpy())
            frames["mean11"].append(blocks[11].mean(1).float().cpu().numpy())
            frames["mean234"].append(per_set["b234"].mean(1).float().cpu().numpy())
            frames["pixels16"].append(windows[begin:end].reshape(end - begin, 16, PATCH, 16, PATCH).mean((2, 4))
                                      .reshape(end - begin, 256))
            for name, (fr, pa) in want.items():
                sel = (fr >= begin) & (fr < end)
                if not sel.any():
                    continue
                idx_f = torch.from_numpy(fr[sel] - begin).to(device)
                idx_p = torch.from_numpy(pa[sel]).to(device)
                for s in FEATURE_SETS:
                    out_rows[name][s].append(per_set[s][idx_f, idx_p].float().cpu().numpy())
            if keep_head:
                grid = lambda t: t.transpose(1, 2).reshape(t.shape[0], t.shape[2], 16, 16)
                head_a[begin:end] = grid(per_set["b234"]).half()
                head_b[begin:end] = grid(blocks[block_b]).half()
    finally:
        torch.backends.cuda.matmul.fp32_precision = saved
    rows_np = {name: {s: (np.concatenate(v) if v else np.zeros((0, 1), np.float32)) for s, v in sets.items()}
               for name, sets in out_rows.items()}
    return Extracted(rows_np, {s: np.concatenate(v) for s, v in frames.items()}, head_a, head_b)


def raw_pixels(rows: pd.DataFrame, windows: np.ndarray) -> np.ndarray:
    """The 16 x 16 input pixels of each row's patch (raw-pixel control).

    .. code-block:: python

        raw_pixels(rows["A"], windows).shape   # (n, 256)
    """
    w = windows.reshape(len(windows), 16, PATCH, 16, PATCH).transpose(0, 1, 3, 2, 4).reshape(len(windows), 256, 256)
    return w[rows.frame.to_numpy(), rows.patch.to_numpy()].astype(np.float32)


def position_onehot(rows: pd.DataFrame) -> np.ndarray:
    """Detector-position indicators: one-hot patch index (256).

    .. code-block:: python

        position_onehot(rows["A"]).sum(1)   # all ones
    """
    out = np.zeros((len(rows), 256), np.float32)
    out[np.arange(len(rows)), rows.patch.to_numpy()] = 1
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Ridge from per-family sufficient statistics
# ---------------------------------------------------------------------------------------------------------------------


@dataclass
class GroupStats:
    """Per-group sums ``n, Sx, Sxx, Sy, Sxy, Syy`` (float64) of features X and targets Y.

    .. code-block:: python

        stats = GroupStats.build(x, y, groups, device)
    """

    groups: list[str]
    n: torch.Tensor
    sx: torch.Tensor
    sxx: torch.Tensor
    sy: torch.Tensor
    sxy: torch.Tensor
    syy: torch.Tensor

    @classmethod
    def build(cls, x: np.ndarray, y: np.ndarray, groups: np.ndarray, device: torch.device) -> "GroupStats":
        """Accumulate per-group statistics on ``device`` in float64.

        .. code-block:: python

            GroupStats.build(x, y, fam, torch.device("cpu"))
        """
        names = sorted(set(groups.tolist()))
        xs, ys = torch.from_numpy(np.asarray(x, np.float64)).to(device), torch.from_numpy(
            np.asarray(y, np.float64).reshape(len(y), -1)).to(device)
        out = {k: [] for k in ("n", "sx", "sxx", "sy", "sxy", "syy")}
        for g in names:
            sel = torch.from_numpy(groups == g).to(device)
            xg, yg = xs[sel], ys[sel]
            out["n"].append(torch.tensor(float(len(xg)), dtype=torch.float64, device=device))
            out["sx"].append(xg.sum(0))
            out["sxx"].append(xg.T @ xg)
            out["sy"].append(yg.sum(0))
            out["sxy"].append(xg.T @ yg)
            out["syy"].append((yg ** 2).sum(0))
        return cls(names, *(torch.stack(v) for v in out.values()))

    def total(self, members: Sequence[str]) -> tuple[torch.Tensor, ...]:
        """Summed statistics of the listed groups.

        .. code-block:: python

            n, sx, sxx, sy, sxy, syy = stats.total(fit_families)
        """
        idx = torch.tensor([self.groups.index(g) for g in members], device=self.n.device)
        return tuple(t[idx].sum(0) for t in (self.n, self.sx, self.sxx, self.sy, self.sxy, self.syy))


def ridge_solutions(fit: tuple[torch.Tensor, ...], alphas: Sequence[float]) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Raw-space weights ``w (d, t)`` and intercepts ``b (t)`` of standardized ridge for every penalty.

    .. code-block:: python

        sols = ridge_solutions(stats.total(fams), [1.0, 10.0])
    """
    n, sx, sxx, sy, sxy, _ = fit
    mu, ybar = sx / n, sy / n
    var = torch.clamp(torch.diagonal(sxx) / n - mu ** 2, min=0)
    sd = torch.where(var > 1e-12, torch.sqrt(var), torch.ones_like(var))
    cov = (sxx - n * torch.outer(mu, mu)) / torch.outer(sd, sd)
    cxy = (sxy - n * torch.outer(mu, ybar)) / sd[:, None]
    lam, vec = torch.linalg.eigh(cov)
    proj = vec.T @ cxy
    out = []
    for a in alphas:
        beta = vec @ (proj / (lam.clamp(min=0) + float(a))[:, None])
        w = beta / sd[:, None]
        out.append((w, ybar - mu @ w))
    return out


def held_out_sse(stats: tuple[torch.Tensor, ...], w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Per-target SSE of the linear predictor ``x w + b`` on a held-out set, from its sufficient statistics.

    .. code-block:: python

        held_out_sse(stats.total(val_fams), w, b)
    """
    n, sx, sxx, sy, sxy, syy = stats
    return (syy - 2 * b * sy - 2 * (w * sxy).sum(0) + n * b ** 2 + 2 * b * (sx @ w)
            + ((sxx @ w) * w).sum(0))


def fit_ridge(x: np.ndarray, y: np.ndarray, families: np.ndarray, folds: Sequence[Sequence[str]],
              alphas: Sequence[float], device: torch.device,
              column_groups: Sequence[Sequence[int]] | None = None) -> dict[str, Any]:
    """Grouped inner-fold penalty choice, then refit on all families.

    One eigendecomposition per fold serves every target column; each column group (e.g. row and column offsets)
    shares the penalty with the lowest summed held-out SSE. Without groups each column chooses its own.

    .. code-block:: python

        model = fit_ridge(x, y, fam, panels, cfg["representation"]["ridge_alphas"], device, [[0, 1], [2]])
        pred = predict_ridge(model, x_test)
    """
    y = np.asarray(y, np.float64).reshape(len(y), -1)
    groups = [list(g) for g in (column_groups or [[j] for j in range(y.shape[1])])]
    require(sorted(j for g in groups for j in g) == list(range(y.shape[1])), "column groups must cover every target")
    stats = GroupStats.build(x, y, families, device)
    every = stats.groups
    sse = torch.zeros((len(alphas), y.shape[1]), dtype=torch.float64, device=device)
    for fold in folds:
        held = [g for g in fold if g in every]
        fit = [g for g in every if g not in set(held)]
        require(held and fit, "an inner fold is empty")
        for k, (w, b) in enumerate(ridge_solutions(stats.total(fit), alphas)):
            sse[k] += held_out_sse(stats.total(held), w, b)
    choice = [0] * y.shape[1]
    for g in groups:
        best = int(torch.argmin(sse[:, g].sum(1)))
        for j in g:
            choice[j] = best
    sols = ridge_solutions(stats.total(every), alphas)
    w = torch.stack([sols[c][0][:, t] for t, c in enumerate(choice)], dim=1)
    b = torch.stack([sols[c][1][t] for t, c in enumerate(choice)])
    return {"w": w.cpu().numpy(), "b": b.cpu().numpy(), "alpha": [float(alphas[c]) for c in choice],
            "inner_sse": sse.cpu().numpy(), "n_train": int(stats.n.sum())}


def predict_ridge(model: Mapping[str, Any], x: np.ndarray) -> np.ndarray:
    """``x w + b`` in float64.

    .. code-block:: python

        predict_ridge(model, x_test)
    """
    return np.asarray(x, np.float64) @ model["w"] + model["b"]


def regression_scores(y: np.ndarray, pred: np.ndarray, train_mean: np.ndarray) -> dict[str, float]:
    """R2 (about the test mean), MAE, RMSE and the training-mean baseline RMSE / R2 per target.

    .. code-block:: python

        regression_scores(y_test, pred, y_train.mean(0))
    """
    y, pred = np.asarray(y, np.float64).reshape(len(y), -1), np.asarray(pred, np.float64).reshape(len(y), -1)
    out = {}
    sse = ((y - pred) ** 2).sum(0)
    sst = ((y - y.mean(0)) ** 2).sum(0)
    base = ((y - train_mean) ** 2).sum(0)
    out["r2"] = (1 - sse / np.where(sst > 0, sst, np.nan)).tolist()
    out["r2_vs_train_mean"] = (1 - sse / np.where(base > 0, base, np.nan)).tolist()
    out["mae"] = np.abs(y - pred).mean(0).tolist()
    out["rmse"] = np.sqrt(sse / len(y)).tolist()
    out["baseline_rmse"] = np.sqrt(base / len(y)).tolist()
    return out


def knn_offsets(x_train: np.ndarray, y_train: np.ndarray, x_test: np.ndarray, k: int, device: torch.device
                ) -> np.ndarray:
    """Mean offset of the ``k`` nearest standardized training rows (chunked, no dense all-pairs matrix kept).

    .. code-block:: python

        pred = knn_offsets(xa, ya, xb, 15, device)
    """
    mu, sd = x_train.mean(0), x_train.std(0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    a = torch.from_numpy(((x_train - mu) / sd).astype(np.float32)).to(device)
    ya = torch.from_numpy(np.asarray(y_train, np.float64)).to(device)
    out = []
    for begin in range(0, len(x_test), 512):
        b = torch.from_numpy(((x_test[begin:begin + 512] - mu) / sd).astype(np.float32)).to(device)
        d = torch.cdist(b, a)
        idx = torch.topk(d, k, largest=False).indices
        out.append(ya[idx].mean(1).cpu().numpy())
    return np.concatenate(out)


def pca_clusters(x_train: np.ndarray, x_test: np.ndarray, clusters: int, seed: int, dims: int = 50
                 ) -> dict[str, np.ndarray]:
    """Standardize on training rows, PCA to ``dims``, k-means on training rows; test coordinates and clusters.

    .. code-block:: python

        view = pca_clusters(xa, xb, 12, 4102)
    """
    from sklearn.cluster import KMeans
    from sklearn.decomposition import PCA

    mu, sd = x_train.mean(0), x_train.std(0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    za, zb = (x_train - mu) / sd, (x_test - mu) / sd
    pca = PCA(n_components=min(dims, za.shape[1], len(za) - 1), random_state=seed).fit(za)
    pa, pb = pca.transform(za), pca.transform(zb)
    km = KMeans(n_clusters=clusters, n_init=3, random_state=seed).fit(pa)
    return {"test_xy": pb[:, :2].astype(np.float32), "test_cluster": km.predict(pb),
            "explained": pca.explained_variance_ratio_[:10]}


def eta_squared(values: np.ndarray, clusters: np.ndarray, k: int) -> float:
    """Share of a target's variance explained by cluster membership.

    .. code-block:: python

        eta_squared(y, labels, 12)
    """
    v = np.asarray(values, np.float64)
    total = ((v - v.mean()) ** 2).sum()
    if total <= 0:
        return float("nan")
    means = np.bincount(clusters, weights=v, minlength=k) / np.maximum(np.bincount(clusters, minlength=k), 1)
    return float(1 - ((v - means[clusters]) ** 2).sum() / total)
