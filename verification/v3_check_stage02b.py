"""Independent checker for V3 Stage 2B evidence (run as ``python -I``; never imports ``dinoexplora_pilot``).

It reads only the saved job folder, the verified Stage 1A, Stage 2A and V2 Stage 2 snapshots the plan pins, the raw
stack files of sampled views and the executed notebook. Metric and matcher implementations are those of the Stage 1A
and 2A checkers (``v3_check_stage01.py`` and ``v3_check_stage02.py`` beside this file, loaded by path). Token
validity, strata, the paired token statistics, the common translation support, maxima tracing, sub-patch offsets,
the log window and the model inputs of sampled views are reimplemented here from their definitions. It:

1. checks the job status, the production checks and fixtures, the step receipts (plan fingerprint and file digests),
   the pinned 1A, 2A and V2 snapshots and the V2 feature cache;
2. checks the views: the nominal clean and counted inputs equal the 2A input moments; on sampled frames, reading the
   raw stacks, every shifted, shuffled, physical clean and second-count input is rebuilt here (input moments);
3. the replay parity rows and the layer identities, the block-2 layer head against the V2 export, every layer head's
   clean AP against V2's ``control_metrics.csv``, and AP / IR-AP draws of the layer sources rebuilt on clean frames;
4. recall by evidence tag of the layer heads (own and wrong-frame) rebuilt with the dense operating-point matcher;
5. translations: candidates inside the shifted common support (rebuilt), maxima tracing rebuilt from the saved
   candidates, AP / IR-AP draws of the original's translations rebuilt, TP counts per frame;
6. features: every per-token statistic of the saved token panel (7 frames, 4 mrad, 260 A; three encoder blocks)
   recomputed in float64 from the raw grids; frame aggregates from the per-token rows with strata rebuilt from the
   references and Stage 2A tags; token statistics of the panel grids;
7. offsets: the original's 1A candidate offsets, eligible pixels and references counted here; boundary recall and
   TP distance rebuilt from the 2A categories and the 1A matches; the training top-16 from the saved counts;
8. preprocessing: the audit constants; window contrast of sampled references rebuilt from the raw stacks;
9. every summary table rebuilt from the saved draws or frame tables; the executed notebook and its 2B figures.

Writes ``<job>/independent_check/{checks.csv,summary.json}``; exit status 0 only if every check passed.

.. code-block:: python

    # python -I verification/v3_check_stage02b.py /abs/reports/v3/stage_02b/job_123 --notebook /abs/.../x.ipynb
"""

import argparse
import hashlib
import importlib.util
import io
import json
import math
import multiprocessing
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import ModuleType
from typing import Any

import h5py
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


def _sibling(name: str) -> ModuleType:
    """A checker module next to this file, loaded by path (its independent implementations)."""
    path = Path(__file__).resolve().with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


c2 = _sibling("v3_check_stage02")
c1 = c2.c1
CONDITIONS, PRIMARY, WEIGHTS = c1.CONDITIONS, c1.PRIMARY, c1.WEIGHTS
PHYSICAL = ("defocus_p_B", "defocus_m_C", "astig_D", "alpha105_E")
PATCH, GRID, N_TOK = 16, 16, 256
STRATA = ("all", "evidence", "reference", "background")
PAIR_STATS = ("s_match", "s_donor", "s_cellmax", "s_shuffle", "s_blank", "s_mean", "top1", "xfam", "margin_pos",
              "content_margin")
SIMILARITIES = ("s_match", "s_donor", "s_cellmax", "s_shuffle", "s_blank", "s_mean", "content_margin")
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
OFFSET, CEILING = 7.55e-5, 2.02
SIGN_SEED, INPUT_TOL = 20261215, 0.1
SHUFFLE_KEY = "qa-block-shuffle"
TOL_PX, THRESHOLD, NMS_PX = c2.TOL_PX, c2.THRESHOLD, c2.NMS_PX
N_DRAWS, CHECK_ROWS = c2.N_DRAWS, c2.CHECK_ROWS
TRANSLATION_METRICS = ("ap_px2", "irap_px2", "recall_op_px2", "wrecall_op_px2", "precision_op_px2",
                       "fp_per_frame_op_px2", "candidates_per_frame")
MARGIN_METRICS = ("ap_px2", "irap_px2", "wrecall_op_px2", "attainable_wrecall_px2")
CONTRAST_STATS = ("s_match", "s_donor", "s_mean", "s_blank", "top1", "xfam", "margin_pos", "content_margin")
ARMS = {"physical": ("early_physical_s0_u500", "early_physical_s1_u500"),
        "poisson_only": ("early_poisson_only_s0_u500", "early_poisson_only_s1_u500")}
FIGURES = ("2b_layer_margins", "2b_layer_recall_by_tag", "2b_translation_response", "2b_translation_delta",
           "2b_patch_offsets", "2b_boundary_recall", "2b_feature_retrieval", "2b_feature_margins", "2b_token_panel",
           "2b_preprocessing", "2b_window_contrast")
CTX: dict[str, Any] = {}


# ---------------------------------------------------------------------------------------------------------------------
# Independent definitions
# ---------------------------------------------------------------------------------------------------------------------


def token_valid(alpha_mrad: float) -> np.ndarray:
    """Tokens whose patch centre ``(16 i + 7.5, 16 j + 7.5)`` lies strictly outside A7's beam cut (edges pass)."""
    centre = PATCH * np.arange(GRID) + (PATCH - 1) / 2
    r, c = np.meshgrid(centre, centre, indexing="ij")
    return (np.hypot(r - 128.0, c - 128.0) > c2.beam_radius(alpha_mrad)).ravel()


def token_of(rc: np.ndarray) -> np.ndarray:
    """Token ``16 r + c`` holding each subpixel coordinate (``floor((u + 0.5) / 16)``, clipped)."""
    t = np.clip(np.floor((np.asarray(rc, np.float64).reshape(-1, 2) + 0.5) / PATCH).astype(np.int64), 0, GRID - 1)
    return t[:, 0] * GRID + t[:, 1]


def strata_codes(refs: np.ndarray, tag: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """0 background, 1 reference token, 2 token with an evidence-tagged reference, -1 invalid."""
    code = np.zeros(N_TOK, np.int64)
    t = token_of(refs)
    code[t] = 1
    code[t[np.asarray(tag) == 0]] = 2
    return np.where(valid, code, -1)


def padded(k: int, axis: int) -> np.ndarray:
    """Tokens of a view shifted by ``k`` px that hold a padded pixel."""
    out = np.zeros((GRID, GRID), bool)
    n = -(-int(k) // PATCH)
    if axis == 0:
        out[:n] = True
    else:
        out[:, :n] = True
    return out.ravel()


def corr_of(kind: str, k: int, axis: int, perm: np.ndarray) -> np.ndarray:
    """Target token of each query token for a correspondence kind (-1: none)."""
    p = np.arange(N_TOK)
    if kind == "same":
        return p
    if kind == "permuted":
        return perm
    r, c = p // GRID, p % GRID
    r, c = (r + k // PATCH, c) if axis == 0 else (r, c + k // PATCH)
    return np.where((r < GRID) & (c < GRID), r * GRID + c, -1)


def shuffle_permutation(seed: int) -> np.ndarray:
    """V2's fixed block permutation (block j to position perm[j])."""
    return c2.keyed_rng(SHUFFLE_KEY, seed).permutation(N_TOK)


def cyclic_derangement(purpose: str) -> np.ndarray:
    """A random cyclic order of the 256 tokens, each sent to its successor."""
    order = c2.keyed_rng(purpose, 0).permutation(N_TOK)
    sigma = np.empty(N_TOK, np.int64)
    sigma[order] = np.roll(order, -1)
    return sigma


def move(a: np.ndarray, k: int, axis: int, fill: float) -> np.ndarray:
    """Content at index i moves to i + k along ``axis`` (last two dims), padded with ``fill``, never wrapped."""
    out = np.full_like(a, fill)
    if axis == 0:
        out[..., k:, :] = a[..., :a.shape[-2] - k, :]
    else:
        out[..., :, k:] = a[..., :, :a.shape[-1] - k]
    return out


def common_support(alpha: float, shifts: Sequence[tuple[int, int]]) -> np.ndarray:
    """Pixels p eligible with p + k e eligible for every registered shift."""
    e = c2.eligible(alpha)
    s = e.copy()
    for k, axis in shifts:
        moved = np.zeros_like(e)
        if axis == 0:
            moved[:-k] = e[k:]
        else:
            moved[:, :-k] = e[:, k:]
        s &= moved
    return s


def unit_columns(x: np.ndarray) -> np.ndarray:
    """``[C, 16, 16]`` tokens as unit ``[C, 256]`` columns in float64."""
    v = np.asarray(x, np.float64).reshape(x.shape[0], -1)
    return v / np.maximum(np.linalg.norm(v, axis=0, keepdims=True), 1e-12)


def window(plane: np.ndarray) -> np.ndarray:
    """``clip(log1p(I / o) / log1p(L / o), 0, 1)`` in float32 (the model's window)."""
    w = np.log1p(plane.astype(np.float32) / np.float32(OFFSET)) / np.float32(math.log1p(CEILING / OFFSET))
    return np.clip(w, 0.0, 1.0).astype(np.float32)


def model_input(plane: np.ndarray) -> np.ndarray:
    """``(3, 256, 256)`` normalized model input of a linear plane (float32)."""
    w = window(plane)
    return np.stack([(w - np.float32(m)) / np.float32(s) for m, s in zip(MEAN, STD, strict=True)])


def moments(x: np.ndarray) -> tuple[float, float]:
    """Float64 sum and the fixed random-sign sum of a model input."""
    v = np.asarray(x, np.float64).ravel()
    signs = np.random.default_rng(SIGN_SEED).choice(np.array([-1.0, 1.0]), v.size)
    return float(v.sum()), float(v @ signs)


def shuffle_input(x: np.ndarray, perm: np.ndarray) -> np.ndarray:
    """Move each 16 x 16 block j of ``(3, 256, 256)`` to block position perm[j]."""
    out = np.empty_like(x)
    for j in range(N_TOK):
        r, c = divmod(j, GRID)
        rr, cc = divmod(int(perm[j]), GRID)
        out[:, rr * PATCH:(rr + 1) * PATCH, cc * PATCH:(cc + 1) * PATCH] = \
            x[:, r * PATCH:(r + 1) * PATCH, c * PATCH:(c + 1) * PATCH]
    return out


def read_plane(path: str, frame: Any) -> tuple[np.ndarray, float]:
    """The clean linear plane of one view (its depth) and the probe sum, from the raw stack."""
    with open(path, "rb") as handle:
        data = handle.read()
    if hashlib.sha256(data).hexdigest() != frame.file_sha256:
        raise ValueError(f"{path}: file digest differs")
    with h5py.File(io.BytesIO(data), "r") as f:
        plane = np.ascontiguousarray(f[frame.meas_key][()][:, :, int(frame.depth_index)].astype(np.float32))
        probe_sum = float(f[frame.probe_key][()].sum(dtype=np.float64))
    return plane, probe_sum


def aperture_window(w: np.ndarray, refs: np.ndarray, mask: np.ndarray, r_disk: float, v: Mapping[str, Any]
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Aperture mean, annulus median (eligible pixels; NaN below the minimum count) and clipped aperture pixels."""
    inner, outer = r_disk + v["annulus_gap_px"], r_disk + v["annulus_gap_px"] + v["annulus_width_px"]
    mean, bg, clipped = np.full(len(refs), np.nan), np.full(len(refs), np.nan), np.zeros(len(refs), np.int64)
    for k, (r, c) in enumerate(refs):
        r0, r1 = max(0, math.floor(r - outer) - 1), min(256, math.ceil(r + outer) + 2)
        c0, c1_ = max(0, math.floor(c - outer) - 1), min(256, math.ceil(c + outer) + 2)
        d = np.hypot((np.arange(r0, r1) - r)[:, None], np.arange(c0, c1_) - c)
        win = w[r0:r1, c0:c1_].astype(np.float64)
        ap = d <= v["aperture_px"]
        ring = mask[r0:r1, c0:c1_] & (d >= inner) & (d <= outer)
        if ap.any():
            mean[k] = win[ap].mean()
        clipped[k] = int((win[ap] >= 1.0 - 1e-6).sum())
        if ring.sum() >= v["min_annulus_pixels"]:
            bg[k] = float(np.median(win[ring]))
    return mean, bg, clipped


def candidates_by_frame(path: Path, n: int) -> list[np.ndarray]:
    """A saved ``frame_index`` / ``rank`` candidate table split per frame as float64 (row, col, score)."""
    t = pd.read_parquet(path).sort_values(["frame_index", "rank"], kind="stable")
    return c2.by_index(t, n, ("row", "col", "score"))


def primary(f: np.ndarray) -> np.ndarray:
    """The primary prefix (score >= threshold) of a candidate list."""
    return f[f[:, 2] >= THRESHOLD]


# ---------------------------------------------------------------------------------------------------------------------
# Workers (forked; read CTX)
# ---------------------------------------------------------------------------------------------------------------------


def draws_task(key: tuple[str, str]) -> dict[str, Any]:
    """AP and IR-AP of one saved scoring source on clean frames (all frames and 4 mrad) at the sampled rows."""
    label, kind = key
    job, f = CTX["job"], CTX["frames"]["clean"]
    n = len(f)
    refs, strength = CTX["refs"]["clean"], CTX["strength"]["clean"]
    if kind == "layer":
        source, block = label.split("__")[0], label.split("__")[1]
        path = job / "layers" / block / "clean.parquet"
        if source == "layer_mean":
            mm = pd.read_parquet(job / "layers" / block / "mean_map_candidates.parquet")
            lists = {k: g.sort_values("rank")[["row", "col", "score"]].to_numpy(np.float64)
                     for k, g in mm.groupby(["nominal_alpha_mrad", "depth_A", "alpha_eff_mrad"])}
            found = [lists[(int(a), int(d), float(e))] for a, d, e in
                     zip(f.nominal_alpha_mrad, f.depth_A, f.semiangle_effective_mrad, strict=True)]
        else:
            found = candidates_by_frame(path, n)
            if source == "layer_wrong":
                found = [found[j] for j in CTX["donor"]]
    else:
        model, shift = label.split("__")[1], label.split("__")[2]
        found = candidates_by_frame(job / "encoders" / model / "translation" / f"{shift}.parquet", n)
        k, axis = CTX["shift_of"][shift]
        vec = np.array([k, 0.0] if axis == 0 else [0.0, k])
        keep = CTX["keep"]
        refs = [r[kp] + vec for r, kp in zip(refs, keep, strict=True)]
        strength = [s[kp] for s, kp in zip(strength, keep, strict=True)]
    fam, angle = f.family_index.to_numpy(np.int64), f.nominal_alpha_mrad.to_numpy(np.int64)
    m = CTX["multiplicity"][CHECK_ROWS]
    worst = 0.0
    with np.load(job / "scoring" / f"{label}.npz") as saved:
        for a in ("all", "4"):
            idx = np.flatnonzero(np.ones(n, bool) if a == "all" else angle == int(a))
            got = c2.ap_irap([found[i] for i in idx], [refs[i] for i in idx], [strength[i] for i in idx], fam[idx], m)
            for metric, values in got.items():
                ref = saved[f"{a}|{metric}"][CHECK_ROWS]
                if not np.array_equal(np.isfinite(ref), np.isfinite(values)):
                    worst = math.inf
                both = np.isfinite(ref) & np.isfinite(values)
                if both.any():
                    worst = max(worst, float(np.max(np.abs(ref[both] - values[both]))))
    return {"label": label, "worst": worst}


def op_hits_task(key: tuple[str, str, str]) -> dict[str, Any]:
    """Operating-point matched references (dense matcher) of one layer partition, own or wrong-frame candidates."""
    block, cond, source = key
    n = len(CTX["frames"][cond])
    found = candidates_by_frame(CTX["job"] / "layers" / block / f"{cond}.parquet", n)
    if source == "wrong_frame":
        found = [found[j] for j in CTX["donor"]]
    hit = []
    for f, r in zip(found, CTX["refs"][cond], strict=True):
        h = np.zeros(len(r), bool)
        h[c1.dense_assignment(primary(f)[:, :2], r, TOL_PX)[2]] = True
        hit.append(h)
    return {"key": key, "hit": np.concatenate(hit)}


def tp_count_task(label: str) -> dict[str, Any]:
    """Per frame: operating-point TP count (dense matcher) and primary count of one original translation."""
    n = len(CTX["frames"]["clean"])
    found = candidates_by_frame(CTX["job"] / "encoders" / "original" / "translation" / f"{label}.parquet", n)
    k, axis = CTX["shift_of"][label]
    vec = np.array([k, 0.0] if axis == 0 else [0.0, k])
    tp, n_primary = np.zeros(n, np.int64), np.zeros(n, np.int64)
    for i, (f, r, kp) in enumerate(zip(found, CTX["refs"]["clean"], CTX["keep"], strict=True)):
        p = primary(f)
        tp[i] = c1.dense_assignment(p[:, :2], r[kp] + vec, TOL_PX)[0]
        n_primary[i] = len(p)
    return {"label": label, "tp": tp, "n_primary": n_primary}


def view_task(i: int) -> dict[str, Any]:
    """Rebuild every 2B input view of one sampled frame from the raw stacks and compare the input moments."""
    st = CTX["settings"]
    inputs, views = CTX["inputs"], CTX["views"]
    out: dict[str, Any] = {"frame_index": i, "bad": []}
    row = inputs["clean"].iloc[i]
    plane, probe_sum = read_plane(row.path, row)
    x = model_input(plane)
    # Shifted inputs are padded with the model input of zero intensity, per channel.
    fills = np.array([(0.0 - m) / s for m, s in zip(MEAN, STD, strict=True)], np.float32)
    expected = {"nominal_clean": x}
    for k in st["translation"]["shifts_px"]:
        for name, axis in (("row", 0), ("col", 1)):
            expected[f"{name}_{k}"] = np.stack([move(x[c], int(k), axis, fills[c]) for c in range(3)])
    expected["shuffled"] = shuffle_input(x, CTX["perm"])
    purpose = st["features"]["second_count_purpose"]
    lid = CTX["frames"]["clean"].logical_id.iloc[i]
    expected["nominal_count_r2"] = model_input(c2.counted(plane, probe_sum, CTX["dose"],
                                                          c2.keyed_rng(purpose, CTX["seed"], "nominal_counted", lid)))
    for role in PHYSICAL:
        r = inputs[role].iloc[i]
        expected[f"{role}_clean"] = model_input(read_plane(r.path, r)[0])
    for name, value in expected.items():
        total, signed = moments(value)
        saved = views[(name, i)]
        if abs(total - saved[0]) > INPUT_TOL or abs(signed - saved[1]) > INPUT_TOL:
            out["bad"].append(name)
    out["n_views"] = len(expected)
    # Window contrast of this frame's references (clean and nominal counted) against reference_window.parquet.
    worst = 0.0
    for cond in CTX["settings"]["preprocessing"]["conditions"]:
        frame = CTX["frames"][cond].iloc[i]
        alpha = float(frame.semiangle_effective_mrad)
        image = plane if cond == "clean" else c2.counted(plane, probe_sum, CTX["dose"], c2.keyed_rng(
            c2.COUNT_PURPOSE, CTX["seed"], cond, frame.logical_id))
        w = window(image)
        refs = CTX["refs"][cond][i]
        mean, bg, clipped = aperture_window(w, refs, c2.eligible(alpha), c2.beam_radius(alpha) - 1.0,
                                            CTX["visibility"])
        saved = CTX["refw"][cond][i]
        for a, b in ((mean, saved.ap_mean_w.to_numpy()), (bg, saved.background_w.to_numpy()),
                     (mean - bg, saved.contrast_w.to_numpy())):
            if not np.array_equal(np.isfinite(a), np.isfinite(b)):
                worst = math.inf
            ok = np.isfinite(a) & np.isfinite(b)
            if ok.any():
                worst = max(worst, float(np.max(np.abs(a[ok] - b[ok]))))
        if not np.array_equal(clipped, saved.clipped_ap_pixels.to_numpy()):
            worst = math.inf
    out["window_worst"] = worst
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Feature panel recomputation
# ---------------------------------------------------------------------------------------------------------------------


def panel_stats(grids: Mapping[str, np.ndarray], spec: Mapping[str, Any], valid: Mapping[str, np.ndarray],
                cell_frames: np.ndarray, donor: np.ndarray, perm: np.ndarray, sigma: np.ndarray
                ) -> dict[str, np.ndarray]:
    """Per-token statistics of one pair on the 7 panel frames (float64), NaN where invalid; ``(7, 256)`` each."""
    q_all, t_all = grids[spec["query"]], grids[spec["target"]]
    corr = corr_of(spec["corr"], int(spec["k"]), int(spec["axis"]), perm)
    has, cidx = corr >= 0, np.where(corr >= 0, corr, 0)
    blank, mean = unit_columns(grids["blank"]), unit_columns(grids["mean"])
    position = {int(f): j for j, f in enumerate(cell_frames)}
    t_units = [unit_columns(t) for t in t_all]
    out = {k: np.full((len(cell_frames), N_TOK), np.nan) for k in (*PAIR_STATS, "valid")}
    for j, frame in enumerate(cell_frames):
        q = unit_columns(q_all[j])
        t = t_units[j]
        vq, vt = valid[spec["query"]][j], valid[spec["target"]][j]
        ok = vq & has & vt[cidx]
        tc = t[:, cidx]
        s_match = (q * tc).sum(0)
        s_donor = (q * t_units[position[int(donor[frame])]][:, cidx]).sum(0)
        others = [t_units[jj][:, cidx] for jj in range(len(cell_frames)) if jj != j]
        s_cell = np.max([(q * o).sum(0) for o in others], axis=0)
        s_shuffle = (q * t[:, sigma]).sum(0)
        s_blank = (q * blank).sum(0)
        s_mean = (q * mean).sum(0)
        sim = q.T @ t
        sim[:, ~vt] = -np.inf
        best = sim.argmax(axis=1)
        values = {"s_match": s_match, "s_donor": s_donor, "s_cellmax": s_cell, "s_shuffle": s_shuffle,
                  "s_blank": s_blank, "s_mean": s_mean, "top1": (best == cidx).astype(float),
                  "xfam": (s_match > s_cell).astype(float), "margin_pos": (s_match > s_donor).astype(float),
                  "content_margin": s_match - np.maximum(s_donor, s_mean)}
        # Near-ties within float32 rounding are reported, not failed.
        tie = {"top1": np.abs(sim.max(axis=1) - sim[np.arange(N_TOK), cidx]) <= 1e-9,
               "xfam": np.abs(s_match - s_cell) <= 1e-9, "margin_pos": np.abs(s_match - s_donor) <= 1e-9}
        for key, v in values.items():
            mask = ok & vt[sigma] if key == "s_shuffle" else ok
            out[key][j] = np.where(mask, v, np.nan)
        out["valid"][j] = ok
        for key, tmask in tie.items():
            out.setdefault(f"tie_{key}", np.zeros((len(cell_frames), N_TOK), bool))[j] = tmask & ok
    return out


def token_statistics(z: np.ndarray, valid: np.ndarray, z0: np.ndarray | None) -> dict[str, float]:
    """Effective rank, local variance, spatial nearest-neighbour share and Gram drift of one frame's valid tokens."""
    v = np.asarray(z, np.float64).reshape(z.shape[0], -1)[:, valid]
    x = v - v.mean(axis=1, keepdims=True)
    s = np.linalg.svd(x, compute_uv=False)
    s = s[s > 0]
    p = s / s.sum()
    u = unit_columns(z)[:, valid]
    g = u.T @ u
    sim = g.copy()
    np.fill_diagonal(sim, -np.inf)
    nn = sim.argmax(axis=1)
    pos = np.flatnonzero(valid)
    near = (np.abs(pos // GRID - pos[nn] // GRID) <= 1) & (np.abs(pos % GRID - pos[nn] % GRID) <= 1)
    out = {"effective_rank": float(np.exp(-(p * np.log(p)).sum())),
           "local_variance": float(1.0 - (u.mean(axis=1) ** 2).sum()), "nn_spatial": float(near.mean()),
           "gram_drift": math.nan}
    if z0 is not None:
        u0 = unit_columns(z0)[:, valid]
        g0 = u0.T @ u0
        out["gram_drift"] = float(np.linalg.norm(g - g0) / np.linalg.norm(g0))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Summary rebuild helpers
# ---------------------------------------------------------------------------------------------------------------------


def load_scoring(job: Path) -> dict[str, dict[str, np.ndarray]]:
    """Every saved scoring draw file as ``{label: {"angle|metric": draws}}``."""
    out = {}
    for path in sorted((job / "scoring").glob("*.npz")):
        with np.load(path) as d:
            out[path.stem] = {k: d[k] for k in d.files}
    return out


def composite(npz: Mapping[str, Mapping[str, np.ndarray]], label: str, cond: str, key: str) -> np.ndarray:
    """One draw vector; the physical composite weights the four optics inside every draw."""
    if cond == "physical_mean":
        return sum(w * npz[f"{label}__{c}"][key] for c, w in WEIGHTS.items())
    return npz[f"{label}__{cond}"][key]


def family_mean(values: np.ndarray, family: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Family-pooled mean of finite per-frame values for each multiplicity row."""
    ok = np.isfinite(values)
    return c1.ratio(np.bincount(family[ok], weights=values[ok], minlength=7),
                    np.bincount(family[ok], minlength=7).astype(np.float64), m)


def check_table(saved: pd.DataFrame, rebuilt: Callable[[Any], np.ndarray]) -> tuple[int, float]:
    """Rows whose (estimate, interval, defined draws, families > 0) differ from the rebuilt draws."""
    return c2.compare_rows(saved, lambda r: c2.summary_of(rebuilt(r)),
                           ("estimate", "low_95", "high_95", "defined_draws", "families_positive"))


# ---------------------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    """Run every check on one Stage 2B job folder."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("job", type=Path, help="absolute reports/v3/stage_02b/job_<id>")
    parser.add_argument("--notebook", type=Path, default=None, help="executed master notebook")
    parser.add_argument("--workers", type=int, default=8, help="forked worker processes")
    args = parser.parse_args(argv)
    started = time.time()
    job = args.job.resolve()
    out = job / "independent_check"
    out.mkdir(exist_ok=True)
    report = c1.Report()
    report.add("production package not imported", "dinoexplora_pilot" not in sys.modules, "absent", "absent"
               if "dinoexplora_pilot" not in sys.modules else "imported")

    plan = json.loads((job / "plan.json").read_text())
    st = plan["settings"]
    models, conditions, blocks = list(st["models"]), list(st["conditions"]), [int(b) for b in st["blocks"]]
    shifts = [(f"{n}_{k}", int(k), axis) for n, axis in (("row", 0), ("col", 1)) for k in
              st["translation"]["shifts_px"]]
    pairs = plan["pairs"]
    stage = json.loads((job / "stage.json").read_text())
    report.add("job engineering status", stage["engineering"] == "PASS", "PASS", stage["engineering"])
    prod = pd.read_csv(job / "checks.csv")
    report.add("production checks", bool((prod.status == "PASS").all()) and len(prod) == 8, "8/8 PASS",
               f"{int((prod.status == 'PASS').sum())}/{len(prod)}; failing {prod[prod.status != 'PASS'].id.tolist()}")
    fixtures = pd.read_csv(job / "fixtures.csv")
    n2b = int((fixtures.group == "stage02b").sum())
    report.add("production fixtures", bool((fixtures.status == "PASS").all()) and n2b >= 30,
               "all PASS (>= 30 Stage 2B)", f"{int((fixtures.status == 'PASS').sum())}/{len(fixtures)}; 2B {n2b}")

    def receipts() -> tuple[bool, str, str]:
        identity = c1.plan_identity(plan)
        steps = {p.stem: json.loads(p.read_text()) for p in sorted((job / "receipts").glob("*.json"))}
        need = {f"encoder_{m}" for m in models} | {"preprocessing", "layers", "offsets", "scoring"}
        bad = [s for s in need if s not in steps]
        n = 0
        for name, r in steps.items():
            if r["plan_sha256"] != identity:
                bad.append(f"{name}: plan")
            for rel, digest in r["files"].items():
                n += 1
                if c1.sha256(job / rel) != digest:
                    bad.append(rel)
        return not bad, "every step receipt on this plan; every listed digest matches", \
            f"{len(steps)} receipts, {n} files, problems {bad[:4]}"

    report.guard("step receipts", receipts)

    # Pinned inputs: the Stage 1A and 2A snapshots, the V2 Stage 2 snapshot and feature cache.
    a2 = Path(st["stage02a"]["snapshot"])
    plan_2a = json.loads((a2 / "plan.json").read_text())
    snap = Path(plan_2a["settings"]["base"]["snapshot"])
    lh = st["layer_heads"]
    v2 = Path(lh["snapshot"])

    def pins() -> tuple[bool, str, str]:
        bad = []
        for root, digest in ((a2, st["stage02a"]["sha256sums_sha256"]), (v2, lh["sha256sums_sha256"]),
                             (snap, plan_2a["settings"]["base"]["sha256sums_sha256"])):
            if c1.sha256(root / "SHA256SUMS") != digest:
                bad.append(f"{root.name} SHA256SUMS")
        sums2a, sumsv2, sums1a = c2.snapshot_sums(a2), c2.snapshot_sums(v2), c2.snapshot_sums(snap)
        for root, sums, rels in (
                (a2, sums2a, ["visibility.parquet", "failure_categories.parquet", "inputs.parquet", "plan.json"]),
                (v2, sumsv2, [*[h["path"] for h in lh["heads"]],
                              *[h["path"].replace(".pt", "_mean_map.npy") for h in lh["heads"]],
                              lh["control_metrics"], f"{lh['export_b02']}/candidates.parquet"]),
                (snap, sums1a, ["provenance.json", *[f"evidence/references/{c}.parquet" for c in conditions],
                                *[f"evidence/{m}/{c}/{n}.parquet" for m in models for c in conditions
                                  for n in ("candidates", "matches", "frames")]])):
            bad += [r for r in rels if r not in sums or c1.sha256(root / r) != sums[r]]
        meta = json.loads((Path(lh["feature_cache"]) / "meta.json").read_text())
        if meta["cache_key"] != lh["feature_cache_key"]:
            bad.append("feature cache key")
        return not bad, "1A, 2A and V2 snapshots and the V2 feature cache as pinned", f"problems {bad[:4]}"

    report.guard("pinned inputs", pins)
    prov_1a = json.loads((snap / "provenance.json").read_text())
    plan_1a = json.loads((snap / "plan.json").read_text())
    with np.load(Path(plan_1a["source"]["reports"]) / "family_weights.npz") as fw:
        weights = fw["weights"].astype(np.float64)
    m_all = np.vstack([weights, np.eye(7)])
    # The physical-role geometry is needed for the token-panel views even when the 2B scoring omits a role.
    frames = {c: pd.read_parquet(snap / "evidence" / "original" / c / "frames.parquet")
              for c in dict.fromkeys([*conditions, *PHYSICAL])}
    clean = frames["clean"]
    n = len(clean)
    der = pd.read_csv(Path(plan_2a["settings"]["v2_exports"]["template"]["snapshot"]) / "derangement.csv")
    donor_family = der[der.split == "validation"].set_index("family_id").donor_family_id.to_dict()
    cell = {(r.family_id, r.nominal_alpha_mrad, r.depth_A): i for i, r in enumerate(clean.itertuples())}
    donor = np.array([cell[(donor_family[r.family_id], r.nominal_alpha_mrad, r.depth_A)] for r in clean.itertuples()])
    c2.CTX["snap"] = snap
    ref_tables = {c: c2.references(c) for c in conditions}
    split = {c: np.searchsorted(t.frame_index.to_numpy(), np.arange(n + 1)) for c, t in ref_tables.items()}
    refs = {c: [t[["row", "col"]].to_numpy(np.float64)[s[i]:s[i + 1]] for i in range(n)]
            for (c, t), s in zip(ref_tables.items(), split.values(), strict=True)}
    strength = {c: [t.I_ref.to_numpy(np.float64)[s[i]:s[i + 1]] for i in range(n)]
                for (c, t), s in zip(ref_tables.items(), split.values(), strict=True)}
    vis = pd.read_parquet(a2 / "visibility.parquet", columns=["condition", "frame_index", "ordinal", "tag",
                                                              "patch_edge_px", "contrast_meas"])
    tags = {c: g.sort_values(["frame_index", "ordinal"]).tag.to_numpy(np.int64)
            for c, g in vis.groupby("condition", observed=True)}
    fam, angle = clean.family_index.to_numpy(np.int64), clean.nominal_alpha_mrad.to_numpy(np.int64)
    alphas = clean.semiangle_effective_mrad.to_numpy(np.float64)
    support_shifts = [(k, axis) for _, k, axis in shifts]
    supports = {a: common_support(a, support_shifts) for a in sorted(set(alphas.tolist()))}
    keep = [supports[alphas[i]][tuple(np.clip(np.rint(r).astype(np.int64), 0, 255).T)] for i, r in
            enumerate(refs["clean"])]
    inputs_2a = {c: g.sort_values("frame_index").reset_index(drop=True)
                 for c, g in pd.read_parquet(a2 / "inputs.parquet").groupby("condition", observed=True)}
    views = pd.read_parquet(job / "views.parquet")
    refw = pd.read_parquet(job / "reference_window.parquet")
    perm = shuffle_permutation(int(st["features"]["shuffle_seed"]))
    CTX.update({"job": job, "settings": st, "frames": frames, "donor": donor, "refs": refs, "strength": strength,
                "multiplicity": m_all, "keep": keep, "shift_of": {"base": (0, 0), **{s[0]: s[1:] for s in shifts}},
                "inputs": inputs_2a, "dose": float(prov_1a["dose"]), "seed": int(prov_1a["count_seed"]),
                "views": {(r.view, int(r.frame_index)): (r.sum, r.signed_sum) for r in views.itertuples()},
                "perm": perm, "visibility": plan_2a["settings"]["visibility"],
                "refw": {c: [g.iloc[split[c][i]:split[c][i + 1]] for i in range(n)]
                         for c, g in ((c, refw[refw.condition == c].reset_index(drop=True))
                                      for c in st["preprocessing"]["conditions"])}})

    # ----- Views -------------------------------------------------------------------------------------------------
    def nominal_views() -> tuple[bool, str, str]:
        worst = 0.0
        for view, cond in (("nominal_clean", "clean"), ("nominal_count_r1", "nominal_counted")):
            g = inputs_2a[cond]
            for i in range(n):
                s, w = CTX["views"][(view, i)]
                worst = max(worst, abs(s - g.input_sum[i]), abs(w - g.input_wsum[i]))
        r1 = np.array([CTX["views"][("nominal_count_r1", i)][1] for i in range(n)])
        r2 = np.array([CTX["views"][("nominal_count_r2", i)][1] for i in range(n)])
        expected_views = 7 + len(shifts) + 1
        ok = worst <= 1e-9 and bool(np.all(np.abs(r1 - r2) > INPUT_TOL)) and views.view.nunique() == expected_views
        return ok, "nominal clean / counted moments equal the 2A inputs; every second count differs from the first", \
            f"max |diff| {worst:.1e}; {views.view.nunique()} views"

    report.guard("nominal views equal the 2A inputs", nominal_views)
    sampled = [int(i) for a in (1, 2, 4) for i in np.flatnonzero(angle == a)[[0, 87 % int((angle == a).sum())]]]
    context = multiprocessing.get_context("fork")
    hit_keys = [(f"b{b:02d}", c, s) for b in blocks for c in ("clean", "nominal_counted")
                for s in ("own", "wrong_frame")]
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as pool:

        def run(name: str, fn: Callable[[Any], Any], keys: Sequence[Any]) -> list[Any] | None:
            # A worker exception becomes a FAIL row; the dependent check then reports it as missing.
            try:
                return list(pool.map(fn, keys))
            except Exception as error:  # noqa: BLE001 - every failure is recorded, then the next check runs
                report.add(f"{name} (workers)", False, "no exception", f"{type(error).__name__}: {error}")
                return None

        view_rows = run("sampled views", view_task, sampled)
        layer_draws = run("layer draws", draws_task, [(f"{s}__b{b:02d}__clean", "layer") for b in blocks
                                                      for s in ("layer_head", "layer_wrong", "layer_mean")])
        shift_draws = run("translation draws", draws_task, [(f"shift__original__{lab}", "shift")
                                                            for lab in ["base", *[s[0] for s in shifts]]])
        hit_rows = run("layer recall by tag", op_hits_task, hit_keys)
        tp_rows = run("translation TP counts", tp_count_task, ["base", *[s[0] for s in shifts]])
    hits = {r["key"]: r["hit"] for r in hit_rows or []}
    tp_counts = {r["label"]: r for r in tp_rows or []}

    if view_rows is not None:
        bad_views = [(r["frame_index"], r["bad"]) for r in view_rows if r["bad"]]
        report.add("sampled views rebuilt from the raw stacks", not bad_views,
                   f"{len(sampled)} frames x every shifted, shuffled, physical clean and second-count view "
                   f"(|moment| <= {INPUT_TOL})", f"{sum(r['n_views'] for r in view_rows)} views; mismatches "
                   f"{bad_views[:3]}")
        worst_w = max(r["window_worst"] for r in view_rows)
        report.add("reference window contrast rebuilt", worst_w <= 1e-5,
                   "aperture mean, annulus median, contrast and clipped pixels of sampled frames (<= 1e-5)",
                   f"max |diff| {worst_w:.1e}")

    # ----- Replay and layer identities ----------------------------------------------------------------------------
    def replay() -> tuple[bool, str, str]:
        par = pd.read_csv(job / "replay_parity.csv")
        ok = len(par) == 2 * len(models) and bool((par.status == "PASS").all()) and bool((par.frames_equal == n).all())
        return ok, f"{2 * len(models)} partitions: H0 on the 4-block extraction reproduces 1A", \
            f"{int((par.status == 'PASS').sum())}/{len(par)}"

    report.guard("replay parity rows", replay)

    def layer_identity() -> tuple[bool, str, str]:
        t = pd.read_csv(job / "layer_identity.csv")
        # One row per block for the cache tokens, the mean map and AP, plus the single block-2 export row.
        expected = {"feature cache": len(blocks), "export": 1, "mean map": len(blocks), "control_metrics": len(blocks)}
        found = {k: int(t.check.str.contains(k, regex=False).sum()) for k in expected}
        observed = f"{int(t.ok.sum())}/{len(t)}; rows {found}; max token |diff| " \
                   f"{t[t.check.str.contains('cache')].value.max():.1e}"
        return bool(t.ok.all()) and len(t) == 3 * len(blocks) + 1 and found == expected, \
            "V2 cache tokens, mean maps and AP per block, block-2 export candidates (production rows)", observed

    report.guard("layer identities (production)", layer_identity)
    ids = clean.logical_id.astype(str).tolist()

    def layer_export() -> tuple[bool, str, str]:
        v2c = c2.per_frame(v2 / lh["export_b02"] / "candidates.parquet", ids, key="frame_id")
        mine = candidates_by_frame(job / "layers" / "b02" / "clean.parquet", n)
        ok = all(len(a) == len(b) and np.array_equal(a[:, :2], b[:, :2]) and np.array_equal(
            a[:, 2].astype(np.float32), b[:, 2].astype(np.float32)) for a, b in zip(v2c, mine, strict=True))
        return ok, "block-2 head clean candidates equal the V2 export (float32 scores)", \
            f"{sum(len(a) for a in mine):,} candidates"

    report.guard("layer block 2 versus the V2 export", layer_export)

    def layer_ap() -> tuple[bool, str, str]:
        cm = pd.read_csv(v2 / lh["control_metrics"])
        worst = 0.0
        for b in blocks:
            found = candidates_by_frame(job / "layers" / f"b{b:02d}" / "clean.parquet", n)
            got = c2.ap_irap(found, refs["clean"], strength["clean"], fam, np.ones((1, 7)))["ap_px2"][0]
            v2_ap = cm[(cm.split == "validation") & (cm.control == "head") & (cm.stratum == "all")
                       & (cm.model == f"pretrained/affine_b{b:02d}/e{int(lh['epochs']):03d}")].ap
            worst = max(worst, abs(got - float(v2_ap.iloc[0])))
        return worst <= 1e-6, "every layer head's clean AP (rebuilt) equals V2's control_metrics (<= 1e-6)", \
            f"max |diff| {worst:.1e}"

    report.guard("layer AP versus V2", layer_ap)
    worst_l = max((r["worst"] for r in layer_draws or []), default=math.inf)
    report.add("layer draws rebuilt (clean)", worst_l <= 1e-9, "AP / IR-AP of head, wrong frame and mean map at the "
               "sampled rows", f"{len(layer_draws)} sources; max |diff| {worst_l:.1e}")

    def tag_recall() -> tuple[bool, str, str]:
        tc = pd.read_csv(job / "scoring" / "tag_counts.csv", dtype={"angle": str})
        bad = 0
        for (blk, cond, source), hit in hits.items():
            label = f"{'layer_head' if source == 'own' else 'layer_wrong'}__{blk}__{cond}"
            g = tc[tc.label == label].set_index(["tag", "angle"])
            ref_frame = ref_tables[cond].frame_index.to_numpy()
            f_ref, a_ref, tag = fam[ref_frame], angle[ref_frame], tags[cond]
            for t_name, code in (("all", -1), ("evidence", 0), ("mixed", 1), ("low_evidence", 2)):
                for a in (1, 2, 4):
                    sel = (a_ref == a) & (np.ones(len(tag), bool) if code < 0 else tag == code)
                    r = g.loc[(t_name, str(a))]
                    if json.loads(r.refs) != np.bincount(f_ref[sel], minlength=7).tolist() or \
                            json.loads(r.hits) != np.bincount(f_ref[sel & hit], minlength=7).tolist():
                        bad += 1
        return bad == 0 and len(hits) == len(hit_keys), \
            "reference and hit counts by tag, angle and family (dense operating-point matcher)", \
            f"{len(hits)} partitions; {bad} rows differ"

    report.guard("layer recall by tag rebuilt", tag_recall)

    # ----- Translations --------------------------------------------------------------------------------------------
    def supports_ok() -> tuple[bool, str, str]:
        outside = 0
        for model in models:
            folder = job / "encoders" / model / "translation"
            for label, (k, axis) in CTX["shift_of"].items():
                t = pd.read_parquet(folder / f"{label}.parquet")
                for i, g in t.groupby("frame_index"):
                    s = supports[alphas[int(i)]]
                    if k:
                        s = move(s, k, axis, False)
                    outside += int((~s[g.row.to_numpy(), g.col.to_numpy()]).sum())
        return outside == 0, "every translation candidate inside the (shifted) common support", f"{outside} outside"

    report.guard("translation supports", supports_ok)

    def tracing() -> tuple[bool, str, str]:
        resp = pd.concat([pd.read_csv(job / "encoders" / m / "translation" / "response.csv") for m in models])
        bad, radius, first_k = 0, float(st["translation"]["follow_px"]), int(st["translation"]["first_k"])
        for model in models:
            folder = job / "encoders" / model / "translation"
            base = [primary(f)[:first_k, :2] for f in candidates_by_frame(folder / "base.parquet", n)]
            for label, k, axis in shifts:
                moved = [primary(f)[:, :2] for f in candidates_by_frame(folder / f"{label}.parquet", n)]
                r = resp[(resp.model == model) & (resp["shift"] == label)].set_index("frame_index")
                vec = np.array([k, 0.0] if axis == 0 else [0.0, k])
                for i in range(n):
                    b, s = base[i], moved[i]
                    if len(b) and len(s):
                        tree = cKDTree(s)
                        fol = tree.query(b + vec)[0] <= radius
                        sty = ~fol & (tree.query(b)[0] <= radius)
                        exp = (len(b), int(fol.sum()), int(sty.sum()), int((~fol & ~sty).sum()))
                    else:
                        exp = (len(b), 0, 0, len(b))
                    got = tuple(int(r.loc[i, c]) for c in ("traced", "follows", "stays", "other"))
                    bad += got != exp
        return bad == 0, "traced / follows / stays / other per frame rebuilt from the saved candidates", \
            f"{len(models) * len(shifts) * n} frame rows; {bad} differ"

    report.guard("translation tracing rebuilt", tracing)
    worst_s = max((r["worst"] for r in shift_draws or []), default=math.inf)
    report.add("translation draws rebuilt (original)", worst_s <= 1e-9, "AP / IR-AP on the common support, references "
               "moved with the content", f"{len(shift_draws)} sources; max |diff| {worst_s:.1e}")

    def tp_counts_ok() -> tuple[bool, str, str]:
        offs = pd.read_parquet(job / "scoring" / "shift_offsets.parquet")
        bad = 0
        for label, r in tp_counts.items():
            o = offs[offs.label == f"shift__original__{label}"].sort_values("frame_index")
            bad += int(np.sum(o.tp.to_numpy() != r["tp"])) + int(np.sum((o.tp + o.fp).to_numpy() != r["n_primary"]))
            bad += int(np.sum((o.tp_boundary > o.tp) | (o.fp_boundary > o.fp) | (o.tp_top16 > o.tp)))
        return bad == 0 and len(tp_counts) == 1 + len(shifts), \
            "per-frame TP (dense matcher) and primary counts of the original's translations", \
            f"{bad} frame rows differ"

    report.guard("translation TP counts", tp_counts_ok)

    # ----- Features ------------------------------------------------------------------------------------------------
    depth = int(st["features"]["panel_depth_A"])
    panel_angle = int(st["features"]["token_panel"]["angle"])
    cell_frames = np.flatnonzero((clean.depth_A.to_numpy() == depth) & (angle == panel_angle))
    sigma = cyclic_derangement(st["features"]["derangement_purpose"])
    valid_cell = {"nominal_clean": np.stack([token_valid(alphas[i]) for i in cell_frames])}
    valid_cell["nominal_count_r1"] = valid_cell["nominal_count_r2"] = valid_cell["nominal_clean"]
    for role in PHYSICAL:
        a_r = frames[role].semiangle_effective_mrad.to_numpy(np.float64)
        valid_cell[f"{role}_clean"] = np.stack([token_valid(a_r[i]) for i in cell_frames])
    for label, k, axis in shifts:
        valid_cell[label] = np.tile(~padded(k, axis), (len(cell_frames), 1))
    valid_cell["shuffled"] = np.ones((len(cell_frames), N_TOK), bool)

    def token_panel() -> tuple[bool, str, str]:
        worst, flips, ties, compared = 0.0, 0, 0, 0
        for model, block in st["features"]["token_panel"]["saved"]:
            with np.load(job / "encoders" / model / f"panel_grids_b{int(block):02d}.npz") as z:
                grids = {k: z[k] for k in z.files}
            if not np.array_equal(grids["frame_index"], cell_frames):
                return False, "panel frames", f"{grids['frame_index']} != {cell_frames}"
            pt = pd.read_parquet(job / "encoders" / model / "panel_tokens.parquet",
                                 filters=[("block", "=", int(block))])
            pt = pt[pt.frame_index.isin(cell_frames)]
            for spec in pairs:
                got = panel_stats(grids, spec, valid_cell, cell_frames, donor, perm, sigma)
                saved = pt[pt.pair.astype(str) == spec["pair"]].sort_values(["frame_index", "token"])
                for key in PAIR_STATS:
                    a = got[key].ravel()
                    b = saved[key].to_numpy(np.float64)
                    if not np.array_equal(np.isfinite(a), np.isfinite(b)):
                        worst = math.inf
                        continue
                    ok = np.isfinite(a)
                    if key in SIMILARITIES:
                        worst = max(worst, float(np.max(np.abs(a[ok] - b[ok]), initial=0.0)))
                    else:
                        diff = ok & (a != b)
                        tie = got[f"tie_{key}"].ravel()
                        flips += int((diff & ~tie).sum())
                        ties += int((diff & tie).sum())
                    compared += int(ok.sum())
                if not np.array_equal(got["valid"].ravel() > 0, saved.valid.to_numpy(bool)):
                    worst = math.inf
        expected = ("every per-token statistic of the panel recomputed in float64 (similarities <= 1e-6, float32 "
                    "storage; flags differ only at near-ties)")
        return worst <= 1e-6 and flips == 0, expected, \
            f"{compared:,} values; max |diff| {worst:.1e}; {flips} flag flips, {ties} near-tie flips"

    report.guard("token panel recomputed", token_panel)
    panel_frames = np.flatnonzero(clean.depth_A.to_numpy() == depth)
    strata = {i: strata_codes(refs["clean"][i], tags["clean"][split["clean"][i]:split["clean"][i + 1]],
                              token_valid(alphas[i])) for i in panel_frames}

    def aggregates() -> tuple[bool, str, str]:
        worst, rows = 0.0, 0
        for model in models:
            pt = pd.read_parquet(job / "encoders" / model / "panel_tokens.parquet")
            ff = pd.read_parquet(job / "encoders" / model / "feature_frames.parquet")
            ff = ff[ff.frame_index.isin(panel_frames)].set_index(["block", "pair", "frame_index", "stratum"])
            for (block, pair, i), g in pt.groupby(["block", "pair", "frame_index"], observed=True):
                g = g.sort_values("token")
                code = strata[int(i)]
                if not np.array_equal(code, g.stratum_code.to_numpy()):
                    return False, "strata", f"{model} b{block} {pair} frame {i}: strata differ"
                valid = g.valid.to_numpy(bool)
                for j, s in enumerate(STRATA):
                    sel = valid & ((code >= 0) if j == 0 else (code == {"evidence": 2, "reference": 1,
                                                                        "background": 0}[s]))
                    r = ff.loc[(block, str(pair), i, s)]
                    if int(r.n_tokens) != int(sel.sum()):
                        worst = math.inf
                    for key in PAIR_STATS:
                        v = g[key].to_numpy(np.float64)[sel]
                        v = v[np.isfinite(v)]
                        exp = v.mean() if len(v) else math.nan
                        if np.isnan(exp) != np.isnan(float(r[key])):
                            worst = math.inf
                        elif len(v):
                            worst = max(worst, abs(exp - float(r[key])))
                    rows += 1
        return worst <= 1e-6, "frame aggregates of the 21 panel frames from the per-token rows; strata rebuilt", \
            f"{rows} frame-stratum rows; max |diff| {worst:.1e}"

    report.guard("feature aggregates rebuilt", aggregates)

    def stats_panel() -> tuple[bool, str, str]:
        worst = 0.0
        ts = pd.concat([pd.read_parquet(job / "encoders" / m / "token_stats.parquet") for m in models])
        grids0 = {}
        for model, block in st["features"]["token_panel"]["saved"]:
            with np.load(job / "encoders" / model / f"panel_grids_b{int(block):02d}.npz") as z:
                grids0[(model, int(block))] = z["nominal_clean"]
        for (model, block), z in grids0.items():
            ref0 = grids0.get(("original", block)) if model != "original" else None
            for j, i in enumerate(cell_frames):
                got = token_statistics(z[j], token_valid(alphas[i]), None if ref0 is None else ref0[j])
                r = ts[(ts.encoder == model) & (ts.block == block) & (ts.frame_index == i)].iloc[0]
                for k, v in got.items():
                    if np.isnan(v) != np.isnan(r[k]):
                        worst = math.inf
                    elif not np.isnan(v):
                        worst = max(worst, abs(v - r[k]) / max(1.0, abs(v)))
        return worst <= 1e-6, "effective rank, local variance, spatial NN share, Gram drift of the panel grids", \
            f"max relative |diff| {worst:.1e}"

    report.guard("token statistics recomputed", stats_panel)

    # ----- Offsets -------------------------------------------------------------------------------------------------
    def offsets() -> tuple[bool, str, str]:
        po = pd.read_csv(job / "patch_offsets.csv", dtype={"angle": str})
        bad = 0
        for cond in ("clean", "nominal_counted"):
            f = frames[cond]
            ev = snap / "evidence" / "original" / cond
            t = pd.read_parquet(ev / "candidates.parquet", columns=["logical_id", "rank", "row", "col", "primary"])
            mt = pd.read_parquet(ev / "matches.parquet", columns=["protocol", "logical_id", "rank"])
            mt = mt[mt.protocol == "op_px2"]
            tp = pd.MultiIndex.from_frame(t[["logical_id", "rank"]].astype({"logical_id": str})).isin(
                pd.MultiIndex.from_frame(mt[["logical_id", "rank"]].astype({"logical_id": str})))
            off = (t.row.to_numpy() % PATCH) * PATCH + t.col.to_numpy() % PATCH
            first = t["rank"].to_numpy() < int(st["patch"]["first_k"])
            kinds = {"candidates": np.ones(len(t), bool), "primary": t.primary.to_numpy(bool),
                     f"first{st['patch']['first_k']}": first, "tp_op": tp, "fp_op": t.primary.to_numpy(bool) & ~tp}
            elig = np.zeros(N_TOK, np.int64)
            for a in f.semiangle_effective_mrad.to_numpy(np.float64):
                rc = np.argwhere(c2.eligible(a))
                elig += np.bincount((rc[:, 0] % PATCH) * PATCH + rc[:, 1] % PATCH, minlength=N_TOK)
            rr = np.clip(np.rint(ref_tables[cond][["row", "col"]].to_numpy()).astype(np.int64), 0, 255)
            expected = {("original", k): np.bincount(off[s], minlength=N_TOK) for k, s in kinds.items()}
            expected[("-", "eligible_pixels")] = elig
            expected[("-", "references")] = np.bincount((rr[:, 0] % PATCH) * PATCH + rr[:, 1] % PATCH,
                                                        minlength=N_TOK)
            for (model, kind), counts in expected.items():
                g = po[(po.model == model) & (po.condition == cond) & (po.angle == "all") & (po.kind == kind)]
                bad += int(not np.array_equal(g.sort_values("offset_id")["count"].to_numpy(), counts))
        for model in models:
            t = pd.read_csv(job / "encoders" / model / "train_offsets.csv")
            order = np.lexsort((t.offset_id.to_numpy(), -t["count"].to_numpy()))
            bad += int(set(t.offset_id.to_numpy()[order[:int(st["patch"]["top_k"])]].tolist())
                       != set(t.offset_id[t.top16].tolist()))
        expected = ("offset counts of the original's 1A candidates (5 kinds), eligible pixels, references; training "
                    "top-16 of every encoder")
        return bad == 0, expected, f"{bad} count vectors differ"

    report.guard("patch offsets rebuilt", offsets)

    def boundary() -> tuple[bool, str, str]:
        br = pd.read_csv(job / "boundary_recall.csv", dtype={"angle": str})
        cats = pd.read_parquet(a2 / "failure_categories.parquet", filters=[("condition", "=", "clean")])
        edges = [float(e) for e in st["patch"]["boundary_bins_px"]]
        v = vis[vis.condition == "clean"].sort_values(["frame_index", "ordinal"])
        edge = v.patch_edge_px.to_numpy(np.float64)
        ref_frame = ref_tables["clean"].frame_index.to_numpy()
        f_ref, a_ref = fam[ref_frame], angle[ref_frame]
        bad, worst = 0, 0.0
        for (model, source), g in cats.groupby(["model", "source"], observed=True):
            hit = g.sort_values(["frame_index", "ordinal"]).category.to_numpy() == 0
            for j in range(len(edges) - 1):
                in_bin = ((edge > edges[j]) | (j == 0)) & (edge <= edges[j + 1])
                for a in ("all", "1", "2", "4"):
                    sel = in_bin & (np.ones(len(edge), bool) if a == "all" else a_ref == int(a))
                    d = c1.ratio(np.bincount(f_ref[sel & hit], minlength=7).astype(float),
                                 np.bincount(f_ref[sel], minlength=7).astype(float), m_all)
                    label = f"({edges[j]:g}, {edges[j + 1]:g}]" if j else f"[{edges[0]:g}, {edges[1]:g}]"
                    r = br[(br.model == model) & (br.source == source) & (br.condition == "clean")
                           & (br.angle == a) & (br.boundary_bin == label)]
                    exp = c2.summary_of(d)
                    if len(r) != 1 or int(r.references.iloc[0]) != int(sel.sum()):
                        bad += 1
                        continue
                    for k in ("estimate", "low_95", "high_95"):
                        x, y = float(r[k].iloc[0]), exp[k]
                        if not (np.isnan(x) and np.isnan(y)):
                            worst = max(worst, abs(x - y))
        return bad == 0 and worst <= 1e-9, "clean recall by token-boundary distance from the 2A categories", \
            f"{bad} rows missing or miscounted; max |diff| {worst:.1e}"

    report.guard("boundary recall rebuilt", boundary)

    # ----- Preprocessing -------------------------------------------------------------------------------------------
    def audit() -> tuple[bool, str, str]:
        a = json.loads((job / "preprocessing_audit.json").read_text())
        ok = (a["patch_px"] == 16 and a["tokens"] == [16, 16] and abs(a["q_per_token_inv_A"] - 0.32) < 1e-12
              and a["chain"]["offset"] == OFFSET and a["chain"]["ceiling"] == CEILING
              and list(a["chain"]["mean"]) == list(MEAN) and list(a["chain"]["std"]) == list(STD)
              and a["channel_replication_max_abs_diff"] <= 1e-6)
        rows = sum(len(ref_tables[c]) for c in st["preprocessing"]["conditions"])
        ok &= len(refw) == rows
        return ok, "window constants, 16 px = 0.32 1/A tokens, three identical channels; one window row per reference", \
            f"{len(refw):,} reference rows; replication {a['channel_replication_max_abs_diff']:.1e}"

    report.guard("preprocessing audit", audit)

    # ----- Summary tables ------------------------------------------------------------------------------------------
    npz = load_scoring(job)
    comp = all(c in conditions for c in WEIGHTS)
    conds_c = [*conditions, *(["physical_mean"] if comp else [])]

    def layer_scores() -> tuple[bool, str, str]:
        saved = pd.read_csv(job / "layer_scores.csv", dtype={"angle": str})
        bad, worst = check_table(saved, lambda r: composite(npz, f"layer_{r.source}__b{int(r.block):02d}",
                                                            r.condition, f"{r.angle}|{r.metric}"))
        n_exp = 3 * len(blocks) * len(conds_c) * 4 * 9
        return bad == 0 and len(saved) == n_exp, f"{n_exp} rows rebuilt from the draws", \
            f"{len(saved)} rows; {bad} differ; max |diff| {worst:.1e}"

    report.guard("layer_scores.csv rebuilt", layer_scores)

    def layer_margins() -> tuple[bool, str, str]:
        saved = pd.read_csv(job / "layer_margins.csv", dtype={"angle": str})

        def margin(b: int, cond: str, key: str) -> np.ndarray:
            head = composite(npz, f"layer_head__b{b:02d}", cond, key)
            return head - np.maximum(composite(npz, f"layer_wrong__b{b:02d}", cond, key),
                                     composite(npz, f"layer_mean__b{b:02d}", cond, key))

        def rebuilt(r: Any) -> np.ndarray:
            b, key = int(r.block), f"{r.angle}|{r.metric}"
            if r.comparison == "content margin minus block 2's":
                return margin(b, r.condition, key) - margin(2, r.condition, key)
            if r.comparison == "head minus max(wrong_frame, mean_map)":
                return margin(b, r.condition, key)
            other = "layer_wrong" if r.comparison == "head minus wrong_frame" else "layer_mean"
            return composite(npz, f"layer_head__b{b:02d}", r.condition, key) - composite(
                npz, f"{other}__b{b:02d}", r.condition, key)

        bad, worst = check_table(saved, rebuilt)
        n_exp = (3 * len(blocks) + len(blocks) - 1) * len(conds_c) * 4 * len(MARGIN_METRICS)
        return bad == 0 and len(saved) == n_exp, f"{n_exp} rows rebuilt from the draws", \
            f"{len(saved)} rows; {bad} differ; max |diff| {worst:.1e}"

    report.guard("layer_margins.csv rebuilt", layer_margins)

    def translation_tables() -> tuple[bool, str, str]:
        sc = pd.read_csv(job / "translation_scores.csv", dtype={"angle": str})
        bad1, w1 = check_table(sc, lambda r: npz[f"shift__{r.model}__{r.shift}"][f"{r.angle}|{r.metric}"])
        tc = pd.read_csv(job / "translation_contrasts.csv", dtype={"angle": str})

        def delta(model: str, label: str, key: str) -> np.ndarray:
            return npz[f"shift__{model}__{label}"][key] - npz[f"shift__{model}__base"][key]

        def rebuilt(r: Any) -> np.ndarray:
            key = f"{r.angle}|{r.metric}"
            if r.contrast == "shift minus unshifted":
                return delta(r.subject, r.shift, key)
            arm = np.mean([delta(mm, r.shift, key) for mm in ARMS[r.subject]], axis=0)
            return arm if r.contrast == "shift effect, arm seed mean" else arm - delta("original", r.shift, key)

        bad2, w2 = check_table(tc, rebuilt)
        n1 = len(models) * (1 + len(shifts)) * 4 * len(TRANSLATION_METRICS)
        n2 = (len(models) + 4) * len(shifts) * 4 * len(TRANSLATION_METRICS)
        return bad1 == 0 and bad2 == 0 and len(sc) == n1 and len(tc) == n2, f"{n1} score and {n2} contrast rows", \
            f"{len(sc)} / {len(tc)} rows; {bad1 + bad2} differ; max |diff| {max(w1, w2):.1e}"

    report.guard("translation tables rebuilt", translation_tables)

    def response_table() -> tuple[bool, str, str]:
        tr = pd.read_csv(job / "translation_response.csv", dtype={"angle": str})
        resp = pd.concat([pd.read_csv(job / "encoders" / m / "translation" / "response.csv") for m in models])
        offs = pd.read_parquet(job / "scoring" / "shift_offsets.parquet")

        def rebuilt(r: Any) -> np.ndarray:
            sel = np.ones(n, bool) if r.angle == "all" else angle == int(r.angle)
            f = fam[sel]
            if r.quantity.startswith(("tp_", "fp_")):
                o = offs[offs.label == f"shift__{r.model}__{r.shift}"].sort_values("frame_index")
                kind, where = r.quantity.split("_on_")
                num = o[f"{kind}_{'boundary' if where == 'boundary' else 'top16'}"].to_numpy(float)[sel]
                den = o[kind].to_numpy(float)[sel]
            else:
                g = resp[(resp.model == r.model) & (resp["shift"] == r.shift)].sort_values("frame_index")
                if r.quantity.startswith("share_"):
                    num = g[r.quantity.removeprefix("share_")].to_numpy(float)[sel]
                    den = g.traced.to_numpy(float)[sel]
                else:
                    v = g[r.quantity.removeprefix("mean_")].to_numpy(float)[sel]
                    ok = np.isfinite(v)
                    num, den = np.where(ok, v, 0.0), ok.astype(float)
            return c1.ratio(np.bincount(f, weights=num, minlength=7), np.bincount(f, weights=den, minlength=7),
                            m_all)

        bad, worst = check_table(tr, rebuilt)
        n_exp = len(models) * 4 * (4 + len(shifts) * (4 + 5))
        return bad == 0 and len(tr) == n_exp, f"{n_exp} rows rebuilt from response.csv and shift_offsets.parquet", \
            f"{len(tr)} rows; {bad} differ; max |diff| {worst:.1e}"

    report.guard("translation_response.csv rebuilt", response_table)

    def feature_table() -> tuple[bool, str, str]:
        fd = pd.read_csv(job / "feature_diagnostics.csv", dtype={"angle": str})
        fc = pd.read_csv(job / "feature_contrasts.csv", dtype={"angle": str})
        frames_t = pd.concat([pd.read_parquet(job / "encoders" / m / "feature_frames.parquet") for m in models])
        groups = {(str(e), int(b), str(p), str(s)): g.sort_values("frame_index")
                  for (e, b, p, s), g in frames_t.groupby(["encoder", "block", "pair", "stratum"], observed=True)}
        rows_ok = all(len(g) == n for g in groups.values()) and \
            len(groups) == len(models) * len(blocks) * len(pairs) * len(STRATA)
        cache: dict[tuple[Any, ...], np.ndarray] = {}

        def draws(e: str, b: int, p: str, s: str, a: str, stat: str) -> np.ndarray:
            key = (e, b, p, s, a, stat)
            if key not in cache:
                v = groups[(e, b, p, s)][stat].to_numpy(np.float64)
                sel = np.ones(n, bool) if a == "all" else angle == int(a)
                cache[key] = family_mean(np.where(sel, v, np.nan), fam, m_all)
            return cache[key]

        bad1, w1 = check_table(fd, lambda r: draws(r.encoder, int(r.block), r.pair, r.stratum, r.angle, r.statistic))

        def contrast(r: Any) -> np.ndarray:
            arm = {k: np.mean([draws(x, int(r.block), r.pair, r.stratum, r.angle, r.statistic) for x in v], axis=0)
                   for k, v in ARMS.items()}
            if r.contrast == "physical minus poisson_only":
                return arm["physical"] - arm["poisson_only"]
            return arm[r.contrast.removesuffix(" minus original")] - draws(
                "original", int(r.block), r.pair, r.stratum, r.angle, r.statistic)

        bad2, w2 = check_table(fc, contrast)
        n1 = len(models) * len(blocks) * len(pairs) * len(STRATA) * 4 * (1 + len(PAIR_STATS))
        n2 = 3 * len(blocks) * len(pairs) * len(STRATA) * 4 * len(CONTRAST_STATS)
        return rows_ok and bad1 == 0 and bad2 == 0 and len(fd) == n1 and len(fc) == n2, \
            f"{n1} diagnostic and {n2} contrast rows rebuilt from the frame tables", \
            f"{len(fd)} / {len(fc)} rows; {bad1 + bad2} differ; max |diff| {max(w1, w2):.1e}"

    report.guard("feature tables rebuilt", feature_table)

    def stats_table() -> tuple[bool, str, str]:
        saved = pd.read_csv(job / "feature_stats.csv", dtype={"angle": str})
        ts = pd.concat([pd.read_parquet(job / "encoders" / m / "token_stats.parquet") for m in models])
        groups = {(str(e), int(b)): g.sort_values("frame_index") for (e, b), g in ts.groupby(["encoder", "block"])}

        def rebuilt(r: Any) -> np.ndarray:
            v = groups[(r.encoder, int(r.block))][r.statistic].to_numpy(np.float64)
            sel = np.ones(n, bool) if r.angle == "all" else angle == int(r.angle)
            return family_mean(np.where(sel, v, np.nan), fam, m_all)

        bad, worst = check_table(saved, rebuilt)
        n_exp = len(models) * len(blocks) * 4 * 4
        return bad == 0 and len(saved) == n_exp, f"{n_exp} rows rebuilt from token_stats.parquet", \
            f"{len(saved)} rows; {bad} differ; max |diff| {worst:.1e}"

    report.guard("feature_stats.csv rebuilt", stats_table)

    def identity_pair() -> tuple[bool, str, str]:
        worst = 0.0
        for m in models:
            ff = pd.read_parquet(job / "encoders" / m / "feature_frames.parquet",
                                 filters=[("stratum", "=", "all")])
            g = ff[ff.pair.astype(str) == "identity"]
            worst = max(worst, float(np.nanmax(np.abs(g.s_match.to_numpy(np.float64) - 1.0))))
        return worst <= 1e-6, "identity pair: s_match = 1 for every frame and block", f"max |s - 1| {worst:.1e}"

    report.guard("identity pair", identity_pair)
    if args.notebook is not None:
        report.guard("executed notebook", lambda: c1.notebook_check(args.notebook))
        text = args.notebook.read_text()
        report.add("notebook rendered from this job", str(job) in text, f"outputs name {job}",
                   "named" if str(job) in text else "not named")
        missing = [f for f in FIGURES if not (job / "figures" / f"{f}.png").exists()]
        report.add("Stage 2B figures exported", not missing, f"{len(FIGURES)} figures", f"missing {missing}")
    report.add("production package still not imported", "dinoexplora_pilot" not in sys.modules, "absent",
               "absent" if "dinoexplora_pilot" not in sys.modules else "imported")
    checks = pd.DataFrame(report.rows)
    checks.to_csv(out / "checks.csv", index=False)
    ok = bool((checks.status == "PASS").all())
    (out / "summary.json").write_text(json.dumps({
        "status": "PASS" if ok else "FAIL", "job": str(job), "checks": len(checks),
        "failed": checks[checks.status != "PASS"].check.tolist(), "seconds": round(time.time() - started, 1),
        "python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__}, indent=2) + "\n")
    print(f"independent check {'PASS' if ok else 'FAIL'} in {time.time() - started:.0f} s", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
