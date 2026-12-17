"""Independent checker for V3 Stage 2A evidence (run as ``python -I``; never imports ``dinoexplora_pilot``).

It reads only the saved job folder, the verified Stage 1A snapshot and V2 snapshots the plan pins, the raw stack files
of sampled views and the executed notebook. Metric and matcher implementations are those of the Stage 1A checker
(``v3_check_stage01.py`` beside this file, loaded by path). The decoder, the vacuum-probe template, the keyed count
realization, the Gaussian target and every visibility proxy are reimplemented here from their definitions. It:

1. checks the job status, the production checks and fixtures, the step receipts (plan fingerprint and file
   digests), the locked settings, the pinned Stage 1A and V2 snapshots, the family resamples, dose and count seed;
2. checks the replay: parity rows; every NMS-suppressed maximum (its suppressor ranks first and lies strictly
   within 3 px); the pre-NMS maxima of the 1A panel heatmaps, decoded here, equal the 1A candidates plus the
   suppressed maxima;
3. on sampled views (two per nominal angle and condition), reading the raw stacks: file, target and thickness
   identities, probe sum and centroid, the counted realization (own keyed generator), the template candidates and
   every visibility proxy and tag;
4. the error category and flags of every reference: every head with its own candidates; the original head with its
   wrong-frame donor (donors derived here from the frozen V2 derangement);
5. the NMS sweep on sampled frames (3 px reproduces the 1A candidates), the mean-map candidates, the rasterized
   oracle ceiling (clean, astig_D), the exact oracle, AP / IR-AP draws of the head, wrong-frame, mean-map and
   template sources on clean frames, the template misalignment deltas and the template's V2 parity;
6. ``control_scores.csv``, ``control_margins.csv`` and ``failure_summary.csv`` rebuilt from the saved draws and
   categories; the heads' draws against the Stage 1A draws;
7. the executed notebook (valid, executed, no errors, rendered from this job) and its Stage 2A figures.

Writes ``<job>/independent_check/{checks.csv,views.csv,summary.json}``; exit status 0 only if every check passed.

.. code-block:: python

    # python -I verification/v3_check_stage02.py /abs/reports/v3/stage_02/job_123 --notebook /abs/.../x.ipynb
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
import pyarrow.parquet as pq
from scipy.ndimage import label, maximum_filter
from scipy.spatial import cKDTree


def _stage01_checker() -> ModuleType:
    """The Stage 1A checker next to this file (its independent metric and matcher implementations)."""
    path = Path(__file__).resolve().with_name("v3_check_stage01.py")
    spec = importlib.util.spec_from_file_location("v3_check_stage01", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


c1 = _stage01_checker()
CONDITIONS, PRIMARY, WEIGHTS = c1.CONDITIONS, c1.PRIMARY, c1.WEIGHTS
CATEGORIES = ("matched", "competed", "below_threshold", "coordinate", "nms_suppressed", "no_max_low_evidence",
              "no_max_mixed", "no_max_visible")
SHAPE, CENTER, DQ = (256, 256), (128.0, 128.0), 0.02
WAVELENGTH_A = 12398.4193 / math.sqrt(300000.0 * (300000.0 + 2 * 510998.95))
KEY_PREFIX, COUNT_PURPOSE = "v2-patch-mask-v1", "physical-transfer-evaluation"
TOL_PX, THRESHOLD, NMS_PX = 2.0, 0.5, 3.0
N_DRAWS = 2000
CHECK_ROWS = np.r_[c1.SAMPLED_DRAWS, np.arange(2001, 2008)]
TO_1A = {"ap_px2": "ap_px2", "irap_px2": "irap_px2__frame_balanced__linear",
         "wrecall_op_px2": "wrecall_op_px2__frame_balanced__linear", "recall_op_px2": "recall_op_px2",
         "precision_op_px2": "precision_op_px2", "fp_per_frame_op_px2": "fp_per_frame_op_px2",
         "attainable_wrecall_px2": "final_recall_px2__frame_balanced__linear"}
LOCKED = {"visibility": {"aperture_px": 1.5, "annulus_gap_px": 1.0, "annulus_width_px": 2.0, "min_annulus_pixels": 3,
                         "snr_min": 5.0, "template_peak_px": 2.0, "template_peak_z_min": 3.0,
                         "template_z_window_px": 1},
          "categories": {"looser_tolerance_px": 3.0, "competing_reference_px": 4.0, "near_beam_px": 2.0,
                         "near_edge_px": 4.0, "patch_size_px": 16, "patch_boundary_px": 1.0},
          "angles": [1, 2, 4], "models": list(PRIMARY), "conditions": list(CONDITIONS)}
VIS_FLOAT = ("nn_px", "overlap_ratio", "r_disk_px", "I_meas", "background_meas", "contrast_meas", "snr_dose",
             "snr_realized", "template_z", "template_peak_px", "beam_px", "edge_px", "patch_edge_px")
FIGURES = ("2a_tags_clean", "2a_tags_nominal_counted", "2a_strength_vs_snr", "2a_categories_original",
           "2a_margins_original", "2a_decoder_clean", "2a_decoder_nominal_counted", "2a_recall_by_overlap_ratio",
           "2a_recall_by_nn_spacing_px", "2a_recall_by_template_z", "2a_fp_context_clean", "2a_nms_panel_clean",
           "2a_nms_panel_astig_D")
# Shared read-only context for the forked workers (set once in main before the pool starts).
CTX: dict[str, Any] = {}


# ---------------------------------------------------------------------------------------------------------------------
# Independent definitions: geometry, decoder, template, counting, target
# ---------------------------------------------------------------------------------------------------------------------


def beam_radius(alpha_mrad: float) -> float:
    """A7's direct-beam cut ``1 + alpha / (lambda dq)`` in pixels."""
    return float(alpha_mrad) * 1e-3 / WAVELENGTH_A / DQ + 1.0


def eligible(alpha_mrad: float) -> np.ndarray:
    """A7's geometric mask: at least 2 px from every edge and strictly outside the beam cut."""
    rows, cols = np.indices(SHAPE)
    edge = np.minimum.reduce([rows, cols, SHAPE[0] - 1 - rows, SHAPE[1] - 1 - cols])
    return (edge >= 2) & (np.hypot(rows - CENTER[0], cols - CENTER[1]) > beam_radius(alpha_mrad))


def maxima(heat: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Every eligible plateau maximum as ``(row, col, score)`` by descending score, then row, then column.

    A maximum is an 8-connected plateau strictly above every pixel around it (ineligible pixels count as -1); each
    plateau is represented by its first pixel in row-major order.
    """
    field = np.pad(np.where(mask, np.asarray(heat, np.float64), -1.0), 1, constant_values=-1.0)
    top = maximum_filter(field, size=3, mode="constant", cval=-np.inf)
    candidate = field >= top
    # A plateau that also holds an equal pixel with a higher neighbour is not a maximum.
    padded = np.pad(field, 1, constant_values=np.nan)
    padded_c = np.pad(candidate, 1, constant_values=False)
    h, w = field.shape
    bad = np.zeros_like(candidate)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr or dc:
                nb = padded[1 + dr:1 + dr + h, 1 + dc:1 + dc + w]
                bad |= candidate & (nb == field) & ~padded_c[1 + dr:1 + dr + h, 1 + dc:1 + dc + w]
    lab, _ = label(candidate, structure=np.ones((3, 3), bool))
    bad_labels = np.unique(lab[bad])
    keep = (candidate & ~np.isin(lab, bad_labels[bad_labels > 0]))[1:-1, 1:-1] & mask
    lab2, n = label(keep, structure=np.ones((3, 3), bool))
    if not n:
        return np.empty((0, 3))
    flat = np.flatnonzero(keep)
    _, first = np.unique(lab2.ravel()[flat], return_index=True)
    rows, cols = np.divmod(flat[first], SHAPE[1])
    scores = np.asarray(heat)[rows, cols].astype(np.float64)
    order = np.lexsort((cols, rows, -scores))
    return np.column_stack([rows[order], cols[order], scores[order]]).astype(np.float64)


def suppress(sites: np.ndarray, radius: float) -> np.ndarray:
    """Greedy suppression in the given order: a site is kept unless strictly within ``radius`` of a kept site."""
    reach = max(1, math.ceil(radius))
    oy, ox = np.mgrid[-reach:reach + 1, -reach:reach + 1]
    disk = np.hypot(oy, ox) < radius
    blocked = np.zeros((SHAPE[0] + 2 * reach, SHAPE[1] + 2 * reach), bool)
    kept = np.zeros(len(sites), bool)
    for i, (r, c) in enumerate(np.asarray(sites[:, :2], np.int64).tolist()):
        if not blocked[r + reach, c + reach]:
            kept[i] = True
            blocked[r:r + 2 * reach + 1, c:c + 2 * reach + 1] |= disk
    return kept


def decode(heat: np.ndarray, mask: np.ndarray, radius: float = NMS_PX) -> np.ndarray:
    """Post-NMS candidates at every score."""
    sites = maxima(heat, mask)
    return sites[suppress(sites, radius)]


def template(image: np.ndarray, probe: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """V2's hybrid correlation (magnitude power 0.85) with the centered vacuum probe, and its ``[0, 1]`` scores."""
    kernel = np.fft.ifftshift(probe.astype(np.float64) / probe.sum(dtype=np.float64))
    spectrum = np.fft.fft2(image.astype(np.float64)) * np.conj(np.fft.fft2(kernel))
    response = np.fft.ifft2(spectrum / np.maximum(np.abs(spectrum), np.finfo(np.float64).tiny) ** 0.15).real
    return response, 0.5 + np.arctan(response) / np.pi


def keyed_rng(purpose: str, seed: int, *key: Any) -> np.random.Generator:
    """V2's keyed generator: PCG64 from the first 16 bytes (little-endian) of the SHA-256 of the joined key."""
    text = ":".join([KEY_PREFIX, purpose, str(int(seed)), *map(str, key)])
    return np.random.default_rng(int.from_bytes(hashlib.sha256(text.encode()).digest()[:16], "little"))


def counted(plane: np.ndarray, probe_sum: float, dose: float, rng: np.random.Generator) -> np.ndarray:
    """One Poisson count of the clean plane at the dose, back on the linear scale (float32)."""
    scale = dose / probe_sum
    return (rng.poisson(scale * plane.astype(np.float64)) / scale).astype(np.float32)


def gaussian_target(refs: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Pointwise maximum of unit Gaussians (sigma 1 px, support 3 px) at pixel centers, zero off the mask."""
    target = np.zeros(SHAPE, np.float32)
    for r, c in refs:
        r0, r1 = max(0, math.ceil(r - 3.0)), min(SHAPE[0], math.floor(r + 3.0) + 1)
        c0, c1_ = max(0, math.ceil(c - 3.0)), min(SHAPE[1], math.floor(c + 3.0) + 1)
        d = np.hypot((np.arange(r0, r1) - r)[:, None], np.arange(c0, c1_) - c)
        v = np.where(d <= 3.0, np.exp(-0.5 * d * d), 0.0).astype(np.float32)
        target[r0:r1, c0:c1_] = np.maximum(target[r0:r1, c0:c1_], v)
    target[~mask] = 0
    return target


def nearest_distance(points: np.ndarray, queries: np.ndarray, k: int = 1) -> np.ndarray:
    """Distance from each query to its k-th nearest point (inf if there are fewer than k points)."""
    points = np.asarray(points, np.float64).reshape(-1, 2)
    queries = np.asarray(queries, np.float64).reshape(-1, 2)
    if len(points) < k or not len(queries):
        return np.full(len(queries), np.inf)
    d, _ = cKDTree(points).query(queries, k=k)
    return d if k == 1 else d[:, k - 1]


def measure(image: np.ndarray, clean: np.ndarray, probe: np.ndarray, dose: float, is_counted: bool,
            refs: np.ndarray, alpha: float, v: Mapping[str, Any]) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Every visibility proxy of one view's references and its template candidates (definitions of the prompt)."""
    mask = eligible(alpha)
    r_beam = beam_radius(alpha)
    r_disk = r_beam - 1.0
    response, heat = template(image, probe)
    found = decode(heat, mask)
    values = response[mask]
    median = np.median(values)
    mad = 1.4826 * np.median(np.abs(values - median))
    z = (response - median) / mad if mad > 0 else np.full(SHAPE, np.nan)
    scale = dose / probe.sum(dtype=np.float64)
    inner, outer = r_disk + v["annulus_gap_px"], r_disk + v["annulus_gap_px"] + v["annulus_width_px"]

    def disk_stats(img: np.ndarray) -> tuple[np.ndarray, ...]:
        n_ap, total, background = np.zeros(len(refs)), np.zeros(len(refs)), np.full(len(refs), np.nan)
        for k, (r, c) in enumerate(refs):
            r0, r1 = max(0, math.floor(r - outer) - 1), min(SHAPE[0], math.ceil(r + outer) + 2)
            c0, c1_ = max(0, math.floor(c - outer) - 1), min(SHAPE[1], math.ceil(c + outer) + 2)
            d = np.hypot((np.arange(r0, r1) - r)[:, None], np.arange(c0, c1_) - c)
            window = img[r0:r1, c0:c1_].astype(np.float64)
            ap = d <= v["aperture_px"]
            ring = mask[r0:r1, c0:c1_] & (d >= inner) & (d <= outer)
            n_ap[k], total[k] = ap.sum(), window[ap].sum()
            if ring.sum() >= v["min_annulus_pixels"]:
                background[k] = np.median(window[ring])
        return n_ap, total, background

    def snr(n_ap: np.ndarray, total: np.ndarray, background: np.ndarray) -> np.ndarray:
        signal = scale * (total - n_ap * background)
        return signal / np.sqrt(np.maximum(signal + scale * n_ap * background, 1.0))

    n_ap, total, background = disk_stats(image)
    mean = np.where(n_ap > 0, total / np.maximum(n_ap, 1), np.nan)
    snr_dose = snr(*disk_stats(clean)) if is_counted else snr(n_ap, total, background)
    pix = found[:, :2].astype(np.int64)
    significant = np.nan_to_num(z[pix[:, 0], pix[:, 1]], nan=-np.inf) >= v["template_peak_z_min"]
    peak = nearest_distance(found[significant, :2], refs)
    base = np.rint(refs).astype(np.int64)
    best = np.full(len(refs), -np.inf)
    w = int(v["template_z_window_px"])
    for dr in range(-w, w + 1):
        for dc in range(-w, w + 1):
            r, c = base[:, 0] + dr, base[:, 1] + dc
            ok = (r >= 0) & (r < SHAPE[0]) & (c >= 0) & (c < SHAPE[1])
            got = np.full(len(refs), -np.inf)
            got[ok] = np.nan_to_num(z[r[ok], c[ok]], nan=-np.inf)
            best = np.maximum(best, got)
    nn = nearest_distance(refs, refs, k=2)
    u = np.mod(refs + 0.5, 16.0)
    structural = peak <= v["template_peak_px"]
    photometric = np.nan_to_num(snr_dose, nan=-np.inf) >= v["snr_min"]
    cols = {"nn_px": nn, "overlap_ratio": nn / (2.0 * r_disk), "r_disk_px": np.full(len(refs), r_disk),
            "I_meas": mean, "background_meas": background, "contrast_meas": mean - background,
            "aperture_pixels": n_ap, "snr_dose": snr_dose,
            "snr_realized": snr(n_ap, total, background) if is_counted else np.full(len(refs), np.nan),
            "template_z": np.where(np.isfinite(best), best, np.nan), "template_peak_px": peak,
            "beam_px": np.hypot(refs[:, 0] - CENTER[0], refs[:, 1] - CENTER[1]) - r_beam,
            "edge_px": np.minimum.reduce([refs[:, 0], refs[:, 1], SHAPE[0] - 1 - refs[:, 0],
                                          SHAPE[1] - 1 - refs[:, 1]]),
            "patch_edge_px": np.minimum(u, 16.0 - u).min(axis=1),
            "tag": np.where(structural & photometric, 0, np.where(structural | photometric, 1, 2))}
    return cols, found


# ---------------------------------------------------------------------------------------------------------------------
# Saved-table readers (frame order of the Stage 1A original/clean frames)
# ---------------------------------------------------------------------------------------------------------------------


def per_frame(path: Path, ids: Sequence[str], columns: Sequence[str] = ("row", "col", "score"),
              key: str = "logical_id") -> list[np.ndarray]:
    """A candidate table split by frame (in ``ids`` order), each frame's rows in rank order, as float64."""
    t = pd.read_parquet(path, columns=[key, "rank", *columns])
    position = pd.Series(np.arange(len(ids)), index=list(ids))
    f = position.reindex(t[key].astype(str).to_numpy()).to_numpy()
    if np.isnan(f).any():
        raise ValueError(f"{path}: rows of a frame outside the plan")
    f = f.astype(np.int64)
    order = np.lexsort((t["rank"].to_numpy(), f))
    values = t[list(columns)].to_numpy(np.float64)[order]
    bounds = np.searchsorted(f[order], np.arange(len(ids) + 1))
    return [values[bounds[i]:bounds[i + 1]] for i in range(len(ids))]


def by_index(table: pd.DataFrame, n: int, columns: Sequence[str]) -> list[np.ndarray]:
    """Rows of a table with a sorted ``frame_index`` column split per frame."""
    fi = table.frame_index.to_numpy(np.int64)
    if np.any(np.diff(fi) < 0):
        raise ValueError("frame_index is not sorted")
    bounds = np.searchsorted(fi, np.arange(n + 1))
    values = table[list(columns)].to_numpy(np.float64)
    return [values[bounds[i]:bounds[i + 1]] for i in range(n)]


def references(cond: str) -> pd.DataFrame:
    """A condition's accepted references in frame then A7 order (checked)."""
    r = pd.read_parquet(CTX["snap"] / "evidence" / "references" / f"{cond}.parquet",
                        columns=["frame_index", "ordinal", "row", "col", "I_ref"])
    fi, od = r.frame_index.to_numpy(np.int64), r.ordinal.to_numpy(np.int64)
    starts = np.r_[0, np.flatnonzero(np.diff(fi)) + 1]
    expected = np.arange(len(r)) - np.repeat(starts, np.diff(np.r_[starts, len(r)]))
    if np.any(np.diff(fi) < 0) or not np.array_equal(od, expected):
        raise ValueError(f"{cond}: references are not in frame then ordinal order")
    return r


# ---------------------------------------------------------------------------------------------------------------------
# Workers (forked; read CTX)
# ---------------------------------------------------------------------------------------------------------------------


def view_task(key: tuple[str, int]) -> dict[str, Any]:
    """Raw identities, template candidates and visibility proxies of one sampled view against the saved tables."""
    cond, i = key
    row = CTX["inputs"][cond].iloc[i]
    frame = CTX["frames"][cond].iloc[i]
    with open(row.path, "rb") as handle:
        data = handle.read()
    out: dict[str, Any] = {"condition": cond, "frame_index": i, "logical_id": frame.logical_id,
                           "file_ok": hashlib.sha256(data).hexdigest() == frame.file_sha256}
    t, depth = int(frame.depth_index), int(frame.depth_A)
    with h5py.File(io.BytesIO(data), "r") as f:
        pots = f[frame.target_key][()]
        plane = np.ascontiguousarray(f[frame.meas_key][()][:, :, t].astype(np.float32))
        probe = f[frame.probe_key][()]
        thickness = int(np.asarray(f["thicknesses"][()]).ravel()[t])
    out["targets_ok"] = hashlib.sha256(np.ascontiguousarray(pots, dtype="<f4").tobytes()).hexdigest() \
        == frame.targets_sha256
    out["depth_ok"] = thickness == depth
    probe_sum = float(probe.sum(dtype=np.float64))
    out["probe_sum_ok"] = probe_sum == float(frame.probe_sum)
    rr, cc = np.indices(probe.shape)
    out["probe_offset_px"] = float(np.hypot((rr * probe).sum() / probe_sum - 128.0,
                                            (cc * probe).sum() / probe_sum - 128.0))
    is_counted = cond != "clean"
    image = counted(plane, probe_sum, CTX["dose"], keyed_rng(COUNT_PURPOSE, CTX["seed"], cond, frame.logical_id)) \
        if is_counted else plane
    refs = CTX["refs"][cond][i]
    cols, found = measure(image, plane, probe, CTX["dose"], is_counted, refs, float(frame.semiangle_effective_mrad),
                          CTX["settings"]["visibility"])
    saved_t = pq.read_table(CTX["job"] / "measurement" / f"template_{cond}.parquet",
                            filters=[("frame_index", "=", i)]).to_pandas().sort_values("rank")
    st = saved_t[["row", "col", "score"]].to_numpy(np.float64)
    out["template_ok"] = (len(st) == len(found) and np.array_equal(st[:, :2], found[:, :2])
                          and bool(np.all(np.abs(st[:, 2] - found[:, 2]) <= 1e-12)))
    vis = CTX["vis"][cond]
    v = vis[vis.frame_index == i].sort_values("ordinal")
    bad = []
    for k in VIS_FLOAT:
        a, b = v[k].to_numpy(np.float64), cols[k].astype(np.float32).astype(np.float64)
        if len(a) != len(b) or not np.all(np.isclose(a, b, rtol=1e-5, atol=1e-5, equal_nan=True)):
            bad.append(k)
    if not np.array_equal(v.aperture_pixels.to_numpy(), cols["aperture_pixels"].astype(np.int64)):
        bad.append("aperture_pixels")
    tag_diff = int(np.sum(v.tag.to_numpy() != cols["tag"])) if len(v) == len(cols["tag"]) else -1
    # A tag may differ only where a proxy sits on its gate within rounding.
    borderline = np.abs(cols["snr_dose"] - CTX["settings"]["visibility"]["snr_min"]) <= 1e-6 * 5.0
    out |= {"n_refs": len(refs), "n_template": len(found), "proxy_mismatch": ",".join(bad),
            "tag_mismatch": tag_diff, "tag_borderline": int(borderline.sum())}
    return out


def category_task(key: tuple[str, str, str]) -> dict[str, Any]:
    """Recompute every reference's category and flags for one (model, condition, source)."""
    model, cond, source = key
    s = CTX["settings"]["categories"]
    ids, n = CTX["ids"], len(CTX["ids"])
    ev = CTX["snap"] / "evidence" / model / cond
    found = per_frame(ev / "candidates.parquet", ids)
    sup = by_index(pd.read_parquet(CTX["job"] / "replay" / model / f"suppressed_{cond}.parquet"), n,
                   ("row", "col", "score"))
    refs = CTX["refs"][cond]
    vis = CTX["vis"][cond]
    saved = pq.read_table(CTX["job"] / "failure_categories.parquet",
                          filters=[("model", "=", model), ("source", "=", "own" if source == "own" else "wrong_frame"),
                                   ("condition", "=", cond)]).to_pandas().sort_values(["frame_index", "ordinal"])
    if len(saved) != len(vis):
        return {"model": model, "condition": cond, "source": source, "ok": False, "detail": "row count"}
    if source == "own":
        op = pd.read_parquet(ev / "matches.parquet", columns=["protocol", "logical_id", "ordinal"])
        op = op[op.protocol == "op_px2"]
        position = {f: j for j, f in enumerate(ids)}
        op_frame = op.logical_id.astype(str).map(position).to_numpy(np.int64)
    else:
        donor = CTX["donor"]
        found, sup = [found[j] for j in donor], [sup[j] for j in donor]
    tag, nn = vis.tag.to_numpy(), vis.nn_px.to_numpy(np.float64)
    beam, edge, patch = (vis[k].to_numpy(np.float64) for k in ("beam_px", "edge_px", "patch_edge_px"))
    category = np.where(tag == 0, 7, np.where(tag == 1, 6, 5)).astype(np.int64)
    offsets = np.r_[0, np.cumsum([len(r) for r in refs])]
    matched = np.zeros(len(vis), bool)
    if source == "own":
        matched[offsets[op_frame] + op.ordinal.to_numpy(np.int64)] = True
    cardinality_bad = 0
    for i in range(n):
        sl = slice(offsets[i], offsets[i + 1])
        r, f = refs[i], found[i]
        primary = f[f[:, 2] >= THRESHOLD]
        d_primary, d_any = nearest_distance(primary[:, :2], r), nearest_distance(f[:, :2], r)
        d_supp = nearest_distance(sup[i][:, :2], r)
        c = category[sl]
        c[d_supp <= TOL_PX] = 4
        c[d_any <= s["looser_tolerance_px"]] = 3
        c[d_any <= TOL_PX] = 2
        c[d_primary <= TOL_PX] = 1
        if source != "own":
            # Wrong-frame matches: the operating-point assignment is recomputed; its cardinality is checked per frame.
            count, _, _ = c1.dense_assignment(primary[:, :2], r, TOL_PX)
            saved_c = saved.category.to_numpy()[sl]
            cardinality_bad += int(np.sum(saved_c == 0) != count)
    category[matched] = 0
    flags = (1 * (nn <= s["competing_reference_px"]) + 2 * (beam < s["near_beam_px"])
             + 4 * (edge < s["near_edge_px"]) + 8 * (patch < s["patch_boundary_px"]))
    got = saved.category.to_numpy().astype(np.int64)
    if source == "own":
        diff = int(np.sum(got != category))
    else:
        # Matched versus competed depends on assignment ties; their union and every other code must agree.
        diff = int(np.sum(np.where(category <= 1, got > 1, got != category))) + cardinality_bad
    flag_diff = int(np.sum(saved["flags"].to_numpy().astype(np.int64) != flags))
    counts = np.bincount(category, minlength=8) if source == "own" else np.bincount(got, minlength=8)
    return {"model": model, "condition": cond, "source": source, "ok": diff == 0 and flag_diff == 0,
            "detail": f"category diffs {diff}, flag diffs {flag_diff}", "counts": counts.tolist()}


def sweep_task(cond: str) -> dict[str, Any]:
    """Resuppress the original head's pre-NMS maxima of sampled frames at every sweep radius."""
    ids, n = CTX["ids"], len(CTX["ids"])
    found = per_frame(CTX["snap"] / "evidence" / "original" / cond / "candidates.parquet", ids)
    sup = by_index(pd.read_parquet(CTX["job"] / "replay" / "original" / f"suppressed_{cond}.parquet"), n,
                   ("row", "col", "score"))
    saved = pd.read_parquet(CTX["job"] / "decoder_sweep_frames.parquet")
    saved = saved[saved.condition == cond].set_index(["nms_px", "frame_index"])
    bad, parity = [], True
    for i in np.linspace(0, n - 1, 10).astype(int):
        sites = np.vstack([found[i], sup[i]])
        sites = sites[np.lexsort((sites[:, 1], sites[:, 0], -sites[:, 2].astype(np.float32)))]
        for radius in CTX["settings"]["decoder"]["nms_radii_px"]:
            k = sites[suppress(sites, float(radius))]
            primary = k[k[:, 2] >= THRESHOLD]
            tp, _, _ = c1.dense_assignment(primary[:, :2], CTX["refs"][cond][i], TOL_PX)
            s = saved.loc[(float(radius), int(i))]
            if (int(s.kept), int(s.n_primary), int(s.tp_op)) != (len(k), len(primary), tp):
                bad.append(f"{i}@{radius:g}")
            if float(radius) == NMS_PX and not np.array_equal(k, found[i]):
                parity = False
    return {"condition": cond, "bad": bad, "parity": parity}


def raster_task(cond: str) -> dict[str, float]:
    """Rasterized-oracle ceiling (Gaussian target decoded at 3 px) on every frame: AP and operating recall at 2 px."""
    frames = CTX["frames"][cond]
    refs = CTX["refs"][cond]
    fam = frames.family_index.to_numpy(np.int64)
    scores, tps, ev_family, op = [], [], [], 0
    for i in range(len(frames)):
        mask = eligible(float(frames.semiangle_effective_mrad.iloc[i]))
        found = decode(gaussian_target(refs[i], mask), mask)
        ranked = c1.greedy_ranked(found[:, :2], refs[i], TOL_PX)
        scores.append(found[:, 2])
        tps.append(ranked >= 0)
        ev_family.append(np.full(len(found), fam[i]))
        op += c1.dense_assignment(found[found[:, 2] >= THRESHOLD, :2], refs[i], TOL_PX)[0]
    refs_f = np.bincount(np.repeat(fam, [len(r) for r in refs]), minlength=7).astype(np.float64)
    ap = c1.ranked_ap_and_irap(np.concatenate(scores), np.concatenate(tps), np.concatenate(ev_family), {}, {}, refs_f,
                               np.ones((1, 7)), 7)["ap"][0]
    return {"condition": cond, "ap_px2": float(ap), "recall_op_px2": op / refs_f.sum()}


def source_lists(source: str) -> list[np.ndarray]:
    """Per-frame candidates of one clean-frame source in decode order."""
    ids = CTX["ids"]
    clean = CTX["snap"] / "evidence" / "original" / "clean" / "candidates.parquet"
    if source == "head":
        return per_frame(clean, ids)
    if source == "wrong_frame":
        found = per_frame(clean, ids)
        return [found[j] for j in CTX["donor"]]
    if source == "template":
        t = pd.read_parquet(CTX["job"] / "measurement" / "template_clean.parquet").sort_values(["frame_index", "rank"])
        return by_index(t, len(ids), ("row", "col", "score"))
    mm = pd.read_parquet(CTX["job"] / "replay" / "original" / "mean_map_candidates.parquet")
    lists = {k: g.sort_values("rank")[["row", "col", "score"]].to_numpy(np.float64)
             for k, g in mm.groupby(["nominal_alpha_mrad", "depth_A", "alpha_eff_mrad"])}
    f = CTX["frames"]["clean"]
    return [lists[(int(a), int(d), float(e))] for a, d, e in
            zip(f.nominal_alpha_mrad, f.depth_A, f.semiangle_effective_mrad, strict=True)]


def ap_irap(found: Sequence[np.ndarray], refs: Sequence[np.ndarray], strength: Sequence[np.ndarray],
            frame_family: np.ndarray, m: np.ndarray) -> dict[str, np.ndarray]:
    """V3 AP and frame-balanced linear IR-AP at 2 px on a frame set (ranked matcher, tied levels)."""
    ref_frame = np.repeat(np.arange(len(refs)), [len(r) for r in refs])
    s = np.concatenate(strength)
    w, totals = c1.strength_weights(s, ref_frame, frame_family, 7, True)
    offsets = np.r_[0, np.cumsum([len(r) for r in refs])]
    score, tp, gain, ev_family = [], [], [], []
    for i, (f, r) in enumerate(zip(found, refs, strict=True)):
        ranked = c1.greedy_ranked(f[:, :2], r, TOL_PX)
        score.append(f[:, 2])
        tp.append(ranked >= 0)
        gain.append(np.where(ranked >= 0, w[offsets[i] + np.maximum(ranked, 0)], 0.0))
        ev_family.append(np.full(len(f), frame_family[i]))
    refs_f = np.bincount(frame_family[ref_frame], minlength=7).astype(np.float64)
    out = c1.ranked_ap_and_irap(np.concatenate(score), np.concatenate(tp), np.concatenate(ev_family),
                                {"fb": np.concatenate(gain)}, {"fb": totals}, refs_f, m, 7)
    return {"ap_px2": out["ap"], "irap_px2": out["fb"]}


def control_task(source: str) -> dict[str, Any]:
    """AP and IR-AP draws of one clean-frame source (all frames and 4 mrad) against its saved draw file."""
    name = {"head": "head__original__clean", "wrong_frame": "wrong_frame__original__clean",
            "mean_map": "mean_map__original__clean", "template": "template__template__clean"}[source]
    found = source_lists(source)
    f = CTX["frames"]["clean"]
    fam, angle = f.family_index.to_numpy(np.int64), f.nominal_alpha_mrad.to_numpy(np.int64)
    m = CTX["multiplicity"][CHECK_ROWS]
    strength = CTX["strength"]["clean"]
    worst = 0.0
    with np.load(CTX["job"] / "controls" / f"{name}.npz") as saved:
        for a in ("all", "4"):
            keep = np.ones(len(f), bool) if a == "all" else angle == int(a)
            idx = np.flatnonzero(keep)
            got = ap_irap([found[i] for i in idx], [CTX["refs"]["clean"][i] for i in idx],
                          [strength[i] for i in idx], fam[idx], m)
            for metric, values in got.items():
                ref = saved[f"{a}|{metric}"][CHECK_ROWS]
                both = np.isfinite(ref) & np.isfinite(values)
                if not np.array_equal(np.isfinite(ref), np.isfinite(values)):
                    worst = math.inf
                elif both.any():
                    worst = max(worst, float(np.max(np.abs(ref[both] - values[both]))))
    return {"source": source, "worst": worst}


# ---------------------------------------------------------------------------------------------------------------------
# Summary-table rebuilds
# ---------------------------------------------------------------------------------------------------------------------


def load_npz(job: Path) -> dict[tuple[str, str, str, str], dict[str, np.ndarray]]:
    """Every saved control draw file as ``{(kind, model, condition, radius): {"angle|metric": draws}}``."""
    out = {}
    for path in sorted((job / "controls").glob("*.npz")):
        parts = path.stem.split("__")
        with np.load(path) as d:
            out[(parts[0], parts[1], parts[2], parts[3][3:] if len(parts) > 3 else "")] = {k: d[k] for k in d.files}
    return out


def draws_of(npz: Mapping[tuple[str, str, str, str], Mapping[str, np.ndarray]], kind: str, model: str, cond: str,
             angle: str, metric: str) -> np.ndarray:
    """One draw vector; the physical composite weights the four optics inside every draw."""
    if cond == "physical_mean":
        return sum(w * npz[(kind, model, c, "")][f"{angle}|{metric}"] for c, w in WEIGHTS.items())
    return npz[(kind, model, cond, "")][f"{angle}|{metric}"]


def summary_of(d: np.ndarray) -> dict[str, Any]:
    """Point (row 0), 95% interval (rows 1..2000), defined draws and families with a positive value."""
    low, high, n = c1.interval(d[1:N_DRAWS + 1])
    fam = d[N_DRAWS + 1:]
    return {"estimate": float(d[0]), "low_95": low, "high_95": high, "defined_draws": n,
            "families_positive": int(np.sum(fam > 0))}


def compare_rows(saved: pd.DataFrame, rebuilt: Callable[[Any], dict[str, Any]], keys: Sequence[str]
                 ) -> tuple[int, float]:
    """Count rows whose rebuilt fields differ; largest numeric difference."""
    bad, worst = 0, 0.0
    for r in saved.itertuples(index=False):
        exp = rebuilt(r)
        for k in keys:
            a, b = float(getattr(r, k)), float(exp[k])
            if np.isnan(a) and np.isnan(b):
                continue
            diff = abs(a - b)
            worst = max(worst, diff)
            if not diff <= 1e-9:
                bad += 1
                break
    return bad, worst


def margin_draws(npz: Mapping[tuple[str, str, str, str], Any], r: Any) -> np.ndarray:
    """The draw vector of one ``control_margins.csv`` row from its comparison label."""
    a, cond, metric, model = r.angle, r.condition, r.metric, r.model
    if r.comparison == "image_fcn minus its wrong_frame":
        return draws_of(npz, "image_fcn", "image_fcn", cond, a, metric) - draws_of(
            npz, "image_fcn_wrong_frame", "image_fcn", cond, a, metric)
    head = draws_of(npz, "head", model, cond, a, metric)
    other = {"head minus wrong_frame": lambda: draws_of(npz, "wrong_frame", model, cond, a, metric),
             "head minus mean_map": lambda: draws_of(npz, "mean_map", model, cond, a, metric),
             "head minus max(wrong_frame, mean_map)": lambda: np.maximum(
                 draws_of(npz, "wrong_frame", model, cond, a, metric), draws_of(npz, "mean_map", model, cond, a, metric)),
             "head minus template": lambda: draws_of(npz, "template", "template", cond, a, metric),
             "head minus image_fcn": lambda: draws_of(npz, "image_fcn", "image_fcn", cond, a, metric)}
    return head - other[r.comparison]()


def failure_rebuild(job: Path) -> tuple[int, int, float]:
    """Rebuild every ``failure_summary.csv`` row from the categories; returns (rows checked, bad rows, worst)."""
    saved = pd.read_csv(job / "failure_summary.csv", dtype={"angle": str})
    cats = pd.read_parquet(job / "failure_categories.parquet")
    m = CTX["multiplicity"]
    shares: dict[tuple[str, str, str, str, str], dict[str, np.ndarray]] = {}
    sizes: dict[tuple[str, str, str, str, str], tuple[int, float]] = {}
    for (model, source, cond), g in cats.groupby(["model", "source", "condition"], observed=True):
        g = g.sort_values(["frame_index", "ordinal"])
        f = CTX["frames"][cond]
        rf = np.repeat(np.arange(len(f)), [len(r) for r in CTX["refs"][cond]])
        fam = f.family_index.to_numpy(np.int64)[rf]
        angle = f.nominal_alpha_mrad.to_numpy(np.int64)[rf]
        strength = np.concatenate(CTX["strength"][cond])
        w, _ = c1.strength_weights(strength, rf, f.family_index.to_numpy(np.int64), 7, True)
        category = g.category.to_numpy()
        for a in ("all", "1", "2", "4"):
            keep = np.ones(len(rf), bool) if a == "all" else angle == int(a)
            den = {u: np.bincount(fam[keep], weights=x[keep], minlength=7)
                   for u, x in (("count", np.ones(len(rf))), ("strength", strength), ("weight", w))}
            for k, name in enumerate(CATEGORIES):
                hit = keep & (category == k)
                num = {u: np.bincount(fam[hit], weights=x[hit], minlength=7)
                       for u, x in (("count", np.ones(len(rf))), ("strength", strength), ("weight", w))}
                shares[(model, source, cond, a, name)] = {u: c1.ratio(num[u], den[u], m) for u in num}
                sizes[(model, source, cond, a, name)] = (int(hit.sum()), float(strength[hit].sum()))
    bad, worst = 0, 0.0
    for r in saved.itertuples(index=False):
        if r.condition == "physical_mean":
            d = {u: sum(wt * shares[(r.model, r.source, c, r.angle, r.category)][u] for c, wt in WEIGHTS.items())
                 for u in ("count", "strength", "weight")}
            n, total = -1, math.nan
        else:
            d = shares[(r.model, r.source, r.condition, r.angle, r.category)]
            n, total = sizes[(r.model, r.source, r.condition, r.angle, r.category)]
        row_bad = n != r.n_refs or not (np.isnan(total) and np.isnan(r.I_ref_sum)
                                        or abs(total - r.I_ref_sum) <= 1e-6 * max(1.0, abs(total)))
        for u, v in d.items():
            low, high, _ = c1.interval(v[1:N_DRAWS + 1])
            for name, value in ((f"share_{u}", v[0]), (f"share_{u}_low", low), (f"share_{u}_high", high)):
                saved_v = float(getattr(r, name))
                if not (np.isnan(saved_v) and np.isnan(value)):
                    worst = max(worst, abs(saved_v - value))
                    row_bad |= not abs(saved_v - value) <= 1e-9
        bad += int(row_bad)
    return len(saved), bad, worst


# ---------------------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------------------


def snapshot_sums(snapshot: Path) -> dict[str, str]:
    """A sealed folder's ``SHA256SUMS`` as ``{relative path: digest}``."""
    lines = (snapshot / "SHA256SUMS").read_text().splitlines()
    return {line[66:].removeprefix("./"): line[:64] for line in lines if line.strip()}


def main(argv: Sequence[str] | None = None) -> int:
    """Run every check on one Stage 2A job folder."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("job", type=Path, help="absolute reports/v3/stage_02/job_<id>")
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
    models, conditions = list(st["models"]), list(st["conditions"])
    composite = all(c in conditions for c in WEIGHTS)
    stage = json.loads((job / "stage.json").read_text())
    report.add("job engineering status", stage["engineering"] == "PASS", "PASS", stage["engineering"])
    prod = pd.read_csv(job / "checks.csv")
    report.add("production checks", bool((prod.status == "PASS").all()) and len(prod) == 10, "10/10 PASS",
               f"{int((prod.status == 'PASS').sum())}/{len(prod)}; failing {prod[prod.status != 'PASS'].id.tolist()}")
    fixtures = pd.read_csv(job / "fixtures.csv")
    report.add("production diagnostic fixtures", bool((fixtures.status == "PASS").all()) and len(fixtures) >= 18,
               "all PASS (>= 18)", f"{int((fixtures.status == 'PASS').sum())}/{len(fixtures)}")

    def receipts() -> tuple[bool, str, str]:
        identity = c1.plan_identity(plan)
        steps = {p.stem: json.loads(p.read_text()) for p in sorted((job / "receipts").glob("*.json"))}
        need = {f"replay_{m}" for m in st["models"]} | {"measurement", "controls"}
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
    locked = all(st[k] == v for k, v in LOCKED.items() if not isinstance(v, dict)) and all(
        all(float(st[k][kk]) == float(vv) for kk, vv in v.items()) for k, v in LOCKED.items() if isinstance(v, dict))
    locked &= {c: float(w) for c, w in plan["physical_weights"].items()} == WEIGHTS
    report.add("locked Stage 2A settings", bool(locked), "the prompt's locked visibility, category and composite "
               "settings", "as registered" if locked else "differ: see plan.json settings")

    # Pinned inputs: the Stage 1A snapshot, V2 snapshots, family resamples, dose and count seed.
    snap = Path(st["base"]["snapshot"])
    sums = snapshot_sums(snap)
    plan_1a = json.loads((snap / "plan.json").read_text())
    prov_1a = json.loads((snap / "provenance.json").read_text())
    prov = json.loads((job / "provenance.json").read_text())

    def pins() -> tuple[bool, str, str]:
        bad = []
        if c1.sha256(snap / "SHA256SUMS") != st["base"]["sha256sums_sha256"]:
            bad.append("1A SHA256SUMS")
        rels = ["plan.json", "provenance.json", *[f"evidence/references/{c}.parquet" for c in conditions]]
        for m in models:
            for c in conditions:
                rels += [f"evidence/{m}/{c}/{n}.parquet" for n in ("candidates", "matches", "frames")]
                rels += [f"partitions/{m}/{c}/{n}.npz" for n in ("draws", "panel_heatmaps")]
        bad += [r for r in rels if r not in sums or c1.sha256(snap / r) != sums[r]]
        for key in ("template", "image_fcn"):
            e = st["v2_exports"][key]
            if c1.sha256(Path(e["snapshot"]) / "SHA256SUMS") != e["sha256sums_sha256"]:
                bad.append(f"{key} SHA256SUMS")
        tpl = Path(st["v2_exports"]["template"]["snapshot"])
        tsums = snapshot_sums(tpl)
        for rel in ("derangement.csv", f"{st['v2_exports']['template']['exports']}/candidates.parquet"):
            if tsums.get(rel) != c1.sha256(tpl / rel):
                bad.append(rel)
        weights_path = Path(plan_1a["source"]["reports"]) / "family_weights.npz"
        if prov_1a["source_files"].get(str(weights_path)) != c1.sha256(weights_path):
            bad.append("family_weights.npz")
        if (float(prov["dose"]), int(prov["count_seed"])) != (float(prov_1a["dose"]), int(prov_1a["count_seed"])):
            bad.append("dose or count seed")
        return not bad, "1A snapshot, V2 snapshots, family resamples, dose and seed as pinned", \
            f"{len(rels)} 1A files; problems {bad[:4]}"

    report.guard("pinned inputs", pins)
    with np.load(Path(plan_1a["source"]["reports"]) / "family_weights.npz") as fw:
        weights = fw["weights"].astype(np.float64)
    frames = {c: pd.read_parquet(snap / "evidence" / "original" / c / "frames.parquet") for c in conditions}
    ids = frames["clean"].logical_id.astype(str).tolist()
    clean = frames["clean"]
    # Wrong-frame donors from the frozen V2 derangement: the donor family's frame at the same angle and depth.
    der = pd.read_csv(Path(st["v2_exports"]["template"]["snapshot"]) / "derangement.csv")
    donor_family = der[der.split == "validation"].set_index("family_id").donor_family_id.to_dict()
    cell = {(r.family_id, r.nominal_alpha_mrad, r.depth_A): i for i, r in enumerate(clean.itertuples())}
    donor = np.array([cell[(donor_family[r.family_id], r.nominal_alpha_mrad, r.depth_A)] for r in clean.itertuples()])
    CTX["snap"] = snap
    refs_tables = {c: references(c) for c in conditions}
    refs = {c: [g[["row", "col"]].to_numpy(np.float64) for _, g in t.groupby("frame_index", sort=True)]
            for c, t in refs_tables.items()}
    strength = {c: [g.I_ref.to_numpy(np.float64) for _, g in t.groupby("frame_index", sort=True)]
                for c, t in refs_tables.items()}
    inputs = pd.read_parquet(job / "inputs.parquet")
    vis = pd.read_parquet(job / "visibility.parquet")
    CTX.update({"job": job, "plan": plan, "settings": st, "ids": ids, "frames": frames, "donor": donor,
                "dose": float(prov_1a["dose"]), "seed": int(prov_1a["count_seed"]), "refs": refs,
                "strength": strength, "multiplicity": np.vstack([weights, np.eye(7)]),
                "inputs": {c: g.sort_values("frame_index").reset_index(drop=True)
                           for c, g in inputs.groupby("condition", observed=True)},
                "vis": {c: g.sort_values(["frame_index", "ordinal"]).reset_index(drop=True)
                        for c, g in vis.groupby("condition", observed=True)}})
    report.add("references per frame", all(len(refs[c]) == len(ids) and np.array_equal(
        [len(r) for r in refs[c]], frames[c].n_references.to_numpy()) for c in conditions),
        "every frame of every condition holds its 1A reference count", f"{len(ids)} frames x {len(conditions)}")

    def identities() -> tuple[bool, str, str]:
        bad = []
        for c in conditions:
            g, f = CTX["inputs"][c], frames[c]
            for k in ("logical_id", "view_id", "file_sha256", "label_sha256", "targets_sha256"):
                if g[k].astype(str).tolist() != f[k].astype(str).tolist():
                    bad.append(f"{c}:{k}")
        flags = pd.read_parquet(job / "measurement" / "frames.parquet")
        recorded = all(bool(flags[k].all()) for k in ("a7_ok", "input_ok", "targets_ok", "probe_sum_ok"))
        donor_ok = bool(np.all(clean.family_id.to_numpy()[donor] != clean.family_id.to_numpy()))
        return not bad and recorded and donor_ok and len(flags) == len(ids) * len(conditions), \
            "inputs table equals the 1A frames; production A7/input/target/probe flags all true; donors cross family", \
            f"problems {bad[:4]}; recorded flags {recorded}; donors {donor_ok}"

    report.guard("frame identities and recorded self-checks", identities)

    def replay() -> tuple[bool, str, str]:
        par = pd.read_csv(job / "replay_parity.csv")
        ok = len(par) == len(models) * len(conditions) and bool((par.status == "PASS").all()) \
            and bool((par.frames_equal == par.frames).all())
        bad = []
        for m in models:
            for c in conditions:
                found = per_frame(snap / "evidence" / m / c / "candidates.parquet", ids)
                sup = pd.read_parquet(job / "replay" / m / f"suppressed_{c}.parquet")
                fi = sup.frame_index.to_numpy(np.int64)
                n_kept = np.array([len(f) for f in found])
                rank = sup.suppressor_rank.to_numpy(np.int64)
                if np.any(rank < 0) or np.any(rank >= n_kept[fi]):
                    bad.append(f"{m}/{c}: suppressor rank")
                    continue
                starts = np.r_[0, np.cumsum(n_kept)[:-1]]
                allk = np.vstack(found)
                k = allk[starts[fi] + rank]
                d = np.hypot(k[:, 0] - sup.row.to_numpy(), k[:, 1] - sup.col.to_numpy())
                s32, k32 = sup.score.to_numpy(np.float32), k[:, 2].astype(np.float32)
                earlier = (k32 > s32) | ((k32 == s32) & ((k[:, 0] < sup.row) | ((k[:, 0] == sup.row)
                                                                                  & (k[:, 1] < sup.col))))
                if np.any(d >= NMS_PX) or not np.all(earlier):
                    bad.append(f"{m}/{c}: suppressor not within 3 px or not earlier")
        return ok and not bad, "every parity row PASS; every suppressed maximum has an earlier suppressor within 3 px", \
            f"parity rows {int((par.status == 'PASS').sum())}/{len(par)}; problems {bad[:3]}"

    report.guard("replay parity and suppression", replay)

    def panels() -> tuple[bool, str, str]:
        bad, n = [], 0
        panel_frames = [f for f in plan_1a["panels"]["frames"] if f in ids]
        for m in models:
            for c in conditions:
                found = per_frame(snap / "evidence" / m / c / "candidates.parquet", ids)
                sup = by_index(pd.read_parquet(job / "replay" / m / f"suppressed_{c}.parquet"), len(ids),
                               ("row", "col", "score"))
                with np.load(snap / "partitions" / m / c / "panel_heatmaps.npz") as maps:
                    for frame in panel_frames:
                        i = ids.index(frame)
                        sites = maxima(maps[frame.replace("/", "|")],
                                       eligible(float(frames[c].semiangle_effective_mrad.iloc[i])))
                        union = np.vstack([found[i], sup[i]])
                        a = sites[np.lexsort((sites[:, 1], sites[:, 0]))]
                        b = union[np.lexsort((union[:, 1], union[:, 0]))]
                        n += 1
                        if a.shape != b.shape or not np.array_equal(a[:, :2], b[:, :2]) \
                                or np.max(np.abs(a[:, 2] - b[:, 2]), initial=0.0) > 1e-6:
                            bad.append(f"{m}/{c}/{frame[-12:]}")
        return not bad, "pre-NMS maxima of the 1A panel heatmaps = 1A candidates + suppressed maxima", \
            f"{n} panel frames; mismatches {bad[:3]}"

    report.guard("panel pre-NMS maxima", panels)

    angle_of = clean.nominal_alpha_mrad.to_numpy(np.int64)
    sample = []
    for c in conditions:
        for a in LOCKED["angles"]:
            idx = np.flatnonzero(angle_of == a)
            sample += [(c, int(idx[7 % len(idx)])), (c, int(idx[(len(idx) // 2 + 13) % len(idx)]))]
    context = multiprocessing.get_context("fork")
    oracles = pd.read_csv(job / "oracle_limits.csv", dtype={"nms_px": str, "angle": str})
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=context) as pool:

        def sampled_views() -> tuple[bool, str, str]:
            views = pd.DataFrame(list(pool.map(view_task, sample)))
            views.to_csv(out / "views.csv", index=False)
            ident = views.file_ok & views.targets_ok & views.depth_ok & views.probe_sum_ok
            proxies = views.proxy_mismatch.fillna("") == ""
            tags = (views.tag_mismatch == 0) | (views.tag_mismatch <= views.tag_borderline)
            ok = bool(ident.all() and views.probe_offset_px.max() <= 0.5 and views.template_ok.all()
                      and proxies.all() and tags.all())
            return ok, ("file, dataPots, thickness and probe-sum identities; probe centroid <= 0.5 px; own template "
                        "candidates; every proxy (rtol 1e-5; own counting) and tag equal"), \
                (f"{len(views)} views ({int(views.n_refs.sum()):,} references): identities {int(ident.sum())}, "
                 f"template {int(views.template_ok.sum())}, proxies {int(proxies.sum())}, tags {int(tags.sum())}; "
                 f"max probe offset {views.probe_offset_px.max():.3f} px; see independent_check/views.csv")

        report.guard("sampled views: raw identities, template, visibility proxies and tags", sampled_views)
        keys = [(m, c, "own") for m in models for c in conditions] + [("original", c, "wrong") for c in conditions]

        def categories(source: str) -> tuple[bool, str, str]:
            rows = list(pool.map(category_task, [k for k in keys if k[2] == source]))
            expected = ("category and flags of every reference equal" if source == "own" else
                        "codes 2-7 and flags equal; matched + competed equal; matched count = own assignment")
            return all(r["ok"] for r in rows), f"{expected} ({len(rows)} tables)", \
                f"{sum(r['ok'] for r in rows)}/{len(rows)}; " + "; ".join(
                    f"{r['model']}/{r['condition']}: {r['detail']}" for r in rows if not r["ok"])[:300]

        report.guard("error categories: every head, own candidates", lambda: categories("own"))
        report.guard("error categories: wrong-frame donor (original head)", lambda: categories("wrong"))

        def sweep() -> tuple[bool, str, str]:
            rows = list(pool.map(sweep_task, conditions))
            return all(not r["bad"] and r["parity"] for r in rows), \
                "kept, primary and operating TP counts at every radius; 3 px reproduces the 1A candidates", \
                "; ".join(f"{r['condition']}: {len(r['bad'])} diffs, parity {r['parity']}" for r in rows)

        report.guard("NMS sweep (10 frames per condition)", sweep)

        def raster() -> tuple[bool, str, str]:
            rows = list(pool.map(raster_task, [c for c in ("clean", "astig_D") if c in conditions]))
            worst = 0.0
            for r in rows:
                o = oracles[(oracles.condition == r["condition"]) & (oracles.oracle == "raster")
                            & (oracles.nms_px == "3") & (oracles.tolerance_px == 2.0) & (oracles.angle == "all")].iloc[0]
                worst = max(worst, abs(o.ap_px2 - r["ap_px2"]), abs(o.recall_op_px2 - r["recall_op_px2"]))
            return worst <= 1e-9 and len(rows) > 0, \
                "own Gaussian target + decoder + matcher: AP and operating recall at 2 px equal oracle_limits.csv", \
                f"max |diff| {worst:.1e}; " + "; ".join(
                    f"{r['condition']} AP {r['ap_px2']:.4f} R {r['recall_op_px2']:.4f}" for r in rows)

        report.guard("rasterized-oracle ceiling (clean, astig_D)", raster)

        def control_draws() -> tuple[bool, str, str]:
            rows = list(pool.map(control_task, ("head", "wrong_frame", "mean_map", "template")))
            return all(r["worst"] <= 1e-9 for r in rows), \
                "head, wrong-frame, mean-map and template draws (17 rows) equal the saved draws", \
                "; ".join(f"{r['source']} {r['worst']:.1e}" for r in rows)

        report.guard("control AP and IR-AP draws (clean; all and 4 mrad)", control_draws)

    ex = oracles[(oracles.oracle == "exact") & (oracles.tolerance_px == 2.0) & (oracles.angle == "all")]
    exact_ok = len(ex) == len(conditions) and np.allclose(ex.ap_px2, 1) and np.allclose(ex.recall_op_px2, 1)
    report.add("exact oracle", bool(exact_ok), "AP = recall = 1 at 2 px in every condition", f"{len(ex)} rows")

    def mean_maps() -> tuple[bool, str, str]:
        folder = job / "replay" / "original"
        with np.load(folder / "mean_maps.npz") as d:
            cells = {(int(a), int(b)): mp for (a, b), mp in zip(d["cells"], d["maps"], strict=True)}
        saved = pd.read_parquet(folder / "mean_map_candidates.parquet")
        bad = 0
        for (a, dpt, e), g in saved.groupby(["nominal_alpha_mrad", "depth_A", "alpha_eff_mrad"]):
            found = decode(cells[(int(a), int(dpt))], eligible(float(e)))
            g = g.sort_values("rank")
            bad += int(not (len(g) == len(found) and np.array_equal(g[["row", "col"]].to_numpy(), found[:, :2])
                            and np.array_equal(g.score.to_numpy(np.float32), found[:, 2].astype(np.float32))))
        return len(cells) == 75 and bad == 0, "75 (angle, depth) cells; own decoder reproduces every list", \
            f"{len(cells)} cells; {bad} differing lists"

    report.guard("mean-map candidates (original head)", mean_maps)

    def misalignment() -> tuple[bool, str, str]:
        found = source_lists("template")
        fam = clean.family_index.to_numpy(np.int64)
        r = refs["clean"]
        variants = {"aligned": r, "swap": [x[:, ::-1] for x in r], "shift_row_3": [x + [3.0, 0.0] for x in r],
                    "wrong_family": [r[j] for j in donor]}
        ap = {}
        for name, rv in variants.items():
            ranked = [c1.greedy_ranked(f[:, :2], x, TOL_PX) >= 0 for f, x in zip(found, rv, strict=True)]
            ev = np.repeat(fam, [len(f) for f in found])
            counts = np.bincount(fam, weights=[len(x) for x in rv], minlength=7).astype(np.float64)
            ap[name] = c1.ranked_ap_and_irap(np.concatenate([f[:, 2] for f in found]), np.concatenate(ranked), ev, {},
                                             {}, counts, np.ones((1, 7)), 7)["ap"][0]
        saved = pd.read_csv(job / "misalignment.csv")
        saved = saved[saved.condition == "clean"].set_index("variant")
        worst = max(abs(saved.loc[v, "ap"] - ap[v]) for v in variants)
        worst = max(worst, *(abs(saved.loc[v, "delta_ap"] - (ap[v] - ap["aligned"])) for v in variants))
        return worst <= 1e-9, "template AP of aligned, swapped, shifted (3 px) and wrong-family references", \
            f"max |diff| {worst:.1e}; swap dAP {ap['swap'] - ap['aligned']:+.4f}"

    report.guard("template misalignment (clean)", misalignment)

    def template_v2() -> tuple[bool, str, str]:
        e = st["v2_exports"]["template"]
        v2 = per_frame(Path(e["snapshot"]) / e["exports"] / "candidates.parquet", ids, key="frame_id")
        v3 = source_lists("template")
        ok = all(len(a) == len(b) and np.array_equal(a[:, :2], b[:, :2]) and np.max(np.abs(a[:, 2] - b[:, 2]),
                                                                                    initial=0.0) <= 1e-12
                 for a, b in zip(v2, v3, strict=True))
        return ok, "clean template candidates equal the V2 export (|score diff| <= 1e-12)", \
            f"{sum(len(a) for a in v3):,} candidates"

    report.guard("template parity with V2", template_v2)
    npz = load_npz(job)

    def head_1a() -> tuple[bool, str, str]:
        worst = 0.0
        for m in models:
            for c in conditions:
                with np.load(snap / "partitions" / m / c / "draws.npz") as ref:
                    for k, k1a in TO_1A.items():
                        a, b = npz[("head", m, c, "")][f"all|{k}"][:2001], ref[k1a]
                        if not np.array_equal(np.isfinite(a), np.isfinite(b)):
                            worst = math.inf
                        both = np.isfinite(a) & np.isfinite(b)
                        if both.any():
                            worst = max(worst, float(np.max(np.abs(a[both] - b[both]))))
        return worst <= 1e-9, "head draws (all frames) equal the 1A partition draws", f"max |diff| {worst:.1e}"

    report.guard("head draws versus 1A", head_1a)

    def scores_table() -> tuple[bool, str, str]:
        saved = pd.read_csv(job / "control_scores.csv", dtype={"angle": str})
        bad, worst = compare_rows(saved, lambda r: summary_of(draws_of(npz, r.source, r.model, r.condition, r.angle,
                                                                       r.metric)),
                                  ("estimate", "low_95", "high_95", "defined_draws", "families_positive"))
        n_c = len(conditions) + composite
        n_expected = ((len(models) * 3 + 1) * n_c + 2) * 4 * 9
        unique = not saved.duplicated(["source", "model", "condition", "angle", "metric"]).any()
        return bad == 0 and len(saved) == n_expected and unique, f"{n_expected} unique rows rebuilt from the draws", \
            f"{len(saved)} rows; {bad} differ; max |diff| {worst:.1e}"

    report.guard("control_scores.csv rebuilt", scores_table)

    def margins_table() -> tuple[bool, str, str]:
        saved = pd.read_csv(job / "control_margins.csv", dtype={"angle": str})
        bad, worst = compare_rows(saved, lambda r: summary_of(margin_draws(npz, r)),
                                  ("estimate", "low_95", "high_95", "defined_draws", "families_positive"))
        n_expected = len(models) * (len(conditions) + composite) * 4 * 4 * 4 + len(models) * 4 * 4 + 4 * 4
        unique = not saved.duplicated(["model", "comparison", "condition", "angle", "metric"]).any()
        return bad == 0 and len(saved) == n_expected and unique, f"{n_expected} unique rows rebuilt from the draws", \
            f"{len(saved)} rows; {bad} differ; max |diff| {worst:.1e}"

    report.guard("control_margins.csv rebuilt", margins_table)

    def failure_table() -> tuple[bool, str, str]:
        n, bad, worst = failure_rebuild(job)
        n_expected = (len(models) + 1) * (len(conditions) + composite) * 4 * 8
        return bad == 0 and n == n_expected, f"{n_expected} rows rebuilt from failure_categories.parquet", \
            f"{n} rows; {bad} differ; max |diff| {worst:.1e}"

    report.guard("failure_summary.csv rebuilt", failure_table)
    if args.notebook is not None:
        report.guard("executed notebook", lambda: c1.notebook_check(args.notebook))
        text = args.notebook.read_text()
        report.add("notebook rendered from this job", str(job) in text, f"outputs name {job}",
                   "named" if str(job) in text else "not named")
        missing = [f for f in FIGURES if not (job / "figures" / f"{f}.png").exists()]
        report.add("Stage 2A figures exported", not missing, f"{len(FIGURES)} figures", f"missing {missing}")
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
