"""Independent checker for V3 Stage 1A evidence (run as ``python -I``; never imports ``dinoexplora_pilot``).

It reads only the saved job folder, the archived V2 job 62941819 files that the plan names, and the executed notebook.
With its own implementations of the matchers and metrics it:

1. reproduces hand-calculated cases (tied AP, IR-AP, frame-balanced and raw-pooled recall, multiplicities, inclusive
   radius, ranked and operating matchers, strongest-K ties, percentile intervals);
2. verifies file digests (partition receipts, evidence manifest), plan/source identities and completeness;
3. re-derives archived AP from ``events.npz`` and ``result.json``, and checks event parity (float32 scores, ranked flags
   and frame counts) of every canonical candidate table;
4. checks referential integrity: unique keys, ranks, ordinals within each frame, no reference matched twice, the
   primary prefix, and stored distances recomputed from coordinates in pixels and calibrated 1/A;
5. reconstructs AP, IR-AP, R_I, precision, recall, FP/frame and strength groups from the canonical tables (point and
   sampled family draws), and every paired contrast in ``contrasts.csv`` from the saved draws;
6. rematches fixed panel, crowded and busy frames with a dense assignment solver: cardinality, total distance and
   equal-cost alternatives that change the recovered strength;
7. checks the executed notebook JSON: every code cell executed and no error outputs.

Writes ``<job>/independent_check/{checks.csv,summary.json}``; exit status 0 only if every check passed.

.. code-block:: python

    # python -I verification/v3_check_stage01.py /abs/reports/v3/stage_01/job_123 --notebook /abs/.../x.ipynb
"""

import argparse
import hashlib
import json
import math
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.optimize import linear_sum_assignment

CONDITIONS = ("clean", "nominal_counted", "defocus_p_B", "defocus_m_C", "astig_D", "alpha105_E")
PRIMARY = ("original", "early_physical_s0_u500", "early_physical_s1_u500", "early_poisson_only_s0_u500",
           "early_poisson_only_s1_u500")
WEIGHTS = {"defocus_p_B": 1 / 6, "defocus_m_C": 1 / 6, "astig_D": 1 / 3, "alpha105_E": 1 / 3}
RADIUS_PX, RADIUS_Q, THRESHOLD = 2.0, 0.05, 0.5
SAMPLED_DRAWS = (0, 1, 2, 3, 250, 500, 1000, 1500, 1999, 2000)
TOL = 1e-9


class Report:
    """Collects check rows; every row is PASS or FAIL with expected and observed text."""

    def __init__(self) -> None:
        self.rows: list[dict[str, str]] = []

    def add(self, check: str, ok: bool, expected: str, observed: str) -> bool:
        """Record one check and print it."""
        self.rows.append({"check": check, "status": "PASS" if ok else "FAIL", "expected": expected,
                          "observed": observed})
        print(f"[{'PASS' if ok else 'FAIL'}] {check}: {observed}", flush=True)
        return ok

    def guard(self, check: str, fn: Callable[[], tuple[bool, str, str]]) -> None:
        """Run a check; an exception is a FAIL with its message (the checker never stops early)."""
        try:
            ok, expected, observed = fn()
        except Exception as error:  # noqa: BLE001 - every failure is recorded, then the next check runs
            ok, expected, observed = False, "no exception", f"{type(error).__name__}: {error}"
        self.add(check, ok, expected, observed)


def sha256(path: Path) -> str:
    """SHA-256 of a file, streamed."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------------------------------
# Independent metric implementations
# ---------------------------------------------------------------------------------------------------------------------


def level_curves(score: np.ndarray, tp: np.ndarray, family: np.ndarray, gains: dict[str, np.ndarray],
                 m: np.ndarray, n_families: int) -> dict[str, np.ndarray]:
    """Cumulative multiplicity-weighted TP, events and gains at the end of every tied score level.

    Returns arrays ``(draws, levels)`` keyed ``tp``, ``seen`` and each gain name, plus ``has_tp`` ``(levels,)``.
    """
    order = np.argsort(-score.astype(np.float64), kind="mergesort")
    s = score[order].astype(np.float64)
    ends = np.r_[np.flatnonzero(s[1:] != s[:-1]), len(s) - 1]
    f = family[order]
    onehot = np.zeros((len(s), n_families))
    onehot[np.arange(len(s)), f] = 1.0
    t = tp[order].astype(np.float64)
    out = {"tp": np.cumsum(onehot * t[:, None], axis=0)[ends] @ m.T,
           "seen": np.cumsum(onehot, axis=0)[ends] @ m.T}
    for name, g in gains.items():
        out[name] = np.cumsum(onehot * g[order][:, None], axis=0)[ends] @ m.T
    level_tp = np.diff(np.r_[0, np.cumsum(t)[ends]])
    out["has_tp"] = level_tp > 0
    return {k: (v.T if v.ndim == 2 else v) for k, v in out.items()}


def ranked_ap_and_irap(score: np.ndarray, tp: np.ndarray, family: np.ndarray, gains: dict[str, np.ndarray],
                       totals: dict[str, np.ndarray], refs_per_family: np.ndarray, m: np.ndarray,
                       n_families: int) -> dict[str, np.ndarray]:
    """Tied-level AP (count recall) and IR-AP (weighted recall) for each multiplicity row ``m`` (draws, families)."""
    c = level_curves(score, tp, family, gains, m, n_families)
    precision = np.divide(c["tp"], c["seen"], out=np.zeros_like(c["tp"]), where=c["seen"] > 0)
    out = {}
    recall = c["tp"] / (m @ refs_per_family)[:, None]
    out["ap"] = np.sum(np.diff(recall, axis=1, prepend=0.0) * precision, axis=1)
    for name in gains:
        total = m @ totals[name]
        r = c[name] / np.where(total > 0, total, np.nan)[:, None]
        out[name] = np.sum(np.diff(r, axis=1, prepend=0.0) * precision, axis=1)
    return out


def strength_weights(strength: np.ndarray, ref_frame: np.ndarray, frame_family: np.ndarray, n_families: int,
                     balanced: bool) -> tuple[np.ndarray, np.ndarray]:
    """Per-reference weight and per-family denominator: frame-balanced (each eligible frame equal within an equally
    weighted family) or raw pooled linear strength."""
    frame_total = np.bincount(ref_frame, weights=strength, minlength=len(frame_family))
    if not balanced:
        return strength.astype(np.float64), np.bincount(frame_family[ref_frame], weights=strength,
                                                        minlength=n_families)
    eligible = frame_total > 0
    per_family = np.bincount(frame_family[eligible], minlength=n_families).astype(np.float64)
    w = np.zeros(len(strength))
    ok = eligible[ref_frame]
    w[ok] = strength[ok] / frame_total[ref_frame[ok]] / per_family[frame_family[ref_frame[ok]]]
    return w, (per_family > 0).astype(np.float64)


def ratio(num_f: np.ndarray, den_f: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Resampled ratio of per-family sums; NaN where the denominator is 0."""
    den = m @ den_f
    return np.divide(m @ num_f, den, out=np.full(len(m), np.nan), where=den > 0)


def greedy_ranked(pred: np.ndarray, ref: np.ndarray, radius: float) -> np.ndarray:
    """Each prediction in order takes the nearest unmatched reference within the inclusive radius (ties: lower
    reference index)."""
    out = np.full(len(pred), -1)
    free = np.ones(len(ref), bool)
    for i, p in enumerate(pred):
        if not free.any():
            break
        d = np.hypot(ref[:, 0] - p[0], ref[:, 1] - p[1])
        d[~free | (d > radius)] = np.inf
        j = int(np.argmin(d))
        if np.isfinite(d[j]):
            out[i], free[j] = j, False
    return out


def dense_assignment(pred: np.ndarray, ref: np.ndarray, radius: float) -> tuple[int, float, np.ndarray]:
    """Maximum cardinality, then minimum total distance (inclusive radius), by a dense Hungarian solve.

    Feasible pairs cost ``d - K`` with ``K`` larger than any total distance, so any extra pair outweighs every
    distance saving.
    """
    if not len(pred) or not len(ref):
        return 0, 0.0, np.empty(0, int)
    d = np.hypot(pred[:, None, 0] - ref[None, :, 0], pred[:, None, 1] - ref[None, :, 1])
    feasible = d <= radius
    big = 10.0 * radius * (min(len(pred), len(ref)) + 1)
    cost = np.where(feasible, d - big, 0.0)
    rows, cols = linear_sum_assignment(cost)
    keep = feasible[rows, cols]
    return int(keep.sum()), float(d[rows[keep], cols[keep]].sum()), np.sort(cols[keep])


def within_frame_rank(strength: np.ndarray, frame: np.ndarray, ordinal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Descending strength rank inside each frame (ties: A7 order) and the frame's reference count."""
    order = np.lexsort((ordinal, -strength, frame))
    rank = np.empty(len(strength), np.int64)
    counts = np.bincount(frame)
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    sorted_frame = frame[order]
    rank[order] = np.arange(len(order)) - starts[sorted_frame]
    return rank, counts[frame]


def interval(values: np.ndarray) -> tuple[float, float, int]:
    """95% percentile interval (linear interpolation) over the finite resamples."""
    v = values[np.isfinite(values)]
    if not len(v):
        return math.nan, math.nan, 0
    low, high = np.quantile(v, [0.025, 0.975])
    return float(low), float(high), len(v)


# ---------------------------------------------------------------------------------------------------------------------
# 1. Hand cases (independent answers)
# ---------------------------------------------------------------------------------------------------------------------


def hand_cases(report: Report) -> None:
    """Literal answers computed by hand; each exercises one independent implementation above."""
    one = np.ones((1, 1))
    score = np.array([0.9, 0.8, 0.8, 0.5], np.float32)
    tp = np.array([1, 0, 1, 0], bool)
    fam = np.zeros(4, int)
    strength = np.array([3.0, 1.0, 6.0])
    w, tot = strength_weights(strength, np.zeros(3, int), np.zeros(1, int), 1, True)
    gain = np.array([w[0], 0.0, w[1], 0.0])
    out = ranked_ap_and_irap(score, tp, fam, {"fb": gain}, {"fb": tot}, np.array([3.0]), one, 1)
    report.add("hand AP with a tied level", abs(out["ap"][0] - 5 / 9) < 1e-12, "5/9", f"{out['ap'][0]:.12f}")
    report.add("hand IR-AP frame-balanced", abs(out["fb"][0] - 11 / 30) < 1e-12, "11/30", f"{out['fb'][0]:.12f}")
    # Two frames in one family: frame 0 has two unit references (one hit), frame 1 one reference of strength 100.
    s2, rf, hit = np.array([1.0, 1.0, 100.0]), np.array([0, 0, 1]), np.array([1.0, 0.0, 0.0])
    wb, tb = strength_weights(s2, rf, np.zeros(2, int), 1, True)
    wr, tr = strength_weights(s2, rf, np.zeros(2, int), 1, False)
    fb, raw = ratio(np.array([(wb * hit).sum()]), tb, one)[0], ratio(np.array([(wr * hit).sum()]), tr, one)[0]
    report.add("hand R_I frame-balanced vs raw", abs(fb - 0.25) < 1e-12 and abs(raw - 1 / 102) < 1e-12,
               "0.25 and 1/102", f"{fb:.12f}, {raw:.12f}")
    m = np.array([[2.0, 1.0]])
    report.add("hand family multiplicities", abs(ratio(np.array([0.25, 1.0]), np.array([1.0, 1.0]), m)[0] - 0.5)
               < 1e-12, "0.5", f"{ratio(np.array([0.25, 1.0]), np.array([1.0, 1.0]), m)[0]:.12f}")
    card, dist, _ = dense_assignment(np.array([[0.0, 0.0], [0.0, 1.5]]), np.array([[0.0, 1.0], [0.0, 3.0]]), 2.0)
    report.add("hand maximum-cardinality assignment", card == 2 and abs(dist - 2.5) < 1e-12, "2 pairs, 2.5 px",
               f"{card} pairs, {dist}")
    g = greedy_ranked(np.array([[0.0, 1.5], [0.0, 0.0]]), np.array([[0.0, 1.0], [0.0, 3.0]]), 2.0)
    report.add("hand ranked greedy matcher", g.tolist() == [0, -1], "[0, -1]", str(g.tolist()))
    card, _, _ = dense_assignment(np.array([[0.0, 0.0]]), np.array([[0.0, 2.0]]), 2.0)
    report.add("hand inclusive radius", card == 1, "1 pair at exactly 2 px", f"{card}")
    rank, n = within_frame_rank(np.array([5.0, 5.0, 1.0]), np.zeros(3, int), np.arange(3))
    report.add("hand strength rank ties", rank.tolist() == [0, 1, 2] and n.tolist() == [3, 3, 3], "[0, 1, 2]",
               str(rank.tolist()))
    low, high, k = interval(np.array([1.0, 2.0, 3.0, 4.0]))
    report.add("hand percentile interval", abs(low - 1.075) < 1e-12 and abs(high - 3.925) < 1e-12 and k == 4,
               "1.075, 3.925", f"{low}, {high}")


# ---------------------------------------------------------------------------------------------------------------------
# 2-6. Real evidence
# ---------------------------------------------------------------------------------------------------------------------


def partition_check(job: Path, source: Path, model: str, condition: str, families: list[str], weights: np.ndarray,
                    scores: pd.DataFrame, panel_frames: Sequence[str]) -> dict[str, Any]:
    """Event parity, integrity and metric reconstruction of one partition; returns observed differences."""
    out: dict[str, Any] = {"model": model, "condition": condition}
    ev = job / "evidence" / model / condition
    cands = pq.read_table(ev / "candidates.parquet").to_pandas()
    matches = pq.read_table(ev / "matches.parquet").to_pandas()
    frames = pq.read_table(ev / "frames.parquet").to_pandas()
    refs = pq.read_table(job / "evidence" / "references" / f"{condition}.parquet").to_pandas()
    archived = source / "evaluation" / model / condition
    old = pd.read_csv(archived / "frames.csv")
    with np.load(archived / "events.npz") as e:
        old_score, old_tp = e["score"], e["tp"]
    result = json.loads((archived / "result.json").read_text())
    with np.load(archived / "draws.npz") as d:
        old_draws = d["ap"]

    # Frame order and archived counts; candidates in frame order and rank order.
    ids = frames.logical_id.astype(str).tolist()
    fidx = {f: i for i, f in enumerate(ids)}
    out["frame_order"] = ids == old.logical_id.tolist()
    cf = cands.logical_id.astype(str).map(fidx).to_numpy()
    expected_rank = np.concatenate([np.arange(k) for k in np.bincount(cf, minlength=len(ids))])
    out["candidate_order"] = bool(np.all(np.diff(cf) >= 0)) and bool(
        np.array_equal(cands["rank"].to_numpy(), expected_rank))
    n_c = np.bincount(cf, minlength=len(ids))
    rf = refs.logical_id.astype(str).map(fidx).to_numpy()
    n_r = np.bincount(rf, minlength=len(ids))
    primary = cands.primary.to_numpy()
    out["primary_prefix"] = bool(np.array_equal(primary, cands.score.to_numpy() >= THRESHOLD))
    n_p = np.bincount(cf[primary], minlength=len(ids))
    op = matches[matches.protocol == "op_px2"]
    tp_f = np.bincount(op.logical_id.astype(str).map(fidx), minlength=len(ids))
    counts_ok = (np.array_equal(old.n_candidates, n_c) and np.array_equal(old.n_references, n_r)
                 and np.array_equal(old.n_predictions, n_p) and np.array_equal(old.tp, tp_f)
                 and np.array_equal(old.fp, n_p - tp_f) and np.array_equal(old.fn, n_r - tp_f))
    out["frame_counts"] = bool(counts_ok)
    score = cands.score.to_numpy(np.float32)
    ranked = cands.ref_px2.to_numpy()
    out["scores_bitwise"] = len(score) == len(old_score) and bool(np.array_equal(score, old_score))
    out["ranked_flags"] = len(ranked) == len(old_tp) and bool(np.array_equal(ranked >= 0, old_tp))

    # Referential integrity and distances recomputed from coordinates.
    offset = np.r_[0, np.cumsum(n_r)[:-1]]
    q_step = frames.q_step_inv_A.to_numpy()
    problems = []
    for col, dcol, unit in (("ref_px2", "dist_px2", "px"), ("ref_q005", "dist_q005", "q")):
        hit = cands[col].to_numpy() >= 0
        local = cands[col].to_numpy()[hit]
        fi = cf[hit]
        if np.any(local >= n_r[fi]):
            problems.append(f"{col} ordinal out of range")
        g = offset[fi] + local
        if len(np.unique(np.c_[fi, local], axis=0)) != hit.sum():
            problems.append(f"{col} reference matched twice")
        dr = cands["row"].to_numpy()[hit] - refs["row"].to_numpy()[g]
        dc = cands["col"].to_numpy()[hit] - refs["col"].to_numpy()[g]
        d = np.hypot(dr, dc) * (q_step[fi] if unit == "q" else 1.0)
        stored = cands[dcol].to_numpy()[hit].astype(np.float64)
        if np.any(np.abs(d - stored) > 1e-5 * np.maximum(1.0, d)) or np.any(d > (RADIUS_Q if unit == "q" else
                                                                                   RADIUS_PX) + 1e-12):
            problems.append(f"{dcol} differs from coordinates or exceeds the radius")
    for protocol, mp in matches.groupby("protocol", observed=True):
        fi = mp.logical_id.astype(str).map(fidx).to_numpy()
        if len(np.unique(np.c_[fi, mp.ordinal], axis=0)) != len(mp) or len(np.unique(np.c_[fi, mp["rank"]],
                                                                                      axis=0)) != len(mp):
            problems.append(f"{protocol} duplicate endpoint")
        if np.any(mp["rank"].to_numpy() >= n_p[fi]) or np.any(mp.ordinal.to_numpy() >= n_r[fi]):
            problems.append(f"{protocol} endpoint outside the frame's predictions or references")
        start = np.r_[0, np.cumsum(n_c)[:-1]]
        ci = start[fi] + mp["rank"].to_numpy()
        g = offset[fi] + mp.ordinal.to_numpy()
        d = np.hypot(cands["row"].to_numpy()[ci] - refs["row"].to_numpy()[g],
                     cands["col"].to_numpy()[ci] - refs["col"].to_numpy()[g])
        if protocol.endswith("q005"):
            d = d * q_step[fi]
        radius = RADIUS_Q if protocol.endswith("q005") else RADIUS_PX
        if np.any(np.abs(d - mp.distance.to_numpy()) > 1e-9) or np.any(d > radius + 1e-12):
            problems.append(f"{protocol} distance differs from coordinates or exceeds the radius")
    out["integrity"] = "; ".join(problems) or "ok"

    # Metric reconstruction from canonical tables.
    fam_index = {f: i for i, f in enumerate(families)}
    frame_family = frames.family_id.map(fam_index).to_numpy()
    nf = len(families)
    strength = refs.I_ref.to_numpy(np.float64)
    ref_family = frame_family[rf]
    refs_f = np.bincount(ref_family, minlength=nf).astype(np.float64)
    w_fb, t_fb = strength_weights(strength, rf, frame_family, nf, True)
    w_raw, t_raw = strength_weights(strength, rf, frame_family, nf, False)
    rows = np.array(SAMPLED_DRAWS)
    m = weights[rows]
    ev_family = frame_family[cf]
    hit = ranked >= 0
    g_index = offset[cf] + np.maximum(ranked, 0)
    gain_fb = np.where(hit, w_fb[g_index], 0.0)
    gain_raw = np.where(hit, w_raw[g_index], 0.0)
    rec = ranked_ap_and_irap(score, hit, ev_family, {"fb": gain_fb, "raw": gain_raw}, {"fb": t_fb, "raw": t_raw},
                             refs_f, m, nf)
    q_ranked = cands.ref_q005.to_numpy() >= 0
    rec_q = ranked_ap_and_irap(score, q_ranked, ev_family, {}, {}, refs_f, m, nf)
    matched = np.zeros(len(refs), bool)
    matched[offset[op.logical_id.astype(str).map(fidx).to_numpy()] + op.ordinal.to_numpy()] = True
    tp_fam = np.bincount(ref_family[matched], minlength=nf).astype(np.float64)
    pred_fam = np.bincount(frame_family, weights=n_p, minlength=nf)
    frames_fam = np.bincount(frame_family, minlength=nf).astype(np.float64)
    rank, n_in = within_frame_rank(strength, rf, refs.ordinal.to_numpy())
    pct = (rank + 0.5) / n_in
    top10 = rank < np.minimum(10, n_in)
    weakest = pct > 0.75

    def group(member: np.ndarray) -> np.ndarray:
        return ratio(np.bincount(ref_family[member & matched], minlength=nf).astype(np.float64),
                     np.bincount(ref_family[member], minlength=nf).astype(np.float64), m)

    mine = {"ap_px2": rec["ap"], "irap_px2__frame_balanced__linear": rec["fb"],
            "irap_px2__raw_pooled__linear": rec["raw"], "ap_q005": rec_q["ap"],
            "wrecall_op_px2__frame_balanced__linear": ratio(np.bincount(ref_family, weights=w_fb * matched,
                                                                        minlength=nf), t_fb, m),
            "wrecall_op_px2__raw_pooled__linear": ratio(np.bincount(ref_family, weights=w_raw * matched,
                                                                    minlength=nf), t_raw, m),
            "recall_op_px2": ratio(tp_fam, refs_f, m), "precision_op_px2": ratio(tp_fam, pred_fam, m),
            "fp_per_frame_op_px2": ratio(pred_fam - tp_fam, frames_fam, m),
            "recall_top10_op_px2": group(top10), "recall_weakest_group_op_px2": group(weakest)}
    with np.load(job / "partitions" / model / condition / "draws.npz") as d:
        saved = {k: d[k] for k in mine}
    point = scores[(scores.model == model) & (scores.condition == condition)].iloc[0]
    out["max_point_difference"] = max(abs(float(mine[k][0]) - float(point[k])) for k in mine)
    out["max_draw_difference"] = max(float(np.nanmax(np.abs(mine[k] - saved[k][rows]))) for k in mine)
    out["ap_reconstructed"] = float(rec["ap"][0])
    out["ap_vs_result_json"] = abs(float(rec["ap"][0]) - result["ap"])
    out["ap_draws_vs_archive"] = float(np.max(np.abs(saved["ap_px2"] - old_draws)))

    # Dense rematch of fixed panel, crowded and busy frames.
    chosen = list(dict.fromkeys([f for f in panel_frames if f in fidx] + [ids[int(np.argmax(n_r))],
                                                                         ids[int(np.argmax(n_p))]]))
    rematch, alternatives = [], 0
    for frame in chosen:
        i = fidx[frame]
        c = cands.iloc[np.r_[0, np.cumsum(n_c)][i]:np.r_[0, np.cumsum(n_c)][i + 1]]
        r = refs.iloc[offset[i]:offset[i] + n_r[i]]
        pred = c[c.primary][["row", "col"]].to_numpy(np.float64)
        ref = r[["row", "col"]].to_numpy(np.float64)
        card, total, cols = dense_assignment(pred, ref, RADIUS_PX)
        mf = op[op.logical_id.astype(str) == frame]
        same = card == len(mf) and abs(total - mf.distance.sum()) <= 1e-6
        if same and not np.array_equal(cols, np.sort(mf.ordinal.to_numpy())):
            alternatives += 1
            strength_change = abs(r.I_ref.to_numpy()[cols].sum() - r.I_ref.to_numpy()[mf.ordinal.to_numpy()].sum())
            out.setdefault("equal_cost_alternatives", []).append(f"{frame}: strength change {strength_change:.4g}")
        greedy = greedy_ranked(c[["row", "col"]].to_numpy(np.float64), ref, RADIUS_PX)
        rematch.append(same and bool(np.array_equal(greedy, c.ref_px2.to_numpy())))
    out["rematch"] = f"{sum(rematch)}/{len(rematch)} frames"
    out["rematch_ok"] = all(rematch)
    out["equal_cost_frames"] = alternatives
    keys = ("frame_order", "candidate_order", "primary_prefix", "frame_counts", "scores_bitwise", "ranked_flags",
            "rematch_ok")
    out["status"] = "PASS" if (all(out[k] for k in keys) and out["integrity"] == "ok"
                               and out["max_point_difference"] <= TOL and out["max_draw_difference"] <= TOL
                               and out["ap_vs_result_json"] <= TOL and out["ap_draws_vs_archive"] <= TOL) else "FAIL"
    return out


def contrasts_check(job: Path, contrasts: pd.DataFrame, models: Sequence[str]) -> tuple[bool, str, str]:
    """Rebuild every paired contrast row from the saved per-partition draws."""
    draws: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for model in models:
        draws[model] = {}
        for condition in CONDITIONS:
            path = job / "partitions" / model / condition / "draws.npz"
            if path.exists():
                with np.load(path) as d:
                    draws[model][condition] = {k: d[k] for k in d.files}
        if all(c in draws[model] for c in WEIGHTS):
            names = set.intersection(*(set(draws[model][c]) for c in WEIGHTS))
            draws[model]["physical_mean"] = {n: sum(w * draws[model][c][n] for c, w in WEIGHTS.items())
                                             for n in names}
    worst, checked, missing = 0.0, 0, 0
    for r in contrasts.itertuples():
        left, right = members(r.comparison, int(r.update))
        if not all(m in draws and r.condition in draws[m] for m in [*left, *right]):
            missing += 1
            continue
        diffs = [draws[a][r.condition][r.metric] - draws[b][r.condition][r.metric]
                 for a, b in zip(left, right, strict=True)]
        mean = np.mean(diffs, axis=0)
        low, high, n = interval(mean[1:])
        values = [(mean[0], r.estimate), (low, r.low_95), (high, r.high_95), (diffs[0][0], r.seed0),
                  (diffs[1][0], r.seed1)]
        for a, b in values:
            if not (math.isnan(a) and math.isnan(b)):
                worst = max(worst, abs(a - b))
        if n != r.defined_draws:
            worst = max(worst, 1.0)
        checked += 1
    planned = {"physical minus original", "physical minus poisson_only"} <= set(
        contrasts[(contrasts["update"] == 500) & (contrasts.condition == "physical_mean")].comparison)
    ok = planned and checked == len(contrasts) and worst <= 1e-12
    return ok, "both planned composite contrasts present; every row equal within 1e-12", \
        f"{checked} rows rebuilt, {missing} missing draws, max |diff| {worst:.2e}"


def members(comparison: str, update: int) -> tuple[list[str], list[str]]:
    """Seed-paired model lists of one comparison label."""
    def arm(name: str) -> list[str]:
        if name == "original":
            return ["original", "original"]
        return [f"early_{name}_s{s}_u{update}" for s in (0, 1)]

    if comparison.startswith("early loss effect, "):
        a = comparison.removeprefix("early loss effect, ")
        return arm(a), [f"archived_{a}_s{s}" for s in (0, 1)]
    left, right = comparison.split(" minus ")
    return arm(left), arm(right)


def notebook_check(path: Path) -> tuple[bool, str, str]:
    """Valid notebook JSON; every code cell executed; no error outputs."""
    nb = json.loads(path.read_text())
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    unexecuted = sum(c.get("execution_count") is None for c in code)
    errors = sum(o.get("output_type") == "error" for c in code for o in c.get("outputs", []))
    ok = nb.get("nbformat") == 4 and len(code) > 0 and unexecuted == 0 and errors == 0
    return ok, "nbformat 4; all code cells executed; no errors", \
        f"{len(code)} code cells, {unexecuted} unexecuted, {errors} error outputs"


def main(argv: Sequence[str] | None = None) -> int:
    """Run every check on one Stage 1A job folder."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("job", type=Path, help="absolute reports/v3/stage_01/job_<id>")
    parser.add_argument("--notebook", type=Path, default=None, help="executed master notebook")
    args = parser.parse_args(argv)
    started = time.time()
    job = args.job.resolve()
    report = Report()
    report.add("production package not imported", "dinoexplora_pilot" not in sys.modules, "absent", "absent"
               if "dinoexplora_pilot" not in sys.modules else "imported")
    hand_cases(report)

    plan = json.loads((job / "plan.json").read_text())
    stage = json.loads((job / "stage.json").read_text())
    source = Path(plan["source"]["reports"])
    report.add("job engineering status", stage["engineering"] == "PASS", "PASS", stage["engineering"])
    fixtures = pd.read_csv(job / "metric_fixtures.csv")
    report.add("production metric fixtures", bool((fixtures.status == "PASS").all()) and len(fixtures) >= 90,
               "all PASS", f"{int((fixtures.status == 'PASS').sum())}/{len(fixtures)}")

    def digests() -> tuple[bool, str, str]:
        bad, n = [], 0
        for receipt in sorted((job / "partitions").glob("*/*/receipt.json")):
            r = json.loads(receipt.read_text())
            if r["plan_sha256"] != plan_identity(plan):
                bad.append(f"{receipt.parent}: plan")
            for name, digest in r["files"].items():
                n += 1
                if sha256(receipt.parent / name) != digest:
                    bad.append(str(receipt.parent / name))
        for e in pd.read_csv(job / "evidence" / "MANIFEST.csv").itertuples():
            n += 1
            if sha256(Path(e.path)) != e.sha256:
                bad.append(e.path)
        return not bad, "every receipt and manifest digest matches", f"{n} files, {len(bad)} mismatches {bad[:3]}"

    report.guard("file digests", digests)

    def source_identity() -> tuple[bool, str, str]:
        p = json.loads((source / "plan.json").read_text())
        fits = [json.loads((source / "evaluation" / m / "fit.json").read_text()) for m in PRIMARY]
        enc = json.loads((source / "encoders.json").read_text())
        ok = all(f["state"] == enc[m]["state"] for f, m in zip(fits, PRIMARY, strict=True))
        ok &= len({f["plan"] for f in fits}) == 1
        ok &= all(abs(p["condition_weights"][c] - w) < 1e-15 for c, w in WEIGHTS.items())
        prov = json.loads((job / "provenance.json").read_text())
        ok &= all(prov["heads"][m] == f["head_state"] for m, f in zip(PRIMARY, fits, strict=True))
        return ok, "fits on the archived plan, encoder states and head digests as recorded", f"{len(fits)} fits"

    report.guard("source identities", source_identity)
    with np.load(source / "family_weights.npz") as fw:
        families, weights = [str(f) for f in fw["families"]], fw["weights"].astype(np.float64)
    report.add("family resamples", weights.shape == (2001, 7) and bool(np.all(weights[0] == 1)),
               "(2001, 7), row 0 all ones", str(weights.shape))
    scores = pd.read_csv(job / "scores.csv")
    panel_frames = plan.get("panels", {}).get("frames", [])
    rows = []
    for model in PRIMARY:
        for condition in CONDITIONS:
            print(f"checking {model}/{condition}", flush=True)
            try:
                rows.append(partition_check(job, source, model, condition, families, weights, scores, panel_frames))
            except Exception as error:  # noqa: BLE001 - a broken partition is a FAIL row, the rest still run
                rows.append({"model": model, "condition": condition, "status": "FAIL",
                             "error": f"{type(error).__name__}: {error}"})
    table = pd.DataFrame(rows)
    out = job / "independent_check"
    out.mkdir(exist_ok=True)
    table.to_csv(out / "partitions.csv", index=False)
    passed = int((table.status == "PASS").sum())
    report.add("primary partitions: parity, integrity, reconstruction, rematch", passed == len(PRIMARY) * 6,
               "30/30", f"{passed}/{len(table)}; see independent_check/partitions.csv")
    composite = scores[scores.condition == "physical_mean"].set_index("model")
    parts = scores[scores.condition.isin(list(WEIGHTS))]
    worst = 0.0
    for model in PRIMARY:
        for metric in ("ap_px2", "irap_px2__frame_balanced__linear", "wrecall_op_px2__frame_balanced__linear"):
            value = sum(w * parts[(parts.model == model) & (parts.condition == c)][metric].iloc[0]
                        for c, w in WEIGHTS.items())
            worst = max(worst, abs(value - composite.loc[model, metric]))
    report.add("physical composite weights 1/6, 1/6, 1/3, 1/3", worst <= 1e-12, "|diff| <= 1e-12", f"{worst:.2e}")
    report.guard("paired contrasts", lambda: contrasts_check(job, pd.read_csv(job / "contrasts.csv"),
                                                             scores.model.unique().tolist()))
    if args.notebook is not None:
        report.guard("executed notebook", lambda: notebook_check(args.notebook))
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


def plan_identity(plan: dict[str, Any]) -> str:
    """The production plan fingerprint: SHA-256 of canonical JSON (sorted keys, compact separators)."""
    return hashlib.sha256(json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


if __name__ == "__main__":
    raise SystemExit(main())
