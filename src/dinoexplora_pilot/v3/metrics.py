"""V3 metric definitions on matched candidate and reference arrays (CPU, no torch).

Version :data:`METRIC_VERSION`. All strengths are reference strengths ``I_ref`` (A7 ``I_G``: a background-subtracted,
potential-derived peak height). They must be finite and nonnegative; anything else raises ``ValueError``.
Undefined ratios are NaN, and the caller records the reason. A ratio is never silently set to 1.

Reference-strength estimands (``<aggregation>__<transform>``):

- transforms ``linear`` (``I``), ``sqrt`` (``sqrt(I)``) and ``equal`` (``1``);
- ``frame_balanced``: a reference weighs ``(t(I_g) / S_i) / n_f``. ``S_i`` is its frame's total transformed strength
  and ``n_f`` the number of eligible frames (``S_i > 0``) in its family. Each eligible family then carries weight 1
  and each eligible frame weight ``1/n_f`` inside it. Frames with ``S_i = 0`` (including frames without references)
  carry no strength weight. Their candidates still count in ordinary precision.
- ``raw_pooled``: a reference weighs ``t(I_g)``. Valid as a scientific estimand only where strengths are comparable
  across frames.

Under a whole-family resample with multiplicities ``m_f``, every count and every weight of family ``f`` is multiplied
by ``m_f``. Physical weights are never changed, and individual peaks are never resampled.

IR-AP (intensity-recall AP) is ``sum_j P_j (R_j - R_{j-1})`` over descending score levels. Ties form one level,
``P_j`` is ordinary count precision and ``R_j`` the weighted recall of the ranked matches. It is a V3 metric. It is not
conventional AP, not V2's family ``weighted_ap`` and not the Munshi et al. accuracy.

.. code-block:: python

    w = reference_weights(strength, ref_frame, frame_family, n_families, "frame_balanced__linear")
    levels = RankedLevels(scores, tp, event_family, n_families, {"fb": gain}, {"fb": w.family_total})
    draws = levels.evaluate(multiplicity)          # {"irap__fb": (draws,), ...}
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial import cKDTree

METRIC_VERSION = "v3-metrics-1"
TRANSFORMS = ("linear", "sqrt", "equal")
AGGREGATIONS = ("frame_balanced", "raw_pooled")
ESTIMANDS = tuple(f"{a}__{t}" for a in AGGREGATIONS for t in TRANSFORMS)
PRIMARY_ESTIMAND = "frame_balanced__linear"


# ---------------------------------------------------------------------------------------------------------------------
# Strength weights
# ---------------------------------------------------------------------------------------------------------------------


def check_strengths(strength: Sequence[float] | np.ndarray) -> np.ndarray:
    """``strength`` as float64 after refusing nonfinite or negative values.

    Raises
    ------
    ValueError
        If any strength is NaN, infinite or negative.

    .. code-block:: python

        check_strengths([0.0, 2.5])   # array([0. , 2.5])
    """
    values = np.asarray(strength, dtype=np.float64)
    if not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("reference strengths must be finite and nonnegative")
    return values


def transform(strength: np.ndarray, name: str) -> np.ndarray:
    """``I``, ``sqrt(I)`` or ``1`` for each (checked) strength.

    .. code-block:: python

        transform(np.array([4.0, 0.0]), "sqrt")   # array([2., 0.])
    """
    values = check_strengths(strength)
    if name == "linear":
        return values
    if name == "sqrt":
        return np.sqrt(values)
    if name == "equal":
        return np.ones_like(values)
    raise ValueError(f"unknown strength transform {name!r}; expected one of {TRANSFORMS}")


@dataclass(frozen=True)
class StrengthWeights:
    """Per-reference weights of one estimand with their family totals and frame eligibility.

    Attributes
    ----------
    weight : np.ndarray
        ``(n_ref,)`` weight of each reference (0 in an ineligible frame).
    family_total : np.ndarray
        ``(n_families,)`` total weight of each family (the recall denominator before resampling).
    frame_total : np.ndarray
        ``(n_frames,)`` transformed strength sum ``S_i`` of each frame.
    frame_eligible : np.ndarray
        ``(n_frames,)`` Boolean ``S_i > 0``.

    .. code-block:: python

        w = reference_weights(strength, ref_frame, frame_family, 7, "frame_balanced__linear")
        w.family_total   # 1.0 for each family with an eligible frame
    """

    weight: np.ndarray
    family_total: np.ndarray
    frame_total: np.ndarray
    frame_eligible: np.ndarray


def reference_weights(strength: np.ndarray, ref_frame: np.ndarray, frame_family: np.ndarray, n_families: int,
                      estimand: str) -> StrengthWeights:
    """Weights of the named estimand (see the module docstring).

    Parameters
    ----------
    strength : np.ndarray
        ``(n_ref,)`` finite, nonnegative reference strengths.
    ref_frame : np.ndarray
        ``(n_ref,)`` frame index of each reference.
    frame_family : np.ndarray
        ``(n_frames,)`` family index of every scored frame, including frames without references.
    n_families : int
        Number of families.
    estimand : str
        ``<aggregation>__<transform>``, one of :data:`ESTIMANDS`.

    .. code-block:: python

        w = reference_weights(np.array([1.0, 1.0]), np.array([0, 1]), np.array([0, 0]), 1, "frame_balanced__linear")
        w.weight   # array([0.5, 0.5])
    """
    aggregation, _, name = estimand.partition("__")
    if aggregation not in AGGREGATIONS:
        raise ValueError(f"unknown estimand {estimand!r}; expected one of {ESTIMANDS}")
    values = transform(strength, name)
    ref_frame, frame_family = np.asarray(ref_frame, dtype=np.int64), np.asarray(frame_family, dtype=np.int64)
    frame_total = np.bincount(ref_frame, weights=values, minlength=len(frame_family))
    eligible = frame_total > 0
    if aggregation == "raw_pooled":
        weight = values.copy()
        family_total = np.bincount(frame_family[ref_frame], weights=weight, minlength=n_families)
        return StrengthWeights(weight, family_total, frame_total, eligible)
    # Equal weight per eligible family, and per eligible frame within it.
    n_eligible = np.bincount(frame_family[eligible], minlength=n_families).astype(np.float64)
    scale = np.zeros(len(frame_family))
    scale[eligible] = 1.0 / (frame_total[eligible] * n_eligible[frame_family[eligible]])
    weight = values * scale[ref_frame]
    return StrengthWeights(weight, (n_eligible > 0).astype(np.float64), frame_total, eligible)


def ratio_draws(numerator: np.ndarray, denominator: np.ndarray, multiplicity: np.ndarray) -> np.ndarray:
    """Pooled ratio ``(m @ numerator) / (m @ denominator)`` for each row of family multiplicities; NaN if 0/0 or x/0.

    .. code-block:: python

        ratio_draws(np.array([1.0, 0.0]), np.array([2.0, 2.0]), np.array([[1, 1], [2, 0]]))   # [0.25, 0.5]
    """
    m = np.atleast_2d(np.asarray(multiplicity, dtype=np.float64))
    num, den = m @ np.asarray(numerator, dtype=np.float64), m @ np.asarray(denominator, dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


# ---------------------------------------------------------------------------------------------------------------------
# Ranked curves under family resampling
# ---------------------------------------------------------------------------------------------------------------------


class RankedLevels:
    """Count precision and weighted recall at every descending score level, for many family resamples at once.

    Equal scores form one level. Only levels that hold a ranked TP in some family are kept. Recall changes nowhere
    else, and the precision of a later TP-free level never exceeds the preceding TP level at equal recall. So IR-AP,
    the final recall and the best recall at a precision target are all exact on the kept levels.

    Parameters
    ----------
    scores, tp, family : np.ndarray
        One entry per ranked event: score, ranked-TP flag and family index.
    n_families : int
        Number of families.
    gains : Mapping[str, np.ndarray]
        Per-event recall gain of each named estimand (the matched reference's weight; 0 for an FP).
    totals : Mapping[str, np.ndarray]
        Per-family recall denominator of each estimand.

    .. code-block:: python

        levels = RankedLevels(scores, tp, family, 7, {"fb": gain}, {"fb": totals})
        out = levels.evaluate(np.ones((1, 7)), precision_targets=(0.25, 0.5))
        out["irap__fb"][0]
    """

    def __init__(self, scores: np.ndarray, tp: np.ndarray, family: np.ndarray, n_families: int,
                 gains: Mapping[str, np.ndarray], totals: Mapping[str, np.ndarray]) -> None:
        scores, tp = np.asarray(scores), np.asarray(tp, dtype=bool)
        family = np.asarray(family, dtype=np.int64)
        order = np.argsort(-scores.astype(np.float64), kind="stable")
        s, t, f = scores[order], tp[order], family[order]
        level = np.r_[0, np.cumsum(s[1:] != s[:-1])] if len(s) else np.empty(0, np.int64)
        n_levels = int(level[-1]) + 1 if len(s) else 0
        counts = np.zeros((2, n_families, n_levels))
        np.add.at(counts, (0, f[t], level[t]), 1.0)
        np.add.at(counts, (1, f[~t], level[~t]), 1.0)
        keep = counts[0].sum(axis=0) > 0
        self.cum_tp = np.cumsum(counts[0], axis=1)[:, keep]
        self.cum_fp = np.cumsum(counts[1], axis=1)[:, keep]
        self.cum_gain, self.totals = {}, {}
        for name, gain in gains.items():
            g = np.asarray(gain, dtype=np.float64)[order]
            per = np.zeros((n_families, n_levels))
            np.add.at(per, (f, level), g)
            self.cum_gain[name] = np.cumsum(per, axis=1)[:, keep]
            self.totals[name] = np.asarray(totals[name], dtype=np.float64)
        self.n_levels = int(keep.sum())

    def evaluate(self, multiplicity: np.ndarray, precision_targets: Sequence[float] = (), batch: int = 16
                 ) -> dict[str, np.ndarray]:
        """IR-AP, final recall and best recall at each precision target, per gain, for every multiplicity row.

        Returns
        -------
        dict[str, np.ndarray]
            ``irap__<name>``, ``final_recall__<name>`` and ``recall_at_p<target>__<name>``, each ``(draws,)``.
            NaN where the resampled denominator is 0, or where no level with positive recall meets a target.

        .. code-block:: python

            levels.evaluate(weights, (0.25, 0.5))["recall_at_p0.5__fb"]
        """
        m = np.atleast_2d(np.asarray(multiplicity, dtype=np.float64))
        out = {f"{key}__{name}": np.full(len(m), np.nan) for name in self.cum_gain
               for key in ("irap", "final_recall", *(f"recall_at_p{t:g}" for t in precision_targets))}
        if not self.n_levels:
            for name in self.cum_gain:
                defined = (m @ self.totals[name]) > 0
                out[f"irap__{name}"][defined] = 0.0
                out[f"final_recall__{name}"][defined] = 0.0
            return out
        for start in range(0, len(m), batch):
            w = m[start:start + batch]
            ctp, cfp = w @ self.cum_tp, w @ self.cum_fp
            seen = ctp + cfp
            precision = np.divide(ctp, seen, out=np.zeros_like(ctp), where=seen > 0)
            for name, cum in self.cum_gain.items():
                total = w @ self.totals[name]
                defined = total > 0
                recall = np.full_like(ctp, np.nan)
                recall[defined] = (w[defined] @ cum) / total[defined, None]
                step = np.diff(recall, axis=1, prepend=0.0)
                rows = slice(start, start + len(w))
                out[f"irap__{name}"][rows] = np.where(defined, np.sum(step * precision, axis=1), np.nan)
                out[f"final_recall__{name}"][rows] = recall[:, -1]
                for target in precision_targets:
                    ok = (precision >= target) & (recall > 0)
                    best = np.max(np.where(ok, recall, -np.inf), axis=1)
                    out[f"recall_at_p{target:g}__{name}"][rows] = np.where(defined & np.isfinite(best), best, np.nan)
        return out


def threshold_curve(scores: np.ndarray, tp: np.ndarray, gains: Mapping[str, np.ndarray],
                    totals: Mapping[str, float], thresholds: np.ndarray, n_references: int) -> dict[str, np.ndarray]:
    """Exact cumulative TP, FP, count recall, precision and weighted recalls of events with ``score >= t``.

    .. code-block:: python

        threshold_curve(scores, tp, {"fb": gain}, {"fb": 7.0}, np.linspace(0, 1, 513), n_refs)
    """
    scores = np.asarray(scores, dtype=np.float64)
    tp = np.asarray(tp, dtype=bool)
    order = np.argsort(-scores, kind="stable")
    s = scores[order]
    # Number of events with score >= t, for each threshold.
    taken = np.searchsorted(-s, -np.asarray(thresholds, dtype=np.float64), side="right")
    ctp = np.r_[0, np.cumsum(tp[order])][taken].astype(np.float64)
    cfp = taken - ctp
    out = {"threshold": np.asarray(thresholds, dtype=np.float64), "tp": ctp, "fp": cfp,
           "precision": np.divide(ctp, taken, out=np.full_like(ctp, np.nan), where=taken > 0),
           "recall": ctp / n_references if n_references else np.full_like(ctp, np.nan)}
    for name, gain in gains.items():
        cg = np.r_[0.0, np.cumsum(np.asarray(gain, dtype=np.float64)[order])][taken]
        total = float(totals[name])
        out[f"wrecall__{name}"] = cg / total if total > 0 else np.full_like(cg, np.nan)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Matching, strata and coordinates
# ---------------------------------------------------------------------------------------------------------------------


def to_q(rows: np.ndarray, cols: np.ndarray, q0_row: float, q0_col: float, dq_row: float, dq_col: float) -> np.ndarray:
    """Calibrated reciprocal coordinates ``(qx, qy) = ((row - q0_row) dq_row, (col - q0_col) dq_col)`` in 1/Å.

    Detector row maps to ``qx`` and column to ``qy`` (A7 and the archive files). Subpixel inputs stay subpixel.

    .. code-block:: python

        to_q(np.array([130.0]), np.array([128.0]), 128, 128, 0.02, 0.02)   # [[0.04, 0.0]]
    """
    rows, cols = np.asarray(rows, dtype=np.float64), np.asarray(cols, dtype=np.float64)
    return np.column_stack([(rows - q0_row) * dq_row, (cols - q0_col) * dq_col])


def distance_ordered_matches(predictions: np.ndarray, references: np.ndarray, radius: float
                             ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``paper_inspired_v1`` matcher: all pairs within the inclusive radius, shortest first, each endpoint used once.

    Equal distances go to the earlier candidate rank, then the earlier A7 ordinal. This is a reconstruction in the
    spirit of Munshi et al. (2022), Eqs. (1)-(4), not a byte-for-byte replication of their code.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        Prediction indices (ascending), reference indices and distances.

    .. code-block:: python

        pi, ri, d = distance_ordered_matches(pred_q, ref_q, 0.05)
    """
    pred = np.asarray(predictions, dtype=np.float64).reshape(-1, 2)
    ref = np.asarray(references, dtype=np.float64).reshape(-1, 2)
    if not len(pred) or not len(ref):
        return np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0, np.float64)
    pairs = cKDTree(pred).sparse_distance_matrix(cKDTree(ref), math.nextafter(radius, math.inf),
                                                 output_type="coo_matrix")
    p, r = pairs.row.astype(np.int64), pairs.col.astype(np.int64)
    d = np.hypot(*(pred[p] - ref[r]).T)
    keep = d <= radius
    p, r, d = p[keep], r[keep], d[keep]
    order = np.lexsort((r, p, d))
    used_p, used_r = np.zeros(len(pred), bool), np.zeros(len(ref), bool)
    chosen = []
    for k in order.tolist():
        if not used_p[p[k]] and not used_r[r[k]]:
            used_p[p[k]] = used_r[r[k]] = True
            chosen.append(k)
    chosen = np.asarray(chosen, dtype=np.int64)
    sort = np.argsort(p[chosen], kind="stable")
    return p[chosen][sort], r[chosen][sort], d[chosen][sort]


def within_frame_rank(strength: np.ndarray, ref_frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Zero-based descending-strength rank of each reference inside its frame (ties: earlier A7 ordinal first).

    References must be grouped by frame in A7 order (the canonical reference table order).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Rank and the frame's reference count, per reference.

    .. code-block:: python

        rank, n = within_frame_rank(np.array([5.0, 5.0, 9.0]), np.array([0, 0, 0]))   # rank [1, 2, 0]
    """
    strength, ref_frame = check_strengths(strength), np.asarray(ref_frame, dtype=np.int64)
    ordinal = np.arange(len(strength))
    order = np.lexsort((ordinal, -strength, ref_frame))
    counts = np.bincount(ref_frame, minlength=int(ref_frame.max()) + 1 if len(ref_frame) else 0)
    starts = np.r_[0, np.cumsum(counts)[:-1]]
    rank = np.empty(len(strength), dtype=np.int64)
    rank[order] = np.arange(len(strength)) - starts[ref_frame[order]]
    return rank, counts[ref_frame]


@dataclass(frozen=True)
class Strata:
    """Locked strength strata of each reference (prompt Section 5.3 D).

    Attributes
    ----------
    rank, n_in_frame : np.ndarray
        Descending within-frame rank and frame reference count.
    percentile : np.ndarray
        ``(rank + 0.5) / n`` (strongest near 0).
    rank_bin : np.ndarray
        ``min(floor(percentile * bins), bins - 1)``: 0 holds the strongest tenth for ``bins = 10``.
    relative : np.ndarray
        ``I / max_frame(I)``; NaN in a frame whose maximum is 0.
    relative_bin : np.ndarray
        Bin of ``relative`` by the locked edges (right-open, last bin closed); -1 for NaN.
    strongest, weakest : np.ndarray
        Boolean groups ``percentile <= strongest_max`` and ``percentile > weakest_min``.

    .. code-block:: python

        strata = strength_strata(I, ref_frame, 10, [0, .01, .03, .1, .3, 1], 0.10, 0.75)
    """

    rank: np.ndarray
    n_in_frame: np.ndarray
    percentile: np.ndarray
    rank_bin: np.ndarray
    relative: np.ndarray
    relative_bin: np.ndarray
    strongest: np.ndarray
    weakest: np.ndarray

    def top_k(self, k: int) -> np.ndarray:
        """Boolean: among the ``min(k, n)`` strongest of its frame (stable ties).

        .. code-block:: python

            strata.top_k(10)
        """
        return self.rank < np.minimum(k, self.n_in_frame)


def strength_strata(strength: np.ndarray, ref_frame: np.ndarray, bins: int, relative_edges: Sequence[float],
                    strongest_max: float, weakest_min: float) -> Strata:
    """Compute :class:`Strata` from locked definitions.

    .. code-block:: python

        strata = strength_strata(I, ref_frame, 10, [0, .01, .03, .1, .3, 1], 0.10, 0.75)
    """
    strength = check_strengths(strength)
    ref_frame = np.asarray(ref_frame, dtype=np.int64)
    rank, n = within_frame_rank(strength, ref_frame)
    percentile = (rank + 0.5) / n
    rank_bin = np.minimum(np.floor(percentile * bins).astype(np.int64), bins - 1)
    maxima = np.zeros(int(ref_frame.max()) + 1 if len(ref_frame) else 0)
    np.maximum.at(maxima, ref_frame, strength)
    frame_max = maxima[ref_frame]
    with np.errstate(invalid="ignore", divide="ignore"):
        relative = np.where(frame_max > 0, strength / np.where(frame_max > 0, frame_max, 1.0), np.nan)
    edges = np.asarray(relative_edges, dtype=np.float64)
    relative_bin = np.clip(np.searchsorted(edges, relative, side="right") - 1, 0, len(edges) - 2)
    relative_bin = np.where(np.isnan(relative), -1, relative_bin)
    return Strata(rank, n, percentile, rank_bin, relative, relative_bin, percentile <= strongest_max,
                  percentile > weakest_min)


# ---------------------------------------------------------------------------------------------------------------------
# Localization and intensity accuracy
# ---------------------------------------------------------------------------------------------------------------------


def weighted_quantile(values: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Inverted-CDF weighted quantile: the smallest value whose cumulative weight share reaches ``q``.

    .. code-block:: python

        weighted_quantile(np.array([1.0, 2.0, 3.0]), np.array([1.0, 1.0, 2.0]), 0.5)   # 2.0
    """
    values, weights = np.asarray(values, dtype=np.float64), np.asarray(weights, dtype=np.float64)
    keep = weights > 0
    if not keep.any():
        return float("nan")
    order = np.argsort(values[keep], kind="stable")
    v, cw = values[keep][order], np.cumsum(weights[keep][order])
    return float(v[np.searchsorted(cw, q * cw[-1] * (1 - 1e-12), side="left")])


def localization(distance: np.ndarray, weight: np.ndarray) -> dict[str, float]:
    """Unweighted and weighted RMSE, MAE, median and 90th percentile of matched distances.

    Conditional on a match, so always report it with the matched count and recall.

    .. code-block:: python

        localization(np.array([0.5, 1.5]), np.array([3.0, 1.0]))["rmse_weighted"]
    """
    d, w = np.asarray(distance, dtype=np.float64), np.asarray(weight, dtype=np.float64)
    out = {"matched": float(len(d))}
    if not len(d):
        return out | {k: float("nan") for k in ("rmse", "mae", "median", "p90", "rmse_weighted", "mae_weighted",
                                                "median_weighted", "p90_weighted")}
    out |= {"rmse": float(np.sqrt(np.mean(d**2))), "mae": float(np.mean(d)), "median": float(np.median(d)),
            "p90": float(np.quantile(d, 0.9))}
    total = w.sum()
    if total > 0:
        out |= {"rmse_weighted": float(np.sqrt(np.sum(w * d**2) / total)), "mae_weighted": float(np.sum(w * d) / total),
                "median_weighted": weighted_quantile(d, w, 0.5), "p90_weighted": weighted_quantile(d, w, 0.9)}
    else:
        out |= {k: float("nan") for k in ("rmse_weighted", "mae_weighted", "median_weighted", "p90_weighted")}
    return out


def intensity_accuracy(pred_strength: np.ndarray, pred_matched: np.ndarray, ref_strength: np.ndarray,
                       ref_matched: np.ndarray) -> dict[str, Any]:
    """Munshi et al. Eqs. (1)-(4) in the ``paper_inspired_v1`` reading, for genuine predicted peak strengths.

    ``TP_int`` and ``FP_int`` partition the predicted strength of matched and unmatched predictions. ``FN_int`` is the
    missed share of reference strength, and ``A_int = TP_int / (TP_int + FP_int + FN_int)``. Undefined ratios are NaN
    with a reason. Never pass detector confidence as ``pred_strength``.

    .. code-block:: python

        intensity_accuracy(np.array([6., 3., 1.]), np.array([1, 1, 0], bool), np.array([6., 2., 2.]),
                           np.array([1, 0, 1], bool))["a_int"]   # 0.75
    """
    p, r = check_strengths(pred_strength), check_strengths(ref_strength)
    pm, rm = np.asarray(pred_matched, dtype=bool), np.asarray(ref_matched, dtype=bool)
    reasons = {}
    p_total, r_total = p.sum(), r.sum()
    tp_int = fp_int = fn_int = a_int = float("nan")
    if p_total > 0:
        tp_int, fp_int = float(p[pm].sum() / p_total), float(p[~pm].sum() / p_total)
    else:
        reasons["tp_int"] = reasons["fp_int"] = "no predicted strength"
    if r_total > 0:
        fn_int = float(r[~rm].sum() / r_total)
    else:
        reasons["fn_int"] = "no reference strength"
    if math.isfinite(tp_int) and math.isfinite(fn_int):
        a_int = tp_int / (tp_int + fp_int + fn_int)
    else:
        reasons["a_int"] = "a component is undefined"
    return {"tp_int": tp_int, "fp_int": fp_int, "fn_int": fn_int, "a_int": a_int, "undefined": reasons}


def specification(settings: Mapping[str, Any]) -> dict[str, Any]:
    """The locked metric specification written to ``metric_spec.json`` before any rescored output is read.

    .. code-block:: python

        spec = specification(cfg["stage01"]["metrics"])
    """
    return {
        "version": METRIC_VERSION,
        "settings": dict(settings),
        "strength": {
            "I_ref": ("A7 I_G: max(0, bilinear(B, r, c) - median of the 3..7 px ring) on B = gaussian(dataPots, 0.5). "
                      "dataPots = fftshift(sum over qz of |FFT(Tukey-windowed potential slices)| x Gaussian qz "
                      "filter), a linear amplitude (not squared) whose scale grows with the number of slices, i.e. "
                      "with thickness. A potential-derived peak height, not a calibrated scattered intensity."),
            "units": "arbitrary (dataPots amplitude units)",
            "I_pred": "unavailable: the H0 head predicts center probability only",
            "I_meas": "not measured in Stage 1A (visibility diagnostics are Stage 2)",
            "score": "sigmoid detector confidence; never used as strength",
        },
        "estimands": {"names": list(ESTIMANDS), "primary": PRIMARY_ESTIMAND,
                      "frame_balanced": "weight (t(I_g)/S_i)/n_f over eligible frames (S_i > 0)",
                      "raw_pooled": ("weight t(I_g); exploratory sensitivity, because I_G scale depends on "
                                     "thickness and is not calibrated across frames"),
                      "transforms": list(TRANSFORMS)},
        "precision_policy": ("ordinary pooled count precision over every geometrically scored frame, including "
                             "frames with no eligible strength; only weighted recall uses strength eligibility"),
        "matching": {
            "ranked": ("V2 ranked matcher: candidates by descending score (ties row, col) each take the nearest "
                       "unmatched reference within the inclusive radius (ties: A7 order); defines AP and IR-AP"),
            "operating": "V2 maximum-cardinality then minimum-total-distance assignment at score >= threshold",
            "paper_inspired_v1": ("all pairs within the inclusive radius by distance, then candidate rank, then A7 "
                                  "ordinal; each endpoint used once; at score >= threshold"),
            "units": {"px": "detector pixels", "q": "1/Angstrom (cycles per Angstrom) from per-frame q0 and dq"},
        },
        "metrics": {
            "ap": "V2 pooled non-interpolated ranked AP (count based)",
            "irap": "sum_j P_j (R_j - R_{j-1}) over descending score levels, count precision, weighted recall",
            "wrecall_op": "matched weight / total weight at the operating point (maximum-cardinality matches)",
            "missed_fraction": "1 - wrecall_op",
            "recall_at_p": ("descriptive maximum ranked weighted recall among score levels with count precision >= "
                            "target and positive recall; unavailable when no level reaches it"),
            "final_recall": "ranked weighted recall after every post-NMS candidate (attainable maximum)",
            "strongest_k": "operating-point recall of the min(K, |G|) strongest references per frame, pooled counts",
            "strata": ("operating-point outcomes against all references, then stratified (never rematched): "
                       "within-frame rank deciles, relative strength bins, training absolute I_G quartiles"),
            "localization": ("operating-point matches at 2 px; unweighted and primary-estimand weighted "
                             "RMSE/MAE/median/p90 in px and 1/Angstrom"),
            "a_int": "NOT_APPLICABLE for H0 (no predicted strength); fn_int of the paper_inspired_v1 matcher reported",
            "p_at_100": "V3-derived from the ranked events (not archived for job 62941819)",
        },
        "aggregation": {"bootstrap": "historical whole-family multiplicities (rows 1..2000); row 0 = point estimate",
                        "interval": "2.5th and 97.5th percentiles of defined draws",
                        "composite": "physical challenge = weighted sum of per-condition metrics inside each draw",
                        "seeds": "paired seed differences averaged inside each draw; shared original"},
        "undefined": "NaN with a reason; no zero or one substituted",
    }
