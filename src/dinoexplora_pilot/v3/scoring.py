"""Per-frame matching under every V3 protocol, and per-partition metrics with whole-family draws (CPU, no torch).

One *partition* is one encoder/head on one evaluation condition (525 frames in Stage 1A). For each frame,
:func:`match_frame` keeps V2's decode and matchers unchanged and adds the calibrated q-space and distance-ordered
protocols and the tolerance sweep. :func:`partition_metrics` then turns the concatenated arrays into point estimates,
family draws, strata, curves and localization summaries. The Stage 1A job and the metric fixtures share this code.

.. code-block:: python

    s = Settings.from_config(cfg["stage01"]["metrics"])
    fm = match_frame(found, ref_rc, Calibration(128, 128, 0.02, 0.02), s)
    part = assemble(frames, references, [fm, ...])
    result = partition_metrics(part, n_families=7, multiplicity=weights, s=s, absolute_edges=edges)
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from dinoexplora_pilot.detection import DetectionSettings, candidates, match_centers, ranked_matches
from dinoexplora_pilot.v2.metrics import LevelAP
from dinoexplora_pilot.v3.metrics import (
    ESTIMANDS,
    PRIMARY_ESTIMAND,
    RankedLevels,
    distance_ordered_matches,
    localization,
    ratio_draws,
    reference_weights,
    strength_strata,
    threshold_curve,
    to_q,
)

# Operating-point protocols (score >= threshold), each with its tolerance in its own units.
OPERATING = ("op_px2", "op_q005", "ordered_px2", "ordered_q005")
RANKED = ("px2", "q005")
EMPTY_MATCH = (np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0, np.float64))


@dataclass(frozen=True)
class Settings:
    """Locked Stage 1 metric settings (``stage01.metrics`` of ``configs/pilot_v3.yaml``).

    .. code-block:: python

        s = Settings.from_config(cfg["stage01"]["metrics"])
    """

    threshold: float = 0.5
    tolerance_px: float = 2.0
    tolerance_q: float = 0.05
    sweep_px: tuple[float, ...] = (0.5, 1.0, 2.0, 3.0, 5.0)
    sweep_q: tuple[float, ...] = (0.025, 0.05, 0.075)
    strongest_k: tuple[int, ...] = (5, 10, 20)
    precision_targets: tuple[float, ...] = (0.25, 0.5)
    precision_at_k: int = 100
    relative_edges: tuple[float, ...] = (0.0, 0.01, 0.03, 0.1, 0.3, 1.0)
    rank_bins: int = 10
    strongest_max: float = 0.10
    weakest_min: float = 0.75
    primary: str = PRIMARY_ESTIMAND
    grid: int = 512

    @classmethod
    def from_config(cls, m: Mapping[str, Any]) -> "Settings":
        """Settings from the configuration mapping.

        .. code-block:: python

            Settings.from_config({"operating_threshold": 0.5, ...})
        """
        return cls(float(m["operating_threshold"]), float(m["tolerance_px"]), float(m["tolerance_q_inv_A"]),
                   tuple(map(float, m["sweep_px"])), tuple(map(float, m["sweep_q_inv_A"])),
                   tuple(map(int, m["strongest_k"])), tuple(map(float, m["precision_targets"])),
                   int(m["precision_at_k"]), tuple(map(float, m["relative_strength_edges"])), int(m["rank_bins"]),
                   float(m["strongest_group_max_percentile"]), float(m["weakest_group_min_percentile"]),
                   str(m["primary_estimand"]), int(m["threshold_grid"]))

    def sweep(self) -> list[tuple[str, str, float]]:
        """Sweep rows ``(label, unit, radius)``.

        .. code-block:: python

            s.sweep()[0]   # ('px0.5', 'px', 0.5)
        """
        return [(f"px{r:g}", "px", r) for r in self.sweep_px] + [(f"q{r:g}", "q", r) for r in self.sweep_q]


@dataclass(frozen=True)
class Calibration:
    """Per-frame reciprocal calibration: origin pixel and spacing per detector axis (1/Å per pixel).

    .. code-block:: python

        Calibration(128, 128, 0.02, 0.02).q(np.array([[130.0, 128.0]]))   # [[0.04, 0.0]]
    """

    q0_row: float
    q0_col: float
    dq_row: float
    dq_col: float

    def q(self, rc: np.ndarray) -> np.ndarray:
        """``(qx, qy)`` of ``(row, col)`` points.

        .. code-block:: python

            cal.q(found[:, :2])
        """
        rc = np.asarray(rc, dtype=np.float64).reshape(-1, 2)
        return to_q(rc[:, 0], rc[:, 1], self.q0_row, self.q0_col, self.dq_row, self.dq_col)


@dataclass
class FrameMatches:
    """One frame's post-NMS candidates and the matches of every protocol.

    Attributes
    ----------
    found : np.ndarray
        ``(n, 3)`` row, col, score in V2 priority order (rank = position).
    n_primary : int
        Candidates with score >= threshold (a prefix).
    ranked : dict[str, tuple[np.ndarray, np.ndarray]]
        Per tolerance (``px2``, ``q005``): matched reference index (-1 for an FP) and distance, per candidate.
    operating : dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]
        Per protocol in :data:`OPERATING`: prediction ranks, reference indices, distances (protocol units).
    sweep : dict[str, np.ndarray]
        Per sweep label: reference indices matched by the maximum-cardinality matcher at that radius.

    .. code-block:: python

        fm.operating["op_px2"][1]   # matched A7 ordinals
    """

    found: np.ndarray
    n_primary: int
    ranked: dict[str, tuple[np.ndarray, np.ndarray]]
    operating: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]
    sweep: dict[str, np.ndarray] = field(default_factory=dict)


def match_frame(found: np.ndarray, ref_rc: np.ndarray, cal: Calibration, s: Settings) -> FrameMatches:
    """Match one frame's candidates to its accepted A7 centers under every protocol.

    The ``px2`` ranked and ``op_px2`` matches call V2's own functions with V2's arguments (historical parity). The q
    protocols use the same matchers on calibrated coordinates with the 0.05 Å⁻¹ gate.

    .. code-block:: python

        fm = match_frame(candidates(heat, mask), refs[["row", "col"]].to_numpy(), cal, s)
    """
    found = np.asarray(found, dtype=np.float64).reshape(-1, 3)
    ref_rc = np.asarray(ref_rc, dtype=np.float64).reshape(-1, 2)
    n_primary = int(np.count_nonzero(found[:, 2] >= s.threshold))
    if np.any(found[:n_primary, 2] < s.threshold):
        raise ValueError("candidates are not in descending-score order")
    cand_q, ref_q = cal.q(found[:, :2]), cal.q(ref_rc)
    primary_rc, primary_q = found[:n_primary, :2], cand_q[:n_primary]
    ranked = {"px2": ranked_matches(found[:, :2], ref_rc, s.tolerance_px),
              "q005": ranked_matches(cand_q, ref_q, s.tolerance_q)}
    operating = {"op_px2": match_centers(primary_rc, ref_rc, s.tolerance_px),
                 "op_q005": match_centers(primary_q, ref_q, s.tolerance_q)}
    operating["ordered_px2"] = distance_ordered_matches(primary_rc, ref_rc, s.tolerance_px)
    operating["ordered_q005"] = distance_ordered_matches(primary_q, ref_q, s.tolerance_q)
    sweep = {}
    for label, unit, radius in s.sweep():
        if unit == "px" and radius == s.tolerance_px:
            sweep[label] = operating["op_px2"][1]
        elif unit == "q" and radius == s.tolerance_q:
            sweep[label] = operating["op_q005"][1]
        else:
            pred, ref = (primary_rc, ref_rc) if unit == "px" else (primary_q, ref_q)
            sweep[label] = match_centers(pred, ref, radius)[1]
    return FrameMatches(found, n_primary, ranked, operating, sweep)


def process_frame(task: tuple[np.ndarray, np.ndarray, np.ndarray, Calibration, DetectionSettings, Settings]
                  ) -> FrameMatches:
    """Worker entry: V2 decode of one heatmap (every eligible post-NMS maximum), then :func:`match_frame`.

    .. code-block:: python

        fm = process_frame((heat, geometric_mask(alpha), ref_rc, cal, run.ctx.decode, s))
    """
    heat, mask, ref_rc, cal, decode, s = task
    return match_frame(candidates(heat, mask, decode), ref_rc, cal, s)


# ---------------------------------------------------------------------------------------------------------------------
# One partition
# ---------------------------------------------------------------------------------------------------------------------


@dataclass
class Partition:
    """Concatenated arrays of one partition (frames in scoring order, references grouped by frame in A7 order).

    ``frames`` needs ``family_index`` and ``nominal_alpha_mrad``; ``references`` needs ``frame_index``, ``ordinal``,
    ``I_ref`` and ``absolute_bin``. Reference indices in the event/match arrays are global row positions in
    ``references``.

    .. code-block:: python

        part = assemble(frames, references, matches)
    """

    frames: pd.DataFrame
    references: pd.DataFrame
    events: pd.DataFrame
    operating: dict[str, pd.DataFrame]
    sweep: dict[str, np.ndarray]
    n_primary: np.ndarray


def assemble(frames: pd.DataFrame, references: pd.DataFrame, matches: Sequence[FrameMatches],
             score_dtype: type = np.float32) -> Partition:
    """Concatenate per-frame matches; frame-local reference indices become global reference rows.

    ``score_dtype`` restores the archive's score precision (float32 for the physical-transfer replay, float64 for
    the Stage 5 and head-study exports), so tied score levels match the historical AP.

    Raises
    ------
    ValueError
        If the frames and matches differ in number, or the references are not grouped by frame in A7 order.

    .. code-block:: python

        part = assemble(frames, references, [process_frame(t) for t in tasks])
    """
    if len(frames) != len(matches):
        raise ValueError("one FrameMatches per frame is required")
    ref_frame = references["frame_index"].to_numpy(np.int64)
    counts = np.bincount(ref_frame, minlength=len(frames))
    offset = np.r_[0, np.cumsum(counts)[:-1]]
    expected_frame = np.repeat(np.arange(len(frames)), counts)
    if not (np.array_equal(ref_frame, expected_frame)
            and np.array_equal(references["ordinal"].to_numpy(np.int64),
                               np.arange(len(ref_frame)) - offset[ref_frame])):
        raise ValueError("references must be grouped by frame (scoring order) with consecutive A7 ordinals")

    def to_global(i: int, local: np.ndarray) -> np.ndarray:
        local = np.asarray(local, dtype=np.int64)
        return np.where(local >= 0, local + offset[i], -1)

    n = np.array([len(m.found) for m in matches], dtype=np.int64)
    frame = np.repeat(np.arange(len(frames)), n)
    found = np.concatenate([m.found for m in matches]) if n.sum() else np.empty((0, 3))
    events = {"frame_index": frame, "rank": np.concatenate([np.arange(k) for k in n]) if n.sum() else frame,
              "row": found[:, 0], "col": found[:, 1], "score": found[:, 2].astype(score_dtype),
              "primary": np.concatenate([np.arange(k) < m.n_primary for k, m in zip(n, matches, strict=True)])
              if n.sum() else np.empty(0, bool)}
    for tol in RANKED:
        events[f"ref_{tol}"] = np.concatenate([to_global(i, m.ranked[tol][0]) for i, m in enumerate(matches)]) \
            if n.sum() else np.empty(0, np.int64)
        events[f"dist_{tol}"] = np.concatenate([m.ranked[tol][1] for m in matches]) if n.sum() else np.empty(0)
    operating = {}
    for protocol in OPERATING:
        parts = [m.operating[protocol] for m in matches]
        operating[protocol] = pd.DataFrame({
            "frame_index": np.repeat(np.arange(len(frames)), [len(p[0]) for p in parts]),
            "rank": np.concatenate([p[0] for p in parts]).astype(np.int64),
            "ref": np.concatenate([to_global(i, p[1]) for i, p in enumerate(parts)]).astype(np.int64),
            "distance": np.concatenate([p[2] for p in parts]).astype(np.float64)})
    sweep = {}
    for label in matches[0].sweep if matches else ():
        flag = np.zeros(len(references), bool)
        flag[np.concatenate([to_global(i, m.sweep[label]) for i, m in enumerate(matches)])] = True
        sweep[label] = flag
    return Partition(frames.reset_index(drop=True), references.reset_index(drop=True), pd.DataFrame(events),
                     operating, sweep, np.array([m.n_primary for m in matches], dtype=np.int64))


@dataclass
class PartitionResult:
    """Point estimates, per-draw arrays and descriptive tables of one partition.

    Attributes
    ----------
    point : dict[str, Any]
        Every scalar metric (row 0 of the draws, plus point-only summaries and counts).
    draws : dict[str, np.ndarray]
        ``(draws,)`` arrays of the resampled metrics (row 0 = every family once).
    families : pd.DataFrame
        Per-family values of the resampled metrics.
    strata, curve, localization, sweep : pd.DataFrame
        Recall by strength stratum and angle; threshold curve; matched-error summaries; tolerance sweep.

    .. code-block:: python

        result.point["irap_px2__frame_balanced__linear"], result.draws["ap_px2"][1:]
    """

    point: dict[str, Any]
    draws: dict[str, np.ndarray]
    families: pd.DataFrame
    strata: pd.DataFrame
    curve: pd.DataFrame
    localization: pd.DataFrame
    sweep: pd.DataFrame


def partition_metrics(part: Partition, n_families: int, multiplicity: np.ndarray, s: Settings,
                      absolute_edges: np.ndarray) -> PartitionResult:
    """All Stage 1 metrics of one partition (definitions in :mod:`dinoexplora_pilot.v3.metrics`).

    Parameters
    ----------
    part : Partition
        Assembled arrays.
    n_families : int
        Number of families (``frames.family_index`` lies in ``[0, n_families)``).
    multiplicity : np.ndarray
        ``(draws, n_families)`` whole-family multiplicities; row 0 must be all ones.
    s : Settings
        Locked metric settings.
    absolute_edges : np.ndarray
        Training-defined absolute ``I_G`` bin edges (V1 quartiles).

    .. code-block:: python

        result = partition_metrics(part, 7, weights, s, run.ctx.inputs.edges)
    """
    m = np.atleast_2d(np.asarray(multiplicity, dtype=np.float64))
    if not np.all(m[0] == 1):
        raise ValueError("row 0 of the multiplicities must be the point estimate (all ones)")
    eye = np.eye(n_families)
    mm = np.vstack([m, eye])
    split = len(m)
    fam_of_frame = part.frames["family_index"].to_numpy(np.int64)
    refs, events = part.references, part.events
    ref_frame = refs["frame_index"].to_numpy(np.int64)
    ref_family = fam_of_frame[ref_frame]
    strength = refs["I_ref"].to_numpy(np.float64)
    weights = {e: reference_weights(strength, ref_frame, fam_of_frame, n_families, e) for e in ESTIMANDS}
    ref_counts = np.bincount(ref_family, minlength=n_families).astype(np.float64)
    frames_per_family = np.bincount(fam_of_frame, minlength=n_families).astype(np.float64)
    ev_frame = events["frame_index"].to_numpy(np.int64)
    ev_family = fam_of_frame[ev_frame]
    score = events["score"].to_numpy()
    out: dict[str, np.ndarray] = {}

    # Ranked curves: count AP by V2's LevelAP, IR-AP and curve summaries by RankedLevels, from identical match flags.
    for tol in RANKED:
        ref_index = events[f"ref_{tol}"].to_numpy(np.int64)
        tp = ref_index >= 0
        # V2's LevelAP returns 0 when a resample has no references; V3 reports that AP as undefined.
        ap = LevelAP(score, tp, ev_family, ref_counts, tp_levels_only=True).ap(mm)
        out[f"ap_{tol}"] = np.where(mm @ ref_counts > 0, ap, np.nan)
        estimands = ESTIMANDS if tol == "px2" else (s.primary, "raw_pooled__linear")
        gains = {e: _gather(weights[e].weight, ref_index) for e in estimands}
        levels = RankedLevels(score, tp, ev_family, n_families, gains, {e: weights[e].family_total for e in estimands})
        for key, value in levels.evaluate(mm, s.precision_targets).items():
            name, _, estimand = key.partition("__")
            out[f"{name}_{tol}__{estimand}"] = value
        if tol == "px2":
            first = events["rank"].to_numpy() < s.precision_at_k
            hits = np.bincount(ev_family[first], weights=tp[first].astype(np.float64), minlength=n_families)
            out[f"p_at_{s.precision_at_k}_{tol}"] = ratio_draws(hits, np.bincount(ev_family[first],
                                                                                  minlength=n_families), mm)
            grid = np.linspace(0.0, 1.0, s.grid + 1)
            curve = threshold_curve(score, tp, {e: gains[e] for e in (s.primary, "raw_pooled__linear")},
                                    {e: weights[e].family_total.sum() for e in (s.primary, "raw_pooled__linear")},
                                    grid, len(refs))
    predictions = np.bincount(fam_of_frame, weights=part.n_primary.astype(np.float64), minlength=n_families)

    # Operating point: fixed reference outcomes per protocol, then stratified without rematching.
    strata = strength_strata(strength, ref_frame, s.rank_bins, s.relative_edges, s.strongest_max, s.weakest_min)
    matched = {}
    for protocol, table in part.operating.items():
        flag = np.zeros(len(refs), bool)
        flag[table["ref"].to_numpy(np.int64)] = True
        matched[protocol] = flag
        tp_f = np.bincount(ref_family[flag], minlength=n_families).astype(np.float64)
        fp_f, fn_f = predictions - tp_f, ref_counts - tp_f
        out[f"recall_{protocol}"] = ratio_draws(tp_f, ref_counts, mm)
        out[f"precision_{protocol}"] = ratio_draws(tp_f, predictions, mm)
        out[f"f1_{protocol}"] = ratio_draws(2 * tp_f, 2 * tp_f + fp_f + fn_f, mm)
        out[f"fp_per_frame_{protocol}"] = ratio_draws(fp_f, frames_per_family, mm)
        for e in ESTIMANDS if protocol == "op_px2" else (s.primary, "raw_pooled__linear"):
            num = np.bincount(ref_family, weights=weights[e].weight * flag, minlength=n_families)
            out[f"wrecall_{protocol}__{e}"] = ratio_draws(num, weights[e].family_total, mm)
    op = matched["op_px2"]
    groups = {f"recall_top{k}_op_px2": strata.top_k(k) for k in s.strongest_k}
    groups |= {"recall_strongest_group_op_px2": strata.strongest, "recall_weakest_group_op_px2": strata.weakest}
    for name, member in groups.items():
        out[name] = ratio_draws(np.bincount(ref_family[member & op], minlength=n_families),
                                np.bincount(ref_family[member], minlength=n_families), mm)

    draws = {k: v[:split] for k, v in out.items()}
    families = pd.DataFrame({k: v[split:] for k, v in out.items()}).assign(family_index=np.arange(n_families))
    point: dict[str, Any] = {k: float(v[0]) for k, v in draws.items()}
    point |= _counts(part, weights, strength, s)
    point |= _paper_fn(part, matched, weights, strength, ref_frame, fam_of_frame)
    point |= _frame_means(matched["op_px2"], weights[s.primary], strength, ref_frame, fam_of_frame)
    point["a_int"] = None
    point["a_int_status"] = "NOT_APPLICABLE: H0 predicts center probability, not peak strength"
    tables = _tables(part, strata, matched, weights, strength, s, absolute_edges, curve)
    return PartitionResult(point, draws, families, *tables)


def _gather(weight: np.ndarray, ref_index: np.ndarray) -> np.ndarray:
    """The matched reference's weight for each ranked event, 0 for a false positive."""
    gain = np.zeros(len(ref_index))
    hit = ref_index >= 0
    gain[hit] = weight[ref_index[hit]]
    return gain


def _counts(part: Partition, weights: Mapping[str, Any], strength: np.ndarray, s: Settings) -> dict[str, Any]:
    flag = np.zeros(len(part.references), bool)
    flag[part.operating["op_px2"]["ref"].to_numpy(np.int64)] = True
    tp = int(flag.sum())
    n_pred = int(part.n_primary.sum())
    primary = weights[s.primary]
    return {"frames": len(part.frames), "references": len(part.references), "candidates": len(part.events),
            "predictions": n_pred, "tp_op_px2": tp, "fp_op_px2": n_pred - tp, "fn_op_px2": len(flag) - tp,
            "ranked_tp_px2": int((part.events["ref_px2"] >= 0).sum()),
            "zero_strength_references": int(np.sum(strength == 0)),
            "frames_without_references": int(np.sum(np.bincount(part.references["frame_index"],
                                                                minlength=len(part.frames)) == 0)),
            "frames_ineligible": int(np.sum(~primary.frame_eligible)),
            "families_without_eligible_frames": int(np.sum(primary.family_total == 0))}


def _paper_fn(part: Partition, matched: Mapping[str, np.ndarray], weights: Mapping[str, Any], strength: np.ndarray,
              ref_frame: np.ndarray, fam_of_frame: np.ndarray) -> dict[str, Any]:
    """Reference-side FN_int of the distance-ordered matcher: pooled, per-frame mean and family macro."""
    out = {}
    for protocol in ("ordered_q005", "ordered_px2"):
        missed = ~matched[protocol]
        total = strength.sum()
        out[f"fn_int_{protocol}__pooled"] = float(strength[missed].sum() / total) if total > 0 else float("nan")
        frame_total = np.bincount(ref_frame, weights=strength, minlength=len(fam_of_frame))
        frame_missed = np.bincount(ref_frame, weights=strength * missed, minlength=len(fam_of_frame))
        ok = frame_total > 0
        per_frame = frame_missed[ok] / frame_total[ok]
        out[f"fn_int_{protocol}__frame_mean"] = float(per_frame.mean()) if ok.any() else float("nan")
        fam = fam_of_frame[ok]
        out[f"fn_int_{protocol}__family_macro"] = float(np.mean([per_frame[fam == f].mean() for f in np.unique(fam)])) \
            if ok.any() else float("nan")
    return out


def _frame_means(flag: np.ndarray, primary: Any, strength: np.ndarray, ref_frame: np.ndarray,
                 fam_of_frame: np.ndarray) -> dict[str, Any]:
    """Unbalanced mean per-frame linear recall over eligible frames (the family macro equals the primary estimand)."""
    num = np.bincount(ref_frame, weights=strength * flag, minlength=len(fam_of_frame))
    ok = primary.frame_eligible
    return {"wrecall_op_px2__frame_mean": float(np.mean(num[ok] / primary.frame_total[ok])) if ok.any()
            else float("nan")}


def _tables(part: Partition, strata: Any, matched: Mapping[str, np.ndarray], weights: Mapping[str, Any],
            strength: np.ndarray, s: Settings, absolute_edges: np.ndarray, curve: Mapping[str, np.ndarray]
            ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    refs = part.references
    ref_frame = refs["frame_index"].to_numpy(np.int64)
    angle = part.frames["nominal_alpha_mrad"].to_numpy()[ref_frame]
    w = weights[s.primary].weight
    flag = matched["op_px2"]
    absolute = np.searchsorted(np.asarray(absolute_edges, dtype=np.float64), strength, side="right")
    rows = []
    for stratification, values in (("rank_decile", strata.rank_bin), ("relative_strength", strata.relative_bin),
                                   ("absolute_quartile", absolute)):
        for a in ["all", *sorted(np.unique(angle).tolist())]:
            sel = np.ones(len(refs), bool) if a == "all" else angle == a
            total_w = w[sel].sum()
            for b in sorted(np.unique(values[sel]).tolist()):
                member = sel & (values == b)
                n, hit = int(member.sum()), int((member & flag).sum())
                rows.append({"stratification": stratification, "angle_mrad": a, "bin": int(b), "references": n,
                             "matched": hit, "missed": n - hit, "recall": hit / n if n else float("nan"),
                             "weight": float(w[member].sum()), "weight_missed": float(w[member & ~flag].sum()),
                             "share_of_missed_weight": float(w[member & ~flag].sum() / w[sel & ~flag].sum())
                             if w[sel & ~flag].sum() > 0 else float("nan"),
                             "weighted_recall": float(w[member & flag].sum() / w[member].sum())
                             if w[member].sum() > 0 else float("nan"),
                             "share_of_weight": float(w[member].sum() / total_w) if total_w > 0 else float("nan")})
    strata_table = pd.DataFrame(rows)
    loc_rows = []
    for protocol, table in part.operating.items():
        ri = table["ref"].to_numpy(np.int64)
        d = table["distance"].to_numpy(np.float64)
        unit = "q_inv_A" if protocol.endswith("q005") else "px"
        fraction = float(w[ri].sum() / w.sum()) if w.sum() > 0 else float("nan")
        loc_rows.append({"protocol": protocol, "unit": unit, **localization(d, w[ri]),
                         "matched_weight_fraction": fraction})
        # The same matched pairs in the other unit, through each frame's calibration.
        other = _convert(part, table, to_q=unit == "px")
        loc_rows.append({"protocol": protocol, "unit": "q_inv_A" if unit == "px" else "px",
                         **localization(other, w[ri]), "matched_weight_fraction": fraction})
    sweep_rows = []
    for label, unit, radius in s.sweep():
        hit = part.sweep[label]
        sweep_rows.append({"label": label, "unit": "q_inv_A" if unit == "q" else "px", "radius": radius,
                           "recall": float(hit.mean()) if len(hit) else float("nan"),
                           "weighted_recall": float(w[hit].sum() / w.sum()) if w.sum() > 0 else float("nan")})
    return strata_table, pd.DataFrame(curve), pd.DataFrame(loc_rows), pd.DataFrame(sweep_rows)


def _convert(part: Partition, table: pd.DataFrame, to_q: bool) -> np.ndarray:
    """Distances of matched pairs re-expressed in the other unit using each frame's calibration."""
    frames, refs, events = part.frames, part.references, part.events
    if not len(table):
        return np.empty(0)
    fi = table["frame_index"].to_numpy(np.int64)
    rank = table["rank"].to_numpy(np.int64)
    start = np.r_[0, np.cumsum(np.bincount(events["frame_index"], minlength=len(frames)))[:-1]]
    cand = events.iloc[start[fi] + rank]
    ref = refs.iloc[table["ref"].to_numpy(np.int64)]
    dr = cand["row"].to_numpy() - ref["row"].to_numpy()
    dc = cand["col"].to_numpy() - ref["col"].to_numpy()
    if to_q:
        return np.hypot(dr * frames["dq_row"].to_numpy()[fi], dc * frames["dq_col"].to_numpy()[fi])
    return np.hypot(dr, dc)
