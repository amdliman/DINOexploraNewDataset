"""V2 metric definitions on saved candidate, reference and AP-event tables (CPU, no torch).

The definitions are V1's (``detection.py``): micro F1 from pooled counts; pooled non-interpolated ranked AP at 2 px with
equal scores accumulated as one level; the primary maximum-cardinality matcher for operating points. New here: AP with
whole-family multiplicities (for family resampling), P@k and the within-patch offset of a detector pixel.

.. code-block:: python

    ap = ranked_ap(events["score"].to_numpy(), events["tp"].to_numpy(), n_references)
    share = np.isin(offset_ids(rows, cols), top16).mean()
"""

from collections.abc import Sequence

import numpy as np
import pandas as pd


def micro_f1(tp: float, fp: float, fn: float) -> float:
    """``2TP / (2TP + FP + FN)``; NaN when there are neither predictions nor references.

    .. code-block:: python

        micro_f1(1, 2, 1)   # 0.4
    """
    denominator = 2 * tp + fp + fn
    return float(2 * tp / denominator) if denominator else float("nan")


def ranked_ap(scores: np.ndarray, tp: np.ndarray, n_references: float) -> float:
    """Pooled non-interpolated AP: ``sum_j (R_j - R_{j-1}) P_j`` over descending score levels, ties as one level.

    Returns NaN without references and 0 with references but no events.

    .. code-block:: python

        ranked_ap(np.array([0.9, 0.4], np.float32), np.array([False, True]), 1)   # 0.5
    """
    return weighted_ap(scores, tp, np.ones(len(scores)), n_references)


def weighted_ap(scores: np.ndarray, tp: np.ndarray, weights: np.ndarray, n_references: float) -> float:
    """Ranked AP where each event counts ``weights[i]`` times (a family's multiplicity in a resample).

    Equal to :func:`ranked_ap` on the literally duplicated events; events of weight 0 drop out.

    .. code-block:: python

        weighted_ap(scores, tp, family_weight[event_family], float(refs_per_family @ family_weight))
    """
    if not n_references:
        return float("nan")
    if not len(scores):
        return 0.0
    scores, tp, weights = np.asarray(scores), np.asarray(tp, dtype=bool), np.asarray(weights, dtype=np.float64)
    order = np.argsort(-scores, kind="stable")
    s, t, w = scores[order], tp[order], weights[order]
    cum_tp, cum_fp = np.cumsum(w * t), np.cumsum(w * ~t)
    # One precision/recall point at the end of each score level.
    last = np.r_[s[1:] != s[:-1], True]
    level_tp, level_fp = cum_tp[last], cum_fp[last]
    seen = level_tp + level_fp
    precision = np.divide(level_tp, seen, out=np.zeros_like(level_tp), where=seen > 0)
    recall = level_tp / n_references
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


class LevelAP:
    """Ranked AP of one model under many whole-family weightings, from per-family cumulative counts per score level.

    For family weights ``w`` the pooled cumulative TP/FP at every score level are ``w @ cum_tp`` and ``w @ cum_fp``,
    so a resample needs two small matrix products instead of a re-sort.

    .. code-block:: python

        level = LevelAP(scores, tp, family_index, refs_per_family)
        aps = level.ap(weights)   # (draws,) for weights of shape (draws, families)

    ``tp_levels_only`` keeps only the score levels that hold a TP: recall changes nowhere else, so the AP is the same
    up to the summation order, and continuous scores (one level per candidate) become cheap to resample.
    """

    def __init__(self, scores: np.ndarray, tp: np.ndarray, family: np.ndarray, refs_per_family: np.ndarray,
                 tp_levels_only: bool = False) -> None:
        scores, tp, family = np.asarray(scores), np.asarray(tp, dtype=bool), np.asarray(family)
        order = np.argsort(-scores, kind="stable")
        s, t, f = scores[order], tp[order], family[order]
        # Level index of every event: equal scores share one level.
        level = np.r_[0, np.cumsum(s[1:] != s[:-1])] if len(s) else np.empty(0, np.int64)
        n_levels, n_families = int(level[-1]) + 1 if len(s) else 0, len(refs_per_family)
        counts = np.zeros((2, n_families, n_levels))
        np.add.at(counts, (0, f[t], level[t]), 1.0)
        np.add.at(counts, (1, f[~t], level[~t]), 1.0)
        self.cum = np.cumsum(counts, axis=2)
        if tp_levels_only:
            self.cum = self.cum[:, :, counts[0].sum(axis=0) > 0]
        self.refs = np.asarray(refs_per_family, dtype=np.float64)

    def ap(self, weights: np.ndarray, batch: int = 25) -> np.ndarray:
        """AP for each row of ``weights`` (draws, families).

        .. code-block:: python

            level.ap(np.ones((1, n_families)))   # the point estimate
        """
        weights = np.atleast_2d(np.asarray(weights, dtype=np.float64))
        out = np.empty(len(weights))
        for start in range(0, len(weights), batch):
            w = weights[start:start + batch]
            ctp, cfp = w @ self.cum[0], w @ self.cum[1]
            seen = ctp + cfp
            precision = np.divide(ctp, seen, out=np.zeros_like(ctp), where=seen > 0)
            recall = ctp / (w @ self.refs)[:, None]
            out[start:start + batch] = np.sum(np.diff(recall, axis=1, prepend=0.0) * precision, axis=1)
        return out


def precision_at_k(frame: np.ndarray, rank: np.ndarray, tp: np.ndarray, k: int = 100) -> dict[str, float]:
    """P@k: ranked-matcher TP among the first ``k`` candidates of each frame, over the number of those candidates.

    Frames with fewer than ``k`` candidates contribute all of theirs; ``coverage`` is the share of frames with ``k``.

    .. code-block:: python

        precision_at_k(events["frame_id"].cat.codes, events["rank"], events["tp"], 100)
    """
    frame, rank, tp = np.asarray(frame), np.asarray(rank), np.asarray(tp, dtype=bool)
    first = rank < k
    frames = np.unique(frame)
    per_frame = pd.Series(first).groupby(frame).sum()
    taken = int(first.sum())
    return {"p_at_k": float(tp[first].sum() / taken) if taken else float("nan"), "candidates": taken,
            "frames": len(frames), "coverage": float((per_frame >= k).mean()) if len(frames) else float("nan")}


def offset_ids(rows: np.ndarray, cols: np.ndarray, patch: int = 16) -> np.ndarray:
    """Within-patch offset ``patch * (row mod patch) + (col mod patch)`` of integer detector pixels.

    .. code-block:: python

        offset_ids(np.array([11]), np.array([0]))   # array([176])
    """
    rows, cols = np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64)
    return patch * np.mod(rows, patch) + np.mod(cols, patch)


def reference_offset_ids(rows: np.ndarray, cols: np.ndarray, patch: int = 16) -> np.ndarray:
    """Offsets of subpixel references rounded with ``np.rint`` (half to even).

    .. code-block:: python

        reference_offset_ids(np.array([10.5]), np.array([0.4]))   # row 10 -> 160
    """
    return offset_ids(np.rint(rows).astype(np.int64), np.rint(cols).astype(np.int64), patch)


def top_offsets(counts: np.ndarray, k: int) -> np.ndarray:
    """The ``k`` offsets with the most counts, by descending count then ascending offset ID.

    .. code-block:: python

        top_offsets(np.bincount(ids, minlength=256), 16)
    """
    counts = np.asarray(counts)
    return np.lexsort((np.arange(len(counts)), -counts))[:k]


def primary_sweep(candidates: pd.DataFrame, references: pd.DataFrame, thresholds: Sequence[float],
                  radius_px: float = 2.0) -> pd.DataFrame:
    """Pooled TP/FP/FN and micro P/R/F1 of the primary (maximum-cardinality) matcher at each score threshold.

    ``candidates`` has ``frame_id, row, col, score`` and ``references`` has ``frame_id, row, col``; V1's
    ``detection.match_centers`` defines the matching.

    .. code-block:: python

        primary_sweep(tables["candidates"], tables["references"], [0.4, 0.5, 0.6])
    """
    from dinoexplora_pilot.detection import match_centers

    cand_groups = candidates.groupby("frame_id", observed=True, sort=False).indices
    ref_groups = references.groupby("frame_id", observed=True, sort=False).indices
    found = candidates[["row", "col"]].to_numpy(np.float64)
    score = candidates["score"].to_numpy()
    refs = references[["row", "col"]].to_numpy(np.float64)
    empty = np.empty(0, np.int64)
    totals = {t: [0, 0, 0] for t in thresholds}
    for frame in set(cand_groups) | set(ref_groups):
        c, r = cand_groups.get(frame, empty), ref_groups.get(frame, empty)
        for t in thresholds:
            keep = c[score[c] >= t]
            pi, _, _ = match_centers(found[keep], refs[r], radius_px)
            totals[t][0] += len(pi)
            totals[t][1] += len(keep) - len(pi)
            totals[t][2] += len(r) - len(pi)
    rows = []
    for t, (tp, fp, fn) in totals.items():
        rows.append({"threshold": float(t), "tp": tp, "fp": fp, "fn": fn,
                     "precision": tp / (tp + fp) if tp + fp else float("nan"),
                     "recall": tp / (tp + fn) if tp + fn else float("nan"), "f1": micro_f1(tp, fp, fn)})
    return pd.DataFrame(rows)
