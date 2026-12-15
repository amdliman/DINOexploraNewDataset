"""Decode detector heatmaps, match candidates to A7 centers, pool micro metrics and ranked AP, and export them.

Ported from ``17_DINOexplora/src/explora4d/detection.py`` (SHA-256 ``8fe4bda6281e787c…``): ``DetectionSettings``,
``decode_centers`` and ``match_centers`` are unchanged in behaviour, and the micro-count definitions are kept. New in this
project:

- every eligible local maximum that survives NMS is exported, down to the lowest score (:func:`candidates`). The
  primary predictions at the 0.5 threshold are exactly the prefix of that list with score >= 0.5;
- the ranked-AP matcher (:func:`ranked_matches`) and the pooled, non-interpolated AP (:func:`ranked_ap`);
- the complete evaluation tables as Zstandard Parquet (:func:`write_exports`). :func:`metrics_from_tables` recomputes
  every metric from them.

Coordinates are detector pixels ``(row, col)``: predictions at integer pixel centers, A7 references subpixel.

.. code-block:: python

    found = candidates(heatmap, geometric_mask(alpha_eff), settings)       # (n, 3): row, col, score
    scored = score_frame(frame_id, found, references, settings)
    tables = export_tables(frames, [scored, ...])
    write_exports(tables, directory)
"""

import hashlib
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from scipy.ndimage import label
from scipy.sparse import coo_array
from scipy.sparse.csgraph import min_weight_full_bipartite_matching
from scipy.spatial import cKDTree
from skimage.morphology import local_maxima

TABLES = ("frames", "candidates", "references", "matches", "ap_events", "pr_curve")
AP_PROTOCOL = ("all eligible post-NMS local maxima, any score; per frame in descending score (ties: row, then col), "
               "each matched to the nearest unmatched A7 center within the match radius (equal distances: A7 order); "
               "events pooled over frames, equal scores accumulated as one level; AP = sum_j (R_j - R_{j-1}) P_j "
               "over descending score levels from R_0 = 0, recall denominator = all accepted references; 0 with "
               "references and no predictions, undefined without references")


@dataclass(frozen=True)
class DetectionSettings:
    """Decoding threshold, NMS radius and matching radius in detector pixels.

    .. code-block:: python

        settings = DetectionSettings(score_threshold=0.5, nms_radius_px=3.0, match_radius_px=2.0)
    """

    score_threshold: float = 0.5
    nms_radius_px: float = 3.0
    match_radius_px: float = 2.0

    def __post_init__(self) -> None:
        if not 0 <= self.score_threshold <= 1:
            raise ValueError("Expected a finite score threshold in [0,1]")
        if not all(math.isfinite(r) and r >= 0 for r in (self.nms_radius_px, self.match_radius_px)):
            raise ValueError("Expected finite nonnegative radii in detector pixels")

    def protocol(self) -> dict[str, Any]:
        """The decoding, matching and ranking rules as recorded in the probe protocol.

        .. code-block:: python

            DetectionSettings().protocol()["matching"]
        """
        return {
            **asdict(self),
            "coordinates": "(row,col) detector pixel centers, subpixel A7 references",
            "geometry": "A7 geometric beam and edge cuts at the view's effective alpha before local maxima and NMS",
            "maxima": "3x3, inclusive threshold, first row then column of each 8-connected maximum plateau",
            "nms": "descending score then row then column, suppress strictly inside Euclidean radius",
            "matching": "inclusive Euclidean gate, maximum cardinality then minimum total distance",
            "candidates": "every eligible post-NMS local maximum (threshold 0); primary = score >= score_threshold",
            "ranked_ap": AP_PROTOCOL,
        }


def decode_centers(heatmap: np.ndarray, geometry: np.ndarray, settings: DetectionSettings = DetectionSettings(),
                   threshold: float | None = None) -> np.ndarray:
    """Local maxima at or above the threshold after NMS, as ``(row, col, score)`` in descending-score priority order.

    Geometry comes solely from acquisition metadata: ineligible pixels are set below every score before the maxima are
    found, so they can neither be candidates nor suppress one.

    Raises
    ------
    ValueError
        On a heatmap that is not 2-D with finite values in [0, 1], or a geometry that is not a matching Boolean array.

    .. code-block:: python

        predictions = decode_centers(heatmap, geometric_mask(2.0))   # score >= 0.5
    """
    heatmap, geometry = np.asarray(heatmap), np.asarray(geometry)
    threshold = settings.score_threshold if threshold is None else threshold
    if heatmap.ndim != 2 or geometry.shape != heatmap.shape or geometry.dtype != np.bool_:
        raise ValueError("Expected a 2-D heatmap and a matching Boolean geometry")
    if not np.isfinite(heatmap).all() or np.any((heatmap < 0) | (heatmap > 1)):
        raise ValueError("Expected finite sigmoid heatmap values in [0,1]")
    # Padding also defines the exterior for a flat heatmap occupying the whole eligible field.
    field = np.pad(np.where(geometry, heatmap, -1.0), 1, constant_values=-1.0)
    maxima = local_maxima(field, connectivity=2)[1:-1, 1:-1] & geometry & (heatmap >= threshold)
    components, n = label(maxima, structure=np.ones((3, 3), bool))
    if not n:
        return np.empty((0, 3), dtype=np.float64)
    # One representative per plateau: its first pixel in row-major order.
    sites = np.flatnonzero(maxima)
    _, first = np.unique(components.ravel()[sites], return_index=True)
    rows, cols = np.unravel_index(sites[first], heatmap.shape)
    scores = heatmap[rows, cols].astype(np.float64)
    order = np.lexsort((cols, rows, -scores))
    radius = settings.nms_radius_px
    h, w = heatmap.shape
    dy, dx = min(h - 1, math.ceil(radius)), min(w - 1, math.ceil(radius))
    yy, xx = np.ogrid[-dy:dy + 1, -dx:dx + 1]
    suppress = np.hypot(yy, xx) < radius
    blocked = np.zeros((h + 2 * dy, w + 2 * dx), bool)
    kept = []
    for i in order:
        r, c = rows[i], cols[i]
        if not blocked[r + dy, c + dx]:
            kept.append((r, c, scores[i]))
            blocked[r:r + 2 * dy + 1, c:c + 2 * dx + 1] |= suppress
    return np.array(kept, dtype=np.float64)


def candidates(heatmap: np.ndarray, geometry: np.ndarray, settings: DetectionSettings = DetectionSettings()
               ) -> np.ndarray:
    """Every eligible post-NMS local maximum, down to the lowest score (threshold 0), in priority order.

    The primary predictions at ``settings.score_threshold`` are the prefix with ``score >= threshold``: candidates at
    or above the threshold are visited first by the greedy NMS, and lower ones can never suppress them.

    .. code-block:: python

        found = candidates(heatmap, geometry)
        primary = found[found[:, 2] >= 0.5]
    """
    return decode_centers(heatmap, geometry, settings, threshold=0.0)


def _points(value: Any) -> np.ndarray:
    points = np.asarray(value, dtype=np.float64)
    if points.shape == (0,):
        return points.reshape(0, 2)
    if points.ndim != 2 or points.shape[1] != 2 or not np.isfinite(points).all():
        raise ValueError("Expected finite (row,col) centers")
    return points


def match_centers(predictions: Any, references: Any, radius_px: float = 2.0
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Primary matcher: maximum one-to-one cardinality within the radius, then minimum total distance.

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        Aligned prediction indices (ascending), reference indices and Euclidean distances in pixels.

    .. code-block:: python

        pi, ri, d = match_centers([(10, 11), (11, 10), (40, 40)], [(10, 10), (10, 20)])   # one match
    """
    pred, ref = _points(predictions), _points(references)
    if not math.isfinite(radius_px) or radius_px < 0:
        raise ValueError("Expected a finite nonnegative matching radius")
    # Assign each reference either an allowed prediction or its own dummy column.
    edges = cKDTree(ref).sparse_distance_matrix(cKDTree(pred), math.nextafter(radius_px, math.inf),
                                                output_type="coo_matrix")
    distances = np.hypot(*(ref[edges.row] - pred[edges.col]).T)
    within = distances <= radius_px
    distances = distances[within]
    if not len(distances):
        return np.empty(0, int), np.empty(0, int), np.empty(0, np.float64)
    # One extra unmatched reference costs more than the entire distance budget of any real assignment.
    # The sparse solver treats zero weights as absent. A positive offset retains coincident centers.
    dummy = np.arange(len(ref))
    penalty = (min(len(ref), len(pred)) + 1) * max(1.0, float(distances.max()))
    costs = coo_array(
        (np.r_[distances + np.finfo(np.float64).tiny, np.full(len(ref), penalty)],
         (np.r_[edges.row[within], dummy], np.r_[edges.col[within], len(pred) + dummy])),
        shape=(len(ref), len(pred) + len(ref)),
    ).tocsr()
    ri, pi = min_weight_full_bipartite_matching(costs)
    real = pi < len(pred)
    pi, ri = pi[real], ri[real]
    order = np.argsort(pi)
    pi, ri = pi[order], ri[order]
    return pi, ri, np.hypot(*(pred[pi] - ref[ri]).T)


def ranked_matches(predictions: Any, references: Any, radius_px: float = 2.0) -> tuple[np.ndarray, np.ndarray]:
    """Ranked-AP matcher: predictions in the given (descending-score) order each take the nearest unmatched reference.

    Equal distances go to the earlier reference (A7 order).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        For each prediction, the matched reference index (-1 for a false positive) and the distance (NaN if none).

    .. code-block:: python

        ref_index, distance = ranked_matches(found[:, :2], references)
    """
    pred, ref = _points(predictions), _points(references)
    ref_index = np.full(len(pred), -1, dtype=np.int64)
    distance = np.full(len(pred), np.nan)
    if not len(pred) or not len(ref):
        return ref_index, distance
    edges = cKDTree(pred).sparse_distance_matrix(cKDTree(ref), math.nextafter(radius_px, math.inf),
                                                 output_type="coo_matrix")
    d = np.hypot(*(pred[edges.row] - ref[edges.col]).T)
    keep = d <= radius_px
    p, r, d = edges.row[keep], edges.col[keep], d[keep]
    order = np.lexsort((r, d, p))
    taken: set[int] = set()
    # Pairs are visited prediction by prediction, nearest (then earliest) reference first.
    for pi, ri, di in zip(p[order].tolist(), r[order].tolist(), d[order].tolist(), strict=True):
        if ref_index[pi] < 0 and ri not in taken:
            ref_index[pi], distance[pi] = ri, di
            taken.add(ri)
    return ref_index, distance


def micro(tp: int, fp: int, fn: int) -> dict[str, Any]:
    """Micro precision, recall and ``F1 = 2TP / (2TP + FP + FN)``, with the reason for every undefined value.

    .. code-block:: python

        assert micro(1, 2, 1)["f1"] == 0.4
    """
    undefined = {}

    def ratio(name: str, numerator: int, denominator: int, reason: str) -> float | None:
        if denominator:
            return numerator / denominator
        undefined[name] = reason
        return None

    return {"tp": int(tp), "fp": int(fp), "fn": int(fn),
            "precision": ratio("precision", tp, tp + fp, "no predictions"),
            "recall": ratio("recall", tp, tp + fn, "no accepted references"),
            "f1": ratio("f1", 2 * tp, 2 * tp + fp + fn, "no predictions or accepted references"),
            "undefined": undefined}


def ranked_ap(scores: np.ndarray, tp: np.ndarray, n_references: int) -> tuple[float | None, pd.DataFrame, str]:
    """Pooled non-interpolated AP over descending score levels, and the full-resolution PR curve.

    Returns
    -------
    tuple[float | None, pd.DataFrame, str]
        AP (None if there are no references), one PR row per score level (score, cumulative TP and FP, precision,
        recall) and the reason AP is undefined ('' otherwise).

    .. code-block:: python

        ap, curve, _ = ranked_ap(np.array([0.9, 0.4], np.float32), np.array([False, True]), 1)   # 0.5
    """
    scores, tp = np.asarray(scores), np.asarray(tp, dtype=bool)
    columns = {"score": scores.dtype, "tp": np.int64, "fp": np.int64, "precision": np.float64, "recall": np.float64}
    if n_references == 0:
        return None, pd.DataFrame({k: np.empty(0, v) for k, v in columns.items()}), "no accepted references"
    if not len(scores):
        return 0.0, pd.DataFrame({k: np.empty(0, v) for k, v in columns.items()}), ""
    order = np.argsort(-scores, kind="stable")
    s, t = scores[order], tp[order]
    cum_tp, cum_fp = np.cumsum(t), np.cumsum(~t)
    # Accumulate equal scores together: one PR point at the end of each score level.
    last = np.r_[s[1:] != s[:-1], True]
    level_tp, level_fp = cum_tp[last], cum_fp[last]
    precision = level_tp / (level_tp + level_fp)
    recall = level_tp / n_references
    ap = float(np.sum(np.diff(np.r_[0.0, recall]) * precision))
    curve = pd.DataFrame({"score": s[last], "tp": level_tp.astype(np.int64), "fp": level_fp.astype(np.int64),
                          "precision": precision, "recall": recall})
    return ap, curve, ""


# ---------------------------------------------------------------------------------------------------------------------
# One frame and the complete export
# ---------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class FrameScore:
    """All scoring results of one evaluated frame.

    Attributes
    ----------
    frame_id : str
        Stable frame ID.
    candidates : np.ndarray
        ``(n, 3)`` row, col, score of every eligible post-NMS maximum in priority order (rank = position).
    references : pd.DataFrame
        The frame's accepted A7 centers in A7 order: row, col, z, I_G and ``intensity_bin``.
    n_primary : int
        Candidates with score >= threshold (a prefix of ``candidates``).
    primary : tuple[np.ndarray, np.ndarray, np.ndarray]
        Primary matches: prediction ranks, reference indices, distances.
    ranked : tuple[np.ndarray, np.ndarray]
        Ranked-AP reference index (-1 for FP) and distance per candidate.
    loss_sum, eligible_pixels : float, int
        Eligible-pixel BCE sum and count of the frame.

    .. code-block:: python

        scored.n_primary, len(scored.primary[0])
    """

    frame_id: str
    candidates: np.ndarray
    references: pd.DataFrame
    n_primary: int
    primary: tuple[np.ndarray, np.ndarray, np.ndarray]
    ranked: tuple[np.ndarray, np.ndarray]
    loss_sum: float
    eligible_pixels: int

    def counts(self) -> dict[str, int]:
        """TP, FP and FN at the primary threshold, and the candidate and reference counts.

        .. code-block:: python

            scored.counts()["tp"]
        """
        tp = len(self.primary[0])
        return {"n_references": len(self.references), "n_candidates": len(self.candidates),
                "n_predictions": self.n_primary, "tp": tp, "fp": self.n_primary - tp, "fn": len(self.references) - tp}


def score_frame(frame_id: str, found: np.ndarray, references: pd.DataFrame, settings: DetectionSettings,
                loss_sum: float = 0.0, eligible_pixels: int = 0) -> FrameScore:
    """Score one frame's candidates against its accepted A7 centers with both matchers.

    .. code-block:: python

        scored = score_frame(frame_id, candidates(heatmap, geometry), references, settings, loss_sum, count)
    """
    found = np.asarray(found, dtype=np.float64).reshape(-1, 3)
    n_primary = int(np.count_nonzero(found[:, 2] >= settings.score_threshold))
    if np.any(found[:n_primary, 2] < settings.score_threshold):
        raise ValueError(f"{frame_id}: candidates are not in descending-score order")
    rc = references[["row", "col"]].to_numpy(np.float64)
    primary = match_centers(found[:n_primary, :2], rc, settings.match_radius_px)
    ranked = ranked_matches(found[:, :2], rc, settings.match_radius_px)
    return FrameScore(frame_id, found, references.reset_index(drop=True), n_primary, primary, ranked,
                      float(loss_sum), int(eligible_pixels))


def export_tables(frames: pd.DataFrame, scores: Sequence[FrameScore]) -> dict[str, pd.DataFrame]:
    """The complete evaluation tables of a set of frames (all candidates, references, primary matches, AP events).

    Parameters
    ----------
    frames : pd.DataFrame
        One row per evaluated frame with ``frame_id`` and its identity columns (target, labels, geometry, strata);
        frames with empty candidate or reference sets are kept.
    scores : Sequence[FrameScore]
        One result per frame, in the same order.

    Returns
    -------
    dict[str, pd.DataFrame]
        ``frames`` (identity + per-frame counts and loss), ``candidates``, ``references``, ``matches``, ``ap_events``
        and ``pr_curve`` (pooled, full resolution).

    .. code-block:: python

        tables = export_tables(frames, scores)
    """
    if not scores or list(frames["frame_id"]) != [s.frame_id for s in scores]:
        raise ValueError("Frame table and scores must list the same, nonempty frames in the same order")
    ids = pd.CategoricalDtype(list(frames["frame_id"]))
    per_frame = pd.DataFrame([{**s.counts(), "eligible_pixels": s.eligible_pixels, "heatmap_loss_sum": s.loss_sum}
                              for s in scores])
    per_frame["heatmap_loss"] = per_frame["heatmap_loss_sum"].where(per_frame["eligible_pixels"] > 0) / \
        per_frame["eligible_pixels"].where(per_frame["eligible_pixels"] > 0)
    frame_table = pd.concat([frames.reset_index(drop=True), per_frame], axis=1)

    def repeat(column: str) -> pd.Series:
        return pd.Series(np.repeat(frames["frame_id"].to_numpy(), [len(getattr(s, column)) for s in scores]),
                         dtype=ids)

    found = np.concatenate([s.candidates for s in scores])
    ranks = np.concatenate([np.arange(len(s.candidates)) for s in scores])
    primary_flag = np.concatenate([np.arange(len(s.candidates)) < s.n_primary for s in scores])
    candidates_table = pd.DataFrame({"frame_id": repeat("candidates"), "rank": ranks.astype(np.int32),
                                     "row": found[:, 0].astype(np.int16), "col": found[:, 1].astype(np.int16),
                                     "score": found[:, 2].astype(np.float32), "primary": primary_flag})
    refs = pd.concat([s.references for s in scores], ignore_index=True)
    references_table = pd.DataFrame({"frame_id": repeat("references"),
                                     "ref_index": np.concatenate([np.arange(len(s.references)) for s in scores]
                                                                 ).astype(np.int32),
                                     "row": refs["row"].to_numpy(np.float64), "col": refs["col"].to_numpy(np.float64),
                                     "z": refs["z"].to_numpy(np.float64), "I_G": refs["I_G"].to_numpy(np.float64),
                                     "intensity_bin": refs["intensity_bin"].to_numpy(np.int8)})
    matches = pd.DataFrame({
        "frame_id": pd.Series(np.repeat(frames["frame_id"].to_numpy(), [len(s.primary[0]) for s in scores]),
                              dtype=ids),
        "rank": np.concatenate([s.primary[0] for s in scores]).astype(np.int32),
        "ref_index": np.concatenate([s.primary[1] for s in scores]).astype(np.int32),
        "distance": np.concatenate([s.primary[2] for s in scores]).astype(np.float64)})
    ref_index = np.concatenate([s.ranked[0] for s in scores])
    events = pd.DataFrame({"frame_id": candidates_table["frame_id"], "rank": candidates_table["rank"],
                           "score": candidates_table["score"], "tp": ref_index >= 0,
                           "ref_index": ref_index.astype(np.int32),
                           "distance": np.concatenate([s.ranked[1] for s in scores])})
    _, curve, _ = ranked_ap(events["score"].to_numpy(), events["tp"].to_numpy(), len(references_table))
    return {"frames": frame_table, "candidates": candidates_table, "references": references_table, "matches": matches,
            "ap_events": events, "pr_curve": curve}


def write_exports(tables: Mapping[str, pd.DataFrame], directory: Path, row_group_rows: int = 1_000_000
                  ) -> pd.DataFrame:
    """Write each table as Zstandard Parquet in bounded row groups (atomically); return rows, bytes and SHA-256.

    .. code-block:: python

        sizes = write_exports(tables, Path("reports/stage_06/exports/run=.../split=train/arm=pretrained"))
    """
    directory.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in TABLES:
        table = pa.Table.from_pandas(tables[name], preserve_index=False)
        path = directory / f"{name}.parquet"
        temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        pq.write_table(table, temporary, compression="zstd", row_group_size=max(1, int(row_group_rows)))
        os.replace(temporary, path)
        size = path.stat().st_size
        with open(path, "rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        rows.append({"table": name, "path": str(path), "rows": table.num_rows, "bytes": size,
                     "bytes_per_row": size / table.num_rows if table.num_rows else math.nan,
                     "row_groups": pq.ParquetFile(path).num_row_groups, "sha256": digest})
    return pd.DataFrame(rows)


def read_exports(directory: Path) -> dict[str, pd.DataFrame]:
    """Read the tables written by :func:`write_exports`.

    .. code-block:: python

        tables = read_exports(directory)
    """
    return {name: pq.read_table(directory / f"{name}.parquet").to_pandas() for name in TABLES}


def metrics_from_tables(tables: Mapping[str, pd.DataFrame], frame_ids: Sequence[str] | None = None,
                        n_bins: int = 4) -> dict[str, Any]:
    """Every pooled metric recomputed from the exported tables, optionally for a subset of frames.

    Returns
    -------
    dict[str, Any]
        Frames, references, candidates, TP/FP/FN, micro precision/recall/F1, ranked AP, median matched error,
        eligible-pixel heatmap loss, recall per intensity bin and the reasons for undefined values.

    .. code-block:: python

        metrics = metrics_from_tables(read_exports(directory))
    """
    def subset(name: str) -> pd.DataFrame:
        table = tables[name]
        return table if frame_ids is None else table[table["frame_id"].isin(set(frame_ids))]

    frames, cands, refs, matches, events = (subset(n) for n in ("frames", "candidates", "references", "matches",
                                                                 "ap_events"))
    tp = len(matches)
    counts = micro(tp, int(cands["primary"].sum()) - tp, len(refs) - tp)
    ap, _, ap_reason = ranked_ap(events["score"].to_numpy(), events["tp"].to_numpy(), len(refs))
    undefined = dict(counts.pop("undefined"))
    if ap_reason:
        undefined["ap"] = ap_reason
    median = float(np.median(matches["distance"])) if tp else None
    if not tp:
        undefined["median_error_px"] = "no matched centers"
    pixels, loss_sum = int(frames["eligible_pixels"].sum()), float(frames["heatmap_loss_sum"].sum())
    if not pixels:
        undefined["heatmap_loss"] = "no eligible pixels"
    matched = refs.merge(matches[["frame_id", "ref_index"]], on=["frame_id", "ref_index"], how="left", indicator=True)
    hit = (matched["_merge"] == "both").to_numpy()
    by_bin = {}
    for b in range(n_bins):
        in_bin = matched["intensity_bin"].to_numpy() == b
        by_bin[f"recall_bin{b}"] = float(hit[in_bin].mean()) if in_bin.any() else None
        by_bin[f"references_bin{b}"] = int(in_bin.sum())
    return {"frames": len(frames), "references": len(refs), "candidates": len(cands),
            "predictions": int(cands["primary"].sum()), **counts, "ap": ap, "median_error_px": median,
            "eligible_pixels": pixels, "heatmap_loss": loss_sum / pixels if pixels else None,
            "ranked_tp": int(events["tp"].sum()), **by_bin, "undefined": undefined}
