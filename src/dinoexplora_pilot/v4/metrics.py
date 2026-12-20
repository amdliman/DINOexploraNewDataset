"""V4 detection metrics: the normalized peak-set agreement S, operating-point counts and ranked events (CPU, no torch).

**Peak-set agreement** (an Ophus-inspired *new* detection metric for reference versus predicted spot lists; not the
py4DSTEM equation, not a validated literature benchmark and not an SSL loss). With nonnegative reference strengths
``a_i`` and predicted strengths ``b_j`` in the same calibrated units, detector positions ``q`` in pixels and a
tolerance ``delta``::

    g_ij = min(a_i, b_j) * max(0, 1 - |q_i - q_j| / delta)
    S    = 2 * max_M sum_{(i,j) in M} g_ij / (sum_i a_i + sum_j b_j)

``M`` is a one-to-one partial assignment (unmatched peaks allowed), solved exactly as a maximum-weight assignment on
the sparse graph of pairs within ``delta``; each connected component is solved with
``scipy.optimize.linear_sum_assignment``. Equivalently ``S = 1 - 2 C / (sum a + sum b)`` with cost ``C`` = half the
absolute strength mismatch plus the smaller strength times the normalized distance per matched pair, plus half of
every unmatched strength. Empty versus nonempty scores 0; both empty is undefined (excluded and counted).

.. code-block:: python

    s = agreement(ref_rc, a, pred_rc, b, delta=2.0)
    s.score, s.pairs
"""

import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_array
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from dinoexplora_pilot.detection import match_centers, ranked_matches

SCORE_BINS = np.linspace(0.5, 1.0, 11)   # confidence histogram of operating predictions
STRATA = ("weak", "mid", "strong")
OVERLAP = ("none", "low", "high")


@dataclass(frozen=True)
class Agreement:
    """One frame's peak-set agreement.

    Attributes
    ----------
    score : float
        ``S`` (NaN when both lists are empty or the total strength is zero).
    matched_weight : float
        ``max sum g`` of the optimal assignment.
    mass : float
        ``sum a + sum b``.
    pairs : np.ndarray
        ``(k, 2)`` matched (reference, prediction) indices with ``g > 0``.
    status : str
        ``ok``, ``both_empty``, ``reference_empty``, ``prediction_empty`` or ``zero_mass``.

    .. code-block:: python

        agreement(np.zeros((1, 2)), np.ones(1), np.zeros((1, 2)), np.ones(1)).score   # 1.0
    """

    score: float
    matched_weight: float
    mass: float
    pairs: np.ndarray
    status: str


def _check(points: np.ndarray, strength: np.ndarray, name: str) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    s = np.asarray(strength, dtype=np.float64).reshape(-1)
    if len(p) != len(s) or not (np.isfinite(p).all() and np.isfinite(s).all()) or np.any(s < 0):
        raise ValueError(f"{name}: positions and strengths must be finite, aligned and nonnegative")
    return p, s


def pair_weights(ref_rc: np.ndarray, a: np.ndarray, pred_rc: np.ndarray, b: np.ndarray, delta: float
                 ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every positive ``g_ij`` (pairs closer than ``delta`` with both strengths positive) as sparse COO arrays.

    .. code-block:: python

        i, j, g = pair_weights(ref_rc, a, pred_rc, b, 2.0)
    """
    if not len(a) or not len(b):
        return np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0)
    edges = cKDTree(ref_rc).sparse_distance_matrix(cKDTree(pred_rc), delta, output_type="coo_matrix")
    i, j = edges.row.astype(np.int64), edges.col.astype(np.int64)
    d = np.hypot(*(ref_rc[i] - pred_rc[j]).T)
    g = np.minimum(a[i], b[j]) * np.maximum(0.0, 1.0 - d / delta)
    keep = g > 0
    return i[keep], j[keep], g[keep]


def max_weight_assignment(i: np.ndarray, j: np.ndarray, g: np.ndarray, n: int, m: int) -> tuple[float, np.ndarray]:
    """Exact maximum-weight one-to-one partial assignment of a sparse bipartite graph, component by component.

    Returns
    -------
    tuple[float, np.ndarray]
        The optimal total weight and the ``(k, 2)`` chosen (left, right) pairs with positive weight.

    .. code-block:: python

        total, pairs = max_weight_assignment(i, j, g, n_refs, n_preds)
    """
    if not len(g):
        return 0.0, np.empty((0, 2), np.int64)
    # Bipartite graph: nodes 0..n-1 are references, n..n+m-1 predictions.
    graph = coo_array((np.ones(len(g)), (i, n + j)), shape=(n + m, n + m))
    _, label = connected_components(graph, directed=False)
    comp = label[i]
    order = np.argsort(comp, kind="stable")
    bounds = np.flatnonzero(np.r_[True, comp[order][1:] != comp[order][:-1], True])
    total, chosen = 0.0, []
    for start, stop in itertools.pairwise(bounds):
        e = order[start:stop]
        rows, ri = np.unique(i[e], return_inverse=True)
        cols, ci = np.unique(j[e], return_inverse=True)
        if len(e) == 1:
            total += float(g[e[0]])
            chosen.append((int(i[e[0]]), int(j[e[0]])))
            continue
        dense = np.zeros((len(rows), len(cols)))
        dense[ri, ci] = g[e]
        r, c = linear_sum_assignment(dense, maximize=True)
        w = dense[r, c]
        total += float(w.sum())
        chosen.extend((int(rows[x]), int(cols[y])) for x, y, v in zip(r, c, w, strict=True) if v > 0)
    pairs = np.array(sorted(chosen), dtype=np.int64).reshape(-1, 2)
    return total, pairs


def agreement(ref_rc: np.ndarray, a: np.ndarray, pred_rc: np.ndarray, b: np.ndarray, delta: float = 2.0,
              power: float = 1.0) -> Agreement:
    """The normalized peak-set agreement of one frame (module docstring); ``power`` transforms both strengths.

    ``power=0.25`` gives the secondary fourth-root weighting. Positions are never rescaled to fit the reference.

    .. code-block:: python

        agreement(ref_rc, a, pred_rc, b, delta=2.0).score
    """
    if not (math.isfinite(delta) and delta > 0):
        raise ValueError("delta must be positive and finite")
    ref_rc, a = _check(ref_rc, a, "references")
    pred_rc, b = _check(pred_rc, b, "predictions")
    if power != 1.0:
        a, b = a**power, b**power
    mass = float(a.sum() + b.sum())
    empty = np.empty((0, 2), np.int64)
    if not len(a) and not len(b):
        return Agreement(math.nan, 0.0, 0.0, empty, "both_empty")
    if mass <= 0:
        return Agreement(math.nan, 0.0, 0.0, empty, "zero_mass")
    if not len(a) or not len(b):
        return Agreement(0.0, 0.0, mass, empty, "reference_empty" if not len(a) else "prediction_empty")
    total, pairs = max_weight_assignment(*pair_weights(ref_rc, a, pred_rc, b, delta), len(a), len(b))
    return Agreement(2.0 * total / mass, total, mass, pairs, "ok")


def brute_force_agreement(ref_rc: np.ndarray, a: np.ndarray, pred_rc: np.ndarray, b: np.ndarray,
                          delta: float = 2.0) -> float:
    """``S`` by enumerating every partial one-to-one assignment (tiny sets only; a test oracle).

    .. code-block:: python

        brute_force_agreement(ref_rc, a, pred_rc, b)
    """
    ref_rc, a = _check(ref_rc, a, "references")
    pred_rc, b = _check(pred_rc, b, "predictions")
    n, m = len(a), len(b)
    if n + m == 0:
        return math.nan
    mass = a.sum() + b.sum()
    if not n or not m:
        return 0.0
    d = np.hypot(ref_rc[:, None, 0] - pred_rc[None, :, 0], ref_rc[:, None, 1] - pred_rc[None, :, 1])
    g = np.minimum(a[:, None], b[None]) * np.maximum(0.0, 1.0 - d / delta)
    best = 0.0
    # Each reference takes one prediction or none (index m), predictions at most once.
    for choice in itertools.product(range(m + 1), repeat=n):
        used = [c for c in choice if c < m]
        if len(used) != len(set(used)):
            continue
        best = max(best, sum(g[r, c] for r, c in enumerate(choice) if c < m))
    return 2.0 * best / mass


def assignment_cost(ref_rc: np.ndarray, a: np.ndarray, pred_rc: np.ndarray, b: np.ndarray, pairs: np.ndarray,
                    delta: float) -> float:
    """Cost ``C`` of an assignment: half the strength mismatch plus min strength x d/delta per pair, half unmatched.

    For the optimal assignment ``S = 1 - 2 C / (sum a + sum b)``.

    .. code-block:: python

        assignment_cost(ref_rc, a, pred_rc, b, s.pairs, 2.0)
    """
    pairs = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
    matched_a, matched_b = np.zeros(len(a), bool), np.zeros(len(b), bool)
    cost = 0.0
    for i, j in pairs:
        d = float(np.hypot(*(np.asarray(ref_rc[i], float) - np.asarray(pred_rc[j], float))))
        cost += 0.5 * abs(a[i] - b[j]) + min(a[i], b[j]) * d / delta
        matched_a[i] = matched_b[j] = True
    return cost + 0.5 * float(np.sum(np.asarray(a)[~matched_a])) + 0.5 * float(np.sum(np.asarray(b)[~matched_b]))


# ---------------------------------------------------------------------------------------------------------------------
# One frame
# ---------------------------------------------------------------------------------------------------------------------


def within_frame_strata(strength: np.ndarray, fraction: float = 1 / 3) -> tuple[np.ndarray, np.ndarray]:
    """Weak flag (bottom ``ceil(fraction n)`` by strength, ties by A7 order) and weak/mid/strong rank thirds.

    .. code-block:: python

        weak, third = within_frame_strata(refs.I_G.to_numpy())
    """
    s = np.asarray(strength, dtype=np.float64)
    n = len(s)
    rank = np.empty(n, np.int64)
    rank[np.lexsort((np.arange(n), s))] = np.arange(n)
    weak = rank < math.ceil(fraction * n - 1e-12)
    third = np.minimum((3 * rank) // max(n, 1), 2)
    return weak, third


@dataclass(frozen=True)
class FrameInput:
    """Decoded candidates and references of one frame (all arrays numpy, positions in detector pixels).

    ``cand_*`` are every eligible post-NMS maximum in priority order (unthresholded, for AP); ``ref_overlap`` is the
    overlap category (0 none, 1 low, 2 high) of the reference's patch, -1 if unknown.

    .. code-block:: python

        FrameInput(scores, rc, strength, ref_rc, ref_a, ref_overlap, valid=True)
    """

    cand_score: np.ndarray
    cand_rc: np.ndarray
    cand_strength: np.ndarray
    ref_rc: np.ndarray
    ref_a: np.ndarray
    ref_overlap: np.ndarray
    valid: bool = True


def score_frame(f: FrameInput, threshold: float, match_px: float, delta: float, secondary: Sequence[float],
                scale: float, weak_fraction: float) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Every per-frame metric and the frame's ranked AP events.

    Returns
    -------
    tuple[dict, dict]
        Frame row (S variants, operating counts, masses, strata and confidence histogram) and ranked events
        (``score``, ``tp``, ``frac`` = matched reference strength / frame reference mass).

    Raises
    ------
    ValueError
        On nonfinite or negative strengths or positions (invalid scores fail closed).

    .. code-block:: python

        row, events = score_frame(frame, 0.5, 2.0, 2.0, (1.0, 4.0), 1.0, 1 / 3)
    """
    score = np.asarray(f.cand_score, np.float64)
    if score.size and np.any(np.diff(score) > 0):
        raise ValueError("candidates must be in descending score order")
    if not np.isfinite(score).all():
        raise ValueError("nonfinite candidate score")
    cand_rc = np.asarray(f.cand_rc, np.float64).reshape(-1, 2)
    b_all = np.asarray(f.cand_strength, np.float64)
    ref_rc = np.asarray(f.ref_rc, np.float64).reshape(-1, 2)
    a = np.asarray(f.ref_a, np.float64)
    n_primary = int(np.count_nonzero(score >= threshold))
    pred_rc, b = cand_rc[:n_primary], b_all[:n_primary]
    row: dict[str, Any] = {"valid_support": bool(f.valid), "n_ref": len(a), "n_cand": len(score),
                           "n_pred": n_primary, "ref_mass": float(a.sum()), "pred_mass": float(b.sum()),
                           "pred_zero_strength": int(np.count_nonzero(b == 0))}
    main = agreement(ref_rc, a, pred_rc, b, delta)
    row |= {"S": main.score, "S_status": main.status, "S_matched_weight": main.matched_weight, "S_mass": main.mass,
            "S_pairs": len(main.pairs)}
    for d in secondary:
        row[f"S_d{d:g}"] = agreement(ref_rc, a, pred_rc, b, d).score
    row["S_root4"] = agreement(ref_rc, a, pred_rc, b, delta, power=0.25).score
    row["S_scaled"] = agreement(ref_rc, a, pred_rc, b * scale, delta).score
    # Operating point: maximum-cardinality, then minimum-distance one-to-one matching on refined positions.
    pi, ri, dist = match_centers(pred_rc, ref_rc, match_px)
    weak, third = within_frame_strata(a, weak_fraction)
    matched = np.zeros(len(a), bool)
    matched[ri] = True
    row |= {"tp": len(ri), "fp": n_primary - len(ri), "fn": len(a) - len(ri),
            "sq_err_sum": float(np.sum(dist**2)), "strength_abs_err_sum": float(np.sum(np.abs(b[pi] - a[ri]))),
            "strength_rel_err_sum": float(np.sum(np.abs(b[pi] - a[ri]) / np.maximum(a[ri], 1e-12))),
            "weak_n": int(weak.sum()), "weak_tp": int((weak & matched).sum())}
    for k, name in enumerate(STRATA):
        row[f"{name}_n"], row[f"{name}_tp"] = int((third == k).sum()), int(((third == k) & matched).sum())
    overlap = np.asarray(f.ref_overlap, np.int64)
    for k, name in enumerate(OVERLAP):
        row[f"ov_{name}_n"], row[f"ov_{name}_tp"] = int((overlap == k).sum()), int(((overlap == k) & matched).sum())
    tp_flag = np.zeros(n_primary, bool)
    tp_flag[pi] = True
    hist_tp, _ = np.histogram(score[:n_primary][tp_flag], SCORE_BINS)
    hist_fp, _ = np.histogram(score[:n_primary][~tp_flag], SCORE_BINS)
    row |= {f"conf_tp_{k}": int(v) for k, v in enumerate(hist_tp)} | {f"conf_fp_{k}": int(v)
                                                                      for k, v in enumerate(hist_fp)}
    # Ranked AP events: score order, each candidate takes the nearest unmatched reference within match_px.
    ref_index, _ = ranked_matches(cand_rc, ref_rc, match_px)
    tp = ref_index >= 0
    frac = np.zeros(len(score))
    if row["ref_mass"] > 0:
        frac[tp] = a[ref_index[tp]] / row["ref_mass"]
    return row, {"score": score.astype(np.float32), "tp": tp, "frac": frac}


def scale_factor(pairs_a: np.ndarray, pairs_b: np.ndarray) -> float:
    """One nonnegative least-squares factor ``c = sum a b / sum b^2`` from matched training pairs (1 if undefined).

    .. code-block:: python

        c = scale_factor(a_matched, b_matched)
    """
    a, b = np.asarray(pairs_a, np.float64), np.asarray(pairs_b, np.float64)
    den = float(np.sum(b * b))
    return max(0.0, float(np.sum(a * b)) / den) if den > 0 else 1.0


def ranked_draws(events: Sequence[Mapping[str, np.ndarray]], frame_family: np.ndarray, frame_eligible: np.ndarray,
                 frame_refs: np.ndarray, n_families: int, multiplicity: np.ndarray) -> dict[str, np.ndarray]:
    """IR-AP (frame-balanced linear intensity recall) and ordinary AP (count recall) for every family resample.

    The IR-AP gain of a matched reference is ``(a_i / frame mass) / n_f`` with ``n_f`` the family's frames with
    positive reference mass; the AP gain is 1 per ranked TP over all references of the family.

    .. code-block:: python

        draws = ranked_draws(events, family, eligible, refs, 7, multiplicity)
    """
    from dinoexplora_pilot.v3.metrics import RankedLevels

    frame_family = np.asarray(frame_family, np.int64)
    n_eligible = np.bincount(frame_family[np.asarray(frame_eligible, bool)], minlength=n_families).astype(float)
    counts = [len(e["score"]) for e in events]
    fam = np.repeat(frame_family, counts)
    score = np.concatenate([e["score"] for e in events]) if sum(counts) else np.empty(0, np.float32)
    tp = np.concatenate([e["tp"] for e in events]) if sum(counts) else np.empty(0, bool)
    frac = np.concatenate([e["frac"] for e in events]) if sum(counts) else np.empty(0)
    scale = np.divide(1.0, n_eligible, out=np.zeros(n_families), where=n_eligible > 0)
    gains = {"fb": frac * scale[fam], "count": tp.astype(float)}
    totals = {"fb": (n_eligible > 0).astype(float),
              "count": np.bincount(frame_family, weights=np.asarray(frame_refs, float), minlength=n_families)}
    out = RankedLevels(score, tp, fam, n_families, gains, totals).evaluate(multiplicity)
    return {"irap": out["irap__fb"], "ap": out["irap__count"], "final_recall": out["final_recall__count"]}
