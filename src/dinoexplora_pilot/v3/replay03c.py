"""V3 Stage 3C replay r3 (protocol ``3C-R3``; frozen design ``reports/v3/stage_03c/freeze_r3``), CPU only.

One replay of 44 saved Bragg-center prediction partitions: no training, inference, simulation or checkpoint access.
The job reads saved candidates (float32 refined centres and scores), ranked events, operating matches, metrics and
draws from the verified 3A, 3B and 3C snapshots, the verified 1A frames and references, and the pinned whole-family
resamples. Every consumed file is re-hashed against its snapshot manifest. Then, per partition:

1. **Historical parity.** One-to-one candidate/event join, rank sequences, global reference rows, a rematch with the
   unchanged V2 matchers (``ranked_matches`` must reproduce ``ref_px2``; ``match_centers`` the ``op_px2`` rows) and
   the registered metrics rebuilt at all 2,001 rows within 1e-9.
2. **Reference outcomes.** For every A7 reference: the score and distance of its ranked match, the best score of any
   candidate within an inclusive 2 px, and the competing-assignment validity check.
3. **Rules.** Common false-positive caps (25, 50, 100, 650 and 850 FP/frame: one indivisible group per exact score,
   longest prefix with pooled FP <= B x frames, per draw), the ranked 0.5 cutoff and the end of the list, each with
   recall, intensity-weighted, strongest-tenth and weakest-quarter recall, precision, localization error and the four
   reference categories (found, candidate-generation failure, confidence-ranking failure, competing assignment).
4. **Curves.** The point row at every integer FP/frame to 100, every 10 to 2,000 and at the end of the list.

The parent then rebuilds the full-precision 3B and 3C decision inputs, the paired condition-weighted contrasts of the
freeze, rate matching, localization at matched coverage, transitions, and the readings of freeze Section 5. The
scientific decision stays PENDING until the verification session.

.. code-block:: python

    # inside the CPU allocation (slurm/v3_stage03c_replay.sbatch):
    replay("configs/pilot_v3.yaml", "job_123", workers=16)
"""

import fcntl
import math
import platform
import resource
import socket
import time
import traceback
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dinoexplora_pilot.detection import match_centers, ranked_matches
from dinoexplora_pilot.v2.metrics import LevelAP
from dinoexplora_pilot.v3.common import (
    V3Roots,
    fingerprint,
    git_state,
    load_v3_config,
    read_json,
    require,
    sha256_file,
    v3_roots,
    write_csv,
    write_json,
    write_parquet,
    write_text,
)
from dinoexplora_pilot.v3.diagnostics import summarize_draws
from dinoexplora_pilot.v3.metrics import (
    PRIMARY_ESTIMAND,
    RankedLevels,
    ratio_draws,
    reference_weights,
    strength_strata,
)
from dinoexplora_pilot.v3.stage01 import Checks, _module_files, log
from dinoexplora_pilot.v3.stage02 import COMPOSITE, interval, pinned, snapshot_sums
from dinoexplora_pilot.v3.stage03a import worker_pool
from dinoexplora_pilot.v3.stage03b import contrast_row, seed_pair

TITLE = "Stage 3C replay r3: common false-positive budgets, error anatomy and the direct SSL check (saved predictions)"
STAGE = "3C-R3"
CHECK_IDS = ("V3-3CR-fixtures", "V3-3CR-pins", "V3-3CR-inputs", "V3-3CR-parity", "V3-3CR-decision-parity",
             "V3-3CR-invariants", "V3-3CR-caps", "V3-3CR-integrity")
CONDITIONS = ("defocus_p_B", "defocus_m_C", "astig_D", "alpha105_E")
FIXED_RULES = ("R050", "END")
STRATA = ("all", "weak", "strong")
CATEGORIES = ("found", "generation", "ranking", "competing")
CATEGORY_LABELS = {"found": "found", "generation": "candidate-generation failure",
                   "ranking": "confidence-ranking failure", "competing": "competing assignment"}
ANGLES = (1, 2, 4)
N_FAMILIES = 7
N_DRAWS = 2000
TOL = 1e-9
FILES = ("candidates", "events", "matches", "metrics", "draws")
# Every pooled quantity saved per rule; the angle strata keep the descriptive subset below.
OUTCOMES = ("fp_per_frame", "precision", "recall", "wrecall", "recall_weak", "recall_strong", "mae", "rmse",
            *(f"cat_{s}_{c}" for s in STRATA for c in CATEGORIES))
ANGLE_KEYS = ("frames", "fp", "fp_per_frame", "precision", "recall", "wrecall", "recall_weak", "recall_strong",
              *(f"cat_weak_{c}" for c in CATEGORIES))
CURVE_KEYS = ("fp_per_frame", "precision", "recall", "wrecall", "recall_weak", "recall_strong", "mae",
              *(f"cat_weak_{c}" for c in CATEGORIES))
# Registered metrics rebuilt for historical parity (names of the saved draws.npz and metrics.json).
PARITY_DRAWS = ("ap_px2", f"irap_px2__{PRIMARY_ESTIMAND}", f"final_recall_px2__{PRIMARY_ESTIMAND}",
                f"recall_at_p0.25_px2__{PRIMARY_ESTIMAND}", f"recall_at_p0.5_px2__{PRIMARY_ESTIMAND}",
                "recall_op_px2", "precision_op_px2", "f1_op_px2", "fp_per_frame_op_px2",
                f"wrecall_op_px2__{PRIMARY_ESTIMAND}")
PARITY_GROUPS = ("recall_strongest_group_op_px2", "recall_weakest_group_op_px2")
PARITY_COUNTS = ("frames", "references", "candidates", "predictions", "tp_op_px2", "fp_op_px2", "fn_op_px2",
                 "ranked_tp_px2")


# ---------------------------------------------------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Settings:
    """The frozen rules of ``stage03c_replay`` (checked against ``freeze_r3/matrix.json`` before any data is read).

    .. code-block:: python

        s = Settings.from_config(cfg)
        s.rules()   # ['B25', 'B50', 'B100', 'B650', 'B850', 'R050', 'END']
    """

    budgets: tuple[float, ...] = (25.0, 50.0, 100.0, 650.0, 850.0)
    primary: float = 650.0
    practical: tuple[float, ...] = (25.0, 50.0, 100.0)
    threshold: float = 0.5
    radius_px: float = 2.0
    tau_floor: float = 1.0
    tau_relative: float = 0.002
    curve: tuple[float, ...] = tuple(float(b) for b in [*range(101), *range(110, 2001, 10)])
    weak_min: float = 0.75
    strong_max: float = 0.10
    rank_bins: int = 10
    relative_edges: tuple[float, ...] = (0.0, 0.01, 0.03, 0.1, 0.3, 1.0)

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> "Settings":
        """Settings from ``stage03c_replay`` and the locked Stage 1 strata of ``configs/pilot_v3.yaml``.

        .. code-block:: python

            s = Settings.from_config(load_v3_config())
        """
        st, m = cfg["stage03c_replay"], cfg["stage01"]["metrics"]
        fine, coarse = st["curve"]["fine"], st["curve"]["coarse"]
        grid = [*range(fine[0], fine[1] + 1, fine[2]), *range(coarse[0], coarse[1] + 1, coarse[2])]
        return cls(tuple(map(float, st["budgets"])), float(st["primary_budget"]),
                   tuple(map(float, st["practical_budgets"])), float(st["threshold"]), float(st["radius_px"]),
                   float(st["rate_tolerance"]["floor"]), float(st["rate_tolerance"]["relative"]),
                   tuple(float(b) for b in grid), float(m["weakest_group_min_percentile"]),
                   float(m["strongest_group_max_percentile"]), int(m["rank_bins"]),
                   tuple(map(float, m["relative_strength_edges"])))

    def rules(self) -> list[str]:
        """Rule names: the caps in budget order, then the fixed rules.

        .. code-block:: python

            Settings().rules()[3]   # 'B650'
        """
        return [rule_name(b) for b in self.budgets] + list(FIXED_RULES)

    def tau(self, budget: float) -> float:
        """Predefined rate-match tolerance ``max(1.0, 0.002 B)`` in FP/frame.

        .. code-block:: python

            Settings().tau(850)   # 1.7
        """
        return max(self.tau_floor, self.tau_relative * budget)


def rule_name(budget: float) -> str:
    """``B<budget>`` for a cap in FP/frame.

    .. code-block:: python

        rule_name(650.0)   # 'B650'
    """
    return f"B{budget:g}"


def _div(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """Elementwise ratio, NaN where the denominator is not positive (undefined, never zero)."""
    num, den = np.asarray(num, np.float64), np.asarray(den, np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


# ---------------------------------------------------------------------------------------------------------------------
# Reference outcomes of one frame
# ---------------------------------------------------------------------------------------------------------------------


def gather(values: np.ndarray, index: np.ndarray, fill: float = 0.0) -> np.ndarray:
    """``values[index]`` where ``index >= 0``, else ``fill`` (the FP sentinel -1 never indexes the last row).

    .. code-block:: python

        gather(np.array([5.0, 7.0]), np.array([0, -1]))   # [5.0, 0.0]
    """
    index = np.asarray(index, np.int64)
    out = np.full(len(index), fill, dtype=np.float64)
    hit = index >= 0
    out[hit] = np.asarray(values, np.float64)[index[hit]]
    return out


def frame_outcomes(cand_rc: np.ndarray, score: np.ndarray, ref_local: np.ndarray, ref_rc: np.ndarray,
                   radius_px: float) -> dict[str, np.ndarray | int]:
    """Per reference of one frame: found rank, best nearby score, nearby count, and competing-check exceptions.

    ``ref_local`` is the ranked (greedy) match of every candidate in rank order (-1 for an FP). A candidate is
    *nearby* if its Euclidean distance is at most ``radius_px`` (inclusive, computed as in the matchers). Every nearby
    candidate ranked before the reference's own match (or every nearby candidate, if it is never matched) must be
    assigned to another reference; each violation is counted as an exception.

    .. code-block:: python

        o = frame_outcomes(rc, score, ref_local, refs, 2.0)
        o["s_near"], o["exceptions"]
    """
    from scipy.spatial import cKDTree

    cand_rc = np.asarray(cand_rc, np.float64).reshape(-1, 2)
    ref_rc = np.asarray(ref_rc, np.float64).reshape(-1, 2)
    score = np.asarray(score, np.float64)
    ref_local = np.asarray(ref_local, np.int64)
    m = len(ref_rc)
    found_rank = np.full(m, -1, np.int64)
    hit = ref_local >= 0
    found_rank[ref_local[hit]] = np.flatnonzero(hit)
    s_near = np.full(m, np.nan)
    n_near = np.zeros(m, np.int64)
    if not len(cand_rc) or not m:
        return {"found_rank": found_rank, "s_near": s_near, "n_near": n_near, "exceptions": 0}
    edges = cKDTree(cand_rc).sparse_distance_matrix(cKDTree(ref_rc), math.nextafter(radius_px, math.inf),
                                                    output_type="coo_matrix")
    p, q = edges.row.astype(np.int64), edges.col.astype(np.int64)
    keep = np.hypot(*(cand_rc[p] - ref_rc[q]).T) <= radius_px
    p, q = p[keep], q[keep]
    best = np.full(m, -np.inf)
    np.maximum.at(best, q, score[p])
    n_near = np.bincount(q, minlength=m).astype(np.int64)
    s_near = np.where(n_near > 0, best, np.nan)
    # A nearby candidate processed while the reference was still unmatched must have taken another reference.
    limit = np.where(found_rank[q] >= 0, found_rank[q], np.iinfo(np.int64).max)
    before = p < limit
    bad = before & ((ref_local[p] < 0) | (ref_local[p] == q))
    return {"found_rank": found_rank, "s_near": s_near, "n_near": n_near, "exceptions": int(bad.sum())}


def categorize(s_found: np.ndarray, s_near: np.ndarray, cutoff: float) -> np.ndarray:
    """Category of each reference at one score cutoff (first matching row of freeze Section 4.6).

    .. code-block:: python

        categorize(np.array([0.9, np.nan]), np.array([0.9, 0.3]), 0.5)   # ['found', 'ranking']
    """
    s_found, s_near = np.asarray(s_found, np.float64), np.asarray(s_near, np.float64)
    out = np.full(len(s_found), "competing", dtype=object)
    out[np.isnan(s_near)] = "generation"
    out[~np.isnan(s_near) & (s_near < cutoff)] = "ranking"
    out[~np.isnan(s_found) & (s_found >= cutoff)] = "found"
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Exact counts by cell (family x angle) for any per-draw threshold
# ---------------------------------------------------------------------------------------------------------------------


@dataclass
class Cells:
    """Exact cumulative counts of one partition by cell (family x angle) for any score threshold.

    Events with ``score >= t`` are retained at threshold ``t``; references are found when their ranked match scores
    ``>= t``. A draw's pooled count is the multiplicity-weighted sum over cells. No events x draws matrix is built.

    .. code-block:: python

        cells = Cells.build(events, refs, frame_family, frame_angle)
        caps = cells.cap(multiplicity, np.array([650.0]))
    """

    family: np.ndarray
    angle: np.ndarray
    frames: np.ndarray
    neg: list[np.ndarray]
    cum: dict[str, list[np.ndarray]]
    totals: dict[str, np.ndarray]
    ref_neg: dict[str, list[np.ndarray]]
    unique: np.ndarray

    @classmethod
    def build(cls, ev: Mapping[str, np.ndarray], refs: Mapping[str, np.ndarray], frame_family: np.ndarray,
              frame_angle: np.ndarray, angles: Sequence[int] = ANGLES) -> "Cells":
        """Sort each cell's events once and accumulate every additive quantity.

        ``ev`` holds per event ``frame``, ``score``, ``ref`` (global row or -1) and ``dist`` (px; NaN for an FP).
        ``refs`` holds per reference ``frame``, ``weight`` (intensity weight), ``weak``, ``strong``, ``s_found`` and
        ``s_near`` (NaN when absent).

        .. code-block:: python

            cells = Cells.build(ev, refs, frames.family_index.to_numpy(), frames.nominal_alpha_mrad.to_numpy())
        """
        frame_family = np.asarray(frame_family, np.int64)
        angle_index = {a: i for i, a in enumerate(angles)}
        frame_cell = frame_family * len(angles) + np.array([angle_index[int(a)] for a in frame_angle], np.int64)
        n_cells = N_FAMILIES * len(angles)
        ev_cell = frame_cell[np.asarray(ev["frame"], np.int64)]
        ref_cell = frame_cell[np.asarray(refs["frame"], np.int64)]
        ref = np.asarray(ev["ref"], np.int64)
        tp = ref >= 0
        weak, strong = np.asarray(refs["weak"], bool), np.asarray(refs["strong"], bool)
        dist = np.where(tp, np.nan_to_num(np.asarray(ev["dist"], np.float64)), 0.0)
        quantities = {"ev": np.ones(len(ref)), "tp": tp.astype(np.float64),
                      "gain": gather(refs["weight"], ref), "tp_weak": gather(weak, ref), "tp_strong": gather(strong, ref),
                      "sd": dist, "sd2": dist**2}
        score = np.asarray(ev["score"], np.float64)
        neg, cum = [], {q: [] for q in quantities}
        for c in range(n_cells):
            idx = np.flatnonzero(ev_cell == c)
            idx = idx[np.argsort(-score[idx], kind="stable")]
            neg.append(-score[idx])
            for q, values in quantities.items():
                cum[q].append(np.r_[0.0, np.cumsum(values[idx])])
        s_found, s_near = np.asarray(refs["s_found"], np.float64), np.asarray(refs["s_near"], np.float64)
        members = {"all": np.ones(len(ref_cell), bool), "weak": weak, "strong": strong}
        totals = {"refs": np.bincount(ref_cell, minlength=n_cells).astype(np.float64),
                  "weight": np.bincount(ref_cell, weights=np.asarray(refs["weight"], np.float64),
                                        minlength=n_cells),
                  "frames": np.bincount(frame_cell, minlength=n_cells).astype(np.float64)}
        ref_neg: dict[str, list[np.ndarray]] = {}
        for s, member in members.items():
            totals[f"n_{s}"] = np.bincount(ref_cell[member], minlength=n_cells).astype(np.float64)
            totals[f"nonear_{s}"] = np.bincount(ref_cell[member & np.isnan(s_near)], minlength=n_cells).astype(float)
            for kind, values in (("found", s_found), ("near", s_near)):
                ref_neg[f"{kind}_{s}"] = [np.sort(-values[member & (ref_cell == c) & ~np.isnan(values)])
                                          for c in range(n_cells)]
        unique = np.unique(score)[::-1]
        return cls(np.repeat(np.arange(N_FAMILIES), len(angles)), np.tile(np.asarray(angles), N_FAMILIES),
                   totals["frames"], neg, cum, totals, ref_neg, unique)

    def counts(self, thr: np.ndarray) -> dict[str, np.ndarray]:
        """Every cumulative quantity at each threshold, ``(n_cells, len(thr))`` per key.

        .. code-block:: python

            cells.counts(np.array([0.5, -np.inf]))["tp"]
        """
        key = -np.asarray(thr, np.float64)
        out: dict[str, np.ndarray] = {q: np.empty((len(self.neg), len(key))) for q in self.cum}
        out |= {q: np.empty((len(self.neg), len(key))) for q in self.ref_neg}
        for c, neg in enumerate(self.neg):
            pos = np.searchsorted(neg, key, side="right")
            for q, cum in self.cum.items():
                out[q][c] = cum[c][pos]
            for q, sorted_neg in self.ref_neg.items():
                out[q][c] = np.searchsorted(sorted_neg[c], key, side="right")
        return out

    def _fp(self, thr: np.ndarray, weight: np.ndarray) -> np.ndarray:
        """Pooled FP count at per-entry thresholds ``thr`` (K,) with cell multiplicities ``weight`` (K, n_cells)."""
        key = -np.asarray(thr, np.float64)
        total = np.zeros(len(key))
        for c, neg in enumerate(self.neg):
            pos = np.searchsorted(neg, key, side="right")
            total += weight[:, c] * (self.cum["ev"][c][pos] - self.cum["tp"][c][pos])
        return total

    def lowest_retained(self, thr: np.ndarray, weight: np.ndarray) -> np.ndarray:
        """Lowest retained score among cells with positive multiplicity (``+inf`` for an empty prefix).

        .. code-block:: python

            cells.lowest_retained(np.array([0.7]), np.ones((1, 21)))
        """
        key = -np.asarray(thr, np.float64)
        low = np.full(len(key), np.inf)
        for c, neg in enumerate(self.neg):
            pos = np.searchsorted(neg, key, side="right")
            ok = (pos > 0) & (weight[:, c] > 0)
            low[ok] = np.minimum(low[ok], -neg[np.maximum(pos[ok] - 1, 0)])
        return low

    def cap(self, multiplicity: np.ndarray, budgets: Sequence[float]) -> dict[str, np.ndarray]:
        """Cap cutoff for every draw (row of ``multiplicity``) and budget: arrays ``(draws, budgets)``.

        The longest prefix of whole score groups with pooled FP <= B x frames (every replicated frame counted). Keys:
        ``threshold`` (score of the last retained group; +inf if empty), ``cutoff`` (lowest retained score of a family
        with positive multiplicity), ``fp_per_frame``, ``next_fp_per_frame`` (the next group; NaN if exhausted),
        ``exhausted`` and ``group`` (index of the last retained group, -1 if empty).

        .. code-block:: python

            out = cells.cap(np.ones((1, 7)), [650.0])
        """
        m = np.atleast_2d(np.asarray(multiplicity, np.float64))
        budgets = np.asarray(budgets, np.float64)
        weight_cells = m[:, self.family]
        frames = weight_cells @ self.frames
        d, nb = len(m), len(budgets)
        weight = np.repeat(weight_cells, nb, axis=0)
        allowed = np.repeat(frames, nb) * np.tile(budgets, d)
        g = len(self.unique)
        lo, hi = np.full(d * nb, -1, np.int64), np.full(d * nb, g, np.int64)
        # Bisection on the monotone pooled FP count over group indices; -1 (empty) is always feasible.
        while np.any(hi - lo > 1):
            active = hi - lo > 1
            mid = np.where(active, (lo + hi) // 2, 0)
            ok = self._fp(self.unique[np.clip(mid, 0, max(g - 1, 0))], weight) <= allowed if g else np.zeros(0, bool)
            lo = np.where(active & ok, mid, lo)
            hi = np.where(active & ~ok, mid, hi)
        exhausted = lo == g - 1
        thr = np.where(lo >= 0, self.unique[np.clip(lo, 0, max(g - 1, 0))] if g else np.inf, np.inf)
        per_frame = np.repeat(frames, nb)
        fp = np.where(lo >= 0, self._fp(thr, weight), 0.0)
        nxt = np.where(~exhausted, self._fp(self.unique[np.clip(lo + 1, 0, max(g - 1, 0))], weight)
                       if g else np.nan, np.nan)
        out = {"threshold": thr, "cutoff": self.lowest_retained(thr, weight), "fp_per_frame": fp / per_frame,
               "next_fp_per_frame": nxt / per_frame, "exhausted": exhausted.astype(np.float64),
               "group": lo.astype(np.float64)}
        return {k: v.reshape(d, nb) for k, v in out.items()}

    def evaluate(self, thr: np.ndarray, multiplicity: np.ndarray, cells: np.ndarray | None = None
                 ) -> dict[str, np.ndarray]:
        """Every quantity at per-draw thresholds ``thr`` (draws,), pooled over the selected cells (default all).

        .. code-block:: python

            m = cells.evaluate(np.full(2008, 0.5), weights)
            m["recall_weak"][0]
        """
        m = np.atleast_2d(np.asarray(multiplicity, np.float64))
        sel = np.arange(len(self.neg)) if cells is None else np.asarray(cells)
        w = m[:, self.family[sel]]
        cnt = self.counts(thr)

        def take(q: str) -> np.ndarray:
            return np.sum(w * cnt[q][sel].T, axis=1)

        def total(q: str) -> np.ndarray:
            return w @ self.totals[q][sel]

        frames, retained, tp = total("frames"), take("ev"), take("tp")
        fp = retained - tp
        out = {"frames": frames, "retained": retained, "tp": tp, "fp": fp, "fp_per_frame": _div(fp, frames),
               "precision": _div(tp, retained), "recall": _div(tp, total("refs")),
               "wrecall": _div(take("gain"), total("weight")), "recall_weak": _div(take("tp_weak"), total("n_weak")),
               "recall_strong": _div(take("tp_strong"), total("n_strong")), "mae": _div(take("sd"), tp),
               "rmse": np.sqrt(_div(take("sd2"), tp))}
        identity = 0.0
        for s, event_tp in (("all", tp), ("weak", take("tp_weak")), ("strong", take("tp_strong"))):
            n, nonear = total(f"n_{s}"), total(f"nonear_{s}")
            found, near = take(f"found_{s}"), take(f"near_{s}")
            identity = max(identity, float(np.max(np.abs(found - event_tp), initial=0.0)))
            out |= {f"cat_{s}_found": _div(found, n), f"cat_{s}_generation": _div(nonear, n),
                    f"cat_{s}_ranking": _div(n - nonear - near, n), f"cat_{s}_competing": _div(near - found, n)}
            parts = np.stack([out[f"cat_{s}_{c}"] for c in CATEGORIES])
            defined = n > 0
            if defined.any():
                identity = max(identity, float(np.max(np.abs(parts[:, defined].sum(0) - 1.0))))
        out["identity_gap"] = np.full(len(m), identity)
        return out


# ---------------------------------------------------------------------------------------------------------------------
# One partition
# ---------------------------------------------------------------------------------------------------------------------


def _frame_starts(frame: np.ndarray, n_frames: int) -> np.ndarray:
    return np.r_[0, np.cumsum(np.bincount(frame, minlength=n_frames))]


def _equal(a: np.ndarray, b: np.ndarray, tol: float = TOL) -> bool:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return a.shape == b.shape and bool(np.all((np.abs(a - b) <= tol) | (np.isnan(a) & np.isnan(b))))


def parity_metrics(score: np.ndarray, ev_frame: np.ndarray, ref: np.ndarray, op_ref: np.ndarray,
                   n_primary: np.ndarray, ref_frame: np.ndarray, strength: np.ndarray, frame_family: np.ndarray,
                   multiplicity: np.ndarray, strata: Any) -> dict[str, np.ndarray]:
    """The registered metrics of one partition (the definitions of ``scoring.partition_metrics``), at every row.

    .. code-block:: python

        draws = parity_metrics(score, frame, ref, op_ref, n_primary, ref_frame, I, fam, mm, strata)
    """
    mm = np.atleast_2d(np.asarray(multiplicity, np.float64))
    ev_family, ref_family = frame_family[ev_frame], frame_family[ref_frame]
    ref_counts = np.bincount(ref_family, minlength=N_FAMILIES).astype(np.float64)
    frames_per_family = np.bincount(frame_family, minlength=N_FAMILIES).astype(np.float64)
    tp = ref >= 0
    ap = LevelAP(score, tp, ev_family, ref_counts, tp_levels_only=True).ap(mm)
    out = {"ap_px2": np.where(mm @ ref_counts > 0, ap, np.nan)}
    w = reference_weights(strength, ref_frame, frame_family, N_FAMILIES, PRIMARY_ESTIMAND)
    gains = {PRIMARY_ESTIMAND: gather(w.weight, ref)}
    levels = RankedLevels(score, tp, ev_family, N_FAMILIES, gains, {PRIMARY_ESTIMAND: w.family_total})
    for key, value in levels.evaluate(mm, (0.25, 0.5)).items():
        name, _, estimand = key.partition("__")
        out[f"{name}_px2__{estimand}"] = value
    flag = np.zeros(len(ref_frame), bool)
    flag[np.asarray(op_ref, np.int64)] = True
    predictions = np.bincount(frame_family, weights=np.asarray(n_primary, np.float64), minlength=N_FAMILIES)
    tp_f = np.bincount(ref_family[flag], minlength=N_FAMILIES).astype(np.float64)
    fp_f, fn_f = predictions - tp_f, ref_counts - tp_f
    out["recall_op_px2"] = ratio_draws(tp_f, ref_counts, mm)
    out["precision_op_px2"] = ratio_draws(tp_f, predictions, mm)
    out["f1_op_px2"] = ratio_draws(2 * tp_f, 2 * tp_f + fp_f + fn_f, mm)
    out["fp_per_frame_op_px2"] = ratio_draws(fp_f, frames_per_family, mm)
    num = np.bincount(ref_family, weights=w.weight * flag, minlength=N_FAMILIES)
    out[f"wrecall_op_px2__{PRIMARY_ESTIMAND}"] = ratio_draws(num, w.family_total, mm)
    for name, member in (("recall_strongest_group_op_px2", strata.strongest),
                         ("recall_weakest_group_op_px2", strata.weakest)):
        out[name] = ratio_draws(np.bincount(ref_family[member & flag], minlength=N_FAMILIES),
                                np.bincount(ref_family[member], minlength=N_FAMILIES), mm)
    return out


def analyze_partition(task: Mapping[str, Any]) -> dict[str, Any]:
    """Worker: hash, parity, reference outcomes, rules and curves of one partition; writes its folder and receipt.

    Returns a small summary (parity status, first mismatch, invariants, timings). A parity failure writes the parity
    record only; no rule output exists for that partition.

    .. code-block:: python

        summary = analyze_partition(task)
    """
    t0 = time.monotonic()
    s: Settings = task["settings"]
    roots: V3Roots = task["roots"]
    folder = Path(task["folder"])
    summary: dict[str, Any] = {"id": task["id"], "unit": task["unit"], "condition": task["condition"],
                               "folder": folder.name}
    hashed = {k: sha256_file(Path(v["path"])) for k, v in task["files"].items()}
    summary["inputs"] = [{"path": v["path"], "sha256": hashed[k], "manifest_sha256": v["manifest_sha256"],
                          "ok": hashed[k] == v["manifest_sha256"]} for k, v in task["files"].items()]
    require(all(r["ok"] for r in summary["inputs"]), f"{task['id']}: a consumed file differs from its manifest")
    frames = pd.read_parquet(task["frames"], columns=["family_index", "nominal_alpha_mrad"])
    refs = pd.read_parquet(task["references"], columns=["frame_index", "ordinal", "row", "col", "I_ref",
                                                        "weakest_group", "strongest_group"])
    n_frames, n_ref = len(frames), len(refs)
    frame_family = frames.family_index.to_numpy(np.int64)
    ref_frame = refs.frame_index.to_numpy(np.int64)
    ref_start = _frame_starts(ref_frame, n_frames)
    require(np.array_equal(ref_frame, np.repeat(np.arange(n_frames), np.diff(ref_start)))
            and np.array_equal(refs.ordinal.to_numpy(np.int64), np.arange(n_ref) - ref_start[ref_frame]),
            "references must be grouped by frame with consecutive A7 ordinals")
    ref_rc = refs[["row", "col"]].to_numpy(np.float64)
    strength = refs.I_ref.to_numpy(np.float64)

    cand = pd.read_parquet(task["files"]["candidates"]["path"], columns=["frame_index", "rank", "score", "row", "col"])
    ev = pd.read_parquet(task["files"]["events"]["path"], columns=["frame_index", "rank", "primary", "ref_px2",
                                                                    "dist_px2"])
    cand = cand.sort_values(["frame_index", "rank"], kind="stable").reset_index(drop=True)
    ev = ev.sort_values(["frame_index", "rank"], kind="stable").reset_index(drop=True)
    frame = cand.frame_index.to_numpy(np.int64)
    rank = cand["rank"].to_numpy(np.int64)
    score32 = cand.score.to_numpy(np.float32)
    score = score32.astype(np.float64)
    stored_ref = ev.ref_px2.to_numpy(np.int64)
    ev_start = _frame_starts(frame, n_frames)
    same_frame = np.r_[False, frame[1:] == frame[:-1]]
    want = task["expected"]
    checks = {
        "counts_equal_freeze": (n_frames, len(cand), n_ref, int(np.count_nonzero(score32 >= np.float32(s.threshold))))
        == (want["frames"], want["events"], want["references"], want["primary_at_0.5"])
        and frame.min(initial=0) >= 0 and frame.max(initial=0) < n_frames,
        "join_one_to_one": len(cand) == len(ev) and np.array_equal(frame, ev.frame_index.to_numpy(np.int64))
        and np.array_equal(rank, ev["rank"].to_numpy(np.int64)),
        "rank_sequence": np.array_equal(rank, np.arange(len(rank)) - ev_start[frame]),
        "scores_non_increasing": bool(np.all(score[1:][same_frame[1:]] <= score[:-1][same_frame[1:]])),
        "primary_is_score_ge_threshold": np.array_equal(ev.primary.to_numpy(bool), score32 >= np.float32(s.threshold)),
        "ref_sentinel": bool(np.all(stored_ref >= -1)) and bool(np.all(stored_ref < n_ref)),
    }
    hit = stored_ref >= 0
    checks["ref_same_frame"] = bool(np.all(ref_frame[stored_ref[hit]] == frame[hit]))
    checks["ref_unique"] = len(np.unique(stored_ref[hit])) == int(hit.sum())

    # Rematch every frame with the unchanged V2 matchers; collect every reference's outcome.
    op = pd.read_parquet(task["files"]["matches"]["path"])
    op = op[op.protocol.astype(str) == "op_px2"].sort_values(["frame_index", "rank"], kind="stable")
    rc = cand[["row", "col"]].to_numpy(np.float32).astype(np.float64)
    ref_new = np.full(len(cand), -1, np.int64)
    dist_new = np.full(len(cand), np.nan)
    op_rows, n_primary = [], np.zeros(n_frames, np.int64)
    found_rank = np.full(n_ref, -1, np.int64)
    s_near = np.full(n_ref, np.nan)
    n_near = np.zeros(n_ref, np.int64)
    exceptions, greedy_gt_op = 0, 0
    for f in range(n_frames):
        e, r = slice(ev_start[f], ev_start[f + 1]), slice(ref_start[f], ref_start[f + 1])
        local, dist = ranked_matches(rc[e], ref_rc[r], s.radius_px)
        ref_new[e] = np.where(local >= 0, local + ref_start[f], -1)
        dist_new[e] = dist
        n_primary[f] = int(np.count_nonzero(score[e] >= s.threshold))
        pi, ri, d = match_centers(rc[e][:n_primary[f]], ref_rc[r], s.radius_px)
        op_rows.append((np.full(len(pi), f), pi, ri + ref_start[f], d))
        greedy_gt_op += int(np.count_nonzero(local[:n_primary[f]] >= 0) > len(pi))
        o = frame_outcomes(rc[e], score[e], local, ref_rc[r], s.radius_px)
        found_rank[r] = np.where(o["found_rank"] >= 0, o["found_rank"] + ev_start[f], -1)
        s_near[r], n_near[r] = o["s_near"], o["n_near"]
        exceptions += int(o["exceptions"])
    op_new = [np.concatenate([x[i] for x in op_rows]) if op_rows else np.empty(0) for i in range(4)]
    stored_dist = ev.dist_px2.to_numpy(np.float32)
    checks["rematch_ranked_ref"] = np.array_equal(ref_new, stored_ref)
    checks["rematch_ranked_dist"] = bool(np.all((dist_new.astype(np.float32) == stored_dist)
                                                | (np.isnan(dist_new) & np.isnan(stored_dist))))
    checks["rematch_op_px2"] = (len(op) == len(op_new[0])
                                and np.array_equal(op.frame_index.to_numpy(np.int64), op_new[0].astype(np.int64))
                                and np.array_equal(op["rank"].to_numpy(np.int64), op_new[1].astype(np.int64))
                                and np.array_equal(op.ref.to_numpy(np.int64), op_new[2].astype(np.int64))
                                and np.array_equal(op.distance.to_numpy(np.float64), op_new[3].astype(np.float64)))
    strata = strength_strata(strength, ref_frame, s.rank_bins, s.relative_edges, s.strong_max, s.weak_min)
    checks["strata_equal_1a"] = (np.array_equal(strata.weakest, refs.weakest_group.to_numpy(bool))
                                 and np.array_equal(strata.strongest, refs.strongest_group.to_numpy(bool)))
    summary |= {"invariant_greedy_le_op_violations": greedy_gt_op, "competing_exceptions": exceptions,
                "events": len(cand), "references": n_ref, "frames": n_frames}

    # Registered metrics at every row (the point row, 2,000 draws, then 7 single-family rows).
    mm = task["multiplicity"]
    first = next((k for k, v in checks.items() if not v), "")
    if not first:
        par = parity_metrics(score, frame, ref_new, op_new[2].astype(np.int64), n_primary, ref_frame, strength,
                             frame_family, mm, strata)
        saved = read_json(task["files"]["metrics"]["path"])
        with np.load(task["files"]["draws"]["path"]) as z:
            stored = {k: z[k] for k in z.files}
        n_rows = N_DRAWS + 1
        bad = [k for k in (*PARITY_DRAWS, *PARITY_GROUPS)
               if not (_equal(par[k][:n_rows], stored[k]) if k in stored else True)
               or not _equal(par[k][0], saved[k])]
        point = {"frames": n_frames, "references": n_ref, "candidates": len(cand), "predictions": int(n_primary.sum()),
                 "tp_op_px2": len(op_new[0]), "fp_op_px2": int(n_primary.sum()) - len(op_new[0]),
                 "fn_op_px2": n_ref - len(op_new[0]), "ranked_tp_px2": int(hit.sum())}
        bad += [k for k in PARITY_COUNTS if int(saved[k]) != point[k]]
        checks["metrics_1e-9"] = not bad
        summary["parity_metric_failures"] = bad
        first = next((k for k, v in checks.items() if not v), "")
    summary |= {"parity": {k: bool(v) for k, v in checks.items()}, "parity_status": "PASS" if not first else "FAIL",
                "first_failure": first}
    folder = roots.guard(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if first:
        write_json(folder / "parity.json", summary, roots)
        summary["seconds"] = time.monotonic() - t0
        return summary

    # Reference outcomes and the rules.
    s_found = np.where(found_rank >= 0, score[np.maximum(found_rank, 0)], np.nan)
    d_found = np.where(found_rank >= 0, dist_new[np.maximum(found_rank, 0)], np.nan)
    w = reference_weights(strength, ref_frame, frame_family, N_FAMILIES, PRIMARY_ESTIMAND)
    frame_angle = frames.nominal_alpha_mrad.to_numpy(np.int64)
    cells = Cells.build({"frame": frame, "score": score, "ref": ref_new, "dist": dist_new},
                        {"frame": ref_frame, "weight": w.weight, "weak": strata.weakest, "strong": strata.strongest,
                         "s_found": s_found, "s_near": s_near}, frame_family, frame_angle)
    rules, caps_ok, identity = _rules(cells, mm, s)
    curve = _curve(cells, s)
    np.savez_compressed(roots.guard(folder / "rules.npz"), **rules)
    np.savez(roots.guard(folder / "parity_draws.npz"), **par)
    write_csv(folder / "curve.csv", curve, roots)
    write_parquet(folder / "reference_outcomes.parquet", pd.DataFrame({
        "frame_index": ref_frame.astype(np.int16), "family": frame_family[ref_frame].astype(np.int8),
        "angle": frame_angle[ref_frame].astype(np.int8), "weak": strata.weakest, "strong": strata.strongest,
        "weight": w.weight, "found_rank": found_rank.astype(np.int32), "s_found": s_found.astype(np.float32),
        "d_found": d_found, "s_near": s_near.astype(np.float32), "n_near": n_near.astype(np.int16)}), roots)
    summary |= {"caps": caps_ok, "identity_gap": identity, "unique_scores": len(cells.unique),
                "seconds": time.monotonic() - t0}
    write_json(folder / "parity.json", summary, roots)
    files = {n: sha256_file(folder / n) for n in ("rules.npz", "parity_draws.npz", "curve.csv",
                                                  "reference_outcomes.parquet", "parity.json")}
    # The receipt is written last: its presence marks a complete, reusable partition.
    write_json(folder / "receipt.json", {"plan_sha256": task["identity"], "files": files, "summary": summary}, roots)
    return summary


def _rules(cells: Cells, mm: np.ndarray, s: Settings) -> tuple[dict[str, np.ndarray], dict[str, Any], float]:
    """Every rule at every row (pooled, then the angle strata at the pooled cutoff) and the cap properties."""
    cap = cells.cap(mm, s.budgets)
    out: dict[str, np.ndarray] = {}
    worst = {"rate_above_budget": 0, "next_not_above_budget": 0, "cutoff_below_threshold": 0, "exhausted_rows": 0}
    identity = 0.0
    thresholds = {rule_name(b): cap["threshold"][:, i] for i, b in enumerate(s.budgets)}
    thresholds |= {"R050": np.full(len(mm), s.threshold), "END": np.full(len(mm), -np.inf)}
    for i, b in enumerate(s.budgets):
        r = rule_name(b)
        rate, nxt, ex = cap["fp_per_frame"][:, i], cap["next_fp_per_frame"][:, i], cap["exhausted"][:, i] > 0
        worst["rate_above_budget"] += int(np.sum(rate > b + 1e-12))
        worst["next_not_above_budget"] += int(np.sum(~ex & ~(nxt > b)))
        worst["cutoff_below_threshold"] += int(np.sum(cap["cutoff"][:, i] < cap["threshold"][:, i]))
        worst["exhausted_rows"] += int(ex.sum())
        out |= {f"{r}|all|cutoff": cap["cutoff"][:, i], f"{r}|all|next_fp_per_frame": nxt,
                f"{r}|all|exhausted": cap["exhausted"][:, i]}
    for r, thr in thresholds.items():
        out[f"{r}|all|threshold"] = thr
        if r in FIXED_RULES:
            out |= {f"{r}|all|cutoff": thr, f"{r}|all|next_fp_per_frame": np.full(len(mm), np.nan),
                    f"{r}|all|exhausted": np.full(len(mm), float(r == "END"))}
        pooled = cells.evaluate(thr, mm)
        identity = max(identity, float(pooled.pop("identity_gap")[0]))
        if r in [rule_name(b) for b in s.budgets]:
            i = [rule_name(b) for b in s.budgets].index(r)
            worst["rate_mismatch_evaluate"] = max(worst.get("rate_mismatch_evaluate", 0.0),
                                                  float(np.nanmax(np.abs(pooled["fp_per_frame"]
                                                                         - cap["fp_per_frame"][:, i]))))
        out |= {f"{r}|all|{k}": v for k, v in pooled.items()}
        for a in ANGLES:
            stratum = cells.evaluate(thr, mm, np.flatnonzero(cells.angle == a))
            identity = max(identity, float(stratum.pop("identity_gap")[0]))
            out |= {f"{r}|{a}|{k}": stratum[k] for k in ANGLE_KEYS}
    worst["ok"] = (worst["rate_above_budget"] == 0 and worst["next_not_above_budget"] == 0
                   and worst["cutoff_below_threshold"] == 0 and worst["rate_mismatch_evaluate"] <= 1e-9)
    return out, worst, identity


def _curve(cells: Cells, s: Settings) -> pd.DataFrame:
    """Point-row curve: every grid budget and the end of the list."""
    cap = cells.cap(np.ones((1, N_FAMILIES)), s.curve)
    thr = np.r_[cap["threshold"][0], -np.inf]
    m = cells.evaluate(thr, np.ones((len(thr), N_FAMILIES)))
    n = len(s.curve)
    return pd.DataFrame({"budget": np.r_[np.asarray(s.curve), np.nan], "end_of_list": np.r_[np.zeros(n, bool), True],
                         "threshold": thr, "cutoff": np.r_[cap["cutoff"][0], -np.inf],
                         "exhausted": np.r_[cap["exhausted"][0] > 0, True],
                         "next_fp_per_frame": np.r_[cap["next_fp_per_frame"][0], np.nan],
                         **{k: m[k] for k in CURVE_KEYS}})


# ---------------------------------------------------------------------------------------------------------------------
# Matched-coverage localization (two arms, one condition)
# ---------------------------------------------------------------------------------------------------------------------


def intersection_sums(s_a: np.ndarray, s_b: np.ndarray, values: Mapping[str, np.ndarray], family: np.ndarray,
                      multiplicity: np.ndarray, thr_a: np.ndarray, thr_b: np.ndarray) -> dict[str, np.ndarray]:
    """Per draw: sums of ``values`` over references found by both arms (``s >= thr`` of each arm in that draw).

    For each family, references are binned by how many of the distinct thresholds of each arm they pass; a suffix
    cumulative table then answers every draw exactly (no references x draws matrix).

    .. code-block:: python

        out = intersection_sums(sa, sb, {"n": ones, "da": da, "db": db}, fam, mm, ta, tb)
    """
    m = np.atleast_2d(np.asarray(multiplicity, np.float64))
    s_a, s_b = np.asarray(s_a, np.float64), np.asarray(s_b, np.float64)
    ta_u, tb_u = np.unique(thr_a), np.unique(thr_b)
    ka, kb = np.searchsorted(ta_u, thr_a), np.searchsorted(tb_u, thr_b)
    both = ~np.isnan(s_a) & ~np.isnan(s_b)
    out = {k: np.zeros(len(m)) for k in values}
    shape = (len(ta_u) + 1, len(tb_u) + 1)
    for f in range(N_FAMILIES):
        sel = both & (family == f)
        if not sel.any() or not np.any(m[:, f] > 0):
            continue
        # A reference passes draw d iff it clears at least ka[d] + 1 of the sorted distinct thresholds of arm A.
        ja = np.searchsorted(ta_u, s_a[sel], side="right")
        jb = np.searchsorted(tb_u, s_b[sel], side="right")
        flat = ja * shape[1] + jb
        for k, v in values.items():
            table = np.bincount(flat, weights=np.asarray(v, np.float64)[sel], minlength=shape[0] * shape[1])
            suffix = table.reshape(shape)[::-1, ::-1].cumsum(0).cumsum(1)[::-1, ::-1]
            out[k] += m[:, f] * suffix[ka + 1, kb + 1]
    return out


def _matched_task(task: Mapping[str, Any]) -> dict[str, Any]:
    """Worker: matched-coverage sums for one contrast cell (seed pair, condition) at every rule."""
    a = pd.read_parquet(task["left"], columns=["family", "s_found", "d_found"])
    b = pd.read_parquet(task["right"], columns=["s_found", "d_found"])
    with np.load(task["left_rules"]) as za, np.load(task["right_rules"]) as zb:
        thr = {r: (za[f"{r}|all|threshold"], zb[f"{r}|all|threshold"]) for r in task["rules"]}
    fam = a.family.to_numpy(np.int64)
    sa, sb = a.s_found.to_numpy(np.float64), b.s_found.to_numpy(np.float64)
    values = {"n": np.ones(len(a)), "da": a.d_found.to_numpy(np.float64), "db": b.d_found.to_numpy(np.float64)}
    n_ref = task["multiplicity"] @ np.bincount(fam, minlength=N_FAMILIES).astype(np.float64)
    out = {}
    for r, (ta, tb) in thr.items():
        sums = intersection_sums(sa, sb, values, fam, task["multiplicity"], ta, tb)
        out[r] = {"n_common": sums["n"], "mae_left": _div(sums["da"], sums["n"]),
                  "mae_right": _div(sums["db"], sums["n"]), "common_share": _div(sums["n"], n_ref)}
    return {"key": task["key"], "rules": out}


# ---------------------------------------------------------------------------------------------------------------------
# Plan, pins and inputs
# ---------------------------------------------------------------------------------------------------------------------


def load_freeze(cfg: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    """The sealed freeze r3 (``SHA256SUMS`` digest pinned in the configuration; every file re-hashed).

    .. code-block:: python

        matrix, sources = load_freeze(cfg)
    """
    st = cfg["stage03c_replay"]
    folder = Path(st["freeze"]["folder"])
    require(sha256_file(folder / "SHA256SUMS") == st["freeze"]["sha256sums_sha256"], "freeze r3 SHA256SUMS changed")
    sums = snapshot_sums(folder)
    for name in ("DESIGN.md", "matrix.json", "sources.json", "build_freeze_r3.py"):
        pinned(folder, name, sums)
    return read_json(folder / "matrix.json"), read_json(folder / "sources.json")


def settings_agree(cfg: Mapping[str, Any], matrix: Mapping[str, Any]) -> list[str]:
    """Differences between the configuration's rules and the frozen ones (empty when they agree).

    .. code-block:: python

        assert not settings_agree(cfg, matrix)
    """
    st, rules = cfg["stage03c_replay"], matrix["rules"]
    pairs = [("budgets", st["budgets"], rules["budgets_fp_per_frame"]),
             ("primary_budget", st["primary_budget"], rules["primary_budget"]),
             ("practical_budgets", st["practical_budgets"], rules["practical_budgets"]),
             ("threshold", st["threshold"], rules["fixed_threshold"]), ("radius_px", st["radius_px"], rules["radius_px"]),
             ("tau floor", st["rate_tolerance"]["floor"], rules["rate_tolerance"]["floor_fp_per_frame"]),
             ("tau relative", st["rate_tolerance"]["relative"], rules["rate_tolerance"]["relative"]),
             ("curve fine", st["curve"]["fine"], [rules["curve_grid"]["fine"][k] for k in ("start", "stop", "step")]),
             ("curve coarse", st["curve"]["coarse"],
              [rules["curve_grid"]["coarse"][k] for k in ("start", "stop", "step")]),
             ("weak", cfg["stage01"]["metrics"]["weakest_group_min_percentile"],
              rules["strata"]["weakest_min_percentile"]),
             ("strong", cfg["stage01"]["metrics"]["strongest_group_max_percentile"],
              rules["strata"]["strongest_max_percentile"]),
             ("conditions", cfg["stage01"]["physical_weights"], matrix["conditions"])]
    pairs += [(f"reading {k}", st["readings"][k], v) for k, v in (
        ("weak_reference", matrix["readings"]["panel_A"]["reference"]),
        ("intensity_recall_planning", matrix["readings"]["panel_B"]["planning"]),
        ("dominant_share", matrix["readings"]["recommendation"]["dominant_share"]),
        ("family_agreement", matrix["readings"]["recommendation"]["family_agreement"]),
        ("support_share", matrix["readings"]["recommendation"]["support_share"]))]
    return [name for name, a, b in pairs if a != b]


def verify_pins(cfg: Mapping[str, Any], matrix: Mapping[str, Any]) -> dict[str, Any]:
    """Snapshot manifests, the family resamples, the 1A provenance pin and both decision-input files.

    .. code-block:: python

        pins = verify_pins(cfg, matrix)
    """
    st = cfg["stage03c_replay"]
    project = Path(cfg["paths"]["project"])
    pins: dict[str, Any] = {"snapshots": {}, "files": {}}
    for name, snap in st["snapshots"].items():
        folder = Path(snap["path"])
        found = sha256_file(folder / "SHA256SUMS")
        require(found == snap["sha256sums_sha256"] == matrix["snapshots"][name]["sha256sums_sha256"]
                and folder == project / matrix["snapshots"][name]["path"], f"{name}: snapshot manifest changed")
        pins["snapshots"][name] = {"path": str(folder), "sha256sums_sha256": found, "sums": snapshot_sums(folder)}
    s1a = Path(st["snapshots"]["stage01a"]["path"])
    prov = read_json(pinned(s1a, "provenance.json", pins["snapshots"]["stage01a"]["sums"]))
    fw = Path(st["family_weights"]["path"])
    digest = sha256_file(fw)
    require(digest == st["family_weights"]["sha256"] == matrix["shared_inputs"]["family_weights"]["sha256"]
            and prov["source_files"].get(str(fw)) == digest, "family resamples differ from their pins")
    pins["files"][str(fw)] = digest
    for name in ("stage03b", "stage03c"):
        path = pinned(Path(st["snapshots"][name]["path"]), "decision_inputs.json", pins["snapshots"][name]["sums"])
        pins["files"][str(path)] = sha256_file(path)
        pins[f"decision_inputs_{name}"] = read_json(path)
    return pins


def load_shared(cfg: Mapping[str, Any], matrix: Mapping[str, Any], pins: Mapping[str, Any]
                ) -> tuple[dict[str, Path], dict[str, Path], np.ndarray, list[str]]:
    """The pinned 1A frames and references of the four conditions and the (2001, 7) family resamples.

    .. code-block:: python

        frames, references, weights, families = load_shared(cfg, matrix, pins)
    """
    st = cfg["stage03c_replay"]
    s1a = Path(st["snapshots"]["stage01a"]["path"])
    sums = pins["snapshots"]["stage01a"]["sums"]
    project = Path(cfg["paths"]["project"])
    frames, refs = {}, {}
    for c in CONDITIONS:
        for kind, sink in (("frames", frames), ("references", refs)):
            entry = matrix["shared_inputs"][kind][c]
            rel = str((project / entry["path"]).relative_to(s1a))
            require(sums.get(rel) == entry["manifest_sha256"], f"{c} {kind}: frozen digest differs from the manifest")
            sink[c] = pinned(s1a, rel, sums)
    with np.load(st["family_weights"]["path"]) as d:
        families, weights = [str(f) for f in d["families"]], np.asarray(d["weights"], np.float64)
    require(weights.shape == (N_DRAWS + 1, N_FAMILIES) and np.all(weights[0] == 1)
            and np.allclose(weights.sum(1), N_FAMILIES, 0, 0)
            and families == list(matrix["shared_inputs"]["family_weights"]["families"]),
            "unexpected family resample matrix")
    first = pd.read_parquet(frames[CONDITIONS[0]])
    n_frames = {p["frames"] for p in matrix["partitions"]}
    for c in CONDITIONS:
        f = pd.read_parquet(frames[c])
        r = pd.read_parquet(refs[c], columns=["frame_index"])
        require(n_frames == {len(f)} and f.logical_id.tolist() == first.logical_id.tolist()
                and f.family_index.tolist() == first.family_index.tolist()
                and f.nominal_alpha_mrad.tolist() == first.nominal_alpha_mrad.tolist()
                and f.depth_A.tolist() == first.depth_A.tolist(), f"{c}: frame order differs")
        require(np.array_equal(np.bincount(r.frame_index, minlength=len(f)), f.n_references),
                f"{c}: reference counts differ from the frame table")
        require([families[i] for i in f.family_index] == f.family_id.tolist(), f"{c}: family order differs")
        require(set(f.nominal_alpha_mrad.unique().tolist()) == set(ANGLES), f"{c}: unexpected angles")
    return frames, refs, weights, families


def partition_folder(p: Mapping[str, Any]) -> str:
    """Folder name of one partition (unit and condition).

    .. code-block:: python

        partition_folder({"panel": "A", "arm": "IMG", "seed": "h0", "condition": "astig_D"})   # 'A_IMG_h0_astig_D'
    """
    return f"{p['panel']}_{p['arm']}_{p['seed']}_{p['condition']}"


def make_plan(cfg: Mapping[str, Any], run_id: str, matrix: Mapping[str, Any]) -> dict[str, Any]:
    """The registered replay plan; its fingerprint binds every partition receipt (identical resume only).

    .. code-block:: python

        plan = make_plan(cfg, "job_123", matrix)
    """
    st = {k: v for k, v in cfg["stage03c_replay"].items() if k != "workers"}
    m = cfg["stage01"]["metrics"]
    return {"stage": STAGE, "run_id": run_id, "protocol_id": matrix["protocol_id"], "settings": st,
            "strata": {k: m[k] for k in ("weakest_group_min_percentile", "strongest_group_max_percentile",
                                         "rank_bins", "relative_strength_edges")},
            "physical_weights": cfg["stage01"]["physical_weights"],
            "partitions": [p["id"] for p in matrix["partitions"]], "code": _module_files(),
            "v2_config_sha256": cfg["paths"]["v2_config_sha256"],
            "resources": {"request": "CPU m5483 shared: 1 task, 32 logical CPUs, 62464 MB, 2 h",
                          "estimate": "25-60 min; <= 28 GB peak; 0.3-0.6 GB", "gpu": "none"}}


# ---------------------------------------------------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------------------------------------------------


def replay(config: Path | str, run_id: str, workers: int) -> int:
    """Run the replay end to end; return 0 only if every engineering check passed.

    A completed partition (``receipt.json`` with the plan fingerprint and file digests) is reused, so a resubmit with
    the original run ID resumes the identical registered run.

    .. code-block:: python

        status = replay("configs/pilot_v3.yaml", "job_123", 16)
    """
    cfg = load_v3_config(config)
    roots = v3_roots(cfg)
    require(run_id.startswith("job_") and run_id[4:].isdigit(), "expected run ID job_<numeric Slurm ID>")
    out = roots.guard(roots.reports / "stage_03c_replay" / run_id)
    out.mkdir(parents=True, exist_ok=True)
    checks = Checks(out, roots)
    for check in CHECK_IDS:
        checks.set(check, "PENDING", "", "not run")
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        summary = None
        try:
            summary = _execute(cfg, Path(config), roots, out, checks, workers)
            write_report(out, roots, checks, summary)
        except Exception:  # noqa: BLE001 - every failure becomes the readable failure report
            failure = traceback.format_exc()
            log(failure)
            write_report(out, roots, checks, summary, failure)
            return 1
        finally:
            (out / ".lock").unlink(missing_ok=True)
    return 0 if checks.passed() else 1


def _reusable(folder: Path, identity: str) -> bool:
    receipt = folder / "receipt.json"
    if not receipt.exists():
        return False
    r = read_json(receipt)
    require(r.get("plan_sha256") == identity, f"{folder}: partition belongs to another plan; refusing to mix")
    return all((folder / n).exists() and sha256_file(folder / n) == h for n, h in r["files"].items())


def _execute(cfg: Mapping[str, Any], config: Path, roots: V3Roots, out: Path, checks: Checks, workers: int
             ) -> dict[str, Any]:
    from dinoexplora_pilot.v3.fixtures03c_replay import run_replay_fixtures

    started = time.monotonic()
    s = Settings.from_config(cfg)

    # 1. Fixtures before any data is read.
    fixtures = run_replay_fixtures()
    write_csv(out / "fixtures.csv", fixtures, roots)
    n_ok = int((fixtures.status == "PASS").sum())
    checks.set("V3-3CR-fixtures", "PASS" if n_ok == len(fixtures) else "FAIL", "every replay fixture",
               f"{n_ok}/{len(fixtures)}", "fixtures.csv")
    require(n_ok == len(fixtures), "replay fixtures failed; no data was read")

    # 2. Pins: freeze, configuration = freeze, snapshots, family resamples, decision inputs.
    matrix, _ = load_freeze(cfg)
    differ = settings_agree(cfg, matrix)
    require(not differ, f"configuration differs from freeze r3: {differ}")
    pins = verify_pins(cfg, matrix)
    frames, refs, weights, families = load_shared(cfg, matrix, pins)
    checks.set("V3-3CR-pins", "PASS", "freeze r3 SHA256SUMS and files; configuration = frozen rules; 1A/3A/3B/3C "
               "manifests; family resamples (= 1A provenance); both decision_inputs.json",
               f"freeze {cfg['stage03c_replay']['freeze']['sha256sums_sha256'][:12]}; "
               + ", ".join(f"{k} {v['sha256sums_sha256'][:12]}" for k, v in pins["snapshots"].items()),
               "plan.json, inputs.json")
    plan = make_plan(cfg, out.name, matrix)
    identity = fingerprint(plan)
    if (out / "plan.json").exists():
        require(fingerprint(read_json(out / "plan.json")) == identity, "saved plan differs: not an identical resume")
    else:
        write_json(out / "plan.json", plan, roots)
        write_text(out / "config_pilot_v3.yaml", config.read_text(), roots)
    write_json(out / "provenance.json", {
        "git": git_state(), "host": socket.gethostname(), "python": platform.python_version(),
        "config": str(config.resolve()), "config_sha256": sha256_file(config), "plan_sha256": identity,
        "workers": workers, "freeze": cfg["stage03c_replay"]["freeze"]}, roots)

    # 3. Every partition in the worker pool (each re-hashes its own inputs first).
    mm = np.vstack([weights, np.eye(N_FAMILIES)])
    project = Path(cfg["paths"]["project"])
    tasks, reused = [], []
    for p in matrix["partitions"]:
        snap = pins["snapshots"][p["snapshot"]]
        files = {}
        for k in FILES:
            path = project / p["files"][k]["path"]
            rel = str(path.relative_to(Path(snap["path"])))
            require(snap["sums"].get(rel) == p["files"][k]["manifest_sha256"], f"{p['id']}: {k} manifest differs")
            files[k] = {"path": str(path), "manifest_sha256": p["files"][k]["manifest_sha256"]}
        folder = out / "partitions" / partition_folder(p)
        if _reusable(folder, identity):
            reused.append(read_json(folder / "receipt.json")["summary"])
            continue
        tasks.append({"id": p["id"], "unit": p["unit"], "condition": p["condition"], "files": files,
                      "expected": {k: p[k] for k in ("frames", "events", "references", "primary_at_0.5")},
                      "frames": str(frames[p["condition"]]), "references": str(refs[p["condition"]]),
                      "multiplicity": mm, "settings": s, "roots": roots, "folder": str(folder), "identity": identity})
    log(f"{len(tasks)} partitions to replay ({len(reused)} reused) on {workers} workers")
    pool = worker_pool(workers)
    summaries = list(reused)
    try:
        iterator = pool.imap_unordered(analyze_partition, tasks) if pool else map(analyze_partition, tasks)
        for i, r in enumerate(iterator):
            summaries.append(r)
            log(f"[{i + 1}/{len(tasks)}] {r['id']}: parity {r['parity_status']} {r['first_failure']}, "
                f"{r.get('seconds', 0):.0f} s")
        order = {p["id"]: i for i, p in enumerate(matrix["partitions"])}
        summaries.sort(key=lambda r: order[r["id"]])
        parity = pd.DataFrame([{"id": r["id"], "unit": r["unit"], "condition": r["condition"],
                                "status": r["parity_status"], "first_failure": r["first_failure"],
                                "events": r.get("events"), "references": r.get("references"),
                                "greedy_gt_op_frames": r.get("invariant_greedy_le_op_violations"),
                                "competing_exceptions": r.get("competing_exceptions"),
                                "identity_gap": r.get("identity_gap"), "caps_ok": (r.get("caps") or {}).get("ok"),
                                "seconds": r.get("seconds"), **{f"check_{k}": v for k, v in r["parity"].items()}}
                               for r in summaries])
        write_csv(out / "parity.csv", parity, roots)
        inputs = [x for r in summaries for x in r["inputs"]]
        s1a = Path(pins["snapshots"]["stage01a"]["path"])
        for v in [*frames.values(), *refs.values()]:
            digest, manifest = sha256_file(v), pins["snapshots"]["stage01a"]["sums"][str(Path(v).relative_to(s1a))]
            inputs.append({"path": str(v), "sha256": digest, "manifest_sha256": manifest, "ok": digest == manifest})
        inputs += [{"path": k, "sha256": v, "manifest_sha256": v, "ok": True} for k, v in pins["files"].items()]
        write_json(out / "inputs.json", {"files": inputs, "count": len(inputs),
                                         "bytes": sum(Path(x["path"]).stat().st_size for x in inputs)}, roots)
        n_in = sum(x["ok"] for x in inputs)
        checks.set("V3-3CR-inputs", "PASS" if n_in == len(inputs) else "FAIL",
                   "every consumed file re-hashed and equal to its snapshot manifest", f"{n_in}/{len(inputs)} files",
                   "inputs.json")
        n_pass = int((parity.status == "PASS").sum())
        failed_panels = sorted({u.split(":")[0] for u in parity[parity.status != "PASS"].unit})
        checks.set("V3-3CR-parity", "PASS" if n_pass == len(parity) == len(matrix["partitions"]) else "FAIL",
                   "joins, ranks, global rows, ranked and op_px2 rematch, strata, registered metrics (1e-9)",
                   f"{n_pass}/{len(parity)} partitions; failed panels {failed_panels or 'none'}", "parity.csv")
        if failed_panels:
            first = parity[parity.status != "PASS"].iloc[0]
            require(False, f"parity failed in panel(s) {failed_panels}; first: {first.id} {first.first_failure}")
        exc = int(parity.competing_exceptions.sum())
        gt = int(parity.greedy_gt_op_frames.sum())
        gap = float(parity.identity_gap.max())
        checks.set("V3-3CR-invariants", "PASS" if exc == 0 and gt == 0 and gap <= 1e-12 else "FAIL",
                   "greedy TP <= op TP at 0.5 in every frame; no competing-assignment exception; categories sum to 1 "
                   "and found = recall in every cell", f"greedy > op in {gt} frames; {exc} exceptions; max identity "
                   f"gap {gap:.1e}", "parity.csv")
        caps_ok = bool(parity.caps_ok.all())
        checks.set("V3-3CR-caps", "PASS" if caps_ok else "FAIL",
                   "achieved rate <= B; next group > B unless exhausted; cutoff >= last group score; the evaluated "
                   "rate equals the bisection's", f"{int(parity.caps_ok.sum())}/{len(parity)} partitions",
                   "parity.csv")

        # 4. Summaries in the parent (matched-coverage sums in the pool).
        summary = summarize(cfg, out, roots, matrix, pins, mm, s, families, pool, checks)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    missing = [p for p in matrix["partitions"] if not (out / "partitions" / partition_folder(p) / "receipt.json")
               .exists()]
    tables = ["plan.json", "provenance.json", "fixtures.csv", "parity.csv", "inputs.json", "decision_parity.csv",
              "operating.csv", "contrasts.csv", "rate_match.csv", "localization_matched.csv", "transitions.csv",
              "curves.csv", "family_effects.csv", "readings.json"]
    absent = [t for t in tables if not (out / t).exists()]
    checks.set("V3-3CR-integrity", "PASS" if not missing and not absent else "FAIL",
               "one receipt per partition bound to the plan; every summary table written",
               f"{len(matrix['partitions']) - len(missing)}/{len(matrix['partitions'])} receipts; missing tables "
               f"{absent or 'none'}", "partitions/*/receipt.json")
    seconds = [r.get("seconds", 0.0) for r in summaries if r.get("seconds")]
    write_json(out / "resources.json", {
        "minutes": (time.monotonic() - started) / 60, "workers": workers,
        "partition_seconds_median": float(np.median(seconds)) if seconds else None,
        "partition_seconds_max": float(np.max(seconds)) if seconds else None,
        "peak_parent_memory_GB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
        "peak_children_memory_GB": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e6,
        "output_GB": sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e9, "gpu": "none"}, roots)
    log(f"Stage 3C replay finished in {(time.monotonic() - started) / 60:.1f} min")
    return summary


# ---------------------------------------------------------------------------------------------------------------------
# Summary tables
# ---------------------------------------------------------------------------------------------------------------------


@dataclass
class Evidence:
    """Saved rule draws of every partition, keyed ``(unit, condition)``, with the composite over conditions.

    .. code-block:: python

        ev = Evidence.load(out, matrix, weights)
        ev.value("A:IMG:h0", COMPOSITE, "B650|all|recall_weak")
    """

    draws: dict[tuple[str, str], dict[str, np.ndarray]]
    parity: dict[tuple[str, str], dict[str, np.ndarray]]
    weights: Mapping[str, float]

    @classmethod
    def load(cls, out: Path, matrix: Mapping[str, Any], weights: Mapping[str, float]) -> "Evidence":
        """Read every partition's ``rules.npz`` and ``parity_draws.npz``.

        .. code-block:: python

            ev = Evidence.load(out, matrix, cfg["stage01"]["physical_weights"])
        """
        draws, parity = {}, {}
        for p in matrix["partitions"]:
            folder = out / "partitions" / partition_folder(p)
            with np.load(folder / "rules.npz") as z:
                draws[(p["unit"], p["condition"])] = {k: z[k] for k in z.files}
            with np.load(folder / "parity_draws.npz") as z:
                parity[(p["unit"], p["condition"])] = {k: z[k] for k in z.files}
        return cls(draws, parity, weights)

    def value(self, unit: str, cond: str, key: str, source: str = "draws") -> np.ndarray:
        """Draws of one key for a unit in a condition or the composite (condition-weighted inside every row).

        .. code-block:: python

            ev.value("B:original:shared", "physical_mean", "B25|all|wrecall")
        """
        store = self.draws if source == "draws" else self.parity
        if cond == COMPOSITE:
            return sum(w * store[(unit, c)][key] for c, w in self.weights.items())
        return store[(unit, cond)][key]

    def keys(self) -> list[str]:
        """Every saved key (identical for all partitions)."""
        return sorted(next(iter(self.draws.values())))


def arm_units(matrix: Mapping[str, Any]) -> dict[str, list[str]]:
    """Units of every arm (seed means are taken inside every draw).

    .. code-block:: python

        arm_units(matrix)["A:IMG"]   # ['A:IMG:h0', 'A:IMG:h1']
    """
    out: dict[str, list[str]] = {}
    for u in matrix["units"]:
        panel, arm, _ = u.split(":")
        out.setdefault(f"{panel}:{arm}", []).append(u)
    return out


def _outcome_keys(rules: Sequence[str]) -> list[tuple[str, str, str]]:
    keys = [(r, "all", m) for r in rules for m in OUTCOMES]
    keys += [(r, str(a), m) for r in rules for a in ANGLES for m in ANGLE_KEYS if m not in ("frames", "fp")]
    return keys


def decision_parity(ev: Evidence, pins: Mapping[str, Any]) -> pd.DataFrame:
    """The full-precision 3B (H1/e020) and 3C (e050) decision inputs rebuilt from the rematched partitions.

    .. code-block:: python

        table = decision_parity(ev, pins)
    """
    irap, wrec = f"irap_px2__{PRIMARY_ESTIMAND}", f"wrecall_op_px2__{PRIMARY_ESTIMAND}"
    weak = "recall_weakest_group_op_px2"
    phys, pois, orig = ["B:physical:s0", "B:physical:s1"], ["B:poisson_only:s0", "B:poisson_only:s1"], \
        ["B:original:shared"] * 2
    hyb, img, wf = ["A:HYB-orig:h0", "A:HYB-orig:h1"], ["A:IMG:h0", "A:IMG:h1"], ["A:HYB-wf:h0", "A:HYB-wf:h1"]
    specs = [("3B H1/e020", "primary", phys, orig, irap), ("3B H1/e020", "ap", phys, orig, "ap_px2"),
             ("3B H1/e020", "weakest", phys, orig, weak), ("3B H1/e020", "intensity_recall", phys, orig, wrec),
             ("3B H1/e020", "poisson", pois, orig, irap), ("3B H1/e020", "physical_poisson", phys, pois, irap),
             ("3C e050", "delta_IMG", hyb, img, irap), ("3C e050", "delta_wf", hyb, wf, irap),
             ("3C e050", "ap", hyb, img, "ap_px2"), ("3C e050", "weakest", hyb, img, weak)]
    rows = []
    for source, name, left, right, metric in specs:
        d, seeds = seed_pair([ev.value(u, COMPOSITE, metric, "parity") for u in left],
                             [ev.value(u, COMPOSITE, metric, "parity") for u in right])
        mine = interval(d, N_DRAWS)
        rec = (pins["decision_inputs_stage03b"]["detectors"]["H1/e020"]["contrasts"][name] if source.startswith("3B")
               else pins["decision_inputs_stage03c"]["budgets"]["e050"]["contrasts"][name])
        diffs = [abs(mine[k] - rec[k]) for k in ("estimate", "low_95", "high_95")]
        diffs += [abs(a - b) for a, b in zip(seeds, rec["seeds"], strict=True)]
        rows.append({"source": source, "contrast": name, "metric": metric, "estimate": mine["estimate"],
                     "low_95": mine["low_95"], "high_95": mine["high_95"], "seed0": seeds[0], "seed1": seeds[1],
                     "families_positive": mine["families_positive"], "recorded_estimate": rec["estimate"],
                     "recorded_families_positive": rec["families_positive"], "max_abs_difference": max(diffs),
                     "ok": max(diffs) <= TOL and mine["families_positive"] == rec["families_positive"]})
    rows.append({"source": "3C e050", "contrast": "delta_rp", "metric": irap, "ok": True,
                 "note": "NOT_APPLICABLE: HYB-rp lies outside the 44 partitions"})
    return pd.DataFrame(rows)


def operating_table(ev: Evidence, matrix: Mapping[str, Any], rules: Sequence[str]) -> pd.DataFrame:
    """Every unit and arm (seed mean) at every rule: point, 95% interval and defined draws, per condition and composite.

    .. code-block:: python

        table = operating_table(ev, matrix, s.rules())
    """
    groups = {u: [u] for u in matrix["units"]} | {f"{a}:mean": us for a, us in arm_units(matrix).items()
                                                   if len(us) > 1}
    per_condition = ("next_fp_per_frame", "exhausted", "cutoff")
    keys = [(r, "all", m) for r in rules for m in (*OUTCOMES, *per_condition)]
    keys += [(r, str(a), m) for r in rules for a in ANGLES for m in ANGLE_KEYS if m not in ("frames", "fp")]
    rows = []
    for name, units in groups.items():
        for cond in (*CONDITIONS, COMPOSITE):
            for r, scope, m in keys:
                # Angle strata are reported on the composite; cutoffs and flags only per condition.
                if (cond != COMPOSITE and scope != "all") or (cond == COMPOSITE and m in per_condition):
                    continue
                d = np.mean([ev.value(u, cond, f"{r}|{scope}|{m}") for u in units], axis=0)
                rows.append({"unit": name, "rule": r, "scope": scope, "condition": cond, "metric": m,
                             **summarize_draws(d[:N_DRAWS + 1])})
    return pd.DataFrame(rows)


def contrast_table(ev: Evidence, matrix: Mapping[str, Any], rules: Sequence[str], primary: str) -> pd.DataFrame:
    """Paired, condition-weighted contrasts of the freeze at every rule, plus the change from R050 to the primary cap.

    .. code-block:: python

        table = contrast_table(ev, matrix, s.rules(), "B650")
    """
    rows = []
    for cid, spec in matrix["contrasts"].items():
        for r, scope, m in _outcome_keys(rules):
            for cond in (*CONDITIONS, COMPOSITE):
                if cond != COMPOSITE and scope != "all":
                    continue
                d, seeds = seed_pair([ev.value(u, cond, f"{r}|{scope}|{m}") for u in spec["left"]],
                                     [ev.value(u, cond, f"{r}|{scope}|{m}") for u in spec["right"]])
                rows.append(contrast_row(d, seeds, N_DRAWS, None, contrast=cid, label=spec["label"], rule=r,
                                         scope=scope, condition=cond, metric=m))
        for m in OUTCOMES:
            change = []
            for rule in (primary, "R050"):
                change.append(seed_pair([ev.value(u, COMPOSITE, f"{rule}|all|{m}") for u in spec["left"]],
                                        [ev.value(u, COMPOSITE, f"{rule}|all|{m}") for u in spec["right"]]))
            d = change[0][0] - change[1][0]
            seeds = [a - b for a, b in zip(change[0][1], change[1][1], strict=True)]
            rows.append(contrast_row(d, seeds, N_DRAWS, None, contrast=cid, label=spec["label"],
                                     rule=f"{primary}-R050", scope="all", condition=COMPOSITE, metric=m))
    return pd.DataFrame(rows)


def rate_match_table(ev: Evidence, matrix: Mapping[str, Any], s: Settings) -> pd.DataFrame:
    """Rate matching and exhaustion of every contrast at every cap: per cell and per contrast.

    .. code-block:: python

        table = rate_match_table(ev, matrix, s)
    """
    rows = []
    for cid, spec in matrix["contrasts"].items():
        for b in s.budgets:
            r, tau = rule_name(b), s.tau(b)
            matched_all = np.ones(N_DRAWS + 1, bool)
            exhausted_any = False
            for i, (lu, ru) in enumerate(zip(spec["left"], spec["right"], strict=True)):
                for cond in CONDITIONS:
                    fl, fr = (ev.value(u, cond, f"{r}|all|fp_per_frame")[:N_DRAWS + 1] for u in (lu, ru))
                    ok = np.abs(fl - fr) <= tau
                    matched_all &= ok
                    ex = [bool(ev.value(u, cond, f"{r}|all|exhausted")[0]) for u in (lu, ru)]
                    exhausted_any |= any(ex)
                    rows.append({"contrast": cid, "rule": r, "tau": tau, "cell": f"seed{i}:{cond}", "left": lu,
                                 "right": ru, "left_fp_per_frame": fl[0], "right_fp_per_frame": fr[0],
                                 "left_next": ev.value(lu, cond, f"{r}|all|next_fp_per_frame")[0],
                                 "right_next": ev.value(ru, cond, f"{r}|all|next_fp_per_frame")[0],
                                 "point_matched": bool(ok[0]), "share_draws_matched": float(ok[1:].mean()),
                                 "left_exhausted": ex[0], "right_exhausted": ex[1]})
            rows.append({"contrast": cid, "rule": r, "tau": tau, "cell": "contrast", "point_matched": bool(matched_all[0]),
                         "share_draws_matched": float(matched_all[1:].mean()), "left_exhausted": exhausted_any,
                         "right_exhausted": exhausted_any,
                         "label": "" if matched_all[0] and not exhausted_any else
                         "exhausted" if exhausted_any else "tie-limited"})
    return pd.DataFrame(rows)


def matched_localization(out: Path, matrix: Mapping[str, Any], ev: Evidence, mm: np.ndarray, rules: Sequence[str],
                         pool: Any) -> pd.DataFrame:
    """Localization at matched coverage: each contrast cell's common found set, composite and seed-paired.

    .. code-block:: python

        table = matched_localization(out, matrix, ev, mm, s.rules(), pool)
    """
    folders = {(p["unit"], p["condition"]): out / "partitions" / partition_folder(p) for p in matrix["partitions"]}
    tasks = []
    for cid, spec in matrix["contrasts"].items():
        for i, (lu, ru) in enumerate(zip(spec["left"], spec["right"], strict=True)):
            for cond in CONDITIONS:
                lf, rf = folders[(lu, cond)], folders[(ru, cond)]
                tasks.append({"key": (cid, i, cond), "left": str(lf / "reference_outcomes.parquet"),
                              "right": str(rf / "reference_outcomes.parquet"), "left_rules": str(lf / "rules.npz"),
                              "right_rules": str(rf / "rules.npz"), "rules": list(rules), "multiplicity": mm})
    results = pool.map(_matched_task, tasks) if pool else [_matched_task(t) for t in tasks]
    sums = {r["key"]: r["rules"] for r in results}
    rows = []
    for cid, spec in matrix["contrasts"].items():
        n_seeds = len(spec["left"])
        for rule in rules:
            for m in ("mae_left", "mae_right", "mae_difference", "common_share"):
                for cond in (*CONDITIONS, COMPOSITE):
                    per_seed = [sum(w * _matched_value(sums[(cid, i, c)][rule], m) for c, w in ev.weights.items())
                                if cond == COMPOSITE else _matched_value(sums[(cid, i, cond)][rule], m)
                                for i in range(n_seeds)]
                    d = np.mean(per_seed, axis=0)
                    rows.append(contrast_row(d, [float(x[0]) for x in per_seed], N_DRAWS, None, contrast=cid,
                                             label=spec["label"], rule=rule, condition=cond, metric=m))
    return pd.DataFrame(rows)


def _matched_value(x: Mapping[str, np.ndarray], metric: str) -> np.ndarray:
    """One matched-coverage quantity of a contrast cell (the MAE difference is left minus right)."""
    return x["mae_left"] - x["mae_right"] if metric == "mae_difference" else x[metric]


def transition_table(out: Path, matrix: Mapping[str, Any], rules: Sequence[str]) -> pd.DataFrame:
    """Point-row reference transitions in both directions, per contrast seed pair, condition, rule and stratum.

    .. code-block:: python

        table = transition_table(out, matrix, s.rules())
    """
    folders = {(p["unit"], p["condition"]): out / "partitions" / partition_folder(p) for p in matrix["partitions"]}
    rows = []
    for cid, spec in matrix["contrasts"].items():
        for i, (lu, ru) in enumerate(zip(spec["left"], spec["right"], strict=True)):
            for cond in CONDITIONS:
                a = pd.read_parquet(folders[(lu, cond)] / "reference_outcomes.parquet",
                                    columns=["s_found", "weak", "strong"])
                b = pd.read_parquet(folders[(ru, cond)] / "reference_outcomes.parquet", columns=["s_found"])
                with np.load(folders[(lu, cond)] / "rules.npz") as za, np.load(folders[(ru, cond)] / "rules.npz") as zb:
                    thr = {r: (float(za[f"{r}|all|threshold"][0]), float(zb[f"{r}|all|threshold"][0])) for r in rules}
                sa, sb = a.s_found.to_numpy(np.float64), b.s_found.to_numpy(np.float64)
                for r, (ta, tb) in thr.items():
                    fa, fb = ~np.isnan(sa) & (sa >= ta), ~np.isnan(sb) & (sb >= tb)
                    for stratum, member in (("all", np.ones(len(a), bool)), ("weak", a.weak.to_numpy(bool)),
                                            ("strong", a.strong.to_numpy(bool))):
                        rows.append({"contrast": cid, "seed_pair": i, "left": lu, "right": ru, "condition": cond,
                                     "rule": r, "stratum": stratum, "references": int(member.sum()),
                                     "left_only": int((member & fa & ~fb).sum()),
                                     "right_only": int((member & ~fa & fb).sum()),
                                     "both": int((member & fa & fb).sum()), "neither": int((member & ~fa & ~fb).sum())})
    return pd.DataFrame(rows)


def family_effects(ev: Evidence, matrix: Mapping[str, Any], families: Sequence[str], s: Settings) -> pd.DataFrame:
    """The seven single-family values of the key contrasts (composite, seed-paired).

    .. code-block:: python

        table = family_effects(ev, matrix, families, s)
    """
    primary = rule_name(s.primary)
    keys = [("A1", primary, "recall_weak"), ("A1", "R050", "recall_weak"), ("A2", primary, "recall_weak")]
    keys += [(c, rule_name(b), "wrecall") for c in ("B1", "B3") for b in s.practical]
    keys += [("B1", primary, "wrecall"), ("B1", "B25", "recall_weak")]
    rows = []
    for cid, rule, metric in keys:
        spec = matrix["contrasts"][cid]
        d, _ = seed_pair([ev.value(u, COMPOSITE, f"{rule}|all|{metric}") for u in spec["left"]],
                         [ev.value(u, COMPOSITE, f"{rule}|all|{metric}") for u in spec["right"]])
        for j, fam in enumerate(families):
            rows.append({"contrast": cid, "label": spec["label"], "rule": rule, "metric": metric, "family_index": j,
                         "family_id": fam, "value": float(d[N_DRAWS + 1 + j]), "point": float(d[0])})
    return pd.DataFrame(rows)


def curve_table(out: Path, matrix: Mapping[str, Any]) -> pd.DataFrame:
    """Every partition's point-row curve in one table.

    .. code-block:: python

        curves = curve_table(out, matrix)
    """
    parts = []
    for p in matrix["partitions"]:
        c = pd.read_csv(out / "partitions" / partition_folder(p) / "curve.csv")
        parts.append(c.assign(unit=p["unit"], panel=p["panel"], arm=p["arm"], seed=p["seed"], condition=p["condition"]))
    return pd.concat(parts, ignore_index=True)


def _row(table: pd.DataFrame, **match: Any) -> dict[str, Any]:
    sel = np.ones(len(table), bool)
    for k, v in match.items():
        sel &= table[k].to_numpy() == v
    require(int(sel.sum()) == 1, f"expected one row for {match}, found {int(sel.sum())}")
    return table[sel].iloc[0].to_dict()


def readings(ct: pd.DataFrame, rm: pd.DataFrame, ev: Evidence, matrix: Mapping[str, Any], s: Settings,
             rd: Mapping[str, Any]) -> dict[str, Any]:
    """The predeclared readings of freeze Section 5 (descriptive; the scientific decision stays PENDING).

    .. code-block:: python

        record = readings(contrasts, rate_match, ev, matrix, s, cfg["stage03c_replay"]["readings"])
    """
    primary = rule_name(s.primary)
    a = _row(ct, contrast="A1", rule=primary, scope="all", condition=COMPOSITE, metric="recall_weak")
    a050 = _row(ct, contrast="A1", rule="R050", scope="all", condition=COMPOSITE, metric="recall_weak")
    change = _row(ct, contrast="A1", rule=f"{primary}-R050", scope="all", condition=COMPOSITE, metric="recall_weak")
    ref = float(rd["weak_reference"])
    label = ("LOSS_PERSISTS_AT_MATCHED_BURDEN" if a["high_95"] < ref else "LOSS_BOUNDED_WITHIN_0.03"
             if a["low_95"] > ref else "UNRESOLVED")
    rate = _row(rm, contrast="A1", rule=primary, cell="contrast")
    panel_a = {"contrast": "HYB-orig - IMG", "metric": "weakest-quarter recall", "rule": primary,
               "estimate": a["estimate"], "low_95": a["low_95"], "high_95": a["high_95"],
               "seeds": [a["seed0"], a["seed1"]], "families_positive": a["families_positive"], "reading": label,
               "at_R050": {k: a050[k] for k in ("estimate", "low_95", "high_95")},
               "change_cap_minus_R050": {k: change[k] for k in ("estimate", "low_95", "high_95")},
               # Defined only when HYB-orig loses weak recall at 0.5 (otherwise there is no gap to remove).
               "share_of_R050_gap_removed": (1 - a["estimate"] / a050["estimate"]) if a050["estimate"] < 0 else None,
               "rate_matched_point": bool(rate["point_matched"]), "share_draws_rate_matched": rate["share_draws_matched"],
               "flag": rate["label"]}
    panel_b: dict[str, Any] = {"contrast": "physical - original", "metric": "intensity-weighted recall",
                               "planning": float(rd["intensity_recall_planning"]), "budgets": {}}
    for b in s.practical:
        r = rule_name(b)
        x = _row(ct, contrast="B1", rule=r, scope="all", condition=COMPOSITE, metric="wrecall")
        y = _row(ct, contrast="B3", rule=r, scope="all", condition=COMPOSITE, metric="wrecall")
        rr = _row(rm, contrast="B1", rule=r, cell="contrast")
        ok_rate = bool(rr["point_matched"]) and not bool(rr["left_exhausted"])
        plan = panel_b["planning"]
        reading = ("PRACTICAL_GAIN" if x["estimate"] >= plan and x["seed0"] > 0 and x["seed1"] > 0
                   and x["low_95"] > 0 and ok_rate else "NO_PRACTICAL_GAIN" if x["high_95"] < plan else "UNRESOLVED")
        panel_b["budgets"][r] = {
            "estimate": x["estimate"], "low_95": x["low_95"], "high_95": x["high_95"], "seeds": [x["seed0"], x["seed1"]],
            "families_positive": x["families_positive"], "rate_matched_point": bool(rr["point_matched"]),
            "share_draws_rate_matched": rr["share_draws_matched"], "flag": rr["label"], "reading": reading,
            "physical_minus_poisson": {"estimate": y["estimate"], "low_95": y["low_95"], "high_95": y["high_95"],
                                       "seeds": [y["seed0"], y["seed1"]],
                                       "supported": bool(y["seed0"] > 0 and y["seed1"] > 0 and y["low_95"] > 0)}}
    labels = [v["reading"] for v in panel_b["budgets"].values()]
    panel_b["answer"] = ("YES" if all(x == "PRACTICAL_GAIN" for x in labels) else
                         "NO" if all(x == "NO_PRACTICAL_GAIN" for x in labels) else "MIXED")
    panel_b["registered_3b"] = "NO_MEANINGFUL_GAIN (H1/e020 IR-AP; unchanged by this replay)"
    return {"panel_A": panel_a, "panel_B": panel_b, "recommendation": recommendation(ev, matrix, s, rd),
            "registered": {"3B": "NO_MEANINGFUL_GAIN", "3C-1": "INCONCLUSIVE"},
            "scientific_decision": "PENDING", "note": "readings are descriptive; verification decides"}


def miss_shares(ev: Evidence, units: Sequence[str], rule: str, scope: str = "all") -> np.ndarray:
    """IMG-style miss shares (generation, ranking, competing) of the weakest quarter, seed mean, every row.

    Returns ``(3, rows)``: each column sums to 1 where the arm has weak misses (NaN otherwise).

    .. code-block:: python

        shares = miss_shares(ev, ["A:IMG:h0", "A:IMG:h1"], "B650")
    """
    parts = np.stack([np.mean([ev.value(u, COMPOSITE, f"{rule}|{scope}|cat_weak_{c}") for u in units], axis=0)
                      for c in CATEGORIES[1:]])
    return _div(parts, parts.sum(0, keepdims=True))


def recommendation(ev: Evidence, matrix: Mapping[str, Any], s: Settings, rd: Mapping[str, Any]) -> dict[str, Any]:
    """Freeze Section 5.3: exactly one next direction from IMG's own weakest-quarter misses at the primary cap.

    .. code-block:: python

        rec = recommendation(ev, matrix, s, cfg["stage03c_replay"]["readings"])
    """
    spec = matrix["readings"]["recommendation"]
    units = arm_units(matrix)["A:IMG"]
    primary = rule_name(s.primary)
    shares = miss_shares(ev, units, primary)
    names = CATEGORIES[1:]
    point = {n: float(shares[i, 0]) for i, n in enumerate(names)}
    fam = shares[:, N_DRAWS + 1:]
    family_top = [names[int(np.nanargmax(fam[:, j]))] if np.isfinite(fam[:, j]).any() else "none"
                  for j in range(N_FAMILIES)]
    context = {rule_name(b): dict(zip(names, map(float, miss_shares(ev, units, rule_name(b))[:, 0]), strict=True))
               for b in s.practical}
    context["4mrad_B650"] = dict(zip(names, map(float, miss_shares(ev, units, primary, "4")[:, 0]), strict=True))
    weak_misses = 1 - float(np.mean([ev.value(u, COMPOSITE, f"{primary}|all|cat_weak_found")[0] for u in units]))
    if not np.isfinite(list(point.values())).all() or weak_misses <= 0:
        step, choice = "c", "none"
    else:
        top = max(point, key=point.get)
        if point[top] >= float(rd["dominant_share"]) and family_top.count(top) >= int(rd["family_agreement"]):
            step, choice = "a", top
        else:
            supported = [c for c in spec["cost_order"] if point[c] >= float(rd["support_share"])]
            step, choice = "b", supported[0] if supported else top
    return {"arm": "IMG (h0, h1 mean)", "rule": primary, "weak_miss_fraction": weak_misses, "shares": point,
            "family_largest": family_top, "step": step, "category": choice,
            "recommendation": spec["map"].get(choice, "retain IMG; no new experiment"), "context": context,
            "status": "rule output; a separate PI decision is required before any experiment"}


def summarize(cfg: Mapping[str, Any], out: Path, roots: V3Roots, matrix: Mapping[str, Any], pins: Mapping[str, Any],
              mm: np.ndarray, s: Settings, families: Sequence[str], pool: Any, checks: Checks) -> dict[str, Any]:
    """Every summary table, the decision parity check and the readings.

    .. code-block:: python

        summary = summarize(cfg, out, roots, matrix, pins, mm, s, families, pool, checks)
    """
    ev = Evidence.load(out, matrix, cfg["stage01"]["physical_weights"])
    dp = decision_parity(ev, pins)
    write_csv(out / "decision_parity.csv", dp, roots)
    ok = bool(dp.ok.all())
    checks.set("V3-3CR-decision-parity", "PASS" if ok else "FAIL",
               "3B H1/e020 (6) and 3C e050 (4) decision inputs: estimate, bounds, seeds within 1e-9, families exact",
               f"{int(dp.ok.sum()) - 1}/{len(dp) - 1} equal (delta_rp not applicable); max |diff| "
               f"{dp.max_abs_difference.max():.1e}", "decision_parity.csv")
    require(ok, "decision inputs not reproduced; see decision_parity.csv")
    rules = s.rules()
    tables: dict[str, pd.DataFrame] = {
        "operating": operating_table(ev, matrix, rules),
        "contrasts": contrast_table(ev, matrix, rules, rule_name(s.primary)),
        "rate_match": rate_match_table(ev, matrix, s),
        "localization_matched": matched_localization(out, matrix, ev, mm, rules, pool),
        "transitions": transition_table(out, matrix, rules),
        "family_effects": family_effects(ev, matrix, families, s),
        "curves": curve_table(out, matrix)}
    for name, table in tables.items():
        write_csv(out / f"{name}.csv", table, roots)
    record = readings(tables["contrasts"], tables["rate_match"], ev, matrix, s, cfg["stage03c_replay"]["readings"])
    write_json(out / "readings.json", record, roots)
    return {"tables": tables, "readings": record, "decision_parity": dp}


# ---------------------------------------------------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------------------------------------------------


def _fmt(r: Mapping[str, Any], digits: int = 4) -> str:
    return f"{r['estimate']:+.{digits}f} [{r['low_95']:+.{digits}f}, {r['high_95']:+.{digits}f}]"


def _arm_lines(op: pd.DataFrame, units: Sequence[str], rules: Sequence[str]) -> list[str]:
    metrics = ("fp_per_frame", "recall", "wrecall", "recall_strong", "recall_weak", "precision", "mae")
    lines = ["| Arm | Rule | FP/frame | Recall | Intensity-weighted | Strongest 10% | Weakest 25% | Precision | MAE px |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    sel = op[(op.condition == COMPOSITE) & (op.scope == "all")]
    for u in units:
        for r in rules:
            vals = sel[(sel.unit == u) & (sel.rule == r)].set_index("metric").estimate
            lines.append(f"| {u} | {r} | " + " | ".join(f"{vals.get(m, float('nan')):.4f}" if m != "fp_per_frame"
                                                         else f"{vals.get(m, float('nan')):.1f}" for m in metrics)
                         + " |")
    return lines


def write_report(out: Path, roots: V3Roots, checks: Checks, summary: Mapping[str, Any] | None,
                 failure: str = "") -> None:
    """``REPORT.md``, ``stage.json`` and ``decision.json``: engineering status first, then the frozen readings.

    .. code-block:: python

        write_report(out, roots, checks, summary)
    """
    lines = [f"# {TITLE}", "", (f"Run `{out.name}`, written {time.strftime('%Y-%m-%d %H:%M:%S %Z')}. Protocol `3C-R3` "
             "(freeze `reports/v3/stage_03c/freeze_r3`). Retrospective and descriptive: development labels set every "
             "cap cutoff; none is a deployable threshold."), "", "## Registered conclusions (unchanged by this replay)",
             "", "- 3B H1/e020 physical − original IR-AP +0.0021 [−0.0016, +0.0043]: **NO_MEANINGFUL_GAIN**.",
             ("- 3C-1 e050 HYB-orig − IMG IR-AP +0.0172 [−0.0050, +0.0447], weakest-quarter guard −0.0598 "
             "[−0.0823, −0.0451]: **INCONCLUSIVE**."), "", "## Engineering checks", "",
             "| Check | Status | Expected | Observed |", "|---|---|---|---|"]
    lines += [f"| {r['id']} | {r['status']} | {r['expected']} | {r['observed']} |" for r in checks.rows.values()]
    if failure:
        lines += ["", "## Failure", "", "```", failure.strip()[-4000:], "```", "",
                  ("Nothing is interpreted. Repair the first cause above, then resume the identical registered run "
                   f"with `sbatch slurm/v3_stage03c_replay.sbatch {out.name.removeprefix('job_')}`.")]
    engineering = "PASS" if checks.passed() and not failure else "FAIL"
    if summary is not None and "readings" in summary:
        rd, tb = summary["readings"], summary["tables"]
        a, b, rec = rd["panel_A"], rd["panel_B"], rd["recommendation"]
        lines += ["", "## Panel A at the primary cap (descriptive)", "",
                  (f"- Weakest-quarter recall, HYB-orig − IMG at {a['rule']}: {_fmt(a)} (seeds "
                  f"{a['seeds'][0]:+.4f}, {a['seeds'][1]:+.4f}; {a['families_positive']}/7 families positive): "
                  f"**{a['reading']}** against −0.03. Rate-matched at the point row: {a['rate_matched_point']} "
                  f"({a['share_draws_rate_matched']:.1%} of draws) {a['flag']}."),
                  f"- Same matcher at ranked 0.5: {_fmt(a['at_R050'])}; change cap − 0.5: "
                  f"{_fmt(a['change_cap_minus_R050'])}; share of the 0.5 gap removed at matched burden: "
                  + (f"{a['share_of_R050_gap_removed']:.2f}." if a["share_of_R050_gap_removed"] is not None else "n/a."),
                  "", "## Panel B: does physical SSL improve detection at practical FP rates?", "",
                  ("| Budget | Physical − original, intensity-weighted recall | Seeds | Rate-matched | Reading | "
                  "Physical − Poisson | Physical-specific |"), "|---|---|---|---|---|---|---|"]
        for r, v in b["budgets"].items():
            p = v["physical_minus_poisson"]
            lines.append(f"| {r} | {_fmt(v)} | {v['seeds'][0]:+.4f}, {v['seeds'][1]:+.4f} | "
                         f"{v['rate_matched_point']} ({v['share_draws_rate_matched']:.0%}) {v['flag']} | "
                         f"**{v['reading']}** | {_fmt(p)} | {p['supported']} |")
        lines += ["", (f"**Answer: {b['answer']}** (YES only if every practical budget reads PRACTICAL_GAIN). The "
                  "registered 3B decision stays NO_MEANINGFUL_GAIN."), "",
                  "## Operating points (physical composite; seed means; point estimates, intervals in operating.csv)",
                  ""]
        units = ["A:IMG:mean", "A:HYB-orig:mean", "A:HYB-wf:mean", "B:original:shared", "B:physical:mean",
                 "B:poisson_only:mean"]
        lines += _arm_lines(tb["operating"], units, ["B25", "B50", "B100", "B650", "B850", "R050", "END"])
        lines += ["", "## Weakest-quarter misses (fractions of weak references; composite, seed means)", "",
                  "| Arm | Rule | Found | Candidate generation | Confidence ranking | Competing |",
                  "|---|---|---:|---:|---:|---:|"]
        op = tb["operating"]
        sel = op[(op.condition == COMPOSITE) & (op.scope == "all")]
        for u in units:
            for r in ("B100", "B650", "R050", "END"):
                vals = sel[(sel.unit == u) & (sel.rule == r)].set_index("metric").estimate
                lines.append(f"| {u} | {r} | " + " | ".join(f"{vals.get(f'cat_weak_{c}', float('nan')):.4f}"
                                                             for c in CATEGORIES) + " |")
        lines += ["", "## Closing recommendation (freeze Section 5.3; rule output, PENDING verification)", "",
                  f"- IMG weak-miss shares at {rec['rule']}: " + ", ".join(f"{k} {v:.3f}" for k, v in
                                                                         rec["shares"].items())
                  + f"; largest category by family: {', '.join(rec['family_largest'])}.",
                  f"- Step ({rec['step']}): **{rec['recommendation']}**. {rec['status']}.", "",
                  ("Scope: seven reused development families, one dose, simulated data, an A7 reference-strength "
                  "proxy, no independent or experimental confirmation. Recalled weak A7 peaks are not evidence of "
                  "diffuse-order recovery. The scientific decision is PENDING until the agent verifies this job.")]
    write_json(out / "decision.json", {"stage": STAGE, "engineering": engineering, "scientific_decision": "PENDING",
                                       "reason": "retrospective and descriptive; the verification session decides"},
               roots)
    write_text(out / "REPORT.md", "\n".join(lines) + "\n", roots)
    write_json(out / "stage.json", {"stage": STAGE, "title": TITLE, "run_id": out.name, "engineering": engineering,
                                    "scientific_decision": "PENDING", "checks": list(checks.rows.values()),
                                    "failure": failure[-4000:] if failure else ""}, roots)


__all__ = ["Cells", "Evidence", "Settings", "analyze_partition", "categorize", "frame_outcomes", "gather",
           "intersection_sums", "parity_metrics", "replay", "rule_name"]
