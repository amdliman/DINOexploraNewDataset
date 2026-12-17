"""Deterministic metric fixtures with hand-computed answers (prompt Section 5.4); CPU only, a few seconds.

Every expected value below was calculated by hand, in the comment beside it, and never by the production code. The
observed values come from the production path the Stage 1A job uses (:func:`scoring.match_frame`,
:func:`scoring.assemble`, :func:`scoring.partition_metrics` and :mod:`metrics`). The standalone checker
``verification/v3_check_stage01.py`` recomputes the same fixtures with its own NumPy code.

.. code-block:: python

    table = run_fixtures()
    assert (table["status"] == "PASS").all()
"""

import math
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pandas as pd

from dinoexplora_pilot.detection import ranked_ap
from dinoexplora_pilot.v3.metrics import check_strengths, intensity_accuracy
from dinoexplora_pilot.v3.scoring import (
    Calibration,
    PartitionResult,
    Settings,
    assemble,
    match_frame,
    partition_metrics,
)

ISOTROPIC = Calibration(128, 128, 0.02, 0.02)
DEFAULTS = Settings()
FB, RAW = "frame_balanced__linear", "raw_pooled__linear"


def _frame(refs: Sequence[tuple[float, float, float]], cands: Sequence[tuple[float, float, float]], family: int = 0
           ) -> dict[str, Any]:
    return {"refs": np.asarray(refs, dtype=np.float64).reshape(-1, 3),
            "cands": np.asarray(cands, dtype=np.float64).reshape(-1, 3), "family": family}


def score(frames: Sequence[dict[str, Any]], s: Settings = DEFAULTS, n_families: int | None = None,
          multiplicity: np.ndarray | None = None, cal: Calibration = ISOTROPIC) -> PartitionResult:
    """Score synthetic frames (refs ``(row, col, I)``, candidates ``(row, col, score)`` in descending score).

    .. code-block:: python

        result = score([_frame([(50, 50, 1.0)], [(50, 50, 0.9)])])
        result.point["recall_op_px2"]   # 1.0
    """
    n_families = n_families or max(f["family"] for f in frames) + 1
    frame_table = pd.DataFrame({"family_index": [f["family"] for f in frames], "nominal_alpha_mrad": 1,
                                "dq_row": cal.dq_row, "dq_col": cal.dq_col})
    ref_table = pd.DataFrame({
        "frame_index": np.repeat(np.arange(len(frames)), [len(f["refs"]) for f in frames]),
        "ordinal": np.concatenate([np.arange(len(f["refs"])) for f in frames]),
        "row": np.concatenate([f["refs"][:, 0] for f in frames]),
        "col": np.concatenate([f["refs"][:, 1] for f in frames]),
        "I_ref": np.concatenate([f["refs"][:, 2] for f in frames])})
    matches = [match_frame(f["cands"], f["refs"][:, :2], cal, s) for f in frames]
    m = np.ones((1, n_families)) if multiplicity is None else np.asarray(multiplicity, dtype=np.float64)
    return partition_metrics(assemble(frame_table, ref_table, matches), n_families, m, s, np.array([1.0]))


class _Table:
    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def check(self, fixture: str, quantity: str, expected: float, observed: float, tol: float = 1e-12) -> None:
        both_nan = isinstance(expected, float) and math.isnan(expected) and math.isnan(float(observed))
        ok = both_nan or abs(float(observed) - float(expected)) <= tol
        self.rows.append({"fixture": fixture, "quantity": quantity, "expected": expected, "observed": float(observed),
                          "tolerance": tol, "status": "PASS" if ok else "FAIL"})

    def truth(self, fixture: str, quantity: str, condition: bool) -> None:
        self.rows.append({"fixture": fixture, "quantity": quantity, "expected": 1.0, "observed": float(condition),
                          "tolerance": 0.0, "status": "PASS" if condition else "FAIL"})


def _raises(call: Callable[[], Any]) -> bool:
    try:
        call()
    except ValueError:
        return True
    return False


def run_fixtures(include_decoder: bool = True) -> pd.DataFrame:
    """Run every fixture; one row per checked quantity with ``PASS`` or ``FAIL``.

    ``include_decoder`` adds the beam-mask decode fixture, which imports the A7 geometry (py4DSTEM).

    .. code-block:: python

        failed = run_fixtures().query("status != 'PASS'")
    """
    t = _Table()

    # F1. 4 strong (20) + 12 weak (1) peaks. A finds 1 strong + 12 weak; B finds 4 strong + 2 weak.
    refs = [(20 + 15 * i, 30, 20.0) for i in range(4)] + [(20 + 15 * i, 90, 1.0) for i in range(12)]
    for name, found, count, weighted in (("A", [0, *range(4, 16)], 13 / 16, 32 / 92),
                                         ("B", [0, 1, 2, 3, 4, 5], 6 / 16, 82 / 92)):
        r = score([_frame(refs, [(refs[i][0], refs[i][1], 0.9) for i in found])])
        t.check("F1 strong/weak reversal", f"{name} count recall", count, r.point["recall_op_px2"])
        t.check("F1 strong/weak reversal", f"{name} R_I raw", weighted, r.point[f"wrecall_op_px2__{RAW}"])
        t.check("F1 strong/weak reversal", f"{name} R_I frame-balanced", weighted, r.point[f"wrecall_op_px2__{FB}"])

    # F2. Predicted strengths 6, 3 (true), 1 (false); reference total 10 with 2 missed: 0.9, 0.1, 0.2, 0.75.
    pm, rm = np.array([1, 1, 0], bool), np.array([1, 0, 1], bool)
    base = intensity_accuracy(np.array([6.0, 3.0, 1.0]), pm, np.array([6.0, 2.0, 2.0]), rm)
    for key, value in (("tp_int", 0.9), ("fp_int", 0.1), ("fn_int", 0.2), ("a_int", 0.75)):
        t.check("F2 paper accuracy", key, value, base[key])
    t.check("F2 paper accuracy", "a_int, predictions x7", 0.75,
            intensity_accuracy(np.array([42.0, 21.0, 7.0]), pm, np.array([6.0, 2.0, 2.0]), rm)["a_int"])
    t.check("F2 paper accuracy", "a_int, references x3", 0.75,
            intensity_accuracy(np.array([6.0, 3.0, 1.0]), pm, np.array([18.0, 6.0, 6.0]), rm)["a_int"])
    strong = intensity_accuracy(np.array([6.0, 3.0, 1.0, 10.0]), np.r_[pm, False], np.array([6.0, 2.0, 2.0]), rm)
    weak = intensity_accuracy(np.array([6.0, 3.0, 1.0, 0.1]), np.r_[pm, False], np.array([6.0, 2.0, 2.0]), rm)
    t.check("F2 paper accuracy", "a_int with FP of 10", 0.375, strong["a_int"])          # 0.45 / 1.2
    t.check("F2 paper accuracy", "a_int with FP of 0.1", (9 / 10.1) / 1.2, weak["a_int"])
    t.truth("F2 paper accuracy", "strong FP hurts more than weak FP", strong["a_int"] < weak["a_int"] < 0.75)

    # F3. Two frames of one family, one reference each (strength 1), only the first found; then x100; then a
    # zero-total frame with one false candidate.
    one = [_frame([(50, 50, 1.0)], [(50, 50, 0.9)]), _frame([(50, 50, 1.0)], [])]
    r = score(one)
    t.check("F3 rescaling", "frame-balanced", 0.5, r.point[f"wrecall_op_px2__{FB}"])
    t.check("F3 rescaling", "raw", 0.5, r.point[f"wrecall_op_px2__{RAW}"])
    scaled = [_frame([(50, 50, 100.0)], [(50, 50, 0.9)]), _frame([(50, 50, 1.0)], [])]
    r = score(scaled)
    t.check("F3 rescaling", "frame-balanced after x100", 0.5, r.point[f"wrecall_op_px2__{FB}"])
    t.check("F3 rescaling", "raw after x100", 100 / 101, r.point[f"wrecall_op_px2__{RAW}"])
    r = score([*scaled, _frame([(50, 50, 0.0)], [(200, 200, 0.9)])])
    t.check("F3 rescaling", "frame-balanced with zero-total frame", 0.5, r.point[f"wrecall_op_px2__{FB}"])
    t.check("F3 rescaling", "raw with zero-total frame", 100 / 101, r.point[f"wrecall_op_px2__{RAW}"])
    t.check("F3 rescaling", "precision counts the zero-total frame", 0.5, r.point["precision_op_px2"])
    t.check("F3 rescaling", "count recall", 1 / 3, r.point["recall_op_px2"])
    t.check("F3 rescaling", "ineligible frames", 1, r.point["frames_ineligible"])

    # F4. References of strength 9 and 1; candidates FP, TP(9), TP(1) in descending score.
    ranked = _frame([(50, 50, 9.0), (50, 100, 1.0)], [(200, 200, 0.9), (50, 50, 0.8), (50, 100, 0.7)])
    r = score([ranked], Settings(precision_targets=(0.5, 0.7)))
    t.check("F4 ranked IR-AP", "IR-AP raw", 0.9 * 0.5 + 0.1 * (2 / 3), r.point[f"irap_px2__{RAW}"])
    t.check("F4 ranked IR-AP", "IR-AP frame-balanced", 0.9 * 0.5 + 0.1 * (2 / 3), r.point[f"irap_px2__{FB}"])
    t.check("F4 ranked IR-AP", "ordinary AP", 0.5 * 0.5 + 0.5 * (2 / 3), r.point["ap_px2"])
    t.check("F4 ranked IR-AP", "V1 ranked_ap on the same events", 0.5 * 0.5 + 0.5 * (2 / 3),
            ranked_ap(np.array([0.9, 0.8, 0.7], np.float32), np.array([False, True, True]), 2)[0])
    t.check("F4 ranked IR-AP", "raw equal-weight IR-AP = AP", 0.5 * 0.5 + 0.5 * (2 / 3),
            r.point["irap_px2__raw_pooled__equal"])
    t.check("F4 ranked IR-AP", "best recall at precision >= 0.5", 1.0, r.point[f"recall_at_p0.5_px2__{RAW}"])
    t.check("F4 ranked IR-AP", "precision 0.7 unreachable", float("nan"), r.point[f"recall_at_p0.7_px2__{RAW}"])
    t.check("F4 ranked IR-AP", "final recall", 1.0, r.point[f"final_recall_px2__{RAW}"])

    # F5. References at columns 10, 12; candidates at 11 (higher score) and 9; inclusive 1 px.
    fm = match_frame([(50, 11, 0.9), (50, 9, 0.8)], [(50, 10), (50, 12)], ISOTROPIC, Settings(tolerance_px=1.0))
    t.truth("F5 matchers", "ranked: 11 takes reference 10 (A7 order), 9 misses",
            fm.ranked["px2"][0].tolist() == [0, -1])
    pi, ri, _ = fm.operating["op_px2"]
    t.truth("F5 matchers", "operating: 11 -> 12 and 9 -> 10", sorted(zip(pi.tolist(), ri.tolist())) == [(0, 1), (1, 0)])

    # F6-F11. Edge cases.
    r = score([_frame([(50, 50, 3), (50, 100, 2), (50, 150, 1)], [(50, 50, .9), (50, 100, .8), (50, 150, .7)])])
    for key in (f"wrecall_op_px2__{FB}", "recall_op_px2", "ap_px2", f"irap_px2__{FB}", "precision_op_px2"):
        t.check("F6 perfect", key, 1.0, r.point[key])
    r = score([_frame([(50, 50, 10), (50, 100, 1), (50, 150, 1)], [(50, 100, .8), (50, 150, .7)])])
    t.check("F7 missing brightest", "R_I", 2 / 12, r.point[f"wrecall_op_px2__{FB}"])
    t.check("F7 missing brightest", "count recall", 2 / 3, r.point["recall_op_px2"])
    r = score([_frame([(50, 50, 1), (50, 100, 1)], [])])
    for key, value in (("recall_op_px2", 0.0), (f"wrecall_op_px2__{FB}", 0.0), ("ap_px2", 0.0),
                       (f"irap_px2__{FB}", 0.0), ("precision_op_px2", float("nan"))):
        t.check("F8 no predictions", key, value, r.point[key])
    r = score([_frame([], [(50, 50, 0.9)])])
    for key, value in (("precision_op_px2", 0.0), ("recall_op_px2", float("nan")), ("ap_px2", float("nan")),
                       (f"wrecall_op_px2__{FB}", float("nan")), (f"irap_px2__{FB}", float("nan"))):
        t.check("F9 no references", key, value, r.point[key])
    r = score([_frame([(50, 50, 0), (50, 100, 0)], [(50, 50, 0.9)])])
    t.check("F10 zero weights", "count recall", 0.5, r.point["recall_op_px2"])
    t.check("F10 zero weights", "R_I frame-balanced", float("nan"), r.point[f"wrecall_op_px2__{FB}"])
    t.check("F10 zero weights", "R_I raw", float("nan"), r.point[f"wrecall_op_px2__{RAW}"])
    r = score([_frame([(50, 50, 0), (50, 100, 2)], [(50, 50, 0.9)])])
    t.check("F11 mixed zero weights", "count recall", 0.5, r.point["recall_op_px2"])
    t.check("F11 mixed zero weights", "R_I", 0.0, r.point[f"wrecall_op_px2__{FB}"])
    for bad in ([np.nan, 1.0], [-1.0], [np.inf]):
        t.truth("F12 nonfinite rejection", f"refuses {bad}", _raises(lambda b=bad: check_strengths(b)))

    # F13. One tie level holding one TP and one FP: AP = 1 x 1/2 in either within-level order.
    for order in ([(50, 50, 0.7), (200, 200, 0.7)], [(200, 200, 0.7), (50, 50, 0.7)]):
        r = score([_frame([(50, 50, 1.0)], order)])
        t.check("F13 ties", f"AP, order {order[0][:2]}", 0.5, r.point["ap_px2"])
        t.check("F13 ties", f"IR-AP, order {order[0][:2]}", 0.5, r.point[f"irap_px2__{FB}"])
    # F14. Duplicated prediction: one TP, one FP.
    r = score([_frame([(50, 50, 1.0)], [(50, 50, 0.9), (50, 50, 0.8)])])
    t.check("F14 duplicates", "operating TP", 1, r.point["tp_op_px2"])
    t.check("F14 duplicates", "ranked TP", 1, r.point["ranked_tp_px2"])
    t.check("F14 duplicates", "precision", 0.5, r.point["precision_op_px2"])
    # F15. Two references compete for one prediction: the nearer (0.7 px) wins.
    fm = match_frame([(50, 50.8, 0.9)], [(50, 50), (50, 51.5)], ISOTROPIC, Settings())
    t.truth("F15 competing references", "matched reference 1 only", fm.operating["op_px2"][1].tolist() == [1])
    t.truth("F15 competing references", "ranked reference 1", fm.ranked["px2"][0].tolist() == [1])
    # F17. Inclusive gate at exactly 2 px; just beyond is a miss.
    t.check("F17 subpixel boundary", "match at 2.0 px", 1,
            len(match_frame([(50, 50, .9)], [(50, 52.0)], ISOTROPIC, Settings()).operating["op_px2"][0]))
    t.check("F17 subpixel boundary", "miss at 2.000001 px", 0,
            len(match_frame([(50, 50, .9)], [(50, 52.000001)], ISOTROPIC, Settings()).operating["op_px2"][0]))
    # F18. Non-square calibration (0.02, 0.03): +2 px in column is 0.06 (miss), +2 px in row is 0.04 (match).
    skew = Calibration(128, 128, 0.02, 0.03)
    t.check("F18 non-square q", "column offset in q", 0,
            len(match_frame([(100, 102, .9)], [(100, 100)], skew, Settings()).operating["op_q005"][0]))
    t.check("F18 non-square q", "row offset in q", 1,
            len(match_frame([(102, 100, .9)], [(100, 100)], skew, Settings()).operating["op_q005"][0]))
    # F19. 2.3 px at 0.02 /A per px: a miss at 2 px, a match at 0.05 /A (0.046).
    fm = match_frame([(100, 102.3, .9)], [(100, 100)], ISOTROPIC, Settings())
    t.check("F19 px vs q", "2 px", 0, len(fm.operating["op_px2"][0]))
    t.check("F19 px vs q", "0.05 /A", 1, len(fm.operating["op_q005"][0]))

    # F20. Frame A (1 reference) and frame B (3 references), one family. TP 0.9 (A), TP 0.8 (B), FP 0.7 (B).
    a = _frame([(50, 50, 1.0)], [(50, 50, 0.9)])
    b = _frame([(50, 50, 1.0), (50, 100, 1.0), (50, 150, 1.0)], [(50, 50, 0.8), (200, 200, 0.7)])
    r = score([a, b])
    t.check("F20 equal weights", "AP", 0.25 + 0.25, r.point["ap_px2"])
    t.check("F20 equal weights", "raw equal IR-AP = AP", 0.5, r.point["irap_px2__raw_pooled__equal"])
    t.check("F20 equal weights", "raw equal R_I = count recall", 0.5, r.point["wrecall_op_px2__raw_pooled__equal"])
    t.check("F20 equal weights", "frame-balanced equal IR-AP differs", 0.5 + 1 / 6,
            r.point["irap_px2__frame_balanced__equal"])
    # F22. Frame order does not matter.
    r = score([b, a])
    t.check("F22 order invariance", "AP", 0.5, r.point["ap_px2"])
    t.check("F22 order invariance", "frame-balanced equal IR-AP", 0.5 + 1 / 6,
            r.point["irap_px2__frame_balanced__equal"])

    # F21. Family multiplicities multiply numerator and denominator (100 found | 1 of [1, 1] found), m = (2, 1).
    fams = [_frame([(50, 50, 100.0)], [(50, 50, 0.9)], 0), _frame([(50, 50, 1.0), (50, 100, 1.0)], [(50, 50, .9)], 1)]
    r = score(fams, multiplicity=np.array([[1, 1], [2, 1]]))
    t.check("F21 multiplicities", "raw, m=(1,1)", 101 / 102, r.draws[f"wrecall_op_px2__{RAW}"][0])
    t.check("F21 multiplicities", "raw, m=(2,1)", 201 / 202, r.draws[f"wrecall_op_px2__{RAW}"][1])
    t.check("F21 multiplicities", "frame-balanced, m=(1,1)", 0.75, r.draws[f"wrecall_op_px2__{FB}"][0])
    t.check("F21 multiplicities", "frame-balanced, m=(2,1)", 2.5 / 3, r.draws[f"wrecall_op_px2__{FB}"][1])
    dup = score([fams[0], fams[1], {**fams[0], "family": 2}])
    t.check("F21 multiplicities", "literal duplicate, raw", 201 / 202, dup.point[f"wrecall_op_px2__{RAW}"])
    t.check("F21 multiplicities", "literal duplicate, frame-balanced", 2.5 / 3, dup.point[f"wrecall_op_px2__{FB}"])
    # F25. Ranked curves under multiplicity: A in family 0 (m = 2), B in family 1: raw equal 0.6; FB equal 7/9.
    r = score([a, {**b, "family": 1}], multiplicity=np.array([[1, 1], [2, 1]]))
    t.check("F25 ranked multiplicities", "raw equal IR-AP", 0.4 + 0.2, r.draws["irap_px2__raw_pooled__equal"][1])
    t.check("F25 ranked multiplicities", "AP", 0.6, r.draws["ap_px2"][1])
    t.check("F25 ranked multiplicities", "frame-balanced equal IR-AP", 2 / 3 + 1 / 9,
            r.draws["irap_px2__frame_balanced__equal"][1])
    dup = score([a, {**b, "family": 1}, {**a, "family": 2}])
    t.check("F25 ranked multiplicities", "literal duplicate AP", 0.6, dup.point["ap_px2"])

    # F23. Strongest-K with ties: strengths 5, 5, 3, 1; only the second 5 found.
    tie = _frame([(50, 50, 5), (50, 100, 5), (50, 150, 3), (50, 200, 1)], [(50, 100, 0.9)])
    r = score([tie], Settings(strongest_k=(2, 5)))
    t.check("F23 strongest-K", "top 2 (stable ties: ordinals 0, 1)", 0.5, r.point["recall_top2_op_px2"])
    t.check("F23 strongest-K", "top 5 = all 4", 0.25, r.point["recall_top5_op_px2"])
    t.check("F23 strongest-K", "weakest quarter (ordinal 3)", 0.0, r.point["recall_weakest_group_op_px2"])
    t.check("F23 strongest-K", "strongest tenth is empty for n = 4", float("nan"),
            r.point["recall_strongest_group_op_px2"])

    if include_decoder:
        # F16. A maximum inside the direct beam is never a candidate; an eligible one is.
        from dinoexplora_pilot.detection import candidates
        from dinoexplora_pilot.probe_targets import geometric_mask

        heat = np.zeros((256, 256), np.float32)
        heat[128, 128], heat[60, 60] = 0.9, 0.8
        found = candidates(heat, geometric_mask(2.0))
        t.truth("F16 beam mask", "only the eligible maximum survives", found[:, :2].tolist() == [[60.0, 60.0]])
    return pd.DataFrame(t.rows)
