"""V4 peak-set agreement S, frame scoring and the decision rules (pure CPU, no data).

.. code-block:: bash

    python -m pytest -q tests/test_v4_metrics.py
"""

import itertools

import numpy as np
import pandas as pd
import pytest

from dinoexplora_pilot.v4 import decision as D
from dinoexplora_pilot.v4.metrics import (
    FrameInput,
    agreement,
    assignment_cost,
    brute_force_agreement,
    ranked_draws,
    score_frame,
    within_frame_strata,
)

P = np.array([[10.0, 10.0], [40.0, 50.0], [80.0, 20.0]])
A = np.array([1.0, 2.0, 0.5])


def test_identical_sets_score_one() -> None:
    assert agreement(P, A, P, A).score == pytest.approx(1.0)


def test_disjoint_sets_score_zero() -> None:
    assert agreement(P, A, P + 100.0, A).score == pytest.approx(0.0)


def test_one_pair_at_half_delta_scores_half() -> None:
    assert agreement(P[:1], A[:1], P[:1] + [1.0, 0.0], A[:1], delta=2.0).score == pytest.approx(0.5)


def test_half_strength_at_zero_distance_scores_two_thirds() -> None:
    assert agreement(P[:1], [1.0], P[:1], [0.5]).score == pytest.approx(2 / 3)


def test_one_duplicate_with_equal_strength_scores_two_thirds() -> None:
    assert agreement(P[:1], [1.0], np.vstack([P[:1], P[:1]]), [1.0, 1.0]).score == pytest.approx(2 / 3)


def test_empty_cases() -> None:
    both = agreement(np.zeros((0, 2)), [], np.zeros((0, 2)), [])
    assert both.status == "both_empty"
    assert agreement(P, A, np.zeros((0, 2)), []).score == 0.0
    assert agreement(np.zeros((0, 2)), [], P, A).score == 0.0


def test_false_positive_with_zero_strength_adds_no_mass() -> None:
    s = agreement(P, A, np.vstack([P, [[200.0, 200.0]]]), np.r_[A, 0.0])
    assert s.score == pytest.approx(1.0)


def test_permutation_invariance_and_ties() -> None:
    rng = np.random.default_rng(3)
    pred = P + rng.normal(0, 0.4, P.shape)
    b = A * rng.uniform(0.5, 1.5, 3)
    base = agreement(P, A, pred, b).score
    for perm in itertools.permutations(range(3)):
        assert agreement(P[list(perm)], A[list(perm)], pred, b).score == pytest.approx(base)
        assert agreement(P, A, pred[list(perm)], b[list(perm)]).score == pytest.approx(base)
    # Two predictions equidistant from one reference: the optimum is unique in value.
    tie = agreement(P[:1], [1.0], np.array([[10.0, 11.0], [10.0, 9.0]]), [1.0, 1.0])
    assert tie.score == pytest.approx(2 * 0.5 / 3)


def test_greedy_counterexample_uses_the_optimal_assignment() -> None:
    ref = np.array([[0.0, 0.0], [1.9, 0.0]])
    pred = np.array([[0.9, 0.0], [-1.0, 0.0]])
    s = agreement(ref, [1.0, 1.0], pred, [1.0, 1.0], delta=2.0)
    # Greedy takes the single best pair first (ref 0 with pred 0, weight 0.55) and strands ref 1, giving 0.275.
    assert s.score == pytest.approx(0.5)


def test_agrees_with_brute_force_and_cost_identity() -> None:
    rng = np.random.default_rng(11)
    for _ in range(200):
        n, m = rng.integers(0, 4), rng.integers(0, 4)
        ref = rng.uniform(0, 4, (n, 2))
        pred = rng.uniform(0, 4, (m, 2))
        a, b = rng.uniform(0.1, 2, n), rng.uniform(0, 2, m)
        fast = agreement(ref, a, pred, b, delta=2.0)
        slow = brute_force_agreement(ref, a, pred, b, delta=2.0)
        if fast.status == "ok":
            assert fast.score == pytest.approx(slow, abs=1e-12)
            cost = assignment_cost(ref, a, pred, b, fast.pairs, 2.0)
            assert fast.score == pytest.approx(1 - 2 * cost / (a.sum() + b.sum()), abs=1e-12)


def test_invalid_strengths_fail_closed() -> None:
    with pytest.raises(ValueError):
        agreement(P, [-1.0, 1.0, 1.0], P, A)
    with pytest.raises(ValueError):
        agreement(P, A, P, [np.nan, 1.0, 1.0])


def test_weak_strata_are_deterministic_with_ties() -> None:
    weak, third = within_frame_strata(np.array([1.0, 1.0, 1.0, 5.0, 6.0, 7.0]), 1 / 3)
    assert weak.tolist() == [True, True, False, False, False, False]
    assert third.tolist()[-1] == 2


def test_score_frame_counts_and_events() -> None:
    f = FrameInput(np.array([0.9, 0.8, 0.6, 0.2]), np.vstack([P, [[150.0, 150.0]]]), np.r_[A, 1.0], P, A,
                   np.zeros(3, int), True)
    row, events = score_frame(f, 0.5, 2.0, 2.0, (1.0, 4.0), 1.0, 1 / 3)
    assert (row["tp"], row["fp"], row["fn"], row["n_pred"]) == (3, 0, 0, 3)
    assert row["S"] == pytest.approx(1.0)
    assert len(events["score"]) == 4 and events["tp"].sum() == 3
    assert events["frac"].sum() == pytest.approx(1.0)


def test_ranked_draws_perfect_detector() -> None:
    f = FrameInput(np.array([0.9, 0.8, 0.7]), P, A, P, A, np.zeros(3, int), True)
    _, ev = score_frame(f, 0.5, 2.0, 2.0, (), 1.0, 1 / 3)
    out = ranked_draws([ev, ev], np.array([0, 1]), np.array([True, True]), np.array([3, 3]), 2, np.ones((1, 2)))
    assert out["irap"][0] == pytest.approx(1.0) and out["ap"][0] == pytest.approx(1.0)


def test_multiplicities_and_interval() -> None:
    m = D.multiplicities(7, 500, 1)
    assert m.shape == (500, 7) and (m.sum(1) == 7).all()
    est, lo, hi = D.interval(np.full(7, 0.05), m)
    assert est == pytest.approx(0.05) and lo == pytest.approx(0.05) and hi == pytest.approx(0.05)


def _tables(delta: float, spread: float, weak_lo: float) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    rows = [{"contrast": "M1-M0 @21", "condition": "physical", "endpoint": "S", "delta": delta,
             "lo": delta - spread, "hi": delta + spread, "resolved": True},
            {"contrast": "M1-M0 @21", "condition": "physical", "endpoint": "weak_recall", "delta": 0.0,
             "lo": weak_lo, "hi": 0.02, "resolved": False}]
    return pd.DataFrame(rows), pd.DataFrame(), pd.DataFrame()


@pytest.mark.parametrize(("delta", "spread", "weak_lo", "expected"), [
    (0.05, 0.01, 0.0, "promising"), (0.05, 0.01, -0.02, "inconclusive"), (0.0, 0.01, 0.0, "useful gain excluded"),
    (0.03, 0.04, 0.0, "inconclusive")])
def test_decision_rules(delta: float, spread: float, weak_lo: float, expected: str) -> None:
    thresholds = {"primary_delta": 0.03, "weak_guard": -0.01, "irap_support": 0.01, "r2_support": 0.05,
                  "rmse_support": 0.1}
    table, ranked, rep = _tables(delta, spread, weak_lo)
    out = D.verdict(table, ranked, rep, thresholds, {"matrix_complete": True})
    assert out["verdict"] == expected
    bad = D.verdict(table, ranked, rep, thresholds, {"matrix_complete": False})
    assert bad["verdict"] == "incomplete"


def test_matrix_coverage_detects_missing_cells() -> None:
    scores = pd.DataFrame({"encoder": ["M0"] * 4, "panel": ["21"] * 4, "condition": ["clean"] * 4,
                           "frame": [0, 1, 2, 3]})
    ok = D.matrix_coverage(scores, ["M0"], ["21"], ["clean"], 4)
    assert ok["complete"]
    bad = D.matrix_coverage(scores, ["M0", "M1_s0"], ["21"], ["clean"], 4)
    assert not bad["complete"] and bad["missing"] == [["M1_s0", "21", "clean"]]
