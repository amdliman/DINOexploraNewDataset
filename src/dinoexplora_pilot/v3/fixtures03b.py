"""Hand-computed fixtures of V3 Stage 3B: seed pairing, the Stage 1 reading, interactions, strata and the reuse checks.

Every fixture is cheap and runs on the CPU before any real data is read (the Stage 3A fixtures cover the reused
readouts, decoder and recipe).

.. code-block:: python

    table = run_stage03b_fixtures()
    table.query("status != 'PASS'")
"""

import math
from typing import Any

import numpy as np
import pandas as pd

from dinoexplora_pilot.v3 import stage03b as s3b
from dinoexplora_pilot.v3.stage02 import _mask

RULES = {"planning_delta": 0.010, "ap_guard": -0.010, "weakest_guard": -0.03, "intensity_recall_planning": 0.03}


def _row(group: str, name: str, expected: Any, observed: Any, ok: bool) -> dict[str, Any]:
    return {"group": group, "fixture": name, "expected": str(expected), "observed": str(observed),
            "status": "PASS" if ok else "FAIL"}


def _c(estimate: float, low: float, high: float, seeds: tuple[float, ...] = (1.0, 1.0)) -> dict[str, Any]:
    return {"estimate": estimate, "low_95": low, "high_95": high, "seeds": list(seeds)}


def pairing_fixtures() -> list[dict[str, Any]]:
    """Seed pairing inside every row, per-seed points, the planning-delta wording and the contrast row."""
    rows = []
    a0, a1, b = np.array([3.0, 5.0, 1.0]), np.array([1.0, 3.0, np.nan]), np.array([1.0, 1.0, 1.0])
    d, seeds = s3b.seed_pair([a0, a1], [b, b])
    rows.append(_row("pairing", "seed mean of paired differences inside each row", "[1, 3, nan]; seeds [2, 0]",
                     f"{d.tolist()}; seeds {seeds}", np.allclose(d[:2], [1.0, 3.0]) and math.isnan(d[2])
                     and seeds == [2.0, 0.0]))
    rows.append(_row("pairing", "planning delta: upper bound below", "upper bound below planning delta",
                     s3b.delta_reading(-0.01, 0.009, 0.01), s3b.delta_reading(-0.01, 0.009, 0.01)
                     == "upper bound below planning delta"))
    rows.append(_row("pairing", "planning delta: spans", "spans planning delta", s3b.delta_reading(-0.01, 0.02, 0.01),
                     s3b.delta_reading(-0.01, 0.02, 0.01) == "spans planning delta"))
    rows.append(_row("pairing", "planning delta: lower bound at or above", "lower bound at or above planning delta",
                     s3b.delta_reading(0.01, 0.02, 0.01),
                     s3b.delta_reading(0.01, 0.02, 0.01) == "lower bound at or above planning delta"))
    # Row 0 point, rows 1..4 resamples, rows 5..7 three family rows (two positive).
    draws = np.array([0.5, 0.1, 0.2, 0.3, 0.4, 1.0, -1.0, 2.0])
    r = s3b.contrast_row(draws, [0.4, 0.6], 4, 0.01, comparison="x")
    ok = (r["estimate"] == 0.5 and r["families_positive"] == 2 and r["seed0"] == 0.4 and r["seed1"] == 0.6
          and r["interval_vs_planning_delta"] == "lower bound at or above planning delta"
          and math.isclose(r["low_95"], float(np.quantile([0.1, 0.2, 0.3, 0.4], 0.025))))
    rows.append(_row("pairing", "contrast row: point, interval over resample rows, family count, seeds",
                     "0.5, 2 families, seeds 0.4/0.6", f"{r['estimate']}, {r['families_positive']}, "
                     f"{r['seed0']}/{r['seed1']}", ok))
    r = s3b.contrast_row(draws, [0.5], 4, None)
    rows.append(_row("pairing", "contrast row without a planning delta", "''", repr(r["interval_vs_planning_delta"]),
                     r["interval_vs_planning_delta"] == "" and "seed1" not in r))
    return rows


def reading_fixtures() -> list[dict[str, Any]]:
    """The Stage 1 hierarchy on hand-built contrasts (every branch)."""
    rows = []
    good = {"primary": _c(0.02, 0.005, 0.03), "ap": _c(0.0, -0.005, 0.01), "weakest": _c(0.0, -0.02, 0.02),
            "intensity_recall": _c(0.04, 0.01, 0.06), "poisson": _c(0.0, -0.01, 0.01),
            "physical_poisson": _c(0.02, 0.004, 0.03)}
    cases = [("advance: gain, seeds, guards, intensity recall", good, "ADVANCE", True),
             ("upper bound below delta", {**good, "primary": _c(0.001, -0.004, 0.008)}, "NO_MEANINGFUL_GAIN", True),
             ("interval includes the delta", {**good, "primary": _c(0.006, -0.002, 0.015)}, "INCONCLUSIVE", True),
             ("one seed negative", {**good, "primary": _c(0.02, 0.005, 0.03, (0.05, -0.01))}, "INCONCLUSIVE", True),
             ("AP guard fails", {**good, "ap": _c(-0.02, -0.03, -0.01)}, "INCONCLUSIVE", True),
             ("weakest guard fails", {**good, "weakest": _c(-0.05, -0.08, -0.02)}, "INCONCLUSIVE", True),
             ("intensity recall below planning", {**good, "intensity_recall": _c(0.02, 0.01, 0.03)}, "INCONCLUSIVE",
              True),
             ("NaN bounds never meet", {**good, "primary": _c(0.02, math.nan, math.nan)}, "INCONCLUSIVE", True),
             ("physical - Poisson not supported", {**good, "physical_poisson": _c(0.02, -0.001, 0.03)}, "ADVANCE",
              False)]
    for name, c, want, physical in cases:
        r = s3b.stage1_reading(c, RULES)
        ok = r["reading"] == want and r["physical_specific_supported"] == physical
        rows.append(_row("reading", name, f"{want}, physical-specific {physical}",
                         f"{r['reading']}, physical-specific {r['physical_specific_supported']} ({r['reason']})", ok))
    r = s3b.stage1_reading(good, RULES)
    rows.append(_row("reading", "adaptation read separately", "False (Poisson interval includes 0)",
                     r["adaptation_supported"], r["adaptation_supported"] is False))
    return rows


def interaction_fixtures() -> list[dict[str, Any]]:
    """The interaction equals the difference of the encoder contrasts under each head, row by row."""
    rng = np.random.default_rng(3)
    v = {(m, h): rng.normal(size=6) for m in ("o", "p0", "p1") for h in ("H1", "H0")}
    left = [v[("p0", "H1")] - v[("p0", "H0")], v[("p1", "H1")] - v[("p1", "H0")]]
    right = [v[("o", "H1")] - v[("o", "H0")]] * 2
    inter, _ = s3b.seed_pair(left, right)
    e1, _ = s3b.seed_pair([v[("p0", "H1")], v[("p1", "H1")]], [v[("o", "H1")]] * 2)
    e0, _ = s3b.seed_pair([v[("p0", "H0")], v[("p1", "H0")]], [v[("o", "H0")]] * 2)
    worst = float(np.abs(inter - (e1 - e0)).max())
    return [_row("interaction", "[E | H1] - [E | H0] inside every row", "<= 1e-12", f"{worst:.1e}", worst <= 1e-12)]


def naming_fixtures() -> list[dict[str, Any]]:
    """Arm and seed mapping of the registered encoders."""
    want = {"original": ("original", -1), "early_physical_s1_u500": ("physical", 1),
            "early_poisson_only_s0_u500": ("poisson_only", 0), "IMG": ("IMG", -1)}
    got = {m: s3b.arm_seed(m) for m in want}
    ok = got == want and s3b.members("original") == ["original", "original"] and \
        s3b.members("poisson_only") == ["early_poisson_only_s0_u500", "early_poisson_only_s1_u500"] and \
        set(s3b.MODELS) == {"original", *s3b.members("physical"), *s3b.members("poisson_only")}
    return [_row("naming", "arms, seeds and members of the five encoders", want, got, ok)]


def reuse_fixtures() -> list[dict[str, Any]]:
    """The array comparison, the decode-mask check and the stratum recall."""
    rows = []
    ok = s3b.worst_difference(np.array([1.0, np.nan]), np.array([1.0, np.nan])) == 0.0 and \
        s3b.worst_difference(np.array([1.0, np.nan]), np.array([1.0, 2.0])) == math.inf and \
        s3b.worst_difference(np.zeros(2), np.zeros(3)) == math.inf and \
        math.isclose(s3b.worst_difference(np.array([1.0, 2.0]), np.array([1.5, 2.0])), 0.5)
    rows.append(_row("reuse", "worst difference: equal, NaN layout, shape, value", "0, inf, inf, 0.5", ok, ok))
    m = _mask(2.0)
    inside, outside = np.argwhere(m)[0], np.argwhere(~m)[0]
    t = pd.DataFrame({"frame_index": [0, 0, 1], "anchor_row": [inside[0], outside[0], inside[0]],
                      "anchor_col": [inside[1], outside[1], inside[1]]})
    n = s3b.anchors_inside(t, np.array([2.0, 2.0]))
    rows.append(_row("reuse", "anchors outside the decode mask are counted", 1, n, n == 1))
    # Two families: family 0 holds refs {hit, miss}, family 1 holds {hit}; stratum = first two refs.
    hit, fam, sel = np.array([True, False, True]), np.array([0, 0, 1]), np.array([True, True, False])
    d = s3b.stratum_draws(hit, fam, sel, np.array([[1.0, 1.0], [2.0, 0.0], [0.0, 3.0]]))
    ok = np.isclose(d[0], 0.5) and np.isclose(d[1], 0.5) and math.isnan(d[2])
    rows.append(_row("reuse", "stratum recall pools hits over references per resample row", "[0.5, 0.5, nan]",
                     d.tolist(), ok))
    return rows


def run_stage03b_fixtures() -> pd.DataFrame:
    """Every Stage 3B fixture as a table (``group``, ``fixture``, ``expected``, ``observed``, ``status``).

    .. code-block:: python

        run_stage03b_fixtures().query("status != 'PASS'")
    """
    return pd.DataFrame(pairing_fixtures() + reading_fixtures() + interaction_fixtures() + naming_fixtures()
                        + reuse_fixtures())
