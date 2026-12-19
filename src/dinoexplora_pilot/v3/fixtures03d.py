"""Synthetic fixtures of Stage 3D (CPU, seconds; run before any data is read; protocol ``3D-F1``).

Groups:

- ``channel``: F1-F6 of proposal r1 (translated, sub-pixel and wrapped disks, the FFT origin, the transform T and its
  degenerate inputs);
- ``audit``: class boundaries, relative L2, r50/centroid on soft disks, the library key, the receipt schema;
- ``branch``: the frozen branch rule for B0, B3, B4, B2, B1 and B1 with matched attribution withheld;
- ``matrix``: the frozen matrix per branch (exact counts, unique keys and folders, fits, locked primary, aliases);
- ``decision``: the three conclusions at their boundaries, the recommendation map, and the case where IR-AP passes
  but weak recall deteriorates;
- ``coverage``: equal-count coverage ranks, paired limits, pooled shares (brute force) and overlap bins;
- ``fit``: a three-update IMG fit on random tensors (determinism, epoch callback, batch-order digest, channel 3);
- ``dry_run``: every run branch of the frozen matrix end to end on synthetic draws (evidence, rate matching,
  contrasts, conclusions, recommendation).

.. code-block:: python

    table = run_stage03d_fixtures(matrix)
    assert (table.status == "PASS").all()
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Mapping, Sequence
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd

from dinoexplora_pilot.v3 import replay03c as rp3
from dinoexplora_pilot.v3 import stage03d as s3d
from dinoexplora_pilot.v3.common import fingerprint
from dinoexplora_pilot.v3.stage02 import COMPOSITE

SHAPE = (256, 256)
TAU_ROUND, TAU_INFO = 1e-5, 1e-2
N_ROWS = s3d.N_DRAWS + 1 + s3d.N_FAMILIES
WEIGHTS = {"defocus_p_B": 1 / 6, "defocus_m_C": 1 / 6, "astig_D": 1 / 3, "alpha105_E": 1 / 3}


def _case(rows: list[dict[str, str]], group: str, case: str, ok: bool, expected: str, observed: str) -> None:
    rows.append({"group": group, "case": case, "status": "PASS" if ok else "FAIL", "expected": expected,
                 "observed": observed})


def _guarded(rows: list[dict[str, str]], group: str, case: str, fn: Callable[[], tuple[bool, str, str]]) -> None:
    try:
        ok, expected, observed = fn()
    except Exception as error:  # noqa: BLE001 - a crashing fixture is a failed fixture
        ok, expected, observed = False, "no exception", f"{type(error).__name__}: {error}"
    _case(rows, group, case, bool(ok), expected, observed)


def _raises(fn: Callable[[], Any]) -> bool:
    try:
        fn()
    except (ValueError, FloatingPointError):
        return True
    return False


# ---------------------------------------------------------------------------------------------------------------------
# Synthetic arrays
# ---------------------------------------------------------------------------------------------------------------------


def soft_disk(center: tuple[float, float], radius: float, edge: float = 0.5) -> np.ndarray:
    """A max-normalized soft-aperture disk (tanh edge) on the 256 x 256 detector, float64.

    .. code-block:: python

        p = soft_disk((128, 128), 5.08)
    """
    rr, cc = np.indices(SHAPE)
    d = 0.5 * (1.0 - np.tanh((np.hypot(rr - center[0], cc - center[1]) - radius) / edge))
    return d / d.max()


def fourier_shift(a: np.ndarray, dr: float, dc: float) -> np.ndarray:
    """``a`` translated by (dr, dc) px (circular, band-limited).

    .. code-block:: python

        m = fourier_shift(p, 0.5, 0.25)
    """
    kr, kc = np.fft.fftfreq(a.shape[0])[:, None], np.fft.fftfreq(a.shape[1])[None, :]
    return np.fft.ifft2(np.fft.fft2(a) * np.exp(-2j * np.pi * (kr * dr + kc * dc))).real


def parabolic_peak(c: np.ndarray) -> tuple[float, float]:
    """Sub-pixel maximum of a map: the integer argmax refined by a 3-point parabola per axis (circular neighbours).

    .. code-block:: python

        parabolic_peak(response(m, p))
    """
    i, j = np.unravel_index(int(np.argmax(c)), c.shape)
    h, w = c.shape

    def vertex(a: float, b: float, mid: float) -> float:
        return 0.5 * (a - b) / (a - 2.0 * mid + b)

    return (i + vertex(c[(i - 1) % h, j], c[(i + 1) % h, j], c[i, j]),
            j + vertex(c[i, (j - 1) % w], c[i, (j + 1) % w], c[i, j]))


# ---------------------------------------------------------------------------------------------------------------------
# channel: F1-F6
# ---------------------------------------------------------------------------------------------------------------------


def f1_translation() -> tuple[bool, str, str]:
    """An integer-translated soft disk puts the response maximum at the translated pixel."""
    p = soft_disk((128, 128), 5.08)
    got = [tuple(int(v) for v in np.unravel_index(int(np.argmax(s3d.response(5.0 * soft_disk(c, 5.08), p))), SHAPE))
           for c in ((100, 150), (128, 128), (40, 210))]
    return got == [(100, 150), (128, 128), (40, 210)], "[(100, 150), (128, 128), (40, 210)]", str(got)


def f2_subpixel() -> tuple[bool, str, str]:
    """A Fourier-shifted disk (0.5, 0.25 px; and +20.5, -30.25 px) gives a parabolic peak within 0.05 px, for
    disks of 1, 2 and 4 mrad radius."""
    worst = 0.0
    for radius in (2.54, 5.08, 10.16):
        p = soft_disk((128, 128), radius)
        for dr, dc in ((0.5, 0.25), (20.5, -30.25), (0.25, 0.5)):
            pk = parabolic_peak(s3d.response(fourier_shift(p, dr, dc), p))
            worst = max(worst, abs(pk[0] - (128 + dr)), abs(pk[1] - (128 + dc)))
    return worst <= 0.05, "max |error| <= 0.05 px", f"{worst:.4f} px"


def f3_wraparound() -> tuple[bool, str, str]:
    """A disk straddling the border correlates to the circularly wrapped location."""
    p = soft_disk((128, 128), 5.08)
    # Disk centred at (-2, 5) == (254, 5) after wrapping.
    m = fourier_shift(p, 254 - 128, 5 - 128)
    got = tuple(int(v) for v in np.unravel_index(int(np.argmax(s3d.response(m, p))), SHAPE))
    return got == (254, 5), "(254, 5)", str(got)


def f4_origin() -> tuple[bool, str, str]:
    """ifftshift maps index 128 to 0; a centred disk's unit kernel has its centroid within 0.05 px of (128, 128);
    a disk correlated with itself peaks at (128, 128)."""
    delta = np.zeros(SHAPE)
    delta[128, 128] = 1.0
    moved = tuple(int(v) for v in np.argwhere(np.fft.ifftshift(delta))[0])
    p = soft_disk((128, 128), 5.08)
    cen = s3d.centroid_offset(s3d.unit_kernel(p))
    self_peak = tuple(int(v) for v in np.unravel_index(int(np.argmax(s3d.response(p, p))), SHAPE))
    ok = moved == (0, 0) and cen <= 0.05 and self_peak == (128, 128)
    return ok, "(0, 0); centroid <= 0.05; self peak (128, 128)", f"{moved}; {cen:.2e}; {self_peak}"


def f5_transform() -> tuple[bool, str, str]:
    """T is odd, strictly monotone and finite with T(0) = 0; one cast from float64 to float32."""
    s, a = 0.37, 1.9
    x = np.concatenate([-np.logspace(-12, 300, 400)[::-1], [0.0], np.logspace(-12, 300, 400)])
    z = s3d.transform(x, s, a)
    once = (np.arcsinh(x / s) / a).astype(np.float32)
    ok = (z.dtype == np.float32 and z[400] == 0.0 and np.array_equal(z[:400], -z[401:][::-1])
          and bool(np.all(np.diff(z.astype(np.float64)) >= 0)) and bool(np.isfinite(z).all())
          and np.array_equal(z, once) and s3d.transform(np.array([0.5]), 0.5, 1.0)[0] == np.float32(np.arcsinh(1.0)))
    return ok, "odd, non-decreasing, finite, T(0)=0, single float32 cast", f"dtype {z.dtype}, max |T| {np.abs(z).max()}"


def f6_degenerate() -> tuple[bool, str, str]:
    """Zero-scale and non-finite inputs raise before any fit."""
    zero = np.zeros(SHAPE)
    bad = np.ones(SHAPE)
    bad[3, 4] = np.nan
    cases = {"zero maps": _raises(lambda: s3d.scale_constants([zero])),
             "non-finite map": _raises(lambda: s3d.scale_constants([bad])),
             "no map": _raises(lambda: s3d.scale_constants([])),
             "s = 0": _raises(lambda: s3d.transform(zero, 0.0, 1.0)),
             "a = nan": _raises(lambda: s3d.transform(zero, 1.0, float("nan")))}
    return all(cases.values()), "every case raises", str(cases)


def f7_scale() -> tuple[bool, str, str]:
    """s and a: median |C| over every pixel of every map, then RMS of asinh(C / s) (hand values)."""
    maps = [np.array([[1.0, -2.0], [3.0, -4.0]]), np.array([[5.0, 6.0], [-7.0, 8.0]])]
    s, a = s3d.scale_constants(maps)
    v = np.arcsinh(np.array([1, -2, 3, -4, 5, 6, -7, 8], float) / 4.5)
    return (s == 4.5 and math.isclose(a, math.sqrt(np.mean(v * v)), rel_tol=1e-14),
            f"s 4.5, a {math.sqrt(np.mean(v * v)):.15f}", f"s {s}, a {a:.15f}")


# ---------------------------------------------------------------------------------------------------------------------
# audit
# ---------------------------------------------------------------------------------------------------------------------


def a_classes() -> tuple[bool, str, str]:
    """First match: identical, redundant (max <= tau_round), distinguishable (p95 >= tau_info), else ambiguous;
    a non-finite metric is never a class pass (finite False)."""
    c = s3d.classify
    got = {
        "identical": c([0.0] * 4, [True] * 4, TAU_ROUND, TAU_INFO)["class"],
        "redundant_at_bound": c([0.0, TAU_ROUND], [True, False], TAU_ROUND, TAU_INFO)["class"],
        "ambiguous_above_round": c([0.0, 1.0001 * TAU_ROUND], [True, False], TAU_ROUND, TAU_INFO)["class"],
        "distinguishable_p95_at_bound": c([TAU_INFO] * 20, [False] * 20, TAU_ROUND, TAU_INFO)["class"],
        "ambiguous_p95_below": c([0.99 * TAU_INFO] * 20, [False] * 20, TAU_ROUND, TAU_INFO)["class"],
        # 99 identical frames and one large one: p95 (linear) is 0 < tau_info, so ambiguous, not distinguishable.
        "ambiguous_one_outlier": c([0.0] * 99 + [1.0], [True] * 99 + [False], TAU_ROUND, TAU_INFO)["class"],
        "nonfinite": c([0.0, float("nan")], [True, False], TAU_ROUND, TAU_INFO)["class"]}
    finite = c([0.0, float("nan")], [True, False], TAU_ROUND, TAU_INFO)["finite"]
    want = {"identical": "identical", "redundant_at_bound": "redundant", "ambiguous_above_round": "ambiguous",
            "distinguishable_p95_at_bound": "distinguishable", "ambiguous_p95_below": "ambiguous",
            "ambiguous_one_outlier": "ambiguous", "nonfinite": "ambiguous"}
    return got == want and finite is False, str(want) + ", finite False", str(got) + f", finite {finite}"


def a_rel_l2() -> tuple[bool, str, str]:
    """rel L2 with the reference named second; zero reference gives NaN; Pearson of identical arrays is 1."""
    b = np.arange(1.0, 9.0)
    vals = (s3d.rel_l2(b, b), s3d.rel_l2(1.01 * b, b), s3d.rel_l2(b, 0 * b), s3d.pearson(b, 3 * b + 1))
    ok = vals[0] == 0.0 and math.isclose(vals[1], 0.01, rel_tol=1e-12) and math.isnan(vals[2]) \
        and math.isclose(vals[3], 1.0, rel_tol=1e-15)
    return ok, "0, 0.01, NaN, 1", str(vals)


def a_geometry() -> tuple[bool, str, str]:
    """Relativistic lambda(300 keV) = 0.0196875 A; alpha / (lambda dq) at 1 mrad = 2.5397 px; r50 of soft disks
    with those radii within 0.5 px; centroid 0 for centred disks."""
    lam = s3d.wavelength_A(300.0)
    rows = []
    for alpha in (1.0, 2.0, 4.0, 1.05, 2.1, 4.2):
        r = s3d.disk_radius_px(alpha, 300.0, 0.02)
        k = s3d.unit_kernel(soft_disk((128, 128), r))
        rows.append((alpha, round(r, 4), round(s3d.half_radius(k), 4), s3d.centroid_offset(k)))
    ok = (abs(lam - 0.0196875) < 2e-7 and abs(rows[0][1] - 2.5397) < 1e-3
          and all(abs(r50 - r) <= 0.5 and cen <= 0.05 for _, r, r50, cen in rows))
    return ok, "lambda 0.0196875; r(1 mrad) 2.5397; |r50 - r| <= 0.5; centroid <= 0.05", f"{lam:.7f}; {rows}"


def a_keys() -> tuple[bool, str, str]:
    """A view maps to exactly one library key within 1e-9 mrad; a missing or doubled key stops the run (B0)."""
    keys = [1.0, 2.0, 4.0, 1.05, 2.1, 4.2]
    ok = (s3d.match_key(2.1, keys, 1e-9) == 2.1 and s3d.match_key(1.05 + 1e-12, keys, 1e-9) == 1.05
          and _raises(lambda: s3d.match_key(1.5, keys, 1e-9))
          and _raises(lambda: s3d.match_key(2.0, [2.0, 2.0 + 1e-12], 1e-9)))
    return ok, "exact and 1e-12 match; missing and double raise", str(ok)


def synthetic_receipt(branch: str = "B1") -> dict[str, Any]:
    """A receipt that satisfies the frozen schema (synthetic values).

    .. code-block:: python

        s3d.validate_receipt(synthetic_receipt(), schema)
    """
    cls = {"class": "identical", "n": 3, "n_identical": 3, "max_rel_l2": 0.0, "p95_rel_l2": 0.0}
    return {"protocol_id": "3D-F1", "schema": "3D-receipt-1", "freeze_sha256sums": "0" * 64, "plan_sha256": "f" * 64,
            "implementation": {}, "inputs": {}, "constants": {"s": 1.0, "a": 1.0, "dose": 3776776.235382502,
                                                              "count_seed": 20261209, "maps": 3150},
            "fixtures": {"passed": 1, "total": 1}, "integrity": {}, "classes": {"A1-train": cls}, "branch": branch,
            "reasons": [], "fits": [], "partitions": [], "aliases": [], "primary": None, "contrasts": [],
            "matched_claim": {"allowed": False, "why": "x"}, "fit_check": None, "written": "2026-12-18T00:00:00Z"}


def a_receipt(schema: Mapping[str, Any]) -> tuple[bool, str, str]:
    """The frozen schema accepts a valid receipt and rejects a wrong dose, branch, digest, class or missing key."""
    good = s3d.validate_receipt(synthetic_receipt(), schema)
    bad = []
    for mutate in (lambda r: r["constants"].update(dose=3.0e6), lambda r: r.update(branch="B5"),
                   lambda r: r.update(plan_sha256="xyz"), lambda r: r["classes"]["A1-train"].update(**{"class": "x"}),
                   lambda r: r.pop("aliases"), lambda r: r["constants"].update(s=0.0)):
        r = synthetic_receipt()
        mutate(r)
        bad.append(len(s3d.validate_receipt(r, schema)) > 0)
    return not good and all(bad), "valid: no problem; each mutation rejected", f"{good}; {bad}"


# ---------------------------------------------------------------------------------------------------------------------
# branch
# ---------------------------------------------------------------------------------------------------------------------


def _cls(name: str, n: int = 10) -> dict[str, Any]:
    return {"class": name, "n": n, "n_identical": n if name == "identical" else 0, "max_rel_l2": 0.0,
            "p95_rel_l2": 0.0, "finite": True}


def synthetic_classes(**override: str) -> dict[str, dict[str, Any]]:
    """Every receipt class item (B1 by default: A1-train identical, A2 distinguishable, A3 redundant, A4/A5 clean).

    .. code-block:: python

        synthetic_classes(**{"A3/astig_D": "distinguishable"})
    """
    out = {"A1-train": "identical", "A2": "distinguishable", **{f"A3/{c}": "redundant" for c in s3d.CONDITIONS},
           "A4": "redundant", "A5a": "identical", "A5b/defocus_p_B": "identical", "A5b/defocus_m_C": "identical",
           "A7": "distinguishable", "A1-tmpl/1": "identical"}
    out |= override
    return {k: _cls(v) for k, v in out.items()}


def b_rules() -> tuple[bool, str, str]:
    """The branch rule in order B0, B3, B4, B2, B1, with matched attribution withheld when A4/A5 is not clean."""
    ok_int = {"A1-ch": True, "A6_count_parity": True}
    nonfinite = synthetic_classes()
    nonfinite["A2"]["finite"] = False
    cases = {
        "B0 integrity": (s3d.decide_branch({**ok_int, "A6_count_parity": False}, synthetic_classes()), "B0", False),
        "B0 non-finite": (s3d.decide_branch(ok_int, nonfinite), "B0", False),
        # B3 precedes B4: A1-train not bitwise identical even if A2 is also not distinguishable.
        "B3 redundant": (s3d.decide_branch(ok_int, synthetic_classes(**{"A1-train": "redundant", "A2": "ambiguous"})),
                         "B3", False),
        "B4 ambiguous A2": (s3d.decide_branch(ok_int, synthetic_classes(A2="ambiguous")), "B4", False),
        "B4 redundant A2": (s3d.decide_branch(ok_int, synthetic_classes(A2="redundant")), "B4", False),
        "B2": (s3d.decide_branch(ok_int, synthetic_classes(**{"A3/astig_D": "distinguishable"})), "B2", True),
        "B1 withheld A5a": (s3d.decide_branch(ok_int, synthetic_classes(**{"A3/astig_D": "distinguishable",
                                                                           "A5a": "ambiguous"})), "B1", False),
        "B1 withheld A4": (s3d.decide_branch(ok_int, synthetic_classes(**{"A3/defocus_p_B": "distinguishable",
                                                                          "A4": "distinguishable"})), "B1", False),
        "B1 A3 redundant": (s3d.decide_branch(ok_int, synthetic_classes()), "B1", False),
        "B1 A3 ambiguous": (s3d.decide_branch(ok_int, synthetic_classes(**{"A3/astig_D": "ambiguous"})), "B1", False),
    }
    got = {k: (v[0][0], v[0][2]["allowed"]) for k, v in cases.items()}
    want = {k: (v[1], v[2]) for k, v in cases.items()}
    return got == want, str(want), str(got)


# ---------------------------------------------------------------------------------------------------------------------
# matrix (the frozen matrix itself)
# ---------------------------------------------------------------------------------------------------------------------


def m_branches(matrix: Mapping[str, Any]) -> tuple[bool, str, str]:
    """Per branch: exact logical counts, unique ids and folders, fitted arms present, contrasts inside the branch,
    the locked primary first, the fit check among the fits; B3 disabled; order B0, B3, B4, B2, B1."""
    want = {"B0": 0, "B3": 0, "B4": 24, "B2": 50, "B1": 38}
    got, problems = {}, []
    for b, spec in matrix["branches"].items():
        parts = s3d.branch_partitions(matrix, b)
        got[b] = len(parts)
        if len({p["id"] for p in parts}) != len(parts) or len({p["folder"] for p in parts}) != len(parts):
            problems.append(f"{b}: duplicate id or folder")
        if spec["action"] != "run":
            continue
        arms = {p["arm"] for p in parts}
        weights = {p["weights"] for p in parts if p["arm"] != "IMG"}
        if not weights <= set(spec["fits"]):
            problems.append(f"{b}: partition weights {sorted(weights - set(spec['fits']))} not fitted")
        for cid in spec["contrasts"]:
            c = matrix["contrasts"][cid]
            if not {c["left"], c["right"]} <= arms:
                problems.append(f"{b}: {cid} arm missing")
        if spec["contrasts"][0] != spec["primary"] or spec["fit_check"] not in spec["fits"]:
            problems.append(f"{b}: primary or fit check")
        for arm in arms:
            for seed in s3d.SEEDS:
                conds = {p["condition"] for p in parts if p["arm"] == arm and p["seed"] == seed}
                full = {"alpha105_E"} if arm == "D-cal" else set(s3d.CONDITIONS)
                if conds != full:
                    problems.append(f"{b}: {arm} {seed} conditions {sorted(conds)}")
    ok = (got == want == matrix["counts"] and not problems and matrix["branches"]["B3"]["enabled"] is False
          and matrix["branch_order"] == ["B0", "B3", "B4", "B2", "B1"])
    return ok, f"{want}; no problem", f"{got}; {problems}"


def m_aliases(matrix: Mapping[str, Any]) -> tuple[bool, str, str]:
    """Aliases need the same weights and bitwise channel 3 on every frame: Matched -> Angle where A3 is identical,
    D-cal -> Angle where A7 is identical; IMG and different weights never alias; no alias chain; logical count kept."""
    parts = s3d.branch_partitions(matrix, "B2")
    identical = {("clean", "matched", "angle"): True, ("alpha105_E", "nominal", "angle"): True,
                 ("astig_D", "angle", "fixed"): True}
    aliases = s3d.alias_table(parts, identical)
    got = sorted((a["partition"], a["alias_of"]) for a in aliases)
    want = sorted([("3D:IMG-Matched:h0:clean", "3D:IMG-Angle:h0:clean"),
                   ("3D:IMG-Matched:h1:clean", "3D:IMG-Angle:h1:clean"),
                   ("3D:D-cal:h0:alpha105_E", "3D:IMG-Angle:h0:alpha105_E"),
                   ("3D:D-cal:h1:alpha105_E", "3D:IMG-Angle:h1:alpha105_E")])
    targets = {a["alias_of"] for a in aliases}
    chains = targets & {a["partition"] for a in aliases}
    none = s3d.alias_table(s3d.branch_partitions(matrix, "B1"), {})
    ok = got == want and not chains and not none and len(parts) == 50 and all(a["why"] for a in aliases)
    return ok, f"{want}; no chain; none without identity", f"{got}; chains {chains}; {len(none)}"


def m_locked_primary(matrix: Mapping[str, Any]) -> tuple[bool, str, str]:
    """The receipt's primary is the branch's frozen primary whatever the outcome; a failed primary retains IMG even
    when a secondary contrast advances (gatekeeping)."""
    lab = {cid: {"overall": {"label": "INCONCLUSIVE"}, "weak": {"label": "NO_WEAK_RECOVERY_SHOWN"}}
           for cid in ("C1", "C2", "C4")}
    out = {}
    for b in ("B1", "B2", "B4"):
        lab2 = {**lab, **{c: {"overall": {"label": "ADVANCE"}, "weak": {"label": "WEAK_RECOVERY"}}
                          for c in ("C1", "C2", "C4") if c != matrix["branches"][b]["primary"]}}
        r = s3d.recommendation(b, lab2, {"C3": True, "C5": True, "C6": True}, {"allowed": True})
        out[b] = (r["primary"], r["recommend"])
    want = {b: (matrix["branches"][b]["primary"], "RETAIN_IMG") for b in ("B1", "B2", "B4")}
    return out == want, str(want), str(out)


# ---------------------------------------------------------------------------------------------------------------------
# decision
# ---------------------------------------------------------------------------------------------------------------------


def _row(est: float, low: float, high: float, seeds: Sequence[float] | None = None) -> dict[str, Any]:
    return {"estimate": est, "low_95": low, "high_95": high, "seeds": list(seeds if seeds is not None else [est, est])}


def passing_rows() -> dict[str, dict[str, Any]]:
    """Contrast rows that meet every overall criterion exactly at (or just inside) the frozen bounds.

    .. code-block:: python

        s3d.overall_label(passing_rows(), True)["label"]   # 'ADVANCE'
    """
    return {"irap": _row(0.010, 1e-9, 0.02, [1e-9, 0.02]), "ap": _row(0.0, -0.01 + 1e-9, 0.01),
            "weak_b50": _row(0.0, -0.03 + 1e-9, 0.02), "strong_b50": _row(0.0, -0.03 + 1e-9, 0.02),
            "mae_b50": _row(0.0, -0.01, 0.05 - 1e-9)}


def d_overall() -> tuple[bool, str, str]:
    """ADVANCE needs all eight; each criterion failing alone gives INCONCLUSIVE; IR-AP high < 0.010 gives
    NO_MEANINGFUL_GAIN; NaN never meets a criterion."""
    base = passing_rows()
    got = {"all": s3d.overall_label(base, True)["label"], "rate": s3d.overall_label(base, False)["label"]}
    mutations = {"1": ("irap", "estimate", 0.010 - 1e-12), "2": ("irap", "seeds", [0.0, 0.02]),
                 "3": ("irap", "low_95", 0.0), "4": ("ap", "low_95", -0.010), "5": ("weak_b50", "low_95", -0.03),
                 "6": ("strong_b50", "low_95", -0.03), "7": ("mae_b50", "high_95", 0.05),
                 "nan": ("weak_b50", "low_95", float("nan"))}
    for k, (row, field, value) in mutations.items():
        rows = {n: dict(r) for n, r in base.items()}
        rows[row][field] = value
        got[k] = s3d.overall_label(rows, True)["label"]
    low = {n: dict(r) for n, r in base.items()}
    low["irap"] = _row(0.005, -0.002, 0.0099)
    got["no_gain"] = s3d.overall_label(low, True)["label"]
    want = {"all": "ADVANCE", "rate": "INCONCLUSIVE", **dict.fromkeys(mutations, "INCONCLUSIVE"),
            "no_gain": "NO_MEANINGFUL_GAIN"}
    return got == want, str(want), str(got)


def d_practical() -> tuple[bool, str, str]:
    """PRACTICAL_GAIN at exactly +0.03 with both seeds and the lower bound above 0 and rates matched;
    NO_PRACTICAL_GAIN when high < 0.03 with rates matched; otherwise (or unmatched/exhausted) UNRESOLVED."""
    p = s3d.practical_label
    got = {"gain": p(_row(0.03, 0.001, 0.06), True), "below": p(_row(0.029, 0.001, 0.05), True),
           "seed": p(_row(0.04, 0.001, 0.07, [0.08, 0.0]), True), "unmatched": p(_row(0.04, 0.01, 0.07), False),
           "none": p(_row(0.0, -0.02, 0.0299), True), "none_unmatched": p(_row(0.0, -0.02, 0.0299), False)}
    want = {"gain": "PRACTICAL_GAIN", "below": "UNRESOLVED", "seed": "UNRESOLVED", "unmatched": "UNRESOLVED",
            "none": "NO_PRACTICAL_GAIN", "none_unmatched": "UNRESOLVED"}
    return got == want, str(want), str(got)


def d_weak() -> tuple[bool, str, str]:
    """WEAK_RECOVERY only when END coverage, equal-count coverage and the rate-matched B50 weak recall all have
    a lower bound above 0."""
    pos, zero = _row(0.02, 0.001, 0.04), _row(0.02, 0.0, 0.04)
    got = {"all": s3d.weak_label(pos, pos, pos, True)["label"], "end": s3d.weak_label(zero, pos, pos, True)["label"],
           "min": s3d.weak_label(pos, zero, pos, True)["label"], "b50": s3d.weak_label(pos, pos, zero, True)["label"],
           "rate": s3d.weak_label(pos, pos, pos, False)["label"]}
    want = {"all": "WEAK_RECOVERY", **dict.fromkeys(("end", "min", "b50", "rate"), "NO_WEAK_RECOVERY_SHOWN")}
    return got == want, str(want), str(got)


def _labels(**overall: str) -> dict[str, dict[str, Any]]:
    return {cid: {"overall": {"label": lab}, "weak": {"label": "WEAK_RECOVERY"}} for cid, lab in overall.items()}


def d_recommendation() -> tuple[bool, str, str]:
    """The frozen recommendation table, row by row."""
    r = s3d.recommendation
    adv, inc = "ADVANCE", "INCONCLUSIVE"
    got = {
        "B1 fail": r("B1", _labels(C1=inc, C2=adv), {"C3": True}, {"allowed": False})["recommend"],
        "B1 C3": r("B1", _labels(C1=adv, C2=adv), {"C3": True}, {"allowed": False})["recommend"],
        "B1 C2": r("B1", _labels(C1=adv, C2=adv), {"C3": False}, {"allowed": False})["recommend"],
        "B1 unresolved": r("B1", _labels(C1=adv, C2=inc), {"C3": False}, {"allowed": False})["attribution"],
        "B2 matched": r("B2", _labels(C1=adv, C2=adv, C4=adv), {"C3": True, "C5": True, "C6": True},
                        {"allowed": True})["recommend"],
        "B2 no claim": r("B2", _labels(C1=adv, C2=adv, C4=adv), {"C3": True, "C5": True, "C6": True},
                         {"allowed": False})["recommend"],
        "B2 C6 unsupported": r("B2", _labels(C1=adv, C2=inc, C4=adv), {"C3": False, "C5": True, "C6": False},
                               {"allowed": True})["recommend"],
        "B2 C1 fails": r("B2", _labels(C1=inc, C2=adv, C4=adv), {"C3": True, "C5": True, "C6": False},
                         {"allowed": True})["recommend"],
        "B4": r("B4", _labels(C2=adv), {}, {"allowed": False})["recommend"],
        "B4 fail": r("B4", _labels(C2=inc), {}, {"allowed": False})["recommend"]}
    want = {"B1 fail": "RETAIN_IMG", "B1 C3": "IMG-Angle", "B1 C2": "IMG-Fixed", "B1 unresolved": "unresolved",
            "B2 matched": "IMG-Matched", "B2 no claim": "IMG-Angle", "B2 C6 unsupported": "IMG-Angle",
            "B2 C1 fails": "RETAIN_IMG", "B4": "IMG-Fixed", "B4 fail": "RETAIN_IMG"}
    return got == want, str(want), str(got)


def d_irap_passes_weak_deteriorates() -> tuple[bool, str, str]:
    """IR-AP passes but weak recall deteriorates: (a) B50 weak recall falls beyond -0.03 -> criterion 5 fails,
    INCONCLUSIVE, IMG retained; (b) a mild loss inside the guard -> ADVANCE overall, NO_WEAK_RECOVERY_SHOWN, and the
    recommendation states an overall gain without weak-peak recovery (no weak-peak replacement)."""
    strong = {"irap": _row(0.03, 0.02, 0.04, [0.03, 0.03]), "ap": _row(0.02, 0.01, 0.03),
              "strong_b50": _row(0.05, 0.03, 0.07), "mae_b50": _row(0.0, -0.01, 0.01)}
    worse = {**strong, "weak_b50": _row(-0.06, -0.09, -0.03, [-0.06, -0.06])}
    mild = {**strong, "weak_b50": _row(-0.01, -0.02, 0.0, [-0.01, -0.01])}
    a = s3d.overall_label(worse, True)
    b = s3d.overall_label(mild, True)
    weak_b = s3d.weak_label(_row(-0.01, -0.02, 0.0), _row(-0.01, -0.03, 0.01), mild["weak_b50"], True)
    lab_a = {"C1": {"overall": a, "weak": {"label": "NO_WEAK_RECOVERY_SHOWN"}},
             "C2": {"overall": {"label": "INCONCLUSIVE"}, "weak": {"label": "NO_WEAK_RECOVERY_SHOWN"}}}
    lab_b = {"C1": {"overall": b, "weak": weak_b},
             "C2": {"overall": {"label": "INCONCLUSIVE"}, "weak": {"label": "NO_WEAK_RECOVERY_SHOWN"}}}
    ra = s3d.recommendation("B1", lab_a, {"C3": True}, {"allowed": False})
    rb = s3d.recommendation("B1", lab_b, {"C3": True}, {"allowed": False})
    got = (a["label"], a["failed"], ra["recommend"], b["label"], weak_b["label"], rb["recommend"], rb["weak_peaks"],
           rb["note"])
    want = ("INCONCLUSIVE", ["5_b50_weak_low_above_-0.03"], "RETAIN_IMG", "ADVANCE", "NO_WEAK_RECOVERY_SHOWN",
            "IMG-Angle", False, "overall gain without weak-peak recovery (not a weak-peak replacement)")
    return got == want, str(want), str(got)


# ---------------------------------------------------------------------------------------------------------------------
# coverage
# ---------------------------------------------------------------------------------------------------------------------


def c_ranks() -> tuple[bool, str, str]:
    """Smallest stored rank within 2 px (inclusive edge); none gives -1; limits min(K, L_left, L_right); covered
    iff rank < limit."""
    cands = np.array([[10.0, 10.0], [50.0, 50.0], [10.0, 11.0], [30.0, 32.0]])
    refs = np.array([[10.0, 10.5], [30.0, 30.0], [80.0, 80.0], [50.0, 52.0000001]])
    near = s3d.near_ranks(cands, refs, 2.0)
    lim = s3d.pair_limits(np.array([4, 120]), np.array([2, 90]), 100)
    dec = s3d.pair_limits(np.array([4, 120]), np.array([2, 90]), None)
    cov = s3d.covered(np.array([0, 3, -1, 1]), np.zeros(4, np.int64), np.array([2]))
    ok = (near.tolist() == [0, 3, -1, -1] and lim.tolist() == [2, 90] and dec.tolist() == [2, 90]
          and cov.tolist() == [True, False, False, True]
          and s3d.near_ranks(np.empty((0, 2)), refs, 2.0).tolist() == [-1] * 4)
    observed = f"{near.tolist()}; {lim.tolist()}; {dec.tolist()}; {cov.tolist()}"
    return ok, "[0, 3, -1, -1]; [2, 90]; [2, 90]; [T, F, F, T]", observed


def c_pooled() -> tuple[bool, str, str]:
    """Pooled multiplicity-weighted share = brute force over replicated families (repeated and absent families)."""
    rng = np.random.default_rng(5)
    fam = rng.integers(0, 7, 200)
    hit = rng.random(200) < 0.6
    member = rng.random(200) < 0.3
    mm = np.vstack([np.ones(7), rng.integers(0, 3, (5, 7)).astype(float), np.eye(7)])
    got = s3d.pooled_share(hit, member, fam, mm)
    want = []
    for row in mm:
        w = row[fam]
        den = np.sum(w * member)
        want.append(np.sum(w * member * hit) / den if den > 0 else np.nan)
    ok = np.allclose(got, want, rtol=0, atol=1e-15, equal_nan=True)
    return bool(ok), "brute force within 1e-15", f"max |diff| {np.nanmax(np.abs(got - np.array(want))):.1e}"


def c_overlap() -> tuple[bool, str, str]:
    """d_nn / (2 r): bins [0,1), [1,1.5), [1.5,2), [2,inf); a lone reference has d_nn = inf (last bin)."""
    rc = np.array([[0.0, 0.0], [0.0, 10.0], [0.0, 25.0], [5.0, 5.0], [100.0, 100.0]])
    frame = np.array([0, 0, 0, 1, 2])
    ratio, b = s3d.overlap_bins(rc[[0, 1, 2]], frame[[0, 1, 2]], np.array([5.0]))
    _, lone = s3d.overlap_bins(rc[[3]], np.array([0]), np.array([2.0]))
    exact = s3d.overlap_bins(np.array([[0.0, 0.0], [0.0, 15.0]]), np.zeros(2, np.int64), np.array([5.0]))[1]
    ok = ratio.tolist() == [1.0, 1.0, 1.5] and b.tolist() == [1, 1, 2] and lone.tolist() == [3] \
        and exact.tolist() == [2, 2]
    observed = f"{ratio.tolist()}, {b.tolist()}; {lone.tolist()}; {exact.tolist()}"
    return ok, "ratios [1, 1, 1.5], bins [1, 1, 2]; lone 3; 1.5 -> 2", observed


# ---------------------------------------------------------------------------------------------------------------------
# fit (tiny CPU fit; random tensors)
# ---------------------------------------------------------------------------------------------------------------------


def t_fit_loop() -> tuple[bool, str, str]:
    """Three IMG updates on four random frames (batch 2): two runs give equal state digests; the epoch callback
    fires once (one complete epoch); the batch-order digest equals the history's; channel 3 alone changes."""
    import torch

    from dinoexplora_pilot.v3 import readout as ro

    g = torch.Generator().manual_seed(0)
    x = torch.randn(4, 3, *SHAPE, generator=g)
    z = torch.randn(4, *SHAPE, generator=g)
    y = (torch.rand(4, 1, *SHAPE, generator=g) > 0.995).float()
    batch = ro.Batch(y, torch.ones(4, 1, *SHAPE, dtype=torch.bool), y.bool(), torch.zeros(4, 2, *SHAPE),
                     torch.zeros(4, 1, *SHAPE))

    td = SimpleNamespace(ids=["a", "b", "c", "d"], batch=batch, pos_weight=25.0)
    opt = {"lr": 1e-3, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.0}
    calls: list[int] = []
    runs = [s3d.fit_loop(ro.start("IMG", 17), s3d.arm_inputs(x, z), td, 29, 2, 3, "cpu", opt,
                         lambda e, f: calls.append(e))[0] for _ in range(2)]
    states = [[r["state_sha256"] for r in rows] for rows in runs]
    digest = s3d.batch_order_digest(td.ids, 29, 2, 1)
    arm = s3d.with_channel3(x[:2], z[:2])
    ok = (states[0] == states[1] and len(set(states[0])) == 3 and calls == [0, 0]
          and digest == fingerprint([r["batch_sha256"] for r in runs[0][:2]])
          and torch.equal(arm[:, :2], x[:2, :2]) and torch.equal(arm[:, 2], z[:2])
          and not torch.equal(x[:2, 2], z[:2]))
    return ok, "equal digests; callback [0, 0]; batch-order digest; channels 1-2 kept", \
        f"{states[0] == states[1]}; {calls}; {digest[:12]}"


# ---------------------------------------------------------------------------------------------------------------------
# dry run on synthetic draws (every run branch of the frozen matrix)
# ---------------------------------------------------------------------------------------------------------------------


def _metric_of(key: str) -> str:
    """The effect name of a saved key (rule keys keep their metric; parity keys their own name)."""
    if key == s3d.OVERALL_IRAP:
        return "irap"
    if key == "ap_px2":
        return "ap"
    return key.rsplit("|", 1)[-1]


class LazyDraws(dict):
    """Deterministic synthetic rows (point, 2,000 draws, 7 families) of one (unit, condition), made on first access:
    ``effect[metric]`` plus noise of SD 0.002; FP/frame equals the rule's budget, never exhausted.

    .. code-block:: python

        d = LazyDraws("IMG:h0", "astig_D", {"irap": 0.02})
        d["B50|all|fp_per_frame"][0]   # 50.0
    """

    def __init__(self, unit: str, cond: str, effect: Mapping[str, float]) -> None:
        super().__init__()
        self.unit, self.cond, self.effect = unit, cond, dict(effect)

    def __missing__(self, key: str) -> np.ndarray:
        metric = _metric_of(key)
        rule = key.split("|", 1)[0]
        if metric == "fp_per_frame":
            value = np.full(N_ROWS, float(rule[1:]) if rule.startswith("B") else 1.0)
        elif metric == "next_fp_per_frame":
            value = np.full(N_ROWS, float(rule[1:]) + 1.0 if rule.startswith("B") else np.nan)
        elif metric == "exhausted":
            value = np.zeros(N_ROWS)
        else:
            seed = int.from_bytes(hashlib.sha256(f"{self.unit}|{self.cond}|{key}".encode()).digest()[:8], "little")
            value = 0.5 + self.effect.get(metric, 0.0) + 0.002 * np.random.default_rng(seed).standard_normal(N_ROWS)
        self[key] = value
        return value


def synthetic_evidence(parts: Sequence[Mapping[str, Any]], aliases: Sequence[Mapping[str, Any]],
                       effects: Mapping[str, Mapping[str, float]]) -> rp3.Evidence:
    """Evidence of a branch's partitions on synthetic draws; an alias shares its target's draws.

    .. code-block:: python

        ev = synthetic_evidence(parts, [], {"IMG-Angle": {"irap": 0.02}})
    """
    by_id = {p["id"]: p for p in parts}
    target = {a["partition"]: a["alias_of"] for a in aliases}
    draws: dict[tuple[str, str], LazyDraws] = {}
    for p in parts:
        src = by_id[target.get(p["id"], p["id"])]
        key = (s3d.unit_of(src), src["condition"])
        if key not in draws:
            draws[key] = LazyDraws(*key, effects.get(src["arm"], {}))
        draws[(s3d.unit_of(p), p["condition"])] = draws[key]
    return rp3.Evidence(draws, draws, WEIGHTS)


def dry_run(matrix: Mapping[str, Any], branch: str, effects: Mapping[str, Mapping[str, float]],
            identical: Mapping[tuple[str, str, str], bool], matched: Mapping[str, Any]) -> dict[str, Any]:
    """One branch end to end on synthetic draws: partitions, aliases, evidence, rate matching, every contrast,
    the three conclusions and the recommendation (the summary's decision path without files).

    .. code-block:: python

        r = dry_run(matrix, "B1", {"IMG-Angle": {"irap": 0.02}}, {}, {"allowed": False})
    """
    spec = matrix["branches"][branch]
    parts = s3d.branch_partitions(matrix, branch)
    aliases = s3d.alias_table(parts, identical)
    ev = synthetic_evidence(parts, aliases, effects)
    contrasts = {cid: matrix["contrasts"][cid] for cid in spec["contrasts"]}
    pairs = {cid: {"left": s3d.arm_units(c["left"]), "right": s3d.arm_units(c["right"])}
             for cid, c in contrasts.items() if "conditions" not in c}
    s = rp3.Settings((25.0, 50.0, 100.0, 650.0), 50.0, (25.0, 50.0, 100.0))
    rm = rp3.rate_match_table(ev, {"contrasts": pairs}, s)
    loc = pd.DataFrame([{"contrast": cid, "rule": "B50", "condition": COMPOSITE, "metric": "mae_difference",
                         "estimate": 0.0, "low_95": -0.01, "high_95": 0.01, "seed0": 0.0, "seed1": 0.0}
                        for cid in contrasts])
    cov: dict[tuple[str, str, str, str, str], np.ndarray] = {}
    for cid, c in contrasts.items():
        gain = effects.get(c["left"], {}).get("coverage", 0.0) - effects.get(c["right"], {}).get("coverage", 0.0)
        for i, seed in enumerate((*s3d.SEEDS, "pair")):
            rng = np.random.default_rng(i)
            cov[(cid, "min", "weak", COMPOSITE, seed)] = gain + 0.002 * rng.standard_normal(N_ROWS)
    result = s3d.conclusions(ev, contrasts, rm, loc, cov, branch, matched)
    table = s3d.contrast_tables(ev, {k: contrasts[k] for k in list(contrasts)[:1]}, s.rules())
    return {"partitions": len(parts), "aliases": aliases, "result": result, "rate_rows": len(rm),
            "contrast_rows": len(table), "defined": int(table.defined_draws.min())}


def r_dry_runs(matrix: Mapping[str, Any]) -> tuple[bool, str, str]:
    """Four synthetic scenarios over the frozen matrix: B1 Angle gain with weak recovery (IMG-Angle, weak peaks);
    B1 IR-AP gain with weak recall falling (IMG retained); B4 Fixed gain (IMG-Fixed); B2 Matched gain with clean
    attribution and aliases (IMG-Matched)."""
    gain = {"irap": 0.03, "ap": 0.02, "recall_weak": 0.05, "recall_strong": 0.02, "wrecall": 0.04,
            "cat_weak_generation": -0.05, "coverage": 0.04}
    runs = {
        "B1 angle": dry_run(matrix, "B1", {"IMG-Angle": gain, "IMG-Fixed": {"irap": 0.005}}, {}, {"allowed": False}),
        "B1 weak falls": dry_run(matrix, "B1", {"IMG-Angle": {**gain, "recall_weak": -0.08}}, {},
                                 {"allowed": False}),
        "B4 fixed": dry_run(matrix, "B4", {"IMG-Fixed": gain}, {}, {"allowed": False}),
        "B2 matched": dry_run(matrix, "B2", {"IMG-Matched": {k: 2 * v for k, v in gain.items()}, "IMG-Angle": gain,
                                             "IMG-Fixed": {"irap": 0.005}},
                              {("clean", "matched", "angle"): True, ("alpha105_E", "nominal", "angle"): True},
                              {"allowed": True})}
    got = {k: (r["partitions"], len(r["aliases"]), r["result"]["recommendation"]["recommend"],
               r["result"]["recommendation"]["weak_peaks"],
               r["result"]["labels"][matrix["branches"][k[:2]]["primary"]]["overall"]["label"],
               r["result"]["labels"][matrix["branches"][k[:2]]["primary"]]["practical"]["B50"])
           for k, r in runs.items()}
    want = {"B1 angle": (38, 0, "IMG-Angle", True, "ADVANCE", "PRACTICAL_GAIN"),
            "B1 weak falls": (38, 0, "RETAIN_IMG", False, "INCONCLUSIVE", "PRACTICAL_GAIN"),
            "B4 fixed": (24, 0, "IMG-Fixed", True, "ADVANCE", "PRACTICAL_GAIN"),
            "B2 matched": (50, 4, "IMG-Matched", True, "ADVANCE", "PRACTICAL_GAIN")}
    shapes = all(r["defined"] == s3d.N_DRAWS and r["rate_rows"] > 0 for r in runs.values())
    return got == want and shapes, str(want), str(got)


def r_failure_paths(matrix: Mapping[str, Any]) -> tuple[bool, str, str]:
    """Stops: B0 and B3 run no partition; an unknown branch, a missing contrast unit or a missing rate row raise."""
    zero = [len(s3d.branch_partitions(matrix, b)) for b in ("B0", "B3")]
    actions = [matrix["branches"][b]["action"] for b in ("B0", "B3")]
    parts = s3d.branch_partitions(matrix, "B4")
    ev = synthetic_evidence(parts, [], {})
    missing = _raises_any(lambda: s3d.contrast(ev, "IMG-Angle", "IMG", s3d.OVERALL_IRAP))
    no_rate = _raises_any(lambda: s3d.rate_ok(pd.DataFrame({"contrast": [], "rule": [], "cell": []}), "C1", "B50"))
    unknown = _raises_any(lambda: s3d.recommendation("B3", {}, {}, {}))
    ok = zero == [0, 0] and actions == ["stop_failure_record", "stop_for_review"] and missing and no_rate and unknown
    return ok, "[0, 0]; stop actions; three raises", f"{zero}; {actions}; {missing, no_rate, unknown}"


def _raises_any(fn: Callable[[], Any]) -> bool:
    try:
        fn()
    except Exception:  # noqa: BLE001 - any exception is the expected stop
        return True
    return False


# ---------------------------------------------------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------------------------------------------------


def run_stage03d_fixtures(matrix: Mapping[str, Any], schema: Mapping[str, Any], fit: bool = True) -> pd.DataFrame:
    """Every Stage 3D fixture as a table (``group``, ``case``, ``status``, ``expected``, ``observed``).

    ``matrix`` and ``schema`` are the frozen ``matrix.json`` and ``receipt_schema.json``; ``fit`` adds the tiny
    CPU fit (about 10 s).

    .. code-block:: python

        table = run_stage03d_fixtures(read_json(f / "matrix.json"), read_json(f / "receipt_schema.json"))
    """
    rows: list[dict[str, str]] = []
    for name, fn in (("F1 integer translation", f1_translation), ("F2 sub-pixel peak <= 0.05 px", f2_subpixel),
                     ("F3 wraparound", f3_wraparound), ("F4 FFT origin and centroid", f4_origin),
                     ("F5 transform T", f5_transform), ("F6 degenerate inputs raise", f6_degenerate),
                     ("scale constants by hand", f7_scale)):
        _guarded(rows, "channel", name, fn)
    for name, fn in (("class boundaries", a_classes), ("relative L2 and Pearson", a_rel_l2),
                     ("wavelength, disk radius, r50, centroid", a_geometry), ("library key match", a_keys),
                     ("receipt schema", lambda: a_receipt(schema))):
        _guarded(rows, "audit", name, fn)
    _guarded(rows, "branch", "branch rule B0, B3, B4, B2, B1 (withheld)", b_rules)
    for name, fn in (("counts, keys, fits, contrasts, primary", m_branches), ("aliases", m_aliases),
                     ("locked primary and gatekeeping", m_locked_primary)):
        _guarded(rows, "matrix", name, lambda fn=fn: fn(matrix))
    for name, fn in (("overall boundaries", d_overall), ("practical boundaries", d_practical),
                     ("weak recovery", d_weak), ("recommendation table", d_recommendation),
                     ("IR-AP passes but weak recall deteriorates", d_irap_passes_weak_deteriorates)):
        _guarded(rows, "decision", name, fn)
    for name, fn in (("ranks and limits", c_ranks), ("pooled share = brute force", c_pooled),
                     ("overlap bins", c_overlap)):
        _guarded(rows, "coverage", name, fn)
    if fit:
        _guarded(rows, "fit", "three-update IMG fit on random tensors", t_fit_loop)
    _guarded(rows, "dry_run", "four branch scenarios on synthetic draws", lambda: r_dry_runs(matrix))
    _guarded(rows, "dry_run", "stop and failure paths", lambda: r_failure_paths(matrix))
    return pd.DataFrame(rows)
