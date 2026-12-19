"""Hand-computed and brute-force fixtures of the Stage 3C replay r3 (CPU, seconds; run before any data is read).

Group ``prompt`` holds the nine cases of the replay verification prompt. Group ``property`` compares the exact
cell/bisection machinery with a brute-force replication of every multiplicity row (repeated, absent and single
families), the per-reference categories with the pooled fractions, and the matched-coverage sums with a direct count.
Group ``guard`` checks that the competing-assignment validity check detects an inconsistent assignment.

.. code-block:: python

    table = run_replay_fixtures()
    assert (table.status == "PASS").all()
"""

import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from dinoexplora_pilot.detection import ranked_matches
from dinoexplora_pilot.v3.metrics import PRIMARY_ESTIMAND, RankedLevels, reference_weights, strength_strata
from dinoexplora_pilot.v3.replay03c import (
    CATEGORIES,
    N_FAMILIES,
    Cells,
    categorize,
    frame_outcomes,
    gather,
    intersection_sums,
)

ALL = np.ones((1, N_FAMILIES))


def synthetic(frames: Sequence[Mapping[str, Any]], radius: float = 2.0) -> dict[str, Any]:
    """A synthetic partition: per frame ``family``, ``angle``, ``refs`` [(row, col, I)] and ``cands`` [(row, col,
    score)] in rank order. Matching uses the production ranked matcher; outcomes use :func:`frame_outcomes`.

    .. code-block:: python

        part = synthetic([{"family": 0, "angle": 1, "refs": [(10, 10, 1.0)], "cands": [(10, 10.5, 0.9)]}])
        part["cells"].evaluate(np.array([0.5]), ALL)["recall"]
    """
    ev = {k: [] for k in ("frame", "score", "ref", "dist", "rc")}
    rf = {k: [] for k in ("frame", "rc", "I")}
    s_near, found_rank, exceptions = [], [], 0
    n_ref = n_ev = 0
    for i, fr in enumerate(frames):
        refs = np.asarray(fr["refs"], np.float64).reshape(-1, 3)
        cands = np.asarray(fr["cands"], np.float64).reshape(-1, 3)
        local, dist = ranked_matches(cands[:, :2], refs[:, :2], radius)
        o = frame_outcomes(cands[:, :2], cands[:, 2], local, refs[:, :2], radius)
        exceptions += int(o["exceptions"])
        ev["frame"] += [i] * len(cands)
        ev["score"] += cands[:, 2].tolist()
        ev["ref"] += np.where(local >= 0, local + n_ref, -1).tolist()
        ev["dist"] += dist.tolist()
        ev["rc"] += cands[:, :2].tolist()
        rf["frame"] += [i] * len(refs)
        rf["rc"] += refs[:, :2].tolist()
        rf["I"] += refs[:, 2].tolist()
        s_near += o["s_near"].tolist()
        found_rank += np.where(o["found_rank"] >= 0, o["found_rank"] + n_ev, -1).tolist()
        n_ref += len(refs)
        n_ev += len(cands)
    ev = {k: np.asarray(v) for k, v in ev.items()}
    rf = {k: np.asarray(v) for k, v in rf.items()}
    family = np.array([fr["family"] for fr in frames], np.int64)
    angle = np.array([fr["angle"] for fr in frames], np.int64)
    ref_frame = rf["frame"].astype(np.int64)
    strength = rf["I"].astype(np.float64)
    strata = strength_strata(strength, ref_frame, 10, (0.0, 0.01, 0.03, 0.1, 0.3, 1.0), 0.10, 0.75) \
        if len(strength) else None
    weights = reference_weights(strength, ref_frame, family, N_FAMILIES, PRIMARY_ESTIMAND)
    found_rank = np.asarray(found_rank, np.int64)
    score = ev["score"].astype(np.float64)
    s_found = np.where(found_rank >= 0, score[np.maximum(found_rank, 0)] if len(score) else 0.0, np.nan)
    weak = strata.weakest if strata is not None else np.zeros(0, bool)
    strong = strata.strongest if strata is not None else np.zeros(0, bool)
    refs = {"frame": ref_frame, "weight": weights.weight, "weak": weak, "strong": strong, "s_found": s_found,
            "s_near": np.asarray(s_near, np.float64)}
    events = {"frame": ev["frame"].astype(np.int64), "score": score, "ref": ev["ref"].astype(np.int64),
              "dist": ev["dist"].astype(np.float64)}
    return {"events": events, "refs": refs, "family": family, "angle": angle, "weights": weights,
            "cells": Cells.build(events, refs, family, angle), "exceptions": exceptions}


def brute_cap(part: Mapping[str, Any], m: np.ndarray, budget: float) -> dict[str, float]:
    """Brute-force cap on an explicitly replicated event list (each family copied ``m_f`` times).

    Only scores of present families exist here, so the prefix (cutoff, rates, counts) is compared, not the group
    threshold, which may be an absent family's score in :meth:`Cells.cap`.

    .. code-block:: python

        brute_cap(part, np.ones(7), 650.0)["cutoff"]
    """
    ev, fam = part["events"], part["family"]
    copies = np.asarray(m, np.int64)
    rep = np.concatenate([np.repeat(np.flatnonzero(fam[ev["frame"]] == f), copies[f]) for f in range(N_FAMILIES)]
                         + [np.empty(0, np.int64)]).astype(np.int64)
    score, fp = ev["score"][rep], ev["ref"][rep] < 0
    frames = float(sum(copies[f] * np.sum(fam == f) for f in range(N_FAMILIES)))
    allowed = budget * frames
    levels = np.unique(score)[::-1]
    best, nxt = -1, math.nan
    for k, u in enumerate(levels):
        if np.sum(fp & (score >= u)) <= allowed:
            best = k
        else:
            nxt = float(np.sum(fp & (score >= u))) / frames
            break
    thr = levels[best] if best >= 0 else math.inf
    kept = score >= thr
    return {"cutoff": float(score[kept].min()) if kept.any() else math.inf,
            "fp_per_frame": float(np.sum(fp & kept)) / frames, "next_fp_per_frame": nxt,
            "exhausted": float(best == len(levels) - 1), "retained": float(kept.sum()),
            "tp": float(np.sum(~fp & kept)), "frames": frames}


def random_partition(rng: np.random.Generator, n_frames: int = 28) -> dict[str, Any]:
    """Random frames over 7 families and 3 angles with crowded references and heavily tied scores.

    .. code-block:: python

        part = random_partition(np.random.default_rng(0))
    """
    frames = []
    for i in range(n_frames):
        n_ref, n_cand = int(rng.integers(0, 9)), int(rng.integers(0, 14))
        refs = [(float(rng.uniform(0, 12)), float(rng.uniform(0, 12)), float(rng.choice([0.0, 0.5, 1.0, 2.0, 5.0])))
                for _ in range(n_ref)]
        scores = np.sort(rng.choice([0.2, 0.4, 0.5, 0.6, 0.8, 0.9, 1.0], n_cand))[::-1]
        cands = [(float(rng.uniform(0, 12)), float(rng.uniform(0, 12)), float(s)) for s in scores]
        frames.append({"family": i % N_FAMILIES, "angle": (1, 2, 4)[int(rng.integers(0, 3))], "refs": refs,
                       "cands": cands})
    return synthetic(frames)


def _case(rows: list[dict[str, str]], group: str, case: str, ok: bool, expected: str, observed: str) -> None:
    rows.append({"group": group, "case": case, "status": "PASS" if ok else "FAIL", "expected": expected,
                 "observed": observed})


def _guarded(rows: list[dict[str, str]], group: str, case: str, fn: Callable[[], tuple[bool, str, str]]) -> None:
    try:
        ok, expected, observed = fn()
    except Exception as error:  # noqa: BLE001 - a crashing fixture is a failed fixture
        ok, expected, observed = False, "no exception", f"{type(error).__name__}: {error}"
    _case(rows, group, case, ok, expected, observed)


# ---------------------------------------------------------------------------------------------------------------------
# The nine verification-prompt cases
# ---------------------------------------------------------------------------------------------------------------------


def f1_tie() -> tuple[bool, str, str]:
    """0.9 TP, 0.8 FP, 0.7 FP, 0.7 TP at 1 FP/frame: keep the first two; the tied pair is never split."""
    part = synthetic([{"family": 0, "angle": 1, "refs": [(10, 10, 2.0), (30, 30, 1.0)],
                       "cands": [(10, 10.5, 0.9), (50, 50, 0.8), (60, 60, 0.7), (30, 30.5, 0.7)]}])
    cap = part["cells"].cap(ALL, [1.0])
    m = part["cells"].evaluate(cap["threshold"][:, 0], ALL)
    got = (m["retained"][0], m["tp"][0], cap["fp_per_frame"][0, 0], cap["next_fp_per_frame"][0, 0],
           cap["cutoff"][0, 0])
    return got == (2.0, 1.0, 1.0, 2.0, np.float64(0.8)), "retained 2, TP 1, 1.0 FP/frame, next 2.0, cutoff 0.8", \
        f"{got}"


def f2_empty_prefix() -> tuple[bool, str, str]:
    """Two FPs tied at the top with a cap of 1: empty prefix, recall 0, precision undefined."""
    part = synthetic([{"family": 0, "angle": 1, "refs": [(10, 10, 1.0)],
                       "cands": [(50, 50, 0.9), (60, 60, 0.9), (10, 10.2, 0.5)]}])
    cap = part["cells"].cap(ALL, [1.0])
    m = part["cells"].evaluate(cap["threshold"][:, 0], ALL)
    ok = m["retained"][0] == 0 and m["recall"][0] == 0 and np.isnan(m["precision"][0]) and \
        math.isinf(cap["cutoff"][0, 0]) and cap["fp_per_frame"][0, 0] == 0
    return bool(ok), "0 retained, recall 0, precision NaN, cutoff +inf", \
        f"retained {m['retained'][0]}, recall {m['recall'][0]}, precision {m['precision'][0]}, cutoff {cap['cutoff'][0, 0]}"


def f3_equidistant() -> tuple[bool, str, str]:
    """One candidate equidistant from two references: the earlier A7 ordinal; one candidate recovers one."""
    local, _ = ranked_matches([(0.0, 1.0)], [(0.0, 0.0), (0.0, 2.0)], 2.0)
    part = synthetic([{"family": 0, "angle": 1, "refs": [(0, 0, 1.0), (0, 2, 1.0)], "cands": [(0, 1, 0.9)]}])
    m = part["cells"].evaluate(np.array([0.5]), ALL)
    cat = categorize(part["refs"]["s_found"], part["refs"]["s_near"], 0.5)
    ok = local.tolist() == [0] and m["recall"][0] == 0.5 and cat.tolist() == ["found", "competing"]
    return ok, "match ordinal 0; recall 0.5; categories found, competing", (f"{local.tolist()}, {m['recall'][0]}, "
        f"{cat.tolist()}")


def f4_competing_weak() -> tuple[bool, str, str]:
    """A retained candidate taken by a strong reference with a weak neighbour within 2 px: competing assignment,
    even with another candidate below the cutoff; matching the weak labels alone would wrongly find it."""
    refs = [(10, 10, 10.0), (40, 40, 5.0), (60, 60, 3.0), (10, 11.5, 0.1)]
    cands = [(10, 10.5, 0.9), (10, 12.5, 0.3)]
    part = synthetic([{"family": 0, "angle": 1, "refs": refs, "cands": cands}])
    weak = part["refs"]["weak"]
    cat = categorize(part["refs"]["s_found"], part["refs"]["s_near"], 0.5)[weak]
    m = part["cells"].evaluate(np.array([0.5]), ALL)
    filtered, _ = ranked_matches([c[:2] for c in cands], [refs[3][:2]], 2.0)
    ok = weak.tolist() == [False, False, False, True] and cat.tolist() == ["competing"] and \
        m["cat_weak_competing"][0] == 1.0 and filtered[0] == 0 and part["exceptions"] == 0
    return ok, "weak = last ref; category competing (fraction 1); weak-only matching would claim it", \
        f"weak {weak.tolist()}, {cat.tolist()}, fraction {m['cat_weak_competing'][0]}, weak-only match {filtered.tolist()}"


def f5_inclusive_edge() -> tuple[bool, str, str]:
    """A candidate exactly 2 px away is inside; one just beyond is outside (generation failure)."""
    beyond = math.nextafter(12.0, math.inf)
    part = synthetic([{"family": 0, "angle": 1, "refs": [(10, 10, 1.0)], "cands": [(10, 12.0, 0.9)]},
                      {"family": 1, "angle": 2, "refs": [(10, 10, 1.0)], "cands": [(10, beyond, 0.9)]}])
    cat = categorize(part["refs"]["s_found"], part["refs"]["s_near"], 0.5)
    ok = part["events"]["ref"].tolist() == [0, -1] and cat.tolist() == ["found", "generation"]
    return ok, "refs [0, -1]; categories found, generation", f"{part['events']['ref'].tolist()}, {cat.tolist()}"


def f6_row_zero_sentinel() -> tuple[bool, str, str]:
    """Global row 0 stays valid; the FP sentinel -1 never indexes the last reference."""
    part = synthetic([{"family": 0, "angle": 1, "refs": [(5, 5, 1.0)], "cands": [(5, 5.1, 0.9), (20, 20, 0.8)]},
                      {"family": 0, "angle": 1, "refs": [(5, 5, 2.0)], "cands": [(30, 30, 0.7)]}])
    w = part["refs"]["weight"]
    gain = gather(w, part["events"]["ref"])
    m = part["cells"].evaluate(np.array([-np.inf]), ALL)
    ok = part["events"]["ref"].tolist() == [0, -1, -1] and gain.tolist() == [w[0], 0.0, 0.0] and \
        math.isclose(m["wrecall"][0], w[0] / w.sum(), rel_tol=0, abs_tol=1e-15) and w[-1] > 0
    return ok, "refs [0, -1, -1]; gains [w0, 0, 0]; weighted recall w0 / total", \
        f"{part['events']['ref'].tolist()}, {gain.tolist()}, {m['wrecall'][0]:.6f}"


def f7_replicated_frames() -> tuple[bool, str, str]:
    """Family 0 twice, family 1 absent, family 2 once with an empty frame: N = 4 frames; the absent family's
    score sets the last group but never the reported cutoff."""
    part = synthetic([
        {"family": 0, "angle": 1, "refs": [(10, 10, 1.0)], "cands": [(10, 10.3, 0.9), (40, 40, 0.8)]},
        {"family": 1, "angle": 1, "refs": [(10, 10, 1.0)], "cands": [(50, 50, 0.75)]},
        {"family": 2, "angle": 2, "refs": [(10, 10, 1.0)], "cands": []},
        {"family": 2, "angle": 4, "refs": [(20, 20, 1.0)], "cands": [(45, 45, 0.7), (20, 20.4, 0.6)]}])
    m = np.array([[2, 0, 1, 0, 0, 0, 0]], np.float64)
    cap = part["cells"].cap(m, [0.5])
    ev = part["cells"].evaluate(cap["threshold"][:, 0], m)
    brute = brute_cap(part, m[0], 0.5)
    got = (ev["frames"][0], cap["threshold"][0, 0], cap["cutoff"][0, 0], cap["fp_per_frame"][0, 0],
           cap["next_fp_per_frame"][0, 0], ev["recall"][0])
    want = (4.0, 0.75, 0.8, 0.5, 0.75, 0.5)
    ok = got == want and brute["cutoff"] == 0.8 and brute["fp_per_frame"] == 0.5
    return ok, f"frames, threshold, cutoff, rate, next, recall = {want} (= brute force)", f"{got}; brute {brute}"


def f8_monotone_transform() -> tuple[bool, str, str]:
    """Halving every score keeps ranks and ties: caps and ranked IR-AP unchanged; the 0.5 cutoff changes."""
    rng = np.random.default_rng(7)
    part = random_partition(rng)
    ev, rf = part["events"], part["refs"]
    # The same partition with halved scores (coordinates and match flags are unchanged).
    half = {**ev, "score": ev["score"] / 2}
    c1, c2 = part["cells"], Cells.build(half, rf, part["family"], part["angle"])
    budgets = [0.0, 0.5, 1.0, 3.0]
    a, b = c1.cap(ALL, budgets), c2.cap(ALL, budgets)
    same = all(np.array_equal(c1.evaluate(a["threshold"][:, j], ALL)[k], c2.evaluate(b["threshold"][:, j], ALL)[k],
                              equal_nan=True) for j in range(len(budgets)) for k in ("retained", "tp", "recall_weak"))
    tp = ev["ref"] >= 0
    gains = {"fb": gather(rf["weight"], ev["ref"])}
    fam = part["family"][ev["frame"]]
    totals = {"fb": part["weights"].family_total}
    ir1 = RankedLevels(ev["score"], tp, fam, N_FAMILIES, gains, totals).evaluate(ALL)["irap__fb"][0]
    ir2 = RankedLevels(half["score"], tp, fam, N_FAMILIES, gains, totals).evaluate(ALL)["irap__fb"][0]
    r1 = c1.evaluate(np.array([0.5]), ALL)["recall"][0]
    r2 = c2.evaluate(np.array([0.5]), ALL)["recall"][0]
    ok = same and ir1 == ir2 and r1 != r2
    return ok, "caps equal; IR-AP equal; recall at 0.5 differs", (f"caps {same}; IR-AP {ir1:.6f}/{ir2:.6f}; "
        f"recall@0.5 {r1:.4f}/{r2:.4f}")


def f9_undefined() -> tuple[bool, str, str]:
    """No weak references and zero total strength: weak recall and weighted recall undefined, frame ineligible."""
    part = synthetic([{"family": 0, "angle": 1, "refs": [(10, 10, 0.0)], "cands": [(10, 10.2, 0.9)]}])
    m = part["cells"].evaluate(np.array([0.5, -np.inf]), np.ones((2, N_FAMILIES)))
    w = part["weights"]
    ok = not part["refs"]["weak"].any() and bool(np.all(np.isnan(m["recall_weak"]))) and \
        bool(np.all(np.isnan(m["wrecall"]))) and bool(np.all(np.isnan(m["cat_weak_found"]))) and \
        not w.frame_eligible.any() and m["recall"].tolist() == [1.0, 1.0] and m["identity_gap"][0] == 0
    return ok, "weak recall NaN, weighted recall NaN, frame ineligible, recall 1", \
        f"weak {m['recall_weak'].tolist()}, weighted {m['wrecall'].tolist()}, eligible {w.frame_eligible.tolist()}"


# ---------------------------------------------------------------------------------------------------------------------
# Property and guard cases
# ---------------------------------------------------------------------------------------------------------------------


def p_cap_brute_force() -> tuple[bool, str, str]:
    """Bisection = brute-force replication for random partitions, budgets and multiplicity rows (point, repeated,
    absent and single-family rows)."""
    rng = np.random.default_rng(20261218)
    checked, bad = 0, []
    for trial in range(25):
        part = random_partition(rng)
        rows = [np.ones(N_FAMILIES), *np.eye(N_FAMILIES)]
        rows += [rng.multinomial(N_FAMILIES, np.ones(N_FAMILIES) / N_FAMILIES).astype(np.float64) for _ in range(6)]
        m = np.vstack(rows)
        budgets = [0.0, 0.25, 0.5, 1.0, 2.0, 50.0]
        cap = part["cells"].cap(m, budgets)
        for i in range(len(m)):
            ev = part["cells"].evaluate(cap["threshold"][i], np.repeat(m[i:i + 1], len(budgets), axis=0))
            for j, b in enumerate(budgets):
                want = brute_cap(part, m[i], b)
                got = {"cutoff": cap["cutoff"][i, j],
                       "fp_per_frame": cap["fp_per_frame"][i, j], "next_fp_per_frame": cap["next_fp_per_frame"][i, j],
                       "exhausted": cap["exhausted"][i, j], "retained": ev["retained"][j], "tp": ev["tp"][j],
                       "frames": ev["frames"][j]}
                diff = [k for k in want if not (want[k] == got[k] or (math.isnan(want[k]) and math.isnan(got[k]))
                                                or abs(want[k] - got[k]) <= 1e-12)]
                checked += 1
                if diff:
                    bad.append(f"trial {trial} row {i} B {b}: {diff}")
    return not bad, "every cell equal to the brute force", f"{checked} cells; mismatches {bad[:3] or 'none'}"


def p_categories() -> tuple[bool, str, str]:
    """Per-reference categories summed over the frame = pooled fractions; found = recall; fractions sum to 1."""
    rng = np.random.default_rng(11)
    bad, checked = [], 0
    for _ in range(10):
        part = random_partition(rng)
        rf = part["refs"]
        for thr in (0.95, 0.7, 0.5, 0.3, -np.inf):
            m = part["cells"].evaluate(np.array([thr]), ALL)
            cat = categorize(rf["s_found"], rf["s_near"], thr)
            for s, member in (("all", np.ones(len(cat), bool)), ("weak", rf["weak"]), ("strong", rf["strong"])):
                n = member.sum()
                for c in CATEGORIES:
                    want = (np.sum(cat[member] == c) / n) if n else np.nan
                    got = m[f"cat_{s}_{c}"][0]
                    checked += 1
                    if not (want == got or (np.isnan(want) and np.isnan(got)) or abs(want - got) <= 1e-12):
                        bad.append(f"{s}/{c} at {thr}: {want} vs {got}")
            if m["identity_gap"][0] > 1e-12 or part["exceptions"]:
                bad.append(f"identity {m['identity_gap'][0]}, exceptions {part['exceptions']}")
    return not bad, "pooled fractions = per-reference categories; identities hold; no exception", \
        f"{checked} fractions; mismatches {bad[:3] or 'none'}"


def p_intersection() -> tuple[bool, str, str]:
    """Matched-coverage sums = a direct count over the replicated references, for random thresholds per draw."""
    rng = np.random.default_rng(5)
    n = 300
    fam = rng.integers(0, N_FAMILIES, n)
    sa = np.where(rng.random(n) < 0.8, rng.choice([0.3, 0.5, 0.7, 0.9], n), np.nan)
    sb = np.where(rng.random(n) < 0.8, rng.choice([0.3, 0.5, 0.7, 0.9], n), np.nan)
    da, db = rng.random(n), rng.random(n)
    m = np.vstack([np.ones(N_FAMILIES), *np.eye(N_FAMILIES),
                   *[rng.multinomial(N_FAMILIES, np.ones(N_FAMILIES) / N_FAMILIES) for _ in range(20)]])
    ta = rng.choice([0.3, 0.5, 0.7, 0.9, np.inf, -np.inf], len(m))
    tb = rng.choice([0.3, 0.5, 0.7, 0.9, np.inf, -np.inf], len(m))
    out = intersection_sums(sa, sb, {"n": np.ones(n), "da": da, "db": db}, fam, m, ta, tb)
    bad = 0
    for d in range(len(m)):
        both = (sa >= ta[d]) & (sb >= tb[d])
        w = m[d][fam] * both
        bad += int(not (math.isclose(out["n"][d], w.sum(), abs_tol=1e-9)
                        and math.isclose(out["da"][d], (w * da).sum(), abs_tol=1e-9)
                        and math.isclose(out["db"][d], (w * db).sum(), abs_tol=1e-9)))
    return bad == 0, "every draw equal to the direct count", f"{len(m)} draws; {bad} mismatches"


def g_exception_detected() -> tuple[bool, str, str]:
    """An inconsistent assignment (a nearby candidate left unassigned while the reference is free) is counted."""
    good = frame_outcomes(np.array([[0.0, 0.5]]), np.array([0.9]), np.array([0]), np.array([[0.0, 0.0]]), 2.0)
    bad = frame_outcomes(np.array([[0.0, 0.5]]), np.array([0.9]), np.array([-1]), np.array([[0.0, 0.0]]), 2.0)
    return good["exceptions"] == 0 and bad["exceptions"] == 1, "0 exceptions when consistent, 1 when not", \
        f"{good['exceptions']}, {bad['exceptions']}"


def run_replay_fixtures() -> pd.DataFrame:
    """Every replay fixture as a table (``group``, ``case``, ``status``, ``expected``, ``observed``).

    .. code-block:: python

        run_replay_fixtures().status.eq("PASS").all()
    """
    rows: list[dict[str, str]] = []
    for name, fn in (("tie cannot be split", f1_tie), ("FP-only top group: empty prefix", f2_empty_prefix),
                     ("equidistant references: A7 ordinal", f3_equidistant),
                     ("competing assignment with a weak neighbour", f4_competing_weak),
                     ("inclusive 2 px edge", f5_inclusive_edge), ("global row 0 and the -1 sentinel",
                                                                  f6_row_zero_sentinel),
                     ("repeated/absent family, empty frame", f7_replicated_frames),
                     ("order-preserving score transform", f8_monotone_transform),
                     ("no weak references, zero strength", f9_undefined)):
        _guarded(rows, "prompt", name, fn)
    for name, fn in (("bisection = brute force (point, repeated, absent, single-family rows)", p_cap_brute_force),
                     ("categories = pooled fractions; identities", p_categories),
                     ("matched-coverage sums = direct count", p_intersection)):
        _guarded(rows, "property", name, fn)
    _guarded(rows, "guard", "competing-assignment check detects an inconsistent assignment", g_exception_detected)
    return pd.DataFrame(rows)
