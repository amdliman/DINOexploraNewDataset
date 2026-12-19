"""Independent checker for the V3 Stage 3C replay r3 (run as ``python -I``; never imports ``dinoexplora_pilot``).

It reads only the saved replay job, design freeze r3, the verified 1A/3A/3B/3C snapshots it pins, the family resamples
and the executed notebook. Matchers, strata, strength weights, AP/IR-AP and intervals are the Stage 1A checker's
(``v3_check_stage01.py`` beside this file, loaded by path). The common-FP caps, reference categories, rate matching,
readings and the recommendation rule are reimplemented here from freeze r3 with a different algorithm from production:
production bisects per family x angle cell; this checker builds dense per-family cumulative tables over every exact
score level and searches each draw's pooled FP curve directly. It:

1. checks the job status, the 8 production checks and 13 fixtures, the plan fingerprint of every receipt and each
   receipt's file digests, freeze r3 (SHA256SUMS and files) and the frozen matrix shape;
2. re-hashes every consumed file against the snapshot manifests (parsed here) and ``inputs.json``; the family
   resamples (shape, point row, row sums, the 1A provenance pin);
3. per partition (all 44): strata from the 1A strengths, the event/candidate join, an own greedy rematch and the
   operating cardinality on the first frame of every angle, every reference's found score and nearby score from dense
   distances, every rule (B25, B50, B100, B650, B850, R050, END) at all 2,008 rows (threshold, FP/frame, next group,
   exhaustion, cutoff, recall, intensity-weighted, strongest and weakest recall, precision, MAE and the four
   categories in three strata) against ``rules.npz``, AP and IR-AP at sampled rows against the saved draws, and on one
   partition an explicit-replication audit of the point row, a row with an omitted and a repeated family, and a
   single-family row;
4. the frozen contrasts (A1, A2, A3, B1, B2, B3 at the frozen rules), rate matching, the Panel A and Panel B readings,
   the recommendation (freeze Section 5.3), point-row transitions and matched-coverage localization, all rebuilt from
   the dense values and the verified reference outcomes;
5. the registered 3B and 3C decision inputs from the saved operating matches (weakest-quarter and intensity-weighted
   recall at all rows; IR-AP and AP seed points), and ``decision_parity.csv``;
6. the executed notebook (Section 6D, the four replay figures), the report and the PENDING decision.

Writes ``<job>/independent_check/{checks.csv,summary.json}``; exit status 0 only if every check passed.

.. code-block:: python

    # python -I verification/v3_check_stage03c_replay.py /abs/reports/v3/stage_03c_replay/job_123 --notebook x.ipynb
"""

import argparse
import importlib.util
import json
import math
import multiprocessing
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd


def _sibling(name: str) -> ModuleType:
    """A checker module next to this file, loaded by path (its independent implementations)."""
    path = Path(__file__).resolve().with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


c1 = _sibling("v3_check_stage01")
WEIGHTS = c1.WEIGHTS
CONDITIONS = tuple(WEIGHTS)
COMPOSITE = "physical_mean"
N_DRAWS, N_FAMILIES, TOL = 2000, 7, 1e-9
RULES = ("B25", "B50", "B100", "B650", "B850", "R050", "END")
CATEGORIES = ("found", "generation", "ranking", "competing")
STRATA = ("all", "weak", "strong")
METRICS = ("fp_per_frame", "precision", "recall", "wrecall", "recall_weak", "recall_strong",
           *(f"cat_{s}_{c}" for s in STRATA for c in CATEGORIES))
CAP_KEYS = ("threshold", "next_fp_per_frame", "exhausted", "cutoff")
N_CHECKS, N_FIXTURES = 8, 13
FIXTURE_GROUPS = {"prompt", "property", "guard"}
FILES = ("candidates", "events", "matches", "metrics", "draws")
PRIMARY = "irap_px2__frame_balanced__linear"
FIGURES = ("3cr_curves", "3cr_contrasts", "3cr_categories", "3cr_families")


def manifest(folder: Path) -> dict[str, str]:
    """``SHA256SUMS`` of a sealed folder as ``{relative path: digest}`` (``<64 hex>  <path>`` per line)."""
    out = {}
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        if line.strip():
            out[line[66:].removeprefix("./")] = line[:64]
    return out


def nan_max_diff(a: np.ndarray, b: np.ndarray) -> float:
    """Largest absolute difference; equal NaN or equal infinities count as 0; a NaN against a number counts as inf."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a.shape != b.shape:
        return math.inf
    same = (a == b) | (np.isnan(a) & np.isnan(b))
    d = np.where(same, 0.0, np.abs(a - b))
    return float(np.nanmax(np.where(np.isnan(d), np.inf, d), initial=0.0))


def frac(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """Ratio with NaN where the denominator is not positive."""
    num, den = np.asarray(num, np.float64), np.asarray(den, np.float64)
    return np.divide(num, den, out=np.full(np.broadcast(num, den).shape, np.nan), where=den > 0)


# ---------------------------------------------------------------------------------------------------------------------
# One partition: dense per-level reconstruction
# ---------------------------------------------------------------------------------------------------------------------


def _counts_at_least(values: np.ndarray, family: np.ndarray, thr: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Per draw: sum over families of ``m_f`` x #(defined values of family f >= thr_d)."""
    out = np.zeros(len(thr))
    for f in range(N_FAMILIES):
        v = np.sort(values[(family == f) & ~np.isnan(values)])
        out += m[:, f] * (len(v) - np.searchsorted(v, thr, side="left"))
    return out


def dense_partition(task: Mapping[str, Any]) -> dict[str, Any]:
    """Every check of one partition from its saved inputs, compared with the replay outputs of that partition."""
    t0 = time.time()
    m = np.asarray(task["multiplicity"], np.float64)
    budgets = np.asarray(task["budgets"], np.float64)
    out: dict[str, Any] = {"key": (task["unit"], task["condition"]), "ok": {}, "diff": {}}
    frames = pd.read_parquet(task["frames"], columns=["family_index", "nominal_alpha_mrad"])
    refs = pd.read_parquet(task["references"], columns=["frame_index", "ordinal", "row", "col", "I_ref",
                                                        "weakest_group", "strongest_group"])
    cand = pd.read_parquet(task["candidates"], columns=["frame_index", "rank", "score", "row", "col"])
    ev = pd.read_parquet(task["events"], columns=["frame_index", "rank", "ref_px2", "dist_px2"])
    cand = cand.sort_values(["frame_index", "rank"], kind="stable").reset_index(drop=True)
    ev = ev.sort_values(["frame_index", "rank"], kind="stable").reset_index(drop=True)
    frame_family = frames.family_index.to_numpy(np.int64)
    angle = frames.nominal_alpha_mrad.to_numpy(np.int64)
    n_frames = len(frames)
    ref_frame = refs.frame_index.to_numpy(np.int64)
    ordinal = refs.ordinal.to_numpy(np.int64)
    strength = refs.I_ref.to_numpy(np.float64)
    ref_rc = refs[["row", "col"]].to_numpy(np.float64)
    n_ref = len(refs)
    ref_family = frame_family[ref_frame]

    # Strata and strength weights from the 1A strengths (Stage 1A checker definitions).
    rank, n = c1.within_frame_rank(strength, ref_frame, ordinal)
    pct = (rank + 0.5) / n
    weak, strong = pct > 0.75, pct <= 0.10
    out["ok"]["strata_equal_1a"] = bool(np.array_equal(weak, refs.weakest_group.to_numpy(bool))
                                        and np.array_equal(strong, refs.strongest_group.to_numpy(bool)))
    w, fam_total = c1.strength_weights(strength, ref_frame, frame_family, N_FAMILIES, True)

    frame = cand.frame_index.to_numpy(np.int64)
    score = cand.score.to_numpy(np.float32).astype(np.float64)
    rc = cand[["row", "col"]].to_numpy(np.float32).astype(np.float64)
    ref = ev.ref_px2.to_numpy(np.int64)
    out["ok"]["join"] = bool(len(cand) == len(ev) and np.array_equal(frame, ev.frame_index.to_numpy(np.int64))
                             and np.array_equal(cand["rank"].to_numpy(), ev["rank"].to_numpy()))
    tp = ref >= 0
    out["ok"]["references_unique"] = bool(len(np.unique(ref[tp])) == int(tp.sum()))
    fam = frame_family[frame]
    safe = np.where(tp, ref, 0)
    s_found = np.full(n_ref, np.nan)
    s_found[ref[tp]] = score[tp]
    d_found = np.full(n_ref, np.nan)
    d_found[ref[tp]] = ev.dist_px2.to_numpy(np.float32).astype(np.float64)[tp]

    # Nearby scores from dense per-frame distances (inclusive 2 px), and the greedy/operating sample.
    ev_start = np.r_[0, np.cumsum(np.bincount(frame, minlength=n_frames))]
    ref_start = np.r_[0, np.cumsum(np.bincount(ref_frame, minlength=n_frames))]
    s_near = np.full(n_ref, np.nan)
    n_near = np.zeros(n_ref, np.int64)
    sample = [int(np.flatnonzero(angle == a)[0]) for a in sorted(set(angle.tolist()))]
    matches = pd.read_parquet(task["matches"])
    op = matches[matches.protocol.astype(str) == "op_px2"]
    greedy_ok, op_ok = True, True
    for f in range(n_frames):
        e, r = slice(ev_start[f], ev_start[f + 1]), slice(ref_start[f], ref_start[f + 1])
        if ev_start[f + 1] == ev_start[f] or ref_start[f + 1] == ref_start[f]:
            continue
        d = np.hypot(rc[e, None, 0] - ref_rc[None, r, 0], rc[e, None, 1] - ref_rc[None, r, 1])
        near = d <= 2.0
        n_near[r] = near.sum(0)
        best = np.where(near, score[e, None], -np.inf).max(0)
        s_near[r] = np.where(n_near[r] > 0, best, np.nan)
        if f in sample:
            local = np.where(ref[e] >= 0, ref[e] - ref_start[f], -1)
            greedy_ok &= bool(np.array_equal(c1.greedy_ranked(rc[e], ref_rc[r], 2.0), local))
            n_primary = int(np.count_nonzero(score[e] >= 0.5))
            k, _, _ = c1.dense_assignment(rc[e][:n_primary], ref_rc[r], 2.0)
            op_ok &= k == int((op.frame_index.to_numpy() == f).sum())
    out["ok"]["greedy_rematch_sample"] = greedy_ok
    out["ok"]["operating_cardinality_sample"] = op_ok
    ro = pd.read_parquet(task["reference_outcomes"])
    out["ok"]["reference_outcomes_equal_own"] = bool(
        len(ro) == n_ref and np.array_equal(ro.weak.to_numpy(bool), weak) and np.array_equal(ro.strong.to_numpy(bool),
                                                                                             strong)
        and nan_max_diff(ro.s_found.to_numpy(np.float64), s_found.astype(np.float32)) == 0
        and nan_max_diff(ro.s_near.to_numpy(np.float64), s_near.astype(np.float32)) == 0
        and np.array_equal(ro.n_near.to_numpy(np.int64), n_near))
    out["diff"]["d_found"] = nan_max_diff(ro.d_found.to_numpy(np.float64), d_found)
    out["diff"]["weight"] = nan_max_diff(ro.weight.to_numpy(np.float64), w)

    # Dense per-family cumulative tables over every exact score level (descending).
    neg_u, level = np.unique(-score, return_inverse=True)
    u = -neg_u
    n_levels = len(u)

    def cum(values: np.ndarray) -> np.ndarray:
        table = np.bincount(level * N_FAMILIES + fam, weights=np.asarray(values, np.float64),
                            minlength=n_levels * N_FAMILIES).reshape(n_levels, N_FAMILIES)
        return np.cumsum(table, axis=0)

    c_ev, c_tp = cum(np.ones(len(score))), cum(tp)
    c_fp = c_ev - c_tp
    c_weak, c_strong = cum(tp & weak[safe]), cum(tp & strong[safe])
    c_gain = cum(np.where(tp, w[safe], 0.0))
    c_sd = cum(np.where(tp, d_found[safe], 0.0))
    frames_f = np.bincount(frame_family, minlength=N_FAMILIES).astype(np.float64)
    n_frames_d = m @ frames_f
    idx: dict[str, np.ndarray] = {}
    caps = np.empty((len(m), len(budgets)), np.int64)
    for start in range(0, len(m), 32):
        mc = m[start:start + 32]
        fp = c_fp @ mc.T
        for j in range(len(mc)):
            # Last whole score group whose pooled FP count is within B x (every replicated frame); -1 = empty.
            caps[start + j] = np.searchsorted(fp[:, j], budgets * n_frames_d[start + j], side="right") - 1
    for k, b in enumerate(task["budgets"]):
        idx[f"B{b:g}"] = caps[:, k]
    idx["R050"] = np.full(len(m), np.searchsorted(-u, -0.5, side="right") - 1)
    idx["END"] = np.full(len(m), n_levels - 1)

    def at(table: np.ndarray, i: np.ndarray) -> np.ndarray:
        rows = np.where((i >= 0)[:, None], table[np.clip(i, 0, n_levels - 1)], 0.0)
        return np.sum(rows * m, axis=1)

    levels_by_family = [np.unique(level[fam == f]) for f in range(N_FAMILIES)]
    rules = np.load(task["rules"])
    saved = {k: rules[k] for k in rules.files}
    rows: dict[str, np.ndarray] = {}
    for r, i in idx.items():
        thr = np.where(i >= 0, u[np.clip(i, 0, n_levels - 1)], np.inf)
        if r == "R050":
            thr = np.full(len(m), 0.5)
        elif r == "END":
            thr = np.full(len(m), -np.inf)
        retained, tps = at(c_ev, i), at(c_tp, i)
        vals = {"fp_per_frame": frac(retained - tps, n_frames_d), "precision": frac(tps, retained),
                "recall": frac(tps, m @ np.bincount(ref_family, minlength=N_FAMILIES)),
                "wrecall": frac(at(c_gain, i), m @ fam_total),
                "recall_weak": frac(at(c_weak, i), m @ np.bincount(ref_family[weak], minlength=N_FAMILIES)),
                "recall_strong": frac(at(c_strong, i), m @ np.bincount(ref_family[strong], minlength=N_FAMILIES)),
                "mae": frac(at(c_sd, i), tps)}
        for s, member in (("all", np.ones(n_ref, bool)), ("weak", weak), ("strong", strong)):
            nm = m @ np.bincount(ref_family[member], minlength=N_FAMILIES)
            found = _counts_at_least(s_found[member], ref_family[member], thr, m)
            near = _counts_at_least(s_near[member], ref_family[member], thr, m)
            nonear = m @ np.bincount(ref_family[member & np.isnan(s_near)], minlength=N_FAMILIES)
            vals |= {f"cat_{s}_found": frac(found, nm), f"cat_{s}_generation": frac(nonear, nm),
                     f"cat_{s}_ranking": frac(nm - nonear - near, nm), f"cat_{s}_competing": frac(near - found, nm)}
        if r.startswith("B"):
            exhausted = i == n_levels - 1
            nxt = np.where(exhausted, np.nan, at(c_fp, np.minimum(i + 1, n_levels - 1)) / n_frames_d)
            low = np.full(len(m), -1, np.int64)
            for f in range(N_FAMILIES):
                lv = levels_by_family[f]
                pos = np.searchsorted(lv, i, side="right") - 1
                last = np.where((pos >= 0) & (m[:, f] > 0), lv[np.clip(pos, 0, max(len(lv) - 1, 0))] if len(lv)
                                else -1, -1)
                low = np.maximum(low, last)
            vals |= {"threshold": thr, "exhausted": exhausted.astype(np.float64), "next_fp_per_frame": nxt,
                     "cutoff": np.where(low >= 0, u[np.clip(low, 0, n_levels - 1)], np.inf)}
        for k, v in vals.items():
            rows[f"{r}|{k}"] = v
            tol_key = "mae" if k == "mae" else ("cap" if k in CAP_KEYS else "metric")
            out["diff"][f"{tol_key}:{r}|{k}"] = nan_max_diff(v, saved[f"{r}|all|{k}"])
    out["rows"] = rows
    out["thr_point"] = {r: float(saved[f"{r}|all|threshold"][0]) for r in RULES}

    # AP and IR-AP at sampled rows from the saved events (Stage 1A checker algorithm) against the saved draws.
    with np.load(task["draws"]) as z:
        draws = {k: z[k] for k in z.files}
    sampled = np.asarray(c1.SAMPLED_DRAWS)
    res = c1.ranked_ap_and_irap(score, tp, fam, {"fb": np.where(tp, w[safe], 0.0)}, {"fb": fam_total},
                                np.bincount(ref_family, minlength=N_FAMILIES).astype(np.float64), m[sampled],
                                N_FAMILIES)
    out["diff"]["metric:ap_sampled"] = nan_max_diff(res["ap"], draws["ap_px2"][sampled])
    out["diff"]["metric:irap_sampled"] = nan_max_diff(res["fb"], draws[PRIMARY][sampled])
    out["irap_point"], out["ap_point"] = float(res["fb"][0]), float(res["ap"][0])

    # Operating-match family sums for the registered decision inputs.
    flag = np.zeros(n_ref, bool)
    flag[op.ref.to_numpy(np.int64)] = True
    out["op"] = {"weak_num": np.bincount(ref_family[weak & flag], minlength=N_FAMILIES).astype(np.float64),
                 "weak_den": np.bincount(ref_family[weak], minlength=N_FAMILIES).astype(np.float64),
                 "wrec_num": np.bincount(ref_family, weights=w * flag, minlength=N_FAMILIES), "wrec_den": fam_total}

    # Explicit replication of the event list for three rows (point; omitted and repeated families; one family).
    if task.get("replicate"):
        mixed = int(np.flatnonzero((m[1:N_DRAWS + 1] == 0).any(1) & (m[1:N_DRAWS + 1] >= 2).any(1))[0] + 1)
        bad = []
        for row in (0, mixed, N_DRAWS + 1):
            copies = m[row].astype(np.int64)
            sel = np.concatenate([np.repeat(np.flatnonzero(fam == f), copies[f]) for f in range(N_FAMILIES)])
            s_rep, fp_rep = score[sel], ~tp[sel]
            order = np.argsort(-s_rep, kind="stable")
            s_rep, fp_rep = s_rep[order], fp_rep[order]
            ends = np.r_[np.flatnonzero(s_rep[1:] != s_rep[:-1]), len(s_rep) - 1]
            fp_groups = np.cumsum(fp_rep)[ends]
            allowed = 650.0 * float(copies @ frames_f)
            last = int(np.searchsorted(fp_groups, allowed, side="right")) - 1
            thr = s_rep[ends[last]] if last >= 0 else np.inf
            keep = s_rep >= thr
            weak_rep = (tp & weak[safe])[sel][order]
            n_weak_rep = float(copies @ np.bincount(ref_family[weak], minlength=N_FAMILIES))
            # The explicit list holds present families only, so its lowest retained score is the frozen reported
            # cutoff (`cutoff`), not the internal level boundary (`threshold`), which may sit on an absent family's
            # score level when a family is omitted.
            got = (float(saved["B650|all|cutoff"][row]), float(saved["B650|all|fp_per_frame"][row]),
                   float(saved["B650|all|recall_weak"][row]))
            want = (float(thr), float(fp_rep[keep].sum()) / float(copies @ frames_f),
                    float(weak_rep[keep].sum()) / n_weak_rep)
            if any(abs(a - b) > TOL and not (math.isinf(a) and a == b) for a, b in zip(got, want, strict=True)):
                bad.append((row, got, want))
        out["replication"] = {"rows": [0, mixed, N_DRAWS + 1], "mismatches": bad}
    out["seconds"] = time.time() - t0
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Contrasts, readings and the recommendation from the dense values
# ---------------------------------------------------------------------------------------------------------------------


def composite(values: Mapping[tuple[str, str], Mapping[str, np.ndarray]], unit: str, key: str) -> np.ndarray:
    """Condition-weighted value of one unit inside every row."""
    return sum(w * values[(unit, c)][key] for c, w in WEIGHTS.items())


def contrast(values: Mapping[tuple[str, str], Mapping[str, np.ndarray]], left: Sequence[str], right: Sequence[str],
             key: str) -> dict[str, Any]:
    """Seed-paired composite contrast: point, 95% interval over the 2,000 draws, seeds, families positive."""
    diffs = [composite(values, a, key) - composite(values, b, key) for a, b in zip(left, right, strict=True)]
    d = np.mean(diffs, axis=0)
    low, high, _ = c1.interval(d[1:N_DRAWS + 1])
    return {"estimate": float(d[0]), "low_95": low, "high_95": high, "seeds": [float(x[0]) for x in diffs],
            "families_positive": int(np.sum(d[N_DRAWS + 1:] > 0)), "d": d}


def same(a: Mapping[str, Any], b: Mapping[str, Any], tol: float = TOL) -> float:
    """Largest difference between two contrast records (estimate, bounds, seeds); inf if families differ."""
    if int(a["families_positive"]) != int(b["families_positive"]):
        return math.inf
    diffs = [abs(float(a[k]) - float(b[k])) for k in ("estimate", "low_95", "high_95")]
    diffs += [abs(x - y) for x, y in zip(a["seeds"], b["seeds"], strict=True)]
    return max(diffs)


def recommendation(values: Mapping[tuple[str, str], Mapping[str, np.ndarray]], units: Sequence[str],
                   spec: Mapping[str, Any]) -> dict[str, Any]:
    """Freeze Section 5.3 from IMG's weakest-quarter misses at B650 (seed means of composite fractions)."""
    names = CATEGORIES[1:]
    parts = np.stack([np.mean([composite(values, u, f"B650|cat_weak_{c}") for u in units], axis=0) for c in names])
    shares = frac(parts, parts.sum(0, keepdims=True))
    point = {c: float(shares[i, 0]) for i, c in enumerate(names)}
    fam = shares[:, N_DRAWS + 1:]
    family_top = [names[int(np.nanargmax(fam[:, j]))] if np.isfinite(fam[:, j]).any() else "none"
                  for j in range(N_FAMILIES)]
    misses = 1 - float(np.mean([composite(values, u, "B650|cat_weak_found")[0] for u in units]))
    if not all(np.isfinite(list(point.values()))) or misses <= 0:
        return {"step": "c", "category": "none", "shares": point, "family_largest": family_top}
    top = max(point, key=point.get)
    if point[top] >= spec["dominant_share"] and family_top.count(top) >= spec["family_agreement"]:
        return {"step": "a", "category": top, "shares": point, "family_largest": family_top}
    supported = [c for c in spec["cost_order"] if point[c] >= spec["support_share"]]
    return {"step": "b", "category": supported[0] if supported else top, "shares": point,
            "family_largest": family_top}


# ---------------------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    """Run every check on one Stage 3C replay job folder."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("job", type=Path, help="absolute reports/v3/stage_03c_replay/job_<id>")
    parser.add_argument("--notebook", type=Path, default=None, help="executed master notebook")
    parser.add_argument("--workers", type=int, default=8, help="forked worker processes")
    args = parser.parse_args(argv)
    started = time.time()
    job = args.job.resolve()
    project = job.parents[3]
    out = job / "independent_check"
    out.mkdir(exist_ok=True)
    report = c1.Report()
    report.add("production package not imported", "dinoexplora_pilot" not in sys.modules, "absent",
               "absent" if "dinoexplora_pilot" not in sys.modules else "imported")

    # 1. Status, production checks, fixtures, receipts, freeze.
    plan = json.loads((job / "plan.json").read_text())
    st = plan["settings"]
    stage = json.loads((job / "stage.json").read_text())
    report.add("job engineering status", stage["engineering"] == "PASS", "PASS", stage["engineering"])
    prod = pd.read_csv(job / "checks.csv")
    report.add("production checks", bool((prod.status == "PASS").all()) and len(prod) == N_CHECKS,
               f"{N_CHECKS}/{N_CHECKS} PASS", f"{int((prod.status == 'PASS').sum())}/{len(prod)}")
    fx = pd.read_csv(job / "fixtures.csv")
    report.add("production fixtures", bool((fx.status == "PASS").all()) and len(fx) == N_FIXTURES
               and set(fx.group) == FIXTURE_GROUPS, f"{N_FIXTURES} PASS in {sorted(FIXTURE_GROUPS)}",
               f"{int((fx.status == 'PASS').sum())}/{len(fx)} in {sorted(set(fx.group))}")
    freeze = Path(st["freeze"]["folder"])
    fsums = manifest(freeze)

    def freeze_check() -> tuple[bool, str, str]:
        files = ("DESIGN.md", "matrix.json", "sources.json", "build_freeze_r3.py")
        ok = c1.sha256(freeze / "SHA256SUMS") == st["freeze"]["sha256sums_sha256"] and all(
            c1.sha256(freeze / f) == fsums.get(f) for f in files)
        return ok, "freeze r3 SHA256SUMS = plan pin; its four files equal their entries", f"{ok}"

    report.guard("freeze r3 pinned", freeze_check)
    matrix = json.loads((freeze / "matrix.json").read_text())
    parts = matrix["partitions"]
    report.add("frozen matrix shape", len(parts) == 44 and len(matrix["units"]) == 11 and len(matrix["contrasts"]) == 6
               and plan["partitions"] == [p["id"] for p in parts] and matrix["rules"]["rule_names"] == list(RULES),
               "44 partitions = plan, 11 units, 6 contrasts, 7 rules",
               f"{len(parts)} partitions, {len(matrix['units'])} units, {len(matrix['contrasts'])} contrasts")
    identity = c1.plan_identity(plan)
    folders = {p["id"]: job / "partitions" / f"{p['panel']}_{p['arm']}_{p['seed']}_{p['condition']}" for p in parts}

    def receipts() -> tuple[bool, str, str]:
        bad = []
        for pid, folder in folders.items():
            r = json.loads((folder / "receipt.json").read_text())
            if r["plan_sha256"] != identity or any(c1.sha256(folder / n) != h for n, h in r["files"].items()):
                bad.append(pid)
        return not bad, "44 receipts bound to the plan fingerprint; file digests equal", f"mismatches {bad or 'none'}"

    report.guard("partition receipts", receipts)

    # 2. Consumed files against the snapshot manifests; family resamples.
    snaps = {k: Path(v["path"]) for k, v in st["snapshots"].items()}
    sums = {k: manifest(v) for k, v in snaps.items()}

    def consumed() -> tuple[bool, str, str]:
        bad, n = [], 0
        pinned_snaps = all(c1.sha256(snaps[k] / "SHA256SUMS") == v["sha256sums_sha256"]
                           == matrix["snapshots"][k]["sha256sums_sha256"] for k, v in st["snapshots"].items())
        paths = [(p["snapshot"], project / p["files"][k]["path"]) for p in parts for k in FILES]
        paths += [("stage01a", project / matrix["shared_inputs"][kind][c]["path"]) for kind in ("frames", "references")
                  for c in CONDITIONS]
        for snap, path in dict.fromkeys(paths):
            n += 1
            if c1.sha256(path) != sums[snap].get(str(path.relative_to(snaps[snap]))):
                bad.append(str(path))
        listed = {x["path"] for x in json.loads((job / "inputs.json").read_text())["files"]}
        missing = [str(pth) for _, pth in dict.fromkeys(paths) if str(pth) not in listed]
        expected = "snapshot manifests pinned; every consumed file equals its manifest entry and is in inputs.json"
        return (pinned_snaps and not bad and not missing, expected,
                f"{n} files; mismatches {bad[:2] or 'none'}; unlisted {missing[:2] or 'none'}")

    report.guard("consumed files re-hashed", consumed)
    fw = Path(st["family_weights"]["path"])
    with np.load(fw) as z:
        weights = np.asarray(z["weights"], np.float64)
    prov = json.loads((snaps["stage01a"] / "provenance.json").read_text())
    report.add("family resamples", weights.shape == (N_DRAWS + 1, N_FAMILIES) and bool(np.all(weights[0] == 1))
               and bool(np.all(weights.sum(1) == N_FAMILIES)) and c1.sha256(fw) == st["family_weights"]["sha256"]
               == prov["source_files"].get(str(fw)), "(2001, 7), row 0 ones, rows sum to 7, = 1A provenance pin",
               f"{weights.shape}")
    mm = np.vstack([weights, np.eye(N_FAMILIES)])

    # 3. Every partition, densely.
    replicate_id = next(p["id"] for p in parts if p["unit"] == "A:IMG:h0" and p["condition"] == "astig_D")
    tasks = [{"unit": p["unit"], "condition": p["condition"], "multiplicity": mm, "budgets": st["budgets"],
              "frames": str(project / matrix["shared_inputs"]["frames"][p["condition"]]["path"]),
              "references": str(project / matrix["shared_inputs"]["references"][p["condition"]]["path"]),
              **{k: str(project / p["files"][k]["path"]) for k in ("candidates", "events", "matches", "draws")},
              "rules": str(folders[p["id"]] / "rules.npz"),
              "reference_outcomes": str(folders[p["id"]] / "reference_outcomes.parquet"),
              "replicate": p["id"] == replicate_id} for p in parts]
    with multiprocessing.get_context("fork").Pool(max(1, min(args.workers, len(tasks)))) as pool:
        results = pool.map(dense_partition, tasks)
    by_key = {r["key"]: r for r in results}
    for name in ("strata_equal_1a", "join", "references_unique", "greedy_rematch_sample",
                 "operating_cardinality_sample", "reference_outcomes_equal_own"):
        bad = [f"{u}/{c}" for (u, c), r in by_key.items() if not r["ok"][name]]
        report.add(f"partition {name}", not bad, "44/44", f"{44 - len(bad)}/44; failing {bad[:3] or 'none'}")
    for kind, tol, what in (("cap", 0.0, "cap threshold, next-group rate, exhaustion and cutoff (exact)"),
                            ("metric", TOL, "every rule metric and category at all 2,008 rows (1e-9)"),
                            ("mae", 1e-6, "MAE at all rows (1e-6: saved float32 distances)")):
        worst = max(((v, f"{r['key']} {k}") for r in results for k, v in r["diff"].items()
                     if k.startswith(f"{kind}:")), default=(math.inf, "none"))
        report.add(f"dense reconstruction: {kind}", worst[0] <= tol, what, f"max |diff| {worst[0]:.2e} ({worst[1]})")
    d_found = max(r["diff"]["d_found"] for r in results)
    report.add("reference distances and weights", d_found <= 1e-6 and max(r["diff"]["weight"] for r in results) <= 1e-12,
               "found distance within 1e-6 of the saved float32; weights equal", f"max |d| {d_found:.1e}")
    rep = next(r["replication"] for r in results if "replication" in r)
    report.add("explicit replication audit (B650)", not rep["mismatches"],
               "point row, an omitted+repeated row and a single-family row equal the replicated event list",
               f"rows {rep['rows']}; mismatches {rep['mismatches'] or 'none'}")

    # 4. Contrasts, rate matching, readings, recommendation, transitions, localization.
    values = {k: r["rows"] for k, r in by_key.items()}
    ct = pd.read_csv(job / "contrasts.csv", dtype={"scope": str})
    ct = ct[(ct.scope == "all") & (ct.condition == COMPOSITE)]
    checks_ct = [("A1", "B650", "recall_weak"), ("A1", "R050", "recall_weak"), ("A2", "B650", "recall_weak"),
                 ("A3", "B650", "recall_weak"), *[(c, r, "wrecall") for c in ("B1", "B2", "B3")
                                                   for r in ("B25", "B50", "B100")],
                 ("B1", "B650", "wrecall"), ("B1", "B25", "recall_weak"), ("A1", "B650", "recall"),
                 ("B1", "END", "wrecall")]
    own = {}
    worst, where = 0.0, ""
    for cid, rule, metric in checks_ct:
        spec = matrix["contrasts"][cid]
        own[(cid, rule, metric)] = contrast(values, spec["left"], spec["right"], f"{rule}|{metric}")
        row = ct[(ct.contrast == cid) & (ct.rule == rule) & (ct.metric == metric)].iloc[0]
        rec = {"estimate": row.estimate, "low_95": row.low_95, "high_95": row.high_95, "seeds": [row.seed0, row.seed1],
               "families_positive": row.families_positive}
        diff = same(own[(cid, rule, metric)], rec)
        if diff > worst:
            worst, where = diff, f"{cid} {rule} {metric}"
    report.add("frozen contrasts rebuilt", worst <= TOL, f"{len(checks_ct)} composite seed-paired contrasts (1e-9)",
               f"max |diff| {worst:.1e} {where}")
    rd = json.loads((job / "readings.json").read_text())
    tau = {r: max(1.0, 0.002 * float(r[1:])) for r in RULES[:5]}

    def rate(cid: str, rule: str) -> tuple[bool, bool]:
        spec = matrix["contrasts"][cid]
        matched, exhausted = True, False
        for lu, ru in zip(spec["left"], spec["right"], strict=True):
            for c in CONDITIONS:
                fl, fr = values[(lu, c)][f"{rule}|fp_per_frame"][0], values[(ru, c)][f"{rule}|fp_per_frame"][0]
                matched &= abs(fl - fr) <= tau[rule]
                exhausted |= bool(values[(lu, c)][f"{rule}|exhausted"][0] or values[(ru, c)][f"{rule}|exhausted"][0])
        return bool(matched), exhausted

    rm = pd.read_csv(job / "rate_match.csv")
    rm = rm[rm.cell == "contrast"]
    bad_rate = [(cid, r) for cid in matrix["contrasts"] for r in RULES[:5]
                if rate(cid, r)[0] != bool(rm[(rm.contrast == cid) & (rm.rule == r)].point_matched.iloc[0])]
    report.add("rate matching rebuilt (point row)", not bad_rate, "every contrast x cap", f"differs {bad_rate or 'none'}")
    a = own[("A1", "B650", "recall_weak")]
    label_a = ("LOSS_PERSISTS_AT_MATCHED_BURDEN" if a["high_95"] < -0.03 else "LOSS_BOUNDED_WITHIN_0.03"
               if a["low_95"] > -0.03 else "UNRESOLVED")
    labels_b = {}
    for r in ("B25", "B50", "B100"):
        x = own[("B1", r, "wrecall")]
        matched, exhausted = rate("B1", r)
        labels_b[r] = ("PRACTICAL_GAIN" if x["estimate"] >= 0.03 and min(x["seeds"]) > 0 and x["low_95"] > 0
                       and matched and not exhausted else "NO_PRACTICAL_GAIN" if x["high_95"] < 0.03 else "UNRESOLVED")
    answer = ("YES" if all(v == "PRACTICAL_GAIN" for v in labels_b.values()) else
              "NO" if all(v == "NO_PRACTICAL_GAIN" for v in labels_b.values()) else "MIXED")
    got_b = {r: v["reading"] for r, v in rd["panel_B"]["budgets"].items()}
    report.add("readings rebuilt", rd["panel_A"]["reading"] == label_a and got_b == labels_b
               and rd["panel_B"]["answer"] == answer and rd["scientific_decision"] == "PENDING",
               f"Panel A {label_a}; Panel B {labels_b}; answer {answer}; PENDING",
               f"Panel A {rd['panel_A']['reading']}; Panel B {got_b}; answer {rd['panel_B']['answer']}")
    spec = matrix["readings"]["recommendation"]
    mine = recommendation(values, ["A:IMG:h0", "A:IMG:h1"], spec)
    theirs = rd["recommendation"]
    share_diff = max(abs(mine["shares"][k] - theirs["shares"][k]) for k in mine["shares"])
    report.add("recommendation rebuilt (freeze 5.3)", mine["step"] == theirs["step"]
               and mine["category"] == theirs["category"] and mine["family_largest"] == theirs["family_largest"]
               and share_diff <= TOL and theirs["recommendation"] == spec["map"].get(mine["category"],
                                                                                    "retain IMG; no new experiment"),
               f"step {mine['step']}, {mine['category']}, shares {mine['shares']}",
               f"step {theirs['step']}, {theirs['category']}; max share diff {share_diff:.1e}")
    tr = pd.read_csv(job / "transitions.csv")
    lz = pd.read_csv(job / "localization_matched.csv")
    outcomes = {(p["unit"], p["condition"]): pd.read_parquet(folders[p["id"]] / "reference_outcomes.parquet",
                                                             columns=["s_found", "d_found", "weak"]) for p in parts}
    bad_tr, worst_loc = [], 0.0
    for cid, rule in (("A1", "B650"), ("B1", "B25"), ("B1", "B50"), ("B1", "B100")):
        spec_c = matrix["contrasts"][cid]
        per_seed = {"mae_difference": [], "common_share": []}
        for i, (lu, ru) in enumerate(zip(spec_c["left"], spec_c["right"], strict=True)):
            seed_vals = {"mae_difference": 0.0, "common_share": 0.0}
            for c in CONDITIONS:
                la, rb = outcomes[(lu, c)], outcomes[(ru, c)]
                ta, tb = by_key[(lu, c)]["thr_point"][rule], by_key[(ru, c)]["thr_point"][rule]
                fa = la.s_found.to_numpy(np.float64) >= ta
                fb = rb.s_found.to_numpy(np.float64) >= tb
                for stratum, member in (("all", np.ones(len(la), bool)), ("weak", la.weak.to_numpy(bool))):
                    row = tr[(tr.contrast == cid) & (tr.seed_pair == i) & (tr.condition == c) & (tr.rule == rule)
                             & (tr.stratum == stratum)].iloc[0]
                    want = (int((member & fa & ~fb).sum()), int((member & ~fa & fb).sum()), int((member & fa & fb)
                                                                                               .sum()))
                    if want != (row.left_only, row.right_only, row.both):
                        bad_tr.append((cid, rule, i, c, stratum))
                both = fa & fb
                mae = (la.d_found.to_numpy()[both].mean() - rb.d_found.to_numpy()[both].mean()) if both.any() \
                    else np.nan
                seed_vals["mae_difference"] += WEIGHTS[c] * mae
                seed_vals["common_share"] += WEIGHTS[c] * both.mean()
            for k, v in seed_vals.items():
                per_seed[k].append(v)
        for k, v in per_seed.items():
            row = lz[(lz.contrast == cid) & (lz.rule == rule) & (lz.condition == COMPOSITE) & (lz.metric == k)]
            worst_loc = max(worst_loc, abs(float(np.mean(v)) - float(row.estimate.iloc[0])))
    report.add("point-row transitions rebuilt", not bad_tr, "A1 B650 and B1 B25/B50/B100, all and weak strata",
               f"differs {bad_tr[:3] or 'none'}")
    report.add("matched-coverage localization (point row)", worst_loc <= 1e-9,
               "A1 B650 and B1 practical: MAE difference and common share (1e-9)", f"max |diff| {worst_loc:.1e}")

    # 5. Registered decision inputs from the saved operating matches and the sampled IR-AP/AP points.
    di3b = json.loads((snaps["stage03b"] / "decision_inputs.json").read_text())["detectors"]["H1/e020"]["contrasts"]
    di3c = json.loads((snaps["stage03c"] / "decision_inputs.json").read_text())["budgets"]["e050"]["contrasts"]
    op_rows = {k: {"weak": c1.ratio(r["op"]["weak_num"], r["op"]["weak_den"], mm),
                   "wrec": c1.ratio(r["op"]["wrec_num"], r["op"]["wrec_den"], mm)} for k, r in by_key.items()}
    phys, orig = ["B:physical:s0", "B:physical:s1"], ["B:original:shared"] * 2
    pois = ["B:poisson_only:s0", "B:poisson_only:s1"]
    hyb, img, wf = ["A:HYB-orig:h0", "A:HYB-orig:h1"], ["A:IMG:h0", "A:IMG:h1"], ["A:HYB-wf:h0", "A:HYB-wf:h1"]
    worst_di, where_di = 0.0, ""
    for rec, left, right, key in ((di3b["weakest"], phys, orig, "weak"), (di3b["intensity_recall"], phys, orig, "wrec"),
                                  (di3c["weakest"], hyb, img, "weak")):
        diff = same(contrast(op_rows, left, right, key), rec)
        if diff > worst_di:
            worst_di, where_di = diff, key
    for rec, left, right, key in ((di3b["primary"], phys, orig, "irap_point"), (di3b["ap"], phys, orig, "ap_point"),
                                  (di3b["poisson"], pois, orig, "irap_point"),
                                  (di3b["physical_poisson"], phys, pois, "irap_point"),
                                  (di3c["delta_IMG"], hyb, img, "irap_point"), (di3c["delta_wf"], hyb, wf, "irap_point"),
                                  (di3c["ap"], hyb, img, "ap_point")):
        seeds = [sum(WEIGHTS[c] * (by_key[(a, c)][key] - by_key[(b, c)][key]) for c in CONDITIONS)
                 for a, b in zip(left, right, strict=True)]
        diff = max(abs(s - t) for s, t in zip(seeds, rec["seeds"], strict=True))
        diff = max(diff, abs(float(np.mean(seeds)) - rec["estimate"]))
        if diff > worst_di:
            worst_di, where_di = diff, f"{key} point"
    dp = pd.read_csv(job / "decision_parity.csv")
    report.add("registered 3B/3C decision inputs", worst_di <= TOL and bool(dp.ok.all()) and len(dp) == 11,
               "weakest and intensity-weighted recall at all rows from operating matches; IR-AP/AP seed points; "
               "decision_parity.csv all ok", f"max |diff| {worst_di:.1e} {where_di}; decision_parity ok "
               f"{int(dp.ok.sum())}/{len(dp)}")

    # 6. Notebook, report, decision.
    if args.notebook is not None:
        report.guard("executed notebook", lambda: c1.notebook_check(args.notebook))
        text = args.notebook.read_text()
        missing = [f for f in FIGURES if not (job / "figures" / f"{f}.png").exists()]
        report.add("notebook Section 6D and replay figures", "6D. Common false-positive budgets" in text and not missing,
                   "Section 6D present; four figures exported", f"missing {missing or 'none'}")
    decision = json.loads((job / "decision.json").read_text())
    text = (job / "REPORT.md").read_text()
    report.add("report and decision", decision["scientific_decision"] == "PENDING" and decision["engineering"] == "PASS"
               and "NO_MEANINGFUL_GAIN" in text and "INCONCLUSIVE" in text and "Panel B" in text,
               "PENDING; registered conclusions restated; Panel B present", decision["scientific_decision"])
    report.add("production package still not imported", "dinoexplora_pilot" not in sys.modules, "absent",
               "absent" if "dinoexplora_pilot" not in sys.modules else "imported")

    checks = pd.DataFrame(report.rows)
    checks.to_csv(out / "checks.csv", index=False)
    ok = bool((checks.status == "PASS").all())
    (out / "summary.json").write_text(json.dumps({
        "status": "PASS" if ok else "FAIL", "job": str(job), "checks": len(checks),
        "failed": checks[checks.status != "PASS"].check.tolist(), "seconds": round(time.time() - started, 1),
        "partition_seconds_max": round(max(r["seconds"] for r in results), 1), "python": sys.version.split()[0],
        "numpy": np.__version__, "pandas": pd.__version__}, indent=2) + "\n")
    print(f"independent check {'PASS' if ok else 'FAIL'} in {time.time() - started:.0f} s", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
