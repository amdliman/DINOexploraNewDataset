"""Independent checker for V3 Stage 1B evidence (run as ``python -I``; never imports ``dinoexplora_pilot``).

It reads only the saved job folder, the verified Stage 1A snapshot and the archived exports that the plan names, plus
the executed notebook. Its metric and matcher implementations are those of the Stage 1A checker
(``v3_check_stage01.py`` in the same folder, loaded by path). It:

1. reproduces the hand-calculated cases of the Stage 1A checker;
2. verifies file digests (partition receipts, evidence manifest), the pinned 1A snapshot, the plan identity and the
   inventory (every archived fit enumerated independently from the archive folders);
3. per fit: frame order and counts, float64 scores and coordinates, ranked flags and A7 ordinals, ranked distances
   and operating matches against the archived exports; referential integrity; AP recomputed from the archived ranked
   events against the archived ``result.json`` and AP draws; every key metric rebuilt from the canonical tables at
   sampled family draws against the saved draws and ``scores.csv``; a dense and a greedy rematch of two frames;
4. every registered contrast: its seed pairing derived independently (head-study rule; Stage 5 archived terms), each
   row rebuilt from the saved draws, and its AP rows against the archived contrast tables;
5. identities (the same fit gives the same metrics wherever it appears, including the 1A original/clean row),
   consistency (raw equal-weight IR-AP = AP), the conclusion-change and ranking tables;
6. the executed notebook (valid, executed, no errors, rendered from this job) and the exported figures.

Writes ``<job>/independent_check/{checks.csv,partitions.csv,summary.json}``; exit status 0 only if every check passed.

.. code-block:: python

    # python -I verification/v3_check_stage01b.py /abs/reports/v3/stage_01b/job_123 --notebook /abs/.../x.ipynb
"""

import argparse
import importlib.util
import json
import math
import sys
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.stats import kendalltau


def _stage01_checker() -> ModuleType:
    """The Stage 1A checker next to this file (its independent metric and matcher implementations)."""
    path = Path(__file__).resolve().with_name("v3_check_stage01.py")
    spec = importlib.util.spec_from_file_location("v3_check_stage01", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


c1 = _stage01_checker()
RADIUS_PX, RADIUS_Q, THRESHOLD, SAMPLED_DRAWS = c1.RADIUS_PX, c1.RADIUS_Q, c1.THRESHOLD, c1.SAMPLED_DRAWS
TOL = 1e-9
PRIMARY = "irap_px2__frame_balanced__linear"
KEY_METRICS = ("ap_px2", PRIMARY, "wrecall_op_px2__frame_balanced__linear", "precision_op_px2",
               "fp_per_frame_op_px2", "recall_weakest_group_op_px2", "recall_top10_op_px2")
HEAD_EPOCH_BEFORE = {20: 5, 50: 20}
FIGURES = ("1b_tradeoff_ap_vs_irap", "1b_strong_vs_weak_recall", "1b_head_study_by_epoch",
           "1b_head_study_ssl_minus_original", "1b_head_study_physical_minus_poisson", "1b_stage05_trajectory_ap_px2",
           f"1b_stage05_trajectory_{PRIMARY}", "1b_stage05_physical_minus_pretrained",
           "1b_stage05_physical_minus_poisson")


# ---------------------------------------------------------------------------------------------------------------------
# Archive enumeration and pairing (derived from the archive folders, not from the production plan)
# ---------------------------------------------------------------------------------------------------------------------


def archive_rows(plan: Mapping[str, Any]) -> dict[str, Path]:
    """Every archived fit with its folder: head study encoders x readouts x epochs, then every Stage 5 milestone."""
    head = Path(plan["archives"]["head_study"])
    hp = json.loads((head / "plan.json").read_text())
    rows = {f"head_study/{arm}/{readout}/e{epoch:03d}": head / arm / readout / f"e{epoch:03d}"
            for arm in hp["encoders"] for readout in hp["heads"] for epoch in hp["settings"]["epochs"]}
    for job in map(Path, plan["archives"]["stage_05"]):
        for m in sorted(job.glob("milestones/*/u*")):
            rows[f"stage_05/{job.name}/{m.parent.name}/{m.name}"] = m
    return rows


def archived_metrics(key: str, folder: Path) -> dict[str, Any]:
    """The archived head metrics (AP, TP, FP, FN) of one fit."""
    if key.startswith("head_study/"):
        epochs = json.loads((folder.parent / "result.json").read_text())["epochs"]
        return next(e for e in epochs if e["epoch"] == int(folder.name[1:]))["metrics"]["head"]
    return json.loads((folder / "result.json").read_text())["metrics"]["head"]


def head_terms(contrast: str, head: str, epoch: int, views: str) -> list[list[tuple[int, str]]]:
    """Seed terms of a head-study contrast as the archive paired them (shared original in both seed differences)."""
    def key(arm: str, h: str, e: int) -> str:
        return f"head_study/{arm}/{h}/e{e:03d}"

    encs = ["pretrained"] * 2 if views == "pretrained" else [f"{views}_s{s}" for s in (0, 1)]
    if contrast == "SSL minus original":
        return [[(1, key(x, head, epoch)), (-1, key("pretrained", head, epoch))] for x in encs]
    if contrast == "physical minus Poisson":
        return [[(1, key(f"physical_s{s}", head, epoch)), (-1, key(f"poisson_only_s{s}", head, epoch))]
                for s in (0, 1)]
    if contrast.startswith("head minus "):
        return [[(1, key(x, head, epoch)), (-1, key(x, contrast.removeprefix("head minus "), epoch))] for x in encs]
    if contrast == "longer minus preceding fit":
        return [[(1, key(x, head, epoch)), (-1, key(x, head, HEAD_EPOCH_BEFORE[epoch]))] for x in encs]
    if contrast == "change in SSL gain versus linear head":
        return [[(1, key(x, head, epoch)), (-1, key("pretrained", head, epoch)), (-1, key(x, "linear_early", epoch)),
                 (1, key("pretrained", "linear_early", epoch))] for x in encs]
    raise ValueError(f"unknown head-study contrast {contrast}")


def registered(plan: Mapping[str, Any], rows: Mapping[str, Path]) -> list[dict[str, Any]]:
    """Every archived contrast with independently derived seed terms and its archived AP values."""
    out = []
    head = Path(plan["archives"]["head_study"])
    for r in pd.read_csv(head / "contrasts.csv").itertuples():
        out.append({"id": ("head_study", head.name, r.contrast, r.contrast, r.head, int(r.epoch), r.views),
                    "terms": head_terms(r.contrast, r.head, int(r.epoch), r.views), "selection":
                    "development-selected encoders", "archived": (r.delta_ap, r.seed0, r.seed1, r.low_95, r.high_95)})
    home = {}
    for k in rows:
        parts = k.split("/")
        if parts[0] == "stage_05" and parts[2] != "pretrained":
            home[(parts[2], int(parts[3][1:]))] = k
    for job in map(Path, plan["archives"]["stage_05"]):
        table = pd.read_csv(job / "paired_contrasts.csv")
        for r in table[table.metric == "ap"].itertuples():
            own = f"stage_05/{job.name}/pretrained/u000000"  # every job has its own step-0 fit
            terms = [[(int(c), own if run == "pretrained" else home[(run, int(u))]) for c, (run, u) in seed]
                     for seed in json.loads(r.terms)]
            selection = ("fixed update" if r.comparison.startswith("fixed_") else "development-selected checkpoints"
                         if r.comparison == "validation_selected" else "trajectory")
            out.append({"id": ("stage_05", job.name, r.comparison, r.contrast, "linear_early", "", ""),
                        "terms": terms, "selection": selection,
                        "archived": (r.point, r.seed_0, r.seed_1, r.low_95, r.high_95)})
    return out


# ---------------------------------------------------------------------------------------------------------------------
# One fit
# ---------------------------------------------------------------------------------------------------------------------


def shared_inputs(job: Path, families: list[str], weights: np.ndarray) -> dict[str, Any]:
    """Reference-side quantities common to every fit (all fits share the 1A clean frames and references)."""
    refs = pq.read_table(job / "evidence" / "references" / "clean.parquet").to_pandas()
    frames = pq.read_table(job / "evidence" / min(pd.read_csv(job / "evidence" / "MANIFEST.csv").model)
                           / "frames.parquet").to_pandas()
    ids = frames.logical_id.astype(str).tolist()
    fidx = {f: i for i, f in enumerate(ids)}
    rf = refs.logical_id.astype(str).map(fidx).to_numpy()
    nf = len(families)
    frame_family = frames.family_id.map({f: i for i, f in enumerate(families)}).to_numpy()
    strength = refs.I_ref.to_numpy(np.float64)
    n_r = np.bincount(rf, minlength=len(ids))
    w_fb, t_fb = c1.strength_weights(strength, rf, frame_family, nf, True)
    w_raw, t_raw = c1.strength_weights(strength, rf, frame_family, nf, False)
    rank, n_in = c1.within_frame_rank(strength, rf, refs.ordinal.to_numpy())
    return {"refs": refs, "ids": ids, "fidx": fidx, "rf": rf, "n_r": n_r, "offset": np.r_[0, np.cumsum(n_r)[:-1]],
            "frame_family": frame_family, "ref_family": frame_family[rf], "nf": nf, "w_fb": w_fb, "t_fb": t_fb,
            "w_raw": w_raw, "t_raw": t_raw, "top10": rank < np.minimum(10, n_in), "weakest": (rank + 0.5) / n_in > 0.75,
            "refs_f": np.bincount(frame_family[rf], minlength=nf).astype(np.float64), "m": weights[list(SAMPLED_DRAWS)],
            "weights": weights, "q_step": frames.q_step_inv_A.to_numpy()}


def fit_check(job: Path, key: str, folder: Path, s: Mapping[str, Any], point: pd.Series) -> dict[str, Any]:
    """Archive parity, integrity, metric reconstruction and rematch of one fit; returns observed differences."""
    out: dict[str, Any] = {"key": key}
    ev = job / "evidence" / key
    cands = pq.read_table(ev / "candidates.parquet").to_pandas()
    matches = pq.read_table(ev / "matches.parquet").to_pandas()
    frames = pq.read_table(ev / "frames.parquet").to_pandas()
    exp = folder / "exports" / "head"
    a_c, a_e, a_m, a_f = (pq.read_table(exp / f"{t}.parquet").to_pandas()
                          for t in ("candidates", "ap_events", "matches", "frames"))
    with np.load(folder / "draws.npz") as d:
        old_draws = d["ap_head"].astype(np.float64)
    old = archived_metrics(key, folder)
    ids, fidx, n_r, offset, refs = s["ids"], s["fidx"], s["n_r"], s["offset"], s["refs"]

    # Frame order, candidate order and counts against the archive.
    out["frame_order"] = (frames.logical_id.astype(str).tolist() == ids
                          and a_f.frame_id.astype(str).tolist() == ids)
    cf = cands.logical_id.astype(str).map(fidx).to_numpy()
    n_c = np.bincount(cf, minlength=len(ids))
    out["candidate_order"] = bool(np.all(np.diff(cf) >= 0)) and bool(np.array_equal(
        cands["rank"].to_numpy(), np.concatenate([np.arange(k) for k in n_c])))
    primary = cands.primary.to_numpy()
    out["primary_prefix"] = bool(np.array_equal(primary, cands.score.to_numpy() >= THRESHOLD)
                                 and np.array_equal(primary, a_c.primary.to_numpy()))
    n_p = np.bincount(cf[primary], minlength=len(ids))
    op = matches[matches.protocol == "op_px2"]
    op_f = op.logical_id.astype(str).map(fidx).to_numpy()
    tp_f = np.bincount(op_f, minlength=len(ids))
    out["frame_counts"] = bool(np.array_equal(a_f.n_candidates, n_c) and np.array_equal(a_f.n_references, n_r)
                               and np.array_equal(a_f.n_predictions, n_p) and np.array_equal(a_f.tp, tp_f)
                               and np.array_equal(a_f.fp, n_p - tp_f) and np.array_equal(a_f.fn, n_r - tp_f))
    out["totals"] = (int(tp_f.sum()), int((n_p - tp_f).sum()), int((n_r - tp_f).sum())) == (
        int(old["tp"]), int(old["fp"]), int(old["fn"]))
    score = cands.score.to_numpy(np.float64)
    out["scores_bitwise"] = len(cands) == len(a_c) == len(a_e) and bool(
        np.array_equal(score, a_c.score.to_numpy(np.float64)) and np.array_equal(score, a_e.score.to_numpy(np.float64))
        and np.array_equal(cands["row"].to_numpy(), a_c["row"].to_numpy())
        and np.array_equal(cands["col"].to_numpy(), a_c["col"].to_numpy())
        and np.array_equal(a_c.frame_id.astype(str).map(fidx).to_numpy(), cf))
    ranked = cands.ref_px2.to_numpy()
    hit = ranked >= 0
    out["ranked_ordinals"] = bool(np.array_equal(ranked, a_e.ref_index.to_numpy())
                                  and np.array_equal(hit, a_e.tp.to_numpy()))
    d_old = a_e.distance.to_numpy()[hit]
    out["ranked_distances"] = bool(np.all(np.abs(cands.dist_px2.to_numpy(np.float64)[hit] - d_old)
                                          <= 1e-6 * np.maximum(1.0, d_old)))
    mine = sorted(zip(op_f.tolist(), op["rank"].tolist(), op.ordinal.tolist(), op.distance.tolist(), strict=True))
    theirs = sorted(zip(a_m.frame_id.astype(str).map(fidx).tolist(), a_m["rank"].tolist(), a_m.ref_index.tolist(),
                        a_m.distance.tolist(), strict=True))
    out["operating_matches"] = len(mine) == len(theirs) and all(
        x[:3] == y[:3] and abs(x[3] - y[3]) <= TOL for x, y in zip(mine, theirs, strict=True))

    # Referential integrity: ordinals inside each frame, no reference matched twice, distances from coordinates.
    problems = []
    for col, dcol, unit in (("ref_px2", "dist_px2", "px"), ("ref_q005", "dist_q005", "q")):
        h = cands[col].to_numpy() >= 0
        local, fi = cands[col].to_numpy()[h], cf[h]
        if np.any(local >= n_r[fi]):
            problems.append(f"{col} ordinal out of range")
            continue
        if len(np.unique(np.c_[fi, local], axis=0)) != h.sum():
            problems.append(f"{col} reference matched twice")
        g = offset[fi] + local
        d = np.hypot(cands["row"].to_numpy()[h] - refs["row"].to_numpy()[g],
                     cands["col"].to_numpy()[h] - refs["col"].to_numpy()[g]) * (s["q_step"][fi] if unit == "q" else 1)
        stored = cands[dcol].to_numpy()[h].astype(np.float64)
        if np.any(np.abs(d - stored) > 1e-5 * np.maximum(1.0, d)) or np.any(
                d > (RADIUS_Q if unit == "q" else RADIUS_PX) + 1e-12):
            problems.append(f"{dcol} differs from coordinates or exceeds the radius")
    start = np.r_[0, np.cumsum(n_c)[:-1]]
    for protocol, mp in matches.groupby("protocol", observed=True):
        fi = mp.logical_id.astype(str).map(fidx).to_numpy()
        if len(np.unique(np.c_[fi, mp.ordinal], axis=0)) != len(mp) or len(
                np.unique(np.c_[fi, mp["rank"]], axis=0)) != len(mp):
            problems.append(f"{protocol} duplicate endpoint")
        if np.any(mp["rank"].to_numpy() >= n_p[fi]) or np.any(mp.ordinal.to_numpy() >= n_r[fi]):
            problems.append(f"{protocol} endpoint outside the frame's predictions or references")
            continue
        ci, g = start[fi] + mp["rank"].to_numpy(), offset[fi] + mp.ordinal.to_numpy()
        d = np.hypot(cands["row"].to_numpy()[ci] - refs["row"].to_numpy()[g],
                     cands["col"].to_numpy()[ci] - refs["col"].to_numpy()[g])
        q = protocol.endswith("q005")
        d = d * s["q_step"][fi] if q else d
        if np.any(np.abs(d - mp.distance.to_numpy()) > 1e-9) or np.any(d > (RADIUS_Q if q else RADIUS_PX) + 1e-12):
            problems.append(f"{protocol} distance differs from coordinates or exceeds the radius")
    out["integrity"] = "; ".join(problems) or "ok"

    # AP from the archived ranked events (independent of the rematch) against the archived result and draws.
    nf, m, fam = s["nf"], s["m"], s["frame_family"]
    rows = list(SAMPLED_DRAWS)
    a_fam = fam[a_e.frame_id.astype(str).map(fidx).to_numpy()]
    arch = c1.ranked_ap_and_irap(a_e.score.to_numpy(np.float64), a_e.tp.to_numpy(), a_fam, {}, {}, s["refs_f"], m,
                                 nf)["ap"]
    out["archive_ap_vs_result_json"] = abs(float(arch[0]) - float(old["ap"]))
    out["archive_ap_vs_archived_draws"] = float(np.nanmax(np.abs(arch - old_draws[rows])))

    # Every key metric rebuilt from the canonical tables at sampled family draws.
    ev_family = fam[cf]
    g_index = offset[cf] + np.maximum(ranked, 0)
    rec = c1.ranked_ap_and_irap(score, hit, ev_family, {"fb": np.where(hit, s["w_fb"][g_index], 0.0),
                                                        "raw": np.where(hit, s["w_raw"][g_index], 0.0)},
                                {"fb": s["t_fb"], "raw": s["t_raw"]}, s["refs_f"], m, nf)
    rec_q = c1.ranked_ap_and_irap(score, cands.ref_q005.to_numpy() >= 0, ev_family, {}, {}, s["refs_f"], m, nf)
    matched = np.zeros(len(refs), bool)
    matched[offset[op_f] + op.ordinal.to_numpy()] = True
    rfam = s["ref_family"]
    tp_fam = np.bincount(rfam[matched], minlength=nf).astype(np.float64)
    pred_fam = np.bincount(fam, weights=n_p, minlength=nf)
    frames_fam = np.bincount(fam, minlength=nf).astype(np.float64)

    def group(member: np.ndarray) -> np.ndarray:
        return c1.ratio(np.bincount(rfam[member & matched], minlength=nf).astype(np.float64),
                        np.bincount(rfam[member], minlength=nf).astype(np.float64), m)

    mine_metrics = {
        "ap_px2": rec["ap"], PRIMARY: rec["fb"], "irap_px2__raw_pooled__linear": rec["raw"], "ap_q005": rec_q["ap"],
        "wrecall_op_px2__frame_balanced__linear": c1.ratio(np.bincount(rfam, weights=s["w_fb"] * matched,
                                                                       minlength=nf), s["t_fb"], m),
        "wrecall_op_px2__raw_pooled__linear": c1.ratio(np.bincount(rfam, weights=s["w_raw"] * matched, minlength=nf),
                                                       s["t_raw"], m),
        "recall_op_px2": c1.ratio(tp_fam, s["refs_f"], m), "precision_op_px2": c1.ratio(tp_fam, pred_fam, m),
        "fp_per_frame_op_px2": c1.ratio(pred_fam - tp_fam, frames_fam, m),
        "recall_top10_op_px2": group(s["top10"]), "recall_weakest_group_op_px2": group(s["weakest"])}
    with np.load(job / "partitions" / key / "draws.npz") as d:
        saved = {k: d[k] for k in mine_metrics}
    out["max_point_difference"] = max(abs(float(v[0]) - float(point[k])) for k, v in mine_metrics.items())
    out["max_draw_difference"] = max(float(np.nanmax(np.abs(v - saved[k][rows]))) for k, v in mine_metrics.items())
    both_nan = np.isnan(saved["ap_px2"]) & np.isnan(old_draws)
    out["ap_draws_vs_archive"] = float(np.max(np.where(both_nan, 0.0, np.abs(saved["ap_px2"] - old_draws))))

    # Dense and greedy rematch of the most crowded and the busiest frame.
    rematch = []
    bounds = np.r_[0, np.cumsum(n_c)]
    for i in dict.fromkeys([int(np.argmax(n_r)), int(np.argmax(n_p))]):
        c = cands.iloc[bounds[i]:bounds[i + 1]]
        ref = refs.iloc[offset[i]:offset[i] + n_r[i]][["row", "col"]].to_numpy(np.float64)
        card, total, _ = c1.dense_assignment(c[c.primary][["row", "col"]].to_numpy(np.float64), ref, RADIUS_PX)
        mf = op[op_f == i]
        greedy = c1.greedy_ranked(c[["row", "col"]].to_numpy(np.float64), ref, RADIUS_PX)
        rematch.append(card == len(mf) and abs(total - mf.distance.sum()) <= 1e-6
                       and bool(np.array_equal(greedy, c.ref_px2.to_numpy())))
    out["rematch"] = f"{sum(rematch)}/{len(rematch)} frames"
    flags = ("frame_order", "candidate_order", "primary_prefix", "frame_counts", "totals", "scores_bitwise",
             "ranked_ordinals", "ranked_distances", "operating_matches")
    out["status"] = "PASS" if (all(out[k] for k in flags) and all(rematch) and out["integrity"] == "ok"
                               and out["archive_ap_vs_result_json"] <= TOL and out["archive_ap_vs_archived_draws"]
                               <= TOL and out["max_point_difference"] <= TOL and out["max_draw_difference"] <= TOL
                               and out["ap_draws_vs_archive"] <= TOL) else "FAIL"
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Contrasts, identities and derived tables
# ---------------------------------------------------------------------------------------------------------------------


def _id(r: Any) -> tuple:
    """A registered contrast's identity; a missing epoch or views (Stage 5) is the empty string."""
    return (r.archive, r.source_job, r.comparison, r.contrast, r.head, "" if pd.isna(r.epoch) else int(r.epoch),
            "" if pd.isna(r.views) else r.views)


def contrasts_check(job: Path, contrasts: pd.DataFrame, specs: Sequence[Mapping[str, Any]],
                    keys: Sequence[str]) -> tuple[bool, str, str]:
    """Independent pairing equals the saved terms; every row rebuilt from the saved draws; AP rows equal the archive."""
    draws = {}
    for k in keys:
        with np.load(job / "partitions" / k / "draws.npz") as d:
            draws[k] = {n: d[n] for n in d.files}
    by_id = {s["id"]: s for s in specs}
    seen, worst, worst_archive, bad_terms, bad_selection = set(), 0.0, 0.0, 0, 0
    per_contrast = contrasts.groupby(["archive", "source_job", "comparison", "contrast", "head", "epoch", "views"],
                                     sort=False, dropna=False).metric.nunique()
    for r in contrasts.itertuples():
        spec = by_id[_id(r)]
        seen.add(spec["id"])
        terms = [[(int(c), k) for c, k in seed] for seed in json.loads(r.terms)]
        bad_terms += terms != spec["terms"]
        bad_selection += r.selection != spec["selection"]
        seeds = [sum(c * draws[k][r.metric] for c, k in seed) for seed in spec["terms"]]
        mean = np.mean(seeds, axis=0)
        low, high, n = c1.interval(mean[1:])
        for a, b in ((mean[0], r.estimate), (low, r.low_95), (high, r.high_95), (seeds[0][0], r.seed0),
                     (seeds[1][0], r.seed1)):
            if not (math.isnan(a) and math.isnan(b)):
                worst = max(worst, abs(a - b))
        worst = max(worst, 0.0 if n == r.defined_draws else 1.0)
        if r.metric == "ap_px2":
            got = (mean[0], seeds[0][0], seeds[1][0], low, high)
            worst_archive = max(worst_archive, max(abs(a - b) for a, b in zip(got, spec["archived"], strict=True)))
    ok = (seen == set(by_id) and bad_terms == 0 and bad_selection == 0 and worst <= 1e-12 and worst_archive <= TOL
          and per_contrast.nunique() == 1)
    return ok, (f"{len(by_id)} registered contrasts, independent pairing and selection labels, every metric row "
                "rebuilt within 1e-12, AP rows equal the archive within 1e-9"), (
        f"{len(seen)}/{len(by_id)} contrasts, {len(contrasts)} rows, metrics per contrast "
        f"{sorted(per_contrast.unique().tolist())}, terms differ {bad_terms}, selection differs {bad_selection}, "
        f"max |rebuild diff| {worst:.2e}, max |AP - archive| {worst_archive:.2e}")


def identity_check(scores: pd.DataFrame, groups: Sequence[Sequence[str]], original: pd.Series) -> tuple[bool, str, str]:
    """Fits registered as identical have equal point metrics (NaN equal); 1A:original/clean comes from the snapshot."""
    numeric = [c for c in scores.columns if c in original.index and c not in ("seed", "update")
               and pd.api.types.is_numeric_dtype(scores[c])]
    indexed = scores.set_index("key")
    worst, pairs = 0.0, 0
    for group in groups:
        values = [(original[numeric] if k == "1A:original/clean" else indexed.loc[k, numeric]).astype(float)
                  for k in group]
        for v in values[1:]:
            d = (v - values[0]).abs()[~(v.isna() & values[0].isna())]
            worst = max(worst, float(d.max()))
            pairs += 1
    return worst <= TOL, "identical fits give identical point metrics (|diff| <= 1e-9)", \
        f"{pairs} pairs over {len(numeric)} metrics, max |diff| {worst:.2e}"


def derived_tables_check(job: Path, scores: pd.DataFrame, contrasts: pd.DataFrame) -> tuple[bool, str, str]:
    """``conclusion_changes.csv`` and ``rankings.csv`` recomputed from the saved contrasts and scores."""
    group = ["archive", "source_job", "comparison", "contrast", "head", "epoch", "views", "selection"]
    focus = contrasts[contrasts.metric.isin(KEY_METRICS)]
    changed = 0
    for _, g in focus.groupby(group, sort=False, dropna=False):
        reading = g.set_index("metric").interval_vs_zero
        changed += sum(reading[m] != reading.get("ap_px2", "undefined") for m in KEY_METRICS[1:] if m in reading)
    saved = pd.read_csv(job / "conclusion_changes.csv")
    ranks = pd.read_csv(job / "rankings.csv")
    taus = []
    hs = scores[scores.archive == "head_study"]
    for (h, e), g in hs.groupby(["head", "epoch"]):
        taus.append((f"{h}/e{int(e):03d}", kendalltau(g.ap_px2, g[PRIMARY]).statistic))
    s5 = scores[scores.archive == "stage_05"]
    for (j, u), g in s5[s5.views != "pretrained"].groupby(["source_job", "update"]):
        g = pd.concat([g, s5[(s5.source_job == j) & (s5.views == "pretrained")]])
        taus.append((f"{j}/u{int(u):06d}", kendalltau(g.ap_px2, g[PRIMARY]).statistic))
    mine = dict(taus)
    # A group of one fit has no defined tau; NaN on both sides counts as equal.
    tau_diff = max(0.0 if math.isnan(mine[r.group]) and math.isnan(r.kendall_tau)
                   else abs(mine[r.group] - r.kendall_tau) for r in ranks.itertuples())
    ok = int(saved.changes.sum()) == changed and set(mine) == set(ranks.group) and tau_diff <= 1e-12
    return ok, "same number of changed readings; same groups and Kendall tau", (
        f"changed readings {changed} (saved {int(saved.changes.sum())}), {len(mine)} ranking groups "
        f"(saved {len(ranks)}), max |tau diff| {tau_diff:.2e}")


def notebook_and_figures(job: Path, given: Path, notebook: Path) -> tuple[bool, str, str]:
    """The executed notebook is clean, rendered from this job, and the Stage 1B figures were exported."""
    ok, _, observed = c1.notebook_check(notebook)
    text = json.dumps(json.loads(notebook.read_text())["cells"])
    rendered = any(f"Stage 1B evidence: {path}" in text for path in (job, given))
    missing = [f for f in FIGURES if not (job / "figures" / f"{f}.png").exists()]
    return ok and rendered and not missing, "clean notebook rendered from this job; every Stage 1B figure exported", \
        f"{observed}; rendered from this job {rendered}; missing figures {missing}"


# ---------------------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    """Run every check on one Stage 1B job folder."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("job", type=Path, help="absolute reports/v3/stage_01b/job_<id>")
    parser.add_argument("--notebook", type=Path, default=None, help="executed master notebook")
    args = parser.parse_args(argv)
    started = time.time()
    job = args.job.resolve()
    report = c1.Report()
    report.add("production package not imported", "dinoexplora_pilot" not in sys.modules, "absent", "absent"
               if "dinoexplora_pilot" not in sys.modules else "imported")
    c1.hand_cases(report)

    plan = json.loads((job / "plan.json").read_text())
    stage = json.loads((job / "stage.json").read_text())
    report.add("job engineering status", stage["engineering"] == "PASS", "PASS", stage["engineering"])
    fixtures = pd.read_csv(job / "metric_fixtures.csv")
    report.add("production metric fixtures", bool((fixtures.status == "PASS").all()) and len(fixtures) >= 90,
               "all PASS", f"{int((fixtures.status == 'PASS').sum())}/{len(fixtures)}")
    snapshot = Path(plan["base"]["snapshot"])
    report.add("pinned Stage 1A snapshot", c1.sha256(snapshot / "SHA256SUMS") == plan["base"]["sha256sums_sha256"],
               plan["base"]["sha256sums_sha256"][:16], c1.sha256(snapshot / "SHA256SUMS")[:16])

    def digests() -> tuple[bool, str, str]:
        bad, n = [], 0
        for receipt in sorted((job / "partitions").rglob("receipt.json")):
            r = json.loads(receipt.read_text())
            if r["plan_sha256"] != c1.plan_identity(plan):
                bad.append(f"{receipt.parent}: plan")
            for name, digest in r["files"].items():
                n += 1
                if c1.sha256(receipt.parent / name) != digest:
                    bad.append(str(receipt.parent / name))
        for e in pd.read_csv(job / "evidence" / "MANIFEST.csv").itertuples():
            n += 1
            if c1.sha256(Path(e.path)) != e.sha256:
                bad.append(e.path)
        return not bad, "every receipt and manifest digest matches", f"{n} files, {len(bad)} mismatches {bad[:3]}"

    report.guard("file digests", digests)
    rows = archive_rows(plan)
    expected = plan["expected"]
    n_head = sum(k.startswith("head_study/") for k in rows)
    report.add("inventory enumerated from the archive folders",
               set(rows) == set(plan["rows"]) and len(rows) == len(plan["rows"]) and n_head ==
               expected["head_study_rows"] and len(rows) - n_head == expected["stage_05_rows"],
               f"{expected['head_study_rows']} head-study + {expected['stage_05_rows']} Stage 5 fits, as planned",
               f"{n_head} + {len(rows) - n_head}; planned {len(plan['rows'])}; "
               f"same keys {set(rows) == set(plan['rows'])}")

    def base_inputs() -> tuple[bool, str, str]:
        mine = pq.read_table(job / "evidence" / "references" / "clean.parquet").to_pandas()
        base = pq.read_table(snapshot / "evidence" / "references" / "clean.parquet").to_pandas()
        same_refs = mine.equals(base)
        with np.load(plan["base"]["family_weights"]) as fw:
            w = fw["weights"]
        same_w = all(np.array_equal(np.load(Path(j) / "family_weights.npz")["weights"], w)
                     for j in plan["archives"]["stage_05"])
        checked, same_archive = set(), True
        for folder in rows.values():
            digest = c1.sha256(folder / "exports" / "head" / "references.parquet")
            if digest in checked:
                continue
            r = pq.read_table(folder / "exports" / "head" / "references.parquet").to_pandas()
            same_archive &= (len(r) == len(base) and r.frame_id.astype(str).tolist() == base.logical_id.tolist()
                             and np.array_equal(r.ref_index, base.ordinal) and np.array_equal(r["row"], base["row"])
                             and np.array_equal(r["col"], base["col"]) and np.array_equal(r.I_G, base.I_ref))
            checked.add(digest)
        return same_refs and same_w and same_archive, \
            "job references = 1A snapshot references = every archive's references; Stage 5 family draws = base", (
                f"job/snapshot {same_refs}; {len(checked)} distinct archive reference files equal {same_archive}; "
                f"family draws {same_w}")

    report.guard("references and family draws", base_inputs)
    with np.load(plan["base"]["family_weights"]) as fw:
        families, weights = [str(f) for f in fw["families"]], fw["weights"].astype(np.float64)
    scores = pd.read_csv(job / "scores.csv")
    shared = shared_inputs(job, families, weights)
    results = []
    for i, (key, folder) in enumerate(rows.items()):
        print(f"[{i + 1}/{len(rows)}] {key}", flush=True)
        try:
            results.append(fit_check(job, key, folder, shared, scores.set_index("key").loc[key]))
        except Exception as error:  # noqa: BLE001 - a broken fit is a FAIL row, the rest still run
            results.append({"key": key, "status": "FAIL", "error": f"{type(error).__name__}: {error}"})
    table = pd.DataFrame(results)
    out = job / "independent_check"
    out.mkdir(exist_ok=True)
    table.to_csv(out / "partitions.csv", index=False)
    passed = int((table.status == "PASS").sum())
    report.add("every fit: archive parity, integrity, reconstruction, rematch", passed == len(rows),
               f"{len(rows)}/{len(rows)}", f"{passed}/{len(table)}; see independent_check/partitions.csv")
    contrasts = pd.read_csv(job / "contrasts.csv")
    specs = registered(plan, rows)
    report.add("registered contrast count", len(specs) == expected["head_study_contrasts"] +
               expected["stage_05_contrasts"], f"{expected['head_study_contrasts']} + {expected['stage_05_contrasts']}",
               f"{len(specs)}")
    report.guard("contrasts: pairing, rebuild, archive AP", lambda: contrasts_check(job, contrasts, specs, list(rows)))
    original = pd.read_csv(snapshot / "scores.csv").query("model == 'original' and condition == 'clean'").iloc[0]
    report.guard("identities", lambda: identity_check(scores, plan["identities"], original))
    gap = max((scores["irap_px2__raw_pooled__equal"] - scores.ap_px2).abs().max(),
              (scores["wrecall_op_px2__raw_pooled__equal"] - scores.recall_op_px2).abs().max())
    report.add("raw equal-weight IR-AP = AP and R_I = recall", gap <= TOL, "|diff| <= 1e-9", f"{gap:.2e}")
    report.guard("conclusion changes and rankings", lambda: derived_tables_check(job, scores, contrasts))
    if args.notebook is not None:
        report.guard("executed notebook and figures", lambda: notebook_and_figures(job, args.job, args.notebook))
    report.add("production package still not imported", "dinoexplora_pilot" not in sys.modules, "absent",
               "absent" if "dinoexplora_pilot" not in sys.modules else "imported")
    checks = pd.DataFrame(report.rows)
    checks.to_csv(out / "checks.csv", index=False)
    ok = bool((checks.status == "PASS").all())
    (out / "summary.json").write_text(json.dumps({
        "status": "PASS" if ok else "FAIL", "job": str(job), "checks": len(checks),
        "failed": checks[checks.status != "PASS"].check.tolist(), "seconds": round(time.time() - started, 1),
        "python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__}, indent=2) + "\n")
    print(f"independent check {'PASS' if ok else 'FAIL'} in {time.time() - started:.0f} s", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
