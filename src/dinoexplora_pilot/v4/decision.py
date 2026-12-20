"""The single V4 decision table: aggregation, paired family bootstrap, contrasts, sensitivity and decision rules.

Aggregation order (brief): frame S -> equal-weight mean over frames within each (family, condition) -> physical
composite per family (mean of the two defocus signs, then defocus, astigmatism and convergence x1.05 equally) ->
equal-weight families. Trained arms average their two seeds' family values; the seven-family budget also averages
the three panels. Operating-point ratios (recall, precision, weak recall, ...) are pooled within each family and
condition and then follow the same path, so every such endpoint is a mean of family values. IR-AP and AP pool the
ranked events of all families and are recomputed for every resample with family multiplicities.

Uncertainty: 2,000 common resamples of whole development families (``numpy.random.default_rng(seed).integers(0, F,
(2000, F))`` -> multiplicities), shared by every endpoint and contrast; paired 95% percentile intervals.

.. code-block:: python

    tables, decision = decide(scores, events, dev, cfg, encoders)
"""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from dinoexplora_pilot.v4.common import require

S_COLUMNS = ("S", "S_d1", "S_d4", "S_root4", "S_scaled")
RATIOS = {"recall": ("tp", "n_ref"), "precision": ("tp", "n_pred"), "weak_recall": ("weak_tp", "weak_n"),
          "mid_recall": ("mid_tp", "mid_n"), "strong_recall": ("strong_tp", "strong_n"),
          "ov_none_recall": ("ov_none_tp", "ov_none_n"), "ov_low_recall": ("ov_low_tp", "ov_low_n"),
          "ov_high_recall": ("ov_high_tp", "ov_high_n")}
COUNTS = ("tp", "fp", "fn", "n_ref", "n_pred", "pred_mass", "ref_mass", "sq_err_sum", "strength_abs_err_sum",
          "pred_zero_strength")
CONTRASTS = (("M1-M0 @21", ("M1", "21"), ("M0", "21")), ("M1-M2 @21", ("M1", "21"), ("M2", "21")),
             ("M1-M3 @21", ("M1", "21"), ("M3", "21")), ("M1-M4 @21", ("M1", "21"), ("M4", "21")),
             ("M1-M0 @7", ("M1", "7"), ("M0", "7")), ("M1@7 - M0@21", ("M1", "7"), ("M0", "21")))


def multiplicities(n_families: int, draws: int, seed: int) -> np.ndarray:
    """``(draws, F)`` family multiplicities of the common bootstrap.

    .. code-block:: python

        m = multiplicities(7, 2000, 20261221)
    """
    idx = np.random.default_rng(int(seed)).integers(0, n_families, size=(int(draws), n_families))
    return np.stack([np.bincount(r, minlength=n_families) for r in idx]).astype(np.float64)


def valid_frames(scores: pd.DataFrame) -> pd.Series:
    """Frames that enter S: status ``ok``, ``reference_empty`` or ``prediction_empty`` (both-empty excluded; zero-mass
    nonempty lists flagged and excluded).

    .. code-block:: python

        scores[valid_frames(scores)]
    """
    return scores.S_status.isin(["ok", "reference_empty", "prediction_empty"]) & np.isfinite(scores.S)


def family_values(scores: pd.DataFrame, dev: pd.DataFrame) -> pd.DataFrame:
    """Per (encoder, panel, condition, family): frame-mean S variants and pooled operating ratios.

    .. code-block:: python

        fam = family_values(scores, pop.dev)
    """
    s = scores.copy()
    s["family_id"] = dev.family_id.to_numpy()[s.frame.to_numpy()]
    s["valid"] = valid_frames(s)
    keys = ["encoder", "panel", "condition", "family_id"]
    g = s[s.valid].groupby(keys)
    out = g[list(S_COLUMNS)].mean()
    out["frames_scored"] = g.size()
    flags = s.groupby(keys).agg(frames=("frame", "size"), both_empty=("S_status", lambda x: int((x == "both_empty")
                                                                                                    .sum())),
                                zero_mass=("S_status", lambda x: int((x == "zero_mass").sum())))
    sums = s.groupby(keys)[[c for c in {*COUNTS, *[v for p in RATIOS.values() for v in p]} if c in s]].sum()
    out = flags.join(out).join(sums)
    for name, (num, den) in RATIOS.items():
        out[name] = out[num] / out[den].where(out[den] > 0)
    out["matched_rmse_px"] = np.sqrt(out.sq_err_sum / out.tp.where(out.tp > 0))
    out["strength_mae"] = out.strength_abs_err_sum / out.tp.where(out.tp > 0)
    out["missing"], out["extra"] = out.fn, out.fp
    out["hit_rate"] = out.tp / out.n_pred.where(out.n_pred > 0)
    out["mass_ratio"] = out.pred_mass / out.ref_mass.where(out.ref_mass > 0)
    return out.reset_index()


ENDPOINTS = (*S_COLUMNS, *RATIOS, "matched_rmse_px", "strength_mae", "mass_ratio")


def composite(fam: pd.DataFrame, weights: Mapping[str, float]) -> pd.DataFrame:
    """Add the physical composite condition (weighted mean of the four optical roles per family).

    .. code-block:: python

        composite(fam, cfg["evaluation"]["physical_weights"])
    """
    keys = ["encoder", "panel", "family_id"]
    parts = fam[fam.condition.isin(list(weights))]
    w = parts.condition.map(weights)
    cols = [c for c in ENDPOINTS if c in fam]
    weighted = parts[cols].mul(w, axis=0)
    comp = weighted.assign(**{k: parts[k] for k in keys}).groupby(keys)[cols].sum(min_count=1)
    coverage = parts.groupby(keys).condition.nunique()
    comp = comp[coverage.reindex(comp.index) == len(weights)]
    return pd.concat([fam, comp.reset_index().assign(condition="physical")], ignore_index=True)


def arm_values(fam: pd.DataFrame, seeds: Sequence[int], panels7: Sequence[str]) -> pd.DataFrame:
    """Per (arm, budget, condition, family): M0 as is; M1-M4 averaged over seeds; budget 7 averaged over panels.

    .. code-block:: python

        arms = arm_values(fam, [0, 1], ["7_P0", "7_P1", "7_P2"])
    """
    f = fam.copy()
    f["arm"] = f.encoder.str.split("_s").str[0]
    f["budget"] = np.where(f.panel == "21", "21", np.where(f.panel.isin(list(panels7)), "7", "other"))
    cols = [c for c in ENDPOINTS if c in f]
    # Seeds first (within panel), then panels.
    per_panel = f.groupby(["arm", "budget", "panel", "condition", "family_id"])[cols].mean()
    n_seeds = f.groupby(["arm", "budget", "panel", "condition", "family_id"]).encoder.nunique()
    per_panel["n_encoders"] = n_seeds
    arms = per_panel.groupby(["arm", "budget", "condition", "family_id"])[cols].mean()
    arms["n_panels"] = per_panel.groupby(["arm", "budget", "condition", "family_id"]).size()
    return arms.reset_index()


def interval(values: np.ndarray, m: np.ndarray) -> tuple[float, float, float]:
    """Point estimate (equal family weights) and paired 95% percentile interval of a family-value vector.

    .. code-block:: python

        interval(delta_by_family, m)
    """
    v = np.asarray(values, np.float64)
    ok = np.isfinite(v)
    if not ok.any():
        return float("nan"), float("nan"), float("nan")
    mm = m[:, ok]
    draws = (mm @ v[ok]) / np.where(mm.sum(1) > 0, mm.sum(1), np.nan)
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return float(v[ok].mean()), float(lo), float(hi)


def contrast_table(arms: pd.DataFrame, families: Sequence[str], m: np.ndarray, conditions: Sequence[str]
                   ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Every contrast x condition x endpoint: estimate and interval; per-family differences; leave-one-family-out.

    .. code-block:: python

        table, per_family, lofo = contrast_table(arms, families, m, ["physical", "clean"])
    """
    rows, fam_rows, lofo_rows = [], [], []
    idx = arms.set_index(["arm", "budget", "condition", "family_id"])
    for label, a, b in CONTRASTS:
        for cond in conditions:
            for ep in ENDPOINTS:
                if ep not in idx:
                    continue
                try:
                    va = idx.loc[(a[0], a[1], cond)][ep].reindex(families).to_numpy(np.float64)
                    vb = idx.loc[(b[0], b[1], cond)][ep].reindex(families).to_numpy(np.float64)
                except KeyError:
                    continue
                d = va - vb
                est, lo, hi = interval(d, m)
                ea, _, _ = interval(va, m)
                eb, _, _ = interval(vb, m)
                rows.append({"contrast": label, "condition": cond, "endpoint": ep, "a": ea, "b": eb, "delta": est,
                             "lo": lo, "hi": hi, "families": int(np.isfinite(d).sum()),
                             "resolved": bool(np.isfinite(lo) and (lo > 0 or hi < 0))})
                if ep in ("S", "weak_recall") and cond in ("physical", "clean", "nominal_counted"):
                    for f, x in zip(families, d, strict=True):
                        fam_rows.append({"contrast": label, "condition": cond, "endpoint": ep, "family_id": f,
                                         "delta": x})
                    for k, f in enumerate(families):
                        keep = np.ones(len(d), bool)
                        keep[k] = False
                        lofo_rows.append({"contrast": label, "condition": cond, "endpoint": ep, "left_out": f,
                                          "delta": float(np.nanmean(d[keep]))})
    return pd.DataFrame(rows), pd.DataFrame(fam_rows), pd.DataFrame(lofo_rows)


def ranked_table(events: Mapping[str, Mapping[str, np.ndarray]], scores: pd.DataFrame, dev: pd.DataFrame,
                 families: Sequence[str], m: np.ndarray, weights: Mapping[str, float], seeds: Sequence[int],
                 panels7: Sequence[str]) -> pd.DataFrame:
    """IR-AP and AP per (encoder, panel, condition) for the point estimate (row 0) and every resample, then arm
    aggregation, composite and the contrasts' intervals.

    ``events[encoder]`` maps ``"<panel>|<condition>|<field>"`` to arrays (``frame``, ``score``, ``tp``, ``frac``).

    .. code-block:: python

        ranked = ranked_table(events, scores, pop.dev, families, m, weights, [0, 1], panels7)
    """
    from dinoexplora_pilot.v4.metrics import ranked_draws

    fam_index = {f: i for i, f in enumerate(families)}
    frame_family = dev.family_id.map(fam_index).to_numpy()
    mult = np.vstack([np.ones((1, len(families))), m])
    values: dict[tuple[str, str, str], dict[str, np.ndarray]] = {}
    for enc, ev in events.items():
        sub = scores[scores.encoder == enc]
        for (panel, cond), part in sub.groupby(["panel", "condition"]):
            key = f"{panel}|{cond}"
            frames = part.sort_values("frame")
            eligible = (frames.ref_mass > 0).to_numpy()
            refs = frames.n_ref.to_numpy()
            fr = ev[f"{key}|frame"]
            require(np.all(np.diff(fr) >= 0), "ranked events must be stored in frame order")
            bounds = np.searchsorted(fr, np.arange(len(frames) + 1))
            per_frame = [{"score": ev[f"{key}|score"][bounds[i]:bounds[i + 1]],
                          "tp": ev[f"{key}|tp"][bounds[i]:bounds[i + 1]].astype(bool),
                          "frac": ev[f"{key}|frac"][bounds[i]:bounds[i + 1]]} for i in range(len(frames))]
            values[(enc, panel, cond)] = ranked_draws(per_frame, frame_family, eligible, refs, len(families), mult)

    def arm_series(arm: str, budget: str, cond: str, metric: str) -> np.ndarray | None:
        encs = ["M0"] if arm == "M0" else [f"{arm}_s{s}" for s in seeds]
        panels = ["21"] if budget == "21" else list(panels7)
        conds = [cond] if cond != "physical" else list(weights)
        acc = []
        for e in encs:
            per_panel = []
            for p in panels:
                if cond == "physical":
                    parts = [values.get((e, p, c)) for c in conds]
                    if any(x is None for x in parts):
                        return None
                    per_panel.append(sum(weights[c] * parts[i][metric] for i, c in enumerate(conds)))
                else:
                    x = values.get((e, p, cond))
                    if x is None:
                        return None
                    per_panel.append(x[metric])
            acc.append(np.mean(per_panel, axis=0))
        return np.mean(acc, axis=0)

    rows = []
    for label, a, b in CONTRASTS:
        for cond in ["physical", "clean", "nominal_counted", *weights]:
            for metric in ("irap", "ap", "final_recall"):
                va, vb = arm_series(*a, cond, metric), arm_series(*b, cond, metric)
                if va is None or vb is None:
                    continue
                d = va - vb
                lo, hi = np.nanpercentile(d[1:], [2.5, 97.5])
                rows.append({"contrast": label, "condition": cond, "endpoint": metric, "a": va[0], "b": vb[0],
                             "delta": d[0], "lo": lo, "hi": hi, "families": len(families),
                             "resolved": bool(lo > 0 or hi < 0)})
    return pd.DataFrame(rows)


def representation_contrast(preds: pd.DataFrame, families: Sequence[str], m: np.ndarray, seeds: Sequence[int],
                            condition: str = "clean", feature_set: str = "b234") -> pd.DataFrame:
    """Offset R2 (mean of row and column, about the resampled test mean) and 2-D RMSE of the primary probe for every
    encoder; M1 (seed mean) minus M0 with family-bootstrap intervals.

    .. code-block:: python

        representation_contrast(preds, families, m, [0, 1])
    """
    p = preds[(preds.subset == "A") & (preds.feature_set == feature_set) & (preds.condition == condition)
              & preds.y_off_row.notna()]
    mult = np.vstack([np.ones((1, len(families))), m])

    def stats(enc: str) -> dict[str, np.ndarray] | None:
        e = p[p.encoder == enc]
        if e.empty:
            return None
        out = {}
        g = e.groupby("family_id")
        n = g.size().reindex(families).fillna(0).to_numpy()
        d2 = g.apply(lambda x: float(((x.y_off_row - x.p_off_row) ** 2 + (x.y_off_col - x.p_off_col) ** 2).sum()))
        d2 = d2.reindex(families).fillna(0).to_numpy()
        r2 = []
        for col in ("off_row", "off_col"):
            s1 = g[f"y_{col}"].sum().reindex(families).fillna(0).to_numpy()
            s2 = g.apply(lambda x, c=col: float((x[f"y_{c}"] ** 2).sum())).reindex(families).fillna(0).to_numpy()
            sse = g.apply(lambda x, c=col: float(((x[f"y_{c}"] - x[f"p_{c}"]) ** 2).sum())).reindex(families) \
                .fillna(0).to_numpy()
            nn = mult @ n
            sst = mult @ s2 - (mult @ s1) ** 2 / nn
            r2.append(1 - (mult @ sse) / sst)
        out["offset_r2"] = np.mean(r2, axis=0)
        out["offset_rmse_px"] = np.sqrt((mult @ d2) / (mult @ n))
        return out

    m0 = stats("M0")
    m1s = [stats(f"M1_s{s}") for s in seeds]
    rows = []
    if m0 is None or any(x is None for x in m1s):
        return pd.DataFrame(rows)
    for metric in ("offset_r2", "offset_rmse_px"):
        m1 = np.mean([x[metric] for x in m1s], axis=0)
        d = m1 - m0[metric]
        rel = d / m0[metric]
        lo, hi = np.nanpercentile(d[1:], [2.5, 97.5])
        rlo, rhi = np.nanpercentile(rel[1:], [2.5, 97.5])
        rows.append({"endpoint": metric, "condition": condition, "feature_set": feature_set, "M0": m0[metric][0],
                     "M1": m1[0], "delta": d[0], "lo": lo, "hi": hi, "relative": rel[0], "rel_lo": rlo,
                     "rel_hi": rhi})
    return pd.DataFrame(rows)


def verdict(table: pd.DataFrame, ranked: pd.DataFrame, rep: pd.DataFrame, thresholds: Mapping[str, float],
            integrity: Mapping[str, Any]) -> dict[str, Any]:
    """Apply the pre-registered decision rules (module docstring of the brief) to the primary contrast.

    .. code-block:: python

        verdict(table, ranked, rep, cfg["decision"], integrity)
    """
    def get(t: pd.DataFrame, contrast: str, cond: str, ep: str) -> dict[str, Any] | None:
        r = t[(t.contrast == contrast) & (t.condition == cond) & (t.endpoint == ep)] if not t.empty else t
        return None if r is None or r.empty else r.iloc[0].to_dict()

    primary = get(table, "M1-M0 @21", "physical", "S")
    weak = get(table, "M1-M0 @21", "physical", "weak_recall")
    out: dict[str, Any] = {"primary": primary, "weak_recall": weak, "integrity": dict(integrity)}
    problems = [k for k, v in integrity.items() if v is not True]
    if primary is None or weak is None or problems or not np.isfinite(primary["lo"]):
        out["verdict"] = "incomplete"
        out["reason"] = f"missing endpoints or failed integrity checks: {problems or 'primary or weak recall absent'}"
        return out
    d, lo, hi = primary["delta"], primary["lo"], primary["hi"]
    if d >= thresholds["primary_delta"] and lo > 0 and weak["lo"] >= thresholds["weak_guard"]:
        out["verdict"] = "promising"
    elif hi < thresholds["primary_delta"]:
        out["verdict"] = "useful gain excluded"
    else:
        out["verdict"] = "inconclusive"
    out["harm"] = bool(hi < 0)
    out["weak_harm"] = bool(weak["hi"] < 0)
    out["interval_clears_threshold"] = bool(lo >= thresholds["primary_delta"])
    out["components"] = {}
    for label in ("M1-M2 @21", "M1-M3 @21", "M1-M4 @21", "M1-M0 @7", "M1@7 - M0@21"):
        r = get(table, label, "physical", "S")
        if r is not None:
            out["components"][label] = {"delta": r["delta"], "lo": r["lo"], "hi": r["hi"],
                                        "status": "resolved" if r["resolved"] else "unresolved"}
    irap = get(ranked, "M1-M0 @21", "physical", "irap")
    out["supporting"] = {"irap": irap, "irap_reaches": bool(irap is not None and irap["delta"]
                                                            >= thresholds["irap_support"])}
    if not rep.empty:
        r2 = rep[rep.endpoint == "offset_r2"].iloc[0].to_dict()
        rmse = rep[rep.endpoint == "offset_rmse_px"].iloc[0].to_dict()
        out["supporting"] |= {"offset_r2": r2, "offset_r2_reaches": bool(r2["delta"] >= thresholds["r2_support"]),
                              "offset_rmse": rmse,
                              "offset_rmse_reaches": bool(-rmse["relative"] >= thresholds["rmse_support"])}
    return out


def matrix_coverage(scores: pd.DataFrame, encoders: Sequence[str], panels: Sequence[str],
                    conditions: Sequence[str], n_frames: int) -> dict[str, Any]:
    """Exact matrix check: every encoder x panel x condition holds every development frame once.

    .. code-block:: python

        matrix_coverage(scores, encoders, ["21", "7_P0", "7_P1", "7_P2"], conditions, 525)
    """
    counts = scores.groupby(["encoder", "panel", "condition"]).frame.agg(["size", "nunique"])
    expected = pd.MultiIndex.from_product([encoders, panels, conditions], names=["encoder", "panel", "condition"])
    missing = [list(k) for k in expected if k not in counts.index]
    bad = counts[(counts["size"] != n_frames) | (counts["nunique"] != n_frames)]
    return {"expected_cells": len(expected), "present_cells": len(counts), "missing": missing,
            "wrong_counts": bad.reset_index().values.tolist(), "complete": not missing and bad.empty}


def decide(scores: pd.DataFrame, events: Mapping[str, Mapping[str, np.ndarray]], preds: pd.DataFrame,
           dev: pd.DataFrame, cfg: Mapping[str, Any], encoders: Sequence[str]) -> tuple[dict[str, pd.DataFrame],
                                                                                         dict[str, Any]]:
    """All tables and the decision record.

    .. code-block:: python

        tables, decision = decide(scores, events, preds, pop.dev, cfg, encoder_names(cfg))
    """
    ev, dec = cfg["evaluation"], cfg["decision"]
    families = sorted(dev.family_id.unique())
    panels7 = list(cfg["head"]["panels"])
    m = multiplicities(len(families), int(ev["bootstrap"]["draws"]), int(ev["bootstrap"]["seed"]))
    coverage = matrix_coverage(scores, encoders, ["21", *panels7], ev["conditions"], len(dev))
    invalid = scores[~valid_frames(scores) & (scores.S_status != "both_empty")]
    fam = composite(family_values(scores, dev), ev["physical_weights"])
    arms = arm_values(fam, cfg["ssl"]["seeds"], panels7)
    conds = ["physical", *ev["conditions"]]
    table, per_family, lofo = contrast_table(arms, families, m, conds)
    ranked = ranked_table(events, scores, dev, families, m, ev["physical_weights"], cfg["ssl"]["seeds"], panels7)
    rep = representation_contrast(preds, families, m, cfg["ssl"]["seeds"])
    # Breakdown by nominal angle (S and high-overlap recall) for M1-M0 at 21 families.
    by_alpha = []
    s2 = scores.assign(alpha=dev.nominal_alpha_mrad.to_numpy()[scores.frame.to_numpy()])
    for alpha, part in s2.groupby("alpha"):
        sub_dev = dev[dev.nominal_alpha_mrad == alpha]
        f2 = composite(family_values(part, dev), ev["physical_weights"])
        a2 = arm_values(f2, cfg["ssl"]["seeds"], panels7)
        t2, _, _ = contrast_table(a2, sorted(sub_dev.family_id.unique()), m, ["physical", "clean",
                                                                              "nominal_counted"])
        by_alpha.append(t2[t2.endpoint.isin(["S", "recall", "weak_recall", "ov_high_recall", "ov_low_recall",
                                             "ov_none_recall"])].assign(alpha=alpha))
    integrity = {"matrix_complete": coverage["complete"],
                 "no_invalid_scores": bool(invalid.S_status.isin(["zero_mass"]).sum() == 0
                                           and np.isfinite(scores.S[valid_frames(scores)]).all())}
    decision = verdict(table, ranked, rep, dec, integrity)
    decision |= {"coverage": coverage, "families": families, "bootstrap": {
        "draws": int(ev["bootstrap"]["draws"]), "seed": int(ev["bootstrap"]["seed"]),
        "scheme": "numpy.random.default_rng(seed).integers(0, F, size=(draws, F)); multiplicities by bincount; "
                  "paired percentile 2.5/97.5"},
        "excluded_frames": {"both_empty": int((scores.S_status == "both_empty").sum()),
                            "zero_mass_flagged": int((scores.S_status == "zero_mass").sum())}}
    tables = {"family_values": fam, "arm_values": arms, "contrasts": table, "per_family": per_family, "lofo": lofo,
              "ranked_contrasts": ranked, "representation_contrast": rep,
              "by_alpha": pd.concat(by_alpha, ignore_index=True) if by_alpha else pd.DataFrame()}
    require(isinstance(decision["verdict"], str), "no verdict")
    return tables, decision
