"""Round A pooled scores, practical operating points, and paired development decisions."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dinoexplora_pilot.detection import match_centers, ranked_matches
from dinoexplora_pilot.v3 import metrics, stage03b
from dinoexplora_pilot.v3 import replay03c as replay
from dinoexplora_pilot.v3.common import require
from dinoexplora_pilot.v3.stage02 import interval, split_frames

IR = "irap_px2__frame_balanced__linear"
AP = "ap_px2"
WEAK = "recall_weakest_group_op_px2"
WREC = "wrecall_op_px2__frame_balanced__linear"
WEIGHTS = {"defocus_p_B": 1 / 6, "defocus_m_C": 1 / 6, "astig_D": 1 / 3, "alpha105_E": 1 / 3}
CONDITIONS = ("clean", "nominal_counted", *WEIGHTS)
CAPS = (25, 50, 100)
MODELS = stage03b.MODELS


def score_partition(task: Mapping[str, Any]) -> list[Path]:
    """Rematch the saved decoded coordinates using V3's two-pixel protocol.

    .. code-block:: python

        files = score_partition(task)
    """
    folder = Path(task["folder"])
    folder.mkdir(parents=True, exist_ok=True)
    frames = pd.read_parquet(task["frames"])
    refs = pd.read_parquet(task["refs"])
    cand = pd.read_parquet(task["candidates"])
    fam = frames.family_index.to_numpy(int)
    rf = refs.frame_index.to_numpy(int)
    rc = refs[["row", "col"]].to_numpy(float)
    strength = refs.I_ref.to_numpy(float)
    frame = cand.frame_index.to_numpy(int)
    xy = cand[["row", "col"]].to_numpy(float)
    score = cand.score.to_numpy(float)
    er = split_frames(frame, len(fam))
    rr = split_frames(rf, len(fam))
    detailed = task["detailed"]
    m = task["multiplicity"] if detailed else np.ones((1, 7))
    n_primary = np.zeros(len(fam), int)
    op, ref = [], np.full(len(cand), -1, int)
    dist = np.full(len(cand), np.nan)
    for i, (e, r) in enumerate(zip(er, rr, strict=True)):
        require(
            np.all(np.diff(score[e]) <= 0) and np.isfinite(xy[e]).all() and np.isfinite(score[e]).all(),
            "invalid ranked candidates",
        )
        ri, dist[e] = ranked_matches(xy[e], rc[r], 2.0)
        ref[e] = np.where(ri >= 0, ri + r.start, -1)
        if detailed:
            n_primary[i] = np.sum(score[e] >= 0.5)
            op.append(match_centers(xy[e][: n_primary[i]], rc[r], 2.0)[1] + r.start)
    w = metrics.reference_weights(strength, rf, fam, 7, replay.PRIMARY_ESTIMAND)
    hit = ref >= 0
    paths = [folder / "scores.npz"]
    if detailed:
        strata = metrics.strength_strata(strength, rf, 10, replay.Settings().relative_edges, 0.10, 0.75)
        require(
            np.array_equal(strata.weakest, refs.weakest_group)
            and np.array_equal(strata.strongest, refs.strongest_group),
            "reference rank strata differ from 1A",
        )
        scores = replay.parity_metrics(score, frame, ref, np.concatenate(op), n_primary, rf, strength, fam, m, strata)
        scores = {k: scores[k] for k in (IR, AP, WEAK, WREC)}
        found = np.full(len(refs), np.nan)
        error = found.copy()
        found[ref[hit]], error[ref[hit]] = score[hit], dist[hit]
        # Unrequested proposal-generation categories are unused. Leave their input undefined.

        cells = replay.Cells.build(
            {"frame": frame, "score": score, "ref": ref, "dist": dist},
            {
                "frame": rf,
                "weight": w.weight,
                "weak": strata.weakest,
                "strong": strata.strongest,
                "s_found": found,
                "s_near": np.full_like(found, np.nan),
            },
            fam,
            frames.nominal_alpha_mrad.to_numpy(),
        )
        caps = cells.cap(m, CAPS)
        for j, b in enumerate(CAPS):
            threshold = caps["threshold"][:, j]
            values = cells.evaluate(threshold, m)
            np.testing.assert_allclose(values["fp_per_frame"], caps["fp_per_frame"][:, j], atol=1e-9, rtol=0)
            exhausted = caps["exhausted"][:, j]
            require(
                np.all(values["fp_per_frame"] <= b + 1e-12)
                and np.all((exhausted > 0) | (caps["next_fp_per_frame"][:, j] > b)),
                "invalid tied FP cap",
            )
            for key in ("wrecall", "recall_weak", "recall_strong", "precision", "fp_per_frame"):
                scores[f"B{b}_{key}"] = values[key]
            scores[f"B{b}_threshold"] = threshold
            scores[f"B{b}_exhausted"] = exhausted
        np.savez_compressed(folder / "hits.npz", found=found.astype(np.float32), error=error, family=fam[rf])
        # Minimal event evidence for an independent estimator, with candidate coordinates for rematch samples.
        np.savez_compressed(
            folder / "events.npz",
            frame=frame.astype(np.int16),
            score=score.astype(np.float32),
            ref=ref.astype(np.int32),
            xy=xy.astype(np.float32),
            op=np.concatenate(op).astype(np.int32),
        )
        paths.extend([folder / "events.npz", folder / "hits.npz"])
        if task.get("archived"):
            events = pd.read_parquet(task["archived_events"], columns=["frame_index", "rank", "ref_px2", "dist_px2"])
            np.testing.assert_array_equal(frame, events.frame_index)
            np.testing.assert_array_equal(cand["rank"], events["rank"])
            np.testing.assert_array_equal(ref, events.ref_px2)
            np.testing.assert_array_equal(dist.astype(np.float32), events.dist_px2)
            matched = pd.read_parquet(task["archived_matches"], columns=["protocol", "ref"])
            np.testing.assert_array_equal(
                np.sort(np.concatenate(op)), np.sort(matched.loc[matched.protocol == "op_px2", "ref"])
            )
            with np.load(task["archived"]) as old:
                for key in (IR, AP, WEAK, WREC):
                    np.testing.assert_allclose(scores[key][:2001], old[key], rtol=0, atol=1e-9)
                    scores[key][:2001] = old[key]
    else:
        levels = metrics.RankedLevels(
            score, hit, fam[frame], 7, {"ir": replay.gather(w.weight, ref)}, {"ir": w.family_total}
        )
        scores = {IR: levels.evaluate(m)["irap__ir"]}
    np.savez(folder / "scores.npz", **scores)
    return paths


def summary(d: np.ndarray) -> dict[str, Any]:
    """Record the point, percentile interval and all seven single-family effects.

    .. code-block:: python

        summary(paired_draws)
    """
    require(d.shape == (2008,), "expected point, 2000 draws and seven families")
    return {**interval(d, 2000), "families": d[2001:].tolist()}


def effect(cells: np.ndarray) -> dict[str, Any]:
    """Average the paired seed and panel differences within each common family draw.

    .. code-block:: python

        effect(seed_panel_differences)
    """
    require(cells.ndim == 3 and cells.shape[1:] == (2, 2008), "invalid pairing")
    return {
        **summary(cells.mean(axis=(0, 1))),
        "seeds": cells[:, :, 0].mean(axis=0).tolist(),
        "panels": cells[:, :, 0].mean(axis=1).tolist(),
    }


def guards(rows: Mapping[str, Any], matched: bool) -> bool:
    """Apply the original operating-point guards and matched B50 weak-recall veto.

    .. code-block:: python

        guards(contrast, matched=True)
    """
    return bool(
        rows[AP]["low_95"] > -0.010
        and rows[WEAK]["low_95"] > -0.03
        and rows["B50_recall_weak"]["high_95"] >= 0
        and matched
    )


def screen(rows: Mapping[str, Any], matched: bool) -> str:
    """Apply the prospective equal-label screen after validating its evidence.

    .. code-block:: python

        screen(contrast, matched=True)
    """
    for key in (IR, AP, WEAK, "B50_recall_weak"):
        r = rows[key]
        require(
            r["defined_draws"] == 2000
            and np.isfinite(
                [r["estimate"], r["low_95"], r["high_95"], *r["seeds"], *r["panels"], *r["families"]]
            ).all(),
            "invalid decision evidence",
        )
    r = rows[IR]
    if r["high_95"] < 0.010:
        return "USEFUL_TARGET_EXCLUDED"
    if (
        r["estimate"] >= 0.010
        and r["low_95"] > 0
        and min(r["seeds"]) > 0
        and sum(p > 0 for p in r["panels"]) >= 2
        and guards(rows, matched)
    ):
        return "WIN"
    return "INCONCLUSIVE"


def exit_rule(physical: str, poisson: str, spatial: Mapping[str, Any]) -> str:
    """Apply the two-round stopping rule to a valid Round A.

    .. code-block:: python

        exit_rule(primary, secondary, spatial)
    """
    eligible = []
    for arm in ("original", "physical"):
        for key in ("M0", "gap"):
            r = spatial[arm][key]
            require(r["defined_draws"] == 2000 and np.isfinite(r["low_95"]), "invalid spatial evidence")
            eligible.append(r["low_95"] > 0)
    if "WIN" in (physical, poisson):
        return "STOP_WIN"
    return "B_ELIGIBLE_REQUIRES_PI" if all(eligible) else "STOP"


def spatial_summary(table: pd.DataFrame, m: np.ndarray) -> tuple[dict[str, Any], pd.DataFrame]:
    """Pool counts by family, then average directions, angles and paired seeds.

    .. code-block:: python

        decision, rows = spatial_summary(frame_counts, family_draws)
    """
    rows, draws = [], {}
    for (model, k, axis, angle), group in table.groupby(["model", "k", "axis", "angle"]):
        totals = group.groupby("family").sum(numeric_only=True).reindex(range(7), fill_value=0)
        for name, num, den in (
            ("recall", "found", "refs"),
            ("donor_recall", "donor", "refs"),
            ("retention", "retained", "baseline"),
            ("donor_retention", "donor_retained", "baseline"),
        ):
            d = metrics.ratio_draws(totals[num].to_numpy(), totals[den].to_numpy(), m)
            rows.append(
                dict(
                    model=model,
                    k=k,
                    axis=axis,
                    angle=angle,
                    metric=name,
                    numerator=int(totals[num].sum()),
                    denominator=int(totals[den].sum()),
                    shortfalls=int((group.candidates < 100).sum()),
                    donor_shortfalls=int((group.donor_candidates < 100).sum()),
                    **summary(d),
                )
            )
            draws[model, k, axis, angle, name] = d
    # Directional ratios have equal weight even when their retention denominators differ.
    directions = pd.DataFrame(rows)
    for (model, magnitude, angle, name), group in directions.groupby(["model", directions.k.abs(), "angle", "metric"]):
        d = np.mean([draws[model, r.k, r.axis, angle, name] for r in group.itertuples()], axis=0)
        rows.append(
            dict(
                model=model,
                k=magnitude,
                axis="mean_directions",
                angle=angle,
                metric=name,
                numerator=int(group.numerator.sum()),
                denominator=int(group.denominator.sum()),
                shortfalls=int(group.shortfalls.sum()),
                donor_shortfalls=int(group.donor_shortfalls.sum()),
                **summary(d),
            )
        )
    arms = {}
    for arm in ("original", "physical", "poisson_only"):
        arms[arm] = {}
        for angle in (1, 2, 4, "all"):
            angles = (1, 2, 4) if angle == "all" else (angle,)
            margins = {}
            for mag in (0, 6, 16):
                values = []
                for model in dict.fromkeys(stage03b.members(arm)):
                    for a in angles:
                        for k, ax in [(0, 0)] if mag == 0 else [(s * mag, ax) for s in (-1, 1) for ax in (0, 1)]:
                            values.append(draws[model, k, ax, a, "recall"] - draws[model, k, ax, a, "donor_recall"])
                margins[f"M{mag}"] = np.mean(values, axis=0)
            margins["gap"] = margins["M16"] - margins["M6"]
            reading = {key: summary(d) for key, d in margins.items()}
            if angle == "all":
                arms[arm].update(reading)
            else:
                arms[arm][str(angle)] = reading
    return arms, pd.DataFrame(rows)


def comparisons(
    out: Path, matrix: pd.DataFrame, m: np.ndarray, history: Mapping[str, Any], spatial: Mapping[str, Any]
) -> tuple[dict[str, Any], dict[str, pd.DataFrame]]:
    """Rebuild all paired contrasts from condition scores and reference-level replay evidence.

    .. code-block:: python

        decision, tables = comparisons(out, matrix, draws, historical_decision, spatial)
    """
    values, folders, absolute = {}, {}, []
    for row in matrix.itertuples():
        key = (row.model, row.budget, row.panel, row.update, row.condition)
        folder = out / row.folder
        folders[key] = folder
        with np.load(folder / "scores.npz") as z:
            values[key] = {k: z[k] for k in z.files}
            absolute.append(
                {
                    **dict(zip(("model", "budget", "panel", "update", "condition"), key, strict=True)),
                    **{k: float(z[k][0]) for k in z.files},
                }
            )
    contrast_rows, rates, localization, drops, results = [], [], [], [], {}
    family_rows, paired_drops = [], []
    designs = [(f"{a}-{b}", a, b, 7, 7) for _, a, b in stage03b.ENCODER_CONTRASTS]
    designs += [(f"full_{a}-{b}", a, b, 21, 21) for _, a, b in stage03b.ENCODER_CONTRASTS]
    designs += [(f"seven_{a}-full_original", a, "original", 7, 21) for a in ("physical", "original")]
    for label, left, right, nl, nr in designs:
        panels = range(3) if nl == 7 else [-1]
        pair_values: dict[str, list[np.ndarray]] = {}
        drop_values = {cond: [] for cond in CONDITIONS}
        matched = True
        for panel in panels:
            for seed, (lmodel, rmodel) in enumerate(zip(stage03b.members(left), stage03b.members(right), strict=True)):
                lk = (lmodel, nl, panel, 500)
                rk = (rmodel, nr, panel if nr == 7 else -1, 500)
                cell = {}
                for cond in CONDITIONS:
                    a, b = values[(*lk, cond)], values[(*rk, cond)]
                    clean_diff = values[(*lk, "clean")][IR] - values[(*rk, "clean")][IR]
                    drop_values[cond].append(clean_diff - (a[IR] - b[IR]))
                    drops.append(
                        dict(
                            contrast=label,
                            panel=panel,
                            seed=seed,
                            condition=cond,
                            left_absolute=a[IR][0],
                            right_absolute=b[IR][0],
                            left_drop=values[(*lk, "clean")][IR][0] - a[IR][0],
                            right_drop=values[(*rk, "clean")][IR][0] - b[IR][0],
                            **summary(clean_diff - (a[IR] - b[IR])),
                        )
                    )
                    if cond not in WEIGHTS:
                        continue
                    for k in a:
                        if not k.endswith(("_threshold", "_exhausted")):
                            cell[k] = cell.get(k, 0.0) + WEIGHTS[cond] * (a[k] - b[k])
                    with (
                        np.load(folders[(*lk, cond)] / "hits.npz") as lh,
                        np.load(folders[(*rk, cond)] / "hits.npz") as rh,
                    ):
                        sa, sb, da, db, fam = lh["found"], rh["found"], lh["error"], rh["error"], lh["family"]
                        require(np.array_equal(fam, rh["family"]), "common-TP reference order differs")
                        for cap in CAPS:
                            r = f"B{cap}_"
                            ok = abs(a[r + "fp_per_frame"] - b[r + "fp_per_frame"]) <= replay.Settings().tau(cap)
                            usable = ok & ~(a[r + "exhausted"].astype(bool) | b[r + "exhausted"].astype(bool))
                            if cap == 50:
                                matched &= bool(usable[0])
                            rates.append(
                                {
                                    "contrast": label,
                                    "panel": panel,
                                    "seed": seed,
                                    "condition": cond,
                                    "cap": cap,
                                    "matched": bool(ok[0]),
                                    "usable": bool(usable[0]),
                                    "left_exhausted": bool(a[r + "exhausted"][0]),
                                    "right_exhausted": bool(b[r + "exhausted"][0]),
                                    "left_rate": a[r + "fp_per_frame"][0],
                                    "right_rate": b[r + "fp_per_frame"][0],
                                    "usable_draws": int(usable[1:2001].sum()),
                                }
                            )
                            common = replay.intersection_sums(
                                sa,
                                sb,
                                {"n": np.ones(len(sa)), "a": da, "b": db},
                                fam,
                                m,
                                a[r + "threshold"],
                                b[r + "threshold"],
                            )
                            error = replay._div(common["a"] - common["b"], common["n"])
                            localization.append(
                                dict(
                                    contrast=label,
                                    panel=panel,
                                    seed=seed,
                                    condition=cond,
                                    cap=cap,
                                    n_common=int(common["n"][0]),
                                    left_px=replay._div(common["a"], common["n"])[0],
                                    right_px=replay._div(common["b"], common["n"])[0],
                                    **summary(error),
                                )
                            )
                            cell[r + "common_error_px"] = cell.get(r + "common_error_px", 0.0) + WEIGHTS[cond] * error
                for k, d in cell.items():
                    pair_values.setdefault(k, []).append(d)
        rows = {k: effect(np.reshape(d, (len(panels), 2, 2008))) for k, d in pair_values.items()}
        for cond, differences in drop_values.items():
            paired_drops.append(
                dict(contrast=label, condition=cond, **effect(np.reshape(differences, (len(panels), 2, 2008))))
            )
        for k, result in rows.items():
            family_rows.extend(
                {"contrast": label, "metric": k, "family_index": i, "effect": v}
                for i, v in enumerate(result["families"])
            )
            contrast_rows.append(dict(contrast=label, metric=k, **result))
        results[label] = {"metrics": rows, "B50_matched": matched, "guards_pass": guards(rows, matched)}
    historical = {
        alias: results["full_" + contrast]["metrics"][metric]
        for alias, contrast, metric in (
            ("primary", "physical-original", IR),
            ("ap", "physical-original", AP),
            ("weakest", "physical-original", WEAK),
            ("intensity_recall", "physical-original", WREC),
            ("poisson", "poisson_only-original", IR),
            ("physical_poisson", "physical-poisson_only", IR),
        )
    }
    expected = history["detectors"]["H1/e020"]
    for key, record in historical.items():
        for field in ("estimate", "low_95", "high_95", "seeds", "families_positive"):
            np.testing.assert_allclose(record[field], expected["contrasts"][key][field], atol=1e-9, rtol=0)
    old = stage03b.stage1_reading(historical, history["rules"])
    require(all(v == expected[k] for k, v in old.items()), "historical H1/e020 decision differs")
    readings = {}
    for arm in ("physical", "poisson_only"):
        c = results[arm + "-original"]
        readings[arm] = screen(c["metrics"], c["B50_matched"])
    optic = results["physical-poisson_only"]["metrics"][IR]
    for arm in ("physical", "original"):
        c = results[f"seven_{arm}-full_original"]
        c["comparable"] = bool(c["metrics"][IR]["low_95"] > -0.010 and c["guards_pass"])
    decision = {
        "readings": readings,
        "branch": exit_rule(readings["physical"], readings["poisson_only"], spatial),
        "physical_specific": bool(
            readings["physical"] == "WIN"
            and optic["low_95"] > 0
            and min(optic["seeds"]) > 0
            and results["physical-poisson_only"]["B50_matched"]
        ),
        "spatial": spatial,
        "historical": old,
        "comparisons": results,
    }
    return decision, {
        "absolute_scores": pd.DataFrame(absolute),
        "contrasts": pd.DataFrame(contrast_rows),
        "rate_match": pd.DataFrame(rates),
        "common_tp": pd.DataFrame(localization),
        "robustness": pd.DataFrame(drops),
        "paired_drops": pd.DataFrame(paired_drops),
        "family_effects": pd.DataFrame(family_rows),
    }
