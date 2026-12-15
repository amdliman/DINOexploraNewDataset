"""Milestone selection and paired whole-family comparisons on open development materials."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from dinoexplora_pilot.v2.stage04_report import save_png
from dinoexplora_pilot.v2.stage05_plan import read, require, verified

PP = ("global_patch", "physical")
NP = ("global_patch", "poisson_only")
PG = ("global", "physical")
NG = ("global", "poisson_only")
BASE = ("pretrained", "common")
CONTRASTS = {
    "physical patch minus pretrained": [(1, PP), (-1, BASE)],
    "physical patch minus Poisson patch": [(1, PP), (-1, NP)],
    "patch minus global under physical": [(1, PP), (-1, PG)],
    "patch minus global under Poisson": [(1, NP), (-1, NG)],
    "difference of patch effects (physical minus Poisson)": [(1, PP), (-1, PG), (-1, NP), (1, NG)],
    "physical global minus pretrained": [(1, PG), (-1, BASE)],
    "Poisson global minus pretrained": [(1, NG), (-1, BASE)],
    "physical global minus Poisson global": [(1, PG), (-1, NG)],
}
METRICS = ("ap", "f1", "p_at_k")
CHOICE_COLUMNS = ["run", "update", "objective", "views", "seed", "ap", "f1", "candidate", "selected"]
CONTRAST_COLUMNS = [
    "comparison",
    "contrast",
    "metric",
    "point",
    "seed_0",
    "seed_1",
    "seed_0_low_95",
    "seed_0_high_95",
    "seed_1_low_95",
    "seed_1_high_95",
    "low_95",
    "high_95",
    "draws",
    "relative_to_zero",
    "relative_to_gain",
    "status",
    "terms",
]


def choices(curves, candidates):
    if curves.empty:
        return pd.DataFrame(columns=CHOICE_COLUMNS)
    scores = curves.loc[(curves.control == "head") & (curves.objective != "pretrained"), CHOICE_COLUMNS[:-2]].copy()
    scores["candidate"] = scores["update"].isin(candidates)
    scores["selected"] = False
    for _, rows in scores[scores.candidate].groupby("run"):
        if set(rows["update"]) == set(candidates):
            best = rows.sort_values(["ap", "f1", "update"], ascending=[False, False, True]).index[0]
            scores.loc[best, "selected"] = True
    return scores


def interval_side(lo, hi, threshold):
    return "above" if lo > threshold else "below" if hi < threshold else "includes"


def reference_endpoints(plan, rows, probe_frames, families, weights, reference="short_schedule"):
    """Match sealed fits by arm, seed and checkpoint on exactly the same frames and draws."""
    ref = plan[reference]
    folder = Path(ref["snapshot"])
    previous = read(verified(folder, "plan.json"))
    pd.testing.assert_frame_equal(
        pd.read_csv(verified(folder, "probe_frames.csv")), probe_frames.reset_index(drop=True), check_dtype=False
    )
    with np.load(verified(folder, "family_weights.npz")) as saved:
        require(
            np.array_equal(saved["families"], families) and np.array_equal(saved["weights"], weights),
            "sealed and current family draws differ",
        )
    matrix = pd.read_csv(verified(folder, "run_matrix.csv"))
    complete = matrix[matrix.run.isin(previous["cell"]) & matrix.status.eq("complete")]
    lookup = complete.set_index(["objective", "views", "seed"], verify_integrity=True)
    draws, keys = {}, {}
    cohort = previous["families"] != plan["families"]
    if cohort:
        selected = pd.read_csv(verified(folder, "validation_choices.csv")).query("selected")
        selected = selected.set_index("run", verify_integrity=True)["update"]
    for row in rows.itertuples():
        arm = (row.objective, row.views, row.seed)
        match = lookup.loc[arm]
        run = match.run
        updates = list(map(int, match.milestones.split(","))) if cohort else [500]
        for u in updates:
            prefix = f"milestones/{run}/u{u:06d}"
            result = read(verified(folder, f"{prefix}/result.json"))
            require(
                (result["run"], result["update"], result["job"], result["plan_sha256"], result["protocol_sha256"])
                == (run, u, ref["job"], ref["plan_sha256"], plan["readout_sha256"]),
                "wrong sealed reference fit",
            )
            key = (run, u)
            keys[(*arm, u) if cohort else arm] = key
            with np.load(verified(folder, f"{prefix}/draws.npz")) as saved:
                draws[key] = {f"{m}_head": saved[f"{m}_head"] for m in METRICS}
        if cohort:
            keys[(*arm, "selected")] = keys[(*arm, selected.loc[run])]
    return keys, draws


short_endpoints = reference_endpoints


def comparisons(curves, ranking, draws, milestones, gain, short=None, cohort=None):
    """draws[(run, update)][metric_head][0] is the point; other indices are aligned common family draws."""
    if curves.empty:
        return pd.DataFrame(columns=CONTRAST_COLUMNS)
    base = ("pretrained", 0)
    index = {(r.objective, r.views, int(r.seed), r.update): (r.run, r.update) for r in ranking.itertuples()}
    winners = {(r.objective, r.views, int(r.seed)): (r.run, r.update) for r in ranking[ranking.selected].itertuples()}
    out = []
    if cohort is None and milestones[-1] == 500:
        cohort = short  # The original 63-family short comparison has one 21-family reference.

    def add(label, name, terms):
        if not all(key in draws for line in terms for _, key in line):
            return
        for metric in METRICS:
            per_seed = np.stack([sum(coef * draws[key][f"{metric}_head"] for coef, key in line) for line in terms])
            mean = per_seed.mean(axis=0)
            lo, hi = np.percentile(mean[1:], [2.5, 97.5])
            seed_lo, seed_hi = np.percentile(per_seed[:, 1:], [2.5, 97.5], axis=1)
            out.append(
                {
                    "comparison": label,
                    "contrast": name,
                    "metric": metric,
                    "point": mean[0],
                    "seed_0": per_seed[0, 0],
                    "seed_1": per_seed[1, 0],
                    "seed_0_low_95": seed_lo[0],
                    "seed_0_high_95": seed_hi[0],
                    "seed_1_low_95": seed_lo[1],
                    "seed_1_high_95": seed_hi[1],
                    "low_95": lo,
                    "high_95": hi,
                    "draws": len(mean) - 1,
                    "relative_to_zero": interval_side(lo, hi, 0),
                    "relative_to_gain": interval_side(lo, hi, gain) if metric == "ap" else "",
                    "status": "PASS",
                    "terms": json.dumps(terms),
                }
            )

    for u in [*milestones, "selected"]:
        label = f"fixed_{u}" if u != "selected" else "validation_selected"
        for contrast, spec in CONTRASTS.items():
            terms = []
            for seed in (0, 1):
                line = []
                for coef, cell in spec:
                    key = (
                        base
                        if cell == BASE
                        else (winners.get((*cell, seed)) if u == "selected" else index.get((*cell, seed, u)))
                    )
                    line.append((coef, key))
                terms.append(line)
            add(label, contrast, terms)
        if cohort:
            for cell in (PG, NG, PP, NP):
                terms = []
                for seed in (0, 1):
                    arm = (*cell, seed)
                    current = winners.get(arm) if u == "selected" else index.get((*arm, u))
                    terms.append([(1, current), (-1, cohort.get((*arm, u)))])
                add(label, "63 minus 21 families: " + " ".join(cell), terms)
    if 2000 in milestones:
        for cell in (PG, NG, PP, NP):
            add(
                "same_long_trajectory",
                "2000 minus 500: " + " ".join(cell),
                [[(1, index.get((*cell, s, 2000))), (-1, index.get((*cell, s, 500)))] for s in (0, 1)],
            )
            if short:
                add(
                    "long_minus_short_at_500",
                    "long minus short at 500: " + " ".join(cell),
                    [[(1, index.get((*cell, s, 500))), (-1, short.get((*cell, s)))] for s in (0, 1)],
                )
                if cohort:
                    add(
                        "long_endpoint_minus_short_endpoint",
                        "2000 long minus 500 short: " + " ".join(cell),
                        [[(1, index.get((*cell, s, 2000))), (-1, short.get((*cell, s)))] for s in (0, 1)],
                    )
    return pd.DataFrame(out, columns=CONTRAST_COLUMNS)


def pairing(logs, rows, init):
    require(set(logs) == set(rows.run), "missing SSL update log")
    for row in rows.itertuples():
        log = logs[row.run]
        require(log.step.tolist() == list(range(row.updates)), f"{row.run}: missing updates")
        expected = np.where((log.step + 1) % row.updates_per_epoch == 0, row.tail, row.batch)
        require(np.array_equal(log.examples, expected), f"{row.run}: batch/tail mismatch")
        require(np.isfinite(log.loss).all(), f"{row.run}: non-finite SSL loss")
    for seed, group in rows.groupby("seed"):

        def same(cols, names, seed=seed):
            for col in cols:
                first = logs[names[0]][col].tolist()
                require(all(logs[n][col].tolist() == first for n in names), f"seed {seed}: mismatched {col}")

        names = list(group.run)
        same(
            [
                "examples",
                "epoch",
                "ids_sha256",
                "doses_sha256",
                "signs_sha256",
                "lr",
                "last_layer_lr",
                "teacher_temp",
                "momentum",
            ],
            names,
        )
        for name in ("backbone", "dino_head"):
            require(len({init[n][name] for n in names}) == 1, f"seed {seed}: initial {name}")
        for _, view in group.groupby("views"):
            same(["views_sha256", "realized_sha256"], list(view.run))
        patches = list(group[group.objective == "global_patch"].run)
        if patches:
            same(["mask_sha256"], patches)
            require(len({init[n]["patch_head"] for n in patches}) == 1, f"seed {seed}: patch initialization")


def plot_contrasts(table, folder, roots, gain):
    for label, group in table[table.metric == "ap"].groupby("comparison"):
        fig = Figure(figsize=(8, max(2.5, len(group) * 0.43)))
        ax = fig.subplots()
        y = np.arange(len(group))
        ax.hlines(y, group.low_95, group.high_95, color="steelblue", lw=2)
        ax.scatter(group.point, y, s=18, color="black")
        ax.axvline(0, color="grey", lw=1)
        ax.axvline(gain, color="darkorange", linestyle="--", label=f"+{gain:g} AP")
        ax.set_yticks(y, group.contrast)
        ax.invert_yaxis()
        ax.set_xlabel("Paired difference in pooled AP at 2 px (95% whole-family interval)")
        ax.set_title(label.replace("_", " "))
        ax.legend()
        save_png(fig, folder / f"{label}.png", roots)
