"""V2 Stage 4 tables and figures: steady-state step time, patch cost, measured run matrix, loader regimes, coverage.

Pure functions of the job's logs (no model): the ``verify_ssl`` job writes the tables with them and the Stage 4
notebook redraws every figure from the saved tables.

- **Steady state** (:func:`timing_table`): each cycle's first ``exclude_first`` updates (cold stack caches; in cycle 2
  also the first update after the restart) and last ``exclude_last`` updates (checkpoint and QA boundary) are excluded.
- **Patch cost** (:func:`ratio_bootstrap`): ratio of steady mean step times, patch / control, with a paired bootstrap
  over the steady epochs (blocks of 50 updates): ``numpy.random.default_rng(seed).integers(0, n, (draws, n))`` picks
  the epochs of every draw, the same epochs for both arms.
- **Run matrix** (:func:`measured_matrix`): Stage 3's ``dataplan.run_matrix`` at measured ``ssl_step_s`` and patch
  factor, plus a data-wait term per update for runs whose stacks exceed one worker's cache.

.. code-block:: python

    timing = timing_table(logs, {1: (0, 250), 2: (250, 500)}, 50, 1)
    q1 = ratio_bootstrap(timing, 2000, 0)
"""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from dinoexplora_pilot import a7
from dinoexplora_pilot.v2 import dataplan
from dinoexplora_pilot.v2.common import V2Roots
from dinoexplora_pilot.v2.patch import GRID, REGIONS, eligible_patches, patch_centres, patch_regions

ARMS = ("global", "global_patch")
LABELS = {"global": "global control (λ = 0)", "global_patch": "global + patch (λ = 1)"}
COLORS = {"global": "#1f77b4", "global_patch": "#d62728"}
TIMING_COLUMNS = ["arm", "cycle", "segment", "step", "epoch", "step_seconds", "wait_seconds", "verify_seconds"]


def save_png(fig: Figure, path: Path, roots: V2Roots) -> str:
    """Save a figure as PNG to a guarded V2 path, close it and return the path.

    .. code-block:: python

        save_png(fig, out / "figures" / "step_time.png", roots)
    """
    target = roots.guard(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return str(target)


# ---------------------------------------------------------------------------------------------------------------------
# Question 1: step time and the patch factor
# ---------------------------------------------------------------------------------------------------------------------


def timing_table(logs: pd.DataFrame, bounds: Mapping[int, tuple[int, int]], exclude_first: int,
                 exclude_last: int) -> pd.DataFrame:
    """One row per update and arm with its steady-state exclusion and reason.

    Parameters
    ----------
    logs : pd.DataFrame
        Per-update logs with :data:`TIMING_COLUMNS`.
    bounds : Mapping[int, tuple[int, int]]
        ``cycle -> (start, stop)`` update range.
    exclude_first, exclude_last : int
        Updates excluded at the start and end of every cycle.

    .. code-block:: python

        timing = timing_table(logs, {1: (0, 250), 2: (250, 500)}, 50, 1)
        timing[~timing["excluded"]].groupby("arm")["step_seconds"].mean()
    """
    t = logs[TIMING_COLUMNS].copy()
    start = t["cycle"].map({c: b[0] for c, b in bounds.items()})
    stop = t["cycle"].map({c: b[1] for c, b in bounds.items()})
    offset = t["step"] - start
    reason = np.select([(offset == 0) & (t["cycle"] > 1), offset < exclude_first, t["step"] >= stop - exclude_last],
                       ["first update after the restart", "first epoch of the cycle", "checkpoint / QA boundary"],
                       "")
    t["excluded"] = reason != ""
    t["reason"] = reason
    t["end_to_end_seconds"] = t["step_seconds"] + t["wait_seconds"]
    return t.sort_values(["arm", "step"], kind="stable").reset_index(drop=True)


def ratio_bootstrap(timing: pd.DataFrame, draws: int, seed: int, column: str = "step_seconds") -> dict[str, Any]:
    """Steady means per arm and their ratio (patch / control) with a paired bootstrap over steady epochs.

    Every draw resamples the epochs common to both arms with replacement (the same epochs for both) and recomputes
    each arm's mean over the drawn epochs' updates; the interval is the 2.5-97.5 percentile range.

    .. code-block:: python

        q1 = ratio_bootstrap(timing, 2000, 0)
        q1["ratio"], q1["ratio_low"], q1["ratio_high"]
    """
    steady = timing[~timing["excluded"]]
    g = steady.groupby(["arm", "epoch"])[column].agg(["sum", "count"])
    arms = [a for a in ARMS if a in g.index.get_level_values(0)]
    out: dict[str, Any] = {"column": column, "draws": int(draws), "seed": int(seed)}
    if len(arms) < 2:
        return out | {"epochs": [], "ratio": float("nan")}
    epochs = sorted(set(g.loc[ARMS[0]].index) & set(g.loc[ARMS[1]].index))
    c, p = g.loc[ARMS[0]].loc[epochs], g.loc[ARMS[1]].loc[epochs]
    idx = np.random.default_rng(seed).integers(0, len(epochs), size=(draws, len(epochs)))
    control = c["sum"].to_numpy()[idx].sum(axis=1) / c["count"].to_numpy()[idx].sum(axis=1)
    patch = p["sum"].to_numpy()[idx].sum(axis=1) / p["count"].to_numpy()[idx].sum(axis=1)
    control_mean, patch_mean = c["sum"].sum() / c["count"].sum(), p["sum"].sum() / p["count"].sum()

    def interval(a: np.ndarray) -> tuple[float, float]:
        low, high = np.percentile(a, [2.5, 97.5])
        return float(low), float(high)

    return out | {"epochs": [int(e) for e in epochs], "control_mean": float(control_mean),
                  "patch_mean": float(patch_mean), "ratio": float(patch_mean / control_mean),
                  **dict(zip(("control_low", "control_high"), interval(control), strict=True)),
                  **dict(zip(("patch_low", "patch_high"), interval(patch), strict=True)),
                  **dict(zip(("ratio_low", "ratio_high"), interval(patch / control), strict=True))}


def v1_steady(v1_logs: pd.DataFrame, bounds: Mapping[int, tuple[int, int]], exclude_first: int,
              exclude_last: int) -> dict[str, float]:
    """V1's logged step times (``physical_fixed`` seed 0) under the same exclusions: mean, median and count.

    .. code-block:: python

        v1_steady(v1_logs, {1: (0, 250), 2: (250, 500)}, 50, 1)["median"]
    """
    logs = v1_logs.assign(arm="v1", segment=0, verify_seconds=np.nan)
    t = timing_table(logs, bounds, exclude_first, exclude_last)
    steady = t.loc[~t["excluded"], "step_seconds"]
    return {"mean": float(steady.mean()), "median": float(steady.median()), "updates": len(steady),
            "wait_mean": float(t.loc[~t["excluded"], "wait_seconds"].mean())}


def patch_cost(timing: pd.DataFrame, peaks: pd.DataFrame, draws: int, seed: int, v1_step_s: float,
               v1_logged: Mapping[str, float], assumption: float) -> pd.DataFrame:
    """Question 1 as one long table: per-arm steady statistics, the patch factor with intervals, drift and V1.

    Parameters
    ----------
    timing : pd.DataFrame
        :func:`timing_table`.
    peaks : pd.DataFrame
        Peak GPU memory per arm and cycle (``arm``, ``cycle``, ``peak_allocated_gb``, ``peak_reserved_gb``).
    draws, seed : int
        Bootstrap draws and seed.
    v1_step_s : float
        Stage 0's V1 ``ssl_step_s`` (the run matrix's step time).
    v1_logged : Mapping[str, float]
        :func:`v1_steady` of V1's logs.
    assumption : float
        ``planning.assumptions.patch_cost_factor``.

    .. code-block:: python

        cost = patch_cost(timing, peaks, 2000, 0, 0.365, v1_steady(v1_logs, bounds, 50, 1), 1.3)
    """
    rows: list[dict[str, Any]] = []

    def add(quantity: str, arm: str, value: float, low: float = np.nan, high: float = np.nan, unit: str = "s",
            note: str = "") -> None:
        rows.append({"quantity": quantity, "arm": arm, "value": float(value), "low": float(low),
                     "high": float(high), "unit": unit, "note": note})

    steady = timing[~timing["excluded"]]
    step = ratio_bootstrap(timing, draws, seed)
    e2e = ratio_bootstrap(timing, draws, seed, "end_to_end_seconds")
    excluded = "; ".join(f"{reason}: {n}" for reason, n in
                         timing[timing["excluded"]].groupby("reason")["step"].nunique().items())
    for arm, key in zip(ARMS, ("control", "patch"), strict=True):
        a = steady[steady["arm"] == arm]
        add("steady updates", arm, len(a), unit="updates", note=f"excluded per arm (updates): {excluded}")
        add("step_seconds median", arm, a["step_seconds"].median())
        add("step_seconds mean", arm, a["step_seconds"].mean(), step.get(f"{key}_low", np.nan),
            step.get(f"{key}_high", np.nan), note="interval: bootstrap over steady epochs")
        add("step_seconds p90", arm, a["step_seconds"].quantile(0.9))
        add("wait_seconds mean", arm, a["wait_seconds"].mean())
        add("end-to-end seconds per update (step + wait), mean", arm, a["end_to_end_seconds"].mean(),
            e2e.get(f"{key}_low", np.nan), e2e.get(f"{key}_high", np.nan))
        add("verify_seconds mean (CPU boundary checks and mask draws, inside step_seconds)", arm,
            a["verify_seconds"].mean())
        by_cycle = a.groupby("cycle")["step_seconds"].mean()
        for cycle, value in by_cycle.items():
            add(f"step_seconds mean, cycle {cycle}", arm, value)
        if len(by_cycle) == 2:
            add("drift: cycle 2 mean / cycle 1 mean - 1", arm, by_cycle.iloc[1] / by_cycle.iloc[0] - 1,
                unit="fraction", note="order effect: cycles run control, patch, control, patch")
        p = peaks[peaks["arm"] == arm]
        if len(p):
            add("peak GPU memory allocated", arm, p["peak_allocated_gb"].max(), unit="GB")
            add("peak GPU memory reserved", arm, p["peak_reserved_gb"].max(), unit="GB")
    note = f"paired bootstrap over {len(step.get('epochs', []))} steady epochs, {draws} draws, seed {seed}"
    add("patch factor f: ratio of steady means (patch / control)", "ratio", step["ratio"],
        step.get("ratio_low", np.nan), step.get("ratio_high", np.nan), unit="x", note=note)
    medians = steady.groupby("arm")["step_seconds"].median()
    if set(ARMS) <= set(medians.index):
        add("ratio of steady medians", "ratio", medians[ARMS[1]] / medians[ARMS[0]], unit="x")
    add("ratio of end-to-end means (step + wait)", "ratio", e2e["ratio"], e2e.get("ratio_low", np.nan),
        e2e.get("ratio_high", np.nan), unit="x", note=note)
    for cycle, c in steady.groupby("cycle"):
        means = c.groupby("arm")["step_seconds"].mean()
        if set(ARMS) <= set(means.index):
            add(f"ratio of means, cycle {cycle}", "ratio", means[ARMS[1]] / means[ARMS[0]], unit="x")
    add("planning assumption (planning.assumptions.patch_cost_factor)", "ratio", assumption, unit="x")
    add("V1 ssl_step_s (Stage 0: median of the per-cycle medians of V1's logs)", "global", v1_step_s)
    if "control_mean" in step:
        add("control steady mean / V1 ssl_step_s - 1", "global", step["control_mean"] / v1_step_s - 1,
            unit="fraction")
        add("control steady median / V1 ssl_step_s - 1", "global",
            steady.loc[steady["arm"] == ARMS[0], "step_seconds"].median() / v1_step_s - 1, unit="fraction")
    add("V1 logs, same exclusions: step_seconds mean", "v1", v1_logged["mean"],
        note=f"{v1_logged['updates']} updates of physical_fixed seed 0 (pilot-v1, two separate jobs)")
    add("V1 logs, same exclusions: step_seconds median", "v1", v1_logged["median"])
    add("V1 logs, same exclusions: wait_seconds mean", "v1", v1_logged["wait_mean"])
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# The run matrix at measured rates
# ---------------------------------------------------------------------------------------------------------------------


def matrix_design(stage3: Mapping[str, Any]) -> dict[str, int]:
    """Stage 3's pricing design (``dataplan.design_counts``) from its verified ``stage.json``.

    .. code-block:: python

        design = matrix_design(json.loads((stage3_dir / "stage.json").read_text()))
    """
    counts, plan = stage3["cohort"]["role_counts"], stage3["orientation_plan"]
    return {"v1_train": int(counts.get("v1_train", 0)), "v1_validation": int(counts.get("v1_validation", 0)),
            "train_expansion": int(counts.get("train_expansion", 0)),
            "fresh_validation": int(counts.get("fresh_validation", 0)), "fresh_test": int(counts.get("fresh_test", 0)),
            "orientation_families": int(plan["families"]), "orientation_extra_pools": int(plan["zone_axes_selected"])}


def measured_matrix(cfg: Mapping[str, Any], design: Mapping[str, int], rates: Mapping[str, Any],
                    scenarios: Sequence[Mapping[str, Any]], cache_bytes: int) -> pd.DataFrame:
    """Stage 3's run matrix for each scenario of step time, patch factor and data wait.

    Parameters
    ----------
    cfg : Mapping[str, Any]
        V2 configuration (``planning``, ``data_plan``).
    design, rates : Mapping
        :func:`matrix_design` and ``dataplan.evidence_rates``.
    scenarios : Sequence[Mapping[str, Any]]
        ``basis``, ``ssl_step_s``, ``patch_factor`` and ``waits``: ``{objective: {"fits": w, "exceeds": w}}`` seconds
        per update, by whether a run's stacks fit one worker's cache (None: no wait term).
    cache_bytes : int
        One worker's stack-cache cap.

    .. code-block:: python

        matrix = measured_matrix(cfg, design, rates, [{"basis": "measured", "ssl_step_s": 0.37,
                                                       "patch_factor": 1.28, "waits": None}], int(2.5e9))
    """
    frames = []
    stacks_per_family = int(cfg["planning"]["stacks_per_training_family"])
    for sc in scenarios:
        m = dataplan.run_matrix(cfg, design, dict(rates) | {"basis": sc["basis"], "ssl_step_s": sc["ssl_step_s"]},
                                float(sc["patch_factor"]))
        stack_bytes = m["pools"] * stacks_per_family * float(rates["meas_bytes_per_stack"])
        regime = np.where(stack_bytes <= cache_bytes, "fits", "exceeds")
        waits = sc.get("waits")
        wait = [float(waits[o][r]) if waits else 0.0 for o, r in zip(m["objective"], regime, strict=True)]
        m = m.assign(ssl_step_s=float(sc["ssl_step_s"]), stack_gb=stack_bytes / 1e9, cache_regime=regime,
                     data_wait_s_per_update=wait)
        m["data_wait_gpu_h"] = m["updates"] * m["data_wait_s_per_update"] / 3600
        m["total_gpu_h_with_wait"] = m["total_gpu_h"] + m["data_wait_gpu_h"]
        frames.append(m)
    return pd.concat(frames, ignore_index=True)


def formula_total(fixed_gpu_h: float, step_s: float, factor: float, global_updates: int = 20_000,
                  patch_updates: int = 21_000) -> float:
    """The prompt's closed form: ``fixed + (global_updates s + patch_updates s f) / 3600`` GPU-h.

    .. code-block:: python

        formula_total(0.346, 0.365, 1.3)   # 5.14
    """
    return float(fixed_gpu_h + (global_updates * step_s + patch_updates * step_s * factor) / 3600)


def matrix_totals(matrix: pd.DataFrame) -> pd.DataFrame:
    """Per scenario: GPU-h by component, updates per objective and the closed-form total.

    .. code-block:: python

        matrix_totals(measured_matrix(...))
    """
    rows = []
    for basis, m in matrix.groupby("rates", sort=False):
        fixed = float((m["feature_gpu_h"] + m["head_fit_gpu_h"]).sum())
        step, factor = float(m["ssl_step_s"].iloc[0]), float(m.loc[m["objective"] == "global_patch",
                                                                   "patch_factor"].iloc[0])
        updates = m.groupby("objective")["updates"].sum()
        rows.append({"rates": basis, "runs": len(m), "ssl_step_s": step, "patch_factor": factor,
                     "updates_global": int(updates.get("global", 0)),
                     "updates_global_patch": int(updates.get("global_patch", 0)),
                     "ssl_gpu_h": float(m["ssl_gpu_h"].sum()), "feature_and_head_gpu_h": fixed,
                     "data_wait_gpu_h": float(m["data_wait_gpu_h"].sum()), "total_gpu_h": float(m["total_gpu_h"].sum()),
                     "total_gpu_h_with_wait": float(m["total_gpu_h_with_wait"].sum()),
                     "formula_total_gpu_h": formula_total(fixed, step, factor, int(updates.get("global", 0)),
                                                          int(updates.get("global_patch", 0)))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# Question 2: the loader
# ---------------------------------------------------------------------------------------------------------------------


def pilot_epochs(timing: pd.DataFrame, stats: pd.DataFrame, workers: int) -> pd.DataFrame:
    """Per arm, cycle and epoch of the pilot: data wait, GPU consumption rate and loader delivery rate.

    The delivery rate is the workers' capacity ``workers / mean batch build time``; the consumption rate is
    ``1 / mean step time``. Wait appears when delivery falls below consumption.

    .. code-block:: python

        pilot_epochs(timing, stats[stats["source"] == "pilot"], 8)
    """
    merged = stats.merge(timing[["arm", "cycle", "step", "epoch", "step_seconds", "wait_seconds"]],
                         on=["arm", "cycle", "step"], how="inner")
    rows = []
    for (arm, cycle, epoch), g in merged.groupby(["arm", "cycle", "epoch"]):
        accesses = g["batch_hits"].sum() + g["batch_misses"].sum()
        rows.append({"source": "pilot", "arm": arm, "cycle": int(cycle), "epoch": int(epoch), "updates": len(g),
                     "wait_seconds_mean": g["wait_seconds"].mean(), "wait_seconds_max": g["wait_seconds"].max(),
                     "step_seconds_mean": g["step_seconds"].mean(),
                     "consumption_batches_per_s": 1.0 / g["step_seconds"].mean(),
                     "build_seconds_mean": g["build_seconds"].mean(),
                     "delivery_batches_per_s": workers / g["build_seconds"].mean(),
                     "hit_rate": g["batch_hits"].sum() / accesses if accesses else np.nan,
                     "misses_per_batch": g["batch_misses"].mean(), "read_seconds": g["batch_read_seconds"].sum()})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# Mask coverage
# ---------------------------------------------------------------------------------------------------------------------


def coverage_table(counts: np.ndarray, masked_images: int, alphas: Sequence[float], ratio: float) -> pd.DataFrame:
    """Masked share of every patch and detector region, and the eligible patches at each effective α.

    Parameters
    ----------
    counts : np.ndarray
        ``(256,)`` masked tokens per patch over the run.
    masked_images : int
        Masked images (one slot per example per update) over the run.
    alphas : Sequence[float]
        Effective α values of the training views.
    ratio : float
        Configured mask ratio.

    .. code-block:: python

        coverage = coverage_table(counts, 16000, [2.0, 3.0, 4.2], 0.3)
    """
    rows, (y, x), regions = [], patch_centres(), patch_regions()
    radius = np.hypot(y - a7.CENTER[0], x - a7.CENTER[1])
    for alpha in sorted({round(float(a), 6) for a in alphas}):
        eligible = int(eligible_patches(alpha).sum())
        rows.append({"kind": "eligibility", "alpha_eff_mrad": alpha, "patches": eligible,
                     "masked_per_image": round(ratio * eligible)})
    eligible_all = np.logical_and.reduce([eligible_patches(round(float(a), 6)) for a in set(alphas)])
    share = counts / masked_images if masked_images else np.full(len(counts), np.nan)
    for p in range(len(counts)):
        rows.append({"kind": "patch", "patch": p, "row": p // GRID[1], "col": p % GRID[1],
                     "region": REGIONS[regions[p]], "radius_px": float(radius[p]), "eligible": bool(eligible_all[p]),
                     "masked": int(counts[p]), "masked_share": float(share[p]), "expected_share": ratio})
    total = counts.sum()
    for r, name in enumerate(REGIONS):
        inside = regions == r
        rows.append({"kind": "region", "region": name, "patches": int(inside.sum()),
                     "eligible": int(eligible_all[inside].sum()), "masked": int(counts[inside].sum()),
                     "share_of_masked": float(counts[inside].sum() / total) if total else np.nan,
                     "share_of_patches": float(inside.mean()),
                     "masked_share": float(share[inside].mean()), "expected_share": ratio})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------------------------------


def _shade_excluded(ax: plt.Axes, timing: pd.DataFrame) -> None:
    """Shade the excluded update ranges of the control arm (the same ranges in both arms)."""
    steps = np.sort(timing.loc[timing["excluded"] & (timing["arm"] == timing["arm"].iloc[0]), "step"].to_numpy())
    if not len(steps):
        return
    breaks = np.flatnonzero(np.diff(steps) > 1)
    for i, (a, b) in enumerate(zip(np.r_[steps[0], steps[breaks + 1]], np.r_[steps[breaks], steps[-1]],
                                   strict=True)):
        ax.axvspan(a - 0.5, b + 0.5, color="0.85", zorder=0, label="excluded from steady state" if i == 0 else None)


def fig_step_time(timing: pd.DataFrame, v1_step_s: float) -> Figure:
    """Step time per update for both arms, excluded updates shaded, V1's ``ssl_step_s`` dashed.

    .. code-block:: python

        fig_step_time(timing, 0.365)
    """
    fig, ax = plt.subplots(figsize=(11, 4))
    _shade_excluded(ax, timing)
    for arm in ARMS:
        a = timing[timing["arm"] == arm]
        ax.plot(a["step"], a["step_seconds"], ".", ms=3, color=COLORS[arm], label=LABELS[arm])
    ax.axhline(v1_step_s, ls="--", color="k", lw=1, label=f"V1 ssl_step_s {v1_step_s:.3f} s")
    top = float(timing["step_seconds"].quantile(0.99)) * 1.4 if len(timing) else 1.0
    ax.set(xlabel="update", ylabel="step_seconds (s)", ylim=(0, top),
           title="Q1: SSL step time per update (trainer.step + CUDA sync)")
    ax.legend(loc="upper right", fontsize=8)
    return fig


def fig_ratio(cost: pd.DataFrame, assumption: float) -> Figure:
    """The patch factor: ratio of means with its interval, ratio of medians, per-cycle ratios, end-to-end ratio.

    .. code-block:: python

        fig_ratio(cost, 1.3)
    """
    r = cost[cost["arm"] == "ratio"].reset_index(drop=True)
    r = r[~r["quantity"].str.startswith("planning")]
    fig, ax = plt.subplots(figsize=(8, 0.5 + 0.45 * len(r)))
    y = np.arange(len(r))
    err = np.vstack([r["value"] - r["low"], r["high"] - r["value"]])
    err = np.where(np.isfinite(err), err, 0)
    ax.errorbar(r["value"], y, xerr=err, fmt="o", color="k", capsize=3)
    ax.axvline(assumption, color="C3", ls="--", label=f"planning assumption {assumption:g}")
    ax.axvline(1.0, color="0.5", lw=0.8)
    ax.set_yticks(y, r["quantity"], fontsize=8)
    ax.invert_yaxis()
    ax.set(xlabel="patch / control", title="Q1: patch-loss time factor (95% bootstrap interval over epochs)")
    ax.legend(fontsize=8)
    return fig


def fig_wait(timing: pd.DataFrame) -> Figure:
    """Data wait per update for both arms (log scale), excluded updates shaded.

    .. code-block:: python

        fig_wait(timing)
    """
    fig, ax = plt.subplots(figsize=(11, 3.5))
    _shade_excluded(ax, timing)
    for arm in ARMS:
        a = timing[timing["arm"] == arm]
        ax.plot(a["step"], a["wait_seconds"].clip(lower=1e-5), ".", ms=3, color=COLORS[arm], label=LABELS[arm])
    ax.set(xlabel="update", ylabel="wait_seconds (s, floor 1e-5)", yscale="log",
           title="Q2: data wait per update (time from the previous step's end to the next batch)")
    ax.legend(fontsize=8)
    return fig


def fig_cache_hits(stats: pd.DataFrame) -> Figure:
    """Cumulative stack-cache hit rate per worker over batches, per pilot segment and benchmark.

    .. code-block:: python

        fig_cache_hits(cache_stats)
    """
    stats = stats.assign(panel=np.where(stats["source"] == "pilot",
                                        "pilot: " + stats["arm"].astype(str) + ", cycle " + stats["cycle"].astype(str),
                                        stats["source"]))
    panels = list(dict.fromkeys(stats["panel"]))
    cols = 4
    rows = max(1, -(-len(panels) // cols))
    fig, axes = plt.subplots(rows, cols, figsize=(14, 3 * rows), squeeze=False, sharey=True)
    for ax, panel in zip(axes.flat, panels, strict=False):
        g = stats[stats["panel"] == panel]
        for worker, w in g.groupby("worker"):
            accesses = (w["cum_hits"] + w["cum_misses"]).replace(0, np.nan)
            ax.plot(w["step"], w["cum_hits"] / accesses, lw=1, label=f"worker {worker}")
        ax.set(title=panel, xlabel="update (batch)", ylim=(0, 1.02))
    for ax in axes.flat[len(panels):]:
        ax.set_visible(False)
    axes[0, 0].set_ylabel("cumulative hit rate")
    axes[0, 0].legend(fontsize=6, ncol=2)
    fig.suptitle("Q2: per-worker stack-cache hit rate (each worker holds its own cache)")
    fig.tight_layout()
    return fig


def fig_loader_rates(throughput: pd.DataFrame, step_seconds: Mapping[str, float]) -> Figure:
    """Delivered batches/s of each loader benchmark against the rate each arm consumes.

    .. code-block:: python

        fig_loader_rates(loader_throughput[loader_throughput["source"] == "benchmark"], {"global": 0.36})
    """
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(throughput))
    ax.bar(x, throughput["batches_per_s"], color="0.6")
    for i, row in enumerate(throughput.itertuples()):
        ax.text(i, row.batches_per_s, f"hit {row.hit_rate:.2f}", ha="center", va="bottom", fontsize=8)
    for arm, s in step_seconds.items():
        ax.axhline(1.0 / s, color=COLORS.get(arm, "k"), ls="--", label=f"required by {LABELS.get(arm, arm)}: "
                                                                        f"{1 / s:.2f} batches/s")
    ax.set_xticks(x, throughput["benchmark"], rotation=15, fontsize=8)
    ax.set(ylabel="batches/s (8 workers, loader only)", title="Q2: loader delivery vs GPU consumption")
    ax.legend(fontsize=8)
    return fig


def fig_coverage(coverage: pd.DataFrame) -> Figure:
    """Masked share per patch on the 16 × 16 grid and the share of masked tokens per detector region.

    .. code-block:: python

        fig_coverage(mask_coverage)
    """
    patches = coverage[coverage["kind"] == "patch"].sort_values("patch")
    regions = coverage[coverage["kind"] == "region"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.2))
    image = a.imshow(patches["masked_share"].to_numpy().reshape(GRID), cmap="viridis")
    fig.colorbar(image, ax=a, label="masked share of masked images")
    a.set(title=f"masked share per patch (expected {patches['expected_share'].iloc[0]:g})", xlabel="patch column",
          ylabel="patch row")
    x = np.arange(len(regions))
    b.bar(x - 0.2, regions["share_of_masked"], 0.4, label="share of masked tokens")
    b.bar(x + 0.2, regions["share_of_patches"], 0.4, label="share of patches")
    b.set_xticks(x, regions["region"])
    b.set(title="masked tokens by detector region", ylabel="share")
    b.legend(fontsize=8)
    fig.tight_layout()
    return fig


def fig_training(logs: pd.DataFrame) -> Figure:
    """Global and patch loss, teacher entropy and prototypes used per update for both arms.

    .. code-block:: python

        fig_training(logs)
    """
    fig, axes = plt.subplots(2, 2, figsize=(12, 7), sharex=True)
    for arm in ARMS:
        a = logs[logs["arm"] == arm].sort_values("step")
        if not len(a):
            continue
        glob = a["global_loss"] if "global_loss" in a and a["global_loss"].notna().any() else a["loss"]
        axes[0, 0].plot(a["step"], glob, lw=0.8, color=COLORS[arm], label=LABELS[arm])
        axes[1, 0].plot(a["step"], a["teacher_entropy"], lw=0.8, color=COLORS[arm], label=f"CLS head, {arm}")
        axes[1, 1].plot(a["step"], a["prototypes_used"], lw=0.8, color=COLORS[arm], label=f"CLS head, {arm}")
        if arm == "global_patch" and "patch_loss" in a:
            axes[0, 1].plot(a["step"], a["patch_loss"], lw=0.8, color=COLORS[arm], label="patch loss")
            axes[1, 0].plot(a["step"], a["patch_teacher_entropy"], lw=0.8, ls=":", color=COLORS[arm],
                            label="patch head")
            axes[1, 1].plot(a["step"], a["patch_prototypes_used"], lw=0.8, ls=":", color=COLORS[arm],
                            label="patch head (of 4,096)")
    axes[0, 0].set(title="global loss (DINO CLS + KoLeo)", ylabel="loss")
    axes[0, 1].set(title="masked-patch loss", ylabel="loss")
    axes[1, 0].set(title="teacher target entropy (nats)", xlabel="update")
    axes[1, 1].set(title="prototypes used (argmax over the update's targets)", xlabel="update", yscale="log")
    for ax in axes.flat:
        ax.legend(fontsize=7)
    fig.tight_layout()
    return fig


def fig_qa(summary: pd.DataFrame) -> Figure:
    """Layer-wise patch drift from the original encoder and retrieval rates at each milestone, both arms.

    .. code-block:: python

        fig_qa(spatial_qa)
    """
    fig, (a, b) = plt.subplots(1, 2, figsize=(13, 4.5))
    drift = summary[summary["metric"] == "patch_drift"]
    styles = dict(zip(sorted(drift["update"].unique()), ("-", "--", ":", "-."), strict=False))
    for (arm, update), g in drift.groupby(["arm", "update"]):
        g = g.sort_values("layer")
        a.plot(g["layer"], g["value"], ls=styles.get(update, "-"), marker="o", ms=3, color=COLORS.get(arm, "k"),
               label=f"{arm}, update {update}")
        a.fill_between(g["layer"], g["q25"], g["q75"], color=COLORS.get(arm, "k"), alpha=0.1)
    if len(drift):
        floor = drift.groupby("layer")["floor_max"].max()
        a.plot(floor.index, floor.to_numpy(), color="0.5", lw=1, label="repeat floor (max)")
    # log-like above 1e-6 while keeping the exact zeros of update 0 on the axis
    a.set_yscale("symlog", linthresh=1e-6)
    a.set(xlabel="block", ylabel="|Z - Z_orig| / |Z_orig| (median, IQR)",
          title="patch-token drift from the original encoder")
    a.legend(fontsize=7)
    metrics = ["aligned_top1", "between_material_top1", "shuffled: content-following top1",
               "shifted 1 patch: content-following top1", "shifted 1 patch: position-following top1"]
    rows = summary[summary["metric"].isin(metrics)]
    # bars grouped by arm, then milestone; darker shade = later milestone
    keys = sorted(set(zip(rows["arm"], rows["update"], strict=True)),
                  key=lambda k: (ARMS.index(k[0]) if k[0] in ARMS else len(ARMS), k[1]))
    updates = sorted({update for _, update in keys})
    width = 0.8 / max(len(keys), 1)
    for i, (arm, update) in enumerate(keys):
        g = rows[(rows["arm"] == arm) & (rows["update"] == update)].set_index("metric").reindex(metrics)
        b.bar(np.arange(len(metrics)) + i * width, g["value"], width, color=COLORS.get(arm, "k"),
              alpha=0.35 + 0.65 * updates.index(update) / max(len(updates) - 1, 1), label=f"{arm}, update {update}")
    b.set_xticks(np.arange(len(metrics)) + 0.4 - width / 2,
                 [m.replace(": ", ":\n").replace(" top1", "\ntop1") for m in metrics], fontsize=7)
    b.set(ylabel="same-index / content top-1 rate", title="patch retrieval: aligned, shuffled, shifted")
    b.legend(fontsize=6, ncol=2)
    fig.tight_layout()
    return fig


def fig_run_matrix(totals: pd.DataFrame) -> Figure:
    """Run-matrix GPU-h by component before (V1 rate, assumed factor) and after (measured), with the range.

    .. code-block:: python

        fig_run_matrix(matrix_totals(matrix))
    """
    fig, ax = plt.subplots(figsize=(9, 4))
    x = np.arange(len(totals))
    bottom = np.zeros(len(totals))
    for column, label in (("ssl_gpu_h", "SSL updates"), ("feature_and_head_gpu_h", "features + head fits"),
                          ("data_wait_gpu_h", "data wait")):
        ax.bar(x, totals[column], bottom=bottom, label=label)
        bottom += totals[column].to_numpy()
    for i, total in enumerate(bottom):
        ax.text(i, total, f"{total:.2f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, [f"{r}\ns={s:.3f}, f={f:.2f}" for r, s, f in
                      zip(totals["rates"], totals["ssl_step_s"], totals["patch_factor"], strict=True)], fontsize=8)
    ax.set(ylabel="GPU-h (34 runs)", title="Run matrix before and after Stage 4")
    ax.legend(fontsize=8)
    return fig
