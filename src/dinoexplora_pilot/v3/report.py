"""Read a sealed V3 Stage 1A job folder and draw the master-notebook figures (CPU, no torch, no recomputation).

Every figure reads the saved evidence only (scores, contrasts, strata, curves, localization, canonical Parquet
tables and the fixed panel inputs), so a replayed notebook shows exactly what the job measured.

.. code-block:: python

    job = load_job("/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset/reports/v3/stage_01/job_123")
    fig_contrasts(job["contrasts"])
"""

import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

# Categorical slots 1-3 of the validated default palette, in fixed order: identity follows the arm, never its rank.
ARM_COLORS = {"original": "#257de0", "physical": "#f47230", "poisson_only": "#00b894"}
ARM_LABELS = {"original": "Original DINOv3", "physical": "Physical views", "poisson_only": "Poisson only"}
SEED_STYLE = {-1: "-", 0: "-", 1: "--"}
SEED_MARKER = {-1: "o", 0: "o", 1: "s"}
INK, MUTED, GRID = "#191919", "#666666", "#e5e5e5"
CONDITION_ORDER = ["clean", "nominal_counted", "defocus_p_B", "defocus_m_C", "astig_D", "alpha105_E", "physical_mean"]
PRIMARY_MODELS = ["original", "early_physical_s0_u500", "early_physical_s1_u500", "early_poisson_only_s0_u500",
                  "early_poisson_only_s1_u500"]
TABLES = {"scores": "scores.csv", "contrasts": "contrasts.csv", "strata": "recall_by_intensity.csv",
          "localization": "localization.csv", "parity": "historical_parity.csv", "checks": "checks.csv",
          "audit": "strength_audit.csv", "matrix": "run_matrix.csv", "calibration": "calibration.csv",
          "inventory": "archive_inventory.csv", "fixtures": "metric_fixtures.csv", "changes": "conclusion_changes.csv",
          "bins": "intensity_bins.csv", "families": "family_scores.csv"}


def load_job(folder: Path | str) -> dict[str, Any]:
    """Every saved Stage 1A table that exists in ``folder`` (absent outputs are simply missing keys).

    .. code-block:: python

        job = load_job(os.environ["V3_REPORT_DIR"])
        job["scores"].head()
    """
    folder = Path(folder)
    job: dict[str, Any] = {"folder": folder}
    for key, name in TABLES.items():
        if (folder / name).exists():
            # An empty table (e.g. no conclusion changes) is saved as an empty file.
            job[key] = pd.read_csv(folder / name) if (folder / name).stat().st_size > 1 else pd.DataFrame()
    if (folder / "threshold_curves.parquet").exists():
        job["curves"] = pd.read_parquet(folder / "threshold_curves.parquet")
    for key in ("stage", "decision", "plan", "provenance", "resources", "head_study_crosscheck"):
        if (folder / f"{key}.json").exists():
            job[key] = json.loads((folder / f"{key}.json").read_text())
    return job


def save(fig: Figure, folder: Path | str, name: str) -> None:
    """Write ``figures/<name>.png`` into the job folder only when ``V3_SAVE_FIGURES=1`` (the batch replay).

    A sealed job (one with ``SHA256SUMS``) is never written: a later stage's replay only displays earlier figures.

    .. code-block:: python

        save(fig, job["folder"], "contrasts")
    """
    if os.environ.get("V3_SAVE_FIGURES") != "1" or (Path(folder) / "SHA256SUMS").exists():
        return
    from dinoexplora_pilot.v3.common import load_v3_config, v3_roots

    target = v3_roots(load_v3_config()).guard(Path(folder) / "figures" / f"{name}.png")
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=150, bbox_inches="tight")


def _style(ax: Any) -> None:
    """Recessive axes and grid in the text inks."""
    ax.grid(True, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelcolor=INK, labelsize=8)


def _model_keys(scores: pd.DataFrame, models: Sequence[str] | None) -> list[str]:
    present = scores.model.unique().tolist()
    return [m for m in (models or PRIMARY_MODELS) if m in present]


def _label(row: Mapping[str, Any]) -> str:
    return ARM_LABELS[row["arm"]] + ("" if int(row["seed"]) < 0 else f" s{int(row['seed'])}")


def _arm_legend(fig: Figure, seeds: bool = True) -> None:
    handles = [Line2D([], [], color=c, marker="o", linewidth=2, label=ARM_LABELS[a]) for a, c in ARM_COLORS.items()]
    if seeds:
        handles += [Line2D([], [], color=MUTED, linestyle="-", marker="o", label="seed 0"),
                    Line2D([], [], color=MUTED, linestyle="--", marker="s", label="seed 1")]
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False, fontsize=8)


def fig_tradeoff(scores: pd.DataFrame, x: str = "ap_px2", y: str = "irap_px2__frame_balanced__linear",
                 models: Sequence[str] | None = None) -> Figure:
    """Count AP against intensity-recall AP for every model, one small multiple per condition.

    .. code-block:: python

        fig_tradeoff(job["scores"])
    """
    conditions = [c for c in CONDITION_ORDER if c in set(scores.condition)]
    fig = Figure(figsize=(3.0 * 4, 2.8 * 2), layout="constrained")
    axes = fig.subplots(2, 4).ravel()
    for ax, condition in zip(axes, conditions, strict=False):
        rows = scores[(scores.condition == condition) & scores.model.isin(_model_keys(scores, models))]
        for r in rows.to_dict("records"):
            ax.scatter(r[x], r[y], s=48, color=ARM_COLORS[r["arm"]], marker=SEED_MARKER[int(r["seed"])],
                       edgecolor="white", linewidth=1.5, zorder=3)
        ax.set_title(condition, fontsize=9, color=INK)
        ax.set_xlabel("AP @ 2 px (count)", fontsize=8)
        ax.set_ylabel("IR-AP @ 2 px (frame-balanced)", fontsize=8)
        _style(ax)
    for ax in axes[len(conditions):]:
        ax.set_visible(False)
    _arm_legend(fig)
    return fig


def fig_contrasts(contrasts: pd.DataFrame, metrics: Sequence[str] = ("ap_px2", "irap_px2__frame_balanced__linear",
                                                                     "wrecall_op_px2__frame_balanced__linear",
                                                                     "precision_op_px2"),
                  update: int = 500, planning_delta: float = 0.010) -> Figure:
    """Paired seed-mean contrasts with 95% whole-family intervals; dots are the two per-seed differences.

    The dashed line marks the +0.010 planning value (shown on every panel for scale; it is the registered IR-AP
    planning value only).

    .. code-block:: python

        fig_contrasts(job["contrasts"])
    """
    ct = contrasts[contrasts["update"] == update]
    comparisons = [c for c in ("physical minus original", "poisson_only minus original",
                               "physical minus poisson_only") if c in set(ct.comparison)]
    conditions = [c for c in CONDITION_ORDER if c in set(ct.condition)]
    fig = Figure(figsize=(3.4 * len(comparisons), 2.2 * len(metrics)), layout="constrained")
    axes = np.atleast_2d(fig.subplots(len(metrics), len(comparisons), sharey=True, squeeze=False))
    for i, metric in enumerate(metrics):
        for j, comparison in enumerate(comparisons):
            ax = axes[i, j]
            rows = ct[(ct.metric == metric) & (ct.comparison == comparison)].set_index("condition")
            for k, condition in enumerate(conditions):
                if condition not in rows.index:
                    continue
                r = rows.loc[condition]
                y = len(conditions) - 1 - k
                ax.plot([r.low_95, r.high_95], [y, y], color=INK, linewidth=2, solid_capstyle="round")
                ax.scatter([r.estimate], [y], color=INK, s=36, zorder=3)
                ax.scatter([r.seed0, r.seed1], [y, y], color=MUTED, s=12, marker="|", zorder=4)
            ax.axvline(0, color=MUTED, linewidth=1)
            ax.axvline(planning_delta, color=MUTED, linewidth=1, linestyle="--")
            ax.set_yticks(range(len(conditions)), conditions[::-1], fontsize=8)
            if i == 0:
                ax.set_title(comparison, fontsize=9, color=INK)
            ax.set_xlabel(metric, fontsize=8)
            _style(ax)
    return fig


def fig_rank_recall(strata: pd.DataFrame, stratification: str = "rank_decile", angle: str = "all",
                    models: Sequence[str] | None = None, value: str = "recall") -> Figure:
    """Operating-point recall (0.5, 2 px) by within-frame strength stratum, one small multiple per condition.

    ``rank_decile`` bin 0 is the strongest tenth of each frame's references; ``relative_strength`` bins are
    ``I / frame maximum`` with the locked edges; ``absolute_quartile`` uses V1 training I_G quartiles.

    .. code-block:: python

        fig_rank_recall(job["strata"], "rank_decile")
    """
    rows = strata[(strata.stratification == stratification) & (strata.angle_mrad.astype(str) == str(angle))]
    conditions = [c for c in CONDITION_ORDER if c in set(rows.condition)]
    fig = Figure(figsize=(3.0 * 3, 2.6 * 2), layout="constrained")
    axes = fig.subplots(2, 3, sharex=True, sharey=True).ravel()
    for ax, condition in zip(axes, conditions, strict=False):
        for model in _model_keys(rows, models):
            r = rows[(rows.condition == condition) & (rows.model == model)].sort_values("bin")
            if len(r):
                ax.plot(r["bin"], r[value], color=ARM_COLORS[r.arm.iloc[0]], linewidth=2,
                        linestyle=SEED_STYLE[int(r.seed.iloc[0])], marker=SEED_MARKER[int(r.seed.iloc[0])],
                        markersize=4)
        ax.set_title(condition, fontsize=9, color=INK)
        ax.set_xlabel(f"{stratification} bin (0 = strongest)" if stratification == "rank_decile"
                      else f"{stratification} bin", fontsize=8)
        ax.set_ylabel(value, fontsize=8)
        _style(ax)
    for ax in axes[len(conditions):]:
        ax.set_visible(False)
    _arm_legend(fig)
    return fig


def fig_strength_groups(scores: pd.DataFrame, condition: str = "physical_mean",
                        models: Sequence[str] | None = None) -> Figure:
    """Recall at 0.5 and 2 px for the strongest-K references of each frame, the strongest tenth and weakest quarter.

    .. code-block:: python

        fig_strength_groups(job["scores"], "clean")
    """
    metrics = {"recall_op_px2": "all", "recall_top5_op_px2": "top 5", "recall_top10_op_px2": "top 10",
               "recall_top20_op_px2": "top 20", "recall_strongest_group_op_px2": "strongest 10%",
               "recall_weakest_group_op_px2": "weakest 25%"}
    rows = scores[scores.condition == condition]
    fig = Figure(figsize=(7.5, 3.0), layout="constrained")
    ax = fig.subplots()
    keys = _model_keys(rows, models)
    width = 0.8 / max(len(keys), 1)
    for k, model in enumerate(keys):
        r = rows[rows.model == model].iloc[0]
        x = np.arange(len(metrics)) - 0.4 + (k + 0.5) * width
        ax.bar(x, [r[m] for m in metrics], width=width - 0.02, color=ARM_COLORS[r["arm"]],
               hatch="//" if int(r["seed"]) == 1 else None, edgecolor="white", linewidth=1, label=_label(r))
    ax.set_xticks(range(len(metrics)), list(metrics.values()), fontsize=8)
    ax.set_ylabel("recall at 0.5, 2 px", fontsize=8)
    ax.set_title(f"Strength groups, {condition}", fontsize=9, color=INK)
    ax.legend(fontsize=7, frameon=False, ncol=3)
    _style(ax)
    return fig


def fig_curves(curves: pd.DataFrame, condition: str = "clean", models: Sequence[str] | None = None) -> Figure:
    """Precision against count recall and against frame-balanced intensity recall (ranked matches, 2 px).

    The marker on each curve is the 0.5 operating threshold.

    .. code-block:: python

        fig_curves(job["curves"], "astig_D")
    """
    rows = curves[curves.condition == condition]
    fig = Figure(figsize=(8, 3.2), layout="constrained")
    axes = fig.subplots(1, 2, sharey=True)
    for ax, (xcol, label) in zip(axes, (("recall", "count recall"),
                                        ("wrecall__frame_balanced__linear", "intensity recall (frame-balanced)")),
                                 strict=True):
        for model in _model_keys(rows, models):
            r = rows[rows.model == model].sort_values("threshold")
            color, seed = ARM_COLORS[r.arm.iloc[0]], int(r.seed.iloc[0])
            ax.plot(r[xcol], r["precision"], color=color, linewidth=2, linestyle=SEED_STYLE[seed])
            op = r.iloc[(r.threshold - 0.5).abs().argmin()]
            ax.scatter([op[xcol]], [op["precision"]], color=color, marker=SEED_MARKER[seed], s=40,
                       edgecolor="white", linewidth=1.5, zorder=3)
        ax.set_xlabel(label, fontsize=8)
        ax.set_ylabel("precision", fontsize=8)
        _style(ax)
    fig.suptitle(f"Ranked curves, {condition}", fontsize=9, color=INK)
    _arm_legend(fig)
    return fig


def fig_sweep(localization: pd.DataFrame, condition: str = "clean", models: Sequence[str] | None = None) -> Figure:
    """Operating-point recall and intensity recall against the matching radius, in pixels and in 1/Å.

    .. code-block:: python

        fig_sweep(job["localization"], "clean")
    """
    rows = localization[(localization.kind == "sweep") & (localization.condition == condition)]
    fig = Figure(figsize=(8, 5.6), layout="constrained")
    axes = fig.subplots(2, 2)
    for i, unit in enumerate(("px", "q_inv_A")):
        for j, value in enumerate(("recall", "weighted_recall")):
            ax = axes[j, i]
            for model in _model_keys(rows, models):
                r = rows[(rows.model == model) & (rows.unit == unit)].sort_values("radius")
                if len(r):
                    ax.plot(r.radius, r[value], color=ARM_COLORS[r.arm.iloc[0]], linewidth=2,
                            linestyle=SEED_STYLE[int(r.seed.iloc[0])], marker=SEED_MARKER[int(r.seed.iloc[0])],
                            markersize=4)
            ax.set_xlabel("radius (px)" if unit == "px" else "radius (1/Å)", fontsize=8)
            ax.set_ylabel(value.replace("_", " ") + (" (frame-balanced)" if value != "recall" else ""), fontsize=8)
            _style(ax)
    fig.suptitle(f"Tolerance sweep, {condition}", fontsize=9, color=INK)
    _arm_legend(fig)
    return fig


def fig_strength_audit(audit: pd.DataFrame) -> Figure:
    """Median per-frame total and per-peak A7 strength against depth: why raw pooling would weight thick frames.

    .. code-block:: python

        fig_strength_audit(job["audit"])
    """
    fig = Figure(figsize=(8, 3.0), layout="constrained")
    axes = fig.subplots(1, 2)
    angles = sorted(audit.nominal_alpha_mrad.unique())
    colors = list(ARM_COLORS.values())
    for ax, column, label in zip(axes, ("median_frame_total_I", "median_peak_I"),
                                 ("median frame total I_G", "median peak I_G"), strict=True):
        for k, angle in enumerate(angles):
            r = audit[(audit.nominal_alpha_mrad == angle) & (audit.condition == "clean")].sort_values("depth_A")
            ax.plot(r.depth_A, r[column], color=colors[k % 3], linewidth=2, marker="o", markersize=3,
                    label=f"{angle} mrad")
        ax.set_yscale("log")
        ax.set_xlabel("depth (Å)", fontsize=8)
        ax.set_ylabel(label + " (clean)", fontsize=8)
        _style(ax)
    axes[0].legend(fontsize=7, frameon=False)
    return fig


def fig_reference_strength(folder: Path | str, condition: str = "clean") -> Figure:
    """Distribution of A7 reference strength (log10 I_ref) and of I_ref / frame maximum, by nominal angle.

    .. code-block:: python

        fig_reference_strength(job["folder"], "clean")
    """
    folder = Path(folder)
    refs = pq.read_table(folder / "evidence" / "references" / f"{condition}.parquet",
                         columns=["logical_id", "I_ref", "relative_strength"]).to_pandas()
    frames = pq.read_table(folder / "evidence" / "original" / condition / "frames.parquet",
                           columns=["logical_id", "nominal_alpha_mrad"]).to_pandas()
    refs = refs.merge(frames.astype({"logical_id": str}), on="logical_id")
    fig = Figure(figsize=(8, 3.0), layout="constrained")
    axes = fig.subplots(1, 2)
    colors = list(ARM_COLORS.values())
    for k, (angle, g) in enumerate(refs.groupby("nominal_alpha_mrad")):
        positive = g.I_ref[g.I_ref > 0]
        axes[0].hist(np.log10(positive), bins=80, histtype="step", linewidth=2, color=colors[k % 3],
                     label=f"{angle} mrad ({len(g):,} refs, {int((g.I_ref == 0).sum())} at 0)")
        axes[1].hist(g.relative_strength.dropna(), bins=np.linspace(0, 1, 51), histtype="step", linewidth=2,
                     color=colors[k % 3])
    axes[0].set_xlabel("log10 I_ref (A7 I_G, potential units)", fontsize=8)
    axes[1].set_xlabel("I_ref / frame maximum", fontsize=8)
    axes[1].set_yscale("log")
    for ax in axes:
        ax.set_ylabel("references", fontsize=8)
        _style(ax)
    axes[0].legend(fontsize=7, frameon=False)
    fig.suptitle(f"Accepted A7 references, {condition} (development, 525 frames)", fontsize=9, color=INK)
    return fig


def _frame_tables(folder: Path, model: str, condition: str, frame: str) -> tuple[pd.DataFrame, ...]:
    """References, primary candidates and op_px2 matches of one exposure, read with row filters."""
    key = [("logical_id", "=", frame)]
    refs = pq.read_table(folder / "evidence" / "references" / f"{condition}.parquet", filters=key).to_pandas()
    cands = pq.read_table(folder / "evidence" / model / condition / "candidates.parquet", filters=key).to_pandas()
    matches = pq.read_table(folder / "evidence" / model / condition / "matches.parquet", filters=key).to_pandas()
    return refs, cands[cands.primary], matches[matches.protocol == "op_px2"]


def fig_panel(folder: Path | str, condition: str, frames: Sequence[str], models: Sequence[str],
              roi: Sequence[int]) -> Figure:
    """Aligned image panels of fixed exposures: model input, dataPots target, and each model's detections.

    Columns: measured model input (log window), evaluation-only dataPots target with A7 references (circle area
    grows with sqrt(I_ref / frame maximum)), then per model its heatmap (gray, 0-1) zoomed to the fixed ROI with matched
    references (filled circles), missed references (open circles) and false positives (x, fixed size). Gray contours
    are the decode mask edge (beam cut and detector edge). One pixel is 0.02 1/Å, so the 64-pixel ROI spans 1.28 1/Å.
    Rows are the chosen exposures (one per angle).

    .. code-block:: python

        fig_panel(job["folder"], "clean", plan["panels"]["frames"], PRIMARY_MODELS[::2], roi)
    """
    folder = Path(folder)
    r0, r1, c0, c1 = roi
    with np.load(folder / "panels" / "panel_inputs.npz") as inputs:
        planes = {k: inputs[k] for k in inputs.files}
    fig = Figure(figsize=(2.3 * (2 + len(models)), 2.4 * len(frames)), layout="constrained")
    axes = np.atleast_2d(fig.subplots(len(frames), 2 + len(models), squeeze=False))
    for i, frame in enumerate(frames):
        refs = None
        measured, target = planes[f"{condition}|{frame}|measured"], planes[f"{condition}|{frame}|target"]
        mask = planes[f"{condition}|{frame}|mask"]
        axes[i, 0].imshow(measured, cmap="gray", vmin=0, vmax=1)
        axes[i, 0].set_title(f"input · {frame[-18:]}", fontsize=7, color=INK)
        axes[i, 1].imshow(np.sqrt(target), cmap="gray")
        for j, model in enumerate(models):
            refs, cands, matches = _frame_tables(folder, model, condition, frame)
            with np.load(folder / "partitions" / model / condition / "panel_heatmaps.npz") as maps:
                heat = maps[frame.replace("/", "|")]  # saved under "|" keys by stage01._save_partition
            ax = axes[i, 2 + j]
            ax.imshow(heat[r0:r1, c0:c1], cmap="gray", vmin=0, vmax=1, extent=(c0 - 0.5, c1 - 0.5, r1 - 0.5,
                                                                                    r0 - 0.5))
            hit = refs.ordinal.isin(matches.ordinal)
            tp_rank = set(matches["rank"])
            fp = cands[~cands["rank"].isin(tp_rank)]
            size = 6 + 60 * np.sqrt(refs.relative_strength.fillna(0).to_numpy())
            ax.scatter(refs.col[hit], refs.row[hit], s=size[hit], color=ARM_COLORS["physical"], edgecolor="white",
                       linewidth=0.5, label="matched ref")
            ax.scatter(refs.col[~hit], refs.row[~hit], s=size[~hit], facecolor="none",
                       edgecolor=ARM_COLORS["poisson_only"], linewidth=1, label="missed ref")
            ax.scatter(fp.col, fp.row, s=14, marker="x", color=ARM_COLORS["original"], linewidth=1,
                       label="false positive")
            ax.contour(np.arange(c0, c1), np.arange(r0, r1), mask[r0:r1, c0:c1], levels=[0.5], colors=MUTED,
                       linewidths=0.6)
            ax.set_xlim(c0 - 0.5, c1 - 0.5)
            ax.set_ylim(r1 - 0.5, r0 - 0.5)
            strength = refs.I_ref.to_numpy()
            r_i = strength[hit.to_numpy()].sum() / strength.sum() if strength.sum() > 0 else float("nan")
            ax.set_title(f"{model}\nTP {int(hit.sum())}/{len(refs)}, FP {len(fp)}, R_I {r_i:.2f}", fontsize=7,
                         color=INK)
        if refs is not None:
            size = 4 + 40 * np.sqrt(refs.relative_strength.fillna(0).to_numpy())
            axes[i, 1].scatter(refs.col, refs.row, s=size, facecolor="none", edgecolor=ARM_COLORS["physical"],
                               linewidth=0.6)
        axes[i, 1].contour(mask, levels=[0.5], colors=MUTED, linewidths=0.6)
        axes[i, 1].add_patch(_roi_box(roi))
        axes[i, 1].set_title("dataPots target (sqrt) + A7, decode mask", fontsize=7, color=INK)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    handles, labels = axes[0, -1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=8)
    fig.suptitle(f"{condition}: fixed panel exposures (ROI rows {r0}-{r1}, cols {c0}-{c1})", fontsize=9, color=INK)
    return fig


def _roi_box(roi: Sequence[int]) -> Any:
    from matplotlib.patches import Rectangle

    r0, r1, c0, c1 = roi
    return Rectangle((c0 - 0.5, r0 - 0.5), c1 - c0, r1 - r0, fill=False, edgecolor=ARM_COLORS["poisson_only"],
                     linewidth=1)


def key_table(scores: pd.DataFrame, condition: str = "physical_mean") -> pd.DataFrame:
    """The headline metrics of the primary models on one condition, rounded for display.

    .. code-block:: python

        key_table(job["scores"])
    """
    columns = {"ap_px2": "AP@2px", "irap_px2__frame_balanced__linear": "IR-AP (FB)",
               "irap_px2__raw_pooled__linear": "IR-AP (raw)", "ap_q005": "AP@0.05/Å",
               "irap_q005__frame_balanced__linear": "IR-AP@0.05/Å (FB)",
               "wrecall_op_px2__frame_balanced__linear": "R_I@0.5 (FB)", "recall_op_px2": "recall@0.5",
               "precision_op_px2": "precision@0.5", "fp_per_frame_op_px2": "FP/frame",
               "recall_weakest_group_op_px2": "weakest-25% recall", "recall_top10_op_px2": "top-10 recall"}
    rows = scores[(scores.condition == condition) & scores.model.isin(PRIMARY_MODELS)].set_index("model")
    return rows.loc[[m for m in PRIMARY_MODELS if m in rows.index], list(columns)].rename(columns=columns).round(4)


# ---------------------------------------------------------------------------------------------------------------------
# Stage 1B: archived head-study and Stage 5 exports (clean frames)
# ---------------------------------------------------------------------------------------------------------------------

TABLES_1B = {"scores": "scores.csv", "contrasts": "contrasts.csv", "checks": "checks.csv",
             "parity": "archive_parity.csv", "identity": "identity_checks.csv",
             "contrast_parity": "contrast_parity.csv",
             "changes": "conclusion_changes.csv", "rankings": "rankings.csv", "inventory": "archive_inventory.csv",
             "strata": "recall_by_intensity.csv", "fixtures": "metric_fixtures.csv", "matrix": "run_matrix.csv"}
VIEW_ARM = {"pretrained": "original", "physical": "physical", "poisson_only": "poisson_only"}
HEAD_MARKER = {"linear_early": "o", "spatial_early": "s", "spatial_early_late": "^"}
METRIC_LABEL = {"ap_px2": "AP @ 2 px", "irap_px2__frame_balanced__linear": "IR-AP @ 2 px (frame-balanced)",
                "wrecall_op_px2__frame_balanced__linear": "R_I @ 0.5 (frame-balanced)"}


def load_job_1b(folder: Path | str) -> dict[str, Any]:
    """Every saved Stage 1B table and record in ``folder``.

    .. code-block:: python

        job = load_job_1b(os.environ["V3_REPORT_DIR"])
    """
    folder = Path(folder)
    job: dict[str, Any] = {"folder": folder}
    for key, name in TABLES_1B.items():
        if (folder / name).exists():
            job[key] = pd.read_csv(folder / name) if (folder / name).stat().st_size > 1 else pd.DataFrame()
    for key in ("stage", "decision", "plan", "provenance", "resources"):
        if (folder / f"{key}.json").exists():
            job[key] = json.loads((folder / f"{key}.json").read_text())
    return job


def _views_legend(fig: Figure, extra: Sequence[Line2D] = ()) -> None:
    handles = [Line2D([], [], color=ARM_COLORS[VIEW_ARM[v]], marker="o", linewidth=2,
                      label=ARM_LABELS[VIEW_ARM[v]]) for v in VIEW_ARM] + list(extra)
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False, fontsize=8)


def fig_1b_tradeoff(scores: pd.DataFrame, x: str = "ap_px2", y: str = "irap_px2__frame_balanced__linear") -> Figure:
    """AP against frame-balanced IR-AP for every archived fit: head study (marker = readout) and Stage 5.

    .. code-block:: python

        fig_1b_tradeoff(job["scores"])
    """
    fig = Figure(figsize=(10, 4.2), layout="constrained")
    axes = fig.subplots(1, 2)
    for ax, archive in zip(axes, ("head_study", "stage_05"), strict=True):
        rows = scores[scores.archive == archive]
        for r in rows.to_dict("records"):
            marker = HEAD_MARKER.get(r["head"], "o") if archive == "head_study" else (
                "o" if r["objective"] in ("", "global") or pd.isna(r["objective"]) else "D")
            filled = archive == "head_study" or int(r["families"] or 0) != 63
            color = ARM_COLORS[VIEW_ARM[r["views"]]]
            ax.scatter(r[x], r[y], s=34, marker=marker, color=color if filled else "white", edgecolor=color,
                       linewidth=1.2, zorder=3)
        ax.set_title("Head study (job 62923659)" if archive == "head_study" else "Stage 5 milestones", fontsize=9,
                     color=INK)
        ax.set_xlabel(METRIC_LABEL.get(x, x), fontsize=8)
        ax.set_ylabel(METRIC_LABEL.get(y, y), fontsize=8)
        _style(ax)
    extra = [Line2D([], [], color=MUTED, marker=m, linestyle="", label=h) for h, m in HEAD_MARKER.items()]
    extra += [Line2D([], [], color=MUTED, marker="D", linestyle="", label="global+patch (Stage 5)"),
              Line2D([], [], color=MUTED, marker="o", markerfacecolor="white", linestyle="", label="63 families")]
    _views_legend(fig, extra)
    return fig


def fig_1b_head_study(scores: pd.DataFrame, metrics: Sequence[str] = ("ap_px2", "irap_px2__frame_balanced__linear",
                                                                      "wrecall_op_px2__frame_balanced__linear")
                      ) -> Figure:
    """Head study: each metric against head-fit epochs, one column per readout; seed means with seeds as dots.

    .. code-block:: python

        fig_1b_head_study(job["scores"])
    """
    hs = scores[scores.archive == "head_study"]
    heads = [h for h in HEAD_MARKER if h in set(hs["head"])]
    fig = Figure(figsize=(3.4 * len(heads), 2.4 * len(metrics)), layout="constrained")
    axes = np.atleast_2d(fig.subplots(len(metrics), len(heads), squeeze=False, sharex=True))
    for i, metric in enumerate(metrics):
        for j, head in enumerate(heads):
            ax = axes[i, j]
            for views, g in hs[hs["head"] == head].groupby("views"):
                color = ARM_COLORS[VIEW_ARM[views]]
                mean = g.groupby("epoch")[metric].mean()
                ax.plot(mean.index, mean.to_numpy(), color=color, marker="o", linewidth=2)
                ax.scatter(g.epoch, g[metric], color=color, s=10, alpha=0.6, zorder=3)
            if i == 0:
                ax.set_title(head, fontsize=9, color=INK)
            ax.set_ylabel(METRIC_LABEL.get(metric, metric), fontsize=8)
            ax.set_xlabel("head-fit epochs", fontsize=8)
            _style(ax)
    _views_legend(fig)
    return fig


FOREST_METRICS = ("ap_px2", "irap_px2__frame_balanced__linear", "wrecall_op_px2__frame_balanced__linear")


def fig_1b_forest(contrasts: pd.DataFrame, label: str, metrics: Sequence[str] = FOREST_METRICS,
                  planning_delta: float = 0.010) -> Figure:
    """Seed-mean contrasts with 95% whole-family intervals (rows from ``label``), one column per metric.

    The dashed line is the +0.010 planning value (the registered value for IR-AP; shown for scale elsewhere).

    .. code-block:: python

        fig_1b_forest(ct.assign(row=ct.contrast + " · " + ct.comparison), "row")
    """
    rows = list(dict.fromkeys(contrasts[label]))
    fig = Figure(figsize=(3.6 * len(metrics), 0.9 + 0.24 * len(rows)), layout="constrained")
    axes = np.atleast_1d(fig.subplots(1, len(metrics), sharey=True))
    for ax, metric in zip(axes, metrics, strict=True):
        g = contrasts[contrasts.metric == metric].set_index(label)
        for k, name in enumerate(rows):
            if name not in g.index:
                continue
            r = g.loc[name]
            y = len(rows) - 1 - k
            ax.plot([r.low_95, r.high_95], [y, y], color=INK, linewidth=2, solid_capstyle="round")
            ax.scatter([r.estimate], [y], color=INK, s=24, zorder=3)
            ax.scatter([r.seed0, r.seed1], [y, y], color=MUTED, s=12, marker="|", zorder=4)
        ax.axvline(0, color=MUTED, linewidth=1)
        ax.axvline(planning_delta, color=MUTED, linewidth=1, linestyle="--")
        ax.set_yticks(range(len(rows)), rows[::-1], fontsize=7)
        ax.locator_params(axis="x", nbins=4)  # readable ticks in narrow panels
        ax.set_title(METRIC_LABEL.get(metric, metric), fontsize=9, color=INK)
        _style(ax)
    return fig


def fig_1b_trajectories(scores: pd.DataFrame, metric: str = "irap_px2__frame_balanced__linear") -> Figure:
    """Stage 5: a metric against SSL updates per cohort and schedule; seed means, pretrained (update 0) shared.

    Solid lines are global objectives, dashed lines global+patch.

    .. code-block:: python

        fig_1b_trajectories(job["scores"])
    """
    s5 = scores[scores.archive == "stage_05"]
    pre = s5[s5.views == "pretrained"][metric].mean()
    trained = s5[s5.views != "pretrained"]
    panels = sorted(trained.groupby(["families", "schedule"]).groups)
    fig = Figure(figsize=(3.2 * len(panels), 3.0), layout="constrained")
    axes = np.atleast_1d(fig.subplots(1, len(panels), sharey=True))
    for ax, (fam, sched) in zip(axes, panels, strict=True):
        g = trained[(trained.families == fam) & (trained.schedule == sched)]
        for (objective, views), h in g.groupby(["objective", "views"]):
            mean = h.groupby("update")[metric].mean()
            ax.plot([0, *mean.index], [pre, *mean.to_numpy()], color=ARM_COLORS[VIEW_ARM[views]], marker="o",
                    linewidth=2, linestyle="-" if objective == "global" else "--")
        ax.axhline(pre, color=MUTED, linewidth=1, linestyle=":")
        ax.set_title(f"{int(fam)} families, {int(sched)}-update schedule", fontsize=9, color=INK)
        ax.set_xlabel("SSL updates", fontsize=8)
        ax.set_ylabel(METRIC_LABEL.get(metric, metric), fontsize=8)
        _style(ax)
    _views_legend(fig, [Line2D([], [], color=MUTED, linestyle="-", label="global"),
                        Line2D([], [], color=MUTED, linestyle="--", label="global+patch")])
    return fig


def fig_1b_strength(scores: pd.DataFrame) -> Figure:
    """Strongest-10% against weakest-quarter operating-point recall for every archived fit.

    .. code-block:: python

        fig_1b_strength(job["scores"])
    """
    fig = Figure(figsize=(10, 4.0), layout="constrained")
    axes = fig.subplots(1, 2)
    for ax, archive in zip(axes, ("head_study", "stage_05"), strict=True):
        rows = scores[scores.archive == archive]
        for r in rows.to_dict("records"):
            marker = HEAD_MARKER.get(r["head"], "o") if archive == "head_study" else "o"
            ax.scatter(r["recall_strongest_group_op_px2"], r["recall_weakest_group_op_px2"], s=30, marker=marker,
                       color=ARM_COLORS[VIEW_ARM[r["views"]]], edgecolor="white", linewidth=1, zorder=3)
        ax.set_title("Head study" if archive == "head_study" else "Stage 5 milestones", fontsize=9, color=INK)
        ax.set_xlabel("strongest-10% recall @ 0.5", fontsize=8)
        ax.set_ylabel("weakest-quarter recall @ 0.5", fontsize=8)
        _style(ax)
    _views_legend(fig, [Line2D([], [], color=MUTED, marker=m, linestyle="", label=h) for h, m in HEAD_MARKER.items()])
    return fig


# ---------------------------------------------------------------------------------------------------------------------
# Stage 2A: measurement, visibility, matching, oracle and decoder diagnosis
# ---------------------------------------------------------------------------------------------------------------------

TABLES_2A = {"checks": "checks.csv", "fixtures": "fixtures.csv", "replay": "replay_parity.csv",
             "alignment": "alignment_checks.csv", "misalignment": "misalignment.csv",
             "oracles": "oracle_limits.csv", "oracle_factor": "oracle_by_factor.csv", "sweep": "decoder_sweep.csv",
             "scores": "control_scores.csv", "margins": "control_margins.csv", "failure": "failure_summary.csv",
             "factors": "recall_by_factor.csv", "fp": "fp_context.csv", "strength": "strength_visibility.csv",
             "survival": "target_survival.csv", "bottlenecks": "bottleneck_evidence.csv"}
# The eight error categories take the eight categorical slots in fixed order (adjacent pairs validated).
CATEGORY_COLORS = {"matched": "#257de0", "competed": "#f47230", "below_threshold": "#00b894",
                   "coordinate": "#f2a600", "nms_suppressed": "#ee7fac", "no_max_low_evidence": "#008a17",
                   "no_max_mixed": "#6a4ce2", "no_max_visible": "#ec4647"}
TAG_COLORS = {"evidence": "#257de0", "mixed": "#f47230", "low_evidence": "#00b894"}
ANGLE_COLORS = {"1": "#257de0", "2": "#f47230", "4": "#00b894"}
COMPARISON_COLORS = {"head minus wrong_frame": "#257de0", "head minus mean_map": "#f47230",
                     "head minus template": "#00b894"}


def load_job_2a(folder: Path | str) -> dict[str, Any]:
    """Every saved Stage 2A table and record in ``folder`` (the large Parquet tables are read on demand).

    .. code-block:: python

        job2a = load_job_2a(os.environ["V3_REPORT_DIR_2A"])
    """
    folder = Path(folder)
    job: dict[str, Any] = {"folder": folder}
    for key, name in TABLES_2A.items():
        if (folder / name).exists():
            job[key] = pd.read_csv(folder / name, dtype={"nms_px": str} if key == "oracles" else None) \
                if (folder / name).stat().st_size > 1 else pd.DataFrame()
    for key in ("stage", "decision", "plan", "provenance", "resources"):
        if (folder / f"{key}.json").exists():
            job[key] = json.loads((folder / f"{key}.json").read_text())
    return job


def _rows_for(failure: pd.DataFrame, model: str, conditions: Sequence[str]) -> pd.DataFrame:
    f = failure[(failure.model == model) & failure.condition.isin(conditions)]
    order = {c: i for i, c in enumerate(CONDITION_ORDER)}
    return f.assign(_c=f.condition.map(order), _a=f.angle.map({"all": 0, "1": 1, "2": 2, "4": 4})
                    ).sort_values(["source", "_c", "_a"])


def fig_2a_categories(failure: pd.DataFrame, model: str = "original",
                      conditions: Sequence[str] = ("clean", "nominal_counted", "physical_mean")) -> Figure:
    """Where the references go: one bar per (source, condition, angle) splits all references into the categories.

    Left: share of references (count). Right: share of reference strength (I_ref). "own" is the model's own
    candidates; "wrong_frame" scores a donor frame's candidates against these references, which is the chance level
    of each category for a model with this many candidates.

    .. code-block:: python

        fig_2a_categories(job2a["failure"])
    """
    f = _rows_for(failure, model, conditions)
    groups = list(dict.fromkeys(zip(f.source, f.condition, f.angle, strict=True)))
    fig = Figure(figsize=(10, 0.32 * len(groups) + 1.6), layout="constrained")
    axes = fig.subplots(1, 2, sharey=True)
    for ax, unit, title in ((axes[0], "share_count", "share of references"),
                            (axes[1], "share_strength", "share of reference strength (I_ref)")):
        for y, key in enumerate(groups):
            g = f[(f.source == key[0]) & (f.condition == key[1]) & (f.angle == key[2])].set_index("category")
            left = 0.0
            for category, color in CATEGORY_COLORS.items():
                width = float(g.loc[category, unit]) if category in g.index else 0.0
                ax.barh(y, width, left=left, color=color, edgecolor="white", linewidth=1, height=0.75)
                left += width
        ax.set_xlim(0, 1)
        ax.set_title(title, fontsize=9, color=INK)
        _style(ax)
        ax.grid(False, axis="y")
    axes[0].set_yticks(range(len(groups)))
    axes[0].set_yticklabels([f"{s} · {c} · {a if a == 'all' else a + ' mrad'}" for s, c, a in groups], fontsize=7)
    axes[0].invert_yaxis()
    handles = [Line2D([], [], color=c, linewidth=6, label=k) for k, c in CATEGORY_COLORS.items()]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False, fontsize=8)
    fig.suptitle(f"{model}: error categories at the 2 px operating point (first applicable category wins)",
                 fontsize=9, color=INK)
    return fig


def fig_2a_margins(margins: pd.DataFrame, model: str = "original", metric: str = "irap_px2") -> Figure:
    """Content controls: head minus wrong frame, mean training map and template, per condition and angle.

    Points are estimates; bars are 95% whole-family intervals. A margin near zero means the head adds nothing
    beyond a content-free prior or another specimen's prediction.

    .. code-block:: python

        fig_2a_margins(job2a["margins"])
    """
    m = margins[(margins.model == model) & (margins.metric == metric)
                & margins.comparison.isin(COMPARISON_COLORS)]
    conds = [c for c in CONDITION_ORDER if c in set(m.condition)]
    angles = ["all", "1", "2", "4"]
    fig = Figure(figsize=(11, 0.3 * len(conds) + 1.8), layout="constrained")
    axes = fig.subplots(1, len(angles), sharey=True)
    for ax, angle in zip(axes, angles, strict=True):
        for k, (comparison, color) in enumerate(COMPARISON_COLORS.items()):
            g = m[(m.angle == angle) & (m.comparison == comparison)].set_index("condition")
            ys = [conds.index(c) + 0.22 * (k - 1) for c in g.index]
            ax.errorbar(g.estimate, ys, xerr=[g.estimate - g.low_95, g.high_95 - g.estimate], fmt="o", ms=4,
                        color=color, elinewidth=1.5, capsize=0, label=comparison)
        ax.axvline(0, color=MUTED, linewidth=0.8)
        ax.set_title("all angles" if angle == "all" else f"{angle} mrad", fontsize=9, color=INK)
        ax.set_xlabel(f"{metric} margin", fontsize=8, color=INK)
        _style(ax)
    axes[0].set_yticks(range(len(conds)))
    axes[0].set_yticklabels(conds, fontsize=8)
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=8)
    fig.suptitle(f"{model}: does the head carry specimen content? ({metric}, 95% family intervals)", fontsize=9,
                 color=INK)
    return fig


def fig_2a_decoder(sweep: pd.DataFrame, oracles: pd.DataFrame, condition: str = "clean") -> Figure:
    """Decoder limits: the original head and the rasterized oracle after resuppression at each NMS radius.

    Left: the head's attainable recall (any score, ranked matcher) and operating-point recall. Right: the ideal
    Gaussian target decoded with the same pipeline (its recall is the target/decoder ceiling, not a model claim).

    .. code-block:: python

        fig_2a_decoder(job2a["sweep"], job2a["oracles"])
    """
    fig = Figure(figsize=(10, 3.4), layout="constrained")
    axes = fig.subplots(1, 2)
    s = sweep[sweep.condition == condition]
    o = oracles[(oracles.condition == condition) & (oracles.oracle == "raster") & (oracles.tolerance_px == 2.0)]
    o = o.assign(nms=o.nms_px.astype(float))
    for angle, color in ANGLE_COLORS.items():
        g = s[s.angle == angle].sort_values("nms_px")
        axes[0].plot(g.nms_px, g.attainable_recall_px2, color=color, marker="o", linewidth=2, label=f"{angle} mrad")
        axes[0].plot(g.nms_px, g.recall_op_px2, color=color, marker="s", linewidth=2, linestyle="--")
        h = o[o.angle == angle].sort_values("nms")
        axes[1].plot(h.nms, h.recall_op_px2, color=color, marker="o", linewidth=2, label=f"{angle} mrad")
    axes[0].set_title("original head: attainable (solid) and recall@0.5 (dashed)", fontsize=8, color=INK)
    axes[1].set_title("rasterized oracle: recall@0.5 (ceiling)", fontsize=8, color=INK)
    for ax in axes:
        ax.set_xlabel("NMS radius (px); historical 3 px", fontsize=8, color=INK)
        ax.set_ylabel("recall at 2 px", fontsize=8, color=INK)
        ax.axvline(3, color=MUTED, linewidth=0.8, linestyle=":")
        _style(ax)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=8)
    fig.suptitle(f"{condition}: decoder sweep and target ceiling", fontsize=9, color=INK)
    return fig


def fig_2a_factor(factors: pd.DataFrame, factor: str = "overlap_ratio", model: str = "original",
                  condition: str = "clean") -> Figure:
    """Operating-point recall by factor bin within each nominal angle (95% family intervals; n per bin in labels).

    .. code-block:: python

        fig_2a_factor(job2a["factors"], "nn_spacing_px")
    """
    f = factors[(factors.model == model) & (factors.condition == condition) & (factors.factor == factor)
                & (factors.bin != "undefined")]
    bins = sorted(set(f.bin), key=lambda b: float(b.strip("[(").split(",")[0]) if b[0] in "[(" else 0.0)
    fig = Figure(figsize=(8, 3.4), layout="constrained")
    ax = fig.subplots()
    for angle, color in ANGLE_COLORS.items():
        g = f[f.angle == angle].set_index("bin").reindex(bins)
        x = np.arange(len(bins))
        ax.errorbar(x, g.recall_op, yerr=[g.recall_op - g.recall_low, g.recall_high - g.recall_op], color=color,
                    marker="o", linewidth=2, capsize=0, label=f"{angle} mrad")
    ax.set_xticks(np.arange(len(bins)))
    ax.set_xticklabels(bins, fontsize=7, rotation=30)
    ax.set_xlabel(factor, fontsize=8, color=INK)
    ax.set_ylabel("recall@0.5 at 2 px", fontsize=8, color=INK)
    _style(ax)
    fig.legend(loc="outside lower center", ncol=3, frameon=False, fontsize=8)
    fig.suptitle(f"{model}, {condition}: recall by {factor} within each angle", fontsize=9, color=INK)
    return fig


def fig_2a_fp(fp: pd.DataFrame, condition: str = "clean") -> Figure:
    """False-positive context: share of the original head's operating-point FPs in each class over the share of
    eligible pixels in it (1 = uniform placement), per angle.

    .. code-block:: python

        fig_2a_fp(job2a["fp"])
    """
    f = fp[(fp.condition == condition) & (fp.angle != "all")]
    labels = list(dict.fromkeys(zip(f.feature, f.class_label, strict=True)))
    fig = Figure(figsize=(8, 0.28 * len(labels) + 1.4), layout="constrained")
    ax = fig.subplots()
    y = np.arange(len(labels))
    for k, (angle, color) in enumerate(ANGLE_COLORS.items()):
        g = f[f.angle == angle].set_index(["feature", "class_label"]).reindex(labels)
        ax.barh(y + 0.27 * (k - 1), g.enrichment, height=0.25, color=color, edgecolor="white", linewidth=1,
                label=f"{angle} mrad")
    ax.axvline(1, color=MUTED, linewidth=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{a}: {b}" for a, b in labels], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("FP share / eligible-pixel share (1 = uniform placement)", fontsize=8, color=INK)
    _style(ax)
    ax.grid(False, axis="y")
    fig.legend(loc="outside lower center", ncol=3, frameon=False, fontsize=8)
    fig.suptitle(f"original head, {condition}: where the false positives sit", fontsize=9, color=INK)
    return fig


def fig_2a_tags(strength: pd.DataFrame, condition: str = "clean") -> Figure:
    """Measured evidence of the strongest and weakest references: visibility-tag shares by group and angle.

    .. code-block:: python

        fig_2a_tags(job2a["strength"])
    """
    s = strength[strength.condition == condition].set_index("angle")
    groups = [("strongest_group", "strongest 10%"), ("top10", "top-10 per frame"), ("weakest_group", "weakest 25%")]
    rows = [(g, label, a) for g, label in groups for a in ("1", "2", "4")]
    fig = Figure(figsize=(8, 0.3 * len(rows) + 1.4), layout="constrained")
    ax = fig.subplots()
    for y, (g, label, a) in enumerate(rows):
        left = 0.0
        for tag, color in TAG_COLORS.items():
            width = float(s.loc[a, f"{g}_{tag}"])
            ax.barh(y, width, left=left, color=color, edgecolor="white", linewidth=1, height=0.75)
            left += width
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([f"{label} · {a} mrad" for _, label, a in rows], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("share of references", fontsize=8, color=INK)
    _style(ax)
    ax.grid(False, axis="y")
    handles = [Line2D([], [], color=c, linewidth=6, label=k.replace("_", " ")) for k, c in TAG_COLORS.items()]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=8)
    fig.suptitle(f"{condition}: measured evidence by underlying strength (low evidence under this diagnostic)",
                 fontsize=9, color=INK)
    return fig


def fig_2a_scatter(folder: Path | str, folder_1a: Path | str, condition: str = "clean",
                   measure: str = "snr_dose") -> Figure:
    """Joint distribution of underlying strength (I_ref / frame maximum) and a measured proxy, per angle (hexbin).

    .. code-block:: python

        fig_2a_scatter(job2a["folder"], job["folder"])
    """
    vis = pq.read_table(Path(folder) / "visibility.parquet", filters=[("condition", "=", condition)],
                        columns=["frame_index", "ordinal", measure]).to_pandas()
    refs = pd.read_parquet(Path(folder_1a) / "evidence" / "references" / f"{condition}.parquet",
                           columns=["frame_index", "ordinal", "relative_strength"])
    frames = pd.read_parquet(Path(folder_1a) / "evidence" / "original" / condition / "frames.parquet",
                             columns=["nominal_alpha_mrad"])
    refs = refs.merge(vis.astype({"frame_index": np.int64, "ordinal": np.int64}), on=["frame_index", "ordinal"])
    angle = frames.nominal_alpha_mrad.to_numpy()[refs.frame_index.to_numpy()]
    fig = Figure(figsize=(11, 3.4), layout="constrained")
    axes = fig.subplots(1, 3, sharey=True)
    for ax, a in zip(axes, (1, 2, 4), strict=True):
        keep = (angle == a) & np.isfinite(refs[measure].to_numpy()) & (refs.relative_strength.to_numpy() > 0)
        x = np.log10(refs.relative_strength.to_numpy()[keep])
        y = np.asarray(refs[measure].to_numpy()[keep], dtype=np.float64)
        y = np.sign(y) * np.log10(1 + np.abs(y))
        hb = ax.hexbin(x, y, gridsize=45, cmap="Blues", mincnt=1, bins="log", linewidths=0)
        ax.set_title(f"{a} mrad ({int(keep.sum()):,} refs)", fontsize=8, color=INK)
        ax.set_xlabel("log10 I_ref / frame max", fontsize=8, color=INK)
        _style(ax)
    axes[0].set_ylabel(f"sign · log10(1 + |{measure}|)", fontsize=8, color=INK)
    fig.colorbar(hb, ax=axes, shrink=0.8, label="references (log)")
    fig.suptitle(f"{condition}: underlying strength versus measured {measure}", fontsize=9, color=INK)
    return fig


def fig_2a_nms_panel(folder: Path | str, folder_1a: Path | str, frames: Sequence[str], condition: str = "clean",
                     model: str = "original", roi: Sequence[int] = (150, 214, 150, 214)) -> Figure:
    """Pre/post-NMS maps of the fixed panel exposures, with every reference marked by its error category.

    Gray: the head's heatmap in the ROI. Ink x: post-NMS candidates at score >= 0.5; ink dots: maxima removed by
    the 3 px NMS. Circles: references, colored by category (legend).

    .. code-block:: python

        fig_2a_nms_panel(job2a["folder"], job["folder"], job["plan"]["panels"]["frames"])
    """
    folder, folder_1a = Path(folder), Path(folder_1a)
    r0, r1, c0, c1 = roi
    ids = pd.read_parquet(folder_1a / "evidence" / "original" / condition / "frames.parquet",
                          columns=["logical_id"]).logical_id.tolist()
    cats = pq.read_table(folder / "failure_categories.parquet",
                         filters=[("model", "=", model), ("source", "=", "own"),
                                  ("condition", "=", condition)]).to_pandas()
    sup_all = pd.read_parquet(folder / "replay" / model / f"suppressed_{condition}.parquet")
    fig = Figure(figsize=(3.2 * len(frames), 3.6), layout="constrained")
    axes = np.atleast_1d(fig.subplots(1, len(frames)))
    with np.load(folder_1a / "partitions" / model / condition / "panel_heatmaps.npz") as maps:
        heats = {k: maps[k] for k in maps.files}
    for ax, frame in zip(axes, frames, strict=True):
        i = ids.index(frame)
        refs, cands, _ = _frame_tables(folder_1a, model, condition, frame)
        c = cats[cats.frame_index == i].set_index("ordinal").category.reindex(refs.ordinal).to_numpy()
        sup = sup_all[sup_all.frame_index == i]
        ax.imshow(heats[frame.replace("/", "|")][r0:r1, c0:c1], cmap="gray", vmin=0, vmax=1,
                  extent=(c0 - 0.5, c1 - 0.5, r1 - 0.5, r0 - 0.5))
        ax.scatter(sup.col, sup.row, s=8, color=INK, marker=".", label="suppressed maximum")
        ax.scatter(cands.col, cands.row, s=14, color=INK, marker="x", linewidth=0.8, label="candidate >= 0.5")
        for k, (name, color) in enumerate(CATEGORY_COLORS.items()):
            sel = c == k
            ax.scatter(refs.col[sel], refs.row[sel], s=60, facecolor="none", edgecolor=color, linewidth=1.5,
                       label=name)
        ax.set_xlim(c0 - 0.5, c1 - 0.5)
        ax.set_ylim(r1 - 0.5, r0 - 0.5)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(frame[-18:], fontsize=8, color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=5, frameon=False, fontsize=7)
    fig.suptitle(f"{model}, {condition}: heatmap, candidates, NMS-suppressed maxima and reference categories "
                 f"(ROI rows {r0}-{r1}, cols {c0}-{c1})", fontsize=9, color=INK)
    return fig


# ---------------------------------------------------------------------------------------------------------------------
# Stage 2B: readout layers, patch grid, input representation and two-view features
# ---------------------------------------------------------------------------------------------------------------------

TABLES_2B = {"checks": "checks.csv", "fixtures": "fixtures.csv", "replay": "replay_parity.csv",
             "layer_identity": "layer_identity.csv", "layer_scores": "layer_scores.csv",
             "layer_margins": "layer_margins.csv", "layer_tags": "layer_recall_by_tag.csv",
             "translation_scores": "translation_scores.csv", "translation_contrasts": "translation_contrasts.csv",
             "translation_response": "translation_response.csv", "offsets": "patch_offsets.csv",
             "offset_shares": "patch_offset_shares.csv", "boundary": "boundary_recall.csv",
             "features": "feature_diagnostics.csv", "feature_contrasts": "feature_contrasts.csv",
             "feature_stats": "feature_stats.csv", "pre_stats": "preprocessing_stats.csv",
             "pre_hist": "preprocessing_hist.csv", "pre_contrast": "preprocessing_contrast.csv",
             "evidence": "representation_evidence.csv"}
# Conditions take categorical slots 1-6 in the fixed CONDITION_ORDER (the validated default order).
CONDITION_COLORS = {"clean": "#257de0", "nominal_counted": "#f47230", "defocus_p_B": "#00b894",
                    "defocus_m_C": "#f2a600", "astig_D": "#ee7fac", "alpha105_E": "#008a17",
                    "physical_mean": "#6a4ce2"}
# One-hue sequential blue (steps 100-700) and the blue <-> red diverging pair with a gray midpoint.
SEQUENTIAL_BLUE = ("#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e")
DIVERGING = ("#257de0", "#efefef", "#ec4647")
BLOCKS = (2, 5, 8, 11)


def load_job_2b(folder: Path | str) -> dict[str, Any]:
    """Every saved Stage 2B table and record in ``folder`` (per-encoder Parquet tables are read on demand).

    .. code-block:: python

        job2b = load_job_2b(os.environ["V3_REPORT_DIR_2B"])
    """
    folder = Path(folder)
    job: dict[str, Any] = {"folder": folder}
    for key, name in TABLES_2B.items():
        if (folder / name).exists():
            job[key] = pd.read_csv(folder / name, dtype={"angle": str}) \
                if (folder / name).stat().st_size > 1 else pd.DataFrame()
    for key in ("stage", "decision", "plan", "provenance", "resources", "preprocessing_audit"):
        if (folder / f"{key}.json").exists():
            job[key] = json.loads((folder / f"{key}.json").read_text())
    return job


def _arm_seed(model: str) -> tuple[str, int]:
    """Arm and seed of a primary model name (``original`` has seed -1)."""
    if model == "original":
        return "original", -1
    arm = "physical" if "physical" in model else "poisson_only"
    return arm, int(model.split("_s")[1][0])


def _model_style(model: str) -> dict[str, Any]:
    arm, seed = _arm_seed(model)
    return {"color": ARM_COLORS[arm], "marker": SEED_MARKER[seed], "linestyle": SEED_STYLE[seed],
            "label": ARM_LABELS[arm] + ("" if seed < 0 else f" s{seed}")}


def _cmap(colors: Sequence[str]) -> Any:
    from matplotlib.colors import LinearSegmentedColormap

    return LinearSegmentedColormap.from_list("v3", list(colors))


def _errorbar(ax: Any, x: Sequence[float], g: pd.DataFrame, **kw: Any) -> None:
    """Estimates with 95% family intervals (no-op for an empty selection)."""
    if not len(g):
        return
    ax.errorbar(x, g.estimate, yerr=[g.estimate - g.low_95, g.high_95 - g.estimate], ms=5, elinewidth=1.2,
                capsize=0, linewidth=2, **kw)


def fig_2b_layer_margins(margins: pd.DataFrame, metric: str = "irap_px2",
                         conditions: Sequence[str] = ("clean", "nominal_counted", "physical_mean")) -> Figure:
    """Readout-layer dependence: the archived V2 affine heads' content margin, head minus max(wrong frame, mean map).

    One panel per angle; x is the readout block of the original encoder; bars are 95% whole-family intervals.

    .. code-block:: python

        fig_2b_layer_margins(job2b["layer_margins"])
    """
    m = margins[(margins.comparison == "head minus max(wrong_frame, mean_map)") & (margins.metric == metric)]
    fig = Figure(figsize=(11, 3.2), layout="constrained")
    axes = fig.subplots(1, 4, sharey=True)
    for ax, angle in zip(axes, ("all", "1", "2", "4"), strict=True):
        for k, cond in enumerate(conditions):
            g = m[(m.condition == cond) & (m.angle == angle)].sort_values("block")
            _errorbar(ax, g.block + 0.25 * (k - 1), g, fmt="o-", color=CONDITION_COLORS[cond], label=cond)
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.set_xticks(BLOCKS)
        ax.set_xlim(BLOCKS[0] - 1, BLOCKS[-1] + 1)
        ax.set_xlabel("readout block", fontsize=8, color=INK)
        ax.set_title("all angles" if angle == "all" else f"{angle} mrad", fontsize=9, color=INK)
        _style(ax)
    axes[0].set_ylabel(f"{metric}: head - max(wrong frame, mean map)", fontsize=8, color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=8)
    fig.suptitle("Which readout layer carries specimen content? (original DINOv3, archived V2 affine heads, 20 epochs)",
                 fontsize=9, color=INK)
    return fig


def fig_2b_layer_recall_by_tag(tags: pd.DataFrame, condition: str = "clean", angle: str = "all") -> Figure:
    """Operating-point recall by Stage 2A evidence tag and readout block: own frame versus the wrong-frame donor.

    .. code-block:: python

        fig_2b_layer_recall_by_tag(job2b["layer_tags"])
    """
    t = tags[(tags.condition == condition) & (tags.angle == angle)]
    fig = Figure(figsize=(9, 3.2), layout="constrained")
    axes = fig.subplots(1, 2)
    for k, (tag, color) in enumerate(TAG_COLORS.items()):
        for source, style in (("own", "o-"), ("wrong_frame", "s--")):
            g = t[(t.tag == tag) & (t.source == source)].sort_values("block")
            _errorbar(axes[0], g.block + 0.2 * (k - 1), g, fmt=style, color=color,
                      label=f"{tag.replace('_', ' ')} · {source.replace('_', ' ')}")
        g = t[(t.tag == tag) & (t.source == "own minus wrong_frame")].sort_values("block")
        _errorbar(axes[1], g.block + 0.2 * (k - 1), g, fmt="o-", color=color, label=tag.replace("_", " "))
    axes[0].set_ylabel("recall at the operating point", fontsize=8, color=INK)
    axes[1].set_ylabel("own - wrong frame", fontsize=8, color=INK)
    axes[1].axhline(0, color=MUTED, linewidth=0.8)
    for ax in axes:
        ax.set_xticks(BLOCKS)
        ax.set_xlim(BLOCKS[0] - 1, BLOCKS[-1] + 1)
        ax.set_xlabel("readout block", fontsize=8, color=INK)
        _style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=8)
    fig.suptitle(f"{condition}, {angle if angle == 'all' else angle + ' mrad'}: recall of evidence-tagged and "
                 "low-evidence references by readout block (95% family intervals)", fontsize=9, color=INK)
    return fig


def _shift_order(labels: Sequence[str]) -> list[str]:
    return sorted(set(labels) - {"base"}, key=lambda s: (s.split("_")[0] != "row", int(s.split("_")[1])))


def fig_2b_translation_response(response: pd.DataFrame, angle: str = "all") -> Figure:
    """Do heatmap maxima move with the content or stay on the token grid? Shares of traced maxima per shift.

    .. code-block:: python

        fig_2b_translation_response(job2b["translation_response"])
    """
    r = response[response.angle == angle]
    shifts = _shift_order(r["shift"])
    fig = Figure(figsize=(11, 3.3), layout="constrained")
    axes = fig.subplots(1, 3, sharey=True)
    for ax, q in zip(axes, ("share_follows", "share_stays", "share_other"), strict=True):
        for k, model in enumerate(PRIMARY_MODELS):
            g = r[(r.model == model) & (r.quantity == q)].set_index("shift").reindex(shifts).dropna(subset=["estimate"])
            x = [shifts.index(s) + 0.1 * (k - 2) for s in g.index]
            style = _model_style(model)
            _errorbar(ax, x, g, fmt=style["marker"], color=style["color"], label=style["label"])
        ax.set_xticks(range(len(shifts)))
        ax.set_xticklabels([s.replace("_", " ") + " px" for s in shifts], fontsize=7, rotation=30)
        ax.set_title({"share_follows": "maxima that follow the content", "share_stays": "maxima that stay in place",
                      "share_other": "maxima that do neither"}[q], fontsize=9, color=INK)
        _style(ax)
    axes[0].set_ylabel("share of the first 100 primary maxima", fontsize=8, color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=5, frameon=False, fontsize=8)
    fig.suptitle("Padded input translations: a maximum follows if one lies within 1 px of its moved position "
                 "(clean frames, common support)", fontsize=9, color=INK)
    return fig


def fig_2b_translation_delta(contrasts: pd.DataFrame, metric: str = "irap_px2", angle: str = "all") -> Figure:
    """Paired change of a key metric under each translation (shift minus unshifted, same support and references).

    .. code-block:: python

        fig_2b_translation_delta(job2b["translation_contrasts"])
    """
    c = contrasts[(contrasts.contrast == "shift minus unshifted") & (contrasts.metric == metric)
                  & (contrasts.angle == angle)]
    shifts = _shift_order(c["shift"])
    fig = Figure(figsize=(8, 3.3), layout="constrained")
    ax = fig.subplots()
    for k, model in enumerate(PRIMARY_MODELS):
        g = c[c.subject == model].set_index("shift").reindex(shifts).dropna(subset=["estimate"])
        style = _model_style(model)
        _errorbar(ax, [shifts.index(s) + 0.1 * (k - 2) for s in g.index], g, fmt=style["marker"],
                  color=style["color"], label=style["label"])
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_xticks(range(len(shifts)))
    ax.set_xticklabels([s.replace("_", " ") + " px" for s in shifts], fontsize=8)
    ax.set_ylabel(f"{metric}: shifted - unshifted", fontsize=8, color=INK)
    _style(ax)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=5, frameon=False, fontsize=8)
    fig.suptitle(f"Translation sensitivity of {metric} (95% family intervals; 16 px = one token)", fontsize=9,
                 color=INK)
    return fig


def fig_2b_patch_offsets(offsets: pd.DataFrame, model: str = "original", condition: str = "clean",
                         kinds: Sequence[str] = ("references", "primary", "tp_op", "fp_op")) -> Figure:
    """Sub-patch offset enrichment: log2(share of items at each 16 x 16 offset / share of eligible pixels).

    Blue: under-represented offsets; red: over-represented; gray: as uniform over eligible pixels.

    .. code-block:: python

        fig_2b_patch_offsets(job2b["offsets"])
    """
    o = offsets[(offsets.condition == condition) & (offsets.angle == "all")]
    elig = o[(o.model == "-") & (o.kind == "eligible_pixels")].sort_values("offset_id")["count"].to_numpy(float)
    fig = Figure(figsize=(3.0 * len(kinds) + 1, 3.2), layout="constrained")
    axes = fig.subplots(1, len(kinds))
    maps = []
    for kind in kinds:
        g = o[(o.model == ("-" if kind == "references" else model)) & (o.kind == kind)].sort_values("offset_id")
        c = g["count"].to_numpy(float)
        with np.errstate(divide="ignore", invalid="ignore"):
            maps.append(np.log2((c / c.sum()) / (elig / elig.sum())).reshape(16, 16))
    lim = max(0.5, float(np.nanmax(np.abs(np.where(np.isfinite(np.stack(maps)), np.stack(maps), 0)))))
    for ax, kind, z in zip(axes, kinds, maps, strict=True):
        im = ax.imshow(z, cmap=_cmap(DIVERGING), vmin=-lim, vmax=lim)
        ax.set_title(kind.replace("_", " ") if kind == "references" else f"{model} · {kind.replace('_', ' ')}",
                     fontsize=8, color=INK)
        ax.set_xlabel("column offset (px)", fontsize=7, color=INK)
        ax.tick_params(labelsize=7, colors=MUTED, labelcolor=INK)
    axes[0].set_ylabel("row offset (px)", fontsize=7, color=INK)
    fig.colorbar(im, ax=axes, shrink=0.8, label="log2 enrichment vs eligible pixels")
    fig.suptitle(f"{condition}: where inside the 16 px token do references and candidates fall?", fontsize=9,
                 color=INK)
    return fig


def fig_2b_boundary_recall(boundary: pd.DataFrame, condition: str = "clean", angle: str = "all") -> Figure:
    """Operating-point recall by the reference's distance to the nearest 16 px token boundary.

    .. code-block:: python

        fig_2b_boundary_recall(job2b["boundary"])
    """
    b = boundary[(boundary.condition == condition) & (boundary.angle == angle)]
    bins = list(dict.fromkeys(b.boundary_bin))
    fig = Figure(figsize=(8, 3.3), layout="constrained")
    ax = fig.subplots()
    for k, model in enumerate(PRIMARY_MODELS):
        g = b[(b.model == model) & (b.source == "own")].set_index("boundary_bin").reindex(bins)
        style = _model_style(model)
        _errorbar(ax, np.arange(len(bins)) + 0.08 * (k - 2), g, fmt=style["marker"] + "-", color=style["color"],
                  label=style["label"])
    g = b[(b.model == "original") & (b.source == "wrong_frame")].set_index("boundary_bin").reindex(bins)
    _errorbar(ax, np.arange(len(bins)) + 0.24, g, fmt="o:", color=MUTED, label="Original, wrong frame")
    ax.set_xticks(range(len(bins)))
    ax.set_xticklabels([f"{x} px" for x in bins], fontsize=8)
    ax.set_xlabel("distance to the nearest token boundary", fontsize=8, color=INK)
    ax.set_ylabel("recall at the operating point", fontsize=8, color=INK)
    _style(ax)
    ax.legend(fontsize=7, frameon=False, ncol=3)
    fig.suptitle(f"{condition}: recall against the token grid (95% family intervals)", fontsize=9, color=INK)
    return fig


def fig_2b_feature_statistic(features: pd.DataFrame, statistic: str = "xfam",
                             pairs: Sequence[str] = ("poisson", "counting", "optics_same_field",
                                                     "field_optics_astig_D", "translate_row_16", "stay_row_8"),
                             stratum: str = "all", angle: str = "all", chance: float | None = 1 / 7) -> Figure:
    """One paired feature statistic by readout block and encoder, one panel per view pair.

    .. code-block:: python

        fig_2b_feature_statistic(job2b["features"], "xfam")
    """
    f = features[(features.statistic == statistic) & (features.stratum == stratum) & (features.angle == angle)]
    fig = Figure(figsize=(3.0 * len(pairs), 3.3), layout="constrained")
    axes = fig.subplots(1, len(pairs), sharey=True)
    for ax, pair in zip(axes, pairs, strict=True):
        for k, model in enumerate(PRIMARY_MODELS):
            g = f[(f.encoder == model) & (f.pair == pair)].sort_values("block")
            style = _model_style(model)
            _errorbar(ax, g.block + 0.25 * (k - 2), g, fmt=style["marker"] + "-", color=style["color"],
                      label=style["label"])
        if chance is not None:
            ax.axhline(chance, color=MUTED, linewidth=0.8, linestyle=":")
        ax.set_xticks(BLOCKS)
        ax.set_xlim(BLOCKS[0] - 1, BLOCKS[-1] + 1)
        ax.set_xlabel("block", fontsize=8, color=INK)
        ax.set_title(pair.replace("_", " "), fontsize=8, color=INK)
        _style(ax)
    axes[0].set_ylabel(statistic.replace("_", " "), fontsize=8, color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=5, frameon=False, fontsize=8)
    note = "" if chance is None else f"; dotted: chance {chance:.3f}"
    fig.suptitle(f"Two-view features: {statistic} ({stratum} tokens, {angle if angle == 'all' else angle + ' mrad'}; "
                 f"95% family intervals{note})", fontsize=9, color=INK)
    return fig


def fig_2b_token_panel(folder: Path | str, pair: str = "poisson", model: str = "original",
                       blocks: Sequence[int] = (2, 11)) -> Figure:
    """Per-token maps of one panel frame (the first 4 mrad, 260 A frame): strata, s_match and content margin.

    .. code-block:: python

        fig_2b_token_panel(job2b["folder"])
    """
    folder = Path(folder)
    with np.load(folder / "encoders" / model / f"panel_grids_b{int(blocks[0]):02d}.npz") as z:
        frame = int(z["frame_index"][0])
    pt = pq.read_table(folder / "encoders" / model / "panel_tokens.parquet",
                       filters=[("frame_index", "=", frame)]).to_pandas()
    pt = pt[pt.pair.astype(str) == pair]
    fig = Figure(figsize=(3.0 * (1 + 2 * len(blocks)), 3.2), layout="constrained")
    axes = fig.subplots(1, 1 + 2 * len(blocks))
    code = pt[pt.block == blocks[0]].sort_values("token").stratum_code.to_numpy(float).reshape(16, 16)
    from matplotlib.colors import ListedColormap

    axes[0].imshow(np.where(code < 0, np.nan, code), cmap=ListedColormap(["#efefef", "#84b9f3", "#0e3d7e"]),
                   vmin=-0.5, vmax=2.5)
    axes[0].set_title("strata: background (gray) · reference · evidence", fontsize=7, color=INK)
    for j, b in enumerate(blocks):
        g = pt[pt.block == b].sort_values("token")
        s = axes[1 + 2 * j].imshow(g.s_match.to_numpy(float).reshape(16, 16), cmap=_cmap(SEQUENTIAL_BLUE), vmin=0,
                                   vmax=1)
        axes[1 + 2 * j].set_title(f"block {b}: s_match", fontsize=8, color=INK)
        lim = float(np.nanmax(np.abs(g.content_margin.to_numpy(float))))
        d = axes[2 + 2 * j].imshow(g.content_margin.to_numpy(float).reshape(16, 16), cmap=_cmap(DIVERGING),
                                   vmin=-lim, vmax=lim)
        axes[2 + 2 * j].set_title(f"block {b}: content margin", fontsize=8, color=INK)
        fig.colorbar(d, ax=axes[2 + 2 * j], shrink=0.7)
    fig.colorbar(s, ax=axes[1], shrink=0.7)
    for ax in axes:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"{model}, pair '{pair}', frame {frame}: token maps (white: invalid token)", fontsize=9,
                 color=INK)
    return fig


def fig_2b_preprocessing(hist: pd.DataFrame) -> Figure:
    """Log-window value distribution on eligible pixels per condition and angle (share of pixels per bin).

    .. code-block:: python

        fig_2b_preprocessing(job2b["pre_hist"])
    """
    fig = Figure(figsize=(11, 3.2), layout="constrained")
    axes = fig.subplots(1, 3, sharey=True)
    for ax, a in zip(axes, ("1", "2", "4"), strict=True):
        for cond in [c for c in CONDITION_ORDER if c in set(hist.condition)]:
            g = hist[(hist.condition == cond) & (hist.angle == a)]
            share = g.pixels / g.pixels.sum()
            ax.plot((g.bin_low + g.bin_high) / 2, share, color=CONDITION_COLORS[cond], linewidth=2, label=cond)
        ax.set_yscale("log")
        ax.set_xlabel("window value w (0 = floor, 1 = ceiling)", fontsize=8, color=INK)
        ax.set_title(f"{a} mrad", fontsize=9, color=INK)
        _style(ax)
    axes[0].set_ylabel("share of eligible pixels", fontsize=8, color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=6, frameon=False, fontsize=8)
    fig.suptitle("Model-input window: how the eligible detector pixels fill the log window", fontsize=9, color=INK)
    return fig


def fig_2b_window_contrast(folder: Path | str, folder_1a: Path | str,
                           conditions: Sequence[str] = ("clean", "nominal_counted")) -> Figure:
    """Underlying strength (I_ref) against the reference's aperture contrast in the model-input window (hexbin).

    .. code-block:: python

        fig_2b_window_contrast(job2b["folder"], job["folder"])
    """
    refw = pd.read_parquet(Path(folder) / "reference_window.parquet")
    fig = Figure(figsize=(4.2 * len(conditions) + 1, 3.4), layout="constrained")
    axes = np.atleast_1d(fig.subplots(1, len(conditions), sharey=True))
    for ax, cond in zip(axes, conditions, strict=True):
        refs = pd.read_parquet(Path(folder_1a) / "evidence" / "references" / f"{cond}.parquet", columns=["I_ref"])
        w = refw[refw.condition == cond].contrast_w.to_numpy(np.float64)
        x = refs.I_ref.to_numpy(np.float64)
        keep = np.isfinite(w) & (x > 0)
        hb = ax.hexbin(np.log10(x[keep]), w[keep], gridsize=50, cmap=_cmap(SEQUENTIAL_BLUE), mincnt=1, bins="log",
                       linewidths=0)
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.set_xlabel("log10 I_ref (potential-derived peak height)", fontsize=8, color=INK)
        ax.set_title(f"{cond} ({int(keep.sum()):,} refs)", fontsize=8, color=INK)
        _style(ax)
    axes[0].set_ylabel("window contrast: aperture mean - annulus median", fontsize=8, color=INK)
    fig.colorbar(hb, ax=axes, shrink=0.8, label="references (log)")
    fig.suptitle("Is reference strength preserved by the model-input window?", fontsize=9, color=INK)
    return fig


# ---------------------------------------------------------------------------------------------------------------------
# Stage 3A: frozen-encoder readout study (freeze r2)
# ---------------------------------------------------------------------------------------------------------------------

TABLES_3A = {"checks": "checks.csv", "fixtures": "fixtures.csv", "decoder_fixtures": "decoder_fixtures.csv",
             "parity": "h0_parity.csv", "identity": "identity_checks.csv", "head_fits": "head_fits.csv",
             "parameters": "head_parameter_audit.csv", "curves": "learning_curves.csv",
             "gradient": "task_gradient_audit.csv", "targets": "target_audit.csv", "scores": "scores.csv",
             "contrasts": "contrasts.csv", "margins": "content_margins.csv", "strength": "strength_scores.csv",
             "strength_calibration": "strength_calibration.csv", "score_calibration": "score_calibration.csv",
             "mechanism": "mechanism.csv", "grid": "grid_offsets.csv", "collisions": "offset_collision_audit.csv",
             "families": "family_scores.csv", "tags": "recall_by_tag.csv", "predictions": "prediction_audit.csv"}
# Heads take categorical slots 1-7 in the registered head order (identity is also written on every axis).
HEAD_ORDER = ("H0", "H1", "H2", "H3c", "H3", "H3m", "IMG")
HEAD_COLORS = dict(zip(HEAD_ORDER, ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"),
                       strict=True))
# Budgets (two series) take slots 1 and 2; loss components slots 1-4.
BUDGET_COLORS = {20: "#257de0", 50: "#f47230"}
COMPONENT_COLORS = {"center": "#257de0", "offset": "#f47230", "strength_pos": "#00b894", "strength_bg": "#f2a600"}


def load_job_3a(folder: Path | str) -> dict[str, Any]:
    """Every saved Stage 3A table and record in ``folder`` (partitions and candidates are read on demand).

    .. code-block:: python

        job3a = load_job_3a(os.environ["V3_REPORT_DIR_3A"])
        job3a["selection"]["detector"]["selected"]
    """
    folder = Path(folder)
    job: dict[str, Any] = {"folder": folder}
    for key, name in TABLES_3A.items():
        if (folder / name).exists():
            job[key] = pd.read_csv(folder / name, dtype={"angle": str}) \
                if (folder / name).stat().st_size > 1 else pd.DataFrame()
    for key, name in (("stage", "stage.json"), ("decision", "decision.json"), ("plan", "plan.json"),
                      ("provenance", "provenance.json"), ("resources", "resources.json"), ("inputs", "inputs.json"),
                      ("gate", "imbalance_gate.json"), ("selection", "head_selection.json"),
                      ("protocol", "head_protocol.json")):
        if (folder / name).exists():
            job[key] = json.loads((folder / name).read_text())
    return job


def _segments(ax: Any, pos: Sequence[float], g: pd.DataFrame, color: str, horizontal: bool = False,
              filled: bool = True, label: str | None = None) -> None:
    """Point estimates with their 95% family intervals as plain segments (a point outside its percentile interval
    stays visible; NaN rows are skipped)."""
    for p, r in zip(pos, g.itertuples(index=False), strict=True):
        if not np.isfinite(r.estimate):
            continue
        lo, hi = (r.low_95, r.high_95) if np.isfinite(r.low_95) and np.isfinite(r.high_95) else (r.estimate,) * 2
        line = ([lo, hi], [p, p]) if horizontal else ([p, p], [lo, hi])
        ax.plot(*line, color=color, linewidth=1.6, solid_capstyle="round")
        point = ([r.estimate], [p]) if horizontal else ([p], [r.estimate])
        ax.plot(*point, "o", ms=6, color=color, mfc=color if filled else "white", mew=1.6, label=label)
        label = None


def _forest(ax: Any, labels: Sequence[str], g: pd.DataFrame, offset: float, color: str, filled: bool = True,
            label: str | None = None) -> None:
    """Horizontal estimates with 95% family intervals, one row per label (missing rows skipped)."""
    rows = [(i + offset, g[g.label == lab].iloc[0]) for i, lab in enumerate(labels) if (g.label == lab).any()]
    if rows:
        _segments(ax, [y for y, _ in rows], pd.DataFrame([r for _, r in rows]), color, True, filled, label)


def fig_3a_candidates(contrasts: pd.DataFrame, selection: Mapping[str, Any]) -> Figure:
    """Composite IR-AP and AP of every selectable candidate against H0 e050 (decoded, paired 95% family intervals);
    open markers fail a gate (named), the selected detector is marked.

    .. code-block:: python

        fig_3a_candidates(job3a["contrasts"], job3a["selection"])
    """
    c = contrasts[contrasts.contrast.str.endswith(" - H0/e050") & (contrasts.condition == "physical_mean")].copy()
    c["label"] = c.contrast.str.replace(" - H0/e050", "", regex=False)
    cands = {d["id"]: d for d in selection["candidates"]}
    labels = [cid for cid in cands if cid in set(c.label)]
    fig = Figure(figsize=(10, 0.42 * len(labels) + 1.6), layout="constrained")
    axes = fig.subplots(1, 2, sharey=True)
    for ax, metric, title in zip(axes, ("irap_px2__frame_balanced__linear", "ap_px2"),
                                 ("composite IR-AP @ 2 px - H0 e050", "composite AP @ 2 px - H0 e050"), strict=True):
        g = c[c.metric == metric]
        for b in (20, 50):
            for passed in (True, False):
                ids = [cid for cid in labels if cands[cid]["budget"] == b and all(cands[cid]["gates"].values())
                       == passed]
                _forest(ax, labels, g[g.label.isin(ids)], 0.0, BUDGET_COLORS[b], passed,
                        f"{b} epochs, " + ("passes G1-G4" if passed else "fails a gate"))
        ax.axvline(0, color=MUTED, linewidth=0.8)
        if metric == "ap_px2":
            ax.axvline(float(selection["rules"]["ap_noninferiority"]), color=MUTED, linewidth=0.8, linestyle=":")
        ax.set_title(title, fontsize=9, color=INK)
        _style(ax)
    axes[0].set_yticks(range(len(labels)))
    names = []
    for cid in labels:
        failing = [k for k, v in cands[cid]["gates"].items() if not v]
        mark = "  <- H*" if cid == selection["detector"]["selected"] else ""
        names.append(f"{cid}{' (fails ' + ','.join(failing) + ')' if failing else ''}{mark}")
    axes[0].set_yticklabels(names, fontsize=8)
    axes[0].invert_yaxis()
    handles, labs = axes[0].get_legend_handles_labels()
    keep = dict(zip(labs, handles, strict=True))
    fig.legend(keep.values(), keep.keys(), loc="outside lower center", ncol=4, frameon=False, fontsize=8)
    fig.suptitle("Stage 3A candidates against H0 e050 (original DINOv3, decoded, physical composite)", fontsize=9,
                 color=INK)
    return fig


def fig_3a_content_margins(margins: pd.DataFrame, metric: str = "irap_px2", mode: str = "anchor") -> Figure:
    """Content margin (head - max(wrong frame, mean training map)) by head and angle, clean frames, both budgets.

    .. code-block:: python

        fig_3a_content_margins(job3a["margins"])
    """
    m = margins[(margins.control == "max") & (margins.metric == metric) & (margins["mode"] == mode)]
    heads = [h for h in HEAD_ORDER if h in set(m["head"])]
    fig = Figure(figsize=(11, 3.4), layout="constrained")
    axes = fig.subplots(1, 4, sharey=True)
    for ax, angle in zip(axes, ("all", "1", "2", "4"), strict=True):
        for k, b in enumerate((20, 50)):
            g = m[(m.angle == angle) & (m.budget == b)].set_index("head").reindex(heads).reset_index()
            _segments(ax, np.arange(len(heads)) + 0.15 * (2 * k - 1), g, BUDGET_COLORS[b], label=f"{b} epochs")
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.set_xticks(range(len(heads)))
        ax.set_xticklabels(heads, fontsize=8)
        ax.set_title("all angles" if angle == "all" else f"{angle} mrad", fontsize=9, color=INK)
        _style(ax)
    axes[0].set_ylabel(f"{metric}: head - max(wrong frame, mean map)", fontsize=8, color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False, fontsize=8)
    fig.suptitle(f"Content gate G2 and the 4 mrad mechanism endpoint (clean, {mode} coordinates; H1/H2 = H0's "
                 "centre map)", fontsize=9, color=INK)
    return fig


def fig_3a_contrasts(contrasts: pd.DataFrame, budget: int = 50,
                     metric: str = "irap_px2__frame_balanced__linear") -> Figure:
    """The registered paired contrasts at one budget: clean and physical composite (decoded rows use the full
    metric; integer-anchor rows the light IR-AP).

    .. code-block:: python

        fig_3a_contrasts(job3a["contrasts"], 50)
    """
    reg = contrasts[~contrasts.contrast.str.endswith(" - H0/e050") & (contrasts.angle == "all")
                    & (contrasts.budget == budget)].copy()
    reg = reg[((reg["mode"] == "decoded") & (reg.metric == metric)) | ((reg["mode"] == "anchor")
                                                                       & (reg.metric == "irap_px2"))]
    reg["label"] = reg.contrast + " (" + reg["mode"] + ")"
    labels = list(dict.fromkeys(reg.label))
    fig = Figure(figsize=(7.5, 0.4 * len(labels) + 1.6), layout="constrained")
    ax = fig.subplots()
    for k, cond in enumerate(("clean", "physical_mean")):
        _forest(ax, labels, reg[reg.condition == cond], 0.18 * (2 * k - 1), ("#257de0", "#f47230")[k], label=cond)
    ax.axvline(0, color=MUTED, linewidth=0.8)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("paired difference in IR-AP @ 2 px (95% family interval)", fontsize=8, color=INK)
    _style(ax)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False, fontsize=8)
    fig.suptitle(f"Registered Stage 3A contrasts ({budget} epochs; H0-SA at 50 epochs, clean common support)",
                 fontsize=9, color=INK)
    return fig


def fig_3a_learning_curves(curves: pd.DataFrame) -> Figure:
    """Training (mean of updates, dashed) and clean-development (solid) loss of every component and head per epoch;
    recorded only, never used to stop or select.

    .. code-block:: python

        fig_3a_learning_curves(job3a["curves"])
    """
    heads = [h for h in HEAD_ORDER if h in set(curves["head"])]
    fig = Figure(figsize=(12, 5.6), layout="constrained")
    grid = fig.subplots(2, 4, sharex=True).ravel()
    for ax in grid[len(heads):]:
        ax.set_visible(False)
    axes = grid[:len(heads)]
    for ax, h in zip(axes, heads, strict=True):
        g = curves[curves["head"] == h]
        for comp, color in COMPONENT_COLORS.items():
            for split, style in (("development_clean", "-"), ("train_mean_of_updates", "--")):
                s = g[(g.component == comp) & (g.split == split)].sort_values("epoch")
                if len(s):
                    ax.plot(s.epoch, s.loss, style, color=color, linewidth=2 if style == "-" else 1.2,
                            label=f"{comp} ({'development' if style == '-' else 'training'})")
        for b in (20, 50):
            ax.axvline(b, color=MUTED, linewidth=0.8, linestyle=":")
        ax.set_yscale("log")
        ax.set_title(h, fontsize=9, color=INK)
        ax.set_xlabel("epoch", fontsize=8, color=INK)
        _style(ax)
    for ax in axes[::4]:
        ax.set_ylabel("loss (log scale)", fontsize=8, color=INK)
    # Panels above a hidden slot keep their own epoch labels.
    for ax in axes[max(0, len(heads) - 4):]:
        ax.tick_params(labelbottom=True)
    labels: dict[str, Any] = {}
    for ax in axes:
        for hd, lb in zip(*ax.get_legend_handles_labels(), strict=True):
            labels.setdefault(lb, hd)
    fig.legend(labels.values(), labels.keys(), loc="outside lower center", ncol=4, frameon=False, fontsize=8)
    fig.suptitle("Learning curves (recorded after the imbalance gate; budgets 20 and 50 marked)", fontsize=9,
                 color=INK)
    return fig


def fig_3a_grid_offsets(grid: pd.DataFrame, budget: int = 50, kind: str = "anchor_primary") -> Figure:
    """16 x 16 sub-token offsets of primary candidates on clean frames: log2 of each offset's share x 256 (0 =
    uniform over offsets; the eligible-pixel shares are in mechanism.csv).

    .. code-block:: python

        fig_3a_grid_offsets(job3a["grid"], 50, "refined_primary")
    """
    g = grid[(grid.budget == budget) & (grid.kind == kind)]
    heads = [h for h in HEAD_ORDER if h in set(g["head"])]
    fig = Figure(figsize=(2.3 * len(heads) + 1, 2.6), layout="constrained")
    axes = np.atleast_1d(fig.subplots(1, len(heads)))
    im = None
    for ax, h in zip(axes, heads, strict=True):
        c = g[g["head"] == h].sort_values("offset")["count"].to_numpy(np.float64)
        with np.errstate(divide="ignore"):
            z = np.log2(c / c.sum() * 256).reshape(16, 16)
        im = ax.imshow(np.clip(z, -3, 3), cmap=_cmap(DIVERGING), vmin=-3, vmax=3)
        ax.set_title(h, fontsize=9, color=INK)
        ax.set_xticks([0, 15])
        ax.set_yticks([0, 15])
        ax.tick_params(labelsize=7, colors=MUTED, labelcolor=INK)
    if im is not None:
        fig.colorbar(im, ax=axes, shrink=0.8, label="log2(share x 256)")
    fig.suptitle(f"Where primary candidates fall inside the 16 x 16 px token ({kind.replace('_', ' ')}, "
                 f"{budget} epochs, clean)", fontsize=9, color=INK)
    return fig


def fig_3a_strength_calibration(calibration: pd.DataFrame, condition: str = "clean") -> Figure:
    """Mean reference strength against mean predicted strength per predicted-strength decile of the operating-point
    matches; the dashed line is perfect calibration.

    .. code-block:: python

        fig_3a_strength_calibration(job3a["strength_calibration"])
    """
    c = calibration[calibration.condition == condition]
    heads = [h for h in HEAD_ORDER if h in set(c["head"])]
    fig = Figure(figsize=(3.0 * max(len(heads), 1) + 0.5, 3.1), layout="constrained")
    axes = np.atleast_1d(fig.subplots(1, max(len(heads), 1), sharey=True))
    for ax, h in zip(axes, heads, strict=False):
        values = []
        for b in (20, 50):
            g = c[(c["head"] == h) & (c.budget == b)].sort_values("decile")
            ax.plot(g.mean_predicted, g.mean_reference, "o-", color=BUDGET_COLORS[b], linewidth=2, ms=5,
                    label=f"{b} epochs")
            values += g[["mean_predicted", "mean_reference"]].to_numpy(np.float64).ravel().tolist()
        # Strength spans orders of magnitude: log axes, the identity line over the positive range.
        pos = [v for v in values if np.isfinite(v) and v > 0]
        if pos:
            ax.plot([min(pos), max(pos)], [min(pos), max(pos)], "--", color=MUTED, linewidth=0.8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(h + (" (reference, not selectable)" if h == "IMG" else ""), fontsize=9, color=INK)
        ax.set_xlabel("mean predicted I", fontsize=8, color=INK)
        _style(ax)
    axes[0].set_ylabel("mean reference I_ref", fontsize=8, color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False, fontsize=8)
    fig.suptitle(f"Strength calibration by predicted decile ({condition}, decoded op_px2 matches)", fontsize=9,
                 color=INK)
    return fig


# ---------------------------------------------------------------------------------------------------------------------
# Stage 3B: the archived Stage 1A encoders under the locked Stage 3A readouts
# ---------------------------------------------------------------------------------------------------------------------

TABLES_3B = {"checks": "checks.csv", "fixtures": "fixtures.csv", "parity": "h0_parity.csv",
             "identity": "identity_checks.csv", "reuse": "reuse_checks.csv", "rescoring": "reuse_rescoring.csv",
             "head_fits": "head_fits.csv", "scores": "scores.csv", "contrasts": "encoder_contrasts.csv",
             "heads": "head_contrasts.csv", "interactions": "interaction_contrasts.csv", "img": "img_gaps.csv",
             "margins": "content_margins.csv", "mechanism": "mechanism.csv", "grid": "grid_offsets.csv",
             "strength": "strength_scores.csv", "strength_gates": "strength_gates.csv",
             "strength_contrasts": "strength_contrasts.csv", "strength_calibration": "strength_calibration.csv",
             "strata": "recall_by_stratum.csv", "strata_contrasts": "strata_contrasts.csv",
             "localization": "localization_summary.csv", "collisions": "offset_collision_audit.csv",
             "families": "family_scores.csv", "predictions": "prediction_audit.csv"}
# The three locked detectors take categorical slots 1-3 (identity is also written on every axis).
DETECTOR_ORDER = ("H0/e050", "H0/e020", "H1/e020")
DETECTOR_COLORS = dict(zip(DETECTOR_ORDER, ("#257de0", "#f47230", "#00b894"), strict=True))
COMPARISONS = ("physical - original", "poisson_only - original", "physical - poisson_only")
UNITS = ("original", "early_physical_s0_u500", "early_physical_s1_u500", "early_poisson_only_s0_u500",
         "early_poisson_only_s1_u500", "physical", "poisson_only")
PRIMARY_3B = "irap_px2__frame_balanced__linear"


def load_job_3b(folder: Path | str) -> dict[str, Any]:
    """Every saved Stage 3B table and record in ``folder`` (partitions and candidates are read on demand).

    .. code-block:: python

        job3b = load_job_3b(os.environ["V3_REPORT_DIR_3B"])
        job3b["readings"]["detectors"]["H1/e020"]["reading"]
    """
    folder = Path(folder)
    job: dict[str, Any] = {"folder": folder}
    for key, name in TABLES_3B.items():
        if (folder / name).exists():
            job[key] = pd.read_csv(folder / name, dtype={"angle": str}) \
                if (folder / name).stat().st_size > 1 else pd.DataFrame()
    for key, name in (("stage", "stage.json"), ("decision", "decision.json"), ("plan", "plan.json"),
                      ("provenance", "provenance.json"), ("resources", "resources.json"), ("inputs", "inputs.json"),
                      ("readings", "decision_inputs.json"), ("reuse_record", "reuse_record.json")):
        if (folder / name).exists():
            job[key] = json.loads((folder / name).read_text())
    return job


def _unit_label(unit: str) -> str:
    """Readable encoder or arm name (arms are seed means)."""
    if unit in ARM_LABELS:
        return ARM_LABELS[unit] + ("" if unit == "original" else " (seed mean)")
    arm, seed = _arm_seed(unit)
    return f"{ARM_LABELS[arm]} s{seed}"


def fig_3b_scores(scores: pd.DataFrame, condition: str = "physical_mean") -> Figure:
    """Absolute IR-AP and AP of every encoder under the three locked detectors, with IMG/e020 and IMG/e050 as
    reference lines (95% family intervals).

    .. code-block:: python

        fig_3b_scores(job3b["scores"])
    """
    s = scores[(scores.condition == condition) & (scores.angle == "all")]
    models = [m for m in PRIMARY_MODELS if m in set(s.model)]
    fig = Figure(figsize=(11, 3.6), layout="constrained")
    axes = fig.subplots(1, 2)
    for ax, metric, title in zip(axes, (PRIMARY_3B, "ap_px2"), ("IR-AP @ 2 px", "AP @ 2 px"), strict=True):
        for k, d in enumerate(DETECTOR_ORDER):
            g = s[(s.metric == metric) & (s.detector == d)].set_index("model").reindex(models).reset_index()
            _segments(ax, np.arange(len(models)) + 0.2 * (k - 1), g, DETECTOR_COLORS[d], label=d)
        for d, style in (("IMG/e020", "--"), ("IMG/e050", ":")):
            g = s[(s.metric == metric) & (s.detector == d)]
            if len(g):
                ax.axhline(float(g.estimate.iloc[0]), color=HEAD_COLORS["IMG"], linewidth=1.2, linestyle=style)
                ax.text(len(models) - 0.5, float(g.estimate.iloc[0]), f" {d}", color=INK, fontsize=7, va="center")
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels([_unit_label(m) for m in models], fontsize=7, rotation=20, ha="right")
        ax.set_title(f"{title}, {condition}", fontsize=9, color=INK)
        _style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=8)
    fig.suptitle("Stage 3B: archived encoders under the locked readouts (decoded); IMG is encoder-free", fontsize=9,
                 color=INK)
    return fig


def fig_3b_encoder_contrasts(contrasts: pd.DataFrame, rules: Mapping[str, float],
                             condition: str = "physical_mean") -> Figure:
    """Seed-paired encoder contrasts under each locked detector: IR-AP (planning delta), AP and weakest-quarter recall
    (guard margins) and intensity recall at the operating point (planning value); seeds as small open markers.

    .. code-block:: python

        fig_3b_encoder_contrasts(job3b["contrasts"], job3b["readings"]["rules"])
    """
    c = contrasts[(contrasts.condition == condition) & (contrasts.angle == "all")].copy()
    c["label"] = c.comparison
    panels = ((PRIMARY_3B, "IR-AP", float(rules["planning_delta"])), ("ap_px2", "AP", float(rules["ap_guard"])),
              ("recall_weakest_group_op_px2", "weakest-quarter recall", float(rules["weakest_guard"])),
              ("wrecall_op_px2__frame_balanced__linear", "intensity recall @ op",
               float(rules["intensity_recall_planning"])))
    fig = Figure(figsize=(13, 3.2), layout="constrained")
    axes = fig.subplots(1, 4, sharey=True)
    for ax, (metric, title, line) in zip(axes, panels, strict=True):
        for k, d in enumerate(DETECTOR_ORDER):
            g = c[(c.metric == metric) & (c.detector == d)]
            _forest(ax, list(COMPARISONS), g, 0.22 * (k - 1), DETECTOR_COLORS[d], label=d)
            for i, lab in enumerate(COMPARISONS):
                r = g[g.label == lab]
                if len(r):
                    seeds = [r[s].iloc[0] for s in ("seed0", "seed1") if s in r and np.isfinite(r[s].iloc[0])]
                    ax.plot(seeds, [i + 0.22 * (k - 1)] * len(seeds), "o", ms=3, mfc="white",
                            mec=DETECTOR_COLORS[d], mew=0.8)
        ax.axvline(0, color=MUTED, linewidth=0.8)
        ax.axvline(line, color=MUTED, linewidth=0.8, linestyle=":")
        ax.set_title(f"{title} (dotted {line:+.3f})", fontsize=9, color=INK)
        _style(ax)
    axes[0].set_yticks(range(len(COMPARISONS)))
    axes[0].set_yticklabels(COMPARISONS, fontsize=8)
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    keep = dict(zip(labels, handles, strict=True))
    fig.legend(keep.values(), keep.keys(), loc="outside lower center", ncol=3, frameon=False, fontsize=8)
    fig.suptitle(f"Encoder contrasts ({condition}; seed-paired 95% family intervals; open dots are the two seeds)",
                 fontsize=9, color=INK)
    return fig


def fig_3b_angles(contrasts: pd.DataFrame, detector: str = "H1/e020") -> Figure:
    """Encoder contrasts by nominal angle (decoded IR-AP; all angles uses the full metric) on clean frames and the
    physical composite, for one locked detector.

    .. code-block:: python

        fig_3b_angles(job3b["contrasts"], "H1/e020")
    """
    c = contrasts[(contrasts.detector == detector)]
    c = c[((c.angle == "all") & (c.metric == PRIMARY_3B)) | ((c.angle != "all") & (c.metric == "irap_px2"))].copy()
    c["label"] = c.comparison
    fig = Figure(figsize=(12, 3.0), layout="constrained")
    axes = fig.subplots(1, 4, sharey=True)
    for ax, angle in zip(axes, ("all", "1", "2", "4"), strict=True):
        for k, cond in enumerate(("clean", "physical_mean")):
            _forest(ax, list(COMPARISONS), c[(c.angle == angle) & (c.condition == cond)], 0.18 * (2 * k - 1),
                    ("#257de0", "#f47230")[k], label=cond)
        ax.axvline(0, color=MUTED, linewidth=0.8)
        ax.set_title("all angles" if angle == "all" else f"{angle} mrad", fontsize=9, color=INK)
        _style(ax)
    axes[0].set_yticks(range(len(COMPARISONS)))
    axes[0].set_yticklabels(COMPARISONS, fontsize=8)
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False, fontsize=8)
    fig.suptitle(f"Encoder contrasts by angle under {detector} (IR-AP @ 2 px, seed-paired 95% family intervals)",
                 fontsize=9, color=INK)
    return fig


def fig_3b_head_effects(heads: pd.DataFrame, interactions: pd.DataFrame,
                        condition: str = "physical_mean") -> Figure:
    """Within-encoder head effects (offset refinement at e020; H* against the historical H0/e050) and the registered
    head-by-encoder interactions (composite IR-AP, paired 95% family intervals).

    .. code-block:: python

        fig_3b_head_effects(job3b["heads"], job3b["interactions"])
    """
    h = heads[(heads.condition == condition) & (heads.angle == "all") & (heads.metric == PRIMARY_3B)].copy()
    h["label"] = h.unit
    units = [u for u in UNITS if u in set(h.unit)]
    it = interactions[(interactions.condition == condition) & (interactions.angle == "all")
                      & (interactions.metric == PRIMARY_3B)].copy()
    it["label"] = it.comparison
    fig = Figure(figsize=(12, 0.32 * len(units) + 2.2), layout="constrained")
    axes = fig.subplots(1, 2)
    for k, (lab, color) in enumerate((("H1/e020 - H0/e020", "#00b894"), ("H1/e020 - H0/e050", "#257de0"))):
        _forest(axes[0], units, h[h.contrast == lab], 0.15 * (2 * k - 1), color, label=lab)
    axes[0].set_yticks(range(len(units)))
    axes[0].set_yticklabels([_unit_label(u) for u in units], fontsize=8)
    axes[0].set_title("head effect within encoder", fontsize=9, color=INK)
    for k, (lab, color) in enumerate((("H1/e020 vs H0/e020", "#00b894"), ("H1/e020 vs H0/e050", "#257de0"))):
        _forest(axes[1], list(COMPARISONS), it[it.interaction == lab], 0.15 * (2 * k - 1), color, label=lab)
    axes[1].set_yticks(range(len(COMPARISONS)))
    axes[1].set_yticklabels(COMPARISONS, fontsize=8)
    axes[1].set_title("interaction: [encoder contrast | H1] - [same | H0]", fontsize=9, color=INK)
    for ax in axes:
        ax.axvline(0, color=MUTED, linewidth=0.8)
        ax.invert_yaxis()
        ax.set_xlabel("paired difference in IR-AP @ 2 px", fontsize=8, color=INK)
        _style(ax)
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False, fontsize=7)
    fig.suptitle(f"Offset improvement (head) versus representation improvement (encoder), {condition}", fontsize=9,
                 color=INK)
    return fig


def fig_3b_img_gaps(gaps: pd.DataFrame, condition: str = "physical_mean") -> Figure:
    """IMG minus the locked H* per encoder and arm, all angles and each angle (IR-AP; paired 95% family intervals when
    the reused IMG evidence is comparable).

    .. code-block:: python

        fig_3b_img_gaps(job3b["img"])
    """
    g = gaps[(gaps.condition == condition) & gaps.gap.str.endswith("H1/e020")]
    g = g[((g.angle == "all") & (g.metric == PRIMARY_3B)) | ((g.angle != "all") & (g.metric == "irap_px2"))].copy()
    g["label"] = g.unit
    units = [u for u in UNITS if u in set(g.unit)]
    fig = Figure(figsize=(12, 0.32 * len(units) + 1.9), layout="constrained")
    axes = fig.subplots(1, 4, sharey=True)
    for ax, angle in zip(axes, ("all", "1", "2", "4"), strict=True):
        for k, (lab, color) in enumerate((("IMG/e020 - H1/e020", HEAD_COLORS["IMG"]), ("IMG/e050 - H1/e020",
                                                                                     "#f2a600"))):
            _forest(ax, units, g[(g.angle == angle) & (g.gap == lab)], 0.15 * (2 * k - 1), color, label=lab)
        ax.axvline(0, color=MUTED, linewidth=0.8)
        ax.set_title("all angles" if angle == "all" else f"{angle} mrad", fontsize=9, color=INK)
        _style(ax)
    axes[0].set_yticks(range(len(units)))
    axes[0].set_yticklabels([_unit_label(u) for u in units], fontsize=8)
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False, fontsize=8)
    comparable = bool(g.comparable.all()) if "comparable" in g else False
    fig.suptitle(f"Encoder-free IMG minus H1/e020, IR-AP @ 2 px ({condition}; "
                 + ("paired intervals" if comparable else "NONCOMPARABLE: estimates only")
                 + "; unmatched capacity: a benchmark gap, not a causal effect)", fontsize=9, color=INK)
    return fig


def fig_3b_strength(strength: pd.DataFrame, condition: str = "physical_mean") -> Figure:
    """The secondary H_I endpoint (H2/e020) on every encoder: matched log-MAE improvement over the constant predictor
    and Spearman correlation (95% family intervals).

    .. code-block:: python

        fig_3b_strength(job3b["strength"])
    """
    s = strength[(strength.kind == "draws") & (strength.condition == condition)]
    models = [m for m in PRIMARY_MODELS if m in set(s.model)]
    fig = Figure(figsize=(9, 3.0), layout="constrained")
    axes = fig.subplots(1, 2)
    for ax, metric, title in zip(axes, ("log_mae_improvement", "spearman"),
                                 ("log-MAE improvement over s_train", "Spearman (matched)"), strict=True):
        for i, m in enumerate(models):
            g = s[(s.model == m) & (s.metric == metric)]
            _segments(ax, [i], g, ARM_COLORS[_arm_seed(m)[0]])
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.set_xticks(range(len(models)))
        ax.set_xticklabels([_unit_label(m) for m in models], fontsize=7, rotation=20, ha="right")
        ax.set_title(title, fontsize=9, color=INK)
        _style(ax)
    fig.suptitle(f"Secondary strength endpoint H2/e020 (provisional H_I; {condition}; detections equal H1's)",
                 fontsize=9, color=INK)
    return fig


def fig_3b_margins(mechanism: pd.DataFrame) -> Figure:
    """The 4 mrad clean content margin (own minus max(wrong frame, mean map), IR-AP) of every encoder under each
    locked detector (H0 at integer anchors, H1 refined); diagnostic, never an endpoint.

    .. code-block:: python

        fig_3b_margins(job3b["mechanism"])
    """
    m = mechanism[(mechanism.quantity == "content_margin_irap_4mrad_clean") & (mechanism.comparison.fillna("") == "")]
    models = [u for u in PRIMARY_MODELS if u in set(m.unit)]
    fig = Figure(figsize=(8, 3.2), layout="constrained")
    ax = fig.subplots()
    for k, d in enumerate(DETECTOR_ORDER):
        g = m[m.detector == d].set_index("unit").reindex(models).reset_index()
        _segments(ax, np.arange(len(models)) + 0.2 * (k - 1), g, DETECTOR_COLORS[d], label=d)
    ax.axhline(0, color=MUTED, linewidth=0.8)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([_unit_label(u) for u in models], fontsize=7, rotation=20, ha="right")
    ax.set_ylabel("4 mrad clean content margin (IR-AP)", fontsize=8, color=INK)
    _style(ax)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False, fontsize=8)
    fig.suptitle("Frame-specific content at 4 mrad (diagnostic): above 0 means the head uses this frame's tokens",
                 fontsize=9, color=INK)
    return fig


def fig_3b_overlays(folder_3b: Path | str, folder_3a: Path | str, folder_1a: Path | str, frames: Sequence[str],
                    models: Sequence[str] = ("original", "early_physical_s0_u500", "early_poisson_only_s0_u500"),
                    roi: Sequence[int] = (150, 214, 150, 214), condition: str = "clean") -> Figure:
    """Registered Stage 1A panel exposures with each encoder's H1/e020 detections (refined coordinates): matched
    references filled, missed open (area grows with relative strength), false positives as x, decode-mask edge gray.

    The panel exposures were chosen by a keyed hash before any model was scored. At 1 mrad the Bragg disks are small
    and isolated; at 4 mrad neighbouring disks overlap (median centre spacing about 8 px against 16 px patches).

    .. code-block:: python

        fig_3b_overlays(job3b["folder"], JOB_3A, JOB, [f for f in frames if "/a1/" in f or "/a4/" in f])
    """
    folder_3b, folder_3a, folder_1a = Path(folder_3b), Path(folder_3a), Path(folder_1a)
    r0, r1, c0, c1 = roi
    with np.load(folder_1a / "panels" / "panel_inputs.npz") as inputs:
        planes = {k: inputs[k] for k in inputs.files}
    ids = pd.read_parquet(folder_1a / "evidence" / "original" / condition / "frames.parquet",
                          columns=["logical_id"]).logical_id.astype(str).tolist()
    refs_all = pd.read_parquet(folder_1a / "evidence" / "references" / f"{condition}.parquet",
                               columns=["frame_index", "row", "col", "relative_strength"])
    tables = {}
    for model in models:
        root = folder_3a if model == "original" else folder_3b / "encoders" / model
        cand = pd.read_parquet(root / "candidates" / "H1" / "e020" / f"{condition}.parquet",
                               columns=["frame_index", "rank", "score", "row", "col"])
        match = pd.read_parquet(root / "partitions" / "H1" / "e020" / condition / "matches.parquet")
        tables[model] = (cand, match[match.protocol.astype(str) == "op_px2"])
    fig = Figure(figsize=(2.6 * (1 + len(models)), 2.7 * len(frames)), layout="constrained")
    axes = np.atleast_2d(fig.subplots(len(frames), 1 + len(models), squeeze=False))
    for i, frame in enumerate(frames):
        fi = ids.index(frame)
        measured, mask = planes[f"{condition}|{frame}|measured"], planes[f"{condition}|{frame}|mask"]
        refs = refs_all[refs_all.frame_index == fi]
        axes[i, 0].imshow(measured, cmap="gray", vmin=0, vmax=1)
        axes[i, 0].add_patch(_roi_box(roi))
        angle = frame.split("/")[-2]
        axes[i, 0].set_title(f"input, {angle[1:]} mrad ({'isolated' if angle == 'a1' else 'overlapping'} disks)",
                             fontsize=7, color=INK)
        for j, model in enumerate(models):
            cand, match = tables[model]
            c = cand[(cand.frame_index == fi) & (cand.score >= 0.5)]
            mt = match[match.frame_index == fi]
            hit = refs.index.isin(mt.ref.to_numpy())
            fp = c[~c["rank"].isin(mt["rank"])]
            tp = c[c["rank"].isin(mt["rank"])]
            ax = axes[i, 1 + j]
            ax.imshow(measured[r0:r1, c0:c1], cmap="gray", vmin=0, vmax=1,
                      extent=(c0 - 0.5, c1 - 0.5, r1 - 0.5, r0 - 0.5))
            size = 6 + 60 * np.sqrt(refs.relative_strength.fillna(0).to_numpy())
            ax.scatter(refs.col[hit], refs.row[hit], s=size[hit], color=ARM_COLORS["physical"], edgecolor="white",
                       linewidth=0.5, label="matched reference")
            ax.scatter(refs.col[~hit], refs.row[~hit], s=size[~hit], facecolor="none",
                       edgecolor=ARM_COLORS["poisson_only"], linewidth=1, label="missed reference")
            ax.scatter(tp.col, tp.row, s=6, color=INK, linewidth=0, label="matched detection")
            ax.scatter(fp.col, fp.row, s=14, marker="x", color=ARM_COLORS["original"], linewidth=1,
                       label="false positive")
            ax.contour(np.arange(c0, c1), np.arange(r0, r1), mask[r0:r1, c0:c1], levels=[0.5], colors=MUTED,
                       linewidths=0.6)
            ax.set_xlim(c0 - 0.5, c1 - 0.5)
            ax.set_ylim(r1 - 0.5, r0 - 0.5)
            ax.set_title(f"{_unit_label(model)}\nTP {int(hit.sum())}/{len(refs)}, FP {len(fp)} (whole frame)",
                         fontsize=7, color=INK)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    handles, labels = axes[0, -1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False, fontsize=8)
    fig.suptitle(f"H1/e020 detections on registered panel exposures ({condition}; ROI rows {r0}-{r1}, cols {c0}-{c1})",
                 fontsize=9, color=INK)
    return fig


def fig_3b_strength_calibration(calibration: pd.DataFrame, conditions: Sequence[str] = ("clean", "astig_D")
                                ) -> Figure:
    """Mean reference strength against mean predicted strength per predicted decile of H2/e020's operating-point
    matches, one line per encoder (colour = arm, line style = seed); the dashed line is perfect calibration.

    .. code-block:: python

        fig_3b_strength_calibration(job3b["strength_calibration"])
    """
    fig = Figure(figsize=(4.2 * len(conditions), 3.4), layout="constrained")
    axes = np.atleast_1d(fig.subplots(1, len(conditions), sharey=True))
    for ax, cond in zip(axes, conditions, strict=True):
        c = calibration[calibration.condition == cond]
        values = []
        for model in [m for m in PRIMARY_MODELS if m in set(c.model)]:
            g = c[c.model == model].sort_values("decile")
            ax.plot(g.mean_predicted, g.mean_reference, linewidth=1.6, ms=4, **_model_style(model))
            values += g[["mean_predicted", "mean_reference"]].to_numpy(np.float64).ravel().tolist()
        pos = [v for v in values if np.isfinite(v) and v > 0]
        if pos:
            ax.plot([min(pos), max(pos)], [min(pos), max(pos)], "--", color=MUTED, linewidth=0.8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(cond, fontsize=9, color=INK)
        ax.set_xlabel("mean predicted I", fontsize=8, color=INK)
        _style(ax)
    axes[0].set_ylabel("mean reference I_ref", fontsize=8, color=INK)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=5, frameon=False, fontsize=8)
    fig.suptitle("H2/e020 strength calibration by predicted decile (decoded op_px2 matches)", fontsize=9, color=INK)
    return fig


# ---------------------------------------------------------------------------------------------------------------------
# Stage 3C-1 and 3C-M: frozen DINO tokens added to the image detector, controls and the mechanism diagnostic
# ---------------------------------------------------------------------------------------------------------------------

TABLES_3C = {"checks": "checks.csv", "fixtures": "fixtures.csv", "parity": "parity.csv", "donors": "donor_checks.csv",
             "rescoring": "reuse_rescoring.csv", "head_fits": "head_fits.csv", "scores": "scores.csv",
             "contrasts": "contrasts.csv", "margins": "content_margins.csv", "mechanism": "mechanism.csv",
             "strength": "strength.csv", "strata": "recall_by_stratum.csv", "strata_contrasts": "strata_contrasts.csv",
             "telemetry": "telemetry.csv", "reliance": "reliance.csv", "reliance_contrasts": "reliance_contrasts.csv",
             "probe_scores": "probe_scores.csv", "probe_contrasts": "probe_contrasts.csv", "shift": "shift.csv",
             "predictions": "prediction_audit.csv"}
# The four arms take categorical slots 1-4 (identity is also written on every axis); budgets by marker fill.
ARMS_3C = ("IMG", "HYB-orig", "HYB-wf", "HYB-rp")
ARM_COLORS_3C = dict(zip(ARMS_3C, ("#257de0", "#f47230", "#00b894", "#f2a600"), strict=True))
CONTRASTS_3C = ("delta_IMG", "delta_rp", "delta_wf", "rp_vs_IMG", "wf_vs_IMG")
CONTRAST_LABELS_3C = {"delta_IMG": "HYB-orig - IMG", "delta_rp": "HYB-orig - HYB-rp", "delta_wf": "HYB-orig - HYB-wf",
                      "rp_vs_IMG": "HYB-rp - IMG", "wf_vs_IMG": "HYB-wf - IMG"}
BUDGET_COLORS_3C = {50: "#257de0", 20: "#f47230"}
SOURCES_3C = ("M-rp", "M-pe-na", "M-pe", "M-b2", "M-b11", "IMG_h0")


def load_job_3c(folder: Path | str) -> dict[str, Any]:
    """Every saved Stage 3C-1 table and record in ``folder`` (partitions and candidates are read on demand).

    .. code-block:: python

        job3c = load_job_3c(os.environ["V3_REPORT_DIR_3C"])
        job3c["readings"]["budgets"]["e050"]["reading"]
    """
    folder = Path(folder)
    job: dict[str, Any] = {"folder": folder}
    for key, name in TABLES_3C.items():
        if (folder / name).exists():
            job[key] = pd.read_csv(folder / name, dtype={"angle": str}) \
                if (folder / name).stat().st_size > 1 else pd.DataFrame()
    for key, name in (("stage", "stage.json"), ("decision", "decision.json"), ("plan", "plan.json"),
                      ("provenance", "provenance.json"), ("resources", "resources.json"), ("inputs", "inputs.json"),
                      ("readings", "decision_inputs.json"), ("reuse_record", "reuse_record.json"),
                      ("cost", "inference_cost.json"), ("replay", "replay.json")):
        if (folder / name).exists():
            job[key] = json.loads((folder / name).read_text())
    ss = folder / "seed_similarity"
    for key, name in (("similarity_layers", "layers.csv"), ("similarity_tokens", "tokens.csv")):
        if (ss / name).exists():
            job[key] = pd.read_csv(ss / name)
    if (ss / "summary.json").exists():
        job["similarity"] = json.loads((ss / "summary.json").read_text())
    return job


def fig_3c_scores(scores: pd.DataFrame, condition: str = "physical_mean") -> Figure:
    """Composite IR-AP and AP of every arm (head-seed mean with its 95% family interval; the two head seeds as small
    markers) at e050 (filled, primary) and e020 (open).

    .. code-block:: python

        fig_3c_scores(job3c["scores"])
    """
    s = scores[(scores.condition == condition) & (scores.angle == "all")]
    fig = Figure(figsize=(10, 3.4), layout="constrained")
    axes = fig.subplots(1, 2)
    for ax, metric, title in zip(axes, (PRIMARY_3B, "ap_px2"), ("IR-AP @ 2 px", "AP @ 2 px"), strict=True):
        for k, arm in enumerate(ARMS_3C):
            for j, b in enumerate((50, 20)):
                x = k + 0.18 * (2 * j - 1)
                g = s[(s.metric == metric) & (s.budget == b) & (s.arm == arm)]
                _segments(ax, [x], g[g.seed == "mean"], ARM_COLORS_3C[arm], filled=b == 50)
                pts = g[g.seed != "mean"].estimate.to_numpy(np.float64)
                ax.plot([x + 0.06] * len(pts), pts, "o", ms=3, mfc="white", mec=ARM_COLORS_3C[arm], mew=0.8)
        ax.set_xticks(range(len(ARMS_3C)))
        ax.set_xticklabels(ARMS_3C, fontsize=8)
        ax.set_title(f"{title}, {condition}", fontsize=9, color=INK)
        _style(ax)
    handles = [Line2D([], [], color=MUTED, marker="o", linestyle="", label="e050 seed mean (primary)"),
               Line2D([], [], color=MUTED, marker="o", mfc="white", linestyle="", label="e020 seed mean"),
               Line2D([], [], color=MUTED, marker="o", ms=3, mfc="white", linestyle="", label="single head seed")]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False, fontsize=8)
    fig.suptitle("Stage 3C-1: IMG and the three hybrids (decoded; 95% family intervals)", fontsize=9, color=INK)
    return fig


def fig_3c_contrasts(contrasts: pd.DataFrame, rules: Mapping[str, float], condition: str = "physical_mean") -> Figure:
    """The registered head-seed-paired contrasts at e050 and e020: IR-AP (planning delta dotted), AP and
    weakest-quarter recall (guard margins dotted); the two seeds as small open markers.

    .. code-block:: python

        fig_3c_contrasts(job3c["contrasts"], job3c["readings"]["rules"])
    """
    c = contrasts[(contrasts.condition == condition) & (contrasts.angle == "all")].copy()
    c["label"] = c.contrast
    panels = ((rules["primary"], "IR-AP", float(rules["planning_delta"])),
              (rules["ap_metric"], "AP", float(rules["ap_guard"])),
              (rules["weakest_metric"], "weakest-quarter recall", float(rules["weakest_guard"])))
    fig = Figure(figsize=(12, 3.2), layout="constrained")
    axes = fig.subplots(1, 3, sharey=True)
    for ax, (metric, title, line) in zip(axes, panels, strict=True):
        for k, b in enumerate((50, 20)):
            g = c[(c.metric == metric) & (c.budget == b)]
            off = 0.18 * (2 * k - 1)
            _forest(ax, list(CONTRASTS_3C), g, off, BUDGET_COLORS_3C[b], filled=b == 50, label=e_label(b))
            for i, lab in enumerate(CONTRASTS_3C):
                r = g[g.label == lab]
                if len(r):
                    seeds = [r[s].iloc[0] for s in ("seed0", "seed1") if s in r and np.isfinite(r[s].iloc[0])]
                    ax.plot(seeds, [i + off] * len(seeds), "o", ms=3, mfc="white", mec=BUDGET_COLORS_3C[b], mew=0.8)
        ax.axvline(0, color=MUTED, linewidth=0.8)
        ax.axvline(line, color=MUTED, linewidth=0.8, linestyle=":")
        ax.set_title(f"{title} (dotted {line:+.3f})", fontsize=9, color=INK)
        _style(ax)
    axes[0].set_yticks(range(len(CONTRASTS_3C)))
    axes[0].set_yticklabels([CONTRAST_LABELS_3C[x] for x in CONTRASTS_3C], fontsize=8)
    axes[0].invert_yaxis()
    handles, labels = axes[0].get_legend_handles_labels()
    keep = dict(zip(labels, handles, strict=True))
    fig.legend(keep.values(), keep.keys(), loc="outside lower center", ncol=2, frameon=False, fontsize=8)
    fig.suptitle(f"D contrasts ({condition}; head-seed-paired 95% family intervals; e050 is the registered endpoint)",
                 fontsize=9, color=INK)
    return fig


def e_label(budget: int) -> str:
    """``e050`` for a budget of 50 epochs.

    .. code-block:: python

        e_label(20)   # 'e020'
    """
    return f"e{int(budget):03d}"


def fig_3c_angles(contrasts: pd.DataFrame, budget: int = 50) -> Figure:
    """The registered contrasts by nominal angle (IR-AP; all angles uses the full metric) on clean frames and the
    physical composite.

    .. code-block:: python

        fig_3c_angles(job3c["contrasts"])
    """
    c = contrasts[contrasts.budget == budget]
    c = c[((c.angle == "all") & (c.metric == PRIMARY_3B)) | ((c.angle != "all") & (c.metric == "irap_px2"))].copy()
    c["label"] = c.contrast
    fig = Figure(figsize=(12, 3.0), layout="constrained")
    axes = fig.subplots(1, 4, sharey=True)
    for ax, angle in zip(axes, ("all", "1", "2", "4"), strict=True):
        for k, cond in enumerate(("clean", "physical_mean")):
            _forest(ax, list(CONTRASTS_3C), c[(c.angle == angle) & (c.condition == cond)], 0.18 * (2 * k - 1),
                    ("#257de0", "#f47230")[k], label=cond)
        ax.axvline(0, color=MUTED, linewidth=0.8)
        ax.set_title("all angles" if angle == "all" else f"{angle} mrad", fontsize=9, color=INK)
        _style(ax)
    axes[0].set_yticks(range(len(CONTRASTS_3C)))
    axes[0].set_yticklabels([CONTRAST_LABELS_3C[x] for x in CONTRASTS_3C], fontsize=8)
    axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False, fontsize=8)
    fig.suptitle(f"D contrasts by angle at {e_label(budget)} (IR-AP @ 2 px, head-seed-paired 95% family intervals)",
                 fontsize=9, color=INK)
    return fig


def fig_3c_telemetry(telemetry: pd.DataFrame) -> Figure:
    """Branch telemetry of every hybrid: the per-example RMS ratio (injection over the CNN feature; median with the
    interquartile band over the 64 audit frames) and P's weight norm against the update.

    .. code-block:: python

        fig_3c_telemetry(job3c["telemetry"])
    """
    fig = Figure(figsize=(11, 3.4), layout="constrained")
    axes = fig.subplots(1, 2)
    for fit in sorted(set(telemetry.fit)):
        g = telemetry[telemetry.fit == fit].sort_values("update")
        arm, seed = fit.rsplit("_", 1)
        style = {"color": ARM_COLORS_3C[arm], "linestyle": "-" if seed == "h0" else "--", "marker": "o", "ms": 3}
        x = g["update"].clip(lower=1)
        axes[0].plot(x, g.ratio_median, label=fit, **style)
        axes[0].fill_between(x, g.ratio_q25, g.ratio_q75, color=ARM_COLORS_3C[arm], alpha=0.12, linewidth=0)
        axes[1].plot(x, g.projection_weight_l2, label=fit, **style)
    for ax, title in zip(axes, ("RMS(U16(P z)) / RMS(feature), median and IQR", "||P weight||"), strict=True):
        ax.set_xscale("log")
        ax.set_xlabel("update (0 drawn at 1)", fontsize=8, color=INK)
        ax.set_title(title, fontsize=9, color=INK)
        _style(ax)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=6, frameon=False, fontsize=8)
    fig.suptitle("Token-branch telemetry (read-only; zero at update 0 by construction)", fontsize=9, color=INK)
    return fig


def fig_3c_reliance(reliance_contrasts: pd.DataFrame) -> Figure:
    """Inference-only ablations of HYB-orig e050: own tokens minus donor tokens and minus a zeroed injection, per
    condition and on the composite (IR-AP, head-seed paired). Diagnostic only.

    .. code-block:: python

        fig_3c_reliance(job3c["reliance_contrasts"])
    """
    c = reliance_contrasts[(reliance_contrasts.angle == "all") & (reliance_contrasts.metric == "irap_px2")].copy()
    c["label"] = c.condition
    conds = [x for x in CONDITION_ORDER if x in set(c.condition)]
    fig = Figure(figsize=(7, 0.35 * len(conds) + 2.0), layout="constrained")
    ax = fig.subplots()
    for k, (lab, color) in enumerate((("own - donor_tokens", "#257de0"), ("own - zero_injection", "#f47230"))):
        _forest(ax, conds, c[c.contrast == lab], 0.15 * (2 * k - 1), color, label=lab)
    ax.set_yticks(range(len(conds)))
    ax.set_yticklabels(conds, fontsize=8)
    ax.invert_yaxis()
    ax.axvline(0, color=MUTED, linewidth=0.8)
    ax.set_xlabel("paired difference in IR-AP @ 2 px (light key metric)", fontsize=8, color=INK)
    _style(ax)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside lower center", ncol=2, frameon=False, fontsize=8)
    fig.suptitle("Reliance on the tokens at inference (HYB-orig e050; diagnostic)", fontsize=9, color=INK)
    return fig


def fig_3c_probes(probe_scores: pd.DataFrame, probe_contrasts: pd.DataFrame) -> Figure:
    """3C-M: anchor IR-AP of every linear probe and the IMG_h0 anchors (clean and composite), and the registered
    probe comparisons on clean frames (single head seed, 95% family intervals).

    .. code-block:: python

        fig_3c_probes(job3c["probe_scores"], job3c["probe_contrasts"])
    """
    s = probe_scores[(probe_scores.kind == "light") & (probe_scores.angle == "all")
                     & (probe_scores.metric == "irap_px2")].copy()
    s["label"] = s.source
    c = probe_contrasts[(probe_contrasts.angle == "all") & (probe_contrasts.metric == "irap_px2")
                        & (probe_contrasts.condition == "clean")].copy()
    c["label"] = c.contrast
    labels = [x for x in dict.fromkeys(c.contrast) if not x.endswith("- IMG_h0")]
    fig = Figure(figsize=(12, 3.4), layout="constrained")
    axes = fig.subplots(1, 2)
    for k, cond in enumerate(("clean", "physical_mean")):
        _forest(axes[0], list(SOURCES_3C), s[s.condition == cond], 0.15 * (2 * k - 1), ("#257de0", "#f47230")[k],
                label=cond)
    axes[0].set_yticks(range(len(SOURCES_3C)))
    axes[0].set_yticklabels(SOURCES_3C, fontsize=8)
    axes[0].set_title("anchor IR-AP @ 2 px (light)", fontsize=9, color=INK)
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False, fontsize=7)
    _forest(axes[1], labels, c, 0.0, "#257de0")
    axes[1].set_yticks(range(len(labels)))
    axes[1].set_yticklabels(labels, fontsize=8)
    axes[1].axvline(0, color=MUTED, linewidth=0.8)
    axes[1].set_title("registered comparisons, clean", fontsize=9, color=INK)
    for ax in axes:
        ax.invert_yaxis()
        _style(ax)
    fig.suptitle("3C-M: random patch, DINO patch embedding (affine / non-affine LN), block 2 and block 11 probes",
                 fontsize=9, color=INK)
    return fig


def fig_3c_shift(shift: pd.DataFrame, metric: str = "irap_px2") -> Figure:
    """The half-patch (8, 8) shift test on clean frames: each source's response (shifted minus unshifted, maps moved
    back and decoded on one common support) and its response minus IMG_h0's.

    .. code-block:: python

        fig_3c_shift(job3c["shift"])
    """
    s = shift[(shift.angle == "all") & (shift.metric == metric)].copy()
    s["label"] = s.source
    fig = Figure(figsize=(10, 3.2), layout="constrained")
    axes = fig.subplots(1, 2, sharey=True)
    for ax, q, title in zip(axes, ("response", "response_minus_IMG"),
                            ("shifted - unshifted", "response - IMG_h0 response"), strict=True):
        _forest(ax, list(SOURCES_3C), s[s.quantity == q], 0.0, "#257de0")
        ax.axvline(0, color=MUTED, linewidth=0.8)
        ax.set_title(f"{title} ({metric})", fontsize=9, color=INK)
        _style(ax)
    axes[0].set_yticks(range(len(SOURCES_3C)))
    axes[0].set_yticklabels(SOURCES_3C, fontsize=8)
    axes[0].invert_yaxis()
    fig.suptitle("Half-patch shift (8, 8 px) on clean frames (95% family intervals; diagnostic)", fontsize=9, color=INK)
    return fig


def fig_3c_seed_similarity(layers: pd.DataFrame, tokens: pd.DataFrame) -> Figure:
    """Archived SSL encoders seed against seed and against the original: per-layer ``||A - B||`` relative to the mean
    adaptation displacement, and the median token cosine of blocks 2 and 11 (audit training and clean development
    frames).

    .. code-block:: python

        fig_3c_seed_similarity(job3c["similarity_layers"], job3c["similarity_tokens"])
    """
    fig = Figure(figsize=(12, 3.6), layout="constrained")
    axes = fig.subplots(1, 2)
    pairs = list(dict.fromkeys(layers.pair))
    colors = dict(zip(pairs, CATEGORY_COLORS.values(), strict=False))
    order = sorted(set(layers.layer), key=lambda x: (not x.startswith("block"), x))
    for p in pairs:
        g = layers[layers.pair == p].set_index("layer").reindex(order)
        axes[0].plot(range(len(order)), g.relative_to_adaptation, marker="o", ms=3, color=colors[p], label=p)
    axes[0].set_xticks(range(len(order)))
    axes[0].set_xticklabels(order, fontsize=6, rotation=60, ha="right")
    axes[0].set_title("||A - B|| / mean ||adaptation|| per layer", fontsize=9, color=INK)
    t = tokens[tokens.frames == "dev_clean"]
    for k, p in enumerate(pairs):
        g = t[t.pair == p].sort_values("block")
        axes[1].bar(np.arange(len(g)) + 0.12 * (k - len(pairs) / 2), g.cosine_median, width=0.12, color=colors[p])
    axes[1].set_xticks(range(len(sorted(set(t.block)))))
    axes[1].set_xticklabels([f"block {b}" for b in sorted(set(t.block))], fontsize=8)
    axes[1].set_title("median token cosine (clean development frames)", fontsize=9, color=INK)
    for ax in axes:
        _style(ax)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3, frameon=False, fontsize=7)
    fig.suptitle("Archived SSL seed similarity (no SSL training; diagnostic)", fontsize=9, color=INK)
    return fig


# ---------------------------------------------------------------------------------------------------------------------
# Stage 3C replay r3: common false-positive budgets, error anatomy and the direct SSL check (saved predictions)
# ---------------------------------------------------------------------------------------------------------------------

TABLES_3CR = {"checks": "checks.csv", "fixtures": "fixtures.csv", "parity": "parity.csv",
              "decision_parity": "decision_parity.csv", "operating": "operating.csv", "contrasts": "contrasts.csv",
              "rate_match": "rate_match.csv", "localization": "localization_matched.csv",
              "transitions": "transitions.csv", "curves": "curves.csv", "family_effects": "family_effects.csv"}
RULES_3CR = ("B25", "B50", "B100", "B650", "B850", "R050", "END")
# Arms keep their Stage 3B/3C identities (categorical slots 1-3 in fixed order).
PANEL_ARMS_3CR = {"A": {"IMG": ARM_COLORS_3C["IMG"], "HYB-orig": ARM_COLORS_3C["HYB-orig"],
                        "HYB-wf": ARM_COLORS_3C["HYB-wf"]},
                  "B": {"original": ARM_COLORS["original"], "physical": ARM_COLORS["physical"],
                        "poisson_only": ARM_COLORS["poisson_only"]}}
# The four reference categories take categorical slots 1-4 in fixed order (identity, never rank).
CATEGORY_COLORS_3CR = {"found": "#257de0", "generation": "#f47230", "ranking": "#00b894", "competing": "#f2a600"}
CATEGORY_LABELS_3CR = {"found": "found", "generation": "candidate generation", "ranking": "confidence ranking",
                       "competing": "competing assignment"}
CONTRAST_COLORS_3CR = {"A1": "#257de0", "A2": "#f47230", "A3": "#00b894", "B1": "#257de0", "B2": "#f47230",
                       "B3": "#00b894"}


def load_job_3cr(folder: Path | str) -> dict[str, Any]:
    """Every saved table and record of a Stage 3C replay job (partitions are read on demand).

    .. code-block:: python

        job3cr = load_job_3cr(os.environ["V3_REPORT_DIR_3CR"])
        job3cr["readings"]["panel_B"]["answer"]
    """
    folder = Path(folder)
    job: dict[str, Any] = {"folder": folder}
    for key, name in TABLES_3CR.items():
        if (folder / name).exists():
            job[key] = pd.read_csv(folder / name, dtype={"scope": str}) \
                if (folder / name).stat().st_size > 1 else pd.DataFrame()
    for key in ("stage", "decision", "plan", "provenance", "resources", "inputs", "readings"):
        if (folder / f"{key}.json").exists():
            job[key] = json.loads((folder / f"{key}.json").read_text())
    return job


def composite_curves_3cr(curves: pd.DataFrame, weights: Mapping[str, float]) -> pd.DataFrame:
    """Point-row curves on the physical composite (condition-weighted at each common budget), seed means per arm.

    A budget row is defined only when all four conditions define it. ``budget`` is ``inf`` at the end of the list.

    .. code-block:: python

        comp = composite_curves_3cr(job3cr["curves"], job3cr["plan"]["physical_weights"])
    """
    c = curves.copy()
    c["budget"] = np.where(c.end_of_list.astype(bool), np.inf, c.budget.astype(np.float64))
    metrics = [m for m in ("fp_per_frame", "precision", "recall", "wrecall", "recall_weak", "recall_strong", "mae")
               if m in c]
    w = c.condition.map(weights).to_numpy(np.float64)
    for m in metrics:
        c[m] = c[m].to_numpy(np.float64) * w
    per_seed = c.groupby(["panel", "arm", "seed", "budget"])[metrics].sum(min_count=len(weights)).reset_index()
    return per_seed.groupby(["panel", "arm", "budget"])[metrics].mean().reset_index()


def fig_3cr_curves(curves: pd.DataFrame, weights: Mapping[str, float], budgets: Sequence[float] = (25, 50, 100, 650,
                                                                                                    850)) -> Figure:
    """Complete recall-versus-FP curves (physical composite, seed means, point row): overall, intensity-weighted,
    strongest-tenth and weakest-quarter recall for both panels; the frozen budgets dotted, the end of the list ringed.

    .. code-block:: python

        fig_3cr_curves(job3cr["curves"], job3cr["plan"]["physical_weights"])
    """
    comp = composite_curves_3cr(curves, weights)
    metrics = (("recall", "overall recall"), ("wrecall", "intensity-weighted recall"),
               ("recall_strong", "strongest-10% recall"), ("recall_weak", "weakest-quarter recall"))
    fig = Figure(figsize=(13, 6.2), layout="constrained")
    axes = fig.subplots(2, 4, sharex=True, sharey=True)
    for row, panel in enumerate(("A", "B")):
        for col, (m, title) in enumerate(metrics):
            ax = axes[row, col]
            for arm, color in PANEL_ARMS_3CR[panel].items():
                g = comp[(comp.panel == panel) & (comp.arm == arm)].sort_values("budget")
                g = g[g.fp_per_frame > 0]
                ax.plot(g.fp_per_frame, g[m], color=color, linewidth=2, label=arm)
                end = g[np.isinf(g.budget)]
                ax.plot(end.fp_per_frame, end[m], "o", ms=6, mfc="white", mec=color, mew=1.6)
            for b in budgets:
                ax.axvline(b, color=MUTED, linewidth=0.7, linestyle=":")
            ax.set_xscale("log")
            ax.set_title(f"Panel {panel}: {title}", fontsize=9, color=INK)
            _style(ax)
        axes[row, 0].set_ylabel("recall (composite)", fontsize=8, color=INK)
        axes[row, 0].legend(fontsize=7, frameon=False, loc="upper left")
    fig.supxlabel("achieved FP per frame (log scale; dotted: the frozen budgets 25, 50, 100, 650, 850)", fontsize=8,
                  color=INK)
    fig.suptitle("Recall versus false positives per frame (point row; open circle: end of the list; ranked matcher, "
                 "2 px)", fontsize=9, color=INK)
    return fig


def fig_3cr_contrasts(contrasts: pd.DataFrame, weak_reference: float = -0.03, planning: float = 0.03) -> Figure:
    """Seed-paired composite contrasts at every rule: Panel A weakest-quarter recall (reference dotted at -0.03),
    Panel B intensity-weighted recall (planning value dotted at +0.03); the two seeds as small open markers.

    .. code-block:: python

        fig_3cr_contrasts(job3cr["contrasts"])
    """
    c = contrasts[(contrasts.condition == "physical_mean") & (contrasts.scope == "all")].copy()
    fig = Figure(figsize=(12, 3.8), layout="constrained")
    axes = fig.subplots(1, 2, sharey=True)
    panels = ((("A1", "A2", "A3"), "recall_weak", "Panel A: weakest-quarter recall", weak_reference),
              (("B1", "B2", "B3"), "wrecall", "Panel B: intensity-weighted recall", planning))
    for ax, (ids, metric, title, line) in zip(axes, panels, strict=True):
        for k, cid in enumerate(ids):
            # _forest places rows by label: here the rule.
            g = c[(c.contrast == cid) & (c.metric == metric)].drop(columns="label").assign(label=lambda t: t.rule)
            off = 0.22 * (k - 1)
            name = c[c.contrast == cid]["label"].iloc[0] if (c.contrast == cid).any() else cid
            _forest(ax, list(RULES_3CR), g, off, CONTRAST_COLORS_3CR[cid], label=f"{cid}: {name}")
            for i, rule in enumerate(RULES_3CR):
                r = g[g.label == rule]
                if len(r):
                    seeds = [r[s].iloc[0] for s in ("seed0", "seed1") if s in r and np.isfinite(r[s].iloc[0])]
                    ax.plot(seeds, [i + off] * len(seeds), "o", ms=3, mfc="white", mec=CONTRAST_COLORS_3CR[cid],
                            mew=0.8)
        ax.axvline(0, color=MUTED, linewidth=0.8)
        ax.axvline(line, color=MUTED, linewidth=0.8, linestyle=":")
        ax.set_title(f"{title} (dotted {line:+.2f})", fontsize=9, color=INK)
        ax.legend(fontsize=7, frameon=False, loc="lower right")
        _style(ax)
    axes[0].set_yticks(range(len(RULES_3CR)))
    axes[0].set_yticklabels(RULES_3CR, fontsize=8)
    axes[0].invert_yaxis()
    fig.suptitle("Paired contrasts at common FP budgets (physical composite; seed-paired 95% family intervals; "
                 "B650 primary for A, B25-B100 practical for B)", fontsize=9, color=INK)
    return fig


def fig_3cr_categories(operating: pd.DataFrame, units: Sequence[str],
                       rules: Sequence[str] = ("B25", "B100", "B650", "R050", "END")) -> Figure:
    """Weakest-quarter references by category (found, candidate generation, confidence ranking, competing assignment)
    for every arm and rule: composite, seed means, point row; segments separated by a surface gap.

    .. code-block:: python

        fig_3cr_categories(job3cr["operating"], ["A:IMG:mean", "A:HYB-orig:mean", "B:physical:mean"])
    """
    sel = operating[(operating.condition == "physical_mean") & (operating.scope == "all")]
    fig = Figure(figsize=(12, 0.32 * len(units) * len(rules) + 1.2), layout="constrained")
    ax = fig.subplots()
    labels, y = [], 0
    for u in units:
        for r in rules:
            vals = sel[(sel.unit == u) & (sel.rule == r)].set_index("metric").estimate
            left = 0.0
            for cat, color in CATEGORY_COLORS_3CR.items():
                v = float(vals.get(f"cat_weak_{cat}", np.nan))
                if np.isfinite(v) and v > 0:
                    ax.barh(y, v, left=left, height=0.72, color=color, edgecolor="white", linewidth=1.5)
                    left += v
            labels.append(f"{u.removesuffix(':mean')} {r}")
            y += 1
        y += 0.6
    ax.set_yticks([i + 0.6 * (i // len(rules)) for i in range(len(labels))])
    ax.set_yticklabels(labels, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlim(0, 1)
    ax.set_xlabel("fraction of weakest-quarter references", fontsize=8, color=INK)
    _style(ax)
    handles = [Patch(color=c, label=CATEGORY_LABELS_3CR[k]) for k, c in CATEGORY_COLORS_3CR.items()]
    fig.legend(handles=handles, loc="outside lower center", ncol=4, frameon=False, fontsize=8)
    fig.suptitle("Where weak references are lost (physical composite, seed means, point row; ranked matcher, 2 px)",
                 fontsize=9, color=INK)
    return fig


def fig_3cr_families(family_effects: pd.DataFrame) -> Figure:
    """Single-family values of the key contrasts (one dot per development family; the composite point as a bar).

    .. code-block:: python

        fig_3cr_families(job3cr["family_effects"])
    """
    keys = list(dict.fromkeys(zip(family_effects.contrast, family_effects.rule, family_effects.metric, strict=True)))
    ncols = 6
    nrows = -(-len(keys) // ncols)
    fig = Figure(figsize=(13, 2.6 * nrows + 0.4), layout="constrained")
    axes = np.atleast_2d(fig.subplots(nrows, ncols, sharey=True)).ravel()
    for ax in axes[len(keys):]:
        ax.set_visible(False)
    families = family_effects.drop_duplicates("family_index").sort_values("family_index").family_id.tolist()
    for ax, (cid, rule, metric) in zip(axes, keys, strict=False):
        g = family_effects[(family_effects.contrast == cid) & (family_effects.rule == rule)
                           & (family_effects.metric == metric)].sort_values("family_index")
        ax.plot(g.value, g.family_index, "o", ms=5, color=INK)
        ax.axvline(float(g.point.iloc[0]), color=MUTED, linewidth=1.6)
        ax.axvline(0, color=MUTED, linewidth=0.8, linestyle=":")
        ax.set_title(f"{cid} {rule}\n{metric}", fontsize=8, color=INK)
        _style(ax)
    axes[0].set_yticks(range(len(families)))
    axes[0].set_yticklabels(families, fontsize=7)
    axes[0].invert_yaxis()
    fig.suptitle("Single-family contrast values (seed-paired; solid line: composite point; dotted: zero)",
                 fontsize=9, color=INK)
    return fig


# ---------------------------------------------------------------------------------------------------------------------
# Stage 3D: probe-conditioned IMG (protocol 3D-F1)
# ---------------------------------------------------------------------------------------------------------------------

TABLES_3D = {"scores": "scores.csv", "operating": "operating.csv", "contrasts": "contrasts.csv",
             "rate_match": "rate_match.csv", "localization": "localization.csv", "coverage": "coverage.csv",
             "transitions": "transitions.csv", "curves": "curves.csv", "family_effects": "family_effects.csv",
             "fixtures": "fixtures.csv", "checks": "checks.csv", "latency": "latency.csv",
             "known_answers": "known_answers.csv", "operating_parity": "operating_parity.csv",
             "prediction_audit": "prediction_audit.csv", "parity": "parity/parity.csv",
             "kernels": "audit/kernels.csv", "zabs": "audit/zabs.csv", "determinism": "audit/determinism.csv"}
JSON_3D = {"stage": "stage.json", "decision": "decision.json", "plan": "plan.json", "provenance": "provenance.json",
           "resources": "resources.json", "decision_inputs": "decision_inputs.json", "fit_check": "fit_check.json",
           "figure_frames": "figure_frames.json", "stop_record": "stop_record.json",
           "failure_record": "failure_record.json", "receipt": "audit/branch_receipt.json"}
# Categorical slots 1-5 in fixed order: identity follows the arm, never its rank.
ARM_COLORS_3D = {"IMG": "#191919", "IMG-Fixed": "#257de0", "IMG-Angle": "#f47230", "IMG-Matched": "#00b894",
                 "D-cal": "#f2a600"}
# Audit items: (population filter, comparison column suffix, label).
AUDIT_ITEMS_3D = (("train", None, "matched_angle", "A1-train: matched vs angle"),
                  ("train", (1.0, 4.0), "angle_fixed", "A2: angle vs fixed (1, 4 mrad)"),
                  *((c, None, "matched_angle", f"A3 {c}: matched vs angle")
                    for c in ("clean", "nominal_counted", "defocus_p_B", "defocus_m_C", "astig_D", "alpha105_E")),
                  ("astig_D", None, "matched_swap", "A5a astig_D: matched vs swap"),
                  ("defocus_p_B", None, "matched_swap", "A5b defocus_p_B: matched vs swap"),
                  ("defocus_m_C", None, "matched_swap", "A5b defocus_m_C: matched vs swap"),
                  ("alpha105_E", None, "nominal_angle", "A7 alpha105_E: nominal vs angle"))


def load_job_3d(folder: Path | str) -> dict[str, Any]:
    """Every saved table and record of a Stage 3D job (absent outputs are missing keys; a B0/B3 stop has few).

    .. code-block:: python

        job3d = load_job_3d(os.environ["V3_REPORT_DIR_3D"])
        job3d["receipt"]["branch"]
    """
    folder = Path(folder)
    job: dict[str, Any] = {"folder": folder}
    for key, name in TABLES_3D.items():
        if (folder / name).exists():
            job[key] = pd.read_csv(folder / name, dtype={"scope": str}) \
                if (folder / name).stat().st_size > 1 else pd.DataFrame()
    for key, name in JSON_3D.items():
        if (folder / name).exists():
            job[key] = json.loads((folder / name).read_text())
    if (folder / "audit" / "frames.parquet").exists():
        job["frames"] = pd.read_parquet(folder / "audit" / "frames.parquet")
    return job


def fig_3d_audit(frames: pd.DataFrame, kernels: pd.DataFrame, tau_round: float = 1e-5, tau_info: float = 1e-2,
                 floor: float = 1e-9) -> Figure:
    """The label-free audit: per-frame relative L2 of channel 3 between kernels for every class item (bitwise equal
    frames drawn at ``floor``; the class thresholds dotted), and the template disk radius r50 against alpha / (lambda dq).

    .. code-block:: python

        fig_3d_audit(job3d["frames"], job3d["kernels"])
    """
    fig = Figure(figsize=(12.5, 4.6), layout="constrained")
    ax, bx = fig.subplots(1, 2, width_ratios=(3.2, 1))
    labels = []
    for i, (pop, angles, comp, label) in enumerate(AUDIT_ITEMS_3D):
        sel = frames[frames.population == pop]
        if angles is not None:
            sel = sel[sel.nominal_alpha_mrad.isin(angles)]
        if f"rel_{comp}" not in sel or not len(sel):
            labels.append(f"{label} (not run)")
            continue
        v = np.maximum(sel[f"rel_{comp}"].to_numpy(np.float64), floor)
        jitter = (np.arange(len(v)) % 21 - 10) / 40
        ax.plot(v, i + jitter, ".", ms=2, color=ARM_COLORS_3D["IMG-Angle"], alpha=0.35)
        ax.plot([np.percentile(v, 95)] * 2, [i - 0.35, i + 0.35], color=INK, linewidth=1.6)
        labels.append(f"{label} ({int(sel[f'identical_{comp}'].astype(bool).sum())}/{len(sel)} bitwise)")
    for t, name in ((tau_round, "tau_round"), (tau_info, "tau_info")):
        ax.axvline(t, color=MUTED, linewidth=0.8, linestyle=":")
        ax.text(t, -0.9, name, fontsize=7, color=MUTED, ha="center")
    ax.set_xscale("log")
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel(f"relative L2 of channel 3 per frame (bitwise equal at {floor:g}; bar: 95th percentile)",
                  fontsize=8, color=INK)
    _style(ax)
    a9 = kernels[kernels["item"] == "A9"] if "item" in kernels else pd.DataFrame()
    if len(a9):
        bx.plot(a9.expected_px, a9.r50_px, "o", color=ARM_COLORS_3D["IMG-Angle"], ms=4)
        lim = [0, float(max(a9.expected_px.max(), a9.r50_px.max())) * 1.1]
        bx.plot(lim, lim, color=MUTED, linewidth=0.8)
        bx.set_xlim(lim)
        bx.set_ylim(lim)
    bx.set_xlabel("expected disk radius alpha / (lambda dq) (px)", fontsize=8, color=INK)
    bx.set_ylabel("template r50 (px)", fontsize=8, color=INK)
    bx.set_title("A9: template geometry", fontsize=9, color=INK)
    _style(bx)
    fig.suptitle("Label-free probe audit: is channel 3 different between kernels? (classes: identical, redundant "
                 "<= tau_round, distinguishable p95 >= tau_info)", fontsize=9, color=INK)
    return fig


def fig_3d_curves(curves: pd.DataFrame, operating: pd.DataFrame, weights: Mapping[str, float],
                  fp_range: Sequence[float] = (5, 1000), budgets: Sequence[float] = (25, 50, 100, 650)) -> Figure:
    """Matched-FP recall curves (physical composite, seed means, point row; log axis over ``fp_range``) for every
    arm, and per angle at the frozen budgets (the replay curves pool the angles; angle strata exist at the rules).

    .. code-block:: python

        fig_3d_curves(job3d["curves"], job3d["operating"], job3d["plan"]["physical_weights"])
    """
    comp = composite_curves_3cr(curves.assign(panel="3D"), weights)
    metrics = (("recall", "overall recall"), ("wrecall", "intensity-weighted recall"),
               ("recall_strong", "strongest-10% recall"), ("recall_weak", "weakest-quarter recall"))
    arms = [a for a in ARM_COLORS_3D if (comp.arm == a).any()]
    fig = Figure(figsize=(13, 6.4), layout="constrained")
    axes = fig.subplots(2, 4)
    for col, (m, title) in enumerate(metrics):
        ax = axes[0, col]
        for arm in arms:
            g = comp[(comp.arm == arm) & np.isfinite(comp.budget)].sort_values("budget")
            g = g[(g.fp_per_frame >= fp_range[0]) & (g.fp_per_frame <= fp_range[1])]
            ax.plot(g.fp_per_frame, g[m], color=ARM_COLORS_3D[arm], linewidth=2, label=arm)
        for b in budgets:
            ax.axvline(b, color=MUTED, linewidth=0.7, linestyle=":")
        ax.set_xscale("log")
        ax.set_xlim(*fp_range)
        ax.set_title(f"composite: {title}", fontsize=9, color=INK)
        _style(ax)
    axes[0, 0].set_ylabel("recall (composite)", fontsize=8, color=INK)
    axes[0, 0].legend(fontsize=7, frameon=False, loc="upper left")
    sel = operating[(operating.condition == "physical_mean") & operating.unit.str.endswith(":mean")
                    & operating.rule.isin([f"B{int(b)}" for b in budgets])]
    for col, angle in enumerate(("1", "2", "4")):
        ax = axes[1, col]
        s = sel[sel.scope == angle].pivot_table(index=["unit", "rule"], columns="metric", values="estimate")
        for arm in arms:
            g = s.loc[f"{arm}:mean"] if f"{arm}:mean" in s.index.get_level_values(0) else None
            if g is None:
                continue
            g = g.sort_values("fp_per_frame")
            ax.plot(g.fp_per_frame, g.wrecall, "o-", color=ARM_COLORS_3D[arm], linewidth=1.6, ms=4)
            ax.plot(g.fp_per_frame, g.recall_weak, "s--", color=ARM_COLORS_3D[arm], linewidth=1, ms=3, mfc="white")
        ax.set_xscale("log")
        ax.set_title(f"{angle} mrad at B25-B650: intensity-weighted (solid), weakest quarter (dashed)", fontsize=8,
                     color=INK)
        _style(ax)
    axes[1, 0].set_ylabel("recall (composite, angle stratum)", fontsize=8, color=INK)
    axes[1, 3].set_visible(False)
    fig.supxlabel("achieved FP per frame (log scale; dotted: B25, B50 main, B100, B650)", fontsize=8, color=INK)
    fig.suptitle("Recall at matched false-positive rates (seed means, point row; ranked matcher, 2 px)", fontsize=9,
                 color=INK)
    return fig


def fig_3d_contrasts(contrasts: pd.DataFrame, primary: str) -> Figure:
    """Seed-paired composite contrasts for every arm - comparator of the branch: IR-AP and AP, and at B50 the
    intensity-weighted, weakest-quarter and strongest-10% recall and the MAE; reference values dotted; seeds open.

    .. code-block:: python

        fig_3d_contrasts(job3d["contrasts"], job3d["receipt"]["primary"])
    """
    c = contrasts[contrasts.scope == "all"]
    c = c[(c.condition == "physical_mean") | ((c.contrast == "D-cal") & (c.condition == "alpha105_E"))]
    panels = (("-", "irap_px2__frame_balanced__linear", "IR-AP (+0.010)", 0.010),
              ("-", "ap_px2", "AP (-0.010)", -0.010),
              ("B50", "wrecall", "B50 intensity-weighted recall (+0.03)", 0.03),
              ("B50", "recall_weak", "B50 weakest-quarter recall (-0.03)", -0.03),
              ("B50", "recall_strong", "B50 strongest-10% recall (-0.03)", -0.03),
              ("B50", "mae", "B50 MAE px (+0.05)", 0.05))
    ids = list(dict.fromkeys(c.contrast))
    fig = Figure(figsize=(13, 0.42 * len(ids) + 1.8), layout="constrained")
    axes = fig.subplots(1, len(panels), sharey=True)
    for ax, (rule, metric, title, line) in zip(axes, panels, strict=True):
        g = c[(c.rule == rule) & (c.metric == metric)].assign(label=lambda t: t.contrast)
        for i, cid in enumerate(ids):
            r = g[g.label == cid]
            if not len(r):
                continue
            color = INK if cid == primary else MUTED
            _forest(ax, [cid], r, i, color)
            seeds = [r[s].iloc[0] for s in ("seed0", "seed1") if s in r and np.isfinite(r[s].iloc[0])]
            ax.plot(seeds, [i] * len(seeds), "o", ms=3, mfc="white", mec=color, mew=0.8)
        ax.axvline(0, color=MUTED, linewidth=0.8)
        ax.axvline(line, color=MUTED, linewidth=0.8, linestyle=":")
        ax.set_title(title, fontsize=8, color=INK)
        _style(ax)
    labels = {cid: c[c.contrast == cid].label.iloc[0] for cid in ids}
    axes[0].set_yticks(range(len(ids)))
    axes[0].set_yticklabels([f"{cid}{' (primary)' if cid == primary else ''}: {labels[cid]}" for cid in ids],
                            fontsize=7)
    axes[0].invert_yaxis()
    fig.suptitle("Paired contrasts (physical composite; D-cal on alpha105_E only; seed-paired 95% family intervals; "
                 "dotted: the frozen criterion)", fontsize=9, color=INK)
    return fig


def fig_3d_crops(folder_3d: Path | str, folder_1a: Path | str, selection: Mapping[str, Mapping[str, Any]],
                 left: str, aliases: Sequence[Mapping[str, str]] = (), right: str = "IMG", seed: str = "h0",
                 rule: str = "B50", crop: Sequence[int] = (64, 192, 64, 192), radius_px: float = 2.0,
                 condition: str = "nominal_counted") -> Figure:
    """The four predetermined ``nominal_counted`` frames: channel 1, the arm's channel 3, and at ``rule`` the
    references recovered by ``left`` (not found by ``right``), lost, and the arm's spurious candidates (score at or
    above its cutoff with no reference within 2 px). Aliased partitions read their target's outputs.

    .. code-block:: python

        fig_3d_crops(JOB_3D, JOB, job3d["figure_frames"], "IMG-Angle", job3d["receipt"]["aliases"])
    """
    folder_3d, folder_1a = Path(folder_3d), Path(folder_1a)
    target = {a["partition"]: a["alias_of"] for a in aliases}

    def folder_name(arm: str) -> str:
        # Partition ids are "3D:<arm>:<seed>:<condition>"; an alias reads the outputs of its target.
        pid = f"3D:{arm}:{seed}:{condition}"
        _, a, s, _ = target.get(pid, pid).split(":")
        return f"{a}_{s}"

    r0, r1, c0, c1 = crop
    with np.load(folder_3d / "figure_inputs.npz") as z:
        x, idx = z["x"], z["index"].tolist()
        kernel = "z_fixed" if left == "IMG-Fixed" else "z_angle"
        z3 = z[kernel] if kernel in z.files else None
    refs = pd.read_parquet(folder_1a / "evidence" / "references" / f"{condition}.parquet",
                           columns=["frame_index", "row", "col"])

    def hits(arm: str) -> tuple[np.ndarray, float]:
        part = folder_3d / "operating" / folder_name(arm) / condition
        s = pd.read_parquet(part / "reference_outcomes.parquet", columns=["s_found"]).s_found.to_numpy(np.float64)
        with np.load(part / "rules.npz") as rz:
            t = float(rz[f"{rule}|all|threshold"][0])
        return ~np.isnan(s) & (s >= t), t

    hit_l, t_l = hits(left)
    hit_r, _ = hits(right)
    cand_l = pd.read_parquet(folder_3d / "candidates" / folder_name(left) / "e050" / f"{condition}.parquet",
                             columns=["frame_index", "score", "row", "col"])
    fig = Figure(figsize=(10, 2.7 * len(selection)), layout="constrained")
    axes = np.atleast_2d(fig.subplots(len(selection), 3, squeeze=False))
    for i, (name, rec) in enumerate(selection.items()):
        fi = int(rec["index"])
        k = idx.index(fi)
        sel = (refs.frame_index == fi).to_numpy()
        fr = refs[sel]
        rec_, lost = (hit_l & ~hit_r)[sel], (~hit_l & hit_r)[sel]
        c = cand_l[(cand_l.frame_index == fi) & (cand_l.score >= t_l)]
        d = np.hypot(c.row.to_numpy()[:, None] - fr.row.to_numpy()[None], c.col.to_numpy()[:, None]
                     - fr.col.to_numpy()[None]) if len(fr) else np.full((len(c), 1), np.inf)
        spurious = c[(d.min(axis=1) if d.size else np.full(len(c), np.inf)) > radius_px]
        extent = (c0 - 0.5, c1 - 0.5, r1 - 0.5, r0 - 0.5)
        axes[i, 0].imshow(x[k, 0, r0:r1, c0:c1], cmap="gray", extent=extent)
        axes[i, 0].set_title(f"{name}: channel 1 ({rec['logical_id']})", fontsize=7, color=INK)
        if z3 is not None:
            axes[i, 1].imshow(z3[k, r0:r1, c0:c1], cmap="gray", extent=extent)
        axes[i, 1].set_title(f"{left} channel 3 ({kernel[2:]} kernel)", fontsize=7, color=INK)
        ax = axes[i, 2]
        ax.imshow(x[k, 0, r0:r1, c0:c1], cmap="gray", extent=extent)
        ax.scatter(fr.col[rec_], fr.row[rec_], s=30, facecolor="none", edgecolor=ARM_COLORS_3D["IMG-Matched"],
                   linewidth=1.3, label=f"recovered by {left}")
        ax.scatter(fr.col[lost], fr.row[lost], s=30, facecolor="none", edgecolor=ARM_COLORS_3D["IMG-Angle"],
                   linewidth=1.3, label=f"lost (found by {right} only)")
        ax.scatter(spurious.col, spurious.row, s=16, marker="x", color=ARM_COLORS_3D["IMG-Fixed"], linewidth=1,
                   label="spurious (no reference within 2 px)")
        ax.set_xlim(c0 - 0.5, c1 - 0.5)
        ax.set_ylim(r1 - 0.5, r0 - 0.5)
        ax.set_title(f"{rule}, seed {seed}: +{int(rec_.sum())} / -{int(lost.sum())} of {len(fr)} references; "
                     f"{len(spurious)} spurious (whole frame)", fontsize=7, color=INK)
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    handles, labels = axes[0, 2].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=3, frameon=False, fontsize=8)
    fig.suptitle(f"Predetermined {condition} frames (rows {r0}-{r1}, cols {c0}-{c1}): {left} against {right}",
                 fontsize=9, color=INK)
    return fig


def fig_3d_transitions(transitions: pd.DataFrame, contrast_id: str) -> Figure:
    """References recovered (found by the arm only) and lost (found by the comparator only) at B50, summed over
    seeds and conditions, by angle and by overlap bin d_nn / (2 r); all references and the weakest quarter.

    .. code-block:: python

        fig_3d_transitions(job3d["transitions"], "C1")
    """
    t = transitions[transitions.contrast == contrast_id]
    fig = Figure(figsize=(12, 3.6), layout="constrained")
    axes = fig.subplots(1, 2, sharey=False)
    bins = ("[0,1)", "[1,1.5)", "[1.5,2)", "[2,inf)")
    for ax, stratum in zip(axes, ("all", "weak"), strict=True):
        g = t[t.stratum == stratum].groupby(["angle", "overlap"])[["recovered", "lost", "references"]].sum()
        pos, labels = 0, []
        for angle in (1, 2, 4):
            for b in bins:
                if (angle, b) in g.index:
                    r = g.loc[(angle, b)]
                    ax.bar(pos - 0.2, r.recovered, width=0.4, color=ARM_COLORS_3D["IMG-Matched"])
                    ax.bar(pos + 0.2, -r.lost, width=0.4, color=ARM_COLORS_3D["IMG-Angle"])
                labels.append(f"{angle} mrad\n{b}")
                pos += 1
            pos += 0.5
        ticks = [i + 0.5 * (i // len(bins)) for i in range(len(labels))]
        ax.set_xticks(ticks)
        ax.set_xticklabels(labels, fontsize=6)
        ax.axhline(0, color=MUTED, linewidth=0.8)
        ax.set_title(f"{'all references' if stratum == 'all' else 'weakest quarter'}: recovered (up), lost (down)",
                     fontsize=8, color=INK)
        _style(ax)
    axes[0].set_ylabel("references (seeds and conditions summed)", fontsize=8, color=INK)
    fig.suptitle(f"{contrast_id} at B50 by angle and overlap bin d_nn / (2 r(alpha_eff)) (point row)", fontsize=9,
                 color=INK)
    return fig
