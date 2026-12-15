"""Probe-budget diagnostic (GPU; informational, changes no stage record).

The verified Stage 6 pretrained head (5 epochs, 125 updates) is weak and close to a fixed spatial map: validation
F1@0.5 0.162 and AP 0.065, and the mean training map explains a median 83% of each frame's output. This diagnostic
asks whether the fit budget is the limit. For each budget in ``detector.budget_diagnostic.epochs`` it fits a fresh
pretrained head with the verified Stage 6 protocol, changing only the number of epochs, and scores it on the clean
train and validation frames. Each head is compared with its own content-free predictor, the **mean map**: the mean
of the head's training heatmaps, decoded with each frame's geometry.

Decision rule, fixed in the configuration before the run:

1. **Leveled-off budget** (training frames only): the smallest tested budget whose pooled training loss has made at
   least ``plateau_fraction`` of the drop from the prescribed (smallest) to the largest tested budget.
2. **Gate** at that budget (validation): AP >= ``ap_gate`` and AP above its mean map's AP.
3. A larger budget is supported only if the leveled-off budget is larger than the prescribed one and passes the gate;
   otherwise the prescribed budget is kept. The outcome is a recommendation for Iman; nothing changes automatically.

Inputs are those of Stage 6, read the same way (train and validation only; locked-test frames are never read). The
outputs go to ``reports/stage_06_probe_budget/`` and never into ``reports/stage_06/``:

- ``checks.csv`` (the prescribed-budget fit reproduces the verified Stage 6 protocol and fit; fresh fits agree on
  their common prefix), ``fit_history.csv``, ``budget_metrics.csv``, ``frame_counts.csv``, ``position_stats.csv``,
  ``decision.csv`` and ``summary.json``;
- the fitted heads under ``heads/`` and two figures under ``figures/``.

.. code-block:: python

    ok = run_diagnostic("configs/pilot.yaml")
"""

import copy
import json
import math
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn

from dinoexplora_pilot.audit import sha256_file
from dinoexplora_pilot.backbone import build_backbone
from dinoexplora_pilot.config import DEFAULT_CONFIG, PROJECT_ROOT, load_config
from dinoexplora_pilot.detection import DetectionSettings, candidates, export_tables, metrics_from_tables, score_frame
from dinoexplora_pilot.probe import canonical_head, feature_precision, fit_fresh, predict, tensor_sha256
from dinoexplora_pilot.probe_targets import fingerprint, geometric_mask
from dinoexplora_pilot.reporting import replace_atomically
from dinoexplora_pilot.stage04 import _bare, _canvas, _save, save_table
from dinoexplora_pilot.stage06 import (
    ARM,
    MILESTONE,
    SPLIT_COLORS,
    SPLITS,
    Inputs,
    _check,
    _status,
    build_targets,
    extract,
    load_inputs,
    make_protocol,
    reference_table,
    safe_id,
    save_head,
    target_tensors,
)
from dinoexplora_pilot.stage06 import Settings as StageSettings
from dinoexplora_pilot.stage06 import settings as stage_settings
from dinoexplora_pilot.views import StackCache

TITLE = "Probe-budget diagnostic"
REPORTS = PROJECT_ROOT / "reports"
NAME = "stage_06_probe_budget"
SOURCES = ("probe.py", "detection.py", "probe_targets.py", "labels.py", "views.py", "backbone.py", "stage06.py",
           "probe_budget.py")
FRAME_COUNTS = ["frame_id", "n_references", "n_candidates", "n_predictions", "tp", "fp", "fn", "eligible_pixels",
                "heatmap_loss_sum"]


@dataclass(frozen=True)
class Settings:
    """The diagnostic's budgets, decision rule and the verified Stage 6 identities it must reproduce.

    .. code-block:: python

        d = settings(load_config())
        d.epochs   # (5, 20, 50, 100)
    """

    epochs: tuple[int, ...]
    plateau_fraction: float
    ap_gate: float
    stage6_verified: Path
    stage6_protocol_sha256: str
    stage6_head_sha256: str
    loss_rel: float


def settings(cfg: Mapping[str, Any]) -> Settings:
    """Diagnostic settings from ``detector.budget_diagnostic``.

    Raises
    ------
    ValueError
        If the budgets are not at least two increasing epoch counts starting at the prescribed ``budget.probe.epochs``,
        or the plateau fraction is outside (0, 1].

    .. code-block:: python

        d = settings(cfg)
    """
    diag, prescribed = cfg["detector"]["budget_diagnostic"], int(cfg["budget"]["probe"]["epochs"])
    epochs = tuple(int(e) for e in diag["epochs"])
    if len(epochs) < 2 or list(epochs) != sorted(set(epochs)) or epochs[0] != prescribed:
        raise ValueError(f"budget_diagnostic.epochs {epochs}: need at least two increasing budgets starting at the "
                         f"prescribed {prescribed} epochs")
    fraction = float(diag["plateau_fraction"])
    if not 0.0 < fraction <= 1.0:
        raise ValueError(f"budget_diagnostic.plateau_fraction {fraction} must be in (0, 1]")
    return Settings(epochs=epochs, plateau_fraction=fraction, ap_gate=float(diag["ap_gate"]),
                    stage6_verified=Path(diag["stage6_verified"]),
                    stage6_protocol_sha256=str(diag["stage6_protocol_sha256"]),
                    stage6_head_sha256=str(diag["stage6_head_sha256"]),
                    loss_rel=float(cfg["detector"]["check"]["tolerances"]["loss_rel"]))


def protocols(cfg: Mapping[str, Any], inputs: Inputs, canonical: nn.Module, device: torch.device, d: Settings
              ) -> dict[int, str]:
    """The probe protocol SHA-256 of each budget: the Stage 6 protocol with only ``budget.probe.epochs`` changed.

    .. code-block:: python

        protocol_sha = protocols(cfg, inputs, canonical, device, d)   # {5: '8221c9bf...', 20: ..., ...}
    """
    out = {}
    for epochs in d.epochs:
        variant = copy.deepcopy(dict(cfg))
        variant["budget"]["probe"]["epochs"] = epochs
        out[epochs] = fingerprint(make_protocol(variant, stage_settings(variant), inputs, canonical, device))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Fresh fits, heatmaps and scoring
# ---------------------------------------------------------------------------------------------------------------------


def fit_budgets(canonical: nn.Module, features: Tensor, targets: Tensor, eligible: Tensor, train_ids: Sequence[str],
                pos_weight: float, s6: StageSettings, d: Settings, log: Any = print
                ) -> tuple[dict[int, nn.Module], pd.DataFrame]:
    """One fresh fit per budget with the verified ``fit_fresh`` (canonical copy, new AdamW, keyed epoch order).

    Returns
    -------
    tuple[dict[int, nn.Module], pd.DataFrame]
        The fitted head of each budget and every fit's per-update history with a ``budget_epochs`` column.

    .. code-block:: python

        heads, history = fit_budgets(canonical, f, y, m, train_ids, pos_weight, s6, d)
    """
    heads, histories = {}, []
    for epochs in d.epochs:
        fit, history = fit_fresh(canonical, s6.optimizer, features, targets, eligible, train_ids, pos_weight,
                                 epochs=epochs, batch=s6.batch, order_seed=s6.order_seed)
        heads[epochs] = fit.head
        histories.append(history.assign(budget_epochs=epochs))
        last = history[history["epoch"] == epochs - 1]["loss"].mean()
        log(f"{epochs} epochs: {len(history)} updates in {history['seconds'].sum():.1f} s, last-epoch mean batch "
            f"loss {last:.5f}")
    return heads, pd.concat(histories, ignore_index=True)


def heatmaps(head: nn.Module, features: Tensor, targets: Tensor, eligible: Tensor, pos_weight: float, batch: int
             ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """All heatmaps of one split, with per-frame eligible-pixel loss sums and counts (the verified ``predict``).

    .. code-block:: python

        maps, sums, counts = heatmaps(head, features["validation"], y, m, pos_weight, 64)
    """
    maps = np.empty((len(features), *targets.shape[-2:]), np.float32)
    sums, counts = np.zeros(len(features)), np.zeros(len(features), np.int64)
    for start, batch_maps, batch_sums, batch_counts in predict(head, features, targets, eligible, pos_weight, batch):
        stop = start + len(batch_maps)
        maps[start:stop], sums[start:stop], counts[start:stop] = batch_maps.numpy(), batch_sums, batch_counts
    return maps, sums, counts


def score_maps(maps: np.ndarray, frames: pd.DataFrame, references: Mapping[str, pd.DataFrame],
               decode: DetectionSettings, sums: Sequence[float] | None = None, counts: Sequence[int] | None = None
               ) -> dict[str, pd.DataFrame]:
    """Decode and score heatmaps with the Stage 6 decoder and both matchers; return the evaluation tables.

    Parameters
    ----------
    maps : np.ndarray
        ``[N, 256, 256]`` heatmaps in the order of ``frames``, or one ``[256, 256]`` map shared by every frame (a
        content-free predictor; decoded once per effective α).
    frames : pd.DataFrame
        ``frame_id`` and ``alpha_eff_mrad`` of the scored frames.
    references : Mapping[str, pd.DataFrame]
        Each frame's accepted A7 centers (``reference_table``).
    decode : DetectionSettings
        The Stage 6 decoding and matching settings.
    sums, counts : Sequence or None
        Per-frame eligible-pixel loss sums and counts; None leaves the loss undefined (shared map).

    .. code-block:: python

        tables = score_maps(mean_map, inputs.split("validation"), references, s6.decode)
    """
    shared = maps.ndim == 2
    decoded: dict[float, np.ndarray] = {}
    scores = []
    for i, row in enumerate(frames[["frame_id", "alpha_eff_mrad"]].itertuples(index=False)):
        alpha = float(row.alpha_eff_mrad)
        if shared:
            if alpha not in decoded:
                decoded[alpha] = candidates(maps, geometric_mask(alpha), decode)
            found = decoded[alpha]
        else:
            found = candidates(maps[i], geometric_mask(alpha), decode)
        scores.append(score_frame(row.frame_id, found, references[row.frame_id], decode,
                                  0.0 if sums is None else float(sums[i]), 0 if counts is None else int(counts[i])))
    return export_tables(frames[["frame_id"]], scores)


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a - a.mean(), b - b.mean()
    scale = math.sqrt(float(a @ a) * float(b @ b))
    return float(a @ b) / scale if scale > 0 else math.nan


def position_stats(maps: np.ndarray, mean_map: np.ndarray, frame_ids: Sequence[str],
                   targets: Mapping[str, tuple[np.ndarray, np.ndarray]]) -> pd.DataFrame:
    """Per frame, on eligible pixels: how much of the heatmap is the mean map, and how well each follows the target.

    ``r2_mean_map`` is the share of the heatmap's variance explained by the mean map plus a constant. The two
    correlations are Pearson correlations with the frame's own Gaussian A7 target: of the heatmap
    (``corr_own_target``) and of the content-free mean map (``corr_mean_map_target``).

    .. code-block:: python

        stats = position_stats(maps, mean_map, frames["frame_id"], inputs.targets)
    """
    rows = []
    for i, frame_id in enumerate(frame_ids):
        target, eligible = targets[frame_id]
        p, q, y = (a[eligible].astype(np.float64) for a in (maps[i], mean_map, target))
        residual, centered = p - q - (p - q).mean(), p - p.mean()
        total = float(centered @ centered)
        rows.append({"frame_id": frame_id,
                     "r2_mean_map": 1.0 - float(residual @ residual) / total if total > 0 else math.nan,
                     "corr_own_target": _corr(p, y), "corr_mean_map_target": _corr(q, y)})
    return pd.DataFrame(rows)


def evaluate_budget(epochs: int, updates: int, head: nn.Module, features: Mapping[str, Tensor], inputs: Inputs,
                    references: Mapping[str, pd.DataFrame], s6: StageSettings, figure_frame: str
                    ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]:
    """Score one budget's head and its mean map on train, then validation.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, np.ndarray]]
        Pooled metrics (one row per split and predictor), per-frame counts, per-frame position statistics, and the
        figure frame's heatmap with the mean map.

    .. code-block:: python

        metrics, counts, stats, shown = evaluate_budget(20, 500, heads[20], features, inputs, references, s6, frame)
    """
    pos_weight, n_bins = inputs.weight["pos_weight"], len(inputs.edges) + 1
    metric_rows, count_tables, stat_tables, shown = [], [], [], {}
    mean_map = None
    for split in SPLITS:   # train first: its mean heatmap is the content-free predictor of both splits
        frames = inputs.split(split)
        y, m = target_tensors(inputs, frames, features[split].device)
        maps, sums, counts = heatmaps(head, features[split], y, m, pos_weight, s6.batch)
        del y, m
        if mean_map is None:
            mean_map = maps.mean(axis=0, dtype=np.float64).astype(np.float32)
            shown["mean_map"] = mean_map
        if figure_frame in set(frames["frame_id"]):
            shown["heatmap"] = maps[list(frames["frame_id"]).index(figure_frame)]
        for predictor, tables in (("head", score_maps(maps, frames, references, s6.decode, sums, counts)),
                                  ("mean_map", score_maps(mean_map, frames, references, s6.decode))):
            metric = metrics_from_tables(tables, n_bins=n_bins)
            metric_rows.append({"epochs": epochs, "updates": updates, "split": split, "predictor": predictor,
                                **{k: v for k, v in metric.items() if k != "undefined"},
                                "undefined": json.dumps(metric["undefined"])})
            count_tables.append(tables["frames"][FRAME_COUNTS].assign(epochs=epochs, split=split,
                                                                      predictor=predictor))
        stat_tables.append(position_stats(maps, mean_map, frames["frame_id"], inputs.targets)
                           .assign(epochs=epochs, split=split))
    return (pd.DataFrame(metric_rows), pd.concat(count_tables, ignore_index=True),
            pd.concat(stat_tables, ignore_index=True), shown)


# ---------------------------------------------------------------------------------------------------------------------
# Reproduction checks and the decision rule
# ---------------------------------------------------------------------------------------------------------------------


def reproduction_checks(history: pd.DataFrame, protocol_sha: Mapping[int, str], d: Settings) -> pd.DataFrame:
    """The prescribed-budget fit against the verified Stage 6 fit, and the common prefix of all fresh fits.

    .. code-block:: python

        checks = reproduction_checks(history, protocol_sha, d)
    """
    rows: list[dict[str, Any]] = []
    prescribed = d.epochs[0]
    _check(rows, "probe protocol at the prescribed budget = verified Stage 6 protocol",
           d.stage6_protocol_sha256[:16], protocol_sha[prescribed][:16],
           protocol_sha[prescribed] == d.stage6_protocol_sha256)
    verified = pd.read_csv(d.stage6_verified / "head_fit.csv")
    first = history[history["budget_epochs"] == prescribed].reset_index(drop=True)
    same_batches = len(first) == len(verified) and list(first["batch_sha256"]) == list(verified["batch_sha256"])
    rel = float(np.max(np.abs(first["loss"].to_numpy() - verified["loss"].to_numpy())
                       / np.abs(verified["loss"].to_numpy()))) if same_batches else math.inf
    final = first["state_sha256"].iloc[-1]
    _check(rows, f"{prescribed}-epoch fit = verified Stage 6 fit (job evidence)",
           f"same {len(verified)} batches; loss per update within {d.loss_rel:g} relative",
           f"batches equal {same_batches}; max relative loss difference {rel:.2e}; final head state "
           f"{final[:12]} (Stage 6 {d.stage6_head_sha256[:12]}, bitwise equal {final == d.stage6_head_sha256})",
           same_batches and rel <= d.loss_rel)
    # Fresh fits share their first epochs' order, so every larger fit must pass through the prescribed fit's state.
    n = len(first)
    prefix = {e: history[history["budget_epochs"] == e]["state_sha256"].iloc[n - 1] for e in d.epochs[1:]}
    _check(rows, f"every larger fresh fit equals the {prescribed}-epoch fit after its first {n} updates",
           f"head state {final[:12]}", {e: v[:12] for e, v in prefix.items()},
           all(v == final for v in prefix.values()))
    return pd.DataFrame(rows)


def plateau_budget(train_loss: Mapping[int, float], fraction: float) -> int:
    """The smallest budget whose training loss has made ``fraction`` of the drop from the smallest to the largest.

    .. code-block:: python

        plateau_budget({5: 1.25, 20: 1.15, 50: 1.11, 100: 1.10}, 0.9)   # 50
    """
    budgets = sorted(train_loss)
    first, drop = train_loss[budgets[0]], train_loss[budgets[0]] - train_loss[budgets[-1]]
    if drop <= 0:
        return budgets[0]
    return next(b for b in budgets if first - train_loss[b] >= fraction * drop)


def decision(metrics: pd.DataFrame, d: Settings) -> dict[str, Any]:
    """Apply the pre-declared rule (module docstring) to the pooled metrics.

    .. code-block:: python

        outcome = decision(metrics, d)["outcome"]
    """
    head = metrics[metrics["predictor"] == "head"].set_index(["split", "epochs"])
    floor = metrics[metrics["predictor"] == "mean_map"].set_index(["split", "epochs"])
    train_loss = {int(e): float(v) for e, v in head.loc["train", "heatmap_loss"].items()}
    leveled = plateau_budget(train_loss, d.plateau_fraction)

    def gate(epochs: int) -> bool:
        ap = float(head.loc[("validation", epochs), "ap"])
        return ap >= d.ap_gate and ap > float(floor.loc[("validation", epochs), "ap"])

    supported = leveled > d.epochs[0] and gate(leveled)
    if supported:
        outcome = f"a larger budget is supported: {leveled} epochs"
    elif leveled == d.epochs[0]:
        outcome = f"keep the prescribed {d.epochs[0]} epochs: the training loss has leveled off already"
    else:
        outcome = f"keep the prescribed {d.epochs[0]} epochs: the leveled-off budget ({leveled}) fails the gate"
    return {"rule": f"leveled-off budget = smallest tested budget with >= {d.plateau_fraction:g} of the training-loss "
                    f"drop from {d.epochs[0]} to {d.epochs[-1]} epochs; gate: validation AP >= {d.ap_gate:g} and "
                    "above its mean map's AP",
            "train_loss": train_loss, "leveled_off_epochs": leveled,
            "validation_ap": float(head.loc[("validation", leveled), "ap"]),
            "validation_ap_mean_map": float(floor.loc[("validation", leveled), "ap"]),
            "gate_passed": gate(leveled), "gate_by_budget": {e: gate(e) for e in d.epochs},
            "larger_budget_supported": supported, "outcome": outcome}


# ---------------------------------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------------------------------


def budget_figure(metrics: pd.DataFrame, history: pd.DataFrame, d: Settings, figures: Path) -> Path:
    """Training/validation loss, ranked AP and F1@0.5 against the budget, each head beside its mean map.

    .. code-block:: python

        budget_figure(metrics, history, d, FIGURES)
    """
    fig, axes = _canvas(1, 3, width=3.7, height=3.1)
    records: list[dict[str, Any]] = []
    longest = history[history["budget_epochs"] == d.epochs[-1]].groupby("epoch")["loss"].mean()
    ax = axes[0, 0]
    ax.plot(longest.index + 1, longest.to_numpy(), color="0.6", linewidth=1.0,
            label=f"epoch-mean batch loss ({d.epochs[-1]}-epoch fit)")
    records += [{"panel": "loss", "series": "epoch_mean_batch_loss", "epochs": int(e) + 1, "value": float(v)}
                for e, v in longest.items()]
    head = metrics[metrics["predictor"] == "head"]
    for split in SPLITS:
        rows = head[head["split"] == split].sort_values("epochs")
        ax.plot(rows["epochs"], rows["heatmap_loss"], color=SPLIT_COLORS[split], marker="D", markersize=5,
                linewidth=1.2, label=f"fitted head, all {split} frames")
        records += [{"panel": "loss", "series": f"head_{split}", "epochs": int(r.epochs), "value": r.heatmap_loss}
                    for r in rows.itertuples(index=False)]
    ax.set_ylabel("eligible-pixel weighted BCE")
    for ax, metric, label in ((axes[0, 1], "ap", "ranked AP (2 px)"), (axes[0, 2], "f1", "F1@0.5 (primary, 2 px)")):
        for split in SPLITS:
            for predictor, style, face, name in (("head", "-", SPLIT_COLORS[split], "fitted head"),
                                                 ("mean_map", "--", "white", "its mean training map")):
                rows = metrics[(metrics["split"] == split) & (metrics["predictor"] == predictor)].sort_values("epochs")
                ax.plot(rows["epochs"], rows[metric], color=SPLIT_COLORS[split], linestyle=style, marker="o",
                        markersize=5, markerfacecolor=face, linewidth=1.2, label=f"{split}, {name}")
                records += [{"panel": metric, "series": f"{predictor}_{split}", "epochs": int(r.epochs),
                             "value": getattr(r, metric)} for r in rows.itertuples(index=False)]
        if metric == "ap":
            ax.axhline(d.ap_gate, color="0.3", linestyle=":", linewidth=1.0, label=f"gate {d.ap_gate:g} (validation)")
        ax.set_ylabel(label)
        ax.set_ylim(bottom=0)
    for ax in axes[0]:
        ax.set_xscale("log")
        ax.set_xticks(list(d.epochs), [str(e) for e in d.epochs])
        ax.minorticks_off()
        ax.set_xlabel("probe epochs (25 updates each)")
        ax.grid(alpha=0.25, linewidth=0.5)
        ax.legend(fontsize=6.5)
    fig.suptitle(f"train / validation · {ARM} · SSL step 0 · probe-budget diagnostic: fresh fits that differ only in "
                 "the number of epochs", fontsize=9)
    return _save(fig, records, f"trainval_{ARM}_{MILESTONE}_probe_budget_aggregate", figures)


def heatmap_figure(frame: Mapping[str, Any], target: np.ndarray, eligible: np.ndarray, shown: Mapping[int, np.ndarray],
                   mean_map: np.ndarray, updates: Mapping[int, int], figures: Path) -> Path:
    """One validation frame: its A7 target, each budget's heatmap and the largest budget's mean map (score 0-1).

    .. code-block:: python

        heatmap_figure(frame, target, eligible, shown, mean_map, updates, FIGURES)
    """
    largest = max(shown)
    columns = [("A7 Gaussian target", target),
               *[(f"{e} epochs · {updates[e]} updates", shown[e]) for e in sorted(shown)],
               (f"mean training map, {largest} epochs", mean_map)]
    fig, axes = _canvas(1, len(columns), width=2.5, height=2.7)
    cmap = matplotlib.colormaps["Blues"].with_extremes(bad="0.85")
    records = []
    image = None
    for ax, (title, values) in zip(axes[0], columns, strict=True):
        image = ax.imshow(np.ma.masked_array(values, ~eligible), cmap=cmap, vmin=0.0, vmax=1.0,
                          interpolation="nearest")
        ax.set_title(title, fontsize=8)
        _bare(ax)
        inside = values[eligible]
        records.append({"column": title, "eligible_mean": float(inside.mean()), "eligible_std": float(inside.std()),
                        "eligible_min": float(inside.min()), "eligible_max": float(inside.max())})
    fig.colorbar(image, ax=list(axes[0]), shrink=0.8, label="score (grey: excluded pixels)")
    fig.suptitle(f"validation · {frame['frame_id']} · α {frame['nominal_alpha_mrad']} mrad (effective "
                 f"{frame['alpha_eff_mrad']:g}) · {frame['depth_A']} Å · {frame['pretty_formula']}", fontsize=9)
    return _save(fig, records, f"validation_{ARM}_{MILESTONE}_{safe_id(frame['frame_id'])}_probe_budget_panel",
                 figures)


# ---------------------------------------------------------------------------------------------------------------------
# Summary and the whole diagnostic
# ---------------------------------------------------------------------------------------------------------------------


def write_summary(out: Path, status: str, d: Settings, outcome: Mapping[str, Any], protocol_sha: Mapping[int, str],
                  heads: Mapping[int, str], extra: Mapping[str, Any]) -> Path:
    """Write ``summary.json``: status, settings, decision, protocol and head identities, sources and timings.

    .. code-block:: python

        write_summary(OUT, status, d, outcome, protocol_sha, heads, {"wall_s": 400})
    """
    sources = {name: sha256_file(PROJECT_ROOT / "src" / "dinoexplora_pilot" / name) for name in SOURCES}
    payload = {"title": TITLE, "written_utc": datetime.now(UTC).isoformat(timespec="seconds"),
               "host": os.uname().nodename, "status": status, "settings": asdict(d), "decision": dict(outcome),
               "protocol_sha256": dict(protocol_sha), "head_state_sha256": dict(heads), **dict(extra),
               "sources_sha256": sources}
    path = out / "summary.json"
    replace_atomically(path, json.dumps(json.loads(json.dumps(payload, default=str)), indent=2) + "\n")
    return path


def score_budgets(heads: Mapping[int, nn.Module], updates: Mapping[int, int], features: Mapping[str, Tensor],
                  inputs: Inputs, references: Mapping[str, pd.DataFrame], s6: StageSettings, d: Settings,
                  figure_frame: str, log: Any = print
                  ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[int, np.ndarray], np.ndarray]:
    """``evaluate_budget`` for every budget, with its scoring time.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[int, np.ndarray], np.ndarray]
        Pooled metrics, per-frame counts, per-frame position statistics, the figure frame's heatmap per budget and
        the largest budget's mean map.

    .. code-block:: python

        metrics, counts, stats, shown, mean_map = score_budgets(heads, updates, features, inputs, references, s6, d,
                                                                frame)
    """
    metrics, counts, stats, shown = [], [], [], {}
    mean_map = np.empty(0, np.float32)
    for epochs in d.epochs:
        tick = time.perf_counter()
        metric, count, stat, maps = evaluate_budget(epochs, updates[epochs], heads[epochs], features, inputs,
                                                    references, s6, figure_frame)
        metrics.append(metric.assign(score_seconds=time.perf_counter() - tick))
        counts.append(count)
        stats.append(stat)
        shown[epochs], mean_map = maps["heatmap"], maps["mean_map"]
        log(f"{epochs} epochs scored in {time.perf_counter() - tick:.0f} s")
    return (pd.concat(metrics, ignore_index=True), pd.concat(counts, ignore_index=True),
            pd.concat(stats, ignore_index=True), shown, mean_map)


def save_tables(out: Path, tables: Mapping[str, pd.DataFrame], outcome: Mapping[str, Any]) -> list[Path]:
    """Write each table as ``<out>/<name>.csv`` and the decision as the one-row ``decision.csv``.

    .. code-block:: python

        save_tables(OUT, {"checks": checks, "fit_history": history}, outcome)
    """
    row = {k: json.dumps(v) if isinstance(v, dict) else v for k, v in outcome.items()}
    return [save_table(name, table, out) for name, table in {**tables, "decision": pd.DataFrame([row])}.items()]


def run_diagnostic(config: Path | str = DEFAULT_CONFIG, reports: Path = REPORTS, device: str = "cuda") -> bool:
    """The whole diagnostic, as the notebook runs it; True when the reproduction checks pass on CUDA.

    .. code-block:: python

        ok = run_diagnostic("configs/pilot.yaml")
    """
    started = time.time()
    cfg = load_config(config)
    s6, d, dev = stage_settings(cfg), settings(cfg), torch.device(device)
    out = reports / NAME
    inputs = load_inputs(cfg, s6)
    build_targets(inputs, s6)
    references = {f: reference_table(inputs.labels[f], inputs.edges) for f in inputs.frames["frame_id"]}
    stacks = StackCache(int(float(cfg["views"]["cache_bytes"])))
    original, _ = build_backbone(cfg["backbone"], dev)
    canonical = canonical_head(s6.probe_seed)
    protocol_sha = protocols(cfg, inputs, canonical, dev, d)

    features, extraction = {}, {}
    for split in SPLITS:
        features[split], extraction[split] = extract(original, inputs.split(split), s6, dev, stacks)
    train = inputs.split("train")
    y, m = target_tensors(inputs, train, dev)
    heads, history = fit_budgets(canonical, features["train"], y, m, list(train["frame_id"]),
                                 inputs.weight["pos_weight"], s6, d)
    del y, m
    checks = reproduction_checks(history, protocol_sha, d)

    frame = inputs.panels[inputs.panels["split"] == "validation"]["frame_id"].iloc[0]
    updates = history.groupby("budget_epochs").size().to_dict()
    metrics, counts, stats, shown, mean_map = score_budgets(heads, updates, features, inputs, references, s6, d, frame)
    outcome = decision(metrics, d)

    row = inputs.frames.set_index("frame_id").loc[frame]
    target, eligible = inputs.targets[frame]
    figures = [budget_figure(metrics, history, d, out / "figures"),
               heatmap_figure({"frame_id": frame, **row.to_dict()}, target, eligible, shown, mean_map, updates,
                              out / "figures")]
    save_tables(out, {"checks": checks, "fit_history": history, "budget_metrics": metrics, "frame_counts": counts,
                      "position_stats": stats}, outcome)
    head_sha = {e: save_head(heads[e], out / "heads" / f"pretrained_e{e:03d}.pt", protocol_sha[e]) for e in d.epochs}
    status = _status(bool(checks["passed"].all()), dev)
    write_summary(out, status, d, outcome, protocol_sha, head_sha,
                  {"device": str(dev), "feature_precision": feature_precision(dev.type, s6.feature_precision),
                   "gpu": torch.cuda.get_device_name(dev) if dev.type == "cuda" else None,
                   "extraction": extraction, "figures": [str(f) for f in figures],
                   "inputs": {k: v for k, v in inputs.identities.items() if k != "a7_cache"},
                   "encoder_state_sha256": tensor_sha256(original), "wall_s": time.time() - started})
    print(checks.to_string(index=False))
    print(f"{status}; decision: {outcome['outcome']}; wall time {time.time() - started:.0f} s")
    return status == "PASS"
