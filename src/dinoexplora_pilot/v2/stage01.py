"""V2 Stage 1 (``controls``, CPU): verify that the image, target and scorer agree in detector coordinates.

Reads the verified V1 train/validation probe frames, their A7 records (read-only cache), the saved V1 validation
exports, mean maps and panel heatmaps, and writes ``reports/v2/stage_01/``:

- ``checks.csv``, ``stage.json``: V2-01A (coordinate, translation, mismatch and oracle fixtures, and the frame trace)
  and V2-01B (template, pretrained scores and priors reproduced on the same 525 validation frames);
- ``alignment_checks.csv`` (V2-01A ledger), ``anchors.csv`` (V2-01B ledger), ``trace.csv``, ``translations.csv``,
  ``mismatches.csv``, ``pairing.csv``;
- ``control_metrics.csv`` (every control pooled and per angle, depth band and family), ``frame_counts.csv``,
  ``observability.csv``, ``derangement.csv``;
- ``exports/control=template/split=<split>/`` (V1's six Parquet tables, float64 scores) and ``figures/`` (registered
  overlays, trace cases, fixtures and aggregates, each PNG with its CSV).

.. code-block:: python

    result = run_controls("configs/pilot_v2.yaml")
"""

import hashlib
import json
import math
import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from matplotlib.figure import Figure

from dinoexplora_pilot import a7, stage06
from dinoexplora_pilot.audit import sha256_file
from dinoexplora_pilot.counting import count_frame, dose_quantile
from dinoexplora_pilot.detection import DetectionSettings, FrameScore, candidates, score_frame, write_exports
from dinoexplora_pilot.labels import compute_labels
from dinoexplora_pilot.probe_targets import geometric_mask, supervision
from dinoexplora_pilot.reporting import CheckRow
from dinoexplora_pilot.stage04 import BLUE, GREEN, ORANGE, VERMILLION, _bare, _canvas
from dinoexplora_pilot.v2 import alignment, cohort, controls, evidence
from dinoexplora_pilot.v2.common import V2Roots, clean, load_v2_config, v2_roots, write_csv, write_stage
from dinoexplora_pilot.v2.evidence import Ledger

TITLE = "Image, target and scorer agree in detector coordinates"
COMMAND = ("/pscratch/sd/i/iman/0_conda/DINOexploraNewDataset/bin/python -m dinoexplora_pilot.v2 controls "
           "--config configs/pilot_v2.yaml")
SPLITS = ("train", "validation")
# Entity colours shared with the V2 notebooks; the template is neutral.
COLOR = {"pretrained": "#257de0", "poisson_only": "#f47230", "physical_fixed": "#00b894", "template": "#3d3d3d"}
SHOWN_MODEL = "physical_fixed_seed0_epoch005"   # the second neural row of the overlays (V1's 420 A example arm)


# ---------------------------------------------------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------------------------------------------------


@dataclass
class Context:
    """Configuration, write roots, V1 settings and the verified probe frames with their references.

    .. code-block:: python

        ctx = load_context("configs/pilot_v2.yaml")
    """

    cfg: dict[str, Any]
    roots: V2Roots
    v1: dict[str, Any]
    decode: DetectionSettings
    inputs: stage06.Inputs
    references: dict[str, pd.DataFrame]
    k: int
    n_bins: int
    log: Callable[[str], None]
    timings: dict[str, float] = field(default_factory=dict)

    @property
    def c(self) -> dict[str, Any]:
        """The ``controls`` section of the V2 configuration."""
        return self.cfg["controls"]

    @property
    def stage(self) -> Path:
        """``reports/v2/stage_01``."""
        return self.roots.stage_dir(1)

    def split(self, name: str) -> pd.DataFrame:
        """The probe frames of one split, sorted by frame ID (each stack's frames are consecutive)."""
        return self.inputs.split(name)


def load_context(config: Path | str, log: Callable[[str], None] = print) -> Context:
    """Read the V2 configuration and the verified V1 probe frames, A7 records and train-only I_G edges.

    ``stage06.load_inputs`` checks the pinned frame table, weight, panels and plan, that the frames are exactly the
    frozen Stage 1 train/validation IDs, and that every A7 record equals its verified digest.

    .. code-block:: python

        ctx = load_context("configs/pilot_v2.yaml")
    """
    cfg = load_v2_config(config)
    if "controls" not in cfg:
        raise ValueError(f"{config}: missing the Stage 1 'controls' section")
    v1 = cohort.v1_config(cfg)
    s6 = stage06.settings(v1)
    started = time.time()
    inputs = stage06.load_inputs(v1, s6, log)
    references = {row.frame_id: stage06.reference_table(inputs.labels[row.frame_id], inputs.edges)
                  for row in inputs.frames.itertuples(index=False)}
    ctx = Context(cfg, v2_roots(cfg), v1, s6.decode, inputs, references, int(cfg["controls"]["precision_at"]),
                  len(inputs.edges) + 1, log)
    ctx.timings["inputs_s"] = time.time() - started
    return ctx


def model_table(cfg: Mapping[str, Any]) -> pd.DataFrame:
    """The nine saved V1 validation models: pretrained step 0 and each arm/seed at epochs 5 and 10.

    .. code-block:: python

        models = model_table(cfg)
    """
    run = Path(cfg["v1"]["run"])
    rows = []
    for (key, milestone), directory in evidence.validation_directories(cfg).items():
        if key == evidence.REFERENCE:
            arm, seed, base = key, "", run / "baseline"
        else:
            arm, seed = key.rsplit("_seed", 1)
            base = run / "arms" / arm / f"seed{seed}" / "milestones" / milestone
        rows.append({"model": f"{key}_{milestone}", "arm": arm, "seed": seed, "milestone": milestone,
                     "exports": str(directory), "record": str(base / "metrics.json"),
                     "mean_map": str(base / "mean_map.npy"), "panel_heatmaps": str(base / "panel_heatmaps.npz")})
    return pd.DataFrame(rows)


def _read(directory: Path | str, name: str, columns: list[str]) -> pd.DataFrame:
    table = pq.read_table(Path(directory) / f"{name}.parquet", columns=columns).to_pandas()
    if "frame_id" in table:
        table["frame_id"] = table["frame_id"].astype(str)
    return table


def _exported_references_equal(directory: Path | str, frames: pd.DataFrame,
                               references: Mapping[str, pd.DataFrame]) -> bool:
    """The export's frames and ordered reference coordinates equal ours (A7 cache), bitwise."""
    exported = _read(directory, "references", ["frame_id", "ref_index", "row", "col"])
    order = {f: i for i, f in enumerate(frames["frame_id"])}
    exported = exported.sort_values(["frame_id", "ref_index"], key=lambda c: c.map(order) if c.name == "frame_id"
                                    else c, kind="stable")
    ours = np.concatenate([references[f][["row", "col"]].to_numpy(np.float64) for f in frames["frame_id"]])
    ids = list(_read(directory, "frames", ["frame_id"])["frame_id"])
    return ids == list(frames["frame_id"]) and np.array_equal(exported[["row", "col"]].to_numpy(np.float64), ours)


# ---------------------------------------------------------------------------------------------------------------------
# Scoring every control
# ---------------------------------------------------------------------------------------------------------------------


@dataclass
class Scored:
    """Rows of ``control_metrics.csv`` and ``frame_counts.csv``, and the tables the figures read."""

    metrics: list[dict[str, Any]] = field(default_factory=list)
    counts: list[pd.DataFrame] = field(default_factory=list)
    tables: dict[tuple[str, str, str], dict[str, pd.DataFrame]] = field(default_factory=dict)
    lists: dict[tuple[str, str, str], dict[str, np.ndarray]] = field(default_factory=dict)

    def add(self, ctx: Context, split: str, control: str, model: str, frames: pd.DataFrame,
            scores: Sequence[FrameScore], keep: bool = False) -> dict[str, pd.DataFrame]:
        """Tabulate one control on one split; return its tables (kept for figures when ``keep``).

        .. code-block:: python

            tables = scored.add(ctx, "validation", "template", "none", frames, scores, keep=True)
        """
        identity = frames[["frame_id", "family_id", "nominal_alpha_mrad", "depth_A", "depth_band"]]
        tables = controls.evaluation_tables(identity, scores)
        labels = {"split": split, "control": control, "model": model}
        frames_s = frames.assign(family_id=frames["family_id"].astype(str))
        groups = controls.strata_rows(tables, frames_s, ctx.k, ctx.n_bins, **labels)
        for family, g in frames_s.groupby("family_id", sort=True):
            groups.append({**labels, "stratum": "family_id", "value": family,
                           **controls.summarize(tables, list(g["frame_id"]), ctx.k, ctx.n_bins)})
        self.metrics += groups
        self.counts.append(controls.frame_rows(tables, ctx.k, **labels))
        if keep:
            self.tables[(split, control, model)] = tables
        return tables

    def row(self, split: str, control: str, model: str, stratum: str = "all", value: str = "all") -> dict[str, Any]:
        """One pooled (or stratum) metrics row.

        .. code-block:: python

            scored.row("validation", "template", "none")["ap"]
        """
        for r in self.metrics:
            if (r["split"], r["control"], r["model"], r["stratum"], r["value"]) == (split, control, model, stratum,
                                                                                    value):
                return r
        raise KeyError((split, control, model, stratum, value))


def _check_record(ledger: Ledger, name: str, recorded: Mapping[str, Any], found: Mapping[str, Any], what: str,
                  source: Path | str) -> None:
    """Exact reproduction of a V1 ``metrics.json`` block (head metrics or mean-map floor) from our scoring."""
    for metric in ("frames", "references", "candidates", "predictions", "tp", "fp", "fn", "ranked_tp"):
        ledger.add(what, f"{metric} recomputed", name, recorded[metric], found[metric], source=source)
    for metric in ("f1", "ap", "precision", "recall", "median_error_px"):
        ledger.add(what, f"{metric} recomputed", name, recorded[metric], found[metric], 1e-12, source=source)


def score_validation_models(ctx: Context, scored: Scored, ledger: Ledger, donor_of: Mapping[str, str]
                            ) -> pd.DataFrame:
    """Each saved V1 head on its own frame, its mean training map and the wrong-frame donor, on the 525 frames.

    The head metrics and the mean-map floor must equal the model's ``metrics.json``; the mean map's bytes must equal
    the Stage 0 identified file; every export must hold our frames and A7 references.

    .. code-block:: python

        models = score_validation_models(ctx, scored, ledger_b, donor_of)
    """
    frames = ctx.split("validation")
    refs = {f: ctx.references[f] for f in frames["frame_id"]}
    models = model_table(ctx.cfg)
    stage0 = pd.read_csv(Path(ctx.c["stage0_verified"]) / "snapshots.csv", keep_default_na=False)
    known = dict(zip(stage0.loc[stage0["kind"] == "mean_map", "path"], stage0.loc[stage0["kind"] == "mean_map",
                                                                                   "file_sha256"], strict=True))
    for m in models.itertuples(index=False):
        started = time.time()
        record = json.loads(Path(m.record).read_text())
        ledger.add("frames", "export frames and ordered A7 references equal the 525 verified frames", m.model, True,
                   _exported_references_equal(m.exports, frames, refs), source=Path(m.exports) / "references.parquet")
        lists = controls.table_lists(_read(m.exports, "candidates", ["frame_id", "rank", "row", "col", "score"]))
        keep = m.model in ("pretrained_step0", SHOWN_MODEL)
        head = scored.add(ctx, "validation", "head", m.model, frames,
                          controls.score_lists(frames, lists, refs, ctx.decode), keep=keep)
        _check_record(ledger, m.model, record["metrics"], scored.row("validation", "head", m.model), "head",
                      m.record)
        del head
        ledger.add("priors", "mean-map file equals the Stage 0 identified file", m.model, known.get(m.mean_map),
                   sha256_file(m.mean_map), source=m.mean_map)
        mean_lists = controls.shared_map_lists(np.load(m.mean_map), frames, ctx.decode)
        scored.add(ctx, "validation", "mean_map", m.model, frames,
                   controls.score_lists(frames, mean_lists, refs, ctx.decode), keep=keep)
        _check_record(ledger, m.model, record["floor"], scored.row("validation", "mean_map", m.model),
                      "priors", m.record)
        scored.add(ctx, "validation", "wrong_frame", m.model, frames,
                   controls.score_lists(frames, lists, refs, ctx.decode, donor_of), keep=keep)
        if keep:
            scored.lists[("validation", "head", m.model)] = lists
            scored.lists[("validation", "mean_map", m.model)] = mean_lists
        ctx.log(f"  {m.model}: head AP {scored.row('validation', 'head', m.model)['ap']:.5f}, mean map "
                f"{scored.row('validation', 'mean_map', m.model)['ap']:.5f}, wrong frame "
                f"{scored.row('validation', 'wrong_frame', m.model)['ap']:.5f} ({time.time() - started:.0f} s)")
    return models


def score_train_pretrained(ctx: Context, scored: Scored, ledger: Ledger, donor_of: Mapping[str, str]) -> None:
    """The Stage 6 pretrained head on its own training frames, its mean map (``baseline/mean_map.npy``) and donors.

    .. code-block:: python

        score_train_pretrained(ctx, scored, ledger_b, donor_of)
    """
    frames = ctx.split("train")
    refs = {f: ctx.references[f] for f in frames["frame_id"]}
    directory = (Path(ctx.cfg["v1"]["verified"]["stage_06"]) / "exports" / "run=stage06_baseline" / "split=train" /
                 "arm=pretrained" / "milestone=step0" / "regime=clean")
    ledger.add("frames", "Stage 6 training export frames and ordered A7 references equal the 1,575 verified frames",
               "pretrained_step0", True, _exported_references_equal(directory, frames, refs),
               source=directory / "references.parquet")
    lists = controls.table_lists(_read(directory, "candidates", ["frame_id", "rank", "row", "col", "score"]))
    scored.add(ctx, "train", "head", "pretrained_step0", frames, controls.score_lists(frames, lists, refs, ctx.decode))
    mean_map = np.load(Path(ctx.cfg["v1"]["run"]) / "baseline" / "mean_map.npy")
    scored.add(ctx, "train", "mean_map", "pretrained_step0", frames,
               controls.score_lists(frames, controls.shared_map_lists(mean_map, frames, ctx.decode), refs, ctx.decode))
    scored.add(ctx, "train", "wrong_frame", "pretrained_step0", frames,
               controls.score_lists(frames, lists, refs, ctx.decode, donor_of))


def template_anchors(ctx: Context, scored: Scored, ledger: Ledger) -> None:
    """V2-01B anchors quoted in the V2 prompt: template, pretrained head and prior on the 525 validation frames.

    .. code-block:: python

        template_anchors(ctx, scored, ledger_b)
    """
    a, tol = ctx.c["anchors"], float(ctx.c["anchors"]["tolerance"])
    t = scored.row("validation", "template", "none")
    ledger.add("anchors", "template pooled AP at 2 px (prompt)", "validation, 525 frames", a["template_ap"], t["ap"],
               tol)
    ledger.add("anchors", "template P@100 (prompt)", "validation, 525 frames", a["template_p_at_100"], t["p_at_k"], tol)
    for alpha, value in a["template_ap_by_alpha"].items():
        found = scored.row("validation", "template", "none", "nominal_alpha_mrad", str(alpha))["ap"]
        ledger.add("anchors", f"template AP at {alpha} mrad (prompt)", "validation", value, found, tol)
    p = scored.row("validation", "head", "pretrained_step0")
    ledger.add("anchors", "pretrained head AP (prompt)", "validation", a["pretrained_ap"], p["ap"], tol)
    ledger.add("anchors", "pretrained head P@100 (prompt)", "validation", a["pretrained_p_at_100"], p["p_at_k"], tol)
    for seed in (0, 1):
        name = f"physical_fixed_seed{seed}_epoch005"
        ledger.add("anchors", "physical epoch-5 head P@100 (prompt range)", name, a["physical_p_at_100"],
                   scored.row("validation", "head", name)["p_at_k"], tol)
    floor = scored.row("validation", "mean_map", "pretrained_step0")
    for metric in ("f1", "ap"):
        ledger.add("anchors", f"pretrained mean-map prior {metric} (V1 status)", "validation",
                   a["pretrained_mean_map"][metric], floor[metric], tol)


# ---------------------------------------------------------------------------------------------------------------------
# Item 1: the frame trace
# ---------------------------------------------------------------------------------------------------------------------


def probe_radius_px(probe: np.ndarray) -> float:
    """Radius where the probe's azimuthal mean falls to half its central value (0.25 px bins, linear interpolation).

    .. code-block:: python

        probe_radius_px(stack.probe)   # ~ alpha / (lambda dq)
    """
    rows, cols = np.indices(probe.shape)
    r = np.hypot(rows - a7.CENTER[0], cols - a7.CENTER[1]).ravel()
    p = probe.astype(np.float64).ravel()
    edges = np.arange(0.0, 60.0, 0.25)
    which = np.digitize(r, edges) - 1
    total = np.bincount(which, p, minlength=len(edges))[:len(edges)]
    count = np.bincount(which, minlength=len(edges))[:len(edges)]
    profile = np.divide(total, count, out=np.zeros(len(edges)), where=count > 0)
    centers = edges + 0.125
    half = 0.5 * p[r < 1.0].mean()
    below = np.flatnonzero((profile < half) & (count > 0))
    j = int(below[0])
    return float(np.interp(half, [profile[j], profile[j - 1]], [centers[j], centers[j - 1]]))


def trace_frames(ctx: Context, models: pd.DataFrame, template_lists: Mapping[str, np.ndarray], ledger: Ledger
                 ) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Trace each seeded validation panel frame from its file to the match table (item 1).

    For every frame: file and depth axis, ``dataProbe`` (sum, center, FFT origin, disk radius), the count transform at
    the p50 dose and the model preprocessing, ``dataPots`` identity and q grid, A7 recomputed, the Gaussian target and
    geometry, and the saved pretrained/physical heatmaps decoded to the exported candidates and matches.

    Returns
    -------
    tuple[pd.DataFrame, dict[str, Any]]
        ``trace.csv`` and the arrays the trace figures show.

    .. code-block:: python

        trace, shown = trace_frames(ctx, models, template["validation"], ledger_a)
    """
    import torch

    from dinoexplora_pilot import views

    frames = ctx.split("validation").set_index("frame_id", drop=False)
    panel_ids = list(ctx.inputs.panels.loc[ctx.inputs.panels["split"] == "validation", "frame_id"])
    by_model = models.set_index("model")
    heatmaps = {name: np.load(by_model.loc[name, "panel_heatmaps"]) for name in ("pretrained_step0", SHOWN_MODEL)}
    exported = {name: (_read(by_model.loc[name, "exports"], "candidates", ["frame_id", "rank", "row", "col", "score"]),
                       _read(by_model.loc[name, "exports"], "frames", ["frame_id", "tp", "fp", "fn"]),
                       _read(by_model.loc[name, "exports"], "matches", ["frame_id", "rank", "ref_index", "distance"]))
                for name in heatmaps}
    dose_range = tuple(float(v) for v in ctx.v1["views"]["dose_range"])
    dose = dose_quantile(*dose_range, float(ctx.c["trace_dose_quantile"]))
    rows, shown = [], {"frames": {}, "heatmaps": {}, "stacks": {}}
    for frame_id in panel_ids:
        row = frames.loc[frame_id].to_dict()
        stack = controls.read_stack(row)
        meas, pots = stack.planes(row)
        lab = ctx.inputs.labels[frame_id]
        alpha = float(row["alpha_eff_mrad"])
        r_db = a7.direct_beam_radius_px(alpha)
        out: dict[str, Any] = {"frame_id": frame_id, "pretty_formula": row["pretty_formula"],
                               "nominal_alpha_mrad": row["nominal_alpha_mrad"], "alpha_eff_mrad": alpha,
                               "depth_A": row["depth_A"], "depth_index": row["depth_index"],
                               "depth_band": row["depth_band"], "path": row["path"], "meas_key": row["meas_key"],
                               "probe_key": row["probe_key"], "target_key": row["target_key"]}
        # File, axes and depth: (H, W, T) with depth last; the index holds the frame's thickness.
        out["file_sha256_ok"] = True   # read_stack refused any other bytes, target or probe sum
        out["layout"] = f"{stack.meas.shape} (rows, cols, depths)"
        out["depth_ok"] = int(stack.thicknesses[int(row["depth_index"])]) == int(row["depth_A"])
        # q grid: zero at pixel 128 along both axes, 0.02 1/A per pixel; A7 refuses any other plane.
        a7.validate_plane(np.ascontiguousarray(pots), stack.qx, stack.qy, float(row["energy_kev"]))
        out["q_zero_index"] = [int(np.argmin(np.abs(stack.qx))), int(np.argmin(np.abs(stack.qy)))]
        out["q_ok"] = out["q_zero_index"] == list(a7.CENTER)
        # Vacuum probe: its own sum, centered on (128, 128), which ifftshift moves to FFT index (0, 0).
        p = stack.probe.astype(np.float64)
        rr, cc = np.indices(p.shape)
        out["probe_sum"] = float(p.sum())
        out["probe_centroid"] = [float((p * rr).sum() / p.sum()), float((p * cc).sum() / p.sum())]
        # The probe is a flat-topped disk (its argmax is arbitrary), so its origin is the centroid of the ifftshifted
        # kernel in wrapped coordinates [-128, 128).
        kernel = np.fft.ifftshift(p)
        wr, wc = (rr + a7.CENTER[0]) % p.shape[0] - a7.CENTER[0], (cc + a7.CENTER[1]) % p.shape[1] - a7.CENTER[1]
        out["fft_origin_centroid"] = [float((kernel * wr).sum() / p.sum()), float((kernel * wc).sum() / p.sum())]
        out["probe_ok"] = (max(abs(v - c) for v, c in zip(out["probe_centroid"], a7.CENTER, strict=True)) < 1e-3
                           and max(map(abs, out["fft_origin_centroid"])) < 1e-3)
        # Effective beam radius: the probe disk (half maximum) against A7's r_DB - 1 = alpha / (lambda dq).
        out["probe_radius_px"] = probe_radius_px(stack.probe)
        out["disk_radius_px"] = r_db - 1.0
        out["beam_radius_px"] = r_db
        out["beam_radius_ok"] = r_db == float(row["beam_radius_px"]) == lab.beam_radius_px
        out["probe_radius_ok"] = abs(out["probe_radius_px"] - out["disk_radius_px"]) <= 1.0
        # The measured direct beam: the template response's maximum inside the disk radius sits at (128, 128). At 4 mrad
        # overlapping Bragg disks can outshine the beam there, so only 1 and 2 mrad are required.
        response = controls.hybrid_response(meas, stack.probe)
        inside = np.hypot(rr - a7.CENTER[0], cc - a7.CENTER[1]) <= r_db - 1.0
        peak = np.unravel_index(np.argmax(np.where(inside, response, -np.inf)), response.shape)
        out["template_beam_offset"] = [int(peak[0]) - a7.CENTER[0], int(peak[1]) - a7.CENTER[1]]
        out["template_beam_ok"] = out["template_beam_offset"] == [0, 0]
        # Count transform s = D / sum(P) at the p50 dose, then the one model-input transform.
        rng = cohort.v2_rng(f"stage01-trace-count:{frame_id}", 0)
        noisy = count_frame(meas, out["probe_sum"], dose, rng)
        scale = dose / out["probe_sum"]
        expected = scale * float(meas.sum(dtype=np.float64))
        counts = noisy.astype(np.float64) * scale
        out["dose"], out["count_scale"] = dose, scale
        out["counts_total"], out["counts_expected"] = float(counts.sum()), expected
        out["counts_z"] = (out["counts_total"] - expected) / math.sqrt(expected)
        low = counts <= 1000
        out["counts_integer_ok"] = bool(np.all(np.abs(counts[low] - np.rint(counts[low])) <= 0.01))
        out["counts_ok"] = abs(out["counts_z"]) <= 5.0 and out["counts_integer_ok"]
        x = views.preprocess(torch.from_numpy(np.ascontiguousarray(meas)))
        window = views.decode_window(x)
        reference = np.clip(np.log1p(meas.astype(np.float64) / views.OFFSET) / math.log1p(views.CEILING / views.OFFSET),
                            0.0, 1.0)
        out["input_shape"] = list(x.shape)
        out["window_max_diff"] = float(np.abs(window - reference[None]).max())
        out["window_ok"] = out["input_shape"] == [3, 256, 256] and out["window_max_diff"] <= 1e-6
        # dataPots plane, A7 recomputed on it, Gaussian target and geometry.
        out["pots_plane_ok"] = hashlib.sha256(np.ascontiguousarray(pots).tobytes()).hexdigest() == \
            row["plane_sha256"] == lab.plane_sha256
        recomputed = compute_labels(np.ascontiguousarray(pots), stack.qx, stack.qy, lab.key)
        out["a7_reproducible"] = recomputed.digest() == lab.digest() == row["label_sha256"]
        target, eligible = supervision(lab)
        out["n_accepted"], out["n_ignored"] = len(lab.peaks), int(lab.ignore_mask.sum())
        out["eligible_pixels"] = int(eligible.sum())
        out["positive_mass"] = float(np.sum(target, where=eligible, dtype=np.float64))
        out["target_ok"] = (out["eligible_pixels"] == int(row["eligible_pixels"])
                            and out["positive_mass"] == float(row["positive_mass"]))
        geometry = geometric_mask(alpha)
        # Saved head outputs: decoding them reproduces the exported candidates, counts and primary matches.
        for name, maps in heatmaps.items():
            heat = maps[stage06.safe_id(frame_id)]
            found = candidates(heat, geometry, ctx.decode)
            cand, counts_table, matches = exported[name]
            mine = cand[cand["frame_id"] == frame_id].sort_values("rank")
            same = len(found) == len(mine) and np.array_equal(found[:, :2], mine[["row", "col"]].to_numpy(np.float64)) \
                and np.array_equal(found[:, 2].astype(np.float32), mine["score"].to_numpy(np.float32))
            sc = score_frame(frame_id, found, ctx.references[frame_id], ctx.decode)
            c = sc.counts()
            rec = counts_table.set_index("frame_id").loc[frame_id]
            m = matches[matches["frame_id"] == frame_id].sort_values("rank")
            same_matches = np.array_equal(sc.primary[0], m["rank"].to_numpy()) and \
                np.array_equal(sc.primary[1], m["ref_index"].to_numpy()) and \
                np.allclose(sc.primary[2], m["distance"].to_numpy(), rtol=0, atol=1e-12)
            tag = "pretrained" if name == "pretrained_step0" else "physical"
            out[f"{tag}_candidates"] = len(found)
            out[f"{tag}_tp_fp_fn"] = [c["tp"], c["fp"], c["fn"]]
            out[f"{tag}_decode_ok"] = bool(same and [c["tp"], c["fp"], c["fn"]] == [int(rec["tp"]), int(rec["fp"]),
                                                                                       int(rec["fn"])] and same_matches)
            shown["heatmaps"][(name, frame_id)] = heat
        found = template_lists[frame_id]
        out["template_candidates"] = len(found)
        sc = score_frame(frame_id, found, ctx.references[frame_id], ctx.decode)
        out[f"template_top{ctx.k}_tp"] = int((sc.ranked[0][:ctx.k] >= 0).sum())
        rows.append(out)
        shown["frames"][frame_id] = {"row": row, "meas": meas, "pots": pots, "window": reference, "target": target,
                                     "labels": lab, "response": response,
                                     "probe": stack.probe}
        ctx.log(f"  trace {frame_id}: A7 {out['n_accepted']} centers, probe r {out['probe_radius_px']:.2f} px "
                f"(disk {out['disk_radius_px']:.2f}), counts z {out['counts_z']:+.2f}")
    table = pd.DataFrame(rows)
    checks = {"depth_ok": "depth index holds the frame's thickness (dataMeas/dataPots depth last)",
              "q_ok": "q grid zero at pixel (128, 128), 0.02 1/A per pixel (A7 plane check)",
              "probe_ok": "vacuum probe centroid at (128, 128); ifftshift puts it at FFT index (0, 0) (1e-3 px)",
              "probe_radius_ok": "probe disk half-maximum radius within 1 px of alpha / (lambda dq)",
              "beam_radius_ok": "beam radius r_DB = recorded and = label record",
              "counts_ok": "count transform s = D / sum(P): total within 5 sigma, integer counts",
              "window_ok": "preprocessing keeps (row, col): decoded window = log window, 3 x 256 x 256",
              "pots_plane_ok": "dataPots plane SHA-256 = the label record's plane digest",
              "a7_reproducible": "A7 recomputed on the plane = cached record = verified label digest",
              "target_ok": "Gaussian target: eligible pixels and positive mass = Stage 3 record",
              "pretrained_decode_ok": "saved pretrained heatmap decodes to the exported candidates, counts and matches",
              "physical_decode_ok": "saved physical epoch-5 heatmap decodes to the exported candidates, counts and "
                                    "matches"}
    for column, item in checks.items():
        ledger.add("trace", item, f"{len(table)} validation panel frames", len(table), int(table[column].sum()))
    resolved = table["nominal_alpha_mrad"] <= 2
    ledger.add("trace", "template maximum inside the beam disk at exactly (128, 128): the measured beam is registered "
               "with the probe", f"{int(resolved.sum())} panel frames at 1 and 2 mrad", int(resolved.sum()),
               int(table.loc[resolved, "template_beam_ok"].sum()))
    ledger.add("trace", "template maximum inside the beam disk at 4 mrad (overlapping Bragg disks may outshine the "
               "beam; measured)", f"{int((~resolved).sum())} panel frames at 4 mrad",
               "; ".join(f"{f[:8]} {d} A: {o}" for f, d, o in table.loc[~resolved, ["frame_id", "depth_A",
                                                                                  "template_beam_offset"]].values),
               None)
    return table, shown


# ---------------------------------------------------------------------------------------------------------------------
# Figures (imshow origin "upper": x = col, y = row, detector pixels)
# ---------------------------------------------------------------------------------------------------------------------


def save_figure(fig: Figure, records: list[dict[str, Any]], name: str, folder: Path, roots: V2Roots) -> Path:
    """Write a figure as PNG (atomically, guarded) and its plotted values as CSV beside it.

    .. code-block:: python

        save_figure(fig, records, "validation_controls_aggregate", stage / "figures", roots)
    """
    png = roots.guard(folder / f"{name}.png")
    png.parent.mkdir(parents=True, exist_ok=True)
    temporary = png.with_name(f".{png.stem}.{os.getpid()}.tmp.png")
    fig.savefig(temporary, dpi=110)
    os.replace(temporary, png)
    write_csv(folder / f"{name}.csv", pd.DataFrame(records), roots)
    return png


def _model_color(model: str) -> str:
    return next((v for k, v in COLOR.items() if model.startswith(k)), COLOR["template"])


def controls_figure(scored: Scored, models: pd.DataFrame, folder: Path, roots: V2Roots, k: int) -> Path:
    """Validation AP and P@100 of each saved head beside its mean-map prior and wrong-frame control, with the template.

    .. code-block:: python

        controls_figure(scored, models, stage / "figures", roots, 100)
    """
    fig, axes = _canvas(1, 2, width=6.4, height=3.6)
    records = []
    names = list(models["model"])
    x = np.arange(len(names))
    for ax, metric, label in ((axes[0, 0], "ap", "pooled ranked AP (2 px)"), (axes[0, 1], "p_at_k", f"P@{k}")):
        for offset, (control, hatch, alpha) in zip((-0.27, 0.0, 0.27), (("head", "", 1.0), ("mean_map", "//", 0.45),
                                                                         ("wrong_frame", "xx", 0.2)), strict=True):
            values = [scored.row("validation", control, n)[metric] for n in names]
            ax.bar(x + offset, values, width=0.26, color=[_model_color(n) for n in names], alpha=alpha, hatch=hatch,
                   edgecolor="white", label=control.replace("_", " "))
            records += [{"metric": metric, "control": control, "model": n, "value": v}
                        for n, v in zip(names, values, strict=True)]
        template = scored.row("validation", "template", "none")[metric]
        wrong = scored.row("validation", "template_wrong_frame", "none")[metric]
        ax.axhline(template, color=COLOR["template"], linewidth=1.4, label=f"template {template:.4f}")
        ax.axhline(wrong, color=COLOR["template"], linewidth=1.0, linestyle=":", label=f"template, wrong frame "
                   f"{wrong:.4f}")
        records += [{"metric": metric, "control": "template", "model": "none", "value": template},
                    {"metric": metric, "control": "template_wrong_frame", "model": "none", "value": wrong}]
        ax.set_xticks(x, [n.replace("_seed", " s").replace("_epoch0", " e").replace("_step0", "") for n in names],
                      rotation=35, ha="right", fontsize=7)
        ax.set_ylabel(label)
        ax.set_ylim(0, 1.45 * template)
        ax.legend(fontsize=6.5, frameon=False, loc="upper center", ncol=3)
    fig.suptitle("Validation (525 frames): saved V1 heads vs their mean-map prior and a wrong-frame prediction; "
                 "the vacuum-probe template as reference", fontsize=9)
    return save_figure(fig, records, "validation_controls_aggregate", folder, roots)


def angle_figure(scored: Scored, folder: Path, roots: V2Roots) -> Path:
    """AP per convergence angle for the template, the pretrained and physical heads and their controls.

    .. code-block:: python

        angle_figure(scored, stage / "figures", roots)
    """
    fig, axes = _canvas(1, 2, width=5.0, height=3.4)
    records = []
    lines = [("template", "none", COLOR["template"], "-", "template"),
             ("template_wrong_frame", "none", COLOR["template"], ":", "template, wrong frame"),
             ("head", "pretrained_step0", COLOR["pretrained"], "-", "pretrained head"),
             ("mean_map", "pretrained_step0", COLOR["pretrained"], "--", "pretrained mean map"),
             ("wrong_frame", "pretrained_step0", COLOR["pretrained"], ":", "pretrained, wrong frame"),
             ("head", SHOWN_MODEL, COLOR["physical_fixed"], "-", "physical s0 e5 head")]
    for ax, metric in zip(axes[0], ("ap", "p_at_k"), strict=True):
        for control, model, color, style, label in lines:
            values = [scored.row("validation", control, model, "nominal_alpha_mrad", str(a))[metric] for a in (1, 2, 4)]
            ax.plot([1, 2, 4], values, style, color=color, marker="o", markersize=4, label=label)
            records += [{"metric": metric, "control": control, "model": model, "alpha_mrad": a, "value": v}
                        for a, v in zip((1, 2, 4), values, strict=True)]
        ax.set(xticks=[1, 2, 4], xticklabels=["1", "2", "4"], xlabel="nominal semiangle (mrad)",
               ylabel="pooled ranked AP (2 px)" if metric == "ap" else "P@100")
        ax.legend(fontsize=6.5, frameon=False)
    fig.suptitle("Validation by convergence angle", fontsize=9)
    return save_figure(fig, records, "validation_by_angle_aggregate", folder, roots)


def observability_figure(table: pd.DataFrame, folder: Path, roots: V2Roots, k: int) -> Path:
    """Share of A7 references the template resolves, by angle and depth band, isolated or overlapping.

    .. code-block:: python

        observability_figure(observability_table, stage / "figures", roots, 100)
    """
    fig, axes = _canvas(1, 3, width=3.6, height=3.2)
    records = []
    bands = ["20-80", "100-300", "320-500"]
    for ax, alpha in zip(axes[0], (1, 2, 4), strict=True):
        for split, style in (("train", "--"), ("validation", "-")):
            for isolated, color in ((True, BLUE), (False, ORANGE)):
                g = table[(table["split"] == split) & (table["nominal_alpha_mrad"] == alpha)
                          & (table["isolated"] == isolated)].groupby("depth_band")[["references", "template_peak"]]\
                    .sum().reindex(bands)
                share = g["template_peak"] / g["references"]
                ax.plot(bands, share, style, color=color, marker="o", markersize=4,
                        label=f"{split}, {'isolated' if isolated else 'overlapping'}")
                records += [{"split": split, "alpha_mrad": alpha, "isolated": isolated, "depth_band": b,
                             "references": int(g.loc[b, "references"]) if pd.notna(g.loc[b, "references"]) else 0,
                             "share_template_peak": float(s)} for b, s in zip(bands, share, strict=True)]
        ax.set(ylim=(0, 1), title=f"{alpha} mrad", xlabel="depth band (A)", ylabel="share of A7 references")
        ax.legend(fontsize=6, frameon=False)
    fig.suptitle("A7 references resolved by the calibrated template (a ranked-matcher local maximum within 2 px); "
                 "isolated = no other reference within 2 disk radii", fontsize=8.5)
    return save_figure(fig, records, "observability_aggregate", folder, roots)


def fixtures_figure(shown: Mapping[str, Any], translations: pd.DataFrame, folder: Path, roots: V2Roots,
                    n_top: int) -> Path:
    """The synthetic asymmetric-disk fixture: frame, template response with the known centers per variant.

    .. code-block:: python

        fixtures_figure(shown, translations, stage / "figures", roots, 7)
    """
    names = list(shown["found"])
    fig, axes = _canvas(1, 1 + len(names), width=3.3, height=3.4)
    centers = shown["centers"]
    axes[0, 0].imshow(np.log10(shown["meas"] + 1e-3), cmap="gray", origin="upper")
    axes[0, 0].scatter(centers[:, 1], centers[:, 0], s=40, facecolors="none", edgecolors=BLUE, linewidths=0.9)
    axes[0, 0].set_title("synthetic frame (log) + known centers", fontsize=8)
    records = [{"kind": "center", "row": r, "col": c} for r, c in centers]
    for ax, name in zip(axes[0, 1:], names, strict=True):
        found = shown["found"][name][:n_top]
        ax.imshow(np.log10(shown["meas"] + 1e-3), cmap="gray", origin="upper", alpha=0.5)
        ax.scatter(centers[:, 1], centers[:, 0], s=40, facecolors="none", edgecolors=BLUE, linewidths=0.9,
                   label="known center")
        ax.scatter(found[:, 1], found[:, 0], s=30, marker="+", color=VERMILLION, linewidths=1.0,
                   label=f"first {n_top} template candidates")
        ax.set_title(name, fontsize=8)
        ax.legend(fontsize=6, loc="lower left")
        records += [{"kind": "candidate", "variant": name, "rank": i, "row": r, "col": c, "score": s}
                    for i, (r, c, s) in enumerate(found)]
    for ax in axes[0]:
        _bare(ax)
    passed = translations.groupby("chain")["passed"].agg(["sum", "size"])
    fig.suptitle("Template coordinates on asymmetric disks; translations passing: " + ", ".join(
        f"{c} {int(r['sum'])}/{int(r['size'])}" for c, r in passed.iterrows()), fontsize=8.5)
    return save_figure(fig, records, "fixtures_aggregate", folder, roots)


def _top_marks(ax: Any, found: np.ndarray, ranked: np.ndarray, k: int) -> tuple[int, int]:
    top, hit = found[:k], ranked[:k] >= 0
    ax.scatter(top[hit, 1], top[hit, 0], s=16, marker="+", color=GREEN, linewidths=0.9, label=f"TP {int(hit.sum())}")
    ax.scatter(top[~hit, 1], top[~hit, 0], s=14, marker="x", color=VERMILLION, linewidths=0.8,
               label=f"FP {int((~hit).sum())}")
    return int(hit.sum()), int((~hit).sum())


def overlay_figures(ctx: Context, shown: Mapping[str, Any], scored: Scored, donor_of: Mapping[str, str],
                    template_lists: Mapping[str, np.ndarray], mean_map: np.ndarray, folder: Path) -> list[Path]:
    """Registered overlays of each trace frame: input with A7 centers, template, two saved heads, the mean-map prior
    and the wrong-frame donor, each with its first 100 candidates marked TP/FP by the ranked 2 px matcher.

    .. code-block:: python

        overlay_figures(ctx, shown, scored, donor_of, template["validation"], mean_map, stage / "figures")
    """
    paths = []
    k = ctx.k
    for frame_id, f in shown["frames"].items():
        row, lab = f["row"], f["labels"]
        refs = lab.peaks[["row", "col"]].to_numpy()
        geometry = geometric_mask(float(row["alpha_eff_mrad"]))
        excluded = np.ma.masked_where(geometry, np.ones(geometry.shape))
        mean_lists = scored.lists[("validation", "mean_map", "pretrained_step0")]
        head_lists = scored.lists[("validation", "head", "pretrained_step0")]
        panels = [("template (0.5 + atan r / pi)", controls.template_scores(f["response"]), template_lists[frame_id]),
                  ("pretrained head", shown["heatmaps"][("pretrained_step0", frame_id)], head_lists[frame_id]),
                  ("physical s0 e5 head", shown["heatmaps"][(SHOWN_MODEL, frame_id)],
                   scored.lists[("validation", "head", SHOWN_MODEL)][frame_id]),
                  ("pretrained mean-map prior", mean_map, mean_lists[frame_id]),
                  (f"wrong frame: pretrained head of {donor_of[frame_id][:8]}", None, head_lists[donor_of[frame_id]])]
        fig, axes = _canvas(1, 1 + len(panels), width=3.0, height=3.25)
        ax = axes[0, 0]
        ax.imshow(f["window"], cmap="gray", vmin=0, vmax=1, origin="upper")
        ax.scatter(refs[:, 1], refs[:, 0], s=10, facecolors="none", edgecolors=BLUE, linewidths=0.6,
                   label=f"A7 accepted ({len(refs)})")
        ax.set_title("input window + A7 centers", fontsize=7.5)
        ax.legend(fontsize=5.5, loc="upper right")
        records: list[dict[str, Any]] = [{"kind": "reference", "ref_index": i, "row": r, "col": c}
                                         for i, (r, c) in enumerate(refs)]
        for ax, (title, heat, found) in zip(axes[0, 1:], panels, strict=True):
            if heat is None:
                ax.imshow(f["window"], cmap="gray", vmin=0, vmax=1, origin="upper", alpha=0.6)
            else:
                ax.imshow(heat, cmap="Blues", origin="upper", vmin=float(np.percentile(heat[geometry], 1)),
                          vmax=float(np.percentile(heat[geometry], 99.5)))
            ax.imshow(excluded, cmap="Greys", vmin=0, vmax=2, alpha=0.35, origin="upper")
            sc = score_frame(frame_id, found, ctx.references[frame_id], ctx.decode)
            tp, fp = _top_marks(ax, found, sc.ranked[0], k)
            ax.set_title(f"{title}\nfirst {k}: TP {tp}, FP {fp}", fontsize=7)
            ax.legend(fontsize=5.5, loc="upper right")
            records += [{"kind": "candidate", "panel": title, "rank": i, "row": r, "col": c, "score": s,
                         "ranked_ref": int(sc.ranked[0][i])} for i, (r, c, s) in enumerate(found[:k])]
        for ax in axes[0]:
            _bare(ax)
        fig.suptitle(f"validation · {frame_id} · {row['pretty_formula']} · alpha {row['nominal_alpha_mrad']} mrad · "
                     f"{row['depth_A']} A · shaded = beam/edge exclusion", fontsize=8.5)
        paths.append(save_figure(fig, records, f"validation_{stage06.safe_id(frame_id)}_overlay", folder, ctx.roots))
    return paths


def _crop(center: Sequence[float], half: int = 20) -> tuple[slice, slice, list[float]]:
    r0 = int(min(max(round(center[0]) - half, 0), 256 - 2 * half - 1))
    c0 = int(min(max(round(center[1]) - half, 0), 256 - 2 * half - 1))
    size = 2 * half + 1
    return slice(r0, r0 + size), slice(c0, c0 + size), [c0 - 0.5, c0 + size - 0.5, r0 + size - 0.5, r0 - 0.5]


def pick_cases(shown: Mapping[str, Any], observed: pd.DataFrame) -> list[tuple[str, str, int]]:
    """Seeded crop cases from the trace frames: an isolated strong disk, a weak peak, an overlapping pair and a dense
    4 mrad overlap (frame ID, reference index).

    .. code-block:: python

        cases = pick_cases(shown, observability_rows)
    """
    obs = observed[observed["frame_id"].isin(list(shown["frames"]))].copy()
    obs["I_G"] = [shown["frames"][f]["labels"].peaks["I_G"].iloc[i] for f, i in zip(obs["frame_id"], obs["ref_index"],
                                                                                    strict=True)]
    cases = []
    pick = obs[(obs["nominal_alpha_mrad"] == 1) & obs["isolated"] & (obs["intensity_bin"] == 3)]
    if len(pick):
        r = pick.sort_values(["I_G", "frame_id"], ascending=[False, True]).iloc[0]
        cases.append(("isolated strong disk", r["frame_id"], int(r["ref_index"])))
    pick = obs[(obs["nominal_alpha_mrad"] == 2) & (obs["intensity_bin"] == 0)]
    if len(pick):
        r = pick.sort_values(["nearest_px", "frame_id"], ascending=[False, True]).iloc[0]
        cases.append(("weak peak", r["frame_id"], int(r["ref_index"])))
    pick = obs[(obs["nominal_alpha_mrad"] == 2) & ~obs["isolated"] & (obs["intensity_bin"] >= 2)]
    if len(pick):
        r = pick.sort_values(["nearest_px", "frame_id"]).iloc[0]
        cases.append(("overlapping disks", r["frame_id"], int(r["ref_index"])))
    pick = obs[(obs["nominal_alpha_mrad"] == 4) & (obs["intensity_bin"] == 3)]
    if len(pick):
        r = pick.sort_values(["I_G", "frame_id"], ascending=[False, True]).iloc[0]
        cases.append(("dense overlap, 4 mrad", r["frame_id"], int(r["ref_index"])))
    return cases


def cases_figure(ctx: Context, shown: Mapping[str, Any], cases: Sequence[tuple[str, str, int]],
                 template_lists: Mapping[str, np.ndarray], fx: Mapping[str, Any], folder: Path) -> Path:
    """Crops through the coordinate chain (window, dataPots + A7, template, Gaussian target, pretrained head) for the
    seeded cases and an empty synthetic frame (direct beam only: no reference, every candidate is a false positive).

    .. code-block:: python

        cases_figure(ctx, shown, cases, template["validation"], fx, stage / "figures")
    """
    columns = ("input window", "dataPots (log10) + A7", "template + candidates", "Gaussian target",
               "pretrained heatmap")
    fig, axes = _canvas(len(cases) + 1, len(columns), width=2.5, height=2.55)
    records: list[dict[str, Any]] = []
    for i, (case, frame_id, ref_index) in enumerate(cases):
        f = shown["frames"][frame_id]
        refs = f["labels"].peaks[["row", "col"]].to_numpy()
        rs, cs, extent = _crop(refs[ref_index])
        found = template_lists[frame_id]
        inside = (found[:, 0] >= rs.start) & (found[:, 0] < rs.stop) & (found[:, 1] >= cs.start) & \
            (found[:, 1] < cs.stop) & (np.arange(len(found)) < ctx.k)
        near = (refs[:, 0] >= rs.start) & (refs[:, 0] < rs.stop) & (refs[:, 1] >= cs.start) & (refs[:, 1] < cs.stop)
        images = (f["window"], np.log10(np.maximum(f["pots"].astype(np.float64), 1e-12)),
                  controls.template_scores(f["response"]), f["target"],
                  shown["heatmaps"][("pretrained_step0", frame_id)])
        for j, image in enumerate(images):
            ax = axes[i, j]
            ax.imshow(image[rs, cs], cmap="gray" if j < 2 else "Blues", origin="upper", extent=extent)
            ax.scatter(refs[near, 1], refs[near, 0], s=30, facecolors="none", edgecolors=BLUE, linewidths=0.8)
            ax.scatter(*refs[ref_index][::-1], s=60, facecolors="none", edgecolors=ORANGE, linewidths=1.2)
            if j == 2:
                ax.scatter(found[inside, 1], found[inside, 0], s=24, marker="+", color=VERMILLION, linewidths=0.9)
            ax.tick_params(labelsize=5.5)
            if i == 0:
                ax.set_title(columns[j], fontsize=7.5)
        axes[i, 0].set_ylabel(f"{case}\n{frame_id[:8]} {f['row']['nominal_alpha_mrad']} mrad {f['row']['depth_A']} A",
                              fontsize=6.5)
        records.append({"case": case, "frame_id": frame_id, "ref_index": ref_index, "row": refs[ref_index][0],
                        "col": refs[ref_index][1], "I_G": float(f["labels"].peaks["I_G"].iloc[ref_index]),
                        "crop_rows": f"{rs.start}:{rs.stop}", "crop_cols": f"{cs.start}:{cs.stop}",
                        "references_in_crop": int(near.sum()), "template_top_candidates_in_crop": int(inside.sum())})
    # The empty synthetic case: the direct beam only.
    meas, probe = alignment.synthetic_frame(fx, centers=np.empty((0, 2)), amplitudes=[])
    response = controls.hybrid_response(meas, probe)
    found = candidates(controls.template_scores(response), geometric_mask(float(fx["alpha_mrad"])), ctx.decode)
    sc = score_frame("synthetic-empty", found, pd.DataFrame({"row": [], "col": [], "z": [], "I_G": [],
                                                             "intensity_bin": []}), ctx.decode)
    rs, cs, extent = _crop(a7.CENTER, 24)
    i = len(cases)
    axes[i, 0].imshow(np.log10(meas[rs, cs] + 1e-3), cmap="gray", origin="upper", extent=extent)
    axes[i, 2].imshow(controls.template_scores(response)[rs, cs], cmap="Blues", origin="upper", extent=extent)
    near = (found[:, 0] >= rs.start) & (found[:, 0] < rs.stop) & (found[:, 1] >= cs.start) & (found[:, 1] < cs.stop)
    axes[i, 2].scatter(found[near, 1], found[near, 0], s=24, marker="+", color=VERMILLION, linewidths=0.9)
    for j in (1, 3, 4):
        axes[i, j].axis("off")
    for j in (0, 2):
        axes[i, j].tick_params(labelsize=5.5)
    axes[i, 0].set_ylabel("empty synthetic\n(direct beam only)", fontsize=6.5)
    counts = sc.counts()
    axes[i, 1].text(0.0, 0.5, f"references 0\ncandidates {counts['n_candidates']}\nprimary FP {counts['fp']}\n"
                    "AP undefined (no references)", fontsize=7, transform=axes[i, 1].transAxes)
    records.append({"case": "empty synthetic", "frame_id": "synthetic", "references_in_crop": 0,
                    "candidates": counts["n_candidates"], "fp": counts["fp"], "tp": counts["tp"]})
    fig.suptitle("Trace cases (orange ring = case reference, blue = A7 centers, red + = template candidates among the "
                 "first 100); axes in detector pixels", fontsize=8)
    return save_figure(fig, records, "trace_cases", folder, ctx.roots)


# ---------------------------------------------------------------------------------------------------------------------
# The action
# ---------------------------------------------------------------------------------------------------------------------


def _far_references(ctx: Context, frames: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Each frame's references replaced by those of the same stack's farthest depth (20 A <-> 500 A)."""
    cell = frames.set_index(["uuid", "nominal_alpha_mrad", "depth_A"])["frame_id"]
    out = {}
    for row in frames.itertuples(index=False):
        far = 500 if row.depth_A <= 260 else 20
        out[row.frame_id] = ctx.references[cell.loc[(row.uuid, row.nominal_alpha_mrad, far)]]
    return out


def field_pairs(ctx: Context) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """(slot-0 baseline, slot-1 other-field) manifest views of the V1 regression specimen at every angle, one depth.

    .. code-block:: python

        pairs = field_pairs(ctx)
    """
    from dinoexplora_pilot import views

    # The verified V1 clean manifest (SHA-256 pinned): slot 1 holds another field of the same specimen and optics.
    manifest = views.load_training_manifest(ctx.v1)
    quartet = ctx.v1["views"]["check"]["quartet"]
    rows = manifest[(manifest["uuid"] == quartet["uuid"]) & (manifest["depth_A"] == int(quartet["depth_A"]))]
    pairs = []
    for alpha in (1, 2, 4):
        g = rows[rows["nominal_alpha_mrad"] == alpha]
        own = g[g["role"] == "baseline"].iloc[0].to_dict()
        other = g[g["role"] == "defocus_p_B"].iloc[0].to_dict()
        pairs.append((own, other))
    return pairs


def observability_table(rows: pd.DataFrame, k: int) -> pd.DataFrame:
    """References with a template peak (any rank and among the first k) by split, angle, depth band, I_G bin and
    isolation.

    .. code-block:: python

        observability_table(per_reference, 100)
    """
    return (rows.groupby(["split", "nominal_alpha_mrad", "depth_band", "intensity_bin", "isolated"])
            .agg(references=("ref_index", "size"), template_peak=("template_peak", "sum"),
                 template_topk=(f"template_top{k}", "sum")).reset_index()
            .assign(share_template_peak=lambda t: t["template_peak"] / t["references"],
                    share_template_topk=lambda t: t["template_topk"] / t["references"]))


def _margin(scored: Scored, arms: tuple[str, str, str | None], name: str, metric: str, stratum: str = "all",
            value: str = "all") -> float:
    """A control's value minus the larger of its wrong-frame and (if any) mean-map controls on one stratum."""
    own, wrong, prior = arms
    others = [scored.row("validation", wrong, name, stratum, value)[metric]]
    if prior:
        others.append(scored.row("validation", prior, name, stratum, value)[metric])
    return scored.row("validation", own, name, stratum, value)[metric] - max(others)


def content_margins(scored: Scored, models: Sequence[str]) -> pd.DataFrame:
    """Per model: head AP and P@100 minus the larger of its mean-map and wrong-frame controls, pooled and per family.

    The Stage 2 development target for a useful readout is a pooled AP margin >= 0.01 with a positive margin in a
    majority of the seven families.

    .. code-block:: python

        content_margins(scored, ["template", *models])
    """
    rows = []
    for model in models:
        arms = ("template", "template_wrong_frame", None) if model == "template" else \
            ("head", "wrong_frame", "mean_map")
        name = "none" if model == "template" else model
        families = sorted({r["value"] for r in scored.metrics if r["split"] == "validation"
                           and r["control"] == arms[0] and r["model"] == name and r["stratum"] == "family_id"})
        per_family = [_margin(scored, arms, name, "ap", "family_id", f) for f in families]
        ap_margin = _margin(scored, arms, name, "ap")
        positive = int(sum(m > 0 for m in per_family))
        rows.append({"model": model, "ap": scored.row("validation", arms[0], name)["ap"],
                     "ap_mean_map": scored.row("validation", arms[2], name)["ap"] if arms[2] else None,
                     "ap_wrong_frame": scored.row("validation", arms[1], name)["ap"], "ap_margin": ap_margin,
                     "p_at_k_margin": _margin(scored, arms, name, "p_at_k"), "families_positive": positive,
                     "families": len(families),
                     "meets_stage2_target": ap_margin >= 0.01 and positive > len(families) / 2})
    return pd.DataFrame(rows)


def run_controls(config: Path | str, log: Callable[[str], None] = print) -> dict[str, Any]:
    """The ``controls`` action: every Stage 1 output; returns the check statuses, outputs and key numbers.

    .. code-block:: python

        run_controls("configs/pilot_v2.yaml")["checks"]   # {'V2-01A': 'PASS', 'V2-01B': 'PASS'}
    """
    start = time.time()
    ctx = load_context(config, log)
    stage, figures, c = ctx.stage, ctx.stage / "figures", ctx.c
    fx = c["fixtures"]
    version = ctx.cfg["cohort"]["version"]
    ledger_a, ledger_b = Ledger(), Ledger()
    scored = Scored()

    # Item 3: the template on both splits (one verified read per stack), with its wrong-frame control.
    template, donors, donor_of = {}, {}, {}
    for split in SPLITS:
        frames = ctx.split(split)
        started = time.time()
        reader = controls.StackReader()
        exponent = float(c["template"]["magnitude_exponent"])
        template[split] = controls.template_lists(frames, reader, ctx.decode, exponent)
        ctx.timings[f"template_{split}_s"] = time.time() - started
        donors[split] = controls.derangement(frames["family_id"], version, int(c["wrong_frame"]["seed"]),
                                             str(c["wrong_frame"]["purpose"]))
        donor_of[split] = controls.donor_frames(frames, donors[split])
        refs = {f: ctx.references[f] for f in frames["frame_id"]}
        tables = scored.add(ctx, split, "template", "none", frames,
                            controls.score_lists(frames, template[split], refs, ctx.decode), keep=True)
        directory = ctx.roots.guard(stage / "exports" / "control=template" / f"split={split}")
        write_exports(tables, directory)
        scored.add(ctx, split, "template_wrong_frame", "none", frames,
                   controls.score_lists(frames, template[split], refs, ctx.decode, donor_of[split]))
        log(f"template {split}: {len(frames)} frames, {reader.reads} stacks, AP "
            f"{scored.row(split, 'template', 'none')['ap']:.5f}, P@{ctx.k} "
            f"{scored.row(split, 'template', 'none')['p_at_k']:.4f} ({ctx.timings[f'template_{split}_s']:.0f} s)")
        # Item 2: the exact oracle and the ideal-target ceiling.
        started = time.time()
        for name, scores in alignment.oracle_fixtures(ledger_a, split, frames, refs, ctx.inputs.labels, ctx.decode,
                                                      ctx.k).items():
            scored.add(ctx, split, name, "none", frames, scores)
        ctx.timings[f"oracle_{split}_s"] = time.time() - started

    # Item 4: saved heads, mean-map priors and wrong-frame donors.
    started = time.time()
    log("saved V1 heads, mean-map priors and wrong-frame controls (validation):")
    models = score_validation_models(ctx, scored, ledger_b, donor_of["validation"])
    score_train_pretrained(ctx, scored, ledger_b, donor_of["train"])
    ctx.timings["models_s"] = time.time() - started
    template_anchors(ctx, scored, ledger_b)

    # Items 1-2: the trace, coordinate, translation, mismatch and pairing fixtures.
    started = time.time()
    log("trace and fixtures:")
    trace, shown = trace_frames(ctx, models, template["validation"], ledger_a)
    ctx.timings["trace_s"] = time.time() - started
    fixture_shown = alignment.coordinate_fixtures(ledger_a, fx, ctx.decode)
    val = ctx.split("validation")
    trace_rows = [shown["frames"][f]["row"] for f in shown["frames"]]
    stacks = {f: controls.read_stack(shown["frames"][f]["row"]) for f in shown["frames"]}
    heat = {f: shown["heatmaps"][("pretrained_step0", f)] for f in shown["frames"]}
    translations = alignment.translation_fixtures(ledger_a, fx, ctx.decode, trace_rows, stacks, ctx.inputs.labels,
                                                  heat)
    ctx.timings["translations_s"] = time.time() - started
    val_refs = {f: ctx.references[f] for f in val["frame_id"]}
    mismatches = alignment.mismatch_fixtures(ledger_a, val, template["validation"], val_refs,
                                             _far_references(ctx, val), ctx.decode,
                                             [int(s) for s in fx["reference_shifts_px"]], c["bootstrap"], ctx.k)
    ctx.timings["mismatches_s"] = time.time() - started
    first = trace_rows[0]
    cell = val.set_index(["uuid", "nominal_alpha_mrad", "depth_A"], drop=False)
    far_row = cell.loc[(first["uuid"], first["nominal_alpha_mrad"], 500 if first["depth_A"] <= 260 else 20)]
    pairing = alignment.pairing_fixtures(ledger_a, first, far_row.to_dict(), ctx.inputs.labels[far_row["frame_id"]],
                                         stacks[first["frame_id"]], field_pairs(ctx))
    ctx.timings["fixtures_s"] = time.time() - started

    # Observability of A7 references through the template (which labels a calibrated measurement resolves).
    per_ref = []
    for split in SPLITS:
        rows = controls.observability(scored.tables[(split, "template", "none")], ctx.split(split),
                                      float(c["isolation_factor"]), ctx.k)
        per_ref.append(rows.assign(split=split))
    per_ref = pd.concat(per_ref, ignore_index=True)
    observed = observability_table(per_ref, ctx.k)

    # Figures.
    started = time.time()
    paths = [controls_figure(scored, models, figures, ctx.roots, ctx.k), angle_figure(scored, figures, ctx.roots),
             observability_figure(observed, figures, ctx.roots, ctx.k),
             fixtures_figure(fixture_shown, translations, figures, ctx.roots, len(fx["centers"]))]
    mean_map = np.load(models.set_index("model").loc["pretrained_step0", "mean_map"])
    paths += overlay_figures(ctx, shown, scored, donor_of["validation"], template["validation"], mean_map, figures)
    cases = pick_cases(shown, per_ref[per_ref["split"] == "validation"])
    paths.append(cases_figure(ctx, shown, cases, template["validation"], fx, figures))
    ctx.timings["figures_s"] = time.time() - started

    # Tables.
    margins = content_margins(scored, ["template", *models["model"]])
    derangement_table = pd.DataFrame([{"split": s, "family_id": f, "donor_family_id": d}
                                      for s in SPLITS for f, d in sorted(donors[s].items())])
    alignment_table, anchors = ledger_a.table(), ledger_b.table()
    outputs = {
        "alignment_checks": (stage / "alignment_checks.csv", alignment_table),
        "anchors": (stage / "anchors.csv", anchors),
        "control_metrics": (stage / "control_metrics.csv", pd.DataFrame(scored.metrics)),
        "frame_counts": (stage / "frame_counts.csv", pd.concat(scored.counts, ignore_index=True)),
        "trace": (stage / "trace.csv", trace.assign(**{col: trace[col].map(json.dumps) for col in trace.columns
                                                       if trace[col].map(lambda v: isinstance(v, list)).any()})),
        "translations": (stage / "translations.csv", translations.assign(counts=translations["counts"].map(str),
                                                                         counts_translated=translations[
                                                                             "counts_translated"].map(str))),
        "mismatches": (stage / "mismatches.csv", mismatches),
        "pairing": (stage / "pairing.csv", pairing),
        "observability": (stage / "observability.csv", observed),
        "content_margins": (stage / "content_margins.csv", margins),
        "derangement": (stage / "derangement.csv", derangement_table),
    }
    written = {name: {"path": str(path), "sha256": write_csv(path, table, ctx.roots)}
               for name, (path, table) in outputs.items()}

    # Acceptance rows.
    status_a = alignment_table["status"].value_counts().to_dict()
    status_b = anchors["status"].value_counts().to_dict()
    a_ok, b_ok = status_a.get("FAIL", 0) == 0, status_b.get("FAIL", 0) == 0
    t_val = scored.row("validation", "template", "none")
    p_val = scored.row("validation", "head", "pretrained_step0")
    floor = scored.row("validation", "mean_map", "pretrained_step0")
    ceiling = scored.row("validation", "ideal_target", "none")
    identities = {"config": str(config), "config_sha256": sha256_file(config),
                  **{k: v for k, v in ctx.inputs.identities.items() if isinstance(v, str)},
                  "a7_identity_key": ctx.inputs.identities["a7_cache"]["identity_key"],
                  "pos_weight": ctx.inputs.weight["pos_weight"], "i_g_edges": [float(e) for e in ctx.inputs.edges]}
    rows = [
        CheckRow("V2-01A", "PASS" if a_ok else "FAIL",
                 "coordinate fixtures (asymmetric disks through the template, impulses, beam/edge cuts, pixel "
                 "shuffle), "
                 "translations of 1/5/8/16 px along both axes exactly equivariant, swapped axes and shifted references "
                 "lower template AP, wrong depth and changed field refused, exact oracle F1 = AP = 1, trace of every "
                 "seeded validation panel frame consistent; ideal-target ceiling measured",
                 f"{len(alignment_table)} rows: {status_a.get('PASS', 0)} PASS, {status_a.get('RECORDED', 0)} "
                 "RECORDED, "
                 f"{status_a.get('FAIL', 0)} FAIL; ideal-target ceiling (validation) recall {ceiling['recall']:.4f}, "
                 f"AP {ceiling['ap']:.4f}",
                 identities, [written[k]["path"] for k in ("alignment_checks", "trace", "translations", "mismatches",
                                                           "pairing")] + [str(p) for p in paths[3:]]),
        CheckRow("V2-01B", "PASS" if b_ok else "FAIL",
                 "the template, the saved pretrained/SSL heads and their mean-map priors reproduced on the same 525 "
                 "validation frames: anchors within 0.001 (template AP 0.07534, P@100 0.423, AP 0.172/0.078/0.025 at "
                 "1/2/4 mrad; pretrained AP 0.06541, P@100 0.215; physical P@100 0.209-0.210; prior F1 0.1625, AP "
                 "0.0636) and every V1 metrics.json head and floor value exactly",
                 f"{len(anchors)} rows: {status_b.get('PASS', 0)} PASS, {status_b.get('FAIL', 0)} FAIL; template AP "
                 f"{t_val['ap']:.5f}, P@100 {t_val['p_at_k']:.4f}; pretrained AP {p_val['ap']:.5f}, P@100 "
                 f"{p_val['p_at_k']:.4f}; prior F1 {floor['f1']:.4f}, AP {floor['ap']:.4f}",
                 identities, [written[k]["path"] for k in ("anchors", "control_metrics", "frame_counts",
                                                           "content_margins", "observability", "derangement")]
                 + [str(p) for p in paths[:3]]),
    ]
    outcomes = {
        "template": {split: {key: scored.row(split, "template", "none")[key] for key in ("ap", "p_at_k", "f1")}
                     | {f"ap_{a}mrad": scored.row(split, "template", "none", "nominal_alpha_mrad", str(a))["ap"]
                        for a in (1, 2, 4)} for split in SPLITS},
        "ideal_target_ceiling": {split: {key: scored.row(split, "ideal_target", "none")[key]
                                         for key in ("recall", "precision", "f1", "ap", "p_at_k")} for split in SPLITS},
        "content_margins": margins.to_dict(orient="records"),
        "observability": {split: {f"{a}mrad": float(per_ref.loc[(per_ref["split"] == split)
                                                                & (per_ref["nominal_alpha_mrad"] == a),
                                                                "template_peak"].mean()) for a in (1, 2, 4)}
                          for split in SPLITS},
        "mismatches": mismatches[["perturbation", "ap_correct", "ap_perturbed", "ap_diff_low", "ap_diff_high"]]
        .to_dict(orient="records"),
        "repairs": "none: no alignment, observability or scoring discrepancy was found, so no baseline is re-versioned"
        if a_ok and b_ok else "a check failed: trace probe centering, angle calibration, score transform, reference "
                              "order and NMS before interpreting a neural comparison",
    }
    departures = [
        ("the trace uses the 9 seeded V1 validation panel frames (thin/middle/thick at 1, 2 and 4 mrad), whose saved "
         "pretrained and physical heatmaps exist; every other check covers all 525 validation (and 1,575 training) "
         "frames"),
        ("a reference is 'resolved' by the measurement when the calibrated template has a local maximum within 2 px "
         "(ranked one-to-one matcher); A7's own ring z-score is not used on the template, whose correlation peak at 2 "
         "and 4 mrad is as wide as A7's 3-7 px ring"),
        ("template scores are kept in float64 in the Stage 1 tables and exports: V1 exports cast scores to float32, "
         "which merges distinct template scores into ties and moves AP in the fifth decimal"),
        ("the wrong-frame donor is the next family in a keyed cyclic order (one derangement per split, shared by every "
         "model); within a (family, angle, depth) cell the donor frame has the same effective angle, so its candidates "
         "are already decoded with the receiving frame's geometry"),
        ("a wrong depth or a changed field leaves the lattice in place, so localization metrics barely move; the "
         "pairing checks (label key, target digest, depth index) are the intended discrepancy and are tested directly"),
        ("the family bootstrap of the template mismatches keeps only score levels holding a TP "
         "(LevelAP tp_levels_only): the same AP up to summation order; Stage 0 code paths are unchanged"),
    ]
    next_action = {"command": COMMAND, "node": "login node, CPU",
                   "then": "Stage 2 (probe) is implemented in the next session after V2-01A/B are verified"}
    write_stage(ctx.roots, 1, TITLE, rows, {"outcomes": outcomes, "departures": departures,
                                             "next_action": next_action, "outputs": written,
                                             "figures": [str(p) for p in paths], "timings_s": ctx.timings,
                                             "elapsed_s": round(time.time() - start, 1)})
    log(f"timings (cumulative within a phase, s): { {k: round(v) for k, v in ctx.timings.items()} }")
    log(f"V2-01A {rows[0].status}, V2-01B {rows[1].status} ({time.time() - start:.0f} s)")
    return clean({"checks": {r.id: r.status for r in rows}, "outputs": written, "figures": [str(p) for p in paths],
                  "template_validation": {k: t_val[k] for k in ("ap", "p_at_k")},
                  "elapsed_s": time.time() - start})

