"""Stage 8 review (CPU, read-only): paired scores, visual comparisons and interpretation of the saved pilot.

Called step by step by ``notebooks/stage08_results_review.ipynb`` in ``review_saved_run`` mode, and as a whole by
:func:`run_review`. It opens the saved run ``<runs_dir>/<run_id>/`` read-only (the selection lock, the locked-test
records and Parquet exports, the validation milestones, ``best``, the logs and the post-lock panels), the verified
Stage 6 baseline folder and the verified Stage 7 run records. It writes ``reports/stage_08/`` and, by the project's
convention, ``reports/stage_08.json``. No raw test stack is opened, and nothing is fitted, decoded or thresholded on the
test split: the threshold sensitivity uses validation exports only.

- ``S8-01``: the validation choices, the locked F1@0.5 and ranked AP regenerated from the saved artifacts, with the
  encoder, head, data and target identities, the matched budgets and the schedule endpoints (the Stage 7 readers);
- ``S8-02``: absolute metrics per model from the six Parquet tables, and the seeded test panels, aggregate plots,
  group dots and intervals reconciled with those tables;
- ``S8-03``: the declared contrasts with a paired whole-group bootstrap, the diagnostics and a proportionate
  conclusion.

The bootstrap resamples the held-out formula/leakage groups (``family_id``) with replacement, the same resamples for
every model, contrast, seed and depth cell. On each resample the pooled micro-F1 of every model is recomputed from its
group TP/FP/FN; a contrast's seed mean is the mean of the seeds' paired differences inside that resample.

.. code-block:: python

    r = open_review()
    selection_checks(r); absolute_metrics(r); paired_contrasts(r); diagnostics(r)
    render_figures(r); reconcile(r); conclusion(r)
    rows = write_report(r)
"""

import json
import re
import shutil
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

from dinoexplora_pilot import stage06, stage07
from dinoexplora_pilot.audit import sha256_file
from dinoexplora_pilot.backbone import build_backbone
from dinoexplora_pilot.config import DEFAULT_CONFIG, PROJECT_ROOT, load_config
from dinoexplora_pilot.detection import FrameScore, metrics_from_tables, micro, read_exports
from dinoexplora_pilot.pilot import (
    REFERENCE,
    REFERENCE_LABEL,
    STEP0,
    TEST,
    RestoreError,
    Settings,
    _clean,
    _read_json,
    export_dir,
    load_head,
    locked_root,
    model_key,
    run_paths,
    run_root,
)
from dinoexplora_pilot.pilot import settings as pilot_settings
from dinoexplora_pilot.probe import tensor_sha256
from dinoexplora_pilot.probe_targets import fingerprint
from dinoexplora_pilot.reporting import CheckRow, replace_atomically, write_stage_report
from dinoexplora_pilot.ssl import SCHEDULES, build_schedules
from dinoexplora_pilot.stage04 import BLUE, VERMILLION, _canvas, _save, save_table
from dinoexplora_pilot.stage06 import safe_id
from dinoexplora_pilot.stage07 import ARM_COLORS, IDENTITY_COLUMNS, SEED_LINES, _failed, _passed, _row, _status
from dinoexplora_pilot.views import stream_rng

STAGE, TITLE = 8, "Paired scores, visual comparisons and interpretation"
REPORTS = PROJECT_ROOT / "reports"
MODE = "review_saved_run"
VALIDATION = "validation"
GROUP = "family_id"   # the held-out formula/leakage group: the bootstrap's resampling unit
BOOTSTRAP_KEY = "stage08-group-bootstrap"
SOURCES = ("stage08.py", "stage07.py", "stage06.py", "pilot.py", "detection.py")
CONTRAST_COLORS = (BLUE, VERMILLION, "0.45")   # in declared order: the two primary contrasts, then the context
LABEL_CLOCK = re.compile(r"epoch (\d+) · update (\d+)$")
DEPARTURES = (
    ("The resampling unit is family_id: each of the 14 held-out leakage families is one formula and one specimen "
     "(75 frames). The 2,000 draws (seed 0, detector.bootstrap) come from the keyed stream stream_rng('evaluation', "
     "0, 0, 'stage08-group-bootstrap')"),
    ("Each contrast's seed-mean point estimate is the mean of the seeds' pooled F1 differences; its interval is the "
     "2.5/97.5 percentile interval of the seed-mean difference over the shared resamples"),
    ("ΔAP is reported as a point estimate per seed, per seed mean and per group, without a bootstrap interval (the "
     "declared uncertainty design covers pooled F1)"),
    ("Threshold sensitivity uses the five locked models' validation exports only: the Stage 6 primary-matcher sweep on "
     "FrameScores rebuilt from the Parquet tables, and the ranked matcher's operating point at the same score cut "
     "(a prefix of its greedy matches). The test split is not re-thresholded"),
    ("The seeded test panels are the post-lock PNGs written by locked_test, copied and reconciled numerically against "
     "the Parquet tables; redrawing them would need the raw test stacks"),
    ("The pretrained head's train/validation sanity figures are re-rendered with the Stage 6 figure functions from the "
     "verified Stage 6 exports and fit history; the learning-and-selection figure with the Stage 7 function"),
    ("reports/stage_08.json sits beside reports/stage_08/, as for every stage; nothing else is written outside it"),
)


# ---------------------------------------------------------------------------------------------------------------------
# Contrasts and the paired whole-group bootstrap
# ---------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Contrast:
    """One declared paired difference ``a − b`` of clean-test micro-F1@0.5.

    .. code-block:: python

        c = Contrast("physical_fixed - pretrained", "primary", "physical_fixed", "pretrained")
        c.models(0)   # ('physical_fixed_seed0', 'pretrained')
    """

    name: str
    kind: str
    a: str
    b: str

    def models(self, seed: int) -> tuple[str, str]:
        """The locked model keys of ``a`` and ``b`` at one SSL seed (``pretrained`` has no seed).

        .. code-block:: python

            Contrast("physical_fixed - poisson_only", "primary", "physical_fixed", "poisson_only").models(1)
        """
        return tuple(REFERENCE if arm == REFERENCE else model_key(arm, seed) for arm in (self.a, self.b))


def contrast_pairs(declared: Mapping[str, Any], arms: Sequence[str]) -> list[Contrast]:
    """The run plan's primary and context contrasts, in declared order.

    Raises
    ------
    ValueError
        If a contrast is not ``"<arm> - <arm>"`` over the reference and the adapted arms.

    .. code-block:: python

        contrast_pairs(plan["contrasts"], ("poisson_only", "physical_fixed"))
    """
    known = {REFERENCE, *arms}
    pairs = []
    for kind in ("primary", "context"):
        for name in declared.get(kind, []):
            a, separator, b = name.partition(" - ")
            if not separator or a == b or {a, b} - known:
                raise ValueError(f"contrast {name!r}: expected '<arm> - <arm>' with arms in {sorted(known)}")
            pairs.append(Contrast(name, kind, a, b))
    return pairs


def paired_deltas(values: Mapping[str, Any], contrast: Contrast, seeds: Sequence[int]) -> dict[str, Any]:
    """``a − b`` per SSL seed (keys ``'0'``, ``'1'``, …) and their mean over seeds (key ``'mean'``).

    ``values`` maps model keys to floats or to arrays over the same resamples, groups or cells.

    .. code-block:: python

        paired_deltas({"pretrained": 0.16, "physical_fixed_seed0": 0.17, "physical_fixed_seed1": 0.18}, c, [0, 1])
    """
    out = {str(k): values[contrast.models(k)[0]] - values[contrast.models(k)[1]] for k in seeds}
    out["mean"] = sum(out[str(k)] for k in seeds) / len(seeds)
    return out


def pooled_f1(counts: np.ndarray) -> np.ndarray:
    """Micro F1 ``2TP / (2TP + FP + FN)`` of pooled counts on the last axis (TP, FP, FN); NaN where undefined.

    .. code-block:: python

        pooled_f1(np.array([1.0, 2.0, 1.0]))   # 0.4
    """
    tp, fp, fn = counts[..., 0], counts[..., 1], counts[..., 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        return 2 * tp / (2 * tp + fp + fn)


def _ratios(counts: np.ndarray) -> dict[str, np.ndarray]:
    tp, fp, fn = counts[..., 0], counts[..., 1], counts[..., 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        return {"precision": tp / (tp + fp), "recall": tp / (tp + fn), "f1": 2 * tp / (2 * tp + fp + fn)}


def bootstrap_weights(n_groups: int, draws: int, seed: int) -> np.ndarray:
    """Multiplicity of each group in each whole-group resample with replacement; every row sums to ``n_groups``.

    .. code-block:: python

        w = bootstrap_weights(14, 2000, 0)   # (2000, 14)
    """
    rng = stream_rng("evaluation", seed, 0, BOOTSTRAP_KEY)
    picks = rng.integers(0, n_groups, size=(draws, n_groups))
    return (picks[:, :, None] == np.arange(n_groups)).sum(axis=1).astype(np.float64)


def resolution(low: float, high: float) -> str:
    """Whether a 95% interval excludes zero: ``positive``, ``negative`` or ``spans 0``.

    .. code-block:: python

        resolution(0.001, 0.003)   # 'positive'
    """
    return "positive" if low > 0 else "negative" if high < 0 else "spans 0"


def group_counts(frames: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Per model and held-out group: frames, references and pooled TP/FP/FN from the exported frame tables.

    .. code-block:: python

        group_counts({key: tables["frames"] for key, tables in r.test.items()})
    """
    tables = []
    for key, f in frames.items():
        g = f.groupby(GROUP, sort=True).agg(formula=("pretty_formula", "first"), formulas=("pretty_formula", "nunique"),
                                            frames=("frame_id", "size"), references=("n_references", "sum"),
                                            tp=("tp", "sum"), fp=("fp", "sum"), fn=("fn", "sum"))
        tables.append(g.reset_index().assign(model=key))
    table = pd.concat(tables, ignore_index=True)
    return table[["model", GROUP, "formula", "formulas", "frames", "references", "tp", "fp", "fn"]]


def contrast_table(counts: pd.DataFrame, contrasts: Sequence[Contrast], seeds: Sequence[int], weights: np.ndarray,
                   ap: Mapping[str, float] | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Paired contrasts with whole-group bootstrap intervals, and each group's paired difference.

    Parameters
    ----------
    counts : pd.DataFrame
        :func:`group_counts` of every model in the contrasts.
    contrasts : Sequence[Contrast]
        The declared contrasts.
    seeds : Sequence[int]
        SSL seeds; every seed uses the same resamples.
    weights : np.ndarray
        ``(draws, groups)`` from :func:`bootstrap_weights`, groups in sorted order.
    ap : Mapping[str, float] or None
        Ranked AP per model, for the ΔAP point estimates.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        One row per contrast and seed (``'0'``, ``'1'``, ``'mean'``): group count, draws, point ΔF1, 95% interval,
        share of resamples above zero, resolution, ΔAP and seed agreement; and one row per contrast, seed and group.

    .. code-block:: python

        table, effects = contrast_table(counts, contrasts, (0, 1), bootstrap_weights(14, 2000, 0))
    """
    groups = sorted(counts[GROUP].unique())
    arrays = {k: g.set_index(GROUP).loc[groups, ["tp", "fp", "fn"]].to_numpy(np.float64)
              for k, g in counts.groupby("model", sort=False)}
    formula = counts.drop_duplicates(GROUP).set_index(GROUP)["formula"]
    # Each resample pools the same groups for every model; the paired difference is taken inside the resample.
    boot = {k: pooled_f1(weights @ a) for k, a in arrays.items()}
    point = {k: float(pooled_f1(a.sum(0))) for k, a in arrays.items()}
    per_group = {k: pooled_f1(a) for k, a in arrays.items()}
    rows, dots = [], []
    for c in contrasts:
        d_boot, d_point, d_group = (paired_deltas(v, c, seeds) for v in (boot, point, per_group))
        d_ap = paired_deltas(ap, c, seeds) if ap is not None else {}
        signs = {np.sign(d_point[str(k)]) for k in seeds}
        agree = len(signs) == 1 and 0 not in signs
        for seed in [*map(str, seeds), "mean"]:
            low, high = (float(v) for v in np.nanpercentile(d_boot[seed], [2.5, 97.5]))
            models = [c.models(k) for k in (seeds if seed == "mean" else [int(seed)])]
            rows.append({"contrast": c.name, "kind": c.kind, "seed": seed,
                         "model_a": ", ".join(dict.fromkeys(m[0] for m in models)),
                         "model_b": ", ".join(dict.fromkeys(m[1] for m in models)), "groups": len(groups),
                         "draws": len(weights), "delta_f1": float(d_point[seed]), "low": low, "high": high,
                         "share_positive": float(np.mean(d_boot[seed] > 0)), "resolution": resolution(low, high),
                         "delta_ap": float(d_ap[seed]) if d_ap else None, "seeds_agree_in_sign": agree})
            dots += [{"contrast": c.name, "kind": c.kind, "seed": seed, GROUP: g, "formula": formula[g],
                      "delta_f1": float(v)} for g, v in zip(groups, d_group[seed], strict=True)]
    return pd.DataFrame(rows), pd.DataFrame(dots)


def depth_table(frames: Mapping[str, pd.DataFrame], contrasts: Sequence[Contrast], seeds: Sequence[int],
                weights: np.ndarray) -> pd.DataFrame:
    """Micro P/R/F1@0.5 per model, nominal α and depth, and each contrast's ΔF1 per cell, with whole-group bands.

    Every model and contrast uses the same resamples (``weights``, groups in sorted order).

    .. code-block:: python

        curves = depth_table(frames, contrasts, (0, 1), weights)
    """
    first = next(iter(frames.values()))
    groups = sorted(first[GROUP].unique())
    cells = sorted({(int(a), int(d)) for a, d in zip(first["nominal_alpha_mrad"], first["depth_A"], strict=True)})
    g_index, c_index = {g: i for i, g in enumerate(groups)}, {c: i for i, c in enumerate(cells)}
    counts, n_frames, point, boot = {}, {}, {}, {}
    for key, f in frames.items():
        gi = f[GROUP].map(g_index).to_numpy()
        ci = np.array([c_index[(int(a), int(d))] for a, d in zip(f["nominal_alpha_mrad"], f["depth_A"], strict=True)])
        c, n = np.zeros((len(groups), len(cells), 3)), np.zeros(len(cells))
        np.add.at(c, (gi, ci), f[["tp", "fp", "fn"]].to_numpy(np.float64))
        np.add.at(n, ci, 1)
        counts[key], n_frames[key] = c.sum(0), n
        point[key], boot[key] = _ratios(c.sum(0)), _ratios(np.einsum("bg,gck->bck", weights, c))
    rows: list[dict[str, Any]] = []
    for key in frames:
        for (alpha, depth), i in c_index.items():
            row = {"kind": "model", "model": key, "nominal_alpha_mrad": alpha, "depth_A": depth,
                   "frames": int(n_frames[key][i]), "groups": len(groups), "draws": len(weights),
                   **dict(zip(("tp", "fp", "fn"), counts[key][i].astype(int).tolist(), strict=True))}
            for name in ("precision", "recall", "f1"):
                low, high = np.nanpercentile(boot[key][name][:, i], [2.5, 97.5])
                row |= {name: float(point[key][name][i]), f"{name}_low": float(low), f"{name}_high": float(high)}
            rows.append(row)
    for c in contrasts:
        d_point = paired_deltas({k: v["f1"] for k, v in point.items()}, c, seeds)
        d_boot = paired_deltas({k: v["f1"] for k, v in boot.items()}, c, seeds)
        for seed in [*map(str, seeds), "mean"]:
            for (alpha, depth), i in c_index.items():
                low, high = np.nanpercentile(d_boot[seed][:, i], [2.5, 97.5])
                rows.append({"kind": "contrast", "contrast": c.name, "seed": seed, "nominal_alpha_mrad": alpha,
                             "depth_A": depth, "groups": len(groups), "draws": len(weights),
                             "delta_f1": float(d_point[seed][i]), "delta_f1_low": float(low),
                             "delta_f1_high": float(high)})
    return pd.DataFrame(rows)


def group_metrics(tables: Mapping[str, Mapping[str, pd.DataFrame]], n_bins: int) -> pd.DataFrame:
    """Every metric of each model on each held-out group, recomputed from the six tables (Stage 6 scoring code).

    .. code-block:: python

        group_metrics(r.test, 4)
    """
    rows = []
    for key, t in tables.items():
        for g, ids in t["frames"].groupby(GROUP, sort=True)["frame_id"]:
            m = metrics_from_tables(t, list(ids), n_bins=n_bins)
            rows.append({"model": key, GROUP: g, **{k: m[k] for k in ("frames", "references", "predictions", "tp",
                                                                     "fp", "fn", "precision", "recall", "f1", "ap")}})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# Saved tables as Stage 6 objects
# ---------------------------------------------------------------------------------------------------------------------


def frame_scores(tables: Mapping[str, pd.DataFrame]) -> list[FrameScore]:
    """The exported frames as Stage 6 :class:`FrameScore` objects (candidates in rank order, references in A7 order,
    both matchers' results), so that the Stage 6 per-frame functions run on saved tables.

    .. code-block:: python

        scores = frame_scores(read_exports(directory))
    """
    def grouped(name: str, order: str) -> tuple[pd.DataFrame, dict[Any, np.ndarray]]:
        table = tables[name].sort_values(["frame_id", order], kind="stable").reset_index(drop=True)
        return table, table.groupby("frame_id", observed=True, sort=False).indices

    cands, at_c = grouped("candidates", "rank")
    refs, at_r = grouped("references", "ref_index")
    matches, at_m = grouped("matches", "rank")
    events, at_e = grouped("ap_events", "rank")
    found = cands[["row", "col", "score"]].to_numpy(np.float64)
    references = refs[["row", "col", "z", "I_G", "intensity_bin"]]
    m_rank, m_ref, m_dist = (matches[c].to_numpy() for c in ("rank", "ref_index", "distance"))
    e_ref, e_dist = events["ref_index"].to_numpy(), events["distance"].to_numpy()
    none = np.empty(0, np.int64)
    scores = []
    for f in tables["frames"].itertuples(index=False):
        c, r, m, e = (at.get(f.frame_id, none) for at in (at_c, at_r, at_m, at_e))
        scores.append(FrameScore(f.frame_id, found[c], references.iloc[r].reset_index(drop=True), int(f.n_predictions),
                                 (m_rank[m].astype(np.int64), m_ref[m].astype(np.int64), m_dist[m]),
                                 (e_ref[e].astype(np.int64), e_dist[e]), float(f.heatmap_loss_sum),
                                 int(f.eligible_pixels)))
    return scores


def validation_sweep(tables: Mapping[str, pd.DataFrame], key: str, p: stage06.Settings) -> pd.DataFrame:
    """Validation operating points of one model at each sweep threshold: the primary matcher (Stage 6 sweep) and the
    ranked matcher at the same score cut.

    The ranked matcher visits candidates in descending score, so its matches at a cut are a prefix of the exported
    AP events.

    .. code-block:: python

        validation_sweep(r.validation["pretrained"], "pretrained", r.p)
    """
    evaluation = stage06.Evaluation(VALIDATION, frame_scores(tables), dict(tables), pd.DataFrame(), {}, {}, {}, {})
    sweep = stage06.threshold_sweep(evaluation, p)
    scores = tables["ap_events"]["score"].to_numpy(np.float64)
    hit = tables["ap_events"]["tp"].to_numpy(bool)
    n_refs = len(tables["references"])
    ranked = []
    for threshold in sweep["threshold"]:
        keep = scores >= threshold
        tp = int(hit[keep].sum())
        m = micro(tp, int(keep.sum()) - tp, n_refs - tp)
        ranked.append({f"ranked_{k}": m[k] for k in ("tp", "fp", "fn", "precision", "recall", "f1")})
    return pd.concat([sweep.assign(model=key), pd.DataFrame(ranked)], axis=1)


def sweep_contrasts(sweep: pd.DataFrame, contrasts: Sequence[Contrast], seeds: Sequence[int]) -> pd.DataFrame:
    """Each contrast's validation ΔF1 per threshold, for the primary and the ranked matcher.

    .. code-block:: python

        sweep_contrasts(sweep, r.contrasts, r.s.seeds)
    """
    rows = []
    for threshold, g in sweep.groupby("threshold", sort=True):
        f1, ranked = g.set_index("model")["f1"], g.set_index("model")["ranked_f1"]
        for c in contrasts:
            d, dr = paired_deltas(f1, c, seeds), paired_deltas(ranked, c, seeds)
            rows += [{"contrast": c.name, "kind": c.kind, "seed": k, "threshold": float(threshold),
                      "delta_f1": float(d[k]), "delta_ranked_f1": float(dr[k])} for k in d]
    return pd.DataFrame(rows)


def stage6_evaluations(baseline_dir: Path, n_bins: int) -> dict[str, stage06.Evaluation]:
    """The verified Stage 6 pretrained train and validation exports as Stage 6 evaluations (tables and metrics).

    .. code-block:: python

        evaluations = stage6_evaluations(r.s.baseline_dir, 4)
    """
    out = {}
    for split in stage06.SPLITS:
        tables = read_exports(stage06.export_dir(baseline_dir, split))
        metrics = metrics_from_tables(tables, n_bins=n_bins)
        out[split] = stage06.Evaluation(split, [], tables, pd.DataFrame(), metrics, metrics, {}, {})
    return out


def row_counts(tables: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """Per-frame TP, predictions and references counted from the row-level tables (matches, primary candidates,
    references), independently of the frame table's counts.

    .. code-block:: python

        row_counts(r.test["pretrained"])
    """
    ids = list(tables["frames"]["frame_id"])

    def count(series: pd.Series) -> np.ndarray:
        counts = series.value_counts()
        counts.index = counts.index.astype(str)
        return counts.reindex(ids, fill_value=0).to_numpy(np.int64)

    cands = tables["candidates"]
    tp, predictions = count(tables["matches"]["frame_id"]), count(cands.loc[cands["primary"], "frame_id"])
    references = count(tables["references"]["frame_id"])
    return pd.DataFrame({"frame_id": ids, "tp": tp, "fp": predictions - tp, "fn": references - tp,
                         "n_predictions": predictions, "n_references": references})


# ---------------------------------------------------------------------------------------------------------------------
# The review state
# ---------------------------------------------------------------------------------------------------------------------


@dataclass
class Review:
    """The saved run opened read-only, and the tables and figures of this review.

    .. code-block:: python

        r = open_review()
        r.models[0]["key"], r.tables.keys()
    """

    cfg: Mapping[str, Any]
    s: Settings
    p: stage06.Settings
    reports: Path
    out: Path
    stage7_verified: Path
    stored: dict[str, Any]
    lock: dict[str, Any]
    baseline: dict[str, Any]
    protocol_sha256: str
    models: list[dict[str, Any]]
    records: dict[str, dict[str, Any]]
    opened: dict[str, Any]
    test_frames: pd.DataFrame
    contrasts: list[Contrast]
    edges: np.ndarray
    before: pd.DataFrame
    started: float
    log: Callable[[str], None] = print
    tables: dict[str, pd.DataFrame] = field(default_factory=dict)
    figures: list[Path] = field(default_factory=list)
    test: dict[str, dict[str, pd.DataFrame]] = field(default_factory=dict)
    validation: dict[str, dict[str, pd.DataFrame]] = field(default_factory=dict)
    cache: dict[str, Any] = field(default_factory=dict)
    lines: list[str] = field(default_factory=list)

    @property
    def plan(self) -> dict[str, Any]:
        """The run plan (``run_plan.json`` ``plan``)."""
        return self.stored["plan"]

    @property
    def n_bins(self) -> int:
        """Number of training-defined I_G bins."""
        return len(self.edges) + 1


def run_snapshot(root: Path) -> pd.DataFrame:
    """Every file of the run directory with its size and modification time (the review must change none).

    .. code-block:: python

        before = run_snapshot(run_root(s))
    """
    files = sorted(p for p in root.rglob("*") if p.is_file())
    stats = [p.stat() for p in files]
    return pd.DataFrame({"path": [str(p.relative_to(root)) for p in files], "bytes": [st.st_size for st in stats],
                         "mtime_ns": [st.st_mtime_ns for st in stats]})


def open_review(config: Path | str = DEFAULT_CONFIG, reports: Path | str = REPORTS, mode: str = MODE,
                run_id: str | None = None, bootstrap: Mapping[str, int] | None = None,
                log: Callable[[str], None] = print) -> Review:
    """Open the saved run read-only and start a fresh ``reports/stage_08/``.

    Raises
    ------
    ValueError
        If ``mode`` is not ``review_saved_run``, or ``bootstrap`` differs from ``detector.bootstrap``.
    FileNotFoundError
        If the run has no selection lock or no completed locked test.

    .. code-block:: python

        r = open_review("configs/pilot.yaml", "reports", "review_saved_run", "pilot-v1", {"draws": 2000, "seed": 0})
    """
    if mode != MODE:
        raise ValueError(f"mode {mode!r}: Stage 8 runs only as {MODE!r} (CPU, read-only review of the saved run)")
    started = time.time()
    cfg = load_config(config)
    s, p = pilot_settings(cfg, run_id), stage06.settings(cfg)
    if bootstrap is not None and (int(bootstrap["draws"]), int(bootstrap["seed"])) != (p.bootstrap_draws,
                                                                                       p.bootstrap_seed):
        raise ValueError(f"bootstrap {dict(bootstrap)} differs from detector.bootstrap "
                         f"{{'draws': {p.bootstrap_draws}, 'seed': {p.bootstrap_seed}}} declared with the run plan")
    root = run_root(s)
    lock, records = stage07.read_lock(s), stage07.locked_records(s)
    if lock is None or not (locked_root(s) / "test_inputs.json").exists() or not records:
        raise FileNotFoundError(f"{root}: Stage 8 reviews a completed locked_test (selection lock, opened test, "
                                "scored models)")
    reports = Path(reports)
    out = reports / "stage_08"
    out.mkdir(parents=True, exist_ok=True)
    # Every report file is rewritten by this review: nothing from an earlier call can pass as its evidence.
    for path in [*out.glob("*.csv"), out / "conclusion.md"]:
        path.unlink(missing_ok=True)
    for name in ("figures", "run"):
        shutil.rmtree(out / name, ignore_errors=True)
    before = run_snapshot(root)
    stored = _read_json(root / "run_plan.json")
    protocol = _read_json(root / "probe_protocol.json")
    stage07.copy_run_records(s, out / "run")
    r = Review(cfg=cfg, s=s, p=p, reports=reports, out=out, stage7_verified=Path(cfg["review"]["stage7_verified"]),
               stored=stored, lock=lock, baseline=_read_json(root / "baseline" / "baseline.json"),
               protocol_sha256=protocol["protocol_sha256"], models=list(lock["content"]["models"]), records=records,
               opened=_read_json(locked_root(s) / "test_inputs.json"),
               test_frames=pd.read_parquet(locked_root(s) / "test_frames.parquet"),
               contrasts=contrast_pairs(stored["plan"]["contrasts"], s.arms),
               edges=np.asarray(protocol["protocol"]["intensity_bins"]["edges_I_G"], np.float64), before=before,
               started=started, log=log)
    log(f"run {s.run_id} ({root}, {len(before)} files, opened read-only): plan {stored['plan_sha256'][:12]}, lock "
        f"{lock['lock_sha256'][:12]} ({lock['locked_utc']}), {len(r.models)} locked models: "
        + ", ".join(f"{m['key']} {m['milestone']}" for m in r.models))
    log("contrasts: " + "; ".join(f"{c.name} ({c.kind})" for c in r.contrasts)
        + f"; bootstrap {p.bootstrap_draws} whole-group draws, seed {p.bootstrap_seed}")
    return r


# ---------------------------------------------------------------------------------------------------------------------
# S8-01: identities, budgets, schedule endpoints and the selection
# ---------------------------------------------------------------------------------------------------------------------


def original_encoder_sha256(cfg: Mapping[str, Any]) -> str:
    """State SHA-256 of the original ViT-S/16 rebuilt on the CPU from the pinned checkpoint.

    .. code-block:: python

        original_encoder_sha256(cfg)   # '8c03a861…'
    """
    encoder, _ = build_backbone(cfg["backbone"], "cpu")
    return tensor_sha256(encoder)


def schedule_endpoints(cfg: Mapping[str, Any], s: Settings, plan: Mapping[str, Any], log: pd.DataFrame,
                       metrics: pd.DataFrame) -> pd.DataFrame:
    """Per run: the logged SSL clock from update 0 to the last update, the evaluated milestone updates, and each
    schedule's first and last logged value against the schedules rebuilt from the configuration.

    .. code-block:: python

        schedule_endpoints(cfg, s, plan, stage07.ssl_log(s), stage07.milestone_metrics(s, baseline))
    """
    clock = plan["horizon"]
    total = int(clock["total_updates"])
    schedules = build_schedules(cfg["model"], total, s.batch)
    planned = [int(m["update"]) for m in clock["milestones"]]
    rows = []
    for seed in s.seeds:
        for arm in s.arms:
            g = log[(log["arm"] == arm) & (log["seed"] == seed)].sort_values("step")
            evaluated = sorted(int(u) for u in metrics.loc[(metrics["arm"] == arm) & (metrics["seed"] == seed),
                                                           "update"])
            ends = [int(g["step"].iloc[0]), int(g["step"].iloc[-1])] if len(g) else []
            row = {"arm": arm, "seed": seed, "expected_updates": f"0..{total - 1}",
                   "logged_updates": "..".join(map(str, ends)), "expected_milestone_updates": str(planned),
                   "evaluated_milestone_updates": str(evaluated)}
            ok = ends == [0, total - 1] and evaluated == planned
            for k in SCHEDULES:
                want = [float(schedules[k][0]), float(schedules[k][total - 1])]
                found = [float(g[k].iloc[0]), float(g[k].iloc[-1])] if len(g) else [np.nan, np.nan]
                row |= {f"{k}_expected": f"{want[0]:.6g} -> {want[1]:.6g}", f"{k}_first": found[0],
                        f"{k}_last": found[1]}
                ok = ok and bool(np.allclose(found, want, rtol=1e-12, atol=0))
            rows.append({**row, "passed": bool(ok)})
    return pd.DataFrame(rows)


def identity_checks(r: Review) -> pd.DataFrame:
    """The run's records against the verified Stage 7 copies, the reference encoder and head, the validation and test
    frame identities, and the declared design (clean regime only, ``physical_pool8`` not run).

    .. code-block:: python

        identity_checks(r)
    """
    s, rows = r.s, []
    root = run_root(s)
    copied_dir, verified_dir = r.out / "run", r.stage7_verified / "run"
    copied = sorted(str(p.relative_to(copied_dir)) for p in copied_dir.rglob("*") if p.is_file())
    verified = sorted(str(p.relative_to(verified_dir)) for p in verified_dir.rglob("*") if p.is_file())
    equal = [p for p in copied if p in verified and sha256_file(copied_dir / p) == sha256_file(verified_dir / p)]
    _row(rows, "run", "run records (plan, protocol, baseline, latest, best, ranking, jobs, lock, test records) = the "
         "verified Stage 7 copies (SHA-256)", f"{len(verified)} files equal", f"{len(equal)} of {len(copied)} equal",
         copied == verified and len(equal) == len(verified))
    _row(rows, "run", "probe protocol = the verified Stage 6 protocol", s.baseline_protocol_sha256[:16],
         r.protocol_sha256[:16])
    # The reference row of every comparison is the original encoder with the verified Stage 6 head.
    ref = next(m for m in r.models if m["key"] == REFERENCE)
    stage6 = _read_json(s.baseline_dir / "stage_06.json")["baseline"]
    original = r.cache["original_sha256"]
    found = [ref["encoder_state_sha256"], r.baseline["encoder_state_sha256"], stage6["encoder_state_sha256"],
             r.records[REFERENCE]["encoder_state_sha256"]]
    _row(rows, REFERENCE, "original ViT-S/16 rebuilt on the CPU = locked reference encoder = baseline.json = Stage 6 "
         "record = scored test record (state SHA-256)", original[:16], " / ".join(v[:16] for v in found),
         all(v == original for v in found) and ref["encoder_file"] is None)
    try:
        load_head(root / "baseline" / "head.pt", ref["head_sha256"], r.protocol_sha256)
        loads = True
    except RestoreError:
        loads = False
    heads = [ref["head_sha256"], stage6["heads"]["pretrained_fit"], r.records[REFERENCE]["head_sha256"]]
    _row(rows, REFERENCE, "reference head = verified Stage 6 head = test record; baseline/head.pt reloads to it "
         "under the run protocol and equals the locked file", s.baseline_head_sha256[:16],
         " / ".join(v[:16] for v in heads) + f"; reloads {loads}",
         all(v == s.baseline_head_sha256 for v in heads) and loads
         and sha256_file(root / "baseline" / "head.pt") == ref["head_file_sha256"])
    validation = _clean(metrics_from_tables(read_exports(export_dir(s, VALIDATION, REFERENCE, None, STEP0)),
                                            n_bins=r.n_bins))
    same = [json.dumps(validation, sort_keys=True) == json.dumps(_clean(m), sort_keys=True)
            for m in (r.baseline["metrics"], stage6["splits"][VALIDATION]["metrics"])]
    _row(rows, REFERENCE, "reference validation metrics recomputed from the Parquet = baseline.json = Stage 6 record; "
         "F1@0.5 and AP = the lock", f"F1 {ref['validation']['f1']:.6f}, AP {ref['validation']['ap']:.6f}",
         f"F1 {validation['f1']:.6f}, AP {validation['ap']:.6f}; equal {same}",
         all(same) and (validation["f1"], validation["ap"]) == (ref["validation"]["f1"], ref["validation"]["ap"]))
    # Every validation evaluation saw the same frames, views and targets as the verified Stage 6 validation export.
    stage6_frames = pd.read_parquet(stage06.export_dir(s.baseline_dir, VALIDATION) / "frames.parquet")
    expected = fingerprint(stage6_frames[IDENTITY_COLUMNS].astype(str).values.tolist())
    evaluations = [(REFERENCE, None, STEP0)] + [(arm, seed, m["name"]) for seed in s.seeds for arm in s.arms
                                                for m in r.plan["horizon"]["milestones"]]
    identities = [fingerprint(pd.read_parquet(export_dir(s, VALIDATION, *e) / "frames.parquet")[IDENTITY_COLUMNS]
                              .astype(str).values.tolist()) for e in evaluations]
    _row(rows, "validation inputs", "every validation evaluation's frame identities (ID, view, target, plane, label) = "
         "the verified Stage 6 validation export", f"{len(evaluations)} x {expected[:16]}",
         f"{sum(i == expected for i in identities)} of {len(identities)} equal", all(i == expected for i in identities))
    # The held-out groups: one formula and one specimen per family, every family at every α and depth.
    tf = r.test_frames
    cell = ["nominal_alpha_mrad", "depth_A"]
    n_cells = len(tf[cell].drop_duplicates())
    groups = tf.groupby(GROUP).agg(frames=("frame_id", "size"), formulas=("pretty_formula", "nunique"),
                                   specimens=("uuid", "nunique"))
    groups["cells"] = tf.drop_duplicates([GROUP, *cell]).groupby(GROUP).size()
    _row(rows, "test groups", "held-out groups: the test_inputs families, each one formula and one specimen with one "
         "frame per α x depth cell; formulas distinct across groups",
         f"{r.opened['families']} groups x {n_cells} frames = {n_cells} cells, 1 formula, 1 specimen",
         f"{len(groups)} groups x {sorted(set(groups['frames']))} frames = {sorted(set(groups['cells']))} cells, "
         f"formulas {sorted(set(groups['formulas']))}, specimens {sorted(set(groups['specimens']))}",
         len(groups) == r.opened["families"] and set(groups["frames"]) == set(groups["cells"]) == {n_cells}
         and set(groups["formulas"]) == {1} and set(groups["specimens"]) == {1}
         and tf["pretty_formula"].nunique() == len(groups) and len(tf) == r.opened["frames"])
    # The declared design: the clean regime only, and the optional arm not run.
    partitions = [p.relative_to(root / "exports") for p in (root / "exports").rglob("regime=*") if p.is_dir()]
    arms = sorted({part.split("=", 1)[1] for p in partitions for part in p.parts if part.startswith("arm=")})
    regimes = sorted({p.name.split("=", 1)[1] for p in partitions})
    declared = r.lock["content"]["arms"]
    _row(rows, "design", "exported arms and regimes = the declared design: clean regime only; optional arms not run",
         f"arms {sorted([declared['reference'], *declared['adapted']])}, regimes {r.plan['locked_test']['regimes']}, "
         f"not run {declared['optional_not_run']}", f"arms {arms}, regimes {regimes}",
         arms == sorted([declared["reference"], *declared["adapted"]])
         and regimes == sorted(r.plan["locked_test"]["regimes"]) and not set(declared["optional_not_run"]) & set(arms))
    return pd.DataFrame(rows)


def selection_checks(r: Review) -> pd.DataFrame:
    """``S8-01`` evidence: the validation choices, the locked test checks, budgets, clocks and identities.

    Reuses the Stage 7 readers (``winner_checks`` reloads each winner's encoder and head on the CPU, and
    ``locked_checks`` recomputes F1@0.5 and AP from each model's Parquet tables) and adds the identity checks.

    .. code-block:: python

        summary = selection_checks(r)
    """
    s, cfg, plan = r.s, r.cfg, r.plan
    stage6_fit = pd.read_csv(s.baseline_dir / "head_fit.csv")
    frozen = _read_json(Path(cfg["stage1"]["frozen"]) / "plan.json")["clock"]
    r.cache["original_sha256"] = original_encoder_sha256(cfg)
    r.cache["milestone_metrics"] = metrics = stage07.milestone_metrics(s, r.baseline)
    r.cache["ssl_log"] = log = stage07.ssl_log(s)
    r.cache["stage6_fit"] = stage6_fit
    tables = {"identity_checks": identity_checks(r),
              "validation_choices": stage07.winner_checks(cfg, s, plan, r.baseline),
              "test_checks": stage07.locked_checks(cfg, s, plan, r.stored["plan_sha256"], r.protocol_sha256, r.lock,
                                                   r.records, stage07.locked_panel_counts(s)),
              "fit_checks": stage07.fit_checks(s, plan, stage6_fit, r.protocol_sha256, r.baseline),
              "matched_inputs": stage07.matched_inputs(s, plan),
              "clock_checks": stage07.clock_checks(cfg, s, r.stored, frozen),
              "schedule_endpoints": schedule_endpoints(cfg, s, plan, log, metrics)}
    r.tables.update(tables)
    summary = pd.DataFrame([{"table": n, "rows": len(t), "passed": int(t["passed"].sum())} for n, t in tables.items()])
    r.log("S8-01: " + "; ".join(f"{x.table} {x.passed}/{x.rows}" for x in summary.itertuples()))
    return summary


# ---------------------------------------------------------------------------------------------------------------------
# S8-02: absolute metrics per model
# ---------------------------------------------------------------------------------------------------------------------


def absolute_metrics(r: Review) -> pd.DataFrame:
    """Read each locked model's six test and validation tables; recompute every metric (Stage 6 scoring code).

    Writes ``test_metrics`` (absolute micro P/R/F1@0.5, ranked AP, median error, eligible-pixel loss, recall per I_G
    bin, the mean-map floor and the validation scores, against ``test.json``) and ``validation_metrics`` (every
    evaluated milestone and the reference, with the locked choices marked).

    .. code-block:: python

        absolute_metrics(r)[["key", "f1", "floor_f1", "ap", "floor_ap"]]
    """
    s, rows, validation = r.s, [], {}
    for m in r.models:
        key = m["key"]
        r.test[key] = read_exports(export_dir(s, TEST, m["arm"], m["seed"], m["milestone"]))
        r.validation[key] = read_exports(export_dir(s, VALIDATION, m["arm"], m["seed"], m["milestone"]))
        found = _clean(metrics_from_tables(r.test[key], n_bins=r.n_bins))
        validation[key] = _clean(metrics_from_tables(r.validation[key], n_bins=r.n_bins))
        record = r.records[key]
        floor = record["floor"]
        rows.append({**{k: m[k] for k in ("key", "arm", "seed", "milestone", "epoch", "update", "label")},
                     **{k: v for k, v in found.items() if k != "undefined"},
                     **{f"floor_{k}": floor[k] for k in ("f1", "precision", "recall", "ap")},
                     "f1_minus_floor": found["f1"] - floor["f1"], "ap_minus_floor": found["ap"] - floor["ap"],
                     "validation_f1": validation[key]["f1"], "validation_ap": validation[key]["ap"],
                     "validation_equals_lock": (validation[key]["f1"], validation[key]["ap"])
                     == (m["validation"]["f1"], m["validation"]["ap"]),
                     "equals_test_json": json.dumps(found, sort_keys=True)
                     == json.dumps(_clean(record["metrics"]), sort_keys=True)})
    test = pd.DataFrame(rows)
    chosen = {(m["arm"], m["seed"], m["milestone"]) for m in r.models}
    metrics = r.cache["milestone_metrics"]
    seeds = [None if pd.isna(k) else int(k) for k in metrics["seed"]]
    r.tables["test_metrics"] = test
    r.tables["validation_metrics"] = metrics.assign(
        locked=[(a, k, m) in chosen for a, k, m in zip(metrics["arm"], seeds, metrics["milestone"], strict=True)])
    r.cache["validation_recomputed"] = validation
    r.log("S8-02: test F1@0.5 / AP (floor) per model: " + "; ".join(
        f"{x.key} {x.f1:.5f} / {x.ap:.5f} ({x.floor_f1:.5f} / {x.floor_ap:.5f})" for x in test.itertuples()))
    return test[["key", "milestone", "frames", "references", "tp", "fp", "fn", "precision", "recall", "f1", "ap",
                 "median_error_px", "heatmap_loss", "floor_f1", "floor_ap", "validation_f1", "validation_ap",
                 "equals_test_json"]]


# ---------------------------------------------------------------------------------------------------------------------
# S8-03: paired contrasts and diagnostics
# ---------------------------------------------------------------------------------------------------------------------


def paired_contrasts(r: Review) -> pd.DataFrame:
    """The declared contrasts with the paired whole-group bootstrap, group effects and depth curves.

    .. code-block:: python

        paired_contrasts(r)[["contrast", "seed", "groups", "delta_f1", "low", "high", "seeds_agree_in_sign"]]
    """
    frames = {k: t["frames"] for k, t in r.test.items()}
    counts = group_counts(frames)
    groups = sorted(counts[GROUP].unique())
    weights = bootstrap_weights(len(groups), r.p.bootstrap_draws, r.p.bootstrap_seed)
    ap = r.tables["test_metrics"].set_index("key")["ap"].to_dict()
    table, effects = contrast_table(counts, r.contrasts, r.s.seeds, weights, ap)
    per_group = group_metrics(r.test, r.n_bins)
    # ΔAP per group beside ΔF1 (point estimates; AP has no bootstrap interval here).
    by_group = {g: t.set_index("model")["ap"] for g, t in per_group.groupby(GROUP)}
    names = {c.name: c for c in r.contrasts}
    effects["delta_ap"] = [float(paired_deltas(by_group[g], names[c], r.s.seeds)[k])
                           for c, k, g in zip(effects["contrast"], effects["seed"], effects[GROUP], strict=True)]
    r.tables.update(group_counts=counts, group_metrics=per_group, contrasts=table, group_effects=effects,
                    depth_curves=depth_table(frames, r.contrasts, r.s.seeds, weights))
    r.cache["weights"] = weights
    r.log("S8-03: " + "; ".join(f"{x.contrast} seed {x.seed}: {x.delta_f1:+.5f} [{x.low:+.5f}, {x.high:+.5f}]"
                                for x in table.itertuples()))
    return table


def head_sanity(r: Review, stage6: Mapping[str, stage06.Evaluation]) -> pd.DataFrame:
    """The pretrained head on train and validation (verified Stage 6 exports) and test (the run), beside the mean-map
    floor where it was scored, and the head-fit loss.

    .. code-block:: python

        head_sanity(r, stage6_evaluations(r.s.baseline_dir, 4))
    """
    recorded = _read_json(r.s.baseline_dir / "stage_06.json")["baseline"]["splits"]
    fit = r.cache["stage6_fit"]
    epochs = fit.groupby("epoch")["loss"].mean()
    keys = ("frames", "references", "predictions", "tp", "fp", "fn", "precision", "recall", "f1", "ap",
            "median_error_px", "heatmap_loss")
    rows = []
    for split, ev in stage6.items():
        floor = r.baseline["floor"] if split == VALIDATION else {}
        rows.append({"split": split, "source": "verified Stage 6 export", **{k: ev.metrics[k] for k in keys},
                     "floor_f1": floor.get("f1"), "floor_ap": floor.get("ap"),
                     "equals_record": json.dumps(_clean(ev.metrics), sort_keys=True)
                     == json.dumps(_clean(recorded[split]["metrics"]), sort_keys=True)})
    test = r.tables["test_metrics"].set_index("key").loc[REFERENCE]
    rows.append({"split": TEST, "source": "locked test export", **{k: test[k] for k in keys},
                 "floor_f1": test["floor_f1"], "floor_ap": test["floor_ap"], "equals_record": test["equals_test_json"]})
    return pd.DataFrame(rows).assign(fit_updates=len(fit), fit_loss_first_epoch=float(epochs.iloc[0]),
                                     fit_loss_last_epoch=float(epochs.iloc[-1]))


def patch_change(qa: pd.DataFrame, metrics: pd.DataFrame) -> pd.DataFrame:
    """Patch-token change on the training-QA panel per evaluation, beside its repeatability floor and the validation
    ΔF1 against the step-0 reference.

    .. code-block:: python

        patch_change(qa_change_summary, r.tables["validation_metrics"])
    """
    def keyed(table: pd.DataFrame) -> pd.DataFrame:
        # The reference has no seed (null in its QA table, NaN beside integers elsewhere): one comparable key.
        return table.assign(seed=["none" if pd.isna(k) else str(int(k)) for k in table["seed"]])

    reference = metrics[metrics["arm"] == REFERENCE].iloc[0]
    joined = keyed(qa).merge(keyed(metrics)[["arm", "seed", "milestone", "epoch", "update", "f1", "ap", "locked"]],
                             on=["arm", "seed", "milestone"], how="left", validate="one_to_one")
    return joined.assign(locked=joined["locked"].fillna(False).astype(bool),
                         validation_delta_f1=joined["f1"] - reference["f1"],
                         validation_delta_ap=joined["ap"] - reference["ap"])


def diagnostics(r: Review) -> pd.DataFrame:
    """Validation-only threshold sensitivity, the pretrained head's sanity metrics and the patch-token change.

    .. code-block:: python

        diagnostics(r)
    """
    # The operating point is probed on validation only: the test split is never thresholded again.
    sweep = pd.concat([validation_sweep(r.validation[m["key"]], m["key"], r.p) for m in r.models], ignore_index=True)
    stage6 = stage6_evaluations(r.s.baseline_dir, r.n_bins)
    qa_change, qa_similarity = stage07.qa_tables(r.s)
    sanity = head_sanity(r, stage6)
    r.tables.update(threshold_sweep=sweep, threshold_contrasts=sweep_contrasts(sweep, r.contrasts, r.s.seeds),
                    head_sanity=sanity, qa_change_summary=qa_change, qa_similarity_summary=qa_similarity,
                    patch_change=patch_change(qa_change, r.tables["validation_metrics"]))
    r.cache["stage6"] = stage6
    best = sweep.loc[sweep.groupby("model")["f1"].idxmax(), ["model", "threshold", "f1"]]
    r.log("diagnostics: best validation threshold per model: " + "; ".join(
        f"{x.model} {x.threshold:g} (F1 {x.f1:.4f})" for x in best.itertuples()))
    return sanity


# ---------------------------------------------------------------------------------------------------------------------
# Figures (Stage 6 conventions: colorblind-safe colors, one compact CSV per PNG)
# ---------------------------------------------------------------------------------------------------------------------


def figure_name(split: str, seeds: Sequence[int], what: str) -> str:
    """File stem of a Stage 8 aggregate: split, ``paired``, seeds, ``selected`` (independent winners), ``aggregate``.

    .. code-block:: python

        figure_name("test", (0, 1), "forest")   # 'test_paired_seed0-1_selected_aggregate_forest'
    """
    return f"{split}_paired_seed{'-'.join(map(str, seeds))}_selected_aggregate_{what}"


def model_style(model: Mapping[str, Any], seeds: Sequence[int]) -> dict[str, Any]:
    """Color by arm, line style by SSL seed (the reference solid), label with the actual milestone.

    .. code-block:: python

        model_style(r.models[1], r.s.seeds)
    """
    if model["arm"] == REFERENCE:
        return {"color": ARM_COLORS[REFERENCE], "linestyle": "-", "label": model["label"]}
    line = SEED_LINES[list(seeds).index(int(model["seed"])) % len(SEED_LINES)]
    return {"color": ARM_COLORS[model["arm"]], "linestyle": line, "label": model["label"]}


def _display(name: str) -> str:
    return name.replace(" - ", " − ")


def forest_figure(table: pd.DataFrame, effects: pd.DataFrame, seeds: Sequence[int], figures: Path) -> Path:
    """Paired forest plot: each contrast's ΔF1@0.5 per seed and seed mean with its 95% whole-group interval, and one dot
    per held-out group.

    .. code-block:: python

        forest_figure(r.tables["contrasts"], r.tables["group_effects"], r.s.seeds, FIGURES)
    """
    names = list(dict.fromkeys(table["contrast"]))
    levels = [*map(str, seeds), "mean"]
    fig, axes = _canvas(1, 1, width=9.0, height=0.32 * len(names) * (len(levels) + 1) + 1.4)
    ax = axes[0, 0]
    records: list[dict[str, Any]] = []
    ticks, labels = [], []
    for i, name in enumerate(names):
        color = CONTRAST_COLORS[i % len(CONTRAST_COLORS)]
        for j, seed in enumerate(levels):
            y = -float(i * (len(levels) + 1) + j)
            row = table[(table["contrast"] == name) & (table["seed"] == seed)].iloc[0]
            dots = effects[(effects["contrast"] == name) & (effects["seed"] == seed)]
            offsets = np.linspace(-0.22, 0.22, len(dots)) if len(dots) > 1 else np.zeros(len(dots))
            mean = seed == "mean"
            ax.scatter(dots["delta_f1"], y + offsets, s=11, color=color, alpha=0.45, linewidths=0)
            ax.plot([row["low"], row["high"]], [y, y], color=color, linewidth=2.4 if mean else 1.4)
            ax.scatter([row["delta_f1"]], [y], marker="D" if mean else "o", s=46 if mean else 28, color=color,
                       edgecolors="black", linewidths=0.6, zorder=3)
            ticks.append(y)
            labels.append(f"{_display(name)} ({row['kind']}) · {'seed mean' if mean else 'seed ' + seed}: "
                          f"{row['delta_f1']:+.4f} [{row['low']:+.4f}, {row['high']:+.4f}]")
            records.append({"kind": "interval", "contrast": name, "contrast_kind": row["kind"], "seed": seed, "y": y,
                            "delta_f1": row["delta_f1"], "low": row["low"], "high": row["high"],
                            "groups": int(row["groups"]), "draws": int(row["draws"])})
            records += [{"kind": "group", "contrast": name, "contrast_kind": row["kind"], "seed": seed,
                         "y": y + float(o), GROUP: d[GROUP], "formula": d["formula"], "delta_f1": d["delta_f1"]}
                        for o, (_, d) in zip(offsets, dots.iterrows(), strict=True)]
    ax.axvline(0, color="0.3", linewidth=0.8)
    ax.set_yticks(ticks, labels, fontsize=7)
    ax.set_xlabel("paired ΔF1@0.5 on the clean test (pooled micro-F1, a − b)")
    ax.grid(axis="x", alpha=0.25, linewidth=0.5)
    first = table.iloc[0]
    fig.legend(handles=[Line2D([], [], color="0.3", marker="o", linestyle="-", label="seed: point and 95% interval"),
                        Line2D([], [], color="0.3", marker="D", linestyle="-", linewidth=2.4,
                               label="seed mean (paired differences averaged inside each resample)"),
                        Line2D([], [], color="0.3", marker="o", linestyle="", alpha=0.45, markersize=4,
                               label="one held-out group (its own paired difference)")], fontsize=7,
               loc="outside lower center", ncols=3)
    fig.suptitle(f"test · paired · seeds {', '.join(map(str, seeds))} · selected winners · forest of the declared "
                 f"contrasts\n95% intervals over {int(first['draws']):,} whole-group bootstrap resamples of "
                 f"{int(first['groups'])} held-out groups", fontsize=9)
    return _save(fig, records, figure_name(TEST, seeds, "forest"), figures)


def depth_figure(curves: pd.DataFrame, models: Sequence[Mapping[str, Any]], seeds: Sequence[int], figures: Path
                 ) -> Path:
    """Micro P, R and F1@0.5 versus depth per nominal α and model, and the contrasts' seed-mean ΔF1, with paired
    whole-group bootstrap bands.

    .. code-block:: python

        depth_figure(r.tables["depth_curves"], r.models, r.s.seeds, FIGURES)
    """
    model_rows, contrast_rows = curves[curves["kind"] == "model"], curves[curves["kind"] == "contrast"]
    alphas = sorted(model_rows["nominal_alpha_mrad"].unique())
    names = list(dict.fromkeys(contrast_rows["contrast"]))
    fig, axes = _canvas(len(alphas), 4, width=3.3, height=2.5)
    for i, alpha in enumerate(alphas):
        for j, metric in enumerate(("precision", "recall", "f1")):
            ax = axes[i, j]
            for m in models:
                g = model_rows[(model_rows["model"] == m["key"]) & (model_rows["nominal_alpha_mrad"] == alpha)]
                st = model_style(m, seeds)
                ax.fill_between(g["depth_A"], g[f"{metric}_low"], g[f"{metric}_high"], color=st["color"], alpha=0.08,
                                linewidth=0)
                ax.plot(g["depth_A"], g[metric], color=st["color"], linestyle=st["linestyle"], linewidth=1.1,
                        label=st["label"])
            ax.set_ylabel(f"α {alpha} mrad · {'F1@0.5' if metric == 'f1' else metric + ' @0.5'}")
        ax = axes[i, 3]
        for k, name in enumerate(names):
            g = contrast_rows[(contrast_rows["contrast"] == name) & (contrast_rows["seed"] == "mean")
                              & (contrast_rows["nominal_alpha_mrad"] == alpha)]
            color = CONTRAST_COLORS[k % len(CONTRAST_COLORS)]
            ax.fill_between(g["depth_A"], g["delta_f1_low"], g["delta_f1_high"], color=color, alpha=0.15, linewidth=0)
            ax.plot(g["depth_A"], g["delta_f1"], color=color, linewidth=1.3, label=f"{_display(name)} (seed mean)")
        ax.axhline(0, color="0.3", linewidth=0.7)
        ax.set_ylabel(f"α {alpha} mrad · paired ΔF1@0.5")
    for ax in axes.flat:
        ax.grid(alpha=0.25, linewidth=0.5)
        ax.set_xlabel("physical depth (Å)")
    axes[0, 0].legend(fontsize=6)
    axes[0, 3].legend(fontsize=6)
    first = curves.iloc[0]
    fig.suptitle(f"test · paired · seeds {', '.join(map(str, seeds))} · selected winners · primary matcher (≤ 2 px)\n"
                 f"bands: 95% over {int(first['draws']):,} resamples of {int(first['groups'])} held-out groups (the "
                 "same resamples for every model and contrast)", fontsize=9)
    return _save(fig, curves.to_dict("records"), figure_name(TEST, seeds, "detection_by_depth"), figures)


def weak_peaks_figure(metrics: pd.DataFrame, tables: Mapping[str, Mapping[str, pd.DataFrame]],
                      models: Sequence[Mapping[str, Any]], seeds: Sequence[int], edges: np.ndarray, figures: Path
                      ) -> Path:
    """Recall per training-defined I_G bin, and the empirical CDF of matched localization error, per model.

    .. code-block:: python

        weak_peaks_figure(r.tables["test_metrics"], r.test, r.models, r.s.seeds, r.edges, FIGURES)
    """
    fig, axes = _canvas(1, 2, width=4.6, height=3.6)
    bins = [f"< {edges[0]:.1f}", *(f"{a:.1f}–{b:.1f}" for a, b in pairwise(edges)), f"≥ {edges[-1]:.1f}"]
    width = 0.8 / len(models)
    by_key = metrics.set_index("key")
    records = []
    for k, m in enumerate(models):
        st, row = model_style(m, seeds), by_key.loc[m["key"]]
        recall = [row[f"recall_bin{b}"] for b in range(len(bins))]
        x = np.arange(len(bins)) + (k - (len(models) - 1) / 2) * width
        axes[0, 0].bar(x, recall, width=width * 0.92, color=st["color"], alpha=1.0 if st["linestyle"] == "-" else 0.6,
                       label=st["label"])
        distances = np.sort(tables[m["key"]]["matches"]["distance"].to_numpy())
        axes[0, 1].step(distances, np.arange(1, len(distances) + 1) / max(len(distances), 1), where="post",
                        color=st["color"], linestyle=st["linestyle"], linewidth=1.2,
                        label=f"{st['label']} ({len(distances):,} matched)")
        records += [{"panel": "recall_by_I_G", "model": m["key"], "bin": b, "bin_label": bins[b], "recall": recall[b],
                     "references": int(row[f"references_bin{b}"])} for b in range(len(bins))]
        levels = np.linspace(0, 1, 101)
        records += [{"panel": "error_ecdf", "model": m["key"], "quantile": float(q), "matched": len(distances),
                     "distance_px": float(d)} for q, d in zip(levels, np.quantile(distances, levels), strict=True)]
    axes[0, 0].set_xticks(np.arange(len(bins)), bins, fontsize=7)
    axes[0, 0].set_xlabel("A7 I_G bin (training quartiles)")
    axes[0, 0].set_ylabel("recall @0.5")
    axes[0, 1].set_xlabel("matched localization error (px)")
    axes[0, 1].set_ylabel("fraction of matched centers")
    axes[0, 1].set_xlim(0, 2)
    for ax in axes[0]:
        ax.grid(alpha=0.25, linewidth=0.5)
    # One shared legend below the panels: per model, color = arm and line style or shade = SSL seed.
    handles, _ = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles=handles, fontsize=7, loc="outside lower center", ncols=2)
    fig.suptitle(f"test · paired · seeds {', '.join(map(str, seeds))} · selected winners · weak peaks and "
                 "localization (primary matcher)", fontsize=9)
    return _save(fig, records, figure_name(TEST, seeds, "weak_peaks_localization"), figures)


def ranking_figure(metrics: pd.DataFrame, validation: pd.DataFrame, tables: Mapping[str, Mapping[str, pd.DataFrame]],
                   models: Sequence[Mapping[str, Any]], seeds: Sequence[int], figures: Path, points: int = 400,
                   drawn: int = 20000) -> Path:
    """Predicted versus A7 count per frame, score-ranked PR curves with AP and the 0.5 operating point, and each
    model's F1@0.5 and AP minus its own content-free mean-map floor (validation and test).

    Each curve is drawn through ``drawn`` evenly spaced levels of its ~2.5 million (visually the full curve); the CSV
    holds a labelled sample of ``points`` levels (``pr_curve.parquet`` holds every level).

    .. code-block:: python

        ranking_figure(r.tables["test_metrics"], r.tables["validation_metrics"], r.test, r.models, r.s.seeds, FIGURES)
    """
    fig, axes = _canvas(1, 3, width=4.2, height=3.6)
    by_key = metrics.set_index("key")
    records: list[dict[str, Any]] = []
    top = 0
    for k, m in enumerate(models):
        st, row, t = model_style(m, seeds), by_key.loc[m["key"]], tables[m["key"]]
        f = t["frames"]
        axes[0, 0].scatter(f["n_references"], f["n_predictions"], s=5, color=st["color"], alpha=0.35, linewidths=0,
                           label=f"{st['label']} ({len(f)} frames)")
        top = max(top, int(f["n_references"].max()), int(f["n_predictions"].max()))
        records += [{"panel": "counts", "model": m["key"], "frame_id": x.frame_id, "a7": int(x.n_references),
                     "predicted": int(x.n_predictions)} for x in f.itertuples(index=False)]
        curve = t["pr_curve"]
        line = curve.iloc[np.unique(np.r_[np.linspace(0, len(curve) - 1, min(drawn, len(curve))).astype(int),
                                          len(curve) - 1])]
        axes[0, 1].plot(line["recall"], line["precision"], color=st["color"], linestyle=st["linestyle"],
                        linewidth=1.0, label=f"{st['label']} AP {row['ap']:.4f}")
        axes[0, 1].scatter([row["recall"]], [row["precision"]], s=34, marker="D", color=st["color"],
                           edgecolors="black", linewidths=0.5, zorder=3)
        sample = np.unique(np.r_[np.linspace(0, len(curve) - 1, min(points, len(curve))).astype(int), len(curve) - 1])
        records += [{"panel": "pr_curve (sampled)", "model": m["key"], "score": float(x.score),
                     "precision": x.precision, "recall": x.recall} for x in curve.iloc[sample].itertuples(index=False)]
        records.append({"panel": "operating point", "model": m["key"], "precision": row["precision"],
                        "recall": row["recall"], "f1": row["f1"], "ap": row["ap"]})
        v = validation[(validation["arm"] == m["arm"]) & (validation["milestone"] == m["milestone"])
                       & ((validation["seed"] == m["seed"]) if m["seed"] is not None else validation["seed"].isna())]
        v = v.iloc[0]
        for split, source in ((VALIDATION, v), (TEST, row)):
            for metric, marker in (("f1", "o"), ("ap", "s")):
                diff = float(source[metric] - source[f"floor_{metric}"])
                axes[0, 2].scatter([diff], [-k], marker=marker, s=34, linewidths=1.0,
                                   facecolors=st["color"] if split == TEST else "white", edgecolors=st["color"])
                records.append({"panel": "floor", "model": m["key"], "split": split, "metric": metric,
                                "value": float(source[metric]), "floor": float(source[f"floor_{metric}"]),
                                "difference": diff})
    axes[0, 0].plot([0, top], [0, top], color="0.4", linewidth=0.8, linestyle="--", label="equality")
    axes[0, 0].set_xlabel("A7 accepted centers per frame")
    axes[0, 0].set_ylabel("predicted centers per frame (score ≥ 0.5)")
    axes[0, 1].set_xlabel("recall (ranked matcher, all A7 references)")
    axes[0, 1].set_ylabel("precision")
    axes[0, 1].set_xlim(0, 1)
    axes[0, 1].set_ylim(0, 1)
    ax = axes[0, 2]
    ax.axvline(0, color="0.3", linewidth=0.8)
    ax.set_yticks([-k for k in range(len(models))], [m["key"] for m in models], fontsize=7)
    ax.set_xlabel("metric − its own mean-map floor (content-free)")
    ax.legend(handles=[Line2D([], [], color="0.3", marker="o", linestyle="", label="F1@0.5, test"),
                       Line2D([], [], color="0.3", marker="o", linestyle="", markerfacecolor="white",
                              label="F1@0.5, validation"),
                       Line2D([], [], color="0.3", marker="s", linestyle="", label="AP, test"),
                       Line2D([], [], color="0.3", marker="s", linestyle="", markerfacecolor="white",
                              label="AP, validation")], fontsize=6)
    for ax in axes[0]:
        ax.grid(alpha=0.25, linewidth=0.5)
    axes[0, 0].legend(fontsize=6)
    axes[0, 1].legend(fontsize=6)
    fig.suptitle(f"test · paired · seeds {', '.join(map(str, seeds))} · selected winners · counts, ranking and the "
                 "mean-map floor (diamonds: primary maximum-cardinality matcher at 0.5)", fontsize=9)
    return _save(fig, records, figure_name(TEST, seeds, "counts_ranking_floor"), figures)


def threshold_figure(sweep: pd.DataFrame, contrasts: pd.DataFrame, models: Sequence[Mapping[str, Any]],
                     seeds: Sequence[int], figures: Path) -> Path:
    """Validation only: F1 versus score threshold per locked model (primary and ranked matcher), and each contrast's
    seed-mean ΔF1 versus threshold.

    .. code-block:: python

        threshold_figure(r.tables["threshold_sweep"], r.tables["threshold_contrasts"], r.models, r.s.seeds, FIGURES)
    """
    fig, axes = _canvas(1, 2, width=4.6, height=3.3)
    for m in models:
        st, g = model_style(m, seeds), sweep[sweep["model"] == m["key"]]
        axes[0, 0].plot(g["threshold"], g["f1"], color=st["color"], linestyle=st["linestyle"], marker="o",
                        markersize=3, linewidth=1.2, label=f"{st['label']} (primary)")
        axes[0, 0].plot(g["threshold"], g["ranked_f1"], color=st["color"], linestyle=st["linestyle"], linewidth=0.7,
                        alpha=0.5)
    names = list(dict.fromkeys(contrasts["contrast"]))
    for k, name in enumerate(names):
        g = contrasts[(contrasts["contrast"] == name) & (contrasts["seed"] == "mean")]
        color = CONTRAST_COLORS[k % len(CONTRAST_COLORS)]
        axes[0, 1].plot(g["threshold"], g["delta_f1"], color=color, marker="o", markersize=3, linewidth=1.3,
                        label=f"{_display(name)} (primary matcher)")
        axes[0, 1].plot(g["threshold"], g["delta_ranked_f1"], color=color, linestyle=":", linewidth=1.0,
                        label=f"{_display(name)} (ranked matcher)")
    axes[0, 1].axhline(0, color="0.3", linewidth=0.7)
    for ax in axes[0]:
        ax.axvline(0.5, color="0.6", linewidth=0.7, linestyle="--")
        ax.set_xlabel("score threshold (validation; 0.5 is the locked operating point)")
        ax.grid(alpha=0.25, linewidth=0.5)
        ax.legend(fontsize=6)
    axes[0, 0].set_ylabel("validation F1 (thin: ranked matcher at the same cut)")
    axes[0, 1].set_ylabel("validation paired ΔF1 (seed mean)")
    fig.suptitle(f"validation · paired · seeds {', '.join(map(str, seeds))} · selected winners · score-threshold "
                 "sensitivity\n(validation exports only; no test frame is re-thresholded)", fontsize=9)
    records = [{"panel": "f1_vs_threshold", **x} for x in sweep.to_dict("records")]
    records += [{"panel": "delta_vs_threshold", **x} for x in contrasts.to_dict("records")]
    return _save(fig, records, figure_name(VALIDATION, seeds, "threshold_sensitivity"), figures)


def copy_panels(source: Path, figures: Path) -> list[Path]:
    """Copy the post-lock seeded test panels (PNG and CSV) and their count tables; return the PNG paths.

    .. code-block:: python

        copy_panels(run_root(s) / "figures", FIGURES)
    """
    figures.mkdir(parents=True, exist_ok=True)
    paths = []
    for path in sorted(source.glob("test_paired_seed*_selected_*")):
        shutil.copyfile(path, figures / path.name)
        if path.suffix == ".png":
            paths.append(figures / path.name)
    return paths


def render_figures(r: Review) -> list[Path]:
    """Every Stage 8 figure: the forest, depth, weak-peak, ranking/floor and validation-threshold aggregates; the
    pretrained head's Stage 6 sanity figures and the Stage 7 learning-and-selection figure, re-rendered from the saved
    tables; and the copied post-lock test panels.

    .. code-block:: python

        paths = render_figures(r)
    """
    figures, s, seeds = r.out / "figures", r.s, r.s.seeds
    ranking = pd.concat([pd.read_csv(run_paths(s, a, k).ranking) for k in seeds for a in s.arms], ignore_index=True)
    fits = stage07.head_fit(s, r.baseline, r.cache["stage6_fit"])
    paths = [forest_figure(r.tables["contrasts"], r.tables["group_effects"], seeds, figures),
             depth_figure(r.tables["depth_curves"], r.models, seeds, figures),
             weak_peaks_figure(r.tables["test_metrics"], r.test, r.models, seeds, r.edges, figures),
             ranking_figure(r.tables["test_metrics"], r.tables["validation_metrics"], r.test, r.models, seeds,
                            figures),
             threshold_figure(r.tables["threshold_sweep"], r.tables["threshold_contrasts"], r.models, seeds, figures),
             stage06.fit_figure(r.cache["stage6_fit"], r.cache["stage6"], figures),
             stage06.counts_figure(r.cache["stage6"], figures),
             stage07.learning_figure(s, r.plan, r.cache["ssl_log"], r.cache["milestone_metrics"], fits,
                                     r.tables["qa_change_summary"], ranking, figures)]
    panels = copy_panels(run_root(s) / "figures", figures)
    r.figures = paths + panels
    r.log(f"figures: {len(paths)} aggregates, {len(panels)} copied test panels under {figures}")
    return r.figures


# ---------------------------------------------------------------------------------------------------------------------
# S8-02: reconciliation of the panels and figures with the tables
# ---------------------------------------------------------------------------------------------------------------------


def panel_reconciliation(figures: Path, models: Sequence[Mapping[str, Any]], best: Mapping[str, Mapping[str, Any]],
                         records: Mapping[str, Mapping[str, Any]], tables: Mapping[str, Mapping[str, pd.DataFrame]],
                         test_frames: pd.DataFrame, panel_ids: Sequence[str], seeds: Sequence[int],
                         arms: Sequence[str], original_sha256: str) -> pd.DataFrame:
    """Every row of every seeded test panel against the exported tables and the selection records.

    Per panel row: its label names a locked model of that seed; the adapted row's milestone, epoch and update equal its
    ``best.json`` and the lock, and the reference row is the original encoder at step 0; the counts, every plotted
    prediction (rank, pixel, score, match, distance) and every plotted A7 center equal the Parquet tables; the frame's
    label and target digests equal ``test_frames.parquet``; the panel count table agrees.

    .. code-block:: python

        panel_reconciliation(FIGURES, r.models, best, r.records, r.test, r.test_frames, panel_ids, (0, 1), arms, sha)
    """
    by_label = {m["label"]: m for m in models}
    identity = test_frames.set_index("frame_id")
    rows = []
    for seed in seeds:
        counts = pd.read_csv(figures / f"test_paired_seed{seed}_selected_panel_counts.csv").set_index(
            ["frame_id", "model"])
        expected = [REFERENCE] + [model_key(a, seed) for a in arms]
        shown_pairs = []
        for frame_id in panel_ids:
            shown = pd.read_csv(figures / f"test_paired_seed{seed}_selected_{safe_id(frame_id)}_panel.csv")
            display = shown[shown["kind"] == "display"].iloc[0]
            plotted_refs = shown[shown["kind"] == "reference"].sort_values("ref_index")
            frame_ok = (display["label_sha256"] == identity.loc[frame_id, "label_sha256"]
                        and display["targets_sha256"] == identity.loc[frame_id, "targets_sha256"])
            for c in shown[shown["kind"] == "counts"].itertuples(index=False):
                m = by_label.get(c.arm)
                key = m["key"] if m else None
                shown_pairs.append((frame_id, key))
                t = tables[key] if m else None
                row = {"seed": seed, "frame_id": frame_id, "model": key, "label": c.arm}
                if m is None or key not in expected:
                    rows.append({**row, "passed": False})
                    continue
                f = t["frames"].set_index("frame_id").loc[frame_id]
                cands = t["candidates"]
                cands = cands[(cands["frame_id"] == frame_id) & cands["primary"]].sort_values("rank")
                matched = t["matches"][t["matches"]["frame_id"] == frame_id].set_index("rank")
                refs = t["references"][t["references"]["frame_id"] == frame_id].sort_values("ref_index")
                plotted = shown[(shown["kind"] == "prediction") & (shown["arm"] == c.arm)].sort_values("rank")
                listed = counts.loc[(frame_id, key)] if (frame_id, key) in counts.index else None
                if m["arm"] == REFERENCE:
                    selection = (c.arm == REFERENCE_LABEL and (m["milestone"], m["epoch"], m["update"]) == (STEP0, 0, 0)
                                 and listed is not None and listed["milestone"] == STEP0)
                    encoder = (m["encoder_state_sha256"] == original_sha256 == records[key]["encoder_state_sha256"]
                               and m["encoder_file"] is None)
                else:
                    b = best[key]
                    clock = LABEL_CLOCK.search(c.arm)
                    selection = (clock is not None and (int(clock[1]), int(clock[2])) == (b["epoch"], b["update"])
                                 and (m["milestone"], m["epoch"], m["update"]) == (b["milestone"], b["epoch"],
                                                                                   b["update"])
                                 and listed is not None and (listed["milestone"], int(listed["epoch"]),
                                                             int(listed["update"])) == (b["milestone"], b["epoch"],
                                                                                        b["update"]))
                    encoder = m["encoder_state_sha256"] == b["encoder_state_sha256"] == records[key][
                        "encoder_state_sha256"]
                counts_equal = all(int(getattr(c, k)) == int(f[k]) for k in ("tp", "fp", "fn", "n_references",
                                                                              "n_candidates", "n_predictions"))
                listed_equal = listed is not None and all(
                    int(listed[k]) == int(getattr(c, k)) == int(listed[f"table_{k}"]) for k in ("tp", "fp", "fn"))
                ranks = plotted["rank"].to_numpy(np.int64)
                predictions = (len(plotted) == len(cands)
                               and np.array_equal(ranks, cands["rank"].to_numpy(np.int64))
                               and np.array_equal(plotted[["row", "col"]].to_numpy(np.int64),
                                                  cands[["row", "col"]].to_numpy(np.int64))
                               and np.array_equal(plotted["score"].to_numpy().astype(np.float32),
                                                  cands["score"].to_numpy(np.float32)))
                want_ref = matched["ref_index"].reindex(ranks).fillna(-1).to_numpy(np.int64)
                want_distance = matched["distance"].reindex(ranks).to_numpy(np.float64)
                matches = (np.array_equal(plotted["matched_ref"].to_numpy(np.int64), want_ref)
                           and np.allclose(plotted["distance"].to_numpy(np.float64), want_distance, rtol=0, atol=1e-9,
                                           equal_nan=True))
                references = (len(plotted_refs) == len(refs)
                              and np.allclose(plotted_refs[["row", "col"]].to_numpy(np.float64),
                                              refs[["row", "col"]].to_numpy(np.float64), rtol=0, atol=1e-9))
                checks = {"selection_record": bool(selection), "encoder_identity": bool(encoder),
                          "counts_equal_tables": counts_equal, "panel_counts_table_equal": bool(listed_equal),
                          "predictions_equal_candidates": bool(predictions), "matches_equal_tables": bool(matches),
                          "references_equal_tables": bool(references), "frame_identity_equal": bool(frame_ok)}
                rows.append({**row, "milestone": m["milestone"], "epoch": m["epoch"], "update": m["update"],
                             "tp": int(c.tp), "fp": int(c.fp), "fn": int(c.fn), **checks,
                             "passed": all(checks.values())})
        coverage = sorted(shown_pairs, key=str) == sorted(((f, k) for f in panel_ids for k in expected), key=str)
        rows.append({"seed": seed, "frame_id": "all", "model": "all",
                     "label": f"{len(panel_ids)} sealed panel frames x {expected}", "passed": coverage})
    return pd.DataFrame(rows)


def _close(a: Any, b: Any, tol: float = 1e-12) -> bool:
    return bool(np.allclose(np.asarray(a, np.float64), np.asarray(b, np.float64), rtol=0, atol=tol, equal_nan=True))


def figure_reconciliation(figures: Path, seeds: Sequence[int], contrasts: Sequence[Contrast],
                          tables: Mapping[str, Mapping[str, pd.DataFrame]], test_frames: pd.DataFrame,
                          metrics: pd.DataFrame, per_group: pd.DataFrame, table: pd.DataFrame,
                          validation: Mapping[str, Mapping[str, Any]], stage6_sweep: pd.DataFrame, n_bins: int
                          ) -> pd.DataFrame:
    """The plotted values of the Stage 8 aggregates (read back from their CSVs) against values recomputed from the six
    Parquet tables with the Stage 6 scoring code, independently of the frame tables the bootstrap pools.

    ``stage6_sweep`` is the verified Stage 6 validation threshold sweep of the same reference head and frames: the
    reference's sweep on frames rebuilt from the Parquet tables must reproduce it.

    .. code-block:: python

        figure_reconciliation(FIGURES, (0, 1), r.contrasts, r.test, r.test_frames, metrics, per_group, table, val,
                              stage6_sweep, 4)
    """
    rows: list[dict[str, Any]] = []
    counted = {k: row_counts(t) for k, t in tables.items()}
    for key, t in tables.items():
        f = t["frames"].set_index("frame_id")[["tp", "fp", "fn", "n_predictions", "n_references"]]
        same = f == counted[key].set_index("frame_id").loc[f.index, f.columns]
        _row(rows, key, "frame-table TP/FP/FN, predictions and references = the row-level tables (matches, primary "
             "candidates, references)", f"{len(f)} frames equal", f"{int(same.all(axis=1).sum())} frames equal",
             bool(same.all(axis=None)))
    f1 = metrics.set_index("key")["f1"]
    # The forest: points from the full tables, group dots from each group's own tables, intervals from the table.
    forest = pd.read_csv(figures / f"{figure_name(TEST, seeds, 'forest')}.csv", dtype={"seed": str})
    intervals, dots = forest[forest["kind"] == "interval"], forest[forest["kind"] == "group"]
    by_group = {g: t.set_index("model")["f1"] for g, t in per_group.groupby(GROUP)}
    stored = table.set_index(["contrast", "seed"])
    for c in contrasts:
        points = paired_deltas(f1, c, seeds)
        shown = intervals[intervals["contrast"] == c.name].set_index("seed")
        _row(rows, "forest", f"{c.name}: plotted ΔF1 per seed and seed mean = F1@0.5 recomputed from the six tables",
             {k: round(float(v), 8) for k, v in points.items()},
             {k: round(float(shown.loc[k, "delta_f1"]), 8) for k in points if k in shown.index},
             all(k in shown.index and _close(shown.loc[k, "delta_f1"], v) for k, v in points.items()))
        held = all(k in shown.index
                   and _close(shown.loc[k, ["low", "high"]], stored.loc[(c.name, k), ["low", "high"]])
                   and shown.loc[k, "low"] <= shown.loc[k, "delta_f1"] <= shown.loc[k, "high"]
                   and (shown.loc[k, "groups"], shown.loc[k, "draws"])
                   == (stored.loc[(c.name, k), "groups"], stored.loc[(c.name, k), "draws"]) for k in points)
        _row(rows, "forest", f"{c.name}: plotted 95% intervals = the contrast table, with its group count and draws; "
             "each interval holds its point", "equal", "equal" if held else "different", held)
        wanted = {(g, k): float(v) for g, values in by_group.items()
                  for k, v in paired_deltas(values, c, seeds).items()}
        plotted = {(getattr(x, GROUP), x.seed): x.delta_f1
                   for x in dots[dots["contrast"] == c.name].itertuples(index=False)}
        equal = sum(k in plotted and _close(plotted[k], v) for k, v in wanted.items())
        _row(rows, "forest", f"{c.name}: plotted group dots = each group's F1@0.5 recomputed from its own tables",
             f"{len(wanted)} dots equal", f"{equal} of {len(plotted)} dots equal",
             plotted.keys() == wanted.keys() and equal == len(wanted))
    # Depth curves: every plotted cell from the row-level tables.
    depth = pd.read_csv(figures / f"{figure_name(TEST, seeds, 'detection_by_depth')}.csv", dtype={"seed": str})
    cells = test_frames.set_index("frame_id")[["nominal_alpha_mrad", "depth_A"]]
    by_cell = ["nominal_alpha_mrad", "depth_A"]
    cell_f1 = {}
    for key, c in counted.items():
        joined = c.join(cells, on="frame_id")
        summed = joined.groupby(by_cell)[["tp", "fp", "fn"]].sum().assign(frames=joined.groupby(by_cell).size())
        cell_f1[key] = pd.Series(pooled_f1(summed[["tp", "fp", "fn"]].to_numpy(np.float64)), index=summed.index)
        shown = depth[(depth["kind"] == "model") & (depth["model"] == key)].set_index(by_cell)
        same = (shown.index.sort_values().equals(summed.index.sort_values())
                and bool((shown.loc[summed.index, ["tp", "fp", "fn", "frames"]].to_numpy(np.int64)
                          == summed[["tp", "fp", "fn", "frames"]].to_numpy(np.int64)).all())
                and _close(shown.loc[summed.index, "f1"], cell_f1[key]))
        _row(rows, "depth", f"{key}: plotted cells (frames, TP/FP/FN, F1@0.5) = the row-level tables",
             f"{len(summed)} cells", f"{len(shown)} cells", same)
    for c in contrasts:
        shown = depth[(depth["kind"] == "contrast") & (depth["contrast"] == c.name)]
        same = all(_close(shown[shown["seed"] == k].set_index(by_cell).loc[v.index, "delta_f1"], v)
                   for k, v in paired_deltas(cell_f1, c, seeds).items())
        _row(rows, "depth", f"{c.name}: plotted ΔF1 per cell (each seed and the mean) = the row-level tables",
             "equal", "equal" if same else "different", same)
    # Weak peaks and localization; counts, ranking and the operating point.
    weak = pd.read_csv(figures / f"{figure_name(TEST, seeds, 'weak_peaks_localization')}.csv")
    ranking = pd.read_csv(figures / f"{figure_name(TEST, seeds, 'counts_ranking_floor')}.csv")
    by_key = metrics.set_index("key")
    for key, t in tables.items():
        found = metrics_from_tables(t, n_bins=n_bins)
        bins = weak[(weak["panel"] == "recall_by_I_G") & (weak["model"] == key)].sort_values("bin")
        ecdf = weak[(weak["panel"] == "error_ecdf") & (weak["model"] == key)]
        distances = t["matches"]["distance"].to_numpy()
        same = (list(bins["bin"]) == list(range(n_bins))
                and _close(bins["recall"], [found[f"recall_bin{b}"] for b in range(n_bins)])
                and list(bins["references"]) == [found[f"references_bin{b}"] for b in range(n_bins)]
                and set(ecdf["matched"]) == {len(distances)}
                and _close(ecdf["distance_px"], np.quantile(distances, ecdf["quantile"].to_numpy())))
        _row(rows, "weak peaks", f"{key}: plotted recall and references per I_G bin, matched count and error "
             "quantiles = the tables", "equal", "equal" if same else "different", same)
        shown = ranking[(ranking["panel"] == "counts") & (ranking["model"] == key)].set_index("frame_id")
        c = counted[key].set_index("frame_id")
        point = ranking[(ranking["panel"] == "operating point") & (ranking["model"] == key)].iloc[0]
        same = (len(shown) == len(c) and bool((shown.loc[c.index, ["a7", "predicted"]].to_numpy(np.int64)
                                               == c[["n_references", "n_predictions"]].to_numpy(np.int64)).all())
                and _close([point["ap"], point["precision"], point["recall"], point["f1"]],
                           [found["ap"], found["precision"], found["recall"], found["f1"]])
                and _close(point["f1"], by_key.loc[key, "f1"]))
        _row(rows, "counts and ranking", f"{key}: plotted per-frame counts, AP and the 0.5 operating point = the "
             "tables", f"{len(c)} frames; AP {found['ap']:.6f}", f"{len(shown)} frames; AP {point['ap']:.6f}", same)
    # The validation sweep: at 0.5 each model's validation export, and the reference's whole sweep = Stage 6.
    sweep = pd.read_csv(figures / f"{figure_name(VALIDATION, seeds, 'threshold_sensitivity')}.csv")
    sweep = sweep[sweep["panel"] == "f1_vs_threshold"]
    at_half = sweep[sweep["threshold"] == 0.5].set_index("model")
    counts = ("tp", "fp", "fn")
    equal = [k for k, v in validation.items()
             if k in at_half.index and [int(at_half.loc[k, x]) for x in counts] == [v[x] for x in counts]]
    _row(rows, "threshold", "validation sweep at 0.5 (primary matcher on frames rebuilt from the Parquet) = each "
         "model's validation TP/FP/FN", f"{len(validation)} models equal", f"{len(equal)} models equal",
         len(equal) == len(validation))
    ours = sweep[sweep["model"] == REFERENCE].set_index("threshold").sort_index()
    theirs = stage6_sweep.set_index("threshold").sort_index()
    same = (list(ours.index) == list(theirs.index)
            and bool((ours[list(counts)].to_numpy(np.int64) == theirs[list(counts)].to_numpy(np.int64)).all())
            and _close(ours[["precision", "recall", "f1"]], theirs[["precision", "recall", "f1"]]))
    _row(rows, "threshold", "reference validation sweep (rebuilt frames) = the verified Stage 6 threshold_sweep.csv "
         "(validation) at every threshold", f"{len(theirs)} thresholds", f"{len(ours)} thresholds, equal {same}",
         same)
    return pd.DataFrame(rows)


def reconcile(r: Review) -> pd.DataFrame:
    """``S8-02`` reconciliation: the seeded test panels and the Stage 8 aggregates against the tables.

    .. code-block:: python

        summary = reconcile(r)
    """
    s = r.s
    best = {model_key(a, k): _read_json(run_paths(s, a, k).best / "best.json") for k in s.seeds for a in s.arms}
    figures = r.out / "figures"
    panels = panel_reconciliation(figures, r.models, best, r.records, r.test, r.test_frames, r.opened["panel_ids"],
                                  s.seeds, s.arms, r.cache["original_sha256"])
    stage6_sweep = pd.read_csv(s.baseline_dir / "threshold_sweep.csv")
    plots = figure_reconciliation(figures, s.seeds, r.contrasts, r.test, r.test_frames, r.tables["test_metrics"],
                                  r.tables["group_metrics"], r.tables["contrasts"], r.cache["validation_recomputed"],
                                  stage6_sweep[stage6_sweep["split"] == VALIDATION], r.n_bins)
    r.tables.update(panel_reconciliation=panels, figure_reconciliation=plots)
    summary = pd.DataFrame([{"table": n, "rows": len(t), "passed": int(t["passed"].sum())}
                            for n, t in (("panel_reconciliation", panels), ("figure_reconciliation", plots))])
    r.log("S8-02 reconciliation: " + "; ".join(f"{x.table} {x.passed}/{x.rows}" for x in summary.itertuples()))
    return summary


# ---------------------------------------------------------------------------------------------------------------------
# Conclusion (rules fixed here, before the numbers are read)
# ---------------------------------------------------------------------------------------------------------------------


VERDICTS = {"positive": "the interval excludes 0 (positive)", "negative": "the interval excludes 0 (negative)",
            "spans 0": "the interval includes 0, so this pilot does not resolve its sign"}


def conclusion_lines(table: pd.DataFrame, metrics: pd.DataFrame, thresholds: pd.DataFrame, patch: pd.DataFrame,
                     seeds: Sequence[int], opened: Mapping[str, Any], not_run: Sequence[str]) -> list[str]:
    """The pilot's conclusion as Markdown bullets, from fixed rules: each contrast's seed-mean interval and seed
    agreement, every model against its mean-map floor, the validation threshold sensitivity of the primary contrasts
    and the patch-token change against its repeatability floor.

    .. code-block:: python

        lines = conclusion_lines(contrasts, test_metrics, threshold_contrasts, patch, (0, 1), opened, ["physical_pool8"])
    """
    lines = [(f"Scope: a pilot with {len(seeds)} SSL seeds and {opened['families']} held-out formula groups "
              f"({opened['frames']:,} clean test frames). Clean regime only: the optional `{'`, `'.join(not_run)}` "
              "arm and the low-dose stress regime were not run, so neither is reported.")]
    for row in table[table["seed"] == "mean"].itertuples(index=False):
        per_seed = table[(table["contrast"] == row.contrast) & (table["seed"] != "mean")]
        seeds_text = "; ".join(f"seed {x.seed} {x.delta_f1:+.4f} [{x.low:+.4f}, {x.high:+.4f}]"
                               for x in per_seed.itertuples(index=False))
        lines.append(f"`{_display(row.contrast)}` ({row.kind}): seed-mean ΔF1@0.5 {row.delta_f1:+.4f}, 95% interval "
                     f"[{row.low:+.4f}, {row.high:+.4f}] over {row.groups} groups; {VERDICTS[row.resolution]}. "
                     f"Per seed: {seeds_text}. The seeds {'agree' if row.seeds_agree_in_sign else 'do not agree'} in "
                     f"sign. Seed-mean ΔAP {row.delta_ap:+.5f} (point estimate).")
    below = metrics[metrics["f1"] < metrics["floor_f1"]]
    at_floor = len(below) == len(metrics)
    gap = (metrics["ap"] - metrics["floor_ap"]).abs().max()
    if at_floor:
        lines.append(f"Every model's test F1@0.5 ({metrics['f1'].min():.4f}–{metrics['f1'].max():.4f}) is below its own "
                     f"content-free mean-map floor ({metrics['floor_f1'].min():.4f}–{metrics['floor_f1'].max():.4f}), "
                     f"and every AP is within {gap:.4f} of its floor. At the locked operating point no model beats a "
                     "position prior, so the F1 differences above cannot be read as better Bragg-center localization "
                     "than that prior.")
    else:
        lines.append(f"{len(below)} of {len(metrics)} models score below their own mean-map floor on the test "
                     f"(F1@0.5); the largest AP distance from a floor is {gap:.4f}.")
    for name in table.loc[table["kind"] == "primary", "contrast"].unique():
        g = thresholds[(thresholds["contrast"] == name) & (thresholds["seed"] == "mean")]
        at_half = float(g.loc[g["threshold"] == 0.5, "delta_f1"].iloc[0])
        same = int((np.sign(g["delta_f1"]) == np.sign(at_half)).sum())
        lines.append(f"Validation threshold sensitivity of `{_display(name)}` (seed mean, primary matcher): ΔF1 "
                     f"{at_half:+.4f} at 0.5 and {g['delta_f1'].min():+.4f} to {g['delta_f1'].max():+.4f} over "
                     f"thresholds {g['threshold'].min():g}–{g['threshold'].max():g}; the same sign as at 0.5 at "
                     f"{same} of {len(g)} thresholds.")
    chosen = patch[patch["locked"] & (patch["arm"] != REFERENCE)]
    floor_max = float(chosen["floor_max"].max())
    changed = bool((chosen["change_q05"] > floor_max).all())
    resolved = bool((table.loc[(table["kind"] == "primary") & (table["seed"] == "mean"), "resolution"]
                     != "spans 0").any())
    lines.append(f"Patch-token change of the {len(chosen)} selected encoders on the training-QA panel: median "
                 f"{chosen['change_median'].min():.3f}–{chosen['change_median'].max():.3f} (5th percentile "
                 f"{chosen['change_q05'].min():.3f} or more), against a repeatability floor of at most "
                 f"{floor_max:.1e} (exact zero on {int(chosen['floor_exact_zero'].sum())} of "
                 f"{int(chosen['frames'].sum())} frame evaluations). "
                 + ("Every selected encoder changed beyond its floor on at least 95% of the frames"
                    if changed else "Not every selected encoder's change clears its floor on 95% of the frames")
                 + f"; the test F1@0.5 of the {len(metrics)} models spans {metrics['f1'].max() - metrics['f1'].min():.4f}"
                 + (", and no primary contrast is resolved, so at this pilot size the probe does not turn the encoder "
                    "change into a detection difference." if changed and not resolved else "."))
    lines.append(f"Decision: expanding the experiment is Iman's decision. Per the prompt it rests on label fidelity "
                 f"(Stage 3), the paired downstream evidence above and the marginal cost. Here that evidence is "
                 f"{len(seeds)} seeds x {opened['families']} groups in one clean regime"
                 + (", with every model's operating point below the content-free floor." if at_floor else "."))
    return lines


def conclusion(r: Review) -> list[str]:
    """Write ``reports/stage_08/conclusion.md`` from the rules of :func:`conclusion_lines`.

    .. code-block:: python

        print(*conclusion(r), sep="\\n")
    """
    r.lines = conclusion_lines(r.tables["contrasts"], r.tables["test_metrics"], r.tables["threshold_contrasts"],
                               r.tables["patch_change"], r.s.seeds, r.opened,
                               r.lock["content"]["arms"]["optional_not_run"])
    replace_atomically(r.out / "conclusion.md", f"# Stage 8 conclusion (run {r.s.run_id})\n\n"
                       + "\n".join(f"- {line}" for line in r.lines) + "\n")
    return r.lines


# ---------------------------------------------------------------------------------------------------------------------
# Check rows and the report
# ---------------------------------------------------------------------------------------------------------------------


S8_01_TABLES = ("identity_checks", "validation_choices", "test_checks", "fit_checks", "matched_inputs", "clock_checks",
                "schedule_endpoints")
S8_02_FIGURES = ("forest", "detection_by_depth", "weak_peaks_localization", "counts_ranking_floor")
S8_03_TABLES = ("contrasts", "group_effects", "depth_curves", "threshold_sweep", "threshold_contrasts", "head_sanity",
                "qa_change_summary", "patch_change")


def _evidence(names: Sequence[str]) -> list[str]:
    return [f"reports/stage_08/{n}.csv" for n in names]


def s8_01_row(r: Review) -> CheckRow:
    """``S8-01``: the validation choices, locked F1@0.5 and AP regenerated from the saved artifacts, with identities,
    matched budgets and schedule endpoints.

    .. code-block:: python

        s8_01_row(r)
    """
    tables = {n: r.tables[n] for n in S8_01_TABLES}
    missing = [n for n, t in tables.items() if not len(t)]
    test = r.tables["test_metrics"]
    observed = (f"Lock {r.lock['lock_sha256'][:12]}: " + ", ".join(f"{m['key']} {m['milestone']}" for m in r.models)
                + ". " + "; ".join(f"{n} {_passed(t)}" for n, t in tables.items())
                + ". Test F1@0.5 / AP recomputed from the six Parquet tables: "
                + ", ".join(f"{x.key} {x.f1:.5f} / {x.ap:.5f}" for x in test.itertuples())
                + f" (= test.json {int(test['equals_test_json'].sum())}/{len(test)}).")
    return CheckRow("S8-01", _status(_failed(tables) + (["test_metrics"] if not test["equals_test_json"].all() else []),
                                     missing),
                    "Each run's validation winner regenerated (metrics recomputed from the Parquet exports, ranking = "
                    "best.json = the lock; best encoder and head reloaded on the CPU to the winner's state); the "
                    "locked clean-test F1@0.5 and ranked AP of every model recomputed from its six Parquet tables = "
                    "test.json; the reference = the original ViT-S/16 rebuilt on the CPU with the verified Stage 6 "
                    "head; identical validation and test frames, views and targets for every model; 125-update fresh "
                    "fits in the verified order; matched SSL inputs; the SSL clock and schedule endpoints; the run's "
                    "records = the verified Stage 7 copies, and the run directory unchanged by this review",
                    observed, _inputs(r), _evidence(S8_01_TABLES + ("test_metrics",)),
                    "; ".join(f"{n} is empty" for n in missing))


def s8_02_row(r: Review) -> CheckRow:
    """``S8-02``: absolute metrics per model, and the panels, aggregates, group dots and intervals reconciled.

    .. code-block:: python

        s8_02_row(r)
    """
    panels, plots = r.tables["panel_reconciliation"], r.tables["figure_reconciliation"]
    names = {p.stem for p in r.figures}
    missing = [w for w in S8_02_FIGURES if figure_name(TEST, r.s.seeds, w) not in names]
    shown = sum(p.name.startswith("test_paired_seed") and p.name.endswith("_panel.png") for p in r.figures)
    expected = len(r.s.seeds) * len(r.opened["panel_ids"])
    if shown != expected:
        missing.append(f"{shown} of {expected} seeded test panels")
    test = r.tables["test_metrics"]
    observed = ("; ".join(f"{x.key}: P {x.precision:.4f}, R {x.recall:.4f}, F1@0.5 {x.f1:.5f}, AP {x.ap:.5f}, median "
                          f"error {x.median_error_px:.3f} px, loss {x.heatmap_loss:.5f}" for x in test.itertuples())
                + f". Panel rows reconciled {_passed(panels)} ({shown} panels); figure checks {_passed(plots)}; "
                f"{len(r.figures)} figures.")
    return CheckRow("S8-02", _status(_failed({"panel_reconciliation": panels, "figure_reconciliation": plots}),
                                     missing),
                    "For each model: absolute micro precision, recall, F1@0.5, ranked AP at 2 px, median localization "
                    "error and eligible-pixel loss from its six Parquet tables. Every seeded test panel row: pretrained "
                    "= the original encoder at step 0, each adapted row's epoch and update = its selection record, and "
                    "its counts, plotted predictions, matches and A7 centers = the tables. Every aggregate (forest with "
                    "group dots and intervals, depth curves, weak peaks, counts/PR/floor, validation threshold sweep) "
                    "plots values equal to those recomputed from the tables",
                    observed, _inputs(r),
                    _evidence(("test_metrics", "validation_metrics", "panel_reconciliation", "figure_reconciliation"))
                    + [f"reports/stage_08/figures/{p.name}" for p in r.figures if "aggregate" in p.name],
                    "; ".join(f"missing {m}" for m in missing))


def s8_03_row(r: Review) -> CheckRow:
    """``S8-03``: both primary contrasts and the context contrast with group uncertainty and seed agreement, the
    diagnostics and a proportionate conclusion.

    .. code-block:: python

        s8_03_row(r)
    """
    table, effects = r.tables["contrasts"], r.tables["group_effects"]
    levels = [*map(str, r.s.seeds), "mean"]
    wanted = {(c.name, k) for c in r.contrasts for k in levels}
    found = set(zip(table["contrast"], table["seed"], strict=True))
    groups = int(r.opened["families"])
    complete = (found == wanted and set(table["groups"]) == {groups} and set(table["draws"]) == {r.p.bootstrap_draws}
                and bool(np.isfinite(table[["delta_f1", "low", "high"]].to_numpy()).all())
                and len(effects) == len(table) * groups)
    names = {p.stem for p in r.figures}
    missing = [n for n in S8_03_TABLES if not len(r.tables.get(n, []))]
    missing += [w for w in ("forest", "detection_by_depth") if figure_name(TEST, r.s.seeds, w) not in names]
    if figure_name(VALIDATION, r.s.seeds, "threshold_sensitivity") not in names:
        missing.append("threshold sensitivity figure")
    if not r.lines:
        missing.append("conclusion")
    mean = table[table["seed"] == "mean"]
    observed = ("; ".join(f"{x.contrast} ({x.kind}): {x.groups} groups, ΔF1 {x.delta_f1:+.5f} [{x.low:+.5f}, "
                          f"{x.high:+.5f}], {x.resolution}, seeds agree {x.seeds_agree_in_sign}"
                          for x in mean.itertuples()) + f". Conclusion: {len(r.lines)} statements (conclusion.md).")
    return CheckRow("S8-03", "FAIL" if not complete else _status([], missing),
                    "Both primary contrasts (physical_fixed − pretrained, physical_fixed − poisson_only) and "
                    "poisson_only − pretrained as context: whole held-out group bootstrap (the 14 formula/leakage "
                    "groups, 2,000 draws, seed 0), pooled F1 recomputed for each model on the same resampled groups, "
                    "the same resample for both seeds with the paired differences averaged inside it; group count, "
                    "point estimate, 95% interval, per-seed results and seed agreement; the forest plot with group "
                    "effects and depth curves with group-bootstrap bands; diagnostics (mean-map floor, pretrained head "
                    "train/validation sanity curves, PR curves and AP, validation-only threshold sensitivity, "
                    "patch-token change against its repeatability floor); a conclusion proportionate to 2 seeds x 14 "
                    "groups",
                    observed, _inputs(r), _evidence(S8_03_TABLES) + ["reports/stage_08/conclusion.md"],
                    "; ".join(f"missing {m}" for m in missing)
                    + ("" if complete else "; the contrast table is incomplete or its groups/draws differ"))


def _inputs(r: Review) -> dict[str, Any]:
    return {"run_id": r.s.run_id, "plan_sha256": r.stored["plan_sha256"], "lock_sha256": r.lock["lock_sha256"],
            "protocol_sha256": r.protocol_sha256, "stage6_verified": str(r.s.baseline_dir),
            "stage7_verified": str(r.stage7_verified), "bootstrap": {"draws": r.p.bootstrap_draws,
                                                                     "seed": r.p.bootstrap_seed, "unit": GROUP}}


def write_report(r: Review) -> list[CheckRow]:
    """Check that the run is unchanged, save every table, and write ``checks.csv`` and ``reports/stage_08.json``.

    .. code-block:: python

        rows = write_report(r)
    """
    after = run_snapshot(run_root(r.s))
    rows: list[dict[str, Any]] = []
    _row(rows, "review", "run directory unchanged by this review (file list, sizes, modification times)",
         f"{len(r.before)} files unchanged", f"{len(after)} files, equal {r.before.equals(after)}",
         r.before.equals(after))
    r.tables["identity_checks"] = pd.concat([r.tables["identity_checks"], pd.DataFrame(rows)], ignore_index=True)
    for name, table in r.tables.items():
        save_table(name, table, r.out)
    checks = [s8_01_row(r), s8_02_row(r), s8_03_row(r)]
    sources = {name: sha256_file(PROJECT_ROOT / "src" / "dinoexplora_pilot" / name) for name in SOURCES}
    write_stage_report(r.reports, STAGE, TITLE, checks, _clean({
        "mode": MODE, "run_id": r.s.run_id, "run_root": str(run_root(r.s)), "plan_sha256": r.stored["plan_sha256"],
        "lock_sha256": r.lock["lock_sha256"], "protocol_sha256": r.protocol_sha256,
        "original_encoder_sha256": r.cache.get("original_sha256"), "departures": list(DEPARTURES),
        "not_run": {"arms": r.lock["content"]["arms"]["optional_not_run"],
                    "regimes": "low-dose stress regime (not declared in run_plan.json locked_test.regimes)"},
        "contrasts": r.tables["contrasts"].to_dict("records"), "test": r.tables["test_metrics"].to_dict("records"),
        "conclusion": r.lines, "tables": _evidence(list(r.tables)),
        "figures": [str(p.relative_to(r.reports.parent)) if p.is_relative_to(r.reports.parent) else str(p)
                    for p in r.figures],
        "wall_s": time.time() - r.started, "sources_sha256": sources,
        "next_action": "Iman returns the executed notebook and reports/stage_08/; the agent verifies S8-01..S8-03"}))
    for row in checks:
        r.log(f"{row.id} {row.status}: {row.observed}" + (f" [{row.notes}]" if row.notes else ""))
    return checks


def run_review(config: Path | str = DEFAULT_CONFIG, reports: Path | str = REPORTS,
               log: Callable[[str], None] = print) -> list[CheckRow]:
    """The whole Stage 8 review in the notebook's order.

    .. code-block:: python

        rows = run_review()
    """
    r = open_review(config, reports, log=log)
    for step in (selection_checks, absolute_metrics, paired_contrasts, diagnostics, render_figures, reconcile,
                 conclusion):
        step(r)
    return write_report(r)
