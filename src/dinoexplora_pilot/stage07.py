"""Stage 7 report: the matched pilot's checks, tables and figures, rebuilt read-only from the saved run (CPU).

``write_report`` reads ``<runs_dir>/<run_id>/`` and the verified Stage 6 head fit, and rewrites ``reports/stage_07/``
(job snapshots ``job_<id>/`` and Slurm logs are left alone). It reads no raw test frame: the test evidence is the
lock, the test frame table and the exports written by ``locked_test``.

- ``checks.csv`` and ``reports/stage_07.json``: ``S7-01`` (matched inputs, fit budgets, SSL clocks, committed
  boundaries reproduced after a reload and in a later job), ``S7-02`` (each run's validation winner and its head
  reconstructed from the saved artifacts, with F1@0.5, AP, the mean-map floor, patch-token change and the plots) and
  ``S7-03`` (the selection lock before the test was opened and scored, identical test inputs for every model, the
  complete test exports and the seeded test panels);
- tables (:data:`TABLES`), one CSV each;
- ``run/``: copies of ``run_plan.json``, ``probe_protocol.json``, ``baseline.json``, each run's ``latest.json``,
  ``best.json`` and ``ranking.csv``, the job records, ``selection_lock.json`` and the locked-test records;
- ``figures/``: the learning-and-selection aggregate, the paired validation panels of each seed and milestone, and
  the seeded test panels.

A row passes only on evidence from jobs on the planned GPU; a development run on another device gives PENDING.

.. code-block:: python

    cfg = load_config()
    rows = write_report(cfg, settings(cfg))
"""

import json
import shutil
from collections.abc import Callable, Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from matplotlib.lines import Line2D

from dinoexplora_pilot.audit import sha256_file
from dinoexplora_pilot.config import PROJECT_ROOT
from dinoexplora_pilot.detection import metrics_from_tables, read_exports
from dinoexplora_pilot.pilot import (
    DEPARTURES,
    LOCK_FILE,
    REFERENCE,
    REFERENCE_LABEL,
    STEP0,
    TEST,
    RestoreError,
    Settings,
    _clean,
    _read_json,
    baseline_identity,
    export_dir,
    load_encoder,
    load_head,
    locked_root,
    milestone_records,
    model_key,
    qa_summary,
    rank_milestones,
    read_latest,
    run_paths,
    run_root,
)
from dinoexplora_pilot.probe import tensor_sha256
from dinoexplora_pilot.probe_targets import fingerprint
from dinoexplora_pilot.reporting import CheckRow, write_stage_report
from dinoexplora_pilot.ssl import SCHEDULES, build_schedules
from dinoexplora_pilot.stage04 import BLUE, GREEN, ORANGE, _canvas, _save, save_table

STAGE, TITLE = 7, "Matched pilot, selection and locked evaluation"
REPORTS = PROJECT_ROOT / "reports"
SOURCES = ("pilot.py", "stage07.py", "views.py", "ssl.py", "probe.py", "detection.py", "stage06.py")
TABLES = ("run_status", "milestone_metrics", "ranking", "matched_inputs", "clock_checks", "fit_checks", "head_fit",
          "restart_checks", "reload_checks", "winner_checks", "panel_counts", "qa_change_summary",
          "qa_similarity_summary", "ssl_log", "jobs", "run_files", "selection_lock", "test_metrics", "test_checks",
          "test_panel_counts")
IDENTITY_COLUMNS = ["frame_id", "view_id", "targets_sha256", "plane_sha256", "label_sha256"]
ARM_COLORS = {REFERENCE: "0.15", "poisson_only": ORANGE, "physical_fixed": BLUE, "physical_pool8": GREEN}
SEED_LINES = ("-", "--", "-.", ":")
SEED_MARKERS = ("o", "s", "^", "D")
IDENTITY = ["step", "epoch", "occurrence", "position", "slot", "logical_id"]
METRICS = ("f1", "precision", "recall", "ap", "heatmap_loss", "median_error_px", "tp", "fp", "fn", "frames",
           "references")
FLOOR = ("f1", "precision", "recall", "ap")


def _runs(s: Settings) -> list[tuple[str, int]]:
    return [(arm, seed) for seed in s.seeds for arm in s.arms]


def _row(rows: list[dict[str, Any]], scope: str, check: str, expected: Any, observed: Any,
         passed: bool | None = None) -> None:
    rows.append({"scope": scope, "check": check, "expected": str(expected), "observed": str(observed),
                 "passed": bool(expected == observed if passed is None else passed)})


def _concat(tables: Sequence[pd.DataFrame]) -> pd.DataFrame:
    return pd.concat(tables, ignore_index=True) if tables else pd.DataFrame()


def _epoch(milestone: str) -> int:
    return 0 if milestone == STEP0 else int(milestone.removeprefix("epoch"))


def _f(value: float | None) -> str:
    return "undefined" if value is None or pd.isna(value) else f"{value:.4f}"


def _cycle_files(directory: Path, prefix: str, suffix: str) -> list[Path]:
    return sorted(directory.glob(f"{prefix}*{suffix}"), key=lambda p: int(p.name[len(prefix):-len(suffix)]))


def _time(text: str) -> datetime:
    return datetime.fromisoformat(text)


# ---------------------------------------------------------------------------------------------------------------------
# Tables from the saved run
# ---------------------------------------------------------------------------------------------------------------------


def run_status(s: Settings, plan: Mapping[str, Any]) -> pd.DataFrame:
    """One row per planned run: committed update, evaluated milestones, current ``best`` and completion.

    .. code-block:: python

        run_status(s, stored["plan"])
    """
    planned = [m["name"] for m in plan["horizon"]["milestones"]]
    total = plan["horizon"]["total_updates"]
    rows = []
    for arm, seed in _runs(s):
        paths = run_paths(s, arm, seed)
        latest = read_latest(paths) or {}
        done = [m for m in planned if (paths.milestones / m / "metrics.json").exists()]
        best = _read_json(paths.best / "best.json") if (paths.best / "best.json").exists() else {}
        rows.append({"arm": arm, "seed": seed, "committed_update": latest.get("update_index", 0),
                     "total_updates": total, "evaluated": " ".join(done),
                     "complete": latest.get("update_index") == total and done == planned,
                     "best_milestone": best.get("milestone"), "best_final": best.get("final", False),
                     "checkpoint": latest.get("checkpoint"), "committed_utc": latest.get("committed_utc"),
                     "committed_by_job": latest.get("job")})
    return pd.DataFrame(rows)


def milestone_metrics(s: Settings, baseline: Mapping[str, Any] | None) -> pd.DataFrame:
    """Validation scores of the step-0 reference and every evaluated milestone, each beside its mean-map floor.

    .. code-block:: python

        milestone_metrics(s, baseline)[["arm", "seed", "milestone", "f1", "floor_f1", "ap", "floor_ap"]]
    """
    records = ([baseline] if baseline else []) + [r for arm, seed in _runs(s)
                                                 for r in milestone_records(s, arm, seed).values()]
    rows = []
    for r in records:
        qa = r.get("qa") or r.get("qa_floor") or {}
        rows.append({"arm": r["arm"], "seed": r["seed"], "milestone": r["milestone"], "epoch": r["epoch"],
                     "update": r["update"], "label": r["label"], **{k: r["metrics"].get(k) for k in METRICS},
                     **{f"floor_{k}": r["floor"].get(k) for k in FLOOR}, "readback_equal": r["readback_equal"],
                     "reload_rel_diff": r.get("reload", {}).get("rel_diff"), "fit_updates": r["fit"]["updates"],
                     "qa_change_median": qa.get("change_median"), "qa_floor_median": qa.get("floor_median"),
                     "head_sha256": r["head_sha256"], "protocol_sha256": r["protocol_sha256"], "job": r["job"]})
    return pd.DataFrame(rows)


def _coverage(inputs: pd.DataFrame, n_ids: int, updates_per_epoch: int) -> bool:
    """Every epoch's slot-0 rows visit each logical identity exactly once over the epoch's full number of updates."""
    first = inputs[inputs["slot"] == 0]
    per_epoch = first.groupby("epoch").agg(rows=("logical_id", "size"), ids=("logical_id", "nunique"),
                                           updates=("step", "nunique"))
    return bool(((per_epoch["rows"] == n_ids) & (per_epoch["ids"] == n_ids)
                 & (per_epoch["updates"] == updates_per_epoch)).all())


def matched_inputs(s: Settings, plan: Mapping[str, Any]) -> pd.DataFrame:
    """Per seed, cycle and arm: the realized SSL inputs against the seed's first arm, and each epoch's coverage.

    Matched arms share every update's logical IDs, occurrences, positions, signs and slot doses; only the views
    (fields and their counts) differ.

    .. code-block:: python

        matched_inputs(s, stored["plan"])
    """
    clock = plan["horizon"]
    rows = []
    for seed in s.seeds:
        for cycle in range(1, s.cycles + 1):
            logs = {arm: run_paths(s, arm, seed).logs for arm in s.arms}
            if not all((d / f"inputs_cycle{cycle}.parquet").exists() for d in logs.values()):
                continue
            inputs = {arm: pd.read_parquet(d / f"inputs_cycle{cycle}.parquet").sort_values(
                ["step", "slot", "position"], kind="stable").reset_index(drop=True) for arm, d in logs.items()}
            digests = {arm: pd.read_csv(d / f"ssl_cycle{cycle}.csv") for arm, d in logs.items()}
            first = s.arms[0]
            a = inputs[first]
            for arm in s.arms:
                b = inputs[arm]
                same = len(a) == len(b)
                ids = same and all(np.array_equal(a[c].to_numpy(), b[c].to_numpy()) for c in IDENTITY)
                signs = same and np.array_equal(a["sign"].to_numpy(), b["sign"].to_numpy())
                doses = same and np.array_equal(a["dose"].to_numpy(), b["dose"].to_numpy())
                logged = all(np.array_equal(digests[first][c].to_numpy(), digests[arm][c].to_numpy())
                             for c in ("ids_sha256", "signs_sha256", "doses_sha256"))
                coverage = _coverage(b, clock["logical_examples"], clock["updates_per_epoch"])
                rows.append({"seed": seed, "cycle": cycle, "reference_arm": first, "arm": arm,
                             "updates": f"{int(b['step'].min())}-{int(b['step'].max())}", "views": len(b),
                             "epochs": " ".join(str(e) for e in sorted(b["epoch"].unique())), "ids_equal": ids,
                             "signs_equal": signs, "doses_equal": doses, "log_digests_equal": logged,
                             "views_differing": int((a["view_id"] != b["view_id"]).sum()) if same else None,
                             "each_identity_once_per_epoch": coverage,
                             "passed": bool(ids and signs and doses and logged and coverage)})
    return pd.DataFrame(rows)


def clock_checks(cfg: Mapping[str, Any], s: Settings, stored: Mapping[str, Any], frozen: Mapping[str, Any]
                 ) -> pd.DataFrame:
    """The plan's clock against the frozen Stage 1 plan, and each run's logged updates against the plan.

    .. code-block:: python

        clock_checks(cfg, s, stored, frozen_plan["clock"])
    """
    plan, rows = stored["plan"], []
    clock = plan["horizon"]
    _row(rows, "plan", "plan_sha256 recomputed from run_plan.json", stored["plan_sha256"], fingerprint(plan))
    for name, key, value in (("SSL updates per epoch", "ssl_updates_per_epoch", clock["updates_per_epoch"]),
                             ("SSL epochs", "ssl_epochs", clock["epochs"]),
                             ("SSL updates per run", "ssl_updates_per_run", clock["total_updates"]),
                             ("SSL epoch tail", "ssl_tail", clock["tail"]),
                             ("head updates per fit", "head_updates_per_fit", plan["probe"]["updates_per_fit"])):
        _row(rows, "plan", f"{name} = frozen Stage 1 plan", frozen[key], value)
    _row(rows, "plan", "milestones (epoch, update) = frozen Stage 1 plan",
         [(m["epoch"], m["update"]) for m in frozen["ssl_milestones"]],
         [(m["epoch"], m["update"]) for m in clock["milestones"]])
    runs = plan["seeds"]["planned_ssl_runs"]
    _row(rows, "plan", "planned SSL runs within the Stage 1 declared runs", f"<= {frozen['ssl_runs']}", runs,
         runs <= frozen["ssl_runs"])
    schedules = build_schedules(cfg["model"], clock["total_updates"], s.batch)
    _row(rows, "plan", "schedules_sha256 = schedules rebuilt from the configuration", plan["ssl"]["schedules_sha256"],
         fingerprint({k: v.tolist() for k, v in schedules.items()}))
    per_epoch, milestones = clock["updates_per_epoch"], [m["update"] for m in clock["milestones"]]
    for arm, seed in _runs(s):
        paths, scope = run_paths(s, arm, seed), f"{arm}/seed{seed}"
        latest = read_latest(paths)
        if latest is None:
            continue
        n = int(latest["update_index"])
        log = _concat([pd.read_csv(p) for p in _cycle_files(paths.logs, "ssl_cycle", ".csv")])
        steps = log["step"].to_numpy()
        _row(rows, scope, "committed update is a milestone", f"one of {milestones}", n, n in milestones)
        _row(rows, scope, "logged updates are 0..committed-1, once each, all applied", f"0..{n - 1} ({n} updates)",
             f"{steps.min()}..{steps.max()} ({len(steps)} rows, {len(np.unique(steps))} distinct)",
             np.array_equal(steps, np.arange(n)) and bool((log["non_finite"].fillna("") == "").all()))
        _row(rows, scope, "trainer clock = sampler batch index", "update_index == step for every row",
             f"{int((log['update_index'] == log['step']).sum())}/{len(log)} rows",
             bool((log["update_index"] == log["step"]).all()))
        _row(rows, scope, "SSL epoch of update t = t // updates per epoch", f"t // {per_epoch}",
             f"{int((log['epoch'] == log['step'] // per_epoch).sum())}/{len(log)} rows",
             bool((log["epoch"] == log["step"] // per_epoch).all()))
        examples = log.groupby("epoch")["examples"]
        _row(rows, scope, "examples per epoch / last update of each epoch",
             f"{clock['logical_examples']} / {clock['tail']}",
             f"{sorted(set(examples.sum().tolist()))} / {sorted(set(examples.last().tolist()))}",
             bool((examples.sum() == clock["logical_examples"]).all() and (examples.last() == clock["tail"]).all()))
        close = all(np.allclose(log[k].to_numpy(np.float64), schedules[k][steps].astype(np.float64), rtol=1e-12,
                                atol=0) for k in SCHEDULES)
        _row(rows, scope, "logged schedule values = schedules[t]", ", ".join(SCHEDULES),
             "equal" if close else "different", close)
        for key, expected in (("plan_sha256", stored["plan_sha256"]), ("total_updates", clock["total_updates"]),
                              ("schedules_sha256", plan["ssl"]["schedules_sha256"]),
                              ("sampler_sha256", fingerprint(plan["samplers"][scope]))):
            _row(rows, scope, f"latest.json {key} = plan", expected, latest[key])
    return pd.DataFrame(rows)


def fit_checks(s: Settings, plan: Mapping[str, Any], stage6_fit: pd.DataFrame, protocol_sha256: str,
               baseline: Mapping[str, Any] | None) -> pd.DataFrame:
    """Every fresh head: the run's protocol, 125 updates in the verified Stage 6 keyed batch order; a reused baseline
    head must be the verified one and reproduce the Stage 6 validation scores.

    .. code-block:: python

        fit_checks(s, plan, pd.read_csv(s.baseline_dir / "head_fit.csv"), protocol_sha, baseline)
    """
    order = stage6_fit["batch_sha256"].tolist()
    budget, rows = plan["probe"], []
    evaluations = [(REFERENCE, run_root(s) / "baseline", baseline)] if baseline else []
    evaluations += [(f"{arm}/seed{seed}/{name}", run_paths(s, arm, seed).milestones / name, r)
                    for arm, seed in _runs(s) for name, r in milestone_records(s, arm, seed).items()]
    for scope, out, r in evaluations:
        _row(rows, scope, "protocol_sha256 = the run's probe protocol", protocol_sha256, r["protocol_sha256"])
        if r["fit"].get("reused"):
            _row(rows, scope, "reused head = verified Stage 6 head", s.baseline_head_sha256, r["head_sha256"])
            same = r.get("stage6_reproduced") or {}
            _row(rows, scope, "Stage 6 validation metrics / frame counts reproduced", "True / True",
                 f"{same.get('metrics_equal')} / {same.get('frame_counts_equal')}",
                 bool(same.get("metrics_equal") and same.get("frame_counts_equal")))
            continue
        history = pd.read_csv(out / "fit_history.csv")
        _row(rows, scope, "head updates per fit", budget["updates_per_fit"], len(history))
        _row(rows, scope, "probe epochs", int(budget["budget"]["epochs"]), int(history["epoch"].nunique()))
        found = history["batch_sha256"].tolist()
        _row(rows, scope, "keyed batch order = verified Stage 6 head fit", fingerprint(order)[:16],
             fingerprint(found)[:16], found == order)
    return pd.DataFrame(rows)


def head_fit(s: Settings, baseline: Mapping[str, Any] | None, stage6_fit: pd.DataFrame) -> pd.DataFrame:
    """Per-update supervised head-fit loss of every evaluation (the reused baseline's is the Stage 6 fit).

    .. code-block:: python

        head_fit(s, baseline, stage6_fit).groupby(["arm", "seed", "milestone", "epoch"])["loss"].mean()
    """
    tables = []
    if baseline:
        source = (stage6_fit if baseline["fit"].get("reused")
                  else pd.read_csv(run_root(s) / "baseline" / "fit_history.csv"))
        tables.append(source[["epoch", "update", "loss"]].assign(arm=REFERENCE, seed="none", milestone=STEP0))
    for arm, seed in _runs(s):
        for name in milestone_records(s, arm, seed):
            history = pd.read_csv(run_paths(s, arm, seed).milestones / name / "fit_history.csv")
            tables.append(history[["epoch", "update", "loss"]].assign(arm=arm, seed=str(seed), milestone=name))
    table = _concat(tables)
    return table[["arm", "seed", "milestone", "epoch", "update", "loss"]] if len(table) else table


def restart_checks(s: Settings) -> pd.DataFrame:
    """Every boundary comparison: after the commit in the same process, and on restore in a later job.

    .. code-block:: python

        restart_checks(s).groupby("context")["passed"].all()
    """
    tables = [pd.read_csv(run_paths(s, arm, seed).restart).assign(arm=arm, seed=seed) for arm, seed in _runs(s)
              if run_paths(s, arm, seed).restart.exists()]
    table = _concat(tables)
    return table[["arm", "seed", *[c for c in table.columns if c not in ("arm", "seed")]]] if len(table) else table


def reload_checks(s: Settings) -> pd.DataFrame:
    """Per milestone: snapshot features reloaded from disk against the live EMA teacher, and the export readback.

    .. code-block:: python

        reload_checks(s)
    """
    rows = []
    for arm, seed in _runs(s):
        for name, r in milestone_records(s, arm, seed).items():
            reload = r.get("reload", {})
            compared = bool(reload.get("compared"))
            rel = reload.get("rel_diff")
            rows.append({"arm": arm, "seed": seed, "milestone": name, "compared": compared,
                         "frames": reload.get("frames"), "bitwise_equal": reload.get("bitwise_equal"),
                         "max_abs_diff": reload.get("max_abs_diff"), "rel_diff": rel,
                         "readback_equal": r["readback_equal"],
                         "passed": bool(r["readback_equal"] and (not compared or rel <= s.restart_rel))})
    return pd.DataFrame(rows)


def winner_checks(cfg: Mapping[str, Any], s: Settings, plan: Mapping[str, Any], baseline: Mapping[str, Any] | None
                  ) -> pd.DataFrame:
    """Reconstruct each run's selection from saved artifacts: metrics from the Parquet exports, the ranking, and the
    ``best`` encoder and head reloaded (CPU) against the winner's snapshot and fresh head.

    .. code-block:: python

        winner_checks(cfg, s, plan, baseline)
    """
    planned = [m["name"] for m in plan["horizon"]["milestones"]]
    rows: list[dict[str, Any]] = []
    for arm, seed in _runs(s):
        paths, scope = run_paths(s, arm, seed), f"{arm}/seed{seed}"
        records = milestone_records(s, arm, seed)
        if not records:
            continue
        for name, r in records.items():
            n_bins = sum(k.startswith("references_bin") for k in r["metrics"])
            found = _clean(metrics_from_tables(read_exports(export_dir(s, "validation", arm, seed, name)),
                                               n_bins=n_bins))
            stored = _clean(r["metrics"])
            _row(rows, f"{scope}/{name}", "F1@0.5 and AP recomputed from the Parquet exports = metrics.json",
                 f"F1 {_f(stored['f1'])}, AP {_f(stored['ap'])}", f"F1 {_f(found['f1'])}, AP {_f(found['ap'])}",
                 json.dumps(found, sort_keys=True) == json.dumps(stored, sort_keys=True))
            out = paths.milestones / name
            _row(rows, f"{scope}/{name}", "mean-map floor scored; patch-token change and QA similarity saved",
                 "floor F1 and AP, qa_change.parquet, qa_similarity.parquet",
                 f"floor F1 {_f(r['floor']['f1'])}, AP {_f(r['floor']['ap'])}",
                 r["floor"]["f1"] is not None and (out / "qa_change.parquet").exists()
                 and (out / "qa_similarity.parquet").exists())
        ranking = rank_milestones(list(records.values()), planned)
        saved = pd.read_csv(paths.ranking)
        _row(rows, scope, "ranking recomputed from metrics.json = ranking.csv", " > ".join(ranking["milestone"]),
             " > ".join(saved["milestone"]))
        winner = records[ranking["milestone"].iloc[0]]
        best = _read_json(paths.best / "best.json")
        _row(rows, scope, "best.json = recomputed winner", f"{winner['milestone']} (final {bool(ranking['final'][0])})",
             f"{best['milestone']} (final {best['final']})")
        encoder_sha = sha256_file(paths.best / "encoder.pt")
        _row(rows, scope, "best/encoder.pt = winner snapshot (file SHA-256)", winner["snapshot"]["file_sha256"][:16],
             encoder_sha[:16], encoder_sha == winner["snapshot"]["file_sha256"] == best["encoder_file_sha256"])
        head_sha = sha256_file(paths.best / "head.pt")
        _row(rows, scope, "best/head.pt = winner's fresh head (file SHA-256)",
             sha256_file(Path(winner["head_file"]))[:16], head_sha[:16],
             head_sha == sha256_file(Path(winner["head_file"])) == best["head_file_sha256"])
        try:
            load_head(paths.best / "head.pt", winner["head_sha256"], winner["protocol_sha256"])
            observed, ok = f"state {winner['head_sha256'][:16]}, protocol {winner['protocol_sha256'][:16]}", True
        except RestoreError as error:
            observed, ok = str(error), False
        _row(rows, scope, "best head reloads to the winner's head state under the run protocol",
             f"state {winner['head_sha256'][:16]}, protocol {winner['protocol_sha256'][:16]}", observed, ok)
        try:
            encoder = load_encoder(cfg, paths.best / "encoder.pt", torch.device("cpu"), best["encoder_file_sha256"])
            observed = tensor_sha256(encoder)
            del encoder
        except RestoreError as error:
            observed = str(error)
        _row(rows, scope, "best encoder reloads (CPU) to the winner's EMA state",
             winner["snapshot"]["state_sha256"][:16], observed[:16], observed == winner["snapshot"]["state_sha256"])
        if baseline:
            _row(rows, scope, "best carries the step-0 baseline identity", fingerprint(baseline_identity(baseline)),
                 fingerprint(best["baseline"]))
    return pd.DataFrame(rows)


def panel_counts(s: Settings) -> pd.DataFrame:
    """The paired validation panels' TP/FP/FN, re-scored from saved heatmaps, against the exported tables.

    .. code-block:: python

        panel_counts(s)["counts_match"].all()
    """
    return _concat([pd.read_csv(p) for p in sorted((run_root(s) / "figures").glob("validation_*_panel_counts.csv"))])


def qa_tables(s: Settings) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Patch-token change quantiles with the repeatability floor, and CLS/patch similarity medians, per evaluation.

    .. code-block:: python

        change, similarity = qa_tables(s)
    """
    directories = [run_root(s) / "baseline"] + [run_paths(s, arm, seed).milestones / name for arm, seed in _runs(s)
                                                for name in milestone_records(s, arm, seed)]
    change = _concat([pd.read_parquet(d / "qa_change.parquet") for d in directories
                      if (d / "qa_change.parquet").exists()])
    similarity = _concat([pd.read_parquet(d / "qa_similarity.parquet") for d in directories
                          if (d / "qa_similarity.parquet").exists()])
    if not len(change):
        return change, similarity
    summary = similarity.groupby(["arm", "seed", "milestone", "kind"], dropna=False, sort=False).agg(
        pairs=("cls_cosine", "size"), cls_cosine_median=("cls_cosine", "median"),
        patch_cosine_median=("patch_cosine", "median"), patch_top1_mean=("patch_top1", "mean")).reset_index()
    return qa_summary(change), summary


def ssl_log(s: Settings) -> pd.DataFrame:
    """Every committed run's per-update SSL log (loss terms, norms, diagnostics, schedules, batch identities).

    .. code-block:: python

        ssl_log(s).groupby(["arm", "seed", "epoch"])["loss"].mean()
    """
    tables = [pd.read_csv(p).assign(arm=arm, seed=seed) for arm, seed in _runs(s)
              for p in _cycle_files(run_paths(s, arm, seed).logs, "ssl_cycle", ".csv")]
    table = _concat(tables)
    return table[["arm", "seed", *[c for c in table.columns if c not in ("arm", "seed")]]] if len(table) else table


def job_table(s: Settings) -> pd.DataFrame:
    """Every run job: action, allocation (device, GPU, CPUs), status and wall time.

    .. code-block:: python

        job_table(s)
    """
    rows = []
    for path in sorted((run_root(s) / "jobs").glob("*.json")):
        job = _read_json(path)
        info = job["allocation"]
        rows.append({"job": job["job"], "action": job["action"], "device": info["device"], "gpu": info.get("gpu"),
                     "cpus": info["cpus"], "host": info["host"], "status": job["status"],
                     "started_utc": job["started_utc"], "ended_utc": job.get("ended_utc"),
                     "wall_s": job.get("wall_s"), "runs": len(job["runs"]),
                     "preflight_s_per_update": job.get("preflight", {}).get("seconds_per_update")})
    return pd.DataFrame(rows)


def run_files(s: Settings) -> pd.DataFrame:
    """Every file of the run directory with its size (storage against the plan's estimate).

    .. code-block:: python

        run_files(s).groupby("top")["bytes"].sum()
    """
    root = run_root(s)
    files = sorted(p for p in root.rglob("*") if p.is_file())
    return pd.DataFrame({"path": [str(p.relative_to(root)) for p in files],
                         "top": [p.relative_to(root).parts[0] for p in files],
                         "bytes": [p.stat().st_size for p in files]})


def copy_run_records(s: Settings, out: Path) -> list[Path]:
    """Copy the run's small records into ``out``: plan, protocol, baseline, each run's latest/best/ranking, jobs.

    .. code-block:: python

        copy_run_records(s, REPORTS / "stage_07" / "run")
    """
    root = run_root(s)
    pairs = [(root / "run_plan.json", "run_plan.json"), (root / "probe_protocol.json", "probe_protocol.json"),
             (root / "baseline" / "baseline.json", "baseline.json")]
    for arm, seed in _runs(s):
        paths = run_paths(s, arm, seed)
        pairs += [(paths.latest, f"latest_{arm}_seed{seed}.json"), (paths.best / "best.json",
                                                                     f"best_{arm}_seed{seed}.json"),
                  (paths.ranking, f"ranking_{arm}_seed{seed}.csv")]
    pairs += [(p, f"jobs/{p.name}") for p in sorted((root / "jobs").glob("*"))]
    pairs += [(root / LOCK_FILE, LOCK_FILE), (locked_root(s) / "test_inputs.json", "locked_test/test_inputs.json")]
    pairs += [(p, f"locked_test/{p.parent.name}_test.json") for p in sorted(locked_root(s).glob("*/test.json"))]
    copied = []
    for source, name in pairs:
        if source.exists():
            (out / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, out / name)
            copied.append(out / name)
    return copied


# ---------------------------------------------------------------------------------------------------------------------
# The selection lock and the locked test (read from the saved run; no raw test frame is opened)
# ---------------------------------------------------------------------------------------------------------------------


def read_lock(s: Settings) -> dict[str, Any] | None:
    """The run's ``selection_lock.json``, or None before ``locked_test``.

    .. code-block:: python

        lock = read_lock(s)
    """
    path = run_root(s) / LOCK_FILE
    return _read_json(path) if path.exists() else None


def lock_table(lock: Mapping[str, Any] | None) -> pd.DataFrame:
    """One row per locked model: milestone, validation scores and the locked file digests, with the lock time.

    .. code-block:: python

        lock_table(read_lock(s))
    """
    if lock is None:
        return pd.DataFrame()
    rows = [{"lock_sha256": lock["lock_sha256"], "locked_utc": lock["locked_utc"], "job": lock["job"],
             **{k: m[k] for k in ("key", "arm", "seed", "milestone", "epoch", "update", "label")},
             **{f"validation_{k}": v for k, v in m["validation"].items()},
             **{k: m[k] for k in ("encoder_file_sha256", "encoder_state_sha256", "head_file_sha256", "head_sha256",
                                  "mean_map_sha256")}} for m in lock["content"]["models"]]
    return pd.DataFrame(rows)


def locked_records(s: Settings) -> dict[str, dict[str, Any]]:
    """The completed locked-test records (``test.json``), by model key.

    .. code-block:: python

        records = locked_records(s)
    """
    return {p.parent.name: _read_json(p) for p in sorted(locked_root(s).glob("*/test.json"))}


def locked_metrics(records: Mapping[str, Mapping[str, Any]]) -> pd.DataFrame:
    """Clean test scores of every scored model beside its mean-map floor, with its inputs and timing.

    .. code-block:: python

        locked_metrics(locked_records(s))[["key", "milestone", "f1", "floor_f1", "ap", "floor_ap"]]
    """
    rows = [{**{k: r[k] for k in ("key", "arm", "seed", "milestone", "epoch", "update", "label")},
             **{k: r["metrics"].get(k) for k in METRICS}, **{f"floor_{k}": r["floor"].get(k) for k in FLOOR},
             "readback_equal": r["readback_equal"],
             **{k: r["inputs"][k] for k in ("frame_ids_sha256", "inputs_sha256", "targets_sha256")},
             "started_utc": r["started_utc"], "written_utc": r["written_utc"], "seconds": r["seconds"], "job": r["job"]}
            for r in records.values()]
    return pd.DataFrame(rows)


def locked_panel_counts(s: Settings) -> pd.DataFrame:
    """The seeded test panels' TP/FP/FN, re-scored from saved heatmaps, against the exported tables.

    .. code-block:: python

        locked_panel_counts(s)["counts_match"].all()
    """
    return _concat([pd.read_csv(p) for p in sorted((run_root(s) / "figures").glob("test_*_panel_counts.csv"))])


def locked_checks(cfg: Mapping[str, Any], s: Settings, plan: Mapping[str, Any], plan_sha256: str,
                protocol_sha256: str | None, lock: Mapping[str, Any] | None,
                records: Mapping[str, Mapping[str, Any]], panels: pd.DataFrame) -> pd.DataFrame:
    """``S7-03`` evidence: the lock, then the test opened and scored after it, on identical inputs, completely exported.

    - The lock: its fingerprint, the run's plan and protocol, pretrained plus every planned arm × seed, each locked
      winner = the ranking recomputed from ``metrics.json`` = ``best.json``, and the ``best`` files unchanged.
    - The inputs: the test frames are the frozen Stage 1 test frames, the frame table is the one recorded when the test
      was opened, and the lock precedes that opening.
    - Each scored model: scored after the lock; the scored files and states are the locked ones; frame IDs, encoder
      inputs and targets equal the reference's and the opened table's; the exported frame identities equal the frame
      table; F1@0.5 and AP recompute from its six Parquet tables.
    - The panels: each seed shows every sealed panel frame with counts equal to the tables.

    .. code-block:: python

        locked_checks(cfg, s, plan, plan_sha, protocol_sha, read_lock(s), locked_records(s), locked_panel_counts(s))
    """
    rows: list[dict[str, Any]] = []
    if lock is None:
        return pd.DataFrame(rows)
    content = lock["content"]
    _row(rows, "lock", "lock_sha256 recomputed from the lock content", lock["lock_sha256"], fingerprint(content))
    _row(rows, "lock", "plan / protocol SHA-256 = the run's", f"{plan_sha256[:16]} / {(protocol_sha256 or '')[:16]}",
         f"{content['plan_sha256'][:16]} / {content['protocol_sha256'][:16]}")
    models = {m["key"]: m for m in content["models"]}
    expected = [REFERENCE] + [model_key(arm, seed) for arm, seed in _runs(s)]
    _row(rows, "lock", "locked models = pretrained + every planned arm x seed", sorted(expected), sorted(models))
    planned = [m["name"] for m in plan["horizon"]["milestones"]]
    for arm, seed in _runs(s):
        m, paths = models.get(model_key(arm, seed)), run_paths(s, arm, seed)
        if m is None:
            continue
        winner = rank_milestones(list(milestone_records(s, arm, seed).values()), planned)["milestone"].iloc[0]
        best = _read_json(paths.best / "best.json")
        _row(rows, m["key"], "locked milestone = ranking recomputed from metrics.json = best.json",
             f"{winner} = {best['milestone']}", m["milestone"], winner == best["milestone"] == m["milestone"])
        _row(rows, m["key"], "best/encoder.pt and best/head.pt unchanged since the lock (file SHA-256)",
             f"{m['encoder_file_sha256'][:16]} / {m['head_file_sha256'][:16]}",
             f"{sha256_file(paths.best / 'encoder.pt')[:16]} / {sha256_file(paths.best / 'head.pt')[:16]}")
    inputs_path = locked_root(s) / "test_inputs.json"
    if not inputs_path.exists():
        return pd.DataFrame(rows)
    opened = _read_json(inputs_path)
    frames_path = locked_root(s) / "test_frames.parquet"
    frames = pd.read_parquet(frames_path)
    frozen = pd.read_csv(Path(cfg["stage1"]["frozen"]) / "frames.csv", usecols=["frame_id", "split"])
    wanted = sorted(frozen.loc[frozen["split"] == TEST, "frame_id"])
    _row(rows, "inputs", "test frames = the frozen Stage 1 test frames", f"{len(wanted)} {fingerprint(wanted)[:16]}",
         f"{len(frames)} {fingerprint(sorted(frames['frame_id']))[:16]}")
    _row(rows, "inputs", "test_frames.parquet = the table recorded when the test was opened",
         opened["frames_file_sha256"][:16], sha256_file(frames_path)[:16])
    _row(rows, "inputs", "the selection was locked under this lock before the test was opened",
         f"lock {lock['lock_sha256'][:16]} at {lock['locked_utc']} < opened",
         f"lock {opened['lock_sha256'][:16]} opened {opened['opened_utc']}",
         opened["lock_sha256"] == lock["lock_sha256"] and _time(lock["locked_utc"]) < _time(opened["opened_utc"]))
    reference = records.get(REFERENCE, {}).get("inputs")
    frame_identity = fingerprint(frames[IDENTITY_COLUMNS].astype(str).values.tolist())
    for key, r in records.items():
        m = models.get(key)
        _row(rows, key, "scored after the lock", f"after {lock['locked_utc']}", r["started_utc"],
             _time(r["started_utc"]) > _time(lock["locked_utc"]) and r["lock_sha256"] == lock["lock_sha256"])
        locked = [m[k] for k in ("milestone", "encoder_state_sha256", "head_sha256", "mean_map_sha256")] if m else None
        found = [r[k] for k in ("milestone", "encoder_state_sha256", "head_sha256", "mean_map_sha256")]
        _row(rows, key, "scored milestone, encoder state, head and mean map = the lock",
             fingerprint(locked)[:16] if locked else "a locked model", fingerprint(found)[:16])
        own = r["inputs"]
        _row(rows, key, "identical test inputs: frame IDs, encoder inputs and targets = pretrained's and the opened "
             "table's", f"{len(frames)} frames, {opened['frame_ids_sha256'][:12]}, "
             f"{(reference or own)['inputs_sha256'][:12]}, {opened['targets_sha256'][:12]}",
             f"{own['frames']} frames, {own['frame_ids_sha256'][:12]}, {own['inputs_sha256'][:12]}, "
             f"{own['targets_sha256'][:12]}")
        tables = read_exports(Path(r["export_dir"]))
        _row(rows, key, "exported frame identities (ID, view, target, plane, label) = test_frames.parquet",
             frame_identity[:16], fingerprint(tables["frames"][IDENTITY_COLUMNS].astype(str).values.tolist())[:16])
        n_bins = sum(k.startswith("references_bin") for k in r["metrics"])
        recomputed = _clean(metrics_from_tables(tables, n_bins=n_bins))
        _row(rows, key, "complete export: six tables; F1@0.5 and AP recomputed from the Parquet = test.json",
             f"F1 {_f(r['metrics']['f1'])}, AP {_f(r['metrics']['ap'])}",
             f"F1 {_f(recomputed['f1'])}, AP {_f(recomputed['ap'])}",
             json.dumps(recomputed, sort_keys=True) == json.dumps(_clean(r["metrics"]), sort_keys=True)
             and Path(r["export_dir"]) == export_dir(s, TEST, r["arm"], r["seed"], r["milestone"]))
    for seed in s.seeds:
        shown = panels[panels["seed"] == seed] if len(panels) else panels
        if not len(shown):
            continue
        expected_rows = sorted((f, k) for f in opened["panel_ids"]
                               for k in [REFERENCE] + [model_key(arm, seed) for arm in s.arms])
        _row(rows, f"panels seed {seed}", "every sealed panel frame x (pretrained + each arm's winner), counts = tables",
             f"{len(expected_rows)} rows", f"{len(shown)} rows, {int(shown['counts_match'].sum())} equal",
             sorted(zip(shown["frame_id"], shown["model"], strict=True)) == expected_rows
             and bool(shown["counts_match"].all()))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------------------------------


def learning_figure(s: Settings, plan: Mapping[str, Any], log: pd.DataFrame, metrics: pd.DataFrame,
                    fits: pd.DataFrame, qa: pd.DataFrame, ranking: pd.DataFrame, figures: Path) -> Path:
    """Learning and selection: SSL loss and teacher entropy versus update, supervised head-fit curves, validation
    F1@0.5 and AP by milestone, arm and seed beside each head's mean-map floor, and the patch-token change.

    .. code-block:: python

        learning_figure(s, plan, ssl_log(s), metrics, fits, qa_change, ranking, OUT / "figures")
    """
    fig, axes = _canvas(2, 3, width=4.0, height=3.2)
    records: list[dict[str, Any]] = []
    line = {seed: SEED_LINES[i % len(SEED_LINES)] for i, seed in enumerate(s.seeds)}
    marker = {seed: SEED_MARKERS[i % len(SEED_MARKERS)] for i, seed in enumerate(s.seeds)}
    milestones = plan["horizon"]["milestones"]
    for ax, column, label in ((axes[0, 0], "loss", "SSL loss (six-pair DINO + KoLeo)"),
                              (axes[0, 1], "teacher_entropy", "teacher target entropy (nats)")):
        for (arm, seed), g in (log.groupby(["arm", "seed"], sort=False) if len(log) else []):
            ax.plot(g["step"] + 1, g[column], color=ARM_COLORS[arm], linestyle=line[seed], linewidth=0.8,
                    label=f"{arm} · seed {seed}")
            records += [{"panel": column, "arm": arm, "seed": seed, "milestone": None, "x": int(e) + 1,
                         "x_unit": "SSL epoch (mean over its updates; full curve in ssl_log.csv)", "value": float(v)}
                        for e, v in g.groupby("epoch")[column].mean().items()]
        for m in milestones:
            ax.axvline(m["update"], color="0.75", linewidth=0.6, linestyle=":")
        ax.set_xlabel("completed SSL update (dotted: milestones)")
        ax.set_ylabel(label)
    ax = axes[0, 2]
    for (arm, seed, milestone), g in fits.groupby(["arm", "seed", "milestone"], sort=False):
        means = g.groupby("epoch")["loss"].mean()
        reference = arm == REFERENCE
        ax.plot(means.index + 1, means.to_numpy(), color=ARM_COLORS[arm],
                linestyle="-" if reference else line[int(seed)], linewidth=1.6 if reference else 1.0,
                marker="*" if reference else ("o" if milestone == milestones[0]["name"] else "s"), markersize=5,
                label=REFERENCE_LABEL if reference else f"{arm} · seed {seed} · {milestone}")
        records += [{"panel": "head_fit", "arm": arm, "seed": seed, "milestone": milestone, "x": int(e) + 1,
                     "x_unit": "probe epoch (mean batch loss)", "value": float(v)} for e, v in means.items()]
    ax.set_xlabel("probe epoch (fresh head per milestone)")
    ax.set_ylabel("eligible-pixel weighted BCE")
    reference = metrics[metrics["arm"] == REFERENCE]
    adapted = metrics[metrics["arm"] != REFERENCE]
    winners = ranking[ranking["selected"]] if len(ranking) else pd.DataFrame(columns=["arm", "seed", "milestone"])
    for ax, metric, label in ((axes[1, 0], "f1", "validation micro-F1@0.5 (primary)"),
                              (axes[1, 1], "ap", "validation ranked AP at 2 px (secondary)")):
        handles = []
        if len(reference):
            r = reference.iloc[0]
            ax.axhline(r[metric], color=ARM_COLORS[REFERENCE], linewidth=1.2)
            ax.axhline(r[f"floor_{metric}"], color=ARM_COLORS[REFERENCE], linewidth=0.9, linestyle=":")
            handles.append(Line2D([], [], color=ARM_COLORS[REFERENCE], linewidth=1.2, label=REFERENCE_LABEL))
            records += [{"panel": metric, "arm": REFERENCE, "seed": None, "milestone": STEP0, "x": 0,
                         "x_unit": "SSL epoch", "value": r[metric], "floor": r[f"floor_{metric}"]}]
        for (arm, seed), g in adapted.groupby(["arm", "seed"], sort=False):
            seed = int(seed)   # the reference row's missing seed makes the column float
            g = g.sort_values("epoch")
            ax.plot(g["epoch"], g[metric], color=ARM_COLORS[arm], linestyle=line[seed],
                    marker=marker[seed], markersize=5, linewidth=1.2)
            ax.plot(g["epoch"], g[f"floor_{metric}"], color=ARM_COLORS[arm], linestyle=":", marker=marker[seed],
                    markersize=4, markerfacecolor="white", linewidth=0.8)
            handles.append(Line2D([], [], color=ARM_COLORS[arm], linestyle=line[seed], marker=marker[seed],
                                  label=f"{arm} · seed {seed}"))
            won = winners[(winners["arm"] == arm) & (winners["seed"] == seed)]
            chosen = g[g["milestone"].isin(won["milestone"])]
            ax.scatter(chosen["epoch"], chosen[metric], s=130, facecolors="none", edgecolors=ARM_COLORS[arm],
                       linewidths=1.2)
            records += [{"panel": metric, "arm": arm, "seed": seed, "milestone": r.milestone, "x": int(r.epoch),
                         "x_unit": "SSL epoch", "value": getattr(r, metric), "floor": getattr(r, f"floor_{metric}"),
                         "update": int(r.update), "selected": r.milestone in set(won["milestone"])}
                        for r in g.itertuples(index=False)]
        handles += [Line2D([], [], color="0.4", linestyle=":", marker="o", markerfacecolor="white",
                           label="each head's mean-map floor (content-free)"),
                    Line2D([], [], color="0.4", linestyle="", marker="o", markersize=10, markerfacecolor="none",
                           label="validation winner (F1, then loss, then earlier)")]
        ax.legend(handles=handles, fontsize=6)
        ax.set_xticks([0] + [m["epoch"] for m in milestones])
        ax.set_xlabel("SSL epoch at the milestone (0: pretrained)")
        ax.set_ylabel(label)
        ax.set_ylim(bottom=0)
    ax = axes[1, 2]
    for (arm, seed), g in (qa[qa["arm"] != REFERENCE].groupby(["arm", "seed"], sort=False) if len(qa) else []):
        seed = int(seed)
        x = g["milestone"].map(_epoch).to_numpy()
        y = g["change_median"].to_numpy()
        ax.errorbar(x, y, yerr=[y - g["change_q25"].to_numpy(), g["change_q75"].to_numpy() - y],
                    color=ARM_COLORS[arm], linestyle=line[seed], marker=marker[seed], markersize=5,
                    capsize=3, linewidth=1.0, label=f"{arm} · seed {seed}")
        records += [{"panel": "patch_change", "arm": arm, "seed": seed, "milestone": r.milestone,
                     "x": _epoch(r.milestone), "x_unit": "SSL epoch", "value": r.change_median,
                     "q25": r.change_q25, "q75": r.change_q75} for r in g.itertuples(index=False)]
    floor = qa[qa["arm"] == REFERENCE] if len(qa) else qa
    if len(floor):
        f = floor.iloc[0]
        ax.text(0.02, 0.98, f"repeatability floor (original encoder repeated):\nmedian {f['floor_median']:.2e}, "
                f"max {f['floor_max']:.2e}, exact zero {int(f['floor_exact_zero'])}/{int(f['frames'])}",
                transform=ax.transAxes, va="top", fontsize=6)
        records.append({"panel": "patch_change", "arm": REFERENCE, "seed": None, "milestone": STEP0, "x": 0,
                        "x_unit": "SSL epoch", "value": f["change_median"], "floor_median": f["floor_median"],
                        "floor_max": f["floor_max"], "floor_exact_zero": int(f["floor_exact_zero"])})
    ax.set_xticks([0] + [m["epoch"] for m in milestones])
    ax.set_xlabel("SSL epoch at the milestone")
    ax.set_ylabel("patch-token change |dZ|/|Z_orig| (median, IQR)")
    ax.set_ylim(bottom=0)
    for ax in axes.flat:
        ax.grid(alpha=0.25, linewidth=0.5)
    for ax in (axes[0, 0], axes[0, 1], axes[0, 2], axes[1, 2]):
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=6)
    fig.suptitle(f"validation · paired · seeds {', '.join(map(str, s.seeds))} · learning and selection (run "
                 f"{s.run_id}; fresh heads on clean nominal validation; training-QA quartets for the patch change)",
                 fontsize=9)
    name = f"validation_paired_seed{'-'.join(map(str, s.seeds))}_allmilestones_aggregate_learning_selection"
    return _save(fig, records, name, figures)


# ---------------------------------------------------------------------------------------------------------------------
# Check rows
# ---------------------------------------------------------------------------------------------------------------------


def _passed(table: pd.DataFrame) -> str:
    return f"{int(table['passed'].sum())}/{len(table)}" if len(table) else "0/0"


def _failed(tables: Mapping[str, pd.DataFrame]) -> list[str]:
    return [name for name, t in tables.items() if len(t) and not t["passed"].all()]


def _status(failed: Sequence[str], missing: Sequence[str]) -> str:
    return "FAIL" if failed else "PENDING" if missing else "PASS"


def s7_01_row(s: Settings, plan: Mapping[str, Any], plan_sha256: str, status: pd.DataFrame,
              tables: Mapping[str, pd.DataFrame], on_gpu: bool) -> CheckRow:
    """``S7-01``: matched inputs, fit budgets and SSL clocks; committed boundaries reproduced after restart.

    .. code-block:: python

        s7_01_row(s, plan, plan_sha, status, {"matched_inputs": matched, ...}, on_gpu)
    """
    restart = tables["restart_checks"]
    new = restart[restart["context"].str.startswith("new process")] if len(restart) else restart
    restarted = sorted({f"{r.arm}/seed{r.seed}" for r in new.itertuples()}) if len(new) else []
    total = plan["horizon"]["total_updates"]
    missing = [f"{r.arm}/seed{r.seed} at update {r.committed_update} of {total}"
               for r in status.itertuples() if not r.complete]
    missing += [f"no restart in a later job yet for {a}/seed{k}" for a, k in _runs(s) if f"{a}/seed{k}" not in restarted]
    if not on_gpu:
        missing.append(f"evidence is not from jobs on {s.gpu_name}")
    committed = ", ".join(f"{r.arm}/seed{r.seed} {r.committed_update}" for r in status.itertuples())
    observed = (f"SSL updates committed: {committed} of {total} each. Matched inputs (seed x cycle x arm) {_passed(tables['matched_inputs'])}; clock "
                f"checks {_passed(tables['clock_checks'])}; fit checks {_passed(tables['fit_checks'])}; boundary "
                f"checks {_passed(restart)}, with a later-job restart for {len(restarted)} of {len(status)} runs.")
    return CheckRow("S7-01", _status(_failed(tables), missing),
                    "For every arm and seed: the arms of a seed share each update's logical IDs, signs and slot "
                    "doses, and each epoch visits every identity once; the logged clock equals the plan and the "
                    "frozen Stage 1 clock; every fresh head has 125 updates in the verified Stage 6 batch order under "
                    "the run protocol; every committed cycle boundary reloads exactly (state digests, next batch, next "
                    "loss without a step, EMA tokens) in the same process and in a later job",
                    observed, {"run_id": s.run_id, "plan_sha256": plan_sha256},
                    [f"reports/stage_07/{n}.csv" for n in ("run_status", *tables)],
                    "; ".join(missing))


def s7_02_row(s: Settings, plan: Mapping[str, Any], status: pd.DataFrame, metrics: pd.DataFrame,
              ranking: pd.DataFrame, tables: Mapping[str, pd.DataFrame], figures: Sequence[Path], on_gpu: bool
              ) -> CheckRow:
    """``S7-02``: each validation winner and its head reconstructed, with F1, AP, floor, patch change and plots.

    .. code-block:: python

        s7_02_row(s, plan, status, metrics, ranking, {"winner_checks": winners, ...}, figures, on_gpu)
    """
    panels = tables["panel_counts"]
    checks = {**tables, "panel_counts": panels.rename(columns={"counts_match": "passed"}) if len(panels) else panels}
    missing = [f"{r.arm}/seed{r.seed} not final" for r in status.itertuples() if not (r.complete and r.best_final)]
    shown = set(zip(panels["seed"], panels["milestone"], strict=True)) if len(panels) else set()
    missing += [f"paired panels seed {k} {m['name']}" for k in s.seeds for m in plan["horizon"]["milestones"]
                if (k, m["name"]) not in shown]
    if not any("aggregate_learning_selection" in p.name for p in figures):
        missing.append("learning-and-selection figure")
    if not on_gpu:
        missing.append(f"evidence is not from jobs on {s.gpu_name}")
    winners = ranking[ranking["selected"]] if len(ranking) else ranking
    lines = [f"{r.arm}/seed{r.seed}: {r.milestone} (update {r.update}) F1 {_f(r.f1)} [floor {_f(r.floor_f1)}], AP "
             f"{_f(r.ap)} [floor {_f(r.floor_ap)}]" for r in winners.itertuples()]
    reference = metrics[metrics["arm"] == REFERENCE] if len(metrics) else metrics
    if len(reference):
        r = reference.iloc[0]
        lines.insert(0, f"pretrained: F1 {_f(r['f1'])} [floor {_f(r['floor_f1'])}], AP {_f(r['ap'])} "
                        f"[floor {_f(r['floor_ap'])}]")
    observed = (f"{'; '.join(lines) or 'no milestone evaluated yet'}. Winner reconstruction "
                f"{_passed(tables['winner_checks'])}; snapshot reload/readback {_passed(tables['reload_checks'])}; "
                f"panel counts equal to the tables {_passed(checks['panel_counts'])}; {len(figures)} figures.")
    return CheckRow("S7-02", _status(_failed(checks), missing),
                    "For every arm and seed: the ranking recomputed from the saved milestone metrics names best; "
                    "best/encoder.pt and best/head.pt equal the winner's EMA snapshot and fresh head (file and state "
                    "digests, reloaded on CPU); every milestone's F1@0.5 and AP recompute from its Parquet exports; "
                    "each head's mean-map floor and the patch-token change are saved; the reloaded snapshot "
                    "reproduces the live teacher's features; the paired validation panels and the learning-and-"
                    "selection plot exist",
                    observed, {"run_id": s.run_id},
                    [f"reports/stage_07/{n}.csv" for n in ("milestone_metrics", "ranking", *tables)]
                    + [f"reports/stage_07/figures/{p.name}" for p in figures if "aggregate" in p.name],
                    "; ".join(missing))


S7_03_EXPECTED = ("selection_lock.json (every run's validation winner, the step-0 reference, arm choices, decoding "
                  "settings, plan and protocol) is written before the test is opened and before the first test score; "
                  "the test frames are the frozen Stage 1 test frames; every locked model is scored with its locked "
                  "encoder, head and mean map on identical clean test inputs (frame IDs, encoder-input and target "
                  "digests); its six Parquet tables are complete and recompute F1@0.5 and AP; the seeded test panels "
                  "show pretrained plus each arm's winner per seed with counts equal to the tables")


def s7_03_row(s: Settings, lock: Mapping[str, Any] | None, tables: Mapping[str, pd.DataFrame], on_gpu: bool
              ) -> CheckRow:
    """``S7-03``: the selection lock preceded the test, identical test inputs, and the complete test export.

    .. code-block:: python

        s7_03_row(s, read_lock(s), {"test_checks": checks, "test_metrics": metrics, ...}, on_gpu)
    """
    checks, metrics, panels = tables["test_checks"], tables["test_metrics"], tables["test_panel_counts"]
    expected = [REFERENCE] + [model_key(arm, seed) for arm, seed in _runs(s)]
    missing = []
    if lock is None:
        missing.append("no selection lock: submit locked_test after every run is final")
    elif not (locked_root(s) / "test_inputs.json").exists():
        missing.append("the test has not been opened")
    else:
        scored = set(metrics["key"]) if len(metrics) else set()
        missing += [f"{k} not scored on the test" for k in expected if k not in scored]
        shown = set(panels["seed"]) if len(panels) else set()
        missing += [f"seeded test panels of seed {k}" for k in s.seeds if k not in shown]
    if not on_gpu:
        missing.append(f"evidence is not from jobs on {s.gpu_name}")
    lines = [f"{r.key}: {r.milestone} F1 {_f(r.f1)} [floor {_f(r.floor_f1)}], AP {_f(r.ap)} [floor {_f(r.floor_ap)}]"
             for r in metrics.itertuples()] if len(metrics) else []
    named = {"test_checks": checks,
             "test_panel_counts": panels.rename(columns={"counts_match": "passed"}) if len(panels) else panels}
    observed = (f"lock {lock['lock_sha256'][:12]} at {lock['locked_utc']}; " if lock else "no selection lock; ") + (
        f"clean test ({int(metrics['frames'].iloc[0])} frames): {'; '.join(lines)}. " if lines else
        "no test score. ") + (f"Lock, input and export checks {_passed(checks)}; test panel counts equal to the tables "
                              f"{_passed(named['test_panel_counts'])}.")
    return CheckRow("S7-03", _status(_failed(named), missing), S7_03_EXPECTED, observed,
                    {"run_id": s.run_id, "lock_sha256": lock["lock_sha256"] if lock else None},
                    [f"reports/stage_07/{n}.csv" for n in ("selection_lock", "test_metrics", "test_checks",
                                                          "test_panel_counts")]
                    + ["reports/stage_07/run/selection_lock.json", "reports/stage_07/run/locked_test/"],
                    "; ".join(missing))


# ---------------------------------------------------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------------------------------------------------


def write_report(cfg: Mapping[str, Any], s: Settings, reports: Path = REPORTS, log: Callable[[str], None] = print
                 ) -> list[CheckRow]:
    """Rebuild ``reports/stage_07/`` from the saved run (read-only, CPU) and return the check rows.

    .. code-block:: python

        rows = write_report(cfg, settings(cfg))
    """
    out = reports / "stage_07"
    out.mkdir(parents=True, exist_ok=True)
    # Every report file is rewritten by this call: nothing from an earlier call can pass as this job's evidence.
    for path in out.glob("*.csv"):
        path.unlink()
    for name in ("figures", "run"):
        shutil.rmtree(out / name, ignore_errors=True)
    root = run_root(s)
    if not (root / "run_plan.json").exists():
        rows = [CheckRow(i, "PENDING", "the run's evidence", f"no run plan at {root}", {"run_id": s.run_id}, [],
                         "run pilot_plan or run_one_cycle first") for i in ("S7-01", "S7-02", "S7-03")]
        write_stage_report(reports, STAGE, TITLE, rows, {"run_id": s.run_id, "run_root": str(root)})
        return rows
    stored = _read_json(root / "run_plan.json")
    plan = stored["plan"]
    frozen = _read_json(Path(cfg["stage1"]["frozen"]) / "plan.json")["clock"]
    baseline_file = root / "baseline" / "baseline.json"
    baseline = _read_json(baseline_file) if baseline_file.exists() else None
    protocol_file = root / "probe_protocol.json"
    protocol_sha = _read_json(protocol_file)["protocol_sha256"] if protocol_file.exists() else None
    stage6_fit = pd.read_csv(s.baseline_dir / "head_fit.csv")

    status = run_status(s, plan)
    metrics = milestone_metrics(s, baseline)
    ranking = _concat([pd.read_csv(run_paths(s, a, k).ranking) for a, k in _runs(s)
                       if run_paths(s, a, k).ranking.exists()])
    qa_change, qa_similarity = qa_tables(s)
    log_table, fits, jobs = ssl_log(s), head_fit(s, baseline, stage6_fit), job_table(s)
    s1 = {"matched_inputs": matched_inputs(s, plan), "clock_checks": clock_checks(cfg, s, stored, frozen),
          "fit_checks": fit_checks(s, plan, stage6_fit, protocol_sha, baseline), "restart_checks": restart_checks(s)}
    s2 = {"winner_checks": winner_checks(cfg, s, plan, baseline), "reload_checks": reload_checks(s),
          "panel_counts": panel_counts(s)}
    lock, records, test_panels = read_lock(s), locked_records(s), locked_panel_counts(s)
    s3 = {"selection_lock": lock_table(lock), "test_metrics": locked_metrics(records),
          "test_checks": locked_checks(cfg, s, plan, stored["plan_sha256"], protocol_sha, lock, records, test_panels),
          "test_panel_counts": test_panels}
    tables = {"run_status": status, "milestone_metrics": metrics, "ranking": ranking, **s1, "head_fit": fits, **s2,
              "qa_change_summary": qa_change, "qa_similarity_summary": qa_similarity, "ssl_log": log_table,
              "jobs": jobs, "run_files": run_files(s), **s3}
    for name in TABLES:
        save_table(name, tables[name], out)
    copy_run_records(s, out / "run")
    figures = []
    if len(metrics):
        figures.append(learning_figure(s, plan, log_table, metrics, fits, qa_change, ranking, out / "figures"))
    for source in sorted((root / "figures").glob("*")):
        (out / "figures").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, out / "figures" / source.name)
        if source.suffix == ".png":
            figures.append(out / "figures" / source.name)
    on_gpu = bool(len(jobs)) and bool((jobs["device"].str.startswith("cuda") & (jobs["gpu"] == s.gpu_name)).all())
    rows = [s7_01_row(s, plan, stored["plan_sha256"], status, s1, on_gpu),
            s7_02_row(s, plan, status, metrics, ranking, s2, figures, on_gpu), s7_03_row(s, lock, s3, on_gpu)]
    if not status["complete"].all():
        next_action = "resume the runs that are not complete (sbatch slurm/stage07_pilot.sbatch resume)"
    elif rows[2].status != "PASS":
        next_action = ("sbatch slurm/stage07_pilot.sbatch locked_test: locks the selection, then opens and scores the "
                       "test split once")
    else:
        next_action = "Stage 8: review the saved run on the CPU (review_saved_run); the test split stays locked"
    sources = {name: sha256_file(PROJECT_ROOT / "src" / "dinoexplora_pilot" / name) for name in SOURCES}
    write_stage_report(reports, STAGE, TITLE, rows, _clean({
        "run_id": s.run_id, "run_root": str(root), "plan_sha256": stored["plan_sha256"],
        "protocol_sha256": protocol_sha, "baseline": baseline_identity(baseline) if baseline else None,
        "departures": list(DEPARTURES), "tables": [f"reports/stage_07/{n}.csv" for n in TABLES],
        "figures": [str(p.relative_to(reports.parent)) if p.is_relative_to(reports.parent) else str(p)
                    for p in figures],
        "winners": ranking[ranking["selected"]].to_dict("records") if len(ranking) else [],
        "selection_lock": {k: lock[k] for k in ("lock_sha256", "locked_utc", "job")} if lock else None,
        "test": s3["test_metrics"].to_dict("records"),
        "jobs": jobs.to_dict("records"), "estimate": stored.get("estimate"), "next_action": next_action,
        "sources_sha256": sources}))
    for row in rows:
        log(f"{row.id} {row.status}: {row.observed}" + (f" [{row.notes}]" if row.notes else ""))
    return rows
