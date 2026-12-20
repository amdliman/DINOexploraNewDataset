"""The V4 workflow: population -> inputs -> run manifest -> benchmark -> SSL -> evaluation -> decision -> report.

Every stage is resumable: sealed ledger units are skipped, SSL trajectories resume from their checkpoints, and a
wall-time stop (:class:`~dinoexplora_pilot.v4.common.WalltimeStop`) exits with code 75 so the batch script can
continue the same run in a follow-up job. The run manifest is written once, before any scoring, and never changes.

.. code-block:: python

    status = run("configs/pilot_v4.yaml", "production", "v4-r1")
"""

import multiprocessing
import os
import platform
import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from dinoexplora_pilot.v4 import represent as R
from dinoexplora_pilot.v4.common import (
    WALLTIME_EXIT,
    Deadline,
    Ledger,
    Progress,
    Roots,
    V4Error,
    WalltimeStop,
    code_digest,
    fingerprint,
    git_state,
    load_v4_config,
    log,
    read_json,
    require,
    scientific_config,
    sha256_file,
    utc_now,
    v1_config,
    v4_roots,
    write_csv,
    write_json,
    write_npz,
    write_parquet,
)

EVAL_CODE = ("v4/evaluate.py", "v4/head.py", "v4/represent.py", "v4/metrics.py", "v3/readout.py", "detection.py",
             "probe_targets.py", "probe.py", "v4/population.py", "v4/sampler.py", "counting.py", "views.py")


@dataclass
class Context:
    """Everything the stages share (see :func:`build_context`).

    .. code-block:: python

        ctx = build_context(cfg, "v4-r1")
    """

    cfg: dict[str, Any]
    v1: dict[str, Any]
    roots: Roots
    run_id: str
    run_dir: Path
    runs_dir: Path
    ledger: Ledger
    progress: Progress
    deadline: Deadline
    device: torch.device
    pop: Any = None
    views_digest: str = ""
    train_windows: np.ndarray | None = None
    dev_windows: dict[str, np.ndarray] = field(default_factory=dict)
    train_rows: dict[str, pd.DataFrame] = field(default_factory=dict)
    dev_rows: dict[str, dict[str, pd.DataFrame]] = field(default_factory=dict)
    train_refs: list[dict[str, np.ndarray]] = field(default_factory=list)
    dev_refs: dict[str, list[dict[str, np.ndarray]]] = field(default_factory=dict)
    dev_alpha: dict[str, list[float]] = field(default_factory=dict)
    targets: dict[str, Any] = field(default_factory=dict)
    panel_frames: dict[str, list[str]] = field(default_factory=dict)
    head_start: Any = None
    train_frame_targets: pd.DataFrame | None = None
    dev_frame_targets: pd.DataFrame | None = None
    shift_frames: list[int] = field(default_factory=list)
    overlay_frames: list[int] = field(default_factory=list)
    eval_identity: str = ""
    planned: list[str] = field(default_factory=list)
    stages_done: list[str] = field(default_factory=list)

    def completed(self) -> list[str]:
        """Finished preparation stages of this process plus every sealed ledger unit (progress summary).

        .. code-block:: python

            ctx.progress.update(ctx.completed(), ctx.planned, "eval/M0")
        """
        return [*self.stages_done, *self.ledger.completed()]


def build_context(cfg: dict[str, Any], run_id: str) -> Context:
    """Roots, run folders, ledger, progress file, wall-time budget and device.

    .. code-block:: python

        ctx = build_context(load_v4_config(), "v4-r1")
    """
    roots = v4_roots(cfg)
    run_dir = roots.guard(roots.reports / run_id)
    runs_dir = roots.guard(roots.runs / run_id)
    for d in (run_dir, runs_dir):
        d.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ctx = Context(cfg, v1_config(cfg), roots, run_id, run_dir, runs_dir, Ledger(runs_dir / "units", roots),
                  Progress(run_dir / "PROGRESS.md", roots, run_id), Deadline.from_env(), device)
    from dinoexplora_pilot.v4.train import encoder_names, plan

    ctx.planned = (["population", "inputs", "manifest", "benchmark"] + [s.key for s in plan(cfg)]
                   + [f"eval/{e}" for e in encoder_names(cfg)] + ["decision", "report"])
    return ctx


# ---------------------------------------------------------------------------------------------------------------------
# Population and inputs
# ---------------------------------------------------------------------------------------------------------------------


def positive_references(labels: Mapping[tuple[str, str], Any]) -> tuple[dict[tuple[str, str], Any], pd.DataFrame]:
    """Keep accepted A7 centers with positive finite ``I_G`` (the potential-derived proxy); count the rest.

    .. code-block:: python

        labels, excluded = positive_references(pop.labels)
    """
    from dinoexplora_pilot.v4.population import Reference

    out, rows = {}, []
    for key, ref in labels.items():
        ig = ref.peaks.I_G.to_numpy(float)
        ok = np.isfinite(ig) & (ig > 0)
        peaks = ref.peaks if "z" in ref.peaks else ref.peaks.assign(z=np.nan)
        out[key] = Reference(peaks[ok].reset_index(drop=True), ref.ignore, ref.alpha_eff, ref.digest)
        if (~ok).any():
            rows.append({"condition": key[0], "frame_id": key[1], "excluded": int((~ok).sum()), "kept": int(ok.sum())})
    return out, pd.DataFrame(rows, columns=["condition", "frame_id", "excluded", "kept"])


def stage_population(ctx: Context, check: bool) -> None:
    """Open the population (synthetic for ``--check``), verify isolation, reconcile the archive crystals.

    .. code-block:: python

        stage_population(ctx, check=False)
    """
    from dinoexplora_pilot.v4 import population as P

    cfg = ctx.cfg
    if check:
        from dinoexplora_pilot.v4.fixtures import synthetic_population

        pop = synthetic_population(cfg)
        cond_dir = str(Path(cfg["paths"]["project"]) / "configs" / "conditions")
        checks = P.verify_same_field(pop.views, cond_dir)
        dev_group = pd.concat([pop.challenge["clean"], *[pop.challenge[r] for r in P.OPTICS]], ignore_index=True)
        P.verify_same_field(dev_group, cond_dir)
        archive = pd.DataFrame([{"uuid": u, "match": "not checked (synthetic fixture)"}
                                for u in cfg["population"]["friend_archive_uuids"][:3]])
    else:
        pop = P.open_population(cfg, ctx.v1, ctx.roots, ctx.run_dir, generate=torch.cuda.is_available())
        checks = pd.read_csv(ctx.run_dir / "checks" / "same_field_training.csv")
        archive = P.reconcile_archive(cfg, pop.train, pop.dev)
    # Isolation: disjoint families and specimens, no development row in any SSL view.
    require(set(pop.train.family_id).isdisjoint(pop.dev.family_id), "LEAKAGE: family in both roles")
    require(set(pop.views.logical_id) <= set(pop.train.frame_id), "LEAKAGE: an SSL view outside the training frames")
    require(set(pop.views.family_id) <= set(pop.train.family_id), "LEAKAGE: an SSL view of a development family")
    pop.labels, excluded = positive_references(pop.labels)
    ctx.pop = pop
    ctx.views_digest = fingerprint(pop.views[["view_id", "file_sha256", "field_sha256", "targets_sha256"]]
                                   .astype(str).values.tolist())
    write_csv(ctx.run_dir / "checks" / "same_field_ssl_views.csv", checks, ctx.roots)
    write_csv(ctx.run_dir / "tables" / "archive_reconciliation.csv", archive, ctx.roots)
    write_csv(ctx.run_dir / "tables" / "excluded_references.csv", excluded, ctx.roots)
    write_parquet(ctx.run_dir / "inputs" / "train_frames.parquet", pop.train.drop(columns=["spots_json"],
                                                                                  errors="ignore"), ctx.roots)
    write_parquet(ctx.run_dir / "inputs" / "dev_frames.parquet", pop.dev, ctx.roots)
    log(f"population: {len(pop.train)} training / {len(pop.dev)} development frames, {len(pop.views)} SSL views, "
        f"{int(excluded.excluded.sum()) if len(excluded) else 0} nonpositive references excluded")


def _physics_rows(task: tuple[list[dict[str, Any]], list[Any], float, str]) -> list[dict[str, Any]]:
    """Worker: physics of the frames of one stack file (whole file read once)."""
    views, refs, fraction, kind = task
    if kind == "synthetic":
        from dinoexplora_pilot.v4.fixtures import SyntheticSource

        source: Any = SyntheticSource()
    else:
        from dinoexplora_pilot.v4.population import StackSource

        source = StackSource(1e9)
    out = []
    for view, peaks in zip(views, refs, strict=True):
        meas, pots, probe = source.physics(view)
        out.append(R.frame_physics(meas, pots, probe, float(view["semiangle_effective_mrad"]), peaks, fraction))
    return out


def _windows(ctx: Context, rows: pd.DataFrame, condition: str) -> np.ndarray:
    """Model-input log windows of one frame set and condition (clean, or one exact count at the p10 dose with a key
    of (condition, frame) shared by every encoder)."""
    from dinoexplora_pilot.counting import count_frame, dose_quantile
    from dinoexplora_pilot.v4.sampler import log_window_np
    from dinoexplora_pilot.views import stream_rng

    ev = ctx.cfg["evaluation"]
    low, high = ctx.cfg["ssl"]["dose_range"]
    dose = dose_quantile(float(low), float(high), float(ev["dose_quantile"]))
    out = np.empty((len(rows), 256, 256), np.float32)
    for i, view in enumerate(rows.to_dict("records")):
        clean, probe_sum = ctx.pop.source.plane(view)
        if condition == "clean":
            out[i] = log_window_np(clean)
        else:
            rng = stream_rng("evaluation", int(ev["count_seed"]), 0, condition, view["logical_id"])
            out[i] = log_window_np(count_frame(clean, probe_sum, dose, rng))
    return out


def stage_inputs(ctx: Context, check: bool) -> None:
    """Physical targets, windows, probe rows, reference payloads, head targets and the fixed subsets.

    .. code-block:: python

        stage_inputs(ctx, check=False)
    """
    from dinoexplora_pilot.v4.head import build_targets, canonical_head

    cfg, pop = ctx.cfg, ctx.pop
    rep = cfg["representation"]
    inputs = ctx.runs_dir / "inputs"
    started = time.time()
    # Physics per frame (clean nominal views), one task per stack file.
    clean_train = pop.views[pop.views.role == "baseline"].set_index("logical_id").loc[pop.train.frame_id]
    clean_dev = pop.challenge["clean"].set_index("logical_id").loc[pop.dev.frame_id]
    frames_all = pd.concat([clean_train.reset_index().assign(cond="train"),
                            clean_dev.reset_index().assign(cond="clean")], ignore_index=True)
    tasks, order = [], []
    for _, part in frames_all.groupby("path", sort=True):
        tasks.append((part.to_dict("records"), [pop.labels[(c, f)].peaks for c, f in zip(part.cond, part.logical_id,
                                                                                        strict=True)],
                      float(rep["strong_fraction"]), "synthetic" if check else "real"))
        order += part.logical_id.tolist()
    workers = int(cfg["evaluation"]["workers"])
    if workers > 1 and not check:
        # Spawned workers: CUDA is already initialized in this process by the challenge generator.
        with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            results = [r for part in pool.map(_physics_rows, tasks) for r in part]
    else:
        results = [r for t in tasks for r in _physics_rows(t)]
    phys = dict(zip(order, results, strict=True))
    log(f"inputs: physics of {len(phys)} frames in {time.time() - started:.0f} s")
    # Windows: clean training inputs and every development condition (cached as float32 arrays).
    ctx.train_windows = _cached(ctx, inputs / "windows_train_clean.npy", lambda: _windows(ctx, clean_train.reset_index(),
                                                                                         "clean"))
    for cond in cfg["evaluation"]["conditions"]:
        rows = pop.challenge[cond].set_index("logical_id").loc[pop.dev.frame_id].reset_index()
        ctx.dev_windows[cond] = _cached(ctx, inputs / f"windows_dev_{cond}.npy", lambda r=rows, c=cond: _windows(ctx, r, c))
        ctx.dev_alpha[cond] = rows.semiangle_effective_mrad.astype(float).tolist()
    log(f"inputs: windows ready ({time.time() - started:.0f} s)")
    # Probe rows (identical for every encoder); brightness from each condition's own input.
    train_refs = {f: pop.labels[("train", f)] for f in pop.train.frame_id}
    ctx.train_rows = R.probe_rows(pop.train, train_refs, phys, cfg)
    for name in ("A", "B"):
        ctx.train_rows[name]["brightness"] = R.add_brightness(ctx.train_rows[name], ctx.train_windows)
    dev_refs_clean = {f: pop.labels[("clean", f)] for f in pop.dev.frame_id}
    base_rows = R.probe_rows(pop.dev, dev_refs_clean, phys, cfg)
    for cond in ("clean", "nominal_counted"):
        ctx.dev_rows[cond] = {k: v.assign(brightness=R.add_brightness(v, ctx.dev_windows[cond]).to_numpy())
                              for k, v in base_rows.items()}
    edges = rep["overlap_edges"]
    ctx.train_refs = [_payload(train_refs[f], phys[f], edges) for f in pop.train.frame_id]
    for cond in cfg["evaluation"]["conditions"]:
        key = cond if cond not in ("clean", "nominal_counted") else "clean"
        ctx.dev_refs[cond] = [_payload(pop.labels[(key if key != "clean" else "clean", f)], phys[f], edges)
                              for f in pop.dev.frame_id]
    ctx.train_frame_targets = _frame_targets(pop.train, phys)
    ctx.dev_frame_targets = _frame_targets(pop.dev, phys)
    # Head targets per label budget (training families only) and the shared keyed start.
    ctx.panel_frames = {"21": pop.train.frame_id.tolist()}
    for panel, fams in pop.panels.items():
        ctx.panel_frames[panel] = pop.train[pop.train.family_id.isin(fams)].frame_id.tolist()
    ctx.targets = {p: build_targets(ids, train_refs, float(cfg["head"]["support_px"]))
                   for p, ids in ctx.panel_frames.items()}
    ctx.head_start = canonical_head(cfg)
    # Fixed subsets: shift check (each family x angle at the configured depth) and overlay frames.
    depth = int(cfg["evaluation"]["shift"]["depth_A"])
    at = pop.dev[pop.dev.depth_A == depth]
    ctx.shift_frames = at.groupby(["family_id", "nominal_alpha_mrad"]).head(1).index.tolist()
    first = min(pop.dev.family_id.unique())
    od = int(cfg["evaluation"]["overlay"]["depth_A"])
    ctx.overlay_frames = pop.dev[(pop.dev.family_id == first) & (pop.dev.depth_A == od)].index.tolist()
    require(ctx.shift_frames and ctx.overlay_frames, "empty fixed evaluation subsets")
    digest = fingerprint({"windows": [sha256_file(inputs / f"windows_dev_{c}.npy") for c in
                                      cfg["evaluation"]["conditions"]] + [sha256_file(inputs /
                                                                                     "windows_train_clean.npy")],
                          "rows": {k: fingerprint(v.round(9).astype(str).values.tolist())
                                   for k, v in ctx.train_rows.items()},
                          "refs": fingerprint([[r["rc"].round(6).tolist(), r["a"].round(9).tolist()]
                                               for r in ctx.train_refs])})
    sci = scientific_config(cfg)
    ctx.eval_identity = fingerprint({"inputs": digest, "head": sci["head"], "evaluation": sci["evaluation"],
                                     "representation": sci["representation"], "code": code_digest(EVAL_CODE),
                                     "detector_optimizer": ctx.v1["detector"]["optimizer"]})
    for name, rows in ctx.train_rows.items():
        write_parquet(ctx.run_dir / "inputs" / f"probe_rows_train_{name}.parquet", rows, ctx.roots)
    for name, rows in ctx.dev_rows["clean"].items():
        write_parquet(ctx.run_dir / "inputs" / f"probe_rows_dev_{name}.parquet", rows, ctx.roots)
    write_parquet(ctx.run_dir / "inputs" / "frame_targets_dev.parquet", ctx.dev_frame_targets, ctx.roots)
    write_parquet(ctx.run_dir / "inputs" / "frame_targets_train.parquet", ctx.train_frame_targets, ctx.roots)
    overlay = []
    for cond in cfg["evaluation"]["overlay"]["conditions"]:
        for i in ctx.overlay_frames:
            r = ctx.dev_refs[cond][i]
            overlay.append({"condition": cond, "frame": i, "frame_id": pop.dev.frame_id.iloc[i],
                            "ref_rc": r["rc"].tolist(), "ref_a": r["a"].tolist()})
    write_parquet(ctx.run_dir / "inputs" / "overlay_references.parquet", pd.DataFrame(overlay), ctx.roots)
    write_npz(ctx.run_dir / "inputs" / "overlay_windows.npz",
              {c: ctx.dev_windows[c][ctx.overlay_frames] for c in cfg["evaluation"]["overlay"]["conditions"]},
              ctx.roots)
    log(f"inputs: complete in {time.time() - started:.0f} s ({len(ctx.train_rows['A'])} / {len(ctx.train_rows['B'])} "
        f"training probe rows)")


def _payload(ref: Any, phys: Mapping[str, Any], edges: Sequence[float]) -> dict[str, np.ndarray]:
    from dinoexplora_pilot.v4.evaluate import ref_payload

    return ref_payload(ref, phys, edges)


def _frame_targets(frames: pd.DataFrame, phys: Mapping[str, Mapping[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame({"frame_id": frames.frame_id.to_numpy(), "thickness": frames.depth_A.to_numpy(float),
                         "scattered_fraction": [phys[f]["scattered_fraction"] for f in frames.frame_id],
                         "kinematic_agreement": [phys[f]["kinematic_agreement"] for f in frames.frame_id]})


def _cached(ctx: Context, path: Path, build: Any) -> np.ndarray:
    """Load a cached array (verified against its digest record) or build and cache it."""
    record = path.with_suffix(".json")
    if path.exists() and record.exists() and read_json(record)["sha256"] == sha256_file(path):
        return np.load(path)
    array = build()
    ctx.roots.guard(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, array)
    os.replace(tmp, path)
    write_json(record, {"sha256": sha256_file(path), "shape": list(array.shape), "created_utc": utc_now()},
               ctx.roots)
    return array


# ---------------------------------------------------------------------------------------------------------------------
# Manifest, benchmark, training, evaluation, decision
# ---------------------------------------------------------------------------------------------------------------------


def environment() -> dict[str, Any]:
    """Versions of the software stack and the device.

    .. code-block:: python

        environment()["torch"]
    """
    import numpy
    import scipy
    import sklearn

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"
    return {"python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
            "numpy": numpy.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__, "gpu": gpu,
            "host": platform.node(), "slurm_job": os.environ.get("SLURM_JOB_ID", "")}


def stage_manifest(ctx: Context, check: bool) -> None:
    """Write the run manifest once, before any scoring; later invocations verify it is unchanged.

    .. code-block:: python

        stage_manifest(ctx, check=False)
    """
    from dinoexplora_pilot.v4.train import encoder_names, plan

    cfg = ctx.cfg
    path = ctx.run_dir / "run_manifest.json"
    matrix = [{"encoder": e, "panel": p, "condition": c} for e in encoder_names(cfg)
              for p in ["21", *cfg["head"]["panels"]] for c in cfg["evaluation"]["conditions"]]
    body = {"run_id": ctx.run_id, "profile": cfg["profile"], "check": check,
            "config_sha256": fingerprint(scientific_config(cfg)), "v1_config_sha256": cfg["paths"]["v1_config_sha256"],
            "backbone": {"weights": ctx.v1["backbone"]["weights"], "sha256": ctx.v1["backbone"]["weights_sha256"]},
            "population": {"train_frames_sha256": fingerprint(ctx.pop.train.frame_id.tolist()),
                           "dev_frames_sha256": fingerprint(ctx.pop.dev.frame_id.tolist()),
                           "train_families": sorted(ctx.pop.train.family_id.unique()),
                           "dev_families": sorted(ctx.pop.dev.family_id.unique()),
                           "ssl_views_sha256": ctx.views_digest, "identity": ctx.pop.identity},
            "panels": ctx.pop.panels, "seeds": cfg["ssl"]["seeds"], "head_seed": cfg["head"]["seed"],
            "trajectories": [s.key for s in plan(cfg)], "encoders": encoder_names(cfg), "matrix_cells": len(matrix),
            "matrix": matrix, "thresholds": cfg["decision"], "evaluation": cfg["evaluation"],
            "exclusions": {"references": "accepted A7 centers with nonpositive or nonfinite I_G "
                                         "(tables/excluded_references.csv)",
                           "frames": "both-empty frames are excluded from S and counted; zero-mass nonempty lists "
                                     "are flagged"},
            "eval_identity": ctx.eval_identity}
    if path.exists():
        saved = read_json(path)
        same = {k: v for k, v in saved.items() if k not in ("written_utc", "git", "environment")}
        require(fingerprint(same) == fingerprint(body), f"{path}: the run manifest differs from this invocation's "
                                                        "plan; start a new run ID")
        return
    write_json(path, body | {"written_utc": utc_now(), "git": git_state(), "environment": environment()}, ctx.roots)
    log(f"manifest: {len(matrix)} matrix cells written before scoring")


def stage_benchmark(ctx: Context) -> None:
    """A disposable 3-update SSL benchmark (nothing saved but the timing record) and resource projection.

    .. code-block:: python

        stage_benchmark(ctx)
    """
    from dinoexplora_pilot.backbone import build_backbone
    from dinoexplora_pilot.ssl import build_schedules
    from dinoexplora_pilot.v4.model import build_model, build_optimizer
    from dinoexplora_pilot.v4.sampler import V4Sampler
    from dinoexplora_pilot.v4.train import V4Trainer, encoder_names, plan

    path = ctx.run_dir / "benchmark.json"
    if path.exists():
        return
    cfg, ssl = ctx.cfg, ctx.cfg["ssl"]
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    model = build_model(cfg, ctx.v1, 99, True, ctx.device)
    optimizer = build_optimizer(model, ctx.v1["model"]["optim"], float(ssl["patch_embed_lr_ratio"]))
    pretrained, _ = build_backbone(ctx.v1["backbone"], ctx.device)
    trainer = V4Trainer(model, optimizer, build_schedules(ctx.v1["model"], int(ssl["updates"]), int(ssl["batch"])),
                        cfg, ctx.v1, ssl["arms"]["M1"], ctx.device, pretrained)
    trainer.anchor = pretrained
    sampler = V4Sampler(ctx.pop.views, "physical", 99, int(ssl["batch"]), ssl["dose_range"], ctx.pop.source,
                        float(ssl["mask_ratio"]))
    t0 = time.time()
    batches = [sampler.batch(i) for i in range(3)]
    load = (time.time() - t0) / 3
    times = []
    for b in batches:
        trainer.update_index = int(ssl["gram_from"])    # time the most expensive update (Gram active)
        t = time.time()
        trainer.step(b, audit=False)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        times.append(time.time() - t)
    step = float(np.median(times[1:])) if len(times) > 1 else times[0]
    workers = max(int(ssl["workers"]), 1)
    per_update = max(step, load / workers)
    n_updates = sum(s.stop - (int(ssl["fork_after"]) if s.start == "fork" else 0) for s in plan(cfg))
    record = {"seconds_per_update_compute": step, "seconds_per_batch_loading_one_worker": load,
              "loader_workers": workers, "projected_seconds_per_update": per_update, "ssl_updates_total": n_updates,
              "projected_ssl_hours": n_updates * per_update / 3600, "encoders": len(encoder_names(cfg)),
              "peak_gpu_memory_gb": torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0,
              "checkpoint_gb_estimate": 0.75, "measured_utc": utc_now(), "device": str(ctx.device)}
    write_json(path, record, ctx.roots)
    del model, optimizer, pretrained, trainer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    log(f"benchmark: {per_update:.2f} s/update -> SSL ~{record['projected_ssl_hours']:.2f} h for {n_updates} updates, "
        f"peak {record['peak_gpu_memory_gb']:.1f} GB")


def stage_ssl(ctx: Context) -> None:
    """Every SSL trajectory in plan order (resumable).

    .. code-block:: python

        stage_ssl(ctx)
    """
    from dinoexplora_pilot.v4.train import plan, train_trajectory

    for spec in plan(ctx.cfg):
        ctx.progress.update(ctx.completed(), ctx.planned, spec.key)
        train_trajectory(ctx, spec)


def stage_eval(ctx: Context) -> None:
    """Evaluate every encoder (resumable per encoder and per head).

    .. code-block:: python

        stage_eval(ctx)
    """
    from dinoexplora_pilot.v4.evaluate import evaluate_encoder
    from dinoexplora_pilot.v4.train import encoder_names

    workers = int(ctx.cfg["evaluation"]["workers"])
    pool = ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) if workers > 1 else None
    try:
        for name in encoder_names(ctx.cfg):
            ctx.progress.update(ctx.completed(), ctx.planned, f"eval/{name}")
            ctx.deadline.require(900, f"evaluation of {name}")
            evaluate_encoder(ctx, name, pool)
    finally:
        if pool is not None:
            pool.shutdown()


def stage_decision(cfg: Mapping[str, Any], run_dir: Path, runs_dir: Path, roots: Roots) -> dict[str, Any]:
    """Aggregate saved per-frame evidence into the decision tables (reads files only; never trains).

    .. code-block:: python

        decision = stage_decision(cfg, run_dir, runs_dir, roots)
    """
    from dinoexplora_pilot.v4.decision import decide
    from dinoexplora_pilot.v4.train import encoder_names

    dev = pd.read_parquet(run_dir / "inputs" / "dev_frames.parquet")
    scores, preds, probes, shifts, events = [], [], [], [], {}
    for name in encoder_names(cfg):
        folder = runs_dir / "eval" / name
        if not (folder / "eval.json").exists():
            continue
        scores.append(pd.read_parquet(folder / "frame_scores.parquet"))
        preds.append(pd.read_parquet(folder / "probe_predictions.parquet"))
        probes.append(pd.read_parquet(folder / "probe_metrics.parquet"))
        shifts.append(pd.read_parquet(folder / "shift_check.parquet"))
        with np.load(folder / "events.npz") as z:
            events[name] = {k: z[k] for k in z.files}
    require(scores, "no evaluated encoder: nothing to decide")
    scores_t = pd.concat(scores, ignore_index=True)
    tables, decision = decide(scores_t, events, pd.concat(preds, ignore_index=True), dev, cfg, encoder_names(cfg))
    tables["probe_metrics"] = pd.concat(probes, ignore_index=True)
    tables["shift_check"] = pd.concat(shifts, ignore_index=True)
    tables["probe_predictions"] = pd.concat(preds, ignore_index=True)
    tables["frame_scores"] = scores_t
    for name, table in tables.items():
        if name in ("frame_scores", "probe_predictions"):
            write_parquet(run_dir / "tables" / f"{name}.parquet", table, roots)
        else:
            write_csv(run_dir / "tables" / f"{name}.csv", table, roots)
    write_json(run_dir / "decision_inputs.json", decision, roots)
    return decision


def preflight(config: str, run_id: str) -> list[tuple[str, bool, str]]:
    """Read-only checks before a submission: pins, inputs, environment and the run's state (writes nothing).

    .. code-block:: python

        failed = [c for c in preflight("configs/pilot_v4.yaml", "v4-r1") if not c[1]]
    """
    from dinoexplora_pilot.v4.population import _clean_manifest, _probe_frames

    checks: list[tuple[str, bool, str]] = []

    def probe(name: str, test: Any) -> None:
        # Every failure becomes a reported row; nothing is raised past this point.
        try:
            detail = test()
            checks.append((name, True, str(detail or "ok")))
        except Exception as error:  # noqa: BLE001 - preflight reports, never raises
            checks.append((name, False, f"{type(error).__name__}: {error}"))

    cfg: dict[str, Any] = {}

    def config_ok() -> str:
        cfg.update(load_v4_config(config, "production"))
        return f"{config} (V1 config pin verified)"

    probe("configuration", config_ok)
    if not cfg:
        return checks
    v1 = v1_config(cfg)
    env = Path(cfg["environment"]["prefix"])
    kernel = Path.home() / ".local/share/jupyter/kernels" / cfg["environment"]["kernel_name"] / "kernel.json"
    probe("environment", lambda: require((env / "bin/python").exists() and (env / "bin/jupyter").exists(),
                                         f"missing python or jupyter in {env}") or str(env))
    probe("notebook kernel", lambda: require(kernel.exists(), f"missing {kernel}") or str(kernel))
    probe("notebook", lambda: require((Path(cfg["paths"]["project"]) / "notebooks/v4/V4_results.ipynb").exists(),
                                      "missing notebooks/v4/V4_results.ipynb"))
    probe("DINOv3 weights", lambda: require(sha256_file(v1["backbone"]["weights"]) == v1["backbone"]["weights_sha256"],
                                            "weights digest differs") or v1["backbone"]["weights"])
    probe("V1 probe frame table", lambda: f"{len(_probe_frames(v1))} rows (digest verified)")
    probe("V1 clean manifest", lambda: f"{len(_clean_manifest(v1))} open rows (digest verified)")
    probe("V1 A7 label cache", lambda: require(Path(v1["labels"]["a7_cache_dir"]).exists(), "missing") or
          v1["labels"]["a7_cache_dir"])
    probe("V2 registry (metadata only)", lambda: require(all(Path(x).exists() for x in
                                                             cfg["population"]["v2_registry"].values()), "missing"))
    probe("frozen panel protocol", lambda: require(
        (Path(cfg["paths"]["project"]) / "reports/v3/encoder_a/freeze_r1/protocol.json").exists(), "missing"))
    probe("condition files", lambda: require(all((Path(cfg["paths"]["project"]) / "configs/conditions" / f"{c}.json")
                                                 .exists() for c in ("defocus_p_B", "defocus_m_C", "astig_D",
                                                                     "alpha105_E")), "missing condition json"))
    roots = v4_roots(cfg)

    def writable() -> str:
        for root in (roots.reports, roots.runs, roots.data):
            parent = next(p for p in (root, *root.parents) if p.exists())
            require(os.access(parent, os.W_OK), f"cannot write under {parent}")
        return "reports, runs and data roots writable"

    probe("V4 write roots", writable)
    run_dir = roots.reports / run_id

    def state() -> str:
        sealed = run_dir / "sealed" / "SHA256SUMS"
        require(not sealed.exists(), f"run {run_id} is complete and sealed ({sealed.parent}); use a new run ID")
        manifest = run_dir / "run_manifest.json"
        return "resumes the existing run" if manifest.exists() else "new run"

    probe("run state", state)
    return checks


def run(config: str, profile: str, run_id: str, stages: Sequence[str] = ("all",)) -> int:
    """Run (or resume) the workflow; returns 0, or 75 after a wall-time stop.

    .. code-block:: python

        run("configs/pilot_v4.yaml", "check", "check-20261220")
    """
    cfg = load_v4_config(config, profile)
    check = profile == "check"
    ctx = build_context(cfg, run_id)
    want = set(stages)
    every = "all" in want
    try:
        for name, stage in (("population", stage_population), ("inputs", stage_inputs),
                            ("manifest", stage_manifest)):
            ctx.progress.update(ctx.completed(), ctx.planned, name)
            stage(ctx, check)
            ctx.stages_done.append(name)
        if every or "ssl" in want:
            stage_benchmark(ctx)
            ctx.stages_done.append("benchmark")
            stage_ssl(ctx)
        if every or "eval" in want:
            stage_eval(ctx)
        if every or "report" in want:
            from dinoexplora_pilot.v4.report import write_report

            ctx.progress.update(ctx.completed(), ctx.planned, "decision")
            decision = stage_decision(cfg, ctx.run_dir, ctx.runs_dir, ctx.roots)
            ctx.stages_done.append("decision")
            ctx.progress.update(ctx.completed(), ctx.planned, "report")
            write_report(cfg, ctx.run_dir, ctx.runs_dir, ctx.roots, decision)
            ctx.stages_done.append("report")
        ctx.progress.update(ctx.completed(), ctx.planned, "finished",
                            "none: the decision and report are written")
        return 0
    except WalltimeStop as stop:
        log(f"wall-time stop: {stop}")
        ctx.progress.update(ctx.completed(), ctx.planned, "paused (wall time)",
                            "the batch script resubmits the same run, which resumes from the last checkpoint")
        return WALLTIME_EXIT
    except V4Error:
        ctx.progress.update(ctx.completed(), ctx.planned, "FAILED (see the job log)",
                            "none: fix the reported problem; a resubmission resumes completed units")
        raise
