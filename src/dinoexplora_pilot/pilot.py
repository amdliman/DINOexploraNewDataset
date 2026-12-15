"""Stage 7 operator: the matched SSL pilot, one SSL cycle per call, with committed cycle boundaries.

For each declared SSL seed and adapted arm (``poisson_only``, ``physical_fixed``), one call of ``run_one_cycle`` or
``resume`` trains the next SSL cycle from the last committed boundary with the verified Stage 4 sampler and Stage 5
trainer, commits ``latest`` atomically at the cycle boundary, then evaluates that milestone. The EMA teacher backbone
is saved as a snapshot, reloaded from disk, given a fresh copy of the canonical head (the Stage 6 fit, unchanged) and
scored on the clean nominal validation frames with complete Parquet exports. The head's mean training map is scored
beside it as the content-free floor (reporting only). Each run's milestones are ranked by the pre-declared rule and
the current winner is saved as ``best``.

Run layout ``<runs_dir>/<run_id>/``:

- ``run_plan.json``: arms, paired seeds, horizon, milestones, selection rule, metrics, contrasts and the locked-test
  design, written before the first SSL update; a later call that would change it is refused;
- ``probe_protocol.json`` and ``baseline/``: the step-0 reference. The Stage 6 head is reused only when the protocol
  recomputed on the run's device equals the verified Stage 6 protocol; otherwise ``pretrained`` is fitted once here.
  Its mean-map floor and the QA repeatability floor are recorded beside it;
- ``arms/<arm>/seed<k>/``: ``latest.json`` (the commit point), ``checkpoints/``, ``snapshots/``, ``milestones/``,
  ``logs/`` (per-cycle SSL log and inputs), ``restart.csv``, ``ranking.csv`` and ``best/``;
- ``exports/run=<run_id>/split=validation/arm=<arm>/seed=<k|none>/milestone=<m>/regime=clean/``: Stage 6 tables;
- ``figures/``: validation panels per seed and milestone (``pretrained`` plus each adapted arm);
- ``jobs/<job>.json`` and ``jobs/<job>_preflight.csv``: the allocation, the disposable preflight and what the call did.

Unit 7b adds the held-out evaluation. ``locked_test`` refuses unless every run is final, writes ``selection_lock.json``
once (each run's validation winner and the step-0 reference with every file digest, the arm choices, contrasts,
decoding settings, plan and protocol), and only then opens the test split:

- ``locked_test/``: the test frames' A7 records in a run-local label cache (``labels/``), ``test_frames.parquet`` and
  ``test_inputs.json`` (when and what was opened), and one directory per locked model with ``test.json`` (written
  last), per-frame counts and the panel heatmaps;
- ``exports/run=<run_id>/split=test/...``: the Stage 6 tables of each locked model;
- ``figures/test_paired_seed<k>_selected_*``: seeded test panels, ``pretrained`` plus each arm's own winner.

No other action reads a test frame. ``review_saved_run`` rebuilds the Stage 7 report from the saved run on the CPU and
writes nothing into the run.

.. code-block:: python

    ok = run_action("configs/pilot.yaml", "run_one_cycle")   # then "resume" in a new job, then "locked_test"
"""

import gc
import hashlib
import json
import math
import os
import shutil
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn

from dinoexplora_pilot import stage05
from dinoexplora_pilot.audit import sha256_file
from dinoexplora_pilot.backbone import ROPE_AUGMENTATION, build_backbone
from dinoexplora_pilot.config import DEFAULT_CONFIG, PROJECT_ROOT, load_config
from dinoexplora_pilot.detection import (
    AP_PROTOCOL,
    candidates,
    export_tables,
    metrics_from_tables,
    read_exports,
    score_frame,
    write_exports,
)
from dinoexplora_pilot.labels import LabelCache, cache_path, read_target_plane
from dinoexplora_pilot.lora import apply_explora
from dinoexplora_pilot.probe import Detector, canonical_head, feature_precision, feature_scope, fit_fresh, tensor_sha256
from dinoexplora_pilot.probe_budget import heatmaps, score_maps
from dinoexplora_pilot.probe_targets import fingerprint, geometric_mask
from dinoexplora_pilot.reporting import replace_atomically
from dinoexplora_pilot.ssl import (
    PAIRS,
    SINKHORN_ITERATIONS,
    SSLTrainer,
    build_optimizer,
    build_schedules,
    build_ssl_model,
    peak_lr,
    schedule_steps,
)
from dinoexplora_pilot.stage05 import state_digest
from dinoexplora_pilot.stage06 import (
    FRAME_COLUMNS,
    Inputs,
    PanelRow,
    build_targets,
    clean_planes,
    extract,
    label_key,
    load_inputs,
    make_protocol,
    panel_figure,
    reference_table,
    safe_id,
    save_head,
    target_tensors,
    write_protocol,
)
from dinoexplora_pilot.stage06 import Settings as ProbeSettings
from dinoexplora_pilot.stage06 import settings as probe_settings
from dinoexplora_pilot.views import (
    ARMS,
    N_GLOBAL,
    QuartetBatch,
    QuartetSampler,
    StackCache,
    StepDataset,
    load_training_manifest,
    log_window,
    preprocess,
    verify_batch,
    visit_items,
)
from dinoexplora_pilot.views import tensor_sha256 as bytes_sha256

PLAN_VERSION = "pilot-run-plan-v1"
REFERENCE = "pretrained"
REFERENCE_LABEL = "pretrained · SSL step 0"
STEP0 = "step0"
REGIME = "clean"
QA_ARM = "physical_fixed"   # the training-QA quartets are physical quartets, identical for every arm and seed
TEST = "test"
LOCK_FILE = "selection_lock.json"
SSL_ACTIONS = ("run_one_cycle", "resume")
ACTIONS = ("pilot_plan", *SSL_ACTIONS, "locked_test", "review_saved_run")
INPUT_COLUMNS = ["step", "epoch", "occurrence", "position", "slot", "logical_id", "sign", "role", "view_id",
                 "field_id", "dose", "realized_sha256", "counted_total"]
RANK_COLUMNS = ["rank", "selected", "arm", "seed", "milestone", "epoch", "update", "f1", "heatmap_loss", "precision",
                "recall", "ap", "median_error_px", "floor_f1", "floor_ap", "snapshot_sha256", "head_sha256",
                "final"]
ARM_TABLE = {
    "pretrained": "immutable original DINOv3, zero SSL updates (the step-0 reference, outside the ranking)",
    "poisson_only": "four independently counted views of the exact abTEM slot-0 baseline, same moderate dose law",
    "physical_fixed": "the four role-assigned optical/thermal fields of the archive quartet, fresh independent counts",
    "physical_pool8": ("one candidate per role from the compatible eight-field pool, matched signs and doses "
                       "(implemented in views.QuartetSampler; needs the optional eight-field generation)"),
}
DEPARTURES = (
    ("Allocation-specific preflight: every run job checks the allocation (GPU model, CPUs for the loader workers) and "
     "repeats the Stage 5 production preflight on disposable state before touching committed state, instead of a "
     "separate verify_model call (which stays the Stage 5 check)"),
    ("A skipped SSL update (non-finite loss, gradient norm or diagnostic) stops the cycle without committing: the last "
     "committed boundary is preserved, so the matched arms never diverge in their logical stream or clock"),
    ("The committed boundary is the atomic replacement of latest.json, which names a checkpoint file and its SHA-256; "
     "per-cycle logs, the EMA snapshot and the boundary probe are written before it. An interrupted cycle is "
     "re-run from the previous boundary"),
    ("Each milestone is evaluated from its snapshot reloaded from disk; a pending evaluation of a committed milestone "
     "is completed by the next call (idempotent; metrics.json marks completion)"),
    ("Training-QA quartets: physical_fixed quartets of every training specimen at the QA angle and depths, realized "
     "once with the QA seed and an off-schedule epoch key, identical for every arm and seed; patch tokens and CLS "
     "come from forward_features (equal to the probe grid, Stage 6 S6-03)"),
    ("A run job uses Slurm --dependency=singleton, so two jobs never write one run at the same time"),
    ("locked_test derives the test frames' A7 records inside the action into a run-local label cache "
     "(<run>/locked_test/labels/), so the verified Stage 3 cache stays unchanged; the test targets and strata use the "
     "train-only weight and train-defined I_G edges, and each locked model's mean-map floor is scored beside it"),
    ("review_saved_run in Stage 7 rebuilds the Stage 7 report read-only on the CPU from the saved run (no write to "
     "the run); Stage 8 adds the group-bootstrap contrasts and aggregate figures"),
)


class PlanMismatch(RuntimeError):
    """A call whose recomputed run plan differs from the committed ``run_plan.json``."""


class RestoreError(RuntimeError):
    """A committed checkpoint that cannot be restored exactly (missing file, digest or state mismatch)."""


class SkippedUpdate(RuntimeError):
    """An SSL update that the trainer skipped; the cycle stops without committing."""


class LockError(RuntimeError):
    """A selection that cannot be locked (a run is not final) or no longer equals the lock."""


# ---------------------------------------------------------------------------------------------------------------------
# Settings and layout
# ---------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Settings:
    """The pilot's run identity, arms, seeds, horizon, resources, baseline source and QA design.

    .. code-block:: python

        s = settings(load_config())
        s.arms, s.seeds   # ('poisson_only', 'physical_fixed'), (0, 1)
    """

    run_id: str
    runs_dir: Path
    arms: tuple[str, ...]
    optional_arms: tuple[str, ...]
    seeds: tuple[int, ...]
    cycles: int
    epochs_per_cycle: int
    batch: int
    workers: int
    precision: str
    clip_grad: float
    dose_range: tuple[float, float]
    cache_bytes: int
    gpu_name: str
    baseline_dir: Path
    baseline_protocol_sha256: str
    baseline_head_sha256: str
    qa_alpha: int
    qa_depths: tuple[int, ...]
    qa_seed: int
    qa_epoch: int
    restart_frames: int
    restart_rel: float


def settings(cfg: Mapping[str, Any], run_id: str | None = None) -> Settings:
    """Pilot settings from ``budget``, ``model.optim``, ``views`` and ``pilot``.

    Raises
    ------
    ValueError
        If ``pretrained`` is not an arm, an adapted or optional arm is unknown, an arm is both, or the SSL batch is not
        one microbatch per update with the tail included.

    .. code-block:: python

        s = settings(cfg, run_id="pilot-v1")
    """
    budget, pilot = cfg["budget"], cfg["pilot"]
    ssl = budget["ssl"]
    if (int(ssl["microbatch"]) != int(ssl["effective_batch"]) or int(ssl["accumulation"]) != 1
            or ssl["tail"] != "include"):
        raise ValueError(f"budget.ssl {ssl}: the SSL update needs the whole effective batch in one microbatch with the "
                         "tail included (Sinkhorn-Knopp and KoLeo pools)")
    arms = tuple(a for a in budget["arms"] if a != REFERENCE)
    optional = tuple(pilot["optional_arms"])
    if REFERENCE not in budget["arms"] or not arms:
        raise ValueError(f"budget.arms {budget['arms']}: needs '{REFERENCE}' and at least one adapted arm")
    unknown = [a for a in (*arms, *optional) if a not in ARMS]
    if unknown or set(arms) & set(optional):
        raise ValueError(f"adapted arms {arms} and optional arms {optional} must be distinct members of {ARMS}")
    base, qa, restart = pilot["baseline"], pilot["qa"], pilot["restart"]
    return Settings(run_id=str(run_id or pilot["run_id"]), runs_dir=Path(pilot["runs_dir"]), arms=arms,
                    optional_arms=optional, seeds=tuple(int(k) for k in budget["ssl_seeds"]),
                    cycles=int(ssl["cycles"]), epochs_per_cycle=int(ssl["epochs_per_cycle"]),
                    batch=int(ssl["effective_batch"]), workers=int(budget["ssl_run"]["workers"]),
                    precision=str(cfg["model"]["optim"]["precision"]), clip_grad=float(cfg["model"]["optim"]["clip_grad"]),
                    dose_range=(float(cfg["views"]["dose_range"][0]), float(cfg["views"]["dose_range"][1])),
                    cache_bytes=int(float(cfg["views"]["cache_bytes"])), gpu_name=str(pilot["allocation"]["gpu_name"]),
                    baseline_dir=Path(base["verified"]), baseline_protocol_sha256=str(base["protocol_sha256"]),
                    baseline_head_sha256=str(base["head_sha256"]), qa_alpha=int(qa["alpha_mrad"]),
                    qa_depths=tuple(int(d) for d in qa["depths_A"]), qa_seed=int(qa["seed"]),
                    qa_epoch=int(qa["epoch_key"]), restart_frames=int(restart["frames"]),
                    restart_rel=float(restart["rel"]))


def run_root(s: Settings) -> Path:
    """The run directory ``<runs_dir>/<run_id>``.

    .. code-block:: python

        run_root(s) / "run_plan.json"
    """
    return s.runs_dir / s.run_id


@dataclass(frozen=True)
class RunPaths:
    """Directories and files of one adapted arm and SSL seed.

    .. code-block:: python

        paths = run_paths(s, "physical_fixed", 0)
        paths.latest   # .../arms/physical_fixed/seed0/latest.json
    """

    root: Path
    latest: Path
    checkpoints: Path
    snapshots: Path
    milestones: Path
    logs: Path
    best: Path
    restart: Path
    ranking: Path


def run_paths(s: Settings, arm: str, seed: int) -> RunPaths:
    """The layout of one run (arm, seed).

    .. code-block:: python

        paths = run_paths(s, "poisson_only", 1)
    """
    root = run_root(s) / "arms" / arm / f"seed{int(seed)}"
    return RunPaths(root, root / "latest.json", root / "checkpoints", root / "snapshots", root / "milestones",
                    root / "logs", root / "best", root / "restart.csv", root / "ranking.csv")


def milestone_name(epoch: int) -> str:
    """The milestone partition key of an SSL epoch count: ``epoch005``; ``step0`` for the pretrained reference.

    .. code-block:: python

        milestone_name(5)   # 'epoch005'
    """
    return f"epoch{int(epoch):03d}" if epoch else STEP0


def export_dir(s: Settings, split: str, arm: str, seed: int | None, milestone: str) -> Path:
    """The partition of one evaluation's Parquet tables (``seed=none`` for the pretrained reference).

    .. code-block:: python

        export_dir(s, "validation", "physical_fixed", 0, "epoch005")
    """
    return (run_root(s) / "exports" / f"run={s.run_id}" / f"split={split}" / f"arm={arm}"
            / f"seed={'none' if seed is None else int(seed)}" / f"milestone={milestone}" / f"regime={REGIME}")


def job_id() -> str:
    """The Slurm job ID, or ``local-<host>-<pid>`` outside Slurm.

    .. code-block:: python

        job_id()   # '62600000'
    """
    return os.environ.get("SLURM_JOB_ID") or f"local-{os.uname().nodename}-{os.getpid()}"


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _json(path: Path, value: Any) -> None:
    replace_atomically(path, json.dumps(value, indent=2, allow_nan=False, default=str) + "\n")


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def _fmt(value: float | None) -> str:
    return "undefined" if value is None else f"{value:.4f}"


def _clean(value: Any) -> Any:
    """JSON-safe copy: NaN and infinities become None (the metrics use None for undefined values)."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_clean(v) for v in value]
    if isinstance(value, np.generic):
        return _clean(value.item())
    return value


# ---------------------------------------------------------------------------------------------------------------------
# Allocation
# ---------------------------------------------------------------------------------------------------------------------


def allocation(s: Settings, device: torch.device) -> tuple[dict[str, Any], list[str]]:
    """The allocation's host, GPU and CPUs, and every mismatch with the planned resources.

    Returns
    -------
    tuple[dict[str, Any], list[str]]
        What was found, and one message per mismatch (empty when the allocation fits).

    .. code-block:: python

        info, problems = allocation(s, torch.device("cuda"))
    """
    cpus = len(os.sched_getaffinity(0))
    info: dict[str, Any] = {"job": job_id(), "host": os.uname().nodename, "device": str(device), "cpus": cpus,
                            "workers": s.workers, "torch": torch.__version__}
    problems = []
    if device.type == "cuda":
        if not torch.cuda.is_available():
            problems.append("CUDA requested, but no GPU is visible: submit slurm/stage07_pilot.sbatch")
        else:
            props = torch.cuda.get_device_properties(device)
            info |= {"gpu": props.name, "gpu_total_gb": props.total_memory / 1e9}
            # The probe protocol records the device name: another GPU model changes the protocol of every fit.
            if props.name != s.gpu_name:
                problems.append(f"GPU {props.name!r}; the plan needs {s.gpu_name!r} (pilot.allocation.gpu_name; sbatch "
                                "--constraint='gpu&hbm40g')")
    if cpus < s.workers + 1:
        problems.append(f"{cpus} CPUs for {s.workers} loader workers plus the trainer (budget.ssl_run.workers)")
    return info, problems


# ---------------------------------------------------------------------------------------------------------------------
# The run plan
# ---------------------------------------------------------------------------------------------------------------------


def make_sampler(manifest: pd.DataFrame, s: Settings, arm: str, seed: int, cache: StackCache | None = None
                 ) -> QuartetSampler:
    """The Stage 4 sampler of one arm and SSL seed at the pilot batch and dose law.

    .. code-block:: python

        sampler = make_sampler(manifest, s, "physical_fixed", 0)
    """
    return QuartetSampler(manifest, arm, seed, s.batch, s.dose_range, cache or StackCache(s.cache_bytes))


def horizon(s: Settings, updates_per_epoch: int) -> dict[str, Any]:
    """The SSL clock: ``S`` = cycles × epochs per cycle × updates per epoch, and one milestone per cycle end.

    .. code-block:: python

        horizon(s, 50)["milestones"]   # [{'cycle': 1, 'epoch': 5, 'update': 250, ...}, {..., 'update': 500}]
    """
    epochs = s.cycles * s.epochs_per_cycle
    milestones = [{"cycle": c, "epoch": c * s.epochs_per_cycle, "update": c * s.epochs_per_cycle * updates_per_epoch,
                   "name": milestone_name(c * s.epochs_per_cycle)} for c in range(1, s.cycles + 1)]
    return {"cycles": s.cycles, "epochs_per_cycle": s.epochs_per_cycle, "epochs": epochs,
            "updates_per_epoch": int(updates_per_epoch), "total_updates": epochs * int(updates_per_epoch),
            "milestones": milestones}


def config_identity(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Fingerprints of the configuration values the matched runs depend on (not resources or later sections).

    .. code-block:: python

        config_identity(cfg)["model"]
    """
    budget, det = cfg["budget"], cfg["detector"]
    parts = {
        "backbone": {k: cfg["backbone"][k] for k in ("hub_entry", "weights_sha256", "dinov3_commit")},
        "budget": {"arms": budget["arms"], "ssl_seeds": budget["ssl_seeds"], "probe_seed": budget["probe_seed"],
                   "order_seed": budget["order_seed"], "ssl": budget["ssl"], "probe": budget["probe"],
                   "stress_regime": budget["stress_regime"]},
        "model": cfg["model"],
        "views": {"clean_manifest_sha256": cfg["views"]["clean_manifest_sha256"],
                  "dose_range": cfg["views"]["dose_range"]},
        "detector": {k: det[k] for k in ("probe_frames_sha256", "target_weight_sha256", "panels_sha256", "plan_sha256",
                                          "optimizer", "decode", "intensity_quantiles", "bootstrap")},
        "target": cfg["labels"]["probe"]["target"],
        "pilot": {k: cfg["pilot"][k] for k in ("optional_arms", "baseline", "qa", "allocation")},
        "stage1": cfg["stage1"],
    }
    return {name: fingerprint(json.loads(json.dumps(value, default=str))) for name, value in parts.items()}


def qa_ids(manifest: pd.DataFrame, s: Settings) -> list[str]:
    """The training-QA logical keys: every training specimen at the QA angle and depths.

    Raises
    ------
    ValueError
        If a specimen lacks a QA depth.

    .. code-block:: python

        ids = qa_ids(manifest, s)   # 21 specimens x 3 depths = 63 keys
    """
    train = manifest[manifest["split"] == "train"]
    rows = train[(train["nominal_alpha_mrad"] == s.qa_alpha) & train["depth_A"].isin(s.qa_depths)]
    found = rows.groupby("uuid")["depth_A"].nunique()
    missing = sorted(set(train["uuid"]) - set(found[found == len(s.qa_depths)].index))
    if missing:
        raise ValueError(f"{missing[0]}: training specimen without every QA depth {s.qa_depths} at {s.qa_alpha} mrad")
    return sorted(rows["logical_id"].unique())


def run_plan(cfg: Mapping[str, Any], s: Settings, manifest: pd.DataFrame) -> dict[str, Any]:
    """Everything the pilot fixes before its first SSL update (no allocation-specific value).

    Raises
    ------
    ValueError
        If the arms of one seed do not share their logical stream, sign schedule and dose law.

    .. code-block:: python

        plan = run_plan(cfg, s, manifest)
    """
    samplers = {(arm, seed): make_sampler(manifest, s, arm, seed, StackCache(0)) for seed in s.seeds for arm in s.arms}
    fingerprints = {f"{arm}/seed{seed}": sp.fingerprint() for (arm, seed), sp in samplers.items()}
    for seed in s.seeds:
        shared = [{k: v for k, v in samplers[(arm, seed)].fingerprint().items() if k != "arm"} for arm in s.arms]
        if any(f != shared[0] for f in shared):
            raise ValueError(f"seed {seed}: the arms' samplers differ in more than the arm")
    updates = samplers[(s.arms[0], s.seeds[0])].updates_per_epoch
    clock = horizon(s, updates)
    schedules = build_schedules(cfg["model"], clock["total_updates"], s.batch)
    frozen = _read_json(Path(cfg["stage1"]["frozen"]) / "plan.json")
    declared = frozen["clock"]
    probe = cfg["budget"]["probe"]
    head_updates = int(probe["epochs"]) * math.ceil(frozen["frames"]["train"] / int(probe["effective_batch"]))
    ids = qa_ids(manifest, s)
    return {
        "version": PLAN_VERSION,
        "run_id": s.run_id,
        "question": ("Does SSL on physical views (physical_fixed) improve the fresh one-layer detector on held-out "
                     "materials over the pretrained encoder and over Poisson-only SSL?"),
        "arms": {"reference": REFERENCE, "adapted": list(s.arms), "optional_not_run": list(s.optional_arms),
                 "descriptions": {a: ARM_TABLE[a] for a in (REFERENCE, *s.arms, *s.optional_arms)}},
        "seeds": {"ssl": list(s.seeds), "paired": "every adapted arm runs every SSL seed with the same logical stream",
                  "probe_seed": int(cfg["budget"]["probe_seed"]), "order_seed": int(cfg["budget"]["order_seed"]),
                  "declared_ssl_runs": declared["ssl_runs"], "planned_ssl_runs": len(s.seeds) * len(s.arms),
                  "both_seeds_fit": len(s.seeds) * len(s.arms) <= declared["ssl_runs"]},
        "horizon": clock | {"tail": len(samplers[(s.arms[0], s.seeds[0])].logical_ids) - (updates - 1) * s.batch,
                            "batch": s.batch, "logical_examples": len(samplers[(s.arms[0], s.seeds[0])].logical_ids),
                            "stage1_clock": {k: declared[k] for k in ("ssl_updates_per_epoch", "ssl_epochs",
                                                                      "ssl_updates_per_run", "ssl_milestones",
                                                                      "head_updates_per_fit")},
                            "clock": "only successful SSL optimizer updates advance it; schedules are built once "
                                     "for the total"},
        "ssl": {"model": cfg["model"], "pairs": [list(p) for p in PAIRS], "sinkhorn_iterations": SINKHORN_ITERATIONS,
                "peak_lr": peak_lr(cfg["model"]["optim"], s.batch),
                "schedule_steps": schedule_steps(cfg["model"], clock["total_updates"]),
                "schedules_sha256": fingerprint({k: v.tolist() for k, v in schedules.items()}),
                "precision": s.precision, "clip_grad": s.clip_grad,
                "initial_model": "build_ssl_model(cfg, seed): identical in every arm (keyed by the SSL seed)"},
        "samplers": fingerprints,
        "probe": {"budget": dict(probe), "updates_per_fit": head_updates, "fresh_fit": "one per milestone and per "
                  "reference: a copy of the canonical head, a new AdamW, the protocol's keyed epoch order",
                  "expected_protocol_sha256": s.baseline_protocol_sha256},
        "baseline": {"source": str(s.baseline_dir), "head_sha256": s.baseline_head_sha256,
                     "rule": ("the verified Stage 6 head and its validation scores are reused only when the probe "
                              "protocol recomputed on the run's device equals the verified Stage 6 protocol; "
                              "otherwise pretrained is fitted once under the run's protocol")},
        "selection": {"scope": "within each adapted arm and SSL seed", "candidates": [m["name"] for m in
                                                                                     clock["milestones"]],
                      "rule": ["highest fresh-probe clean validation micro-F1@0.5",
                               "then lower eligible-pixel heatmap loss", "then earlier epoch"],
                      "reference": "pretrained is the step-0 reference outside the ranking",
                      "reported_not_used": ["ranked AP", "mean-map floor", "patch-token change"],
                      "lock": ("selection_lock.json freezes every winner, the arm choices and the decoding settings "
                               "before any test frame is opened")},
        "metrics": {"primary": ("micro F1@0.5: inclusive score threshold 0.5, one-to-one matching within 2 px with "
                                "maximum cardinality, then minimum total distance; TP/FP/FN pooled over frames"),
                    "secondary": f"ranked AP at 2 px: {AP_PROTOCOL}",
                    "also": ["micro precision and recall", "median matched localization error (px)",
                             "eligible-pixel heatmap loss", "recall per training-defined I_G bin"],
                    "floor": ("each fresh head's mean training heatmap, decoded with each frame's geometry and "
                              "scored identically: a content-free floor, reported beside F1 and AP only")},
        "contrasts": {"primary": ["physical_fixed - pretrained", "physical_fixed - poisson_only"],
                      "metric": "clean test micro-F1@0.5", "context": ["poisson_only - pretrained"],
                      "secondary": "ranked AP at 2 px across arms (diagnostic)",
                      "uncertainty": ("2,000 whole held-out formula/leakage-group bootstrap resamples (seed 0), pooled "
                                      "F1 recomputed per model on each resample; seeds averaged inside a resample"),
                      "optional": ("physical_pool8 - physical_fixed only under a new plan declared while the test is "
                                   "sealed")},
        "locked_test": {"frames": f"Stage 1 test split: {frozen['groups']['test']} groups, {frozen['frames']['test']} "
                                  "clean nominal frames; sealed until locked_test, after the selection lock",
                        "models": "pretrained + each adapted arm's validation winner for each SSL seed",
                        "regimes": ["clean"] + (["stress_1e6"] if cfg["budget"]["stress_regime"] else []),
                        "exports": "Stage 6 Parquet tables, per-frame counts and losses, seeded test panels"},
        "qa": {"arm": QA_ARM, "alpha_mrad": s.qa_alpha, "depths_A": list(s.qa_depths), "seed": s.qa_seed,
               "epoch_key": s.qa_epoch, "quartets": len(ids), "logical_ids_sha256": fingerprint(ids),
               "diagnostics": [("|Z_EMA - Z_original|_F / |Z_original|_F per frame and slot (FP32), with the "
                                "original encoder repeated on the same tensors and layout as the repeatability floor"),
                               ("CLS cosine of positive pairs (slot 0 vs 1-3) and of a different specimen at the same "
                                "alpha and depth"), "same-grid patch-token cosine and top-1 correspondence"]},
        "identities": config_identity(cfg),
    }


def plan_estimate(cfg: Mapping[str, Any], s: Settings, plan: Mapping[str, Any]) -> dict[str, Any]:
    """Cost of the plan from the measured ``budget.assumptions`` (informational, outside the plan fingerprint).

    .. code-block:: python

        plan_estimate(cfg, s, plan)["gpu_hours"]
    """
    a = cfg["budget"]["assumptions"]
    frozen = _read_json(Path(cfg["stage1"]["frozen"]) / "plan.json")["frames"]
    runs = len(s.seeds) * len(s.arms)
    fits = runs * len(plan["horizon"]["milestones"])
    ssl_s = runs * plan["horizon"]["total_updates"] * s.batch * float(a["ssl_seconds_per_example"])
    head_s = fits * plan["probe"]["updates_per_fit"] * float(a["head_seconds_per_update"])
    frames = frozen["train"] + frozen["validation"]
    feature_s = (fits + 1) * frames * float(a["feature_seconds_per_frame"])
    scoring_s = (fits + 1) * frozen["validation"] * 2 * float(a["scoring_seconds_per_frame"])   # head + mean map
    rows = sum(float(a["bytes_per_row"][t]) * n for t, n in (("candidates", a["candidates_per_frame"]),
                                                               ("references", a["references_per_frame"]),
                                                               ("matches", a["references_per_frame"]),
                                                               ("ap_events", a["candidates_per_frame"]),
                                                               ("pr_curve", a["candidates_per_frame"])))
    return {"runs": runs, "fresh_fits": fits, "gpu_hours": {"ssl": ssl_s / 3600, "head_fits": head_s / 3600,
                                                           "features": feature_s / 3600},
            "cpu_hours_scoring": scoring_s / 3600,
            "storage_gb": {"latest": runs * float(a["checkpoint_bytes"]) / 1e9,
                           "snapshots_and_best": (fits + runs) * float(a["snapshot_bytes"]) / 1e9,
                           "validation_exports": (fits + 1) * frozen["validation"] * rows / 1e9},
            "basis": "budget.assumptions (Stage 5 and Stage 6 measurements)"}


def write_plan(cfg: Mapping[str, Any], s: Settings, manifest: pd.DataFrame) -> tuple[dict[str, Any], str]:
    """Write ``run_plan.json`` once, or check that the recomputed plan equals the committed one.

    Raises
    ------
    PlanMismatch
        Naming the plan sections that differ from the committed plan.

    .. code-block:: python

        plan, plan_sha = write_plan(cfg, s, manifest)
    """
    plan = run_plan(cfg, s, manifest)
    digest = fingerprint(plan)
    path = run_root(s) / "run_plan.json"
    if path.exists():
        stored = _read_json(path)
        if stored["plan_sha256"] != digest:
            differing = sorted(k for k in set(plan) | set(stored["plan"])
                               if fingerprint(plan.get(k)) != fingerprint(stored["plan"].get(k)))
            raise PlanMismatch(f"{path}: the committed plan {stored['plan_sha256'][:12]} differs from this call's "
                               f"{digest[:12]} in {differing}; use a new run ID for a new plan")
        return stored["plan"], digest
    _json(path, {"plan_sha256": digest, "written_utc": _now(), "plan": plan, "estimate": plan_estimate(cfg, s, plan)})
    return plan, digest


# ---------------------------------------------------------------------------------------------------------------------
# Batches, checkpoints and snapshots
# ---------------------------------------------------------------------------------------------------------------------


def batch_digests(batch: QuartetBatch) -> dict[str, Any]:
    """Identities of one realized batch: examples, logical IDs, signs, slot doses, views and realized tensors.

    Matched arms of one seed share ``ids_sha256``, ``signs_sha256`` and ``doses_sha256`` at every update.

    .. code-block:: python

        batch_digests(sampler.batch(0))["ids_sha256"]
    """
    views = batch.views.sort_values(["slot", "position"], kind="stable")
    first = views[views["slot"] == 0]
    return {"examples": len(first), "epoch": int(first["epoch"].iloc[0]),
            "ids_sha256": fingerprint([[r.logical_id, int(r.occurrence)] for r in first.itertuples()]),
            "signs_sha256": fingerprint(first["sign"].tolist()),
            "doses_sha256": fingerprint([float(d) for d in views["dose"]]),
            "views_sha256": fingerprint(views["view_id"].tolist()),
            "realized_sha256": fingerprint(views["realized_sha256"].tolist())}


def optimizer_digest(optimizer: torch.optim.Optimizer) -> str:
    """SHA-256 over AdamW's parameter groups and every state tensor (moments and step counts).

    .. code-block:: python

        optimizer_digest(trainer.optimizer)
    """
    state = optimizer.state_dict()
    digest = hashlib.sha256()
    groups = [{k: v for k, v in g.items()} for g in state["param_groups"]]
    digest.update(json.dumps(groups, sort_keys=True, default=str).encode())
    for index in sorted(state["state"]):
        for name, value in sorted(state["state"][index].items()):
            value = value.detach().cpu().contiguous() if isinstance(value, Tensor) else torch.tensor(value)
            digest.update(f"{index}:{name}:{value.dtype}:{tuple(value.shape)}".encode())
            digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def save_atomic(obj: Any, path: Path) -> str:
    """``torch.save`` to a temporary file beside ``path``, flushed to disk, renamed into place; return its SHA-256.

    .. code-block:: python

        sha = save_atomic({"state_dict": state}, path)
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(temporary, "wb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temporary, path)
    return sha256_file(path)


def copy_atomic(source: Path, target: Path) -> str:
    """Copy a file's bytes into place atomically (new modification time); return the SHA-256 of the copy.

    .. code-block:: python

        copy_atomic(snapshot, paths.best / "encoder.pt")
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    shutil.copyfile(source, temporary)
    os.replace(temporary, target)
    return sha256_file(target)


def rng_states() -> dict[str, Any]:
    """The torch CPU and CUDA generator states (no SSL draw uses them: every view draw is keyed).

    .. code-block:: python

        state["rng"] = rng_states()
    """
    states: dict[str, Any] = {"torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        states["cuda"] = torch.cuda.get_rng_state_all()
    return states


def commit_latest(paths: RunPaths, trainer: SSLTrainer, meta: Mapping[str, Any]) -> dict[str, Any]:
    """Save the trainer's full state, then replace ``latest.json`` (the commit point); drop older checkpoints.

    Returns
    -------
    dict[str, Any]
        The committed ``latest.json`` record.

    .. code-block:: python

        record = commit_latest(paths, trainer, meta)
    """
    name = f"update{trainer.update_index:06d}.pt"
    state = {"meta": dict(meta), "model": trainer.model.state_dict(), "optimizer": trainer.optimizer.state_dict(),
             "update_index": trainer.update_index, "rng": rng_states()}
    digest = save_atomic(state, paths.checkpoints / name)
    record = {**meta, "checkpoint": name, "checkpoint_sha256": digest, "committed_utc": _now()}
    _json(paths.latest, record)
    for old in paths.checkpoints.glob("update*.pt"):
        if old.name != name:
            old.unlink()
    return record


def read_latest(paths: RunPaths) -> dict[str, Any] | None:
    """The committed ``latest.json`` record, or None before the first commit.

    .. code-block:: python

        record = read_latest(paths)
    """
    return _read_json(paths.latest) if paths.latest.exists() else None


def new_trainer(cfg: Mapping[str, Any], s: Settings, seed: int, schedules: Mapping[str, np.ndarray],
                device: torch.device, precision: str) -> SSLTrainer:
    """The initial student, teacher, AdamW and clock of one SSL seed (identical in every arm).

    .. code-block:: python

        trainer = new_trainer(cfg, s, 0, schedules, device, "bf16")
    """
    model, _ = build_ssl_model(cfg, seed, device)
    return SSLTrainer(model, build_optimizer(model, cfg["model"]["optim"]), schedules, precision=precision,
                      clip_grad=s.clip_grad)


def restore(cfg: Mapping[str, Any], s: Settings, paths: RunPaths, record: Mapping[str, Any], seed: int,
            schedules: Mapping[str, np.ndarray], device: torch.device, precision: str) -> SSLTrainer:
    """Rebuild the trainer from the committed checkpoint and prove it is the committed state.

    Raises
    ------
    RestoreError
        If the checkpoint file is missing or its SHA-256, model state or AdamW state differs from ``latest.json``.

    .. code-block:: python

        trainer = restore(cfg, s, paths, read_latest(paths), 0, schedules, device, "bf16")
    """
    path = paths.checkpoints / record["checkpoint"]
    if not path.exists() or sha256_file(path) != record["checkpoint_sha256"]:
        raise RestoreError(f"{path}: missing or different from latest.json ({record['checkpoint_sha256'][:12]})")
    # CPU first: the generator states must be CPU tensors; load_state_dict moves weights and AdamW state to the device.
    state = torch.load(path, map_location="cpu", weights_only=True)
    trainer = new_trainer(cfg, s, seed, schedules, device, precision)
    trainer.model.load_state_dict(state["model"], strict=True)
    trainer.optimizer.load_state_dict(state["optimizer"])
    trainer.update_index = int(state["update_index"])
    torch.set_rng_state(state["rng"]["torch"])
    if "cuda" in state["rng"] and torch.cuda.is_available() and len(state["rng"]["cuda"]) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all(state["rng"]["cuda"])
    found = {"update_index": trainer.update_index, "model_sha256": state_digest(trainer.model),
             "optimizer_sha256": optimizer_digest(trainer.optimizer)}
    differing = {k: (record[k], v) for k, v in found.items() if record[k] != v}
    if differing:
        raise RestoreError(f"{path}: the restored state differs from the committed one: {differing}")
    return trainer


def save_snapshot(path: Path, backbone: nn.Module, meta: Mapping[str, Any]) -> dict[str, Any]:
    """Save a frozen EMA backbone (full state dict, positional settings, identity); return path and digests.

    .. code-block:: python

        save_snapshot(paths.snapshots / "epoch005.pt", trainer.model.teacher["backbone"], meta)
    """
    state = {k: v.detach().cpu() for k, v in backbone.state_dict().items()}
    digest = tensor_sha256(backbone)
    rope = {name: getattr(backbone.rope_embed, name) for name in ROPE_AUGMENTATION}
    file_sha = save_atomic({"meta": {**meta, "rope_augmentation": rope}, "state_dict": state, "state_sha256": digest},
                           path)
    return {"path": str(path), "file_sha256": file_sha, "state_sha256": digest}


def load_encoder(cfg: Mapping[str, Any], path: Path, device: torch.device, file_sha256: str | None = None
                 ) -> nn.Module:
    """A saved EMA snapshot as a frozen eval-mode ExPLoRA backbone, checked against its recorded digests.

    Raises
    ------
    RestoreError
        If the file or the loaded state differs from its recorded SHA-256.

    .. code-block:: python

        encoder = load_encoder(cfg, Path(record["snapshot"]["path"]), device, record["snapshot"]["file_sha256"])
    """
    if file_sha256 is not None and sha256_file(path) != file_sha256:
        raise RestoreError(f"{path}: SHA-256 differs from the recorded {file_sha256[:12]}")
    blob = torch.load(path, map_location="cpu", weights_only=True)
    encoder, _ = build_backbone(cfg["backbone"], "cpu")
    # LoRA A is drawn and then overwritten by the load; the fork keeps the global generator untouched.
    with torch.random.fork_rng(devices=[]):
        apply_explora(encoder, cfg["model"]["adapter"])
    encoder.load_state_dict(blob["state_dict"], strict=True)
    encoder = encoder.requires_grad_(False).eval().to(device)
    if tensor_sha256(encoder) != blob["state_sha256"]:
        raise RestoreError(f"{path}: loaded state differs from the saved {blob['state_sha256'][:12]}")
    return encoder


def load_head(path: Path, expected_sha256: str, protocol_sha256: str) -> Detector:
    """A saved detector head, refused unless its state and protocol are the expected ones.

    .. code-block:: python

        head = load_head(baseline_dir / "heads" / "pretrained_head.pt", head_sha, protocol_sha)
    """
    blob = torch.load(path, map_location="cpu", weights_only=True)
    head = Detector()
    head.load_state_dict(blob["state_dict"], strict=True)
    head = head.eval().requires_grad_(False)
    found = tensor_sha256(head)
    if found != expected_sha256 or blob["state_sha256"] != expected_sha256 or blob["protocol_sha256"] != protocol_sha256:
        raise RestoreError(f"{path}: head {found[:12]} (protocol {blob['protocol_sha256'][:12]}) is not the expected "
                           f"{expected_sha256[:12]} under protocol {protocol_sha256[:12]}")
    return head


# ---------------------------------------------------------------------------------------------------------------------
# One SSL cycle
# ---------------------------------------------------------------------------------------------------------------------


def train_cycle(trainer: SSLTrainer, sampler: QuartetSampler, start: int, stop: int, workers: int,
                log: Callable[[str], None] = print) -> tuple[pd.DataFrame, pd.DataFrame]:
    """SSL updates ``start .. stop - 1``: batch ``t`` is the sampler's batch of update ``t`` (the clock).

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        One log row per update (loss terms, gradient norms, diagnostics, schedule values, batch identities and
        timings) and one input row per realized view (:data:`INPUT_COLUMNS`).

    Raises
    ------
    SkippedUpdate
        On the first skipped update; nothing is committed and the cycle must be re-run.

    .. code-block:: python

        log_rows, inputs = train_cycle(trainer, sampler, 0, 250, workers=8)
    """
    if trainer.update_index != start:
        raise ValueError(f"the trainer clock is at {trainer.update_index}, the cycle starts at {start}")
    loader = torch.utils.data.DataLoader(StepDataset(sampler, stop), batch_size=None, sampler=range(start, stop),
                                         num_workers=workers)
    rows, inputs = [], []
    device = trainer.device
    waited = time.perf_counter()
    epoch_rows: list[dict[str, Any]] = []
    for step, batch in zip(range(start, stop), loader, strict=True):
        wait = time.perf_counter() - waited
        started = time.perf_counter()
        result = trainer.step(batch)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        record = {"step": step, **result.metrics, **batch_digests(batch), "wait_seconds": wait,
                  "step_seconds": time.perf_counter() - started}
        if not result.applied:
            raise SkippedUpdate(f"update {step} ({sampler.arm}, seed {sampler.seed}) skipped: non-finite "
                                f"{result.metrics['non_finite']}; the cycle stops, the last committed boundary is kept")
        rows.append(record)
        epoch_rows.append(record)
        inputs.append(batch.views[INPUT_COLUMNS])
        if step + 1 == stop or (step + 1) % sampler.updates_per_epoch == 0:
            mean = {k: float(np.mean([r[k] for r in epoch_rows])) for k in ("loss", "teacher_entropy",
                                                                             "step_seconds", "wait_seconds")}
            log(f"  {sampler.arm} seed {sampler.seed} epoch {record['epoch']}: updates {epoch_rows[0]['step']}-{step}, "
                f"loss {mean['loss']:.4f}, teacher entropy {mean['teacher_entropy']:.3f}, {mean['step_seconds']:.3f} "
                f"s/update, data wait {mean['wait_seconds']:.3f} s")
            epoch_rows = []
        waited = time.perf_counter()
    return pd.DataFrame(rows), pd.concat(inputs, ignore_index=True)


# ---------------------------------------------------------------------------------------------------------------------
# Training-QA quartets: patch-token change and similarities
# ---------------------------------------------------------------------------------------------------------------------


@dataclass
class QA:
    """The realized training-QA quartets and the original encoder's tokens on them (and a repeat of it).

    .. code-block:: python

        qa = qa_inputs(manifest, s)
    """

    batch: QuartetBatch
    original_cls: Tensor | None = None
    original_patches: Tensor | None = None
    repeat_patches: Tensor | None = None

    @property
    def views(self) -> pd.DataFrame:
        """One row per realized frame in slot-major order (the order of the flattened tensor)."""
        return self.batch.views.sort_values(["slot", "position"], kind="stable").reset_index(drop=True)


def qa_inputs(manifest: pd.DataFrame, s: Settings) -> QA:
    """Realize the training-QA quartets once (QA seed, off-schedule epoch key) and verify them at the boundary.

    .. code-block:: python

        qa = qa_inputs(manifest, s)
        qa.batch.x.shape   # (4, 63, 3, 256, 256)
    """
    sampler = QuartetSampler(manifest, QA_ARM, s.qa_seed, s.batch, s.dose_range, StackCache(s.cache_bytes))
    batch = sampler.realize(sampler.plan(visit_items(qa_ids(manifest, s), epoch=s.qa_epoch)))
    verify_batch(batch)
    return QA(batch)


@torch.no_grad()
def qa_tokens(encoder: nn.Module, x: Tensor, device: torch.device, precision: str, batch: int
              ) -> tuple[Tensor, Tensor]:
    """Final normalized CLS ``[N, 384]`` and patch tokens ``[N, 256, 384]`` (CPU FP32) of the flattened QA frames.

    The same slot-major order and consecutive batches for every encoder, under the probe's feature scope.

    .. code-block:: python

        cls, patches = qa_tokens(original, qa.batch.x, device, "tf32", 64)
    """
    flat = x.flatten(0, 1)
    encoder.eval()
    cls, patches = [], []
    with feature_scope(device.type, feature_precision(device.type, precision)):
        for start in range(0, len(flat), batch):
            out = encoder.forward_features(flat[start:start + batch].to(device))
            cls.append(out["x_norm_clstoken"].float().cpu())
            patches.append(out["x_norm_patchtokens"].float().cpu())
    return torch.cat(cls), torch.cat(patches)


def qa_change(qa: QA, patches: Tensor, label: Mapping[str, Any]) -> pd.DataFrame:
    """Per frame and slot: ``|Z_enc - Z_orig|_F / |Z_orig|_F`` and the repeatability floor (FP32).

    .. code-block:: python

        change = qa_change(qa, ema_patches, {"arm": "physical_fixed", "seed": 0, "milestone": "epoch005"})
    """
    reference, repeat = qa.original_patches, qa.repeat_patches
    denominator = torch.linalg.vector_norm(reference.flatten(1), dim=1)
    change = torch.linalg.vector_norm((patches - reference).flatten(1), dim=1)
    floor = torch.linalg.vector_norm((repeat - reference).flatten(1), dim=1)
    zero = denominator == 0
    safe = torch.where(zero, torch.ones_like(denominator), denominator)
    views = qa.views
    return pd.DataFrame({**dict(label), "logical_id": views["logical_id"], "uuid": views["uuid"],
                         "depth_A": views["depth_A"], "slot": views["slot"], "role": views["role"],
                         "view_id": views["view_id"], "realized_sha256": views["realized_sha256"],
                         "z_original_norm": denominator.numpy(),
                         "change_rel": torch.where(zero, torch.nan, change / safe).numpy(),
                         "floor_rel": torch.where(zero, torch.nan, floor / safe).numpy(),
                         "zero_denominator": zero.numpy()})


def qa_similarity(qa: QA, cls: Tensor, patches: Tensor, label: Mapping[str, Any]) -> pd.DataFrame:
    """CLS cosine of positive pairs and of a matched different specimen; same-grid patch cosine and top-1 match.

    Pairs: slot 0 with slots 1-3 of the same quartet, and slot 0 with slot 0 of the next specimen (sorted order) at
    the same α and depth.

    .. code-block:: python

        sim = qa_similarity(qa, cls, patches, {"arm": "pretrained", "seed": None, "milestone": "step0"})
    """
    views = qa.views
    n = int(views["position"].max()) + 1
    meta = views[views["slot"] == 0].set_index("position")
    cls_n = torch.nn.functional.normalize(cls, dim=-1)
    patch_n = torch.nn.functional.normalize(patches, dim=-1)
    rows = []

    def pair(i: int, j: int, kind: str, position: int, other: int) -> None:
        grid = patch_n[i] @ patch_n[j].T
        top1 = (grid.argmax(dim=1) == torch.arange(len(grid))).float().mean()
        rows.append({**dict(label), "logical_id": meta.loc[position, "logical_id"], "kind": kind,
                     "other_logical_id": meta.loc[other, "logical_id"], "cls_cosine": float(cls_n[i] @ cls_n[j]),
                     "patch_cosine": float(grid.diagonal().mean()), "patch_top1": float(top1)})

    for position in range(n):
        for slot in (1, 2, 3):
            pair(position, slot * n + position, f"positive 0-{slot}", position, position)
        row = meta.loc[position]
        peers = meta[(meta["nominal_alpha_mrad"] == row["nominal_alpha_mrad"]) & (meta["depth_A"] == row["depth_A"])
                     & (meta["uuid"] != row["uuid"])].sort_values("uuid")
        if len(peers):
            later = peers[peers["uuid"] > row["uuid"]]
            other = int((later if len(later) else peers).index[0])
            pair(position, other, "different specimen", position, other)
    return pd.DataFrame(rows)


def qa_summary(change: pd.DataFrame) -> pd.DataFrame:
    """Median and quantiles of the patch-token change, and the repeatability floor, per arm, seed and milestone.

    .. code-block:: python

        qa_summary(pd.concat(changes))
    """
    rows = []
    for (arm, seed, milestone), g in change.groupby(["arm", "seed", "milestone"], dropna=False, sort=False):
        q = g["change_rel"].quantile([0.05, 0.25, 0.5, 0.75, 0.95]).to_numpy()
        rows.append({"arm": arm, "seed": seed, "milestone": milestone, "frames": len(g),
                     "zero_denominators": int(g["zero_denominator"].sum()), "change_q05": q[0], "change_q25": q[1],
                     "change_median": q[2], "change_q75": q[3], "change_q95": q[4],
                     "floor_median": float(g["floor_rel"].median()), "floor_max": float(g["floor_rel"].max()),
                     "floor_exact_zero": int((g["floor_rel"] == 0).sum())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# Boundary probe: what a restart must reproduce
# ---------------------------------------------------------------------------------------------------------------------


@torch.no_grad()
def boundary_probe(trainer: SSLTrainer, sampler: QuartetSampler, qa: QA, s: Settings, probe_precision: str
                   ) -> tuple[dict[str, Any], Tensor]:
    """The committed state's digests, the next batch's identities and loss (no step), and EMA tokens on QA frames.

    Returns
    -------
    tuple[dict[str, Any], Tensor]
        Scalars and digests, and the EMA patch tokens of the first ``restart.frames`` QA frames.

    .. code-block:: python

        record, tokens = boundary_probe(trainer, sampler, qa, s, "tf32")
    """
    record: dict[str, Any] = {"update_index": trainer.update_index, "model_sha256": state_digest(trainer.model),
                              "optimizer_sha256": optimizer_digest(trainer.optimizer)}
    if trainer.update_index < trainer.total_steps:
        batch = sampler.batch(trainer.update_index)
        values = trainer.values()
        x = batch.x.to(trainer.device)
        total, terms = trainer.model.losses(x[:N_GLOBAL], x, values["teacher_temp"], trainer.precision)
        record |= {f"next_{k}": v for k, v in batch_digests(batch).items()}
        record |= {"next_loss": float(total), "next_dino": float(terms["dino"]), "next_koleo_0":
                   float(terms["koleo_0"]), "next_koleo_1": float(terms["koleo_1"])}
    x = qa.batch.x.flatten(0, 1)[:s.restart_frames][None]
    _, tokens = qa_tokens(trainer.model.teacher["backbone"], x, trainer.device, probe_precision, s.restart_frames)
    record["ema_tokens_sha256"] = bytes_sha256(tokens)
    return record, tokens


def compare_probe(recorded: Mapping[str, Any], recorded_tokens: Tensor, found: Mapping[str, Any], tokens: Tensor,
                  s: Settings, context: str) -> pd.DataFrame:
    """Rows comparing a boundary probe after a reload or restart with the committed one.

    .. code-block:: python

        rows = compare_probe(meta["probe"], saved_tokens, probe, tokens, s, "new process")
    """
    rows = []

    def add(check: str, expected: Any, observed: Any, passed: bool) -> None:
        rows.append({"context": context, "update_index": recorded["update_index"], "check": check,
                     "expected": str(expected), "observed": str(observed), "passed": bool(passed)})

    for key in ("update_index", "model_sha256", "optimizer_sha256"):
        add(f"state {key}", recorded[key], found[key], recorded[key] == found[key])
    if "next_loss" in recorded:
        for key in ("next_ids_sha256", "next_signs_sha256", "next_doses_sha256", "next_views_sha256",
                    "next_realized_sha256"):
            add(key.replace("next_", "next batch "), recorded[key][:16], found[key][:16], recorded[key] == found[key])
        for key in ("next_loss", "next_dino", "next_koleo_0", "next_koleo_1"):
            a, b = float(recorded[key]), float(found[key])
            rel = abs(a - b) / max(abs(a), 1e-30)
            add(f"{key.replace('next_', 'next update ')} (no step)", f"{a!r} within {s.restart_rel:g} relative",
                f"{b!r} (relative {rel:.2e}, bitwise {a == b})", rel <= s.restart_rel)
    scale = float(torch.linalg.vector_norm(recorded_tokens))
    rel = float(torch.linalg.vector_norm(tokens - recorded_tokens)) / scale if scale > 0 else math.inf
    add("EMA patch tokens on QA frames", f"within {s.restart_rel:g} relative",
        f"relative {rel:.2e}, bitwise {bool(torch.equal(tokens, recorded_tokens))}", rel <= s.restart_rel)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# Milestone evaluation: fresh head, clean validation, mean-map floor
# ---------------------------------------------------------------------------------------------------------------------


@dataclass
class Evaluation:
    """One encoder's fresh head (or the reused one), its validation scores, floor and panel heatmaps.

    .. code-block:: python

        ev.metrics["f1"], ev.floor["f1"]
    """

    head: nn.Module
    history: pd.DataFrame
    metrics: dict[str, Any]
    readback_equal: bool
    floor: dict[str, Any]
    mean_map: np.ndarray
    panel_maps: dict[str, np.ndarray]
    frame_counts: pd.DataFrame
    sizes: pd.DataFrame
    seconds: dict[str, float]


def evaluate_encoder(encoder: nn.Module, inputs: Inputs, references: Mapping[str, pd.DataFrame], p: ProbeSettings,
                     canonical: Detector, stacks: StackCache, device: torch.device, directory: Path,
                     keep: Sequence[str], head: nn.Module | None = None, log: Callable[[str], None] = print
                     ) -> Evaluation:
    """Frozen features, a fresh head (unless ``head`` is given), validation scores with exports, and the floor.

    Parameters
    ----------
    encoder : nn.Module
        A frozen backbone (the original or an EMA snapshot reloaded from disk).
    inputs, references
        The verified probe frames, labels and targets, and each frame's A7 reference table.
    p : ProbeSettings
        The Stage 6 probe settings (budget, seeds, decoding).
    canonical : Detector
        The canonical head every fresh fit copies.
    stacks : StackCache
        Clean stacks of the probe frames.
    device : torch.device
        Feature and head device.
    directory : Path
        The evaluation's export partition.
    keep : Sequence[str]
        Validation frames whose heatmaps are kept for panels.
    head : nn.Module or None
        A head to score instead of fitting one (the reused pretrained baseline).
    log : callable
        Progress lines.

    .. code-block:: python

        ev = evaluate_encoder(encoder, inputs, references, p, canonical, stacks, device, directory, panel_ids)
    """
    timings: dict[str, float] = {}
    started = time.perf_counter()
    train, val = inputs.split("train"), inputs.split("validation")
    features = {"train": extract(encoder, train, p, device, stacks)[0],
                "validation": extract(encoder, val, p, device, stacks)[0]}
    timings["features"] = time.perf_counter() - started
    pos_weight = inputs.weight["pos_weight"]
    y, m = target_tensors(inputs, train, device)
    started = time.perf_counter()
    if head is None:
        fit, history = fit_fresh(canonical, p.optimizer, features["train"], y, m, list(train["frame_id"]), pos_weight,
                                 epochs=p.epochs, batch=p.batch, order_seed=p.order_seed)
        head = fit.head.eval().requires_grad_(False)
    else:
        head, history = head.to(device), pd.DataFrame()
    timings["fit"] = time.perf_counter() - started
    # The content-free floor: the head's mean training heatmap, the same map for every frame.
    train_maps, _, _ = heatmaps(head, features["train"], y, m, pos_weight, p.batch)
    mean_map = train_maps.mean(axis=0, dtype=np.float64).astype(np.float32)
    del train_maps, y, m
    y, m = target_tensors(inputs, val, device)
    maps, sums, counts = heatmaps(head, features["validation"], y, m, pos_weight, p.batch)
    del y, m, features
    started = time.perf_counter()
    scores = [score_frame(fid, candidates(maps[i], geometric_mask(float(alpha)), p.decode), references[fid], p.decode,
                          float(sums[i]), int(counts[i]))
              for i, (fid, alpha) in enumerate(zip(val["frame_id"], val["alpha_eff_mrad"], strict=True))]
    tables = export_tables(val[FRAME_COLUMNS], scores)
    sizes = write_exports(tables, directory, p.row_group_rows)
    n_bins = len(inputs.edges) + 1
    metrics = metrics_from_tables(tables, n_bins=n_bins)
    readback = metrics_from_tables(read_exports(directory), n_bins=n_bins)
    floor = metrics_from_tables(score_maps(mean_map, val, references, p.decode), n_bins=n_bins)
    timings["score"] = time.perf_counter() - started
    keep_set = set(keep)
    panel_maps = {fid: maps[i] for i, fid in enumerate(val["frame_id"]) if fid in keep_set}
    log(f"  validation F1@0.5 {_fmt(metrics['f1'])} (mean-map floor {_fmt(floor['f1'])}), AP {_fmt(metrics['ap'])} "
        f"(floor {_fmt(floor['ap'])}), loss {_fmt(metrics['heatmap_loss'])}; {sum(timings.values()):.0f} s")
    counts_table = tables["frames"][["frame_id", "n_references", "n_candidates", "n_predictions", "tp", "fp", "fn",
                                     "eligible_pixels", "heatmap_loss_sum"]]
    return Evaluation(head, history, metrics, json.dumps(metrics, sort_keys=True) == json.dumps(readback,
                                                                                               sort_keys=True),
                      floor, mean_map, panel_maps, counts_table, sizes, timings)


def save_evaluation(ev: Evaluation, out: Path, protocol_sha256: str, record: Mapping[str, Any]) -> dict[str, Any]:
    """Write the head, fit history, mean map, panel heatmaps and ``metrics.json`` (written last: the completion mark).

    .. code-block:: python

        save_evaluation(ev, paths.milestones / "epoch005", protocol_sha, {"arm": arm, "seed": seed, ...})
    """
    out.mkdir(parents=True, exist_ok=True)
    head_sha = save_head(ev.head, out / "head.pt", protocol_sha256)
    replace_atomically(out / "fit_history.csv", ev.history.to_csv(index=False, lineterminator="\n"))
    np.save(out / "mean_map.npy", ev.mean_map)
    np.savez_compressed(out / "panel_heatmaps.npz", **{safe_id(k): v for k, v in ev.panel_maps.items()})
    replace_atomically(out / "frame_counts.csv", ev.frame_counts.to_csv(index=False, lineterminator="\n"))
    fit = ({"updates": len(ev.history), "epochs": int(ev.history["epoch"].nunique()),
            "batch_sha256": fingerprint(ev.history["batch_sha256"].tolist()),
            "loss_first": float(ev.history["loss"].iloc[0]), "loss_last": float(ev.history["loss"].iloc[-1])}
           if len(ev.history) else {"updates": 0, "reused": True})
    payload = {**dict(record), "protocol_sha256": protocol_sha256, "head_sha256": head_sha,
               "head_file": str(out / "head.pt"), "metrics": ev.metrics, "readback_equal": ev.readback_equal,
               "floor": ev.floor, "fit": fit, "exports": ev.sizes.to_dict("records"), "seconds": ev.seconds,
               "job": job_id(), "written_utc": _now()}
    _json(out / "metrics.json", _clean(payload))
    return payload


# ---------------------------------------------------------------------------------------------------------------------
# Ranking and best
# ---------------------------------------------------------------------------------------------------------------------


def rank_milestones(records: Sequence[Mapping[str, Any]], planned: Sequence[str]) -> pd.DataFrame:
    """Rank one run's evaluated milestones: highest F1@0.5, then lower eligible-pixel loss, then earlier epoch.

    .. code-block:: python

        ranking = rank_milestones(records, ["epoch005", "epoch010"])
    """
    rows = []
    for r in records:
        m = r["metrics"]
        rows.append({"arm": r["arm"], "seed": r["seed"], "milestone": r["milestone"], "epoch": r["epoch"],
                     "update": r["update"], "f1": m["f1"], "heatmap_loss": m["heatmap_loss"],
                     "precision": m["precision"], "recall": m["recall"], "ap": m["ap"],
                     "median_error_px": m["median_error_px"], "floor_f1": r["floor"]["f1"],
                     "floor_ap": r["floor"]["ap"], "snapshot_sha256": r["snapshot"]["file_sha256"],
                     "head_sha256": r["head_sha256"]})
    table = pd.DataFrame(rows)
    # Undefined F1 or loss ranks last.
    key = table.assign(_f1=table["f1"].fillna(-math.inf), _loss=table["heatmap_loss"].fillna(math.inf))
    table = table.loc[key.sort_values(["_f1", "_loss", "epoch"], ascending=[False, True, True], kind="stable").index]
    table = table.reset_index(drop=True)
    table.insert(0, "rank", range(1, len(table) + 1))
    table.insert(1, "selected", table["rank"] == 1)
    table["final"] = sorted(table["milestone"]) == sorted(planned)
    return table[RANK_COLUMNS]


def update_best(paths: RunPaths, ranking: pd.DataFrame, records: Mapping[str, Mapping[str, Any]],
                baseline: Mapping[str, Any]) -> dict[str, Any]:
    """Save the current winner as ``best``: the full EMA snapshot, its exact fresh head and the baseline identity.

    .. code-block:: python

        best = update_best(paths, ranking, records, baseline)
    """
    winner = ranking.iloc[0]
    record = records[winner["milestone"]]
    path = paths.best / "best.json"
    if path.exists():
        current = _read_json(path)
        if current["milestone"] == winner["milestone"] and current["final"] == bool(winner["final"]):
            return current
    encoder_sha = copy_atomic(Path(record["snapshot"]["path"]), paths.best / "encoder.pt")
    head_sha = copy_atomic(Path(record["head_file"]), paths.best / "head.pt")
    if encoder_sha != record["snapshot"]["file_sha256"]:
        raise RestoreError(f"{paths.best / 'encoder.pt'}: copy differs from the snapshot")
    best = {"arm": record["arm"], "seed": record["seed"], "milestone": winner["milestone"],
            "epoch": int(winner["epoch"]), "update": int(winner["update"]), "final": bool(winner["final"]),
            "rule": "highest validation F1@0.5, then lower eligible-pixel loss, then earlier epoch",
            "metrics": record["metrics"], "floor": record["floor"], "encoder_file_sha256": encoder_sha,
            "encoder_state_sha256": record["snapshot"]["state_sha256"], "head_file_sha256": head_sha,
            "head_sha256": record["head_sha256"], "protocol_sha256": record["protocol_sha256"],
            "rope_augmentation": dict.fromkeys(ROPE_AUGMENTATION), "baseline": dict(baseline), "written_utc": _now()}
    _json(path, _clean(best))
    return best


# ---------------------------------------------------------------------------------------------------------------------
# The job context, the paired baseline and milestone panels
# ---------------------------------------------------------------------------------------------------------------------


@dataclass
class Context:
    """Everything one job shares across runs: inputs, encoders, the protocol, QA tokens and the baseline.

    .. code-block:: python

        ctx = prepare(cfg, s, manifest, device)
    """

    cfg: Mapping[str, Any]
    s: Settings
    p: ProbeSettings
    plan: dict[str, Any]
    plan_sha256: str
    manifest: pd.DataFrame
    inputs: Inputs
    references: dict[str, pd.DataFrame]
    stacks: StackCache
    original: nn.Module
    canonical: Detector
    protocol_sha256: str
    qa: QA
    device: torch.device
    precision: str
    panel_ids: list[str]
    log: Callable[[str], None] = print
    baseline: dict[str, Any] = field(default_factory=dict)
    done: list[dict[str, Any]] = field(default_factory=list)


def load_probe_inputs(cfg: Mapping[str, Any], p: ProbeSettings) -> Inputs:
    """The verified Stage 3 probe frames (train and validation only), their labels and targets.

    .. code-block:: python

        inputs = load_probe_inputs(cfg, p)
    """
    inputs = load_inputs(cfg, p)
    build_targets(inputs, p)
    return inputs


def run_protocol(ctx_root: Path, protocol: Mapping[str, Any]) -> str:
    """Write the run's ``probe_protocol.json`` once (before any validation score); refuse a changed protocol later.

    Raises
    ------
    PlanMismatch
        If a later job recomputes a different protocol (another device, flags or inputs).

    .. code-block:: python

        protocol_sha = run_protocol(run_root(s), protocol)
    """
    path = ctx_root / "probe_protocol.json"
    digest = fingerprint(protocol)
    if path.exists():
        stored = _read_json(path)
        if stored["protocol_sha256"] != digest:
            differing = sorted(k for k in protocol if fingerprint(protocol[k]) != fingerprint(stored["protocol"][k]))
            raise PlanMismatch(f"{path}: this job's probe protocol {digest[:12]} differs from the run's "
                               f"{stored['protocol_sha256'][:12]} in {differing}")
        return digest
    return write_protocol(protocol, ctx_root)


def prepare(cfg: Mapping[str, Any], s: Settings, plan: dict[str, Any], plan_sha: str, manifest: pd.DataFrame,
            device: torch.device, log: Callable[[str], None] = print) -> Context:
    """Load the probe inputs, the original encoder and canonical head, fix the run's protocol and realize the QA set.

    .. code-block:: python

        ctx = prepare(cfg, s, plan, plan_sha, manifest, device)
    """
    p = probe_settings(cfg)
    inputs = load_probe_inputs(cfg, p)
    references = {f: reference_table(inputs.labels[f], inputs.edges) for f in inputs.frames["frame_id"]}
    original, _ = build_backbone(cfg["backbone"], device)
    canonical = canonical_head(p.probe_seed)
    root = run_root(s)
    protocol_sha = run_protocol(root, make_protocol(cfg, p, inputs, canonical, device))
    qa = qa_inputs(manifest, s)
    precision = s.precision if device.type == "cuda" else "fp32"
    qa.original_cls, qa.original_patches = qa_tokens(original, qa.batch.x, device, p.feature_precision,
                                                     p.extraction_batch)
    _, qa.repeat_patches = qa_tokens(original, qa.batch.x, device, p.feature_precision, p.extraction_batch)
    panel_ids = list(inputs.panels.loc[inputs.panels["split"] == "validation", "frame_id"])
    log(f"run {s.run_id}: protocol {protocol_sha[:12]} (verified Stage 6 {s.baseline_protocol_sha256[:12]}), "
        f"{len(qa.views)} QA frames, {len(panel_ids)} validation panel frames")
    return Context(cfg, s, p, plan, plan_sha, manifest, inputs, references, StackCache(s.cache_bytes), original,
                   canonical, protocol_sha, qa, device, precision, panel_ids, log)


def paired_baseline(ctx: Context) -> dict[str, Any]:
    """The step-0 reference: the verified Stage 6 head if the protocol matches (else one fit here), its validation
    scores and floor, and the QA repeatability floor. Idempotent.

    .. code-block:: python

        ctx.baseline = paired_baseline(ctx)
    """
    s, out = ctx.s, run_root(ctx.s) / "baseline"
    if (out / "baseline.json").exists():
        return _read_json(out / "baseline.json")
    reuse = ctx.protocol_sha256 == s.baseline_protocol_sha256
    head = None
    if reuse:
        head = load_head(s.baseline_dir / "heads" / "pretrained_head.pt", s.baseline_head_sha256, ctx.protocol_sha256)
    ctx.log(f"baseline: {'reusing' if reuse else 'fitting'} the pretrained head (protocol {ctx.protocol_sha256[:12]})")
    ev = evaluate_encoder(ctx.original, ctx.inputs, ctx.references, ctx.p, ctx.canonical, ctx.stacks, ctx.device,
                          export_dir(s, "validation", REFERENCE, None, STEP0), ctx.panel_ids, head=head, log=ctx.log)
    stage6 = _read_json(s.baseline_dir / "stage_06.json")["baseline"]
    reproduced = None
    if reuse:
        verified = pd.read_parquet(s.baseline_dir / "exports" / "run=stage06_baseline" / "split=validation"
                                   / "arm=pretrained" / "milestone=step0" / "regime=clean" / "frames.parquet")
        columns = ["tp", "fp", "fn", "n_candidates"]
        same_counts = (list(verified["frame_id"]) == list(ev.frame_counts["frame_id"])
                       and np.array_equal(verified[columns].to_numpy(np.int64), ev.frame_counts[columns].to_numpy(np.int64)))
        reproduced = {"metrics_equal": json.dumps(_clean(ev.metrics), sort_keys=True)
                      == json.dumps(_clean(stage6["splits"]["validation"]["metrics"]), sort_keys=True),
                      "frame_counts_equal": bool(same_counts)}
    change = qa_change(ctx.qa, ctx.qa.original_patches, {"arm": REFERENCE, "seed": None, "milestone": STEP0})
    similarity = qa_similarity(ctx.qa, ctx.qa.original_cls, ctx.qa.original_patches,
                               {"arm": REFERENCE, "seed": None, "milestone": STEP0})
    out.mkdir(parents=True, exist_ok=True)
    change.to_parquet(out / "qa_change.parquet", index=False)
    similarity.to_parquet(out / "qa_similarity.parquet", index=False)
    record = {"arm": REFERENCE, "seed": None, "milestone": STEP0, "epoch": 0, "update": 0, "label": REFERENCE_LABEL,
              "reused_stage6": reuse, "stage6_protocol_sha256": s.baseline_protocol_sha256,
              "stage6_head_sha256": s.baseline_head_sha256, "stage6_reproduced": reproduced,
              "encoder_state_sha256": tensor_sha256(ctx.original),
              "stage6_encoder_state_sha256": stage6["encoder_state_sha256"]}
    payload = save_evaluation(ev, out, ctx.protocol_sha256, record)
    baseline = {**payload, "qa_floor": _clean(qa_summary(change).iloc[0].to_dict())}
    _json(out / "baseline.json", _clean(baseline))
    return baseline


def baseline_identity(baseline: Mapping[str, Any]) -> dict[str, Any]:
    """The reference identity carried by every ``best``: protocol, head, encoder and its validation F1.

    .. code-block:: python

        baseline_identity(ctx.baseline)
    """
    return {k: baseline[k] for k in ("protocol_sha256", "head_sha256", "encoder_state_sha256", "reused_stage6")} | {
        "validation_f1": baseline["metrics"]["f1"], "validation_ap": baseline["metrics"]["ap"]}


def milestone_records(s: Settings, arm: str, seed: int) -> dict[str, dict[str, Any]]:
    """The completed milestone evaluations of one run, by milestone name.

    .. code-block:: python

        records = milestone_records(s, "physical_fixed", 0)
    """
    paths = run_paths(s, arm, seed)
    return {p.parent.name: _read_json(p) for p in sorted(paths.milestones.glob("*/metrics.json"))}


def milestone_panels(ctx: Context, seed: int, milestone: Mapping[str, Any]) -> list[Path]:
    """Validation panels of one seed and milestone: ``pretrained`` plus every adapted arm, once all are evaluated.

    Each row is re-scored from its saved heatmap; ``panel_counts.csv`` compares its TP/FP/FN with the exported table.

    .. code-block:: python

        milestone_panels(ctx, 0, {"name": "epoch005", "epoch": 5, "update": 250})
    """
    s, name = ctx.s, milestone["name"]
    figures = run_root(s) / "figures"
    marker = figures / f"validation_paired_seed{seed}_{name}_panel_counts.csv"
    if marker.exists():
        return []
    rows_by_arm: dict[str, tuple[str, Path, Path]] = {
        REFERENCE: (REFERENCE_LABEL, run_root(s) / "baseline" / "panel_heatmaps.npz",
                    export_dir(s, "validation", REFERENCE, None, STEP0))}
    for arm in s.arms:
        out = run_paths(s, arm, seed).milestones / name
        if not (out / "metrics.json").exists():
            return []
        rows_by_arm[arm] = (f"{arm} · seed {seed} · epoch {milestone['epoch']} · update {milestone['update']}",
                            out / "panel_heatmaps.npz", export_dir(s, "validation", arm, seed, name))
    frames = ctx.inputs.frames.set_index("frame_id", drop=False)
    loaded = {arm: (label, np.load(npz), pd.read_parquet(d / "frames.parquet").set_index("frame_id"))
              for arm, (label, npz, d) in rows_by_arm.items()}
    paths, counts = [], []
    for frame_id in ctx.panel_ids:
        row = frames.loc[frame_id].to_dict()
        plane = ctx.stacks.plane(row)[0]
        pots, _, _ = read_target_plane(row)
        arms = []
        for arm, (label, maps, table) in loaded.items():
            heatmap = maps[safe_id(frame_id)]
            scored = score_frame(frame_id, candidates(heatmap, geometric_mask(float(row["alpha_eff_mrad"])),
                                                      ctx.p.decode), ctx.references[frame_id], ctx.p.decode)
            arms.append(PanelRow(label, heatmap, scored))
            shown = scored.counts()
            counts.append({"seed": seed, "milestone": name, "frame_id": frame_id, "arm": arm,
                           **{k: shown[k] for k in ("tp", "fp", "fn")},
                           **{f"table_{k}": int(table.loc[frame_id, k]) for k in ("tp", "fp", "fn")},
                           "counts_match": all(shown[k] == int(table.loc[frame_id, k]) for k in ("tp", "fp", "fn"))})
        paths.append(panel_figure(row, log_window(torch.from_numpy(plane)).numpy(), pots, ctx.inputs.labels[frame_id],
                                  arms, ctx.p.decode.match_radius_px, figures,
                                  f"validation_paired_seed{seed}_{name}_{safe_id(frame_id)}_panel"))
    # Written last: the marker that this seed and milestone's panels are complete.
    replace_atomically(marker, pd.DataFrame(counts).to_csv(index=False, lineterminator="\n"))
    return paths


# ---------------------------------------------------------------------------------------------------------------------
# One run (arm, seed): restore, verify the restart, train one cycle, commit, evaluate
# ---------------------------------------------------------------------------------------------------------------------


def _append_rows(path: Path, table: pd.DataFrame) -> None:
    previous = pd.read_csv(path) if path.exists() else pd.DataFrame()
    replace_atomically(path, pd.concat([previous, table], ignore_index=True).to_csv(index=False, lineterminator="\n"))


def _milestone_meta(ctx: Context, arm: str, seed: int, m: Mapping[str, Any]) -> dict[str, Any]:
    return {"run_id": ctx.s.run_id, "plan_sha256": ctx.plan_sha256, "arm": arm, "seed": int(seed),
            "milestone": m["name"], "cycle": m["cycle"], "epoch": m["epoch"], "update": m["update"],
            "label": f"{arm} · seed {seed} · epoch {m['epoch']} · update {m['update']}"}


def evaluate_milestone(ctx: Context, arm: str, seed: int, m: Mapping[str, Any], live: nn.Module | None = None
                       ) -> dict[str, Any]:
    """Evaluate one committed milestone from its snapshot on disk (idempotent); rank the run and update ``best``.

    With ``live`` (the in-memory EMA backbone at that milestone) the reloaded snapshot's validation panel features
    must equal the live ones: the export/reload check.

    .. code-block:: python

        evaluate_milestone(ctx, "physical_fixed", 0, plan["horizon"]["milestones"][0], trainer.model.teacher["backbone"])
    """
    s, paths = ctx.s, run_paths(ctx.s, arm, seed)
    out = paths.milestones / m["name"]
    if not (out / "metrics.json").exists():
        snapshot = _read_json(out / "snapshot.json")
        encoder = load_encoder(ctx.cfg, Path(snapshot["path"]), ctx.device, snapshot["file_sha256"])
        reload = {"compared": live is not None}
        if live is not None:
            frames = ctx.inputs.frames.set_index("frame_id", drop=False).loc[ctx.panel_ids].reset_index(drop=True)
            reloaded = extract(encoder, frames, ctx.p, ctx.device, ctx.stacks)[0]
            in_memory = extract(live, frames, ctx.p, ctx.device, ctx.stacks)[0]
            reload |= {"frames": len(frames), "bitwise_equal": bool(torch.equal(reloaded, in_memory)),
                       "max_abs_diff": float((reloaded - in_memory).abs().max()),
                       "rel_diff": float(torch.linalg.vector_norm(reloaded - in_memory)
                                         / torch.linalg.vector_norm(in_memory))}
        ctx.log(f"{arm} seed {seed} {m['name']}: fresh head and clean validation")
        ev = evaluate_encoder(encoder, ctx.inputs, ctx.references, ctx.p, ctx.canonical, ctx.stacks, ctx.device,
                              export_dir(s, "validation", arm, seed, m["name"]), ctx.panel_ids, log=ctx.log)
        cls, patches = qa_tokens(encoder, ctx.qa.batch.x, ctx.device, ctx.p.feature_precision, ctx.p.extraction_batch)
        label = {"arm": arm, "seed": int(seed), "milestone": m["name"]}
        change = qa_change(ctx.qa, patches, label)
        change.to_parquet(out / "qa_change.parquet", index=False)
        qa_similarity(ctx.qa, cls, patches, label).to_parquet(out / "qa_similarity.parquet", index=False)
        record = {**_milestone_meta(ctx, arm, seed, m), "snapshot": snapshot, "reload": reload,
                  "qa": _clean(qa_summary(change).iloc[0].to_dict())}
        save_evaluation(ev, out, ctx.protocol_sha256, record)
        del encoder
    records = milestone_records(s, arm, seed)
    ranking = rank_milestones(list(records.values()), [x["name"] for x in ctx.plan["horizon"]["milestones"]])
    replace_atomically(paths.ranking, ranking.to_csv(index=False, lineterminator="\n"))
    update_best(paths, ranking, records, baseline_identity(ctx.baseline))
    milestone_panels(ctx, seed, m)
    return records[m["name"]]


def run_one(ctx: Context, arm: str, seed: int, action: str) -> dict[str, Any]:
    """One call on one run: restore and verify the restart, finish pending evaluations, then train and evaluate the
    next cycle; a completed run reports its committed result.

    Raises
    ------
    RestoreError
        For ``resume`` without a committed boundary, or a checkpoint that does not restore exactly.

    .. code-block:: python

        summary = run_one(ctx, "physical_fixed", 0, "run_one_cycle")
    """
    s, cfg, log = ctx.s, ctx.cfg, ctx.log
    paths = run_paths(s, arm, seed)
    sampler = make_sampler(ctx.manifest, s, arm, seed)
    if sampler.fingerprint() != ctx.plan["samplers"][f"{arm}/seed{seed}"]:
        raise PlanMismatch(f"{arm} seed {seed}: sampler fingerprint differs from the plan")
    clock = ctx.plan["horizon"]
    schedules = build_schedules(cfg["model"], clock["total_updates"], s.batch)
    record = read_latest(paths)
    summary: dict[str, Any] = {"arm": arm, "seed": seed, "action": action}
    if record is None:
        if action == "resume":
            raise RestoreError(f"{paths.latest}: nothing committed to resume; use run_one_cycle")
        trainer = new_trainer(cfg, s, seed, schedules, ctx.device, ctx.precision)
    else:
        trainer = restore(cfg, s, paths, record, seed, schedules, ctx.device, ctx.precision)
        token_file = paths.checkpoints / record["probe_tokens"]
        if not token_file.exists():
            raise RestoreError(f"{token_file}: the committed boundary probe is missing")
        recorded_tokens = torch.load(token_file, weights_only=True)
        probe, tokens = boundary_probe(trainer, sampler, ctx.qa, s, ctx.p.feature_precision)
        rows = compare_probe(record["probe"], recorded_tokens, probe, tokens, s, f"new process (job {job_id()})")
        _append_rows(paths.restart, rows.assign(job=job_id()))
        log(f"{arm} seed {seed}: restored update {trainer.update_index}; restart checks "
            f"{int(rows['passed'].sum())}/{len(rows)} passed")
        summary["restart_passed"] = bool(rows["passed"].all())
    committed = trainer.update_index
    milestones = clock["milestones"]
    for m in milestones:
        if m["update"] <= committed:
            evaluate_milestone(ctx, arm, seed, m, trainer.model.teacher["backbone"] if m["update"] == committed
                               else None)
    upcoming = [m for m in milestones if m["update"] > committed]
    if not upcoming:
        log(f"{arm} seed {seed}: complete at update {committed}; reporting the committed result")
        summary |= {"trained": False, "update_index": committed}
        return summary
    m = upcoming[0]
    log(f"{arm} seed {seed}: cycle {m['cycle']}, updates {committed}-{m['update'] - 1}")
    started = time.time()
    log_table, inputs = train_cycle(trainer, sampler, committed, m["update"], s.workers, log)
    paths.logs.mkdir(parents=True, exist_ok=True)
    replace_atomically(paths.logs / f"ssl_cycle{m['cycle']}.csv", log_table.to_csv(index=False, lineterminator="\n"))
    inputs.to_parquet(paths.logs / f"inputs_cycle{m['cycle']}.parquet", index=False)
    meta = _milestone_meta(ctx, arm, seed, m)
    out = paths.milestones / m["name"]
    out.mkdir(parents=True, exist_ok=True)
    snapshot = save_snapshot(paths.snapshots / f"{m['name']}.pt", trainer.model.teacher["backbone"], meta)
    _json(out / "snapshot.json", snapshot)
    probe, tokens = boundary_probe(trainer, sampler, ctx.qa, s, ctx.p.feature_precision)
    token_name = f"probe_tokens_update{trainer.update_index:06d}.pt"
    save_atomic(tokens, paths.checkpoints / token_name)
    for old in paths.checkpoints.glob("probe_tokens_update*.pt"):
        if old.name != token_name:
            old.unlink()
    committed_record = commit_latest(paths, trainer, {
        **meta, "update_index": trainer.update_index, "total_updates": clock["total_updates"],
        "model_sha256": probe["model_sha256"], "optimizer_sha256": probe["optimizer_sha256"],
        "schedules_sha256": ctx.plan["ssl"]["schedules_sha256"], "sampler_sha256": fingerprint(sampler.fingerprint()),
        "protocol_sha256": ctx.protocol_sha256, "identities": ctx.plan["identities"], "probe": probe,
        "probe_tokens": token_name, "snapshot": snapshot, "precision": ctx.precision,
        "scaler": "none: BF16 autocast needs no loss scaling", "job": job_id(),
        "rng": "torch CPU/CUDA generator states in the checkpoint; every view draw is keyed (replayable)",
        "cycle_seconds": time.time() - started})
    log(f"{arm} seed {seed}: committed update {trainer.update_index} ({committed_record['checkpoint']})")
    # The same-process reload: the committed file must give back this state and boundary.
    reloaded = restore(cfg, s, paths, committed_record, seed, schedules, ctx.device, ctx.precision)
    found, found_tokens = boundary_probe(reloaded, sampler, ctx.qa, s, ctx.p.feature_precision)
    rows = compare_probe(probe, tokens, found, found_tokens, s, "same process, reloaded after commit")
    _append_rows(paths.restart, rows.assign(job=job_id()))
    del reloaded
    gc.collect()
    evaluate_milestone(ctx, arm, seed, m, trainer.model.teacher["backbone"])
    summary |= {"trained": True, "update_index": trainer.update_index, "milestone": m["name"],
                "reload_passed": bool(rows["passed"].all()), "cycle_seconds": time.time() - started}
    del trainer
    gc.collect()
    if ctx.device.type == "cuda":
        torch.cuda.empty_cache()
    return summary


# ---------------------------------------------------------------------------------------------------------------------
# Unit 7b: the selection lock, then the locked test
# ---------------------------------------------------------------------------------------------------------------------


def _now_precise() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


def locked_root(s: Settings) -> Path:
    """The locked test's directory ``<run>/locked_test``.

    .. code-block:: python

        locked_root(s) / "test_inputs.json"
    """
    return run_root(s) / "locked_test"


def model_key(arm: str, seed: int | None) -> str:
    """The name of one locked model: ``pretrained`` or ``<arm>_seed<k>``.

    .. code-block:: python

        model_key("physical_fixed", 0)   # 'physical_fixed_seed0'
    """
    return REFERENCE if seed is None else f"{arm}_seed{int(seed)}"


def locked_models(s: Settings, plan: Mapping[str, Any], baseline: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The models of the locked test: the step-0 reference, then each adapted arm's validation winner per SSL seed.

    Each entry names the encoder, head and mean training map files with their SHA-256 (read now), the milestone and
    the validation scores.

    Raises
    ------
    LockError
        If a planned run is not final (committed update, evaluated milestones, ``best``), or its ``best`` differs from
        the ranking recomputed from ``metrics.json`` or from its own recorded file digests.

    .. code-block:: python

        models = locked_models(s, plan, baseline)   # pretrained, poisson_only_seed0, physical_fixed_seed0, ...
    """
    planned = [m["name"] for m in plan["horizon"]["milestones"]]
    total = plan["horizon"]["total_updates"]
    base = run_root(s) / "baseline"
    models = [{"key": REFERENCE, "arm": REFERENCE, "seed": None, "milestone": STEP0, "epoch": 0, "update": 0,
               "label": REFERENCE_LABEL, "encoder_file": None, "encoder_file_sha256": None,
               "encoder_state_sha256": baseline["encoder_state_sha256"], "head_file": str(base / "head.pt"),
               "head_file_sha256": sha256_file(base / "head.pt"), "head_sha256": baseline["head_sha256"],
               "mean_map_file": str(base / "mean_map.npy"), "mean_map_sha256": sha256_file(base / "mean_map.npy"),
               "validation": {k: baseline["metrics"][k] for k in ("f1", "ap", "heatmap_loss")}}]
    problems = []
    for seed in s.seeds:
        for arm in s.arms:
            paths, scope = run_paths(s, arm, seed), f"{arm}/seed{seed}"
            committed = (read_latest(paths) or {}).get("update_index", 0)
            records = milestone_records(s, arm, seed)
            if committed != total or sorted(records) != sorted(planned) or not (paths.best / "best.json").exists():
                problems.append(f"{scope} is not final (update {committed} of {total}, evaluated {sorted(records)})")
                continue
            best = _read_json(paths.best / "best.json")
            winner = rank_milestones(list(records.values()), planned)["milestone"].iloc[0]
            files = {"encoder": sha256_file(paths.best / "encoder.pt"), "head": sha256_file(paths.best / "head.pt")}
            if (not best["final"] or best["milestone"] != winner or files["encoder"] != best["encoder_file_sha256"]
                    or files["head"] != best["head_file_sha256"]):
                problems.append(f"{scope}: best.json ({best['milestone']}, final {best['final']}) differs from the "
                                f"recomputed winner {winner} or from its own files")
                continue
            out = paths.milestones / best["milestone"]
            models.append({"key": model_key(arm, seed), "arm": arm, "seed": int(seed), "milestone": best["milestone"],
                           "epoch": best["epoch"], "update": best["update"],
                           "label": records[best["milestone"]]["label"], "encoder_file": str(paths.best / "encoder.pt"),
                           "encoder_file_sha256": files["encoder"], "encoder_state_sha256": best["encoder_state_sha256"],
                           "head_file": str(paths.best / "head.pt"), "head_file_sha256": files["head"],
                           "head_sha256": best["head_sha256"], "mean_map_file": str(out / "mean_map.npy"),
                           "mean_map_sha256": sha256_file(out / "mean_map.npy"),
                           "validation": {k: best["metrics"][k] for k in ("f1", "ap", "heatmap_loss")}})
    if problems:
        raise LockError("the selection cannot be locked: " + "; ".join(problems))
    return models


def lock_selection(s: Settings, plan: Mapping[str, Any], plan_sha256: str, protocol_sha256: str,
                   decoding: Mapping[str, Any], baseline: Mapping[str, Any]) -> dict[str, Any]:
    """Write ``selection_lock.json`` once, before any test frame is opened; a later call checks it is unchanged.

    The lock holds the locked models (:func:`locked_models`), the arm choices, seeds, contrasts, decoding settings,
    baseline identity and the plan and protocol SHA-256; ``lock_sha256`` is their fingerprint.

    Raises
    ------
    LockError
        If a run is not final, or the selection recomputed now differs from the stored lock.

    .. code-block:: python

        lock = lock_selection(s, plan, plan_sha, protocol_sha, p.decode.protocol(), baseline)
    """
    content = _clean({"run_id": s.run_id, "plan_sha256": plan_sha256, "protocol_sha256": protocol_sha256,
                      "rule": plan["selection"]["rule"],
                      "arms": {"reference": REFERENCE, "adapted": list(s.arms), "optional_not_run": list(s.optional_arms)},
                      "seeds": list(s.seeds), "contrasts": plan["contrasts"], "decoding": dict(decoding),
                      "baseline": baseline_identity(baseline), "models": locked_models(s, plan, baseline)})
    digest = fingerprint(content)
    path = run_root(s) / LOCK_FILE
    if path.exists():
        stored = _read_json(path)
        if stored["lock_sha256"] != digest:
            differing = sorted(k for k in content if fingerprint(content[k]) != fingerprint(stored["content"].get(k)))
            raise LockError(f"{path}: the selection now differs from the lock {stored['lock_sha256'][:12]} in "
                            f"{differing}; a changed selection needs a new run and a new holdout")
        return stored
    lock = {"lock_sha256": digest, "locked_utc": _now_precise(), "job": job_id(), "content": content}
    _json(path, lock)
    return lock


def pair_test_views(manifest: pd.DataFrame, frames: pd.DataFrame) -> pd.DataFrame:
    """One clean nominal view (slot 0, baseline, generated stack) per frozen Stage 1 test frame, joined to its frame.

    Raises
    ------
    ValueError
        If the manifest's test views are not exactly the frozen test frames, or a view's split, sim ID, α or depth
        differ from its frame.

    .. code-block:: python

        views = pair_test_views(manifest, frozen_frames(cfg))
    """
    wanted = frames[frames["split"] == TEST]
    nominal = manifest[(manifest["slot"] == "0") & (manifest["role"] == "baseline") & (manifest["split"] == TEST)
                       & (manifest["source"] == "generated")]
    if not len(wanted) or not nominal["logical_id"].is_unique or set(nominal["logical_id"]) != set(wanted["frame_id"]):
        raise ValueError(f"{len(nominal)} nominal test views ({nominal['logical_id'].nunique()} distinct) for "
                         f"{len(wanted)} frozen test frames")
    columns = ["frame_id", "split", "alpha_mrad", "sim_id", "depth_index", "depth_A", "depth_band"]
    views = wanted[columns].merge(nominal, left_on="frame_id", right_on="logical_id", how="inner",
                                  suffixes=("_frame", ""), validate="one_to_one")
    differ = ((views["split_frame"] != views["split"]) | (views["sim_id_frame"] != views["sim_id"])
              | (views["alpha_mrad"] != views["nominal_alpha_mrad"])
              | (views["depth_index_frame"] != views["depth_index"]) | (views["depth_A_frame"] != views["depth_A"]))
    if differ.any():
        raise ValueError(f"{int(differ.sum())} test views differ from their frozen frame, e.g. "
                         f"{views.loc[differ, 'frame_id'].iloc[0]}")
    views = views.drop(columns=[c for c in views.columns if c.endswith("_frame")])
    return views.sort_values("frame_id").reset_index(drop=True)


def locked_test_views(cfg: Mapping[str, Any]) -> pd.DataFrame:
    """The clean nominal views of the frozen Stage 1 test frames. Only :func:`locked_test` calls it, after the lock.

    Raises
    ------
    ValueError
        If the published clean manifest is not the configured version (``views.clean_manifest_sha256``).

    .. code-block:: python

        views = locked_test_views(cfg)   # 1,050 frames
    """
    # The Stage 3 module brings in the generation stack; only the locked test needs it here.
    from dinoexplora_pilot.pilot_data import frozen_frames, load_clean_manifest

    manifest, job = load_clean_manifest(cfg)
    if job["manifest"]["sha256"] != cfg["views"]["clean_manifest_sha256"]:
        raise ValueError(f"clean manifest {job['manifest']['sha256'][:12]} is not the configured "
                         f"{cfg['views']['clean_manifest_sha256'][:12]}")
    return pair_test_views(manifest, frozen_frames(cfg))


def locked_panel_ids(cfg: Mapping[str, Any]) -> list[str]:
    """The sealed Stage 1 test panel frames, after checking the sealed file against the frozen Stage 1 plan.

    Raises
    ------
    ValueError
        If the sealed file's SHA-256 differs from ``digests_sha256.test_panels_sealed`` of the frozen plan.

    .. code-block:: python

        panel_ids = locked_panel_ids(cfg)   # one frame per populated alpha x depth band
    """
    frozen = Path(cfg["stage1"]["frozen"])
    path = frozen / "sealed" / "test_panels.csv"
    expected = _read_json(frozen / "plan.json")["digests_sha256"]["test_panels_sealed"]
    if sha256_file(path) != expected:
        raise ValueError(f"{path}: SHA-256 differs from the sealed Stage 1 digest {expected[:12]}")
    panels = pd.read_csv(path, keep_default_na=False)
    return list(panels.loc[panels["populated"].astype(str).eq("True"), "frame_id"])


def target_digest(inputs: Inputs, frame_ids: Sequence[str]) -> str:
    """SHA-256 over the Gaussian targets and eligibility masks of ``frame_ids``, in that order.

    .. code-block:: python

        target_digest(test, test.frames["frame_id"])
    """
    digest = hashlib.sha256()
    for frame_id in frame_ids:
        target, eligible = inputs.targets[frame_id]
        digest.update(frame_id.encode())
        digest.update(np.ascontiguousarray(target, dtype=np.float32).tobytes())
        digest.update(np.packbits(eligible).tobytes())
    return digest.hexdigest()


def input_digest(frames: pd.DataFrame, p: ProbeSettings, stacks: StackCache) -> str:
    """SHA-256 over the preprocessed encoder inputs of ``frames``, built batch by batch as ``stage06.extract`` does.

    .. code-block:: python

        input_digest(test.frames, ctx.p, ctx.stacks)
    """
    digest = hashlib.sha256()
    for start in range(0, len(frames), p.extraction_batch):
        x = preprocess(torch.from_numpy(np.stack(clean_planes(frames.iloc[start:start + p.extraction_batch], stacks))))
        digest.update(x.contiguous().numpy().tobytes())
    return digest.hexdigest()


def open_test(ctx: Context, lock: Mapping[str, Any]) -> tuple[Inputs, dict[str, pd.DataFrame]]:
    """Open the test split under the lock: derive the A7 records of every test frame, then their targets and references.

    The records go into the run's own label cache (``locked_test/labels/``); ``test_frames.parquet`` and
    ``test_inputs.json`` (the time the test was opened, the lock, the frame, label and target digests, the sealed
    panel frames) are written the first time. A later call re-derives the frames and must find the saved table.

    Raises
    ------
    LockError
        If a re-derived frame table differs from the one saved when the test was first opened.

    .. code-block:: python

        test, references = open_test(ctx, lock)
    """
    from dinoexplora_pilot.pilot_data import label_probe_frames

    out = locked_root(ctx.s)
    out.mkdir(parents=True, exist_ok=True)
    record_path, frames_path = out / "test_inputs.json", out / "test_frames.parquet"
    opened = _read_json(record_path)["opened_utc"] if record_path.exists() else _now_precise()
    started = time.perf_counter()
    views = locked_test_views(ctx.cfg)
    with LabelCache.open(cache_path(out / "labels")) as cache:
        table = label_probe_frames(views, cache, ctx.cfg["generation"]["conditions_dir"], ctx.p.target, log=ctx.log)
        frames = table.sort_values("frame_id").reset_index(drop=True)
        labels = {row.frame_id: cache.get(label_key(row._asdict())) for row in frames.itertuples(index=False)}
        summary = cache.summary()
    if any(labels[f] is None or labels[f].digest() != d for f, d in zip(frames["frame_id"], frames["label_sha256"],
                                                                         strict=True)):
        raise LockError("a test frame's A7 record differs from the one just derived")
    panel_ids = locked_panel_ids(ctx.cfg)
    missing = sorted(set(panel_ids) - set(frames["frame_id"]))
    if missing:
        raise ValueError(f"sealed test panel frames {missing[:3]} are not test frames")
    test = Inputs(frames, labels, ctx.inputs.weight, ctx.inputs.edges,
                  pd.DataFrame({"split": TEST, "frame_id": panel_ids}), {"a7_cache": summary})
    build_targets(test, ctx.p)
    references = {f: reference_table(labels[f], ctx.inputs.edges) for f in frames["frame_id"]}
    if frames_path.exists():
        saved = pd.read_parquet(frames_path)
        if saved[["frame_id", "label_sha256"]].values.tolist() != frames[["frame_id", "label_sha256"]].values.tolist():
            raise LockError(f"{frames_path}: the re-derived test frames differ from those first opened")
    else:
        temporary = frames_path.with_name(f".{frames_path.name}.{os.getpid()}.tmp")
        frames.to_parquet(temporary, index=False)
        os.replace(temporary, frames_path)
    if not record_path.exists():
        _json(record_path, _clean({
            "opened_utc": opened, "lock_sha256": lock["lock_sha256"], "job": job_id(), "frames": len(frames),
            "specimens": int(frames["uuid"].nunique()), "families": int(frames["family_id"].nunique()),
            "frame_ids_sha256": fingerprint(list(frames["frame_id"])),
            "labels_sha256": fingerprint(list(frames["label_sha256"])),
            "targets_sha256": target_digest(test, frames["frame_id"]), "frames_file_sha256": sha256_file(frames_path),
            "panel_ids": panel_ids, "a7_cache": summary, "seconds": time.perf_counter() - started,
            "written_utc": _now_precise()}))
    ctx.log(f"test opened {opened}: {len(frames)} frames ({frames['uuid'].nunique()} specimens), "
            f"{int(frames['n_accepted'].sum()):,} A7 centers, {len(panel_ids)} sealed panel frames; "
            f"{time.perf_counter() - started:.0f} s")
    return test, references


def score_locked(ctx: Context, test: Inputs, references: Mapping[str, pd.DataFrame], model: Mapping[str, Any],
                 lock: Mapping[str, Any]) -> dict[str, Any]:
    """Score one locked model on the clean test frames (idempotent: ``test.json`` is written last).

    The encoder, head and mean training map are used only if their digests equal the lock. The head is the model's
    own validation head: nothing is fitted after the lock. The mean map is scored beside it as the content-free floor
    (reporting only). The Stage 6 tables go to ``split=test``.

    Raises
    ------
    LockError
        If a file or state differs from the lock.

    .. code-block:: python

        record = score_locked(ctx, test, references, lock["content"]["models"][0], lock)
    """
    s, p = ctx.s, ctx.p
    out = locked_root(s) / model["key"]
    if (out / "test.json").exists():
        return _read_json(out / "test.json")
    started_utc, started = _now_precise(), time.perf_counter()
    # The head and mean-map files must be the locked ones; the digests measured here go into the record.
    measured = {"head_file_sha256": sha256_file(Path(model["head_file"])),
                "mean_map_sha256": sha256_file(Path(model["mean_map_file"]))}
    for key, found in measured.items():
        if found != model[key]:
            raise LockError(f"{model['key']}: {key} {found[:12]} differs from the lock {model[key][:12]}")
    if model["arm"] == REFERENCE:
        encoder = ctx.original
    else:
        encoder = load_encoder(ctx.cfg, Path(model["encoder_file"]), ctx.device, model["encoder_file_sha256"])
    encoder_sha = tensor_sha256(encoder)
    if encoder_sha != model["encoder_state_sha256"]:
        raise LockError(f"{model['key']}: encoder state {encoder_sha[:12]} is not the locked "
                        f"{model['encoder_state_sha256'][:12]}")
    head = load_head(Path(model["head_file"]), model["head_sha256"], ctx.protocol_sha256).to(ctx.device)
    mean_map = np.load(model["mean_map_file"])
    frames = test.frames
    inputs_sha = input_digest(frames, p, ctx.stacks)
    features = extract(encoder, frames, p, ctx.device, ctx.stacks)[0]
    y, m = target_tensors(test, frames, ctx.device)
    maps, sums, counts = heatmaps(head, features, y, m, test.weight["pos_weight"], p.batch)
    del features, y, m
    if model["arm"] != REFERENCE:
        del encoder
    scores = [score_frame(fid, candidates(maps[i], geometric_mask(float(alpha)), p.decode), references[fid], p.decode,
                          float(sums[i]), int(counts[i]))
              for i, (fid, alpha) in enumerate(zip(frames["frame_id"], frames["alpha_eff_mrad"], strict=True))]
    tables = export_tables(frames[FRAME_COLUMNS], scores)
    directory = export_dir(s, TEST, model["arm"], model["seed"], model["milestone"])
    sizes = write_exports(tables, directory, p.row_group_rows)
    n_bins = len(test.edges) + 1
    metrics = metrics_from_tables(tables, n_bins=n_bins)
    readback = metrics_from_tables(read_exports(directory), n_bins=n_bins)
    floor = metrics_from_tables(score_maps(mean_map, frames, references, p.decode), n_bins=n_bins)
    out.mkdir(parents=True, exist_ok=True)
    keep = set(test.panels["frame_id"])
    np.savez_compressed(out / "panel_heatmaps.npz",
                        **{safe_id(f): maps[i] for i, f in enumerate(frames["frame_id"]) if f in keep})
    counts_table = tables["frames"][["frame_id", "n_references", "n_candidates", "n_predictions", "tp", "fp", "fn",
                                     "eligible_pixels", "heatmap_loss_sum", "heatmap_loss"]]
    replace_atomically(out / "frame_counts.csv", counts_table.to_csv(index=False, lineterminator="\n"))
    record = {**{k: model[k] for k in ("key", "arm", "seed", "milestone", "epoch", "update", "label")},
              "lock_sha256": lock["lock_sha256"], "protocol_sha256": ctx.protocol_sha256,
              "encoder_state_sha256": encoder_sha, "head_sha256": tensor_sha256(head), **measured,
              "inputs": {"frames": len(frames), "frame_ids_sha256": fingerprint(list(frames["frame_id"])),
                         "inputs_sha256": inputs_sha, "targets_sha256": target_digest(test, frames["frame_id"])},
              "metrics": metrics, "readback_equal": json.dumps(_clean(metrics), sort_keys=True)
              == json.dumps(_clean(readback), sort_keys=True), "floor": floor,
              "exports": sizes.to_dict("records"), "export_dir": str(directory), "started_utc": started_utc,
              "seconds": time.perf_counter() - started, "job": job_id(), "written_utc": _now_precise()}
    _json(out / "test.json", _clean(record))
    ctx.log(f"  test F1@0.5 {_fmt(metrics['f1'])} (mean-map floor {_fmt(floor['f1'])}), AP {_fmt(metrics['ap'])} "
            f"(floor {_fmt(floor['ap'])}), loss {_fmt(metrics['heatmap_loss'])}; {record['seconds']:.0f} s")
    return record


def locked_panels(ctx: Context, test: Inputs, references: Mapping[str, pd.DataFrame],
                models: Sequence[Mapping[str, Any]]) -> list[Path]:
    """Seeded test panels per SSL seed: ``pretrained`` plus each adapted arm's own validation winner for that seed.

    The winners are chosen independently, so the file names say ``selected``; each row is labelled with its actual
    milestone. Each row is re-scored from its saved heatmap, and ``test_paired_seed<k>_selected_panel_counts.csv``
    (written last, the marker) compares its TP/FP/FN with the exported table.

    .. code-block:: python

        locked_panels(ctx, test, references, lock["content"]["models"])
    """
    s = ctx.s
    figures = run_root(s) / "figures"
    frames = test.frames.set_index("frame_id", drop=False)
    by_key = {m["key"]: m for m in models}
    paths = []
    for seed in s.seeds:
        marker = figures / f"test_paired_seed{seed}_selected_panel_counts.csv"
        if marker.exists():
            continue
        rows = [by_key[REFERENCE]] + [by_key[model_key(arm, seed)] for arm in s.arms]
        loaded = [(m, np.load(locked_root(s) / m["key"] / "panel_heatmaps.npz"),
                   pd.read_parquet(export_dir(s, TEST, m["arm"], m["seed"], m["milestone"]) / "frames.parquet")
                   .set_index("frame_id")) for m in rows]
        counts = []
        for frame_id in test.panels["frame_id"]:
            row = frames.loc[frame_id].to_dict()
            plane = ctx.stacks.plane(row)[0]
            pots, _, _ = read_target_plane(row)
            panel_rows = []
            for m, maps, table in loaded:
                heatmap = maps[safe_id(frame_id)]
                scored = score_frame(frame_id, candidates(heatmap, geometric_mask(float(row["alpha_eff_mrad"])),
                                                          ctx.p.decode), references[frame_id], ctx.p.decode)
                panel_rows.append(PanelRow(m["label"], heatmap, scored))
                shown = scored.counts()
                counts.append({"seed": seed, "frame_id": frame_id, "model": m["key"], "arm": m["arm"],
                               "milestone": m["milestone"], "epoch": m["epoch"], "update": m["update"],
                               **{k: shown[k] for k in ("tp", "fp", "fn")},
                               **{f"table_{k}": int(table.loc[frame_id, k]) for k in ("tp", "fp", "fn")},
                               "counts_match": all(shown[k] == int(table.loc[frame_id, k]) for k in ("tp", "fp", "fn"))})
            paths.append(panel_figure(row, log_window(torch.from_numpy(plane)).numpy(), pots, test.labels[frame_id],
                                      panel_rows, ctx.p.decode.match_radius_px, figures,
                                      f"test_paired_seed{seed}_selected_{safe_id(frame_id)}_panel"))
        replace_atomically(marker, pd.DataFrame(counts).to_csv(index=False, lineterminator="\n"))
    return paths


def locked_test(ctx: Context) -> dict[str, Any]:
    """Lock the selection, then open the test split and score every locked model on identical clean test frames.

    Each model gets complete exports, per-frame counts and losses; then the seeded test panels are drawn. A completed
    model reports its committed result (idempotent).

    Raises
    ------
    LockError
        If a run is not final, the selection differs from the lock, or a locked file has changed.

    .. code-block:: python

        summary = locked_test(ctx)
    """
    lock = lock_selection(ctx.s, ctx.plan, ctx.plan_sha256, ctx.protocol_sha256, ctx.p.decode.protocol(),
                          ctx.baseline)
    models = lock["content"]["models"]
    ctx.log(f"selection lock {lock['lock_sha256'][:12]} ({lock['locked_utc']}): "
            + ", ".join(f"{m['key']} {m['milestone']}" for m in models))
    test, references = open_test(ctx, lock)
    results = []
    for model in models:
        ctx.log(f"{model['key']} ({model['label']}): clean test")
        record = score_locked(ctx, test, references, model, lock)
        results.append({"key": model["key"], "milestone": model["milestone"], "test_f1": record["metrics"]["f1"],
                        "test_ap": record["metrics"]["ap"], "floor_f1": record["floor"]["f1"],
                        "readback_equal": record["readback_equal"]})
    panels = locked_panels(ctx, test, references, models)
    ctx.log(f"locked test complete: {len(results)} models on {len(test.frames)} frames; {len(panels)} new panels")
    return {"lock_sha256": lock["lock_sha256"], "frames": len(test.frames), "models": results}


# ---------------------------------------------------------------------------------------------------------------------
# Actions
# ---------------------------------------------------------------------------------------------------------------------


def run_action(config: Path | str = DEFAULT_CONFIG, action: str = "run_one_cycle", run_id: str | None = None,
               device: str = "cuda", arms: Sequence[str] | None = None, seeds: Sequence[int] | None = None,
               reports: Path = PROJECT_ROOT / "reports", log: Callable[[str], None] = print) -> bool:
    """``pilot_plan`` writes or checks the run plan; ``run_one_cycle`` and ``resume`` run one cycle per selected run;
    ``locked_test`` locks the selection, then scores every locked model on the test split; ``review_saved_run``
    rebuilds the report from the saved run (CPU, no write to the run).

    A resource mismatch is reported before anything is written. Every action except ``pilot_plan`` ends by writing
    the Stage 7 check table from the saved run (``stage07.write_report``).

    .. code-block:: python

        run_action("configs/pilot.yaml", "pilot_plan", device="cpu")
        run_action("configs/pilot.yaml", "run_one_cycle")
        run_action("configs/pilot.yaml", "locked_test")   # after every run is final
    """
    if action not in ACTIONS:
        raise ValueError(f"unknown action {action!r}; expected one of {ACTIONS}")
    started = time.time()
    cfg = load_config(config)
    s, dev = settings(cfg, run_id), torch.device(device)
    if action == "review_saved_run":
        from dinoexplora_pilot import stage07

        rows = stage07.write_report(cfg, s, reports, log=log)
        log(f"review of {run_root(s)} (read-only) in {time.time() - started:.0f} s")
        return all(r.status != "FAIL" for r in rows)
    selected_arms = tuple(arms or s.arms)
    selected_seeds = tuple(int(k) for k in (seeds if seeds is not None else s.seeds))
    outside = [a for a in selected_arms if a not in s.arms] + [k for k in selected_seeds if k not in s.seeds]
    if outside:
        log(f"refused: {outside} are not planned arms/seeds of {s.run_id} (arms {s.arms}, seeds {s.seeds}); "
            f"optional arms {s.optional_arms} need a new plan")
        return False
    if action == "locked_test" and (set(selected_arms) != set(s.arms) or set(selected_seeds) != set(s.seeds)):
        log(f"refused: locked_test locks and scores every planned run (arms {s.arms}, seeds {s.seeds}), not "
            f"{selected_arms} x {selected_seeds}")
        return False
    info, problems = allocation(s, dev)
    if action != "pilot_plan" and problems:
        log("refused before any write (resource mismatch); the committed state is unchanged:")
        for problem in problems:
            log(f"  - {problem}")
        return False
    manifest = load_training_manifest(cfg)
    plan, plan_sha = write_plan(cfg, s, manifest)
    clock = plan["horizon"]
    log(f"run {s.run_id}: plan {plan_sha[:12]}; arms {list(s.arms)} x seeds {list(s.seeds)}; {clock['total_updates']} "
        f"updates per run, milestones {[(m['epoch'], m['update']) for m in clock['milestones']]}")
    if action == "pilot_plan":
        return True
    jobs = run_root(s) / "jobs"
    jobs.mkdir(parents=True, exist_ok=True)
    job = {"job": job_id(), "action": action, "allocation": info, "plan_sha256": plan_sha, "started_utc": _now(),
           "status": "running", "runs": []}
    _json(jobs / f"{job_id()}.json", job)
    precision = s.precision if dev.type == "cuda" else "fp32"
    # The disposable SSL preflight guards the SSL actions; the locked test trains nothing.
    if action in SSL_ACTIONS:
        s5 = stage05.settings(cfg)
        preflight = stage05.preflight(cfg, stage05.make_sampler(manifest, s5, StackCache(s.cache_bytes)),
                                      clock["total_updates"], s5, dev)
        replace_atomically(jobs / f"{job_id()}_preflight.csv", preflight.to_csv(index=False, lineterminator="\n"))
        job["preflight"] = _clean(preflight[preflight["phase"] == "summary"].dropna(axis=1).iloc[0].to_dict())
        if dev.type == "cuda":
            torch.cuda.empty_cache()
        log(f"preflight: {job['preflight'].get('seconds_per_update', math.nan):.3f} s/update, peak "
            f"{job['preflight'].get('peak_allocated_gb', math.nan):.2f} GB ({precision})")
    ctx = prepare(cfg, s, plan, plan_sha, manifest, dev, log)
    ctx.baseline = paired_baseline(ctx)
    ok = True
    try:
        if action == "locked_test":
            summary = locked_test(ctx)
            job |= {"lock_sha256": summary["lock_sha256"], "test_frames": summary["frames"]}
            job["runs"] = summary["models"]
            ok = all(r["readback_equal"] for r in summary["models"])
        else:
            for seed in selected_seeds:
                for arm in selected_arms:
                    summary = run_one(ctx, arm, seed, action)
                    job["runs"].append(summary)
                    ok &= summary.get("restart_passed", True) and summary.get("reload_passed", True)
        job["status"] = "complete"
    except (SkippedUpdate, RestoreError, PlanMismatch, LockError) as error:
        job["status"] = f"stopped: {error}"
        log(f"stopped: {error}")
        ok = False
    finally:
        job |= {"ended_utc": _now(), "wall_s": time.time() - started}
        _json(jobs / f"{job_id()}.json", _clean(job))
    from dinoexplora_pilot import stage07

    rows = stage07.write_report(cfg, s, reports, log=log)
    log(f"wall time {time.time() - started:.0f} s")
    return ok and all(r.status != "FAIL" for r in rows)
