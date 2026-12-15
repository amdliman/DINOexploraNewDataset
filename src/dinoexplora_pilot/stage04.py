"""Stage 4 check on CPU: the online view sampler at the trainer boundary (S4-01) and its dose, count and input-space
statistics on real training views (S4-02).

Called step by step by ``notebooks/stage04_view_sampler_check.ipynb`` and as a whole by
``python -m dinoexplora_pilot verify_views``. Inputs are the verified Stage 3 clean manifest (training rows only) and a
temporary toy dataset of four distinguishable frames per quartet. Tables go to ``reports/stage_04/*.csv``, figures to
``reports/stage_04/figures/`` and the planned schedule to ``reports/stage_04/dose_schedule.parquet``.

.. code-block:: python

    cfg = load_config()
    s = settings(cfg)
    manifest = load_training_manifest(cfg)
    schedule, dose_summary, quantiles = dose_schedule(manifest, s)
"""

import json
import math
import tempfile
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import patch

import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import NullFormatter

from dinoexplora_pilot import views
from dinoexplora_pilot.audit import sha256_file
from dinoexplora_pilot.config import DEFAULT_CONFIG, PROJECT_ROOT, load_config
from dinoexplora_pilot.counting import count_frame, dose_quantile
from dinoexplora_pilot.reporting import CheckRow, replace_atomically, write_stage_report
from dinoexplora_pilot.views import (
    DETECTOR,
    KEEP_BELOW,
    SIGNS,
    SLOT_ROLES,
    QuartetBatch,
    QuartetSampler,
    StackCache,
    StepDataset,
    ViewError,
    decode_counts,
    decode_window,
    encoder_inputs,
    load_training_manifest,
    log_window,
    preprocess,
    realize_view,
    stream_rng,
    tensor_sha256,
    visit_items,
)

TITLE = "Four realized inputs at the trainer boundary"
REPORTS = PROJECT_ROOT / "reports"
ARMS = ("physical_fixed", "poisson_only")   # the default pilot's adapted arms
# Okabe-Ito colorblind-safe colors, one per student slot.
BLUE, ORANGE, GREEN, VERMILLION = "#0072B2", "#E69F00", "#009E73", "#D55E00"
SLOT_COLORS = {1: BLUE, 2: ORANGE, 3: GREEN}
QUANTILES = (0.1, 0.5, 0.9)
KS_CRITICAL = 1.949   # Kolmogorov-Smirnov critical value x sqrt(n) at the 0.1% level
SOURCES = ("views.py", "counting.py", "stage04.py")
DEPARTURES = (
    ("Counting runs on CPU in the data path with NumPy's exact Poisson sampler (counting.count_frame, verified in "
     "Stage 3) and one keyed generator per view; 17_DINOexplora's CUDA PTRS sampler is not used. Every draw is keyed "
     "by stream, SSL seed, rank, epoch, occurrence, logical ID and slot, so batches replay bitwise whatever the batch "
     "layout or worker count"),
    ("Dose and count keys leave out the arm: at one seed, slot 0 of poisson_only and physical_fixed is the same "
     "realized tensor (same frame, dose and count key), and the other slots differ through their clean frames"),
    ("Sign schedule: a keyed random half split of the logical keys, flipped every epoch, gives 788/787 signs per epoch "
     "and alternating signs per key (5/5 over the 10-epoch horizon); poisson_only records the same signs"),
    ("SSL order, sign, candidate, dose and count streams are keyed by the SSL seed; budget.order_seed (29) and "
     "probe_seed (17) stay with the Stage 6 probe, as in 17_DINOexplora"),
    ("Trainer-boundary instrument: SHA-256 of every realized tensor, a per-view certificate decoded from the model "
     "input (mean ratio, dispersion, integer residual, channel spread, total z; 8 standard errors) and per-example "
     "slot identities; violations raise ViewError naming the logical or view ID"),
    ("Clean stacks are read whole (dataMeas is contiguous with depth last) from bytes whose SHA-256 equals the "
     "manifest, validated, and kept in a per-process LRU cache bounded by views.cache_bytes"),
    ("physical_pool8 is implemented (at least two candidates per slot/role, both signs on every slot-1 field, keyed "
     "choice per visit) and tested on toy pools only; no 8-field pool exists"),
    ("Input-space comparison: RMS fixed-window distance between slot 0 and slots 1-3 of the same example, and "
     "retrieval of each slot-k view against the slot-0 views of all 21 training specimens at the same alpha and depth "
     "(epoch-0 visit). The noise study's criteria (hit rate >= 0.95, p10 rival/own >= 1.05) are reported, not "
     "required"),
)


@dataclass(frozen=True)
class Settings:
    """The check's parameters: SSL seed, batch, horizon and dose law from the config, plus the check section.

    .. code-block:: python

        s = settings(load_config())
    """

    seed: int
    batch_size: int
    epochs: int
    dose_range: tuple[float, float]
    cache_bytes: int
    quartet: tuple[str, int, int]
    alphas: tuple[int, ...]
    depths: tuple[int, ...]
    moment_roles: tuple[str, ...]
    moment_replicas: int
    moment_quantile: float
    workers: int
    toy_batch_size: int


def settings(cfg: Mapping[str, Any]) -> Settings:
    """Check settings: SSL seed 0, effective batch and cycles x epochs from ``budget``; the rest from ``views``.

    .. code-block:: python

        s = settings(cfg)
        assert s.batch_size == 32 and s.epochs == 10
    """
    ssl, check = cfg["budget"]["ssl"], cfg["views"]["check"]
    quartet, moments = check["quartet"], check["moments"]
    return Settings(seed=int(cfg["budget"]["ssl_seeds"][0]), batch_size=int(ssl["effective_batch"]),
                    epochs=int(ssl["cycles"]) * int(ssl["epochs_per_cycle"]),
                    dose_range=(float(cfg["views"]["dose_range"][0]), float(cfg["views"]["dose_range"][1])),
                    cache_bytes=int(float(check["cache_bytes"])),
                    quartet=(str(quartet["uuid"]), int(quartet["alpha_mrad"]), int(quartet["depth_A"])),
                    alphas=tuple(int(a) for a in cfg["cohort"]["alphas_mrad"]),
                    depths=tuple(int(d) for d in check["subset_depths_A"]),
                    moment_roles=tuple(moments["roles"]), moment_replicas=int(moments["replicas"]),
                    moment_quantile=float(moments["dose_quantile"]), workers=int(check["workers"]),
                    toy_batch_size=int(check["toy_batch_size"]))


def make_sampler(manifest: pd.DataFrame, arm: str, s: Settings, cache: StackCache,
                 batch_size: int | None = None) -> QuartetSampler:
    """A sampler of ``arm`` at the check's seed and dose law.

    .. code-block:: python

        physical = make_sampler(manifest, "physical_fixed", s, StackCache(s.cache_bytes))
    """
    return QuartetSampler(manifest, arm, s.seed, batch_size or s.batch_size, s.dose_range, cache)


def logical_id(manifest: pd.DataFrame, uuid: str, alpha: int, depth: int) -> str:
    """The logical key of one specimen, nominal α and depth.

    .. code-block:: python

        logical_id(manifest, "f248f1b7-8c86-494a-95d6-7f4b0379156a", 2, 260)
    """
    found = manifest.loc[(manifest["uuid"] == uuid) & (manifest["nominal_alpha_mrad"] == alpha)
                         & (manifest["depth_A"] == depth), "logical_id"].unique()
    if len(found) != 1:
        raise ViewError(f"{uuid}/a{alpha}/d{depth}: {len(found)} logical keys in the manifest")
    return str(found[0])


def save_table(name: str, table: pd.DataFrame, stage_dir: Path = REPORTS / "stage_04") -> Path:
    """Write ``<stage_dir>/<name>.csv`` atomically.

    .. code-block:: python

        save_table("toy_routing", routing)
    """
    path = stage_dir / f"{name}.csv"
    replace_atomically(path, table.to_csv(index=False, lineterminator="\n"))
    return path


def _attempt(action: Callable[..., Any], *args: Any) -> str:
    """The ViewError message ``action(*args)`` raises, or '' if it completes."""
    try:
        action(*args)
    except ViewError as error:
        return str(error)
    return ""


def _window(x_view: torch.Tensor) -> np.ndarray:
    """The decoded window (channel 0) of one realized input."""
    return decode_window(x_view)[0]


# ---------------------------------------------------------------------------------------------------------------------
# Toy dataset: four distinguishable frames per quartet
# ---------------------------------------------------------------------------------------------------------------------

TOY_UUIDS = ("toy-specimen-a", "toy-specimen-b")
TOY_ALPHA = 2
TOY_DEPTHS = (20, 40, 60)
TOY_CASES = (("0", "baseline", 0), ("1", "defocus_p_B", 1), ("1", "defocus_m_C", 1), ("2", "astig_D", 2),
             ("3", "alpha105_E", 3))
TOY_OPTICS = {"baseline": (2.0, {}), "defocus_p_B": (2.0, {"C10": -2000.0}), "defocus_m_C": (2.0, {"C10": 2000.0}),
              "astig_D": (2.0, {"C12": 1500.0, "phi12": 0.5}), "alpha105_E": (2.1, {})}
TOY_BACKGROUND, TOY_PEAK, TOY_PROBE_SUM, TOY_HALF = 2.0e-4, 0.02, 50.0, 20


def toy_cell(role: str) -> tuple[slice, slice]:
    """The 40 x 40 px square that marks ``role`` in a toy frame (one cell of a 3 x 3 grid).

    .. code-block:: python

        rows, cols = toy_cell("astig_D")
    """
    row, col = divmod([case[1] for case in TOY_CASES].index(role), 3)
    center = (43 + 85 * row, 43 + 85 * col)
    return (slice(center[0] - TOY_HALF, center[0] + TOY_HALF), slice(center[1] - TOY_HALF, center[1] + TOY_HALF))


def toy_role(window: np.ndarray) -> str:
    """The role whose cell is brightest in a frame's window.

    .. code-block:: python

        toy_role(decode_window(batch.x[2, 0])[0])   # "astig_D"
    """
    means = {role: float(window[toy_cell(role)].mean()) for _, role, _ in TOY_CASES}
    return max(means, key=means.get)


def write_toy_dataset(root: Path, fields_per_role: int = 1) -> pd.DataFrame:
    """Write toy training stacks and their manifest: each role's frames light only that role's cell.

    Two toy specimens at 2 mrad and depths 20/40/60 Å; per specimen the archive quartet layout (fields 0-3, both
    defocus signs on field 1), or ``fields_per_role`` such pools (field ``f + 4 c``). The background keeps every
    pixel's expected count >= 10 at the lowest dose; the probe sum is 50 (55.125 at 1.05 α).

    .. code-block:: python

        manifest = write_toy_dataset(Path(tmp))
    """
    rows = []
    for k, uuid in enumerate(TOY_UUIDS):
        for copy in range(fields_per_role):
            for slot, role, field in TOY_CASES:
                index = field + 4 * copy
                meas = np.full((*DETECTOR, len(TOY_DEPTHS)), TOY_BACKGROUND, np.float32)
                for t in range(len(TOY_DEPTHS)):
                    meas[(*toy_cell(role), t)] = TOY_PEAK * (1 + t) * (1 + 0.5 * k) * (1 + 0.25 * copy)
                probe_total = TOY_PROBE_SUM * (1.05 ** 2 if role == "alpha105_E" else 1.0)
                probe = np.full(DETECTOR, probe_total / (DETECTOR[0] * DETECTOR[1]), np.float32)
                path = root / uuid / f"field{index}" / role / "toy_training.h5"
                path.parent.mkdir(parents=True, exist_ok=True)
                with h5py.File(path, "w") as f:
                    f["dataMeas"], f["dataProbe"] = meas, probe
                    f["thicknesses"] = np.asarray(TOY_DEPTHS, dtype=np.int64)
                candidate, (alpha, aberrations) = f"cand-toy-{k}-{index}-{role}", TOY_OPTICS[role]
                for t, depth in enumerate(TOY_DEPTHS):
                    rows.append({"logical_id": f"{uuid}/a{TOY_ALPHA}/d{depth:03d}", "split": "train", "uuid": uuid,
                                 "pretty_formula": f"Toy{'AB'[k]}", "slot": slot, "role": role,
                                 "view_id": f"{candidate}/d{depth:03d}", "candidate_id": candidate,
                                 "field_id": f"field-toy-{k}-{index}", "nominal_alpha_mrad": TOY_ALPHA,
                                 "semiangle_effective_mrad": alpha, "aberrations_json": json.dumps(aberrations),
                                 "depth_A": depth, "depth_index": t, "path": str(path), "meas_key": "dataMeas",
                                 "probe_key": "dataProbe", "file_sha256": sha256_file(path),
                                 "probe_sum": float(probe.sum(dtype=np.float64))})
    return pd.DataFrame(rows)


@contextmanager
def toy_dataset() -> Iterator[tuple[Path, pd.DataFrame]]:
    """A temporary toy dataset (about 10 MB), removed on exit.

    .. code-block:: python

        with toy_dataset() as (root, toy):
            routing, batches = toy_routing(toy, s)
    """
    with tempfile.TemporaryDirectory(prefix="stage04_toy_") as name:
        yield Path(name), write_toy_dataset(Path(name))


# ---------------------------------------------------------------------------------------------------------------------
# S4-01: routing, replay, revisits and the trainer boundary
# ---------------------------------------------------------------------------------------------------------------------


def _assigned_role(arm: str, slot: int, sign: str) -> str:
    """The role a slot must carry in ``arm`` at the visit's sign."""
    if arm == "poisson_only":
        return "baseline"
    return sign if slot == 1 else SLOT_ROLES[str(slot)]


def _global_same(teacher: torch.Tensor, student: torch.Tensor, row: Mapping[str, Any]) -> bool:
    """For a global slot, teacher and student tensors hash to the recorded realization (student slots: True)."""
    if row["slot"] >= teacher.shape[0]:
        return True
    where = (row["slot"], row["position"])
    return tensor_sha256(teacher[where]) == tensor_sha256(student[where]) == row["realized_sha256"]


def toy_routing(manifest: pd.DataFrame, s: Settings) -> tuple[pd.DataFrame, dict[str, QuartetBatch]]:
    """Both arms over two toy epochs: the role each realized input shows, the boundary and teacher/student hashes.

    Returns
    -------
    tuple[pd.DataFrame, dict[str, QuartetBatch]]
        One row per realized view, and each arm's first batch (for the figure).

    .. code-block:: python

        routing, first = toy_routing(toy, s)
    """
    cache, rows, first = StackCache(s.cache_bytes), [], {}
    for arm in ARMS:
        sampler = make_sampler(manifest, arm, s, cache, s.toy_batch_size)
        for step in range(2 * sampler.updates_per_epoch):
            batch = sampler.batch(step)
            first.setdefault(arm, batch)
            error = _attempt(encoder_inputs, batch)
            teacher, student = encoder_inputs(batch, verify=False)
            for row in batch.views.to_dict("records"):
                observed = toy_role(_window(batch.x[row["slot"], row["position"]]))
                expected = _assigned_role(arm, row["slot"], row["sign"])
                rows.append({**{c: row[c] for c in ("arm", "step", "epoch", "position", "occurrence", "logical_id",
                                                    "slot", "sign", "role", "view_id", "field_id", "dose",
                                                    "realized_sha256")},
                             "expected_role": expected, "observed_role": observed,
                             "routed": observed == expected == row["role"],
                             "teacher_student_same": _global_same(teacher, student, row), "boundary_error": error})
    return pd.DataFrame(rows), first


def toy_summary(routing: pd.DataFrame) -> pd.DataFrame:
    """Per arm: routing, boundary, global identity, view-ID multiplicity, fresh revisits, sign alternation, matching.

    .. code-block:: python

        toy_summary(routing)
    """
    out = []
    physical = routing[routing["arm"] == "physical_fixed"].reset_index(drop=True)
    noise = routing[routing["arm"] == "poisson_only"].reset_index(drop=True)
    keys = ["step", "position", "slot", "logical_id", "sign", "dose"]
    matched = physical[keys].equals(noise[keys])
    slot0_same = (physical.loc[physical["slot"] == 0, "realized_sha256"].to_numpy()
                  == noise.loc[noise["slot"] == 0, "realized_sha256"].to_numpy()).all()
    for arm, table in (("physical_fixed", physical), ("poisson_only", noise)):
        ids = table.groupby(["step", "position"])["view_id"].nunique()
        wanted_ids = 4 if arm == "physical_fixed" else 1
        visits = table.pivot_table(index=["logical_id", "slot"], columns="epoch", values="realized_sha256",
                                   aggfunc="first")
        doses = table.pivot_table(index=["logical_id", "slot"], columns="epoch", values="dose", aggfunc="first")
        signs = table[table["slot"] == 1].pivot_table(index="logical_id", columns="epoch", values="sign",
                                                      aggfunc="first")
        per_epoch = table[table["slot"] == 0].groupby(["epoch", "logical_id"]).size()
        out.append({"arm": arm, "views": len(table), "routed": int(table["routed"].sum()),
                    "boundary_passes": int((table.groupby("step")["boundary_error"].first() == "").sum()),
                    "batches": table["step"].nunique(),
                    "global_identical": int(table["teacher_student_same"].sum()),
                    "examples": len(ids), "examples_with_expected_view_ids": int((ids == wanted_ids).sum()),
                    "revisited_views": len(visits), "fresh_tensors": int((visits[0] != visits[1]).sum()),
                    "fresh_doses": int((doses[0] != doses[1]).sum()),
                    "signs_alternate": int((signs[0] != signs[1]).sum()), "logical_keys": len(signs),
                    "each_key_once_per_epoch": bool((per_epoch == 1).all()),
                    "matched_order_signs_doses": bool(matched), "slot0_same_across_arms": bool(slot0_same)})
    summary = pd.DataFrame(out)
    summary["passed"] = ((summary["routed"] == summary["views"]) & (summary["boundary_passes"] == summary["batches"])
                         & (summary["global_identical"] == summary["views"])
                         & (summary["examples_with_expected_view_ids"] == summary["examples"])
                         & (summary["fresh_tensors"] == summary["revisited_views"])
                         & (summary["fresh_doses"] == summary["revisited_views"])
                         & (summary["signs_alternate"] == summary["logical_keys"]) & summary["each_key_once_per_epoch"]
                         & summary["matched_order_signs_doses"] & summary["slot0_same_across_arms"])
    return summary


def _redraw_after_sampling(batch: QuartetBatch) -> None:
    """Replace slot 0 of position 0 with a second count draw of its own realization, then re-transform it."""
    row = batch.views.iloc[0]
    counted = (decode_counts(_window(batch.x[0, 0]), row["scale"]) / row["scale"]).astype(np.float32)
    batch.x[0, 0] = preprocess(torch.from_numpy(count_frame(counted, row["probe_sum_file"], row["dose"],
                                                            np.random.default_rng(1))))


def boundary_faults(manifest: pd.DataFrame, s: Settings) -> pd.DataFrame:
    """Inject each named fault into a toy batch and record whether the trainer boundary rejects it with its ID.

    Faults: a second noise draw after sampling and inside the sampler, a second log transform inside the sampler,
    slots 1-3 routed to the slot-0 frame, four copies of one realized tensor, and a one-channel input. The two
    unmodified controls must pass.

    .. code-block:: python

        faults = boundary_faults(toy, s)
        assert faults["passed"].all()
    """
    cache = StackCache(s.cache_bytes)
    physical = make_sampler(manifest, "physical_fixed", s, cache, s.toy_batch_size)
    noise = make_sampler(manifest, "poisson_only", s, cache, s.toy_batch_size)
    reference = physical.batch(0).views
    first_view, first_logical = reference["view_id"].iloc[0], reference["logical_id"].iloc[0]

    def redraw_after() -> None:
        batch = physical.batch(0)
        _redraw_after_sampling(batch)
        encoder_inputs(batch)

    def redraw_inside() -> None:
        def twice(intensity: np.ndarray, probe_sum: float, dose: float, rng: np.random.Generator) -> np.ndarray:
            return count_frame(count_frame(intensity, probe_sum, dose, rng), probe_sum, dose, rng)

        with patch.object(views, "count_frame", twice):
            batch = physical.batch(0)
        encoder_inputs(batch)

    def window_twice() -> None:
        once = views.log_window
        with patch.object(views, "log_window", lambda intensity: once(once(intensity))):
            batch = physical.batch(0)
        encoder_inputs(batch)

    def same_frame() -> None:
        plan = physical.plan(physical.items(0))
        source = plan[(plan["slot"] == 0) & (plan["position"] == 0)].iloc[0]
        others = (plan["position"] == 0) & (plan["slot"] > 0)
        for column in ("path", "file_sha256", "probe_sum", "depth_A", "depth_index", "meas_key", "probe_key"):
            plan.loc[others, column] = source[column]
        encoder_inputs(physical.realize(plan))

    def same_tensor() -> None:
        batch = physical.batch(0)
        copies = (batch.views["position"] == 0) & (batch.views["slot"] > 0)
        batch.x[1:, 0] = batch.x[0, 0]
        batch.views.loc[copies, "realized_sha256"] = batch.views["realized_sha256"].iloc[0]
        encoder_inputs(batch)

    def one_channel() -> None:
        batch = physical.batch(0)
        batch.x = batch.x[:, :, :1]
        encoder_inputs(batch)

    scenarios = [
        ("control: physical_fixed batch as sampled", "none", "", lambda: encoder_inputs(physical.batch(0))),
        ("control: poisson_only batch as sampled", "none", "", lambda: encoder_inputs(noise.batch(0))),
        ("second noise draw after sampling", "after sampling", first_view, redraw_after),
        ("second noise draw inside the sampler", "inside sampler", first_view, redraw_inside),
        ("second log transform inside the sampler", "inside sampler", first_view, window_twice),
        ("slots 1-3 routed to the slot-0 frame", "inside sampler", first_logical, same_frame),
        ("four copies of one realized tensor", "after sampling", first_logical, same_tensor),
        ("one-channel input", "after sampling", "trainer boundary", one_channel),
    ]
    rows = []
    for name, where, expected_id, action in scenarios:
        error = _attempt(action)
        raised = bool(error)
        rows.append({"scenario": name, "where": where, "expected_id": expected_id, "raised": raised,
                     "names_id": bool(expected_id) and expected_id in error,
                     "passed": (raised and expected_id in error) if expected_id else not raised, "error": error})
    return pd.DataFrame(rows)


def _edited_copy(manifest: pd.DataFrame, root: Path, candidate: str, name: str,
                 edit: Callable[[dict[str, np.ndarray]], None]) -> pd.DataFrame:
    """The manifest with ``candidate`` pointing at an edited copy of its stack (and the copy's SHA-256)."""
    rows = manifest["candidate_id"] == candidate
    source = Path(manifest.loc[rows, "path"].iloc[0])
    with h5py.File(source, "r") as f:
        arrays = {key: f[key][()] for key in ("dataMeas", "dataProbe", "thicknesses")}
    edit(arrays)
    path = root / "invalid" / name / source.name
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(path, "w") as f:
        for key, value in arrays.items():
            f[key] = value
    out = manifest.copy()
    out.loc[rows, "path"], out.loc[rows, "file_sha256"] = str(path), sha256_file(path)
    out.loc[rows, "probe_sum"] = float(arrays["dataProbe"].sum(dtype=np.float64))
    return out


def _first_error(manifest: pd.DataFrame, s: Settings, arm: str = "physical_fixed",
                 plan_edit: Callable[[pd.DataFrame], pd.DataFrame] | None = None) -> str:
    """Build a sampler and realize one toy epoch; return the first ViewError message ('' if none)."""
    def run() -> None:
        sampler = make_sampler(manifest, arm, s, StackCache(s.cache_bytes), s.toy_batch_size)
        for step in range(sampler.updates_per_epoch):
            plan = sampler.plan(sampler.items(step))
            sampler.realize(plan_edit(plan) if plan_edit else plan)

    return _attempt(run)


def invalid_inputs(manifest: pd.DataFrame, root: Path, s: Settings) -> pd.DataFrame:
    """Corrupt one toy input at a time and record whether the sampler rejects that specific ID.

    .. code-block:: python

        invalid = invalid_inputs(toy, root, s)
        assert invalid["passed"].all()
    """
    target = manifest[(manifest["uuid"] == TOY_UUIDS[0]) & (manifest["role"] == "astig_D")]
    candidate, field = target["candidate_id"].iloc[0], target["field_id"].iloc[0]
    logical_prefix = f"{TOY_UUIDS[0]}/a{TOY_ALPHA}/"
    baseline_field = manifest.loc[(manifest["uuid"] == TOY_UUIDS[0]) & (manifest["role"] == "baseline"),
                                  "field_id"].iloc[0]

    def nan(a: dict[str, np.ndarray]) -> None:
        a["dataMeas"][10, 10, 0] = np.nan

    def negative(a: dict[str, np.ndarray]) -> None:
        a["dataMeas"][10, 10, 0] = -1.0

    def dark_probe(a: dict[str, np.ndarray]) -> None:
        a["dataProbe"][:] = 0.0

    def depth_axis(a: dict[str, np.ndarray]) -> None:
        a["thicknesses"] = np.asarray([20, 40, 80], dtype=np.int64)

    def small_detector(a: dict[str, np.ndarray]) -> None:
        a["dataMeas"], a["dataProbe"] = a["dataMeas"][:128, :128], a["dataProbe"][:128, :128]

    def empty_plane(a: dict[str, np.ndarray]) -> None:
        a["dataMeas"][:, :, 0] = 0.0

    def with_column(column: str, value: Any, where: pd.Series | None = None) -> pd.DataFrame:
        out = manifest.copy()
        out.loc[manifest["candidate_id"] == candidate if where is None else where, column] = value
        return out

    probe_sum = float(target["probe_sum"].iloc[0])
    pool = manifest[manifest["candidate_id"] == candidate].assign(
        candidate_id=f"{candidate}-twin", field_id=f"{field}-twin",
        view_id=lambda t: t["view_id"].str.replace(candidate, f"{candidate}-twin", regex=False))
    planner = make_sampler(manifest, "physical_fixed", s, StackCache(0), s.toy_batch_size)
    first = planner.plan(planner.items(0))
    dose_view = first[(first["slot"] == 2) & (first["position"] == 0)]["view_id"].iloc[0]

    def zero_dose(plan: pd.DataFrame) -> pd.DataFrame:
        plan.loc[(plan["slot"] == 2) & (plan["position"] == 0), "dose"] = 0.0
        return plan

    def unknown_key() -> None:
        planner.assign("toy-unknown/a2/d020", 0)

    cases = [
        ("non-finite dataMeas", candidate, lambda: _first_error(_edited_copy(manifest, root, candidate, "nan", nan), s)),
        ("negative dataMeas", candidate,
         lambda: _first_error(_edited_copy(manifest, root, candidate, "negative", negative), s)),
        ("file bytes differ from the manifest", candidate, lambda: _first_error(with_column("file_sha256", "0" * 64), s)),
        ("probe sum differs from the manifest", candidate,
         lambda: _first_error(with_column("probe_sum", float(np.nextafter(probe_sum, np.inf))), s)),
        ("probe without intensity", candidate,
         lambda: _first_error(_edited_copy(manifest, root, candidate, "dark_probe", dark_probe), s)),
        ("depth axis disagrees with the manifest", candidate,
         lambda: _first_error(_edited_copy(manifest, root, candidate, "depth", depth_axis), s)),
        ("detector shape", candidate,
         lambda: _first_error(_edited_copy(manifest, root, candidate, "shape", small_detector), s)),
        ("clean plane without intensity", candidate,
         lambda: _first_error(_edited_copy(manifest, root, candidate, "empty", empty_plane), s)),
        ("one field serves two slots", logical_prefix, lambda: _first_error(with_column("field_id", baseline_field), s)),
        ("defocus sign missing", logical_prefix,
         lambda: _first_error(manifest[~((manifest["uuid"] == TOY_UUIDS[0]) & (manifest["role"] == "defocus_m_C"))],
                              s)),
        ("two candidates for one physical_fixed role", logical_prefix,
         lambda: _first_error(pd.concat([manifest, pool], ignore_index=True), s)),
        ("nonpositive dose", dose_view, lambda: _first_error(manifest, s, plan_edit=zero_dose)),
        ("unknown logical key", "toy-unknown/a2/d020", lambda: _attempt(unknown_key)),
    ]
    rows = []
    for name, expected_id, action in cases:
        error = action()
        rows.append({"scenario": name, "expected_id": expected_id, "raised": bool(error),
                     "passed": bool(error) and error.startswith(expected_id), "error": error})
    return pd.DataFrame(rows)


def real_quartet(manifest: pd.DataFrame, s: Settings, cache: StackCache) -> tuple[pd.DataFrame, dict[str, QuartetBatch]]:
    """The configured real training example in both arms at epochs 0 and 1, checked against independent reads.

    For every view: the manifest row of its view ID, the plane and probe read directly from its file, a bitwise
    replay by a fresh sampler with a fresh cache, and teacher/student identity at the boundary.

    Returns
    -------
    tuple[pd.DataFrame, dict[str, QuartetBatch]]
        One row per realized view, and each arm's epoch-0 batch (for the contact sheet).

    .. code-block:: python

        quartet, batches = real_quartet(manifest, s, cache)
    """
    logical = logical_id(manifest, *s.quartet)
    by_view = manifest.set_index("view_id")
    rows, batches = [], {}
    for arm in ARMS:
        sampler = make_sampler(manifest, arm, s, cache)
        fresh = make_sampler(manifest, arm, s, StackCache(s.cache_bytes))
        for epoch in (0, 1):
            items = visit_items([logical], epoch)
            batch, replay = sampler.realize(sampler.plan(items)), fresh.realize(fresh.plan(items))
            error = _attempt(encoder_inputs, batch)
            teacher, student = encoder_inputs(batch, verify=False)
            if epoch == 0:
                batches[arm] = batch
            for row, again in zip(batch.views.to_dict("records"), replay.views.to_dict("records"), strict=True):
                with h5py.File(row["path"], "r") as f:
                    plane = f[row["meas_key"]][:, :, row["depth_index"]]
                    probe_sum = float(f[row["probe_key"]][()].sum(dtype=np.float64))
                    thickness = int(f["thicknesses"][row["depth_index"]])
                listed = by_view.loc[row["view_id"]]
                independent = views.plane_sha256(plane)
                routed = (row["role"] == _assigned_role(arm, row["slot"], row["sign"]) == listed["role"]
                          and listed["logical_id"] == logical and independent == row["clean_sha256"]
                          and thickness == row["depth_A"] and probe_sum == row["probe_sum"] == row["probe_sum_file"])
                rows.append({**{c: row[c] for c in (
                    "arm", "epoch", "slot", "sign", "role", "view_slot", "view_id", "candidate_id", "field_id",
                    "depth_A", "depth_index", "semiangle_effective_mrad", "aberrations_json", "probe_sum",
                    "probe_sum_file", "dose", "scale", "expected_total", "counted_total", "total_z", "mean_ratio",
                    "dispersion", "max_residual", "clipped_px", "clean_sha256", "realized_sha256")},
                    "probe_sum_independent": probe_sum, "thickness_file_A": thickness,
                    "clean_sha256_independent": independent, "replay_sha256": again["realized_sha256"],
                    "routed": routed, "replay_identical": again["realized_sha256"] == row["realized_sha256"],
                    "teacher_student_same": _global_same(teacher, student, row), "boundary_error": error})
    return pd.DataFrame(rows), batches


def replay_check(manifest: pd.DataFrame, s: Settings, cache: StackCache) -> pd.DataFrame:
    """Real batches realized in process, by a fresh sampler and cache, and by DataLoader workers: same hashes.

    Steps 0 and 1 of physical_fixed and step 0 of poisson_only; every batch must also pass the trainer boundary.

    .. code-block:: python

        replay = replay_check(manifest, s, cache)
    """
    rows = []
    for arm, steps in (("physical_fixed", (0, 1)), ("poisson_only", (0,))):
        reference = {}
        sampler = make_sampler(manifest, arm, s, cache)
        for step in steps:
            batch = sampler.batch(step)
            reference[step] = batch.views["realized_sha256"].tolist()
            rows.append(_replay_row(arm, step, "in process (shared cache)", batch, reference[step]))
        fresh = make_sampler(manifest, arm, s, StackCache(s.cache_bytes))
        for step in steps:
            rows.append(_replay_row(arm, step, "fresh sampler and cache", fresh.batch(step), reference[step]))
        dataset = StepDataset(make_sampler(manifest, arm, s, StackCache(s.cache_bytes)), max(steps) + 1)
        loader = torch.utils.data.DataLoader(dataset, batch_size=None, num_workers=s.workers)
        for step, batch in enumerate(loader):
            rows.append(_replay_row(arm, step, f"DataLoader, {s.workers} workers", batch, reference[step]))
    return pd.DataFrame(rows)


def _replay_row(arm: str, step: int, mode: str, batch: QuartetBatch, reference: Sequence[str]) -> dict[str, Any]:
    """One replay record: identical hashes, boundary verdict and teacher/student identity."""
    error = _attempt(encoder_inputs, batch)
    teacher, student = encoder_inputs(batch, verify=False)
    same = all(_global_same(teacher, student, row) for row in batch.views.to_dict("records"))
    digests = batch.views["realized_sha256"].tolist()
    return {"arm": arm, "step": step, "mode": mode, "examples": batch.x.shape[1], "views": len(digests),
            "identical_to_in_process": digests == list(reference), "boundary_error": error,
            "teacher_student_same": same, "passed": digests == list(reference) and not error and same}


# ---------------------------------------------------------------------------------------------------------------------
# Schedule: logical order, signs, roles and doses over the SSL horizon (no arrays read)
# ---------------------------------------------------------------------------------------------------------------------

SCHEDULE_COLUMNS = ["arm", "step", "epoch", "position", "occurrence", "logical_id", "slot", "role", "sign", "view_id",
                    "dose"]


def _metric(rows: list[dict[str, Any]], check: str, metric: str, value: Any, expected: str, passed: bool) -> None:
    rows.append({"check": check, "metric": metric, "value": value, "expected": expected, "passed": bool(passed)})


def dose_schedule(manifest: pd.DataFrame, s: Settings) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Plan every SSL update of both arms over the horizon and test order, signs, roles and the dose law.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
        The schedule (one row per arm, update, position and slot), the metric table and a dose quantile table.

    .. code-block:: python

        schedule, summary, quantiles = dose_schedule(manifest, s)
    """
    plans = {}
    for arm in ARMS:
        sampler = make_sampler(manifest, arm, s, StackCache(0))
        steps = s.epochs * sampler.updates_per_epoch
        plans[arm] = pd.concat([sampler.plan(sampler.items(t)) for t in range(steps)],
                               ignore_index=True)[SCHEDULE_COLUMNS]
    physical, noise = plans["physical_fixed"], plans["poisson_only"]
    low, high = s.dose_range
    u = np.log(physical["dose"].to_numpy() / low) / math.log(high / low)
    n, rows = len(u), []
    n_keys = physical["logical_id"].nunique()
    _metric(rows, "S4-01", "updates", int(physical["step"].nunique()), f"{s.epochs} epochs x ceil({n_keys}/{s.batch_size})",
            physical["step"].nunique() == s.epochs * math.ceil(n_keys / s.batch_size))
    visits = physical[physical["slot"] == 0].groupby(["epoch", "logical_id"]).size()
    _metric(rows, "S4-01", "visits per logical key and epoch", f"{visits.min()}-{visits.max()}", "1 (no singleton tail)",
            (visits == 1).all() and len(visits) == s.epochs * n_keys)
    same = all(physical[c].equals(noise[c]) for c in ("step", "position", "slot", "logical_id", "sign", "dose"))
    _metric(rows, "S4-01 S4-02", "order, signs and slot doses identical across arms", same, "True", same)
    _metric(rows, "S4-02", "dose range (e-/frame)", f"{physical['dose'].min():.4g}-{physical['dose'].max():.4g}",
            f"within [{low:.3g}, {high:.3g}]", physical["dose"].between(low, high).all())
    for q in QUANTILES:
        observed, se = float(np.quantile(u, q)), math.sqrt(q * (1 - q) / n)
        _metric(rows, "S4-02", f"log-dose fraction quantile {q:g}", round(observed, 5), f"{q:g} +- {4 * se:.4f} (4 SE)",
                abs(observed - q) <= 4 * se)
    ks = float(np.max(np.maximum(np.arange(1, n + 1) / n - np.sort(u), np.sort(u) - np.arange(n) / n)))
    _metric(rows, "S4-02", "Kolmogorov-Smirnov D vs log-uniform", round(ks, 5), f"<= {KS_CRITICAL / math.sqrt(n):.5f} (0.1%)",
            ks <= KS_CRITICAL / math.sqrt(n))
    by_slot = physical.assign(u=u).pivot_table(index=["step", "position"], columns="slot", values="u")
    correlation = np.corrcoef(by_slot.to_numpy().T)
    worst = float(np.abs(correlation[np.triu_indices(4, 1)]).max())
    _metric(rows, "S4-02", "max |correlation| between slot doses", round(worst, 4), f"<= {4 / math.sqrt(len(by_slot)):.4f}",
            worst <= 4 / math.sqrt(len(by_slot)))
    fresh = physical.groupby(["logical_id", "slot"])["dose"].nunique()
    _metric(rows, "S4-02", "distinct doses per logical key and slot", f"{fresh.min()}-{fresh.max()}", f"{s.epochs} (every visit)",
            (fresh == s.epochs).all())
    signs = physical[physical["slot"] == 1].groupby(["epoch", "sign"]).size().unstack(fill_value=0)
    gap = int((signs[SIGNS[0]] - signs[SIGNS[1]]).abs().max())
    _metric(rows, "S4-01", "defocus signs per epoch (p/m)", f"{signs[SIGNS[0]].iloc[0]}/{signs[SIGNS[1]].iloc[0]} (epoch 0)",
            "|p - m| <= 1 every epoch", gap <= 1)
    per_key = physical[physical["slot"] == 1].groupby(["logical_id", "sign"]).size().unstack(fill_value=0)
    key_gap = int((per_key[SIGNS[0]] - per_key[SIGNS[1]]).abs().max())
    _metric(rows, "S4-01", "defocus signs per logical key over the horizon", f"max |p - m| = {key_gap}", "<= 1", key_gap <= 1)
    roles = physical.groupby(["epoch", "slot", "role"]).size()
    wanted = all(roles.get((e, slot, role), 0) == n_keys for e in range(s.epochs)
                 for slot, role in ((0, "baseline"), (2, "astig_D"), (3, "alpha105_E")))
    _metric(rows, "S4-01", "slot 0/2/3 roles per epoch", f"{roles.get((0, 0, 'baseline'), 0)} baseline, "
            f"{roles.get((0, 2, 'astig_D'), 0)} astig_D, {roles.get((0, 3, 'alpha105_E'), 0)} alpha105_E (epoch 0)",
            f"{n_keys} each", wanted)
    _metric(rows, "S4-01", "poisson_only roles", ", ".join(sorted(noise["role"].unique())), "baseline only",
            set(noise["role"]) == {"baseline"})
    grid = np.linspace(0.01, 0.99, 99)
    quantiles = pd.DataFrame({"quantile": grid, "analytic_dose": [dose_quantile(low, high, q) for q in grid],
                              "empirical_dose": np.quantile(physical["dose"].to_numpy(), grid),
                              "se_log_fraction": np.sqrt(grid * (1 - grid) / n), "n": n})
    return pd.concat([physical, noise], ignore_index=True), pd.DataFrame(rows), quantiles


def save_schedule(schedule: pd.DataFrame, stage_dir: Path = REPORTS / "stage_04") -> Path:
    """Write the planned schedule as Zstandard Parquet (atomically).

    .. code-block:: python

        save_schedule(schedule)
    """
    path = stage_dir / "dose_schedule.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    pq.write_table(pa.Table.from_pandas(schedule, preserve_index=False), tmp, compression="zstd")
    tmp.replace(path)
    return path


# ---------------------------------------------------------------------------------------------------------------------
# S4-02: counts and the input-space comparison on real training views
# ---------------------------------------------------------------------------------------------------------------------


def count_moments(manifest: pd.DataFrame, s: Settings, cache: StackCache,
                  realize: Callable[..., tuple[torch.Tensor, np.ndarray]] = realize_view) -> pd.DataFrame:
    """Per-pixel count mean and variance of repeated realizations, decoded from the model input, by λ bin.

    Each configured role of the configured example is realized ``moment_replicas`` times at the dose quantile
    ``moment_dose_quantile`` through ``realize`` (the sampler's own path). Pixels are pooled in log bins of
    ``λ = s I``. Standard errors are Poisson: ``sqrt(Σλ/K)/Σλ`` for the mean and ``sqrt(Σ(λ + 2λ²)/K)/Σλ`` for the
    variance. A bin passes within 5 SE.

    .. code-block:: python

        moments = count_moments(manifest, s, cache)
    """
    logical = logical_id(manifest, *s.quartet)
    dose = dose_quantile(*s.dose_range, s.moment_quantile)
    edges = np.logspace(-3, 7, 31)
    rows = []
    for role in s.moment_roles:
        view = manifest[(manifest["logical_id"] == logical) & (manifest["role"] == role)].iloc[0].to_dict()
        clean, probe_sum = cache.plane(view)
        scale = dose / probe_sum
        rate, keep = clean.astype(np.float64) * scale, clean < KEEP_BELOW
        total, total_sq, k = np.zeros_like(rate), np.zeros_like(rate), s.moment_replicas
        for r in range(k):
            realized, _ = realize(clean, probe_sum, dose, stream_rng("counts", s.seed, 0, "moments", view["view_id"], r))
            counts = decode_counts(_window(realized), scale)
            total += counts
            total_sq += counts ** 2
        mean = total / k
        var = (total_sq - k * mean ** 2) / (k - 1)
        which = np.digitize(rate, edges) - 1
        for b in range(len(edges) - 1):
            sel = keep & (which == b)
            if sel.sum() < 20:
                continue
            lam = float(rate[sel].sum())
            mean_se = math.sqrt(lam / k) / lam
            var_se = math.sqrt(float((rate[sel] + 2 * rate[sel] ** 2).sum()) / k) / lam
            mean_ratio, var_ratio = float(mean[sel].sum()) / lam, float(var[sel].sum()) / lam
            rows.append({"role": role, "view_id": view["view_id"], "dose": dose, "replicas": k,
                         "lam_low": edges[b], "lam_high": edges[b + 1], "lam_center": math.sqrt(edges[b] * edges[b + 1]),
                         "n_pixels": int(sel.sum()), "mean_ratio": mean_ratio, "mean_se": mean_se,
                         "mean_z": (mean_ratio - 1) / mean_se, "var_ratio": var_ratio, "var_se": var_se,
                         "var_z": (var_ratio - 1) / var_se,
                         "passed": abs(mean_ratio - 1) <= 5 * mean_se and abs(var_ratio - 1) <= 5 * var_se})
    return pd.DataFrame(rows)


VIEW_RECORD = ["arm", "alpha", "depth_A", "slot", "role", "uuid", "logical_id", "view_id", "dose", "probe_sum",
               "probe_sum_file", "expected_total", "counted_total", "total_z", "mean_ratio", "dispersion",
               "max_residual", "clipped_px", "zero_px", "realized_sha256"]


def input_space(manifest: pd.DataFrame, s: Settings, cache: StackCache) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Realize the epoch-0 visit of every training specimen at each α and subset depth in both arms; compare views.

    For each slot k = 1-3 and each specimen, ``own`` is the RMS fixed-window distance to the same example's slot 0.
    ``rival`` is the smallest distance to another specimen's slot 0 at the same α and depth. A hit means own <
    rival. Every realized batch must pass the trainer boundary.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        One row per realized view (identities, probe sums, certificate) and one per retrieval query.

    .. code-block:: python

        subset_views, retrieval = input_space(manifest, s, cache)
    """
    uuids = sorted(manifest["uuid"].unique())
    formula = manifest.groupby("uuid")["pretty_formula"].first() if "pretty_formula" in manifest else None
    samplers = {arm: make_sampler(manifest, arm, s, cache) for arm in ARMS}
    view_rows, queries = [], []
    for alpha in s.alphas:
        for depth in s.depths:
            items = visit_items([logical_id(manifest, u, alpha, depth) for u in uuids], epoch=0)
            for arm, sampler in samplers.items():
                batch = sampler.realize(sampler.plan(items))
                encoder_inputs(batch)
                view_rows.append(batch.views.assign(alpha=alpha)[VIEW_RECORD])
                flat = decode_window(batch.x)[:, :, 0].reshape(4, len(uuids), -1)
                roles = batch.views.set_index(["slot", "position"])["role"]
                for k in (1, 2, 3):
                    for i, uuid in enumerate(uuids):
                        distance = np.sqrt(((flat[k, i] - flat[0]) ** 2).mean(axis=1))
                        rivals = np.delete(distance, i)
                        j = int(np.argmin(rivals))
                        queries.append({"arm": arm, "alpha": alpha, "depth_A": depth, "slot": k,
                                        "role": roles[(k, i)], "uuid": uuid,
                                        "formula": formula[uuid] if formula is not None else uuid,
                                        "own_distance": float(distance[i]), "rival_distance": float(rivals[j]),
                                        "rival_uuid": [u for u in uuids if u != uuid][j],
                                        "hit": bool(distance[i] < rivals[j]),
                                        "rival_own_ratio": float(rivals[j] / distance[i])})
    return pd.concat(view_rows, ignore_index=True), pd.DataFrame(queries)


def input_space_summary(retrieval: pd.DataFrame) -> pd.DataFrame:
    """Per arm and slot, pooled and by α and depth: median distances, hit rate and rival/own ratio quantiles.

    ``noise_ratio`` is the arm's median own distance over the poisson_only median for the same slot and cell.

    .. code-block:: python

        summary = input_space_summary(retrieval)
    """
    parts = []
    for keys in (["arm", "slot"], ["arm", "slot", "alpha"], ["arm", "slot", "alpha", "depth_A"]):
        table = retrieval.groupby(keys).agg(
            queries=("hit", "size"), own_median=("own_distance", "median"), rival_median=("rival_distance", "median"),
            hit_rate=("hit", "mean"), ratio_p10=("rival_own_ratio", lambda r: float(np.quantile(r, 0.1))),
            ratio_median=("rival_own_ratio", "median")).reset_index()
        noise = table.loc[table["arm"] == "poisson_only", [*keys[1:], "own_median"]]
        table = table.merge(noise.rename(columns={"own_median": "noise_own"}), on=keys[1:], how="left")
        table["noise_ratio"] = table["own_median"] / table.pop("noise_own")
        parts.append(table.assign(level=" x ".join(keys[1:])))
    out = pd.concat(parts, ignore_index=True)
    out["meets_noise_study"] = (out["hit_rate"] >= 0.95) & (out["ratio_p10"] >= 1.05)
    return out[["level", "arm", "slot", "alpha", "depth_A", "queries", "own_median", "rival_median", "noise_ratio",
                "hit_rate", "ratio_p10", "ratio_median", "meets_noise_study"]]


def count_totals(subset_views: pd.DataFrame) -> pd.DataFrame:
    """Total-count z of every distinct realized view in the subset (slot 0 is shared by the arms) against N(0, 1).

    .. code-block:: python

        totals = count_totals(subset_views)
    """
    z = subset_views.drop_duplicates("realized_sha256")["total_z"].to_numpy()
    n = len(z)
    mean, sd = float(z.mean()), float(z.std(ddof=1))
    return pd.DataFrame([{"views": n, "z_mean": mean, "z_sd": sd, "z_max_abs": float(np.abs(z).max()),
                          "mean_bound": 4 / math.sqrt(n), "sd_bound": 4 / math.sqrt(2 * n),
                          "passed": abs(mean) <= 4 / math.sqrt(n) and abs(sd - 1) <= 4 / math.sqrt(2 * n)}])


def probe_sums(subset_views: pd.DataFrame) -> pd.DataFrame:
    """Per α and role: the file probe sums used for counting, their equality with the manifest and the 1.05 α ratio.

    .. code-block:: python

        probes = probe_sums(subset_views)
    """
    views_ = subset_views[subset_views["arm"] == "physical_fixed"].drop_duplicates("view_id")
    table = views_.groupby(["alpha", "role"]).agg(
        views=("view_id", "size"), probe_sum_min=("probe_sum_file", "min"), probe_sum_max=("probe_sum_file", "max"),
        equal_to_manifest=("probe_sum_file", lambda p: bool((p == views_.loc[p.index, "probe_sum"]).all()))
    ).reset_index()
    base = views_[views_["role"] == "baseline"].groupby(["alpha", "uuid"])["probe_sum_file"].first()
    wide = views_[views_["role"] == "alpha105_E"].groupby(["alpha", "uuid"])["probe_sum_file"].first() / base
    ratio = wide.groupby("alpha").median()
    table["ratio_to_baseline_median"] = [ratio.get(a) if r == "alpha105_E" else 1.0
                                         for a, r in zip(table["alpha"], table["role"], strict=True)]
    return table


# ---------------------------------------------------------------------------------------------------------------------
# Figures (imshow origin="upper", x = col, y = row)
# ---------------------------------------------------------------------------------------------------------------------


def _canvas(rows: int, cols: int, width: float = 2.8, height: float = 2.7) -> tuple[Figure, np.ndarray]:
    fig = Figure(figsize=(width * cols + 0.6, height * rows + 0.6), layout="constrained")
    FigureCanvasAgg(fig)
    return fig, fig.subplots(rows, cols, squeeze=False)


def _bare(ax: Any) -> None:
    ax.set_xticks([])
    ax.set_yticks([])


def _save(fig: Figure, records: list[dict[str, Any]], name: str, figures: Path) -> Path:
    figures.mkdir(parents=True, exist_ok=True)
    png = figures / f"{name}.png"
    fig.savefig(png, dpi=110)
    replace_atomically(figures / f"{name}.csv", pd.DataFrame(records).to_csv(index=False, lineterminator="\n"))
    return png


def _optics_label(row: Mapping[str, Any]) -> str:
    aberrations = json.loads(row["aberrations_json"])
    parts = [f"{k} {v:+.0f} Å" if k.startswith("C") else f"{k} {v:.2f}" for k, v in aberrations.items()]
    return f"α {row['semiangle_effective_mrad']:g} mrad" + (", " + ", ".join(parts) if parts else "")


def toy_figure(first: Mapping[str, QuartetBatch], s: Settings, figures: Path) -> Path:
    """Toy routing: each arm's first example, one panel per slot, with the five role cells outlined.

    .. code-block:: python

        toy_figure(first, s, FIGURES)
    """
    fig, axes = _canvas(len(ARMS), 4)
    records = []
    for i, arm in enumerate(ARMS):
        batch = first[arm]
        for row in batch.views[batch.views["position"] == 0].to_dict("records"):
            ax, window = axes[i, row["slot"]], _window(batch.x[row["slot"], 0])
            ax.imshow(window, cmap="gray", vmin=0, vmax=1, origin="upper")
            observed = toy_role(window)
            for _, role, _ in TOY_CASES:
                rs, cs = toy_cell(role)
                color = VERMILLION if role == observed else SLOT_COLORS[1]
                ax.add_patch(Rectangle((cs.start - 0.5, rs.start - 0.5), cs.stop - cs.start, rs.stop - rs.start,
                                       fill=False, ec=color, lw=1.2 if role == observed else 0.6))
                ax.text(cs.start, rs.start - 3, role.replace("defocus_", "def_"), color=color, fontsize=6)
            ax.set_title(f"{arm} · slot {row['slot']}\nassigned {row['role']}\nbrightest cell {observed}", fontsize=7)
            _bare(ax)
            records.append({"arm": arm, "slot": row["slot"], "logical_id": row["logical_id"], "role": row["role"],
                            "view_id": row["view_id"], "dose": row["dose"], "observed_role": observed,
                            "realized_sha256": row["realized_sha256"], "vmin": 0, "vmax": 1, "image": "window w"})
    fig.suptitle("Toy quartet routing: four distinguishable frames (window w; outlined: role cells, vermillion: brightest)",
                 fontsize=8)
    return _save(fig, records, f"toy_paired_seed{s.seed}_routing_contact", figures)


def contact_sheet(batches: Mapping[str, QuartetBatch], s: Settings, cache: StackCache, figures: Path) -> Path:
    """The real example's four slots: clean window, physical_fixed and poisson_only realizations (epoch 0).

    .. code-block:: python

        contact_sheet(batches, s, cache, FIGURES)
    """
    uuid, alpha, depth = s.quartet
    fig, axes = _canvas(3, 4)
    records = []
    physical = batches["physical_fixed"].views.sort_values("slot").to_dict("records")
    for row in physical:
        clean, _ = cache.plane(row)
        window = log_window(torch.from_numpy(clean)).numpy()
        ax = axes[0, row["slot"]]
        ax.imshow(window, cmap="magma", vmin=0, vmax=1, origin="upper")
        ax.set_title(f"slot {row['slot']} · {row['role']} · clean\n{row['field_id'][:18]}\n{_optics_label(row)}",
                     fontsize=6.5)
        _bare(ax)
        records.append({"row": "clean", "arm": "", "slot": row["slot"], "role": row["role"], "view_id": row["view_id"],
                        "field_id": row["field_id"], "depth_A": row["depth_A"], "dose": "", "expected_total": "",
                        "counted_total": "", "realized_sha256": "", "clean_sha256": row["clean_sha256"], "vmin": 0,
                        "vmax": 1})
    for i, arm in enumerate(ARMS, start=1):
        batch = batches[arm]
        for row in batch.views.sort_values("slot").to_dict("records"):
            ax = axes[i, row["slot"]]
            image = ax.imshow(_window(batch.x[row["slot"], row["position"]]), cmap="magma", vmin=0, vmax=1,
                              origin="upper")
            ax.set_title(f"{arm} · slot {row['slot']} · {row['role']}\nD = {row['dose']:.3g} e⁻, counts "
                         f"{row['counted_total']:.4g} (exp. {row['expected_total']:.4g})", fontsize=6.5)
            _bare(ax)
            records.append({"row": "realized", "arm": arm, "slot": row["slot"], "role": row["role"],
                            "view_id": row["view_id"], "field_id": row["field_id"], "depth_A": row["depth_A"],
                            "dose": row["dose"], "expected_total": row["expected_total"],
                            "counted_total": row["counted_total"], "realized_sha256": row["realized_sha256"],
                            "clean_sha256": row["clean_sha256"], "vmin": 0, "vmax": 1})
    fig.colorbar(image, ax=axes[:, -1], shrink=0.6, label="window w (fixed log window, before channel normalization)")
    fig.suptitle(f"Training example {uuid[:8]} · {alpha} mrad · {depth} Å · SSL seed {s.seed} · epoch 0", fontsize=8)
    return _save(fig, records, f"train_paired_seed{s.seed}_{uuid}_a{alpha}_d{depth}_contact", figures)


def dose_figure(schedule: pd.DataFrame, quantiles: pd.DataFrame, s: Settings, figures: Path) -> Path:
    """Planned doses over the horizon: log-dose fraction histogram and quantile-quantile plot against the law.

    .. code-block:: python

        dose_figure(schedule, quantiles, s, FIGURES)
    """
    low, high = s.dose_range
    doses = schedule.loc[schedule["arm"] == "physical_fixed", "dose"].to_numpy()
    u = np.log(doses / low) / math.log(high / low)
    fig, axes = _canvas(1, 2, width=3.6, height=3.0)
    ax = axes[0, 0]
    ax.hist(u, bins=50, range=(0, 1), density=True, color=BLUE, alpha=0.75, label=f"{len(u):,} slot doses")
    ax.axhline(1.0, color="black", lw=1, ls="--", label="log-uniform law")
    ax.set_xlabel("log(D / 3e6) / log(10)")
    ax.set_ylabel("density")
    ax.legend(fontsize=7)
    ax = axes[0, 1]
    ax.loglog(quantiles["analytic_dose"], quantiles["empirical_dose"], "o", ms=2.5, color=BLUE, label="quantiles")
    ax.loglog([low, high], [low, high], color="black", lw=1, ls="--", label="equality")
    marks = quantiles[np.isclose(quantiles["quantile"], QUANTILES[0]) | np.isclose(quantiles["quantile"], QUANTILES[1])
                      | np.isclose(quantiles["quantile"], QUANTILES[2])]
    ax.loglog(marks["analytic_dose"], marks["empirical_dose"], "s", ms=6, mfc="none", color=VERMILLION,
              label="p10 / p50 / p90")
    # Label only the range ends and the decade: minor log labels collide on a one-decade axis.
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_ticks([low, 1e7, high], [f"{low:.0e}", "1e+07", f"{high:.0e}"])
        axis.set_minor_formatter(NullFormatter())
    ax.set_xlabel("analytic dose (e⁻/frame)")
    ax.set_ylabel("planned dose (e⁻/frame)")
    ax.legend(fontsize=7)
    fig.suptitle(f"Slot doses of physical_fixed (= poisson_only), {s.epochs} epochs, SSL seed {s.seed}", fontsize=8)
    records = quantiles.assign(arm="paired", seed=s.seed).to_dict("records")
    return _save(fig, records, f"train_paired_seed{s.seed}_dose_aggregate", figures)


def moments_figure(moments: pd.DataFrame, s: Settings, figures: Path) -> Path:
    """Count mean/λ and variance/λ by λ bin with Poisson standard errors, one series per role.

    .. code-block:: python

        moments_figure(moments, s, FIGURES)
    """
    uuid, alpha, depth = s.quartet
    fig, axes = _canvas(1, 2, width=3.6, height=3.0)
    for (column, se, label), ax in zip((("mean_ratio", "mean_se", "mean / λ"), ("var_ratio", "var_se", "variance / λ")),
                                       axes[0], strict=True):
        for role, marker, color in zip(s.moment_roles, ("o", "s"), (BLUE, ORANGE), strict=False):
            part = moments[moments["role"] == role]
            ax.errorbar(part["lam_center"], part[column], yerr=part[se], fmt=marker, ms=3, color=color, capsize=2,
                        label=role)
        ax.axhline(1.0, color="black", lw=1, ls="--")
        ax.set_xscale("log")
        ax.set_xlabel("expected count λ = s I (bin center)")
        ax.set_ylabel(label)
        ax.legend(fontsize=7)
    fig.suptitle(f"Counts decoded from the model input, {int(moments['replicas'].iloc[0])} realizations at "
                 f"D = {moments['dose'].iloc[0]:.3g} e⁻ ({uuid[:8]}, {alpha} mrad, {depth} Å)", fontsize=8)
    return _save(fig, moments.to_dict("records"), f"train_paired_seed{s.seed}_{uuid}_a{alpha}_d{depth}_count_moments",
                 figures)


def input_space_figure(summary: pd.DataFrame, s: Settings, figures: Path) -> Path:
    """Own cross-view distance versus depth per α (solid physical_fixed, dashed poisson_only) and retrieval.

    .. code-block:: python

        input_space_figure(summary, s, FIGURES)
    """
    cells = summary[summary["level"] == "slot x alpha x depth_A"]
    pooled = summary[summary["level"] == "slot"]
    fig, axes = _canvas(1, len(s.alphas) + 1, width=3.0, height=3.0)
    for ax, alpha in zip(axes[0], s.alphas, strict=False):
        for (arm, slot), part in cells[cells["alpha"] == alpha].groupby(["arm", "slot"]):
            ax.plot(part["depth_A"], part["own_median"], marker="o", ms=3, color=SLOT_COLORS[slot],
                    ls="-" if arm == "physical_fixed" else "--", label=f"{arm} · slot {slot}")
        ax.set_title(f"{alpha} mrad", fontsize=8)
        ax.set_xlabel("depth (Å)")
        ax.set_ylabel("median RMS Δw, slot 0 vs slot k")
    axes[0, 0].legend(fontsize=6)
    ax = axes[0, -1]
    for i, arm in enumerate(ARMS):
        part = pooled[pooled["arm"] == arm].sort_values("slot")
        bars = ax.bar(part["slot"] + (i - 0.5) * 0.38, part["ratio_p10"], width=0.38,
                      color=[SLOT_COLORS[k] for k in part["slot"]], hatch="" if i == 0 else "//", alpha=0.8,
                      label=arm)
        for bar, hit in zip(bars, part["hit_rate"], strict=True):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{hit:.2f}", ha="center", va="bottom",
                    fontsize=6)
    ax.axhline(1.05, color="black", lw=1, ls="--", label="noise-study p10 criterion 1.05")
    ax.set_xticks([1, 2, 3])
    ax.set_xlabel("query slot (labels: hit rate)")
    ax.set_ylabel("p10 of rival / own distance")
    # Headroom above the tallest bar keeps the legend clear of the hit-rate labels.
    ax.set_ylim(0, 1.4 * pooled["ratio_p10"].max())
    ax.legend(fontsize=6, loc="upper left")
    fig.suptitle(f"Input space on {cells['queries'].iloc[0]} training specimens per α and depth (epoch-0 visit, "
                 f"SSL seed {s.seed})", fontsize=8)
    return _save(fig, summary.to_dict("records"), f"train_paired_seed{s.seed}_input_space_aggregate", figures)


# ---------------------------------------------------------------------------------------------------------------------
# Check rows and the report
# ---------------------------------------------------------------------------------------------------------------------


def _ok(flag: Any) -> str:
    return "PASS" if bool(flag) else "FAIL"


def s4_01_row(toy: pd.DataFrame, faults: pd.DataFrame, invalid: pd.DataFrame, quartet: pd.DataFrame,
              replay: pd.DataFrame, schedule: pd.DataFrame, stage_dir: Path) -> CheckRow:
    """S4-01: slot/field routing, identical teacher/student globals, deterministic replay and fresh repeat visits.

    .. code-block:: python

        row = s4_01_row(toy, faults, invalid, quartet, replay, dose_summary, STAGE_DIR)
    """
    order_rows = schedule[schedule["check"].str.contains("S4-01")]
    revisit = quartet.pivot_table(index=["arm", "slot"], columns="epoch", values="realized_sha256", aggfunc="first")
    quartet_ok = (quartet["routed"].all() and quartet["replay_identical"].all()
                  and quartet["teacher_student_same"].all() and (quartet["boundary_error"] == "").all()
                  and (revisit[0] != revisit[1]).all())
    expected = ("Toy (four distinguishable frames) and one real quartet: each slot realizes its assigned view (physical: "
                "4 distinct views/fields; poisson_only: 4 reads of the slot-0 view); teacher globals = student slots "
                "0-1 (same storage and SHA-256); bitwise replay by a fresh sampler and by DataLoader workers; fresh "
                "tensors and doses on every revisit; balanced alternating signs; matched order/signs/doses; every "
                "injected boundary fault and invalid input rejected naming its ID")
    observed = (f"toy: {int(toy['routed'].sum())}/{int(toy['views'].sum())} views routed, arms pass "
                f"{int(toy['passed'].sum())}/{len(toy)}; real quartet: {int(quartet['routed'].sum())}/{len(quartet)} "
                f"routed, replay {int(quartet['replay_identical'].sum())}/{len(quartet)}, fresh on revisit "
                f"{int((revisit[0] != revisit[1]).sum())}/{len(revisit)}; real replay {int(replay['passed'].sum())}/"
                f"{len(replay)} batches; schedule {int(order_rows['passed'].sum())}/{len(order_rows)}; faults caught "
                f"{int(faults['passed'].sum())}/{len(faults)}; invalid inputs rejected {int(invalid['passed'].sum())}/"
                f"{len(invalid)}")
    ok = (toy["passed"].all() and faults["passed"].all() and invalid["passed"].all() and quartet_ok
          and replay["passed"].all() and order_rows["passed"].all() and len(order_rows) == 7)
    names = ("toy_routing", "toy_summary", "boundary_faults", "invalid_inputs", "quartet_views", "replay",
             "dose_summary")
    return CheckRow("S4-01", _ok(ok), expected, observed, evidence=[str(stage_dir / f"{n}.csv") for n in names])


def s4_02_row(schedule: pd.DataFrame, moments: pd.DataFrame, totals: pd.DataFrame, probes: pd.DataFrame,
              summary: pd.DataFrame, retrieval: pd.DataFrame, s: Settings, stage_dir: Path) -> CheckRow:
    """S4-02: dose and count statistics within sampling uncertainty; the input-space comparison recorded.

    .. code-block:: python

        row = s4_02_row(dose_summary, moments, totals, probes, summary, retrieval, s, STAGE_DIR)
    """
    dose_rows = schedule[schedule["check"].str.contains("S4-02")]
    expected_queries = len(ARMS) * 3 * len(s.alphas) * len(s.depths) * retrieval["uuid"].nunique()
    pooled = summary[summary["level"] == "slot"].set_index(["arm", "slot"])
    flagged = summary[(summary["level"] == "slot x alpha") & ~summary["meets_noise_study"]]
    expected = (f"Doses log-uniform on [{s.dose_range[0]:.0e}, {s.dose_range[1]:.0e}] (p10/p50/p90 within 4 SE, KS "
                "below the 0.1% critical value, slots uncorrelated, matched across arms, fresh per visit); per-view "
                "probe sums from each file = manifest; total-count z mean and SD within 4 SE of N(0,1); per-pixel "
                "count mean/var ratios within 5 SE of 1 in every λ bin; input-space comparison recorded for both arms, "
                "slots 1-3, every specimen, α and subset depth")
    hits = ", ".join(f"{arm.split('_')[0]} s{k} {pooled.loc[(arm, k), 'hit_rate']:.2f}/"
                     f"{pooled.loc[(arm, k), 'ratio_p10']:.2f}" for arm in ARMS for k in (1, 2, 3))
    observed = (f"dose metrics {int(dose_rows['passed'].sum())}/{len(dose_rows)}; moments {int(moments['passed'].sum())}/"
                f"{len(moments)} bins; total z mean {totals['z_mean'].iloc[0]:+.3f}, SD {totals['z_sd'].iloc[0]:.3f} "
                f"over {int(totals['views'].iloc[0])} views; probe sums equal in {int(probes['equal_to_manifest'].sum())}"
                f"/{len(probes)} α x role groups; retrieval queries {len(retrieval)}/{expected_queries} (hit rate / p10 "
                f"ratio: {hits}); α cells below the noise-study criteria: {len(flagged)}")
    ok = (dose_rows["passed"].all() and len(dose_rows) == 8 and moments["passed"].all() and len(moments) > 0
          and totals["passed"].all() and probes["equal_to_manifest"].all() and len(retrieval) == expected_queries)
    notes = "Retrieval and distances are recorded for review; the noise-study criteria are not pass/fail here."
    names = ("dose_summary", "dose_quantiles", "count_moments", "count_totals", "probe_sums", "subset_views",
             "retrieval", "input_space_summary")
    return CheckRow("S4-02", _ok(ok), expected, observed, notes=notes,
                    evidence=[str(stage_dir / f"{n}.csv") for n in names] + [str(stage_dir / "dose_schedule.parquet")])


def write_report(rows: Sequence[CheckRow], figures: Sequence[Path], fingerprints: Mapping[str, Any],
                 cache: StackCache, written_by: str, reports: Path = REPORTS) -> tuple[Path, Path]:
    """Write ``reports/stage_04/checks.csv`` and ``reports/stage_04.json`` from the same rows.

    .. code-block:: python

        write_report([s1, s2], figures, fingerprints, cache, "notebooks/stage04_view_sampler_check.ipynb")
    """
    sources = {name: sha256_file(PROJECT_ROOT / "src" / "dinoexplora_pilot" / name) for name in SOURCES}
    extra = {"state": "ready for Iman / verification pending", "written_by": written_by,
             "departures": list(DEPARTURES), "figures": [str(f) for f in figures],
             "sampler_fingerprints": dict(fingerprints), "stack_cache": cache.info(), "sources_sha256": sources}
    return write_stage_report(reports, 4, TITLE, list(rows), extra=extra)


def run_verify(config: Path | str = DEFAULT_CONFIG, reports: Path = REPORTS) -> bool:
    """The whole check, as the notebook runs it: tables, figures, schedule and the S4 check rows.

    .. code-block:: python

        ok = run_verify("configs/pilot.yaml")
    """
    started = time.time()
    cfg = load_config(config)
    s, stage_dir = settings(cfg), reports / "stage_04"
    figures_dir = stage_dir / "figures"
    manifest = load_training_manifest(cfg)
    cache = StackCache(s.cache_bytes)
    fingerprints = {arm: make_sampler(manifest, arm, s, StackCache(0)).fingerprint() for arm in ARMS}
    with toy_dataset() as (root, toy):
        routing, first = toy_routing(toy, s)
        toy_table = toy_summary(routing)
        faults, invalid = boundary_faults(toy, s), invalid_inputs(toy, root, s)
        figures = [toy_figure(first, s, figures_dir)]
    quartet, batches = real_quartet(manifest, s, cache)
    figures.append(contact_sheet(batches, s, cache, figures_dir))
    replay = replay_check(manifest, s, cache)
    schedule, dose_summary, quantiles = dose_schedule(manifest, s)
    figures.append(dose_figure(schedule, quantiles, s, figures_dir))
    moments = count_moments(manifest, s, cache)
    figures.append(moments_figure(moments, s, figures_dir))
    subset_views, retrieval = input_space(manifest, s, cache)
    summary = input_space_summary(retrieval)
    figures.append(input_space_figure(summary, s, figures_dir))
    totals, probes = count_totals(subset_views), probe_sums(subset_views)
    tables = {"toy_routing": routing, "toy_summary": toy_table, "boundary_faults": faults, "invalid_inputs": invalid,
              "quartet_views": quartet, "replay": replay, "dose_summary": dose_summary, "dose_quantiles": quantiles,
              "count_moments": moments, "count_totals": totals, "probe_sums": probes, "subset_views": subset_views,
              "retrieval": retrieval, "input_space_summary": summary}
    for name, table in tables.items():
        save_table(name, table, stage_dir)
    save_schedule(schedule, stage_dir)
    rows = [s4_01_row(toy_table, faults, invalid, quartet, replay, dose_summary, stage_dir),
            s4_02_row(dose_summary, moments, totals, probes, summary, retrieval, s, stage_dir)]
    write_report(rows, figures, fingerprints, cache, "python -m dinoexplora_pilot verify_views", reports)
    for row in rows:
        print(f"{row.id} {row.status}: {row.observed}")
    print(f"wall time {time.time() - started:.0f} s")
    return all(row.status == "PASS" for row in rows)
