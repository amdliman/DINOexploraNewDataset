"""Stage 6 check (GPU): the one-layer detector (S6-01), the decoding/matching/AP fixtures after a Parquet round trip
(S6-02), and the extraction precision, the realized fit budget and the fitted ``pretrained`` baseline on clean train and
validation frames (S6-03).

Called step by step by ``notebooks/stage06_detector_scoring_check.ipynb`` and as a whole by
``python -m dinoexplora_pilot verify_detector``. Inputs are the verified Stage 3 probe frames and their A7 records,
read without any write, with only train and validation splits; locked-test frames are never read. Outputs go to
``reports/stage_06/``:

- the check tables (CSV) and ``probe_protocol.json``;
- the complete evaluation exports (zstd Parquet) under ``exports/run=stage06_baseline/split=<split>/arm=pretrained/
  milestone=step0/regime=clean/``, and the fixture exports under ``fixtures/``;
- the canonical and fitted heads under ``heads/``;
- figures under ``figures/``;
- ``checks.csv`` and ``reports/stage_06.json``.

.. code-block:: python

    cfg = load_config()
    s = settings(cfg)
    inputs = load_inputs(cfg, s)
"""

import io
import json
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from matplotlib.patches import Circle
from torch import Tensor, nn
from torch.nn import functional as F

from dinoexplora_pilot import a7
from dinoexplora_pilot.audit import sha256_file
from dinoexplora_pilot.backbone import build_backbone
from dinoexplora_pilot.config import DEFAULT_CONFIG, PROJECT_ROOT, load_config
from dinoexplora_pilot.counting import count_frame, dose_quantile
from dinoexplora_pilot.detection import (
    DetectionSettings,
    FrameScore,
    candidates,
    export_tables,
    match_centers,
    metrics_from_tables,
    micro,
    read_exports,
    score_frame,
    write_exports,
)
from dinoexplora_pilot.labels import LabelCache, LabelKey, Labels, cache_path, read_target_plane
from dinoexplora_pilot.probe import (
    CHANNELS,
    HEAD_PARAMETERS,
    PATCH,
    Detector,
    FreshFit,
    canonical_head,
    check_weight,
    feature_precision,
    feature_scope,
    fit_fresh,
    head_scope,
    masked_bce_sum,
    patch_features,
    precision_flags,
    predict,
    probe_order,
    probe_protocol,
    tensor_sha256,
)
from dinoexplora_pilot.probe_targets import (
    TargetConfig,
    fingerprint,
    geometric_mask,
    measure_training_mass,
    supervision,
)
from dinoexplora_pilot.reporting import CheckRow, replace_atomically, write_stage_report
from dinoexplora_pilot.stage04 import BLUE, GREEN, ORANGE, VERMILLION, _bare, _canvas, _save, save_table
from dinoexplora_pilot.views import (
    CEILING,
    IMAGENET_MEAN,
    IMAGENET_STD,
    OFFSET,
    StackCache,
    log_window,
    preprocess,
    stream_rng,
)

TITLE = "One-layer detector, scoring and baseline"
REPORTS = PROJECT_ROOT / "reports"
SOURCES = ("probe.py", "detection.py", "probe_targets.py", "labels.py", "views.py", "backbone.py", "stage06.py")
SPLITS = ("train", "validation")
ARM, MILESTONE, RUN, REGIME = "pretrained", "step0", "stage06_baseline", "clean"
ARM_LABEL = "pretrained · SSL step 0"
ALPHA_COLORS = {1: BLUE, 2: ORANGE, 4: GREEN}
SPLIT_COLORS = {"train": BLUE, "validation": VERMILLION}
FRAME_COLUMNS = ["frame_id", "split", "uuid", "pretty_formula", "family_id", "nominal_alpha_mrad", "alpha_eff_mrad",
                 "depth_A", "depth_index", "depth_band", "view_id", "target_id", "targets_sha256", "plane_sha256",
                 "label_sha256", "beam_radius_px"]
DEPARTURES = (
    ("Head initialization: one canonical Conv2d(384, 256, 1) drawn on the CPU from torch.manual_seed of SHA-256('pilot-"
     "probe-head-init-v1:<probe_seed>') in a forked RNG (17_DINOexplora seeded the generator with probe_seed itself)"),
    ("Fit order: each epoch is a keyed permutation of the sorted training frame IDs (stream 'order', order seed, key "
     "'probe-fit', epoch), identical for every fresh fit; 17_DINOexplora used SeedSequence([order_seed, phase, epoch])"),
    ("Frozen features are extracted once per encoder in a fixed layout (sorted frame IDs, batches of the extraction "
     "batch) and reused by all five epochs and by scoring; the frozen encoder is deterministic in eval mode, so this "
     "equals re-extracting every epoch under the same layout"),
    ("Constant LR without a scheduler object; the head runs in IEEE FP32 with autocast off and deterministic cuDNN"),
    ("Candidate export: one decode at threshold 0 keeps every eligible post-NMS maximum; the primary predictions at 0.5 "
     "are its prefix with score >= 0.5 (greedy NMS visits them first and lower scores cannot suppress them)"),
    ("Weak-peak strata: four I_G bins with edges at the 25/50/75% quantiles of all accepted training centers' I_G "
     "(fixed in the probe protocol before validation scoring)"),
    ("Stage 6 panels: one figure per seeded Stage 1 panel frame (9 train, 9 validation) with the single 'pretrained' "
     "row; Stage 7 adds one row per adapted arm with the same function"),
    ("The A7 cache is opened read-only (SQLite mode=ro); every record must equal the verified Stage 3 label digest"),
)


@dataclass(frozen=True)
class Settings:
    """The check's parameters: fit budget and seeds from ``budget``, the rest from ``detector``.

    .. code-block:: python

        s = settings(load_config())
    """

    epochs: int
    batch: int
    extraction_batch: int
    feature_precision: str
    probe_seed: int
    order_seed: int
    optimizer: dict[str, Any]
    decode: DetectionSettings
    target: TargetConfig
    intensity_quantiles: tuple[float, ...]
    bootstrap_draws: int
    bootstrap_seed: int
    row_group_rows: int
    thresholds: tuple[float, ...]
    weak_validation_f1: float
    operating_point_gain: float
    loss_rel: float
    adamw_abs: float
    precision_frames: int
    dose_range: tuple[float, float]


def settings(cfg: Mapping[str, Any]) -> Settings:
    """Check settings; refuses a probe budget other than one microbatch per update with the tail included.

    .. code-block:: python

        s = settings(cfg)
        assert s.batch == 64 and s.epochs == 5
    """
    probe, det = cfg["budget"]["probe"], cfg["detector"]
    if (int(probe["microbatch"]) != int(probe["effective_batch"]) or int(probe["accumulation"]) != 1
            or probe["tail"] != "include" or probe["precision"] != "fp32"):
        raise ValueError(f"budget.probe {probe}: the head fit needs microbatch = effective batch, accumulation 1, "
                         "the tail included and FP32 head precision")
    check = det["check"]
    return Settings(epochs=int(probe["epochs"]), batch=int(probe["effective_batch"]),
                    extraction_batch=int(probe["extraction_batch"]), feature_precision=str(probe["feature_precision"]),
                    probe_seed=int(cfg["budget"]["probe_seed"]), order_seed=int(cfg["budget"]["order_seed"]),
                    optimizer=dict(det["optimizer"]), decode=DetectionSettings(**det["decode"]),
                    target=TargetConfig(**cfg["labels"]["probe"]["target"]),
                    intensity_quantiles=tuple(float(q) for q in det["intensity_quantiles"]),
                    bootstrap_draws=int(det["bootstrap"]["draws"]), bootstrap_seed=int(det["bootstrap"]["seed"]),
                    row_group_rows=int(det["export_row_group_rows"]),
                    thresholds=tuple(float(t) for t in check["threshold_sweep"]),
                    weak_validation_f1=float(check["flags"]["weak_validation_f1"]),
                    operating_point_gain=float(check["flags"]["operating_point_gain"]),
                    loss_rel=float(check["tolerances"]["loss_rel"]), adamw_abs=float(check["tolerances"]["adamw_abs"]),
                    precision_frames=int(check["precision_frames"]),
                    dose_range=(float(cfg["views"]["dose_range"][0]), float(cfg["views"]["dose_range"][1])))


def _status(ok: bool, device: torch.device) -> str:
    """PASS/FAIL on CUDA; PENDING on any other device (the stage requires the GPU run)."""
    if device.type != "cuda":
        return "PENDING"
    return "PASS" if ok else "FAIL"


def _check(rows: list[dict[str, Any]], name: str, expected: Any, observed: Any, passed: bool) -> None:
    rows.append({"check": name, "expected": str(expected), "observed": str(observed), "passed": bool(passed)})


def safe_id(frame_id: str) -> str:
    """Filesystem-safe frame ID for figure names.

    .. code-block:: python

        safe_id("f248f1b7-.../a2/d080")   # 'f248f1b7-..._a2_d080'
    """
    return frame_id.replace("/", "_")


def export_dir(stage_dir: Path, split: str) -> Path:
    """The partition of one split's baseline evaluation exports.

    .. code-block:: python

        export_dir(STAGE_DIR, "validation")
    """
    return stage_dir / "exports" / f"run={RUN}" / f"split={split}" / f"arm={ARM}" / f"milestone={MILESTONE}" / \
        f"regime={REGIME}"


# ---------------------------------------------------------------------------------------------------------------------
# Inputs: verified probe frames, their A7 records and the train-only weight (train and validation only)
# ---------------------------------------------------------------------------------------------------------------------


@dataclass
class Inputs:
    """Probe frames (sorted by split, then frame ID), their labels and targets, the weight and the panel frames.

    .. code-block:: python

        inputs = load_inputs(cfg, s)
        inputs.frames.groupby("split").size()   # train 1575, validation 525
    """

    frames: pd.DataFrame
    labels: dict[str, Labels]
    weight: dict[str, Any]
    edges: np.ndarray
    panels: pd.DataFrame
    identities: dict[str, Any]
    targets: dict[str, tuple[np.ndarray, np.ndarray]] = field(default_factory=dict)

    def split(self, name: str) -> pd.DataFrame:
        """The frames of one split, in canonical (sorted frame ID) order.

        .. code-block:: python

            train = inputs.split("train")
        """
        return self.frames[self.frames["split"] == name].reset_index(drop=True)


def label_key(row: Mapping[str, Any]) -> LabelKey:
    """The A7 record key of a probe frame row (target digest, depth, effective α, energy).

    .. code-block:: python

        key = label_key(frames.iloc[0])
    """
    return LabelKey(str(row["targets_sha256"]), int(row["depth_index"]), int(row["depth_A"]),
                    float(row["alpha_eff_mrad"]), float(row["energy_kev"]))


def _pinned(path: Path, expected: str) -> str:
    digest = sha256_file(path)
    if digest != expected:
        raise ValueError(f"{path}: SHA-256 {digest} differs from the verified {expected}")
    return digest


def load_inputs(cfg: Mapping[str, Any], s: Settings, log: Any = print) -> Inputs:
    """Read the verified probe frames and A7 records (read-only), re-derive the train-only weight and the I_G bins.

    Raises
    ------
    ValueError
        If a pinned file differs, a frame is not train/validation, the frames differ from the frozen Stage 1 counts,
        a record is missing or differs from its verified digest, or the re-derived weight differs from the saved one.

    .. code-block:: python

        inputs = load_inputs(cfg, s)
    """
    det, probe_dir, frozen = cfg["detector"], Path(cfg["labels"]["probe"]["dir"]), Path(cfg["stage1"]["frozen"])
    identities = {"probe_frames_sha256": _pinned(probe_dir / "frames.parquet", det["probe_frames_sha256"]),
                  "target_weight_sha256": _pinned(probe_dir / "target_weight.json", det["target_weight_sha256"]),
                  "panels_sha256": _pinned(frozen / "panels.csv", det["panels_sha256"]),
                  "plan_sha256": _pinned(frozen / "plan.json", det["plan_sha256"]),
                  "frames_sha256": _pinned(frozen / "frames.csv", cfg["stage1"]["frames_sha256"])}
    frames = pd.read_parquet(probe_dir / "frames.parquet")
    if not frames["split"].isin(SPLITS).all() or not frames["frame_id"].is_unique:
        raise ValueError(f"probe frames must be distinct {SPLITS} frames; found {sorted(set(frames['split']))}")
    # Only the frame IDs and split names of the frozen Stage 1 table are read here.
    planned = pd.read_csv(frozen / "frames.csv", usecols=["frame_id", "split"])
    for split in SPLITS:
        if set(frames.loc[frames["split"] == split, "frame_id"]) != set(planned.loc[planned["split"] == split,
                                                                                    "frame_id"]):
            raise ValueError(f"{split}: probe frames differ from the frozen Stage 1 {split} frames")
    order = {name: i for i, name in enumerate(SPLITS)}
    frames = frames.sort_values(["split", "frame_id"], key=lambda c: c.map(order) if c.name == "split" else c)
    frames = frames.reset_index(drop=True)
    weight = json.loads((probe_dir / "target_weight.json").read_text())

    started = time.perf_counter()
    labels: dict[str, Labels] = {}
    with LabelCache.open(cache_path(cfg["labels"]["a7_cache_dir"]), read_only=True) as cache:
        summary = cache.summary()
        if summary["identity_key"] != weight["a7_identity_key"]:
            raise ValueError(f"A7 cache identity {summary['identity_key']} differs from the weight's")
        for row in frames.itertuples(index=False):
            record = cache.get(label_key(row._asdict()))
            if record is None or record.digest() != row.label_sha256 or record.plane_sha256 != row.plane_sha256:
                raise ValueError(f"{row.frame_id}: A7 record missing or different from the verified Stage 3 labels")
            labels[row.frame_id] = record
        # The weight is re-derived from these very records (training frames only) and must equal the saved one.
        views = frames[frames["split"] == "train"].assign(semiangle_effective_mrad=lambda t: t["alpha_eff_mrad"])
        derived = measure_training_mass(views, cache, s.target)
    for key in ("frames", "training_ids_sha256", "training_labels_sha256", "eligible_pixels", "positive_mass",
                "negative_mass", "pos_weight", "a7_identity_key"):
        if derived[key] != weight[key]:
            raise ValueError(f"target weight {key}: re-derived {derived[key]!r} differs from the saved {weight[key]!r}")
    check_weight(weight, frames.loc[frames["split"] == "train", "frame_id"])

    train_ig = np.concatenate([labels[f].peaks["I_G"].to_numpy(np.float64)
                               for f in frames.loc[frames["split"] == "train", "frame_id"]])
    edges = np.quantile(train_ig, s.intensity_quantiles)
    panels = pd.read_csv(frozen / "panels.csv", keep_default_na=False)
    panels = panels[panels["split"].isin(SPLITS) & panels["populated"].astype(str).eq("True")].reset_index(drop=True)
    if not set(panels["frame_id"]) <= set(frames["frame_id"]):
        raise ValueError("a Stage 1 panel frame is not a probe frame")
    identities |= {"a7_cache": summary, "a7_cache_file_sha256": sha256_file(summary["path"]),
                   "clean_manifest_sha256": weight["manifest_sha256"], "split_sha256": weight["split_sha256"],
                   "label_read_seconds": time.perf_counter() - started}
    log(f"inputs: {frames.groupby('split').size().to_dict()} frames, {len(train_ig):,} training centers, I_G edges "
        f"{np.round(edges, 3).tolist()}, pos_weight {weight['pos_weight']!r}; panels {len(panels)}")
    return Inputs(frames, labels, weight, edges, panels, identities)


def build_targets(inputs: Inputs, s: Settings) -> None:
    """Gaussian targets and eligibility masks of every probe frame (``inputs.targets``), checked against Stage 3.

    Raises
    ------
    ValueError
        If a frame's eligible pixel count differs from the verified probe frame table.

    .. code-block:: python

        build_targets(inputs, s)
    """
    for row in inputs.frames.itertuples(index=False):
        target, eligible = supervision(inputs.labels[row.frame_id], s.target)
        if int(eligible.sum()) != int(row.eligible_pixels):
            raise ValueError(f"{row.frame_id}: {int(eligible.sum())} eligible pixels, Stage 3 has {row.eligible_pixels}")
        inputs.targets[row.frame_id] = (target, eligible)


def target_tensors(inputs: Inputs, frames: pd.DataFrame, device: torch.device) -> tuple[Tensor, Tensor]:
    """Stacked targets ``[N, 1, 256, 256]`` (float32) and eligibility masks (bool) of ``frames``, on ``device``.

    .. code-block:: python

        y, m = target_tensors(inputs, inputs.split("train"), device)
    """
    pairs = [inputs.targets[f] for f in frames["frame_id"]]
    return (torch.from_numpy(np.stack([p[0] for p in pairs])[:, None]).to(device),
            torch.from_numpy(np.stack([p[1] for p in pairs])[:, None]).to(device))


# ---------------------------------------------------------------------------------------------------------------------
# Clean inputs, frozen features and the probe protocol
# ---------------------------------------------------------------------------------------------------------------------


def clean_planes(frames: pd.DataFrame, stacks: StackCache) -> list[np.ndarray]:
    """The clean linear ``dataMeas`` planes of probe frames, from file bytes verified against the manifest.

    .. code-block:: python

        planes = clean_planes(frames.iloc[:64], StackCache(int(1e9)))
    """
    return [stacks.plane(row)[0] for row in frames.to_dict("records")]


def extract(encoder: nn.Module, frames: pd.DataFrame, s: Settings, device: torch.device, stacks: StackCache
            ) -> tuple[Tensor, dict[str, Any]]:
    """Frozen features of ``frames`` in their order, in batches of the extraction batch, under the feature scope.

    Returns
    -------
    tuple[Tensor, dict[str, Any]]
        Features ``[N, 384, 16, 16]`` FP32 on ``device`` and timings (input read/preprocess and forward seconds).

    .. code-block:: python

        features, timing = extract(original, inputs.split("train"), s, device, stacks)
    """
    out = torch.empty((len(frames), CHANNELS, 256 // PATCH, 256 // PATCH), dtype=torch.float32, device=device)
    read_s = forward_s = 0.0
    precision = feature_precision(device.type, s.feature_precision)
    for start in range(0, len(frames), s.extraction_batch):
        started = time.perf_counter()
        planes = clean_planes(frames.iloc[start:start + s.extraction_batch], stacks)
        x = preprocess(torch.from_numpy(np.stack(planes))).to(device)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        read_s += time.perf_counter() - started
        started = time.perf_counter()
        with feature_scope(device.type, precision):
            out[start:start + len(x)] = patch_features(encoder, x)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        forward_s += time.perf_counter() - started
    return out, {"frames": len(frames), "batches": math.ceil(len(frames) / s.extraction_batch),
                 "input_seconds": read_s, "forward_seconds": forward_s}


def extraction_spec(s: Settings, device: torch.device) -> dict[str, Any]:
    """Backend, batch layout, precision and the flags actually in force inside the feature scope.

    .. code-block:: python

        spec = extraction_spec(s, device)   # matmul/conv 'tf32', autocast False on CUDA
    """
    precision = feature_precision(device.type, s.feature_precision)
    with feature_scope(device.type, precision):
        flags = precision_flags(device.type)
    spec = {"backend": device.type, "batch": s.extraction_batch, "precision": precision,
            "layout": "frames sorted by frame ID per split, consecutive batches", "dtype": "float32",
            **{k: v for k, v in flags.items() if k != "backend"}, "torch": torch.__version__}
    if device.type == "cuda":
        spec["device_name"] = torch.cuda.get_device_name(device)
    return spec


def head_spec(device: torch.device) -> dict[str, Any]:
    """The head's precision and the flags in force inside the head scope.

    .. code-block:: python

        head_spec(device)["matmul_fp32_precision"]   # 'ieee'
    """
    with head_scope(device.type):
        flags = precision_flags(device.type)
    return {"precision": "fp32 (IEEE)", **{k: v for k, v in flags.items() if k != "backend"}}


def make_protocol(cfg: Mapping[str, Any], s: Settings, inputs: Inputs, canonical: Detector,
                  device: torch.device) -> dict[str, Any]:
    """The probe protocol of this run (written before any validation score).

    .. code-block:: python

        protocol = make_protocol(cfg, s, inputs, canonical, device)
    """
    preprocessing = {"transform": "log window once on the clean linear dataMeas, 3 channels, ImageNet normalization",
                     "offset": OFFSET, "ceiling": CEILING, "mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD)}
    inputs_id = {k: inputs.identities[k] for k in ("probe_frames_sha256", "target_weight_sha256", "panels_sha256",
                                                    "plan_sha256", "frames_sha256", "clean_manifest_sha256",
                                                    "split_sha256")}
    return probe_protocol(backbone=cfg["backbone"], probe=cfg["budget"]["probe"], optimizer=s.optimizer,
                          probe_seed=s.probe_seed, order_seed=s.order_seed, canonical=canonical,
                          train_ids=inputs.split("train")["frame_id"], weight=inputs.weight, target=asdict(s.target),
                          preprocessing=preprocessing, scoring=s.decode.protocol(), intensity_edges=inputs.edges,
                          extraction=extraction_spec(s, device), head=head_spec(device), inputs=inputs_id)


def write_protocol(protocol: Mapping[str, Any], stage_dir: Path) -> str:
    """Write ``probe_protocol.json`` with its SHA-256 and the time it was fixed; return the SHA-256.

    .. code-block:: python

        protocol_sha256 = write_protocol(protocol, STAGE_DIR)
    """
    digest = fingerprint(protocol)
    record = {"protocol_sha256": digest, "fixed_utc": datetime.now(UTC).isoformat(timespec="seconds"),
              "protocol": protocol}
    replace_atomically(stage_dir / "probe_protocol.json", json.dumps(record, indent=2, allow_nan=False) + "\n")
    return digest


def save_head(head: nn.Module, path: Path, protocol_sha256: str) -> str:
    """Save a head's state dict with its digest and protocol; return the state SHA-256.

    .. code-block:: python

        save_head(canonical, STAGE_DIR / "heads" / "canonical_head.pt", protocol_sha256)
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = tensor_sha256(head)
    buffer = io.BytesIO()
    torch.save({"state_dict": {k: v.detach().cpu() for k, v in head.state_dict().items()}, "state_sha256": digest,
                "protocol_sha256": protocol_sha256}, buffer)
    path.with_suffix(".tmp").write_bytes(buffer.getvalue())
    path.with_suffix(".tmp").replace(path)
    return digest


# ---------------------------------------------------------------------------------------------------------------------
# S6-01: parameters, placement, isolated head updates and the masked loss
# ---------------------------------------------------------------------------------------------------------------------


def placement_fixture() -> dict[str, Any]:
    """Patch (2, 7), channel 59 -> detector (row 35, col 123), and the full pixel-shuffle map against the formula.

    .. code-block:: python

        placement_fixture()["pixel"]   # (35, 123)
    """
    head = Detector().requires_grad_(False)
    with torch.no_grad():
        head.conv.weight.zero_()
        head.conv.bias.zero_()
        head.conv.weight[59, 0] = 1.0
        features = torch.zeros(1, CHANNELS, 16, 16)
        features[0, 0, 2, 7] = 1.0
        logits, _ = head(features)
        nonzero = torch.nonzero(logits[0, 0]).tolist()
        # Every (channel, patch) pair: channel 16 i + j of patch (h, w) is pixel (16 h + i, 16 w + j).
        grid = torch.randn(1, PATCH**2, 16, 16, generator=torch.Generator().manual_seed(0))
        explicit = grid.reshape(PATCH, PATCH, 16, 16).permute(2, 0, 3, 1).reshape(256, 256)
        mapping_equal = torch.equal(F.pixel_shuffle(grid, PATCH)[0, 0], explicit)
    return {"pixel": tuple(nonzero[0]) if len(nonzero) == 1 else nonzero, "nonzero_pixels": len(nonzero),
            "mapping_equal": mapping_equal}


def explicit_bce(logits: Tensor, target: Tensor, eligible: Tensor, pos_weight: float) -> float:
    """Float64 ``mean over eligible pixels of w y softplus(-x) + (1 - y) softplus(x)``.

    .. code-block:: python

        reference = explicit_bce(logits, target, eligible, 25.785)
    """
    x, y = logits.detach().double().cpu()[eligible.cpu()], target.double().cpu()[eligible.cpu()]
    loss = pos_weight * y * F.softplus(-x) + (1 - y) * F.softplus(x)
    return float(loss.mean())


def detector_checks(canonical: Detector, encoder: nn.Module, features: Tensor, target: Tensor, eligible: Tensor,
                    pos_weight: float, s: Settings) -> tuple[pd.DataFrame, str]:
    """S6-01 on one real training batch (the first fit batch): one row per sub-check.

    Returns
    -------
    tuple[pd.DataFrame, str]
        The sub-check table and the state digest of head A after its single update (equal to update 0 of the fit).

    .. code-block:: python

        table, after_one = detector_checks(canonical, original, f[index], y[index], m[index], pos_weight, s)
    """
    device = features.device
    rows: list[dict[str, Any]] = []
    head = Detector()
    trainable = {n: tuple(p.shape) for n, p in head.named_parameters() if p.requires_grad}
    _check(rows, "trainable parameters", f"conv.weight (256, 384, 1, 1) + conv.bias (256,) = {HEAD_PARAMETERS:,}",
           f"{trainable} = {sum(p.numel() for p in head.parameters()):,}",
           trainable == {"conv.weight": (256, 384, 1, 1), "conv.bias": (256,)}
           and sum(p.numel() for p in head.parameters()) == HEAD_PARAMETERS == 98_560)
    frozen = sum(p.requires_grad for p in encoder.parameters())
    _check(rows, "backbone frozen", "0 trainable encoder tensors, eval mode", f"{frozen}, eval {not encoder.training}",
           frozen == 0 and not encoder.training)
    fixture = placement_fixture()
    _check(rows, "placement fixture", "patch (2, 7) channel 59 -> only pixel (35, 123)",
           f"{fixture['pixel']} ({fixture['nonzero_pixels']} nonzero)",
           fixture["pixel"] == (35, 123) and fixture["nonzero_pixels"] == 1)
    _check(rows, "pixel-shuffle map", "channel 16i+j of patch (h, w) = pixel (16h+i, 16w+j) for all 65,536 pairs",
           fixture["mapping_equal"], fixture["mapping_equal"])

    canonical_sha = tensor_sha256(canonical)
    encoder_sha = tensor_sha256(encoder)
    fit_a, fit_b = FreshFit(canonical, s.optimizer, device), FreshFit(canonical, s.optimizer, device)
    same = tensor_sha256(fit_a.head) == tensor_sha256(fit_b.head) == canonical_sha
    shared = {p.data_ptr() for p in fit_a.head.parameters()} & {p.data_ptr() for p in fit_b.head.parameters()}
    _check(rows, "identical initialization", "two fresh heads bit-identical to the canonical head, no shared storage",
           f"equal {same}, shared tensors {len(shared)}", same and not shared)

    before = {n: p.detach().clone() for n, p in fit_a.head.named_parameters()}
    with head_scope(device.type), torch.no_grad():
        logits, _ = fit_a.head(features)
    production = masked_bce_sum(logits, target, eligible, pos_weight)
    explicit = explicit_bce(logits, target, eligible, pos_weight)
    rel = abs(float(production[0]) / production[1] - explicit) / explicit
    _check(rows, "masked loss", f"sum/eligible = float64 explicit within {s.loss_rel:g} relative",
           f"{float(production[0]) / production[1]:.9g} vs {explicit:.9g} (rel {rel:.2e}, {production[1]:,} px)",
           rel <= s.loss_rel)
    # Ignored pixels never enter the loss or its gradient, whatever their logits.
    poisoned = logits.detach().clone().requires_grad_(True)
    with torch.no_grad():
        poisoned[~eligible] = float("nan")
    loss_poisoned, _ = masked_bce_sum(poisoned, target, eligible, pos_weight)
    loss_poisoned.backward()
    grad_ineligible = float(poisoned.grad[~eligible].abs().max())
    _check(rows, "ignored pixels", "NaN logits at ineligible pixels: same loss, zero gradient there",
           f"loss equal {torch.equal(loss_poisoned.detach(), production[0].detach())}, max |grad| {grad_ineligible}",
           torch.equal(loss_poisoned.detach(), production[0].detach()) and grad_ineligible == 0.0)
    empty_target = target.clone()
    empty_target[0] = 0
    empty_loss = masked_bce_sum(logits[:1], empty_target[:1], eligible[:1], pos_weight)
    empty_rel = abs(float(empty_loss[0]) / empty_loss[1] - explicit_bce(logits[:1], empty_target[:1], eligible[:1],
                                                                          pos_weight))
    _check(rows, "empty reference list", "a frame with no accepted centers: finite negatives-only loss = explicit",
           f"{float(empty_loss[0]) / empty_loss[1]:.6g} (|diff| {empty_rel:.2e})",
           math.isfinite(float(empty_loss[0])) and empty_rel <= s.loss_rel)
    refusals = []
    for name, action in (("all-masked batch", lambda: masked_bce_sum(logits, target, torch.zeros_like(eligible),
                                                                       pos_weight)),
                         ("zero positive mass", lambda: check_weight({"training_ids_sha256": fingerprint(["a"]),
                                                                       "frames": 1, "positive_mass": 0.0,
                                                                       "negative_mass": 10.0, "eligible_pixels": 10,
                                                                       "pos_weight": math.inf}, ["a"]))):
        try:
            action()
            refusals.append(f"{name}: accepted")
        except ValueError as error:
            refusals.append(f"{name}: refused ({error})")
    _check(rows, "explicit refusals", "all-masked batch and zero total positive mass raise ValueError",
           "; ".join(refusals), all("refused" in r for r in refusals))

    record = fit_a.step(features, target, eligible, pos_weight)
    grads = {n: p.grad.detach().double().cpu() for n, p in fit_a.head.named_parameters()}
    after = {n: p.detach().clone() for n, p in fit_a.head.named_parameters()}
    changed = sum(int((after[n] != before[n]).sum()) for n in before)
    optimizer_ids = {id(p) for g in fit_a.optimizer.param_groups for p in g["params"]}
    _check(rows, "head-only update",
           "head A changes; head B, the canonical head and the encoder stay bit-identical; no encoder gradient; "
           "AdamW holds exactly head A's two tensors",
           f"A changed {changed:,}/{HEAD_PARAMETERS:,} values; B unchanged {tensor_sha256(fit_b.head) == canonical_sha}; "
           f"canonical unchanged {tensor_sha256(canonical) == canonical_sha}; encoder unchanged "
           f"{tensor_sha256(encoder) == encoder_sha}; encoder grads "
           f"{sum(p.grad is not None for p in encoder.parameters())}; optimizer tensors {len(optimizer_ids)}",
           changed > 0 and tensor_sha256(fit_b.head) == canonical_sha and tensor_sha256(canonical) == canonical_sha
           and tensor_sha256(encoder) == encoder_sha and all(p.grad is None for p in encoder.parameters())
           and optimizer_ids == {id(p) for p in fit_a.head.parameters()})
    # AdamW's first step from zero moments: delta = -lr g / (|g| + eps) (weight decay 0).
    lr, eps = float(s.optimizer["lr"]), float(s.optimizer["eps"])
    deviation = max(float(((after[n].double().cpu() - before[n].double().cpu())
                           - (-lr * grads[n] / (grads[n].abs() + eps))).abs().max()) for n in before)
    _check(rows, "AdamW first step", f"|delta + lr g/(|g| + eps)| <= {s.adamw_abs:g} (lr {lr:g}, eps {eps:g}, "
           "weight decay 0)", f"max deviation {deviation:.3e}; loss {record['loss']:.6g}, grad norm "
           f"{record['grad_norm']:.4g}", deviation <= s.adamw_abs)
    fit_b.step(features, target, eligible, pos_weight)
    b_dev = max(float((pa - pb).abs().max()) for pa, pb in zip(fit_a.head.parameters(), fit_b.head.parameters(),
                                                                 strict=True))
    _check(rows, "independent fits agree", "head B, stepped alone on the same batch, equals head A (bitwise expected)",
           f"max |A - B| {b_dev:.3e}, bitwise {tensor_sha256(fit_a.head) == tensor_sha256(fit_b.head)}",
           b_dev <= s.adamw_abs)
    return pd.DataFrame(rows), tensor_sha256(fit_a.head)


# ---------------------------------------------------------------------------------------------------------------------
# S6-02: decoding, matching and ranked-AP fixtures after a Parquet round trip
# ---------------------------------------------------------------------------------------------------------------------

# Matching fixtures: (frame, references (row, col), candidates (row, col, score) in priority order).
MATCH_FIXTURES = (
    ("primary_fixture", [(10, 10), (10, 20)], [(10, 11, 0.9), (11, 10, 0.8), (40, 40, 0.7)]),
    ("ap_fixture", [(50, 50)], [(100, 100, 0.9), (50, 51, 0.4)]),
    ("score_tie", [(30, 30)], [(30, 31, 0.6), (80, 80, 0.6)]),
    ("distance_tie", [(20, 21), (20, 19)], [(20, 20, 0.7)]),
    ("cardinality", [(60, 60), (60, 62.5)], [(60, 61, 0.9), (60, 59, 0.8)]),
    ("references_only", [(70, 70), (70, 90)], []),
    ("predictions_only", [], [(90, 90, 0.8), (90, 120, 0.3)]),
    ("empty", [], []),
)
# Hand-computed pooled values over all eight frames (see STAGE_STATUS.md, Stage 6 design).
POOLED_AP = 0.2 * 2 / 3 + 0.1 * 3 / 8 + 0.1 * 4 / 10 + 0.1 * 5 / 11


def _fixture_references(points: Sequence[tuple[float, float]]) -> pd.DataFrame:
    rc = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    return pd.DataFrame({"row": rc[:, 0], "col": rc[:, 1], "z": np.full(len(rc), 10.0),
                         "I_G": np.full(len(rc), 50.0), "intensity_bin": np.full(len(rc), 2, np.int8)})


def decoder_heatmaps() -> dict[str, tuple[np.ndarray, list[tuple[int, int, float]]]]:
    """Synthetic float32 heatmaps (background 0.1) and the candidates each must decode to (geometry at 2 mrad).

    .. code-block:: python

        heatmap, expected = decoder_heatmaps()["plateau"]
    """
    below = float(np.nextafter(np.float32(0.5), np.float32(0)))
    cases = {
        "plateau": ({(100, 40): 0.8, (100, 41): 0.8, (101, 40): 0.8}, [(100, 40, 0.8)]),
        "nms_radius": ({(60, 200): 0.9, (60, 203): 0.7, (150, 200): 0.9, (152, 202): 0.7},
                       [(60, 200, 0.9), (150, 200, 0.9), (60, 203, 0.7)]),
        "inclusive_threshold": ({(40, 60): 0.5, (40, 100): below}, [(40, 60, 0.5), (40, 100, below)]),
        "equal_scores": ({(80, 80): 0.6, (30, 31): 0.6, (30, 200): 0.6}, [(30, 31, 0.6), (30, 200, 0.6),
                                                                         (80, 80, 0.6)]),
        "geometry_first": ({(128, 134): 0.99, (128, 135): 0.6, (1, 100): 0.95, (3, 100): 0.55},
                           [(128, 135, 0.6), (3, 100, 0.55)]),
    }
    out = {}
    for name, (peaks, expected) in cases.items():
        heatmap = np.full(a7.SHAPE, 0.1, dtype=np.float32)
        for (r, c), v in peaks.items():
            heatmap[r, c] = v
        out[name] = (heatmap, [(r, c, float(np.float32(v))) for r, c, v in expected])
    return out


def fixture_checks(s: Settings, directory: Path) -> pd.DataFrame:
    """S6-02: write the fixture frames through the production export, read them back and recompute every quantity.

    .. code-block:: python

        table = fixture_checks(s, STAGE_DIR / "fixtures")
    """
    rows: list[dict[str, Any]] = []
    scores = [score_frame(name, np.asarray(c, np.float64).reshape(-1, 3), _fixture_references(r), s.decode)
              for name, r, c in MATCH_FIXTURES]
    frames = pd.DataFrame({"frame_id": [name for name, _, _ in MATCH_FIXTURES], "split": "fixture"})
    write_exports(export_tables(frames, scores), directory / "matching", s.row_group_rows)
    tables = read_exports(directory / "matching")
    by_frame = tables["frames"].set_index("frame_id")

    def metric(subset: Sequence[str] | None = None) -> dict[str, Any]:
        return metrics_from_tables(tables, subset)

    first = metric(["primary_fixture"])
    _check(rows, "primary fixture", "refs (10,10),(10,20); preds (10,11),(11,10),(40,40): TP 1, FP 2, FN 1, F1 0.4",
           f"TP {first['tp']}, FP {first['fp']}, FN {first['fn']}, F1 {first['f1']}",
           (first["tp"], first["fp"], first["fn"], first["f1"]) == (1, 2, 1, 0.4))
    ap = metric(["ap_fixture"])
    cands = tables["candidates"]
    below = cands[(cands["frame_id"] == "ap_fixture") & ~cands["primary"]]
    _check(rows, "ranked-AP fixture", "one ref, isolated FP 0.9, matching pred 0.4: AP 0.5; F1@0.5 0 (TP 0, FP 1, FN "
           "1); the 0.4 candidate exported", f"AP {ap['ap']}, TP {ap['tp']}, FP {ap['fp']}, FN {ap['fn']}, F1 "
           f"{ap['f1']}, exported below 0.5: {below[['row', 'col', 'score']].values.tolist()}",
           ap["ap"] == 0.5 and (ap["tp"], ap["fp"], ap["fn"], ap["f1"]) == (0, 1, 1, 0.0)
           and below[["row", "col"]].values.tolist() == [[50, 51]] and np.float32(0.4) == below["score"].iloc[0])
    tie = metric(["score_tie"])
    tie_ranks = cands[cands["frame_id"] == "score_tie"][["rank", "row", "col"]].values.tolist()
    _check(rows, "equal scores", "TP and FP at one score 0.6 form one PR level: AP 0.5; rank 0 = (30,31) (row, col)",
           f"AP {tie['ap']}, ranks {tie_ranks}", tie["ap"] == 0.5 and tie_ranks == [[0, 30, 31], [1, 80, 80]])
    events = tables["ap_events"].set_index("frame_id")
    dist_tie = int(events.loc["distance_tie", "ref_index"])
    _check(rows, "equal distances", "pred (20,20) at distance 1 from refs 0 (20,21) and 1 (20,19): ranked match ref 0",
           f"ref_index {dist_tie}", dist_tie == 0)
    card = metric(["cardinality"])
    matches = tables["matches"]
    card_d = sorted(matches.loc[matches["frame_id"] == "cardinality", "distance"].tolist())
    _check(rows, "maximum cardinality", "refs (60,60),(60,62.5); preds (60,61) 0.9, (60,59) 0.8: primary TP 2 "
           "(distances 1, 1.5); greedy ranked TP 1", f"primary TP {card['tp']} (distances {card_d}); ranked TP "
           f"{card['ranked_tp']}", card["tp"] == 2 and card["ranked_tp"] == 1 and card_d == [1.0, 1.5])
    refs_only, preds_only, empty = metric(["references_only"]), metric(["predictions_only"]), metric(["empty"])
    _check(rows, "empty frames", "refs without preds: FN 2, AP 0, recall 0, precision undefined; preds without refs: "
           "FP 1 at 0.5 + 1 below, AP undefined; neither: in the frame index with zero counts, all ratios undefined",
           f"refs only FN {refs_only['fn']} AP {refs_only['ap']} recall {refs_only['recall']} undefined "
           f"{sorted(refs_only['undefined'])}; preds only FP {preds_only['fp']} candidates {preds_only['candidates']} "
           f"undefined {sorted(preds_only['undefined'])}; empty rows {int('empty' in by_frame.index)} undefined "
           f"{sorted(empty['undefined'])}",
           refs_only["fn"] == 2 and refs_only["ap"] == 0.0 and refs_only["recall"] == 0.0
           and "precision" in refs_only["undefined"] and preds_only["fp"] == 1 and preds_only["candidates"] == 2
           and preds_only["ap"] is None and "empty" in by_frame.index
           and int(by_frame.loc["empty", ["n_candidates", "n_references", "tp", "fp", "fn"]].sum()) == 0
           and {"precision", "recall", "f1", "ap"} <= set(empty["undefined"]))
    pooled = metric()
    _check(rows, "pooled", f"8 frames: TP 5, FP 5, FN 5, F1 0.5, AP {POOLED_AP:.12f}, median error 1.0, 10 references",
           f"TP {pooled['tp']}, FP {pooled['fp']}, FN {pooled['fn']}, F1 {pooled['f1']}, AP {pooled['ap']:.12f}, "
           f"median {pooled['median_error_px']}, references {pooled['references']}",
           (pooled["tp"], pooled["fp"], pooled["fn"], pooled["f1"], pooled["median_error_px"], pooled["references"])
           == (5, 5, 5, 0.5, 1.0, 10) and abs(pooled["ap"] - POOLED_AP) <= 1e-12)
    counts_ok = all(int(by_frame.loc[sc.frame_id, k]) == v for sc in scores for k, v in sc.counts().items())
    _check(rows, "frame index", "per-frame counts in frames.parquet = in-memory counts (8 frames)",
           f"equal {counts_ok}", counts_ok)

    decoded, decoder_scores = {}, []
    geometry = geometric_mask(2.0)
    for name, (heatmap, _) in decoder_heatmaps().items():
        found = candidates(heatmap, geometry, s.decode)
        decoder_scores.append(score_frame(name, found, _fixture_references([]), s.decode))
    frames = pd.DataFrame({"frame_id": [sc.frame_id for sc in decoder_scores], "split": "fixture"})
    write_exports(export_tables(frames, decoder_scores), directory / "decoder", s.row_group_rows)
    back = read_exports(directory / "decoder")["candidates"]
    for name, (_, expected) in decoder_heatmaps().items():
        got = back[back["frame_id"] == name]
        decoded[name] = [(int(r), int(c), float(v)) for r, c, v in got[["row", "col", "score"]].values.tolist()]
        primary = got["primary"].tolist() == [v >= s.decode.score_threshold for _, _, v in expected]
        _check(rows, f"decoder {name}", expected, f"{decoded[name]}; primary flags ok {primary}",
               decoded[name] == expected and primary)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# S6-03: extraction precision, the fit, scoring and exports
# ---------------------------------------------------------------------------------------------------------------------


def precision_check(encoder: nn.Module, frames: pd.DataFrame, s: Settings, device: torch.device,
                    stacks: StackCache) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Extraction precision on the first training frames: flags in force and restored, FP32 dtypes, CLS/storage
    excluded, and the size of the TF32 rounding next to a Poisson count at the p50 dose (informational).

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        Sub-checks, and per-frame relative Frobenius changes (TF32 vs IEEE, one count vs clean).

    .. code-block:: python

        checks, changes = precision_check(original, inputs.split("train"), s, device, stacks)
    """
    rows: list[dict[str, Any]] = []
    subset = frames.iloc[:s.precision_frames]
    planes = clean_planes(subset, stacks)
    x = preprocess(torch.from_numpy(np.stack(planes))).to(device)
    precision = feature_precision(device.type, s.feature_precision)
    outside = precision_flags(device.type)
    with feature_scope(device.type, precision):
        inside = precision_flags(device.type)
        grid = patch_features(encoder, x)
        tokens = encoder.forward_features(x)["x_norm_patchtokens"]
    restored = precision_flags(device.type) == outside
    expected_flag = "tf32" if precision == "tf32" else "ieee"
    _check(rows, "flags in the feature scope", f"matmul and conv {expected_flag}, autocast off; restored on exit",
           f"{inside}; restored {restored}", inside["matmul_fp32_precision"] == inside["conv_fp32_precision"]
           == expected_flag and not inside["autocast"] and restored)
    dtypes = {str(t.dtype) for t in (x, grid, *encoder.parameters())}
    _check(rows, "FP32 tensors", "inputs, encoder weights and features float32", sorted(dtypes),
           dtypes == {"torch.float32"})
    reshaped = tokens.reshape(len(x), 16, 16, CHANNELS).permute(0, 3, 1, 2)
    token_dev = float((grid - reshaped).abs().max() / reshaped.abs().max())
    _check(rows, "patch tokens only", "grid [B, 384, 16, 16] = forward_features x_norm_patchtokens (CLS and 4 storage "
           "tokens excluded, final norm applied), max |diff| <= 1e-5 of max |token|",
           f"shape {tuple(grid.shape)}, max |diff| / max |token| {token_dev:.3g}",
           tuple(grid.shape) == (len(x), CHANNELS, 16, 16) and token_dev <= 1e-5)
    with feature_scope(device.type, "fp32"):
        ieee = patch_features(encoder, x)
        dose = dose_quantile(*s.dose_range, 0.5)
        noisy_planes = [count_frame(p, float(r["probe_sum"]), dose,
                                    stream_rng("evaluation", s.probe_seed, 0, "stage06-precision", r["frame_id"]))
                        for p, r in zip(planes, subset.to_dict("records"), strict=True)]
        noisy = patch_features(encoder, preprocess(torch.from_numpy(np.stack(noisy_planes))).to(device))

    def rel(a: Tensor, b: Tensor) -> np.ndarray:
        return (torch.linalg.vector_norm((a - b).flatten(1), dim=1)
                / torch.linalg.vector_norm(b.flatten(1), dim=1)).double().cpu().numpy()

    changes = pd.DataFrame({"frame_id": subset["frame_id"].to_numpy(), "tf32_vs_ieee_rel": rel(grid, ieee),
                            "count_vs_clean_rel": rel(noisy, ieee), "dose": dose})
    return pd.DataFrame(rows), changes


@dataclass
class Evaluation:
    """One split's scored frames, tables, export sizes, metrics and timings.

    .. code-block:: python

        evaluation.metrics["f1"], evaluation.sizes
    """

    split: str
    scores: list[FrameScore]
    tables: dict[str, pd.DataFrame]
    sizes: pd.DataFrame
    metrics: dict[str, Any]
    readback: dict[str, Any]
    heatmaps: dict[str, np.ndarray]
    seconds: dict[str, float]


def reference_table(labels: Labels, edges: np.ndarray) -> pd.DataFrame:
    """A frame's accepted A7 centers in A7 order with their training-defined intensity bin.

    .. code-block:: python

        refs = reference_table(inputs.labels[frame_id], inputs.edges)
    """
    peaks = labels.peaks[["row", "col", "z", "I_G"]].reset_index(drop=True)
    return peaks.assign(intensity_bin=np.searchsorted(edges, peaks["I_G"].to_numpy(), side="right").astype(np.int8))


def evaluate(head: nn.Module, features: Tensor, frames: pd.DataFrame, inputs: Inputs, s: Settings, split: str,
             stage_dir: Path, keep: Sequence[str] = ()) -> Evaluation:
    """Score one split: heatmaps and eligible-pixel losses, decode, both matchers, export, read back, recompute.

    .. code-block:: python

        evaluation = evaluate(fit.head, features["validation"], inputs.split("validation"), inputs, s, "validation",
                              STAGE_DIR, keep=panel_ids)
    """
    targets, eligible = target_tensors(inputs, frames, features.device)
    scores, heatmaps = [], {}
    predict_s = score_s = 0.0
    started = time.perf_counter()
    for start, batch, sums, counts in predict(head, features, targets, eligible, inputs.weight["pos_weight"], s.batch):
        predict_s += time.perf_counter() - started
        started = time.perf_counter()
        for i, heatmap in enumerate(batch.numpy()):
            row = frames.iloc[start + i]
            found = candidates(heatmap, geometric_mask(float(row["alpha_eff_mrad"])), s.decode)
            scores.append(score_frame(row["frame_id"], found, reference_table(inputs.labels[row["frame_id"]],
                                                                              inputs.edges),
                                      s.decode, sums[i], counts[i]))
            if row["frame_id"] in keep:
                heatmaps[row["frame_id"]] = heatmap
        score_s += time.perf_counter() - started
        started = time.perf_counter()
    del targets, eligible
    tables = export_tables(frames[FRAME_COLUMNS], scores)
    directory = export_dir(stage_dir, split)
    started = time.perf_counter()
    sizes = write_exports(tables, directory, s.row_group_rows)
    write_s = time.perf_counter() - started
    metrics = metrics_from_tables(tables, n_bins=len(inputs.edges) + 1)
    readback = metrics_from_tables(read_exports(directory), n_bins=len(inputs.edges) + 1)
    return Evaluation(split, scores, tables, sizes.assign(split=split), metrics, readback, heatmaps,
                      {"frames": len(frames), "predict_seconds": predict_s, "score_seconds": score_s,
                       "write_seconds": write_s})


def strata_table(evaluation: Evaluation, n_bins: int) -> pd.DataFrame:
    """Pooled metrics of the split, and per nominal α and per depth band (recomputed from the tables).

    .. code-block:: python

        strata_table(evaluation, 4)
    """
    frames = evaluation.tables["frames"]
    groups = [("all", "all", list(frames["frame_id"]))]
    for column in ("nominal_alpha_mrad", "depth_band"):
        for value, g in frames.groupby(column, sort=True):
            groups.append((column, str(value), list(g["frame_id"])))
    rows = []
    for kind, value, ids in groups:
        m = metrics_from_tables(evaluation.tables, ids, n_bins=n_bins)
        rows.append({"split": evaluation.split, "arm": ARM, "milestone": MILESTONE, "stratum": kind, "value": value,
                     **{k: v for k, v in m.items() if k != "undefined"}, "undefined": json.dumps(m["undefined"])})
    return pd.DataFrame(rows)


def threshold_sweep(evaluation: Evaluation, s: Settings) -> pd.DataFrame:
    """Primary (maximum-cardinality) micro metrics at other score thresholds: the operating-point diagnostic.

    .. code-block:: python

        sweep = threshold_sweep(evaluation, s)
    """
    rows = []
    for threshold in sorted({*s.thresholds, s.decode.score_threshold}):
        tp = fp = fn = 0
        for sc in evaluation.scores:
            keep = sc.candidates[sc.candidates[:, 2] >= threshold]
            pi, _, _ = match_centers(keep[:, :2], sc.references[["row", "col"]].to_numpy(), s.decode.match_radius_px)
            tp, fp, fn = tp + len(pi), fp + len(keep) - len(pi), fn + len(sc.references) - len(pi)
        m = micro(tp, fp, fn)
        rows.append({"split": evaluation.split, "threshold": threshold, "tp": tp, "fp": fp, "fn": fn,
                     "precision": m["precision"], "recall": m["recall"], "f1": m["f1"]})
    return pd.DataFrame(rows)


def depth_bands(evaluation: Evaluation, s: Settings) -> pd.DataFrame:
    """Micro P/R/F1@0.5 per nominal α and depth, with 95% bands from whole leakage-family bootstrap resamples.

    .. code-block:: python

        curves = depth_bands(evaluation, s)
    """
    frames = evaluation.tables["frames"]
    families = sorted(frames["family_id"].unique())
    cells = sorted({(int(a), int(d)) for a, d in zip(frames["nominal_alpha_mrad"], frames["depth_A"], strict=True)})
    counts = np.zeros((len(families), len(cells), 3))
    fam_index = {f: i for i, f in enumerate(families)}
    cell_index = {c: i for i, c in enumerate(cells)}
    for row in frames.itertuples(index=False):
        counts[fam_index[row.family_id], cell_index[(int(row.nominal_alpha_mrad), int(row.depth_A))]] += \
            (row.tp, row.fp, row.fn)
    rng = stream_rng("evaluation", s.bootstrap_seed, 0, "stage06-bootstrap", evaluation.split)
    draws = rng.integers(0, len(families), size=(s.bootstrap_draws, len(families)))
    weights = np.stack([np.bincount(d, minlength=len(families)) for d in draws]).astype(np.float64)
    pooled = np.einsum("bg,gck->bck", weights, counts)

    def ratios(c: np.ndarray) -> dict[str, np.ndarray]:
        tp, fp, fn = c[..., 0], c[..., 1], c[..., 2]
        with np.errstate(invalid="ignore", divide="ignore"):
            return {"precision": tp / (tp + fp), "recall": tp / (tp + fn), "f1": 2 * tp / (2 * tp + fp + fn)}

    point, boot = ratios(counts.sum(0)), ratios(pooled)
    rows = []
    for (alpha, depth), i in cell_index.items():
        row = {"split": evaluation.split, "arm": ARM, "milestone": MILESTONE, "nominal_alpha_mrad": alpha,
               "depth_A": depth, "families": len(families), "draws": s.bootstrap_draws}
        for name in ("precision", "recall", "f1"):
            low, high = np.nanpercentile(boot[name][:, i], [2.5, 97.5])
            row |= {name: point[name][i], f"{name}_low": low, f"{name}_high": high}
        rows.append(row)
    return pd.DataFrame(rows)


def fit_checks(history: pd.DataFrame, protocol: Mapping[str, Any], plan: Mapping[str, Any], train_ids: Sequence[str],
               s: Settings) -> pd.DataFrame:
    """The realized head fit against the protocol and the frozen Stage 1 plan.

    .. code-block:: python

        fit_checks(history, protocol, plan, train_ids, s)
    """
    rows: list[dict[str, Any]] = []
    budget = protocol["budget"]
    sizes = history.groupby("epoch")["batch_size"].apply(list).tolist()
    _check(rows, "updates", f"{budget['updates_per_fit']} = {s.epochs} epochs x {budget['updates_per_epoch']} "
           f"(Stage 1 plan: {plan['clock']['head_updates_per_fit']} per fit, {plan['clock']['head_updates_per_epoch']} "
           f"per epoch, tail {plan['clock']['head_tail']})", f"{len(history)} updates, epochs {history['epoch'].nunique()}",
           len(history) == budget["updates_per_fit"] == plan["clock"]["head_updates_per_fit"]
           and budget["updates_per_epoch"] == plan["clock"]["head_updates_per_epoch"])
    _check(rows, "batch sizes", f"every epoch {budget['batch_sizes'][:2]}... + tail {budget['batch_sizes'][-1]}",
           f"{[(len(e), e[-1]) for e in sizes]}", all(e == budget["batch_sizes"] for e in sizes)
           and budget["batch_sizes"][-1] == plan["clock"]["head_tail"])
    orders_ok, every_once = True, True
    for epoch in range(s.epochs):
        order = probe_order(train_ids, s.order_seed, epoch)
        every_once &= sorted(order) == sorted(train_ids)
        expected = [fingerprint(order[i:i + s.batch]) for i in range(0, len(order), s.batch)]
        orders_ok &= history.loc[history["epoch"] == epoch, "batch_sha256"].tolist() == expected
        orders_ok &= fingerprint(order) == protocol["order"]["epoch_sha256"][epoch]
    _check(rows, "order", "each epoch visits every training frame once, in the protocol's keyed order",
           f"every frame once {every_once}; batches = protocol order {orders_ok}", every_once and orders_ok)
    finite = bool(np.isfinite(history[["loss", "grad_norm"]].to_numpy()).all())
    _check(rows, "finite updates", "every update applied with finite loss and gradient norm",
           f"finite {finite}; loss {history['loss'].iloc[0]:.5f} -> {history['loss'].iloc[-1]:.5f}", finite)
    return pd.DataFrame(rows)


def export_checks(evaluations: Sequence[Evaluation], inputs: Inputs) -> pd.DataFrame:
    """Round trip and internal consistency of the exported tables of each split.

    .. code-block:: python

        export_checks(evaluations, inputs)
    """
    rows: list[dict[str, Any]] = []
    for ev in evaluations:
        t = ev.tables
        n = inputs.split(ev.split)
        same = json.dumps(ev.metrics, sort_keys=True) == json.dumps(ev.readback, sort_keys=True)
        _check(rows, f"{ev.split} round trip", "metrics recomputed from the Parquet tables = in-memory metrics",
               f"equal {same}", same)
        consistent = (len(t["frames"]) == len(n) and int(t["frames"]["n_candidates"].sum()) == len(t["candidates"])
                      == len(t["ap_events"]) and int(t["frames"]["n_references"].sum()) == len(t["references"])
                      == int(n["n_accepted"].sum()) and int(t["frames"]["tp"].sum()) == len(t["matches"])
                      and int(t["frames"]["n_predictions"].sum()) == int(t["candidates"]["primary"].sum()))
        _check(rows, f"{ev.split} row counts", "frames = probe frames; candidate rows = AP events = sum n_candidates; "
               "reference rows = sum A7 accepted (Stage 3); match rows = sum TP",
               f"{len(t['frames'])} frames, {len(t['candidates']):,} candidates, {len(t['references']):,} references, "
               f"{len(t['matches']):,} matches", consistent)
        defined = all(ev.metrics[k] is not None for k in ("precision", "recall", "f1", "ap", "heatmap_loss"))
        _check(rows, f"{ev.split} metrics defined", "F1@0.5, precision, recall, AP and heatmap loss defined",
               f"F1 {ev.metrics['f1']}, AP {ev.metrics['ap']}", defined)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# Figures (imshow origin="upper", x = col, y = row)
# ---------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PanelRow:
    """One arm's row of a registered four-column panel.

    .. code-block:: python

        PanelRow(ARM_LABEL, heatmap, scored)
    """

    label: str
    heatmap: np.ndarray
    scored: FrameScore


def panel_figure(row: Mapping[str, Any], window: np.ndarray, pots: np.ndarray, labels: Labels,
                 arms: Sequence[PanelRow], radius_px: float, figures: Path, name: str) -> Path:
    """Registered panel of one frame: input window, ``dataPots`` + A7, heatmap, and the overlay of matches.

    Rows are arms on the same frame; limits are shared across rows for each quantity.

    .. code-block:: python

        panel_figure(frame_row, window, pots, labels, [PanelRow(ARM_LABEL, heatmap, scored)], 2.0, FIGURES, name)
    """
    geometry = geometric_mask(float(row["alpha_eff_mrad"]))
    log_pots = np.log10(np.maximum(pots.astype(np.float64), 1e-12))
    low, high = (float(v) for v in np.percentile(log_pots, [1, 99.9]))
    fig, axes = _canvas(len(arms), 4, width=3.6, height=3.7)
    refs = labels.peaks[["row", "col"]].to_numpy()
    ignored = np.argwhere(labels.ignore_mask)
    records: list[dict[str, Any]] = [{"kind": "display", "frame_id": row["frame_id"], "window_limits": "0,1",
                                      "pots_log10_limits": f"{low:.6g},{high:.6g}", "heatmap_limits": "0,1",
                                      "label_sha256": row["label_sha256"], "targets_sha256": row["targets_sha256"]}]
    for k, arm in enumerate(arms):
        ax = axes[k]
        sc = arm.scored
        counts = sc.counts()
        found = sc.candidates[:sc.n_primary]
        pi, ri, dist = sc.primary
        fp = np.setdiff1d(np.arange(len(found)), pi)
        fn = np.setdiff1d(np.arange(len(refs)), ri)
        ax[0].imshow(window, cmap="gray", vmin=0, vmax=1, origin="upper")
        ax[1].imshow(log_pots, cmap="gray", vmin=low, vmax=high, origin="upper")
        ax[1].scatter(ignored[:, 1], ignored[:, 0], s=3, marker=".", color="0.55", linewidths=0, label="rejected site")
        ax[1].scatter(refs[:, 1], refs[:, 0], s=14, facecolors="none", edgecolors=BLUE, linewidths=0.7,
                      label=f"A7 accepted ({len(refs)})")
        image = ax[2].imshow(arm.heatmap, cmap="Blues", vmin=0, vmax=1, origin="upper")
        fig.colorbar(image, ax=ax[2], fraction=0.046, pad=0.02, label="score")
        ax[3].imshow(window, cmap="gray", vmin=0, vmax=1, origin="upper")
        ax[3].imshow(np.ma.masked_where(geometry, np.ones(geometry.shape)), cmap="Greys", vmin=0, vmax=2, alpha=0.45,
                     origin="upper")
        for p, r in zip(pi, ri, strict=True):
            ax[3].plot([refs[r, 1], found[p, 1]], [refs[r, 0], found[p, 0]], color=GREEN, linewidth=0.8)
        ax[3].scatter(found[pi, 1], found[pi, 0], s=16, marker="+", color=GREEN, linewidths=0.8,
                      label=f"TP {counts['tp']}")
        ax[3].scatter(found[fp, 1], found[fp, 0], s=14, marker="x", color=VERMILLION, linewidths=0.8,
                      label=f"FP {counts['fp']}")
        ax[3].scatter(refs[fn, 1], refs[fn, 0], s=14, marker="s", facecolors="none", edgecolors=ORANGE,
                      linewidths=0.7, label=f"FN {counts['fn']}")
        ax[3].add_patch(Circle((14, 241), radius_px, fill=False, ec="white", lw=0.9))
        ax[3].text(19, 241, f"{radius_px:g} px match radius", color="white", fontsize=6, va="center")
        for a in ax:
            _bare(a)
        ax[0].set_ylabel(f"{arm.label}\nTP {counts['tp']} · FP {counts['fp']} · FN {counts['fn']}", fontsize=8)
        ax[1].legend(fontsize=6, loc="upper right", framealpha=0.8)
        ax[3].legend(fontsize=6, loc="upper right", framealpha=0.8)
        records += [{"kind": "counts", "arm": arm.label, **counts, "n_candidates_total": len(sc.candidates)}]
        records += [{"kind": "prediction", "arm": arm.label, "rank": int(i), "row": found[i, 0], "col": found[i, 1],
                     "score": found[i, 2], "matched_ref": int(ri[list(pi).index(i)]) if i in pi else -1,
                     "distance": float(dist[list(pi).index(i)]) if i in pi else math.nan} for i in range(len(found))]
    records += [{"kind": "reference", "ref_index": i, "row": r, "col": c} for i, (r, c) in enumerate(refs)]
    titles = ("input window w (before normalization)", "dataPots (log10) + A7 centers", "predicted heatmap (sigmoid)",
              "overlay: matches, FP, FN; shaded = excluded")
    for a, title in zip(axes[0], titles, strict=True):
        a.set_title(title, fontsize=8)
    fig.suptitle(f"{row['split']} · {row['frame_id']} · α {row['nominal_alpha_mrad']} mrad (effective "
                 f"{row['alpha_eff_mrad']:g}) · {row['depth_A']} Å · {row['pretty_formula']}", fontsize=9)
    return _save(fig, records, name, figures)


def panels(inputs: Inputs, evaluations: Mapping[str, Evaluation], stacks: StackCache, s: Settings, figures: Path
           ) -> tuple[list[Path], pd.DataFrame]:
    """The seeded Stage 1 panel frames of each split, and a table comparing panel counts with the frame tables.

    .. code-block:: python

        paths, panel_counts = panels(inputs, evaluations, stacks, s, FIGURES)
    """
    paths, rows = [], []
    by_frame = inputs.frames.set_index("frame_id", drop=False)
    for split, ev in evaluations.items():
        by_id = {sc.frame_id: sc for sc in ev.scores}
        table = ev.tables["frames"].set_index("frame_id")
        for p in inputs.panels[inputs.panels["split"] == split].itertuples(index=False):
            row = by_frame.loc[p.frame_id].to_dict()
            plane = stacks.plane(row)[0]
            pots, _, _ = read_target_plane(row)
            name = f"{split}_{ARM}_{MILESTONE}_{safe_id(p.frame_id)}_panel"
            path = panel_figure(row, log_window(torch.from_numpy(plane)).numpy(), pots, inputs.labels[p.frame_id],
                                [PanelRow(ARM_LABEL, ev.heatmaps[p.frame_id], by_id[p.frame_id])],
                                s.decode.match_radius_px, figures, name)
            shown = pd.read_csv(path.with_suffix(".csv"))
            counts = shown[shown["kind"] == "counts"].iloc[0]
            match = all(int(counts[k]) == int(table.loc[p.frame_id, k]) for k in ("tp", "fp", "fn"))
            rows.append({"split": split, "alpha_mrad": p.alpha_mrad, "depth_band": p.depth_band, "frame_id": p.frame_id,
                         "figure": str(path), **{k: int(counts[k]) for k in ("tp", "fp", "fn")},
                         "table_tp": int(table.loc[p.frame_id, "tp"]), "table_fp": int(table.loc[p.frame_id, "fp"]),
                         "table_fn": int(table.loc[p.frame_id, "fn"]), "counts_match": match})
            paths.append(path)
    return paths, pd.DataFrame(rows)


def depth_figure(curves: pd.DataFrame, figures: Path) -> Path:
    """Micro precision, recall and F1@0.5 versus depth, per nominal α, with whole-family bootstrap bands.

    .. code-block:: python

        depth_figure(pd.concat([depth_bands(ev, s) for ev in evaluations]), FIGURES)
    """
    splits = list(dict.fromkeys(curves["split"]))
    fig, axes = _canvas(len(splits), 3, width=3.4, height=2.6)
    for i, split in enumerate(splits):
        for j, name in enumerate(("precision", "recall", "f1")):
            ax = axes[i, j]
            for alpha, g in curves[curves["split"] == split].groupby("nominal_alpha_mrad"):
                color = ALPHA_COLORS[int(alpha)]
                ax.fill_between(g["depth_A"], g[f"{name}_low"], g[f"{name}_high"], color=color, alpha=0.18,
                                linewidth=0)
                ax.plot(g["depth_A"], g[name], color=color, linewidth=1.5, marker="o", markersize=2.5,
                        label=f"{alpha} mrad")
            ax.set_ylim(0, 1)
            ax.grid(alpha=0.25, linewidth=0.5)
            ax.set_xlabel("physical depth (Å)")
            ax.set_ylabel(f"{split} {'F1@0.5' if name == 'f1' else name + ' @0.5'}")
            if i == 0 and j == 0:
                ax.legend(fontsize=7, title="nominal α", title_fontsize=7)
    draws = int(curves["draws"].iloc[0])
    fig.suptitle(f"{' / '.join(splits)} · {ARM} · SSL step 0 · primary matcher (≤ 2 px) · bands: 95% over {draws} "
                 "whole-family bootstrap resamples", fontsize=9)
    return _save(fig, curves.to_dict("records"), f"trainval_{ARM}_{MILESTONE}_detection_by_depth_aggregate", figures)


def strength_figure(evaluations: Mapping[str, Evaluation], edges: np.ndarray, figures: Path) -> Path:
    """Recall per training-defined I_G bin, and the empirical CDF of matched localization error, per split.

    .. code-block:: python

        strength_figure(evaluations, inputs.edges, FIGURES)
    """
    fig, axes = _canvas(1, 2, width=4.2, height=3.0)
    labels = [f"< {edges[0]:.1f}"] + [f"{a:.1f}–{b:.1f}" for a, b in pairwise(edges)] + [f"≥ {edges[-1]:.1f}"]
    width = 0.8 / len(evaluations)
    records = []
    for k, (split, ev) in enumerate(evaluations.items()):
        recall = [ev.metrics[f"recall_bin{b}"] for b in range(len(labels))]
        refs = [ev.metrics[f"references_bin{b}"] for b in range(len(labels))]
        x = np.arange(len(labels)) + (k - (len(evaluations) - 1) / 2) * width
        axes[0, 0].bar(x, [r or 0 for r in recall], width=width * 0.92, color=SPLIT_COLORS[split], label=split)
        distances = np.sort(ev.tables["matches"]["distance"].to_numpy())
        axes[0, 1].step(distances, np.arange(1, len(distances) + 1) / max(len(distances), 1), where="post",
                        color=SPLIT_COLORS[split], linewidth=1.5, label=f"{split} ({len(distances):,} matched)")
        records += [{"split": split, "panel": "recall_by_I_G", "bin": b, "bin_label": labels[b], "recall": recall[b],
                     "references": refs[b]} for b in range(len(labels))]
        quantiles = np.linspace(0, 1, 101)
        records += [{"split": split, "panel": "error_ecdf", "quantile": q,
                     "distance_px": float(np.quantile(distances, q)) if len(distances) else math.nan}
                    for q in quantiles]
    axes[0, 0].set_xticks(np.arange(len(labels)), labels, fontsize=7)
    axes[0, 0].set_xlabel("A7 I_G bin (training quartiles)")
    axes[0, 0].set_ylabel("recall @0.5")
    axes[0, 0].set_ylim(0, 1)
    axes[0, 1].set_xlabel("matched localization error (px)")
    axes[0, 1].set_ylabel("fraction of matched centers")
    axes[0, 1].set_xlim(0, 2)
    for ax in axes[0]:
        ax.grid(alpha=0.25, linewidth=0.5)
        ax.legend(fontsize=7)
    fig.suptitle(f"trainval · {ARM} · SSL step 0 · weak peaks and localization (primary matcher)", fontsize=9)
    return _save(fig, records, f"trainval_{ARM}_{MILESTONE}_weak_peaks_localization_aggregate", figures)


def counts_figure(evaluations: Mapping[str, Evaluation], figures: Path, points: int = 400) -> Path:
    """Predicted versus A7 count per frame, and the full score-ranked PR curve per split with the 0.5 operating point.

    The PR curve CSV holds a labelled sample of each full curve (``pr_curve.parquet`` holds all levels).

    .. code-block:: python

        counts_figure(evaluations, FIGURES)
    """
    fig, axes = _canvas(1, 2, width=4.2, height=3.4)
    records = []
    top = 0
    for split, ev in evaluations.items():
        f = ev.tables["frames"]
        color = SPLIT_COLORS[split]
        axes[0, 0].scatter(f["n_references"], f["n_predictions"], s=8, color=color, alpha=0.6, linewidths=0,
                           label=f"{split} ({len(f)} frames)")
        top = max(top, int(f["n_references"].max()), int(f["n_predictions"].max()))
        records += [{"split": split, "panel": "counts", "frame_id": r.frame_id, "a7": r.n_references,
                     "predicted": r.n_predictions} for r in f.itertuples(index=False)]
        curve = ev.tables["pr_curve"]
        sample = np.unique(np.r_[np.linspace(0, len(curve) - 1, min(points, len(curve))).astype(int), len(curve) - 1])
        axes[0, 1].plot(curve["recall"], curve["precision"], color=color, linewidth=1.3,
                        label=f"{split} AP {ev.metrics['ap']:.3f}")
        axes[0, 1].scatter([ev.metrics["recall"]], [ev.metrics["precision"]], s=40, marker="D", color=color,
                           edgecolors="black", linewidths=0.6, zorder=3,
                           label=f"{split} primary @0.5: P {ev.metrics['precision']:.3f}, R {ev.metrics['recall']:.3f}")
        records += [{"split": split, "panel": "pr_curve (sampled)", "score": float(r.score), "precision": r.precision,
                     "recall": r.recall} for r in curve.iloc[sample].itertuples(index=False)]
        records.append({"split": split, "panel": "primary operating point", "precision": ev.metrics["precision"],
                        "recall": ev.metrics["recall"], "f1": ev.metrics["f1"]})
    axes[0, 0].plot([0, top], [0, top], color="0.4", linewidth=0.8, linestyle="--", label="equality")
    axes[0, 0].set_xlabel("A7 accepted centers per frame")
    axes[0, 0].set_ylabel("predicted centers per frame (score ≥ 0.5)")
    axes[0, 1].set_xlabel("recall (ranked matcher, all A7 references)")
    axes[0, 1].set_ylabel("precision")
    axes[0, 1].set_xlim(0, 1)
    axes[0, 1].set_ylim(0, 1)
    for ax in axes[0]:
        ax.grid(alpha=0.25, linewidth=0.5)
        ax.legend(fontsize=6)
    fig.suptitle(f"trainval · {ARM} · SSL step 0 · counts and ranking (diamonds: primary maximum-cardinality matcher "
                 "at 0.5)", fontsize=9)
    return _save(fig, records, f"trainval_{ARM}_{MILESTONE}_counts_ranking_aggregate", figures)


def fit_figure(history: pd.DataFrame, evaluations: Mapping[str, Evaluation], figures: Path) -> Path:
    """Head-fit loss per update with epoch means, and the final train/validation eligible-pixel losses.

    .. code-block:: python

        fit_figure(history, evaluations, FIGURES)
    """
    fig, axes = _canvas(1, 1, width=6.0, height=3.2)
    ax = axes[0, 0]
    ax.plot(history["update"] + 1, history["loss"], color="0.6", linewidth=0.8, label="batch loss")
    means = history.groupby("epoch").agg(update=("update", "max"), loss=("loss", "mean")).reset_index()
    ax.plot(means["update"] + 1, means["loss"], color=BLUE, marker="o", markersize=4, linewidth=1.5,
            label="epoch mean (training batches)")
    end = int(history["update"].max()) + 1
    records = [{"series": "batch", "update": int(r.update) + 1, "epoch": int(r.epoch), "loss": r.loss}
               for r in history.itertuples(index=False)]
    records += [{"series": "epoch_mean", "update": int(r.update) + 1, "epoch": int(r.epoch), "loss": r.loss}
                for r in means.itertuples(index=False)]
    for split, ev in evaluations.items():
        ax.scatter([end], [ev.metrics["heatmap_loss"]], s=50, marker="D", color=SPLIT_COLORS[split],
                   edgecolors="black", linewidths=0.6, zorder=3,
                   label=f"fitted head, {split} loss {ev.metrics['heatmap_loss']:.4f}")
        records.append({"series": f"final_{split}", "update": end, "loss": ev.metrics["heatmap_loss"]})
    for epoch_end in means["update"] + 1:
        ax.axvline(epoch_end, color="0.85", linewidth=0.6, zorder=0)
    ax.set_xlabel("head optimizer update")
    ax.set_ylabel("eligible-pixel weighted BCE")
    ax.grid(alpha=0.25, linewidth=0.5)
    ax.legend(fontsize=7)
    fig.suptitle(f"train · {ARM} · SSL step 0 · fresh head fit: {len(history)} updates over "
                 f"{history['epoch'].nunique()} epochs", fontsize=9)
    return _save(fig, records, f"train_{ARM}_{MILESTONE}_head_fit_aggregate", figures)


# ---------------------------------------------------------------------------------------------------------------------
# Budget measurements, check rows and the report
# ---------------------------------------------------------------------------------------------------------------------


def budget_measurements(cfg: Mapping[str, Any], timings: Mapping[str, Any], history: pd.DataFrame,
                        evaluations: Mapping[str, Evaluation]) -> pd.DataFrame:
    """The Stage 6 measurements that replace the labelled ``budget.assumptions`` placeholders.

    .. code-block:: python

        budget_measurements(cfg, timings, history, evaluations)
    """
    a = cfg["budget"]["assumptions"]
    frames = sum(t["frames"] for t in timings["extraction"].values())
    forward = sum(t["forward_seconds"] for t in timings["extraction"].values())
    scored = sum(ev.seconds["frames"] for ev in evaluations.values())
    score_s = sum(ev.seconds["score_seconds"] for ev in evaluations.values())
    train = evaluations["train"].tables["frames"]
    sizes = pd.concat([ev.sizes for ev in evaluations.values()]).groupby("table")[["rows", "bytes"]].sum()
    timed = history["seconds"].iloc[1:] if len(history) > 1 else history["seconds"]
    rows = [
        ("feature_seconds_per_frame", a["feature_seconds_per_frame"], forward / frames, "s/frame",
         (f"encoder forward only, {frames} train+validation frames, batch {timings['extraction_batch']}, "
          f"{timings['feature_precision']} on {timings['device']} (input read + preprocessing separately: "
          f"{sum(t['input_seconds'] for t in timings['extraction'].values()) / frames:.4f} s/frame)")),
        ("head_seconds_per_update", a["head_seconds_per_update"], float(timed.mean()), "s/update",
         f"mean of updates 2..{len(history)} on cached features (forward, loss, backward, AdamW)"),
        ("scoring_seconds_per_frame", a["scoring_seconds_per_frame"], score_s / scored, "s/frame",
         f"CPU decode (threshold 0) + primary matcher + ranked matcher, {scored} frames, one process"),
        ("candidates_per_frame", a["candidates_per_frame"], float(train["n_candidates"].mean()), "rows/frame",
         "Stage 6 training-frame export: every eligible post-NMS maximum"),
        ("references_per_frame", a["references_per_frame"], float(train["n_references"].mean()), "rows/frame",
         "Stage 6 training-frame export: accepted A7 centers"),
    ]
    for table in ("candidates", "references", "matches", "ap_events", "pr_curve"):
        rows.append((f"bytes_per_row.{table}", a["bytes_per_row"][table],
                     float(sizes.loc[table, "bytes"] / sizes.loc[table, "rows"]), "bytes/row",
                     (f"zstd Parquet, train+validation: {int(sizes.loc[table, 'rows']):,} rows, "
                      f"{int(sizes.loc[table, 'bytes']):,} bytes")))
    return pd.DataFrame(rows, columns=["assumption", "configured", "measured", "unit", "basis"])


def s6_01_row(table: pd.DataFrame, after_one: str, history: pd.DataFrame, device: torch.device,
              stage_dir: Path) -> CheckRow:
    """S6-01: 98,560 trainable parameters, the placement fixture and isolated head updates from one initialization.

    .. code-block:: python

        row = s6_01_row(detector_table, after_one, history, device, STAGE_DIR)
    """
    first = bool(history["state_sha256"].iloc[0] == after_one)
    ok = bool(table["passed"].all()) and first
    expected = ("Head = one Conv2d(384, 256, 1) with bias: 98,560 trainable parameters, backbone frozen; patch (2, 7) "
                "channel 59 lands at detector (35, 123) and pixel shuffle is the stated map; fresh heads copied from "
                "the canonical head are bit-identical and independent; one update changes only that head (AdamW "
                "first step = -lr g/(|g| + eps)); masked BCE = float64 explicit, ignored pixels inert, empty lists "
                "handled, all-masked batch and zero positive mass refused; update 0 of the real fit = that head")
    observed = (f"sub-checks {int(table['passed'].sum())}/{len(table)} passed"
                f"{'' if table['passed'].all() else ': failed ' + ', '.join(table.loc[~table['passed'], 'check'])}; "
                f"fit update 0 state = isolated head A: {first}")
    return CheckRow("S6-01", _status(ok, device), expected, observed, evidence=[str(stage_dir / "detector_checks.csv")],
                    notes="" if device.type == "cuda" else f"run on {device}; the stage requires the GPU run")


def s6_02_row(table: pd.DataFrame, device: torch.device, stage_dir: Path) -> CheckRow:
    """S6-02: the primary matching and ranked-AP fixtures after a Parquet round trip.

    .. code-block:: python

        row = s6_02_row(fixture_table, device, STAGE_DIR)
    """
    ok = bool(table["passed"].all())
    expected = ("After writing and reading the production Parquet export: refs [(10,10),(10,20)] vs preds "
                "[(10,11),(11,10),(40,40)] give TP 1, FP 2, FN 1, F1 0.4; one ref, a higher isolated FP and a "
                "matching pred below 0.5 give AP 0.5; equal scores form one PR level, equal distances go to A7 order, "
                "maximum cardinality beats greedy; empty frames are indexed and undefined ratios recorded; candidates "
                "below 0.5 exported; decoder plateau, NMS (< 3 px), inclusive 0.5 threshold and geometry-first rules")
    observed = (f"fixtures {int(table['passed'].sum())}/{len(table)} passed"
                f"{'' if ok else ': failed ' + ', '.join(table.loc[~table['passed'], 'check'])}")
    return CheckRow("S6-02", _status(ok, device), expected, observed,
                    evidence=[str(stage_dir / "fixture_checks.csv"), str(stage_dir / "fixtures")],
                    notes="" if device.type == "cuda" else f"run on {device}; the stage requires the GPU run")


def flags(evaluations: Mapping[str, Evaluation], sweeps: pd.DataFrame, s: Settings) -> list[str]:
    """Diagnostic flags for Iman before the SSL runs: weak validation detection or a large operating-point effect.

    .. code-block:: python

        flags(evaluations, sweeps, s)
    """
    out = []
    f1 = evaluations["validation"].metrics["f1"]
    if f1 is None or f1 < s.weak_validation_f1:
        out.append(f"weak detection: validation F1@0.5 {f1} < {s.weak_validation_f1}")
    for split, g in sweeps.groupby("split"):
        at = float(g.loc[g["threshold"] == s.decode.score_threshold, "f1"].iloc[0])
        best = g.loc[g["f1"].idxmax()]
        if float(best["f1"]) - at > s.operating_point_gain:
            out.append(f"operating point ({split}): F1 {best['f1']:.4f} at threshold {best['threshold']:g} vs "
                       f"{at:.4f} at {s.decode.score_threshold:g}")
    return out


def s6_03_row(precision: pd.DataFrame, fit: pd.DataFrame, exports: pd.DataFrame, panel_counts: pd.DataFrame,
              evaluations: Mapping[str, Evaluation], flagged: Sequence[str], inputs: Inputs, figures: Sequence[Path],
              device: torch.device, stage_dir: Path) -> CheckRow:
    """S6-03: extraction precision, the realized fit budget, and the delivered baseline with consistent panels.

    .. code-block:: python

        row = s6_03_row(precision, fit, exports, panel_counts, evaluations, flagged, inputs, figures, device, STAGE_DIR)
    """
    panels_ok = (bool(panel_counts["counts_match"].all())
                 and len(panel_counts) == len(inputs.panels) == 9 * len(SPLITS))
    no_test = set(inputs.frames["split"]) <= set(SPLITS)
    ok = (bool(precision["passed"].all()) and bool(fit["passed"].all()) and bool(exports["passed"].all())
          and panels_ok and no_test)
    m = {split: ev.metrics for split, ev in evaluations.items()}
    expected = ("Features FP32 with TF32 matmul/conv and autocast off on CUDA (restored on exit), patch tokens only; "
                "125 head updates = 5 epochs x (24 x 64 + 39) in the protocol's order, as the Stage 1 plan; pretrained "
                "train and validation F1@0.5, AP, PR and fit curves delivered from complete Parquet exports that "
                "round-trip; 18 seeded panels whose TP/FP/FN equal the frame tables; no test frame read")
    observed = "; ".join(
        f"{split}: F1@0.5 {v['f1']:.4f} (P {v['precision']:.4f}, R {v['recall']:.4f}), AP {v['ap']:.4f}, median error "
        f"{v['median_error_px']:.3f} px, loss {v['heatmap_loss']:.4f}" for split, v in m.items())
    observed += (f"; precision {int(precision['passed'].sum())}/{len(precision)}, fit {int(fit['passed'].sum())}/"
                 f"{len(fit)}, exports {int(exports['passed'].sum())}/{len(exports)}, panels "
                 f"{int(panel_counts['counts_match'].sum())}/{len(panel_counts)} match; splits read "
                 f"{sorted(set(inputs.frames['split']))}")
    notes = "flags for Iman: " + ("; ".join(flagged) if flagged else "none")
    if device.type != "cuda":
        notes = f"run on {device}; the stage requires the GPU run. " + notes
    names = ("precision_checks", "precision_changes", "fit_checks", "head_fit", "export_checks", "export_sizes",
             "metrics", "threshold_sweep", "depth_curves", "panel_counts", "budget_measurements")
    return CheckRow("S6-03", _status(ok, device), expected, observed,
                    evidence=[str(stage_dir / f"{n}.csv") for n in names] + [str(stage_dir / "probe_protocol.json"),
                                                                             str(stage_dir / "exports")]
                    + [str(f) for f in figures], notes=notes)


def write_report(rows: Sequence[CheckRow], figures: Sequence[Path], protocol_sha256: str, baseline: Mapping[str, Any],
                 extra: Mapping[str, Any], written_by: str, reports: Path = REPORTS) -> tuple[Path, Path]:
    """Write ``reports/stage_06/checks.csv`` and ``reports/stage_06.json`` from the same rows.

    .. code-block:: python

        write_report(rows, figures, protocol_sha256, baseline, extra, "notebooks/stage06_detector_scoring_check.ipynb")
    """
    sources = {name: sha256_file(PROJECT_ROOT / "src" / "dinoexplora_pilot" / name) for name in SOURCES}
    payload = {"state": "ready for Iman / verification pending", "written_by": written_by,
               "departures": list(DEPARTURES), "figures": [str(f) for f in figures],
               "protocol_sha256": protocol_sha256, "baseline": dict(baseline), **dict(extra),
               "sources_sha256": sources}
    return write_stage_report(reports, 6, TITLE, list(rows), extra=json.loads(json.dumps(payload, default=str)))


def baseline_record(protocol_sha256: str, encoder_sha256: str, heads: Mapping[str, str],
                    evaluations: Mapping[str, Evaluation], stage_dir: Path) -> dict[str, Any]:
    """The reusable baseline: protocol, encoder and head identities, and each split's metrics and export digests.

    .. code-block:: python

        baseline_record(protocol_sha256, encoder_sha256, heads, evaluations, STAGE_DIR)
    """
    return {"arm": ARM, "milestone": MILESTONE, "label": ARM_LABEL, "protocol_sha256": protocol_sha256,
            "encoder_state_sha256": encoder_sha256, "heads": dict(heads),
            "splits": {split: {"metrics": ev.metrics, "exports": str(export_dir(stage_dir, split)),
                               "export_sha256": dict(zip(ev.sizes["table"], ev.sizes["sha256"], strict=True))}
                       for split, ev in evaluations.items()}}


# ---------------------------------------------------------------------------------------------------------------------
# The whole check
# ---------------------------------------------------------------------------------------------------------------------


def run_verify(config: Path | str = DEFAULT_CONFIG, reports: Path = REPORTS, device: str = "cuda") -> bool:
    """The whole check, as the notebook runs it: inputs, protocol, features, S6-01, S6-02, fit, scoring, figures, rows.

    .. code-block:: python

        ok = run_verify("configs/pilot.yaml")
    """
    started = time.time()
    cfg = load_config(config)
    s, dev = settings(cfg), torch.device(device)
    stage_dir = reports / "stage_06"
    figures_dir = stage_dir / "figures"
    inputs = load_inputs(cfg, s)
    build_targets(inputs, s)
    stacks = StackCache(int(float(cfg["views"]["cache_bytes"])))

    original, model_report = build_backbone(cfg["backbone"], dev)
    encoder_sha = tensor_sha256(original)
    canonical = canonical_head(s.probe_seed)
    protocol = make_protocol(cfg, s, inputs, canonical, dev)
    protocol_sha = write_protocol(protocol, stage_dir)

    features, extraction = {}, {}
    for split in SPLITS:
        features[split], extraction[split] = extract(original, inputs.split(split), s, dev, stacks)
    train = inputs.split("train")
    train_ids = list(train["frame_id"])
    y, m = target_tensors(inputs, train, dev)
    first = probe_order(train_ids, s.order_seed, 0)[:s.batch]
    index = torch.tensor([train_ids.index(f) for f in first], device=dev)
    detector_table, after_one = detector_checks(canonical, original, features["train"][index], y[index], m[index],
                                                inputs.weight["pos_weight"], s)
    fixture_table = fixture_checks(s, stage_dir / "fixtures")
    precision_table, changes = precision_check(original, train, s, dev, stacks)

    fit, history = fit_fresh(canonical, s.optimizer, features["train"], y, m, train_ids, inputs.weight["pos_weight"],
                             epochs=s.epochs, batch=s.batch, order_seed=s.order_seed, log=print)
    del y, m
    plan = json.loads((Path(cfg["stage1"]["frozen"]) / "plan.json").read_text())
    fit_table = fit_checks(history, protocol, plan, train_ids, s)
    keep = set(inputs.panels["frame_id"])
    evaluations = {split: evaluate(fit.head, features[split], inputs.split(split), inputs, s, split, stage_dir, keep)
                   for split in SPLITS}
    n_bins = len(inputs.edges) + 1
    metrics = pd.concat([strata_table(ev, n_bins) for ev in evaluations.values()], ignore_index=True)
    sweeps = pd.concat([threshold_sweep(ev, s) for ev in evaluations.values()], ignore_index=True)
    curves = pd.concat([depth_bands(ev, s) for ev in evaluations.values()], ignore_index=True)
    export_table = export_checks(list(evaluations.values()), inputs)
    sizes = pd.concat([ev.sizes for ev in evaluations.values()], ignore_index=True)

    panel_paths, panel_counts = panels(inputs, evaluations, stacks, s, figures_dir)
    figures = [*panel_paths, depth_figure(curves, figures_dir), strength_figure(evaluations, inputs.edges, figures_dir),
               counts_figure(evaluations, figures_dir), fit_figure(history, evaluations, figures_dir)]
    timings = {"device": str(dev), "extraction_batch": s.extraction_batch,
               "feature_precision": feature_precision(dev.type, s.feature_precision), "extraction": extraction,
               "scoring": {split: ev.seconds for split, ev in evaluations.items()}}
    budget = budget_measurements(cfg, timings, history, evaluations)
    heads = {"canonical": save_head(canonical, stage_dir / "heads" / "canonical_head.pt", protocol_sha),
             "pretrained_fit": save_head(fit.head, stage_dir / "heads" / "pretrained_head.pt", protocol_sha)}
    flagged = flags(evaluations, sweeps, s)

    tables = {"detector_checks": detector_table, "fixture_checks": fixture_table, "precision_checks": precision_table,
              "precision_changes": changes, "fit_checks": fit_table, "head_fit": history, "export_checks": export_table,
              "export_sizes": sizes, "metrics": metrics, "threshold_sweep": sweeps, "depth_curves": curves,
              "panel_counts": panel_counts, "budget_measurements": budget}
    for name, table in tables.items():
        save_table(name, table, stage_dir)
    rows = [s6_01_row(detector_table, after_one, history, dev, stage_dir), s6_02_row(fixture_table, dev, stage_dir),
            s6_03_row(precision_table, fit_table, export_table, panel_counts, evaluations, flagged, inputs, figures,
                      dev, stage_dir)]
    extra = {"inputs": inputs.identities, "model": {k: v for k, v in model_report.items() if k != "dtype_casts"},
             "timings": timings, "budget_measurements": budget.to_dict("records"), "flags": flagged,
             "wall_s": time.time() - started}
    write_report(rows, figures, protocol_sha, baseline_record(protocol_sha, encoder_sha, heads, evaluations, stage_dir),
                 extra, "python -m dinoexplora_pilot verify_detector", reports)
    for row in rows:
        print(f"{row.id} {row.status}: {row.observed}")
    print(f"wall time {time.time() - started:.0f} s")
    return all(row.status == "PASS" for row in rows)
