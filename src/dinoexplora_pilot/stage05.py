"""Stage 5 check (GPU): the ExPLoRA student and EMA teacher at step zero (S5-01), the six-pair DINO and both KoLeo
terms against an explicit float64 calculation on identified real inputs (S5-02), and one permitted update with its
post-step EMA plus one skipped update, on disposable state (S5-03).

Called step by step by ``notebooks/stage05_explora_model_check.ipynb`` and as a whole by
``python -m dinoexplora_pilot verify_model``. Every model here is the **production** configuration (65,536 prototypes,
batch 32, BF16 autocast on CUDA); nothing is saved except tables and figures. Inputs are real training batches of the
Stage 4 sampler (``physical_fixed``, SSL seed 0). Tables go to ``reports/stage_05/*.csv``, the schedule arrays to
``reports/stage_05/ssl_schedules.parquet`` and figures to ``reports/stage_05/figures/``.

.. code-block:: python

    cfg = load_config()
    s = settings(cfg)
    sampler = make_sampler(load_training_manifest(cfg), s, StackCache(s.cache_bytes))
    batches = check_batches(sampler, s)
"""

import copy
import hashlib
import importlib.util
import io
import json
import math
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from dinov3.hub import backbones as hub_backbones
from torch import Tensor, nn

from dinoexplora_pilot.audit import sha256_file
from dinoexplora_pilot.backbone import ROPE_AUGMENTATION, build_backbone, stochastic_settings
from dinoexplora_pilot.config import DEFAULT_CONFIG, PROJECT_ROOT, load_config
from dinoexplora_pilot.lora import LoRAQKV
from dinoexplora_pilot.reporting import CheckRow, write_stage_report
from dinoexplora_pilot.ssl import (
    INIT_SCHEME,
    PAIRS,
    SCHEDULES,
    SINKHORN_ITERATIONS,
    SSLModel,
    SSLTrainer,
    build_optimizer,
    build_schedules,
    build_ssl_model,
    peak_lr,
    precision_scope,
    schedule_steps,
    schedule_table,
    teacher_targets,
)
from dinoexplora_pilot.stage04 import BLUE, GREEN, ORANGE, VERMILLION, _canvas, _save, save_table
from dinoexplora_pilot.views import N_GLOBAL, QuartetBatch, QuartetSampler, StackCache, load_training_manifest

TITLE = "Trainable parameters, SSL loss and EMA"
REPORTS = PROJECT_ROOT / "reports"
SOURCES = ("backbone.py", "lora.py", "ssl.py", "stage05.py", "views.py")
# The reference scheduler, loaded by file path: importing dinov3.train pulls in the whole FSDP trainer (~1 min).
REFERENCE_SCHEDULER = PROJECT_ROOT / "third_party" / "dinov3" / "dinov3" / "train" / "cosine_lr_scheduler.py"
PATCH_GRID = (16, 16)   # a 256 x 256 input
# |T - (m T0 + (1 - m) S1)| <= EMA_ROUNDING (|m T0| + |(1 - m) S1|): FP32 roundings of m, 1 - m, two products, a sum.
EMA_ROUNDING = 2.0 ** -22
DEPARTURES = (
    ("The prototype layer is weight-normalized as in ExPLoRA's (DINOv2's) head, g trainable from 1, ported from "
     "17_DINOexplora build_head; DINOv3's own head has a plain last layer held in check by head weight decay"),
    ("The EMA covers the student's trainable tensors only (DINOv3 averages all parameters): frozen tensors are equal "
     "in both models and stay bit-identical to the checkpoint instead of being averaged with themselves"),
    (f"Initial model: {INIT_SCHEME}. LoRA A and the head are drawn on the CPU and moved to the device, so a seed gives "
     "the same initial student and teacher in every arm and on every device"),
    ("One update uses one microbatch (effective batch 32, accumulation 1): each Sinkhorn-Knopp and KoLeo pool is the "
     "update's batch, including epoch tails of 7; the trainer refuses other settings and batches with fewer than two "
     "distinct logical examples per global slot"),
    ("Schedule lengths are fractions of the horizon rounded with Python round, as 17_DINOexplora build_schedules: "
     "S = 500 gives LR warm-up 25, teacher-temperature warm-up 75 and prototype freeze round(7.5) = 8 updates. As in "
     "DINOv3's CosineScheduler the first update's LR is 0"),
    ("A skipped update (any non-finite loss, gradient norm or diagnostic) clears the gradients and leaves the student, "
     "teacher, AdamW state and schedule clock unchanged; which batch the next attempt uses is a Stage 7 decision"),
    ("Encoder and head forward passes run under CUDA BF16 autocast; Sinkhorn-Knopp, cross-entropies and KoLeo run in "
     "FP32 with IEEE matmuls and convolutions (TF32 off through torch's fp32_precision API)"),
)


@dataclass(frozen=True)
class Settings:
    """The check's parameters: SSL seed, batch, horizon and dose law from the budget, the rest from ``model.check``.

    .. code-block:: python

        s = settings(load_config())
    """

    seed: int
    batch_size: int
    epochs: int
    dose_range: tuple[float, float]
    cache_bytes: int
    arm: str
    steps: tuple[int, ...]
    feature_examples: int
    update_index: int
    preflight_updates: int
    loss_rel: float
    einsum_rel: float
    sinkhorn_abs: float
    precision: str
    clip_grad: float


def settings(cfg: Mapping[str, Any]) -> Settings:
    """Check settings; refuses a budget whose microbatch differs from the effective batch.

    .. code-block:: python

        s = settings(cfg)
        assert s.batch_size == 32 and s.update_index == 30
    """
    budget, check = cfg["budget"]["ssl"], cfg["model"]["check"]
    if int(budget["microbatch"]) != int(budget["effective_batch"]) or int(budget["accumulation"]) != 1:
        raise ValueError(f"budget.ssl: microbatch {budget['microbatch']}, accumulation {budget['accumulation']}: the "
                         "SSL update needs the whole effective batch in one microbatch (Sinkhorn-Knopp and KoLeo "
                         "pools)")
    return Settings(seed=int(cfg["budget"]["ssl_seeds"][0]), batch_size=int(budget["effective_batch"]),
                    epochs=int(budget["cycles"]) * int(budget["epochs_per_cycle"]),
                    dose_range=(float(cfg["views"]["dose_range"][0]), float(cfg["views"]["dose_range"][1])),
                    cache_bytes=int(float(cfg["views"]["cache_bytes"])), arm=str(check["arm"]),
                    steps=tuple(int(t) for t in check["steps"]), feature_examples=int(check["feature_examples"]),
                    update_index=int(check["update_index"]), preflight_updates=int(check["preflight_updates"]),
                    loss_rel=float(check["tolerances"]["loss_rel"]),
                    einsum_rel=float(check["tolerances"]["einsum_rel"]),
                    sinkhorn_abs=float(check["tolerances"]["sinkhorn_abs"]),
                    precision=str(cfg["model"]["optim"]["precision"]),
                    clip_grad=float(cfg["model"]["optim"]["clip_grad"]))


def training_precision(s: Settings, device: torch.device) -> str:
    """The configured SSL precision on CUDA; FP32 on the CPU (development runs only, reported as PENDING).

    .. code-block:: python

        training_precision(s, torch.device("cuda"))   # 'bf16'
    """
    return s.precision if device.type == "cuda" else "fp32"


def make_sampler(manifest: pd.DataFrame, s: Settings, cache: StackCache) -> QuartetSampler:
    """The Stage 4 sampler of the check arm at the SSL seed, batch and dose law.

    .. code-block:: python

        sampler = make_sampler(manifest, s, StackCache(s.cache_bytes))
    """
    return QuartetSampler(manifest, s.arm, s.seed, s.batch_size, s.dose_range, cache)


def horizon(sampler: QuartetSampler, s: Settings) -> int:
    """Planned SSL updates S = epochs x updates per epoch (500 for 1,575 keys at batch 32 over 10 epochs).

    .. code-block:: python

        total = horizon(sampler, s)
    """
    return s.epochs * sampler.updates_per_epoch


def check_batches(sampler: QuartetSampler, s: Settings) -> dict[int, QuartetBatch]:
    """The realized SSL batches of the configured update indices (verified again at the trainer boundary).

    .. code-block:: python

        batches = check_batches(sampler, s)   # {0: 32 examples, 49: 7 examples}
    """
    return {step: sampler.batch(step) for step in s.steps}


def input_table(batches: Mapping[int, QuartetBatch]) -> pd.DataFrame:
    """Identities of every realized input used by the check: one row per (batch, slot, position).

    .. code-block:: python

        save_table("check_inputs", input_table(batches), STAGE_DIR)
    """
    columns = ["step", "epoch", "slot", "position", "logical_id", "uuid", "role", "sign", "view_id", "field_id",
               "depth_A", "nominal_alpha_mrad", "dose", "realized_sha256"]
    return pd.concat([batch.views[columns] for batch in batches.values()], ignore_index=True)


def state_digest(module: nn.Module) -> str:
    """SHA-256 over the names, dtypes, shapes and bytes of every parameter and buffer (immutability check).

    .. code-block:: python

        before = state_digest(original)
    """
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(f"{name}:{value.dtype}:{tuple(value.shape)}".encode())
        digest.update(value.view(torch.uint8).numpy().tobytes() if value.numel() else b"")
    return digest.hexdigest()


# ---------------------------------------------------------------------------------------------------------------------
# S5-01: step zero, the named trainable set, frozen tensors and positions after reload
# ---------------------------------------------------------------------------------------------------------------------


def reloaded_copy(cfg: Mapping[str, Any], model: SSLModel, seed: int, device: torch.device) -> SSLModel:
    """A model built from another seed, its RoPE set back to the hub default, then loaded from ``model`` through bytes.

    The load must restore every tensor and, through the post-hook, the fixed RoPE grid.

    .. code-block:: python

        reloaded = reloaded_copy(cfg, model, s.seed, device)
    """
    other, _ = build_ssl_model(cfg, seed + 1, device)
    for backbone in (other.student["backbone"], other.teacher["backbone"]):
        backbone.rope_embed.rescale_coords = 2.0   # what a fresh hub construction would hold
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    buffer.seek(0)
    other.load_state_dict(torch.load(buffer, map_location=device, weights_only=True), strict=True)
    return other


def _grid(rope: nn.Module, train: bool) -> tuple[Tensor, Tensor]:
    """The RoPE (sin, cos) of the 16 x 16 patch grid in train or eval mode; restores the module's mode."""
    mode = rope.training
    rope.train(train)
    try:
        return rope(H=PATCH_GRID[0], W=PATCH_GRID[1])
    finally:
        rope.train(mode)


def determinism_table(cfg: Mapping[str, Any], encoders: Mapping[str, nn.Module]) -> pd.DataFrame:
    """RoPE augmentation, dropout and drop-path settings and the patch-grid positions of every encoder.

    Positions must be identical in eval mode, in two train-mode calls and across encoders. Two reference rows are
    informational: the hub construction (``rescale_coords = 2``) and a copy of the RoPE module with that augmentation
    on, whose two train-mode calls differ.

    .. code-block:: python

        table = determinism_table(cfg, {"original": original, "student": model.student["backbone"]})
    """
    reference = _grid(next(iter(encoders.values())).rope_embed, train=False)
    rows = []
    with torch.device("meta"):
        hub = getattr(hub_backbones, cfg["backbone"]["hub_entry"])(pretrained=False)
    rows.append({"encoder": "hub construction (reference)", "role": "informational",
                 **{n: getattr(hub.rope_embed, n) for n in ROPE_AUGMENTATION}})
    control = copy.deepcopy(next(iter(encoders.values())).rope_embed)
    control.rescale_coords = 2.0
    first, second = _grid(control, True), _grid(control, True)
    rows.append({"encoder": "RoPE copy with rescale_coords = 2 (negative control)", "role": "informational",
                 **{n: getattr(control, n) for n in ROPE_AUGMENTATION},
                 "train_repeat_equal": all(torch.equal(a, b) for a, b in zip(first, second, strict=True))})
    for name, encoder in encoders.items():
        settings_ = stochastic_settings(encoder)
        drops = [v for k, v in settings_.items() if k.endswith(".p")]
        paths = [v for k, v in settings_.items() if k.endswith("sample_drop_ratio")]
        eval_grid, train_a, train_b = (_grid(encoder.rope_embed, False), _grid(encoder.rope_embed, True),
                                       _grid(encoder.rope_embed, True))
        row = {"encoder": name, "role": "checked", **{n: getattr(encoder.rope_embed, n) for n in ROPE_AUGMENTATION},
               "dropout_modules": len(drops), "max_dropout_p": max(drops, default=0.0),
               "blocks": len(paths), "max_drop_path": max(paths, default=0.0),
               "train_repeat_equal": all(torch.equal(a, b) for a, b in zip(train_a, train_b, strict=True)),
               "train_equals_eval": all(torch.equal(a, b) for a, b in zip(train_a, eval_grid, strict=True)),
               "equals_reference_grid": all(torch.equal(a, b) for a, b in zip(eval_grid, reference, strict=True))}
        row["passed"] = (all(row[n] is None for n in ROPE_AUGMENTATION) and row["max_dropout_p"] == 0
                         and row["max_drop_path"] == 0 and row["train_repeat_equal"] and row["train_equals_eval"]
                         and row["equals_reference_grid"])
        rows.append(row)
    return pd.DataFrame(rows)


@torch.no_grad()
def _block_outputs(backbone: nn.Module, x: Tensor, train: bool) -> tuple[Tensor, Tensor]:
    """Normalized patch tokens ``(12, N, 256, D)`` and CLS ``(12, N, D)`` of every block, in train or eval mode."""
    mode = backbone.training
    backbone.train(train)
    try:
        layers = backbone.get_intermediate_layers(x, n=backbone.n_blocks, return_class_token=True, norm=True)
    finally:
        backbone.train(mode)
    return torch.stack([p for p, _ in layers]), torch.stack([c for _, c in layers])


def feature_equality(original: nn.Module, encoders: Mapping[str, tuple[nn.Module, bool]], x: Tensor) -> pd.DataFrame:
    """Largest absolute difference from the original encoder, per block, of patch tokens and CLS (FP32, TF32 off).

    Parameters
    ----------
    original : nn.Module
        The immutable pretrained backbone (eval mode).
    encoders : Mapping[str, tuple[nn.Module, bool]]
        Name -> (backbone, train mode) of each compared encoder.
    x : Tensor
        ``(N, 3, 256, 256)`` realized inputs on the encoders' device.

    Returns
    -------
    pd.DataFrame
        One row per encoder and block (1-based): ``patch_max_abs_diff``, ``cls_max_abs_diff``, ``bitwise_equal``.

    .. code-block:: python

        table = feature_equality(original, {"student (train mode)": (model.student["backbone"], True)}, x)
    """
    rows = []
    with precision_scope("fp32", x.device.type):
        ref_patch, ref_cls = _block_outputs(original, x, train=False)
        for name, (encoder, train) in encoders.items():
            patch, cls = _block_outputs(encoder, x, train)
            for block in range(ref_patch.shape[0]):
                rows.append({"encoder": name, "train_mode": train, "block": block + 1, "frames": int(x.shape[0]),
                             "patch_max_abs_diff": float((patch[block] - ref_patch[block]).abs().max()),
                             "cls_max_abs_diff": float((cls[block] - ref_cls[block]).abs().max()),
                             "bitwise_equal": bool(torch.equal(patch[block], ref_patch[block])
                                                   and torch.equal(cls[block], ref_cls[block]))})
    return pd.DataFrame(rows)


def expected_trainable(original: nn.Module, model_cfg: Mapping[str, Any]) -> set[str]:
    """The student's trainable parameter names derived from the Stage 5 rules and the checkpoint's own names.

    Rules: LoRA A/B on Q and V of blocks 0 to n-2; every parameter of the last block; every block's ``norm1`` and
    ``norm2``; the final ``norm``; the configured tokens; every DINO head parameter. Nothing else (patch embedding,
    mask token, the LoRA blocks' qkv/proj/MLP/LayerScale stay frozen).

    .. code-block:: python

        expected = expected_trainable(original, cfg["model"])
    """
    last = original.n_blocks - int(model_cfg["adapter"]["unfrozen_last_blocks"])
    names = {name for name, _ in original.named_parameters()}
    rules = [rf"blocks\.({'|'.join(str(k) for k in range(last, original.n_blocks))})\..+",
             r"blocks\.\d+\.norm[12]\.(weight|bias)", r"norm\.(weight|bias)",
             *(re.escape(t) for t in model_cfg["adapter"]["trainable_tokens"])]
    expected = {f"backbone.{n}" for n in names if any(re.fullmatch(rule, n) for rule in rules)}
    expected |= {f"backbone.blocks.{k}.attn.qkv.lora_{m}_{r}" for k in range(last) for m in "AB" for r in "qv"}
    head = ("mlp.0.weight", "mlp.0.bias", "mlp.2.weight", "mlp.2.bias", "mlp.4.weight", "mlp.4.bias",
            "last_layer.parametrizations.weight.original0", "last_layer.parametrizations.weight.original1")
    return expected | {f"dino_head.{n}" for n in head}


def category(name: str, trainable: bool, last_block: int) -> str:
    """The reporting group of one student parameter.

    .. code-block:: python

        category("backbone.blocks.3.attn.qkv.lora_B_q", True, 11)   # 'LoRA B (blocks 0-10)'
    """
    if not trainable:
        return "frozen (checkpoint)"
    if ".lora_A_" in name:
        return f"LoRA A (blocks 0-{last_block - 1})"
    if ".lora_B_" in name:
        return f"LoRA B (blocks 0-{last_block - 1})"
    if name == f"backbone.blocks.{last_block}.attn.qkv.bias":
        return f"block {last_block} qkv bias (all-zero bias mask)"
    if name.startswith(f"backbone.blocks.{last_block}."):
        return f"block {last_block} (other)"
    if re.fullmatch(r"backbone\.blocks\.\d+\.norm[12]\.(weight|bias)", name):
        return f"LayerNorms (blocks 0-{last_block - 1})"
    if name.startswith("backbone.norm."):
        return "final norm"
    if name.startswith("dino_head.last_layer."):
        return "DINO head prototypes"
    if name.startswith("dino_head."):
        return "DINO head MLP"
    return "CLS and storage tokens"


def parameter_table(original: nn.Module, model: SSLModel, optimizer: torch.optim.Optimizer,
                    model_cfg: Mapping[str, Any]) -> pd.DataFrame:
    """One row per student parameter and buffer: group, size, trainable vs the rule set, optimizer membership, and
    bit equality with the checkpoint (student and teacher) and between student and teacher.

    .. code-block:: python

        table = parameter_table(original, model, optimizer, cfg["model"])
    """
    checkpoint = dict(original.named_parameters()) | dict(original.named_buffers())
    teacher = dict(model.teacher.named_parameters()) | dict(model.teacher.named_buffers())
    member = {id(p): group["name"] for group in optimizer.param_groups for p in group["params"]}
    expected = expected_trainable(original, model_cfg)
    last_block = original.n_blocks - 1
    rows = []
    for kind, named in (("parameter", model.student.named_parameters()), ("buffer", model.student.named_buffers())):
        for name, tensor in named:
            base = checkpoint.get(name.removeprefix("backbone.")) if name.startswith("backbone.") else None
            trainable = kind == "parameter" and tensor.requires_grad
            rows.append({"name": name, "kind": kind,
                         "group": "buffer" if kind == "buffer" else category(name, trainable, last_block),
                         "shape": "x".join(map(str, tensor.shape)), "values": tensor.numel(), "trainable": trainable,
                         "expected_trainable": name in expected, "optimizer_group": member.get(id(tensor), ""),
                         "teacher_in_optimizer": id(teacher[name]) in member,
                         "teacher_requires_grad": bool(teacher[name].requires_grad),
                         "in_checkpoint": base is not None,
                         "student_equals_checkpoint": bool(torch.equal(tensor, base)) if base is not None else None,
                         "teacher_equals_checkpoint": (bool(torch.equal(teacher[name], base))
                                                       if base is not None else None),
                         "teacher_equals_student": bool(torch.equal(teacher[name], tensor))})
    return pd.DataFrame(rows)


def parameter_summary(table: pd.DataFrame) -> pd.DataFrame:
    """Tensors and values per group, with trainable, rule-set and optimizer counts.

    .. code-block:: python

        parameter_summary(table)
    """
    table = table.assign(in_optimizer=table["optimizer_group"] != "",
                         trainable_values=table["values"] * table["trainable"])
    return (table.groupby("group", sort=False)
            .agg(tensors=("name", "size"), values=("values", "sum"), trainable_tensors=("trainable", "sum"),
                 trainable_values=("trainable_values", "sum"), expected_trainable=("expected_trainable", "sum"),
                 in_optimizer=("in_optimizer", "sum"))
            .reset_index())


def optimizer_table(optimizer: torch.optim.Optimizer, model: SSLModel) -> pd.DataFrame:
    """AdamW groups: names, tensors, values and hyperparameters, plus whether the membership is exactly trainable.

    .. code-block:: python

        optimizer_table(optimizer, model)
    """
    names = {id(p): n for n, p in model.student.named_parameters()}
    rows = []
    for group in optimizer.param_groups:
        rows.append({"group": group["name"], "is_last_layer": group["is_last_layer"], "tensors": len(group["params"]),
                     "values": sum(p.numel() for p in group["params"]), "lr": group["lr"],
                     "betas": str(tuple(group["betas"])), "eps": group["eps"], "weight_decay": group["weight_decay"],
                     "names": ";".join(names.get(id(p), "<not a student parameter>") for p in group["params"]
                                       if group["is_last_layer"]) or "(all other trainable tensors)"})
    return pd.DataFrame(rows)


@torch.no_grad()
def lora_table(model: SSLModel) -> pd.DataFrame:
    """Initial LoRA state per block: B and the dense delta zero, A within the Kaiming-uniform bound, scale 1/32.

    .. code-block:: python

        lora_table(model)
    """
    rows = []
    for name, module in model.student["backbone"].named_modules():
        if isinstance(module, LoRAQKV):
            bound = 1.0 / math.sqrt(module.in_features)   # kaiming_uniform_(a=sqrt(5)): sqrt(6 / 6) / sqrt(fan_in)
            a = torch.cat((module.lora_A_q.detach().flatten(), module.lora_A_v.detach().flatten()))
            rows.append({"module": name, "rank": module.rank, "scaling": module.scaling,
                         "max_abs_B": float(torch.cat((module.lora_B_q.flatten(), module.lora_B_v.flatten()))
                                            .abs().max()),
                         "max_abs_delta_weight": float(module.delta_weight().abs().max()),
                         "max_abs_A_over_bound": float(a.abs().max() / bound),
                         "std_A_over_uniform_std": float(a.std() / (bound / math.sqrt(3))),
                         "bias_mask_all_zero": not bool(module.bias_mask.any())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# S5-02: the six cross-entropies and both KoLeo terms against an explicit float64 calculation
# ---------------------------------------------------------------------------------------------------------------------


def explicit_sinkhorn(logits: Tensor, teacher_temp: float, iterations: int = SINKHORN_ITERATIONS) -> Tensor:
    """Float64 Sinkhorn-Knopp of ``(N, K)`` logits: every row (sample) sums to 1, every prototype to N/K.

    .. code-block:: python

        targets = explicit_sinkhorn(terms["teacher_logits"].flatten(0, 1).double().cpu(), 0.05)
    """
    q = torch.exp(logits.double() / teacher_temp).T   # (K, N)
    n_prototypes, n_samples = q.shape
    q = q / q.sum()
    for _ in range(iterations):
        q = q / q.sum(dim=1, keepdim=True) / n_prototypes
        q = q / q.sum(dim=0, keepdim=True) / n_samples
    return (q * n_samples).T


def explicit_cross_entropy(student_logits: Tensor, targets: Tensor, student_temp: float) -> Tensor:
    """Float64 batch-mean ``-sum_k p_k log softmax(z / τ)_k`` of one (teacher slot, student slot) pair.

    .. code-block:: python

        ce = explicit_cross_entropy(z[1], p[0], 0.1)   # pair (0, 1)
    """
    z = student_logits.double() / student_temp
    log_softmax = z - torch.logsumexp(z, dim=-1, keepdim=True)
    return -(targets.double() * log_softmax).sum(dim=-1).mean()


def explicit_koleo(cls: Tensor, eps: float = 1e-8) -> tuple[Tensor, Tensor]:
    """Float64 KoLeo of one ``(B, D)`` batch: ``-mean_b log(|x̂_b − x̂_nn(b) + eps| + eps)`` over L2-normalized rows.

    The neighbor is the other row of the same batch with the largest inner product (DINOv3 ``KoLeoLoss``; its
    ``PairwiseDistance`` adds ``eps`` to the difference).

    Returns
    -------
    tuple[Tensor, Tensor]
        The loss and the neighbor index of each row.

    .. code-block:: python

        r0, neighbors = explicit_koleo(terms["student_cls"][0].double().cpu())
    """
    x = cls.double()
    x = x / x.norm(dim=-1, keepdim=True).clamp_min(eps)
    dots = x @ x.T
    dots.fill_diagonal_(-math.inf)
    neighbors = dots.argmax(dim=1)
    distances = (x - x[neighbors] + eps).norm(dim=-1)
    return -torch.log(distances + eps).mean(), neighbors


def reference_neighbors(cls: Tensor) -> Tensor:
    """The production neighbors: DINOv3 ``KoLeoLoss.pairwise_NNs_inner`` on the FP32 normalized batch.

    .. code-block:: python

        reference_neighbors(terms["student_cls"][0])
    """
    from dinov3.loss.koleo_loss import KoLeoLoss

    return KoLeoLoss().pairwise_NNs_inner(torch.nn.functional.normalize(cls.float(), eps=1e-8, p=2, dim=-1))


def _term(rows: list[dict[str, Any]], step: int, examples: int, term: str, production: float, explicit: float,
          tolerance: float, kind: str = "relative") -> None:
    """Append one compared term; a relative tolerance scales with the explicit value."""
    difference = abs(production - explicit)
    scale = abs(explicit) if kind == "relative" else 1.0
    rows.append({"step": step, "examples": examples, "term": term, "production": production, "explicit": explicit,
                 "abs_diff": difference, "rel_diff": difference / abs(explicit) if explicit else math.nan,
                 "tolerance": tolerance, "tolerance_kind": kind, "passed": difference <= tolerance * scale})


def loss_reproduction(model: SSLModel, batches: Mapping[int, QuartetBatch], teacher_temp: float, precision: str,
                      s: Settings) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The production loss terms of each batch against an explicit float64 calculation from the same tensors.

    For each batch: the FP32 Sinkhorn-Knopp targets against float64 targets from the same teacher logits; each pair
    cross-entropy (``loss_rel``), DINOv3's global and local terms, their 2:4 mean and the total (``einsum_rel``: DINOv3
    contracts B x 65,536 products per pair in one FP32 einsum) against float64 sums over :data:`PAIRS`; both KoLeo
    terms (``loss_rel``) and their neighbors against a float64 nearest-neighbor calculation. The mean over eight pairs
    including the diagonal (0,0) and (1,1) is recorded as a contrast that must differ by more than ``einsum_rel``.

    Returns
    -------
    terms : pd.DataFrame
        One row per (batch, term): production, explicit, differences, tolerance and ``passed``.
    pairs : pd.DataFrame
        One row per (batch, pair): the explicit cross-entropy and its production diagnostic, for the figure.

    .. code-block:: python

        terms, pairs = loss_reproduction(model, batches, values["teacher_temp"], "bf16", s)
    """
    rows: list[dict[str, Any]] = []
    pair_rows = []
    student_temp = model.dino_loss.student_temp
    for step, batch in batches.items():
        x = batch.x.to(next(model.parameters()).device)
        with torch.no_grad():
            total, terms = model.losses(x[:N_GLOBAL], x, teacher_temp, precision)
        n = int(x.shape[1])
        logits, probs = terms["teacher_logits"].cpu(), terms["teacher_probs"].cpu()
        targets = explicit_sinkhorn(logits.flatten(0, 1), teacher_temp).unflatten(0, (N_GLOBAL, n))
        _term(rows, step, n, "Sinkhorn-Knopp targets (max abs)", float((probs.double() - targets).abs().max()), 0.0,
              s.sinkhorn_abs, "absolute")
        _term(rows, step, n, "target row sums (max |sum - 1|)", float((probs.double().sum(-1) - 1).abs().max()), 0.0,
              s.sinkhorn_abs, "absolute")
        z = terms["student_logits"].cpu()
        explicit = {pair: explicit_cross_entropy(z[pair[1]], probs[pair[0]], student_temp) for pair in PAIRS}
        for i, pair in enumerate(PAIRS):
            value = float(explicit[pair])
            _term(rows, step, n, f"CE (teacher {pair[0]}, student {pair[1]})", float(terms["pair_ce"][i]), value,
                  s.loss_rel)
            pair_rows.append({"step": step, "examples": n, "teacher_slot": pair[0], "student_slot": pair[1],
                              "explicit": value, "production": float(terms["pair_ce"][i])})
        mean6 = float(sum(explicit.values()) / len(PAIRS))
        _term(rows, step, n, "DINOv3 global term: pairs (0,1), (1,0)", float(terms["dino_global"]),
              float((explicit[(0, 1)] + explicit[(1, 0)]) / 2), s.einsum_rel)
        _term(rows, step, n, "DINOv3 local term: pairs (0,2), (1,2), (0,3), (1,3)", float(terms["dino_local"]),
              float(sum(explicit[p] for p in PAIRS[2:]) / 4), s.einsum_rel)
        _term(rows, step, n, "DINO = mean of the six pairs", float(terms["dino"]), mean6, s.einsum_rel)
        koleo = []
        for slot in range(N_GLOBAL):
            value, neighbors = explicit_koleo(terms["student_cls"][slot].cpu())
            koleo.append(float(value))
            _term(rows, step, n, f"KoLeo R{slot} (student CLS, slot {slot})", float(terms[f"koleo_{slot}"]),
                  float(value), s.loss_rel)
            same = int((reference_neighbors(terms["student_cls"][slot].cpu()) == neighbors).sum())
            _term(rows, step, n, f"KoLeo R{slot} neighbors (rows differing from float64)", float(n - same), 0.0, 0.0,
                  "absolute")
        _term(rows, step, n, "total = DINO + 0.1 (R0 + R1)", float(total),
              mean6 + model.koleo_weight * sum(koleo), s.einsum_rel)
        with_diagonal = float(sum(explicit_cross_entropy(z[sl], probs[t], student_temp)
                                  for t in range(N_GLOBAL) for sl in range(4)) / 8)
        rows.append({"step": step, "examples": n, "term": "contrast: mean over 8 pairs incl. (0,0), (1,1)",
                     "production": float(terms["dino"]), "explicit": with_diagonal,
                     "abs_diff": abs(float(terms["dino"]) - with_diagonal),
                     "rel_diff": abs(float(terms["dino"]) - with_diagonal) / abs(with_diagonal),
                     "tolerance": s.einsum_rel, "tolerance_kind": "must exceed",
                     "passed": abs(float(terms["dino"]) - with_diagonal) > s.einsum_rel * abs(with_diagonal)})
    return pd.DataFrame(rows), pd.DataFrame(pair_rows)


# ---------------------------------------------------------------------------------------------------------------------
# S5-03: a permitted update with its post-step EMA, a skipped update, and the schedules
# ---------------------------------------------------------------------------------------------------------------------


def make_trainer(cfg: Mapping[str, Any], model: SSLModel, total_steps: int, s: Settings,
                 precision: str) -> SSLTrainer:
    """A trainer over the production schedules with its clock set to the check's update index (disposable state).

    .. code-block:: python

        trainer = make_trainer(cfg, model, 500, s, "bf16")
    """
    schedules = build_schedules(cfg["model"], total_steps, s.batch_size)
    trainer = SSLTrainer(model, build_optimizer(model, cfg["model"]["optim"]), schedules, precision=precision,
                         clip_grad=s.clip_grad)
    trainer.update_index = s.update_index
    return trainer


def _relative(change: Tensor, reference: Tensor) -> float:
    """``|change| / |reference|`` (Frobenius), or ``|change|`` for an all-zero reference (e.g. LoRA B at init)."""
    scale = float(reference.norm())
    return float(change.norm()) / scale if scale > 0 else float(change.norm())


def _snapshot(module: nn.Module) -> dict[str, Tensor]:
    return {name: p.detach().clone() for name, p in module.named_parameters()}


def _optimizer_state(optimizer: torch.optim.Optimizer) -> dict[int, dict[str, Tensor]]:
    return {i: {k: v.detach().clone() for k, v in state.items()}
            for i, state in optimizer.state_dict()["state"].items()}


def _qkv_probe(model: SSLModel, tokens: Tensor) -> Tensor:
    """Block 0's fused QKV output (a LoRA block) on fixed tokens, FP32 with TF32 off."""
    with torch.no_grad(), precision_scope("fp32", tokens.device.type):
        return model.student["backbone"].blocks[0].attn.qkv(tokens)


def permitted_update(trainer: SSLTrainer, batch: QuartetBatch, original: nn.Module,
                     target_tolerance: float) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """One update at the trainer's clock, measured tensor by tensor.

    Expected: frozen tensors without gradient and bit-identical to the checkpoint in student and teacher; LoRA A and
    the masked block-11 qkv bias with an exactly zero gradient and unchanged; every other trainable tensor with a
    nonzero gradient and changed; the teacher without gradients and equal to ``m T + (1 − m) S`` of the **post-step**
    student (within FP32 rounding, :data:`EMA_ROUNDING`), not of the pre-step one; this update's targets equal, within
    ``target_tolerance``, to those recomputed by the saved pre-step teacher; the K slice of a LoRA block's fused QKV
    bit-identical while Q and V change; the clock advanced by one.

    Returns
    -------
    tensors : pd.DataFrame
        One row per student parameter: group, gradient, student/teacher change and EMA errors.
    checks : pd.DataFrame
        One row per expectation: observed value and ``passed``.
    metrics : dict[str, Any]
        The update's logged scalars.

    .. code-block:: python

        tensors, checks, metrics = permitted_update(trainer, batches[0], original, s.sinkhorn_abs)
    """
    model, device = trainer.model, trainer.device
    clock, values = trainer.update_index, trainer.values()
    m = values["momentum"]
    student_before, teacher_before = _snapshot(model.student), _snapshot(model.teacher)
    saved_teacher = copy.deepcopy(model.teacher)
    tokens = torch.randn(2, 1 + 4 + PATCH_GRID[0] * PATCH_GRID[1], original.embed_dim,
                         generator=torch.Generator().manual_seed(0)).to(device)
    qkv_before = _qkv_probe(model, tokens)
    original_digest = state_digest(original)

    result = trainer.step(batch)

    qkv_after = _qkv_probe(model, tokens)
    student, teacher = dict(model.student.named_parameters()), dict(model.teacher.named_parameters())
    checkpoint = dict(original.named_parameters())
    x = batch.x.to(device)
    pre = teacher_targets(saved_teacher, x[:N_GLOBAL], values["teacher_temp"], model.dino_loss, trainer.precision)
    post = teacher_targets(model.teacher, x[:N_GLOBAL], values["teacher_temp"], model.dino_loss, trainer.precision)
    last_block = original.n_blocks - 1
    rows = []
    for name, p in student.items():
        s0, s1, t0, t1 = (student_before[name].double(), p.detach().double(), teacher_before[name].double(),
                          teacher[name].detach().double())
        expected_post = m * t0 + (1 - m) * s1
        expected_pre = m * t0 + (1 - m) * s0
        ulp_scale = (m * t0).abs() + ((1 - m) * s1).abs()
        base = checkpoint.get(name.removeprefix("backbone.")) if name.startswith("backbone.") else None
        rows.append({"name": name, "group": category(name, p.requires_grad, last_block), "values": p.numel(),
                     "trainable": p.requires_grad, "has_grad": p.grad is not None,
                     "grad_norm": float(p.grad.double().norm()) if p.grad is not None else math.nan,
                     "grad_zero": bool(p.grad is None or not p.grad.any()),
                     "student_changed": not torch.equal(p.detach(), student_before[name]),
                     "student_rel_change": _relative(s1 - s0, s0),
                     "teacher_changed": not torch.equal(teacher[name].detach(), teacher_before[name]),
                     "teacher_rel_change": _relative(t1 - t0, t0),
                     "teacher_grad": teacher[name].grad is not None,
                     "ema_post_max_abs_err": float((t1 - expected_post).abs().max()) if p.requires_grad else math.nan,
                     "ema_pre_max_abs_err": float((t1 - expected_pre).abs().max()) if p.requires_grad else math.nan,
                     "ema_post_within_rounding": bool(((t1 - expected_post).abs() <= EMA_ROUNDING * ulp_scale).all())
                     if p.requires_grad else None,
                     "ema_pre_outside_rounding": int(((t1 - expected_pre).abs() > EMA_ROUNDING * ulp_scale).sum())
                     if p.requires_grad else 0,
                     "student_equals_checkpoint": bool(torch.equal(p.detach(), base)) if base is not None else None,
                     "teacher_equals_checkpoint": bool(torch.equal(teacher[name].detach(), base))
                     if base is not None else None})
    tensors = pd.DataFrame(rows)

    frozen = tensors[~tensors["trainable"]]
    zero = tensors[tensors["group"].str.startswith(("LoRA A", f"block {last_block} qkv bias"))]
    moving = tensors[tensors["trainable"] & ~tensors.index.isin(zero.index)]
    q0, k0, v0 = qkv_before.chunk(3, dim=-1)
    q1, k1, v1 = qkv_after.chunk(3, dim=-1)
    lora0 = model.student["backbone"].blocks[0].attn.qkv
    lrs = {group["name"]: group["lr"] for group in trainer.optimizer.param_groups}
    target_pre = float((pre["probs"] - result.terms["teacher_probs"]).abs().max())
    target_post = float((post["probs"] - result.terms["teacher_probs"]).abs().max())
    checks = [
        ("update applied; clock advanced by one", f"applied {result.applied}, clock {clock} -> {trainer.update_index}",
         result.applied and trainer.update_index == clock + 1),
        ("schedule values of the clock used (LR > 0, prototype LR > 0, momentum < 1)",
         (f"LR {lrs['student']:.6g}, prototype LR {lrs['dino_head.last_layer']:.6g}, momentum {m:.6f}, teacher "
         f"temperature {values['teacher_temp']:.5f}"),
         lrs["student"] == values["lr"] > 0 and lrs["dino_head.last_layer"] == values["last_layer_lr"] > 0 and m < 1),
        ("loss, gradient norms and diagnostics finite", result.metrics["non_finite"] or "all finite",
         not result.metrics["non_finite"]),
        ("frozen tensors: no gradient, bit-identical to the checkpoint in student and teacher",
         (f"{len(frozen)} tensors; with grad {int(frozen['has_grad'].sum())}; student equal "
          f"{int(frozen['student_equals_checkpoint'].sum())}; teacher equal "
          f"{int(frozen['teacher_equals_checkpoint'].sum())}"),
         len(frozen) > 0 and not frozen["has_grad"].any() and frozen["student_equals_checkpoint"].all()
         and frozen["teacher_equals_checkpoint"].all()),
        ("LoRA A (B was 0) and the masked block-11 qkv bias: gradient exactly 0, unchanged",
         f"{len(zero)} tensors; zero grad {int(zero['grad_zero'].sum())}; changed {int(zero['student_changed'].sum())}",
         len(zero) == 2 * last_block + 1 and zero["grad_zero"].all() and not zero["student_changed"].any()),
        ("every other trainable tensor: nonzero gradient, changed in student and teacher",
         (f"{len(moving)} tensors; nonzero grad {int((~moving['grad_zero']).sum())}; student changed "
         f"{int(moving['student_changed'].sum())}; teacher changed {int(moving['teacher_changed'].sum())}"),
         (~moving["grad_zero"] & moving["student_changed"] & moving["teacher_changed"]).all()),
        ("teacher: no gradients; EMA of the post-step student within FP32 rounding on every trainable tensor",
         (f"teacher grads {int(tensors['teacher_grad'].sum())}; within rounding "
          f"{int(tensors['ema_post_within_rounding'].fillna(False).astype(bool).sum())}/"
          f"{int(tensors['trainable'].sum())}; max abs err {tensors['ema_post_max_abs_err'].max():.3g}"),
         not tensors["teacher_grad"].any() and tensors.loc[tensors["trainable"], "ema_post_within_rounding"].all()),
        ("EMA timing: the EMA of the pre-step student leaves the FP32 rounding bound on every changed tensor",
         (f"changed tensors with elements outside the bound: {int((moving['ema_pre_outside_rounding'] > 0).sum())}/"
          f"{len(moving)} (fewest elements {int(moving['ema_pre_outside_rounding'].min())}); max abs err post "
          f"{moving['ema_post_max_abs_err'].max():.3g}, pre {moving['ema_pre_max_abs_err'].max():.3g}"),
         len(moving) > 0 and bool((moving["ema_pre_outside_rounding"] > 0).all())),
        ("targets detached and from the pre-step teacher",
         (f"requires_grad {result.terms['teacher_probs'].requires_grad}; max |targets - pre-step teacher| "
         f"{target_pre:.3g}; vs post-step teacher {target_post:.3g}"),
         not result.terms["teacher_probs"].requires_grad and result.terms["teacher_probs"].grad_fn is None
         and target_pre <= target_tolerance),
        ("LoRA block 0 fused QKV on fixed tokens: K slice bit-identical, Q and V changed",
         (f"K equal {torch.equal(k0, k1)}; max |dQ| {float((q1 - q0).abs().max()):.3g}; max |dV| "
         f"{float((v1 - v0).abs().max()):.3g}; delta K rows zero {not lora0.delta_weight()[384:768].any()}"),
         torch.equal(k0, k1) and bool((q1 != q0).any()) and bool((v1 != v0).any())
         and not lora0.delta_weight()[384:768].any()),
        ("named frozen tensors bit-identical: patch_embed.proj.weight, blocks.0.attn.qkv.weight",
         ", ".join(f"{n}: {torch.equal(student['backbone.' + n].detach(), checkpoint[n])}"
                   for n in ("patch_embed.proj.weight", "blocks.0.attn.qkv.weight")),
         all(torch.equal(student["backbone." + n].detach(), checkpoint[n])
             for n in ("patch_embed.proj.weight", "blocks.0.attn.qkv.weight"))),
        ("AdamW state exactly for the trainable tensors",
         f"{len(trainer.optimizer.state)} states for {int(tensors['trainable'].sum())} trainable tensors",
         len(trainer.optimizer.state) == int(tensors["trainable"].sum())),
        ("original backbone unchanged", f"state SHA-256 {state_digest(original)[:16]}",
         state_digest(original) == original_digest),
    ]
    table = pd.DataFrame(checks, columns=["check", "observed", "passed"])
    return tensors, table, result.metrics | {"attempt": "permitted"}


def skipped_update(trainer: SSLTrainer, batch: QuartetBatch) -> tuple[pd.DataFrame, dict[str, Any]]:
    """An update made non-finite by a NaN injected into the student head's output: nothing may change.

    .. code-block:: python

        checks, metrics = skipped_update(trainer, batches[49])
    """
    model = trainer.model
    clock = trainer.update_index
    student_before, teacher_before = _snapshot(model.student), _snapshot(model.teacher)
    state_before = _optimizer_state(trainer.optimizer)
    handle = model.student["dino_head"].register_forward_hook(lambda module, inputs, output: output * math.nan)
    try:
        result = trainer.step(batch)
    finally:
        handle.remove()
    state_after = _optimizer_state(trainer.optimizer)
    student_same = sum(torch.equal(p.detach(), student_before[n]) for n, p in model.student.named_parameters())
    teacher_same = sum(torch.equal(p.detach(), teacher_before[n]) for n, p in model.teacher.named_parameters())
    state_same = state_before.keys() == state_after.keys() and all(
        all(torch.equal(state_before[i][k], state_after[i][k]) for k in state_before[i]) for i in state_before)
    grads = sum(p.grad is not None for p in model.student.parameters())
    checks = [
        ("update reported as skipped, naming the non-finite values", (f"applied {result.applied}; non-finite: "
         f"{result.metrics['non_finite']}"), not result.applied and bool(result.metrics["non_finite"])),
        ("schedule clock unchanged", f"{clock} -> {trainer.update_index}", trainer.update_index == clock),
        ("student tensors bit-identical", f"{student_same}/{len(student_before)}", student_same == len(student_before)),
        ("teacher tensors bit-identical (no EMA)", f"{teacher_same}/{len(teacher_before)}",
         teacher_same == len(teacher_before)),
        ("AdamW state bit-identical", f"{len(state_after)} states, equal {state_same}", state_same),
        ("gradients cleared", f"{grads} student tensors hold a gradient", grads == 0),
    ]
    return pd.DataFrame(checks, columns=["check", "observed", "passed"]), result.metrics | {"attempt": "skipped (NaN)"}


def _reference_scheduler() -> Any:
    """DINOv3's ``CosineScheduler`` class, loaded from its file (it imports only numpy and logging)."""
    spec = importlib.util.spec_from_file_location("dinov3_cosine_lr_scheduler", REFERENCE_SCHEDULER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.CosineScheduler


def schedule_checks(cfg: Mapping[str, Any], schedules: Mapping[str, np.ndarray], total_steps: int,
                    s: Settings) -> pd.DataFrame:
    """The archived schedule arrays: lengths, transitions and endpoints, and equality with DINOv3's CosineScheduler.

    .. code-block:: python

        table = schedule_checks(cfg, schedules, 500, s)
    """
    steps = schedule_steps(cfg["model"], total_steps)
    lr, last, temp, mom = (schedules[k] for k in SCHEDULES)
    optim, ssl = cfg["model"]["optim"], cfg["model"]["ssl"]
    peak, warm, freeze, temp_warm = peak_lr(optim, s.batch_size), steps["lr_warmup"], steps["prototype_freeze"], \
        steps["teacher_temp_warmup"]
    cosine = _reference_scheduler()
    reference_lr = cosine(peak, float(optim["min_lr"]), total_steps, warmup_iters=warm).schedule
    reference_last = reference_lr.copy()
    reference_last[:freeze] = 0
    reference_temp = [cosine(ssl["teacher_temp"][1], ssl["teacher_temp"][1], temp_warm, warmup_iters=temp_warm,
                             start_warmup_value=ssl["teacher_temp"][0])[i] for i in range(total_steps)]
    reference_mom = cosine(ssl["momentum_teacher"][0], ssl["momentum_teacher"][1], total_steps).schedule
    rows = [
        ("horizon S (updates)", total_steps, f"{s.epochs} epochs x {total_steps // s.epochs} updates",
         all(len(schedules[k]) == total_steps for k in SCHEDULES)),
        ("LR warm-up / prototype freeze / teacher-temperature warm-up (updates)", f"{warm} / {freeze} / {temp_warm}",
         "round(0.05 S) / round(0.015 S) / round(0.15 S)", (warm, freeze, temp_warm) == (round(0.05 * total_steps),
                                                                                         round(0.015 * total_steps),
                                                                                         round(0.15 * total_steps))),
        ("LR: first, end of warm-up, last", f"{lr[0]:.4g}, {lr[warm - 1]:.6g}, {lr[-1]:.4g}",
         f"0, peak {peak:.6g} = 1e-3 sqrt({s.batch_size}/1024), -> 1e-6",
         lr[0] == 0 and math.isclose(lr[warm - 1], peak) and float(optim["min_lr"]) <= lr[-1] < 1.01e-6),
        ("prototype LR: zero for the freeze, then the LR", (f"zero for updates 0-{freeze - 1}; update {freeze}: "
         f"{last[freeze]:.4g}"), "last_layer_lr[:freeze] = 0, else lr",
         not last[:freeze].any() and np.array_equal(last[freeze:], lr[freeze:]) and last[freeze] > 0),
        ("teacher temperature: first, end of warm-up, last", (f"{temp[0]:.4g}, {temp[temp_warm - 1]:.4g}, "
         f"{temp[-1]:.4g}"), "0.04 -> 0.07 linear, then 0.07",
         temp[0] == 0.04 and temp[temp_warm - 1] == 0.07 and (temp[temp_warm:] == 0.07).all()),
        ("EMA momentum: first, last; nondecreasing", f"{mom[0]:.6f}, {mom[-1]:.8f}", "cosine 0.994 -> 1",
         mom[0] == 0.994 and mom[-1] < 1 and (np.diff(mom) >= 0).all()),
        ("bitwise equal to DINOv3 CosineScheduler (LR, prototype LR, teacher temperature, momentum)",
         ", ".join(str(bool(np.array_equal(a, b))) for a, b in ((lr, reference_lr), (last, reference_last),
                                                                (temp, np.asarray(reference_temp)),
                                                                (mom, reference_mom))),
         "True, True, True, True",
         all(np.array_equal(a, b) for a, b in ((lr, reference_lr), (last, reference_last),
                                               (temp, np.asarray(reference_temp)), (mom, reference_mom)))),
        ("check update index", s.update_index, "LR > 0, prototype LR > 0, momentum < 1",
         lr[s.update_index] > 0 and last[s.update_index] > 0 and mom[s.update_index] < 1),
    ]
    return pd.DataFrame(rows, columns=["check", "observed", "expected", "passed"])


def save_schedules(schedules: Mapping[str, np.ndarray], stage_dir: Path) -> Path:
    """Archive the full float64 schedule arrays as ``ssl_schedules.parquet``.

    .. code-block:: python

        save_schedules(schedules, STAGE_DIR)
    """
    path = stage_dir / "ssl_schedules.parquet"
    stage_dir.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    schedule_table(schedules).to_parquet(temporary, index=False, compression="zstd")
    temporary.replace(path)
    return path


# ---------------------------------------------------------------------------------------------------------------------
# Preflight: production step time and memory on disposable state (informational; the agent pins the settings)
# ---------------------------------------------------------------------------------------------------------------------


def preflight(cfg: Mapping[str, Any], sampler: QuartetSampler, total_steps: int, s: Settings,
              device: torch.device) -> pd.DataFrame:
    """Time realized batches (cold and warm stack cache, one process) and production updates, and record peak memory.

    The first update is a warm-up and is excluded from the update time. Every model and batch here is disposable.

    .. code-block:: python

        table = preflight(cfg, sampler, 500, s, torch.device("cuda"))
    """
    precision = training_precision(s, device)
    rows, batches = [], []
    for step in range(s.preflight_updates):
        started = time.perf_counter()
        batches.append(sampler.batch(step))
        cold = time.perf_counter() - started
        started = time.perf_counter()
        sampler.batch(step)
        rows.append({"phase": "data (one process)", "step": step, "seconds": cold, "warm_seconds":
                     time.perf_counter() - started})
    model, _ = build_ssl_model(cfg, s.seed, device)
    trainer = make_trainer(cfg, model, total_steps, s, precision)
    trainer.update_index = 0
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    for step, batch in enumerate(batches):
        started = time.perf_counter()
        result = trainer.step(batch)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        rows.append({"phase": "SSL update" + (" (warm-up)" if step == 0 else ""), "step": step,
                     "seconds": time.perf_counter() - started, "applied": result.applied,
                     "loss": result.metrics["loss"], "teacher_entropy": result.metrics["teacher_entropy"]})
    table = pd.DataFrame(rows)
    timed = table[table["phase"] == "SSL update"]
    data = table[table["phase"] == "data (one process)"]
    summary = {"phase": "summary", "device": str(device), "precision": precision, "microbatch": s.batch_size,
               "accumulation": 1, "updates_timed": len(timed), "seconds_per_update": float(timed["seconds"].mean()),
               "data_seconds_cold": float(data["seconds"].mean()),
               "data_seconds_warm": float(data["warm_seconds"].mean()),
               "workers_to_match_warm": math.ceil(float(data["warm_seconds"].mean()) / float(timed["seconds"].mean())),
               "workers_to_match_cold": math.ceil(float(data["seconds"].mean()) / float(timed["seconds"].mean())),
               "parameters_student_teacher": sum(p.numel() for p in model.parameters())}
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        summary |= {"gpu": props.name, "gpu_total_gb": props.total_memory / 1e9,
                    "peak_allocated_gb": torch.cuda.max_memory_allocated(device) / 1e9,
                    "peak_reserved_gb": torch.cuda.max_memory_reserved(device) / 1e9}
    return pd.concat([table, pd.DataFrame([summary])], ignore_index=True)


# ---------------------------------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------------------------------


def schedule_figure(schedules: Mapping[str, np.ndarray], cfg: Mapping[str, Any], s: Settings, figures: Path) -> Path:
    """The four schedules over the horizon, with their transitions and the check's update index marked.

    .. code-block:: python

        schedule_figure(schedules, cfg, s, FIGURES)
    """
    total = len(schedules["lr"])
    steps = schedule_steps(cfg["model"], total)
    fig, axes = _canvas(1, 3, width=3.6, height=2.8)
    update = np.arange(total)
    axes[0, 0].plot(update, schedules["lr"], color=BLUE, label="LR (student)")
    axes[0, 0].plot(update, schedules["last_layer_lr"], color=ORANGE, linestyle="--", label="LR (prototypes)")
    axes[0, 1].plot(update, schedules["teacher_temp"], color=GREEN, label="teacher temperature")
    axes[0, 2].plot(update, schedules["momentum"], color=VERMILLION, label="EMA momentum")
    marks = {"LR warm-up end": steps["lr_warmup"], "prototype freeze end": steps["prototype_freeze"],
             "temperature warm-up end": steps["teacher_temp_warmup"], f"check update {s.update_index}": s.update_index}
    for ax, ylabel in zip(axes[0], ("learning rate", "teacher temperature", "momentum m"), strict=True):
        for i, (label, at) in enumerate(marks.items()):
            ax.axvline(at, color="0.6", linewidth=0.8, linestyle=(":", "-.", "--", "-")[i], label=label)
        ax.set_xlabel("successful SSL update")
        ax.set_ylabel(ylabel)
        ax.legend(fontsize=6)
    fig.suptitle(f"train · paired arms · seed {s.seed} · SSL schedules over S = {total} updates (full arrays: "
                 "ssl_schedules.parquet)", fontsize=9)
    display = sorted({0, *marks.values(), *(v - 1 for v in marks.values() if v > 0), total - 1,
                      *range(0, total, 25)})
    records = [{"update": int(i), **{k: float(schedules[k][i]) for k in SCHEDULES}} for i in display]
    return _save(fig, records, f"train_paired_seed{s.seed}_ssl_schedules_aggregate", figures)


def _short_term(term: str) -> str:
    """Tick label of a compared loss term, e.g. ``CE (0,1)``, ``DINOv3 local``, ``KoLeo R0``."""
    if match := re.fullmatch(r"CE \(teacher (\d), student (\d)\)", term):
        return f"CE ({match[1]},{match[2]})"
    return {"DINO = mean of the six pairs": "DINO (6-pair mean)",
            "total = DINO + 0.1 (R0 + R1)": "total"}.get(term, " ".join(term.split()[:2]).removesuffix(":"))


def loss_figure(terms: pd.DataFrame, pairs: pd.DataFrame, s: Settings, figures: Path) -> Path:
    """Left: the six pair cross-entropies of each batch (explicit float64 bars, production markers). Right: relative
    difference of every compared term from the explicit value, with the tolerance.

    .. code-block:: python

        loss_figure(terms, pairs, s, FIGURES)
    """
    fig, axes = _canvas(1, 2, width=4.6, height=3.0)
    labels = [f"({t},{st})" for t, st in PAIRS]
    width = 0.8 / max(1, pairs["step"].nunique())
    for i, (step, group) in enumerate(pairs.groupby("step")):
        offset = np.arange(len(PAIRS)) + (i - 0.5) * width
        axes[0, 0].bar(offset, group["explicit"], width=width, color=(BLUE, ORANGE)[i % 2], alpha=0.6,
                       label=f"step {step} ({group['examples'].iloc[0]} examples), float64")
        axes[0, 0].plot(offset, group["production"], "k_", markersize=10, label="production FP32" if i == 0 else None)
    low = pairs[["explicit", "production"]].min().min()
    axes[0, 0].set_ylim(low - 0.05 * abs(low), pairs[["explicit", "production"]].max().max() * 1.01)
    axes[0, 0].set_xticks(range(len(PAIRS)), labels)
    axes[0, 0].set_xlabel("(teacher slot, student slot)")
    axes[0, 0].set_ylabel("cross-entropy (nats)")
    axes[0, 0].legend(fontsize=6)
    compared = terms[terms["tolerance_kind"] == "relative"].reset_index(drop=True)
    floor = 1e-12
    for i, (step, group) in enumerate(compared.groupby("step")):
        axes[0, 1].scatter(group.index, group["rel_diff"].clip(lower=floor), color=(BLUE, ORANGE)[i % 2],
                           marker=("o", "s")[i % 2], label=f"step {step}")
    axes[0, 1].axhline(s.loss_rel, color=VERMILLION, linestyle="--", label=f"tolerance {s.loss_rel:g} (pairs, KoLeo)")
    axes[0, 1].axhline(s.einsum_rel, color=VERMILLION, linestyle=":",
                       label=f"tolerance {s.einsum_rel:g} (DINOv3 einsum terms)")
    axes[0, 1].set_yscale("log")
    axes[0, 1].set_xticks(compared.index, [_short_term(t) for t in compared["term"]], rotation=90, fontsize=6)
    axes[0, 1].set_ylabel(f"relative difference (floor {floor:g})")
    axes[0, 1].legend(fontsize=6)
    fig.suptitle(f"train · {s.arm} · seed {s.seed} · SSL loss terms vs explicit float64", fontsize=9)
    columns = ["step", "examples", "term", "production", "explicit", "rel_diff", "tolerance"]
    records = compared[columns].to_dict("records")
    return _save(fig, records, f"train_{s.arm}_seed{s.seed}_step{'-'.join(map(str, s.steps))}_loss_terms", figures)


def update_figure(tensors: pd.DataFrame, s: Settings, figures: Path) -> Path:
    """Per parameter group: relative change of student and teacher in the permitted update, and the teacher's largest
    deviation from the EMA of the post-step vs the pre-step student. Exact zeros are drawn at the floor and labeled.

    .. code-block:: python

        update_figure(tensors, s, FIGURES)
    """
    floor = 1e-12
    grouped = (tensors.groupby("group", sort=False)
               .agg(tensors=("name", "size"), student_rel_change=("student_rel_change", "max"),
                    teacher_rel_change=("teacher_rel_change", "max"), ema_post=("ema_post_max_abs_err", "max"),
                    ema_pre=("ema_pre_max_abs_err", "max"))
               .reset_index())
    fig, axes = _canvas(1, 2, width=4.8, height=4.4)
    x = np.arange(len(grouped))
    for ax, (left, right), titles in ((axes[0, 0], ("student_rel_change", "teacher_rel_change"),
                                       ("student |ΔS|/|S|", "teacher |ΔT|/|T|")),
                                      (axes[0, 1], ("ema_post", "ema_pre"),
                                       ("|T − EMA(post-step S)|", "|T − EMA(pre-step S)|"))):
        for j, (column, label, color) in enumerate(zip((left, right), titles, (BLUE, ORANGE), strict=True)):
            values = grouped[column].fillna(0.0)
            ax.bar(x + (j - 0.5) * 0.4, values.clip(lower=floor), width=0.4, color=color, label=label)
            for xi, value in zip(x, values, strict=True):
                if value == 0:
                    ax.text(xi + (j - 0.5) * 0.4, floor * 2, "0", ha="center", fontsize=5)
        ax.set_yscale("log")
        ax.set_ylim(top=ax.get_ylim()[1] * 1e3)   # headroom for the legend
        ax.set_xticks(x, [f"{g} ({n})" for g, n in zip(grouped["group"], grouped["tensors"], strict=True)],
                      rotation=90, fontsize=6)
        ax.legend(fontsize=6, loc="upper left")
    axes[0, 0].set_ylabel(f"largest relative change\n(floor {floor:g})")
    axes[0, 1].set_ylabel(f"largest |EMA deviation|\n(floor {floor:g})")
    axes[0, 0].set_title("LoRA B starts at 0: its change is absolute", fontsize=7)
    axes[0, 1].set_title("teacher vs EMA of the post-step and of the pre-step student", fontsize=7)
    fig.suptitle(f"train · {s.arm} · seed {s.seed} · update {s.update_index} (disposable): changes and EMA timing",
                 fontsize=9)
    return _save(fig, grouped.to_dict("records"), f"train_{s.arm}_seed{s.seed}_update{s.update_index}_parameter_update",
                 figures)


# ---------------------------------------------------------------------------------------------------------------------
# Check rows and report
# ---------------------------------------------------------------------------------------------------------------------


def _status(ok: bool, device: torch.device) -> str:
    """PASS/FAIL on CUDA; PENDING on any other device (the stage requires the GPU run)."""
    if device.type != "cuda":
        return "PENDING"
    return "PASS" if ok else "FAIL"


def s5_01_row(determinism: pd.DataFrame, features: pd.DataFrame, parameters: pd.DataFrame, optimizer: pd.DataFrame,
              lora: pd.DataFrame, reload_equal: bool, device: torch.device, stage_dir: Path) -> CheckRow:
    """S5-01: step-zero feature equality, the named trainable set, frozen tensors and deterministic positions after
    reload.

    .. code-block:: python

        row = s5_01_row(determinism, features, parameters, optimizer_groups, lora, reload_equal, device, STAGE_DIR)
    """
    checked = determinism[determinism["role"] == "checked"]
    control = determinism[determinism["role"] == "informational"]
    params = parameters[parameters["kind"] == "parameter"]
    trainable, expected = set(params.loc[params["trainable"], "name"]), set(params.loc[params["expected_trainable"],
                                                                                       "name"])
    in_optimizer = params["optimizer_group"] != ""
    backbone_values = int(params.loc[params["trainable"] & params["name"].str.startswith("backbone."), "values"].sum())
    head_values = int(params.loc[params["trainable"] & params["name"].str.startswith("dino_head."), "values"].sum())
    with_checkpoint = parameters[parameters["in_checkpoint"]]
    last = optimizer.loc[optimizer["is_last_layer"], "names"].iloc[0].split(";")
    ok = (checked["passed"].all() and len(checked) >= 5 and features["bitwise_equal"].all()
          and trainable == expected and (in_optimizer == params["trainable"]).all()
          and not params["teacher_in_optimizer"].any() and not params["teacher_requires_grad"].any()
          and sorted(last) == ["dino_head.last_layer.parametrizations.weight.original0",
                               "dino_head.last_layer.parametrizations.weight.original1"]
          and with_checkpoint["student_equals_checkpoint"].all() and with_checkpoint["teacher_equals_checkpoint"].all()
          and parameters["teacher_equals_student"].all() and (lora["max_abs_B"] == 0).all()
          and (lora["max_abs_delta_weight"] == 0).all() and (lora["scaling"] == 1 / 32).all()
          and lora["bias_mask_all_zero"].all() and reload_equal)
    expected_text = ("Original, initial student (train and eval mode) and initial teacher, and a reloaded copy, give "
                     "bit-identical normalized patch tokens and CLS at all 12 blocks on real inputs (FP32, TF32 off); "
                     "RoPE rescale/shift/jitter None and identical train/eval/repeated grids in every encoder and "
                     "after a reload into a model holding the hub default; dropout and drop-path 0; trainable set = "
                     "the rule set (LoRA Q/V of blocks 0-10, block 11, all LayerNorms, final norm, CLS and storage "
                     "tokens, DINO head); AdamW holds exactly the trainable student tensors, prototypes in their own "
                     "group; every checkpoint tensor (and the all-zero bias masks) bit-identical in student and "
                     "teacher; LoRA B = 0, delta 0, scale 1/32")
    observed = (f"encoders checked {int(checked['passed'].sum())}/{len(checked)} (hub default rescale_coords "
                f"{control['rescale_coords'].iloc[0]}; augmented control repeats equal: "
                f"{control['train_repeat_equal'].iloc[1]}); step-zero blocks bitwise equal "
                f"{int(features['bitwise_equal'].sum())}/{len(features)} (max |Δ| "
                f"{features[['patch_max_abs_diff', 'cls_max_abs_diff']].max().max():.3g}); trainable tensors "
                f"{len(trainable)} = rule set {len(expected)}: {trainable == expected}; trainable values backbone "
                f"{backbone_values:,}, head {head_values:,}; optimizer membership exact "
                f"{bool((in_optimizer == params['trainable']).all())}; checkpoint tensors equal student "
                f"{int(with_checkpoint['student_equals_checkpoint'].sum())}/{len(with_checkpoint)}, teacher "
                f"{int(with_checkpoint['teacher_equals_checkpoint'].sum())}/{len(with_checkpoint)}; LoRA blocks "
                f"{len(lora)} with B = 0 and delta 0: {bool((lora['max_abs_delta_weight'] == 0).all())}; reloaded "
                f"state bit-identical {reload_equal}")
    names = ("determinism", "step0_features", "parameters", "parameter_summary", "optimizer_groups", "lora_init")
    return CheckRow("S5-01", _status(ok, device), expected_text, observed,
                    evidence=[str(stage_dir / f"{n}.csv") for n in names],
                    notes="" if device.type == "cuda" else f"run on {device}; the stage requires the GPU run")


def s5_02_row(terms: pd.DataFrame, inputs: pd.DataFrame, s: Settings, device: torch.device,
              stage_dir: Path) -> CheckRow:
    """S5-02: the six cross-entropies and both KoLeo terms reproduced on identified inputs.

    .. code-block:: python

        row = s5_02_row(terms, inputs, s, device, STAGE_DIR)
    """
    ok = bool(terms["passed"].all()) and set(terms["step"]) == set(s.steps)
    per_batch = ", ".join(f"step {step} ({int(g['examples'].iloc[0])} examples): {int(g['passed'].sum())}/{len(g)}"
                          for step, g in terms.groupby("step"))
    compared = terms[terms["tolerance_kind"] == "relative"]
    expected = (f"On real {s.arm} batches (steps {', '.join(map(str, s.steps))}, every input identified by logical ID, "
                f"view ID and SHA-256): FP32 Sinkhorn-Knopp targets within {s.sinkhorn_abs:g} of float64 from the same "
                "logits; each of the six (teacher, student) cross-entropies (0,1), (1,0), (0,2), (1,2), (0,3), (1,3), "
                f"R0 and R1 within {s.loss_rel:g} relative of float64; DINOv3's global and local terms, their mean "
                f"and the total = mean + 0.1 (R0 + R1) within {s.einsum_rel:g}; identical KoLeo neighbors; the 8-pair "
                f"mean with the diagonal differs by more than {s.einsum_rel:g}")
    observed = (f"terms passed {per_batch}; largest relative difference {compared['rel_diff'].max():.3g}; inputs "
                f"identified {len(inputs)} views ({inputs['logical_id'].nunique()} logical examples)")
    return CheckRow("S5-02", _status(ok, device), expected, observed,
                    evidence=[str(stage_dir / f"{n}.csv") for n in ("loss_terms", "loss_pairs", "check_inputs")],
                    notes="" if device.type == "cuda" else f"run on {device}; the stage requires the GPU run")


def s5_03_row(permitted: pd.DataFrame, skipped: pd.DataFrame, schedules: pd.DataFrame, metrics: pd.DataFrame,
              s: Settings, device: torch.device, stage_dir: Path) -> CheckRow:
    """S5-03: a permitted update, detached teacher targets and post-step EMA, and nothing advanced on a skipped update.

    .. code-block:: python

        row = s5_03_row(permitted_checks, skipped_checks, schedule_table, metrics, s, device, STAGE_DIR)
    """
    applied = metrics[metrics["attempt"] == "permitted"].iloc[0]
    ok = bool(permitted["passed"].all() and skipped["passed"].all() and schedules["passed"].all())
    expected = (f"Disposable production state at update {s.update_index}: one permitted update changes exactly the "
                "trainable tensors with nonzero gradient (LoRA A and the masked qkv bias stay put), leaves frozen "
                "tensors and the K slice bit-identical, targets are detached and from the pre-step teacher, the "
                "teacher equals the EMA of the post-step student (within FP32 rounding) and the clock advances by "
                "one; a NaN update is skipped with student, teacher, AdamW state and clock unchanged; the archived "
                "schedules match DINOv3's CosineScheduler")
    observed = (f"permitted {int(permitted['passed'].sum())}/{len(permitted)}, skipped {int(skipped['passed'].sum())}/"
                f"{len(skipped)}, schedules {int(schedules['passed'].sum())}/{len(schedules)}; "
                f"update {s.update_index}: "
                f"loss {applied['loss']:.4f} (DINO {applied['dino']:.4f}, R0 {applied['koleo_0']:.3f}, R1 "
                f"{applied['koleo_1']:.3f}), grad norm backbone {applied['backbone_grad_norm']:.3g} / head "
                f"{applied['dino_head_grad_norm']:.3g}, teacher entropy {applied['teacher_entropy']:.3f} nats, "
                f"prototypes used {int(applied['prototypes_used'])}, student CLS variance "
                f"{applied['student_cls_variance_0']:.3g}")
    names = ("update_checks", "update_tensors", "skipped_checks", "update_metrics", "schedule_checks")
    return CheckRow("S5-03", _status(ok, device), expected, observed,
                    evidence=[str(stage_dir / f"{n}.csv") for n in names] + [str(stage_dir / "ssl_schedules.parquet")],
                    notes="" if device.type == "cuda" else f"run on {device}; the stage requires the GPU run")


def write_report(rows: Sequence[CheckRow], figures: Sequence[Path], model_report: Mapping[str, Any],
                 fingerprint: Mapping[str, Any], preflight_table: pd.DataFrame | None, written_by: str,
                 reports: Path = REPORTS) -> tuple[Path, Path]:
    """Write ``reports/stage_05/checks.csv`` and ``reports/stage_05.json`` from the same rows.

    .. code-block:: python

        write_report(rows, figures, report, fingerprint, preflight_table, "notebooks/stage05_explora_model_check.ipynb")
    """
    sources = {name: sha256_file(PROJECT_ROOT / "src" / "dinoexplora_pilot" / name) for name in SOURCES}
    summary = None
    if preflight_table is not None:
        summary = json.loads(preflight_table[preflight_table["phase"] == "summary"].dropna(axis=1).iloc[0].to_json())
    extra = {"state": "ready for Iman / verification pending", "written_by": written_by,
             "departures": list(DEPARTURES), "figures": [str(f) for f in figures],
             "model": {k: v for k, v in model_report.items() if k not in ("dtype_casts",)},
             "fingerprint": dict(fingerprint), "preflight": summary, "sources_sha256": sources}
    return write_stage_report(reports, 5, TITLE, list(rows), extra=extra)


def fingerprint(cfg: Mapping[str, Any], sampler: QuartetSampler, total_steps: int, s: Settings,
                device: torch.device) -> dict[str, Any]:
    """The model, objective, optimizer and schedule settings the arms must share, with the sampler fingerprint.

    .. code-block:: python

        fingerprint(cfg, sampler, 500, s, device)
    """
    return {"model": cfg["model"], "pairs": [list(p) for p in PAIRS], "sinkhorn_iterations": SINKHORN_ITERATIONS,
            "peak_lr": peak_lr(cfg["model"]["optim"], s.batch_size), "horizon_updates": total_steps,
            "schedule_steps": schedule_steps(cfg["model"], total_steps), "device": str(device),
            "precision": training_precision(s, device), "torch": torch.__version__, "sampler": sampler.fingerprint()}


def run_verify(config: Path | str = DEFAULT_CONFIG, reports: Path = REPORTS, device: str = "cuda") -> bool:
    """The whole check, as the notebook runs it: tables, schedules, figures, preflight and the S5 rows.

    .. code-block:: python

        ok = run_verify("configs/pilot.yaml")
    """
    started = time.time()
    cfg = load_config(config)
    s, stage_dir, dev = settings(cfg), reports / "stage_05", torch.device(device)
    figures_dir = stage_dir / "figures"
    precision = training_precision(s, dev)
    manifest = load_training_manifest(cfg)
    sampler = make_sampler(manifest, s, StackCache(s.cache_bytes))
    total = horizon(sampler, s)
    batches = check_batches(sampler, s)
    inputs = input_table(batches)

    original, model_report = build_backbone(cfg["backbone"], dev)
    model, _ = build_ssl_model(cfg, s.seed, dev)
    optimizer = build_optimizer(model, cfg["model"]["optim"])
    reloaded = reloaded_copy(cfg, model, s.seed, dev)
    reload_equal = all(torch.equal(a, b) for a, b in zip(model.state_dict().values(), reloaded.state_dict().values(),
                                                         strict=True))
    encoders = {"original": original, "student": model.student["backbone"], "teacher": model.teacher["backbone"],
                "reloaded student": reloaded.student["backbone"], "reloaded teacher": reloaded.teacher["backbone"]}
    determinism = determinism_table(cfg, encoders)
    x = batches[s.steps[0]].x[:, :s.feature_examples].flatten(0, 1).to(dev)
    features = feature_equality(original, {"student (train mode)": (model.student["backbone"], True),
                                           "student (eval mode)": (model.student["backbone"], False),
                                           "teacher": (model.teacher["backbone"], False),
                                           "reloaded student (train mode)": (reloaded.student["backbone"], True),
                                           "reloaded teacher": (reloaded.teacher["backbone"], False)}, x)
    parameters = parameter_table(original, model, optimizer, cfg["model"])
    groups, lora = optimizer_table(optimizer, model), lora_table(model)
    del reloaded

    schedules = build_schedules(cfg["model"], total, s.batch_size)
    temp = float(schedules["teacher_temp"][s.update_index])
    terms, pairs = loss_reproduction(model, batches, temp, precision, s)
    trainer = make_trainer(cfg, model, total, s, precision)
    tensors, permitted, metrics = permitted_update(trainer, batches[s.steps[0]], original, s.sinkhorn_abs)
    skipped, skipped_metrics = skipped_update(trainer, batches[s.steps[-1]])
    schedule_rows = schedule_checks(cfg, schedules, total, s)
    metrics_table = pd.DataFrame([metrics, skipped_metrics])
    del trainer, model, optimizer
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    # A fresh stack cache, so the first reads of each preflight batch are cold as in a new loader worker.
    preflight_table = preflight(cfg, make_sampler(manifest, s, StackCache(s.cache_bytes)), total, s, dev)

    tables = {"check_inputs": inputs, "determinism": determinism, "step0_features": features, "parameters": parameters,
              "parameter_summary": parameter_summary(parameters), "optimizer_groups": groups, "lora_init": lora,
              "loss_terms": terms, "loss_pairs": pairs, "update_tensors": tensors, "update_checks": permitted,
              "skipped_checks": skipped, "update_metrics": metrics_table, "schedule_checks": schedule_rows,
              "preflight": preflight_table}
    for name, table in tables.items():
        save_table(name, table, stage_dir)
    save_schedules(schedules, stage_dir)
    figures = [schedule_figure(schedules, cfg, s, figures_dir), loss_figure(terms, pairs, s, figures_dir),
               update_figure(tensors, s, figures_dir)]
    rows = [s5_01_row(determinism, features, parameters, groups, lora, reload_equal, dev, stage_dir),
            s5_02_row(terms, inputs, s, dev, stage_dir),
            s5_03_row(permitted, skipped, schedule_rows, metrics_table, s, dev, stage_dir)]
    write_report(rows, figures, model_report, fingerprint(cfg, sampler, total, s, dev), preflight_table,
                 "python -m dinoexplora_pilot verify_model", reports)
    for row in rows:
        print(f"{row.id} {row.status}: {row.observed}")
    print(f"wall time {time.time() - started:.0f} s")
    return all(row.status == "PASS" for row in rows)
