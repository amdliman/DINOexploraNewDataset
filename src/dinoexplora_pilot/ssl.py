"""ExPLoRA student, EMA teacher and the full-frame DINO + KoLeo objective on four realized views (Stage 5).

**Model.** :func:`build_ssl_model` loads the pretrained ViT-S/16 (:func:`~dinoexplora_pilot.backbone.build_backbone`),
applies the ExPLoRA scheme (:func:`~dinoexplora_pilot.lora.apply_explora`) and adds a new DINO CLS head
(:func:`build_head`: 384 → 2048 → 2048 → 256, L2-normalized bottleneck, weight-normalized 65,536 prototypes). The
teacher is a deep copy of student backbone and head, frozen and in eval mode. LoRA A and the head are drawn on the CPU
in a fixed order from a forked RNG seeded by the SSL seed (:data:`INIT_SCHEME`), so one seed gives the same initial
model on every device and in every arm.

**Objective** (DINOv3 ``SSLMetaArch.compute_losses`` at ``third_party/dinov3`` @ 6876159, iBOT, Gram and masking off).
The teacher sees slots 0-1 and the student slots 0-3 of one realized tensor (:func:`views.encoder_inputs`). Teacher
targets are DINOv3's FP32 three-iteration Sinkhorn-Knopp over both globals and the batch jointly. With (teacher slot,
student slot), the cross-entropy at student temperature 0.1 is averaged equally over :data:`PAIRS`: DINOv3's global
term (``ignore_diagonal``, pairs (0,1) and (1,0)) and local term (4 pairs) weighted 2/6 and 4/6. KoLeo
(``KoLeoLoss``) acts on each global slot's pre-head student CLS batch, and the total is ``dino + 0.1 (R0 + R1)``.
Encoders and heads run under CUDA BF16 autocast for training; targets and losses are FP32 with IEEE matmuls.

**Update** (:class:`SSLTrainer`). AdamW (β 0.9/0.999, weight decay 0) over exactly the student's trainable tensors,
gradient-norm clipping at 3 per module (backbone, head), then the EMA ``T ← m T + (1 − m) S`` of the **post-step**
student on its trainable counterparts. Frozen tensors are equal in both models and are left out of the EMA, so they
stay bit-identical to the checkpoint. Schedules (:func:`build_schedules`) are fixed once for the planned horizon and
indexed by the number of **successful** updates: a non-finite loss, gradient norm or diagnostic skips the update with
no optimizer step, EMA or clock advancement.

.. code-block:: python

    cfg = load_config()
    model, report = build_ssl_model(cfg, seed=0, device="cuda")
    trainer = SSLTrainer(model, build_optimizer(model, cfg["model"]["optim"]),
                         build_schedules(cfg["model"], total_steps=500, effective_batch=32), precision="bf16",
                         clip_grad=3.0)
    result = trainer.step(sampler.batch(0))   # result.applied, result.metrics
"""

import copy
import hashlib
import math
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from dinov3.layers.dino_head import DINOHead
from dinov3.loss.dino_clstoken_loss import DINOLoss
from dinov3.loss.koleo_loss import KoLeoLoss
from torch import Tensor, nn
from torch.nn.utils.parametrizations import weight_norm

from dinoexplora_pilot.backbone import build_backbone
from dinoexplora_pilot.lora import apply_explora
from dinoexplora_pilot.views import N_GLOBAL, N_SLOTS, QuartetBatch, ViewError, encoder_inputs

# (teacher slot, student slot): each student view against each teacher global except itself.
PAIRS = ((0, 1), (1, 0), (0, 2), (1, 2), (0, 3), (1, 3))
SINKHORN_ITERATIONS = 3
PRECISIONS = ("bf16", "fp32")
INIT_SCHEME = ("torch.manual_seed(int.from_bytes(SHA-256('pilot-ssl-init-v1:<seed>')[:8], 'little') >> 1) inside "
               "torch.random.fork_rng; draws on the CPU in this order: LoRA A_q, A_v of blocks 0-10, then the DINO "
               "head (DINOv3 init_weights: truncated normal std 0.02, zero biases; prototype norms g = 1)")
SCHEDULES = ("lr", "last_layer_lr", "teacher_temp", "momentum")


@contextmanager
def precision_scope(precision: str, device_type: str) -> Iterator[None]:
    """IEEE FP32 matmuls and convolutions (TF32 off); for ``"bf16"`` also CUDA BF16 autocast. Restores the flags.

    Parameters
    ----------
    precision : str
        ``"bf16"`` (SSL encoder and head forward passes on CUDA) or ``"fp32"`` (targets, losses, checks, CPU).
    device_type : str
        ``"cuda"`` or ``"cpu"``.

    .. code-block:: python

        with precision_scope("bf16", "cuda"):
            logits = head(backbone.forward_features(x)["x_norm_clstoken"])
    """
    if precision not in PRECISIONS:
        raise ValueError(f"precision must be one of {PRECISIONS}, not {precision!r}")
    if precision == "bf16" and device_type != "cuda":
        raise ValueError("BF16 autocast is used only for CUDA SSL training; use 'fp32' on the CPU")
    # Only the new TF32 API is touched: reading a legacy allow_tf32 flag after mixing APIs raises in torch 2.14.
    saved = (torch.backends.cuda.matmul.fp32_precision, torch.backends.cudnn.conv.fp32_precision)
    torch.backends.cuda.matmul.fp32_precision = "ieee"
    torch.backends.cudnn.conv.fp32_precision = "ieee"
    try:
        with torch.autocast(device_type, dtype=torch.bfloat16, enabled=precision == "bf16"):
            yield
    finally:
        torch.backends.cuda.matmul.fp32_precision, torch.backends.cudnn.conv.fp32_precision = saved


def init_seed(seed: int) -> int:
    """The torch seed of the initial model of SSL seed ``seed`` (:data:`INIT_SCHEME`).

    .. code-block:: python

        torch.manual_seed(init_seed(0))
    """
    digest = hashlib.sha256(f"pilot-ssl-init-v1:{int(seed)}".encode()).digest()
    return int.from_bytes(digest[:8], "little") >> 1


def build_head(head: Mapping[str, Any], in_dim: int) -> DINOHead:
    """New DINO CLS head: DINOv3's ``DINOHead`` with ExPLoRA's (DINOv2's) weight-normalized prototype layer.

    Each prototype is ``g_k v_k / |v_k|`` with a trainable ``g_k`` starting at 1 and the bottleneck output has unit
    norm, so ``|logit_k| ≤ g_k`` without weight decay. Draws from the global CPU generator (the caller seeds it).
    Ported from ``17_DINOexplora/src/explora4d/ssl.py::build_head`` (SHA-256 prefix ``a04fe914581a0146``).

    Parameters
    ----------
    head : Mapping[str, Any]
        Config section ``model.head``: ``n_prototypes``, ``hidden_dim``, ``bottleneck_dim``, ``nlayers``.
    in_dim : int
        Backbone embedding dimension (384).

    .. code-block:: python

        head = build_head(cfg["model"]["head"], 384)
        head.last_layer.parametrizations.weight.original0   # g, shape (65536, 1)
    """
    model = DINOHead(in_dim=in_dim, out_dim=int(head["n_prototypes"]), hidden_dim=int(head["hidden_dim"]),
                     bottleneck_dim=int(head["bottleneck_dim"]), nlayers=int(head["nlayers"]))
    model.init_weights()
    model.last_layer = weight_norm(model.last_layer)
    with torch.no_grad():
        model.last_layer.parametrizations.weight.original0.fill_(1.0)
    return model


@torch.no_grad()
def teacher_targets(teacher: nn.ModuleDict, x: Tensor, teacher_temp: float, dino_loss: DINOLoss,
                    precision: str) -> dict[str, Tensor]:
    """Teacher CLS, logits and Sinkhorn-Knopp targets of the two global slots, detached.

    Parameters
    ----------
    teacher : nn.ModuleDict
        ``backbone`` and ``dino_head`` of a teacher (or of a saved copy of one).
    x : Tensor
        ``(2, B, 3, H, W)`` realized slots 0-1.
    teacher_temp : float
        Teacher temperature of this update.
    dino_loss : DINOLoss
        Supplies DINOv3's ``sinkhorn_knopp_teacher`` (FP32, joint over both globals and the batch).
    precision : str
        Forward precision of backbone and head.

    Returns
    -------
    dict[str, Tensor]
        ``cls`` ``(2, B, D)``, ``logits`` and ``probs`` ``(2, B, K)``, all FP32; each ``probs`` row sums to 1.

    .. code-block:: python

        out = teacher_targets(model.teacher, x[:2], 0.04, model.dino_loss, "bf16")
    """
    n_views, batch = x.shape[:2]
    with precision_scope(precision, x.device.type):
        cls = teacher["backbone"].forward_features(x.flatten(0, 1))["x_norm_clstoken"]
        logits = teacher["dino_head"](cls)
    with precision_scope("fp32", x.device.type):
        probs = dino_loss.sinkhorn_knopp_teacher(logits.float(), teacher_temp=teacher_temp,
                                                 n_iterations=SINKHORN_ITERATIONS)
    return {"cls": cls.float().unflatten(0, (n_views, batch)), "logits": logits.float().unflatten(0, (n_views, batch)),
            "probs": probs.unflatten(0, (n_views, batch))}


def combine_losses(student_logits: Tensor, teacher_probs: Tensor, student_global_cls: Tensor, dino_loss: DINOLoss,
                   koleo_loss: KoLeoLoss, koleo_weight: float) -> tuple[Tensor, dict[str, Tensor]]:
    """DINOv3's DINO + KoLeo combination with iBOT and Gram off: the six-pair mean plus ``koleo_weight (R0 + R1)``.

    Parameters
    ----------
    student_logits : Tensor
        ``(4, B, K)`` FP32 head outputs of student slots 0-3.
    teacher_probs : Tensor
        ``(2, B, K)`` Sinkhorn-Knopp targets of teacher slots 0-1.
    student_global_cls : Tensor
        ``(2, B, D)`` FP32 pre-head student CLS of slots 0-1 (the two KoLeo neighbor pools).
    dino_loss, koleo_loss
        DINOv3's ``DINOLoss`` (student temperature) and ``KoLeoLoss``.
    koleo_weight : float
        0.1.

    Returns
    -------
    total : Tensor
        Scalar to back-propagate.
    terms : dict[str, Tensor]
        ``dino_global`` (pairs (0,1), (1,0)), ``dino_local`` (4 pairs), ``dino`` (their 2:4 weighted mean = the mean
        over :data:`PAIRS`), ``koleo_0`` and ``koleo_1`` (unweighted).

    .. code-block:: python

        total, terms = combine_losses(s_logits, t_probs, s_cls[:2], model.dino_loss, model.koleo_loss, 0.1)
    """
    n_local = student_logits.shape[0] - N_GLOBAL
    # Loss scales of DINOv2/DINOv3: each kind of term weighted by its share of the (teacher, student) pairs.
    global_terms, local_terms = N_GLOBAL * (N_GLOBAL - 1), N_GLOBAL * n_local
    dino_global = dino_loss(student_logits[:N_GLOBAL], teacher_probs, ignore_diagonal=True)
    dino_local = dino_loss(student_logits[N_GLOBAL:], teacher_probs)
    dino = (global_terms * dino_global + local_terms * dino_local) / (global_terms + local_terms)
    koleo = [koleo_loss(cls) for cls in student_global_cls]
    # DINOv3: koleo_weight x n_global x mean over the global slots = koleo_weight x (R0 + R1).
    total = dino + koleo_weight * N_GLOBAL * (sum(koleo) / N_GLOBAL)
    return total, {"dino_global": dino_global, "dino_local": dino_local, "dino": dino,
                   "koleo_0": koleo[0], "koleo_1": koleo[1]}


@torch.no_grad()
def pair_cross_entropies(student_logits: Tensor, teacher_probs: Tensor, student_temp: float) -> Tensor:
    """The batch-mean cross-entropy of each pair in :data:`PAIRS` (a diagnostic; their mean is the DINO term).

    .. code-block:: python

        ce = pair_cross_entropies(terms["student_logits"], terms["teacher_probs"], 0.1)   # (6,)
    """
    log_p = F.log_softmax(student_logits.float() / student_temp, dim=-1)
    return torch.stack([-(teacher_probs[t] * log_p[s]).sum(dim=-1).mean() for t, s in PAIRS])


class SSLModel(nn.Module):
    """Student (ExPLoRA backbone + DINO head), its EMA teacher and DINOv3's DINO and KoLeo losses.

    Parameters
    ----------
    backbone : nn.Module
        The ExPLoRA student backbone; its ``requires_grad`` flags define what is trained.
    head : DINOHead
        The new DINO head, trained entirely.
    ssl : Mapping[str, Any]
        Config section ``model.ssl``: ``student_temp`` and ``koleo_loss_weight``.

    Notes
    -----
    ``train()`` keeps the teacher in eval mode (DINOv3 ``SSLMetaArch.train``).

    .. code-block:: python

        model = SSLModel(student_backbone, head, cfg["model"]["ssl"]).to("cuda").train()
    """

    def __init__(self, backbone: nn.Module, head: DINOHead, ssl: Mapping[str, Any]) -> None:
        super().__init__()
        head.requires_grad_(True)
        self.student = nn.ModuleDict({"backbone": backbone, "dino_head": head})
        # Same modules and names in both models (DINOv3 initializes the EMA model from the student's state dict).
        self.teacher = copy.deepcopy(self.student).requires_grad_(False).eval()
        self.dino_loss = DINOLoss(head.last_layer.out_features, student_temp=float(ssl["student_temp"]))
        self.dino_loss.init_weights()   # zeroes the unused softmax-centering buffer; Sinkhorn-Knopp needs none
        self.koleo_loss = KoLeoLoss()
        self.koleo_weight = float(ssl["koleo_loss_weight"])

    def train(self, mode: bool = True) -> "SSLModel":
        """Set the student's mode; the teacher always stays in eval mode.

        .. code-block:: python

            model.train()
        """
        super().train(mode)
        self.teacher.eval()
        return self

    def ema_pairs(self) -> tuple[list[str], list[Tensor], list[Tensor]]:
        """Names, teacher tensors and student tensors of the EMA: the student's trainable parameters.

        .. code-block:: python

            names, teacher, student = model.ema_pairs()
        """
        student, teacher = dict(self.student.named_parameters()), dict(self.teacher.named_parameters())
        if list(student) != list(teacher):
            raise ValueError("student and teacher parameter names differ")
        names = [name for name, p in student.items() if p.requires_grad]
        return names, [teacher[n] for n in names], [student[n] for n in names]

    def losses(self, x_teacher: Tensor, x_student: Tensor, teacher_temp: float,
               precision: str) -> tuple[Tensor, dict[str, Tensor]]:
        """Total loss of one update, its terms and the detached encoder outputs.

        Parameters
        ----------
        x_teacher, x_student : Tensor
            ``(2, B, 3, H, W)`` and ``(4, B, 3, H, W)``: slots 0-1 and 0-3 of one realized tensor.
        teacher_temp : float
            Teacher temperature of this update.
        precision : str
            ``"bf16"`` (CUDA training) or ``"fp32"`` for both encoders and heads.

        Returns
        -------
        total : Tensor
            Scalar to back-propagate.
        terms : dict[str, Tensor]
            :func:`combine_losses` terms, ``pair_ce`` ``(6,)`` in :data:`PAIRS` order, and the detached FP32
            ``teacher_cls``, ``teacher_logits``, ``teacher_probs``, ``student_cls`` and ``student_logits``.

        .. code-block:: python

            total, terms = model.losses(x[:2], x, teacher_temp=0.04, precision="bf16")
        """
        if (x_teacher.shape[0] != N_GLOBAL or x_student.shape[0] != N_SLOTS
                or x_teacher.shape[1:] != x_student.shape[1:]):
            raise ValueError(f"expected teacher (2, B, ...) and student (4, B, ...), got {tuple(x_teacher.shape)} and "
                             f"{tuple(x_student.shape)}")
        device_type = x_student.device.type
        teacher = teacher_targets(self.teacher, x_teacher, teacher_temp, self.dino_loss, precision)
        n_views, batch = x_student.shape[:2]
        with precision_scope(precision, device_type):
            cls = self.student["backbone"].forward_features(x_student.flatten(0, 1))["x_norm_clstoken"]
            logits = self.student["dino_head"](cls)
        cls, logits = cls.float().unflatten(0, (n_views, batch)), logits.float().unflatten(0, (n_views, batch))
        with precision_scope("fp32", device_type):
            total, terms = combine_losses(logits, teacher["probs"], cls[:N_GLOBAL], self.dino_loss, self.koleo_loss,
                                          self.koleo_weight)
            terms["pair_ce"] = pair_cross_entropies(logits.detach(), teacher["probs"], self.dino_loss.student_temp)
        terms |= {f"teacher_{k}": v for k, v in teacher.items()}
        terms |= {"student_cls": cls.detach(), "student_logits": logits.detach()}
        return total, terms

    @torch.no_grad()
    def update_teacher(self, momentum: float) -> None:
        """EMA ``t ← momentum t + (1 − momentum) s`` on the trainable counterparts (DINOv3 ``update_ema``).

        .. code-block:: python

            model.update_teacher(0.994)
        """
        _, teacher, student = self.ema_pairs()
        torch._foreach_mul_(teacher, momentum)
        torch._foreach_add_(teacher, student, alpha=1 - momentum)


def build_ssl_model(cfg: Mapping[str, Any], seed: int, device: torch.device | str) -> tuple[SSLModel, dict[str, Any]]:
    """The initial student and teacher of one SSL seed: identical in every arm and on every device.

    Parameters
    ----------
    cfg : Mapping[str, Any]
        Project configuration (sections ``backbone`` and ``model``).
    seed : int
        SSL seed.
    device : torch.device or str
        Device of the returned model.

    Returns
    -------
    model : SSLModel
        In train mode (teacher in eval mode). At initialization the student and teacher backbones equal the
        pretrained one bit for bit (LoRA B = 0).
    report : dict[str, Any]
        The backbone load report plus the init seed and scheme.

    .. code-block:: python

        model, report = build_ssl_model(cfg, seed=0, device="cuda")
    """
    backbone, report = build_backbone(cfg["backbone"], "cpu")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(init_seed(seed))
        apply_explora(backbone, cfg["model"]["adapter"])
        head = build_head(cfg["model"]["head"], backbone.embed_dim)
    model = SSLModel(backbone, head, cfg["model"]["ssl"]).to(device).train()
    return model, report | {"ssl_seed": int(seed), "init_seed": init_seed(seed), "init_scheme": INIT_SCHEME}


def build_optimizer(model: SSLModel, optim: Mapping[str, Any]) -> torch.optim.AdamW:
    """AdamW over exactly the student's trainable tensors; learning rates are set on every update by the trainer.

    Parameters
    ----------
    model : SSLModel
        The SSL model.
    optim : Mapping[str, Any]
        Config section ``model.optim``: ``adamw_betas`` and ``weight_decay``.

    Returns
    -------
    torch.optim.AdamW
        Two groups: ``student`` and ``dino_head.last_layer`` (``is_last_layer``: frozen at the start by its LR).

    .. code-block:: python

        optimizer = build_optimizer(model, cfg["model"]["optim"])
    """
    groups: dict[bool, list[Tensor]] = {False: [], True: []}
    for name, p in model.student.named_parameters():
        if p.requires_grad:
            groups[name.startswith("dino_head.last_layer.")].append(p)
    params = [{"params": groups[last], "is_last_layer": last, "name": "dino_head.last_layer" if last else "student"}
              for last in (False, True)]
    return torch.optim.AdamW(params, lr=0.0, betas=tuple(float(b) for b in optim["adamw_betas"]),
                             weight_decay=float(optim["weight_decay"]))


def peak_lr(optim: Mapping[str, Any], effective_batch: int) -> float:
    """``base_lr · √(effective_batch / 1024)`` (DINO's ``sqrt_wrt_1024`` rule).

    .. code-block:: python

        peak_lr(cfg["model"]["optim"], 32)   # 1.768e-4
    """
    return float(optim["base_lr"]) * math.sqrt(int(effective_batch) / int(optim["lr_reference_batch"]))


def cosine_schedule(base: float, final: float, total: int, warmup: int = 0, start_warmup: float = 0.0) -> np.ndarray:
    """DINOv3's ``CosineScheduler(...).schedule`` with ``trunc_extra = 0`` and no freeze: linear warm-up, then cosine.

    Copied so the FSDP training package ``dinov3.train`` need not be imported; a test checks equality.

    .. code-block:: python

        lr = cosine_schedule(1.77e-4, 1e-6, total=500, warmup=25)
    """
    iters = np.arange(total - warmup)
    cosine = final + 0.5 * (base - final) * (1 + np.cos(np.pi * iters / len(iters)))
    return np.concatenate((np.linspace(start_warmup, base, warmup), cosine), dtype=np.float64)


def schedule_steps(model_cfg: Mapping[str, Any], total_steps: int) -> dict[str, int]:
    """Transition lengths in updates: fractions of the horizon rounded with Python ``round`` (17_DINOexplora).

    .. code-block:: python

        schedule_steps(cfg["model"], 500)   # {'lr_warmup': 25, 'teacher_temp_warmup': 75, 'prototype_freeze': 8}
    """
    optim, ssl = model_cfg["optim"], model_cfg["ssl"]
    return {"lr_warmup": round(float(optim["warmup_fraction"]) * total_steps),
            "teacher_temp_warmup": round(float(ssl["teacher_temp_warmup_fraction"]) * total_steps),
            "prototype_freeze": round(float(optim["freeze_last_layer_fraction"]) * total_steps)}


def build_schedules(model_cfg: Mapping[str, Any], total_steps: int, effective_batch: int) -> dict[str, np.ndarray]:
    """Per-update values of every schedule over the planned horizon, built once at step zero.

    Parameters
    ----------
    model_cfg : Mapping[str, Any]
        Config section ``model``.
    total_steps : int
        Planned optimizer updates ``S`` = cycles × epochs per cycle × updates per epoch.
    effective_batch : int
        Logical examples per update (peak LR rule).

    Returns
    -------
    dict[str, np.ndarray]
        :data:`SCHEDULES`, float64 arrays of length ``S``: LR (0 → peak over the warm-up, cosine to ``min_lr``), the
        prototype-layer LR (the same, 0 during the freeze), teacher temperature (linear 0.04 → 0.07, then 0.07) and EMA
        momentum (cosine 0.994 → 1).

    .. code-block:: python

        schedules = build_schedules(cfg["model"], total_steps=500, effective_batch=32)
    """
    optim, ssl = model_cfg["optim"], model_cfg["ssl"]
    steps = schedule_steps(model_cfg, total_steps)
    lr = cosine_schedule(peak_lr(optim, effective_batch), float(optim["min_lr"]), total_steps, steps["lr_warmup"])
    last_layer_lr = lr.copy()
    last_layer_lr[:steps["prototype_freeze"]] = 0.0
    low, high = (float(t) for t in ssl["teacher_temp"])
    teacher_temp = cosine_schedule(high, high, total_steps, steps["teacher_temp_warmup"], low)
    start, end = (float(m) for m in ssl["momentum_teacher"])
    momentum = cosine_schedule(start, end, total_steps)
    return {"lr": lr, "last_layer_lr": last_layer_lr, "teacher_temp": teacher_temp, "momentum": momentum}


def schedule_table(schedules: Mapping[str, np.ndarray]) -> pd.DataFrame:
    """The schedule arrays as one table, one row per update index, for archiving.

    .. code-block:: python

        schedule_table(schedules).to_parquet("ssl_schedules.parquet")
    """
    return pd.DataFrame({"update": np.arange(len(schedules["lr"])), **{k: schedules[k] for k in SCHEDULES}})


def koleo_pools(batch: QuartetBatch) -> int:
    """Require at least two distinct logical examples in each global slot (each KoLeo neighbor pool).

    Returns
    -------
    int
        The smallest number of distinct logical examples over the two pools.

    Raises
    ------
    ViewError
        Naming the logical ID of a pool with fewer than two distinct examples.

    .. code-block:: python

        koleo_pools(sampler.batch(49))   # 7 for the epoch's tail batch
    """
    counts = []
    for slot in range(N_GLOBAL):
        ids = batch.views.loc[batch.views["slot"] == slot, "logical_id"]
        if ids.nunique() < 2:
            raise ViewError(f"{ids.iloc[0]}: KoLeo neighbor pool of slot {slot} has {ids.nunique()} distinct logical "
                            "example(s); at least 2 are required")
        counts.append(ids.nunique())
    return min(counts)


@torch.no_grad()
def diagnostics(terms: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """Teacher entropy and prototype use, and CLS feature variance of one update.

    Returns
    -------
    dict[str, Tensor]
        ``teacher_entropy`` (mean target entropy in nats), ``teacher_marginal_perplexity`` (exp of the entropy of the
        batch-mean target), ``prototypes_used`` (distinct target argmax prototypes over both globals),
        ``student_cls_variance_0/1`` and ``teacher_cls_variance`` (per-dimension population variance across the
        batch, averaged over dimensions).

    .. code-block:: python

        diagnostics(terms)["teacher_entropy"]
    """
    probs = terms["teacher_probs"].flatten(0, 1)
    student_var = terms["student_cls"][:N_GLOBAL].var(dim=1, correction=0).mean(dim=-1)
    return {"teacher_entropy": torch.special.entr(probs).sum(dim=-1).mean(),
            "teacher_marginal_perplexity": torch.special.entr(probs.mean(dim=0)).sum().exp(),
            "prototypes_used": torch.unique(probs.argmax(dim=-1)).numel() * torch.ones((), device=probs.device),
            "student_cls_variance_0": student_var[0], "student_cls_variance_1": student_var[1],
            "teacher_cls_variance": terms["teacher_cls"].var(dim=1, correction=0).mean()}


@dataclass
class StepResult:
    """One attempted update: whether it was applied, its logged scalars and the loss terms (detached tensors)."""

    applied: bool
    metrics: dict[str, Any]
    terms: dict[str, Tensor]


class SSLTrainer:
    """The SSL update and its clock: schedules are indexed by the number of successful optimizer updates.

    Parameters
    ----------
    model : SSLModel
        Student and teacher on the training device.
    optimizer : torch.optim.AdamW
        From :func:`build_optimizer`.
    schedules : Mapping[str, np.ndarray]
        From :func:`build_schedules`, fixed for the planned horizon.
    precision : str
        ``"bf16"`` on CUDA, ``"fp32"`` on the CPU.
    clip_grad : float
        Gradient-norm clip per module (backbone, head).

    Notes
    -----
    One update uses the whole batch: the effective batch is the microbatch (accumulation 1), so each Sinkhorn-Knopp and
    KoLeo pool is the update's batch.

    .. code-block:: python

        trainer = SSLTrainer(model, optimizer, schedules, precision="bf16", clip_grad=3.0)
        result = trainer.step(sampler.batch(trainer.update_index))
    """

    def __init__(self, model: SSLModel, optimizer: torch.optim.AdamW, schedules: Mapping[str, np.ndarray], *,
                 precision: str, clip_grad: float) -> None:
        if precision not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}, not {precision!r}")
        self.model, self.optimizer, self.schedules = model, optimizer, dict(schedules)
        self.precision, self.clip_grad = precision, float(clip_grad)
        self.device = next(model.parameters()).device
        self.total_steps = len(self.schedules["lr"])
        self.update_index = 0

    def values(self) -> dict[str, float]:
        """The schedule values of the next update.

        .. code-block:: python

            trainer.values()["lr"]
        """
        if not 0 <= self.update_index < self.total_steps:
            raise ValueError(f"update {self.update_index} is outside the planned horizon of {self.total_steps}")
        return {name: float(self.schedules[name][self.update_index]) for name in SCHEDULES}

    def step(self, batch: QuartetBatch) -> StepResult:
        """Verify the batch at the trainer boundary, forward, back-propagate, clip and, if every value is finite, step
        AdamW, update the EMA teacher from the post-step student and advance the clock.

        Parameters
        ----------
        batch : QuartetBatch
            One realized batch ``(4, B, 3, 256, 256)`` from the Stage 4 sampler.

        Returns
        -------
        StepResult
            ``applied`` is False for a skipped (non-finite) update, which leaves the student, teacher, AdamW state and
            clock unchanged and clears the gradients.

        Raises
        ------
        ViewError
            From the trainer boundary or a KoLeo pool with fewer than two distinct logical examples.

        .. code-block:: python

            result = trainer.step(batch)
        """
        encoder_inputs(batch)   # per-view hashes, realization certificates and slot identities
        distinct = koleo_pools(batch)
        # One device tensor: the teacher's globals are the student's slots 0-1 (same storage).
        x = batch.x.to(self.device, non_blocking=True)
        values = self.values()
        self.optimizer.zero_grad(set_to_none=True)
        total, terms = self.model.losses(x[:N_GLOBAL], x, values["teacher_temp"], self.precision)
        total.backward()
        norms = {f"{name}_grad_norm": torch.nn.utils.clip_grad_norm_(module.parameters(), self.clip_grad)
                 for name, module in self.model.student.items()}
        scalars = {"loss": total, **{k: terms[k] for k in ("dino", "dino_global", "dino_local", "koleo_0", "koleo_1")},
                   **{f"ce_t{t}_s{s}": terms["pair_ce"][i] for i, (t, s) in enumerate(PAIRS)}, **norms,
                   **diagnostics(terms)}
        # One device-to-host transfer; validate before changing either model or AdamW's moments.
        host = torch.stack([v.detach().float() for v in scalars.values()]).tolist()
        metrics: dict[str, Any] = dict(zip(scalars, host, strict=True))
        non_finite = [name for name, value in metrics.items() if not math.isfinite(value)]
        metrics |= {"update_index": self.update_index, "examples": int(x.shape[1]), "koleo_pool_distinct": distinct,
                    **values, "non_finite": ",".join(non_finite)}
        if non_finite:
            self.optimizer.zero_grad(set_to_none=True)
            return StepResult(False, metrics, terms)
        for group in self.optimizer.param_groups:
            group["lr"] = values["last_layer_lr"] if group["is_last_layer"] else values["lr"]
        self.optimizer.step()
        self.model.update_teacher(values["momentum"])
        self.update_index += 1
        return StepResult(True, metrics, terms)
