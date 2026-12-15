"""V2 Stage 4 objective: V1's global DINO + KoLeo loss plus an iBOT-style same-view masked-patch loss.

**Global part (both arms).** The same operations, in the same order, as V1's update
(:class:`~dinoexplora_pilot.ssl.SSLTrainer`): the EMA teacher sees the two unmasked globals (slots 0-1) and the student
the four unmasked views (slots 0-3); six cross-view CLS cross-entropies and two KoLeo terms; V1's AdamW groups, BF16
autocast, schedules, per-module clipping and EMA of the post-step student. The global control (λ = 0) builds no patch
head and runs no masked forward, so its model, optimizer and update are V1's.

**Patch part (treatment, L = L_global + λ L_patch).**

- *Slot:* per example one global slot ``g`` is masked: a keyed half split of the logical keys, flipped on every visit
  (balanced to one example per epoch and alternating per key), like V1's defocus-sign schedule.
- *Mask:* ``round(ratio · n_eligible)`` of the slot's eligible patch centres, drawn without replacement from a
  generator keyed by ``(epoch, occurrence, logical ID, slot)`` only, so masks do not depend on doses, data order or
  model initialization. Eligible centres follow A7's detector rule (edge distance ≥ 2 px and radius > r_DB at the
  view's effective α), evaluated at the 16 × 16 patch centres.
- *Forwards:* the student runs one more forward on the masked slot; DINOv3 replaces the masked patch embeddings with
  the pretrained mask token, which stays frozen (V1's ExPLoRA rule; the released ViT-S/16 token is all zeros). The
  teacher's tokens of the same slot come from its unmasked global forward (the same realized tensor).
- *Matching:* teacher and student tokens are paired by example position (logical ID), slot and flattened patch index,
  after the CLS and storage tokens are removed. Only the gathered masked tokens pass the patch head.
- *Patch head:* a separate DINO head with 4,096 weight-normalized prototypes, drawn from its own keyed generator
  (V1's global initialization is unchanged) and cloned into the teacher. It is in the EMA and the checkpoints, and
  its prototype layer is frozen for V1's prototype-freeze updates.
- *Targets and loss:* the pinned ``SinkhornKnoppTeacher`` with the local masked count (one rank, no ``all_reduce``),
  in FP32, at V1's teacher temperature. The cross-entropy at student temperature 0.1 uses masked tokens only, weighted
  1/n_i within image i and averaged over the images that contribute (DINOv3 ``forward_masked``).

.. code-block:: python

    patch = patch_settings(cfg["ssl_v2"]["patch"])
    trainer = new_trainer(v1, 0, schedules, torch.device("cuda"), "bf16", patch,
                          PatchMasker(sampler.logical_ids, 0, patch.mask_ratio))
    result = trainer.step(sampler.batch(0))   # result.metrics["patch_loss"], result.metrics["masked_tokens"]
"""

import copy
import hashlib
import math
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
from dinov3.loss.ibot_patch_loss import SinkhornKnoppTeacher, lossfunc
from torch import Tensor, nn

from dinoexplora_pilot import a7
from dinoexplora_pilot.ssl import (
    PAIRS,
    SINKHORN_ITERATIONS,
    SSLModel,
    SSLTrainer,
    StepResult,
    build_head,
    build_optimizer,
    build_ssl_model,
    combine_losses,
    diagnostics,
    koleo_pools,
    pair_cross_entropies,
    precision_scope,
)
from dinoexplora_pilot.views import DETECTOR, N_GLOBAL, N_SLOTS, QuartetBatch, encoder_inputs

MASK_VERSION = "v2-patch-mask-v1"
HEAD_INIT_VERSION = "v2-patch-head-init-v1"
PATCH = 16
GRID = (DETECTOR[0] // PATCH, DETECTOR[1] // PATCH)
N_PATCHES = GRID[0] * GRID[1]
# Detector regions by the radius of a patch centre from A7's beam centre (128, 128), in pixels.
REGION_EDGES = (0.0, 24.0, 64.0, 128.0, math.inf)
REGIONS = ("centre", "inner", "outer", "corner")
GLOBAL_TERMS = ("dino", "dino_global", "dino_local", "koleo_0", "koleo_1")
LAST_LAYERS = ("dino_head.last_layer", "patch_head.last_layer")
MASK_SCHEME = (f"slot: (rank of the logical key in a keyed permutation + epoch + occurrence) mod 2; mask: "
               f"numpy.random.default_rng(SHA-256('{MASK_VERSION}:mask:<seed>:<epoch>:<occurrence>:<logical_id>:"
               "<slot>')[:16]).choice(eligible patch indices, round(ratio x eligible), replace=False)")
HEAD_INIT_SCHEME = (f"torch.manual_seed(int.from_bytes(SHA-256('{HEAD_INIT_VERSION}:<seed>')[:8], 'little') >> 1) "
                    "inside torch.random.fork_rng, after V1's build_ssl_model: V1's draws are unchanged")


@dataclass(frozen=True)
class PatchSettings:
    """The masked-patch recipe: loss weight λ, mask ratio, patch head, student temperature, Sinkhorn iterations.

    .. code-block:: python

        PatchSettings(1.0, 0.3, {"n_prototypes": 4096, "hidden_dim": 2048, "bottleneck_dim": 256, "nlayers": 3}, 0.1)
    """

    weight: float
    mask_ratio: float
    head: Mapping[str, Any]
    student_temp: float
    sinkhorn_iterations: int = SINKHORN_ITERATIONS


def patch_settings(section: Mapping[str, Any]) -> PatchSettings:
    """The recipe from config section ``ssl_v2.patch``; refuses a weight that is not positive (λ = 0 is the control).

    .. code-block:: python

        patch = patch_settings(cfg["ssl_v2"]["patch"])
    """
    weight, ratio = float(section["weight"]), float(section["mask_ratio"])
    if not weight > 0:
        raise ValueError(f"patch weight {weight}: the treatment needs λ > 0; the global control has no patch objective")
    if not 0 < ratio < 1:
        raise ValueError(f"mask ratio {ratio} must lie in (0, 1)")
    if section.get("mask_token", "frozen") != "frozen":
        raise ValueError("only the frozen pretrained mask token is implemented (ssl_v2.patch.mask_token: frozen)")
    return PatchSettings(weight, ratio, dict(section["head"]), float(section["student_temp"]),
                         int(section.get("sinkhorn_iterations", SINKHORN_ITERATIONS)))


# ---------------------------------------------------------------------------------------------------------------------
# Keyed draws, eligibility and masks
# ---------------------------------------------------------------------------------------------------------------------


def key_rng(purpose: str, seed: int, *key: Any) -> np.random.Generator:
    """A generator for one keyed mask draw: PCG64 from the first 16 bytes of the key's SHA-256.

    .. code-block:: python

        key_rng("mask", 0, 3, 0, "uuid/a2/d260", 1).choice(256, 77, replace=False)
    """
    text = ":".join([MASK_VERSION, purpose, str(int(seed)), *map(str, key)])
    return np.random.default_rng(int.from_bytes(hashlib.sha256(text.encode()).digest()[:16], "little"))


def head_init_seed(seed: int) -> int:
    """The torch seed of the patch head of SSL seed ``seed`` (:data:`HEAD_INIT_SCHEME`).

    .. code-block:: python

        torch.manual_seed(head_init_seed(0))
    """
    digest = hashlib.sha256(f"{HEAD_INIT_VERSION}:{int(seed)}".encode()).digest()
    return int.from_bytes(digest[:8], "little") >> 1


def patch_centres() -> tuple[np.ndarray, np.ndarray]:
    """Row and column pixel coordinates of the 256 patch centres in flattened (row-major) patch order.

    .. code-block:: python

        rows, cols = patch_centres()   # rows[0] = cols[0] = 7.5
    """
    rows, cols = np.indices(GRID, dtype=np.float64)
    return (PATCH * rows + (PATCH - 1) / 2).ravel(), (PATCH * cols + (PATCH - 1) / 2).ravel()


@lru_cache(maxsize=16)
def eligible_patches(alpha_eff_mrad: float) -> np.ndarray:
    """Patch centres A7 accepts as sites at this effective α: edge distance ≥ 2 px and radius > r_DB (read-only).

    .. code-block:: python

        eligible_patches(2.1).sum()   # 256
        eligible_patches(4.2).sum()   # 253: three centres lie within r_DB = 11.7 px of A7's beam centre (128, 128)
    """
    rows, cols = patch_centres()
    ok = a7.accepted_sites(rows, cols, np.full(N_PATCHES, np.inf), a7.direct_beam_radius_px(float(alpha_eff_mrad)))
    ok.setflags(write=False)
    return ok


def patch_regions() -> np.ndarray:
    """The detector region index (into :data:`REGIONS`) of each patch, by its centre's radius from (128, 128).

    .. code-block:: python

        np.bincount(patch_regions())   # patches per region
    """
    rows, cols = patch_centres()
    radius = np.hypot(rows - a7.CENTER[0], cols - a7.CENTER[1])
    return np.digitize(radius, REGION_EDGES[1:-1])


@dataclass(frozen=True)
class BatchMasks:
    """The masked slot ``slots[p]`` (0 or 1) and Boolean patch mask ``masks[p]`` (256) of each batch position.

    .. code-block:: python

        masks = masker.batch(batch)
        masks.masks.sum(axis=1)   # masked patches per example
    """

    slots: np.ndarray
    masks: np.ndarray

    def digest(self) -> str:
        """SHA-256 over the slots and masks (the identity of one update's masks).

        .. code-block:: python

            masks.digest()
        """
        h = hashlib.sha256(np.ascontiguousarray(self.slots, dtype="<i8").tobytes())
        h.update(np.packbits(self.masks, axis=None).tobytes())
        return h.hexdigest()

    def summary(self) -> dict[str, Any]:
        """Logged mask counts: tokens, examples per slot, tokens per detector region and the digest.

        .. code-block:: python

            masks.summary()["masked_tokens"]
        """
        per_region = np.bincount(patch_regions()[np.nonzero(self.masks)[1]], minlength=len(REGIONS))
        return {"masked_tokens": int(self.masks.sum()), "masked_images": int(self.masks.any(axis=1).sum()),
                "masked_slot0": int((self.slots == 0).sum()), "masked_slot1": int((self.slots == 1).sum()),
                **{f"masked_{name}": int(n) for name, n in zip(REGIONS, per_region, strict=True)},
                "mask_sha256": self.digest()}


class PatchMasker:
    """Keyed masked-slot and patch-mask draws for one SSL seed (:data:`MASK_SCHEME`).

    Parameters
    ----------
    logical_ids : Sequence[str]
        The sampler's logical training keys.
    seed : int
        SSL seed.
    ratio : float
        Share of eligible patch centres to mask.

    .. code-block:: python

        masker = PatchMasker(sampler.logical_ids, 0, 0.3)
        masks = masker.batch(sampler.batch(0))
    """

    def __init__(self, logical_ids: Sequence[str], seed: int, ratio: float) -> None:
        self.seed, self.ratio = int(seed), float(ratio)
        ids = sorted(logical_ids)
        self.logical_ids = ids
        permutation = key_rng("slot", self.seed).permutation(len(ids))
        self._rank = {ids[i]: position for position, i in enumerate(permutation)}

    def slot(self, logical_id: str, epoch: int, occurrence: int = 0) -> int:
        """The masked global slot of one visit.

        .. code-block:: python

            masker.slot("uuid/a2/d260", epoch=1)
        """
        return (self._rank[logical_id] + int(epoch) + int(occurrence)) % N_GLOBAL

    def indices(self, logical_id: str, epoch: int, occurrence: int, slot: int, alpha_eff_mrad: float) -> np.ndarray:
        """Sorted masked patch indices of one visit's slot.

        .. code-block:: python

            masker.indices("uuid/a2/d260", 0, 0, 1, 2.0)   # 77 of the 256 eligible centres
        """
        eligible = np.flatnonzero(eligible_patches(float(alpha_eff_mrad)))
        count = round(self.ratio * len(eligible))
        chosen = key_rng("mask", self.seed, int(epoch), int(occurrence), logical_id, int(slot)).choice(
            eligible, size=count, replace=False)
        return np.sort(chosen)

    def batch(self, batch: QuartetBatch) -> BatchMasks:
        """The masks of every example of a realized batch, in batch-position order.

        .. code-block:: python

            masks = masker.batch(batch)
        """
        views = batch.views
        first = views[views["slot"] == 0].sort_values("position")
        alpha = views.set_index(["slot", "position"])["semiangle_effective_mrad"]
        slots = np.zeros(len(first), dtype=np.int64)
        masks = np.zeros((len(first), N_PATCHES), dtype=bool)
        for row in first.itertuples():
            p = int(row.position)
            g = self.slot(str(row.logical_id), int(row.epoch), int(row.occurrence))
            slots[p] = g
            masks[p, self.indices(str(row.logical_id), int(row.epoch), int(row.occurrence), g,
                                  float(alpha.loc[(g, p)]))] = True
        return BatchMasks(slots, masks)


# ---------------------------------------------------------------------------------------------------------------------
# Sinkhorn-Knopp and the masked cross-entropy
# ---------------------------------------------------------------------------------------------------------------------


@torch.no_grad()
def local_sinkhorn(teacher_output: Tensor, teacher_temp: float, n_masked: int,
                   n_iterations: int = SINKHORN_ITERATIONS) -> Tensor:
    """The pinned ``SinkhornKnoppTeacher.forward`` for one process: ``B`` is the local masked count, no reduction.

    The pinned function calls ``dist.all_reduce(B)`` even without a process group; on one rank every reduction is the
    identity, so this line-by-line copy leaves them out.

    Parameters
    ----------
    teacher_output : Tensor
        ``(M, K)`` patch-head logits of the masked tokens.
    teacher_temp : float
        Teacher temperature.
    n_masked : int
        ``M``, the masked tokens of this rank.
    n_iterations : int
        Sinkhorn iterations (3).

    Returns
    -------
    Tensor
        ``(M, K)`` FP32 targets; each row sums to 1.

    .. code-block:: python

        targets = local_sinkhorn(logits, 0.04, len(logits))
    """
    teacher_output = teacher_output.float()
    q = torch.exp(teacher_output / teacher_temp).t()   # K x M
    b = torch.full((1,), int(n_masked), dtype=torch.long, device=q.device)
    k = q.shape[0]
    q /= torch.sum(q)
    for _ in range(n_iterations):
        # Rows: total weight per prototype 1/K; columns: total weight per masked token 1/M.
        q /= torch.sum(q, dim=1, keepdim=True)
        q /= k
        q /= torch.sum(q, dim=0, keepdim=True)
        q /= b
    q *= b
    return q.t()


def pinned_sinkhorn_one_rank(teacher_output: Tensor, teacher_temp: float, n_masked: int,
                             n_iterations: int = SINKHORN_ITERATIONS) -> Tensor:
    """The pinned ``SinkhornKnoppTeacher`` run inside a one-rank ``gloo`` process group (a check, not training).

    The group uses an in-process ``HashStore`` (no TCP port), so the check can run more than once per process.

    Raises
    ------
    RuntimeError
        If a process group is already initialized (the check owns its group).

    .. code-block:: python

        reference = pinned_sinkhorn_one_rank(logits.cpu(), 0.04, len(logits))
    """
    if dist.is_initialized():
        raise RuntimeError("a process group is already initialized")
    dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)
    try:
        count = torch.full((1,), int(n_masked), dtype=torch.long, device=teacher_output.device)
        return SinkhornKnoppTeacher()(teacher_output, teacher_temp, count, n_iterations=n_iterations)
    finally:
        dist.destroy_process_group()


def masked_patch_loss(student_logits: Tensor, teacher_probs: Tensor, image_index: Tensor, n_images: int,
                      student_temp: float) -> tuple[Tensor, Tensor]:
    """Cross-entropy at masked tokens only, weighted 1/n_i within image i, averaged over contributing images (FP32).

    DINOv3's ``forward_masked`` with ``masks_weight = 1/n_i``; it divides by every image of the batch, this by the
    contributing images (the same when every image has a masked token, as in training). No masked token gives 0.

    Parameters
    ----------
    student_logits, teacher_probs : Tensor
        ``(M, K)`` student patch-head logits and teacher targets of the masked tokens, in the same order.
    image_index : Tensor
        ``(M,)`` batch position of each masked token.
    n_images : int
        Batch size.
    student_temp : float
        Student temperature.

    Returns
    -------
    tuple[Tensor, Tensor]
        The scalar loss and the ``(n_images,)`` per-image mean cross-entropy (0 for images without masked tokens).

    .. code-block:: python

        loss, per_image = masked_patch_loss(s_logits, t_probs, img, 32, 0.1)
    """
    if student_logits.shape != teacher_probs.shape or student_logits.shape[0] != image_index.shape[0]:
        raise ValueError(f"student {tuple(student_logits.shape)}, teacher {tuple(teacher_probs.shape)} and index "
                         f"{tuple(image_index.shape)} disagree")
    counts = torch.bincount(image_index, minlength=n_images)
    if len(image_index) == 0:
        return student_logits.sum() * 0.0, torch.zeros(n_images, dtype=student_logits.dtype,
                                                        device=student_logits.device)
    log_likelihood = lossfunc(teacher_probs, student_logits, student_temp)   # sum_k t log softmax(s / τ)
    weight = 1.0 / counts[image_index].to(log_likelihood.dtype)
    contributing = (counts > 0).sum()
    loss = -(log_likelihood * weight).sum() / contributing
    per_image = torch.zeros(n_images, dtype=log_likelihood.dtype, device=student_logits.device).index_add(
        0, image_index, (-log_likelihood * weight).detach())
    return loss, per_image


def gather_rows(masks: BatchMasks, device: torch.device) -> dict[str, Tensor]:
    """Row indices pairing each masked token with its teacher and student token.

    Masked tokens are ordered by batch position, then patch index. ``teacher`` indexes the flattened teacher patch
    tokens of the two globals ``(slot · B + position) · 256 + patch``; ``student`` indexes the masked forward's tokens
    ``position · 256 + patch``.

    .. code-block:: python

        rows = gather_rows(masks, x.device)
    """
    mask = torch.from_numpy(masks.masks).to(device)
    slots = torch.from_numpy(masks.slots).to(device)
    n_images, n_patches = mask.shape
    image, patch = torch.nonzero(mask, as_tuple=True)
    return {"image": image, "patch": patch, "slot": slots[image],
            "teacher": (slots[image] * n_images + image) * n_patches + patch, "student": image * n_patches + patch,
            "mask": mask, "slots": slots}


# ---------------------------------------------------------------------------------------------------------------------
# Model, optimizer and loss
# ---------------------------------------------------------------------------------------------------------------------


def build_model(v1: Mapping[str, Any], seed: int, device: torch.device | str, patch: PatchSettings | None
                ) -> tuple[SSLModel, dict[str, Any]]:
    """V1's initial model of an SSL seed, plus (treatment) a patch head from its own keyed generator.

    V1's ``build_ssl_model`` draws LoRA A and the DINO head first; the patch head is drawn afterwards inside a forked
    generator, so the global part equals V1's for every seed. The teacher's patch head is a clone of the student's.

    .. code-block:: python

        model, report = build_model(v1, 0, "cuda", patch)
    """
    model, report = build_ssl_model(v1, seed, "cpu")
    if patch is not None:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(head_init_seed(seed))
            head = build_head(patch.head, model.student["backbone"].embed_dim)
        model.student["patch_head"] = head.requires_grad_(True)
        model.teacher["patch_head"] = copy.deepcopy(head).requires_grad_(False)
        report = report | {"patch_head_seed": head_init_seed(seed), "patch_head_scheme": HEAD_INIT_SCHEME}
    return model.to(device).train(), report


def build_v2_optimizer(model: SSLModel, optim: Mapping[str, Any]) -> torch.optim.AdamW:
    """V1's AdamW for the control; for the treatment the same with the patch head added and its prototypes frozen.

    Treatment groups: ``student`` (every other trainable tensor, patch-head MLP included), ``dino_head.last_layer``
    and ``patch_head.last_layer`` (``is_last_layer``: both follow V1's prototype-freeze LR).

    .. code-block:: python

        optimizer = build_v2_optimizer(model, v1["model"]["optim"])
    """
    if "patch_head" not in model.student:
        return build_optimizer(model, optim)
    groups: dict[str, list[Tensor]] = {"student": [], **{name: [] for name in LAST_LAYERS}}
    for name, p in model.student.named_parameters():
        if p.requires_grad:
            group = next((g for g in LAST_LAYERS if name.startswith(g + ".")), "student")
            groups[group].append(p)
    params = [{"params": ps, "is_last_layer": name != "student", "name": name} for name, ps in groups.items()]
    return torch.optim.AdamW(params, lr=0.0, betas=tuple(float(b) for b in optim["adamw_betas"]),
                             weight_decay=float(optim["weight_decay"]))


@torch.no_grad()
def teacher_pass(teacher: nn.ModuleDict, x: Tensor, teacher_temp: float, model: SSLModel, precision: str
                 ) -> dict[str, Tensor]:
    """V1's ``teacher_targets`` (the same operations) that also keeps the two globals' patch tokens.

    Returns
    -------
    dict[str, Tensor]
        ``cls``, ``logits`` and ``probs`` as V1 (FP32, ``(2, B, ...)``), and ``patches`` ``(2B, 256, D)`` in slot-major
        order, in the forward's dtype.

    .. code-block:: python

        out = teacher_pass(model.teacher, x[:2], 0.04, model, "bf16")
    """
    n_views, batch = x.shape[:2]
    with precision_scope(precision, x.device.type):
        out = teacher["backbone"].forward_features(x.flatten(0, 1))
        cls = out["x_norm_clstoken"]
        logits = teacher["dino_head"](cls)
    with precision_scope("fp32", x.device.type):
        probs = model.dino_loss.sinkhorn_knopp_teacher(logits.float(), teacher_temp=teacher_temp,
                                                       n_iterations=SINKHORN_ITERATIONS)
    return {"cls": cls.float().unflatten(0, (n_views, batch)), "logits": logits.float().unflatten(0, (n_views, batch)),
            "probs": probs.unflatten(0, (n_views, batch)), "patches": out["x_norm_patchtokens"]}


def v2_losses(model: SSLModel, x: Tensor, teacher_temp: float, precision: str, masks: BatchMasks | None,
              patch: PatchSettings | None) -> tuple[Tensor, dict[str, Tensor]]:
    """The update's loss: V1's ``SSLModel.losses`` operations, plus ``λ L_patch`` when ``masks`` is given.

    Parameters
    ----------
    model : SSLModel
        Student and teacher (with ``patch_head`` for the treatment).
    x : Tensor
        ``(4, B, 3, H, W)`` realized views on the device: the teacher reads slots 0-1, the student 0-3.
    teacher_temp : float
        Teacher temperature of this update (both heads).
    precision : str
        Forward precision of encoders and heads.
    masks : BatchMasks or None
        The update's masks; None for the global control.
    patch : PatchSettings or None
        The patch recipe; None for the global control.

    Returns
    -------
    total : Tensor
        Scalar to back-propagate.
    terms : dict[str, Tensor]
        V1's terms; with masks also ``global``, ``patch``, ``patch_per_image`` and the detached masked tokens, logits,
        targets and indices (``patch_*``).

    .. code-block:: python

        total, terms = v2_losses(model, x, 0.04, "bf16", masker.batch(batch), patch)
    """
    if x.shape[0] != N_SLOTS:
        raise ValueError(f"expected (4, B, ...) views, got {tuple(x.shape)}")
    if (masks is None) != (patch is None):
        raise ValueError("the patch recipe and the masks go together (both None for the global control)")
    device_type = x.device.type
    teacher = teacher_pass(model.teacher, x[:N_GLOBAL], teacher_temp, model, precision)
    n_views, batch = x.shape[:2]
    with precision_scope(precision, device_type):
        cls = model.student["backbone"].forward_features(x.flatten(0, 1))["x_norm_clstoken"]
        logits = model.student["dino_head"](cls)
    cls, logits = cls.float().unflatten(0, (n_views, batch)), logits.float().unflatten(0, (n_views, batch))
    with precision_scope("fp32", device_type):
        total, terms = combine_losses(logits, teacher["probs"], cls[:N_GLOBAL], model.dino_loss, model.koleo_loss,
                                      model.koleo_weight)
        terms["pair_ce"] = pair_cross_entropies(logits.detach(), teacher["probs"], model.dino_loss.student_temp)
    terms |= {f"teacher_{k}": v for k, v in teacher.items() if k != "patches"}
    terms |= {"student_cls": cls.detach(), "student_logits": logits.detach()}
    if masks is None:
        return total, terms

    rows = gather_rows(masks, x.device)
    n_masked = int(rows["image"].numel())
    with torch.no_grad():
        t_tokens = teacher["patches"].flatten(0, 1)[rows["teacher"]]
        with precision_scope(precision, device_type):
            t_logits = model.teacher["patch_head"](t_tokens)
        with precision_scope("fp32", device_type):
            t_probs = local_sinkhorn(t_logits.float(), teacher_temp, n_masked, patch.sinkhorn_iterations)
    # The masked slot of each example: the same realized tensor the teacher read unmasked.
    x_masked = x[rows["slots"], torch.arange(batch, device=x.device)]
    with precision_scope(precision, device_type):
        s_out = model.student["backbone"].forward_features(x_masked, masks=rows["mask"])
        s_tokens = s_out["x_norm_patchtokens"].flatten(0, 1)[rows["student"]]
        s_logits = model.student["patch_head"](s_tokens)
    with precision_scope("fp32", device_type):
        patch_loss, per_image = masked_patch_loss(s_logits.float(), t_probs, rows["image"], batch, patch.student_temp)
        terms["global"] = total.detach()
        total = total + patch.weight * patch_loss
    terms |= {"patch": patch_loss, "patch_per_image": per_image, "patch_teacher_probs": t_probs,
              "patch_teacher_logits": t_logits.float(), "patch_student_logits": s_logits.detach().float(),
              "patch_teacher_tokens": t_tokens.float(), "patch_student_tokens": s_tokens.detach().float(),
              "patch_image": rows["image"], "patch_index": rows["patch"], "patch_slot": rows["slot"]}
    return total, terms


@torch.no_grad()
def patch_diagnostics(terms: Mapping[str, Tensor]) -> dict[str, Tensor]:
    """Patch-target entropy, marginal perplexity and prototype use, and token variance of one update.

    .. code-block:: python

        patch_diagnostics(terms)["patch_prototypes_used"]
    """
    probs = terms["patch_teacher_probs"]
    return {"patch_teacher_entropy": torch.special.entr(probs).sum(dim=-1).mean(),
            "patch_teacher_marginal_perplexity": torch.special.entr(probs.mean(dim=0)).sum().exp(),
            "patch_prototypes_used": torch.unique(probs.argmax(dim=-1)).numel() * torch.ones((), device=probs.device),
            "patch_teacher_token_variance": terms["patch_teacher_tokens"].var(dim=0, correction=0).mean(),
            "patch_student_token_variance": terms["patch_student_tokens"].var(dim=0, correction=0).mean()}


class PatchTrainer(SSLTrainer):
    """V1's update and clock with the optional masked-patch loss (``patch=None``: the global control).

    The step is V1's ``SSLTrainer.step`` with :func:`v2_losses`: the trainer-boundary checks and KoLeo pools, one
    backward, per-module clipping (the patch head is a module of its own), one host transfer to validate every logged
    value, AdamW with V1's group LRs, the post-step EMA and the clock. It also times the CPU-side boundary checks and
    mask draws (``verify_seconds``) and counts masked updates per patch (``mask_counts``).

    .. code-block:: python

        trainer = PatchTrainer(model, optimizer, schedules, precision="bf16", clip_grad=3.0, patch=patch,
                               masker=masker)
    """

    def __init__(self, model: SSLModel, optimizer: torch.optim.AdamW, schedules: Mapping[str, np.ndarray], *,
                 precision: str, clip_grad: float, patch: PatchSettings | None, masker: PatchMasker | None) -> None:
        super().__init__(model, optimizer, schedules, precision=precision, clip_grad=clip_grad)
        if (patch is None) != (masker is None) or (patch is None) == ("patch_head" in model.student):
            raise ValueError("the treatment needs a patch recipe, a masker and a patch head; the control none of them")
        self.patch, self.masker = patch, masker
        self.mask_counts = np.zeros(N_PATCHES, dtype=np.int64)

    def step(self, batch: QuartetBatch) -> StepResult:
        """One attempted update (see the class docstring); a non-finite value skips it as in V1.

        .. code-block:: python

            result = trainer.step(batch)
        """
        started = time.perf_counter()
        encoder_inputs(batch)   # per-view hashes, realization certificates and slot identities
        distinct = koleo_pools(batch)
        masks = self.masker.batch(batch) if self.masker is not None else None
        verify_seconds = time.perf_counter() - started
        x = batch.x.to(self.device, non_blocking=True)
        values = self.values()
        self.optimizer.zero_grad(set_to_none=True)
        total, terms = v2_losses(self.model, x, values["teacher_temp"], self.precision, masks, self.patch)
        total.backward()
        norms = {f"{name}_grad_norm": torch.nn.utils.clip_grad_norm_(module.parameters(), self.clip_grad)
                 for name, module in self.model.student.items()}
        scalars = {"loss": total, **{k: terms[k] for k in GLOBAL_TERMS},
                   **{f"ce_t{t}_s{s}": terms["pair_ce"][i] for i, (t, s) in enumerate(PAIRS)}, **norms,
                   **diagnostics(terms)}
        if masks is not None:
            scalars |= {"global_loss": terms["global"], "patch_loss": terms["patch"], **patch_diagnostics(terms)}
        # One device-to-host transfer; validate before changing either model or AdamW's moments.
        host = torch.stack([v.detach().float() for v in scalars.values()]).tolist()
        metrics: dict[str, Any] = dict(zip(scalars, host, strict=True))
        non_finite = [name for name, value in metrics.items() if not math.isfinite(value)]
        metrics |= {"update_index": self.update_index, "examples": int(x.shape[1]), "koleo_pool_distinct": distinct,
                    **values, "non_finite": ",".join(non_finite), "verify_seconds": verify_seconds}
        if masks is not None:
            metrics |= {"patch_weight": self.patch.weight, **masks.summary()}
        if non_finite:
            self.optimizer.zero_grad(set_to_none=True)
            return StepResult(False, metrics, terms)
        for group in self.optimizer.param_groups:
            group["lr"] = values["last_layer_lr"] if group["is_last_layer"] else values["lr"]
        self.optimizer.step()
        self.model.update_teacher(values["momentum"])
        self.update_index += 1
        if masks is not None:
            self.mask_counts += masks.masks.sum(axis=0)
        return StepResult(True, metrics, terms)


def new_trainer(v1: Mapping[str, Any], seed: int, schedules: Mapping[str, np.ndarray], device: torch.device,
                precision: str, patch: PatchSettings | None, masker: PatchMasker | None) -> PatchTrainer:
    """The initial model, optimizer and clock of one arm and SSL seed (control: ``patch=None, masker=None``).

    .. code-block:: python

        trainer = new_trainer(v1, 0, schedules, device, "bf16", None, None)   # the global control
    """
    model, _ = build_model(v1, seed, device, patch)
    return PatchTrainer(model, build_v2_optimizer(model, v1["model"]["optim"]), schedules, precision=precision,
                        clip_grad=float(v1["model"]["optim"]["clip_grad"]), patch=patch, masker=masker)
