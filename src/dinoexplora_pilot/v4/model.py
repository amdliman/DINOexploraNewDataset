"""V4 SSL model: parameterization, optimizer groups, the DINO + KoLeo + iBOT (+ Gram) objective and parameter audits.

**Parameterization** (every arm, one SSL seed gives one initial state): blocks 0 and 11 trained entirely; rank-32
Q/V LoRA (``lora.LoRAQKV``, scale 1/32, B = 0) in blocks 1-10; every LayerNorm, the CLS and storage (register) tokens;
both SSL heads. ``patch_embed.proj`` (weight and bias) is trainable at 0.2 x the scheduled backbone LR except in M2,
where it is frozen exactly. The mask token and all other backbone tensors are frozen.

**Objective** per update, with the two teacher views moved to the front of each example's slot order (original IDs
kept): V1's ``combine_losses`` (DINO cross-entropy over the six (teacher, different student) pairs with Sinkhorn
targets, plus ``0.1 (R0 + R1)`` KoLeo on the two teacher-slot student CLS tokens), plus ``1 x`` per-image masked iBOT
cross-entropy (V2 operations, separate 4,096-prototype head, the teacher's unmasked patch at the same slot and
index), plus, while Gram is active, ``2 x L_Gram``:

    L_Gram = mean_images mean_{i,j} (z_s,i . z_s,j - z_g,i . z_g,j)^2,

over the 256 L2-normalized final-norm patch tokens of both teacher-slot images, FP32, with ``z_g`` from the frozen
EMA snapshot of update 300.

.. code-block:: python

    model = build_model(cfg, v1, seed=0, train_patch_embed=True, device="cuda")
    optimizer = build_optimizer(model, v1["model"]["optim"], 0.2)
"""

import copy
import hashlib
import math
import re
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn

from dinoexplora_pilot.v4.common import require

INIT_PREFIX = "v4-ssl-init-v1"
PATCH_HEAD_PREFIX = "v4-patch-head-v1"
MODULES = ("backbone", "dino_head", "patch_head")


def keyed_seed(prefix: str, seed: int) -> int:
    """``int.from_bytes(SHA-256('<prefix>:<seed>')[:8], 'little') >> 1``.

    .. code-block:: python

        torch.manual_seed(keyed_seed(INIT_PREFIX, 0))
    """
    return int.from_bytes(hashlib.sha256(f"{prefix}:{int(seed)}".encode()).digest()[:8], "little") >> 1


def parameterize(backbone: nn.Module, ssl: Mapping[str, Any], train_patch_embed: bool) -> nn.Module:
    """Apply the V4 trainable set in place (module docstring); LoRA A draws use the global CPU generator.

    .. code-block:: python

        parameterize(build_backbone(v1["backbone"])[0], cfg["ssl"], train_patch_embed=True)
    """
    from dinoexplora_pilot.lora import LoRAQKV

    n = backbone.n_blocks
    lora, full = set(ssl["lora"]["blocks"]), set(ssl["full_blocks"])
    require(lora.isdisjoint(full) and lora | full == set(range(n)), "every block must be either LoRA or full")
    backbone.requires_grad_(False)
    for k, block in enumerate(backbone.blocks):
        if k in full:
            block.requires_grad_(True)
        else:
            block.attn.qkv = LoRAQKV(block.attn.qkv, int(ssl["lora"]["rank"]), float(ssl["lora"]["alpha"]))
    for module in backbone.modules():
        if isinstance(module, nn.LayerNorm):
            module.requires_grad_(True)
    for name in ssl["trainable_tokens"]:
        getattr(backbone, name).requires_grad_(True)
    backbone.patch_embed.proj.requires_grad_(bool(train_patch_embed))
    backbone.mask_token.requires_grad_(False)
    return backbone


def expected_trainable(name: str, ssl: Mapping[str, Any], train_patch_embed: bool) -> bool:
    """The intended trainable status of one student parameter, from its name alone (an independent audit rule).

    .. code-block:: python

        expected_trainable("backbone.blocks.3.attn.qkv.lora_B_v", cfg["ssl"], True)   # True
    """
    if not name.startswith("backbone."):
        return True                                                    # both SSL heads
    name = name[len("backbone."):]
    full = "|".join(str(b) for b in ssl["full_blocks"])
    if re.match(rf"blocks\.({full})\.", name):
        return True
    if re.search(r"\.lora_[AB]_[qv]$", name) or re.search(r"(^|\.)norm\d?\.(weight|bias)$", name):
        return True
    if name in ssl["trainable_tokens"]:
        return True
    if name.startswith("patch_embed.proj."):
        return bool(train_patch_embed)
    return False


def build_model(cfg: Mapping[str, Any], v1: Mapping[str, Any], seed: int, train_patch_embed: bool,
                device: torch.device | str) -> Any:
    """The initial student, EMA teacher and heads of one SSL seed (identical across arms apart from the patch flag).

    .. code-block:: python

        model = build_model(cfg, v1, 0, True, "cuda")
    """
    from dinoexplora_pilot.backbone import build_backbone
    from dinoexplora_pilot.ssl import SSLModel, build_head

    backbone, _ = build_backbone(v1["backbone"], "cpu")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(keyed_seed(INIT_PREFIX, seed))
        parameterize(backbone, cfg["ssl"], train_patch_embed)
        head = build_head(v1["model"]["head"], backbone.embed_dim)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(keyed_seed(PATCH_HEAD_PREFIX, seed))
        patch_head = build_head(cfg["ssl"]["patch_head"], backbone.embed_dim)
    model = SSLModel(backbone, head, v1["model"]["ssl"])
    model.student["patch_head"] = patch_head.requires_grad_(True)
    model.teacher["patch_head"] = copy.deepcopy(patch_head).requires_grad_(False)
    return model.to(device).train()


def build_optimizer(model: nn.Module, optim: Mapping[str, Any], patch_embed_ratio: float) -> torch.optim.AdamW:
    """AdamW over exactly the trainable student tensors, with a per-group LR scale.

    Groups: ``backbone`` (1x), ``patch_embed`` (``patch_embed_ratio`` x, absent when frozen), ``heads`` (1x),
    ``dino_head.last_layer`` and ``patch_head.last_layer`` (prototype LR, frozen at the start as in V1).

    .. code-block:: python

        optimizer = build_optimizer(model, v1["model"]["optim"], 0.2)
    """
    names = ("backbone", "patch_embed", "heads", "dino_head.last_layer", "patch_head.last_layer")
    groups: dict[str, list[tuple[str, Tensor]]] = {g: [] for g in names}
    for name, p in model.student.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith(("dino_head.last_layer.", "patch_head.last_layer.")):
            group = name.split(".last_layer.")[0] + ".last_layer"
        elif name.startswith("backbone.patch_embed."):
            group = "patch_embed"
        elif name.startswith("backbone."):
            group = "backbone"
        else:
            group = "heads"
        groups[group].append((name, p))
    params = [{"params": [p for _, p in ps], "param_names": [n for n, _ in ps], "name": g,
               "is_last_layer": g.endswith("last_layer"), "lr_scale": float(patch_embed_ratio) if g == "patch_embed"
               else 1.0} for g, ps in groups.items() if ps]
    return torch.optim.AdamW(params, lr=0.0, betas=tuple(float(b) for b in optim["adamw_betas"]),
                             weight_decay=float(optim["weight_decay"]))


def set_learning_rates(optimizer: torch.optim.Optimizer, lr: float, last_layer_lr: float) -> dict[str, float]:
    """Scheduled LRs times each group's fixed scale (the patch-projection ratio holds at every update).

    .. code-block:: python

        set_learning_rates(optimizer, 1.7e-4, 0.0)["patch_embed"]
    """
    out = {}
    for group in optimizer.param_groups:
        group["lr"] = (last_layer_lr if group["is_last_layer"] else lr) * group["lr_scale"]
        out[group["name"]] = group["lr"]
    return out


def permute_views(x: Tensor, pairs: np.ndarray) -> tuple[Tensor, np.ndarray]:
    """Per example: the two teacher slots first, then the remaining two in original order.

    Returns the permuted ``(4, B, ...)`` tensor and the ``(B, 4)`` original slot IDs of each position.

    .. code-block:: python

        xp, order = permute_views(x, batch.pairs)
    """
    order = np.array([[a, b, *[s for s in range(4) if s not in (a, b)]] for a, b in pairs.tolist()], np.int64)
    index = torch.from_numpy(order.T.copy()).to(x.device)
    return x[index, torch.arange(x.shape[1], device=x.device)], order


def gram_loss(student_tokens: Tensor, anchor_tokens: Tensor) -> Tensor:
    """FP32 Gram matching of L2-normalized patch tokens ``(N, P, D)``: per-image mean squared difference, then mean.

    .. code-block:: python

        gram_loss(torch.randn(4, 256, 384), torch.randn(4, 256, 384))
    """
    zs = F.normalize(student_tokens.float(), dim=-1)
    zg = F.normalize(anchor_tokens.float(), dim=-1)
    diff = zs @ zs.transpose(1, 2) - zg @ zg.transpose(1, 2)
    return diff.square().mean(dim=(1, 2)).mean()


def v4_losses(model: nn.Module, x: Tensor, masked: np.ndarray, masks: np.ndarray, teacher_temp: float,
              precision: str, patch: Any, ibot_weight: float, anchor: nn.Module | None, gram_weight: float,
              gram_active: bool) -> tuple[Tensor, dict[str, Tensor]]:
    """The update's total loss and its components (module docstring).

    Parameters
    ----------
    x : Tensor
        ``(4, B, 3, H, W)`` permuted views: slots 0-1 are the two teacher views.
    masked : np.ndarray
        ``(B,)`` 0/1: the teacher view that gets the masked student pass.
    masks : np.ndarray
        ``(B, 256)`` Boolean patch masks of that view.
    anchor : nn.Module or None
        The frozen Gram teacher backbone (None before update 300).
    gram_active : bool
        Whether ``gram_weight x L_Gram`` enters the total (otherwise it is only measured, when an anchor exists).

    .. code-block:: python

        total, terms = v4_losses(model, xp, batch.masked, batch.masks, 0.04, "bf16", patch, 1.0, anchor, 2.0, True)
    """
    from dinoexplora_pilot.ssl import combine_losses, pair_cross_entropies, precision_scope
    from dinoexplora_pilot.v2.patch import BatchMasks, gather_rows, local_sinkhorn, masked_patch_loss, teacher_pass

    device_type = x.device.type
    n_views, batch = x.shape[:2]
    teacher = teacher_pass(model.teacher, x[:2], teacher_temp, model, precision)
    with precision_scope(precision, device_type):
        out = model.student["backbone"].forward_features(x.flatten(0, 1))
        cls = out["x_norm_clstoken"]
        logits = model.student["dino_head"](cls)
    s_tokens_global = out["x_norm_patchtokens"].unflatten(0, (n_views, batch))[:2].flatten(0, 1)
    cls, logits = cls.float().unflatten(0, (n_views, batch)), logits.float().unflatten(0, (n_views, batch))
    with precision_scope("fp32", device_type):
        dino_koleo, terms = combine_losses(logits, teacher["probs"], cls[:2], model.dino_loss, model.koleo_loss,
                                           model.koleo_weight)
        terms["pair_ce"] = pair_cross_entropies(logits.detach(), teacher["probs"], model.dino_loss.student_temp)
    terms["koleo"] = model.koleo_weight * (terms["koleo_0"] + terms["koleo_1"])
    # iBOT on one teacher view per example: the same realized image and patch as the unmasked teacher target.
    rows = gather_rows(BatchMasks(np.asarray(masked, np.int64), np.asarray(masks, bool)), x.device)
    n_masked = int(rows["image"].numel())
    with torch.no_grad():
        t_tokens = teacher["patches"].flatten(0, 1)[rows["teacher"]]
        with precision_scope(precision, device_type):
            t_logits = model.teacher["patch_head"](t_tokens)
        with precision_scope("fp32", device_type):
            t_probs = local_sinkhorn(t_logits.float(), teacher_temp, n_masked, patch.sinkhorn_iterations)
    x_masked = x[rows["slots"], torch.arange(batch, device=x.device)]
    with precision_scope(precision, device_type):
        s_out = model.student["backbone"].forward_features(x_masked, masks=rows["mask"])
        s_masked = s_out["x_norm_patchtokens"].flatten(0, 1)[rows["student"]]
        s_logits = model.student["patch_head"](s_masked)
    with precision_scope("fp32", device_type):
        ibot, per_image = masked_patch_loss(s_logits.float(), t_probs, rows["image"], batch, patch.student_temp)
    total = dino_koleo + ibot_weight * ibot
    terms |= {"dino_koleo": dino_koleo, "ibot": ibot, "ibot_per_image": per_image.detach(),
              "ibot_masked_tokens": torch.tensor(float(n_masked), device=x.device),
              "teacher_patches_masked_slot_check": (rows["slot"] == rows["slots"][rows["image"]]).all().float()}
    if anchor is not None:
        with torch.no_grad(), precision_scope(precision, device_type):
            g_tokens = anchor.forward_features(x[:2].flatten(0, 1))["x_norm_patchtokens"]
        with precision_scope("fp32", device_type):
            gram = gram_loss(s_tokens_global, g_tokens)
            drift = 1 - F.cosine_similarity(s_tokens_global.detach().float(), g_tokens.float(), dim=-1).mean()
        terms |= {"gram": gram if gram_active else gram.detach(), "gram_drift": drift}
        if gram_active:
            total = total + gram_weight * gram
    terms["total"] = total
    terms["student_cls"], terms["student_logits"] = cls.detach(), logits.detach()
    terms["teacher_probs"] = teacher["probs"]
    return total, terms


def component_gradients(terms: Mapping[str, Tensor], params: Sequence[Tensor], weights: Mapping[str, float]
                        ) -> dict[str, float]:
    """Gradient norm of each weighted loss component over the trainable backbone tensors, and its share.

    .. code-block:: python

        component_gradients(terms, backbone_params, {"dino": 1, "koleo": 1, "ibot": 1, "gram": 2})
    """
    out, norms = {}, {}
    for name, weight in weights.items():
        value = terms.get(name)
        if value is None or not value.requires_grad:
            continue
        grads = torch.autograd.grad(weight * value, params, retain_graph=True, allow_unused=True)
        norms[name] = float(torch.sqrt(sum((g.float() ** 2).sum() for g in grads if g is not None)))
    total = math.sqrt(sum(v * v for v in norms.values())) or 1.0
    for name, value in norms.items():
        out[f"grad_{name}"] = value
        out[f"grad_share_{name}"] = value / total
    return out


def tensor_digest(tensors: Mapping[str, Tensor]) -> str:
    """SHA-256 over names, dtypes, shapes and bytes of a state dict (CPU copies).

    .. code-block:: python

        tensor_digest(model.teacher["backbone"].state_dict())
    """
    h = hashlib.sha256()
    for name in sorted(tensors):
        t = tensors[name].detach().to("cpu").contiguous()
        h.update(f"{name}|{t.dtype}|{tuple(t.shape)}|".encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes() if t.numel() else b"")
    return h.hexdigest()


def membership_audit(model: nn.Module, optimizer: torch.optim.Optimizer, ssl: Mapping[str, Any],
                     train_patch_embed: bool) -> list[dict[str, Any]]:
    """Per student parameter: intended vs actual trainable flag, optimizer group and LR scale.

    Raises
    ------
    V4Error
        If any flag or membership disagrees with the name rule.

    .. code-block:: python

        rows = membership_audit(model, optimizer, cfg["ssl"], True)
    """
    group_of = {name: (g["name"], g["lr_scale"]) for g in optimizer.param_groups for name in g["param_names"]}
    rows = []
    for name, p in model.student.named_parameters():
        expected = expected_trainable(name, ssl, train_patch_embed)
        group, scale = group_of.get(name, ("", 0.0))
        rows.append({"name": name, "numel": p.numel(), "expected_trainable": expected,
                     "requires_grad": bool(p.requires_grad), "group": group, "lr_scale": scale})
        require(expected == bool(p.requires_grad) == bool(group), f"trainable set differs at {name}")
        if name.startswith("backbone.patch_embed."):
            require(scale == (float(ssl["patch_embed_lr_ratio"]) if train_patch_embed else 0.0),
                    f"patch projection LR scale {scale}")
    require(not model.student["backbone"].mask_token.requires_grad, "the mask token must stay frozen")
    return rows


def inert_names(model: nn.Module) -> set[str]:
    """Student tensors that cannot receive gradient by construction: fused ``qkv`` biases whose ``bias_mask`` is all
    zero (the released ViT-S/16 has no QKV bias), so training them is a recorded no-op.

    .. code-block:: python

        inert_names(model)   # {'backbone.blocks.0.attn.qkv.bias', 'backbone.blocks.11.attn.qkv.bias'}
    """
    out = set()
    for name, module in model.student.named_modules():
        mask = getattr(module, "bias_mask", None)
        if mask is not None and not mask.any():
            out.add(f"{name}.bias")
    return out


def gradient_audit(model: nn.Module) -> dict[str, Any]:
    """After one backward: every trainable tensor has a finite gradient, no frozen tensor has one.

    LoRA A has an exactly zero gradient while B = 0 (first update), as have structurally inert tensors
    (:func:`inert_names`); both are reported, not refused.

    .. code-block:: python

        gradient_audit(model)["zero_gradient"]
    """
    missing, nonfinite, zero, frozen_with_grad = [], [], [], []
    for name, p in model.student.named_parameters():
        if p.requires_grad:
            if p.grad is None:
                missing.append(name)
            elif not torch.isfinite(p.grad).all():
                nonfinite.append(name)
            elif not p.grad.any():
                zero.append(name)
        elif p.grad is not None:
            frozen_with_grad.append(name)
    require(not missing and not nonfinite and not frozen_with_grad,
            f"gradient audit: missing {missing[:3]}, non-finite {nonfinite[:3]}, frozen {frozen_with_grad[:3]}")
    inert = inert_names(model)
    unexpected_zero = [n for n in zero if not re.search(r"lora_A_[qv]$", n) and "last_layer" not in n
                       and n not in inert]
    require(not unexpected_zero, f"trainable tensors without gradient signal: {unexpected_zero[:3]}")
    return {"missing": missing, "nonfinite": nonfinite, "zero_gradient": zero, "inert": sorted(inert)}


def change_audit(model: nn.Module, initial: Mapping[str, Tensor], pretrained: Mapping[str, Tensor]
                 ) -> list[dict[str, Any]]:
    """After training: each trainable tensor changed; each frozen backbone tensor equals the pretrained one; the
    teacher tracks the student (EMA) on trainable tensors and equals it on frozen ones.

    Parameters
    ----------
    initial : Mapping[str, Tensor]
        Student state at update 0 (CPU).
    pretrained : Mapping[str, Tensor]
        The pretrained backbone state (CPU), by backbone name.

    .. code-block:: python

        rows = change_audit(model, initial_state, pretrained_state)
    """
    teacher = dict(model.teacher.named_parameters())
    inert = inert_names(model)
    rows = []
    for name, p in model.student.named_parameters():
        now, start, t = p.detach().cpu(), initial[name], teacher[name].detach().cpu()
        row = {"name": name, "trainable": bool(p.requires_grad),
               "changed": bool(not torch.equal(now, start)),
               "relative_change": float((now - start).norm() / (start.norm() + 1e-12)),
               "teacher_student_relative_gap": float((t - now).norm() / (now.norm() + 1e-12)),
               "teacher_changed": bool(not torch.equal(t, start))}
        short = name[len("backbone."):] if name.startswith("backbone.") else None
        if short is not None and short in pretrained:
            row["equals_pretrained"] = bool(torch.equal(now, pretrained[short]))
        row["inert"] = name in inert
        if p.requires_grad and not row["inert"]:
            require(row["changed"] and row["teacher_changed"], f"trainable tensor did not change: {name}")
        elif p.requires_grad:
            require(not row["changed"], f"inert tensor changed: {name}")
        else:
            require(not row["changed"] and torch.equal(t, now), f"frozen tensor changed: {name}")
            if "equals_pretrained" in row:
                require(row["equals_pretrained"], f"frozen tensor differs from pretrained: {name}")
        rows.append(row)
    return rows


@torch.no_grad()
def feature_drift(backbone: nn.Module, reference: nn.Module, x: Tensor, precision: str) -> float:
    """Mean cosine distance between patch tokens of ``backbone`` and the pretrained ``reference`` on fixed images.

    .. code-block:: python

        feature_drift(model.teacher["backbone"], pretrained, audit_images, "bf16")
    """
    from dinoexplora_pilot.ssl import precision_scope

    with precision_scope(precision, x.device.type):
        a = backbone.forward_features(x)["x_norm_patchtokens"].float()
        b = reference.forward_features(x)["x_norm_patchtokens"].float()
    return float(1 - F.cosine_similarity(a, b, dim=-1).mean())
