"""ExPLoRA parameter scheme on the DINOv3 ViT-S/16 student (Stage 5).

:func:`apply_explora` freezes the pretrained backbone, then

- adds rank-32 LoRA to the **Q and V rows** of the fused QKV of blocks 0-10 (0-based); K, ``attn.proj``, the MLP and
  LayerScale of those blocks stay frozen;
- trains block 11 entirely;
- trains every LayerNorm (``norm1``/``norm2`` of every block and the final ``norm``) and the CLS and storage tokens;
- keeps the patch embedding and the (unused) mask token frozen.

**Fused QKV.** DINOv3 computes q, k and v with one ``LinearKMaskedBias`` (384 → 1152, output rows ``[q | k | v]``, bias
multiplied by ``bias_mask``; the checkpoint's mask is all zero). :class:`LoRAQKV` keeps that layer's weight, bias and
bias mask themselves under their original names and adds ``s · B_q A_q x`` to the Q rows and ``s · B_v A_v x`` to the V
rows, with ``s = lora_alpha / lora_rank = 1/32``. The K slice is computed by exactly the pretrained operation, and with
``B = 0`` (the initialization) the student equals the pretrained backbone bit for bit. ``A`` is Kaiming-uniform
(``a = √5``, as loralib and ExPLoRA) drawn from the global CPU generator, so the caller seeds it.

Ported from ``17_DINOexplora/src/explora4d/lora.py`` (SHA-256 prefix ``17d84a71c67e6929``). ``LoRAQKV`` is unchanged;
``apply_explora`` reads the config mapping ``model.adapter`` instead of a dataclass. The parameter table, merging and
identity helpers are not ported (the Stage 5 check builds its own tables).

.. code-block:: python

    import torch
    from dinoexplora_pilot.backbone import build_backbone
    from dinoexplora_pilot.config import load_config

    cfg = load_config()
    student, _ = build_backbone(cfg["backbone"])
    torch.manual_seed(0)   # LoRA A is drawn from the global CPU generator
    apply_explora(student, cfg["model"]["adapter"])
"""

import math
from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F
from dinov3.layers.attention import LinearKMaskedBias
from torch import Tensor, nn


class LoRAQKV(nn.Module):
    """DINOv3's fused ``qkv`` projection with trainable low-rank updates of its Q and V output rows only.

    Parameters
    ----------
    qkv : LinearKMaskedBias
        The pretrained fused projection (``out_features = 3 · in_features``). Its ``weight``, ``bias`` and
        ``bias_mask`` are adopted (same tensors) and frozen.
    rank : int
        LoRA rank ``r``.
    alpha : float
        LoRA alpha; the update is scaled by ``alpha / rank``.

    Notes
    -----
    ``A`` (``r × in``) is drawn Kaiming-uniform (``a = √5``) on the CPU from the global generator and then moved to the
    weight's device, so a seed gives the same ``A`` on every device; ``B`` (``in × r``) is zero.

    .. code-block:: python

        block.attn.qkv = LoRAQKV(block.attn.qkv, rank=32, alpha=1)
        q, k, v = block.attn.qkv(x).chunk(3, dim=-1)   # k exactly as before
    """

    def __init__(self, qkv: LinearKMaskedBias, rank: int, alpha: float) -> None:
        super().__init__()
        # Wrapping twice (e.g. a re-run notebook cell) would stack adapters: only the pretrained layer is accepted.
        if type(qkv) is not LinearKMaskedBias:
            raise TypeError(f"expected the pretrained LinearKMaskedBias, got {type(qkv).__name__}")
        dim = qkv.in_features
        self.in_features, self.out_features = qkv.in_features, qkv.out_features
        self.rank, self.scaling = int(rank), float(alpha) / int(rank)
        self.weight = qkv.weight.requires_grad_(False)
        self.bias = qkv.bias.requires_grad_(False)
        self.register_buffer("bias_mask", qkv.bias_mask)
        factory = {"device": qkv.weight.device, "dtype": qkv.weight.dtype}
        for name in ("q", "v"):
            a = torch.empty(self.rank, dim)
            nn.init.kaiming_uniform_(a, a=math.sqrt(5))
            setattr(self, f"lora_A_{name}", nn.Parameter(a.to(**factory)))
            setattr(self, f"lora_B_{name}", nn.Parameter(torch.zeros(dim, self.rank, **factory)))

    def forward(self, x: Tensor) -> Tensor:
        """``[q + s · B_q A_q x | k | v + s · B_v A_v x]``, where ``[q | k | v]`` is the pretrained layer's output.

        .. code-block:: python

            out = lora_qkv(torch.randn(2, 261, 384))   # (2, 261, 1152)
        """
        # Exactly LinearKMaskedBias.forward, so the K slice (and everything at B = 0) is the pretrained result.
        q, k, v = F.linear(x, self.weight, self.bias * self.bias_mask.to(self.bias.dtype)).chunk(3, dim=-1)
        q = q + self.scaling * F.linear(F.linear(x, self.lora_A_q), self.lora_B_q)
        v = v + self.scaling * F.linear(F.linear(x, self.lora_A_v), self.lora_B_v)
        return torch.cat((q, k, v), dim=-1)

    def delta_weight(self) -> Tensor:
        """The dense update of the fused weight: ``s · B_q A_q`` on the Q rows, zero on K, ``s · B_v A_v`` on V.

        .. code-block:: python

            assert not lora_qkv.delta_weight().any()   # at initialization
        """
        zeros_k = torch.zeros(self.in_features, self.in_features, device=self.weight.device, dtype=self.weight.dtype)
        return self.scaling * torch.cat((self.lora_B_q @ self.lora_A_q, zeros_k, self.lora_B_v @ self.lora_A_v))

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, out_features={self.out_features}, lora_rank={self.rank} on q and v, "
                f"scaling={self.scaling:g}")


def apply_explora(model: nn.Module, adapter: Mapping[str, Any]) -> nn.Module:
    """Turn a pretrained backbone into the ExPLoRA student, in place (module docstring: the scheme).

    Parameters
    ----------
    model : nn.Module
        A backbone from its own ``backbone.build_backbone`` call (never the original's: it is modified in place).
    adapter : Mapping[str, Any]
        Config section ``model.adapter``: ``lora_rank``, ``lora_alpha``, ``unfrozen_last_blocks`` and
        ``trainable_tokens``.

    Returns
    -------
    nn.Module
        The same object, with ``requires_grad`` set on exactly the trainable parameters; train/eval mode unchanged.

    Raises
    ------
    ValueError
        If ``unfrozen_last_blocks`` leaves no LoRA block.
    TypeError
        If the model already carries LoRA.

    .. code-block:: python

        student = apply_explora(build_backbone(cfg["backbone"])[0], cfg["model"]["adapter"])
    """
    n_blocks, full = model.n_blocks, int(adapter["unfrozen_last_blocks"])
    if not 1 <= full < n_blocks:
        raise ValueError(f"unfrozen_last_blocks must be in 1..{n_blocks - 1}, got {full}")
    model.requires_grad_(False)
    for k, block in enumerate(model.blocks):
        if k >= n_blocks - full:
            block.requires_grad_(True)
        else:
            block.attn.qkv = LoRAQKV(block.attn.qkv, int(adapter["lora_rank"]), float(adapter["lora_alpha"]))
    for module in model.modules():
        if isinstance(module, nn.LayerNorm):
            module.requires_grad_(True)
    for name in adapter["trainable_tokens"]:
        getattr(model, name).requires_grad_(True)
    return model
