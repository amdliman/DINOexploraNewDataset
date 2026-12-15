"""Pretrained DINOv3 ViT-S/16 from the vendored checkout and the local checkpoint, loaded strictly.

Ported from ``17_DINOexplora/src/explora4d/backbone.py::build_backbone`` (file SHA-256 prefix ``0d9445f81d002ce2``).
Stage 0 needs only the verified strict load (:func:`load_pretrained`). Stage 5 adds :func:`build_backbone`, which also
fixes the RoPE grid on construction and after every state-dict load and refuses any stochastic layer.
"""

import hashlib
import io
import itertools
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch
from dinov3.hub import backbones as hub_backbones

# RoPE coordinate augmentation of the hub ViT-S/16 (rescale_coords = 2 in train mode). These are Python attributes, so
# no checkpoint can restore them: they are set to None on construction and by a post-hook after every load.
ROPE_AUGMENTATION = ("rescale_coords", "shift_coords", "jitter_coords")


def load_pretrained(weights: Path | str, expected_sha256: str, hub_entry: str = "dinov3_vits16",
                    device: torch.device | str = "cpu") -> tuple[torch.nn.Module, dict[str, Any]]:
    """Build the hub architecture and load the checkpoint with ``strict=True``, leaving no tensor uninitialized.

    The model is built on the ``meta`` device, allocated on ``device`` and filled with NaN before loading, so a load
    that leaves every parameter and buffer finite proves that each tensor came from the file.

    Parameters
    ----------
    weights : Path or str
        Local ``.pth`` checkpoint.
    expected_sha256 : str
        Required SHA-256 of the checkpoint bytes.
    hub_entry : str
        DINOv3 hub constructor, ``dinov3_vits16`` for this project.
    device : torch.device or str
        Device of the returned model.

    Returns
    -------
    model : torch.nn.Module
        The pretrained backbone, frozen and in eval mode.
    report : dict[str, Any]
        Checkpoint path and digest, missing/unexpected keys, tensor and parameter counts, dtype casts and the
        architecture's depth and width.

    Raises
    ------
    ValueError
        If the checkpoint digest differs or a tensor is still non-finite after loading.
    RuntimeError
        From ``load_state_dict`` if any key is missing or unexpected.

    .. code-block:: python

        model, report = load_pretrained(cfg["backbone"]["weights"], cfg["backbone"]["weights_sha256"])
        assert report["missing_keys"] == report["unexpected_keys"] == []
    """
    # Hash the exact bytes that are deserialized, so the loaded weights are provably the configured file.
    raw = Path(weights).read_bytes()
    sha256 = hashlib.sha256(raw).hexdigest()
    if sha256 != expected_sha256:
        raise ValueError(f"{weights}: SHA-256 {sha256} differs from the expected {expected_sha256}")
    state_dict = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)

    with torch.device("meta"):
        model = getattr(hub_backbones, hub_entry)(pretrained=False)
    model = model.to_empty(device=device)
    with torch.no_grad():
        for tensor in itertools.chain(model.parameters(), model.buffers()):
            tensor.fill_(math.nan)
    keys = model.load_state_dict(state_dict, strict=True)
    unset = [name for name, tensor in itertools.chain(model.named_parameters(), model.named_buffers())
             if not torch.isfinite(tensor).all()]
    if unset:
        raise ValueError(f"tensors not set by the checkpoint: {unset}")

    model.requires_grad_(False).eval()
    own = model.state_dict()
    report = {
        "weights": str(weights),
        "sha256": sha256,
        "hub_entry": hub_entry,
        "device": str(device),
        "missing_keys": list(keys.missing_keys),
        "unexpected_keys": list(keys.unexpected_keys),
        "n_tensors": len(state_dict),
        "n_parameters": sum(p.numel() for p in model.parameters()),
        "all_tensors_finite_after_load": True,
        "dtype_casts": {k: f"{v.dtype} -> {own[k].dtype}" for k, v in state_dict.items() if v.dtype != own[k].dtype},
        "depth": len(model.blocks),
        "embed_dim": model.embed_dim,
        "n_storage_tokens": model.n_storage_tokens,
    }
    return model, report


def fix_rope(model: torch.nn.Module, incompatible_keys: Any = None) -> None:
    """Switch off RoPE coordinate augmentation, so the patch grid is the same in train and eval mode.

    Also registered as a ``load_state_dict`` post-hook by :func:`build_backbone` (hence the unused second argument).

    .. code-block:: python

        fix_rope(model)
        assert model.rope_embed.rescale_coords is None
    """
    del incompatible_keys
    for name in ROPE_AUGMENTATION:
        setattr(model.rope_embed, name, None)


def stochastic_settings(model: torch.nn.Module) -> dict[str, float | None]:
    """Every setting that could make a forward pass random: dropout probabilities, drop-path rates, RoPE augmentation.

    Returns
    -------
    dict[str, float | None]
        ``"<module>.p"`` of each ``nn.Dropout``, ``"<block>.sample_drop_ratio"`` of each block and
        ``"rope_embed.<name>"`` of each augmentation; all must be 0 or ``None`` for a deterministic backbone.

    .. code-block:: python

        assert not any(stochastic_settings(model).values())
    """
    found: dict[str, float | None] = {}
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Dropout):
            found[f"{name}.p"] = float(module.p)
        if hasattr(module, "sample_drop_ratio"):
            found[f"{name}.sample_drop_ratio"] = float(module.sample_drop_ratio)
    found |= {f"rope_embed.{name}": getattr(model.rope_embed, name) for name in ROPE_AUGMENTATION}
    return found


def build_backbone(backbone: Mapping[str, Any], device: torch.device | str = "cpu"
                   ) -> tuple[torch.nn.Module, dict[str, Any]]:
    """The strictly loaded pretrained backbone with a fixed RoPE grid: frozen, eval mode, no stochastic layer.

    Parameters
    ----------
    backbone : Mapping[str, Any]
        The config section ``backbone`` (``weights``, ``weights_sha256``, ``hub_entry``).
    device : torch.device or str
        Device of the returned model.

    Returns
    -------
    model : torch.nn.Module
        As :func:`load_pretrained`, with RoPE augmentation off now and after any later ``load_state_dict``.
    report : dict[str, Any]
        The :func:`load_pretrained` report plus the hub's RoPE augmentation on construction (switched off).

    Raises
    ------
    ValueError
        If a dropout or drop-path rate is nonzero.

    .. code-block:: python

        original, report = build_backbone(cfg["backbone"], "cuda")   # the immutable pretrained reference
    """
    model, report = load_pretrained(backbone["weights"], backbone["weights_sha256"], backbone["hub_entry"], device)
    report["rope_augmentation_on_construction"] = {name: getattr(model.rope_embed, name) for name in ROPE_AUGMENTATION}
    fix_rope(model)
    model.register_load_state_dict_post_hook(fix_rope)
    random = {name: value for name, value in stochastic_settings(model).items() if value}
    if random:
        raise ValueError(f"the backbone has stochastic layers: {random}")
    return model, report
