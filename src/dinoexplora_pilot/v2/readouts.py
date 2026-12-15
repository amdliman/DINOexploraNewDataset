"""Stage 2 readouts: the V1 affine head, a spatial token decoder and an image-only fully convolutional diagnostic.

Every head maps one cached input tensor to ``(logits, sigmoid)`` of shape ``[B, 1, 256, 256]``, so V1's ``FreshFit``,
``predict`` and ``masked_bce_sum`` fit and score it unchanged:

- ``affine``: V1's :class:`~dinoexplora_pilot.probe.Detector` (1x1 conv 384 -> 256, ``pixel_shuffle(16)``) on one
  block's tokens ``[B, 384, 16, 16]``. Its canonical start is V1's ``canonical_head(probe_seed)`` exactly.
- ``decoder``: :class:`TokenDecoder` on ``L`` blocks concatenated along channels ``[B, 384 L, 16, 16]``: per-layer 1x1
  projection, 1x1 fusion (``L > 1``), 3x3 conv + GELU on the token grid, four (nearest 2x upsample, 3x3 conv, GELU)
  stages and a 1x1 conv to one logit per detector pixel at full resolution only.
- ``image_fcn``: :class:`ImageFCN` on the encoder's own input ``[B, 3, 256, 256]``: dilated 3x3 conv + GELU at full
  resolution, then a 1x1 conv (image-only diagnostic; no DINO feature).

Canonical starts other than the affine head are drawn on the CPU in a forked RNG from a keyed seed of the head's
specification (:data:`INIT_SCHEME`). Nearest upsampling is an expand + reshape, whose backward is a plain sum, so the
CUDA backward is deterministic.

.. code-block:: python

    spec = {"name": "decoder_b11", "head": "decoder", "layers": [11]}
    canonical = canonical(spec, cfg["probe"], probe_seed=17)
    logits, heatmap = canonical(features)   # [B, 384, 16, 16] -> 2 x [B, 1, 256, 256]
"""

import copy
import hashlib
import itertools
import json
from collections.abc import Mapping, Sequence
from typing import Any

import torch
from torch import Tensor, nn

from dinoexplora_pilot.probe import CHANNELS, PATCH, Detector, canonical_head

HEADS = ("affine", "decoder", "image_fcn")
INIT_SCHEME = ("affine: V1 canonical_head(probe_seed); others: torch.manual_seed(int.from_bytes(SHA-256("
               "'v2-readout-init-v1:' + canonical JSON of [architecture, probe_seed])[:8], 'little') >> 1) inside "
               "torch.random.fork_rng, PyTorch default initialization of every layer on the CPU")


def upsample2x(x: Tensor) -> Tensor:
    """Nearest-neighbour 2x upsampling as expand + reshape (deterministic backward on CUDA).

    .. code-block:: python

        upsample2x(torch.ones(1, 8, 16, 16)).shape   # (1, 8, 32, 32)
    """
    b, c, h, w = x.shape
    return x[:, :, :, None, :, None].expand(b, c, h, 2, w, 2).reshape(b, c, 2 * h, 2 * w)


class UpStage(nn.Module):
    """One decoder stage: nearest 2x upsample, 3x3 convolution and GELU.

    .. code-block:: python

        UpStage(128, 64)(torch.zeros(1, 128, 16, 16)).shape   # (1, 64, 32, 32)
    """

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.act = nn.GELU()

    def forward(self, x: Tensor) -> Tensor:
        return self.act(self.conv(upsample2x(x)))


class TokenDecoder(nn.Module):
    """Spatial decoder from ``n_layers`` blocks of ViT-S/16 tokens to one logit per detector pixel.

    Parameters
    ----------
    n_layers : int
        Number of blocks concatenated along channels (384 each, in the configured order).
    width : int
        Projection width on the token grid.
    token_convs : int
        3x3 conv + GELU layers on the 16x16 token grid.
    upsample_widths : Sequence[int]
        Output channels of the four 2x upsampling stages (16 -> 256 px).

    .. code-block:: python

        logits, heatmap = TokenDecoder(1)(torch.zeros(2, 384, 16, 16))   # [2, 1, 256, 256] each
    """

    def __init__(self, n_layers: int, width: int = 128, token_convs: int = 2,
                 upsample_widths: Sequence[int] = (64, 32, 16, 8)) -> None:
        super().__init__()
        if 2 ** len(upsample_widths) != PATCH:
            raise ValueError(f"{len(upsample_widths)} 2x stages do not reach the 16 px patch")
        self.n_layers = int(n_layers)
        self.project = nn.ModuleList(nn.Conv2d(CHANNELS, width, 1) for _ in range(self.n_layers))
        self.fuse = nn.Conv2d(self.n_layers * width, width, 1) if self.n_layers > 1 else nn.Identity()
        self.tokens = nn.Sequential(*[m for _ in range(token_convs) for m in (nn.Conv2d(width, width, 3, padding=1),
                                                                              nn.GELU())])
        widths = [width, *upsample_widths]
        self.up = nn.Sequential(*[UpStage(a, b) for a, b in itertools.pairwise(widths)])
        self.out = nn.Conv2d(widths[-1], 1, 1)

    def forward(self, features: Tensor) -> tuple[Tensor, Tensor]:
        """Logits and sigmoid scores ``[B, 1, 16 H, 16 W]`` of tokens ``[B, 384 n_layers, H, W]``."""
        parts = features.split(CHANNELS, dim=1)
        if len(parts) != self.n_layers:
            raise ValueError(f"expected {self.n_layers} x {CHANNELS} channels, got {features.shape[1]}")
        x = self.fuse(torch.cat([p(part) for p, part in zip(self.project, parts, strict=True)], dim=1))
        logits = self.out(self.up(self.tokens(x)))
        return logits, logits.sigmoid()


class ImageFCN(nn.Module):
    """Image-only detector: dilated 3x3 conv + GELU at full resolution, then one logit per pixel.

    .. code-block:: python

        logits, heatmap = ImageFCN()(torch.zeros(2, 3, 256, 256))
    """

    def __init__(self, width: int = 32, dilations: Sequence[int] = (1, 1, 2, 4, 8, 16, 1), in_channels: int = 3
                 ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        channels = in_channels
        for d in dilations:
            layers += [nn.Conv2d(channels, width, 3, padding=int(d), dilation=int(d)), nn.GELU()]
            channels = width
        self.body = nn.Sequential(*layers)
        self.out = nn.Conv2d(width, 1, 1)
        self.receptive_field_px = 1 + 2 * sum(int(d) for d in dilations)

    def forward(self, images: Tensor) -> tuple[Tensor, Tensor]:
        """Logits and sigmoid scores ``[B, 1, H, W]`` of model inputs ``[B, 3, H, W]``."""
        logits = self.out(self.body(images))
        return logits, logits.sigmoid()


def architecture(spec: Mapping[str, Any], probe: Mapping[str, Any]) -> dict[str, Any]:
    """The full architecture of a readout specification (head type, layers and the head's configured sizes).

    .. code-block:: python

        architecture({"head": "decoder", "layers": [11]}, cfg["probe"])
    """
    head = str(spec["head"])
    if head not in HEADS:
        raise ValueError(f"unknown readout head {head!r}; expected one of {HEADS}")
    out: dict[str, Any] = {"head": head, "layers": [int(x) for x in spec.get("layers", [])]}
    if head == "affine" and len(out["layers"]) != 1:
        raise ValueError("the affine head reads exactly one block")
    if head == "decoder":
        if not out["layers"]:
            raise ValueError("the decoder reads at least one block")
        d = probe["decoder"]
        out |= {"width": int(d["width"]), "token_convs": int(d["token_convs"]),
                "upsample_widths": [int(w) for w in d["upsample_widths"]]}
    if head == "image_fcn":
        if out["layers"]:
            raise ValueError("the image-only detector reads no DINO block")
        f = probe["image_fcn"]
        out |= {"width": int(f["width"]), "dilations": [int(x) for x in f["dilations"]]}
    return out


def build(arch: Mapping[str, Any]) -> nn.Module:
    """A fresh module of an :func:`architecture`, initialized by PyTorch's defaults from the current RNG.

    .. code-block:: python

        head = build(architecture(spec, cfg["probe"]))
    """
    if arch["head"] == "affine":
        return Detector()
    if arch["head"] == "decoder":
        return TokenDecoder(len(arch["layers"]), arch["width"], arch["token_convs"], arch["upsample_widths"])
    return ImageFCN(arch["width"], arch["dilations"])


def init_seed(arch: Mapping[str, Any], probe_seed: int) -> int:
    """The keyed torch seed of a non-affine canonical start (:data:`INIT_SCHEME`).

    .. code-block:: python

        torch.manual_seed(init_seed(arch, 17))
    """
    text = "v2-readout-init-v1:" + json.dumps([dict(arch), int(probe_seed)], sort_keys=True)
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little") >> 1


def canonical(spec: Mapping[str, Any], probe: Mapping[str, Any], probe_seed: int) -> nn.Module:
    """The canonical start of a readout: frozen, eval mode, on the CPU; every fit copies it.

    .. code-block:: python

        start = canonical({"head": "affine", "layers": [11]}, cfg["probe"], 17)   # = V1 canonical_head(17)
    """
    arch = architecture(spec, probe)
    if arch["head"] == "affine":
        return canonical_head(probe_seed)
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.manual_seed(init_seed(arch, probe_seed))
        return build(arch).eval().requires_grad_(False)


def parameters(module: nn.Module) -> int:
    """Number of trainable-or-frozen parameters of a head.

    .. code-block:: python

        parameters(Detector())   # 98,560
    """
    return sum(p.numel() for p in module.parameters())


def frozen_copy(module: nn.Module) -> nn.Module:
    """A detached, eval-mode, gradient-free copy of a fitted head (on the same device).

    .. code-block:: python

        heads[5] = frozen_copy(fit.head)
    """
    return copy.deepcopy(module).eval().requires_grad_(False)
