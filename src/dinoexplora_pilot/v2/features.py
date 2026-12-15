"""Stage 2 frozen features: normalized patch tokens of several blocks, the grid assertion and a keyed on-disk cache.

Tokens come from DINOv3's ``get_intermediate_layers(n=blocks, reshape=True, norm=True)``: each requested block's output
after the final LayerNorm, CLS and storage tokens removed, as ``[B, 384, H/16, W/16]`` (stride 16). Block 11 is exactly
V1's ``probe.patch_features``.

A cache entry is one encoder's tokens of every requested block for every split, under
``<runs>/<run_id>/features/<encoder>/<key[:16]>/``. Its key is the SHA-256 of a record holding the encoder's weights
(state and file digests), the block IDs, the normalization, the preprocessing, the extraction precision and flags in
force, the device, the extraction batch and each split's frame order. ``meta.json`` is written last; a load re-hashes
every file and refuses a key or record that differs.

.. code-block:: python

    images = model_inputs(frames, stacks)                       # [N, 3, 256, 256] CPU
    tokens, timing = extract_layers(encoder, images, [2, 5, 8, 11], 64, device, "tf32")
"""

import json
import math
import os
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn

from dinoexplora_pilot.audit import sha256_file
from dinoexplora_pilot.probe import CHANNELS, PATCH, feature_scope, patch_features, precision_flags, tensor_sha256
from dinoexplora_pilot.stage06 import clean_planes
from dinoexplora_pilot.v2.common import V2Roots, fingerprint, now_utc, write_json
from dinoexplora_pilot.views import CEILING, IMAGENET_MEAN, IMAGENET_STD, OFFSET, StackCache, preprocess

CACHE_VERSION = "v2-feature-cache-v1"
NORMALIZATION = ("get_intermediate_layers(n=blocks, reshape=True, norm=True): the final LayerNorm applied to each "
                 "block's tokens, CLS and storage tokens removed, [B, 384, H/16, W/16]")
PREPROCESSING = {"transform": "log window once on the clean linear dataMeas, 3 channels, ImageNet normalization",
                 "offset": OFFSET, "ceiling": CEILING, "mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD)}


@torch.no_grad()
def layer_tokens(encoder: nn.Module, images: Tensor, layers: Sequence[int]) -> list[Tensor]:
    """Normalized patch tokens of each block in ``layers`` as ``[B, 384, H/16, W/16]`` grids.

    Raises
    ------
    ValueError
        On inputs that are not ``[B, 3, H, W]`` with H and W divisible by 16, a backbone other than ViT-S/16, a
        trainable encoder, a block outside the encoder, or a grid of another shape.

    .. code-block:: python

        b02, b05, b08, b11 = layer_tokens(encoder, x, [2, 5, 8, 11])
    """
    if images.ndim != 4 or images.shape[1] != 3 or any(size % PATCH for size in images.shape[-2:]):
        raise ValueError("Expected [B,3,H,W] inputs with both detector axes divisible by 16")
    if encoder.patch_size != PATCH or encoder.embed_dim != CHANNELS:
        raise ValueError("The readouts require ViT-S/16 features")
    if any(p.requires_grad for p in encoder.parameters()):
        raise ValueError("Feature extraction requires a frozen encoder")
    if not all(0 <= int(b) < len(encoder.blocks) for b in layers) or len(set(layers)) != len(layers):
        raise ValueError(f"blocks {list(layers)} must be distinct and inside the encoder's {len(encoder.blocks)}")
    encoder.eval()
    grids = encoder.get_intermediate_layers(images, n=[int(b) for b in layers], reshape=True, norm=True)
    expected = (len(images), CHANNELS, images.shape[-2] // PATCH, images.shape[-1] // PATCH)
    for block, grid in zip(layers, grids, strict=True):
        if tuple(grid.shape) != expected:
            raise ValueError(f"block {block} tokens {tuple(grid.shape)} disagree with detector geometry {expected}")
    return list(grids)


def model_inputs(frames: pd.DataFrame, stacks: StackCache, batch: int = 64) -> Tensor:
    """The clean model inputs ``[N, 3, 256, 256]`` (float32, CPU) of ``frames`` in their order.

    .. code-block:: python

        images = model_inputs(inputs.split("validation"), StackCache(int(2.5e9)))
    """
    parts = [preprocess(torch.from_numpy(np.stack(clean_planes(frames.iloc[start:start + batch], stacks))))
             for start in range(0, len(frames), batch)]
    return torch.cat(parts)


def extract_layers(encoder: nn.Module, images: Tensor, layers: Sequence[int], batch: int, device: torch.device,
                   precision: str) -> tuple[dict[int, Tensor], dict[str, Any]]:
    """Tokens of every block for ``images`` in their order, in consecutive batches, under the feature scope.

    Returns
    -------
    tuple[dict[int, Tensor], dict[str, Any]]
        One ``[N, 384, 16, 16]`` FP32 tensor per block on ``device``, and the frame, batch and forward-time counts.

    .. code-block:: python

        tokens, timing = extract_layers(encoder, images, [2, 5, 8, 11], 64, device, "tf32")
    """
    h, w = images.shape[-2] // PATCH, images.shape[-1] // PATCH
    out = {int(b): torch.empty((len(images), CHANNELS, h, w), dtype=torch.float32, device=device) for b in layers}
    forward_s = 0.0
    for start in range(0, len(images), batch):
        x = images[start:start + batch].to(device)
        started = time.perf_counter()
        with feature_scope(device.type, precision):
            for block, grid in zip(layers, layer_tokens(encoder, x, layers), strict=True):
                out[int(block)][start:start + len(x)] = grid
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        forward_s += time.perf_counter() - started
    return out, {"frames": len(images), "batches": math.ceil(len(images) / batch), "forward_seconds": forward_s}


def stacked(tokens: Mapping[int, Tensor], layers: Sequence[int]) -> Tensor:
    """The blocks a readout reads, concatenated along channels in its order (a view for one block).

    .. code-block:: python

        x = stacked(tokens["train"], [2, 5, 8, 11])   # [N, 1536, 16, 16]
    """
    if len(layers) == 1:
        return tokens[int(layers[0])]
    return torch.cat([tokens[int(b)] for b in layers], dim=1)


def grid_check(encoder: nn.Module, sample: Tensor, layers: Sequence[int], device: torch.device, precision: str
               ) -> dict[str, Any]:
    """The token grid on known inputs: shapes on a square and a non-square crop, and block 11 against V1's path.

    The crop is ``sample[..., :, :224]``: a 16 x 14 grid proves the (row, col) order. V1's ``patch_features`` (final
    block, ``n=1``) must equal block ``depth - 1`` of :func:`layer_tokens` exactly.

    .. code-block:: python

        found = grid_check(encoder, images[:64], [2, 5, 8, 11], device, "tf32")
    """
    x = sample.to(device)
    with feature_scope(device.type, precision):
        square = layer_tokens(encoder, x, layers)
        crop = layer_tokens(encoder, x[..., :, :224], layers)
        last = len(encoder.blocks) - 1
        v1 = patch_features(encoder, x) if last in layers else None
    out = {"square_shapes": {int(b): list(g.shape) for b, g in zip(layers, square, strict=True)},
           "crop_shapes": {int(b): list(g.shape) for b, g in zip(layers, crop, strict=True)},
           "expected_square": [len(x), CHANNELS, x.shape[-2] // PATCH, x.shape[-1] // PATCH],
           "expected_crop": [len(x), CHANNELS, x.shape[-2] // PATCH, 224 // PATCH]}
    if v1 is not None:
        out["v1_last_block_max_abs_diff"] = float((square[list(layers).index(last)] - v1).abs().max())
    return out


def extraction_identity(device: torch.device, precision: str, batch: int) -> dict[str, Any]:
    """Backend, precision, flags in force inside the feature scope, device name, batch and torch version.

    .. code-block:: python

        extraction_identity(torch.device("cuda"), "tf32", 64)["matmul_fp32_precision"]   # 'tf32'
    """
    with feature_scope(device.type, precision):
        flags = precision_flags(device.type)
    out = {"precision": precision, "batch": int(batch), "dtype": "float32", **flags, "torch": torch.__version__,
           "layout": "frames in the given order, consecutive batches"}
    if device.type == "cuda":
        out["device_name"] = torch.cuda.get_device_name(device)
    return out


def encoder_identity(name: str, encoder: nn.Module, file_sha256: str, backbone: Mapping[str, Any]
                     ) -> dict[str, Any]:
    """The weights an encoder's features depend on: its state digest, the file it came from and the architecture.

    .. code-block:: python

        encoder_identity("pretrained", original, cfg["backbone"]["weights_sha256"], cfg["backbone"])
    """
    return {"name": name, "state_sha256": tensor_sha256(encoder), "file_sha256": file_sha256,
            "hub_entry": backbone["hub_entry"], "dinov3_commit": backbone["dinov3_commit"]}


def cache_record(encoder: Mapping[str, Any], layers: Sequence[int], frames: Mapping[str, Sequence[str]],
                 extraction: Mapping[str, Any]) -> tuple[str, dict[str, Any]]:
    """The cache key (SHA-256) and the record it fingerprints.

    .. code-block:: python

        key, record = cache_record(identity, [2, 5, 8, 11], {"train": ids, "validation": val_ids}, spec)
    """
    record = {"version": CACHE_VERSION, "encoder": dict(encoder), "layers": [int(b) for b in layers],
              "normalization": NORMALIZATION, "preprocessing": PREPROCESSING, "extraction": dict(extraction),
              "frames": {split: {"n": len(ids), "order_sha256": fingerprint(list(ids))}
                         for split, ids in sorted(frames.items())}}
    return fingerprint(record), record


class FeatureCache:
    """Token caches of several encoders under ``<runs>/<run_id>/features/``; every write goes through the V2 guard.

    .. code-block:: python

        cache = FeatureCache(roots.runs / "stage02-probe-v1" / "features", roots)
        tokens = cache.load("pretrained", key, record, device)   # None if absent
    """

    def __init__(self, root: Path, roots: V2Roots) -> None:
        self.root, self.roots = root, roots

    def directory(self, name: str, key: str) -> Path:
        """``<root>/<encoder>/<key[:16]>``."""
        return self.root / name / key[:16]

    def load(self, name: str, key: str, record: Mapping[str, Any], device: torch.device
             ) -> dict[str, dict[int, Tensor]] | None:
        """The cached tokens of every split and block, or None when no complete entry exists.

        Raises
        ------
        ValueError
            If the entry's key or record differs from the requested one, or a file's SHA-256 differs from meta.json.

        .. code-block:: python

            tokens = cache.load("pretrained", key, record, device)
        """
        meta_path = self.directory(name, key) / "meta.json"
        if not meta_path.is_file():
            return None
        meta = json.loads(meta_path.read_text())
        if meta["cache_key"] != key or meta["record"] != json.loads(json.dumps(record)):
            raise ValueError(f"{meta_path}: cache key {meta['cache_key'][:16]} or record differs from the request")
        out: dict[str, dict[int, Tensor]] = {}
        for entry in meta["files"]:
            path = meta_path.parent / entry["file"]
            if sha256_file(path) != entry["sha256"]:
                raise ValueError(f"{path}: SHA-256 differs from {meta_path}")
            out.setdefault(entry["split"], {})[int(entry["block"])] = torch.from_numpy(np.load(path)).to(device)
        return out

    def save(self, name: str, key: str, record: Mapping[str, Any], tokens: Mapping[str, Mapping[int, Tensor]],
             timing: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Write every split's blocks as float32 ``.npy`` (atomically), then ``meta.json``; return the meta record.

        ``timing`` (the extraction's measured forward times) is kept in ``meta.json`` for later budget reports.

        .. code-block:: python

            meta = cache.save("pretrained", key, record, {"train": tokens_train, "validation": tokens_val})
        """
        folder = self.roots.guard(self.directory(name, key))
        folder.mkdir(parents=True, exist_ok=True)
        files = []
        for split, blocks in sorted(tokens.items()):
            for block, value in sorted(blocks.items()):
                path = self.roots.guard(folder / f"{split}_b{int(block):02d}.npy")
                temporary = path.with_name(f".{path.stem}.{os.getpid()}.tmp.npy")
                np.save(temporary, value.detach().cpu().numpy().astype(np.float32, copy=False))
                os.replace(temporary, path)
                files.append({"split": split, "block": int(block), "file": path.name, "shape": list(value.shape),
                              "bytes": path.stat().st_size, "sha256": sha256_file(path)})
        meta = {"cache_key": key, "record": record, "files": files, "written_utc": now_utc(),
                "bytes": sum(f["bytes"] for f in files), "timing": dict(timing or {})}
        write_json(folder / "meta.json", meta, self.roots)
        return meta
