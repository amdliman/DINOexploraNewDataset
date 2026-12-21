"""Step 2. Patch-token features of every frame from the pretrained DINOv3 ViT-S/16.

    .venv/bin/python scripts/02_extract.py

Preprocessing is the DINOexploraNewDataset rule (``views.preprocess``): a fixed log window, three identical channels
and ImageNet normalization. Tokens are each block's output after the final LayerNorm with the CLS and the four
register tokens removed, which is the ``[B, 384, 16, 16]`` grid the repository's detection head reads.

Outputs in ``outputs/features/`` (frame order = ``outputs/labels.npz``):
    tokens_b02.npy, tokens_b05.npy, tokens_b08.npy, tokens_b11.npy   float16 [N, 16, 16, 384]  (row, col, channel)
    cls.npy                                                           float32 [N, 384]         (final CLS token)
    window.npy                                                        float16 [N, 256, 256]    (model input in [0, 1])
"""

import math
import time
from pathlib import Path

import h5py
import numpy as np
import timm
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA = Path("/opt/dlami/nvme/unrotated_h5_000001-000100")
OUT = ROOT / "outputs" / "features"
MODEL = "vit_small_patch16_dinov3.lvd1689m"
BLOCKS = (2, 5, 8, 11)
# views.py of DINOexploraNewDataset: the project's fixed log window and the ImageNet statistics.
OFFSET, CEILING = 7.55e-5, 2.02
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def log_window(intensity: torch.Tensor) -> torch.Tensor:
    """``clip(log(1 + I/o) / log(1 + L/o), 0, 1)``."""
    return (torch.log1p(intensity / OFFSET) / math.log1p(CEILING / OFFSET)).clamp_(0.0, 1.0)


def normalize(window: torch.Tensor) -> torch.Tensor:
    """``[B, H, W]`` in [0, 1] -> ``[B, 3, H, W]`` model input."""
    mean = torch.tensor(IMAGENET_MEAN)[:, None, None]
    std = torch.tensor(IMAGENET_STD)[:, None, None]
    return (window.unsqueeze(1) - mean) / std


def main() -> None:
    torch.set_num_threads(4)
    labels = np.load(ROOT / "outputs" / "labels.npz")
    files = [str(f) for f in labels["files"]]
    n = len(labels["frame_file"])
    OUT.mkdir(parents=True, exist_ok=True)

    model = timm.create_model(MODEL, pretrained=True, num_classes=0).eval().requires_grad_(False)
    assert model.embed_dim == 384 and model.patch_embed.patch_size == (16, 16) and len(model.blocks) == 12
    prefix = model.num_prefix_tokens

    tokens = {b: np.lib.format.open_memmap(OUT / f"tokens_b{b:02d}.npy", "w+", np.float16, (n, 16, 16, 384))
              for b in BLOCKS}
    cls = np.zeros((n, 384), np.float32)
    window_out = np.lib.format.open_memmap(OUT / "window.npy", "w+", np.float16, (n, 256, 256))

    start, done = time.time(), 0
    for file_index, rel in enumerate(files):
        rows = np.flatnonzero(labels["frame_file"] == file_index)
        with h5py.File(DATA / rel, "r") as h:
            meas = h["dataMeas"][...]                       # [256, 256, depth]
            thick = h["thicknesses"][...]
        assert meas.shape == (256, 256, len(rows)) and np.isfinite(meas).all() and (meas >= 0).all(), rel
        assert (thick == labels["frame_thickness"][rows]).all(), rel
        assert (labels["frame_depth_index"][rows] == np.arange(len(rows))).all(), rel
        planes = torch.from_numpy(np.ascontiguousarray(np.moveaxis(meas, -1, 0)).astype(np.float32))
        window = log_window(planes)
        with torch.inference_mode():
            x = normalize(window)
            feats = model.forward_intermediates(x, indices=list(BLOCKS), norm=True, output_fmt="NCHW",
                                                intermediates_only=True)
            final = model.forward_features(x)
        # Block 11 of the intermediates is the final patch-token output: a check of the extraction route.
        last = final[:, prefix:].transpose(1, 2).reshape(len(rows), 384, 16, 16)
        assert float((feats[-1] - last).abs().max()) < 1e-5, rel
        for b, f in zip(BLOCKS, feats, strict=True):
            assert tuple(f.shape) == (len(rows), 384, 16, 16)
            tokens[b][rows] = f.permute(0, 2, 3, 1).numpy().astype(np.float16)
        cls[rows] = final[:, 0].numpy()
        window_out[rows] = window.numpy().astype(np.float16)
        done += len(rows)
        if (file_index + 1) % 10 == 0:
            rate = done / (time.time() - start)
            print(f"{file_index + 1}/{len(files)} files, {done} frames, {rate:.1f} frames/s", flush=True)

    for t in tokens.values():
        t.flush()
    window_out.flush()
    np.save(OUT / "cls.npy", cls)
    b2 = np.load(OUT / "tokens_b02.npy", mmap_mode="r")
    print(f"done: {done} frames in {time.time() - start:.0f} s")
    print("tokens_b02", b2.shape, b2.dtype, "finite:", bool(np.isfinite(b2[::50]).all()),
          "| mean", float(b2[::50].astype(np.float32).mean()), "std", float(b2[::50].astype(np.float32).std()))


if __name__ == "__main__":
    main()
