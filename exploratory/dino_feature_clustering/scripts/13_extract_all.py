"""Step 13. Patch tokens and CLS tokens of all twelve transformer blocks.

    HF_HOME=/mnt/data/hf_cache .venv/bin/python scripts/13_extract_all.py

Same model, preprocessing and token definition as ``02_extract.py`` (each block's output after the final LayerNorm).
Blocks 2, 5, 8 and 11 already exist; they are recomputed for the first file and compared with the saved arrays, and
only the missing blocks are written.

Outputs in ``outputs/features/`` (frame order = ``outputs/labels.npz``):
    tokens_b00.npy ... tokens_b11.npy   float16 [N, 16, 16, 384]
    cls_blocks.npy                      float32 [N, 12, 384]      the CLS token after each block
"""

import importlib.util
import time
from pathlib import Path

import h5py
import numpy as np
import timm
import torch

ROOT = Path(__file__).resolve().parents[1]
DATA = Path("/opt/dlami/nvme/unrotated_h5_000001-000100")
OUT = ROOT / "outputs" / "features"
BLOCKS = tuple(range(12))


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    E = load("02_extract")
    torch.set_num_threads(4)
    labels = np.load(ROOT / "outputs" / "labels.npz")
    files = [str(f) for f in labels["files"]]
    n = len(labels["frame_file"])
    model = timm.create_model(E.MODEL, pretrained=True, num_classes=0).eval().requires_grad_(False)
    assert len(model.blocks) == 12 and model.embed_dim == 384

    existing = {b: np.load(OUT / f"tokens_b{b:02d}.npy", mmap_mode="r") for b in BLOCKS
                if (OUT / f"tokens_b{b:02d}.npy").exists()}
    missing = [b for b in BLOCKS if b not in existing]
    new = {b: np.lib.format.open_memmap(OUT / f"tokens_b{b:02d}.npy", "w+", np.float16, (n, 16, 16, 384)) for b in missing}
    cls = np.zeros((n, 12, 384), np.float32)
    old_cls = np.load(OUT / "cls.npy")
    print(f"existing blocks {sorted(existing)}, writing {missing}", flush=True)

    start, done = time.time(), 0
    for file_index, rel in enumerate(files):
        rows = np.flatnonzero(labels["frame_file"] == file_index)
        with h5py.File(DATA / rel, "r") as h:
            meas = h["dataMeas"][...]
        planes = torch.from_numpy(np.ascontiguousarray(np.moveaxis(meas, -1, 0)).astype(np.float32))
        with torch.inference_mode():
            out = model.forward_intermediates(E.normalize(E.log_window(planes)), indices=list(BLOCKS), norm=True,
                                              output_fmt="NCHW", intermediates_only=True, return_prefix_tokens=True)
        assert len(out) == 12
        for b, (grid, prefix) in zip(BLOCKS, out, strict=True):
            assert tuple(grid.shape) == (len(rows), 384, 16, 16) and tuple(prefix.shape) == (len(rows), 5, 384)
            tokens = grid.permute(0, 2, 3, 1).numpy().astype(np.float16)
            cls[rows, b] = prefix[:, 0].numpy()
            if b in new:
                new[b][rows] = tokens
            elif file_index == 0:
                # The route must reproduce what 02_extract.py saved.
                diff = float(np.abs(tokens.astype(np.float32) - existing[b][rows].astype(np.float32)).max())
                assert diff < 1e-2, f"block {b}: re-extracted tokens differ from the saved ones by {diff}"
                print(f"block {b}: matches the saved tokens (max difference {diff:.1e})", flush=True)
        if file_index == 0:
            diff = float(np.abs(cls[rows, 11] - old_cls[rows]).max())
            assert diff < 1e-3, f"final CLS differs from cls.npy by {diff}"
            print(f"final CLS matches cls.npy (max difference {diff:.1e})", flush=True)
        done += len(rows)
        if (file_index + 1) % 20 == 0:
            print(f"{file_index + 1}/{len(files)} files, {done / (time.time() - start):.1f} frames/s", flush=True)
    for t in new.values():
        t.flush()
    np.save(OUT / "cls_blocks.npy", cls)
    print(f"done in {time.time() - start:.0f} s; wrote blocks {missing} and cls_blocks.npy", flush=True)


if __name__ == "__main__":
    main()
