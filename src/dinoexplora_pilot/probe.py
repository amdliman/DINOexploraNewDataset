"""One-layer Bragg-center detector on frozen DINOv3 patch tokens: features, the head, its masked loss and fresh fits.

Ported from ``17_DINOexplora/src/explora4d/probe.py`` (SHA-256 ``729145d4fd8e7499…``): ``Probe_model`` (here
:class:`Detector`), ``frozen_patch_features`` (:func:`patch_features`), ``canonical_probe`` (:func:`canonical_head`),
``masked_bce_sum``, ``probe_order`` and the fresh-fit update. Changes:

- the head is seeded through a keyed seed (:data:`HEAD_INIT_SCHEME`);
- the epoch order is a keyed stream of :func:`~dinoexplora_pilot.views.stream_rng`;
- the constant LR needs no scheduler object;
- frozen features are extracted once per encoder, in a fixed batch layout, and reused by every epoch of a fit and by
  scoring.

The protocol that every matched fit must share is :func:`probe_protocol`.

Precision: features are extracted in FP32 with TF32 matmuls and cuDNN convolutions on CUDA (FP32 on the CPU), with
autocast off (:func:`feature_scope`). The head's forward pass, loss, gradients and AdamW run in IEEE FP32 with autocast
off and deterministic cuDNN (:func:`head_scope`).

.. code-block:: python

    canonical = canonical_head(17)
    with feature_scope("cuda", "tf32"):
        grid = patch_features(encoder, x)                        # [B, 384, 16, 16]
    fit, history = fit_fresh(canonical, optimizer, features, targets, eligible, frame_ids, pos_weight,
                             epochs=5, batch=64, order_seed=29)
"""

import copy
import hashlib
import math
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any

import pandas as pd
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from dinoexplora_pilot.probe_targets import fingerprint
from dinoexplora_pilot.views import stream_rng

PATCH = 16
CHANNELS = 384
HEAD_PARAMETERS = CHANNELS * PATCH**2 + PATCH**2   # 98,560: one 1 x 1 convolution with bias
FEATURES = "final-block patch tokens after the final LayerNorm, CLS and storage tokens removed (get_intermediate_layers)"
HEAD_INIT_SCHEME = ("torch.manual_seed(int.from_bytes(SHA-256('pilot-probe-head-init-v1:<probe_seed>')[:8], 'little') "
                    ">> 1) inside torch.random.fork_rng; torch.nn.Conv2d(384, 256, 1) default initialization on the CPU")
ORDER_SCHEME = ("permutation of the sorted training frame IDs by stream_rng('order', order_seed, 0, 'probe-fit', epoch); "
                "the same for every fresh fit")
FEATURE_PRECISIONS = ("tf32", "fp32")


class Detector(nn.Module):
    """The detector's only trainable layer: a 1 x 1 convolution from a patch token to its 16 x 16 detector pixels.

    ``pixel_shuffle`` is a fixed rearrangement: channel ``16 i + j`` of patch ``(h, w)`` becomes pixel
    ``(16 h + i, 16 w + j)``.

    .. code-block:: python

        logits, heatmap = Detector()(features)   # [B, 384, 16, 16] -> 2 x [B, 1, 256, 256]
    """

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(CHANNELS, PATCH**2, kernel_size=1, bias=True)

    def forward(self, features: Tensor) -> tuple[Tensor, Tensor]:
        """Heatmap logits and sigmoid scores, both ``[B, 1, 16 H, 16 W]``."""
        logits = F.pixel_shuffle(self.conv(features), PATCH)
        return logits, logits.sigmoid()


def head_init_seed(seed: int) -> int:
    """The torch seed of the canonical head of probe seed ``seed`` (:data:`HEAD_INIT_SCHEME`).

    .. code-block:: python

        torch.manual_seed(head_init_seed(17))
    """
    digest = hashlib.sha256(f"pilot-probe-head-init-v1:{int(seed)}".encode()).digest()
    return int.from_bytes(digest[:8], "little") >> 1


def canonical_head(seed: int) -> Detector:
    """The saved canonical initialization every fresh fit copies: drawn on the CPU from a forked, keyed RNG.

    .. code-block:: python

        canonical = canonical_head(cfg["budget"]["probe_seed"])
    """
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.manual_seed(head_init_seed(seed))
        return Detector().eval().requires_grad_(False)


def tensor_sha256(module: nn.Module) -> str:
    """SHA-256 over the names, dtypes, shapes and bytes of every tensor of a module's state.

    .. code-block:: python

        assert tensor_sha256(fit.head) != tensor_sha256(canonical)
    """
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        value = value.detach().cpu().contiguous()
        digest.update(f"{name} {value.dtype} {tuple(value.shape)}\n".encode())
        digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


# ---------------------------------------------------------------------------------------------------------------------
# Precision scopes
# ---------------------------------------------------------------------------------------------------------------------


def _controls(device_type: str) -> tuple[Any, Any]:
    """The FP32 matmul and convolution precision controls of a backend (torch's ``fp32_precision`` API)."""
    if device_type == "cuda":
        return torch.backends.cuda.matmul, torch.backends.cudnn.conv
    if device_type == "cpu":
        return torch.backends.mkldnn.matmul, torch.backends.mkldnn.conv
    raise ValueError(f"unsupported device type {device_type!r}")


def precision_flags(device_type: str) -> dict[str, Any]:
    """The current matmul/convolution precision, autocast state and cuDNN determinism of a backend.

    .. code-block:: python

        with feature_scope("cuda", "tf32"):
            flags = precision_flags("cuda")   # matmul and conv 'tf32', autocast False
    """
    matmul, conv = _controls(device_type)
    flags = {"backend": device_type, "matmul_fp32_precision": matmul.fp32_precision,
             "conv_fp32_precision": conv.fp32_precision, "autocast": torch.is_autocast_enabled(device_type)}
    if device_type == "cuda":
        flags |= {"cudnn_deterministic": torch.backends.cudnn.deterministic,
                  "cudnn_benchmark": torch.backends.cudnn.benchmark}
    return flags


@contextmanager
def _scope(device_type: str, fp32_precision: str, deterministic: bool) -> Iterator[None]:
    """Set the backend's FP32 matmul/convolution precision (and cuDNN determinism), autocast off; restore on exit."""
    matmul, conv = _controls(device_type)
    saved = (matmul.fp32_precision, conv.fp32_precision, torch.backends.cudnn.deterministic,
             torch.backends.cudnn.benchmark)
    matmul.fp32_precision = conv.fp32_precision = fp32_precision
    if device_type == "cuda" and deterministic:
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    try:
        with torch.autocast(device_type, enabled=False):
            yield
    finally:
        matmul.fp32_precision, conv.fp32_precision = saved[:2]
        torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = saved[2:]


@contextmanager
def feature_scope(device_type: str, precision: str = "tf32") -> Iterator[None]:
    """Frozen-feature precision: FP32 tensors, TF32 matmuls and cuDNN convolutions on CUDA, FP32 (IEEE) on the CPU.

    ``precision="fp32"`` gives IEEE FP32 on CUDA as well (the precision check's reference).

    .. code-block:: python

        with feature_scope("cuda", "tf32"):
            grid = patch_features(encoder, x)
    """
    if precision not in FEATURE_PRECISIONS:
        raise ValueError(f"feature precision must be one of {FEATURE_PRECISIONS}, not {precision!r}")
    tf32 = precision == "tf32" and device_type == "cuda"
    with _scope(device_type, "tf32" if tf32 else "ieee", deterministic=False):
        yield


@contextmanager
def head_scope(device_type: str) -> Iterator[None]:
    """Head forward, loss, gradients and AdamW: IEEE FP32, autocast off, deterministic cuDNN on CUDA.

    .. code-block:: python

        with head_scope("cuda"):
            logits, heatmap = head(features)
    """
    with _scope(device_type, "ieee", deterministic=True):
        yield


def feature_precision(device_type: str, configured: str) -> str:
    """The extraction precision actually used: the configured one on CUDA, FP32 on the CPU.

    .. code-block:: python

        feature_precision("cpu", "tf32")   # 'fp32'
    """
    return configured if device_type == "cuda" else "fp32"


# ---------------------------------------------------------------------------------------------------------------------
# Frozen features
# ---------------------------------------------------------------------------------------------------------------------


@torch.no_grad()
def patch_features(encoder: nn.Module, images: Tensor) -> Tensor:
    """Final-block patch tokens after the final LayerNorm as a ``[B, 384, H/16, W/16]`` grid (CLS/storage removed).

    Raises
    ------
    ValueError
        On inputs that are not ``[B, 3, H, W]`` with H and W divisible by 16, a backbone other than ViT-S/16, an
        encoder with a trainable tensor, or an unexpected grid shape.

    .. code-block:: python

        with feature_scope("cuda", "tf32"):
            grid = patch_features(original, x)
    """
    if images.ndim != 4 or images.shape[1] != 3 or any(size % PATCH for size in images.shape[-2:]):
        raise ValueError("Expected [B,3,H,W] inputs with both detector axes divisible by 16")
    if encoder.patch_size != PATCH or encoder.embed_dim != CHANNELS:
        raise ValueError("The detector requires ViT-S/16 features")
    if any(p.requires_grad for p in encoder.parameters()):
        raise ValueError("Feature extraction requires a frozen encoder snapshot")
    encoder.eval()
    grid = encoder.get_intermediate_layers(images, n=1, reshape=True, norm=True)[0]
    expected = (len(images), CHANNELS, images.shape[-2] // PATCH, images.shape[-1] // PATCH)
    if tuple(grid.shape) != expected:
        raise ValueError(f"Final patch features {tuple(grid.shape)} disagree with detector geometry {expected}")
    return grid


# ---------------------------------------------------------------------------------------------------------------------
# Loss, order and fresh fits
# ---------------------------------------------------------------------------------------------------------------------


def masked_bce_sum(logits: Tensor, target: Tensor, eligible: Tensor, pos_weight: float) -> tuple[Tensor, int]:
    """Summed positive-weighted soft-label BCE over eligible pixels, and their count; ignored values never enter it.

    Raises
    ------
    ValueError
        On mismatched shapes, a non-Boolean mask, a negative or non-finite weight, or no eligible pixel.

    .. code-block:: python

        loss_sum, count = masked_bce_sum(logits, target, eligible, weight["pos_weight"])
        loss = loss_sum / count
    """
    if logits.shape != target.shape or logits.shape != eligible.shape or eligible.dtype != torch.bool:
        raise ValueError("Logits, target and Boolean eligibility mask must share the detector geometry")
    if not math.isfinite(pos_weight) or pos_weight < 0:
        raise ValueError("Expected a finite nonnegative training positive weight")
    selected = logits[eligible].float()
    if not selected.numel():
        raise ValueError("All detector pixels are masked")
    loss_sum = F.binary_cross_entropy_with_logits(selected, target[eligible].float(),
                                                  pos_weight=selected.new_tensor(pos_weight), reduction="sum")
    return loss_sum, selected.numel()


def probe_order(frame_ids: Sequence[str], order_seed: int, epoch: int) -> list[str]:
    """One epoch's fitting order: a keyed permutation of the sorted frame IDs (:data:`ORDER_SCHEME`).

    .. code-block:: python

        order = probe_order(train_ids, 29, epoch=0)
    """
    ids = sorted(frame_ids)
    if len(set(ids)) != len(ids):
        raise ValueError("Probe frame IDs must be distinct")
    permutation = stream_rng("order", order_seed, 0, "probe-fit", epoch).permutation(len(ids))
    return [ids[i] for i in permutation]


def batch_sizes(n_frames: int, batch: int) -> list[int]:
    """Batch sizes of one epoch with the final short batch included: ``ceil(n / batch)`` updates.

    .. code-block:: python

        assert batch_sizes(1575, 64) == [64] * 24 + [39]
    """
    return [min(batch, n_frames - start) for start in range(0, n_frames, batch)]


def check_weight(weight: Mapping[str, Any], frame_ids: Sequence[str]) -> None:
    """Refuse a positive weight that is not the train-only weight of exactly these frames, or has zero positive mass.

    Raises
    ------
    ValueError
        If the frame digest or count differs, the positive mass is not positive, or the stored negative mass or weight
        disagrees with the eligible pixel count.

    .. code-block:: python

        check_weight(weight, train_ids)
    """
    ids = sorted(frame_ids)
    if weight["training_ids_sha256"] != fingerprint(ids) or weight["frames"] != len(ids):
        raise ValueError("Positive weight and probe training frames disagree")
    positive, negative, pixels = weight["positive_mass"], weight["negative_mass"], weight["eligible_pixels"]
    if not 0 < positive <= pixels:
        raise ValueError(f"Zero or invalid total positive mass {positive!r} over {pixels} eligible training pixels")
    if negative != pixels - positive or weight["pos_weight"] != negative / positive:
        raise ValueError("Saved positive weight disagrees with eligible training target mass")


class FreshFit:
    """One independent detector copied from the canonical head, with its own AdamW at a constant LR.

    .. code-block:: python

        fit = FreshFit(canonical, {"lr": 1e-3, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.0}, "cuda")
        record = fit.step(features, target, eligible, pos_weight)
    """

    def __init__(self, canonical: Detector, optimizer: Mapping[str, Any], device: torch.device | str) -> None:
        self.device = torch.device(device)
        self.head = copy.deepcopy(canonical).to(self.device).requires_grad_(True).train()
        self.optimizer = torch.optim.AdamW(self.head.parameters(), lr=float(optimizer["lr"]),
                                           betas=tuple(float(b) for b in optimizer["betas"]),
                                           eps=float(optimizer["eps"]), weight_decay=float(optimizer["weight_decay"]))

    def step(self, features: Tensor, target: Tensor, eligible: Tensor, pos_weight: float) -> dict[str, Any]:
        """One head update on one effective batch: loss normalized by its eligible pixels, then AdamW.

        Raises
        ------
        FloatingPointError
            On a non-finite loss or gradient (nothing is stepped).

        .. code-block:: python

            record = fit.step(features[index], targets[index], eligible[index], pos_weight)
        """
        if features.requires_grad:
            raise ValueError("Frozen features must not carry gradients")
        with head_scope(self.device.type):
            self.optimizer.zero_grad(set_to_none=True)
            logits, _ = self.head(features)
            loss_sum, count = masked_bce_sum(logits, target, eligible, pos_weight)
            loss = loss_sum / count
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite detector loss")
            loss.backward()
            grads = [p.grad for p in self.head.parameters()]
            grad_norm = torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in grads]))
            if not torch.isfinite(grad_norm):
                self.optimizer.zero_grad(set_to_none=True)
                raise FloatingPointError("Non-finite detector gradient")
            self.optimizer.step()
        return {"loss": float(loss.detach()), "eligible_pixels": count, "grad_norm": float(grad_norm)}


def fit_fresh(canonical: Detector, optimizer: Mapping[str, Any], features: Tensor, targets: Tensor, eligible: Tensor,
              frame_ids: Sequence[str], pos_weight: float, *, epochs: int, batch: int, order_seed: int,
              log: Any = None) -> tuple[FreshFit, pd.DataFrame]:
    """A fresh fit: copy the canonical head, then ``epochs`` keyed permutations in effective batches (tail included).

    Parameters
    ----------
    canonical : Detector
        The saved canonical initialization (never modified).
    optimizer : Mapping[str, Any]
        AdamW ``lr``, ``betas``, ``eps`` and ``weight_decay``.
    features, targets, eligible : Tensor
        Cached frozen features ``[N, 384, 16, 16]``, Gaussian targets ``[N, 1, 256, 256]`` and Boolean eligibility
        masks of the training frames, in the order of ``frame_ids``, on the fitting device.
    frame_ids : Sequence[str]
        Training frame IDs of the rows above.
    pos_weight : float
        Train-only positive weight.
    epochs, batch, order_seed : int
        Fit budget, effective batch (= microbatch) and order seed.
    log : callable or None
        Called with one line per epoch.

    Returns
    -------
    tuple[FreshFit, pd.DataFrame]
        The fitted head and one row per update: epoch, update, batch size, batch digest, loss, eligible pixels,
        gradient norm, seconds and the head's state digest after the update.

    .. code-block:: python

        fit, history = fit_fresh(canonical, optimizer, f, y, m, ids, 25.79, epochs=5, batch=64, order_seed=29)
    """
    position = {frame: i for i, frame in enumerate(frame_ids)}
    if len(position) != len(frame_ids) or len(frame_ids) != len(features):
        raise ValueError("Expected one distinct frame ID per cached feature row")
    fit = FreshFit(canonical, optimizer, features.device)
    rows, update = [], 0
    for epoch in range(epochs):
        order = probe_order(frame_ids, order_seed, epoch)
        for start in range(0, len(order), batch):
            ids = order[start:start + batch]
            index = torch.tensor([position[f] for f in ids], device=features.device)
            started = time.perf_counter()
            record = fit.step(features[index], targets[index], eligible[index], pos_weight)
            if features.device.type == "cuda":
                torch.cuda.synchronize(features.device)
            rows.append({"epoch": epoch, "update": update, "batch_size": len(ids), "batch_sha256": fingerprint(ids),
                         **record, "seconds": time.perf_counter() - started, "state_sha256": tensor_sha256(fit.head)})
            update += 1
        if log is not None:
            done = [r for r in rows if r["epoch"] == epoch]
            log(f"epoch {epoch}: {len(done)} updates, mean loss {sum(r['loss'] for r in done) / len(done):.5f}")
    return fit, pd.DataFrame(rows)


@torch.no_grad()
def predict(head: nn.Module, features: Tensor, targets: Tensor, eligible: Tensor, pos_weight: float, batch: int
            ) -> Iterator[tuple[int, Tensor, list[float], list[int]]]:
    """Heatmaps and per-frame eligible-pixel BCE sums of cached features, batch by batch (IEEE FP32).

    Yields
    ------
    tuple[int, Tensor, list[float], list[int]]
        Start row, CPU float32 heatmaps ``[b, 256, 256]``, per-frame loss sums and eligible pixel counts (a frame
        with no eligible pixel has sum 0 and count 0: its loss is undefined).

    .. code-block:: python

        for start, heatmaps, sums, counts in predict(fit.head, features, targets, eligible, pos_weight, 64):
            ...
    """
    with head_scope(features.device.type):
        for start in range(0, len(features), batch):
            logits, heatmap = head(features[start:start + batch])
            sums, counts = [], []
            for i in range(len(logits)):
                mask = eligible[start + i]
                if not bool(mask.any()):
                    sums.append(0.0)
                    counts.append(0)
                    continue
                loss_sum, count = masked_bce_sum(logits[i], targets[start + i], mask, pos_weight)
                sums.append(float(loss_sum))
                counts.append(count)
            yield start, heatmap[:, 0].float().cpu(), sums, counts


def probe_protocol(*, backbone: Mapping[str, Any], probe: Mapping[str, Any], optimizer: Mapping[str, Any],
                   probe_seed: int, order_seed: int, canonical: Detector, train_ids: Sequence[str],
                   weight: Mapping[str, Any], target: Mapping[str, Any], preprocessing: Mapping[str, Any],
                   scoring: Mapping[str, Any], intensity_edges: Sequence[float], extraction: Mapping[str, Any],
                   head: Mapping[str, Any], inputs: Mapping[str, Any]) -> dict[str, Any]:
    """Everything a matched fresh fit and its scoring must share; its SHA-256 identifies the probe protocol.

    The encoder is not part of the protocol: each arm's snapshot is recorded beside it.

    .. code-block:: python

        protocol = probe_protocol(backbone=cfg["backbone"], probe=cfg["budget"]["probe"], ...)
        protocol_sha256 = fingerprint(protocol)
    """
    ids = sorted(train_ids)
    check_weight(weight, ids)
    epochs, batch = int(probe["epochs"]), int(probe["effective_batch"])
    sizes = batch_sizes(len(ids), batch)
    return {
        "version": "pilot-probe-protocol-v1",
        "backbone": {"hub_entry": backbone["hub_entry"], "weights_sha256": backbone["weights_sha256"],
                     "dinov3_commit": backbone["dinov3_commit"], "rope_augmentation": None},
        "features": FEATURES,
        "extraction": dict(extraction),
        "preprocessing": dict(preprocessing),
        "head": {"layer": "Conv2d(384, 256, kernel_size=1, bias=True) + pixel_shuffle(16) + sigmoid",
                 "trainable_parameters": HEAD_PARAMETERS, "init": HEAD_INIT_SCHEME,
                 "canonical_sha256": tensor_sha256(canonical), **head},
        "optimizer": {"name": "AdamW", **{k: optimizer[k] for k in ("lr", "betas", "eps", "weight_decay")},
                      "schedule": "constant"},
        "budget": {"epochs": epochs, "effective_batch": batch, "microbatch": int(probe["microbatch"]),
                   "accumulation": int(probe["accumulation"]), "tail": probe["tail"], "train_frames": len(ids),
                   "updates_per_epoch": len(sizes), "batch_sizes": sizes, "updates_per_fit": epochs * len(sizes)},
        "order": {"scheme": ORDER_SCHEME, "probe_seed": int(probe_seed), "order_seed": int(order_seed),
                  "epoch_sha256": [fingerprint(probe_order(ids, order_seed, e)) for e in range(epochs)]},
        "loss": ("masked BCEWithLogitsLoss(pos_weight) summed over eligible pixels (A7 edge/beam cut at the view's "
                 "effective alpha, minus the rejected-site mask) / eligible pixels of the update's batch"),
        "target": dict(target),
        "training_weight": {k: weight[k] for k in ("version", "frames", "training_ids_sha256",
                                                    "training_labels_sha256", "a7_identity_key", "eligible_pixels",
                                                    "positive_mass", "negative_mass", "pos_weight")},
        "scoring": dict(scoring),
        "intensity_bins": {"edges_I_G": [float(e) for e in intensity_edges],
                           "rule": "bin = number of edges <= I_G (quantiles of all accepted training centers)"},
        "inputs": dict(inputs),
    }
