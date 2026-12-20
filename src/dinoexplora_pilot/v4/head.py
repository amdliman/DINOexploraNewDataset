"""Question 2 head: one identical lightweight peak-set readout on frozen features of every encoder.

Architecture: 1x1 conv 1152 -> 128 + GELU on blocks 2+3+4, 1x1 conv 384 -> 128 + GELU on block 11, concatenation,
3x3 conv 256 -> 128 + GELU, then independent 1x1 projections with pixel shuffle x16 for the center logit, two offsets
bounded to (-3, 3) px (``3 tanh``) and a nonnegative ``log1p(I / s_train)`` (softplus). One keyed initialization
(seed 17) is copied for every fit. Losses are V3's ``component_losses`` (V1 positive-weighted BCE on eligible pixels;
0.5 [SmoothL1(row) + SmoothL1(col)] over the 3 px nearest-center support S; SmoothL1 strength over S and over the
eligible background B), summed with unit coefficients, trained with the project head AdamW for 500 updates of
batch 64 in deterministic cycling order.

.. code-block:: python

    start = canonical_head(cfg)
    fit = fit_head(start, feats_a, feats_b, ids, refs, cfg, v1, device)
    frames = decode_frames(fit.head, dev_a, dev_b, dev_frames, refs, fit.constants, cfg)
"""

import copy
import hashlib
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn

from dinoexplora_pilot.v4.common import fingerprint, require

INIT_PREFIX = "v4-head-init-v1"


class PeakHead(nn.Module):
    """The V4 peak-set head (module docstring).

    .. code-block:: python

        out = PeakHead()(torch.zeros(2, 1152, 16, 16), torch.zeros(2, 384, 16, 16))
        out.center.shape   # (2, 1, 256, 256)
    """

    def __init__(self, width: int = 128, in_a: int = 1152, in_b: int = 384, bound: float = 3.0) -> None:
        super().__init__()
        self.bound = float(bound)
        self.proj_a = nn.Conv2d(in_a, width, 1)
        self.proj_b = nn.Conv2d(in_b, width, 1)
        self.mix = nn.Conv2d(2 * width, width, 3, padding=1)
        self.center = nn.Conv2d(width, 256, 1)
        self.offset = nn.Conv2d(width, 2 * 256, 1)
        self.strength = nn.Conv2d(width, 256, 1)
        self.act = nn.GELU()
        self.shuffle = nn.PixelShuffle(16)

    def forward(self, a: Tensor, b: Tensor) -> Any:
        """Center logits, bounded offsets (px) and log strength at full detector resolution.

        .. code-block:: python

            out = head(a, b)
        """
        from dinoexplora_pilot.v3.readout import Outputs

        h = self.act(self.mix(torch.cat([self.act(self.proj_a(a)), self.act(self.proj_b(b))], dim=1)))
        center = self.shuffle(self.center(h))
        offset = self.bound * torch.tanh(self.shuffle(self.offset(h)))
        strength = nn.functional.softplus(self.shuffle(self.strength(h)))
        return Outputs(center, offset, strength)


def canonical_head(cfg: Mapping[str, Any]) -> PeakHead:
    """The keyed initial head shared by every fit (``SHA-256('v4-head-init-v1:<seed>')`` seeds the CPU generator).

    .. code-block:: python

        start = canonical_head(cfg)
    """
    h = cfg["head"]
    seed = int.from_bytes(hashlib.sha256(f"{INIT_PREFIX}:{int(h['seed'])}".encode()).digest()[:8], "little") >> 1
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        head = PeakHead(int(h["width"]), 384 * len(h["blocks_a"]), 384, float(h["offset_bound_px"]))
    return head.requires_grad_(False)


def cycle_batches(ids: Sequence[str], updates: int, batch: int, order_seed: int) -> Iterator[list[str]]:
    """Exactly ``updates`` batches: each epoch's keyed permutation (``probe.probe_order``) in slices of ``batch``,
    including the epoch's short tail (V3's ``encoder_a.orders`` for 500 x 64).

    .. code-block:: python

        list(cycle_batches(ids, 500, 64, 29))[0][:3]
    """
    from dinoexplora_pilot.probe import probe_order

    update = epoch = 0
    while True:
        order = probe_order(ids, order_seed, epoch)
        for begin in range(0, len(order), batch):
            yield order[begin:begin + batch]
            update += 1
            if update == updates:
                return
        epoch += 1


@dataclass
class Targets:
    """Dense targets of a frame set (CPU tensors, frame order of ``ids``) and the set's constants.

    .. code-block:: python

        t = build_targets(ids, refs)
    """

    ids: list[str]
    y: Tensor
    m: Tensor
    s: Tensor
    off: Tensor
    strength: Tensor
    constants: dict[str, float] = field(default_factory=dict)


def build_targets(ids: Sequence[str], refs: Mapping[str, Any], support_px: float = 3.0) -> Targets:
    """V1 Gaussian center targets and eligibility, plus V3 dense offset/strength targets, from these frames only.

    ``pos_weight`` = (eligible - positive mass) / positive mass and ``s_train`` = median reference ``I_G`` are fitted
    on exactly these frames.

    .. code-block:: python

        t = build_targets(panel_ids, train_refs)
    """
    from dinoexplora_pilot.probe_targets import build_target, eligibility_mask
    from dinoexplora_pilot.v3.readout import dense_target

    ids = list(ids)
    ys, ms = [], []
    for f in ids:
        r = refs[f]
        m = eligibility_mask(r.alpha_eff, r.ignore)
        ys.append(build_target(r.peaks[["row", "col"]].to_numpy(), m))
        ms.append(m)
    pixels = sum(int(m.sum()) for m in ms)
    positive = sum(float(np.sum(y, where=m, dtype=np.float64)) for y, m in zip(ys, ms, strict=True))
    heights = np.concatenate([refs[f].peaks.I_G.to_numpy(float) for f in ids])
    require(positive > 0 and len(heights) and np.isfinite(heights).all() and (heights > 0).all(),
            "invalid training targets")
    s_train = float(np.median(heights))
    ss, offs, strengths = [], [], []
    for f, m in zip(ids, ms, strict=True):
        p = refs[f].peaks
        t = dense_target(p[["row", "col"]].to_numpy(float), p.I_G.to_numpy(float), m, s_train, support_px)
        ss.append(t.supervised)
        offs.append(t.offset)
        strengths.append(t.strength)
    stack = lambda a, dt: torch.from_numpy(np.stack(a)[:, None] if np.stack(a).ndim == 3 else np.stack(a)).to(dt)
    return Targets(ids, stack(ys, torch.float32), stack(ms, torch.bool), stack(ss, torch.bool),
                   torch.from_numpy(np.stack(offs)), stack(strengths, torch.float32),
                   {"pos_weight": (pixels - positive) / positive, "s_train": s_train, "frames": len(ids),
                    "references": len(heights), "eligible_pixels": pixels, "positive_mass": positive})


@dataclass
class Fit:
    """A trained head, its constants and its per-update history.

    .. code-block:: python

        fit.constants["s_train"], fit.history[-1]["loss"]
    """

    head: PeakHead
    constants: dict[str, float]
    history: list[dict[str, Any]]
    order_digest: str


def fit_head(start: PeakHead, feats_a: Tensor, feats_b: Tensor, index_of: Mapping[str, int], targets: Targets,
             cfg: Mapping[str, Any], optimizer: Mapping[str, Any], device: torch.device,
             updates: int | None = None, batches: Sequence[Sequence[str]] | None = None) -> Fit:
    """Fresh fit from ``start`` on the frames of ``targets`` (features indexed by ``index_of``).

    .. code-block:: python

        fit = fit_head(start, a, b, index_of, targets, cfg, v1["detector"]["optimizer"], device)
    """
    from dinoexplora_pilot.v3.readout import COMPONENTS, Batch, MultiFit

    h = cfg["head"]
    n = int(updates if updates is not None else h["updates"])
    # V3's fitter step (zero_grad, forward, losses, finite checks, backward, AdamW) on the V4 head.
    fit = MultiFit.__new__(MultiFit)
    fit.device, fit.head_id, fit.active = torch.device(device), "V4", COMPONENTS
    fit.head = copy.deepcopy(start).to(device).requires_grad_(True).train()
    fit.optimizer = torch.optim.AdamW(fit.head.parameters(), lr=float(optimizer["lr"]),
                                      betas=tuple(float(b) for b in optimizer["betas"]), eps=float(optimizer["eps"]),
                                      weight_decay=float(optimizer["weight_decay"]))
    fit.groups = {"all": list(fit.head.named_parameters())}
    pos = {f: i for i, f in enumerate(targets.ids)}
    full = Batch(targets.y, targets.m, targets.s, targets.off, targets.strength)
    order = batches if batches is not None else list(cycle_batches(targets.ids, n, int(h["batch"]),
                                                                    int(h["order_seed"])))
    history = []
    for u, frames in enumerate(order, 1):
        local = torch.tensor([pos[f] for f in frames])
        rows = torch.tensor([index_of[f] for f in frames], device=feats_a.device)
        batch = full.take(local)
        batch = Batch(*(t.to(device, non_blocking=True) for t in (batch.y, batch.m, batch.s, batch.off,
                                                                  batch.strength)))
        a, b = feats_a[rows].to(device).float(), feats_b[rows].to(device).float()
        record = fit.step((a, b), batch, targets.constants["pos_weight"])
        history.append({"update": u, "batch_size": len(frames), **record})
    return Fit(fit.head.requires_grad_(False).eval(), dict(targets.constants), history, fingerprint(order))


def overfit_check(start: PeakHead, feats_a: Tensor, feats_b: Tensor, index_of: Mapping[str, int],
                  refs: Mapping[str, Any], ids: Sequence[str], cfg: Mapping[str, Any], optimizer: Mapping[str, Any],
                  device: torch.device) -> dict[str, Any]:
    """Small-batch overfit: the same few frames every update; the loss must drop by the configured fraction.

    .. code-block:: python

        overfit_check(start, a, b, index_of, refs, ids[:4], cfg, opt, device)["passed"]
    """
    spec = cfg["head"]["overfit"]
    ids = list(ids)[:int(spec["frames"])]
    targets = build_targets(ids, refs, float(cfg["head"]["support_px"]))
    fit = fit_head(start, feats_a, feats_b, index_of, targets, cfg, optimizer, device,
                   batches=[ids] * int(spec["updates"]))
    first, last = fit.history[0]["loss"], fit.history[-1]["loss"]
    drop = 1 - last / first
    return {"frames": ids, "updates": int(spec["updates"]), "first_loss": first, "last_loss": last,
            "relative_drop": drop, "required_drop": float(spec["required_drop"]),
            "passed": bool(drop >= float(spec["required_drop"]))}


def refine_within_support(d: Mapping[str, np.ndarray], mask: np.ndarray) -> np.ndarray:
    """Refined (row, col) where the rounded refined point is inside the frame and the valid mask; else the anchor.

    .. code-block:: python

        rc = refine_within_support(decoded, geometric_mask(2.0))
    """
    rows, cols = np.asarray(d["row"], np.float64), np.asarray(d["col"], np.float64)
    h, w = mask.shape
    rr, cc = np.rint(rows).astype(np.int64), np.rint(cols).astype(np.int64)
    inside = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
    ok = inside.copy()
    ok[inside] = mask[rr[inside], cc[inside]]
    anchor = np.column_stack([d["anchor_row"], d["anchor_col"]]).astype(np.float64)
    return np.where(ok[:, None], np.column_stack([rows, cols]), anchor)


@torch.no_grad()
def predict_maps(head: PeakHead, feats: Callable[[int, int], tuple[Tensor, Tensor]], n: int, batch: int,
                 device: torch.device) -> Iterator[tuple[int, np.ndarray, np.ndarray, np.ndarray]]:
    """Center sigmoid, offsets and log-strength maps of ``n`` frames in batches (head FP32 scope).

    .. code-block:: python

        for begin, center, offset, strength in predict_maps(head, lambda i, j: (a[i:j], b[i:j]), 525, 32, dev): ...
    """
    from dinoexplora_pilot.probe import head_scope

    head.eval()
    with head_scope(device.type):
        for begin in range(0, n, batch):
            end = min(n, begin + batch)
            a, b = feats(begin, end)
            out = head(a.to(device).float(), b.to(device).float())
            yield (begin, out.center.sigmoid()[:, 0].cpu().numpy(), out.offset.cpu().numpy(),
                   out.strength[:, 0].cpu().numpy())


def decode_frame(center: np.ndarray, offset: np.ndarray, strength: np.ndarray, mask: np.ndarray, s_train: float
                 ) -> dict[str, np.ndarray]:
    """All post-NMS candidates (threshold 0, NMS 3 px, deterministic order) with refined positions and strengths.

    .. code-block:: python

        cand = decode_frame(center, offset, strength, geometric_mask(2.0), fit.constants["s_train"])
    """
    from dinoexplora_pilot.v3.readout import decode

    d = decode(center, mask, offset, strength, s_train)
    rc = refine_within_support(d, mask)
    return {"score": d["score"].astype(np.float64), "rc": rc, "strength": np.maximum(d["strength"], 0).astype(np.float64),
            "anchor": np.column_stack([d["anchor_row"], d["anchor_col"]]).astype(np.int64)}
