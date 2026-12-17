"""V3 Stage 3A readouts: heads, keyed starts, dense targets, losses, the fitter, the gradient audit and decoding.

The design is frozen in ``reports/v3/stage_02c/freeze_r2/readout_proposal.json`` (V3.3). Every head reads frozen
features of the original DINOv3 encoder (or, for IMG, its model input) and predicts a centre logit; offset heads add
a dense ``(delta_row, delta_col)`` map bounded by ``3 tanh``, strength heads a dense ``softplus`` map of
``log1p(I / s_train)``.

========  ==========================================================================================  ==========
Head      Architecture                                                                                Parameters
========  ==========================================================================================  ==========
H0        V1 ``Detector``: 1 x 1 conv 384 -> 256 on block 2, ``pixel_shuffle(16)``                     98,560
H1        H0 + independent offset branch (384 -> 512, ``pixel_shuffle``, ``3 tanh``)                     295,680
H2        H1 + independent dense strength branch (384 -> 256, ``pixel_shuffle``, ``softplus``)           394,240
H3c       H3's network trained on the centre loss only (99 unused output rows stay at their start)       77,188
H3        4 x (1 x 1, 384 -> 8) of block 2, bilinear x16, V2 ImageFCN body, 1 x 1 conv 32 -> 4           77,188
H3m       H3 with inputs from blocks 2, 5, 8 and 11                                                      77,188
IMG       V2 ImageFCN body on the model input, 1 x 1 conv 32 -> 4                                        56,516
========  ==========================================================================================  ==========

.. code-block:: python

    head = start("H3", 17)                                  # frozen CPU start; H3c, H3 and H3m are equal
    fit = MultiFit(head, "H3", optimizer, "cuda")
    record = fit.step(inputs, batch, pos_weight)
"""

import copy
import hashlib
import json
import math
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from dinoexplora_pilot.probe import CHANNELS, PATCH, Detector, canonical_head, head_scope, masked_bce_sum

VERSION = "v3-readout-1"
HEADS = ("H0", "H1", "H2", "H3c", "H3", "H3m", "IMG")
SELECTABLE = ("H0", "H1", "H2", "H3c", "H3", "H3m")
COMPLEXITY = {"H0": 0, "H1": 1, "H2": 2, "H3c": 3, "H3": 4, "H3m": 5}
COMPONENTS = ("center", "offset", "strength_pos", "strength_bg")
LOSSES = {"H0": ("center",), "H1": ("center", "offset"), "H2": COMPONENTS, "H3c": ("center",), "H3": COMPONENTS,
          "H3m": COMPONENTS, "IMG": COMPONENTS}
INPUT_BLOCKS = {"H0": (2,), "H1": (2,), "H2": (2,), "H3c": (2, 2, 2, 2), "H3": (2, 2, 2, 2), "H3m": (2, 5, 8, 11),
                "IMG": ()}
OFFSET_HEADS = ("H1", "H2", "H3", "H3m", "IMG")
STRENGTH_HEADS = ("H2", "H3", "H3m", "IMG")
AUDITED = ("H3c", "H3", "H3m", "IMG")
PARAMETERS = {"H0": 98_560, "H1": 295_680, "H2": 394_240, "H3c": 77_188, "H3": 77_188, "H3m": 77_188, "IMG": 56_516}
H3C_INACTIVE = 99
OFFSET_BOUND_PX = 3.0
SUPPORT_PX = 3.0
WIDTH = 32
DILATIONS = (1, 1, 2, 4, 8, 16, 1)
PROJECTION = 8
OUTPUTS = 4
INIT_PREFIX = "v3-stage03a-readout-init-v1:"
SHAPE = (256, 256)


# ---------------------------------------------------------------------------------------------------------------------
# Heads
# ---------------------------------------------------------------------------------------------------------------------


@dataclass
class Outputs:
    """One forward pass: centre logits ``[B, 1, H, W]``; offsets in px ``[B, 2, H, W]`` strictly inside (-3, 3); and
    predicted ``log1p(I / s_train)`` ``[B, 1, H, W]`` (>= 0). Absent outputs are None.

    .. code-block:: python

        out = start("H2", 17)(tokens)
        out.center.shape, out.offset.shape, out.strength.shape
    """

    center: Tensor
    offset: Tensor | None
    strength: Tensor | None


def split_outputs(z: Tensor) -> Outputs:
    """The four output channels of an FCN head: centre logit, ``3 tanh`` offsets and ``softplus`` strength.

    .. code-block:: python

        out = split_outputs(torch.zeros(1, 4, 256, 256))
    """
    return Outputs(z[:, 0:1], OFFSET_BOUND_PX * torch.tanh(z[:, 1:3]), F.softplus(z[:, 3:4]))


def bilinear_matrix(n: int = 16, scale: int = PATCH) -> Tensor:
    """``[n scale, n]`` weights of 1-D bilinear upsampling with ``align_corners=False`` (token centres at
    ``scale h + (scale - 1) / 2``; edges clamped), as torch's ``upsample_bilinear2d``.

    .. code-block:: python

        u = bilinear_matrix()      # [256, 16]; rows sum to 1
    """
    src = np.maximum((np.arange(n * scale) + 0.5) / scale - 0.5, 0.0)
    i0 = np.minimum(np.floor(src).astype(np.int64), n - 1)
    i1 = np.minimum(i0 + 1, n - 1)
    w1 = src - i0
    m = np.zeros((n * scale, n), np.float64)
    np.add.at(m, (np.arange(n * scale), i0), 1.0 - w1)
    np.add.at(m, (np.arange(n * scale), i1), w1)
    return torch.from_numpy(m.astype(np.float32))


class Upsample16(nn.Module):
    """Fixed separable bilinear x16 upsampling as two matrix products (deterministic forward and backward).

    The matrix is a non-persistent buffer, so it is not part of the head's state digest.

    .. code-block:: python

        Upsample16()(torch.zeros(2, 32, 16, 16)).shape   # [2, 32, 256, 256]
    """

    def __init__(self) -> None:
        super().__init__()
        self.register_buffer("matrix", bilinear_matrix(), persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        """``U x U^T`` per channel."""
        return torch.matmul(torch.matmul(self.matrix, x), self.matrix.t())


def fcn_body(in_channels: int) -> nn.Sequential:
    """V2's ImageFCN body: 7 x [dilated 3 x 3 conv, width 32, + GELU], dilations 1, 1, 2, 4, 8, 16, 1 (67 px).

    .. code-block:: python

        body = fcn_body(32)      # parameters body.0, body.2, ..., body.12
    """
    layers: list[nn.Module] = []
    channels = in_channels
    for d in DILATIONS:
        layers += [nn.Conv2d(channels, WIDTH, 3, padding=int(d), dilation=int(d)), nn.GELU()]
        channels = WIDTH
    return nn.Sequential(*layers)


class BranchHead(nn.Module):
    """H0, H1 and H2: the V1 centre ``Detector`` plus independent offset and strength branches on block 2.

    The branches share no parameter, so (with per-parameter AdamW) the centre branch evolves exactly as H0 and the
    offset branch of H2 exactly as H1's.

    .. code-block:: python

        out = BranchHead(offset=True, strength=False)(tokens)
    """

    def __init__(self, offset: bool, strength: bool) -> None:
        super().__init__()
        self.center = Detector()
        self.offset = nn.Conv2d(CHANNELS, 2 * PATCH**2, 1) if offset else None
        self.strength = nn.Conv2d(CHANNELS, PATCH**2, 1) if strength else None

    def forward(self, tokens: Tensor) -> Outputs:
        """Outputs of block-2 tokens ``[B, 384, 16, 16]`` (the centre logits are V1 ``Detector`` logits)."""
        logits = F.pixel_shuffle(self.center.conv(tokens), PATCH)
        offset = OFFSET_BOUND_PX * torch.tanh(F.pixel_shuffle(self.offset(tokens), PATCH)) \
            if self.offset is not None else None
        strength = F.softplus(F.pixel_shuffle(self.strength(tokens), PATCH)) if self.strength is not None else None
        return Outputs(logits, offset, strength)


class TokenFCN(nn.Module):
    """H3c, H3 and H3m: four 1 x 1 projections 384 -> 8, bilinear x16, V2's FCN body and a 1 x 1 conv 32 -> 4.

    .. code-block:: python

        out = TokenFCN()(t2, t2, t2, t2)          # H3; H3m reads (t2, t5, t8, t11)
    """

    def __init__(self, n_inputs: int = 4) -> None:
        super().__init__()
        self.projections = nn.ModuleList(nn.Conv2d(CHANNELS, PROJECTION, 1) for _ in range(n_inputs))
        self.upsample = Upsample16()
        self.body = fcn_body(PROJECTION * n_inputs)
        self.out = nn.Conv2d(WIDTH, OUTPUTS, 1)

    def forward(self, *tokens: Tensor) -> Outputs:
        """Outputs of one token tensor ``[B, 384, 16, 16]`` per projection."""
        x = torch.cat([p(t) for p, t in zip(self.projections, tokens, strict=True)], dim=1)
        return split_outputs(self.out(self.body(self.upsample(x))))


class ImageHead(nn.Module):
    """IMG: V2's FCN body on the model input ``[B, 3, 256, 256]`` with H3's four outputs.

    .. code-block:: python

        out = ImageHead()(images)
    """

    def __init__(self) -> None:
        super().__init__()
        self.body = fcn_body(3)
        self.out = nn.Conv2d(WIDTH, OUTPUTS, 1)

    def forward(self, images: Tensor) -> Outputs:
        """Outputs of model inputs."""
        return split_outputs(self.out(self.body(images)))


def init_key(head_id: str) -> dict[str, Any] | None:
    """The architecture key of a head's keyed start (None for H0, which is V1's ``canonical_head``).

    The FCN key omits the input blocks, so H3c, H3 and H3m start bitwise equal.

    .. code-block:: python

        init_key("H3") == init_key("H3m")   # True
    """
    if head_id in ("H3c", "H3", "H3m"):
        return {"head": "token_fcn", "projections": 4, "projection_channels": PROJECTION, "width": WIDTH,
                "dilations": list(DILATIONS), "outputs": OUTPUTS, "upsample": "bilinear_x16_align_corners_false"}
    if head_id == "IMG":
        return {"head": "image_fcn", "in_channels": 3, "width": WIDTH, "dilations": list(DILATIONS),
                "outputs": OUTPUTS}
    return None


def keyed_seed(key: Mapping[str, Any], probe_seed: int) -> int:
    """The torch seed of a keyed start: the first 8 bytes of SHA-256 of the key and probe seed (shifted to int63).

    .. code-block:: python

        torch.manual_seed(keyed_seed(init_key("H3"), 17))
    """
    text = INIT_PREFIX + json.dumps([dict(key), int(probe_seed)], sort_keys=True)
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little") >> 1


def _keyed(build: Callable[[], nn.Module], key: Mapping[str, Any], probe_seed: int) -> nn.Module:
    """A module built on the CPU from a forked RNG seeded by the key (the global RNG is untouched)."""
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.manual_seed(keyed_seed(key, probe_seed))
        return build().eval().requires_grad_(False)


def start(head_id: str, probe_seed: int) -> nn.Module:
    """The frozen canonical start of a head (CPU, eval); every fit copies it.

    H0/H1/H2's centre branch is V1's ``canonical_head(probe_seed)``; the offset and strength branches are keyed by
    their role, so H1 and H2 share the offset start.

    .. code-block:: python

        h0 = start("H0", 17)       # tensor_sha256(h0.center) = V1's canonical start
    """
    if head_id in ("H0", "H1", "H2"):
        with torch.random.fork_rng(devices=[]), torch.device("cpu"):
            head = BranchHead(offset=head_id != "H0", strength=head_id == "H2")
        head.center = canonical_head(probe_seed)
        if head.offset is not None:
            head.offset = _keyed(lambda: nn.Conv2d(CHANNELS, 2 * PATCH**2, 1),
                                 {"branch": "offset", "out_channels": 2 * PATCH**2}, probe_seed)
        if head.strength is not None:
            head.strength = _keyed(lambda: nn.Conv2d(CHANNELS, PATCH**2, 1),
                                   {"branch": "strength", "out_channels": PATCH**2}, probe_seed)
        return head.eval().requires_grad_(False)
    key = init_key(head_id)
    if key is None:
        raise ValueError(f"unknown head {head_id!r}; expected one of {HEADS}")
    return _keyed(TokenFCN if head_id != "IMG" else ImageHead, key, probe_seed)


def parameter_count(head: nn.Module) -> int:
    """Number of parameters (the bilinear matrix is a buffer, not a parameter).

    .. code-block:: python

        parameter_count(start("H3", 17))   # 77,188
    """
    return sum(p.numel() for p in head.parameters())


def parameter_groups(head_id: str, head: nn.Module) -> dict[str, list[tuple[str, nn.Parameter]]]:
    """Named parameter groups: branches of H0-H2 (``center``, ``offset``, ``strength``) or the FCN parts
    (``projection``, ``body``, ``out``).

    .. code-block:: python

        [n for n, _ in parameter_groups("H3", head)["body"]]   # body.0.weight, ..., body.12.bias
    """
    groups: dict[str, list[tuple[str, nn.Parameter]]] = {}
    for name, p in head.named_parameters():
        group = name.split(".")[0]
        groups.setdefault("projection" if group == "projections" else group, []).append((name, p))
    return groups


def unused_rows(head: nn.Module) -> dict[str, Tensor]:
    """H3c's output rows that no loss reads (offset and strength channels of the final 1 x 1 conv), as copies.

    .. code-block:: python

        before = unused_rows(start("H3c", 17))
    """
    return {"out.weight[1:4]": head.out.weight[1:].detach().cpu().clone(),
            "out.bias[1:4]": head.out.bias[1:].detach().cpu().clone()}


# ---------------------------------------------------------------------------------------------------------------------
# Dense targets
# ---------------------------------------------------------------------------------------------------------------------


@dataclass
class DenseTarget:
    """Dense offset and strength targets of one frame, with the assignment audit.

    Attributes
    ----------
    owner : np.ndarray
        ``int32 [H, W]``: the assigned reference of each pixel of S, -1 elsewhere.
    offset : np.ndarray
        ``float32 [2, H, W]``: reference minus pixel on S, 0 elsewhere.
    strength : np.ndarray
        ``float32 [H, W]``: ``log1p(I / s_train)`` on S, 0 elsewhere (the eligible background B is 0).
    reference : dict[str, np.ndarray]
        Per reference: owned pixels, owned contested pixels, owned tie-broken pixels, anchor collision and
        ineligible anchor flags.
    counts : dict[str, int]
        ``S``, ``B``, contested and tie-broken pixels, unowned references, anchor collisions, ineligible anchors.

    .. code-block:: python

        t = dense_target(refs, I, eligible, s_train)
    """

    owner: np.ndarray
    offset: np.ndarray
    strength: np.ndarray
    reference: dict[str, np.ndarray]
    counts: dict[str, int] = field(default_factory=dict)

    @property
    def supervised(self) -> np.ndarray:
        """The positive set S."""
        return self.owner >= 0


def dense_target(refs: np.ndarray, strength: np.ndarray, eligible: np.ndarray, s_train: float,
                 radius: float = SUPPORT_PX) -> DenseTarget:
    """Nearest-reference assignment of every eligible pixel within ``radius`` (inclusive, Euclidean distance from
    the pixel centre); exact ties go to the lower reference index.

    S equals V1's positive centre-target set (eligible pixels where the Gaussian target is above zero). The anchor of
    a reference is its nearest integer pixel (``np.rint``, as Stage 2B); an anchor collision is an eligible anchor
    owned by another reference.

    .. code-block:: python

        t = dense_target(np.array([[10.2, 20.0]]), np.array([5.0]), np.ones((256, 256), bool), 2.5)
    """
    refs = np.asarray(refs, dtype=np.float64).reshape(-1, 2)
    strength = np.asarray(strength, dtype=np.float64).reshape(-1)
    h, w = eligible.shape
    n = len(refs)
    owner = np.full((h, w), -1, np.int32)
    offset = np.zeros((2, h, w), np.float32)
    target = np.zeros((h, w), np.float32)
    per = {k: np.zeros(n, np.int64) for k in ("owned", "owned_contested", "owned_tied")}
    per |= {"anchor_collision": np.zeros(n, bool), "anchor_ineligible": np.zeros(n, bool)}
    counts = {"S": 0, "B": int(eligible.sum()), "contested_pixels": 0, "tied_pixels": 0, "unowned_references": 0,
              "anchor_collisions": 0, "ineligible_anchors": 0, "references": n}
    if n == 0:
        return DenseTarget(owner, offset, target, per, counts)
    # Every (reference, pixel) pair within the radius, from a window around each reference.
    r = math.ceil(radius) + 1
    dy, dx = np.mgrid[-r:r + 1, -r:r + 1]
    base = np.floor(refs).astype(np.int64)
    pr = (base[:, 0, None] + dy.ravel()[None]).ravel()
    pc = (base[:, 1, None] + dx.ravel()[None]).ravel()
    k = np.repeat(np.arange(n), dy.size)
    inside = (pr >= 0) & (pr < h) & (pc >= 0) & (pc < w)
    pr, pc, k = pr[inside], pc[inside], k[inside]
    d = np.hypot(pr - refs[k, 0], pc - refs[k, 1])
    keep = (d <= radius) & eligible[pr, pc]
    pr, pc, k, d = pr[keep], pc[keep], k[keep], d[keep]
    pix = pr * w + pc
    # Per pixel: the smallest distance wins, exact ties to the lower reference index.
    order = np.lexsort((k, d, pix))
    pix, k, d, pr, pc = pix[order], k[order], d[order], pr[order], pc[order]
    first = np.r_[True, pix[1:] != pix[:-1]]
    starts = np.flatnonzero(first)
    sizes = np.diff(np.r_[starts, len(pix)])
    win_k, win_r, win_c = k[first], pr[first], pc[first]
    contested = sizes >= 2
    second = np.where(contested, d[np.minimum(starts + 1, len(d) - 1)], np.inf)
    tied = contested & (second == d[first])
    owner[win_r, win_c] = win_k
    offset[0, win_r, win_c] = (refs[win_k, 0] - win_r).astype(np.float32)
    offset[1, win_r, win_c] = (refs[win_k, 1] - win_c).astype(np.float32)
    target[win_r, win_c] = np.log1p(strength[win_k] / s_train).astype(np.float32)
    per["owned"] = np.bincount(win_k, minlength=n)
    per["owned_contested"] = np.bincount(win_k[contested], minlength=n)
    per["owned_tied"] = np.bincount(win_k[tied], minlength=n)
    anchor = np.rint(refs).astype(np.int64).clip(0, [h - 1, w - 1])
    per["anchor_ineligible"] = ~eligible[anchor[:, 0], anchor[:, 1]]
    held = owner[anchor[:, 0], anchor[:, 1]]
    per["anchor_collision"] = ~per["anchor_ineligible"] & (held >= 0) & (held != np.arange(n))
    counts |= {"S": len(win_k), "B": int(eligible.sum()) - len(win_k), "contested_pixels": int(contested.sum()),
               "tied_pixels": int(tied.sum()), "unowned_references": int((per["owned"] == 0).sum()),
               "anchor_collisions": int(per["anchor_collision"].sum()),
               "ineligible_anchors": int(per["anchor_ineligible"].sum())}
    return DenseTarget(owner, offset, target, per, counts)


# ---------------------------------------------------------------------------------------------------------------------
# Losses and the fitter
# ---------------------------------------------------------------------------------------------------------------------


@dataclass
class Batch:
    """Targets of one batch: V1 centre target ``y`` and eligibility ``m`` ``[B, 1, H, W]``; positive set ``s``
    ``[B, 1, H, W]`` (bool), offset targets ``[B, 2, H, W]`` and strength targets ``[B, 1, H, W]``.

    .. code-block:: python

        batch = Batch(y[index], m[index], s[index], off[index], strength[index])
    """

    y: Tensor
    m: Tensor
    s: Tensor | None = None
    off: Tensor | None = None
    strength: Tensor | None = None

    def take(self, index: Tensor) -> "Batch":
        """The rows ``index`` of every tensor.

        .. code-block:: python

            part = full.take(index)
        """
        return Batch(*(None if t is None else t[index] for t in (self.y, self.m, self.s, self.off, self.strength)))


def _smooth_sum(pred: Tensor, target: Tensor) -> Tensor:
    """Sum of SmoothL1 (beta 1) terms; an empty selection gives 0 with a zero gradient."""
    return F.smooth_l1_loss(pred, target, reduction="sum", beta=1.0)


def component_losses(out: Outputs, batch: Batch, pos_weight: float, active: Sequence[str]
                     ) -> dict[str, tuple[Tensor, int]]:
    """Each active loss and its denominator.

    - ``center``: V1 masked BCE with ``pos_weight``, summed over eligible pixels / their count (unchanged);
    - ``offset``: 0.5 [SmoothL1(row) + SmoothL1(col)] summed over S / |S| (px);
    - ``strength_pos``: SmoothL1 of the log1p strength over S / |S|;
    - ``strength_bg``: SmoothL1 of the predicted log1p strength (target 0) over B / |B|.

    An empty S or B gives a zero loss with a zero gradient (denominator recorded as 0).

    .. code-block:: python

        losses = component_losses(head(*inputs), batch, 25.79, LOSSES["H2"])
    """
    loss_sum, count = masked_bce_sum(out.center, batch.y, batch.m, pos_weight)
    result = {"center": (loss_sum / count, count)}
    if any(c != "center" for c in active):
        s = batch.s
        n_s = int(s.sum())
        if "offset" in active:
            o, t = out.offset, batch.off
            total = 0.5 * (_smooth_sum(o[:, 0:1][s], t[:, 0:1][s]) + _smooth_sum(o[:, 1:2][s], t[:, 1:2][s]))
            result["offset"] = (total / max(n_s, 1), n_s)
        if "strength_pos" in active:
            result["strength_pos"] = (_smooth_sum(out.strength[s], batch.strength[s]) / max(n_s, 1), n_s)
        if "strength_bg" in active:
            bg = batch.m & ~s
            n_b = int(bg.sum())
            pred = out.strength[bg]
            result["strength_bg"] = (_smooth_sum(pred, torch.zeros_like(pred)) / max(n_b, 1), n_b)
    return result


def total_loss(losses: Mapping[str, tuple[Tensor, int]], active: Sequence[str]) -> Tensor:
    """The registered total: the active components added in :data:`COMPONENTS` order, every coefficient 1.

    For a centre-only head this is the V1 loss itself (no extra operation), so H0 reproduces V1's fit bitwise.

    .. code-block:: python

        loss = total_loss(losses, LOSSES["H3"])
    """
    loss = losses["center"][0]
    for name in COMPONENTS[1:]:
        if name in active:
            loss = loss + losses[name][0]
    return loss


def _norm(grads: Sequence[Tensor]) -> Tensor:
    """V1's gradient norm: the norm of the per-tensor norms."""
    return torch.linalg.vector_norm(torch.stack([torch.linalg.vector_norm(g) for g in grads]))


class MultiFit:
    """One fit copied from a frozen start, with V1's AdamW at a constant learning rate and the head's losses.

    ``step`` follows V1's ``FreshFit.step`` operation for operation (zero_grad, forward, loss, finite check,
    backward, gradient norm, AdamW); a centre-only head therefore reproduces V1's update bitwise.

    .. code-block:: python

        fit = MultiFit(start("H2", 17), "H2", {"lr": 1e-3, "betas": [0.9, 0.999], "eps": 1e-8,
                                                "weight_decay": 0.0}, "cuda")
        record = fit.step((tokens,), batch, pos_weight)
    """

    def __init__(self, canonical: nn.Module, head_id: str, optimizer: Mapping[str, Any], device: torch.device | str
                 ) -> None:
        self.device = torch.device(device)
        self.head_id = head_id
        self.active = LOSSES[head_id]
        self.head = copy.deepcopy(canonical).to(self.device).requires_grad_(True).train()
        self.optimizer = torch.optim.AdamW(self.head.parameters(), lr=float(optimizer["lr"]),
                                           betas=tuple(float(b) for b in optimizer["betas"]),
                                           eps=float(optimizer["eps"]), weight_decay=float(optimizer["weight_decay"]))
        self.groups = parameter_groups(head_id, self.head)

    def step(self, inputs: Sequence[Tensor], batch: Batch, pos_weight: float) -> dict[str, Any]:
        """One update on one effective batch; returns the losses, denominators and gradient norms.

        Raises
        ------
        FloatingPointError
            On a non-finite loss or gradient (nothing is stepped).

        .. code-block:: python

            record = fit.step((x[index],), full.take(index), pos_weight)
        """
        if any(x.requires_grad for x in inputs):
            raise ValueError("Frozen inputs must not carry gradients")
        with head_scope(self.device.type):
            self.optimizer.zero_grad(set_to_none=True)
            out = self.head(*inputs)
            losses = component_losses(out, batch, pos_weight, self.active)
            loss = total_loss(losses, self.active)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{self.head_id}: non-finite loss")
            loss.backward()
            grads = [p.grad for p in self.head.parameters()]
            grad_norm = _norm(grads)
            if not torch.isfinite(grad_norm):
                self.optimizer.zero_grad(set_to_none=True)
                raise FloatingPointError(f"{self.head_id}: non-finite gradient")
            group_norms = {g: float(_norm([p.grad for _, p in ps])) for g, ps in self.groups.items()}
            self.optimizer.step()
        record: dict[str, Any] = {"loss": float(loss.detach()), "eligible_pixels": losses["center"][1],
                                  "grad_norm": float(grad_norm)}
        for name, (value, count) in losses.items():
            record[f"loss_{name}"] = float(value.detach())
            if name == "offset":
                record["S_pixels"] = count
            if name == "strength_bg":
                record["B_pixels"] = count
        record |= {f"grad_norm_{g}": v for g, v in group_norms.items()}
        return record


# ---------------------------------------------------------------------------------------------------------------------
# Training-only gradient audit
# ---------------------------------------------------------------------------------------------------------------------


def audit_gradients(head: nn.Module, head_id: str, inputs: Sequence[Tensor], batch: Batch, pos_weight: float,
                    components: Sequence[str], groups: Sequence[str] = ("body", "projection")
                    ) -> dict[str, Any]:
    """Gradients of each unweighted loss component with respect to named parameter groups, by ``autograd.grad``.

    Nothing is written to ``.grad``, the optimizer, buffers, the RNG or the batch order. Gradients are returned as
    float64 vectors per (group, component) and per parameter.

    .. code-block:: python

        a = audit_gradients(fit.head, "H3", inputs, batch, pos_weight, COMPONENTS)
        a["vectors"][("body", "offset")].norm()
    """
    named = {g: ps for g, ps in parameter_groups(head_id, head).items() if g in groups}
    params = [p for ps in named.values() for _, p in ps]
    with head_scope(next(head.parameters()).device.type):
        out = head(*inputs)
        losses = component_losses(out, batch, pos_weight, components)
        grads: dict[str, list[Tensor]] = {}
        for i, c in enumerate(components):
            g = torch.autograd.grad(losses[c][0], params, retain_graph=i < len(components) - 1, allow_unused=True)
            grads[c] = [torch.zeros_like(p) if gi is None else gi.detach() for gi, p in zip(g, params, strict=True)]
    vectors, per_parameter = {}, {}
    names = [n for ps in named.values() for n, _ in ps]
    for c, gs in grads.items():
        position = 0
        for g_name, ps in named.items():
            part = gs[position:position + len(ps)]
            position += len(ps)
            vectors[(g_name, c)] = torch.cat([t.reshape(-1) for t in part]).double()
        for n, t in zip(names, gs, strict=True):
            per_parameter[(n, c)] = t.reshape(-1).double()
    return {"losses": {c: float(v.detach()) for c, (v, _) in losses.items()},
            "counts": {c: n for c, (_, n) in losses.items()}, "vectors": vectors, "per_parameter": per_parameter}


def audit_rows(head_id: str, update: int, label: str, audit: Mapping[str, Any], coefficients: Mapping[str, float]
               ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Group rows (norms, weighted norms, ratios to the centre, pairwise dots and cosines) and parameter rows.

    A cosine with a zero norm is undefined (NaN).

    .. code-block:: python

        groups, params = audit_rows("H3", 0, "mean", audit, {"center": 1, "offset": 1, ...})
    """
    rows, prows = [], []
    vec = audit["vectors"]
    comps = list(audit["losses"])
    for group in sorted({g for g, _ in vec}):
        center = float(torch.linalg.vector_norm(vec[(group, "center")]))
        for c in comps:
            norm = float(torch.linalg.vector_norm(vec[(group, c)]))
            rows.append({"head": head_id, "update": update, "batch": label, "group": group, "component": c,
                         "other": "", "loss": audit["losses"][c], "count": audit["counts"][c], "norm": norm,
                         "weighted_norm": float(coefficients.get(c, 1.0)) * norm,
                         "ratio_to_center": norm / center if center > 0 else float("nan"),
                         "dot": float("nan"), "cosine": float("nan")})
        for i, a in enumerate(comps):
            for b in comps[i + 1:]:
                va, vb = vec[(group, a)], vec[(group, b)]
                na, nb = float(torch.linalg.vector_norm(va)), float(torch.linalg.vector_norm(vb))
                dot = float(va @ vb)
                rows.append({"head": head_id, "update": update, "batch": label, "group": group, "component": a,
                             "other": b, "loss": float("nan"), "count": -1, "norm": float("nan"),
                             "weighted_norm": float("nan"), "ratio_to_center": float("nan"), "dot": dot,
                             "cosine": dot / (na * nb) if na > 0 and nb > 0 else float("nan")})
    for (name, c), v in audit["per_parameter"].items():
        prows.append({"head": head_id, "update": update, "batch": label, "parameter": name, "component": c,
                      "norm": float(torch.linalg.vector_norm(v))})
    return rows, prows


def mean_audit(a: Mapping[str, Any], b: Mapping[str, Any]) -> dict[str, Any]:
    """The equal-weight mean of two audit batches (gradients, losses; counts summed).

    .. code-block:: python

        m = mean_audit(audit_a, audit_b)
    """
    return {"losses": {c: 0.5 * (a["losses"][c] + b["losses"][c]) for c in a["losses"]},
            "counts": {c: a["counts"][c] + b["counts"][c] for c in a["counts"]},
            "vectors": {k: 0.5 * (a["vectors"][k] + b["vectors"][k]) for k in a["vectors"]},
            "per_parameter": {k: 0.5 * (a["per_parameter"][k] + b["per_parameter"][k]) for k in a["per_parameter"]}}


def imbalance_flags(rows: Sequence[Mapping[str, Any]], milestones: Sequence[int], high: float, low: float,
                    inactive: float, from_update: int) -> list[dict[str, Any]]:
    """The registered flags of the two-batch-mean body audit of every audited multitask head.

    - ``nonfinite``: any nonfinite loss, norm or dot at a milestone (validity failure);
    - ``high``: ratio to the centre above ``high`` at every milestone from ``from_update`` on;
    - ``low``: ratio below ``low`` there, and the component's audit loss at the last milestone still at least
      ``inactive`` times its value at 0 (a near-inactive task).

    .. code-block:: python

        flags = imbalance_flags(rows, [0, 25, 125, 500, 1000, 1250], 10.0, 0.1, 0.9, 125)
    """
    out = []
    late = [u for u in milestones if u >= from_update]
    heads = sorted({r["head"] for r in rows})
    for h in heads:
        mine = [r for r in rows if r["head"] == h]
        # Component rows carry a loss and a norm, pair rows a dot; a cosine may be undefined (zero norm).
        values = [v for r in mine for v in ((r["loss"], r["norm"]) if r["other"] == "" else (r["dot"],))]
        nonfinite = not all(math.isfinite(v) for v in values)
        out.append({"head": h, "component": "", "flag": "nonfinite", "raised": nonfinite,
                    "detail": "nonfinite loss, norm or dot at a milestone" if nonfinite else "all finite"})
        body = [r for r in mine if r["batch"] == "mean" and r["group"] == "body" and r["other"] == ""]
        for c in sorted({r["component"] for r in body} - {"center"}):
            ratio = {r["update"]: r["ratio_to_center"] for r in body if r["component"] == c}
            loss = {r["update"]: r["loss"] for r in body if r["component"] == c}
            late_ratio = [ratio.get(u, float("nan")) for u in late]
            is_high = bool(late_ratio) and all(v > high for v in late_ratio)
            stuck = loss.get(milestones[-1], float("nan")) >= inactive * loss.get(milestones[0], float("nan"))
            is_low = bool(late_ratio) and all(v < low for v in late_ratio) and bool(stuck)
            text = ", ".join(f"{u}: {v:.3g}" for u, v in zip(late, late_ratio, strict=True))
            out.append({"head": h, "component": c, "flag": "high", "raised": is_high, "detail": text})
            out.append({"head": h, "component": c, "flag": "low", "raised": is_low,
                        "detail": f"{text}; loss {loss.get(milestones[0], float('nan')):.4g} -> "
                                  f"{loss.get(milestones[-1], float('nan')):.4g}"})
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Prediction and decoding
# ---------------------------------------------------------------------------------------------------------------------


@torch.no_grad()
def predict(head: nn.Module, inputs: Callable[[int, int], Sequence[Tensor]], n: int, batch: int, device: torch.device
            ) -> Iterator[tuple[int, np.ndarray, np.ndarray | None, np.ndarray | None]]:
    """Centre sigmoid maps ``[b, H, W]``, offsets ``[b, 2, H, W]`` and strength maps ``[b, H, W]`` (float32, CPU) of
    ``n`` frames in batches, in V1's head scope; ``inputs(begin, end)`` returns the head's inputs on ``device``.

    For H0 the centre map equals Stage 1A's ``heatmaps`` bitwise (same operations, batch layout and scope).

    .. code-block:: python

        for begin, center, offset, strength in predict(head, lambda a, b: (x[a:b].to(dev),), 525, 64, dev): ...
    """
    head.eval()
    with head_scope(device.type):
        for begin in range(0, n, batch):
            end = min(n, begin + batch)
            out = head(*inputs(begin, end))
            center = out.center.sigmoid()[:, 0].cpu().numpy()
            offset = out.offset.cpu().numpy() if out.offset is not None else None
            strength = out.strength[:, 0].cpu().numpy() if out.strength is not None else None
            yield begin, center, offset, strength


def decode(center: np.ndarray, mask: np.ndarray, offset: np.ndarray | None = None,
           strength: np.ndarray | None = None, s_train: float = float("nan")) -> dict[str, np.ndarray]:
    """V1's decoder on the centre map, then offsets and strength read at the integer anchors.

    Returns anchors (int16), centre scores (float32, priority order), refined float32 coordinates (anchor +
    offset; the anchor itself without an offset map) and predicted strength ``s_train expm1(map)`` (float32, NaN
    without a strength map). No clamping, no second NMS, no deduplication.

    .. code-block:: python

        d = decode(center, geometric_mask(2.0), offset, strength, s_train)
    """
    from dinoexplora_pilot.detection import candidates

    found = candidates(center, mask)
    r, c = found[:, 0].astype(np.int64), found[:, 1].astype(np.int64)
    out = {"anchor_row": r.astype(np.int16), "anchor_col": c.astype(np.int16),
           "score": found[:, 2].astype(np.float32)}
    if offset is not None:
        out["row"] = (r.astype(np.float32) + offset[0, r, c]).astype(np.float32)
        out["col"] = (c.astype(np.float32) + offset[1, r, c]).astype(np.float32)
    else:
        out["row"], out["col"] = r.astype(np.float32), c.astype(np.float32)
    out["strength"] = (np.float32(s_train) * np.expm1(strength[r, c])).astype(np.float32) if strength is not None \
        else np.full(len(r), np.nan, np.float32)
    return out


def decoded_found(d: Mapping[str, np.ndarray], refined: bool) -> np.ndarray:
    """``(row, col, score)`` float64 rows for the matchers: refined float32 or integer anchor coordinates.

    .. code-block:: python

        fm = scoring.match_frame(decoded_found(d, True), refs, cal, s)
    """
    rows = d["row"] if refined else d["anchor_row"]
    cols = d["col"] if refined else d["anchor_col"]
    return np.column_stack([np.asarray(rows, np.float64), np.asarray(cols, np.float64),
                            np.asarray(d["score"], np.float64)]).reshape(-1, 3)


def decode_audit(d: Mapping[str, np.ndarray], mask: np.ndarray, n_primary: int, radius: float = 3.0
                 ) -> dict[str, np.ndarray]:
    """Per primary candidate: part of an exact float32 duplicate pair, of a new close pair (refined distance below
    the NMS radius; decoded anchors are never that close), refined point out of bounds, or out of the mask at the
    rounded refined pixel (``np.rint``).

    .. code-block:: python

        flags = decode_audit(d, geometric_mask(2.0), n_primary)
    """
    from scipy.spatial import cKDTree

    rows = np.asarray(d["row"][:n_primary], np.float64)
    cols = np.asarray(d["col"][:n_primary], np.float64)
    n = len(rows)
    duplicate, close = np.zeros(n, bool), np.zeros(n, bool)
    pairs = {"duplicate_pairs": 0, "close_pairs": 0}
    if n > 1:
        pts = np.column_stack([rows, cols])
        found = np.array(sorted(cKDTree(pts).query_pairs(radius)), dtype=np.int64).reshape(-1, 2)
        if len(found):
            dist = np.hypot(*(pts[found[:, 0]] - pts[found[:, 1]]).T)
            same = dist == 0
            near = dist < radius
            duplicate[found[same].ravel()] = True
            close[found[near].ravel()] = True
            pairs = {"duplicate_pairs": int(same.sum()), "close_pairs": int(near.sum())}
    h, w = mask.shape
    oob = (rows < 0) | (rows > h - 1) | (cols < 0) | (cols > w - 1)
    rr = np.clip(np.rint(rows), 0, h - 1).astype(np.int64)
    cc = np.clip(np.rint(cols), 0, w - 1).astype(np.int64)
    out_mask = ~oob & ~mask[rr, cc]
    return {"duplicate": duplicate, "close": close, "out_of_bounds": oob, "out_of_mask": out_mask,
            **{k: np.array(v) for k, v in pairs.items()}}


def support_2d(mask: np.ndarray, shifts: Sequence[tuple[int, int]]) -> np.ndarray:
    """Pixels ``p`` eligible in the unshifted frame and at ``p + (dr, dc)`` for every shift (inside the frame).

    .. code-block:: python

        support = support_2d(geometric_mask(4.0), [(0, 8), (8, 0), (8, 8)])
    """
    from dinoexplora_pilot.v3.representation import unshift_array

    m = np.asarray(mask, dtype=bool)
    out = m.copy()
    for dr, dc in shifts:
        out &= unshift_array(unshift_array(m, int(dr), 0, False), int(dc), 1, False)
    return out


def unshift_2d(a: np.ndarray, dr: int, dc: int) -> np.ndarray:
    """A map of the input shifted by ``(dr, dc)`` moved back to the unshifted frame (vacated band 0).

    .. code-block:: python

        back = unshift_2d(shifted_map, 8, 8)
    """
    from dinoexplora_pilot.v3.representation import unshift_array

    return unshift_array(unshift_array(a, int(dr), a.ndim - 2, 0), int(dc), a.ndim - 1, 0)
