"""V3 Stage 3C models and features (V3.5 amendment, design freeze ``reports/v3/stage_03c/freeze_r2``).

- :class:`HybridHead`: IMG's full-resolution body (7 dilated 3 x 3 convolutions of width 32, dilations
  1, 1, 2, 4, 8, 16, 1, then a 1 x 1 output of centre, two offsets and strength) plus a residual token injection:
  frozen tokens ``z [B, 384, 16, 16]`` -> zero-initialized 1 x 1 projection P (384 -> 32) -> the fixed bilinear x16
  upsampling of Stage 3A (``align_corners=False``: token (i, j) lands at pixel (16 i + 7.5, 16 j + 7.5)) -> added
  after conv 3 + GELU (receptive field 9 px), before the wide-context layers. P = 0 at the start, so the hybrid
  computes IMG's function of the same head seed.
- The frozen keyed random patch embedding ``Conv2d(3, 384, 16, stride=16)`` of HYB-rp and 3C-M, followed by a
  non-affine per-token LayerNorm.
- DINO's pre-transformer patch embedding, normalized either with the encoder's final LayerNorm (the
  ``get_intermediate_layers(norm=True)`` convention of every Stage 3 token) or non-affinely (matched to the random
  embedding).
- Read-only branch telemetry, the registered D reading and analytic inference costs.

========  ==============================================================================  =====================
Model     Trainable                                                                       Frozen
========  ==============================================================================  =====================
IMG       56,516                                                                          none
HYB       68,836 (IMG + P: 384 x 32 + 32 = 12,320)                                        the feature source
RP        none                                                                            295,296 (3 x 16 x 16
                                                                                          x 384 + 384)
========  ==============================================================================  =====================

.. code-block:: python

    head = hybrid_start(17)                       # body and output = IMG's keyed start, P = 0
    out = head(images, tokens)                    # ro.Outputs (centre logit, offsets, strength)
"""

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

from dinoexplora_pilot.probe import CHANNELS, PATCH, feature_scope, head_scope, tensor_sha256
from dinoexplora_pilot.v3 import readout as ro

VERSION = "v3-hybrid-1"
# body[:INJECT_AFTER] = conv d1, GELU, conv d1, GELU, conv d2, GELU: the injection point (receptive field 9 px).
INJECT_AFTER = 6
LN_EPS = 1e-5                     # the non-affine per-token LayerNorm (equal to DINOv3 ViT-S/16's final norm eps)
RATIO_EPS = 1e-12                 # telemetry: a feature RMS at or below this leaves the ratio undefined (NaN)
RP_PREFIX = "v3-stage03c-random-patch-v1:"
RP_KEY = {"feature": "random_patch_embedding", "in_channels": 3, "out_channels": CHANNELS, "kernel": PATCH,
          "stride": PATCH, "init": "torch.nn.Conv2d default (kaiming_uniform a=sqrt(5); bias U(+-1/sqrt(768)))"}
RP_SEED = 0
PARAMETERS = {"IMG": 56_516, "HYB": 68_836, "projection": CHANNELS * ro.WIDTH + ro.WIDTH,
              "RP_frozen": 3 * PATCH * PATCH * CHANNELS + CHANNELS}


# ---------------------------------------------------------------------------------------------------------------------
# The hybrid
# ---------------------------------------------------------------------------------------------------------------------


class HybridHead(nn.Module):
    """IMG's body and output plus the zero-initialized residual token injection.

    The upsampling matrix is a non-persistent buffer, so the state digest covers ``body.*``, ``out.*`` and
    ``projection.*`` only.

    .. code-block:: python

        out = HybridHead()(images, tokens)          # images [B, 3, 256, 256], tokens [B, 384, 16, 16]
    """

    def __init__(self) -> None:
        super().__init__()
        self.body = ro.fcn_body(3)
        self.out = nn.Conv2d(ro.WIDTH, ro.OUTPUTS, 1)
        self.projection = nn.Conv2d(CHANNELS, ro.WIDTH, 1)
        self.upsample = ro.Upsample16()

    def features(self, images: Tensor) -> Tensor:
        """The CNN feature after conv 3 + GELU, immediately before the addition ``[B, 32, 256, 256]``."""
        return self.body[:INJECT_AFTER](images)

    def injection(self, tokens: Tensor) -> Tensor:
        """``U16(P(z))`` ``[B, 32, 256, 256]``."""
        return self.upsample(self.projection(tokens))

    def forward(self, images: Tensor, tokens: Tensor, zero_injection: bool = False) -> ro.Outputs:
        """Outputs of model inputs and frozen tokens; ``zero_injection`` sets the injection tensor exactly to zero
        after projection and upsampling (the inference-only ablation: bias removed too, trained body kept)."""
        h = self.features(images)
        inj = self.injection(tokens)
        if zero_injection:
            inj = torch.zeros_like(inj)
        return ro.split_outputs(self.out(self.body[INJECT_AFTER:](h + inj)))


def hybrid_start(probe_seed: int) -> HybridHead:
    """The frozen canonical start (CPU, eval): body and output copied from ``readout.start("IMG", probe_seed)``,
    P's weight and bias exactly zero. The global RNG is untouched.

    .. code-block:: python

        img_digest(hybrid_start(17)) == tensor_sha256(ro.start("IMG", 17))   # True
    """
    img = ro.start("IMG", probe_seed)
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        head = HybridHead()
    head.body.load_state_dict(img.body.state_dict())
    head.out.load_state_dict(img.out.state_dict())
    with torch.no_grad():
        head.projection.weight.zero_()
        head.projection.bias.zero_()
    return head.eval().requires_grad_(False)


def img_view(head: nn.Module) -> nn.Module:
    """An IMG head (CPU copy) holding the hybrid's body and output; its digest is comparable with IMG's.

    .. code-block:: python

        tensor_sha256(img_view(fit.head))
    """
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        img = ro.ImageHead()
    img.body.load_state_dict({k: v.detach().cpu() for k, v in head.body.state_dict().items()})
    img.out.load_state_dict({k: v.detach().cpu() for k, v in head.out.state_dict().items()})
    return img.eval().requires_grad_(False)


def img_digest(head: nn.Module) -> str:
    """The state digest of the hybrid's IMG part (``body.*`` and ``out.*``).

    .. code-block:: python

        img_digest(hybrid_start(19)) == tensor_sha256(ro.start("IMG", 19))   # True
    """
    return tensor_sha256(img_view(head))


def projection_norms(head: nn.Module) -> dict[str, float]:
    """L2 norms of P's weight and bias (read only).

    .. code-block:: python

        projection_norms(fit.head)["projection_weight_l2"]
    """
    with torch.no_grad():
        return {"projection_weight_l2": float(torch.linalg.vector_norm(head.projection.weight.double())),
                "projection_bias_l2": float(torch.linalg.vector_norm(head.projection.bias.double()))}


# ---------------------------------------------------------------------------------------------------------------------
# Frozen features
# ---------------------------------------------------------------------------------------------------------------------


def rp_seed(key: Mapping[str, Any] = RP_KEY, seed: int = RP_SEED) -> int:
    """The torch seed of the random patch embedding: first 8 bytes of SHA-256 of the key (shifted to int63).

    .. code-block:: python

        torch.manual_seed(rp_seed())
    """
    text = RP_PREFIX + json.dumps([dict(key), int(seed)], sort_keys=True)
    return int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little") >> 1


def random_patch_embedding(seed: int = RP_SEED) -> nn.Conv2d:
    """The frozen keyed random ``Conv2d(3, 384, 16, stride=16)`` (CPU, eval, no gradients; global RNG untouched).

    .. code-block:: python

        rp = random_patch_embedding()
        tensor_sha256(rp)                           # pinned in configs/pilot_v3.yaml stage03c.random_patch
    """
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.manual_seed(rp_seed(RP_KEY, seed))
        conv = nn.Conv2d(3, CHANNELS, PATCH, stride=PATCH)
    return conv.eval().requires_grad_(False)


def token_layer_norm(x: Tensor, eps: float = LN_EPS) -> Tensor:
    """Non-affine LayerNorm of every token over its 384 channels (``[B, C, H, W]`` in and out; biased variance).

    .. code-block:: python

        z = token_layer_norm(rp(images))            # per token: mean 0, variance ~1
    """
    return F.layer_norm(x.permute(0, 2, 3, 1), (x.shape[1],), eps=eps).permute(0, 3, 1, 2).contiguous()


@torch.no_grad()
def random_features(rp: nn.Module, images: Tensor, batch: int, device: torch.device) -> Tensor:
    """HYB-rp / M-rp features of ``images`` in order: ``token_layer_norm(rp(x))`` ``[N, 384, 16, 16]`` on ``device``,
    IEEE FP32 with deterministic cuDNN (the head scope).

    .. code-block:: python

        z = random_features(rp.to(dev), images, 64, dev)
    """
    rp = rp.to(device)
    out = torch.empty((len(images), CHANNELS, images.shape[-2] // PATCH, images.shape[-1] // PATCH),
                      dtype=torch.float32, device=device)
    with head_scope(device.type):
        for start in range(0, len(images), batch):
            x = images[start:start + batch].to(device)
            out[start:start + len(x)] = token_layer_norm(rp(x))
    return out


@torch.no_grad()
def patch_embedding(encoder: nn.Module, images: Tensor, batch: int, device: torch.device, precision: str,
                    affine: bool) -> Tensor:
    """DINO's pre-transformer patch tokens ``[N, 384, 16, 16]``: ``encoder.patch_embed`` (before the class and
    storage tokens are concatenated and before any block), then the encoder's final LayerNorm ``encoder.norm``
    (``affine``: the ``norm=True`` convention of the Stage 3 block tokens) or a non-affine per-token LayerNorm with
    the same eps (matched to the random embedding). Extraction scope and precision as V2's block tokens.

    .. code-block:: python

        pe = patch_embedding(encoder, images, 64, dev, "tf32", affine=True)
    """
    if any(p.requires_grad for p in encoder.parameters()) or encoder.training:
        raise ValueError("patch embedding requires a frozen encoder in eval mode")
    out = torch.empty((len(images), CHANNELS, images.shape[-2] // PATCH, images.shape[-1] // PATCH),
                      dtype=torch.float32, device=device)
    eps = float(encoder.norm.eps)
    for start in range(0, len(images), batch):
        x = images[start:start + batch].to(device)
        with feature_scope(device.type, precision):
            t = encoder.patch_embed(x)                                     # [B, H, W, C]
            t = encoder.norm(t) if affine else F.layer_norm(t, (t.shape[-1],), eps=eps)
            out[start:start + len(x)] = t.permute(0, 3, 1, 2)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Branch telemetry (read only: no gradient, no optimizer, RNG or order access)
# ---------------------------------------------------------------------------------------------------------------------


@torch.no_grad()
def branch_rms(head: HybridHead, images: Tensor, tokens: Tensor) -> tuple[np.ndarray, np.ndarray]:
    """Per example: RMS of ``U16(P(z))`` (numerator) and of the CNN feature immediately before the addition
    (denominator), over all 32 x 256 x 256 values, in the head scope (float64 results).

    .. code-block:: python

        num, den = branch_rms(fit.head, images[ix], tokens[ix])
    """
    with head_scope(images.device.type):
        h = head.features(images)
        inj = head.injection(tokens)
        num = inj.double().pow(2).mean(dim=(1, 2, 3)).sqrt()
        den = h.double().pow(2).mean(dim=(1, 2, 3)).sqrt()
    return num.cpu().numpy(), den.cpu().numpy()


def rms_ratio(num: np.ndarray, den: np.ndarray, eps: float = RATIO_EPS) -> np.ndarray:
    """``num / den`` where ``den > eps``; NaN (undefined) otherwise.

    .. code-block:: python

        rms_ratio(np.array([1.0, 1.0]), np.array([2.0, 0.0]))   # [0.5, nan]
    """
    num, den = np.asarray(num, np.float64), np.asarray(den, np.float64)
    out = np.full(num.shape, np.nan)
    ok = den > eps
    out[ok] = num[ok] / den[ok]
    return out


def ratio_summary(ratio: np.ndarray) -> dict[str, float]:
    """Spread of per-example ratios: defined count, median, quartiles, minimum, maximum and mean.

    .. code-block:: python

        ratio_summary(np.array([0.1, 0.2, np.nan]))["undefined"]   # 1
    """
    r = np.asarray(ratio, np.float64)
    ok = r[np.isfinite(r)]
    stats = {"examples": int(r.size), "undefined": int(r.size - ok.size)}
    if not ok.size:
        return stats | {k: math.nan for k in ("median", "q25", "q75", "min", "max", "mean")}
    return stats | {"median": float(np.median(ok)), "q25": float(np.quantile(ok, 0.25)),
                    "q75": float(np.quantile(ok, 0.75)), "min": float(ok.min()), "max": float(ok.max()),
                    "mean": float(ok.mean())}


# ---------------------------------------------------------------------------------------------------------------------
# The registered D reading (freeze r2 Section 6)
# ---------------------------------------------------------------------------------------------------------------------


def d_reading(c: Mapping[str, Mapping[str, Any]], rules: Mapping[str, float]) -> dict[str, Any]:
    """DINO incremental value from the composite paired contrasts at the primary budget.

    ``c`` holds rows (``estimate``, ``low_95``, ``high_95``, ``seeds``) keyed ``delta_IMG`` (HYB-orig - IMG),
    ``delta_rp`` (HYB-orig - HYB-rp), ``delta_wf`` (HYB-orig - HYB-wf), ``ap`` and ``weakest`` (HYB-orig - IMG).

    - ``DINO_ADDS_VALUE``: Delta_IMG estimate >= the planning delta, both head-seed differences > 0 and its lower
      bound > 0; the lower bounds of Delta_rp and Delta_wf > 0; AP (> ``ap_guard``) and weakest-quarter recall
      (> ``weakest_guard``) lower bounds against IMG.
    - ``NO_MEANINGFUL_GAIN``: Delta_IMG upper bound < the planning delta.
    - ``INCONCLUSIVE`` otherwise. When the Delta_IMG criteria hold, a label names the failed control:
      ``CAPACITY_NOT_RULED_OUT`` (Delta_rp interval includes 0), ``RANDOM_PATCH_CONTROL_HIGHER`` (upper bound < 0),
      then ``FRAME_SPECIFIC_VALUE_NOT_ESTABLISHED`` / ``WRONG_FRAME_CONTROL_HIGHER`` for Delta_wf, and
      ``GUARD_NOT_MET:<guards>``. An interval containing zero never means equivalence. NaN bounds never meet a
      criterion.

    .. code-block:: python

        d_reading(rows, cfg["stage03c"]["decision"])["reading"]
    """
    delta = float(rules["planning_delta"])
    img, rp, wf = c["delta_IMG"], c["delta_rp"], c["delta_wf"]
    guards = {"ap": bool(c["ap"]["low_95"] > float(rules["ap_guard"])),
              "weakest": bool(c["weakest"]["low_95"] > float(rules["weakest_guard"]))}
    seeds_positive = bool(len(img["seeds"]) == 2 and all(s > 0 for s in img["seeds"]))
    img_meets = bool(img["estimate"] >= delta and seeds_positive and img["low_95"] > 0)
    rp_ok, wf_ok = bool(rp["low_95"] > 0), bool(wf["low_95"] > 0)
    labels: list[str] = []
    if img_meets and rp_ok and wf_ok and all(guards.values()):
        reading = "DINO_ADDS_VALUE"
        reason = "Delta_IMG meets the planning delta with positive seeds; both controls and both guards hold"
    elif img["high_95"] < delta:
        reading, reason = "NO_MEANINGFUL_GAIN", "the Delta_IMG upper bound lies below the planning delta"
    else:
        reading = "INCONCLUSIVE"
        missing = []
        if not img_meets:
            missing.append("Delta_IMG criteria (estimate >= delta, both seeds > 0, lower bound > 0) not all met")
        if img_meets:
            if not rp_ok:
                # Directional only when the whole interval lies below zero (freeze r2: upper bound < 0).
                labels.append("RANDOM_PATCH_CONTROL_HIGHER" if rp["high_95"] < 0 else "CAPACITY_NOT_RULED_OUT")
            elif not wf_ok:
                labels.append("WRONG_FRAME_CONTROL_HIGHER" if wf["high_95"] < 0
                              else "FRAME_SPECIFIC_VALUE_NOT_ESTABLISHED")
            if not all(guards.values()):
                labels.append("GUARD_NOT_MET:" + ",".join(k for k, ok in guards.items() if not ok))
        missing += [f"Delta_rp lower bound {rp['low_95']:+.4f} <= 0"] if not rp_ok else []
        missing += [f"Delta_wf lower bound {wf['low_95']:+.4f} <= 0"] if not wf_ok else []
        missing += [f"{k} guard" for k, ok in guards.items() if not ok]
        reason = "; ".join(missing)
    return {"reading": reading, "labels": labels, "reason": reason, "delta_IMG_meets": img_meets,
            "seeds_positive": seeds_positive, "delta_rp_low_above_0": rp_ok, "delta_wf_low_above_0": wf_ok,
            "guards": guards, "planning_delta_note": "the planning delta is a point-effect threshold; meeting it "
                                                     "does not show that the true gain exceeds +0.010"}


def recovery_beyond_img(margin: Mapping[str, Any], irap: Mapping[str, Any]) -> bool:
    """4 mrad recovery beyond IMG: the clean content-margin difference and the clean IR-AP difference
    (HYB-orig - IMG, head-seed paired) both have lower bounds above zero.

    .. code-block:: python

        recovery_beyond_img({"low_95": 0.01}, {"low_95": 0.002})   # True
    """
    return bool(margin["low_95"] > 0 and irap["low_95"] > 0)


# ---------------------------------------------------------------------------------------------------------------------
# Analytic inference cost (multiply-accumulates per 256 x 256 frame)
# ---------------------------------------------------------------------------------------------------------------------


def img_gmac(pixels: int = 256 * 256) -> float:
    """IMG: 3 x 3 convolutions 3 -> 32 and six 32 -> 32, then 32 -> 4 (per pixel x pixels).

    .. code-block:: python

        round(img_gmac(), 2)   # 3.69
    """
    per_pixel = 3 * ro.WIDTH * 9 + (len(ro.DILATIONS) - 1) * ro.WIDTH * ro.WIDTH * 9 + ro.WIDTH * ro.OUTPUTS
    return per_pixel * pixels / 1e9


def branch_gmac(grid: int = 16, scale: int = PATCH) -> float:
    """The token branch: P on 256 tokens and the two upsampling matrix products.

    .. code-block:: python

        round(branch_gmac(), 3)   # 0.039
    """
    n = grid * scale
    p = CHANNELS * ro.WIDTH * grid * grid
    u = ro.WIDTH * (n * grid * grid + n * n * grid)
    return (p + u) / 1e9


def vit_gmac(blocks: int, tokens: int = 261, dim: int = CHANNELS, ffn: int = 4, patch_tokens: int = 256) -> float:
    """DINOv3 ViT-S/16 up to ``blocks`` blocks: patch embedding, then per block QKV, attention scores and values,
    output projection and the MLP (LayerNorms and RoPE ignored).

    .. code-block:: python

        round(vit_gmac(3), 2), round(vit_gmac(12), 2)   # 1.62 (to block 2), 6.23 (all 12)
    """
    embed = 3 * PATCH * PATCH * dim * patch_tokens
    per_block = tokens * dim * 3 * dim + 2 * tokens * tokens * dim + tokens * dim * dim + 2 * tokens * dim * ffn * dim
    return (embed + blocks * per_block) / 1e9


# ---------------------------------------------------------------------------------------------------------------------
# Archived SSL encoder similarity (pure helpers)
# ---------------------------------------------------------------------------------------------------------------------


def layer_of(name: str) -> str:
    """The layer group of a ViT state tensor: ``block_03``, ``patch_embed``, ``norm`` or the top-level name.

    .. code-block:: python

        layer_of("blocks.3.attn.qkv.weight")   # 'block_03'
    """
    parts = name.split(".")
    if parts[0] == "blocks" and len(parts) > 1 and parts[1].isdigit():
        return f"block_{int(parts[1]):02d}"
    return parts[0]


LORA_FACTORS = ("lora_A_q", "lora_B_q", "lora_A_v", "lora_B_v")


def effective_state(state: Mapping[str, Tensor], scaling: float) -> dict[str, Tensor]:
    """The state an encoder computes with, aligned with the plain pretrained backbone: every fused
    ``attn.qkv.weight`` in float64 (so all encoders share its dtype), with an ExPLoRA adapter's Q and V updates folded
    in as ``W + s [B_q A_q; 0; B_v A_v]`` (what ``lora.LoRAQKV`` computes) and its four factors dropped. The factors
    are never compared on their own: the original has none, and A is drawn per SSL seed.

    .. code-block:: python

        sd = effective_state(encoder.state_dict(), 1 / 32)   # the keys of the plain backbone
    """
    out = dict(state)
    for key in [k for k in state if k.endswith(".attn.qkv.weight")]:
        prefix = key.removesuffix("weight")
        w = state[key].double()
        if prefix + "lora_A_q" in state:
            a_q, b_q, a_v, b_v = (out.pop(prefix + n).double() for n in LORA_FACTORS)
            # Rows [q | k | v]: the K rows are never adapted.
            w = w + scaling * torch.cat((b_q @ a_q, torch.zeros_like(w[: len(b_q)]), b_v @ a_v))
        out[key] = w
    return out


def tensor_distances(a: Mapping[str, Tensor], b: Mapping[str, Tensor], o: Mapping[str, Tensor]
                     ) -> list[dict[str, Any]]:
    """Per state tensor of two encoders ``a`` and ``b`` and the original ``o``: identity, shapes, float64 L2 norms of
    A - B, A, B, O, A - O and B - O; ``adapted`` marks a floating tensor that differs from the original in A or B.
    Non-floating tensors get ``floating`` False and identities only.

    Raises
    ------
    ValueError
        If the state keys, shapes or dtypes differ (the encoders are not aligned).

    .. code-block:: python

        rows = tensor_distances(sd_s0, sd_s1, sd_original)
    """
    if set(a) != set(b) or set(a) != set(o):
        raise ValueError("state keys differ: the encoders are not the same architecture")
    rows = []
    for name in sorted(a):
        ta, tb, to = a[name], b[name], o[name]
        if ta.shape != tb.shape or ta.shape != to.shape or ta.dtype != tb.dtype or ta.dtype != to.dtype:
            raise ValueError(f"{name}: shape or dtype differs")
        row: dict[str, Any] = {"tensor": name, "layer": layer_of(name), "shape": "x".join(map(str, ta.shape)) or "()",
                               "dtype": str(ta.dtype).removeprefix("torch."), "numel": int(ta.numel()),
                               "floating": bool(ta.is_floating_point()), "a_equals_b": bool(torch.equal(ta, tb)),
                               "a_equals_original": bool(torch.equal(ta, to)),
                               "b_equals_original": bool(torch.equal(tb, to))}
        if ta.is_floating_point():
            x, y, z = ta.double(), tb.double(), to.double()

            def n(v: Tensor) -> float:
                return float(torch.linalg.vector_norm(v))

            row |= {"l2_a_minus_b": n(x - y), "l2_a": n(x), "l2_b": n(y), "l2_original": n(z),
                    "l2_a_minus_original": n(x - z), "l2_b_minus_original": n(y - z),
                    "adapted": not (row["a_equals_original"] and row["b_equals_original"])}
        rows.append(row)
    return rows


def relative(num: float, den: float) -> float:
    """``num / den``; NaN when the denominator is 0 (explicit convention for distances of identical tensors).

    .. code-block:: python

        relative(0.0, 0.0)   # nan
    """
    return float(num / den) if den > 0 else math.nan


def distance_summary(rows: Sequence[Mapping[str, Any]], adapted_only: bool) -> dict[str, Any]:
    """Pooled distances over floating tensors (all, or adapted only): ``||A - B||`` relative to ``||O||`` and to the
    mean adaptation displacement ``(||A - O|| + ||B - O||) / 2`` (root-sum-square pooling).

    .. code-block:: python

        distance_summary(rows, adapted_only=True)["relative_to_adaptation"]
    """
    sel = [r for r in rows if r["floating"] and (r["adapted"] or not adapted_only)]

    def rss(k: str) -> float:
        return math.sqrt(sum(float(r[k]) ** 2 for r in sel))

    ab, oo = rss("l2_a_minus_b"), rss("l2_original")
    adapt = 0.5 * (rss("l2_a_minus_original") + rss("l2_b_minus_original"))
    return {"tensors": len(sel), "parameters": int(sum(r["numel"] for r in sel)), "l2_a_minus_b": ab,
            "l2_original": oo, "mean_adaptation_l2": adapt, "relative_to_original": relative(ab, oo),
            "relative_to_adaptation": relative(ab, adapt), "a_equals_b_tensors": int(sum(r["a_equals_b"] for r in sel))}


def token_similarity(ta: Tensor, tb: Tensor) -> dict[str, float]:
    """Per-token agreement of two token sets ``[N, 384, H, W]`` (same frames, layer and preprocessing): cosine and
    the normalized difference ``||a - b|| / sqrt((||a||^2 + ||b||^2) / 2)``, summarized over N x H x W tokens.

    .. code-block:: python

        token_similarity(t_s0, t_s1)["cosine_median"]
    """
    a = ta.double().permute(0, 2, 3, 1).reshape(-1, ta.shape[1])
    b = tb.double().permute(0, 2, 3, 1).reshape(-1, tb.shape[1])
    na, nb = torch.linalg.vector_norm(a, dim=1), torch.linalg.vector_norm(b, dim=1)
    cos = (a * b).sum(dim=1) / (na * nb).clamp_min(1e-30)
    diff = torch.linalg.vector_norm(a - b, dim=1) / torch.sqrt(0.5 * (na ** 2 + nb ** 2)).clamp_min(1e-30)
    out = {"tokens": int(a.shape[0]), "bitwise_equal": bool(torch.equal(ta, tb))}
    for name, v in (("cosine", cos), ("normalized_difference", diff)):
        q = torch.quantile(v, torch.tensor([0.05, 0.5, 0.95], dtype=torch.float64)).tolist()
        out |= {f"{name}_mean": float(v.mean()), f"{name}_p05": q[0], f"{name}_median": q[1], f"{name}_p95": q[2],
                f"{name}_min": float(v.min()), f"{name}_max": float(v.max())}
    return out
