"""V2 Stage 4 spatial QA on V1's fixed training-QA quartets (21 specimens × 3 depths × 4 slots, 252 frames).

At one milestone, for an encoder (the EMA teacher backbone) and its heads:

- **Layer-wise patch drift:** per frame and block, ``|Z_enc - Z_orig|_F / |Z_orig|_F`` of the normalized patch tokens
  (Stage 2's ``get_intermediate_layers(norm=True)``), with the floor of an identically repeated original encoder.
- **Retrieval** on final normalized patch tokens (V1's ``qa_tokens``):
  - *aligned:* V1's ``qa_similarity``: slot 0 against slots 1-3 of the same quartet, same-index top-1 and cosine;
  - *between-material:* V1's different-specimen pair (same α and depth): same-index top-1 here is position, not
    content;
  - *shuffled:* each slot-0 frame against itself with its 16 × 16 pixel blocks permuted by a fixed keyed permutation;
  - *shifted:* each slot-0 frame against itself rolled along the columns by whole patches.

  For the shuffled and shifted frames the nearest token of each original patch is scored as content-following (it is
  where that patch's pixels went) or position-following (the same index).
- **Per-location variance** of final tokens across frames, and the share of variance explained by location.
- **Heads:** teacher entropy, marginal perplexity and prototypes used of the softmax at the teacher temperature, for
  the CLS head on CLS tokens and the patch head on every patch token; effective rank of CLS and patch features and of
  each head's normalized bottleneck.

.. code-block:: python

    tables = spatial_qa(teacher.backbone, original, {"dino": teacher.dino_head, "patch": None}, qa, device, "tf32",
                        0.04, {"arm": "global", "update": 0})
"""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn

from dinoexplora_pilot.pilot import QA, qa_similarity, qa_tokens
from dinoexplora_pilot.probe import feature_precision, feature_scope
from dinoexplora_pilot.v2.features import layer_tokens
from dinoexplora_pilot.v2.patch import GRID, N_PATCHES, PATCH, key_rng

QA_SHUFFLE_KEY = "qa-block-shuffle"


def block_permutation(seed: int = 0) -> np.ndarray:
    """The fixed keyed permutation of the 256 patch blocks: block ``j`` moves to position ``perm[j]``.

    .. code-block:: python

        perm = block_permutation()
    """
    return key_rng(QA_SHUFFLE_KEY, seed).permutation(N_PATCHES)


def shuffle_blocks(x: Tensor, perm: np.ndarray) -> Tensor:
    """Move each 16 × 16 pixel block ``j`` of ``(N, 3, 256, 256)`` frames to block position ``perm[j]``.

    .. code-block:: python

        shuffled = shuffle_blocks(x, block_permutation())
    """
    n, c = x.shape[:2]
    blocks = x.reshape(n, c, GRID[0], PATCH, GRID[1], PATCH).permute(0, 1, 2, 4, 3, 5).reshape(n, c, N_PATCHES, PATCH,
                                                                                                PATCH)
    out = torch.empty_like(blocks)
    out[:, :, torch.as_tensor(perm)] = blocks
    return out.reshape(n, c, GRID[0], GRID[1], PATCH, PATCH).permute(0, 1, 2, 4, 3, 5).reshape(x.shape)


def shift_index(columns: int) -> np.ndarray:
    """Where each patch's content lands after rolling the frame by ``columns`` whole patches along the columns.

    .. code-block:: python

        shift_index(1)[:3]   # [1, 2, 3]
    """
    rows, cols = np.indices(GRID)
    return (rows * GRID[1] + (cols + columns) % GRID[1]).ravel()


@torch.no_grad()
def effective_rank(z: Tensor) -> float:
    """Roy-Vetterli effective rank ``exp(H(σ / Σσ))`` of the centred rows of ``z`` (float64 covariance).

    .. code-block:: python

        effective_rank(cls)   # between 1 and 384
    """
    z = z.double()
    mean = z.mean(dim=0, keepdim=True)
    cov = (z - mean).T @ (z - mean) / max(len(z) - 1, 1)
    sigma = torch.linalg.eigvalsh(cov).clamp_min(0).sqrt()
    p = sigma / sigma.sum()
    return float(torch.exp(-(p[p > 0] * p[p > 0].log()).sum()))


@torch.no_grad()
def head_state(head: nn.Module, tokens: Tensor, teacher_temp: float, device: torch.device, chunk: int = 8192
               ) -> dict[str, float]:
    """Softmax entropy, marginal perplexity, prototypes used and bottleneck effective rank of a head on tokens (FP32).

    .. code-block:: python

        head_state(model.teacher["patch_head"], patches.flatten(0, 1), 0.07, device)
    """
    entropy, marginal, used, bottleneck = 0.0, None, set(), []
    head = head.eval()
    with feature_scope(device.type, "fp32"):
        for start in range(0, len(tokens), chunk):
            t = tokens[start:start + chunk].to(device).float()
            probs = torch.softmax(head(t).float() / teacher_temp, dim=-1)
            entropy += float(torch.special.entr(probs).sum())
            marginal = probs.sum(dim=0) if marginal is None else marginal + probs.sum(dim=0)
            used |= set(torch.unique(probs.argmax(dim=-1)).cpu().tolist())
            bottleneck.append(head(t, no_last_layer=True).float().cpu())
    marginal = marginal / len(tokens)
    return {"entropy": entropy / len(tokens), "marginal_perplexity": float(torch.special.entr(marginal).sum().exp()),
            "prototypes_used": float(len(used)), "prototypes": float(marginal.numel()),
            "bottleneck_rank": effective_rank(torch.cat(bottleneck))}


@torch.no_grad()
def layer_drift(encoder: nn.Module, original: nn.Module, x: Tensor, layers: Sequence[int], device: torch.device,
                precision: str, batch: int) -> pd.DataFrame:
    """Per frame and block: the encoder's relative patch-token change from the original and the repeat floor.

    .. code-block:: python

        drift = layer_drift(ema, original, qa.batch.x.flatten(0, 1), range(12), device, "tf32", 64)
    """
    rows = []
    precision = feature_precision(device.type, precision)
    for start in range(0, len(x), batch):
        xb = x[start:start + batch].to(device)
        with feature_scope(device.type, precision):
            reference = layer_tokens(original, xb, list(layers))
            repeat = layer_tokens(original, xb, list(layers))
            moved = layer_tokens(encoder, xb, list(layers))
        for block, z0, zr, z1 in zip(layers, reference, repeat, moved, strict=True):
            norm = torch.linalg.vector_norm(z0.flatten(1), dim=1)
            change = torch.linalg.vector_norm((z1 - z0).flatten(1), dim=1) / norm
            floor = torch.linalg.vector_norm((zr - z0).flatten(1), dim=1) / norm
            for i in range(len(xb)):
                rows.append({"frame": start + i, "layer": int(block), "change_rel": float(change[i]),
                             "floor_rel": float(floor[i])})
    return pd.DataFrame(rows)


def _retrieval(a: Tensor, b: Tensor, content: np.ndarray) -> tuple[float, float]:
    """Mean over frames of the share of patches whose nearest token in ``b`` is at ``content[j]`` and at ``j``."""
    a_n, b_n = torch.nn.functional.normalize(a, dim=-1), torch.nn.functional.normalize(b, dim=-1)
    nearest = torch.einsum("npd,nqd->npq", a_n, b_n).argmax(dim=-1)   # (frames, 256)
    index = torch.arange(N_PATCHES)
    return (float((nearest == torch.as_tensor(content)).float().mean()), float((nearest == index).float().mean()))


@torch.no_grad()
def spatial_qa(encoder: nn.Module, original: nn.Module, heads: Mapping[str, nn.Module | None], qa: QA,
               device: torch.device, precision: str, teacher_temp: float, label: Mapping[str, Any],
               layers: Sequence[int] = tuple(range(12)), shifts: Sequence[int] = (1, 3), shuffle_seed: int = 0,
               batch: int = 64) -> dict[str, pd.DataFrame]:
    """Every spatial QA measurement of one encoder at one milestone (module docstring).

    Parameters
    ----------
    encoder, original : nn.Module
        The frozen encoder under test (EMA backbone) and the frozen pretrained encoder.
    heads : Mapping[str, nn.Module | None]
        ``dino`` (CLS head) and ``patch`` (None for the global control).
    qa : QA
        V1's realized training-QA quartets (:func:`dinoexplora_pilot.pilot.qa_inputs`).
    device : torch.device
        Compute device.
    precision : str
        Feature precision (``"tf32"``; FP32 on the CPU).
    teacher_temp : float
        Teacher temperature at this milestone.
    label : Mapping[str, Any]
        Columns added to every row (``arm``, ``update``).
    layers : Sequence[int]
        Blocks for the drift.
    shifts : Sequence[int]
        Column shifts in whole patches.
    shuffle_seed : int
        Key of the block permutation.
    batch : int
        Frames per forward.

    Returns
    -------
    dict[str, pd.DataFrame]
        ``drift`` (frame × layer), ``similarity`` (V1 pairs), ``transforms`` (shuffled and shifted retrieval),
        ``location`` (per-location variance map), ``summary`` (one row per measurement).

    .. code-block:: python

        tables = spatial_qa(ema, original, heads, qa, device, "tf32", 0.04, {"arm": "global_patch", "update": 250})
    """
    x = qa.batch.x
    n = x.shape[1]
    drift = layer_drift(encoder, original, x.flatten(0, 1), layers, device, precision, batch).assign(**label)
    cls, patches = qa_tokens(encoder, x, device, precision, batch)
    similarity = qa_similarity(qa, cls, patches, dict(label))
    slot0 = x[0]
    transforms = []
    perm = block_permutation(shuffle_seed)
    cases = [("shuffled", shuffle_blocks(slot0, perm), perm)]
    cases += [(f"shifted {k} patch", torch.roll(slot0, shifts=k * PATCH, dims=-1), shift_index(k)) for k in shifts]
    for name, frames, content in cases:
        _, moved = qa_tokens(encoder, frames[None], device, precision, batch)
        content_rate, position_rate = _retrieval(patches[:n], moved, content)
        transforms.append({**label, "transform": name, "content_following": content_rate,
                           "position_following": position_rate})
    transforms = pd.DataFrame(transforms)
    within = patches.var(dim=0, correction=0).mean(dim=-1)                  # per location, across frames
    between = float(patches.mean(dim=0).var(dim=0, correction=0).mean())    # across locations of the mean token
    location = pd.DataFrame({**label, "patch": np.arange(N_PATCHES), "variance": within.numpy()})
    summary: list[dict[str, Any]] = []

    def add(metric: str, value: float, layer: int | None = None, **extra: Any) -> None:
        summary.append({**label, "metric": metric, "layer": layer, "value": float(value), **extra})

    for block, g in drift.groupby("layer"):
        q = g["change_rel"].quantile([0.25, 0.5, 0.75]).to_numpy()
        add("patch_drift", q[1], int(block), q25=q[0], q75=q[2], floor_median=float(g["floor_rel"].median()),
            floor_max=float(g["floor_rel"].max()))
    positive = similarity[similarity["kind"].str.startswith("positive")]
    different = similarity[similarity["kind"] == "different specimen"]
    add("aligned_top1", positive["patch_top1"].mean())
    add("aligned_cosine", positive["patch_cosine"].mean())
    add("aligned_cls_cosine", positive["cls_cosine"].mean())
    add("between_material_top1", different["patch_top1"].mean())
    add("between_material_cosine", different["patch_cosine"].mean())
    add("between_material_cls_cosine", different["cls_cosine"].mean())
    for row in transforms.to_dict("records"):
        add(f"{row['transform']}: content-following top1", row["content_following"])
        add(f"{row['transform']}: position-following top1", row["position_following"])
    add("location_variance_within", float(within.mean()))
    add("location_variance_between", between)
    add("location_share", between / (between + float(within.mean())))
    add("rank_cls_features", effective_rank(cls))
    add("rank_patch_features", effective_rank(patches.flatten(0, 1)))
    for name, tokens in (("dino", cls), ("patch", patches.flatten(0, 1))):
        head = heads.get(name)
        if head is None:
            continue
        state = head_state(head, tokens, teacher_temp, device)
        for key, value in state.items():
            add(f"{name}_head_{key}", value)
    return {"drift": drift, "similarity": similarity, "transforms": transforms, "location": location,
            "summary": pd.DataFrame(summary)}


def qa_flags(summary: pd.DataFrame, rank_floor: float, position_rise: float, prototype_floor: float) -> pd.DataFrame:
    """Collapse and absolute-position flags of each arm and milestone against the arm's step-0 values.

    - *collapse:* an effective rank (CLS or patch features, head bottlenecks) below ``rank_floor`` × its step-0 value,
      or a head using fewer than ``prototype_floor`` × its step-0 count of prototypes on the QA tokens (relative,
      because a head can use at most as many prototypes as there are QA tokens);
    - *absolute position:* between-material same-index top-1 more than ``position_rise`` above step 0, or a shifted
      frame retrieved by position more often than by content.

    .. code-block:: python

        flags = qa_flags(summary, 0.5, 0.05, 0.5)
    """
    rows = []
    for arm, g in summary.groupby("arm", sort=False):
        start = g[g["update"] == g["update"].min()].set_index("metric")["value"]
        for update, h in g.groupby("update"):
            v = h.set_index("metric")["value"]
            ranks = [m for m in v.index if "rank" in m]
            low_rank = [m for m in ranks if v[m] < rank_floor * start.get(m, np.nan)]
            few = [m for m in v.index if m.endswith("prototypes_used")
                   if v[m] < prototype_floor * start.get(m, np.nan)]
            shifted = [m.split(":")[0] for m in v.index if m.startswith("shifted") and m.endswith("position-following top1")
                       if v[m] > v[m.replace("position-following", "content-following")]]
            rise = v.get("between_material_top1", np.nan) - start.get("between_material_top1", np.nan)
            rows.append({"arm": arm, "update": int(update), "collapse": bool(low_rank or few),
                         "collapse_detail": "; ".join(low_rank + few),
                         "absolute_position": bool(rise > position_rise or shifted),
                         "absolute_position_detail": f"between-material top1 change {rise:+.3f}"
                                                     + (f"; position > content for {', '.join(shifted)}"
                                                        if shifted else "")})
    return pd.DataFrame(rows)
