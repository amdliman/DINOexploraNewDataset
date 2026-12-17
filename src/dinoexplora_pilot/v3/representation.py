"""V3 Stage 2B: pure functions of the representation, patch-grid and input diagnosis (no file I/O, no model).

Conventions (version :data:`VERSION`):

- **Shifts.** ``shift_array(a, k, axis)`` moves content from index ``i`` to ``i + k`` (``k >= 0``) along ``axis``; the
  first ``k`` entries take ``fill``; nothing wraps. A shifted model input is the preprocessed input shifted with the
  preprocessed value of zero intensity, which equals shifting the linear frame with zeros and preprocessing it.
- **Common support.** One support per effective angle serves every shift: pixels eligible in the frame's geometry
  whose shifted positions (every shift, both axes) are eligible too. References are kept when their nearest pixel lies
  in it, so the unshifted and every shifted input are scored on the same references.
- **Tokens.** Token ``t = 16 r + c`` covers pixels ``16 r .. 16 r + 15``; a subpixel coordinate ``u`` lies in token
  ``floor((u + 0.5) / 16)``. A token is valid when V2's patch-centre eligibility accepts it
  (:func:`dinoexplora_pilot.v2.patch.eligible_patches`) and, for a shifted view, it holds no padded pixel.
- **Strata** (retrospective, from the clean nominal references and the Stage 2A tags): ``evidence`` (the token holds
  a reference tagged evidence), ``reference`` (references, none tagged evidence), ``background`` (no accepted
  reference).
- **Pair statistics** of a query view Q and a target view T of the same frames, per valid token ``p`` and its
  correspondent ``p'`` (cosine similarity of L2-normalized tokens): ``s_match = cos(Q_i[p], T_i[p'])``;
  ``s_donor`` against the frozen wrong-frame donor's T; ``s_cellmax`` the largest against the six other families' T
  at the same (angle, depth) and coordinate; ``s_shuffle`` against T at a deranged position of the same frame;
  ``s_blank`` against a zero-intensity input at ``p``; ``s_mean`` against the mean training input of the cell at
  ``p``. ``top1``: ``p'`` is Q's nearest valid T token of the same frame. ``xfam``: ``s_match > s_cellmax`` (7-way,
  chance 1/7). ``margin_pos``: ``s_match > s_donor`` (chance 1/2). ``content_margin = s_match - max(s_donor,
  s_mean)``.

.. code-block:: python

    support = common_support(mask, [(k, a) for k in (1, 5, 8, 16) for a in (0, 1)])
    stats = pair_stats(q, t, corr, valid_q, valid_t, donor, cell, sigma, blank, mean_tokens)
"""

import math
from collections.abc import Mapping, Sequence

import numpy as np
import torch
from scipy.spatial import cKDTree
from torch import Tensor

VERSION = "v3-representation-1"
PATCH = 16
GRID = 16
N_TOKENS = GRID * GRID
STRATA = ("all", "evidence", "reference", "background")
STRATUM_CODE = {"background": 0, "reference": 1, "evidence": 2}
PAIR_STATS = ("s_match", "s_donor", "s_cellmax", "s_shuffle", "s_blank", "s_mean", "top1", "xfam", "margin_pos",
              "content_margin")


# ---------------------------------------------------------------------------------------------------------------------
# Shifts, supports and references
# ---------------------------------------------------------------------------------------------------------------------


def shift_array(a: np.ndarray, k: int, axis: int, fill: float | bool = 0) -> np.ndarray:
    """Content at index ``i`` moves to ``i + k`` along ``axis`` (``k >= 0``); the vacated band takes ``fill``.

    .. code-block:: python

        shift_array(np.arange(4), 1, 0)   # [0, 0, 1, 2]
    """
    a = np.asarray(a)
    if k < 0 or k >= a.shape[axis]:
        raise ValueError(f"shift {k} outside [0, {a.shape[axis]})")
    if k == 0:
        return a.copy()
    out = np.full_like(a, fill)
    src, dst = [slice(None)] * a.ndim, [slice(None)] * a.ndim
    src[axis], dst[axis] = slice(0, a.shape[axis] - k), slice(k, None)
    out[tuple(dst)] = a[tuple(src)]
    return out


def shift_tensor(x: Tensor, k: int, axis: int, fill: Tensor) -> Tensor:
    """:func:`shift_array` for model inputs ``(N, 3, H, W)``; ``axis`` 0 = rows, 1 = columns; ``fill`` per channel.

    .. code-block:: python

        x8 = shift_tensor(x, 8, 0, preprocess(torch.zeros(1, 1))[..., 0, 0])
    """
    if k == 0:
        return x.clone()
    dim = x.ndim - 2 + axis
    if k < 0 or k >= x.shape[dim]:
        raise ValueError(f"shift {k} outside [0, {x.shape[dim]})")
    out = fill.to(x.dtype).to(x.device).reshape(1, -1, 1, 1).expand_as(x).clone()
    n = x.shape[dim]
    out.narrow(dim, k, n - k).copy_(x.narrow(dim, 0, n - k))
    return out


def unshift_array(a: np.ndarray, k: int, axis: int, fill: float | bool = 0) -> np.ndarray:
    """``out[i] = a[i + k]`` along ``axis`` (the inverse move; the last ``k`` entries take ``fill``).

    .. code-block:: python

        unshift_array(np.arange(4), 1, 0)   # [1, 2, 3, 0]
    """
    a = np.asarray(a)
    if k == 0:
        return a.copy()
    out = np.full_like(a, fill)
    src, dst = [slice(None)] * a.ndim, [slice(None)] * a.ndim
    src[axis], dst[axis] = slice(k, None), slice(0, a.shape[axis] - k)
    out[tuple(dst)] = a[tuple(src)]
    return out


def common_support(mask: np.ndarray, shifts: Sequence[tuple[int, int]]) -> np.ndarray:
    """Pixels ``p`` with ``mask[p]`` and ``mask[p + k e_axis]`` (inside the frame) for every ``(k, axis)``.

    .. code-block:: python

        support = common_support(geometric_mask(4.0), [(16, 0), (16, 1)])
    """
    support = np.asarray(mask, dtype=bool).copy()
    for k, axis in shifts:
        support &= unshift_array(np.asarray(mask, dtype=bool), int(k), int(axis), False)
    return support


def nearest_pixel(refs: np.ndarray, shape: tuple[int, int] = (256, 256)) -> np.ndarray:
    """The nearest detector pixel ``(row, col)`` of subpixel coordinates (``np.rint``, clipped to the frame).

    .. code-block:: python

        nearest_pixel(np.array([[3.4, 255.7]]))   # [[3, 255]]
    """
    rc = np.rint(np.asarray(refs, dtype=np.float64).reshape(-1, 2)).astype(np.int64)
    return np.column_stack([np.clip(rc[:, 0], 0, shape[0] - 1), np.clip(rc[:, 1], 0, shape[1] - 1)])


def in_support(refs: np.ndarray, support: np.ndarray) -> np.ndarray:
    """References whose nearest pixel lies inside ``support``.

    .. code-block:: python

        keep = in_support(refs[["row", "col"]].to_numpy(), support)
    """
    rc = nearest_pixel(refs, support.shape)
    return np.asarray(support, dtype=bool)[rc[:, 0], rc[:, 1]]


def shift_vector(k: int, axis: int) -> np.ndarray:
    """The displacement ``k e_axis`` as ``(row, col)``.

    .. code-block:: python

        shift_vector(5, 1)   # [0., 5.]
    """
    v = np.zeros(2)
    v[int(axis)] = float(k)
    return v


# ---------------------------------------------------------------------------------------------------------------------
# Tokens: indices, correspondences, strata, derangement
# ---------------------------------------------------------------------------------------------------------------------


def token_index(refs: np.ndarray) -> np.ndarray:
    """Token ``16 r + c`` holding each subpixel coordinate (``floor((u + 0.5) / 16)`` per axis, clipped).

    .. code-block:: python

        token_index(np.array([[15.4, 15.6]]))   # [1]: row token 0, column token 1
    """
    rc = np.floor((np.asarray(refs, dtype=np.float64).reshape(-1, 2) + 0.5) / PATCH).astype(np.int64)
    rc = np.clip(rc, 0, GRID - 1)
    return rc[:, 0] * GRID + rc[:, 1]


def padded_tokens(k: int, axis: int) -> np.ndarray:
    """Tokens of a shifted view that hold at least one padded pixel (the first ``ceil(k / 16)`` token rows/columns).

    .. code-block:: python

        padded_tokens(5, 0).reshape(16, 16)[:, 0]   # True only in token row 0
    """
    out = np.zeros((GRID, GRID), bool)
    n = math.ceil(int(k) / PATCH)
    if n:
        if axis == 0:
            out[:n, :] = True
        else:
            out[:, :n] = True
    return out.ravel()


def correspondence(kind: str, k: int = 0, axis: int = 0, perm: np.ndarray | None = None) -> np.ndarray:
    """Target token ``p'`` of each query token ``p`` (``-1``: none).

    ``same``: ``p' = p``. ``follow``: a whole-token shift by ``k`` (a multiple of 16) moves token content by ``k / 16``
    tokens along ``axis``. ``permuted``: V2's block shuffle sends block ``j`` to ``perm[j]``.

    .. code-block:: python

        correspondence("follow", 16, 0)[:2]   # [16, 17]
    """
    p = np.arange(N_TOKENS)
    if kind == "same":
        return p.copy()
    if kind == "permuted":
        return np.asarray(perm, dtype=np.int64).copy()
    if kind != "follow" or k % PATCH:
        raise ValueError(f"unknown correspondence {kind!r} (follow needs a whole-token shift, not {k})")
    rows, cols = p // GRID, p % GRID
    step = k // PATCH
    rows, cols = (rows + step, cols) if axis == 0 else (rows, cols + step)
    return np.where((rows < GRID) & (cols < GRID), rows * GRID + cols, -1)


def token_strata(refs: np.ndarray, tags: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Stratum code of each token (:data:`STRATUM_CODE`; ``-1`` for an invalid token).

    .. code-block:: python

        token_strata(refs, vis.tag.to_numpy(), eligible_patches(2.0))
    """
    code = np.zeros(N_TOKENS, np.int8)
    t = token_index(refs)
    code[t] = STRATUM_CODE["reference"]
    code[t[np.asarray(tags) == "evidence"]] = STRATUM_CODE["evidence"]
    return np.where(np.asarray(valid, bool), code, -1).astype(np.int8)


def derangement(n: int, rng: np.random.Generator) -> np.ndarray:
    """A permutation of ``range(n)`` without fixed points: a random cyclic order, each element sent to its successor.

    .. code-block:: python

        sigma = derangement(256, key_rng("v3-stage02b-token-derangement", 0))
    """
    order = rng.permutation(n)
    sigma = np.empty(n, np.int64)
    sigma[order] = np.roll(order, -1)
    return sigma


def cell_members(angle: np.ndarray, depth: np.ndarray) -> np.ndarray:
    """For each frame, the other frames of its (angle, depth) cell, in frame order (every cell must be complete).

    Raises
    ------
    ValueError
        If the cells have different sizes.

    .. code-block:: python

        cell = cell_members(f.nominal_alpha_mrad.to_numpy(), f.depth_A.to_numpy())   # (525, 6)
    """
    keys = list(zip(np.asarray(angle).tolist(), np.asarray(depth).tolist(), strict=True))
    groups: dict[tuple[int, int], list[int]] = {}
    for i, key in enumerate(keys):
        groups.setdefault(key, []).append(i)
    sizes = {len(g) for g in groups.values()}
    if len(sizes) != 1:
        raise ValueError(f"cells of unequal size {sorted(sizes)}")
    return np.array([[j for j in groups[key] if j != i] for i, key in enumerate(keys)], dtype=np.int64)


# ---------------------------------------------------------------------------------------------------------------------
# Paired token statistics (torch, any device)
# ---------------------------------------------------------------------------------------------------------------------


def _flat(x: Tensor) -> Tensor:
    """``[N, C, 16, 16]`` grids as L2-normalized ``[N, C, 256]`` token columns (float64).

    Float64 keeps every similarity independent of the backend's FP32 matmul precision (TF32 or IEEE).
    """
    x = x.double().reshape(x.shape[0], x.shape[1], -1)
    return torch.nn.functional.normalize(x, dim=1)


@torch.no_grad()
def pair_stats(q: Tensor, t: Tensor, corr: np.ndarray, valid_q: np.ndarray, valid_t: np.ndarray, donor: np.ndarray,
               cell: np.ndarray, sigma: np.ndarray, blank: Tensor, mean_tokens: Tensor, chunk: int = 64
               ) -> dict[str, np.ndarray]:
    """Per-token pair statistics (module docstring), ``NaN`` where a token or its correspondent is invalid.

    Parameters
    ----------
    q, t : Tensor
        Query and target token grids ``[N, C, 16, 16]`` of the same frames (same device).
    corr : np.ndarray
        ``(256,)`` target token of each query token (``-1`` none).
    valid_q, valid_t : np.ndarray
        ``(N, 256)`` Boolean validity of query and target tokens.
    donor, cell, sigma : np.ndarray
        ``(N,)`` donor frame, ``(N, m)`` other frames of the cell, ``(256,)`` token derangement.
    blank, mean_tokens : Tensor
        ``[C, 16, 16]`` tokens of the zero-intensity input; ``[N, C, 16, 16]`` the mean training input of each
        frame's cell.

    Returns
    -------
    dict[str, np.ndarray]
        :data:`PAIR_STATS` as ``(N, 256)`` float32 arrays, plus ``valid`` ``(N, 256)``.

    .. code-block:: python

        s = pair_stats(q, t, correspondence("same"), vq, vt, donor, cell, sigma, blank, means)
    """
    dev = q.device
    n = q.shape[0]
    corr_t = torch.as_tensor(np.where(corr >= 0, corr, 0), device=dev)
    has = torch.as_tensor(corr >= 0, device=dev)
    vq, vt = torch.as_tensor(valid_q, device=dev), torch.as_tensor(valid_t, device=dev)
    donor_t, cell_t, sigma_t = (torch.as_tensor(a, device=dev) for a in (donor, cell, sigma))
    tn_all = _flat(t)
    tc_all = tn_all[:, :, corr_t]                                   # T at each query token's correspondent
    bn = _flat(blank[None])[0]
    out = {k: np.empty((n, N_TOKENS), np.float32) for k in (*PAIR_STATS, "valid")}
    for begin in range(0, n, chunk):
        idx = torch.arange(begin, min(begin + chunk, n), device=dev)
        qn = _flat(q[idx])
        mn = _flat(mean_tokens[idx])
        tc = tc_all[idx]
        valid = vq[idx] & has[None] & vt[idx][:, corr_t]
        s_match = (qn * tc).sum(1)
        s_donor = (qn * tc_all[donor_t[idx]]).sum(1)
        s_cell = torch.einsum("ncp,nkcp->nkp", qn, tc_all[cell_t[idx]]).amax(dim=1)
        s_shuffle = (qn * tn_all[idx][:, :, sigma_t]).sum(1)
        shuffle_ok = valid & vt[idx][:, sigma_t]
        s_blank = (qn * bn[None]).sum(1)
        s_mean = (qn * mn).sum(1)
        sim = torch.einsum("ncp,ncq->npq", qn, tn_all[idx])
        sim = sim.masked_fill(~vt[idx][:, None, :], -torch.inf)
        top1 = (sim.argmax(dim=2) == corr_t[None]).float()
        values = {"s_match": s_match, "s_donor": s_donor, "s_cellmax": s_cell, "s_shuffle": s_shuffle,
                  "s_blank": s_blank, "s_mean": s_mean, "top1": top1, "xfam": (s_match > s_cell).float(),
                  "margin_pos": (s_match > s_donor).float(),
                  "content_margin": s_match - torch.maximum(s_donor, s_mean)}
        nan = torch.tensor(float("nan"), device=dev)
        for key, v in values.items():
            ok = shuffle_ok if key == "s_shuffle" else valid
            out[key][idx.cpu().numpy()] = torch.where(ok, v, nan).cpu().numpy()
        out["valid"][idx.cpu().numpy()] = valid.float().cpu().numpy()
    return out


def frame_aggregates(stats: Mapping[str, np.ndarray], strata: np.ndarray) -> dict[str, np.ndarray]:
    """Per-frame means of every statistic within each stratum (:data:`STRATA`), ignoring ``NaN`` tokens.

    Returns
    -------
    dict[str, np.ndarray]
        ``n_tokens`` and each of :data:`PAIR_STATS` as ``(N, len(STRATA))`` arrays (``NaN`` for an empty stratum).

    .. code-block:: python

        agg = frame_aggregates(pair_stats(...), strata)   # agg["xfam"][:, 0] = all valid tokens
    """
    valid = np.asarray(stats["valid"]) > 0
    strata = np.asarray(strata)
    masks = [valid & (strata >= 0)] + [valid & (strata == STRATUM_CODE[s]) for s in STRATA[1:]]
    out = {"n_tokens": np.stack([m.sum(1) for m in masks], axis=1).astype(np.int32)}
    for key in PAIR_STATS:
        v = np.asarray(stats[key], dtype=np.float64)
        cols = []
        for m in masks:
            ok = m & np.isfinite(v)
            count = ok.sum(1)
            total = np.where(ok, v, 0.0).sum(1)
            cols.append(np.divide(total, count, out=np.full(len(v), np.nan), where=count > 0))
        out[key] = np.stack(cols, axis=1)
    return out


@torch.no_grad()
def token_stats(z: Tensor, valid: np.ndarray, z_original: Tensor | None) -> dict[str, np.ndarray]:
    """Per-frame feature statistics of one view's valid tokens.

    ``effective_rank``: Roy-Vetterli ``exp(H(s / sum s))`` of the centred tokens (V2 ``ssl_qa.effective_rank``);
    ``local_variance``: ``1 - |mean of unit tokens|^2``; ``nn_spatial``: share of tokens whose most similar other token
    is a spatial 8-neighbour; ``gram_drift``: ``|G - G_0|_F / |G_0|_F`` of the token cosine Gram against the original
    encoder's tokens of the same frame (``NaN`` without one).

    .. code-block:: python

        token_stats(tokens[2], valid, original_tokens[2])["effective_rank"]
    """
    dev = z.device
    vt = torch.as_tensor(valid, device=dev)
    n = z.shape[0]
    zn = _flat(z)
    out = {k: np.full(n, np.nan) for k in ("effective_rank", "local_variance", "nn_spatial", "gram_drift")}
    p = torch.arange(N_TOKENS, device=dev)
    near = ((p[:, None] // GRID - p[None] // GRID).abs() <= 1) & ((p[:, None] % GRID - p[None] % GRID).abs() <= 1)
    for i in range(n):
        m = vt[i]
        x = z[i].double().reshape(z.shape[1], -1)[:, m]
        x = x - x.mean(dim=1, keepdim=True)
        s = torch.linalg.svdvals(x)
        s = s[s > 0]
        w = s / s.sum()
        out["effective_rank"][i] = float(torch.exp(-(w * w.log()).sum()))
        u = zn[i][:, m]
        out["local_variance"][i] = float(1.0 - (u.mean(dim=1) ** 2).sum())
        g = u.T @ u
        sim = g.clone()
        sim.fill_diagonal_(-torch.inf)
        nn = sim.argmax(dim=1)
        out["nn_spatial"][i] = float(near[p[m]][torch.arange(len(nn), device=dev), p[m][nn]].double().mean())
        if z_original is not None:
            u0 = _flat(z_original[i:i + 1])[0][:, m]
            g0 = u0.T @ u0
            out["gram_drift"][i] = float(torch.linalg.norm(g - g0) / torch.linalg.norm(g0))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Heatmap translation response and sub-patch offsets
# ---------------------------------------------------------------------------------------------------------------------


def offset_ids(rc: np.ndarray) -> np.ndarray:
    """Within-token offset ``16 (row mod 16) + (col mod 16)`` of integer pixels.

    .. code-block:: python

        offset_ids(np.array([[17, 35]]))   # [19]
    """
    rc = np.asarray(rc).reshape(-1, 2).astype(np.int64)
    return (rc[:, 0] % PATCH) * PATCH + rc[:, 1] % PATCH


def boundary_offsets() -> np.ndarray:
    """Offsets on token-boundary pixels (row or column offset 0 or 15: within 0.5 px of a 16 px edge).

    .. code-block:: python

        boundary_offsets().sum()   # 60
    """
    o = np.arange(N_TOKENS)
    r, c = o // PATCH, o % PATCH
    return np.isin(r, (0, PATCH - 1)) | np.isin(c, (0, PATCH - 1))


def top_offsets(counts: np.ndarray, k: int) -> np.ndarray:
    """The ``k`` most frequent offsets (ties by the smaller offset ID), sorted by ID.

    .. code-block:: python

        top_offsets(counts, 16)
    """
    counts = np.asarray(counts)
    order = np.lexsort((np.arange(len(counts)), -counts))
    return np.sort(order[:k])


def displacement(base: np.ndarray, shifted: np.ndarray, k: int, axis: int, radius: float) -> dict[str, int]:
    """Trace base maxima to a shifted map: ``follows`` (a shifted maximum within ``radius`` of ``c + k e``),
    ``stays`` (else one within ``radius`` of ``c``), ``other`` (neither).

    .. code-block:: python

        displacement(base_rc, shifted_rc, 8, 0, 1.0)["follows"]
    """
    base = np.asarray(base, dtype=np.float64).reshape(-1, 2)
    shifted = np.asarray(shifted, dtype=np.float64).reshape(-1, 2)
    if not len(base):
        return {"traced": 0, "follows": 0, "stays": 0, "other": 0}
    if not len(shifted):
        return {"traced": len(base), "follows": 0, "stays": 0, "other": len(base)}
    tree = cKDTree(shifted)
    follows = tree.query(base + shift_vector(k, axis))[0] <= radius
    stays = ~follows & (tree.query(base)[0] <= radius)
    return {"traced": len(base), "follows": int(follows.sum()), "stays": int(stays.sum()),
            "other": int((~follows & ~stays).sum())}


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.astype(np.float64) - a.mean(), b.astype(np.float64) - b.mean()
    den = math.sqrt(float((a * a).sum()) * float((b * b).sum()))
    return float((a * b).sum() / den) if den > 0 else float("nan")


def map_correlations(h0: np.ndarray, hk: np.ndarray, support: np.ndarray, k: int, axis: int) -> tuple[float, float]:
    """Pearson correlation of the unshifted and shifted heatmaps: content-following (``h0[p]`` vs ``hk[p + k e]``,
    ``p`` in the support) and position-locked (``h0[p]`` vs ``hk[p]`` where both lie in their supports).

    .. code-block:: python

        follow, stay = map_correlations(h0, h8, support, 8, 0)
    """
    support = np.asarray(support, bool)
    moved = shift_array(h0, k, axis, 0.0)
    target = shift_array(support, k, axis, False)
    stay = support & target
    return _pearson(moved[target], hk[target]), _pearson(h0[stay], hk[stay])


# ---------------------------------------------------------------------------------------------------------------------
# Input representation
# ---------------------------------------------------------------------------------------------------------------------


def window_of(x: np.ndarray, mean: float, std: float) -> np.ndarray:
    """The log-window value ``w`` of normalized model inputs (one channel): ``x std + mean`` in float64.

    .. code-block:: python

        w = window_of(images[:, 0].numpy(), IMAGENET_MEAN[0], IMAGENET_STD[0])
    """
    return np.asarray(x, dtype=np.float64) * std + mean


def linear_of(w: np.ndarray, offset: float, ceiling: float) -> np.ndarray:
    """The exact inverse of the log window for ``0 <= w <= 1``: ``o expm1(w log1p(L / o))`` (clipped values decode
    to the window's limits ``0`` and ``L``).

    .. code-block:: python

        linear_of(np.array([0.0, 1.0]), 7.55e-5, 2.02)   # [0, 2.02]
    """
    return offset * np.expm1(np.clip(w, 0.0, 1.0) * math.log1p(ceiling / offset))
