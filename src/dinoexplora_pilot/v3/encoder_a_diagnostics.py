"""Round A diagnostics on frozen, normalized block-2 features."""

from collections.abc import Mapping, Sequence
from itertools import product
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.linalg import solve

from dinoexplora_pilot.detection import ranked_matches
from dinoexplora_pilot.v3 import representation as rep
from dinoexplora_pilot.v3.common import require
from dinoexplora_pilot.v3.stage02 import _mask
from dinoexplora_pilot.v3.stage02b import shift_fill, token_validity

SHIFTS = [(0, 0), *product((6, -6, 16, -16), (0, 1))]


def shifted(x: torch.Tensor, k: int, axis: int) -> torch.Tensor:
    """Move preprocessed content by signed pixels with zero-intensity padding.

    .. code-block:: python

        shifted(images, -6, 1)
    """
    dim = axis + 2
    if k >= 0:
        return rep.shift_tensor(x, k, axis, shift_fill())
    return rep.shift_tensor(x.flip([dim]), -k, axis, shift_fill()).flip([dim])


def support(alpha: float) -> np.ndarray:
    """Intersect the translated and original exclusions over all registered directions.

    .. code-block:: python

        support(4.0).sum()
    """
    mask = _mask(alpha)
    common = mask.copy()
    for k, axis in SHIFTS:
        common &= rep.unshift_array(mask, k, axis) if k >= 0 else rep.shift_array(mask, -k, axis)
    return common


def on_support(xy: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Check nearest-pixel membership including out-of-frame refined positions.

    .. code-block:: python

        on_support(np.array([[128., 128.]]), support(4.))
    """
    pixels = np.rint(xy).astype(int)
    inside = ((pixels >= 0) & (pixels < mask.shape)).all(axis=1)
    inside[inside] = mask[tuple(pixels[inside].T)]
    return inside


def spatial_counts(
    frames: pd.DataFrame,
    references: Sequence[np.ndarray],
    donor: np.ndarray,
    baseline: Sequence[np.ndarray],
    moved: Sequence[np.ndarray],
    k: int,
    axis: int,
) -> pd.DataFrame:
    """Score correct and donor top-100 lists on the same supported references.

    .. code-block:: python

        spatial_counts(frames, refs, donors, clean, negative_six, -6, 0)
    """
    masks = {a: support(a) for a in frames.semiangle_effective_mrad.unique()}
    delta = rep.shift_vector(k, axis)
    rows = []
    for i, row in enumerate(frames.itertuples()):
        mask = masks[row.semiangle_effective_mrad]
        refs = references[i][on_support(references[i], mask)]
        lists = [baseline[i], moved[i] - delta, moved[donor[i]] - delta]
        lists = [xy[on_support(xy, mask)][:100] for xy in lists]
        hit = []
        for xy in lists:
            indices = ranked_matches(xy, refs, 2.0)[0]
            hit.append(set(indices[indices >= 0]))
        rows.append(
            {
                "frame": i,
                "family": row.family_index,
                "angle": row.nominal_alpha_mrad,
                "k": k,
                "axis": axis,
                "refs": len(refs),
                "baseline": len(hit[0]),
                "found": len(hit[1]),
                "donor": len(hit[2]),
                "retained": len(hit[0] & hit[1]),
                "donor_retained": len(hit[0] & hit[2]),
                "candidates": len(lists[1]),
                "donor_candidates": len(lists[2]),
                "baseline_candidates": len(lists[0]),
            }
        )
    return pd.DataFrame(rows)


def token_targets(xy: np.ndarray, height: np.ndarray) -> np.ndarray:
    """Build presence, count, log summed A7 height, and binary two-pixel subcell occupancy.

    .. code-block:: python

        token_targets(np.array([[15.5, 1.]]), np.array([2.]))
    """
    pix = np.clip(np.floor(xy + 0.5).astype(int), 0, 255)
    token = rep.token_index(xy)
    sub = (pix[:, 0] % 16 // 2) * 8 + pix[:, 1] % 16 // 2
    y = np.zeros((256, 67), np.float32)
    y[token, 0] = 1
    y[:, 1] = np.bincount(token, minlength=256)
    y[:, 2] = np.log1p(np.bincount(token, weights=height, minlength=256))
    y[token, 3 + sub] = 1
    return y


def ridge(train: np.ndarray, targets: np.ndarray, weight: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit per-output weighted MSE plus 0.001 squared norm after training-only standardization.

    .. code-block:: python

        coef, intercept = ridge(X, Y, weights)
        predictions = dev @ coef + intercept
    """
    x, y = np.asarray(train, np.float64), np.asarray(targets, np.float64)
    w = weight.astype(float) / weight.sum()
    mean, intercept = w @ x, w @ y
    x = x - mean
    std = np.sqrt(w @ np.square(x))
    x /= np.where(std > 0, std, 1.0)
    xtw = x.T * w
    gram = xtw @ x
    gram.flat[:: len(gram) + 1] += 0.001
    coef = solve(gram, xtw @ (y - intercept), assume_a="pos") / np.where(std > 0, std, 1.0)[:, None]
    return coef, intercept - mean @ coef


def average_precision(y: np.ndarray, score: np.ndarray, weight: np.ndarray) -> float:
    """Weighted AP at whole tied score levels. Empty positive support is undefined.

    .. code-block:: python

        average_precision(np.array([1, 0]), np.ones(2), np.ones(2))
    """
    if not np.any(y):
        return np.nan
    index = np.argsort(-score, kind="stable")
    last = np.r_[score[index][1:] != score[index][:-1], True]
    gain = np.cumsum((weight * y)[index])[last]
    seen = np.cumsum(weight[index])[last]
    return float(np.sum(np.diff(gain, prepend=0.0) * gain / seen) / gain[-1])


def spearman(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    """Weighted correlation of midranks with tied values grouped.

    .. code-block:: python

        spearman(y, predictions, weights)
    """
    ranks = []
    for values in (x, y):
        _, inv = np.unique(values, return_inverse=True)
        mass = np.bincount(inv, weights=w)
        ranks.append((np.cumsum(mass) - mass / 2)[inv] - w.sum() / 2)
    a, b = ranks
    den = np.sqrt(np.sum(w * a * a) * np.sum(w * b * b))
    return float(np.sum(w * a * b) / den) if den > 0 else np.nan


def structure_scores(y: np.ndarray, pred: np.ndarray, valid: np.ndarray) -> dict[str, float]:
    """Each contributing frame has unit weight in each endpoint and occupancy stratum.

    .. code-block:: python

        structure_scores(targets, predictions, eligible)
    """
    weights = valid / np.maximum(valid.sum(axis=1, keepdims=True), 1)
    w = weights[valid]
    result = {
        "tokens": int(valid.sum()),
        "background": int((valid & (y[..., 1] == 0)).sum()),
        "presence_ap": average_precision(y[..., 0][valid], pred[..., 0][valid], w),
        "count_mae": float(np.average(abs(y[..., 1][valid] - pred[..., 1][valid]), weights=w)),
    }
    for name, condition in (("occupied", y[..., 1] > 0), ("single", y[..., 1] == 1), ("multiple", y[..., 1] > 1)):
        keep = valid & condition
        w = (keep / np.maximum(keep.sum(axis=1, keepdims=True), 1))[keep]
        result[name] = int(keep.sum())
        # The presence task needs negatives: compare each occupied stratum with the same eligible background.
        if name in ("single", "multiple"):
            support = keep | (valid & (y[..., 1] == 0))
            presence_w = (support / np.maximum(support.sum(axis=1, keepdims=True), 1))[support]
            result[f"{name}_presence_ap"] = average_precision(y[..., 0][support], pred[..., 0][support], presence_w)
        result[f"{name}_count_mae"] = (
            float(np.average(abs(y[..., 1][keep] - pred[..., 1][keep]), weights=w)) if len(w) else np.nan
        )
        result[f"{name}_strength_spearman"] = spearman(y[..., 2][keep], pred[..., 2][keep], w)
        result[f"{name}_occupancy_ap"] = average_precision(
            y[..., 3:][keep].ravel(), pred[..., 3:][keep].ravel(), np.repeat(w, 64)
        )
    return result


def structure(
    train: np.ndarray,
    y: np.ndarray,
    angles: np.ndarray,
    dev: Mapping[str, np.ndarray],
    targets: np.ndarray,
    dev_angles: np.ndarray,
    donor: np.ndarray,
) -> pd.DataFrame:
    """Fit one multi-output ridge and a training angle/coordinate prior per active panel.

    .. code-block:: python

        structure(X, Y, angle, dev_views, dev_targets, dev_angles, donor)
    """
    valid = token_validity(angles)
    weights = valid / valid.sum(axis=1, keepdims=True)
    coef, intercept = ridge(train[valid], y[valid], weights[valid])
    masks = token_validity(dev_angles)
    prior = np.zeros_like(targets)
    for a in np.unique(angles):
        sel = angles == a
        den = weights[sel].sum(axis=0)
        # An unseen coordinate receives the panel's angle-specific weighted mean.
        mean = np.sum(y[sel] * weights[sel, :, None], axis=(0, 1)) / sel.sum()
        numerator = np.sum(y[sel] * weights[sel, :, None], axis=0)
        prior[dev_angles == a] = np.divide(numerator, den[:, None], out=np.tile(mean, (256, 1)), where=den[:, None] > 0)
    rows = []
    for view, x in dev.items():
        p = x @ coef + intercept
        for name, pred in (("ridge", p), ("wrong_frame", p[donor]), ("coordinate_prior", prior)):
            rows.append({"view": view, "probe": name, **structure_scores(targets, pred, masks)})
    return pd.DataFrame(rows)


def acquisition(
    train: Sequence[np.ndarray], dev: Sequence[np.ndarray], labels: np.ndarray, test: np.ndarray
) -> dict[str, Any]:
    """Fit one-hot metadata with equal training class weight. Argmax ties take the first class.

    .. code-block:: python

        acquisition([train_mean], [dev_mean], train_angle, dev_angle)
    """
    cls, ix, counts = np.unique(labels, return_inverse=True, return_counts=True)
    require(set(cls) == set(test) and len(set(counts)) == 1, "unbalanced matched training views")
    coef, intercept = ridge(np.concatenate(train), np.eye(len(cls))[ix], 1 / counts[ix])
    pred = cls[np.argmax(np.concatenate(dev) @ coef + intercept, axis=1)]
    return {
        "classes": cls.tolist(),
        "train_counts": counts.tolist(),
        "dev_counts": [int((test == c).sum()) for c in cls],
        "balanced_accuracy": float(np.mean([(pred[test == c] == c).mean() for c in cls])),
    }
