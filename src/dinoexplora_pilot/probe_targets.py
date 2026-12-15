"""Dense probe supervision from A7 labels: Gaussian targets, the eligibility mask and the train-only positive weight.

Ported from ``17_DINOexplora/src/explora4d/probe_targets.py`` (SHA-256 ``7880fbb5cbba795b…``, recorded in
``reports/stage_00/source_hashes.csv``). :class:`TargetConfig`, :func:`geometric_mask`, :func:`eligibility_mask` and
:func:`build_target` are unchanged apart from type annotations and docstrings. :func:`measure_training_mass` keeps the
reference sums (float64 total of the float32 targets over eligible pixels, ``pos_weight = (eligible − positive) /
positive``) and reads each frame's labels from :class:`~dinoexplora_pilot.labels.LabelCache` by its view key instead of
the reference frame ID.

.. code-block:: python

    target, eligible = supervision(labels)
    weight = measure_training_mass(train_views, cache)["pos_weight"]
"""

import hashlib
import json
import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd

from dinoexplora_pilot import a7
from dinoexplora_pilot.labels import LabelCache, Labels, view_key

WEIGHT_VERSION = "probe-target-weight-v1"


@dataclass(frozen=True)
class TargetConfig:
    """Gaussian standard deviation in detector pixels and radial support in standard deviations.

    .. code-block:: python

        cfg = TargetConfig(sigma_px=1.0, support_sigma=3.0)
    """

    sigma_px: float = 1.0
    support_sigma: float = 3.0

    def __post_init__(self) -> None:
        if not all(math.isfinite(x) and x > 0 for x in (self.sigma_px, self.support_sigma)):
            raise ValueError("Gaussian width and support must be finite and positive")
        if not math.isfinite(self.sigma_px * self.support_sigma):
            raise ValueError("Gaussian support radius must be finite")


@lru_cache(maxsize=8)
def geometric_mask(alpha_mrad: float) -> np.ndarray:
    """A7's inclusive edge and strict beam cut, evaluated at integer detector pixel centers (read-only).

    .. code-block:: python

        assert not geometric_mask(2.0)[134, 128] and geometric_mask(2.0)[135, 128]
    """
    rows, cols = np.indices(a7.SHAPE)
    mask = a7.accepted_sites(rows, cols, a7.Z_MIN, a7.direct_beam_radius_px(alpha_mrad))
    mask.setflags(write=False)
    return mask


def eligibility_mask(alpha_mrad: float, ignored: np.ndarray) -> np.ndarray:
    """Pixels of the dense loss: the geometric mask at the view's effective α without the rejected-site mask.

    Raises
    ------
    ValueError
        If ``ignored`` is not a detector-sized Boolean array.

    .. code-block:: python

        eligible = eligibility_mask(labels.key.alpha_eff_mrad, labels.ignore_mask)
    """
    if ignored.shape != a7.SHAPE or ignored.dtype != np.bool_:
        raise ValueError("A7 rejected-site mask must be a detector-sized Boolean array")
    return geometric_mask(alpha_mrad) & ~ignored


def build_target(centers: Any, eligible: np.ndarray, cfg: TargetConfig = TargetConfig()) -> np.ndarray:
    """Sample unit Gaussians at pixel centers in (row, col) order, taking their pointwise maximum (float32).

    Pixels farther than ``support_sigma * sigma_px`` from every center, and ineligible pixels, are zero.

    Raises
    ------
    ValueError
        On a non-Boolean mask or a non-finite or off-detector center.

    .. code-block:: python

        target = build_target(labels.peaks[["row", "col"]].to_numpy(), eligible)
    """
    if eligible.ndim != 2 or eligible.dtype != np.bool_:
        raise ValueError("Expected a 2-D Boolean eligibility mask")
    target = np.zeros(eligible.shape, dtype=np.float32)
    centers = np.asarray(centers, dtype=np.float64)
    if centers.shape == (0,):
        centers = centers.reshape(0, 2)
    if centers.ndim != 2 or centers.shape[1] != 2 or not np.isfinite(centers).all():
        raise ValueError("Expected finite accepted (row, col) centers")
    height, width = target.shape
    if np.any(centers < 0) or np.any(centers > (height - 1, width - 1)):
        raise ValueError("Accepted center falls outside the detector")
    radius = cfg.support_sigma * cfg.sigma_px
    rr, cc = np.arange(height), np.arange(width)
    for row, col in centers:
        rs = slice(max(0, math.ceil(row - radius)), min(height, math.floor(row + radius) + 1))
        cs = slice(max(0, math.ceil(col - radius)), min(width, math.floor(col + radius) + 1))
        distance = np.hypot((rr[rs] - row)[:, None], cc[cs] - col)
        values = np.zeros(distance.shape, dtype=np.float64)
        inside = distance <= radius
        values[inside] = np.exp(-0.5 * np.square(distance[inside] / cfg.sigma_px))
        np.maximum(target[rs, cs], values, out=target[rs, cs])
    target[~eligible] = 0
    return target


def supervision(labels: Labels, cfg: TargetConfig = TargetConfig()) -> tuple[np.ndarray, np.ndarray]:
    """Gaussian target and eligibility mask of one label record, at its key's effective α.

    .. code-block:: python

        target, eligible = supervision(labels)
        positive = float(np.sum(target, where=eligible, dtype=np.float64))
    """
    eligible = eligibility_mask(labels.key.alpha_eff_mrad, labels.ignore_mask)
    return build_target(labels.peaks[["row", "col"]].to_numpy(), eligible, cfg), eligible


def fingerprint(value: object) -> str:
    """SHA-256 of the canonical JSON of ``value`` (the reference ``execution.fingerprint``).

    .. code-block:: python

        fingerprint(sorted(frame_ids))
    """
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def training_ids(views: pd.DataFrame) -> list[str]:
    """Sorted frame IDs, after checking they are distinct and all from the training split.

    Raises
    ------
    ValueError
        On an empty selection, a non-training row or a repeated frame.

    .. code-block:: python

        ids = training_ids(views[views["split"] == "train"])
    """
    if views.empty or not views["split"].eq("train").all() or not views["frame_id"].is_unique:
        raise ValueError("Expected distinct frames exclusively from the training split")
    return sorted(views["frame_id"])


def label_selection_sha256(identity_key: str, digests: dict[str, str]) -> str:
    """Identify the label records in canonical frame order, independent of any fitting permutation.

    .. code-block:: python

        label_selection_sha256(cache.summary()["identity_key"], {frame_id: labels.digest()})
    """
    digest = hashlib.sha256(identity_key.encode("ascii"))
    for frame_id, label_sha in sorted(digests.items()):
        digest.update(f"{frame_id}\t{label_sha}\n".encode())
    return digest.hexdigest()


def measure_training_mass(views: pd.DataFrame, cache: LabelCache, cfg: TargetConfig = TargetConfig()
                          ) -> dict[str, Any]:
    """The train-only positive weight ``Σ M(1 − Y) / Σ MY`` from the cached labels of exactly these training views.

    Each record is re-read from the cache by its view key, so the weight is computed from what Stage 6 will read.

    Parameters
    ----------
    views : pd.DataFrame
        Training probe views: ``frame_id``, ``split`` and the label-key columns of
        :func:`~dinoexplora_pilot.labels.view_key`.
    cache : LabelCache
        The A7 cache holding every view's record.
    cfg : TargetConfig
        Gaussian target settings.

    Returns
    -------
    dict[str, Any]
        Frame count and IDs digest, label-selection digest, eligible pixels, positive and negative mass, ``pos_weight``
        and the accepted-center count and mean ``I_G``.

    Raises
    ------
    KeyError
        If a view has no cached record.
    ValueError
        If the views are not distinct training frames, or the total positive mass is zero.

    .. code-block:: python

        record = measure_training_mass(views[views["split"] == "train"], cache)
    """
    ids = training_ids(views)
    by_id = views.set_index("frame_id", drop=False)
    digests: dict[str, str] = {}
    positive, pixels, accepted, intensity, empty = 0.0, 0, 0, 0.0, 0
    for frame_id in ids:
        labels = cache.get(view_key(by_id.loc[frame_id]))
        if labels is None:
            raise KeyError(f"{frame_id}: no A7 record in {cache.path}")
        target, eligible = supervision(labels, cfg)
        positive += float(np.sum(target, where=eligible, dtype=np.float64))
        pixels += int(eligible.sum())
        accepted += len(labels.peaks)
        empty += labels.peaks.empty
        intensity += float(labels.peaks["I_G"].sum())
        digests[frame_id] = labels.digest()
    if positive <= 0:
        raise ValueError(f"Zero total positive mass across {len(ids)} training frames ({pixels} eligible pixels)")
    negative = pixels - positive
    return {
        "version": WEIGHT_VERSION,
        "scope": "full_training_split",
        "a7_identity_key": cache.summary()["identity_key"],
        "target": asdict(cfg),
        "frames": len(ids),
        "empty_frames": empty,
        "training_ids_sha256": fingerprint(ids),
        "training_labels_sha256": label_selection_sha256(cache.summary()["identity_key"], digests),
        "eligible_pixels": pixels,
        "positive_mass": positive,
        "negative_mass": negative,
        "pos_weight": negative / positive,
        "accepted_training_peaks": accepted,
        "training_mean_I_G": intensity / accepted if accepted else None,
    }


def frame_mass(labels: Labels, cfg: TargetConfig = TargetConfig()) -> dict[str, Any]:
    """Per-frame eligible pixels, positive mass and counts, for the probe frame table.

    .. code-block:: python

        frame_mass(labels)["positive_mass"]
    """
    target, eligible = supervision(labels, cfg)
    return {"n_accepted": len(labels.peaks), "n_ignored": int(labels.ignore_mask.sum()),
            "eligible_pixels": int(eligible.sum()),
            "positive_mass": float(np.sum(target, where=eligible, dtype=np.float64))}


def split_counts(table: pd.DataFrame, columns: Sequence[str] = ("split",)) -> pd.DataFrame:
    """Frames, empty frames, accepted centers and target mass per group of the probe frame table.

    .. code-block:: python

        split_counts(frames, ["split", "nominal_alpha_mrad", "depth_band"])
    """
    grouped = table.groupby(list(columns), sort=True)
    return grouped.agg(frames=("frame_id", "size"), empty_frames=("n_accepted", lambda s: int((s == 0).sum())),
                       accepted=("n_accepted", "sum"), accepted_median=("n_accepted", "median"),
                       accepted_min=("n_accepted", "min"), accepted_max=("n_accepted", "max"),
                       ignored_median=("n_ignored", "median"), eligible_pixels=("eligible_pixels", "sum"),
                       positive_mass=("positive_mass", "sum")).reset_index()
