"""V4 SSL stream: same-field physical quartets or four Poisson copies, rotating teacher pairs and iBOT masks.

Every draw is keyed by (purpose, SSL seed, epoch, logical ID, slot), never by the arm, the batch layout or a worker,
so all arms of one seed share the sample order, defocus signs, doses, teacher-pair schedule, masked slots and mask
patterns. Batches are complete: each epoch uses ``floor(n / batch)`` batches of a keyed permutation.

- **physical:** slot 0 nominal, slot 1 the visit's defocus sign (balanced keyed half split, flipped every epoch),
  slot 2 ``astig_D``, slot 3 ``alpha105_E``; one atomic field per group (field 0).
- **poisson:** four independent count draws of the same nominal frame.

Each slot gets an independent log-uniform dose and one exact Poisson count (:func:`~dinoexplora_pilot.views.
realize_view` operations). The two unmasked EMA teacher views rotate over the six unordered slot pairs (a keyed rank
per logical key plus the epoch, so each key cycles through all pairs and every epoch is balanced). One of the two
teacher slots is masked for iBOT (alternating per visit); 30% of its geometrically eligible patch centers (A7 edge and
beam rule at the view's effective angle) are masked. No label is read.

.. code-block:: python

    sampler = V4Sampler(pop.views, "physical", seed=0, batch=32, dose_range=(3e6, 3e7), source=pop.source)
    batch = sampler.batch(0)     # batch.window (4, 32, 256, 256), batch.pairs (32, 2), batch.masks (32, 256)
"""

import hashlib
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import torch

from dinoexplora_pilot.counting import count_frame, dose_quantile
from dinoexplora_pilot.v4.common import require

PAIRS6 = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
SIGNS = ("defocus_p_B", "defocus_m_C")
ARM_VIEWS = ("physical", "poisson")
PATCH, GRID = 16, 16


def v4_rng(purpose: str, seed: int, *key: Any) -> np.random.Generator:
    """PCG64 keyed by SHA-256 of ``v4-ssl:<purpose>:<seed>:<key...>``.

    .. code-block:: python

        v4_rng("mask", 0, 3, "uuid/a2/d260", 1).choice(256, 77, replace=False)
    """
    text = ":".join(["v4-ssl", purpose, str(int(seed)), *map(str, key)])
    return np.random.default_rng(int.from_bytes(hashlib.sha256(text.encode()).digest()[:16], "little"))


def log_window_np(intensity: np.ndarray) -> np.ndarray:
    """The project's fixed log window (``views.log_window``) in float32 via torch (identical operations).

    .. code-block:: python

        w = log_window_np(noisy)
    """
    from dinoexplora_pilot.views import log_window

    return log_window(torch.from_numpy(np.ascontiguousarray(intensity, dtype=np.float32))).numpy()


def normalize(window: torch.Tensor) -> torch.Tensor:
    """Model input from windows ``(..., H, W)``: three channels with ImageNet mean/std (``views.preprocess``).

    .. code-block:: python

        x = normalize(batch.window.to("cuda"))     # (4, B, 3, 256, 256)
    """
    from dinoexplora_pilot.views import IMAGENET_MEAN, IMAGENET_STD

    mean = torch.tensor(IMAGENET_MEAN, dtype=window.dtype, device=window.device)[:, None, None]
    std = torch.tensor(IMAGENET_STD, dtype=window.dtype, device=window.device)[:, None, None]
    return (window.unsqueeze(-3) - mean) / std


def eligible_patches(alpha_eff: float) -> np.ndarray:
    """Patch centers accepted by A7's edge and beam rule at this effective angle (``v2.patch.eligible_patches``).

    .. code-block:: python

        eligible_patches(4.2).sum()
    """
    from dinoexplora_pilot.v2.patch import eligible_patches as v2_eligible

    return v2_eligible(float(alpha_eff))


@dataclass
class V4Batch:
    """One realized SSL batch.

    Attributes
    ----------
    window : torch.Tensor
        ``(4, B, H, W)`` float32 log windows of the four realized slots (original slot order).
    pairs : np.ndarray
        ``(B, 2)`` original slot IDs of the two teacher views.
    masked : np.ndarray
        ``(B,)`` 0 or 1: which teacher view (first or second of the pair) gets the masked student pass.
    masks : np.ndarray
        ``(B, 256)`` Boolean patch masks of the masked view.
    views : pd.DataFrame
        One row per (slot, position): logical ID, role, view, dose, field and realized digests.
    cursor : int
        Stream position of this batch.

    .. code-block:: python

        batch = sampler.batch(0)
    """

    window: torch.Tensor
    pairs: np.ndarray
    masked: np.ndarray
    masks: np.ndarray
    views: pd.DataFrame
    cursor: int


class V4Sampler:
    """Keyed SSL stream of one arm's view type and SSL seed (module docstring).

    Parameters
    ----------
    views : pd.DataFrame
        Training view rows (one per logical frame and role) from :mod:`dinoexplora_pilot.v4.population`.
    view_type : str
        ``physical`` or ``poisson``.
    seed, batch : int
        SSL seed and examples per update.
    dose_range : Sequence[float]
        Log-uniform dose law, incident e-/frame.
    source : Any
        Plane reader with ``plane(view) -> (clean, probe_sum)``.
    mask_ratio : float
        Share of eligible patch centers masked.

    .. code-block:: python

        sampler = V4Sampler(views, "poisson", 0, 32, (3e6, 3e7), source)
    """

    def __init__(self, views: pd.DataFrame, view_type: str, seed: int, batch: int, dose_range: Sequence[float],
                 source: Any, mask_ratio: float = 0.3) -> None:
        require(view_type in ARM_VIEWS, f"unknown view type {view_type}")
        self.view_type, self.seed, self.batch_size = view_type, int(seed), int(batch)
        self.dose_range, self.source, self.mask_ratio = tuple(float(d) for d in dose_range), source, float(mask_ratio)
        self.index: dict[str, dict[str, dict[str, Any]]] = {}
        for row in views.to_dict("records"):
            self.index.setdefault(str(row["logical_id"]), {})[str(row["role"])] = row
        self.logical_ids = sorted(self.index)
        require(len(self.logical_ids) >= 2 * self.batch_size or len(self.logical_ids) >= self.batch_size >= 2,
                "too few logical examples for one complete batch")
        self.updates_per_epoch = len(self.logical_ids) // self.batch_size
        n = len(self.logical_ids)
        # Keyed ranks: balanced signs, teacher pairs and masked slots per epoch, and a full cycle per key.
        self._sign = dict(zip(self.logical_ids, v4_rng("sign", seed).permutation(n), strict=True))
        self._pair = dict(zip(self.logical_ids, v4_rng("pair", seed).permutation(n), strict=True))
        self._mslot = dict(zip(self.logical_ids, v4_rng("masked-slot", seed).permutation(n), strict=True))
        self._order: tuple[int, list[str]] | None = None

    def order(self, epoch: int) -> list[str]:
        """The epoch's keyed permutation of the logical keys (identical for every arm of the seed).

        .. code-block:: python

            sampler.order(0)[:3]
        """
        if self._order is None or self._order[0] != epoch:
            perm = v4_rng("order", self.seed, epoch).permutation(len(self.logical_ids))
            self._order = (epoch, [self.logical_ids[i] for i in perm])
        return self._order[1]

    def items(self, cursor: int) -> tuple[int, list[str]]:
        """Epoch and logical keys of stream position ``cursor`` (complete batches only).

        .. code-block:: python

            epoch, ids = sampler.items(0)
        """
        epoch, k = divmod(int(cursor), self.updates_per_epoch)
        return epoch, self.order(epoch)[k * self.batch_size:(k + 1) * self.batch_size]

    def sign(self, lid: str, epoch: int) -> str:
        """Defocus sign of one visit.

        .. code-block:: python

            sampler.sign(lid, 2)
        """
        return SIGNS[(int(self._sign[lid]) + epoch) % 2]

    def pair(self, lid: str, epoch: int) -> tuple[int, int]:
        """Original slot IDs of the visit's two teacher views.

        .. code-block:: python

            sampler.pair(lid, 0)   # e.g. (1, 3)
        """
        return PAIRS6[(int(self._pair[lid]) + epoch) % 6]

    def masked_slot(self, lid: str, epoch: int) -> int:
        """Which teacher view (0 = first, 1 = second of the pair) gets the masked student pass.

        .. code-block:: python

            sampler.masked_slot(lid, 0)
        """
        return (int(self._mslot[lid]) + epoch) % 2

    def views_of(self, lid: str, epoch: int) -> list[dict[str, Any]]:
        """The four clean view rows of one visit, in original slot order.

        .. code-block:: python

            sampler.views_of(lid, 0)[1]["role"]
        """
        cases = self.index[lid]
        if self.view_type == "poisson":
            return [cases["baseline"]] * 4
        return [cases["baseline"], cases[self.sign(lid, epoch)], cases["astig_D"], cases["alpha105_E"]]

    def mask(self, lid: str, epoch: int, slot: int, alpha_eff: float) -> np.ndarray:
        """Boolean mask of ``round(ratio x eligible)`` eligible patch centers of one view (keyed draw).

        .. code-block:: python

            sampler.mask(lid, 0, 2, 2.0).sum()
        """
        eligible = np.flatnonzero(eligible_patches(alpha_eff))
        chosen = v4_rng("mask", self.seed, epoch, lid, slot).choice(eligible, round(self.mask_ratio * len(eligible)),
                                                                   replace=False)
        out = np.zeros(GRID * GRID, bool)
        out[chosen] = True
        return out

    def batch(self, cursor: int) -> V4Batch:
        """Read, count and window every view of stream position ``cursor``.

        .. code-block:: python

            batch = sampler.batch(17)
        """
        from dinoexplora_pilot.views import stream_rng

        epoch, ids = self.items(cursor)
        low, high = self.dose_range
        b = len(ids)
        window = np.empty((4, b, 256, 256), np.float32)
        pairs, masked, masks, rows = np.zeros((b, 2), np.int64), np.zeros(b, np.int64), np.zeros((b, 256), bool), []
        for p, lid in enumerate(ids):
            views = self.views_of(lid, epoch)
            pairs[p] = self.pair(lid, epoch)
            masked[p] = self.masked_slot(lid, epoch)
            slot_m = int(pairs[p, masked[p]])
            masks[p] = self.mask(lid, epoch, slot_m, float(views[slot_m]["semiangle_effective_mrad"]))
            for s, view in enumerate(views):
                # V1's keyed dose and count streams (occurrence 0): identical keys in every arm.
                dose = dose_quantile(low, high, stream_rng("dose", self.seed, 0, epoch, 0, lid, s).random())
                clean, probe_sum = self.source.plane(view)
                noisy = count_frame(clean, probe_sum, dose, stream_rng("counts", self.seed, 0, epoch, 0, lid, s))
                window[s, p] = log_window_np(noisy)
                rows.append({"slot": s, "position": p, "epoch": epoch, "logical_id": lid, "role": view["role"],
                             "view_id": view["view_id"], "field_sha256": view["field_sha256"],
                             "targets_sha256": view["targets_sha256"], "dose": dose,
                             "alpha_eff": float(view["semiangle_effective_mrad"]),
                             "realized_sha256": hashlib.sha256(window[s, p].tobytes()).hexdigest()})
        return V4Batch(torch.from_numpy(window), pairs, masked, masks, pd.DataFrame(rows), int(cursor))


def verify_batch(batch: V4Batch, view_type: str) -> None:
    """Same-field grouping or Poisson copies, independent noise, a valid teacher pair and non-empty masks.

    Raises
    ------
    V4Error
        On any violation (fail closed).

    .. code-block:: python

        verify_batch(sampler.batch(0), "physical")
    """
    require(torch.isfinite(batch.window).all(), "non-finite SSL window")
    for p, g in batch.views.groupby("position"):
        g = g.sort_values("slot")
        require(g.logical_id.nunique() == 1 and len(g) == 4, f"position {p}: slots of different frames")
        require(g.realized_sha256.nunique() == 4, f"position {p}: repeated realization (shared noise draw)")
        require(g.field_sha256.nunique() == 1 and g.targets_sha256.nunique() == 1,
                f"position {p}: the group mixes atomic fields or potentials")
        roles = g.role.tolist()
        if view_type == "poisson":
            require(roles == ["baseline"] * 4 and g.view_id.nunique() == 1, f"position {p}: not four nominal copies")
        else:
            require(roles[0] == "baseline" and roles[1] in SIGNS and roles[2:] == ["astig_D", "alpha105_E"],
                    f"position {p}: slot roles {roles}")
    require(all(tuple(sorted(x)) in PAIRS6 and x[0] != x[1] for x in batch.pairs.tolist()), "invalid teacher pair")
    require(batch.masks.any(axis=1).all(), "an example has no masked patch")


class StreamDataset(torch.utils.data.Dataset):
    """Batches at stream positions ``start ... start + n - 1`` for a ``DataLoader(batch_size=None)``.

    .. code-block:: python

        loader = torch.utils.data.DataLoader(StreamDataset(sampler, 700, 300), batch_size=None, num_workers=8)
    """

    def __init__(self, sampler: V4Sampler, start: int, n: int) -> None:
        self.sampler, self.start, self.n = sampler, int(start), int(n)

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> V4Batch:
        return self.sampler.batch(self.start + int(i))


def schedule_balance(sampler: V4Sampler, epochs: int) -> dict[str, Any]:
    """Counts of signs, teacher pairs and masked teacher positions over whole epochs (balance audit).

    .. code-block:: python

        schedule_balance(sampler, 6)["pairs"]
    """
    pairs, signs, masked = np.zeros(6, int), {s: 0 for s in SIGNS}, np.zeros(2, int)
    for e in range(epochs):
        for lid in sampler.logical_ids:
            pairs[PAIRS6.index(sampler.pair(lid, e))] += 1
            signs[sampler.sign(lid, e)] += 1
            masked[sampler.masked_slot(lid, e)] += 1
    return {"epochs": epochs, "pairs": pairs.tolist(), "signs": signs, "masked_first_second": masked.tolist(),
            "pair_spread": int(pairs.max() - pairs.min()), "examples_per_epoch": len(sampler.logical_ids),
            "updates_per_epoch": sampler.updates_per_epoch,
            "dropped_per_epoch": len(sampler.logical_ids) - sampler.updates_per_epoch * sampler.batch_size,
            "mask_ratio": sampler.mask_ratio, "complete_batches": True,
            "coverage_epochs_for_all_pairs": math.lcm(6, 1)}


def as_mapping(row: Mapping[str, Any]) -> dict[str, Any]:
    """A plain dict copy of a view row (for workers).

    .. code-block:: python

        as_mapping(views.iloc[0])
    """
    return dict(row)
