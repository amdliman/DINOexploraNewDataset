"""Online view sampler: four realized SSL inputs per logical training example at the trainer boundary (Stage 4).

For each SSL update the sampler takes the next logical training examples of a seeded epoch permutation and assigns
each of the four slots a clean view. It then draws an independent log-uniform dose per slot, counts the view's
linear ``dataMeas`` plane once (exact Poisson, :func:`~dinoexplora_pilot.counting.count_frame`) and applies the fixed
preprocessing once. The arms share the logical stream, the sign schedule and the slot doses:

- ``physical_fixed``: the archive quartet. Slot 0 ``baseline`` (field 0), slot 1 one defocus sign per visit (field 1),
  slot 2 ``astig_D`` (field 2), slot 3 ``alpha105_E`` (field 3).
- ``poisson_only``: four reads of the same canonical nominal frame (the slot-0 ``baseline`` view).
- ``physical_pool8`` (optional): one role-compatible candidate per slot, resampled on every visit, from a pool with at
  least two fields per role and both defocus signs on every slot-1 field.

Every draw is keyed by its stream, seed, rank, epoch, occurrence, logical ID and slot (:func:`stream_rng`). Batches
therefore replay bitwise whatever the worker count, and every visit draws afresh. Clean stacks are read whole from
bytes verified against the manifest and kept in a byte-limited LRU cache (:class:`StackCache`). Each realized view
carries a certificate computed from the model input itself. :func:`encoder_inputs` is the instrumented trainer
boundary: teacher = slots 0–1 and student = slots 0–3 of one realized tensor.

.. code-block:: python

    manifest = load_training_manifest(cfg)
    cache = StackCache(int(cfg["views"]["cache_bytes"]))
    sampler = QuartetSampler(manifest, "physical_fixed", seed=0, batch_size=32, dose_range=(3e6, 3e7), cache=cache)
    teacher, student = encoder_inputs(sampler.batch(0))   # (2, 32, 3, 256, 256), (4, 32, 3, 256, 256)
"""

import hashlib
import io
import json
import math
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import torch

from dinoexplora_pilot.audit import sha256_file
from dinoexplora_pilot.counting import count_frame, dose_quantile

N_SLOTS = 4
N_GLOBAL = 2   # teacher views: slots 0 and 1
DETECTOR = (256, 256)
SLOTS = ("0", "1", "2", "3")
SIGNS = ("defocus_p_B", "defocus_m_C")
# Role of each slot; slot 1 takes the visit's defocus sign.
SLOT_ROLES = {"0": "baseline", "2": "astig_D", "3": "alpha105_E"}
ARMS = ("poisson_only", "physical_fixed", "physical_pool8")
# One stream per kind of draw; Stage 4 uses the first five, Stage 6 the head initialization and evaluation streams.
STREAMS = ("order", "sign", "candidate", "dose", "counts", "head_init", "evaluation")
RNG_SCHEME = ("numpy.random.default_rng(int.from_bytes(SHA-256('pilot-views-v1:<stream>:<seed>:<rank>:<key...>')"
              "[:16], 'little')); keys: order (epoch), sign (), candidate/dose/counts (epoch, occurrence, logical ID, "
              "slot)")
# The project's fixed log window (as smoke.OFFSET/CEILING) and the ImageNet statistics of the DINOv3 LVD-1689M weights.
OFFSET, CEILING = 7.55e-5, 2.02
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
# Realization certificate: decoded counts must agree with one Poisson draw of the clean view at the recorded dose.
CERT_SD = 8.0                  # standard errors allowed for the mean ratio, the dispersion and the total count
RESIDUAL_TOL = 0.01            # decoded counts <= RESIDUAL_MAX_COUNT must be integers to this
RESIDUAL_MAX_COUNT = 1000.0
CHANNEL_TOL = 1.0e-6           # the three channels must decode to the same window
KEEP_BELOW = 0.99 * CEILING    # pixels this bright may clip at the ceiling, so the certificate leaves them out
MIN_RATE = 1.0                 # dispersion over pixels with expected count >= this
REQUIRED = ("logical_id", "split", "uuid", "slot", "role", "view_id", "candidate_id", "field_id",
            "nominal_alpha_mrad", "semiangle_effective_mrad", "aberrations_json", "depth_A", "depth_index", "path",
            "meas_key", "probe_key", "file_sha256", "probe_sum")
VIEW_COLUMNS = ("uuid", "role", "view_id", "candidate_id", "field_id", "nominal_alpha_mrad",
                "semiangle_effective_mrad", "aberrations_json", "depth_A", "depth_index", "path", "meas_key",
                "probe_key", "file_sha256", "probe_sum")


class ViewError(ValueError):
    """An invalid view, example or batch; the message starts with the offending logical or view ID."""


# ---------------------------------------------------------------------------------------------------------------------
# Keyed draws, preprocessing and identities
# ---------------------------------------------------------------------------------------------------------------------


def stream_rng(stream: str, seed: int, rank: int, *key: Any) -> np.random.Generator:
    """A generator for one keyed draw: independent of every other stream, key, batch layout and worker.

    Parameters
    ----------
    stream : str
        One of :data:`STREAMS`.
    seed, rank : int
        SSL seed and data-parallel rank.
    *key : Any
        The draw's key, e.g. ``(epoch, occurrence, logical_id, slot)``.

    Returns
    -------
    np.random.Generator
        PCG64 seeded from the first 16 bytes of the key's SHA-256.

    .. code-block:: python

        u = stream_rng("dose", 0, 0, 3, 0, "uuid/a2/d260", 1).random()
    """
    if stream not in STREAMS:
        raise ValueError(f"unknown stream {stream!r}; expected one of {STREAMS}")
    text = ":".join(["pilot-views-v1", stream, str(int(seed)), str(int(rank)), *map(str, key)])
    return np.random.default_rng(int.from_bytes(hashlib.sha256(text.encode()).digest()[:16], "little"))


def log_window(intensity: torch.Tensor) -> torch.Tensor:
    """The fixed window ``w = clip(log(1 + I/o) / log(1 + L/o), 0, 1)`` with ``o = 7.55e-5`` and ``L = 2.02``.

    .. code-block:: python

        w = log_window(torch.from_numpy(noisy))
    """
    return (torch.log1p(intensity / OFFSET) / math.log1p(CEILING / OFFSET)).clamp_(0.0, 1.0)


def preprocess(intensity: torch.Tensor) -> torch.Tensor:
    """The one model-input transform: log window, three identical channels, ImageNet mean and standard deviation.

    Parameters
    ----------
    intensity : torch.Tensor
        ``(..., H, W)`` linear intensities (clean or counted), float32.

    Returns
    -------
    torch.Tensor
        ``(..., 3, H, W)``, same dtype and device.

    .. code-block:: python

        x = preprocess(torch.from_numpy(clean_plane))   # clean evaluation input, (3, 256, 256)
    """
    window = log_window(intensity)
    mean = torch.tensor(IMAGENET_MEAN, dtype=window.dtype, device=window.device)[:, None, None]
    std = torch.tensor(IMAGENET_STD, dtype=window.dtype, device=window.device)[:, None, None]
    return (window.unsqueeze(-3) - mean) / std


def decode_window(x: torch.Tensor) -> np.ndarray:
    """Undo the channel normalization of model inputs ``(..., 3, H, W)``: the window of each channel, float64.

    .. code-block:: python

        w = decode_window(batch.x)[:, :, 0]   # (4, B, 256, 256)
    """
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).double()[:, None, None]
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).double()[:, None, None]
    return (x.detach().cpu().double() * std + mean).numpy()


def decode_counts(window: np.ndarray, scale: float) -> np.ndarray:
    """Counts implied by a window at count scale ``s = D / sum(P)``: ``s · o · (exp(w log(1 + L/o)) - 1)``.

    .. code-block:: python

        counts = decode_counts(decode_window(x_view)[0], scale)
    """
    return OFFSET * np.expm1(window * math.log1p(CEILING / OFFSET)) * scale


def tensor_sha256(tensor: torch.Tensor) -> str:
    """SHA-256 of a tensor's contiguous CPU bytes (the identity of one realized input).

    .. code-block:: python

        tensor_sha256(batch.x[0, 3])
    """
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def plane_sha256(plane: np.ndarray) -> str:
    """SHA-256 of a clean plane's little-endian float32 bytes (as ``physics.array_digest``).

    .. code-block:: python

        plane_sha256(clean)
    """
    return hashlib.sha256(np.ascontiguousarray(plane, dtype="<f4").tobytes()).hexdigest()


def realize_view(clean: np.ndarray, probe_sum: float, dose: float, rng: np.random.Generator
                 ) -> tuple[torch.Tensor, np.ndarray]:
    """One realized model input of a clean view: one exact Poisson count at ``dose``, then preprocessing once.

    Returns
    -------
    tuple[torch.Tensor, np.ndarray]
        The input ``(3, H, W)`` float32 and the counted linear intensity ``C / s`` (float32).

    .. code-block:: python

        x_view, noisy = realize_view(clean, probe_sum, 9.49e6, stream_rng("counts", 0, 0, 0, 0, logical, 1))
    """
    noisy = count_frame(clean, probe_sum, dose, rng)
    return preprocess(torch.from_numpy(noisy)), noisy


def certify(realized: torch.Tensor, clean: np.ndarray, scale: float, noisy: np.ndarray) -> dict[str, float]:
    """Statistics of one realized input against its clean plane, decoded back from the input itself.

    A second count draw doubles the dispersion. A second or missing log window, or a dose other than the recorded
    one, moves the decoded mean away from the expected counts and the low counts away from integers. The decoded
    statistics use pixels below ``0.99 L``, which cannot clip.

    Returns
    -------
    dict[str, float]
        ``counted_total`` (exact counts of the draw), ``expected_total`` (``s ΣI``), ``total_z``, ``channel_spread``,
        ``mean_ratio`` and ``mean_tol``, ``dispersion`` (mean ``(C - λ)² / λ`` over ``λ >= 1``) and
        ``dispersion_tol``, ``max_residual`` (decoded counts <= 1000 from the nearest integer), ``clipped_px`` and
        ``zero_px``.

    .. code-block:: python

        cert = certify(x_view, clean, dose / probe_sum, noisy)
    """
    rate = clean.astype(np.float64) * scale
    counts = np.rint(noisy.astype(np.float64) * scale)
    window = decode_window(realized)
    decoded = decode_counts(window[0], scale)
    keep = clean < KEEP_BELOW
    kept_rate = float(rate[keep].sum())
    bright = keep & (rate >= MIN_RATE)
    low = keep & (decoded <= RESIDUAL_MAX_COUNT)
    expected = float(rate.sum())
    n_bright = int(bright.sum())
    return {
        "counted_total": float(counts.sum()),
        "expected_total": expected,
        "total_z": (float(counts.sum()) - expected) / math.sqrt(expected) if expected > 0 else math.nan,
        "channel_spread": float(np.abs(window - window[0]).max()),
        "mean_ratio": float(decoded[keep].sum()) / kept_rate if kept_rate > 0 else math.nan,
        "mean_tol": CERT_SD / math.sqrt(kept_rate) if kept_rate > 0 else math.nan,
        "dispersion": float(((decoded[bright] - rate[bright]) ** 2 / rate[bright]).mean()) if n_bright else math.nan,
        "dispersion_tol": (CERT_SD * math.sqrt(float((2 + 1 / rate[bright]).sum())) / n_bright
                           if n_bright else math.nan),
        "max_residual": float(np.abs(decoded[low] - np.rint(decoded[low])).max()) if low.any() else 0.0,
        "clipped_px": int((window[0] >= 1.0).sum()),
        "zero_px": int((counts == 0).sum()),
    }


# ---------------------------------------------------------------------------------------------------------------------
# Clean stacks: verified whole reads in a byte-limited LRU cache
# ---------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Stack:
    """One clean stack: ``meas`` ``(T, H, W)`` float32 (depth first), ``thicknesses`` in Å and its own probe sum."""

    meas: np.ndarray
    thicknesses: np.ndarray
    probe_sum: float


def _who(view: Mapping[str, Any]) -> str:
    return f"{view['view_id']} (candidate {view['candidate_id']})"


def load_stack(view: Mapping[str, Any]) -> Stack:
    """Read a view's clean stack whole from bytes whose SHA-256 equals the manifest, then validate it.

    The archive stores ``dataMeas`` contiguously with depth last, so one whole read is faster than a strided plane.

    Raises
    ------
    ViewError
        Naming the view if the file is unreadable or its bytes differ from the manifest, a shape or depth axis is
        wrong, ``dataMeas`` is not finite and nonnegative, or the probe is not finite and nonnegative with the
        manifest's positive sum.

    .. code-block:: python

        stack = load_stack(view)
    """
    path = Path(view["path"])
    try:
        data = path.read_bytes()
    except OSError as error:
        raise ViewError(f"{_who(view)}: cannot read {path}: {error}") from error
    digest = hashlib.sha256(data).hexdigest()
    if digest != view["file_sha256"]:
        raise ViewError(f"{_who(view)}: {path} SHA-256 {digest[:16]}… differs from the manifest "
                        f"{str(view['file_sha256'])[:16]}…")
    with h5py.File(io.BytesIO(data), "r") as f:
        meas = f[view["meas_key"]][()]
        probe = f[view["probe_key"]][()]
        thicknesses = np.asarray(f["thicknesses"][()]).astype(np.int64)
    if meas.ndim != 3 or meas.shape[:2] != DETECTOR or meas.shape[2] != len(thicknesses) or probe.shape != DETECTOR:
        raise ViewError(f"{_who(view)}: {view['meas_key']} {meas.shape}, {view['probe_key']} {probe.shape} and "
                        f"{len(thicknesses)} thicknesses do not form a {DETECTOR} detector stack")
    if not (np.isfinite(meas).all() and (meas >= 0).all()):
        raise ViewError(f"{_who(view)}: {view['meas_key']} in {path} is not finite and nonnegative")
    probe_sum = float(probe.sum(dtype=np.float64))
    if not (np.isfinite(probe).all() and (probe >= 0).all() and probe_sum > 0):
        raise ViewError(f"{_who(view)}: {view['probe_key']} in {path} is not finite and nonnegative with a positive sum")
    # The incident calibration must come from this view's own file, as recorded in the manifest.
    if probe_sum != float(view["probe_sum"]):
        raise ViewError(f"{_who(view)}: probe sum {probe_sum!r} in {path} differs from the manifest "
                        f"{float(view['probe_sum'])!r}")
    return Stack(np.ascontiguousarray(np.moveaxis(meas.astype(np.float32, copy=False), -1, 0)), thicknesses,
                 probe_sum)


class StackCache:
    """Least-recently-used clean stacks, bounded by bytes (one cache per process or loader worker).

    The newest stack is always kept, so a cap below one stack still works, with a read for every new stack.

    .. code-block:: python

        cache = StackCache(2_500_000_000)
        clean, probe_sum = cache.plane(view)
    """

    def __init__(self, max_bytes: int) -> None:
        self.max_bytes = int(max_bytes)
        self._stacks: OrderedDict[tuple[str, str], Stack] = OrderedDict()
        self.bytes = 0
        self.hits = self.misses = self.evictions = 0

    def stack(self, view: Mapping[str, Any]) -> Stack:
        """The view's verified stack, from the cache or read now.

        .. code-block:: python

            stack = cache.stack(view)
        """
        key = (str(view["path"]), str(view["file_sha256"]))
        if key in self._stacks:
            self.hits += 1
            self._stacks.move_to_end(key)
            return self._stacks[key]
        self.misses += 1
        stack = load_stack(view)
        self._stacks[key] = stack
        self.bytes += stack.meas.nbytes
        while self.bytes > self.max_bytes and len(self._stacks) > 1:
            _, old = self._stacks.popitem(last=False)
            self.bytes -= old.meas.nbytes
            self.evictions += 1
        return stack

    def plane(self, view: Mapping[str, Any]) -> tuple[np.ndarray, float]:
        """The view's clean linear plane ``(H, W)`` and its own probe sum, after checking the physical depth.

        Raises
        ------
        ViewError
            If the depth index does not hold the view's depth, or the plane has no intensity.

        .. code-block:: python

            clean, probe_sum = cache.plane(view)
        """
        stack = self.stack(view)
        index, depth = int(view["depth_index"]), int(view["depth_A"])
        if not 0 <= index < len(stack.thicknesses) or int(stack.thicknesses[index]) != depth:
            found = int(stack.thicknesses[index]) if 0 <= index < len(stack.thicknesses) else None
            raise ViewError(f"{_who(view)}: depth index {index} holds {found} Å in {view['path']}, not {depth} Å")
        plane = stack.meas[index]
        if not plane.sum(dtype=np.float64) > 0:
            raise ViewError(f"{_who(view)}: the clean plane at {depth} Å has no intensity")
        return plane, stack.probe_sum

    def info(self) -> dict[str, int]:
        """Stacks, bytes, cap, hits, misses and evictions so far.

        .. code-block:: python

            print(cache.info())
        """
        return {"stacks": len(self._stacks), "bytes": self.bytes, "max_bytes": self.max_bytes, "hits": self.hits,
                "misses": self.misses, "evictions": self.evictions}


# ---------------------------------------------------------------------------------------------------------------------
# The sampler
# ---------------------------------------------------------------------------------------------------------------------


def load_training_manifest(cfg: Mapping[str, Any]) -> pd.DataFrame:
    """The training rows of the verified Stage 3 clean manifest, after checking its SHA-256 against the config.

    Raises
    ------
    ValueError
        If the manifest's bytes differ from ``views.clean_manifest_sha256``.

    .. code-block:: python

        manifest = load_training_manifest(cfg)   # 7,875 views: 1,575 logical keys x 5 role/optics stacks
    """
    path = Path(cfg["paths"]["pilot"]) / cfg["generation"]["pilot"]["root_name"] / "manifest.parquet"
    digest = sha256_file(path)
    if digest != cfg["views"]["clean_manifest_sha256"]:
        raise ValueError(f"{path}: SHA-256 {digest} differs from the verified clean manifest "
                         f"{cfg['views']['clean_manifest_sha256']}")
    manifest = pd.read_parquet(path)
    return manifest[manifest["split"] == "train"].reset_index(drop=True)


def visit_items(logical_ids: Sequence[str], epoch: int, occurrence: int = 0) -> pd.DataFrame:
    """Off-schedule items for chosen logical keys: the same keyed draws as that epoch's scheduled visit.

    .. code-block:: python

        batch = sampler.realize(sampler.plan(visit_items(["uuid/a2/d260"], epoch=0)))
    """
    return pd.DataFrame({"step": -1, "epoch": int(epoch), "position": range(len(logical_ids)),
                         "occurrence": int(occurrence), "logical_id": list(logical_ids)})


def _check_example(logical_id: str, cases: Mapping[tuple[str, str], list[dict[str, Any]]], arm: str) -> None:
    """Refuse a logical key whose slot/role candidates do not support ``arm``."""
    if arm == "poisson_only":
        canonical = cases.get(("0", "baseline"), [])
        if len(canonical) != 1:
            raise ViewError(f"{logical_id}: poisson_only needs exactly one slot-0 baseline view, found {len(canonical)}")
        return
    expected = {("0", "baseline"), ("1", SIGNS[0]), ("1", SIGNS[1]), ("2", "astig_D"), ("3", "alpha105_E")}
    if set(cases) != expected:
        raise ViewError(f"{logical_id}: slot/role cases {sorted(cases)} differ from {sorted(expected)}")
    counts = {f"{slot}/{role}": len(rows) for (slot, role), rows in sorted(cases.items())}
    if arm == "physical_fixed" and any(n != 1 for n in counts.values()):
        raise ViewError(f"{logical_id}: physical_fixed needs one candidate per slot and role, found {counts}")
    if arm == "physical_pool8" and any(n < 2 for n in counts.values()):
        raise ViewError(f"{logical_id}: physical_pool8 needs at least two candidates per slot and role, found {counts}")
    fields = {slot: {r["field_id"] for (s, _), rows in cases.items() if s == slot for r in rows} for slot in SLOTS}
    signed = [{r["field_id"] for r in cases[("1", sign)]} for sign in SIGNS]
    if signed[0] != signed[1]:
        raise ViewError(f"{logical_id}: every slot-1 field needs both defocus signs, found {signed}")
    for i, a in enumerate(SLOTS):
        for b in SLOTS[i + 1:]:
            if fields[a] & fields[b]:
                raise ViewError(f"{logical_id}: field {sorted(fields[a] & fields[b])} serves slots {a} and {b}")


def build_index(rows: pd.DataFrame, arm: str) -> dict[str, dict[tuple[str, str], list[dict[str, Any]]]]:
    """Index training rows by logical key and (slot, role), checking each key's structure for ``arm``.

    Raises
    ------
    ViewError
        Naming the view or logical key: duplicate view IDs, rows of one key with different specimen, α or depth, or
        slot/role/field structure that the arm cannot use.

    .. code-block:: python

        index = build_index(manifest, "physical_fixed")
        index["uuid/a2/d260"][("1", "defocus_p_B")]
    """
    duplicated = rows.loc[rows["view_id"].duplicated(), "view_id"]
    if len(duplicated):
        raise ViewError(f"{duplicated.iloc[0]}: view ID listed more than once")
    distinct = rows.groupby("logical_id")[["uuid", "nominal_alpha_mrad", "depth_A", "depth_index"]].nunique()
    mixed = distinct[(distinct > 1).any(axis=1)]
    if len(mixed):
        raise ViewError(f"{mixed.index[0]}: views disagree on specimen, nominal α or depth")
    index: dict[str, dict[tuple[str, str], list[dict[str, Any]]]] = {}
    for record in rows.to_dict("records"):
        cases = index.setdefault(str(record["logical_id"]), {})
        cases.setdefault((str(record["slot"]), str(record["role"])), []).append(record)
    for logical_id, cases in index.items():
        for candidates in cases.values():
            candidates.sort(key=lambda r: r["candidate_id"])
        _check_example(logical_id, cases, arm)
    return index


@dataclass
class QuartetBatch:
    """One realized SSL batch: ``x`` ``(4, B, 3, 256, 256)`` and one ``views`` row per (slot, position), slot-major."""

    arm: str
    x: torch.Tensor
    views: pd.DataFrame


class QuartetSampler:
    """Logical order, sign schedule, slot assignment, doses and realized inputs of one arm and SSL seed.

    Parameters
    ----------
    manifest : pd.DataFrame
        Clean manifest rows; only ``split == "train"`` rows are used.
    arm : str
        ``poisson_only``, ``physical_fixed`` or ``physical_pool8``.
    seed : int
        SSL seed of all keyed streams.
    batch_size : int
        Logical examples per update (at least 2).
    dose_range : Sequence[float]
        ``(low, high)`` incident electrons per frame of the log-uniform dose law.
    cache : StackCache
        Clean stacks of this process.
    rank : int
        Data-parallel rank (0 in this pilot).

    .. code-block:: python

        sampler = QuartetSampler(manifest, "poisson_only", 0, 32, (3e6, 3e7), StackCache(2_500_000_000))
        batch = sampler.batch(49)   # the 7-example tail of epoch 0
    """

    def __init__(self, manifest: pd.DataFrame, arm: str, seed: int, batch_size: int, dose_range: Sequence[float],
                 cache: StackCache, rank: int = 0) -> None:
        if arm not in ARMS:
            raise ValueError(f"unknown arm {arm!r}; expected one of {ARMS}")
        low, high = (float(d) for d in dose_range)
        if not (0 < low < high and math.isfinite(high)):
            raise ValueError(f"dose range {dose_range} must be positive, finite and increasing")
        if int(batch_size) < 2:
            raise ValueError("KoLeo needs at least two logical examples per batch")
        missing = [c for c in REQUIRED if c not in manifest.columns]
        if missing:
            raise ValueError(f"manifest lacks columns {missing}")
        self.arm, self.seed, self.rank, self.batch_size = arm, int(seed), int(rank), int(batch_size)
        self.dose_range, self.cache = (low, high), cache
        self._index = build_index(manifest[manifest["split"] == "train"], arm)
        self.logical_ids = sorted(self._index)
        if len(self.logical_ids) < 2:
            raise ViewError(f"{self.logical_ids}: SSL needs at least two logical training examples")
        self.updates_per_epoch = math.ceil(len(self.logical_ids) / self.batch_size)
        # A keyed random half split of the logical keys, flipped every visit: balanced signs per epoch and per key.
        permutation = stream_rng("sign", self.seed, self.rank).permutation(len(self.logical_ids))
        self._sign_rank = {self.logical_ids[i]: position for position, i in enumerate(permutation)}
        self._order_epoch: int | None = None
        self._order: list[str] = []

    # Logical stream and assignments (no array reads) ------------------------------------------------------------------

    def order(self, epoch: int) -> list[str]:
        """The epoch's permutation of the logical keys (identical for every arm at one seed).

        .. code-block:: python

            first = sampler.order(0)[0]
        """
        if epoch != self._order_epoch:
            permutation = stream_rng("order", self.seed, self.rank, int(epoch)).permutation(len(self.logical_ids))
            self._order = [self.logical_ids[i] for i in permutation]
            self._order_epoch = int(epoch)
        return self._order

    def items(self, step: int) -> pd.DataFrame:
        """The logical examples of SSL update ``step``: its slice of the epoch permutation.

        A singleton tail is paired with the epoch's first example as a second visit (``occurrence`` 1), so every
        batch holds at least two distinct examples.

        .. code-block:: python

            sampler.items(0)[["position", "logical_id"]]
        """
        if int(step) < 0:
            raise ValueError(f"SSL update index must be nonnegative, not {step}")
        epoch, batch = divmod(int(step), self.updates_per_epoch)
        order = self.order(epoch)
        chosen = order[batch * self.batch_size:(batch + 1) * self.batch_size]
        occurrence = [0] * len(chosen)
        if len(chosen) == 1:
            chosen, occurrence = [*chosen, order[0]], [0, 1]
        return pd.DataFrame({"step": int(step), "epoch": epoch, "position": range(len(chosen)),
                             "occurrence": occurrence, "logical_id": chosen})

    def sign(self, logical_id: str, epoch: int, occurrence: int = 0) -> str:
        """The slot-1 defocus sign of one visit (recorded by every arm, used by the physical arms).

        .. code-block:: python

            sampler.sign("uuid/a2/d260", epoch=1)
        """
        return SIGNS[(self._sign_rank[logical_id] + int(epoch) + int(occurrence)) % 2]

    def assign(self, logical_id: str, epoch: int, occurrence: int = 0) -> tuple[str, list[dict[str, Any]]]:
        """The visit's sign and the four clean views in slot order.

        .. code-block:: python

            sign, views = sampler.assign("uuid/a2/d260", epoch=0)
        """
        if logical_id not in self._index:
            raise ViewError(f"{logical_id}: not a logical training example of this sampler")
        cases, sign = self._index[logical_id], self.sign(logical_id, epoch, occurrence)
        if self.arm == "poisson_only":
            return sign, [cases[("0", "baseline")][0]] * N_SLOTS
        views = []
        for slot in SLOTS:
            candidates = cases[(slot, sign if slot == "1" else SLOT_ROLES[slot])]
            pick = 0
            if len(candidates) > 1:
                pick = int(stream_rng("candidate", self.seed, self.rank, epoch, occurrence, logical_id, slot)
                           .integers(len(candidates)))
            views.append(candidates[pick])
        return sign, views

    def plan(self, items: pd.DataFrame) -> pd.DataFrame:
        """Assigned views and doses of ``items``, one row per (slot, position), slot-major; no arrays are read.

        .. code-block:: python

            doses = sampler.plan(sampler.items(0))["dose"]
        """
        low, high = self.dose_range
        records = []
        for item in items.to_dict("records"):
            sign, views = self.assign(item["logical_id"], item["epoch"], item["occurrence"])
            for slot, view in enumerate(views):
                key = (item["epoch"], item["occurrence"], item["logical_id"], slot)
                u = stream_rng("dose", self.seed, self.rank, *key).random()
                records.append({**item, "arm": self.arm, "seed": self.seed, "slot": slot, "sign": sign,
                                "view_slot": str(view["slot"]), **{c: view[c] for c in VIEW_COLUMNS},
                                "dose": dose_quantile(low, high, u)})
        plan = pd.DataFrame(records)
        return plan.sort_values(["slot", "position"], kind="stable").reset_index(drop=True)

    # Realization ------------------------------------------------------------------------------------------------------

    def realize(self, plan: pd.DataFrame) -> QuartetBatch:
        """Read, count and preprocess every planned view once; record identities and certificates.

        Raises
        ------
        ViewError
            Naming the view on an invalid stack, depth, dose or probe sum (see :class:`StackCache`).

        .. code-block:: python

            batch = sampler.realize(sampler.plan(sampler.items(0)))
        """
        n_positions = int(plan["position"].max()) + 1
        grid = sorted(zip(plan["slot"], plan["position"], strict=True))
        if grid != [(s, p) for s in range(N_SLOTS) for p in range(n_positions)]:
            raise ViewError(f"{plan['logical_id'].unique()[:4]}: plan rows do not form a {N_SLOTS} x {n_positions} grid")
        x = torch.empty((N_SLOTS, n_positions, 3, *DETECTOR), dtype=torch.float32)
        extra = []
        for row in plan.to_dict("records"):
            slot, position = int(row["slot"]), int(row["position"])
            where = f"{row['view_id']} (logical {row['logical_id']}, slot {slot})"
            clean, probe_sum = self.cache.plane(row)
            rng = stream_rng("counts", self.seed, self.rank, row["epoch"], row["occurrence"], row["logical_id"], slot)
            try:
                realized, noisy = realize_view(clean, probe_sum, float(row["dose"]), rng)
            except ValueError as error:
                raise ViewError(f"{where}: {error}") from error
            if tuple(realized.shape) != (3, *DETECTOR) or realized.dtype != torch.float32:
                raise ViewError(f"{where}: realized input {tuple(realized.shape)} {realized.dtype}, expected "
                                f"(3, {DETECTOR[0]}, {DETECTOR[1]}) float32")
            x[slot, position] = realized
            scale = float(row["dose"]) / probe_sum
            extra.append({"probe_sum_file": probe_sum, "scale": scale, "clean_sha256": plane_sha256(clean),
                          "realized_sha256": tensor_sha256(x[slot, position]),
                          **certify(x[slot, position], clean, scale, noisy)})
        return QuartetBatch(self.arm, x, pd.concat([plan.reset_index(drop=True), pd.DataFrame(extra)], axis=1))

    def batch(self, step: int) -> QuartetBatch:
        """The realized batch of SSL update ``step``.

        .. code-block:: python

            batch = sampler.batch(0)
        """
        return self.realize(self.plan(self.items(step)))

    def fingerprint(self) -> dict[str, Any]:
        """The sampler settings that matched arms must share (and the arm, which they must not).

        .. code-block:: python

            assert physical.fingerprint()["logical_ids_sha256"] == noise.fingerprint()["logical_ids_sha256"]
        """
        tail = len(self.logical_ids) % self.batch_size
        return {
            "arm": self.arm, "seed": self.seed, "rank": self.rank, "world_size": 1, "batch_size": self.batch_size,
            "logical_examples": len(self.logical_ids),
            "logical_ids_sha256": hashlib.sha256(json.dumps(self.logical_ids).encode()).hexdigest(),
            "updates_per_epoch": self.updates_per_epoch, "last_batch_size": max(2, tail) if tail else self.batch_size,
            "tail": "include; a singleton tail adds the epoch's first example as occurrence 1",
            "sign_schedule": "keyed half split of the logical keys (stream sign), flipped every epoch and occurrence",
            "dose_range": list(self.dose_range), "dose_law": "log-uniform, one independent draw per slot and visit",
            "count_sampler": f"numpy {np.__version__} Generator.poisson via counting.count_frame (float64 -> float32)",
            "rng": RNG_SCHEME,
            "preprocess": {"offset": OFFSET, "ceiling": CEILING, "mean": list(IMAGENET_MEAN), "std": list(IMAGENET_STD)},
        }


class StepDataset(torch.utils.data.Dataset):
    """Whole SSL batches indexed by update, for a ``DataLoader(..., batch_size=None)``: ``dataset[t] = batch(t)``.

    .. code-block:: python

        loader = torch.utils.data.DataLoader(StepDataset(sampler, 500), batch_size=None, num_workers=8)
    """

    def __init__(self, sampler: QuartetSampler, n_steps: int) -> None:
        self.sampler, self.n_steps = sampler, int(n_steps)

    def __len__(self) -> int:
        return self.n_steps

    def __getitem__(self, step: int) -> QuartetBatch:
        return self.sampler.batch(int(step))


# ---------------------------------------------------------------------------------------------------------------------
# The trainer boundary
# ---------------------------------------------------------------------------------------------------------------------


def _certificate_problem(row: Mapping[str, Any]) -> str:
    """Why a realized view is not one count draw plus one transform of its clean view ('' when it is)."""
    checks = {
        "channels decode to different windows": row["channel_spread"] <= CHANNEL_TOL,
        f"decoded counts / expected = {row['mean_ratio']:.6g}": abs(row["mean_ratio"] - 1) <= row["mean_tol"],
        f"dispersion {row['dispersion']:.4g} (1 for one Poisson draw)":
            abs(row["dispersion"] - 1) <= row["dispersion_tol"],
        f"low decoded counts off integers by {row['max_residual']:.3g}": row["max_residual"] <= RESIDUAL_TOL,
        f"total count z = {row['total_z']:.3g}": abs(row["total_z"]) <= CERT_SD,
    }
    # NaN statistics fail as well: every comparison above is False for NaN.
    return "; ".join(message for message, ok in checks.items() if not ok)


def _example_problem(arm: str, rows: pd.DataFrame) -> str:
    """Why one example's four slots are not the arm's assigned inputs ('' when they are)."""
    distinct = {c: rows[c].nunique() for c in ("view_id", "field_id", "clean_sha256", "realized_sha256")}
    if rows[["logical_id", "uuid", "nominal_alpha_mrad", "depth_A"]].drop_duplicates().shape[0] != 1:
        return "slots belong to different logical keys"
    if arm == "poisson_only":
        if not (distinct["view_id"] == distinct["clean_sha256"] == 1 and (rows["role"] == "baseline").all()):
            return f"poisson_only needs four reads of one baseline view, found {distinct}"
        if distinct["realized_sha256"] != N_SLOTS:
            return "poisson_only slots repeat a realized tensor (a shared count draw)"
        return ""
    roles = rows.sort_values("slot")["role"].tolist()
    if roles[0] != "baseline" or roles[1] not in SIGNS or roles[2:] != ["astig_D", "alpha105_E"]:
        return f"slot roles {roles} differ from baseline, a defocus sign, astig_D, alpha105_E"
    if any(n != N_SLOTS for n in distinct.values()):
        return f"physical slots must have four distinct views, fields, clean planes and realized tensors, found {distinct}"
    return ""


def verify_batch(batch: QuartetBatch) -> None:
    """Check that each realized input is the recorded one and is one count draw plus one transform of its view.

    Raises
    ------
    ViewError
        Naming the view or logical key: a non-finite input, a tensor that changed after sampling, a failed
        certificate, or an example whose slots are not the arm's assigned inputs.

    .. code-block:: python

        verify_batch(sampler.batch(0))
    """
    x, views = batch.x, batch.views
    if len(views) != x.shape[0] * x.shape[1]:
        raise ViewError(f"trainer boundary: {len(views)} view rows for a {tuple(x.shape[:2])} batch")
    if not torch.isfinite(x).all():
        raise ViewError(f"{views['logical_id'].unique()[:4]}: non-finite model input")
    for row in views.to_dict("records"):
        where = f"{row['view_id']} (logical {row['logical_id']}, slot {row['slot']})"
        if tensor_sha256(x[row["slot"], row["position"]]) != row["realized_sha256"]:
            raise ViewError(f"{where}: realized tensor changed after sampling (a second noise draw or transform?)")
        problem = _certificate_problem(row)
        if problem:
            raise ViewError(f"{where}: not one count draw plus one transform of its clean view: {problem}")
    for position, rows in views.groupby("position"):
        problem = _example_problem(batch.arm, rows)
        if problem:
            raise ViewError(f"{rows['logical_id'].iloc[0]} (batch position {position}, {batch.arm}): {problem}")


def encoder_inputs(batch: QuartetBatch, verify: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """The trainer boundary: teacher globals = slots 0–1 and student views = slots 0–3 of the same tensor.

    Parameters
    ----------
    batch : QuartetBatch
        One realized batch.
    verify : bool
        Also run :func:`verify_batch` (per-view hashes, certificates and slot identities).

    Returns
    -------
    tuple[torch.Tensor, torch.Tensor]
        ``x[:2]`` and ``x[:4]``: views of one storage, so both encoders receive the same realized global tensors.

    Raises
    ------
    ViewError
        If ``x`` is not ``(4, B, 3, 256, 256)`` float32, or verification fails.

    .. code-block:: python

        teacher, student = encoder_inputs(batch)
    """
    x = batch.x
    if x.ndim != 5 or x.shape[0] != N_SLOTS or tuple(x.shape[2:]) != (3, *DETECTOR) or x.dtype != torch.float32:
        raise ViewError(f"trainer boundary: expected (4, B, 3, {DETECTOR[0]}, {DETECTOR[1]}) float32, got "
                        f"{tuple(x.shape)} {x.dtype}")
    if verify:
        verify_batch(batch)
    teacher, student = x[:N_GLOBAL], x[:N_SLOTS]
    # Both encoders read the global slots from one storage: no second draw or transform can separate them.
    if teacher.data_ptr() != student.data_ptr() or not torch.equal(teacher, student[:N_GLOBAL]):
        raise ViewError("trainer boundary: teacher and student global views are not the same realized tensors")
    return teacher, student
