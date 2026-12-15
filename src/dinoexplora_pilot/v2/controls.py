"""Image-only and content controls in detector coordinates, scored with V1's decoder and matchers (CPU, no torch).

- :func:`hybrid_response`: the calibrated vacuum-probe template. In float64, ``C = FFT(meas) * conj(FFT(ifftshift(P /
  sum P)))`` and ``response = real(IFFT(C / max(|C|, tiny)**0.15))`` (hybrid correlation, power 0.85); zero Fourier
  coefficients stay zero. :func:`template_scores` maps it to the decoder's ``[0, 1]`` with ``0.5 + atan(r)/pi``.
- Candidate lists of a shared map (:func:`shared_map_lists`, the mean training heatmap), of injected reference
  coordinates (:func:`oracle_lists`) and of ideal Gaussian targets (:func:`ideal_lists`).
- :func:`derangement` and :func:`donor_frames`: the wrong-frame control, one keyed cyclic family derangement per split.
- :func:`score_lists`, :func:`evaluation_tables` and :func:`summarize`: V1 ``score_frame``/``export_tables`` with the
  float64 candidate scores kept, and every metric plus P@k and top-k recall by I_G bin.

Coordinates are detector pixels ``(row, col)``; FFT index 0 is the probe center (pixel 128, 128) after ``ifftshift``.

.. code-block:: python

    stack = read_stack(row)
    meas, pots = stack.planes(row)
    found = candidates(template_scores(hybrid_response(meas, stack.probe)), geometric_mask(alpha_eff), settings)
"""

import hashlib
import io
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from dinoexplora_pilot.detection import (
    DetectionSettings,
    FrameScore,
    candidates,
    export_tables,
    metrics_from_tables,
    ranked_ap,
    score_frame,
)
from dinoexplora_pilot.labels import Labels, PairingError
from dinoexplora_pilot.physics import array_digest
from dinoexplora_pilot.probe_targets import geometric_mask, supervision
from dinoexplora_pilot.v2.common import keyed_rank
from dinoexplora_pilot.v2.metrics import precision_at_k

MAGNITUDE_EXPONENT = 0.15   # hybrid correlation with power 0.85


# ---------------------------------------------------------------------------------------------------------------------
# Verified stack reads
# ---------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class FrameStack:
    """One stack file read whole from bytes whose SHA-256 equals the frame table.

    ``meas`` and ``pots`` keep the file's ``(H, W, T)`` layout (depth last); ``probe`` is the file's own ``dataProbe``.

    .. code-block:: python

        meas, pots = read_stack(row).planes(row)
    """

    path: str
    meas: np.ndarray
    pots: np.ndarray
    probe: np.ndarray
    thicknesses: np.ndarray
    qx: np.ndarray
    qy: np.ndarray

    def planes(self, row: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        """``dataMeas[:, :, t]`` and ``dataPots[:, :, t]`` of a frame, after checking index ``t`` holds its depth.

        Raises
        ------
        PairingError
            If the depth index is out of range or holds another thickness.

        .. code-block:: python

            meas, pots = stack.planes(row)
        """
        t, depth = int(row["depth_index"]), int(row["depth_A"])
        if not 0 <= t < len(self.thicknesses) or int(self.thicknesses[t]) != depth:
            found = int(self.thicknesses[t]) if 0 <= t < len(self.thicknesses) else None
            raise PairingError(f"{row['frame_id']}: depth index {t} holds {found} A in {self.path}, not {depth} A")
        return self.meas[:, :, t], self.pots[:, :, t]


def read_stack(row: Mapping[str, Any]) -> FrameStack:
    """Read a frame's stack file and prove it is the frame's file, target stack and vacuum probe.

    Raises
    ------
    PairingError
        If the file bytes, the ``dataPots`` digest or the probe sum differ from the frame table.

    .. code-block:: python

        stack = read_stack(frames.iloc[0])
    """
    path = Path(row["path"])
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != row["file_sha256"]:
        raise PairingError(f"{row['frame_id']}: {path} SHA-256 {digest[:16]} differs from "
                           f"{str(row['file_sha256'])[:16]}")
    with h5py.File(io.BytesIO(data), "r") as f:
        meas, pots = f[row["meas_key"]][()], f[row["target_key"]][()]
        probe = f[row["probe_key"]][()]
        thicknesses = np.asarray(f["thicknesses"][()]).astype(np.int64)
        qx, qy = np.asarray(f["qx"][()]).ravel(), np.asarray(f["qy"][()]).ravel()
    if array_digest(pots) != row["targets_sha256"]:
        raise PairingError(f"{row['frame_id']}: {path}:{row['target_key']} is not target {row['targets_sha256'][:16]}")
    if float(probe.sum(dtype=np.float64)) != float(row["probe_sum"]):
        raise PairingError(f"{row['frame_id']}: probe sum {probe.sum(dtype=np.float64)!r} differs from "
                           f"{float(row['probe_sum'])!r}")
    return FrameStack(str(path), meas, pots, probe, thicknesses, qx, qy)


class StackReader:
    """Verified stacks with a one-file cache: frames sorted by ID visit each (specimen, angle) stack once.

    .. code-block:: python

        reader = StackReader()
        meas, pots = reader(row).planes(row)
    """

    def __init__(self) -> None:
        self._key: tuple[str, str] | None = None
        self._stack: FrameStack | None = None
        self.reads = 0

    def __call__(self, row: Mapping[str, Any]) -> FrameStack:
        key = (str(row["path"]), str(row["file_sha256"]))
        if key != self._key or self._stack is None:
            self._stack, self._key = read_stack(row), key
            self.reads += 1
        return self._stack


# ---------------------------------------------------------------------------------------------------------------------
# The calibrated vacuum-probe template
# ---------------------------------------------------------------------------------------------------------------------


def hybrid_response(meas: np.ndarray, probe: np.ndarray, exponent: float = MAGNITUDE_EXPONENT) -> np.ndarray:
    """Hybrid correlation of a linear frame with its own centered vacuum probe, in float64.

    Parameters
    ----------
    meas : np.ndarray
        Linear ``dataMeas[:, :, t]`` ``(H, W)``.
    probe : np.ndarray
        The same view's ``dataProbe``, centered on the detector center (index ``H // 2, W // 2``).
    exponent : float
        Magnitude exponent of the normalization: 0.15 is hybrid correlation with power 0.85.

    Returns
    -------
    np.ndarray
        The real response ``(H, W)``; its maxima sit at disk centers (detector pixels).

    .. code-block:: python

        response = hybrid_response(meas, stack.probe)
    """
    # The probe's center moves to FFT index 0, so a disk centered at pixel p correlates to a peak at p.
    kernel = np.fft.ifftshift(probe.astype(np.float64) / probe.sum(dtype=np.float64))
    c = np.fft.fft2(meas.astype(np.float64)) * np.conj(np.fft.fft2(kernel))
    # A zero coefficient contributes zero: 0 / tiny**exponent.
    return np.fft.ifft2(c / np.maximum(np.abs(c), np.finfo(np.float64).tiny) ** exponent).real


def template_scores(response: np.ndarray) -> np.ndarray:
    """The single monotone map ``0.5 + atan(response)/pi`` into the decoder's ``[0, 1]`` (a ranking transform).

    .. code-block:: python

        heatmap = template_scores(hybrid_response(meas, probe))
    """
    return 0.5 + np.arctan(response) / np.pi


def template_lists(frames: pd.DataFrame, reader: StackReader, decode: DetectionSettings,
                   exponent: float = MAGNITUDE_EXPONENT) -> dict[str, np.ndarray]:
    """Every eligible post-NMS template candidate ``(row, col, score)`` of each frame, at its effective-alpha geometry.

    .. code-block:: python

        found = template_lists(val_frames, StackReader(), settings)
    """
    out = {}
    for row in frames.to_dict("records"):
        stack = reader(row)
        meas, _ = stack.planes(row)
        heatmap = template_scores(hybrid_response(meas, stack.probe, exponent))
        out[row["frame_id"]] = candidates(heatmap, geometric_mask(float(row["alpha_eff_mrad"])), decode)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Candidate lists of the other controls
# ---------------------------------------------------------------------------------------------------------------------


def shared_map_lists(heatmap: np.ndarray, frames: pd.DataFrame, decode: DetectionSettings) -> dict[str, np.ndarray]:
    """Candidates of one map shared by every frame (a content-free prior), decoded once per effective alpha.

    .. code-block:: python

        found = shared_map_lists(np.load(run / "baseline" / "mean_map.npy"), val_frames, settings)
    """
    decoded = {a: candidates(heatmap, geometric_mask(a), decode) for a in sorted(set(frames["alpha_eff_mrad"]))}
    return {f: decoded[a] for f, a in zip(frames["frame_id"], frames["alpha_eff_mrad"], strict=True)}


def oracle_lists(references: Mapping[str, pd.DataFrame], rounded: bool = False) -> dict[str, np.ndarray]:
    """The exact coordinate oracle: each frame's reference coordinates injected as candidates, all at score >= 0.5.

    Scores ``1 - (i + 1) / (2 (n + 1))`` are distinct and descending in reference order. ``rounded`` injects the
    nearest detector pixels (``np.rint``) instead of the subpixel centers.

    .. code-block:: python

        found = oracle_lists(references)
    """
    out = {}
    for frame_id, refs in references.items():
        rc = refs[["row", "col"]].to_numpy(np.float64)
        n = len(rc)
        scores = 1.0 - (np.arange(n) + 1.0) / (2.0 * (n + 1.0))
        out[frame_id] = np.column_stack([np.rint(rc) if rounded else rc, scores]).reshape(n, 3)
    return out


def ideal_lists(frames: pd.DataFrame, labels: Mapping[str, Labels], decode: DetectionSettings
                ) -> dict[str, np.ndarray]:
    """Candidates decoded from each frame's ideal Gaussian training target (``probe_targets.supervision``).

    The decoder sees the target exactly as a perfect detector would output it: the ceiling of sampling, decoding and
    suppression at the real label density.

    .. code-block:: python

        found = ideal_lists(val_frames, inputs.labels, settings)
    """
    out = {}
    for row in frames[["frame_id", "alpha_eff_mrad"]].itertuples(index=False):
        heatmap, _ = supervision(labels[row.frame_id])
        out[row.frame_id] = candidates(heatmap, geometric_mask(float(row.alpha_eff_mrad)), decode)
    return out


def table_lists(table: pd.DataFrame) -> dict[str, np.ndarray]:
    """Candidate lists ``(row, col, score)`` in rank order from an exported ``candidates`` table.

    .. code-block:: python

        found = table_lists(pq.read_table(directory / "candidates.parquet").to_pandas())
    """
    table = table.sort_values(["frame_id", "rank"], kind="stable")
    values = table[["row", "col", "score"]].to_numpy(np.float64)
    ids = table["frame_id"].astype(str).to_numpy()
    starts = np.flatnonzero(np.r_[True, ids[1:] != ids[:-1]])
    stops = np.r_[starts[1:], len(ids)]
    return {ids[a]: values[a:b] for a, b in zip(starts, stops, strict=True)}


# ---------------------------------------------------------------------------------------------------------------------
# The wrong-frame control
# ---------------------------------------------------------------------------------------------------------------------


def derangement(families: Sequence[str], version: str, seed: int, purpose: str) -> dict[str, str]:
    """A fixed cyclic derangement of families: each takes the next family in the keyed order.

    Raises
    ------
    ValueError
        With fewer than two families.

    .. code-block:: python

        donors = derangement(val_frames["family_id"], "v2-cohort-v1", 0, "stage01-wrong-frame")
    """
    order = sorted(set(families), key=lambda f: keyed_rank(version, seed, purpose, f))
    if len(order) < 2:
        raise ValueError("a derangement needs at least two families")
    return {f: order[(i + 1) % len(order)] for i, f in enumerate(order)}


def donor_frames(frames: pd.DataFrame, donors: Mapping[str, str]) -> dict[str, str]:
    """For every frame, the donor family's frame at the same nominal alpha and depth.

    Raises
    ------
    ValueError
        If a (family, alpha, depth) cell does not hold exactly one frame, or a donor's effective alpha (and so its
        geometry) differs from the frame's.

    .. code-block:: python

        donor_of = donor_frames(val_frames, donors)
    """
    cells = frames.groupby(["family_id", "nominal_alpha_mrad", "depth_A"]).size()
    if not (cells == 1).all():
        raise ValueError("every (family, alpha, depth) cell must hold exactly one frame")
    by_cell = frames.set_index(["family_id", "nominal_alpha_mrad", "depth_A"])
    out = {}
    for row in frames.itertuples(index=False):
        donor = by_cell.loc[(donors[row.family_id], row.nominal_alpha_mrad, row.depth_A)]
        if float(donor["alpha_eff_mrad"]) != float(row.alpha_eff_mrad):
            raise ValueError(f"{row.frame_id}: donor {donor['frame_id']} has another effective alpha")
        out[row.frame_id] = str(donor["frame_id"])
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Scoring and summaries
# ---------------------------------------------------------------------------------------------------------------------


def score_lists(frames: pd.DataFrame, found: Mapping[str, np.ndarray], references: Mapping[str, pd.DataFrame],
                decode: DetectionSettings, donor_of: Mapping[str, str] | None = None) -> list[FrameScore]:
    """Score candidate lists against each frame's references; with ``donor_of``, frame f is given its donor's list.

    .. code-block:: python

        scores = score_lists(val_frames, head_lists, references, settings, donor_of=donor_of)
    """
    out = []
    for frame_id in frames["frame_id"]:
        source = frame_id if donor_of is None else donor_of[frame_id]
        out.append(score_frame(frame_id, found[source], references[frame_id], decode))
    return out


def evaluation_tables(frames: pd.DataFrame, scores: Sequence[FrameScore]) -> dict[str, pd.DataFrame]:
    """V1's six evaluation tables, with the candidate and AP-event scores kept in float64.

    V1 exports cast scores to float32, which is lossless for sigmoid heatmaps but merges distinct template scores
    into ties; the PR curve is recomputed from the float64 events.

    .. code-block:: python

        tables = evaluation_tables(val_frames[["frame_id"]], scores)
    """
    tables = export_tables(frames, scores)
    exact = np.concatenate([s.candidates[:, 2] for s in scores])
    tables["candidates"]["score"] = exact
    tables["ap_events"]["score"] = exact
    _, tables["pr_curve"], _ = ranked_ap(exact, tables["ap_events"]["tp"].to_numpy(), len(tables["references"]))
    return tables


def summarize(tables: Mapping[str, pd.DataFrame], frame_ids: Sequence[str] | None = None, k: int = 100,
              n_bins: int = 4) -> dict[str, Any]:
    """Every V1 metric (``metrics_from_tables``), plus P@k and the share of each I_G bin found among the first k.

    Returns
    -------
    dict[str, Any]
        V1's pooled counts, P/R/F1@0.5, AP, median error and recall per bin; ``p_at_k`` and its candidate count and
        frame coverage; ``topk_hits_bin{b}`` and ``topk_median_error_px`` over ranked-matcher TPs of rank < k;
        ``undefined`` as JSON.

    .. code-block:: python

        row = summarize(tables, k=100)
    """
    m = metrics_from_tables(tables, frame_ids, n_bins=n_bins)
    events, refs = tables["ap_events"], tables["references"]
    if frame_ids is not None:
        keep = set(frame_ids)
        events, refs = events[events["frame_id"].isin(keep)], refs[refs["frame_id"].isin(keep)]
    p = precision_at_k(events["frame_id"].astype(str).to_numpy(), events["rank"].to_numpy(), events["tp"].to_numpy(),
                       k)
    top = events[(events["rank"] < k) & events["tp"]]
    hit = refs.merge(top[["frame_id", "ref_index"]], on=["frame_id", "ref_index"], how="left", indicator=True)
    found = (hit["_merge"] == "both").to_numpy()
    bins = hit["intensity_bin"].to_numpy()
    out = {k_: v for k_, v in m.items() if k_ != "undefined"}
    out |= {"p_at_k": p["p_at_k"], "p_at_k_candidates": p["candidates"], "p_at_k_coverage": p["coverage"],
            "topk_median_error_px": float(np.median(top["distance"])) if len(top) else None}
    for b in range(n_bins):
        in_bin = bins == b
        out[f"topk_hits_bin{b}"] = float(found[in_bin].mean()) if in_bin.any() else None
    out["undefined"] = json.dumps(m["undefined"], sort_keys=True)
    return out


def strata_rows(tables: Mapping[str, pd.DataFrame], frames: pd.DataFrame, k: int, n_bins: int,
                **labels: Any) -> list[dict[str, Any]]:
    """:func:`summarize` pooled over all frames and per nominal alpha and depth band, each tagged with ``labels``.

    .. code-block:: python

        rows = strata_rows(tables, val_frames, 100, 4, split="validation", control="template", model="none")
    """
    groups = [("all", "all", list(frames["frame_id"]))]
    for column in ("nominal_alpha_mrad", "depth_band"):
        for value, g in frames.groupby(column, sort=True):
            groups.append((column, str(value), list(g["frame_id"])))
    return [{**labels, "stratum": kind, "value": value, **summarize(tables, ids, k, n_bins)}
            for kind, value, ids in groups]


def frame_rows(tables: Mapping[str, pd.DataFrame], k: int, **labels: Any) -> pd.DataFrame:
    """Per-frame counts: references, candidates, primary TP/FP/FN at 0.5, ranked TP, TP among the first k and AP.

    .. code-block:: python

        counts = frame_rows(tables, 100, split="validation", control="template", model="none")
    """
    frames = tables["frames"][["frame_id", "n_references", "n_candidates", "n_predictions", "tp", "fp", "fn"]].copy()
    events = tables["ap_events"]
    events = events.assign(frame_id=events["frame_id"].astype(str))
    frames["frame_id"] = frames["frame_id"].astype(str)
    ranked = events.groupby("frame_id")["tp"].sum()
    top = events[events["rank"] < k].groupby("frame_id")["tp"].sum()
    groups = events.groupby("frame_id", sort=False).indices
    score, tp = events["score"].to_numpy(), events["tp"].to_numpy()
    empty = np.empty(0, np.int64)
    # Per-frame AP: 0 with references and no candidates, undefined (None) without references.
    frames["ap"] = [ranked_ap(score[groups.get(f, empty)], tp[groups.get(f, empty)], int(n))[0]
                    for f, n in zip(frames["frame_id"], frames["n_references"], strict=True)]
    frames["ranked_tp"] = frames["frame_id"].map(ranked).fillna(0).astype(int)
    frames[f"top{k}_tp"] = frames["frame_id"].map(top).fillna(0).astype(int)
    for name, value in reversed(labels.items()):
        frames.insert(0, name, value)
    return frames


# ---------------------------------------------------------------------------------------------------------------------
# Which labels a calibrated measurement resolves
# ---------------------------------------------------------------------------------------------------------------------


def observability(tables: Mapping[str, pd.DataFrame], frames: pd.DataFrame, factor: float = 2.0, k: int = 100
                  ) -> pd.DataFrame:
    """Per A7 reference: is it isolated, and does the template resolve it (a ranked-matcher local maximum within 2 px)?

    A reference is isolated when no other reference of its frame lies within ``factor`` disk radii, with the disk
    radius ``r_DB - 1 = alpha / (lambda dq)`` of the frame's effective alpha.

    .. code-block:: python

        refs = observability(template_tables, val_frames)
        refs.groupby("nominal_alpha_mrad")["template_peak"].mean()
    """
    refs = tables["references"].assign(frame_id=lambda t: t["frame_id"].astype(str))
    events = tables["ap_events"]
    hits = events[events["tp"]].assign(frame_id=lambda t: t["frame_id"].astype(str))
    rank = hits.set_index(["frame_id", "ref_index"])["rank"]
    meta = frames.set_index("frame_id")[["nominal_alpha_mrad", "depth_band", "beam_radius_px"]]
    nearest = np.full(len(refs), np.inf)
    for idx in refs.groupby("frame_id", sort=False).indices.values():
        if len(idx) > 1:
            d, _ = cKDTree(refs[["row", "col"]].to_numpy()[idx]).query(refs[["row", "col"]].to_numpy()[idx], k=2)
            nearest[idx] = d[:, 1]
    out = refs[["frame_id", "ref_index", "intensity_bin"]].join(meta, on="frame_id")
    out["nearest_px"] = nearest
    out["isolated"] = nearest >= factor * (out["beam_radius_px"].to_numpy() - 1.0)
    found = pd.MultiIndex.from_frame(out[["frame_id", "ref_index"]])
    out["template_rank"] = rank.reindex(found).fillna(-1).astype(np.int64).to_numpy()
    out["template_peak"] = out["template_rank"] >= 0
    out[f"template_top{k}"] = out["template_peak"] & (out["template_rank"] < k)
    return out
