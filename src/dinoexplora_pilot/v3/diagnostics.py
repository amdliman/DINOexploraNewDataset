"""V3 Stage 2A diagnostics on saved candidates, references and raw measured frames (CPU, no torch).

Version :data:`VERSION`; every setting comes from ``stage02`` of ``configs/pilot_v3.yaml`` (:class:`DiagSettings`).

- **Pre-NMS maxima** (:func:`local_maxima_sites`): V1's 3×3 maxima inside the geometric mask, one site per plateau
  (its first pixel in row-major order), in decode priority order (descending score, then row, then column).
  :func:`greedy_nms` is V1's suppression at any radius and records which kept site removed each other site. At the
  historical 3 px they reproduce ``detection.candidates`` exactly.
- **Measured-evidence proxies** (:func:`measure_frame`), per accepted reference, from the condition's linear frame
  (clean ``dataMeas`` or the keyed counted realization) and the view's own vacuum probe:

  - ``I_meas``: mean linear intensity of the detector pixels within ``aperture_px`` of the subpixel center, and
    ``contrast``: that mean minus the median of the eligible annulus ``r_disk + gap ... r_disk + gap + width``;
  - ``snr_dose``: expected Poisson SNR at the evaluation dose from the *clean* plane,
    ``S / sqrt(max(S + B, 1))`` with ``S = s Σ_ap (I − b)``, ``B = s n_ap b``, ``s = dose / sum(probe)``;
    ``snr_realized``: the same on the counted frame (counted conditions only);
  - ``template_z``: the best robust z (median/MAD over eligible pixels) of the vacuum-probe hybrid correlation within a
    Chebyshev window of the nearest pixel, and ``template_peak_px``: distance to the nearest *significant* template
    post-NMS maximum (robust z >= ``template_peak_z_min``);
  - geometry: nearest-reference spacing, ``overlap_ratio = spacing / (2 r_disk)``, distances to the beam cut, the
    detector edge and the nearest 16-pixel token boundary.

  Tag: ``evidence`` if a template maximum lies within ``template_peak_px`` *and* ``snr_dose >= snr_min``,
  ``low_evidence`` if neither holds, else ``mixed``. "Low evidence under this diagnostic", never "invisible".
- **Error categories** (:func:`categorize`): the first that applies, in :data:`CATEGORIES` order.
- **False-positive context** (:func:`fp_classes`): classes of unmatched primary candidates and of every eligible
  pixel (the uniform-placement baseline).
- **Light key metrics** (:func:`light_metrics`): AP, frame-balanced IR-AP and R_I@0.5, count recall, precision,
  FP/frame and the attainable (any-score) ranked recall, with whole-family draws, on any frame subset.

.. code-block:: python

    s = DiagSettings.from_config(cfg["stage02"])
    sites = local_maxima_sites(heat, geometric_mask(alpha))
    kept, by = greedy_nms(sites, 3.0)          # sites[kept] == detection.candidates(heat, geometric_mask(alpha))
"""

import hashlib
import io
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import h5py
import numpy as np
from scipy.ndimage import label
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from skimage.morphology import local_maxima

from dinoexplora_pilot import a7
from dinoexplora_pilot.detection import candidates, match_centers, ranked_matches
from dinoexplora_pilot.probe_targets import build_target, geometric_mask
from dinoexplora_pilot.v2.metrics import LevelAP
from dinoexplora_pilot.v3.metrics import PRIMARY_ESTIMAND, RankedLevels, ratio_draws, reference_weights

VERSION = "v3-diagnostics-1"
CATEGORIES = ("matched", "competed", "below_threshold", "coordinate", "nms_suppressed", "no_max_low_evidence",
              "no_max_mixed", "no_max_visible")
TAGS = ("evidence", "mixed", "low_evidence")
FLAGS = {"competing_reference": 1, "near_beam": 2, "near_edge": 4, "patch_boundary": 8}
REF_DISTANCE_CLASSES = ("within_2px", "2_to_3px", "inside_disk", "outside_disks")
LIGHT_METRICS = ("ap_px2", "irap_px2", "wrecall_op_px2", "recall_op_px2", "precision_op_px2", "fp_per_frame_op_px2",
                 "attainable_recall_px2", "attainable_wrecall_px2", "candidates_per_frame")
SHAPE = a7.SHAPE


@dataclass(frozen=True)
class DiagSettings:
    """Locked Stage 2A settings (``stage02`` of the V3 configuration) plus the Stage 1 operating point.

    .. code-block:: python

        s = DiagSettings.from_config(cfg["stage02"])
    """

    aperture_px: float = 1.5
    annulus_gap_px: float = 1.0
    annulus_width_px: float = 2.0
    min_annulus_pixels: int = 3
    snr_min: float = 5.0
    template_peak_px: float = 2.0
    template_peak_z_min: float = 3.0
    template_z_window_px: int = 1
    looser_tolerance_px: float = 3.0
    competing_reference_px: float = 4.0
    near_beam_px: float = 2.0
    near_edge_px: float = 4.0
    patch_size_px: int = 16
    patch_boundary_px: float = 1.0
    tolerance_px: float = 2.0
    threshold: float = 0.5
    nms_px: float = 3.0
    z_edges: tuple[float, ...] = (-1000.0, 0.0, 1.0, 3.0, 5.0, 10.0, 1000.0)

    @classmethod
    def from_config(cls, st: Mapping[str, Any]) -> "DiagSettings":
        """Settings from the ``stage02`` mapping.

        .. code-block:: python

            DiagSettings.from_config(cfg["stage02"]).snr_min   # 5.0
        """
        v, c = st["visibility"], st["categories"]
        return cls(float(v["aperture_px"]), float(v["annulus_gap_px"]), float(v["annulus_width_px"]),
                   int(v["min_annulus_pixels"]), float(v["snr_min"]), float(v["template_peak_px"]),
                   float(v["template_peak_z_min"]), int(v["template_z_window_px"]), float(c["looser_tolerance_px"]),
                   float(c["competing_reference_px"]), float(c["near_beam_px"]), float(c["near_edge_px"]),
                   int(c["patch_size_px"]), float(c["patch_boundary_px"]),
                   z_edges=tuple(map(float, st["factors"]["template_z"])))


def disk_radius_px(alpha_mrad: float) -> float:
    """Bragg-disk radius ``alpha / (lambda dq)`` in detector pixels (A7's beam cut minus its 1 px margin).

    .. code-block:: python

        round(disk_radius_px(2.0), 3)   # 5.079
    """
    return a7.direct_beam_radius_px(alpha_mrad) - 1.0


# ---------------------------------------------------------------------------------------------------------------------
# Pre-NMS maxima and suppression
# ---------------------------------------------------------------------------------------------------------------------


def local_maxima_sites(heatmap: np.ndarray, geometry: np.ndarray) -> np.ndarray:
    """Every eligible 3×3 maximum plateau site ``(row, col, score)`` at any score, in decode priority order (no NMS).

    Raises
    ------
    ValueError
        On a heatmap outside ``[0, 1]`` or a geometry that is not a matching Boolean array (as V1's decoder).

    .. code-block:: python

        sites = local_maxima_sites(heat, geometric_mask(2.0))
    """
    heatmap, geometry = np.asarray(heatmap), np.asarray(geometry)
    if heatmap.ndim != 2 or geometry.shape != heatmap.shape or geometry.dtype != np.bool_:
        raise ValueError("Expected a 2-D heatmap and a matching Boolean geometry")
    if not np.isfinite(heatmap).all() or np.any((heatmap < 0) | (heatmap > 1)):
        raise ValueError("Expected finite sigmoid heatmap values in [0,1]")
    # Identical to detection.decode_centers before its suppression loop (threshold 0).
    field = np.pad(np.where(geometry, heatmap, -1.0), 1, constant_values=-1.0)
    maxima = local_maxima(field, connectivity=2)[1:-1, 1:-1] & geometry & (heatmap >= 0.0)
    components, n = label(maxima, structure=np.ones((3, 3), bool))
    if not n:
        return np.empty((0, 3), dtype=np.float64)
    sites = np.flatnonzero(maxima)
    _, first = np.unique(components.ravel()[sites], return_index=True)
    rows, cols = np.unravel_index(sites[first], heatmap.shape)
    scores = heatmap[rows, cols].astype(np.float64)
    order = np.lexsort((cols, rows, -scores))
    return np.column_stack([rows[order], cols[order], scores[order]]).astype(np.float64)


def greedy_nms(sites: np.ndarray, radius_px: float, shape: tuple[int, int] = SHAPE) -> tuple[np.ndarray, np.ndarray]:
    """V1's greedy suppression of priority-ordered sites: a site is kept unless strictly inside a kept site's radius.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``kept`` (Boolean per site) and ``suppressor``: the index of the first kept site whose radius covers a
        removed site (-1 for kept sites).

    .. code-block:: python

        kept, by = greedy_nms(local_maxima_sites(heat, mask), 3.0)
    """
    sites = np.asarray(sites, dtype=np.float64).reshape(-1, 3)
    h, w = shape
    dy, dx = min(h - 1, math.ceil(radius_px)), min(w - 1, math.ceil(radius_px))
    yy, xx = np.ogrid[-dy:dy + 1, -dx:dx + 1]
    cover = np.hypot(yy, xx) < radius_px
    owner = np.full((h + 2 * dy, w + 2 * dx), -1, np.int64)
    kept = np.zeros(len(sites), bool)
    suppressor = np.full(len(sites), -1, np.int64)
    for i, (r, c) in enumerate(sites[:, :2].astype(np.int64).tolist()):
        o = owner[r + dy, c + dx]
        if o < 0:
            kept[i] = True
            window = owner[r:r + 2 * dy + 1, c:c + 2 * dx + 1]
            window[cover & (window < 0)] = i
        else:
            suppressor[i] = o
    return kept, suppressor


# ---------------------------------------------------------------------------------------------------------------------
# Raw frames and measured-evidence proxies
# ---------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RawStack:
    """One stack file read whole and verified: ``meas`` and ``pots`` ``(H, W, T)``, its probe (file dtype) and axes.

    .. code-block:: python

        raw = read_raw(path, sha256, "dataMeas", "dataProbe", "dataPots")
    """

    meas: np.ndarray
    pots: np.ndarray
    probe: np.ndarray
    probe_sum: float
    thicknesses: np.ndarray
    qx: np.ndarray
    qy: np.ndarray

    def clean(self, depth_index: int, depth_A: int) -> np.ndarray:
        """The contiguous float32 clean plane at a depth, after checking the index holds that thickness.

        .. code-block:: python

            plane = raw.clean(12, 260)
        """
        if int(self.thicknesses[depth_index]) != int(depth_A):
            raise ValueError(f"depth index {depth_index} holds {self.thicknesses[depth_index]} A, not {depth_A}")
        return np.ascontiguousarray(self.meas[:, :, depth_index].astype(np.float32, copy=False))

    def target(self, depth_index: int) -> np.ndarray:
        """The contiguous ``dataPots`` plane at a depth index.

        .. code-block:: python

            plane = raw.target(12)
        """
        return np.ascontiguousarray(self.pots[:, :, depth_index])


def read_raw(path: str, sha256: str, meas_key: str, probe_key: str, target_key: str) -> RawStack:
    """Read a stack file from bytes whose SHA-256 must equal the manifest's.

    The probe keeps the file's dtype and its sum is taken as V1/V2 take it (``sum(dtype=float64)``), so the template
    and the count scale are bitwise those of the earlier stages.

    Raises
    ------
    ValueError
        If the file digest differs.

    .. code-block:: python

        raw = read_raw(row["path"], row["file_sha256"], "dataMeas", "dataProbe", "dataPots")
    """
    with open(path, "rb") as handle:
        data = handle.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != sha256:
        raise ValueError(f"{path}: SHA-256 {digest[:16]} differs from the manifest {sha256[:16]}")
    with h5py.File(io.BytesIO(data), "r") as f:
        probe = f[probe_key][()]
        return RawStack(f[meas_key][()], f[target_key][()], probe, float(probe.sum(dtype=np.float64)),
                        np.asarray(f["thicknesses"][()]).astype(np.int64), np.asarray(f["qx"][()]).ravel(),
                        np.asarray(f["qy"][()]).ravel())


def robust_z(values: np.ndarray, where: np.ndarray) -> tuple[np.ndarray, float, float]:
    """``(values - median) / (1.4826 MAD)`` with the statistics taken over ``where``; scale 0 gives NaN.

    .. code-block:: python

        z, median, scale = robust_z(response, geometric_mask(2.0))
    """
    v = values[where]
    median = float(np.median(v))
    scale = float(1.4826 * np.median(np.abs(v - median)))
    with np.errstate(invalid="ignore", divide="ignore"):
        return (values - median) / scale if scale > 0 else np.full(values.shape, np.nan), median, scale


def patch_edge_px(coord: np.ndarray, patch: int) -> np.ndarray:
    """Distance from a (sub)pixel coordinate to the nearest token boundary (pixel edges ``patch k - 0.5``).

    .. code-block:: python

        patch_edge_px(np.array([0.0, 7.5, 15.0]), 16)   # [0.5, 7.5, 0.5]
    """
    u = np.mod(np.asarray(coord, dtype=np.float64) + 0.5, patch)
    return np.minimum(u, patch - u)


def geometry_columns(rc: np.ndarray, alpha_mrad: float, s: DiagSettings) -> dict[str, np.ndarray]:
    """Beam, edge and token-boundary distances of points ``(row, col)`` (subpixel or integer).

    .. code-block:: python

        geometry_columns(refs, 2.0, s)["beam_px"]
    """
    rc = np.asarray(rc, dtype=np.float64).reshape(-1, 2)
    beam = np.hypot(rc[:, 0] - a7.CENTER[0], rc[:, 1] - a7.CENTER[1]) - a7.direct_beam_radius_px(alpha_mrad)
    edge = np.minimum.reduce([rc[:, 0], rc[:, 1], SHAPE[0] - 1 - rc[:, 0], SHAPE[1] - 1 - rc[:, 1]])
    patch = np.minimum(patch_edge_px(rc[:, 0], s.patch_size_px), patch_edge_px(rc[:, 1], s.patch_size_px))
    return {"beam_px": beam, "edge_px": edge, "patch_edge_px": patch}


def nearest(points: np.ndarray, queries: np.ndarray, k: int = 1) -> np.ndarray:
    """Distance from each query to its k-th nearest point (inf if there are fewer than k points).

    .. code-block:: python

        nearest(refs, refs, k=2)   # nearest other reference
    """
    points, queries = np.asarray(points, np.float64).reshape(-1, 2), np.asarray(queries, np.float64).reshape(-1, 2)
    if len(points) < k or not len(queries):
        return np.full(len(queries), np.inf)
    d, _ = cKDTree(points).query(queries, k=k)
    return d if k == 1 else d[:, k - 1]


def aperture_annulus(image: np.ndarray, refs: np.ndarray, eligible: np.ndarray, r_disk: float, s: DiagSettings
                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Per reference: aperture pixel count, aperture sum, aperture mean and annulus median of ``image``.

    The annulus uses eligible pixels only (no beam or edge light); fewer than ``min_annulus_pixels`` gives NaN.

    .. code-block:: python

        n_ap, total, mean, background = aperture_annulus(image, refs, mask, disk_radius_px(2.0), s)
    """
    refs = np.asarray(refs, dtype=np.float64).reshape(-1, 2)
    outer = r_disk + s.annulus_gap_px + s.annulus_width_px
    reach = math.ceil(max(outer, s.aperture_px)) + 1
    oy, ox = np.mgrid[-reach:reach + 1, -reach:reach + 1]
    base = np.rint(refs).astype(np.int64)
    pr = base[:, 0, None] + oy.ravel()[None]
    pc = base[:, 1, None] + ox.ravel()[None]
    inside = (pr >= 0) & (pr < SHAPE[0]) & (pc >= 0) & (pc < SHAPE[1])
    prc, pcc = np.clip(pr, 0, SHAPE[0] - 1), np.clip(pc, 0, SHAPE[1] - 1)
    d = np.hypot(pr - refs[:, 0, None], pc - refs[:, 1, None])
    values = image[prc, pcc].astype(np.float64)
    ap = inside & (d <= s.aperture_px)
    ring = inside & eligible[prc, pcc] & (d >= r_disk + s.annulus_gap_px) & (d <= outer)
    n_ap = ap.sum(axis=1)
    total = np.where(ap, values, 0.0).sum(axis=1)
    mean = np.divide(total, n_ap, out=np.full(len(refs), np.nan), where=n_ap > 0)
    ring_values = np.where(ring, values, np.nan)
    enough = ring.sum(axis=1) >= s.min_annulus_pixels
    background = np.full(len(refs), np.nan)
    if enough.any():
        background[enough] = np.nanmedian(ring_values[enough], axis=1)
    return n_ap, total, mean, background


def poisson_snr(n_ap: np.ndarray, total: np.ndarray, background: np.ndarray, scale: float) -> np.ndarray:
    """``S / sqrt(max(S + B, 1))`` in counts: ``S = scale (total - n_ap b)``, ``B = scale n_ap b``.

    .. code-block:: python

        poisson_snr(np.array([9]), np.array([18.0]), np.array([1.0]), 100.0)   # [900 / sqrt(1800)]
    """
    signal = scale * (total - n_ap * background)
    noise = np.sqrt(np.maximum(signal + scale * n_ap * background, 1.0))
    return signal / noise


def visibility_tags(template_peak_px: np.ndarray, snr_dose: np.ndarray, s: DiagSettings) -> np.ndarray:
    """Tag index into :data:`TAGS` (0 evidence, 1 mixed, 2 low_evidence); an undefined SNR does not pass.

    .. code-block:: python

        visibility_tags(np.array([1.0, 9.0]), np.array([10.0, 1.0]), s)   # [0, 2]
    """
    structural = np.asarray(template_peak_px) <= s.template_peak_px
    photometric = np.nan_to_num(np.asarray(snr_dose, dtype=np.float64), nan=-np.inf) >= s.snr_min
    return np.where(structural & photometric, 0, np.where(structural | photometric, 1, 2)).astype(np.int8)


def template_heatmap(image: np.ndarray, probe: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """V2's calibrated vacuum-probe template: hybrid-correlation response and its ``[0, 1]`` decoder scores.

    .. code-block:: python

        response, heat = template_heatmap(image, raw.probe)
    """
    from dinoexplora_pilot.v2.controls import hybrid_response, template_scores

    response = hybrid_response(image, probe)
    return response, template_scores(response)


def window_max(values: np.ndarray, rc: np.ndarray, radius: int) -> np.ndarray:
    """Maximum of ``values`` over the Chebyshev window around each point's nearest pixel (NaN-aware).

    .. code-block:: python

        window_max(z, refs, 1)
    """
    base = np.rint(np.asarray(rc, dtype=np.float64).reshape(-1, 2)).astype(np.int64)
    best = np.full(len(base), -np.inf)
    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            r, c = base[:, 0] + dr, base[:, 1] + dc
            ok = (r >= 0) & (r < SHAPE[0]) & (c >= 0) & (c < SHAPE[1])
            v = np.full(len(base), -np.inf)
            v[ok] = np.nan_to_num(values[r[ok], c[ok]], nan=-np.inf)
            best = np.maximum(best, v)
    return np.where(np.isfinite(best), best, np.nan)


def measure_frame(image: np.ndarray, clean: np.ndarray, probe: np.ndarray, probe_sum: float, dose: float,
                  counted: bool, refs: np.ndarray, alpha_mrad: float, s: DiagSettings) -> dict[str, Any]:
    """Measured-evidence proxies of one frame's references and the frame's template candidates.

    Parameters
    ----------
    image : np.ndarray
        The condition's linear frame as the detector saw it (clean plane, or counted ``C / s``).
    clean : np.ndarray
        The view's clean plane (expected signal for ``snr_dose``).
    probe : np.ndarray
        The view's own ``dataProbe``.
    probe_sum, dose : float
        Probe sum and evaluation dose (incident electrons per frame).
    counted : bool
        Whether ``image`` is a counted realization (``snr_realized`` is defined only then).
    refs : np.ndarray
        ``(n, 2)`` subpixel references in A7 order.
    alpha_mrad : float
        Effective semiangle of the view.
    s : DiagSettings
        Locked settings.

    Returns
    -------
    dict[str, Any]
        ``columns`` (per-reference arrays), ``template`` (post-NMS template candidates), ``z_map`` (robust z of the
        template response) and ``stats`` (frame scalars).

    .. code-block:: python

        out = measure_frame(clean, clean, raw.probe, row.probe_sum, dose, False, refs, 2.0, s)
    """
    refs = np.asarray(refs, dtype=np.float64).reshape(-1, 2)
    eligible = geometric_mask(float(alpha_mrad))
    r_disk = disk_radius_px(alpha_mrad)
    response, heat = template_heatmap(image, probe)
    found = candidates(heat, eligible)
    z_map, z_median, z_scale = robust_z(response, eligible)
    scale = dose / probe_sum
    n_ap, total, mean, background = aperture_annulus(image, refs, eligible, r_disk, s)
    if counted:
        snr_realized = poisson_snr(n_ap, total, background, scale)
        n_c, total_c, _, background_c = aperture_annulus(clean, refs, eligible, r_disk, s)
        snr_dose = poisson_snr(n_c, total_c, background_c, scale)
    else:
        snr_dose = poisson_snr(n_ap, total, background, scale)
        snr_realized = np.full(len(refs), np.nan)
    spacing = nearest(refs, refs, k=2)
    # Only significant template maxima resolve a reference: most of the template's maxima sit at noise level.
    pix = found[:, :2].astype(np.int64)
    significant = np.nan_to_num(z_map[pix[:, 0], pix[:, 1]], nan=-np.inf) >= s.template_peak_z_min
    peak = nearest(found[significant, :2], refs)
    columns = {"nn_px": spacing, "overlap_ratio": spacing / (2.0 * r_disk), "r_disk_px": np.full(len(refs), r_disk),
               "I_meas": mean, "background_meas": background, "contrast_meas": mean - background,
               "aperture_pixels": n_ap, "snr_dose": snr_dose, "snr_realized": snr_realized,
               "template_z": window_max(z_map, refs, s.template_z_window_px), "template_peak_px": peak,
               **geometry_columns(refs, alpha_mrad, s)}
    columns["tag"] = visibility_tags(peak, snr_dose, s)
    rows, cols = np.indices(probe.shape)
    weight = probe.sum(dtype=np.float64)
    stats = {"probe_centroid_row": float((rows * probe).sum() / weight),
             "probe_centroid_col": float((cols * probe).sum() / weight),
             "probe_sum_file": float(probe.sum(dtype=np.float64)), "template_candidates": len(found),
             "template_significant": int(significant.sum()),
             "template_median": z_median, "template_scale": z_scale, "r_disk_px": r_disk}
    return {"columns": columns, "template": found, "z_map": z_map, "stats": stats}


# ---------------------------------------------------------------------------------------------------------------------
# Error categories and false-positive context
# ---------------------------------------------------------------------------------------------------------------------


def categorize(refs: np.ndarray, found: np.ndarray, n_primary: int, matched: np.ndarray, suppressed: np.ndarray,
               tag: np.ndarray, geometry: Mapping[str, np.ndarray], nn_px: np.ndarray, s: DiagSettings
               ) -> dict[str, np.ndarray]:
    """Deterministic error category and flags of every reference of one frame for one candidate source.

    The first category that applies wins (:data:`CATEGORIES`): ``matched`` (operating-point match at the threshold),
    ``competed`` (a primary candidate lies within the tolerance but the one-to-one assignment gave it to another
    reference), ``below_threshold`` (only sub-threshold post-NMS candidates within the tolerance), ``coordinate`` (a
    post-NMS candidate within the looser tolerance only), ``nms_suppressed`` (a pre-NMS maximum within the tolerance
    was removed by NMS), then no maximum nearby, split by the visibility tag. All gates are inclusive.

    .. code-block:: python

        out = categorize(refs, found, n_primary, matched, suppressed[:, :2], tag, geo, nn, s)
    """
    refs = np.asarray(refs, dtype=np.float64).reshape(-1, 2)
    found = np.asarray(found, dtype=np.float64).reshape(-1, 3)
    d_primary = nearest(found[:n_primary, :2], refs)
    d_any = nearest(found[:, :2], refs)
    d_supp = nearest(np.asarray(suppressed, dtype=np.float64).reshape(-1, 2), refs)
    category = np.where(tag == 0, 7, np.where(tag == 1, 6, 5)).astype(np.int8)
    for code, hit in ((4, d_supp <= s.tolerance_px), (3, d_any <= s.looser_tolerance_px),
                      (2, d_any <= s.tolerance_px), (1, d_primary <= s.tolerance_px), (0, np.asarray(matched))):
        category[hit] = code
    near_score = np.full(len(refs), np.nan)
    if len(found) and len(refs):
        _, j = cKDTree(found[:, :2]).query(refs)
        near_score = found[j, 2]
    flags = (FLAGS["competing_reference"] * (nn_px <= s.competing_reference_px)
             + FLAGS["near_beam"] * (geometry["beam_px"] < s.near_beam_px)
             + FLAGS["near_edge"] * (geometry["edge_px"] < s.near_edge_px)
             + FLAGS["patch_boundary"] * (geometry["patch_edge_px"] < s.patch_boundary_px)).astype(np.int8)
    return {"category": category, "flags": flags, "d_candidate_px": d_any, "d_primary_px": d_primary,
            "d_suppressed_px": d_supp, "nearest_candidate_score": near_score}


def ref_distance_class(d_ref: np.ndarray, r_disk: float) -> np.ndarray:
    """Index into :data:`REF_DISTANCE_CLASSES`: ≤2 px, ≤3 px, inside a disk (≤ r_disk), outside every disk.

    .. code-block:: python

        ref_distance_class(np.array([1.0, 2.5, 4.0, 20.0]), 5.08)   # [0, 1, 2, 3]
    """
    d = np.asarray(d_ref, dtype=np.float64)
    return np.where(d <= 2.0, 0, np.where(d <= 3.0, 1, np.where(d <= r_disk, 2, 3))).astype(np.int8)


def fp_classes(points: np.ndarray, refs: np.ndarray, z_map: np.ndarray, alpha_mrad: float, s: DiagSettings
               ) -> dict[str, np.ndarray]:
    """Context classes of integer-pixel points: reference distance, template z, beam, edge and token boundary.

    .. code-block:: python

        fp_classes(found[unmatched, :2], refs, z_map, 2.0, s)["ref_distance"]
    """
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    geo = geometry_columns(points, alpha_mrad, s)
    d_ref = nearest(refs, points)
    pix = points.astype(np.int64)
    z = z_map[pix[:, 0], pix[:, 1]] if len(pix) else np.empty(0)
    return {"d_ref_px": d_ref, "template_z": z,
            "ref_distance": ref_distance_class(d_ref, disk_radius_px(alpha_mrad)),
            "template_z_bin": (np.searchsorted(np.asarray(s.z_edges), np.nan_to_num(z, nan=-1e9), side="right") - 1
                               ).clip(0, len(s.z_edges) - 2).astype(np.int8),
            "near_beam": geo["beam_px"] < s.near_beam_px, "near_edge": geo["edge_px"] < s.near_edge_px,
            "patch_boundary": geo["patch_edge_px"] < s.patch_boundary_px}


def class_counts(classes: Mapping[str, np.ndarray], s: DiagSettings) -> dict[str, np.ndarray]:
    """Counts per class of each context feature (fixed lengths, so frames add up).

    .. code-block:: python

        class_counts(fp_classes(points, refs, z, 2.0, s), s)["ref_distance"]   # (4,)
    """
    return {"ref_distance": np.bincount(classes["ref_distance"], minlength=len(REF_DISTANCE_CLASSES)),
            "template_z_bin": np.bincount(classes["template_z_bin"], minlength=len(s.z_edges) - 1),
            "near_beam": np.bincount(classes["near_beam"].astype(np.int64), minlength=2),
            "near_edge": np.bincount(classes["near_edge"].astype(np.int64), minlength=2),
            "patch_boundary": np.bincount(classes["patch_boundary"].astype(np.int64), minlength=2)}


# ---------------------------------------------------------------------------------------------------------------------
# Matching, oracles and light key metrics
# ---------------------------------------------------------------------------------------------------------------------


def light_match(found: np.ndarray, refs: np.ndarray, tolerance: float = 2.0, threshold: float = 0.5
                ) -> tuple[np.ndarray, int, np.ndarray]:
    """V2's ranked matcher on every candidate and its operating-point matcher on the primary prefix.

    Returns
    -------
    tuple[np.ndarray, int, np.ndarray]
        Ranked reference index per candidate (-1 for an FP), the primary count and the operating-point matched
        reference indices.

    .. code-block:: python

        ranked, n_primary, op_refs = light_match(found, refs)
    """
    found = np.asarray(found, dtype=np.float64).reshape(-1, 3)
    refs = np.asarray(refs, dtype=np.float64).reshape(-1, 2)
    n_primary = int(np.count_nonzero(found[:, 2] >= threshold))
    if np.any(found[:n_primary, 2] < threshold):
        raise ValueError("candidates are not in descending-score order")
    ranked, _ = ranked_matches(found[:, :2], refs, tolerance)
    _, op, _ = match_centers(found[:n_primary, :2], refs, tolerance)
    return ranked, n_primary, np.asarray(op, dtype=np.int64)


def oracle_exact(refs: np.ndarray, rounded: bool = False) -> np.ndarray:
    """V2's exact-coordinate oracle: the references as candidates with distinct descending scores in A7 order.

    .. code-block:: python

        found = oracle_exact(refs)          # subpixel; rounded=True injects the nearest pixels
    """
    refs = np.asarray(refs, dtype=np.float64).reshape(-1, 2)
    n = len(refs)
    scores = 1.0 - (np.arange(n) + 1.0) / (2.0 * (n + 1.0))
    return np.column_stack([np.rint(refs) if rounded else refs, scores]).reshape(n, 3)


def oracle_raster(refs: np.ndarray, alpha_mrad: float, radius_px: float) -> np.ndarray:
    """Ideal Gaussian target (sigma 1 px, support 3 sigma) at the view's geometry, decoded at an NMS radius.

    .. code-block:: python

        found = oracle_raster(refs, 2.0, 3.0)
    """
    geometry = geometric_mask(float(alpha_mrad))
    sites = local_maxima_sites(build_target(np.asarray(refs, dtype=np.float64).reshape(-1, 2), geometry), geometry)
    kept, _ = greedy_nms(sites, radius_px)
    return sites[kept]


def oracle_offset(found: np.ndarray, refs: np.ndarray) -> np.ndarray:
    """A perfect subpixel offset map: each integer candidate moves to the nearest reference within half a diagonal.

    .. code-block:: python

        oracle_offset(oracle_raster(refs, 2.0, 3.0), refs)
    """
    found = np.asarray(found, dtype=np.float64).reshape(-1, 3).copy()
    refs = np.asarray(refs, dtype=np.float64).reshape(-1, 2)
    if len(found) and len(refs):
        d, j = cKDTree(refs).query(found[:, :2])
        near = d <= math.sqrt(0.5)
        found[near, :2] = refs[j[near]]
    return found


@dataclass
class Scored:
    """Concatenated matches of one candidate source on a set of frames (frames in scoring order).

    .. code-block:: python

        scored = assemble_matches(frame_family, frame_angle, ref_frame, strength, results)
    """

    frame_family: np.ndarray
    frame_angle: np.ndarray
    ref_frame: np.ndarray
    strength: np.ndarray
    ev_frame: np.ndarray
    ev_score: np.ndarray
    ev_ref: np.ndarray
    op_matched: np.ndarray
    n_primary: np.ndarray


def assemble_matches(frame_family: np.ndarray, frame_angle: np.ndarray, ref_frame: np.ndarray, strength: np.ndarray,
                     per_frame: Sequence[tuple[np.ndarray, np.ndarray, int, np.ndarray]]) -> Scored:
    """Concatenate per-frame ``(scores, ranked_ref_local, n_primary, op_ref_local)`` into global arrays.

    .. code-block:: python

        scored = assemble_matches(fam, ang, ref_frame, I, [(found[:, 2], *light_match(found, refs)), ...])
    """
    ref_frame = np.asarray(ref_frame, dtype=np.int64)
    counts = np.bincount(ref_frame, minlength=len(frame_family))
    offset = np.r_[0, np.cumsum(counts)[:-1]]
    sizes = [len(p[0]) for p in per_frame]
    ev_frame = np.repeat(np.arange(len(per_frame)), sizes)
    ev_score = np.concatenate([p[0] for p in per_frame]) if sum(sizes) else np.empty(0)
    ev_ref = np.concatenate([np.where(p[1] >= 0, p[1] + offset[i], -1) for i, p in enumerate(per_frame)]) \
        if sum(sizes) else np.empty(0, np.int64)
    op = np.zeros(len(ref_frame), bool)
    for i, p in enumerate(per_frame):
        op[np.asarray(p[3], dtype=np.int64) + offset[i]] = True
    return Scored(np.asarray(frame_family, np.int64), np.asarray(frame_angle), ref_frame,
                  np.asarray(strength, np.float64), ev_frame, ev_score, ev_ref.astype(np.int64), op,
                  np.array([p[2] for p in per_frame], np.int64))


def subset(scored: Scored, keep_frames: np.ndarray) -> Scored:
    """The same source restricted to a frame subset (frames renumbered, order kept).

    .. code-block:: python

        at_4 = subset(scored, scored.frame_angle == 4)
    """
    keep_frames = np.asarray(keep_frames, dtype=bool)
    new = np.cumsum(keep_frames) - 1
    rk = keep_frames[scored.ref_frame]
    ref_new = np.cumsum(rk) - 1
    ek = keep_frames[scored.ev_frame]
    ev_ref = scored.ev_ref[ek]
    ev_ref = np.where(ev_ref >= 0, ref_new[np.maximum(ev_ref, 0)], -1)
    return Scored(scored.frame_family[keep_frames], scored.frame_angle[keep_frames], new[scored.ref_frame[rk]],
                  scored.strength[rk], new[scored.ev_frame[ek]], scored.ev_score[ek], ev_ref, scored.op_matched[rk],
                  scored.n_primary[keep_frames])


def light_metrics(scored: Scored, n_families: int, multiplicity: np.ndarray) -> dict[str, np.ndarray]:
    """Key metrics of one source on its frames for every family-multiplicity row (row 0 = all ones).

    ``irap_px2`` and ``wrecall_op_px2`` use the primary estimand (frame-balanced linear) recomputed on these frames;
    ``attainable_*`` is the ranked recall over every post-NMS candidate (any score). Definitions equal
    :func:`dinoexplora_pilot.v3.scoring.partition_metrics` on the same frames.

    .. code-block:: python

        draws = light_metrics(scored, 7, weights)    # {"ap_px2": (2001,), ...}
    """
    m = np.atleast_2d(np.asarray(multiplicity, dtype=np.float64))
    fam = scored.frame_family
    ref_family = fam[scored.ref_frame]
    ev_family = fam[scored.ev_frame]
    tp = scored.ev_ref >= 0
    ref_counts = np.bincount(ref_family, minlength=n_families).astype(np.float64)
    w = reference_weights(scored.strength, scored.ref_frame, fam, n_families, PRIMARY_ESTIMAND)
    gain = np.zeros(len(tp))
    gain[tp] = w.weight[scored.ev_ref[tp]]
    out: dict[str, np.ndarray] = {}
    ap = LevelAP(scored.ev_score, tp, ev_family, ref_counts, tp_levels_only=True).ap(m)
    out["ap_px2"] = np.where(m @ ref_counts > 0, ap, np.nan)
    levels = RankedLevels(scored.ev_score, tp, ev_family, n_families, {"fb": gain}, {"fb": w.family_total})
    r = levels.evaluate(m)
    out["irap_px2"], out["attainable_wrecall_px2"] = r["irap__fb"], r["final_recall__fb"]
    out["attainable_recall_px2"] = ratio_draws(np.bincount(ev_family[tp], minlength=n_families), ref_counts, m)
    hit = scored.op_matched
    tp_f = np.bincount(ref_family[hit], minlength=n_families).astype(np.float64)
    pred_f = np.bincount(fam, weights=scored.n_primary.astype(np.float64), minlength=n_families)
    frames_f = np.bincount(fam, minlength=n_families).astype(np.float64)
    out["recall_op_px2"] = ratio_draws(tp_f, ref_counts, m)
    out["precision_op_px2"] = ratio_draws(tp_f, pred_f, m)
    out["fp_per_frame_op_px2"] = ratio_draws(pred_f - tp_f, frames_f, m)
    out["wrecall_op_px2"] = ratio_draws(np.bincount(ref_family, weights=w.weight * hit, minlength=n_families),
                                        w.family_total, m)
    out["candidates_per_frame"] = ratio_draws(np.bincount(ev_family, minlength=n_families), frames_f, m)
    return out


def summarize_draws(draws: np.ndarray) -> dict[str, float]:
    """Point estimate (row 0), 95% interval over rows 1..N and the number of defined draws.

    .. code-block:: python

        summarize_draws(d["irap_px2"])
    """
    rest = np.asarray(draws[1:], dtype=np.float64)
    ok = rest[np.isfinite(rest)]
    low, high = (np.quantile(ok, [0.025, 0.975]) if len(ok) else (np.nan, np.nan))
    return {"estimate": float(draws[0]), "low_95": float(low), "high_95": float(high), "defined_draws": len(ok)}


# ---------------------------------------------------------------------------------------------------------------------
# Target survival across optics and field changes
# ---------------------------------------------------------------------------------------------------------------------


def survival(refs_a: np.ndarray, strength_a: np.ndarray, refs_b: np.ndarray, strength_b: np.ndarray,
             radius_px: float) -> dict[str, float]:
    """One-to-one partners (V2 maximum-cardinality matcher) between two reference sets of the same logical frame.

    .. code-block:: python

        survival(clean_refs, clean_I, physical_refs, physical_I, 1.0)["share_a"]
    """
    # match_centers(predictions, references) returns prediction (b) indices, then reference (a) indices.
    ib, ia, d = match_centers(refs_b, refs_a, radius_px)
    na, nb = len(refs_a), len(refs_b)
    rho = float(spearmanr(strength_a[ia], strength_b[ib]).statistic) if len(ia) > 2 else float("nan")
    return {"refs_a": na, "refs_b": nb, "pairs": len(ia), "share_a": len(ia) / na if na else float("nan"),
            "share_b": len(ia) / nb if nb else float("nan"), "median_shift_px": float(np.median(d)) if len(d)
            else float("nan"), "spearman_I": rho,
            "strength_share_a": float(strength_a[ia].sum() / strength_a.sum()) if strength_a.sum() > 0
            else float("nan")}
