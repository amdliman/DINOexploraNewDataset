"""Stage 3 label audit on CPU: legacy A7 parity and the three training-only controls (optics, thermal, noise).

Called step by step by ``notebooks/stage03_label_audit_check.ipynb`` and as a whole by
``python -m dinoexplora_pilot audit_labels``. Inputs are the verified Stage 2 smoke manifest (archive quartets,
same-field audit stacks and this environment's regenerated stacks of ThB6 and C3N4) and the two legacy fixture frames.
Tables go to ``reports/stage_03/*.csv``, figures to ``reports/stage_03/figures/`` and labels to the A7 cache under
``$PILOT/labels/a7``.

.. code-block:: python

    cfg = load_config()
    manifest, problems = load_smoke_manifest(cfg)
    with open_label_cache(cfg) as cache:
        optics, changes = optics_control(manifest, cfg)
"""

import csv
import gzip
import hashlib
import json
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import Circle
from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from dinoexplora_pilot import a7
from dinoexplora_pilot.audit import sha256_file
from dinoexplora_pilot.config import DEFAULT_CONFIG, PROJECT_ROOT, load_config
from dinoexplora_pilot.counting import count_frame, dose_quantile
from dinoexplora_pilot.generate import sidecar_path, validate_manifest
from dinoexplora_pilot.labels import (
    LabelCache,
    Labels,
    PairingError,
    cache_path,
    check_view_optics,
    compute_labels,
    identity_key,
    method_identity,
    read_target_plane,
    read_target_stack,
    verify_pairing,
    view_key,
)
from dinoexplora_pilot.physics import array_digest
from dinoexplora_pilot.reporting import CheckRow, replace_atomically, write_stage_report
from dinoexplora_pilot.smoke import CEILING, OFFSET

TITLE = "dataPots and A7 controls"
REPORTS = PROJECT_ROOT / "reports"
STAGE_DIR = REPORTS / "stage_03"
FIGURES = STAGE_DIR / "figures"
# Archive quartet slots in order, and the same-field (field 0) optics of the audit.
QUARTET = (("0", "baseline"), ("1", "defocus_p_B"), ("2", "astig_D"), ("3", "alpha105_E"))
OPTICS = ("baseline", "defocus_p_B", "defocus_m_C", "astig_D", "alpha105_E")
# Okabe-Ito colorblind-safe colors.
BLUE, ORANGE, GREEN, VERMILLION, PURPLE, SKY = "#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9"
DEPARTURES = (
    ("A7 port adds a.candidates(), the refined maxima with z and I_G before the decision, so the optics control can "
     "account for each beam-mask change; detect_a7 = candidates + accepted_sites, unchanged"),
    ("Label cache key = stored dataPots stack SHA-256 + depth index/Å + effective alpha + energy; namespace = A7 "
     "code/config/grid/versions. Format 2 (17_DINOexplora used frame ID + plane digest)"),
    ("Thermal control at 'fixed optics' compares the four quartet fields' targets (a target does not depend on "
     "optics, verified in the optics control) at the common nominal alpha; the actual quartet labels add slot 3 at "
     "its own effective alpha"),
    "Weak/strong split for thermal recall = below/above the reference frame's median I_G",
    "Noise control uses the fixed doses p10/p50/p90 of the log-uniform law (3.78e6, 9.49e6, 2.38e7) and 2 replicas",
    ("Recomputation parity (generated in this environment vs archive targets of the same field) matches centers at "
     "2 px and requires agreement to 0.01 px; a gained/lost center counts as explained only within 1e-3 of the z, "
     "beam or edge threshold"),
)


# ---------------------------------------------------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------------------------------------------------


def load_smoke_manifest(cfg: Mapping[str, Any]) -> tuple[pd.DataFrame, list[str]]:
    """The verified Stage 2 smoke manifest and its problems (digest differs from the frozen one, or validation fails).

    .. code-block:: python

        manifest, problems = load_smoke_manifest(cfg)
    """
    path = Path(cfg["labels"]["smoke_manifest"])
    problems = [] if sha256_file(path) == cfg["labels"]["smoke_manifest_sha256"] else [
        "smoke manifest bytes differ from the verified Stage 2 manifest"]
    manifest = pd.read_parquet(path)
    return manifest, problems + validate_manifest(manifest)


@contextmanager
def open_label_cache(cfg: Mapping[str, Any]) -> Iterator[LabelCache]:
    """The A7 cache of this code/config identity under ``labels.a7_cache_dir``.

    .. code-block:: python

        with open_label_cache(cfg) as cache:
            labels, _ = cache.labels_for_view(view)
    """
    with LabelCache.open(cache_path(cfg["labels"]["a7_cache_dir"])) as cache:
        yield cache


def select_view(manifest: pd.DataFrame, uuid: str, alpha: int, depth: int, role: str, slot: str,
                source: str = "archive") -> pd.Series:
    """The single manifest view of one specimen, nominal α, depth, role and slot.

    Raises
    ------
    ValueError
        Unless exactly one view matches.

    .. code-block:: python

        view = select_view(manifest, uuid, 2, 260, "alpha105_E", "audit")
    """
    found = manifest[(manifest["uuid"] == uuid) & (manifest["nominal_alpha_mrad"] == alpha)
                     & (manifest["depth_A"] == depth) & (manifest["role"] == role) & (manifest["slot"] == slot)
                     & (manifest["source"] == source)]
    if len(found) != 1:
        raise ValueError(f"{len(found)} {source} views for {uuid} alpha {alpha} depth {depth} {role} slot {slot}")
    return found.iloc[0]


def stack_views(manifest: pd.DataFrame, uuid: str, alpha: int, role: str, slot: str,
                source: str = "archive") -> pd.DataFrame:
    """All depth views of one stack, in depth order.

    .. code-block:: python

        views = stack_views(manifest, uuid, 2, "baseline", "0")
    """
    views = manifest[(manifest["uuid"] == uuid) & (manifest["nominal_alpha_mrad"] == alpha)
                     & (manifest["role"] == role) & (manifest["slot"] == slot) & (manifest["source"] == source)]
    if views["candidate_id"].nunique() != 1:
        raise ValueError(f"{views['candidate_id'].nunique()} stacks for {uuid} alpha {alpha} {role} slot {slot}")
    return views.sort_values("depth_index").reset_index(drop=True)


def read_measurement(view: Mapping[str, Any]) -> tuple[np.ndarray, float]:
    """A view's clean linear ``dataMeas`` plane and its own probe sum (float64), read from its file.

    .. code-block:: python

        clean, probe_sum = read_measurement(view)
    """
    with h5py.File(view["path"], "r") as f:
        meas = np.ascontiguousarray(f[view["meas_key"]][:, :, int(view["depth_index"])])
        probe_sum = float(f[view["probe_key"]][()].sum(dtype=np.float64))
    return meas, probe_sum


def save_table(name: str, table: pd.DataFrame, stage_dir: Path = STAGE_DIR) -> Path:
    """Write ``reports/stage_03/<name>.csv`` atomically.

    .. code-block:: python

        save_table("optics", optics)
    """
    path = stage_dir / f"{name}.csv"
    replace_atomically(path, table.to_csv(index=False, lineterminator="\n"))
    return path


# ---------------------------------------------------------------------------------------------------------------------
# Center matching
# ---------------------------------------------------------------------------------------------------------------------


def match_centers(ref: np.ndarray, test: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One-to-one matches within ``radius`` px: maximum match count first, then minimum total distance.

    Parameters
    ----------
    ref, test : np.ndarray
        ``(n, 2)`` and ``(m, 2)`` (row, col) centers.
    radius : float
        Largest matched distance (inclusive).

    Returns
    -------
    tuple[np.ndarray, np.ndarray, np.ndarray]
        Matched reference indices, test indices and distances, sorted by reference index.

    .. code-block:: python

        ri, ti, d = match_centers(np.array([[10, 10], [10, 20]]), np.array([[10, 11], [11, 10]]), 2.0)
    """
    empty = (np.empty(0, dtype=int), np.empty(0, dtype=int), np.empty(0))
    if len(ref) == 0 or len(test) == 0:
        return empty
    neighbours = cKDTree(ref).query_ball_point(test, r=radius * (1 + 1e-9))
    ti = np.repeat(np.arange(len(test)), [len(n) for n in neighbours])
    ri = np.fromiter((i for n in neighbours for i in n), dtype=int, count=len(ti))
    d = np.hypot(ref[ri, 0] - test[ti, 0], ref[ri, 1] - test[ti, 1])
    keep = d <= radius
    ri, ti, d = ri[keep], ti[keep], d[keep]
    if len(ri) == 0:
        return empty
    # Candidate pairs form small connected groups; each group is an independent assignment problem.
    n = len(ref)
    graph = coo_matrix((np.ones(len(ri)), (ri, n + ti)), shape=(n + len(test), n + len(test)))
    component = connected_components(graph, directed=False)[1][ri]
    # A non-edge costs more than any feasible total distance, so fewer non-edges (more matches) always wins.
    big = 1.0 + radius * len(ri)
    out_r, out_t, out_d = [], [], []
    order = np.argsort(component, kind="stable")
    bounds = np.flatnonzero(np.diff(component[order])) + 1
    for group in np.split(order, bounds):
        if len(group) == 1:
            out_r.append(ri[group])
            out_t.append(ti[group])
            out_d.append(d[group])
            continue
        rs, ts = np.unique(ri[group]), np.unique(ti[group])
        cost = np.full((len(rs), len(ts)), big)
        cost[np.searchsorted(rs, ri[group]), np.searchsorted(ts, ti[group])] = d[group]
        a, b = linear_sum_assignment(cost)
        ok = cost[a, b] < big
        out_r.append(rs[a[ok]])
        out_t.append(ts[b[ok]])
        out_d.append(cost[a, b][ok])
    mr, mt, md = np.concatenate(out_r), np.concatenate(out_t), np.concatenate(out_d)
    sort = np.argsort(mr, kind="stable")
    return mr[sort], mt[sort], md[sort]


def _centers(labels: Labels) -> np.ndarray:
    return _centers_of(labels.peaks)


def _centers_of(table: pd.DataFrame) -> np.ndarray:
    return table[["row", "col"]].to_numpy(np.float64)


def compare_labels(ref: Labels, test: Labels, radius: float) -> dict[str, Any]:
    """Matched-center drift of ``test`` against ``ref``: gained/lost, precision/recall, displacement, weak/strong.

    Weak reference centers have ``I_G`` below the reference frame's median ``I_G``.

    .. code-block:: python

        drift = compare_labels(field0_labels, field1_labels, 2.0)
    """
    ri, ti, d = match_centers(_centers(ref), _centers(test), radius)
    n_ref, n_test, matched = len(ref.peaks), len(test.peaks), len(ri)
    strength = ref.peaks["I_G"].to_numpy()
    weak = strength < np.median(strength) if n_ref else np.zeros(0, dtype=bool)
    hit = np.zeros(n_ref, dtype=bool)
    hit[ri] = True
    gained = np.ones(n_test, dtype=bool)
    gained[ti] = False

    def ratio(a: float, b: float) -> float:
        return float(a / b) if b else float("nan")

    return {"n_ref": n_ref, "n_test": n_test, "matched": matched, "lost": n_ref - matched,
            "gained": n_test - matched, "precision": ratio(matched, n_test), "recall": ratio(matched, n_ref),
            "recall_weak": ratio(int((hit & weak).sum()), int(weak.sum())),
            "recall_strong": ratio(int((hit & ~weak).sum()), int((~weak).sum())),
            "disp_median_px": float(np.median(d)) if matched else float("nan"),
            "disp_p95_px": float(np.percentile(d, 95)) if matched else float("nan"),
            "disp_max_px": float(d.max()) if matched else float("nan"),
            "z_lost_median": float(np.median(ref.peaks["z"].to_numpy()[~hit])) if n_ref > matched else float("nan"),
            "z_gained_median": float(np.median(test.peaks["z"].to_numpy()[gained])) if n_test > matched
            else float("nan")}


# ---------------------------------------------------------------------------------------------------------------------
# Legacy fixtures (S3-01)
# ---------------------------------------------------------------------------------------------------------------------


def legacy_expected(legacy: Mapping[str, Any]) -> tuple[dict[str, list[tuple[str, ...]]], dict[str, Any]]:
    """The ordered reference A7 rows of both fixtures, with their provenance checks.

    Checks the copied compact file's SHA-256, that it equals the A7 rows of the original historical export in order,
    the per-fixture ordered-text SHA-256 recorded by 17_DINOexplora Stage 0, and the accepted counts.

    Returns
    -------
    tuple[dict, dict]
        ``{sample_id: [(rank, row, col, z, I_G) decimal strings, ...]}`` and the provenance checks.

    .. code-block:: python

        expected, provenance = legacy_expected(cfg["labels"]["legacy"])
    """
    ids = [f["sample_id"] for f in legacy["fixtures"]]
    compact: dict[str, list[tuple[str, ...]]] = {sid: [] for sid in ids}
    with gzip.open(legacy["expected"], "rt", encoding="ascii", newline="") as stream:
        for r in csv.DictReader(stream):
            compact[r["sample_id"]].append(tuple(r[k] for k in ("rank", *a7.PEAK_COLUMNS)))
    original: dict[str, list[tuple[str, ...]]] = {sid: [] for sid in ids}
    with open(legacy["original_export"], newline="", encoding="utf-8") as stream:
        for r in csv.DictReader(stream):
            if r["sample_id"] in original and r["setting"] == "A7":
                original[r["sample_id"]].append(tuple(r[k] for k in ("rank", "row", "col", "z", "intensity")))
    ordered = {sid: hashlib.sha256("".join(",".join(r) + "\n" for r in rows).encode("ascii")).hexdigest()
               for sid, rows in compact.items()}
    provenance = {
        "expected_sha256_ok": sha256_file(legacy["expected"]) == legacy["expected_sha256"],
        "original_export_sha256_ok": sha256_file(legacy["original_export"]) == legacy["original_export_sha256"],
        "compact_equals_original_export": compact == original,
        "ordered_sha256_ok": all(ordered[f["sample_id"]] == f["ordered_export_sha256"] for f in legacy["fixtures"]),
        "counts_ok": all(len(compact[f["sample_id"]]) == f["accepted"] for f in legacy["fixtures"]),
    }
    return compact, provenance


def _max_ulp(observed: np.ndarray, reference: np.ndarray) -> int:
    """Largest binary64 ULP distance between two nonnegative finite arrays."""
    x, y = observed.view(np.uint64), reference.view(np.uint64)
    return int((np.maximum(x, y) - np.minimum(x, y)).max(initial=0))


def legacy_fixtures(cfg: Mapping[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Re-derive A7 on the two historical frames and compare with the archived export.

    Requires the exact count, detector ranks and ``+inf`` z mask, and every finite value within ``max_ulp`` binary64
    ULPs of the archived decimal text (parsed with Python ``float``).

    Returns
    -------
    tuple[pd.DataFrame, dict[str, Any]]
        One row per fixture, and ``{"provenance": ..., "planes": {sample_id: (plane, result, expected_values)}}``.

    .. code-block:: python

        table, detail = legacy_fixtures(cfg)
    """
    legacy = cfg["labels"]["legacy"]
    expected, provenance = legacy_expected(legacy)
    rows, planes = [], {}
    for fx in legacy["fixtures"]:
        path = Path(cfg["paths"]["source"]) / fx["uuid"] / f"{fx['sim_id']}_training.h5"
        with h5py.File(path, "r") as f:
            plane = np.ascontiguousarray(f["dataPots"][:, :, fx["t_index"]])
            qx, qy, thickness = f["qx"][()].ravel(), f["qy"][()].ravel(), int(f["thicknesses"][fx["t_index"]])
        result = a7.detect_a7(plane, qx=qx, qy=qy, alpha_mrad=float(fx["alpha_mrad"]), energy_kV=300.0)
        reference = expected[fx["sample_id"]]
        ranks = np.asarray([int(r[0]) for r in reference])
        values = np.asarray([[float(t) for t in r[1:]] for r in reference], dtype=np.float64)
        row = {"sample_id": fx["sample_id"], "formula": fx["formula"], "alpha_mrad": fx["alpha_mrad"],
               "thickness_A": thickness, "path": str(path), "t_index": fx["t_index"],
               "plane_blake2b_64": hashlib.blake2b(plane.tobytes(), digest_size=8).hexdigest(),
               "plane_sha256": hashlib.sha256(plane.tobytes()).hexdigest(),
               "beam_radius_px": a7.direct_beam_radius_px(fx["alpha_mrad"]), "expected_count": len(reference),
               "observed_count": len(result.peaks), "ignored_pixels": int(result.ignore_mask.sum())}
        row["plane_digest_ok"] = row["plane_blake2b_64"] == fx["dataPots_blake2b_64"]
        row["thickness_ok"] = thickness == fx["thickness_A"]
        same_count = len(result.peaks) == len(reference)
        row["ranks_exact"] = bool(same_count and np.array_equal(result.detector_ranks, ranks))
        row["inf_mask_exact"] = True
        for i, column in enumerate(a7.PEAK_COLUMNS):
            if not same_count:
                row[f"max_ulp_{column}"], row[f"max_abs_{column}"] = np.nan, np.nan
                continue
            observed, target = result.peaks[column].to_numpy(), values[:, i]
            row["inf_mask_exact"] &= bool(np.array_equal(np.isposinf(observed), np.isposinf(target)))
            finite = np.isfinite(target) & np.isfinite(observed)
            row[f"max_ulp_{column}"] = _max_ulp(observed[finite], target[finite])
            row[f"max_abs_{column}"] = float(np.abs(observed[finite] - target[finite]).max(initial=0))
        ulps = [row[f"max_ulp_{c}"] for c in a7.PEAK_COLUMNS]
        row["passed"] = bool(row["plane_digest_ok"] and row["thickness_ok"] and row["ranks_exact"]
                             and row["inf_mask_exact"] and same_count and len(reference) == fx["accepted"]
                             and all(np.isfinite(u) and u <= legacy["max_ulp"] for u in ulps))
        rows.append(row)
        planes[fx["sample_id"]] = (plane, result, values)
    return pd.DataFrame(rows), {"provenance": provenance, "planes": planes}


# ---------------------------------------------------------------------------------------------------------------------
# Optics only (S3-01)
# ---------------------------------------------------------------------------------------------------------------------


def synthetic_annulus() -> pd.DataFrame:
    """A synthetic refined center between ``r_DB(alpha)`` and ``r_DB(1.05 alpha)`` at each nominal α.

    A symmetric Gaussian peak (σ = 1 px) on a zero plane, centered on an integer pixel inside the annulus, must be
    accepted at the nominal α and rejected (and ignored) at the effective α.

    .. code-block:: python

        assert synthetic_annulus()["passed"].all()
    """
    rows = []
    grid_r, grid_c = np.mgrid[0:256, 0:256]
    for alpha, (dr, dc) in ((1, (2, 3)), (2, (2, 6)), (4, (8, 8))):
        r0, c0 = a7.CENTER[0] + dr, a7.CENTER[1] + dc
        plane = np.exp(-((grid_r - r0) ** 2 + (grid_c - c0) ** 2) / 2.0).astype(np.float32)
        nominal = a7.detect_a7(plane, qx=a7.EXPECTED_Q, qy=a7.EXPECTED_Q, alpha_mrad=float(alpha), energy_kV=300.0)
        effective = a7.detect_a7(plane, qx=a7.EXPECTED_Q, qy=a7.EXPECTED_Q, alpha_mrad=1.05 * alpha, energy_kV=300.0)
        lo, hi = a7.direct_beam_radius_px(alpha), a7.direct_beam_radius_px(1.05 * alpha)
        refined = nominal.peaks[["row", "col"]].to_numpy()
        radius = float(np.hypot(*(refined[0] - a7.CENTER))) if len(refined) else float("nan")
        rows.append({"nominal_alpha_mrad": alpha, "alpha_eff_mrad": 1.05 * alpha, "r_db_nominal_px": lo,
                     "r_db_effective_px": hi, "peak_rc": f"({r0}, {c0})", "refined_radius_px": radius,
                     "accepted_nominal": len(nominal.peaks) == 1, "accepted_effective": len(effective.peaks) == 1,
                     "ignored_effective": bool(effective.ignore_mask[r0, c0]),
                     "passed": bool(lo < radius <= hi and len(nominal.peaks) == 1 and effective.peaks.empty
                                    and effective.ignore_mask[r0, c0] and not nominal.ignore_mask[r0, c0])})
    return pd.DataFrame(rows)


def optics_control(manifest: pd.DataFrame, cfg: Mapping[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Same field, changed optics: target identity, identical labels at fixed geometry, beam-mask accounting.

    For each audit specimen, nominal α and representative depth, the field-0 baseline (slot 0) and its four same-field
    audit stacks (defocus ±, astigmatism, 1.05 α) are each read from their own file, and A7 is run independently on
    each plane at the view's effective α. The 1.05 α view is also compared with the baseline at every other depth.
    With an identical target, every accepted-center difference must be a candidate with z >= 7 and edge >= 2 whose
    radius lies between the two beam radii, and every ignore-mask change must be the nearest pixel of such a center.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        One row per view, and one row per gained or lost center.

    .. code-block:: python

        optics, changes = optics_control(manifest, cfg)
    """
    audit = cfg["labels"]["audit"]
    depths = sorted(int(d) for d in manifest["depth_A"].unique())
    rows, changes = [], []
    for uuid in audit["uuids"]:
        for alpha in audit["alphas_mrad"]:
            for depth in depths:
                roles = OPTICS if depth in audit["depths_A"] else ("baseline", "alpha105_E")
                base = select_view(manifest, uuid, alpha, depth, "baseline", "0")
                base_plane, qx, qy = read_target_plane(base)
                base_meas, _ = read_measurement(base)
                base_labels = compute_labels(base_plane, qx, qy, view_key(base))
                table = a7.candidates(base_plane)
                r = np.hypot(table["row"] - a7.CENTER[0], table["col"] - a7.CENTER[1]).to_numpy()
                edge = np.minimum.reduce([table["row"], table["col"], 255 - table["row"], 255 - table["col"]])
                eligible = (table["z"].to_numpy() >= a7.Z_MIN) & (edge >= 2)
                for role in roles:
                    view = base if role == "baseline" else select_view(manifest, uuid, alpha, depth, role, "audit")
                    plane, qx, qy = read_target_plane(view)
                    meas, probe_sum = read_measurement(view)
                    labels = compute_labels(plane, qx, qy, view_key(view))
                    lo, hi = sorted((base_labels.beam_radius_px, labels.beam_radius_px))
                    annulus = set(np.flatnonzero(eligible & (r > lo) & (r <= hi)))
                    base_ranks = set(base_labels.peaks["rank"].astype(int))
                    view_ranks = set(labels.peaks["rank"].astype(int))
                    lost, gained = base_ranks - view_ranks, view_ranks - base_ranks
                    changed_px = {(int(np.rint(table["row"][k])), int(np.rint(table["col"][k]))) for k in lost | gained}
                    mask_diff = {tuple(p) for p in np.argwhere(labels.ignore_mask ^ base_labels.ignore_mask)}
                    kept = labels.peaks.drop(columns="rank").to_numpy()
                    base_kept = base_labels.peaks[~base_labels.peaks["rank"].astype(int).isin(lost)]
                    same_geometry = labels.key.alpha_eff_mrad == base_labels.key.alpha_eff_mrad
                    grow = labels.beam_radius_px > base_labels.beam_radius_px
                    rows.append({
                        "uuid": uuid, "formula": base["pretty_formula"], "nominal_alpha_mrad": alpha,
                        "depth_A": depth, "role": role, "slot": view["slot"], "field_id": view["field_id"],
                        "path": view["path"], "targets_sha256": view["targets_sha256"][:16],
                        "same_target_stack": view["targets_sha256"] == base["targets_sha256"],
                        "same_target_plane": labels.plane_sha256 == base_labels.plane_sha256,
                        "probe_sum": probe_sum,
                        "meas_rel_l2_vs_baseline": float(np.linalg.norm(meas.astype(np.float64) - base_meas)
                                                         / np.linalg.norm(base_meas.astype(np.float64))),
                        "alpha_eff_mrad": labels.key.alpha_eff_mrad, "beam_radius_px": labels.beam_radius_px,
                        "n_candidates": len(table), "n_accepted": len(labels.peaks), "n_ignored": int(
                            labels.ignore_mask.sum()), "same_geometry": same_geometry,
                        "identical_labels": (labels.centers_sha256() == base_labels.centers_sha256()
                                             and labels.mask_sha256() == base_labels.mask_sha256()),
                        "lost": len(lost), "gained": len(gained), "annulus_candidates": len(annulus),
                        "nearest_eligible_beyond_beam_px": float(r[eligible & (r > lo)].min(initial=np.inf)),
                        # A larger beam radius may only lose annulus centers; a smaller one may only gain them.
                        "changes_explained": ((lost == annulus and not gained) if grow
                                              else (gained == annulus and not lost)),
                        "kept_centers_identical": bool(np.array_equal(kept, base_kept.drop(columns="rank").to_numpy())),
                        "mask_changes_explained": mask_diff <= changed_px})
                    for kind, ranks in (("lost", lost), ("gained", gained)):
                        for k in sorted(ranks):
                            changes.append({"uuid": uuid, "formula": base["pretty_formula"],
                                            "nominal_alpha_mrad": alpha, "depth_A": depth, "role": role, "kind": kind,
                                            "rank": k, "row": table["row"][k], "col": table["col"][k],
                                            "radius_px": r[k], "z": table["z"][k], "I_G": table["I_G"][k],
                                            "r_db_baseline_px": base_labels.beam_radius_px,
                                            "r_db_view_px": labels.beam_radius_px, "in_annulus": k in annulus})
    optics = pd.DataFrame(rows)
    optics["passed"] = (optics["same_target_stack"] & optics["same_target_plane"] & optics["kept_centers_identical"]
                        & optics["changes_explained"] & optics["mask_changes_explained"]
                        & (optics["identical_labels"] | ~optics["same_geometry"]))
    return optics, pd.DataFrame(changes, columns=["uuid", "formula", "nominal_alpha_mrad", "depth_A", "role", "kind",
                                                  "rank", "row", "col", "radius_px", "z", "I_G",
                                                  "r_db_baseline_px", "r_db_view_px", "in_annulus"])


def recomputation_parity(manifest: pd.DataFrame, cfg: Mapping[str, Any], cache: LabelCache) -> pd.DataFrame:
    """A7 on this environment's regenerated targets vs the archive targets of the same field, at every depth.

    One row per field and depth (the two defocus signs share a target). Centers are matched one-to-one within the
    audit radius; matched centers must agree within ``recomputation_tolerance_px`` and any gained/lost center must
    sit within ``borderline`` of the z, beam or edge threshold.

    .. code-block:: python

        parity = recomputation_parity(manifest, cfg, cache)
    """
    audit = cfg["labels"]["audit"]
    generated = manifest[manifest["source"] == "generated"]
    rows = []
    for (uuid, alpha, field_id), group in generated.groupby(["uuid", "nominal_alpha_mrad", "field_id"], sort=True):
        role, slot = group.sort_values("role").iloc[0][["role", "slot"]]
        gen_views = stack_views(manifest, uuid, alpha, role, slot, "generated")
        arc_views = stack_views(manifest, uuid, alpha, role, slot, "archive")
        gen_stack, arc_stack = read_target_stack(gen_views.iloc[0]), read_target_stack(arc_views.iloc[0])
        for (_, g), (_, a) in zip(gen_views.iterrows(), arc_views.iterrows(), strict=True):
            if (g["field_id"], g["depth_A"]) != (a["field_id"], a["depth_A"]):
                raise ValueError(f"generated/archive views differ: {g['view_id']} {a['view_id']}")
            plane_g, plane_a = gen_stack.plane(g), arc_stack.plane(a)
            lab_g, _ = cache.labels_for_view(g, stack=gen_stack)
            lab_a, _ = cache.labels_for_view(a, stack=arc_stack)
            drift = compare_labels(lab_a, lab_g, audit["match_radius_px"])
            ri, ti, _ = match_centers(_centers(lab_a), _centers(lab_g), audit["match_radius_px"])
            unmatched = pd.concat([lab_a.peaks.drop(index=ri), lab_g.peaks.drop(index=ti)])
            radius = np.hypot(unmatched["row"] - a7.CENTER[0], unmatched["col"] - a7.CENTER[1])
            edge = np.minimum.reduce([unmatched["row"], unmatched["col"], 255 - unmatched["row"],
                                      255 - unmatched["col"]])
            tol = audit["borderline"]
            borderline = ((np.abs(unmatched["z"] - a7.Z_MIN) <= tol * a7.Z_MIN)
                          | (np.abs(radius - lab_a.beam_radius_px) <= tol) | (np.abs(edge - 2) <= tol))
            z_a, z_g = lab_a.peaks["z"].to_numpy()[ri], lab_g.peaks["z"].to_numpy()[ti]
            finite = np.isfinite(z_a) & np.isfinite(z_g)
            ig_a, ig_g = lab_a.peaks["I_G"].to_numpy()[ri], lab_g.peaks["I_G"].to_numpy()[ti]
            rows.append({"uuid": uuid, "formula": g["pretty_formula"], "nominal_alpha_mrad": alpha,
                         "depth_A": int(g["depth_A"]), "field_id": field_id, "role": role,
                         "alpha_eff_mrad": float(g["semiangle_effective_mrad"]),
                         "targets_generated": g["targets_sha256"][:16], "targets_archive": a["targets_sha256"][:16],
                         "plane_max_rel": float(np.abs(plane_g.astype(np.float64) - plane_a).max() / plane_a.max()),
                         "plane_bitwise_equal": bool(np.array_equal(plane_g, plane_a)),
                         "n_archive": drift["n_ref"], "n_generated": drift["n_test"], "matched": drift["matched"],
                         "lost": drift["lost"], "gained": drift["gained"], "disp_max_px": drift["disp_max_px"],
                         "z_max_rel": float(np.max(np.abs(z_g[finite] - z_a[finite]) / z_a[finite], initial=0)),
                         "I_G_max_rel": float(np.max(np.abs(ig_g - ig_a) / np.maximum(ig_a, 1e-30), initial=0)),
                         "unexplained_flips": int((~borderline).sum())})
    parity = pd.DataFrame(rows)
    parity["passed"] = ((parity["unexplained_flips"] == 0)
                        & (parity["disp_max_px"].fillna(0) <= audit["recomputation_tolerance_px"]))
    return parity


# ---------------------------------------------------------------------------------------------------------------------
# Thermal only (S3-02)
# ---------------------------------------------------------------------------------------------------------------------


def thermal_provenance(manifest: pd.DataFrame, cfg: Mapping[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Field and target provenance of every smoke stack, and per-specimen identity checks.

    For each stack: the target digest recomputed from its file equals the manifest's, its sidecar names the same field
    and target, and its manifest pairing is ``ok``. Per specimen and source: four distinct quartet fields with four
    distinct targets, one target per field across optics and α, and no target shared by two fields.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        One row per stack, and one row per specimen and source with the checks.

    .. code-block:: python

        stacks, checks = thermal_provenance(manifest, cfg)
    """
    stacks = manifest[manifest["uuid"].isin(cfg["labels"]["audit"]["uuids"])].drop_duplicates("candidate_id")
    rows = []
    for _, s in stacks.sort_values(["uuid", "source", "nominal_alpha_mrad", "slot", "role"]).iterrows():
        with h5py.File(s["path"], "r") as f:
            digest = array_digest(f[s["target_key"]][()])
        sidecar = json.loads(sidecar_path(Path(s["path"])).read_text())
        rows.append({"uuid": s["uuid"], "formula": s["pretty_formula"], "source": s["source"], "slot": s["slot"],
                     "role": s["role"], "nominal_alpha_mrad": int(s["nominal_alpha_mrad"]), "field_id": s["field_id"],
                     "field_sha256": s["field_sha256"], "targets_sha256": s["targets_sha256"], "path": s["path"],
                     "target_digest_ok": digest == s["targets_sha256"],
                     "sidecar_ok": (sidecar["identity"]["field_sha256"] == s["field_sha256"]
                                    and sidecar["targets_sha256"] == s["targets_sha256"]),
                     "pairing_ok": s["pairing"] == "ok",
                     "field_id_ok": s["field_id"] == "field-" + s["field_sha256"][:16]})
    table = pd.DataFrame(rows)
    checks = []
    for (uuid, source), group in table.groupby(["uuid", "source"]):
        quartet = group[group["slot"].isin(["0", "1", "2", "3"])]
        checks.append({"uuid": uuid, "formula": group["formula"].iloc[0], "source": source, "stacks": len(group),
                       "files_ok": bool((group[["target_digest_ok", "sidecar_ok", "pairing_ok", "field_id_ok"]]
                                         ).all(axis=None)),
                       "quartet_fields": int(quartet.drop_duplicates("slot")["field_id"].nunique()),
                       "quartet_targets": int(quartet.drop_duplicates("slot")["targets_sha256"].nunique()),
                       "one_target_per_field": bool((group.groupby("field_id")["targets_sha256"].nunique() == 1).all()),
                       "no_shared_target": bool((group.groupby("targets_sha256")["field_id"].nunique() == 1).all())})
    checks = pd.DataFrame(checks)
    checks["passed"] = (checks["files_ok"] & (checks["quartet_fields"] == 4) & (checks["quartet_targets"] == 4)
                        & checks["one_target_per_field"] & checks["no_shared_target"])
    return table, checks


def thermal_pairs(manifest: pd.DataFrame, cfg: Mapping[str, Any], cache: LabelCache) -> pd.DataFrame:
    """Map and A7 drift of quartet fields 1–3 against field 0, by specimen, nominal α and depth.

    ``geometry = "common"`` compares every field's target at the nominal α (thermal change only).
    ``geometry = "own"`` is added for slot 3, whose actual labels use its effective α (thermal + beam mask).

    .. code-block:: python

        pairs = thermal_pairs(manifest, cfg, cache)
    """
    audit = cfg["labels"]["audit"]
    radius = audit["match_radius_px"]
    rows = []
    for uuid in audit["uuids"]:
        for alpha in audit["alphas_mrad"]:
            views = {slot: stack_views(manifest, uuid, alpha, role, slot) for slot, role in QUARTET}
            stacks = {slot: read_target_stack(v.iloc[0]) for slot, v in views.items()}
            for t in range(len(views["0"])):
                ref_view = views["0"].iloc[t]
                ref_plane = stacks["0"].plane(ref_view).astype(np.float64)
                ref_labels, _ = cache.labels_for_view(ref_view, stack=stacks["0"])
                for slot, role in QUARTET[1:]:
                    view = views[slot].iloc[t]
                    plane = stacks[slot].plane(view).astype(np.float64)
                    rel_l2 = float(np.linalg.norm(plane - ref_plane) / np.linalg.norm(ref_plane))
                    geometries = [("common", float(alpha))]
                    if float(view["semiangle_effective_mrad"]) != float(alpha):
                        geometries.append(("own", float(view["semiangle_effective_mrad"])))
                    for geometry, alpha_eff in geometries:
                        labels, _ = cache.labels_for_view(view, alpha_eff_mrad=alpha_eff, stack=stacks[slot])
                        rows.append({"uuid": uuid, "formula": view["pretty_formula"], "nominal_alpha_mrad": alpha,
                                     "depth_A": int(view["depth_A"]), "depth_index": t, "slot": slot, "role": role,
                                     "geometry": geometry, "alpha_ref_mrad": float(alpha), "alpha_test_mrad": alpha_eff,
                                     "field_ref": ref_view["field_id"], "field_test": view["field_id"],
                                     "target_ref": ref_view["targets_sha256"][:16],
                                     "target_test": view["targets_sha256"][:16], "rel_l2": rel_l2,
                                     **compare_labels(ref_labels, labels, radius)})
    return pd.DataFrame(rows)


def drift_summary(pairs: pd.DataFrame, bands: Mapping[str, Sequence[int]]) -> pd.DataFrame:
    """Pooled drift by geometry, slot, nominal α and depth band (both specimens together).

    .. code-block:: python

        summary = drift_summary(pairs, cfg["cohort"]["depth_bands_A"])
    """
    band = pd.Series("", index=pairs.index)
    for name, (lo, hi) in bands.items():
        band[(pairs["depth_A"] >= lo) & (pairs["depth_A"] <= hi)] = name
    grouped = pairs.assign(band=band).groupby(["geometry", "slot", "role", "nominal_alpha_mrad", "band"], sort=True)
    out = grouped.agg(frames=("rel_l2", "size"), rel_l2_mean=("rel_l2", "mean"), rel_l2_max=("rel_l2", "max"),
                      n_ref=("n_ref", "sum"), n_test=("n_test", "sum"), matched=("matched", "sum"),
                      lost=("lost", "sum"), gained=("gained", "sum"), recall_min=("recall", "min"),
                      disp_median_px=("disp_median_px", "median"), disp_max_px=("disp_max_px", "max")).reset_index()
    out.insert(out.columns.get_loc("recall_min"), "precision", out["matched"] / out["n_test"])
    out.insert(out.columns.get_loc("recall_min"), "recall", out["matched"] / out["n_ref"])
    return out


def quartet_summary(pairs: pd.DataFrame) -> pd.DataFrame:
    """The actual quartet labels against slot 0: slots 1–2 at common geometry and slot 3 at its own α, by nominal α.

    .. code-block:: python

        quartet_summary(pairs)
    """
    actual = pairs[(pairs["slot"] != "3") | (pairs["geometry"] == "own")]
    grouped = actual.groupby(["nominal_alpha_mrad", "slot", "role", "geometry"], sort=True)
    out = grouped.agg(frames=("rel_l2", "size"), n_ref=("n_ref", "sum"), n_test=("n_test", "sum"),
                      matched=("matched", "sum"), lost=("lost", "sum"), gained=("gained", "sum"),
                      recall_weak_mean=("recall_weak", "mean"), recall_strong_mean=("recall_strong", "mean"),
                      disp_median_px=("disp_median_px", "median"), disp_p95_max_px=("disp_p95_px", "max")
                      ).reset_index()
    out.insert(out.columns.get_loc("recall_weak_mean"), "precision", out["matched"] / out["n_test"])
    out.insert(out.columns.get_loc("recall_weak_mean"), "recall", out["matched"] / out["n_ref"])
    return out


def regression_check(pairs: pd.DataFrame, cfg: Mapping[str, Any]) -> dict[str, Any]:
    """The prompt's ThB6 regression: rel. L2 of the field-1 vs field-0 baseline targets at 260 Å, 2 mrad.

    .. code-block:: python

        regression_check(pairs, cfg)["passed"]
    """
    reg = cfg["labels"]["audit"]["regression"]
    hit = pairs[(pairs["uuid"] == reg["uuid"]) & (pairs["nominal_alpha_mrad"] == reg["alpha_mrad"])
                & (pairs["depth_A"] == reg["depth_A"]) & (pairs["slot"] == "1") & (pairs["geometry"] == "common")]
    observed = float(hit["rel_l2"].iloc[0]) if len(hit) == 1 else float("nan")
    return {"expected": reg["rel_l2"], "observed": observed, "tolerance": reg["tolerance"],
            "passed": bool(abs(observed - reg["rel_l2"]) <= reg["tolerance"])}


# ---------------------------------------------------------------------------------------------------------------------
# Noise only and mispairing (S3-03)
# ---------------------------------------------------------------------------------------------------------------------


def noise_views(manifest: pd.DataFrame, cfg: Mapping[str, Any]) -> list[pd.Series]:
    """The noise-control views: each audit specimen and depth at the figure α, field-0 baseline and 1.05 α.

    .. code-block:: python

        views = noise_views(manifest, cfg)
    """
    audit = cfg["labels"]["audit"]
    alpha = audit["figure"]["alpha_mrad"]
    return [select_view(manifest, uuid, alpha, depth, role, "0" if role == "baseline" else "audit")
            for uuid in audit["uuids"] for depth in audit["depths_A"] for role in audit["noise_roles"]]


def noise_control(manifest: pd.DataFrame, cfg: Mapping[str, Any], cache: LabelCache) -> pd.DataFrame:
    """Count the same clean frame at three doses (two replicas each) and re-read its target and labels every time.

    Each realization records the digest of the target plane, the ordered centers, the mask and the counted frame,
    the total counts against ``D sum(I) / sum(P)`` in Poisson standard deviations, and whether the cached labels
    equal a fresh A7 run on the same plane.

    .. code-block:: python

        noise = noise_control(manifest, cfg, cache)
    """
    audit = cfg["labels"]["audit"]
    doses = [dose_quantile(audit["doses"]["low"], audit["doses"]["high"], q) for q in audit["doses"]["quantiles"]]
    rows = []
    for v, view in enumerate(noise_views(manifest, cfg)):
        clean, probe_sum = read_measurement(view)
        clean_sha = hashlib.sha256(clean.tobytes()).hexdigest()
        plane, qx, qy = read_target_plane(view)
        fresh = compute_labels(plane, qx, qy, view_key(view))
        for d, dose in enumerate(doses):
            for rep in range(audit["count_replicas"]):
                counted = count_frame(clean, probe_sum, dose, np.random.default_rng([audit["count_seed"], v, d, rep]))
                labels, created = cache.labels_for_view(view)
                verify_pairing(view, labels)
                scale = dose / probe_sum
                total = float(np.rint(counted.astype(np.float64) * scale).sum())
                expected = dose * float(clean.sum(dtype=np.float64)) / probe_sum
                rows.append({"uuid": view["uuid"], "formula": view["pretty_formula"],
                             "nominal_alpha_mrad": int(view["nominal_alpha_mrad"]), "depth_A": int(view["depth_A"]),
                             "role": view["role"], "alpha_eff_mrad": float(view["semiangle_effective_mrad"]),
                             "view_id": view["view_id"], "dose": dose, "dose_quantile": audit["doses"]["quantiles"][d],
                             "replica": rep, "probe_sum": probe_sum,
                             "probe_sum_ok": probe_sum == float(view["probe_sum"]),
                             "clean_unchanged": hashlib.sha256(clean.tobytes()).hexdigest() == clean_sha,
                             "counted_sha256": hashlib.sha256(counted.tobytes()).hexdigest(),
                             "total_counts": total, "expected_counts": expected,
                             "count_z": (total - expected) / np.sqrt(expected),
                             "target_plane_sha256": labels.plane_sha256, "centers_sha256": labels.centers_sha256(),
                             "mask_sha256": labels.mask_sha256(), "labels_digest": labels.digest(),
                             "n_accepted": len(labels.peaks), "cache_created": created,
                             "cache_equals_fresh": labels.digest() == fresh.digest()})
    return pd.DataFrame(rows)


def noise_summary(noise: pd.DataFrame) -> pd.DataFrame:
    """One row per noise view: identical labels across all realizations, distinct counted frames, count agreement.

    .. code-block:: python

        noise_summary(noise_control(manifest, cfg, cache))
    """
    out = noise.groupby(["formula", "depth_A", "role"], sort=False).agg(
        realizations=("dose", "size"), doses=("dose", "nunique"), n_accepted=("n_accepted", "first"),
        target_planes=("target_plane_sha256", "nunique"), center_lists=("centers_sha256", "nunique"),
        masks=("mask_sha256", "nunique"), label_records=("labels_digest", "nunique"),
        counted_frames=("counted_sha256", "nunique"), max_abs_count_z=("count_z", lambda z: float(np.abs(z).max())),
        cache_equals_fresh=("cache_equals_fresh", "all"), probe_sum_ok=("probe_sum_ok", "all"),
        clean_unchanged=("clean_unchanged", "all")).reset_index()
    out["passed"] = ((out["target_planes"] == 1) & (out["center_lists"] == 1) & (out["masks"] == 1)
                     & (out["label_records"] == 1) & (out["counted_frames"] == out["realizations"])
                     & (out["doses"] >= 3) & (out["max_abs_count_z"] <= 5) & out["cache_equals_fresh"]
                     & out["probe_sum_ok"] & out["clean_unchanged"])
    return out


def mispair_control(manifest: pd.DataFrame, cfg: Mapping[str, Any], cache: LabelCache) -> pd.DataFrame:
    """Deliberately mispaired inputs on the ThB6 regression frame must each raise :class:`PairingError`.

    Scenarios: the correct pairing (must pass), field-1 labels on the field-0 view, the field-0 view pointing at the
    field-1 file, a depth index off by one, labels of the next depth, the nominal α recorded for an ``alpha105_E``
    view, nominal-α labels on that view and the effective α recorded for a baseline view.

    .. code-block:: python

        mispair = mispair_control(manifest, cfg, cache)
        assert mispair["passed"].all()
    """
    reg = cfg["labels"]["audit"]["regression"]
    conditions = cfg["generation"]["conditions_dir"]
    uuid, alpha, depth = reg["uuid"], reg["alpha_mrad"], reg["depth_A"]
    v0 = select_view(manifest, uuid, alpha, depth, "baseline", "0")
    v1 = select_view(manifest, uuid, alpha, depth, "defocus_p_B", "1")
    v3 = select_view(manifest, uuid, alpha, depth, "alpha105_E", "audit")
    next_depth = select_view(manifest, uuid, alpha, depth + 20, "baseline", "0")
    labels0, _ = cache.labels_for_view(v0)
    labels1, _ = cache.labels_for_view(v1)
    labels_next, _ = cache.labels_for_view(next_depth)
    labels3, _ = cache.labels_for_view(v3)
    labels3_nominal, _ = cache.labels_for_view(v3, alpha_eff_mrad=float(alpha))

    def altered(view: pd.Series, **changes: Any) -> pd.Series:
        out = view.copy()
        for name, value in changes.items():
            out[name] = value
        return out

    def full_check(view: pd.Series, labels: Labels | None = None) -> None:
        check_view_optics(view, conditions)
        found, _ = cache.labels_for_view(view) if labels is None else (labels, False)
        verify_pairing(view, found)

    scenarios = [
        ("correct pairing (control)", "none", lambda: full_check(v0), labels0, labels0),
        ("field swap: field-1 labels on the field-0 view", "field", lambda: full_check(v0, labels1), labels1, labels0),
        ("target pointer swap: field-0 view reads the field-1 file", "target pointer",
         lambda: full_check(altered(v0, path=v1["path"])), None, labels0),
        ("depth swap: depth index + 1, depth still 260 A", "depth",
         lambda: full_check(altered(v0, depth_index=int(v0["depth_index"]) + 1)), None, labels0),
        ("depth swap: 280 A labels on the 260 A view", "depth", lambda: full_check(v0, labels_next), labels_next,
         labels0),
        ("nominal alpha recorded for the alpha105_E view", "alpha",
         lambda: full_check(altered(v3, semiangle_effective_mrad=float(alpha))), None, labels3),
        ("nominal-alpha labels on the alpha105_E view", "alpha", lambda: full_check(v3, labels3_nominal),
         labels3_nominal, labels3),
        ("effective alpha recorded for the baseline view", "alpha",
         lambda: full_check(altered(v0, semiangle_effective_mrad=float(v3["semiangle_effective_mrad"]))), None,
         labels0),
    ]
    rows = []
    for name, swapped, run, attached, correct in scenarios:
        try:
            run()
            caught, error = False, ""
        except PairingError as exc:
            caught, error = True, str(exc)
        expect = swapped != "none"
        rows.append({"scenario": name, "swapped": swapped, "expected_caught": expect, "caught": caught,
                     "error": error[:300],
                     "attached_labels_differ": (None if attached is None or not expect
                                                else attached.centers_sha256() != correct.centers_sha256()),
                     "passed": caught == expect})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# Figures (imshow origin="upper", x = col, y = row)
# ---------------------------------------------------------------------------------------------------------------------


def _window(plane: np.ndarray) -> np.ndarray:
    """The fixed log window w of one linear plane, before the channel normalization."""
    return np.clip(np.log1p(plane.astype(np.float64) / OFFSET) / np.log1p(CEILING / OFFSET), 0, 1)


def _log(plane: np.ndarray) -> np.ndarray:
    return np.log10(np.maximum(plane.astype(np.float64), 1e-12))


def _limits(planes: Sequence[np.ndarray]) -> tuple[float, float]:
    low, high = np.percentile(np.concatenate([_log(p).ravel() for p in planes]), [1, 99.9])
    return float(low), float(high)


def _canvas(rows: int, cols: int, width: float = 2.7, height: float = 2.6) -> tuple[Figure, np.ndarray]:
    fig = Figure(figsize=(width * cols + 0.6, height * rows + 0.6), layout="constrained")
    FigureCanvasAgg(fig)
    return fig, fig.subplots(rows, cols, squeeze=False)


def _bare(ax: Any) -> None:
    ax.set_xticks([])
    ax.set_yticks([])


def _beam(ax: Any, radius: float, style: str = "-", color: str = "white") -> None:
    ax.add_patch(Circle((a7.CENTER[1], a7.CENTER[0]), radius, fill=False, ec=color, ls=style, lw=0.9))


def _points(ax: Any, rc: np.ndarray, **style: Any) -> None:
    if len(rc):
        ax.scatter(rc[:, 1], rc[:, 0], **style)


def _save(fig: Figure, records: list[dict[str, Any]], name: str, figures: Path) -> Path:
    figures.mkdir(parents=True, exist_ok=True)
    png = figures / f"{name}.png"
    fig.savefig(png, dpi=110)
    replace_atomically(figures / f"{name}.csv", pd.DataFrame(records).to_csv(index=False, lineterminator="\n"))
    return png


def legacy_figure(table: pd.DataFrame, detail: Mapping[str, Any], figures: Path = FIGURES) -> Path:
    """Both legacy frames: log10 ``dataPots`` with the ported A7 centers (circles) over the archived ones (crosses).

    .. code-block:: python

        legacy_figure(table, detail)
    """
    fig, axes = _canvas(1, len(table), width=4.6, height=4.4)
    records = []
    for ax, (_, row) in zip(axes[0], table.iterrows(), strict=True):
        plane, result, values = detail["planes"][row["sample_id"]]
        low, high = _limits([plane])
        ax.imshow(_log(plane), origin="upper", cmap="magma", vmin=low, vmax=high)
        _points(ax, values[:, :2], marker="+", s=30, c=ORANGE, lw=0.8, label="archived A7")
        _points(ax, result.peaks[["row", "col"]].to_numpy(), marker="o", s=14, facecolors="none", edgecolors=SKY,
                lw=0.6, label="ported A7")
        _beam(ax, row["beam_radius_px"])
        ax.set_title(f"{row['sample_id']} · {row['formula']} · {row['alpha_mrad']} mrad · {row['thickness_A']} Å\n"
                     f"{row['observed_count']}/{row['expected_count']} centers · max ULP "
                     f"{max(row[f'max_ulp_{c}'] for c in a7.PEAK_COLUMNS)}", fontsize=8)
        ax.set_xlabel("x = col (px)", fontsize=8)
        ax.set_ylabel("y = row (px)", fontsize=8)
        records.append({"panel": row["sample_id"], "kind": "panel", "path": row["path"], "dataset": "dataPots",
                        "t_index": row["t_index"], "plane_sha256": row["plane_sha256"], "vmin_log10": low,
                        "vmax_log10": high, "beam_radius_px": row["beam_radius_px"]})
        for (r, c, z, ig), rank in zip(result.peaks[a7.PEAK_COLUMNS].to_numpy(), result.detector_ranks, strict=True):
            records.append({"panel": row["sample_id"], "kind": "ported", "rank": int(rank), "row": r, "col": c,
                            "z": z, "I_G": ig})
    axes[0, 0].legend(loc="lower left", fontsize=7)
    fig.suptitle("Legacy A7 fixtures: ported vs archived centers (log10 dataPots, origin upper)", fontsize=10)
    return _save(fig, records, "train_legacy_a7_fixtures", figures)


def optics_figure(manifest: pd.DataFrame, cfg: Mapping[str, Any], uuid: str, figures: Path = FIGURES) -> Path:
    """Same field, five optics at the figure α and depth: input w, target with A7, and a zoom on the beam annulus.

    .. code-block:: python

        optics_figure(manifest, cfg, uuid)
    """
    fig_cfg = cfg["labels"]["audit"]["figure"]
    alpha, depth = fig_cfg["alpha_mrad"], fig_cfg["depth_A"]
    views = [select_view(manifest, uuid, alpha, depth, role, "0" if role == "baseline" else "audit")
             for role in OPTICS]
    planes = [read_target_plane(v) for v in views]
    labels = [compute_labels(p, qx, qy, view_key(v)) for v, (p, qx, qy) in zip(views, planes, strict=True)]
    low, high = _limits([p[0] for p in planes])
    fig, axes = _canvas(3, len(views))
    records = []
    base_ranks = set(labels[0].peaks["rank"].astype(int))
    for c, (view, (plane, _, _), lab) in enumerate(zip(views, planes, labels, strict=True)):
        meas, _ = read_measurement(view)
        accepted = _centers(lab)
        lost_ranks = base_ranks - set(lab.peaks["rank"].astype(int))
        lost = labels[0].peaks[labels[0].peaks["rank"].astype(int).isin(lost_ranks)]
        axes[0, c].imshow(_window(meas), origin="upper", cmap="viridis", vmin=0, vmax=1)
        axes[0, c].set_title(f"{view['role']} · α {view['semiangle_effective_mrad']:g} mrad\n"
                             f"{view['field_id'][:14]} · ΣP {float(view['probe_sum']):.4f}", fontsize=8)
        for ax in axes[1:, c]:
            ax.imshow(_log(plane), origin="upper", cmap="magma", vmin=low, vmax=high)
            _points(ax, np.argwhere(lab.ignore_mask), marker=".", s=2, c="0.65", lw=0)
            _points(ax, accepted, marker="o", s=12, facecolors="none", edgecolors=SKY, lw=0.6)
            _points(ax, _centers_of(lost), marker="x", s=40, c=VERMILLION, lw=1.2)
            _beam(ax, labels[0].beam_radius_px, "--")
            _beam(ax, lab.beam_radius_px)
        axes[1, c].set_title(f"dataPots {view['targets_sha256'][:12]} · {len(lab.peaks)} A7", fontsize=8)
        axes[2, c].set_xlim(a7.CENTER[1] - 20, a7.CENTER[1] + 20)
        axes[2, c].set_ylim(a7.CENTER[0] + 20, a7.CENTER[0] - 20)
        axes[2, c].set_title(f"zoom ±20 px · lost {len(lost)}", fontsize=8)
        for ax in axes[:, c]:
            _bare(ax)
        records.append({"panel": view["role"], "kind": "panel", "view_id": view["view_id"], "path": view["path"],
                        "dataset": f"{view['meas_key']}, {view['target_key']}", "depth_index": int(view["depth_index"]),
                        "targets_sha256": view["targets_sha256"], "plane_sha256": lab.plane_sha256,
                        "alpha_eff_mrad": lab.key.alpha_eff_mrad, "beam_radius_px": lab.beam_radius_px,
                        "w_limits": "0,1", "vmin_log10": low, "vmax_log10": high, "n_accepted": len(lab.peaks),
                        "n_ignored": int(lab.ignore_mask.sum()), "mask_sha256": lab.mask_sha256()})
        for kind, table in (("accepted", lab.peaks), ("lost", lost)):
            for _, p in table.iterrows():
                records.append({"panel": view["role"], "kind": kind, "rank": int(p["rank"]), "row": p["row"],
                                "col": p["col"], "z": p["z"], "I_G": p["I_G"]})
    axes[0, 0].set_ylabel(f"input w (clean)\n{depth} Å", fontsize=9)
    axes[1, 0].set_ylabel("log10 dataPots + A7", fontsize=9)
    axes[2, 0].set_ylabel("beam annulus zoom", fontsize=9)
    formula = views[0]["pretty_formula"]
    fig.suptitle(f"Optics only · train {formula} {uuid[:8]} · field 0 · nominal α {alpha} mrad · {depth} Å · "
                 "circles A7, × lost at 1.05 α, grey ignored; dashed r_DB(α), solid r_DB(view)", fontsize=9)
    return _save(fig, records, f"train_optics_{uuid}_a{alpha}_d{depth}", figures)


def thermal_figure(manifest: pd.DataFrame, cfg: Mapping[str, Any], uuid: str, cache: LabelCache,
                   figures: Path = FIGURES) -> Path:
    """Four quartet fields at the figure α and depth: each slot's input w and its target with A7 at common geometry.

    Matched centers are circles, centers gained against field 0 triangles and field-0 centers lost crosses.

    .. code-block:: python

        thermal_figure(manifest, cfg, uuid, cache)
    """
    audit = cfg["labels"]["audit"]
    alpha, depth, radius = audit["figure"]["alpha_mrad"], audit["figure"]["depth_A"], audit["match_radius_px"]
    views = [select_view(manifest, uuid, alpha, depth, role, slot) for slot, role in QUARTET]
    planes = [read_target_plane(v)[0] for v in views]
    labels = [cache.labels_for_view(v, alpha_eff_mrad=float(alpha))[0] for v in views]
    low, high = _limits(planes)
    fig, axes = _canvas(2, len(views))
    records = []
    ref = labels[0]
    for c, (view, plane, lab) in enumerate(zip(views, planes, labels, strict=True)):
        meas, _ = read_measurement(view)
        ri, ti, d = match_centers(_centers(ref), _centers(lab), radius)
        gained = np.setdiff1d(np.arange(len(lab.peaks)), ti)
        lost = np.setdiff1d(np.arange(len(ref.peaks)), ri)
        rel = float(np.linalg.norm(plane.astype(np.float64) - planes[0]) / np.linalg.norm(planes[0].astype(np.float64)))
        axes[0, c].imshow(_window(meas), origin="upper", cmap="viridis", vmin=0, vmax=1)
        axes[0, c].set_title(f"slot {view['slot']} · {view['role']} · α {view['semiangle_effective_mrad']:g}\n"
                             f"{view['field_id'][:14]}", fontsize=8)
        ax = axes[1, c]
        ax.imshow(_log(plane), origin="upper", cmap="magma", vmin=low, vmax=high)
        _points(ax, _centers(lab)[ti], marker="o", s=12, facecolors="none", edgecolors=SKY, lw=0.6)
        _points(ax, _centers(lab)[gained], marker="^", s=24, c=ORANGE, lw=0)
        _points(ax, _centers(ref)[lost], marker="x", s=30, c=VERMILLION, lw=1.0)
        _beam(ax, lab.beam_radius_px)
        ax.set_title(f"rel L2 {rel:.4f} · matched {len(ri)}\n+{len(gained)} / −{len(lost)} vs field 0 "
                     f"({len(ref.peaks)})", fontsize=8)
        for a in axes[:, c]:
            _bare(a)
        records.append({"panel": f"slot {view['slot']}", "kind": "panel", "view_id": view["view_id"],
                        "path": view["path"], "depth_index": int(view["depth_index"]),
                        "targets_sha256": view["targets_sha256"], "alpha_labels_mrad": float(alpha),
                        "w_limits": "0,1", "vmin_log10": low, "vmax_log10": high, "rel_l2": rel,
                        "matched": len(ri), "gained": len(gained), "lost": len(lost)})
        for k, (i, j) in enumerate(zip(ri, ti, strict=True)):
            records.append({"panel": f"slot {view['slot']}", "kind": "matched", "row": lab.peaks["row"][j],
                            "col": lab.peaks["col"][j], "z": lab.peaks["z"][j], "I_G": lab.peaks["I_G"][j],
                            "ref_row": ref.peaks["row"][i], "ref_col": ref.peaks["col"][i], "distance_px": d[k]})
        for kind, table, index in (("gained", lab.peaks, gained), ("lost", ref.peaks, lost)):
            for j in index:
                records.append({"panel": f"slot {view['slot']}", "kind": kind, "row": table["row"][j],
                                "col": table["col"][j], "z": table["z"][j], "I_G": table["I_G"][j]})
    axes[0, 0].set_ylabel(f"input w (clean, own optics)\n{depth} Å", fontsize=9)
    axes[1, 0].set_ylabel(f"log10 dataPots + A7 at {alpha} mrad", fontsize=9)
    fig.suptitle(f"Thermal only · train {views[0]['pretty_formula']} {uuid[:8]} · quartet fields 0–3 · common α "
                 f"{alpha} mrad · ○ matched ≤{radius:g} px, ▲ gained, × lost vs field 0", fontsize=9)
    return _save(fig, records, f"train_thermal_{uuid}_a{alpha}_d{depth}", figures)


def thermal_drift_figure(pairs: pd.DataFrame, figures: Path = FIGURES) -> Path:
    """Map L2, recall, precision and median matched displacement versus depth for fields 1–3 (common geometry).

    .. code-block:: python

        thermal_drift_figure(pairs)
    """
    common = pairs[pairs["geometry"] == "common"]
    alphas = sorted(common["nominal_alpha_mrad"].unique())
    metrics = (("rel_l2", "rel. L2 vs field 0"), ("recall", "recall"), ("precision", "precision"),
               ("disp_median_px", "median matched shift (px)"))
    colors = {"1": BLUE, "2": GREEN, "3": PURPLE}
    styles = dict(zip(sorted(common["formula"].unique()), ("-", "--", ":"), strict=False))
    fig, axes = _canvas(len(alphas), len(metrics), width=3.2, height=2.4)
    for r, alpha in enumerate(alphas):
        for c, (metric, label) in enumerate(metrics):
            ax = axes[r, c]
            for (formula, slot), g in common[common["nominal_alpha_mrad"] == alpha].groupby(["formula", "slot"]):
                ax.plot(g["depth_A"], g[metric], styles[formula], color=colors[slot], lw=1.1,
                        label=f"{formula} slot {slot}")
            ax.set_title(f"α {alpha} mrad · {label}", fontsize=8)
            ax.tick_params(labelsize=7)
            if r == len(alphas) - 1:
                ax.set_xlabel("depth (Å)", fontsize=8)
    axes[0, -1].legend(fontsize=6, loc="best")
    fig.suptitle("Thermal drift of quartet fields 1–3 against field 0, A7 at common nominal α", fontsize=10)
    columns = ["formula", "uuid", "nominal_alpha_mrad", "slot", "role", "depth_A", *(m for m, _ in metrics),
               "matched", "lost", "gained"]
    return _save(fig, common[columns].to_dict("records"), "train_thermal_drift_aggregate", figures)


def noise_figure(manifest: pd.DataFrame, cfg: Mapping[str, Any], uuid: str, cache: LabelCache,
                 figures: Path = FIGURES) -> Path:
    """One clean frame and its first-replica counts at the three doses, all with the same A7 overlay, plus its target.

    .. code-block:: python

        noise_figure(manifest, cfg, uuid, cache)
    """
    audit = cfg["labels"]["audit"]
    alpha, depth = audit["figure"]["alpha_mrad"], audit["figure"]["depth_A"]
    view = select_view(manifest, uuid, alpha, depth, "baseline", "0")
    v = next(i for i, n in enumerate(noise_views(manifest, cfg)) if n["view_id"] == view["view_id"])
    doses = [dose_quantile(audit["doses"]["low"], audit["doses"]["high"], q) for q in audit["doses"]["quantiles"]]
    clean, probe_sum = read_measurement(view)
    plane, _, _ = read_target_plane(view)
    labels, _ = cache.labels_for_view(view)
    frames = [("clean", None, clean)] + [
        (f"D = {dose:.3g} e⁻", dose, count_frame(clean, probe_sum, dose,
                                                 np.random.default_rng([audit["count_seed"], v, d, 0])))
        for d, dose in enumerate(doses)]
    fig, axes = _canvas(1, len(frames) + 1)
    records = []
    centers = _centers(labels)
    for c, (name, dose, frame) in enumerate(frames):
        ax = axes[0, c]
        ax.imshow(_window(frame), origin="upper", cmap="viridis", vmin=0, vmax=1)
        _points(ax, centers, marker="o", s=12, facecolors="none", edgecolors=ORANGE, lw=0.6)
        ax.set_title(f"{name}\nlabels {labels.digest()[:12]}", fontsize=8)
        _bare(ax)
        records.append({"panel": name, "kind": "panel", "view_id": view["view_id"], "path": view["path"],
                        "dataset": view["meas_key"], "depth_index": int(view["depth_index"]), "dose": dose,
                        "seed": None if dose is None else f"[{audit['count_seed']}, {v}, {doses.index(dose)}, 0]",
                        "frame_sha256": hashlib.sha256(frame.tobytes()).hexdigest(), "w_limits": "0,1",
                        "labels_digest": labels.digest()})
    low, high = _limits([plane])
    ax = axes[0, -1]
    ax.imshow(_log(plane), origin="upper", cmap="magma", vmin=low, vmax=high)
    _points(ax, centers, marker="o", s=12, facecolors="none", edgecolors=SKY, lw=0.6)
    _beam(ax, labels.beam_radius_px)
    ax.set_title(f"dataPots {view['targets_sha256'][:12]}\n{len(labels.peaks)} A7 (same for all)", fontsize=8)
    _bare(ax)
    records.append({"panel": "dataPots", "kind": "panel", "view_id": view["view_id"], "path": view["path"],
                    "dataset": view["target_key"], "depth_index": int(view["depth_index"]),
                    "frame_sha256": labels.plane_sha256, "vmin_log10": low, "vmax_log10": high,
                    "labels_digest": labels.digest()})
    for _, p in labels.peaks.iterrows():
        records.append({"panel": "all", "kind": "accepted", "rank": int(p["rank"]), "row": p["row"], "col": p["col"],
                        "z": p["z"], "I_G": p["I_G"]})
    fig.suptitle(f"Noise only · train {view['pretty_formula']} {uuid[:8]} · field 0 baseline · {alpha} mrad · "
                 f"{depth} Å · input w with the view's A7 centers", fontsize=9)
    return _save(fig, records, f"train_noise_{uuid}_a{alpha}_d{depth}", figures)


# ---------------------------------------------------------------------------------------------------------------------
# Check rows and report
# ---------------------------------------------------------------------------------------------------------------------


def _ok(flag: Any) -> str:
    return "PASS" if bool(flag) else "FAIL"


def s3_01_row(legacy: pd.DataFrame, provenance: Mapping[str, bool], optics: pd.DataFrame, synthetic: pd.DataFrame,
              parity: pd.DataFrame, cfg: Mapping[str, Any]) -> CheckRow:
    """S3-01: both legacy fixtures reproduced, and every same-field optical label difference explained by the beam mask.

    .. code-block:: python

        row = s3_01_row(legacy, detail["provenance"], optics, synthetic, parity, cfg)
    """
    max_ulp = cfg["labels"]["legacy"]["max_ulp"]
    expected = (f"legacy P46204 (278) and P37236 (579): count, detector ranks and +inf mask exact, values within "
                f"{max_ulp} binary64 ULP, fixture provenance verified; same field: one target stack and plane for "
                "baseline/defocus±/astig/1.05α, identical labels at identical effective α, every 1.05α gain/loss a "
                "z>=7, edge>=2 candidate in (r_DB(α), r_DB(1.05α)] and every ignore-mask change its pixel; synthetic "
                "center in the annulus accepted at α, ignored at 1.05α; regenerated vs archive targets: matched "
                f"centers within {cfg['labels']['audit']['recomputation_tolerance_px']} px, no unexplained flips")
    same = optics[optics["same_geometry"] & (optics["role"] != "baseline")]
    changed = optics[~optics["same_geometry"]]
    ulps = {r["sample_id"]: max(int(r[f"max_ulp_{c}"]) if np.isfinite(r[f"max_ulp_{c}"]) else -1
                                for c in a7.PEAK_COLUMNS) for _, r in legacy.iterrows()}
    observed = (
        f"legacy {', '.join(f'{r.sample_id} {r.observed_count}/{r.expected_count}' for r in legacy.itertuples())}, "
        f"ranks exact {int(legacy['ranks_exact'].sum())}/{len(legacy)}, max ULP {ulps}, provenance "
        f"{'ok' if all(provenance.values()) else provenance}; optics: same target "
        f"{int(optics['same_target_stack'].sum())}/{len(optics)} views, identical labels "
        f"{int(same['identical_labels'].sum())}/{len(same)} same-α views, "
        f"1.05α: lost {int(changed['lost'].sum())} (all in annulus: {bool(changed['changes_explained'].all())}), "
        f"gained {int(changed['gained'].sum())}, mask changes explained {bool(changed['mask_changes_explained'].all())}"
        f"; synthetic {int(synthetic['passed'].sum())}/{len(synthetic)}; recomputation {int(parity['passed'].sum())}/"
        f"{len(parity)} planes, max plane rel {parity['plane_max_rel'].max():.2e}, max shift "
        f"{parity['disp_max_px'].max():.2e} px, max z rel {parity['z_max_rel'].max():.2e}, count changes "
        f"{int((parity['lost'] + parity['gained']).sum())}, unexplained {int(parity['unexplained_flips'].sum())}")
    ok = (legacy["passed"].all() and all(provenance.values()) and optics["passed"].all() and synthetic["passed"].all()
          and parity["passed"].all())
    return CheckRow("S3-01", _ok(ok), expected, observed,
                    inputs={"legacy_expected_sha256": cfg["labels"]["legacy"]["expected_sha256"],
                            "smoke_manifest_sha256": cfg["labels"]["smoke_manifest_sha256"],
                            "a7_identity_key": identity_key(method_identity())},
                    evidence=[str(STAGE_DIR / f"{n}.csv") for n in ("legacy_fixtures", "optics", "optics_changes",
                                                                    "synthetic_annulus", "recomputation")])


def s3_02_row(provenance: pd.DataFrame, pairs: pd.DataFrame, regression: Mapping[str, Any],
              cfg: Mapping[str, Any]) -> CheckRow:
    """S3-02: each thermal field's target provenance verified; map and matched-center drift reported by α and depth.

    Drift is reported, not thresholded; frames with recall or precision below 0.8 are listed as review items.

    .. code-block:: python

        row = s3_02_row(provenance_checks, pairs, regression_check(pairs, cfg), cfg)
    """
    expected = ("every smoke stack's target digest recomputed from its file = manifest = sidecar, field ID = field "
                "digest, pairing ok; per specimen 4 distinct quartet fields and targets, one target per field across "
                f"optics and α; ThB6 260 Å field 1 vs 0 rel. L2 = {regression['expected']} ± "
                f"{regression['tolerance']}; "
                "map L2 and one-to-one A7 drift (≤2 px) tabulated for fields 1–3 by α and depth (common geometry) "
                "and for the actual quartet labels")
    common = pairs[pairs["geometry"] == "common"]
    review = pairs[(pairs["recall"] < 0.8) | (pairs["precision"] < 0.8)]
    observed = (f"provenance {int(provenance['passed'].sum())}/{len(provenance)} specimen×source groups ok; "
                f"regression rel L2 {regression['observed']:.6f}; {len(common)} common-geometry frame pairs: rel L2 "
                f"{common['rel_l2'].min():.4f}–{common['rel_l2'].max():.4f}, recall {common['recall'].min():.3f}–"
                f"{common['recall'].max():.3f}, precision {common['precision'].min():.3f}–"
                f"{common['precision'].max():.3f}, median shift {common['disp_median_px'].median():.3f} px "
                f"(max {common['disp_max_px'].max():.2f}); review items (recall or precision < 0.8): {len(review)}")
    ok = provenance["passed"].all() and regression["passed"] and len(common) > 0
    notes = "distributional drift is for review before training; it does not decide this check"
    if len(review):
        notes += "; review: " + "; ".join(f"{r.formula} α{r.nominal_alpha_mrad} {r.depth_A} Å slot {r.slot} "
                                          f"{r.geometry}" for r in review.head(10).itertuples())
    return CheckRow("S3-02", _ok(ok), expected, observed,
                    inputs={"smoke_manifest_sha256": cfg["labels"]["smoke_manifest_sha256"]},
                    evidence=[str(STAGE_DIR / f"{n}.csv") for n in ("thermal_stacks", "thermal_provenance",
                                                                    "thermal_pairs", "thermal_summary",
                                                                    "quartet_summary")], notes=notes)


def s3_03_row(noise: pd.DataFrame, summary: pd.DataFrame, mispair: pd.DataFrame,
              cfg: Mapping[str, Any]) -> CheckRow:
    """S3-03: identical target, ordered centers and mask across three doses; every deliberate mispair caught.

    .. code-block:: python

        row = s3_03_row(noise, noise_summary(noise), mispair, cfg)
    """
    audit = cfg["labels"]["audit"]
    expected = (f"for each noise view, {len(audit['doses']['quantiles'])} doses × {audit['count_replicas']} replicas: "
                "one target plane, one ordered center list, one mask and one label record; cached labels = fresh A7; "
                "all counted frames distinct; total counts within 5 Poisson SD of D ΣI/ΣP; each mispair (field, "
                "target pointer, depth, nominal/effective α) raises PairingError and the correct pairing passes")
    caught = mispair[mispair["expected_caught"]]
    observed = (f"{int(summary['passed'].sum())}/{len(summary)} views pass over {len(noise)} realizations "
                f"(doses {sorted(noise['dose'].round(0).unique().tolist())}); max |count z| "
                f"{summary['max_abs_count_z'].max():.2f}; mispairs caught {int(caught['caught'].sum())}/{len(caught)}, "
                f"control passes {bool(mispair.loc[~mispair['expected_caught'], 'passed'].all())}")
    ok = summary["passed"].all() and mispair["passed"].all() and len(caught) > 0
    return CheckRow("S3-03", _ok(ok), expected, observed, inputs={"count_seed": audit["count_seed"]},
                    evidence=[str(STAGE_DIR / f"{n}.csv") for n in ("noise", "noise_summary", "mispair")])


def write_report(rows: Sequence[CheckRow], figures: Sequence[Path], cache_summary: Mapping[str, Any],
                 written_by: str) -> tuple[Path, Path]:
    """Write ``reports/stage_03/checks.csv`` and ``reports/stage_03.json`` from the same rows.

    .. code-block:: python

        write_report([s1, s2, s3], figures, cache.summary(), "notebooks/stage03_label_audit_check.ipynb")
    """
    sources = {name: sha256_file(PROJECT_ROOT / "src" / "dinoexplora_pilot" / name)
               for name in ("a7.py", "labels.py", "counting.py", "stage03.py")}
    extra = {"state": "ready for Iman / verification pending", "written_by": written_by,
             "departures": list(DEPARTURES), "figures": [str(f) for f in figures], "a7_cache": dict(cache_summary),
             "a7_identity": method_identity(), "sources_sha256": sources}
    return write_stage_report(REPORTS, 3, TITLE, list(rows), extra=extra)


def run_audit(config: Path | str = DEFAULT_CONFIG) -> bool:
    """The whole audit, as the notebook runs it: tables, figures, A7 cache and the S3 check rows.

    .. code-block:: python

        ok = run_audit("configs/pilot.yaml")
    """
    cfg = load_config(config)
    manifest, problems = load_smoke_manifest(cfg)
    if problems:
        raise ValueError(f"smoke manifest: {problems}")
    uuids = cfg["labels"]["audit"]["uuids"]
    legacy, detail = legacy_fixtures(cfg)
    optics, changes = optics_control(manifest, cfg)
    synthetic = synthetic_annulus()
    stacks, provenance = thermal_provenance(manifest, cfg)
    figures = [legacy_figure(legacy, detail), *(optics_figure(manifest, cfg, u) for u in uuids)]
    with open_label_cache(cfg) as cache:
        parity = recomputation_parity(manifest, cfg, cache)
        pairs = thermal_pairs(manifest, cfg, cache)
        noise = noise_control(manifest, cfg, cache)
        mispair = mispair_control(manifest, cfg, cache)
        figures += [*(thermal_figure(manifest, cfg, u, cache) for u in uuids), thermal_drift_figure(pairs),
                    *(noise_figure(manifest, cfg, u, cache) for u in uuids)]
        cache_info = cache.summary()
    summary = noise_summary(noise)
    regression = regression_check(pairs, cfg)
    tables = {"legacy_fixtures": legacy, "optics": optics, "optics_changes": changes, "synthetic_annulus": synthetic,
              "recomputation": parity, "thermal_stacks": stacks, "thermal_provenance": provenance,
              "thermal_pairs": pairs, "thermal_summary": drift_summary(pairs, cfg["cohort"]["depth_bands_A"]),
              "quartet_summary": quartet_summary(pairs), "noise": noise, "noise_summary": summary,
              "mispair": mispair}
    for name, table in tables.items():
        save_table(name, table)
    rows = [s3_01_row(legacy, detail["provenance"], optics, synthetic, parity, cfg),
            s3_02_row(provenance, pairs, regression, cfg), s3_03_row(noise, summary, mispair, cfg)]
    write_report(rows, figures, cache_info, "python -m dinoexplora_pilot audit_labels")
    for row in rows:
        print(f"{row.id} {row.status}: {row.observed}")
    return all(row.status == "PASS" for row in rows)
