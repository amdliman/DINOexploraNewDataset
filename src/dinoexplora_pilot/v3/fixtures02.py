"""Stage 2A fixtures with hand-computed answers: decoder, oracles, visibility proxies, categories and alignment.

Each fixture compares a production function with a value worked out by hand (or with V1's own decoder for the NMS
reproduction). The job runs them before any real-data diagnostic; a failure stops the job.

.. code-block:: python

    table = run_stage02_fixtures()
    assert (table.status == "PASS").all()
"""

import math
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd

from dinoexplora_pilot.detection import candidates, ranked_matches
from dinoexplora_pilot.probe_targets import geometric_mask
from dinoexplora_pilot.v3 import diagnostics as dg

TOL = 1e-9


def _row(name: str, expected: Any, observed: Any, ok: bool) -> dict[str, Any]:
    return {"fixture": name, "expected": str(expected), "observed": str(observed), "status": "PASS" if ok else "FAIL"}


def _close(a: float, b: float, tol: float = TOL) -> bool:
    return (math.isnan(a) and math.isnan(b)) or abs(a - b) <= tol


def nms_fixtures() -> list[dict[str, Any]]:
    """Pre-NMS sites plus greedy NMS reproduce V1's decoder on random maps with plateaus and ties.

    .. code-block:: python

        rows = nms_fixtures()
    """
    rows = []
    rng = np.random.default_rng(20261215)
    geometry = geometric_mask(2.0)
    same = 0
    for k in range(12):
        heat = rng.random((256, 256))
        # Quantized scores create plateaus and tied maxima; a flat block tests plateau representatives.
        heat = np.round(heat * (4 + 8 * k)) / (4 + 8 * k)
        heat[30:34, 40:44] = 1.0
        sites = dg.local_maxima_sites(heat, geometry)
        kept, by = dg.greedy_nms(sites, 3.0)
        found = candidates(heat, geometry)
        ok = np.array_equal(sites[kept], found) and bool(kept[by[~kept]].all())
        d = np.hypot(*(sites[~kept, :2] - sites[by[~kept], :2]).T)
        same += int(ok and bool(np.all(d < 3.0)))
    rows.append(_row("nms: sites + greedy NMS at 3 px equal detection.candidates (12 random maps)", 12, same,
                     same == 12))
    heat = np.zeros((256, 256))
    heat[60, 60], heat[60, 62], heat[60, 64] = 0.9, 0.8, 0.7
    sites = dg.local_maxima_sites(heat, geometry)
    kept0, _ = dg.greedy_nms(sites, 0.0)
    kept3, by3 = dg.greedy_nms(sites, 3.0)
    rows.append(_row("nms: radius 0 keeps every site; radius 3 keeps (60,60) and (60,64), not (60,62)",
                     "3 / [T F T]", f"{int(kept0.sum())} / {kept3.tolist()}",
                     int(kept0.sum()) == 3 and kept3.tolist() == [True, False, True] and by3[1] == 0))
    return rows


def oracle_fixtures() -> list[dict[str, Any]]:
    """Exact, rounded, rasterized and offset oracles on hand-placed references.

    .. code-block:: python

        rows = oracle_fixtures()
    """
    rows = []
    refs = np.array([[60.0, 60.0], [60.0, 62.0], [100.0, 100.0], [100.0, 104.0]])
    found = dg.oracle_raster(refs, 2.0, 3.0)
    got = sorted(map(tuple, found[:, :2].astype(int).tolist()))
    rows.append(_row("raster oracle at NMS 3: references 2 px apart merge, 4 px apart survive",
                     [(60, 60), (100, 100), (100, 104)], got, got == [(60, 60), (100, 100), (100, 104)]))
    found6 = dg.oracle_raster(refs, 2.0, 5.0)
    rows.append(_row("raster oracle at NMS 5: the 4 px pair also merges", 2, len(found6), len(found6) == 2))
    exact = dg.oracle_exact(refs)
    ranked, n_primary, op = dg.light_match(exact, refs)
    rows.append(_row("exact oracle: every reference matched, ranked and at 0.5", "4/4/4",
                     f"{int((ranked >= 0).sum())}/{n_primary}/{len(op)}",
                     int((ranked >= 0).sum()) == 4 and n_primary == 4 and len(op) == 4))
    sub = np.array([[50.4, 70.4]])
    rounded = dg.oracle_exact(sub, rounded=True)
    moved = dg.oracle_offset(rounded, sub)
    r_int, _ = ranked_matches(rounded[:, :2], sub, 0.5)
    r_off, _ = ranked_matches(moved[:, :2], sub, 0.5)
    rows.append(_row("offset oracle: integer (50,70) misses (50.4,70.4) at 0.5 px; the offset map recovers it",
                     "-1 / 0", f"{int(r_int[0])} / {int(r_off[0])}", r_int[0] == -1 and r_off[0] == 0))
    return rows


def visibility_fixtures(s: dg.DiagSettings) -> list[dict[str, Any]]:
    """Aperture, annulus, SNR, tags, token boundary and reference-distance classes by hand.

    .. code-block:: python

        rows = visibility_fixtures(dg.DiagSettings())
    """
    rows = []
    image = np.ones((256, 256))
    rr, cc = np.indices(image.shape)
    image[np.hypot(rr - 100, cc - 100) <= 1.5] = 3.0
    eligible = np.ones((256, 256), bool)
    n_ap, total, mean, bg = dg.aperture_annulus(image, np.array([[100.0, 100.0]]), eligible, 2.0, s)
    snr = dg.poisson_snr(n_ap, total, bg, 100.0)
    expected = 1800.0 / math.sqrt(2700.0)
    rows.append(_row("aperture 1.5 px holds 9 pixels; mean 3, annulus median 1, SNR 1800/sqrt(2700) at s=100",
                     f"9 3.0 1.0 {expected:.6f}", f"{int(n_ap[0])} {mean[0]:.1f} {bg[0]:.1f} {snr[0]:.6f}",
                     int(n_ap[0]) == 9 and _close(mean[0], 3.0) and _close(bg[0], 1.0) and _close(snr[0], expected)))
    eligible[90:111, 90:111] = False
    *_, bg_masked = dg.aperture_annulus(image, np.array([[100.0, 100.0]]), eligible, 2.0, s)
    rows.append(_row("annulus inside an ineligible region: background undefined (NaN)", "nan", bg_masked[0],
                     bool(np.isnan(bg_masked[0]))))
    tags = dg.visibility_tags(np.array([1.0, 1.0, 9.0, 9.0, 1.0]), np.array([10.0, 1.0, 10.0, 1.0, np.nan]), s)
    rows.append(_row("tags: both pass / structural only / photometric only / neither / undefined SNR",
                     [0, 1, 1, 2, 1], tags.tolist(), tags.tolist() == [0, 1, 1, 2, 1]))
    edge = dg.patch_edge_px(np.array([0.0, 7.5, 15.0, 15.6, 16.0]), 16)
    rows.append(_row("token boundary distance (edges at 16k - 0.5)", [0.5, 8.0, 0.5, 0.1, 0.5],
                     np.round(edge, 6).tolist(), np.allclose(edge, [0.5, 8.0, 0.5, 0.1, 0.5])))
    cls = dg.ref_distance_class(np.array([1.0, 2.5, 4.0, 20.0, 2.9]), 2.54)
    rows.append(_row("reference-distance classes (disk radius 2.54 px: no inside-disk class beyond 3 px)",
                     [0, 1, 3, 3, 1], cls.tolist(), cls.tolist() == [0, 1, 3, 3, 1]))
    return rows


def template_fixtures() -> list[dict[str, Any]]:
    """The vacuum-probe template peaks at disk centers of an asymmetric pattern; axis swap and shifts are detected.

    .. code-block:: python

        rows = template_fixtures()
    """
    rows = []
    rr, cc = np.indices((256, 256))
    probe = (np.hypot(rr - 128, cc - 128) <= 5.0).astype(np.float64)
    refs = np.array([[80.0, 170.0], [170.0, 60.0], [200.0, 190.0], [60.0, 90.0]])
    image = sum((np.hypot(rr - r, cc - c) <= 5.0).astype(np.float64) * (1 + i) for i, (r, c) in enumerate(refs))
    image = image + 0.01
    _, heat = dg.template_heatmap(image, probe)
    found = candidates(heat, geometric_mask(2.0))

    def recovered(targets: np.ndarray) -> int:
        ranked, _ = ranked_matches(found[:4, :2], targets, 2.0)
        return int((ranked >= 0).sum())

    rows.append(_row("template: the four strongest maxima are the four disk centers", 4, recovered(refs),
                     recovered(refs) == 4))
    swapped = refs[:, ::-1]
    shifted = refs + np.array([3.0, 0.0])
    rows.append(_row("template: swapped axes and a 3 px shift recover none of the disks", "0 / 0",
                     f"{recovered(swapped)} / {recovered(shifted)}", recovered(swapped) == 0 and recovered(shifted) == 0))
    return rows


def category_fixtures(s: dg.DiagSettings) -> list[dict[str, Any]]:
    """One reference per category, in hierarchy order, plus the flags.

    .. code-block:: python

        rows = category_fixtures(dg.DiagSettings())
    """
    refs = np.array([[40.0, 40.0], [40.0, 80.0], [40.0, 120.0], [40.0, 160.0], [80.0, 40.0], [80.0, 80.0],
                     [80.0, 120.0], [80.0, 160.0], [80.0, 163.5]])
    found = np.array([[40.0, 40.0, 0.9],     # matched to ref 0
                      [40.0, 81.0, 0.8],     # primary candidates near ref 1 ...
                      [41.0, 81.5, 0.7],     # ... which the fixture leaves unmatched: it "competed"
                      [40.0, 121.0, 0.3],    # below threshold near ref 2
                      [40.0, 162.5, 0.2]])   # 2.5 px from ref 3 (coordinate)
    matched = np.zeros(len(refs), bool)
    matched[0] = True                        # ref 1 deliberately left unmatched: it "competed"
    suppressed = np.array([[80.0, 41.0]])    # a pre-NMS maximum 1 px from ref 4
    tag = np.array([0, 0, 0, 0, 0, 2, 1, 0, 0], np.int8)
    geo = dg.geometry_columns(refs, 2.0, s)
    nn = dg.nearest(refs, refs, k=2)
    out = dg.categorize(refs, found, 3, matched, suppressed, tag, geo, nn, s)
    expected = [0, 1, 2, 3, 4, 5, 6, 7, 7]
    flags = out["flags"]
    return [_row("categories in hierarchy order, one reference each (refs 7, 8: visible, no maximum)", expected,
                 out["category"].tolist(), out["category"].tolist() == expected),
            _row("competing-reference flag only on the 3.5 px pair", [7, 8],
                 np.flatnonzero(flags & dg.FLAGS["competing_reference"]).tolist(),
                 np.flatnonzero(flags & dg.FLAGS["competing_reference"]).tolist() == [7, 8])]


def metric_fixtures() -> list[dict[str, Any]]:
    """Light metrics on the Stage 1 hand case and the subset renumbering.

    .. code-block:: python

        rows = metric_fixtures()
    """
    # Strengths 9 and 1; candidates FP, TP(9), TP(1): AP 0.5833333, IR-AP 0.5166667 (Stage 1 fixture).
    per_frame = [(np.array([0.9, 0.8, 0.7]), np.array([-1, 0, 1]), 3, np.array([0, 1]))]
    scored = dg.assemble_matches(np.array([0]), np.array([2]), np.array([0, 0]), np.array([9.0, 1.0]), per_frame)
    m = dg.light_metrics(scored, 1, np.ones((1, 1)))
    rows = [_row("light metrics: AP 7/12, IR-AP 0.5166667, R_I@0.5 1, precision 2/3, 1 FP/frame",
                 "0.583333 0.516667 1 0.666667 1",
                 " ".join(f"{m[k][0]:.6f}" for k in ("ap_px2", "irap_px2", "wrecall_op_px2", "precision_op_px2",
                                                      "fp_per_frame_op_px2")),
                 _close(m["ap_px2"][0], 7 / 12) and _close(m["irap_px2"][0], 0.9 * 0.5 + 0.1 * 2 / 3)
                 and _close(m["wrecall_op_px2"][0], 1.0) and _close(m["precision_op_px2"][0], 2 / 3)
                 and _close(m["fp_per_frame_op_px2"][0], 1.0))]
    two = [(np.array([0.6]), np.array([-1]), 1, np.array([], np.int64)), per_frame[0]]
    both = dg.assemble_matches(np.array([0, 0]), np.array([1, 2]), np.array([0, 1, 1]), np.array([5.0, 9.0, 1.0]),
                               two)
    sub = dg.light_metrics(dg.subset(both, both.frame_angle == 2), 1, np.ones((1, 1)))
    rows.append(_row("subset keeps only the second frame and renumbers its references", "0.583333 0.516667",
                     f"{sub['ap_px2'][0]:.6f} {sub['irap_px2'][0]:.6f}",
                     _close(sub["ap_px2"][0], 7 / 12) and _close(sub["irap_px2"][0], 0.9 * 0.5 + 0.1 * 2 / 3)))
    return rows


def survival_fixtures() -> list[dict[str, Any]]:
    """Target survival: identical sets survive fully; a 2 px displacement does not survive at 1 px.

    .. code-block:: python

        rows = survival_fixtures()
    """
    a = np.array([[10.0, 10.0], [20.0, 20.0], [30.0, 35.0]])
    same = dg.survival(a, np.array([3.0, 2.0, 1.0]), a, np.array([3.0, 2.0, 1.0]), 1.0)
    moved = dg.survival(a, np.array([3.0, 2.0, 1.0]), a + 2.0, np.array([3.0, 2.0, 1.0]), 1.0)
    return [_row("survival: identical sets 3/3 pairs, Spearman 1; shifted by 2 px: 0 pairs", "1 1 0",
                 f"{same['share_a']:g} {same['spearman_I']:g} {moved['share_a']:g}",
                 same["share_a"] == 1 and _close(same["spearman_I"], 1.0) and moved["share_a"] == 0)]


def run_stage02_fixtures(s: dg.DiagSettings | None = None) -> pd.DataFrame:
    """Every Stage 2A fixture as one table (``fixture``, ``expected``, ``observed``, ``status``).

    .. code-block:: python

        run_stage02_fixtures().status.value_counts()
    """
    s = s or dg.DiagSettings()
    groups: list[Callable[[], list[dict[str, Any]]]] = [
        nms_fixtures, oracle_fixtures, lambda: visibility_fixtures(s), template_fixtures,
        lambda: category_fixtures(s), metric_fixtures, survival_fixtures]
    rows = []
    for group in groups:
        try:
            rows.extend(group())
        except Exception as error:  # noqa: BLE001 - a crashing fixture is a failed fixture, reported by name
            rows.append(_row(getattr(group, "__name__", "fixture group"), "no exception", repr(error), False))
    return pd.DataFrame(rows)
