"""V2-01A fixtures: the image, target and scorer agree in detector coordinates (CPU).

Every fixture adds rows to an evidence ledger (:class:`~dinoexplora_pilot.v2.evidence.Ledger`; ``section`` names the
fixture group, ``recorded`` the expectation and ``reproduced`` the observation). ``RECORDED`` marks a measurement
without a pass criterion.

- :func:`coordinate_fixtures`: synthetic asymmetric disks at integer and subpixel centers through the template; the
  convolution and un-centered-probe variants must miss them. Impulses at patch corners and boundaries, the beam and the
  edge decode to exactly their pixels; the head's ``pixel_shuffle`` puts token ``(i, j)`` channel ``16 a + b`` at pixel
  ``(16 i + a, 16 j + b)``.
- :func:`translation_fixtures`: translations of 1, 5, 8 and 16 px along both axes. The image, beam, mask and references
  move together; edges are padded (no wraparound) and both frames are compared on the content that stays on the
  detector. The template, ideal-target and saved-heatmap chains must be exactly equivariant.
- :func:`mismatch_fixtures`: swapped axes and shifted references must lower template AP (paired whole-family
  bootstrap); a wrong depth or a changed field must be refused by the pairing checks.
- :func:`oracle_fixtures`: injected reference coordinates match perfectly; the ideal Gaussian targets give the
  decoding ceiling at the real label density.

.. code-block:: python

    ledger = Ledger()
    coordinate_fixtures(ledger, cfg["controls"]["fixtures"], settings)
"""

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from dinoexplora_pilot import a7
from dinoexplora_pilot.detection import DetectionSettings, FrameScore, candidates, match_centers, ranked_matches
from dinoexplora_pilot.labels import Labels, PairingError, compute_labels, read_target_plane, verify_pairing, view_key
from dinoexplora_pilot.probe_targets import build_target, eligibility_mask, geometric_mask
from dinoexplora_pilot.v2 import cohort
from dinoexplora_pilot.v2.controls import (
    FrameStack,
    evaluation_tables,
    hybrid_response,
    ideal_lists,
    oracle_lists,
    score_lists,
    summarize,
    template_scores,
)
from dinoexplora_pilot.v2.evidence import Ledger
from dinoexplora_pilot.v2.metrics import LevelAP, offset_ids

SHAPE = a7.SHAPE
CENTER = a7.CENTER
# Impulses (row, col, decoded?) at patch corners and boundaries, the edge cut (>= 2 px) and the strict beam cut
# (r_DB(2 mrad) = 6.079 px), with their within-patch offset IDs 16 (row mod 16) + (col mod 16) worked by hand.
IMPULSES = ((16, 16, True), (31, 31, True), (32, 63, True), (63, 32, True), (112, 240, True), (240, 113, True),
            (200, 15, True), (2, 100, True), (1, 100, False), (128, 134, False), (128, 135, True))
IMPULSE_OFFSETS = {(16, 16): 0, (31, 31): 255, (32, 63): 15, (63, 32): 240, (112, 240): 0, (240, 113): 1,
                   (200, 15): 143, (2, 100): 36, (128, 135): 7}
# V1 Stage 6 placement record: patch (2, 7), channel 59 lands only at pixel (35, 123).
V1_PLACEMENT = ((2, 7), 59, (35, 123))


# ---------------------------------------------------------------------------------------------------------------------
# Synthetic frames
# ---------------------------------------------------------------------------------------------------------------------


def disk_image(center: Sequence[float], radius: float, lobe: Sequence[float], shape: tuple[int, int] = SHAPE,
               supersample: int = 8) -> np.ndarray:
    """An anti-aliased asymmetric disk: a uniform disk plus a weighted lobe disk at an offset from its center.

    Parameters
    ----------
    center : Sequence[float]
        ``(row, col)`` of the disk center in detector pixels (subpixel allowed).
    radius : float
        Disk radius in pixels.
    lobe : Sequence[float]
        ``(row offset, col offset, radius, weight)`` of the lobe that breaks the point symmetry.
    shape : tuple[int, int]
        Detector shape.
    supersample : int
        Samples per pixel along each axis for the area coverage.

    .. code-block:: python

        probe = disk_image((128, 128), 6.0, (6.0, 4.0, 3.0, 1.0))
    """
    image = np.zeros(shape)
    sub = (np.arange(supersample) + 0.5) / supersample - 0.5
    for r0, c0, rad, weight in ((center[0], center[1], radius, 1.0),
                                (center[0] + lobe[0], center[1] + lobe[1], lobe[2], lobe[3])):
        if rad <= 0 or weight == 0:
            continue
        r_lo, r_hi = max(0, math.floor(r0 - rad - 1)), min(shape[0], math.ceil(r0 + rad + 2))
        c_lo, c_hi = max(0, math.floor(c0 - rad - 1)), min(shape[1], math.ceil(c0 + rad + 2))
        rr = np.arange(r_lo, r_hi)[:, None] + sub[None, :]
        cc = np.arange(c_lo, c_hi)[:, None] + sub[None, :]
        inside = (rr[:, None, :, None] - r0) ** 2 + (cc[None, :, None, :] - c0) ** 2 <= rad**2
        image[r_lo:r_hi, c_lo:c_hi] += weight * inside.mean(axis=(2, 3))
    return image


def synthetic_frame(fx: Mapping[str, Any], centers: np.ndarray | None = None, beam: Sequence[float] = CENTER,
                    amplitudes: Sequence[float] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """A synthetic measurement (direct beam plus Bragg disks at known centers) and its vacuum probe at the center.

    ``centers`` and ``amplitudes`` default to the fixture's; other centers keep the fixture amplitudes unless given.

    .. code-block:: python

        meas, probe = synthetic_frame(cfg["controls"]["fixtures"])
        empty, _ = synthetic_frame(fx, centers=np.empty((0, 2)), amplitudes=[])   # direct beam only
    """
    radius, lobe = float(fx["disk_radius_px"]), tuple(map(float, fx["lobe"]))
    centers = np.asarray(fx["centers"], np.float64) if centers is None else centers
    amplitudes = fx["amplitudes"] if amplitudes is None else amplitudes
    probe = disk_image(CENTER, radius, lobe)
    meas = disk_image(beam, radius, lobe)
    for center, amplitude in zip(centers, amplitudes, strict=True):
        meas += float(amplitude) * disk_image(center, radius, lobe)
    return meas, probe


def point_reflected(image: np.ndarray) -> np.ndarray:
    """``image`` reflected through the detector center: ``out[i, j] = image[(H - i) mod H, (W - j) mod W]``.

    Correlating with the reflected probe is convolving with the probe.

    .. code-block:: python

        convolution = hybrid_response(meas, point_reflected(probe))
    """
    return np.roll(image[::-1, ::-1], 1, axis=(0, 1))


def _found(meas: np.ndarray, probe: np.ndarray, mask: np.ndarray, decode: DetectionSettings) -> np.ndarray:
    return candidates(template_scores(hybrid_response(meas, probe)), mask, decode)


# ---------------------------------------------------------------------------------------------------------------------
# Coordinates
# ---------------------------------------------------------------------------------------------------------------------


def coordinate_fixtures(ledger: Ledger, fx: Mapping[str, Any], decode: DetectionSettings) -> dict[str, Any]:
    """Template, decoder, geometry and head-placement fixtures on synthetic inputs.

    Returns
    -------
    dict[str, Any]
        The synthetic frame, its responses and candidates per variant, for the fixture figure.

    .. code-block:: python

        shown = coordinate_fixtures(ledger, cfg["controls"]["fixtures"], settings)
    """
    import torch
    from torch.nn import functional as F

    meas, probe = synthetic_frame(fx)
    centers = np.asarray(fx["centers"], np.float64)
    n, mask = len(centers), geometric_mask(float(fx["alpha_mrad"]))
    integer = np.all(centers == np.rint(centers), axis=1)
    tol = float(fx["subpixel_tolerance_px"])
    shown: dict[str, Any] = {"meas": meas, "probe": probe, "centers": centers, "found": {}}
    variants = {"correlation (production)": probe, "convolution (point-reflected probe)": point_reflected(probe),
                "probe not moved to FFT index 0": np.fft.fftshift(probe)}
    for name, kernel in variants.items():
        found = _found(meas, kernel, mask, decode)
        shown["found"][name] = found
        # Every center's template maximum under the ranked one-to-one 2 px matcher over all candidates (the direct
        # beam's side peaks may outrank weak disks, so the first N candidates are not the test).
        ref_index, distance = ranked_matches(found[:, :2], centers, decode.match_radius_px)
        hit = ref_index >= 0
        dist = np.full(n, np.inf)
        dist[ref_index[hit]] = distance[hit]
        rank = np.full(n, -1)
        rank[ref_index[hit]] = np.flatnonzero(hit)
        if name.startswith("correlation"):
            ledger.add("coordinates", "synthetic asymmetric disks: known centers with a template maximum within 2 px "
                       "(ranked matcher)", name, n, int(hit.sum()), note=f"ranks {rank.tolist()}")
            ledger.add("coordinates", "integer centers: template peak at exactly the center pixel (max distance, px)",
                       name, 0.0, float(dist[integer].max()))
            ledger.add("coordinates", f"subpixel centers: template peak within {tol} px (max distance, px)", name,
                       [0.0, tol], float(dist[~integer].max()))
        else:
            ledger.add("coordinates", "wrong template variant must miss the known centers: centers with a maximum "
                       "within 2 px (expected < N)", name, [0, n - 1], int(hit.sum()),
                       note="a discrepancy is the intended outcome")

    # Impulses decode to exactly their pixels, in score order; the beam and edge cuts are applied first.
    heat = np.zeros(SHAPE)
    values = np.linspace(0.95, 0.55, len(IMPULSES))
    for (r, c, _), v in zip(IMPULSES, values, strict=True):
        heat[r, c] = v
    found = candidates(heat, mask, decode)
    expected = [(r, c) for r, c, keep in IMPULSES if keep]
    observed = [(int(r), int(c)) for r, c, _ in found]
    ledger.add("coordinates", "impulses at patch corners/boundaries, edge and beam cuts: decoded (row, col) in score "
               "order", f"{len(IMPULSES)} impulses, alpha {fx['alpha_mrad']} mrad", expected, observed)
    ledger.add("coordinates", "within-patch offset IDs of the decoded impulses (worked by hand)", "16 (r mod 16) + "
               "(c mod 16)", [IMPULSE_OFFSETS[p] for p in expected],
               offset_ids(found[:, 0], found[:, 1]).tolist() if len(found) else [])
    # The head's token-to-pixel map: channel 16 a + b of token (i, j) -> pixel (16 i + a, 16 j + b).
    tokens = torch.zeros(1, 256, 16, 16)
    for r, c in expected:
        tokens[0, 16 * (r % 16) + c % 16, r // 16, c // 16] = 1.0
    placed = torch.nonzero(F.pixel_shuffle(tokens, 16)[0, 0]).tolist()
    ledger.add("coordinates", "pixel_shuffle(16) places token (r//16, c//16), channel offset(r, c) at pixel (r, c)",
               "decoded impulses", sorted(expected), sorted(tuple(p) for p in placed))
    (i, j), channel, pixel = V1_PLACEMENT
    one = torch.zeros(1, 256, 16, 16)
    one[0, channel, i, j] = 1.0
    ledger.add("coordinates", "V1 Stage 6 placement record: patch (2, 7) channel 59", "pixel_shuffle(16)", [pixel],
               [tuple(p) for p in torch.nonzero(F.pixel_shuffle(one, 16)[0, 0]).tolist()])
    return shown


# ---------------------------------------------------------------------------------------------------------------------
# Translations
# ---------------------------------------------------------------------------------------------------------------------


def shift_padded(image: np.ndarray, dr: int, dc: int, fill: Any = 0) -> np.ndarray:
    """Translate by ``(dr, dc) >= 0`` pixels with ``fill`` in the vacated band (no wraparound).

    .. code-block:: python

        moved = shift_padded(meas, 8, 0)
    """
    out = np.full_like(image, fill)
    out[dr:, dc:] = image[:image.shape[0] - dr, :image.shape[1] - dc]
    return out


def staying(image: np.ndarray, dr: int, dc: int, fill: Any = 0) -> np.ndarray:
    """``image`` with ``fill`` where a translation by ``(dr, dc)`` would push content off the detector.

    The translated frame then holds exactly this content, so both are compared on what stays on the detector.

    .. code-block:: python

        kept = staying(meas, 8, 0)
    """
    out = image.copy()
    if dr:
        out[image.shape[0] - dr:, :] = fill
    if dc:
        out[:, image.shape[1] - dc:] = fill
    return out


def _compare(f0: np.ndarray, ft: np.ndarray, dr: int, dc: int) -> dict[str, Any]:
    """Candidate lists of a frame and of its translate: same length, positions shifted, same order and scores."""
    same_len = len(f0) == len(ft)
    shifted = same_len and bool(np.array_equal(f0[:, :2] + (dr, dc), ft[:, :2]))
    gap = float(np.max(np.abs(f0[:, 2] - ft[:, 2]))) if same_len and len(f0) else (0.0 if same_len else math.inf)
    return {"candidates": len(f0), "candidates_translated": len(ft), "positions_equal": shifted, "max_score_diff": gap}


def _match_counts(found: np.ndarray, refs: np.ndarray, decode: DetectionSettings) -> tuple[int, int, int]:
    primary = found[found[:, 2] >= decode.score_threshold]
    pi, _, _ = match_centers(primary[:, :2], refs, decode.match_radius_px)
    return len(pi), len(primary) - len(pi), len(refs) - len(pi)


def translation_fixtures(ledger: Ledger, fx: Mapping[str, Any], decode: DetectionSettings,
                         frames: Sequence[Mapping[str, Any]], stacks: Mapping[str, FrameStack],
                         labels: Mapping[str, Labels], heatmaps: Mapping[str, np.ndarray],
                         score_tolerance: float = 1e-12) -> pd.DataFrame:
    """Equivariance of the coordinate chain under padded translations along both axes.

    Chains: ``synthetic`` (asymmetric disks, beam and mask move together) and, on each real trace frame,
    ``template`` (``dataMeas`` -> template -> decoder), ``ideal_target`` (A7 centers -> Gaussian target -> decoder) and
    ``saved_heatmap`` (the saved pretrained-head heatmap -> decoder). Every chain must give the original candidates
    shifted by the translation in the same order, and the same primary TP/FP/FN against the translated references.
    Template scores may differ only by FFT rounding (``score_tolerance``).

    Returns
    -------
    pd.DataFrame
        One row per chain, frame, axis and translation.

    .. code-block:: python

        table = translation_fixtures(ledger, fx, settings, trace_rows, stacks, inputs.labels, heatmaps)
    """
    meas, probe = synthetic_frame(fx)
    centers = np.asarray(fx["centers"], np.float64)
    alpha = float(fx["alpha_mrad"])
    rows = []
    for t in map(int, fx["translations_px"]):
        for axis, (dr, dc) in (("row", (t, 0)), ("col", (0, t))):
            mask = geometric_mask(alpha)
            m0, mt = staying(mask, dr, dc, False), shift_padded(mask, dr, dc, False)
            f0 = _found(staying(meas, dr, dc), probe, m0, decode)
            moved, _ = synthetic_frame(fx, centers + (dr, dc), beam=(CENTER[0] + dr, CENTER[1] + dc))
            ft = _found(moved, probe, mt, decode)
            same = {"padded_shift_equals_moved_disks": bool(np.allclose(shift_padded(meas, dr, dc), moved,
                                                                        rtol=0, atol=1e-12))}
            rows.append({"chain": "synthetic", "frame_id": "synthetic", "axis": axis, "shift_px": t,
                         **_compare(f0, ft, dr, dc), **same,
                         "counts": _match_counts(f0, centers, decode), "counts_translated":
                         _match_counts(ft, centers + (dr, dc), decode)})
            for row in frames:
                frame_id, alpha_eff = row["frame_id"], float(row["alpha_eff_mrad"])
                lab = labels[frame_id]
                refs = lab.peaks[["row", "col"]].to_numpy(np.float64)
                inside = (refs[:, 0] + dr <= SHAPE[0] - 1) & (refs[:, 1] + dc <= SHAPE[1] - 1)
                refs0, refst = refs[inside], refs[inside] + (dr, dc)
                mask = geometric_mask(alpha_eff)
                m0, mt = staying(mask, dr, dc, False), shift_padded(mask, dr, dc, False)
                plane, _ = stacks[frame_id].planes(row)
                kept = staying(plane.astype(np.float64), dr, dc)
                f0 = _found(kept, stacks[frame_id].probe, m0, decode)
                ft = _found(shift_padded(kept, dr, dc), stacks[frame_id].probe, mt, decode)
                rows.append({"chain": "template", "frame_id": frame_id, "axis": axis, "shift_px": t,
                             **_compare(f0, ft, dr, dc), "counts": _match_counts(f0, refs0, decode),
                             "counts_translated": _match_counts(ft, refst, decode)})
                eligible = eligibility_mask(alpha_eff, lab.ignore_mask)
                y0 = build_target(refs0, staying(eligible, dr, dc, False))
                yt = build_target(refst, shift_padded(eligible, dr, dc, False))
                f0, ft = candidates(y0, m0, decode), candidates(yt, mt, decode)
                rows.append({"chain": "ideal_target", "frame_id": frame_id, "axis": axis, "shift_px": t,
                             **_compare(f0, ft, dr, dc),
                             "target_equal": bool(np.array_equal(shift_padded(y0, dr, dc), yt)),
                             "counts": _match_counts(f0, refs0, decode),
                             "counts_translated": _match_counts(ft, refst, decode)})
                if frame_id in heatmaps:
                    heat = staying(heatmaps[frame_id], dr, dc, np.float32(0))
                    f0 = candidates(heat, m0, decode)
                    ft = candidates(shift_padded(heat, dr, dc, np.float32(0)), mt, decode)
                    rows.append({"chain": "saved_heatmap", "frame_id": frame_id, "axis": axis, "shift_px": t,
                                 **_compare(f0, ft, dr, dc), "counts": _match_counts(f0, refs0, decode),
                                 "counts_translated": _match_counts(ft, refst, decode)})
    table = pd.DataFrame(rows)
    table["counts_equal"] = [a == b for a, b in zip(table["counts"], table["counts_translated"], strict=True)]
    table["tolerance"] = np.where(table["chain"].isin(["synthetic", "template"]), score_tolerance, 0.0)
    table["passed"] = table["positions_equal"] & table["counts_equal"] & (table["max_score_diff"] <= table["tolerance"])
    for flag in ("target_equal", "padded_shift_equals_moved_disks"):
        table["passed"] &= table[flag].fillna(True).astype(bool) if flag in table else True
    for (chain, axis, t), g in table.groupby(["chain", "axis", "shift_px"], sort=False):
        ledger.add("translations", f"{chain}: candidates shifted by the translation, same order and TP/FP/FN "
                   "(cases passing)", f"{axis} +{t} px", len(g), int(g["passed"].sum()),
                   note=f"max |score diff| {g['max_score_diff'].max():.2e}")
    return table


# ---------------------------------------------------------------------------------------------------------------------
# Mismatches
# ---------------------------------------------------------------------------------------------------------------------


def _perturbed(references: Mapping[str, pd.DataFrame], kind: str, shift: int = 0) -> dict[str, pd.DataFrame]:
    """References with swapped axes, or shifted by ``shift`` px along rows or columns (off-detector ones dropped)."""
    out = {}
    for frame_id, refs in references.items():
        moved = refs.copy()
        if kind == "swapped axes":
            moved["row"], moved["col"] = refs["col"].to_numpy(), refs["row"].to_numpy()
        elif kind == "rows":
            moved["row"] = refs["row"] + shift
        else:
            moved["col"] = refs["col"] + shift
        keep = (moved["row"] <= SHAPE[0] - 1) & (moved["col"] <= SHAPE[1] - 1)
        out[frame_id] = moved[keep].reset_index(drop=True)
    return out


def _family_ap(scores: Sequence[FrameScore], family_of: Mapping[str, int], n_families: int) -> LevelAP:
    found = np.concatenate([s.candidates[:, 2] for s in scores])
    tp = np.concatenate([s.ranked[0] >= 0 for s in scores])
    family = np.concatenate([np.full(len(s.candidates), family_of[s.frame_id]) for s in scores])
    refs = np.zeros(n_families)
    for s in scores:
        refs[family_of[s.frame_id]] += len(s.references)
    return LevelAP(found, tp, family, refs, tp_levels_only=True)


def mismatch_fixtures(ledger: Ledger, frames: pd.DataFrame, found: Mapping[str, np.ndarray],
                      references: Mapping[str, pd.DataFrame], labels_far: Mapping[str, pd.DataFrame],
                      decode: DetectionSettings, shifts: Sequence[int], boot: Mapping[str, Any], k: int = 100
                      ) -> pd.DataFrame:
    """Template AP with deliberately mismatched references, against the correct ones, on the same frames.

    Swapped axes and shifts beyond the 2 px match radius must lower pooled AP: the paired whole-family bootstrap's
    upper 97.5% bound of ``AP(perturbed) - AP(correct)`` must be below 0. A 1 px shift (inside the radius) and labels
    of another depth (the same lattice) are measured only: those errors are the pairing checks' to catch.

    .. code-block:: python

        table = mismatch_fixtures(ledger, val_frames, template_lists, references, far_refs, settings, [1, 3, 5], boot)
    """
    families = sorted(frames["family_id"].unique())
    family_of = {f: families.index(g) for f, g in zip(frames["frame_id"], frames["family_id"], strict=True)}
    weights = cohort.family_weights(len(families), int(boot["draws"]), int(boot["seed"]), str(boot["purpose"]))
    correct = score_lists(frames, found, references, decode)
    base = _family_ap(correct, family_of, len(families))
    base_ap, base_draws = base.ap(np.ones((1, len(families))))[0], base.ap(weights)
    base_p = summarize(evaluation_tables(frames[["frame_id"]], correct), k=k)["p_at_k"]
    cases = [("swapped axes", "swapped axes", 0, True)]
    cases += [(f"{kind} +{s} px", kind, s, s > decode.match_radius_px) for s in shifts for kind in ("rows", "cols")]
    cases += [("labels of the farthest depth", "depth", 0, False)]
    rows = []
    for name, kind, shift, must_detect in cases:
        refs = labels_far if kind == "depth" else _perturbed(references, kind, shift)
        scored = score_lists(frames, found, refs, decode)
        level = _family_ap(scored, family_of, len(families))
        ap, draws = level.ap(np.ones((1, len(families))))[0], level.ap(weights)
        low, high = np.percentile(draws - base_draws, [2.5, 97.5])
        p = summarize(evaluation_tables(frames[["frame_id"]], scored), k=k)["p_at_k"]
        per_family = level.ap(np.eye(len(families))) - base.ap(np.eye(len(families)))
        rows.append({"perturbation": name, "must_detect": must_detect, "ap_correct": base_ap, "ap_perturbed": ap,
                     "ap_diff": ap - base_ap, "ap_diff_low": low, "ap_diff_high": high, "p_at_k_correct": base_p,
                     "p_at_k_perturbed": p, "families_lower": int((per_family < 0).sum()),
                     "families": len(families), "references": int(sum(len(r) for r in refs.values()))})
        item = f"template AP with {name}: upper 97.5% bound of the paired family-bootstrap AP difference"
        if must_detect:
            ledger.add("mismatches", item + " < 0 (discrepancy detected)", "validation, template", "< 0",
                       "< 0" if high < 0 else f"{high:+.5f}", note=f"AP {base_ap:.5f} -> {ap:.5f}")
        else:
            ledger.add("mismatches", item + " (measured; not detectable by localization)", "validation, template",
                       f"AP {ap:.5f} (correct {base_ap:.5f}), 95% [{low:+.5f}, {high:+.5f}]", None)
    return pd.DataFrame(rows)


def pairing_fixtures(ledger: Ledger, view: Mapping[str, Any], far: Mapping[str, Any], labels_far: Labels,
                     stack: FrameStack, field_views: Sequence[tuple[Mapping[str, Any], Mapping[str, Any]]]
                     ) -> pd.DataFrame:
    """A wrong depth or a changed field must be refused before scoring.

    Parameters
    ----------
    view : Mapping[str, Any]
        A probe frame (its view key columns).
    far : Mapping[str, Any]
        The same stack's frame at another depth; ``labels_far`` its A7 record.
    stack : FrameStack
        The verified stack of ``view``.
    field_views : Sequence[tuple[Mapping, Mapping]]
        Pairs (slot-0 manifest view, another field's manifest view) of the same specimen, angle and depth.

    Returns
    -------
    pd.DataFrame
        One row per case with the refusal message and, for changed fields, how many A7 centers the other field's
        labels share within 2 px.

    .. code-block:: python

        pairing_fixtures(ledger, row, far_row, inputs.labels[far_row["frame_id"]], stack, field_pairs)
    """
    rows = []

    def refused(name: str, call: Any) -> None:
        try:
            call()
            message = ""
        except PairingError as error:
            message = str(error)
        rows.append({"case": name, "refused": bool(message), "message": message[:300]})
        ledger.add("mismatches", f"{name} refused by the pairing checks (PairingError)", str(view["frame_id"]), True,
                   bool(message), note=message[:160])

    as_view = {"view_id": view["frame_id"], "targets_sha256": view["targets_sha256"],
               "depth_index": view["depth_index"], "depth_A": view["depth_A"],
               "semiangle_effective_mrad": view["alpha_eff_mrad"], "energy_kev": view["energy_kev"]}
    refused(f"labels of depth {far['depth_A']} A for a {view['depth_A']} A frame",
            lambda: verify_pairing(as_view, labels_far))
    refused(f"depth index {far['depth_index']} read as {view['depth_A']} A",
            lambda: stack.planes({**dict(view), "depth_index": far["depth_index"]}))
    for own, other in field_views:
        pots, qx, qy = read_target_plane(other)
        other_labels = compute_labels(pots, qx, qy, view_key(other))
        own_pots, qx, qy = read_target_plane(own)
        own_labels = compute_labels(own_pots, qx, qy, view_key(own))
        name = f"labels of field {other['field_id'][:14]} for field {own['field_id'][:14]} ({own['uuid'][:8]}, " \
               f"{own['nominal_alpha_mrad']} mrad, {own['depth_A']} A)"
        refused(name, lambda own=own, other_labels=other_labels: verify_pairing(own, other_labels))
        a, b = own_labels.peaks[["row", "col"]].to_numpy(), other_labels.peaks[["row", "col"]].to_numpy()
        pi, _, _ = match_centers(a, b, 2.0)
        rows[-1] |= {"own_centers": len(a), "other_centers": len(b), "shared_within_2px": len(pi)}
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# Oracle and ceiling
# ---------------------------------------------------------------------------------------------------------------------


def oracle_fixtures(ledger: Ledger, split: str, frames: pd.DataFrame, references: Mapping[str, pd.DataFrame],
                    labels: Mapping[str, Labels], decode: DetectionSettings, k: int = 100
                    ) -> dict[str, list[FrameScore]]:
    """Injected exact and rounded reference coordinates (must match perfectly) and the ideal-target ceiling.

    Returns
    -------
    dict[str, list[FrameScore]]
        Scored frames of ``oracle_exact``, ``oracle_rounded`` and ``ideal_target``.

    .. code-block:: python

        scored = oracle_fixtures(ledger, "validation", val_frames, references, inputs.labels, settings)
    """
    lists = {"oracle_exact": oracle_lists(references), "oracle_rounded": oracle_lists(references, rounded=True),
             "ideal_target": ideal_lists(frames, labels, decode)}
    out = {}
    for name, found in lists.items():
        scored = score_lists(frames, found, references, decode)
        out[name] = scored
        m = summarize(evaluation_tables(frames[["frame_id"]], scored), k=k)
        distance = np.concatenate([s.primary[2] for s in scored])
        scope = f"{split}, {len(frames)} frames, {m['references']} references"
        if name.startswith("oracle"):
            for metric in ("f1", "ap", "p_at_k", "recall", "precision"):
                ledger.add("oracle", f"{name}: {metric} of injected reference coordinates", scope, 1.0, m[metric])
            limit = 0.0 if name == "oracle_exact" else math.sqrt(0.5)
            ledger.add("oracle", f"{name}: largest matched distance (px)", scope, [0.0, limit],
                       float(distance.max()) if len(distance) else None)
        else:
            ledger.add("oracle", "ideal Gaussian targets decoded at the real label density: recall, precision, F1, AP, "
                       "P@100 (ceiling, measured)", scope,
                       f"R {m['recall']:.6f}, P {m['precision']:.6f}, F1 {m['f1']:.6f}, AP {m['ap']:.6f}, "
                       f"P@{k} {m['p_at_k']:.6f}", None)
    return out
