"""V3 Stage 3D: a probe-correlation third channel for IMG (protocol ``3D-F1``; V3.8; ``stage_03d/freeze_r1``).

Can IMG find more weak Bragg centers at a comparable false-positive burden when channel 3 carries a probe
correlation of the measured frame? The sealed freeze r1 is the authority; this module executes it in registered,
resumable steps bound to the plan fingerprint (freeze digest and implementation digests):

0. **Pins**: the freeze ``SHA256SUMS`` and every file, the V3.8 prompt, the verified 1A/3A/3C/replay snapshots, the
   probe frame table, the challenge manifest and the configuration (= the freeze rules).
1. **Fixtures** on synthetic arrays (F1-F6, classes, branches, partitions, aliases, decisions, coverage, fit loop).
2. **Label-free audit** (CPU): identity columns, HDF5 stacks and the original count draws only; kernels, the shared
   asinh scale, channel 3 of every arm, classes A1-A10, then the **sealed branch receipt**. No target, reference,
   label, prediction, candidate or checkpoint is read before it.
3. **Parity** (A100): P1 (audit inputs = production inputs, bitwise), R1 (order, record, start, batch order), R4
   (reused files, metric specification, one rescoring), R2 (25-update prefix replay of IMG h0/h1) and R3 (e050
   inference replay). An integrity failure stops; a refit happens only under the predeclared reuse limitation.
4. **Fits** (A100): the branch's arms at IMG's paired seeds (1,250 updates, e050); the 25-update fit check.
5. **Predictions** (A100): every scored partition (aliases logged, never rescored), latency, figure frames.
6. **Scoring** (CPU): the unchanged Stage 3A full-partition scorer.
7. **Operating analysis** (CPU): replay r3's rules per partition, equal-count coverage, known answers.
8. **Summary**: contrasts, rate matching, matched localization, coverage, transitions, the three conclusions and
   the recommendation (scientific decision PENDING until the agent verifies the evidence).

Outputs in ``reports/v3/stage_03d/job_<id>/`` (see ``REPORT.md`` there).

.. code-block:: python

    # on the allocated A100 (slurm/v3_stage03d_probe.sbatch):
    probe("configs/pilot_v3.yaml", "job_123", workers=16)
"""

from __future__ import annotations

import fcntl
import hashlib
import io
import math
import os
import platform
import resource
import socket
import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dinoexplora_pilot.v3 import diagnostics as dg
from dinoexplora_pilot.v3 import metrics, scoring
from dinoexplora_pilot.v3 import readout as ro
from dinoexplora_pilot.v3 import replay03c as rp3
from dinoexplora_pilot.v3 import stage03a as s3a
from dinoexplora_pilot.v3 import stage03b as s3b
from dinoexplora_pilot.v3 import stage03c as s3c
from dinoexplora_pilot.v3.common import (
    V3Roots,
    fingerprint,
    git_state,
    load_v3_config,
    read_json,
    require,
    sha256_file,
    v3_roots,
    write_csv,
    write_json,
    write_parquet,
    write_text,
)
from dinoexplora_pilot.v3.stage01 import Checks, _module_files, log
from dinoexplora_pilot.v3.stage02 import (
    COMPOSITE,
    _mask,
    interval,
    load_base,
    pinned,
    seal_step,
    snapshot_sums,
    step_done,
)
from dinoexplora_pilot.v3.stage03b import SAME_AS_3A, contrast_row, seed_pair

TITLE = "Stage 3D: a probe-correlation third channel for IMG (fixed filter, effective angle, actual probe)"
STAGE = "3D"
PROTOCOL = "3D-F1"
CHECK_IDS = ("V3-03D-fixtures", "V3-03D-pins", "V3-03D-audit", "V3-03D-receipt", "V3-03D-parity", "V3-03D-fits",
             "V3-03D-fit-check", "V3-03D-predict", "V3-03D-scoring", "V3-03D-operating", "V3-03D-known-answers",
             "V3-03D-integrity")
CONDITIONS = ("clean", "nominal_counted", "defocus_p_B", "defocus_m_C", "astig_D", "alpha105_E")
PHYSICAL = ("defocus_p_B", "defocus_m_C", "astig_D", "alpha105_E")
SEEDS = ("h0", "h1")
CLASSES = ("identical", "redundant", "distinguishable", "ambiguous")
CLEAN_CLASSES = ("identical", "redundant")
POPULATIONS = ("train", *CONDITIONS)
SWAP_PARTNER = {"defocus_p_B": "defocus_m_C", "defocus_m_C": "defocus_p_B"}
DETECTOR = (256, 256)
CENTER = (128, 128)
N_DRAWS = 2000
N_FAMILIES = 7
OVERALL_IRAP = "irap_px2__frame_balanced__linear"
# The sealed receipt is the only place the branch is decided; later steps read it, never recompute it.
RECEIPT = "audit/branch_receipt.json"
# Identity columns only: the probe frame table also holds label summaries, which the audit never reads.
PROBE_FRAME_COLUMNS = ["split", "frame_id", "family_id", "uuid", "view_id", "candidate_id", "path", "file_sha256",
                       "meas_key", "probe_key", "depth_A", "depth_index", "probe_sum", "nominal_alpha_mrad",
                       "alpha_eff_mrad", "energy_kev", "plane_sha256"]
FRAME_1A_COLUMNS = ["logical_id", "view_id", "family_id", "nominal_alpha_mrad", "semiangle_effective_mrad",
                    "file_sha256", "probe_sum", "depth_index"]


# ---------------------------------------------------------------------------------------------------------------------
# Channel 3: correlation, scale, transform (freeze r1 Section 3)
# ---------------------------------------------------------------------------------------------------------------------


def unit_kernel(probe: np.ndarray) -> np.ndarray:
    """The unit-sum kernel P / sum(P) in float64 (unshifted; the kernel-level audit metrics use it).

    .. code-block:: python

        k = unit_kernel(probe)   # k.sum() == 1
    """
    p = np.asarray(probe, np.float64)
    return p / p.sum(dtype=np.float64)


def response(meas: np.ndarray, probe: np.ndarray) -> np.ndarray:
    """C(M, P): ``v2.controls.hybrid_response`` unchanged (float64, unit-sum ifftshifted kernel, power 0.85).

    .. code-block:: python

        c = response(plane, template)
    """
    from dinoexplora_pilot.v2.controls import hybrid_response

    return hybrid_response(np.asarray(meas), np.asarray(probe))


def scale_constants(maps: Sequence[np.ndarray]) -> tuple[float, float]:
    """s = median |C| and a = RMS of asinh(C / s) over every pixel of ``maps`` (float64).

    Raises
    ------
    ValueError
        If a map is not finite or s or a is not finite and positive (branch B0).

    .. code-block:: python

        s, a = scale_constants([*fixed_maps, *angle_maps])   # 3,150 clean training maps
    """
    require(len(maps) > 0, "no response map for the scale constants")
    for m in maps:
        require(np.isfinite(m).all(), "a training response map is not finite")
    s = float(np.median(np.concatenate([np.abs(np.asarray(m, np.float64)).ravel() for m in maps])))
    require(math.isfinite(s) and s > 0, f"scale s = {s!r} is not finite and positive")
    total, n = 0.0, 0
    # Sequential per-map accumulation keeps the sum order fixed (bitwise repeatable).
    for m in maps:
        v = np.arcsinh(np.asarray(m, np.float64) / s)
        total += float(np.sum(v * v))
        n += v.size
    a = math.sqrt(total / n)
    require(math.isfinite(a) and a > 0, f"scale a = {a!r} is not finite and positive")
    return s, a


def transform(c: np.ndarray, s: float, a: float) -> np.ndarray:
    """Z = asinh(C / s) / a, computed in float64 and cast once to float32 (no clipping).

    .. code-block:: python

        z = transform(c, s, a)
    """
    require(math.isfinite(s) and s > 0 and math.isfinite(a) and a > 0, "scale constants must be finite and > 0")
    return (np.arcsinh(np.asarray(c, np.float64) / s) / a).astype(np.float32)


def with_channel3(x: Any, z: Any) -> Any:
    """A copy of model inputs ``x`` (..., 3, H, W) with channel 3 replaced by ``z`` (..., H, W); channels 1-2 unchanged.

    .. code-block:: python

        arm = with_channel3(x[index], z[index])
    """
    import torch

    out = x.clone()
    out[..., 2, :, :] = z if isinstance(z, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(z))
    return out


def array_sha256(a: np.ndarray) -> str:
    """SHA-256 of an array's C-ordered bytes (dtype and shape fixed by the caller).

    .. code-block:: python

        array_sha256(z)
    """
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def keyed_order(population: str, ids: Sequence[str], prefix: str) -> list[int]:
    """Row indices of ``ids`` ordered by sha256(prefix + population + "|" + id) (label-free, predetermined).

    .. code-block:: python

        keyed_order("train", ids, "stage3d-v2-sample|")[:64]
    """
    keys = [hashlib.sha256(f"{prefix}{population}|{i}".encode()).hexdigest() for i in ids]
    return sorted(range(len(ids)), key=lambda k: keys[k])


# ---------------------------------------------------------------------------------------------------------------------
# Audit metrics and classes (freeze r1 Section 5)
# ---------------------------------------------------------------------------------------------------------------------


def rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    """||a - b||_2 / ||b||_2 in float64 over all elements (``b`` is the reference); NaN for a zero denominator.

    .. code-block:: python

        rel_l2(z_matched, z_angle)
    """
    a64, b64 = np.asarray(a, np.float64), np.asarray(b, np.float64)
    den = float(np.sqrt(np.sum(b64 * b64)))
    return float(np.sqrt(np.sum((a64 - b64) ** 2)) / den) if den > 0 else math.nan


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    """Pearson correlation of two arrays over all elements (NaN if either is constant).

    .. code-block:: python

        pearson(c_angle, c_fixed)
    """
    a64, b64 = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    a64, b64 = a64 - a64.mean(), b64 - b64.mean()
    den = float(np.sqrt(np.sum(a64 * a64) * np.sum(b64 * b64)))
    return float(np.sum(a64 * b64) / den) if den > 0 else math.nan


def classify(rel: Sequence[float], identical: Sequence[bool], tau_round: float, tau_info: float) -> dict[str, Any]:
    """The audit class of one population (first match: identical, redundant, distinguishable, ambiguous).

    A non-finite metric makes the record ``finite = False`` (branch B0 through A8); its class is then ``ambiguous``.

    .. code-block:: python

        classify([0.0, 2e-6], [True, False], 1e-5, 1e-2)["class"]   # 'redundant'
    """
    r = np.asarray(rel, np.float64)
    ident = np.asarray(identical, bool)
    require(len(r) > 0 and len(r) == len(ident), "a class needs a non-empty population")
    finite = bool(np.isfinite(r).all())
    mx = float(np.max(r)) if finite else math.nan
    p95 = float(np.percentile(r, 95)) if finite else math.nan
    if not finite:
        cls = "ambiguous"
    elif ident.all():
        cls = "identical"
    elif mx <= tau_round:
        cls = "redundant"
    elif p95 >= tau_info:
        cls = "distinguishable"
    else:
        cls = "ambiguous"
    return {"class": cls, "n": len(r), "n_identical": int(ident.sum()), "max_rel_l2": mx, "p95_rel_l2": p95,
            "finite": finite}


def radial_profile(k: np.ndarray, center: tuple[int, int] = CENTER, step: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Mean of ``k`` in rings of width ``step`` px about ``center``: (bin centres, profile).

    .. code-block:: python

        r, p = radial_profile(unit_kernel(probe))
    """
    rr, cc = np.indices(k.shape)
    b = np.floor(np.hypot(rr - center[0], cc - center[1]) / step).astype(np.int64).ravel()
    sums = np.bincount(b, weights=np.asarray(k, np.float64).ravel())
    counts = np.bincount(b)
    prof = np.where(counts > 0, sums / np.maximum(counts, 1), np.nan)
    return (np.arange(len(prof)) + 0.5) * step, prof


def half_radius(k: np.ndarray, step: float = 0.5) -> float:
    """r50: the first radius after the profile maximum where the radial profile falls to half its maximum (linear
    interpolation between bin centres; NaN if it never does).

    .. code-block:: python

        half_radius(unit_kernel(probe))   # ~ alpha / (lambda dq)
    """
    r, p = radial_profile(k, step=step)
    ok = np.isfinite(p)
    r, p = r[ok], p[ok]
    top = int(np.argmax(p))
    half = 0.5 * p[top]
    below = np.flatnonzero(p[top:] <= half)
    if not len(below):
        return math.nan
    i = top + int(below[0])
    if i == 0:
        return float(r[0])
    r0, r1, p0, p1 = r[i - 1], r[i], p[i - 1], p[i]
    return float(r0 + (p0 - half) / (p0 - p1) * (r1 - r0)) if p0 != p1 else float(r1)


def centroid_offset(k: np.ndarray, center: tuple[int, int] = CENTER) -> float:
    """Distance of the kernel centroid from ``center`` (px).

    .. code-block:: python

        centroid_offset(unit_kernel(probe))   # <= 0.05 for a centred probe
    """
    kk = np.asarray(k, np.float64)
    kk = kk / kk.sum()
    rr, cc = np.indices(kk.shape)
    return float(np.hypot(np.sum(kk * rr) - center[0], np.sum(kk * cc) - center[1]))


def wavelength_A(energy_kev: float) -> float:
    """Relativistic electron wavelength in angstrom.

    .. code-block:: python

        wavelength_A(300.0)   # 0.019687
    """
    h, m0, e, c = 6.62607015e-34, 9.1093837015e-31, 1.602176634e-19, 299792458.0
    v = float(energy_kev) * 1e3
    return h / math.sqrt(2 * m0 * e * v * (1 + e * v / (2 * m0 * c * c))) * 1e10


def disk_radius_px(alpha_mrad: float, energy_kev: float, dq: float) -> float:
    """Probe-disk radius alpha / (lambda dq) in detector pixels.

    .. code-block:: python

        disk_radius_px(1.0, 300.0, 0.02)   # 2.5397
    """
    return float(alpha_mrad) * 1e-3 / (wavelength_A(energy_kev) * float(dq))


def match_key(alpha: float, keys: Sequence[float], tol: float) -> float:
    """The library key within ``tol`` mrad of ``alpha`` (exactly one, else the run stops: B0).

    .. code-block:: python

        match_key(2.1, [1.0, 2.0, 4.0, 1.05, 2.1, 4.2], 1e-9)   # 2.1
    """
    hits = [k for k in keys if abs(float(alpha) - float(k)) <= tol]
    require(len(hits) == 1, f"effective semiangle {alpha!r} mrad matches {len(hits)} library keys")
    return float(hits[0])


# ---------------------------------------------------------------------------------------------------------------------
# Branch, partitions, aliases (freeze r1 Section 6)
# ---------------------------------------------------------------------------------------------------------------------


def decide_branch(integrity: Mapping[str, bool], classes: Mapping[str, Mapping[str, Any]]
                  ) -> tuple[str, list[str], dict[str, Any]]:
    """The receipt's branch, applied in order B0, B3, B4, B2, B1 (freeze r1 Section 6), its reasons and the matched
    claim (allowed only in B2).

    .. code-block:: python

        branch, reasons, matched = decide_branch(integrity, classes)
    """
    failed = sorted(k for k, ok in integrity.items() if not ok)
    nonfinite = sorted(k for k, c in classes.items() if not c.get("finite", True))
    if failed or nonfinite:
        reasons = [f"integrity failed: {k}" for k in failed] + [f"non-finite audit metric: {k}" for k in nonfinite]
        return "B0", reasons, {"allowed": False, "why": "B0 stop"}
    if classes["A1-train"]["class"] != "identical":
        a1 = classes["A1-train"]
        return "B3", [(f"A1-train {a1['class']}: Matched and Angle training channels are not bitwise identical "
                       f"({a1['n_identical']}/{a1['n']} frames)")], {"allowed": False, "why": "B3 stop for review"}
    if classes["A2"]["class"] != "distinguishable":
        return "B4", [(f"A2 {classes['A2']['class']}: Angle is not distinguishable from Fixed on 1 and 4 mrad "
                       "training inputs; only the fixed filter is informative")], \
            {"allowed": False, "why": "B4: no Matched arm"}
    a3 = [c for c in CONDITIONS if classes[f"A3/{c}"]["class"] == "distinguishable"]
    bad = [k for k in ("A4", "A5a", "A5b/defocus_p_B", "A5b/defocus_m_C") if classes[k]["class"] not in CLEAN_CLASSES]
    if a3 and not bad:
        return "B2", [f"A3 distinguishable in {a3}; A4, A5a and A5b identical or redundant"], \
            {"allowed": True, "why": "clean same-angle control", "conditions": a3}
    if a3:
        why = ("matched attribution withheld: " + ", ".join(f"{k} {classes[k]['class']}" for k in bad)
               + " (generator difference or specimen-linked setting)")
        return "B1", [f"A3 distinguishable in {a3} but {why}"], {"allowed": False, "why": why, "conditions": a3}
    return "B1", ["A1-train identical, A2 distinguishable, A3 not distinguishable in any condition"], \
        {"allowed": False, "why": "Matched redundant or ambiguous: no exposure-specific claim"}


def branch_partitions(matrix: Mapping[str, Any], branch: str) -> list[dict[str, Any]]:
    """The branch's logical partitions in matrix order.

    .. code-block:: python

        len(branch_partitions(matrix, "B1"))   # 38
    """
    return [dict(p) for p in matrix["partitions"] if branch in p["branches"]]


def alias_table(parts: Sequence[Mapping[str, Any]], identical: Mapping[tuple[str, str, str], bool]
                ) -> list[dict[str, Any]]:
    """Aliases: a partition whose model weights and complete evaluation tensors equal an earlier partition's bitwise.

    ``identical[(condition, kernel_a, kernel_b)]`` is True only when channel 3 of every frame is bitwise equal
    (channels 1-2 are X in every arm). IMG (no kernel) never aliases a kernel arm.

    .. code-block:: python

        aliases = alias_table(branch_partitions(matrix, "B2"), {("clean", "matched", "angle"): True})
    """
    out = []
    for i, p in enumerate(parts):
        for q in parts[:i]:
            # Alias only to a partition that is itself scored (no alias chains).
            if (p["weights"] == q["weights"] and p["condition"] == q["condition"] and p["kernel"] and q["kernel"]
                    and (p["kernel"] == q["kernel"] or identical.get((p["condition"], p["kernel"], q["kernel"]))
                         or identical.get((p["condition"], q["kernel"], p["kernel"])))
                    and not any(a["partition"] == q["id"] for a in out)):
                out.append({"partition": p["id"], "alias_of": q["id"],
                            "why": f"same weights {p['weights']}; channel 3 {p['kernel']} = {q['kernel']} "
                                   f"bitwise on every {p['condition']} frame"})
                break
    return out


def unit_of(p: Mapping[str, Any]) -> str:
    """Evidence unit ``<arm>:<seed>`` of a partition.

    .. code-block:: python

        unit_of({"arm": "IMG-Angle", "seed": "h0"})   # 'IMG-Angle:h0'
    """
    return f"{p['arm']}:{p['seed']}"


def name_of(p: Mapping[str, Any]) -> str:
    """Folder name ``<arm>_<seed>`` of a partition (candidates, partitions, operating outputs).

    .. code-block:: python

        name_of({"arm": "D-cal", "seed": "h1"})   # 'D-cal_h1'
    """
    return f"{p['arm']}_{p['seed']}"


def validate_receipt(receipt: Mapping[str, Any], schema: Mapping[str, Any]) -> list[str]:
    """Problems of a receipt against the frozen schema (required keys, enums, constants, digest patterns).

    .. code-block:: python

        assert not validate_receipt(receipt, schema)
    """
    bad = [f"missing {k}" for k in schema["required"] if k not in receipt]
    props = schema["properties"]
    for k, spec in props.items():
        if k not in receipt:
            continue
        v = receipt[k]
        if "const" in spec and v != spec["const"]:
            bad.append(f"{k} != {spec['const']!r}")
        if "enum" in spec and v not in spec["enum"]:
            bad.append(f"{k} not in {spec['enum']}")
        if spec.get("pattern") == "^[0-9a-f]{64}$" and not (isinstance(v, str) and len(v) == 64
                                                           and all(ch in "0123456789abcdef" for ch in v)):
            bad.append(f"{k} is not a SHA-256 digest")
    const = props["constants"]
    for k in const["required"]:
        if k not in receipt.get("constants", {}):
            bad.append(f"constants.{k} missing")
    for k, spec in const["properties"].items():
        v = receipt.get("constants", {}).get(k)
        if "const" in spec and v != spec["const"]:
            bad.append(f"constants.{k} != {spec['const']!r}")
        if "exclusiveMinimum" in spec and not (isinstance(v, int | float) and v > spec["exclusiveMinimum"]):
            bad.append(f"constants.{k} not > {spec['exclusiveMinimum']}")
    enum = props["classes"]["additionalProperties"]["properties"]["class"]["enum"]
    for k, c in receipt.get("classes", {}).items():
        if c.get("class") not in enum:
            bad.append(f"classes.{k} has class {c.get('class')!r}")
    for a in receipt.get("aliases", []):
        if not {"partition", "alias_of", "why"} <= set(a):
            bad.append("alias entry incomplete")
    return bad


def batch_order_digest(ids: Sequence[str], order_seed: int, batch: int, epochs: int) -> str:
    """The e050 batch-order digest of a fit (fingerprint of every batch's fingerprint), computed without training.

    .. code-block:: python

        batch_order_digest(td.ids, 29, 64, 50)   # = fit.json batch_order["50"]
    """
    from dinoexplora_pilot.probe import probe_order

    digests = []
    for epoch in range(epochs):
        order = probe_order(ids, order_seed, epoch)
        digests += [fingerprint(order[b:b + batch]) for b in range(0, len(order), batch)]
    return fingerprint(digests)


# ---------------------------------------------------------------------------------------------------------------------
# Coverage and overlap (freeze r1 Section 10)
# ---------------------------------------------------------------------------------------------------------------------


def near_ranks(cand_rc: np.ndarray, ref_rc: np.ndarray, radius: float) -> np.ndarray:
    """Per reference of one frame: the smallest stored rank among candidates within ``radius`` (inclusive, Euclidean
    as in the matchers), or -1.

    .. code-block:: python

        near_ranks(np.array([[10.0, 10.0]]), np.array([[11.0, 11.0]]), 2.0)   # [0]
    """
    from scipy.spatial import cKDTree

    cand_rc = np.asarray(cand_rc, np.float64).reshape(-1, 2)
    ref_rc = np.asarray(ref_rc, np.float64).reshape(-1, 2)
    out = np.full(len(ref_rc), -1, np.int64)
    if not len(cand_rc) or not len(ref_rc):
        return out
    edges = cKDTree(cand_rc).sparse_distance_matrix(cKDTree(ref_rc), math.nextafter(radius, math.inf),
                                                    output_type="coo_matrix")
    p, q = edges.row.astype(np.int64), edges.col.astype(np.int64)
    keep = np.hypot(*(cand_rc[p] - ref_rc[q]).T) <= radius
    p, q = p[keep], q[keep]
    best = np.full(len(ref_rc), np.iinfo(np.int64).max)
    np.minimum.at(best, q, p)
    return np.where(best < np.iinfo(np.int64).max, best, -1)


def covered(near: np.ndarray, ref_frame: np.ndarray, limit: np.ndarray) -> np.ndarray:
    """References covered by the first ``limit[frame]`` candidates of their frame.

    .. code-block:: python

        covered(np.array([0, 5, -1]), np.array([0, 0, 1]), np.array([3, 3]))   # [True, False, False]
    """
    near = np.asarray(near, np.int64)
    return (near >= 0) & (near < np.asarray(limit, np.int64)[np.asarray(ref_frame, np.int64)])


def pair_limits(len_left: np.ndarray, len_right: np.ndarray, k: int | None) -> np.ndarray:
    """Per-frame list length used for both arms: min(K, L_left, L_right), or the paired minimum when ``k`` is None.

    .. code-block:: python

        pair_limits(np.array([120, 50]), np.array([90, 70]), 100)   # [90, 50]
    """
    lim = np.minimum(np.asarray(len_left, np.int64), np.asarray(len_right, np.int64))
    return lim if k is None else np.minimum(lim, int(k))


def pooled_share(hit: np.ndarray, member: np.ndarray, family: np.ndarray, multiplicity: np.ndarray) -> np.ndarray:
    """Multiplicity-weighted pooled share of ``member`` references that are ``hit``, for every row (as replay r3's
    recall): sum_f m_f hits_f / sum_f m_f n_f; NaN where undefined.

    .. code-block:: python

        pooled_share(cov, weak, fam, mm)[0]
    """
    fam = np.asarray(family, np.int64)
    m = np.atleast_2d(np.asarray(multiplicity, np.float64))
    num = m @ np.bincount(fam[member & hit], minlength=m.shape[1]).astype(np.float64)
    den = m @ np.bincount(fam[member], minlength=m.shape[1]).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


def overlap_bins(ref_rc: np.ndarray, ref_frame: np.ndarray, frame_radius: np.ndarray,
                 edges: Sequence[float] = (1.0, 1.5, 2.0)) -> tuple[np.ndarray, np.ndarray]:
    """Per reference: d_nn / (2 r(alpha_eff)) and its bin index 0..3 for [0, 1), [1, 1.5), [1.5, 2), [2, inf);
    d_nn = the nearest other reference of the same frame (inf for a lone reference).

    .. code-block:: python

        ratio, b = overlap_bins(rc, frame, radius_px)
    """
    from scipy.spatial import cKDTree

    ref_rc = np.asarray(ref_rc, np.float64).reshape(-1, 2)
    ref_frame = np.asarray(ref_frame, np.int64)
    d = np.full(len(ref_rc), np.inf)
    for f in np.unique(ref_frame):
        sel = np.flatnonzero(ref_frame == f)
        if len(sel) > 1:
            dist, _ = cKDTree(ref_rc[sel]).query(ref_rc[sel], k=2)
            d[sel] = dist[:, 1]
    ratio = d / (2.0 * np.asarray(frame_radius, np.float64)[ref_frame])
    return ratio, np.digitize(ratio, edges, right=False)


# ---------------------------------------------------------------------------------------------------------------------
# The three conclusions (freeze r1 Section 11)
# ---------------------------------------------------------------------------------------------------------------------


def _ge(x: Any, v: float) -> bool:
    return bool(np.isfinite(x) and x >= v)


def _gt(x: Any, v: float) -> bool:
    return bool(np.isfinite(x) and x > v)


def _lt(x: Any, v: float) -> bool:
    return bool(np.isfinite(x) and x < v)


def overall_label(rows: Mapping[str, Mapping[str, Any]], rate_ok: bool) -> dict[str, Any]:
    """Conclusion 1 (r1 Section 8.2, all eight criteria) for one arm - IMG contrast.

    ``rows`` holds paired-contrast rows (``estimate``, ``low_95``, ``high_95``, ``seeds``) keyed ``irap``, ``ap``,
    ``weak_b50``, ``strong_b50`` and ``mae_b50``; ``rate_ok`` is the B50 rate match without exhaustion.

    .. code-block:: python

        overall_label(rows, True)["label"]
    """
    ir = rows["irap"]
    criteria = {"1_irap_gain_0.010": _ge(ir["estimate"], 0.010),
                "2_both_seeds_positive": all(_gt(s, 0.0) for s in ir["seeds"]),
                "3_irap_low_above_0": _gt(ir["low_95"], 0.0),
                "4_ap_low_above_-0.010": _gt(rows["ap"]["low_95"], -0.010),
                "5_b50_weak_low_above_-0.03": _gt(rows["weak_b50"]["low_95"], -0.03),
                "6_b50_strong_low_above_-0.03": _gt(rows["strong_b50"]["low_95"], -0.03),
                "7_b50_mae_high_below_0.05": _lt(rows["mae_b50"]["high_95"], 0.05),
                "8_b50_rate_matched_unexhausted": bool(rate_ok)}
    if _lt(ir["high_95"], 0.010):
        label = "NO_MEANINGFUL_GAIN"
    elif all(criteria.values()):
        label = "ADVANCE"
    else:
        label = "INCONCLUSIVE"
    return {"label": label, "criteria": criteria, "failed": [k for k, ok in criteria.items() if not ok]}


def practical_label(row: Mapping[str, Any], rate_ok: bool, gain: float = 0.03) -> str:
    """Conclusion 2 at one budget: PRACTICAL_GAIN, NO_PRACTICAL_GAIN or UNRESOLVED (intensity-weighted recall).

    .. code-block:: python

        practical_label({"estimate": 0.04, "low_95": 0.01, "high_95": 0.07, "seeds": [0.03, 0.05]}, True)
    """
    if (_ge(row["estimate"], gain) and all(_gt(s, 0.0) for s in row["seeds"]) and _gt(row["low_95"], 0.0)
            and rate_ok):
        return "PRACTICAL_GAIN"
    if _lt(row["high_95"], gain) and rate_ok:
        return "NO_PRACTICAL_GAIN"
    return "UNRESOLVED"


def weak_label(end_cov: Mapping[str, Any], min_cov: Mapping[str, Any], weak_b50: Mapping[str, Any],
               rate_ok: bool) -> dict[str, Any]:
    """Conclusion 3: WEAK_RECOVERY only when all three weakest-quarter gains have a lower bound above zero.

    .. code-block:: python

        weak_label(end_row, min_row, b50_row, True)["label"]
    """
    parts = {"end_geometric_coverage": _gt(end_cov["low_95"], 0.0),
             "equal_count_coverage_paired_minimum": _gt(min_cov["low_95"], 0.0),
             "b50_one_to_one_recall_rate_matched": _gt(weak_b50["low_95"], 0.0) and bool(rate_ok)}
    return {"label": "WEAK_RECOVERY" if all(parts.values()) else "NO_WEAK_RECOVERY_SHOWN", "parts": parts}


def supported(row: Mapping[str, Any]) -> bool:
    """Support for an increment: IR-AP lower bound > 0 and both seed points > 0.

    .. code-block:: python

        supported({"low_95": 0.002, "seeds": [0.01, 0.004]})   # True
    """
    return _gt(row["low_95"], 0.0) and all(_gt(s, 0.0) for s in row["seeds"])


def recommendation(branch: str, labels: Mapping[str, Mapping[str, Any]], support: Mapping[str, bool],
                   matched: Mapping[str, Any]) -> dict[str, Any]:
    """The recommendation map of freeze r1 Section 11 with the weak-peak qualifier.

    ``labels[cid]`` holds ``overall``, ``weak`` (and ``practical``) for every arm - IMG contrast of the branch;
    ``support`` holds C3, C5 and C6 support.

    .. code-block:: python

        rec = recommendation("B1", labels, {"C3": False}, {"allowed": False})
    """
    primary = {"B1": "C1", "B2": "C4", "B4": "C2"}[branch]
    arm_of = {"C1": "IMG-Angle", "C2": "IMG-Fixed", "C4": "IMG-Matched"}
    if labels[primary]["overall"]["label"] != "ADVANCE":
        return {"recommend": "RETAIN_IMG", "case": "primary not ADVANCE: retain IMG", "attribution": "none",
                "weak_peaks": False, "primary": primary}
    if branch == "B4":
        arm, case, attribution = "IMG-Fixed", "B4 ADVANCE", "fixed filtering (only the fixed filter is informative)"
    elif branch == "B2" and support.get("C5") and support.get("C6") and matched.get("allowed"):
        arm, case = "IMG-Matched", "B2 ADVANCE with C5 and C6 supported and a valid same-angle control"
        attribution = "matched probe beyond angle and filtering (inference-time swap, simulation only)"
    else:
        gate = labels["C1"]["overall"]["label"] if branch == "B2" else "ADVANCE"
        if gate != "ADVANCE":
            return {"recommend": "RETAIN_IMG",
                    "case": "B2 ADVANCE without matched attribution; C1 not ADVANCE: retain IMG",
                    "attribution": "unresolved", "weak_peaks": False, "primary": primary}
        if support.get("C3"):
            arm, case, attribution = "IMG-Angle", "ADVANCE with C3 supported", "effective angle beyond filtering"
        elif labels["C2"]["overall"]["label"] == "ADVANCE":
            arm, case, attribution = "IMG-Fixed", "ADVANCE, C3 not supported, C2 ADVANCE", "fixed filtering suffices"
        else:
            arm, case, attribution = "IMG-Angle", "ADVANCE, C3 not supported, C2 not ADVANCE", "unresolved"
    cid = {v: k for k, v in arm_of.items()}[arm]
    weak = labels[cid]["overall"]["label"] == "ADVANCE" and labels[cid]["weak"]["label"] == "WEAK_RECOVERY"
    return {"recommend": arm, "case": case, "attribution": attribution, "weak_peaks": bool(weak), "primary": primary,
            "note": "replacement recommended for weak peaks" if weak else
            "overall gain without weak-peak recovery (not a weak-peak replacement)"}


# ---------------------------------------------------------------------------------------------------------------------
# Freeze, pins and plan
# ---------------------------------------------------------------------------------------------------------------------


def load_freeze(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """The sealed freeze r1: ``SHA256SUMS`` digest as configured and every listed file re-hashed.

    .. code-block:: python

        fz = load_freeze(cfg)
        fz["matrix"]["counts"]["B1"]   # 38
    """
    st = cfg["stage03d"]["freeze"]
    folder = Path(st["folder"])
    require(sha256_file(folder / "SHA256SUMS") == st["sha256sums_sha256"], "freeze r1 SHA256SUMS changed")
    sums = snapshot_sums(folder)
    for name, digest in sums.items():
        require(sha256_file(folder / name) == digest, f"freeze r1 {name} differs from its SHA256SUMS")
    return {"folder": folder, "sums": sums, "matrix": read_json(folder / "matrix.json"),
            "rules": read_json(folder / "decision_rules.json"), "schema": read_json(folder / "receipt_schema.json"),
            "sources": read_json(folder / "sources.json")}


def settings_agree(cfg: Mapping[str, Any], fz: Mapping[str, Any]) -> list[str]:
    """Every configured setting that differs from the frozen rules (an empty list means agreement).

    .. code-block:: python

        assert not settings_agree(cfg, load_freeze(cfg))
    """
    st, mx, rules, src = cfg["stage03d"], fz["matrix"], fz["rules"], fz["sources"]
    op = mx["operating"]
    audit = rules["audit"]["tolerances"]
    checks = {
        "dose": float(st["dose"]) == float(src["data"]["dose"]),
        "count_seed": int(st["count_seed"]) == int(src["data"]["count_seed"]),
        "head_seeds": {k: dict(v) for k, v in st["head_seeds"].items()} == mx["seeds"],
        "updates": int(st["epochs"]) * 25 == 1250 == mx["fits"]["IMG-Angle_h0"]["updates"],
        "fit_check_updates": int(st["fit_check_updates"]) == int(mx["fit_check_updates"]),
        "audit": {k: float(st["audit"][k]) for k in ("tau_round", "tau_info", "r50_px", "centroid_px",
                                                       "key_match_mrad", "z_abs_report")}
        == {k: float(audit[k]) for k in ("tau_round", "tau_info", "r50_px", "centroid_px", "key_match_mrad",
                                         "z_abs_report")}
        and int(st["audit"]["determinism_frames"]) == int(audit["determinism_frames"]),
        "budgets": [int(b) for b in st["operating"]["budgets"]] == op["budgets"]
        and int(st["operating"]["main_budget"]) == op["main_budget"],
        "threshold_radius": (float(st["operating"]["threshold"]), float(st["operating"]["radius_px"]))
        == (op["threshold"], op["radius_px"]),
        "rate_tolerance": dict(st["operating"]["rate_tolerance"]) == op["rate_tolerance"],
        "curve": {k: list(v) for k, v in st["operating"]["curve"].items()} == op["curve"],
        "coverage_K": [int(k) for k in st["coverage_K"]] == mx["coverage"]["K"],
        "v2_sample": int(st["v2_sample"]) == mx["v2_sample"]["frames_per_population"],
        "physical_weights": {k: float(v) for k, v in cfg["stage01"]["physical_weights"].items()}
        == mx["physical_weights"],
        "snapshots": {k: v["sha256sums_sha256"] for k, v in st["snapshots"].items()}
        == {k: src["snapshots"][k]["sha256sums_sha256"] for k in ("stage01a", "stage03a", "stage03c", "replay_r3")},
        "probe_frames": st["probe_frames"]["sha256"] == src["data"]["probe_frames"]["sha256"],
        "challenge": st["development_challenge_sha256"] == src["data"]["development_challenge"]["sha256"],
        "prompt": st["prompt"]["sha256"] == src["prompts"]["v3_8"]["sha256_at_c936576"],
        "conditions": list(cfg["stage03a"]["conditions"]) == list(CONDITIONS) == mx["conditions"],
    }
    return [k for k, ok in checks.items() if not ok]


def verify_pins(cfg: Mapping[str, Any], fz: Mapping[str, Any]) -> dict[str, Any]:
    """Prompt, snapshots, probe frame table, challenge, family resamples and the reused IMG records, all pinned.

    .. code-block:: python

        pins = verify_pins(cfg, fz)
        pins["img_fit"]["h1"]["initial_state"]
    """
    st = cfg["stage03d"]
    require(sha256_file(st["prompt"]["path"]) == st["prompt"]["sha256"], "the V3.8 prompt changed")
    snaps = {}
    for k, v in st["snapshots"].items():
        path = Path(v["path"])
        require(sha256_file(path / "SHA256SUMS") == v["sha256sums_sha256"], f"verified {k} snapshot changed")
        snaps[k] = {"path": path, "sums": snapshot_sums(path)}
    require(sha256_file(st["probe_frames"]["path"]) == st["probe_frames"]["sha256"], "probe frame table changed")
    src = fz["sources"]["data"]
    project = Path(cfg["paths"]["project"])
    for key in ("development_challenge", "family_weights"):
        require(sha256_file(project / src[key]["path"]) == src[key]["sha256"], f"{key} changed")
    reuse = fz["matrix"]["img_reuse"]
    img_fit, inputs = {}, {}
    for seed, r in reuse.items():
        snap = snaps[r["snapshot"]]
        img_fit[seed] = read_json(pinned(snap["path"], f"heads/{r['fit']}/fit.json", snap["sums"]))
        inputs[seed] = read_json(pinned(snap["path"], "inputs.json", snap["sums"]))
        require(img_fit[seed]["initial_state"] == r["initial_state"]
                and img_fit[seed]["batch_order"]["50"] == r["batch_order_50"], f"IMG {seed} fit record changed")
    plans = {k: read_json(pinned(snaps[k]["path"], "plan.json", snaps[k]["sums"])) for k in ("stage03a", "stage03c")}
    return {"snapshots": snaps, "img_fit": img_fit, "inputs3a": inputs["h0"], "inputs3c": inputs["h1"],
            "metric_spec": {k: p["metric_spec_sha256"] for k, p in plans.items()}, "reuse": reuse}


def replay_settings(cfg: Mapping[str, Any]) -> rp3.Settings:
    """Replay r3's rule settings with the 3D budgets (B25, B50, B100, B650; R050 and END always present).

    .. code-block:: python

        s = replay_settings(cfg)
        s.rules()   # ['B25', 'B50', 'B100', 'B650', 'R050', 'END']
    """
    op, m = cfg["stage03d"]["operating"], cfg["stage01"]["metrics"]
    fine, coarse = op["curve"]["fine"], op["curve"]["coarse"]
    grid = [*range(fine[0], fine[1] + 1, fine[2]), *range(coarse[0], coarse[1] + 1, coarse[2])]
    return rp3.Settings(tuple(float(b) for b in op["budgets"]), float(op["main_budget"]), (25.0, 50.0, 100.0),
                        float(op["threshold"]), float(op["radius_px"]), float(op["rate_tolerance"]["floor"]),
                        float(op["rate_tolerance"]["relative"]), tuple(float(b) for b in grid),
                        float(m["weakest_group_min_percentile"]), float(m["strongest_group_max_percentile"]),
                        int(m["rank_bins"]), tuple(float(e) for e in m["relative_strength_edges"]))


def make_plan(cfg: Mapping[str, Any], run_id: str, fz: Mapping[str, Any]) -> dict[str, Any]:
    """The registered plan; its fingerprint (freeze digest, settings, implementation digests) binds every receipt.

    .. code-block:: python

        plan = make_plan(cfg, "job_123", fz)
    """
    st = {k: v for k, v in cfg["stage03d"].items() if k != "workers"}
    return {"stage": STAGE, "protocol_id": PROTOCOL, "run_id": run_id,
            "freeze_sha256sums": cfg["stage03d"]["freeze"]["sha256sums_sha256"], "settings": st,
            "stage03a_settings": {k: v for k, v in cfg["stage03a"].items() if k != "workers"},
            "readout_version": ro.VERSION, "diagnostics_version": dg.VERSION,
            "metric_spec_sha256": fingerprint(metrics.specification(cfg["stage01"]["metrics"])),
            "physical_weights": cfg["stage01"]["physical_weights"], "code": _module_files(),
            "v2_config_sha256": cfg["paths"]["v2_config_sha256"], "counts": fz["matrix"]["counts"],
            "resources": {"request": "1 A100-SXM4-40GB, 32 CPUs, 3 h 30 min (shared QOS, account m5483_g)",
                          "estimate": "B1 80-110 min (1.35-1.8 A100-h); B2 90-120 min; worst B2 + refit ~2.4 h; "
                                      "B0/B3 stop 20-30 min",
                          "storage_estimate_GB": 2.2}}


# ---------------------------------------------------------------------------------------------------------------------
# Label-free tables, stacks and probes
# ---------------------------------------------------------------------------------------------------------------------


@dataclass
class Tables:
    """Label-free identity tables of the audit: training views, library stacks, development rows per condition.

    .. code-block:: python

        tables = load_tables(cfg, pins)
        tables.rows["astig_D"].view_id
    """

    train: pd.DataFrame
    library: pd.DataFrame
    rows: dict[str, pd.DataFrame]
    ids: list[str]
    dose: float
    count_seed: int
    cache_bytes: int
    integrity: dict[str, bool]
    inputs: dict[str, Any]


def load_tables(cfg: Mapping[str, Any], pins: Mapping[str, Any]) -> Tables:
    """The label-free views: V1 manifest (train/validation only), probe frame table (identity columns only), the
    challenge manifest and the 1A frame tables (identity columns only). No label, target or outcome column is read.

    .. code-block:: python

        tables = load_tables(cfg, pins)
    """
    from dinoexplora_pilot.counting import dose_quantile
    from dinoexplora_pilot.v2 import cohort
    from dinoexplora_pilot.v2 import physical_transfer_data as data
    from dinoexplora_pilot.v2.common import load_v2_config

    st = cfg["stage03d"]
    cfg2 = load_v2_config(cfg["paths"]["v2_config"])
    settings = cfg2["physical_transfer"]
    v1 = cohort.v1_config(cfg2)
    integrity: dict[str, bool] = {}
    dose = dose_quantile(*map(float, v1["views"]["dose_range"]), settings["eval_dose_quantile"])
    integrity["dose_exact"] = float(dose) == float(st["dose"])
    integrity["count_seed"] = int(settings["eval_count_seed"]) == int(st["count_seed"])
    train_all, dev = data.manifests(v1)   # pinned digest; read with split in (train, validation)
    integrity["splits_train_validation"] = set(train_all.split) | set(dev.split) <= {"train", "validation"}
    img = train_all[(train_all.slot.astype(str) == "0") & (train_all.role == "baseline")]
    img = img.sort_values("logical_id").reset_index(drop=True)
    library = train_all[train_all.role == "alpha105_E"].reset_index(drop=True)
    pf = pd.read_parquet(st["probe_frames"]["path"], columns=PROBE_FRAME_COLUMNS,
                         filters=[("split", "in", ["train", "validation"])])
    integrity["probe_frames_splits"] = set(pf.split) <= {"train", "validation"}
    pt = pf[pf.split == "train"].sort_values("frame_id").reset_index(drop=True)
    pv = pf[pf.split == "validation"].sort_values("frame_id").reset_index(drop=True)
    same = (len(pt) == len(img) == 1575 and pt.frame_id.tolist() == img.logical_id.tolist())
    for a, b in (("view_id", "view_id"), ("path", "path"), ("file_sha256", "file_sha256"),
                 ("depth_index", "depth_index"), ("probe_sum", "probe_sum")):
        same = same and pt[a].astype(str).tolist() == img[b].astype(str).tolist()
    integrity["training_views_equal_probe_frames"] = bool(same)
    ids = pv.frame_id.tolist()
    integrity["development_ids"] = len(ids) == 525 and set(ids) == set(dev.logical_id)
    dev_rows = dev.set_index("logical_id", drop=False).loc[ids].reset_index(drop=True)
    project = Path(cfg["paths"]["project"])
    source = Path(cfg["stage01"]["source"]["reports"])
    challenge = pd.read_parquet(source / "development_challenge.parquet")
    recorded = fingerprint(challenge.sort_values(["logical_id", "role"])[
        ["logical_id", "role", "field_sha256", "targets_sha256", "file_sha256"]].values.tolist())
    integrity["challenge_identity"] = recorded == read_json(source / "physical_inputs.json")["development_views"]
    rows = {"clean": dev_rows, "nominal_counted": dev_rows}
    for c in PHYSICAL:
        rows[c] = challenge[challenge.role == c].set_index("logical_id", drop=False).loc[ids].reset_index(drop=True)
    snap = pins["snapshots"]["stage01a"]
    for c in CONDITIONS:
        f = pd.read_parquet(pinned(snap["path"], f"evidence/original/{c}/frames.parquet", snap["sums"]),
                            columns=FRAME_1A_COLUMNS)
        r = rows[c]
        integrity[f"frames_1A_{c}"] = (f.logical_id.tolist() == r.logical_id.tolist()
                                       and f.view_id.tolist() == r.view_id.tolist()
                                       and f.file_sha256.tolist() == r.file_sha256.tolist()
                                       and np.array_equal(f.semiangle_effective_mrad.to_numpy(np.float64),
                                                          r.semiangle_effective_mrad.to_numpy(np.float64)))
    fam_train, fam_dev = set(img.family_id), set(dev_rows.family_id)
    integrity["families_21_7_disjoint"] = (len(fam_train) == 21 and len(fam_dev) == 7 and not fam_train & fam_dev
                                           and set(library.family_id) <= fam_train)
    integrity["no_evaluation_frame_in_training"] = not set(ids) & set(img.logical_id)
    keys = {str(k) for c in CONDITIONS for k in rows[c].probe_key} | set(img.probe_key) | set(library.probe_key)
    integrity["probe_key_own_stack"] = keys == {"dataProbe"}
    inputs = {"v1_manifest_sha256": v1["views"]["clean_manifest_sha256"],
              "v1_manifest_path": str(Path(v1["paths"]["pilot"]) / v1["generation"]["pilot"]["root_name"]
                                      / "manifest.parquet"),
              "challenge_path": str(source / "development_challenge.parquet"),
              "probe_frames_sha256": st["probe_frames"]["sha256"],
              "challenge_sha256": sha256_file(source / "development_challenge.parquet"),
              "splits_read": sorted(set(train_all.split) | set(dev.split) | set(pf.split)),
              "training_frames": len(img), "library_views": len(library), "development_frames": len(ids),
              "families_train": len(fam_train), "families_dev": len(fam_dev), "dose": float(dose),
              "count_seed": int(settings["eval_count_seed"]),
              "columns_probe_frames": PROBE_FRAME_COLUMNS, "columns_1A_frames": FRAME_1A_COLUMNS,
              "project": str(project)}
    return Tables(img, library, rows, ids, float(dose), int(settings["eval_count_seed"]),
                  int(float(v1["views"]["cache_bytes"])), integrity, inputs)


class ProbeReader:
    """The ``dataProbe`` of a view's own stack, read from bytes whose SHA-256 equals the manifest (cached per stack).

    .. code-block:: python

        p = ProbeReader().probe(view)
    """

    def __init__(self) -> None:
        self._probes: dict[tuple[str, str], np.ndarray] = {}

    def probe(self, view: Mapping[str, Any]) -> np.ndarray:
        """The stored probe (float32, max-normalized), checked finite, nonnegative and with the manifest's sum.

        .. code-block:: python

            p = reader.probe(view)
        """
        import h5py

        key = (str(view["path"]), str(view["file_sha256"]))
        if key not in self._probes:
            data = Path(view["path"]).read_bytes()
            require(hashlib.sha256(data).hexdigest() == view["file_sha256"], f"{view['path']}: bytes differ")
            with h5py.File(io.BytesIO(data), "r") as f:
                p = f[view["probe_key"]][()]
            require(p.shape == DETECTOR and np.isfinite(p).all() and (p >= 0).all(), f"{view['path']}: bad probe")
            require(float(p.sum(dtype=np.float64)) == float(view["probe_sum"]),
                    f"{view['path']}: probe sum differs from the manifest")
            self._probes[key] = p
        return self._probes[key]


@dataclass
class Library:
    """Templates per effective-semiangle key (training split only) and the stacks behind each key.

    .. code-block:: python

        lib = build_library(tables, reader)
        lib.template(2.1)
    """

    keys: list[float]
    rows: dict[float, list[dict[str, Any]]]
    probes: dict[float, np.ndarray]
    tol: float

    def key(self, alpha: float) -> float:
        """The view's library key (exactly one within the tolerance).

        .. code-block:: python

            lib.key(4.2)
        """
        return match_key(alpha, self.keys, self.tol)

    def template(self, alpha: float) -> np.ndarray:
        """The template probe at the view's key (the same array object for every frame at that key).

        .. code-block:: python

            p_angle = lib.template(view["semiangle_effective_mrad"])
        """
        return self.probes[self.key(alpha)]


def build_library(tables: Tables, reader: ProbeReader, tol: float) -> Library:
    """One template per key: the first stack in sorted (family_id, uuid, path) order among the training baseline
    (1.00/2.00/4.00 mrad) and training ``alpha105_E`` (1.05/2.10/4.20 mrad) stacks.

    .. code-block:: python

        lib = build_library(tables, reader, 1e-9)
    """
    stacks = pd.concat([tables.train, tables.library], ignore_index=True).drop_duplicates("path")
    rows: dict[float, list[dict[str, Any]]] = {}
    for alpha, g in stacks.groupby("semiangle_effective_mrad"):
        g = g.sort_values(["family_id", "uuid", "path"])
        rows[float(alpha)] = g.to_dict("records")
    probes = {k: reader.probe(v[0]) for k, v in rows.items()}
    return Library(sorted(rows), rows, probes, float(tol))


# ---------------------------------------------------------------------------------------------------------------------
# Features: X, M and channel 3 of every population (the audit computes them; a resume recomputes and compares)
# ---------------------------------------------------------------------------------------------------------------------


@dataclass
class Features:
    """Model inputs X, channel-3 maps Z per (population, kernel), digests and audit rows.

    .. code-block:: python

        feats = compute_features(cfg, tables, library, reader)
        feats.z[("train", "angle")].shape   # (1575, 256, 256)
    """

    s: float
    a: float
    x: dict[str, Any]
    z: dict[tuple[str, str], np.ndarray]
    frames: pd.DataFrame
    responses: pd.DataFrame
    zabs: pd.DataFrame
    ids: dict[str, list[str]]


def population_kernels(pop: str, view: Mapping[str, Any], partner: Mapping[str, Any] | None, lib: Library,
                       reader: ProbeReader) -> dict[str, np.ndarray]:
    """The kernels evaluated on one frame of a population (freeze r1 Section 5.4).

    .. code-block:: python

        kernels = population_kernels("astig_D", view, partner_view, lib, reader)
    """
    alpha = float(view["semiangle_effective_mrad"])
    out = {"fixed": lib.probes[lib.key(2.0)], "angle": lib.template(alpha), "matched": reader.probe(view)}
    if pop == "alpha105_E":
        out["nominal"] = lib.template(float(view["nominal_alpha_mrad"]))
    if pop in ("astig_D", *SWAP_PARTNER):
        require(partner is not None, f"{pop}: missing swap partner")
        out["swap"] = reader.probe(partner)
    return out


COMPARISONS = {"train": (("matched", "angle"), ("angle", "fixed")),
               "alpha105_E": (("matched", "angle"), ("angle", "fixed"), ("nominal", "angle")),
               "astig_D": (("matched", "angle"), ("angle", "fixed"), ("matched", "swap")),
               "defocus_p_B": (("matched", "angle"), ("angle", "fixed"), ("matched", "swap")),
               "defocus_m_C": (("matched", "angle"), ("angle", "fixed"), ("matched", "swap"))}


def swap_partners(pop: str, rows: pd.DataFrame, all_rows: Mapping[str, pd.DataFrame]) -> list[dict[str, Any] | None]:
    """The A5 swap view of every frame: astig_D, the next specimen (cyclic in sorted family_id) at the same nominal
    angle; defocus, the opposite-sign view of the same logical frame.

    .. code-block:: python

        partners = swap_partners("astig_D", rows["astig_D"], rows)
    """
    if pop == "astig_D":
        fams = sorted(set(rows.family_id))
        nxt = {f: fams[(i + 1) % len(fams)] for i, f in enumerate(fams)}
        first: dict[tuple[str, float], dict[str, Any]] = {}
        for r in rows.to_dict("records"):
            first.setdefault((r["family_id"], float(r["nominal_alpha_mrad"])), r)
        return [first[(nxt[r["family_id"]], float(r["nominal_alpha_mrad"]))] for r in rows.to_dict("records")]
    if pop in SWAP_PARTNER:
        other = all_rows[SWAP_PARTNER[pop]]
        require(other.logical_id.tolist() == rows.logical_id.tolist(), "defocus swap rows are not aligned")
        return other.to_dict("records")
    return [None] * len(rows)


def _frame_metrics(pop: str, i: int, view: Mapping[str, Any], c: Mapping[str, np.ndarray],
                   z: Mapping[str, np.ndarray], mask: np.ndarray, zabs: float) -> tuple[dict[str, Any], list[dict]]:
    """Final-channel and response metrics of one frame for its population's comparisons."""
    row: dict[str, Any] = {"population": pop, "index": i, "logical_id": view["logical_id"],
                           "family_id": view["family_id"], "nominal_alpha_mrad": float(view["nominal_alpha_mrad"]),
                           "alpha_eff_mrad": float(view["semiangle_effective_mrad"])}
    resp = []
    for k, v in z.items():
        row[f"z_{k}_sha256"] = array_sha256(v)
        row[f"zabs_{k}"] = float(np.mean(np.abs(v) > zabs))
        row[f"z_{k}_finite"] = bool(np.isfinite(v).all())
    for a, b in COMPARISONS.get(pop, (("matched", "angle"), ("angle", "fixed"))):
        row[f"identical_{a}_{b}"] = bool(np.array_equal(z[a], z[b]))
        row[f"rel_{a}_{b}"] = rel_l2(z[a], z[b])
        resp.append({"population": pop, "index": i, "comparison": f"{a}_vs_{b}", "rel_all": rel_l2(c[a], c[b]),
                     "rel_mask": rel_l2(c[a][mask], c[b][mask]), "pearson": pearson(c[a], c[b])})
    return row, resp


def compute_features(cfg: Mapping[str, Any], tables: Tables, lib: Library, reader: ProbeReader,
                     keep: Callable[[str, str], bool] | None = None) -> Features:
    """X, M and channel 3 of the training frames (first, for s and a) and then of every development condition.

    s and a come from the 3,150 clean training maps before any development frame is read. ``keep(pop, kernel)``
    selects the Z arrays retained in memory (default: all); digests and metrics are always computed.

    .. code-block:: python

        feats = compute_features(cfg, tables, lib, reader)
    """
    import torch

    from dinoexplora_pilot.v2 import physical_transfer_data as data
    from dinoexplora_pilot.v2.features import model_inputs
    from dinoexplora_pilot.v2.patch import key_rng
    from dinoexplora_pilot.views import StackCache, realize_view

    zabs = float(cfg["stage03d"]["audit"]["z_abs_report"])
    keep = keep or (lambda pop, k: True)
    cache = StackCache(tables.cache_bytes)
    frames, resp_rows = [], []
    x: dict[str, Any] = {}
    z: dict[tuple[str, str], np.ndarray] = {}
    # 1. Training: the production clean-input path (batched preprocessing), then C for all three kernels.
    t0 = time.monotonic()
    train = tables.train
    x["train"] = model_inputs(train, cache, 64)
    maps: dict[str, list[np.ndarray]] = {"fixed": [], "angle": [], "matched": []}
    planes = []
    for view in train.to_dict("records"):
        plane, _ = cache.plane(view)
        planes.append(plane)
        k = population_kernels("train", view, None, lib, reader)
        for name, store_maps in maps.items():
            store_maps.append(response(plane, k[name]))
    s, a = scale_constants([*maps["fixed"], *maps["angle"]])
    log(f"audit: training responses and scale s = {s:.6g}, a = {a:.6g} ({time.monotonic() - t0:.0f} s)")
    store = {k: np.empty((len(train), *DETECTOR), np.float32) for k in maps}
    for i, view in enumerate(train.to_dict("records")):
        c = {k: maps[k][i] for k in maps}
        zz = {k: transform(c[k], s, a) for k in maps}
        for k in maps:
            store[k][i] = zz[k]
        row, resp = _frame_metrics("train", i, view, c, zz, _mask(float(view["semiangle_effective_mrad"])), zabs)
        row["m_sha256"] = array_sha256(planes[i])
        row["x_sha256"] = array_sha256(x["train"][i].numpy())
        frames.append(row)
        resp_rows += resp
    del maps, planes
    for k, v in store.items():
        if keep("train", k):
            z[("train", k)] = v
    del store
    # 2. Development conditions (only now): M = the clean plane or the original keyed count draw.
    for cond in CONDITIONS:
        t0 = time.monotonic()
        rows = tables.rows[cond]
        partners = swap_partners(cond, rows, tables.rows)
        names = ["fixed", "angle", "matched", *(["nominal"] if cond == "alpha105_E" else []),
                 *(["swap"] if cond in ("astig_D", *SWAP_PARTNER) else [])]
        store = {k: np.empty((len(rows), *DETECTOR), np.float32) for k in names}
        if cond == "clean":
            x[cond] = model_inputs(rows, cache, 64)
        xs = []
        for i, view in enumerate(rows.to_dict("records")):
            plane, probe_sum = cache.plane(view)
            if cond == "clean":
                meas = plane
            else:
                rng = key_rng("physical-transfer-evaluation", tables.count_seed, cond, view["logical_id"])
                xi, meas = realize_view(plane, probe_sum, tables.dose, rng)
                xs.append(xi)
            k = population_kernels(cond, view, partners[i], lib, reader)
            c = {n: response(meas, k[n]) for n in names}
            zz = {n: transform(c[n], s, a) for n in names}
            for n in names:
                store[n][i] = zz[n]
            row, resp = _frame_metrics(cond, i, view, c, zz, _mask(float(view["semiangle_effective_mrad"])), zabs)
            row["m_sha256"] = array_sha256(np.asarray(meas, np.float32))
            frames.append(row)
            resp_rows += resp
        if cond != "clean":
            x[cond] = torch.stack(xs)
            # A6: the production evaluation path reproduces the same inputs bitwise (same keyed draws).
            ref = data.evaluation_images(rows, cond, tables.dose, tables.count_seed, cache)
            same = bool(torch.equal(ref, x[cond]))
            for row in frames[-len(rows):]:
                row["a6_equal"] = same
        for i, row in enumerate(frames[-len(rows):]):
            row["x_sha256"] = array_sha256(x[cond][i].numpy())
        for n in names:
            if keep(cond, n):
                z[(cond, n)] = store[n]
        del store
        log(f"audit: {cond} channel 3 for {len(names)} kernels ({time.monotonic() - t0:.0f} s)")
    table = pd.DataFrame(frames)
    zcols = [c for c in table.columns if c.startswith("zabs_")]
    zsum = table.groupby("population")[zcols].mean().reset_index()
    ids = {"train": train.logical_id.tolist(), **{c: tables.rows[c].logical_id.tolist() for c in CONDITIONS}}
    return Features(s, a, x, z, table, pd.DataFrame(resp_rows), zsum, ids)


def kernel_audit(tables: Tables, lib: Library, reader: ProbeReader, tol: Mapping[str, float]
                 ) -> tuple[pd.DataFrame, dict[str, dict[str, Any]], dict[str, bool]]:
    """A1-tmpl (training stacks vs their template), A4 (aberration-free development stacks vs template) and A9
    (template r50 and centroid): per-stack rows, classes and the geometry integrity flags.

    .. code-block:: python

        rows, classes, geometry = kernel_audit(tables, lib, reader, tol)
    """
    out, classes, geometry = [], {}, {}
    for key in lib.keys:
        tpl = unit_kernel(lib.probes[key])
        tpl_row = lib.rows[key][0]
        rel, ident = [], []
        for r in lib.rows[key]:
            p = reader.probe(r)
            rel.append(rel_l2(unit_kernel(p), tpl))
            ident.append(bool(np.array_equal(p, lib.probes[key])))
            out.append({"item": "A1-tmpl", "key": key, "path": r["path"], "family_id": r["family_id"],
                        "rel_l2": rel[-1], "identical": ident[-1], "pearson": pearson(unit_kernel(p), tpl),
                        "probe_sum": float(r["probe_sum"])})
        classes[f"A1-tmpl/{key:g}"] = classify(rel, ident, tol["tau_round"], tol["tau_info"])
        expect = disk_radius_px(key, float(tpl_row["energy_kev"]), float(tpl_row["q_step_inv_A"]))
        r50, cen = half_radius(tpl), centroid_offset(tpl)
        geometry[f"A9_r50_{key:g}"] = bool(abs(r50 - expect) <= tol["r50_px"])
        geometry[f"A9_centroid_{key:g}"] = bool(cen <= tol["centroid_px"])
        out.append({"item": "A9", "key": key, "path": tpl_row["path"], "family_id": tpl_row["family_id"],
                    "r50_px": r50, "expected_px": expect, "centroid_px": cen})
    # A4: the aberration-free development stacks (nominal and alpha105_E) against the template at their key.
    rel, ident = [], []
    for cond in ("clean", "alpha105_E"):
        for r in tables.rows[cond].drop_duplicates("path").to_dict("records"):
            p = reader.probe(r)
            tpl = lib.template(float(r["semiangle_effective_mrad"]))
            rel.append(rel_l2(unit_kernel(p), unit_kernel(tpl)))
            ident.append(bool(np.array_equal(p, tpl)))
            out.append({"item": "A4", "key": lib.key(float(r["semiangle_effective_mrad"])), "path": r["path"],
                        "family_id": r["family_id"], "rel_l2": rel[-1], "identical": ident[-1],
                        "condition": cond})
    classes["A4"] = classify(rel, ident, tol["tau_round"], tol["tau_info"])
    return pd.DataFrame(out), classes, geometry


def final_classes(frames: pd.DataFrame, tol: Mapping[str, float]) -> dict[str, dict[str, Any]]:
    """A1-train, A2, A3/<condition>, A5a, A5b/<condition>, A7 from the per-frame final-channel metrics.

    .. code-block:: python

        classes = final_classes(feats.frames, tol)
    """
    def cls(sel: pd.DataFrame, a: str, b: str) -> dict[str, Any]:
        return classify(sel[f"rel_{a}_{b}"].to_numpy(np.float64), sel[f"identical_{a}_{b}"].to_numpy(bool),
                        tol["tau_round"], tol["tau_info"])

    t = frames[frames.population == "train"]
    out = {"A1-train": cls(t, "matched", "angle"),
           "A2": cls(t[t.nominal_alpha_mrad.isin([1.0, 4.0])], "angle", "fixed")}
    for c in CONDITIONS:
        out[f"A3/{c}"] = cls(frames[frames.population == c], "matched", "angle")
    out["A5a"] = cls(frames[frames.population == "astig_D"], "matched", "swap")
    for c in SWAP_PARTNER:
        out[f"A5b/{c}"] = cls(frames[frames.population == c], "matched", "swap")
    out["A7"] = cls(frames[frames.population == "alpha105_E"], "nominal", "angle")
    return out


def determinism(cfg: Mapping[str, Any], tables: Tables, lib: Library, reader: ProbeReader, feats: Features
                ) -> list[dict[str, Any]]:
    """A8: the 16 keyed frames recomputed from fresh reads and fresh count draws; every digest must be equal.

    .. code-block:: python

        rows = determinism(cfg, tables, lib, reader, feats)
    """
    from dinoexplora_pilot.counting import count_frame
    from dinoexplora_pilot.v2.patch import key_rng
    from dinoexplora_pilot.views import StackCache

    n = int(cfg["stage03d"]["audit"]["determinism_frames"])
    cands = [(p, i) for p in POPULATIONS for i in range(len(feats.ids[p]))]
    keys = [hashlib.sha256(f"stage3d-a8|{p}|{feats.ids[p][i]}".encode()).hexdigest() for p, i in cands]
    chosen = [cands[k] for k in sorted(range(len(cands)), key=lambda j: keys[j])[:n]]
    cache = StackCache(tables.cache_bytes)
    out = []
    for pop, i in chosen:
        rows = tables.train if pop == "train" else tables.rows[pop]
        view = rows.iloc[i].to_dict()
        plane, probe_sum = cache.plane(view)
        if pop in ("train", "clean"):
            meas = plane
        else:
            meas = count_frame(plane, probe_sum, tables.dose,
                               key_rng("physical-transfer-evaluation", tables.count_seed, pop, view["logical_id"]))
        partner = swap_partners(pop, rows, tables.rows)[i] if pop in ("astig_D", *SWAP_PARTNER) else None
        k = population_kernels(pop, view, partner, lib, reader)
        rec = feats.frames[(feats.frames.population == pop) & (feats.frames["index"] == i)].iloc[0]
        same = array_sha256(np.asarray(meas, np.float32)) == rec["m_sha256"]
        for name, p in k.items():
            same = same and array_sha256(transform(response(meas, p), feats.s, feats.a)) == rec[f"z_{name}_sha256"]
        out.append({"population": pop, "index": i, "logical_id": view["logical_id"], "equal": bool(same)})
    return out


def channel_check(feats: Features) -> bool:
    """A1-ch: channels 1-2 of every arm tensor equal X bitwise and channel 3 equals Z (checked in batches of 64).

    .. code-block:: python

        assert channel_check(feats)
    """
    import torch

    ok = True
    for (pop, k), zz in feats.z.items():
        xx = feats.x[pop]
        for b in range(0, len(xx), 64):
            t = with_channel3(xx[b:b + 64], zz[b:b + 64])
            ok = ok and torch.equal(t[:, :2], xx[b:b + 64, :2]) and torch.equal(t[:, 2], torch.from_numpy(zz[b:b + 64]))
    return bool(ok)


def run_audit(cfg: Mapping[str, Any], fz: Mapping[str, Any], pins: Mapping[str, Any], out: Path, roots: V3Roots,
              identity: str, plan: Mapping[str, Any], fixtures: Mapping[str, int]
              ) -> tuple[Features, dict[str, Any], list[Path], Tables, Library, ProbeReader]:
    """The label-free audit: tables, kernels, features, classes, A1-A10, samples, and the receipt (not yet sealed).

    .. code-block:: python

        feats, receipt, paths, tables, lib, reader = run_audit(cfg, fz, pins, out, roots, identity, plan, fx)
    """
    tol = {k: float(v) for k, v in cfg["stage03d"]["audit"].items()}
    folder = roots.guard(out / "audit")
    folder.mkdir(parents=True, exist_ok=True)
    tables = load_tables(cfg, pins)
    reader = ProbeReader()
    integrity = dict(tables.integrity)
    try:
        lib = build_library(tables, reader, tol["key_match_mrad"])
        for c in CONDITIONS:
            for alpha in set(tables.rows[c].semiangle_effective_mrad.astype(float)):
                lib.key(alpha)
        for alpha in set(tables.train.semiangle_effective_mrad.astype(float)):
            lib.key(alpha)
        integrity["library_keys"] = True
    except ValueError as error:
        integrity["library_keys"] = False
        raise ValueError(f"B0: {error}") from error
    kernels, classes, geometry = kernel_audit(tables, lib, reader, tol)
    integrity |= geometry
    integrity["A1-tmpl"] = all(classes[f"A1-tmpl/{k:g}"]["class"] in CLEAN_CLASSES for k in lib.keys)
    feats = compute_features(cfg, tables, lib, reader)
    classes |= final_classes(feats.frames, tol)
    a6 = feats.frames[feats.frames.population.isin([c for c in CONDITIONS if c != "clean"])]
    integrity["A6_count_parity"] = bool(a6.a6_equal.all())
    zfinite = [c for c in feats.frames.columns if c.endswith("_finite")]
    integrity["A8_finite"] = bool(feats.frames[zfinite].to_numpy(bool).all())
    det = determinism(cfg, tables, lib, reader, feats)
    integrity["A8_determinism"] = all(r["equal"] for r in det)
    integrity["A1-ch"] = channel_check(feats)
    integrity["fixtures"] = fixtures["passed"] == fixtures["total"]
    branch, reasons, matched = decide_branch(integrity, classes)
    spec = fz["matrix"]["branches"][branch]
    parts = branch_partitions(fz["matrix"], branch)
    identical = {(c, a, b): classes[f"A3/{c}"]["class"] == "identical" for c in CONDITIONS
                 for a, b in (("matched", "angle"),)}
    identical[("alpha105_E", "nominal", "angle")] = classes["A7"]["class"] == "identical"
    aliases = alias_table(parts, identical) if spec["action"] == "run" else []
    # Samples for the independent checker (V2): 64 keyed frames per population, every kernel of that population.
    n = int(cfg["stage03d"]["v2_sample"])
    paths: list[Path] = []
    sample_dir = roots.guard(folder / "samples")
    sample_dir.mkdir(parents=True, exist_ok=True)
    for pop in POPULATIONS:
        idx = sorted(keyed_order(pop, feats.ids[pop], "stage3d-v2-sample|")[:n])
        arrays = {k: feats.z[(pop, k)][idx] for (p, k) in feats.z if p == pop}
        path = roots.guard(sample_dir / f"{pop}.npz")
        np.savez(path, index=np.asarray(idx, np.int64), logical_id=np.asarray([feats.ids[pop][i] for i in idx]),
                 **arrays)
        paths.append(path)
    write_parquet(folder / "frames.parquet", feats.frames, roots)
    write_parquet(folder / "responses.parquet", feats.responses, roots)
    write_csv(folder / "kernels.csv", kernels, roots)
    write_csv(folder / "zabs.csv", feats.zabs, roots)
    write_csv(folder / "determinism.csv", pd.DataFrame(det), roots)
    write_json(folder / "inputs.json", {**tables.inputs, "integrity": tables.integrity}, roots)
    library = {f"{k:g}": {"path": v[0]["path"], "family_id": v[0]["family_id"], "uuid": v[0]["uuid"],
                          "file_sha256": v[0]["file_sha256"], "stacks": len(v),
                          "kernel_sha256": array_sha256(unit_kernel(lib.probes[k]))} for k, v in lib.rows.items()}
    write_json(folder / "library.json", library, roots)
    paths += [folder / n for n in ("frames.parquet", "responses.parquet", "kernels.csv", "zabs.csv",
                                   "determinism.csv", "inputs.json", "library.json")]
    receipt = {
        "protocol_id": PROTOCOL, "schema": "3D-receipt-1",
        "freeze_sha256sums": cfg["stage03d"]["freeze"]["sha256sums_sha256"], "plan_sha256": identity,
        "implementation": plan["code"], "inputs": {**tables.inputs, "library": library},
        "constants": {"s": feats.s, "a": feats.a, "dose": tables.dose, "count_seed": tables.count_seed,
                      "maps": 2 * len(tables.train)},
        "fixtures": dict(fixtures), "integrity": integrity, "classes": classes, "branch": branch,
        "reasons": reasons, "fits": list(spec["fits"]), "partitions": [p["id"] for p in parts],
        "aliases": aliases, "primary": spec["primary"], "contrasts": list(spec["contrasts"]),
        "matched_claim": matched, "fit_check": spec["fit_check"],
        "written": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")}
    bad = validate_receipt(receipt, fz["schema"])
    require(not bad, f"branch receipt does not match the frozen schema: {bad}")
    return feats, receipt, paths, tables, lib, reader


def recompute_features(cfg: Mapping[str, Any], pins: Mapping[str, Any], out: Path, receipt: Mapping[str, Any],
                       keep: Callable[[str, str], bool]) -> Features:
    """On a resume: the features rebuilt and every M, X and Z digest required equal to the sealed audit.

    .. code-block:: python

        feats = recompute_features(cfg, pins, out, receipt, keep)
    """
    tol = float(cfg["stage03d"]["audit"]["key_match_mrad"])
    tables = load_tables(cfg, pins)
    reader = ProbeReader()
    lib = build_library(tables, reader, tol)
    feats = compute_features(cfg, tables, lib, reader, keep)
    sealed = pd.read_parquet(out / "audit" / "frames.parquet")
    cols = [c for c in sealed.columns if c.endswith("_sha256")]
    require(feats.frames[cols].equals(sealed[cols]), "recomputed inputs differ from the sealed audit digests")
    require((feats.s, feats.a) == (receipt["constants"]["s"], receipt["constants"]["a"]), "scale constants differ")
    return feats


# ---------------------------------------------------------------------------------------------------------------------
# Parity after the receipt (freeze r1 Section 7)
# ---------------------------------------------------------------------------------------------------------------------


def training_data(job: s3a.Job) -> tuple[s3a.TrainData, dict[str, Any]]:
    """Stage 3A's training data and record without DINO tokens (IMG reads images only); same targets and constants.

    .. code-block:: python

        td, record = training_data(job)
    """
    import torch

    from dinoexplora_pilot.stage06 import target_tensors
    from dinoexplora_pilot.v3.fixtures03a import perfect_offsets
    from dinoexplora_pilot.v3.stage02 import split_frames

    run, st = job.run, job.st
    frames = run.frames["train"].reset_index(drop=True)
    ids = frames.frame_id.tolist()
    labels, targets = run.ctx.inputs.labels, run.ctx.inputs.targets
    edges = job.cfg["stage02"]["factors"]["nn_spacing_px"]
    radius = float(st["targets"]["support_px"])
    s_train = float(np.median(np.concatenate([labels[f].peaks["I_G"].to_numpy(np.float64) for f in ids])))
    y, m = target_tensors(run.ctx.inputs, frames, run.device)
    refs = [labels[f].peaks[["row", "col"]].to_numpy(np.float64) for f in ids]
    strength = [labels[f].peaks["I_G"].to_numpy(np.float64) for f in ids]
    angles = frames.nominal_alpha_mrad.to_numpy()
    picks = [int(np.flatnonzero(angles == a)[0]) for a in sorted(set(angles.tolist()))][:3]
    real_offsets = [{"frame": ids[i], "references": len(refs[i]), **perfect_offsets(refs[i], targets[ids[i]][1])}
                    for i in picks]
    meta = pd.DataFrame({"family": frames.family_id.to_numpy(), "angle": frames.nominal_alpha_mrad.to_numpy()})
    s, off, target, _, mismatch = s3a.dense_targets(
        ids, refs, strength, [targets[f][1] for f in ids], [targets[f][0] > 0 for f in ids], s_train, radius, edges,
        meta, "train")
    dev = run.device
    batch = ro.Batch(y, m, torch.from_numpy(s).to(dev), torch.from_numpy(off).to(dev), torch.from_numpy(target).to(dev))
    del s, off, target
    f = job.base.frames["clean"]
    r = job.base.references["clean"]
    dev_ids = f.logical_id.tolist()
    sl = split_frames(r.frame_index.to_numpy(), len(f))
    rc, ir = r[["row", "col"]].to_numpy(np.float64), r.I_ref.to_numpy(np.float64)
    dmeta = pd.DataFrame({"family": f.family_id.to_numpy(), "angle": f.nominal_alpha_mrad.to_numpy()})
    *_, dev_mismatch = s3a.dense_targets(
        dev_ids, [rc[x] for x in sl], [ir[x] for x in sl], [targets[i][1] for i in dev_ids],
        [targets[i][0] > 0 for i in dev_ids], s_train, radius, edges, dmeta, "development_clean")
    images = run.images["train"].to(dev)
    record = {"frames": len(ids), "order_sha256": fingerprint(ids), "s_train": s_train,
              "pos_weight": float(run.pos_weight), "S_pixels": int(batch.s.sum()),
              "B_pixels": int((batch.m.bool() & ~batch.s).sum()), "S_mismatch_train": mismatch,
              "S_mismatch_development": dev_mismatch, "references_train": int(sum(len(x) for x in refs)),
              "I_ref_floor": float(np.quantile(np.concatenate(strength), st["strength"][
                  "relative_error_floor_quantile"])),
              "perfect_offsets_real": real_offsets,
              "perfect_offsets_real_ok": len(real_offsets) == 3 and all(r["ok"] for r in real_offsets),
              "probe_seed": int(run.s6.probe_seed), "order_seed": int(run.s6.order_seed), "batch": int(run.s6.batch),
              "optimizer": dict(run.s6.optimizer)}
    return s3a.TrainData(ids, frames, {}, images, batch, float(run.pos_weight), s_train), record


def fit_loop(head: Any, inputs: Callable[[Any], tuple[Any, ...]], td: Any, order_seed: int, batch: int,
             updates: int, device: Any, optimizer: Mapping[str, Any],
             on_epoch: Callable[[int, Any], None] | None = None) -> tuple[list[dict[str, Any]], Any]:
    """IMG's FreshFit loop (stage03a/03c operations, no audit or telemetry) for ``updates`` updates from ``head``.

    Returns the per-update rows (``batch_sha256``, losses, ``state_sha256``) and the fit.

    .. code-block:: python

        rows, fit = fit_loop(ro.start("IMG", 17), inputs, td, 29, 64, 1250, device, optimizer)
    """
    import torch

    from dinoexplora_pilot.probe import probe_order, tensor_sha256

    fit = ro.MultiFit(head, "IMG", optimizer, device)
    position = {f: i for i, f in enumerate(td.ids)}
    rows: list[dict[str, Any]] = []
    epoch = 0
    while len(rows) < updates:
        order = probe_order(td.ids, order_seed, epoch)
        complete = True
        for begin in range(0, len(order), batch):
            if len(rows) == updates:
                complete = False
                break
            ids = order[begin:begin + batch]
            index = torch.tensor([position[f] for f in ids], device=fit.device)
            t0 = time.perf_counter()
            record = fit.step(inputs(index), td.batch.take(index), td.pos_weight)
            if fit.device.type == "cuda":
                torch.cuda.synchronize(fit.device)
            rows.append({"epoch": epoch, "update": len(rows), "batch_size": len(ids), "batch_sha256": fingerprint(ids),
                         **record, "seconds": time.perf_counter() - t0, "state_sha256": tensor_sha256(fit.head)})
        # Epoch callbacks only after a full epoch (a prefix replay never saves a state).
        if complete and on_epoch is not None:
            on_epoch(epoch, fit)
        epoch += 1
    return rows, fit


def arm_inputs(images: Any, z: Any | None) -> Callable[[Any], tuple[Any, ...]]:
    """The head's inputs of rows ``index``: X itself (IMG) or X with channel 3 replaced by Z.

    .. code-block:: python

        inputs = arm_inputs(td.images, z_dev)
    """
    if z is None:
        return lambda index: (images[index],)
    return lambda index: (with_channel3(images[index], z[index]),)


def parity_step(job: s3a.Job, feats: Features, pins: Mapping[str, Any], cfg: Mapping[str, Any]
                ) -> tuple[s3a.TrainData, dict[str, Any]]:
    """P1, R1, R4, R2 and R3 in that order; returns the training data and the parity record (``integrity_ok``,
    ``reuse_ok``, ``refit``). Integrity failures stop the run; reuse failures stop it unless the predeclared
    limitation applies.

    .. code-block:: python

        td, record = parity_step(job, feats, pins, cfg)
    """
    import torch

    from dinoexplora_pilot.probe import tensor_sha256
    from dinoexplora_pilot.v3 import stage01

    st = cfg["stage03d"]
    rows: list[dict[str, Any]] = []

    def add(test: str, kind: str, ok: bool, observed: Any) -> None:
        rows.append({"test": test, "kind": kind, "ok": bool(ok), "observed": str(observed)[:300]})

    job.source = stage01.verify_source(job.cfg)
    job.inputs = stage01.load_inputs(job.cfg, job.source, torch.device("cuda"), keep_train=True)
    job.run = job.inputs.run
    require(job.inputs.dose == job.base.dose == float(st["dose"]) and job.inputs.count_seed == int(st["count_seed"]),
            "production dose or count seed differs from the frozen value")
    # P1: the audit inputs are the production inputs, bitwise.
    add("P1 training X = run.images['train']", "integrity", torch.equal(feats.x["train"], job.run.images["train"]),
        len(feats.x["train"]))
    add("P1 training ids = run.frames['train']", "integrity",
        feats.ids["train"] == job.run.frames["train"].frame_id.tolist(), len(feats.ids["train"]))
    for c in CONDITIONS:
        cond = job.inputs.conditions[c]
        add(f"P1 {c} X = load_inputs", "integrity", torch.equal(feats.x[c], cond.images), len(cond.frames))
        add(f"P1 {c} frame order = 1A", "integrity",
            cond.frames.logical_id.tolist() == feats.ids[c] == job.base.frames[c].logical_id.tolist(), c)
    td, record = training_data(job)
    job.train = td
    job.cache["inputs"] = record
    # R1: order (3A and 3C inputs.json), the 3A record, start and e050 batch order of both IMG seeds.
    order3a, order3c = pins["inputs3a"]["order_sha256"], pins["inputs3c"]["order_sha256"]
    add("R1 order_sha256 = 3A and 3C inputs.json", "integrity", record["order_sha256"] == order3a == order3c,
        record["order_sha256"][:16])
    same = {k: record[k] == pins["inputs3a"][k] for k in SAME_AS_3A}
    add("R1 training record = 3A (SAME_AS_3A)", "integrity", all(same.values()),
        [k for k, ok in same.items() if not ok] or "all equal")
    epochs = int(st["epochs"])
    for seed in SEEDS:
        hs = st["head_seeds"][seed]
        fitrec = pins["img_fit"][seed]
        add(f"R1 IMG {seed} start = fit.json initial_state", "integrity",
            tensor_sha256(ro.start("IMG", int(hs["probe_seed"]))) == fitrec["initial_state"], seed)
        add(f"R1 IMG {seed} e050 batch order = fit.json", "integrity",
            batch_order_digest(td.ids, int(hs["order_seed"]), int(job.run.s6.batch), epochs)
            == fitrec["batch_order"]["50"], seed)
    # R4: reused files against their manifests, metric specification, one rescoring.
    spec = fingerprint(metrics.specification(cfg["stage01"]["metrics"]))
    add("R4 metric specification = 3A and 3C plans", "integrity", spec == pins["metric_spec"]["stage03a"]
        == pins["metric_spec"]["stage03c"], spec[:16])
    n_files, bad = 0, []
    for seed, r in pins["reuse"].items():
        snap = pins["snapshots"][r["snapshot"]]
        for c in CONDITIONS:
            prefix = f"partitions/{r['fit']}/e050/{c}/"
            rels = [f"candidates/{r['fit']}/e050/{c}.parquet", *sorted(k for k in snap["sums"] if k.startswith(prefix))]
            bad += [] if len(rels) > 6 else [f"{prefix} (partition files missing)"]
            for rel in rels:
                n_files += 1
                path = snap["path"] / rel
                if snap["sums"].get(rel) is None or sha256_file(path) != snap["sums"][rel]:
                    bad.append(rel)
    add("R4 reused IMG files = snapshot SHA256SUMS", "integrity", not bad, f"{n_files - len(bad)}/{n_files}")
    snap3a = pins["snapshots"]["stage03a"]
    task = s3c._full_task(job, "reuse", snap3a["path"], "IMG", 50, "clean", True,
                          {"IMG": s3a.cand_path(snap3a["path"], "IMG", 50, "clean")})
    reuse_rows = s3b.compare_reuse(s3b._full_worker(task), snap3a["path"], snap3a["sums"])
    add("R4 IMG/e050 clean rescored = sealed files (<= 1e-12)", "integrity", all(r["ok"] for r in reuse_rows),
        f"{sum(r['ok'] for r in reuse_rows)}/{len(reuse_rows)}")
    integrity_ok = all(r["ok"] for r in rows)
    reuse_ok = True
    if integrity_ok:
        # R2: the 25-update prefix replay of IMG h0 and h1 against the snapshot histories.
        for seed, r in pins["reuse"].items():
            hs = st["head_seeds"][seed]
            snap = pins["snapshots"][r["snapshot"]]
            hist = pd.read_csv(pinned(snap["path"], f"heads/{r['fit']}/history.csv", snap["sums"]))
            n = int(st["fit_check_updates"])
            got, _ = fit_loop(ro.start("IMG", int(hs["probe_seed"])), arm_inputs(td.images, None), td,
                              int(hs["order_seed"]), int(job.run.s6.batch), n, job.run.device, job.run.s6.optimizer)
            ok = [g["state_sha256"] for g in got] == hist.state_sha256.iloc[:n].tolist()
            add(f"R2 IMG {seed} 25-update prefix = history.csv", "reuse", ok, n)
            reuse_ok &= ok
        # R3: the saved e050 states predict the archived candidates bitwise on all six conditions.
        for seed, r in pins["reuse"].items():
            snap = pins["snapshots"][r["snapshot"]]
            head = ro.start("IMG", int(st["head_seeds"][seed]["probe_seed"]))
            head.load_state_dict(torch.load(pinned(snap["path"], f"heads/{r['fit']}/epoch_050.pt", snap["sums"]),
                                            map_location="cpu", weights_only=True))
            require(tensor_sha256(head) == pins["img_fit"][seed]["epoch_states"]["50"], f"IMG {seed} e050 state")
            head = head.to(job.run.device).eval().requires_grad_(False)
            for c in CONDITIONS:
                images = job.inputs.conditions[c].images
                alphas = job.base.frames[c].semiangle_effective_mrad.to_numpy(np.float64)
                center, offset, strength = s3a.predict_maps(job, head, "IMG", arm_inputs(images, None), len(images))
                table = s3c._decode(job, center, offset, strength, alphas)
                sealed = pd.read_parquet(pinned(snap["path"], f"candidates/{r['fit']}/e050/{c}.parquet",
                                                snap["sums"]))
                ok = s3c.same_candidates(table, sealed)
                add(f"R3 IMG {seed} e050 {c} candidates = snapshot", "reuse", ok, len(table))
                reuse_ok &= ok
            del head
            torch.cuda.empty_cache()
    gpu_ok = torch.cuda.get_device_name() == st["gpu_name"]
    limitation = bool(st["img_reuse_limitation"]["allow_refit"])
    refit = integrity_ok and not reuse_ok and gpu_ok and limitation
    record |= {"parity": rows, "integrity_ok": integrity_ok, "reuse_ok": reuse_ok, "gpu_ok": gpu_ok,
               "refit": refit, "reuse_rescoring": reuse_rows}
    return td, record


# ---------------------------------------------------------------------------------------------------------------------
# Fits, fit check, predictions
# ---------------------------------------------------------------------------------------------------------------------


def fit_arm(job: s3a.Job, name: str, probe_seed: int, order_seed: int, inputs: Callable[[Any], tuple[Any, ...]],
            epochs: int) -> tuple[list[Path], dict[str, Any]]:
    """One 50-epoch fit from IMG's start of the seed (e050 state saved; every epoch digest recorded).

    .. code-block:: python

        paths, record = fit_arm(job, "IMG-Angle_h0", 17, 29, inputs, 50)
    """
    import torch

    from dinoexplora_pilot.probe import tensor_sha256

    run, td = job.run, job.train
    folder = job.roots.guard(job.out / "heads" / name)
    folder.mkdir(parents=True, exist_ok=True)
    canonical = ro.start("IMG", probe_seed)
    per_epoch = -(-len(td.ids) // int(run.s6.batch))
    states: dict[str, str] = {}

    def on_epoch(epoch: int, fit: Any) -> None:
        states[str(epoch + 1)] = tensor_sha256(fit.head)
        if epoch + 1 == epochs:
            torch.save({k: v.detach().cpu().clone() for k, v in fit.head.state_dict().items()},
                       job.roots.guard(s3a.state_path(job.out, name, epochs)))

    started = time.monotonic()
    rows, _ = fit_loop(canonical, inputs, td, order_seed, int(run.s6.batch), epochs * per_epoch, run.device,
                         run.s6.optimizer, on_epoch)
    history = pd.DataFrame(rows)
    write_csv(folder / "history.csv", history, job.roots)
    states_list = history.state_sha256.tolist()
    record = {"fit": name, "probe_seed": probe_seed, "order_seed": order_seed,
              "parameters": ro.parameter_count(canonical), "initial_state": tensor_sha256(canonical),
              "updates": len(rows), "epoch_states": states,
              "batch_order": {str(epochs): fingerprint(history.batch_sha256.tolist())},
              "seconds": time.monotonic() - started,
              "finite": bool(np.isfinite(history.select_dtypes("number").to_numpy(np.float64)).all()),
              "state_changes_every_update": bool(states_list and states_list[0] != tensor_sha256(canonical)
                                                 and all(a != b for a, b in pairwise(states_list)))}
    write_json(folder / "fit.json", record, job.roots)
    return [s3a.state_path(job.out, name, epochs), folder / "history.csv", folder / "fit.json"], record


def load_fit(job: s3a.Job, name: str, probe_seed: int, epochs: int) -> Any:
    """A fitted head rebuilt from IMG's start and its saved e050 state (digest = fit record).

    .. code-block:: python

        head = load_fit(job, "IMG-Angle_h0", 17, 50)
    """
    import torch

    from dinoexplora_pilot.probe import tensor_sha256

    head = ro.start("IMG", probe_seed)
    head.load_state_dict(torch.load(s3a.state_path(job.out, name, epochs), map_location="cpu", weights_only=True))
    require(tensor_sha256(head) == job.cache["fits"][name]["epoch_states"][str(epochs)],
            f"{name}: saved state differs from its fit record")
    return head.to(job.run.device).eval().requires_grad_(False)


def torch_response(meas: Any, kernel_fft_conj: Any, exponent: float = 0.15) -> Any:
    """The hybrid correlation on the GPU in float64 (latency measurement only; never a model input).

    .. code-block:: python

        c = torch_response(m_dev, conj_fft_of_shifted_kernel)
    """
    import torch

    c = torch.fft.fft2(meas.to(torch.float64)) * kernel_fft_conj
    tiny = torch.finfo(torch.float64).tiny
    return torch.fft.ifft2(c / torch.clamp(c.abs(), min=tiny) ** exponent).real


def latency(job: s3a.Job, feats: Features, head: Any, kernel: Callable[[float], np.ndarray], cfg: Mapping[str, Any]
            ) -> pd.DataFrame:
    """Per-frame seconds of each step on the job's node (descriptive): preprocess, numpy correlation, torch GPU
    correlation, T, the checked arm's forward and decode; batch 1 and 64; 3 warm-ups; median and p95 over the 525
    clean frames. ``kernel(alpha)`` is the checked arm's template (angle, or the fixed 2.00 mrad template in B4).

    .. code-block:: python

        table = latency(job, feats, head, lib.template, cfg)
    """
    import torch

    from dinoexplora_pilot.probe import head_scope
    from dinoexplora_pilot.views import StackCache, preprocess

    dev = job.run.device
    s_train = job.train.s_train
    rows = job.inputs.conditions["clean"].frames
    alphas = rows.semiangle_effective_mrad.to_numpy(np.float64)
    cache = StackCache(int(2e9))
    planes = [cache.plane(v)[0] for v in rows.to_dict("records")]
    templates = [kernel(float(a)) for a in alphas]
    warm = int(cfg["stage03d"]["latency"]["warmup"])
    out = []

    def clock() -> float:
        # Every interval closes on a synchronized device, so GPU steps are timed to completion.
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        return time.perf_counter()

    for size in [int(b) for b in cfg["stage03d"]["latency"]["batches"]]:
        steps: dict[str, list[float]] = {k: [] for k in ("preprocess", "correlation_numpy", "correlation_torch_gpu",
                                                          "transform", "forward", "decode")}
        for begin in range(0, len(planes), size):
            m = np.stack(planes[begin:begin + size])
            n = len(m)
            t: dict[str, float] = {}
            t0 = clock()
            x = preprocess(torch.from_numpy(m))
            t["preprocess"] = clock() - t0
            t0 = clock()
            cs = [response(m[i], templates[begin + i]) for i in range(n)]
            t["correlation_numpy"] = clock() - t0
            kf = torch.stack([torch.conj(torch.fft.fft2(torch.fft.ifftshift(
                torch.from_numpy(unit_kernel(templates[begin + i])).to(dev)))) for i in range(n)])
            md = torch.from_numpy(m).to(dev)
            t0 = clock()
            torch_response(md, kf)
            t["correlation_torch_gpu"] = clock() - t0
            t0 = clock()
            zs = np.stack([transform(c, feats.s, feats.a) for c in cs])
            t["transform"] = clock() - t0
            arm = with_channel3(x, zs).to(dev)
            t0 = clock()
            with torch.no_grad(), head_scope(dev.type):
                o = head(arm)
            t["forward"] = clock() - t0
            center = o.center.sigmoid()[:, 0].cpu().numpy()
            offset = o.offset.cpu().numpy()
            strength = o.strength[:, 0].cpu().numpy()
            t0 = clock()
            for i in range(n):
                s3a._decode_worker((center[i], float(alphas[begin + i]), offset[i], strength[i], s_train))
            t["decode"] = clock() - t0
            if begin // size >= warm:
                for k, v in t.items():
                    steps[k].append(v / n)
        for k, v in steps.items():
            out.append({"batch": size, "step": k, "batches": len(v), "median_s_per_frame": float(np.median(v)),
                        "p95_s_per_frame": float(np.percentile(v, 95))})
    return pd.DataFrame(out)


def figure_frames(job: s3a.Job) -> dict[str, Any]:
    """The four predetermined nominal_counted frames (freeze r1 Section 10): per angle the smallest
    sha256("stage3d-figure-r1|" + logical_id), and the 4 mrad frame with the most A7 references (ties by the hash).

    .. code-block:: python

        sel = figure_frames(job)
    """
    f = job.base.frames["nominal_counted"]
    refs = np.bincount(job.base.references["nominal_counted"].frame_index.to_numpy(), minlength=len(f))
    h = [hashlib.sha256(f"stage3d-figure-r1|{i}".encode()).hexdigest() for i in f.logical_id]
    angle = f.nominal_alpha_mrad.to_numpy()
    out = {}
    for a in (1, 2, 4):
        idx = [i for i in range(len(f)) if angle[i] == a]
        out[f"{a}mrad"] = min(idx, key=lambda i: h[i])
    idx4 = [i for i in range(len(f)) if angle[i] == 4]
    out["crowded_4mrad"] = min(idx4, key=lambda i: (-refs[i], h[i]))
    return {k: {"index": int(v), "logical_id": f.logical_id.iloc[v], "references": int(refs[v])} for k, v in out.items()}


def predict_step(job: s3a.Job, feats: Features, receipt: Mapping[str, Any], fz: Mapping[str, Any],
                 lib: Library | None, img_refit: bool) -> tuple[list[Path], dict[str, Any]]:
    """Candidates of every non-aliased partition that is not reused IMG (e050), latency, figure inputs.

    .. code-block:: python

        paths, record = predict_step(job, feats, receipt, fz, lib, False)
    """
    import torch

    st = job.cfg["stage03d"]
    epochs = int(st["epochs"])
    aliased = {a["partition"] for a in receipt["aliases"]}
    parts = [p for p in branch_partitions(fz["matrix"], receipt["branch"]) if p["id"] not in aliased
             and (p["arm"] != "IMG" or img_refit)]
    heads = {}
    for w in sorted({p["weights"] for p in parts}):
        seed = w.rsplit("_", 1)[1]
        heads[w] = load_fit(job, w, int(st["head_seeds"][seed]["probe_seed"]), epochs)
    paths, rows = [], []
    for cond in CONDITIONS:
        images = job.inputs.conditions[cond].images
        alphas = job.base.frames[cond].semiangle_effective_mrad.to_numpy(np.float64)
        for p in [q for q in parts if q["condition"] == cond]:
            z = None if p["kernel"] is None else feats.z[(cond, p["kernel"])]
            center, offset, strength = s3a.predict_maps(job, heads[p["weights"]], "IMG", arm_inputs(images, z),
                                                        len(images))
            table = s3c._decode(job, center, offset, strength, alphas)
            path = job.roots.guard(s3a.cand_path(job.out, name_of(p), 50, cond))
            path.parent.mkdir(parents=True, exist_ok=True)
            write_parquet(path, table, job.roots)
            paths.append(path)
            rows.append(s3c._map_row(name_of(p), 50, cond, p["kernel"] or "X3", table, center, offset, strength,
                                     job.ms.threshold, alphas))
        torch.cuda.empty_cache()
        log(f"predictions: {cond} done")
    check = receipt["fit_check"]
    require(lib is not None, "latency needs the template library")
    fixed = lib.probes[lib.key(2.0)]
    lat = latency(job, feats, heads[check], (lambda a: fixed) if receipt["branch"] == "B4" else lib.template, job.cfg)
    write_csv(job.out / "latency.csv", lat, job.roots)
    paths.append(job.out / "latency.csv")
    sel = figure_frames(job)
    idx = [v["index"] for v in sel.values()]
    arrays = {f"z_{k}": feats.z[("nominal_counted", k)][idx] for k in ("fixed", "angle")
              if ("nominal_counted", k) in feats.z}
    np.savez(job.roots.guard(job.out / "figure_inputs.npz"), index=np.asarray(idx),
             x=feats.x["nominal_counted"][idx].numpy(), **arrays)
    write_json(job.out / "figure_frames.json", sel, job.roots)
    paths += [job.out / "figure_inputs.npz", job.out / "figure_frames.json"]
    return paths, {"maps": rows, "partitions": [p["id"] for p in parts]}


# ---------------------------------------------------------------------------------------------------------------------
# Scoring and the operating analysis
# ---------------------------------------------------------------------------------------------------------------------


def scoring_step(job: s3a.Job, receipt: Mapping[str, Any], fz: Mapping[str, Any], img_refit: bool) -> int:
    """Every scored partition with the unchanged Stage 3A full scorer (one sealed receipt each, resumable).

    .. code-block:: python

        n = scoring_step(job, receipt, fz, False)
    """
    aliased = {a["partition"] for a in receipt["aliases"]}
    tasks = []
    for p in branch_partitions(fz["matrix"], receipt["branch"]):
        if p["id"] in aliased or (p["arm"] == "IMG" and not img_refit):
            continue
        name = name_of(p)
        if step_done(job.out, s3a.full_key(name, 50, p["condition"]), job.identity):
            continue
        tasks.append(s3c._full_task(job, "3D", job.out, name, 50, p["condition"], True,
                                    {name: s3a.cand_path(job.out, name, 50, p["condition"])}))
    log(f"scoring: {len(tasks)} partitions")
    started = time.monotonic()
    results = job.pool.imap_unordered(s3b._full_worker, tasks) if job.pool else map(s3b._full_worker, tasks)
    for k, r in enumerate(results, 1):
        s3a.save_full(job, r)
        log(f"scoring: {r['key']} ({k}/{len(tasks)}, {(time.monotonic() - started) / 60:.1f} min)")
    return len(tasks)


def partition_files(job: s3a.Job, p: Mapping[str, Any], pins: Mapping[str, Any], img_refit: bool
                    ) -> dict[str, dict[str, str]]:
    """The five files replay r3 consumes, with the manifest digest each must still have (snapshot or step receipt).

    .. code-block:: python

        files = partition_files(job, p, pins, False)
    """
    cond = p["condition"]
    if p["arm"] == "IMG" and not img_refit:
        r = pins["reuse"][p["seed"]]
        snap = pins["snapshots"][r["snapshot"]]
        rels = {"candidates": f"candidates/{r['fit']}/e050/{cond}.parquet"}
        rels |= {k: f"partitions/{r['fit']}/e050/{cond}/{n}" for k, n in (
            ("events", "events.parquet"), ("matches", "matches.parquet"), ("metrics", "metrics.json"),
            ("draws", "draws.npz"))}
        return {k: {"path": str(snap["path"] / v), "manifest_sha256": snap["sums"][v]} for k, v in rels.items()}
    name = name_of(p)
    done = step_done(job.out, s3a.full_key(name, 50, cond), job.identity)
    pred = step_done(job.out, "predict", job.identity)
    require(done is not None and pred is not None, f"{p['id']}: scoring or prediction receipt missing")
    rels = {"candidates": s3a.cand_path(job.out, name, 50, cond).relative_to(job.out).as_posix()}
    rels |= {k: f"partitions/{name}/e050/{cond}/{n}" for k, n in (
        ("events", "events.parquet"), ("matches", "matches.parquet"), ("metrics", "metrics.json"),
        ("draws", "draws.npz"))}
    files = {**done["files"], **pred["files"]}
    return {k: {"path": str(job.out / v), "manifest_sha256": files[v]} for k, v in rels.items()}


def _coverage_worker(task: Mapping[str, Any]) -> dict[str, Any]:
    """Worker: per reference the smallest rank of a candidate within the radius, and each frame's list length."""
    cand = pd.read_parquet(task["candidates"], columns=["frame_index", "rank", "row", "col"])
    cand = cand.sort_values(["frame_index", "rank"], kind="stable")
    refs = pd.read_parquet(task["references"], columns=["frame_index", "row", "col"])
    n = int(task["frames"])
    fr = cand.frame_index.to_numpy(np.int64)
    lengths = np.bincount(fr, minlength=n).astype(np.int64)
    starts = np.r_[0, np.cumsum(lengths)]
    rf = refs.frame_index.to_numpy(np.int64)
    rstart = np.r_[0, np.cumsum(np.bincount(rf, minlength=n))]
    rc = cand[["row", "col"]].to_numpy(np.float32).astype(np.float64)
    ref_rc = refs[["row", "col"]].to_numpy(np.float64)
    near = np.full(len(refs), -1, np.int64)
    for f in range(n):
        near[rstart[f]:rstart[f + 1]] = near_ranks(rc[starts[f]:starts[f + 1]], ref_rc[rstart[f]:rstart[f + 1]],
                                                   float(task["radius"]))
    folder = Path(task["folder"])
    folder.mkdir(parents=True, exist_ok=True)
    np.savez(task["roots"].guard(folder / "coverage.npz"), near_rank=near, lengths=lengths)
    return {"id": task["id"], "path": str(folder / "coverage.npz")}


def operating_step(job: s3a.Job, receipt: Mapping[str, Any], fz: Mapping[str, Any], pins: Mapping[str, Any],
                   s: rp3.Settings, img_refit: bool) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Replay r3's analysis and the coverage ranks of every non-aliased partition (resumable per partition).

    .. code-block:: python

        parity, summaries = operating_step(job, receipt, fz, pins, s, False)
    """
    aliased = {a["partition"] for a in receipt["aliases"]}
    snap = pins["snapshots"]["stage01a"]
    mm = job.base.multiplicity
    tasks, cov, reused = [], [], []
    for p in branch_partitions(fz["matrix"], receipt["branch"]):
        if p["id"] in aliased:
            continue
        cond = p["condition"]
        folder = job.out / "operating" / name_of(p) / cond
        files = partition_files(job, p, pins, img_refit)
        metric = read_json(files["metrics"]["path"])
        frames = pinned(snap["path"], f"evidence/original/{cond}/frames.parquet", snap["sums"])
        refs = pinned(snap["path"], f"evidence/references/{cond}.parquet", snap["sums"])
        if rp3._reusable(folder, job.identity):
            reused.append(read_json(folder / "receipt.json")["summary"])
        else:
            tasks.append({"id": p["id"], "unit": unit_of(p), "condition": cond, "files": files,
                          "expected": {"frames": int(metric["frames"]), "events": int(metric["candidates"]),
                                       "references": int(metric["references"]),
                                       "primary_at_0.5": int(metric["predictions"])},
                          "frames": str(frames), "references": str(refs), "multiplicity": mm, "settings": s,
                          "roots": job.roots, "folder": str(folder), "identity": job.identity})
        if not step_done(job.out, f"coverage__{name_of(p)}__{cond}", job.identity):
            cov.append({"id": p["id"], "candidates": files["candidates"]["path"], "references": str(refs),
                        "frames": int(metric["frames"]), "radius": s.radius_px, "folder": str(job.out / "coverage" /
                                                                                              name_of(p) / cond),
                        "roots": job.roots, "key": f"coverage__{name_of(p)}__{cond}"})
    log(f"operating analysis: {len(tasks)} partitions ({len(reused)} reused), {len(cov)} coverage tasks")
    summaries = list(reused)
    it = job.pool.imap_unordered(rp3.analyze_partition, tasks) if job.pool else map(rp3.analyze_partition, tasks)
    summaries += list(it)
    it = job.pool.imap_unordered(_coverage_worker, cov) if job.pool else map(_coverage_worker, cov)
    keys = {t["id"]: t["key"] for t in cov}
    for r in it:
        seal_step(job.out, keys[r["id"]], job.identity, [Path(r["path"])], job.roots)
    parity = pd.DataFrame([{"id": r["id"], "unit": r["unit"], "condition": r["condition"],
                            "status": r["parity_status"], "first_failure": r["first_failure"],
                            "events": r.get("events"), "references": r.get("references"),
                            "competing_exceptions": r.get("competing_exceptions"),
                            "greedy_gt_op_frames": r.get("invariant_greedy_le_op_violations"),
                            "identity_gap": r.get("identity_gap"), "caps_ok": (r.get("caps") or {}).get("ok")}
                           for r in summaries])
    return parity, summaries


def known_answers(job: s3a.Job, pins: Mapping[str, Any]) -> pd.DataFrame:
    """KA: the IMG h0/h1 operating rows (rules and registered draws) equal replay r3's sealed arrays bitwise for
    every shared key (4 physical conditions).

    .. code-block:: python

        ka = known_answers(job, pins)
    """
    snap = pins["snapshots"]["replay_r3"]
    rows = []
    for seed in pins["reuse"]:
        for cond in PHYSICAL:
            mine = job.out / "operating" / f"IMG_{seed}" / cond
            for name in ("rules.npz", "parity_draws.npz"):
                rel = f"partitions/A_IMG_{seed}_{cond}/{name}"
                with np.load(mine / name) as a, np.load(pinned(snap["path"], rel, snap["sums"])) as b:
                    shared = sorted(set(a.files) & set(b.files))
                    bad = [k for k in shared if not np.array_equal(a[k], b[k], equal_nan=True)]
                    rows.append({"unit": f"IMG:{seed}", "condition": cond, "file": name, "shared_keys": len(shared),
                                 "only_3d": len(set(a.files) - set(b.files)), "different": len(bad),
                                 "first_different": bad[0] if bad else "", "ok": bool(shared) and not bad})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# Summary: evidence, contrasts, coverage, transitions, conclusions
# ---------------------------------------------------------------------------------------------------------------------


def load_evidence(out: Path, parts: Sequence[Mapping[str, Any]], aliases: Sequence[Mapping[str, Any]],
                  weights: Mapping[str, float]) -> rp3.Evidence:
    """Replay-r3 evidence of every branch partition keyed (``<arm>:<seed>``, condition); an alias reads its target.

    .. code-block:: python

        ev = load_evidence(out, parts, receipt["aliases"], weights)
    """
    target = {a["partition"]: a["alias_of"] for a in aliases}
    by_id = {p["id"]: p for p in parts}
    draws, parity = {}, {}
    for p in parts:
        src = by_id[target.get(p["id"], p["id"])]
        folder = out / "operating" / name_of(src) / src["condition"]
        with np.load(folder / "rules.npz") as z:
            draws[(unit_of(p), p["condition"])] = {k: z[k] for k in z.files}
        with np.load(folder / "parity_draws.npz") as z:
            parity[(unit_of(p), p["condition"])] = {k: z[k] for k in z.files}
    return rp3.Evidence(draws, parity, weights)


def arm_units(arm: str) -> list[str]:
    """The two seed units of an arm.

    .. code-block:: python

        arm_units("IMG")   # ['IMG:h0', 'IMG:h1']
    """
    return [f"{arm}:{s}" for s in SEEDS]


def _value(ev: rp3.Evidence, unit: str, cond: str, key: str) -> np.ndarray:
    source = "parity" if "|" not in key else "draws"
    return ev.value(unit, cond, key, source)


def contrast(ev: rp3.Evidence, left: str, right: str, key: str, cond: str = COMPOSITE) -> dict[str, Any]:
    """One seed-paired contrast row (left arm - right arm) for a key in a condition or the composite.

    .. code-block:: python

        contrast(ev, "IMG-Angle", "IMG", OVERALL_IRAP)
    """
    d, seeds = seed_pair([_value(ev, u, cond, key) for u in arm_units(left)],
                         [_value(ev, u, cond, key) for u in arm_units(right)])
    row = contrast_row(d, seeds, N_DRAWS, None)
    row["seeds"] = seeds
    row["undefined_draws"] = int(N_DRAWS - row["defined_draws"])
    return row


def rate_ok(rm: pd.DataFrame, cid: str, rule: str) -> bool:
    """The contrast's point row is rate-matched in every paired cell and no cell is exhausted at ``rule``.

    .. code-block:: python

        rate_ok(rm, "C1", "B50")
    """
    sel = rm[(rm.contrast == cid) & (rm.rule == rule) & (rm.cell == "contrast")]
    require(len(sel) == 1, f"rate-match row missing for {cid} {rule}")
    r = sel.iloc[0]
    return bool(r.point_matched and not r.left_exhausted)


def coverage_rows(out: Path, base: Any, parts: Sequence[Mapping[str, Any]], aliases: Sequence[Mapping[str, Any]],
                  contrasts: Mapping[str, Mapping[str, Any]], ks: Sequence[int], weights: Mapping[str, float]
                  ) -> tuple[pd.DataFrame, dict[tuple[str, str, str], np.ndarray]]:
    """Weakest-quarter (and all-reference) equal-count coverage at K and at the paired per-frame minimum, per contrast
    seed pair and condition, then condition-weighted and seed-paired; with truncation counts.

    .. code-block:: python

        table, draws = coverage_rows(out, base, parts, aliases, contrasts, [100, 800], weights)
    """
    target = {a["partition"]: a["alias_of"] for a in aliases}
    by_id = {p["id"]: p for p in parts}
    folder_of = {}
    for p in parts:
        src = by_id[target.get(p["id"], p["id"])]
        folder_of[(p["arm"], p["seed"], p["condition"])] = (out / "coverage" / name_of(src) / src["condition"],
                                                            out / "operating" / name_of(src) / src["condition"])
    mm = base.multiplicity
    rows, draws = [], {}
    for cid, c in contrasts.items():
        conds = c.get("conditions", list(CONDITIONS))
        for k in [*ks, None]:
            label = "min" if k is None else f"K{k}"
            for cond in conds:
                ref = base.references[cond]
                fam = base.frames[cond].family_index.to_numpy(np.int64)[ref.frame_index.to_numpy(np.int64)]
                for i, seed in enumerate(SEEDS):
                    lc, lo = folder_of[(c["left"], seed, cond)]
                    rc_, _ = folder_of[(c["right"], seed, cond)]
                    with np.load(lc / "coverage.npz") as a, np.load(rc_ / "coverage.npz") as b:
                        lim = pair_limits(a["lengths"], b["lengths"], k)
                        frame = ref.frame_index.to_numpy(np.int64)
                        ca, cb = covered(a["near_rank"], frame, lim), covered(b["near_rank"], frame, lim)
                        cut = {"left": int(np.sum(a["lengths"] - lim)), "right": int(np.sum(b["lengths"] - lim)),
                               "frames_truncated": int(np.sum((a["lengths"] > lim) | (b["lengths"] > lim)))}
                    weak = pd.read_parquet(lo / "reference_outcomes.parquet", columns=["weak"]).weak.to_numpy(bool)
                    for stratum, member in (("weak", weak), ("all", np.ones(len(weak), bool))):
                        d = pooled_share(ca, member, fam, mm) - pooled_share(cb, member, fam, mm)
                        draws[(cid, label, stratum, cond, seed)] = d
                        rows.append({"contrast": cid, "K": label, "stratum": stratum, "condition": cond, "seed": seed,
                                     "left_share": float(pooled_share(ca, member, fam, mm)[0]),
                                     "right_share": float(pooled_share(cb, member, fam, mm)[0]),
                                     "difference": float(d[0]), **cut})
            for stratum in ("weak", "all"):
                for cond in [*conds, *([COMPOSITE] if "conditions" not in c else [])]:
                    if cond == COMPOSITE:
                        # Condition-weighted inside every row, per seed (kept for the seed points).
                        seeds_d = [sum(w * draws[(cid, label, stratum, cc, s)] for cc, w in weights.items())
                                   for s in SEEDS]
                        for s, v in zip(SEEDS, seeds_d, strict=True):
                            draws[(cid, label, stratum, cond, s)] = v
                    else:
                        seeds_d = [draws[(cid, label, stratum, cond, s)] for s in SEEDS]
                    d = np.mean(seeds_d, axis=0)
                    r = contrast_row(d, [float(x[0]) for x in seeds_d], N_DRAWS, None)
                    draws[(cid, label, stratum, cond, "pair")] = d
                    rows.append({"contrast": cid, "K": label, "stratum": stratum, "condition": cond, "seed": "pair",
                                 **{k2: r[k2] for k2 in ("estimate", "low_95", "high_95", "defined_draws",
                                                         "families_positive")},
                                 "seed0": r["seed0"], "seed1": r["seed1"]})
    return pd.DataFrame(rows), draws


def transition_rows(out: Path, base: Any, parts: Sequence[Mapping[str, Any]], aliases: Sequence[Mapping[str, Any]],
                    contrasts: Mapping[str, Mapping[str, Any]], rule: str) -> pd.DataFrame:
    """Recovered (left only), lost (right only), both and neither at ``rule`` (point row), by angle and overlap bin.

    .. code-block:: python

        table = transition_rows(out, base, parts, aliases, contrasts, "B50")
    """
    target = {a["partition"]: a["alias_of"] for a in aliases}
    by_id = {p["id"]: p for p in parts}
    folder = {(p["arm"], p["seed"], p["condition"]): out / "operating" / name_of(by_id[target.get(p["id"], p["id"])])
              / p["condition"] for p in parts}
    bins = ("[0,1)", "[1,1.5)", "[1.5,2)", "[2,inf)")
    rows = []
    for cond in CONDITIONS:
        f, ref = base.frames[cond], base.references[cond]
        radius = np.array([disk_radius_px(a, e, q) for a, e, q in zip(f.semiangle_effective_mrad, f.energy_kev,
                                                                       f.q_step_inv_A, strict=True)])
        _, b = overlap_bins(ref[["row", "col"]].to_numpy(np.float64), ref.frame_index.to_numpy(np.int64), radius)
        for cid, c in contrasts.items():
            if cond not in c.get("conditions", CONDITIONS):
                continue
            for seed in SEEDS:
                fa, fb = folder[(c["left"], seed, cond)], folder[(c["right"], seed, cond)]
                a = pd.read_parquet(fa / "reference_outcomes.parquet", columns=["s_found", "weak", "angle"])
                sb = pd.read_parquet(fb / "reference_outcomes.parquet", columns=["s_found"]).s_found.to_numpy()
                with np.load(fa / "rules.npz") as za, np.load(fb / "rules.npz") as zb:
                    ta, tb = float(za[f"{rule}|all|threshold"][0]), float(zb[f"{rule}|all|threshold"][0])
                sa = a.s_found.to_numpy(np.float64)
                hit_a = ~np.isnan(sa) & (sa >= ta)
                hit_b = ~np.isnan(sb) & (sb.astype(np.float64) >= tb)
                for stratum, member in (("all", np.ones(len(a), bool)), ("weak", a.weak.to_numpy(bool))):
                    for ang in (1, 2, 4):
                        for j, name in enumerate(bins):
                            sel = member & (a.angle.to_numpy() == ang) & (b == j)
                            rows.append({"contrast": cid, "seed": seed, "condition": cond, "rule": rule,
                                         "stratum": stratum, "angle": ang, "overlap": name,
                                         "references": int(sel.sum()), "recovered": int((sel & hit_a & ~hit_b).sum()),
                                         "lost": int((sel & ~hit_a & hit_b).sum()),
                                         "both": int((sel & hit_a & hit_b).sum()),
                                         "neither": int((sel & ~hit_a & ~hit_b).sum())})
    return pd.DataFrame(rows)


def localization_rows(out: Path, parts: Sequence[Mapping[str, Any]], aliases: Sequence[Mapping[str, Any]],
                      contrasts: Mapping[str, Mapping[str, Any]], mm: np.ndarray, rules: Sequence[str],
                      weights: Mapping[str, float], pool: Any) -> pd.DataFrame:
    """Common-TP localization (replay r3 matched coverage) per contrast, rule and condition, seed-paired.

    .. code-block:: python

        table = localization_rows(out, parts, aliases, contrasts, mm, s.rules(), weights, pool)
    """
    target = {a["partition"]: a["alias_of"] for a in aliases}
    by_id = {p["id"]: p for p in parts}
    folder = {(p["arm"], p["seed"], p["condition"]): out / "operating" / name_of(by_id[target.get(p["id"], p["id"])])
              / p["condition"] for p in parts}
    tasks = []
    for cid, c in contrasts.items():
        for i, seed in enumerate(SEEDS):
            for cond in c.get("conditions", CONDITIONS):
                lf, rf = folder[(c["left"], seed, cond)], folder[(c["right"], seed, cond)]
                tasks.append({"key": (cid, i, cond), "left": str(lf / "reference_outcomes.parquet"),
                              "right": str(rf / "reference_outcomes.parquet"), "left_rules": str(lf / "rules.npz"),
                              "right_rules": str(rf / "rules.npz"), "rules": list(rules), "multiplicity": mm})
    results = pool.map(rp3._matched_task, tasks) if pool else [rp3._matched_task(t) for t in tasks]
    sums = {r["key"]: r["rules"] for r in results}
    rows = []
    for cid, c in contrasts.items():
        conds = list(c.get("conditions", CONDITIONS))
        for rule in rules:
            for m in ("mae_left", "mae_right", "mae_difference", "common_share", "n_common"):
                for cond in [*conds, *([COMPOSITE] if "conditions" not in c else [])]:
                    per_seed = [sum(w * rp3._matched_value(sums[(cid, i, cc)][rule], m) for cc, w in weights.items())
                                if cond == COMPOSITE else rp3._matched_value(sums[(cid, i, cond)][rule], m)
                                for i in range(len(SEEDS))]
                    d = np.mean(per_seed, axis=0)
                    r = contrast_row(d, [float(x[0]) for x in per_seed], N_DRAWS, None, contrast=cid, rule=rule,
                                     condition=cond, metric=m)
                    rows.append(r)
    return pd.DataFrame(rows)


OPERATING_METRICS = ("fp_per_frame", "precision", "recall", "wrecall", "recall_weak", "recall_strong", "mae",
                     "cutoff", "next_fp_per_frame", "exhausted", "cat_weak_generation")
CONTRAST_METRICS = ("precision", "recall", "wrecall", "recall_weak", "recall_strong", "fp_per_frame", "mae",
                    "cat_weak_generation")


def score_tables(ev: rp3.Evidence, arms: Sequence[str], rules: Sequence[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``scores.csv`` (IR-AP and AP per unit and arm mean) and ``operating.csv`` (every rule, per condition and the
    composite; angle strata on the composite).

    .. code-block:: python

        scores, operating = score_tables(ev, ["IMG", "IMG-Angle"], s.rules())
    """
    groups = {u: [u] for a in arms for u in arm_units(a)} | {f"{a}:mean": arm_units(a) for a in arms}
    sc, op = [], []
    for name, units in groups.items():
        conds = [c for c in (*CONDITIONS, COMPOSITE)
                 if all((u, c) in ev.draws for u in units) or (c == COMPOSITE and all((u, x) in ev.draws for u in units
                                                                                     for x in PHYSICAL))]
        for cond in conds:
            for key in (OVERALL_IRAP, "ap_px2"):
                d = np.mean([_value(ev, u, cond, key) for u in units], axis=0)
                sc.append({"unit": name, "condition": cond, "metric": key, **interval(d, N_DRAWS)})
            for r in rules:
                for m in OPERATING_METRICS:
                    if cond == COMPOSITE and m in ("cutoff", "next_fp_per_frame", "exhausted"):
                        continue
                    d = np.mean([_value(ev, u, cond, f"{r}|all|{m}") for u in units], axis=0)
                    op.append({"unit": name, "rule": r, "scope": "all", "condition": cond, "metric": m,
                               **dg.summarize_draws(d[:N_DRAWS + 1])})
                if cond == COMPOSITE:
                    for a in (1, 2, 4):
                        for m in ("fp_per_frame", "precision", "recall", "wrecall", "recall_weak", "recall_strong"):
                            d = np.mean([_value(ev, u, cond, f"{r}|{a}|{m}") for u in units], axis=0)
                            op.append({"unit": name, "rule": r, "scope": str(a), "condition": cond, "metric": m,
                                       **dg.summarize_draws(d[:N_DRAWS + 1])})
    return pd.DataFrame(sc), pd.DataFrame(op)


def contrast_tables(ev: rp3.Evidence, contrasts: Mapping[str, Mapping[str, Any]], rules: Sequence[str]
                    ) -> pd.DataFrame:
    """Seed-paired contrasts: IR-AP and AP, and every operating metric at every rule, per condition and composite
    (angle strata on the composite).

    .. code-block:: python

        table = contrast_tables(ev, contrasts, s.rules())
    """
    rows = []
    for cid, c in contrasts.items():
        conds = list(c.get("conditions", [*CONDITIONS, COMPOSITE]))
        for cond in conds:
            keys = [("", "all", OVERALL_IRAP), ("", "all", "ap_px2")]
            keys += [(r, "all", m) for r in rules for m in CONTRAST_METRICS]
            if cond == COMPOSITE:
                keys += [(r, str(a), m) for r in rules for a in (1, 2, 4)
                         for m in ("fp_per_frame", "recall", "wrecall", "recall_weak", "recall_strong")]
            for r, scope, m in keys:
                key = m if not r else f"{r}|{scope}|{m}"
                row = contrast(ev, c["left"], c["right"], key, cond)
                row.pop("seeds")
                rows.append({"contrast": cid, "label": c["label"], "rule": r or "-", "scope": scope, "condition": cond,
                             "metric": m, **row})
    return pd.DataFrame(rows)


def conclusions(ev: rp3.Evidence, contrasts: Mapping[str, Mapping[str, Any]], rm: pd.DataFrame,
                loc: pd.DataFrame, cov_draws: Mapping[tuple[str, str, str, str, str], np.ndarray],
                branch: str, matched: Mapping[str, Any]) -> dict[str, Any]:
    """The three conclusions for every arm - IMG contrast of the branch, the increments and the recommendation.

    .. code-block:: python

        result = conclusions(ev, contrasts, rm, loc, cov, "B1", receipt["matched_claim"])
    """
    out: dict[str, Any] = {"labels": {}, "rows": {}, "support": {}}
    for cid, c in contrasts.items():
        if c["right"] != "IMG":
            continue
        rows = {"irap": contrast(ev, c["left"], "IMG", OVERALL_IRAP), "ap": contrast(ev, c["left"], "IMG", "ap_px2"),
                "weak_b50": contrast(ev, c["left"], "IMG", "B50|all|recall_weak"),
                "strong_b50": contrast(ev, c["left"], "IMG", "B50|all|recall_strong")}
        m = loc[(loc.contrast == cid) & (loc.rule == "B50") & (loc.condition == COMPOSITE)
                & (loc.metric == "mae_difference")].iloc[0]
        rows["mae_b50"] = {"estimate": m.estimate, "low_95": m.low_95, "high_95": m.high_95,
                           "seeds": [m.seed0, m.seed1]}
        practical = {}
        for b in ("B25", "B50", "B100"):
            rows[f"wrecall_{b}"] = contrast(ev, c["left"], "IMG", f"{b}|all|wrecall")
            practical[b] = practical_label(rows[f"wrecall_{b}"], rate_ok(rm, cid, b))
        gen = contrast(ev, c["left"], "IMG", "END|all|cat_weak_generation")
        rows["end_coverage"] = {"estimate": -gen["estimate"], "low_95": -gen["high_95"], "high_95": -gen["low_95"],
                                "seeds": [-x for x in gen["seeds"]]}
        rows["min_coverage"] = {**interval(cov_draws[(cid, "min", "weak", COMPOSITE, "pair")], N_DRAWS),
                                "seeds": [float(cov_draws[(cid, "min", "weak", COMPOSITE, s)][0]) for s in SEEDS]}
        b50 = rate_ok(rm, cid, "B50")
        out["labels"][cid] = {"overall": overall_label(rows, b50), "practical": practical,
                              "practical_conclusion": practical["B50"],
                              "weak": weak_label(rows["end_coverage"], rows["min_coverage"], rows["weak_b50"], b50),
                              "b50_rate_matched_unexhausted": b50}
        out["rows"][cid] = {k: {kk: (vv if not isinstance(vv, np.generic) else vv.item()) for kk, vv in v.items()}
                            for k, v in rows.items()}
    for cid in ("C3", "C5", "C6"):
        if cid in contrasts:
            out["support"][cid] = supported(contrast(ev, contrasts[cid]["left"], contrasts[cid]["right"],
                                                     OVERALL_IRAP))
    out["recommendation"] = recommendation(branch, out["labels"], out["support"], matched)
    return out


def summarize(job: s3a.Job, receipt: Mapping[str, Any], fz: Mapping[str, Any], s: rp3.Settings, checks: Checks,
              records: Mapping[str, Any]) -> dict[str, Any]:
    """Every summary table, ``decision_inputs.json`` and the conclusions (scientific decision PENDING).

    .. code-block:: python

        summary = summarize(job, receipt, fz, s, checks, records)
    """
    weights = {k: float(v) for k, v in job.cfg["stage01"]["physical_weights"].items()}
    parts = branch_partitions(fz["matrix"], receipt["branch"])
    contrasts = {cid: fz["matrix"]["contrasts"][cid] for cid in receipt["contrasts"]}
    ev = load_evidence(job.out, parts, receipt["aliases"], weights)
    rules = s.rules()
    arms = sorted({p["arm"] for p in parts})
    scores, operating = score_tables(ev, arms, rules)
    ct = contrast_tables(ev, contrasts, rules)
    pairs = {cid: {"left": arm_units(c["left"]), "right": arm_units(c["right"])}
             for cid, c in contrasts.items() if "conditions" not in c}
    rm = rp3.rate_match_table(ev, {"contrasts": pairs}, s)
    loc = localization_rows(job.out, parts, receipt["aliases"], contrasts, job.base.multiplicity, rules, weights,
                            job.pool)
    cov, cov_draws = coverage_rows(job.out, job.base, parts, receipt["aliases"], contrasts,
                                   [int(k) for k in job.cfg["stage03d"]["coverage_K"]], weights)
    trans = transition_rows(job.out, job.base, parts, receipt["aliases"], contrasts, "B50")
    curves = pd.concat([pd.read_csv(job.out / "operating" / name_of(p) / p["condition"] / "curve.csv")
                        .assign(unit=unit_of(p), arm=p["arm"], seed=p["seed"], condition=p["condition"])
                        for p in parts if p["id"] not in {a["partition"] for a in receipt["aliases"]}],
                       ignore_index=True)
    families = []
    for cid, c in contrasts.items():
        if c["right"] != "IMG":
            continue
        for key in (OVERALL_IRAP, "B50|all|wrecall", "B50|all|recall_weak"):
            d, _ = seed_pair([_value(ev, u, COMPOSITE, key) for u in arm_units(c["left"])],
                             [_value(ev, u, COMPOSITE, key) for u in arm_units("IMG")])
            for j, fam in enumerate(job.base.families):
                families.append({"contrast": cid, "metric": key, "family_index": j, "family_id": fam,
                                 "value": float(d[N_DRAWS + 1 + j]), "point": float(d[0])})
    result = conclusions(ev, contrasts, rm, loc, cov_draws, receipt["branch"], receipt["matched_claim"])
    tables = {"scores": scores, "operating": operating, "contrasts": ct, "rate_match": rm, "localization": loc,
              "coverage": cov, "transitions": trans, "curves": curves, "family_effects": pd.DataFrame(families)}
    for name, t in tables.items():
        write_csv(job.out / f"{name}.csv", t, job.roots)
    decision = {"branch": receipt["branch"], "primary": receipt["primary"], "contrasts": receipt["contrasts"],
                "aliases": receipt["aliases"], "matched_claim": receipt["matched_claim"],
                "img_source": "refit" if records.get("refit") else "reused after parity", **result,
                "limits": "simulated single-dose A7 task on the seven reused open development families; development "
                          "cutoffs are not deployable"}
    write_json(job.out / "decision_inputs.json", decision, job.roots)
    return {"tables": tables, "decision": decision}


# ---------------------------------------------------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------------------------------------------------


def probe(config: Path | str, run_id: str, workers: int) -> int:
    """Run Stage 3D end to end; 0 if every engineering check passed (a receipt-decided B0/B3 stop included).

    A completed step (receipt with the plan fingerprint and file digests) is reused, so a resubmit with the original
    run ID resumes the identical registered run.

    .. code-block:: python

        status = probe("configs/pilot_v3.yaml", "job_123", 16)
    """
    cfg = load_v3_config(config)
    roots = v3_roots(cfg)
    require(run_id.startswith("job_") and run_id[4:].isdigit(), "expected run ID job_<numeric Slurm ID>")
    out = roots.guard(roots.reports / "stage_03d" / run_id)
    out.mkdir(parents=True, exist_ok=True)
    checks = Checks(out, roots)
    for check in CHECK_IDS:
        checks.set(check, "PENDING", "", "not run")
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        summary = None
        try:
            summary = _execute(cfg, Path(config), roots, out, checks, workers)
            write_report(out, roots, checks, summary)
        except Exception:  # noqa: BLE001 - every failure becomes the readable failure report
            failure = traceback.format_exc()
            log(failure)
            if not (out / RECEIPT).exists():
                write_json(out / "failure_record.json", {"branch": "B0", "stage": "before the receipt",
                                                         "failure": failure[-4000:]}, roots)
            write_report(out, roots, checks, summary, failure)
            return 1
        finally:
            (out / ".lock").unlink(missing_ok=True)
    return 0 if checks.passed() else 1


def _execute(cfg: Mapping[str, Any], config: Path, roots: V3Roots, out: Path, checks: Checks, workers: int
             ) -> dict[str, Any]:
    import torch

    from dinoexplora_pilot.v3.fixtures import run_fixtures
    from dinoexplora_pilot.v3.fixtures03c_replay import run_replay_fixtures
    from dinoexplora_pilot.v3.fixtures03d import run_stage03d_fixtures

    started = time.monotonic()
    st = cfg["stage03d"]
    require(torch.cuda.is_available() and torch.cuda.get_device_name() == st["gpu_name"],
            f"run inside the project {st['gpu_name']} allocation (R2/R3 parity needs the GPU type)")
    # 0. Pins and the plan (no data array is read).
    fz = load_freeze(cfg)
    differ = settings_agree(cfg, fz)
    require(not differ, f"configuration differs from freeze r1: {differ}")
    pins = verify_pins(cfg, fz)
    plan = make_plan(cfg, out.name, fz)
    identity = fingerprint(plan)
    if (out / "plan.json").exists():
        require(fingerprint(read_json(out / "plan.json")) == identity, "saved plan differs: not an identical resume")
    else:
        write_json(out / "plan.json", plan, roots)
        write_text(out / "config_pilot_v3.yaml", config.read_text(), roots)
    write_json(out / "provenance.json", {
        "git": git_state(), "host": socket.gethostname(), "python": platform.python_version(),
        "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
        "cudnn": torch.backends.cudnn.version(),
        "slurm": {k: v for k, v in os.environ.items() if k.startswith("SLURM_")},
        "config": str(config.resolve()), "config_sha256": sha256_file(config), "plan_sha256": identity,
        "freeze": st["freeze"], "prompt": st["prompt"], "workers": workers}, roots)
    checks.set("V3-03D-pins", "PASS", "freeze r1 SHA256SUMS and files; configuration = frozen rules; prompt; 1A/3A/3C/"
               "replay snapshots; probe frames; challenge; family resamples; reused IMG records",
               f"freeze {st['freeze']['sha256sums_sha256'][:12]}", "plan.json, provenance.json")
    # 1. Fixtures on synthetic arrays, before any data is read.
    fixtures = pd.concat([run_stage03d_fixtures(fz["matrix"], fz["schema"]),
                          run_replay_fixtures().assign(group="replay_r3"), run_fixtures().assign(group="metrics")],
                         ignore_index=True)
    write_csv(out / "fixtures.csv", fixtures, roots)
    n_ok = int((fixtures.status == "PASS").sum())
    checks.set("V3-03D-fixtures", "PASS" if n_ok == len(fixtures) else "FAIL",
               "every 3D, replay r3 and Stage 1 metric fixture", f"{n_ok}/{len(fixtures)}", "fixtures.csv")
    require(n_ok == len(fixtures), "fixtures failed; no data was read (B0)")
    s = replay_settings(cfg)
    # 2. The label-free audit and the sealed receipt.
    audit = step_done(out, "audit", identity)
    feats = lib = None
    fx = {"passed": n_ok, "total": len(fixtures)}
    if audit is None:
        feats, receipt, paths, _, lib, _ = run_audit(cfg, fz, pins, out, roots, identity, plan, fx)
        write_json(out / RECEIPT, receipt, roots)
        seal_step(out, "audit", identity, [*paths, out / RECEIPT], roots,
                  {"receipt_sha256": sha256_file(out / RECEIPT), "branch": receipt["branch"]})
        audit = step_done(out, "audit", identity)
    receipt = read_json(out / RECEIPT)
    require(sha256_file(out / RECEIPT) == audit["receipt_sha256"], "the branch receipt changed after sealing")
    branch = receipt["branch"]
    checks.set("V3-03D-audit", "PASS", "label-free audit: tables, kernels, channel 3, classes, A1-A10",
               f"s {receipt['constants']['s']:.4g}, a {receipt['constants']['a']:.4g}; " + "; ".join(
                   f"{k} {v['class']}" for k, v in receipt["classes"].items() if not k.startswith("A1-tmpl")),
               "audit/")
    checks.set("V3-03D-receipt", "PASS", "receipt sealed before any label, prediction, checkpoint or fit; frozen "
               "schema", f"branch {branch}: {'; '.join(receipt['reasons'])}", RECEIPT)
    if fz["matrix"]["branches"][branch]["action"] != "run":
        for check in CHECK_IDS[4:-1]:
            checks.set(check, "NOT_APPLICABLE", f"branch {branch} stops at the receipt", "", "")
        stop = {"branch": branch, "reasons": receipt["reasons"], "action": fz["matrix"]["branches"][branch]["action"],
                "recommendation": "retain IMG; " + ("review the design (B3)" if branch == "B3" else
                                                    "repair the failed check and decide on a new run (B0)")}
        write_json(out / "stop_record.json", stop, roots)
        checks.set("V3-03D-integrity", "PASS", "stop record and sealed receipt", branch, "stop_record.json")
        write_json(out / "resources.json", {"minutes": (time.monotonic() - started) / 60,
                                            "peak_host_memory_GB": resource.getrusage(
                                                resource.RUSAGE_SELF).ru_maxrss / 1e6}, roots)
        return {"stop": stop, "receipt": receipt}
    # 3. Parity (labels allowed now).
    base = load_base(cfg)
    pool = s3a.worker_pool(workers)
    job = s3a.Job(cfg, {**cfg["stage03a"], "heads": ["IMG"]}, roots, out, identity, base,
                  scoring.Settings.from_config(cfg["stage01"]["metrics"]),
                  dg.DiagSettings.from_config(cfg["stage02"]), pool, {}, {})
    job.cache["edges"] = s3a.absolute_edges(base)
    parts = branch_partitions(fz["matrix"], branch)
    keep_kernels = {(p["condition"], p["kernel"]) for p in parts if p["kernel"]}
    trained = sorted({f.rsplit("_", 1)[0] for f in receipt["fits"]})
    train_kernel = {"IMG-Fixed": "fixed", "IMG-Angle": "angle"}

    def keep(pop: str, k: str) -> bool:
        return (pop, k) in keep_kernels or (pop == "train" and k in {train_kernel[a] for a in trained})

    records: dict[str, Any] = {}
    gpu_steps = ["parity", *[f"fit_{f}" for f in receipt["fits"]], "fit_check", "predict"]
    try:
        need_gpu = not all(step_done(out, k, identity) for k in gpu_steps)
        if need_gpu:
            if feats is None:
                feats = recompute_features(cfg, pins, out, receipt, keep)
                tables = load_tables(cfg, pins)
                lib = build_library(tables, ProbeReader(), float(st["audit"]["key_match_mrad"]))
            else:
                for key in [k for k in feats.z if not keep(*k)]:
                    del feats.z[key]
        done = step_done(out, "parity", identity)
        if done is None:
            _, record = parity_step(job, feats, pins, cfg)
            write_csv(out / "parity" / "parity.csv", pd.DataFrame(record["parity"]), roots)
            write_json(out / "parity" / "inputs.json", {k: v for k, v in record.items()
                                                        if k not in ("parity", "reuse_rescoring")}, roots)
            write_csv(out / "parity" / "reuse_rescoring.csv", pd.DataFrame(record["reuse_rescoring"]), roots)
            require(record["integrity_ok"], "parity integrity failed: see parity/parity.csv (run stopped)")
            require(record["reuse_ok"] or record["refit"], "IMG reuse parity failed outside the predeclared "
                    "limitation (allow_refit false, or GPU type differs): run stopped; see parity/parity.csv")
            seal_step(out, "parity", identity, [out / "parity" / n for n in ("parity.csv", "inputs.json",
                                                                             "reuse_rescoring.csv")], roots,
                      {"record": {k: v for k, v in record.items() if k not in ("parity", "reuse_rescoring")}})
            done = step_done(out, "parity", identity)
        elif need_gpu:
            _, record = parity_step(job, feats, pins, cfg)
            require(record["integrity_ok"] and (record["reuse_ok"] or record["refit"]), "parity differs on resume")
        records["parity"] = done["record"]
        refit = bool(done["record"]["refit"])
        job.cache["inputs"] = done["record"]
        n_rows = len(pd.read_csv(out / "parity" / "parity.csv"))
        checks.set("V3-03D-parity", "PASS", "P1 inputs bitwise; R1 order/record/start/batch order; R4 files, "
                   "specification, rescoring; R2 prefix replay; R3 candidates", f"{n_rows} tests; IMG "
                   f"{'refitted (predeclared limitation)' if refit else 'reused'}", "parity/parity.csv")
        # 4. Fits and the fit check.
        fits = {}
        fit_list = [*(["IMG_h0", "IMG_h1"] if refit else []), *receipt["fits"]]
        for name in fit_list:
            step = f"fit_{name}"
            done = step_done(out, step, identity)
            if done is None:
                arm, seed = name.rsplit("_", 1)
                hs = st["head_seeds"][seed]
                z = None if arm == "IMG" else torch.from_numpy(feats.z[("train", train_kernel[arm])]).to(job.run.device)
                paths, record = fit_arm(job, name, int(hs["probe_seed"]), int(hs["order_seed"]),
                                        arm_inputs(job.train.images, z), int(st["epochs"]))
                seal_step(out, step, identity, paths, roots, {"record": record})
                done = step_done(out, step, identity)
                del z
                torch.cuda.empty_cache()
            fits[name] = done["record"]
            log(f"{name}: fitted ({fits[name]['seconds']:.0f} s)")
        job.cache["fits"] = fits
        img_start = {seed: pins["img_fit"][seed]["initial_state"] for seed in SEEDS}
        batch50 = {seed: pins["img_fit"][seed]["batch_order"]["50"] for seed in SEEDS}
        fit_ok = all(r["updates"] == 1250 and r["finite"] and r["state_changes_every_update"]
                     and r["initial_state"] == img_start[n.rsplit("_", 1)[1]]
                     and r["batch_order"][str(st["epochs"])] == batch50[n.rsplit("_", 1)[1]] for n, r in fits.items())
        checks.set("V3-03D-fits", "PASS" if fit_ok else "FAIL", "1,250 updates; finite; IMG's start and e050 batch "
                   "order per seed; the state changes every update", f"{len(fits)} fits: "
                   + ", ".join(f"{n} {r['seconds']:.0f} s" for n, r in fits.items()), "heads/*/fit.json")
        require(fit_ok, "a fit failed its registered properties")
        done = step_done(out, "fit_check", identity)
        if done is None:
            name = receipt["fit_check"]
            arm, seed = name.rsplit("_", 1)
            hs = st["head_seeds"][seed]
            z = torch.from_numpy(feats.z[("train", train_kernel[arm])]).to(job.run.device)
            n = int(st["fit_check_updates"])
            got, _ = fit_loop(ro.start("IMG", int(hs["probe_seed"])), arm_inputs(job.train.images, z), job.train,
                              int(hs["order_seed"]), int(job.run.s6.batch), n, job.run.device, job.run.s6.optimizer)
            hist = pd.read_csv(out / "heads" / name / "history.csv")
            rec = {"fit": name, "updates": n, "equal": [g["state_sha256"] for g in got]
                   == hist.state_sha256.iloc[:n].tolist(), "states": [g["state_sha256"] for g in got],
                   "batches": [g["batch_sha256"] for g in got]}
            write_json(out / "fit_check.json", rec, roots)
            seal_step(out, "fit_check", identity, [out / "fit_check.json"], roots, {"record": rec})
            done = step_done(out, "fit_check", identity)
            del z
        records["fit_check"] = done["record"]
        checks.set("V3-03D-fit-check", "PASS" if done["record"]["equal"] else "FAIL",
                   "25-update replay of the checked fit equals its history", done["record"]["fit"], "fit_check.json")
        require(done["record"]["equal"], "the fit check replay differs from the fit history")
        # 5. Predictions.
        done = step_done(out, "predict", identity)
        if done is None:
            paths, record = predict_step(job, feats, receipt, fz, lib, refit)
            write_csv(out / "prediction_audit.csv", pd.DataFrame(record["maps"]), roots)
            seal_step(out, "predict", identity, [*paths, out / "prediction_audit.csv"], roots, {"record": record})
            done = step_done(out, "predict", identity)
        records["predict"] = done["record"]
        audit_rows = pd.read_csv(out / "prediction_audit.csv")
        pred_ok = bool((audit_rows.nonfinite_center == 0).all() and (audit_rows.anchors_outside_mask == 0).all())
        checks.set("V3-03D-predict", "PASS" if pred_ok else "FAIL", "every scored partition decoded; finite maps; "
                   "anchors inside the effective-angle mask; aliases logged", f"{len(audit_rows)} tables, "
                   f"{len(receipt['aliases'])} aliases", "prediction_audit.csv")
        require(pred_ok, "prediction audit failed")
        feats = None
        job.train = job.inputs = job.run = None
        torch.cuda.empty_cache()
        # 6. Scoring and the operating analysis (CPU).
        n_scored = scoring_step(job, receipt, fz, refit)
        aliased = {a["partition"] for a in receipt["aliases"]}
        scored = [p for p in parts if p["id"] not in aliased and (p["arm"] != "IMG" or refit)]
        missing = [p["id"] for p in scored if not step_done(out, s3a.full_key(name_of(p), 50, p["condition"]),
                                                            identity)]
        checks.set("V3-03D-scoring", "PASS" if not missing else "FAIL", "every scored partition sealed with the "
                   "unchanged Stage 3A scorer", f"{len(scored) - len(missing)}/{len(scored)} ({n_scored} this run)",
                   "partitions/, receipts/")
        require(not missing, f"unscored partitions: {missing[:5]}")
        parity, _ = operating_step(job, receipt, fz, pins, s, refit)
        write_csv(out / "operating_parity.csv", parity, roots)
        op_ok = bool((parity.status == "PASS").all() and parity.caps_ok.all() and (parity.competing_exceptions == 0)
                     .all() and (parity.greedy_gt_op_frames == 0).all())
        checks.set("V3-03D-operating", "PASS" if op_ok else "FAIL", "replay r3 parity (joins, rematch, metrics "
                   "1e-9), caps, invariants and coverage ranks per partition", f"{int((parity.status == 'PASS').sum())}"
                   f"/{len(parity)}", "operating_parity.csv")
        require(op_ok, "operating analysis parity failed")
        if not refit:
            ka = known_answers(job, pins)
            write_csv(out / "known_answers.csv", ka, roots)
            checks.set("V3-03D-known-answers", "PASS" if ka.ok.all() else "FAIL", "IMG h0/h1 rules and registered "
                       "draws = replay r3 bitwise (shared keys, 4 physical conditions)",
                       f"{int(ka.ok.sum())}/{len(ka)}", "known_answers.csv")
            require(bool(ka.ok.all()), "known answers differ from replay r3")
        else:
            checks.set("V3-03D-known-answers", "NOT_APPLICABLE", "IMG refitted under the predeclared limitation", "",
                       "")
        # 7. Summary.
        summary = summarize(job, receipt, fz, s, checks, records["parity"])
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    tables = ["plan.json", "provenance.json", "fixtures.csv", RECEIPT, "parity/parity.csv", "prediction_audit.csv",
              "latency.csv", "operating_parity.csv", "scores.csv", "operating.csv", "contrasts.csv", "rate_match.csv",
              "localization.csv", "coverage.csv", "transitions.csv", "curves.csv", "family_effects.csv",
              "decision_inputs.json", "figure_frames.json"]
    absent = [t for t in tables if not (out / t).exists()]
    checks.set("V3-03D-integrity", "PASS" if not absent else "FAIL", "every registered table written; receipts bound "
               "to the plan", f"missing {absent or 'none'}", "receipts/")
    write_json(out / "resources.json", {
        "minutes": (time.monotonic() - started) / 60, "workers": workers,
        "peak_gpu_memory_GB": torch.cuda.max_memory_allocated() / 1e9,
        "peak_host_memory_GB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
        "peak_children_memory_GB": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1e6,
        "fit_seconds": {n: r["seconds"] for n, r in job.cache["fits"].items()},
        "evidence_GB": sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e9}, roots)
    log(f"Stage 3D finished in {(time.monotonic() - started) / 60:.1f} min")
    return {**summary, "receipt": receipt}


def _fmt(r: Mapping[str, Any], digits: int = 4) -> str:
    return (f"{r['estimate']:+.{digits}f} [{r['low_95']:+.{digits}f}, {r['high_95']:+.{digits}f}]"
            if r and np.isfinite(r.get("estimate", np.nan)) else "-")


def write_report(out: Path, roots: V3Roots, checks: Checks, summary: Mapping[str, Any] | None,
                 failure: str = "") -> None:
    """``REPORT.md``, ``stage.json`` and ``decision.json``: engineering status, branch, then the three conclusions.

    .. code-block:: python

        write_report(out, roots, checks, summary)
    """
    lines = [f"# {TITLE}", "", f"Run `{out.name}`, written {time.strftime('%Y-%m-%d %H:%M:%S %Z')}.", "",
             ("Protocol `3D-F1` (freeze r1, `reports/v3/stage_03d/freeze_r1`). Supervised IMG heads only; simulated "
              "single-dose A7 task on the seven open development families."), "", "## Engineering checks", "",
             "| Check | Status | Expected | Observed |", "|---|---|---|---|"]
    lines += [f"| {r['id']} | {r['status']} | {r['expected']} | {r['observed']} |" for r in checks.rows.values()]
    if failure:
        lines += ["", "## Failure", "", "```", failure.strip()[-4000:], "```", "",
                  ("Integrity failures stop the run. Repair the cause, then resume the same registered run with "
                   f"`sbatch slurm/v3_stage03d_probe.sbatch {out.name.removeprefix('job_')}`.")]
    engineering = "PASS" if checks.passed() and not failure else "FAIL"
    decision: dict[str, Any] = {}
    if summary is not None and "stop" in summary:
        st = summary["stop"]
        lines += ["", f"## Branch {st['branch']}: stopped at the receipt", "", *[f"- {r}" for r in st["reasons"]], "",
                  f"Recommendation: {st['recommendation']}."]
        decision = {"branch": st["branch"], "stop": st}
    elif summary is not None:
        d = summary["decision"]
        lines += ["", f"## Branch {d['branch']} (receipt); primary {d['primary']}", "",
                  f"Matched claim: {d['matched_claim']}; aliases: {len(d['aliases'])}; IMG {d['img_source']}.", "",
                  "| Contrast | IR-AP | Overall | Practical B50 (B25, B100) | Weak recovery |", "|---|---|---|---|---|"]
        for cid, lab in d["labels"].items():
            ir = d["rows"][cid]["irap"]
            lines.append(f"| {cid} | {_fmt(ir)} | **{lab['overall']['label']}** "
                         f"({', '.join(lab['overall']['failed']) or 'all criteria met'}) | {lab['practical']['B50']} "
                         f"({lab['practical']['B25']}, {lab['practical']['B100']}) | {lab['weak']['label']} |")
        rec = d["recommendation"]
        lines += ["", (f"Recommendation (by rule): **{rec['recommend']}** — {rec['case']}; attribution "
                       f"{rec['attribution']}; {rec.get('note', '')}"), "",
                  ("The scientific reading stays PENDING until the agent has verified this evidence; development "
                   "cutoffs are not deployable.")]
        decision = {k: d[k] for k in ("branch", "primary", "labels", "recommendation", "support")}
    write_json(out / "decision.json", {"stage": STAGE, "engineering": engineering, "scientific_decision": "PENDING",
                                       **decision, "reason": "the agent verifies the evidence; then STOP for Iman"},
               roots)
    write_text(out / "REPORT.md", "\n".join(lines) + "\n", roots)
    write_json(out / "stage.json", {"stage": STAGE, "title": TITLE, "run_id": out.name, "engineering": engineering,
                                    "scientific_decision": "PENDING", "checks": list(checks.rows.values()),
                                    "failure": failure[-4000:] if failure else ""}, roots)
