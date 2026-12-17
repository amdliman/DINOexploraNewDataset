"""V3 Stage 2B: readout layers, patch grid, input representation and two-view features of the Stage 1A encoders.

Inference only: no head is fitted, no encoder is trained. One allocation runs resumable passes; each writes a receipt
bound to the plan fingerprint (identical resume only):

1. **Preprocessing audit** (CPU): the exact model-input chain, log-window ranges, floor and ceiling clipping per
   condition and angle, and every reference's aperture contrast in the window domain beside Stage 2A's linear one.
2. **Encoder passes** (A100; one per primary encoder): blocks 2/5/8/11 of every view below, with the encoder's
   historical 50-epoch block-2 head (H0):
   - *replay*: H0 on clean and nominal counted frames reproduces the Stage 1A candidates bitwise;
   - *training offsets*: H0's primary candidates on the 1,575 training frames define its 16 favoured sub-patch offsets;
   - *translations*: the clean input moved by 1/5/8/16 px along rows and columns (padded, never wrapped), decoded on
     one common support per angle; candidate tracing and map correlations measure whether maxima follow content;
   - *two-view features*: paired token statistics (:mod:`~dinoexplora_pilot.v3.representation`) for optics
     (same field; correlated field), Poisson, counting, translation, block-shuffle, blank and mean-pattern controls,
     with 7-way cross-family retrieval at fixed coordinates, per block, frame and stratum.
3. **Layer heads** (A100, original encoder): V2 Stage 2's archived affine heads on blocks 2, 5, 8 and 11 (20 epochs)
   on the six conditions, with their per-cell mean training maps; identities against V2's feature cache, AP and export.
4. **Offsets** (CPU): 256-offset counts of references, eligible pixels and the Stage 1A candidates; recall by token
   boundary distance from the Stage 2A categories.
5. **Scoring** (CPU): light key metrics with whole-family draws for the layer heads (own, wrong-frame donor, mean map;
   recall by evidence tag) and for every translation.
6. **Summary**: layer margins, translation contrasts and response, feature diagnostics and SSL contrasts, token
   statistics, the evidence table and the report.

Outputs in ``reports/v3/stage_02b/job_<id>/`` (see ``REPORT.md`` there).

.. code-block:: python

    # on the allocated A100 (slurm/v3_stage02b_represent.sbatch):
    represent("configs/pilot_v3.yaml", "job_123", workers=16)
"""

import fcntl
import json
import multiprocessing
import os
import platform
import resource
import socket
import time
import traceback
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dinoexplora_pilot.v3 import diagnostics as dg
from dinoexplora_pilot.v3 import metrics
from dinoexplora_pilot.v3 import representation as rep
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
    MARGIN_METRICS,
    Base,
    _mask,
    angle_draws,
    found_arrays,
    frame_arrays,
    input_moments,
    interval,
    load_base,
    load_candidates,
    pinned,
    seal_step,
    snapshot_sums,
    split_frames,
    step_done,
    with_composite,
)

TITLE = "Stage 2B: readout layers, patch grid, input representation and two-view features of the Stage 1A encoders"
STAGE = "2B"
PHYSICAL_ROLES = ("defocus_p_B", "defocus_m_C", "astig_D", "alpha105_E")
QUERY_VIEWS = ("nominal_clean", "nominal_count_r1", "defocus_p_B_clean")
AXES = (("row", 0), ("col", 1))
ARMS = {"physical": ("early_physical_s0_u500", "early_physical_s1_u500"),
        "poisson_only": ("early_poisson_only_s0_u500", "early_poisson_only_s1_u500")}
CONTRAST_STATS = ("s_match", "s_donor", "s_mean", "s_blank", "top1", "xfam", "margin_pos", "content_margin")
# Float32 model inputs decode to the window within ~1e-7: a value this close to 0 or 1 was clipped.
CLIP_TOL = 1e-6
TRANSLATION_METRICS = ("ap_px2", "irap_px2", "recall_op_px2", "wrecall_op_px2", "precision_op_px2",
                       "fp_per_frame_op_px2", "candidates_per_frame")


# ---------------------------------------------------------------------------------------------------------------------
# Registered design
# ---------------------------------------------------------------------------------------------------------------------


def shift_labels(shifts: Sequence[int]) -> list[tuple[str, int, int]]:
    """``(label, k, axis)`` of every translation, rows first (``row_1 .. col_16``).

    .. code-block:: python

        shift_labels([1, 16])   # [('row_1', 1, 0), ('row_16', 16, 0), ('col_1', 1, 1), ('col_16', 16, 1)]
    """
    return [(f"{name}_{k}", int(k), axis) for name, axis in AXES for k in shifts]


def pair_specs(shifts: Sequence[int]) -> list[dict[str, Any]]:
    """The registered view pairs: query view, target view, token correspondence and group.

    .. code-block:: python

        [p["pair"] for p in pair_specs([16])][:3]   # ['identity', 'optics_same_field', 'field_optics_defocus_p_B']
    """
    specs = [{"pair": "identity", "query": "nominal_clean", "target": "nominal_clean", "corr": "same", "k": 0,
              "axis": 0, "group": "sanity",
              "note": "Q = T: s_match = 1; s_donor is the different-structure similarity at fixed coordinates"},
             {"pair": "optics_same_field", "query": "defocus_p_B_clean", "target": "defocus_m_C_clean",
              "corr": "same", "k": 0, "axis": 0, "group": "nuisance",
              "note": "same structure and thermal field (field1), defocus C10 of opposite sign; clean planes"}]
    for role in PHYSICAL_ROLES:
        specs.append({"pair": f"field_optics_{role}", "query": "nominal_clean", "target": f"{role}_clean",
                      "corr": "same", "k": 0, "axis": 0, "group": "nuisance",
                      "note": "same structure, correlated thermal field (rho 0.95) and changed optics; clean planes"})
    specs += [{"pair": "poisson", "query": "nominal_count_r1", "target": "nominal_count_r2", "corr": "same", "k": 0,
               "axis": 0, "group": "nuisance",
               "note": "two independent keyed Poisson realizations of the nominal frame at the evaluation dose"},
              {"pair": "counting", "query": "nominal_clean", "target": "nominal_count_r1", "corr": "same", "k": 0,
               "axis": 0, "group": "nuisance", "note": "clean nominal frame versus its Stage 1A counted input"}]
    for label, k, axis in shift_labels(shifts):
        specs.append({"pair": f"stay_{label}", "query": "nominal_clean", "target": label, "corr": "same", "k": k,
                      "axis": axis, "group": "position",
                      "note": f"content moved {k} px; the token at the same detector position"})
        if k % rep.PATCH == 0:
            specs.append({"pair": f"translate_{label}", "query": "nominal_clean", "target": label, "corr": "follow",
                          "k": k, "axis": axis, "group": "geometric",
                          "note": f"content moved {k} px = {k // rep.PATCH} token(s); the token that holds it"})
    specs += [{"pair": "shuffled_content", "query": "nominal_clean", "target": "shuffled", "corr": "permuted", "k": 0,
               "axis": 0, "group": "position", "note": "V2 block shuffle; the token that holds the same 16 px patch"},
              {"pair": "shuffled_position", "query": "nominal_clean", "target": "shuffled", "corr": "same", "k": 0,
               "axis": 0, "group": "position", "note": "V2 block shuffle; the token at the same position"}]
    return specs


def make_plan(cfg: Mapping[str, Any], run_id: str) -> dict[str, Any]:
    """The registered Stage 2B plan; its fingerprint binds every step receipt (identical resume only).

    .. code-block:: python

        plan = make_plan(cfg, "job_123")
    """
    st = {k: v for k, v in cfg["stage02b"].items() if k != "workers"}
    package = Path(dg.__file__).resolve().parents[1]
    code = {**_module_files(), **{n: sha256_file(package / n) for n in
                                  ("v2/controls.py", "physics.py", "v2/ssl_qa.py", "v2/readouts.py")}}
    return {"stage": STAGE, "run_id": run_id, "settings": st, "representation_version": rep.VERSION,
            "diagnostics_version": dg.VERSION,
            "metric_spec_sha256": fingerprint(metrics.specification(cfg["stage01"]["metrics"])),
            "diag_settings": {k: v for k, v in cfg["stage02"].items() if k in ("visibility", "categories")},
            "physical_weights": cfg["stage01"]["physical_weights"],
            "pairs": pair_specs(st["translation"]["shifts_px"]), "code": code,
            "v2_config_sha256": cfg["paths"]["v2_config_sha256"],
            "resources": {"request": "1 A100 40 GB, 32 CPUs, 2 h 30 min (shared QOS)",
                          "estimate": ("~5 min inputs (with training frames and the extra views); per encoder ~1 "
                                       "min GPU and ~4 min CPU decoding (5); layer heads ~4 min; offsets ~3 min; "
                                       "scoring ~4 min; summary ~3 min; notebook ~3 min; checker ~10 min: 55-75 min"),
                          "storage_estimate_GB": 1.0}}


# ---------------------------------------------------------------------------------------------------------------------
# Job context
# ---------------------------------------------------------------------------------------------------------------------


@dataclass
class Job:
    """Everything a pass needs: configuration, roots, the verified bases, the worker pool and (lazily) the inputs.

    .. code-block:: python

        job = Job(cfg, cfg["stage02b"], roots, out, identity, base, s, pool, tags, a2)
    """

    cfg: Mapping[str, Any]
    st: Mapping[str, Any]
    roots: V3Roots
    out: Path
    identity: str
    base: Base
    s: dg.DiagSettings
    pool: Any
    tags: dict[str, np.ndarray]
    a2: Path
    files: dict[str, str] = field(default_factory=dict)
    run: Any = None
    inputs: Any = None
    source: Any = None
    views: dict[str, Any] = field(default_factory=dict)
    cache: dict[str, Any] = field(default_factory=dict)

    @property
    def shifts(self) -> list[tuple[str, int, int]]:
        return shift_labels(self.st["translation"]["shifts_px"])

    def map(self, fn: Any, tasks: Sequence[Any], chunksize: int = 8) -> list[Any]:
        return self.pool.map(fn, tasks, chunksize=chunksize) if self.pool else [fn(t) for t in tasks]


def load_tags(cfg: Mapping[str, Any], base: Base) -> tuple[Path, dict[str, np.ndarray], dict[str, str]]:
    """The verified Stage 2A snapshot's evidence tag codes (index into ``diagnostics.TAGS``) per condition, in each
    condition's reference order.

    .. code-block:: python

        a2, tags, files = load_tags(cfg, base)
    """
    a = cfg["stage02b"]["stage02a"]
    snap = Path(a["snapshot"])
    require(sha256_file(snap / "SHA256SUMS") == a["sha256sums_sha256"], "verified Stage 2A snapshot changed")
    sums = snapshot_sums(snap)
    files = {}
    for rel in ("visibility.parquet", "failure_categories.parquet"):
        files[str(pinned(snap, rel, sums))] = sums[rel]
    vis = pd.read_parquet(snap / "visibility.parquet", columns=["condition", "frame_index", "ordinal", "tag"])
    tags = {}
    for c, refs in base.references.items():
        v = vis[vis.condition == c]
        require(np.array_equal(v.frame_index.to_numpy(), refs.frame_index.to_numpy())
                and np.array_equal(v.ordinal.to_numpy(), refs.ordinal.to_numpy()),
                f"{c}: Stage 2A visibility rows differ from the 1A references")
        tags[c] = v.tag.to_numpy(np.int8)
    return snap, tags, files


@lru_cache(maxsize=16)
def _eligible_tokens(alpha: float) -> np.ndarray:
    from dinoexplora_pilot.v2.patch import eligible_patches

    return np.asarray(eligible_patches(float(alpha)), dtype=bool)


def token_validity(alphas: np.ndarray) -> np.ndarray:
    """``(N, 256)`` token validity of frames with these effective semiangles.

    .. code-block:: python

        valid = token_validity(f.semiangle_effective_mrad.to_numpy())
    """
    return np.stack([_eligible_tokens(float(a)) for a in np.asarray(alphas, dtype=np.float64)])


@lru_cache(maxsize=16)
def _support(alpha: float, shifts: tuple[tuple[int, int], ...]) -> np.ndarray:
    return rep.common_support(_mask(float(alpha)), shifts)


def support_shifts(st: Mapping[str, Any]) -> tuple[tuple[int, int], ...]:
    """Every ``(k, axis)`` of the translation test (the common support honours all of them).

    .. code-block:: python

        support_shifts(cfg["stage02b"])   # ((1, 0), (5, 0), ..., (16, 1))
    """
    return tuple((int(k), axis) for _, axis in AXES for k in st["translation"]["shifts_px"])


# ---------------------------------------------------------------------------------------------------------------------
# Workers (top level for pickling)
# ---------------------------------------------------------------------------------------------------------------------


def _decode(task: tuple[np.ndarray, float]) -> np.ndarray:
    """Worker: V1's post-NMS candidates of one heatmap at the frame's geometry."""
    from dinoexplora_pilot.detection import candidates

    heat, alpha = task
    return candidates(heat, _mask(float(alpha)))


def _parity(task: tuple[np.ndarray, float, np.ndarray]) -> bool:
    """Worker: the heatmap decodes to exactly the Stage 1A candidates (coordinates, float32 scores)."""
    found = _decode(task[:2])
    expected = task[2]
    return bool(len(found) == len(expected) and np.array_equal(found[:, :2], expected[:, :2])
                and np.array_equal(found[:, 2].astype(np.float32), expected[:, 2].astype(np.float32)))


def _train_offsets(task: tuple[np.ndarray, float, float]) -> np.ndarray:
    """Worker: 256-offset counts of one training heatmap's primary candidates."""
    found = _decode(task[:2])
    primary = found[found[:, 2] >= task[2]]
    return np.bincount(rep.offset_ids(primary[:, :2]), minlength=rep.N_TOKENS)


def _baseline(task: tuple[np.ndarray, float, tuple[tuple[int, int], ...]]) -> np.ndarray:
    """Worker: candidates of the unshifted heatmap on the common support."""
    from dinoexplora_pilot.detection import candidates

    heat, alpha, shifts = task
    return candidates(heat, _support(float(alpha), shifts))


def _translate(task: Mapping[str, Any]) -> dict[str, Any]:
    """Worker: one frame's shifted heatmap decoded on the shifted support, its map correlations and tracing."""
    from dinoexplora_pilot.detection import candidates

    support = _support(float(task["alpha"]), task["shifts"])
    k, axis = task["k"], task["axis"]
    found = candidates(task["hk"], rep.shift_array(support, k, axis, False))
    follow, stay = rep.map_correlations(task["h0"], task["hk"], support, k, axis)
    primary = found[found[:, 2] >= task["threshold"], :2]
    trace = rep.displacement(task["base"], primary, k, axis, task["radius"])
    return {"found": found, "corr_follow": follow, "corr_stay": stay, **trace}


def _found_lists(path: Path, n: int) -> list[np.ndarray]:
    """Per-frame ``(row, col, score)`` float64 arrays of a saved ``frame_index``/``rank`` candidate table."""
    t = pd.read_parquet(path).sort_values(["frame_index", "rank"], kind="stable")
    rc = np.column_stack([t.row.to_numpy(np.float64), t.col.to_numpy(np.float64), t.score.to_numpy(np.float64)])
    return [rc[sl] for sl in split_frames(t.frame_index.to_numpy(), n)]


def candidate_table(found: Sequence[np.ndarray]) -> pd.DataFrame:
    """Per-frame candidate arrays as one table (``frame_index``, ``rank``, ``row``, ``col``, ``score``).

    .. code-block:: python

        write_parquet(path, candidate_table(found), roots)
    """
    sizes = [len(f) for f in found]
    allf = np.concatenate([np.asarray(f).reshape(-1, 3) for f in found]) if sum(sizes) else np.empty((0, 3))
    return pd.DataFrame({"frame_index": np.repeat(np.arange(len(found)), sizes).astype(np.int16),
                         "rank": np.concatenate([np.arange(s) for s in sizes]).astype(np.int32) if sum(sizes)
                         else np.empty(0, np.int32),
                         "row": allf[:, 0].astype(np.int16), "col": allf[:, 1].astype(np.int16),
                         "score": allf[:, 2].astype(np.float32)})


def _score2b(task: Mapping[str, Any]) -> dict[str, Any]:
    """Worker: one candidate source on its references: light metrics by angle, plus tag or offset counts."""
    from dinoexplora_pilot.detection import match_centers

    s: dg.DiagSettings = task["settings"]
    fa, n = task["frames"], len(task["frames"]["family"])
    refs = pd.read_parquet(task["references"], columns=["frame_index", "row", "col", "I_ref"])
    keep = np.asarray(task.get("keep", np.ones(len(refs), bool)), dtype=bool)
    refs = refs[keep].reset_index(drop=True)
    rc = refs[["row", "col"]].to_numpy(np.float64) + np.asarray(task.get("shift", (0.0, 0.0)))
    ref_frame = refs.frame_index.to_numpy(np.int64)
    ref_i = [rc[sl] for sl in split_frames(ref_frame, n)]
    kind = task["kind"]
    if kind == "layer_mean":
        mm = pd.read_parquet(task["candidates"])
        lists = {key: g.sort_values("rank")[["row", "col", "score"]].to_numpy(np.float64)
                 for key, g in mm.groupby(["nominal_alpha_mrad", "depth_A", "alpha_eff_mrad"])}
        found = [lists[(int(fa["angle"][i]), int(fa["depth"][i]), float(fa["alpha"][i]))] for i in range(n)]
    else:
        found = _found_lists(task["candidates"], n)
        if kind == "layer_wrong":
            found = [found[j] for j in task["donor_index"]]
    per_frame = [(f[:, 2], *dg.light_match(f, ref_i[i], s.tolerance_px, s.threshold)) for i, f in enumerate(found)]
    scored = dg.assemble_matches(fa["family"], fa["angle"], ref_frame, refs.I_ref.to_numpy(np.float64), per_frame)
    out: dict[str, Any] = {"label": task["label"], "draws": angle_draws(scored, task["n_families"],
                                                                         task["multiplicity"], task["angles"])}
    fam_ref = fa["family"][ref_frame]
    ang_ref = fa["angle"][ref_frame]
    if kind in ("layer_head", "layer_wrong"):
        tag = np.asarray(task["tags"])[keep]
        hit = scored.op_matched
        rows = []
        for t in ("all", *dg.TAGS):
            sel = np.ones(len(hit), bool) if t == "all" else tag == dg.TAGS.index(t)
            for a in task["angles"]:
                m = sel & (ang_ref == a)
                rows.append({"tag": t, "angle": str(a),
                             "refs": np.bincount(fam_ref[m], minlength=task["n_families"]).tolist(),
                             "hits": np.bincount(fam_ref[m & hit], minlength=task["n_families"]).tolist()})
        out["tag_counts"] = rows
    if kind == "shift":
        boundary, top = rep.boundary_offsets(), np.zeros(rep.N_TOKENS, bool)
        top[np.asarray(task["top16"], dtype=np.int64)] = True
        counts = np.zeros((n, 6), np.int64)    # tp, fp, tp_boundary, fp_boundary, tp_top16, fp_top16
        for i, (f, p) in enumerate(zip(found, per_frame, strict=True)):
            primary = f[:p[2], :2]
            tp = np.zeros(len(primary), bool)
            if len(primary) and len(ref_i[i]):
                tp[np.asarray(match_centers(primary, ref_i[i], s.tolerance_px)[0], dtype=np.int64)] = True
            o = rep.offset_ids(primary)
            counts[i] = [tp.sum(), (~tp).sum(), (tp & boundary[o]).sum(), (~tp & boundary[o]).sum(),
                         (tp & top[o]).sum(), (~tp & top[o]).sum()]
        out["offset_counts"] = counts
    return out


def _offset_counts(task: Mapping[str, Any]) -> dict[str, Any]:
    """Worker: 256-offset counts of one Stage 1A partition's candidates by family and angle, per kind."""
    ids, fa = task["ids"], task["frames"]
    n_fam = task["n_families"]
    table, slices = load_candidates(task["candidates"], ids, columns=("row", "col", "score", "primary"))
    m = pd.read_parquet(task["matches"], columns=["protocol", "logical_id", "rank"])
    m = m[m.protocol == "op_px2"]
    position = {f: i for i, f in enumerate(ids)}
    # One integer key per (frame, candidate rank): the operating-point TP candidates of 1A.
    matched = m.logical_id.astype(str).map(position).to_numpy(np.int64) * 10_000_000 + m["rank"].to_numpy(np.int64)
    frame = table.frame_index.to_numpy(np.int64)
    tp = np.isin(frame * 10_000_000 + table["rank"].to_numpy(np.int64), matched)
    primary = table.primary.to_numpy(bool)
    first = np.zeros(len(table), bool)
    for sl in slices:
        first[sl.start:min(sl.stop, sl.start + task["first_k"])] = True
    off = rep.offset_ids(table[["row", "col"]].to_numpy())
    fam, ang = fa["family"][frame], fa["angle"][frame]
    kinds = {"candidates": np.ones(len(table), bool), "primary": primary, f"first{task['first_k']}": first,
             "tp_op": tp, "fp_op": primary & ~tp}
    out = {}
    for kind, sel in kinds.items():
        c = np.zeros((n_fam, 3, rep.N_TOKENS), np.int64)
        for j, a in enumerate(task["angles"]):
            s = sel & (ang == a)
            np.add.at(c, (fam[s], j, off[s]), 1)
        out[kind] = c
    return {"model": task["model"], "condition": task["condition"], "counts": out}


# ---------------------------------------------------------------------------------------------------------------------
# Pass 1: preprocessing audit (CPU, in-memory model inputs)
# ---------------------------------------------------------------------------------------------------------------------


def preprocessing_pass(job: Job) -> tuple[list[Path], dict[str, Any]]:
    """The model-input chain and its measured effect on the frames and the references (module docstring, pass 1).

    .. code-block:: python

        paths, info = preprocessing_pass(job)
    """
    from scipy.stats import spearmanr

    from dinoexplora_pilot.v2 import features
    from dinoexplora_pilot.views import CEILING, IMAGENET_MEAN, IMAGENET_STD, OFFSET

    p = job.st["preprocessing"]
    quantiles = [float(q) for q in p["quantiles"]]
    edges = np.linspace(0.0, 1.0, int(p["histogram_bins"]) + 1)
    stat_rows, hist_rows, ref_parts = [], [], []
    replication = 0.0
    vis = pd.read_parquet(job.a2 / "visibility.parquet",
                          columns=["condition", "I_meas", "background_meas", "contrast_meas", "nn_px"])
    for cond in job.st["conditions"]:
        f = job.base.frames[cond]
        images = job.inputs.conditions[cond].images
        alphas = f.semiangle_effective_mrad.to_numpy(np.float64)
        angles = f.nominal_alpha_mrad.to_numpy(np.int64)
        w = rep.window_of(images[:, 0].numpy(), IMAGENET_MEAN[0], IMAGENET_STD[0])
        for c in (1, 2):
            other = rep.window_of(images[:, c].numpy(), IMAGENET_MEAN[c], IMAGENET_STD[c])
            replication = max(replication, float(np.abs(other - w).max()))
        for a in sorted(set(angles.tolist())):
            sel = np.flatnonzero(angles == a)
            values = np.concatenate([w[i][_mask(float(alphas[i]))] for i in sel])
            qs = np.quantile(values, quantiles)
            stat_rows.append({"condition": cond, "angle": str(a), "eligible_pixels": len(values),
                              "share_floor": float(np.mean(values <= CLIP_TOL)),
                              "share_ceiling": float(np.mean(values >= 1.0 - CLIP_TOL)),
                              **{f"w_q{q:g}": float(v) for q, v in zip(quantiles, qs, strict=True)},
                              **{f"linear_q{q:g}": float(v) for q, v in
                                 zip(quantiles, rep.linear_of(qs, OFFSET, CEILING), strict=True)}})
            counts, _ = np.histogram(values, bins=edges)
            hist_rows += [{"condition": cond, "angle": str(a), "bin_low": float(edges[j]),
                           "bin_high": float(edges[j + 1]), "pixels": int(counts[j])} for j in range(len(counts))]
        if cond not in p["conditions"]:
            continue
        refs = job.base.references[cond]
        slices = split_frames(refs.frame_index.to_numpy(), len(f))
        rc = refs[["row", "col"]].to_numpy(np.float64)
        parts = {"ap_mean_w": [], "background_w": [], "clipped_ap_pixels": [], "aperture_pixels": []}
        for i, sl in enumerate(slices):
            eligible = _mask(float(alphas[i]))
            r_disk = dg.disk_radius_px(float(alphas[i]))
            n_ap, _, mean, background = dg.aperture_annulus(w[i], rc[sl], eligible, r_disk, job.s)
            _, clipped, _, _ = dg.aperture_annulus((w[i] >= 1.0 - CLIP_TOL).astype(np.float64), rc[sl], eligible,
                                                   r_disk, job.s)
            parts["ap_mean_w"].append(mean)
            parts["background_w"].append(background)
            parts["clipped_ap_pixels"].append(clipped)
            parts["aperture_pixels"].append(n_ap)
        cols = {k: np.concatenate(v) for k, v in parts.items()}
        ref_parts.append(pd.DataFrame({"condition": cond, "frame_index": refs.frame_index.to_numpy(np.int16),
                                       "ordinal": refs.ordinal.to_numpy(np.int16),
                                       "ap_mean_w": cols["ap_mean_w"].astype(np.float32),
                                       "background_w": cols["background_w"].astype(np.float32),
                                       "contrast_w": (cols["ap_mean_w"] - cols["background_w"]).astype(np.float32),
                                       "clipped_ap_pixels": cols["clipped_ap_pixels"].astype(np.int16),
                                       "aperture_pixels": cols["aperture_pixels"].astype(np.int16)}))
    refw = pd.concat(ref_parts, ignore_index=True)
    contrast_rows = []
    for cond in p["conditions"]:
        refs = job.base.references[cond]
        v = vis[vis.condition == cond]
        r = refw[refw.condition == cond]
        angle = job.base.frames[cond].nominal_alpha_mrad.to_numpy()[refs.frame_index.to_numpy()]
        for a in ("all", *[str(x) for x in job.st["angles"]]):
            sel = np.ones(len(refs), bool) if a == "all" else angle == int(a)
            lin = v.contrast_meas.to_numpy(np.float64)[sel]
            win = r.contrast_w.to_numpy(np.float64)[sel]
            strength = refs.I_ref.to_numpy(np.float64)[sel]
            ok = np.isfinite(lin) & np.isfinite(win)
            contrast_rows.append({
                "condition": cond, "angle": a, "references": int(sel.sum()), "defined": int(ok.sum()),
                "spearman_I_vs_linear_contrast": float(spearmanr(strength[ok], lin[ok]).statistic),
                "spearman_I_vs_window_contrast": float(spearmanr(strength[ok], win[ok]).statistic),
                "spearman_linear_vs_window_contrast": float(spearmanr(lin[ok], win[ok]).statistic),
                "share_aperture_clipped": float(np.mean(r.clipped_ap_pixels.to_numpy()[sel] > 0)),
                "median_window_contrast": float(np.median(win[ok])),
                "median_spacing_px": float(np.nanmedian(v.nn_px.to_numpy(np.float64)[sel]))})
    stats = pd.DataFrame(stat_rows)
    contrast = pd.DataFrame(contrast_rows)
    radius = {str(a): dg.disk_radius_px(float(a)) for a in job.st["angles"]}
    audit = {
        "chain": features.PREPROCESSING, "normalization": features.NORMALIZATION,
        "window": "w = clip(log1p(I / offset) / log1p(ceiling / offset), 0, 1), on the clean linear dataMeas or the "
                  "counted intensity C / s; then (w - mean_c) / std_c for three identical channels",
        "input_shape": [3, 256, 256], "dtype": "float32", "resize": "none (native 256 x 256 detector pixels)",
        "patch_px": rep.PATCH, "tokens": [rep.GRID, rep.GRID],
        "q_step_inv_A": 0.02, "q_per_token_inv_A": 0.02 * rep.PATCH, "q_extent_inv_A": [-2.56, 2.54],
        "disk_radius_px": radius, "disk_diameter_tokens": {a: 2 * r / rep.PATCH for a, r in radius.items()},
        "channel_replication_max_abs_diff": replication,
        "share_ceiling_eligible": {f"{r.condition}|{r.angle}": r.share_ceiling for r in stats.itertuples()},
        "share_floor_eligible": {f"{r.condition}|{r.angle}": r.share_floor for r in stats.itertuples()},
        "image_fcn_input": "the V2 image-only FCN reads the same preprocessed model input (V2 readouts.ImageFCN)",
        "proposal": "none in Stage 2B: a bounded training-only transform comparison is proposed only if this audit "
                    "shows severe information loss (Stage 2C decides)"}
    paths = [job.out / "preprocessing_audit.json", job.out / "preprocessing_stats.csv",
             job.out / "preprocessing_hist.csv", job.out / "preprocessing_contrast.csv",
             job.out / "reference_window.parquet"]
    write_json(paths[0], audit, job.roots)
    write_csv(paths[1], stats, job.roots)
    write_csv(paths[2], pd.DataFrame(hist_rows), job.roots)
    write_csv(paths[3], contrast, job.roots)
    write_parquet(paths[4], refw.astype({"condition": "category"}), job.roots)
    rows_ok = len(refw) == sum(len(job.base.references[c]) for c in p["conditions"])
    return paths, {"replication": replication, "ok": bool(replication <= 1e-6 and rows_ok)}


# ---------------------------------------------------------------------------------------------------------------------
# Inputs: the fixed views
# ---------------------------------------------------------------------------------------------------------------------


def build_views(job: Job) -> pd.DataFrame:
    """The fixed model-input views (CPU tensors) and their per-frame moments; checks every pair's identities.

    ``nominal_clean`` and ``nominal_count_r1`` are the Stage 1A clean and nominal-counted inputs; ``nominal_count_r2``
    is a second keyed realization at the same dose; ``<role>_clean`` are the clean planes of the four physical views.

    .. code-block:: python

        moments = build_views(job)
    """
    import torch

    from dinoexplora_pilot.v2 import physical_transfer_data as data
    from dinoexplora_pilot.v2.patch import key_rng
    from dinoexplora_pilot.views import realize_view

    inputs, base = job.inputs, job.base
    nominal = inputs.conditions["nominal_counted"].frames
    ids = base.frames["clean"].logical_id.tolist()
    require(nominal.logical_id.tolist() == ids, "nominal frames out of the 1A order")
    views = {"nominal_clean": inputs.conditions["clean"].images, "nominal_count_r1": inputs.conditions[
        "nominal_counted"].images}
    purpose = job.st["features"]["second_count_purpose"]
    log(f"realizing the second nominal count (key '{purpose}', dose {base.dose:.0f})")
    r2 = []
    for row in nominal.to_dict("records"):
        plane, probe_sum = job.run.stacks.plane(row)
        rng = key_rng(purpose, base.count_seed, "nominal_counted", row["logical_id"])
        r2.append(realize_view(plane, probe_sum, base.dose, rng)[0])
    views["nominal_count_r2"] = torch.stack(r2)
    clean = inputs.conditions["clean"].frames
    for role in PHYSICAL_ROLES:
        rows = inputs.conditions[role].frames
        require(rows.logical_id.tolist() == ids, f"{role}: frames out of the 1A order")
        same = (rows.uuid.to_numpy() == clean.uuid.to_numpy()) & (rows.depth_A.to_numpy() == clean.depth_A.to_numpy())
        require(bool(same.all()), f"{role}: a view of another structure or depth")
        views[f"{role}_clean"] = data.evaluation_images(rows, "clean", base.dose, base.count_seed, job.run.stacks)
    p_b, m_c = inputs.conditions["defocus_p_B"].frames, inputs.conditions["defocus_m_C"].frames
    require(np.array_equal(p_b.field_sha256.to_numpy(), m_c.field_sha256.to_numpy()),
            "defocus_p_B and defocus_m_C do not share their thermal fields")
    job.views = views
    rows = []
    fill = shift_fill()
    perm = block_permutation(job)
    from dinoexplora_pilot.v2.ssl_qa import shuffle_blocks

    derived = {label: (lambda x, k=k, axis=axis: rep.shift_tensor(x, k, axis, fill)) for label, k, axis in job.shifts}
    derived["shuffled"] = lambda x: shuffle_blocks(x, perm)
    for name in [*views, *derived]:
        x = views[name] if name in views else derived[name](views["nominal_clean"])
        for i in range(len(ids)):
            total, signed = input_moments(x[i].numpy())
            rows.append({"view": name, "frame_index": i, "sum": total, "signed_sum": signed})
    m = pd.DataFrame(rows)
    a, b = (m[m.view == v].signed_sum.to_numpy() for v in ("nominal_count_r1", "nominal_count_r2"))
    require(bool(np.all(np.abs(a - b) > 0.1)), "the second count equals the first on some frame")
    return m


def shift_fill() -> Any:
    """The preprocessed value of zero intensity per channel (the padding of shifted inputs).

    .. code-block:: python

        fill = shift_fill()   # tensor of 3 values
    """
    import torch

    from dinoexplora_pilot.views import preprocess

    return preprocess(torch.zeros(1, 1))[..., 0, 0]


def block_permutation(job: Job) -> np.ndarray:
    """V2 ``ssl_qa``'s fixed block permutation at the registered seed.

    .. code-block:: python

        perm = block_permutation(job)
    """
    from dinoexplora_pilot.v2.ssl_qa import block_permutation as v2_permutation

    return np.asarray(v2_permutation(int(job.st["features"]["shuffle_seed"])), dtype=np.int64)


def token_derangement(job: Job) -> np.ndarray:
    """The keyed within-frame token derangement of the position-mismatch baseline.

    .. code-block:: python

        sigma = token_derangement(job)
    """
    from dinoexplora_pilot.v2.patch import key_rng

    return rep.derangement(rep.N_TOKENS, key_rng(job.st["features"]["derangement_purpose"], 0))


def mean_inputs(job: Job) -> tuple[Any, np.ndarray]:
    """The mean training model input of every (nominal angle, depth) cell and each development frame's cell.

    .. code-block:: python

        means, cell_of = mean_inputs(job)
    """
    import torch

    train = job.run.frames["train"]
    images = job.run.images["train"]
    cells, means = [], []
    for (a, d), idx in train.groupby(["nominal_alpha_mrad", "depth_A"]).indices.items():
        require(len(idx) == 21, f"training cell {a} mrad {d} A holds {len(idx)} frames")
        cells.append((int(a), int(d)))
        means.append(images[torch.as_tensor(idx)].double().mean(dim=0).float())
    lookup = {c: i for i, c in enumerate(cells)}
    f = job.base.frames["clean"]
    cell_of = np.array([lookup[(int(a), int(d))] for a, d in zip(f.nominal_alpha_mrad, f.depth_A, strict=True)])
    return torch.stack(means), cell_of


# ---------------------------------------------------------------------------------------------------------------------
# Pass 2: one encoder (replay, training offsets, translations, two-view features)
# ---------------------------------------------------------------------------------------------------------------------


def extract(job: Job, encoder: Any, images: Any) -> dict[int, Any]:
    """Tokens of every registered block (V2 ``features.extract_layers``: batch, precision and order of Stage 1A).

    .. code-block:: python

        tok = extract(job, encoder, job.views["nominal_clean"])   # {2: [525, 384, 16, 16], ...}
    """
    from dinoexplora_pilot.v2 import features

    tokens, _ = features.extract_layers(encoder, images, [int(b) for b in job.st["blocks"]],
                                        job.run.s6.extraction_batch, job.run.device, job.run.precision)
    return tokens


def _load_encoder(job: Job, model: str) -> Any:
    from dinoexplora_pilot.probe import tensor_sha256
    from dinoexplora_pilot.v2 import stage05_probe

    spec = job.source["encoders"][model]
    encoder = stage05_probe.encoder_for(job.run, spec["encoder"])
    require(tensor_sha256(encoder) == spec["state"], f"{model}: unexpected evaluated backbone state")
    return encoder


def _load_h0(job: Job, model: str) -> Any:
    from dinoexplora_pilot.pilot import load_head

    fit = job.source["fits"][model]
    head = load_head(job.source["folder"] / "evaluation" / model / "head.pt", fit["head_state"], fit["plan"])
    return head.to(job.run.device)


class FeatureContext:
    """The per-frame arrays every pair needs (validity, donors, cells, strata, derangement, panels).

    .. code-block:: python

        fc = FeatureContext(job)
    """

    def __init__(self, job: Job) -> None:
        f = job.base.frames["clean"]
        self.n = len(f)
        self.angle = f.nominal_alpha_mrad.to_numpy(np.int64)
        self.depth = f.depth_A.to_numpy(np.int64)
        self.valid = {"nominal_clean": token_validity(f.semiangle_effective_mrad.to_numpy())}
        self.valid["nominal_count_r1"] = self.valid["nominal_count_r2"] = self.valid["nominal_clean"]
        for role in PHYSICAL_ROLES:
            self.valid[f"{role}_clean"] = token_validity(job.base.frames[role].semiangle_effective_mrad.to_numpy())
        for label, k, axis in job.shifts:
            self.valid[label] = np.broadcast_to(~rep.padded_tokens(k, axis), (self.n, rep.N_TOKENS)).copy()
        self.valid["shuffled"] = np.ones((self.n, rep.N_TOKENS), bool)
        self.donor = job.base.donor_index
        self.cell = rep.cell_members(self.angle, self.depth)
        self.sigma = token_derangement(job)
        self.perm = block_permutation(job)
        refs = job.base.references["clean"]
        rc = refs[["row", "col"]].to_numpy(np.float64)
        tags = np.array(dg.TAGS)[job.tags["clean"]]
        self.strata = np.stack([rep.token_strata(rc[sl], tags[sl], self.valid["nominal_clean"][i])
                                for i, sl in enumerate(split_frames(refs.frame_index.to_numpy(), self.n))])
        depth = int(job.st["features"]["panel_depth_A"])
        self.panel = np.flatnonzero(self.depth == depth)
        self.grid_cell = np.flatnonzero((self.depth == depth) & (self.angle == int(job.st["features"]["token_panel"]
                                                                                   ["angle"])))
        require(len(self.panel) == 21 and len(self.grid_cell) == 7, "panel cells are incomplete")


def pair_rows(job: Job, fc: FeatureContext, model: str, spec: Mapping[str, Any], q: Mapping[int, Any],
              t: Mapping[int, Any], blank: Mapping[int, Any], means: Mapping[int, Any], cell_of: np.ndarray
              ) -> tuple[list[pd.DataFrame], list[pd.DataFrame]]:
    """Frame aggregates and panel token rows of one pair at every block.

    .. code-block:: python

        frames, panel = pair_rows(job, fc, "original", spec, tok_q, tok_t, blank, means, cell_of)
    """
    import torch

    corr = rep.correspondence(spec["corr"], spec["k"], spec["axis"], fc.perm)
    frames, panel = [], []
    for b in job.st["blocks"]:
        b = int(b)
        mean_tok = means[b][torch.as_tensor(cell_of, device=means[b].device)]
        stats = rep.pair_stats(q[b], t[b], corr, fc.valid[spec["query"]], fc.valid[spec["target"]], fc.donor,
                               fc.cell, fc.sigma, blank[b][0], mean_tok, int(job.st["features"]["frame_chunk"]))
        agg = rep.frame_aggregates(stats, fc.strata)
        for j, stratum in enumerate(rep.STRATA):
            frames.append(pd.DataFrame({"encoder": model, "block": b, "pair": spec["pair"],
                                        "frame_index": np.arange(fc.n, dtype=np.int16), "stratum": stratum,
                                        "n_tokens": agg["n_tokens"][:, j].astype(np.int16),
                                        **{k: agg[k][:, j].astype(np.float32) for k in rep.PAIR_STATS}}))
        idx = fc.panel
        panel.append(pd.DataFrame({"encoder": model, "block": b, "pair": spec["pair"],
                                   "frame_index": np.repeat(idx, rep.N_TOKENS).astype(np.int16),
                                   "token": np.tile(np.arange(rep.N_TOKENS), len(idx)).astype(np.int16),
                                   "stratum_code": fc.strata[idx].ravel(), "valid": stats["valid"][idx].ravel() > 0,
                                   **{k: stats[k][idx].ravel() for k in rep.PAIR_STATS}}))
    return frames, panel


def encoder_pass(job: Job, model: str, fc: FeatureContext, means_in: Any, cell_of: np.ndarray
                 ) -> tuple[list[Path], dict[str, Any]]:
    """Pass 2 for one encoder (module docstring); returns its files and its parity and translation records.

    .. code-block:: python

        paths, record = encoder_pass(job, "original", fc, means, cell_of)
    """
    import torch

    from dinoexplora_pilot.v2 import stage05_probe
    from dinoexplora_pilot.v2.ssl_qa import shuffle_blocks
    from dinoexplora_pilot.v3.stage01 import heatmaps

    st, base = job.st, job.base
    folder = job.roots.guard(job.out / "encoders" / model)
    (folder / "translation").mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    encoder, head = _load_encoder(job, model), _load_h0(job, model)
    thr = job.s.threshold
    clean_f = base.frames["clean"]
    alphas = clean_f.semiangle_effective_mrad.to_numpy(np.float64)
    ids = clean_f.logical_id.tolist()
    paths: list[Path] = []
    record: dict[str, Any] = {"model": model}

    # Replay parity of H0 (block 2 of the multi-block extraction) on clean and nominal counted frames.
    tok: dict[str, dict[int, Any]] = {}
    maps0 = None
    parity = []
    for view, cond in (("nominal_clean", "clean"), ("nominal_count_r1", "nominal_counted")):
        tok[view] = extract(job, encoder, job.views[view])
        maps = heatmaps(job.run, head, tok[view][2])
        table, slices = load_candidates(base.snapshot / "evidence" / model / cond / "candidates.parquet", ids)
        expected = found_arrays(table, slices)
        ok = job.map(_parity, [(maps[i], float(alphas[i]), expected[i]) for i in range(len(ids))])
        parity.append({"model": model, "condition": cond, "frames": len(ids), "frames_equal": int(sum(ok)),
                       "status": "PASS" if all(ok) else "FAIL"})
        if view == "nominal_clean":
            maps0 = maps
    record["parity"] = parity
    log(f"{model}: replay parity {[p['frames_equal'] for p in parity]} / {len(ids)}")
    if model == "original":
        job.cache["original_clean"] = {b: v.clone() for b, v in tok["nominal_clean"].items()}
    require(all(p["status"] == "PASS" for p in parity), f"{model}: replay parity failed")

    # Training-defined offsets of H0.
    train = job.run.frames["train"]
    tr_maps = heatmaps(job.run, head, stage05_probe.extract(job.run, encoder, job.run.images["train"]))
    counts = np.sum(job.map(_train_offsets, [(tr_maps[i], float(a), thr) for i, a in
                                             enumerate(train.alpha_eff_mrad.to_numpy(np.float64))]), axis=0)
    del tr_maps
    top16 = rep.top_offsets(counts, int(st["patch"]["top_k"]))
    write_csv(folder / "train_offsets.csv", pd.DataFrame({"offset_id": np.arange(rep.N_TOKENS), "count": counts,
                                                          "top16": np.isin(np.arange(rep.N_TOKENS), top16)}),
              job.roots)
    paths.append(folder / "train_offsets.csv")
    record["top16"] = top16.tolist()

    # Controls of the feature pairs: the zero-intensity input and the mean training inputs of the cells.
    blank = extract(job, encoder, torch.zeros_like(job.views["nominal_clean"][:1]) + shift_fill()[None, :, None, None])
    means = extract(job, encoder, means_in)
    original = job.cache.get("original_clean")
    if model != "original" and original is None:
        original = extract(job, _load_encoder(job, "original"), job.views["nominal_clean"])
        job.cache["original_clean"] = original

    # Query views and the token statistics of the clean view.
    tok["defocus_p_B_clean"] = extract(job, encoder, job.views["defocus_p_B_clean"])
    stats_rows = []
    for b in st["blocks"]:
        ts = rep.token_stats(tok["nominal_clean"][int(b)], fc.valid["nominal_clean"],
                             None if model == "original" else original[int(b)])
        stats_rows.append(pd.DataFrame({"encoder": model, "block": int(b), "frame_index": np.arange(fc.n), **ts}))
    write_parquet(folder / "token_stats.parquet", pd.concat(stats_rows, ignore_index=True), job.roots)
    paths.append(folder / "token_stats.parquet")

    specs = pair_specs(st["translation"]["shifts_px"])
    frame_parts, panel_parts = [], []
    grids: dict[int, dict[str, np.ndarray]] = {}
    saved_blocks = [int(b) for m, b in st["features"]["token_panel"]["saved"] if m == model]

    def keep_grid(view: str, t: Mapping[int, Any]) -> None:
        for b in saved_blocks:
            grids.setdefault(b, {})[view] = t[b][torch.as_tensor(fc.grid_cell)].cpu().numpy()

    def run_pairs(target: str, t: Mapping[int, Any]) -> None:
        keep_grid(target, t)
        for spec in specs:
            if spec["target"] == target:
                f, p = pair_rows(job, fc, model, spec, tok[spec["query"]], t, blank, means, cell_of)
                frame_parts.extend(f)
                panel_parts.extend(p)

    for view in QUERY_VIEWS:
        keep_grid(view, tok[view])
    for target in ("nominal_clean", "nominal_count_r1", "defocus_p_B_clean"):
        run_pairs(target, tok[target])
    for target in ("defocus_m_C_clean", "astig_D_clean", "alpha105_E_clean", "nominal_count_r2"):
        run_pairs(target, extract(job, encoder, job.views[target]))
    run_pairs("shuffled", extract(job, encoder, shuffle_blocks(job.views["nominal_clean"], fc.perm)))

    # Translations: the baseline on the common support, then every shifted view (heatmap and features).
    shifts = support_shifts(st)
    base_found = job.map(_baseline, [(maps0[i], float(alphas[i]), shifts) for i in range(fc.n)])
    write_parquet(folder / "translation" / "base.parquet", candidate_table(base_found), job.roots)
    paths.append(folder / "translation" / "base.parquet")
    first_k = int(st["translation"]["first_k"])
    traced = [f[f[:, 2] >= thr][:first_k, :2] for f in base_found]
    response = []
    fill = shift_fill()
    for label, k, axis in job.shifts:
        x = rep.shift_tensor(job.views["nominal_clean"], k, axis, fill)
        tk = extract(job, encoder, x)
        hk = heatmaps(job.run, head, tk[2])
        tasks = [{"h0": maps0[i], "hk": hk[i], "alpha": float(alphas[i]), "shifts": shifts, "k": k, "axis": axis,
                  "threshold": thr, "base": traced[i], "radius": float(st["translation"]["follow_px"])}
                 for i in range(fc.n)]
        res = job.map(_translate, tasks, chunksize=4)
        del hk
        write_parquet(folder / "translation" / f"{label}.parquet", candidate_table([r["found"] for r in res]),
                      job.roots)
        paths.append(folder / "translation" / f"{label}.parquet")
        response.append(pd.DataFrame({"model": model, "shift": label, "k": k, "axis": axis,
                                      "frame_index": np.arange(fc.n),
                                      **{c: [r[c] for r in res] for c in ("corr_follow", "corr_stay", "traced",
                                                                          "follows", "stays", "other")}}))
        run_pairs(label, tk)
        del tk
    write_csv(folder / "translation" / "response.csv", pd.concat(response, ignore_index=True), job.roots)
    paths.append(folder / "translation" / "response.csv")

    frames = pd.concat(frame_parts, ignore_index=True).astype({"encoder": "category", "pair": "category",
                                                               "stratum": "category", "block": np.int8})
    write_parquet(folder / "feature_frames.parquet", frames, job.roots)
    panel = pd.concat(panel_parts, ignore_index=True).astype({"encoder": "category", "pair": "category",
                                                              "block": np.int8})
    write_parquet(folder / "panel_tokens.parquet", panel, job.roots)
    paths += [folder / "feature_frames.parquet", folder / "panel_tokens.parquet"]
    for b, views in grids.items():
        path = job.roots.guard(folder / f"panel_grids_b{b:02d}.npz")
        cell = fc.grid_cell
        np.savez(path, frame_index=cell, blank=blank[b][0].cpu().numpy(),
                 mean=means[b][int(cell_of[cell[0]])].cpu().numpy(), **views)
        paths.append(path)
    tok.clear()
    del encoder, head
    torch.cuda.empty_cache()
    record["seconds"] = time.monotonic() - t0
    record["identity_s_match_min"] = float(frames[(frames.pair == "identity") & (frames.stratum == "all")]
                                           .s_match.min())
    log(f"{model}: encoder pass in {record['seconds']:.0f} s")
    return paths, record


# ---------------------------------------------------------------------------------------------------------------------
# Pass 3: archived V2 layer heads (original encoder)
# ---------------------------------------------------------------------------------------------------------------------


def layer_pass(job: Job) -> tuple[list[Path], list[dict[str, Any]]]:
    """V2 Stage 2's affine heads on blocks 2/5/8/11 of the original encoder on six conditions, with identities.

    .. code-block:: python

        paths, identity_rows = layer_pass(job)
    """
    import torch

    from dinoexplora_pilot.detection import candidates
    from dinoexplora_pilot.pilot import load_head
    from dinoexplora_pilot.probe import tensor_sha256
    from dinoexplora_pilot.v3.stage01 import heatmaps

    lh, base = job.st["layer_heads"], job.base
    snap = Path(lh["snapshot"])
    folder = job.roots.guard(job.out / "layers")
    folder.mkdir(parents=True, exist_ok=True)
    encoder = _load_encoder(job, "original")
    heads = {int(h["block"]): load_head(snap / h["path"], h["state_sha256"], lh["protocol_sha256"]).to(job.run.device)
             for h in lh["heads"]}
    paths_of = {int(h["block"]): h["path"] for h in lh["heads"]}
    rows: list[dict[str, Any]] = []
    paths: list[Path] = []
    cache = Path(lh["feature_cache"])
    meta = read_json(cache / "meta.json")
    record = meta["record"]
    require(meta["cache_key"] == lh["feature_cache_key"], "V2 feature cache key differs")
    require(record["encoder"]["state_sha256"] == tensor_sha256(encoder), "V2 cache holds another encoder state")
    files = {(f["split"], int(f["block"])): f for f in meta["files"]}
    ids = base.frames["clean"].logical_id.tolist()
    from dinoexplora_pilot.v2.common import fingerprint as v2_fingerprint

    require(record["frames"]["validation"]["order_sha256"] == v2_fingerprint(ids), "V2 cache frame order differs")
    for cond in job.st["conditions"]:
        f = base.frames[cond]
        alphas = f.semiangle_effective_mrad.to_numpy(np.float64)
        tok = extract(job, encoder, job.inputs.conditions[cond].images)
        for b, head in heads.items():
            if cond == "clean":
                entry = files[("validation", b)]
                require(sha256_file(cache / entry["file"]) == entry["sha256"], f"V2 cache block {b} file changed")
                v2 = np.load(cache / entry["file"], mmap_mode="r")
                mine = tok[b].cpu().numpy()
                diff = float(np.abs(mine - v2).max())
                bitwise = sum(np.array_equal(mine[i], v2[i]) for i in range(len(mine)))
                rows.append({"check": f"block {b} tokens equal the V2 feature cache (clean, 525 frames)",
                             "block": b, "value": diff, "detail": f"bitwise equal frames {bitwise}/{len(mine)}",
                             "ok": diff <= 1e-4})
                del v2, mine
            maps = heatmaps(job.run, head, tok[b])
            found = job.map(_decode, [(maps[i], float(alphas[i])) for i in range(len(f))])
            sub = job.roots.guard(folder / f"b{b:02d}")
            sub.mkdir(parents=True, exist_ok=True)
            write_parquet(sub / f"{cond}.parquet", candidate_table(found), job.roots)
            paths.append(sub / f"{cond}.parquet")
            if cond == "clean" and b == 2:
                export = snap / lh["export_b02"]
                table, slices = load_candidates(export / "candidates.parquet", ids, key="frame_id")
                exp = found_arrays(table, slices)
                equal = sum(len(a) == len(e) and np.array_equal(a[:, :2], e[:, :2])
                            and np.array_equal(a[:, 2].astype(np.float32), e[:, 2].astype(np.float32))
                            for a, e in zip(found, exp, strict=True))
                rows.append({"check": "block 2 head candidates equal the V2 export (clean)", "block": 2,
                             "value": float(equal), "detail": f"{equal}/{len(found)} frames",
                             "ok": equal == len(found)})
            del maps
        del tok
        torch.cuda.empty_cache()
        log(f"layers: {cond} decoded for blocks {sorted(heads)}")
    # Mean training heatmaps per (angle, depth) cell, decoded once per effective geometry met in the evaluation.
    train = job.run.frames["train"]
    tr_tok = extract(job, encoder, job.run.images["train"])
    keys = sorted({(int(a), int(d), float(e)) for fr in base.frames.values()
                   for a, d, e in zip(fr.nominal_alpha_mrad, fr.depth_A, fr.semiangle_effective_mrad, strict=True)})
    for b, head in heads.items():
        maps = heatmaps(job.run, head, tr_tok[b])
        global_mean = maps.mean(axis=0, dtype=np.float64).astype(np.float32)
        v2_mean = np.load(snap / paths_of[b].replace(".pt", "_mean_map.npy"))
        rows.append({"check": f"block {b} head: mean training heatmap equals V2's saved mean map", "block": b,
                     "value": float(np.abs(global_mean - v2_mean).max()), "detail": "max |diff| over 256 x 256",
                     "ok": bool(np.abs(global_mean - v2_mean).max() <= 1e-5)})
        cells, means = [], []
        for (a, d), idx in train.groupby(["nominal_alpha_mrad", "depth_A"]).indices.items():
            cells.append((int(a), int(d)))
            means.append(maps[idx].mean(axis=0, dtype=np.float64).astype(np.float32))
        del maps
        by_cell = dict(zip(cells, means, strict=True))
        parts = []
        for a, d, e in keys:
            found = candidates(by_cell[(a, d)], _mask(e))
            parts.append(pd.DataFrame({"nominal_alpha_mrad": a, "depth_A": d, "alpha_eff_mrad": e,
                                       "rank": np.arange(len(found), dtype=np.int32),
                                       "row": found[:, 0].astype(np.int16), "col": found[:, 1].astype(np.int16),
                                       "score": found[:, 2].astype(np.float32)}))
        sub = folder / f"b{b:02d}"
        write_parquet(sub / "mean_map_candidates.parquet", pd.concat(parts, ignore_index=True), job.roots)
        np.savez_compressed(job.roots.guard(sub / "mean_maps.npz"), cells=np.array(cells), maps=np.stack(means))
        paths += [sub / "mean_map_candidates.parquet", sub / "mean_maps.npz"]
    del tr_tok, encoder, heads
    torch.cuda.empty_cache()
    return paths, rows


# ---------------------------------------------------------------------------------------------------------------------
# Pass 4: sub-patch offsets and token-boundary recall (CPU, saved evidence)
# ---------------------------------------------------------------------------------------------------------------------


@lru_cache(maxsize=16)
def _eligible_offsets(alpha: float) -> np.ndarray:
    return np.bincount(rep.offset_ids(np.argwhere(_mask(float(alpha)))), minlength=rep.N_TOKENS)


def tp_distances(matches: Path, ids: Sequence[str], refs: pd.DataFrame) -> np.ndarray:
    """Per reference (in ``refs`` order): its Stage 1A operating-point match distance in pixels, ``NaN`` if unmatched.

    .. code-block:: python

        d = tp_distances(snap / "evidence/original/clean/matches.parquet", ids, base.references["clean"])
    """
    m = pd.read_parquet(matches, columns=["protocol", "logical_id", "ordinal", "distance", "unit"])
    m = m[m.protocol == "op_px2"]
    require(set(m.unit.astype(str)) <= {"px"}, f"{matches}: operating-point distances not in pixels")
    position = {f: i for i, f in enumerate(ids)}
    key = pd.MultiIndex.from_arrays([m.logical_id.astype(str).map(position).to_numpy(np.int64),
                                     m.ordinal.to_numpy(np.int64)])
    where = pd.MultiIndex.from_arrays([refs.frame_index.to_numpy(np.int64), refs.ordinal.to_numpy(np.int64)])
    loc = where.get_indexer(key)
    require(bool((loc >= 0).all()) and len(np.unique(loc)) == len(loc), f"{matches}: unmatched reference keys")
    out = np.full(len(refs), np.nan)
    out[loc] = m.distance.to_numpy(np.float64)
    return out


def offsets_pass(job: Job) -> list[Path]:
    """``patch_offsets.csv``, ``patch_offset_shares.csv`` and ``boundary_recall.csv`` (module docstring, pass 4).

    .. code-block:: python

        paths = offsets_pass(job)
    """
    st, base = job.st, job.base
    angles = [int(a) for a in st["angles"]]
    n_fam = len(base.families)
    first_k = int(st["patch"]["first_k"])
    m = base.multiplicity
    nd = base.weights.shape[0] - 1
    tasks = []
    for model in st["models"]:
        for cond in st["conditions"]:
            f = base.frames[cond]
            ev = base.snapshot / "evidence" / model / cond
            tasks.append({"model": model, "condition": cond, "ids": f.logical_id.tolist(), "frames": frame_arrays(f),
                          "candidates": ev / "candidates.parquet", "matches": ev / "matches.parquet",
                          "n_families": n_fam, "angles": angles, "first_k": first_k})
    results = job.map(_offset_counts, tasks, chunksize=1)
    count_rows, share_rows = [], []
    boundary = rep.boundary_offsets()
    v2_top = np.zeros(rep.N_TOKENS, bool)
    v2_top[np.asarray(st["patch"]["v2_top16"], dtype=np.int64)] = True
    own_top = {}
    for model in st["models"]:
        t = pd.read_csv(job.out / "encoders" / model / "train_offsets.csv")
        own_top[model] = t.top16.to_numpy(bool)

    def add(model: str, cond: str, kind: str, c: np.ndarray, uniform: np.ndarray | None) -> None:
        # c: (families, angles, 256) counts; rows per angle and all angles.
        for j, a in enumerate(["all", *map(str, angles)]):
            x = c.sum(axis=1) if a == "all" else c[:, j - 1]
            total = x.sum(axis=1).astype(np.float64)
            count_rows.append(pd.DataFrame({"model": model, "condition": cond, "angle": a, "kind": kind,
                                            "offset_id": np.arange(rep.N_TOKENS), "count": x.sum(axis=0)}))
            for name, sel in (("boundary", boundary), ("top16_train", own_top.get(model)), ("top16_v2", v2_top)):
                if sel is None:
                    continue
                d = metrics.ratio_draws(x[:, sel].sum(axis=1), total, m)
                expected = float(uniform[j][sel].sum() / uniform[j].sum()) if uniform is not None else float("nan")
                share_rows.append({"model": model, "condition": cond, "angle": a, "kind": kind, "offsets": name,
                                   "total": int(total.sum()), "uniform_share": expected,
                                   **interval(d, nd)})

    # Eligible pixels and references (model independent) per angle, then each partition's candidate kinds.
    for cond in st["conditions"]:
        f = base.frames[cond]
        fa = frame_arrays(f)
        frame_angle = np.searchsorted(angles, fa["angle"])
        elig = np.zeros((n_fam, len(angles), rep.N_TOKENS), np.int64)
        for i in range(len(f)):
            elig[fa["family"][i], frame_angle[i]] += _eligible_offsets(float(fa["alpha"][i]))
        uniform = [elig.sum(axis=(0, 1))] + [elig[:, j].sum(axis=0) for j in range(len(angles))]
        refs = base.references[cond]
        fr = refs.frame_index.to_numpy()
        rc = rep.nearest_pixel(refs[["row", "col"]].to_numpy())
        rcount = np.zeros_like(elig)
        np.add.at(rcount, (fa["family"][fr], frame_angle[fr], rep.offset_ids(rc)), 1)
        add("-", cond, "eligible_pixels", elig, uniform)
        add("-", cond, "references", rcount, uniform)
        for r in results:
            if r["condition"] == cond:
                for kind, c in r["counts"].items():
                    add(r["model"], cond, kind, c, uniform)
    counts = pd.concat(count_rows, ignore_index=True)
    shares = pd.DataFrame(share_rows)

    # Recall (Stage 2A categories) and TP distance (Stage 1A operating-point matches) by the reference's distance to
    # the nearest token boundary.
    edges = [float(e) for e in st["patch"]["boundary_bins_px"]]
    vis = pd.read_parquet(job.a2 / "visibility.parquet", columns=["condition", "frame_index", "ordinal",
                                                                    "patch_edge_px"])
    cats = pd.read_parquet(job.a2 / "failure_categories.parquet")
    rows = []
    for cond in st["conditions"]:
        refs = base.references[cond]
        fa = frame_arrays(base.frames[cond])
        v = vis[vis.condition == cond]
        edge = v.patch_edge_px.to_numpy(np.float64)
        bins = np.clip(np.searchsorted(edges, edge, side="left") - 1, 0, len(edges) - 2)
        bins[edge <= edges[0]] = 0
        fam = fa["family"][refs.frame_index.to_numpy()]
        ang = fa["angle"][refs.frame_index.to_numpy()]
        ids = base.frames[cond].logical_id.tolist()
        for (model, source), g in cats[cats.condition == cond].groupby(["model", "source"], observed=True):
            require(np.array_equal(g.frame_index.to_numpy(), refs.frame_index.to_numpy())
                    and np.array_equal(g.ordinal.to_numpy(), refs.ordinal.to_numpy()),
                    f"{cond}/{model}/{source}: Stage 2A categories out of reference order")
            hit = g.category.to_numpy() == dg.CATEGORIES.index("matched")
            dist = (tp_distances(base.snapshot / "evidence" / model / cond / "matches.parquet", ids, refs)
                    if source == "own" else np.full(len(refs), np.nan))
            require(source != "own" or np.array_equal(np.isfinite(dist), hit),
                    f"{cond}/{model}: Stage 1A matches differ from the Stage 2A 'matched' category")
            for j in range(len(edges) - 1):
                for a in ["all", *map(str, angles)]:
                    sel = (bins == j) & (np.ones(len(bins), bool) if a == "all" else ang == int(a))
                    d = metrics.ratio_draws(np.bincount(fam[sel & hit], minlength=n_fam),
                                            np.bincount(fam[sel], minlength=n_fam), m)
                    tp = dist[sel & hit]
                    rows.append({"model": model, "source": source, "condition": cond, "angle": a,
                                 "boundary_bin": f"({edges[j]:g}, {edges[j + 1]:g}]" if j else
                                 f"[{edges[0]:g}, {edges[1]:g}]", "references": int(sel.sum()), **interval(d, nd),
                                 "tp_distance_median_px": float(np.median(tp)) if len(tp) and source == "own"
                                 else float("nan"),
                                 "tp_distance_mean_px": float(np.mean(tp)) if len(tp) and source == "own"
                                 else float("nan")})
    paths = [job.out / "patch_offsets.csv", job.out / "patch_offset_shares.csv", job.out / "boundary_recall.csv"]
    write_csv(paths[0], counts, job.roots)
    write_csv(paths[1], shares, job.roots)
    write_csv(paths[2], pd.DataFrame(rows), job.roots)
    return paths


# ---------------------------------------------------------------------------------------------------------------------
# Pass 5: scoring (CPU)
# ---------------------------------------------------------------------------------------------------------------------


def scoring_tasks(job: Job) -> list[dict[str, Any]]:
    """Every light-metric task: layer heads (own, donor, mean map) per condition and translations per model.

    .. code-block:: python

        tasks = scoring_tasks(job)
    """
    st, base = job.st, job.base
    common = {"settings": job.s, "multiplicity": base.multiplicity, "n_families": len(base.families),
              "angles": [int(a) for a in st["angles"]], "donor_index": base.donor_index}
    tasks = []
    for b in st["blocks"]:
        sub = job.out / "layers" / f"b{int(b):02d}"
        for cond in st["conditions"]:
            f = base.frames[cond]
            ref = base.snapshot / "evidence" / "references" / f"{cond}.parquet"
            for kind, cand in (("layer_head", sub / f"{cond}.parquet"), ("layer_wrong", sub / f"{cond}.parquet"),
                               ("layer_mean", sub / "mean_map_candidates.parquet")):
                tasks.append({**common, "kind": kind, "label": f"{kind}__b{int(b):02d}__{cond}", "candidates": cand,
                              "frames": frame_arrays(f), "references": ref, "tags": job.tags[cond]})
    f = base.frames["clean"]
    refs = base.references["clean"]
    keep = np.zeros(len(refs), bool)
    alphas = f.semiangle_effective_mrad.to_numpy(np.float64)
    shifts = support_shifts(st)
    rc = refs[["row", "col"]].to_numpy(np.float64)
    for i, sl in enumerate(split_frames(refs.frame_index.to_numpy(), len(f))):
        keep[sl] = rep.in_support(rc[sl], _support(float(alphas[i]), shifts))
    job.cache["support_keep"] = keep
    for model in st["models"]:
        top16 = np.flatnonzero(pd.read_csv(job.out / "encoders" / model / "train_offsets.csv").top16.to_numpy(bool))
        for label, k, axis in [("base", 0, 0), *job.shifts]:
            tasks.append({**common, "kind": "shift", "label": f"shift__{model}__{label}",
                          "candidates": job.out / "encoders" / model / "translation" / f"{label}.parquet",
                          "frames": frame_arrays(f), "keep": keep, "shift": tuple(rep.shift_vector(k, axis)),
                          "references": base.snapshot / "evidence" / "references" / "clean.parquet", "top16": top16})
    return tasks


def scoring_pass(job: Job) -> list[Path]:
    """Run every scoring task; save draws (``scoring/<label>.npz``), tag counts and translation offset counts.

    .. code-block:: python

        paths = scoring_pass(job)
    """
    tasks = scoring_tasks(job)
    log(f"scoring: {len(tasks)} tasks")
    folder = job.roots.guard(job.out / "scoring")
    folder.mkdir(parents=True, exist_ok=True)
    paths, tag_rows, offset_rows = [], [], []
    results = job.pool.imap_unordered(_score2b, tasks) if job.pool else map(_score2b, tasks)
    for r in results:
        path = job.roots.guard(folder / f"{r['label']}.npz")
        np.savez(path, **{f"{a}|{k}": v for a, d in r["draws"].items() for k, v in d.items()})
        paths.append(path)
        if "tag_counts" in r:
            tag_rows += [{"label": r["label"], **row} for row in r["tag_counts"]]
        if "offset_counts" in r:
            c = r["offset_counts"]
            offset_rows.append(pd.DataFrame({"label": r["label"], "frame_index": np.arange(len(c)),
                                             **{k: c[:, j] for j, k in enumerate(
                                                 ("tp", "fp", "tp_boundary", "fp_boundary", "tp_top16",
                                                  "fp_top16"))}}))
    tags = pd.DataFrame(tag_rows)
    tags["refs"] = tags.refs.map(json.dumps)
    tags["hits"] = tags.hits.map(json.dumps)
    write_csv(folder / "tag_counts.csv", tags.sort_values(["label", "tag", "angle"]), job.roots)
    write_parquet(folder / "shift_offsets.parquet", pd.concat(offset_rows, ignore_index=True)
                  .sort_values(["label", "frame_index"]).reset_index(drop=True), job.roots)
    return [*paths, folder / "tag_counts.csv", folder / "shift_offsets.parquet"]


# ---------------------------------------------------------------------------------------------------------------------
# Pass 6: summary tables
# ---------------------------------------------------------------------------------------------------------------------


def load_scoring(out: Path) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    """``{label: {angle: {metric: draws}}}`` of every saved scoring task.

    .. code-block:: python

        d = load_scoring(out)["layer_head__b02__clean"]["4"]["irap_px2"]
    """
    out_d: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    for path in sorted((out / "scoring").glob("*.npz")):
        with np.load(path) as z:
            d: dict[str, dict[str, np.ndarray]] = {}
            for key in z.files:
                a, metric = key.split("|", 1)
                d.setdefault(a, {})[metric] = z[key]
        out_d[path.stem] = d
    return out_d


def layer_tables(job: Job, draws: Mapping[str, Any]) -> dict[str, pd.DataFrame]:
    """``layer_scores``, ``layer_margins`` (with later-block minus block-2 contrasts) and ``layer_recall_by_tag``.

    .. code-block:: python

        t = layer_tables(job, load_scoring(out))
    """
    st, weights = job.st, job.cfg["stage01"]["physical_weights"]
    nd = job.base.weights.shape[0] - 1
    full: dict[tuple[str, int], dict[str, Any]] = {}
    for kind in ("layer_head", "layer_wrong", "layer_mean"):
        for b in st["blocks"]:
            per = {c: draws[f"{kind}__b{int(b):02d}__{c}"] for c in st["conditions"]}
            full[(kind, int(b))] = with_composite(per, weights)
    scores, margins = [], []
    margin_draws: dict[tuple[int, str, str, str], np.ndarray] = {}
    for (kind, b), by_cond in full.items():
        for cond, by_angle in by_cond.items():
            for a, d in by_angle.items():
                for metric, v in d.items():
                    scores.append({"source": kind.removeprefix("layer_"), "block": b, "condition": cond,
                                   "angle": a, "metric": metric, **interval(v, nd)})
                if kind != "layer_head":
                    continue
                for metric in MARGIN_METRICS:
                    wrong = full[("layer_wrong", b)][cond][a][metric]
                    mean = full[("layer_mean", b)][cond][a][metric]
                    for label, ref in (("head minus wrong_frame", wrong), ("head minus mean_map", mean),
                                       ("head minus max(wrong_frame, mean_map)", np.maximum(wrong, mean))):
                        dd = d[metric] - ref
                        margins.append({"block": b, "comparison": label, "condition": cond, "angle": a,
                                        "metric": metric, **interval(dd, nd)})
                        if label.startswith("head minus max"):
                            margin_draws[(b, cond, a, metric)] = dd
    for (b, cond, a, metric), dd in margin_draws.items():
        if b != 2:
            margins.append({"block": b, "comparison": "content margin minus block 2's", "condition": cond,
                            "angle": a, "metric": metric, **interval(dd - margin_draws[(2, cond, a, metric)], nd)})
    tc = pd.read_csv(job.out / "scoring" / "tag_counts.csv")
    m = job.base.multiplicity
    rows = []
    for b in st["blocks"]:
        for cond in st["conditions"]:
            own = tc[tc.label == f"layer_head__b{int(b):02d}__{cond}"].set_index(["tag", "angle"])
            wrong = tc[tc.label == f"layer_wrong__b{int(b):02d}__{cond}"].set_index(["tag", "angle"])
            for (tag, a), r in own.iterrows():
                refs = np.array(json.loads(r.refs), dtype=np.float64)
                d_own = metrics.ratio_draws(np.array(json.loads(r.hits)), refs, m)
                w = wrong.loc[(tag, a)]
                d_w = metrics.ratio_draws(np.array(json.loads(w.hits)), refs, m)
                for label, d in (("own", d_own), ("wrong_frame", d_w), ("own minus wrong_frame", d_own - d_w)):
                    rows.append({"block": int(b), "condition": cond, "angle": str(a), "tag": tag, "source": label,
                                 "references": int(refs.sum()), **interval(d, nd)})
    return {"layer_scores": pd.DataFrame(scores), "layer_margins": pd.DataFrame(margins),
            "layer_recall_by_tag": pd.DataFrame(rows)}


def family_ratio(family: np.ndarray, num: np.ndarray, den: np.ndarray, n_families: int, m: np.ndarray, nd: int
                 ) -> dict[str, Any]:
    """Interval of the family-pooled ratio ``sum(num) / sum(den)`` of per-frame quantities.

    .. code-block:: python

        family_ratio(fa["family"], tp_boundary, tp, 7, base.multiplicity, 2000)
    """
    return interval(metrics.ratio_draws(np.bincount(family, weights=num, minlength=n_families),
                                        np.bincount(family, weights=den, minlength=n_families), m), nd)


def translation_tables(job: Job, draws: Mapping[str, Any]) -> dict[str, pd.DataFrame]:
    """``translation_scores``, ``translation_contrasts`` and ``translation_response``.

    .. code-block:: python

        t = translation_tables(job, load_scoring(out))
    """
    st = job.st
    nd = job.base.weights.shape[0] - 1
    m = job.base.multiplicity
    labels = ["base", *[s[0] for s in job.shifts]]
    scores, contrasts = [], []
    delta: dict[tuple[str, str, str, str], np.ndarray] = {}
    for model in st["models"]:
        for label in labels:
            for a, d in draws[f"shift__{model}__{label}"].items():
                for metric in TRANSLATION_METRICS:
                    scores.append({"model": model, "shift": label, "angle": a, "metric": metric,
                                   **interval(d[metric], nd)})
                    if label != "base":
                        dd = d[metric] - draws[f"shift__{model}__base"][a][metric]
                        delta[(model, label, a, metric)] = dd
                        contrasts.append({"contrast": "shift minus unshifted", "subject": model, "shift": label,
                                          "angle": a, "metric": metric, **interval(dd, nd)})
    for (model, label, a, metric), dd in list(delta.items()):
        if model != "original":
            continue
        for arm, members in ARMS.items():
            arm_d = np.mean([delta[(mm, label, a, metric)] for mm in members], axis=0)
            contrasts.append({"contrast": "shift effect, arm seed mean", "subject": arm, "shift": label, "angle": a,
                              "metric": metric, **interval(arm_d, nd)})
            contrasts.append({"contrast": "shift effect, arm minus original", "subject": arm, "shift": label,
                              "angle": a, "metric": metric, **interval(arm_d - dd, nd)})
    resp = pd.concat([pd.read_csv(job.out / "encoders" / mm / "translation" / "response.csv") for mm in st["models"]],
                     ignore_index=True)
    offs = pd.read_parquet(job.out / "scoring" / "shift_offsets.parquet")
    fa = frame_arrays(job.base.frames["clean"])
    n_fam = len(job.base.families)
    rows = []
    for model in st["models"]:
        for label in labels:
            o = offs[offs.label == f"shift__{model}__{label}"].sort_values("frame_index")
            r = resp[(resp.model == model) & (resp["shift"] == label)].sort_values("frame_index")
            for a in ["all", *map(str, st["angles"])]:
                sel = np.ones(len(fa["angle"]), bool) if a == "all" else fa["angle"] == int(a)
                fam = fa["family"][sel]

                ov = {k: o[k].to_numpy(np.float64)[sel] for k in ("tp", "fp", "tp_boundary", "fp_boundary",
                                                                  "tp_top16", "fp_top16")}
                for q, num, den in (("tp_on_boundary", ov["tp_boundary"], ov["tp"]),
                                    ("fp_on_boundary", ov["fp_boundary"], ov["fp"]),
                                    ("tp_on_top16_train", ov["tp_top16"], ov["tp"]),
                                    ("fp_on_top16_train", ov["fp_top16"], ov["fp"])):
                    rows.append({"model": model, "shift": label, "angle": a, "quantity": q,
                                 **family_ratio(fam, num, den, n_fam, m, nd)})
                if label == "base":
                    continue
                rv = {k: r[k].to_numpy(np.float64)[sel] for k in ("corr_follow", "corr_stay", "traced", "follows",
                                                                  "stays", "other")}
                for q in ("follows", "stays", "other"):
                    rows.append({"model": model, "shift": label, "angle": a, "quantity": f"share_{q}",
                                 **family_ratio(fam, rv[q], rv["traced"], n_fam, m, nd)})
                for q in ("corr_follow", "corr_stay"):
                    ok = np.isfinite(rv[q])
                    rows.append({"model": model, "shift": label, "angle": a, "quantity": f"mean_{q}",
                                 **family_ratio(fam, np.where(ok, rv[q], 0.0), ok.astype(np.float64), n_fam, m, nd)})
    return {"translation_scores": pd.DataFrame(scores), "translation_contrasts": pd.DataFrame(contrasts),
            "translation_response": pd.DataFrame(rows)}


def feature_tables(job: Job) -> dict[str, pd.DataFrame]:
    """``feature_diagnostics`` (every encoder, block, pair, angle, stratum, statistic), ``feature_contrasts`` (SSL
    arms minus original, physical minus Poisson) and ``feature_stats`` (token statistics of the clean view).

    .. code-block:: python

        t = feature_tables(job)
    """
    st = job.st
    nd = job.base.weights.shape[0] - 1
    m = job.base.multiplicity
    fa = frame_arrays(job.base.frames["clean"])
    n_fam = len(job.base.families)
    angles = ["all", *map(str, st["angles"])]
    sel = {a: (np.ones(len(fa["angle"]), bool) if a == "all" else fa["angle"] == int(a)) for a in angles}

    def mean_draws(v: np.ndarray, a: str) -> np.ndarray:
        ok = sel[a] & np.isfinite(v)
        return metrics.ratio_draws(np.bincount(fa["family"][ok], weights=v[ok], minlength=n_fam),
                                   np.bincount(fa["family"][ok], minlength=n_fam).astype(np.float64), m)

    frames = pd.concat([pd.read_parquet(job.out / "encoders" / mm / "feature_frames.parquet")
                        for mm in st["models"]], ignore_index=True)
    frames["encoder"] = frames.encoder.astype(str)
    frames["pair"] = frames.pair.astype(str)
    frames["stratum"] = frames.stratum.astype(str)
    diag, contrasts = [], []
    for (block, pair, stratum), g in frames.groupby(["block", "pair", "stratum"], sort=False):
        by_enc = {e: h.sort_values("frame_index") for e, h in g.groupby("encoder")}
        for a in angles:
            for stat in ("n_tokens", *rep.PAIR_STATS):
                d = {}
                for e, h in by_enc.items():
                    v = h[stat].to_numpy(np.float64)
                    d[e] = mean_draws(v, a)
                    diag.append({"encoder": e, "block": int(block), "pair": pair, "stratum": stratum, "angle": a,
                                 "statistic": stat, **interval(d[e], nd)})
                if stat not in CONTRAST_STATS or "original" not in d:
                    continue
                arm = {k: np.mean([d[x] for x in v], axis=0) for k, v in ARMS.items() if all(x in d for x in v)}
                for k, v in arm.items():
                    contrasts.append({"contrast": f"{k} minus original", "block": int(block), "pair": pair,
                                      "stratum": stratum, "angle": a, "statistic": stat,
                                      **interval(v - d["original"], nd)})
                if len(arm) == 2:
                    contrasts.append({"contrast": "physical minus poisson_only", "block": int(block), "pair": pair,
                                      "stratum": stratum, "angle": a, "statistic": stat,
                                      **interval(arm["physical"] - arm["poisson_only"], nd)})
    ts = pd.concat([pd.read_parquet(job.out / "encoders" / mm / "token_stats.parquet") for mm in st["models"]],
                   ignore_index=True)
    stats_rows = []
    for (e, block), g in ts.groupby(["encoder", "block"], sort=False):
        g = g.sort_values("frame_index")
        for a in angles:
            for stat in ("effective_rank", "local_variance", "nn_spatial", "gram_drift"):
                stats_rows.append({"encoder": e, "block": int(block), "angle": a, "statistic": stat,
                                   **interval(mean_draws(g[stat].to_numpy(np.float64), a), nd)})
    return {"feature_diagnostics": pd.DataFrame(diag), "feature_contrasts": pd.DataFrame(contrasts),
            "feature_stats": pd.DataFrame(stats_rows)}


def _pick(t: pd.DataFrame, **where: Any) -> pd.Series | None:
    sel = np.ones(len(t), bool)
    for k, v in where.items():
        sel &= (t[k] == v).to_numpy()
    rows = t[sel]
    return rows.iloc[0] if len(rows) else None


def evidence_table(tables: Mapping[str, pd.DataFrame]) -> pd.DataFrame:
    """The predeclared decision quantities of Stage 2B, read from the summary tables (the agent ranks them).

    .. code-block:: python

        evidence_table(tables)
    """
    rows = []

    def add(question: str, quantity: str, r: pd.Series | None, note: str = "") -> None:
        if r is None:
            return
        rows.append({"question": question, "quantity": quantity, "estimate": r.estimate, "low_95": r.low_95,
                     "high_95": r.high_95, "families_positive": r.get("families_positive", -1), "note": note})

    lm, fd, fc = tables["layer_margins"], tables["feature_diagnostics"], tables["feature_contrasts"]
    for b in (2, 5, 8, 11):
        for a in ("all", "4"):
            add("Q1 does any readout layer carry specimen content (archived affine heads, original encoder)?",
                f"IR-AP head - max(wrong frame, mean map), block {b}, clean, angle {a}",
                _pick(lm, block=b, comparison="head minus max(wrong_frame, mean_map)", condition="clean", angle=a,
                      metric="irap_px2"))
    for b in (2, 5, 8, 11):
        for pair in ("poisson", "optics_same_field", "counting"):
            add("Q2 do the frozen features separate structures at fixed coordinates (original)?",
                f"7-way cross-family retrieval (chance 1/7), {pair}, block {b}, 4 mrad, all tokens",
                _pick(fd, encoder="original", block=b, pair=pair, stratum="all", angle="4", statistic="xfam"))
        add("Q2 do the frozen features separate structures at fixed coordinates (original)?",
            f"within-frame top-1 retrieval (chance 1/256), poisson, block {b}, 4 mrad",
            _pick(fd, encoder="original", block=b, pair="poisson", stratum="all", angle="4", statistic="top1"))
        add("Q3 is content in the tokens beyond the position and mean-pattern controls?",
            f"content margin s_match - max(s_donor, s_mean), poisson, block {b}, 4 mrad",
            _pick(fd, encoder="original", block=b, pair="poisson", stratum="all", angle="4",
                  statistic="content_margin"))
        add("Q3 is content in the tokens beyond the position and mean-pattern controls?",
            f"position-only similarity s_blank, identity, block {b}, 4 mrad",
            _pick(fd, encoder="original", block=b, pair="identity", stratum="all", angle="4", statistic="s_blank"))
    tr = tables["translation_response"]
    for label in ("row_8", "col_8", "row_16"):
        add("Q4 do the head's maxima follow content or the token grid?", f"share of traced maxima that follow, {label}",
            _pick(tr, model="original", shift=label, angle="all", quantity="share_follows"))
        add("Q4 do the head's maxima follow content or the token grid?", f"FP on token-boundary pixels, {label}",
            _pick(tr, model="original", shift=label, angle="all", quantity="fp_on_boundary"))
    add("Q4 do the head's maxima follow content or the token grid?", "FP on token-boundary pixels, unshifted",
        _pick(tr, model="original", shift="base", angle="all", quantity="fp_on_boundary"))
    tc = tables["translation_contrasts"]
    for label in ("row_1", "row_5", "row_8", "row_16"):
        add("Q4 do the head's maxima follow content or the token grid?", f"IR-AP shift minus unshifted, {label}",
            _pick(tc, contrast="shift minus unshifted", subject="original", shift=label, angle="all",
                  metric="irap_px2"))
    for b in (2, 11):
        for k in ("physical", "poisson_only"):
            add("Q6 does SSL change the content margin against original DINO?",
                f"{k} minus original, cross-family retrieval, poisson, block {b}, 4 mrad",
                _pick(fc, contrast=f"{k} minus original", block=b, pair="poisson", stratum="all", angle="4",
                      statistic="xfam"))
    return pd.DataFrame(rows)


def summarize(job: Job, checks: Checks, records: Mapping[str, Any]) -> dict[str, Any]:
    """Pass 6: every summary table, the translation, feature and integrity checks.

    .. code-block:: python

        summary = summarize(job, checks, records)
    """
    out, st = job.out, job.st
    draws = load_scoring(out)
    tables = {**layer_tables(job, draws), **translation_tables(job, draws), **feature_tables(job)}
    for name, t in tables.items():
        write_csv(out / f"{name}.csv", t, job.roots)
    identity = pd.DataFrame(records["layer_identity"])
    cm = pd.read_csv(Path(st["layer_heads"]["snapshot"]) / st["layer_heads"]["control_metrics"])
    for b in st["blocks"]:
        v2 = cm[(cm.split == "validation") & (cm.control == "head")
                & (cm.model == f"pretrained/affine_b{int(b):02d}/e{int(st['layer_heads']['epochs']):03d}")
                & (cm.stratum == "all")].ap
        mine = float(draws[f"layer_head__b{int(b):02d}__clean"]["all"]["ap_px2"][0])
        ok = len(v2) == 1 and abs(mine - float(v2.iloc[0])) <= 1e-6
        identity = pd.concat([identity, pd.DataFrame([{"check": f"block {b} head: clean AP equals V2's control_metrics",
                                                       "block": int(b), "value": mine,
                                                       "detail": f"V2 {float(v2.iloc[0]) if len(v2) else 'missing'}",
                                                       "ok": bool(ok)}])], ignore_index=True)
    write_csv(out / "layer_identity.csv", identity, job.roots)
    n_ok = int(identity.ok.sum())
    checks.set("V3-2B-layers", "PASS" if n_ok == len(identity) else "FAIL",
               "V2 cache tokens (<= 1e-4), V2 AP (<= 1e-6), V2 mean maps (<= 1e-5), block-2 export candidates",
               f"{n_ok}/{len(identity)}", "layer_identity.csv")
    tables["evidence"] = evidence_table(tables)
    write_csv(out / "representation_evidence.csv", tables["evidence"], job.roots)

    # Translation checks: the support holds every scored reference and every shifted candidate.
    keep = job.cache.get("support_keep")
    if keep is None:
        scoring_tasks(job)
        keep = job.cache["support_keep"]
    bad = 0
    f = job.base.frames["clean"]
    alphas = f.semiangle_effective_mrad.to_numpy(np.float64)
    for model in st["models"]:
        folder = out / "encoders" / model / "translation"
        for label, k, axis in [("base", 0, 0), *job.shifts]:
            t = pd.read_parquet(folder / f"{label}.parquet")
            for i, g in t.groupby("frame_index"):
                sup = rep.shift_array(_support(float(alphas[int(i)]), support_shifts(st)), k, axis, False)
                bad += int((~sup[g.row.to_numpy(), g.col.to_numpy()]).sum())
    checks.set("V3-2B-translation", "PASS" if bad == 0 and keep.sum() > 0 else "FAIL",
               "every shifted candidate inside the shifted common support; references kept on the support",
               f"{bad} candidates outside; {int(keep.sum()):,}/{len(keep):,} clean references on the support",
               "translation_scores.csv, translation_response.csv")
    fd = tables["feature_diagnostics"]
    ident = fd[(fd.pair == "identity") & (fd.statistic == "s_match") & (fd.stratum == "all")]
    finite = bool(np.isfinite(fd[fd.statistic.isin(["s_match", "xfam", "top1"]) & (fd.stratum == "all")]
                              .estimate).all())
    ok = bool((ident.estimate - 1).abs().max() <= 1e-4) and finite and min(
        r["identity_s_match_min"] for r in records["encoders"]) > 0.999
    checks.set("V3-2B-features", "PASS" if ok else "FAIL",
               "identity pair s_match = 1; finite similarity and retrieval for every encoder, block, pair and angle",
               f"identity |s_match - 1| <= {float((ident.estimate - 1).abs().max()):.2e}; finite {finite}",
               "feature_diagnostics.csv")
    integrity(job, checks)
    return tables


def integrity(job: Job, checks: Checks) -> None:
    """Every expected file exists; feature tables have one row per (block, pair, frame, stratum) per encoder.

    .. code-block:: python

        integrity(job, checks)
    """
    st, out = job.st, job.out
    n_pairs = len(pair_specs(st["translation"]["shifts_px"]))
    n = len(job.base.frames["clean"])
    problems = []
    for model in st["models"]:
        rows = pq_rows(out / "encoders" / model / "feature_frames.parquet")
        if rows != n * n_pairs * len(st["blocks"]) * len(rep.STRATA):
            problems.append(f"{model}: {rows} feature rows")
        for label in ["base", *[s[0] for s in job.shifts]]:
            if not (out / "encoders" / model / "translation" / f"{label}.parquet").exists():
                problems.append(f"{model}: translation {label} missing")
    for b in st["blocks"]:
        for cond in st["conditions"]:
            if not (out / "layers" / f"b{int(b):02d}" / f"{cond}.parquet").exists():
                problems.append(f"layers b{b} {cond} missing")
    expected = 3 * len(st["blocks"]) * len(st["conditions"]) + len(st["models"]) * (1 + len(job.shifts))
    found = len(list((out / "scoring").glob("*.npz")))
    if found != expected:
        problems.append(f"{found}/{expected} scoring draws")
    checks.set("V3-2B-integrity", "FAIL" if problems else "PASS",
               "feature rows, translation and layer candidate files, scoring draws", "; ".join(problems) or "complete",
               "encoders/, layers/, scoring/")


def pq_rows(path: Path) -> int:
    """Row count of a Parquet file from its footer.

    .. code-block:: python

        pq_rows(out / "encoders/original/feature_frames.parquet")
    """
    import pyarrow.parquet as pq

    return pq.ParquetFile(path).metadata.num_rows


# ---------------------------------------------------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------------------------------------------------


def represent(config: Path | str, run_id: str, workers: int) -> int:
    """Run Stage 2B end to end inside one allocation; return 0 only if every engineering check passed.

    A completed step (receipt with matching plan fingerprint and file digests) is reused, so a resubmit with the
    same run ID resumes the identical registered run.

    .. code-block:: python

        status = represent("configs/pilot_v3.yaml", "job_123", 16)
    """
    cfg = load_v3_config(config)
    roots = v3_roots(cfg)
    require(run_id.startswith("job_") and run_id[4:].isdigit(), "expected run ID job_<numeric Slurm ID>")
    out = roots.guard(roots.reports / "stage_02b" / run_id)
    out.mkdir(parents=True, exist_ok=True)
    checks = Checks(out, roots)
    for check, note in (("V3-2B-fixtures", "Stage 2B, 2A and metric fixtures"),
                        ("V3-2B-inputs", "pinned identities and view pairs"),
                        ("V3-2B-preprocessing", "input chain and reference window table"),
                        ("V3-2B-replay", "H0 parity with 1A"), ("V3-2B-layers", "V2 layer-head identities"),
                        ("V3-2B-translation", "supports and shifted candidates"),
                        ("V3-2B-features", "pair statistics"), ("V3-2B-integrity", "files and rows")):
        checks.set(check, "PENDING", note, "not run")
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            summary = _execute(cfg, Path(config), roots, out, checks, workers)
            write_report(out, roots, checks, summary)
        except Exception:  # noqa: BLE001 - every failure becomes the readable failure report
            failure = traceback.format_exc()
            log(failure)
            write_report(out, roots, checks, None, failure)
            return 1
        finally:
            (out / ".lock").unlink(missing_ok=True)
    return 0 if checks.passed() else 1


def _execute(cfg: Mapping[str, Any], config: Path, roots: V3Roots, out: Path, checks: Checks, workers: int
             ) -> dict[str, Any]:
    import torch

    from dinoexplora_pilot.v3 import stage01
    from dinoexplora_pilot.v3.fixtures import run_fixtures
    from dinoexplora_pilot.v3.fixtures02 import run_stage02_fixtures
    from dinoexplora_pilot.v3.fixtures02b import run_stage02b_fixtures

    started = time.monotonic()
    st = cfg["stage02b"]
    s = dg.DiagSettings.from_config(cfg["stage02"])
    require((s.tolerance_px, s.threshold) == (cfg["stage01"]["metrics"]["tolerance_px"],
                                              cfg["stage01"]["metrics"]["operating_threshold"]),
            "Stage 2B operating point differs from Stage 1")
    require(list(st["models"]) == list(cfg["stage02"]["models"]) and list(st["conditions"]) == list(
        cfg["stage02"]["conditions"]), "Stage 2B models or conditions differ from Stage 2A")

    # 1. Fixtures come before any real-data diagnostic is read.
    fixtures = pd.concat([run_stage02b_fixtures().assign(group="stage02b"),
                          run_stage02_fixtures(s).assign(group="stage02"), run_fixtures().assign(group="metrics")],
                         ignore_index=True)
    write_csv(out / "fixtures.csv", fixtures, roots)
    n_ok = int((fixtures.status == "PASS").sum())
    checks.set("V3-2B-fixtures", "PASS" if n_ok == len(fixtures) else "FAIL", "every hand-computed fixture",
               f"{n_ok}/{len(fixtures)}", "fixtures.csv")
    require(n_ok == len(fixtures), "fixtures failed; see fixtures.csv")

    # 2. Pinned identities: the verified 1A and 2A snapshots, the V2 layer heads, the device and the plan.
    require(torch.cuda.is_available() and torch.cuda.get_device_name() == st["gpu_name"],
            f"run inside the project {st['gpu_name']} allocation (replay parity needs the 1A GPU type)")
    base = load_base(cfg)
    a2, tags, files = load_tags(cfg, base)
    lh = st["layer_heads"]
    snap = Path(lh["snapshot"])
    require(sha256_file(snap / "SHA256SUMS") == lh["sha256sums_sha256"], "V2 Stage 2 snapshot changed")
    sums = snapshot_sums(snap)
    rels = [*[h["path"] for h in lh["heads"]], *[h["path"].replace(".pt", "_mean_map.npy") for h in lh["heads"]],
            lh["control_metrics"], f"{lh['export_b02']}/candidates.parquet"]
    for rel in rels:
        files[str(pinned(snap, rel, sums))] = sums[rel]
    plan = make_plan(cfg, out.name)
    identity = fingerprint(plan)
    if (out / "plan.json").exists():
        require(fingerprint(read_json(out / "plan.json")) == identity, "saved plan differs: not an identical resume")
    else:
        write_json(out / "plan.json", plan, roots)
        write_text(out / "config_pilot_v3.yaml", config.read_text(), roots)
    context = multiprocessing.get_context("spawn")
    pool = context.Pool(workers) if workers > 1 else None
    job = Job(cfg, st, roots, out, identity, base, s, pool, tags, a2, files)
    records: dict[str, Any] = {"encoders": [], "layer_identity": []}
    try:
        gpu_steps = [f"encoder_{m}" for m in st["models"]] + ["layers"]
        need_inputs = not step_done(out, "preprocessing", identity) or not all(
            step_done(out, step, identity) for step in gpu_steps)
        if need_inputs:
            job.source = stage01.verify_source(cfg)
            job.inputs = stage01.load_inputs(cfg, job.source, torch.device("cuda"), keep_train=True)
            job.run = job.inputs.run
            require(job.inputs.dose == base.dose and job.inputs.count_seed == base.count_seed,
                    "dose or count seed differs from 1A")
            ids = base.frames["clean"].logical_id.tolist()
            require(job.run.donor_of["validation"] == {ids[i]: ids[j] for i, j in enumerate(base.donor_index)},
                    "the V2 run's wrong-frame donors differ from the frozen derangement")
            moments = build_views(job)
            write_parquet(out / "views.parquet", moments.astype({"view": "category"}), roots)
            write_json(out / "provenance.json", {
                "git": git_state(), "host": socket.gethostname(), "python": platform.python_version(),
                "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
                "slurm": {k: v for k, v in os.environ.items() if k.startswith("SLURM_")},
                "config": str(config.resolve()), "config_sha256": sha256_file(config), "plan_sha256": identity,
                "pinned_files": {**base.files, **files}, "dose": base.dose, "count_seed": base.count_seed}, roots)
            checks.set("V3-2B-inputs", "PASS",
                       "1A and 2A snapshots, V2 layer heads, donors, dose; pair identities (same structure and "
                       "depth; shared field of defocus_p_B/m_C; second count differs from the first)",
                       f"{len(base.files) + len(files)} pinned files; {moments.view.nunique()} views x "
                       f"{len(ids)} frames", "provenance.json, views.parquet")
        else:
            checks.set("V3-2B-inputs", "PASS", "pinned identities (resumed run; inputs not reloaded)",
                       f"{len(base.files) + len(files)} pinned files", "provenance.json, views.parquet")

        # 3. Preprocessing audit.
        done = step_done(out, "preprocessing", identity)
        if done is None:
            paths, info = preprocessing_pass(job)
            seal_step(out, "preprocessing", identity, paths, roots, {"info": info})
            done = step_done(out, "preprocessing", identity)
        info = done["info"]
        checks.set("V3-2B-preprocessing", "PASS" if info["ok"] else "FAIL",
                   "three identical channels (<= 1e-6), window in [0, 1], one window row per reference",
                   f"channel max |diff| {info['replication']:.1e}", "preprocessing_audit.json")

        # 4. Encoder passes, then the layer heads.
        fc = FeatureContext(job) if need_inputs else None
        means_in, cell_of = mean_inputs(job) if need_inputs else (None, None)
        parity_rows = []
        for model in st["models"]:
            step = f"encoder_{model}"
            done = step_done(out, step, identity)
            if done is None:
                paths, record = encoder_pass(job, model, fc, means_in, cell_of)
                seal_step(out, step, identity, paths, roots, {"record": record})
                done = step_done(out, step, identity)
            records["encoders"].append(done["record"])
            parity_rows += done["record"]["parity"]
        parity = pd.DataFrame(parity_rows)
        write_csv(out / "replay_parity.csv", parity, roots)
        n_pass, expected = int((parity.status == "PASS").sum()), 2 * len(st["models"])
        checks.set("V3-2B-replay", "PASS" if n_pass == expected else "FAIL",
                   f"{expected} partitions: H0 on block 2 of the 4-block extraction decodes to the 1A candidates",
                   f"{n_pass}/{expected}", "replay_parity.csv")
        done = step_done(out, "layers", identity)
        if done is None:
            paths, rows = layer_pass(job)
            seal_step(out, "layers", identity, paths, roots, {"identity": rows})
            done = step_done(out, "layers", identity)
        records["layer_identity"] = done["identity"]
        job.inputs = job.run = None
        job.views = {}
        job.cache.pop("original_clean", None)
        torch.cuda.empty_cache()

        # 5. CPU passes on the saved evidence.
        if not step_done(out, "offsets", identity):
            seal_step(out, "offsets", identity, offsets_pass(job), roots)
        if not step_done(out, "scoring", identity):
            seal_step(out, "scoring", identity, scoring_pass(job), roots)
        summary = summarize(job, checks, records)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    minutes = (time.monotonic() - started) / 60
    write_json(out / "resources.json", {
        "minutes": minutes, "workers": workers, "peak_gpu_memory_GB": torch.cuda.max_memory_allocated() / 1e9,
        "peak_host_memory_GB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
        "encoder_seconds": {r["model"]: r["seconds"] for r in records["encoders"]},
        "evidence_GB": sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e9}, roots)
    log(f"Stage 2B finished in {minutes:.1f} min")
    return summary


def write_report(out: Path, roots: V3Roots, checks: Checks, summary: Mapping[str, Any] | None,
                 failure: str = "") -> None:
    """``REPORT.md``, ``stage.json`` and ``decision.json``: engineering status first, then the key tables.

    .. code-block:: python

        write_report(out, roots, checks, summary)
    """
    lines = [f"# {TITLE}", "", f"Run `{out.name}`, written {time.strftime('%Y-%m-%d %H:%M:%S %Z')}.", "",
             "## Engineering checks", "", "| Check | Status | Expected | Observed |", "|---|---|---|---|"]
    lines += [f"| {r['id']} | {r['status']} | {r['expected']} | {r['observed']} |" for r in checks.rows.values()]
    if failure:
        lines += ["", "## Failure", "", "```", failure.strip()[-4000:], "```", "",
                  ("Expensive work stopped. Repair the cause above, then resume the same registered run with "
                   f"`sbatch slurm/v3_stage02b_represent.sbatch {out.name.removeprefix('job_')}`.")]
    engineering = "PASS" if checks.passed() and not failure else "FAIL"
    if summary is not None:
        ev = summary["evidence"]
        lines += ["", "## Predeclared decision quantities (estimate [95% family interval], families > 0)", "",
                  "| Question | Quantity | Estimate [95%] | Families > 0 |", "|---|---|---|---|"]
        for r in ev.itertuples():
            fam = f"{r.families_positive}/7" if r.families_positive >= 0 else ""
            lines.append(f"| {r.question.split(' ')[0]} | {r.quantity} | {r.estimate:+.4f} [{r.low_95:+.4f}, "
                         f"{r.high_95:+.4f}] | {fam} |")
        lines += ["", ("Retrospective, inference-only diagnostics on the seven open development families with the "
                       "development-selected encoders. Strata use the clean nominal references and Stage 2A tags "
                       "('low evidence under this diagnostic'). The optics pairs other than defocus_p_B/m_C also "
                       "change the thermal field (rho 0.95). I_ref is a potential-derived peak height. The "
                       "scientific reading stays PENDING until the agent has verified this evidence.")]
    write_json(out / "decision.json", {"stage": STAGE, "engineering": engineering, "scientific_decision": "PENDING",
                                       "reason": "diagnostic evidence; the agent verifies it, ranks the representation "
                                                 "and readout bottlenecks and proposes the Stage 2C design"}, roots)
    write_text(out / "REPORT.md", "\n".join(lines) + "\n", roots)
    write_json(out / "stage.json", {"stage": STAGE, "title": TITLE, "run_id": out.name, "engineering": engineering,
                                    "scientific_decision": "PENDING", "checks": list(checks.rows.values()),
                                    "failure": failure[-4000:] if failure else ""}, roots)
