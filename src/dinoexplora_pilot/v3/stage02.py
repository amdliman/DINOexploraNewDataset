"""V3 Stage 2A: measurement, visibility, matching, oracle and decoder diagnosis of the Stage 1A partitions.

One allocation runs four passes. Each pass is resumable through a receipt bound to the plan fingerprint:

1. **Replay** (GPU, inference only). The five primary encoders and 50-epoch block-2 heads run on the six
   conditions. Every frame's pre-NMS maxima (:func:`diagnostics.local_maxima_sites`), suppressed by V1's NMS at
   3 px, must reproduce the verified Stage 1A candidates bitwise. The removed maxima are saved with the rank of
   the candidate that removed them. Each head's mean training heatmap is the content-free prior: one per (nominal
   angle, depth) cell, averaged over the 21 training families.
2. **Measurement** (CPU, one task per stack file):
   - A7 recomputed from ``dataPots`` and checked against the label digests;
   - every model input rebuilt (clean plane, or the keyed counted realization) and checked against the replayed
     input digests;
   - the visibility proxies of every reference, and the vacuum-probe template candidates;
   - template misalignment tests;
   - the exact, rounded, rasterized and offset oracles;
   - the false-positive context of the original head, and target survival.
3. **Controls** (CPU). Light key metrics with whole-family draws, by nominal angle, for:
   - the heads, wrong-frame donors and mean maps;
   - the template and the V2 image-only FCN.

   Then the NMS decoder sweep, and the error category of every reference.
4. **Summary**: margins, failure summary, recall by factor, strength versus visibility, bottleneck evidence and the
   report.

Outputs in ``reports/v3/stage_02/job_<id>/`` (see ``REPORT.md`` there):

- ``plan.json``, ``provenance.json``, ``fixtures.csv``, ``checks.csv``, ``stage.json``, ``decision.json``,
  ``resources.json``;
- ``inputs.parquet``, ``replay_parity.csv``, ``replay/<model>/``;
- ``alignment_checks.csv``, ``misalignment.csv``, ``visibility.parquet``, ``measurement/``;
- ``oracle_limits.csv``, ``oracle_by_factor.csv``, ``decoder_sweep.csv``, ``decoder_sweep_frames.parquet``;
- ``control_scores.csv``, ``control_margins.csv``, ``controls/``;
- ``failure_categories.parquet``, ``failure_distances.parquet``, ``failure_summary.csv``, ``recall_by_factor.csv``;
- ``fp_context.csv``, ``strength_visibility.csv``, ``target_survival.csv``, ``bottleneck_evidence.csv``,
  ``REPORT.md``.

.. code-block:: python

    # on the allocated A100 (slurm/v3_stage02_diagnose.sbatch):
    diagnose("configs/pilot_v3.yaml", "job_123", workers=16)
"""

import fcntl
import hashlib
import multiprocessing
import os
import platform
import resource
import socket
import time
import traceback
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dinoexplora_pilot.v3 import diagnostics as dg
from dinoexplora_pilot.v3 import metrics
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

TITLE = "Stage 2A: measurement, visibility, matching, oracle and decoder limits of the Stage 1A partitions"
STAGE = "2A"
COMPOSITE = "physical_mean"
PHYSICAL = ("defocus_p_B", "defocus_m_C", "astig_D", "alpha105_E")
# Light metric name -> Stage 1A draw name (same definitions on the same frames).
TO_1A = {"ap_px2": "ap_px2", "irap_px2": "irap_px2__frame_balanced__linear",
         "wrecall_op_px2": "wrecall_op_px2__frame_balanced__linear", "recall_op_px2": "recall_op_px2",
         "precision_op_px2": "precision_op_px2", "fp_per_frame_op_px2": "fp_per_frame_op_px2",
         "attainable_wrecall_px2": "final_recall_px2__frame_balanced__linear"}
MARGIN_METRICS = ("ap_px2", "irap_px2", "wrecall_op_px2", "attainable_wrecall_px2")
FRAME_KEEP = ["logical_id", "view_id", "family_id", "family_index", "nominal_alpha_mrad", "semiangle_effective_mrad",
              "depth_A", "depth_index", "file_sha256", "targets_sha256", "field_sha256", "meas_key", "probe_key",
              "target_key", "probe_sum", "energy_kev", "label_sha256", "n_references", "tp_op_px2", "q0_row",
              "q0_col", "q_step_inv_A"]
# Rebuilt-input tolerance on the float64 moments (196,608 values of magnitude < 2.7: one ulp everywhere < 0.05).
INPUT_TOL = 0.1
INPUT_SIGN_SEED = 20261215
VIS_FLOAT = ("nn_px", "overlap_ratio", "r_disk_px", "I_meas", "background_meas", "contrast_meas", "snr_dose",
             "snr_realized", "template_z", "template_peak_px", "beam_px", "edge_px", "patch_edge_px")


# ---------------------------------------------------------------------------------------------------------------------
# Verified inputs
# ---------------------------------------------------------------------------------------------------------------------


def snapshot_sums(snapshot: Path) -> dict[str, str]:
    """A sealed snapshot's ``SHA256SUMS`` as ``{relative path: digest}``.

    .. code-block:: python

        sums = snapshot_sums(Path(cfg["stage02"]["base"]["snapshot"]))
    """
    lines = (snapshot / "SHA256SUMS").read_text().splitlines()
    return {line[66:].removeprefix("./"): line[:64] for line in lines if line.strip()}


def pinned(snapshot: Path, relative: str, sums: Mapping[str, str]) -> Path:
    """A snapshot file whose bytes must equal its ``SHA256SUMS`` entry.

    .. code-block:: python

        path = pinned(snap, "provenance.json", sums)
    """
    path = snapshot / relative
    require(relative in sums and sha256_file(path) == sums[relative], f"{path} differs from its snapshot SHA256SUMS")
    return path


@dataclass
class Base:
    """The verified Stage 1A frames, references, family draws, dose and wrong-frame donors.

    .. code-block:: python

        base = load_base(cfg)
    """

    snapshot: Path
    frames: dict[str, pd.DataFrame]
    references: dict[str, pd.DataFrame]
    families: list[str]
    weights: np.ndarray
    dose: float
    count_seed: int
    donor_index: np.ndarray
    files: dict[str, str]

    @property
    def multiplicity(self) -> np.ndarray:
        """The 2,001 family-resample rows followed by one indicator row per family (per-family estimates)."""
        return np.vstack([self.weights, np.eye(len(self.families))])


def load_base(cfg: Mapping[str, Any]) -> Base:
    """Read the verified Stage 1A snapshot and the frozen V2 derangement, every file pinned by digest.

    .. code-block:: python

        base = load_base(cfg)
    """
    st = cfg["stage02"]
    snap = Path(st["base"]["snapshot"])
    require(sha256_file(snap / "SHA256SUMS") == st["base"]["sha256sums_sha256"], "verified Stage 1A snapshot changed")
    sums = snapshot_sums(snap)
    files: dict[str, str] = {}

    def get(relative: str) -> Path:
        path = pinned(snap, relative, sums)
        files[str(path)] = sums[relative]
        return path

    frames = {c: pd.read_parquet(get(f"evidence/original/{c}/frames.parquet"))[FRAME_KEEP] for c in st["conditions"]}
    references = {c: pd.read_parquet(get(f"evidence/references/{c}.parquet")) for c in st["conditions"]}
    for model in st["models"]:
        for c in st["conditions"]:
            for name in ("candidates", "matches", "frames"):
                get(f"evidence/{model}/{c}/{name}.parquet")
            get(f"partitions/{model}/{c}/draws.npz")
    get("panels/panel_inputs.npz")
    prov = read_json(get("provenance.json"))
    weights_path = Path(cfg["stage01"]["source"]["reports"]) / "family_weights.npz"
    require(prov["source_files"].get(str(weights_path)) == sha256_file(weights_path), "family resamples changed")
    with np.load(weights_path) as d:
        families, weights = [str(f) for f in d["families"]], d["weights"]
    require(weights.shape == (2001, len(families)) and np.all(weights[0] == 1), "unexpected family resample matrix")
    clean = frames["clean"]
    for c, f in frames.items():
        require(f.logical_id.tolist() == clean.logical_id.tolist(), f"{c}: frame order differs from clean")
        require(np.array_equal(np.bincount(references[c].frame_index, minlength=len(f)), f.n_references),
                f"{c}: reference counts differ from the frame table")
    # The frozen V2 Stage 1 derangement (pinned by the template snapshot) gives each frame its donor family.
    tpl = Path(st["v2_exports"]["template"]["snapshot"])
    require(sha256_file(tpl / "SHA256SUMS") == st["v2_exports"]["template"]["sha256sums_sha256"],
            "V2 template snapshot changed")
    derangement = pd.read_csv(pinned(tpl, "derangement.csv", snapshot_sums(tpl)))
    donors = derangement[derangement.split == "validation"].set_index("family_id").donor_family_id.to_dict()
    cell = {(r.family_id, r.nominal_alpha_mrad, r.depth_A): i for i, r in enumerate(clean.itertuples())}
    donor = np.array([cell[(donors[r.family_id], r.nominal_alpha_mrad, r.depth_A)] for r in clean.itertuples()])
    require(all(clean.family_id.to_numpy()[donor] != clean.family_id.to_numpy()), "a donor shares its family")
    for c, f in frames.items():
        alpha = f.semiangle_effective_mrad.to_numpy()
        require(np.array_equal(alpha[donor], alpha), f"{c}: a donor has another effective semiangle")
    return Base(snap, frames, references, families, weights, float(prov["dose"]), int(prov["count_seed"]), donor,
                files)


def make_plan(cfg: Mapping[str, Any], run_id: str) -> dict[str, Any]:
    """The registered Stage 2A plan; its fingerprint binds every step receipt (identical resume only).

    .. code-block:: python

        plan = make_plan(cfg, "job_123")
    """
    st = {k: v for k, v in cfg["stage02"].items() if k != "workers"}
    package = Path(dg.__file__).resolve().parents[1]
    # Stage 2A also depends on V2's template and the stack digests, beyond the Stage 1 module set.
    code = {**_module_files(), **{n: sha256_file(package / n) for n in ("v2/controls.py", "physics.py")}}
    return {"stage": STAGE, "run_id": run_id, "settings": st, "diagnostics_version": dg.VERSION,
            "metric_spec_sha256": fingerprint(metrics.specification(cfg["stage01"]["metrics"])),
            "physical_weights": cfg["stage01"]["physical_weights"], "code": code,
            "v2_config_sha256": cfg["paths"]["v2_config_sha256"],
            "resources": {"request": "1 A100 40 GB, 32 CPUs, 2 h (shared QOS)",
                          "estimate": ("~4 min inputs (with 1,575 training frames); ~2 min replay per model "
                                       "(5); ~4 min measurement; ~8 min controls; ~3 min summary; notebook ~3 min; "
                                       "checker ~5 min: 35-50 min"),
                          "storage_estimate_GB": 0.5}}


# ---------------------------------------------------------------------------------------------------------------------
# Frame grouping and step receipts
# ---------------------------------------------------------------------------------------------------------------------


def split_frames(frame_index: np.ndarray, n: int) -> list[slice]:
    """Per-frame slices of a table sorted by frame index.

    .. code-block:: python

        split_frames(np.array([0, 0, 2]), 3)   # [slice(0, 2), slice(2, 2), slice(2, 3)]
    """
    bounds = np.searchsorted(np.asarray(frame_index), np.arange(n + 1))
    return [slice(int(bounds[i]), int(bounds[i + 1])) for i in range(n)]


def load_candidates(path: Path | str, ids: Sequence[str], key: str = "logical_id",
                    columns: Sequence[str] = ("row", "col", "score")) -> tuple[pd.DataFrame, list[slice]]:
    """A candidate table sorted by (frame order of ``ids``, rank) with a ``frame_index`` column and frame slices.

    .. code-block:: python

        table, slices = load_candidates(snap / "evidence/original/clean/candidates.parquet", ids)
    """
    table = pd.read_parquet(path, columns=[key, "rank", *columns])
    lid = table[key].astype("category")
    position = {f: i for i, f in enumerate(ids)}
    lookup = np.array([position.get(str(c), -1) for c in lid.cat.categories], dtype=np.int64)
    frame = lookup[lid.cat.codes.to_numpy()]
    require(len(frame) == 0 or frame.min() >= 0, f"{path}: candidates of a frame outside the plan")
    order = np.lexsort((table["rank"].to_numpy(), frame))
    table = table.drop(columns=[key]).iloc[order].reset_index(drop=True).assign(frame_index=frame[order])
    return table, split_frames(table.frame_index.to_numpy(), len(ids))


def found_arrays(table: pd.DataFrame, slices: Sequence[slice]) -> list[np.ndarray]:
    """Per-frame ``(row, col, score)`` float64 arrays in priority order.

    .. code-block:: python

        found = found_arrays(*load_candidates(path, ids))
    """
    rc = np.column_stack([table["row"].to_numpy(np.float64), table["col"].to_numpy(np.float64),
                          table["score"].to_numpy(np.float64)])
    return [rc[s] for s in slices]


def op_ordinals(path: Path | str, ids: Sequence[str], protocol: str = "op_px2") -> list[np.ndarray]:
    """Per-frame reference ordinals matched at the operating point by Stage 1A (one protocol).

    .. code-block:: python

        op = op_ordinals(snap / "evidence/original/clean/matches.parquet", ids)
    """
    m = pd.read_parquet(path, columns=["protocol", "logical_id", "rank", "ordinal"])
    m = m[m.protocol == protocol]
    position = {f: i for i, f in enumerate(ids)}
    frame = m.logical_id.astype(str).map(position).to_numpy(np.int64)
    order = np.argsort(frame, kind="stable")
    ordinal = m.ordinal.to_numpy(np.int64)[order]
    return [ordinal[s] for s in split_frames(frame[order], len(ids))]


def _receipt(out: Path, step: str) -> Path:
    return out / "receipts" / f"{step}.json"


def step_done(out: Path, step: str, identity: str) -> dict[str, Any] | None:
    """The step's receipt if it belongs to this plan and every listed file still has its digest.

    Raises
    ------
    ValueError
        If the receipt belongs to another plan (never mix protocols).

    .. code-block:: python

        if step_done(out, "measurement", identity): ...
    """
    path = _receipt(out, step)
    if not path.exists():
        return None
    r = read_json(path)
    require(r["plan_sha256"] == identity, f"{path}: step belongs to another plan; refusing to mix protocols")
    ok = all((out / n).exists() and sha256_file(out / n) == h for n, h in r["files"].items())
    return r if ok else None


def seal_step(out: Path, step: str, identity: str, paths: Sequence[Path], roots: V3Roots,
              extra: Mapping[str, Any] | None = None) -> None:
    """Write the step's receipt last: its presence marks the listed files complete and reusable.

    .. code-block:: python

        seal_step(out, "measurement", identity, [out / "visibility.parquet"], roots)
    """
    files = {p.relative_to(out).as_posix(): sha256_file(p) for p in paths}
    write_json(_receipt(out, step), {"plan_sha256": identity, "files": files, **dict(extra or {})}, roots)


def frame_arrays(f: pd.DataFrame) -> dict[str, np.ndarray]:
    """The per-frame arrays every worker needs (family, angle, effective semiangle, depth).

    .. code-block:: python

        fa = frame_arrays(base.frames["clean"])
    """
    return {"family": f.family_index.to_numpy(np.int64), "angle": f.nominal_alpha_mrad.to_numpy(np.int64),
            "alpha": f.semiangle_effective_mrad.to_numpy(np.float64), "depth": f.depth_A.to_numpy(np.int64)}


def angle_draws(scored: dg.Scored, n_families: int, m: np.ndarray, angles: Sequence[int]
                ) -> dict[str, dict[str, np.ndarray]]:
    """:func:`diagnostics.light_metrics` on all frames and on each nominal angle.

    .. code-block:: python

        d = angle_draws(scored, 7, base.multiplicity, (1, 2, 4))["4"]["ap_px2"]
    """
    out = {"all": dg.light_metrics(scored, n_families, m)}
    for a in angles:
        out[str(a)] = dg.light_metrics(dg.subset(scored, scored.frame_angle == a), n_families, m)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Pass 1: GPU replay (pre-NMS maxima, suppression parity, mean training maps)
# ---------------------------------------------------------------------------------------------------------------------


@lru_cache(maxsize=16)
def _mask(alpha: float) -> np.ndarray:
    from dinoexplora_pilot.probe_targets import geometric_mask

    return geometric_mask(float(alpha))


def _replay_frame(task: tuple[np.ndarray, float, np.ndarray]) -> tuple[bool, int, np.ndarray, np.ndarray]:
    """Worker: pre-NMS sites of one heatmap, 3 px suppression, bitwise parity with the Stage 1A candidates."""
    heat, alpha, expected = task
    sites = dg.local_maxima_sites(heat, _mask(alpha))
    kept, by = dg.greedy_nms(sites, 3.0)
    k = sites[kept]
    ok = (len(k) == len(expected) and np.array_equal(k[:, :2], expected[:, :2])
          and np.array_equal(k[:, 2].astype(np.float32), expected[:, 2].astype(np.float32)))
    rank = np.cumsum(kept) - 1
    return bool(ok), len(sites), sites[~kept], rank[by[~kept]]


def replay_model(model: str, run: Any, inputs: Any, source: Mapping[str, Any], base: Base, out: Path,
                 roots: V3Roots, pool: Any, conditions: Sequence[str]) -> tuple[list[dict[str, Any]], list[Path]]:
    """Replay one primary model: mean training maps, then every condition's maxima, parity and suppressed sites.

    .. code-block:: python

        rows, paths = replay_model("original", run, inputs, source, base, out, roots, pool, conditions)
    """
    import torch

    from dinoexplora_pilot.detection import candidates
    from dinoexplora_pilot.pilot import load_head
    from dinoexplora_pilot.probe import tensor_sha256
    from dinoexplora_pilot.v2 import stage05_probe
    from dinoexplora_pilot.v3.stage01 import heatmaps

    folder = roots.guard(out / "replay" / model)
    folder.mkdir(parents=True, exist_ok=True)
    spec, fit = source["encoders"][model], source["fits"][model]
    encoder = stage05_probe.encoder_for(run, spec["encoder"])
    require(tensor_sha256(encoder) == spec["state"], f"{model}: unexpected evaluated backbone state")
    head = load_head(source["folder"] / "evaluation" / model / "head.pt", fit["head_state"], fit["plan"])
    head = head.to(run.device)
    paths: list[Path] = []

    # Mean training heatmap per (nominal angle, depth) cell over the 21 training families (content-free prior).
    t0 = time.monotonic()
    train = run.frames["train"]
    grids = stage05_probe.extract(run, encoder, run.images["train"])
    maps = heatmaps(run, head, grids)
    del grids
    cells, means = [], []
    for (angle, depth), idx in train.groupby(["nominal_alpha_mrad", "depth_A"]).indices.items():
        require(len(idx) == 21, f"{model}: training cell {angle} mrad, {depth} A holds {len(idx)} frames")
        cells.append((int(angle), int(depth)))
        means.append(maps[idx].mean(axis=0, dtype=np.float64).astype(np.float32))
    del maps
    np.savez_compressed(roots.guard(folder / "mean_maps.npz"), cells=np.array(cells), maps=np.stack(means))
    paths.append(folder / "mean_maps.npz")
    by_cell = dict(zip(cells, means, strict=True))
    # Decode each mean map once per effective geometry it meets in the evaluation conditions.
    keys = sorted({(int(a), int(d), float(e)) for f in base.frames.values()
                   for a, d, e in zip(f.nominal_alpha_mrad, f.depth_A, f.semiangle_effective_mrad, strict=True)})
    parts = []
    for a, d, e in keys:
        found = candidates(by_cell[(a, d)], _mask(e))
        parts.append(pd.DataFrame({"nominal_alpha_mrad": a, "depth_A": d, "alpha_eff_mrad": e,
                                   "rank": np.arange(len(found), dtype=np.int32), "row": found[:, 0].astype(np.int16),
                                   "col": found[:, 1].astype(np.int16), "score": found[:, 2].astype(np.float32)}))
    write_parquet(folder / "mean_map_candidates.parquet", pd.concat(parts, ignore_index=True), roots)
    paths.append(folder / "mean_map_candidates.parquet")
    log(f"{model}: mean training maps ({len(cells)} cells) in {time.monotonic() - t0:.0f} s")

    rows = []
    for name in conditions:
        t0 = time.monotonic()
        cond = inputs.conditions[name]
        ids = base.frames[name].logical_id.tolist()
        grids = stage05_probe.extract(run, encoder, cond.images)
        grid_shape = tuple(grids.shape)
        maps = heatmaps(run, head, grids)
        del grids
        table, slices = load_candidates(base.snapshot / "evidence" / model / name / "candidates.parquet", ids)
        expected = found_arrays(table, slices)
        alphas = base.frames[name].semiangle_effective_mrad.to_numpy(np.float64)
        tasks = [(maps[i], float(alphas[i]), expected[i]) for i in range(len(ids))]
        results = pool.map(_replay_frame, tasks, chunksize=8) if pool else [_replay_frame(t) for t in tasks]
        sup = pd.concat([pd.DataFrame({"frame_index": np.full(len(r[2]), i, np.int16),
                                       "row": r[2][:, 0].astype(np.int16), "col": r[2][:, 1].astype(np.int16),
                                       "score": r[2][:, 2].astype(np.float32),
                                       "suppressor_rank": r[3].astype(np.int32)})
                         for i, r in enumerate(results)], ignore_index=True)
        path = folder / f"suppressed_{name}.parquet"
        write_parquet(path, sup, roots)
        paths.append(path)
        ok = sum(r[0] for r in results)
        rows.append({"model": model, "condition": name, "frames": len(ids), "frames_equal": int(ok),
                     "pre_nms_sites": int(sum(r[1] for r in results)), "kept": len(table),
                     "suppressed": len(sup), "grid_shape": str(grid_shape), "heatmap_shape": str(maps.shape),
                     "shapes_ok": bool(grid_shape[1:] == (384, 16, 16) and maps.shape[1:] == (256, 256)),
                     "status": "PASS" if ok == len(ids) and grid_shape[1:] == (384, 16, 16) else "FAIL",
                     "seconds": time.monotonic() - t0})
        log(f"{model}/{name}: {ok}/{len(ids)} frames reproduce the 1A candidates; {len(sup):,} suppressed maxima")
        del maps
    del encoder, head
    torch.cuda.empty_cache()
    write_csv(folder / "parity.csv", pd.DataFrame(rows), roots)
    paths.append(folder / "parity.csv")
    return rows, paths


@lru_cache(maxsize=2)
def _input_signs(size: int) -> np.ndarray:
    return np.random.default_rng(INPUT_SIGN_SEED).choice(np.array([-1.0, 1.0]), size)


def input_moments(x: np.ndarray) -> tuple[float, float]:
    """Float64 sum and fixed random-sign sum of a model input.

    One-ulp differences (torch's vectorized versus scalar ``log1p``) move each by less than 0.05 even if every value
    moves the same way. Another count draw, frame, depth, shift or transposition moves the signed sum by about the
    L2 norm of the change, far beyond :data:`INPUT_TOL`.

    .. code-block:: python

        total, signed = input_moments(x)
    """
    v = np.asarray(x, dtype=np.float64).ravel()
    return float(v.sum()), float(v @ _input_signs(v.size))


def input_table(inputs: Any, base: Base) -> pd.DataFrame:
    """Per condition and frame: the verified identities, the file path and the replayed model input's digest.

    Raises
    ------
    ValueError
        If the reloaded frames, label digests or references differ from the verified Stage 1A tables.

    .. code-block:: python

        table = input_table(inputs, base)
    """
    parts = []
    for name, f in base.frames.items():
        cond = inputs.conditions[name]
        g = cond.frames
        require(g.logical_id.tolist() == f.logical_id.tolist() and g.view_id.tolist() == f.view_id.tolist()
                and g.file_sha256.tolist() == f.file_sha256.tolist(), f"{name}: reloaded frames differ from 1A")
        require([cond.labels[v] for v in g.view_id] == f.label_sha256.tolist(), f"{name}: label digests differ")
        refs = base.references[name]
        reloaded = pd.concat([cond.references[v][["row", "col", "I_G"]] for v in g.view_id], ignore_index=True)
        require(np.array_equal(reloaded["row"].to_numpy(), refs["row"].to_numpy())
                and np.array_equal(reloaded["col"].to_numpy(), refs["col"].to_numpy())
                and np.array_equal(reloaded["I_G"].to_numpy(), refs["I_ref"].to_numpy()),
                f"{name}: reloaded references differ from the 1A reference table")
        x = [np.ascontiguousarray(cond.images[i].numpy()) for i in range(len(g))]
        moments = np.array([input_moments(v) for v in x])
        parts.append(f.assign(condition=name, frame_index=np.arange(len(f)), path=g.path.to_numpy(),
                              input_sha256=[hashlib.sha256(v.tobytes()).hexdigest() for v in x],
                              input_sum=moments[:, 0], input_wsum=moments[:, 1]))
    return pd.concat(parts, ignore_index=True)


# ---------------------------------------------------------------------------------------------------------------------
# Pass 2: measurement (one task per stack file)
# ---------------------------------------------------------------------------------------------------------------------


def oracle_lists(refs: np.ndarray, alpha: float, decoder: Mapping[str, Any], tolerance: float
                 ) -> dict[str, tuple[np.ndarray, float]]:
    """Every oracle candidate list of one frame with its matching tolerance, keyed ``oracle|nms|tolerance``.

    .. code-block:: python

        lists = oracle_lists(refs, 2.0, cfg["stage02"]["decoder"], 2.0)
    """
    out: dict[str, tuple[np.ndarray, float]] = {}
    tols = [float(t) for t in decoder["tolerances_px"]]
    raster3 = dg.oracle_raster(refs, alpha, 3.0)
    for t in tols:
        out[f"exact|none|{t:g}"] = (dg.oracle_exact(refs), t)
        out[f"exact_rounded|none|{t:g}"] = (dg.oracle_exact(refs, rounded=True), t)
        out[f"raster|3|{t:g}"] = (raster3, t)
        out[f"offset|3|{t:g}"] = (dg.oracle_offset(raster3, refs), t)
    for r in decoder["oracle_nms_radii_px"]:
        if float(r) != 3.0:
            out[f"raster|{float(r):g}|{tolerance:g}"] = (dg.oracle_raster(refs, alpha, float(r)), tolerance)
    return out


def misaligned(refs: np.ndarray, view: Mapping[str, Any], task: Mapping[str, Any]) -> dict[str, np.ndarray]:
    """Reference sets for the template misalignment tests of one view (``aligned`` first).

    .. code-block:: python

        sets = misaligned(refs, view, task)
    """
    mis = task["misalignment"]
    cond, i, t = view["condition"], view["frame_index"], int(view["depth_index"])
    out = {"aligned": refs, "swap": np.ascontiguousarray(refs[:, ::-1])}
    for s in mis["shifts_px"]:
        out[f"shift_row_{s}"] = refs + np.array([float(s), 0.0])
        out[f"shift_col_{s}"] = refs + np.array([0.0, float(s)])
    j = task["by_depth"].get((cond, (t + int(mis["depth_offset_index"])) % 25))
    if j is not None:
        out["wrong_depth"] = task["refs"][(cond, j)]
    out["wrong_family"] = task["donor_refs"][(cond, i)]
    if cond in PHYSICAL:
        out["nominal_view"] = task["clean_refs"][i][0]
    return out


def _measure_file(task: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Worker: every measurement of the views of one stack file (see the module docstring, pass 2)."""
    import torch

    from dinoexplora_pilot.counting import count_frame
    from dinoexplora_pilot.labels import compute_labels, view_key
    from dinoexplora_pilot.physics import array_digest
    from dinoexplora_pilot.v2.patch import key_rng
    from dinoexplora_pilot.views import preprocess

    torch.set_num_threads(1)
    s: dg.DiagSettings = task["settings"]
    v0 = task["views"][0]
    raw = dg.read_raw(v0["path"], v0["file_sha256"], v0["meas_key"], v0["probe_key"], v0["target_key"])
    targets_ok = array_digest(raw.pots) == v0["targets_sha256"]
    labels: dict[str, str] = {}
    out = []
    for view in task["views"]:
        cond, i, t = view["condition"], view["frame_index"], int(view["depth_index"])
        alpha = float(view["semiangle_effective_mrad"])
        refs, strength = task["refs"][(cond, i)], task["strength"][(cond, i)]
        plane = raw.clean(t, int(view["depth_A"]))
        if view["view_id"] not in labels:
            labels[view["view_id"]] = compute_labels(raw.target(t), raw.qx, raw.qy, view_key(view)).digest()
        counted = cond != "clean"
        # The model input exactly as Stage 1A realized it (physical_transfer_data.evaluation_images).
        image = count_frame(plane, raw.probe_sum, task["dose"],
                            key_rng("physical-transfer-evaluation", task["seed"], cond, view["logical_id"])) \
            if counted else plane
        x = preprocess(torch.from_numpy(image)).numpy()
        m = dg.measure_frame(image, plane, raw.probe, raw.probe_sum, task["dose"], counted, refs, alpha, s)
        found = m["template"]
        mis = {}
        for name, rv in misaligned(refs, view, task).items():
            ranked, _, _ = dg.light_match(found, rv, s.tolerance_px, s.threshold)
            mis[name] = (ranked >= 0, len(rv))
        oracles = {k: (f[:, 2], *dg.light_match(f, refs, tol, s.threshold))
                   for k, (f, tol) in oracle_lists(refs, alpha, task["decoder"], s.tolerance_px).items()}
        eligible = np.argwhere(_mask(alpha))
        baseline = dg.class_counts(dg.fp_classes(eligible, refs, m["z_map"], alpha, s), s)
        fp_points = task["fp"].get((cond, i))
        fp = dg.class_counts(dg.fp_classes(fp_points, refs, m["z_map"], alpha, s), s) \
            if fp_points is not None else None
        surv = None
        if cond in PHYSICAL:
            clean_refs, clean_strength = task["clean_refs"][i]
            surv = dg.survival(clean_refs, clean_strength, refs, strength, task["survival_radius"])
        total, weighted = input_moments(x)
        bitwise = hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest() == view["input_sha256"]
        checks = {"a7_ok": labels[view["view_id"]] == view["label_sha256"], "input_bitwise": bitwise,
                  "input_ok": bitwise or (abs(total - view["input_sum"]) <= INPUT_TOL
                                          and abs(weighted - view["input_wsum"]) <= INPUT_TOL),
                  "targets_ok": bool(targets_ok), "probe_sum_ok": raw.probe_sum == float(view["probe_sum"])}
        out.append({"condition": cond, "frame_index": i, "columns": m["columns"], "template": found,
                    "stats": {**m["stats"], **checks}, "misalignment": mis, "oracles": oracles, "fp": fp,
                    "baseline": baseline, "survival": surv})
    return out


def measurement_tasks(cfg: Mapping[str, Any], base: Base, table: pd.DataFrame, s: dg.DiagSettings
                      ) -> list[dict[str, Any]]:
    """One task per stack file, with every reference set and the original head's false positives it needs.

    .. code-block:: python

        tasks = measurement_tasks(cfg, base, input_table(inputs, base), s)
    """
    st = cfg["stage02"]
    n = len(base.frames["clean"])
    refs: dict[tuple[str, int], np.ndarray] = {}
    strength: dict[tuple[str, int], np.ndarray] = {}
    fp: dict[tuple[str, int], np.ndarray] = {}
    for name, r in base.references.items():
        slices = split_frames(r.frame_index.to_numpy(), n)
        rc, strength_all = r[["row", "col"]].to_numpy(np.float64), r.I_ref.to_numpy(np.float64)
        for i, sl in enumerate(slices):
            refs[(name, i)], strength[(name, i)] = rc[sl], strength_all[sl]
        ids = base.frames[name].logical_id.tolist()
        cands, cs = load_candidates(base.snapshot / "evidence" / "original" / name / "candidates.parquet", ids)
        found = found_arrays(cands, cs)
        op_rank = pd.read_parquet(base.snapshot / "evidence" / "original" / name / "matches.parquet",
                                  columns=["protocol", "logical_id", "rank"])
        op_rank = op_rank[op_rank.protocol == "op_px2"]
        matched = set(zip(op_rank.logical_id.astype(str), op_rank["rank"].astype(int), strict=True))
        for i, f in enumerate(found):
            primary = f[f[:, 2] >= s.threshold]
            keep = np.array([(ids[i], k) not in matched for k in range(len(primary))], dtype=bool)
            fp[(name, i)] = primary[keep, :2]
    clean = {i: (refs[("clean", i)], strength[("clean", i)]) for i in range(n)}
    tasks = []
    for path, group in table.groupby("path", sort=True):
        views = group.sort_values(["condition", "frame_index"]).to_dict("records")
        keys = {(v["condition"], v["frame_index"]) for v in views}
        tasks.append({"views": views, "settings": s, "dose": base.dose, "seed": base.count_seed,
                      "misalignment": st["misalignment"], "decoder": st["decoder"],
                      "survival_radius": float(st["survival_radius_px"]),
                      "by_depth": {(v["condition"], int(v["depth_index"])): v["frame_index"] for v in views},
                      "refs": {k: refs[k] for k in keys}, "strength": {k: strength[k] for k in keys},
                      "donor_refs": {k: refs[(k[0], int(base.donor_index[k[1]]))] for k in keys},
                      "clean_refs": {k[1]: clean[k[1]] for k in keys},
                      "fp": {k: fp[k] for k in keys}})
    return tasks


def ap_draws(scores: np.ndarray, tp: np.ndarray, ev_family: np.ndarray, ref_counts: np.ndarray, m: np.ndarray
             ) -> np.ndarray:
    """V2 AP (TP levels only) under family multiplicities; NaN where no reference is drawn.

    .. code-block:: python

        ap_draws(score, tp, family, counts, base.weights)
    """
    from dinoexplora_pilot.v2.metrics import LevelAP

    ap = LevelAP(scores, tp, ev_family, ref_counts, tp_levels_only=True).ap(m)
    return np.where(m @ ref_counts > 0, ap, np.nan)


def measure(cfg: Mapping[str, Any], base: Base, table: pd.DataFrame, s: dg.DiagSettings, out: Path, roots: V3Roots,
            pool: Any) -> list[Path]:
    """Pass 2: run the per-file tasks and write visibility, template, oracle, misalignment and context tables.

    .. code-block:: python

        paths = measure(cfg, base, table, s, out, roots, pool)
    """
    st = cfg["stage02"]
    n_fam = len(base.families)
    tasks = measurement_tasks(cfg, base, table, s)
    log(f"measurement: {len(tasks)} stack files, {len(table)} condition views")
    results = {}
    chunks = pool.imap_unordered(_measure_file, tasks) if pool else map(_measure_file, tasks)
    for part in chunks:
        for r in part:
            results[(r["condition"], r["frame_index"])] = r
    folder = roots.guard(out / "measurement")
    folder.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    vis_parts, frame_rows, fp_rows, surv_rows, mis_rows, oracle_rows, oracle_factor = [], [], [], [], [], [], []
    for name, f in base.frames.items():
        n = len(f)
        fa = frame_arrays(f)
        refs = base.references[name]
        rs = [results[(name, i)] for i in range(n)]
        cols = {k: np.concatenate([r["columns"][k] for r in rs]) for k in rs[0]["columns"]}
        require(len(cols["tag"]) == len(refs), f"{name}: visibility rows differ from the references")
        vis = pd.DataFrame({"condition": name, "frame_index": refs.frame_index.to_numpy(np.int16),
                            "ordinal": refs.ordinal.to_numpy(np.int16)})
        for k in VIS_FLOAT:
            vis[k] = cols[k].astype(np.float32)
        vis["aperture_pixels"] = cols["aperture_pixels"].astype(np.int16)
        vis["tag"] = cols["tag"].astype(np.int8)
        vis_parts.append(vis)
        tpl = pd.concat([pd.DataFrame({"frame_index": np.full(len(r["template"]), i, np.int16),
                                       "rank": np.arange(len(r["template"]), dtype=np.int32),
                                       "row": r["template"][:, 0].astype(np.int16),
                                       "col": r["template"][:, 1].astype(np.int16), "score": r["template"][:, 2]})
                         for i, r in enumerate(rs)], ignore_index=True)
        path = folder / f"template_{name}.parquet"
        write_parquet(path, tpl, roots)
        paths.append(path)
        for i, r in enumerate(rs):
            frame_rows.append({"condition": name, "frame_index": i, "logical_id": f.logical_id.iloc[i],
                               "nominal_alpha_mrad": int(fa["angle"][i]), "n_references": int(f.n_references.iloc[i]),
                               **{k: v for k, v in r["stats"].items()}})
            for feature in r["baseline"]:
                for k, nb in enumerate(r["baseline"][feature]):
                    fp_rows.append({"condition": name, "frame_index": i, "nominal_alpha_mrad": int(fa["angle"][i]),
                                    "feature": feature, "class": k, "n_eligible": int(nb),
                                    "n_fp": int(r["fp"][feature][k]) if r["fp"] is not None else 0})
            if r["survival"] is not None:
                surv_rows.append({"condition": name, "frame_index": i, "nominal_alpha_mrad": int(fa["angle"][i]),
                                  "depth_A": int(fa["depth"][i]), "family_index": int(fa["family"][i]),
                                  **r["survival"]})
        # Template misalignment: AP draws of each reference set, paired with the aligned set.
        score = np.concatenate([r["template"][:, 2] for r in rs])
        ev_family = np.repeat(fa["family"], [len(r["template"]) for r in rs])
        aligned = None
        for variant in rs[0]["misalignment"]:
            tp = np.concatenate([r["misalignment"][variant][0] for r in rs])
            counts = np.bincount(fa["family"], weights=[r["misalignment"][variant][1] for r in rs],
                                 minlength=n_fam).astype(np.float64)
            d = ap_draws(score, tp, ev_family, counts, base.weights)
            aligned = d if variant == "aligned" else aligned
            delta = d - aligned
            kind = variant.split("_")[0] if variant.startswith(("shift", "swap")) else variant
            summary = dg.summarize_draws(delta)
            mis_rows.append({"condition": name, "variant": variant, "kind": kind,
                             "required": kind in st["misalignment"]["required"], "ap": float(d[0]),
                             "delta_ap": summary["estimate"], "low_95": summary["low_95"],
                             "high_95": summary["high_95"], "detected": bool(summary["high_95"] < 0)})
        # Oracles: point estimates by angle; op recall of the rasterized oracles by separation.
        ref_frame = refs.frame_index.to_numpy(np.int64)
        strength = refs.I_ref.to_numpy(np.float64)
        for key in rs[0]["oracles"]:
            oracle, nms, tol = key.split("|")
            scored = dg.assemble_matches(fa["family"], fa["angle"], ref_frame, strength,
                                         [r["oracles"][key] for r in rs])
            draws = angle_draws(scored, n_fam, base.weights[:1], st["angles"])
            for angle, d in draws.items():
                oracle_rows.append({"condition": name, "oracle": oracle, "nms_px": nms, "tolerance_px": float(tol),
                                    "angle": angle, **{k: float(v[0]) for k, v in d.items()}})
            if float(tol) == s.tolerance_px:
                oracle_factor.append(factor_rows(f"{oracle}|{nms}", name, scored.op_matched, vis, fa, ref_frame,
                                                 st["factors"]))
    visibility = pd.concat(vis_parts, ignore_index=True).astype({"condition": "category"})
    write_parquet(out / "visibility.parquet", visibility, roots)
    for rel, frame in (("measurement/frames.parquet", pd.DataFrame(frame_rows)),
                       ("measurement/fp_context_frames.parquet", pd.DataFrame(fp_rows)),
                       ("measurement/survival_frames.parquet", pd.DataFrame(surv_rows))):
        write_parquet(out / rel, frame, roots)
    write_csv(out / "misalignment.csv", pd.DataFrame(mis_rows), roots)
    write_csv(out / "oracle_limits.csv", pd.DataFrame(oracle_rows), roots)
    write_csv(out / "oracle_by_factor.csv", pd.concat(oracle_factor, ignore_index=True), roots)
    return [*paths, out / "visibility.parquet", out / "measurement/frames.parquet",
            out / "measurement/fp_context_frames.parquet", out / "measurement/survival_frames.parquet",
            out / "misalignment.csv", out / "oracle_limits.csv", out / "oracle_by_factor.csv"]


def factor_rows(source: str, condition: str, hit: np.ndarray, vis: pd.DataFrame, fa: Mapping[str, np.ndarray],
                ref_frame: np.ndarray, factors: Mapping[str, Sequence[float]]) -> pd.DataFrame:
    """Share of references recovered at the operating point by nominal angle and separation bin (point estimates).

    .. code-block:: python

        factor_rows("raster|3", "clean", scored.op_matched, vis, fa, ref_frame, cfg["stage02"]["factors"])
    """
    angle = fa["angle"][ref_frame]
    rows = []
    for factor, values in (("nn_spacing_px", vis.nn_px.to_numpy()), ("overlap_ratio", vis.overlap_ratio.to_numpy())):
        bins = pd.cut(values, factors[factor], right=False)
        for a in ("all", *sorted(set(angle.tolist()))):
            keep = np.ones(len(hit), bool) if a == "all" else angle == a
            g = pd.DataFrame({"bin": bins[keep], "hit": hit[keep]}).groupby("bin", observed=False).hit
            for b, n_ref, recall in zip(g.size().index, g.size(), g.mean(), strict=True):
                rows.append({"source": source, "condition": condition, "factor": factor, "angle": str(a),
                             "bin": str(b), "n_refs": int(n_ref), "recall_op": float(recall)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# Pass 3: controls, decoder sweep and error categories
# ---------------------------------------------------------------------------------------------------------------------


def _score_source(task: Mapping[str, Any]) -> dict[str, Any]:
    """Worker: one candidate source on one condition: light metrics by angle, parity and (optionally) categories."""
    s: dg.DiagSettings = task["settings"]
    kind, name, ids, fa = task["kind"], task["condition"], task["ids"], task["frames"]
    n = len(ids)
    refs = pd.read_parquet(task["references"], columns=["frame_index", "row", "col", "I_ref"])
    ref_frame = refs.frame_index.to_numpy(np.int64)
    rs = split_frames(ref_frame, n)
    rc = refs[["row", "col"]].to_numpy(np.float64)
    ref_i = [rc[sl] for sl in rs]
    donor = task["donor_index"]
    out: dict[str, Any] = {"kind": kind, "model": task["model"], "condition": name, "radius": task.get("radius")}
    suppressed = None
    if kind in ("head", "wrong_frame", "nms"):
        table, slices = load_candidates(task["candidates"], ids, columns=("row", "col", "score", "ref_px2"))
        found = found_arrays(table, slices)
        sup_table = pd.read_parquet(task["suppressed"])
        suppressed = [sup_table.iloc[sl][["row", "col", "score"]].to_numpy(np.float64)
                      for sl in split_frames(sup_table.frame_index.to_numpy(), n)]
        if kind == "head":
            ranked = table.ref_px2.to_numpy(np.int64)
            op = op_ordinals(task["matches"], ids)
            per_frame = [(f[:, 2], ranked[sl], int(np.count_nonzero(f[:, 2] >= s.threshold)), op[i])
                         for i, (f, sl) in enumerate(zip(found, slices, strict=True))]
        elif kind == "wrong_frame":
            found = [found[j] for j in donor]
            suppressed = [suppressed[j] for j in donor]
            per_frame = [(f[:, 2], *dg.light_match(f, ref_i[i], s.tolerance_px, s.threshold))
                         for i, f in enumerate(found)]
        else:
            # The NMS sweep: every pre-NMS maximum (kept and suppressed at 3 px), resuppressed at another radius.
            per_frame, kept_rows = [], []
            for i, (f, sp) in enumerate(zip(found, suppressed, strict=True)):
                sites = np.vstack([f, sp])
                sites = sites[np.lexsort((sites[:, 1], sites[:, 0], -sites[:, 2].astype(np.float32)))]
                kept, _ = dg.greedy_nms(sites, float(task["radius"]))
                k = sites[kept]
                ranked, n_primary, op = dg.light_match(k, ref_i[i], s.tolerance_px, s.threshold)
                per_frame.append((k[:, 2], ranked, n_primary, op))
                kept_rows.append((i, len(k), n_primary, len(op)))
                if float(task["radius"]) == 3.0 and not np.array_equal(k, f):
                    out["nms3_parity"] = False
            out.setdefault("nms3_parity", True)
            out["frames"] = kept_rows
    else:
        if kind == "mean_map":
            mm = pd.read_parquet(task["candidates"])
            lists = {key: g.sort_values("rank")[["row", "col", "score"]].to_numpy(np.float64)
                     for key, g in mm.groupby(["nominal_alpha_mrad", "depth_A", "alpha_eff_mrad"])}
            found = [lists[(int(fa["angle"][i]), int(fa["depth"][i]), float(fa["alpha"][i]))] for i in range(n)]
        elif kind == "template":
            table = pd.read_parquet(task["candidates"])
            found = [table.iloc[sl][["row", "col", "score"]].to_numpy(np.float64)
                     for sl in split_frames(table.frame_index.to_numpy(), n)]
        else:
            table, slices = load_candidates(task["candidates"], ids, key="frame_id")
            found = found_arrays(table, slices)
            if kind == "image_fcn_wrong_frame":
                found = [found[j] for j in donor]
        per_frame = [(f[:, 2], *dg.light_match(f, ref_i[i], s.tolerance_px, s.threshold))
                     for i, f in enumerate(found)]
        if kind == "image_fcn":
            out["fcn_parity"] = fcn_parity(task["export"], ids, per_frame)
    scored = dg.assemble_matches(fa["family"], fa["angle"], ref_frame, refs.I_ref.to_numpy(np.float64), per_frame)
    m = task["multiplicity"] if kind != "nms" else task["multiplicity"][:1]
    out["draws"] = angle_draws(scored, task["n_families"], m, task["angles"])
    if task.get("categories"):
        vis = pd.read_parquet(task["visibility"], filters=[("condition", "==", name)])
        require(np.array_equal(vis.frame_index.to_numpy(), ref_frame), f"{name}: visibility rows out of order")
        geo = {k: vis[k].to_numpy(np.float64) for k in ("beam_px", "edge_px", "patch_edge_px")}
        nn, tag = vis.nn_px.to_numpy(np.float64), vis.tag.to_numpy()
        parts = []
        for i, sl in enumerate(rs):
            matched = np.zeros(sl.stop - sl.start, bool)
            matched[np.asarray(per_frame[i][3], np.int64)] = True
            parts.append(dg.categorize(ref_i[i], found[i], per_frame[i][2], matched, suppressed[i][:, :2], tag[sl],
                                       {k: v[sl] for k, v in geo.items()}, nn[sl], s))
        out["categories"] = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    return out


def fcn_parity(export: Path | str, ids: Sequence[str], per_frame: Sequence[tuple[Any, ...]]) -> bool:
    """The V3 rematch of the V2 FCN export equals its archived ranked events and operating-point matches.

    .. code-block:: python

        fcn_parity(folder, ids, per_frame)
    """
    export = Path(export)
    events, _ = load_candidates(export / "ap_events.parquet", ids, key="frame_id", columns=("tp", "ref_index"))
    ranked = np.where(events.tp.to_numpy(), events.ref_index.to_numpy(np.int64), -1)
    matches = pd.read_parquet(export / "matches.parquet")
    position = {f: i for i, f in enumerate(ids)}
    frame = matches.frame_id.astype(str).map(position).to_numpy(np.int64)
    ok = np.array_equal(ranked, np.concatenate([p[1] for p in per_frame]))
    for i in range(len(ids)):
        ok = ok and set(matches.ref_index.to_numpy()[frame == i].tolist()) == set(np.asarray(per_frame[i][3]).tolist())
        if not ok:
            break
    return bool(ok and sum(len(p[0]) for p in per_frame) == len(events))


def control_tasks(cfg: Mapping[str, Any], base: Base, out: Path, s: dg.DiagSettings) -> list[dict[str, Any]]:
    """Every (source, model, condition) scoring task of pass 3, largest first.

    .. code-block:: python

        tasks = control_tasks(cfg, base, out, s)
    """
    st = cfg["stage02"]
    v2 = st["v2_exports"]
    fcn = Path(v2["image_fcn"]["snapshot"]) / v2["image_fcn"]["exports"]
    tasks = []

    def add(kind: str, model: str, name: str, **extra: Any) -> None:
        f = base.frames[name]
        tasks.append({"kind": kind, "model": model, "condition": name, "ids": f.logical_id.tolist(),
                      "frames": frame_arrays(f), "donor_index": base.donor_index, "settings": s,
                      "references": base.snapshot / "evidence" / "references" / f"{name}.parquet",
                      "visibility": out / "visibility.parquet", "multiplicity": base.multiplicity,
                      "n_families": len(base.families), "angles": [int(a) for a in st["angles"]], **extra})

    for model in st["models"]:
        for name in st["conditions"]:
            ev = base.snapshot / "evidence" / model / name
            common = {"candidates": ev / "candidates.parquet", "matches": ev / "matches.parquet",
                      "suppressed": out / "replay" / model / f"suppressed_{name}.parquet"}
            add("head", model, name, categories=True, **common)
            add("wrong_frame", model, name, categories=model == "original", **common)
            add("mean_map", model, name, candidates=out / "replay" / model / "mean_map_candidates.parquet")
            if model == "original":
                for r in st["decoder"]["nms_radii_px"]:
                    add("nms", model, name, radius=float(r), **common)
    for name in st["conditions"]:
        add("template", "template", name, candidates=out / "measurement" / f"template_{name}.parquet")
    add("image_fcn", "image_fcn", "clean", candidates=fcn / "candidates.parquet", export=fcn)
    add("image_fcn_wrong_frame", "image_fcn", "clean", candidates=fcn / "candidates.parquet")
    order = {"wrong_frame": 0, "head": 1, "nms": 2, "image_fcn": 3, "image_fcn_wrong_frame": 3, "template": 4,
             "mean_map": 5}
    return sorted(tasks, key=lambda t: order[t["kind"]])


def controls(cfg: Mapping[str, Any], base: Base, out: Path, roots: V3Roots, s: dg.DiagSettings, pool: Any
             ) -> list[Path]:
    """Pass 3: run every scoring task; save draws, categories and decoder-sweep frame counts.

    .. code-block:: python

        paths = controls(cfg, base, out, roots, s, pool)
    """
    tasks = control_tasks(cfg, base, out, s)
    log(f"controls: {len(tasks)} scoring tasks")
    folder = roots.guard(out / "controls")
    folder.mkdir(parents=True, exist_ok=True)
    paths, parity, sweep, cat_parts, dist_parts = [], [], [], [], []
    results = pool.imap_unordered(_score_source, tasks) if pool else map(_score_source, tasks)
    for r in results:
        label = f"{r['kind']}__{r['model']}__{r['condition']}" + (f"__nms{r['radius']:g}" if r["kind"] == "nms" else "")
        path = roots.guard(folder / f"{label}.npz")
        np.savez(path, **{f"{a}|{k}": v for a, d in r["draws"].items() for k, v in d.items()})
        paths.append(path)
        if "fcn_parity" in r:
            parity.append({"source": "image_fcn", "condition": "clean", "check": "rematch equals V2 export",
                           "ok": r["fcn_parity"]})
        if "nms3_parity" in r and r["radius"] == 3.0:
            parity.append({"source": "nms3", "condition": r["condition"], "check": "resuppression at 3 px equals 1A",
                           "ok": r["nms3_parity"]})
        if r["kind"] == "nms":
            sweep.append(pd.DataFrame(r["frames"], columns=["frame_index", "kept", "n_primary", "tp_op"])
                         .assign(condition=r["condition"], nms_px=r["radius"]))
        if "categories" in r:
            c = r["categories"]
            source = "own" if r["kind"] == "head" else "wrong_frame"
            refs = base.references[r["condition"]]
            cat_parts.append(pd.DataFrame({"model": r["model"], "source": source, "condition": r["condition"],
                                           "frame_index": refs.frame_index.to_numpy(np.int16),
                                           "ordinal": refs.ordinal.to_numpy(np.int16),
                                           "category": c["category"], "flags": c["flags"]}))
            if r["model"] == "original":
                dist_parts.append(pd.DataFrame({"source": source, "condition": r["condition"],
                                                "frame_index": refs.frame_index.to_numpy(np.int16),
                                                "ordinal": refs.ordinal.to_numpy(np.int16),
                                                **{k: c[k].astype(np.float32) for k in
                                                   ("d_candidate_px", "d_primary_px", "d_suppressed_px",
                                                    "nearest_candidate_score")}}))
    categorical = {"model": "category", "source": "category", "condition": "category"}
    cats = pd.concat(cat_parts, ignore_index=True).sort_values(["model", "source", "condition"], kind="stable")
    write_parquet(out / "failure_categories.parquet", cats.astype(categorical).reset_index(drop=True), roots)
    dist = pd.concat(dist_parts, ignore_index=True).sort_values(["source", "condition"], kind="stable")
    write_parquet(out / "failure_distances.parquet",
                  dist.astype({"source": "category", "condition": "category"}).reset_index(drop=True), roots)
    write_parquet(out / "decoder_sweep_frames.parquet",
                  pd.concat(sweep, ignore_index=True).sort_values(["condition", "nms_px", "frame_index"])
                  .reset_index(drop=True), roots)
    write_csv(folder / "parity.csv", pd.DataFrame(parity), roots)
    return [*paths, out / "failure_categories.parquet", out / "failure_distances.parquet",
            out / "decoder_sweep_frames.parquet", folder / "parity.csv"]


# ---------------------------------------------------------------------------------------------------------------------
# Pass 4: summary tables
# ---------------------------------------------------------------------------------------------------------------------


def load_draws(out: Path) -> dict[tuple[str, str, str, str], dict[str, dict[str, np.ndarray]]]:
    """Every saved control draw file as ``{(kind, model, condition, radius): {angle: {metric: draws}}}``.

    .. code-block:: python

        d = load_draws(out)[("head", "original", "clean", "")]["all"]["ap_px2"]
    """
    result: dict[tuple[str, str, str, str], dict[str, dict[str, np.ndarray]]] = {}
    for path in sorted((out / "controls").glob("*.npz")):
        parts = path.stem.split("__")
        key = (parts[0], parts[1], parts[2], parts[3].removeprefix("nms") if len(parts) > 3 else "")
        with np.load(path) as d:
            nested: dict[str, dict[str, np.ndarray]] = {}
            for k in d.files:
                angle, metric = k.split("|")
                nested.setdefault(angle, {})[metric] = d[k]
        result[key] = nested
    return result


def with_composite(per_condition: Mapping[str, Mapping[str, Mapping[str, np.ndarray]]],
                   weights: Mapping[str, float]) -> dict[str, dict[str, dict[str, np.ndarray]]]:
    """Add the physical composite (weighted inside every draw and family row) to ``{condition: {angle: draws}}``.

    .. code-block:: python

        with_composite({c: draws[("head", m, c, "")] for c in conditions}, cfg["stage01"]["physical_weights"])
    """
    out = {c: dict(v) for c, v in per_condition.items()}
    if all(c in per_condition for c in weights):
        angles = set.intersection(*(set(per_condition[c]) for c in weights))
        out[COMPOSITE] = {a: {k: sum(w * per_condition[c][a][k] for c, w in weights.items())
                              for k in per_condition[next(iter(weights))][a]} for a in sorted(angles)}
    return out


def interval(d: np.ndarray, n_draws: int) -> dict[str, Any]:
    """Point, 95% interval over the resample rows and families with a positive value (indicator rows).

    .. code-block:: python

        interval(head - wrong, 2000)
    """
    s = dg.summarize_draws(d[:n_draws + 1])
    fam = d[n_draws + 1:]
    s["families_positive"] = int(np.sum(fam > 0)) if len(fam) else -1
    s["interval_vs_zero"] = ("above zero" if s["low_95"] > 0 else "below zero" if s["high_95"] < 0
                             else "includes zero")
    return s


def control_tables(cfg: Mapping[str, Any], base: Base, draws: Mapping[tuple[str, str, str, str], Any]
                   ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``control_scores.csv`` (every source by condition, composite and angle) and ``control_margins.csv``.

    .. code-block:: python

        scores, margins = control_tables(cfg, base, load_draws(out))
    """
    st, weights = cfg["stage02"], cfg["stage01"]["physical_weights"]
    nd = base.weights.shape[0] - 1
    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    for (kind, model, cond, radius), d in draws.items():
        if kind != "nms":
            grouped.setdefault((kind, model), {})[cond] = d
    full = {k: with_composite(v, weights) for k, v in grouped.items()}
    rows = []
    for (kind, model), by_cond in full.items():
        for cond, by_angle in by_cond.items():
            for angle, d in by_angle.items():
                for metric, v in d.items():
                    rows.append({"source": kind, "model": model, "condition": cond, "angle": angle,
                                 "metric": metric, **interval(v, nd)})
    margins = []
    comparisons = (("head minus wrong_frame", "wrong_frame"), ("head minus mean_map", "mean_map"),
                   ("head minus max(wrong_frame, mean_map)", None))
    for model in st["models"]:
        head = full[("head", model)]
        for cond, by_angle in head.items():
            for angle, d in by_angle.items():
                for metric in MARGIN_METRICS:
                    for label, other in comparisons:
                        if other is None:
                            ref = np.maximum(full[("wrong_frame", model)][cond][angle][metric],
                                             full[("mean_map", model)][cond][angle][metric])
                        else:
                            ref = full[(other, model)][cond][angle][metric]
                        margins.append({"model": model, "comparison": label, "condition": cond, "angle": angle,
                                        "metric": metric, **interval(d[metric] - ref, nd)})
                    if ("template", "template") in full and cond in full[("template", "template")]:
                        t = full[("template", "template")][cond][angle][metric]
                        margins.append({"model": model, "comparison": "head minus template", "condition": cond,
                                        "angle": angle, "metric": metric, **interval(d[metric] - t, nd)})
                    if cond == "clean" and ("image_fcn", "image_fcn") in full:
                        t = full[("image_fcn", "image_fcn")]["clean"][angle][metric]
                        margins.append({"model": model, "comparison": "head minus image_fcn", "condition": cond,
                                        "angle": angle, "metric": metric, **interval(d[metric] - t, nd)})
    fcn = full.get(("image_fcn", "image_fcn"), {}).get("clean", {})
    wrong = full.get(("image_fcn_wrong_frame", "image_fcn"), {}).get("clean", {})
    for angle, d in fcn.items():
        for metric in MARGIN_METRICS:
            margins.append({"model": "image_fcn", "comparison": "image_fcn minus its wrong_frame",
                            "condition": "clean", "angle": angle, "metric": metric,
                            **interval(d[metric] - wrong[angle][metric], nd)})
    return pd.DataFrame(rows), pd.DataFrame(margins)


def decoder_sweep(draws: Mapping[tuple[str, str, str, str], Any]) -> pd.DataFrame:
    """``decoder_sweep.csv``: the original head's metrics after resuppression at each NMS radius (point estimates).

    .. code-block:: python

        decoder_sweep(load_draws(out))
    """
    rows = []
    for (kind, model, cond, radius), by_angle in draws.items():
        if kind == "nms":
            for angle, d in by_angle.items():
                rows.append({"model": model, "condition": cond, "nms_px": float(radius), "angle": angle,
                             **{k: float(v[0]) for k, v in d.items()}})
    return pd.DataFrame(rows).sort_values(["condition", "angle", "nms_px"]).reset_index(drop=True)


def failure_summary(cfg: Mapping[str, Any], base: Base, cats: pd.DataFrame) -> pd.DataFrame:
    """``failure_summary.csv``: share of references, of reference strength and of frame-balanced weight per category.

    Each share has a 95% whole-family interval; the physical composite weights the four optics inside each draw.

    .. code-block:: python

        failure_summary(cfg, base, pd.read_parquet(out / "failure_categories.parquet"))
    """
    st, weights = cfg["stage02"], cfg["stage01"]["physical_weights"]
    m = base.multiplicity
    nd, n_fam = base.weights.shape[0] - 1, len(base.families)
    rows = []
    for (model, source), g in cats.groupby(["model", "source"], observed=True):
        shares: dict[str, dict[tuple[str, int], dict[str, np.ndarray]]] = {}
        sizes: dict[tuple[str, str, int], tuple[int, float]] = {}
        for cond, gc in g.groupby("condition", observed=True):
            refs, f = base.references[cond], base.frames[cond]
            fam = f.family_index.to_numpy()[refs.frame_index.to_numpy()]
            angle = f.nominal_alpha_mrad.to_numpy()[refs.frame_index.to_numpy()]
            strength = refs.I_ref.to_numpy(np.float64)
            w = metrics.reference_weights(strength, refs.frame_index.to_numpy(), f.family_index.to_numpy(), n_fam,
                                          metrics.PRIMARY_ESTIMAND).weight
            category = gc.category.to_numpy()
            for a in ("all", *[int(x) for x in st["angles"]]):
                keep = np.ones(len(refs), bool) if a == "all" else angle == a
                den = {"count": np.bincount(fam[keep], minlength=n_fam).astype(np.float64),
                       "strength": np.bincount(fam[keep], weights=strength[keep], minlength=n_fam),
                       "weight": np.bincount(fam[keep], weights=w[keep], minlength=n_fam)}
                for k in range(len(dg.CATEGORIES)):
                    hit = keep & (category == k)
                    num = {"count": np.bincount(fam[hit], minlength=n_fam).astype(np.float64),
                           "strength": np.bincount(fam[hit], weights=strength[hit], minlength=n_fam),
                           "weight": np.bincount(fam[hit], weights=w[hit], minlength=n_fam)}
                    shares.setdefault(cond, {})[(str(a), k)] = {u: metrics.ratio_draws(num[u], den[u], m)
                                                                for u in num}
                    sizes[(cond, str(a), k)] = (int(hit.sum()), float(strength[hit].sum()))
        if all(c in shares for c in weights):
            shares[COMPOSITE] = {key: {u: sum(wt * shares[c][key][u] for c, wt in weights.items())
                                       for u in shares[next(iter(weights))][key]}
                                 for key in shares[next(iter(weights))]}
        for cond, by_key in shares.items():
            for (a, k), d in by_key.items():
                n, strength_sum = sizes.get((cond, a, k), (-1, float("nan")))
                row = {"model": model, "source": source, "condition": cond, "angle": a, "category": dg.CATEGORIES[k],
                       "n_refs": n, "I_ref_sum": strength_sum}
                for u, v in d.items():
                    s = dg.summarize_draws(v[:nd + 1])
                    row |= {f"share_{u}": s["estimate"], f"share_{u}_low": s["low_95"],
                            f"share_{u}_high": s["high_95"]}
                rows.append(row)
    return pd.DataFrame(rows)


def bin_labels(values: np.ndarray, edges: Sequence[float], right: bool) -> np.ndarray:
    """Interval labels of ``values`` in fixed bins; values outside every bin (or NaN) are ``undefined``.

    .. code-block:: python

        bin_labels(np.array([6.5, np.nan]), [0, 6, 7], right=False)   # ['[6.0, 7.0)', 'undefined']
    """
    cut = pd.cut(np.asarray(values, dtype=np.float64), edges, right=right)
    return np.where(pd.isna(cut), "undefined", np.asarray(cut.astype(str), dtype=object)).astype(str)


def recall_by_factor(cfg: Mapping[str, Any], base: Base, cats: pd.DataFrame, vis: pd.DataFrame) -> pd.DataFrame:
    """``recall_by_factor.csv``: operating-point recall and candidate-nearby share of each head by factor bin.

    Factors: nearest-reference spacing, overlap ratio, depth, template z, visibility tag, strength-rank decile,
    nominal angle and family, on all frames and within each nominal angle (``angle``); recall has a 95%
    whole-family interval.

    .. code-block:: python

        recall_by_factor(cfg, base, cats, vis)
    """
    st = cfg["stage02"]
    fb = st["factors"]
    m = base.multiplicity
    nd, n_fam = base.weights.shape[0] - 1, len(base.families)
    rows = []
    own = cats[cats.source == "own"]
    for cond, refs in base.references.items():
        f = base.frames[cond]
        fi = refs.frame_index.to_numpy()
        v = vis[vis.condition == cond]
        fam = f.family_index.to_numpy()[fi]
        factor = {"nn_spacing_px": bin_labels(v.nn_px.to_numpy(), fb["nn_spacing_px"], right=False),
                  "overlap_ratio": bin_labels(v.overlap_ratio.to_numpy(), fb["overlap_ratio"], right=False),
                  "depth_A": bin_labels(f.depth_A.to_numpy()[fi], fb["depth_A"], right=True),
                  "template_z": bin_labels(v.template_z.to_numpy(), fb["template_z"], right=False),
                  "tag": np.array(dg.TAGS)[v.tag.to_numpy()], "rank_bin": refs.rank_bin.to_numpy().astype(str),
                  "nominal_alpha_mrad": f.nominal_alpha_mrad.to_numpy()[fi].astype(str),
                  "family": f.family_id.to_numpy()[fi]}
        for model, g in own[own.condition == cond].groupby("model", observed=True):
            category = g.category.to_numpy()
            matched, nearby = category == 0, category <= 2
            strength = refs.I_ref.to_numpy(np.float64)
            angle = factor["nominal_alpha_mrad"]
            for a in ("all", *[str(int(x)) for x in st["angles"]]):
                in_angle = np.ones(len(angle), bool) if a == "all" else angle == a
                for name, bins in factor.items():
                    if name == "nominal_alpha_mrad" and a != "all":
                        continue
                    for b in sorted(set(bins[in_angle].tolist())):
                        keep = in_angle & (bins == b)
                        r = metrics.ratio_draws(np.bincount(fam[keep & matched], minlength=n_fam).astype(np.float64),
                                                np.bincount(fam[keep], minlength=n_fam).astype(np.float64), m)
                        s = dg.summarize_draws(r[:nd + 1])
                        rows.append({"model": model, "condition": cond, "angle": a, "factor": name, "bin": b,
                                     "n_refs": int(keep.sum()), "recall_op": s["estimate"],
                                     "recall_low": s["low_95"], "recall_high": s["high_95"],
                                     "candidate_within_2px": float(nearby[keep].mean()),
                                     "strength_share_matched": float(strength[keep & matched].sum()
                                                                     / max(strength[keep].sum(), 1e-300))})
    return pd.DataFrame(rows)


def strength_visibility(cfg: Mapping[str, Any], base: Base, vis: pd.DataFrame, cats: pd.DataFrame) -> pd.DataFrame:
    """``strength_visibility.csv``: does underlying strength carry measured evidence, by condition and angle?

    .. code-block:: python

        strength_visibility(cfg, base, vis, cats)
    """
    from scipy.stats import spearmanr

    rows = []
    own = cats[(cats.source == "own") & (cats.model == "original")]
    for cond, refs in base.references.items():
        f = base.frames[cond]
        v = vis[vis.condition == cond]
        angle = f.nominal_alpha_mrad.to_numpy()[refs.frame_index.to_numpy()]
        matched = own[own.condition == cond].category.to_numpy() == 0
        for a in ("all", *[int(x) for x in cfg["stage02"]["angles"]]):
            keep = np.ones(len(refs), bool) if a == "all" else angle == a
            strength = refs.I_ref.to_numpy()[keep]
            tag = v.tag.to_numpy()[keep]
            row = {"condition": cond, "angle": str(a), "n_refs": int(keep.sum())}
            for k in ("I_meas", "contrast_meas", "snr_dose", "template_z"):
                x = v[k].to_numpy()[keep]
                ok = np.isfinite(x)
                row[f"spearman_I_ref_{k}"] = float(spearmanr(strength[ok], x[ok]).statistic) if ok.sum() > 2 \
                    else float("nan")
            for group in ("strongest_group", "weakest_group", "top10"):
                g = refs[group].to_numpy()[keep]
                for t, tname in enumerate(dg.TAGS):
                    row[f"{group}_{tname}"] = float((tag[g] == t).mean()) if g.any() else float("nan")
            for t, tname in enumerate(dg.TAGS):
                row[f"share_{tname}"] = float((tag == t).mean())
                row[f"original_recall_{tname}"] = float(matched[keep][tag == t].mean()) if (tag == t).any() \
                    else float("nan")
            rows.append(row)
    return pd.DataFrame(rows)


def fp_context(out: Path, z_edges: Sequence[float]) -> pd.DataFrame:
    """``fp_context.csv``: the original head's operating-point false positives against eligible-pixel placement.

    .. code-block:: python

        fp_context(out, cfg["stage02"]["factors"]["template_z"])
    """
    t = pd.read_parquet(out / "measurement" / "fp_context_frames.parquet")
    parts = []
    for a in ("all", *sorted(t.nominal_alpha_mrad.unique())):
        g = t if a == "all" else t[t.nominal_alpha_mrad == a]
        s = g.groupby(["condition", "feature", "class"], observed=True)[["n_fp", "n_eligible"]].sum().reset_index()
        tot = s.groupby(["condition", "feature"])[["n_fp", "n_eligible"]].transform("sum")
        s = s.assign(angle=str(a), fp_share=s.n_fp / tot.n_fp, eligible_share=s.n_eligible / tot.n_eligible)
        parts.append(s.assign(enrichment=s.fp_share / s.eligible_share))
    labels = {"ref_distance": dg.REF_DISTANCE_CLASSES, "near_beam": ("no", "yes"), "near_edge": ("no", "yes"),
              "patch_boundary": ("no", "yes")}
    out_t = pd.concat(parts, ignore_index=True)
    out_t["class_label"] = [labels[f][c] if f in labels else f"[{z_edges[c]:g}, {z_edges[c + 1]:g})" for f, c in
                            zip(out_t.feature, out_t["class"], strict=True)]
    return out_t


def target_survival(out: Path) -> pd.DataFrame:
    """``target_survival.csv``: clean versus physical-view references of the same logical frame, by angle.

    .. code-block:: python

        target_survival(out)
    """
    t = pd.read_parquet(out / "measurement" / "survival_frames.parquet")
    parts = []
    for a in ("all", *sorted(t.nominal_alpha_mrad.unique())):
        g = t if a == "all" else t[t.nominal_alpha_mrad == a]
        parts.append(g.groupby("condition").agg(
            frames=("frame_index", "size"), refs_clean=("refs_a", "sum"), refs_view=("refs_b", "sum"),
            pairs=("pairs", "sum"), median_share_clean=("share_a", "median"),
            median_share_view=("share_b", "median"), median_shift_px=("median_shift_px", "median"),
            median_spearman_I=("spearman_I", "median"), median_strength_share=("strength_share_a", "median"),
        ).reset_index().assign(angle=str(a)))
    s = pd.concat(parts, ignore_index=True)
    return s.assign(pooled_share_clean=s.pairs / s.refs_clean, pooled_share_view=s.pairs / s.refs_view)


def bottlenecks(summary: pd.DataFrame, sweep: pd.DataFrame, oracles: pd.DataFrame, margins: pd.DataFrame
                ) -> pd.DataFrame:
    """``bottleneck_evidence.csv``: the original head's losses ranked by measured share, with decoder and content rows.

    Category rows are ranked within each (condition, angle) by their share of references; context rows (oracle
    ceiling, NMS sweep gain, content margin) are unranked evidence for the same cells.

    .. code-block:: python

        bottlenecks(summary, sweep, oracles, margins)
    """
    rows = []
    s = summary[(summary.model == "original") & (summary.source == "own") & (summary.category != "matched")]
    for (cond, angle), g in s.groupby(["condition", "angle"]):
        g = g.sort_values("share_count", ascending=False)
        for rank, r in enumerate(g.itertuples(), start=1):
            rows.append({"condition": cond, "angle": angle, "rank": rank, "evidence": f"category: {r.category}",
                         "value": r.share_count, "low_95": r.share_count_low, "high_95": r.share_count_high,
                         "strength_share": r.share_strength, "source": "failure_summary.csv"})
    for (cond, angle), g in sweep.groupby(["condition", "angle"]):
        at = g.set_index("nms_px").attainable_recall_px2
        rows.append({"condition": cond, "angle": angle, "rank": 0,
                     "evidence": "NMS sweep: attainable recall at 0 px minus at 3 px",
                     "value": float(at.get(0.0, np.nan) - at.get(3.0, np.nan)), "source": "decoder_sweep.csv"})
    o = oracles[(oracles.oracle == "raster") & (oracles.nms_px == "3") & (oracles.tolerance_px == 2.0)]
    for r in o.itertuples():
        rows.append({"condition": r.condition, "angle": r.angle, "rank": 0,
                     "evidence": "rasterized-oracle ceiling (3 px NMS): operating-point recall",
                     "value": r.recall_op_px2, "source": "oracle_limits.csv"})
    mg = margins[(margins.model == "original") & (margins.metric == "irap_px2")
                 & (margins.comparison == "head minus max(wrong_frame, mean_map)")]
    for r in mg.itertuples():
        rows.append({"condition": r.condition, "angle": r.angle, "rank": 0,
                     "evidence": "content margin: IR-AP head minus max(wrong frame, mean map)",
                     "value": r.estimate, "low_95": r.low_95, "high_95": r.high_95, "source": "control_margins.csv"})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------------------------------------------------


def diagnose(config: Path | str, run_id: str, workers: int) -> int:
    """Run Stage 2A end to end inside one allocation; return 0 only if every engineering check passed.

    A completed step (receipt with matching plan fingerprint and file digests) is reused, so a resubmit with the
    same run ID resumes the identical registered run.

    .. code-block:: python

        status = diagnose("configs/pilot_v3.yaml", "job_123", 16)
    """
    cfg = load_v3_config(config)
    roots = v3_roots(cfg)
    require(run_id.startswith("job_") and run_id[4:].isdigit(), "expected run ID job_<numeric Slurm ID>")
    out = roots.guard(roots.reports / "stage_02" / run_id)
    out.mkdir(parents=True, exist_ok=True)
    checks = Checks(out, roots)
    for check, note in (("V3-02A-fixtures", "Stage 2A and metric fixtures"), ("V3-02A-inputs", "pinned identities"),
                        ("V3-02A-replay", "bitwise NMS parity"), ("V3-02A-labels", "A7 and input rebuild"),
                        ("V3-02A-alignment", "misalignment, probe, template and FCN parity"),
                        ("V3-02A-oracles", "exact oracle"), ("V3-02B-visibility", "proxy table"),
                        ("V3-02B-controls", "head parity with 1A and draws"),
                        ("V3-02B-categories", "one category per reference"), ("V3-02B-integrity", "keys")):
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

    started = time.monotonic()
    st = cfg["stage02"]
    s = dg.DiagSettings.from_config(st)
    require((s.tolerance_px, s.threshold) == (cfg["stage01"]["metrics"]["tolerance_px"],
                                              cfg["stage01"]["metrics"]["operating_threshold"]),
            "Stage 2A operating point differs from Stage 1")

    # 1. Fixtures come before any real-data diagnostic is read.
    fixtures = pd.concat([run_stage02_fixtures(s).assign(group="stage02"), run_fixtures().assign(group="metrics")],
                         ignore_index=True)
    write_csv(out / "fixtures.csv", fixtures, roots)
    n_ok = int((fixtures.status == "PASS").sum())
    checks.set("V3-02A-fixtures", "PASS" if n_ok == len(fixtures) else "FAIL", "every hand-computed fixture",
               f"{n_ok}/{len(fixtures)}", "fixtures.csv")
    require(n_ok == len(fixtures), "fixtures failed; see fixtures.csv")

    # 2. Pinned identities: the verified 1A snapshot, the V2 exports, the device and the plan.
    device = torch.device("cuda")
    require(torch.cuda.is_available() and torch.cuda.get_device_name() == st["gpu_name"],
            f"run inside the project {st['gpu_name']} allocation (replay parity needs the 1A GPU type)")
    base = load_base(cfg)
    for key in ("template", "image_fcn"):
        e = st["v2_exports"][key]
        snap = Path(e["snapshot"])
        require(sha256_file(snap / "SHA256SUMS") == e["sha256sums_sha256"], f"V2 {key} snapshot changed")
        sums = snapshot_sums(snap)
        for name in ("candidates", "ap_events", "matches", "frames", "references"):
            pinned(snap, f"{e['exports']}/{name}.parquet", sums)
    plan = make_plan(cfg, out.name)
    identity = fingerprint(plan)
    if (out / "plan.json").exists():
        require(fingerprint(read_json(out / "plan.json")) == identity, "saved plan differs: not an identical resume")
    else:
        write_json(out / "plan.json", plan, roots)
        write_text(out / "config_pilot_v3.yaml", config.read_text(), roots)
    source = stage01.verify_source(cfg)
    inputs = stage01.load_inputs(cfg, source, device, keep_train=True)
    run = inputs.run
    require(inputs.dose == base.dose and inputs.count_seed == base.count_seed, "dose or count seed differs from 1A")
    ids = base.frames["clean"].logical_id.tolist()
    donors = {ids[i]: ids[j] for i, j in enumerate(base.donor_index)}
    require(run.donor_of["validation"] == donors, "the V2 run's wrong-frame donors differ from the frozen derangement")
    table = input_table(inputs, base)
    write_parquet(out / "inputs.parquet", table, roots)
    write_json(out / "provenance.json", {
        "git": git_state(), "host": socket.gethostname(), "python": platform.python_version(),
        "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
        "slurm": {k: v for k, v in os.environ.items() if k.startswith("SLURM_")},
        "config": str(config.resolve()), "config_sha256": sha256_file(config), "plan_sha256": identity,
        "base_files": base.files, "dose": base.dose, "count_seed": base.count_seed}, roots)
    checks.set("V3-02A-inputs", "PASS", "1A snapshot, V2 exports, frames, label digests, references, dose, donors",
               f"{len(base.files)} pinned 1A files; {len(table)} condition views", "provenance.json, inputs.parquet")

    context = multiprocessing.get_context("spawn")
    pool = context.Pool(workers) if workers > 1 else None
    try:
        # 3. Pass 1: replay every primary model (receipt per model).
        parity_rows = []
        for model in st["models"]:
            step = f"replay_{model}"
            done = step_done(out, step, identity)
            if done:
                parity_rows += done["parity"]
                continue
            rows, paths = replay_model(model, run, inputs, source, base, out, roots, pool, st["conditions"])
            seal_step(out, step, identity, paths, roots, {"parity": rows})
            parity_rows += rows
        parity = pd.DataFrame(parity_rows)
        write_csv(out / "replay_parity.csv", parity, roots)
        n_pass = int((parity.status == "PASS").sum())
        expected = len(st["models"]) * len(st["conditions"])
        checks.set("V3-02A-replay", "PASS" if n_pass == expected else "FAIL",
                   f"{expected} partitions: pre-NMS maxima + 3 px NMS equal the 1A candidates bitwise; token grid "
                   "384x16x16, heatmap 256x256", f"{n_pass}/{expected}", "replay_parity.csv")
        require(n_pass == expected, "replay parity failed; see replay_parity.csv")
        del inputs, run
        torch.cuda.empty_cache()

        # 4. Pass 2: measurement on the raw stacks.
        if not step_done(out, "measurement", identity):
            seal_step(out, "measurement", identity, measure(cfg, base, table, s, out, roots, pool), roots)
        # 5. Pass 3: controls and categories.
        if not step_done(out, "controls", identity):
            seal_step(out, "controls", identity, controls(cfg, base, out, roots, s, pool), roots)
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    # 6. Checks on the measurement and the controls, then the summary tables.
    summary = summarize(cfg, base, out, roots, checks)
    minutes = (time.monotonic() - started) / 60
    write_json(out / "resources.json", {
        "minutes": minutes, "workers": workers, "peak_gpu_memory_GB": torch.cuda.max_memory_allocated() / 1e9,
        "peak_host_memory_GB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
        "evidence_GB": sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e9}, roots)
    log(f"Stage 2A finished in {minutes:.1f} min")
    return summary


def summarize(cfg: Mapping[str, Any], base: Base, out: Path, roots: V3Roots, checks: Checks) -> dict[str, Any]:
    """Engineering checks on the saved passes, then every summary table (see the module docstring).

    .. code-block:: python

        summary = summarize(cfg, base, out, roots, checks)
    """
    st = cfg["stage02"]
    frames = pd.read_parquet(out / "measurement" / "frames.parquet")
    vis = pd.read_parquet(out / "visibility.parquet")
    mis = pd.read_csv(out / "misalignment.csv")
    oracles = pd.read_csv(out / "oracle_limits.csv", dtype={"nms_px": str})
    cats = pd.read_parquet(out / "failure_categories.parquet")
    parity = pd.read_csv(out / "controls" / "parity.csv")
    draws = load_draws(out)

    n_views = len(frames)
    labels_ok = int(frames.a7_ok.sum()), int(frames.input_ok.sum())
    checks.set("V3-02A-labels", "PASS" if labels_ok == (n_views, n_views) and frames.targets_ok.all() else "FAIL",
               "A7 recomputed from dataPots equals every label digest; every rebuilt model input equals the replay",
               f"A7 {labels_ok[0]}/{n_views}; inputs {labels_ok[1]}/{n_views} ({int(frames.input_bitwise.sum())} "
               f"bitwise); targets {int(frames.targets_ok.sum())}/{n_views}", "measurement/frames.parquet")

    # Alignment: required misalignments detected, probe centered, template and FCN parity with V2.
    rows = []
    for r in mis.itertuples():
        if r.variant != "aligned":
            rows.append({"check": f"misalignment {r.variant}", "condition": r.condition,
                         "expected": "template AP falls (97.5% bound < 0)" if r.required else "diagnostic only",
                         "observed": f"dAP {r.delta_ap:+.4f} [{r.low_95:+.4f}, {r.high_95:+.4f}]",
                         "status": "PASS" if r.detected or not r.required else "FAIL"})
    for cond, g in frames.groupby("condition"):
        off = np.hypot(g.probe_centroid_row - 128.0, g.probe_centroid_col - 128.0).max()
        rows.append({"check": "probe centroid within 0.5 px of (128, 128)", "condition": cond, "expected": "<= 0.5",
                     "observed": f"max {off:.3f} px", "status": "PASS" if off <= 0.5 else "FAIL"})
        rows.append({"check": "probe sum equals the manifest", "condition": cond, "expected": f"{len(g)}",
                     "observed": f"{int(g.probe_sum_ok.sum())}", "status": "PASS" if g.probe_sum_ok.all() else "FAIL"})
    rows.append(template_parity(cfg, base, out))
    for r in parity.itertuples():
        rows.append({"check": r.check, "condition": r.condition, "expected": "equal", "observed": str(r.ok),
                     "status": "PASS" if r.ok else "FAIL"})
    align = pd.DataFrame(rows)
    write_csv(out / "alignment_checks.csv", align, roots)
    n_fail = int((align.status == "FAIL").sum())
    checks.set("V3-02A-alignment", "PASS" if n_fail == 0 else "FAIL",
               "shift, swap and wrong-family references lower template AP in every condition; probes centered; "
               "template and FCN reproduce V2", f"{len(align) - n_fail}/{len(align)} rows pass", "alignment_checks.csv")
    ex = oracles[(oracles.oracle == "exact") & (oracles.tolerance_px == 2.0) & (oracles.angle == "all")]
    exact_ok = len(ex) == len(st["conditions"]) and np.allclose(ex.ap_px2, 1) and np.allclose(ex.recall_op_px2, 1)
    checks.set("V3-02A-oracles", "PASS" if exact_ok else "FAIL",
               "exact-coordinate oracle: AP = recall = 1 at 2 px in every condition (matcher and calibration)",
               "; ".join(f"{r.condition} AP {r.ap_px2:.4f} R {r.recall_op_px2:.4f}" for r in ex.itertuples()),
               "oracle_limits.csv")

    # Visibility completeness and categories.
    n_refs = sum(len(r) for r in base.references.values())
    defined = vis.tag.between(0, 2).all() and len(vis) == n_refs
    checks.set("V3-02B-visibility", "PASS" if defined else "FAIL", f"one proxy row and a tag per reference ({n_refs})",
               f"{len(vis)} rows; NaN SNR {int(vis.snr_dose.isna().sum())}", "visibility.parquet")
    problems = []
    for (model, source, cond), g in cats.groupby(["model", "source", "condition"], observed=True):
        f = base.frames[cond]
        if len(g) != len(base.references[cond]) or not g.category.between(0, len(dg.CATEGORIES) - 1).all():
            problems.append(f"{model}/{source}/{cond}: rows or codes")
        if source == "own":
            tp = np.bincount(g.frame_index.to_numpy()[g.category.to_numpy() == 0], minlength=len(f))
            ref_tp = pd.read_parquet(base.snapshot / "evidence" / model / cond / "frames.parquet").tp_op_px2
            if not np.array_equal(tp, ref_tp.to_numpy()):
                problems.append(f"{model}/{cond}: matched counts differ from 1A tp_op_px2")
    n_groups = cats.groupby(["model", "source", "condition"], observed=True).ngroups
    expect_groups = (len(st["models"]) + 1) * len(st["conditions"])
    checks.set("V3-02B-categories", "PASS" if not problems and n_groups == expect_groups else "FAIL",
               "one category per reference and source; matched counts equal 1A tp_op_px2 per frame",
               "; ".join(problems[:5]) or f"{n_groups} source/condition tables", "failure_categories.parquet")

    # Head light metrics on all frames must equal the 1A draws (same definitions, same frames).
    worst, n_defined = 0.0, []
    for model in st["models"]:
        for cond in st["conditions"]:
            d = draws[("head", model, cond, "")]["all"]
            with np.load(base.snapshot / "partitions" / model / cond / "draws.npz") as ref:
                for k, k1a in TO_1A.items():
                    a, b = d[k][:2001], ref[k1a]
                    both = np.isfinite(a) & np.isfinite(b)
                    worst = max(worst, float(np.max(np.abs(a[both] - b[both]))) if both.any() else 0.0)
                    if not np.array_equal(np.isfinite(a), np.isfinite(b)):
                        worst = float("inf")
            n_defined.append(int(np.isfinite(d["irap_px2"][1:2001]).sum()))
    ok = worst <= 1e-9 and min(n_defined) == 2000
    checks.set("V3-02B-controls", "PASS" if ok else "FAIL",
               "head light metrics (all frames) equal the 1A draws (|diff| <= 1e-9); 2,000 defined draws",
               f"max |diff| {worst:.2e}; min defined {min(n_defined)}", "controls/, control_scores.csv")

    scores, margins = control_tables(cfg, base, draws)
    write_csv(out / "control_scores.csv", scores, roots)
    write_csv(out / "control_margins.csv", margins, roots)
    sweep = decoder_sweep(draws)
    write_csv(out / "decoder_sweep.csv", sweep, roots)
    fsum = failure_summary(cfg, base, cats)
    write_csv(out / "failure_summary.csv", fsum, roots)
    write_csv(out / "recall_by_factor.csv", recall_by_factor(cfg, base, cats, vis), roots)
    write_csv(out / "strength_visibility.csv", strength_visibility(cfg, base, vis, cats), roots)
    write_csv(out / "fp_context.csv", fp_context(out, st["factors"]["template_z"]), roots)
    write_csv(out / "target_survival.csv", target_survival(out), roots)
    write_csv(out / "bottleneck_evidence.csv", bottlenecks(fsum, sweep, oracles, margins), roots)
    integrity(out, checks, base)
    return {"scores": scores, "margins": margins, "failure": fsum, "sweep": sweep, "oracles": oracles, "mis": mis,
            "align": align}


def template_parity(cfg: Mapping[str, Any], base: Base, out: Path) -> dict[str, Any]:
    """The clean template candidates recomputed here equal the verified V2 template export.

    .. code-block:: python

        template_parity(cfg, base, out)["status"]
    """
    e = cfg["stage02"]["v2_exports"]["template"]
    ids = base.frames["clean"].logical_id.tolist()
    v2, _ = load_candidates(Path(e["snapshot"]) / e["exports"] / "candidates.parquet", ids, key="frame_id")
    v3 = pd.read_parquet(out / "measurement" / "template_clean.parquet")
    same = (len(v2) == len(v3) and np.array_equal(v2.frame_index.to_numpy(), v3.frame_index.to_numpy())
            and np.array_equal(v2["row"].to_numpy(), v3["row"].to_numpy())
            and np.array_equal(v2["col"].to_numpy(), v3["col"].to_numpy()))
    diff = float(np.max(np.abs(v2.score.to_numpy() - v3.score.to_numpy()))) if same else float("inf")
    return {"check": "clean template candidates equal the V2 export", "condition": "clean",
            "expected": "same coordinates and order; |score diff| <= 1e-12",
            "observed": f"{len(v3)} vs {len(v2)} candidates; max |diff| {diff:.1e}",
            "status": "PASS" if same and diff <= 1e-12 else "FAIL"}


def integrity(out: Path, checks: Checks, base: Base) -> None:
    """Unique keys of the per-reference tables and of the suppressed maxima, read back from the written Parquet.

    .. code-block:: python

        integrity(out, checks, base)
    """
    problems = []
    vis = pd.read_parquet(out / "visibility.parquet", columns=["condition", "frame_index", "ordinal"])
    if vis.duplicated().any():
        problems.append("visibility keys repeat")
    cats = pd.read_parquet(out / "failure_categories.parquet",
                           columns=["model", "source", "condition", "frame_index", "ordinal"])
    if cats.duplicated().any():
        problems.append("category keys repeat")
    for path in sorted((out / "replay").glob("*/suppressed_*.parquet")):
        sup = pd.read_parquet(path, columns=["frame_index", "row", "col"])
        if sup.duplicated().any():
            problems.append(f"{path.relative_to(out)}: repeated maxima")
    checks.set("V3-02B-integrity", "PASS" if not problems else "FAIL",
               "unique (condition, frame, ordinal) and (frame, row, col) keys", "; ".join(problems[:5]) or "clean",
               "visibility.parquet, failure_categories.parquet, replay/")


# ---------------------------------------------------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------------------------------------------------


def write_report(out: Path, roots: V3Roots, checks: Checks, summary: Mapping[str, Any] | None,
                 failure: str = "") -> None:
    """``REPORT.md``, ``stage.json`` and ``decision.json``: engineering status first, then the diagnostic tables.

    .. code-block:: python

        write_report(out, roots, checks, summary)
    """
    lines = [f"# {TITLE}", "", f"Run `{out.name}`, written {time.strftime('%Y-%m-%d %H:%M:%S %Z')}.", "",
             "## Engineering checks", "", "| Check | Status | Expected | Observed |", "|---|---|---|---|"]
    lines += [f"| {r['id']} | {r['status']} | {r['expected']} | {r['observed']} |" for r in checks.rows.values()]
    if failure:
        lines += ["", "## Failure", "", "```", failure.strip()[-4000:], "```", "",
                  ("Expensive work stopped. Repair the cause above, then resume the same registered run with "
                   f"`sbatch slurm/v3_stage02_diagnose.sbatch {out.name.removeprefix('job_')}`.")]
    engineering = "PASS" if checks.passed() and not failure else "FAIL"
    repair = any(checks.rows.get(c, {}).get("status") == "FAIL" for c in ("V3-02A-alignment", "V3-02A-oracles"))
    decision = "REPAIR" if repair else "PENDING"
    if summary is not None:
        f = summary["failure"]
        lines += ["", "## Error categories of the original head (share of references [95% family interval])", "",
                  "| Condition | Angle | " + " | ".join(dg.CATEGORIES) + " |",
                  "|---|---|" + "---|" * len(dg.CATEGORIES)]
        g = f[(f.model == "original") & (f.source == "own")]
        for (cond, angle), h in g.groupby(["condition", "angle"], sort=False):
            if cond in ("clean", "nominal_counted", COMPOSITE):
                h = h.set_index("category")
                lines.append(f"| {cond} | {angle} | " + " | ".join(f"{h.loc[c, 'share_count']:.3f}"
                                                                     for c in dg.CATEGORIES) + " |")
        mg = summary["margins"]
        mg = mg[(mg.model == "original") & (mg.metric == "irap_px2") & (mg.angle == "all")]
        lines += ["", "## Content controls (original head, IR-AP, all angles)", "",
                  "| Condition | Comparison | Margin [95%] | Families > 0 |", "|---|---|---|---|"]
        for r in mg.itertuples():
            lines.append(f"| {r.condition} | {r.comparison} | {r.estimate:+.4f} [{r.low_95:+.4f}, {r.high_95:+.4f}] "
                         f"| {r.families_positive}/7 |")
        o = summary["oracles"]
        o = o[(o.condition == "clean") & (o.tolerance_px == 2.0)]
        lines += ["", "## Oracle ceilings on clean frames (2 px)", "",
                  "| Oracle | NMS px | Angle | AP | Recall@0.5 | Attainable recall |", "|---|---|---|---:|---:|---:|"]
        for r in o.itertuples():
            lines.append(f"| {r.oracle} | {r.nms_px} | {r.angle} | {r.ap_px2:.4f} | {r.recall_op_px2:.4f} | "
                         f"{r.attainable_recall_px2:.4f} |")
        sw = summary["sweep"]
        sw = sw[(sw.condition == "clean")]
        lines += ["", "## Decoder sweep (original head, clean)", "",
                  "| NMS px | Angle | AP | Recall@0.5 | Attainable recall | Candidates/frame |", "|---|---|---:|---:|---:|---:|"]
        for r in sw.itertuples():
            lines.append(f"| {r.nms_px:g} | {r.angle} | {r.ap_px2:.4f} | {r.recall_op_px2:.4f} | "
                         f"{r.attainable_recall_px2:.4f} | {r.candidates_per_frame:.0f} |")
        mis = summary["mis"]
        req = mis[mis.required].sort_values("high_95")
        weakest = f"; weakest {req.iloc[-1].variant} in {req.iloc[-1].condition} (upper bound " \
            f"{req.iloc[-1].high_95:+.4f})" if len(req) else ""
        lines += ["", "## Template misalignment tests", "",
                  f"- Required variants detected: {int(req.detected.sum())}/{len(req)}{weakest}.",
                  "", ("Retrospective diagnostics on the seven open development families. Visibility tags mean "
                       "'low evidence under this diagnostic', never 'invisible'. I_ref is a potential-derived peak "
                       "height. The scientific reading stays PENDING until the agent has verified this evidence.")]
    write_json(out / "decision.json", {"stage": STAGE, "engineering": engineering, "scientific_decision": decision,
                                       "reason": ("alignment or oracle checks failed: repair before neural "
                                                  "comparisons") if repair else
                                       "diagnostic evidence; the agent verifies it and ranks the bottlenecks"},
               roots)
    write_text(out / "REPORT.md", "\n".join(lines) + "\n", roots)
    write_json(out / "stage.json", {"stage": STAGE, "title": TITLE, "run_id": out.name, "engineering": engineering,
                                    "scientific_decision": decision, "checks": list(checks.rows.values()),
                                    "failure": failure[-4000:] if failure else ""}, roots)
