"""V3 Stage 3B: the five archived Stage 1A encoders under the locked Stage 3A readouts (V3.4 amendment).

Supervised heads on frozen tokens only (no SSL, no encoder gradient, no fresh validation or test frame, no
re-selection). The registered matrix (amendment Section 2.1) crosses the original DINOv3 encoder and the four archived
SSL encoders at 500 updates (physical views and Poisson only, seeds 0 and 1) with the locked detectors H0/e050
(historical reference), H0/e020 (matched budget) and H1/e020 (H*), and the secondary strength head H2/e020 (H_I).
IMG/e020 and IMG/e050 are the encoder-free benchmark. One allocation runs registered, resumable steps; each writes a
receipt bound to the plan fingerprint (identical resume only):

1. **Inputs** (A100): the pins (amendment, freeze r2, the verified 1A/2A/2B/3A snapshots, the V2 archive of the five
   encoders and their H0 fits); the training frames and dense targets, which must equal Stage 3A's sealed record; the
   original encoder's block-2 training tokens, which must equal V2's feature cache.
2. **Per SSL encoder** (A100): its block-2 tokens (V2's extraction), the fits under Stage 3A's recipe and start (H0 to
   50 epochs, H1 and H2 to 20), with H0 reproducing the archived per-update history bitwise; the predictions on the six
   conditions (H0 e050 must equal the Stage 1A candidates) and the mean training maps.
3. **Scoring** (CPU): the full Stage 1 partitions of H0/e020, H0/e050 and H1/e020 of every SSL encoder (H2's strength
   at H1's decoded matches), the wrong-frame and mean-map controls of all five encoders, and the reuse checks (the
   original encoder's and IMG's Stage 3A partitions and controls rescored bitwise).
4. **Summary**: scores, encoder contrasts under each locked detector (seed-paired inside every family draw), head
   effects within encoders, head-by-encoder interactions, the strength endpoint, IMG gaps, mechanism endpoints,
   visibility and overlap strata, audits, and the Stage 1 hierarchy's reading per detector (PENDING until the agent
   verifies the job).

The original encoder is not refitted: its H0/H1/H2 evidence is the verified Stage 3A snapshot, and every H0/e050 draw
is the verified Stage 1A evidence (the SSL replays must reproduce it).

Outputs in ``reports/v3/stage_03b/job_<id>/`` (see ``REPORT.md`` there).

.. code-block:: python

    # on the allocated A100 (slurm/v3_stage03b_encoders.sbatch):
    encoders("configs/pilot_v3.yaml", "job_123", workers=16)
"""

import fcntl
import json
import os
import platform
import resource
import socket
import time
import traceback
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dinoexplora_pilot.v3 import diagnostics as dg
from dinoexplora_pilot.v3 import metrics, scoring
from dinoexplora_pilot.v3 import readout as ro
from dinoexplora_pilot.v3 import representation as rep
from dinoexplora_pilot.v3 import stage03a as s3a
from dinoexplora_pilot.v3.common import (
    V3Roots,
    clean,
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
    found_arrays,
    frame_arrays,
    interval,
    load_base,
    load_candidates,
    pinned,
    seal_step,
    snapshot_sums,
    split_frames,
    step_done,
)

TITLE = "Stage 3B: the archived Stage 1A encoders under the locked Stage 3A readouts (V3.4)"
STAGE = "3B"
CHECK_IDS = ("V3-03B-fixtures", "V3-03B-inputs", "V3-03B-parity", "V3-03B-identity", "V3-03B-encoder",
             "V3-03B-fits", "V3-03B-reuse", "V3-03B-integrity", "V3-03B-consistency", "V3-03B-summary")
MODELS = ("original", "early_physical_s0_u500", "early_physical_s1_u500", "early_poisson_only_s0_u500",
          "early_poisson_only_s1_u500")
SSL_MODELS = MODELS[1:]
SEEDS = (0, 1)
# (label, left arm, right arm): seed s of the left arm is paired with seed s of the right (original repeats).
ENCODER_CONTRASTS = (("physical - original", "physical", "original"),
                     ("poisson_only - original", "poisson_only", "original"),
                     ("physical - poisson_only", "physical", "poisson_only"))
# Within-encoder head effects: (label, minuend, subtrahend, reading).
HEAD_CONTRASTS = (("H1/e020 - H0/e020", ("H1", 20), ("H0", 20), "offset refinement at a matched budget"),
                  ("H1/e020 - H0/e050", ("H1", 20), ("H0", 50), "the locked H* against the historical reference"))
# Every SSL encoder's predictions (H2's decoded candidates equal H1's; checked) and its own full partitions.
PREDICTIONS = (("H0", 20), ("H0", 50), ("H1", 20), ("H2", 20))
FULL = (("H0", 20), ("H0", 50), ("H1", 20))
FIT_EPOCHS = {"H0": 50, "H1": 20, "H2": 20}
# Content controls of every encoder on the clean frames: (kind, head, epochs, coordinate mode).
CONTROLS = tuple((kind, h, b, mode) for h, b, mode in (("H0", 20, "anchor"), ("H0", 50, "anchor"),
                                                        ("H1", 20, "refined")) for kind in ("wrong", "mean"))
# Metrics of the interaction, IMG-gap and strata tables (the full set is in scores.csv and encoder_contrasts.csv).
FOCUS_METRICS = ("irap_px2__frame_balanced__linear", "ap_px2", "recall_at_p0.25_px2__frame_balanced__linear",
                 "wrecall_op_px2__frame_balanced__linear", "recall_weakest_group_op_px2",
                 "recall_strongest_group_op_px2", "fp_per_frame_op_px2", "precision_op_px2")
SAME_AS_3A = ("frames", "order_sha256", "s_train", "pos_weight", "S_pixels", "B_pixels", "S_mismatch_train",
              "S_mismatch_development", "references_train", "I_ref_floor", "perfect_offsets_real_ok", "probe_seed",
              "order_seed", "batch", "optimizer")


def det(head_id: str, budget: int) -> str:
    """``H1/e020``.

    .. code-block:: python

        det("H0", 50)   # 'H0/e050'
    """
    return f"{head_id}/{s3a.epoch_label(budget)}"


def arm_seed(model: str) -> tuple[str, int]:
    """Arm and seed of a registered encoder (``original`` has seed -1; IMG is encoder-free).

    .. code-block:: python

        arm_seed("early_poisson_only_s1_u500")   # ('poisson_only', 1)
    """
    if model in ("original", "IMG"):
        return model, -1
    arm = "physical" if model.startswith("early_physical") else "poisson_only"
    return arm, int(model.split("_s")[-1][0])


def members(arm: str) -> list[str]:
    """The encoders of one arm in seed order (``original`` repeats, so every seed has its own pair).

    .. code-block:: python

        members("physical")   # ['early_physical_s0_u500', 'early_physical_s1_u500']
    """
    if arm == "original":
        return ["original"] * len(SEEDS)
    return [f"early_{arm}_s{s}_u500" for s in SEEDS]


# ---------------------------------------------------------------------------------------------------------------------
# Pure helpers (fixtures and the independent checker reproduce these definitions)
# ---------------------------------------------------------------------------------------------------------------------


def seed_pair(left: Sequence[np.ndarray], right: Sequence[np.ndarray]) -> tuple[np.ndarray, list[float]]:
    """Paired seed differences averaged inside every row (point, resamples and family rows), and each seed's point.

    The Stage 1A estimator: seed ``s`` of the left arm minus seed ``s`` of the right arm, averaged over the seeds
    inside each family draw, so both seeds share every resample.

    .. code-block:: python

        d, seeds = seed_pair([phys_s0, phys_s1], [orig, orig])
    """
    diffs = [np.asarray(a, np.float64) - np.asarray(b, np.float64) for a, b in zip(left, right, strict=True)]
    return np.mean(diffs, axis=0), [float(d[0]) for d in diffs]


def delta_reading(low: float, high: float, delta: float) -> str:
    """Where a paired interval lies against the planning delta (Stage 1A wording).

    .. code-block:: python

        delta_reading(-0.002, 0.004, 0.01)   # 'upper bound below planning delta'
    """
    if high < delta:
        return "upper bound below planning delta"
    return "spans planning delta" if low < delta else "lower bound at or above planning delta"


def contrast_row(d: np.ndarray, seeds: Sequence[float], n_draws: int, delta: float | None = None,
                 **keys: Any) -> dict[str, Any]:
    """One paired-contrast row: keys, per-seed points, the interval summary and (primary metric) the planning delta.

    .. code-block:: python

        row = contrast_row(d, seeds, 2000, 0.01, comparison="physical - original")
    """
    row = {**keys, **{f"seed{i}": v for i, v in enumerate(seeds)}, **interval(np.asarray(d, np.float64), n_draws)}
    row["interval_vs_planning_delta"] = "" if delta is None else delta_reading(row["low_95"], row["high_95"], delta)
    return row


def primary_label(row: Mapping[str, Any], delta: float) -> str:
    """The registered primary reading of one paired contrast (master Section 9.1, step 2).

    ``MEETS_PLANNING_GAIN``: estimate >= delta, every seed's paired difference > 0 and the lower bound > 0.
    ``BELOW_PLANNING_GAIN``: the upper bound < delta (no meaningful gain for this protocol). Otherwise
    ``UNDETERMINED`` (the interval includes the target). NaN bounds never meet a criterion.

    .. code-block:: python

        primary_label({"estimate": 0.02, "low_95": 0.01, "high_95": 0.03, "seeds": [0.02, 0.02]}, 0.01)
    """
    if row["estimate"] >= delta and all(s > 0 for s in row["seeds"]) and row["low_95"] > 0:
        return "MEETS_PLANNING_GAIN"
    if row["high_95"] < delta:
        return "BELOW_PLANNING_GAIN"
    return "UNDETERMINED"


def supported(row: Mapping[str, Any]) -> bool:
    """Consistent positive seed differences and a paired interval above zero (hierarchy step 4).

    .. code-block:: python

        supported({"low_95": 0.001, "seeds": [0.01, 0.02]})   # True
    """
    return bool(all(s > 0 for s in row["seeds"]) and row["low_95"] > 0)


def stage1_reading(c: Mapping[str, Mapping[str, Any]], rules: Mapping[str, float]) -> dict[str, Any]:
    """The Stage 1 decision hierarchy for one locked detector, as a pure rule on its composite paired contrasts.

    ``c`` holds rows (``estimate``, ``low_95``, ``high_95``, ``seeds``) keyed ``primary``, ``ap``, ``weakest`` and
    ``intensity_recall`` (physical - original), ``poisson`` (Poisson only - original) and ``physical_poisson``.
    ``rules`` holds ``planning_delta``, ``ap_guard``, ``weakest_guard`` and ``intensity_recall_planning``.

    Reading: ``NO_MEANINGFUL_GAIN`` if the primary upper bound lies below the planning delta; ``ADVANCE`` only if the
    primary meets the planning gain, both guards hold (lower bounds above their margins) and the intensity recall
    gain at the operating point meets its planning value with a lower bound above 0; ``INCONCLUSIVE`` otherwise.
    Adaptation (Poisson - original) and physical-specific value (physical - Poisson) are read separately.

    .. code-block:: python

        stage1_reading(rows, cfg["stage03b"]["decision"])["reading"]
    """
    delta = float(rules["planning_delta"])
    primary = primary_label(c["primary"], delta)
    guards = {"ap": bool(c["ap"]["low_95"] > float(rules["ap_guard"])),
              "weakest": bool(c["weakest"]["low_95"] > float(rules["weakest_guard"]))}
    ir = c["intensity_recall"]
    recall_met = bool(ir["estimate"] >= float(rules["intensity_recall_planning"]) and ir["low_95"] > 0)
    if primary == "BELOW_PLANNING_GAIN":
        reading, reason = "NO_MEANINGFUL_GAIN", "the physical - original IR-AP upper bound lies below the planning delta"
    elif primary == "MEETS_PLANNING_GAIN" and all(guards.values()) and recall_met:
        reading, reason = "ADVANCE", "planning gain with positive seeds, guards and the intensity recall gain met"
    else:
        missing = ([] if primary == "MEETS_PLANNING_GAIN" else ["the interval includes the planning delta"]) + \
            [f"{k} guard" for k, ok in guards.items() if not ok] + \
            ([] if recall_met or primary != "MEETS_PLANNING_GAIN" else ["intensity recall gain"])
        reading, reason = "INCONCLUSIVE", "; ".join(missing)
    return {"primary": primary, "seeds_positive": all(s > 0 for s in c["primary"]["seeds"]), "guards": guards,
            "intensity_recall_met": recall_met, "poisson_primary": primary_label(c["poisson"], delta),
            "adaptation_supported": supported(c["poisson"]),
            "physical_poisson_primary": primary_label(c["physical_poisson"], delta),
            "physical_specific_supported": supported(c["physical_poisson"]), "reading": reading, "reason": reason}


def worst_difference(a: np.ndarray, b: np.ndarray) -> float:
    """Largest absolute difference of two arrays; a different shape or NaN layout is infinite.

    .. code-block:: python

        worst_difference(np.array([1.0, np.nan]), np.array([1.0, np.nan]))   # 0.0
    """
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a.shape != b.shape or not np.array_equal(np.isfinite(a), np.isfinite(b)):
        return float("inf")
    both = np.isfinite(a)
    return float(np.max(np.abs(a[both] - b[both]))) if both.any() else 0.0


def anchors_inside(table: pd.DataFrame, alphas: np.ndarray) -> int:
    """Decoded anchors outside their frame's decode mask (``_mask`` of its effective semiangle); must be 0.

    .. code-block:: python

        anchors_inside(pd.read_parquet(path), frames.semiangle_effective_mrad.to_numpy())
    """
    a = np.asarray(alphas, np.float64)[table.frame_index.to_numpy(np.int64)]
    r, c = table.anchor_row.to_numpy(np.int64), table.anchor_col.to_numpy(np.int64)
    outside = 0
    for u in np.unique(a):
        sel = a == u
        outside += int((~_mask(float(u))[r[sel], c[sel]]).sum())
    return outside


def stratum_draws(hit: np.ndarray, family: np.ndarray, select: np.ndarray, multiplicity: np.ndarray) -> np.ndarray:
    """Reference recall of one stratum for every row of family multiplicities (pooled hits over pooled references).

    .. code-block:: python

        stratum_draws(hit, fam_ref, tag == 0, base.multiplicity)
    """
    n_f = np.atleast_2d(multiplicity).shape[1]
    refs = np.bincount(family[select], minlength=n_f).astype(np.float64)
    hits = np.bincount(family[select & hit], minlength=n_f).astype(np.float64)
    return metrics.ratio_draws(hits, refs, multiplicity)


# ---------------------------------------------------------------------------------------------------------------------
# Plan, pins and job context
# ---------------------------------------------------------------------------------------------------------------------


def readout_settings(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Stage 3A's registered settings with Stage 3B's heads and block-2 extraction (recipe, targets, decoding and
    scoring unchanged).

    .. code-block:: python

        st = readout_settings(cfg)   # st["heads"] == ["H0", "H1", "H2"]
    """
    return {**cfg["stage03a"], "heads": ["H0", "H1", "H2"], "blocks": [int(b) for b in cfg["stage03b"]["blocks"]]}


def make_plan(cfg: Mapping[str, Any], run_id: str) -> dict[str, Any]:
    """The registered Stage 3B plan; its fingerprint binds every step receipt (identical resume only).

    .. code-block:: python

        plan = make_plan(cfg, "job_123")
    """
    st = {k: v for k, v in cfg["stage03b"].items() if k != "workers"}
    return {"stage": STAGE, "run_id": run_id, "settings": st,
            "stage03a_settings": {k: v for k, v in cfg["stage03a"].items() if k != "workers"},
            "readout_version": ro.VERSION, "representation_version": rep.VERSION, "diagnostics_version": dg.VERSION,
            "metric_spec_sha256": fingerprint(metrics.specification(cfg["stage01"]["metrics"])),
            "physical_weights": cfg["stage01"]["physical_weights"], "code": _module_files(),
            "v2_config_sha256": cfg["paths"]["v2_config_sha256"], "models": list(MODELS),
            "matrix": {"detectors": [det(h, b) for h, b in FULL], "strength": det("H2", 20),
                       "img": [det(h, b) for h, b in cfg["stage03b"]["img"]], "new_fits": list(SSL_MODELS),
                       "reused": {"original": "verified Stage 3A snapshot", "H0/e050 draws": "verified Stage 1A",
                                  "IMG": "verified Stage 3A snapshot"}},
            "resources": {"request": "1 A100 40 GB, 32 CPUs, 2 h (shared QOS)",
                          "estimate": ("inputs ~10-12 min; per SSL encoder tokens, fits and predictions ~3 min "
                                       "(4 encoders ~12 min); scoring ~15-18 min; summary ~3 min; notebook and "
                                       "checker ~8-10 min: about 0.8-0.9 A100-h"),
                          "storage_estimate_GB": 1.6}}


def verify_pins(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """The amendment, freeze r2, the verified Stage 3A snapshot with its locked selections, and the V2 archive of the
    five encoders and their H0 fits, each as pinned.

    .. code-block:: python

        pins = verify_pins(cfg)
        pins["selection"]["detector"]["selected"]   # 'H1/e020'
    """
    st = cfg["stage03b"]
    require(tuple(st["models"]) == MODELS, "Stage 3B models differ from the registered five Stage 1A encoders")
    require([tuple(x) for x in st["detectors"]] == [("H0", 50), ("H0", 20), ("H1", 20)]
            and tuple(st["strength_head"]) == ("H2", 20) and [tuple(x) for x in st["img"]] == [("IMG", 20), ("IMG", 50)],
            "the registered Stage 3B matrix changed")
    am = st["amendment"]
    require(sha256_file(am["path"]) == am["sha256"], "the V3.4 amendment changed")
    proposal = s3a.verify_freeze(cfg["stage03a"])
    a = st["stage03a"]
    snap = Path(a["snapshot"])
    require(sha256_file(snap / "SHA256SUMS") == a["sha256sums_sha256"], "verified Stage 3A snapshot changed")
    sums = snapshot_sums(snap)
    selection = read_json(pinned(snap, "head_selection.json", sums))
    require(selection["detector"]["selected"] == a["detector"] and selection["strength"].get("selected")
            == a["strength"], "the locked Stage 3A selections differ from the registered H* and H_I")
    src = Path(cfg["stage01"]["source"]["reports"])
    require(sha256_file(src / "encoders.json") == st["source"]["encoders_json_sha256"], "archived encoders.json changed")
    require(sha256_file(src / "plan.json") == st["source"]["plan_json_sha256"], "archived plan.json changed")
    for model, spec in st["models"].items():
        folder = src / "evaluation" / model
        require(sha256_file(folder / "fit.json") == spec["fit_sha256"], f"{model}: archived fit.json changed")
        require(sha256_file(folder / "fit_history.csv") == spec["history_sha256"],
                f"{model}: archived fit_history.csv changed")
    return {"snapshot": snap, "sums": sums, "selection": selection, "proposal_revision": proposal["revision"],
            "plan3a": read_json(pinned(snap, "plan.json", sums)), "inputs3a": read_json(pinned(snap, "inputs.json",
                                                                                              sums)),
            "source": src}


def encoder_job(job: s3a.Job, model: str) -> s3a.Job:
    """A per-encoder context sharing the job's plan, inputs and pool; its evidence lives in ``encoders/<model>/``.

    .. code-block:: python

        sub = encoder_job(job, "early_physical_s0_u500")
    """
    out = job.roots.guard(job.out / "encoders" / model)
    out.mkdir(parents=True, exist_ok=True)
    return replace(job, model=model, out=out, encoder=None, train=None, cache=dict(job.cache))


def model_root(job: s3a.Job, pins: Mapping[str, Any], model: str) -> Path:
    """Where an encoder's candidates and partitions live: the Stage 3A snapshot (original) or this job.

    .. code-block:: python

        model_root(job, pins, "original")   # .../verified_job63381268
    """
    return Path(pins["snapshot"]) if model == "original" else job.out / "encoders" / model


# ---------------------------------------------------------------------------------------------------------------------
# GPU steps: fits, parity and predictions of one SSL encoder
# ---------------------------------------------------------------------------------------------------------------------


def fit_encoder(sub: s3a.Job) -> dict[str, dict[str, Any]]:
    """Stage 3A's fits on this encoder's tokens: H0 to 50 epochs, H1 and H2 to 20 (one receipt each).

    .. code-block:: python

        fits = fit_encoder(sub)
    """
    fits = {}
    for head_id, epochs in FIT_EPOCHS.items():
        step = f"fit_{head_id}"
        done = step_done(sub.out, step, sub.identity)
        if done is None:
            budgets = [b for b in s3a.BUDGETS if b <= epochs]
            paths, record = s3a.fit_head(replace(sub, st={**sub.st, "budgets_epochs": budgets}), head_id)
            seal_step(sub.out, step, sub.identity, paths, sub.roots, {"record": record})
            done = step_done(sub.out, step, sub.identity)
        fits[head_id] = done["record"]
        log(f"{sub.model}: {head_id} fit to {epochs} epochs ({fits[head_id]['seconds']:.0f} s)")
    return fits


def encoder_parity(sub: s3a.Job, fits: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """H0 on this encoder against its archived physical-transfer fit: V1's start, the registered batch orders, the
    50-epoch state of ``fit.json`` and the whole per-update history (batch, state, loss, eligible pixels, gradient).

    .. code-block:: python

        rows = encoder_parity(sub, fits)
    """
    anchors = sub.st["h0_parity"]
    folder = Path(sub.cfg["stage01"]["source"]["reports"]) / "evaluation" / sub.model
    history = pd.read_csv(sub.out / "heads" / "H0" / "history.csv")
    archived = pd.read_csv(folder / "fit_history.csv")
    head_state = read_json(folder / "fit.json")["head_state"]
    m = sub.model
    rows = [{"model": m, "check": "H0 start equals V1 canonical_head", "expected": anchors["initial_state"],
             "observed": fits["H0"]["initial_center"], "ok": fits["H0"]["initial_center"] == anchors["initial_state"]}]
    for b in s3a.BUDGETS:
        a = anchors[s3a.epoch_label(b)]
        order = fingerprint(history.batch_sha256.iloc[:int(a["updates"])].tolist())
        rows.append({"model": m, "check": f"H0 {s3a.epoch_label(b)} batch order", "expected": a["batch_order"],
                     "observed": order, "ok": order == a["batch_order"]})
    state = history.center_sha256.iloc[-1] if len(history) else ""
    rows.append({"model": m, "check": "H0 e050 state equals the archived fit (fit.json head_state)",
                 "expected": head_state, "observed": state, "ok": state == head_state})
    same = len(archived) == len(history)
    for col, mine in (("batch_sha256", "batch_sha256"), ("state_sha256", "center_sha256"), ("loss", "loss"),
                      ("eligible_pixels", "eligible_pixels"), ("grad_norm", "grad_norm")):
        eq = same and bool((archived[col].to_numpy() == history[mine].to_numpy()).all())
        rows.append({"model": m, "check": f"H0 per-update {col} equals the archived history",
                     "expected": f"{len(archived)} updates", "observed": "equal" if eq else "differs", "ok": eq})
    return rows


def predict_encoder(sub: s3a.Job) -> tuple[list[Path], dict[str, Any]]:
    """H0 e020/e050, H1 e020 and H2 e020 of one SSL encoder on the six conditions (decoded tables), its mean training
    maps, the Stage 1A replay parity of H0 e050 and the branch identities.

    .. code-block:: python

        paths, record = predict_encoder(sub)
    """
    import torch

    run, base = sub.run, sub.base
    dev = run.device
    s_train = sub.train.s_train
    paths: list[Path] = []
    rows, parity, identity = [], [], []
    seconds = {det(h, b): 0.0 for h, b in PREDICTIONS}
    before = s3a.encoder_state(sub)
    ids = base.frames["clean"].logical_id.tolist()
    sums = snapshot_sums(base.snapshot)
    heads = {(h, b): s3a.load_state(sub, h, b, dev) for h, b in PREDICTIONS}
    for cond in sub.st["conditions"]:
        f = base.frames[cond]
        n = len(f)
        alphas = f.semiangle_effective_mrad.to_numpy(np.float64)
        images = sub.inputs.conditions[cond].images
        tokens = s3a.extract(sub, images)
        tables: dict[tuple[str, int], pd.DataFrame] = {}
        digests: dict[tuple[str, int], dict[str, str]] = {}
        for h, b in PREDICTIONS:
            started = time.monotonic()
            center, offset, strength = s3a.predict_maps(sub, heads[(h, b)], h, s3a.head_inputs(h, tokens, images), n)
            digests[(h, b)] = {"center": s3a._map_digest(center), "offset": s3a._map_digest(offset),
                               "strength": s3a._map_digest(strength)}
            decoded = sub.map(s3a._decode_worker, [(center[i], float(alphas[i]), None if offset is None else offset[i],
                                                    None if strength is None else strength[i], s_train)
                                                   for i in range(n)])
            table = s3a.decoded_table(decoded)
            path = sub.roots.guard(s3a.cand_path(sub.out, h, b, cond))
            path.parent.mkdir(parents=True, exist_ok=True)
            write_parquet(path, table, sub.roots)
            paths.append(path)
            tables[(h, b)] = table
            seconds[det(h, b)] += time.monotonic() - started
            rows.append({"model": sub.model, "head": h, "budget": b, "condition": cond, "candidates": len(table),
                         "primary": int((table.score >= sub.ms.threshold).sum()),
                         "nonfinite_center": int((~np.isfinite(center)).sum()),
                         "nonfinite_offset": int((~np.isfinite(offset)).sum()) if offset is not None else 0,
                         "nonfinite_strength": int((~np.isfinite(strength)).sum()) if strength is not None else 0,
                         **{f"{k}_sha256": v for k, v in digests[(h, b)].items()}})
            del center, offset, strength, decoded
            if (h, b) == ("H0", 50):
                # Replay identity: the refitted H0 e050 reproduces this encoder's Stage 1A candidates bitwise.
                t1a, slices = load_candidates(pinned(base.snapshot, f"evidence/{sub.model}/{cond}/candidates.parquet",
                                                     sums), ids)
                exp = found_arrays(t1a, slices)
                mine = [np.column_stack([d["anchor_row"], d["anchor_col"], d["score"]]).astype(np.float64)
                        for d in s3a.decoded_lists(path, n)]
                equal = sum(len(x) == len(e) and np.array_equal(x[:, :2], e[:, :2])
                            and np.array_equal(x[:, 2].astype(np.float32), e[:, 2].astype(np.float32))
                            for x, e in zip(mine, exp, strict=True))
                parity.append({"model": sub.model, "check": f"H0 e050 candidates equal Stage 1A ({cond})",
                               "expected": f"{n} frames", "observed": f"{equal} frames", "ok": equal == n})
        e020 = ("H0", 20)
        for h, cols in (("H1", ("anchor_row", "anchor_col", "score")),
                        ("H2", ("anchor_row", "anchor_col", "score"))):
            identity.append({"model": sub.model, "check": f"{h} centre map equals H0 e020 ({cond})",
                             "ok": digests[(h, 20)]["center"] == digests[e020]["center"]})
            identity.append({"model": sub.model, "check": f"{h} anchors and scores equal H0 e020 ({cond})",
                             "ok": s3a.same_decoded(tables[(h, 20)], tables[e020], cols)})
        identity.append({"model": sub.model, "check": f"H2 offset map equals H1 ({cond})",
                         "ok": digests[("H2", 20)]["offset"] == digests[("H1", 20)]["offset"]})
        identity.append({"model": sub.model, "check": f"H2 decoded candidates equal H1 ({cond})",
                         "ok": s3a.same_decoded(tables[("H2", 20)], tables[("H1", 20)],
                                                ("anchor_row", "anchor_col", "score", "row", "col"))})
        del tokens, tables
        torch.cuda.empty_cache()
        log(f"{sub.model}: predictions on {cond} done")
    # Mean training maps of the content controls (anchor and refined), as in Stage 3A.
    for h, b in FULL:
        path = sub.roots.guard(sub.out / "candidates" / h / s3a.epoch_label(b) / "mean_map.parquet")
        write_parquet(path, s3a.mean_map_table(sub, heads[(h, b)], h), sub.roots)
        paths.append(path)
    record = {"maps": rows, "parity": parity, "identity": identity, "encoder_before": before,
              "encoder_after": s3a.encoder_state(sub), "seconds": seconds}
    return paths, record


# ---------------------------------------------------------------------------------------------------------------------
# CPU scoring
# ---------------------------------------------------------------------------------------------------------------------


def _full_worker(task: Mapping[str, Any]) -> dict[str, Any]:
    """Worker: one Stage 3A full partition, tagged with its encoder (or ``reuse`` for the rescoring checks)."""
    return {**s3a._full(task), "model": task["model"]}


def _light_worker(task: Mapping[str, Any]) -> dict[str, Any]:
    """Worker: one Stage 3A light task, tagged with its encoder."""
    return {**s3a._light(task), "model": task["model"]}


def _full_common(job: s3a.Job) -> dict[str, Any]:
    base = job.base
    return {"ms": job.ms, "n_families": len(base.families), "weights": base.weights,
            "multiplicity": base.multiplicity, "edges": job.cache["edges"], "angles": [int(a) for a in job.st["angles"]],
            "s_train": job.cache["inputs"]["s_train"], "floor": job.cache["inputs"]["I_ref_floor"]}


def _full_task(job: s3a.Job, model: str, root: Path, head_id: str, budget: int, cond: str,
               strength: Mapping[str, Path]) -> dict[str, Any]:
    f = job.base.frames[cond]
    return {**_full_common(job), "model": model, "key": s3a.full_key(head_id, budget, cond),
            "frames": f.assign(dq_row=f.q_step_inv_A, dq_col=f.q_step_inv_A),
            "references": job.base.snapshot / "evidence" / "references" / f"{cond}.parquet",
            "candidates": s3a.cand_path(root, head_id, budget, cond), "refined": head_id in ro.OFFSET_HEADS,
            "grid": cond == "clean", "strength": dict(strength)}


def full_tasks(job: s3a.Job, subs: Mapping[str, s3a.Job]) -> list[dict[str, Any]]:
    """Every SSL encoder's full partitions (H0/e020, H0/e050, H1/e020 x six conditions) not yet sealed.

    .. code-block:: python

        tasks = full_tasks(job, subs)
    """
    tasks = []
    for model in SSL_MODELS:
        sub = subs[model]
        for h, b in FULL:
            for cond in job.st["conditions"]:
                if step_done(sub.out, s3a.full_key(h, b, cond), job.identity):
                    continue
                strength = {"H2": s3a.cand_path(sub.out, "H2", 20, cond)} if h == "H1" else {}
                tasks.append(_full_task(job, model, sub.out, h, b, cond, strength))
    return tasks


def reuse_tasks(job: s3a.Job, snap: Path) -> list[dict[str, Any]]:
    """The scoring-compatibility checks: the original encoder's H1/e020 and IMG/e020 clean partitions of the Stage 3A
    snapshot rescored here from their saved candidates (must equal the snapshot bitwise).

    .. code-block:: python

        tasks = reuse_tasks(job, pins["snapshot"])
    """
    return [_full_task(job, "reuse", snap, "H1", 20, "clean", {"H2": s3a.cand_path(snap, "H2", 20, "clean")}),
            _full_task(job, "reuse", snap, "IMG", 20, "clean", {"IMG": s3a.cand_path(snap, "IMG", 20, "clean")})]


def compare_reuse(r: Mapping[str, Any], snap: Path, sums: Mapping[str, str]) -> list[dict[str, Any]]:
    """A rescored Stage 3A partition against its sealed files: draws, family rows, angle strata, strength, audits.

    .. code-block:: python

        rows = compare_reuse(_full_worker(task), pins["snapshot"], pins["sums"])
    """
    _, head_id, e, cond = r["key"].split("__")
    rel = f"partitions/{head_id}/{e}/{cond}"
    rows = []

    def add(what: str, worst: float) -> None:
        rows.append({"check": f"{head_id}/{e} {cond} rescored: {what}", "max_abs_diff": worst, "ok": worst <= 1e-12})

    with np.load(pinned(snap, f"{rel}/draws.npz", sums)) as z:
        keys_ok = set(z.files) == set(r["draws"])
        add("draws", max([worst_difference(z[k], r["draws"][k]) for k in z.files] or [np.inf]) if keys_ok else np.inf)
    fam = pd.read_csv(pinned(snap, f"{rel}/families.csv", sums))
    num = [c for c in fam.select_dtypes("number").columns if c in r["families"]]
    add("family rows", worst_difference(fam[num].to_numpy(), r["families"][num].to_numpy()) if num else np.inf)
    light = s3a._npz(pinned(snap, f"{rel}/light.npz", sums))
    add("angle strata", max(worst_difference(v, r["light"][a][k]) for a, d in light.items() for k, v in d.items()))
    for src, s in r["strength"].items():
        with np.load(pinned(snap, f"{rel}/strength_{src}.npz", sums)) as z:
            add(f"strength {src}", max(worst_difference(z[k], s["draws"][k]) for k in z.files))
    extras = read_json(pinned(snap, f"{rel}/extras.json", sums))
    # The rescored audit through the same JSON encoding as the sealed extras.json.
    same_audit = extras.get("audit") == json.loads(json.dumps(clean(r.get("audit"))))
    same_grid = extras.get("grid") == {k: v.tolist() for k, v in r.get("grid", {}).items()}
    add("collision audit and grid counts", 0.0 if same_audit and same_grid else np.inf)
    return rows


def light_tasks(job: s3a.Job, subs: Mapping[str, s3a.Job], pins: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The wrong-frame and mean-map controls (H0 e020/e050 anchors, H1 e020 refined) of all five encoders on the
    clean frames; the original's sources are the Stage 3A snapshot (their 3A draws must be reproduced).

    .. code-block:: python

        tasks = light_tasks(job, subs, pins)
    """
    base = job.base
    common = {"settings": job.s, "multiplicity": base.multiplicity, "n_families": len(base.families),
              "angles": [int(a) for a in job.st["angles"]], "donor_index": base.donor_index}
    clean = base.frames["clean"]
    ref_clean = base.snapshot / "evidence" / "references" / "clean.parquet"
    tasks = []
    for model in MODELS:
        if step_done(subs[model].out, "light", job.identity):
            continue
        root = model_root(job, pins, model)
        for kind, h, b, mode in CONTROLS:
            e = s3a.epoch_label(b)
            source = s3a.cand_path(root, h, b, "clean") if kind == "wrong" else \
                root / "candidates" / h / e / "mean_map.parquet"
            if model == "original":
                pinned(root, source.relative_to(root).as_posix(), pins["sums"])
            tasks.append({**common, "model": model, "kind": kind, "label": f"{kind}__{h}__{e}__{mode}__clean",
                          "source": source, "refined": mode == "refined", "frames": frame_arrays(clean),
                          "references": ref_clean, "tags": None})
    return tasks


def scoring_pass(job: s3a.Job, subs: Mapping[str, s3a.Job], pins: Mapping[str, Any]) -> None:
    """The SSL full partitions (one receipt each, resumable), the reuse rescoring (one receipt) and the controls
    (one receipt per encoder).

    .. code-block:: python

        scoring_pass(job, subs, pins)
    """
    tasks = full_tasks(job, subs)
    reuse = [] if step_done(job.out, "reuse_rescoring", job.identity) else reuse_tasks(job, pins["snapshot"])
    log(f"scoring: {len(tasks)} full partitions and {len(reuse)} reuse rescorings to run")
    started = time.monotonic()
    rows: list[dict[str, Any]] = []
    run = [*reuse, *tasks]
    results = job.pool.imap_unordered(_full_worker, run) if job.pool else map(_full_worker, run)
    for k, r in enumerate(results, 1):
        if r["model"] == "reuse":
            rows += compare_reuse(r, pins["snapshot"], pins["sums"])
        else:
            s3a.save_full(subs[r["model"]], r)
        log(f"scoring: {r['model']} {r['key']} done ({k}/{len(run)}, {(time.monotonic() - started) / 60:.1f} min)")
    if reuse:
        write_csv(job.out / "reuse_rescoring.csv", pd.DataFrame(rows), job.roots)
        seal_step(job.out, "reuse_rescoring", job.identity, [job.out / "reuse_rescoring.csv"], job.roots)
    tasks = light_tasks(job, subs, pins)
    log(f"scoring: {len(tasks)} control tasks")
    paths: dict[str, list[Path]] = {m: [] for m in MODELS}
    results = job.pool.imap_unordered(_light_worker, tasks) if job.pool else map(_light_worker, tasks)
    for r in results:
        sub = subs[r["model"]]
        path = sub.roots.guard(sub.out / "scoring" / f"{r['label']}.npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **{f"{a}|{k}": v for a, d in r["draws"].items() for k, v in d.items()})
        paths[r["model"]].append(path)
    for model, ps in paths.items():
        if ps:
            seal_step(subs[model].out, "light", job.identity, sorted(ps), job.roots)


# ---------------------------------------------------------------------------------------------------------------------
# Summary: evidence, tables, checks and readings
# ---------------------------------------------------------------------------------------------------------------------


def _partition(folder: Path, snap: Path | None, sums: Mapping[str, str] | None, name: str) -> Path:
    """A partition file, pinned by its snapshot's SHA256SUMS when it is read from a sealed snapshot."""
    if snap is None:
        return folder / name
    return pinned(snap, (folder / name).relative_to(snap).as_posix(), sums)


def load_model_evidence(job: s3a.Job, pins: Mapping[str, Any], model: str) -> s3a.Evidence:
    """One encoder's draws as a Stage 3A :class:`Evidence`: H0/e050 draws from the verified Stage 1A evidence, the
    other partitions from the Stage 3A snapshot (original) or this job, the controls from this job.

    .. code-block:: python

        ev = load_model_evidence(job, pins, "early_physical_s0_u500")
        ev.decoded("H1", 20, COMPOSITE, "ap_px2")
    """
    root = model_root(job, pins, model)
    snap, sums = (Path(pins["snapshot"]), pins["sums"]) if model == "original" else (None, None)
    s1a, sums1a = job.base.snapshot, job.cache["sums1a"]
    full, flight, strength, extras, median = {}, {}, {}, {}, {}
    for h, b in FULL:
        for cond in job.st["conditions"]:
            folder = root / "partitions" / h / s3a.epoch_label(b) / cond
            if (h, b) == ("H0", 50):
                # Amendment 2.1: the historical reference reuses the exact verified Stage 1A draws.
                draws = pinned(s1a, f"partitions/{model}/{cond}/draws.npz", sums1a)
                fam = pd.read_csv(pinned(s1a, f"partitions/{model}/{cond}/families.csv", sums1a))
            else:
                draws = _partition(folder, snap, sums, "draws.npz")
                fam = pd.read_csv(_partition(folder, snap, sums, "families.csv"))
            with np.load(draws) as z:
                full[(h, b, cond)] = {k: np.r_[z[k], fam[k].to_numpy(np.float64)] for k in z.files}
            flight[(h, b, cond)] = s3a._npz(_partition(folder, snap, sums, "light.npz"))
            extras[(h, b, cond)] = read_json(_partition(folder, snap, sums, "extras.json"))
            for src in extras[(h, b, cond)]["strength"]:
                with np.load(_partition(folder, snap, sums, f"strength_{src}.npz")) as z:
                    strength[(src, b, cond)] = {k: z[k] for k in z.files}
            loc = pd.read_csv(_partition(folder, snap, sums, "localization.csv"))
            row = loc[(loc.kind == "matched_error") & (loc.protocol == "op_px2") & (loc.unit == "px")]
            median[(h, b, cond)] = float(row["median"].iloc[0])
    light = {p.stem: s3a._npz(p) for p in sorted((job.out / "encoders" / model / "scoring").glob("*.npz"))}
    return s3a.Evidence(job.cfg["stage01"]["physical_weights"], job.base.weights.shape[0] - 1, full, flight, light,
                        strength, extras, median)


def load_img_evidence(job: s3a.Job, pins: Mapping[str, Any]) -> s3a.Evidence:
    """IMG/e020 and IMG/e050 from the Stage 3A snapshot (reused without retraining).

    .. code-block:: python

        img = load_img_evidence(job, pins)
    """
    snap, sums = Path(pins["snapshot"]), pins["sums"]
    full, flight, extras, median = {}, {}, {}, {}
    for h, b in job.cfg["stage03b"]["img"]:
        b = int(b)
        for cond in job.st["conditions"]:
            folder = snap / "partitions" / h / s3a.epoch_label(b) / cond
            fam = pd.read_csv(_partition(folder, snap, sums, "families.csv"))
            with np.load(_partition(folder, snap, sums, "draws.npz")) as z:
                full[(h, b, cond)] = {k: np.r_[z[k], fam[k].to_numpy(np.float64)] for k in z.files}
            flight[(h, b, cond)] = s3a._npz(_partition(folder, snap, sums, "light.npz"))
            extras[(h, b, cond)] = read_json(_partition(folder, snap, sums, "extras.json"))
            loc = pd.read_csv(_partition(folder, snap, sums, "localization.csv"))
            row = loc[(loc.kind == "matched_error") & (loc.protocol == "op_px2") & (loc.unit == "px")]
            median[(h, b, cond)] = float(row["median"].iloc[0])
    return s3a.Evidence(job.cfg["stage01"]["physical_weights"], job.base.weights.shape[0] - 1, full, flight, {}, {},
                        extras, median)


def _value(ev: s3a.Evidence, head_id: str, budget: int, cond: str, angle: str, metric: str) -> np.ndarray:
    """Decoded draws: full metrics over all angles, the light key metrics of one angle."""
    if angle == "all":
        return ev.decoded(head_id, budget, cond, metric)
    return ev.decoded_light(head_id, budget, cond, angle, metric)


def _grid(job: s3a.Job) -> list[tuple[str, str]]:
    """(angle, metric) rows of every table: the full decoded metrics over all angles, light key metrics per angle."""
    return [("all", m) for m in s3a.DECODED_METRICS] + [(str(a), m) for a in job.st["angles"] for m in s3a.LIGHT_KEYS]


def score_table(job: s3a.Job, evs: Mapping[str, s3a.Evidence], img: s3a.Evidence) -> pd.DataFrame:
    """``scores.csv``: every encoder x locked detector and IMG; six conditions and the composite; decoded metrics.

    .. code-block:: python

        scores = score_table(job, evs, img)
    """
    rows = []
    n = img.n_draws
    units = [(m, evs[m], [(h, b) for h, b in FULL]) for m in MODELS] + \
        [("IMG", img, [(h, int(b)) for h, b in job.cfg["stage03b"]["img"]])]
    for model, ev, pairs in units:
        arm, seed = arm_seed(model)
        for h, b in pairs:
            for cond in [*job.st["conditions"], COMPOSITE]:
                for angle, metric in _grid(job):
                    rows.append(s3a._row(_value(ev, h, b, cond, angle, metric), n, model=model, arm=arm, seed=seed,
                                         detector=det(h, b), condition=cond, angle=angle, metric=metric))
    return pd.DataFrame(rows).drop(columns=["families_positive", "interval_vs_zero"])


def encoder_contrast_table(job: s3a.Job, evs: Mapping[str, s3a.Evidence]) -> pd.DataFrame:
    """``encoder_contrasts.csv``: physical - original, Poisson - original and physical - Poisson under every locked
    detector, seed-paired inside every family draw, with each seed's paired point.

    .. code-block:: python

        contrasts = encoder_contrast_table(job, evs)
    """
    rules = job.cfg["stage03b"]["decision"]
    n = evs["original"].n_draws
    rows = []
    for h, b in FULL:
        for label, left, right in ENCODER_CONTRASTS:
            for cond in [*job.st["conditions"], COMPOSITE]:
                for angle, metric in _grid(job):
                    d, seeds = seed_pair([_value(evs[m], h, b, cond, angle, metric) for m in members(left)],
                                         [_value(evs[m], h, b, cond, angle, metric) for m in members(right)])
                    delta = float(rules["planning_delta"]) if metric == rules["primary"] else None
                    rows.append(contrast_row(d, seeds, n, delta, comparison=label, detector=det(h, b),
                                             condition=cond, angle=angle, metric=metric))
    return pd.DataFrame(rows)


def head_contrast_table(job: s3a.Job, evs: Mapping[str, s3a.Evidence]) -> pd.DataFrame:
    """``head_contrasts.csv``: H1/e020 - H0/e020 and H1/e020 - H0/e050 within every encoder and per arm (the seed mean
    of the per-encoder effects).

    .. code-block:: python

        heads = head_contrast_table(job, evs)
    """
    n = evs["original"].n_draws
    units = [(m, [m]) for m in MODELS] + [(arm, members(arm)) for arm in ("physical", "poisson_only")]
    rows = []
    for unit, ms in units:
        for label, (ha, ba), (hb, bb), reading in HEAD_CONTRASTS:
            for cond in [*job.st["conditions"], COMPOSITE]:
                for angle, metric in _grid(job):
                    d, seeds = seed_pair([_value(evs[m], ha, ba, cond, angle, metric) for m in ms],
                                         [_value(evs[m], hb, bb, cond, angle, metric) for m in ms])
                    rows.append(contrast_row(d, seeds, n, unit=unit, contrast=label, condition=cond, angle=angle,
                                             metric=metric, reading=reading))
    return pd.DataFrame(rows)


def interaction_table(job: s3a.Job, evs: Mapping[str, s3a.Evidence]) -> pd.DataFrame:
    """``interaction_contrasts.csv``: [encoder contrast under H1/e020] - [the same contrast under H0/e020] (registered
    diagnostic; also against H0/e050), seed-paired inside every family draw.

    .. code-block:: python

        inter = interaction_table(job, evs)
    """
    n = evs["original"].n_draws
    grid = [("all", m) for m in FOCUS_METRICS] + [(str(a), m) for a in job.st["angles"]
                                                  for m in ("irap_px2", "ap_px2")]
    rows = []
    for label, left, right in ENCODER_CONTRASTS:
        for ref in (("H0", 20), ("H0", 50)):
            for cond in [*job.st["conditions"], COMPOSITE]:
                for angle, metric in grid:
                    # Per seed: (left - right under H1/e020) - (left - right under the reference head).
                    effect = {m: _value(evs[m], "H1", 20, cond, angle, metric) - _value(evs[m], *ref, cond, angle,
                                                                                         metric)
                              for m in {*members(left), *members(right)}}
                    d, seeds = seed_pair([effect[m] for m in members(left)], [effect[m] for m in members(right)])
                    rows.append(contrast_row(d, seeds, n, comparison=label, interaction=f"H1/e020 vs {det(*ref)}",
                                             condition=cond, angle=angle, metric=metric))
    return pd.DataFrame(rows)


def strength_tables(job: s3a.Job, evs: Mapping[str, s3a.Evidence]) -> dict[str, pd.DataFrame]:
    """The secondary H_I endpoint on every encoder: ``strength_scores.csv`` (draws and point statistics),
    ``strength_gates.csv`` (S1-S3 and the FP burden), ``strength_contrasts.csv`` (seed-paired) and
    ``strength_calibration.csv``.

    .. code-block:: python

        tables = strength_tables(job, evs)
    """
    n = evs["original"].n_draws
    conds = [*job.st["conditions"], COMPOSITE]
    weights = job.cfg["stage01"]["physical_weights"]
    rows, gates, calib, contrasts = [], [], [], []
    for model in MODELS:
        ev = evs[model]
        for cond in conds:
            for metric in s3a.STRENGTH_KEYS:
                rows.append(s3a._row(ev.strength_of("H2", 20, cond, metric), n, model=model, detector="H2/e020",
                                     condition=cond, metric=metric, kind="draws"))
            if cond == COMPOSITE:
                pts = {c: s3a.point_of(ev, "H2", 20, c) for c in weights}
                point = {k: sum(w * pts[c][k] for c, w in weights.items()) for k in pts[next(iter(weights))]
                         if isinstance(pts[next(iter(weights))][k], (int, float))
                         and not isinstance(pts[next(iter(weights))][k], bool)}
            else:
                point = {k: v for k, v in s3a.point_of(ev, "H2", 20, cond).items()
                         if isinstance(v, (int, float)) and not isinstance(v, bool)}
                calib += [{"model": model, "detector": "H2/e020", "condition": cond, **r}
                          for r in ev.extras[("H1", 20, cond)]["strength"]["H2"]["calibration"]]
            rows += [{"model": model, "detector": "H2/e020", "condition": cond, "metric": k, "kind": "point",
                      "estimate": float(v), "low_95": float("nan"), "high_95": float("nan"), "defined_draws": 0,
                      "families_positive": -1, "interval_vs_zero": ""} for k, v in point.items()]
        imp = ev.strength_of("H2", 20, COMPOSITE, "log_mae_improvement")
        rho = ev.strength_of("H2", 20, COMPOSITE, "spearman")
        s3 = sum(w * s3a.point_of(ev, "H2", 20, c)["tp_minus_fp"] for c, w in weights.items())
        s1_low, _ = s3a.paired_ci(imp, n)
        s2_low, _ = s3a.paired_ci(rho, n)
        gates.append({"model": model, "S1": bool(s1_low > 0), "S2": bool(s2_low > 0), "S3": bool(s3 > 0),
                      "log_mae_improvement": float(imp[0]), "S1_low_95": s1_low, "spearman": float(rho[0]),
                      "S2_low_95": s2_low, "tp_minus_fp": s3,
                      "fp_per_frame_op_px2": float(ev.decoded("H2", 20, COMPOSITE, "fp_per_frame_op_px2")[0]),
                      "precision_op_px2": float(ev.decoded("H2", 20, COMPOSITE, "precision_op_px2")[0]),
                      "note": "H2's detections equal H1's (checked); strength is the secondary, provisional endpoint"})
    for label, left, right in ENCODER_CONTRASTS:
        for cond in conds:
            for metric in s3a.STRENGTH_KEYS:
                d, seeds = seed_pair([evs[m].strength_of("H2", 20, cond, metric) for m in members(left)],
                                     [evs[m].strength_of("H2", 20, cond, metric) for m in members(right)])
                contrasts.append(contrast_row(d, seeds, n, comparison=label, detector="H2/e020", condition=cond,
                                              metric=metric))
    return {"strength_scores": pd.DataFrame(rows), "strength_gates": pd.DataFrame(gates),
            "strength_contrasts": pd.DataFrame(contrasts), "strength_calibration": pd.DataFrame(calib)}


def img_gap_table(job: s3a.Job, evs: Mapping[str, s3a.Evidence], img: s3a.Evidence, comparable: bool
                  ) -> pd.DataFrame:
    """``img_gaps.csv``: IMG/e020 and IMG/e050 minus H1/e020 and H0/e050 of every encoder and per arm (seed mean);
    paired family intervals only when the Stage 3A IMG evidence is verified comparable.

    .. code-block:: python

        gaps = img_gap_table(job, evs, img, True)
    """
    n = img.n_draws
    grid = [("all", m) for m in FOCUS_METRICS] + [(str(a), m) for a in job.st["angles"]
                                                  for m in ("irap_px2", "ap_px2")]
    units = [(m, [m]) for m in MODELS] + [(arm, members(arm)) for arm in ("physical", "poisson_only")]
    rows = []
    for _, ib in job.cfg["stage03b"]["img"]:
        for h, b in (("H1", 20), ("H0", 50)):
            for unit, ms in units:
                for cond in [*job.st["conditions"], COMPOSITE]:
                    for angle, metric in grid:
                        ref = _value(img, "IMG", int(ib), cond, angle, metric)
                        d, seeds = seed_pair([ref] * len(ms), [_value(evs[m], h, b, cond, angle, metric) for m in ms])
                        row = contrast_row(d, seeds, n, gap=f"IMG/{s3a.epoch_label(int(ib))} - {det(h, b)}",
                                           unit=unit, condition=cond, angle=angle, metric=metric,
                                           comparable=comparable)
                        if not comparable:
                            row.update(low_95=float("nan"), high_95=float("nan"), interval_vs_zero="noncomparable")
                        rows.append(row)
    return pd.DataFrame(rows)


def margin_table(job: s3a.Job, evs: Mapping[str, s3a.Evidence]) -> pd.DataFrame:
    """``content_margins.csv``: own minus wrong frame, minus mean map and minus their maximum on clean frames, by
    encoder, detector, coordinate mode, angle and metric.

    .. code-block:: python

        margins = margin_table(job, evs)
    """
    n = evs["original"].n_draws
    rows = []
    for model in MODELS:
        for _, h, b, mode in CONTROLS[::2]:
            for angle in ["all", *[str(a) for a in job.st["angles"]]]:
                for metric in s3a.MARGIN_KEYS:
                    own, wrong, mean = s3a.margin_sources(evs[model], h, b, mode, angle, metric)
                    values = {"own": float(own[0]), "wrong_frame": float(wrong[0]), "mean_map": float(mean[0])}
                    for control, other in (("wrong_frame", wrong), ("mean_map", mean), ("max", np.fmax(wrong, mean))):
                        rows.append(s3a._row(own - other, n, model=model, detector=det(h, b), mode=mode, angle=angle,
                                             metric=metric, control=control, **values))
    return pd.DataFrame(rows)


def mechanism_table(job: s3a.Job, evs: Mapping[str, s3a.Evidence]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``mechanism.csv`` (diagnostic, never an endpoint) and ``grid_offsets.csv``: the 4 mrad clean content margin and
    IR-AP of every encoder and their seed-paired encoder contrasts (recovery: margin and contrast both above 0), grid
    concentration and boundary shares, and the collision audit shares of H1.

    .. code-block:: python

        mechanism, grid = mechanism_table(job, evs)
    """
    n = evs["original"].n_draws
    uniform = s3a.uniform_shares(job)
    top = np.zeros(rep.N_TOKENS, bool)
    top[job.cache["top16"]] = True
    boundary = rep.boundary_offsets()
    rows, grid_rows = [], []

    def blank(**keys: Any) -> dict[str, Any]:
        return {**keys, "low_95": float("nan"), "high_95": float("nan"), "defined_draws": 0, "families_positive": -1,
                "interval_vs_zero": ""}

    def m4(model: str, h: str, b: int, mode: str) -> np.ndarray:
        own, wrong, mean = s3a.margin_sources(evs[model], h, b, mode, "4", "irap_px2")
        return own - np.fmax(wrong, mean)

    for _, h, b, mode in CONTROLS[::2]:
        keys = {"detector": det(h, b), "mode": mode}
        for model in MODELS:
            rows.append(s3a._row(m4(model, h, b, mode), n, unit=model, comparison="", **keys,
                                 quantity="content_margin_irap_4mrad_clean"))
            rows.append(s3a._row(_value(evs[model], h, b, "clean", "4", "irap_px2"), n, unit=model, comparison="",
                                 **keys, quantity="irap_4mrad_clean"))
        for label, left, right in ENCODER_CONTRASTS:
            d, seeds = seed_pair([m4(m, h, b, mode) for m in members(left)],
                                 [m4(m, h, b, mode) for m in members(right)])
            rows.append(contrast_row(d, seeds, n, unit=left, comparison=label, **keys,
                                     quantity="content_margin_irap_4mrad_clean"))
            d, seeds = seed_pair([_value(evs[m], h, b, "clean", "4", "irap_px2") for m in members(left)],
                                 [_value(evs[m], h, b, "clean", "4", "irap_px2") for m in members(right)])
            rows.append(contrast_row(d, seeds, n, unit=left, comparison=label, **keys, quantity="irap_4mrad_clean"))
        for arm in ("physical", "poisson_only"):
            margin = np.mean([m4(m, h, b, mode) for m in members(arm)], axis=0)
            gain, _ = seed_pair([m4(m, h, b, mode) for m in members(arm)],
                                [m4(m, h, b, mode) for m in members("original")])
            low_m, _ = s3a.paired_ci(margin, n)
            low_g, _ = s3a.paired_ci(gain, n)
            rows.append(blank(unit=arm, comparison=f"{arm} - original", **keys, quantity="recovery_supported",
                              estimate=float(low_m > 0 and low_g > 0),
                              note="4 mrad margin (seed mean) and its paired gain over the original both above 0"))
        for model in MODELS:
            for kind, counts in evs[model].extras[(h, b, "clean")]["grid"].items():
                c = np.asarray(counts, np.float64)
                grid_rows += [{"model": model, "detector": det(h, b), "kind": kind, "offset": o, "count": int(c[o])}
                              for o in range(rep.N_TOKENS)]
                for name, sel, ref in (("top16", top, uniform["top16"]), ("boundary", boundary, uniform["boundary"])):
                    share = float(c[sel].sum() / c.sum()) if c.sum() else float("nan")
                    rows.append(blank(unit=model, comparison="", **keys, quantity=f"{name}_share_{kind}",
                                      estimate=share, note=f"uniform eligible share {ref:.4f}"))
    for model in MODELS:
        for cond in job.st["conditions"]:
            a = evs[model].extras[("H1", 20, cond)]["audit"]
            for flag in s3a.AUDIT_FLAGS:
                rows.append(blank(unit=model, comparison="", detector="H1/e020", mode="refined",
                                  quantity=f"{flag}_share_of_primary__{cond}",
                                  estimate=a[f"{flag}_flagged"] / max(a["primary"], 1),
                                  note="decode audit (policy unchanged)"))
    return pd.DataFrame(rows), pd.DataFrame(grid_rows)


def strata_tables(job: s3a.Job, pins: Mapping[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``recall_by_stratum.csv`` and ``strata_contrasts.csv``: operating-point reference recall (decoded, 2 px) by
    Stage 2A visibility tag and by nearest-reference separation (overlap), all angles and 4 mrad, on the clean frames
    and the physical composite, from every partition's saved matches; encoder contrasts per stratum.

    .. code-block:: python

        strata, contrasts = strata_tables(job, pins)
    """
    base = job.base
    m = base.multiplicity
    n = base.weights.shape[0] - 1
    weights = job.cfg["stage01"]["physical_weights"]
    edges = job.cfg["stage02"]["factors"]["nn_spacing_px"]
    conds = ["clean", *weights]
    strata: dict[str, list[tuple[str, str, np.ndarray]]] = {}
    fam_ref: dict[str, np.ndarray] = {}
    for cond in conds:
        refs = base.references[cond]
        f = base.frames[cond]
        rf = refs.frame_index.to_numpy(np.int64)
        rc = refs[["row", "col"]].to_numpy(np.float64)
        sep = np.empty(len(refs), dtype=object)
        for s in split_frames(rf, len(f)):
            sep[s] = s3a.separation_bins(rc[s], edges)
        angle = f.nominal_alpha_mrad.to_numpy(np.int64)[rf]
        fam_ref[cond] = f.family_index.to_numpy(np.int64)[rf]
        tag = np.asarray(job.tags[cond])
        sel = []
        for a in ("all", "4"):
            on = np.ones(len(refs), bool) if a == "all" else angle == int(a)
            sel.append(("tag", f"all|{a}", on))
            sel += [("tag", f"{t}|{a}", on & (tag == k)) for k, t in enumerate(dg.TAGS)]
            sel += [("separation", f"{b}|{a}", on & (sep == b)) for b in sorted(set(sep.tolist()))]
        strata[cond] = sel
    draws: dict[tuple[str, str, str, str, str], np.ndarray] = {}
    for model in MODELS:
        root = model_root(job, pins, model)
        snap = Path(pins["snapshot"]) if model == "original" else None
        for h, b in FULL:
            for cond in conds:
                folder = root / "partitions" / h / s3a.epoch_label(b) / cond
                t = pd.read_parquet(_partition(folder, snap, pins["sums"] if snap else None, "matches.parquet"),
                                    columns=["protocol", "ref"])
                hit = np.zeros(len(base.references[cond]), bool)
                hit[t.ref[t.protocol.astype(str) == "op_px2"].to_numpy(np.int64)] = True
                for kind, name, sel in strata[cond]:
                    draws[(model, det(h, b), cond, kind, name)] = stratum_draws(hit, fam_ref[cond], sel, m)
    keys = sorted({k[3:] for k in draws if k[2] == "clean"})
    rows, contrasts = [], []
    for model in MODELS:
        for h, b in FULL:
            for kind, name in keys:
                d = {c: draws.get((model, det(h, b), c, kind, name)) for c in conds}
                if any(v is None for v in d.values()):
                    continue
                d[COMPOSITE] = sum(w * d[c] for c, w in weights.items())
                for cond in ("clean", COMPOSITE):
                    stratum, angle = name.split("|")
                    rows.append(s3a._row(d[cond], n, model=model, detector=det(h, b), condition=cond, kind=kind,
                                         stratum=stratum, angle=angle))
                    draws[(model, det(h, b), cond, kind, name)] = d[cond]
    for h, b in FULL:
        for label, left, right in ENCODER_CONTRASTS:
            for kind, name in keys:
                for cond in ("clean", COMPOSITE):
                    get = [draws.get((mm, det(h, b), cond, kind, name)) for mm in [*members(left), *members(right)]]
                    if any(v is None for v in get):
                        continue
                    d, seeds = seed_pair(get[:len(SEEDS)], get[len(SEEDS):])
                    stratum, angle = name.split("|")
                    contrasts.append(contrast_row(d, seeds, n, comparison=label, detector=det(h, b), condition=cond,
                                                  kind=kind, stratum=stratum, angle=angle))
    return pd.DataFrame(rows).drop(columns=["families_positive", "interval_vs_zero"]), pd.DataFrame(contrasts)


def side_tables(job: s3a.Job, pins: Mapping[str, Any], evs: Mapping[str, s3a.Evidence], img: s3a.Evidence
                ) -> dict[str, pd.DataFrame]:
    """Localization (conditional matched error and the tolerance sweep), its composite summary with coverage, the
    collision audit and the family values of every encoder and IMG.

    .. code-block:: python

        tables = side_tables(job, pins, evs, img)
    """
    loc, summary, audit, fam_rows = [], [], [], []
    families = job.base.families
    n = img.n_draws
    units = [(m, evs[m], list(FULL)) for m in MODELS] + \
        [("IMG", img, [(h, int(b)) for h, b in job.cfg["stage03b"]["img"]])]
    for model, ev, pairs in units:
        root = Path(pins["snapshot"]) if model in ("original", "IMG") else model_root(job, pins, model)
        snap = Path(pins["snapshot"]) if model in ("original", "IMG") else None
        for h, b in pairs:
            for cond in job.st["conditions"]:
                folder = root / "partitions" / h / s3a.epoch_label(b) / cond
                loc.append(pd.read_csv(_partition(folder, snap, pins["sums"] if snap else None, "localization.csv"))
                           .assign(model=model, detector=det(h, b), condition=cond))
                if ev.extras[(h, b, cond)].get("audit"):
                    audit.append({"model": model, "detector": det(h, b), "condition": cond,
                                  **ev.extras[(h, b, cond)]["audit"]})
            base_median = ev.median("H0", 50, COMPOSITE) if model != "IMG" else float("nan")
            base_recall = float(ev.decoded("H0", 50, COMPOSITE, "recall_op_px2")[0]) if model != "IMG" else float("nan")
            for cond in [*job.st["conditions"], COMPOSITE]:
                median = ev.median(h, b, cond)
                recall = float(ev.decoded(h, b, cond, "recall_op_px2")[0])
                summary.append({"model": model, "detector": det(h, b), "condition": cond, "median_error_px": median,
                                "recall_op_px2": recall, "coverage_note": "unconditional reference recall at 2 px",
                                "localization_flag_vs_H0_e050": bool(cond == COMPOSITE and median < base_median
                                                                     and recall < base_recall)})
            for metric in ("irap_px2__frame_balanced__linear", "ap_px2"):
                d = ev.decoded(h, b, COMPOSITE, metric)
                fam_rows += [{"model": model, "detector": det(h, b), "metric": metric, "family": families[k],
                              "value": float(d[n + 1 + k])} for k in range(len(families))]
    return {"localization": pd.concat(loc, ignore_index=True), "localization_summary": pd.DataFrame(summary),
            "offset_collision_audit": pd.DataFrame(audit), "family_scores": pd.DataFrame(fam_rows)}


def _pick(t: pd.DataFrame, **keys: Any) -> dict[str, Any]:
    """One table row as a reading input (``estimate``, bounds and ``seeds``)."""
    sel = np.ones(len(t), bool)
    for k, v in keys.items():
        sel &= (t[k] == v).to_numpy()
    r = t[sel]
    require(len(r) == 1, f"expected one row for {keys}, found {len(r)}")
    r = r.iloc[0]
    seeds = [float(r[c]) for c in ("seed0", "seed1") if c in r and pd.notna(r[c])]
    return {"estimate": float(r.estimate), "low_95": float(r.low_95), "high_95": float(r.high_95), "seeds": seeds,
            "families_positive": int(r.families_positive)}


def readings(job: s3a.Job, tables: Mapping[str, pd.DataFrame]) -> dict[str, Any]:
    """``decision_inputs.json``: the Stage 1 hierarchy per locked detector (H1/e020 is primary), the head effects, the
    interactions, the strength endpoint, the IMG gaps and the 4 mrad mechanism, all on the physical composite.

    .. code-block:: python

        record = readings(job, tables)
    """
    rules = job.cfg["stage03b"]["decision"]
    ct = tables["encoder_contrasts"]
    base = {"condition": COMPOSITE, "angle": "all"}
    out: dict[str, Any] = {"primary_detector": "H1/e020", "rules": dict(rules), "detectors": {}}
    for h, b in FULL:
        d = det(h, b)

        def row(label: str, metric: str, d: str = d) -> dict[str, Any]:
            return _pick(ct, comparison=label, detector=d, metric=metric, **base)

        c = {"primary": row("physical - original", rules["primary"]),
             "ap": row("physical - original", "ap_px2"),
             "weakest": row("physical - original", "recall_weakest_group_op_px2"),
             "intensity_recall": row("physical - original", rules["intensity_recall"]),
             "poisson": row("poisson_only - original", rules["primary"]),
             "physical_poisson": row("physical - poisson_only", rules["primary"])}
        out["detectors"][d] = {"contrasts": c, **stage1_reading(c, rules)}
    hc = tables["head_contrasts"]
    out["head_effects"] = {f"{u} {lab}": _pick(hc, unit=u, contrast=lab, metric=rules["primary"], **base)
                           for u in [*MODELS, "physical", "poisson_only"] for lab, *_ in HEAD_CONTRASTS}
    it = tables["interaction_contrasts"]
    out["interactions"] = {f"{lab} | H1/e020 vs {r}": _pick(it, comparison=lab, interaction=f"H1/e020 vs {r}",
                                                             metric=rules["primary"], **base)
                           for lab, *_ in ENCODER_CONTRASTS for r in ("H0/e020", "H0/e050")}
    sc = tables["strength_contrasts"]
    out["strength"] = {"gates": tables["strength_gates"].to_dict(orient="records"),
                       "contrasts": {f"{lab} {m}": _pick(sc, comparison=lab, metric=m, condition=COMPOSITE)
                                     for lab, *_ in ENCODER_CONTRASTS
                                     for m in ("log_mae_improvement", "spearman", "log_mae")}}
    gaps = tables["img_gaps"]
    out["img_gaps"] = {f"{g} ({u})": _pick(gaps, gap=g, unit=u, metric=rules["primary"], **base)
                       for g in sorted(set(gaps.gap)) for u in ("original", "physical", "poisson_only")}
    mech = tables["mechanism"]
    out["mechanism_4mrad"] = {
        f"{r.comparison} {r.detector} {r.quantity}": {"estimate": float(r.estimate), "low_95": float(r.low_95),
                                                      "high_95": float(r.high_95), "seeds": [r.seed0, r.seed1]}
        for r in mech[mech.comparison.astype(str).str.contains(" - ") & (mech.quantity != "recovery_supported")
                      ].itertuples(index=False)}
    return out


def set_checks(job: s3a.Job, checks: Checks, pins: Mapping[str, Any], subs: Mapping[str, s3a.Job],
               records: Mapping[str, Any], evs: Mapping[str, s3a.Evidence]) -> bool:
    """Every engineering check except the summary; returns whether the IMG evidence is comparable.

    .. code-block:: python

        comparable = set_checks(job, checks, pins, subs, records, evs)
    """
    st, out = job.st, job.out
    sums1a = job.cache["sums1a"]

    # Parity: each SSL encoder's H0 fit, its 1A candidates on six conditions and its 1A draws.
    parity = []
    for model in SSL_MODELS:
        r = records["models"][model]
        parity += encoder_parity(subs[model], r["fits"]) + [dict(x) for x in r["predict"]["parity"]]
        for cond in st["conditions"]:
            rel = f"partitions/{model}/{cond}"
            mine = subs[model].out / "partitions" / "H0" / "e050" / cond
            with np.load(pinned(job.base.snapshot, f"{rel}/draws.npz", sums1a)) as z1, np.load(mine / "draws.npz") as z3:
                worst = max(worst_difference(z1[k], z3[k]) for k in z1.files) if set(z1.files) == set(z3.files) \
                    else np.inf
            f1 = pd.read_csv(pinned(job.base.snapshot, f"{rel}/families.csv", sums1a))
            f3 = pd.read_csv(mine / "families.csv")
            num = f1.select_dtypes("number").columns
            worst = max(worst, worst_difference(f1[num].to_numpy(), f3[num].to_numpy()))
            parity.append({"model": model, "check": f"H0 e050 draws and family rows equal Stage 1A ({cond})",
                           "expected": "max |diff| <= 1e-12", "observed": f"{worst:.1e}", "ok": worst <= 1e-12})
    table = pd.DataFrame(parity)
    write_csv(out / "h0_parity.csv", table, job.roots)
    checks.set("V3-03B-parity", "PASS" if table.ok.all() else "FAIL",
               "per SSL encoder: H0 start, batch orders, the archived 50-epoch state and per-update history; the 1A "
               "candidates and draws on six conditions", f"{int(table.ok.sum())}/{len(table)}", "h0_parity.csv")

    # Identities: H1/H2 centre = H0 and H2 offsets = H1 after every update and in every map and candidate table.
    ident = []
    for model in SSL_MODELS:
        fits = records["models"][model]["fits"]
        hist = {h: pd.read_csv(subs[model].out / "heads" / h / "history.csv") for h in ("H0", "H1", "H2")}
        k = len(hist["H1"])
        for h in ("H1", "H2"):
            ident.append({"model": model, "check": f"{h} centre start equals H0",
                          "ok": fits[h]["initial_center"] == fits["H0"]["initial_center"]})
            ident.append({"model": model, "check": f"{h} centre branch equals H0 after every update",
                          "ok": len(hist[h]) == k and bool((hist[h].center_sha256.to_numpy()
                                                            == hist["H0"].center_sha256.iloc[:k].to_numpy()).all())})
        ident.append({"model": model, "check": "H2 offset branch equals H1 after every update",
                      "ok": bool((hist["H2"].offset_sha256 == hist["H1"].offset_sha256).all())})
        ident += [{"model": model, "check": r["check"], "ok": bool(r["ok"])}
                  for r in records["models"][model]["predict"]["identity"]]
    table = pd.DataFrame(ident)
    write_csv(out / "identity_checks.csv", table, job.roots)
    checks.set("V3-03B-identity", "PASS" if table.ok.all() else "FAIL",
               "per SSL encoder: H1/H2 centre = H0 and H2 offset = H1 (every update, maps, candidates)",
               f"{int(table.ok.sum())}/{len(table)}", "identity_checks.csv")

    # Encoders: archived digest, eval mode and no gradients at every recorded point.
    states = [records["inputs"]["encoder"]]
    for model in SSL_MODELS:
        r = records["models"][model]
        states += [r["predict"]["encoder_before"], r["predict"]["encoder_after"]]
        states += [r["fits"][h][k] for h in FIT_EPOCHS for k in ("encoder_before", "encoder_after")]
    ok = all(s["ok"] for s in states)
    checks.set("V3-03B-encoder", "PASS" if ok else "FAIL",
               "each encoder's archived digest, eval mode and no gradients at every recorded point",
               f"{sum(s['ok'] for s in states)}/{len(states)} recorded states", "encoders/*/heads/*/fit.json")

    # Fits: complete, finite, the registered batch order (the 20-epoch prefix shared by every head).
    problems = []
    for model in SSL_MODELS:
        fits = records["models"][model]["fits"]
        for h, epochs in FIT_EPOCHS.items():
            r = fits[h]
            if r["updates"] != 25 * epochs or not r["finite"] or len(r["epoch_states"]) != epochs:
                problems.append(f"{model} {h}: {r['updates']} updates, finite {r['finite']}")
            if r["batch_order"]["20"] != st["h0_parity"]["e020"]["batch_order"]:
                problems.append(f"{model} {h}: 20-epoch batch order")
    checks.set("V3-03B-fits", "PASS" if not problems else "FAIL",
               "per SSL encoder: H0 1,250 and H1/H2 500 finite updates with every epoch state and the registered "
               "batch order", "; ".join(problems) or f"{3 * len(SSL_MODELS)}/{3 * len(SSL_MODELS)} complete",
               "head_fits.csv")

    # Reuse: the Stage 3A protocol, its rescored partitions and controls, the decode masks.
    plan3a = pins["plan3a"]
    rows = [{"check": "Stage 3A settings equal the current stage03a configuration",
             "ok": fingerprint(plan3a["settings"]) == fingerprint({k: v for k, v in job.cfg["stage03a"].items()
                                                                  if k != "workers"})},
            {"check": "metric specification equals Stage 3A's", "ok": plan3a["metric_spec_sha256"]
             == fingerprint(metrics.specification(job.cfg["stage01"]["metrics"]))},
            {"check": "physical composite weights equal Stage 3A's",
             "ok": plan3a["physical_weights"] == job.cfg["stage01"]["physical_weights"]},
            {"check": "readout, representation and diagnostics versions equal Stage 3A's",
             "ok": (plan3a["readout_version"], plan3a["representation_version"], plan3a["diagnostics_version"])
             == (ro.VERSION, rep.VERSION, dg.VERSION)}]
    rows += [{"check": r["check"], "ok": bool(r["ok"])}
             for r in pd.read_csv(out / "reuse_rescoring.csv").to_dict(orient="records")]
    snap = Path(pins["snapshot"])
    for kind, h, b, mode in CONTROLS:
        label = f"{kind}__{h}__{s3a.epoch_label(b)}__{mode}__clean"
        saved = s3a._npz(pinned(snap, f"scoring/{label}.npz", pins["sums"]))
        mine = evs["original"].light[label]
        worst = max(worst_difference(v, mine[a][k]) for a, d in saved.items() for k, v in d.items())
        rows.append({"check": f"original {label} reproduces Stage 3A", "ok": worst <= 1e-12})
    for model in MODELS:
        root = model_root(job, pins, model)
        pairs = [("H1", 20)] + ([(h, int(b)) for h, b in job.cfg["stage03b"]["img"]] if model == "original" else [])
        for h, b in pairs:
            outside = 0
            for cond in st["conditions"]:
                t = pd.read_parquet(s3a.cand_path(root, h, b, cond), columns=["frame_index", "anchor_row",
                                                                              "anchor_col"])
                outside += anchors_inside(t, job.base.frames[cond].semiangle_effective_mrad.to_numpy(np.float64))
            name = det(h, b) if h == "IMG" else f"{model} {det(h, b)}"
            rows.append({"check": f"{name} anchors inside the decode masks (six conditions)", "ok": outside == 0})
    table = pd.DataFrame(rows)
    write_csv(out / "reuse_checks.csv", table, job.roots)
    comparable = bool(table.ok.all())
    checks.set("V3-03B-reuse", "PASS" if comparable else "FAIL",
               "Stage 3A protocol, metric specification, weights and versions unchanged; its H1/e020 and IMG/e020 "
               "clean partitions and the original's controls rescored bitwise; anchors inside the decode masks",
               f"{int(table.ok.sum())}/{len(table)}; IMG {'comparable' if comparable else 'NONCOMPARABLE'}",
               "reuse_checks.csv, reuse_rescoring.csv")

    # Integrity: every expected partition, control and candidate table of the SSL encoders.
    missing = [f"{m} {s3a.full_key(h, b, c)}" for m in SSL_MODELS for h, b in FULL for c in st["conditions"]
               if not step_done(subs[m].out, s3a.full_key(h, b, c), job.identity)]
    labels = {f"{k}__{h}__{s3a.epoch_label(b)}__{mode}__clean" for k, h, b, mode in CONTROLS}
    missing_light = [f"{m} {lab}" for m in MODELS for lab in sorted(labels - set(evs[m].light))]
    cands = [s3a.cand_path(subs[m].out, h, b, c) for m in SSL_MODELS for h, b in PREDICTIONS for c in st["conditions"]]
    cands += [subs[m].out / "candidates" / h / s3a.epoch_label(b) / "mean_map.parquet" for m in SSL_MODELS
              for h, b in FULL]
    missing_cands = [p for p in cands if not p.exists()]
    n_full = len(SSL_MODELS) * len(FULL) * len(st["conditions"])
    ok = not missing and not missing_light and not missing_cands
    checks.set("V3-03B-integrity", "PASS" if ok else "FAIL", "sealed partitions, controls and candidate tables",
               f"{n_full - len(missing)}/{n_full} partitions, {len(MODELS) * len(labels) - len(missing_light)}/"
               f"{len(MODELS) * len(labels)} controls, {len(cands) - len(missing_cands)}/{len(cands)} candidate "
               "tables", "encoders/*/partitions/, encoders/*/scoring/, encoders/*/candidates/")

    # Consistency: the light key metrics of every new partition equal its full metrics.
    worst = 0.0
    for model in SSL_MODELS:
        for h, b in FULL:
            for c in st["conditions"]:
                folder = subs[model].out / "partitions" / h / s3a.epoch_label(b) / c
                light = s3a._npz(folder / "light.npz")["all"]
                with np.load(folder / "draws.npz") as z:
                    for lk, fk in (("ap_px2", "ap_px2"), ("irap_px2", "irap_px2__frame_balanced__linear"),
                                   ("wrecall_op_px2", "wrecall_op_px2__frame_balanced__linear"),
                                   ("recall_op_px2", "recall_op_px2")):
                        d = z[fk]
                        both = np.isfinite(light[lk][:len(d)]) & np.isfinite(d)
                        worst = max(worst, float(np.abs(light[lk][:len(d)][both] - d[both]).max())
                                    if both.any() else 0.0)
    checks.set("V3-03B-consistency", "PASS" if worst <= 1e-9 else "FAIL",
               "light AP, IR-AP and operating recalls equal the full partition metrics (<= 1e-9)",
               f"max |diff| {worst:.1e} over {n_full} partitions", "encoders/*/partitions/*/light.npz")
    return comparable


def head_fit_table(records: Mapping[str, Any]) -> pd.DataFrame:
    """``head_fits.csv``: every new fit with its identities, budgets and time.

    .. code-block:: python

        head_fit_table(records)
    """
    rows = []
    for model in SSL_MODELS:
        for h, r in records["models"][model]["fits"].items():
            rows.append({"model": model, "head": h, "valid": r.get("valid"), "parameters": ro.PARAMETERS[h],
                         "epochs": FIT_EPOCHS[h], "updates": r["updates"], "initial_state": r["initial_state"],
                         "initial_center": r["initial_center"], "e020_state": r["epoch_states"].get("20", ""),
                         "e050_state": r["epoch_states"].get("50", ""), "batch_order_e020": r["batch_order"]["20"],
                         "seconds": r["seconds"]})
    return pd.DataFrame(rows)


def summarize(job: s3a.Job, checks: Checks, pins: Mapping[str, Any], subs: Mapping[str, s3a.Job],
              records: Mapping[str, Any]) -> dict[str, Any]:
    """Every table, the engineering checks and the registered readings.

    .. code-block:: python

        summary = summarize(job, checks, pins, subs, records)
    """
    out = job.out
    evs = {m: load_model_evidence(job, pins, m) for m in MODELS}
    img = load_img_evidence(job, pins)
    comparable = set_checks(job, checks, pins, subs, records, evs)
    tables = {"scores": score_table(job, evs, img), "encoder_contrasts": encoder_contrast_table(job, evs),
              "head_contrasts": head_contrast_table(job, evs), "interaction_contrasts": interaction_table(job, evs),
              "img_gaps": img_gap_table(job, evs, img, comparable), "content_margins": margin_table(job, evs)}
    tables |= strength_tables(job, evs)
    tables["mechanism"], tables["grid_offsets"] = mechanism_table(job, evs)
    tables["recall_by_stratum"], tables["strata_contrasts"] = strata_tables(job, pins)
    tables |= side_tables(job, pins, evs, img)
    tables["head_fits"] = head_fit_table(records)
    tables["prediction_audit"] = pd.DataFrame([r for m in SSL_MODELS for r in records["models"][m]["predict"]["maps"]])
    for name, t in tables.items():
        write_csv(out / f"{name}.csv", t, job.roots)
    record = readings(job, tables)
    record["img_comparable"] = comparable
    record["h2_increment"] = records["h2_increment"]
    write_json(out / "decision_inputs.json", record, job.roots)
    nonfinite = tables["prediction_audit"][["nonfinite_center", "nonfinite_offset", "nonfinite_strength"]].to_numpy()
    ok = len(record["detectors"]) == 3 and int(nonfinite.sum()) == 0 and len(tables["strength_gates"]) == len(MODELS)
    checks.set("V3-03B-summary", "PASS" if ok else "FAIL",
               "every table; the Stage 1 reading of the three locked detectors; finite maps; H2 on all five encoders",
               "; ".join(f"{d} {r['reading']}" for d, r in record["detectors"].items())
               + f"; non-finite map values {int(nonfinite.sum())}; H2 increment "
               f"{records['h2_increment']['A100_h']:.3f} A100-h", "decision_inputs.json")
    return {"tables": tables, "readings": record, "comparable": comparable}


# ---------------------------------------------------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------------------------------------------------


def encoders(config: Path | str, run_id: str, workers: int) -> int:
    """Run Stage 3B end to end inside one allocation; 0 only if every engineering check passed, else 1.

    A completed step is reused, so a resubmit with the same run ID resumes the identical registered run.

    .. code-block:: python

        status = encoders("configs/pilot_v3.yaml", "job_123", 16)
    """
    cfg = load_v3_config(config)
    roots = v3_roots(cfg)
    require(run_id.startswith("job_") and run_id[4:].isdigit(), "expected run ID job_<numeric Slurm ID>")
    out = roots.guard(roots.reports / "stage_03b" / run_id)
    out.mkdir(parents=True, exist_ok=True)
    checks = Checks(out, roots)
    for check in CHECK_IDS:
        checks.set(check, "PENDING", "see REPORT.md", "not run")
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


def _inputs(job: s3a.Job, pins: Mapping[str, Any], config: Path) -> tuple[s3a.TrainData, dict[str, Any]]:
    """Training data with the original encoder's tokens; the record must equal Stage 3A's sealed inputs."""
    import torch

    from dinoexplora_pilot.v3 import stage01

    job.source = stage01.verify_source(job.cfg)
    job.inputs = stage01.load_inputs(job.cfg, job.source, torch.device("cuda"), keep_train=True)
    job.run = job.inputs.run
    base = job.base
    require(job.inputs.dose == base.dose and job.inputs.count_seed == base.count_seed, "dose or count seed differs")
    ids = base.frames["clean"].logical_id.tolist()
    require(job.run.donor_of["validation"] == {ids[i]: ids[j] for i, j in enumerate(base.donor_index)},
            "the V2 run's wrong-frame donors differ from the frozen derangement")
    job.encoder = s3a.load_encoder(job)
    td, record, _ = s3a.training_data(job)
    record |= {"probe_seed": int(job.run.s6.probe_seed), "order_seed": int(job.run.s6.order_seed),
               "batch": int(job.run.s6.batch), "optimizer": dict(job.run.s6.optimizer),
               "encoder": s3a.encoder_state(job)}
    record["same_as_3a"] = {k: record[k] == pins["inputs3a"][k] for k in SAME_AS_3A}
    done = step_done(job.out, "inputs", job.identity)
    if done is None:
        write_json(job.out / "inputs.json", record, job.roots)
        write_json(job.out / "provenance.json", {
            "git": git_state(), "host": socket.gethostname(), "python": platform.python_version(),
            "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
            "slurm": {k: v for k, v in os.environ.items() if k.startswith("SLURM_")},
            "config": str(config.resolve()), "config_sha256": sha256_file(config), "plan_sha256": job.identity,
            "amendment": job.cfg["stage03b"]["amendment"], "stage03a_snapshot": str(pins["snapshot"]),
            "pinned_files": {**base.files, **job.files}}, job.roots)
        seal_step(job.out, "inputs", job.identity, [job.out / "inputs.json", job.out / "provenance.json"], job.roots,
                  {"record": record})
    else:
        same = {k: done["record"][k] == record[k] for k in SAME_AS_3A}
        require(all(same.values()), f"rebuilt inputs differ from the sealed record: {same}")
    # Only block-2 training tokens of the SSL encoders are needed from here on.
    job.encoder = None
    return replace(td, tokens={}, images=None), record


def _execute(cfg: Mapping[str, Any], config: Path, roots: V3Roots, out: Path, checks: Checks,
             workers: int) -> dict[str, Any]:
    import torch

    from dinoexplora_pilot.v3.fixtures import run_fixtures
    from dinoexplora_pilot.v3.fixtures03a import run_stage03a_fixtures
    from dinoexplora_pilot.v3.fixtures03b import run_stage03b_fixtures

    started = time.monotonic()
    st = readout_settings(cfg)
    s = dg.DiagSettings.from_config(cfg["stage02"])
    ms = scoring.Settings.from_config(cfg["stage01"]["metrics"])
    require((s.tolerance_px, s.threshold) == (ms.tolerance_px, ms.threshold), "3B operating point differs from 1A")

    # 1. Fixtures before any real data is read (the 3A ones cover the reused readout, decoder and recipe).
    require(torch.cuda.is_available() and torch.cuda.get_device_name() == cfg["stage03b"]["gpu_name"],
            f"run inside the project {cfg['stage03b']['gpu_name']} allocation (H0 parity needs the archived GPU type)")
    fixtures = pd.concat([run_stage03b_fixtures(), run_stage03a_fixtures().assign(group=lambda t: "3a_" + t.group),
                          run_fixtures().assign(group="metrics")], ignore_index=True)
    write_csv(out / "fixtures.csv", fixtures, roots)
    n_ok = int((fixtures.status == "PASS").sum())
    checks.set("V3-03B-fixtures", "PASS" if n_ok == len(fixtures) else "FAIL",
               "every 3B fixture, the CPU 3A fixtures and the Stage 1 metric fixtures", f"{n_ok}/{len(fixtures)}",
               "fixtures.csv")
    require(n_ok == len(fixtures), "fixtures failed; see fixtures.csv")

    # 2. Pins and the plan.
    pins = verify_pins(cfg)
    base = load_base(cfg)
    tags, top16, files = s3a.load_pins(cfg, base)
    plan = make_plan(cfg, out.name)
    identity = fingerprint(plan)
    if (out / "plan.json").exists():
        require(fingerprint(read_json(out / "plan.json")) == identity, "saved plan differs: not an identical resume")
    else:
        write_json(out / "plan.json", plan, roots)
        write_text(out / "config_pilot_v3.yaml", config.read_text(), roots)
    pool = s3a.worker_pool(workers)
    job = s3a.Job(cfg, st, roots, out, identity, base, ms, s, pool, tags, files)
    job.cache |= {"edges": s3a.absolute_edges(base), "top16": top16, "sums1a": snapshot_sums(base.snapshot)}
    subs = {m: encoder_job(job, m) for m in MODELS}
    records: dict[str, Any] = {"models": {}}
    try:
        steps = [(job.out, "inputs")] + [(subs[m].out, k) for m in SSL_MODELS
                                          for k in ("fit_H0", "fit_H1", "fit_H2", "predict")]
        need_gpu = not all(step_done(o, k, identity) for o, k in steps)
        td = None
        if need_gpu:
            td, records["inputs"] = _inputs(job, pins, config)
        else:
            records["inputs"] = step_done(out, "inputs", identity)["record"]
        inp = records["inputs"]
        same = inp["same_as_3a"]
        cache_ok = all(r["ok"] for r in inp["cache"])
        checks.set("V3-03B-inputs", "PASS" if all(same.values()) and cache_ok else "FAIL",
                   "amendment, freeze r2, 1A/2A/2B/3A snapshots and the V2 archive as pinned; training frames, "
                   "targets and constants equal Stage 3A's sealed record; original block-2 tokens = V2 cache",
                   f"{sum(same.values())}/{len(same)} fields equal 3A; cache block 2 max |diff| "
                   f"{max(r['max_abs_diff'] for r in inp['cache']):.1e}", "inputs.json, provenance.json")
        require(all(same.values()) and cache_ok, "Stage 3B inputs differ from Stage 3A's")
        common = {"probe_seed": inp["probe_seed"], "inputs": inp,
                  "audit_ids": None if td is None else s3a.audit_batches(
                      td.ids, st["gradient_audit"]["purpose"], int(st["gradient_audit"]["batches"]),
                      int(st["gradient_audit"]["batch_frames"]))}
        job.cache |= common
        for model in MODELS:
            subs[model].cache |= common

        # 3. Per SSL encoder on the A100: tokens, fits, predictions (one encoder in memory at a time).
        for model in SSL_MODELS:
            sub = subs[model]
            if not all(step_done(sub.out, k, identity) for k in ("fit_H0", "fit_H1", "fit_H2", "predict")):
                sub.source, sub.inputs, sub.run = job.source, job.inputs, job.run
                sub.encoder = s3a.load_encoder(sub)
                tokens = s3a.extract(sub, job.run.images["train"])
                sub.train = replace(td, tokens=tokens)
            fits = fit_encoder(sub)
            sub.cache["fits"] = fits
            done = step_done(sub.out, "predict", identity)
            if done is None:
                paths, record = predict_encoder(sub)
                write_csv(sub.out / "prediction_audit.csv", pd.DataFrame(record["maps"]), roots)
                seal_step(sub.out, "predict", identity, [*paths, sub.out / "prediction_audit.csv"], roots,
                          {"record": record})
                done = step_done(sub.out, "predict", identity)
            records["models"][model] = {"fits": fits, "predict": done["record"]}
            sub.encoder = sub.train = sub.inputs = sub.run = None
            torch.cuda.empty_cache()
        job.inputs = job.run = None
        torch.cuda.empty_cache()
        # The H2 increment over H1 (fits and predictions; its strength statistics ride in H1's partitions).
        h2 = sum(records["models"][m]["fits"]["H2"]["seconds"] + records["models"][m]["predict"]["seconds"]["H2/e020"]
                 for m in SSL_MODELS)
        records["h2_increment"] = {"seconds": h2, "A100_h": h2 / 3600,
                                   "target_A100_h": float(cfg["stage03b"]["h2_increment_A100_h"]),
                                   "within_target": h2 / 3600 <= float(cfg["stage03b"]["h2_increment_A100_h"])}

        # 4. CPU scoring on the saved evidence, then the summary.
        scoring_pass(job, subs, pins)
        summary = summarize(job, checks, pins, subs, records)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    minutes = (time.monotonic() - started) / 60
    write_json(out / "resources.json", {
        "minutes": minutes, "workers": workers, "peak_gpu_memory_GB": torch.cuda.max_memory_allocated() / 1e9,
        "peak_host_memory_GB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
        "fit_seconds": {m: {h: r["seconds"] for h, r in records["models"][m]["fits"].items()} for m in SSL_MODELS},
        "predict_seconds": {m: records["models"][m]["predict"]["seconds"] for m in SSL_MODELS},
        "h2_increment": records["h2_increment"],
        "evidence_GB": sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e9}, roots)
    write_json(out / "reuse_record.json", reuse_record(cfg, pins), roots)
    log(f"Stage 3B finished in {minutes:.1f} min")
    return summary


def reuse_record(cfg: Mapping[str, Any], pins: Mapping[str, Any]) -> dict[str, Any]:
    """``reuse_record.json``: which evidence is reused (and how its identity was verified) and which is new.

    .. code-block:: python

        reuse_record(cfg, pins)["reused"]["IMG/e020, IMG/e050"]
    """
    snap = str(pins["snapshot"])
    return {
        "reused": {
            "original H0/e020, H1/e020, H2/e020 (fits, candidates, partitions)":
                f"{snap} (sealed; H0 reproduced V1 bitwise in 3A; two partitions rescored bitwise here)",
            "original controls (wrong frame, mean map)": "recomputed from the 3A snapshot's candidates; must equal 3A",
            "H0/e050 draws, all five encoders": "verified Stage 1A snapshot; the SSL replays must equal them",
            "IMG/e020, IMG/e050": f"{snap} (no retraining; protocol, masks and scoring compatibility checked)",
            "training frames and targets": "rebuilt; must equal 3A's sealed inputs record",
            "archived SSL encoders (u500)": "V2 physical-transfer archive (encoders.json digests)"},
        "new": {"SSL encoders": list(SSL_MODELS),
                "fits": "H0 to 50 epochs (must equal the archived per-update history), H1 and H2 to 20 epochs",
                "predictions": "H0 e020/e050, H1 e020, H2 e020 on six conditions; mean training maps",
                "partitions": "H0/e020, H0/e050 (replay), H1/e020 (with H2 strength) x six conditions",
                "controls": "wrong frame and mean map of all five encoders"},
        "not_used": "no SSL training, no encoder gradient, no fresh validation or test frames, no re-selection",
        "amendment": cfg["stage03b"]["amendment"]}


def _fmt(r: Mapping[str, Any]) -> str:
    seeds = ", ".join(f"{s:+.4f}" for s in r.get("seeds", []))
    return f"{r['estimate']:+.4f} [{r['low_95']:+.4f}, {r['high_95']:+.4f}]" + (f" (seeds {seeds})" if seeds else "")


def write_report(out: Path, roots: V3Roots, checks: Checks, summary: Mapping[str, Any] | None,
                 failure: str = "") -> None:
    """``REPORT.md``, ``stage.json`` and ``decision.json``: engineering status first, then the registered readings.

    .. code-block:: python

        write_report(out, roots, checks, summary)
    """
    lines = [f"# {TITLE}", "", f"Run `{out.name}`, written {time.strftime('%Y-%m-%d %H:%M:%S %Z')}.", "",
             ("Supervised readouts on frozen encoder tokens (labels supervise every head). The SSL encoders are the "
              "archived Stage 1A checkpoints; no SSL was run here."), "", "## Engineering checks", "",
             "| Check | Status | Expected | Observed |", "|---|---|---|---|"]
    lines += [f"| {r['id']} | {r['status']} | {r['expected']} | {r['observed']} |" for r in checks.rows.values()]
    if failure:
        lines += ["", "## Failure", "", "```", failure.strip()[-4000:], "```", "",
                  ("Expensive work stopped. Repair the cause above, then resume the same registered run with "
                   f"`sbatch slurm/v3_stage03b_encoders.sbatch {out.name.removeprefix('job_')}`.")]
    engineering = "PASS" if checks.passed() and not failure else "FAIL"
    readings_ = summary["readings"] if summary else None
    if summary is not None:
        scores = summary["tables"]["scores"]
        key = scores[(scores.condition == COMPOSITE) & (scores.angle == "all")
                     & (scores.metric == "irap_px2__frame_balanced__linear")]
        lines += ["", "## Composite IR-AP @ 2 px (frame-balanced, linear)", "",
                  "| Encoder | " + " | ".join(sorted(set(key.detector), key=lambda d: (d[:2] != "H0", d))) + " |",
                  "|---|" + "---|" * len(set(key.detector))]
        for model in [*MODELS, "IMG"]:
            g = key[key.model == model].set_index("detector")
            cells = [f"{g.estimate[d]:.4f}" if d in g.index else "-" for d in sorted(set(key.detector),
                                                                                    key=lambda d: (d[:2] != "H0", d))]
            lines.append(f"| {model} | " + " | ".join(cells) + " |")
        lines += ["", "## Stage 1 hierarchy per locked detector (physical composite; H1/e020 is primary)", "",
                  "| Detector | physical - original | Poisson - original | physical - Poisson | Reading |",
                  "|---|---|---|---|---|"]
        for d, r in readings_["detectors"].items():
            c = r["contrasts"]
            lines.append(f"| {d} | {_fmt(c['primary'])} | {_fmt(c['poisson'])} | {_fmt(c['physical_poisson'])} | "
                         f"{r['reading']} ({r['reason']}) |")
        lines += ["", "## Head effects and head-by-encoder interactions (composite IR-AP)", ""]
        lines += [f"- {k}: {_fmt(v)}" for k, v in readings_["head_effects"].items() if " H1/e020 - H0/e020" in k]
        lines += [f"- interaction {k}: {_fmt(v)}" for k, v in readings_["interactions"].items()]
        lines += ["", "## IMG benchmark gaps (composite IR-AP; "
                  + ("paired family intervals" if summary["comparable"] else "NONCOMPARABLE: estimates only") + ")",
                  ""]
        lines += [f"- {k}: {_fmt(v)}" for k, v in readings_["img_gaps"].items()]
        h2 = readings_["h2_increment"]
        lines += ["", "## Secondary strength endpoint H2/e020 (H_I, PROVISIONAL)", "",
                  f"Measured H2 increment {h2['A100_h']:.3f} A100-h (target <= {h2['target_A100_h']} A100-h).", ""]
        lines += [f"- {g['model']}: S1 {g['S1']} (log-MAE improvement {g['log_mae_improvement']:+.4f}), S2 {g['S2']} "
                  f"(Spearman {g['spearman']:+.3f}), S3 {g['S3']}; FP/frame {g['fp_per_frame_op_px2']:.1f}"
                  for g in readings_["strength"]["gates"]]
        lines += ["", ("All five encoders, the controls and IMG are scored on the seven open development families that "
                       "also informed diagnosis, design and the Stage 3A selection; two SSL seeds and seven families "
                       "are not a large independent sample. I_ref is a potential-derived A7 peak height at one dose. "
                       "The scientific reading stays PENDING until the agent has verified this evidence.")]
    write_json(out / "decision.json", {
        "stage": STAGE, "engineering": engineering, "scientific_decision": "PENDING",
        "readings": {d: r["reading"] for d, r in readings_["detectors"].items()} if readings_ else None,
        "img_comparable": summary["comparable"] if summary else None,
        "reason": "the agent verifies the evidence before any Stage 3C proposal"}, roots)
    write_text(out / "REPORT.md", "\n".join(lines) + "\n", roots)
    write_json(out / "stage.json", {"stage": STAGE, "title": TITLE, "run_id": out.name, "engineering": engineering,
                                    "scientific_decision": "PENDING", "checks": list(checks.rows.values()),
                                    "failure": failure[-4000:] if failure else ""}, roots)
