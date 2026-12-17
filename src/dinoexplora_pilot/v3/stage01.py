"""V3 Stage 1A: read-only replay and intensity-aware rescoring of V2 physical-transfer job 62941819 (GPU inference).

The archive stores ranked scores and hit flags but no candidate coordinates or matched A7 ordinals. This action
replays the saved frozen encoders and 50-epoch block-2 heads on the exact archived rows and views. It uses V2's input
loaders, batch layout, precision and decode, and runs inference only. It proves parity with every archived score and
hit flag, then scores reference-strength recall, IR-AP, strength strata and localization at 2 px and at a calibrated
0.05 Å⁻¹.

Outputs in ``reports/v3/stage_01/job_<id>/`` (see ``REPORT.md`` there):

- ``plan.json``, ``metric_spec.json``, ``metric_fixtures.csv``, ``provenance.json``, ``archive_inventory.csv``,
  ``calibration.csv``, ``strength_audit.csv``, ``historical_parity.csv``, ``run_matrix.csv``;
- ``scores.csv``, ``family_scores.csv``, ``contrasts.csv``, ``conclusion_changes.csv``, ``intensity_bins.csv``,
  ``recall_by_intensity.csv``, ``threshold_curves.parquet``, ``localization.csv``, ``decision.json``;
- ``evidence/`` (canonical Parquet: references per condition; candidates/AP events, matches and frames per
  partition; ``MANIFEST.csv``) and ``partitions/<model>/<condition>/`` (metrics, draws, receipts);
- ``panels/`` (fixed panel inputs and heatmaps), ``checks.csv``, ``stage.json``.

.. code-block:: python

    # on the allocated A100 (slurm/v3_stage01_reevaluate.sbatch):
    reevaluate("configs/pilot_v3.yaml", "job_123", budget_minutes=80, workers=16)
"""

import fcntl
import hashlib
import json
import multiprocessing
import os
import platform
import resource
import socket
import time
import traceback
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dinoexplora_pilot.v3 import metrics, scoring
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
from dinoexplora_pilot.v3.fixtures import run_fixtures

TITLE = "Stage 1A: intensity-aware rescoring of the latest physical-transfer encoders (job 62941819)"
STAGE = "1A"
COMPOSITE = "physical_mean"
CONTRASTS = (("physical minus original", "physical", "original"),
             ("poisson_only minus original", "poisson_only", "original"),
             ("physical minus poisson_only", "physical", "poisson_only"))
KEY_METRICS = ("ap_px2", "irap_px2__frame_balanced__linear", "wrecall_op_px2__frame_balanced__linear",
               "precision_op_px2", "fp_per_frame_op_px2", "recall_weakest_group_op_px2", "recall_top10_op_px2")
FRAME_COLUMNS = ["logical_id", "view_id", "family_id", "uuid", "pretty_formula", "role", "nominal_alpha_mrad",
                 "semiangle_effective_mrad", "depth_A", "depth_index", "orientation", "aberrations_json",
                 "field_sha256", "targets_sha256", "file_sha256", "q0_row", "q0_col", "q_step_inv_A", "path",
                 "probe_sum", "energy_kev", "candidate_id", "target_key", "meas_key", "probe_key"]


# ---------------------------------------------------------------------------------------------------------------------
# Small records
# ---------------------------------------------------------------------------------------------------------------------


@dataclass
class Checks:
    """Engineering acceptance rows (``PASS``/``FAIL``/``PENDING``/``NOT_APPLICABLE``), rewritten after every change.

    .. code-block:: python

        checks.set("V3-01A-fixtures", "PASS", "all fixtures", "95/95")
    """

    out: Path
    roots: V3Roots
    rows: dict[str, dict[str, str]] = field(default_factory=dict)

    def set(self, check: str, status: str, expected: str, observed: str, evidence: str = "") -> None:
        """Record one check and rewrite ``checks.csv``.

        .. code-block:: python

            checks.set("V3-01A-parity", "FAIL", "30 partitions", "29", "historical_parity.csv")
        """
        self.rows[check] = {"id": check, "status": status, "expected": expected, "observed": observed,
                            "evidence": evidence}
        write_csv(self.out / "checks.csv", pd.DataFrame(list(self.rows.values())), self.roots)

    def passed(self) -> bool:
        """True if no check failed and none is pending.

        .. code-block:: python

            checks.passed()
        """
        return all(r["status"] in ("PASS", "NOT_APPLICABLE") for r in self.rows.values())


@dataclass
class Condition:
    """One evaluation condition's frames (scoring order), model inputs and A7 reference tables.

    .. code-block:: python

        cond.frames.logical_id.tolist() == ids
    """

    name: str
    frames: pd.DataFrame
    images: Any
    references: dict[str, pd.DataFrame]
    labels: dict[str, str]


def log(message: str) -> None:
    """Timestamped progress line on standard output (the Slurm log).

    .. code-block:: python

        log("scoring original on clean")
    """
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


def _hash_files(paths: Iterable[Path]) -> dict[str, str]:
    return {str(p): sha256_file(p) for p in paths}


def _module_files() -> dict[str, str]:
    """SHA-256 of the V3 sources and of the V1/V2 modules whose behavior the replay depends on."""
    base = Path(__file__).resolve().parents[1]
    names = ["v3/" + p.name for p in sorted((base / "v3").glob("*.py"))]
    names += ["detection.py", "probe.py", "probe_targets.py", "labels.py", "views.py", "stage06.py", "pilot.py",
              "backbone.py", "lora.py", "v2/metrics.py", "v2/features.py", "v2/stage02.py", "v2/stage05_probe.py",
              "v2/physical_transfer_data.py", "v2/physical_transfer_eval.py", "v2/patch.py", "counting.py", "a7.py"]
    return {n: sha256_file(base / n) for n in names}


# ---------------------------------------------------------------------------------------------------------------------
# Plan, inventory and inputs
# ---------------------------------------------------------------------------------------------------------------------


def make_plan(cfg: Mapping[str, Any], run_id: str, panels: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The registered Stage 1A plan; its fingerprint binds every partition receipt (identical resume only).

    .. code-block:: python

        plan = make_plan(cfg, "job_123")
    """
    st = cfg["stage01"]
    return {"stage": STAGE, "run_id": run_id, "source": st["source"], "primary_models": st["primary_models"],
            "optional_models": st["optional_models"], "conditions": st["conditions"],
            "physical_weights": st["physical_weights"], "expected": st["expected"],
            "metric_spec_sha256": fingerprint(metrics.specification(st["metrics"])),
            "panels": dict(panels or {}), "panel_settings": st["panels"], "gpu_name": st["gpu_name"],
            "code": _module_files(), "v2_config_sha256": cfg["paths"]["v2_config_sha256"],
            "resources": {"request": "1 A100 40 GB, 32 CPUs, 2 h (shared QOS)",
                          "estimate": ("~10 min input loading and checks; ~30-60 s per partition (30 primary); "
                                       "~5 min summary; notebook ~5 min; independent checker ~10-20 min"),
                          "storage_estimate_GB": 0.6}}


def verify_source(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Bind the archived job's plan, encoder specs, heads and physical inputs to their recorded identities.

    Returns
    -------
    dict[str, Any]
        ``plan``, ``plan_sha256``, ``encoders``, ``fits`` (per model) and the source paths.

    .. code-block:: python

        source = verify_source(cfg)
    """
    st = cfg["stage01"]
    folder = Path(st["source"]["reports"])
    plan = read_json(folder / "plan.json")
    plan_sha = fingerprint(plan)
    encoders = read_json(folder / "encoders.json")
    for name, weight in st["physical_weights"].items():
        require(plan["condition_weights"][name] == weight, f"condition weight of {name} differs from the archive")
    fits = {}
    for model in [*st["primary_models"], *st["optional_models"]]:
        require(model in encoders, f"{model} is not in the archived encoders.json")
        fit = read_json(folder / "evaluation" / model / "fit.json")
        require(fit["plan"] == plan_sha, f"{model}: head fit belongs to another plan")
        require(fit["state"] == encoders[model]["state"], f"{model}: head was fitted on another encoder state")
        fits[model] = fit
    return {"folder": folder, "plan": plan, "plan_sha256": plan_sha, "encoders": encoders, "fits": fits}


def inventory(cfg: Mapping[str, Any], source: Mapping[str, Any]) -> pd.DataFrame:
    """``archive_inventory.csv``: the job 62941819 matrix in detail, other archives located for Stage 1B.

    .. code-block:: python

        table = inventory(cfg, verify_source(cfg))
    """
    st = cfg["stage01"]
    folder = source["folder"]
    rows = []
    for model, spec in source["encoders"].items():
        role = "primary" if model in st["primary_models"] else \
            "optional" if model in st["optional_models"] else "not registered"
        path = Path(spec["encoder"]["path"])
        exists = path.exists()
        file_ok = exists and sha256_file(path) == spec["encoder"]["file_sha256"]
        head = folder / "evaluation" / model / "head.pt"
        conditions = [c for c in st["conditions"]
                      if (folder / "evaluation" / model / c / "events.npz").exists()
                      and (folder / "evaluation" / model / c / "frames.csv").exists()]
        n_candidates = sum(int(pd.read_csv(folder / "evaluation" / model / c / "frames.csv",
                                           usecols=["n_candidates"]).n_candidates.sum()) for c in conditions)
        rows.append({"archive": "physical_transfer/job_62941819", "model": model, "role": role,
                     "recipe": spec["recipe"], "arm": spec["arm"], "seed": spec["seed"], "update": spec["update"],
                     "training": "21 families, 500-update schedule" if spec["recipe"] != "original" else "none",
                     "head": "linear block 2, 50 epochs, 1,575 clean frames", "checkpoint": str(path),
                     "checkpoint_exists": exists, "checkpoint_sha256_ok": file_ok, "encoder_state": spec["state"],
                     "head_exists": head.exists(),
                     "head_state": source["fits"].get(model, {}).get("head_state", ""),
                     "conditions_with_events": len(conditions), "post_nms_candidates": n_candidates,
                     "archived_coordinates": False, "archived_reference_ordinals": False,
                     "calibration": "per-frame manifest q0/dq (0.02 /A per px, origin 128)",
                     "recoverable": bool(file_ok and head.exists() and len(conditions) == len(st["conditions"])),
                     "stage": "1A" if role == "primary" else "1A optional / 1B"})
    head_study = Path(st["source"]["head_study_result"]).parents[2]
    for arm in sorted(p.name for p in head_study.iterdir() if p.is_dir()):
        for readout in sorted(p.name for p in (head_study / arm).iterdir() if p.is_dir()):
            for epoch in sorted(p.name for p in (head_study / arm / readout).iterdir() if p.is_dir()):
                exports = head_study / arm / readout / epoch / "exports" / "head"
                rows.append({"archive": "head_study/job_62923659", "model": f"{arm}/{readout}/{epoch}",
                             "role": "1B", "head": readout, "conditions_with_events": 1 if exports.exists() else 0,
                             "archived_coordinates": (exports / "candidates.parquet").exists(),
                             "archived_reference_ordinals": (exports / "ap_events.parquet").exists(),
                             "recoverable": (exports / "references.parquet").exists(), "stage": "1B"})
    stage5 = Path(cfg["paths"]["project"]) / "reports" / "v2" / "stage_05"
    for job in sorted(p for p in stage5.glob("job_*") if p.is_dir()):
        for milestone in sorted(job.glob("milestones/*/u*")):
            exports = milestone / "exports" / "head"
            rows.append({"archive": f"stage_05/{job.name}", "model": f"{milestone.parent.name}/{milestone.name}",
                         "role": "1B", "conditions_with_events": 1 if exports.exists() else 0,
                         "archived_coordinates": (exports / "candidates.parquet").exists(),
                         "archived_reference_ordinals": (exports / "ap_events.parquet").exists(),
                         "recoverable": (exports / "references.parquet").exists(), "stage": "1B"})
    return pd.DataFrame(rows)


def panel_frames(cfg: Mapping[str, Any], dev: pd.DataFrame) -> dict[str, Any]:
    """Fixed panel exposures, chosen from metadata and a keyed hash before any model is scored.

    .. code-block:: python

        panel_frames(cfg, dev)["frames"]
    """
    p = cfg["stage01"]["panels"]
    family = min(sorted(dev.family_id.unique()),
                 key=lambda f: hashlib.sha256(f"{p['purpose']}:{f}".encode()).hexdigest())
    chosen = dev[(dev.family_id == family) & (dev.depth_A == p["depth_A"])].sort_values("nominal_alpha_mrad")
    return {"family_id": family, "frames": chosen.logical_id.tolist(),
            "rule": f"keyed hash '{p['purpose']}' over sorted families; depth {p['depth_A']} A; each nominal angle"}


@dataclass
class Inputs:
    """The V2 run context and the six evaluation conditions, all read-only.

    .. code-block:: python

        inputs = load_inputs(cfg, source, device)
    """

    run: Any
    conditions: dict[str, Condition]
    families: list[str]
    weights: np.ndarray
    dose: float
    count_seed: int


def load_inputs(cfg: Mapping[str, Any], source: Mapping[str, Any], device: Any, keep_train: bool = False
                ) -> Inputs:
    """Load the verified V1 frames and references and the archived physical challenge, then rebuild the six inputs.

    ``keep_train`` keeps the 1,575 training model inputs (Stage 2A mean training maps); Stage 1A drops them.

    Raises
    ------
    ValueError
        If any identity differs from the archived run: readout protocol, probe inputs, family draws, challenge
        manifest, dose or labels.

    .. code-block:: python

        inputs = load_inputs(cfg, source, torch.device("cuda"))
    """
    from dinoexplora_pilot.counting import dose_quantile
    from dinoexplora_pilot.labels import LabelCache, cache_path, view_key
    from dinoexplora_pilot.stage06 import reference_table
    from dinoexplora_pilot.v2 import cohort, stage05_probe
    from dinoexplora_pilot.v2 import physical_transfer_data as data
    from dinoexplora_pilot.v2.common import load_v2_config
    from dinoexplora_pilot.v2.stage05_plan import verified

    st, plan = cfg["stage01"], source["plan"]
    cfg2 = load_v2_config(cfg["paths"]["v2_config"])
    settings = cfg2["physical_transfer"]
    require({k: settings[k] for k in plan["settings"]} == plan["settings"], "V2 physical-transfer settings changed")
    protocol = verified(cfg2["data_plan"]["stage2_verified"], "readout_protocol.json")
    require(sha256_file(protocol) == plan["readout"], "readout protocol differs from the archived plan")
    log("loading the verified V1 frames, A7 records and clean inputs (V2 loaders, read-only)")
    run, _ = stage05_probe.prepare(cfg["paths"]["v2_config"], device, protocol, {}, lambda *a, **kw: None)
    snapshot = Path(cfg2["paths"]["project"]) / cfg2["compare"]["short_schedule"]["snapshot"]
    require(sha256_file(snapshot / "SHA256SUMS") == cfg2["compare"]["short_schedule"]["inventory_sha256"],
            "archived trajectory inventory changed")
    require(run.identities() == read_json(verified(snapshot, "plan.json"))["probe_inputs"], "head inputs changed")
    with np.load(source["folder"] / "family_weights.npz") as saved:
        require(np.array_equal(saved["families"], run.families) and np.array_equal(saved["weights"], run.weights),
                "family resamples differ from the archived job")
    require(run.weights.shape == (st["expected"]["draws"] + 1, st["expected"]["families"])
            and np.all(run.weights[0] == 1), "unexpected family resample matrix")
    decode = run.ctx.decode
    require((decode.score_threshold, decode.match_radius_px) == (st["metrics"]["operating_threshold"],
                                                                 st["metrics"]["tolerance_px"]),
            f"V2 decode settings {decode} differ from the locked Stage 1 metric settings")
    # The training targets are never needed for inference-only replay; the images only for mean training maps.
    if not keep_train:
        run.images.pop("train", None)
    run.targets.pop("train", None)
    v1 = cohort.v1_config(cfg2)
    dose = dose_quantile(*map(float, v1["views"]["dose_range"]), settings["eval_dose_quantile"])
    require(dose == plan["dose"], "evaluation dose differs from the archived plan")
    _, dev = data.manifests(v1)
    ids = run.frames["validation"].frame_id.tolist()
    require(set(ids) == set(dev.logical_id) and len(ids) == st["expected"]["frames_per_condition"],
            "development frames differ")
    dev = dev.set_index("logical_id", drop=False).loc[ids].reset_index(drop=True)
    require(dev.family_id.tolist() == run.frames["validation"].family_id.tolist(), "development families changed")
    challenge = pd.read_parquet(source["folder"] / "development_challenge.parquet")
    recorded = fingerprint(challenge.sort_values(["logical_id", "role"])[
        ["logical_id", "role", "field_sha256", "targets_sha256", "file_sha256"]].values.tolist())
    require(recorded == read_json(source["folder"] / "physical_inputs.json")["development_views"],
            "development challenge manifest differs from the archived identity")
    label_cache = cache_path(Path(st["source"]["data"]) / "labels")
    require(label_cache.exists(), f"physical A7 labels missing at {label_cache}")
    conditions = {}
    nominal_refs = {r.view_id: run.ctx.references[r.logical_id] for r in dev.itertuples()}
    nominal_labels = {r.view_id: run.ctx.inputs.labels[r.logical_id].digest() for r in dev.itertuples()}
    with LabelCache.open(label_cache, read_only=True) as store:
        for name in st["conditions"]:
            if name in ("clean", "nominal_counted"):
                rows, refs, labels = dev, nominal_refs, nominal_labels
            else:
                rows = challenge[challenge.role == name].set_index("logical_id", drop=False).loc[ids]
                rows = rows.reset_index(drop=True)
                refs, labels = {}, {}
                for view in rows.to_dict("records"):
                    record = store.get(view_key(view))
                    require(record is not None, f"missing physical label {view['view_id']}")
                    refs[view["view_id"]] = reference_table(record, run.ctx.inputs.edges)
                    labels[view["view_id"]] = record.digest()
            if name == "clean":
                images = run.images["validation"]
            else:
                log(f"realizing {name} model inputs (keyed counts, dose {dose:.0f})")
                images = data.evaluation_images(rows, name, dose, settings["eval_count_seed"], run.stacks)
            conditions[name] = Condition(name, rows.copy(), images, refs, labels)
    return Inputs(run, conditions, list(run.families), run.weights, float(dose), int(settings["eval_count_seed"]))


def calibration_audit(inputs: Inputs) -> pd.DataFrame:
    """Reciprocal axes read from one file per condition and nominal angle, against the per-frame manifest values.

    .. code-block:: python

        calibration_audit(inputs).query("not ok")
    """
    import h5py

    expected = (np.arange(256) - 128) * 0.02
    rows = []
    for name, cond in inputs.conditions.items():
        f = cond.frames
        for angle, group in f.groupby("nominal_alpha_mrad"):
            view = group.iloc[0]
            with h5py.File(view["path"], "r") as h5:
                qx, qy = h5["qx"][()].ravel(), h5["qy"][()].ravel()
                shape = h5[view["target_key"]].shape
            # The manifest step is a float mean of np.diff(qx) (0.019999999999999997), so compare within tolerance.
            manifest_ok = bool(np.allclose(group.q_step_inv_A, 0.02, rtol=0, atol=1e-9) and group.q0_row.eq(128).all()
                               and group.q0_col.eq(128).all())
            axes_ok = qx.shape == (256,) and qy.shape == (256,) and np.allclose(qx, expected, rtol=0, atol=1e-9) \
                and np.allclose(qy, expected, rtol=0, atol=1e-9)
            rows.append({"condition": name, "nominal_alpha_mrad": int(angle), "file": view["path"],
                         "target_shape": str(shape), "qx_first_last": f"{qx[0]:.4f}..{qx[-1]:.4f}",
                         "qy_first_last": f"{qy[0]:.4f}..{qy[-1]:.4f}", "dq_row": float(qx[1] - qx[0]),
                         "dq_col": float(qy[1] - qy[0]), "origin_row": int(np.argmin(np.abs(qx))),
                         "origin_col": int(np.argmin(np.abs(qy))),
                         "mapping": "row -> qx (array axis 0, A7 x); col -> qy (axis 1)",
                         "units": "1/Angstrom, cycles per Angstrom (alpha = lambda q)",
                         "manifest_ok": manifest_ok, "axes_ok": bool(axes_ok), "ok": bool(manifest_ok and axes_ok)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# One partition
# ---------------------------------------------------------------------------------------------------------------------


def reference_frame(cond: Condition, edges: np.ndarray, s: scoring.Settings) -> pd.DataFrame:
    """The condition's canonical reference table: every accepted A7 center in frame and A7 order, with strata.

    .. code-block:: python

        refs = reference_frame(cond, run.ctx.inputs.edges, s)
    """
    parts = []
    for i, row in enumerate(cond.frames.itertuples(index=False)):
        refs = cond.references[row.view_id]
        q = metrics.to_q(refs["row"].to_numpy(), refs["col"].to_numpy(), row.q0_row, row.q0_col, row.q_step_inv_A,
                         row.q_step_inv_A)
        parts.append(pd.DataFrame({"frame_index": i, "logical_id": row.logical_id, "view_id": row.view_id,
                                   "ordinal": np.arange(len(refs)), "row": refs["row"].to_numpy(np.float64),
                                   "col": refs["col"].to_numpy(np.float64), "qx": q[:, 0], "qy": q[:, 1],
                                   "z": refs["z"].to_numpy(np.float64), "I_ref": refs["I_G"].to_numpy(np.float64),
                                   "absolute_bin": refs["intensity_bin"].to_numpy(np.int8)}))
    table = pd.concat(parts, ignore_index=True)
    strata = metrics.strength_strata(table.I_ref.to_numpy(), table.frame_index.to_numpy(), s.rank_bins,
                                     s.relative_edges, s.strongest_max, s.weakest_min)
    extra = {"rank_in_frame": strata.rank, "rank_percentile": strata.percentile, "rank_bin": strata.rank_bin,
             "relative_strength": strata.relative, "relative_bin": strata.relative_bin,
             "strongest_group": strata.strongest, "weakest_group": strata.weakest}
    extra |= {f"top{k}": strata.top_k(k) for k in s.strongest_k}
    # Visibility and overlap need measured-image diagnostics (Stage 2); kept explicit and empty here.
    extra |= {"I_meas": np.full(len(table), np.nan, np.float32), "visibility_tag": None}
    return table.assign(**extra)


def heatmaps(run: Any, head: Any, grids: Any) -> np.ndarray:
    """V2's head forward in V2's batch layout and precision scope (``physical_transfer_eval.score_condition``).

    .. code-block:: python

        maps = heatmaps(run, head, stage05_probe.extract(run, encoder, images))
    """
    import torch

    from dinoexplora_pilot.probe import head_scope

    maps = []
    with torch.no_grad(), head_scope(run.device.type):
        for begin in range(0, len(grids), run.s6.batch):
            maps.append(head(grids[begin:begin + run.s6.batch])[1][:, 0].cpu().numpy())
    return np.concatenate(maps)


def historical_parity(model: str, condition: str, part: scoring.Partition, archived: Path, weights: np.ndarray,
                      families: Sequence[str], replay_ap: np.ndarray) -> dict[str, Any]:
    """Exact comparison of the replay with the archived frames, events, AP and AP draws of one partition.

    .. code-block:: python

        row = historical_parity("original", "clean", part, folder, run.weights, run.families, result.draws["ap_px2"])
    """
    from dinoexplora_pilot.v2.metrics import LevelAP

    frames = pd.read_csv(archived / "frames.csv")
    result = read_json(archived / "result.json")
    with np.load(archived / "events.npz") as e:
        score, tp = e["score"], e["tp"]
    with np.load(archived / "draws.npz") as d:
        old_draws = d["ap"]
    row: dict[str, Any] = {"model": model, "condition": condition, "frames": len(frames)}
    row["frame_order"] = frames.logical_id.tolist() == part.frames.logical_id.tolist() and \
        frames.view_id.tolist() == part.frames.view_id.tolist()
    replay_counts = _frame_counts(part)
    columns = ["n_references", "n_candidates", "n_predictions", "tp", "fp", "fn"]
    equal = (frames[columns].to_numpy() == replay_counts[columns].to_numpy()) if row["frame_order"] else None
    row["frame_counts"] = bool(equal is not None and equal.all())
    if equal is not None and not equal.all():
        i, j = np.argwhere(~equal)[0]
        row["first_count_difference"] = (f"{frames.logical_id[i]} {columns[j]}: archived {frames[columns[j]][i]}, "
                                         f"replay {replay_counts[columns[j]][i]}")
    new_score = part.events["score"].to_numpy(np.float32)
    new_tp = part.events["ref_px2"].to_numpy() >= 0
    row["n_events"] = len(score)
    row["scores_bitwise"] = len(new_score) == len(score) and bool(np.array_equal(new_score, score))
    row["ranked_flags"] = len(new_tp) == len(tp) and bool(np.array_equal(new_tp, tp))
    if not (row["scores_bitwise"] and row["ranked_flags"]):
        n = min(len(score), len(new_score))
        bad = np.flatnonzero((score[:n] != new_score[:n]) | (tp[:n] != new_tp[:n]))
        k = int(bad[0]) if len(bad) else n
        fi = int(part.events["frame_index"].iloc[k]) if k < len(part.events) else -1
        row["first_event_difference"] = (f"event {k} (frame {part.frames.logical_id.iloc[fi] if fi >= 0 else '?'}, "
                                         f"rank {part.events['rank'].iloc[k] if k < len(part.events) else '?'}): "
                                         f"archived {score[k] if k < len(score) else None}/"
                                         f"{tp[k] if k < len(tp) else None}, "
                                         f"replay {new_score[k] if k < len(new_score) else None}/"
                                         f"{new_tp[k] if k < len(new_tp) else None}")
    index = {f: i for i, f in enumerate(families)}
    family = frames.family_id.map(index).to_numpy()
    refs = np.bincount(family, weights=frames.n_references, minlength=len(families))
    archived_ap = LevelAP(score, tp, np.repeat(family, frames.n_candidates), refs, tp_levels_only=True).ap(weights)
    row["ap_result_json"] = result["ap"]
    row["ap_archived_events"] = float(archived_ap[0])
    row["ap_replay"] = float(replay_ap[0])
    row["ap_archived_vs_result"] = abs(archived_ap[0] - result["ap"]) <= 1e-9
    row["ap_replay_vs_result"] = abs(replay_ap[0] - result["ap"]) <= 1e-9
    # A resample without references has an undefined AP on both sides; it counts as equal.
    both_nan = np.isnan(replay_ap) & np.isnan(old_draws)
    row["ap_draws_max_abs_difference"] = float(np.max(np.where(both_nan, 0.0, np.abs(replay_ap - old_draws))))
    row["ap_draws"] = len(replay_ap) == len(old_draws) and row["ap_draws_max_abs_difference"] <= 1e-9
    totals = replay_counts[["tp", "fp", "fn"]].sum()
    row["totals_vs_result"] = all(int(totals[k]) == int(result[k]) for k in ("tp", "fp", "fn"))
    keys = ("frame_order", "frame_counts", "scores_bitwise", "ranked_flags", "ap_archived_vs_result",
            "ap_replay_vs_result", "ap_draws", "totals_vs_result")
    row["status"] = "PASS" if all(bool(row[k]) for k in keys) else "FAIL"
    return row


def _frame_counts(part: scoring.Partition) -> pd.DataFrame:
    n = len(part.frames)
    refs = np.bincount(part.references.frame_index, minlength=n)
    cands = np.bincount(part.events.frame_index, minlength=n)
    tp = np.bincount(part.operating["op_px2"].frame_index, minlength=n)
    return pd.DataFrame({"n_references": refs, "n_candidates": cands, "n_predictions": part.n_primary, "tp": tp,
                         "fp": part.n_primary - tp, "fn": refs - tp})


def head_study_crosscheck(cfg: Mapping[str, Any], source: Mapping[str, Any], part: scoring.Partition
                          ) -> dict[str, Any]:
    """Compare the original/clean replay with the head-study export of the same encoder, head and frames.

    .. code-block:: python

        head_study_crosscheck(cfg, source, part)["status"]
    """
    import pyarrow.parquet as pq

    st = cfg["stage01"]["source"]
    folder = Path(st["head_study_export"])
    epochs = {r["epoch"]: r for r in read_json(st["head_study_result"])["epochs"]}
    row: dict[str, Any] = {"export": str(folder)}
    row["head_state"] = epochs[50]["head_state"] == source["fits"]["original"]["head_state"]
    tables = {t: pq.read_table(folder / f"{t}.parquet").to_pandas() for t in ("frames", "candidates", "ap_events",
                                                                               "matches", "references")}
    order = {f: i for i, f in enumerate(part.frames.logical_id)}
    row["frames"] = tables["frames"].frame_id.tolist() == part.frames.logical_id.tolist()
    c = tables["candidates"]
    ev = part.events
    row["candidate_coordinates"] = len(c) == len(ev) and bool(
        np.array_equal(c.frame_id.astype(str).map(order).to_numpy(), ev.frame_index.to_numpy())
        and np.array_equal(c["rank"].to_numpy(), ev["rank"].to_numpy())
        and np.array_equal(c["row"].to_numpy(), ev["row"].to_numpy().astype(np.int16))
        and np.array_equal(c["col"].to_numpy(), ev["col"].to_numpy().astype(np.int16))
        and np.array_equal(c["score"].to_numpy(np.float32), ev["score"].to_numpy(np.float32)))
    offset = np.r_[0, np.cumsum(np.bincount(part.references.frame_index, minlength=len(part.frames)))[:-1]]
    local = np.where(ev.ref_px2 >= 0, ev.ref_px2 - offset[ev.frame_index], -1)
    a = tables["ap_events"]
    row["ranked_ordinals"] = len(a) == len(ev) and bool(np.array_equal(a.ref_index.to_numpy(), local))
    m = tables["matches"]
    op = part.operating["op_px2"]
    mine = sorted(zip(op.frame_index.tolist(), op["rank"].tolist(),
                      (op.ref - offset[op.frame_index]).tolist(), strict=True))
    theirs = sorted(zip(m.frame_id.astype(str).map(order).tolist(), m["rank"].tolist(), m.ref_index.tolist(),
                        strict=True))
    row["operating_matches"] = mine == theirs
    r = tables["references"]
    row["references"] = len(r) == len(part.references) and bool(
        np.array_equal(r["row"].to_numpy(), part.references["row"].to_numpy())
        and np.array_equal(r["I_G"].to_numpy(), part.references["I_ref"].to_numpy()))
    row["status"] = "PASS" if all(row[k] for k in ("head_state", "frames", "candidate_coordinates",
                                                   "ranked_ordinals", "operating_matches", "references")) else "FAIL"
    return row


def write_evidence(folder: Path, model: str, condition: str, part: scoring.Partition, roots: V3Roots,
                   context: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Canonical candidates/AP events, operating-point matches and per-frame counts of one partition (Parquet).

    Keys: ``(condition, logical_id, view_id)`` identifies an exposure; ``(logical_id, ordinal)`` a reference in A7
    order; ``(model, logical_id, rank)`` a candidate. Unmatched references and candidates are reconstructible from
    the full reference and candidate tables.

    .. code-block:: python

        rows = write_evidence(out / "evidence" / model / condition, model, condition, part, roots, context)
    """
    frames, refs, ev = part.frames, part.references, part.events
    offset = np.r_[0, np.cumsum(np.bincount(refs.frame_index, minlength=len(frames)))[:-1]]
    ids = pd.Categorical.from_codes(ev.frame_index.to_numpy(), categories=frames.logical_id.tolist())

    def local(global_index: np.ndarray, frame: np.ndarray) -> np.ndarray:
        return np.where(global_index >= 0, global_index - offset[frame], -1).astype(np.int32)

    strength = refs.I_ref.to_numpy()
    candidates = pd.DataFrame({
        "logical_id": ids, "rank": ev["rank"].to_numpy(np.int32), "row": ev["row"].to_numpy().astype(np.int16),
        "col": ev["col"].to_numpy().astype(np.int16), "score": ev["score"].to_numpy(),  # archive precision
        "primary": ev["primary"].to_numpy(bool),
        "ref_px2": local(ev.ref_px2.to_numpy(), ev.frame_index.to_numpy()),
        "dist_px2": ev.dist_px2.to_numpy(np.float32),
        "ref_q005": local(ev.ref_q005.to_numpy(), ev.frame_index.to_numpy()),
        "dist_q005": ev.dist_q005.to_numpy(np.float32),
        "I_ref_px2": np.where(ev.ref_px2 >= 0, strength[np.maximum(ev.ref_px2, 0)], np.nan),
        "I_pred": np.full(len(ev), np.nan, np.float32)})
    match_parts = []
    for protocol, table in part.operating.items():
        fi = table.frame_index.to_numpy()
        match_parts.append(pd.DataFrame({
            "protocol": protocol, "logical_id": pd.Categorical.from_codes(fi, categories=frames.logical_id.tolist()),
            "rank": table["rank"].to_numpy(np.int32), "ordinal": local(table.ref.to_numpy(), fi),
            "distance": table.distance.to_numpy(np.float64),
            "unit": "q_inv_A" if protocol.endswith("q005") else "px"}))
    matches = pd.concat(match_parts, ignore_index=True)
    counts = _frame_counts(part)
    for protocol, table in part.operating.items():
        counts[f"tp_{protocol}"] = np.bincount(table.frame_index, minlength=len(frames))
    keep = [c for c in [*FRAME_COLUMNS, "family_index", "dose", "label_sha256"] if c in frames and c != "path"]
    frame_table = pd.concat([frames[keep].reset_index(drop=True), counts], axis=1)
    frame_table = frame_table.assign(model=model, condition=condition, **context)
    rows = []
    for name, table, keys in (("candidates", candidates, "logical_id, rank"),
                              ("matches", matches, "protocol, logical_id, rank | logical_id, ordinal"),
                              ("frames", frame_table, "condition, logical_id, view_id")):
        path = folder / f"{name}.parquet"
        digest = write_parquet(path, table, roots)
        rows.append({"model": model, "condition": condition, "table": name, "path": str(path), "rows": len(table),
                     "bytes": path.stat().st_size, "sha256": digest, "keys": keys,
                     "roles": "candidates and ranked AP events (all post-NMS candidates)" if name == "candidates"
                     else name})
    return rows


# ---------------------------------------------------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------------------------------------------------


def composite(draws: Mapping[str, Mapping[str, np.ndarray]], weights: Mapping[str, float]) -> dict[str, np.ndarray]:
    """Physical-challenge composite of every draw metric, inside each draw; absent if a component is missing.

    .. code-block:: python

        composite({"astig_D": {...}, ...}, cfg["stage01"]["physical_weights"])["ap_px2"]
    """
    if not all(c in draws for c in weights):
        return {}
    names = set.intersection(*(set(draws[c]) for c in weights))
    return {n: sum(w * draws[c][n] for c, w in weights.items()) for n in sorted(names)}


def contrast_rows(label: str, left: Sequence[str], right: Sequence[str], draws: Mapping[str, Mapping[str, Any]],
                  update: int, planning_delta: float) -> list[dict[str, Any]]:
    """Paired seed differences averaged inside each family draw; 95% percentile interval over rows 1..N.

    .. code-block:: python

        contrast_rows("physical minus original", ["p_s0", "p_s1"], ["original"] * 2, draws, 500, 0.01)
    """
    rows = []
    conditions = [c for c in draws[left[0]] if all(c in draws[m] for m in [*left, *right])]
    for condition in conditions:
        for metric in sorted(draws[left[0]][condition]):
            diffs = [draws[a][condition][metric] - draws[b][condition][metric]
                     for a, b in zip(left, right, strict=True)]
            mean = np.mean(diffs, axis=0)
            tail = mean[1:]
            defined = np.isfinite(tail)
            low, high = (np.quantile(tail[defined], [0.025, 0.975]) if defined.any() else (np.nan, np.nan))
            vs_zero = "above zero" if low > 0 else "below zero" if high < 0 else "includes zero"
            if not defined.any():
                vs_zero = "undefined"
            rows.append({"comparison": label, "update": update, "condition": condition, "metric": metric,
                         **{f"seed{i}": float(d[0]) for i, d in enumerate(diffs)}, "estimate": float(mean[0]),
                         "low_95": float(low), "high_95": float(high), "defined_draws": int(defined.sum()),
                         "interval_vs_zero": vs_zero,
                         "interval_vs_planning_delta": ("upper bound below planning delta" if high < planning_delta
                                                        else "spans planning delta" if low < planning_delta
                                                        else "lower bound at or above planning delta")})
    return rows


def summarize(cfg: Mapping[str, Any], out: Path, roots: V3Roots, scored: Sequence[str], families: Sequence[str]
              ) -> dict[str, Any]:
    """Concatenate the partition outputs; write scores, contrasts, strata, curves, localization and the decision.

    .. code-block:: python

        summary = summarize(cfg, out, roots, ["original", ...], run.families)
    """
    st = cfg["stage01"]
    conditions = st["conditions"]
    specs = read_json(Path(st["source"]["reports"]) / "encoders.json")
    draws: dict[str, dict[str, dict[str, np.ndarray]]] = {}
    scores, fam_rows, strata, curves, loc = [], [], [], [], []
    for model in scored:
        draws[model] = {}
        tags = {k: specs[model][k] for k in ("arm", "recipe", "seed", "update")}
        for condition in conditions:
            folder = out / "partitions" / model / condition
            if not (folder / "receipt.json").exists():
                continue
            with np.load(folder / "draws.npz") as d:
                draws[model][condition] = {k: d[k] for k in d.files}
            point = read_json(folder / "metrics.json")
            scores.append({"model": model, "condition": condition, **tags, **point})
            f = pd.read_csv(folder / "families.csv").assign(model=model, condition=condition)
            fam_rows.append(f.assign(family_id=[families[i] for i in f.family_index]))
            for name, sink in (("strata", strata), ("curve", curves), ("localization", loc)):
                sink.append(pd.read_csv(folder / f"{name}.csv").assign(model=model, condition=condition, **tags))
        if all(c in draws[model] for c in st["physical_weights"]):
            draws[model][COMPOSITE] = composite(draws[model], st["physical_weights"])
            scores.append({"model": model, "condition": COMPOSITE, **tags,
                           **{k: float(v[0]) for k, v in draws[model][COMPOSITE].items()}})
    score_table = pd.DataFrame(scores)
    write_csv(out / "scores.csv", score_table, roots)
    write_csv(out / "family_scores.csv", pd.concat(fam_rows, ignore_index=True), roots)
    write_csv(out / "recall_by_intensity.csv", pd.concat(strata, ignore_index=True), roots)
    write_parquet(out / "threshold_curves.parquet", pd.concat(curves, ignore_index=True), roots)
    write_csv(out / "localization.csv", pd.concat(loc, ignore_index=True), roots)

    # Paired contrasts at the primary horizon, then the supplementary rows that were scored.
    rows = []
    delta = float(st["metrics"]["planning_delta"])
    seeds = st["seeds"]

    def members(arm: str, update: int, prefix: str = "early") -> list[str]:
        if arm == "original":
            return ["original"] * len(seeds)
        return [f"{prefix}_{arm}_s{s}_u{update}" if prefix == "early" else f"archived_{arm}_s{s}" for s in seeds]

    for update in (500, 250):
        for label, left, right in CONTRASTS:
            a, b = members(left, update), members(right, update)
            if all(m in draws and COMPOSITE in draws[m] for m in [*a, *b]):
                rows += contrast_rows(label, a, b, draws, update, delta)
    for arm in st["arms"]:
        a, b = members(arm, 500), members(arm, 500, prefix="archived")
        if all(m in draws and COMPOSITE in draws[m] for m in [*a, *b]):
            rows += contrast_rows(f"early loss effect, {arm}", a, b, draws, 500, delta)
    contrasts = pd.DataFrame(rows)
    write_csv(out / "contrasts.csv", contrasts, roots)
    changes = conclusion_changes(contrasts)
    write_csv(out / "conclusion_changes.csv", changes, roots)
    return {"scores": score_table, "contrasts": contrasts, "changes": changes}


def conclusion_changes(contrasts: pd.DataFrame) -> pd.DataFrame:
    """Whether the interval-versus-zero reading of each primary contrast changes from AP to the strength metrics.

    .. code-block:: python

        conclusion_changes(contrasts)
    """
    if contrasts.empty:
        return pd.DataFrame()
    focus = contrasts[(contrasts["update"] == 500) & contrasts.metric.isin(KEY_METRICS)
                      & contrasts.comparison.isin([c[0] for c in CONTRASTS])]
    rows = []
    for (comparison, condition), g in focus.groupby(["comparison", "condition"], sort=False):
        reading = g.set_index("metric")["interval_vs_zero"]
        base = reading.get("ap_px2", "undefined")
        for metric in KEY_METRICS[1:]:
            if metric in reading:
                rows.append({"comparison": comparison, "condition": condition, "metric": metric,
                             "ap_reading": base, "metric_reading": reading[metric],
                             "changes": reading[metric] != base})
    return pd.DataFrame(rows)


def write_report(cfg: Mapping[str, Any], out: Path, roots: V3Roots, checks: Checks, summary: Mapping[str, Any] | None,
                 failure: str = "") -> None:
    """``REPORT.md`` and ``stage.json``: engineering status first, then the exploratory retrospective result.

    .. code-block:: python

        write_report(cfg, out, roots, checks, summary)
    """
    lines = [f"# {TITLE}", "", f"Run `{out.name}`, written {time.strftime('%Y-%m-%d %H:%M:%S %Z')}.", "",
             "## Engineering checks", "", "| Check | Status | Expected | Observed |", "|---|---|---|---|"]
    for r in checks.rows.values():
        lines.append(f"| {r['id']} | {r['status']} | {r['expected']} | {r['observed']} |")
    if failure:
        lines += ["", "## Failure", "", "```", failure.strip()[-4000:], "```", "",
                  ("Expensive work stopped. Repair the cause above, then resume the same registered run with "
                   f"`sbatch slurm/v3_stage01_reevaluate.sbatch {out.name.removeprefix('job_')}`.")]
    decision = {"stage": STAGE, "engineering": "PASS" if checks.passed() and not failure else "FAIL",
                "scientific_decision": "PENDING",
                "reason": "retrospective metrics are exploratory; the agent verifies the evidence before any decision"}
    if summary is not None and not summary["contrasts"].empty:
        sc, ct = summary["scores"], summary["contrasts"]
        names = {"original": "Original", "early_physical_s0_u500": "Physical s0", "early_physical_s1_u500":
                 "Physical s1", "early_poisson_only_s0_u500": "Poisson s0", "early_poisson_only_s1_u500": "Poisson s1"}
        lines += ["", "## Absolute scores at 500 updates (physical-challenge composite)", "",
                  ("| Model | AP@2px | IR-AP (frame-balanced) | R_I@0.5 (frame-balanced) | Precision@0.5 | FP/frame "
                   "| Weakest-quarter recall | Top-10 recall |"), "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for model, label in names.items():
            r = sc[(sc.model == model) & (sc.condition == COMPOSITE)]
            if len(r):
                r = r.iloc[0]
                lines.append(f"| {label} | " + " | ".join(f"{r[m]:.5f}" if m != "fp_per_frame_op_px2" else
                                                          f"{r[m]:.1f}" for m in KEY_METRICS) + " |")
        lines += ["", "## Paired contrasts (seed mean; 95% whole-family interval, conditional on seeds 0 and 1)", "",
                  "| Comparison | Condition | Metric | Seed 0 | Seed 1 | Estimate [95%] | Reading |",
                  "|---|---|---|---:|---:|---|---|"]
        key = ct[(ct["update"] == 500) & ct.metric.isin(KEY_METRICS[:3]) & ct.condition.isin([COMPOSITE, "clean",
                                                                                            "nominal_counted"])]
        for r in key.itertuples():
            lines.append(f"| {r.comparison} | {r.condition} | {r.metric} | {r.seed0:+.5f} | {r.seed1:+.5f} | "
                         f"{r.estimate:+.5f} [{r.low_95:+.5f}, {r.high_95:+.5f}] | {r.interval_vs_zero} |")
        primary = ct[(ct["update"] == 500) & (ct.condition == COMPOSITE)
                     & (ct.metric == "irap_px2__frame_balanced__linear")].set_index("comparison")
        decision["primary_contrasts"] = {k: {c: primary.loc[k, c] for c in ("estimate", "low_95", "high_95",
                                                                            "interval_vs_zero",
                                                                            "interval_vs_planning_delta")}
                                         for k in primary.index}
        lines += ["", ("These retrospective strength metrics are exploratory: they were defined after the V2 "
                       "result was known and were not preregistered. I_ref is a potential-derived peak height (A7 "
                       "I_G), not a calibrated scattered intensity. The frame-balanced estimand is primary because "
                       "I_G scale grows with thickness. The scientific decision stays PENDING until the agent has "
                       "verified this evidence.")]
    write_json(out / "decision.json", decision, roots)
    write_text(out / "REPORT.md", "\n".join(lines) + "\n", roots)
    status = decision["engineering"]
    write_json(out / "stage.json", {"stage": STAGE, "title": TITLE, "run_id": out.name, "engineering": status,
                                    "scientific_decision": "PENDING", "checks": list(checks.rows.values()),
                                    "failure": failure[-4000:] if failure else ""}, roots)


# ---------------------------------------------------------------------------------------------------------------------
# The action
# ---------------------------------------------------------------------------------------------------------------------


def reevaluate(config: Path | str, run_id: str, budget_minutes: float, workers: int) -> int:
    """Run Stage 1A end to end inside one allocation; return 0 only if every engineering check passed.

    A completed partition (``receipt.json`` with matching plan fingerprint and file digests) is reused, so a resubmit
    with the same run ID resumes the identical registered run.

    .. code-block:: python

        status = reevaluate("configs/pilot_v3.yaml", "job_123", 80, 16)
    """
    cfg = load_v3_config(config)
    roots = v3_roots(cfg)
    require(run_id.startswith("job_") and run_id[4:].isdigit(), "expected run ID job_<numeric Slurm ID>")
    out = roots.guard(roots.reports / "stage_01" / run_id)
    out.mkdir(parents=True, exist_ok=True)
    checks = Checks(out, roots)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            summary = _execute(cfg, Path(config), roots, out, checks, budget_minutes, workers)
            write_report(cfg, out, roots, checks, summary)
        except Exception:  # noqa: BLE001 - every failure becomes the readable failure report
            failure = traceback.format_exc()
            log(failure)
            write_report(cfg, out, roots, checks, None, failure)
            return 1
        finally:
            (out / ".lock").unlink(missing_ok=True)
    return 0 if checks.passed() else 1


def _execute(cfg: Mapping[str, Any], config: Path, roots: V3Roots, out: Path, checks: Checks, budget_minutes: float,
             workers: int) -> dict[str, Any]:
    import torch

    from dinoexplora_pilot.pilot import load_head
    from dinoexplora_pilot.probe import tensor_sha256
    from dinoexplora_pilot.probe_targets import geometric_mask
    from dinoexplora_pilot.v2 import stage05_probe

    started = time.monotonic()
    st = cfg["stage01"]
    s = scoring.Settings.from_config(st["metrics"])
    for check, note in (("V3-01A-fixtures", "metric fixtures"), ("V3-01A-inputs", "source identities"),
                        ("V3-01A-calibration", "reciprocal axes"), ("V3-01A-parity", "historical parity"),
                        ("V3-01A-crosscheck", "head-study coordinates"), ("V3-01A-integrity", "canonical keys"),
                        ("V3-01A-consistency", "equal-weight identities"), ("V3-01A-contrasts", "paired contrasts")):
        checks.set(check, "PENDING", note, "not run")

    # 1. Fixtures and the locked metric specification come before any real-data score is read.
    spec = metrics.specification(st["metrics"])
    write_json(out / "metric_spec.json", spec, roots)
    fixtures = run_fixtures()
    write_csv(out / "metric_fixtures.csv", fixtures, roots)
    n_pass = int((fixtures.status == "PASS").sum())
    checks.set("V3-01A-fixtures", "PASS" if n_pass == len(fixtures) else "FAIL", "every hand-computed fixture",
               f"{n_pass}/{len(fixtures)}", "metric_fixtures.csv")
    require(n_pass == len(fixtures), "metric fixtures failed; see metric_fixtures.csv")

    # 2. Device, source identities and inventory.
    device = torch.device("cuda")
    require(torch.cuda.is_available() and torch.cuda.get_device_name() == st["gpu_name"],
            f"run inside the project {st['gpu_name']} allocation (score parity needs the archived GPU type)")
    source = verify_source(cfg)
    inv = inventory(cfg, source)
    write_csv(out / "archive_inventory.csv", inv, roots)
    primary_ok = inv[inv.role == "primary"].recoverable.all()
    require(primary_ok, "a primary checkpoint, head or archived event file is missing; see archive_inventory.csv")
    n_candidates = int(inv[inv.role == "primary"].post_nms_candidates.sum())
    require(n_candidates == st["expected"]["post_nms_candidates_primary"],
            f"primary archives hold {n_candidates:,} post-NMS candidates, expected "
            f"{st['expected']['post_nms_candidates_primary']:,}")
    inputs = load_inputs(cfg, source, device)
    run = inputs.run
    dev = inputs.conditions["clean"].frames
    panels = panel_frames(cfg, dev)
    plan = make_plan(cfg, out.name, panels)
    identity = fingerprint(plan)
    if (out / "plan.json").exists():
        require(fingerprint(read_json(out / "plan.json")) == identity, "saved plan differs: not an identical resume")
    else:
        write_json(out / "plan.json", plan, roots)
        write_text(out / "config_pilot_v3.yaml", config.read_text(), roots)
    write_json(out / "provenance.json", {
        "git": git_state(), "host": socket.gethostname(), "python": platform.python_version(),
        "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
        "slurm": {k: v for k, v in os.environ.items() if k.startswith("SLURM_")},
        "config": str(config.resolve()), "config_sha256": sha256_file(config),
        "source_files": _hash_files([source["folder"] / n for n in ("plan.json", "encoders.json",
                                                                     "physical_inputs.json", "family_weights.npz",
                                                                     "development_challenge.parquet")]),
        "heads": {m: f["head_state"] for m, f in source["fits"].items()}, "plan_sha256": identity,
        "dose": inputs.dose, "count_seed": inputs.count_seed}, roots)
    checks.set("V3-01A-inputs", "PASS" if primary_ok else "FAIL",
               "plan, encoder states, head fits, challenge manifest, family draws, dose and labels match the archive",
               f"primary recoverable: {bool(primary_ok)}; {n_candidates:,} archived candidates",
               "archive_inventory.csv, provenance.json")
    calibration = calibration_audit(inputs)
    write_csv(out / "calibration.csv", calibration, roots)
    checks.set("V3-01A-calibration", "PASS" if calibration.ok.all() else "FAIL",
               "row->qx, col->qy, origin 128, 0.02 /A per px in files and manifests",
               f"{int(calibration.ok.sum())}/{len(calibration)} files", "calibration.csv")
    require(calibration.ok.all(), "reciprocal calibration differs from the archive convention")

    # 3. Canonical reference tables per condition (shared by every model on that view) and the strength audit.
    references, audits = {}, []
    family_index = {f: i for i, f in enumerate(inputs.families)}
    for name, cond in inputs.conditions.items():
        cond.frames = cond.frames.assign(family_index=cond.frames.family_id.map(family_index).astype(int),
                                         dq_row=cond.frames.q_step_inv_A, dq_col=cond.frames.q_step_inv_A,
                                         dose=np.nan if name == "clean" else inputs.dose,
                                         label_sha256=[cond.labels[v] for v in cond.frames.view_id])
        references[name] = reference_frame(cond, run.ctx.inputs.edges, s)
        write_parquet(out / "evidence" / "references" / f"{name}.parquet", references[name], roots)
        refs = references[name]
        totals = refs.groupby("frame_index").I_ref.agg(["sum", "median", "size"])
        f = cond.frames.assign(S=totals["sum"].reindex(range(len(cond.frames))).fillna(0).to_numpy(),
                               median_I=totals["median"].reindex(range(len(cond.frames))).to_numpy())
        for (angle, depth), g in f.groupby(["nominal_alpha_mrad", "depth_A"]):
            audits.append({"condition": name, "nominal_alpha_mrad": angle, "depth_A": depth, "frames": len(g),
                           "median_frame_total_I": float(g.S.median()), "median_peak_I": float(g.median_I.median()),
                           "zero_total_frames": int((g.S == 0).sum())})
    write_csv(out / "strength_audit.csv", pd.DataFrame(audits), roots)
    write_csv(out / "intensity_bins.csv", pd.DataFrame(
        [{"stratification": "absolute_quartile", "definition": "V1 training I_G quartile edges (not calibrated "
          "across thickness)", "edges": json.dumps([float(e) for e in run.ctx.inputs.edges])},
         {"stratification": "relative_strength", "definition": "I_ref / frame maximum, right-open, last closed",
          "edges": json.dumps(list(s.relative_edges))},
         {"stratification": "rank_decile", "definition": "within-frame descending rank (ties: A7 order); "
          "(rank + 0.5)/n, bin 0 strongest", "edges": json.dumps(np.linspace(0, 1, s.rank_bins + 1).tolist())},
         {"stratification": "strongest_group", "definition": f"rank percentile <= {s.strongest_max}", "edges": ""},
         {"stratification": "weakest_group", "definition": f"rank percentile > {s.weakest_min}", "edges": ""},
         {"stratification": "zero strength", "definition": "kept in count strata; weight 0", "edges": ""}]), roots)

    # 4. Panel inputs: measured model input (log window), the evaluation-only dataPots plane and the decode mask.
    from dinoexplora_pilot.labels import read_target_plane
    from dinoexplora_pilot.views import IMAGENET_MEAN, IMAGENET_STD

    panel_inputs = {}
    for name in st["panels"]["conditions"]:
        cond = inputs.conditions[name]
        for fid in panels["frames"]:
            i = cond.frames.index[cond.frames.logical_id == fid][0]
            x = cond.images[i, 0].cpu().numpy() * IMAGENET_STD[0] + IMAGENET_MEAN[0]
            plane, _, _ = read_target_plane(cond.frames.iloc[i].to_dict())
            panel_inputs[f"{name}|{fid}|measured"] = x.astype(np.float32)
            panel_inputs[f"{name}|{fid}|target"] = np.asarray(plane, np.float32)
            panel_inputs[f"{name}|{fid}|mask"] = np.asarray(
                geometric_mask(float(cond.frames.iloc[i].semiangle_effective_mrad)), np.uint8)
    (out / "panels").mkdir(exist_ok=True)
    np.savez_compressed(roots.guard(out / "panels" / "panel_inputs.npz"), **panel_inputs)

    # 5. Replay and scoring. The first model (original, all conditions) is the integrated preflight.
    masks = {float(a): geometric_mask(float(a)) for c in inputs.conditions.values()
             for a in c.frames.semiangle_effective_mrad.unique()}
    parity_rows, matrix, manifest = [], [], []
    crosscheck: dict[str, Any] = {}
    durations: list[float] = []
    context = multiprocessing.get_context("spawn")
    pool = context.Pool(workers) if workers > 1 else None
    try:
        def score_model(model: str) -> None:
            spec = source["encoders"][model]
            folder = source["folder"] / "evaluation" / model
            fit = source["fits"][model]
            pending = []
            for name in st["conditions"]:
                pdir = out / "partitions" / model / name
                if _reusable(pdir, identity):
                    parity_rows.append(read_json(pdir / "receipt.json")["parity"])
                    manifest.extend(read_json(pdir / "receipt.json")["evidence"])
                    matrix.append({"model": model, "condition": name, "status": "reused", "seconds": 0.0})
                else:
                    pending.append(name)
            if not pending:
                return
            encoder = stage05_probe.encoder_for(run, spec["encoder"])
            require(tensor_sha256(encoder) == spec["state"], f"{model}: unexpected evaluated backbone state")
            head = load_head(folder / "head.pt", fit["head_state"], fit["plan"]).to(run.device)
            for name in pending:
                t0 = time.monotonic()
                pdir = out / "partitions" / model / name
                log(f"scoring {model} on {name}")
                cond = inputs.conditions[name]
                grids = stage05_probe.extract(run, encoder, cond.images)
                maps = heatmaps(run, head, grids)
                del grids
                tasks = [(maps[i], masks[float(row.semiangle_effective_mrad)],
                          cond.references[row.view_id][["row", "col"]].to_numpy(np.float64),
                          scoring.Calibration(row.q0_row, row.q0_col, row.q_step_inv_A, row.q_step_inv_A),
                          run.ctx.decode, s) for i, row in enumerate(cond.frames.itertuples(index=False))]
                found = pool.map(scoring.process_frame, tasks, chunksize=8) if pool else \
                    [scoring.process_frame(t) for t in tasks]
                part = scoring.assemble(cond.frames, references[name], found)
                result = scoring.partition_metrics(part, len(inputs.families), inputs.weights, s,
                                                   run.ctx.inputs.edges)
                parity = historical_parity(model, name, part, folder / name, inputs.weights, inputs.families,
                                           result.draws["ap_px2"])
                parity_rows.append(parity)
                if model == "original" and name == "clean":
                    crosscheck.update(head_study_crosscheck(cfg, source, part))
                    write_json(out / "head_study_crosscheck.json", crosscheck, roots)
                evidence = write_evidence(out / "evidence" / model / name, model, name, part, roots,
                                          {"encoder_state": spec["state"], "head_state": fit["head_state"],
                                           "source_job": st["source"]["job"]})
                manifest.extend(evidence)
                _save_partition(pdir, result, parity, evidence, identity, roots,
                                {fid: maps[i] for i, fid in enumerate(cond.frames.logical_id)
                                 if fid in panels["frames"]})
                seconds = time.monotonic() - t0
                durations.append(seconds)
                matrix.append({"model": model, "condition": name, "status": parity["status"], "seconds": seconds,
                               "candidates": len(part.events)})
                log(f"{model}/{name}: parity {parity['status']}, AP {result.point['ap_px2']:.5f}, IR-AP "
                    f"{result.point['irap_px2__frame_balanced__linear']:.5f}, {seconds:.0f} s")
            del encoder, head
            torch.cuda.empty_cache()

        primary = st["primary_models"]
        score_model(primary[0])
        if not crosscheck and (out / "head_study_crosscheck.json").exists():
            crosscheck.update(read_json(out / "head_study_crosscheck.json"))
        failed = [r for r in parity_rows if r["status"] != "PASS"]
        if failed or crosscheck.get("status") != "PASS":
            _parity_outputs(out, roots, checks, parity_rows, crosscheck, primary, len(st["conditions"]))
            raise ValueError("preflight parity failed on the original encoder; see historical_parity.csv")
        log(f"preflight passed: {len(st['conditions'])} partitions, median {np.median(durations or [0]):.0f} s each")
        for model in primary[1:]:
            score_model(model)
        scored = list(primary)
        # Optional rows (the 250-update group, then the archived-snapshot group) only if the measured rate, times the
        # safety factor, still fits inside the scoring budget with 5 minutes kept for the summary (cost rule).
        per = float(np.median(durations)) if durations else 60.0
        notes = []
        for label, group in (("u250", [m for m in st["optional_models"] if m.endswith("_u250")]),
                             ("archived", [m for m in st["optional_models"] if m.startswith("archived_")])):
            elapsed = time.monotonic() - started
            need = len(group) * len(st["conditions"]) * per * float(st["budget"]["optional_safety_factor"])
            if elapsed + need + 300 <= budget_minutes * 60:
                for model in group:
                    score_model(model)
                scored += group
                notes.append(f"{label} scored")
            else:
                notes.append(f"{label} deferred to 1B ({elapsed / 60:.0f} min used, {need / 60:.0f} min needed, "
                             f"budget {budget_minutes:g} min)")
        optional = "; ".join(notes)
        log(f"optional rows: {optional}")
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    write_csv(out / "run_matrix.csv", pd.DataFrame(matrix).assign(optional_rows=optional), roots)
    write_csv(out / "evidence" / "MANIFEST.csv", pd.DataFrame(manifest), roots)
    _parity_outputs(out, roots, checks, parity_rows, crosscheck, st["primary_models"], len(st["conditions"]))
    _integrity(out, roots, checks, references, st)

    # 6. Summary, contrasts and report.
    summary = summarize(cfg, out, roots, scored, inputs.families)
    _consistency(summary["scores"], checks)
    ct = summary["contrasts"]
    primary_rows = ct[(ct["update"] == 500) & (ct.condition == COMPOSITE)] if not ct.empty else ct
    planned = {c[0] for c in CONTRASTS}
    ok = not ct.empty and planned <= set(primary_rows.comparison) and \
        primary_rows[primary_rows.metric == "ap_px2"].defined_draws.eq(st["expected"]["draws"]).all()
    checks.set("V3-01A-contrasts", "PASS" if ok else "FAIL",
               "three planned paired contrasts on the composite with 2,000 defined AP draws",
               f"{sorted(set(primary_rows.comparison)) if not ct.empty else []}", "contrasts.csv")
    minutes = (time.monotonic() - started) / 60
    write_json(out / "resources.json", {
        "scoring_minutes": minutes, "budget_minutes": budget_minutes, "workers": workers,
        "peak_gpu_memory_GB": torch.cuda.max_memory_allocated() / 1e9,
        "peak_host_memory_GB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
        "evidence_GB": sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e9,
        "partition_seconds_median": float(np.median(durations)) if durations else None}, roots)
    log(f"Stage 1A scoring finished in {minutes:.1f} min")
    return summary


def _reusable(folder: Path, identity: str) -> bool:
    receipt = folder / "receipt.json"
    if not receipt.exists():
        return False
    r = read_json(receipt)
    if r.get("plan_sha256") != identity:
        raise ValueError(f"{folder}: partition belongs to another plan; refusing to mix protocols")
    return all(sha256_file(folder / n) == h for n, h in r["files"].items()) and \
        all(sha256_file(Path(e["path"])) == e["sha256"] for e in r["evidence"])


def _save_partition(folder: Path, result: scoring.PartitionResult, parity: Mapping[str, Any],
                    evidence: Sequence[Mapping[str, Any]], identity: str, roots: V3Roots,
                    panel_maps: Mapping[str, np.ndarray]) -> None:
    folder = roots.guard(folder)
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "metrics.json", result.point, roots)
    np.savez(roots.guard(folder / "draws.npz"), **result.draws)
    np.savez_compressed(roots.guard(folder / "panel_heatmaps.npz"),
                        **{k.replace("/", "|"): v for k, v in panel_maps.items()})
    write_csv(folder / "families.csv", result.families, roots)
    write_csv(folder / "strata.csv", result.strata, roots)
    write_csv(folder / "curve.csv", result.curve, roots)
    write_csv(folder / "localization.csv", pd.concat([result.localization.assign(kind="matched_error"),
                                                      result.sweep.assign(kind="sweep")], ignore_index=True), roots)
    files = {n: sha256_file(folder / n) for n in ("metrics.json", "draws.npz", "families.csv", "strata.csv",
                                                  "curve.csv", "localization.csv", "panel_heatmaps.npz")}
    # The receipt is written last: its presence marks a complete, reusable partition.
    write_json(folder / "receipt.json", {"plan_sha256": identity, "files": files, "parity": dict(parity),
                                         "evidence": list(evidence)}, roots)


def _parity_outputs(out: Path, roots: V3Roots, checks: Checks, rows: Sequence[Mapping[str, Any]],
                    crosscheck: Mapping[str, Any], primary_models: Sequence[str], n_conditions: int) -> None:
    table = pd.DataFrame(rows)
    write_csv(out / "historical_parity.csv", table, roots)
    passed = int((table.status == "PASS").sum()) if len(table) else 0
    expected = len(primary_models) * n_conditions
    primary = table[table.model.isin(primary_models)] if len(table) else table
    ok = len(primary) == expected and (primary.status == "PASS").all()
    checks.set("V3-01A-parity", "PASS" if ok and passed == len(table) else "FAIL",
               f"{expected} primary partitions: frame order and counts, float32 scores, ranked flags, AP and draws",
               f"{passed}/{len(table)} partitions pass", "historical_parity.csv")
    if crosscheck:
        checks.set("V3-01A-crosscheck", crosscheck["status"],
                   "head digest, frames, candidate coordinates, ranked ordinals, matches, references equal",
                   ", ".join(f"{k}={v}" for k, v in crosscheck.items() if isinstance(v, bool)),
                   "head_study_crosscheck.json")


def _integrity(out: Path, roots: V3Roots, checks: Checks, references: Mapping[str, pd.DataFrame],
               st: Mapping[str, Any]) -> None:
    """Unique keys, referential integrity and no duplicate TP, read back from the written Parquet."""
    import pyarrow.parquet as pq

    problems = []
    manifest = pd.read_csv(out / "evidence" / "MANIFEST.csv")
    for (model, condition), g in manifest.groupby(["model", "condition"]):
        refs = references[condition]
        n_ref = refs.groupby("logical_id", sort=False).size()
        cands = pq.read_table(g[g.table == "candidates"].path.iloc[0]).to_pandas()
        if cands.duplicated(["logical_id", "rank"]).any():
            problems.append(f"{model}/{condition}: duplicate candidate keys")
        hit = cands[cands.ref_px2 >= 0]
        if hit.duplicated(["logical_id", "ref_px2"]).any():
            problems.append(f"{model}/{condition}: a reference matched twice (ranked)")
        if (hit.ref_px2.to_numpy() >= n_ref.reindex(hit.logical_id.astype(str)).to_numpy()).any():
            problems.append(f"{model}/{condition}: ranked ordinal outside the frame's references")
        m = pq.read_table(g[g.table == "matches"].path.iloc[0]).to_pandas()
        for protocol, mp in m.groupby("protocol", observed=True):
            if mp.duplicated(["logical_id", "ordinal"]).any() or mp.duplicated(["logical_id", "rank"]).any():
                problems.append(f"{model}/{condition}/{protocol}: duplicate match endpoints")
    expected = len(st["primary_models"]) * len(st["conditions"])
    n = manifest.groupby(["model", "condition"]).ngroups
    checks.set("V3-01A-integrity", "PASS" if not problems and n >= expected else "FAIL",
               "unique candidate/match keys, ordinals inside each frame, no reference matched twice",
               "; ".join(problems[:5]) or f"{n} partitions clean", "evidence/MANIFEST.csv")


def _consistency(scores: pd.DataFrame, checks: Checks) -> None:
    """Raw-pooled equal-weight IR-AP must equal V2 AP, and raw equal R_I must equal count recall, on real data."""
    rows = scores[scores.condition != COMPOSITE]
    ap = (rows["irap_px2__raw_pooled__equal"] - rows["ap_px2"]).abs().max()
    rec = (rows["wrecall_op_px2__raw_pooled__equal"] - rows["recall_op_px2"]).abs().max()
    ok = bool(ap <= 1e-9 and rec <= 1e-9)
    checks.set("V3-01A-consistency", "PASS" if ok else "FAIL",
               "raw equal-weight IR-AP = V2 AP and raw equal R_I = count recall (|diff| <= 1e-9)",
               f"max |IR-AP - AP| {ap:.2e}, max |R_I - recall| {rec:.2e}", "scores.csv")

