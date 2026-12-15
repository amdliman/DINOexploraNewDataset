"""Frozen inputs, trajectories and eligibility of archived V1 global runs for Stage 5."""

import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dinoexplora_pilot import pilot
from dinoexplora_pilot.audit import sha256_file
from dinoexplora_pilot.v2.common import fingerprint, table_sha256
from dinoexplora_pilot.v2.patch import HEAD_INIT_SCHEME, MASK_SCHEME, patch_settings
from dinoexplora_pilot.views import load_training_manifest


def read(path):
    return json.loads(Path(path).read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verified(folder, name):
    """Bind a specific input to its immutable job inventory before use."""
    folder = Path(folder)
    sums = {
        n.removeprefix("./"): h
        for h, n in (line.split(maxsplit=1) for line in (folder / "SHA256SUMS").read_text().splitlines())
    }
    require(sha256_file(folder / name) == sums[name], f"{folder / name}: verified file changed")
    return folder / name


def sources():
    base = Path(pilot.__file__).parent
    files = [
        "backbone.py",
        "lora.py",
        "ssl.py",
        "views.py",
        "counting.py",
        "pilot.py",
        "stage05.py",
        "probe.py",
        "probe_budget.py",
        "stage06.py",
        "detection.py",
        "v2/patch.py",
        "v2/readouts.py",
        "v2/features.py",
        "v2/stage02.py",
        "v2/controls.py",
        "v2/metrics.py",
        "v2/cohort.py",
    ]
    files += [
        str(p.relative_to(base))
        for p in sorted((base / "v2").glob("stage05*.py"))
        if p.stem not in {"stage05_live", "stage05_verify", "stage05_snapshot"}
    ]
    return {name: sha256_file(base / name) for name in files}


def design(cfg, v1, families=21, updates=500, objective="both", experiment="core"):
    project = Path(cfg["paths"]["project"])
    bulk = project / cfg["compare"]["bulk_verified"]
    trainer = project / cfg["compare"]["trainer_verified"]
    matrix_path = verified(bulk, "bulk/run_matrix.csv")
    manifest = verified(bulk, "data/manifest.parquet")
    s4 = read(verified(trainer, "stage.json"))
    require(all(c["status"] == "PASS" for c in s4["checks"]), "Stage 4 objective unverified")
    code = sources()
    require(
        all(code.get(k, v) == v for k, v in s4["checks"][0]["inputs"]["sources"].items()),
        "training implementation differs from verified Stage 4",
    )
    require(
        asdict(patch_settings(cfg["ssl_v2"]["patch"])) == s4["settings"]["patch"], "patch settings differ from Stage 4"
    )
    matrix = pd.read_csv(matrix_path, keep_default_na=False)
    selected = matrix.query("families == @families and updates == @updates and experiment == @experiment")
    if objective != "both":
        selected = selected[selected.objective == objective]
    require(len(matrix) == 34 and matrix.run.is_unique and len(selected), "empty or invalid Stage 5 matrix cell")
    selected = selected.sort_values(["seed", "objective", "views"]).reset_index(drop=True)
    roles_file = Path(cfg["v2"]["roots"]["data"]) / "splits/v2-cohort-v2_roles.csv"
    registry = roles_file.parents[1] / "registry/families_v2-cohort-v2.csv"
    frozen = verified(cfg["data_plan"]["bulk"]["plan_verified"], "frozen_registry.sha256")
    for digest, filename in [line.split(maxsplit=1) for line in frozen.read_text().splitlines()]:
        require(sha256_file(filename) == digest, f"frozen family file changed: {filename}")
    require(
        (cfg["cohort"]["version"], cfg["cohort_v2"]["version"]) == ("v2-cohort-v1", "v2-cohort-v2"),
        "cohort version mismatch",
    )
    original = load_training_manifest(v1)
    registry_rows = pd.read_csv(registry).query("role == 'v1_train'")
    family_of = dict(zip(registry_rows.representative, registry_rows.family_id, strict=True))
    original["family_id"] = original.uuid.map(family_of)
    require(original.family_id.notna().all() and original.family_id.nunique() == 21, "archived parent family IDs")
    data = original
    if families == 63 or experiment == "orientation":
        scope = "training_expansion" if families == 63 else "orientation_extra"
        extra = pd.read_parquet(manifest, filters=[("scope", "=", scope), ("split", "=", "train")])
        data = pd.concat([original, extra], ignore_index=True)
    roles = pd.read_csv(roles_file).set_index("family_id").role
    require(set(roles.loc[data.family_id]).issubset({"v1_train", "train_expansion"}), "SSL cohort overlaps holdout")
    require(
        data.uuid.nunique() == selected.pools.iloc[0]
        and data.family_id.nunique() == families
        and data.logical_id.nunique() == selected.exposures.iloc[0],
        "cohort differs from funded cell",
    )
    protocol_path = verified(cfg["data_plan"]["stage2_verified"], "readout_protocol.json")
    record = read(protocol_path)
    require(
        fingerprint(record["protocol"]) == record["readout_sha256"] == cfg["data_plan"]["readout"]["readout_sha256"],
        "frozen readout mismatch",
    )
    require(cfg["probe"]["bootstrap"]["draws"] >= 2000, "at least 2000 paired family draws required")
    identity = {
        "version": "stage5-1",
        "cell": selected.run.tolist(),
        "families": families,
        "horizon": updates,
        "experiment": experiment,
        "readout_sha256": record["readout_sha256"],
        "selection_split": "development_7",
        "selection": "highest clean pooled AP, higher F1@0.5, earlier update",
        "selection_candidates": [250, 500] if updates == 500 else [1000, 2000],
        "training_manifest_sha256": table_sha256(data[["logical_id", "view_id", "file_sha256", "family_id"]]),
        "v1_manifest_sha256": v1["views"]["clean_manifest_sha256"],
        "bulk_manifest_sha256": sha256_file(manifest),
        "matrix_sha256": sha256_file(matrix_path),
        "split_sha256": sha256_file(roles_file),
        "cohort": "v2-cohort-v2",
        "orientations": "v2-orient-v1",
        "derangement_version": cfg["cohort"]["version"],
        "loader": cfg["planning"]["loader"],
        "bootstrap": cfg["probe"]["bootstrap"],
        "gain_ap": cfg["planning"]["smallest_useful_gain_ap"],
        "patch": s4["settings"]["patch"],
        "model": v1["model"],
        "backbone": pilot.config_identity(v1)["backbone"],
        "probe_inputs": record["protocol"]["inputs"],
        "v1_config_sha256": cfg["v1"]["config_sha256"],
        "sources": code,
    }
    expanded = experiment == "core" and families == 63
    if expanded:
        expansion = set(roles.index[roles == "train_expansion"])
        require(
            len(expansion) == 42
            and set(extra.family_id) == expansion
            and extra.pool_kind.eq("parent").all()
            and extra.uuid.eq(extra.parent_uuid).all()
            and data.groupby("family_id").logical_id.nunique().eq(75).all(),
            "expected 21 original and 42 verified expansion parents with 75 SSL exposures each",
        )
        identity["main_fixed_update"] = updates
        identity["ssl_families"] = sorted(data.family_id.unique())
        identity["objective"] = objective
    if experiment == "core" and (expanded or updates == 2000) and not cfg["compare"].get("cpu_smoke"):
        original_hash = table_sha256(original[["logical_id", "view_id", "file_sha256", "family_id"]])
        if expanded and updates == 2000:
            identity["short_schedule"] = bind_reference(
                project,
                cfg["compare"]["expanded_short_schedule"],
                identity,
                63,
                500,
                identity["training_manifest_sha256"],
            )
            identity["cohort_reference"] = bind_reference(
                project, cfg["compare"]["original_long_schedule"], identity, 21, 2000, original_hash
            )
        else:
            identity["short_schedule"] = bind_reference(
                project, cfg["compare"]["short_schedule"], identity, 21, 500, original_hash
            )
    return matrix, selected, data, identity, protocol_path


def bind_reference(project, ref, plan, families, horizon, manifest_hash):
    """Pin the sealed comparison before loading any matched detector fits."""
    folder = project / ref["snapshot"]
    require(sha256_file(folder / "SHA256SUMS") == ref["inventory_sha256"], "sealed reference inventory changed")
    snapshot = read(verified(folder, "snapshot.json"))
    previous = read(verified(folder, "plan.json"))
    stage = read(verified(folder, "stage.json"))
    plan_hash = fingerprint(previous)
    require(
        snapshot["job"] == stage["job"] == ref["job"]
        and snapshot["worker_exit"] == 0
        and snapshot["verification"] == "PASS"
        and stage["checks"]["V2-05A"] == "PASS"
        and snapshot["plan_sha256"] == stage["plan_sha256"] == plan_hash
        and (previous["experiment"], previous["families"], previous["horizon"]) == ("core", families, horizon)
        and previous["training_manifest_sha256"] == manifest_hash
        and not stage["smoke"],
        f"wrong sealed reference for {families} families and {horizon} updates",
    )
    for key in (
        "v1_manifest_sha256",
        "bulk_manifest_sha256",
        "readout_sha256",
        "probe_inputs",
        "bootstrap",
        "matrix_sha256",
        "split_sha256",
        "backbone",
        "patch",
        "model",
        "v1_config_sha256",
        "loader",
        "selection_split",
        "selection",
    ):
        require(previous[key] == plan[key], f"sealed reference differs in {key}")
    if horizon == plan["horizon"]:
        require(previous["selection_candidates"] == plan["selection_candidates"], "unequal checkpoint candidates")
    return dict(ref, snapshot=str(folder), plan_sha256=plan_hash)


def training_identity(row, sampler, plan, v1, schedules, precision):
    patch = row.objective == "global_patch"
    return {
        "run": row.run,
        "seed": int(row.seed),
        "objective": row.objective,
        "views": row.views,
        "initial_weights": v1["backbone"]["weights_sha256"],
        "adapter": v1["model"]["adapter"],
        "global_init": "V1 build_ssl_model(cfg, ssl_seed)",
        "model": v1["model"],
        "precision": precision,
        "scaler": None,
        "patch_weight": int(patch),
        "patch": plan["patch"] if patch else None,
        "mask_scheme": MASK_SCHEME if patch else None,
        "patch_init": HEAD_INIT_SCHEME if patch else None,
        "sampler": sampler.fingerprint(),
        "manifest_sha256": plan["training_manifest_sha256"],
        "horizon": int(row.updates),
        "milestones": list(map(int, row.milestones.split(","))),
        "schedules_sha256": fingerprint({k: v.tolist() for k, v in schedules.items()}),
        "protocol_sha256": plan["readout_sha256"],
        "comparison_sha256": fingerprint(plan),
    }


def v1_reuse(cfg, v1, manifest, row, identity):
    """Either validate both snapshots and the entire training plan, or train both milestones anew."""
    if (row.experiment, row.families, row.updates, row.objective) != ("core", 21, 500, "global"):
        return {}, "fresh Stage 5 trajectory"
    try:
        v1dir = Path(cfg["v1"]["run"])
        saved = read(v1dir / "run_plan.json")
        settings = pilot.settings(v1)
        plan = pilot.run_plan(v1, settings, manifest)
        require(
            fingerprint(plan) == saved["plan_sha256"] == cfg["v1"]["pins"]["plan_sha256"] == fingerprint(saved["plan"]),
            "V1 training plan mismatch",
        )
        sp = identity["sampler"]
        key = f"{sp['arm']}/seed{row.seed}"
        require(
            identity["run"] == row.run
            and identity["seed"] == row.seed == sp["seed"]
            and identity["views"] == row.views
            and identity["objective"] == "global"
            and identity["patch"] is None
            and identity["mask_scheme"] is None
            and identity["horizon"] == plan["horizon"]["total_updates"] == 500
            and sp["batch_size"] == 32
            and identity["manifest_sha256"]
            == table_sha256(manifest[["logical_id", "view_id", "file_sha256", "family_id"]]),
            "V1 trajectory mismatch",
        )
        require(
            plan["samplers"][key] == sp
            and plan["ssl"]["schedules_sha256"] == identity["schedules_sha256"]
            and plan["ssl"]["precision"] == identity["precision"]
            and plan["ssl"]["model"] == identity["model"]
            and identity["patch_weight"] == 0
            and identity["initial_weights"] == v1["backbone"]["weights_sha256"]
            and [m["update"] for m in plan["horizon"]["milestones"]] == identity["milestones"],
            "V1 SSL identity",
        )
        pins = pd.read_csv(verified(cfg["probe"]["stage0_verified"], "snapshots.csv"))
        pins = pins[(pins.kind == "snapshot") & (pins.arm == sp["arm"]) & (pins.seed == row.seed)]
        require(sorted(pins["update"]) == identity["milestones"], "missing milestone pin")
        snaps = {}
        for pin in pins.itertuples():
            path = Path(pin.path)
            require(sha256_file(path) == pin.file_sha256, f"snapshot bytes changed: {path}")
            blob = torch.load(path, weights_only=True, map_location="cpu")
            meta = blob["meta"]
            require(
                (meta["plan_sha256"], meta["arm"], meta["seed"], meta["update"], blob["state_sha256"])
                == (saved["plan_sha256"], sp["arm"], row.seed, pin.update, pin.state_sha256),
                f"snapshot training identity: {path}",
            )
            snaps[pin.update] = {"path": str(path), "file_sha256": pin.file_sha256, "state_sha256": pin.state_sha256}
        return snaps, f"V1 {saved['plan_sha256']} and both verified milestone files"
    except (ValueError, KeyError, OSError, RuntimeError) as error:
        return {}, f"V1 ineligible: {error}"


def archived_steps(cfg, row, sampler, schedules):
    path = verified(cfg["v1"]["verified"]["stage_07"], "ssl_log.csv")
    rows = pd.read_csv(path, float_precision="round_trip").query("arm == @sampler.arm and seed == @row.seed").copy()
    require(rows.step.tolist() == list(range(row.updates)), "archived optimizer clock")
    for key, values in schedules.items():
        require(np.array_equal(rows[key], values), f"archived {key} schedule")
    require(rows.loss.map(np.isfinite).all() and rows.non_finite.isna().all(), "archived non-finite SSL update")
    return rows
