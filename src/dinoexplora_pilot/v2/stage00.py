"""V2 Stage 0 (``audit``, CPU): reconstruct V1 from identified files and reserve new materials.

Writes ``reports/v2/stage_00/``: ``checks.csv`` and ``stage.json`` (V2-00A, V2-00B), ``v1_evidence.csv``,
``patch_offsets.csv``, ``cohort_plan.json`` and supporting tables (``snapshots.csv``, ``threshold_curves.csv``,
``budget_curves.csv``, ``offset_shares.csv``, ``strata.csv``, ``stage_budgets.csv``). The family registry and the
role split are written once under the V2 dataset root; a rerun must reproduce them byte for byte.

.. code-block:: python

    result = run_audit("configs/pilot_v2.yaml")
"""

import hashlib
import json
import re
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dinoexplora_pilot.audit import sha256_file
from dinoexplora_pilot.reporting import CheckRow
from dinoexplora_pilot.v2 import cohort, evidence
from dinoexplora_pilot.v2.common import (
    V2Roots,
    clean,
    load_v2_config,
    now_utc,
    v2_roots,
    write_csv,
    write_json,
    write_stage,
    write_text,
)

TITLE = "Reproduce the V1 failure and reserve new materials"
AUDIT_COMMAND = ("/pscratch/sd/i/iman/0_conda/DINOexploraNewDataset/bin/python -m dinoexplora_pilot.v2 audit "
                 "--config configs/pilot_v2.yaml")


def write_once(path: Path, table: pd.DataFrame, roots: V2Roots) -> str:
    """Write a frozen table once. A rerun may only reproduce the same bytes.

    Raises
    ------
    FileExistsError
        If the file exists with different content.

    .. code-block:: python

        write_once(roots.data / "splits" / "v2-cohort-v1_roles.csv", roles, roots)
    """
    text = table.to_csv(index=False, lineterminator="\n")
    target = roots.guard(path)
    if target.exists():
        if target.read_text() != text:
            raise FileExistsError(f"{target} is frozen and differs from this run's registry; nothing overwritten")
        return hashlib.sha256(text.encode()).hexdigest()
    return write_text(target, text, roots)


def _joined(values: Any) -> str:
    return ";".join(map(str, values)) if isinstance(values, list | tuple | np.ndarray) else ""


def registry_checks(cfg: Mapping[str, Any], registry: cohort.Registry, roles: pd.DataFrame,
                    intersections: pd.DataFrame) -> list[dict[str, Any]]:
    """Consistency of the V2 registry with V1 and of the frozen roles with the design.

    .. code-block:: python

        checks = registry_checks(cfg, registry, roles, intersections)
    """
    v1 = cohort.v1_config(cfg)
    spec, ent = registry.specimens, registry.entities
    family = ent.set_index("entity")["family_id"]
    counts = roles["role"].value_counts()
    want = {k: int(v) * len(cfg["cohort"]["systems"]) for k, v in cfg["cohort"]["per_system"].items()}
    out = []

    def check(name: str, expected: Any, observed: Any) -> None:
        out.append({"check": name, "expected": expected, "observed": observed, "passed": expected == observed})

    check("V1 family ID of every specimen unchanged by the V2 keys", len(spec),
          int((spec["family_id"] == spec["v1_family_id"]).sum()))
    check("V1 roles: train / validation / retired test families", [21, 7, 14],
          [int(counts.get(r, 0)) for r in ("v1_train", "v1_validation", "v1_test_retired")])
    check("no family mixes V1 splits", 0, int((~roles["v1_split"].isin(["", "train", "validation", "test"])).sum()))
    clean_path = Path(v1["paths"]["pilot"]) / "clean" / "manifest.parquet"
    check("V1 clean manifest identity (pinned)", v1["views"]["clean_manifest_sha256"], sha256_file(clean_path))
    manifest = pd.read_parquet(clean_path, columns=["uuid", "family_id"]).drop_duplicates()
    check("V1 clean manifest family IDs = registry", len(manifest),
          int((manifest["uuid"].map(family) == manifest["family_id"]).sum()))
    frames = pd.read_csv(Path(v1["stage1"]["frozen"]) / "frames.csv", usecols=["uuid", "family_id"]).drop_duplicates()
    check("V1 frozen frames.csv family IDs = registry", len(frames),
          int((frames["uuid"].map(family) == frames["family_id"]).sum()))
    check("every orientation inherits a specimen family", int((ent["kind"] == "orientation").sum()),
          int(ent.loc[ent["kind"] == "orientation", "family_id"].notna().sum()))
    check("key values shared between role groups", 0, int(intersections["shared"].sum()))
    fresh = roles[roles["role"].isin(["fresh_test", "fresh_validation"])]
    check("fresh holdouts with prior use, a V1 role or no eligible member", 0,
          int(((fresh["dev_usage"] != "") | (fresh["v1_role"] != "") | ~fresh["eligible"]).sum()))
    check("role counts: fresh_test / fresh_validation / train_expansion",
          [want["fresh_test"], want["fresh_validation"], want["train_expansion"]],
          [int(counts.get(r, 0)) for r in ("fresh_test", "fresh_validation", "train_expansion")])
    check("training families (V1 train + expansion)", max(cfg["planning"]["training_families"]),
          int(counts.get("v1_train", 0) + counts.get("train_expansion", 0)))
    return out


def measured_rates(cfg: Mapping[str, Any], logs: pd.DataFrame, evals: Mapping[tuple[str, str], Any]
                   ) -> dict[str, Any]:
    """Measured V1 costs that price the V2 stages, each with its source.

    .. code-block:: python

        measured = measured_rates(cfg, logs, evals)
    """
    v1 = cfg["v1"]
    stacks = pd.read_csv(Path(v1["verified"]["stage_03_pilot"]) / "pilot_stacks.csv")
    probes = json.loads((Path(v1["stage_reports"]) / "stage_03.json").read_text())["prepare_probes"]
    budget = pd.read_csv(Path(v1["verified"]["stage_06"]) / "budget_measurements.csv").set_index("assumption")
    basis = budget.loc["feature_seconds_per_frame", "basis"]
    input_s = float(re.search(r"preprocessing separately: ([0-9.]+) s/frame", basis).group(1))
    run = Path(v1["run"]) / "arms" / "physical_fixed" / "seed0"
    export = evals[(evidence.REFERENCE, "step0")]
    export_bytes = sum(p.stat().st_size for p in export.directory.glob("*.parquet"))
    new_labels = probes["cache_after"]["frames"] - probes["cache_before"]["frames"]
    return {
        "generation": cohort.generation_rates(stacks),
        "label_s": probes["wall_s"] / new_labels,
        "ssl_step_s": float(logs["step_seconds_median"].median()),
        "feature_s": float(budget.loc["feature_seconds_per_frame", "measured"]),
        "input_s": input_s,
        "head_update_s": float(budget.loc["head_seconds_per_update", "measured"]),
        "scoring_s": float(budget.loc["scoring_seconds_per_frame", "measured"]),
        "checkpoint_bytes": (run / "checkpoints" / "update000500.pt").stat().st_size,
        "snapshot_bytes": (run / "snapshots" / "epoch005.pt").stat().st_size,
        "export_bytes_per_frame": export_bytes / len(export.frames),
        "sources": {"generation": str(Path(v1["verified"]["stage_03_pilot"]) / "pilot_stacks.csv"),
                    "labels": f"{Path(v1['stage_reports']) / 'stage_03.json'}: prepare_probes wall_s over "
                              f"{new_labels} new A7 records",
                    "ssl": "V1 arm logs ssl_cycle{1,2}.csv (median step seconds)",
                    "features, head, scoring": str(Path(v1["verified"]["stage_06"]) / "budget_measurements.csv"),
                    "checkpoint, snapshot": str(run), "exports": str(export.directory)},
    }


CACHED = [
    {"work": "Stage 1 controls (template, oracle, wrong-frame, mean map)",
     "uses": "V1 clean train/validation stacks, vacuum probes, A7 label cache (2,906 frames), Stage 6 and pilot-v1 "
             "validation exports"},
    {"work": "Stage 2 probe of existing encoders",
     "uses": "pretrained weights, the 8 V1 EMA snapshots and 4 latest checkpoints (snapshots.csv), Stage 6 probe-budget "
             "heads (5/20/50/100 epochs) for the GPU AP re-score"},
    {"work": "Stage 3 data plan", "uses": "this registry and role split; 21 V1 training quartets (archive) and the 7 "
                                          "V1 validation stacks need no regeneration"},
    {"work": "Stage 5 global-only cells at 21 families / 500 updates",
     "uses": "V1 pilot-v1 runs, only if the complete training identity (data, views, schedule, code) matches"},
    {"work": "Stage 7 review", "uses": "V1 group counts and contrasts as the historical reference only"},
]


def run_audit(config: Path | str) -> dict[str, Any]:
    """The ``audit`` action: write every Stage 0 output and return the paths, counts and check statuses.

    .. code-block:: python

        run_audit("configs/pilot_v2.yaml")["checks"]   # {'V2-00A': 'PASS', 'V2-00B': 'PASS'}
    """
    start = time.time()
    cfg = load_v2_config(config)
    roots = v2_roots(cfg)
    stage, c = roots.stage_dir(0), cfg["cohort"]
    ledger = evidence.Ledger()

    # Items 1-3: V1 reconstruction from identified files.
    files = evidence.inventory(cfg, ledger)
    plan, _protocol, lock = evidence.fingerprints(cfg, ledger)
    snapshots = evidence.run_identities(cfg, lock, ledger)
    logs = evidence.ssl_logs(cfg, plan, ledger)
    evals = {key: evidence.load_evaluation(path, key[0], key[1], "validation")
             for key, path in evidence.validation_directories(cfg).items()}
    table = evidence.validation(cfg, evals, ledger)
    winners = evidence.rankings(cfg, table, lock, ledger)
    evidence.validation_choices(cfg, table, ledger)
    thresholds = evidence.threshold_curves(cfg, evals, lock, ledger)
    stage6 = evidence.stage6_evaluations(cfg)
    budget = evidence.budget_curves(cfg, stage6, ledger)
    contrasts = evidence.test_published(cfg, lock, ledger)
    qa = evidence.qa_tables(cfg, ledger)
    offsets, top, shares = evidence.patch_offsets(cfg, stage6["train"], evals, ledger)
    proof = ledger.table()

    # Items 4-5: registry, frozen roles, precision and budgets.
    registry = cohort.build_registry(cfg)
    families, strata = cohort.assign_roles(cfg, cohort.family_table(cfg, registry))
    intersections = cohort.role_intersections(registry, families)
    digests = cohort.split_digests(registry, families)
    checks = registry_checks(cfg, registry, families, intersections)
    counts = families["role"].value_counts().to_dict()
    design = {r: int(counts.get(r, 0)) for r in cohort.NEW_ROLES}
    precision = cohort.precision_plan(cfg, evals, design)
    measured = measured_rates(cfg, logs, evals)
    budgets = cohort.stage_budgets(cfg, measured, design)
    totals = budgets[budgets["unit"].isin(["GPU-h", "CPU-h", "GB"])].pivot_table(
        index="stage", columns="unit", values="quantity", aggfunc="sum", fill_value=0.0)

    version = c["version"]
    registry_dir, splits_dir = roots.data / "registry", roots.data / "splits"
    entity_table = registry.entities.assign(parent_uuid=registry.entities["parent_uuid"].map(_joined),
                                            aliases=registry.entities["aliases"].map(_joined)
                                            ).sort_values("entity")
    frozen = {
        "families": (registry_dir / f"families_{version}.csv", families.sort_values("family_id")),
        "entities": (registry_dir / f"entities_{version}.csv", entity_table),
        "roles": (splits_dir / f"{version}_roles.csv", families[["family_id", "role"]].sort_values("family_id")),
    }
    frozen_sha = {name: {"path": str(path), "sha256": write_once(path, t, roots)} for name, (path, t) in frozen.items()}

    outputs = {
        "v1_evidence": (stage / "v1_evidence.csv", proof),
        "patch_offsets": (stage / "patch_offsets.csv", offsets),
        "offset_shares": (stage / "offset_shares.csv", shares),
        "snapshots": (stage / "snapshots.csv", snapshots),
        "threshold_curves": (stage / "threshold_curves.csv", thresholds),
        "budget_curves": (stage / "budget_curves.csv", budget),
        "validation_metrics": (stage / "validation_metrics.csv", table),
        "test_contrasts": (stage / "test_contrasts.csv", contrasts),
        "strata": (stage / "strata.csv", strata),
        "stage_budgets": (stage / "stage_budgets.csv", budgets),
        "inventory": (stage / "inventory.csv", files),
    }
    written = {name: {"path": str(path), "sha256": write_csv(path, t, roots)} for name, (path, t) in outputs.items()}

    usage = (registry.usage.groupby("root")["family_id"].nunique().rename("families").reset_index()
             .to_dict(orient="records"))
    fresh = families[families["role"].isin(["fresh_test", "fresh_validation"])]
    plan_doc = {
        "written_utc": now_utc(),
        "cohort": {
            "version": version, "seed": c["seed"], "family_keys": c["family_keys"],
            "rule": ("union of catalog entities (1,000 unrotated specimens and their catalogued zone/free "
                     "orientations) sharing any key; every depth, field, optics, position and replica inherits its "
                     "specimen's family; family ID = V1 rule over the sorted specimen members"),
            "inputs": registry.inputs,
            "entities": registry.entities["kind"].value_counts().to_dict(),
            "families": len(families), "group_counts": counts,
            "per_system_target": c["per_system"], "strata": strata.to_dict(orient="records"),
            "design": {"status": "full" if all(strata[f"{r}_missing"].eq(0).all() for r in cohort.NEW_ROLES)
                       else "reduced", "training_families": [21, 21 + design["train_expansion"]], **design},
            "digests": digests, "frozen_files": frozen_sha,
            "role_intersections": {"rows": len(intersections), "shared": int(intersections["shared"].sum())},
            "checks": checks,
        },
        "usage_audit": {
            "roots": c["usage_roots"], "depth": c["usage_depth"], "families_by_root": usage,
            "rule": ("prior use = a uuid- or sim-ID-named folder or file in a generated data root, or a development/QA "
                     "list entry; such families may join training (not a V1 test family) but never a fresh holdout"),
            "provenance_17_dinoexplora": {
                "manifest": cfg["v1"]["prior_manifest"],
                "fresh_holdout_families_by_17_split": fresh["prior_17_split"].replace("", "none").value_counts()
                .to_dict(),
                "treatment": ("recorded, not excluded: every catalog specimen appears in the 17_DINOexplora manifest "
                              "and no 17_DINOexplora encoder or detector is carried into V2"),
                # How many fresh holdouts the stricter rule (no 17_DINOexplora training member) would leave per system.
                "fresh_eligible_without_17_train_by_system": families[
                    families["fresh_eligible"] & ~families["prior_17_split"].str.contains("train")]
                .groupby("stratum").size().to_dict(),
            },
        },
        "precision": precision,
        "scale": cohort.scale_table(cfg).to_dict(orient="records"),
        "measured_rates": measured,
        "stage_budgets": budgets.to_dict(orient="records"),
        "stage_totals": totals.reset_index().to_dict(orient="records"),
        "cached_data": CACHED,
        "endpoints": cohort.endpoints(cfg),
        "offsets": {"top16": [int(v) for v in top], "patch": cfg["audit"]["patch"],
                    "rank": "descending Stage 6 pretrained training-prediction count, then ascending offset ID"},
    }
    written["cohort_plan"] = {"path": str(stage / "cohort_plan.json"),
                              "sha256": write_json(stage / "cohort_plan.json", plan_doc, roots)}

    # Acceptance rows.
    status = proof["status"].value_counts().to_dict()
    groups = offsets.groupby(["split", "model", "source", "nominal_alpha_mrad", "family_id"])["offset_id"].nunique()
    a_ok = status.get("FAIL", 0) == 0 and bool((groups == 256).all())
    b_ok = all(ch["passed"] for ch in checks) and plan_doc["cohort"]["design"]["status"] == "full"
    identities = {"config": str(config), "config_sha256": sha256_file(config), **cfg["v1"]["pins"],
                  "v1_config_sha256": cfg["v1"]["config_sha256"]}
    rows = [
        CheckRow("V2-00A", "PASS" if a_ok else "FAIL",
                 "every reported V1 number reproduced from the saved file that holds it (or RECORDED where no file "
                 "allows it), 0 FAIL; top-16 offsets frozen from Stage 6 training predictions with first four "
                 f"{cfg['audit']['anchors']['first_offsets']}; all 256 offsets counted per split/model/angle/family",
                 f"{len(proof)} claims: {status.get('PASS', 0)} PASS, {status.get('RECORDED', 0)} RECORDED, "
                 f"{status.get('FAIL', 0)} FAIL; top16 {[int(v) for v in top]}; {len(groups)} offset groups, "
                 f"{int((groups == 256).sum())} with 256 offsets; {len(snapshots)} identified V1 model files",
                 identities, [written[k]["path"] for k in ("v1_evidence", "patch_offsets", "offset_shares",
                                                           "snapshots", "threshold_curves", "budget_curves")],
                 "probe-budget AP at 20/50/100 epochs is RECORDED: those fits exported counts but no AP events"),
        CheckRow("V2-00B", "PASS" if b_ok else "FAIL",
                 "disjoint family roles (0 shared key values between training, development selection, fresh "
                 "validation, fresh test and retired V1 test), split digests, stage budgets, cached-data reuse and "
                 "the registered primary contrasts and metrics in cohort_plan.json",
                 f"roles {design} + V1 21/7/14; {sum(ch['passed'] for ch in checks)}/{len(checks)} registry checks; "
                 f"roles sha256 {digests['roles_sha256'][:12]}; {len(budgets)} budget rows",
                 {"cohort_version": version, "roles_sha256": digests["roles_sha256"],
                  "members_sha256": digests["members_sha256"], **{k: v["sha256"] for k, v in frozen_sha.items()}},
                 [written["cohort_plan"]["path"], written["strata"]["path"], written["stage_budgets"]["path"],
                  *(v["path"] for v in frozen_sha.values())]),
    ]
    winners_e5 = winners[winners["arm"] == "physical_fixed"]["winner"].tolist()
    outcomes = {
        "v1_reproduction": status,
        "physical_epoch5_winners": winners_e5,
        "offset_shares_top16": shares.to_dict(orient="records"),
        "qa_rows": len(qa),
        "precision_ap": {name: {k: v["ap"]["projection"][k] for k in v["ap"]["projection"]}
                         for name, v in precision["contrasts"].items()},
    }
    departures = [
        ("17_DINOexplora used all 1,000 catalog specimens; its split is recorded as provenance, not used as an "
        "exclusion, because no 17_DINOexplora encoder or detector is carried into V2 (Iman to confirm)"),
        "family strata use a V2 keyed representative (v2-cohort-v1, seed 0); V1 families keep their V1 roles",
        "fresh-test stacks are generated sealed in Stage 3 (as V1 did) and labelled only after the Stage 6 lock",
    ]
    next_action = {"command": AUDIT_COMMAND, "node": "login node, CPU",
                   "then": "Stage 1 (controls) is implemented in the next session"}
    write_stage(roots, 0, TITLE, rows, {"outcomes": outcomes, "departures": departures, "next_action": next_action,
                                        "outputs": written, "elapsed_s": round(time.time() - start, 1)})
    return clean({"checks": {r.id: r.status for r in rows}, "outputs": written, "frozen": frozen_sha,
                  "design": design, "elapsed_s": time.time() - start})
