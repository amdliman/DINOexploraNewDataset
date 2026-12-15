"""V2 Stage 3: revised cohort v2-cohort-v2, costed data plan, and the training-only smoke.

Actions (``python -m dinoexplora_pilot.v2 ACTION --config configs/pilot_v2.yaml``):

- ``plan_data`` (CPU, login node): recompute the roles with 17_DINOexplora's training families excluded from the fresh
  holdouts, freeze ``families_v2-cohort-v2.csv`` and ``v2-cohort-v2_roles.csv`` once (read-only), diff them against
  v2-cohort-v1, plan the orientation experiment and the smoke, and price the data and the run matrix at V1 rates.
  V2-03A is decided here; V2-03B is PENDING.
- ``generate`` (GPU job): write the smoke's oriented structures once, generate its physical quartets with V1's
  generator (partial-thermal draw 0, ρ 0.95, the five quartet conditions, α 1/2/4) and publish a versioned manifest.
- ``prepare_probes`` (same GPU job): label the smoke, run every smoke check, write the provisional training-only
  target fingerprints, reprice with smoke-measured rates and decide V2-03B. V2-03A is carried forward after the frozen
  files are re-verified.

Bulk generation (training expansion, orientations, fresh validation; the fresh test stays reserved) and the V2-03B
re-run on the bulk data are :mod:`dinoexplora_pilot.v2.stage03_bulk` (``--scope bulk``), which reuses these functions.

.. code-block:: python

    run_plan_data("configs/pilot_v2.yaml")["checks"]   # {'V2-03A': 'PASS', 'V2-03B': 'PENDING'}
"""

import json
import math
import os
import platform
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import torch
from matplotlib.figure import Figure

from dinoexplora_pilot import a7
from dinoexplora_pilot.audit import sha256_file
from dinoexplora_pilot.backbone import build_backbone
from dinoexplora_pilot.generate import (
    GenerationPlan,
    file_facts,
    generate_group,
    load_catalog,
    load_specimen,
    publish_manifest,
    validate_manifest,
    view_rows,
)
from dinoexplora_pilot.labels import (
    LabelCache,
    Labels,
    TargetStack,
    cache_path,
    compute_labels,
    read_target_stack,
    view_key,
)
from dinoexplora_pilot.physics import Geometry, Refused, select_gpu
from dinoexplora_pilot.pilot_data import condition_specs
from dinoexplora_pilot.probe_targets import frame_mass, measure_training_mass
from dinoexplora_pilot.reporting import CheckRow
from dinoexplora_pilot.smoke import quartet_matrix
from dinoexplora_pilot.stage03 import (
    _bare,
    _beam,
    _canvas,
    _limits,
    _log,
    _points,
    _window,
    compare_labels,
    match_centers,
)
from dinoexplora_pilot.stage04 import (
    ARMS,
    VIEW_RECORD,
    Settings,
    count_moments,
    input_space_summary,
    logical_id,
    make_sampler,
)
from dinoexplora_pilot.v2 import cohort, dataplan, orient
from dinoexplora_pilot.v2.common import (
    V2Roots,
    clean,
    keyed_rank,
    load_v2_config,
    now_utc,
    table_sha256,
    v2_roots,
    write_csv,
    write_json,
    write_stage,
)
from dinoexplora_pilot.v2.stage00 import write_once
from dinoexplora_pilot.views import (
    DETECTOR,
    StackCache,
    decode_window,
    encoder_inputs,
    load_training_manifest,
    visit_items,
)

STAGE = 3
TITLE = "Revised cohort, costed data plan and training-only smoke"
MANIFEST_VERSION = "v2-smoke-manifest-v1"
QUARTET = (("0", "baseline"), ("1", "defocus_p_B"), ("2", "astig_D"), ("3", "alpha105_E"))
PLAN_KEYS = ["family_id", "parent_uuid", "uuid", "kind", "uvw"]
SPACES = ("pixel", "cls", "patch")
BULK_DEFERRED = ("bulk generation (training expansion, orientation experiment, fresh validation, fresh test) is "
                 "deferred by Iman's sequencing: the Stage 4 patch-loss pilot on the 21 cached V1 families comes "
                 "first; V2-03B is re-run on the bulk data before any run trains or selects on it")


# ---------------------------------------------------------------------------------------------------------------------
# Revised cohort
# ---------------------------------------------------------------------------------------------------------------------


def frozen_paths(cfg: Mapping[str, Any], roots: V2Roots) -> dict[str, Path]:
    """The two write-once v2-cohort-v2 files under the V2 data root.

    .. code-block:: python

        frozen_paths(cfg, roots)["roles"]   # .../splits/v2-cohort-v2_roles.csv
    """
    version = cfg["cohort_v2"]["version"]
    return {"families": roots.data / "registry" / f"families_{version}.csv",
            "roles": roots.data / "splits" / f"{version}_roles.csv"}


def revised_cohort(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """v2-cohort-v2 recomputed from the SHA-verified v2-cohort-v1 files, with its checks, diff and digests.

    .. code-block:: python

        revised = revised_cohort(cfg)
        revised["tables"]["roles"]
    """
    base = dataplan.load_base(cfg)
    families, strata = dataplan.revise_roles(cfg, base["families"])
    registry = dataplan.frozen_registry(cfg, base["entities"])
    intersections = cohort.role_intersections(registry, families)
    digests = cohort.split_digests(registry, families)
    specimens = base["entities"].loc[base["entities"]["kind"] == "specimen", "entity"].tolist()
    membership = cohort.union_families(registry.links, specimens)
    diff = dataplan.role_diff(base["families"], families)
    checks = dataplan.cohort_checks(cfg, base, families, intersections, digests, diff, membership)
    tables = {"families": families.sort_values("family_id"),
              "roles": families[["family_id", "role"]].sort_values("family_id")}
    return {"base": base, "families": families, "strata": strata, "intersections": intersections,
            "digests": digests, "diff": diff, "checks": checks, "tables": tables}


def freeze_cohort(cfg: Mapping[str, Any], roots: V2Roots, revised: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    """Write the v2-cohort-v2 files once and make them read-only; a rerun may only reproduce the same bytes.

    .. code-block:: python

        frozen = freeze_cohort(cfg, roots, revised)
    """
    out = {}
    for name, path in frozen_paths(cfg, roots).items():
        sha = write_once(path, revised["tables"][name], roots)
        os.chmod(path, 0o444)
        out[name] = {"path": str(path), "sha256": sha}
    return out


def verified_cohort(cfg: Mapping[str, Any], roots: V2Roots) -> tuple[dict[str, Any], dict[str, dict[str, str]]]:
    """The recomputed cohort, after proving the frozen files hold exactly its bytes.

    Raises
    ------
    Refused
        If a frozen file is missing (plan_data has not run) or differs from the recomputation.

    .. code-block:: python

        revised, files = verified_cohort(cfg, roots)
    """
    revised = revised_cohort(cfg)
    files = {}
    for name, path in frozen_paths(cfg, roots).items():
        if not path.is_file():
            raise Refused(f"{path} not found: run plan_data first")
        sha, expected = sha256_file(path), table_sha256(revised["tables"][name])
        if sha != expected:
            raise Refused(f"{path}: SHA-256 {sha[:12]} differs from the recomputed v2-cohort-v2 {expected[:12]}")
        files[name] = {"path": str(path), "sha256": sha}
    return revised, files


# ---------------------------------------------------------------------------------------------------------------------
# Plan: smoke selection, matched views, coverage
# ---------------------------------------------------------------------------------------------------------------------


def smoke_selection(cfg: Mapping[str, Any], families: pd.DataFrame, entities: pd.DataFrame,
                    xyz_manifest: pd.DataFrame, catalog: pd.DataFrame, log: Callable[[str], None] = print
                    ) -> tuple[pd.DataFrame, pd.DataFrame, orient.UnitCell, dict[str, orient.Oriented]]:
    """The smoke's pools: training-expansion families in keyed order whose parent has the V1 recipe at every α.

    The first family whose verified parent yields ``extra_orientations`` distinct zone axes is the orientation family
    (parent plus its zones); the next ``families - 1`` families contribute their parent only.

    Returns the pool table (one row per specimen or orientation), every orientation candidate tried, the orientation
    family's unit cell and its built orientations by orientation uuid.

    .. code-block:: python

        pools, candidates, cell, zones = smoke_selection(cfg, families, entities, xyz_manifest, catalog)
    """
    s, v1 = cfg["data_plan"]["smoke"], cohort.v1_config(cfg)
    recipe, alphas = v1["cohort"]["recipe"], v1["cohort"]["alphas_mrad"]
    k = int(s["extra_orientations"])
    pool = families[families["role"] == "train_expansion"].copy()
    pool["smoke_rank"] = [keyed_rank(s["version"], int(s["seed"]), "smoke", f) for f in pool["family_id"]]
    pool = pool.sort_values("smoke_rank")
    pool = pool[[dataplan.recipe_ok(catalog[catalog["uuid"] == u], recipe, alphas) for u in pool["representative"]]]
    tried, oriented, cell, zones = [], None, None, []
    for row in pool.itertuples():
        parents, candidates, built = dataplan.orientation_plan(cfg, families, entities, [row.representative], k,
                                                               xyz_manifest, log)
        tried.append(candidates.assign(smoke_family=row.family_id))
        if int(parents["selected"].iloc[0]) >= k:
            oriented, (cell, zones) = row, built[row.representative]
            break
    if oriented is None:
        raise Refused(f"no training-expansion family has {k} distinct zone orientations with legacy recipe rows")
    candidates = pd.concat(tried, ignore_index=True)
    selected = candidates[(candidates["status"] == "selected") & (candidates["smoke_family"] == oriented.family_id)]
    chosen = [oriented] + [r for r in pool.itertuples() if r.family_id != oriented.family_id][:int(s["families"]) - 1]
    parents = [{"family_id": r.family_id, "stratum": r.stratum, "formulas": r.formulas, "smoke_rank": r.smoke_rank,
                "parent_uuid": r.representative, "uuid": r.representative, "kind": "parent", "uvw": "",
                "orientation": "unrotated", "angle_to_parent_deg": 0.0} for r in chosen]
    # The orientation family's zone axes follow its parent, in selection order.
    oriented_rows = [parents[0] | {"uuid": z.orientation_uuid, "kind": "zone", "uvw": z.uvw,
                                   "orientation": f"zone [{z.uvw.replace(',', ' ')}]",
                                   "angle_to_parent_deg": z.angle_to_parent_deg} for z in selected.itertuples()]
    by_uuid = dict(zip(selected["orientation_uuid"], zones, strict=True))
    return pd.DataFrame([parents[0], *oriented_rows, *parents[1:]]), candidates, cell, by_uuid


def matched_views(cfg: Mapping[str, Any], families: pd.DataFrame, catalog: pd.DataFrame,
                  xyz_manifest: pd.DataFrame, parents: pd.DataFrame, v1_train: pd.DataFrame) -> pd.DataFrame:
    """Whether each planned family (and the orientation subset) has the inputs of its matched views.

    V1 training families: the verified V1 clean manifest holds 75 logical keys x 5 quartet stacks. New families
    (training expansion, fresh validation, fresh test): a corrected XYZ in the structure manifest and one catalog row
    per α with the V1 recipe. Orientation subset: the parent reproduces its XYZ byte for byte and has the planned
    number of distinct zone axes.

    .. code-block:: python

        availability = matched_views(cfg, families, catalog, xyz_manifest, parents, v1_train)
    """
    v1 = cohort.v1_config(cfg)
    recipe, alphas = v1["cohort"]["recipe"], v1["cohort"]["alphas_mrad"]
    xyz = xyz_manifest.set_index("uuid")
    per_uuid = v1_train.groupby("uuid").agg(views=("view_id", "size"), keys=("logical_id", "nunique"),
                                            roles=("role", "nunique"))
    rows = []
    roles = ("v1_train", "train_expansion", "fresh_validation", "fresh_test")
    for fam in families[families["role"].isin(roles)].sort_values(["role", "family_id"]).itertuples():
        u = fam.representative
        if fam.role == "v1_train":
            ok = u in per_uuid.index and tuple(per_uuid.loc[u]) == (375, 75, 5)
            source, detail = "V1 archive quartet (pilot-v1 clean manifest)", "375 views, 75 keys, 5 roles"
        else:
            entry_ok = u in xyz.index and (Path(v1["paths"]["xyz"]) / xyz.loc[u, "xyz"]).is_file()
            ok = entry_ok and dataplan.recipe_ok(catalog[catalog["uuid"] == u], recipe, alphas)
            source = ("planned quartet generation" if fam.role == "train_expansion"
                      else "planned nominal field 0 (reserved, sealed)" if fam.role == "fresh_test"
                      else "planned nominal field 0")
            detail = "corrected XYZ in the structure manifest; catalog rows with the V1 recipe at every alpha"
        rows.append({"scope": fam.role, "family_id": fam.family_id, "uuid": u, "stratum": fam.stratum,
                     "source": source, "requirement": detail, "available": bool(ok)})
    for p in parents.itertuples():
        rows.append({"scope": "orientation_subset", "family_id": p.family_id, "uuid": p.parent_uuid,
                     "stratum": families.set_index("family_id").loc[p.family_id, "stratum"],
                     "source": f"V1 parent + {p.selected} zone axes (planned generation)",
                     "requirement": ("parent reproduces its corrected XYZ; every planned zone axis distinct, built, "
                                     f"checked and with legacy recipe rows (shortfall {p.shortfall} of {p.wanted})"),
                     "available": bool(p.parent_reproduced and p.selected >= 1)})
    return pd.DataFrame(rows)


def coverage_sets(families: pd.DataFrame, parents: pd.DataFrame, pools: pd.DataFrame, k: int
                  ) -> dict[str, dict[str, Any]]:
    """The planned sets for :func:`dataplan.coverage` (counts, status, crystal systems).

    .. code-block:: python

        dataplan.coverage(coverage_sets(families, parents, pools, 2), alphas, depths, bands)
    """
    def by_system(roles: Sequence[str]) -> str:
        counts = families[families["role"].isin(roles)].groupby("stratum").size()
        return ";".join(f"{s}:{n}" for s, n in counts.items())

    n = {r: int((families["role"] == r).sum()) for r in families["role"].unique()}
    oriented = int(parents["selected"].sum())
    return {
        "ssl_21": {"families": n["v1_train"], "structures": n["v1_train"], "orientations": n["v1_train"],
                   "fields_per_pool": 4, "clean_views_per_exposure": 5, "status": "exists (V1 archive quartets)",
                   "by_system": by_system(["v1_train"]), "description": "V1 SSL families, one orientation each"},
        "train_expansion_42": {"families": n["train_expansion"], "structures": n["train_expansion"],
                               "orientations": n["train_expansion"], "fields_per_pool": 4,
                               "clean_views_per_exposure": 5, "status": "planned (bulk deferred)",
                               "by_system": by_system(["train_expansion"]),
                               "description": "new training families, one orientation each"},
        "ssl_63": {"families": n["v1_train"] + n["train_expansion"],
                   "structures": n["v1_train"] + n["train_expansion"],
                   "orientations": n["v1_train"] + n["train_expansion"], "fields_per_pool": 4,
                   "clean_views_per_exposure": 5, "status": "planned (21 exist)",
                   "by_system": by_system(["v1_train", "train_expansion"]),
                   "description": "the 63-family training set (the 21 V1 SSL families included)"},
        "orientation_multi": {"families": len(parents), "structures": len(parents),
                              "orientations": len(parents) + oriented, "fields_per_pool": 4,
                              "clean_views_per_exposure": 5, "status": f"planned ({oriented} zone axes chosen)",
                              "by_system": by_system(["v1_train"]),
                              "description": f"V1 SSL families, parent + {k} genuine zone orientations each"},
        "v1_validation_7": {"families": n["v1_validation"], "structures": n["v1_validation"],
                            "orientations": n["v1_validation"], "fields_per_pool": 1, "clean_views_per_exposure": 1,
                            "status": "exists (V1 clean)", "by_system": by_system(["v1_validation"]),
                            "description": "development selection, nominal field 0"},
        "fresh_validation_14": {"families": n["fresh_validation"], "structures": n["fresh_validation"],
                                "orientations": n["fresh_validation"], "fields_per_pool": 1,
                                "clean_views_per_exposure": 1, "status": "planned (bulk deferred)",
                                "by_system": by_system(["fresh_validation"]),
                                "description": "fresh validation, nominal field 0"},
        "fresh_test_28": {"families": n["fresh_test"], "structures": n["fresh_test"], "orientations": n["fresh_test"],
                          "fields_per_pool": 1, "clean_views_per_exposure": 1,
                          "status": "reserved recipe (not materialized)", "by_system": by_system(["fresh_test"]),
                          "description": "fresh test, nominal field 0, labelled only after the Stage 6 lock"},
        "smoke": {"families": int(pools["family_id"].nunique()), "structures": int(pools["parent_uuid"].nunique()),
                  "orientations": len(pools), "fields_per_pool": 4, "clean_views_per_exposure": 5,
                  "status": "smoke (slurm/v2_stage03_smoke.sbatch)",
                  "by_system": ";".join(f"{s}:{n}" for s, n in
                                        pools.drop_duplicates("family_id").groupby("stratum").size().items()),
                  "description": "training-expansion families only; one with genuine zone orientations"},
    }


def run_plan_data(config: Path | str) -> dict[str, Any]:
    """The ``plan_data`` action (CPU): freeze v2-cohort-v2, plan coverage, orientations and the smoke, price at V1
    rates and write the stage report (V2-03A decided, V2-03B pending).

    .. code-block:: python

        run_plan_data("configs/pilot_v2.yaml")["checks"]
    """
    start = time.time()
    cfg = load_v2_config(config)
    roots = v2_roots(cfg)
    stage, v1 = roots.stage_dir(STAGE), cohort.v1_config(cfg)
    o, alphas = cfg["data_plan"]["orientation"], [int(a) for a in v1["cohort"]["alphas_mrad"]]
    k = int(o["extra_orientations"])

    revised = revised_cohort(cfg)
    frozen = freeze_cohort(cfg, roots, revised)
    families, base = revised["families"], revised["base"]
    catalog = load_catalog(v1["sources"]["catalog"])
    xyz_manifest = pd.read_csv(v1["sources"]["xyz_manifest"])
    v1_train = load_training_manifest(v1)

    ssl = families[families["role"] == "v1_train"].sort_values("family_id")
    parents, candidates, _ = dataplan.orientation_plan(cfg, families, base["entities"],
                                                       ssl["representative"].tolist(), k, xyz_manifest)
    pools, smoke_candidates, _, _ = smoke_selection(cfg, families, base["entities"], xyz_manifest, catalog)
    availability = matched_views(cfg, families, catalog, xyz_manifest, parents, v1_train)
    depths = sorted(int(d) for d in v1_train["depth_A"].unique())
    coverage = dataplan.coverage(coverage_sets(families, parents, pools, k), alphas, depths,
                                 v1["cohort"]["depth_bands_A"])
    design = dataplan.design_counts(families, len(ssl), int(parents["selected"].sum()))
    rates = dataplan.evidence_rates(cfg)
    costs = dataplan.generation_costs(design, rates)
    matrix = dataplan.run_matrix(cfg, design, dataplan.planning_rates(cfg, rates),
                                 float(cfg["planning"]["assumptions"]["patch_cost_factor"]))

    tables = {"cohort_diff_v1_v2": revised["diff"], "cohort_strata": revised["strata"],
              "role_intersections": revised["intersections"], "cohort_checks": pd.DataFrame(revised["checks"]),
              "cohort_coverage": coverage, "matched_views": availability, "orientation_parents": parents,
              "orientation_candidates": candidates, "smoke_plan": pools, "smoke_candidates": smoke_candidates,
              "generation_costs": costs, "run_matrix": matrix}
    written = {name: {"path": str(stage / f"{name}.csv"), "sha256": write_csv(stage / f"{name}.csv", t, roots)}
               for name, t in tables.items()}

    cohort_ok = all(c["passed"] for c in revised["checks"])
    views_ok = bool(availability["available"].all())
    a_ok = cohort_ok and views_ok
    digests = revised["digests"]
    counts = families["role"].value_counts()
    changed = revised["diff"][revised["diff"]["changed"]]
    reasons = changed["reason"].str.split(";").str[0].value_counts().to_dict()
    scope_ok = availability.groupby("scope")["available"].agg(["sum", "size"])
    views_summary = ", ".join(f"{scope} {int(r['sum'])}/{int(r['size'])}" for scope, r in scope_ok.iterrows())
    short = parents[parents["shortfall"] > 0]
    shortfall = "; ".join(f"{r.mat_id} ({r.parent_uuid[:8]}): {r.selected}/{r.wanted}" for r in short.itertuples())
    identities = {"cohort_version": cfg["cohort_v2"]["version"], "base_version": cfg["cohort_v2"]["base_version"],
                  "families_sha256": frozen["families"]["sha256"], "roles_sha256": frozen["roles"]["sha256"],
                  "members_sha256": digests["members_sha256"],
                  "entities_v2-cohort-v1_sha256": cfg["cohort_v2"]["base_files"]["entities"]["sha256"]}
    rows = [
        CheckRow("V2-03A", "PASS" if a_ok else "FAIL",
                 "v2-cohort-v2 frozen with split hashes; no fresh-validation or fresh-test family with a member in "
                 "17_DINOexplora's training split; 0 key values shared between role groups; V1 roles identical to "
                 "v2-cohort-v1 and the 21 SSL families a strict subset of the training set; 4/2/6 per system "
                 "(28/14/42) or a documented shortfall; planned matched views for every training family and the "
                 "orientation subset",
                 f"{sum(c['passed'] for c in revised['checks'])}/{len(revised['checks'])} cohort checks; roles "
                 f"fresh_test {counts.get('fresh_test', 0)} / fresh_validation {counts.get('fresh_validation', 0)} / "
                 f"train_expansion {counts.get('train_expansion', 0)} (no shortfall); {len(changed)} families "
                 f"changed role vs v2-cohort-v1 ({reasons}); matched views {views_summary}; orientation subset "
                 f"{int(parents['selected'].sum())}/{k * len(parents)} zone axes (documented shortfall: "
                 f"{shortfall or 'none'}); roles sha256 "
                 f"{frozen['roles']['sha256'][:12]}, members sha256 {digests['members_sha256'][:12]} (unchanged)",
                 identities, [frozen["families"]["path"], frozen["roles"]["path"], written["cohort_diff_v1_v2"]["path"],
                              written["cohort_checks"]["path"], written["matched_views"]["path"],
                              written["cohort_coverage"]["path"]]),
        CheckRow("V2-03B", "PENDING",
                 "every smoke check passes; the run matrix costed with smoke-measured rates",
                 "plan_data only: the smoke runs in slurm/v2_stage03_smoke.sbatch (generate, prepare_probes)",
                 {"smoke_version": cfg["data_plan"]["smoke"]["version"], "smoke_plan_sha256":
                  written["smoke_plan"]["sha256"]}, [written["smoke_plan"]["path"]], BULK_DEFERRED),
    ]
    totals = costs[costs["scope"] == "total"].set_index("unit")["quantity"].to_dict()
    extra = {
        "cohort": {
            "version": cfg["cohort_v2"]["version"], "base_version": cfg["cohort_v2"]["base_version"],
            "rule": ("v2-cohort-v1's family table, ranks and representatives; a family with a member in "
                     "17_DINOexplora's training split may not be a fresh holdout (it may join the training "
                     "expansion); 17_DINOexplora validation/test membership is recorded, not excluded"),
            "frozen_files": frozen,
            "entity_registry": {"path": cfg["cohort_v2"]["base_files"]["entities"]["path"],
                                "sha256": cfg["cohort_v2"]["base_files"]["entities"]["sha256"],
                                "note": "unchanged: v2-cohort-v2 changes roles only (members sha256 equal)"},
            "digests": digests, "role_counts": counts.to_dict(), "strata": revised["strata"].to_dict("records"),
            "diff": {"changed": len(changed), "by_reason": reasons,
                     "by_transition": changed.groupby(["role_v2-cohort-v1", "role_v2-cohort-v2"]).size()
                     .rename("families").reset_index().to_dict("records")},
            "checks": revised["checks"],
        },
        "orientation_plan": {
            "families": len(parents), "extra_orientations": k,
            "parents_reproduced": int(parents["parent_reproduced"].sum()),
            "zone_axes_selected": int(parents["selected"].sum()), "shortfall": int(parents["shortfall"].sum()),
            "shortfall_detail": shortfall or "none",
            "selection": ("zone entities whose only parent is the V1 specimen, in keyed order (v2-cohort-v2, seed "
                          f"{o['seed']}); skipped if no legacy rows with the recipe at every alpha, within "
                          f"{o['distinct_deg']} deg of the parent axis or of a chosen axis under the lattice-metric "
                          "symmetry, or failing the structural checks; a shortfall is kept, not tuned away"),
            "experiment": (f"one vs {1 + k} genuine orientations at fixed families ({len(parents)} V1 SSL families) "
                           f"and update count ({o['updates']}); the one-orientation arm is the 21-family 500-update "
                           "physical global+patch core cell (V1 archive quartets)"),
            "builder": orient.BUILDER, "rotation": orient.ROTATION, "version": orient.ORIENT_VERSION,
        },
        "smoke_plan": pools.to_dict("records"),
        "costs_v1_rates": {"totals": totals, "run_matrix_gpu_h": float(matrix["total_gpu_h"].sum()),
                           "run_matrix_cpu_h": float(matrix["scoring_bootstrap_cpu_h"].sum()),
                           "stage0_stage3_plan": {"fields": 210, "stacks": 756, "GB": 15.07, "GPU-h": 1.25}},
        "bulk_generation": BULK_DEFERRED,
        "outputs": written, "wall_s": time.time() - start,
        "next": "sbatch slurm/v2_stage03_smoke.sbatch (GPU: generate, prepare_probes, notebook)",
    }
    write_stage(roots, STAGE, TITLE, rows, extra)
    return {"checks": {row.id: row.status for row in rows}, "frozen": frozen, "changed": len(changed),
            "orientation_selected": int(parents["selected"].sum()), "smoke_pools": len(pools),
            "wall_s": time.time() - start}


# ---------------------------------------------------------------------------------------------------------------------
# generate (GPU job)
# ---------------------------------------------------------------------------------------------------------------------


def smoke_root(cfg: Mapping[str, Any], roots: V2Roots) -> Path:
    """``<V2 data root>/smoke/<smoke version>``.

    .. code-block:: python

        smoke_root(cfg, roots) / "manifest.parquet"
    """
    return roots.guard(roots.data / "smoke" / cfg["data_plan"]["smoke"]["version"])


def write_structure(roots: V2Roots, cell: orient.UnitCell, built: orient.Oriented, pool: Mapping[str, Any],
                    parent_sha256: str) -> tuple[Path, str]:
    """Write one oriented XYZ and its sidecar once under ``structures/v2-orient-v1/<parent>/``; return path, SHA.

    .. code-block:: python

        path, sha = write_structure(roots, cell, zones[uuid], pool_row, parent_sha)
    """
    folder = roots.data / "structures" / orient.ORIENT_VERSION / str(pool["parent_uuid"])
    path = roots.guard(folder / f"{pool['uuid']}.xyz")
    uvw = built.facts["uvw"]
    text = orient.xyz_text(built.numbers, built.positions, orient.orientation_comment(cell, uvw, parent_sha256))
    sha = orient.write_once_text(path, text)
    identity = {"version": orient.ORIENT_VERSION, "parent_uuid": cell.uuid, "orientation_uuid": pool["uuid"],
                "uvw": uvw, "parent_xyz_sha256": parent_sha256, "cell_sha256": cell.digest(),
                "builder": orient.BUILDER, "rotation": orient.ROTATION, "box_A": orient.BOX.tolist(),
                "sigma_A": orient.SIGMA_A}
    orient.write_once_text(roots.guard(path.with_suffix(".json")), orient.sidecar(identity, sha, built.facts))
    # Frozen like the cohort files: read-only once written.
    for frozen in (path, roots.guard(path.with_suffix(".json"))):
        if frozen.stat().st_mode & 0o222:
            frozen.chmod(0o444)
    return path, sha


def run_generate(config: Path | str, backend: str = "gpu") -> dict[str, Any]:
    """The ``generate`` action: the smoke's structures, physical quartets and versioned manifest.

    Refuses unless the frozen v2-cohort-v2 files reproduce and the recomputed smoke selection equals plan_data's
    ``smoke_plan.csv``. Complete stacks of an earlier run are reused only when their recorded identity is this one.

    .. code-block:: python

        run_generate("configs/pilot_v2.yaml")["manifest"]["rows"]
    """
    started = time.perf_counter()
    cfg = load_v2_config(config)
    roots = v2_roots(cfg)
    v1, s, o = cohort.v1_config(cfg), cfg["data_plan"]["smoke"], cfg["data_plan"]["orientation"]
    out = roots.stage_dir(STAGE) / "smoke"
    revised, files = verified_cohort(cfg, roots)
    families, entities = revised["families"], revised["base"]["entities"]
    catalog = load_catalog(v1["sources"]["catalog"])
    xyz_manifest = pd.read_csv(v1["sources"]["xyz_manifest"])
    device_name = select_gpu() if backend == "gpu" else "cpu"
    if backend == "gpu" and device_name != s["gpu_name"]:
        raise Refused(f"GPU {device_name}: the smoke rates are compared with V1's {s['gpu_name']} measurements")
    print(f"generate on {platform.node()} (SLURM_JOB_ID={os.environ.get('SLURM_JOB_ID')}), backend {backend}, "
          f"device {device_name}, python {sys.executable}", flush=True)

    t0 = time.perf_counter()
    pools, candidates, cell, zones = smoke_selection(cfg, families, entities, xyz_manifest, catalog)
    selection_s = time.perf_counter() - t0
    planned = pd.read_csv(roots.stage_dir(STAGE) / "smoke_plan.csv", keep_default_na=False, dtype=str)
    if not planned[PLAN_KEYS].equals(pools[PLAN_KEYS].astype(str).reset_index(drop=True)):
        raise Refused("the recomputed smoke selection differs from plan_data's smoke_plan.csv")

    geometry = Geometry()
    parent_sha = xyz_manifest.set_index("uuid")["xyz_sha256"]
    specimens, structures = {}, []
    for pool in pools.to_dict("records"):
        if pool["kind"] == "parent":
            specimens[pool["uuid"]] = load_specimen(catalog, xyz_manifest, Path(v1["paths"]["xyz"]), pool["uuid"],
                                                    geometry)
            continue
        path, sha = write_structure(roots, cell, zones[pool["uuid"]], pool, parent_sha[pool["parent_uuid"]])
        local = pd.DataFrame([{"uuid": pool["uuid"], "xyz": path.name, "xyz_sha256": sha}])
        rows = orient.legacy_rows(o["rotated_root"], pool["uuid"])
        specimens[pool["uuid"]] = load_specimen(rows, local, path.parent, pool["uuid"], geometry)
        built = candidates[(candidates["orientation_uuid"] == pool["uuid"]) & (candidates["status"] == "selected")]
        structures.append({"uuid": pool["uuid"], "parent_uuid": pool["parent_uuid"], "uvw": pool["uvw"],
                           "path": str(path), "xyz_sha256": sha, "build_s": float(built["build_s"].iloc[0]),
                           "atoms": int(zones[pool["uuid"]].facts["atoms"])})

    archive = json.loads(Path(v1["sources"]["archive_manifest"]).read_text())
    specs, condition_sha = condition_specs(v1, archive)
    quartet = v1["quartet"]
    rho, draw_id = float(quartet["rho"]), int(quartet["draw_id"])
    alphas = [int(a) for a in v1["cohort"]["alphas_mrad"]]
    root = smoke_root(cfg, roots)
    plan = GenerationPlan(root, specs, geometry, int(v1["generation"]["master_seed"]), backend, device_name)
    matrix = quartet_matrix(quartet)
    stacks = [e for u in pools["uuid"] for e in generate_group(plan, specimens[u], draw_id, rho, alphas, matrix)]

    meta, by_uuid = entities.set_index("entity"), pools.set_index("uuid")
    manifest_rows = []
    for stack in stacks:
        uuid, specimen = stack["uuid"], specimens[stack["uuid"]]
        pool = by_uuid.loc[uuid]
        info = {"split": "train", "family_id": pool["family_id"], "mat_id": meta.loc[uuid, "mat_id"],
                "pretty_formula": meta.loc[uuid, "pretty_formula"],
                "space_group_system": meta.loc[uuid, "space_group_system"], "xyz_sha256": specimen.xyz_sha256,
                "sigma_A": ";".join(f"{v:g}" for v in np.unique(specimen.sigmas))}
        for row in view_rows(stack | {"slot": str(stack["field"])}, info, file_facts(Path(stack["path"]), geometry),
                             geometry):
            manifest_rows.append(row | {"manifest_version": MANIFEST_VERSION, "orientation": pool["orientation"],
                                        "parent_uuid": pool["parent_uuid"], "pool_kind": pool["kind"],
                                        "uvw": pool["uvw"], "cohort_version": cfg["cohort_v2"]["version"],
                                        "smoke_version": s["version"]})
    manifest = pd.DataFrame(manifest_rows)
    published = publish_manifest(manifest, root / "manifest.parquet")

    table = pd.DataFrame(stacks)
    fields = table.drop_duplicates("potential_id")
    written = table[~table["cache_hit"].astype(bool)]
    rates = {"potential_s": float((fields["potential_s"] + fields["targets_s"]).mean()),
             "stack_s": float((table["propagate_s"] + table["write_s"]).mean()),
             "stack_bytes": float(table["bytes"].mean()),
             "structure_s": float(np.mean([r["build_s"] for r in structures])) if structures else None,
             "fields": len(fields), "stacks": len(table), "basis": "this job's stacks (writer timings on reuse)"}
    gpu_s = float((fields["potential_s"] + fields["targets_s"]).sum() + (table["propagate_s"] + table["write_s"]).sum())
    timing = {"selection_s": selection_s, "structures_written": len(structures), "potentials": len(fields),
              "stacks": len(table), "stacks_written": len(written), "generation_s": gpu_s,
              "gpu_pool_peak_bytes": int(table["gpu_pool_bytes"].max()) if table["gpu_pool_bytes"].notna().any()
              else None, "bytes": int(table["bytes"].sum()), "wall_s": time.perf_counter() - started}
    job = {"written_utc": now_utc(), "host": platform.node(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
           "python": sys.executable, "backend": backend, "device_name": device_name,
           "config": {"path": str(config), "sha256": sha256_file(config)}, "cohort_files": files,
           "condition_files_sha256": condition_sha, "generator": plan.generator,
           "pool": {"master_seed": plan.master_seed, "draw_id": draw_id, "rho": rho, "matrix": matrix},
           "pools": pools.to_dict("records"), "structures": structures, "manifest": published, "timing": timing,
           "rates": rates}
    write_json(root / "generate.json", job, roots)
    write_json(out / "generate.json", job, roots)
    write_csv(out / "smoke_stacks.csv", table, roots)
    write_csv(out / "smoke_structures.csv", pd.DataFrame(structures), roots)
    print(f"manifest: {published['rows']} views, {published['stacks']} stacks -> {published['path']}", flush=True)
    return {"checks": {"generate": "PASS"}, "manifest": published, "timing": timing, "rates": rates}


# ---------------------------------------------------------------------------------------------------------------------
# prepare_probes: labels, checks and fingerprints
# ---------------------------------------------------------------------------------------------------------------------


def load_smoke_manifest(root: Path) -> tuple[pd.DataFrame, dict[str, Any]]:
    """The published smoke manifest and its generate record, after checking its SHA-256 and validity.

    Raises
    ------
    Refused
        If generate has not run, the manifest bytes differ from the record or it no longer validates.

    .. code-block:: python

        manifest, job = load_smoke_manifest(smoke_root(cfg, roots))
    """
    record = root / "generate.json"
    if not record.is_file():
        raise Refused(f"{record} not found: run generate first")
    job = json.loads(record.read_text())
    path = Path(job["manifest"]["path"])
    digest = sha256_file(path)
    if path != root / "manifest.parquet" or digest != job["manifest"]["sha256"]:
        raise Refused(f"{path}: SHA-256 {digest[:12]} or path differs from the generate record")
    manifest = pd.read_parquet(path)
    problems = validate_manifest(manifest)
    if problems:
        raise Refused(f"{path}: {problems}")
    return manifest, job


def stack_views(manifest: pd.DataFrame, uuid: str, alpha: int, role: str, slot: str,
                depths: Sequence[int] | None = None) -> pd.DataFrame:
    """Views of one stack (optionally only some depths), in depth order.

    .. code-block:: python

        views = stack_views(manifest, uuid, 2, "baseline", "0", [60, 260, 500])
    """
    views = manifest[(manifest["uuid"] == uuid) & (manifest["nominal_alpha_mrad"] == alpha)
                     & (manifest["role"] == role) & (manifest["slot"] == slot)]
    if depths is not None:
        views = views[views["depth_A"].isin(depths)]
    if views["candidate_id"].nunique() != 1:
        raise ValueError(f"{views['candidate_id'].nunique()} stacks for {uuid} alpha {alpha} {role} slot {slot}")
    return views.sort_values("depth_index").reset_index(drop=True)


def digest_checks(manifest: pd.DataFrame, structures: pd.DataFrame) -> pd.DataFrame:
    """Field and target digests: file bytes, quartet structure, target identity and oriented XYZ bytes.

    .. code-block:: python

        digest_checks(manifest, structures)
    """
    files = manifest.drop_duplicates("path")
    rehashed = int(sum(sha256_file(p) == s for p, s in zip(files["path"], files["file_sha256"], strict=True)))
    pools = manifest.groupby("uuid").agg(fields=("field_id", "nunique"), stacks=("candidate_id", "nunique"),
                                        targets=("targets_sha256", "nunique"))
    field1 = manifest[manifest["slot"] == "1"].groupby("uuid").agg(fields=("field_id", "nunique"),
                                                                  targets=("targets_sha256", "nunique"))
    xyz = manifest.drop_duplicates("uuid").set_index("uuid")["xyz_sha256"]
    oriented = [orient_sha == xyz.get(u) == sha256_file(p) for u, p, orient_sha in
                zip(structures["uuid"], structures["path"], structures["xyz_sha256"], strict=True)]
    rows = [("every stack file's SHA-256 recomputed = manifest", len(files), rehashed),
            ("manifest validates (pairing ok, one target per field and depth, no target shared by two fields)", 0,
             len(validate_manifest(manifest))),
            ("per pool: 4 distinct fields, 15 stacks, 4 distinct target stacks",
             [[4, 15, 4]] * len(pools), pools[["fields", "stacks", "targets"]].values.tolist()),
            ("slot 1: both defocus signs on one field and one target", [[1, 1]] * len(field1),
             field1[["fields", "targets"]].values.tolist()),
            ("oriented XYZ bytes = written-once file = manifest xyz_sha256", len(structures), int(sum(oriented)))]
    return pd.DataFrame([{"check": c, "expected": json.dumps(e), "observed": json.dumps(o), "passed": e == o}
                         for c, e, o in rows])


def registration(manifest: pd.DataFrame) -> pd.DataFrame:
    """Detector registration of every stack: q0 pixel, q step, probe intensity centroid and probe sum.

    .. code-block:: python

        reg = registration(manifest)
        reg["passed"].all()
    """
    rows = []
    for _, group in manifest.groupby("candidate_id", sort=True):
        view = group.iloc[0]
        with h5py.File(view["path"], "r") as f:
            probe = f[view["probe_key"]][()].astype(np.float64)
        rr, cc = np.indices(probe.shape)
        total = probe.sum()
        rows.append({"uuid": view["uuid"], "pool_kind": view["pool_kind"], "role": view["role"],
                     "nominal_alpha_mrad": int(view["nominal_alpha_mrad"]), "q0_row": int(view["q0_row"]),
                     "q0_col": int(view["q0_col"]), "q_step_inv_A": float(view["q_step_inv_A"]),
                     "probe_centroid_row_px": float((rr * probe).sum() / total - a7.CENTER[0]),
                     "probe_centroid_col_px": float((cc * probe).sum() / total - a7.CENTER[1]),
                     "probe_sum": float(total), "probe_sum_manifest": float(view["probe_sum"])})
    t = pd.DataFrame(rows)
    t["passed"] = ((t["q0_row"] == a7.CENTER[0]) & (t["q0_col"] == a7.CENTER[1])
                   & ((t["q_step_inv_A"] - a7.DQ).abs() < 1e-6) & (t["probe_centroid_row_px"].abs() <= 0.5)
                   & (t["probe_centroid_col_px"].abs() <= 0.5)
                   & ((t["probe_sum"] / t["probe_sum_manifest"] - 1).abs() < 1e-6))
    return t


def training_frames(manifest: pd.DataFrame, cache: LabelCache) -> tuple[pd.DataFrame, np.ndarray]:
    """A7 labels of every training frame (slot-0 baseline, all depths) and the accepted peaks' ``I_G``.

    .. code-block:: python

        frames, strengths = training_frames(manifest, cache)
    """
    base = manifest[(manifest["slot"] == "0") & (manifest["role"] == "baseline")]
    rows, strengths = [], []
    for _, views in base.sort_values(["uuid", "nominal_alpha_mrad", "depth_index"]).groupby("candidate_id",
                                                                                           sort=False):
        stack = read_target_stack(views.iloc[0])
        for view in views.to_dict("records"):
            labels, _ = cache.labels_for_view(view, stack=stack)
            strengths.append(labels.peaks["I_G"].to_numpy())
            rows.append({"frame_id": view["logical_id"], "split": "train", "uuid": view["uuid"],
                         "family_id": view["family_id"], "pool_kind": view["pool_kind"],
                         "orientation": view["orientation"], "nominal_alpha_mrad": int(view["nominal_alpha_mrad"]),
                         "semiangle_effective_mrad": float(view["semiangle_effective_mrad"]),
                         "energy_kev": float(view["energy_kev"]), "depth_A": int(view["depth_A"]),
                         "depth_index": int(view["depth_index"]), "view_id": view["view_id"],
                         "targets_sha256": view["targets_sha256"], "labels_sha256": labels.digest(),
                         **frame_mass(labels)})
    return pd.DataFrame(rows), np.concatenate(strengths)


def label_rate(manifest: pd.DataFrame, n: int = 12) -> float:
    """Seconds per A7 record measured by recomputing ``n`` frames (cache-independent).

    .. code-block:: python

        label_rate(manifest)
    """
    views = manifest[manifest["slot"] == "0"].drop_duplicates("candidate_id").head(n)
    elapsed = 0.0
    for view in views.to_dict("records"):
        stack = read_target_stack(view)
        plane = stack.plane(view)
        start = time.perf_counter()
        compute_labels(plane, stack.qx, stack.qy, view_key(view))
        elapsed += time.perf_counter() - start
    return elapsed / len(views)


def panel_ids(frames: pd.DataFrame, bands: Mapping[str, Sequence[int]], version: str, seed: int) -> pd.DataFrame:
    """Provisional display panels: per nominal α and depth band, the training frame first in keyed order.

    .. code-block:: python

        panels = panel_ids(frames, v1["cohort"]["depth_bands_A"], "v2-smoke-v1", 0)
    """
    rows = []
    for alpha in sorted(frames["nominal_alpha_mrad"].unique()):
        for band, (lo, hi) in bands.items():
            here = frames[(frames["nominal_alpha_mrad"] == alpha) & frames["depth_A"].between(lo, hi)]
            rank = here["frame_id"].map(lambda f: keyed_rank(version, seed, "panel", f))
            pick = here.loc[rank.idxmin()]
            rows.append({"nominal_alpha_mrad": int(alpha), "band": band, "panel_id": pick["frame_id"],
                         "uuid": pick["uuid"], "depth_A": int(pick["depth_A"]), "n_accepted": int(pick["n_accepted"])})
    return pd.DataFrame(rows)


def field_survival(manifest: pd.DataFrame, cache: LabelCache, depths: Sequence[int], radius: float
                   ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A7 drift of quartet fields 1-3 against field 0 at the nominal α (changed field only), per pair and per peak.

    .. code-block:: python

        pairs, peaks = field_survival(manifest, cache, [60, 260, 500], 2.0)
    """
    pairs, peaks = [], []
    for uuid in sorted(manifest["uuid"].unique()):
        for alpha in sorted(manifest["nominal_alpha_mrad"].unique()):
            views = {slot: stack_views(manifest, uuid, alpha, role, slot, depths) for slot, role in QUARTET}
            stacks = {slot: read_target_stack(v.iloc[0]) for slot, v in views.items()}
            for t in range(len(views["0"])):
                ref_view = views["0"].iloc[t]
                ref, _ = cache.labels_for_view(ref_view, stack=stacks["0"])
                ref_plane = stacks["0"].plane(ref_view).astype(np.float64)
                rc = ref.peaks[["row", "col"]].to_numpy(np.float64)
                for slot, role in QUARTET[1:]:
                    view = views[slot].iloc[t]
                    plane = stacks[slot].plane(view).astype(np.float64)
                    test, _ = cache.labels_for_view(view, alpha_eff_mrad=float(alpha), stack=stacks[slot])
                    ri, _, _ = match_centers(rc, test.peaks[["row", "col"]].to_numpy(np.float64), radius)
                    survived = np.zeros(len(rc), dtype=bool)
                    survived[ri] = True
                    common = {"uuid": uuid, "pool_kind": view["pool_kind"], "nominal_alpha_mrad": int(alpha),
                              "depth_A": int(view["depth_A"]), "slot": slot, "role": role}
                    pairs.append(common | {"rel_l2": float(np.linalg.norm(plane - ref_plane)
                                                           / np.linalg.norm(ref_plane)),
                                           **compare_labels(ref, test, radius)})
                    peaks.append(pd.DataFrame({**common, "I_G": ref.peaks["I_G"].to_numpy(),
                                               "z": ref.peaks["z"].to_numpy(),
                                               "radius_px": np.hypot(rc[:, 0] - a7.CENTER[0], rc[:, 1] - a7.CENTER[1]),
                                               "survived": survived}))
    return pd.DataFrame(pairs), pd.concat(peaks, ignore_index=True)


def survival_summary(peaks: pd.DataFrame, edges: Sequence[float]) -> pd.DataFrame:
    """Peak survival by slot, nominal α and provisional strength bin (training ``I_G`` terciles).

    .. code-block:: python

        survival_summary(peaks, [e1, e2])
    """
    names = np.array(["weak", "middle", "strong"])
    binned = peaks.assign(strength_bin=names[np.digitize(peaks["I_G"], edges)])
    return (binned.groupby(["slot", "role", "nominal_alpha_mrad", "strength_bin"])
            .agg(peaks=("survived", "size"), survival=("survived", "mean")).reset_index())


def eligibility_rows(stack: TargetStack, views: Sequence[Mapping[str, Any]], alpha: int,
                     labels_of: Callable[[Mapping[str, Any], float | None], Labels]) -> list[dict[str, Any]]:
    """One row per slot-3 view of ``stack``: A7 at its effective α (1.05 α) against the nominal ``alpha``.

    On one target plane only the beam mask changes: every lost center must be an eligible candidate (z >= 7, edge
    >= 2) between the two beam radii, nothing may be gained, and every kept center must be identical (V1's S3-01
    rule). ``labels_of(view, alpha_eff)`` gives the view's labels at ``alpha_eff`` (None: its own effective α), from
    the cache or computed. Each row also lists the annulus candidates (row, col, radius, z) and how near the closest
    eligible candidate comes to the annulus (0 inside it).

    .. code-block:: python

        rows = eligibility_rows(stack, views.to_dict("records"), 2, lambda v, a: compute_labels(...))
    """
    rows = []
    for view in views:
        plane = stack.plane(view)
        nominal, own = labels_of(view, float(alpha)), labels_of(view, None)
        table = a7.candidates(plane)
        r = np.hypot(table["row"] - a7.CENTER[0], table["col"] - a7.CENTER[1]).to_numpy()
        edge = np.minimum.reduce([table["row"], table["col"], 255 - table["row"], 255 - table["col"]])
        eligible = (table["z"].to_numpy() >= a7.Z_MIN) & (np.asarray(edge) >= 2)
        lo, hi = sorted((nominal.beam_radius_px, own.beam_radius_px))
        inside = np.flatnonzero(eligible & (r > lo) & (r <= hi))
        annulus = set(inside.tolist())
        base_ranks = set(nominal.peaks["rank"].astype(int))
        own_ranks = set(own.peaks["rank"].astype(int))
        lost, gained = base_ranks - own_ranks, own_ranks - base_ranks
        kept = nominal.peaks[~nominal.peaks["rank"].astype(int).isin(lost)]
        common = sorted(base_ranks & own_ranks)
        before = nominal.peaks.set_index("rank").loc[common].to_numpy()
        after = own.peaks.set_index("rank").loc[common].to_numpy()
        modified = int((before != after).any(axis=1).sum())
        # Distance in px from each eligible candidate's radius to the annulus (lo, hi]: how far a real case was.
        gap = np.clip(np.maximum(lo - r, r - hi), 0.0, None)[eligible]
        sites = [[float(table["row"].iloc[i]), float(table["col"].iloc[i]), float(r[i]),
                  float(table["z"].iloc[i]) if math.isfinite(table["z"].iloc[i]) else "+inf"] for i in inside]
        rows.append({"uuid": view["uuid"], "pool_kind": view["pool_kind"], "nominal_alpha_mrad": int(alpha),
                     "depth_A": int(view["depth_A"]), "alpha_eff_mrad": own.key.alpha_eff_mrad,
                     "beam_radius_nominal_px": nominal.beam_radius_px,
                     "beam_radius_effective_px": own.beam_radius_px, "n_nominal": len(nominal.peaks),
                     "n_effective": len(own.peaks), "lost": len(lost), "gained": len(gained), "modified": modified,
                     "annulus_candidates": len(annulus),
                     "changes_explained": lost == annulus and not gained,
                     "kept_identical": bool(np.array_equal(kept.to_numpy(), own.peaks.to_numpy())),
                     "annulus_gap_px": float(gap.min()) if gap.size else math.nan, "annulus_sites": json.dumps(sites)})
    return rows


def eligibility_table(rows: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """The rows of :func:`eligibility_rows` as a table with the ``passed`` column.

    .. code-block:: python

        eligibility_table(rows)["passed"].all()
    """
    t = pd.DataFrame(list(rows))
    t["passed"] = t["changes_explained"] & t["kept_identical"]
    return t


def effective_alpha_eligibility(manifest: pd.DataFrame, cache: LabelCache, depths: Sequence[int]) -> pd.DataFrame:
    """A7 eligibility of the slot-3 target recomputed at its effective α (1.05 α) against the nominal α
    (:func:`eligibility_rows`), with both label sets read from or stored in ``cache``.

    .. code-block:: python

        eligibility = effective_alpha_eligibility(manifest, cache, [60, 260, 500])
    """
    rows = []
    for uuid in sorted(manifest["uuid"].unique()):
        for alpha in sorted(manifest["nominal_alpha_mrad"].unique()):
            views = stack_views(manifest, uuid, alpha, "alpha105_E", "3", depths)
            stack = read_target_stack(views.iloc[0])

            def labels_of(view: Mapping[str, Any], alpha_eff: float | None, stack: TargetStack = stack) -> Labels:
                return cache.labels_for_view(view, alpha_eff_mrad=alpha_eff, stack=stack)[0]

            rows += eligibility_rows(stack, views.to_dict("records"), int(alpha), labels_of)
    return eligibility_table(rows)


# ---------------------------------------------------------------------------------------------------------------------
# prepare_probes: views, hardness, I/O
# ---------------------------------------------------------------------------------------------------------------------


def smoke_settings(cfg: Mapping[str, Any], v1: Mapping[str, Any], example: tuple[str, int, int]) -> Settings:
    """V1 Stage 4 check settings at the smoke's depths, with the moments example on a smoke specimen.

    .. code-block:: python

        st = smoke_settings(cfg, v1, (zone_uuid, 2, 260))
    """
    s, ssl = cfg["data_plan"]["smoke"], v1["budget"]["ssl"]
    m = s["moments"]
    return Settings(seed=int(v1["budget"]["ssl_seeds"][0]), batch_size=int(ssl["effective_batch"]),
                    epochs=int(ssl["cycles"]) * int(ssl["epochs_per_cycle"]),
                    dose_range=(float(v1["views"]["dose_range"][0]), float(v1["views"]["dose_range"][1])),
                    cache_bytes=int(float(v1["views"]["check"]["cache_bytes"])), quartet=example,
                    alphas=tuple(int(a) for a in v1["cohort"]["alphas_mrad"]),
                    depths=tuple(int(d) for d in s["depths_A"]), moment_roles=tuple(m["roles"]),
                    moment_replicas=int(m["replicas"]), moment_quantile=float(m["dose_quantile"]),
                    workers=int(v1["views"]["check"]["workers"]),
                    toy_batch_size=int(v1["views"]["check"]["toy_batch_size"]))


@torch.no_grad()
def final_tokens(encoder: torch.nn.Module, images: torch.Tensor, device: torch.device, batch: int
                 ) -> tuple[torch.Tensor, torch.Tensor]:
    """Final-block normalized CLS ``[N, 384]`` and patch tokens ``[N, 256, 384]`` of the pretrained encoder (CPU).

    .. code-block:: python

        cls, patch = final_tokens(encoder, x, torch.device("cuda"), 64)
    """
    encoder.eval()
    cls_parts, patch_parts = [], []
    last = len(encoder.blocks) - 1
    for start in range(0, len(images), batch):
        ((patch, cls),) = encoder.get_intermediate_layers(images[start:start + batch].to(device), n=[last],
                                                          return_class_token=True, norm=True)
        cls_parts.append(cls.float().cpu())
        patch_parts.append(patch.float().cpu())
    return torch.cat(cls_parts), torch.cat(patch_parts)


def distance_matrices(spaces: Mapping[str, torch.Tensor], k: int) -> dict[str, np.ndarray]:
    """Distances from every slot-``k`` view (rows) to every slot-0 view (columns), in each space.

    Pixel: RMS of the fixed log window. CLS: 1 - cosine. Patch: mean over the 256 aligned tokens of 1 - cosine.

    .. code-block:: python

        d = distance_matrices({"pixel": w, "cls": c, "patch": p}, 1)
    """
    out = {}
    w = spaces["pixel"].double()
    out["pixel"] = np.stack([torch.sqrt(((w[0] - w[k, i]) ** 2).mean(dim=1)).numpy() for i in range(w.shape[1])])
    c = torch.nn.functional.normalize(spaces["cls"].double(), dim=-1)
    out["cls"] = (1 - c[k] @ c[0].T).numpy()
    p = torch.nn.functional.normalize(spaces["patch"].double(), dim=-1)
    out["patch"] = (1 - torch.einsum("ipc,jpc->ij", p[k], p[0]) / p.shape[2]).numpy()
    return out


def pair_hardness(manifest: pd.DataFrame, s: Settings, cache: StackCache, encoder: torch.nn.Module,
                  device: torch.device, batch: int, example: tuple[str, int, int]
                  ) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """V1's input-space comparison in pixel, pretrained CLS and patch space, for both arms.

    Every specimen's epoch-0 visit at each α and depth is realized by V1's samplers (trainer boundary checked). For
    slots 1-3, ``own`` is the distance to the same example's slot 0 and ``rival`` the smallest distance to another
    specimen's slot 0 at the same α and depth.

    Returns the realized-view records, one row per query (pixel columns as V1's ``input_space``, plus ``cls_*`` and
    ``patch_*``), and the decoded windows of ``example`` per arm for the quartet figure.

    .. code-block:: python

        views, retrieval, examples = pair_hardness(combined, st, cache, encoder, device, 64, (uuid, 2, 260))
    """
    uuids = sorted(manifest["uuid"].unique())
    n = len(uuids)
    samplers = {arm: make_sampler(manifest, arm, s, cache) for arm in ARMS}
    records, queries, examples = [], [], {}
    for alpha in s.alphas:
        for depth in s.depths:
            items = visit_items([logical_id(manifest, u, alpha, depth) for u in uuids], epoch=0)
            for arm, sampler in samplers.items():
                b = sampler.realize(sampler.plan(items))
                encoder_inputs(b)
                records.append(b.views.assign(alpha=alpha)[VIEW_RECORD])
                windows = decode_window(b.x)[:, :, 0]
                cls, patch = final_tokens(encoder, b.x.reshape(4 * n, 3, *DETECTOR), device, batch)
                spaces = {"pixel": torch.from_numpy(windows.reshape(4, n, -1)), "cls": cls.reshape(4, n, -1),
                          "patch": patch.reshape(4, n, *patch.shape[1:])}
                roles = b.views.set_index(["slot", "position"])["role"]
                if (alpha, depth) == example[1:]:
                    i = uuids.index(example[0])
                    examples[arm] = {"windows": windows[:, i], "roles": [roles[(k, i)] for k in range(4)]}
                for k in (1, 2, 3):
                    d = distance_matrices(spaces, k)
                    for i, uuid in enumerate(uuids):
                        row = {"arm": arm, "alpha": alpha, "depth_A": depth, "slot": k, "role": roles[(k, i)],
                               "uuid": uuid}
                        for name in SPACES:
                            own, rivals = d[name][i, i], np.delete(d[name][i], i)
                            j = int(np.argmin(rivals))
                            prefix = "" if name == "pixel" else f"{name}_"
                            row |= {f"{prefix}own_distance": float(own), f"{prefix}rival_distance": float(rivals[j]),
                                    f"{prefix}hit": bool(own < rivals[j]),
                                    f"{prefix}rival_own_ratio": float(rivals[j] / own) if own > 0 else math.inf}
                            if name == "pixel":
                                row["rival_uuid"] = [u for u in uuids if u != uuid][j]
                        queries.append(row)
    return pd.concat(records, ignore_index=True), pd.DataFrame(queries), examples


def hardness_summary(retrieval: pd.DataFrame) -> pd.DataFrame:
    """Per arm, slot and space: median own and rival distance, hit rate and rival/own ratio quantiles.

    .. code-block:: python

        hardness_summary(retrieval[retrieval["smoke"]])
    """
    rows = []
    for (arm, slot), g in retrieval.groupby(["arm", "slot"]):
        for name in SPACES:
            p = "" if name == "pixel" else f"{name}_"
            ratio = g[f"{p}rival_own_ratio"]
            rows.append({"arm": arm, "slot": slot, "space": name, "queries": len(g),
                         "own_median": float(g[f"{p}own_distance"].median()),
                         "rival_median": float(g[f"{p}rival_distance"].median()),
                         "hit_rate": float(g[f"{p}hit"].mean()), "ratio_p10": float(ratio.quantile(0.1)),
                         "ratio_median": float(ratio.median())})
    return pd.DataFrame(rows)


def read_rates(manifest: pd.DataFrame, n: int = 6) -> dict[str, float]:
    """Seconds to open a stack file and read its whole ``dataMeas`` (``n`` files) or one depth plane (``n`` others).

    Each file is read once, so every timing is that file's first read in this process: from the file system for stacks
    not yet read on this node, from the page cache for stacks this job has just written.

    .. code-block:: python

        read_rates(manifest)["plane_read_s"]
    """
    files = manifest.drop_duplicates("path").head(2 * n).to_dict("records")
    stack_s, plane_s = [], []
    for i, view in enumerate(files):
        start = time.perf_counter()
        with h5py.File(view["path"], "r") as f:
            data = f[view["meas_key"]]
            # The first n files are read whole, the others one middle depth plane each.
            _ = data[()] if i < n else data[:, :, data.shape[2] // 2]
        (stack_s if i < n else plane_s).append(time.perf_counter() - start)
    return {"stack_read_s": float(np.median(stack_s)), "plane_read_s": float(np.median(plane_s)),
            "stacks": len(stack_s), "planes": len(plane_s)}


def orientation_distances(manifest: pd.DataFrame, depths: Sequence[int]) -> pd.DataFrame:
    """RMS fixed-window distance between the clean slot-0 baselines of every orientation pair of one parent.

    .. code-block:: python

        orientation_distances(manifest, [60, 260, 500])
    """
    zones = manifest[manifest["pool_kind"] == "zone"]
    rows = []
    for parent, group in zones.groupby("parent_uuid"):
        members = [parent, *sorted(group["uuid"].unique())]
        group_manifest = manifest[manifest["uuid"].isin(members)]
        for alpha in sorted(manifest["nominal_alpha_mrad"].unique()):
            planes = {}
            for u in members:
                views = stack_views(group_manifest, u, alpha, "baseline", "0", depths)
                view = views.iloc[0]
                with h5py.File(view["path"], "r") as f:
                    whole = f[view["meas_key"]][()]
                for v in views.itertuples():
                    planes[u, v.depth_A] = _window(whole[:, :, v.depth_index])
            for depth in depths:
                for a in range(len(members)):
                    for b in range(a + 1, len(members)):
                        difference = planes[members[a], depth] - planes[members[b], depth]
                        rows.append({"parent_uuid": parent, "a": members[a], "b": members[b],
                                     "nominal_alpha_mrad": int(alpha), "depth_A": int(depth),
                                     "window_rms": float(np.sqrt((difference ** 2).mean()))})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# Figures (shared with notebooks/v2/v2_stage03_data_check.ipynb)
# ---------------------------------------------------------------------------------------------------------------------


def figure_overlays(manifest: pd.DataFrame, cache_file: Path | str, alpha: int, depths: Sequence[int]) -> Figure:
    """Clean slot-0 frames of every smoke pool at ``alpha`` with their A7 centers and beam radius.

    .. code-block:: python

        figure_overlays(manifest, cache_file, 2, [60, 260, 500])
    """
    uuids = list(dict.fromkeys(manifest.sort_values(["parent_uuid", "pool_kind"])["uuid"]))
    fig, axes = _canvas(len(uuids), len(depths))
    with LabelCache.open(cache_file, read_only=True) as cache:
        for r, uuid in enumerate(uuids):
            views = stack_views(manifest, uuid, alpha, "baseline", "0", depths)
            planes = []
            for view in views.to_dict("records"):
                with h5py.File(view["path"], "r") as f:
                    planes.append(f[view["meas_key"]][:, :, int(view["depth_index"])])
            low, high = _limits(planes)
            for c, (view, plane) in enumerate(zip(views.to_dict("records"), planes, strict=True)):
                ax = axes[r, c]
                labels = cache.get(view_key(view))
                ax.imshow(_log(plane), cmap="magma", vmin=low, vmax=high)
                _points(ax, labels.peaks[["row", "col"]].to_numpy(), s=14, facecolors="none", edgecolors="cyan",
                        linewidths=0.7)
                _beam(ax, labels.beam_radius_px)
                _bare(ax)
                ax.set_title(f"{view['pretty_formula']} {view['orientation']}\n{view['depth_A']} Å, "
                             f"{len(labels.peaks)} A7", fontsize=8)
    fig.suptitle(f"Smoke training frames at {alpha} mrad with A7 centers (cyan) and the beam radius (white)")
    return fig


def figure_quartets(examples: Mapping[str, Any], title: str) -> Figure:
    """Realized physical vs Poisson-only quartets of one example (decoded fixed window), side by side.

    .. code-block:: python

        figure_quartets(examples, "ThB6 [2 1 1], 2 mrad, 260 Å")
    """
    fig, axes = _canvas(len(examples), 4)
    for r, (arm, ex) in enumerate(sorted(examples.items())):
        for k in range(4):
            ax = axes[r, k]
            ax.imshow(np.asarray(ex["windows"][k]), cmap="magma", vmin=0, vmax=1)
            _bare(ax)
            ax.set_title(f"{arm}: slot {k} {ex['roles'][k]}", fontsize=8)
    fig.suptitle(f"Realized quartets (fixed log window): {title}")
    return fig


def figure_orientations(manifest: pd.DataFrame, alpha: int, depths: Sequence[int]) -> Figure:
    """Clean slot-0 baselines of the orientation family: parent and each zone orientation (rows) by depth.

    .. code-block:: python

        figure_orientations(manifest, 2, [60, 260, 500])
    """
    zones = manifest[manifest["pool_kind"] == "zone"]
    parent = zones["parent_uuid"].iloc[0]
    members = [parent, *sorted(zones["uuid"].unique())]
    fig, axes = _canvas(len(members), len(depths))
    for r, uuid in enumerate(members):
        views = stack_views(manifest, uuid, alpha, "baseline", "0", depths)
        for c, view in enumerate(views.to_dict("records")):
            with h5py.File(view["path"], "r") as f:
                plane = f[view["meas_key"]][:, :, int(view["depth_index"])]
            axes[r, c].imshow(_window(plane), cmap="magma", vmin=0, vmax=1)
            _bare(axes[r, c])
            axes[r, c].set_title(f"{view['orientation']}, {view['depth_A']} Å", fontsize=8)
    fig.suptitle(f"Genuine orientations of {zones['pretty_formula'].iloc[0]} ({parent[:8]}), {alpha} mrad, clean")
    return fig


def figure_moments(moments: pd.DataFrame) -> Figure:
    """Count mean and variance ratios (decoded from the model input) against λ, with ±5 SE bands.

    .. code-block:: python

        figure_moments(moments)
    """
    fig, axes = _canvas(1, 2, width=4.2, height=3.0)
    for ax, (what, se) in zip(axes[0], (("mean_ratio", "mean_se"), ("var_ratio", "var_se")), strict=True):
        for role, g in moments.groupby("role"):
            ax.errorbar(g["lam_center"], g[what], yerr=5 * g[se], marker="o", ms=3, lw=0.8, capsize=2, label=role)
        ax.axhline(1, color="k", lw=0.6)
        ax.set_xscale("log")
        ax.set_xlabel("expected count λ per pixel")
        ax.set_ylabel(what.replace("_", " "))
        ax.legend(fontsize=7)
    fig.suptitle("Dose moments of a smoke orientation (200 replicas, median dose; error bars 5 SE)")
    return fig


def figure_distances(retrieval: pd.DataFrame) -> Figure:
    """Own vs nearest-rival distance distributions of the smoke queries, per arm, in pixel, CLS and patch space.

    .. code-block:: python

        figure_distances(retrieval[retrieval["smoke"]])
    """
    fig, axes = _canvas(1, 3, width=3.6, height=2.9)
    for ax, name in zip(axes[0], SPACES, strict=True):
        p = "" if name == "pixel" else f"{name}_"
        for arm, color in zip(ARMS, ("tab:blue", "tab:orange"), strict=True):
            g = retrieval[retrieval["arm"] == arm]
            ax.hist(g[f"{p}own_distance"], bins=30, alpha=0.5, color=color, label=f"{arm} own")
        ax.hist(retrieval[f"{p}rival_distance"], bins=30, histtype="step", color="k", label="nearest rival")
        ax.set_xlabel(f"{name} distance")
        ax.legend(fontsize=6)
    fig.suptitle("Physical vs noise-only view distance (smoke queries; rivals include the 21 V1 specimens)")
    return fig


def figure_survival(summary: pd.DataFrame) -> Figure:
    """A7 peak survival under a changed thermal field by provisional strength bin, one line per nominal α.

    .. code-block:: python

        figure_survival(survival_summary(peaks, edges))
    """
    order = {"weak": 0, "middle": 1, "strong": 2}
    fig, axes = _canvas(1, 3, width=3.3, height=2.8)
    for ax, (slot, role) in zip(axes[0], QUARTET[1:], strict=True):
        g = summary[summary["slot"] == slot]
        for alpha, h in g.groupby("nominal_alpha_mrad"):
            h = h.sort_values("strength_bin", key=lambda b: b.map(order))
            ax.plot(h["strength_bin"], h["survival"], marker="o", label=f"{alpha} mrad")
        ax.set_ylim(0, 1.02)
        ax.set_title(f"field {slot} vs field 0 ({role} slot)", fontsize=8)
        ax.set_ylabel("fraction of field-0 peaks matched")
        ax.legend(fontsize=7)
    fig.suptitle("Peak survival under a changed field (targets at the nominal α), by strength and angle")
    return fig


def figure_coverage(coverage: pd.DataFrame) -> Figure:
    """Families, orientations and stacks of every planned set.

    .. code-block:: python

        figure_coverage(coverage)
    """
    fig, axes = _canvas(1, 3, width=3.6, height=3.2)
    for ax, column in zip(axes[0], ("families", "orientations", "stacks"), strict=True):
        ax.barh(coverage["set"], coverage[column], color="tab:blue")
        ax.set_xlabel(column)
        ax.invert_yaxis()
        for y, v in enumerate(coverage[column]):
            ax.text(v, y, f" {v}", va="center", fontsize=7)
    fig.suptitle("Cohort coverage (each set: alpha 1/2/4 mrad, all three depth bands)")
    return fig


def save_figure(fig: Figure, path: Path, roots: V2Roots) -> str:
    """Save a figure as PNG to a guarded V2 path; return the path.

    .. code-block:: python

        save_figure(fig, out / "figures" / "coverage.png", roots)
    """
    target = roots.guard(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(target, dpi=110)
    return str(target)


# ---------------------------------------------------------------------------------------------------------------------
# prepare_probes
# ---------------------------------------------------------------------------------------------------------------------


def run_prepare_probes(config: Path | str) -> dict[str, Any]:
    """The ``prepare_probes`` action: smoke labels, fingerprints, every smoke check, smoke-rate costs and V2-03B.

    .. code-block:: python

        run_prepare_probes("configs/pilot_v2.yaml")["checks"]
    """
    started = time.perf_counter()
    cfg = load_v2_config(config)
    roots = v2_roots(cfg)
    v1, s = cohort.v1_config(cfg), cfg["data_plan"]["smoke"]
    stage = roots.stage_dir(STAGE)
    out, figures = stage / "smoke", stage / "smoke" / "figures"
    revised, files = verified_cohort(cfg, roots)
    plan = json.loads((stage / "stage.json").read_text())
    a_plan = next(c for c in plan["checks"] if c["id"] == "V2-03A")
    root = smoke_root(cfg, roots)
    manifest, job = load_smoke_manifest(root)
    structures = pd.DataFrame(job["structures"])
    depths = [int(d) for d in s["depths_A"]]
    bands = v1["cohort"]["depth_bands_A"]
    smoke_uuids = set(manifest["uuid"])

    # Digests, registration and labels.
    digests = digest_checks(manifest, structures)
    reg = registration(manifest)
    label_s = label_rate(manifest)
    cache_file = cache_path(roots.guard(roots.data / "labels" / "a7"))
    with LabelCache.open(cache_file) as cache:
        frames, strengths = training_frames(manifest, cache)
        weight = measure_training_mass(frames, cache)
        pairs, peaks = field_survival(manifest, cache, depths, float(s["match_radius_px"]))
        eligibility = effective_alpha_eligibility(manifest, cache, depths)
        cache_summary = cache.summary()
    edges = [float(e) for e in np.quantile(strengths, [1 / 3, 2 / 3])]
    survival = survival_summary(peaks, edges)
    panels = panel_ids(frames, bands, s["version"], int(s["seed"]))

    # Provisional training-only fingerprints, written once under the V2 data root.
    fingerprints = roots.data / "labels" / "smoke" / s["version"]
    frames_sha = write_once(fingerprints / "frames.csv", frames, roots)
    target = {"version": s["version"], "scope": "smoke training frames only (provisional; bulk re-run)",
              "target_weight": weight, "strength_bins": {"I_G_edges": edges, "names": ["weak", "middle", "strong"],
                                                         "rule": "terciles of accepted training-frame I_G"},
              "panels": panels.to_dict("records"), "frames_csv_sha256": frames_sha,
              "a7_cache": {k: cache_summary[k] for k in ("path", "identity_key")}}
    target_sha = orient.write_once_text(roots.guard(fingerprints / "target_weight.json"),
                                        json.dumps(clean(target), indent=2, sort_keys=True, allow_nan=False) + "\n")
    for name in ("frames.csv", "target_weight.json"):
        os.chmod(fingerprints / name, 0o444)

    # Views: V1's samplers on the smoke plus the 21 V1 training quartets as rivals; moments; hardness.
    zone_uuid = manifest.loc[manifest["pool_kind"] == "zone", "uuid"].min()
    example = (str(zone_uuid), 2, 260)
    st = smoke_settings(cfg, v1, example)
    v1_train = load_training_manifest(v1)
    # Read rates before anything reads the V1 archive stacks on this node: theirs are first reads from the file system;
    # the just-written smoke stacks come from the page cache.
    io = {"first_read": read_rates(v1_train), "smoke_written": read_rates(manifest)}
    combined = pd.concat([v1_train, manifest], ignore_index=True)
    stack_cache = StackCache(st.cache_bytes)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder, _ = build_backbone(v1["backbone"], device)
    view_records, retrieval, examples = pair_hardness(combined, st, stack_cache, encoder, device,
                                                      int(s["encoder_batch"]), example)
    retrieval["smoke"] = retrieval["uuid"].isin(smoke_uuids)
    view_records["smoke"] = view_records["uuid"].isin(smoke_uuids)
    smoke_queries = retrieval[retrieval["smoke"]]
    summary = input_space_summary(smoke_queries)
    hardness = hardness_summary(smoke_queries)
    moments = count_moments(manifest, st, stack_cache)
    saturation = (view_records[view_records["smoke"]].groupby(["arm", "alpha", "role"])
                  .agg(views=("view_id", "size"), clipped_px_mean=("clipped_px", "mean"),
                       clipped_px_max=("clipped_px", "max"), zero_px_mean=("zero_px", "mean"),
                       zero_px_min=("zero_px", "min")).reset_index())
    distinct = orientation_distances(manifest, depths)

    # The smoke checks: PASS/FAIL rows decide V2-03B; RECORDED rows are reported.
    level = summary[summary["level"] == "slot"]
    physical = level[level["arm"] == "physical_fixed"]
    ratio = hardness[hardness["arm"] == "physical_fixed"].set_index(["slot", "space"])["ratio_median"]
    hardness_text = "; ".join(f"slot {k}: " + "/".join(f"{ratio[(k, sp)]:.2f}" for sp in SPACES) for k in (1, 2, 3))
    rows = [
        ("field and target digests", "pass", "all digest checks", int(digests["passed"].sum()),
         len(digests), bool(digests["passed"].all())),
        ("coordinate registration (q0 128/128, q step 0.02, probe centroid <= 0.5 px, probe sum)", "pass", len(reg),
         int(reg["passed"].sum()), None, bool(reg["passed"].all())),
        ("V1 sampler rules: every realized batch of both arms passed the trainer boundary (certificates incl.)",
         "pass", len(view_records), len(view_records), None, True),
        ("dose moments within 5 SE in every lambda bin", "pass", len(moments), int(moments["passed"].sum()), None,
         bool(moments["passed"].all())),
        ("physical own distance > Poisson-only own distance (noise ratio > 1, per slot)", "pass", 3,
         int((physical["noise_ratio"] > 1).sum()), None, bool((physical["noise_ratio"] > 1).all())),
        ("same-specimen retrieval at V1's noise-study bar (hit >= 0.95, rival/own p10 >= 1.05), per arm and slot",
         "pass", len(level), int(level["meets_noise_study"].sum()), None, bool(level["meets_noise_study"].all())),
        ("A7 eligibility at the effective angle: only annulus centers change, kept centers identical", "pass",
         len(eligibility), int(eligibility["passed"].sum()), None, bool(eligibility["passed"].all())),
        ("provisional training-only target weight", "pass", f"{75 * len(smoke_uuids)} frames",
         f"{len(frames)} frames, pos_weight {weight['pos_weight']:.1f}, {weight['empty_frames']} empty", None,
         len(frames) == 75 * len(smoke_uuids) and math.isfinite(weight["pos_weight"]) and weight["pos_weight"] > 0),
        ("saturation and zeros of realized smoke views", "recorded", "",
         (f"clipped px max {int(saturation['clipped_px_max'].max())}, "
          f"zero px mean {saturation['zero_px_mean'].mean():.0f}"), None, True),
        ("pair hardness (rival/own median, physical) pixel / CLS / patch", "recorded", "", hardness_text, None, True),
        ("peak survival under a changed field (all peaks, by slot)", "recorded", "",
         "; ".join(f"slot {k}: {g['survived'].mean():.3f}" for k, g in peaks.groupby("slot")), None, True),
        ("orientation distinctness: median window RMS between orientations vs physical own pixel distance",
         "recorded", "", f"{distinct['window_rms'].median():.4f} vs {physical['own_median'].median():.4f}", None,
         True),
    ]
    checks = pd.DataFrame([{"check": c, "kind": kind, "expected": e, "observed": o, "of": n, "passed": p}
                           for c, kind, e, o, n, p in rows])
    b_ok = bool(checks.loc[checks["kind"] == "pass", "passed"].all())

    # Costs at V1 and smoke-measured rates.
    design = dataplan.design_counts(revised["families"], plan["orientation_plan"]["families"],
                                    plan["orientation_plan"]["zone_axes_selected"])
    v1_rates = dataplan.evidence_rates(cfg)
    g = job["rates"]
    overhead_h = max(job["timing"]["wall_s"] - job["timing"]["generation_s"], 0.0) / 3600
    smoke_rates = v1_rates | {"basis": "smoke", "potential_s": g["potential_s"], "stack_s": g["stack_s"],
                              "stack_bytes": g["stack_bytes"], "label_s": label_s, "structure_s": g["structure_s"],
                              "stack_read_s": io["first_read"]["stack_read_s"],
                              "plane_read_s": io["first_read"]["plane_read_s"],
                              "job_overhead_h": overhead_h}
    patch = float(cfg["planning"]["assumptions"]["patch_cost_factor"])
    costs = pd.concat([dataplan.generation_costs(design, r) for r in (v1_rates, smoke_rates)], ignore_index=True)
    matrix = pd.concat([dataplan.run_matrix(cfg, design, dataplan.planning_rates(cfg, r), patch)
                        for r in (v1_rates, smoke_rates)],
                       ignore_index=True)

    tables = {"smoke_checks": checks, "digests": digests, "registration": reg, "frames": frames,
              "field_pairs": pairs, "peak_survival": survival, "eligibility_effective_alpha": eligibility,
              "subset_views": view_records, "retrieval": retrieval, "input_space_summary": summary,
              "hardness": hardness, "count_moments": moments, "saturation": saturation,
              "orientation_distances": distinct, "panels": panels}
    written = {name: write_csv(out / f"{name}.csv", t, roots) for name, t in tables.items()}
    np.savez_compressed(roots.guard(out / "quartet_examples.npz"),
                        **{f"{arm}_windows": np.asarray(ex["windows"]) for arm, ex in examples.items()},
                        **{f"{arm}_roles": np.array(ex["roles"]) for arm, ex in examples.items()})
    write_csv(stage / "generation_costs.csv", costs, roots)
    write_csv(stage / "run_matrix.csv", matrix, roots)
    coverage = pd.read_csv(stage / "cohort_coverage.csv")
    example_view = manifest[manifest["uuid"] == example[0]].iloc[0]
    figs = {"a7_overlays": figure_overlays(manifest, cache_file, 2, depths),
            "quartets": figure_quartets(examples, f"{example_view['pretty_formula']} {example_view['orientation']}, "
                                                  f"{example[1]} mrad, {example[2]} Å"),
            "orientations": figure_orientations(manifest, 2, depths), "dose_moments": figure_moments(moments),
            "view_distances": figure_distances(smoke_queries), "peak_survival": figure_survival(survival),
            "coverage": figure_coverage(coverage)}
    figure_paths = [save_figure(f, figures / f"{name}.png", roots) for name, f in figs.items()]

    totals = {basis: c[c["scope"] == "total"].set_index("unit")["quantity"].to_dict()
              for basis, c in costs.groupby("rates")}
    a_row = CheckRow(a_plan["id"], a_plan["status"], a_plan["expected"], a_plan["observed"], a_plan["inputs"],
                     a_plan["evidence"], f"carried from plan_data ({plan['written_utc']}); frozen files re-verified in "
                                         f"this run: {', '.join(f'{k} {v['sha256'][:12]}' for k, v in files.items())}")
    passed = int(checks.loc[checks["kind"] == "pass", "passed"].sum())
    b_row = CheckRow(
        "V2-03B", "PASS" if b_ok else "FAIL",
        "every smoke check passes (training-only smoke scope); the run matrix costed with smoke-measured rates; bulk "
        "generation deferred and V2-03B re-run on the bulk data",
        f"{passed}/{int((checks['kind'] == 'pass').sum())} smoke checks pass on {len(smoke_uuids)} pools "
        f"({job['manifest']['stacks']} stacks, {job['manifest']['rows']} views); smoke rates: potential "
        f"{g['potential_s']:.2f} s, stack {g['stack_s']:.3f} s, label {label_s:.3f} s, first read: stack "
        f"{io['first_read']['stack_read_s'] * 1e3:.1f} ms, plane {io['first_read']['plane_read_s'] * 1e3:.1f} ms; "
        f"generation at smoke rates {totals['smoke'].get('GPU-h', 0):.2f} GPU-h, "
        f"{totals['smoke'].get('GB', 0):.1f} GB; run matrix "
        f"{matrix[matrix['rates'] == 'smoke']['total_gpu_h'].sum():.1f} GPU-h",
        {"manifest_sha256": job["manifest"]["sha256"], "frames_csv_sha256": frames_sha,
         "target_weight_sha256": target_sha, "a7_identity_key": cache_summary["identity_key"],
         "weights_sha256": v1["backbone"]["weights_sha256"],
         "generate_device": job["device_name"]},
        [str(out / "smoke_checks.csv"), str(stage / "generation_costs.csv"), str(stage / "run_matrix.csv"),
         str(fingerprints / "target_weight.json"), *figure_paths], BULK_DEFERRED)
    extra = {key: value for key, value in plan.items() if key not in ("stage", "title", "written_utc", "summary",
                                                                      "checks", "smoke")}
    extra["smoke"] = {
        "version": s["version"], "manifest": job["manifest"], "generate": {"timing": job["timing"],
                                                                          "rates": job["rates"],
                                                                          "device": job["device_name"]},
        "pools": job["pools"], "structures": job["structures"], "checks": checks.to_dict("records"),
        "target_fingerprints": {"frames_csv": {"path": str(fingerprints / "frames.csv"), "sha256": frames_sha},
                                "target_weight": {"path": str(fingerprints / "target_weight.json"),
                                                  "sha256": target_sha},
                                "pos_weight": weight["pos_weight"], "strength_edges": edges},
        "rates": {"v1": {k_: v for k_, v in v1_rates.items() if k_ != "sources"},
                  "smoke": {k_: v for k_, v in smoke_rates.items() if k_ != "sources"}},
        "costs_totals": totals, "io": io, "tables": written,
        "prepare_wall_s": time.perf_counter() - started, "host": platform.node(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
    }
    extra["next"] = ("verify the job snapshot (verify_stage03_smoke.py); then the Stage 4 patch-loss pilot on the 21 "
                     "cached V1 families, then bulk generation and the V2-03B re-run on the bulk data")
    write_stage(roots, STAGE, TITLE, [a_row, b_row], extra)
    print(checks[["check", "kind", "observed", "passed"]].to_string(index=False), flush=True)
    return {"checks": {a_row.id: a_row.status, b_row.id: b_row.status}, "smoke_checks": int(passed),
            "wall_s": time.perf_counter() - started}
