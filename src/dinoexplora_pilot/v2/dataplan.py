"""V2 Stage 3 plan (``plan_data``, CPU): revised cohort v2-cohort-v2, orientation plan, coverage, costs and run matrix.

- **Revised cohort.** The frozen v2-cohort-v1 family table (Stage 0) is re-assigned with :func:`cohort.assign_roles`
  and v2-cohort-v1's own ranks and representatives. The one change is Iman's exclusion: a family with any member in
  17_DINOexplora's training split is no longer eligible for a fresh holdout. Every changed family is listed with the
  reason (excluded holdout, its replacement, a knock-on training-expansion swap).
- **Orientation plan.** For each family of the orientation experiment, the parent's unit cell must reproduce its
  corrected XYZ byte for byte; zone axes are then taken in keyed order until ``extra_orientations`` distinct ones
  build and pass (:mod:`dinoexplora_pilot.v2.orient`).
- **Costs.** Generation, I/O, feature caches, SSL, fresh head fits, bootstrap and exports are priced separately from
  named rates: V1/Stage 2 measurements in ``plan_data``, smoke measurements after the smoke.

.. code-block:: python

    base = load_base(cfg)
    families, strata = revise_roles(cfg, base["families"])
    diff = role_diff(base["families"], families)
"""

import hashlib
import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dinoexplora_pilot.audit import sha256_file
from dinoexplora_pilot.v2 import cohort, orient
from dinoexplora_pilot.v2.common import keyed_rank

FRESH = ("fresh_test", "fresh_validation")
V1_ROLES = ("v1_train", "v1_validation", "v1_test_retired")
LINK_COLUMNS = {"pretty_formula": "pretty_formula", "mat_id": "mat_id", "xyz_sha256": "xyz_sha256",
                "composition": "composition", "parent_uuid": "parent_uuid", "aliases": "alias"}
# Catalog columns a generated specimen or orientation must carry (V1 cohort.recipe without the rotation type).
RECIPE_COLUMNS = ("E0", "probeDefocus", "numFP", "sliceThickness", "numSlices", "cell_size", "no_pixels")


# ---------------------------------------------------------------------------------------------------------------------
# Revised cohort
# ---------------------------------------------------------------------------------------------------------------------


def load_base(cfg: Mapping[str, Any]) -> dict[str, pd.DataFrame]:
    """The frozen v2-cohort-v1 families, entities and roles, after checking each file's SHA-256 against the config.

    Raises
    ------
    ValueError
        If a frozen file's bytes differ from the Stage 0 digest.

    .. code-block:: python

        base = load_base(cfg)
        base["families"].set_index("family_id")["holdout_rank"]
    """
    out = {}
    for name, entry in cfg["cohort_v2"]["base_files"].items():
        digest = sha256_file(entry["path"])
        if digest != entry["sha256"]:
            raise ValueError(f"{entry['path']}: SHA-256 {digest[:12]} differs from the Stage 0 freeze "
                             f"{entry['sha256'][:12]}")
        out[name] = pd.read_csv(entry["path"], keep_default_na=False, dtype=str)
    families = out["families"]
    for column in ("eligible", "fresh_eligible", "expansion_eligible"):
        families[column] = families[column].map({"True": True, "False": False})
    for column in ("specimens", "orientations"):
        families[column] = families[column].astype(int)
    out["entities"]["eligible"] = out["entities"]["eligible"].map({"True": True, "False": False})
    return out


def registry_links(entities: pd.DataFrame, keys: Sequence[str]) -> pd.DataFrame:
    """``(entity, key, value)`` links of the frozen entity table, as Stage 0 built them (lists split on ``;``).

    .. code-block:: python

        links = registry_links(base["entities"], cfg["cohort"]["family_keys"])
    """
    parts = []
    for column, key in LINK_COLUMNS.items():
        values = entities[column].str.split(";") if column in ("parent_uuid", "aliases") else entities[column]
        part = pd.DataFrame({"entity": entities["entity"], "value": values}).explode("value")
        parts.append(part.assign(key=key))
    links = pd.concat(parts, ignore_index=True)
    links = links[(links["value"].astype(str) != "") & links["key"].isin(keys)]
    return links.astype({"value": str}).reset_index(drop=True)[["entity", "value", "key"]]


def frozen_registry(cfg: Mapping[str, Any], entities: pd.DataFrame) -> cohort.Registry:
    """A :class:`cohort.Registry` of the frozen entities and their links (no catalog read, no usage scan).

    .. code-block:: python

        registry = frozen_registry(cfg, base["entities"])
    """
    return cohort.Registry(entities, pd.DataFrame(), pd.DataFrame(),
                           registry_links(entities, cfg["cohort"]["family_keys"]), {})


def revise_roles(cfg: Mapping[str, Any], base: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """v2-cohort-v2 roles: v2-cohort-v1's ranks and representatives, with 17_DINOexplora training families made
    ineligible for a fresh holdout.

    Returns the family table (``prior_17_train``, ``fresh_eligible_base`` and the new ``fresh_eligible``, ``role``)
    and one row per crystal system with its counts.

    .. code-block:: python

        families, strata = revise_roles(cfg, base["families"])
    """
    excluded = str(cfg["cohort_v2"]["exclude_from_fresh_17_split"])
    fam = base.drop(columns="role").copy()
    fam["prior_17_train"] = fam["prior_17_split"].map(lambda s: excluded in str(s).split(","))
    fam["fresh_eligible_base"] = fam["fresh_eligible"]
    fam["fresh_eligible"] = fam["fresh_eligible"] & ~fam["prior_17_train"]
    families, strata = cohort.assign_roles(cfg, fam)
    base_counts = base[base["fresh_eligible"]].groupby("stratum").size()
    strata.insert(2, "fresh_eligible_base", strata["system"].map(base_counts).fillna(0).astype(int))
    return families, strata


def role_diff(base: pd.DataFrame, revised: pd.DataFrame) -> pd.DataFrame:
    """Every family with its v2-cohort-v1 and v2-cohort-v2 role, and why a changed role changed.

    .. code-block:: python

        diff = role_diff(base["families"], families)
        diff[diff["changed"]]
    """
    old = base.set_index("family_id")["role"]
    new = revised.set_index("family_id")
    rows = []
    for family, row in new.iterrows():
        before, after = old[family], row["role"]
        if before == after:
            reason = ""
        elif before in FRESH and row["prior_17_train"]:
            reason = f"excluded from the fresh holdouts: a member is in 17_DINOexplora's training split; now {after}"
        elif after in FRESH and before in FRESH:
            reason = "moved between fresh roles by v2-cohort-v1 holdout rank"
        elif after in FRESH:
            reason = "replacement fresh holdout: next eligible family by v2-cohort-v1 holdout rank"
        elif after == "train_expansion":
            reason = "knock-on: next expansion-eligible family by v2-cohort-v1 expansion rank"
        elif before == "train_expansion":
            reason = f"knock-on: displaced from the training expansion by a better-ranked released family; now {after}"
        else:
            reason = "other"
        rows.append({"family_id": family, "stratum": row["stratum"], "formulas": row["formulas"],
                     "prior_17_split": row["prior_17_split"], "dev_usage": row["dev_usage"],
                     "role_v2-cohort-v1": before, "role_v2-cohort-v2": after, "changed": before != after,
                     "reason": reason, "holdout_rank": row["holdout_rank"], "expansion_rank": row["expansion_rank"]})
    table = pd.DataFrame(rows)
    return table.sort_values(["changed", "stratum", "role_v2-cohort-v2", "family_id"],
                             ascending=[False, True, True, True]).reset_index(drop=True)


def cohort_checks(cfg: Mapping[str, Any], base: Mapping[str, pd.DataFrame], families: pd.DataFrame,
                  intersections: pd.DataFrame, digests: Mapping[str, Any], diff: pd.DataFrame,
                  membership: Mapping[str, str]) -> list[dict[str, Any]]:
    """The V2-03A cohort ledger: exclusion, disjointness, V1 roles, subset, counts and membership.

    ``membership`` maps every entity to the family recomputed from the frozen links (it must equal the frozen
    ``family_id``).

    .. code-block:: python

        checks = cohort_checks(cfg, base, families, intersections, digests, diff, membership)
    """
    want = {k: int(v) for k, v in cfg["cohort"]["per_system"].items()}
    systems = cfg["cohort"]["systems"]
    counts = families["role"].value_counts()
    fresh = families[families["role"].isin(FRESH)]
    old = base["families"].set_index("family_id")["role"]
    new = families.set_index("family_id")["role"]
    ssl = set(new[new == "v1_train"].index)
    training = set(new[new.isin(["v1_train", "train_expansion"])].index)
    per_system = families.groupby(["stratum", "role"]).size().unstack(fill_value=0)
    out = []

    def check(name: str, expected: Any, observed: Any, passed: bool | None = None) -> None:
        out.append({"check": name, "expected": expected, "observed": observed,
                    "passed": bool(expected == observed if passed is None else passed)})

    check("fresh holdout families with a member in 17_DINOexplora's training split", 0,
          int(fresh["prior_17_train"].sum()))
    check("fresh holdouts with prior use, a V1 role or no eligible member (as Stage 0)", 0,
          int(((fresh["dev_usage"] != "") | (fresh["v1_role"] != "") | ~fresh["eligible"]).sum()))
    check("key values shared between role groups (training, development selection, fresh validation, fresh test, "
          "retired V1 test)", 0, int(intersections["shared"].sum()))
    check("V1 roles identical to v2-cohort-v1, family by family", 0,
          int(sum((old[f] in V1_ROLES or new[f] in V1_ROLES) and old[f] != new[f] for f in new.index)))
    check("V1 roles: train / validation / retired test families", [21, 7, 14],
          [int(counts.get(r, 0)) for r in V1_ROLES])
    check("the 21 V1 SSL families are a strict subset of the training families", [21, 63],
          [len(ssl), len(training)], passed=ssl < training and len(ssl) == 21)
    check("role counts: fresh_test / fresh_validation / train_expansion",
          [want[r] * len(systems) for r in cohort.NEW_ROLES],
          [int(counts.get(r, 0)) for r in cohort.NEW_ROLES])
    observed = {s: [int(per_system.loc[s].get(r, 0)) if s in per_system.index else 0 for r in cohort.NEW_ROLES]
                for s in systems}
    check("per-system counts fresh_test / fresh_validation / train_expansion = 4 / 2 / 6 (or a documented shortfall)",
          {s: [want[r] for r in cohort.NEW_ROLES] for s in systems}, observed)
    check("entity membership unchanged (members SHA-256 = Stage 0)", cfg["cohort_v2"]["members_sha256"],
          digests["members_sha256"])
    frozen = base["entities"].set_index("entity")["family_id"]
    check("families recomputed from the frozen links = frozen family IDs", len(frozen),
          int(sum(membership.get(e) == f for e, f in frozen.items())))
    unexplained = diff[diff["changed"] & diff["reason"].isin(["", "other"])]
    check("every changed role is an excluded holdout, a replacement or a knock-on swap", 0, len(unexplained))
    check("families whose v2-cohort-v1 fresh role was excluded (Stage 0: 31 of 42)", 31,
          int((diff["reason"].str.startswith("excluded")).sum()))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Orientation plan
# ---------------------------------------------------------------------------------------------------------------------


def recipe_ok(rows: pd.DataFrame, recipe: Mapping[str, Any], alphas: Sequence[int]) -> bool:
    """One catalog row per nominal α, each carrying the V1 recipe values (rotation type excluded).

    .. code-block:: python

        recipe_ok(orient.legacy_rows(root, uuid), v1["cohort"]["recipe"], [1, 2, 4])
    """
    if rows.empty or sorted(rows["probeSemiangle"].astype(int)) != sorted(int(a) for a in alphas):
        return False
    for column in RECIPE_COLUMNS:
        expected = recipe[column]
        for value in rows[column]:
            value = list(value) if isinstance(value, list | tuple | np.ndarray) else value
            if value != expected:
                return False
    return True


def zone_candidates(entities: pd.DataFrame, parent: str) -> pd.DataFrame:
    """Catalogued zone orientations whose only parent is ``parent``, with their ``[u v w]``.

    .. code-block:: python

        zones = zone_candidates(base["entities"], representative)
    """
    zones = entities[(entities["kind"] == "orientation") & (entities["rotation_type"] == "zone")
                     & (entities["parent_uuid"] == parent)].copy()
    zones["uvw_list"] = zones["uvw"].map(lambda s: [int(v) for v in s.split(",")])
    return zones


def plan_orientations(cell: orient.UnitCell, zones: pd.DataFrame, k: int, parent_atoms: int, *, version: str,
                      seed: int, distinct_deg: float, density_tol: float, recipe: Mapping[str, Any],
                      alphas: Sequence[int], rotated_root: Path | str) -> tuple[list[dict[str, Any]],
                                                                                   list[orient.Oriented]]:
    """Choose up to ``k`` zone orientations of one verified parent, in keyed order, and record every candidate tried.

    A candidate is skipped when it has no legacy simulation rows with the recipe at every α, is within
    ``distinct_deg`` of the parent's beam direction or of an already chosen orientation under the lattice metric
    symmetry, or fails :func:`orient.orientation_passed`.

    Returns the candidate records (``status`` = selected or the reason) and the built orientations chosen.

    .. code-block:: python

        records, built = plan_orientations(cell, zones, 2, 125857, version="v2-cohort-v2", seed=0, ...)
    """
    group = orient.metric_symmetries(cell.lattice)
    zones = zones.assign(rank=[keyed_rank(version, seed, "orientation", u) for u in zones["entity"]])
    chosen: list[tuple[list[int], np.ndarray]] = []
    records, built = [], []
    for row in zones.sort_values("rank").itertuples():
        uvw = row.uvw_list
        record = {"parent_uuid": cell.uuid, "orientation_uuid": row.entity, "uvw": ",".join(map(str, uvw)),
                  "rank": row.rank, "family_id": row.family_id}
        if len(chosen) >= k:
            records.append(record | {"status": "not needed"})
            continue
        if not recipe_ok(orient.legacy_rows(rotated_root, row.entity), recipe, alphas):
            records.append(record | {"status": "no legacy simulation rows with the recipe at every alpha"})
            continue
        to_parent = orient.closest_equivalent_deg(uvw, np.array([0.0, 0.0, 1.0]), cell.lattice, group)
        to_chosen = [orient.closest_equivalent_deg(uvw, d, cell.lattice, group) for _, d in chosen]
        record |= {"angle_to_parent_deg": to_parent,
                   "angle_to_chosen_deg": min(to_chosen) if to_chosen else None}
        if to_parent < distinct_deg or (to_chosen and min(to_chosen) < distinct_deg):
            records.append(record | {"status": "same orientation as the parent or a chosen one (metric symmetry)"})
            continue
        start = time.perf_counter()
        candidate = orient.build_orientation(cell, uvw, parent_atoms)
        record["build_s"] = time.perf_counter() - start
        facts = {k_: v for k_, v in candidate.facts.items() if k_ not in ("rotation", "lattice_rows_A", "uvw")}
        if not orient.orientation_passed(candidate.facts, density_tol):
            records.append(record | facts | {"status": "build failed the structural checks"})
            continue
        chosen.append((uvw, np.asarray(uvw, dtype=float) @ cell.lattice))
        built.append(candidate)
        records.append(record | facts | {"status": "selected"})
    return records, built


def parent_cell(manifest_row: Mapping[str, Any], legacy_root: Path | str) -> tuple[orient.UnitCell, bool]:
    """The parent's unit cell and whether it reproduces the parent's corrected XYZ byte for byte.

    .. code-block:: python

        cell, verified = parent_cell(xyz_manifest.loc[uuid], cfg["data_plan"]["orientation"]["legacy_root"])
    """
    shard = Path(legacy_root) / "unrotated" / str(manifest_row["shard"])
    cell = orient.read_unit_cell(shard, str(manifest_row["uuid"]), int(manifest_row["anchor_atom"]),
                                 int(manifest_row["anchor_site"]))
    text = orient.parent_text(cell)
    return cell, hashlib.sha256(text.encode()).hexdigest() == manifest_row["xyz_sha256"]


def orientation_plan(cfg: Mapping[str, Any], families: pd.DataFrame, entities: pd.DataFrame, parents: Sequence[str],
                     k: int, xyz_manifest: pd.DataFrame, log: Callable[[str], None] = print
                     ) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, tuple[orient.UnitCell, list[orient.Oriented]]]]:
    """Verified parents and chosen zone orientations for the given families (one row per parent and per candidate).

    Returns the parent table (cell digest, byte reproduction, metric symmetries, chosen count), the candidate table
    and each parent's unit cell with its built orientations (in selection order).

    .. code-block:: python

        parents_t, candidates, built = orientation_plan(cfg, families, entities, reps, 2, xyz_manifest)
    """
    o, v1 = cfg["data_plan"]["orientation"], cohort.v1_config(cfg)
    manifest = xyz_manifest.set_index("uuid", drop=False)
    family_of = families.set_index("representative")["family_id"]
    parent_rows, candidates, built = [], [], {}
    for parent in parents:
        start = time.perf_counter()
        entry = manifest.loc[parent]
        cell, verified = parent_cell(entry, o["legacy_root"])
        zones = zone_candidates(entities, parent)
        records, chosen = ([], []) if not verified else plan_orientations(
            cell, zones, k, int(entry["atoms"]), version=cfg["cohort_v2"]["version"], seed=int(o["seed"]),
            distinct_deg=float(o["distinct_deg"]), density_tol=float(o["density_tol"]), recipe=v1["cohort"]["recipe"],
            alphas=v1["cohort"]["alphas_mrad"], rotated_root=o["rotated_root"])
        built[parent] = (cell, chosen)
        candidates += records
        parent_rows.append({"family_id": family_of.get(parent, ""), "parent_uuid": parent,
                            "mat_id": entry["mat_id"], "parent_xyz_sha256": entry["xyz_sha256"],
                            "parent_atoms": int(entry["atoms"]), "cell_sha256": cell.digest(),
                            "cell_sites": len(cell.numbers), "parent_reproduced": verified,
                            "metric_symmetries": len(orient.metric_symmetries(cell.lattice)),
                            "zone_candidates": len(zones), "selected": len(chosen), "wanted": k,
                            "shortfall": k - len(chosen), "seconds": time.perf_counter() - start})
        log(f"orientation plan {parent[:8]}: parent reproduced {verified}, {len(chosen)}/{k} zone axes "
            f"({time.perf_counter() - start:.1f} s)")
    return pd.DataFrame(parent_rows), pd.DataFrame(candidates), built


# ---------------------------------------------------------------------------------------------------------------------
# Coverage
# ---------------------------------------------------------------------------------------------------------------------


def coverage(sets: Mapping[str, Mapping[str, Any]], alphas: Sequence[int], depths: Sequence[int],
             bands: Mapping[str, Sequence[int]]) -> pd.DataFrame:
    """Distinct families, structures, orientations, positions, fields, exposures and views of each planned set.

    Each set gives ``families``, ``structures``, ``orientations`` (pools), ``fields_per_pool``, ``clean_views_per_
    exposure`` (5 for a physical quartet, 1 for a nominal-only set), ``status``, ``description`` and optionally
    ``by_system`` (families per crystal system). One probe position per pool; exposures = pools x alphas x depths.

    .. code-block:: python

        coverage({"ssl_21": {"families": 21, "structures": 21, "orientations": 21, ...}}, [1, 2, 4], depths, bands)
    """
    covered = [name for name, (lo, hi) in bands.items() if any(lo <= d <= hi for d in depths)]
    rows = []
    for name, s in sets.items():
        pools = int(s["orientations"])
        exposures = pools * len(alphas) * len(depths)
        rows.append({"set": name, "status": s["status"], "families": int(s["families"]),
                     "structures": int(s["structures"]), "orientations": pools, "positions": pools,
                     "fields": pools * int(s["fields_per_pool"]), "exposures": exposures,
                     "clean_views_physical": exposures * int(s["clean_views_per_exposure"]),
                     "clean_views_poisson": exposures if s["clean_views_per_exposure"] > 1 else 0,
                     "realized_views_per_epoch": exposures * 4 if s["clean_views_per_exposure"] > 1 else 0,
                     "stacks": pools * len(alphas) * int(s["clean_views_per_exposure"]),
                     "alphas_mrad": ",".join(map(str, alphas)), "depth_bands": ",".join(covered),
                     "by_system": s.get("by_system", ""), "description": s["description"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# Rates, generation costs and the run matrix
# ---------------------------------------------------------------------------------------------------------------------


def evidence_rates(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Measured rates from verified evidence: Stage 0's V1 rates and Stage 2's readout costs.

    .. code-block:: python

        rates = evidence_rates(cfg)
        rates["potential_s"], rates["head_update_s"]
    """
    plan = json.loads((Path(cfg["data_plan"]["stage0_verified"]) / "cohort_plan.json").read_text())
    m = plan["measured_rates"]
    budget = pd.read_csv(Path(cfg["data_plan"]["stage2_verified"]) / "design" / "budget_measurements.csv")
    value = budget.set_index("item")["value"]
    readout = "affine_b02"
    v1 = cohort.v1_config(cfg)
    clean = (Path(v1["paths"]["pilot"]) / "clean" / "manifest.parquet")
    return {
        "basis": "v1",
        "potential_s": m["generation"]["potential_s"], "stack_s": m["generation"]["stack_s"],
        "stack_bytes": m["generation"]["stack_bytes"], "label_s": m["label_s"], "ssl_step_s": m["ssl_step_s"],
        "input_s": m["input_s"], "feature_s_4blocks": float(value["feature forward (4 blocks, tf32)"]),
        "cache_bytes_per_frame_block": float(value["feature cache per encoder (4 blocks, float32)"]) * 1e9 / 2100 / 4,
        "head_update_s": float(value[f"head update: {readout}"]),
        "scoring_s_per_decode": float(value[f"scoring: {readout}"]) / (2100 + 3 * 525),
        "checkpoint_bytes": m["checkpoint_bytes"], "snapshot_bytes": m["snapshot_bytes"],
        "export_bytes_per_frame": m["export_bytes_per_frame"],
        "meas_bytes_per_stack": 256 * 256 * 25 * 4,
        "structure_s": None, "stack_read_s": None, "plane_read_s": None, "job_overhead_h": 0.5,
        "sources": {"generation, labels, ssl, checkpoint, exports": str(Path(cfg["data_plan"]["stage0_verified"])
                                                                         / "cohort_plan.json"),
                    "features, head, scoring": str(Path(cfg["data_plan"]["stage2_verified"]) / "design"
                                                   / "budget_measurements.csv"),
                    "V1 clean manifest": str(clean),
                    "job overhead": "Stage 0 assumption (0.5 h per GPU job)"},
    }


def design_counts(families: pd.DataFrame, orientation_families: int, extra_pools: int) -> dict[str, int]:
    """Family counts per role and the orientation experiment's size (its selected zone axes), for pricing.

    .. code-block:: python

        design_counts(families, 21, 41)
    """
    counts = families["role"].value_counts()
    return {"v1_train": int(counts.get("v1_train", 0)), "v1_validation": int(counts.get("v1_validation", 0)),
            "train_expansion": int(counts.get("train_expansion", 0)),
            "fresh_validation": int(counts.get("fresh_validation", 0)), "fresh_test": int(counts.get("fresh_test", 0)),
            "orientation_families": orientation_families, "orientation_extra_pools": extra_pools}


def generation_costs(design: Mapping[str, int], rates: Mapping[str, Any], n_alphas: int = 3, n_depths: int = 25,
                     quartet_fields: int = 4, quartet_stacks_per_alpha: int = 5) -> pd.DataFrame:
    """Generation, structure, label, storage and I/O costs per data scope at one set of rates.

    .. code-block:: python

        generation_costs(design_counts(families, 21, 2), evidence_rates(cfg))
    """
    r, rows = rates, []
    exposures = n_alphas * n_depths

    def row(scope: str, item: str, count: float, unit: str, quantity: float, qunit: str, basis: str) -> None:
        rows.append({"rates": r["basis"], "scope": scope, "item": item, "count": count, "count_unit": unit,
                     "quantity": quantity, "unit": qunit, "basis": basis})

    scopes = {
        "training_expansion": (design["train_expansion"], quartet_fields, quartet_stacks_per_alpha, "quartet", 0),
        "orientation_extra": (design["orientation_extra_pools"], quartet_fields, quartet_stacks_per_alpha, "quartet",
                              1),
        "fresh_validation": (design["fresh_validation"], 1, 1, "nominal", 0),
        "fresh_test_reserved": (design["fresh_test"], 1, 1, "nominal (sealed; Stage 6 after the lock)", 0),
    }
    totals = {"GPU-h": 0.0, "CPU-h": 0.0, "GB": 0.0}
    for scope, (pools, fields, stacks_per_alpha, kind, oriented) in scopes.items():
        stacks = pools * n_alphas * stacks_per_alpha
        potentials = pools * fields
        gpu = (potentials * r["potential_s"] + stacks * r["stack_s"]) / 3600
        gb = stacks * r["stack_bytes"] / 1e9
        frames = pools * exposures
        labels = frames * r["label_s"] / 3600
        row(scope, f"fields ({kind}): potential + dataPots targets", potentials, "fields",
            potentials * r["potential_s"] / 3600, "GPU-h", f"{r['potential_s']:.2f} s/field")
        row(scope, "propagation stacks incl. write", stacks, "stacks", stacks * r["stack_s"] / 3600, "GPU-h",
            f"{r['stack_s']:.3f} s/stack")
        row(scope, "stack storage", stacks, "stacks", gb, "GB", f"{r['stack_bytes'] / 1e6:.2f} MB/stack")
        row(scope, "A7 labels of the clean nominal frames", frames, "frames", labels, "CPU-h",
            f"{r['label_s']:.3f} s/frame")
        if oriented:
            s = r["structure_s"] if r["structure_s"] is not None else 2.0
            row(scope, "oriented structures (unit cell, rotation, tiling, checks)", pools, "structures",
                pools * s / 3600, "CPU-h", f"{s:.2f} s/structure" + ("" if r["structure_s"] else " (assumed)"))
            totals["CPU-h"] += pools * s / 3600
        totals["GPU-h"] += gpu
        totals["CPU-h"] += labels
        totals["GB"] += gb
    jobs = 1
    measured = r["basis"] in ("smoke", "bulk")
    row("all", "GPU job overhead (start-up, imports, reads)", jobs, "jobs", jobs * r["job_overhead_h"], "GPU-h",
        f"{r['basis']}-measured wall minus generation time" if measured else "Stage 0 assumption")
    totals["GPU-h"] += jobs * r["job_overhead_h"]
    # Loader working sets: the clean dataMeas of every training stack (the V1 loader caches whole stacks per worker).
    for name, pools in (("ssl_21", design["v1_train"]), ("ssl_63", design["v1_train"] + design["train_expansion"]),
                        ("orientation_multi", design["orientation_families"] + design["orientation_extra_pools"])):
        stacks = pools * n_alphas * quartet_stacks_per_alpha
        row("loader", f"dataMeas working set, {name}", stacks, "stacks", stacks * r["meas_bytes_per_stack"] / 1e9,
            "GB", "256 x 256 x 25 float32 per stack; V1 cache 2.5 GB per worker (views.cache_bytes)")
    if r.get("stack_read_s") is not None:
        miss = 4 * 32 * r["stack_read_s"]
        row("loader", "whole-stack reads per update if every view misses the cache", 128, "reads", miss, "s/update",
            f"{r['stack_read_s']:.3f} s per whole-stack first read incl. open ({r['basis']} job)")
        row("loader", "depth-plane reads per update (plane-major cache)", 128, "reads",
            4 * 32 * r["plane_read_s"], "s/update",
            f"{r['plane_read_s'] * 1e3:.2f} ms per single-plane first read incl. open ({r['basis']} job)")
    for unit, value in totals.items():
        row("total", f"generation, structures, labels and storage ({unit})", 0, "", value, unit,
            "sum of the scope rows (job overhead included)")
    return pd.DataFrame(rows)


def planning_rates(cfg: Mapping[str, Any], measured: Mapping[str, Any]) -> dict[str, Any]:
    """Use the approved update clock for forecasts. Preserve the measured rates for historical comparisons."""
    assumptions = cfg["planning"]["assumptions"]
    return dict(measured) | {k: float(assumptions[k]) for k in ("ssl_step_s", "data_wait_s") if k in assumptions}


def run_matrix(cfg: Mapping[str, Any], design: Mapping[str, int], rates: Mapping[str, Any],
               patch_factor: float) -> pd.DataFrame:
    """Every planned Stage 5 SSL run and the orientation experiment, with its clock and costs at one set of rates.

    Per run, priced separately: SSL updates (``rates["ssl_step_s"]`` per update, x ``patch_factor`` for the patch
    objective, then + ``rates["data_wait_s"]`` per update for every run, 0 if absent); at every milestone, block
    features of the fit and selection frames, one fresh 500-update head fit, CPU scoring of the selection frames with
    both content controls and the family bootstrap (Stage 2 measured the three together), the transient feature cache
    and the complete prediction exports of the scored frames; checkpoints. The orientation experiment's
    single-orientation arm is the 21-family / 500-update physical global+patch core cell itself.

    .. code-block:: python

        matrix = run_matrix(cfg, design, evidence_rates(cfg), 1.3)
        planned = run_matrix(cfg, design, evidence_rates(cfg) | {"ssl_step_s": 0.39, "data_wait_s": 0.049}, 1.13)
    """
    p, r = cfg["planning"], rates
    per_family = int(p["exposures_per_family"])
    readout = cfg["data_plan"]["readout"]
    fit_frames = design["v1_train"] * per_family
    select_frames = (design["v1_validation"] + design["fresh_validation"]) * per_family
    layers = len(readout["layers"])
    feature_s = (fit_frames + select_frames) * (r["feature_s_4blocks"] + r["input_s"])
    head_s = int(readout["fit_updates"]) * r["head_update_s"]
    scoring_s = 3 * select_frames * r["scoring_s_per_decode"]   # readout + mean map + wrong frame, with bootstrap
    cache_gb = (fit_frames + select_frames) * layers * r["cache_bytes_per_frame_block"] / 1e9
    export_gb = 3 * select_frames * r["export_bytes_per_frame"] / 1e9
    o = cfg["data_plan"]["orientation"]
    # The loader hand-off is paid once per update whatever the objective (Iman's planning rule, 2026-12-06).
    wait = float(r.get("data_wait_s", 0.0))
    cells = [(int(f), int(h), int(f), "core") for f in p["training_families"] for h in p["horizons"]]
    cells.append((design["orientation_families"], int(o["updates"]),
                  design["orientation_families"] + design["orientation_extra_pools"], "orientation"))
    rows = []
    for families, updates, pools, experiment in cells:
        exposures = pools * per_family
        per_epoch = math.ceil(exposures / p["batch"])
        milestones = [250, 500] if updates <= 500 else [250, 500, 1000, 2000]
        objectives = p["objectives"] if experiment == "core" else ["global_patch"]
        views = p["views"] if experiment == "core" else ["physical"]
        m = len(milestones)
        for objective in objectives:
            for view in views:
                for seed in p["ssl_seeds"]:
                    factor = patch_factor if objective == "global_patch" else 1.0
                    reuse = ("V1 pilot-v1 run if its complete training identity matches"
                             if (families, updates, objective, experiment) == (21, 500, "global", "core") else "")
                    rows.append({
                        "rates": r["basis"], "experiment": experiment,
                        "run": f"{experiment}-f{families}-p{pools}-u{updates}-{objective}-{view}-s{seed}",
                        "families": families, "pools": pools, "exposures": exposures,
                        "batch": int(p["batch"]), "updates": updates, "updates_per_epoch": per_epoch,
                        "tail": exposures % p["batch"], "epochs": updates / per_epoch,
                        "visits_per_exposure": updates * p["batch"] / exposures, "objective": objective,
                        "views": view, "seed": int(seed), "milestones": ",".join(map(str, milestones)),
                        "patch_factor": factor,
                        "ssl_gpu_h": updates * r["ssl_step_s"] * factor / 3600 + updates * wait / 3600,
                        "feature_gpu_h": m * feature_s / 3600, "head_fit_gpu_h": m * head_s / 3600,
                        "scoring_bootstrap_cpu_h": m * scoring_s / 3600,
                        "feature_cache_gb_transient": cache_gb, "export_gb": m * export_gb,
                        "checkpoint_gb": (r["checkpoint_bytes"] + m * r["snapshot_bytes"]) / 1e9,
                        "reuse": reuse,
                        "note": ("single-orientation arm = core-f21-p21-u500-global_patch-physical" if experiment ==
                                 "orientation" else "")})
    matrix = pd.DataFrame(rows)
    matrix["total_gpu_h"] = matrix["ssl_gpu_h"] + matrix["feature_gpu_h"] + matrix["head_fit_gpu_h"]
    return matrix
