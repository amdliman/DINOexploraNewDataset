"""V2 Stage 3, bulk: the bulk data of the V2 plan in one GPU job, and V2-03B re-run on it.

Actions (``python -m dinoexplora_pilot.v2 ACTION --scope bulk --config configs/pilot_v2.yaml``; one GPU job,
``slurm/v2_stage03_bulk.sbatch``):

- ``generate --scope bulk``: re-derive the verified plan (v2-cohort-v2 roles, matched views, the v2-orient-v1
  orientation selection with Iman's accepted shortfall), write the 41 oriented structures once, generate the 42
  training-expansion and 41 orientation quartet pools and the 14 fresh-validation nominal pools with V1's generator,
  and publish one versioned manifest (column ``scope``). The fresh test stays reserved and unmaterialized.
- ``prepare_probes --scope bulk``: label the bulk data (A7 in worker processes), re-run every V2-03B smoke check on
  it, with the effective-angle A7 check at every depth of every training pool and its annulus counts, write the bulk's
  training-only fingerprints and the fresh-validation frame table once, price the data at V1, smoke and bulk-measured
  rates and the run matrix at the approved planning rates, and decide V2-03B on the bulk data.

Reports go to ``reports/v2/stage_03/bulk/``, data to ``<V2 data>/bulk/<version>/`` and labels to
``<V2 data>/labels/bulk/<version>/``: the smoke's reports, manifest and A7 cache are not touched.

.. code-block:: python

    run_generate_bulk("configs/pilot_v2.yaml")["manifest"]["stacks"]   # 1287
    run_prepare_bulk("configs/pilot_v2.yaml")["checks"]                # {'V2-03A': 'PASS', 'V2-03B': 'PASS'}
"""

import io
import json
import math
import multiprocessing
import os
import platform
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from typing import Any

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
from dinoexplora_pilot.physics import NOMINAL_ALPHAS, Geometry, Refused, select_gpu
from dinoexplora_pilot.pilot_data import condition_specs
from dinoexplora_pilot.probe_targets import measure_training_mass
from dinoexplora_pilot.reporting import STATUSES, CheckRow, check_table
from dinoexplora_pilot.smoke import quartet_matrix
from dinoexplora_pilot.stage03 import _canvas
from dinoexplora_pilot.stage04 import count_moments, input_space_summary
from dinoexplora_pilot.v2 import cohort, dataplan, orient
from dinoexplora_pilot.v2.common import (
    V2Roots,
    clean,
    load_v2_config,
    now_utc,
    v2_roots,
    write_csv,
    write_json,
)
from dinoexplora_pilot.v2.stage00 import write_once
from dinoexplora_pilot.v2.stage03 import (
    QUARTET,
    SPACES,
    STAGE,
    eligibility_rows,
    eligibility_table,
    field_survival,
    figure_coverage,
    figure_distances,
    figure_moments,
    figure_orientations,
    figure_overlays,
    figure_quartets,
    figure_survival,
    hardness_summary,
    label_rate,
    load_smoke_manifest,
    orientation_distances,
    pair_hardness,
    panel_ids,
    read_rates,
    registration,
    save_figure,
    smoke_settings,
    stack_views,
    survival_summary,
    training_frames,
    verified_cohort,
    write_structure,
)
from dinoexplora_pilot.v2.stage03_snapshot import bulk_path, guard_tree
from dinoexplora_pilot.views import StackCache, load_training_manifest

TITLE = "Bulk generation and V2-03B on the bulk data"
BULK_MANIFEST_VERSION = "v2-bulk-manifest-v1"
# The bulk scopes and the v2-cohort-v2 role each must come from; the fresh test is never a bulk scope.
SCOPE_ROLE = {"training_expansion": "train_expansion", "orientation_extra": "v1_train",
              "fresh_validation": "fresh_validation"}
TRAIN_SCOPES = ("training_expansion", "orientation_extra")
SCOPE_SPLIT = {"training_expansion": "train", "orientation_extra": "train", "fresh_validation": "fresh_validation"}
# Expected per-pool (fields, stacks, distinct targets): physical quartets for training, field 0 x 3 α for validation.
POOL_SHAPE = {"training_expansion": [4, 15, 4], "orientation_extra": [4, 15, 4], "fresh_validation": [1, 3, 1]}
CANDIDATE_KEYS = ["parent_uuid", "orientation_uuid", "uvw", "rank", "family_id", "status"]
PARENT_KEYS = ["family_id", "parent_uuid", "mat_id", "parent_xyz_sha256", "cell_sha256", "parent_reproduced",
               "selected", "shortfall"]
THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")
# V1's constructed annulus offsets (dinoexplora_pilot.stage03.synthetic_annulus): one center inside each annulus.
ANNULUS_OFFSETS = ((1, (2, 3)), (2, (2, 6)), (4, (8, 8)))


# ---------------------------------------------------------------------------------------------------------------------
# Paths and worker processes
# ---------------------------------------------------------------------------------------------------------------------


def bulk_root(cfg: Mapping[str, Any], roots: V2Roots) -> Path:
    """``<V2 data root>/bulk/<bulk version>``: stacks, ``manifest.parquet`` and ``generate.json``.

    .. code-block:: python

        bulk_root(cfg, roots) / "manifest.parquet"
    """
    return bulk_path(roots, roots.data / "bulk" / cfg["data_plan"]["bulk"]["version"])


def bulk_reports(roots: V2Roots) -> Path:
    """``reports/v2/stage_03/bulk``.

    .. code-block:: python

        bulk_reports(roots) / "stage.json"
    """
    return bulk_path(roots, roots.stage_dir(STAGE) / "bulk")


def bulk_labels(cfg: Mapping[str, Any], roots: V2Roots) -> Path:
    """``<V2 data root>/labels/bulk/<bulk version>``: the bulk's A7 cache (``a7/``) and its written-once fingerprints.

    .. code-block:: python

        cache_path(bulk_labels(cfg, roots) / "a7")
    """
    return bulk_path(roots, roots.data / "labels" / "bulk" / cfg["data_plan"]["bulk"]["version"])


def run_tasks(fn: Callable[[Any], Any], tasks: Sequence[Any], workers: int) -> Iterator[Any]:
    """Results of ``fn`` over ``tasks`` in task order: in this process when ``workers <= 1``, else in worker processes.

    Workers are forked from a forkserver that has imported this module once (no CUDA, shared pages), with
    single-threaded BLAS so ``workers`` processes use ``workers`` cores.

    .. code-block:: python

        digests = list(run_tasks(sha256_file, paths, 30))
    """
    if workers <= 1 or len(tasks) <= 1:
        yield from map(fn, tasks)
        return
    context = multiprocessing.get_context("forkserver")
    context.set_forkserver_preload([__name__])
    saved = {name: os.environ.get(name) for name in THREAD_VARS}
    os.environ.update({name: "1" for name in THREAD_VARS})
    try:
        with ProcessPoolExecutor(max_workers=min(workers, len(tasks)), mp_context=context) as pool:
            yield from pool.map(fn, tasks)
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def worker_count(requested: int) -> int:
    """``requested`` workers, at most the CPUs this process may run on.

    .. code-block:: python

        worker_count(30)   # 30 in the 32-CPU job, fewer on a smaller allocation
    """
    return max(1, min(int(requested), len(os.sched_getaffinity(0))))


# ---------------------------------------------------------------------------------------------------------------------
# Plan: the verified bulk pools
# ---------------------------------------------------------------------------------------------------------------------


def as_text(table: pd.DataFrame, columns: Sequence[str]) -> list[tuple[str, ...]]:
    """Rows of ``columns`` as their CSV text reads back (strings; missing values empty), for exact comparisons.

    .. code-block:: python

        as_text(candidates, CANDIDATE_KEYS) == as_text(pd.read_csv(path, dtype=str), CANDIDATE_KEYS)
    """
    text = table[list(columns)].to_csv(index=False, lineterminator="\n")
    back = pd.read_csv(io.StringIO(text), keep_default_na=False, dtype=str)
    return list(back.itertuples(index=False, name=None))


def bulk_pools(families: pd.DataFrame, parents: pd.DataFrame, candidates: pd.DataFrame) -> pd.DataFrame:
    """One row per bulk pool: training-expansion parents, the selected zone axes of the orientation experiment's
    parents (in selection order) and the fresh-validation parents, with scope, role and split.

    .. code-block:: python

        pools = bulk_pools(families, parents, candidates)   # 42 + 41 + 14 rows
    """
    by_family = families.set_index("family_id")
    family_of = parents.set_index("parent_uuid")["family_id"]

    def parent_rows(scope: str) -> list[dict[str, Any]]:
        chosen = families[families["role"] == SCOPE_ROLE[scope]].sort_values("family_id")
        return [{"scope": scope, "family_id": f.family_id, "role": f.role, "stratum": f.stratum,
                 "parent_uuid": f.representative, "uuid": f.representative, "kind": "parent", "uvw": "",
                 "orientation": "unrotated", "angle_to_parent_deg": 0.0, "split": SCOPE_SPLIT[scope]}
                for f in chosen.itertuples()]

    zones = []
    for z in candidates[candidates["status"] == "selected"].itertuples():
        family = family_of[z.parent_uuid]
        zones.append({"scope": "orientation_extra", "family_id": family, "role": by_family.loc[family, "role"],
                      "stratum": by_family.loc[family, "stratum"], "parent_uuid": z.parent_uuid,
                      "uuid": z.orientation_uuid, "kind": "zone", "uvw": z.uvw,
                      "orientation": f"zone [{z.uvw.replace(',', ' ')}]",
                      "angle_to_parent_deg": float(z.angle_to_parent_deg), "split": "train"})
    return pd.DataFrame([*parent_rows("training_expansion"), *zones, *parent_rows("fresh_validation")])


def check_plan(cfg: Mapping[str, Any], parents: pd.DataFrame, candidates: pd.DataFrame,
               pools: pd.DataFrame) -> dict[str, Any]:
    """Refuse unless the recomputed bulk plan is the verified plan_data plan with Iman's accepted shortfall.

    The orientation candidates and parents must equal plan_data's frozen tables, the parents short of zone axes must be
    exactly ``data_plan.bulk.accepted_shortfall`` (mat_id: selected axes), the training-expansion and fresh-validation
    pools must be the available rows of ``matched_views.csv``, and every pool's family must have its scope's role.

    Raises
    ------
    Refused
        On any difference.

    .. code-block:: python

        plan = check_plan(cfg, parents, candidates, pools)
    """
    verified = Path(cfg["data_plan"]["bulk"]["plan_verified"])
    problems = []
    planned = pd.read_csv(verified / "orientation_candidates.csv", keep_default_na=False, dtype=str)
    if as_text(candidates, CANDIDATE_KEYS) != as_text(planned, CANDIDATE_KEYS):
        problems.append("orientation candidates differ from the verified orientation_candidates.csv")
    planned_parents = pd.read_csv(verified / "orientation_parents.csv", keep_default_na=False, dtype=str)
    if as_text(parents, PARENT_KEYS) != as_text(planned_parents, PARENT_KEYS):
        problems.append("orientation parents differ from the verified orientation_parents.csv")
    selected = candidates[candidates["status"] == "selected"]
    short = {r.mat_id: sorted(selected.loc[selected["parent_uuid"] == r.parent_uuid, "uvw"])
             for r in parents[parents["shortfall"] > 0].itertuples()}
    accepted = {str(k): sorted(map(str, v)) for k, v in cfg["data_plan"]["bulk"]["accepted_shortfall"].items()}
    if short != accepted:
        problems.append(f"orientation shortfall {short} is not the accepted {accepted}")
    matched = pd.read_csv(verified / "matched_views.csv", keep_default_na=False, dtype=str)
    for scope in ("training_expansion", "fresh_validation"):
        want = matched[(matched["scope"] == SCOPE_ROLE[scope]) & (matched["available"] == "True")]
        if sorted(zip(want["family_id"], want["uuid"], strict=True)) != sorted(
                zip(pools.loc[pools["scope"] == scope, "family_id"], pools.loc[pools["scope"] == scope, "uuid"],
                    strict=True)):
            problems.append(f"{scope} pools differ from the verified matched_views.csv")
    wrong = pools[pools["role"] != pools["scope"].map(SCOPE_ROLE)]
    if len(wrong):
        problems.append(f"{len(wrong)} pools whose family role is not their scope's, e.g. {wrong.iloc[0].to_dict()}")
    if problems:
        raise Refused("; ".join(problems))
    return {"verified": str(verified), "candidates": len(candidates), "zone_axes_selected": len(selected),
            "parents": len(parents), "accepted_shortfall": short,
            "pools": pools["scope"].value_counts().reindex(list(SCOPE_ROLE)).fillna(0).astype(int).to_dict()}


def select_subset(pools: pd.DataFrame, subset: Sequence[str] | None) -> pd.DataFrame:
    """The pools of a development ``subset`` of uuids (None: every pool), refusing unknown uuids.

    .. code-block:: python

        select_subset(pools, ["5fd68bcb-b321-4ea5-92a8-fc381a1fe93f"])
    """
    if subset is None:
        return pools
    unknown = sorted(set(subset) - set(pools["uuid"]))
    if unknown:
        raise Refused(f"subset uuids not in the bulk plan: {unknown}")
    return pools[pools["uuid"].isin(subset)].reset_index(drop=True)


# ---------------------------------------------------------------------------------------------------------------------
# generate --scope bulk (GPU job)
# ---------------------------------------------------------------------------------------------------------------------


def run_generate_bulk(config: Path | str, backend: str = "gpu") -> dict[str, Any]:
    """The ``generate --scope bulk`` action: oriented structures, physical quartets, fresh validation, one manifest.

    Refuses unless the frozen v2-cohort-v2 files reproduce and the recomputed plan is the verified one
    (:func:`check_plan`). Complete stacks of an earlier run are reused only when their recorded identity is this one.

    .. code-block:: python

        run_generate_bulk("configs/pilot_v2.yaml")["manifest"]["rows"]
    """
    started = time.perf_counter()
    cfg = load_v2_config(config)
    roots = v2_roots(cfg)
    v1, s, b = cohort.v1_config(cfg), cfg["data_plan"]["smoke"], cfg["data_plan"]["bulk"]
    o, fv = cfg["data_plan"]["orientation"], cfg["data_plan"]["fresh_validation"]
    out = guard_tree(roots, bulk_reports(roots))
    revised, files = verified_cohort(cfg, roots)
    families, entities = revised["families"], revised["base"]["entities"]
    catalog = load_catalog(v1["sources"]["catalog"])
    xyz_manifest = pd.read_csv(v1["sources"]["xyz_manifest"])
    device_name = select_gpu() if backend == "gpu" else "cpu"
    if backend == "gpu" and device_name != s["gpu_name"]:
        raise Refused(f"GPU {device_name}: the bulk rates are compared with the smoke's {s['gpu_name']} measurements")
    print(f"generate --scope bulk on {platform.node()} (SLURM_JOB_ID={os.environ.get('SLURM_JOB_ID')}), backend "
          f"{backend}, device {device_name}, python {sys.executable}", flush=True)

    # The plan: the orientation selection is rebuilt from the parents' unit cells and must equal plan_data's.
    t0 = time.perf_counter()
    ssl = families[families["role"] == "v1_train"].sort_values("family_id")
    parents, candidates, built = dataplan.orientation_plan(cfg, families, entities, ssl["representative"].tolist(),
                                                           int(o["extra_orientations"]), xyz_manifest)
    pools = bulk_pools(families, parents, candidates)
    plan = check_plan(cfg, parents, candidates, pools)
    plan_s = time.perf_counter() - t0
    pools = select_subset(pools, b.get("subset"))
    zone_of = {}
    for parent, (cell, chosen) in built.items():
        chosen_uuids = candidates.loc[(candidates["parent_uuid"] == parent) & (candidates["status"] == "selected"),
                                      "orientation_uuid"]
        zone_of |= {u: (cell, z) for u, z in zip(chosen_uuids, chosen, strict=True)}

    archive = json.loads(Path(v1["sources"]["archive_manifest"]).read_text())
    specs, condition_sha = condition_specs(v1, archive)
    quartet = v1["quartet"]
    rho, draw_id = float(quartet["rho"]), int(quartet["draw_id"])
    alphas = [int(a) for a in v1["cohort"]["alphas_mrad"]]
    root = guard_tree(roots, bulk_root(cfg, roots))
    sim = root / "sim"
    if sim.is_dir() and (unexpected := {p.name for p in sim.iterdir()} - set(pools["uuid"])):
        raise Refused(f"unexpected pools in {sim}: {sorted(unexpected)}")
    geometry = Geometry()
    generator = GenerationPlan(root, specs, geometry, int(v1["generation"]["master_seed"]), backend, device_name)
    matrices = {"quartet": quartet_matrix(quartet), "nominal": {int(fv["field"]): [str(fv["condition"])]}}
    parent_sha = xyz_manifest.set_index("uuid")["xyz_sha256"]
    meta = entities.set_index("entity")
    stacks, structures, manifest_rows = [], [], []
    for i, pool in enumerate(pools.to_dict("records")):
        uuid = pool["uuid"]
        if pool["kind"] == "parent":
            specimen = load_specimen(catalog, xyz_manifest, Path(v1["paths"]["xyz"]), uuid, geometry)
        else:
            cell, zone = zone_of[uuid]
            folder = guard_tree(roots, roots.data / "structures" / orient.ORIENT_VERSION / pool["parent_uuid"])
            xyz_reused = (folder / f"{uuid}.xyz").is_file()
            path, sha = write_structure(roots, cell, zone, pool, parent_sha[pool["parent_uuid"]])
            local = pd.DataFrame([{"uuid": uuid, "xyz": path.name, "xyz_sha256": sha}])
            specimen = load_specimen(orient.legacy_rows(o["rotated_root"], uuid), local, path.parent, uuid, geometry)
            row = candidates[(candidates["orientation_uuid"] == uuid) & (candidates["status"] == "selected")]
            structures.append({"uuid": uuid, "parent_uuid": pool["parent_uuid"], "uvw": pool["uvw"],
                               "path": str(path), "xyz_sha256": sha, "build_s": float(row["build_s"].iloc[0]),
                               "sidecar_sha256": sha256_file(path.with_suffix(".json")),
                               "atoms": int(zone.facts["atoms"]), "xyz_reused": xyz_reused})
        # Training scopes get V1's physical quartet; the fresh validation its nominal field-0 recipe.
        matrix = matrices["quartet" if pool["scope"] in TRAIN_SCOPES else "nominal"]
        group = generate_group(generator, specimen, draw_id, rho, alphas, matrix)
        if backend == "gpu" and any(st["device_name"] != device_name or st["backend"] != "gpu" for st in group):
            raise Refused(f"{uuid}: stack was generated on a different device")
        info = {"split": pool["split"], "family_id": pool["family_id"], "mat_id": meta.loc[uuid, "mat_id"],
                "pretty_formula": meta.loc[uuid, "pretty_formula"],
                "space_group_system": meta.loc[uuid, "space_group_system"], "xyz_sha256": specimen.xyz_sha256,
                "sigma_A": ";".join(f"{v:g}" for v in np.unique(specimen.sigmas))}
        for stack in group:
            for view in view_rows(stack | {"slot": str(stack["field"])}, info,
                                  file_facts(Path(stack["path"]), geometry), geometry):
                manifest_rows.append(view | {"manifest_version": BULK_MANIFEST_VERSION, "scope": pool["scope"],
                                             "orientation": pool["orientation"], "parent_uuid": pool["parent_uuid"],
                                             "pool_kind": pool["kind"], "uvw": pool["uvw"],
                                             "cohort_version": cfg["cohort_v2"]["version"],
                                             "bulk_version": b["version"]})
        stacks += [stack | {"scope": pool["scope"]} for stack in group]
        print(f"pool {i + 1}/{len(pools)} {pool['scope']} {uuid[:8]}: {len(group)} stacks "
              f"({sum(not st['cache_hit'] for st in group)} written)", flush=True)
    if {Path(st["path"]) for st in stacks} != set(sim.rglob("*.h5")):
        raise Refused("stack files on disk differ from the selected bulk recipe")
    published = publish_manifest(pd.DataFrame(manifest_rows), roots.guard(root / "manifest.parquet"))
    published["version"] = BULK_MANIFEST_VERSION

    table = pd.DataFrame(stacks)
    # A restart midway through a field may evaluate the same physical field a second time.
    builds = table.drop_duplicates("potential_id")
    potential_seconds = builds["potential_s"] + builds["targets_s"]
    rates = {"potential_s": float(potential_seconds.mean()),
             "stack_s": float((table["propagate_s"] + table["write_s"]).mean()),
             "stack_bytes": float(table["bytes"].mean()),
             "structure_s": float(np.mean([r["build_s"] for r in structures])) if structures else None,
             "fields": int(table["field_sha256"].nunique()), "stacks": len(table),
             "basis": "this job's stacks (writer timings on reuse)"}
    gpu_s = float(potential_seconds.sum() + (table["propagate_s"] + table["write_s"]).sum())
    by_scope = (table.groupby("scope").agg(pools=("uuid", "nunique"), fields=("field_sha256", "nunique"),
                                           stacks=("path", "size"), bytes=("bytes", "sum"))
                .reindex(list(SCOPE_ROLE)).fillna(0).astype(int))
    reused = sum(s["xyz_reused"] for s in structures)
    timing = {"plan_s": plan_s, "structures_written": len(structures) - reused, "structures_reused": reused,
              "potentials": len(builds),
              "stacks": len(table), "stacks_written": int((~table["cache_hit"].astype(bool)).sum()),
              "generation_s": gpu_s, "gpu_pool_peak_bytes": int(table["gpu_pool_bytes"].max())
              if table["gpu_pool_bytes"].notna().any() else None, "bytes": int(table["bytes"].sum()),
              "wall_s": time.perf_counter() - started}
    job = {"written_utc": now_utc(), "host": platform.node(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
           "python": sys.executable, "backend": backend, "device_name": device_name, "bulk_version": b["version"],
           "subset": b.get("subset"), "config": {"path": str(config), "sha256": sha256_file(config)},
           "cohort_files": files, "plan": plan, "condition_files_sha256": condition_sha,
           "generator": generator.generator,
           "pool": {"master_seed": generator.master_seed, "draw_id": draw_id, "rho": rho, "matrices": matrices},
           "pools": pools.to_dict("records"), "scopes": by_scope.reset_index().to_dict("records"),
           "structures": structures, "manifest": published, "timing": timing, "rates": rates,
           "fresh_test": "reserved, not materialized (Stage 6, sealed)"}
    write_json(root / "generate.json", job, roots)
    write_json(out / "generate.json", job, roots)
    write_csv(out / "bulk_stacks.csv", table, roots)
    write_csv(out / "bulk_structures.csv", pd.DataFrame(structures), roots)
    write_csv(out / "bulk_pools.csv", pools, roots)
    print(f"manifest: {published['rows']} views, {published['stacks']} stacks -> {published['path']}", flush=True)
    return {"checks": {"generate": "PASS"}, "manifest": published, "timing": timing, "rates": rates}


# ---------------------------------------------------------------------------------------------------------------------
# prepare_probes --scope bulk: labels in worker processes
# ---------------------------------------------------------------------------------------------------------------------


def label_requests(manifest: pd.DataFrame, depths: Sequence[int]) -> pd.DataFrame:
    """The views whose A7 records the bulk checks read from the cache, with the α to label at (``alpha_eff``; NaN: own).

    Slot-0 baselines of every pool at every depth at their own α (the training and fresh-validation frames), and the
    changed-field slots 1-3 of the training pools at the nominal α at the survival ``depths``.

    .. code-block:: python

        requests = label_requests(manifest, [60, 260, 500])
    """
    own = manifest[(manifest["slot"] == "0") & (manifest["role"] == "baseline")].assign(alpha_eff=np.nan)
    train = manifest[manifest["split"] == "train"]
    changed = train[train["role"].isin([role for _, role in QUARTET[1:]]) & train["depth_A"].isin(depths)]
    changed = changed.assign(alpha_eff=changed["nominal_alpha_mrad"].astype(float))
    return pd.concat([own, changed], ignore_index=True)


def _label_task(task: tuple[list[dict[str, Any]], list[float | None]]) -> list[Labels]:
    """A7 records of views of one stack file at the given α (None: the view's own), the target read once."""
    views, alphas = task
    stack = read_target_stack(views[0])
    return [compute_labels(stack.plane(view), stack.qx, stack.qy, view_key(view, alpha))
            for view, alpha in zip(views, alphas, strict=True)]


def fill_labels(requests: pd.DataFrame, cache_file: Path, workers: int) -> dict[str, Any]:
    """Compute every requested A7 record missing from ``cache_file`` in worker processes and store it.

    One task per stack file (its target read once); records already stored are skipped, so a re-run computes nothing.
    The cache's own reads (:meth:`LabelCache.labels_for_view`) later re-verify each plane against its record.

    .. code-block:: python

        fill_labels(label_requests(manifest, depths), cache_file, 30)["computed"]
    """
    tasks, seen = [], set()
    with LabelCache.open(cache_file) as cache:
        for _, group in requests.groupby("path", sort=True):
            views, alphas = [], []
            for view in group.to_dict("records"):
                alpha = None if pd.isna(view["alpha_eff"]) else float(view["alpha_eff"])
                key = view_key(view, alpha)
                if key in seen or cache.get(key) is not None:
                    continue
                seen.add(key)
                views.append(view)
                alphas.append(alpha)
            if views:
                tasks.append((views, alphas))
        stored = 0
        start = time.perf_counter()
        for records in run_tasks(_label_task, tasks, workers):
            stored += sum(cache.put(labels) for labels in records)
        summary = cache.summary()
    return {"requested": len(requests), "computed": len(seen), "stored": stored, "tasks": len(tasks),
            "workers": workers, "wall_s": time.perf_counter() - start, "cache": summary}


def _eligibility_task(task: tuple[list[dict[str, Any]], int]) -> list[dict[str, Any]]:
    """:func:`eligibility_rows` of one slot-3 stack, both label sets computed here (not cached)."""
    views, alpha = task
    stack = read_target_stack(views[0])

    def labels_of(view: Mapping[str, Any], alpha_eff: float | None) -> Labels:
        return compute_labels(stack.plane(view), stack.qx, stack.qy, view_key(view, alpha_eff))

    return eligibility_rows(stack, views, alpha, labels_of)


def parallel_eligibility(manifest: pd.DataFrame, workers: int) -> pd.DataFrame:
    """The effective-angle A7 check (:func:`eligibility_rows`) at every depth of every training pool and α.

    .. code-block:: python

        eligibility = parallel_eligibility(manifest, 30)
    """
    train = manifest[manifest["split"] == "train"]
    tasks = []
    expected_depths = Geometry().thicknesses
    for uuid, pool in train.groupby("uuid"):
        for alpha in NOMINAL_ALPHAS:
            views = stack_views(pool, uuid, alpha, "alpha105_E", "3")
            if views["depth_A"].tolist() != expected_depths:
                raise Refused(f"incomplete effective-angle stack: {uuid}, {alpha} mrad")
            tasks.append((views.to_dict("records"), int(alpha)))
    rows = [row for result in run_tasks(_eligibility_task, tasks, workers) for row in result]
    scope = train.drop_duplicates("uuid").set_index("uuid")["scope"]
    table = eligibility_table(rows)
    table.insert(1, "scope", table["uuid"].map(scope))
    return table


def annulus_summary(eligibility: pd.DataFrame) -> pd.DataFrame:
    """Per nominal α and overall: frames checked, annulus candidates, frames whose labels changed, lost and gained
    centers, the annulus width and how near the closest eligible candidate came to it.

    .. code-block:: python

        annulus_summary(eligibility)
    """
    rows = []
    for alpha, g in [*eligibility.groupby("nominal_alpha_mrad"), ("all", eligibility)]:
        changed = g["lost"] + g["gained"] + g["modified"]
        rows.append({"nominal_alpha_mrad": str(alpha), "frames": len(g),
                     "annulus_candidates": int(g["annulus_candidates"].sum()),
                     "frames_with_candidates": int((g["annulus_candidates"] > 0).sum()),
                     "frames_changed": int((changed > 0).sum()), "changed_labels": int(changed.sum()),
                     "lost": int(g["lost"].sum()), "gained": int(g["gained"].sum()),
                     "modified": int(g["modified"].sum()),
                     "annulus_width_px_median": float((g["beam_radius_effective_px"]
                                                       - g["beam_radius_nominal_px"]).median()),
                     "nearest_gap_px": float(g["annulus_gap_px"].min()), "passed": int(g["passed"].sum())})
    return pd.DataFrame(rows)


def constructed_annulus(offsets: Sequence[tuple[int, tuple[int, int]]] = ANNULUS_OFFSETS) -> pd.DataFrame:
    """The effective-angle accounting on constructed cases: per nominal α, one σ = 1 px Gaussian center planted on a
    zero plane inside the annulus ``r_DB(α) < r <= r_DB(1.05 α)`` (V1's synthetic offsets), run through
    :func:`eligibility_rows`. Each row must see one annulus candidate, lose exactly it and gain nothing.

    .. code-block:: python

        constructed_annulus()["detected"].all()
    """
    grid_r, grid_c = np.mgrid[0:256, 0:256]
    rows = []
    for alpha, (dr, dc) in offsets:
        r0, c0 = a7.CENTER[0] + dr, a7.CENTER[1] + dc
        plane = np.exp(-((grid_r - r0) ** 2 + (grid_c - c0) ** 2) / 2.0).astype(np.float32)
        name = f"constructed-a{alpha}"
        stack = TargetStack(name, name, plane[:, :, None], np.array([0]), a7.EXPECTED_Q, a7.EXPECTED_Q)
        view = {"path": name, "targets_sha256": name, "view_id": name, "uuid": name, "pool_kind": "constructed",
                "depth_index": 0, "depth_A": 0, "semiangle_effective_mrad": 1.05 * alpha, "energy_kev": a7.ENERGY_KV}

        def labels_of(v: Mapping[str, Any], alpha_eff: float | None, stack: TargetStack = stack) -> Labels:
            return compute_labels(stack.plane(v), stack.qx, stack.qy, view_key(v, alpha_eff))

        rows += [row | {"planted_row": r0, "planted_col": c0, "planted_radius_px": float(math.hypot(dr, dc))}
                 for row in eligibility_rows(stack, [view], alpha, labels_of)]
    table = eligibility_table(rows)
    table["detected"] = (table["annulus_candidates"] == 1) & (table["lost"] == 1) & (table["gained"] == 0) & table[
        "passed"]
    return table


# ---------------------------------------------------------------------------------------------------------------------
# prepare_probes --scope bulk: checks
# ---------------------------------------------------------------------------------------------------------------------


def bulk_digest_checks(manifest: pd.DataFrame, structures: pd.DataFrame, workers: int) -> pd.DataFrame:
    """Field and target digests of the bulk: every file re-hashed (worker processes), the manifest valid, each scope's
    pool shape, both defocus signs on one field, and the oriented XYZ bytes.

    .. code-block:: python

        bulk_digest_checks(manifest, structures, 30)["passed"].all()
    """
    files = manifest.drop_duplicates("path")
    digests = list(run_tasks(sha256_file, files["path"].tolist(), workers))
    rehashed = int(sum(d == s for d, s in zip(digests, files["file_sha256"], strict=True)))
    pools = (manifest.groupby(["scope", "uuid"]).agg(fields=("field_id", "nunique"), stacks=("candidate_id", "nunique"),
                                                     targets=("targets_sha256", "nunique")).reset_index())
    train = manifest[manifest["split"] == "train"]
    field1 = train[train["slot"] == "1"].groupby("uuid").agg(fields=("field_id", "nunique"),
                                                             targets=("targets_sha256", "nunique"))
    xyz = manifest.drop_duplicates("uuid").set_index("uuid")["xyz_sha256"]
    oriented = [sha == xyz.get(u) == sha256_file(p) for u, p, sha in
                zip(structures["uuid"], structures["path"], structures["xyz_sha256"], strict=True)]
    rows = [("every stack file's SHA-256 recomputed = manifest", len(files), rehashed),
            ("manifest validates (pairing ok, one target per field and depth, no target shared by two fields)", 0,
             len(validate_manifest(manifest))),
            ("per pool (fields, stacks, distinct targets): quartet 4/15/4, fresh validation 1/3/1",
             [POOL_SHAPE[s] for s in pools["scope"]], pools[["fields", "stacks", "targets"]].values.tolist()),
            ("slot 1: both defocus signs on one field and one target", [[1, 1]] * len(field1),
             field1[["fields", "targets"]].values.tolist()),
            ("oriented XYZ bytes = written-once file = manifest xyz_sha256", len(structures), int(sum(oriented)))]
    return pd.DataFrame([{"check": c, "expected": json.dumps(e), "observed": json.dumps(o), "passed": e == o}
                         for c, e, o in rows])


def orientation_pools(parents: pd.DataFrame, manifest: pd.DataFrame, v1_train: pd.DataFrame) -> pd.DataFrame:
    """The orientation experiment's pools: each verified parent (its V1 archive quartet) and its bulk zone axes.

    .. code-block:: python

        experiment = orientation_pools(parents, manifest, v1_train)   # 62 rows
    """
    zones = manifest[manifest["scope"] == "orientation_extra"].drop_duplicates("uuid")
    views = v1_train.groupby("uuid").size()
    rows = []
    for p in parents.itertuples():
        rows.append({"family_id": p.family_id, "mat_id": p.mat_id, "parent_uuid": p.parent_uuid, "uuid": p.parent_uuid,
                     "pool_kind": "parent", "uvw": "", "views": int(views.get(p.parent_uuid, 0)),
                     "source": "V1 archive quartet (pilot-v1 clean manifest)"})
        for z in zones[zones["parent_uuid"] == p.parent_uuid].itertuples():
            rows.append({"family_id": p.family_id, "mat_id": p.mat_id, "parent_uuid": p.parent_uuid, "uuid": z.uuid,
                         "pool_kind": "zone", "uvw": z.uvw,
                         "views": int((manifest["uuid"] == z.uuid).sum()), "source": f"bulk {z.bulk_version}"})
    return pd.DataFrame(rows)


def scope_checks(cfg: Mapping[str, Any], manifest: pd.DataFrame, families: pd.DataFrame,
                 experiment: pd.DataFrame) -> pd.DataFrame:
    """Scope, role and split of every bulk pool; the reserved fresh test absent; the orientation experiment's shape.

    .. code-block:: python

        scope_checks(cfg, manifest, families, experiment)["passed"].all()
    """
    verified = Path(cfg["data_plan"]["bulk"]["plan_verified"])
    k = int(cfg["data_plan"]["orientation"]["extra_orientations"])
    accepted = cfg["data_plan"]["bulk"]["accepted_shortfall"]
    matched = pd.read_csv(verified / "matched_views.csv", keep_default_na=False, dtype=str)
    candidates = pd.read_csv(verified / "orientation_candidates.csv", keep_default_na=False, dtype=str)
    planned = {"training_expansion": sorted(matched.loc[matched["scope"] == "train_expansion", "uuid"]),
               "orientation_extra": sorted(candidates.loc[candidates["status"] == "selected", "orientation_uuid"]),
               "fresh_validation": sorted(matched.loc[matched["scope"] == "fresh_validation", "uuid"])}
    pools = manifest[["uuid", "parent_uuid", "family_id", "scope", "uvw"]].drop_duplicates()
    observed = {scope: sorted(pools.loc[pools["scope"] == scope, "uuid"]) for scope in SCOPE_ROLE}
    role = families.set_index("family_id")["role"]
    fresh_test = families.loc[families["role"] == "fresh_test"]
    wrong_role = pools[pools["family_id"].map(role) != pools["scope"].map(SCOPE_ROLE)]
    expected_families = dict(zip(matched["uuid"], matched["family_id"], strict=True))
    selected = candidates[candidates["status"] == "selected"].set_index("orientation_uuid")
    expected_families.update(selected["family_id"])
    wrong_families = pools["uuid"].map(expected_families) != pools["family_id"]
    zones = pools[pools["scope"] == "orientation_extra"].set_index("uuid")
    zone_axes_ok = (zones["parent_uuid"].eq(zones.index.map(selected["parent_uuid"]))
                    & zones["uvw"].eq(zones.index.map(selected["uvw"]))).all()
    wrong_split = manifest[manifest["split"] != manifest["scope"].map(SCOPE_SPLIT)]
    sealed = int(pools["family_id"].isin(fresh_test["family_id"]).sum()
                 + pools["uuid"].isin(fresh_test["representative"]).sum())
    want = {r.mat_id: 1 + (len(accepted[r.mat_id]) if r.mat_id in accepted else k)
            for r in experiment.drop_duplicates("parent_uuid").itertuples()}
    have = experiment.groupby("mat_id").size().to_dict()
    parents = experiment[experiment["pool_kind"] == "parent"]
    rows = [(("pools = the verified plan (training expansion and fresh validation = matched views; orientation extra "
              "= the v2-orient-v1 selection)"), {s: len(v) for s, v in planned.items()},
             {s: len(v) for s, v in observed.items()},
             planned == observed and not wrong_families.any() and zone_axes_ok),
            (("every pool's family has its scope's role (training_expansion: train_expansion, orientation_extra: "
              "v1_train, fresh_validation: fresh_validation)"), 0, len(wrong_role), wrong_role.empty),
            ("split train for the training scopes, fresh_validation for the fresh validation", 0, len(wrong_split),
             wrong_split.empty),
            ("fresh test reserved: no fresh-test family or representative in the bulk manifest", 0, sealed,
             sealed == 0),
            ((f"orientation experiment: {sum(want.values())} pools over {len(want)} families (parent + {k} zone "
              f"axes; accepted shortfall {accepted})"), want, have,
             want == have and len(experiment) == sum(want.values())),
            ("each orientation parent has its V1 archive quartet (375 views)", [375] * len(parents),
             parents["views"].tolist(), bool((parents["views"] == 375).all()))]
    return pd.DataFrame([{"check": c, "expected": json.dumps(clean(e)), "observed": json.dumps(clean(o)),
                          "passed": bool(p)} for c, e, o, p in rows])


def bulk_coverage(manifest: pd.DataFrame, experiment: pd.DataFrame, families: pd.DataFrame) -> pd.DataFrame:
    """Families, orientations and stacks of each bulk set (for :func:`figure_coverage`).

    .. code-block:: python

        figure_coverage(bulk_coverage(manifest, experiment, families))
    """
    rows = []
    for scope in SCOPE_ROLE:
        m = manifest[manifest["scope"] == scope]
        rows.append({"set": scope, "families": int(m["family_id"].nunique()), "orientations": int(m["uuid"].nunique()),
                     "stacks": int(m["candidate_id"].nunique()), "status": "bulk"})
    zone_stacks = int(manifest.loc[manifest["scope"] == "orientation_extra", "candidate_id"].nunique())
    parents = int((experiment["pool_kind"] == "parent").sum())
    rows.append({"set": "orientation_experiment", "families": int(experiment["family_id"].nunique()),
                 "orientations": len(experiment), "stacks": parents * 15 + zone_stacks,
                 "status": "V1 archive parents + bulk zone axes"})
    rows.append({"set": "fresh_test (reserved)", "families": int((families["role"] == "fresh_test").sum()),
                 "orientations": int((families["role"] == "fresh_test").sum()), "stacks": 0,
                 "status": "reserved, not materialized"})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------------------------------------------------


def figure_eligibility(eligibility: pd.DataFrame, summary: pd.DataFrame) -> Figure:
    """How near each frame's closest eligible A7 candidate came to the effective-angle annulus, per nominal α.

    .. code-block:: python

        figure_eligibility(eligibility, annulus_summary(eligibility))
    """
    fig, axes = _canvas(1, 3, width=3.6, height=2.9)
    by_alpha = summary.set_index("nominal_alpha_mrad")
    for ax, (alpha, g) in zip(axes[0], eligibility.groupby("nominal_alpha_mrad"), strict=False):
        gap = g["annulus_gap_px"].dropna().clip(lower=1e-3)
        ax.hist(gap, bins=np.logspace(-3, 2, 41), color="tab:blue")
        ax.set_xscale("log")
        ax.set_xlabel("closest eligible candidate to the annulus (px; 1e-3 = inside)")
        s = by_alpha.loc[str(alpha)]
        ax.set_title(f"{alpha} mrad: annulus {s['annulus_width_px_median']:.2f} px wide\n"
                     f"{s['annulus_candidates']} candidates, {s['frames_changed']}/{s['frames']} frames changed",
                     fontsize=8)
    fig.suptitle("A7 at the effective angle (1.05 α) vs the nominal α: slot-3 targets, every depth of every training "
                 "pool")
    return fig


def overlay_subset(manifest: pd.DataFrame) -> pd.DataFrame:
    """One pool per bulk scope (the first uuid of each), for the A7 overlay figure.

    .. code-block:: python

        figure_overlays(overlay_subset(manifest), cache_file, 2, depths)
    """
    first = manifest.drop_duplicates("uuid").groupby("scope")["uuid"].min()
    return manifest[manifest["uuid"].isin(first)]


# ---------------------------------------------------------------------------------------------------------------------
# prepare_probes --scope bulk
# ---------------------------------------------------------------------------------------------------------------------


def write_bulk_stage(out: Path, rows: Sequence[CheckRow], extra: Mapping[str, Any], roots: V2Roots) -> None:
    """Write ``bulk/checks.csv`` and ``bulk/stage.json`` from the same acceptance rows (as :func:`write_stage`).

    .. code-block:: python

        write_bulk_stage(bulk_reports(roots), [a_row, b_row], extra, roots)
    """
    write_csv(out / "checks.csv", check_table(list(rows)), roots)
    payload = {"stage": STAGE, "scope": "bulk", "title": TITLE, "written_utc": now_utc(),
               "summary": {status: sum(row.status == status for row in rows) for status in STATUSES},
               "checks": [asdict(row) for row in rows], **dict(extra)}
    write_json(out / "stage.json", payload, roots)


def run_prepare_bulk(config: Path | str) -> dict[str, Any]:
    """The ``prepare_probes --scope bulk`` action: bulk labels, fingerprints, every V2-03B check, costs and V2-03B.

    .. code-block:: python

        run_prepare_bulk("configs/pilot_v2.yaml")["checks"]
    """
    started = time.perf_counter()
    cfg = load_v2_config(config)
    roots = v2_roots(cfg)
    v1, s, b = cohort.v1_config(cfg), cfg["data_plan"]["smoke"], cfg["data_plan"]["bulk"]
    out = guard_tree(roots, bulk_reports(roots))
    figures = out / "figures"
    revised, files = verified_cohort(cfg, roots)
    families = revised["families"]
    verified = Path(b["plan_verified"])
    plan = json.loads((verified / "stage.json").read_text())
    a_plan = next(c for c in plan["checks"] if c["id"] == "V2-03A")
    parents = pd.read_csv(verified / "orientation_parents.csv", keep_default_na=False, dtype=str)
    manifest, job = load_smoke_manifest(bulk_root(cfg, roots))
    if (job["slurm_job_id"] != os.environ.get("SLURM_JOB_ID") or job["config"]["sha256"] != sha256_file(config)
            or job["subset"] != b["subset"] or job["manifest"]["version"] != BULK_MANIFEST_VERSION
            or not manifest["manifest_version"].eq(BULK_MANIFEST_VERSION).all()):
        raise Refused("bulk manifest or generate record belongs to a different job, configuration or version")
    if b["subset"] is None and (job["backend"] != "gpu" or not torch.cuda.is_available()):
        raise Refused("full bulk checks require GPU generation and a CUDA device")
    structures = pd.DataFrame(job["structures"], columns=["uuid", "parent_uuid", "uvw", "path", "xyz_sha256",
                                                          "build_s", "atoms"])
    train = manifest[manifest["split"] == "train"].reset_index(drop=True)
    validation = manifest[manifest["split"] == "fresh_validation"].reset_index(drop=True)
    depths = [int(d) for d in s["depths_A"]]
    workers = worker_count(int(b["label_workers"]))
    v1_train = load_training_manifest(v1)
    # Read rates before anything reads the V1 archive stacks on this node (first reads from the file system).
    io_rates = {"first_read": read_rates(v1_train), "bulk_written": read_rates(train)}
    print(f"prepare_probes --scope bulk: {manifest['uuid'].nunique()} pools, {len(manifest)} views, {workers} "
          f"workers", flush=True)

    # Digests, scopes, registration.
    digests = bulk_digest_checks(manifest, structures, workers)
    experiment = orientation_pools(parents, manifest, v1_train)
    scopes = scope_checks(cfg, manifest, families, experiment)
    reg = registration(manifest)
    print(f"digests {int(digests['passed'].sum())}/{len(digests)}, scopes {int(scopes['passed'].sum())}/"
          f"{len(scopes)}, registration {int(reg['passed'].sum())}/{len(reg)}", flush=True)

    # Labels: A7 in worker processes into the bulk cache, then the smoke's readers on the cache.
    fingerprints = guard_tree(roots, bulk_labels(cfg, roots))
    cache_file = roots.guard(cache_path(fingerprints / "a7"))
    filled = fill_labels(label_requests(manifest, depths), cache_file, workers)
    print(f"labels: {filled['computed']} computed in {filled['wall_s']:.0f} s ({filled['tasks']} stacks)", flush=True)
    label_s = label_rate(train)
    with LabelCache.open(cache_file) as cache:
        frames, strengths = training_frames(train, cache)
        weight = measure_training_mass(frames, cache)
        val_frames, _ = training_frames(validation, cache)
        pairs, peaks = field_survival(train, cache, depths, float(s["match_radius_px"]))
        cache_summary = cache.summary()
    val_frames["split"] = "fresh_validation"
    edges = [float(e) for e in np.quantile(strengths, [1 / 3, 2 / 3])]
    survival = survival_summary(peaks, edges)
    panels = panel_ids(frames, v1["cohort"]["depth_bands_A"], b["version"], int(b["seed"]))
    t0 = time.perf_counter()
    eligibility = parallel_eligibility(manifest, workers)
    eligibility_s = time.perf_counter() - t0
    annulus = annulus_summary(eligibility)
    constructed = constructed_annulus()
    print(annulus.to_string(index=False), flush=True)

    # Training-only fingerprints and the fresh-validation frame table, written once under the V2 data root.
    frames_sha = write_once(fingerprints / "frames.csv", frames, roots)
    val_sha = write_once(fingerprints / "validation_frames.csv", val_frames, roots)
    target = {"version": b["version"], "scope": "bulk training frames only (training expansion + orientation zone "
                                                "axes; provisional, as the smoke's)",
              "target_weight": weight, "strength_bins": {"I_G_edges": edges, "names": ["weak", "middle", "strong"],
                                                         "rule": "terciles of accepted training-frame I_G"},
              "panels": panels.to_dict("records"), "frames_csv_sha256": frames_sha,
              "validation_frames_csv_sha256": val_sha,
              "a7_cache": {k: cache_summary[k] for k in ("path", "identity_key")}}
    target_sha = orient.write_once_text(roots.guard(fingerprints / "target_weight.json"),
                                        json.dumps(clean(target), indent=2, sort_keys=True, allow_nan=False) + "\n")
    for name in ("frames.csv", "validation_frames.csv", "target_weight.json"):
        fingerprint_path = roots.guard(fingerprints / name)
        if fingerprint_path.stat().st_mode & 0o222:
            fingerprint_path.chmod(0o444)

    # Views: V1's samplers on the bulk training pools plus the 21 V1 training quartets as rivals; moments; hardness.
    zone_uuid = train.loc[train["pool_kind"] == "zone", "uuid"].min()
    example = (str(zone_uuid if isinstance(zone_uuid, str) else train["uuid"].min()), 2, 260)
    st = smoke_settings(cfg, v1, example)
    combined = pd.concat([v1_train, train], ignore_index=True)
    stack_cache = StackCache(st.cache_bytes)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    encoder, _ = build_backbone(v1["backbone"], device)
    t0 = time.perf_counter()
    view_records, retrieval, examples = pair_hardness(combined, st, stack_cache, encoder, device,
                                                      int(s["encoder_batch"]), example)
    hardness_s = time.perf_counter() - t0
    bulk_uuids = set(train["uuid"])
    retrieval["bulk"] = retrieval["uuid"].isin(bulk_uuids)
    view_records["bulk"] = view_records["uuid"].isin(bulk_uuids)
    queries = retrieval[retrieval["bulk"]]
    summary = input_space_summary(queries)
    hardness = hardness_summary(queries)
    moments = count_moments(train, st, stack_cache)
    saturation = (view_records[view_records["bulk"]].groupby(["arm", "alpha", "role"])
                  .agg(views=("view_id", "size"), clipped_px_mean=("clipped_px", "mean"),
                       clipped_px_max=("clipped_px", "max"), zero_px_mean=("zero_px", "mean"),
                       zero_px_min=("zero_px", "min")).reset_index())
    # Orientation distances: each parent's V1 archive baselines against its bulk zone axes.
    v1_parents = v1_train[v1_train["uuid"].isin(experiment["parent_uuid"])].assign(
        pool_kind="parent", parent_uuid=lambda t: t["uuid"], orientation="unrotated")
    orient_manifest = pd.concat([v1_parents, train[train["scope"] == "orientation_extra"]], ignore_index=True)
    distinct = orientation_distances(orient_manifest, depths)

    # The bulk checks: PASS/FAIL rows decide V2-03B; RECORDED rows are reported.
    level = summary[summary["level"] == "slot"]
    physical = level[level["arm"] == "physical_fixed"]
    ratio = hardness[hardness["arm"] == "physical_fixed"].set_index(["slot", "space"])["ratio_median"]
    hardness_text = "; ".join(f"slot {k}: " + "/".join(f"{ratio[(k, sp)]:.2f}" for sp in SPACES) for k in (1, 2, 3))
    total = annulus[annulus["nominal_alpha_mrad"] == "all"].iloc[0]
    n_val = validation["uuid"].nunique()
    rows = [
        ("field and target digests", "pass", "all digest checks", int(digests["passed"].sum()), len(digests),
         bool(digests["passed"].all())),
        ("scopes, roles and splits = the verified plan; fresh test reserved; orientation experiment shape", "pass",
         "all scope checks", int(scopes["passed"].sum()), len(scopes), bool(scopes["passed"].all())),
        ("coordinate registration (q0 128/128, q step 0.02, probe centroid <= 0.5 px, probe sum)", "pass", len(reg),
         int(reg["passed"].sum()), None, bool(reg["passed"].all())),
        ("V1 sampler rules: every realized batch of both arms passed the trainer boundary (certificates incl.)",
         "pass", len(view_records), len(view_records), None, True),
        ("dose moments within 5 SE in every lambda bin", "pass", len(moments), int(moments["passed"].sum()), None,
         bool(moments["passed"].all())),
        ("physical own distance > Poisson-only own distance (noise ratio > 1, per slot)", "pass", 3,
         int((physical["noise_ratio"] > 1).sum()), None, bool((physical["noise_ratio"] > 1).all())),
        (("same-specimen retrieval at V1's noise-study bar (hit >= 0.95, rival/own p10 >= 1.05), per arm and slot; "
          f"rivals: all {combined['uuid'].nunique()} training pools"), "pass", len(level),
         int(level["meets_noise_study"].sum()), None, bool(level["meets_noise_study"].all())),
        (("A7 eligibility at the effective angle, every depth of every training pool: only annulus centers change, "
          "kept centers identical"), "pass", len(eligibility), int(eligibility["passed"].sum()), None,
         bool(eligibility["passed"].all())),
        ("the effective-angle accounting detects a constructed annulus center (one per alpha)", "pass",
         len(constructed), int(constructed["detected"].sum()), None, bool(constructed["detected"].all())),
        ("provisional training-only target weight", "pass", f"{75 * len(bulk_uuids)} frames",
         f"{len(frames)} frames, pos_weight {weight['pos_weight']:.1f}, {weight['empty_frames']} empty", None,
         len(frames) == 75 * len(bulk_uuids) and math.isfinite(weight["pos_weight"]) and weight["pos_weight"] > 0),
        ("fresh validation labelled (field 0, every alpha and depth)", "pass", f"{75 * n_val} frames",
         f"{len(val_frames)} frames, {int((val_frames['n_accepted'] == 0).sum())} empty", None,
         len(val_frames) == 75 * n_val),
        ("A7 annulus at the effective angle: candidates and changed labels", "recorded", "",
         (f"{int(total['annulus_candidates'])} annulus candidates in {int(total['frames_with_candidates'])} frames; "
          f"{int(total['changed_labels'])} changed labels across {int(total['frames_changed'])} frames "
          f"(lost {int(total['lost'])}, gained {int(total['gained'])}, modified {int(total['modified'])}); "
          f"nearest eligible candidate {total['nearest_gap_px']:.2f} px from the annulus"),
         None, True),
        ("saturation and zeros of realized bulk views", "recorded", "",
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
    subset = b.get("subset")
    b_ok = bool(checks.loc[checks["kind"] == "pass", "passed"].all()) and subset is None

    # Costs: data at V1, smoke and bulk-measured rates; the run matrix at the approved planning rates.
    op = plan["orientation_plan"]
    design = dataplan.design_counts(families, op["families"], op["zone_axes_selected"])
    v1_rates = dataplan.evidence_rates(cfg)
    smoke_stage = json.loads((Path(b["smoke_verified"]) / "stage.json").read_text())
    smoke_rates = v1_rates | smoke_stage["smoke"]["rates"]["smoke"]
    g = job["rates"]
    overhead_h = max(job["timing"]["wall_s"] - job["timing"]["generation_s"], 0.0) / 3600
    bulk_rates = v1_rates | {"basis": "bulk", "potential_s": g["potential_s"], "stack_s": g["stack_s"],
                             "stack_bytes": g["stack_bytes"], "label_s": label_s, "structure_s": g["structure_s"],
                             "stack_read_s": io_rates["first_read"]["stack_read_s"],
                             "plane_read_s": io_rates["first_read"]["plane_read_s"], "job_overhead_h": overhead_h}
    costs = pd.concat([dataplan.generation_costs(design, r) for r in (v1_rates, smoke_rates, bulk_rates)],
                      ignore_index=True)
    a = cfg["planning"]["assumptions"]
    planning = dataplan.planning_rates(cfg, v1_rates) | {"basis": "planning"}
    matrix = dataplan.run_matrix(cfg, design, planning, float(a["patch_cost_factor"]))
    previous = {name: float(pd.read_csv(Path(folder) / "run_matrix.csv").groupby("rates")["total_gpu_h"].sum()
                            .to_dict().get(name, math.nan))
                for name, folder in (("v1", verified), ("smoke", b["smoke_verified"]))}
    in_bulk = costs[costs["scope"].isin([*SCOPE_ROLE, "all"])]
    bulk_totals = {basis: c.groupby("unit")["quantity"].sum().to_dict() for basis, c in in_bulk.groupby("rates")}

    tables = {"bulk_checks": checks, "digests": digests, "scope_checks": scopes, "orientation_experiment": experiment,
              "registration": reg, "frames": frames, "validation_frames": val_frames, "field_pairs": pairs,
              "peak_survival": survival, "eligibility_effective_alpha": eligibility, "annulus_summary": annulus,
              "constructed_annulus": constructed, "subset_views": view_records, "retrieval": retrieval,
              "input_space_summary": summary, "hardness": hardness, "count_moments": moments,
              "saturation": saturation, "orientation_distances": distinct, "panels": panels,
              "generation_costs": costs, "run_matrix": matrix}
    written = {name: write_csv(out / f"{name}.csv", t, roots) for name, t in tables.items()}
    np.savez_compressed(roots.guard(out / "quartet_examples.npz"),
                        **{f"{arm}_windows": np.asarray(ex["windows"]) for arm, ex in examples.items()},
                        **{f"{arm}_roles": np.array(ex["roles"]) for arm, ex in examples.items()})
    example_view = train[train["uuid"] == example[0]].iloc[0]
    first_parent = experiment.loc[experiment["pool_kind"] == "zone", "parent_uuid"].iloc[0]
    overlays = figure_overlays(overlay_subset(manifest), cache_file, 2, depths)
    overlays.suptitle("Bulk frames at 2 mrad (one pool per scope) with A7 centers (cyan) and the beam radius (white)")
    figs = {"a7_overlays": overlays,
            "quartets": figure_quartets(examples, f"{example_view['pretty_formula']} {example_view['orientation']}, "
                                                  f"{example[1]} mrad, {example[2]} Å"),
            "orientations": figure_orientations(orient_manifest[orient_manifest["parent_uuid"] == first_parent], 2,
                                                depths),
            "dose_moments": figure_moments(moments), "view_distances": figure_distances(queries),
            "peak_survival": figure_survival(survival), "eligibility": figure_eligibility(eligibility, annulus),
            "coverage": figure_coverage(bulk_coverage(manifest, experiment, families))}
    figs["view_distances"].suptitle("Physical vs noise-only view distance (bulk queries; rivals include the 21 V1 "
                                    "specimens)")
    figs["dose_moments"].suptitle("Dose moments of a bulk orientation (200 replicas, median dose; error bars 5 SE)")
    figs["coverage"].suptitle("Bulk coverage (alpha 1/2/4 mrad, 25 depths; the fresh test reserved)")
    figure_paths = [save_figure(f, figures / f"{name}.png", roots) for name, f in figs.items()]

    passed = int(checks.loc[checks["kind"] == "pass", "passed"].sum())
    n_pass = int((checks["kind"] == "pass").sum())
    a_row = CheckRow(a_plan["id"], a_plan["status"], a_plan["expected"], a_plan["observed"], a_plan["inputs"],
                     a_plan["evidence"], f"carried from plan_data ({verified.name}); frozen files re-verified in this "
                                         f"run: {', '.join(f'{k} {v['sha256'][:12]}' for k, v in files.items())}")
    if subset is not None:
        note = f"development subset of {len(subset)} pools: V2-03B cannot pass on a subset"
    elif int(total["changed_labels"]) == 0:
        note = (f"{int(total['annulus_candidates'])} real annulus candidates and zero changed labels. "
                "The constructed case plants one center inside each 1/2/4 mrad annulus. Its removal at the larger "
                "beam radius is checked in constructed_annulus.csv.")
    else:
        note = (f"{int(total['annulus_candidates'])} annulus candidates, {int(total['changed_labels'])} changed labels "
                f"across {int(total['frames_changed'])} frames. {int(total['passed'])}/{len(eligibility)} frames "
                "satisfy the effective-angle check.")
    b_row = CheckRow(
        "V2-03B", "PASS" if b_ok else "FAIL",
        "every smoke check passes on the bulk data (training expansion, orientation zone axes, fresh validation; the "
        "fresh test reserved), with the effective-angle A7 check at every depth of every training pool; the data "
        "priced at bulk-measured rates and the run matrix at the approved planning rates",
        f"{passed}/{n_pass} bulk checks pass on {manifest['uuid'].nunique()} pools ({job['manifest']['stacks']} "
        f"stacks, {job['manifest']['rows']} views); A7 effective angle: {len(eligibility)} frames, "
        f"{int(total['annulus_candidates'])} annulus candidates, {int(total['changed_labels'])} changed labels across "
        f"{int(total['frames_changed'])} frames; bulk rates: potential {g['potential_s']:.2f} s, stack "
        f"{g['stack_s']:.3f} s, label {label_s:.3f} s; "
        f"bulk scope at bulk rates {bulk_totals['bulk'].get('GPU-h', 0):.2f} GPU-h, "
        f"{bulk_totals['bulk'].get('CPU-h', 0):.2f} CPU-h, {bulk_totals['bulk'].get('GB', 0):.1f} GB; run matrix at "
        f"planning rates {matrix['total_gpu_h'].sum():.2f} GPU-h",
        {"manifest_sha256": job["manifest"]["sha256"], "frames_csv_sha256": frames_sha,
         "validation_frames_csv_sha256": val_sha, "target_weight_sha256": target_sha,
         "a7_identity_key": cache_summary["identity_key"], "weights_sha256": v1["backbone"]["weights_sha256"],
         "generate_device": job["device_name"], "bulk_version": b["version"]},
        [str(out / "bulk_checks.csv"), str(out / "eligibility_effective_alpha.csv"),
         str(out / "generation_costs.csv"), str(out / "run_matrix.csv"), str(fingerprints / "target_weight.json"),
         *figure_paths], note)
    extra = {
        "bulk": {"version": b["version"], "subset": subset, "manifest": job["manifest"], "plan": job["plan"],
                 "generate": {"timing": job["timing"], "rates": job["rates"], "device": job["device_name"],
                              "scopes": job["scopes"]},
                 "structures": job["structures"], "checks": checks.to_dict("records"),
                 "annulus": annulus.to_dict("records"), "constructed_annulus": constructed.drop(
                     columns=["annulus_sites"]).to_dict("records"),
                 "labels": filled, "target_fingerprints": {
                     "frames_csv": {"path": str(fingerprints / "frames.csv"), "sha256": frames_sha},
                     "validation_frames_csv": {"path": str(fingerprints / "validation_frames.csv"), "sha256": val_sha},
                     "target_weight": {"path": str(fingerprints / "target_weight.json"), "sha256": target_sha},
                     "pos_weight": weight["pos_weight"], "strength_edges": edges},
                 "rates": {name: {k_: v for k_, v in r.items() if k_ != "sources"}
                           for name, r in (("v1", v1_rates), ("smoke", smoke_rates), ("bulk", bulk_rates),
                                           ("planning", planning))},
                 "costs_totals": {basis: c[c["scope"] == "total"].set_index("unit")["quantity"].to_dict()
                                  for basis, c in costs.groupby("rates")},
                 "bulk_scope_totals": bulk_totals,
                 "run_matrix": {"total_gpu_h": float(matrix["total_gpu_h"].sum()),
                                "ssl_gpu_h": float(matrix["ssl_gpu_h"].sum()),
                                "cpu_h": float(matrix["scoring_bootstrap_cpu_h"].sum()),
                                "patch_cost_factor": float(a["patch_cost_factor"]),
                                "ssl_step_s": float(a["ssl_step_s"]), "data_wait_s": float(a["data_wait_s"]),
                                "previous_total_gpu_h": previous},
                 "io": io_rates, "tables": written,
                 "timing": {"eligibility_s": eligibility_s, "hardness_s": hardness_s,
                            "prepare_wall_s": time.perf_counter() - started},
                 "host": platform.node(), "slurm_job_id": os.environ.get("SLURM_JOB_ID")},
        "decisions": {
            "orientation_shortfall": ("Iman, 2026-12-06 (option 1): accept the 41 zone axes v2-orient-v1 selected; "
                                      "mp-1027278 keeps its one qualifying axis [2 2 1]; the experiment has 62 pools "
                                      "over 21 families (20 x 3, mp-1027278 x 2)"),
            "planning_assumptions": ("Iman, 2026-12-06: patch_cost_factor 1.3 -> 1.13; new keys ssl_step_s 0.39 and "
                                     "data_wait_s 0.049 (the previous plan used V1's 0.365 s step and no wait); "
                                     "seconds per update = ssl_step_s x patch factor (patch runs) + data_wait_s"),
            "stage5_loader": cfg["planning"]["loader"],
        },
        "next": ("verify the job snapshot (verify_stage03_bulk.py); then Stage 5 SSL on the 63-family set and the "
                 "orientation experiment"),
    }
    write_bulk_stage(out, [a_row, b_row], extra, roots)
    print(checks[["check", "kind", "observed", "passed"]].to_string(index=False), flush=True)
    return {"checks": {a_row.id: a_row.status, b_row.id: b_row.status}, "bulk_checks": passed,
            "annulus_candidates": int(total["annulus_candidates"]), "changed_labels": int(total["changed_labels"]),
            "frames_changed": int(total["frames_changed"]),
            "wall_s": time.perf_counter() - started}
