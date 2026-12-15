"""Stage 2 smoke job: sampler statistics, archive parity, four-slot smoke stacks, restart test and smoke manifest.

Runs inside one GPU allocation (``slurm/stage02_generate_smoke.sbatch``) and writes the evidence that
``notebooks/stage02_smoke_generation_check.ipynb`` reviews on CPU:

.. code-block:: bash

    python -m dinoexplora_pilot generate_smoke --config configs/pilot.yaml
"""

import json
import os
import platform
import sys
import time
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd

from dinoexplora_pilot.audit import sha256_file
from dinoexplora_pilot.config import DEFAULT_CONFIG, PROJECT_ROOT, load_config
from dinoexplora_pilot.fields import displace, displacements, field_digest, field_statistics, group_normals
from dinoexplora_pilot.generate import (
    GenerationPlan,
    archive_stacks,
    file_facts,
    generate_group,
    load_catalog,
    load_specimen,
    publish_manifest,
    rho_label,
    sidecar_path,
    stack_path,
    view_rows,
)
from dinoexplora_pilot.physics import (
    Geometry,
    Refused,
    compute_targets,
    load_condition,
    make_potential,
    release_gpu_pool,
    resolve_optics,
    select_gpu,
    simulate_raw,
)
from dinoexplora_pilot.reporting import replace_atomically

STAGE_DIR = PROJECT_ROOT / "reports" / "stage_02"
OFFSET, CEILING = 7.55e-5, 2.02  # the project's fixed log window


def frozen_split(cfg: Mapping[str, Any]) -> pd.DataFrame:
    """The verified Stage 1 split, after checking its SHA-256 against the configuration.

    .. code-block:: python

        split = frozen_split(cfg)
    """
    path = Path(cfg["stage1"]["frozen"]) / "split.csv"
    digest = sha256_file(path)
    if digest != cfg["stage1"]["split_sha256"]:
        raise Refused(f"{path}: SHA-256 {digest} differs from the verified Stage 1 split")
    return pd.read_csv(path, keep_default_na=False)


def quartet_matrix(quartet: Mapping[str, Any]) -> dict[int, list[str]]:
    """Field index to the quartet conditions propagated on it (slot k reads field k).

    .. code-block:: python

        quartet_matrix(cfg["quartet"])  # {0: ['baseline'], 1: ['defocus_p_B', 'defocus_m_C'], ...}
    """
    return {int(s["field"]): list(s["conditions"]) for s in quartet["slots"]}


def quartet_triples(quartet: Mapping[str, Any]) -> list[tuple[str, int, str]]:
    """``(slot, field, condition)`` of every quartet stack and same-field audit control.

    .. code-block:: python

        quartet_triples(cfg["quartet"])[-1]  # ('audit', 0, 'alpha105_E')
    """
    triples = [(str(s["slot"]), int(s["field"]), c) for s in quartet["slots"] for c in s["conditions"]]
    return triples + [("audit", int(quartet["audit"]["field"]), c) for c in quartet["audit"]["conditions"]]


def log_window(stack: np.ndarray) -> np.ndarray:
    """The fixed log window of a ``(H, W, D)`` stack as ``(D, H·W)`` float64, one row per depth.

    .. code-block:: python

        w = log_window(f["dataMeas"][()])  # (25, 65536)
    """
    w = np.clip(np.log1p(np.asarray(stack, dtype=np.float64) / OFFSET) / np.log1p(CEILING / OFFSET), 0, 1)
    return np.ascontiguousarray(w.reshape(-1, w.shape[-1]).T)


def log_image_error(a: np.ndarray, b: np.ndarray) -> float:
    """Largest relative full-frame log-image L2 error over depths, ``‖W(a) − W(b)‖ / ‖W(b)‖`` (archive metric).

    .. code-block:: python

        assert log_image_error(x, x) == 0
    """
    wa, wb = log_window(a), log_window(b)
    return float((np.linalg.norm(wa - wb, axis=-1) / np.linalg.norm(wb, axis=-1)).max())


def max_rel_error(a: np.ndarray, b: np.ndarray) -> float:
    """Relative max-abs difference ``max |a − b| / max |b|`` (archive target metric).

    .. code-block:: python

        max_rel_error(generated_pots, archive_pots)
    """
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.abs(a - b).max() / np.abs(b).max())


def read_arrays(path: Path) -> dict[str, np.ndarray]:
    """``dataMeas``, ``dataProbe``, ``dataPots`` and ``dataQz`` of one training file (one open handle).

    .. code-block:: python

        arrays = read_arrays(Path(stack["path"]))
    """
    with h5py.File(path, "r") as f:
        return {key: f[key][()] for key in ("dataMeas", "dataProbe", "dataPots", "dataQz")}


def compare_stacks(generated: Mapping[str, np.ndarray], reference: Mapping[str, np.ndarray]) -> dict[str, Any]:
    """Parity metrics of a generated stack against a reference stack of the same field, optics and depths.

    .. code-block:: python

        metrics = compare_stacks(read_arrays(new_path), read_arrays(archive_path))
    """
    finite = np.isfinite(generated["dataQz"]) & np.isfinite(reference["dataQz"])
    probe_g = float(generated["dataProbe"].sum(dtype=np.float64))
    probe_r = float(reference["dataProbe"].sum(dtype=np.float64))
    return {"image_log_l2": log_image_error(generated["dataMeas"], reference["dataMeas"]),
            "meas_max_rel": max_rel_error(generated["dataMeas"], reference["dataMeas"]),
            "targets_max_rel": max_rel_error(generated["dataPots"], reference["dataPots"]),
            "targets_bitwise": bool(np.array_equal(generated["dataPots"], reference["dataPots"])),
            "meas_bitwise": bool(np.array_equal(generated["dataMeas"], reference["dataMeas"])),
            "probe_max_abs": float(np.abs(generated["dataProbe"].astype(np.float64) - reference["dataProbe"]).max()),
            "probe_sum": probe_g, "probe_sum_reference": probe_r, "probe_sum_rel": abs(probe_g - probe_r) / probe_r,
            "dataQz_max_abs": float(np.abs(generated["dataQz"] - reference["dataQz"])[finite].max())}


def repeat_floor(plan: GenerationPlan, specimen: Any, atoms: Any, condition: str, alpha: int,
                 reference: Mapping[str, np.ndarray]) -> dict[str, Any]:
    """Rebuild one stack in memory in this environment and compare it with ``reference`` (same-input repeat).

    .. code-block:: python

        floor = repeat_floor(plan, specimen, fields[0], "baseline", 2, read_arrays(path))
    """
    start = time.perf_counter()
    potential = make_potential(atoms, plan.geometry)
    _, data_pot, data_qz = compute_targets(potential, plan.geometry, plan.backend)
    effective, aberrations = resolve_optics(plan.specs[condition], specimen.uuid, alpha)
    cbeds, probe, _ = simulate_raw(potential, effective, aberrations, plan.geometry)
    del potential
    release_gpu_pool(plan.backend)
    # The writer's calibration: both arrays divided by the raw probe maximum.
    scale = np.divide(1, probe.max())
    rebuilt = {"dataMeas": cbeds * scale, "dataProbe": probe * scale, "dataPots": data_pot, "dataQz": data_qz}
    return compare_stacks(rebuilt, reference) | {"seconds": time.perf_counter() - start}


def _pass_summary(name: str, stacks: Sequence[Mapping[str, Any]], expected_written: int | None) -> dict[str, Any]:
    """Written/reused counts of one generation pass."""
    written = sum(not s["cache_hit"] for s in stacks)
    return {"pass": name, "stacks": len(stacks), "written": written, "reused": len(stacks) - written,
            "expected_written": expected_written,
            "passed": None if expected_written is None else written == expected_written}


def run_smoke(config: Path | str = DEFAULT_CONFIG) -> bool:
    """Run the Stage 2 smoke job and write its evidence under ``reports/stage_02/`` and the smoke dataset root.

    Steps: sampler statistics and field digests (CPU); three generation passes of the smoke quartets (first run,
    unchanged rerun, rerun after a simulated interruption); parity of every generated stack and an in-memory repeat
    against the archive; the smoke manifest of generated and archive views, published atomically.

    Returns
    -------
    bool
        True when every part of the job passes; the notebook turns the evidence into S2-01..S2-03.

    .. code-block:: python

        ok = run_smoke("configs/pilot.yaml")
    """
    started = time.perf_counter()
    cfg = load_config(config)
    gen, smoke, quartet, sources = cfg["generation"], cfg["generation"]["smoke"], cfg["quartet"], cfg["sources"]
    tol = gen["tolerances"]
    geometry = Geometry()
    device_name = select_gpu()
    print(f"generate_smoke on {platform.node()} (SLURM_JOB_ID={os.environ.get('SLURM_JOB_ID')}), GPU {device_name}, "
          f"python {sys.executable}", flush=True)

    # Inputs: the verified split, catalog, structures, archive and the five condition files.
    split = frozen_split(cfg).set_index("uuid")
    uuids = list(smoke["uuids"])
    not_train = [u for u in uuids if split["split"].get(u) != "train"]
    if not_train:
        raise Refused(f"smoke specimens must be training specimens of the frozen split: {not_train}")
    catalog = load_catalog(sources["catalog"])
    xyz_manifest = pd.read_csv(sources["xyz_manifest"])
    archive = json.loads(Path(sources["archive_manifest"]).read_text())
    archive_root = Path(sources["archive_manifest"]).parent
    conditions_dir = Path(gen["conditions_dir"])
    recorded = archive["settings"]["simulation"]["condition_files_sha256"]
    observed = {c: sha256_file(conditions_dir / f"{c}.json") for c in recorded}
    if observed != recorded:
        raise Refused(f"condition files differ from the archive record: {observed} vs {recorded}")
    specs = {c: load_condition(conditions_dir / f"{c}.json") for c in recorded}
    specimens = {u: load_specimen(catalog, xyz_manifest, Path(cfg["paths"]["xyz"]), u, geometry) for u in uuids}
    rho, draw_id, master_seed = float(quartet["rho"]), int(quartet["draw_id"]), int(gen["master_seed"])

    # S2-01 statistics and the field digests of every archived correlation (sampler parity, CPU only).
    statistics, digests = [], []
    for uuid, specimen in specimens.items():
        normals = group_normals(master_seed, uuid, draw_id, len(specimen.beam))
        for r in smoke["statistics_rhos"]:
            role = "pool" if float(r) == rho else "toy control"
            statistics += [{"uuid": uuid, "rho": float(r), "role": role, **row}
                           for row in field_statistics(specimen.sigmas, r, displacements(specimen.sigmas, r, normals))]
        for r in archive["settings"]["simulation"]["rhos"]:
            computed = [field_digest(displace(specimen.beam, u)) for u in displacements(specimen.sigmas, r, normals)]
            stored = archive["rng"]["field_digests"][f"{uuid}/draw{draw_id}/{rho_label(r)}"]
            digests += [{"uuid": uuid, "rho": float(r), "field": k, "computed": c, "archive": s, "match": c == s}
                        for k, (c, s) in enumerate(zip(computed, stored))]
    statistics, digests = pd.DataFrame(statistics), pd.DataFrame(digests)
    print(f"S2-01 statistics: {int(statistics['passed'].sum())}/{len(statistics)} within tolerance; field digests "
          f"{int(digests['match'].sum())}/{len(digests)} equal the archive", flush=True)

    # Generation: first pass, unchanged rerun, rerun after a simulated interruption.
    plan = GenerationPlan(Path(cfg["paths"]["pilot"]) / smoke["root_name"], specs, geometry, master_seed, "gpu",
                          device_name)
    matrix, alphas = quartet_matrix(quartet), [int(a) for a in smoke["alphas_mrad"]]

    def run_pass() -> list[dict[str, Any]]:
        return [s for u in uuids for s in generate_group(plan, specimens[u], draw_id, rho, alphas, matrix)]

    first = run_pass()
    second = run_pass()
    probe = smoke["restart_probe"]
    target = stack_path(plan.root, probe["uuid"], draw_id, rho, int(probe["field"]), probe["condition"],
                        specimens[probe["uuid"]].row(alphas[0])["sim_id"])
    before = read_arrays(target)
    sidecar_path(target).unlink()
    stale = target.with_name(f"{target.name}.tmp-smoke-interrupted")
    stale.write_bytes(b"partial write left by an interrupted job")
    third = run_pass()
    after = read_arrays(target)
    rewritten = [s for s in third if not s["cache_hit"]]
    restart = pd.DataFrame([
        _pass_summary("first", first, None),
        _pass_summary("unchanged rerun", second, 0),
        _pass_summary("after deleting one sidecar and leaving a stale temporary file", third, 1)
        | {"rewritten": ";".join(Path(s["path"]).relative_to(plan.root).as_posix() for s in rewritten),
           "rewritten_is_probe": [Path(s["path"]) for s in rewritten] == [target],
           "stale_removed": not stale.exists(),
           "rewritten_meas_max_abs": float(np.abs(after["dataMeas"] - before["dataMeas"]).max()),
           "rewritten_targets_max_abs": float(np.abs(after["dataPots"] - before["dataPots"]).max())},
    ])
    print(restart.to_string(index=False), flush=True)

    # Parity of every generated stack against its archive stack, plus an in-memory repeat of the primary one.
    entries = pd.DataFrame(archive["entries"])
    primary = smoke["parity"]
    parity = []
    for stack in third:
        match = entries[(entries["uuid"] == stack["uuid"]) & np.isclose(entries["rho"], rho)
                        & (entries["draw_id"] == draw_id) & (entries["field"] == stack["field"])
                        & (entries["condition"] == stack["condition"])
                        & (entries["nominal_alpha_mrad"] == stack["nominal_alpha_mrad"])]
        if len(match) != 1:
            raise Refused(f"no unique archive stack for {stack['path']}")
        reference = read_arrays(archive_root / match.iloc[0]["path"])
        metrics = compare_stacks(read_arrays(Path(stack["path"])), reference)
        is_primary = (stack["uuid"] == primary["uuid"] and stack["field"] == int(primary["field"])
                      and stack["condition"] == primary["condition"]
                      and stack["nominal_alpha_mrad"] == int(primary["alpha_mrad"]))
        field_match = stack["field_sha256"] == match.iloc[0]["field_sha256"]
        within = (metrics["image_log_l2"] <= tol["image_log_l2"] and metrics["targets_max_rel"] <= tol["targets_max_rel"]
                  and metrics["probe_sum_rel"] <= tol["probe_sum_rel"])
        parity.append({"comparison": "generated vs archive", "primary": is_primary, "uuid": stack["uuid"],
                       "field": stack["field"], "condition": stack["condition"],
                       "nominal_alpha_mrad": stack["nominal_alpha_mrad"], "field_sha256": stack["field_sha256"],
                       "field_sha256_match": field_match,
                       "targets_sha256_match": stack["targets_sha256"] == match.iloc[0]["targets_sha256"], **metrics,
                       "tol_image_log_l2": tol["image_log_l2"], "tol_targets_max_rel": tol["targets_max_rel"],
                       "tol_probe_sum_rel": tol["probe_sum_rel"], "passed": bool(field_match and within)})
        if is_primary:
            specimen = specimens[stack["uuid"]]
            normals = group_normals(master_seed, specimen.uuid, draw_id, len(specimen.beam))
            atoms = displace(specimen.beam, displacements(specimen.sigmas, rho, normals)[stack["field"]])
            floor = repeat_floor(plan, specimen, atoms, stack["condition"], stack["nominal_alpha_mrad"],
                                 read_arrays(Path(stack["path"])))
            parity.append({"comparison": "in-memory repeat vs generated (this environment)", "primary": True,
                           "uuid": stack["uuid"], "field": stack["field"], "condition": stack["condition"],
                           "nominal_alpha_mrad": stack["nominal_alpha_mrad"], "field_sha256": stack["field_sha256"],
                           **floor, "passed": None})
    parity = pd.DataFrame(parity)
    archive_floor = {k: archive["parity"][k] for k in ("repeat_image_error", "repeat_targets_error", "image_error",
                                                       "targets_error")}
    print(parity[["comparison", "uuid", "field", "condition", "image_log_l2", "targets_max_rel", "probe_sum_rel",
                  "passed"]].to_string(index=False), flush=True)

    # Smoke manifest: the generated views and the checksum-verified archive views of the same specimens.
    references = archive_stacks(archive, archive_root, uuids, cfg["cohort"]["alphas_mrad"], quartet_triples(quartet),
                                rho, draw_id)
    slots = {(int(s["field"]), c): str(s["slot"]) for s in quartet["slots"] for c in s["conditions"]}
    rows = []
    for stack in [s | {"slot": slots[s["field"], s["condition"]]} for s in third] + references:
        specimen = specimens[stack["uuid"]]
        meta = split.loc[stack["uuid"]].to_dict() | {"xyz_sha256": specimen.xyz_sha256, "sigma_A": ";".join(
            f"{s:g}" for s in np.unique(specimen.sigmas))}
        rows += view_rows(stack, meta, file_facts(Path(stack["path"]), geometry), geometry)
    manifest = pd.DataFrame(rows)
    published = publish_manifest(manifest, plan.root / "manifest.parquet")
    print(f"manifest: {published['rows']} views, {published['stacks']} stacks -> {published['path']}", flush=True)

    # Timing, storage and the job record.
    primary_rows = parity[(parity["comparison"] == "generated vs archive") & parity["primary"]]
    timed = pd.DataFrame(first)
    built = timed.drop_duplicates("potential_id")
    timing = {"potential_mean_s": float((built["potential_s"] + built["targets_s"]).mean()),
              "stack_mean_s": float((timed["propagate_s"] + timed["write_s"]).mean()),
              "gpu_pool_peak_bytes": int(timed["gpu_pool_bytes"].max()),
              "bytes_per_stack": float(timed["bytes"].mean())}
    # Held-out generation: one potential and one stack per nominal alpha for each validation/test specimen.
    heldout = int(split["split"].isin(["validation", "test"]).sum())
    timing |= {"pilot_potentials": heldout, "pilot_stacks": heldout * len(cfg["cohort"]["alphas_mrad"])}
    timing["pilot_projection_gpu_s"] = (timing["pilot_potentials"] * timing["potential_mean_s"]
                                        + timing["pilot_stacks"] * timing["stack_mean_s"])
    smoke_bytes = sum(p.stat().st_size for p in plan.root.rglob("*") if p.is_file())
    parts = {"statistics": bool(statistics["passed"].all()), "field_digests": bool(digests["match"].all()),
             "parity": bool(parity["passed"].dropna().astype(bool).all()),
             "primary_parity": primary_rows["passed"].tolist() == [True],
             "restart": bool(restart["passed"].dropna().astype(bool).all() and restart["stale_removed"].dropna().all()
                             and restart["rewritten_is_probe"].dropna().all()),
             "archive_references_verified": all(r["sha256_verified"] and r["sidecar_consistent"] for r in references),
             "manifest_published": True}
    job = {
        "written_utc": datetime.now(UTC).isoformat(timespec="seconds"), "host": platform.node(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "python": sys.executable, "device_name": device_name,
        "config": {"path": str(config), "sha256": sha256_file(config)}, "generator": plan.generator,
        "smoke_root": str(plan.root), "smoke_bytes": smoke_bytes, "manifest": published,
        "manifest_json": str(plan.root / "manifest.json"), "archive_parity_floor": archive_floor,
        "tolerances": tol, "timing": timing, "wall_s": time.perf_counter() - started, "parts": parts,
        "ok": all(parts.values()),
    }
    STAGE_DIR.mkdir(parents=True, exist_ok=True)
    for name, table in (("field_statistics", statistics), ("field_digests", digests), ("parity", parity),
                        ("restart", restart), ("stacks", pd.DataFrame(first + second + third).assign(
                            pass_index=[1] * len(first) + [2] * len(second) + [3] * len(third)))):
        replace_atomically(STAGE_DIR / f"{name}.csv", table.to_csv(index=False, lineterminator="\n"))
    replace_atomically(plan.root / "manifest.json", json.dumps(job, indent=2, default=str) + "\n")
    replace_atomically(STAGE_DIR / "smoke_job.json", json.dumps(job, indent=2, default=str) + "\n")
    print(json.dumps({"parts": parts, "timing": timing, "smoke_bytes": smoke_bytes,
                      "wall_s": round(job["wall_s"], 1)}, indent=1))
    print(f"evidence in {STAGE_DIR}; review with notebooks/stage02_smoke_generation_check.ipynb")
    return job["ok"]
