"""Resumable generator and indexer of clean physical cases, and the dataset manifest.

Generated stacks use the archive layout under a dataset root,
``sim/<uuid>/draw<d>/rho<ρ>/field<k>/<condition>/<sim_id>_training.h5``, each with a JSON sidecar written last. A
stack is reused only when its sidecar carries the same identity (structure, sampler, field, optics, recipe and
generator code) and the file's size and SHA-256 match; a sidecar with another identity is refused, so an incompatible
recipe needs a new dataset version. Each field's potential and ``dataPots`` are built once and shared by its optics.

The manifest has one row per physical view (one exit depth of one stack) with stable logical, pool, field,
candidate, view and target IDs, and is published atomically as Zstandard Parquet.

.. code-block:: python

    plan = GenerationPlan(root, specs, Geometry(), master_seed=20261129, backend="gpu", device_name=name)
    stacks = generate_group(plan, specimen, draw_id=0, rho=0.95, alphas=[2], matrix={0: ["baseline"]})
"""

import hashlib
import json
import os
import time
import uuid as uuidlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

import abtem
import h5py
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from ase import Atoms

from dinoexplora_pilot.audit import sha256_file
from dinoexplora_pilot.config import PROJECT_ROOT
from dinoexplora_pilot.fields import (
    SAMPLER_VERSION,
    STREAMS,
    displace,
    displacements,
    field_digest,
    group_normals,
    stream_seed,
)
from dinoexplora_pilot.physics import (
    NOMINAL_ALPHAS,
    RECIPE,
    Geometry,
    Refused,
    array_digest,
    check,
    compute_targets,
    gpu_pool_bytes,
    make_potential,
    read_prismatic_xyz,
    recipe_settings,
    release_gpu_pool,
    resolve_optics,
    simulate_raw,
    synchronize,
    to_beam_frame,
    validate_training_file,
    write_json_replace,
    write_training_file,
)

GENERATOR_VERSION = "pilot-generator-v1"
MANIFEST_VERSION = "pilot-manifest-v1"
# Modules whose code determines the bytes of a generated stack.
GENERATOR_MODULES = ("physics.py", "fields.py")
PACKAGE_DIR = Path(__file__).resolve().parent
MANIFEST_REQUIRED = ("logical_id", "pool_id", "field_id", "candidate_id", "view_id", "target_id", "uuid", "split",
                     "family_id", "sim_id", "role", "source", "path", "meas_key", "probe_key", "target_key",
                     "file_sha256", "field_sha256", "targets_sha256", "xyz_sha256", "nominal_alpha_mrad",
                     "semiangle_effective_mrad", "aberrations_json", "depth_A", "depth_index", "probe_sum")


def generator_identity() -> dict[str, Any]:
    """Generator version, SHA-256 of the modules that determine a stack's bytes and of ``uv.lock``, and versions.

    .. code-block:: python

        generator_identity()["sources_sha256"]["physics.py"]
    """
    return {"version": GENERATOR_VERSION,
            "sources_sha256": {name: sha256_file(PACKAGE_DIR / name) for name in GENERATOR_MODULES},
            "uv_lock_sha256": sha256_file(PROJECT_ROOT / "uv.lock"), "abtem_version": abtem.__version__,
            "numpy_version": np.__version__}


def short_hash(*parts: Any) -> str:
    """First 16 hex digits of the SHA-256 of the canonical JSON of ``parts``.

    .. code-block:: python

        pool_id = "pool-" + short_hash(xyz_sha256, sigma, SAMPLER_VERSION, 20261129, 0, 0.95)
    """
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()[:16]


# ---------------------------------------------------------------------------------------------------------------------
# Specimens
# ---------------------------------------------------------------------------------------------------------------------


def load_catalog(path: Path | str) -> pd.DataFrame:
    """The legacy catalog with ``uuid`` as text and the nominal ``sim_id`` of each row.

    .. code-block:: python

        catalog = load_catalog(cfg["sources"]["catalog"])
    """
    catalog = pd.read_pickle(path)
    catalog["uuid"] = catalog["uuid"].astype(str)
    catalog["sim_id"] = catalog["filenameOutput"].map(lambda p: PurePosixPath(p).name.removesuffix("_prismatic.h5"))
    return catalog


@dataclass
class Specimen:
    """One specimen's catalog rows (one per nominal α), corrected XYZ and equilibrium beam-frame atoms.

    .. code-block:: python

        specimen = load_specimen(catalog, xyz_manifest, xyz_root, uuid, Geometry())
        specimen.row(2)["sim_id"]
    """

    uuid: str
    rows: pd.DataFrame
    xyz: Path
    xyz_sha256: str
    beam: Atoms
    sigmas: np.ndarray

    def row(self, alpha: int) -> pd.Series:
        """The catalog row of nominal α ``alpha``."""
        return self.rows[self.rows["probeSemiangle"] == alpha].iloc[0]


def load_specimen(catalog: pd.DataFrame, xyz_manifest: pd.DataFrame, xyz_root: Path, uuid: str,
                  geometry: Geometry) -> Specimen:
    """Catalog rows, verified corrected XYZ and beam-frame atoms of one uuid.

    Raises
    ------
    Refused
        If the rows are not one per nominal α, differ from the recipe geometry, or the XYZ bytes differ from the
        structure manifest.

    .. code-block:: python

        specimen = load_specimen(catalog, pd.read_csv(xyz_manifest), Path(cfg["paths"]["xyz"]), uuid, Geometry())
    """
    rows = catalog[catalog["uuid"] == uuid].sort_values("probeSemiangle")
    if rows["probeSemiangle"].tolist() != list(NOMINAL_ALPHAS):
        raise Refused(f"{uuid}: expected one catalog row per alpha {NOMINAL_ALPHAS}")
    a, b, c = geometry.cell
    for row in rows.itertuples():
        ok = (row.E0 == geometry.energy_kev and row.sliceThickness == geometry.slice_thickness
              and row.numSlices == geometry.planes_per_output and list(row.cell_size) == [a, b, c]
              and list(row.no_pixels) == [geometry.gpts] * 2
              and abs(row.realspacePixelSizeX - a / geometry.gpts) < 1e-5
              and abs(row.realspacePixelSizeY - b / geometry.gpts) < 1e-5)
        if not ok:
            raise Refused(f"{uuid}/{row.sim_id}: catalog parameters differ from the recipe geometry {geometry}")
    entry = xyz_manifest.set_index("uuid").loc[uuid]
    path = Path(xyz_root) / entry["xyz"]
    atoms, sigmas, sha = read_prismatic_xyz(path)
    if sha != entry["xyz_sha256"]:
        raise Refused(f"{path}: SHA-256 {sha} differs from the structure manifest {entry['xyz_sha256']}")
    check(tuple(atoms.cell.lengths()) == geometry.cell, f"{path}: cell {atoms.cell.lengths()} != recipe")
    check(len(sigmas) == len(atoms), f"{path}: {len(sigmas)} sigmas for {len(atoms)} atoms")
    return Specimen(uuid, rows, path, sha, to_beam_frame(atoms), sigmas)


# ---------------------------------------------------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------------------------------------------------


@dataclass
class GenerationPlan:
    """Settings shared by every stack under one dataset root.

    .. code-block:: python

        plan = GenerationPlan(pilot / "smoke", specs, Geometry(), 20261129, "gpu", "NVIDIA A100-SXM4-80GB")
    """

    root: Path
    specs: dict[str, dict[str, Any]]
    geometry: Geometry
    master_seed: int
    backend: str
    device_name: str = ""
    generator: dict[str, Any] = field(default_factory=generator_identity)


def rho_label(rho: float) -> str:
    """Directory name of a correlation: ``0.95 -> "rho0.95"``, ``1.0 -> "rho1"``.

    .. code-block:: python

        assert rho_label(0.95) == "rho0.95"
    """
    label = f"{float(rho):g}"
    if float(label) != float(rho):
        raise ValueError(f"rho {rho!r} needs more than 6 significant digits")
    return f"rho{label}"


def stack_path(root: Path, uuid: str, draw_id: int, rho: float, field_index: int, condition: str, sim_id: str
               ) -> Path:
    """``<root>/sim/<uuid>/draw<d>/rho<ρ>/field<k>/<condition>/<sim_id>_training.h5``.

    .. code-block:: python

        path = stack_path(root, uuid, 0, 0.95, 1, "defocus_p_B", sim_id)
    """
    return (Path(root) / "sim" / uuid / f"draw{draw_id}" / rho_label(rho) / f"field{field_index}" / condition
            / f"{sim_id}_training.h5")


def sidecar_path(path: Path) -> Path:
    """The JSON record next to a training file."""
    return Path(path).with_suffix(".json")


def stack_identity(plan: GenerationPlan, specimen: Specimen, draw_id: int, rho: float, field_sha256: str,
                   condition: str, alpha: int) -> dict[str, Any]:
    """Everything that determines one stack's bytes: XYZ, sampler, field, optics, recipe and generator.

    .. code-block:: python

        identity = stack_identity(plan, specimen, 0, 0.95, digests[1], "defocus_p_B", 2)
    """
    effective, aberrations = resolve_optics(plan.specs[condition], specimen.uuid, alpha)
    seeds = {s: f"{stream_seed(plan.master_seed, specimen.uuid, draw_id, s):064x}" for s in STREAMS}
    identity = {"uuid": specimen.uuid, "sim_id": specimen.row(alpha)["sim_id"], "nominal_alpha_mrad": int(alpha),
                "xyz_sha256": specimen.xyz_sha256, "field_sha256": field_sha256,
                "sampler": {"version": SAMPLER_VERSION, "master_seed": int(plan.master_seed), "draw_id": int(draw_id),
                            "rho": float(rho), "axes": "xyz", "stream_seeds": seeds},
                "condition": plan.specs[condition], "semiangle_effective_mrad": effective, "aberrations": aberrations,
                "recipe": RECIPE, "settings": recipe_settings(plan.geometry), "generator": plan.generator}
    return json.loads(json.dumps(identity))  # normalise tuples and floats exactly as they are stored


def reusable_record(path: Path, identity: Mapping[str, Any]) -> dict[str, Any] | None:
    """The sidecar of a complete stack that can be reused, or None if the stack must be (re)written.

    Raises
    ------
    Refused
        If the sidecar was written with another identity.

    .. code-block:: python

        record = reusable_record(path, identity)
    """
    side = sidecar_path(path)
    if not side.is_file():
        return None
    record = json.loads(side.read_text())
    stored = record["identity"]
    differing = sorted(k for k in set(stored) | set(identity) if stored.get(k) != identity.get(k))
    if differing:
        raise Refused(f"{path}: written with another identity (differs in {differing}); use a new dataset version")
    entry = record["file"]
    if not path.is_file() or path.stat().st_size != entry["size"] or sha256_file(path) != entry["sha256"]:
        return None
    return record


def write_field(plan: GenerationPlan, specimen: Specimen, atoms: Atoms,
                todo: Sequence[tuple[int, str, Path, dict[str, Any]]]) -> dict[tuple[int, str], dict[str, Any]]:
    """Build one field's potential and targets once, then write and validate each stack of ``todo``.

    Stale temporary files next to a stack are removed before it is written; the sidecar is published last, so a
    stack without one is never reused.

    .. code-block:: python

        records = write_field(plan, specimen, fields[k], [(2, "baseline", path, identity)])
    """
    start = time.perf_counter()
    potential = make_potential(atoms, plan.geometry)
    synchronize(plan.backend)
    potential_s = time.perf_counter() - start
    start = time.perf_counter()
    qz, data_pot, data_qz = compute_targets(potential, plan.geometry, plan.backend)
    synchronize(plan.backend)
    targets_s = time.perf_counter() - start
    targets_sha, potential_id = array_digest(data_pot), str(uuidlib.uuid4())
    records = {}
    try:
        for alpha, condition, path, identity in todo:
            path.parent.mkdir(parents=True, exist_ok=True)
            sidecar_path(path).unlink(missing_ok=True)
            for stale in path.parent.glob("*.tmp-*"):
                stale.unlink()
            start = time.perf_counter()
            cbeds, probe, module = simulate_raw(potential, identity["semiangle_effective_mrad"],
                                                identity["aberrations"], plan.geometry)
            middle = time.perf_counter()
            pool_bytes = gpu_pool_bytes(plan.backend)
            sha, size, nonfinite = write_training_file(path, specimen.row(alpha), cbeds, probe, qz, data_pot, data_qz,
                                                       plan.geometry)
            record = {"identity": identity, "targets_sha256": targets_sha, "potential_id": potential_id,
                      "file": {"path": str(path.relative_to(plan.root)), "sha256": sha, "size": size,
                               "dataQz_nonfinite": nonfinite},
                      "backend": plan.backend, "device_name": plan.device_name, "array_module": module,
                      "gpu_pool_bytes": pool_bytes, "written": time.time(),
                      "timings_s": {"potential_s": potential_s, "targets_s": targets_s,
                                    "propagate_s": middle - start, "write_s": time.perf_counter() - middle}}
            write_json_replace(sidecar_path(path), record)
            records[alpha, condition] = record
    finally:
        del potential
        release_gpu_pool(plan.backend)
    return records


def generate_group(plan: GenerationPlan, specimen: Specimen, draw_id: int, rho: float, alphas: Sequence[int],
                   matrix: Mapping[int, Sequence[str]], log: Callable[[str], None] = print) -> list[dict[str, Any]]:
    """Write every missing stack of one pool ``(uuid, draw, ρ)``; return one entry per field, α and condition.

    Parameters
    ----------
    plan : GenerationPlan
        Dataset root and shared settings.
    specimen : Specimen
        Equilibrium structure and σ.
    draw_id, rho : int, float
        Pool identity with the plan's master seed.
    alphas : Sequence[int]
        Nominal semiangles to propagate.
    matrix : Mapping[int, Sequence[str]]
        Field index (= private stream ``slot-<k>``) to the conditions propagated on it.
    log : Callable[[str], None]
        Progress printer.

    Returns
    -------
    list[dict[str, Any]]
        Stack entries with path, digests, optics, ``cache_hit`` and timings.

    .. code-block:: python

        stacks = generate_group(plan, specimen, 0, 0.95, [2], {0: ["baseline"], 1: ["defocus_p_B", "defocus_m_C"]})
    """
    normals = group_normals(plan.master_seed, specimen.uuid, draw_id, len(specimen.beam))
    fields = [displace(specimen.beam, u) for u in displacements(specimen.sigmas, rho, normals)]
    digests = [field_digest(f) for f in fields]
    check(len({digests[k] for k in matrix}) == len(matrix), f"{specimen.uuid}: requested fields are not distinct")
    entries = []
    for k, conditions in matrix.items():
        start = time.perf_counter()
        records, todo = {}, []
        for alpha in alphas:
            for condition in conditions:
                path = stack_path(plan.root, specimen.uuid, draw_id, rho, k, condition, specimen.row(alpha)["sim_id"])
                identity = stack_identity(plan, specimen, draw_id, rho, digests[k], condition, alpha)
                record = reusable_record(path, identity)
                if record is None:
                    todo.append((alpha, condition, path, identity))
                else:
                    records[alpha, condition] = record
        hits = set(records)
        if todo:
            records |= write_field(plan, specimen, fields[k], todo)
        for alpha in alphas:
            for condition in conditions:
                record = records[alpha, condition]
                identity = record["identity"]
                entries.append({
                    "source": "generated", "uuid": specimen.uuid, "draw_id": draw_id, "rho": float(rho), "field": k,
                    "condition": condition, "nominal_alpha_mrad": alpha, "sim_id": identity["sim_id"],
                    "path": str(plan.root / record["file"]["path"]), "sha256": record["file"]["sha256"],
                    "bytes": record["file"]["size"], "field_sha256": identity["field_sha256"],
                    "targets_sha256": record["targets_sha256"], "potential_id": record["potential_id"],
                    "semiangle_effective_mrad": identity["semiangle_effective_mrad"],
                    "aberrations_json": json.dumps(identity["aberrations"], sort_keys=True),
                    "cache_hit": (alpha, condition) in hits, **record["timings_s"],
                    "gpu_pool_bytes": record.get("gpu_pool_bytes"), "backend": record["backend"],
                    "device_name": record["device_name"], "generator_version": identity["generator"]["version"],
                    "sampler_version": identity["sampler"]["version"], "master_seed": identity["sampler"]["master_seed"],
                    "stream": f"slot-{k}"})
        log(f"{specimen.uuid[:8]} draw{draw_id} {rho_label(rho)} field{k}: {len(todo)} written, {len(hits)} reused "
            f"({time.perf_counter() - start:.1f} s)")
    return entries


# ---------------------------------------------------------------------------------------------------------------------
# Archive references and the manifest
# ---------------------------------------------------------------------------------------------------------------------


def archive_stacks(manifest: Mapping[str, Any], archive_root: Path, uuids: Sequence[str], alphas: Sequence[int],
                   wanted: Sequence[tuple[str, int, str]], rho: float, draw_id: int) -> list[dict[str, Any]]:
    """Stack entries for archive files, with their SHA-256 recomputed and their sidecars read.

    Parameters
    ----------
    manifest : Mapping[str, Any]
        ``rho_grid_v1/run_manifest.json``.
    archive_root : Path
        Its directory.
    uuids, alphas : Sequence
        Specimens and nominal semiangles.
    wanted : Sequence[tuple[str, int, str]]
        ``(slot, field, condition)`` triples, e.g. ``("1", 1, "defocus_p_B")`` or ``("audit", 0, "astig_D")``.
    rho, draw_id : float, int
        Pool.

    .. code-block:: python

        refs = archive_stacks(manifest, archive_root, [uuid], [1, 2, 4], [("0", 0, "baseline")], 0.95, 0)
    """
    entries = pd.DataFrame(manifest["entries"])
    pool = entries[np.isclose(entries["rho"], rho) & (entries["draw_id"] == draw_id)]
    out = []
    for uuid in uuids:
        for alpha in alphas:
            for slot, field_index, condition in wanted:
                match = pool[(pool["uuid"] == uuid) & (pool["nominal_alpha_mrad"] == alpha)
                             & (pool["field"] == field_index) & (pool["condition"] == condition)]
                if len(match) != 1:
                    raise Refused(f"archive has {len(match)} entries for {uuid} alpha {alpha} field {field_index} "
                                  f"{condition}")
                entry = match.iloc[0]
                path = Path(archive_root) / entry["path"]
                record = json.loads(sidecar_path(path).read_text())
                identity = record["identity"]
                out.append({
                    "source": "archive", "slot": slot, "uuid": uuid, "draw_id": draw_id, "rho": float(rho),
                    "field": field_index, "condition": condition, "nominal_alpha_mrad": alpha,
                    "sim_id": entry["sim_id"], "path": str(path), "sha256": entry["sha256"],
                    "sha256_verified": sha256_file(path) == entry["sha256"], "bytes": int(entry["size"]),
                    "field_sha256": entry["field_sha256"], "targets_sha256": entry["targets_sha256"],
                    "sidecar_consistent": (identity["field_sha256"] == entry["field_sha256"]
                                           and record["targets_sha256"] == entry["targets_sha256"]
                                           and record["file"]["sha256"] == entry["sha256"]),
                    "potential_id": entry["potential_id"],
                    "semiangle_effective_mrad": float(entry["semiangle_effective_mrad"]),
                    "aberrations_json": json.dumps(json.loads(entry["aberrations_json"]), sort_keys=True),
                    "backend": record["backend"], "device_name": record["device_name"],
                    "generator_version": f"archive:{manifest['run_id']}",
                    "sampler_version": identity["sampler"]["version"],
                    "master_seed": identity["sampler"]["master_seed"], "stream": f"slot-{field_index}"})
    return out


def file_facts(path: Path, geometry: Geometry) -> dict[str, Any]:
    """Validate one training file and read its probe sum, target digest and calibration.

    .. code-block:: python

        facts = file_facts(Path(stack["path"]), Geometry())
        facts["probe_sum"], facts["targets_sha256"]
    """
    nonfinite = validate_training_file(path, geometry)
    with h5py.File(path, "r") as f:
        probe, pots = f["dataProbe"][()], f["dataPots"][()]
        qx, qy, thicknesses = f["qx"][()].ravel(), f["qy"][()].ravel(), f["thicknesses"][()]
    return {"probe_sum": float(probe.sum(dtype=np.float64)), "targets_sha256": array_digest(pots),
            "q_step_inv_A": float(np.diff(qx).mean()), "q0_row": int(np.argmin(np.abs(qx))),
            "q0_col": int(np.argmin(np.abs(qy))), "thicknesses": [int(t) for t in thicknesses],
            "dataQz_nonfinite": nonfinite}


def view_rows(stack: Mapping[str, Any], specimen: Mapping[str, Any], facts: Mapping[str, Any],
              geometry: Geometry) -> list[dict[str, Any]]:
    """Manifest rows of one stack: one physical view per exit depth, with stable IDs and its pairing status.

    Parameters
    ----------
    stack : Mapping[str, Any]
        An entry of :func:`generate_group` or :func:`archive_stacks` (with ``slot``).
    specimen : Mapping[str, Any]
        ``split, family_id, mat_id, pretty_formula, space_group_system, xyz_sha256, sigma_A`` of its specimen.
    facts : Mapping[str, Any]
        :func:`file_facts` of its file.
    geometry : Geometry
        Recipe geometry (energy, depth grid).

    .. code-block:: python

        rows = view_rows(stack, split_row, file_facts(Path(stack["path"]), Geometry()), Geometry())
    """
    issues = []
    if facts["targets_sha256"] != stack["targets_sha256"]:
        issues.append("dataPots digest differs from the recorded target")
    if not stack.get("sha256_verified", True) or not stack.get("sidecar_consistent", True):
        issues.append("file or sidecar differs from the archive manifest")
    if facts["thicknesses"] != geometry.thicknesses:
        issues.append("thickness grid")
    n = geometry.gpts // 2
    if (facts["q0_row"], facts["q0_col"]) != (n // 2, n // 2) or abs(facts["q_step_inv_A"] - 0.02) > 1e-6:
        issues.append("detector calibration")
    pool_id = "pool-" + short_hash(specimen["xyz_sha256"], specimen["sigma_A"], stack["sampler_version"],
                                   int(stack["master_seed"]), int(stack["draw_id"]), float(stack["rho"]))
    # A candidate is one cached clean case: the same physical stack held by two generators has two candidates.
    candidate_id = "cand-" + short_hash(stack["field_sha256"], stack["condition"], int(stack["nominal_alpha_mrad"]),
                                        float(stack["semiangle_effective_mrad"]), stack["aberrations_json"],
                                        stack["sim_id"], stack["generator_version"])
    alpha = int(stack["nominal_alpha_mrad"])
    rows = []
    for index, depth in enumerate(geometry.thicknesses):
        rows.append({
            "manifest_version": MANIFEST_VERSION, "split": specimen["split"], "family_id": specimen["family_id"],
            "uuid": stack["uuid"], "mat_id": specimen["mat_id"], "pretty_formula": specimen["pretty_formula"],
            "space_group_system": specimen["space_group_system"], "logical_id": f"{stack['uuid']}/a{alpha}/d{depth:03d}",
            "pool_id": pool_id, "field_id": "field-" + stack["field_sha256"][:16], "candidate_id": candidate_id,
            "view_id": f"{candidate_id}/d{depth:03d}", "target_id": f"tgt-{stack['targets_sha256'][:16]}/d{depth:03d}",
            "slot": stack["slot"], "role": stack["condition"], "source": stack["source"], "sim_id": stack["sim_id"],
            "nominal_alpha_mrad": alpha, "semiangle_effective_mrad": float(stack["semiangle_effective_mrad"]),
            "aberrations_json": stack["aberrations_json"], "energy_kev": geometry.energy_kev,
            "orientation": "unrotated", "probe_position_A": json.dumps(list(geometry.probe_position)),
            "depth_A": depth, "depth_index": index, "path": stack["path"], "meas_key": "dataMeas",
            "probe_key": "dataProbe", "target_key": "dataPots", "qz_key": "dataQz", "file_sha256": stack["sha256"],
            "file_bytes": int(stack["bytes"]), "xyz_sha256": specimen["xyz_sha256"], "sigma_A": specimen["sigma_A"],
            "field_sha256": stack["field_sha256"], "targets_sha256": stack["targets_sha256"],
            "probe_sum": facts["probe_sum"], "q_step_inv_A": facts["q_step_inv_A"], "q0_row": facts["q0_row"],
            "q0_col": facts["q0_col"], "master_seed": int(stack["master_seed"]), "draw_id": int(stack["draw_id"]),
            "rho": float(stack["rho"]), "sampler_version": stack["sampler_version"], "stream": stack["stream"],
            "generator_version": stack["generator_version"], "backend": stack["backend"],
            "device_name": stack["device_name"], "pairing": "; ".join(issues) or "ok"})
    return rows


def validate_manifest(manifest: pd.DataFrame) -> list[str]:
    """Problems of a manifest table (empty when it can be published).

    Requires the required columns without missing values, unique view IDs, existing files, every pairing ``ok``,
    one target per generator, field and depth, and no target shared by two fields.

    .. code-block:: python

        assert not validate_manifest(manifest)
    """
    missing = [c for c in MANIFEST_REQUIRED if c not in manifest.columns]
    if missing:
        return [f"missing columns {missing}"]
    problems = []
    nulls = [c for c in MANIFEST_REQUIRED if manifest[c].isna().any()]
    if nulls:
        problems.append(f"missing values in {nulls}")
    if manifest["view_id"].duplicated().any():
        problems.append(f"{int(manifest['view_id'].duplicated().sum())} duplicate view IDs")
    absent = sorted(p for p in manifest["path"].unique() if not Path(p).is_file())
    if absent:
        problems.append(f"{len(absent)} missing files, e.g. {absent[0]}")
    unpaired = manifest.loc[manifest["pairing"] != "ok", ["view_id", "pairing"]]
    if len(unpaired):
        problems.append(f"{len(unpaired)} views with pairing problems, e.g. {unpaired.iloc[0].to_dict()}")
    if (manifest.groupby(["generator_version", "field_id", "depth_A"])["target_id"].nunique() > 1).any():
        problems.append("a field has more than one target at one depth within one generator")
    if (manifest.groupby("target_id")["field_id"].nunique() > 1).any():
        problems.append("a target is shared by two fields")
    return problems


def publish_manifest(manifest: pd.DataFrame, path: Path) -> dict[str, Any]:
    """Validate, write to a temporary Zstandard Parquet file, read back, compare and ``os.replace`` into place.

    Returns
    -------
    dict[str, Any]
        Path, SHA-256, rows, bytes and counts of the published manifest.

    Raises
    ------
    Refused
        If validation fails or the read-back table differs.

    .. code-block:: python

        summary = publish_manifest(manifest, pilot / "smoke" / "manifest.parquet")
    """
    problems = validate_manifest(manifest)
    if problems:
        raise Refused(f"manifest not published: {problems}")
    table = pa.Table.from_pandas(manifest.reset_index(drop=True), preserve_index=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    pq.write_table(table, tmp, compression="zstd", row_group_size=50_000)
    if not pq.read_table(tmp).equals(table):
        tmp.unlink()
        raise Refused(f"{path}: read-back manifest differs from the table written")
    os.replace(tmp, path)
    return {"path": str(path), "sha256": sha256_file(path), "rows": len(manifest), "bytes": path.stat().st_size,
            "version": MANIFEST_VERSION, "views_by_source": manifest["source"].value_counts().to_dict(),
            "stacks": int(manifest["candidate_id"].nunique()), "fields": int(manifest["field_id"].nunique()),
            "targets": int(manifest["target_id"].nunique())}
