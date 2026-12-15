"""Stage 3 deliveries: held-out clean generation (``generate_pilot``, GPU) and probe labels (``prepare_probes``, CPU).

``generate_pilot`` runs only after the label controls S3-01..S3-03 have passed. It writes one native thermal field per
held-out specimen (validation and test), reused across the three nominal α: 21 potentials and 63 baseline stacks under
``$PILOT/clean/sim``. It then publishes the versioned clean manifest ``$PILOT/clean/manifest.parquet``, which holds
those views and the checksum-verified archive training quartets (slots 0–3, both defocus signs) with their field and
target identities. Evidence: ``reports/stage_03/{generate_pilot.json, pilot_stacks.csv}`` and check row S3-04.

``prepare_probes`` derives the A7 labels of every clean nominal training and validation frame through
:class:`~dinoexplora_pilot.labels.LabelCache` and computes the train-only positive weight; it never opens a test
target. Outputs: ``$PILOT/labels/probe/{frames.parquet, target_weight.json}`` and the cache records. Evidence:
``reports/stage_03/{probe_frames.csv, probe_summary.csv, target_weight.json}``, three figures and check row S3-05.

.. code-block:: bash

    sbatch slurm/stage03_generate_pilot.sbatch
    python -m dinoexplora_pilot prepare_probes --config configs/pilot.yaml
"""

import json
import math
import os
import platform
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from matplotlib.colors import ListedColormap

from dinoexplora_pilot.audit import sha256_file
from dinoexplora_pilot.config import DEFAULT_CONFIG, PROJECT_ROOT, load_config
from dinoexplora_pilot.fields import SAMPLER_VERSION
from dinoexplora_pilot.generate import (
    GenerationPlan,
    archive_stacks,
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
    PairingError,
    cache_path,
    check_view_optics,
    read_target_plane,
    read_target_stack,
    verify_pairing,
    view_key,
)
from dinoexplora_pilot.physics import Geometry, Refused, load_condition, select_gpu
from dinoexplora_pilot.probe_targets import (
    TargetConfig,
    fingerprint,
    frame_mass,
    label_selection_sha256,
    measure_training_mass,
    split_counts,
    supervision,
)
from dinoexplora_pilot.reporting import CheckRow, replace_atomically, write_stage_report
from dinoexplora_pilot.smoke import frozen_split, quartet_triples
from dinoexplora_pilot.stage03 import (
    BLUE,
    ORANGE,
    SKY,
    TITLE,
    VERMILLION,
    _bare,
    _beam,
    _canvas,
    _limits,
    _log,
    _points,
    _save,
)

REPORTS = PROJECT_ROOT / "reports"
STAGE_DIR = REPORTS / "stage_03"
FIGURES = STAGE_DIR / "figures"
JOB_RECORD = STAGE_DIR / "generate_pilot.json"
AUDIT_IDS = ("S3-01", "S3-02", "S3-03")
HELDOUT = ("validation", "test")
# The clean nominal frames of each probe split: training reads the archive slot-0 stack, validation its new stack.
PROBE_SOURCE = {"train": "archive", "validation": "generated"}
SOURCES = ("pilot_data.py", "probe_targets.py", "generate.py", "labels.py", "a7.py")
DEFAULT_TARGET = TargetConfig()
DEPARTURES = (
    ("Held-out field = field 0 (stream slot-0) of each held-out specimen's own partial-thermal pool (master seed "
     "20261129, draw 0, rho 0.95), the recipe of the training slot-0 probe frames; every stream seed contains the "
     "uuid, so each specimen is independently seeded. No held-out specimen is in a dev/QA list, the only sources of "
     "corrected-recipe stacks, so all 21 are generated"),
    ("Clean manifest = the archive training quartet stacks (slots 0-3 with both defocus signs; the same-field audit "
     "controls are left out) + the generated held-out baseline stacks. Test views are listed for identity only; "
     "prepare_probes never reads their targets"),
    ("S3-04 (generate_pilot) and S3-05 (prepare_probes) are added to Stage 3's Done-when list so both deliveries are "
     "verified before Stage 4"),
    ("Probe targets port 17_DINOexplora probe_targets.py (7880fbb5): sigma 1 px, support 3 sigma, eligibility = A7's "
     "inclusive edge and strict beam cut at integer pixel centers at the view's effective alpha, minus the ignore "
     "mask; pos_weight = (eligible - positive) / positive over every training frame"),
)


# ---------------------------------------------------------------------------------------------------------------------
# Inputs and the stage report
# ---------------------------------------------------------------------------------------------------------------------


def frozen_frames(cfg: Mapping[str, Any]) -> pd.DataFrame:
    """The verified Stage 1 frame table, after checking its SHA-256 against the configuration.

    .. code-block:: python

        frames = frozen_frames(cfg)
    """
    path = Path(cfg["stage1"]["frozen"]) / "frames.csv"
    digest = sha256_file(path)
    if digest != cfg["stage1"]["frames_sha256"]:
        raise Refused(f"{path}: SHA-256 {digest} differs from the verified Stage 1 frames")
    return pd.read_csv(path, keep_default_na=False)


def clean_root(cfg: Mapping[str, Any]) -> Path:
    """The clean dataset root ``$PILOT/<generation.pilot.root_name>``.

    .. code-block:: python

        clean_root(cfg) / "manifest.parquet"
    """
    return Path(cfg["paths"]["pilot"]) / cfg["generation"]["pilot"]["root_name"]


def audit_passed(stage_json: Path = REPORTS / "stage_03.json") -> bool:
    """True when S3-01..S3-03 are all PASS in the Stage 3 report.

    .. code-block:: python

        assert audit_passed()
    """
    checks = {c["id"]: c["status"] for c in json.loads(Path(stage_json).read_text())["checks"]}
    return all(checks.get(i) == "PASS" for i in AUDIT_IDS)


def condition_specs(cfg: Mapping[str, Any], archive: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
    """The five condition files, after checking their bytes against the archive record.

    .. code-block:: python

        specs, digests = condition_specs(cfg, archive)
    """
    conditions_dir = Path(cfg["generation"]["conditions_dir"])
    recorded = archive["settings"]["simulation"]["condition_files_sha256"]
    observed = {c: sha256_file(conditions_dir / f"{c}.json") for c in recorded}
    if observed != recorded:
        raise Refused(f"condition files differ from the archive record: {observed} vs {recorded}")
    return {c: load_condition(conditions_dir / f"{c}.json") for c in recorded}, observed


def merge_report(rows: Sequence[CheckRow], section: str, summary: Mapping[str, Any]) -> tuple[Path, Path]:
    """Add or replace ``rows`` in ``reports/stage_03/checks.csv`` and ``reports/stage_03.json``.

    The other rows and fields are kept; the departures gain :data:`DEPARTURES`, ``section`` holds ``summary`` and the
    stage state becomes ``ready for Iman / verification pending``.

    .. code-block:: python

        merge_report([s3_04], "generate_pilot", {"record": str(JOB_RECORD), "ok": True})
    """
    current = json.loads((REPORTS / "stage_03.json").read_text())
    replaced = {row.id for row in rows}
    kept = [CheckRow(**c) for c in current["checks"] if c["id"] not in replaced]
    merged = sorted([*kept, *rows], key=lambda row: row.id)
    extra = {k: v for k, v in current.items() if k not in ("stage", "title", "written_utc", "summary", "checks")}
    extra["departures"] = list(dict.fromkeys([*extra.get("departures", []), *DEPARTURES]))
    extra |= {"state": "ready for Iman / verification pending", section: dict(summary)}
    return write_stage_report(REPORTS, 3, TITLE, merged, extra=extra)


def _sources() -> dict[str, str]:
    """SHA-256 of the modules that produce this stage's data."""
    return {name: sha256_file(PROJECT_ROOT / "src" / "dinoexplora_pilot" / name) for name in SOURCES}


def _write_parquet(table: pd.DataFrame, path: Path) -> str:
    """Write a Zstandard Parquet table through a temporary file and ``os.replace``; return its SHA-256."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    pq.write_table(pa.Table.from_pandas(table.reset_index(drop=True), preserve_index=False), tmp,
                   compression="zstd", row_group_size=50_000)
    os.replace(tmp, path)
    return sha256_file(path)


# ---------------------------------------------------------------------------------------------------------------------
# generate_pilot (GPU)
# ---------------------------------------------------------------------------------------------------------------------


def generation_checks(generated: pd.DataFrame, references: pd.DataFrame, manifest: pd.DataFrame,
                      frames: pd.DataFrame, cfg: Mapping[str, Any]) -> tuple[dict[str, bool], dict[str, Any]]:
    """The S3-04 parts of one generate_pilot run, and the measured values they rest on.

    Parameters
    ----------
    generated : pd.DataFrame
        :func:`~dinoexplora_pilot.generate.generate_group` entries of the held-out specimens.
    references : pd.DataFrame
        :func:`~dinoexplora_pilot.generate.archive_stacks` entries of the training quartets.
    manifest : pd.DataFrame
        The view rows built from both.
    frames : pd.DataFrame
        The frozen Stage 1 frame table.
    cfg : Mapping[str, Any]
        Project configuration.

    Returns
    -------
    tuple[dict[str, bool], dict[str, Any]]
        Named pass/fail parts and the counts and maximum probe-sum deviation.

    .. code-block:: python

        checks, metrics = generation_checks(generated, references, manifest, frames, cfg)
    """
    pilot, quartet = cfg["generation"]["pilot"], cfg["quartet"]
    alphas = [int(a) for a in cfg["cohort"]["alphas_mrad"]]
    heldout = sorted(frames.loc[frames["split"].isin(HELDOUT), "uuid"].unique())
    train = sorted(frames.loc[frames["split"] == "train", "uuid"].unique())
    expected_stacks = {(u, a) for u in heldout for a in alphas}
    triples = [t for t in quartet_triples(quartet) if t[0] != "audit"]
    per_specimen = generated.groupby("uuid")[["field_sha256", "targets_sha256"]].nunique()

    # Slot-0 baseline views are the clean nominal frames; they must be exactly the frozen frame IDs.
    nominal = manifest[(manifest["slot"] == "0") & (manifest["role"] == "baseline")]
    observed_frames = dict(zip(nominal["logical_id"], zip(nominal["split"], nominal["sim_id"], strict=True),
                               strict=True))
    frozen = dict(zip(frames["frame_id"], zip(frames["split"], frames["sim_id"], strict=True), strict=True))

    # One vacuum probe per alpha: every nominal stack must share the training baseline's intensity scale.
    stacks0 = nominal.drop_duplicates("candidate_id")
    reference_sum = stacks0[stacks0["split"] == "train"].groupby("nominal_alpha_mrad")["probe_sum"].median()
    probe_rel = (stacks0["probe_sum"] / stacks0["nominal_alpha_mrad"].map(reference_sum) - 1).abs()

    checks = {
        "held-out stacks = held-out specimens x alpha": (
            len(generated) == len(expected_stacks)
            and set(zip(generated["uuid"], generated["nominal_alpha_mrad"], strict=True)) == expected_stacks),
        "one field and one target per held-out specimen across alpha": bool(
            per_specimen.eq(1).all().all() and generated["field_sha256"].nunique() == len(heldout)
            and generated["targets_sha256"].nunique() == len(heldout)),
        "held-out field = field 0 of the specimen's own pool": bool(
            generated["field"].eq(int(pilot["field"])).all() and generated["stream"].eq(f"slot-{pilot['field']}").all()
            and generated["master_seed"].eq(int(cfg["generation"]["master_seed"])).all()
            and generated["draw_id"].eq(int(quartet["draw_id"])).all()
            and np.isclose(generated["rho"], float(quartet["rho"])).all()
            and generated["sampler_version"].eq(SAMPLER_VERSION).all()),
        "held-out optics = nominal baseline": bool(
            generated["condition"].eq(pilot["condition"]).all()
            and (generated["semiangle_effective_mrad"] == generated["nominal_alpha_mrad"]).all()
            and generated["aberrations_json"].eq("{}").all()),
        "archive training quartets checksum-verified": bool(
            len(references) == len(train) * len(alphas) * len(triples)
            and references["sha256_verified"].all() and references["sidecar_consistent"].all()),
        "slot-0 frames = frozen Stage 1 frames": nominal["logical_id"].is_unique and observed_frames == frozen,
        "probe sums = training baseline per alpha": bool(
            (probe_rel <= cfg["generation"]["tolerances"]["probe_sum_rel"]).all()),
        "manifest validates": not validate_manifest(manifest),
    }
    metrics = {"heldout_specimens": len(heldout), "alphas": len(alphas), "train_specimens": len(train),
               "generated_stacks": len(generated),
               "written": int((~generated["cache_hit"].astype(bool)).sum()),
               "reused": int(generated["cache_hit"].astype(bool).sum()),
               "fields": int(generated["field_sha256"].nunique()), "targets": int(generated["targets_sha256"].nunique()),
               "references": len(references), "references_verified": int(references["sha256_verified"].sum()),
               "nominal_frames": len(nominal), "frozen_frames": len(frames),
               "probe_sum_max_rel": float(probe_rel.max()), "views": len(manifest)}
    return checks, metrics


def s3_04_row(checks: Mapping[str, bool], metrics: Mapping[str, Any], job: Mapping[str, Any]) -> CheckRow:
    """The S3-04 row of one generate_pilot run.

    .. code-block:: python

        row = s3_04_row(checks, metrics, job)
    """
    m = metrics
    expected = (f"{m['heldout_specimens']} held-out specimens x {m['alphas']} alpha = "
                f"{m['alphas'] * m['heldout_specimens']} baseline stacks "
                "from field 0 of each specimen's own pool, one field and one dataPots stack per specimen across alpha, "
                f"nominal optics; {m['references']} archive training quartet stacks checksum-verified; slot-0 views = "
                f"the {m['frozen_frames']} frozen Stage 1 frames; probe sums within 1e-6 of the training baseline per "
                "alpha; manifest validated and published atomically")
    published = job.get("manifest") or {}
    observed = (f"{m['generated_stacks']} held-out stacks ({m['written']} written, {m['reused']} reused) on "
                f"{job['device_name']}; {m['fields']} fields / {m['targets']} targets; references "
                f"{m['references_verified']}/{m['references']} verified; slot-0 frames {m['nominal_frames']}; probe-sum "
                f"max rel {m['probe_sum_max_rel']:.1e}; manifest {published.get('rows')} views, "
                f"{published.get('stacks')} stacks, SHA-256 {str(published.get('sha256'))[:16]}; failed parts: "
                f"{[k for k, v in checks.items() if not v] or 'none'}")
    return CheckRow("S3-04", "PASS" if job["ok"] else "FAIL", expected, observed,
                    inputs={"config_sha256": job["config"]["sha256"], **job["inputs"],
                            "manifest_sha256": published.get("sha256")},
                    evidence=[str(JOB_RECORD), str(STAGE_DIR / "pilot_stacks.csv"), str(published.get("path"))],
                    notes=f"slurm job {job['slurm_job_id']}")


def run_generate_pilot(config: Path | str = DEFAULT_CONFIG) -> bool:
    """Generate the held-out stacks, publish the clean manifest and write the S3-04 evidence (GPU job).

    Steps: refuse unless S3-01..S3-03 passed; check the frozen split, frames and condition files; write every missing
    held-out stack (a rerun reuses complete ones); verify the archive training quartets; build, check and publish the
    manifest; write the job record, stack table and S3-04 row.

    Returns
    -------
    bool
        True when every part of S3-04 passes and the manifest is published.

    .. code-block:: python

        ok = run_generate_pilot("configs/pilot.yaml")
    """
    started = time.perf_counter()
    cfg = load_config(config)
    if not audit_passed():
        raise Refused("S3-01..S3-03 are not all PASS in reports/stage_03.json; generate after the label controls pass")
    pilot, quartet, sources = cfg["generation"]["pilot"], cfg["quartet"], cfg["sources"]
    geometry = Geometry()
    device_name = select_gpu()
    print(f"generate_pilot on {platform.node()} (SLURM_JOB_ID={os.environ.get('SLURM_JOB_ID')}), GPU {device_name}, "
          f"python {sys.executable}", flush=True)

    split, frames = frozen_split(cfg), frozen_frames(cfg)
    catalog = load_catalog(sources["catalog"])
    xyz_manifest = pd.read_csv(sources["xyz_manifest"])
    archive = json.loads(Path(sources["archive_manifest"]).read_text())
    archive_root = Path(sources["archive_manifest"]).parent
    specs, condition_sha = condition_specs(cfg, archive)
    rho, draw_id, master_seed = float(quartet["rho"]), int(quartet["draw_id"]), int(cfg["generation"]["master_seed"])
    alphas = [int(a) for a in cfg["cohort"]["alphas_mrad"]]
    heldout = split.loc[split["split"].isin(HELDOUT), "uuid"].tolist()
    train = split.loc[split["split"] == "train", "uuid"].tolist()
    specimens = {u: load_specimen(catalog, xyz_manifest, Path(cfg["paths"]["xyz"]), u, geometry)
                 for u in heldout + train}

    # One native field per held-out specimen: its potential and dataPots are built once and reused for every alpha.
    plan = GenerationPlan(clean_root(cfg), specs, geometry, master_seed, "gpu", device_name)
    matrix = {int(pilot["field"]): [pilot["condition"]]}
    generated = [s for u in heldout for s in generate_group(plan, specimens[u], draw_id, rho, alphas, matrix)]

    # Training quartets stay in the archive: checksum-verified references, without the same-field audit controls.
    triples = [t for t in quartet_triples(quartet) if t[0] != "audit"]
    references = archive_stacks(archive, archive_root, train, alphas, triples, rho, draw_id)
    meta = split.set_index("uuid")
    rows = []
    for stack in [s | {"slot": "0"} for s in generated] + references:
        specimen = specimens[stack["uuid"]]
        info = meta.loc[stack["uuid"]].to_dict() | {
            "xyz_sha256": specimen.xyz_sha256, "sigma_A": ";".join(f"{s:g}" for s in np.unique(specimen.sigmas))}
        rows += view_rows(stack, info, file_facts(Path(stack["path"]), geometry), geometry)
    manifest = pd.DataFrame(rows)
    generated_table, reference_table = pd.DataFrame(generated), pd.DataFrame(references)
    checks, metrics = generation_checks(generated_table, reference_table, manifest, frames, cfg)
    published = publish_manifest(manifest, plan.root / "manifest.parquet") if all(checks.values()) else None
    if published:
        print(f"manifest: {published['rows']} views, {published['stacks']} stacks -> {published['path']}", flush=True)

    # This job's GPU time: only stacks written now (reused stacks carry the timings of the run that wrote them).
    written = generated_table[~generated_table["cache_hit"].astype(bool)]
    built = written.drop_duplicates("potential_id")
    timing = {"potentials_built": len(built), "stacks_written": len(written),
              "potential_gpu_s": float((built["potential_s"] + built["targets_s"]).sum()),
              "stack_gpu_s": float((written["propagate_s"] + written["write_s"]).sum()),
              "gpu_pool_peak_bytes": int(written["gpu_pool_bytes"].max()) if len(written) else None,
              "bytes_written": int(written["bytes"].sum()), "wall_s": time.perf_counter() - started}
    job = {
        "written_utc": datetime.now(UTC).isoformat(timespec="seconds"), "host": platform.node(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "python": sys.executable, "device_name": device_name,
        "config": {"path": str(config), "sha256": sha256_file(config)},
        "inputs": {"split_sha256": cfg["stage1"]["split_sha256"], "frames_sha256": cfg["stage1"]["frames_sha256"],
                   "archive_manifest_sha256": sha256_file(sources["archive_manifest"]),
                   "condition_files_sha256": condition_sha},
        "heldout": {"uuids": heldout, "field": int(pilot["field"]), "condition": pilot["condition"],
                    "pool": {"sampler_version": SAMPLER_VERSION, "master_seed": master_seed, "draw_id": draw_id,
                             "rho": rho}},
        "generator": plan.generator, "sources_sha256": _sources(), "clean_root": str(plan.root),
        "manifest": published, "checks": checks, "metrics": metrics, "timing": timing,
        "ok": bool(all(checks.values()) and published), "departures": list(DEPARTURES),
    }
    stacks = pd.concat([generated_table, reference_table], ignore_index=True)
    stacks.insert(0, "split", stacks["uuid"].map(meta["split"]))
    replace_atomically(STAGE_DIR / "pilot_stacks.csv", stacks.to_csv(index=False, lineterminator="\n"))
    replace_atomically(JOB_RECORD, json.dumps(job, indent=2, default=str) + "\n")
    if published:
        replace_atomically(plan.root / "manifest.json", json.dumps(job, indent=2, default=str) + "\n")
    row = s3_04_row(checks, metrics, job)
    merge_report([row], "generate_pilot", {"record": str(JOB_RECORD), "ok": job["ok"], "manifest": published,
                                           "timing": timing})
    print(json.dumps({"checks": checks, "metrics": metrics, "timing": timing}, indent=1, default=str))
    print(f"S3-04 {row.status}: {row.observed}")
    print("next: python -m dinoexplora_pilot prepare_probes --config configs/pilot.yaml (CPU, login node)")
    return job["ok"]


# ---------------------------------------------------------------------------------------------------------------------
# prepare_probes (CPU)
# ---------------------------------------------------------------------------------------------------------------------


def load_clean_manifest(cfg: Mapping[str, Any], record: Path = JOB_RECORD) -> tuple[pd.DataFrame, dict[str, Any]]:
    """The published clean manifest and the generate_pilot record, after checking the job passed and the bytes match.

    Raises
    ------
    Refused
        If generate_pilot has not run or failed, the manifest is not at the clean root, its SHA-256 differs from the
        record, or it no longer validates.

    .. code-block:: python

        manifest, job = load_clean_manifest(cfg)
    """
    if not Path(record).is_file():
        raise Refused(f"{record} not found: run generate_pilot (slurm/stage03_generate_pilot.sbatch) first")
    job = json.loads(Path(record).read_text())
    if not job["ok"] or not job["manifest"]:
        raise Refused(f"generate_pilot did not pass ({record}); prepare_probes needs its published manifest")
    path = Path(job["manifest"]["path"])
    if path != clean_root(cfg) / "manifest.parquet":
        raise Refused(f"{path} is not the configured clean manifest {clean_root(cfg) / 'manifest.parquet'}")
    digest = sha256_file(path)
    if digest != job["manifest"]["sha256"]:
        raise Refused(f"{path}: SHA-256 {digest} differs from the generate_pilot record {job['manifest']['sha256']}")
    manifest = pd.read_parquet(path)
    problems = validate_manifest(manifest)
    if problems:
        raise Refused(f"{path}: {problems}")
    return manifest, job


def probe_views(manifest: pd.DataFrame, frames: pd.DataFrame, splits: Sequence[str]) -> pd.DataFrame:
    """One clean nominal view per frozen frame of ``splits``, joined to its frame row.

    Training frames read the archive slot-0 baseline stack, validation frames the generated baseline stack.

    Raises
    ------
    ValueError
        If ``splits`` names a split other than train or validation (test labels belong to ``locked_test``).
    PairingError
        If the manifest's nominal views are not exactly the frozen frames, or a view's split, sim ID, α or depth
        differ from its frame.

    .. code-block:: python

        views = probe_views(manifest, frames, ["train", "validation"])
    """
    unknown = sorted(set(splits) - set(PROBE_SOURCE))
    if unknown:
        raise ValueError(f"probe labels are prepared for {sorted(PROBE_SOURCE)} only, not {unknown}")
    wanted = frames[frames["split"].isin(splits)]
    nominal = manifest[(manifest["slot"] == "0") & (manifest["role"] == "baseline") & manifest["split"].isin(splits)]
    nominal = nominal[nominal["source"] == nominal["split"].map(PROBE_SOURCE)]
    if not nominal["logical_id"].is_unique or set(nominal["logical_id"]) != set(wanted["frame_id"]):
        raise PairingError(f"{len(nominal)} nominal views ({nominal['logical_id'].nunique()} distinct) for "
                           f"{len(wanted)} frozen {list(splits)} frames")
    columns = ["frame_id", "split", "alpha_mrad", "sim_id", "depth_index", "depth_A", "depth_band"]
    views = wanted[columns].merge(nominal, left_on="frame_id", right_on="logical_id", how="inner",
                                  suffixes=("_frame", ""), validate="one_to_one")
    differ = ((views["split_frame"] != views["split"]) | (views["sim_id_frame"] != views["sim_id"])
              | (views["alpha_mrad"] != views["nominal_alpha_mrad"])
              | (views["depth_index_frame"] != views["depth_index"]) | (views["depth_A_frame"] != views["depth_A"]))
    if differ.any():
        raise PairingError(f"{int(differ.sum())} views differ from their frozen frame, e.g. "
                           f"{views.loc[differ, 'frame_id'].iloc[0]}")
    return views.drop(columns=[c for c in views.columns if c.endswith("_frame")]).reset_index(drop=True)


def label_probe_frames(views: pd.DataFrame, cache: LabelCache, conditions_dir: Path | str,
                       target: TargetConfig = DEFAULT_TARGET, log: Callable[[str], None] = print) -> pd.DataFrame:
    """Derive or reuse the A7 record of every probe view and tabulate its identity, counts and target mass.

    Each stack file is read once; every view's optics are checked against its condition file, its target stack against
    the manifest digest, and its labels against its target, depth and effective α.

    Raises
    ------
    PairingError
        On any optics, target, depth or label mismatch.

    .. code-block:: python

        table = label_probe_frames(views, cache, cfg["generation"]["conditions_dir"])
    """
    rows = []
    groups = list(views.groupby("path", sort=False))
    for i, (_, group) in enumerate(groups, start=1):
        start = time.perf_counter()
        stack = read_target_stack(group.iloc[0])
        created_here = 0
        for _, view in group.iterrows():
            check_view_optics(view, conditions_dir)
            labels, created = cache.labels_for_view(view, stack=stack)
            verify_pairing(view, labels)
            created_here += created
            rows.append({
                "frame_id": view["frame_id"], "split": view["split"], "uuid": view["uuid"],
                "pretty_formula": view["pretty_formula"], "family_id": view["family_id"],
                "nominal_alpha_mrad": int(view["nominal_alpha_mrad"]), "alpha_eff_mrad": labels.key.alpha_eff_mrad,
                "depth_A": int(view["depth_A"]), "depth_index": int(view["depth_index"]),
                "depth_band": view["depth_band"], "source": view["source"], "view_id": view["view_id"],
                "candidate_id": view["candidate_id"], "field_id": view["field_id"], "target_id": view["target_id"],
                "path": view["path"], "file_sha256": view["file_sha256"], "meas_key": view["meas_key"],
                "probe_key": view["probe_key"], "target_key": view["target_key"],
                "targets_sha256": view["targets_sha256"], "energy_kev": float(view["energy_kev"]),
                "probe_sum": float(view["probe_sum"]), "plane_sha256": labels.plane_sha256,
                "beam_radius_px": labels.beam_radius_px, **frame_mass(labels, target),
                "label_sha256": labels.digest(), "centers_sha256": labels.centers_sha256(),
                "mask_sha256": labels.mask_sha256(), "created": bool(created)})
        first = group.iloc[0]
        log(f"[{i}/{len(groups)}] {first['split']} {first['uuid'][:8]} a{int(first['nominal_alpha_mrad'])}: "
            f"{created_here} new, {len(group) - created_here} reused ({time.perf_counter() - start:.1f} s)")
    return pd.DataFrame(rows)


def cache_mismatches(views: pd.DataFrame, table: pd.DataFrame, cache: LabelCache) -> list[str]:
    """Frame IDs whose record, re-read from the cache by its view key, is missing or differs from the labelled one.

    .. code-block:: python

        assert not cache_mismatches(views, table, cache)
    """
    digests = dict(zip(table["frame_id"], table["label_sha256"], strict=True))
    bad = []
    for _, view in views.iterrows():
        stored = cache.get(view_key(view))
        if stored is None or stored.digest() != digests.get(view["frame_id"]):
            bad.append(view["frame_id"])
    return bad


def probe_panels_figure(views: pd.DataFrame, cache: LabelCache, panels: pd.DataFrame, split: str,
                        bands: Sequence[str], target: TargetConfig = DEFAULT_TARGET, figures: Path = FIGURES) -> Path:
    """The split's seeded Stage 1 panel (α × depth band): ``dataPots`` with A7 labels, and the Gaussian target.

    Raises
    ------
    ValueError
        For a split other than train or validation.

    .. code-block:: python

        probe_panels_figure(views, cache, panels, "validation", ["20-80", "100-300", "320-500"])
    """
    if split not in PROBE_SOURCE:
        raise ValueError(f"panels are drawn for {sorted(PROBE_SOURCE)} only, not {split}")
    chosen = panels[(panels["split"] == split) & panels["populated"].astype(str).eq("True")]
    alphas = sorted(chosen["alpha_mrad"].unique())
    by_id = views.set_index("frame_id", drop=False)
    shade = ListedColormap([VERMILLION])
    fig, axes = _canvas(len(alphas), 2 * len(bands))
    records = []
    for r, alpha in enumerate(alphas):
        for b, band in enumerate(bands):
            ax_pots, ax_target = axes[r, 2 * b], axes[r, 2 * b + 1]
            for ax in (ax_pots, ax_target):
                _bare(ax)
            hit = chosen[(chosen["alpha_mrad"] == alpha) & (chosen["depth_band"] == band)]
            if hit.empty:
                ax_pots.set_title(f"{alpha} mrad · {band} Å: empty stratum", fontsize=8)
                continue
            view = by_id.loc[hit.iloc[0]["frame_id"]]
            plane, _, _ = read_target_plane(view)
            labels = cache.get(view_key(view))
            if labels is None:
                raise KeyError(f"{view['frame_id']}: no A7 record")
            y, eligible = supervision(labels, target)
            low, high = _limits([plane])
            ax_pots.imshow(_log(plane), origin="upper", cmap="magma", vmin=low, vmax=high)
            _points(ax_pots, np.argwhere(labels.ignore_mask), marker=".", s=2, c="0.65", lw=0)
            _points(ax_pots, labels.peaks[["row", "col"]].to_numpy(), marker="o", s=10, facecolors="none",
                    edgecolors=SKY, lw=0.5)
            _beam(ax_pots, labels.beam_radius_px)
            ax_target.imshow(y, origin="upper", cmap="gray", vmin=0, vmax=1)
            ax_target.imshow(np.ma.masked_array(np.ones(y.shape), mask=eligible), origin="upper", cmap=shade,
                             alpha=0.35, vmin=0, vmax=1)
            ax_pots.set_title(f"{view['pretty_formula']} · {alpha} mrad · {int(view['depth_A'])} Å\n"
                              f"{len(labels.peaks)} A7 · {int(labels.ignore_mask.sum())} ignored", fontsize=8)
            ax_target.set_title(f"target σ {target.sigma_px:g} px · ΣMY "
                                f"{float(np.sum(y, where=eligible, dtype=np.float64)):.1f}\n"
                                f"{int(eligible.sum())} eligible px", fontsize=8)
            records.append({"frame_id": view["frame_id"], "kind": "panel", "split": split, "view_id": view["view_id"],
                            "path": view["path"], "dataset": view["target_key"],
                            "depth_index": int(view["depth_index"]), "targets_sha256": view["targets_sha256"],
                            "plane_sha256": labels.plane_sha256, "alpha_eff_mrad": labels.key.alpha_eff_mrad,
                            "beam_radius_px": labels.beam_radius_px, "vmin_log10": low, "vmax_log10": high,
                            "target_limits": "0,1", "n_accepted": len(labels.peaks),
                            "n_ignored": int(labels.ignore_mask.sum()), "eligible_pixels": int(eligible.sum()),
                            "label_sha256": labels.digest()})
            records += [{"frame_id": view["frame_id"], "kind": "accepted", "rank": int(p["rank"]), "row": p["row"],
                         "col": p["col"], "z": p["z"], "I_G": p["I_G"]} for _, p in labels.peaks.iterrows()]
    for r, alpha in enumerate(alphas):
        axes[r, 0].set_ylabel(f"nominal α {alpha} mrad\ny = row (px)", fontsize=8)
    fig.suptitle(f"{split} probe labels · Stage 1 seeded panel · left: log10 dataPots with A7 centers (circles), "
                 "ignored sites (grey), beam r_DB (white) · right: Gaussian target, ineligible pixels shaded · "
                 "x = col", fontsize=9)
    return _save(fig, records, f"{split}_probe_labels_panels", figures)


def label_counts_figure(table: pd.DataFrame, figures: Path = FIGURES) -> Path:
    """Accepted A7 centers per frame against depth, by nominal α: median and 10–90% band per split.

    .. code-block:: python

        label_counts_figure(table)
    """
    alphas = sorted(table["nominal_alpha_mrad"].unique())
    fig, axes = _canvas(1, len(alphas), width=4.0, height=3.2)
    records = []
    for ax, alpha in zip(axes[0], alphas, strict=True):
        for split, color in (("train", BLUE), ("validation", ORANGE)):
            sub = table[(table["split"] == split) & (table["nominal_alpha_mrad"] == alpha)]
            if sub.empty:
                continue
            stats = sub.groupby("depth_A")["n_accepted"].quantile([0.1, 0.5, 0.9]).unstack()
            ax.fill_between(stats.index, stats[0.1], stats[0.9], color=color, alpha=0.2, lw=0)
            ax.plot(stats.index, stats[0.5], color=color, marker="o", ms=3,
                    label=f"{split} ({sub['uuid'].nunique()} specimens)")
            counts = sub.groupby("depth_A").size()
            records += [{"split": split, "nominal_alpha_mrad": int(alpha), "depth_A": int(d), "frames": int(counts[d]),
                         "p10": float(stats.loc[d, 0.1]), "median": float(stats.loc[d, 0.5]),
                         "p90": float(stats.loc[d, 0.9])} for d in stats.index]
        ax.set_title(f"nominal α {alpha} mrad", fontsize=9)
        ax.set_xlabel("depth (Å)", fontsize=8)
        ax.set_ylabel("accepted A7 centers per frame", fontsize=8)
    axes[0, 0].legend(fontsize=7)
    fig.suptitle("A7 accepted centers per clean nominal frame: median and 10-90% across specimens", fontsize=9)
    return _save(fig, records, "trainval_probe_label_counts_aggregate", figures)


def probe_checks(table: pd.DataFrame, frames: pd.DataFrame, splits: Sequence[str], mismatches: Sequence[str],
                 weight: Mapping[str, Any]) -> dict[str, bool]:
    """The S3-05 parts of one prepare_probes run.

    .. code-block:: python

        checks = probe_checks(table, frames, ["train", "validation"], [], weight)
    """
    expected = frames[frames["split"].isin(splits)].groupby("split").size().to_dict()
    train = table[table["split"] == "train"]
    train_ids = sorted(frames.loc[frames["split"] == "train", "frame_id"])
    labels_sha = label_selection_sha256(weight["a7_identity_key"],
                                        dict(zip(train["frame_id"], train["label_sha256"], strict=True)))
    return {
        "one labelled view per frozen train/validation frame": (
            table["frame_id"].is_unique and table.groupby("split").size().to_dict() == expected),
        "train frames from the archive, validation frames from generated stacks": bool(
            (table["source"] == table["split"].map(PROBE_SOURCE)).all()),
        "no test frame labelled": not table["split"].eq("test").any(),
        "every record re-read identical from the cache": not mismatches,
        "weight from exactly the frozen training frames": (
            weight["frames"] == len(train_ids) and weight["training_ids_sha256"] == fingerprint(train_ids)),
        "weight labels = the labelled training records": weight["training_labels_sha256"] == labels_sha,
        "weight mass = per-frame sums": (
            weight["eligible_pixels"] == int(train["eligible_pixels"].sum())
            and math.isclose(weight["positive_mass"], float(train["positive_mass"].sum()), rel_tol=1e-12)),
        "pos_weight finite and positive": math.isfinite(weight["pos_weight"]) and weight["pos_weight"] > 0,
    }


def s3_05_row(checks: Mapping[str, bool], table: pd.DataFrame, weight: Mapping[str, Any],
              inputs: Mapping[str, Any], evidence: Sequence[str]) -> CheckRow:
    """The S3-05 row of one prepare_probes run.

    .. code-block:: python

        row = s3_05_row(checks, table, weight, inputs, evidence)
    """
    counts = split_counts(table).set_index("split")
    expected = ("one clean nominal view per frozen train frame (archive slot 0) and validation frame (generated), "
                "0 test frames; optics = condition file, target stack digest = manifest, labels paired by target, "
                "depth and effective alpha; every record re-read identical from the A7 cache; train-only pos_weight "
                "= sum M(1-Y) / sum MY (Gaussian sigma 1 px, support 3 sigma) finite and positive, from exactly the "
                "frozen training frames and equal to the per-frame sums")
    per_split = "; ".join(f"{s} {int(c['frames'])} frames, {int(c['empty_frames'])} empty, median "
                          f"{c['accepted_median']:g} accepted/frame" for s, c in counts.iterrows())
    observed = (f"{per_split}; records {int(table['created'].sum())} new, {int((~table['created']).sum())} reused; "
                f"pos_weight {weight['pos_weight']:.6g} from {weight['frames']} frames ({weight['eligible_pixels']} "
                f"eligible px, positive mass {weight['positive_mass']:.6g}); failed parts: "
                f"{[k for k, v in checks.items() if not v] or 'none'}")
    return CheckRow("S3-05", "PASS" if all(checks.values()) else "FAIL", expected, observed, inputs=dict(inputs),
                    evidence=list(evidence))


def run_prepare_probes(config: Path | str = DEFAULT_CONFIG) -> bool:
    """Label every clean nominal train/validation frame, compute the train-only weight and write the S3-05 evidence.

    Returns
    -------
    bool
        True when every part of S3-05 passes.

    .. code-block:: python

        ok = run_prepare_probes("configs/pilot.yaml")
    """
    started = time.perf_counter()
    cfg = load_config(config)
    probe = cfg["labels"]["probe"]
    splits, target = list(probe["splits"]), TargetConfig(**probe["target"])
    out_dir = Path(probe["dir"])
    manifest, job = load_clean_manifest(cfg, JOB_RECORD)
    frames = frozen_frames(cfg)
    views = probe_views(manifest, frames, splits)
    print(f"prepare_probes on {platform.node()}: {views.groupby('split').size().to_dict()} frames from "
          f"{views['path'].nunique()} stacks; python {sys.executable}", flush=True)

    panels = pd.read_csv(Path(cfg["stage1"]["frozen"]) / "panels.csv", keep_default_na=False)
    bands = list(cfg["cohort"]["depth_bands_A"])
    with LabelCache.open(cache_path(cfg["labels"]["a7_cache_dir"])) as cache:
        before = cache.summary()
        table = label_probe_frames(views, cache, cfg["generation"]["conditions_dir"], target)
        mismatches = cache_mismatches(views, table, cache)
        weight = measure_training_mass(views[views["split"] == "train"], cache, target)
        figures = [probe_panels_figure(views, cache, panels, s, bands, target, FIGURES) for s in splits]
        after = cache.summary()
    figures.append(label_counts_figure(table, FIGURES))

    inputs = {"manifest_sha256": job["manifest"]["sha256"], "split_sha256": cfg["stage1"]["split_sha256"],
              "frames_sha256": cfg["stage1"]["frames_sha256"], "a7_identity_key": after["identity_key"]}
    weight = {**weight, **inputs, "a7_cache": after["path"], "written_utc": datetime.now(UTC).isoformat(
        timespec="seconds"), "written_by": "python -m dinoexplora_pilot prepare_probes"}
    checks = probe_checks(table, frames, splits, mismatches, weight)

    frames_sha = _write_parquet(table, out_dir / "frames.parquet")
    weight_text = json.dumps(weight, indent=2, allow_nan=False) + "\n"
    replace_atomically(out_dir / "target_weight.json", weight_text)
    replace_atomically(STAGE_DIR / "target_weight.json", weight_text)
    summary = pd.concat([split_counts(table), split_counts(table, ["split", "nominal_alpha_mrad", "depth_band"])],
                        ignore_index=True)
    for name, data in (("probe_frames", table), ("probe_summary", summary)):
        replace_atomically(STAGE_DIR / f"{name}.csv", data.to_csv(index=False, lineterminator="\n"))
    evidence = [str(STAGE_DIR / n) for n in ("probe_frames.csv", "probe_summary.csv", "target_weight.json")]
    evidence += [str(out_dir / "frames.parquet"), str(out_dir / "target_weight.json"), after["path"]]
    row = s3_05_row(checks, table, weight, inputs | {"probe_frames_sha256": frames_sha}, evidence)
    record = {"ok": row.status == "PASS", "checks": checks, "cache_before": before, "cache_after": after,
              "probe_frames": {"path": str(out_dir / "frames.parquet"), "sha256": frames_sha, "rows": len(table)},
              "target_weight": {k: weight[k] for k in ("pos_weight", "frames", "eligible_pixels", "positive_mass",
                                                       "training_ids_sha256", "training_labels_sha256")},
              "figures": [str(f) for f in figures], "mismatches": list(mismatches[:20]), "sources_sha256": _sources(),
              "wall_s": time.perf_counter() - started}
    merge_report([row], "prepare_probes", record)
    print(summary.to_string(index=False))
    print(json.dumps({"checks": checks, "pos_weight": weight["pos_weight"], "cache": after,
                      "wall_s": round(record["wall_s"], 1)}, indent=1))
    print(f"S3-05 {row.status}: {row.observed}")
    return record["ok"]
