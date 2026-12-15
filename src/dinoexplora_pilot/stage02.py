"""Stage 2 review on CPU: read the smoke job's evidence and manifest, re-resolve the four slots from the files, draw
the four-role contact sheet and write S2-01..S2-03 (called by ``notebooks/stage02_smoke_generation_check.ipynb``).

.. code-block:: python

    evidence = load_evidence()
    manifest, problems = load_manifest(evidence["job"])
    resolved = resolve_slots(manifest, uuid, alpha=2, depth=260)
"""

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure

from dinoexplora_pilot.audit import sha256_file
from dinoexplora_pilot.config import PROJECT_ROOT
from dinoexplora_pilot.generate import validate_manifest
from dinoexplora_pilot.physics import array_digest
from dinoexplora_pilot.reporting import CheckRow, replace_atomically, write_stage_report
from dinoexplora_pilot.smoke import CEILING, OFFSET

TITLE = "Generator, manifest and archive parity"
REPORTS = PROJECT_ROOT / "reports"
STAGE_DIR = REPORTS / "stage_02"
FIGURES = STAGE_DIR / "figures"
EVIDENCE_TABLES = ("field_statistics", "field_digests", "parity", "restart", "stacks")
# The five candidates of one quartet visit, in slot order (slot 1 holds one defocus sign per visit).
SLOT_ORDER = [("0", "baseline"), ("1", "defocus_p_B"), ("1", "defocus_m_C"), ("2", "astig_D"), ("3", "alpha105_E")]
DEPARTURES = (
    ("Smoke = 2 training specimens (ThB6, C3N4) at 2 mrad with all 4 quartet fields (10 stacks); parity is required "
    "on all 10, with ThB6 field 0 baseline as the named primary field"),
    ("Single-worker generator: held-out generation is 21 potentials + 63 stacks (minutes of GPU time), so no "
    "sharding; one HDF5 handle and one potential in memory at a time"),
    ("A generated stack's identity includes the SHA-256 of physics.py and fields.py; editing either refuses reuse "
    "and needs a new dataset version"),
    "CPU target route uses the legacy_targets port with NumPy (CPU tests only); the GPU route is unchanged",
    "Candidate IDs include the generator, so an archive stack and its regenerated copy are distinct candidates",
)


def load_evidence(stage_dir: Path = STAGE_DIR) -> dict[str, Any] | None:
    """The smoke job's record and tables, or None if the job has not written them.

    .. code-block:: python

        evidence = load_evidence()
        evidence["job"]["parts"]
    """
    job = stage_dir / "smoke_job.json"
    if not job.is_file():
        return None
    evidence: dict[str, Any] = {"job": json.loads(job.read_text())}
    for name in EVIDENCE_TABLES:
        evidence[name] = pd.read_csv(stage_dir / f"{name}.csv")
    return evidence


def load_manifest(job: Mapping[str, Any]) -> tuple[pd.DataFrame, list[str]]:
    """The published smoke manifest and its problems (bytes differ from the job record, or validation fails).

    .. code-block:: python

        manifest, problems = load_manifest(evidence["job"])
    """
    path = Path(job["manifest"]["path"])
    problems = [] if sha256_file(path) == job["manifest"]["sha256"] else ["manifest bytes differ from the job record"]
    manifest = pd.read_parquet(path)
    return manifest, problems + validate_manifest(manifest)


def resolve_slots(manifest: pd.DataFrame, uuid: str, alpha: int, depth: int, source: str = "generated"
                  ) -> pd.DataFrame:
    """Open the file of each quartet candidate at one depth and read its own input plane, probe and target.

    .. code-block:: python

        resolved = resolve_slots(manifest, uuid, 2, 260)
    """
    views = manifest[(manifest["uuid"] == uuid) & (manifest["nominal_alpha_mrad"] == alpha)
                     & (manifest["depth_A"] == depth) & (manifest["source"] == source)
                     & manifest["slot"].isin(["0", "1", "2", "3"])]
    rows = []
    for view in views.itertuples(index=False):
        with h5py.File(view.path, "r") as f:
            meas = f[view.meas_key][:, :, view.depth_index]
            probe = f[view.probe_key][()]
            pots = f[view.target_key][()]
        rows.append({"slot": view.slot, "role": view.role, "view_id": view.view_id, "field_id": view.field_id,
                     "target_id": view.target_id, "candidate_id": view.candidate_id, "path": view.path,
                     "meas_total": float(meas.sum(dtype=np.float64)),
                     "meas_finite_nonnegative": bool(np.isfinite(meas).all() and (meas >= 0).all()),
                     "probe_sum": float(probe.sum(dtype=np.float64)), "probe_sum_manifest": float(view.probe_sum),
                     "target_digest_ok": (array_digest(pots) == view.targets_sha256
                                          and view.target_id == f"tgt-{view.targets_sha256[:16]}/d{depth:03d}"),
                     "target_plane_max": float(pots[:, :, view.depth_index].max())})
    order = {key: i for i, key in enumerate(SLOT_ORDER)}
    resolved = pd.DataFrame(rows)
    if len(resolved):
        rank = [order.get(key, len(order)) for key in zip(resolved["slot"], resolved["role"])]
        resolved = resolved.assign(_rank=rank).sort_values("_rank").drop(columns="_rank").reset_index(drop=True)
    return resolved


def slot_checks(resolved: pd.DataFrame) -> dict[str, bool]:
    """Routing checks of one resolved quartet: each slot reads its own field's file, probe and target.

    .. code-block:: python

        assert all(slot_checks(resolve_slots(manifest, uuid, 2, 260)).values())
    """
    if resolved.empty:
        return {"five candidates in slot order": False}
    first = resolved.drop_duplicates("slot").set_index("slot")
    slot1 = resolved[resolved["slot"] == "1"]
    probe = dict(zip(resolved["role"], resolved["probe_sum"]))
    return {
        "five candidates in slot order": list(zip(resolved["slot"], resolved["role"])) == SLOT_ORDER,
        "own file per candidate": bool(resolved["path"].is_unique),
        "four distinct fields": int(first["field_id"].nunique()) == 4,
        "four distinct targets": int(first["target_id"].nunique()) == 4,
        "slot-1 signs share field and target": (slot1["field_id"].nunique() == 1 and slot1["target_id"].nunique() == 1
                                               and slot1["candidate_id"].nunique() == 2),
        "target digests read from each file": bool(resolved["target_digest_ok"].all()),
        "probe sums read = manifest": bool((resolved["probe_sum"] == resolved["probe_sum_manifest"]).all()),
        "finite nonnegative inputs": bool(resolved["meas_finite_nonnegative"].all()),
        "alpha105 probe sum > baseline": probe.get("alpha105_E", 0) > probe.get("baseline", np.inf),
    }


def _window(plane: np.ndarray) -> np.ndarray:
    """The fixed log window of one linear plane, before the channel normalization."""
    return np.clip(np.log1p(plane.astype(np.float64) / OFFSET) / np.log1p(CEILING / OFFSET), 0, 1)


def contact_sheet(manifest: pd.DataFrame, uuid: str, alpha: int, depths: Sequence[int], png: Path, csv: Path
                  ) -> pd.DataFrame:
    """Four-role contact sheet of one smoke specimen: per depth, the log-window input and ``dataPots`` of each slot.

    Columns follow :data:`SLOT_ORDER`; ``imshow(origin="upper")`` with x = column and y = row. Input panels use the
    fixed window [0, 1]; target panels share log10 limits (1st and 99.9th percentile) across each row.

    Returns
    -------
    pd.DataFrame
        One row per panel with view, field and target IDs, path, dataset, depth and display limits (saved to ``csv``).

    .. code-block:: python

        panels = contact_sheet(manifest, uuid, 2, (60, 260, 500), FIGURES / "a.png", FIGURES / "a.csv")
    """
    views = manifest[(manifest["uuid"] == uuid) & (manifest["nominal_alpha_mrad"] == alpha)
                     & (manifest["source"] == "generated")]
    fig = Figure(figsize=(2.6 * len(SLOT_ORDER) + 0.8, 2.5 * 2 * len(depths)), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(2 * len(depths), len(SLOT_ORDER), squeeze=False)
    records = []
    for r, depth in enumerate(depths):
        planes = []
        for slot, role in SLOT_ORDER:
            view = views[(views["slot"] == slot) & (views["role"] == role) & (views["depth_A"] == depth)].iloc[0]
            with h5py.File(view["path"], "r") as f:
                meas = f[view["meas_key"]][:, :, int(view["depth_index"])]
                pots = f[view["target_key"]][:, :, int(view["depth_index"])]
            planes.append((view, _window(meas), np.log10(np.maximum(pots.astype(np.float64), 1e-12))))
        logs = np.concatenate([p[2].ravel() for p in planes])
        low, high = np.percentile(logs, [1, 99.9])
        for c, (view, window, log_pots) in enumerate(planes):
            top, bottom = axes[2 * r, c], axes[2 * r + 1, c]
            image = top.imshow(window, origin="upper", cmap="viridis", vmin=0, vmax=1)
            target = bottom.imshow(log_pots, origin="upper", cmap="magma", vmin=low, vmax=high)
            top.set_title(f"slot {view['slot']} · {view['role']}\n{view['field_id'][:14]}", fontsize=8)
            bottom.set_title(f"dataPots · {view['target_id'][:12]}", fontsize=8)
            for ax in (top, bottom):
                ax.set_xticks([])
                ax.set_yticks([])
            if c == 0:
                top.set_ylabel(f"input w\n{depth} Å", fontsize=9)
                bottom.set_ylabel(f"log10 dataPots\n{depth} Å", fontsize=9)
            for quantity, key, vmin, vmax in (("input window w", view["meas_key"], 0.0, 1.0),
                                              ("log10 dataPots", view["target_key"], float(low), float(high))):
                records.append({"uuid": uuid, "nominal_alpha_mrad": alpha, "depth_A": depth, "slot": view["slot"],
                                "role": view["role"], "quantity": quantity, "dataset": key,
                                "depth_index": int(view["depth_index"]), "view_id": view["view_id"],
                                "field_id": view["field_id"], "target_id": view["target_id"], "path": view["path"],
                                "vmin": vmin, "vmax": vmax})
        fig.colorbar(image, ax=axes[2 * r, -1], fraction=0.05)
        fig.colorbar(target, ax=axes[2 * r + 1, -1], fraction=0.05)
    formula = views["pretty_formula"].iloc[0]
    fig.suptitle(f"train smoke · {formula} {uuid[:8]} · nominal α {alpha} mrad · generated stacks, one field per slot "
                 "(x = col, y = row)", fontsize=10)
    png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png, dpi=110)
    panels = pd.DataFrame(records)
    replace_atomically(csv, panels.to_csv(index=False, lineterminator="\n"))
    return panels


def s2_01_row(evidence: Mapping[str, Any] | None) -> CheckRow:
    """S2-01: per-axis variance, cross-field correlation and pairwise RMS within finite-sample tolerances.

    .. code-block:: python

        row = s2_01_row(load_evidence())
    """
    expected = ("mean square of u/sigma = 1 per axis, cross-field correlation = rho per axis and pairwise difference "
                "RMS = sqrt(2(1-rho)) RMS(sigma), each within 5 standard errors, for both smoke specimens at rho 0.95 "
                "and the toy controls rho 0 and 1")
    if evidence is None:
        return CheckRow("S2-01", "PENDING", expected, "smoke job not run", notes="submit the smoke job")
    stats = evidence["field_statistics"]
    stats = stats.assign(ratio=(stats["observed"] - stats["expected"]).abs() / stats["tolerance"])
    summary = stats.groupby(["rho", "statistic"]).agg(n=("passed", "size"), passed=("passed", "sum"),
                                                      worst=("ratio", "max"))
    parts = [f"rho {rho:g} {stat}: {int(r.passed)}/{int(r.n)} (worst {r.worst:.2f} tol)"
             for (rho, stat), r in summary.iterrows()]
    return CheckRow("S2-01", "PASS" if bool(stats["passed"].all()) else "FAIL", expected,
                    f"{int(stats['passed'].sum())}/{len(stats)} within tolerance; " + "; ".join(parts),
                    inputs={"specimens": sorted(stats["uuid"].unique())},
                    evidence=[str(STAGE_DIR / "field_statistics.csv")])


def s2_02_row(evidence: Mapping[str, Any] | None) -> CheckRow:
    """S2-02: archive field digests reproduced and clean measurement/target parity on the rebuilt fields.

    .. code-block:: python

        row = s2_02_row(load_evidence())
    """
    expected = ("field digests equal the archive for every slot and archived rho; ThB6 field 0 baseline 2 mrad and every "
                "other rebuilt stack within log-image L2 <= 1e-5, dataPots max-abs rel <= 1e-7, probe sum rel <= 1e-6")
    if evidence is None:
        return CheckRow("S2-02", "PENDING", expected, "smoke job not run", notes="submit the smoke job")
    digests, parity, job = evidence["field_digests"], evidence["parity"], evidence["job"]
    generated = parity[parity["comparison"] == "generated vs archive"]
    primary = generated[generated["primary"].astype(bool)]
    repeat = parity[parity["comparison"] != "generated vs archive"]
    ok = bool(digests["match"].all()) and len(primary) == 1 and bool(generated["passed"].astype(bool).all())
    p = primary.iloc[0] if len(primary) else None
    floor = job["archive_parity_floor"]
    observed = (f"field digests {int(digests['match'].sum())}/{len(digests)} equal; generated stacks within tolerance "
                f"{int(generated['passed'].astype(bool).sum())}/{len(generated)} (worst image "
                f"{generated['image_log_l2'].max():.2e}, worst targets {generated['targets_max_rel'].max():.2e}, worst "
                f"probe sum {generated['probe_sum_rel'].max():.1e}); targets bitwise equal "
                f"{int(generated['targets_sha256_match'].astype(bool).sum())}/{len(generated)}")
    if p is not None:
        observed += (f"; primary: image {p['image_log_l2']:.2e}, targets {p['targets_max_rel']:.2e}, probe sum "
                     f"{p['probe_sum']:.6f} vs {p['probe_sum_reference']:.6f}")
    if len(repeat):
        r = repeat.iloc[0]
        observed += f"; this-environment repeat image {r['image_log_l2']:.2e}, targets {r['targets_max_rel']:.2e}"
    observed += (f"; archive repeat floor image {floor['repeat_image_error']:.2e}, targets "
                 f"{floor['repeat_targets_error']:.2e}")
    return CheckRow("S2-02", "PASS" if ok else "FAIL", expected, observed,
                    inputs={"tolerances": job["tolerances"], "generator": job["generator"]},
                    evidence=[str(STAGE_DIR / "field_digests.csv"), str(STAGE_DIR / "parity.csv")])


def s2_03_row(evidence: Mapping[str, Any] | None, manifest_problems: Sequence[str],
              slots: Mapping[str, Mapping[str, bool]]) -> CheckRow:
    """S2-03: the four smoke slots resolve to their own intensity, probe and target; restart reuses complete files.

    .. code-block:: python

        row = s2_03_row(evidence, problems, {uuid: slot_checks(resolved)})
    """
    expected = ("manifest bytes equal the job record and validate; for each smoke specimen the 5 slot candidates "
                "open their own file, 4 distinct fields and targets, slot-1 signs share field and target; unchanged "
                "rerun writes 0 stacks; after deleting one sidecar and leaving a stale temporary file exactly that "
                "stack is rewritten and the stale file removed; archive references checksum-verified")
    if evidence is None:
        return CheckRow("S2-03", "PENDING", expected, "smoke job not run", notes="submit the smoke job")
    restart, job = evidence["restart"], evidence["job"]
    last = restart.iloc[-1]
    restart_ok = (bool(restart["passed"].dropna().astype(bool).all()) and bool(last["stale_removed"])
                  and bool(last["rewritten_is_probe"]))
    failed_slots = {u: [k for k, v in checks.items() if not v] for u, checks in slots.items()}
    slots_ok = len(slots) > 0 and not any(failed_slots.values())
    refs_ok = bool(job["parts"]["archive_references_verified"])
    ok = not manifest_problems and slots_ok and restart_ok and refs_ok
    passes = "; ".join(f"{r['pass']}: {int(r['written'])} written / {int(r['reused'])} reused"
                       for _, r in restart.iterrows())
    observed = (f"manifest {job['manifest']['rows']} views, {job['manifest']['stacks']} stacks, problems "
                f"{list(manifest_problems) or 'none'}; slot failures {failed_slots}; {passes}; stale removed "
                f"{bool(last['stale_removed'])}; rewritten = probe {bool(last['rewritten_is_probe'])}; archive "
                f"references verified {refs_ok}")
    return CheckRow("S2-03", "PASS" if ok else "FAIL", expected, observed,
                    inputs={"manifest": job["manifest"]["path"], "manifest_sha256": job["manifest"]["sha256"]},
                    evidence=[str(STAGE_DIR / "restart.csv"), str(STAGE_DIR / "smoke_job.json"), str(FIGURES)])


def write_report(rows: Sequence[CheckRow], evidence: Mapping[str, Any] | None,
                 figures: Sequence[Path]) -> tuple[Path, Path]:
    """Write ``reports/stage_02/checks.csv`` and ``reports/stage_02.json`` from the same rows.

    .. code-block:: python

        write_report([s2_01_row(e), s2_02_row(e), s2_03_row(e, problems, slots)], e, figures)
    """
    extra = {"state": "ready for Iman / verification pending",
             "written_by": "notebooks/stage02_smoke_generation_check.ipynb", "departures": list(DEPARTURES),
             "figures": [str(f) for f in figures]}
    if evidence is not None:
        job = evidence["job"]
        extra |= {"smoke_job": {k: job[k] for k in ("slurm_job_id", "host", "device_name", "written_utc", "smoke_root",
                                                    "smoke_bytes", "timing", "wall_s", "parts", "manifest")}}
    return write_stage_report(REPORTS, 2, TITLE, list(rows), extra=extra)
