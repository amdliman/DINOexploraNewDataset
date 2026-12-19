"""Metadata inventory and machine-readable records for Stage 3D proposal r1 (design only; no arrays, model or job).

Version-controlled, path-correct copy of ``reports/v3/stage_03d/proposal_r1/build_proposal_3d_r1.py`` (original SHA-256
``2110748d9de50787ea0418a735aa70d2ec0dc76b3979e571e597eac90e734e38``; ``.gitignore`` excludes Python under ``reports/``).
The only changes: the output folder is a required argument instead of the script's own folder, and the sealed
``proposal_r1`` folder is refused, so a re-run can never overwrite the historical evidence. Governing files, code and
configuration are read from the live tree, so a re-run after commit ``500f6ac`` reports the moved HEAD and changed
config/status digests as FAIL rows by design; the matrix, data inventory and snapshot checks are what reproduce.

Reads paths, file sizes, snapshot manifests, small JSON/CSV records and selected parquet columns. The V1 clean manifest
is read with the production filter ``split in (train, validation)``, so retired V1 test rows are never loaded. The 1A
frame tables are read for identity columns only (no outcome column). No HDF5 array, checkpoint or prediction is
opened. Bulk files are matched against their snapshot manifests only; the approved run must re-hash them.

Writes ``inventory.json`` (checks), ``sources.json`` (pins, reuse evidence, checked-now versus deferred, missing
inputs) and ``matrix.json`` (the proposed comparison matrix) into the folder given as the only argument.

.. code-block:: bash

    cd /pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
    CUDA_VISIBLE_DEVICES= /pscratch/sd/i/iman/0_conda/DINOexploraNewDataset/bin/python -I \
        verification/v3_build_proposal_3d_r1.py "$SCRATCH"/proposal_r1_rebuild
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow.parquet as pq

PROJECT = Path("/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset")
REPORTS = PROJECT / "reports" / "v3"
SRC = PROJECT / "src" / "dinoexplora_pilot"
SEALED = REPORTS / "stage_03d" / "proposal_r1"   # never written by this copy
V1_MANIFEST = Path("/pscratch/sd/i/iman/1_datasets/simulated_Bragg/dinov3_explora_physical_views_pilot_v1/clean/"
                   "manifest.parquet")
V1_MANIFEST_SHA256 = "0a230f498416bfe0173e34940b8862277bf7d2f28b81b2f929fcfebcc16c1dc7"   # configs/pilot.yaml
V2_JOB = PROJECT / "reports/v2/physical_transfer/job_62941819"
EXPECTED_HEAD = "500f6acf3fc1116d0c0e973b62d96696bad78932"

GOVERNING = {
    "v3_7_design_prompt": ("prompts/V3_7_Probe_Conditioned_IMG_Design.md",
                           "2944608ceafd6b697f091c1ab05117f0ec15f6e1ddb5fe9761cfe38634ea785c"),
    "session_index": ("prompts/README.md", None),
    "master_prompt": ("prompts/DINOv3_ExPLoRA_V3_Intensity_Aware_Physics_Guided_Staged_Agent_Prompt_Rev2.md", None),
    "alternatives": ("prompts/Bragg_Detection_Alternatives.md", None),
    "v3_status": ("V3_STAGE_STATUS.md", None),
    "config_v3": ("configs/pilot_v3.yaml", "92dbe815ed383dc6c22484b7b2a07496a61c6a6f0ae0d70d7da04a7ebc949cca"),
    "config_v2": ("configs/pilot_v2.yaml", "3c6ba1b65db8731bd92c060984cf26e8191011aa21b22c184ebfd7c40beb6713"),
    "conditions_baseline": ("configs/conditions/baseline.json", None),
    "conditions_defocus_p_B": ("configs/conditions/defocus_p_B.json", None),
    "conditions_defocus_m_C": ("configs/conditions/defocus_m_C.json", None),
    "conditions_astig_D": ("configs/conditions/astig_D.json", None),
    "conditions_alpha105_E": ("configs/conditions/alpha105_E.json", None),
}
CODE = ("views.py", "v2/controls.py", "physics.py", "counting.py", "probe_targets.py", "a7.py", "detection.py",
        "probe.py", "v2/physical_transfer_data.py", "v3/readout.py", "v3/stage03a.py", "v3/stage03c.py",
        "v3/replay03c.py", "v3/scoring.py", "v3/metrics.py", "v3/stage01.py")
SNAPSHOTS = {
    "stage01a": ("stage_01/verified_job63282574", "bbaa7ee62814ec19bf683ed9597f03ab6bcdc0490ce8143bf13caef4f38c7766"),
    "stage03a": ("stage_03a/verified_job63381268", "ad3e837aaae0ca834113c710fd580dd17f0b86ed97191cc27930b93a828432b8"),
    "stage03c": ("stage_03c/verified_job63426720", "54f8595ae74b4be4edf4f3362ba4674e4bd81c82e12fa218852d4109b2d0757d"),
    "replay_r3": ("stage_03c_replay/verified_job63454506",
                  "13e1e75ed8fa2322f5cc8f8d2a4754eb23e79a6126e3f33d8aa8ec2494527ff8"),
    "freeze_r3": ("stage_03c/freeze_r3", "6d9713d3bf43812c444aa5f9e1ae1d40d94fa7d46207e93b490b630283a90863"),
}
CONDITIONS = ("clean", "nominal_counted", "defocus_p_B", "defocus_m_C", "astig_D", "alpha105_E")
PHYSICAL = {"defocus_p_B": 1 / 6, "defocus_m_C": 1 / 6, "astig_D": 1 / 3, "alpha105_E": 1 / 3}
# The reusable IMG fits: (seed, snapshot key, fit folder). Partitions and candidates live under the same fit name.
IMG_REUSE = (("h0", "stage03a", "IMG"), ("h1", "stage03c", "IMG_h1"))
PARTITION_FILES = ("events.parquet", "matches.parquet", "metrics.json", "draws.npz", "extras.json")
META_COLUMNS = ["split", "family_id", "uuid", "logical_id", "view_id", "slot", "role", "source",
                "nominal_alpha_mrad", "semiangle_effective_mrad", "aberrations_json", "energy_kev", "orientation",
                "probe_position_A", "depth_A", "depth_index", "path", "meas_key", "probe_key", "file_sha256",
                "file_bytes", "probe_sum", "q_step_inv_A", "q0_row", "q0_col", "generator_version", "backend",
                "device_name", "field_sha256", "targets_sha256"]
IDENTITY_1A = ["logical_id", "view_id", "family_id", "role", "nominal_alpha_mrad", "semiangle_effective_mrad",
               "probe_sum", "file_sha256", "aberrations_json"]
ROUNDOFF_REL = 1e-6   # probe-sum agreement expected from float32 storage and summation order alone


# ---------------------------------------------------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------------------------------------------------


def sha256_file(path: Path) -> str:
    """SHA-256 of a file's bytes, read in 8 MiB blocks.

    .. code-block:: python

        sha256_file(PROJECT / "configs/pilot_v3.yaml")
    """
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 23), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(value: object) -> str:
    """SHA-256 of canonical JSON (same rule as ``v2.common.fingerprint``, re-implemented here).

    .. code-block:: python

        fingerprint([["a", 1]])
    """
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def manifest(folder: Path) -> dict[str, str]:
    """A snapshot's ``SHA256SUMS`` as ``{relative path: sha256}``.

    .. code-block:: python

        sums = manifest(REPORTS / "stage_03a/verified_job63381268")
    """
    out = {}
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        if line.strip():
            digest, rel = line.split(maxsplit=1)
            out[rel.strip().lstrip("*").removeprefix("./")] = digest
    return out


class Checks:
    """An ordered list of named checks with expected and observed values.

    .. code-block:: python

        checks = Checks()
        checks.add("C-01", "config digest", True, "92dbe815", "92dbe815")
    """

    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []

    def add(self, cid: str, what: str, ok: bool | None, expected: Any, observed: Any) -> bool:
        status = "INFO" if ok is None else ("PASS" if ok else "FAIL")
        self.rows.append({"id": cid, "check": what, "status": status, "expected": expected, "observed": observed})
        return bool(ok) if ok is not None else True


def rel_spread(values: pd.Series, reference: float) -> float:
    """Largest ``|v - reference| / reference`` (float64).

    .. code-block:: python

        rel_spread(pd.Series([1.0, 1.0 + 1e-9]), 1.0)
    """
    v = values.astype("float64").to_numpy()
    return float(max(abs(x - reference) for x in v) / reference) if len(v) else math.nan


def aberration_summary(series: pd.Series) -> dict[str, Any]:
    """Distinct aberration names, the distinct values per name, and the number of distinct JSON strings.

    .. code-block:: python

        aberration_summary(pd.Series(['{"C10": -2000.0}']))
    """
    names: dict[str, set[float]] = {}
    for text in series.unique():
        for k, v in json.loads(text).items():
            names.setdefault(k, set()).add(round(float(v), 12))
    return {"distinct_json": int(series.nunique()),
            "names": {k: (sorted(v) if len(v) <= 6 else f"{len(v)} distinct values") for k, v in sorted(names.items())}}


def wavelength_A(energy_kev: float) -> float:
    """Relativistic electron wavelength in Å (CODATA constants).

    .. code-block:: python

        round(wavelength_A(300.0), 6)   # 0.019687
    """
    h, m0, e, c = 6.62607015e-34, 9.1093837015e-31, 1.602176634e-19, 299792458.0
    v = energy_kev * 1e3
    return h / math.sqrt(2 * m0 * e * v * (1 + e * v / (2 * m0 * c**2))) * 1e10


# ---------------------------------------------------------------------------------------------------------------------
# Inventory
# ---------------------------------------------------------------------------------------------------------------------


def git_identity(checks: Checks) -> dict[str, Any]:
    """HEAD, origin/main and the porcelain status (the proposal folder itself shows as untracked)."""
    def run(*args: str) -> str:
        return subprocess.run(["git", "-C", str(PROJECT), *args], capture_output=True, text=True, check=True).stdout

    head, origin = run("rev-parse", "HEAD").strip(), run("rev-parse", "origin/main").strip()
    status = [line for line in run("status", "--porcelain").splitlines() if line.strip()]
    checks.add("G-01", "git HEAD is the reviewed V3.7 commit and equals origin/main", head == EXPECTED_HEAD == origin,
               EXPECTED_HEAD, {"HEAD": head, "origin/main": origin})
    checks.add("G-02", "working tree at inventory time", None, "only this proposal's new files", status)
    return {"head": head, "origin_main": origin, "status_porcelain": status}


def governing(checks: Checks) -> tuple[dict[str, Any], dict[str, str]]:
    """Digests of the governing prompts, configs and condition files, and of the code the design reuses."""
    files = {}
    for key, (rel, pinned) in GOVERNING.items():
        digest = sha256_file(PROJECT / rel)
        files[key] = {"path": rel, "sha256": digest}
        if pinned:
            checks.add(f"F-{key}", f"{rel} equals its recorded digest", digest == pinned, pinned, digest)
    code = {rel: sha256_file(SRC / rel) for rel in CODE}
    return files, code


def static_code_facts(checks: Checks) -> dict[str, Any]:
    """Source-text facts the design depends on (no import of production code)."""
    controls = (SRC / "v2/controls.py").read_text()
    views = (SRC / "views.py").read_text()
    physics = (SRC / "physics.py").read_text()
    s3a = (SRC / "v3/stage03a.py").read_text()
    a7 = (SRC / "a7.py").read_text()
    facts = {
        "hybrid_exponent_0.15": "MAGNITUDE_EXPONENT = 0.15" in controls,
        "unit_sum_ifftshift_kernel": "np.fft.ifftshift(probe.astype(np.float64) / probe.sum(dtype=np.float64))"
                                     in controls,
        "float64_correlation": "np.fft.fft2(meas.astype(np.float64)) * np.conj(np.fft.fft2(kernel))" in controls,
        "log_window_constants": "OFFSET, CEILING = 7.55e-5, 2.02" in views,
        "three_identical_channels": "window.unsqueeze(-3) - mean) / std" in views,
        "soft_probe_aperture": '"probe_aperture": "soft"' in physics,
        "probe_is_entrance_plane": "np.ascontiguousarray(crop[0])" in physics,
        "probe_max_normalized": "probe *= np.divide(1, probe.max())" in physics,
        "decode_mask_uses_effective_alpha": "alphas = f.semiangle_effective_mrad.to_numpy(np.float64)" in s3a,
        "direct_beam_radius_doc_6.0794": "direct_beam_radius_px(2.0) - 6.0794" in a7,
    }
    checks.add("S-01", "source facts the design relies on", all(facts.values()), "all True", facts)
    return facts


def snapshots(checks: Checks) -> dict[str, Any]:
    """Full SHA-256 of each reused snapshot's SHA256SUMS against the recorded value."""
    out = {}
    for key, (rel, pinned) in SNAPSHOTS.items():
        folder = REPORTS / rel
        digest = sha256_file(folder / "SHA256SUMS")
        out[key] = {"folder": f"reports/v3/{rel}", "sha256sums_sha256": digest, "files": len(manifest(folder))}
        checks.add(f"P-{key}", f"{rel}/SHA256SUMS equals the recorded digest", digest == pinned, pinned, digest)
    return out


def img_reuse(checks: Checks) -> dict[str, Any]:
    """Reusable IMG h0/h1 e050 states, fit records, candidates and partitions, matched to their manifests."""
    out: dict[str, Any] = {}
    for seed, snap, fit in IMG_REUSE:
        folder = REPORTS / SNAPSHOTS[snap][0]
        sums = manifest(folder)
        wanted = [f"heads/{fit}/{n}" for n in ("fit.json", "history.csv", "epoch_050.pt")]
        wanted += [f"candidates/{fit}/e050/{c}.parquet" for c in CONDITIONS]
        wanted += [f"partitions/{fit}/e050/{c}/{n}" for c in CONDITIONS for n in PARTITION_FILES]
        missing = [w for w in wanted if w not in sums or not (folder / w).is_file()]
        small = [w for w in wanted if w.endswith(".json") and w in sums]
        rehash_bad = [w for w in small if sha256_file(folder / w) != sums[w]]
        ok = not missing and not rehash_bad
        checks.add(f"R-IMG-{seed}", f"{fit} e050: states, candidates and 6x{len(PARTITION_FILES)} partition files "
                   "listed and present; small JSON re-hashed", ok, f"{len(wanted)} files, 0 missing",
                   {"missing": missing, "rehash_mismatch": rehash_bad, "listed": len(wanted) - len(missing)})
        out[seed] = {"snapshot": f"reports/v3/{SNAPSHOTS[snap][0]}", "fit": fit,
                     "epoch_050_pt_sha256": sums.get(f"heads/{fit}/epoch_050.pt"),
                     "candidate_sha256": {c: sums.get(f"candidates/{fit}/e050/{c}.parquet") for c in CONDITIONS}}
    # Fit identities (state digests, seeds, updates); outcome tables are not read.
    fit_3a = json.loads((REPORTS / SNAPSHOTS["stage03a"][0] / "heads/IMG/fit.json").read_text())
    inputs_3a = json.loads((REPORTS / SNAPSHOTS["stage03a"][0] / "inputs.json").read_text())
    hf = pd.read_csv(REPORTS / SNAPSHOTS["stage03c"][0] / "head_fits.csv").set_index("fit")
    plan_3c = json.loads((REPORTS / SNAPSHOTS["stage03c"][0] / "plan.json").read_text())
    s3c = plan_3c["settings"]
    same_file = out["h0"]["epoch_050_pt_sha256"] == manifest(REPORTS / SNAPSHOTS["stage03c"][0]).get(
        "heads/IMG_h0/epoch_050.pt")
    ident = {
        "h0_3A": {"probe_seed": inputs_3a.get("probe_seed"), "order_seed": inputs_3a.get("order_seed"),
                  "batch": inputs_3a.get("batch"), "updates": fit_3a["updates"],
                  "initial_state": fit_3a["initial_state"], "e050_state": fit_3a["epoch_states"]["50"],
                  "batch_order_e050": fit_3a["batch_order"]["50"], "fit_seconds": fit_3a["seconds"],
                  "training_order_sha256": inputs_3a.get("order_sha256"), "optimizer": inputs_3a.get("optimizer")},
        "h0_3C_refit": {k: str(hf.loc["IMG_h0", k]) for k in ("probe_seed", "order_seed", "updates",
                                                              "initial_state", "e050_state", "seconds")},
        "h1_3C": {k: str(hf.loc["IMG_h1", k]) for k in ("probe_seed", "order_seed", "updates", "initial_state",
                                                        "e050_state", "seconds")},
        "head_seeds_3C": s3c.get("head_seeds"),
    }
    ok = (ident["h0_3A"]["e050_state"] == ident["h0_3C_refit"]["e050_state"]
          and ident["h0_3A"]["initial_state"] == ident["h0_3C_refit"]["initial_state"] and same_file
          and ident["h1_3C"]["probe_seed"] == "19" and ident["h1_3C"]["order_seed"] == "31"
          and ident["h0_3A"]["updates"] == 1250 and ident["h1_3C"]["updates"] == "1250")
    checks.add("R-IMG-identity", "3C IMG_h0 refit equals 3A IMG bitwise (state digests and .pt file); h1 = seeds "
               "19/31; 1,250 updates", ok, "equal", ident)
    out["identities"] = ident
    return out


def v1_rows(checks: Checks) -> pd.DataFrame:
    """Train and open-development rows of the V1 clean manifest (test rows are filtered at read)."""
    digest = sha256_file(V1_MANIFEST)
    checks.add("D-01", "V1 clean manifest digest equals configs/pilot.yaml views.clean_manifest_sha256",
               digest == V1_MANIFEST_SHA256, V1_MANIFEST_SHA256, digest)
    table = pq.read_table(V1_MANIFEST, columns=META_COLUMNS, filters=[("split", "in", ["train", "validation"])])
    rows = table.to_pandas()
    checks.add("D-02", "only train and validation rows were loaded", set(rows.split) <= {"train", "validation"},
               ["train", "validation"], sorted(set(rows.split)))
    return rows


def per_alpha(rows: pd.DataFrame, reference: Mapping[float, float] | None = None) -> dict[str, Any]:
    """Per nominal angle: effective angle, distinct probe sums and their spread, stacks and aberrations."""
    out = {}
    for alpha, g in rows.groupby("nominal_alpha_mrad"):
        ref = reference.get(float(alpha)) if reference else None
        out[str(int(alpha))] = {
            "rows": len(g), "stacks": int(g.path.nunique()), "families": int(g.family_id.nunique()),
            "alpha_eff_mrad": sorted(set(g.semiangle_effective_mrad.round(12).tolist())),
            "probe_sum_distinct": int(g.probe_sum.nunique()),
            "probe_sum": float(g.probe_sum.iloc[0]) if g.probe_sum.nunique() == 1 else None,
            "probe_sum_rel_to_reference": rel_spread(g.probe_sum, ref) if ref else None,
            "aberrations": aberration_summary(g.aberrations_json),
        }
    return out


def data_inventory(checks: Checks) -> dict[str, Any]:
    """Training, calibration-library and development metadata (no arrays)."""
    v1 = v1_rows(checks)
    train, dev = v1[v1.split == "train"], v1[v1.split == "validation"]
    img_train = train[(train.slot.astype(str) == "0") & (train.role == "baseline")]
    checks.add("D-03", "IMG training frames: 1,575 slot-0 baseline views of 21 families, 525 per nominal angle",
               len(img_train) == 1575 and img_train.family_id.nunique() == 21
               and img_train.groupby("nominal_alpha_mrad").size().eq(525).all(),
               "1575 / 21 / 525 each", {"rows": len(img_train), "families": int(img_train.family_id.nunique())})
    base_ref = {float(a): float(g.probe_sum.iloc[0]) for a, g in img_train.groupby("nominal_alpha_mrad")}
    train_by_role = {role: per_alpha(g, base_ref) for role, g in train.groupby("role")}
    one_probe = all(train_by_role["baseline"][a]["probe_sum_distinct"] == 1 for a in ("1", "2", "4"))
    eff_equal = (img_train.semiangle_effective_mrad == img_train.nominal_alpha_mrad).all()
    no_ab = img_train.aberrations_json.isin(["{}"]).all()
    checks.add("D-04", "training probe: one probe sum per nominal angle, effective = nominal, no aberrations",
               one_probe and eff_equal and no_ab, "1 per angle; True; True",
               {"baseline": train_by_role["baseline"], "effective_equals_nominal": bool(eff_equal),
                "aberration_free": bool(no_ab)})
    lib = train[train.role == "alpha105_E"]
    lib_ok = (lib.groupby("nominal_alpha_mrad").probe_sum.nunique().eq(1).all()
              and (lib.semiangle_effective_mrad - 1.05 * lib.nominal_alpha_mrad).abs().max() < 1e-9
              and lib.aberrations_json.isin(["{}"]).all())
    checks.add("D-05", "training-split library at 1.05/2.10/4.20 mrad: one aberration-free probe sum per angle",
               bool(lib_ok), "1 per angle", train_by_role.get("alpha105_E"))
    lib_ref = {float(a): float(g.probe_sum.iloc[0]) for a, g in lib.groupby("nominal_alpha_mrad")}
    aberrated = {r: train_by_role[r] for r in ("defocus_p_B", "defocus_m_C", "astig_D") if r in train_by_role}
    spread = max(v["probe_sum_rel_to_reference"] for r in aberrated.values() for v in r.values())
    checks.add("D-06", "training aberrated probes (not used for training): probe sum versus the baseline probe at "
               "the same angle (a necessary, not sufficient, sign of equal arrays)", spread <= ROUNDOFF_REL,
               f"<= {ROUNDOFF_REL:g} relative", {"max_rel": spread, "by_role": aberrated})
    # Development: nominal (V1 validation rows) and the V2 physical challenge.
    dev_by_alpha = per_alpha(dev, base_ref)
    checks.add("D-07", "development nominal views: 525 of 7 families; probe sums equal the training baseline",
               len(dev) == 525 and dev.family_id.nunique() == 7
               and max(v["probe_sum_rel_to_reference"] for v in dev_by_alpha.values()) <= ROUNDOFF_REL,
               "525 / 7 / <= 1e-6", dev_by_alpha)
    challenge = pd.read_parquet(V2_JOB / "development_challenge.parquet", columns=META_COLUMNS)
    recorded = json.loads((V2_JOB / "physical_inputs.json").read_text())["development_views"]
    fp = fingerprint(challenge.sort_values(["logical_id", "role"])[
        ["logical_id", "role", "field_sha256", "targets_sha256", "file_sha256"]].values.tolist())
    checks.add("D-08", "development challenge manifest equals the archived identity (physical_inputs.json)",
               fp == recorded, recorded, fp)
    challenge_by_role = {}
    for role, g in challenge.groupby("role"):
        ref = lib_ref if role == "alpha105_E" else base_ref
        challenge_by_role[role] = per_alpha(g, ref)
    worst = {r: max(v["probe_sum_rel_to_reference"] for v in d.values()) for r, d in challenge_by_role.items()}
    checks.add("D-09", "development challenge: probe sums versus the training library at the same effective angle",
               max(worst.values()) <= ROUNDOFF_REL, f"<= {ROUNDOFF_REL:g} relative",
               {"max_rel_by_role": worst, "by_role": challenge_by_role})
    eff_ok = all((g.semiangle_effective_mrad - (1.05 if r == "alpha105_E" else 1.0) * g.nominal_alpha_mrad).abs().max()
                 < 1e-9 for r, g in challenge.groupby("role"))
    checks.add("D-10", "development effective angles: 1.05 x nominal for alpha105_E, nominal otherwise", eff_ok,
               True, eff_ok)
    # 1A frame tables: identity columns only, in the scored order.
    identity = {}
    for cond in CONDITIONS:
        f = pd.read_parquet(REPORTS / SNAPSHOTS["stage01a"][0] / f"evidence/original/{cond}/frames.parquet",
                            columns=IDENTITY_1A)
        source = dev if cond in ("clean", "nominal_counted") else challenge[challenge.role == cond]
        src = source.set_index("view_id")
        same = (len(f) == 525 and f.view_id.isin(src.index).all()
                and (src.loc[f.view_id, "probe_sum"].to_numpy() == f.probe_sum.to_numpy()).all()
                and (src.loc[f.view_id, "logical_id"].to_numpy() == f.logical_id.to_numpy()).all()
                and (src.loc[f.view_id, "semiangle_effective_mrad"].to_numpy()
                     == f.semiangle_effective_mrad.to_numpy()).all())
        identity[cond] = {"frames": len(f), "matches_source_rows": bool(same),
                          "order_sha256": fingerprint(f.view_id.tolist())}
    checks.add("D-11", "1A evaluation frames (6 conditions): view, logical ID, probe sum and effective angle equal "
               "the source manifests", all(v["matches_source_rows"] for v in identity.values()), "6/6", identity)
    # Files used for inputs and probes: present with the recorded size (no hashing of HDF5 bulk).
    used = pd.concat([img_train, lib, dev, challenge])
    stacks = used.drop_duplicates("path")
    bad = [p for p, b in zip(stacks.path, stacks.file_bytes, strict=True)
           if not Path(p).is_file() or Path(p).stat().st_size != int(b)]
    checks.add("D-12", "every input/probe HDF5 stack present with its recorded size (content re-hash deferred)",
               not bad, f"{len(stacks)} stacks", {"stacks": len(stacks), "missing_or_size_mismatch": bad[:5],
                                                  "by_set": {"img_train": int(img_train.path.nunique()),
                                                             "library_alpha105_E_train": int(lib.path.nunique()),
                                                             "dev_nominal": int(dev.path.nunique()),
                                                             "dev_challenge": int(challenge.path.nunique())}})
    geom = {
        "q_step_inv_A": sorted(set(used.q_step_inv_A.round(12))), "q0": sorted(set(zip(used.q0_row, used.q0_col))),
        "energy_kev": sorted(set(used.energy_kev)), "probe_position_A": sorted(set(used.probe_position_A.astype(str))),
        "probe_key": sorted(set(used.probe_key)), "meas_key": sorted(set(used.meas_key)),
    }
    geom_ok = (len(geom["q_step_inv_A"]) == 1 and abs(geom["q_step_inv_A"][0] - 0.02) < 1e-9
               and geom["q0"] == [(128, 128)] and geom["energy_kev"] == [300.0] and len(geom["probe_position_A"]) == 1
               and geom["probe_key"] == ["dataProbe"])
    checks.add("D-13", "sampling, centre, energy, probe position and probe key identical for all used views",
               geom_ok, "0.02 1/A; (128,128); 300 keV; one position; dataProbe", geom)
    gen = {name: {c: sorted(set(g[c].astype(str))) for c in ("generator_version", "backend", "device_name")}
           for name, g in used.assign(set=used.split + "/" + used.role).groupby("set")}
    checks.add("D-14", "generator provenance by set (template-generator consistency is a numerical check later)",
               None, "recorded", gen)
    phi = challenge[challenge.role == "astig_D"].aberrations_json.map(lambda t: json.loads(t).get("phi12"))
    checks.add("D-15", "astig_D azimuth phi12 is drawn per specimen (specimen-linked simulator setting)", None,
               "recorded", {"distinct_phi12_dev": int(phi.nunique()), "dev_specimens": int(dev.uuid.nunique())})
    return {"train_by_role": train_by_role, "dev_nominal": dev_by_alpha, "challenge_by_role": challenge_by_role,
            "frame_identity_1A": identity, "geometry": geom, "generator": gen,
            "counts": {"img_train_rows": len(img_train), "library_rows": len(lib), "dev_rows": len(dev),
                       "challenge_rows": len(challenge), "stacks": len(stacks)}}


def derived_geometry(checks: Checks) -> dict[str, Any]:
    """Disk radii in detector pixels at every effective angle, and the A7 direct-beam radius as a cross-check."""
    lam = wavelength_A(300.0)
    dq = 0.02
    radii = {f"{a:.2f}": a * 1e-3 / (lam * dq) for a in (1.0, 1.05, 2.0, 2.1, 4.0, 4.2)}
    beam = 1 + radii["2.00"]
    checks.add("X-01", "disk radius from lambda(300 keV) and dq = 0.02 1/A reproduces A7's direct-beam radius at "
               "2 mrad (1 + r = 6.0794 px)", abs(beam - 6.0794) < 5e-4, 6.0794, round(beam, 5))
    return {"lambda_A": lam, "dq_inv_A": dq, "disk_radius_px": radii,
            "fixed_over_angle_radius": {"1": radii["2.00"] / radii["1.00"], "4": radii["2.00"] / radii["4.00"]},
            "alpha105_radius_change_px": {k: radii[b] - radii[a] for k, a, b in
                                          (("1", "1.00", "1.05"), ("2", "2.00", "2.10"), ("4", "4.00", "4.20"))}}


# ---------------------------------------------------------------------------------------------------------------------
# The proposed matrix (design content; checked for internal consistency below)
# ---------------------------------------------------------------------------------------------------------------------


def build_matrix(written: str, head: str) -> dict[str, Any]:
    """The proposed comparison matrix, including branch-dependent rows, shared fits and separate evaluations."""
    seeds = {"h0": {"probe_seed": 17, "order_seed": 29}, "h1": {"probe_seed": 19, "order_seed": 31}}
    kernels = {
        "P_fixed": "training-split baseline dataProbe at 2.00 mrad (P0 = P_alpha=2.00), one array for every frame",
        "P_angle": ("training-split dataProbe at the frame's calibrated effective semiangle: baseline views "
                    "for 1.00/2.00/4.00 mrad, alpha105_E views for 1.05/2.10/4.20 mrad; template = the first stack "
                    "in sorted (family_id, view uuid) order; all 21 training stacks at that angle must agree within "
                    "tau_round (audit A1) or the run stops (B0); key = semiangle_effective_mrad matched exactly "
                    "(1e-9 mrad), a missing key stops the run; no rounding to a nominal angle"),
        "P_matched": "the evaluated view's own dataProbe from the same HDF5 file as its dataMeas",
        "P_nominal": "training-split baseline dataProbe at the frame's nominal angle (diagnostic D-cal only)",
    }
    arms = [
        {"id": "IMG", "channel_3": "X3 (third copy of the log-windowed image)", "training": "reused",
         "fits": {s: {"source": src, "fit": fit, "epoch": "e050"} for s, src, fit in
                  (("h0", "reports/v3/stage_03a/verified_job63381268", "IMG"),
                   ("h1", "reports/v3/stage_03c/verified_job63426720", "IMG_h1"))},
         "reuse_condition": "parity tests R1-R4 pass; otherwise refit h0/h1 in the job (fallback, +2 fits)"},
        {"id": "IMG-Fixed", "channel_3": "T(C(M, P_fixed))", "training": "new", "fits": ["h0", "h1"]},
        {"id": "IMG-Angle", "channel_3": "T(C(M, P_angle))", "training": "new", "fits": ["h0", "h1"]},
        {"id": "IMG-Matched", "channel_3": "T(C(M, P_matched))",
         "training": "shared with IMG-Angle: on the 1,575 training frames P_matched = P_angle bitwise by construction "
                     "(audit A1 must confirm exact tensor equality before the fit is shared)",
         "fits": [], "evaluation": "B2 only: IMG-Angle weights with matched inputs; scored separately only in "
                                   "conditions classified 'distinguishable'"},
    ]
    audit = {
        "when": "first step of the approved job, after pins and fixtures, before any fit; label-free (no reference, "
                "target or prediction is read); outcome written to a sealed receipt that selects the branch",
        "populations": ["clean training inputs (1,575)", "each of the 6 development conditions (525 each)"],
        "kernel_metrics": "unit-sum kernels K = P / sum(P): relative L2 ||Ka - Kb|| / ||Kb||, Pearson correlation, "
                          "azimuthal radial profile about (128, 128) in 0.5 px bins with its half-height radius r50, "
                          "centroid offset from (128, 128)",
        "response_metrics": "on the same M: per-frame relative L2 of C(M, Pa) - C(M, Pb) over all pixels and inside "
                            "the effective-angle geometric mask; Pearson correlation",
        "input_metrics": "final float32 channel-3 tensors: exact equality (torch.equal), max |dZ|, relative L2",
        "tolerances": {"tau_round": 1e-5, "tau_info": 1e-2,
                       "basis": "float32 storage of max-normalized probes (2^-24 ~ 6e-8) and the float32 FFT path "
                                "of the generator (~1e-6 relative); observed probe-sum spread at fixed angle <= "
                                "3.8e-7. The smallest angle effect in the data (alpha105_E, +5%) gives a kernel "
                                "relative L2 near 0.3 for ideal disks: about five orders above roundoff",
                       "r50_vs_calibration_px": 0.5, "centroid_px": 0.05},
        "classification": {"identical": "channel-3 tensors bitwise equal for every frame",
                           "redundant": "max over frames of relative L2 <= tau_round",
                           "distinguishable": "95th percentile over frames of relative L2 >= tau_info",
                           "ambiguous": "otherwise; reported, treated as not distinguishable for any claim"},
        "positive_control": "every aberration-free development view (clean and nominal_counted at 1/2/4 mrad, "
                            "alpha105_E at 1.05/2.10/4.20 mrad) has its own dataProbe within tau_round of the library "
                            "kernel at its effective angle (metadata: equal probe sums); failure means a generator mismatch: "
                            "the matched-probe claim is excluded (B1 or B4), Fixed and Angle remain valid",
        "same_angle_swaps": [("astig_D: each view's probe replaced by the probe of the next specimen (sorted uuid) at the "
                             "same angle"), "defocus_p_B <-> defocus_m_C probes at the same angle and logical frame",
                             "nominal library probe in place of each aberrated view's own probe"],
        "fixtures": ["integer-translated disk: response maximum at the translated pixel",
                     "Fourier-shifted disk (0.5, 0.25 px): parabolic peak within 0.05 px",
                     "disk straddling the border: circular wraparound at the wrapped location",
                     "FFT origin: ifftshift places index 128 at 0; kernel centroid within 0.05 px of (128, 128)",
                     "finite responses; bitwise-repeatable float64 computation; float32 cast; clip-free asinh",
                     "count parity: preprocess(M) equals the existing X bitwise for every counted frame",
                     "channels 1-2 of every variant equal X1-X2 bitwise; IMG input equals X bitwise"],
        "fixed_vs_angle": "C(M, P_fixed) vs C(M, P_angle) on 1 and 4 mrad frames: must be 'distinguishable', else B4",
        "branch_rule": "B0 if any blocker; else B2 if the positive control passed and some condition is "
                       "'distinguishable' for matched vs angle; else B4 if fixed vs angle is not 'distinguishable' "
                       "on the 1 and 4 mrad training inputs; else B1",
    }
    diagnostics = [{"id": "D-cal", "what": "IMG-Angle weights on alpha105_E with P_nominal instead of P_angle",
                    "question": "cost of using the nominal angle when the effective angle is 5% larger",
                    "role": "secondary diagnostic; never a matched-probe claim", "fits": 0,
                    "partitions": 2}]
    branches = [
        {"id": "B0", "evidence": "pin or digest mismatch, leakage, failed count parity or fixture, a library template not unique "
                                 "within tau_round, non-finite inputs or zero scale (an IMG reuse parity failure "
                                 "triggers the refit fallback instead)",
         "design": "document the blocker, retain IMG and stop before any fit", "new_fits": 0},
        {"id": "B1", "evidence": "Matched indistinguishable from Angle at evaluation (expected)",
         "design": "IMG, IMG-Fixed, IMG-Angle; omit the matched-probe claim", "new_fits": 4,
         "primary": "IMG-Angle - IMG"},
        {"id": "B2", "evidence": "training tensors identical, matched evaluation inputs differ beyond tau_info in at "
                                 "least one condition",
         "design": "one fit per seed shared by Angle and Matched; score the inference swap", "new_fits": 4,
         "primary": "IMG-Matched - IMG (inference swap)"},
        {"id": "B3", "evidence": "distinct Angle and Matched training tensors (impossible with the locked 1,575 "
                                 "baseline training frames; listed for completeness)",
         "design": "all four arms trained, paired starts", "new_fits": 6, "primary": "IMG-Matched - IMG"},
        {"id": "B4", "evidence": "Angle indistinguishable from Fixed (only a common filter usable)",
         "design": "IMG and IMG-Fixed only", "new_fits": 2, "primary": "IMG-Fixed - IMG"},
    ]
    contrasts = [
        {"id": "C1", "contrast": "IMG-Angle - IMG", "role": "primary in B1 (expected); control otherwise"},
        {"id": "C2", "contrast": "IMG-Fixed - IMG", "role": "control (generic filtering); primary in B4"},
        {"id": "C3", "contrast": "IMG-Angle - IMG-Fixed", "role": "secondary: incremental angle claim"},
        {"id": "C4", "contrast": "IMG-Matched - IMG", "role": "primary in B2/B3 only"},
        {"id": "C5", "contrast": "IMG-Matched - IMG-Fixed", "role": "secondary, B2/B3 only"},
        {"id": "C6", "contrast": "IMG-Matched - IMG-Angle", "role": "secondary, B2/B3 only (same weights in B2)"},
        {"id": "D-cal", "contrast": "IMG-Angle[P_nominal] - IMG-Angle on alpha105_E", "role": "diagnostic"},
    ]
    partitions = []
    for arm, src in (("IMG", "reused"), ("IMG-Fixed", "new"), ("IMG-Angle", "new")):
        for seed in seeds:
            for cond in CONDITIONS:
                partitions.append({"arm": arm, "seed": seed, "condition": cond, "epoch": "e050", "source": src,
                                   "branches": ["B1", "B2", "B3"]})
    for seed in seeds:
        partitions.append({"arm": "IMG-Angle[P_nominal]", "seed": seed, "condition": "alpha105_E", "epoch": "e050",
                           "source": "new evaluation of IMG-Angle weights", "branches": ["B1", "B2", "B3"]})
        for cond in CONDITIONS:
            partitions.append({"arm": "IMG-Matched", "seed": seed, "condition": cond, "epoch": "e050",
                               "source": "B2: IMG-Angle weights; shares the IMG-Angle partition wherever the matched "
                                         "input equals the angle input bitwise", "branches": ["B2"]})
    return {
        "stage": "3D", "revision": "r1", "status": "PROPOSAL_ONLY_NOT_APPROVED", "written": written, "git_head": head,
        "authority": "prompts/V3_7_Probe_Conditioned_IMG_Design.md (design only; no implementation, job or holdout)",
        "unit_of_sampling": "family: 7 open development families; point row + 2,000 pinned whole-family resamples "
                            "(reports/v2/physical_transfer/job_62941819/family_weights.npz)",
        "conditions": {"physical_composite": PHYSICAL, "reported_separately": ["clean", "nominal_counted"]},
        "frames_per_condition": 525,
        "training": {"frames": 1575, "families": 21, "set": "clean slot-0 baseline views (V1 split train)",
                     "network": "readout.ImageHead, 56,516 parameters, unchanged", "updates": 1250, "batch": 64,
                     "epoch_read": "e050", "targets": "centre, offset and strength (stage03a, unchanged)",
                     "optimizer_losses_masks": "V1 FreshFit AdamW recipe and stage03a losses/masks, unchanged",
                     "head_seeds": seeds},
        "inputs": {"M": "linear frame: clean plane, or the keyed count draw key_rng('physical-transfer-evaluation', "
                        "20261209, condition, logical_id) at dose 3,776,776 (identical to the existing X)",
                   "X": "views.preprocess(M): three identical log-window channels with ImageNet mean/std",
                   "C": "v2.controls.hybrid_response(M, P), exponent 0.15, float64",
                   "T": ("T(r) = asinh(r / s) / a, one pair (s, a) shared by every arm, evaluation and swap: s = median "
                         "|r| and a = RMS of asinh(r / s) over every pixel of the 3,150 clean training maps "
                         "C(M_i, P_fixed) and C(M_i, P_angle), i = 1..1,575 (the 525 identical 2 mrad pairs count "
                         "twice); float64, cast once to float32; odd and finite, so no clipping; computed before any "
                         "evaluation frame is read; stop (B0) unless s and a are finite and > 0"),
                   "kernels": kernels},
        "arms": arms, "diagnostics": diagnostics, "input_audit": audit, "branches": branches, "contrasts": contrasts,
        "endpoints": {
            "primary": "irap_px2__frame_balanced__linear, e050, physical composite, mean of the paired h0/h1 "
                       "differences inside each draw",
            "advance": {"irap_gain_min": 0.010, "seed_points_positive": 2, "irap_lower_bound_gt": 0.0,
                        "ap_lower_bound_gt": -0.010, "weakest_quarter_recall_B50_lower_bound_gt": -0.03,
                        "strongest_tenth_recall_B50_lower_bound_gt": -0.03,
                        "matched_coverage_mae_B50_upper_bound_lt_px": 0.05,
                        "B50_point_row": "rate-matched and not exhausted"},
            "no_meaningful_gain": "IR-AP upper bound < +0.010",
            "inconclusive": "otherwise, including a positive primary with a failed safeguard",
            "practical_label": {"budgets": [25, 50, 100], "main": 50,
                                "PRACTICAL_GAIN": "intensity-weighted recall gain >= +0.03, both seed points > 0, lower "
                                                  "bound > 0, rate-matched, not exhausted",
                                "NO_PRACTICAL_GAIN": "upper bound < +0.03", "UNRESOLVED": "otherwise",
                                "mandatory_for_advance": False},
            "filtering_sufficient": "C2 meets every advance criterion and C3 has no positive paired lower bound",
            "angle_increment": "C3 IR-AP lower bound > 0 and both seed points > 0",
            "matched_increment": "C5 and C6 IR-AP lower bounds > 0 and both seed points > 0, plus a same-angle "
                                 "comparison that passed the positive control",
            "mechanism_credit": "weakest-quarter full-list (END) coverage and paired equal-count coverage lower "
                                "bounds > 0, and weakest-quarter recall at B50 lower bound > 0 (B100 and B650 reported)",
            "multiplicity": "one primary contrast fixed by the audit; secondary contrasts interpreted only after a "
                            "primary ADVANCE (gatekeeping), otherwise descriptive; percentile intervals over 2,000 "
                            "family draws conditional on two seeds",
        },
        "budgets": {"main": 50, "sensitivity": [25, 100], "diagnostic": [650], "end_of_list": True,
                    "rate_tolerance": "max(1, 0.002 B) FP/frame", "tie_groups": "whole exact-score groups",
                    "status": "50 FP/frame is a new choice, subject to Iman's review"},
        "equal_count": {"K": [100, 800, "paired_min_length"], "short_list": "truncate both arms of a pair to the "
                        "shorter list in that frame; report frames and candidates affected",
                        "order": "float32 score descending, ties by stored decoder rank (stable)"},
        "stopping_rules": [
            "any pin, parity or leakage failure: stop before fits (B0)",
            "the branch is chosen by the label-free audit and written to a receipt before any fit",
            "primary contrast fixed by the branch; never switched after outcomes",
            "IR-AP upper bound < +0.010: NO_MEANINGFUL_GAIN; retain IMG",
            "failed safeguard or wide interval: no promotion; retain IMG",
            "a secondary win cannot replace a failed primary",
        ],
        "fit_counts": {"B1_expected": 4, "B2": 4, "B4": 2, "B3_not_applicable": 6, "fallback_img_refit": 2},
        "recommendation_map": [
            ("primary NO_MEANINGFUL_GAIN or INCONCLUSIVE: retain IMG; report the mechanism; Fixed or Angle results "
            "cannot replace the failed primary"),
            "B1 primary ADVANCE and C3 angle increment: recommend IMG-Angle (angle-conditioned detector)",
            "B1 primary ADVANCE, no C3 increment, C2 meets every advance criterion: recommend the simpler IMG-Fixed",
            ("B1 primary ADVANCE, no C3 increment, C2 not advancing: recommend IMG-Angle; attribution to angle versus "
            "filtering unresolved"),
            ("B2 primary ADVANCE and C5, C6 increments: matched-probe input helps beyond angle and filtering, as an "
            "inference-time swap (not learned); otherwise read as B1"),
            "B4 primary ADVANCE: recommend IMG-Fixed",
            "every case: no exposure-specific claim unless B2/B3 with C5 and C6; simulation-only",
        ],
        "img_reuse_parity": {
            "R1": "training inputs: preprocess of the 1,575 clean training planes equals the IMG input path; training "
                  "order sha256, initial state and e050 batch-order digests equal heads/IMG*/fit.json",
            "R2": "25-update prefix replay of IMG h0 and h1: every per-update state_sha256 equals history.csv",
            "R3": "e050 inference replay of the saved IMG h0/h1 states on all 6 conditions: decoded candidates "
                  "bitwise equal to candidates/IMG*/e050/<condition>.parquet",
            "R4": "reused partition files re-hashed against the snapshot manifests; scorer version and metric "
                  "specification equal",
            "fallback": "any failure: refit IMG h0/h1 in the job (+2 fits, +12 partitions) and use the refits for "
                        "every contrast; never mix reused and refitted IMG",
        },
        "partitions": partitions,
    }


def check_matrix(matrix: Mapping[str, Any], checks: Checks) -> None:
    """Internal consistency of the matrix: arms, seeds, conditions and partition counts by branch."""
    parts = matrix["partitions"]
    b1 = [p for p in parts if "B1" in p["branches"]]
    b2_extra = [p for p in parts if p["branches"] == ["B2"]]
    new_b1 = [p for p in b1 if p["source"] == "new"]
    ok = (len(b1) == 38 and len(new_b1) == 24 and len(b2_extra) == 12
          and {p["condition"] for p in b1} == set(CONDITIONS)
          and abs(sum(matrix["conditions"]["physical_composite"].values()) - 1) < 1e-12
          and matrix["fit_counts"]["B1_expected"] == 2 * len([a for a in matrix["arms"] if a["training"] == "new"]))
    checks.add("M-01", "matrix: B1 has 36 arm-seed-condition partitions plus 2 D-cal (24 new); B2 adds at most 12 "
               "swap partitions; composite weights sum to 1; 4 new fits", ok, "38 / 24 / 12 / 4",
               {"b1": len(b1), "b1_new": len(new_b1), "b2_extra_max": len(b2_extra)})


# ---------------------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------------------


def write(path: Path, payload: Any) -> str:
    """Write JSON and return its SHA-256."""
    path.write_text(json.dumps(payload, indent=1, sort_keys=False, default=str) + "\n")
    return sha256_file(path)


def main(out: Path) -> None:
    """Run the inventory and write the three JSON records into ``out`` (never the sealed proposal folder)."""
    out = out.resolve()
    if out == SEALED or SEALED in out.parents:
        raise SystemExit(f"refusing to write into the sealed proposal folder {SEALED}")
    out.mkdir(parents=True, exist_ok=True)
    written = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    checks = Checks()
    git = git_identity(checks)
    files, code = governing(checks)
    facts = static_code_facts(checks)
    snaps = snapshots(checks)
    reuse = img_reuse(checks)
    data = data_inventory(checks)
    geometry = derived_geometry(checks)
    matrix = build_matrix(written, git["head"])
    check_matrix(matrix, checks)
    counts = {s: sum(r["status"] == s for r in checks.rows) for s in ("PASS", "FAIL", "INFO")}
    inventory = {"stage": "3D", "revision": "r1", "written": written, "script": Path(__file__).name,
                 "scope": "metadata only: paths, sizes, manifests, small JSON/CSV, selected parquet columns; V1 "
                          "manifest filtered to train/validation at read; no HDF5 array, checkpoint or prediction",
                 "summary": counts, "checks": checks.rows, "data": data, "geometry": geometry}
    sources = {
        "stage": "3D", "revision": "r1", "written": written, "git": git,
        "v3_status_before_this_session": "7df20597484be0d920808182c15a27d48843f3a74b48c7bbc9ee7ca4e0992443",
        "governing_files": files, "code_at_head": code, "static_code_facts": facts, "snapshots": snaps,
        "img_reuse": reuse,
        "data_manifests": {
            "v1_clean_manifest": {"path": str(V1_MANIFEST), "sha256": V1_MANIFEST_SHA256,
                                  "read": "filters split in (train, validation); test rows never loaded"},
            "development_challenge": {"path": str(V2_JOB / "development_challenge.parquet"),
                                      "sha256": sha256_file(V2_JOB / "development_challenge.parquet"),
                                      "identity": "physical_inputs.json development_views"},
            "family_weights": {"path": str(V2_JOB / "family_weights.npz"),
                               "sha256": sha256_file(V2_JOB / "family_weights.npz")},
            "frames_1A": {c: f"reports/v3/stage_01/verified_job63282574/evidence/original/{c}/frames.parquet"
                          for c in CONDITIONS},
            "references_1A": {c: f"reports/v3/stage_01/verified_job63282574/evidence/references/{c}.parquet"
                              for c in CONDITIONS},
        },
        "checked_now": [
            "git identity; governing prompt, config and condition-file digests; code digests",
            "snapshot SHA256SUMS digests (1A, 3A, 3C, replay r3, freeze r3)",
            ("IMG h0/h1 e050 states, candidates and 6-condition partitions listed and present; fit identities; 3C "
            "IMG_h0 refit equals 3A bitwise (recorded digests)"),
            ("V1 manifest digest; training, library and development metadata: counts, effective angles, aberrations, "
            "probe sums, sampling, centre, energy, probe key, generator provenance"),
            "development challenge identity fingerprint; 1A frame identity for 6 conditions",
            "HDF5 stacks present with recorded sizes",
            ("source-text facts: exponent, kernel normalization and centring, soft aperture, entrance-plane probe, "
            "max normalization, effective-angle decode mask"),
            "derived disk radii against the A7 direct-beam radius",
        ],
        "deferred_to_approved_run": [
            "re-hash of every consumed HDF5 stack and partition file",
            ("probe arrays: bitwise uniqueness per training angle, library = training probes, positive control on "
            "aberration-free development views, relative L2 / correlation / radial profile of aberrated views"),
            "responses and final channel-3 tensors on the same M: Fixed vs Angle, Angle vs Matched, same-angle swaps",
            "translated-disk, FFT-origin and wraparound fixtures; finiteness, determinism; asinh scale constants s and a",
            "count realization parity: preprocess(M) equals the existing X bitwise for every counted frame",
            "IMG reuse parity: 25-update prefix replay and e050 inference replay against the snapshots",
            "fits, predictions, scoring, operating points, coverage, uncertainty, independent checker",
            "end-to-end latency with correlation",
        ],
        "missing_inputs": [
            "an experimental vacuum probe or experimental 4D-STEM data: none in the project (simulation-only test)",
            "IMG training-image tensor digest: not recorded by 3A (parity is proved by the prefix replay instead)",
            ("an instrument calibration of the effective semiangle: the simulation records it per view; a deployable "
             "claim needs a measured calibration (e.g. vacuum-disk radius) obtained before the specimen scan"),
        ],
        "not_used": ["fresh validation and fresh test families", "retired V1 test rows", ("dataPots, A7 references or "
                     "any label as a model input"), "DINO encoders or tokens"],
    }
    hashes = {"inventory.json": write(out / "inventory.json", inventory),
              "sources.json": write(out / "sources.json", sources),
              "matrix.json": write(out / "matrix.json", matrix)}
    print(json.dumps({"summary": counts, "written": hashes,
                      "failed": [r["id"] for r in checks.rows if r["status"] == "FAIL"]}, indent=1))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: v3_build_proposal_3d_r1.py OUTPUT_FOLDER")
    main(Path(sys.argv[1]))
