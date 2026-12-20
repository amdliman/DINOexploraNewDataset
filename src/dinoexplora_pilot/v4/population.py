"""V4 population: the open 21 training and 7 development families, same-field views, challenges, labels and panels.

Only explicitly open V1 rows are read: ``train`` (1,575 frames, 21 families) and ``validation`` (525 frames, 7
families). The retired test, expanded pool, fresh validation and fresh test stay sealed (registry metadata only).

- **SSL views (training only).** Per logical frame: the nominal field-0 baseline and the archive ``quartet.audit``
  field-0 stacks for ``defocus_p_B``, ``defocus_m_C``, ``astig_D`` and ``alpha105_E`` (one thermal displacement
  field per group). :func:`verify_same_field` checks atomic-field and potential identity, geometry and the intended
  optical change of every role.
- **Development challenge.** Clean and counted nominal frames, plus the same four optical roles on field 0 from the
  verified generator (:func:`generate_challenge`, GPU, cached and resumable), checked against the nominal identity.
  A regenerated stack shares the nominal atomic field (``field_sha256``) and geometry; its recomputed ``dataPots``
  agrees with the stored nominal potential to float32 rounding but not bitwise, so the challenge identity uses the
  field digest and :func:`potential_agreement` instead of ``targets_sha256``.
- **Labels.** Verified A7 records: V1's cache for nominal frames. The challenge roles are labelled on the nominal
  frame's stored potential (:func:`challenge_labels`): defocus and astigmatism keep the nominal record (A7 depends
  only on potential, depth, effective angle and energy); alpha x 1.05 is labelled at its own effective angle in a V4
  cache.

.. code-block:: python

    pop = open_population(cfg, v1, roots, run_dir, generate=True)
    pop.train.frame_id.iloc[0], pop.views.groupby("role").size()
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd

from dinoexplora_pilot.v4.common import Roots, log, read_json, require, sha256_file, write_csv

ROLES = ("baseline", "defocus_p_B", "defocus_m_C", "astig_D", "alpha105_E")
OPTICS = ROLES[1:]
SLOT_OF_ROLE = {"baseline": 0, "defocus_p_B": 1, "defocus_m_C": 1, "astig_D": 2, "alpha105_E": 3}
IDENTITY_KEYS = ["field_sha256", "targets_sha256", "pool_id", "family_id", "uuid", "depth_index", "depth_A",
                 "q_step_inv_A", "q0_row", "q0_col", "orientation", "probe_position_A", "nominal_alpha_mrad"]
# Regenerated challenge stacks: same atomic field and geometry; the potential is compared numerically instead.
CHALLENGE_KEYS = [k for k in IDENTITY_KEYS if k != "targets_sha256"]
POTENTIAL_RTOL = 1e-6           # max |dataPots difference| / max |dataPots| (observed 3e-9: float32 rounding)
VIEW_COLUMNS = ["logical_id", "family_id", "uuid", "role", "view_id", "candidate_id", "field_sha256", "targets_sha256",
                "nominal_alpha_mrad", "semiangle_effective_mrad", "aberrations_json", "depth_A", "depth_index",
                "path", "meas_key", "probe_key", "target_key", "file_sha256", "probe_sum", "energy_kev", "pool_id",
                "q_step_inv_A", "q0_row", "q0_col", "orientation", "probe_position_A", "split", "mat_id",
                "pretty_formula", "space_group_system", "xyz_sha256", "sigma_A"]


@dataclass(frozen=True)
class Reference:
    """Accepted A7 centers of one frame and condition: ``peaks`` (row, col, I_G), ignore mask and effective angle.

    .. code-block:: python

        ref = pop.labels[("clean", frame_id)]
        ref.peaks[["row", "col"]].to_numpy()
    """

    peaks: pd.DataFrame
    ignore: np.ndarray
    alpha_eff: float
    digest: str = ""


@dataclass
class Population:
    """Every table and accessor the workflow needs; real and synthetic populations share this interface.

    Attributes
    ----------
    train, dev : pd.DataFrame
        Logical frames sorted by ``frame_id`` with ``family_id``, ``system``, ``nominal_alpha_mrad``,
        ``alpha_eff_mrad``, ``depth_A`` and the clean view's file keys.
    views : pd.DataFrame
        SSL view rows of the training frames, one per (logical frame, role).
    challenge : dict[str, pd.DataFrame]
        Development view rows per evaluation condition, aligned to ``dev``.
    labels : dict[tuple[str, str], Reference]
        ``(condition, frame_id)`` to verified references (training frames use condition ``"train"``).
    panels : dict[str, list[str]]
        Fixed family panels (``7_P0`` ... from ``v3.encoder_a.panels``).
    source : Any
        Plane reader with ``plane(view)`` and ``physics(view)``.

    .. code-block:: python

        clean, probe_sum = pop.source.plane(pop.train.iloc[0])
    """

    train: pd.DataFrame
    dev: pd.DataFrame
    views: pd.DataFrame
    challenge: dict[str, pd.DataFrame]
    labels: dict[tuple[str, str], Reference]
    panels: dict[str, list[str]]
    source: Any
    checks: list[dict[str, Any]] = field(default_factory=list)
    identity: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------------------------------------------------
# Plane sources
# ---------------------------------------------------------------------------------------------------------------------


class StackSource:
    """Verified clean planes (:class:`~dinoexplora_pilot.views.StackCache`) and whole physics stacks per file.

    .. code-block:: python

        source = StackSource(2.5e9)
        clean, probe_sum = source.plane(view)
        meas, pots, probe = source.physics(view)
    """

    def __init__(self, cache_bytes: float) -> None:
        from dinoexplora_pilot.views import StackCache

        self.cache = StackCache(int(cache_bytes))
        self._physics: tuple[str, dict[str, np.ndarray]] | None = None

    def plane(self, view: Mapping[str, Any]) -> tuple[np.ndarray, float]:
        """The clean linear plane and the view's own probe sum.

        .. code-block:: python

            clean, probe_sum = source.plane(view)
        """
        return self.cache.plane(view)

    def physics(self, view: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``dataMeas``, ``dataPots`` and ``dataProbe`` of the view's depth (float64), from a verified file.

        .. code-block:: python

            meas, pots, probe = source.physics(view)
        """
        path = str(view["path"])
        if self._physics is None or self._physics[0] != path:
            require(sha256_file(path) == view["file_sha256"], f"{path}: bytes differ from the manifest")
            with h5py.File(path, "r") as f:
                data = {"meas": f[view["meas_key"]][()], "pots": f[view["target_key"]][()],
                        "probe": f[view["probe_key"]][()], "t": np.asarray(f["thicknesses"][()]).astype(int)}
            self._physics = (path, data)
        data = self._physics[1]
        k = int(view["depth_index"])
        require(int(data["t"][k]) == int(view["depth_A"]), f"{path}: depth index {k} is not {view['depth_A']} A")
        return (data["meas"][..., k].astype(np.float64), data["pots"][..., k].astype(np.float64),
                data["probe"].astype(np.float64))


# ---------------------------------------------------------------------------------------------------------------------
# Verification helpers
# ---------------------------------------------------------------------------------------------------------------------


@lru_cache(maxsize=8)
def _condition(conditions_dir: str, name: str) -> dict[str, Any]:
    return json.loads((Path(conditions_dir) / f"{name}.json").read_text())


def intended_optics(row: Mapping[str, Any], nominal_alpha_eff: float, conditions_dir: str) -> str:
    """'' if a view's effective angle and aberrations are exactly its role's intended change, else the problem.

    .. code-block:: python

        intended_optics(view, 2.0, "configs/conditions")
    """
    role, alpha = str(row["role"]), str(int(row["nominal_alpha_mrad"]))
    spec = _condition(conditions_dir, role)
    ab = json.loads(row["aberrations_json"]) if isinstance(row["aberrations_json"], str) else {}
    expected_alpha = nominal_alpha_eff * (1.05 if role == "alpha105_E" else 1.0)
    if abs(float(row["semiangle_effective_mrad"]) - expected_alpha) > 1e-9:
        return f"{role}: effective angle {row['semiangle_effective_mrad']} != {expected_alpha}"
    want = dict(spec.get("aberrations", {}).get(alpha, {}))
    got = {k: v for k, v in ab.items() if not k.startswith("phi")}
    if got != want:
        return f"{role}: aberrations {got} != {want}"
    return ""


def verify_same_field(views: pd.DataFrame, conditions_dir: str, keys: Sequence[str] = tuple(IDENTITY_KEYS)
                      ) -> pd.DataFrame:
    """Per logical frame: identical field, potential and geometry across roles, and the intended optical changes.

    Raises
    ------
    V4Error
        If any role is missing or duplicated, or any check fails (fail closed: correlated fields are never
        substituted silently).

    .. code-block:: python

        checks = verify_same_field(pop.views, "configs/conditions")
    """
    counts = views.groupby(["logical_id", "role"]).size()
    require(counts.eq(1).all(), "a same-field role is duplicated")
    require(views.groupby("logical_id").role.nunique().eq(len(ROLES)).all(), "a same-field role is missing")
    base = views[views.role == "baseline"].set_index("logical_id").sort_index()
    rows = []
    for role in OPTICS:
        other = views[views.role == role].set_index("logical_id").sort_index()
        require(other.index.equals(base.index), f"{role}: logical frames differ from the nominal views")
        same = (base[list(keys)].astype(str) == other[list(keys)].astype(str)).all(axis=1)
        problems = [intended_optics(r, float(base.loc[i, "semiangle_effective_mrad"]), conditions_dir)
                    for i, r in other.iterrows()]
        bad = (~same) | pd.Series([bool(p) for p in problems], index=other.index)
        require(not bad.any(), f"{role}: same-field identity failed for {list(other.index[bad])[:3]} "
                               f"{[p for p in problems if p][:2]}")
        rows.append({"role": role, "frames": len(other), "same_field": True,
                     "same_potential": "digest" if "targets_sha256" in keys else "numerical (potential_agreement)",
                     "same_geometry": True, "intended_optics": True,
                     "distinct_files": bool((other.file_sha256 != base.file_sha256).all())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# Real population
# ---------------------------------------------------------------------------------------------------------------------


def _probe_frames(v1: Mapping[str, Any]) -> pd.DataFrame:
    path = Path(v1["labels"]["probe"]["dir"]) / "frames.parquet"
    require(sha256_file(path) == v1["detector"]["probe_frames_sha256"], "changed V1 probe frame table")
    return pd.read_parquet(path)


def _clean_manifest(v1: Mapping[str, Any]) -> pd.DataFrame:
    path = Path(v1["paths"]["pilot"]) / v1["generation"]["pilot"]["root_name"] / "manifest.parquet"
    require(sha256_file(path) == v1["views"]["clean_manifest_sha256"], "changed V1 clean manifest")
    return pd.read_parquet(path, filters=[("split", "in", ["train", "validation"])])


def frames_and_views(cfg: Mapping[str, Any], v1: Mapping[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame,
                                                                               pd.DataFrame, dict[str, str]]:
    """Open training/development frames, the training same-field SSL views and the family systems.

    .. code-block:: python

        train, dev, views, systems = frames_and_views(cfg, v1)
    """
    from dinoexplora_pilot.generate import archive_stacks
    from dinoexplora_pilot.v2.physical_transfer_data import stack_rows
    from dinoexplora_pilot.v2.stage05_plan import read

    exp = cfg["population"]["expected"]
    probe = _probe_frames(v1)
    manifest = _clean_manifest(v1)
    require(set(probe.split) == {"train", "validation"}, "the probe table holds a non-open split")
    nominal = manifest[manifest.role == "baseline"].set_index("logical_id")
    out = {}
    for name, split in (("train", cfg["population"]["train_split"]), ("dev", cfg["population"]["dev_split"])):
        f = probe[probe.split == split].sort_values("frame_id").reset_index(drop=True)
        man = nominal.loc[f.frame_id]
        require((man.path.values == f.path.values).all() and (man.file_sha256.values == f.file_sha256.values).all(),
                f"{name}: probe frames and clean manifest disagree")
        f["system"] = man.space_group_system.values
        f["field_sha256"] = man.field_sha256.values
        f["pool_id"] = man.pool_id.values
        f["semiangle_effective_mrad"] = f.alpha_eff_mrad
        f["role"] = "baseline"
        f["logical_id"] = f.frame_id
        out[name] = f
    train, dev = out["train"], out["dev"]
    require(len(train) == exp["train_frames"] and train.family_id.nunique() == exp["train_families"],
            "training cohort differs")
    require(len(dev) == exp["dev_frames"] and dev.family_id.nunique() == exp["dev_families"],
            "development cohort differs")
    require(set(train.family_id).isdisjoint(dev.family_id), "LEAKAGE: training and development families overlap")
    require(set(train.uuid).isdisjoint(dev.uuid), "LEAKAGE: a specimen is in both roles")
    require(train.groupby("family_id").size().eq(75).all() and dev.groupby("family_id").size().eq(75).all(),
            "every family must hold 3 angles x 25 depths")
    systems = train.drop_duplicates("family_id").set_index("family_id").system.to_dict()
    # Same-field training roles: nominal field-0 rows plus the archive audit stacks on the same field.
    base_rows = manifest[(manifest.split == "train") & (manifest.role == "baseline")].copy()
    src = v1["sources"]["archive_manifest"]
    stacks = archive_stacks(read(src), Path(src).parent, sorted(train.uuid.unique()), v1["cohort"]["alphas_mrad"],
                            [("audit", int(cfg["population"]["field"]), role) for role in OPTICS],
                            v1["quartet"]["rho"], v1["quartet"]["draw_id"])
    meta = base_rows.drop_duplicates("uuid").set_index("uuid")
    aux = pd.DataFrame([r for st in stacks for r in stack_rows(st, meta.loc[st["uuid"]])])
    views = pd.concat([base_rows, aux], ignore_index=True)
    views = views[views.logical_id.isin(set(train.frame_id))]
    require(views.pairing.eq("ok").all(), "an archive stack failed its pairing check")
    views = views[VIEW_COLUMNS].sort_values(["logical_id", "role"]).reset_index(drop=True)
    return train, dev, views, systems


def generate_challenge(cfg: Mapping[str, Any], v1: Mapping[str, Any], dev: pd.DataFrame, roots: Roots,
                       allow: bool) -> pd.DataFrame:
    """Field-0 development stacks for the four optical roles from the verified V1 generator (GPU; cached).

    A completed generation writes ``rows.parquet`` and ``complete.json``; later calls verify every file digest and
    read the rows. Without a completed cache the call needs a GPU (it never starts a CPU simulation).

    Raises
    ------
    V4Error
        If the cache is incomplete and no GPU generation is allowed here (a consolidated blocker).

    .. code-block:: python

        generated = generate_challenge(cfg, v1, pop.dev, roots, allow=True)
    """
    import torch

    folder = roots.guard(roots.data / "challenge_field0")
    marker, table = folder / "complete.json", folder / "rows.parquet"
    if marker.exists():
        rows = pd.read_parquet(table)
        record = read_json(marker)
        require(record["rows_sha256"] == sha256_file(table) and set(rows.logical_id) >= set(dev.frame_id),
                "challenge cache changed")
        for path, digest in rows.drop_duplicates("path")[["path", "file_sha256"]].itertuples(index=False):
            require(sha256_file(path) == digest, f"challenge stack changed: {path}")
        return rows
    require(allow and torch.cuda.is_available(), "BLOCKER: the same-field development challenge is not cached; "
                                                 "it is generated on the GPU node by the production workflow")
    from dinoexplora_pilot.generate import GenerationPlan, generate_group, load_catalog, load_specimen
    from dinoexplora_pilot.physics import Geometry, select_gpu
    from dinoexplora_pilot.pilot_data import condition_specs
    from dinoexplora_pilot.v2.physical_transfer_data import stack_rows
    from dinoexplora_pilot.v2.stage05_plan import read

    geo, src = Geometry(), v1["sources"]
    specs, _ = condition_specs(v1, read(src["archive_manifest"]))
    plan = GenerationPlan(folder, specs, geo, v1["generation"]["master_seed"], "gpu", select_gpu())
    catalog, xyz = load_catalog(src["catalog"]), pd.read_csv(src["xyz_manifest"])
    manifest = _clean_manifest(v1)
    nominal = manifest[(manifest.split == "validation") & (manifest.role == "baseline")]
    rows = []
    for uuid, part in nominal[nominal.logical_id.isin(set(dev.frame_id))].groupby("uuid", sort=True):
        specimen = load_specimen(catalog, xyz, Path(v1["paths"]["xyz"]), uuid, geo)
        require(part.xyz_sha256.eq(specimen.xyz_sha256).all(), f"changed structure {uuid}")
        stacks = generate_group(plan, specimen, v1["quartet"]["draw_id"], v1["quartet"]["rho"],
                                sorted(part.nominal_alpha_mrad.unique().tolist()),
                                {int(cfg["population"]["field"]): list(OPTICS)}, log=log)
        for st in stacks:
            rows.extend(stack_rows(st | {"slot": "challenge"}, part.iloc[0]))
    generated = pd.DataFrame(rows)
    require(generated.pairing.eq("ok").all(), "a generated challenge stack failed its pairing check")
    from dinoexplora_pilot.v4.common import write_json, write_parquet

    write_parquet(table, generated, roots)
    write_json(marker, {"rows_sha256": sha256_file(table), "stacks": int(generated.path.nunique()),
                        "field": int(cfg["population"]["field"]), "roles": list(OPTICS)}, roots)
    return generated


def challenge_views(cfg: Mapping[str, Any], v1: Mapping[str, Any], dev: pd.DataFrame, generated: pd.DataFrame
                    ) -> dict[str, pd.DataFrame]:
    """Development rows per condition, aligned to ``dev``, after the same-field identity checks.

    .. code-block:: python

        views = challenge_views(cfg, v1, pop.dev, generated)
    """
    manifest = _clean_manifest(v1)
    nominal = manifest[(manifest.split == "validation") & (manifest.role == "baseline")].set_index("logical_id")
    nominal = nominal.loc[dev.frame_id].reset_index()
    out = {"clean": nominal, "nominal_counted": nominal}
    group = pd.concat([nominal.assign(role="baseline"), generated[generated.logical_id.isin(set(dev.frame_id))]],
                      ignore_index=True)
    verify_same_field(group[VIEW_COLUMNS], v1["generation"]["conditions_dir"], CHALLENGE_KEYS)
    for role in OPTICS:
        out[role] = generated[generated.role == role].set_index("logical_id").loc[dev.frame_id].reset_index()
    for name, rows in out.items():
        require(rows.logical_id.tolist() == dev.frame_id.tolist(), f"{name}: rows are not aligned to dev")
    return out


def potential_agreement(views: Mapping[str, pd.DataFrame], rtol: float = POTENTIAL_RTOL) -> pd.DataFrame:
    """Per challenge stack: its recomputed ``dataPots`` against the nominal stack's stored potential.

    Raises
    ------
    V4Error
        If any stack differs by more than ``rtol`` x max |potential| (a different potential, not rounding).

    .. code-block:: python

        table = potential_agreement(challenge)
    """
    nominal = views["clean"].set_index("logical_id")
    rows = []
    for role in OPTICS:
        for path, part in views[role].groupby("path", sort=True):
            nom_path = nominal.loc[part.logical_id, "path"].unique()
            require(len(nom_path) == 1, f"{role} {path}: frames from several nominal stacks")
            with h5py.File(nom_path[0], "r") as a, h5py.File(path, "r") as b:
                pa, pb = a["dataPots"][()].astype(np.float64), b["dataPots"][()].astype(np.float64)
            require(pa.shape == pb.shape, f"{role} {path}: potential shape {pb.shape} != {pa.shape}")
            rel = float(np.abs(pa - pb).max() / max(np.abs(pa).max(), 1e-30))
            rows.append({"role": role, "stack": str(path), "nominal_stack": str(nom_path[0]), "frames": len(part),
                         "max_rel_difference": rel, "digest_equal": bool(
                             part.targets_sha256.iloc[0] == nominal.loc[part.logical_id.iloc[0], "targets_sha256"]),
                         "passed": rel <= rtol})
    table = pd.DataFrame(rows)
    require(table.passed.all(), f"regenerated potentials differ from the nominal ones: "
                                f"{table[~table.passed].head(3).to_dict('records')}")
    return table


def _reference(record: Any) -> Reference:
    return Reference(record.peaks[["row", "col", "z", "I_G"]].reset_index(drop=True), record.ignore_mask,
                     float(record.key.alpha_eff_mrad), record.digest())


def nominal_labels(v1: Mapping[str, Any], frames: pd.DataFrame, condition: str) -> dict[tuple[str, str], Reference]:
    """Verified V1 A7 records of nominal frames (digests must equal the probe table).

    .. code-block:: python

        labels = nominal_labels(v1, pop.train, "train")
    """
    from dinoexplora_pilot.labels import LabelCache, cache_path
    from dinoexplora_pilot.stage06 import label_key

    out = {}
    with LabelCache.open(cache_path(v1["labels"]["a7_cache_dir"]), read_only=True) as store:
        for row in frames.to_dict("records"):
            record = store.get(label_key(row))
            require(record is not None and record.digest() == row["label_sha256"]
                    and record.plane_sha256 == row["plane_sha256"], f"changed nominal A7 label {row['frame_id']}")
            out[(condition, row["frame_id"])] = _reference(record)
    return out


def challenge_labels(roots: Roots, views: Mapping[str, pd.DataFrame], nominal: Mapping[tuple[str, str], Reference],
                     workers: int) -> dict[tuple[str, str], Reference]:
    """A7 references of the optical challenge roles, all on the nominal frame's stored potential.

    Defocus and astigmatism keep the nominal record (same potential, depth, effective angle and energy, hence the
    same A7 key); alpha x 1.05 is computed once at its own effective angle into the V4 label cache (CPU workers).

    .. code-block:: python

        labels = challenge_labels(roots, challenge, nominal_labels(v1, pop.dev, "clean"), 16)
    """
    from dinoexplora_pilot.labels import LabelCache, cache_path, view_key
    from dinoexplora_pilot.v2.stage03_bulk import fill_labels

    base = views["clean"]
    out = {}
    for role in OPTICS:
        alpha = views[role].semiangle_effective_mrad.to_numpy(np.float64)
        same = np.isclose(alpha, base.semiangle_effective_mrad.to_numpy(np.float64), rtol=0, atol=1e-12)
        if role != "alpha105_E":
            require(same.all(), f"{role}: effective angle differs from the nominal frame")
            out |= {(role, lid): nominal[("clean", lid)] for lid in base.logical_id}
    alpha = views["alpha105_E"].semiangle_effective_mrad.to_numpy(np.float64)
    path = cache_path(roots.guard(roots.data / "labels"))
    fill_labels(base.assign(alpha_eff=alpha), path, workers)
    with LabelCache.open(path, read_only=True) as store:
        for view, a in zip(base.to_dict("records"), alpha, strict=True):
            record = store.get(view_key(view, float(a)))
            require(record is not None, f"missing alpha105 label for {view['view_id']}")
            out[("alpha105_E", view["logical_id"])] = _reference(record)
    return out


def check_challenge_labels(labels: Mapping[tuple[str, str], Reference], dev: pd.DataFrame) -> pd.DataFrame:
    """Same-field label identity: equal effective angle means identical centers; alpha105 keeps a subset.

    .. code-block:: python

        check_challenge_labels(pop.labels, pop.dev)
    """
    rows = []
    for role in OPTICS:
        same = subset = 0
        for fid in dev.frame_id:
            nom, other = labels[("clean", fid)], labels[(role, fid)]
            a = nom.peaks[["row", "col"]].to_numpy()
            b = other.peaks[["row", "col"]].to_numpy()
            if role != "alpha105_E":
                require(np.array_equal(a, b) and np.array_equal(nom.ignore, other.ignore),
                        f"{role} {fid}: same-field A7 centers differ from the nominal frame")
                same += 1
            else:
                keys = {tuple(r) for r in a.round(9)}
                require(all(tuple(r) in keys for r in b.round(9)), f"alpha105 {fid}: center not in the nominal set")
                subset += 1
        rows.append({"role": role, "frames": len(dev), "identical_to_nominal": same, "subset_of_nominal": subset})
    return pd.DataFrame(rows)


def open_population(cfg: Mapping[str, Any], v1: Mapping[str, Any], roots: Roots, run_dir: Path, generate: bool
                    ) -> Population:
    """The real population (module docstring), with every identity check; writes the check tables.

    .. code-block:: python

        pop = open_population(cfg, v1, roots, run_dir, generate=True)
    """
    from dinoexplora_pilot.v3.encoder_a import panels as v3_panels

    train, dev, views, systems = frames_and_views(cfg, v1)
    checks = verify_same_field(views, v1["generation"]["conditions_dir"])
    write_csv(run_dir / "checks" / "same_field_training.csv", checks, roots)
    generated = generate_challenge(cfg, v1, dev, roots, generate)
    challenge = challenge_views(cfg, v1, dev, generated)
    write_csv(run_dir / "checks" / "challenge_potential_agreement.csv", potential_agreement(challenge), roots)
    labels = nominal_labels(v1, train, "train") | nominal_labels(v1, dev, "clean")
    labels |= {("nominal_counted", k[1]): v for k, v in labels.items() if k[0] == "clean"}
    labels |= challenge_labels(roots, challenge, labels, int(cfg["evaluation"]["workers"]))
    write_csv(run_dir / "checks" / "same_field_challenge_labels.csv", check_challenge_labels(labels, dev), roots)
    panels = {k: v for k, v in v3_panels(systems).items() if k in cfg["head"]["panels"]}
    frozen = Path(cfg["paths"]["project"]) / "reports/v3/encoder_a/freeze_r1/protocol.json"
    if frozen.exists():
        lock = read_json(frozen)["subsets"]
        require(all(lock[k] == v for k, v in panels.items()), "panels differ from the registered V3 realization")
    return Population(train, dev, views, challenge, labels, panels, StackSource(cfg["ssl"]["cache_bytes"]))


# ---------------------------------------------------------------------------------------------------------------------
# Registry reconciliation of the friend's archive crystals (metadata only)
# ---------------------------------------------------------------------------------------------------------------------


def reconcile_archive(cfg: Mapping[str, Any], train: pd.DataFrame, dev: pd.DataFrame) -> pd.DataFrame:
    """Map each archive crystal of the friend's appendix to a registry family (direct, orientation relative or alias).

    The crystals count as previously inspected; they are never ingested as a split.

    .. code-block:: python

        table = reconcile_archive(cfg, pop.train, pop.dev)
    """
    reg = cfg["population"]["v2_registry"]
    entities = pd.read_csv(reg["entities"], dtype=str)
    roles = pd.read_csv(reg["roles"], dtype=str).set_index("family_id").role.to_dict()
    by_entity = entities.set_index("entity")
    rows = []
    for uuid in cfg["population"]["friend_archive_uuids"]:
        how, fam = "unknown", ""
        if uuid in by_entity.index:
            how, fam = "entity", str(by_entity.loc[uuid, "family_id"])
        else:
            parent = entities[entities.parent_uuid == uuid]
            alias = entities[entities.aliases.fillna("").str.contains(uuid, regex=False)]
            if len(parent):
                how, fam = "orientation_parent", str(parent.family_id.iloc[0])
            elif len(alias):
                how, fam = "alias", str(alias.family_id.iloc[0])
        role = roles.get(fam, "") if fam else ""
        rows.append({"uuid": uuid, "match": how, "family_id": fam, "registry_role": role,
                     "in_v4_train": fam in set(train.family_id), "in_v4_dev": fam in set(dev.family_id),
                     "sealed_role": role in set(cfg["population"]["sealed_roles"])})
    return pd.DataFrame(rows)
