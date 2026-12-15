"""Stage 1 plan: leakage families, frozen split, display panels, archive quartet index and cost tables.

The plan reads source metadata only (catalog, structure manifest, archive manifest and timings, corrected XYZ files of
the selected specimens) and writes ``reports/stage_01/`` plus ``reports/stage_01.json``. Run it from the project root:

.. code-block:: bash

    python -m dinoexplora_pilot plan --config configs/pilot.yaml
"""

import hashlib
import json
import math
import platform
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from functools import reduce
from itertools import combinations
from pathlib import Path, PurePosixPath
from typing import Any

import numpy as np
import pandas as pd

from dinoexplora_pilot.audit import sha256_file
from dinoexplora_pilot.config import DEFAULT_CONFIG, PROJECT_ROOT, load_config
from dinoexplora_pilot.reporting import CheckRow, replace_atomically, write_stage_report

PLAN_VERSION = "stage1-plan-v1"
TITLE = "Frozen material groups, eligible views and budget"
SPLITS = ("train", "validation", "test")
REPORTS = PROJECT_ROOT / "reports"
GB = 1e9
# Values the prompt states for the full declared cohort and the default arms, seeds and cycles (S1-02).
PROMPT_REFERENCE = {
    "frames": {"train": 1575, "validation": 525, "test": 1050},
    "new_potentials": 21,
    "new_stacks": 63,
    "ssl_updates_per_epoch": 50,
    "ssl_milestone_updates": [250, 500],
    "head_updates_per_fit": 125,
    "head_fits": 9,
    "head_updates_total": 1125,
    "frame_evaluations": 9975,
}
DEPARTURES = (
    ("Known development/QA specimens = 17_DINOexplora/18_GenerateData pilot cohort (21), gate-4 throughput run (40) and "
     "the two legacy A7 fixture specimens (P46204, P37236); their families are excluded from the locked test only"),
    ("Held-out candidates must have the same crystal system in the catalog and in the corrected-XYZ symmetry check; "
     "the 9 specimens that disagree have an ambiguous stratum and are ineligible as representatives"),
    "Generation GPU time uses the archive's A100-PCIE-40GB timings; project jobs run on A100-SXM4-80GB",
    ("Head-fit, scoring and export sizes use labelled assumptions (configs/pilot.yaml budget.assumptions) until the "
     "Stage 6 training-frame export replaces them"),
    "Smoke scope (2 specimens, 2 mrad, 4 fields, 5 stacks each) is an upper-bound assumption until Stage 2",
    "Stage 1 checks archive file existence and size only; Stage 2 verifies the SHA-256 of every referenced file",
)


def keyed_rank(seed: int, purpose: str, key: str) -> str:
    """Order-independent pseudo-random rank of ``key``: SHA-256 hex of ``[PLAN_VERSION, seed, purpose, key]``.

    Sorting by this rank selects the same items whatever the order of, or other members in, the candidate list.

    .. code-block:: python

        ranked = sorted(family_ids, key=lambda f: keyed_rank(0, "split", f))
    """
    return hashlib.sha256(json.dumps([PLAN_VERSION, seed, purpose, key]).encode()).hexdigest()


def reduced_composition(atomic_numbers: Iterable[int]) -> str:
    """Cell composition divided by the greatest common divisor of its counts, as ``"Z:n;Z:n"`` sorted by Z.

    .. code-block:: python

        reduced_composition([12, 27, 27, 8, 8, 8, 8])  # MgCo2O4 -> '8:4;12:1;27:2'
    """
    counts = Counter(int(z) for z in atomic_numbers)
    divisor = reduce(math.gcd, counts.values())
    return ";".join(f"{z}:{n // divisor}" for z, n in sorted(counts.items()))


def file_identity(path: Path | str) -> dict[str, Any]:
    """Path, size and SHA-256 of one input file.

    .. code-block:: python

        file_identity("configs/pilot.yaml")["sha256"]
    """
    path = Path(path)
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256_file(path)}


def _plain(value: Any) -> Any:
    """Lists, tuples and arrays as plain lists, so catalog cells compare equal to YAML values."""
    return list(value) if isinstance(value, (list, tuple, np.ndarray)) else value


def load_specimens(catalog: pd.DataFrame, xyz_manifest: pd.DataFrame, alphas: Sequence[int],
                   recipe: Mapping[str, Any]) -> pd.DataFrame:
    """One row per catalog uuid with leakage keys, nominal sim IDs, structure metadata and held-out eligibility.

    Parameters
    ----------
    catalog : pd.DataFrame
        ``master_simulation.pkl``: one row per specimen and nominal semiangle.
    xyz_manifest : pd.DataFrame
        ``structures_corrected_v1/manifest.csv``: one row per corrected equilibrium structure.
    alphas : Sequence[int]
        Nominal semiangles (mrad) every specimen must have exactly once.
    recipe : Mapping[str, Any]
        Catalog columns and the value every row of an eligible specimen must carry.

    Returns
    -------
    pd.DataFrame
        Columns ``uuid, mat_id, pretty_formula, space_group_system, space_group_number, composition,
        sim_id_a<alpha>..., xyz_mat_id, xyz, atoms, xyz_system, xyz_sg_number, xyz_sha256, eligible,
        ineligible_reason``.

    .. code-block:: python

        specimens = load_specimens(pd.read_pickle(catalog), pd.read_csv(manifest), [1, 2, 4], cfg["cohort"]["recipe"])
    """
    rows = catalog.assign(uuid=catalog["uuid"].astype(str))
    # The nominal sim ID is the stem of the legacy output "/data/<uuid>/<sim_id>_prismatic.h5".
    outputs = rows["filenameOutput"].map(PurePosixPath)
    rows["sim_id"] = [p.name.removesuffix("_prismatic.h5") for p in outputs]
    row_ok = pd.Series([p.parent.name == u for p, u in zip(outputs, rows["uuid"])], index=rows.index)
    for column, expected in recipe.items():
        row_ok &= rows[column].map(lambda value, expected=expected: _plain(value) == expected)
    rows["row_ok"] = row_ok

    groups = rows.groupby("uuid", sort=True)
    spec = groups.agg(mat_id=("mat_id", "first"), pretty_formula=("pretty_formula", "first"),
                      space_group_system=("space_group_system", "first"),
                      space_group_number=("space_group_number", "first"),
                      atomic_numbers=("atomic_numbers", "first"), recipe_ok=("row_ok", "all"))
    key_columns = ["mat_id", "pretty_formula", "space_group_system", "space_group_number"]
    spec["catalog_consistent"] = (groups[key_columns].nunique() == 1).all(axis=1)
    # Every nominal semiangle appears exactly once per specimen.
    per_alpha = rows.groupby(["uuid", "probeSemiangle"]).size().unstack(fill_value=0)
    spec["all_alphas"] = per_alpha.reindex(columns=list(alphas), fill_value=0).eq(1).all(axis=1) & (
        per_alpha.sum(axis=1) == len(alphas))
    sims = rows.drop_duplicates(["uuid", "probeSemiangle"]).pivot(index="uuid", columns="probeSemiangle",
                                                                  values="sim_id")
    for alpha in alphas:
        spec[f"sim_id_a{alpha}"] = sims[alpha] if alpha in sims.columns else None
    spec["composition"] = spec.pop("atomic_numbers").map(reduced_composition)
    spec = spec.reset_index()

    structures = xyz_manifest.rename(columns={"mat_id": "xyz_mat_id", "system": "xyz_system",
                                              "sg_number": "xyz_sg_number"})
    columns = ["uuid", "xyz_mat_id", "xyz", "atoms", "xyz_system", "xyz_sg_number", "xyz_sha256"]
    spec = spec.merge(structures[columns], on="uuid", how="left", validate="one_to_one")
    flags = {
        "all_alphas": spec["all_alphas"],
        "recipe": spec["recipe_ok"],
        "catalog_consistent": spec["catalog_consistent"],
        "xyz_listed": spec["xyz"].notna(),
        "mat_id_match": spec["mat_id"] == spec["xyz_mat_id"],
        "system_match": spec["space_group_system"] == spec["xyz_system"],
    }
    spec["eligible"] = np.logical_and.reduce([flag.to_numpy(bool) for flag in flags.values()])
    spec["ineligible_reason"] = [";".join(name for name, flag in flags.items() if not flag.iloc[i])
                                 for i in range(len(spec))]
    return spec.drop(columns=["recipe_ok", "catalog_consistent", "all_alphas"])


def leakage_families(specimens: pd.DataFrame, keys: Sequence[str]) -> pd.Series:
    """Transitive closure of uuids that share any key value; each family ID hashes its sorted member uuids.

    Parameters
    ----------
    specimens : pd.DataFrame
        Must have ``uuid`` and every column in ``keys``. Missing key values join nothing.
    keys : Sequence[str]
        Leakage keys, e.g. ``["pretty_formula", "mat_id", "xyz_sha256", "composition"]``.

    Returns
    -------
    pd.Series
        ``family_id`` aligned with ``specimens``, e.g. ``"fam-3f2a9c01b7de"``.

    .. code-block:: python

        specimens["family_id"] = leakage_families(specimens, cfg["cohort"]["family_keys"])
    """
    parent = {uuid: uuid for uuid in specimens["uuid"]}

    def root(uuid: str) -> str:
        while parent[uuid] != uuid:
            parent[uuid] = parent[parent[uuid]]
            uuid = parent[uuid]
        return uuid

    # Union every group of uuids that share one value of one key.
    for key in keys:
        for _, members in specimens.groupby(key, dropna=True)["uuid"]:
            first = root(members.iloc[0])
            for other in members.iloc[1:]:
                parent[root(other)] = first
    members_by_root: dict[str, list[str]] = {}
    for uuid in parent:
        members_by_root.setdefault(root(uuid), []).append(uuid)
    family = {r: "fam-" + hashlib.sha256(",".join(sorted(m)).encode()).hexdigest()[:12]
              for r, m in members_by_root.items()}
    return specimens["uuid"].map(lambda u: family[root(u)]).rename("family_id")


def select_split(specimens: pd.DataFrame, train_uuids: Sequence[str], dev_qa: Mapping[str, str],
                 cohort: Mapping[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Assign whole leakage families to train, validation and test, with one representative per held-out family.

    Train families are those containing an archive specimen. For each crystal system, held-out families are ranked by
    a keyed hash of the split seed and family ID; the first test-eligible families (no development/QA member) go to
    test, then the next families to validation. A family's stratum is the catalog system of its representative, the
    eligible member with the lowest keyed rank.

    Parameters
    ----------
    specimens : pd.DataFrame
        Output of :func:`load_specimens` (needs ``uuid``, the family keys, ``space_group_system``, ``eligible``).
    train_uuids : Sequence[str]
        Archive specimens used for training.
    dev_qa : Mapping[str, str]
        Known development/QA uuids and where they were used.
    cohort : Mapping[str, Any]
        ``split_seed``, ``family_keys``, ``systems``, ``validation_groups_per_system``, ``test_groups_per_system``.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        The specimens with ``family_id, family_size, dev_qa, split, selected`` added (``split`` is empty for
        unassigned families), and one row per system with available, selected and missing group counts.

    .. code-block:: python

        spec, strata = select_split(specimens, sorted(manifest["specimens"]), load_dev_qa(cfg["dev_qa"]), cohort)
    """
    seed = int(cohort["split_seed"])
    n_val, n_test = int(cohort["validation_groups_per_system"]), int(cohort["test_groups_per_system"])
    train = set(train_uuids)
    unknown = sorted(train - set(specimens["uuid"]))
    if unknown:
        raise ValueError(f"training uuids missing from the catalog: {unknown}")
    spec = specimens.copy()
    spec["family_id"] = leakage_families(spec, cohort["family_keys"])
    spec["family_size"] = spec.groupby("family_id")["uuid"].transform("size")
    spec["dev_qa"] = spec["uuid"].map(lambda u: dev_qa.get(u, ""))

    families = spec.groupby("family_id").agg(
        has_train=("uuid", lambda u: bool(u.isin(train).any())),
        has_dev_qa=("dev_qa", lambda d: bool((d != "").any())))
    eligible = spec[spec["eligible"]]
    ranked = eligible.assign(rank=[keyed_rank(seed, "representative", u) for u in eligible["uuid"]])
    representatives = ranked.sort_values("rank").drop_duplicates("family_id").set_index("family_id")
    families["representative"] = representatives["uuid"]
    families["stratum"] = representatives["space_group_system"]
    families["split_rank"] = [keyed_rank(seed, "split", f) for f in families.index]
    families["split"] = np.where(families["has_train"], "train", "")

    strata = []
    train_systems = spec.loc[spec["uuid"].isin(train), "space_group_system"].value_counts()
    for system in cohort["systems"]:
        pool = families[(families["stratum"] == system) & ~families["has_train"]].sort_values("split_rank")
        test = list(pool.index[~pool["has_dev_qa"]][:n_test])
        validation = [f for f in pool.index if f not in test][:n_val]
        families.loc[test, "split"] = "test"
        families.loc[validation, "split"] = "validation"
        strata.append({"system": system, "train_specimens": int(train_systems.get(system, 0)),
                       "heldout_families": len(pool), "test_eligible_families": int((~pool["has_dev_qa"]).sum()),
                       "validation_selected": len(validation), "test_selected": len(test),
                       "validation_missing": n_val - len(validation), "test_missing": n_test - len(test)})

    spec["split"] = spec["family_id"].map(families["split"])
    is_representative = spec["uuid"] == spec["family_id"].map(families["representative"])
    spec["selected"] = np.where(spec["split"] == "train", spec["uuid"].isin(train),
                                spec["split"].isin(["validation", "test"]) & is_representative)
    return spec, pd.DataFrame(strata)


def leakage_intersections(spec: pd.DataFrame, keys: Sequence[str]) -> pd.DataFrame:
    """Number of key values shared between each pair of splits, over every member of every assigned family.

    .. code-block:: python

        assert leakage_intersections(spec, cfg["cohort"]["family_keys"])["shared"].sum() == 0
    """
    rows = []
    for key in [*keys, "family_id"]:
        values = {s: set(spec.loc[spec["split"] == s, key].dropna()) for s in SPLITS}
        for a, b in combinations(SPLITS, 2):
            rows.append({"key": key, "splits": f"{a}/{b}", "shared": len(values[a] & values[b])})
    return pd.DataFrame(rows)


def depth_band(depth: int, bands: Mapping[str, Sequence[int]]) -> str:
    """Name of the inclusive depth band containing ``depth`` (empty if none).

    .. code-block:: python

        depth_band(260, {"20-80": [20, 80], "100-300": [100, 300], "320-500": [320, 500]})  # '100-300'
    """
    return next((name for name, (low, high) in bands.items() if low <= depth <= high), "")


def frame_table(selected: pd.DataFrame, alphas: Sequence[int], depths: Sequence[int],
                bands: Mapping[str, Sequence[int]]) -> pd.DataFrame:
    """Clean nominal frame IDs ``<uuid>/a<alpha>/d<depth>`` for every selected specimen, semiangle and exit depth.

    .. code-block:: python

        frames = frame_table(spec[spec["selected"]], [1, 2, 4], range(20, 501, 20), cfg["cohort"]["depth_bands_A"])
    """
    rows = []
    for specimen in selected.itertuples(index=False):
        for alpha in alphas:
            for index, depth in enumerate(depths):
                rows.append({"frame_id": f"{specimen.uuid}/a{alpha}/d{depth:03d}", "split": specimen.split,
                             "uuid": specimen.uuid, "family_id": specimen.family_id, "alpha_mrad": alpha,
                             "sim_id": getattr(specimen, f"sim_id_a{alpha}"), "depth_index": index,
                             "depth_A": depth, "depth_band": depth_band(depth, bands)})
    return pd.DataFrame(rows)


def select_panels(frames: pd.DataFrame, alphas: Sequence[int], bands: Mapping[str, Sequence[int]],
                  seed: int) -> pd.DataFrame:
    """One display frame per split, nominal semiangle and depth band, chosen by keyed rank; empty strata are kept.

    .. code-block:: python

        panels = select_panels(frames, [1, 2, 4], cfg["cohort"]["depth_bands_A"], seed=0)
    """
    rows = []
    for split in SPLITS:
        for alpha in alphas:
            for band in bands:
                pool = frames.loc[(frames["split"] == split) & (frames["alpha_mrad"] == alpha)
                                  & (frames["depth_band"] == band), "frame_id"]
                chosen = min(pool, key=lambda f: keyed_rank(seed, f"panel/{split}", f)) if len(pool) else ""
                rows.append({"split": split, "alpha_mrad": alpha, "depth_band": band, "frame_id": chosen,
                             "populated": bool(len(pool))})
    return pd.DataFrame(rows)


def train_quartet_index(entries: pd.DataFrame, archive_root: Path, train_uuids: Sequence[str], alphas: Sequence[int],
                        quartet: Mapping[str, Any]) -> pd.DataFrame:
    """Archive entry for every training specimen, semiangle, quartet slot/condition and same-field audit control.

    A row is ``ok`` when exactly one manifest entry matches and its file exists with the recorded size.

    .. code-block:: python

        quartets = train_quartet_index(pd.DataFrame(manifest["entries"]), archive_root, train, [1, 2, 4], cfg["quartet"])
    """
    wanted = [(str(s["slot"]), int(s["field"]), c) for s in quartet["slots"] for c in s["conditions"]]
    wanted += [("audit", int(quartet["audit"]["field"]), c) for c in quartet["audit"]["conditions"]]
    pool = entries[np.isclose(entries["rho"], quartet["rho"]) & (entries["draw_id"] == quartet["draw_id"])]
    pool = pool[pool["uuid"].isin(train_uuids)]
    rows = []
    for uuid in sorted(train_uuids):
        for alpha in alphas:
            for slot, field, condition in wanted:
                match = pool[(pool["uuid"] == uuid) & (pool["nominal_alpha_mrad"] == alpha)
                             & (pool["field"] == field) & (pool["condition"] == condition)]
                row: dict[str, Any] = {"uuid": uuid, "alpha_mrad": alpha, "slot": slot, "field": field,
                                       "condition": condition, "entries": len(match)}
                if len(match) == 1:
                    entry = match.iloc[0]
                    path = archive_root / entry["path"]
                    row |= {key: entry[key] for key in ("stored_field", "sim_id", "potential_id", "field_sha256",
                                                        "targets_sha256", "semiangle_effective_mrad",
                                                        "aberrations_json", "sha256")}
                    row |= {"path": str(path), "bytes": int(entry["size"]),
                            "observed_bytes": path.stat().st_size if path.is_file() else -1}
                row["ok"] = len(match) == 1 and row.get("observed_bytes") == row.get("bytes")
                rows.append(row)
    return pd.DataFrame(rows)


def quartet_coverage(quartets: pd.DataFrame) -> pd.DataFrame:
    """Per training specimen and semiangle: eligible quartets (one per available slot-1 sign) and missing entries.

    .. code-block:: python

        coverage = quartet_coverage(quartets)
    """
    rows = []
    for (uuid, alpha), group in quartets.groupby(["uuid", "alpha_mrad"], sort=True):
        slots = group[group["slot"] != "audit"]
        fixed_ok = all(slots.loc[slots["slot"] == s, "ok"].all() for s in ("0", "2", "3"))
        signs = int(slots.loc[slots["slot"] == "1", "ok"].sum())
        rows.append({"uuid": uuid, "alpha_mrad": alpha, "eligible_quartets": signs if fixed_ok else 0,
                     "audit_controls": int(group.loc[group["slot"] == "audit", "ok"].sum()),
                     "missing": ";".join(f"{r.slot}:{r.condition}" for r in group.itertuples() if not r.ok)})
    return pd.DataFrame(rows)


def verify_xyz(selected: pd.DataFrame, xyz_root: Path) -> pd.DataFrame:
    """Hash each selected specimen's corrected XYZ, compare it with the structure manifest and read its per-atom σ.

    .. code-block:: python

        xyz_check = verify_xyz(spec[spec["selected"]], Path(cfg["paths"]["xyz"]))
    """
    columns = ["Z", "x", "y", "z", "occupancy", "sigma"]
    rows = []
    for specimen in selected.itertuples(index=False):
        path = xyz_root / specimen.xyz
        if not path.is_file():
            rows.append({"split": specimen.split, "uuid": specimen.uuid, "path": str(path), "sha256": "missing",
                         "ok": False})
            continue
        # Line 1 is a comment, line 2 the cell; atoms follow until the "-1" terminator.
        atoms = pd.read_csv(path, sep=r"\s+", skiprows=2, header=None, names=columns)
        atoms = atoms[atoms["Z"] != -1]
        sigma = np.unique(atoms["sigma"].to_numpy(float))
        digest = sha256_file(path)
        sigma_ok = bool(len(sigma) and np.isfinite(sigma).all() and (sigma > 0).all())
        rows.append({"split": specimen.split, "uuid": specimen.uuid, "path": str(path), "sha256": digest,
                     "sha256_ok": digest == specimen.xyz_sha256, "atoms": len(atoms),
                     "atoms_ok": len(atoms) == specimen.atoms, "sigma_A": ";".join(f"{s:g}" for s in sigma),
                     "sigma_ok": sigma_ok, "ok": digest == specimen.xyz_sha256 and len(atoms) == specimen.atoms
                     and sigma_ok})
    return pd.DataFrame(rows)


def load_dev_qa(dev_qa: Mapping[str, Any]) -> dict[str, str]:
    """Known development/QA uuids from the configured uuid lists and explicit entries, with where each was used.

    .. code-block:: python

        dev_qa = load_dev_qa(cfg["dev_qa"])
    """
    sources: dict[str, list[str]] = {}
    for path, note in dev_qa["uuid_lists"].items():
        for uuid in Path(path).read_text().split():
            sources.setdefault(uuid, []).append(note)
    for uuid, note in dev_qa["uuids"].items():
        sources.setdefault(str(uuid), []).append(note)
    return {uuid: "; ".join(notes) for uuid, notes in sorted(sources.items())}


def timing_basis(timings: pd.DataFrame) -> dict[str, float]:
    """Mean and 90th-percentile GPU seconds per potential (with targets) and per propagation stack (with write).

    Uses the archive's ``pilot`` pass without cache hits; each potential is counted once.

    .. code-block:: python

        basis = timing_basis(pd.read_csv(cfg["sources"]["archive_timings"]))
    """
    runs = timings[(timings["pass"] == "pilot") & ~timings["cache_hit"].astype(bool)]
    potentials = runs.drop_duplicates("potential_id")
    potential_s = potentials["potential_s"] + potentials["targets_s"]
    stack_s = runs["propagate_s"] + runs["write_s"]
    return {"potentials_timed": len(potential_s), "stacks_timed": len(stack_s),
            "potential_mean_s": float(potential_s.mean()), "potential_p90_s": float(potential_s.quantile(0.9)),
            "stack_mean_s": float(stack_s.mean()), "stack_p90_s": float(stack_s.quantile(0.9))}


def _cost(section: str, item: str, quantity: Any, unit: str, basis: str = "") -> dict[str, Any]:
    """One row of the cost table."""
    return {"section": section, "item": item, "quantity": quantity, "unit": unit, "basis": basis}


def generation_costs(heldout: Mapping[str, int], n_alphas: int, n_depths: int, stack_bytes: int,
                     timing: Mapping[str, float], smoke: Mapping[str, Any],
                     quartets: pd.DataFrame) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Generation counts, new bytes and GPU time: archive references for train, one native field per held-out specimen.

    Parameters
    ----------
    heldout : Mapping[str, int]
        Selected specimens per held-out split, e.g. ``{"validation": 7, "test": 14}``.
    n_alphas, n_depths : int
        Nominal semiangles per specimen and exit depths per stack.
    stack_bytes : int
        Bytes of one archive training file (one propagation stack with its targets).
    timing : Mapping[str, float]
        Output of :func:`timing_basis`.
    smoke : Mapping[str, Any]
        ``specimens, alphas_mrad, potentials_per_specimen, stacks_per_specimen_alpha``.
    quartets : pd.DataFrame
        Output of :func:`train_quartet_index`.

    Returns
    -------
    tuple[list[dict[str, Any]], dict[str, Any]]
        Cost rows and totals (``new_potentials, new_stacks, new_bytes, gpu_hours_mean, gpu_hours_p90``).

    .. code-block:: python

        rows, totals = generation_costs({"validation": 7, "test": 14}, 3, 25, 19933336, basis, smoke, quartets)
    """
    def gpu_seconds(potentials: int, stacks: int, stat: str) -> float:
        return potentials * timing[f"potential_{stat}_s"] + stacks * timing[f"stack_{stat}_s"]

    basis = (f"archive timings.csv, A100-PCIE-40GB: {timing['potential_mean_s']:.2f} s/potential incl. targets, "
             f"{timing['stack_mean_s']:.3f} s/stack incl. write (means)")
    quartet_files = quartets[quartets["slot"] != "audit"]
    audit_files = quartets[quartets["slot"] == "audit"]
    train_specimens = quartets["uuid"].nunique()
    rows = [
        _cost("generation", "train: archive specimens", train_specimens, "specimens", "rho_grid_v1, draw 0, rho 0.95"),
        _cost("generation", "train: logical identities", train_specimens * n_alphas * n_depths, "frames"),
        _cost("generation", "train: archive fields referenced", train_specimens * 4, "fields",
              "4 correlated fields per specimen, shared across semiangles"),
        _cost("generation", "train: quartet stacks referenced", len(quartet_files), "files", "5 role/optics per alpha"),
        _cost("generation", "train: audit stacks referenced", len(audit_files), "files", "same-field controls"),
        _cost("generation", "train: referenced bytes (not copied)",
              round(int(quartets["bytes"].fillna(0).sum()) / GB, 3), "GB"),
        _cost("generation", "train: new potentials / stacks", "0 / 0", "count", "archive reuse"),
    ]
    totals = {"new_potentials": 0, "new_stacks": 0, "new_bytes": 0, "gpu_seconds_mean": 0.0, "gpu_seconds_p90": 0.0}
    plan = [(split, n, n * n_alphas) for split, n in heldout.items()]
    plan.append(("smoke", int(smoke["specimens"]), int(smoke["specimens"]) * len(smoke["alphas_mrad"])
                 * int(smoke["stacks_per_specimen_alpha"])))
    for split, specimens, stacks in plan:
        potentials = specimens * (int(smoke["potentials_per_specimen"]) if split == "smoke" else 1)
        note = "assumption until Stage 2" if split == "smoke" else "one native thermal field per specimen"
        rows += [
            _cost("generation", f"{split}: specimens", specimens, "specimens", note),
            _cost("generation", f"{split}: new potentials (unique fields)", potentials, "potentials"),
            _cost("generation", f"{split}: new propagation stacks", stacks, "stacks",
                  f"{n_depths} exit depths each"),
            _cost("generation", f"{split}: new frames", stacks * n_depths, "frames"),
            _cost("generation", f"{split}: new bytes", round(stacks * stack_bytes / GB, 3), "GB",
                  f"{stack_bytes} B per stack file"),
            _cost("generation", f"{split}: GPU time (mean / p90)",
                  f"{gpu_seconds(potentials, stacks, 'mean'):.0f} / {gpu_seconds(potentials, stacks, 'p90'):.0f}",
                  "GPU-s", basis),
        ]
        if split != "smoke":
            totals["new_potentials"] += potentials
            totals["new_stacks"] += stacks
        totals["new_bytes"] += stacks * stack_bytes
        totals["gpu_seconds_mean"] += gpu_seconds(potentials, stacks, "mean")
        totals["gpu_seconds_p90"] += gpu_seconds(potentials, stacks, "p90")
    totals["gpu_hours_mean"] = totals.pop("gpu_seconds_mean") / 3600
    totals["gpu_hours_p90"] = totals.pop("gpu_seconds_p90") / 3600
    rows += [
        _cost("generation", "total new potentials / stacks (validation + test)",
              f"{totals['new_potentials']} / {totals['new_stacks']}", "count"),
        _cost("generation", "total new bytes incl. smoke", round(totals["new_bytes"] / GB, 3), "GB",
              "before manifest and label-cache overhead"),
        _cost("generation", "total GPU time incl. smoke (mean / p90)",
              f"{totals['gpu_hours_mean']:.3f} / {totals['gpu_hours_p90']:.3f}", "GPU-h",
              "compute only; job start-up and imports not included"),
    ]
    return rows, totals


def training_budget(frames: Mapping[str, int], budget: Mapping[str, Any]) -> dict[str, Any]:
    """SSL clock, milestones, fresh head fits and frame evaluations for the declared arms, seeds and cycles.

    Both phases include the final short batch, so an epoch has ``ceil(n_train / effective_batch)`` updates.

    .. code-block:: python

        clock = training_budget({"train": 1575, "validation": 525, "test": 1050}, cfg["budget"])
        clock["head_updates_total"]  # 1125
    """
    ssl, probe = budget["ssl"], budget["probe"]
    for phase in (ssl, probe):
        if phase["tail"] != "include" or phase["microbatch"] * phase["accumulation"] != phase["effective_batch"]:
            raise ValueError(f"unsupported batch layout {phase}")
    adapted = [arm for arm in budget["arms"] if arm != "pretrained"]
    seeds = len(budget["ssl_seeds"])
    n_train, n_val, n_test = frames["train"], frames["validation"], frames["test"]
    updates_per_epoch = math.ceil(n_train / ssl["effective_batch"])
    epochs = ssl["cycles"] * ssl["epochs_per_cycle"]
    milestones = [{"epoch": c * ssl["epochs_per_cycle"], "update": c * ssl["epochs_per_cycle"] * updates_per_epoch}
                  for c in range(1, ssl["cycles"] + 1)]
    head_per_epoch = math.ceil(n_train / probe["effective_batch"])
    fits_adapted = len(adapted) * seeds * len(milestones)
    fits_pretrained = int("pretrained" in budget["arms"])
    test_models = fits_pretrained + len(adapted) * seeds
    fits = fits_adapted + fits_pretrained
    return {
        "adapted_arms": adapted, "ssl_runs": len(adapted) * seeds,
        "ssl_updates_per_epoch": updates_per_epoch, "ssl_tail": n_train % ssl["effective_batch"],
        "ssl_epochs": epochs, "ssl_updates_per_run": epochs * updates_per_epoch, "ssl_milestones": milestones,
        "ssl_milestone_updates": [m["update"] for m in milestones],
        "head_updates_per_epoch": head_per_epoch, "head_tail": n_train % probe["effective_batch"],
        "head_updates_per_fit": probe["epochs"] * head_per_epoch, "head_fits_adapted": fits_adapted,
        "head_fits_pretrained": fits_pretrained, "head_fits": fits,
        "head_updates_total": fits * probe["epochs"] * head_per_epoch,
        "validation_evaluations": fits * n_val, "test_models": test_models, "test_evaluations": test_models * n_test,
        "frame_evaluations": fits * n_val + test_models * n_test,
        "stage6_train_evaluations": n_train if fits_pretrained else 0,
        "stress_evaluations": test_models * n_test if budget["stress_regime"] else 0,
    }


def training_costs(clock: Mapping[str, Any], frames: Mapping[str, int],
                   budget: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Cost rows for SSL, fresh head fitting and validation/test scoring, each with its basis.

    .. code-block:: python

        rows = training_costs(training_budget(frames, cfg["budget"]), frames, cfg["budget"])
    """
    a, ssl, probe = budget["assumptions"], budget["ssl"], budget["probe"]
    ssl_examples = clock["ssl_runs"] * clock["ssl_updates_per_run"] * ssl["effective_batch"]
    forwards = clock["head_fits"] * probe["epochs"] * frames["train"]
    scored = clock["frame_evaluations"] + clock["stage6_train_evaluations"] + clock["stress_evaluations"]
    milestones = ", ".join(f"epoch {m['epoch']} / update {m['update']}" for m in clock["ssl_milestones"])
    return [
        _cost("ssl", "adapted arms x SSL seeds = runs", f"{len(clock['adapted_arms'])} x {len(budget['ssl_seeds'])} "
              f"= {clock['ssl_runs']}", "runs", ", ".join(clock["adapted_arms"])),
        _cost("ssl", "logical identities per epoch", frames["train"], "examples", "specimen x alpha x depth"),
        _cost("ssl", "updates per epoch (tail)", f"{clock['ssl_updates_per_epoch']} ({clock['ssl_tail']})", "updates",
              f"effective batch {ssl['effective_batch']}, tail included"),
        _cost("ssl", "updates per run (S)", clock["ssl_updates_per_run"], "updates",
              f"{ssl['cycles']} cycles x {ssl['epochs_per_cycle']} epochs"),
        _cost("ssl", "cycle-end milestones", milestones, ""),
        _cost("ssl", "optimizer updates, all runs", clock["ssl_runs"] * clock["ssl_updates_per_run"], "updates"),
        _cost("ssl", "realized views, all runs", 4 * ssl_examples, "views", "4 slots per example"),
        _cost("ssl", "GPU time", round(ssl_examples * a["ssl_seconds_per_example"] / 3600, 3), "GPU-h",
              f"{a['ssl_seconds_per_example']} s/example (17_DINOexplora moderate-01, A100 40 GB, BF16)"),
        _cost("head_fit", "fresh fits (adapted + pretrained)",
              f"{clock['head_fits_adapted']} + {clock['head_fits_pretrained']} = {clock['head_fits']}", "fits",
              "per adapted arm, seed and milestone; pretrained once"),
        _cost("head_fit", "updates per epoch (tail)", f"{clock['head_updates_per_epoch']} ({clock['head_tail']})",
              "updates", f"effective batch {probe['effective_batch']}, microbatch {probe['microbatch']}, "
              f"accumulation {probe['accumulation']}, tail included"),
        _cost("head_fit", "updates per fit", clock["head_updates_per_fit"], "updates",
              f"{probe['epochs']} epochs, head {probe['precision']}, features {probe['feature_precision']}"),
        _cost("head_fit", "updates, all fits", clock["head_updates_total"], "updates"),
        _cost("head_fit", "encoder forwards, all fits (uncached upper bound)", forwards, "frames"),
        _cost("head_fit", "GPU time", round((forwards * a["feature_seconds_per_frame"]
                                             + clock["head_updates_total"] * a["head_seconds_per_update"]) / 3600, 3),
              "GPU-h", f"assumed {a['feature_seconds_per_frame']} s/frame, {a['head_seconds_per_update']} s/update"),
        _cost("scoring", "clean validation evaluations", clock["validation_evaluations"], "frames",
              f"{clock['head_fits']} fits x {frames['validation']} frames; Stage 6 baseline reused"),
        _cost("scoring", "clean test evaluations", clock["test_evaluations"], "frames",
              f"{clock['test_models']} models x {frames['test']} frames"),
        _cost("scoring", "milestone validation + clean test", clock["frame_evaluations"], "frames"),
        _cost("scoring", "Stage 6 pretrained train-frame evaluation", clock["stage6_train_evaluations"], "frames"),
        _cost("scoring", "optional stress evaluations", clock["stress_evaluations"], "frames",
              "enabled" if budget["stress_regime"] else "disabled"),
        _cost("scoring", "GPU time (forwards)", round(scored * a["feature_seconds_per_frame"] / 3600, 3), "GPU-h",
              f"assumed {a['feature_seconds_per_frame']} s/frame"),
        _cost("scoring", "CPU time (decode + matching)", round(scored * a["scoring_seconds_per_frame"] / 3600, 3),
              "CPU-h", f"assumed {a['scoring_seconds_per_frame']} s/frame"),
    ]


def export_estimates(clock: Mapping[str, Any], assumptions: Mapping[str, Any]) -> pd.DataFrame:
    """Expected rows and compressed bytes of the candidate, reference, match, ranked-AP event and PR-curve tables.

    .. code-block:: python

        exports = export_estimates(clock, cfg["budget"]["assumptions"])
    """
    per_frame = {"candidates": assumptions["candidates_per_frame"], "references": assumptions["references_per_frame"],
                 "matches": assumptions["references_per_frame"], "ap_events": assumptions["candidates_per_frame"],
                 "pr_curve": assumptions["candidates_per_frame"]}
    scopes = {"milestone validation + clean test": clock["frame_evaluations"],
              "Stage 6 train frames": clock["stage6_train_evaluations"],
              "optional stress": clock["stress_evaluations"]}
    rows = []
    for scope, frames in scopes.items():
        for table, rows_per_frame in per_frame.items():
            n_rows = frames * rows_per_frame
            rows.append({"scope": scope, "table": table, "frames": frames, "rows_per_frame": rows_per_frame,
                         "rows": n_rows, "bytes_per_row": assumptions["bytes_per_row"][table],
                         "GB": round(n_rows * assumptions["bytes_per_row"][table] / GB, 3)})
    return pd.DataFrame(rows)


def storage_costs(generation: Mapping[str, Any], clock: Mapping[str, Any], frames: Mapping[str, int],
                  exports: pd.DataFrame, assumptions: Mapping[str, Any]) -> tuple[list[dict[str, Any]], float]:
    """Peak storage: new dataset stacks, A7 caches, evaluation exports and SSL checkpoints.

    .. code-block:: python

        rows, peak_gb = storage_costs(generation_totals, clock, frames, exports, cfg["budget"]["assumptions"])
    """
    a7 = (frames["train"] + frames["validation"]) * assumptions["references_per_frame"]
    a7_gb = a7 * assumptions["bytes_per_row"]["references"] / GB
    checkpoints = clock["ssl_runs"] * (2 * assumptions["checkpoint_bytes"]
                                       + len(clock["ssl_milestones"]) * assumptions["snapshot_bytes"]) / GB
    items = [
        ("pilot dataset: new stacks incl. smoke", generation["new_bytes"] / GB, "under $PILOT"),
        ("train/validation A7 caches", a7_gb, f"{a7} references"),
        ("evaluation exports (all scopes)", float(exports["GB"].sum()), "Parquet, zstd"),
        ("SSL checkpoints and snapshots", checkpoints,
         f"{clock['ssl_runs']} runs x (latest + best + {len(clock['ssl_milestones'])} EMA snapshots)"),
    ]
    peak = sum(gb for _, gb, _ in items)
    rows = [_cost("storage", item, round(gb, 3), "GB", basis) for item, gb, basis in items]
    rows.append(_cost("storage", "peak total", round(peak, 3), "GB", "nothing deleted during the pilot"))
    return rows, peak


def _csv_text(table: pd.DataFrame) -> str:
    """Deterministic CSV text of a table."""
    return table.to_csv(index=False, lineterminator="\n")


def _write_csv(path: Path, table: pd.DataFrame) -> str:
    """Write a table atomically and return the SHA-256 of its bytes."""
    text = _csv_text(table)
    replace_atomically(path, text)
    return hashlib.sha256(text.encode()).hexdigest()


def _show(title: str, table: pd.DataFrame) -> None:
    """Print a titled table."""
    print(f"\n== {title} ==")
    print(table.to_string(index=False) if len(table) else "(empty)")


def run_plan(config: Path | str = DEFAULT_CONFIG, reports_dir: Path = REPORTS) -> bool:
    """Freeze the Stage 1 cohort, split and panels, print the tables and save them with S1-01 and S1-02.

    Parameters
    ----------
    config : Path or str
        Project configuration, normally ``configs/pilot.yaml``.
    reports_dir : Path
        Reports root; outputs go to ``<reports_dir>/stage_01/`` and ``<reports_dir>/stage_01.json``.

    Returns
    -------
    bool
        True when both checks pass.

    .. code-block:: python

        ok = run_plan("configs/pilot.yaml")
    """
    cfg = load_config(config)
    sources, cohort, budget = cfg["sources"], cfg["cohort"], cfg["budget"]
    stage_dir = reports_dir / "stage_01"
    alphas, bands = list(cohort["alphas_mrad"]), dict(cohort["depth_bands_A"])
    inputs = {name: file_identity(path) for name, path in sources.items()}
    inputs |= {f"dev_qa:{Path(p).name}": file_identity(p) for p in cfg["dev_qa"]["uuid_lists"]}
    inputs["config"] = file_identity(config)

    # Source metadata.
    catalog = pd.read_pickle(sources["catalog"])
    manifest = json.loads(Path(sources["archive_manifest"]).read_text())
    entries = pd.DataFrame(manifest["entries"])
    specimens = load_specimens(catalog, pd.read_csv(sources["xyz_manifest"]), alphas, cohort["recipe"])
    dev_qa = load_dev_qa(cfg["dev_qa"])
    unknown = sorted(set(dev_qa) - set(specimens["uuid"]))
    if unknown:
        raise ValueError(f"development/QA uuids not in the catalog: {unknown}")
    train_uuids = sorted(manifest["specimens"])

    # Families, split and leakage.
    spec, strata = select_split(specimens, train_uuids, dev_qa, cohort)
    leakage = leakage_intersections(spec, cohort["family_keys"])
    order = {split: i for i, split in enumerate(SPLITS)}
    selected = spec[spec["selected"]].sort_values(["split", "space_group_system", "uuid"],
                                                  key=lambda c: c.map(order) if c.name == "split" else c)
    groups = {s: int((selected["split"] == s).sum()) for s in SPLITS}

    # Catalog-archive joins and the exit-depth grid.
    simulation = manifest["settings"]["simulation"]
    geometry = simulation["geometry"]
    step = geometry["planes_per_output"] * geometry["slice_thickness"]
    depths = next(c["expected"] for c in manifest["parity"]["checks"] if c["check"] == "depth grid and stack shapes")
    by_uuid = spec.set_index("uuid")
    joins = {
        "catalog_sha256_equals_archive_record": inputs["catalog"]["sha256"] == simulation["source_catalog_sha256"],
        "pilot_list_equals_archive_cohort": sorted(Path(sources["pilot_uuids"]).read_text().split()) == train_uuids
        == sorted(simulation["uuids"]),
        "archive_sim_ids_equal_catalog": all(
            str(by_uuid.at[u, f"sim_id_a{a}"]) == manifest["specimens"][u]["sim_ids"][str(a)]
            for u in train_uuids for a in alphas),
        "archive_xyz_sha256_equals_manifest": all(
            by_uuid.at[u, "xyz_sha256"] == manifest["specimens"][u]["xyz_sha256"] for u in train_uuids),
        "train_specimens_in_distinct_families": by_uuid.loc[train_uuids, "family_id"].nunique() == len(train_uuids),
        "depth_grid": list(depths) == list(range(step, int(geometry["cell"][2]) + 1, step)),
    }

    # Frames, panels, archive quartets and corrected structures.
    frames = frame_table(selected, alphas, depths, bands)
    n_frames = {s: int((frames["split"] == s).sum()) for s in SPLITS}
    panels = select_panels(frames, alphas, bands, int(cohort["panel_seed"]))
    quartets = train_quartet_index(entries, Path(sources["archive_manifest"]).parent, train_uuids, alphas,
                                   cfg["quartet"])
    joins["quartet_sim_ids_equal_catalog"] = bool(
        (quartets["sim_id"] == [by_uuid.at[u, f"sim_id_a{a}"] for u, a in zip(quartets["uuid"],
                                                                             quartets["alpha_mrad"])]).all())
    coverage = quartet_coverage(quartets)
    xyz_check = verify_xyz(selected, Path(cfg["paths"]["xyz"]))

    # Costs.
    timing = timing_basis(pd.read_csv(sources["archive_timings"]))
    generation_rows, generation = generation_costs(
        {s: groups[s] for s in ("validation", "test")}, len(alphas), len(depths), int(entries["size"].max()),
        timing, budget["smoke"], quartets)
    clock = training_budget(n_frames, budget)
    exports = export_estimates(clock, budget["assumptions"])
    storage_rows, peak_gb = storage_costs(generation, clock, n_frames, exports, budget["assumptions"])
    costs = pd.DataFrame(generation_rows + training_costs(clock, n_frames, budget) + storage_rows)

    # Saved tables; the test display panel is sealed and only its digest is printed.
    split_columns = ["split", "space_group_system", "family_id", "family_size", "uuid", "mat_id", "pretty_formula",
                     *[f"sim_id_a{a}" for a in alphas], "atoms", "xyz", "xyz_sha256", "dev_qa"]
    digests = {
        "specimens": _write_csv(stage_dir / "specimens.csv", spec),
        "split": _write_csv(stage_dir / "split.csv", selected[split_columns]),
        "frames": _write_csv(stage_dir / "frames.csv", frames),
        "panels": _write_csv(stage_dir / "panels.csv", panels[panels["split"] != "test"]),
        "test_panels_sealed": _write_csv(stage_dir / "sealed" / "test_panels.csv", panels[panels["split"] == "test"]),
        "strata": _write_csv(stage_dir / "strata.csv", strata),
        "leakage": _write_csv(stage_dir / "leakage.csv", leakage),
        "train_quartets": _write_csv(stage_dir / "train_quartets.csv", quartets),
        "quartet_coverage": _write_csv(stage_dir / "quartet_coverage.csv", coverage),
        "xyz_verification": _write_csv(stage_dir / "xyz_verification.csv", xyz_check),
        "costs": _write_csv(stage_dir / "costs.csv", costs),
        "exports": _write_csv(stage_dir / "export_estimates.csv", exports),
    }

    rows = [
        s1_01_row(leakage, groups, n_frames, strata, xyz_check, joins, panels, digests, stage_dir),
        s1_02_row(cfg, n_frames, quartets, generation, clock, exports, peak_gb, stage_dir),
    ]
    plan = {
        "plan_version": PLAN_VERSION,
        "written_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "invocation": {"python": sys.executable, "argv": sys.argv, "cwd": str(Path.cwd()), "host": platform.node()},
        "roots": cfg["paths"] | {"sources": sources},
        "inputs": inputs,
        "policy": {"cohort": cohort, "quartet": cfg["quartet"], "dev_qa": cfg["dev_qa"]},
        "families": {"uuids": len(spec), "families": int(spec["family_id"].nunique()),
                     "multi_member_families": int((spec.drop_duplicates("family_id")["family_size"] > 1).sum()),
                     "shared_values_by_key": {k: int((spec.groupby(k).size() > 1).sum())
                                              for k in cohort["family_keys"]},
                     "eligible_uuids": int(spec["eligible"].sum()),
                     "ineligible_reasons": spec.loc[~spec["eligible"], "ineligible_reason"].value_counts().to_dict(),
                     "dev_qa_uuids": len(dev_qa)},
        "groups": groups, "frames": n_frames, "depths_A": list(depths), "joins": joins,
        "digests_sha256": digests,
        "eligible_quartets": int(coverage["eligible_quartets"].sum()),
        "timing_basis": timing, "generation": generation, "clock": clock, "peak_storage_GB": round(peak_gb, 3),
        "departures": list(DEPARTURES),
    }
    replace_atomically(stage_dir / "plan.json", json.dumps(plan, indent=2, default=str) + "\n")
    write_stage_report(reports_dir, 1, TITLE, rows, extra={
        "state": "ready for Iman / verification pending", "written_by": "python -m dinoexplora_pilot plan",
        "plan": str(stage_dir / "plan.json"), "digests_sha256": digests, "departures": list(DEPARTURES)})

    # Printed summary.
    print(f"Stage 1 plan {PLAN_VERSION} with {sys.executable}\nconfig {inputs['config']['path']} "
          f"({inputs['config']['sha256'][:16]})")
    _show("Inputs", pd.DataFrame([{"input": k, "sha256": v["sha256"][:16], "path": v["path"]}
                                  for k, v in inputs.items()]))
    _show("Leakage families", pd.DataFrame([(k, json.dumps(v) if isinstance(v, dict) else v)
                                            for k, v in plan["families"].items()], columns=["field", "value"]))
    _show("Shared key values between splits (must all be 0)", leakage.groupby("key")["shared"].sum().reset_index())
    _show("Strata (groups per crystal system)", strata)
    _show("Frozen split (one representative specimen per group)",
          selected[["split", "space_group_system", "family_id", "uuid", "mat_id", "pretty_formula", "atoms",
                    "dev_qa"]].assign(dev_qa=lambda d: d["dev_qa"].str[:40]))
    _show("Groups and frames", pd.DataFrame({"split": SPLITS, "groups": [groups[s] for s in SPLITS],
                                             "frames": [n_frames[s] for s in SPLITS]}))
    _show("Display panels (train, validation)", panels[panels["split"] != "test"])
    print(f"test panels sealed: {stage_dir / 'sealed' / 'test_panels.csv'} sha256 {digests['test_panels_sealed']}")
    _show("Archive quartet coverage by semiangle", coverage.groupby("alpha_mrad").agg(
        specimens=("uuid", "size"), eligible_quartets=("eligible_quartets", "sum"),
        audit_controls=("audit_controls", "sum"), missing=("missing", lambda m: int((m != "").sum()))).reset_index())
    _show("Corrected XYZ verification", xyz_check.groupby("split", sort=False).agg(
        files=("uuid", "size"), ok=("ok", "sum"), sigma_A=("sigma_A", lambda s: ",".join(sorted(set(s.dropna()))))
    ).reset_index())
    _show("Catalog and archive joins", pd.DataFrame({"join": list(joins), "ok": list(joins.values())}))
    for section in costs["section"].unique():
        _show(f"Costs: {section}", costs[costs["section"] == section].drop(columns="section"))
    _show("Export estimates (assumed rows and bytes per row)", exports)
    print("\n== Checks ==")
    for row in rows:
        print(f"{row.id} {row.status}: {row.observed}" + (f"\n    notes: {row.notes}" if row.notes else ""))
    print(f"\nsaved {stage_dir}/ and {reports_dir / 'stage_01.json'}")
    return all(row.status == "PASS" for row in rows)


def s1_01_row(leakage: pd.DataFrame, groups: Mapping[str, int], frames: Mapping[str, int], strata: pd.DataFrame,
              xyz_check: pd.DataFrame, joins: Mapping[str, bool], panels: pd.DataFrame, digests: Mapping[str, str],
              stage_dir: Path) -> CheckRow:
    """S1-01: no shared leakage key between splits, actual group/frame counts and frozen split/panel identities.

    .. code-block:: python

        row = s1_01_row(leakage, groups, frames, strata, xyz_check, joins, panels, digests, stage_dir)
    """
    shared = int(leakage["shared"].sum())
    missing = strata.loc[(strata["validation_missing"] > 0) | (strata["test_missing"] > 0)]
    panel_ok = bool((panels["frame_id"] != "").eq(panels["populated"]).all())
    failed_joins = [name for name, ok in joins.items() if not ok]
    ok = shared == 0 and bool(xyz_check["ok"].all()) and not failed_joins and panel_ok and min(groups.values()) > 0
    reference = PROMPT_REFERENCE["frames"]
    populated = {s: f"{int(panels.loc[panels['split'] == s, 'populated'].sum())}/{int((panels['split'] == s).sum())}"
                 for s in SPLITS}
    return CheckRow(
        id="S1-01",
        status="PASS" if ok else "FAIL",
        expected=("0 shared pretty_formula/mat_id/xyz_sha256/composition/family values between splits; groups 21/7/14 "
                  f"and frames {reference['train']}/{reference['validation']}/{reference['test']} (or a reported "
                  "smaller complete cohort); selected XYZ bytes, atom counts and sigma match the structure manifest; "
                  "catalog-archive joins hold; one panel frame per populated alpha x depth-band stratum per split"),
        observed=(f"shared values {shared}; groups {groups['train']}/{groups['validation']}/{groups['test']}; frames "
                  f"{frames['train']}/{frames['validation']}/{frames['test']}; missing strata "
                  f"{missing['system'].tolist() or 'none'}; XYZ ok {int(xyz_check['ok'].sum())}/{len(xyz_check)}; "
                  f"failed joins {failed_joins or 'none'}; panels populated {populated}; split "
                  f"{digests['split'][:16]}, frames {digests['frames'][:16]}, panels {digests['panels'][:16]}, sealed "
                  f"test panels {digests['test_panels_sealed'][:16]}"),
        inputs={"plan": str(stage_dir / "plan.json")},
        evidence=[str(stage_dir / name) for name in ("split.csv", "specimens.csv", "frames.csv", "panels.csv",
                                                     "strata.csv", "leakage.csv", "xyz_verification.csv")],
        notes=(f"missing strata: {missing.to_dict('records')}" if len(missing) else ""),
    )


def s1_02_row(cfg: Mapping[str, Any], frames: Mapping[str, int], quartets: pd.DataFrame,
              generation: Mapping[str, Any], clock: Mapping[str, Any], exports: pd.DataFrame, peak_gb: float,
              stage_dir: Path) -> CheckRow:
    """S1-02: standalone CLI on the project interpreter, archive references, generation, fit/scoring and export budget.

    .. code-block:: python

        row = s1_02_row(cfg, frames, quartets, generation, clock, exports, peak_gb, stage_dir)
    """
    expected_python = Path(cfg["environment"]["prefix"]) / "bin" / "python"
    computed = {"frames": dict(frames), "new_potentials": generation["new_potentials"],
                "new_stacks": generation["new_stacks"], "ssl_updates_per_epoch": clock["ssl_updates_per_epoch"],
                "ssl_milestone_updates": clock["ssl_milestone_updates"],
                "head_updates_per_fit": clock["head_updates_per_fit"], "head_fits": clock["head_fits"],
                "head_updates_total": clock["head_updates_total"], "frame_evaluations": clock["frame_evaluations"]}
    full_cohort = dict(frames) == PROMPT_REFERENCE["frames"]
    differing = [k for k in PROMPT_REFERENCE if computed[k] != PROMPT_REFERENCE[k]]
    parts = {
        "interpreter": Path(sys.executable).parent == expected_python.parent,
        "archive_files": bool(quartets["ok"].all()),
        "budget_reconciled": not differing if full_cohort else True,
        "ssl_tail_not_singleton": clock["ssl_tail"] != 1,
        "exports_estimated": bool(np.isfinite(exports["GB"]).all()),
    }
    failed = [name for name, ok in parts.items() if not ok]
    export_gb = exports.groupby("table")["GB"].sum().round(3).to_dict()
    milestones = ", ".join(f"e{m['epoch']}/u{m['update']}" for m in clock["ssl_milestones"])
    return CheckRow(
        id="S1-02",
        status="FAIL" if failed else "PASS",
        expected=(f"python -m dinoexplora_pilot plan on {expected_python}; all {len(quartets)} archive quartet/audit "
                  f"files present with recorded sizes; full cohort reconciles with the prompt: "
                  f"{json.dumps(PROMPT_REFERENCE)}; SSL tail is not a singleton; export sizes estimated"),
        observed=(f"failed parts {failed or 'none'}; python {sys.executable}; archive files "
                  f"{int(quartets['ok'].sum())}/{len(quartets)}; {json.dumps(computed)}; SSL {clock['ssl_runs']} runs, "
                  f"milestones {milestones}, tail {clock['ssl_tail']}; generation "
                  f"{generation['new_bytes'] / GB:.3f} GB new incl. smoke, {generation['gpu_hours_mean']:.3f} GPU-h "
                  f"(mean); exports GB {export_gb}; peak storage {peak_gb:.2f} GB"),
        inputs={"config": str(cfg["paths"]["project"]) + "/configs/pilot.yaml", "budget": cfg["budget"]},
        evidence=[str(stage_dir / name) for name in ("costs.csv", "export_estimates.csv", "train_quartets.csv",
                                                     "quartet_coverage.csv", "plan.json")],
        notes=("" if full_cohort else f"smaller cohort {dict(frames)}: budgets recomputed; differs from prompt in "
               f"{differing}"),
    )
