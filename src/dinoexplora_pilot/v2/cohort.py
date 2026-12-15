"""V2 Stage 0, items 4-5: the metadata-only family registry, frozen V2 roles, precision plan and stage budgets.

A family is the transitive closure of catalog entities (unrotated specimens and their catalogued orientations) that
share a formula, material ID, corrected-structure digest, reduced composition, parent specimen or alias. Every depth,
field, optical variant, probe position and replica of a specimen inherits its family. Prior *use* is audited from the
data actually on disk (uuid-named simulation folders and files), the V1 split and the development lists; a catalog
listing alone is metadata. Roles are drawn per crystal system by keyed rank before any new frame exists.

.. code-block:: python

    registry = build_registry(cfg)
    families, strata = assign_roles(cfg, registry)
"""

import hashlib
import math
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from dinoexplora_pilot.plan import load_dev_qa, load_specimens, reduced_composition
from dinoexplora_pilot.v2.common import fingerprint, keyed_rank, table_sha256
from dinoexplora_pilot.v2.metrics import LevelAP

UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
V1_ROLES = {"train": "v1_train", "validation": "v1_validation", "test": "v1_test_retired"}
NEW_ROLES = ("fresh_test", "fresh_validation", "train_expansion")
# Groups whose key values must never meet: SSL/fit training, development selection, fresh selection, final test,
# and the retired V1 test.
ROLE_GROUPS = {"training": ("v1_train", "train_expansion"), "development_selection": ("v1_validation",),
               "fresh_validation": ("fresh_validation",), "fresh_test": ("fresh_test",),
               "retired_v1_test": ("v1_test_retired",)}
LINK_KEYS = ("pretty_formula", "mat_id", "xyz_sha256", "composition", "parent_uuid", "alias")


def v1_config(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """The pinned V1 configuration (read-only).

    .. code-block:: python

        v1 = v1_config(cfg)
    """
    return yaml.safe_load(Path(cfg["v1"]["config"]).read_text())


# ---------------------------------------------------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------------------------------------------------


def union_families(links: pd.DataFrame, specimens: Sequence[str]) -> dict[str, str]:
    """Family of every entity: the transitive closure of ``(entity, key, value)`` links. A family ID hashes its sorted
    specimen members (V1's rule, so V1 families keep their IDs when no new link merges them).

    Raises
    ------
    ValueError
        If a family has no specimen member.

    .. code-block:: python

        family = union_families(links, specimen_uuids)   # {entity: "fam-3f2a9c01b7de"}
    """
    entities = pd.unique(pd.concat([links["entity"], pd.Series(list(specimens))]))
    parent = {e: e for e in entities}

    def root(e: str) -> str:
        while parent[e] != e:
            parent[e] = parent[parent[e]]
            e = parent[e]
        return e

    for _, members in links.dropna(subset=["value"]).groupby(["key", "value"])["entity"]:
        first = root(members.iloc[0])
        for other in members.iloc[1:]:
            parent[root(other)] = first
    specimen_set, groups = set(specimens), {}
    for e in entities:
        groups.setdefault(root(e), []).append(e)
    family = {}
    for members in groups.values():
        spec = sorted(m for m in members if m in specimen_set)
        if not spec:
            raise ValueError(f"a family without a specimen member: {sorted(members)[:3]}")
        fid = "fam-" + hashlib.sha256(",".join(spec).encode()).hexdigest()[:12]
        family.update({m: fid for m in members})
    return family


def scan_usage(roots: Mapping[str, str], depth: int, ids: Mapping[str, str]) -> pd.DataFrame:
    """Entities with uuid-named folders or files in the given data roots: actual prior simulation or labelling.

    ``ids`` maps every recognised ID (entity uuid or nominal sim ID) to its entity.

    .. code-block:: python

        usage = scan_usage(cfg["cohort"]["usage_roots"], 4, ids)   # columns entity, root
    """
    rows = set()
    for name, root in roots.items():
        root = str(root)
        if not os.path.isdir(root):
            continue
        for directory, dirs, files in os.walk(root):
            level = directory[len(root):].count(os.sep)
            for entry in [*dirs, *files]:
                for found in UUID.findall(entry):
                    if found in ids:
                        rows.add((ids[found], name))
            if level >= depth:
                dirs[:] = []
    return pd.DataFrame(sorted(rows), columns=["entity", "root"])


@dataclass
class Registry:
    """Entities (specimens and orientations), their families and the audited prior use of each specimen.

    .. code-block:: python

        registry.entities.groupby("family_id").size()
    """

    entities: pd.DataFrame
    specimens: pd.DataFrame
    usage: pd.DataFrame
    links: pd.DataFrame
    inputs: dict[str, Any]


def build_registry(cfg: Mapping[str, Any]) -> Registry:
    """Read the catalogs and structure manifest, link every entity, and audit prior use.

    .. code-block:: python

        registry = build_registry(cfg)
    """
    from dinoexplora_pilot.audit import sha256_file

    v1, c = v1_config(cfg), cfg["cohort"]
    paths = {k: Path(v) for k, v in c["catalogs"].items()}
    catalog = pd.read_pickle(paths["specimens"])
    spec = load_specimens(catalog, pd.read_csv(paths["xyz_manifest"]), v1["cohort"]["alphas_mrad"],
                          v1["cohort"]["recipe"])
    sim_columns = [f"sim_id_a{a}" for a in v1["cohort"]["alphas_mrad"]]
    legacy = {str(f["uuid"]): str(f["sample_id"]) for f in v1["labels"]["legacy"]["fixtures"]}
    rotation = pd.read_pickle(paths["orientations"])
    rotation = rotation.assign(uuid=rotation["uuid"].astype(str))
    orient = rotation[rotation["rotation_type"] != "unrotated"].copy()
    parents = spec.groupby("mat_id")["uuid"].apply(list)
    orient["composition"] = orient["atomic_numbers"].map(reduced_composition)
    orient["parent_uuid"] = orient["mat_id"].map(parents)

    entities = pd.concat([
        spec.assign(entity=spec["uuid"], kind="specimen", parent_uuid=spec["uuid"].map(lambda u: [u]),
                    rotation_type="unrotated", uvw="", aliases=[[*(s for s in r if isinstance(s, str)),
                                                                *([legacy[u]] if u in legacy else [])]
                                                               for u, r in zip(spec["uuid"], spec[sim_columns].values,
                                                                               strict=True)]),
        orient.assign(entity=orient["uuid"], kind="orientation", xyz_sha256=None, eligible=False,
                      uvw=orient["uvw"].map(lambda v: "" if not isinstance(v, list | tuple | np.ndarray)
                                            else ",".join(str(int(x)) for x in v)),
                      aliases=[[] for _ in range(len(orient))]),
    ], ignore_index=True)[["entity", "kind", "mat_id", "pretty_formula", "space_group_system", "composition",
                           "xyz_sha256", "parent_uuid", "aliases", "rotation_type", "uvw", "eligible"]]
    entities["parent_uuid"] = entities["parent_uuid"].map(lambda v: v if isinstance(v, list) else [])

    # One (entity, key, value) link per key value; parent and alias lists give one link per element.
    links = [entities[["entity", k]].rename(columns={k: "value"}).assign(key=k)
             for k in ("pretty_formula", "mat_id", "xyz_sha256", "composition")]
    links.append(entities[["entity", "parent_uuid"]].explode("parent_uuid").rename(columns={"parent_uuid": "value"})
                 .assign(key="parent_uuid"))
    links.append(entities[["entity", "aliases"]].explode("aliases").rename(columns={"aliases": "value"})
                 .assign(key="alias"))
    links = pd.concat(links, ignore_index=True).dropna(subset=["value"])
    links = links[links["key"].isin(c["family_keys"])].astype({"value": str})
    family = union_families(links, spec["uuid"].tolist())
    entities["family_id"] = entities["entity"].map(family)

    # Prior use is audited for every entity: specimen and orientation uuids and the nominal sim IDs of specimens.
    ids = {e: e for e in entities["entity"]} | {s: u for u, r in zip(spec["uuid"], spec[sim_columns].values,
                                                                     strict=True) for s in r if isinstance(s, str)}
    usage = [scan_usage(c["usage_roots"], int(c["usage_depth"]), ids)]
    dev_qa = load_dev_qa(v1["dev_qa"])
    usage.append(pd.DataFrame({"entity": list(dev_qa), "root": [f"dev_qa: {n}" for n in dev_qa.values()]}))
    usage = pd.concat(usage, ignore_index=True).drop_duplicates()
    usage["family_id"] = usage["entity"].map(family)
    v1_spec = pd.read_csv(Path(v1["stage1"]["frozen"]) / "specimens.csv")
    prior = pd.read_parquet(cfg["v1"]["prior_manifest"], columns=["uuid", "split"]).drop_duplicates()

    spec = spec.assign(family_id=spec["uuid"].map(family))
    spec = spec.merge(v1_spec[["uuid", "family_id", "split", "selected"]].rename(
        columns={"family_id": "v1_family_id", "split": "v1_split", "selected": "v1_selected"}), on="uuid", how="left")
    spec["prior_17_split"] = spec["uuid"].map(prior.groupby("uuid")["split"].apply(lambda s: ",".join(sorted(s))))
    inputs = {name: {"path": str(p), "sha256": sha256_file(p)} for name, p in paths.items()}
    inputs["v1_specimens"] = {"path": str(Path(v1["stage1"]["frozen"]) / "specimens.csv"),
                              "sha256": sha256_file(Path(v1["stage1"]["frozen"]) / "specimens.csv")}
    inputs["prior_17_manifest"] = {"path": cfg["v1"]["prior_manifest"], "sha256": sha256_file(cfg["v1"]["prior_manifest"])}
    return Registry(entities, spec, usage, links, inputs)


def family_table(cfg: Mapping[str, Any], registry: Registry) -> pd.DataFrame:
    """One row per family: stratum (crystal system of its keyed representative), members, V1 role, prior use and
    eligibility for a fresh holdout or the training expansion.

    .. code-block:: python

        families = family_table(cfg, registry)
    """
    c, spec, ent = cfg["cohort"], registry.specimens, registry.entities
    version, seed = c["version"], int(c["seed"])
    eligible = spec[spec["eligible"]]
    ranked = eligible.assign(rank=[keyed_rank(version, seed, "representative", u) for u in eligible["uuid"]])
    rep = ranked.sort_values("rank").drop_duplicates("family_id").set_index("family_id")
    g = spec.groupby("family_id")
    fam = pd.DataFrame({
        "specimens": g.size(),
        "orientations": ent[ent["kind"] == "orientation"].groupby("family_id").size(),
        "formulas": g["pretty_formula"].apply(lambda s: ",".join(sorted(set(s)))),
        "mat_ids": g["mat_id"].apply(lambda s: ",".join(sorted(set(s)))),
        "systems": g["space_group_system"].apply(lambda s: ",".join(sorted(set(s)))),
        "v1_split": g["v1_split"].apply(lambda s: ",".join(sorted(set(s.dropna())))),
        "dev_usage": registry.usage.groupby("family_id")["root"].apply(lambda s: "; ".join(sorted(set(s)))),
        "prior_17_split": g["prior_17_split"].apply(lambda s: ",".join(sorted(set(",".join(s.dropna()).split(",")) - {""}))),
    }).fillna({"orientations": 0, "dev_usage": ""})
    fam["orientations"] = fam["orientations"].astype(int)
    fam["representative"] = rep["uuid"]
    fam["stratum"] = rep["space_group_system"]
    fam["eligible"] = fam["representative"].notna()
    fam["v1_role"] = fam["v1_split"].map(V1_ROLES).fillna("")
    fam["fresh_eligible"] = fam["eligible"] & (fam["v1_role"] == "") & (fam["dev_usage"] == "")
    fam["expansion_eligible"] = fam["eligible"] & (fam["v1_role"] == "")
    fam["holdout_rank"] = [keyed_rank(version, seed, "holdout", f) for f in fam.index]
    fam["expansion_rank"] = [keyed_rank(version, seed, "train_expansion", f) for f in fam.index]
    return fam.reset_index().rename(columns={"index": "family_id"})


def assign_roles(cfg: Mapping[str, Any], families: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Freeze the V2 role of every family. Per crystal system: the first fresh-eligible families by holdout rank go to
    the final test, the next to fresh validation; then the first expansion-eligible remaining families by their own
    rank join the training set. V1 families keep their (development or retired) role.

    Returns the families with ``role`` and one row per system with available, assigned and missing counts.

    .. code-block:: python

        families, strata = assign_roles(cfg, family_table(cfg, registry))
    """
    want = {k: int(v) for k, v in cfg["cohort"]["per_system"].items()}
    fam = families.set_index("family_id").copy()
    fam["role"] = fam["v1_role"]
    strata = []
    for system in cfg["cohort"]["systems"]:
        here = fam[(fam["stratum"] == system)]
        fresh = here[here["fresh_eligible"]].sort_values("holdout_rank").index
        test = list(fresh[:want["fresh_test"]])
        val = list(fresh[want["fresh_test"]:want["fresh_test"] + want["fresh_validation"]])
        fam.loc[test, "role"], fam.loc[val, "role"] = "fresh_test", "fresh_validation"
        pool = here[here["expansion_eligible"] & ~here.index.isin(test + val)].sort_values("expansion_rank").index
        expansion = list(pool[:want["train_expansion"]])
        fam.loc[expansion, "role"] = "train_expansion"
        strata.append({"system": system, "families": len(here), "fresh_eligible": len(fresh),
                       "expansion_eligible": int(here["expansion_eligible"].sum()),
                       "v1_train": int((here["v1_role"] == "v1_train").sum()),
                       "v1_validation": int((here["v1_role"] == "v1_validation").sum()),
                       "v1_test_retired": int((here["v1_role"] == "v1_test_retired").sum()),
                       "fresh_test": len(test), "fresh_validation": len(val), "train_expansion": len(expansion),
                       **{f"{k}_missing": want[k] - n for k, n in (("fresh_test", len(test)),
                                                                  ("fresh_validation", len(val)),
                                                                  ("train_expansion", len(expansion)))}})
    unassigned = fam["role"] == ""
    fam.loc[unassigned & ~fam["eligible"], "role"] = "ineligible"
    fam.loc[unassigned & fam["eligible"] & (fam["dev_usage"] != ""), "role"] = "reserve_used"
    fam.loc[unassigned & fam["eligible"] & (fam["dev_usage"] == ""), "role"] = "reserve_fresh"
    return fam.reset_index(), pd.DataFrame(strata)


def role_intersections(registry: Registry, roles: pd.DataFrame) -> pd.DataFrame:
    """Key values shared between role groups, over every linked entity (specimens and orientations). All must be 0.

    .. code-block:: python

        assert role_intersections(registry, families)["shared"].sum() == 0
    """
    role_of = roles.set_index("family_id")["role"]
    links = registry.links.assign(family_id=registry.links["entity"].map(
        registry.entities.set_index("entity")["family_id"]))
    links["role"] = links["family_id"].map(role_of)
    groups = {g: links[links["role"].isin(r)] for g, r in ROLE_GROUPS.items()}
    rows = []
    for key in [*LINK_KEYS, "family_id"]:
        values = {g: set(t["family_id"]) if key == "family_id" else set(t.loc[t["key"] == key, "value"])
                  for g, t in groups.items()}
        for a, b in combinations(ROLE_GROUPS, 2):
            rows.append({"key": key, "groups": f"{a}/{b}", "shared": len(values[a] & values[b])})
    return pd.DataFrame(rows)


def split_digests(registry: Registry, roles: pd.DataFrame) -> dict[str, Any]:
    """Digests published before any new frame: the role of every family, each role's family list and the membership
    of every entity.

    .. code-block:: python

        split_digests(registry, families)["roles_sha256"]
    """
    table = roles[["family_id", "role"]].sort_values("family_id")
    members = registry.entities[["entity", "family_id"]].sort_values("entity")
    return {"roles_sha256": table_sha256(table), "members_sha256": table_sha256(members),
            "role_family_lists_sha256": {r: fingerprint(sorted(g["family_id"])) for r, g in roles.groupby("role")},
            "encoding": "UTF-8 CSV, header, LF, no index, sorted by the first column"}


# ---------------------------------------------------------------------------------------------------------------------
# Precision plan
# ---------------------------------------------------------------------------------------------------------------------


def v2_rng(purpose: str, seed: int) -> np.random.Generator:
    """A V2 keyed generator: PCG64 from SHA-256 of ``dinoexplora-v2:<purpose>:<seed>``.

    .. code-block:: python

        v2_rng("stage00-precision", 0).integers(0, 7, size=(2000, 7))
    """
    text = f"dinoexplora-v2:{purpose}:{int(seed)}"
    return np.random.default_rng(int.from_bytes(hashlib.sha256(text.encode()).digest()[:16], "little"))


def family_weights(n_families: int, draws: int, seed: int, purpose: str) -> np.ndarray:
    """Whole-family resample multiplicities ``(draws, n_families)``; each row sums to ``n_families``.

    .. code-block:: python

        w = family_weights(7, 2000, 0, "stage00-precision")
    """
    picks = v2_rng(purpose, seed).integers(0, n_families, size=(draws, n_families))
    return (picks[:, :, None] == np.arange(n_families)).sum(axis=1).astype(np.float64)


def precision_plan(cfg: Mapping[str, Any], evals: Mapping[tuple[str, str], Any], design: Mapping[str, int]
                   ) -> dict[str, Any]:
    """Precision of the two primary SSL contrasts achievable with fresh families, from V1 development-family variation.

    On the seven V1 validation families, pooled ranked AP and F1@0.5 of pretrained and of each arm/seed at matched
    update 250 are resampled over whole families (the same resamples for every model; seed differences averaged
    inside a resample). The bootstrap SD of the seed-mean difference is scaled by ``sqrt(7 / n)`` to ``n`` fresh
    families. MDE = (z_{1-alpha/2} + z_power) x SE is compared with the declared smallest useful gain.

    .. code-block:: python

        plan = precision_plan(cfg, evals, {"fresh_validation": 14, "fresh_test": 28})
    """
    from statistics import NormalDist

    p = cfg["planning"]
    draws, seed = int(p["bootstrap"]["draws"]), int(p["bootstrap"]["seed"])
    gain = float(p["smallest_useful_gain_ap"])
    z = NormalDist().inv_cdf(1 - p["power"]["alpha"] / 2) + NormalDist().inv_cdf(p["power"]["power"])
    seeds = [int(s) for s in p["ssl_seeds"]]
    models = {"pretrained": evals[("pretrained", "step0")]}
    models |= {f"{arm}_seed{s}": evals[(f"{arm}_seed{s}", "epoch005")] for arm in ("physical_fixed", "poisson_only")
               for s in seeds}
    families = sorted(models["pretrained"].frames["family_id"].unique())
    index = {f: i for i, f in enumerate(families)}
    weights = np.vstack([np.ones(len(families)), np.eye(len(families)),
                         family_weights(len(families), draws, seed, "stage00-precision")])
    ap, f1 = {}, {}
    for key, ev in models.items():
        frame_family = ev.frames.set_index("frame_id")["family_id"]
        event_family = ev.events["frame_id"].astype(str).map(frame_family).map(index).to_numpy()
        refs = ev.frames.groupby("family_id")["n_references"].sum().reindex(families).to_numpy(np.float64)
        ap[key] = LevelAP(ev.events["score"].to_numpy(), ev.events["tp"].to_numpy(), event_family, refs).ap(weights)
        counts = ev.frames.groupby("family_id")[["tp", "fp", "fn"]].sum().reindex(families).to_numpy(np.float64)
        pooled = weights @ counts
        f1[key] = 2 * pooled[:, 0] / (2 * pooled[:, 0] + pooled[:, 1] + pooled[:, 2])
    contrasts = {"physical - pretrained": [(f"physical_fixed_seed{s}", "pretrained") for s in seeds],
                 "physical - poisson": [(f"physical_fixed_seed{s}", f"poisson_only_seed{s}") for s in seeds]}
    n_fam = len(families)
    out = {"basis": {"families": families, "frames": len(models["pretrained"].frames),
                     "models": {k: f"{v.key} {v.milestone}" for k, v in models.items()}, "draws": draws,
                     "stream": f"dinoexplora-v2:stage00-precision:{seed}", "matched_update": 250,
                     "note": ("V1 contrasts use the 5-epoch affine probe at the content-free floor; a detector that "
                              "reads frame content may vary more between families. Stage 2 re-estimates this with "
                              "its chosen readout.")},
           "smallest_useful_gain_ap": gain, "mde_multiplier": z, "contrasts": {}}
    for name, pairs in contrasts.items():
        entry = {}
        for metric, values in (("ap", ap), ("f1", f1)):
            per_seed = np.stack([values[a] - values[b] for a, b in pairs])
            mean = per_seed.mean(axis=0)
            boot = mean[1 + n_fam:]
            sd = float(np.std(boot, ddof=1))
            low, high = (float(v) for v in np.percentile(boot, [2.5, 97.5]))
            projection = {}
            for label, n in (("development_7", n_fam), ("fresh_validation", design["fresh_validation"]),
                             ("fresh_test", design["fresh_test"])):
                se = sd * math.sqrt(n_fam / n) if n else float("nan")
                projection[label] = {"families": n, "se": se, "half_width_95": 1.959963984540054 * se, "mde": z * se}
                if metric == "ap":   # the smallest useful gain is declared in AP
                    projection[label]["resolves_smallest_gain"] = bool(z * se <= gain)
            entry[metric] = {"point_seed_mean": float(mean[0]), "per_seed": [float(v) for v in per_seed[:, 0]],
                             "bootstrap_sd": sd, "interval_95": [low, high],
                             "per_family": {f: float(mean[1 + i]) for i, f in enumerate(families)},
                             "projection": projection}
        out["contrasts"][name] = entry
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Budgets
# ---------------------------------------------------------------------------------------------------------------------


def generation_rates(stacks: pd.DataFrame) -> dict[str, float]:
    """Mean GPU seconds per new potential (incl. targets) and per propagated stack (incl. write), and stack bytes.

    .. code-block:: python

        generation_rates(pd.read_csv("pilot_stacks.csv"))
    """
    fresh = stacks[~stacks["cache_hit"].astype(bool)]
    potentials = fresh.drop_duplicates("potential_id")
    return {"potential_s": float((potentials["potential_s"] + potentials["targets_s"]).mean()),
            "stack_s": float((fresh["propagate_s"] + fresh["write_s"]).mean()),
            "stack_bytes": float(stacks["bytes"].median()), "potentials": len(potentials), "stacks": len(fresh)}


def scale_table(cfg: Mapping[str, Any]) -> pd.DataFrame:
    """Exposures, updates per epoch (with the tail) and epochs at each horizon for each training cohort.

    .. code-block:: python

        scale_table(cfg)   # 21 families -> 50 updates/epoch; 63 -> 148
    """
    p, rows = cfg["planning"], []
    for families in p["training_families"]:
        exposures = int(families) * int(p["exposures_per_family"])
        per_epoch, tail = math.ceil(exposures / p["batch"]), exposures % p["batch"]
        for horizon in p["horizons"]:
            rows.append({"families": int(families), "exposures": exposures, "batch": int(p["batch"]),
                         "updates_per_epoch": per_epoch, "tail": tail, "updates": int(horizon),
                         "epochs": horizon / per_epoch, "visits_per_exposure": horizon * p["batch"] / exposures})
    return pd.DataFrame(rows)


def stage_budgets(cfg: Mapping[str, Any], measured: Mapping[str, Any], design: Mapping[str, int]) -> pd.DataFrame:
    """Proposed cost per stage from measured V1 rates and declared assumptions, with what each stage reuses.

    ``measured`` holds ``generation`` (:func:`generation_rates`), ``label_s`` (CPU s per A7 frame), ``ssl_step_s``,
    ``feature_s``, ``input_s``, ``head_update_s``, ``scoring_s``, ``checkpoint_bytes``, ``snapshot_bytes`` and
    ``export_bytes_per_frame``; ``design`` the frozen family counts per role.

    .. code-block:: python

        budgets = stage_budgets(cfg, measured, {"train_expansion": 42, "fresh_validation": 14, "fresh_test": 28})
    """
    p, a, m, gen = cfg["planning"], cfg["planning"]["assumptions"], measured, measured["generation"]
    per_family = int(p["exposures_per_family"])
    rows = []

    def row(stage: str, item: str, quantity: float, unit: str, basis: str, cached: str = "") -> None:
        rows.append({"stage": stage, "item": item, "quantity": quantity, "unit": unit, "basis": basis,
                     "cached": cached})

    dev_frames = (21 + 7) * per_family
    row("0", "V1 audit, registry and plan", 0.25, "CPU-h", "one login-node process; no GPU", "all V1 evidence")
    row("1", "template, oracle and content controls on V1 train/validation", dev_frames * 4 * m["scoring_s"] / 3600
        + 0.25,
        "CPU-h", f"{dev_frames} frames x 4 scored maps x {m['scoring_s']:.4f} s + fixtures",
        "V1 clean stacks, vacuum probes, A7 cache, validation exports; no new simulation")
    encoders = 1 + 8
    features = encoders * dev_frames * (m["feature_s"] + m["input_s"]) / 3600
    fits = (2 * 6 + encoders) * 500 * m["head_update_s"] * a["decoder_head_factor"] / 3600
    row("2", "features (all layers) for pretrained + 8 V1 snapshots", features, "GPU-h",
        f"{encoders} x {dev_frames} frames x ({m['feature_s']:.5f} + {m['input_s']:.4f}) s",
        "pretrained weights, 8 V1 EMA snapshots (hashes in snapshots.csv), V1 labels")
    row("2", "detector fits (layer/decoder grid on pretrained, then 9 encoders)", fits, "GPU-h",
        f"(12 design + 9) fits x <=500 updates x {m['head_update_s']:.5f} s x decoder factor {a['decoder_head_factor']}")
    row("2", "feature cache (4 layers, float32)", encoders * dev_frames * 256 * 384 * a["layers_cached"] * 4 / 1e9, "GB",
        "frames x 256 tokens x 384 channels x layers x 4 B")
    row("2", "job overhead", a["job_overhead_hours"], "GPU-h", "assumption")
    e, v, t = design["train_expansion"], design["fresh_validation"], design["fresh_test"]
    fields = e * p["fields_per_training_family"] + v + t
    stacks = e * p["stacks_per_training_family"] + (v + t) * p["stacks_per_holdout_family"]
    row("3", "new fields (potentials): training quartets + holdout nominal", fields, "fields",
        f"{e} x {p['fields_per_training_family']} + {v + t} x 1")
    row("3", "new propagation stacks", stacks, "stacks",
        f"{e} x {p['stacks_per_training_family']} + {v + t} x {p['stacks_per_holdout_family']}")
    row("3", "generation GPU time", (fields * gen["potential_s"] + stacks * gen["stack_s"]) / 3600, "GPU-h",
        f"V1 generate_pilot means: {gen['potential_s']:.2f} s/potential incl. targets, {gen['stack_s']:.2f} s/stack "
        "incl. write (A100-SXM4); fresh-test stacks are generated sealed (no target read before the Stage 6 lock), as "
        "in V1",
        "21 V1 training quartets (archive) and 7 V1 validation stacks reused")
    row("3", "new stack storage", stacks * gen["stack_bytes"] / 1e9, "GB", f"{gen['stack_bytes']:.0f} B per stack")
    labelled = (e + v) * per_family
    row("3", "A7 labels: expansion (expanded-label comparison) + fresh validation", labelled * m["label_s"] / 3600,
        "CPU-h", f"{labelled} frames x {m['label_s']:.3f} s (V1 prepare_probes)", "2,100 V1 train/validation labels")
    row("3", "job overhead", 2 * a["job_overhead_hours"], "GPU-h", "assumption: smoke + main generation jobs")
    scale = scale_table(cfg)
    runs_total, snapshots = 0, 0
    # Each milestone: features of the head-fit (V1 train) and selection (V1 + fresh validation) frames, a 5-epoch
    # head fit, and CPU scoring of the selection frames.
    fit_frames, select_frames = 21 * per_family, (7 + v) * per_family
    step_s = float(a.get("ssl_step_s", m["ssl_step_s"]))
    wait_s = float(a.get("data_wait_s", 0.0))
    for r in scale.itertuples(index=False):
        runs = len(p["objectives"]) * len(p["views"]) * len(p["ssl_seeds"])
        reused = len(p["views"]) * len(p["ssl_seeds"]) if (r.families == 21 and r.updates == 500) else 0
        per_update = step_s * (1 + a["patch_cost_factor"]) / 2 + wait_s   # half global, half global + patch
        hours = (runs * r.updates * per_update - reused * r.updates * (step_s + wait_s)) / 3600
        milestones = 2 if r.updates <= 500 else 4
        evals = runs * milestones * ((fit_frames + select_frames) * (m["feature_s"] + m["input_s"])
                                     + 125 * m["head_update_s"] * a["decoder_head_factor"]) / 3600
        runs_total += runs - reused
        snapshots += runs * milestones
        row("5", f"{r.families} families / {r.updates} updates: {runs} runs ({reused} reusable from V1)",
            hours + evals, "GPU-h",
            f"{step_s:.3f} s/update, patch factor {a['patch_cost_factor']} on half the runs, "
            f"{wait_s:.3f} s wait per update, {milestones} milestone evaluations per run",
            "V1 global runs only if the complete training identity matches" if reused else "")
    row("5", "SSL checkpoints and snapshots", (runs_total * m["checkpoint_bytes"] + snapshots * m["snapshot_bytes"]) / 1e9,
        "GB", f"{runs_total} latest checkpoints + {snapshots} EMA snapshots (V1 file sizes)")
    row("5", "milestone scoring", snapshots * select_frames * m["scoring_s"] / 3600, "CPU-h",
        f"{snapshots} evaluations x {select_frames} V1 + fresh validation frames x {m['scoring_s']:.4f} s")
    row("5", "job overhead", 4 * a["job_overhead_hours"], "GPU-h", "assumption: one job per cell")
    models = 1 + len(p["objectives"]) * len(p["views"]) * len(p["ssl_seeds"])
    test_frames = t * per_family
    row("6", "A7 labels for the sealed fresh-test frames, after the lock", test_frames * m["label_s"] / 3600, "CPU-h",
        f"{test_frames} frames x {m['label_s']:.3f} s (V1 prepare_probes)", "fresh-test stacks generated in Stage 3")
    row("6", "features + scoring, clean and 1e6 low dose", models * 2 * test_frames * (m["feature_s"] + m["input_s"])
        / 3600, "GPU-h", f"{models} models x 2 regimes x {test_frames} frames")
    row("6", "CPU scoring and exports", models * 2 * test_frames * m["scoring_s"] / 3600, "CPU-h",
        f"{m['scoring_s']:.4f} s/frame")
    row("6", "evaluation exports", models * 2 * test_frames * m["export_bytes_per_frame"] / 1e9, "GB",
        f"{m['export_bytes_per_frame']:.0f} B/frame (V1 Parquet)")
    row("7", "review and >= 2,000-draw family bootstrap", 0.5, "CPU-h", "V1 Stage 8 ran in 114 s; weighted AP adds more")
    row("8", "live assessment notebook (few-hour preset)", a["stage8_a100_hours"], "GPU-h", "prompt target",
        "Stage 5 trainer, prepared data and detector protocol")
    return pd.DataFrame(rows)


def endpoints(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """The clean primary contrasts and metric definitions registered now for Stages 6-7.

    .. code-block:: python

        endpoints(cfg)["primary_contrasts"]
    """
    return {
        "primary_endpoint": ("pooled non-interpolated ranked AP at 2 px over all eligible post-NMS candidates (V1 "
                             "ranked-AP definition: per frame descending score, ties row then col, nearest unmatched "
                             "A7 center within 2 px, equal scores accumulated as one level, recall denominator = all "
                             "accepted references)"),
        "primary_contrasts": ["physical_patch - pretrained (total adaptation effect)",
                              "physical_patch - poisson_patch (physical-view benefit beyond Poisson-only SSL)"],
        "regime": "clean nominal, fresh final-test families (fresh_test role), frozen readout and selection lock",
        "secondary": ["F1@0.5 with V1 maximum-cardinality matching (V1 operating-point endpoint)", "precision",
                      "recall", "detected and reference counts", "false positives per frame",
                      "median matched distance", ("P@100 (ranked-matcher TP among each frame's first 100 candidates / "
                      "those candidates)"), "full PR curves",
                      ("validation-calibrated F1: threshold grid 0.05-0.95 step 0.05 fixed on fresh validation, "
                      "highest threshold on ties")],
        "secondary_regimes": [("low dose: one reproducible realization at 1e6 incident electrons/frame shared across "
                              "models, same clean target"), "held-out optics at matched dose if priced before the lock"],
        "controls": ["mean training heatmap of each model", ("wrong-frame map (fixed derangement at matched angle and "
                     "depth)"), ("calibrated vacuum-probe template (ranking transform; operating point calibrated on "
                     "validation)"), "256-offset counts"],
        "uncertainty": ("whole-family bootstrap, >= 2,000 draws, fixed seed, the same resamples for every model and "
                        "seed; pooled F1 from counts and pooled AP from ranked events with family multiplicities; "
                        "seed differences averaged inside each resample; 95% percentile intervals, simultaneous "
                        "97.5% (Bonferroni over the two primary contrasts) for an individual confirmatory claim"),
        "selection": ("each arm/seed milestone by highest clean validation micro-AP, then higher F1@0.5, then earlier "
                      "update; every candidate retained"),
        "smallest_useful_gain_ap": cfg["planning"]["smallest_useful_gain_ap"],
        "smallest_useful_gain_status": "planning value from the prompt; Iman may set another before Stage 6",
    }
