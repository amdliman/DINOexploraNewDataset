"""Matched archive training views and separately simulated physical challenges on the seven open materials."""

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dinoexplora_pilot.audit import sha256_file
from dinoexplora_pilot.generate import (
    GenerationPlan,
    archive_stacks,
    file_facts,
    generate_group,
    load_catalog,
    load_specimen,
    view_rows,
)
from dinoexplora_pilot.labels import LabelCache, cache_path, view_key
from dinoexplora_pilot.physics import Geometry, select_gpu
from dinoexplora_pilot.pilot_data import condition_specs
from dinoexplora_pilot.v2.patch import key_rng
from dinoexplora_pilot.v2.stage03_bulk import fill_labels
from dinoexplora_pilot.v2.stage05_plan import read, require
from dinoexplora_pilot.views import preprocess, realize_view, stream_rng

DEFOCUS = ("defocus_p_B", "defocus_m_C")
# Signs share one third of the primary endpoint. The other two optical roles each contribute one third.
PHYSICAL_WEIGHTS = {DEFOCUS[0]: 1 / 6, DEFOCUS[1]: 1 / 6, "astig_D": 1 / 3, "alpha105_E": 1 / 3}


def manifests(v1):
    path = Path(v1["paths"]["pilot"]) / v1["generation"]["pilot"]["root_name"] / "manifest.parquet"
    require(sha256_file(path) == v1["views"]["clean_manifest_sha256"], "changed Stage 3 input manifest")
    data = pd.read_parquet(path, filters=[("split", "in", ["train", "validation"])])
    train = data[data.split == "train"].copy()
    dev = data[data.split == "validation"].sort_values("logical_id").reset_index(drop=True)
    require(train.family_id.nunique() == 21 and train.logical_id.nunique() == 1575, "training cohort differs")
    require(dev.family_id.nunique() == 7 and len(dev) == dev.logical_id.nunique() == 525, "development cohort differs")
    require(set(train.family_id).isdisjoint(dev.family_id) and dev.role.eq("baseline").all(), "unexpected split")
    return train, dev


def stack_rows(stack, specimen):
    rows = view_rows(stack, specimen, file_facts(Path(stack["path"]), Geometry()), Geometry())
    require(all(r["pairing"] == "ok" for r in rows), f"unverified geometry or target for {stack['path']}")
    return rows


def auxiliary_manifest(v1, training):
    """One auxiliary view per sign on the exact nominal atomic field. These are outside the four global slots."""
    path = Path(v1["sources"]["archive_manifest"])
    metadata = training.drop_duplicates("uuid").set_index("uuid")
    stacks = archive_stacks(
        read(path),
        path.parent,
        sorted(metadata.index),
        v1["cohort"]["alphas_mrad"],
        [("audit", 0, sign) for sign in DEFOCUS],
        v1["quartet"]["rho"],
        v1["quartet"]["draw_id"],
    )
    aux = pd.DataFrame([r for st in stacks for r in stack_rows(st, metadata.loc[st["uuid"]])])
    verify_pairs(training, aux)
    return aux


def verify_pairs(training, aux):
    base = training[training.role.eq("baseline")].set_index("logical_id", verify_integrity=True).sort_index()
    keys = [
        "field_sha256",
        "targets_sha256",
        "pool_id",
        "family_id",
        "depth_index",
        "semiangle_effective_mrad",
        "q_step_inv_A",
        "q0_row",
        "q0_col",
        "orientation",
        "probe_position_A",
    ]
    require(set(aux.role) == set(DEFOCUS), "missing defocus sign")
    for sign, g in aux.groupby("role"):
        other = g.set_index("logical_id", verify_integrity=True).sort_index()
        pd.testing.assert_frame_equal(base[keys], other[keys], check_dtype=False, obj=f"same-field pair {sign}")
        require(other.pairing.eq("ok").all() and other.split.eq("train").all(), "invalid local training pairs")


def generate_challenge(v1, dev, folder, backend="gpu"):
    """Use the V1 generator and calibrated geometry on the open development specimens. Nominal frames already exist."""
    geo = Geometry()
    src = v1["sources"]
    specs, _ = condition_specs(v1, read(src["archive_manifest"]))
    device_name = select_gpu() if backend == "gpu" else "cpu"
    plan = GenerationPlan(folder, specs, geo, v1["generation"]["master_seed"], backend, device_name)
    catalog, xyz = load_catalog(src["catalog"]), pd.read_csv(src["xyz_manifest"])
    rows = []
    for uuid, part in dev.groupby("uuid", sort=True):
        specimen = load_specimen(catalog, xyz, Path(v1["paths"]["xyz"]), uuid, geo)
        require(part.xyz_sha256.eq(specimen.xyz_sha256).all(), f"changed structure {uuid}")
        matrix = {1: list(DEFOCUS), 2: ["astig_D"], 3: ["alpha105_E"]}
        stacks = generate_group(
            plan,
            specimen,
            v1["quartet"]["draw_id"],
            v1["quartet"]["rho"],
            sorted(part.nominal_alpha_mrad.unique().tolist()),
            matrix,
        )
        for st in stacks:
            rows.extend(stack_rows(st | {"slot": str(st["field"])}, part.iloc[0]))
    challenge = pd.DataFrame(rows)
    require(set(challenge.role) == set(PHYSICAL_WEIGHTS), "incomplete optical challenge")
    nominal = dev.set_index("logical_id", verify_integrity=True).sort_index()
    geometry = ["pool_id", "family_id", "depth_index", "q0_row", "q0_col", "q_step_inv_A", "probe_position_A"]
    for condition, g in challenge.groupby("role"):
        aligned = g.set_index("logical_id", verify_integrity=True).sort_index()
        pd.testing.assert_frame_equal(nominal[geometry], aligned[geometry], check_dtype=False)
        require(
            (aligned.field_sha256 != nominal.field_sha256).all(), "physical challenge reused a nominal atomic field"
        )
        ratio = 1.05 if condition == "alpha105_E" else 1.0
        np.testing.assert_allclose(aligned.semiangle_effective_mrad, nominal.semiangle_effective_mrad * ratio)
        require(len(g) == len(dev) and set(g.logical_id) == set(dev.logical_id), f"unmatched exposures for {condition}")
    return challenge


class PairDataset(torch.utils.data.Dataset):
    def __init__(self, sampler, auxiliary, steps):
        self.sampler, self.steps = sampler, steps
        self.lookup = auxiliary.set_index(["logical_id", "role"]).to_dict("index") if auxiliary is not None else {}

    def __len__(self):
        return self.steps

    def __getitem__(self, step):
        batch = self.sampler.batch(step)
        # Teacher always sees slot 0. The local student has slot 1's dose and an independent count draw.
        if self.sampler.arm == "poisson_only":
            return batch, batch.x[1]
        student = []
        for row in batch.views[batch.views.slot == 1].itertuples():
            view = self.lookup[row.logical_id, row.sign]
            plane, probe_sum = self.sampler.cache.plane(view)
            # The same count stream as the matched Poisson arm's slot 1.
            rng = stream_rng("counts", self.sampler.seed, 0, row.epoch, row.occurrence, row.logical_id, 1)
            student.append(realize_view(plane, probe_sum, row.dose, rng)[0])
        return batch, torch.stack(student)


def challenge_labels(challenge, folder, edges, workers):
    from dinoexplora_pilot.stage06 import reference_table

    path = cache_path(folder)
    fill_labels(challenge.assign(alpha_eff=np.nan), path, workers)
    with LabelCache.open(path, read_only=True) as store:
        result = {}
        for view in challenge.to_dict("records"):
            labels = store.get(view_key(view))
            require(labels is not None, f"missing physical label {view['view_id']}")
            result[view["view_id"]] = reference_table(labels, edges)
    return result


def evaluation_images(rows, condition, dose, seed, cache):
    images = []
    for view in rows.to_dict("records"):
        plane, probe_sum = cache.plane(view)
        if condition == "clean":
            x = preprocess(torch.from_numpy(plane))
        else:
            rng = key_rng("physical-transfer-evaluation", seed, condition, view["logical_id"])
            x = realize_view(plane, probe_sum, dose, rng)[0]
        images.append(x)
    return torch.stack(images)
