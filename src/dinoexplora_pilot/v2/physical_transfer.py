"""Run the paired physical-versus-noise experiment on the existing open development split."""

import argparse
import fcntl
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dinoexplora_pilot.audit import sha256_file
from dinoexplora_pilot.counting import dose_quantile
from dinoexplora_pilot.v2 import cohort, stage05_probe
from dinoexplora_pilot.v2 import physical_transfer_data as data
from dinoexplora_pilot.v2 import physical_transfer_eval as evaluation
from dinoexplora_pilot.v2 import physical_transfer_train as training
from dinoexplora_pilot.v2.common import DEFAULT_V2_CONFIG, fingerprint, load_v2_config, v2_roots, write_csv, write_json
from dinoexplora_pilot.v2.stage04 import write_npz
from dinoexplora_pilot.v2.stage05_plan import read, require, verified

ARMS = ("physical", "poisson_only")
PAIR_KEYS = ["ids_sha256", "signs_sha256", "doses_sha256", "mask_sha256"]


def archived_inputs(cfg, settings, roots):
    pinned = cfg["compare"]["short_schedule"]
    source = Path(cfg["paths"]["project"]) / pinned["snapshot"]
    require(sha256_file(source / "SHA256SUMS") == pinned["inventory_sha256"], "archived trajectory inventory changed")
    inputs = [("original", "pretrained", 0, "original", -1)]
    total = settings["updates"]
    for arm in ARMS:
        for seed in settings["seeds"]:
            run = f"core-f21-p21-u{total}-global_patch-{arm}-s{seed}"
            inputs.append((f"archived_{arm}_s{seed}", run, total, arm, seed))
    encoders = {}
    for name, run, update, arm, seed in inputs:
        result = read(verified(source, f"milestones/{run}/u{update:06d}/result.json"))
        require((result["run"], result["update"]) == (run, update), "archived checkpoint identity differs")
        encoders[name] = {
            "recipe": "original" if seed < 0 else "global_patch",
            "arm": arm,
            "seed": seed,
            "update": update,
            "encoder": result["encoder"],
            "state": result["encoder_state"],
            "run": run,
        }
    ref = roots.reports / "head_study" / settings["head_reference_job"] / "pretrained/linear_early/result.json"
    (anchor,) = (r for r in read(ref)["epochs"] if r["epoch"] == settings["head_epochs"])
    return source, encoders, anchor


def save_table(path, table):
    temp = path.with_suffix(".partial.parquet")
    table.to_parquet(temp, index=False)
    temp.replace(path)


def audit_training(source, out, train_root, old_specs, settings, roots):
    checks = []
    cols = [*PAIR_KEYS, "views_sha256", "realized_sha256", "lr", "last_layer_lr", "momentum", "teacher_temp"]
    for seed in settings["seeds"]:
        matched = {}
        for arm in ARMS:
            name = f"{arm}_s{seed}"
            current = pd.read_csv(train_root / name / "training.csv", float_precision="round_trip")
            previous = Path("training") / old_specs["archived_" + name]["run"] / "logs"
            initial = read(verified(source, str(previous.parent / "initial.json")))
            require(read(train_root / name / "initial.json") == initial, "SSL initialization differs from archive")
            paths = sorted((source / previous).glob("to*.csv"))
            past = pd.concat(
                [pd.read_csv(verified(source, str(previous / p.name)), float_precision="round_trip") for p in paths],
                ignore_index=True,
            )
            require(
                current["update"].tolist() == list(range(1, settings["updates"] + 1)) == (past.step + 1).tolist(),
                "incomplete matched training history",
            )
            pd.testing.assert_frame_equal(current[cols], past[cols], check_exact=True)
            matched[arm] = current[PAIR_KEYS]
            checks.append({"seed": seed, "arm": arm, "updates": len(current), "matches_archived_inputs_schedule": True})
        pd.testing.assert_frame_equal(matched[ARMS[0]], matched[ARMS[1]])
    write_csv(out / "training_pair_checks.csv", pd.DataFrame(checks), roots)


def execute(config, run_id, out, cfg, roots):
    settings = cfg["physical_transfer"]
    v1 = cohort.v1_config(cfg)
    device = torch.device("cuda")
    require(
        torch.cuda.is_available() and torch.cuda.get_device_name() == cfg["ssl_v2"]["gpu_name"],
        "run inside the project A100 40 GB allocation",
    )
    source, old_specs, anchor = archived_inputs(cfg, settings, roots)
    protocol = verified(cfg["data_plan"]["stage2_verified"], "readout_protocol.json")
    plan = {
        "settings": settings,
        "patch_recipe": cfg["ssl_v2"]["patch"],
        "v1_config": cfg["v1"]["config_sha256"],
        "archived_encoders": old_specs,
        "reference_head": anchor,
        "readout": sha256_file(protocol),
        "source_inventory": cfg["compare"]["short_schedule"]["inventory_sha256"],
        "local_pair": "field 0 nominal to field 0 defocus, or two independent nominal count draws",
        "endpoint": "mean physical AP at 2 px, fixed 500 updates",
        "condition_weights": data.PHYSICAL_WEIGHTS,
        "dose": dose_quantile(*map(float, v1["views"]["dose_range"]), settings["eval_dose_quantile"]),
        "files": {p.name: sha256_file(p) for p in Path(__file__).parent.glob("physical_transfer*.py")},
    }
    plan_file = out / "plan.json"
    if plan_file.exists():
        require(fingerprint(plan) == fingerprint(read(plan_file)), "saved experiment differs from current code or plan")
    else:
        write_json(plan_file, plan, roots)
    identity = fingerprint(plan)
    train, dev = data.manifests(v1)
    auxiliary = data.auxiliary_manifest(v1, train)
    print(f"Verified {len(auxiliary)} same-field training views. Preparing development challenges.", flush=True)
    data_root = roots.guard(roots.data / "physical_transfer" / run_id)
    challenge = data.generate_challenge(v1, dev, data_root / "stacks")
    inputs_file = out / "physical_inputs.json"
    inputs = {
        name: fingerprint(
            frame.sort_values(["logical_id", "role"])[
                ["logical_id", "role", "field_sha256", "targets_sha256", "file_sha256"]
            ].values.tolist()
        )
        for name, frame in (("training_pairs", auxiliary), ("development_views", challenge))
    }
    if inputs_file.exists():
        require(read(inputs_file) == inputs, "physical inputs changed since the original run")
    else:
        save_table(out / "same_field_training_pairs.parquet", auxiliary)
        save_table(out / "development_challenge.parquet", challenge)
        write_json(inputs_file, inputs, roots)
    train_root = roots.guard(roots.runs / "physical_transfer" / run_id)
    specs = dict(old_specs)
    for seed in settings["seeds"]:
        for arm in ARMS:
            name = f"{arm}_s{seed}"
            snapshots = training.train_arm(
                cfg, v1, train, auxiliary, arm, seed, train_root / name, roots, identity, device
            )
            for index, snap in snapshots.items():
                specs[f"early_{name}_u{index}"] = {
                    "recipe": "early_global_patch",
                    "arm": arm,
                    "seed": seed,
                    "update": int(index),
                    "encoder": snap,
                    "state": snap["state_sha256"],
                }
    audit_training(source, out, train_root, old_specs, settings, roots)
    write_json(out / "encoders.json", specs, roots)
    run, start = stage05_probe.prepare(config, device, protocol, {}, lambda *a, **kw: None)
    require(run.identities() == read(verified(source, "plan.json"))["probe_inputs"], "head inputs changed")
    with np.load(verified(source, "family_weights.npz")) as old:
        require(
            np.array_equal(old["families"], run.families) and np.array_equal(old["weights"], run.weights),
            "different development family draws",
        )
    write_npz(out / "family_weights.npz", {"families": run.families, "weights": run.weights}, roots)
    ids = run.frames["validation"].frame_id.tolist()
    require(set(ids) == set(dev.logical_id), "head study development frames differ")
    dev = dev.set_index("logical_id", drop=False).loc[ids].reset_index(drop=True)
    require(dev.family_id.tolist() == run.frames["validation"].family_id.tolist(), "development families changed")
    nominal_refs = {r.view_id: run.ctx.references[r.logical_id] for r in dev.itertuples()}
    conditions = {"clean": (dev, run.images["validation"], nominal_refs)}
    physical_refs = data.challenge_labels(
        challenge, data_root / "labels", run.ctx.inputs.edges, min(12, int(os.environ.get("SLURM_CPUS_PER_TASK", "1")))
    )
    for name in ("nominal_counted", *data.PHYSICAL_WEIGHTS):
        rows = (
            dev
            if name == "nominal_counted"
            else challenge[challenge.role == name].set_index("logical_id", drop=False).loc[ids].reset_index(drop=True)
        )
        images = data.evaluation_images(rows, name, plan["dose"], settings["eval_count_seed"], run.stacks)
        conditions[name] = (rows, images, nominal_refs if name == "nominal_counted" else physical_refs)
    for name, spec in specs.items():
        evaluation.evaluate(run, start, spec, conditions, out / "evaluation" / name, identity, settings, anchor)
    evaluation.summarize(specs, out, roots, settings)
    print((out / "REPORT.md").read_text(), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_V2_CONFIG)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    require(re.fullmatch(r"job_[0-9]+", args.run_id), "expected job_<numeric ID>")
    cfg = load_v2_config(args.config)
    roots = v2_roots(cfg)
    out = roots.guard(roots.reports / "physical_transfer" / args.run_id)
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(args.config, args.run_id, out, cfg, roots)


if __name__ == "__main__":
    main()
