"""Add a registered early-block learning signal to the archived global and masked-patch recipe."""

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from dinoexplora_pilot import pilot, ssl
from dinoexplora_pilot.audit import sha256_file
from dinoexplora_pilot.probe import tensor_sha256
from dinoexplora_pilot.v2 import patch
from dinoexplora_pilot.v2.common import write_csv, write_json
from dinoexplora_pilot.v2.loader import passthrough
from dinoexplora_pilot.v2.physical_transfer_data import PairDataset
from dinoexplora_pilot.v2.stage05_plan import read, require
from dinoexplora_pilot.views import QuartetSampler, StackCache, encoder_inputs


def early_tokens(model, images, block):
    """DINO's normalized intermediate patch output, stopping after the block the head reads."""
    tokens, (h, w) = model.prepare_tokens_with_masks(images)
    for layer in model.blocks[: block + 1]:
        tokens = layer(tokens, model.rope_embed(H=h, W=w))
    return model.norm(tokens[:, model.n_storage_tokens + 1 :])


def coordinate_loss(student, teacher, eligible, specimens, temperature):
    """Retrieve the same patch within an image and the correct specimen at a fixed detector coordinate."""
    s, t = F.normalize(student.float(), dim=-1), F.normalize(teacher.detach().float(), dim=-1)
    batch, positions, _ = s.shape
    within = (s @ t.transpose(1, 2)) / temperature
    within = within.masked_fill(~eligible[:, None, :], -torch.inf)[eligible]
    coords = torch.arange(positions, device=s.device).expand(batch, -1)[eligible]

    same_specimen = specimens[:, None] == specimens[None, :]
    allowed = ~same_specimen | torch.eye(batch, device=s.device, dtype=torch.bool)
    across = torch.einsum("bpc,kpc->pbk", s, t) / temperature
    across = across.masked_fill(~(eligible.T[:, None, :] & allowed), -torch.inf)[eligible.T]
    subjects = torch.arange(batch, device=s.device).expand(positions, -1)[eligible.T]
    loss = (F.cross_entropy(within, coords) + F.cross_entropy(across, subjects)) / 2
    return loss, (within.argmax(-1) == coords).float().mean(), (across.argmax(-1) == subjects).float().mean()


def step(trainer, batch, local_image, settings):
    encoder_inputs(batch)
    ssl.koleo_pools(batch)
    masks = trainer.masker.batch(batch)
    values = trainer.values()
    x = batch.x.to(trainer.device)
    trainer.optimizer.zero_grad(set_to_none=True)
    base, terms = patch.v2_losses(trainer.model, x, values["teacher_temp"], trainer.precision, masks, trainer.patch)
    base.backward()  # Release final-block activations before the extra early-block forward.
    global_loss, patch_loss = terms["global"].detach(), terms["patch"].detach()
    del terms
    nominal = batch.views[batch.views.slot == 0]
    eligible = torch.as_tensor(
        np.stack([patch.eligible_patches(a) for a in nominal.semiangle_effective_mrad]), device=x.device
    )
    specimens = torch.as_tensor(pd.factorize(nominal.uuid)[0], device=x.device)
    with ssl.precision_scope(trainer.precision, x.device.type):
        with torch.no_grad():
            teacher = early_tokens(trainer.model.teacher["backbone"], x[0], settings["block"])
        student = early_tokens(trainer.model.student["backbone"], local_image.to(x.device), settings["block"])
    with ssl.precision_scope("fp32", x.device.type):
        local, location_acc, specimen_acc = coordinate_loss(
            student, teacher, eligible, specimens, settings["local_temperature"]
        )
    (settings["local_weight"] * local).backward()
    norms = {
        f"{name}_grad_norm": torch.nn.utils.clip_grad_norm_(module.parameters(), trainer.clip_grad)
        for name, module in trainer.model.student.items()
    }
    scalars = {
        "global_loss": global_loss,
        "patch_loss": patch_loss,
        "local_loss": local,
        "loss": base.detach() + settings["local_weight"] * local.detach(),
        "location_accuracy": location_acc,
        "specimen_accuracy": specimen_acc,
        **norms,
    }
    metrics = dict(zip(scalars, torch.stack([v.detach().float() for v in scalars.values()]).tolist(), strict=True))
    require(all(np.isfinite(v) for v in metrics.values()), f"nonfinite SSL update {trainer.update_index}: {metrics}")
    for group in trainer.optimizer.param_groups:
        group["lr"] = values["last_layer_lr"] if group["is_last_layer"] else values["lr"]
    trainer.optimizer.step()
    trainer.model.update_teacher(values["momentum"])
    trainer.update_index += 1
    return {"update": trainer.update_index, **metrics, **values, **pilot.batch_digests(batch), **masks.summary()}


def train_arm(cfg, v1, training, auxiliary, arm, seed, directory, roots, identity, device):
    settings = cfg["physical_transfer"]
    total, milestones = settings["updates"], settings["milestones"]
    directory.mkdir(parents=True, exist_ok=True)
    record = directory / "snapshots.json"
    if record.exists():
        snapshots = read(record)
        require(set(snapshots) == {str(u) for u in milestones}, "incomplete snapshots")
        for snap in snapshots.values():
            require(sha256_file(snap["path"]) == snap["file_sha256"], "corrupt SSL snapshot")
        return snapshots
    batch_size = int(pilot.settings(v1).batch)
    sampler = QuartetSampler(
        training,
        "physical_fixed" if arm == "physical" else "poisson_only",
        seed,
        batch_size,
        v1["views"]["dose_range"],
        StackCache(int(float(v1["views"]["cache_bytes"]))),
    )
    config_patch = patch.patch_settings(cfg["ssl_v2"]["patch"])
    trainer = patch.new_trainer(
        v1,
        seed,
        ssl.build_schedules(v1["model"], total, batch_size),
        device,
        pilot.settings(v1).precision if device.type == "cuda" else "fp32",
        config_patch,
        patch.PatchMasker(sampler.logical_ids, seed, config_patch.mask_ratio),
    )
    initial = {name: tensor_sha256(module) for name, module in trainer.model.student.items()}
    write_json(directory / "initial.json", initial, roots)
    checkpoint = directory / "recovery.pt"
    history, snapshots = [], {}
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        require(
            state["identity"] == identity and (state["arm"], state["seed"]) == (arm, seed), "changed recovery inputs"
        )
        trainer.model.load_state_dict(state["model"])
        trainer.optimizer.load_state_dict(state["optimizer"])
        history, snapshots = state["history"], state["snapshots"]
        trainer.update_index = len(history)
        torch.set_rng_state(state["rng"]["torch"])
        if device.type == "cuda":
            torch.cuda.set_rng_state_all(state["rng"]["cuda"])
        del state
    loader = torch.utils.data.DataLoader(
        PairDataset(sampler, auxiliary if arm == "physical" else None, total),
        batch_size=None,
        sampler=range(trainer.update_index, total),
        num_workers=cfg["ssl_v2"]["pilot"]["workers"],
        prefetch_factor=1 if cfg["ssl_v2"]["pilot"]["workers"] else None,
        generator=torch.Generator().manual_seed(seed),
        collate_fn=passthrough,
    )
    for batch, local in loader:
        history.append(step(trainer, batch, local, settings))
        u = trainer.update_index
        if u in milestones:
            snapshots[str(u)] = pilot.save_snapshot(
                directory / f"encoder_{u}.pt",
                trainer.model.teacher["backbone"],
                {"arm": arm, "seed": seed, "updates": u, "identity": identity},
            )
        if u % cfg["compare"]["recovery_every"] == 0 or u == total:
            write_csv(directory / "training.csv", pd.DataFrame(history), roots)
            pilot.save_atomic(
                {
                    "identity": identity,
                    "arm": arm,
                    "seed": seed,
                    "model": trainer.model.state_dict(),
                    "optimizer": trainer.optimizer.state_dict(),
                    "rng": pilot.rng_states(),
                    "history": history,
                    "snapshots": snapshots,
                },
                checkpoint,
            )
            print(f"SSL {arm}, seed {seed}, update {u}/{total}, local loss {history[-1]['local_loss']:.4f}", flush=True)
    require(len(history) == total and set(snapshots) == {str(u) for u in milestones}, "incomplete SSL trajectory")
    write_json(record, snapshots, roots)
    return snapshots
