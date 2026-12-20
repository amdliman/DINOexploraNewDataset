"""V4 SSL trajectories with checkpointed, hash-guarded resume.

Per SSL seed five trajectories give the four arms (eight logical trajectories in all):

- ``trunk13``: M1 settings for updates 1-700 (Gram is not active yet, so this is also M3's state);
- ``M1`` and ``M3``: fork from the identical update-700 state (model, EMA, optimizer, Gram anchor, sampler cursor,
  RNG) and run updates 701-1000 with and without ``2 x L_Gram``;
- ``M2`` (patch projection frozen) and ``M4`` (four Poisson copies): updates 1-1000.

Every trajectory takes the frozen EMA snapshot at update 300 as its Gram anchor. A checkpoint holds student, EMA
teacher, optimizer, anchor, update number, sample cursor (separate from the update number: a skipped non-finite
update consumes a batch), RNG states, the metric history and the identity hash; resume refuses another identity.

.. code-block:: python

    for spec in plan(cfg):
        train_trajectory(ctx, spec)
"""

import copy
import json
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from dinoexplora_pilot.v4.common import (
    V4Error,
    WalltimeStop,
    fingerprint,
    log,
    require,
    torch_save,
    write_json,
    write_parquet,
)
from dinoexplora_pilot.v4.model import (
    build_model,
    build_optimizer,
    change_audit,
    component_gradients,
    feature_drift,
    gradient_audit,
    membership_audit,
    permute_views,
    set_learning_rates,
    tensor_digest,
    v4_losses,
)
from dinoexplora_pilot.v4.sampler import StreamDataset, V4Sampler, normalize, schedule_balance, verify_batch

CODE = ("v4/model.py", "v4/sampler.py", "v4/train.py", "ssl.py", "v2/patch.py", "lora.py", "backbone.py", "views.py",
        "counting.py")


@dataclass(frozen=True)
class Spec:
    """One SSL trajectory.

    .. code-block:: python

        Spec("M2", "M2", 0, "init", 1000)
    """

    name: str
    arm: str
    seed: int
    start: str
    stop: int

    @property
    def key(self) -> str:
        """Ledger key, e.g. ``ssl/s0/M2``."""
        return f"ssl/s{self.seed}/{self.name}"


def plan(cfg: Mapping[str, Any]) -> list[Spec]:
    """The trajectories in execution order (trunk before its two tails).

    .. code-block:: python

        [s.key for s in plan(cfg)]
    """
    ssl = cfg["ssl"]
    require(int(ssl["fork_after"]) == int(ssl["gram_from"]) > int(ssl["gram_snapshot"]) > 0,
            "the M1/M3 fork must sit where Gram starts, after the snapshot")
    out = []
    for seed in ssl["seeds"]:
        out += [Spec("trunk13", "M1", seed, "init", int(ssl["fork_after"])),
                Spec("M1", "M1", seed, "fork", int(ssl["updates"])), Spec("M3", "M3", seed, "fork", int(ssl["updates"])),
                Spec("M2", "M2", seed, "init", int(ssl["updates"])), Spec("M4", "M4", seed, "init", int(ssl["updates"]))]
    return out


def encoder_names(cfg: Mapping[str, Any]) -> list[str]:
    """``M0`` and ``M{k}_s{seed}`` for every trained arm and seed (nine in production).

    .. code-block:: python

        encoder_names(cfg)
    """
    return ["M0"] + [f"{arm}_s{seed}" for arm in cfg["ssl"]["arms"] for seed in cfg["ssl"]["seeds"]]


def state_digest(model: torch.nn.Module, optimizer: torch.optim.Optimizer, anchor: torch.nn.Module | None,
                 update_index: int, cursor: int) -> str:
    """Digest of everything a fork must share: student, teacher, optimizer moments, anchor, clock and cursor.

    .. code-block:: python

        state_digest(model, optimizer, anchor, 700, 700)
    """
    opt = {f"{i}.{k}": v for i, s in optimizer.state_dict()["state"].items() for k, v in s.items()
           if torch.is_tensor(v)}
    parts = [tensor_digest(model.student.state_dict()), tensor_digest(model.teacher.state_dict()),
             tensor_digest(opt), tensor_digest(anchor.state_dict()) if anchor is not None else "", str(update_index),
             str(cursor)]
    return fingerprint(parts)


class V4Trainer:
    """One update: forward, optional component-gradient audit, backward, per-module clipping, finite check, AdamW with
    group LR scales, post-step EMA and the clock.

    .. code-block:: python

        trainer = V4Trainer(model, optimizer, schedules, cfg, v1, arm, device, pretrained)
        applied, metrics = trainer.step(batch, audit=True)
    """

    def __init__(self, model: torch.nn.Module, optimizer: torch.optim.Optimizer, schedules: Mapping[str, np.ndarray],
                 cfg: Mapping[str, Any], v1: Mapping[str, Any], arm: Mapping[str, Any], device: torch.device,
                 pretrained: torch.nn.Module) -> None:
        from dinoexplora_pilot.v2.patch import PatchSettings

        ssl = cfg["ssl"]
        self.model, self.optimizer, self.schedules = model, optimizer, dict(schedules)
        self.arm, self.device, self.pretrained = dict(arm), device, pretrained
        self.precision = str(ssl["precision"])
        self.clip = float(v1["model"]["optim"]["clip_grad"])
        self.gram_from, self.gram_weight = int(ssl["gram_from"]), float(ssl["gram_weight"])
        self.ibot_weight = float(ssl["ibot_weight"])
        self.patch = PatchSettings(self.ibot_weight, float(ssl["mask_ratio"]), dict(ssl["patch_head"]),
                                   float(v1["model"]["ssl"]["student_temp"]))
        self.update_index, self.cursor, self.skipped = 0, 0, 0
        self.anchor: torch.nn.Module | None = None
        self.backbone_params = [p for p in model.student["backbone"].parameters() if p.requires_grad]

    def gram_active(self) -> bool:
        """Gram enters the loss in updates ``gram_from + 1`` ... (0-based index >= gram_from) of Gram arms."""
        return bool(self.arm["gram"]) and self.update_index >= self.gram_from

    def step(self, batch: Any, audit: bool, audit_x: torch.Tensor | None = None) -> tuple[bool, dict[str, Any]]:
        """One attempted update; a non-finite value skips it (no model, optimizer or clock change).

        .. code-block:: python

            applied, metrics = trainer.step(batch, audit=False)
        """
        x = normalize(batch.window.to(self.device, non_blocking=True))
        xp, _ = permute_views(x, batch.pairs)
        values = {k: float(self.schedules[k][self.update_index]) for k in ("lr", "last_layer_lr", "teacher_temp",
                                                                           "momentum")}
        active = self.gram_active()
        self.optimizer.zero_grad(set_to_none=True)
        total, terms = v4_losses(self.model, xp, batch.masked, batch.masks, values["teacher_temp"], self.precision,
                                 self.patch, self.ibot_weight, self.anchor, self.gram_weight, active)
        metrics: dict[str, Any] = {}
        if audit:
            weights = {"dino": 1.0, "koleo": 1.0, "ibot": self.ibot_weight} | ({"gram": self.gram_weight}
                                                                               if active else {})
            metrics |= component_gradients(terms, self.backbone_params, weights)
        total.backward()
        norms = {f"{name}_grad_norm": torch.nn.utils.clip_grad_norm_(module.parameters(), self.clip)
                 for name, module in self.model.student.items()}
        keys = ["total", "dino", "dino_global", "dino_local", "koleo_0", "koleo_1", "koleo", "ibot",
                "ibot_masked_tokens", "gram", "gram_drift"]
        scalars = {k: terms[k] for k in keys if k in terms} | norms
        scalars |= {f"pair_ce_{i}": terms["pair_ce"][i] for i in range(6)}
        host = torch.stack([v.detach().float() for v in scalars.values()]).tolist()
        metrics |= dict(zip(scalars, host, strict=True))
        bad = [k for k, v in metrics.items() if not np.isfinite(v)]
        metrics |= {"update_index": self.update_index, "cursor": batch.cursor, "gram_active": active,
                    "non_finite": ",".join(bad), **values}
        if audit and audit_x is not None:
            metrics["drift_teacher_vs_pretrained"] = feature_drift(self.model.teacher["backbone"], self.pretrained,
                                                                   audit_x, self.precision)
        if bad:
            self.optimizer.zero_grad(set_to_none=True)
            return False, metrics
        metrics |= {f"lr_{k}": v for k, v in set_learning_rates(self.optimizer, values["lr"],
                                                                values["last_layer_lr"]).items()}
        self.optimizer.step()
        self.model.update_teacher(values["momentum"])
        self.update_index += 1
        return True, metrics


def _identity(ctx: Any, spec: Spec) -> str:
    from dinoexplora_pilot.v4.common import code_digest

    sci = ctx.cfg
    return fingerprint({"spec": asdict(spec), "ssl": sci["ssl"], "arm": sci["ssl"]["arms"][spec.arm],
                        "v1_model": ctx.v1["model"], "backbone": ctx.v1["backbone"]["weights_sha256"],
                        "views": ctx.views_digest, "code": code_digest(CODE)})


def _checkpoint(path: Path, ctx: Any, identity: str, trainer: V4Trainer, history: list[dict[str, Any]],
                extra: Mapping[str, Any]) -> str:
    digest = state_digest(trainer.model, trainer.optimizer, trainer.anchor, trainer.update_index, trainer.cursor)
    payload = {"identity": identity, "update_index": trainer.update_index, "cursor": trainer.cursor,
               "skipped": trainer.skipped, "student": trainer.model.student.state_dict(),
               "teacher": trainer.model.teacher.state_dict(), "optimizer": trainer.optimizer.state_dict(),
               "anchor": trainer.anchor.state_dict() if trainer.anchor is not None else None,
               "rng": {"torch": torch.get_rng_state(), "numpy": np.random.get_state(),
                       "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []},
               "history": history, "state_digest": digest, **extra}
    torch_save(path, payload, ctx.roots)
    return digest


def _restore(path: Path, trainer: V4Trainer, identity: str | None, ctx: Any) -> dict[str, Any]:
    state = torch.load(path, map_location=trainer.device, weights_only=False)
    if identity is not None and state["identity"] != identity:
        raise V4Error(f"{path}: checkpoint identity {state['identity'][:12]} differs from {identity[:12]}; refusing "
                      "to resume across code, data or configuration changes (start a new run ID)")
    trainer.model.student.load_state_dict(state["student"])
    trainer.model.teacher.load_state_dict(state["teacher"])
    trainer.optimizer.load_state_dict(state["optimizer"])
    if state["anchor"] is not None:
        trainer.anchor = copy.deepcopy(trainer.model.teacher["backbone"]).requires_grad_(False).eval()
        trainer.anchor.load_state_dict(state["anchor"])
    trainer.update_index, trainer.cursor, trainer.skipped = state["update_index"], state["cursor"], state["skipped"]
    torch.set_rng_state(torch.as_tensor(state["rng"]["torch"]).cpu().to(torch.uint8))
    np.random.set_state(state["rng"]["numpy"])
    if state["rng"]["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([torch.as_tensor(t).cpu().to(torch.uint8) for t in state["rng"]["cuda"]])
    got = state_digest(trainer.model, trainer.optimizer, trainer.anchor, trainer.update_index, trainer.cursor)
    require(got == state["state_digest"], f"{path}: restored state differs from the saved digest")
    return state


def _loader(sampler: V4Sampler, start: int, n: int, workers: int) -> Any:
    dataset = StreamDataset(sampler, start, n)
    if workers == 0:
        return (dataset[i] for i in range(n))
    return iter(torch.utils.data.DataLoader(dataset, batch_size=None, shuffle=False, num_workers=workers,
                                            pin_memory=True, prefetch_factor=2, persistent_workers=False,
                                            multiprocessing_context="spawn"))


def pretrained_state(v1: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    """The pretrained backbone's state dict on the CPU (frozen-identity reference).

    .. code-block:: python

        ref = pretrained_state(v1)
    """
    from dinoexplora_pilot.backbone import build_backbone

    model, _ = build_backbone(v1["backbone"], "cpu")
    return {k: v.detach().clone() for k, v in model.state_dict().items()}


def train_trajectory(ctx: Any, spec: Spec) -> Path:
    """Run (or resume, or skip if sealed) one trajectory; returns its folder.

    ``ctx`` provides ``cfg``, ``v1``, ``roots``, ``run_dir``, ``ledger``, ``progress``, ``deadline``, ``device``,
    ``pop`` (training views and plane source) and ``views_digest``.

    .. code-block:: python

        folder = train_trajectory(ctx, Spec("M2", "M2", 0, "init", 1000))
    """
    from dinoexplora_pilot.backbone import build_backbone
    from dinoexplora_pilot.ssl import build_schedules

    cfg, ssl = ctx.cfg, ctx.cfg["ssl"]
    arm = ssl["arms"][spec.arm]
    identity = _identity(ctx, spec)
    folder = ctx.roots.guard(ctx.runs_dir / "ssl" / f"s{spec.seed}" / spec.name)
    if ctx.ledger.done(spec.key, identity):
        return folder
    log(f"SSL {spec.key}: arm {spec.arm} {arm}, updates -> {spec.stop}")
    train_pe = arm["patch_embed"] == "train"
    model = build_model(cfg, ctx.v1, spec.seed, train_pe, ctx.device)
    optimizer = build_optimizer(model, ctx.v1["model"]["optim"], float(ssl["patch_embed_lr_ratio"]))
    membership = membership_audit(model, optimizer, ssl, train_pe)
    schedules = build_schedules(ctx.v1["model"], int(ssl["updates"]), int(ssl["batch"]))
    pretrained, _ = build_backbone(ctx.v1["backbone"], ctx.device)
    trainer = V4Trainer(model, optimizer, schedules, cfg, ctx.v1, arm, ctx.device, pretrained)
    sampler = V4Sampler(ctx.pop.views, arm["views"], spec.seed, int(ssl["batch"]), ssl["dose_range"], ctx.pop.source,
                        float(ssl["mask_ratio"]))
    latest, history, audits = folder / "latest.pt", [], {}
    seed_dir = folder.parent
    initial_path = seed_dir / ("trunk13" if spec.start == "fork" else spec.name) / "initial.pt"
    if latest.exists():
        state = _restore(latest, trainer, identity, ctx)
        history, audits = state["history"], state["audits"]
        log(f"SSL {spec.key}: resumed at update {trainer.update_index}, cursor {trainer.cursor}")
    elif spec.start == "fork":
        trunk = Spec("trunk13", "M1", spec.seed, "init", int(ssl["fork_after"]))
        require(ctx.ledger.done(trunk.key, _identity(ctx, trunk)), f"{spec.key}: the trunk is not complete")
        fork = seed_dir / "trunk13" / "fork.pt"
        state = _restore(fork, trainer, None, ctx)
        require(trainer.update_index == int(ssl["fork_after"]), "fork state is not at the fork update")
        # The restored fork must be the exact state the sealed trunk recorded at its last update.
        trunk_audit = json.loads((seed_dir / "trunk13" / "audit.json").read_text())
        require(state["state_digest"] == trunk_audit["fork_digest"] == trunk_audit["final_state_digest"],
                f"{spec.key}: fork state differs from the sealed trunk")
        history = list(state["history"])
        audits = dict(state["audits"]) | {"fork_digest": state["state_digest"],
                                          "fork_verified_equal_to_trunk": True}
        log(f"SSL {spec.key}: forked from the trunk at update {trainer.update_index} (digest "
            f"{state['state_digest'][:12]})")
    else:
        torch_save(initial_path, {k: v.detach().cpu().clone() for k, v in model.student.state_dict().items()},
                   ctx.roots)
        audits = {"membership_rows": len(membership), "schedule_balance": schedule_balance(sampler, 6),
                  "initial_teacher_equals_pretrained": tensor_digest(
                      {k: v for k, v in model.teacher["backbone"].state_dict().items() if "lora" not in k
                       and k in pretrained.state_dict()}) == tensor_digest(
                      {k: v for k, v in pretrained.state_dict().items()
                       if k in model.teacher["backbone"].state_dict()})}
        write_parquet(folder / "membership.parquet", pd.DataFrame(membership), ctx.roots)
    audit_x = None
    first = sampler.batch(0)
    audit_x = normalize(first.window[0, :min(4, first.window.shape[1])].to(ctx.device))
    every, every_gram = int(ssl["audit_every"]), int(ssl["audit_every_gram"])
    n_left = spec.stop - trainer.update_index + int(ssl["max_skipped"]) + 1
    loader = _loader(sampler, trainer.cursor, n_left, int(ssl["workers"]))
    started, done_here = time.time(), 0
    while trainer.update_index < spec.stop:
        per_update = (time.time() - started) / max(done_here, 1) if done_here else 30.0
        if ctx.deadline.remaining() < per_update * 3 + 120:
            _checkpoint(latest, ctx, identity, trainer, history, {"audits": audits})
            raise WalltimeStop(f"SSL {spec.key} paused at update {trainer.update_index}")
        batch = next(loader)
        require(batch.cursor == trainer.cursor, "sample cursor out of step with the stream")
        verify_batch(batch, arm["views"])
        audit = trainer.update_index % (every_gram if trainer.gram_active() else every) == 0
        applied, metrics = trainer.step(batch, audit, audit_x)
        trainer.cursor += 1
        metrics |= {"applied": applied, "examples": int(batch.window.shape[1]),
                    "roles": ",".join(sorted(batch.views.role.unique()))}
        history.append(metrics)
        if not applied:
            trainer.skipped += 1
            log(f"SSL {spec.key}: skipped non-finite update at cursor {batch.cursor}: {metrics['non_finite']}")
            require(trainer.skipped <= int(ssl["max_skipped"]), f"{spec.key}: too many non-finite updates")
            continue
        done_here += 1
        u = trainer.update_index
        if u == 1 and spec.start == "init":
            audits["gradients_first_update"] = gradient_audit(model)
        if u == int(ssl["gram_snapshot"]):
            trainer.anchor = copy.deepcopy(model.teacher["backbone"]).requires_grad_(False).eval()
            audits["anchor_digest"] = tensor_digest(trainer.anchor.state_dict())
            torch_save(folder / "gram_anchor.pt", trainer.anchor.state_dict(), ctx.roots)
            log(f"SSL {spec.key}: Gram anchor frozen at update {u} ({audits['anchor_digest'][:12]})")
        if u % 25 == 0 or u == spec.stop:
            log(f"SSL {spec.key}: update {u}/{spec.stop} total {metrics['total']:.4f} dino {metrics['dino']:.4f} "
                f"ibot {metrics['ibot']:.4f} gram {metrics.get('gram', float('nan')):.5f} "
                f"{(time.time() - started) / done_here:.2f} s/update")
        if u % int(ssl["checkpoint_every"]) == 0 or u in (int(ssl["gram_snapshot"]), spec.stop):
            _checkpoint(latest, ctx, identity, trainer, history, {"audits": audits})
    if spec.name == "trunk13":
        # The state the M1/M3 tails start from, written after the last update (also when resumed exactly there).
        audits["fork_digest"] = _checkpoint(folder / "fork.pt", ctx, identity, trainer, history, {"audits": audits})
    return _finish(ctx, spec, identity, folder, trainer, history, audits, initial_path)


def _finish(ctx: Any, spec: Spec, identity: str, folder: Path, trainer: V4Trainer, history: list[dict[str, Any]],
            audits: dict[str, Any], initial_path: Path) -> Path:
    """Final audits and exports of a trajectory, then the ledger receipt."""
    model, ssl = trainer.model, ctx.cfg["ssl"]
    outputs = [folder / "latest.pt"]
    if trainer.anchor is not None:
        require(tensor_digest(trainer.anchor.state_dict()) == audits["anchor_digest"], "the Gram anchor changed")
        audits["anchor_unchanged_at_end"] = True
    if spec.name == "trunk13":
        outputs.append(folder / "fork.pt")
    else:
        initial = torch.load(initial_path, map_location="cpu", weights_only=True)
        rows = change_audit(model, initial, pretrained_state(ctx.v1))
        write_parquet(folder / "changes.parquet", pd.DataFrame(rows), ctx.roots)
        encoder = {k: v.detach().cpu().clone() for k, v in model.teacher["backbone"].state_dict().items()}
        torch_save(folder / "encoder.pt", {"state": encoder, "arm": spec.arm, "seed": spec.seed,
                                           "train_patch_embed": ssl["arms"][spec.arm]["patch_embed"] == "train",
                                           "digest": tensor_digest(encoder), "updates": trainer.update_index},
                   ctx.roots)
        outputs += [folder / "encoder.pt", folder / "changes.parquet"]
        audits["encoder_digest"] = tensor_digest(encoder)
    hist = pd.DataFrame(history)
    write_parquet(folder / "history.parquet", hist, ctx.roots)
    audits |= {"updates": trainer.update_index, "cursor": trainer.cursor, "skipped": trainer.skipped,
               "final_state_digest": state_digest(model, trainer.optimizer, trainer.anchor, trainer.update_index,
                                                  trainer.cursor)}
    write_json(folder / "audit.json", audits, ctx.roots)
    outputs += [folder / "history.parquet", folder / "audit.json"]
    ctx.ledger.seal(spec.key, identity, outputs, {"updates": trainer.update_index, "skipped": trainer.skipped})
    log(f"SSL {spec.key}: complete ({trainer.update_index} updates, {trainer.skipped} skipped)")
    return folder


def load_encoder(ctx: Any, name: str, device: torch.device) -> torch.nn.Module:
    """A frozen evaluation encoder: the pretrained backbone (``M0``) or a trajectory's terminal EMA backbone.

    .. code-block:: python

        encoder = load_encoder(ctx, "M1_s0", device)
    """
    from dinoexplora_pilot.backbone import build_backbone
    from dinoexplora_pilot.v4.model import parameterize

    backbone, _ = build_backbone(ctx.v1["backbone"], "cpu")
    if name != "M0":
        arm, seed = name.split("_s")
        path = ctx.runs_dir / "ssl" / f"s{seed}" / arm / "encoder.pt"
        saved = torch.load(path, map_location="cpu", weights_only=True)
        require(tensor_digest(saved["state"]) == saved["digest"], f"{path}: encoder digest mismatch")
        with torch.random.fork_rng(devices=[]):
            parameterize(backbone, ctx.cfg["ssl"], saved["train_patch_embed"])
        backbone.load_state_dict(saved["state"])
    return backbone.requires_grad_(False).eval().to(device)
