"""Stage 5 training segments, atomic update boundaries and the resumed-update witness."""

import random
import time
from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch

from dinoexplora_pilot import pilot
from dinoexplora_pilot.audit import sha256_file
from dinoexplora_pilot.probe import tensor_sha256
from dinoexplora_pilot.ssl import build_schedules
from dinoexplora_pilot.stage05 import state_digest
from dinoexplora_pilot.v2.common import fingerprint, write_csv, write_json
from dinoexplora_pilot.v2.loader import TimedStackCache, passthrough
from dinoexplora_pilot.v2.patch import PatchMasker, new_trainer, patch_settings
from dinoexplora_pilot.v2.stage04 import determinism
from dinoexplora_pilot.v2.stage05_plan import require, training_identity
from dinoexplora_pilot.views import QuartetSampler, StepDataset


@dataclass
class Trajectory:
    cfg: dict
    v1: dict
    row: object
    plan: dict
    manifest: pd.DataFrame
    device: torch.device
    roots: object
    directory: object

    def __post_init__(self):
        r, s = self.row, pilot.settings(self.v1)
        self.precision = s.precision if self.device.type == "cuda" else "fp32"
        self.workers = self.plan["loader"][f"workers_{r.families}_families"]
        self.cache_bytes = self.plan["loader"]["cache_bytes_per_worker"]
        self.sampler = self.make_sampler()
        self.schedules = build_schedules(self.v1["model"], int(r.updates), int(r.batch))
        self.identity = training_identity(r, self.sampler, self.plan, self.v1, self.schedules, self.precision)
        self.key = fingerprint(self.identity)
        d = self.roots.guard(self.directory / r.run)
        self.paths = pilot.RunPaths(
            *(
                self.roots.guard(d / p)
                for p in (
                    "",
                    "latest.json",
                    "checkpoints",
                    "snapshots",
                    "milestones",
                    "logs",
                    "best",
                    "restart.csv",
                    "ranking.csv",
                )
            )
        )

    def make_sampler(self):
        arm = "physical_fixed" if self.row.views == "physical" else "poisson_only"
        return QuartetSampler(
            self.manifest,
            arm,
            int(self.row.seed),
            int(self.row.batch),
            self.v1["views"]["dose_range"],
            TimedStackCache(self.cache_bytes),
        )

    def trainer(self):
        patch = patch_settings(self.cfg["ssl_v2"]["patch"]) if self.row.objective == "global_patch" else None
        masker = PatchMasker(self.sampler.logical_ids, self.row.seed, patch.mask_ratio) if patch else None
        return new_trainer(self.v1, self.row.seed, self.schedules, self.device, self.precision, patch, masker)

    def commit(self, trainer, previous, rows, job):
        u = trainer.update_index
        log = self.paths.logs / f"to{u:06d}.csv"
        segments = dict(previous["segments"]) if previous else {}
        segments[log.name] = write_csv(log, pd.DataFrame(rows), self.roots)
        epoch, batch = divmod(u, self.sampler.updates_per_epoch)
        np_rng = np.random.get_state()
        meta = {
            "training_sha256": self.key,
            "protocol_sha256": self.plan["readout_sha256"],
            "update_index": u,
            "next_epoch": epoch,
            "next_batch": batch,
            "total_updates": self.row.updates,
            "model_sha256": state_digest(trainer.model),
            "optimizer_sha256": pilot.optimizer_digest(trainer.optimizer),
            "schedules_sha256": self.identity["schedules_sha256"],
            "precision": self.precision,
            "scaler": None,
            "python_rng": random.getstate(),
            "numpy_rng": [np_rng[0], np_rng[1].tolist(), *np_rng[2:]],
            "mask_counts": trainer.mask_counts.tolist(),
            "job": job,
            "segments": segments,
        }
        return pilot.commit_latest(self.paths, trainer, meta)

    def restore(self, record):
        require(record["training_sha256"] == self.key, "incompatible recovery training or detector protocol")
        path = self.paths.checkpoints / record["checkpoint"]
        require(sha256_file(path) == record["checkpoint_sha256"], f"corrupt committed checkpoint {path}")
        state = torch.load(path, map_location="cpu", weights_only=True)
        m = state["meta"]
        require(
            all(record[k] == v or k == "python_rng" and fingerprint(record[k]) == fingerprint(v) for k, v in m.items()),
            "checkpoint metadata mismatch",
        )
        trainer = self.trainer()
        trainer.model.load_state_dict(state["model"], strict=True)
        trainer.optimizer.load_state_dict(state["optimizer"])
        trainer.update_index = state["update_index"]
        trainer.mask_counts[:] = m["mask_counts"]
        u = trainer.update_index
        require(
            u == record["update_index"]
            and divmod(u, self.sampler.updates_per_epoch) == (m["next_epoch"], m["next_batch"])
            and self.identity["schedules_sha256"] == m["schedules_sha256"],
            "checkpoint clock or schedule mismatch",
        )
        require(
            state_digest(trainer.model) == m["model_sha256"]
            and pilot.optimizer_digest(trainer.optimizer) == m["optimizer_sha256"],
            "restored tensors differ",
        )
        random.setstate(m["python_rng"])
        np.random.set_state((m["numpy_rng"][0], np.array(m["numpy_rng"][1], dtype=np.uint32), *m["numpy_rng"][2:]))
        torch.set_rng_state(state["rng"]["torch"])
        if self.device.type == "cuda":
            torch.cuda.set_rng_state_all(state["rng"]["cuda"])
        return trainer

    def step_witness(self, trainer):
        """Two disposable updates with deterministic kernels, including a fresh realization of each quartet."""
        sampler = self.make_sampler()
        records = []
        with determinism("deterministic"):
            for _ in range(2):
                batch = sampler.batch(trainer.update_index)
                result = trainer.step(batch)
                require(result.applied, "skipped replay update")
                records.append(
                    {
                        **pilot.batch_digests(batch),
                        "completed": trainer.update_index,
                        "loss": result.metrics["loss"],
                        "patch_loss": result.metrics.get("patch_loss", 0.0),
                        "mask_sha256": result.metrics.get("mask_sha256", ""),
                        "model_sha256": state_digest(trainer.model),
                        "optimizer_sha256": pilot.optimizer_digest(trainer.optimizer),
                    }
                )
                del result, batch
        return records

    def train_to(self, target, emit, job, deadline=float("inf")):
        paths = self.paths
        prev = pilot.read_latest(paths)
        if prev:
            trainer = self.restore(prev)
        else:
            trainer = self.trainer()
            init = {name: tensor_sha256(module) for name, module in trainer.model.student.items()}
            write_json(paths.root / "initial.json", init, self.roots)
        require(trainer.update_index <= target, "missing earlier milestone behind committed clock")
        start = trainer.update_index
        witness_at = int(self.cfg["compare"]["restart_check_after"])
        every = int(self.cfg["compare"]["recovery_every"])
        loader = torch.utils.data.DataLoader(
            StepDataset(self.sampler, target),
            batch_size=None,
            sampler=range(start, target),
            num_workers=self.workers,
            generator=torch.Generator().manual_seed(self.row.seed),
            collate_fn=passthrough,
        )
        iterator = iter(loader)
        pending = []
        while trainer.update_index < target:
            if trainer.update_index == witness_at and not paths.restart.exists():
                emit("restart_check", trainer.update_index)
                expected = self.step_witness(trainer)
                del trainer
                trainer = self.restore(prev)
                observed = self.step_witness(trainer)
                audit = (
                    pd.DataFrame(expected)
                    .add_prefix("uninterrupted_")
                    .join(pd.DataFrame(observed).add_prefix("resumed_"))
                )
                audit["passed"] = [a == b for a, b in zip(expected, observed, strict=True)]
                require(audit.passed.all(), f"first resumed updates differ: {audit.to_dict('records')}")
                write_csv(paths.restart, audit, self.roots)
                del trainer
                trainer = self.restore(prev)
            t0 = time.monotonic()
            batch = next(iterator)
            t1 = time.monotonic()
            step = trainer.update_index
            result = trainer.step(batch)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            t2 = time.monotonic()
            require(result.applied, f"optimizer skipped update {step}: {result.metrics['non_finite']}")
            record = {
                "step": step,
                **result.metrics,
                **pilot.batch_digests(batch),
                "wait_seconds": t1 - t0,
                "step_seconds": t2 - t1,
                "job": job,
            }
            del result, batch
            pending.append(record)
            u = trainer.update_index
            emit(
                "training",
                u,
                **{k: record[k] for k in ("loss", "epoch", "wait_seconds", "step_seconds")},
                patch_loss=record.get("patch_loss"),
                global_loss=record.get("global_loss", record["loss"]),
            )
            if u == target or u == witness_at or u % every == 0 or time.monotonic() >= deadline:
                prev = self.commit(trainer, prev, pending, job)
                pending = []
                emit("checkpoint", u, checkpoint_sha256=prev["checkpoint_sha256"])
                if time.monotonic() >= deadline and u < target:
                    return None
        # A crash after the recovery commit and before the snapshot can be repaired at exactly this clock.
        return pilot.save_snapshot(
            self.roots.guard(paths.snapshots / f"u{target:06d}.pt"),
            trainer.model.teacher["backbone"],
            {
                "training_sha256": self.key,
                "seed": self.row.seed,
                "update": target,
                "protocol_sha256": self.plan["readout_sha256"],
            },
        )


def committed_steps(t):
    latest = pilot.read_latest(t.paths)
    if not latest:
        return pd.DataFrame()
    parts = []
    for name, digest in latest["segments"].items():
        path = t.paths.logs / name
        require(sha256_file(path) == digest, f"committed log changed: {path}")
        parts.append(pd.read_csv(path, float_precision="round_trip"))
    rows = pd.concat(parts, ignore_index=True)
    require(rows.step.tolist() == list(range(latest["update_index"])), "incomplete committed optimizer clock")
    return rows
