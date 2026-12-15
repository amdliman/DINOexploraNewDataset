"""Run or resume a registered Stage 5 SSL comparison on the seven open development families."""

import contextlib
import fcntl
import json
import math
import os
import re
import shutil
import time
import traceback
import uuid

import numpy as np
import pandas as pd
import torch

from dinoexplora_pilot.probe import tensor_sha256
from dinoexplora_pilot.v2 import stage05_probe as probe
from dinoexplora_pilot.v2 import stage05_results as results
from dinoexplora_pilot.v2.cohort import v1_config
from dinoexplora_pilot.v2.common import (
    clean,
    fingerprint,
    load_v2_config,
    now_utc,
    v2_roots,
    write_csv,
    write_json,
)
from dinoexplora_pilot.v2.stage04 import write_npz
from dinoexplora_pilot.v2.stage05_plan import archived_steps, design, read, require, v1_reuse, verified
from dinoexplora_pilot.v2.stage05_train import Trajectory, committed_steps


def directory(roots, run_id):
    require(
        re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,100}", run_id)
        and run_id.startswith("stage05-")
        and run_id != "stage05-baselines",
        "Stage 5 run IDs start with stage05- and use letters, digits, _ or -",
    )
    return roots.guard(roots.runs / run_id)


@contextlib.contextmanager
def lock(roots, folder, wait=False):
    path = roots.guard(folder / ".writer.lock")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError as error:
            raise RuntimeError(f"an active worker owns {folder}; attach its live monitor") from error
        yield


def event_writer(path, roots, run_id, plan, attempt, clock):
    path = roots.guard(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def emit(phase, update=0, *, row=None, **fields):
        entry = {
            "utc": now_utc(),
            "time": time.time(),
            "elapsed_s": time.monotonic() - clock,
            "attempt": attempt,
            "run_id": run_id,
            "protocol_sha256": plan["readout_sha256"],
            "phase": phase,
            "run": row.run if row else "pretrained",
            "objective": row.objective if row else "pretrained",
            "arm": row.views if row else "common",
            "seed": int(row.seed) if row else None,
            "completed_update": update,
            "horizon": int(row.updates) if row else 0,
            **fields,
        }
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(clean(entry), allow_nan=False) + "\n")
            stream.flush()
        if phase != "training" or update % 25 == 0:
            print(f"{entry['utc']} {entry['run']} {phase} {update} {fields.get('detail', '')}", flush=True)

    return emit


def small_fixture(cfg, v1, selected, data, plan):
    """A shortened real CPU trajectory, under scratch roots, with a distinct identity and acceptance status."""
    roots = v2_roots(cfg)
    prod = v2_roots(load_v2_config())
    require(
        all(
            a != b and a not in b.parents and b not in a.parents
            for a in (roots.runs, roots.reports)
            for b in (prod.runs, prod.reports, prod.data)
        ),
        "CPU smoke needs separate scratch run and report roots",
    )
    require(bool(cfg["probe"]["subset"]), "CPU smoke needs a small labeled subset")
    selected = selected.query("seed == 0 and objective == 'global_patch' and views == 'physical'").copy()
    ids = sorted(data.logical_id.unique())[:6]
    if plan["families"] == 63:
        extra = data.scope.eq("training_expansion")
        ids = sorted(data.loc[extra, "logical_id"].unique())[:5] + sorted(data.loc[~extra, "logical_id"].unique())[:5]
    data = data[data.logical_id.isin(ids)]
    selected = selected.assign(batch=4, updates=4, updates_per_epoch=math.ceil(len(ids) / 4), tail=2, milestones="2,4")
    if plan["horizon"] == 2000:
        selected = selected.assign(updates=8, milestones="1,2,4,8")
    small_head = {"n_prototypes": 32, "hidden_dim": 64, "bottleneck_dim": 32, "nlayers": 3}
    v1["model"]["head"] = small_head | {"n_prototypes": 64}
    cfg["ssl_v2"]["patch"]["head"] = small_head
    plan = plan | {
        "smoke": True,
        "cell": selected.run.tolist(),
        "registered_horizon": plan["horizon"],
        "horizon": int(selected.updates.iloc[0]),
        "selection_candidates": list(map(int, selected.milestones.iloc[0].split(",")[-2:])),
        "model": v1["model"],
        "patch": cfg["ssl_v2"]["patch"],
        "fixture_ids": ids,
        "subset": cfg["probe"]["subset"],
        "loader": plan["loader"] | {f"workers_{plan['families']}_families": 0},
    }
    cfg["compare"].update(recovery_every=2, restart_check_after=1)
    return selected, data, plan


def baseline(out, run, start, protocol, plan, emit, job):
    roots = run.ctx.roots
    snap = {
        "pretrained": True,
        "path": str(run.ctx.v1["backbone"]["weights"]),
        "file_sha256": run.ctx.v1["backbone"]["weights_sha256"],
    }
    identity = {
        "readout_sha256": plan["readout_sha256"],
        "inputs": run.identities(),
        "encoder": snap,
        "bootstrap": plan["bootstrap"],
        "smoke": bool(plan.get("smoke")),
        "scorer": {
            k: v
            for k, v in plan["sources"].items()
            if k
            in (
                "probe.py",
                "probe_budget.py",
                "detection.py",
                "stage06.py",
                "v2/stage02.py",
                "v2/features.py",
                "v2/stage05_probe.py",
                "v2/metrics.py",
                "v2/controls.py",
            )
        },
    }
    shared = roots.guard(roots.runs / "stage05-baselines" / fingerprint(identity))
    with lock(roots, shared, wait=True):
        if not (shared / "pretrained").exists():
            probe.evaluate(run, start, shared / "pretrained", snap, protocol, identity, "pretrained", 0, emit, job)
        res = probe.load_result(shared / "pretrained", identity)
        if not out.exists():
            temp = roots.guard(out.with_name(f".baseline.{time.time_ns()}.partial"))
            temp.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(shared / "pretrained", temp)
            temp.rename(roots.guard(out))
        require(probe.load_result(out, identity) == res, "baseline differs from common protocol fit")
    emit("baseline_ready", 0, **res["metrics"]["head"], folder=str(out), fit_job=res["job"])
    return res


class Comparison:
    def __init__(self, root, roots, plan, matrix, rows, job, attempt):
        self.root, self.roots, self.plan = root, roots, plan
        self.out = roots.guard(root / "assessment")
        self.matrix, self.rows, self.job, self.attempt = matrix.copy(), rows, job, attempt
        self.runs, self.logs, self.initial, self.reuse, self.draws = {}, {}, {}, {}, {}
        self.curves, self.replays, self.resources, self.visits = [], [], [], []
        self.template = {}
        self.active = None
        self.completed = set()
        self.short = {}
        self.cohort = {}
        self.status = dict.fromkeys(rows.run, "pending")
        self.recovery = {}
        self.started = time.monotonic()
        self.milestones = list(map(int, rows.milestones.iloc[0].split(",")))

    def folder(self, run, u):
        return self.roots.guard(self.out / "milestones" / run / f"u{u:06d}")

    def accept(self, result, folder, row=None):
        key = (result["run"], result["update"])
        require(key not in self.completed, f"duplicate milestone {key}")
        self.completed.add(key)
        with np.load(folder / "draws.npz") as d:
            self.draws[key] = dict(d)
        for control, metrics in (result["metrics"] | {"template": self.template}).items():
            self.curves.append(
                {
                    "run": key[0],
                    "update": key[1],
                    "objective": row.objective if row else "pretrained",
                    "views": row.views if row else "common",
                    "seed": int(row.seed) if row else -1,
                    "control": control,
                    **metrics,
                    "protocol_sha256": result["protocol_sha256"],
                    "head_sha256": result["head_sha256"],
                    "order_sha256": result["order_sha256"],
                    "head_updates": result["head_updates"],
                    "source_job": result["job"],
                }
            )
        self.resources.append(
            {
                "run": key[0],
                "phase": "probe",
                "completed_update": key[1],
                "source_job": result["job"],
                **result["times"],
            }
        )
        if row and all((row.run, u) in self.completed for u in self.milestones):
            self.status[row.run] = "scored"

    def report(self, state, detail=""):
        out, roots = self.out, self.roots
        curve = (
            pd.DataFrame(self.curves)
            if self.curves
            else pd.DataFrame(columns=["run", "update", "objective", "views", "seed", "control", "ap", "f1", "p_at_k"])
        )
        ranking = results.choices(curve, self.plan["selection_candidates"])
        paired = results.comparisons(
            curve, ranking, self.draws, self.milestones, self.plan["gain_ap"], self.short, self.cohort
        )
        self.matrix["status"] = self.matrix.run.map(self.status).fillna("pending")
        self.matrix["recovery"] = self.matrix.run.map(self.recovery).fillna("")
        resources = self.resources.copy()
        if state in ("failed", "partial") and self.active in self.runs:
            t = self.runs[self.active]
            log = committed_steps(t)
            if not log.empty:
                resources.append(
                    {
                        "run": self.active,
                        "phase": "interrupted SSL",
                        "completed_update": len(log),
                        "wait_s": log.wait_seconds.sum(),
                        "step_s": log.step_seconds.sum(),
                        "training_examples": int(log.examples.sum()),
                        "workers": t.workers,
                        "cache_bytes_per_worker": t.cache_bytes,
                    }
                )
        for name, frame in [
            ("learning_curves", curve),
            ("validation_choices", ranking),
            ("paired_contrasts", paired),
            ("run_matrix", self.matrix),
            ("resource_use", pd.DataFrame(resources)),
            ("replay", pd.DataFrame(self.replays)),
            ("family_visits", pd.DataFrame(self.visits)),
        ]:
            write_csv(out / f"{name}.csv", frame, roots)
        full = state == "complete" and not self.plan.get("smoke")
        status = "PASS" if full else "FAIL" if state == "failed" else "PENDING"
        checks = [
            {
                "id": "V2-05A",
                "status": status,
                "expected": "paired training streams, fresh equal fits, "
                "two resumed updates and selected encoder/head replay",
                "observed": detail or state,
                "inputs": fingerprint(self.plan),
                "evidence": "training/, milestones/, replay.csv",
            },
            {
                "id": "V2-05B",
                "status": "PENDING",
                "expected": "matched cohort, duration, objective and view comparisons across the funded design",
                "observed": "assigned cell complete" if full else state,
                "inputs": self.plan["matrix_sha256"],
                "evidence": "paired_contrasts.csv, run_matrix.csv",
            },
        ]
        write_csv(out / "checks.csv", pd.DataFrame(checks), roots)
        pending_contrasts = ["cohort and long-trajectory contrasts"]
        if full and self.cohort:
            pending_contrasts = [] if self.short else ["63-family long-schedule contrasts"]
        elif full and self.short:
            pending_contrasts = ["cohort contrasts"]
        summary = {
            "stage": 5,
            "state": state,
            "job": self.job,
            "attempt": self.attempt,
            "run": str(self.root),
            "updated_utc": now_utc(),
            "scope": self.plan["cell"],
            "smoke": bool(self.plan.get("smoke")),
            "plan_sha256": fingerprint(self.plan),
            "readout_sha256": self.plan["readout_sha256"],
            "scored": len(self.completed),
            "checks": {r["id"]: r["status"] for r in checks},
            "assessment": str(out),
            "wall_s_this_attempt": time.monotonic() - self.started,
            "detail": detail,
            "pending": [
                "fresh validation registration and selection",
                "expanded-label experiment",
                *pending_contrasts,
                "orientation contrast",
                "Stage 6 fresh-test lock",
            ],
        }
        write_json(out / "stage.json", summary, roots)
        write_json(self.root / "attempts" / self.attempt / "stage.json", summary, roots)
        return summary

    def configure(self, cfg, v1, data, device):
        for row in self.rows.itertuples(index=False):
            t = Trajectory(cfg, v1, row, self.plan, data, device, self.roots, self.root / "training")
            self.runs[row.run] = t
            ident = t.paths.root / "identity.json"
            identity = {
                "identity": t.identity,
                "sha256": t.key,
                "schedules": {k: v.tolist() for k, v in t.schedules.items()},
            }
            if ident.exists():
                require(fingerprint(read(ident)) == fingerprint(identity), f"incompatible training identity: {row.run}")
            else:
                write_json(ident, identity, self.roots)
            source = t.paths.root / "source.json"
            snaps, why = v1_reuse(cfg, v1, data, row, t.identity)
            if snaps:
                try:
                    historical = archived_steps(cfg, row, t.sampler, t.schedules)
                except (OSError, KeyError, ValueError) as error:
                    snaps, why = {}, f"V1 optimizer record ineligible: {error}"
            record = {"source": "v1" if snaps else "stage5", "detail": why, "snapshots": snaps}
            if source.exists():
                existing = read(source)
                if existing["source"] == "v1":
                    require(
                        fingerprint(existing) == fingerprint(record), "archived training identity changed on resume"
                    )
                else:
                    snaps = {}  # continue the same locally initialized trajectory
            else:
                write_json(source, record, self.roots)
            self.reuse[row.run] = snaps
            if snaps:
                self.logs[row.run] = historical
                write_csv(t.paths.logs / "v1_verified.csv", self.logs[row.run], self.roots)
                init_path = t.paths.root / "initial.json"
                if not init_path.exists():
                    trainer = t.trainer()
                    write_json(init_path, {n: tensor_sha256(m) for n, m in trainer.model.student.items()}, self.roots)
                    del trainer
            if t.paths.latest.exists():
                self.recovery[row.run] = f"resumed from update {read(t.paths.latest)['update_index']}"

    def finish(self, run):
        require(len(self.completed) == 1 + len(self.rows) * len(self.milestones), "missing assigned milestones")
        for row in self.rows.itertuples(index=False):
            t = self.runs[row.run]
            archived = bool(self.reuse[row.run])
            if not archived:
                self.logs[row.run] = committed_steps(t)
                proof = pd.read_csv(t.paths.restart)
                require(len(proof) == 2 and proof.passed.all(), "missing two-update restart witness")
            self.initial[row.run] = read(t.paths.root / "initial.json")
            log = self.logs[row.run]
            wait, step = log.wait_seconds, log.step_seconds
            plan_step = 0.39 * row.patch_factor
            steady = log.step >= row.updates_per_epoch
            self.resources.append(
                {
                    "run": row.run,
                    "phase": "SSL",
                    "source": "V1 archive" if archived else "Stage 5",
                    "workers": t.workers,
                    "cache_bytes_per_worker": t.cache_bytes,
                    "training_examples": int(log.examples.sum()),
                    "updates": len(log),
                    "wait_s": wait.sum(),
                    "step_s": step.sum(),
                    "gpu_h_step_wait": (step + wait).sum() / 3600,
                    "planned_wait_s_per_update": 0.049,
                    "planned_step_s_per_update": plan_step,
                    "steady_wait_s_per_update": wait[steady].mean(),
                    "steady_step_s_per_update": step[steady].mean(),
                    "steady_wait_minus_plan": wait[steady].mean() - 0.049,
                    "steady_step_minus_plan": step[steady].mean() - plan_step,
                }
            )
            family = dict(zip(t.manifest.logical_id, t.manifest.family_id))
            n_epochs = math.ceil(len(log) / t.sampler.updates_per_epoch)
            visits = [
                fid
                for e in range(n_epochs)
                for fid in t.sampler.order(e)[
                    : min(len(t.sampler.logical_ids), (len(log) - e * t.sampler.updates_per_epoch) * row.batch)
                ]
            ]
            visited = pd.DataFrame({"id": visits, "family": [family[k] for k in visits]})
            for f, subset in visited.groupby("family"):
                self.visits.append(
                    {"run": row.run, "family_id": f, "unique_exposures": subset.id.nunique(), "visits": len(subset)}
                )
            require(len(visits) == log.examples.sum(), "family visit ledger")
        results.pairing(self.logs, self.rows, self.initial)
        curves = pd.DataFrame(self.curves)
        require(curves.order_sha256.nunique() == curves.head_updates.nunique() == 1, "unmatched probe order or budget")
        ranking = results.choices(curves, self.plan["selection_candidates"])
        winners = list(ranking[ranking.selected][["run", "update"]].itertuples(index=False, name=None))
        require(len(winners) == len(self.rows), "incomplete milestone selection")
        for key, u in [("pretrained", 0), *winners]:
            folder = self.folder(key, u)
            for check in probe.replay(run, folder, read(folder / "result.json")):
                self.replays.append({"run": key, "update": u, **check})
        for key in self.status:
            self.status[key] = "complete"
        contrasts = results.comparisons(
            curves, ranking, self.draws, self.milestones, self.plan["gain_ap"], self.short, self.cohort
        )
        results.plot_contrasts(contrasts, self.out / "figures", self.roots, self.plan["gain_ap"])
        return self.report(
            "complete",
            f"{len(self.completed)} fits, {len(winners)} winners, "
            f"{len(self.replays)} fixed frame replays; all assigned training pairs matched",
        )


def run_compare(
    config, action, run_id, families=21, updates=500, objective="both", experiment="core", minutes=None, job=None
):
    cfg = load_v2_config(config)
    v1, roots = v1_config(cfg), v2_roots(cfg)
    root = directory(roots, run_id)
    device = torch.device("cpu" if cfg["compare"].get("cpu_smoke") else "cuda")
    if device.type == "cuda":
        require(
            torch.cuda.is_available() and torch.cuda.get_device_name(device) == cfg["ssl_v2"]["gpu_name"],
            "Stage 5 requires the frozen A100-SXM4-40GB allocation",
        )
    require(minutes is None or math.isfinite(minutes) and minutes > 0, "time budget must be positive")
    clock = time.monotonic()
    deadline = float("inf") if minutes is None else clock + minutes * 60
    job = job or os.environ.get("SLURM_JOB_ID", "interactive")
    attempt = f"{job}-{uuid.uuid4().hex[:12]}"
    with lock(roots, root):
        matrix, rows, data, plan, path = design(cfg, v1, families, updates, objective, experiment)
        if device.type == "cpu":
            rows, data, plan = small_fixture(cfg, v1, rows, data, plan)
        plan["runtime"] = {
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        }
        pp = root / "plan.json"
        if pp.exists():
            require(
                action == "resume" and fingerprint(read(pp)) == fingerprint(plan),
                "existing run: use resume with the identical training and detector protocol",
            )
        else:
            require(action == "compare", "resume requires an existing run plan")
            write_json(pp, plan, roots)
        c = Comparison(root, roots, plan, matrix, rows, job, attempt)
        emit = event_writer(c.out / "progress.jsonl", roots, run_id, plan, attempt, clock)
        try:
            write_json(
                root / "attempts" / attempt / "start.json",
                {"job": job, "action": action, "started_utc": now_utc(), "plan_sha256": fingerprint(plan)},
                roots,
            )
            c.report("running", "verifying trajectory identities")
            c.configure(cfg, v1, data, device)
            emit("preflight", detail=f"{len(rows)} trajectories; scheduled milestones {c.milestones}")
            run, start = probe.prepare(config, device, path, plan, emit)
            protocol = read(path)["protocol"]
            write_json(c.out / "readout_protocol.json", read(path), roots)
            frames = pd.concat(
                [r[["frame_id", "family_id"]].assign(split=s) for s, r in run.frames.items()], ignore_index=True
            )
            write_csv(c.out / "probe_frames.csv", frames, roots)
            write_npz(
                c.out / "family_weights.npz",
                {"families": np.array(run.families, dtype=str), "weights": run.weights},
                roots,
            )
            for name in ("short_schedule", "cohort_reference"):
                if name in plan:
                    keys, ref_draws = results.reference_endpoints(plan, rows, frames, run.families, run.weights, name)
                    if name == "cohort_reference" or updates == 500:
                        c.cohort = keys
                    else:
                        c.short = keys
                    c.draws.update(ref_draws)
            template = pd.read_csv(verified(run.p["stage1_verified"], "control_metrics.csv"))
            template = template.query("split == 'validation' and control == 'template' and stratum == 'all'").iloc[0]
            if plan.get("smoke"):
                # Stage 1 pooled scores cover all 525 frames; generate the matching subset control for the fixture.
                from dinoexplora_pilot.v2 import controls

                fr = run.frames["validation"]
                found = controls.template_lists(fr, controls.StackReader(), run.ctx.decode)
                tab = controls.evaluation_tables(
                    fr[["frame_id"]], controls.score_lists(fr, found, run.ctx.references, run.ctx.decode)
                )
                template = controls.summarize(tab, k=run.ctx.k)
            c.template = {
                k: template[k]
                for k in (
                    "ap",
                    "f1",
                    "p_at_k",
                    "precision",
                    "recall",
                    "tp",
                    "fp",
                    "fn",
                    "median_error_px",
                    "frames",
                    "references",
                )
            }
            out = c.folder("pretrained", 0)
            reference = baseline(out, run, start, protocol, plan, emit, job)
            for name in ("short_schedule", "cohort_reference"):
                if name not in plan:
                    continue
                sealed = read(verified(plan[name]["snapshot"], "milestones/pretrained/u000000/result.json"))
                for key in ("encoder_state", "head_sha256", "order_sha256", "protocol_sha256", "metrics"):
                    require(reference[key] == sealed[key], f"common pretrained reference changed: {key}")
            c.accept(reference, out)
            c.report("running")
            for _, group in rows.groupby("seed", sort=True):
                for u in c.milestones:
                    for row in group.itertuples(index=False):
                        c.active = row.run
                        folder = c.folder(row.run, u)

                        def progress(phase, update, row=row, **fields):
                            emit(phase, update, row=row, **fields)

                        if folder.exists():
                            result = probe.load_result(folder, plan)
                            require((result["run"], result["update"]) == (row.run, u), "milestone identity mismatch")
                        else:
                            if time.monotonic() >= deadline:
                                return c.report("partial", "time budget reached; resume from the committed boundary")
                            t = c.runs[row.run]
                            c.status[row.run] = "training"
                            snaps = c.reuse[row.run]
                            snap = snaps[u] if snaps else t.train_to(u, progress, job, deadline)
                            if snap is None:
                                c.recovery[row.run] = f"committed update {read(t.paths.latest)['update_index']}"
                                return c.report("partial", "time budget reached during SSL")
                            c.status[row.run] = "fitting/scoring"
                            result = probe.evaluate(run, start, folder, snap, protocol, plan, row.run, u, progress, job)
                        c.accept(result, folder, row)
                        c.report("running")
            c.active = None
            emit("selected_replay", detail="strict-loading the selected EMA and head on the original frame batches")
            summary = c.finish(run)
            emit("complete", detail=summary["detail"])
            return summary
        except BaseException as error:
            if c.active:
                c.status[c.active] = "failed"
                t = c.runs[c.active]
                u = read(t.paths.latest)["update_index"] if t.paths.latest.exists() else 0
                c.recovery[c.active] = f"resume from committed update {u}"
            write_json(
                root / "attempts" / attempt / "failure.json",
                {"error": str(error), "trace": traceback.format_exc(), "active": c.active},
                roots,
            )
            c.report("failed", str(error))
            raise
