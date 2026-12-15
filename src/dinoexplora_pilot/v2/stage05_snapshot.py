"""Publish only the identified worker attempt, its committed dependencies and isolated verification."""

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import pandas as pd

from dinoexplora_pilot.v2.common import (
    fingerprint,
    load_v2_config,
    now_utc,
    v2_roots,
    write_csv,
    write_json,
    write_text,
)
from dinoexplora_pilot.v2.stage05_plan import read, require


def snapshot(config, run_id, job, log=None, worker_rc=0, launcher=None):
    from dinoexplora_pilot.v2.stage05 import directory, lock

    cfg = load_v2_config(config)
    roots = v2_roots(cfg)
    root = directory(roots, run_id)
    require(job.isdigit(), "snapshot requires a numeric Slurm job ID")
    require(launcher or not os.environ.get("SLURM_JOB_ID"), "Slurm snapshot needs the executing batch script")
    dest = roots.guard(roots.stage_dir(5) / f"job_{job}")
    require(not dest.exists(), f"immutable snapshot already exists: {dest}")
    temp = roots.guard(dest.with_name(f".{dest.name}.{time.time_ns()}.partial"))
    temp.mkdir(parents=True)
    project = Path(cfg["paths"]["project"])
    worker = root / "assessment"
    verdict = 1
    changed_sources = []
    with lock(roots, root, wait=True):
        valid = (worker / "stage.json").exists() and str(read(worker / "stage.json")["job"]) == job
        if valid:
            stage = read(worker / "stage.json")
            attempt = root / "attempts" / stage["attempt"]
            require(
                read(attempt / "start.json")["job"] == job and read(attempt / "stage.json") == stage,
                "attempt provenance mismatch",
            )
            shutil.copytree(
                worker, temp, dirs_exist_ok=True, ignore=shutil.ignore_patterns(".*.partial", "*.tmp", "*.replay.ipynb")
            )
            shutil.copytree(root / "attempts", temp / "attempts")
            shutil.copy2(root / "plan.json", temp / "plan.json")
            for name, expected in read(root / "plan.json")["sources"].items():
                target = roots.guard(temp / "source" / name)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(Path(__file__).parent.parent / name, target)
                with target.open("rb") as stream:
                    if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                        changed_sources.append(name)
            # Copy all recovery and EMA tensors. Removing write bits from a hard link would also modify live state.
            if (root / "training").exists():
                shutil.copytree(root / "training", temp / "training", ignore=shutil.ignore_patterns("*.tmp"))
        else:
            write_json(
                temp / "stage.json",
                {
                    "stage": 5,
                    "state": "failed",
                    "job": job,
                    "run": str(root),
                    "checks": {"V2-05A": "FAIL", "V2-05B": "PENDING"},
                    "detail": "worker stopped before publishing its attempt",
                },
                roots,
            )
            write_text(
                temp / "checks.csv", "id,status,observed\nV2-05A,FAIL,worker startup\nV2-05B,PENDING,unrun\n", roots
            )
        shutil.copy2(config, temp / "pilot_v2.yaml")
        pkg = Path(__file__).parent
        launcher_record = None
        if launcher:
            archived = temp / "launcher.sbatch"
            shutil.copyfile(launcher, archived)
            launcher_record = {
                "file": archived.name,
                "executed_path": str(launcher),
                "sha256": hashlib.sha256(archived.read_bytes()).hexdigest(),
            }
        for src in [
            pkg / "stage05_verify.py",
            project / "notebooks/v2/DINOv3_V2_Live_SSL_Assessment.ipynb",
        ]:
            shutil.copy2(src, temp / src.name)
        if log and Path(log).is_file():
            shutil.copyfile(log, temp / "slurm.out")
        if valid and stage["state"] == "complete" and worker_rc == 0:
            env = os.environ | {"CUDA_VISIBLE_DEVICES": "", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1"}
            replay = roots.guard(worker / "DINOv3_V2_Live_SSL_Assessment.replay.ipynb")
            plan = read(root / "plan.json")
            preset = "expanded-short" if plan["families"] == 63 else "first-comparison"
            if plan.get("registered_horizon", plan["horizon"]) == 2000:
                preset = "expanded-long" if plan["families"] == 63 else "core-long"
            view_env = env | {
                "STAGE05_MODE": "replay",
                "STAGE05_RUN_ID": run_id,
                "STAGE05_CONFIG": str(Path(config).resolve()),
                "STAGE05_PRESET": preset,
            }
            with roots.guard(temp / "notebook_replay.log").open("w") as stream:
                notebook = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "nbconvert",
                        "--to",
                        "notebook",
                        "--execute",
                        "--ExecutePreprocessor.kernel_name=dinoexplora-newdataset",
                        "--ExecutePreprocessor.startup_timeout=600",
                        "--ExecutePreprocessor.timeout=600",
                        "--output-dir",
                        str(worker),
                        "--output",
                        replay.name,
                        str(temp / "DINOv3_V2_Live_SSL_Assessment.ipynb"),
                    ],
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    env=view_env,
                    check=False,
                )
            if notebook.returncode == 0:
                shutil.copy2(replay, temp / replay.name)
            with roots.guard(temp / "independent_check.log").open("w") as stream:
                proc = subprocess.run(
                    [sys.executable, "-I", str(temp / "stage05_verify.py"), str(temp)],
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    env=env,
                    check=False,
                )
            verdict = proc.returncode or notebook.returncode or int(bool(changed_sources))
        if "STAGE05_JOB_STARTED" in os.environ:
            wall = time.time() - float(os.environ["STAGE05_JOB_STARTED"])
            resources = temp / "resource_use.csv"
            try:
                measurements = pd.read_csv(resources).to_dict("records")
            except (pd.errors.EmptyDataError, FileNotFoundError):
                measurements = []
            measurements.append(
                {
                    "run": run_id,
                    "phase": "allocation through verification",
                    "source_job": job,
                    "wall_seconds": wall,
                    "allocated_gpu_hours": wall / 3600,
                    "allocated_cpu_core_hours": wall * int(os.environ["SLURM_CPUS_PER_TASK"]) / 3600,
                }
            )
            write_csv(resources, pd.DataFrame(measurements), roots)
        write_json(
            temp / "snapshot.json",
            {
                "job": job,
                "worker_exit": worker_rc,
                "changed_sources": changed_sources,
                "launcher": launcher_record,
                "utc": now_utc(),
                "verification": (
                    "PASS" if verdict == 0 else "FAIL" if valid and stage["state"] == "complete" else "PENDING"
                ),
                "run_id": run_id,
                "plan_sha256": fingerprint(read(temp / "plan.json")) if valid else None,
            },
            roots,
        )
        sums = []
        for path in sorted(temp.rglob("*")):
            if path.is_file():
                with path.open("rb") as stream:
                    sha = hashlib.file_digest(stream, "sha256").hexdigest()
                sums.append(f"{sha}  ./{path.relative_to(temp)}\n")
        write_text(temp / "SHA256SUMS", "".join(sums), roots)
        for path in [*temp.rglob("*"), temp]:
            roots.guard(path).chmod(path.stat().st_mode & ~0o222)
        temp.rename(dest)
    print(f"Stage 5 snapshot {dest}, worker exit {worker_rc}, independent verification exit {verdict}", flush=True)
    return worker_rc or verdict


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("config")
    parser.add_argument("run_id")
    parser.add_argument("job")
    parser.add_argument("log")
    parser.add_argument("worker_rc", type=int)
    parser.add_argument("--launcher", help="actual batch script being executed by Slurm ($0 in the launcher)")
    raise SystemExit(snapshot(**vars(parser.parse_args())))
