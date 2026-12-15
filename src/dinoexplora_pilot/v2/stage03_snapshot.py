"""Publish evidence from a single Stage 3 bulk allocation, including validated write-once inputs on retries."""

import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

from dinoexplora_pilot.audit import sha256_file
from dinoexplora_pilot.v2.common import V2Roots, load_v2_config, v2_roots, write_text


def bulk_path(roots: V2Roots, path: Path) -> Path:
    """Guard a bulk destination and refuse redirects into another dataset or evidence directory."""
    guarded = roots.guard(path)
    if guarded != path:
        raise ValueError(f"redirected bulk path: {path} -> {guarded}")
    return guarded


def guard_tree(roots: V2Roots, path: Path) -> Path:
    """Check the existing tree before handing its root to a writer such as the V1 stack generator."""
    path = bulk_path(roots, path)
    for directory, children, files in path.walk():
        for name in children + files:
            child = directory / name
            if child.is_symlink():
                raise ValueError(f"symlink in bulk output: {child}")
    return path


def destination(roots: V2Roots, job_id: str) -> Path:
    if not job_id.isascii() or not job_id.isdecimal():
        raise ValueError(f"invalid Slurm job ID {job_id!r}")
    path = bulk_path(roots, roots.stage_dir(3) / f"job_{job_id}")
    if path.exists():
        raise FileExistsError(f"job evidence already exists: {path}")
    return path


def snapshot(config: Path, job_id: str, marker: Path, log: Path) -> Path:
    cfg = load_v2_config(config)
    roots = v2_roots(cfg)
    dest = destination(roots, job_id)
    out = guard_tree(roots, dest.parent / "bulk")
    version = cfg["data_plan"]["bulk"]["version"]
    data = bulk_path(roots, roots.data / "bulk" / version)
    labels = bulk_path(roots, roots.data / "labels" / "bulk" / version)
    started = roots.guard(marker).stat().st_mtime_ns
    sources = {}

    def include(path: Path, relative: Path, digest: str | None = None, *, frozen: bool = False) -> None:
        bulk_path(roots, path)
        if not path.is_file():
            raise FileNotFoundError(path)
        if frozen:
            if digest is None or path.stat().st_mode & 0o222:
                raise ValueError(f"expected a read-only file with a current digest: {path}")
        elif path.stat().st_mtime_ns <= started:
            raise ValueError(f"stale file predating this job: {path}")
        sources[relative] = (path, digest)

    gen_path, stage_path = out / "generate.json", out / "stage.json"
    gen = json.loads(gen_path.read_text())
    stage = json.loads(stage_path.read_text())
    bulk = stage["bulk"]
    if (gen["slurm_job_id"] != job_id or bulk["slurm_job_id"] != job_id
            or gen["config"]["sha256"] != sha256_file(config) or gen["manifest"] != bulk["manifest"]
            or gen["bulk_version"] != version or Path(gen["manifest"]["path"]) != data / "manifest.parquet"):
        raise ValueError("generation, stage, manifest or configuration belongs to a different run")

    for name, digest in bulk["tables"].items():
        include(out / f"{name}.csv", Path("bulk") / f"{name}.csv", digest)
    for name in ("generate.json", "stage.json", "checks.csv", "bulk_stacks.csv", "bulk_structures.csv",
                 "bulk_pools.csv", "quartet_examples.npz", "v2_stage03_bulk_check.executed.ipynb"):
        include(out / name, Path("bulk") / name)
    check_b = next(check for check in stage["checks"] if check["id"] == "V2-03B")
    for item in check_b["evidence"]:
        path = Path(item)
        if path.suffix == ".png":
            include(path, Path("bulk") / path.relative_to(out))
    actual_reports = {path.relative_to(out.parent) for path in out.rglob("*") if path.is_file()}
    if extra := actual_reports - sources.keys():
        raise ValueError(f"stale or unexpected report files: {sorted(map(str, extra))}")
    # The config is a read-only input outside the data roots. Its digest is set by generate.
    sources[Path("data/pilot_v2.yaml")] = (config, gen["config"]["sha256"])
    include(data / "generate.json", Path("data/generate.json"), sha256_file(gen_path))
    include(data / "manifest.parquet", Path("data/manifest.parquet"), gen["manifest"]["sha256"])
    for name in ("frames_csv", "validation_frames_csv", "target_weight"):
        entry = bulk["target_fingerprints"][name]
        path = Path(entry["path"])
        if path.parent != labels:
            raise ValueError(f"unexpected fingerprint path: {path}")
        include(path, Path("data") / path.name, entry["sha256"], frozen=True)
    for item in gen["structures"]:
        path = Path(item["path"]).with_suffix(".json")
        if path != roots.data / "structures/v2-orient-v1" / item["parent_uuid"] / f"{item['uuid']}.json":
            raise ValueError(f"unexpected structure sidecar: {path}")
        include(path, Path("data/structures") / path.name, item["sidecar_sha256"], frozen=True)
    include(log, Path(log.name))

    # Validate the copied bytes before making a complete directory visible as job_<id>.
    with tempfile.TemporaryDirectory(prefix=f".job_{job_id}-", dir=dest.parent) as scratch:
        temp = bulk_path(roots, Path(scratch))
        sums = []
        for relative, (source, expected) in sorted(sources.items()):
            target = bulk_path(roots, temp / relative)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            digest = sha256_file(target)
            if expected is not None and digest != expected:
                raise ValueError(f"content differs from this job's record: {source}")
            sums.append(f"{digest}  ./{relative}\n")
        write_text(temp / "SHA256SUMS", "".join(sums), roots)
        for path in temp.rglob("*"):
            path.chmod(path.stat().st_mode & ~0o222)
        temp.chmod(dest.parent.stat().st_mode & 0o555)
        temp.rename(destination(roots, job_id))
    return dest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["start", "snapshot"])
    parser.add_argument("config", type=Path)
    parser.add_argument("job_id")
    parser.add_argument("--marker", type=Path)
    parser.add_argument("--log", type=Path)
    args = parser.parse_args()
    if args.action == "start":
        cfg = load_v2_config(args.config)
        roots = v2_roots(cfg)
        dest = destination(roots, args.job_id)
        if dest.parent != Path(cfg["paths"]["project"]) / "reports/v2/stage_03":
            raise ValueError("configured report root differs from the Slurm output directory")
        guard_tree(roots, dest.parent / "bulk")
        bulk_path(roots, dest.parent / "bulk/v2_stage03_bulk_check.executed.ipynb")
        fd, marker = tempfile.mkstemp(prefix=f".bulk-{args.job_id}-", dir=dest.parent)
        os.close(fd)
        print(marker)
    else:
        if not args.marker or not args.log:
            parser.error("snapshot requires --marker and --log")
        print(snapshot(args.config, args.job_id, args.marker, args.log))


if __name__ == "__main__":
    main()
