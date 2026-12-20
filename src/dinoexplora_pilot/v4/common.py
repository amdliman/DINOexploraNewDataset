"""V4 configuration, guarded atomic writes, resumable unit receipts, wall-time deadline and the progress summary.

Every V4 file is written through :meth:`Roots.guard`, which resolves symlinks and refuses any target outside the three
V4 roots or inside a read-only V1-V3 root. A *unit* is one resumable piece of work (one SSL trajectory, one encoder's
evaluation, ...). :class:`Ledger` stores a receipt per unit with the unit's identity hash (configuration, code and
data it depends on) and the digests of its outputs. A completed unit is skipped only if its identity is unchanged
and every output still has its recorded digest; an expensive unit with a different identity fails closed.

.. code-block:: python

    cfg = load_v4_config()
    roots = v4_roots(cfg)
    ledger = Ledger(roots.runs / "v4-abc" / "units", roots)
    if not ledger.done("prepare", identity):
        ledger.seal("prepare", identity, [path])
"""

import copy
import hashlib
import io
import json
import math
import os
import subprocess
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from dinoexplora_pilot.config import PROJECT_ROOT, load_config

DEFAULT_V4_CONFIG = PROJECT_ROOT / "configs" / "pilot_v4.yaml"
PACKAGE = Path(__file__).resolve().parent
WALLTIME_EXIT = 75   # exit status of a clean wall-time stop (the next chained job resumes)


class V4Error(RuntimeError):
    """A failed integrity, leakage or validity check: the workflow stops (fail closed)."""


class WalltimeStop(RuntimeError):
    """Not enough wall time is left for the next unit; state is saved and the chained job resumes."""


def require(condition: object, message: str) -> None:
    """Raise :class:`V4Error` unless ``condition`` holds.

    .. code-block:: python

        require(len(train) == 1575, "training frames differ")
    """
    if not condition:
        raise V4Error(message)


def log(message: str) -> None:
    """Print one time-stamped progress line (UTC).

    .. code-block:: python

        log("SSL s0/M2 update 100")
    """
    print(f"[{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}] {message}", flush=True)


# ---------------------------------------------------------------------------------------------------------------------
# Hashing
# ---------------------------------------------------------------------------------------------------------------------


def _plain(value: Any) -> Any:
    """JSON-ready copy: numpy scalars and arrays, tuples, paths and sets become plain values."""
    if isinstance(value, Mapping):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted(_plain(v) for v in value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def fingerprint(value: Any) -> str:
    """SHA-256 of the canonical JSON of ``value``.

    .. code-block:: python

        fingerprint({"seed": 0, "ids": ["a", "b"]})
    """
    return hashlib.sha256(json.dumps(_plain(value), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def sha256_file(path: Path | str) -> str:
    """SHA-256 of a file's bytes, read in 8 MiB chunks.

    .. code-block:: python

        sha256_file("configs/pilot.yaml")
    """
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def code_digest(names: Iterable[str]) -> dict[str, str]:
    """SHA-256 of package source files (relative to ``src/dinoexplora_pilot``), for unit identities.

    .. code-block:: python

        code_digest(["ssl.py", "v4/model.py"])
    """
    root = PACKAGE.parent
    return {n: sha256_file(root / n) for n in sorted(names)}


def git_state() -> dict[str, Any]:
    """Revision, branch and a digest of uncommitted changes of the project checkout (read-only Git calls).

    .. code-block:: python

        git_state()["revision"]
    """

    def run(*args: str) -> str:
        try:
            return subprocess.run(["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=False,
                                  timeout=60).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return ""

    diff = run("diff", "HEAD")
    status = run("status", "--porcelain")
    return {"revision": run("rev-parse", "HEAD"), "branch": run("rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": bool(status), "status": status.splitlines()[:200],
            "diff_sha256": hashlib.sha256(diff.encode()).hexdigest()}


# ---------------------------------------------------------------------------------------------------------------------
# Configuration and roots
# ---------------------------------------------------------------------------------------------------------------------


def deep_merge(base: Mapping[str, Any], overlay: Mapping[str, Any]) -> dict[str, Any]:
    """A copy of ``base`` with ``overlay`` merged in recursively (overlay wins).

    .. code-block:: python

        deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"c": 3}})   # {"a": {"b": 1, "c": 3}}
    """
    out = copy.deepcopy(dict(base))
    for key, value in overlay.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_v4_config(path: Path | str = DEFAULT_V4_CONFIG, profile: str = "production") -> dict[str, Any]:
    """Read ``configs/pilot_v4.yaml`` and apply one budget profile.

    Raises
    ------
    V4Error
        If the project differs from the imported package, the profile is unknown or the pinned V1 config changed.

    .. code-block:: python

        cfg = load_v4_config(profile="check")
    """
    raw = yaml.safe_load(Path(path).read_text())
    require(Path(raw["paths"]["project"]) == PROJECT_ROOT, f"{path}: paths.project is not {PROJECT_ROOT}")
    require(profile in raw["profiles"], f"unknown profile {profile!r}")
    cfg = deep_merge({k: v for k, v in raw.items() if k != "profiles"}, raw["profiles"][profile] or {})
    cfg["profile"] = profile
    cfg["config_path"] = str(Path(path).resolve())
    require(sha256_file(cfg["paths"]["v1_config"]) == cfg["paths"]["v1_config_sha256"], "the V1 config changed")
    return cfg


def v1_config(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """The pinned V1 configuration (data readers, backbone, SSL recipe, head optimizer).

    .. code-block:: python

        v1 = v1_config(cfg)
    """
    return load_config(cfg["paths"]["v1_config"])


def scientific_config(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """The sections that define the experiment (everything except paths, environment and Slurm settings).

    .. code-block:: python

        fingerprint(scientific_config(cfg))
    """
    keep = ("population", "ssl", "representation", "head", "evaluation", "decision", "profile")
    return {k: cfg[k] for k in keep if k in cfg}


@dataclass(frozen=True)
class Roots:
    """The V4 write roots and the read-only roots it must never write into.

    .. code-block:: python

        path = roots.guard(roots.reports / run_id / "REPORT.md")
    """

    reports: Path
    runs: Path
    data: Path
    read_only: tuple[Path, ...] = ()

    def guard(self, path: Path | str) -> Path:
        """``path`` resolved, after refusing a target outside the V4 roots or inside a read-only root.

        .. code-block:: python

            roots.guard(roots.runs / "x.pt")
        """
        target = Path(path).resolve()
        allowed = [r.resolve() for r in (self.reports, self.runs, self.data)]
        require(any(target == r or r in target.parents for r in allowed), f"refused write outside V4 roots: {target}")
        for r in self.read_only:
            r = r.resolve()
            require(not (target == r or r in target.parents), f"refused write inside read-only root: {target}")
        return target


def v4_roots(cfg: Mapping[str, Any]) -> Roots:
    """The roots of the configuration.

    .. code-block:: python

        roots = v4_roots(cfg)
    """
    r = cfg["v4"]["roots"]
    return Roots(Path(r["reports"]), Path(r["runs"]), Path(r["data"]),
                 tuple(Path(p) for p in cfg["v4"].get("read_only", [])))


# ---------------------------------------------------------------------------------------------------------------------
# Guarded atomic writes
# ---------------------------------------------------------------------------------------------------------------------


def _atomic(path: Path | str, roots: Roots, payload: bytes) -> Path:
    target = roots.guard(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    tmp.write_bytes(payload)
    os.replace(tmp, target)
    return target


def write_bytes(path: Path | str, payload: bytes, roots: Roots) -> Path:
    """Write bytes atomically (temporary file, then rename).

    .. code-block:: python

        write_bytes(roots.runs / "a.bin", b"...", roots)
    """
    return _atomic(path, roots, payload)


def write_text(path: Path | str, text: str, roots: Roots) -> Path:
    """Write UTF-8 text atomically.

    .. code-block:: python

        write_text(out / "REPORT.md", text, roots)
    """
    return _atomic(path, roots, text.encode())


def write_json(path: Path | str, value: Any, roots: Roots) -> Path:
    """Write indented, key-sorted JSON atomically.

    .. code-block:: python

        write_json(out / "decision.json", decision, roots)
    """
    return _atomic(path, roots, (json.dumps(_plain(value), indent=2, sort_keys=True) + "\n").encode())


def read_json(path: Path | str) -> Any:
    """Parse a JSON file.

    .. code-block:: python

        manifest = read_json(out / "manifest.json")
    """
    return json.loads(Path(path).read_text())


def write_csv(path: Path | str, table: pd.DataFrame, roots: Roots) -> Path:
    """Write a CSV table atomically (no index, round-trip float formatting).

    .. code-block:: python

        write_csv(out / "tables/contrasts.csv", contrasts, roots)
    """
    return _atomic(path, roots, table.to_csv(index=False).encode())


def write_parquet(path: Path | str, table: pd.DataFrame, roots: Roots) -> Path:
    """Write a zstd Parquet table atomically.

    .. code-block:: python

        write_parquet(out / "frames.parquet", frames, roots)
    """
    buffer = io.BytesIO()
    table.reset_index(drop=True).to_parquet(buffer, index=False, compression="zstd")
    return _atomic(path, roots, buffer.getvalue())


def write_npz(path: Path | str, arrays: Mapping[str, np.ndarray], roots: Roots) -> Path:
    """Write a compressed NPZ archive atomically.

    .. code-block:: python

        write_npz(out / "draws.npz", {"irap": draws}, roots)
    """
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **{k: np.asarray(v) for k, v in arrays.items()})
    return _atomic(path, roots, buffer.getvalue())


def torch_save(path: Path | str, obj: Any, roots: Roots) -> Path:
    """``torch.save`` atomically.

    .. code-block:: python

        torch_save(run / "ckpt.pt", state, roots)
    """
    import torch

    buffer = io.BytesIO()
    torch.save(obj, buffer)
    return _atomic(path, roots, buffer.getvalue())


# ---------------------------------------------------------------------------------------------------------------------
# Receipts, deadline and progress
# ---------------------------------------------------------------------------------------------------------------------


class Ledger:
    """Receipts of completed units: identity hash plus the SHA-256 of every output file.

    ``recompute`` units (cheap, derived outputs) whose identity changed are marked stale and recomputed; any other
    unit with a changed identity fails closed, so expensive state is never silently mixed across code or data.

    .. code-block:: python

        ledger = Ledger(run_dir / "units", roots)
        if not ledger.done("ssl/s0/M2", identity):
            ...
            ledger.seal("ssl/s0/M2", identity, outputs)
    """

    def __init__(self, folder: Path, roots: Roots) -> None:
        self.folder, self.roots = Path(folder), roots

    def path(self, key: str) -> Path:
        """Receipt file of a unit key.

        .. code-block:: python

            ledger.path("ssl/s0/M2")
        """
        return self.folder / (key.replace("/", "__") + ".json")

    def done(self, key: str, identity: str, recompute: bool = False) -> bool:
        """True if the unit completed with this identity and its outputs are intact.

        Raises
        ------
        V4Error
            If a non-recomputable unit completed with another identity, or an output changed after sealing.

        .. code-block:: python

            ledger.done("prepare", identity)
        """
        p = self.path(key)
        if not p.exists():
            return False
        receipt = read_json(p)
        if receipt["identity"] != identity:
            if recompute:
                os.replace(p, p.with_suffix(f".stale{int(time.time())}.json"))
                return False
            raise V4Error(f"unit {key} completed with identity {receipt['identity'][:12]}, not {identity[:12]}: "
                          "the code, data or configuration it depends on changed. Start a new run ID.")
        for name, digest in receipt["outputs"].items():
            if not Path(name).exists() or sha256_file(name) != digest:
                if recompute:
                    os.replace(p, p.with_suffix(f".stale{int(time.time())}.json"))
                    return False
                raise V4Error(f"unit {key}: output {name} changed or vanished after sealing")
        return True

    def seal(self, key: str, identity: str, outputs: Sequence[Path | str], extra: Mapping[str, Any] | None = None
             ) -> None:
        """Record a completed unit.

        .. code-block:: python

            ledger.seal("prepare", identity, [manifest_path])
        """
        write_json(self.path(key), {"key": key, "identity": identity, "sealed_utc": utc_now(),
                                    "outputs": {str(Path(o).resolve()): sha256_file(o) for o in outputs},
                                    "extra": dict(extra or {})}, self.roots)

    def completed(self) -> list[str]:
        """Keys of every sealed unit.

        .. code-block:: python

            ledger.completed()
        """
        return sorted(read_json(p)["key"] for p in self.folder.glob("*.json") if ".stale" not in p.name)


def utc_now() -> str:
    """The current UTC time as ISO 8601.

    .. code-block:: python

        utc_now()   # '2026-12-20T18:00:00Z'
    """
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


@dataclass
class Deadline:
    """Wall-time budget of the current allocation (seconds since the epoch; ``inf`` without one).

    .. code-block:: python

        deadline = Deadline.from_env()
        deadline.require(600, "head fits of M1_s0")
    """

    end: float = math.inf
    margin: float = 600.0

    @classmethod
    def from_env(cls) -> "Deadline":
        """``V4_DEADLINE`` (epoch seconds, set by the batch script) and ``V4_MARGIN`` (seconds).

        .. code-block:: python

            Deadline.from_env().remaining()
        """
        end = float(os.environ.get("V4_DEADLINE", "inf"))
        return cls(end, float(os.environ.get("V4_MARGIN", "600")))

    def remaining(self) -> float:
        """Seconds left before the margin.

        .. code-block:: python

            deadline.remaining()
        """
        return self.end - time.time() - self.margin

    def require(self, seconds: float, what: str) -> None:
        """Raise :class:`WalltimeStop` unless ``seconds`` fit before the margin.

        .. code-block:: python

            deadline.require(120, "scoring")
        """
        if self.remaining() < seconds:
            raise WalltimeStop(f"{what} needs ~{seconds:.0f} s, {max(self.remaining(), 0):.0f} s left")


@dataclass
class Progress:
    """The single progress summary: completed units, remaining units, job IDs, runtime and the next action.

    .. code-block:: python

        progress = Progress(run_dir / "PROGRESS.md", roots, run_id)
        progress.update(ledger.completed(), planned, "SSL s0/M2")
    """

    path: Path
    roots: Roots
    run_id: str
    started: float = field(default_factory=time.time)

    def update(self, completed: Sequence[str], planned: Sequence[str], current: str, note: str = "") -> None:
        """Rewrite the summary.

        .. code-block:: python

            progress.update(done, planned, "evaluate M1_s0")
        """
        jobs_file = self.path.parent / "jobs.txt"
        jobs = jobs_file.read_text().split() if jobs_file.exists() else []
        remaining = [u for u in planned if u not in set(completed)]
        lines = [f"# V4 progress: {self.run_id}", "", f"- Updated: {utc_now()}",
                 f"- Slurm job IDs (this run): {', '.join(jobs) or 'none recorded'}",
                 f"- This process: {time.time() - self.started:.0f} s on {os.uname().nodename}",
                 f"- Current unit: {current}",
                 f"- Next automatic action: {note or ('continue with ' + remaining[0] if remaining else 'none')}",
                 f"- Completed units ({len(completed)}): " + (", ".join(completed) or "none"),
                 f"- Remaining units ({len(remaining)}): " + (", ".join(remaining) or "none"), ""]
        write_text(self.path, "\n".join(lines), self.roots)
