"""V3 configuration, guarded writes and small file helpers shared by every V3 action.

V1 and V2 are read-only evidence. Every V3 file is written through :meth:`V3Roots.guard`. It resolves symlinks first,
then refuses any path outside the three V3 roots of ``configs/pilot_v3.yaml`` or inside a V1/V2 root.

.. code-block:: python

    cfg = load_v3_config("configs/pilot_v3.yaml")
    roots = v3_roots(cfg)
    write_csv(roots.reports / "stage_01" / "job_1" / "scores.csv", table, roots)
"""

import hashlib
import json
import os
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from dinoexplora_pilot.audit import sha256_file
from dinoexplora_pilot.config import PROJECT_ROOT
from dinoexplora_pilot.reporting import replace_atomically
from dinoexplora_pilot.v2.common import clean, fingerprint

DEFAULT_V3_CONFIG = PROJECT_ROOT / "configs" / "pilot_v3.yaml"
REQUIRED = ("paths", "environment", "v3", "stage01")
# Engineering acceptance and scientific decisions are kept apart (prompt Section 3.2).
ENGINEERING = ("PASS", "FAIL", "PENDING", "NOT_APPLICABLE")
SCIENTIFIC = ("ADVANCE", "REPAIR", "NO_MEANINGFUL_GAIN", "INCONCLUSIVE", "PENDING")

__all__ = ["DEFAULT_V3_CONFIG", "ENGINEERING", "SCIENTIFIC", "V3Roots", "clean", "fingerprint", "git_state",
           "load_v3_config", "read_json", "require", "sha256_file", "v3_roots", "write_csv", "write_json",
           "write_parquet", "write_text"]


def require(condition: object, message: str) -> None:
    """Raise ``ValueError(message)`` unless ``condition`` holds.

    .. code-block:: python

        require(len(frames) == 525, "development frames differ")
    """
    if not condition:
        raise ValueError(message)


def read_json(path: Path | str) -> Any:
    """Parse a JSON file.

    .. code-block:: python

        plan = read_json(source / "plan.json")
    """
    return json.loads(Path(path).read_text())


def load_v3_config(path: Path | str = DEFAULT_V3_CONFIG) -> dict[str, Any]:
    """Read ``configs/pilot_v3.yaml``; check its sections, project root, roots and the pinned V2 configuration.

    Raises
    ------
    ValueError
        If a section is missing, the project differs from the imported package, a V3 root overlaps a read-only root,
        or the V2 configuration changed.

    .. code-block:: python

        cfg = load_v3_config()
    """
    cfg = yaml.safe_load(Path(path).read_text())
    missing = [s for s in REQUIRED if s not in cfg]
    require(not missing, f"{path}: missing sections {missing}")
    # Jobs and notebooks must resolve code and configuration from the same project tree.
    require(Path(cfg["paths"]["project"]) == PROJECT_ROOT,
            f"{path}: paths.project is {cfg['paths']['project']}, but the package lives in {PROJECT_ROOT}")
    v3_roots(cfg)
    found = sha256_file(cfg["paths"]["v2_config"])
    require(found == cfg["paths"]["v2_config_sha256"],
            f"{cfg['paths']['v2_config']}: SHA-256 {found[:12]} differs from the pinned "
            f"{cfg['paths']['v2_config_sha256'][:12]} (V2 is read-only)")
    return cfg


def _inside(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


@dataclass(frozen=True)
class V3Roots:
    """The only directories V3 may write to, and the V1/V2 roots it must leave untouched.

    .. code-block:: python

        target = roots.guard(roots.reports / "stage_01" / "job_1" / "plan.json")
    """

    reports: Path
    runs: Path
    data: Path
    read_only: tuple[Path, ...]

    def guard(self, path: Path | str) -> Path:
        """The fully resolved ``path`` if it lies inside a V3 root and outside every read-only root.

        Resolving first means a symlink inside a V3 root that points into V1/V2 is refused.

        Raises
        ------
        PermissionError
            For any other target.

        .. code-block:: python

            roots.guard(roots.reports / "stage_01" / "x.csv")
        """
        resolved = Path(path).resolve()
        if not any(_inside(resolved, root) for root in (self.reports, self.runs, self.data)):
            raise PermissionError(f"V3 writes only under {self.reports}, {self.runs} or {self.data}; "
                                  f"refused {resolved}")
        if any(_inside(resolved, root) for root in self.read_only):
            raise PermissionError(f"{resolved} lies in a read-only V1/V2 root")
        return resolved


def v3_roots(cfg: Mapping[str, Any]) -> V3Roots:
    """The V3 write roots, checked to be disjoint from every read-only V1/V2 root.

    Raises
    ------
    ValueError
        If a V3 root equals, contains or lies inside a read-only root.

    .. code-block:: python

        roots = v3_roots(cfg)
    """
    roots = {k: Path(v).resolve() for k, v in cfg["v3"]["roots"].items()}
    read_only = tuple(Path(p).resolve() for p in cfg["v3"]["read_only"])
    clashes = [f"{name}={root} / {old}" for name, root in roots.items() for old in read_only
               if _inside(root, old) or _inside(old, root)]
    require(not clashes, f"V3 roots overlap read-only roots: {clashes}")
    return V3Roots(roots["reports"], roots["runs"], roots["data"], read_only)


def write_text(path: Path, text: str, roots: V3Roots) -> str:
    """Write ``text`` atomically to a guarded V3 path; return its SHA-256.

    .. code-block:: python

        write_text(out / "REPORT.md", "# Stage 1A\\n", roots)
    """
    target = roots.guard(path)
    replace_atomically(target, text)
    return hashlib.sha256(text.encode()).hexdigest()


def write_csv(path: Path, table: pd.DataFrame, roots: V3Roots) -> str:
    """Write a table as CSV (LF, no index) to a guarded V3 path; return the file's SHA-256.

    .. code-block:: python

        write_csv(out / "scores.csv", scores, roots)
    """
    return write_text(path, table.to_csv(index=False, lineterminator="\n"), roots)


def write_json(path: Path, value: Any, roots: V3Roots) -> str:
    """Write JSON (indented, NaN and infinities as null) to a guarded V3 path; return its SHA-256.

    .. code-block:: python

        write_json(out / "plan.json", plan, roots)
    """
    return write_text(path, json.dumps(clean(value), indent=2, allow_nan=False) + "\n", roots)


def write_parquet(path: Path, table: pd.DataFrame, roots: V3Roots) -> str:
    """Write a Zstandard Parquet table atomically to a guarded V3 path; return the file's SHA-256.

    .. code-block:: python

        write_parquet(out / "evidence" / "references.parquet", references, roots)
    """
    target = roots.guard(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp")
    pq.write_table(pa.Table.from_pandas(table, preserve_index=False), temporary, compression="zstd",
                   row_group_size=1_000_000)
    os.replace(temporary, target)
    return sha256_file(target)


def git_state(project: Path = PROJECT_ROOT) -> dict[str, Any]:
    """Current commit and the porcelain list of changed files (recorded, never modified).

    .. code-block:: python

        git_state()["commit"]
    """
    def run(*args: str) -> str:
        try:
            return subprocess.run(["git", "-C", str(project), *args], capture_output=True, text=True,
                                  check=True).stdout
        except (OSError, subprocess.CalledProcessError) as error:
            return f"unavailable: {error}"

    return {"commit": run("rev-parse", "HEAD").strip(), "dirty": run("status", "--porcelain").splitlines()}
