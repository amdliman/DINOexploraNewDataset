"""V2 configuration, write routing and stage reports shared by every V2 action.

V1 is read-only evidence. Every V2 file is written through :meth:`V2Roots.guard`, which refuses any path outside the
three V2 roots of ``configs/pilot_v2.yaml`` (``reports/v2``, ``outputs/runs/v2`` and the V2 dataset root).

.. code-block:: python

    cfg = load_v2_config("configs/pilot_v2.yaml")
    roots = v2_roots(cfg)
    write_csv(roots.stage_dir(0) / "v1_evidence.csv", table, roots)
"""

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dinoexplora_pilot.audit import sha256_file
from dinoexplora_pilot.config import PROJECT_ROOT, load_config
from dinoexplora_pilot.reporting import STATUSES, CheckRow, check_table, replace_atomically

DEFAULT_V2_CONFIG = PROJECT_ROOT / "configs" / "pilot_v2.yaml"
V2_SECTIONS = ("v2", "v1", "audit", "cohort", "planning")
# V1's keyed-draw prefix (views.stream_rng): reproducing a V1 resample needs the same key text.
V1_STREAM_PREFIX = "pilot-views-v1"


def load_v2_config(path: Path | str = DEFAULT_V2_CONFIG) -> dict[str, Any]:
    """Read ``configs/pilot_v2.yaml`` and check its V2 sections, V2 roots and the pinned V1 configuration.

    Raises
    ------
    ValueError
        If a V2 section is missing, a V2 root overlaps a V1 root, or the V1 configuration changed.

    .. code-block:: python

        cfg = load_v2_config()
    """
    cfg = load_config(path)
    missing = [s for s in V2_SECTIONS if s not in cfg]
    if missing:
        raise ValueError(f"{path}: missing V2 sections {missing}")
    v2_roots(cfg)
    found = sha256_file(cfg["v1"]["config"])
    if found != cfg["v1"]["config_sha256"]:
        raise ValueError(f"{cfg['v1']['config']}: SHA-256 {found[:12]} differs from the pinned "
                         f"{cfg['v1']['config_sha256'][:12]} (V1 is read-only)")
    return cfg


def _inside(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


@dataclass(frozen=True)
class V2Roots:
    """The only directories V2 code may write to, and the V1 roots it must leave untouched.

    .. code-block:: python

        roots.guard(roots.stage_dir(0) / "checks.csv")   # returns the resolved path
    """

    reports: Path
    runs: Path
    data: Path
    read_only: tuple[Path, ...]

    def stage_dir(self, stage: int) -> Path:
        """``reports/v2/stage_NN``.

        .. code-block:: python

            roots.stage_dir(0)
        """
        return self.reports / f"stage_{stage:02d}"

    def guard(self, path: Path | str) -> Path:
        """The resolved ``path`` if it lies inside a V2 root and outside every V1 root.

        Raises
        ------
        PermissionError
            For any other target.

        .. code-block:: python

            target = roots.guard(roots.data / "registry" / "families.csv")
        """
        resolved = Path(path).resolve()
        if not any(_inside(resolved, root) for root in (self.reports, self.runs, self.data)):
            raise PermissionError(f"V2 writes only under {self.reports}, {self.runs} or {self.data}; refused {resolved}")
        if any(_inside(resolved, root) for root in self.read_only):
            raise PermissionError(f"{resolved} lies in a read-only V1 root")
        return resolved


def v2_roots(cfg: Mapping[str, Any]) -> V2Roots:
    """The V2 write roots of the configuration, checked to be disjoint from every V1 root.

    Raises
    ------
    ValueError
        If a V2 root equals, contains or lies inside a V1 read-only root.

    .. code-block:: python

        roots = v2_roots(cfg)
    """
    roots = {k: Path(v).resolve() for k, v in cfg["v2"]["roots"].items()}
    read_only = tuple(Path(p).resolve() for p in cfg["v1"]["read_only"])
    clashes = [f"{name}={root} / {v1}" for name, root in roots.items() for v1 in read_only
               if _inside(root, v1) or _inside(v1, root)]
    if clashes:
        raise ValueError(f"V2 roots overlap V1 roots: {clashes}")
    return V2Roots(roots["reports"], roots["runs"], roots["data"], read_only)


def fingerprint(value: object) -> str:
    """SHA-256 of the canonical JSON of ``value``: V1's ``execution.fingerprint`` of plans, protocols and locks.

    .. code-block:: python

        fingerprint(json.loads(Path("run_plan.json").read_text())["plan"])   # 'dd3692ef6e37...'
    """
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def v1_stream_rng(stream: str, seed: int, rank: int, *key: Any) -> np.random.Generator:
    """V1's keyed generator (``views.stream_rng``) without importing torch: PCG64 seeded from the key's SHA-256.

    .. code-block:: python

        picks = v1_stream_rng("evaluation", 0, 0, "stage08-group-bootstrap").integers(0, 14, size=(2000, 14))
    """
    text = ":".join([V1_STREAM_PREFIX, stream, str(int(seed)), str(int(rank)), *map(str, key)])
    return np.random.default_rng(int.from_bytes(hashlib.sha256(text.encode()).digest()[:16], "little"))


def keyed_rank(version: str, seed: int, purpose: str, key: str) -> str:
    """Order-independent pseudo-random rank: SHA-256 hex of ``[version, seed, purpose, key]``.

    Sorting by it selects the same items whatever the order of, or the other members in, a candidate list.

    .. code-block:: python

        ranked = sorted(families, key=lambda f: keyed_rank("v2-cohort-v1", 0, "fresh_test", f))
    """
    return hashlib.sha256(json.dumps([version, seed, purpose, key]).encode()).hexdigest()


def table_sha256(table: pd.DataFrame) -> str:
    """SHA-256 of a table's CSV text (header, LF, no index), the digest published for split manifests.

    .. code-block:: python

        table_sha256(split[["family_id", "role"]].sort_values("family_id"))
    """
    return hashlib.sha256(table.to_csv(index=False, lineterminator="\n").encode()).hexdigest()


def clean(value: Any) -> Any:
    """JSON-safe copy: NumPy scalars become Python values, NaN and infinities become None.

    .. code-block:: python

        json.dumps(clean({"ap": np.float64("nan")}))   # '{"ap": null}'
    """
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, list | tuple | np.ndarray):
        return [clean(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


def write_text(path: Path, text: str, roots: V2Roots) -> str:
    """Write ``text`` atomically to a guarded V2 path; return its SHA-256.

    .. code-block:: python

        write_text(roots.stage_dir(0) / "note.md", "...", roots)
    """
    target = roots.guard(path)
    replace_atomically(target, text)
    return hashlib.sha256(text.encode()).hexdigest()


def write_csv(path: Path, table: pd.DataFrame, roots: V2Roots) -> str:
    """Write a table as CSV (LF, no index) to a guarded V2 path; return the file's SHA-256.

    .. code-block:: python

        write_csv(roots.stage_dir(0) / "patch_offsets.csv", offsets, roots)
    """
    return write_text(path, table.to_csv(index=False, lineterminator="\n"), roots)


def write_json(path: Path, value: Any, roots: V2Roots) -> str:
    """Write JSON (indented, no NaN) to a guarded V2 path; return the file's SHA-256.

    .. code-block:: python

        write_json(roots.stage_dir(0) / "cohort_plan.json", plan, roots)
    """
    return write_text(path, json.dumps(clean(value), indent=2, allow_nan=False) + "\n", roots)


def now_utc() -> str:
    """Current UTC time, ISO 8601 to the second.

    .. code-block:: python

        now_utc()   # '2026-12-06T01:02:03+00:00'
    """
    return datetime.now(UTC).isoformat(timespec="seconds")


def write_stage(roots: V2Roots, stage: int, title: str, rows: Sequence[CheckRow], extra: Mapping[str, Any]
                ) -> tuple[Path, Path]:
    """Write ``reports/v2/stage_NN/checks.csv`` and ``stage.json`` from the same acceptance rows.

    Parameters
    ----------
    roots : V2Roots
        The V2 write roots.
    stage : int
        Stage number.
    title : str
        Stage title.
    rows : Sequence[CheckRow]
        One row per acceptance ID (expected, observed, status, identities, evidence paths).
    extra : Mapping[str, Any]
        Further JSON fields: scientific outcomes, departures, next action.

    .. code-block:: python

        write_stage(roots, 0, "Reproduce V1 and reserve new materials", rows, {"outcomes": {...}})
    """
    ids = [row.id for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate check IDs {ids}")
    folder = roots.stage_dir(stage)
    csv_path, json_path = folder / "checks.csv", folder / "stage.json"
    write_csv(csv_path, check_table(list(rows)), roots)
    payload = {"stage": stage, "title": title, "written_utc": now_utc(),
               "summary": {status: sum(row.status == status for row in rows) for status in STATUSES},
               "checks": [asdict(row) for row in rows], **dict(extra)}
    write_json(json_path, payload, roots)
    return csv_path, json_path
