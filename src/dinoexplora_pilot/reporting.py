"""Stage check tables: ``reports/stage_NN/checks.csv`` and ``reports/stage_NN.json`` with the same rows."""

import json
import os
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

STATUSES = ("PASS", "FAIL", "PENDING")
COLUMNS = ("id", "status", "expected", "observed", "inputs", "evidence", "notes")


@dataclass
class CheckRow:
    """One **Done when** item of a stage.

    Parameters
    ----------
    id : str
        Stage check ID, e.g. ``"S0-02"``.
    status : str
        ``"PASS"``, ``"FAIL"`` or ``"PENDING"``.
    expected, observed : str
        What the check requires and what was measured.
    inputs : dict[str, Any]
        Identities of the inputs and configuration (paths, digests, versions).
    evidence : list[str]
        Paths of the saved evidence.
    notes : str
        Departures from the plan or the reason a check is pending.

    .. code-block:: python

        row = CheckRow("S0-03", "PENDING", "three GPU ops in one process", "not run", notes="CPU-only execution")
    """

    id: str
    status: str
    expected: str
    observed: str
    inputs: dict[str, Any] = field(default_factory=dict)
    evidence: list[str] = field(default_factory=list)
    notes: str = ""

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(f"{self.id}: status must be one of {STATUSES}, not {self.status!r}")


def check_table(rows: list[CheckRow]) -> pd.DataFrame:
    """The rows as a table with JSON-encoded ``inputs`` and ``evidence`` columns.

    .. code-block:: python

        print(check_table(rows).to_string(index=False))
    """
    records = []
    for row in rows:
        record = asdict(row)
        record["inputs"] = json.dumps(record["inputs"], sort_keys=True)
        record["evidence"] = json.dumps(record["evidence"])
        records.append(record)
    return pd.DataFrame(records, columns=list(COLUMNS))


def replace_atomically(path: Path, text: str) -> None:
    """Write ``text`` to a temporary file beside ``path``, then rename it into place (normal umask permissions).

    .. code-block:: python

        replace_atomically(Path("reports/stage_00/checks.csv"), table.to_csv(index=False))
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(text)
    os.replace(temporary, path)


def write_stage_report(reports_dir: Path, stage: int, title: str, rows: list[CheckRow],
                       extra: dict[str, Any] | None = None) -> tuple[Path, Path]:
    """Write the stage's ``checks.csv`` and ``stage_NN.json`` from the same rows.

    Parameters
    ----------
    reports_dir : Path
        The project's ``reports`` directory.
    stage : int
        Stage number.
    title : str
        Stage title.
    rows : list[CheckRow]
        One row per **Done when** ID; IDs must be unique.
    extra : dict[str, Any] or None
        Further JSON fields, e.g. ``departures`` or ``next_action``.

    Returns
    -------
    tuple[Path, Path]
        Paths of the CSV and JSON files.

    .. code-block:: python

        csv_path, json_path = write_stage_report(Path("reports"), 0, "Environment", rows)
    """
    ids = [row.id for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f"duplicate check IDs {ids}")
    csv_path = reports_dir / f"stage_{stage:02d}" / "checks.csv"
    json_path = reports_dir / f"stage_{stage:02d}.json"
    replace_atomically(csv_path, check_table(rows).to_csv(index=False))
    payload = {
        "stage": stage,
        "title": title,
        "written_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "summary": {status: sum(row.status == status for row in rows) for status in STATUSES},
        "checks": [asdict(row) for row in rows],
        **(extra or {}),
    }
    replace_atomically(json_path, json.dumps(payload, indent=2, allow_nan=False) + "\n")
    return csv_path, json_path
