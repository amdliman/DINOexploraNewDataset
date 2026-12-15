"""Stage check tables: status vocabulary and identical rows in CSV and JSON."""

import json
from pathlib import Path

import pandas as pd
import pytest

from dinoexplora_pilot.reporting import CheckRow, write_stage_report


def test_unknown_status_is_rejected() -> None:
    with pytest.raises(ValueError, match="status must be one of"):
        CheckRow("S0-01", "OK", "x", "y")


def test_csv_and_json_carry_the_same_rows(tmp_path: Path) -> None:
    rows = [
        CheckRow("S0-01", "PASS", "a", "b", inputs={"sha": "abc"}, evidence=["e.json"]),
        CheckRow("S0-02", "PENDING", "c", "not run", notes="CPU only"),
    ]
    csv_path, json_path = write_stage_report(tmp_path, 0, "title", rows, extra={"next_action": "run"})

    table = pd.read_csv(csv_path, keep_default_na=False)
    payload = json.loads(json_path.read_text())
    assert csv_path == tmp_path / "stage_00" / "checks.csv" and json_path == tmp_path / "stage_00.json"
    assert table["id"].tolist() == [c["id"] for c in payload["checks"]] == ["S0-01", "S0-02"]
    assert table["status"].tolist() == [c["status"] for c in payload["checks"]] == ["PASS", "PENDING"]
    assert json.loads(table.loc[0, "inputs"]) == {"sha": "abc"}
    assert payload["summary"] == {"PASS": 1, "FAIL": 0, "PENDING": 1} and payload["next_action"] == "run"
    # No temporary files are left beside the published reports.
    assert sorted(p.name for p in tmp_path.rglob("*")) == ["checks.csv", "stage_00", "stage_00.json"]


def test_duplicate_ids_are_rejected(tmp_path: Path) -> None:
    rows = [CheckRow("S0-01", "PASS", "a", "b"), CheckRow("S0-01", "FAIL", "a", "b")]
    with pytest.raises(ValueError, match="duplicate"):
        write_stage_report(tmp_path, 0, "title", rows)
