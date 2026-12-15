"""Reference-byte verification against a recorded hash table."""

import hashlib
from pathlib import Path

import pandas as pd

from dinoexplora_pilot.audit import sha256_file, verify_source_hashes
from dinoexplora_pilot.stage00 import SOURCE_HASHES


def _record(files: list[Path], destination: Path) -> Path:
    """Write an audit table for ``files`` as they are now."""
    rows = [{"alias": "T", "path": str(f), "role": "fixture", "bytes": f.stat().st_size, "sha256": sha256_file(f)}
            for f in files]
    pd.DataFrame(rows).to_csv(destination, index=False)
    return destination


def test_sha256_matches_hashlib(tmp_path: Path) -> None:
    path = tmp_path / "a.bin"
    path.write_bytes(b"4D-STEM" * 1000)
    assert sha256_file(path) == hashlib.sha256(b"4D-STEM" * 1000).hexdigest()


def test_changed_and_missing_files_do_not_match(tmp_path: Path) -> None:
    same, changed, removed = (tmp_path / name for name in ("same.txt", "changed.txt", "removed.txt"))
    for path in (same, changed, removed):
        path.write_text(path.name)
    recorded = _record([same, changed, removed], tmp_path / "hashes.csv")
    changed.write_text("CHANGED")
    removed.unlink()

    table = verify_source_hashes(recorded).set_index("path")
    assert table.loc[str(same), "match"]
    assert not table.loc[str(changed), "match"]
    assert not table.loc[str(removed), "match"] and table.loc[str(removed), "observed_sha256"] == "missing"


def test_recorded_audit_table_is_complete() -> None:
    table = pd.read_csv(SOURCE_HASHES, dtype={"sha256": str})
    assert list(table.columns) == ["alias", "path", "role", "bytes", "sha256"]
    assert table["path"].is_unique and table["sha256"].str.fullmatch("[0-9a-f]{64}").all()
    assert {"PREV", "SIM", "DATA", "PROJECT", "WEIGHTS"} <= set(table["alias"])
