"""Reference-byte identities: hash the read-only sources and compare them with the recorded Stage 0 audit."""

import hashlib
from pathlib import Path

import pandas as pd


def sha256_file(path: Path | str) -> str:
    """SHA-256 of a file's bytes, read in 4 MiB blocks.

    .. code-block:: python

        digest = sha256_file(cfg["backbone"]["weights"])
    """
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def verify_source_hashes(recorded_csv: Path | str) -> pd.DataFrame:
    """Recompute every file digest listed in the audit table and mark which still match.

    Parameters
    ----------
    recorded_csv : Path or str
        ``reports/stage_00/source_hashes.csv`` with columns ``alias, path, role, bytes, sha256``.

    Returns
    -------
    pd.DataFrame
        The recorded table plus ``observed_bytes``, ``observed_sha256`` and ``match`` (missing files do not match).

    .. code-block:: python

        table = verify_source_hashes("reports/stage_00/source_hashes.csv")
        assert table["match"].all()
    """
    table = pd.read_csv(recorded_csv, dtype={"sha256": str})
    observed_bytes, observed_sha = [], []
    for path in map(Path, table["path"]):
        exists = path.is_file()
        observed_bytes.append(path.stat().st_size if exists else -1)
        observed_sha.append(sha256_file(path) if exists else "missing")
    table["observed_bytes"] = observed_bytes
    table["observed_sha256"] = observed_sha
    table["match"] = (table["observed_sha256"] == table["sha256"]) & (table["observed_bytes"] == table["bytes"])
    return table
