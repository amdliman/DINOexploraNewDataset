"""Load the project configuration ``configs/pilot.yaml``."""

from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "pilot.yaml"
REQUIRED_SECTIONS = ("paths", "environment", "backbone")


def load_config(path: Path | str = DEFAULT_CONFIG) -> dict[str, Any]:
    """Read the YAML configuration and check that its sections and project root are consistent.

    Parameters
    ----------
    path : Path or str
        Configuration file, by default ``configs/pilot.yaml`` of this project.

    Returns
    -------
    dict[str, Any]
        The parsed configuration.

    Raises
    ------
    ValueError
        If a required section is missing or ``paths.project`` is not the project this package was imported from.

    .. code-block:: python

        cfg = load_config()
        weights = Path(cfg["backbone"]["weights"])
    """
    cfg = yaml.safe_load(Path(path).read_text())
    missing = [s for s in REQUIRED_SECTIONS if s not in cfg]
    if missing:
        raise ValueError(f"{path}: missing sections {missing}")
    # Jobs and notebooks must resolve code and config from the same project tree.
    if Path(cfg["paths"]["project"]) != PROJECT_ROOT:
        raise ValueError(f"{path}: paths.project is {cfg['paths']['project']}, but the package lives in {PROJECT_ROOT}")
    return cfg
