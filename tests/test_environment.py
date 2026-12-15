"""Single-environment checks: configuration, interpreter, origins, lock comparison, vendored DINOv3 and Parquet."""

from pathlib import Path

import pytest

from dinoexplora_pilot.config import PROJECT_ROOT, load_config
from dinoexplora_pilot.environment import (
    compare_lock,
    interpreter_identity,
    is_within,
    kernels_using_env,
    kernelspec_identity,
    normalize_name,
    package_table,
    pyarrow_zstd,
    vendored_dinov3,
)


@pytest.fixture(scope="module")
def cfg() -> dict:
    return load_config()


def test_config_belongs_to_this_project(cfg: dict, tmp_path: Path) -> None:
    assert Path(cfg["paths"]["project"]) == PROJECT_ROOT
    assert all(Path(p).is_absolute() for p in cfg["paths"].values())
    moved = tmp_path / "pilot.yaml"
    moved.write_text((PROJECT_ROOT / "configs/pilot.yaml").read_text().replace(str(PROJECT_ROOT), "/elsewhere", 1))
    with pytest.raises(ValueError, match="paths.project"):
        load_config(moved)


def test_tests_run_in_the_project_environment(cfg: dict) -> None:
    observed = interpreter_identity(cfg)
    assert observed["ok"], observed


def test_kernelspec_scan_does_not_follow_the_interpreter_symlink(tmp_path: Path) -> None:
    # A uv venv's bin/python links to the uv-managed CPython outside the prefix (the Stage 0 run-1 false failure).
    managed = tmp_path / "uv" / "cpython-3.12.12" / "bin" / "python3.12"
    managed.parent.mkdir(parents=True)
    managed.touch()
    prefix = tmp_path / "env"
    (prefix / "bin").mkdir(parents=True)
    (prefix / "bin" / "python").symlink_to(managed)
    specs = {
        "ours": {"resource_dir": "r1", "spec": {"argv": [str(prefix / "bin" / "python"), "-m", "ipykernel_launcher"]}},
        "managed": {"resource_dir": "r2", "spec": {"argv": [str(managed), "-m", "ipykernel_launcher"]}},
        "relative": {"resource_dir": "r3", "spec": {"argv": ["python3", "-m", "ipykernel_launcher"]}},
    }
    assert kernels_using_env(specs, prefix) == ["ours"]


def test_project_kernel_is_the_only_one_using_the_environment(cfg: dict) -> None:
    observed = kernelspec_identity(cfg)
    assert observed["ok"], observed


def test_modules_originate_in_project_vendor_or_environment(cfg: dict) -> None:
    table = package_table(cfg)
    assert table["origin_ok"].all(), table.loc[~table["origin_ok"]].to_dict("records")


def test_vendored_dinov3_is_the_clean_pinned_checkout(cfg: dict) -> None:
    observed = vendored_dinov3(cfg)
    assert observed["ok"], observed


def test_pyarrow_writes_and_reads_zstd_parquet(tmp_path: Path) -> None:
    observed = pyarrow_zstd(tmp_path)
    assert observed["ok"], observed


def test_lock_comparison_reports_each_kind_of_difference() -> None:
    locked = {"numpy": "2.5.4", "torch": "2.14.1+cu130", "abtem": "1.0.10"}
    installed = {"numpy": "2.5.3", "torch": "2.14.1+cu130", "stray": "1.0"}
    assert compare_lock(locked, installed) == {
        "version_mismatch": {"numpy": {"locked": "2.5.4", "installed": "2.5.3"}},
        "missing": ["abtem"],
        "not_in_lock": ["stray"],
    }
    assert compare_lock(locked, dict(locked)) == {"version_mismatch": {}, "missing": [], "not_in_lock": []}


def test_name_normalization_and_containment(tmp_path: Path) -> None:
    assert normalize_name("Jupyter_Client") == normalize_name("jupyter.client") == "jupyter-client"
    inside = tmp_path / "env" / "lib" / "m.py"
    inside.parent.mkdir(parents=True)
    inside.touch()
    link = tmp_path / "link.py"
    link.symlink_to(inside)
    assert is_within(inside, tmp_path / "env") and is_within(link, tmp_path / "env")
    assert not is_within(tmp_path / "other.py", tmp_path / "env")
