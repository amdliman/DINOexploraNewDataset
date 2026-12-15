"""CPU checks of the single project environment: interpreter, kernel, packages, lock, vendored DINOv3 and Parquet.

Every function returns a JSON-serializable dict with an ``ok`` flag and the observed values, so the Stage 0 notebook
can print them and save them as evidence.
"""

import importlib
import importlib.metadata as metadata
import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import pandas as pd

from dinoexplora_pilot.config import PROJECT_ROOT

# Import name -> distribution name of the packages whose versions and origins Stage 0 reports.
REPORTED_MODULES: dict[str, str] = {
    "dinoexplora_pilot": "dinoexplora-pilot",
    "dinov3": "dinov3",
    "abtem": "abtem",
    "ase": "ase",
    "py4DSTEM": "py4DSTEM",
    "torch": "torch",
    "torchvision": "torchvision",
    "cupy": "cupy-cuda13x",
    "numpy": "numpy",
    "scipy": "scipy",
    "pandas": "pandas",
    "h5py": "h5py",
    "numba": "numba",
    "pyarrow": "pyarrow",
    "ipykernel": "ipykernel",
    "jupyter_client": "jupyter-client",
    "nbconvert": "nbconvert",
}


def env_python(cfg: dict[str, Any]) -> Path:
    """The interpreter every job, notebook and subprocess must use.

    .. code-block:: python

        python = env_python(cfg)  # /pscratch/sd/i/iman/0_conda/DINOexploraNewDataset/bin/python
    """
    return Path(cfg["environment"]["prefix"]) / "bin" / "python"


def site_packages(cfg: dict[str, Any]) -> Path:
    """The environment's ``site-packages`` directory.

    .. code-block:: python

        site_packages(cfg)  # .../DINOexploraNewDataset/lib/python3.12/site-packages
    """
    major, minor = cfg["environment"]["python_version"].split(".")[:2]
    return Path(cfg["environment"]["prefix"]) / "lib" / f"python{major}.{minor}" / "site-packages"


def normalize_name(name: str) -> str:
    """PEP 503 normalized distribution name.

    .. code-block:: python

        assert normalize_name("Jupyter_Client") == "jupyter-client"
    """
    return re.sub(r"[-_.]+", "-", name).lower()


def is_within(path: Path | str, root: Path | str) -> bool:
    """Whether ``path`` resolves inside ``root`` (after following symlinks).

    .. code-block:: python

        assert is_within("/a/b/c.py", "/a/b")
    """
    return Path(path).resolve().is_relative_to(Path(root).resolve())


def interpreter_identity(cfg: dict[str, Any]) -> dict[str, Any]:
    """The running interpreter, compared with the configured environment.

    .. code-block:: python

        interpreter_identity(cfg)["ok"]
    """
    expected = env_python(cfg)
    observed = {
        "sys.executable": sys.executable,
        "sys.prefix": sys.prefix,
        "python_version": platform.python_version(),
        "pid": os.getpid(),
        "host": socket.gethostname(),
        "cwd": os.getcwd(),
        "PYTHONPATH": os.environ.get("PYTHONPATH"),
        "expected_executable": str(expected),
    }
    # bin/python3 and bin/python3.12 are links to the same interpreter. PYTHONPATH is recorded only;
    # package_table() checks where each module actually comes from.
    executable = Path(sys.executable).absolute()
    observed["ok"] = (
        executable.parent == expected.parent
        and executable.resolve() == expected.resolve()
        and Path(sys.prefix) == Path(cfg["environment"]["prefix"])
        and observed["python_version"] == cfg["environment"]["python_version"]
    )
    return observed


def kernels_using_env(specs: dict[str, Any], prefix: Path | str) -> list[str]:
    """Names of the kernelspecs whose interpreter (``argv[0]``) lies inside the environment ``prefix``.

    ``argv[0]`` is compared as written, without resolving symlinks: a uv venv's ``bin/python`` links to the
    uv-managed CPython outside the prefix.

    Parameters
    ----------
    specs : dict[str, Any]
        ``KernelSpecManager().get_all_specs()``: name -> ``{"resource_dir": ..., "spec": {"argv": [...], ...}}``.
    prefix : Path or str
        Environment prefix.

    .. code-block:: python

        kernels_using_env(KernelSpecManager().get_all_specs(), cfg["environment"]["prefix"])
    """
    root = Path(prefix).absolute()
    return sorted(name for name, spec in specs.items()
                  if spec["spec"].get("argv") and Path(spec["spec"]["argv"][0]).absolute().is_relative_to(root))


def kernelspec_identity(cfg: dict[str, Any]) -> dict[str, Any]:
    """The registered Jupyter kernelspec, and every kernelspec that launches this environment's interpreter.

    Exactly one kernelspec, the configured one, may point into the environment.

    .. code-block:: python

        kernelspec_identity(cfg)["argv0"]
    """
    from jupyter_client.kernelspec import KernelSpecManager

    name = cfg["environment"]["kernel_name"]
    specs = KernelSpecManager().get_all_specs()
    pointing_here = kernels_using_env(specs, cfg["environment"]["prefix"])
    spec = specs.get(name, {}).get("spec", {})
    observed = {
        "name": name,
        "resource_dir": specs.get(name, {}).get("resource_dir"),
        "argv0": (spec.get("argv") or [None])[0],
        "display_name": spec.get("display_name"),
        "kernelspecs_using_this_env": pointing_here,
    }
    observed["ok"] = (
        observed["argv0"] == str(env_python(cfg))
        and observed["display_name"] == cfg["environment"]["kernel_display_name"]
        and pointing_here == [name]
    )
    return observed


def vscode_interpreter(cfg: dict[str, Any]) -> dict[str, Any]:
    """``python.defaultInterpreterPath`` of the workspace ``.vscode/settings.json``.

    .. code-block:: python

        vscode_interpreter(cfg)["ok"]
    """
    path = PROJECT_ROOT / ".vscode" / "settings.json"
    value = json.loads(path.read_text()).get("python.defaultInterpreterPath") if path.is_file() else None
    return {"settings": str(path), "defaultInterpreterPath": value, "ok": value == str(env_python(cfg))}


def package_table(cfg: dict[str, Any]) -> pd.DataFrame:
    """Version and import location of each reported module, and whether it originates where it should.

    The project must import from ``src/``, DINOv3 from the vendored checkout and everything else from the
    environment's ``site-packages``.

    .. code-block:: python

        table = package_table(cfg)
        assert table["origin_ok"].all()
    """
    expected_roots = {
        "dinoexplora_pilot": PROJECT_ROOT / "src" / "dinoexplora_pilot",
        "dinov3": Path(cfg["backbone"]["dinov3_path"]) / "dinov3",
    }
    rows = []
    for module_name, dist_name in REPORTED_MODULES.items():
        module = importlib.import_module(module_name)
        location = Path(str(module.__file__)).parent
        root = expected_roots.get(module_name, site_packages(cfg))
        rows.append({
            "module": module_name,
            "distribution": dist_name,
            "version": metadata.version(dist_name),
            "location": str(location),
            "expected_root": str(root),
            "origin_ok": is_within(location, root),
        })
    return pd.DataFrame(rows)


def compare_lock(locked: dict[str, str], installed: dict[str, str]) -> dict[str, Any]:
    """Differences between the lock and the installed distributions (both keyed by normalized name).

    .. code-block:: python

        compare_lock({"numpy": "2.5.4"}, {"numpy": "2.5.4"})  # {'version_mismatch': {}, 'missing': [], ...}
    """
    return {
        "version_mismatch": {k: {"locked": v, "installed": installed[k]}
                             for k, v in locked.items() if k in installed and installed[k] != v},
        "missing": sorted(set(locked) - set(installed)),
        "not_in_lock": sorted(set(installed) - set(locked)),
    }


def uv_executable() -> str | None:
    """Path of the ``uv`` binary (``PATH`` first, then ``~/.local/bin``).

    .. code-block:: python

        uv = uv_executable()
    """
    found = shutil.which("uv")
    fallback = Path.home() / ".local" / "bin" / "uv"
    return found or (str(fallback) if fallback.is_file() else None)


def lock_status(cfg: dict[str, Any]) -> dict[str, Any]:
    """Installed distributions against ``uv.lock``, plus ``uv lock --check`` and ``uv pip check``.

    .. code-block:: python

        status = lock_status(cfg)
        status["uv_pip_check"]["output"]
    """
    lock = tomllib.loads((PROJECT_ROOT / "uv.lock").read_text())
    locked = {normalize_name(p["name"]): p["version"] for p in lock["package"]}
    installed = {normalize_name(d.metadata["Name"]): d.version
                 for d in metadata.distributions(path=[str(site_packages(cfg))])}
    observed: dict[str, Any] = {"locked_packages": len(locked), "installed_packages": len(installed)}
    observed |= compare_lock(locked, installed)

    uv = uv_executable()
    observed["uv"] = uv
    if uv is None:
        observed["ok"] = False
        return observed
    # uv needs its cache to check the lock offline; the setup script fills this cache.
    env = os.environ | {"UV_CACHE_DIR": cfg["environment"]["uv_cache_dir"], "NO_COLOR": "1"}
    commands = {
        "uv_version": [uv, "--version"],
        "uv_lock_check": [uv, "lock", "--check", "--offline", "--python", str(env_python(cfg))],
        "uv_pip_check": [uv, "pip", "check", "--python", str(env_python(cfg))],
    }
    for key, command in commands.items():
        result = subprocess.run(command, cwd=PROJECT_ROOT, env=env, capture_output=True, text=True, check=False)
        observed[key] = {"returncode": result.returncode, "output": (result.stdout + result.stderr).strip()}
    observed["ok"] = (
        not observed["version_mismatch"] and not observed["missing"] and not observed["not_in_lock"]
        and all(observed[key]["returncode"] == 0 for key in commands)
    )
    return observed


def _git(repo: Path, *args: str) -> str:
    """Output of a read-only git command in ``repo``."""
    env = os.environ | {"GIT_OPTIONAL_LOCKS": "0"}
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True, check=True,
                          env=env).stdout.strip()


def vendored_dinov3(cfg: dict[str, Any]) -> dict[str, Any]:
    """Commit, origin and cleanliness of the vendored official DINOv3 checkout.

    .. code-block:: python

        vendored_dinov3(cfg)["head"]  # '6876159a11b4df116f30f667f8c9888617df0751'
    """
    repo = Path(cfg["backbone"]["dinov3_path"])
    observed = {
        "path": str(repo),
        "head": _git(repo, "rev-parse", "HEAD"),
        "origin": _git(repo, "remote", "get-url", "origin"),
        "dirty_files": _git(repo, "status", "--porcelain").splitlines(),
        "expected_commit": cfg["backbone"]["dinov3_commit"],
    }
    observed["ok"] = (
        observed["head"] == observed["expected_commit"]
        and observed["origin"] == cfg["backbone"]["dinov3_repo"]
        and not observed["dirty_files"]
    )
    return observed


def pyarrow_zstd(tmp_dir: Path) -> dict[str, Any]:
    """PyArrow's Zstandard codec, exercised by a Parquet round trip with two row groups.

    .. code-block:: python

        pyarrow_zstd(Path(tempfile.mkdtemp()))["codec"]  # 'ZSTD'
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.table({"frame_id": pa.array([0, 1, 2], pa.int64()), "score": pa.array([0.5, 0.25, 1 / 3])})
    path = Path(tmp_dir) / "zstd_roundtrip.parquet"
    pq.write_table(table, path, compression="zstd", row_group_size=2)
    meta = pq.ParquetFile(path).metadata
    observed = {
        "pyarrow": pa.__version__,
        "zstd_available": pa.Codec.is_available("zstd"),
        "codec": meta.row_group(0).column(0).compression,
        "row_groups": meta.num_row_groups,
        "round_trip_equal": pq.read_table(path).equals(table),
    }
    observed["ok"] = (observed["zstd_available"] and observed["codec"] == "ZSTD" and observed["row_groups"] == 2
                      and observed["round_trip_equal"])
    return observed
