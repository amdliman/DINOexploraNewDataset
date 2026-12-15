"""Stage 0 check rows (S0-01, S0-02, S0-03) and evidence files, called by ``notebooks/stage00_environment_check``."""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pandas as pd

from dinoexplora_pilot.backbone import load_pretrained
from dinoexplora_pilot.config import PROJECT_ROOT
from dinoexplora_pilot.reporting import CheckRow, replace_atomically, write_stage_report

TITLE = "Source audit, single environment and checkpoint"
REPORTS = PROJECT_ROOT / "reports"
STAGE_DIR = REPORTS / "stage_00"
AUDIT_DOC = STAGE_DIR / "source_audit.md"
SOURCE_HASHES = STAGE_DIR / "source_hashes.csv"
EVIDENCE_JSON = STAGE_DIR / "environment_evidence.json"
PYTEST_XML = STAGE_DIR / "pytest_cpu.xml"
# CPU components of S0-02, in the order the notebook runs them.
S0_02_PARTS = ("interpreter", "kernelspec", "vscode", "packages", "lock", "dinov3", "pyarrow", "strict_load", "tests")
# Departures from the plan recorded in reports/stage_00.json (details in reports/stage_00/source_audit.md).
DEPARTURES = (
    "CUDA wheel set is torch's cuda-toolkit 13.0.3 (cuFFT 12.0.0.61), not the simulator's 13.5.0 (cuFFT 12.5.0.14); "
    "Stage 2 parity (S2-02) must measure the effect on dataMeas/dataPots",
    "numpy 2.5.4 and pandas 3.1.1 (the simulator used 2.5.3 and 3.0.6)",
    "filelock 4.3.2, msgspec 0.23.0, narwhals 2.30.0, platformdirs 4.14.9, soupsieve 4.1.4 resolved one patch "
    "newer than either reference lock (non-numerical)",
    "CuPy links its CUDA runtime statically (built with 13.2); PyTorch uses the environment's libcudart 13.0.96; "
    "both share the environment's libcufft.so.12 (12.0.0.61)",
    "Slurm account m5483_g for every project job (Iman, 2026-12-01)",
)


def run_project_tests(marker: str = "not gpu") -> dict[str, Any]:
    """Run the project's pytest suite with this interpreter in a subprocess and keep a JUnit report.

    .. code-block:: python

        run_project_tests()["summary"]  # e.g. '21 passed, 2 deselected in 40.1s'
    """
    command = [sys.executable, "-m", "pytest", "-q", "--color=no", "-p", "no:cacheprovider", "-m", marker,
               f"--junitxml={PYTEST_XML}"]
    result = subprocess.run(command, cwd=PROJECT_ROOT, capture_output=True, text=True, check=False)
    lines = result.stdout.strip().splitlines()
    return {"command": " ".join(command), "returncode": result.returncode, "summary": lines[-1] if lines else "",
            "tail": "\n".join(lines[-30:]) + result.stderr[-2000:], "junit": str(PYTEST_XML),
            "ok": result.returncode == 0}


def strict_load_check(cfg: dict[str, Any]) -> dict[str, Any]:
    """Strictly load the configured checkpoint on CPU and keep the load report, or the error, as evidence.

    .. code-block:: python

        strict_load_check(cfg)["n_tensors"]
    """
    backbone = cfg["backbone"]
    try:
        _, report = load_pretrained(backbone["weights"], backbone["weights_sha256"], backbone["hub_entry"], "cpu")
    except (ValueError, RuntimeError) as error:
        return {"ok": False, "error": f"{type(error).__name__}: {error}"}
    return report | {"ok": not report["missing_keys"] and not report["unexpected_keys"]}


def s0_01_row(sources: pd.DataFrame, weights_sha256: str) -> CheckRow:
    """S0-01: the recorded reference bytes still match, including the weights, and the audit document exists.

    .. code-block:: python

        row = s0_01_row(verify_source_hashes(SOURCE_HASHES), cfg["backbone"]["weights_sha256"])
    """
    weights = sources[sources["alias"] == "WEIGHTS"]
    weights_ok = len(weights) == 1 and weights["observed_sha256"].iloc[0] == weights_sha256
    ok = bool(sources["match"].all()) and weights_ok and AUDIT_DOC.is_file()
    mismatched = sources.loc[~sources["match"], "path"].tolist()
    weights_text = "matches" if weights_ok else "DIFFERS"
    audit_text = "present" if AUDIT_DOC.is_file() else "MISSING"
    return CheckRow(
        id="S0-01",
        status="PASS" if ok else "FAIL",
        expected=(f"{len(sources)} recorded reference files unchanged, weights SHA-256 {weights_sha256[:16]}..., "
                  "audit document tracing the data-to-target and input-to-loss paths"),
        observed=(f"{int(sources['match'].sum())}/{len(sources)} files match; weights digest {weights_text}; "
                  f"audit document {audit_text}" + (f"; mismatched: {mismatched}" if mismatched else "")),
        inputs={"source_hashes": str(SOURCE_HASHES), "weights_sha256": weights_sha256},
        evidence=[str(AUDIT_DOC), str(SOURCE_HASHES), str(EVIDENCE_JSON)],
    )


def s0_02_row(evidence: dict[str, Any], cfg: dict[str, Any]) -> CheckRow:
    """S0-02: lock, package check, single interpreter/kernel, module origins, Git pin and strict pretrained load.

    .. code-block:: python

        row = s0_02_row(evidence, cfg)
    """
    missing = [part for part in S0_02_PARTS if part not in evidence]
    failed = [part for part in S0_02_PARTS if part in evidence and not evidence[part]["ok"]]
    status = "FAIL" if failed else "PENDING" if missing else "PASS"
    load = evidence.get("strict_load", {})
    return CheckRow(
        id="S0-02",
        status=status,
        expected=("kernel and jobs use " + str(Path(cfg["environment"]["prefix"]) / "bin/python")
                  + "; installed == uv.lock; uv lock --check and uv pip check pass; one kernelspec "
                  f"'{cfg['environment']['kernel_name']}'; modules from project/env/vendor; DINOv3 at "
                  f"{cfg['backbone']['dinov3_commit'][:12]}; strict load with no missing/unexpected keys; "
                  "PyArrow zstd; project CPU tests pass"),
        observed=(f"passed: {[p for p in S0_02_PARTS if p in evidence and evidence[p]['ok']]}; failed: {failed}; "
                  f"not run: {missing}; strict load {load.get('n_tensors', '?')} tensors, "
                  f"{load.get('n_parameters', '?')} parameters"),
        inputs={"python": str(Path(cfg["environment"]["prefix"]) / "bin/python"),
                "uv_lock": str(PROJECT_ROOT / "uv.lock"), "dinov3_commit": cfg["backbone"]["dinov3_commit"],
                "weights_sha256": cfg["backbone"]["weights_sha256"]},
        evidence=[str(EVIDENCE_JSON), str(PYTEST_XML)],
        notes="" if not missing else "run every S0-02 cell of the notebook",
    )


def s0_03_row(gpu: dict[str, Any] | None) -> CheckRow:
    """S0-03: PyTorch CUDA, CuPy FFT and abTEM propagation succeeded in one kernel process on an allocated GPU.

    CPU-only execution, or a GPU outside a Slurm allocation, leaves the row PENDING.

    .. code-block:: python

        row = s0_03_row(same_process_gpu_check(cfg["environment"]["prefix"]))
    """
    expected = ("one kernel PID runs a synchronized torch CUDA matmul, a CuPy FFT and an abTEM multislice on CuPy "
                "arrays, all finite, with CUDA runtime libraries only from the environment, inside a Slurm allocation")
    if gpu is None:
        return CheckRow("S0-03", "PENDING", expected, "GPU section not run: no CUDA device in this kernel",
                        evidence=[str(EVIDENCE_JSON)], notes="run the notebook in a GPU allocation (salloc or sbatch)")
    observed = (f"PID {gpu['pid']} on {gpu['host']} (job {gpu['slurm_job_id']}): "
                f"torch {gpu['torch'].get('device_name')} cc {gpu['torch'].get('capability')} ok={gpu['torch']['ok']}; "
                f"cupy {gpu['cupy'].get('array_module')} cuFFT {gpu['cupy'].get('cufft_version')} "
                f"ok={gpu['cupy']['ok']}; abtem {gpu['abtem'].get('pattern_array_module')} ok={gpu['abtem']['ok']}; "
                f"same PID={gpu['same_pid']}; CUDA libraries in env={gpu['cuda_libraries']['ok']}")
    if not gpu["ok"]:
        status, notes = "FAIL", "see environment_evidence.json -> gpu for the error and traceback"
    elif not gpu["slurm_job_id"]:
        status, notes = "PENDING", "operations succeeded outside a Slurm allocation; rerun on an allocated GPU"
    else:
        status, notes = "PASS", ""
    return CheckRow("S0-03", status, expected, observed, inputs={"cuda_visible_devices": gpu["cuda_visible_devices"]},
                    evidence=[str(EVIDENCE_JSON)], notes=notes)


def write_reports(rows: list[CheckRow], evidence: dict[str, Any]) -> tuple[Path, Path, Path]:
    """Write the evidence JSON, ``reports/stage_00/checks.csv`` and ``reports/stage_00.json``.

    .. code-block:: python

        csv_path, json_path, evidence_path = write_reports(rows, evidence)
    """
    replace_atomically(EVIDENCE_JSON, json.dumps(evidence, indent=2, default=str) + "\n")
    csv_path, json_path = write_stage_report(
        REPORTS, 0, TITLE, rows,
        extra={"state": "ready for Iman / verification pending",
               "written_by": "notebooks/stage00_environment_check.ipynb",
               "departures": list(DEPARTURES),
               "evidence_files": [str(EVIDENCE_JSON), str(PYTEST_XML), str(AUDIT_DOC), str(SOURCE_HASHES)]},
    )
    return csv_path, json_path, EVIDENCE_JSON
