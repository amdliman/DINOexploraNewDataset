"""Stage 0 GPU check: a PyTorch CUDA matmul, a CuPy FFT and a tiny abTEM propagation in one process.

All three must run in the kernel process that calls :func:`same_process_gpu_check`, on the same device, with CUDA
runtime libraries loaded only from the project environment (one wheel set shared by PyTorch and CuPy).
"""

import os
import socket
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

# CUDA runtime libraries that PyTorch and CuPy must share. The driver (libcuda) is the system's by design.
CUDA_LIBRARIES = ("libcudart", "libcufft", "libcublas", "libnvrtc", "libnvJitLink", "libcurand", "libcusolver",
                  "libcusparse")


def _attempt(operation: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """Run one GPU operation; record its failure instead of hiding the other operations' results."""
    try:
        return operation()
    except Exception as error:  # noqa: BLE001 - every failure is evidence for the report
        return {"ok": False, "pid": os.getpid(), "error": f"{type(error).__name__}: {error}",
                "traceback": traceback.format_exc()}


def torch_matmul(n: int = 256) -> dict[str, Any]:
    """A synchronized float32 matmul on CUDA, compared with a float64 CPU product.

    .. code-block:: python

        torch_matmul()["device_name"]  # e.g. 'NVIDIA A100-SXM4-80GB'
    """
    import torch

    device = torch.device("cuda")
    a = torch.randn(n, n, generator=torch.Generator().manual_seed(0)).to(device)
    product = a @ a.T
    torch.cuda.synchronize(device)
    host = product.cpu().double()
    reference = a.cpu().double() @ a.cpu().double().T
    rel_error = float((host - reference).abs().max() / reference.abs().max())
    props = torch.cuda.get_device_properties(device)
    observed = {
        "pid": os.getpid(),
        "operation": f"({n},{n}) float32 matmul + torch.cuda.synchronize",
        "result_device": str(product.device),
        "device_index": torch.cuda.current_device(),
        "visible_devices": torch.cuda.device_count(),
        "device_name": props.name,
        "capability": list(torch.cuda.get_device_capability(device)),
        "uuid": str(getattr(props, "uuid", None)),
        "torch": torch.__version__,
        "torch_cuda_runtime": torch.version.cuda,
        "matmul_fp32_precision": getattr(torch.backends.cuda.matmul, "fp32_precision", None),
        "finite": bool(torch.isfinite(product).all()),
        "max_rel_error_vs_cpu_float64": rel_error,
    }
    observed["ok"] = observed["finite"] and product.is_cuda and rel_error < 1e-2
    return observed


def cupy_fft(n: int = 256) -> dict[str, Any]:
    """A synchronized complex64 2D FFT with CuPy, compared with NumPy's complex128 FFT.

    .. code-block:: python

        cupy_fft()["cufft_version"]
    """
    import cupy

    signal = np.random.default_rng(0).standard_normal((n, n)).astype(np.complex64)
    spectrum = cupy.fft.fft2(cupy.asarray(signal))
    cupy.cuda.Device().synchronize()
    host = cupy.asnumpy(spectrum)
    reference = np.fft.fft2(signal.astype(np.complex128))
    rel_error = float(np.abs(host - reference).max() / np.abs(reference).max())
    device = spectrum.device
    name = cupy.cuda.runtime.getDeviceProperties(device.id)["name"]
    observed = {
        "pid": os.getpid(),
        "operation": f"({n},{n}) complex64 cupy.fft.fft2 + Device.synchronize",
        "array_module": type(spectrum).__module__.split(".")[0],
        "device_index": device.id,
        "visible_devices": cupy.cuda.runtime.getDeviceCount(),
        "device_name": name.decode() if isinstance(name, bytes) else str(name),
        "pci_bus_id": getattr(device, "pci_bus_id", None),
        "cupy": cupy.__version__,
        "cuda_runtime": cupy.cuda.runtime.runtimeGetVersion(),
        "cufft_version": cupy.cuda.cufft.getVersion(),
        "finite": bool(np.isfinite(host).all()),
        "max_rel_error_vs_numpy_complex128": rel_error,
    }
    observed["ok"] = observed["finite"] and observed["array_module"] == "cupy" and rel_error < 1e-4
    return observed


def abtem_propagation() -> dict[str, Any]:
    """A tiny multislice run on CuPy-backed arrays: 2 × 2 × 2 diamond-Si cells, 64 × 64 grid, one probe position.

    .. code-block:: python

        abtem_propagation()["pattern_array_module"]  # 'cupy'
    """
    import abtem
    import ase.build
    import cupy

    atoms = ase.build.bulk("Si", "diamond", a=5.43, cubic=True) * (2, 2, 2)
    center = (atoms.cell[0, 0] / 2, atoms.cell[1, 1] / 2)
    # Same backend selection as the simulator (18_GenerateData/4D-MAKE-abTEM/abTEM_simulation.py, cmd_simulate).
    with abtem.config.set({"device": "gpu", "precision": "float32", "diagnostics.progress_bar": False}):
        potential = abtem.Potential(atoms, gpts=64, slice_thickness=2).build().compute()
        probe = abtem.Probe(energy=300e3, semiangle_cutoff=20)
        waves = probe.multislice(potential, scan=abtem.CustomScan([center]))
        patterns = waves.diffraction_patterns(max_angle="full", fftshift=False).compute().array
        cupy.cuda.Device().synchronize()
    host = cupy.asnumpy(patterns)
    observed = {
        "pid": os.getpid(),
        "operation": "abTEM Potential(64 Si atoms, 64x64, 2 A slices) + Probe(300 keV, 20 mrad).multislice",
        "abtem": abtem.__version__,
        "potential_array_module": type(potential.array).__module__.split(".")[0],
        "pattern_array_module": type(patterns).__module__.split(".")[0],
        "device_index": patterns.device.id,
        "n_slices": int(potential.array.shape[-3]),
        "pattern_shape": list(host.shape),
        "pattern_dtype": str(host.dtype),
        "total_intensity": float(host.sum(dtype=np.float64)),
        "finite": bool(np.isfinite(host).all()),
    }
    observed["ok"] = (observed["finite"] and observed["total_intensity"] > 0
                      and observed["potential_array_module"] == observed["pattern_array_module"] == "cupy")
    return observed


def cuda_library_paths(maps_text: str) -> dict[str, list[str]]:
    """Paths of the CUDA runtime libraries mapped into a process, from the text of ``/proc/<pid>/maps``.

    .. code-block:: python

        cuda_library_paths(Path("/proc/self/maps").read_text())["libcufft"]
    """
    found: dict[str, set[str]] = {}
    for line in maps_text.splitlines():
        parts = line.split(maxsplit=5)
        if len(parts) < 6:
            continue
        path = parts[5].strip()
        for library in CUDA_LIBRARIES:
            if Path(path).name.startswith(f"{library}.so"):
                found.setdefault(library, set()).add(path)
    return {library: sorted(paths) for library, paths in sorted(found.items())}


def loaded_cuda_libraries(prefix: Path | str) -> dict[str, Any]:
    """CUDA runtime libraries mapped into this process; each must be one file inside the environment ``prefix``.

    .. code-block:: python

        loaded_cuda_libraries("/pscratch/sd/i/iman/0_conda/DINOexploraNewDataset")["ok"]
    """
    paths = cuda_library_paths(Path("/proc/self/maps").read_text())
    root = Path(prefix).resolve()
    outside = sorted(p for ps in paths.values() for p in ps if not Path(p).resolve().is_relative_to(root))
    duplicated = sorted(library for library, ps in paths.items() if len({Path(p).resolve() for p in ps}) > 1)
    return {"pid": os.getpid(), "libraries": paths, "outside_env": outside, "duplicated": duplicated,
            "ok": bool(paths) and not outside and not duplicated}


def same_process_gpu_check(prefix: Path | str) -> dict[str, Any]:
    """Run the three GPU operations in this process and record device, backend and finiteness of each.

    Parameters
    ----------
    prefix : Path or str
        Environment prefix that must own every loaded CUDA runtime library.

    Returns
    -------
    dict[str, Any]
        ``torch``, ``cupy``, ``abtem`` and ``cuda_libraries`` results, the process and Slurm identity, and ``ok``:
        all operations succeeded in this PID with the environment's CUDA libraries.

    .. code-block:: python

        result = same_process_gpu_check(cfg["environment"]["prefix"])
        result["ok"], result["slurm_job_id"]
    """
    result: dict[str, Any] = {
        "pid": os.getpid(),
        "host": socket.gethostname(),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch": _attempt(torch_matmul),
        "cupy": _attempt(cupy_fft),
        "abtem": _attempt(abtem_propagation),
    }
    result["cuda_libraries"] = loaded_cuda_libraries(prefix)
    operations = ("torch", "cupy", "abtem")
    result["same_pid"] = all(result[k]["pid"] == result["pid"] for k in operations)
    result["ok"] = all(result[k]["ok"] for k in operations) and result["same_pid"] and result["cuda_libraries"]["ok"]
    return result
