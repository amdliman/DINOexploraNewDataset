"""abTEM recipe of the archive generator: structure, potential, propagation, targets and the training-file writer.

Ported from ``18_GenerateData/4D-MAKE-abTEM/abTEM_simulation.py`` (SHA-256 ``77eb20162d6673dc``) and the writer
helpers of ``training_utils.py`` (``c913b9b30c241f75``), the two files recorded in ``rho_grid_v1/run_manifest.json``.
Array operations, constants and their order are unchanged. Not ported: the catalog-root bookkeeping (ownership,
finalize, shards) and the CPU target route through the unmodified legacy function; on the CPU this module runs the
same ``legacy_targets`` port with NumPy (used only by the CPU tests).

.. code-block:: python

    potential = make_potential(displaced_beam_atoms, Geometry())
    qz, data_pot, data_qz = compute_targets(potential, Geometry(), "gpu")
    cbeds, probe, module = simulate_raw(potential, 2.0, {}, Geometry())
"""

import contextlib
import hashlib
import json
import math
import os
import re
import socket
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import abtem
import h5py
import numpy as np
import pandas as pd
from abtem.integrals import QuadratureProjectionIntegrals
from abtem.parametrizations import KirklandParametrization
from ase import Atoms
from scipy import signal

from dinoexplora_pilot.audit import sha256_file

EXIT_VACUUM_A = 20.0  # > the 2 Å potential cutoff; one output step, so exit planes align
POT_BOUND_A = 2.0  # Prismatic potBound: each atomic potential is truncated 2 Å from its centre
RECIPE = ("abtem-recipe-v3: z->c-z; +20 A exit vacuum; pbc z off; kirkland finite, potBound 2 A (V - V(2 A), "
          "clamped at 0); 512 px; dz 2 A")
NOMINAL_ALPHAS = (1, 2, 4)


class Refused(Exception):
    """An action that must not run as given (identity mismatch, bad input, missing device)."""


def check(condition: bool, message: str) -> None:
    """Raise ``RuntimeError(message)`` unless ``condition`` holds (kept under ``python -O``).

    .. code-block:: python

        check(len(sigmas) == len(atoms), "one sigma per atom")
    """
    if not condition:
        raise RuntimeError(message)


@dataclass(frozen=True)
class Geometry:
    """Simulation grid of the recipe; the default is the archive geometry, tests use smaller ones.

    Parameters
    ----------
    cell : tuple[float, float, float]
        Specimen cell (a, b, c) in Å.
    gpts : int
        Real-space grid points per lateral axis.
    slice_thickness : int
        Slice thickness in Å.
    planes_per_output : int
        Slices between two output depths.
    energy_kev : float
        Beam energy.

    .. code-block:: python

        g = Geometry()
        assert (g.n_slices, g.n_planes, g.n_depths, g.thicknesses[-1]) == (260, 27, 25, 500)
    """

    cell: tuple[float, float, float] = (50.0, 50.0, 500.0)
    gpts: int = 512
    slice_thickness: int = 2
    planes_per_output: int = 10
    energy_kev: float = 300.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "cell", tuple(float(v) for v in self.cell))
        step = self.slice_thickness * self.planes_per_output
        # Specimen and exit vacuum must both end on an output plane, or abTEM appends an extra exit plane.
        check(self.cell[2] % step == 0 and EXIT_VACUUM_A % step == 0, f"cell c and vacuum must be multiples of {step}")
        check(self.gpts % 4 == 0, "gpts must be a multiple of 4 for the legacy quarter crop")

    @property
    def depth_step(self) -> int:
        """Å between output depths (20)."""
        return self.slice_thickness * self.planes_per_output

    @property
    def n_depths(self) -> int:
        """Number of output depths (25)."""
        return round(self.cell[2] / self.depth_step)

    @property
    def n_specimen_slices(self) -> int:
        """Slices inside the specimen (250)."""
        return round(self.cell[2] / self.slice_thickness)

    @property
    def n_slices(self) -> int:
        """Slices including the exit vacuum (260)."""
        return round((self.cell[2] + EXIT_VACUUM_A) / self.slice_thickness)

    @property
    def n_planes(self) -> int:
        """abTEM exit planes: the entrance wave, one per output depth and one after the exit vacuum (27)."""
        return self.n_depths + 2

    @property
    def thicknesses(self) -> list[int]:
        """Output depths in Å below the entrance face (20, 40, ..., 500)."""
        return [self.depth_step * (i + 1) for i in range(self.n_depths)]

    @property
    def crop(self) -> np.ndarray:
        """Prismatic's antialias crop of an FFT-ordered axis: its first and last quarter (±2.56 1/Å)."""
        quarter = self.gpts // 4
        return np.r_[0:quarter, self.gpts - quarter : self.gpts]

    @property
    def probe_position(self) -> tuple[float, float]:
        """The single probe position at fractional (0.5, 0.5) of the cell, in Å."""
        return (self.cell[0] / 2, self.cell[1] / 2)


def recipe_settings(geometry: Geometry) -> dict[str, Any]:
    """abTEM settings of the recipe, stored in every file's identity.

    .. code-block:: python

        recipe_settings(Geometry())["geometry"]["gpts"]  # 512
    """
    return {"geometry": asdict(geometry), "exit_vacuum_A": EXIT_VACUUM_A, "pbc": [True, True, False],
            "beam_entrance": "z=c (positions mirrored z -> c - z)", "abtem_version": abtem.__version__,
            "parametrization": "kirkland", "projection": "finite", "precision": "float32",
            "potential_bound": f"max(V(r) - V({POT_BOUND_A} A), 0) inside {POT_BOUND_A} A, 0 outside, no taper",
            "probe_position_A": list(geometry.probe_position), "probe_aperture": "soft",
            "azimuth": "int(sha256('abtem-azimuth-v1:<salt>:<uuid>:<name>'), 16) / 2**256 * 2 pi / m"}


# ---------------------------------------------------------------------------------------------------------------------
# Structure, potential, propagation and targets
# ---------------------------------------------------------------------------------------------------------------------


def read_prismatic_xyz(path: Path) -> tuple[Atoms, np.ndarray, str]:
    """Parse a Kirkland/Prismatic XYZ file: comment, ``a b c``, rows ``Z x y z occ sigma`` (Å), terminator ``-1``.

    Returns
    -------
    tuple[Atoms, np.ndarray, str]
        Atoms in the legacy frame (periodic cell ``a b c``), the per-atom thermal σ in Å and the file's SHA-256.

    Raises
    ------
    ValueError
        On a missing terminator, an atom row without 6 fields, a non-integer Z or an occupancy other than 1.

    .. code-block:: python

        atoms, sigmas, sha = read_prismatic_xyz(xyz_root / "unrotated/102/f248f1b7-8c86-494a-95d6-7f4b0379156a.xyz")
    """
    data = Path(path).read_bytes()
    lines = data.decode().splitlines()
    cell = [float(v) for v in lines[1].split()]
    if len(cell) != 3:
        raise ValueError(f"{path}:2: expected 'a b c', got {lines[1]!r}")
    rows = []
    for number, line in enumerate(lines[2:], start=3):
        fields = line.split()
        if fields == ["-1"]:
            break
        if len(fields) != 6:
            raise ValueError(f"{path}:{number}: expected 'Z x y z occupancy sigma', got {line!r}")
        rows.append([float(v) for v in fields])
    else:
        raise ValueError(f"{path}: missing the '-1' terminator")
    table = np.asarray(rows, dtype=float).reshape(-1, 6)
    if not np.array_equal(table[:, 0], np.round(table[:, 0])):
        raise ValueError(f"{path}: non-integer atomic number")
    if (table[:, 4] != 1).any():
        raise ValueError(f"{path}: occupancy != 1 is not supported")
    atoms = Atoms(numbers=table[:, 0].astype(int), positions=table[:, 1:4], cell=cell, pbc=True)
    return atoms, table[:, 5].copy(), hashlib.sha256(data).hexdigest()


def to_beam_frame(atoms: Atoms, vacuum: float = EXIT_VACUUM_A) -> Atoms:
    """The specimen as abTEM must see it to reproduce Prismatic's slicing: z mirrored, exit vacuum, z not periodic.

    .. code-block:: python

        beam = to_beam_frame(atoms)
        assert tuple(beam.pbc) == (True, True, False)
    """
    out = atoms.copy()
    c = out.cell.lengths()[2]
    out.positions[:, 2] = c - out.positions[:, 2]
    out.set_cell([*out.cell.lengths()[:2], c + vacuum], scale_atoms=False)
    out.pbc = (True, True, False)
    return out


def azimuth(uuid: str, salt: str, name: str) -> float:
    """Per-specimen aberration azimuth ``name`` (e.g. ``phi12``), uniform in [0, 2π/m) for an m-fold term.

    .. code-block:: python

        assert 0 <= azimuth("u", "D", "phi12") < math.pi
    """
    fraction = int(hashlib.sha256(f"abtem-azimuth-v1:{salt}:{uuid}:{name}".encode()).hexdigest(), 16) / 2**256
    return fraction * 2 * math.pi / int(name[-1])


class PotBoundKirkland(KirklandParametrization):
    """Kirkland potential truncated like Prismatic's ``potBound``: ``max(V(r) - V(bound), 0)`` inside, 0 outside.

    .. code-block:: python

        v = PotBoundKirkland().potential("Li")
        assert v(np.array([2.5]))[0] == 0
    """

    def __init__(self, bound: float = POT_BOUND_A) -> None:
        super().__init__()
        self.bound = bound

    def potential(self, symbol: str, charge: float = 0.0) -> Callable[[np.ndarray], np.ndarray]:
        full = super().potential(symbol, charge)
        edge = float(full(np.array([self.bound]))[0])

        def truncated(r: np.ndarray) -> np.ndarray:
            r = np.asarray(r)
            return np.where(r < self.bound, np.maximum(full(r) - edge, 0.0), 0.0)

        return truncated


class PotBoundIntegrals(QuadratureProjectionIntegrals):
    """abTEM's finite projection integrals of :class:`PotBoundKirkland`, cut off at the bound without a taper.

    .. code-block:: python

        potential = abtem.Potential(atoms, gpts=512, slice_thickness=2, integrator=PotBoundIntegrals())
    """

    def __init__(self, bound: float = POT_BOUND_A) -> None:
        super().__init__(parametrization=PotBoundKirkland(bound), taper=1.0)
        self.bound = bound

    def cutoff(self, symbol: str) -> float:
        return self.bound


def make_potential(specimen: Atoms, geometry: Geometry) -> abtem.PotentialArray:
    """Build the recipe's static potential of already displaced beam-frame atoms and check its slices and shape.

    .. code-block:: python

        potential = make_potential(displaced_beam_atoms, Geometry())
    """
    potential = abtem.Potential(specimen, gpts=(geometry.gpts, geometry.gpts), slice_thickness=geometry.slice_thickness,
                                integrator=PotBoundIntegrals(), exit_planes=geometry.planes_per_output)
    check(potential.num_slices == geometry.n_slices, f"{potential.num_slices} slices, expected {geometry.n_slices}")
    planes = potential.exit_planes
    check(len(planes) == geometry.n_planes and planes[0] == -1, f"unexpected exit planes {planes}")
    built = potential.build().compute()
    shape = built.array.shape
    check(shape[-3:] == (geometry.n_slices, geometry.gpts, geometry.gpts) and math.prod(shape[:-3]) == 1,
          f"unexpected potential shape {shape}")
    return built


def to_numpy(array: Any) -> np.ndarray:
    """Host copy of a NumPy or CuPy array.

    .. code-block:: python

        host = to_numpy(waves.array)
    """
    if type(array).__module__.startswith("cupy"):
        import cupy

        return cupy.asnumpy(array)
    return np.asarray(array)


def legacy_crop(patterns: np.ndarray, geometry: Geometry) -> np.ndarray:
    """Crop FFT-ordered ``(..., gpts, gpts)`` patterns like Prismatic and centre q = 0 at pixel (gpts/4, gpts/4).

    .. code-block:: python

        assert legacy_crop(np.zeros((3, 512, 512)), Geometry()).shape == (3, 256, 256)
    """
    crop = geometry.crop
    return np.fft.fftshift(patterns[..., crop, :][..., crop], axes=(-2, -1))


def simulate_raw(potential: abtem.PotentialArray, semiangle_mrad: float, aberrations: Mapping[str, float],
                 geometry: Geometry) -> tuple[np.ndarray, np.ndarray, str]:
    """Propagate the probe and return unnormalised CBEDs ``(N, N, n_depths)`` and vacuum probe ``(N, N)``, N = gpts/2.

    The third value is the array module of the propagated patterns before the host copy (``numpy`` or ``cupy``).

    .. code-block:: python

        cbeds, probe, module = simulate_raw(potential, 2.0, {}, Geometry())
    """
    probe = abtem.Probe(energy=geometry.energy_kev * 1e3, semiangle_cutoff=semiangle_mrad,
                        aberrations=dict(aberrations))
    waves = probe.multislice(potential, scan=abtem.CustomScan([geometry.probe_position]))
    patterns = waves.diffraction_patterns(max_angle="full", fftshift=False).compute().array
    module = type(patterns).__module__.split(".")[0]
    patterns = to_numpy(patterns).reshape(-1, geometry.gpts, geometry.gpts)
    check(patterns.shape[0] == geometry.n_planes, f"{patterns.shape[0]} exit planes, expected {geometry.n_planes}")
    crop = legacy_crop(patterns, geometry)
    # Plane 0 is the entrance wave, planes 1..n_depths the output depths; the last lies after the exit vacuum.
    return np.ascontiguousarray(np.moveaxis(crop[1:-1], 0, -1)), np.ascontiguousarray(crop[0]), module


def potential_slices(potential: abtem.PotentialArray, geometry: Geometry, xp: Any = np) -> Any:
    """The specimen slices only, as ``(gpts, gpts, n_specimen_slices)`` float32 on array module ``xp``.

    .. code-block:: python

        pots = potential_slices(potential, Geometry())  # (512, 512, 250)
    """
    array = potential.array
    check(array.shape[-3:] == (geometry.n_slices, geometry.gpts, geometry.gpts) and math.prod(array.shape[:-3]) == 1,
          f"unexpected potential shape {array.shape}")
    slices = array.reshape(-1, geometry.gpts, geometry.gpts)[: geometry.n_specimen_slices]
    slices = to_numpy(slices) if xp is np else xp.asarray(slices)
    return xp.moveaxis(slices, 0, -1)


def legacy_targets(pots: Any, n_depths: int, thicknesses: Sequence[int], slice_thickness: int, xp: Any = np,
                   qz_sigma: float = 1 / 20) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(qz, dataPots, dataQz)``: Tukey-windowed 3D FFT magnitude with a Gaussian qz filter, cropped onto N × N.

    Same windows, scale, crop indices, fftshift, dtypes and operation order as the legacy
    ``training_utils.get_qz_dataQZ_dataPot``; ``dataPots`` is stored as float32 before the ``dataQz`` division.

    .. code-block:: python

        qz, data_pot, data_qz = legacy_targets(pots, 25, list(range(20, 501, 20)), 2, xp=cupy)
    """
    n0, n1 = pots.shape[0] // 2, pots.shape[1] // 2
    wx = xp.asarray(signal.windows.tukey(2 * n0).reshape(2 * n0, 1, 1))
    wy = xp.asarray(signal.windows.tukey(2 * n1).reshape(1, 2 * n1, 1))
    scale = (1 / 4) / np.prod([n0, n1])
    data_pot = xp.zeros((n0, n1, n_depths), dtype=np.float32)
    data_qz = xp.zeros((n0, n1, n_depths), dtype=np.float32)
    x_aa = xp.asarray(np.array([*range(n0 // 2), *[j + n0 * 2 for j in range(-n0 // 2, 0)]]))
    y_aa = xp.asarray(np.array([*range(n1 // 2), *[j + n1 * 2 for j in range(-n1 // 2, 0)]]))
    for index in range(n_depths):
        num_planes = thicknesses[index] // slice_thickness
        wz = xp.asarray(signal.windows.tukey(num_planes).reshape(1, 1, num_planes))
        qz = np.fft.fftfreq(num_planes, slice_thickness).reshape((1, 1, num_planes))
        qz_device = xp.asarray(qz)
        qz_filter = xp.asarray(np.exp(-(qz**2) / (2 * qz_sigma**2)))
        pot_fft = xp.abs(xp.fft.fftn(pots[..., :num_planes] * (scale * wx * wy * wz))) * qz_filter
        cropped = pot_fft[x_aa][:, y_aa]
        data_pot[..., index] = xp.fft.fftshift(xp.sum(cropped, 2))
        with np.errstate(divide="ignore", invalid="ignore"):
            data_qz[..., index] = xp.fft.fftshift(xp.sum(cropped * qz_device, 2)) / data_pot[..., index]
    return qz, to_numpy(data_pot), to_numpy(data_qz)


def compute_targets(potential: abtem.PotentialArray, geometry: Geometry, backend: str
                    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(qz, dataPots, dataQz)`` of one potential with CuPy on ``gpu`` and NumPy on ``cpu``.

    .. code-block:: python

        qz, data_pot, data_qz = compute_targets(potential, Geometry(), "gpu")
    """
    if backend == "gpu":
        import cupy

        xp = cupy
    else:
        xp = np
    pots = potential_slices(potential, geometry, xp)
    return legacy_targets(pots, geometry.n_depths, geometry.thicknesses, geometry.slice_thickness, xp=xp)


def array_digest(array: np.ndarray) -> str:
    """SHA-256 of a float32 array's little-endian bytes, as the training file stores it (``dataPots`` identity).

    .. code-block:: python

        assert array_digest(f["dataPots"][()]) == record["targets_sha256"]
    """
    return hashlib.sha256(np.ascontiguousarray(array, dtype="<f4").tobytes()).hexdigest()


# ---------------------------------------------------------------------------------------------------------------------
# Training files
# ---------------------------------------------------------------------------------------------------------------------


def _tmp_name(path: Path) -> Path:
    """Private temporary name next to ``path``: unique per host, process and thread."""
    return path.with_name(f"{path.name}.tmp-{socket.gethostname()}-{os.getpid()}-{threading.get_ident()}")


def validate_training_file(path: Path, geometry: Geometry) -> int:
    """Enforce the training-file contract and return the count of non-finite ``dataQz`` pixels.

    Checks keys, shapes, dtypes, contiguous unfiltered datasets without attributes, the thickness grid, uniform
    increasing ``qx``/``qy``, finite nonnegative ``dataMeas``/``dataProbe``/``dataPots``, ``|max(dataProbe) - 1| <=
    1e-6`` with a positive sum, and ``dataQz`` finite except where ``dataPots == 0``.

    Raises
    ------
    RuntimeError
        On any violation, including a truncated or unreadable file.

    .. code-block:: python

        nonfinite = validate_training_file(path, Geometry())
    """
    n, d = geometry.gpts // 2, geometry.n_depths
    expected = {"dataMeas": ((n, n, d), "<f4"), "dataProbe": ((n, n), "<f4"), "dataPots": ((n, n, d), "<f4"),
                "dataQz": ((n, n, d), "<f4"), "qx": ((n, 1, 1), "<f8"), "qy": ((1, n, 1), "<f8"),
                "qz": ((1, 1, geometry.n_specimen_slices), "<f8"), "thicknesses": ((d,), "<i8")}
    try:
        with h5py.File(path, "r") as f:
            check(sorted(f.keys()) == sorted(expected) and len(f.attrs) == 0, f"{path}: keys {sorted(f.keys())}")
            arrays = {}
            for key, (shape, dtype) in expected.items():
                ds = f[key]
                check(isinstance(ds, h5py.Dataset), f"{path}: {key} is not a dataset")
                check(ds.shape == shape and ds.dtype.str == dtype,
                      f"{path}: {key} is {ds.shape} {ds.dtype.str}, expected {shape} {dtype}")
                plist = ds.id.get_create_plist()
                check(plist.get_layout() == h5py.h5d.CONTIGUOUS and plist.get_nfilters() == 0 and not ds.attrs,
                      f"{path}: {key} is not a contiguous unfiltered dataset without attributes")
                arrays[key] = ds[...]
    except OSError as exc:
        raise RuntimeError(f"{path}: unreadable HDF5 file ({exc})") from exc
    check(arrays["thicknesses"].tolist() == geometry.thicknesses, f"{path}: thickness grid {arrays['thicknesses']}")
    for key in ("qx", "qy"):
        step = np.diff(arrays[key].ravel())
        check(bool((step > 0).all()) and np.allclose(step, step[0]), f"{path}: {key} is not uniform and increasing")
    for key in ("dataMeas", "dataProbe", "dataPots"):
        check(bool(np.isfinite(arrays[key]).all() and (arrays[key] >= 0).all()), f"{path}: {key} not finite >= 0")
    probe = arrays["dataProbe"]
    check(abs(float(probe.max()) - 1) <= 1e-6 and float(probe.sum()) > 0, f"{path}: dataProbe max {probe.max()!r}")
    bad = ~np.isfinite(arrays["dataQz"])
    check(not (bad & (arrays["dataPots"] != 0)).any(), f"{path}: non-finite dataQz where dataPots != 0")
    return int(bad.sum())


def write_training_file(path: Path, row: pd.Series, cbeds: np.ndarray, probe: np.ndarray, qz: np.ndarray,
                        data_pot: np.ndarray, data_qz: np.ndarray, geometry: Geometry) -> tuple[str, int, int]:
    """Legacy calibration and writer into a private temporary name, validated, then ``os.replace`` into place.

    ``dataMeas`` and ``dataProbe`` are both divided by the raw probe maximum (so ``max(dataProbe) = 1``); ``qx``,
    ``qy`` and ``thicknesses`` come from the catalog row exactly as ``training_utils`` derives them.

    Returns
    -------
    tuple[str, int, int]
        The file's SHA-256, its size in bytes and its count of non-finite ``dataQz`` pixels.

    .. code-block:: python

        sha, size, nonfinite = write_training_file(path, specimen.row(2), cbeds, probe, qz, data_pot, data_qz, g)
    """
    tmp_path = _tmp_name(path)
    try:
        n = cbeds.shape
        thicknesses = [i * row.numSlices * row.sliceThickness + row.sliceThickness * row.numSlices
                       for i in range(n[2])]
        pixel_size = row.realspacePixelSizeX * 2
        qx = np.sort(np.fft.fftfreq(n[0], pixel_size)).reshape((n[0], 1, 1))
        qy = np.sort(np.fft.fftfreq(n[1], pixel_size)).reshape((1, n[1], 1))
        # Both use the raw probe maximum, so the measurement is scaled before the probe.
        scale = np.divide(1, probe.max())
        cbeds = cbeds.copy()
        cbeds *= scale
        probe = probe.copy()
        probe *= np.divide(1, probe.max())
        datasets = {"thicknesses": thicknesses, "qx": qx, "qy": qy, "qz": qz, "dataProbe": probe, "dataMeas": cbeds,
                    "dataPots": data_pot, "dataQz": data_qz}
        with h5py.File(tmp_path, "w") as f:
            for key, value in datasets.items():
                f.create_dataset(key, data=value)
        nonfinite = validate_training_file(tmp_path, geometry)
        digest, size = sha256_file(tmp_path), tmp_path.stat().st_size
        os.replace(tmp_path, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise
    return digest, size, nonfinite


def write_json_replace(path: Path, payload: Mapping[str, Any]) -> None:
    """Publish ``payload`` at ``path`` through a private temporary file and ``os.replace``.

    .. code-block:: python

        write_json_replace(sidecar, record)
    """
    tmp = _tmp_name(path)
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=True))
    os.replace(tmp, path)


# ---------------------------------------------------------------------------------------------------------------------
# Optical conditions and device
# ---------------------------------------------------------------------------------------------------------------------


def load_condition(path: Path) -> dict[str, Any]:
    """Read an optical condition file and return its resolved spec (every nominal α explicit).

    .. code-block:: python

        spec = load_condition(Path("configs/conditions/defocus_p_B.json"))
        assert spec["optics"]["2"] == {"semiangle_mrad": 2.0, "aberrations": {"C10": -2000.0}}
    """
    raw = json.loads(Path(path).read_text())
    allowed = {"condition_id", "description", "fp_seed_salt", "semiangle_mrad", "aberrations", "random_azimuths"}
    keys = {str(a) for a in NOMINAL_ALPHAS}
    problems = [f"unknown keys {sorted(set(raw) - allowed)}"] if set(raw) - allowed else []
    if not re.fullmatch(r"[A-Za-z0-9_]+", str(raw.get("condition_id", ""))):
        problems.append("condition_id must be a non-empty [A-Za-z0-9_] name")
    if not isinstance(raw.get("fp_seed_salt"), str) or not raw["fp_seed_salt"]:
        problems.append("fp_seed_salt must be a non-empty string")
    for field in ("semiangle_mrad", "aberrations"):
        if field in raw and set(raw[field]) != keys:
            problems.append(f"{field} must have exactly the keys {sorted(keys)}")
    names = [n for table in raw.get("aberrations", {}).values() for n in table] + raw.get("random_azimuths", [])
    if not all(re.fullmatch(r"(C|phi)\d\d", n) for n in names):
        problems.append(f"aberration names must look like C10 / phi12: {names}")
    if problems:
        raise Refused(f"{path}: " + "; ".join(problems))
    optics = {k: {"semiangle_mrad": float(raw.get("semiangle_mrad", {}).get(k, int(k))),
                  "aberrations": {n: float(v) for n, v in raw.get("aberrations", {}).get(k, {}).items()}}
              for k in sorted(keys, key=int)}
    return {"condition_id": raw["condition_id"], "fp_seed_salt": raw["fp_seed_salt"], "optics": optics,
            "random_azimuths": sorted(raw.get("random_azimuths", []))}


def resolve_optics(spec: Mapping[str, Any], uuid: str, nominal_alpha: int) -> tuple[float, dict[str, float]]:
    """Effective semiangle and aberrations of one condition for one specimen, including per-specimen azimuths.

    .. code-block:: python

        alpha, aberrations = resolve_optics(spec, uuid, 2)
    """
    optics = spec["optics"][str(int(nominal_alpha))]
    aberrations = dict(optics["aberrations"])
    for name in spec["random_azimuths"]:
        aberrations[name] = azimuth(uuid, spec["fp_seed_salt"], name)
    return optics["semiangle_mrad"], aberrations


def select_gpu() -> str:
    """Probe CuPy once (allocation and cuFFT), configure abTEM for the GPU in float32 and return the device name.

    Raises
    ------
    Refused
        If the probe fails; generation never falls back to the CPU.

    .. code-block:: python

        device_name = select_gpu()
    """
    try:
        import cupy

        spectrum = cupy.fft.fft(cupy.ones(64, dtype=cupy.complex64))
        cupy.cuda.Device().synchronize()
        check(abs(complex(spectrum[0].get()) - 64) < 1e-3, "wrong cuFFT result")
        name = cupy.cuda.runtime.getDeviceProperties(cupy.cuda.Device().id)["name"]
        name = name.decode() if isinstance(name, bytes) else str(name)
    except Exception as exc:  # any CuPy, driver, device or cuFFT failure
        raise Refused(f"CUDA probe failed ({type(exc).__name__}: {exc}); run this inside a GPU allocation") from exc
    abtem.config.set({"device": "gpu", "precision": "float32", "diagnostics.progress_bar": False})
    return name


def synchronize(backend: str) -> None:
    """Wait for queued GPU kernels, so a step's time is not charged to the next step."""
    if backend == "gpu":
        import cupy

        cupy.cuda.Device().synchronize()


def gpu_pool_bytes(backend: str) -> int | None:
    """CuPy pool footprint (its high-water mark until released), or None on the CPU."""
    if backend != "gpu":
        return None
    import cupy

    return int(cupy.get_default_memory_pool().total_bytes())


def release_gpu_pool(backend: str) -> None:
    """Return CuPy's pooled GPU memory after a potential has been dropped."""
    if backend == "gpu":
        import cupy

        cupy.get_default_memory_pool().free_all_blocks()
