"""Partially correlated thermal fields: the archive sampler and its finite-sample statistics (S2-01).

The sampler is ported from ``18_GenerateData/4D-MAKE-abTEM/scripts/partial_thermal.py`` (SHA-256
``801e4bdf7ad92d40``, recorded in ``rho_grid_v1/run_manifest.json``) without changes to seeds or arithmetic. One pool
is ``(master_seed, uuid, draw_id)``: five standard-normal arrays (one shared stream, one private stream per slot)
mixed at correlation ρ into four fields

    u_i = σ_a (√ρ Z_shared + √(1 − ρ) Z_i),   i = 0..3,

so each component has variance σ_a² and two fields have component covariance ρσ_a².

.. code-block:: python

    normals = group_normals(20261129, uuid, 0, len(beam))
    fields = [displace(beam, u) for u in displacements(sigmas, 0.95, normals)]
"""

import hashlib
import json
import math
from collections.abc import Mapping
from itertools import combinations
from typing import Any

import numpy as np
from ase import Atoms

SAMPLER_VERSION = "partial-thermal-sampler-v1"
N_SLOTS = 4
STREAMS = ("shared", *(f"slot-{i}" for i in range(N_SLOTS)))
AXES = ("x", "y", "z")


def stream_seed(master_seed: int, uuid: str, draw_id: int, stream: str) -> int:
    """PCG64 seed of one named stream: SHA-256 of the JSON list ``[version, master_seed, uuid, draw_id, stream]``.

    .. code-block:: python

        assert stream_seed(1, "u", 0, "shared") != stream_seed(1, "u", 0, "slot-0")
    """
    payload = json.dumps([SAMPLER_VERSION, int(master_seed), str(uuid), int(draw_id), str(stream)],
                         separators=(",", ":"))
    return int(hashlib.sha256(payload.encode()).hexdigest(), 16)


def group_normals(master_seed: int, uuid: str, draw_id: int, n_atoms: int) -> dict[str, np.ndarray]:
    """The five ``(n_atoms, 3)`` standard-normal arrays of one pool, keyed by stream name.

    .. code-block:: python

        normals = group_normals(20261129, uuid, 0, len(beam))
    """
    return {s: np.random.Generator(np.random.PCG64(stream_seed(master_seed, uuid, draw_id, s))).standard_normal(
        (n_atoms, 3)) for s in STREAMS}


def displacements(sigmas: np.ndarray, rho: float, normals: Mapping[str, np.ndarray]) -> list[np.ndarray]:
    """The four slots' displacements ``σ_a (√ρ Z_shared + √(1 − ρ) Z_i)`` in Å, each ``(n_atoms, 3)``.

    Raises
    ------
    ValueError
        If ρ is not finite or outside [0, 1], or ``sigmas`` is not one finite, nonnegative value per normal row.

    .. code-block:: python

        u = displacements(sigmas, 0.95, normals)  # u[i][a] is atom a's (dx, dy, dz) in slot i
    """
    rho = float(rho)
    if not (math.isfinite(rho) and 0.0 <= rho <= 1.0):
        raise ValueError(f"rho must be finite and in [0, 1], not {rho!r}")
    sigmas = np.asarray(sigmas, dtype=float)
    if sigmas.ndim != 1 or any(normals[s].shape != (len(sigmas), 3) for s in STREAMS):
        raise ValueError(f"{sigmas.shape} sigmas do not align with normals {[normals[s].shape for s in STREAMS]}")
    if not (np.isfinite(sigmas).all() and (sigmas >= 0).all()):
        raise ValueError("sigmas must be finite and nonnegative")
    shared, private = math.sqrt(rho), math.sqrt(1.0 - rho)
    return [sigmas[:, None] * (shared * normals["shared"] + private * normals[f"slot-{i}"]) for i in range(N_SLOTS)]


def displace(beam: Atoms, u: np.ndarray) -> Atoms:
    """A copy of the equilibrium beam-frame atoms moved by ``u``; order, numbers, cell and pbc are kept.

    .. code-block:: python

        field = displace(beam, u[0])
    """
    if u.shape != (len(beam), 3):
        raise ValueError(f"displacement {u.shape} for {len(beam)} atoms")
    out = beam.copy()
    out.positions = beam.positions + u
    return out


def field_digest(atoms: Atoms) -> str:
    """SHA-256 of a displaced field (atomic numbers, cell, float64 positions), taken before abTEM wraps anything.

    .. code-block:: python

        digest = field_digest(displace(beam, u[0]))
    """
    digest = hashlib.sha256()
    for array, dtype in ((atoms.numbers, "<i8"), (atoms.cell.array, "<f8"), (atoms.positions, "<f8")):
        digest.update(np.ascontiguousarray(array, dtype=dtype).tobytes())
    return digest.hexdigest()


def field_statistics(sigmas: np.ndarray, rho: float, fields: list[np.ndarray], z: float = 5.0
                     ) -> list[dict[str, Any]]:
    """Finite-sample checks of four displacement fields against the sampler's analytic moments.

    For atoms with σ > 0 and each axis: the mean square of ``u_i / σ`` is 1 (standard error √(2/n)); the zero-mean
    correlation of ``u_i / σ`` and ``u_j / σ`` is ρ (standard error (1 − ρ²)/√n). Over all atoms and axes, the RMS of
    ``u_i − u_j`` is √(2(1 − ρ)) RMS(σ) (relative standard error 1/√(6n)). Each check passes within ``z`` standard
    errors plus 1e-12.

    Parameters
    ----------
    sigmas : np.ndarray
        Per-atom σ in Å.
    rho : float
        Correlation the fields were drawn with.
    fields : list[np.ndarray]
        The four ``(n_atoms, 3)`` displacements of :func:`displacements`.
    z : float
        Tolerance in standard errors.

    Returns
    -------
    list[dict[str, Any]]
        One row per check: ``statistic, slots, axis, n, observed, expected, tolerance, passed``.

    .. code-block:: python

        rows = field_statistics(sigmas, 0.95, displacements(sigmas, 0.95, normals))
    """
    sigmas = np.asarray(sigmas, dtype=float)
    positive = sigmas > 0
    n = int(positive.sum())
    scaled = [u[positive] / sigmas[positive, None] for u in fields]
    rows = []

    def add(statistic: str, slots: str, axis: str, observed: float, expected: float, error: float) -> None:
        tolerance = z * error + 1e-12
        rows.append({"statistic": statistic, "slots": slots, "axis": axis, "n": n, "observed": observed,
                     "expected": expected, "tolerance": tolerance, "passed": abs(observed - expected) <= tolerance})

    for i, x in enumerate(scaled):
        for a, axis in enumerate(AXES):
            add("variance / sigma^2", str(i), axis, float(np.mean(x[:, a] ** 2)), 1.0, math.sqrt(2 / n))
    for i, j in combinations(range(len(fields)), 2):
        for a, axis in enumerate(AXES):
            xi, xj = scaled[i][:, a], scaled[j][:, a]
            correlation = float(np.sum(xi * xj) / math.sqrt(np.sum(xi**2) * np.sum(xj**2)))
            add("correlation", f"{i}-{j}", axis, correlation, rho, (1 - rho**2) / math.sqrt(n))
        expected = math.sqrt(2 * (1 - rho)) * math.sqrt(float(np.mean(sigmas**2)))
        observed = math.sqrt(float(np.mean((fields[i] - fields[j]) ** 2)))
        add("difference RMS (A)", f"{i}-{j}", "all", observed, expected, expected / math.sqrt(6 * len(sigmas)))
    return rows
