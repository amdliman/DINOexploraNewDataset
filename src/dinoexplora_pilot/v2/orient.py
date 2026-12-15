"""Genuine beam orientations (V2 Stage 3): a catalogued zone axis of a verified parent, rebuilt as a periodic specimen.

The corrected structures (``structures_corrected_v1``) hold one unrotated 50 x 50 x 500 Å crop per specimen, written by
``18_GenerateData/4D-MAKE-abTEM/scripts/build_structures.py`` (SHA-256 ``f1fa0124c5aa…``, Gate 3b) as the atoms
``(n + f) M + o`` inside the box, with near-coincident atoms across the x/y seam (< 0.5 Å) dropped. ``tile`` and
``seam_drops`` below are ported from that script without changes to arithmetic or order.

- **Unit cell.** The parent's lattice rows ``M``, fractional sites, atomic numbers and the legacy full-precision
  anchor come from its generation shard (pickled pymatgen objects). The shard is read here without pymatgen: a stub
  unpickler keeps the pickled state of every pymatgen object.
- **Verified parent.** The cell, tiled from the parent's recorded anchor atom and site with the ported builder, must
  reproduce the parent's corrected XYZ file byte for byte (its structure-manifest SHA-256).
- **Orientation.** A zone entity ``[u v w]`` of the catalog is read as the real-space direction ``d = [u v w] M`` of
  the corrected lattice. The lattice rows are rotated by the minimal proper rotation taking ``d`` to +z; the anchor atom
  keeps its position; the crop is tiled and its seam resolved exactly as the parent's was; σ is 0.078 Å as in every
  corrected structure. Two directions are the same orientation if a symmetry of the lattice metric (integer matrices
  with entries in {-1, 0, 1}) maps one within ``tolerance_deg`` of the other.

.. code-block:: python

    cell = read_unit_cell(shard_path, uuid, anchor_atom, anchor_site)
    assert hashlib.sha256(parent_text(cell).encode()).hexdigest() == xyz_manifest_row["xyz_sha256"]
    built = build_orientation(cell, (2, 1, 1))
"""

import hashlib
import io
import itertools
import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pandas as pd
from ase.data import atomic_numbers
from pandas.compat import pickle_compat
from scipy.spatial import cKDTree

ORIENT_VERSION = "v2-orient-v1"
BOX = np.array([50.0, 50.0, 500.0])   # the corrected crop (Å), as build_structures.BOX
SNAP_A = 1e-7                          # build_structures.SNAP_A: atoms this close to a lower face sit on it
OVERLAP_A = 0.5                        # build_structures.OVERLAP_A: seam clash limit
SIGMA_A = 0.078                        # every corrected structure's thermal sigma
BUILDER = {"path": "/pscratch/sd/i/iman/5_4DSTEM/18_GenerateData/4D-MAKE-abTEM/scripts/build_structures.py",
           "sha256": "f1fa0124c5aadd3784400c50f33b54691c38627197c2a63759d6d9f44778ae99",
           "ported": ["tile", "seam_drops", "write_xyz (text format)"]}
ROTATION = ("minimal proper rotation taking d = [u v w] M to +z (Rodrigues; identity if d is +z, diag(1, -1, -1) if "
            "-z); lattice rows M' = M R^T; origin o' = anchor - f_site M' (the anchor atom stays in place)")


# ---------------------------------------------------------------------------------------------------------------------
# Unit cells from the generation shards
# ---------------------------------------------------------------------------------------------------------------------


class _Stub:
    """Stand-in for a pymatgen or monty class: keeps the constructor arguments and the pickled state."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._args = args

    def __setstate__(self, state: Any) -> None:
        self._state = state


class _ShardUnpickler(pickle_compat.Unpickler):
    """pandas' compatibility unpickler with every pymatgen/monty class replaced by a :class:`_Stub` subclass."""

    _stubs: ClassVar[dict[tuple[str, str], type]] = {}

    def find_class(self, module: str, name: str) -> Any:
        if module.startswith(("pymatgen", "monty")):
            return self._stubs.setdefault((module, name), type(name, (_Stub,), {"_module": module}))
        return super().find_class(module, name)


@dataclass(frozen=True)
class UnitCell:
    """One parent's source cell and the anchor its corrected crop was built from.

    .. code-block:: python

        cell.lattice   # (3, 3) rows a, b, c in Å (pymatgen lattice.matrix)
    """

    uuid: str
    lattice: np.ndarray
    frac: np.ndarray
    numbers: np.ndarray
    anchor: np.ndarray
    site: int

    def digest(self) -> str:
        """SHA-256 of the float64 lattice, fractional sites, int64 numbers, anchor and site.

        .. code-block:: python

            cell.digest()[:12]
        """
        h = hashlib.sha256()
        for array, dtype in ((self.lattice, "<f8"), (self.frac, "<f8"), (self.numbers, "<i8"), (self.anchor, "<f8"),
                             (np.array([self.site]), "<i8")):
            h.update(np.ascontiguousarray(array, dtype=dtype).tobytes())
        return h.hexdigest()


def read_unit_cell(shard: Path | str, uuid: str, anchor_atom: int, anchor_site: int) -> UnitCell:
    """The ordered source cell of ``uuid`` from its generation shard, with the anchor the structure manifest records.

    Raises
    ------
    ValueError
        If the shard has no unique row for ``uuid``, or a site is disordered or partially occupied.

    .. code-block:: python

        cell = read_unit_cell(legacy / "unrotated" / entry["shard"], uuid, entry["anchor_atom"], entry["anchor_site"])
    """
    with open(shard, "rb") as handle:
        table = _ShardUnpickler(io.BufferedReader(handle)).load()
    rows = table[table["uuid"].astype(str) == uuid]
    if len(rows) != 1:
        raise ValueError(f"{shard}: {len(rows)} rows for {uuid}")
    row = rows.iloc[0]
    state = row["structure"]._state
    lattice = np.array(state["_lattice"]._state["_matrix"], dtype=float)
    frac, numbers = [], []
    for site in state["_sites"]:
        species = site._state["_species"]._state["_data"]
        if len(species) != 1 or abs(float(next(iter(species.values()))) - 1) > 1e-9:
            raise ValueError(f"{uuid}: disordered or partially occupied site {species}")
        frac.append(np.array(site._state["_frac_coords"], dtype=float))
        numbers.append(atomic_numbers[next(iter(species))._args[0]])
    super_cell = np.asarray(row["super_cell"])
    anchor = super_cell[int(anchor_atom), :3].astype(float)
    return UnitCell(uuid, lattice, np.array(frac), np.array(numbers, dtype=int), anchor, int(anchor_site))


# ---------------------------------------------------------------------------------------------------------------------
# The ported builder
# ---------------------------------------------------------------------------------------------------------------------


def tile(lattice: np.ndarray, frac: np.ndarray, numbers: np.ndarray, origin: np.ndarray
         ) -> tuple[np.ndarray, np.ndarray]:
    """Atoms ``(n + f) lattice + origin`` inside ``[0, BOX)``, with the legacy face snapping; ``(positions, Z)``.

    Ported from ``build_structures.tile``.

    .. code-block:: python

        positions, z = tile(np.eye(3) * 2.5, np.zeros((1, 3)), np.array([14]), np.zeros(3))
        assert len(z) == 20 * 20 * 200
    """
    corners = np.array(list(itertools.product(*[(0.0, b) for b in BOX])))
    corner_frac = (corners - origin) @ np.linalg.inv(lattice)
    # Every integer translation whose cell can reach the box, for any site.
    lo = np.floor(corner_frac.min(0) - frac.max(0)).astype(int)
    hi = np.ceil(corner_frac.max(0) - frac.min(0)).astype(int)
    grid = np.stack(np.meshgrid(*(np.arange(a, b + 1) for a, b in zip(lo, hi, strict=True)), indexing="ij"),
                    -1).reshape(-1, 3)
    positions, z = [], []
    for site, number in zip(frac, numbers, strict=True):
        p = (grid + site) @ lattice + origin
        p[np.abs(p) < SNAP_A] = 0.0
        keep = ((p >= 0) & (p < BOX)).all(1)
        positions.append(p[keep])
        z.append(np.full(keep.sum(), number))
    return np.vstack(positions), np.concatenate(z)


def seam_drops(positions: np.ndarray, limit: float = OVERLAP_A) -> np.ndarray:
    """Atoms to drop so that no pair is closer than ``limit`` across the periodic x/y boundary of the box.

    Ported from ``build_structures.seam_drops``: closest pairs first, the atom of a clashing pair nearer the upper x/y
    faces is dropped.

    Raises
    ------
    ValueError
        If a pair inside the box (not across the seam) is closer than ``limit``.

    .. code-block:: python

        positions, z = tile(np.eye(3) * 3.0, np.zeros((1, 3)), np.array([14]), np.zeros(3))
        kept = positions[~seam_drops(positions, 2.5)]
    """
    pairs = cKDTree(positions, boxsize=[BOX[0], BOX[1], 2 * BOX[2]]).query_pairs(limit, output_type="ndarray")
    drop = np.zeros(len(positions), bool)
    if not len(pairs):
        return drop
    delta = positions[pairs[:, 1]] - positions[pairs[:, 0]]
    if (np.linalg.norm(delta, axis=1) < limit).any():
        raise ValueError("a pair inside the box is closer than the limit: not a seam clash")
    delta[:, :2] -= np.rint(delta[:, :2] / BOX[:2]) * BOX[:2]
    upper = np.minimum(BOX[0] - positions[:, 0], BOX[1] - positions[:, 1])  # distance to the nearer upper face
    for i, j in pairs[np.argsort(np.linalg.norm(delta, axis=1), kind="stable")]:
        if not (drop[i] or drop[j]):
            drop[j if (upper[j], -j) < (upper[i], -i) else i] = True
    return drop


def xyz_text(numbers: np.ndarray, positions: np.ndarray, comment: str) -> str:
    """A Kirkland/Prismatic XYZ file in the corrected builder's exact format (σ 0.078 Å, occupancy 1, ``-1``).

    .. code-block:: python

        text = xyz_text(z, positions, "comment")
    """
    rows = "\n".join(f"{n} {x:9.6f} {y:9.6f} {d:9.6f} 1.000000 0.078000"
                     for n, (x, y, d) in zip(numbers, positions, strict=True))
    return f"{comment}\n{BOX[0]:.6f} {BOX[1]:.6f} {BOX[2]:.6f}\n{rows}\n-1"


def crop(cell: UnitCell, lattice: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """The tiled crop of ``cell``'s sites on ``lattice`` (rows), anchored on the cell's anchor atom, after seam drops.

    Returns positions, atomic numbers and the number of seam-dropped atoms.

    .. code-block:: python

        positions, z, dropped = crop(cell, cell.lattice)
    """
    positions, z = tile(lattice, cell.frac, cell.numbers, cell.anchor - cell.frac[cell.site] @ lattice)
    drop = seam_drops(positions)
    return positions[~drop], z[~drop], int(drop.sum())


def parent_text(cell: UnitCell) -> str:
    """The parent's corrected XYZ file as the corrected builder wrote it (comment line included).

    .. code-block:: python

        assert hashlib.sha256(parent_text(cell).encode()).hexdigest() == manifest_row["xyz_sha256"]
    """
    positions, z, _ = crop(cell, cell.lattice)
    comment = ("xyz rebuilt with lattice rows (n + f) M + o by 4D-MAKE-abTEM scripts/build_structures.py (plan Stage "
               f"3b); anchor {cell.anchor.tolist()}")
    return xyz_text(z, positions, comment)


# ---------------------------------------------------------------------------------------------------------------------
# Orientations
# ---------------------------------------------------------------------------------------------------------------------


def rotation_to_beam(direction: np.ndarray) -> np.ndarray:
    """The minimal proper rotation taking ``direction`` to +z.

    .. code-block:: python

        R = rotation_to_beam(np.array([1.0, 1.0, 0.0]))
        assert np.allclose(R @ np.array([1, 1, 0]) / np.sqrt(2), [0, 0, 1])
    """
    d = np.asarray(direction, dtype=float)
    d = d / np.linalg.norm(d)
    c = float(d[2])
    if c > 1 - 1e-15:
        return np.eye(3)
    if c < -1 + 1e-15:
        return np.diag([1.0, -1.0, -1.0])
    k = np.cross(d, [0.0, 0.0, 1.0])
    s = float(np.linalg.norm(k))
    k /= s
    skew = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + s * skew + (1 - c) * skew @ skew


def metric_symmetries(lattice: np.ndarray, rel_tol: float = 1e-3) -> np.ndarray:
    """Integer matrices ``T`` (entries -1, 0, 1, det ±1) that preserve the lattice metric: ``T G T^T = G``.

    Each maps a direction ``[u v w]`` to the equivalent direction ``[u v w] T`` of the lattice's point symmetry (a
    superset of the crystal's, so the test for distinct orientations is conservative).

    .. code-block:: python

        len(metric_symmetries(np.eye(3) * 4.0))   # 48 for a cubic metric
    """
    gram = lattice @ lattice.T
    values = np.array(list(itertools.product((-1, 0, 1), repeat=9)), dtype=float).reshape(-1, 3, 3)
    values = values[np.abs(np.abs(np.linalg.det(values)) - 1) < 1e-9]
    transformed = np.einsum("nij,jk,nlk->nil", values, gram, values)
    scale = np.abs(gram).max()
    return values[np.abs(transformed - gram).max(axis=(1, 2)) <= rel_tol * scale]


def line_angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    """Angle between the lines (not the arrows) along ``a`` and ``b``, in degrees.

    .. code-block:: python

        assert line_angle_deg(np.array([0, 0, 1.0]), np.array([0, 0, -2.0])) == 0.0
    """
    c = abs(float(np.dot(a, b))) / (np.linalg.norm(a) * np.linalg.norm(b))
    return math.degrees(math.acos(min(1.0, c)))


def closest_equivalent_deg(uvw: Sequence[float], other: np.ndarray, lattice: np.ndarray, group: np.ndarray) -> float:
    """Smallest angle between ``other`` (Cartesian, parent frame) and any metric-equivalent copy of ``[u v w]``.

    .. code-block:: python

        closest_equivalent_deg((1, 0, 0), np.array([0, 0, 1.0]), np.eye(3), metric_symmetries(np.eye(3)))   # 0.0
    """
    copies = np.einsum("i,nij,jk->nk", np.asarray(uvw, dtype=float), group, lattice)
    return min(line_angle_deg(c, other) for c in copies)


@dataclass
class Oriented:
    """One orientation's atoms and the facts that verify it.

    .. code-block:: python

        built.numbers, built.positions, built.facts["column_fraction"]
    """

    numbers: np.ndarray
    positions: np.ndarray
    rotation: np.ndarray
    lattice: np.ndarray
    facts: dict[str, Any]


def column_fraction(positions: np.ndarray, decimals: int = 4) -> float:
    """Fraction of atoms that share their projected (x, y) position (to ``10**-decimals`` Å) with another atom.

    Along a zone axis every atom sits in a column parallel to the beam; along a generic direction almost none do.

    .. code-block:: python

        column_fraction(built.positions)   # 1.0 on a zone axis
    """
    _, inverse, counts = np.unique(np.round(positions[:, :2], decimals), axis=0, return_inverse=True,
                                   return_counts=True)
    return float((counts[inverse.ravel()] >= 2).mean())


def build_orientation(cell: UnitCell, uvw: Sequence[int], parent_atoms: int | None = None) -> Oriented:
    """The crop of ``cell`` with the zone axis ``[u v w]`` along the beam, and its checks.

    ``facts`` holds the residual of the rotated axis off +z, atom and seam counts, the shortest periodic distance, the
    column fraction, the composition difference from the cell and, when ``parent_atoms`` is given, the atom-count ratio
    to the parent crop (the density check).

    .. code-block:: python

        built = build_orientation(cell, (2, 1, 1), parent_atoms=125857)
    """
    direction = np.asarray(uvw, dtype=float) @ cell.lattice
    rotation = rotation_to_beam(direction)
    lattice = cell.lattice @ rotation.T
    positions, z, dropped = crop(cell, lattice)
    nn = cKDTree(positions, boxsize=[BOX[0], BOX[1], 2 * BOX[2]]).query(positions, k=2)[0][:, 1]
    species, counts = np.unique(cell.numbers, return_counts=True)
    built_counts = np.array([(z == s).sum() for s in species])
    axis = direction @ rotation.T
    facts = {"uvw": [int(v) for v in uvw], "axis_xy_residual": float(np.hypot(*axis[:2]) / np.linalg.norm(axis)),
             "repeat_A": float(np.linalg.norm(direction) / math.gcd(*(int(abs(v)) for v in uvw))),
             "rotation_det": float(np.linalg.det(rotation)),
             "rotation_orthogonality": float(np.abs(rotation @ rotation.T - np.eye(3)).max()),
             "atoms": len(z), "seam_dropped": dropped, "nn_periodic_min_A": float(nn.min()),
             "column_fraction": column_fraction(positions),
             "composition_l1": float(np.abs(built_counts / len(z) - counts / counts.sum()).sum()),
             "atom_ratio_to_parent": len(z) / parent_atoms if parent_atoms else None,
             "rotation": rotation.tolist(), "lattice_rows_A": lattice.tolist()}
    return Oriented(z, positions, rotation, lattice, facts)


def orientation_passed(facts: Mapping[str, Any], density_tol: float = 0.05) -> bool:
    """The structural acceptance of a built orientation.

    The axis lies on +z (1e-9), the rotation is proper, no atom pair is closer than the seam limit, every atom stands in
    a column (>= 0.99) and the atom count is within ``density_tol`` of the parent's. The crop's composition is recorded
    only: box faces cut partial cells, so a crop (the parent's included) can differ from the cell by a few percent.

    .. code-block:: python

        assert orientation_passed(built.facts)
    """
    ratio = facts.get("atom_ratio_to_parent")
    return bool(facts["axis_xy_residual"] < 1e-9 and abs(facts["rotation_det"] - 1) < 1e-9
                and facts["rotation_orthogonality"] < 1e-9 and facts["nn_periodic_min_A"] >= OVERLAP_A
                and facts["column_fraction"] >= 0.99 and (ratio is None or abs(ratio - 1) <= density_tol))


def orientation_comment(cell: UnitCell, uvw: Sequence[int], parent_sha256: str) -> str:
    """The comment line of an oriented XYZ file: what was built, from which parent and how.

    .. code-block:: python

        orientation_comment(cell, (2, 1, 1), parent_sha)
    """
    return (f"{ORIENT_VERSION}: zone [{' '.join(str(int(v)) for v in uvw)}] of parent {cell.uuid} "
            f"(xyz {parent_sha256[:16]}, cell {cell.digest()[:16]}) along +z; ported build_structures tile + seam "
            f"rule; anchor {cell.anchor.tolist()}")


def write_once_text(path: Path, text: str) -> str:
    """Write ``text`` atomically unless ``path`` exists; an existing file must hold the same bytes. Returns its SHA-256.

    Raises
    ------
    FileExistsError
        If the file exists with other content.

    .. code-block:: python

        sha = write_once_text(root / "x.xyz", text)
    """
    data = text.encode()
    if path.exists():
        if path.read_bytes() != data:
            raise FileExistsError(f"{path} exists with other content; an orientation recipe change needs a new version")
        return hashlib.sha256(data).hexdigest()
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    os.replace(tmp, path)
    return hashlib.sha256(data).hexdigest()


def sidecar(identity: Mapping[str, Any], sha256: str, facts: Mapping[str, Any]) -> str:
    """The JSON record written next to an oriented XYZ file (identity, file digest, checks).

    .. code-block:: python

        text = sidecar(identity, sha, built.facts)
    """
    return json.dumps({"identity": identity, "xyz_sha256": sha256, "facts": facts}, indent=1, sort_keys=True) + "\n"


def legacy_rows(rotated_root: Path | str, uuid: str) -> pd.DataFrame:
    """The legacy simulation rows of one catalogued orientation (one per nominal α) as a catalog-like table.

    Columns are those of ``master_simulation.pkl`` plus ``uuid`` (text) and the nominal ``sim_id`` (stem of
    ``filenameOutput``); an orientation without legacy rows returns an empty table.

    .. code-block:: python

        rows = legacy_rows(cfg["data_plan"]["orientation"]["rotated_root"], uuid)
    """
    path = Path(rotated_root) / uuid / "simulation_dataframe.pkl"
    if not path.is_file():
        return pd.DataFrame()
    rows = pd.read_pickle(path).reset_index(drop=True)
    rows["uuid"] = rows["uuid"].astype(str)
    rows["sim_id"] = rows["filenameOutput"].map(lambda p: Path(str(p)).name.removesuffix("_prismatic.h5"))
    return rows
