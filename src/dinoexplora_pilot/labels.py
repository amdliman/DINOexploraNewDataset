"""A7 label cache and view/label pairing.

A label record belongs to one physical target plane and one effective geometry. Its key is the stored stack's
``dataPots`` SHA-256 (the manifest's ``targets_sha256``, not a regenerated copy's), the depth index and depth in Å, the
**effective** semiangle and the energy. The cache namespace is the A7 code/config identity together with the detector
grid. Adapted from ``17_DINOexplora/src/explora4d/a7_cache.py`` (SHA-256 ``b4805c3baf183ab6…``): the SQLite layout and
frame-atomic commits are kept, and the frame key now uses the target digest and effective α instead of a frozen
frame ID.

.. code-block:: python

    with LabelCache.open(cache_path(cfg)) as cache:
        labels, created = cache.labels_for_view(view)
        verify_pairing(view, labels)
"""

import hashlib
import inspect
import json
import sqlite3
import zlib
from collections.abc import Iterator, Mapping
from contextlib import closing, contextmanager
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
from py4DSTEM.preprocess.utils import filter_2D_maxima

from dinoexplora_pilot import a7
from dinoexplora_pilot.physics import array_digest, load_condition, resolve_optics

CACHE_FORMAT = 2
LABEL_COLUMNS = ["rank", *a7.PEAK_COLUMNS]


class PairingError(ValueError):
    """A view and a target or label record do not belong together."""


@dataclass(frozen=True)
class LabelKey:
    """Identity of one label record: stored target stack, depth and effective geometry.

    .. code-block:: python

        key = view_key(view)
        key.targets_sha256[:16], key.depth_index, key.alpha_eff_mrad
    """

    targets_sha256: str
    depth_index: int
    depth_A: int
    alpha_eff_mrad: float
    energy_kev: float


@dataclass(frozen=True)
class Labels:
    """A7 labels of one key: accepted centers in detector order (with ranks) and the rejected-site ignore mask.

    Attributes
    ----------
    key : LabelKey
        Target, depth and effective geometry.
    plane_sha256 : str
        SHA-256 of the native float32 plane the labels were derived from.
    beam_radius_px : float
        Direct-beam exclusion radius at ``key.alpha_eff_mrad``.
    peaks : pd.DataFrame
        Columns :data:`LABEL_COLUMNS`; an empty table is a valid record.
    ignore_mask : np.ndarray
        256 × 256 Boolean mask of the nearest pixels of rejected candidates.

    .. code-block:: python

        labels.peaks[["row", "col"]].to_numpy(), labels.digest()
    """

    key: LabelKey
    plane_sha256: str
    beam_radius_px: float
    peaks: pd.DataFrame
    ignore_mask: np.ndarray

    def centers_sha256(self) -> str:
        """SHA-256 of the ordered (rank, row, col, z, I_G) float64 values.

        .. code-block:: python

            assert a.centers_sha256() == b.centers_sha256()
        """
        return hashlib.sha256(np.ascontiguousarray(self.peaks[LABEL_COLUMNS].to_numpy(np.float64)).tobytes()
                              ).hexdigest()

    def mask_sha256(self) -> str:
        """SHA-256 of the packed ignore mask.

        .. code-block:: python

            assert a.mask_sha256() == b.mask_sha256()
        """
        return hashlib.sha256(np.packbits(self.ignore_mask, bitorder="little").tobytes()).hexdigest()

    def digest(self) -> str:
        """SHA-256 of the key, plane digest, ordered centers and mask: equal digests mean identical labels.

        .. code-block:: python

            assert labels_a.digest() == labels_b.digest()
        """
        text = json.dumps([asdict(self.key), self.plane_sha256, self.centers_sha256(), self.mask_sha256()])
        return hashlib.sha256(text.encode()).hexdigest()


def method_identity() -> dict[str, Any]:
    """A7 code/config version and detector grid: the cache namespace.

    Includes the A7 parameters, the SHA-256 of ``a7.py`` and of the py4DSTEM maxima functions, and the package versions
    that determine the labels' bytes.

    .. code-block:: python

        method_identity()["method"]["a7_source_sha256"]
    """
    return {
        "format": CACHE_FORMAT,
        "key": "stored dataPots stack SHA-256 (little-endian float32), depth index and A, effective alpha, energy",
        "method": {
            "name": "A7",
            "maxima": dict(a7.MAXIMA_OPTIONS),
            "min_z": a7.Z_MIN,
            "ring_squared_px_inclusive": [9, 49],
            "mad_scale": 1.4826,
            "edge_min_px": 2,
            "direct_beam_margin_px": 1.0,
            "a7_source_sha256": hashlib.sha256(Path(a7.__file__).read_bytes()).hexdigest(),
            "get_maxima_2D_sha256": hashlib.sha256(inspect.getsource(a7.get_maxima_2D).encode()).hexdigest(),
            "filter_2D_maxima_sha256": hashlib.sha256(inspect.getsource(filter_2D_maxima).encode()).hexdigest(),
        },
        "grid": {"shape": list(a7.SHAPE), "center_rc": list(a7.CENTER), "dq_inv_A_per_px": a7.DQ,
                 "energy_kV": a7.ENERGY_KV, "wavelength_A": float(a7.WAVELENGTH_A)},
        "versions": {k: version(k) for k in ("numpy", "scipy", "py4DSTEM")},
    }


def identity_key(identity: Mapping[str, Any]) -> str:
    """SHA-256 of the canonical JSON of a cache identity.

    .. code-block:: python

        identity_key(method_identity())[:16]
    """
    return hashlib.sha256(json.dumps(identity, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def cache_path(cache_dir: Path | str, identity: Mapping[str, Any] | None = None) -> Path:
    """The SQLite file of this A7 identity inside ``cache_dir`` (``$PILOT/labels/a7``).

    .. code-block:: python

        path = cache_path(cfg["labels"]["a7_cache_dir"])
    """
    return Path(cache_dir) / f"a7-{identity_key(identity or method_identity())[:16]}.sqlite3"


def view_key(view: Mapping[str, Any], alpha_eff_mrad: float | None = None) -> LabelKey:
    """The label key of a manifest view, optionally at another effective semiangle (a common-geometry comparison).

    .. code-block:: python

        own = view_key(view)
        common = view_key(view, alpha_eff_mrad=float(view["nominal_alpha_mrad"]))
    """
    alpha = float(view["semiangle_effective_mrad"] if alpha_eff_mrad is None else alpha_eff_mrad)
    return LabelKey(str(view["targets_sha256"]), int(view["depth_index"]), int(view["depth_A"]), alpha,
                    float(view["energy_kev"]))


@dataclass(frozen=True)
class TargetStack:
    """A view file's complete target stack, read once and proven to be the manifest's ``targets_sha256``.

    .. code-block:: python

        stack = read_target_stack(view)
        plane = stack.plane(view)
    """

    path: str
    targets_sha256: str
    pots: np.ndarray
    thicknesses: np.ndarray
    qx: np.ndarray
    qy: np.ndarray

    def plane(self, view: Mapping[str, Any]) -> np.ndarray:
        """The native plane of a view of this stack, after checking the file, target and depth agree with the view.

        Raises
        ------
        PairingError
            If the view names another file or target, or its depth index is not its depth in Å here.

        .. code-block:: python

            plane = stack.plane(view)
        """
        if str(view["path"]) != self.path or str(view["targets_sha256"]) != self.targets_sha256:
            raise PairingError(f"{view['view_id']}: view is not of stack {self.path}")
        t = int(view["depth_index"])
        if not 0 <= t < len(self.thicknesses) or int(self.thicknesses[t]) != int(view["depth_A"]):
            raise PairingError(f"{view['view_id']}: depth index {t} is not {view['depth_A']} A in {self.path}")
        return np.ascontiguousarray(self.pots[:, :, t])


def read_target_stack(view: Mapping[str, Any]) -> TargetStack:
    """Read a view's whole target stack from its own file and prove it is the view's target.

    Raises
    ------
    PairingError
        If the stack digest differs from ``targets_sha256`` (wrong file or target pointer).

    .. code-block:: python

        stack = read_target_stack(view)
    """
    with h5py.File(view["path"], "r") as f:
        pots = f[view["target_key"]][()]
        thicknesses = f["thicknesses"][()]
        qx, qy = f["qx"][()].ravel(), f["qy"][()].ravel()
    if array_digest(pots) != view["targets_sha256"]:
        raise PairingError(f"{view['view_id']}: {view['path']}:{view['target_key']} is not target "
                           f"{str(view['targets_sha256'])[:16]}")
    for array in (pots, thicknesses, qx, qy):
        array.setflags(write=False)
    return TargetStack(str(view["path"]), str(view["targets_sha256"]), pots, thicknesses, qx, qy)


def read_target_plane(view: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Read a view's target plane from its own file after proving the file holds the view's target stack and depth.

    Raises
    ------
    PairingError
        If the stack digest differs from ``targets_sha256`` (wrong file or target pointer) or the file's thickness at
        ``depth_index`` differs from ``depth_A``.

    .. code-block:: python

        plane, qx, qy = read_target_plane(view)
    """
    stack = read_target_stack(view)
    return stack.plane(view), stack.qx, stack.qy


def verify_pairing(view: Mapping[str, Any], labels: Labels) -> None:
    """Refuse labels whose target, depth or effective geometry differ from the view's.

    Raises
    ------
    PairingError
        Listing every differing key field.

    .. code-block:: python

        verify_pairing(view, labels)
    """
    expected, observed = asdict(view_key(view)), asdict(labels.key)
    differing = {k: (expected[k], observed[k]) for k in expected if expected[k] != observed[k]}
    if differing:
        raise PairingError(f"{view['view_id']}: labels belong to another view: {differing}")


def check_view_optics(view: Mapping[str, Any], conditions_dir: Path | str) -> None:
    """Refuse a view whose recorded effective semiangle or aberrations differ from its condition file.

    The condition file is the independent source of the effective geometry, so a manifest row that carries the nominal
    semiangle for an ``alpha105_E`` view is caught here.

    Raises
    ------
    PairingError
        On a semiangle or aberration mismatch.

    .. code-block:: python

        check_view_optics(view, cfg["generation"]["conditions_dir"])
    """
    spec = load_condition(Path(conditions_dir) / f"{view['role']}.json")
    alpha, aberrations = resolve_optics(spec, str(view["uuid"]), int(view["nominal_alpha_mrad"]))
    recorded = json.loads(view["aberrations_json"])
    if float(view["semiangle_effective_mrad"]) != alpha or recorded != aberrations:
        raise PairingError(f"{view['view_id']}: optics ({view['semiangle_effective_mrad']} mrad, {recorded}) differ "
                           f"from {view['role']} ({alpha} mrad, {aberrations})")


def compute_labels(plane: np.ndarray, qx: np.ndarray, qy: np.ndarray, key: LabelKey) -> Labels:
    """Run A7 on one plane at the key's effective geometry.

    .. code-block:: python

        labels = compute_labels(plane, qx, qy, view_key(view))
    """
    result = a7.detect_a7(plane, qx=qx, qy=qy, alpha_mrad=key.alpha_eff_mrad, energy_kV=key.energy_kev)
    peaks = result.peaks.copy()
    peaks.insert(0, "rank", result.detector_ranks.astype(np.float64))
    return Labels(key, hashlib.sha256(plane.tobytes()).hexdigest(), a7.direct_beam_radius_px(key.alpha_eff_mrad),
                  peaks[LABEL_COLUMNS].reset_index(drop=True), result.ignore_mask)


class LabelCache:
    """Frame-atomic SQLite store of :class:`Labels`, one file per A7 identity.

    .. code-block:: python

        with LabelCache.open(cache_path(cache_dir)) as cache:
            labels, created = cache.labels_for_view(view)
    """

    def __init__(self, db: sqlite3.Connection, path: Path, identity: Mapping[str, Any]) -> None:
        self.db, self.path, self.identity = db, path, dict(identity)

    @classmethod
    @contextmanager
    def open(cls, path: Path | str, identity: Mapping[str, Any] | None = None,
             read_only: bool = False) -> Iterator["LabelCache"]:
        """Create or reopen the cache at ``path``; refuse a file written under another identity.

        With ``read_only`` the existing file is opened without any write (SQLite ``mode=ro``), for consumers of
        verified labels such as the Stage 6 detector check.

        .. code-block:: python

            with LabelCache.open(cache_path(cache_dir)) as cache:
                ...
        """
        identity = dict(identity or method_identity())
        path = Path(path)
        if read_only:
            text = json.dumps(identity, sort_keys=True, separators=(",", ":"))
            with closing(sqlite3.connect(f"file:{path.resolve()}?mode=ro", uri=True, timeout=60)) as db:
                if db.execute("SELECT identity FROM metadata WHERE id=1").fetchone() != (text,):
                    raise ValueError(f"A7 cache identity mismatch at {path}")
                yield cls(db, path, identity)
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(path, timeout=60)) as db:
            db.execute("PRAGMA foreign_keys=ON")
            with db:
                db.execute("BEGIN IMMEDIATE")
                db.execute("CREATE TABLE IF NOT EXISTS metadata (id INTEGER PRIMARY KEY CHECK(id=1), "
                           "identity TEXT NOT NULL)")
                text = json.dumps(identity, sort_keys=True, separators=(",", ":"))
                db.execute("INSERT OR IGNORE INTO metadata VALUES (1, ?)", (text,))
                if db.execute("SELECT identity FROM metadata WHERE id=1").fetchone() != (text,):
                    raise ValueError(f"A7 cache identity mismatch at {path}")
                db.execute("""CREATE TABLE IF NOT EXISTS frames (
                    id INTEGER PRIMARY KEY, targets_sha256 TEXT NOT NULL, depth_index INTEGER NOT NULL,
                    depth_A INTEGER NOT NULL, alpha_eff_mrad REAL NOT NULL, energy_kev REAL NOT NULL,
                    plane_sha256 TEXT NOT NULL, beam_radius_px REAL NOT NULL, n_accepted INTEGER NOT NULL,
                    ignore_mask BLOB NOT NULL,
                    UNIQUE(targets_sha256, depth_index, alpha_eff_mrad, energy_kev))""")
                db.execute("""CREATE TABLE IF NOT EXISTS peaks (
                    frame_key INTEGER NOT NULL REFERENCES frames(id), ordinal INTEGER NOT NULL,
                    rank INTEGER NOT NULL, row REAL NOT NULL, col REAL NOT NULL, z REAL NOT NULL, I_G REAL NOT NULL,
                    PRIMARY KEY(frame_key, ordinal)) WITHOUT ROWID""")
            yield cls(db, path, identity)

    def get(self, key: LabelKey) -> Labels | None:
        """The stored record of ``key``, or None.

        Raises
        ------
        ValueError
            If the stored depth or peak count is inconsistent.

        .. code-block:: python

            stored = cache.get(view_key(view))
        """
        found = self.db.execute(
            "SELECT id, depth_A, plane_sha256, beam_radius_px, n_accepted, ignore_mask FROM frames "
            "WHERE targets_sha256=? AND depth_index=? AND alpha_eff_mrad=? AND energy_kev=?",
            (key.targets_sha256, key.depth_index, key.alpha_eff_mrad, key.energy_kev)).fetchone()
        if found is None:
            return None
        frame, depth, plane_sha256, radius, count, packed = found
        if depth != key.depth_A:
            raise ValueError(f"A7 cache: {key} is stored at {depth} A")
        records = self.db.execute("SELECT rank, row, col, z, I_G FROM peaks WHERE frame_key=? ORDER BY ordinal",
                                  (frame,)).fetchall()
        if len(records) != count:
            raise ValueError(f"A7 cache: incomplete peaks for {key}")
        peaks = pd.DataFrame(records, columns=LABEL_COLUMNS, dtype=np.float64)
        bits = np.frombuffer(zlib.decompress(packed), dtype=np.uint8)
        mask = np.unpackbits(bits, bitorder="little").reshape(a7.SHAPE).astype(bool)
        return Labels(key, plane_sha256, radius, peaks, mask)

    def put(self, labels: Labels) -> bool:
        """Commit one record with its peaks in one transaction; False if the key is already stored.

        .. code-block:: python

            created = cache.put(compute_labels(plane, qx, qy, key))
        """
        k = labels.key
        packed = zlib.compress(np.packbits(labels.ignore_mask, bitorder="little").tobytes())
        with self.db:
            inserted = self.db.execute(
                "INSERT INTO frames (targets_sha256, depth_index, depth_A, alpha_eff_mrad, energy_kev, plane_sha256, "
                "beam_radius_px, n_accepted, ignore_mask) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(targets_sha256, depth_index, alpha_eff_mrad, energy_kev) DO NOTHING",
                (k.targets_sha256, k.depth_index, k.depth_A, k.alpha_eff_mrad, k.energy_kev, labels.plane_sha256,
                 labels.beam_radius_px, len(labels.peaks), packed))
            if inserted.rowcount == 0:
                return False
            frame = inserted.lastrowid
            self.db.executemany("INSERT INTO peaks VALUES (?, ?, ?, ?, ?, ?, ?)",
                                ((frame, i, int(r[0]), *r[1:])
                                 for i, r in enumerate(labels.peaks[LABEL_COLUMNS].itertuples(index=False, name=None))))
        return True

    def labels_for_view(self, view: Mapping[str, Any], alpha_eff_mrad: float | None = None,
                        stack: TargetStack | None = None) -> tuple[Labels, bool]:
        """Labels of a view (or of its target at another effective α), read from the cache or derived and stored.

        The view's target is read from its own file (or taken from ``stack``, already read and digest-verified from
        that file), so a stored record is reused only when the file holds the view's target stack and the plane's
        digest equals the stored one.

        Returns
        -------
        tuple[Labels, bool]
            The record and whether it was created by this call.

        Raises
        ------
        PairingError
            From :func:`read_target_stack` or :meth:`TargetStack.plane`, or if the plane differs from the stored one.

        .. code-block:: python

            labels, created = cache.labels_for_view(view)
            common, _ = cache.labels_for_view(view, alpha_eff_mrad=2.0, stack=stack)
        """
        key = view_key(view, alpha_eff_mrad)
        stack = stack or read_target_stack(view)
        plane = stack.plane(view)
        stored = self.get(key)
        if stored is not None:
            a7.validate_plane(plane, stack.qx, stack.qy, key.energy_kev)
            if stored.plane_sha256 != hashlib.sha256(plane.tobytes()).hexdigest():
                raise PairingError(f"{view['view_id']}: plane differs from the cached record of {key}")
            return stored, False
        labels = compute_labels(plane, stack.qx, stack.qy, key)
        created = self.put(labels)
        # A concurrent writer may have stored the same key first; its record must be identical.
        return (labels, True) if created else (self._same_as_stored(labels), False)

    def _same_as_stored(self, labels: Labels) -> Labels:
        stored = self.get(labels.key)
        if stored is None or stored.digest() != labels.digest():
            raise ValueError(f"A7 cache: concurrent record of {labels.key} differs")
        return stored

    def summary(self) -> dict[str, Any]:
        """Path, identity key and stored frame/peak counts.

        .. code-block:: python

            cache.summary()["frames"]
        """
        frames, peaks = self.db.execute("SELECT count(*), coalesce(sum(n_accepted), 0) FROM frames").fetchone()
        return {"path": str(self.path), "identity_key": identity_key(self.identity), "frames": int(frames),
                "accepted_centers": int(peaks), "bytes": self.path.stat().st_size}
