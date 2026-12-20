"""Synthetic fixture for ``--check``: a tiny population with the real interfaces (no real data, never production).

21 training and 7 development families (7 crystal systems x 3), angles 1/2/4 mrad, one depth per frame. Each frame
is a synthetic lattice of Bragg disks (radius from A7's beam calibration at the effective angle) on one fixed
"field"; the optical roles change only the optics: defocus = isotropic blur, astigmatism = anisotropic blur,
alpha105 = 1.05 x disk radius and effective angle. References are the lattice sites inside A7's geometric mask at
the view's effective angle, with positive strengths; the physics source returns the plane, a point potential and a
disk probe.

.. code-block:: python

    pop = synthetic_population(cfg)
    pop.views.groupby("role").size()
"""

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dinoexplora_pilot.v4.population import OPTICS, ROLES, Population, Reference

SYSTEMS = ("cubic", "hexagonal", "monoclinic", "orthorhombic", "tetragonal", "triclinic", "trigonal")


def _rng(*key: Any) -> np.random.Generator:
    text = ":".join(["v4-fixture", *map(str, key)])
    return np.random.default_rng(int.from_bytes(hashlib.sha256(text.encode()).digest()[:16], "little"))


def _sha(*key: Any) -> str:
    return hashlib.sha256(":".join(map(str, key)).encode()).hexdigest()


class SyntheticSource:
    """Plane and physics reader of the fixture (deterministic, computed on demand, small LRU).

    .. code-block:: python

        clean, probe_sum = SyntheticSource().plane(view)
    """

    def __init__(self) -> None:
        self._cache: dict[str, dict[str, np.ndarray]] = {}

    def _render(self, view: Mapping[str, Any]) -> dict[str, np.ndarray]:
        from dinoexplora_pilot.a7 import direct_beam_radius_px

        key = str(view["view_id"])
        if key in self._cache:
            return self._cache[key]
        spots = np.asarray(json.loads(view["spots_json"]), np.float64).reshape(-1, 3)
        alpha = float(view["semiangle_effective_mrad"])
        radius = direct_beam_radius_px(alpha) - 1.0
        yy, xx = np.mgrid[:256, :256].astype(np.float64)
        plane = np.zeros((256, 256))
        pots = np.zeros((256, 256))
        for r, c, i in [(128.0, 128.0, 30.0), *spots.tolist()]:
            d = np.hypot(yy - r, xx - c)
            plane += i * np.clip(radius + 0.5 - d, 0, 1)
            rr, cc = int(np.clip(np.rint(r), 0, 255)), int(np.clip(np.rint(c), 0, 255))
            pots[rr, cc] += np.sqrt(i)
        role = str(view["role"])
        if role in ("defocus_p_B", "defocus_m_C", "astig_D"):
            from scipy.ndimage import gaussian_filter

            sigma = {"defocus_p_B": (0.8, 0.8), "defocus_m_C": (1.1, 1.1), "astig_D": (1.4, 0.4)}[role]
            plane = gaussian_filter(plane, sigma)
        plane = plane / plane.sum() * 0.6 + 1e-7
        probe = np.clip(radius + 0.5 - np.hypot(yy - 128, xx - 128), 0, 1)
        out = {"plane": plane.astype(np.float32), "pots": pots, "probe": probe}
        if len(self._cache) > 64:
            self._cache.pop(next(iter(self._cache)))
        self._cache[key] = out
        return out

    def plane(self, view: Mapping[str, Any]) -> tuple[np.ndarray, float]:
        """The clean plane and probe sum (1.0) of a view.

        .. code-block:: python

            clean, probe_sum = source.plane(view)
        """
        return self._render(view)["plane"], 1.0

    def physics(self, view: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``dataMeas``, ``dataPots`` and ``dataProbe`` stand-ins.

        .. code-block:: python

            meas, pots, probe = source.physics(view)
        """
        r = self._render(view)
        return r["plane"].astype(np.float64), r["pots"], r["probe"]


def _spots(family: str, alpha_eff: float) -> np.ndarray:
    from dinoexplora_pilot.probe_targets import geometric_mask

    g = _rng("lattice", family)
    a = g.uniform(14, 22) * np.array([np.cos(t := g.uniform(0, np.pi)), np.sin(t)])
    b = g.uniform(14, 22) * np.array([np.cos(t + g.uniform(1.0, 2.0)), np.sin(t + g.uniform(1.0, 2.0))])
    pts = []
    for i in range(-8, 9):
        for j in range(-8, 9):
            if i == 0 and j == 0:
                continue
            r, c = 128 + i * a[0] + j * b[0] + g.uniform(-0.3, 0.3), 128 + i * a[1] + j * b[1] + g.uniform(-0.3, 0.3)
            if 3 <= r <= 252 and 3 <= c <= 252:
                pts.append((r, c, float(g.lognormal(0.0, 0.8))))
    pts = np.array(pts)
    mask = geometric_mask(alpha_eff)
    keep = mask[np.rint(pts[:, 0]).astype(int), np.rint(pts[:, 1]).astype(int)]
    return pts[keep]


def _conditions(conditions_dir: str) -> dict[str, dict[str, Any]]:
    return {r: json.loads((Path(conditions_dir) / f"{r}.json").read_text()) for r in OPTICS}


def _views_of(frame: Mapping[str, Any], roles: tuple[str, ...], conditions: Mapping[str, Any]) -> list[dict[str, Any]]:
    out = []
    for role in roles:
        alpha = float(frame["alpha_eff_mrad"]) * (1.05 if role == "alpha105_E" else 1.0)
        ab = dict(conditions[role].get("aberrations", {}).get(str(int(frame["nominal_alpha_mrad"])), {})) \
            if role != "baseline" else {}
        if role == "astig_D":
            ab["phi12"] = 0.0
        spots = _spots(frame["family_id"], alpha)
        out.append({"logical_id": frame["frame_id"], "family_id": frame["family_id"], "uuid": frame["uuid"],
                    "role": role, "view_id": f"{frame['frame_id']}/{role}", "candidate_id": 0,
                    "field_sha256": _sha("field", frame["frame_id"]), "targets_sha256": _sha("pots", frame["uuid"]),
                    "nominal_alpha_mrad": int(frame["nominal_alpha_mrad"]), "semiangle_effective_mrad": alpha,
                    "aberrations_json": json.dumps(ab), "depth_A": int(frame["depth_A"]),
                    "depth_index": int(frame["depth_index"]), "path": "synthetic", "meas_key": "", "probe_key": "",
                    "target_key": "", "file_sha256": _sha("file", frame["frame_id"], role), "probe_sum": 1.0,
                    "energy_kev": 300.0, "pool_id": "fixture", "q_step_inv_A": 0.02, "q0_row": 128.0,
                    "q0_col": 128.0, "orientation": "001", "probe_position_A": "0,0", "split": frame["split"],
                    "mat_id": "", "pretty_formula": "", "space_group_system": frame["system"], "xyz_sha256": "",
                    "sigma_A": 0.0, "spots_json": json.dumps(spots.round(6).tolist())})
    return out


def synthetic_population(cfg: Mapping[str, Any]) -> Population:
    """The ``--check`` population (module docstring).

    .. code-block:: python

        pop = synthetic_population(cfg)
    """
    from dinoexplora_pilot.probe_targets import geometric_mask
    from dinoexplora_pilot.v3.encoder_a import panels as v3_panels

    conditions = _conditions(str(Path(cfg["paths"]["project"]) / "configs" / "conditions"))
    frames = []
    for split, n_fam, depth_of in (("train", 21, lambda k: (100, 260, 420)[k % 3]), ("validation", 7, lambda k: 260)):
        for k in range(n_fam):
            fam = f"{'T' if split == 'train' else 'D'}{k:02d}"
            for alpha in (1, 2, 4):
                frames.append({"frame_id": f"{fam}/a{alpha}/d{depth_of(k):03d}", "split": split, "family_id": fam,
                               "uuid": f"uuid-{fam}", "system": SYSTEMS[k % 7], "nominal_alpha_mrad": alpha,
                               "alpha_eff_mrad": alpha * 1.0, "depth_A": depth_of(k),
                               "depth_index": depth_of(k) // 20 - 1})
    table = pd.DataFrame(frames)
    train = table[table.split == "train"].sort_values("frame_id").reset_index(drop=True)
    dev = table[table.split == "validation"].sort_values("frame_id").reset_index(drop=True)
    for t in (train, dev):
        t["logical_id"] = t.frame_id
        t["semiangle_effective_mrad"] = t.alpha_eff_mrad
    views = pd.DataFrame([v for f in train.to_dict("records") for v in _views_of(f, ROLES, conditions)])
    dev_views = pd.DataFrame([v for f in dev.to_dict("records") for v in _views_of(f, ROLES, conditions)])
    challenge = {"clean": dev_views[dev_views.role == "baseline"].reset_index(drop=True)}
    challenge["nominal_counted"] = challenge["clean"]
    for role in OPTICS:
        challenge[role] = dev_views[dev_views.role == role].reset_index(drop=True)
    labels = {}
    for cond, rows in [("train", views[views.role == "baseline"]), *challenge.items()]:
        for v in rows.to_dict("records"):
            spots = np.asarray(json.loads(v["spots_json"]), np.float64).reshape(-1, 3)
            peaks = pd.DataFrame({"row": spots[:, 0], "col": spots[:, 1], "z": spots[:, 2] * 3.0, "I_G": spots[:, 2]})
            alpha = float(v["semiangle_effective_mrad"])
            ignore = ~geometric_mask(alpha) & False
            labels[(cond, v["logical_id"])] = Reference(peaks, np.asarray(ignore, bool), alpha, _sha(v["view_id"]))
    systems = train.drop_duplicates("family_id").set_index("family_id").system.to_dict()
    panels = {k: v for k, v in v3_panels(systems).items() if k in cfg["head"]["panels"]}
    views = views.sort_values(["logical_id", "role"]).reset_index(drop=True)
    return Population(train, dev, views, challenge, labels, panels, SyntheticSource(),
                      identity={"fixture": "v4-synthetic-1"})
