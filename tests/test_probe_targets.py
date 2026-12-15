"""Probe targets and the train-only positive weight (ported tests of 17_DINOexplora tests/test_probe.py), on CPU."""

from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import pytest

from dinoexplora_pilot import a7
from dinoexplora_pilot.labels import LabelCache
from dinoexplora_pilot.physics import array_digest
from dinoexplora_pilot.probe_targets import (
    TargetConfig,
    build_target,
    eligibility_mask,
    fingerprint,
    geometric_mask,
    measure_training_mass,
)


def test_mask_uses_a7_geometry_and_rejected_sites_separately() -> None:
    ignored = np.zeros(a7.SHAPE, bool)
    ignored[40, 52] = True
    eligible = eligibility_mask(2.0, ignored)
    assert not eligible[40, 52] and geometric_mask(2.0)[40, 52]
    assert not eligible[:2].any() and not eligible[:, 254:].any()
    assert eligible[2, 253] and eligible[253, 2]
    assert not eligible[134, 128] and eligible[135, 128]
    assert eligibility_mask(1, ignored)[134, 128]
    with pytest.raises(ValueError, match="Boolean"):
        eligibility_mask(2.0, ignored.astype(np.uint8))


def test_target_support_inclusive_edge_and_configurable_width() -> None:
    m = np.ones((9, 13), bool)
    y = build_target([(0, 3)], m, TargetConfig(sigma_px=2, support_sigma=1.5))
    assert y[0, 3] == 1.0 and y[3, 3] == pytest.approx(np.exp(-9 / 8))
    assert y[3, 4] == y[-1, 3] == 0
    np.testing.assert_array_equal(build_target([(0, 3), (0, 3)], m, TargetConfig(2, 1.5)), y)
    assert not build_target([(0, 3)], ~m).any()
    assert not build_target(np.empty((0, 2)), m).any()


@pytest.mark.parametrize("sigma,truncate", [(0, 3), (1, -1), (np.nan, 1), (1, np.inf)])
def test_invalid_gaussian(sigma: float, truncate: float) -> None:
    with pytest.raises(ValueError):
        TargetConfig(sigma, truncate)


def _training_view(tmp_path: Path, name: str, peaks: list[tuple[int, int, float]]) -> dict[str, Any]:
    """A one-depth training file and its manifest-like view; peaks are (row, col, value) on a zero background."""
    pots = np.zeros((*a7.SHAPE, 1), dtype=np.float32)
    for r, c, value in peaks:
        pots[r, c, 0] = value
    path = tmp_path / f"{name}.h5"
    with h5py.File(path, "w") as f:
        f["dataPots"] = pots
        f["qx"], f["qy"] = a7.EXPECTED_Q[:, None, None], a7.EXPECTED_Q[None, :, None]
        f["thicknesses"] = np.array([20])
    return {"frame_id": f"{name}/a2/d020", "split": "train", "view_id": name, "path": str(path),
            "target_key": "dataPots", "targets_sha256": array_digest(pots), "depth_index": 0, "depth_A": 20,
            "semiangle_effective_mrad": 2.0, "energy_kev": 300.0}


def test_weight_uses_exactly_the_cached_training_frames(tmp_path: Path) -> None:
    # Frame a: one accepted center at (50, 27) and a rejected beam maximum. Frame b: only the beam maximum.
    a = _training_view(tmp_path, "a", [(50, 27, 5.0), (128, 128, 9.0)])
    b = _training_view(tmp_path, "b", [(128, 128, 9.0)])
    views = pd.DataFrame([a, b])
    with LabelCache.open(tmp_path / "c.sqlite3") as cache:
        with pytest.raises(KeyError, match="no A7 record"):
            measure_training_mass(views, cache)
        for view in (a, b):
            cache.labels_for_view(view)
        record = measure_training_mass(views, cache)
        with pytest.raises(ValueError, match="Zero total positive mass"):
            measure_training_mass(views.iloc[[1]], cache)
        with pytest.raises(ValueError, match="training split"):
            measure_training_mass(views.assign(split=["train", "validation"]), cache)
        with pytest.raises(ValueError, match="distinct"):
            measure_training_mass(views.iloc[[0, 0]], cache)
        wider = measure_training_mass(views, cache, TargetConfig(2, 3))
    rr, cc = np.indices(a7.SHAPE)
    d2 = (rr - 50) ** 2 + (cc - 27) ** 2
    positive = np.where(d2 <= 9, np.exp(-d2 / 2), 0).astype("f4").sum(dtype="f8")
    eligible = 2 * int(geometric_mask(2.0).sum())
    assert (record["frames"], record["empty_frames"], record["accepted_training_peaks"]) == (2, 1, 1)
    assert record["positive_mass"] == pytest.approx(positive, rel=1e-6) and record["eligible_pixels"] == eligible
    assert record["pos_weight"] == (eligible - record["positive_mass"]) / record["positive_mass"]
    assert record["training_ids_sha256"] == fingerprint(sorted([a["frame_id"], b["frame_id"]]))
    assert wider["positive_mass"] > record["positive_mass"] and wider["target"] == {"sigma_px": 2, "support_sigma": 3}
