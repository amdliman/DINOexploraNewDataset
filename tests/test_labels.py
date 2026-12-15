"""A7 label cache, view/label pairing, center matching and counting, on small synthetic training files (CPU)."""

import json
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import h5py
import numpy as np
import pytest

from dinoexplora_pilot import a7, labels
from dinoexplora_pilot.config import load_config
from dinoexplora_pilot.counting import count_frame, dose_quantile
from dinoexplora_pilot.labels import (
    LabelCache,
    PairingError,
    cache_path,
    check_view_optics,
    method_identity,
    read_target_plane,
    read_target_stack,
    verify_pairing,
    view_key,
)
from dinoexplora_pilot.physics import array_digest
from dinoexplora_pilot.stage03 import compare_labels, match_centers

UUID = "f248f1b7-8c86-494a-95d6-7f4b0379156a"


def write_stack(path: Path, peaks: list[tuple[int, int, int, float]]) -> str:
    """A training-like file with a two-depth dataPots stack; peaks are (depth index, row, col, value)."""
    pots = np.zeros((*a7.SHAPE, 2), dtype=np.float32)
    for t, r, c, value in peaks:
        pots[r, c, t] = value
    with h5py.File(path, "w") as f:
        f["dataPots"] = pots
        f["dataMeas"] = pots + 1
        f["dataProbe"] = np.ones(a7.SHAPE, dtype=np.float32)
        f["qx"], f["qy"] = a7.EXPECTED_Q[:, None, None], a7.EXPECTED_Q[None, :, None]
        f["thicknesses"] = np.array([20, 40])
    return array_digest(pots)


def make_view(path: Path, digest: str, depth_index: int = 0, **changes: Any) -> dict[str, Any]:
    """A manifest-like view row of one stack."""
    view = {"view_id": f"{path.stem}/d{20 * (depth_index + 1):03d}", "path": str(path), "target_key": "dataPots",
            "meas_key": "dataMeas", "probe_key": "dataProbe", "targets_sha256": digest, "depth_index": depth_index,
            "depth_A": 20 * (depth_index + 1), "semiangle_effective_mrad": 2.0, "nominal_alpha_mrad": 2,
            "energy_kev": 300.0, "role": "baseline", "uuid": UUID, "aberrations_json": "{}"}
    return view | changes


@pytest.fixture
def two_fields(tmp_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """Two stacks: field A has a center in the 2 -> 2.1 mrad beam annulus, field B a shifted lattice."""
    a = tmp_path / "field_a.h5"
    b = tmp_path / "field_b.h5"
    # (130, 134) is 6.32 px from (128, 128): outside r_DB(2.0) = 6.08, inside r_DB(2.1) = 6.33.
    da = write_stack(a, [(0, 128, 128, 9), (0, 130, 134, 5), (0, 40, 60, 3), (1, 90, 90, 4)])
    db = write_stack(b, [(0, 128, 128, 9), (0, 41, 60, 3), (1, 90, 91, 4)])
    return make_view(a, da), make_view(b, db)


def test_cache_round_trip_reuse_and_alpha_keys(tmp_path: Path, two_fields: tuple, monkeypatch: pytest.MonkeyPatch
                                               ) -> None:
    view, _ = two_fields
    path = cache_path(tmp_path / "a7")
    with LabelCache.open(path) as cache:
        nominal, created = cache.labels_for_view(view)
        assert created and len(nominal.peaks) == 2 and np.isposinf(nominal.peaks["z"]).all()
        wide, created = cache.labels_for_view(view, alpha_eff_mrad=2.1)
        assert created and len(wide.peaks) == 1 and wide.ignore_mask[130, 134] and not nominal.ignore_mask[130, 134]
        with monkeypatch.context() as patch:
            patch.setattr(labels, "compute_labels", Mock(side_effect=AssertionError("refit of a stored record")))
            again, created = cache.labels_for_view(view)
        assert not created and again.digest() == nominal.digest()
        assert cache.summary()["frames"] == 2
    with LabelCache.open(path) as cache:
        stored = cache.get(view_key(view))
        assert stored is not None and stored.digest() == nominal.digest()
        assert list(stored.peaks.columns) == labels.LABEL_COLUMNS
    with pytest.raises(ValueError, match="identity mismatch"), LabelCache.open(path, method_identity() | {"format": 0}):
        pass


def test_empty_label_list_is_a_stored_record(tmp_path: Path) -> None:
    path = tmp_path / "empty.h5"
    view = make_view(path, write_stack(path, [(0, 128, 128, 1)]))
    with LabelCache.open(tmp_path / "c.sqlite3") as cache:
        first, _ = cache.labels_for_view(view)
        stored = cache.get(view_key(view))
    assert first.peaks.empty and stored is not None and stored.peaks.empty and stored.ignore_mask[128, 128]


def test_target_pointer_and_depth_swaps_are_refused(two_fields: tuple) -> None:
    a, b = two_fields
    read_target_plane(a)
    with pytest.raises(PairingError, match="is not target"):
        read_target_stack(a | {"path": b["path"]})
    with pytest.raises(PairingError, match="depth index"):
        read_target_plane(a | {"depth_index": 1})
    stack = read_target_stack(a)
    with pytest.raises(PairingError, match="not of stack"):
        stack.plane(b)


def test_verify_pairing_names_every_differing_key_field(tmp_path: Path, two_fields: tuple) -> None:
    a, b = two_fields
    with LabelCache.open(tmp_path / "c.sqlite3") as cache:
        own, _ = cache.labels_for_view(a)
        other_field, _ = cache.labels_for_view(b)
        deeper, _ = cache.labels_for_view(make_view(Path(a["path"]), a["targets_sha256"], depth_index=1))
        wide, _ = cache.labels_for_view(a, alpha_eff_mrad=2.1)
    verify_pairing(a, own)
    for wrong, field in ((other_field, "targets_sha256"), (deeper, "depth_index"), (wide, "alpha_eff_mrad")):
        with pytest.raises(PairingError, match=field):
            verify_pairing(a, wrong)


def test_stored_record_is_not_reused_for_a_changed_plane(tmp_path: Path, two_fields: tuple) -> None:
    a, _ = two_fields
    with LabelCache.open(tmp_path / "c.sqlite3") as cache:
        cache.labels_for_view(a)
        with h5py.File(a["path"], "r+") as f:
            f["dataPots"][5, 5, 0] = 1
        with pytest.raises(PairingError, match="is not target"):
            cache.labels_for_view(a)


def test_condition_file_catches_a_nominal_alpha_on_an_alpha105_view() -> None:
    conditions = load_config()["generation"]["conditions_dir"]
    view = {"view_id": "v", "role": "alpha105_E", "uuid": UUID, "nominal_alpha_mrad": 2,
            "semiangle_effective_mrad": 2.1, "aberrations_json": "{}"}
    check_view_optics(view, conditions)
    with pytest.raises(PairingError, match="optics"):
        check_view_optics(view | {"semiangle_effective_mrad": 2.0}, conditions)
    with pytest.raises(PairingError, match="optics"):
        check_view_optics(view | {"role": "baseline"}, conditions)
    with pytest.raises(PairingError, match="optics"):
        check_view_optics(view | {"role": "defocus_p_B", "semiangle_effective_mrad": 2.0}, conditions)
    defocus = json.dumps({"C10": -2000.0})
    check_view_optics(view | {"role": "defocus_p_B", "semiangle_effective_mrad": 2.0, "aberrations_json": defocus},
                      conditions)


def test_matching_maximizes_count_before_distance() -> None:
    # Greedy nearest would pair a-x (1.2) and leave b unmatched; the optimum pairs a-y (1.5) and b-x (1.3).
    ref = np.array([[0.0, 0.0], [0.0, 2.5]])
    test = np.array([[0.0, 1.2], [0.0, -1.5]])
    ri, ti, d = match_centers(ref, test, 2.0)
    np.testing.assert_array_equal(ri, [0, 1])
    np.testing.assert_array_equal(ti, [1, 0])
    np.testing.assert_allclose(d, [1.5, 1.3])
    # The radius is inclusive, and empty inputs give no matches.
    assert len(match_centers(np.array([[0.0, 0.0]]), np.array([[0.0, 2.0]]), 2.0)[0]) == 1
    assert len(match_centers(np.empty((0, 2)), test, 2.0)[0]) == 0
    # Stage 6 primary fixture: refs (10,10),(10,20); preds (10,11),(11,10),(40,40) -> 1 match.
    ri, ti, _ = match_centers(np.array([[10.0, 10.0], [10.0, 20.0]]),
                              np.array([[10.0, 11.0], [11.0, 10.0], [40.0, 40.0]]), 2.0)
    assert list(ri) == [0] and ti[0] in (0, 1)


def test_compare_labels_counts_gains_losses_and_weak_recall(tmp_path: Path, two_fields: tuple) -> None:
    a, b = two_fields
    with LabelCache.open(tmp_path / "c.sqlite3") as cache:
        la, _ = cache.labels_for_view(a)
        lb, _ = cache.labels_for_view(b)
    drift = compare_labels(la, lb, 2.0)
    # Field A: (130,134) strong, (40,60) weak. Field B: (41,60) only.
    assert (drift["n_ref"], drift["n_test"], drift["matched"], drift["lost"], drift["gained"]) == (2, 1, 1, 1, 0)
    assert drift["recall"] == 0.5 and drift["precision"] == 1.0 and drift["disp_max_px"] == 1.0
    assert drift["recall_weak"] == 1.0 and drift["recall_strong"] == 0.0


def test_counting_is_unbiased_float32_and_refuses_bad_inputs() -> None:
    assert [round(dose_quantile(3e6, 3e7, q)) for q in (0.1, 0.5, 0.9)] == [3776776, 9486833, 23829847]
    clean = np.full((256, 256), 1e-3, dtype=np.float32)
    clean[128, 128] = 1.0
    noisy = count_frame(clean, 50.0, 9.4868e6, np.random.default_rng(0))
    scale = 9.4868e6 / 50.0
    assert noisy.dtype == np.float32 and np.isfinite(noisy).all() and (noisy >= 0).all()
    # The mean of I' over the flat region equals I within 5 standard errors.
    flat = noisy.astype(np.float64)[clean != 1.0]
    assert abs(flat.mean() - 1e-3) < 5 * np.sqrt(1e-3 / scale / flat.size)
    # Integer counts stay recoverable from the float32 intensities (C up to ~2e5 at the bright pixel).
    counts = np.rint(noisy.astype(np.float64) * scale)
    np.testing.assert_allclose(counts, noisy.astype(np.float64) * scale, atol=0.05)
    assert not np.array_equal(noisy, count_frame(clean, 50.0, 9.4868e6, np.random.default_rng(1)))
    for dose, probe in ((0.0, 50.0), (1e6, 0.0), (np.inf, 50.0)):
        with pytest.raises(ValueError):
            count_frame(clean, probe, dose, np.random.default_rng(0))
    with pytest.raises(ValueError):
        count_frame(-clean, 50.0, 1e6, np.random.default_rng(0))
