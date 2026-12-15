"""A7 mathematics, ported from 17_DINOexplora tests/test_a7.py (SHA-256 a4e4e1ee151fef1e…), plus the beam annulus."""

import numpy as np
import pytest

from dinoexplora_pilot import a7
from dinoexplora_pilot.stage03 import synthetic_annulus


def detect(pots: np.ndarray, **overrides: object) -> a7.A7Result:
    """Run A7 with the native calibration unless overridden."""
    args = {"qx": a7.EXPECTED_Q, "qy": a7.EXPECTED_Q, "energy_kV": 300.0, "alpha_mrad": 2.0} | overrides
    return a7.detect_a7(pots, **args)


def test_ring_membership_and_replicated_border() -> None:
    offsets = {(r, c) for r in range(-8, 9) for c in range(-8, 9) if 9 <= r * r + c * c <= 49}
    assert len(a7.RING_DR) == len(offsets) == 124
    assert set(zip(a7.RING_DR, a7.RING_DC, strict=True)) == offsets
    image = np.arange(25 * 18, dtype=np.float32).reshape(25, 18)
    sites = [(0, 0), (2, 4), (12, 8), (24, 17)]
    median, noise = a7.ring_statistics(image, *np.asarray(sites).T)
    for i, (r, c) in enumerate(sites):
        values = np.array([image[min(max(r + dr, 0), 24), min(max(c + dc, 0), 17)] for dr, dc in offsets],
                          dtype=np.float64)
        assert median[i] == np.median(values)
        assert noise[i] == 1.4826 * np.median(np.abs(values - np.median(values)))
    assert median[0] != np.median([image[dr, dc] for dr, dc in offsets if dr >= 0 and dc >= 0])


def test_significance_rounds_ties_to_even_and_interpolates_bilinearly() -> None:
    image = np.zeros((40, 40), dtype=np.float32)
    # (10.5, 17.5) rounds to (10, 18). Half the ring is 0 and half 2: median 1, MAD 1.
    image[10 + a7.RING_DR[:62], 18 + a7.RING_DC[:62]] = 2
    image[10:12, 17:19] = [[1, 12], [3, 4]]
    z, strength = a7.significance(image, np.array([10.5]), np.array([17.5]))
    assert z[0] == 11 / 1.4826
    assert strength[0] == (1 + 12 + 3 + 4) / 4 - 1
    # Float64 interpolation retains the small contribution below a float32 ULP.
    image[10:12, 17:19] = [[1, 1], [1, np.nextafter(np.float32(1), np.float32(2))]]
    _, strength = a7.significance(image, np.array([10.5]), np.array([17.5]))
    assert strength[0] == float(np.spacing(np.float32(1))) / 4


def test_zero_mad_positive_flat_negative_and_nonnegative_strength() -> None:
    image = np.full((40, 70), 5, dtype=np.float32)
    image[15, 15], image[15, 55] = 8, 3
    z, strength = a7.significance(image, np.array([15.0, 15.0, 15.0]), np.array([15.0, 35.0, 55.0]))
    np.testing.assert_array_equal(z, [np.inf, 0, 0])
    np.testing.assert_array_equal(strength, [3, 0, 0])


def test_refined_direct_beam_edge_and_significance_boundaries() -> None:
    assert a7.WAVELENGTH_A == pytest.approx(0.01968748814, abs=5e-12, rel=0)
    assert a7.direct_beam_radius_px(2) == pytest.approx(6.07936814, abs=5e-9, rel=0)
    assert a7.direct_beam_radius_px(2.1) == pytest.approx(6.333337, abs=5e-7, rel=0)
    rows = np.array([134, np.nextafter(134.0, np.inf), 2, np.nextafter(2.0, 0.0), 253, 253.01, 50, 50, 50, 50])
    cols = np.array([128, 128, 20, 20, 20, 20, 2, 1.99, 253, 253])
    z = np.array([8, 7, 7, np.inf, 7, 8, 7, 8, np.nextafter(7.0, 0.0), np.inf])
    np.testing.assert_array_equal(
        a7.accepted_sites(rows, cols, z, 6), [False, True, True, False, True, False, True, False, False, True]
    )


@pytest.mark.parametrize("defect", ["shape", "dtype", "negative", "nan", "infinity", "qx", "qy", "energy", "alpha"])
def test_invalid_plane_and_calibration(defect: str) -> None:
    pots = np.zeros(a7.SHAPE, dtype=np.float32)
    kwargs: dict[str, object] = {}
    if defect == "shape":
        pots = pots[:255]
    elif defect == "dtype":
        pots = pots.astype(np.float64)
    elif defect in ("negative", "nan", "infinity"):
        pots[12, 43] = {"negative": -1, "nan": np.nan, "infinity": np.inf}[defect]
    elif defect in ("qx", "qy"):
        kwargs[defect] = a7.EXPECTED_Q + 0.01
    elif defect == "energy":
        kwargs["energy_kV"] = 200
    else:
        kwargs["alpha_mrad"] = 0
    with pytest.raises(ValueError):
        detect(pots, **kwargs)


def test_detector_sees_original_float32_and_returns_row_then_col(monkeypatch: pytest.MonkeyPatch) -> None:
    pots = np.zeros(a7.SHAPE, dtype=np.float32)
    pots[27, 64], pots[128, 128] = 3, 8
    before = pots.copy()
    real = a7.get_maxima_2D
    calls = []

    def spy(plane: np.ndarray, **kwargs: object) -> np.ndarray:
        assert plane is pots
        np.testing.assert_array_equal(plane, before)
        calls.append(kwargs)
        return real(plane, **kwargs)

    monkeypatch.setattr(a7, "get_maxima_2D", spy)
    result = detect(pots)
    assert calls == [{"sigma": 0.5, "minSpacing": 3, "subpixel": "poly", "minAbsoluteIntensity": 0,
                      "minRelativeIntensity": 0, "relativeToPeak": 0, "edgeBoundary": 2, "maxNumPeaks": 100000}]
    np.testing.assert_array_equal(result.peaks[["row", "col", "z"]].to_numpy(), [[27, 64, np.inf]])
    np.testing.assert_array_equal(result.detector_ranks, [1])
    assert result.ignore_mask.dtype == bool and result.ignore_mask.sum() == 1 and result.ignore_mask[128, 128]
    np.testing.assert_array_equal(pots, before)


def test_candidate_cap_fails_before_scoring(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(a7, "get_maxima_2D", lambda *args, **kwargs: np.empty(100000))
    with pytest.raises(ValueError, match="cap"):
        detect(np.zeros(a7.SHAPE, dtype=np.float32))


def test_empty_detection_and_only_rejected_candidates() -> None:
    pots = np.zeros(a7.SHAPE, dtype=np.float32)
    empty = detect(pots)
    assert empty.peaks.empty and not empty.ignore_mask.any()
    pots[128, 128] = 1
    rejected = detect(pots)
    assert rejected.peaks.empty and rejected.ignore_mask.sum() == 1 and rejected.ignore_mask[128, 128]


def test_detect_is_candidates_plus_decision() -> None:
    rng = np.random.default_rng(3)
    pots = rng.gamma(2.0, 1.0, size=a7.SHAPE).astype(np.float32)
    pots[64:192:16, 64:192:16] += 200
    result = detect(pots, alpha_mrad=2.1)
    table = a7.candidates(pots)
    keep = a7.accepted_sites(table["row"].to_numpy(), table["col"].to_numpy(), table["z"].to_numpy(),
                             a7.direct_beam_radius_px(2.1))
    np.testing.assert_array_equal(result.detector_ranks, np.flatnonzero(keep))
    np.testing.assert_array_equal(result.peaks.to_numpy(), table[keep].to_numpy())
    assert list(result.peaks.columns) == a7.PEAK_COLUMNS and len(result.peaks) > 0


def test_synthetic_center_between_beam_radii_is_accepted_then_ignored() -> None:
    table = synthetic_annulus()
    assert table["passed"].all() and list(table["nominal_alpha_mrad"]) == [1, 2, 4]
