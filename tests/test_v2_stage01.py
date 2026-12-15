"""V2 Stage 1: the template, fixtures, oracle, wrong-frame donors and float64 scoring on synthetic inputs."""

import numpy as np
import pandas as pd
import pytest

from dinoexplora_pilot.detection import DetectionSettings, candidates
from dinoexplora_pilot.probe_targets import geometric_mask
from dinoexplora_pilot.v2 import alignment, controls
from dinoexplora_pilot.v2.common import load_v2_config
from dinoexplora_pilot.v2.evidence import Ledger

SETTINGS = DetectionSettings()


@pytest.fixture(scope="module")
def fx() -> dict:
    return load_v2_config()["controls"]["fixtures"]


def _refs(points: list[tuple[float, float]]) -> pd.DataFrame:
    rc = np.asarray(points, np.float64).reshape(-1, 2)
    return pd.DataFrame({"row": rc[:, 0], "col": rc[:, 1], "z": 10.0, "I_G": 1.0, "intensity_bin": 0})


def test_template_peak_sits_at_disk_center(fx: dict) -> None:
    meas, probe = alignment.synthetic_frame(fx, centers=np.array([[70.0, 90.0]]), amplitudes=[0.5])
    response = controls.hybrid_response(meas, probe)
    beam = np.hypot(*(np.indices(meas.shape) - np.array(alignment.CENTER)[:, None, None])) > 10
    assert np.unravel_index(np.argmax(np.where(beam, response, -np.inf)), meas.shape) == (70, 90)
    assert controls.template_scores(np.array([-1e9, 0.0, 1e9])) == pytest.approx([0.0, 0.5, 1.0], abs=1e-9)


def test_coordinate_fixtures_pass_and_wrong_variants_miss(fx: dict) -> None:
    ledger = Ledger()
    shown = alignment.coordinate_fixtures(ledger, fx, SETTINGS)
    table = ledger.table()
    assert (table["status"] == "PASS").all(), table[table["status"] != "PASS"][["item", "scope", "reproduced"]]
    assert set(shown["found"]) == {"correlation (production)", "convolution (point-reflected probe)",
                                   "probe not moved to FFT index 0"}


def test_synthetic_translations_are_exact(fx: dict) -> None:
    ledger = Ledger()
    table = alignment.translation_fixtures(ledger, fx, SETTINGS, [], {}, {}, {})
    assert len(table) == 2 * len(fx["translations_px"]) and table["passed"].all()
    assert table["padded_shift_equals_moved_disks"].all()


def test_padded_shift_of_staying_content_equals_roll() -> None:
    image = np.arange(64.0).reshape(8, 8)
    for dr, dc in ((3, 0), (0, 5), (2, 2)):
        kept = alignment.staying(image, dr, dc)
        assert np.array_equal(alignment.shift_padded(kept, dr, dc), np.roll(kept, (dr, dc), axis=(0, 1)))
        assert np.all(alignment.shift_padded(image, dr, dc)[:dr, :] == 0)


def test_exact_oracle_matches_perfectly() -> None:
    frames = pd.DataFrame({"frame_id": ["a", "b", "c"]})
    references = {"a": _refs([(40.0, 50.5), (100.25, 30.0), (200.0, 200.0)]), "b": _refs([]),
                  "c": _refs([(60.0, 60.0), (63.0, 60.0)])}
    scores = controls.score_lists(frames, controls.oracle_lists(references), references, SETTINGS)
    summary = controls.summarize(controls.evaluation_tables(frames, scores), k=100, n_bins=1)
    assert [summary[m] for m in ("f1", "ap", "p_at_k", "recall", "precision")] == [1.0] * 5
    assert summary["median_error_px"] == 0.0


def test_ideal_target_decodes_to_its_centers() -> None:
    heat = np.zeros((256, 256))
    heat[40, 50], heat[100, 30] = 0.9, 0.8
    found = candidates(heat, geometric_mask(2.0), SETTINGS)
    assert found[:, :2].tolist() == [[40.0, 50.0], [100.0, 30.0]]


def test_derangement_has_no_fixed_points_and_donors_share_alpha() -> None:
    families = [f"fam-{i}" for i in range(7)]
    donors = controls.derangement(families * 3, "v2-cohort-v1", 0, "stage01-wrong-frame")
    assert sorted(donors) == sorted(donors.values()) == families
    assert all(f != d for f, d in donors.items())
    seen, f = set(), families[0]
    while f not in seen:   # one cycle through every family
        seen.add(f)
        f = donors[f]
    assert seen == set(families)
    frames = pd.DataFrame([{"frame_id": f"{fam}/a{a}/d{d}", "family_id": fam, "nominal_alpha_mrad": a,
                            "alpha_eff_mrad": float(a), "depth_A": d} for fam in families for a in (1, 2, 4)
                           for d in (20, 260)])
    donor_of = controls.donor_frames(frames, donors)
    by_id = frames.set_index("frame_id")
    for frame_id, donor in donor_of.items():
        mine, theirs = by_id.loc[frame_id], by_id.loc[donor]
        assert theirs["family_id"] == donors[mine["family_id"]]
        assert (theirs["nominal_alpha_mrad"], theirs["depth_A"]) == (mine["nominal_alpha_mrad"], mine["depth_A"])


def test_evaluation_tables_keep_float64_scores_and_precision_at_k() -> None:
    frames = pd.DataFrame({"frame_id": ["a"]})
    refs = {"a": _refs([(40.0, 40.0)])}
    # Two scores that a float32 cast merges into a tie; float64 keeps the FP ahead of the TP.
    found = {"a": np.array([[90.0, 90.0, 0.9000000001], [40.0, 40.0, 0.9000000000]])}
    tables = controls.evaluation_tables(frames, controls.score_lists(frames, found, refs, SETTINGS))
    assert tables["candidates"]["score"].to_numpy()[0] > tables["candidates"]["score"].to_numpy()[1]
    summary = controls.summarize(tables, k=1, n_bins=1)
    assert summary["ap"] == pytest.approx(0.5)
    assert summary["p_at_k"] == 0.0 and summary["p_at_k_candidates"] == 1
    counts = controls.frame_rows(tables, 1, control="x")
    assert counts[["control", "ranked_tp", "top1_tp"]].values.tolist() == [["x", 1, 0]]


def test_level_ap_on_tp_levels_only_is_exact() -> None:
    from dinoexplora_pilot.v2.metrics import LevelAP

    rng = np.random.default_rng(1)
    scores, tp, family = rng.random(5000), rng.random(5000) < 0.2, rng.integers(0, 7, 5000)
    refs = np.bincount(family[tp], minlength=7) + 3.0
    weights = rng.integers(0, 3, size=(40, 7)).astype(float)
    full, compact = LevelAP(scores, tp, family, refs), LevelAP(scores, tp, family, refs, tp_levels_only=True)
    assert compact.cum.shape[2] == tp.sum() < full.cum.shape[2]
    assert np.allclose(full.ap(weights), compact.ap(weights), rtol=0, atol=1e-14)
