"""Decoding, both matchers, ranked AP and the Parquet exports (Stage 6), on CPU."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dinoexplora_pilot.config import load_config
from dinoexplora_pilot.detection import (
    DetectionSettings,
    candidates,
    export_tables,
    match_centers,
    metrics_from_tables,
    micro,
    ranked_ap,
    ranked_matches,
    read_exports,
    score_frame,
    write_exports,
)
from dinoexplora_pilot.probe_targets import geometric_mask
from dinoexplora_pilot.stage06 import decoder_heatmaps, fixture_checks, settings


def _refs(points: list[tuple[float, float]]) -> pd.DataFrame:
    rc = np.asarray(points, np.float64).reshape(-1, 2)
    return pd.DataFrame({"row": rc[:, 0], "col": rc[:, 1], "z": 0.0, "I_G": 1.0,
                         "intensity_bin": np.zeros(len(rc), np.int8)})


@pytest.mark.parametrize("name", sorted(decoder_heatmaps()))
def test_decoder_fixtures(name: str) -> None:
    heatmap, expected = decoder_heatmaps()[name]
    found = candidates(heatmap, geometric_mask(2.0))
    assert [(int(r), int(c), float(s)) for r, c, s in found] == expected


def test_primary_prefix_of_candidates() -> None:
    heatmap, _ = decoder_heatmaps()["inclusive_threshold"]
    found = candidates(heatmap, geometric_mask(2.0))
    scored = score_frame("f", found, _refs([]), DetectionSettings())
    assert scored.n_primary == 1 and len(scored.candidates) == 2
    with pytest.raises(ValueError, match="descending"):
        score_frame("f", found[::-1], _refs([]), DetectionSettings())


def test_primary_matcher_fixtures() -> None:
    pi, ri, d = match_centers([(10, 11), (11, 10), (40, 40)], [(10, 10), (10, 20)])
    assert len(pi) == 1 and list(ri) == [0] and d[0] == 1.0
    pi, ri, d = match_centers([(60, 61), (60, 59)], [(60, 60), (60, 62.5)])
    assert sorted(zip(pi.tolist(), ri.tolist(), strict=True)) == [(0, 1), (1, 0)] and sorted(d) == [1.0, 1.5]
    pi, _, _ = match_centers([(0, 2)], [(0, 0)])
    assert len(pi) == 1   # the 2 px gate is inclusive
    assert micro(1, 2, 1)["f1"] == 0.4
    assert set(micro(0, 0, 0)["undefined"]) == {"precision", "recall", "f1"}


def test_ranked_matcher_and_ap() -> None:
    ref_index, distance = ranked_matches([(60, 61), (60, 59)], [(60, 60), (60, 62.5)])
    assert ref_index.tolist() == [0, -1] and distance[0] == 1.0 and np.isnan(distance[1])
    assert ranked_matches([(20, 20)], [(20, 21), (20, 19)])[0].tolist() == [0]
    ap, curve, _ = ranked_ap(np.array([0.9, 0.4], np.float32), np.array([False, True]), 1)
    assert ap == 0.5 and curve["recall"].tolist() == [0.0, 1.0]
    ap, curve, _ = ranked_ap(np.array([0.6, 0.6], np.float32), np.array([True, False]), 1)
    assert ap == 0.5 and len(curve) == 1
    assert ranked_ap(np.empty(0, np.float32), np.empty(0, bool), 3)[0] == 0.0
    ap, _, reason = ranked_ap(np.array([0.7], np.float32), np.array([False]), 0)
    assert ap is None and reason


def test_exports_round_trip(tmp_path: Path) -> None:
    s = DetectionSettings()
    heatmap, _ = decoder_heatmaps()["nms_radius"]
    found = candidates(heatmap, geometric_mask(2.0))
    scores = [score_frame("a", found, _refs([(60, 201), (150, 199.5), (10, 10)]), s, 12.0, 100),
              score_frame("b", np.empty((0, 3)), _refs([]), s)]
    frames = pd.DataFrame({"frame_id": ["a", "b"], "split": "train"})
    tables = export_tables(frames, scores)
    sizes = write_exports(tables, tmp_path, row_group_rows=2)
    assert sizes.set_index("table").loc["candidates", "row_groups"] == 2
    back = read_exports(tmp_path)
    assert metrics_from_tables(back) == metrics_from_tables(tables)
    m = metrics_from_tables(back)
    assert (m["tp"], m["fp"], m["fn"], m["candidates"], m["heatmap_loss"]) == (2, 1, 1, 3, 0.12)
    assert back["frames"]["frame_id"].tolist() == ["a", "b"]


def test_s6_02_fixtures_pass_after_a_parquet_round_trip(tmp_path: Path) -> None:
    table = fixture_checks(settings(load_config()), tmp_path)
    assert table["passed"].all(), table.loc[~table["passed"], ["check", "expected", "observed"]].to_string()
