"""V3 Stage 1A: metric fixtures, write guards, paired contrasts, historical parity and the independent checker."""

import ast
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dinoexplora_pilot.v3 import scoring, stage01
from dinoexplora_pilot.v3.common import V3Roots, v3_roots
from dinoexplora_pilot.v3.fixtures import run_fixtures

CHECKER = Path(__file__).resolve().parents[1] / "verification" / "v3_check_stage01.py"


def test_every_hand_computed_metric_fixture_passes():
    table = run_fixtures()
    assert len(table) >= 90
    assert table[table.status != "PASS"].empty, table[table.status != "PASS"].to_string()


def test_guard_refuses_old_roots_outside_paths_and_symlink_escape(tmp_path):
    v3, old = tmp_path / "v3", tmp_path / "v2"
    v3.mkdir()
    old.mkdir()
    roots = V3Roots(v3.resolve(), v3.resolve(), v3.resolve(), (old.resolve(),))
    assert roots.guard(v3 / "stage_01" / "a.csv") == (v3 / "stage_01" / "a.csv").resolve()
    for target in (old / "a.csv", tmp_path / "elsewhere.csv"):
        with pytest.raises(PermissionError):
            roots.guard(target)
    (v3 / "escape").symlink_to(old, target_is_directory=True)
    with pytest.raises(PermissionError):
        roots.guard(v3 / "escape" / "a.csv")


def test_roots_must_not_overlap_read_only_roots(tmp_path):
    cfg = {"v3": {"roots": {"reports": str(tmp_path / "r"), "runs": str(tmp_path / "o"), "data": str(tmp_path / "d")},
                  "read_only": [str(tmp_path / "r" / "v2")]}}
    with pytest.raises(ValueError, match="overlap"):
        v3_roots(cfg)


def test_contrast_averages_seed_differences_inside_each_draw():
    # Row 0 is the point estimate; rows 1.. are family resamples.
    draws = {"p_s0": {"c": {"m": np.array([0.5, 0.6, 0.7, 0.8])}},
             "p_s1": {"c": {"m": np.array([0.3, 0.4, 0.5, 0.6])}},
             "original": {"c": {"m": np.full(4, 0.2)}}}
    (row,) = stage01.contrast_rows("physical minus original", ["p_s0", "p_s1"], ["original", "original"], draws, 500,
                                   0.01)
    assert row["seed0"] == pytest.approx(0.3) and row["seed1"] == pytest.approx(0.1)
    assert row["estimate"] == pytest.approx(0.2)
    # Seed-mean differences of rows 1..3 are 0.3, 0.4, 0.5: linear percentiles 0.305 and 0.495.
    assert row["low_95"] == pytest.approx(0.305) and row["high_95"] == pytest.approx(0.495)
    assert row["defined_draws"] == 3 and row["interval_vs_zero"] == "above zero"
    assert row["interval_vs_planning_delta"] == "lower bound at or above planning delta"


def test_composite_applies_the_registered_condition_weights_inside_each_draw():
    draws = {"a": {"m": np.array([1.0, 2.0])}, "b": {"m": np.array([3.0, 0.0])}}
    np.testing.assert_allclose(stage01.composite(draws, {"a": 0.25, "b": 0.75})["m"], [2.5, 0.5])
    assert stage01.composite({"a": draws["a"]}, {"a": 0.5, "b": 0.5}) == {}


def test_conclusion_change_is_flagged_when_the_interval_reading_moves():
    base = {"comparison": "physical minus original", "update": 500, "condition": "physical_mean"}
    contrasts = pd.DataFrame([{**base, "metric": "ap_px2", "interval_vs_zero": "includes zero"},
                              {**base, "metric": "irap_px2__frame_balanced__linear", "interval_vs_zero": "above zero"},
                              {**base, "metric": "precision_op_px2", "interval_vs_zero": "includes zero"}])
    changes = stage01.conclusion_changes(contrasts).set_index("metric")["changes"]
    assert changes["irap_px2__frame_balanced__linear"] and not changes["precision_op_px2"]


def _partition() -> scoring.Partition:
    """Two one-family frames with known candidates and references, through the production assembly."""
    s = scoring.Settings()
    frames = pd.DataFrame({"logical_id": ["f0", "f1"], "view_id": ["v0", "v1"], "family_id": ["A", "A"],
                           "family_index": [0, 0], "nominal_alpha_mrad": [1, 2], "dq_row": 0.02, "dq_col": 0.02})
    refs = [np.array([[10.0, 10.0], [20.0, 20.0]]), np.array([[30.0, 30.0]])]
    found = [np.array([[10.0, 11.0, 0.9], [50.0, 50.0, 0.6], [20.0, 20.0, 0.3]]), np.array([[30.0, 30.0, 0.8]])]
    cal = scoring.Calibration(128, 128, 0.02, 0.02)
    matches = [scoring.match_frame(f, r, cal, s) for f, r in zip(found, refs, strict=True)]
    references = pd.DataFrame({"frame_index": [0, 0, 1], "ordinal": [0, 1, 0], "I_ref": [5.0, 1.0, 2.0],
                               "absolute_bin": [3, 1, 2], "row": [10.0, 20.0, 30.0], "col": [10.0, 20.0, 30.0]})
    return scoring.assemble(frames, references, matches)


def _archive(folder: Path, part: scoring.Partition, score: np.ndarray, tp: np.ndarray, weights: np.ndarray) -> None:
    """A V2-style archived partition (frames.csv, events.npz, result.json, draws.npz) for the parity check."""
    from dinoexplora_pilot.v2.metrics import LevelAP

    folder.mkdir(parents=True)
    counts = stage01._frame_counts(part)
    frames = pd.concat([part.frames[["logical_id", "view_id", "family_id"]], counts], axis=1)
    frames.to_csv(folder / "frames.csv", index=False)
    np.savez(folder / "events.npz", score=score, tp=tp)
    ap = LevelAP(score, tp, np.zeros(len(score), int), np.array([3.0]), tp_levels_only=True).ap(weights)
    np.savez(folder / "draws.npz", ap=ap)
    tp_n, fp_n, fn_n = map(int, counts[["tp", "fp", "fn"]].sum())
    (folder / "result.json").write_text(json.dumps({"ap": float(ap[0]), "tp": tp_n, "fp": fp_n, "fn": fn_n}))


def test_historical_parity_passes_on_identical_events_and_reports_the_first_difference(tmp_path):
    part = _partition()
    weights = np.array([[1.0], [2.0], [0.0]])
    score = part.events["score"].to_numpy(np.float32)
    tp = part.events["ref_px2"].to_numpy() >= 0
    result = scoring.partition_metrics(part, 1, weights, scoring.Settings(), np.array([0.0, 1.0, 2.0]))
    _archive(tmp_path / "same", part, score, tp, weights)
    row = stage01.historical_parity("m", "clean", part, tmp_path / "same", weights, ["A"], result.draws["ap_px2"])
    assert row["status"] == "PASS" and row["scores_bitwise"] and row["ranked_flags"]
    changed = score.copy()
    changed[1] = np.nextafter(changed[1], np.float32(1))
    _archive(tmp_path / "changed", part, changed, tp, weights)
    row = stage01.historical_parity("m", "clean", part, tmp_path / "changed", weights, ["A"], result.draws["ap_px2"])
    assert row["status"] == "FAIL" and not row["scores_bitwise"]
    assert row["first_event_difference"].startswith("event 1 (frame f0, rank 1)")


def test_checker_imports_no_production_code_and_its_hand_cases_pass():
    tree = ast.parse(CHECKER.read_text())
    imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    imported |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert "dinoexplora_pilot" not in imported
    assert imported <= {"argparse", "hashlib", "json", "math", "sys", "time", "collections", "pathlib", "typing",
                        "numpy", "pandas", "pyarrow", "scipy"}
    spec = importlib.util.spec_from_file_location("v3_check_stage01", CHECKER)
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    report = checker.Report()
    checker.hand_cases(report)
    assert report.rows and all(r["status"] == "PASS" for r in report.rows), report.rows
