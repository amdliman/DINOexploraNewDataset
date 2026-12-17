"""V3 Stage 1B: archive precision, run tags, registered pairings, contrasts, archive parity and the checker."""

import ast
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from dinoexplora_pilot.v3 import report, scoring, stage01b

CHECKER = Path(__file__).resolve().parents[1] / "verification" / "v3_check_stage01b.py"


def _partition(scores: tuple[float, ...] = (0.9, 0.6, 0.3, 0.8), score_dtype: type = np.float64
               ) -> scoring.Partition:
    """Two one-family frames with known candidates and references, through the production assembly."""
    s = scoring.Settings()
    frames = pd.DataFrame({"logical_id": ["f0", "f1"], "view_id": ["v0", "v1"], "family_id": ["A", "A"],
                           "family_index": [0, 0], "nominal_alpha_mrad": [1, 2], "dq_row": 0.02, "dq_col": 0.02})
    refs = [np.array([[10.0, 10.0], [20.0, 20.0]]), np.array([[30.0, 30.0]])]
    found = [np.array([[10.0, 11.0, scores[0]], [50.0, 50.0, scores[1]], [20.0, 20.0, scores[2]]]),
             np.array([[30.0, 30.0, scores[3]]])]
    cal = scoring.Calibration(128, 128, 0.02, 0.02)
    matches = [scoring.match_frame(f, r, cal, s) for f, r in zip(found, refs, strict=True)]
    references = pd.DataFrame({"frame_index": [0, 0, 1], "ordinal": [0, 1, 0], "I_ref": [5.0, 1.0, 2.0],
                               "absolute_bin": [3, 1, 2], "row": [10.0, 20.0, 30.0], "col": [10.0, 20.0, 30.0]})
    return scoring.assemble(frames, references, matches, score_dtype=score_dtype)


def test_assemble_keeps_the_archive_score_precision() -> None:
    """Float64 archive scores survive assembly; the float32 default (physical-transfer replay) is unchanged."""
    score = 0.123456789012345
    assert _partition((0.9, 0.6, score, 0.8)).events.score.to_numpy()[2] == score
    single = _partition((0.9, 0.6, score, 0.8), np.float32).events.score
    assert single.dtype == np.float32 and single.to_numpy()[2] == np.float32(score)


def test_run_tags_parse_stage05_run_names() -> None:
    """Families, schedule, objective, views and seed come from the archived run name."""
    tags = stage01b.run_tags("core-f63-p63-u2000-global_patch-poisson_only-s1")
    assert tags == {"views": "poisson_only", "objective": "global_patch", "families": 63, "schedule": 2000, "seed": 1}
    assert stage01b.run_tags("pretrained")["views"] == "pretrained"
    with pytest.raises(ValueError, match="unrecognized"):
        stage01b.run_tags("core-f21-u500-physical-s0")


def test_head_study_terms_follow_the_archived_pairing() -> None:
    """Shared original in both seed differences; seed-matched arms; the preceding fit; a zero-sum interaction."""
    key = stage01b._hs
    assert stage01b.head_study_terms("SSL minus original", "spatial_early", 50, "physical") == [
        [(1, key("physical_s0", "spatial_early", 50)), (-1, key("pretrained", "spatial_early", 50))],
        [(1, key("physical_s1", "spatial_early", 50)), (-1, key("pretrained", "spatial_early", 50))]]
    assert stage01b.head_study_terms("physical minus Poisson", "linear_early", 5, "both")[1] == [
        (1, key("physical_s1", "linear_early", 5)), (-1, key("poisson_only_s1", "linear_early", 5))]
    assert stage01b.head_study_terms("longer minus preceding fit", "linear_early", 50, "pretrained")[0][1] == (
        -1, key("pretrained", "linear_early", 20))
    interaction = stage01b.head_study_terms("change in SSL gain versus linear head", "spatial_early_late", 20,
                                            "poisson_only")
    assert all(len(seed) == 4 and sum(c for c, _ in seed) == 0 for seed in interaction)
    with pytest.raises(ValueError, match="unregistered"):
        stage01b.head_study_terms("anything else", "linear_early", 5, "physical")


def test_term_rows_average_seed_differences_inside_each_draw() -> None:
    """Row 0 is the point estimate; the interval is the linear 2.5/97.5 percentile of the defined resamples."""
    draws = {"a0": {"m": np.array([0.5, 0.6, 0.7, 0.8, np.nan])}, "a1": {"m": np.array([0.3, 0.4, 0.5, 0.6, 0.1])},
             "o": {"m": np.full(5, 0.2)}}
    spec = {"archive": "head_study", "source_job": "j", "comparison": "c", "contrast": "c", "head": "h", "epoch": 5,
            "views": "physical", "selection": "s", "terms": [[(1, "a0"), (-1, "o")], [(1, "a1"), (-1, "o")]]}
    (row,) = stage01b.term_rows(spec, draws, 0.01)
    assert row["seed0"] == pytest.approx(0.3) and row["seed1"] == pytest.approx(0.1)
    assert row["estimate"] == pytest.approx(0.2)
    # Seed means of rows 1..3 are 0.3, 0.4, 0.5; row 4 is undefined (NaN in seed 0).
    assert row["low_95"] == pytest.approx(0.305) and row["high_95"] == pytest.approx(0.495)
    assert row["defined_draws"] == 3 and row["interval_vs_zero"] == "above zero"
    assert row["interval_vs_planning_delta"] == "lower bound at or above planning delta"


def _export(folder: Path, part: scoring.Partition, score: np.ndarray) -> tuple[stage01b.Row, dict, np.ndarray]:
    """A V2-style archived export of ``part`` (candidates, AP events, matches, frames, AP draws)."""
    weights = np.array([[1.0], [2.0], [0.0]])
    result = scoring.partition_metrics(part, 1, weights, scoring.Settings(), np.array([0.0, 1.0, 2.0]))
    ev = part.events
    ids = part.frames.logical_id.to_numpy()[ev.frame_index]
    offset = np.r_[0, np.cumsum(np.bincount(part.references.frame_index))[:-1]]
    local = np.where(ev.ref_px2 >= 0, ev.ref_px2 - offset[ev.frame_index], -1)
    op = part.operating["op_px2"]
    counts = stage01b._frame_counts(part)
    tables = {"candidates": pd.DataFrame({"frame_id": ids, "rank": ev["rank"], "row": ev["row"].astype(np.int16),
                                          "col": ev["col"].astype(np.int16), "score": score}),
              "ap_events": pd.DataFrame({"frame_id": ids, "score": score, "tp": local >= 0, "ref_index": local,
                                         "distance": np.where(local >= 0, ev.dist_px2, np.nan)}),
              "matches": pd.DataFrame({"frame_id": part.frames.logical_id.to_numpy()[op.frame_index],
                                       "rank": op["rank"], "ref_index": op.ref - offset[op.frame_index],
                                       "distance": op.distance}),
              "frames": counts.assign(frame_id=part.frames.logical_id)}
    folder.mkdir(parents=True)
    np.savez(folder / "draws.npz", ap_head=result.draws["ap_px2"])
    totals = counts[["tp", "fp", "fn"]].sum()
    archived = {"ap": float(result.point["ap_px2"]), **{k: int(totals[k]) for k in ("tp", "fp", "fn")}}
    return stage01b.Row("k", "head_study", "j", folder, {}, archived), tables, result.draws["ap_px2"]


def test_archive_parity_passes_on_the_archive_and_fails_on_a_changed_score(tmp_path: Path) -> None:
    """Exact parity with the export it came from; one score moved by one ulp fails the bitwise score check."""
    part = _partition()
    score = part.events.score.to_numpy(np.float64)
    row, tables, ap = _export(tmp_path / "same", part, score)
    parity = stage01b.archive_parity(row, part, tables, ap)
    assert parity["status"] == "PASS", parity
    changed = score.copy()
    changed[1] = np.nextafter(changed[1], 1.0)
    row, tables, ap = _export(tmp_path / "changed", part, changed)
    parity = stage01b.archive_parity(row, part, tables, ap)
    assert parity["status"] == "FAIL" and parity["failed"] == "scores_bitwise"


def test_rankings_compare_ap_and_irap_orders_within_each_group() -> None:
    """Head study groups by readout and epoch; Stage 5 groups add the job's own pretrained fit."""
    irap = stage01b.PRIMARY
    hs = pd.DataFrame({"key": ["a", "b", "c"], "archive": "head_study", "head": "linear_early", "epoch": 50,
                       "ap_px2": [0.3, 0.2, 0.1], irap: [0.1, 0.2, 0.3]})
    s5 = pd.DataFrame({"key": ["p", "x", "y"], "archive": "stage_05", "source_job": "j", "update": [0, 500, 500],
                       "views": ["pretrained", "physical", "poisson_only"], "ap_px2": [0.1, 0.3, 0.2],
                       irap: [0.1, 0.3, 0.2]})
    table = stage01b.rankings(pd.concat([hs, s5], ignore_index=True)).set_index("group")
    assert table.loc["linear_early/e050", "kendall_tau"] == pytest.approx(-1.0)
    assert not table.loc["linear_early/e050", "same_top"]
    assert table.loc["j/u000500", "members"] == 3 and table.loc["j/u000500", "kendall_tau"] == pytest.approx(1.0)
    assert table.loc["j/u000500", "order_by_irap"] == "x > y > p"


def test_checker_imports_no_production_code_and_derives_the_same_head_study_pairing() -> None:
    """The independent checker's pairing rule equals production on the whole head-study grid."""
    tree = ast.parse(CHECKER.read_text())
    imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    imported |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert "dinoexplora_pilot" not in imported
    assert imported <= {"argparse", "importlib", "json", "math", "sys", "time", "collections", "pathlib", "types",
                        "typing", "numpy", "pandas", "pyarrow", "scipy"}
    spec = importlib.util.spec_from_file_location("v3_check_stage01b", CHECKER)
    checker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(checker)
    contrasts = ["SSL minus original", "physical minus Poisson", "head minus linear_early",
                 "head minus spatial_early", "longer minus preceding fit", "change in SSL gain versus linear head"]
    for contrast in contrasts:
        for views in ("physical", "poisson_only", "pretrained", "both"):
            for epoch in (20, 50):
                for head in ("spatial_early", "spatial_early_late"):
                    assert checker.head_terms(contrast, head, epoch, views) == stage01b.head_study_terms(
                        contrast, head, epoch, views), (contrast, head, epoch, views)


def test_figures_are_never_written_into_a_sealed_job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A later stage's replay displays earlier figures without touching the sealed folder."""
    monkeypatch.setenv("V3_SAVE_FIGURES", "1")
    (tmp_path / "SHA256SUMS").write_text("")
    report.save(Figure(), tmp_path, "anything")
    assert not (tmp_path / "figures").exists()
