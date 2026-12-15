"""Probe-budget diagnostic on CPU: settings, the decision rule, reproduction checks, position statistics and
shared-map scoring (synthetic inputs only)."""

import copy
import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dinoexplora_pilot.config import load_config
from dinoexplora_pilot.detection import DetectionSettings, metrics_from_tables
from dinoexplora_pilot.probe_budget import (
    Settings,
    decision,
    plateau_budget,
    position_stats,
    reproduction_checks,
    score_maps,
    settings,
)

LOSS = {5: 1.25, 20: 1.15, 50: 1.11, 100: 1.10}   # 90% of the drop is reached at 50 epochs


def _settings(**changes: object) -> Settings:
    base = Settings(epochs=(5, 20, 50, 100), plateau_fraction=0.9, ap_gate=0.10, stage6_verified=Path("."),
                    stage6_protocol_sha256="", stage6_head_sha256="", loss_rel=1e-5)
    return dataclasses.replace(base, **changes)


def _metrics(train_loss: dict[int, float], val_ap: dict[int, float], floor_ap: dict[int, float]) -> pd.DataFrame:
    rows = []
    for e, loss in train_loss.items():
        rows += [{"epochs": e, "split": "train", "predictor": "head", "heatmap_loss": loss, "ap": 0.1},
                 {"epochs": e, "split": "train", "predictor": "mean_map", "heatmap_loss": None, "ap": 0.05},
                 {"epochs": e, "split": "validation", "predictor": "head", "heatmap_loss": 1.5, "ap": val_ap[e]},
                 {"epochs": e, "split": "validation", "predictor": "mean_map", "heatmap_loss": None,
                  "ap": floor_ap[e]}]
    return pd.DataFrame(rows)


def test_settings_from_config() -> None:
    cfg = load_config()
    d = settings(cfg)
    assert d.epochs[0] == cfg["budget"]["probe"]["epochs"] == 5
    assert d.stage6_verified.is_dir() and (d.stage6_verified / "head_fit.csv").is_file()


@pytest.mark.parametrize("epochs", [[20, 50], [5], [5, 50, 20], [5, 5, 20]])
def test_settings_refuse_budgets(epochs: list[int]) -> None:
    cfg = copy.deepcopy(load_config())
    cfg["detector"]["budget_diagnostic"]["epochs"] = epochs
    with pytest.raises(ValueError):
        settings(cfg)


def test_plateau_budget() -> None:
    assert plateau_budget(LOSS, 0.9) == 50
    assert plateau_budget({5: 1.25, 20: 1.10, 50: 1.10, 100: 1.10}, 0.9) == 20
    assert plateau_budget({5: 1.25, 20: 1.26, 50: 1.27, 100: 1.30}, 0.9) == 5   # no drop: keep the first
    assert plateau_budget({5: 1.25, 100: 1.0}, 1.0) == 100


@pytest.mark.parametrize(("val_ap", "floor_ap", "supported"), [
    ({5: 0.065, 20: 0.09, 50: 0.12, 100: 0.13}, dict.fromkeys(LOSS, 0.05), True),     # clears the gate at 50
    ({5: 0.065, 20: 0.09, 50: 0.095, 100: 0.13}, dict.fromkeys(LOSS, 0.05), False),   # below 0.10 at 50
    ({5: 0.065, 20: 0.09, 50: 0.12, 100: 0.13}, dict.fromkeys(LOSS, 0.125), False),   # not above its mean map
])
def test_decision(val_ap: dict[int, float], floor_ap: dict[int, float], supported: bool) -> None:
    out = decision(_metrics(LOSS, val_ap, floor_ap), _settings())
    assert out["leveled_off_epochs"] == 50
    assert out["larger_budget_supported"] is supported
    assert out["outcome"].startswith("a larger budget" if supported else "keep the prescribed 5 epochs")


def test_decision_keeps_prescribed_when_already_leveled() -> None:
    out = decision(_metrics(dict.fromkeys(LOSS, 1.25), dict.fromkeys(LOSS, 0.2), dict.fromkeys(LOSS, 0.05)),
                   _settings())
    assert out["leveled_off_epochs"] == 5 and not out["larger_budget_supported"]


def test_reproduction_checks(tmp_path: Path) -> None:
    verified = pd.DataFrame({"batch_sha256": ["b0", "b1"], "loss": [1.3, 1.2], "state_sha256": ["s0", "s1"]})
    verified.to_csv(tmp_path / "head_fit.csv", index=False)
    d = _settings(epochs=(1, 2), stage6_verified=tmp_path, stage6_protocol_sha256="p1", stage6_head_sha256="s1")
    longer = pd.DataFrame({"batch_sha256": ["b0", "b1", "b2", "b3"], "loss": [1.3, 1.2, 1.1, 1.0],
                           "state_sha256": ["s0", "s1", "s2", "s3"], "budget_epochs": 2})
    history = pd.concat([verified.assign(budget_epochs=1), longer], ignore_index=True)
    assert reproduction_checks(history, {1: "p1", 2: "p2"}, d)["passed"].all()
    drifted = history.copy()
    drifted.loc[1, "loss"] = 1.2 * (1 + 1e-4)
    assert list(reproduction_checks(drifted, {1: "p1", 2: "p2"}, d)["passed"]) == [True, False, True]
    diverged = history.copy()
    diverged.loc[3, "state_sha256"] = "other"
    assert list(reproduction_checks(diverged, {1: "x", 2: "p2"}, d)["passed"]) == [False, True, False]


def test_position_stats() -> None:
    rng = np.random.default_rng(0)
    target, mean_map = rng.random((2, 256, 256)).astype(np.float32)
    eligible = np.zeros((256, 256), bool)
    eligible[20:200, 30:220] = True
    maps = np.stack([mean_map + 0.25, target, 0.5 * mean_map + 0.5 * target])
    stats = position_stats(maps, mean_map, ["a", "b", "c"], dict.fromkeys("abc", (target, eligible)))
    assert stats.loc[0, "r2_mean_map"] == pytest.approx(1.0)       # the mean map plus a constant
    assert stats.loc[1, "corr_own_target"] == pytest.approx(1.0)
    assert 0 < stats.loc[2, "r2_mean_map"] < 1 and 0 < stats.loc[2, "corr_own_target"] < 1
    assert stats["corr_mean_map_target"].nunique() == 1


def test_shared_map_scores_like_repeated_maps() -> None:
    rng = np.random.default_rng(1)
    shared = rng.random((256, 256)).astype(np.float32)
    frames = pd.DataFrame({"frame_id": ["f0", "f1", "f2"], "alpha_eff_mrad": [1.0, 2.0, 1.0]})
    refs = {f: pd.DataFrame({"row": rng.uniform(40, 216, 30), "col": rng.uniform(40, 216, 30), "z": 8.0,
                             "I_G": 1.0, "intensity_bin": np.zeros(30, np.int8)}) for f in frames["frame_id"]}
    shared_tables = score_maps(shared, frames, refs, DetectionSettings())
    repeated_tables = score_maps(np.stack([shared] * 3), frames, refs, DetectionSettings())
    for name, table in shared_tables.items():
        pd.testing.assert_frame_equal(table, repeated_tables[name])
    metrics = metrics_from_tables(shared_tables)
    assert metrics["references"] == 90 and metrics["heatmap_loss"] is None
