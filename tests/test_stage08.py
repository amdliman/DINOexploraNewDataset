"""Stage 8 review helpers on small toy tables (CPU): the paired whole-group bootstrap with known answers, the Parquet
round trip into Stage 6 frame scores, the figures and their reconciliation, the panel reconciliation and the
conclusion rules. No saved run is opened."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from dinoexplora_pilot import stage08
from dinoexplora_pilot.config import load_config
from dinoexplora_pilot.detection import (
    DetectionSettings,
    FrameScore,
    export_tables,
    metrics_from_tables,
    read_exports,
    score_frame,
    write_exports,
)
from dinoexplora_pilot.pilot import REFERENCE, REFERENCE_LABEL, model_key
from dinoexplora_pilot.ssl import SCHEDULES, build_schedules
from dinoexplora_pilot.stage06 import PanelRow, panel_figure, safe_id
from dinoexplora_pilot.views import stream_rng

ARMS, SEEDS = ("poisson_only", "physical_fixed"), (0, 1)
EDGES = np.array([0.5, 1.0, 1.5])
DECLARED = {"primary": ["physical_fixed - pretrained", "physical_fixed - poisson_only"],
            "context": ["poisson_only - pretrained"]}
SWEEP = SimpleNamespace(thresholds=(0.1, 0.3, 0.5, 0.7, 0.9), decode=DetectionSettings())
IDENTITY = ["frame_id", "split", "uuid", "pretty_formula", "family_id", "nominal_alpha_mrad", "alpha_eff_mrad",
            "depth_A", "view_id", "targets_sha256", "plane_sha256", "label_sha256"]


# ---------------------------------------------------------------------------------------------------------------------
# Toy run: 4 groups x 2 α x 3 depths, five locked models scored with the Stage 6 scorer and exported to Parquet
# ---------------------------------------------------------------------------------------------------------------------


def _models() -> list[dict[str, Any]]:
    models = [{"key": REFERENCE, "arm": REFERENCE, "seed": None, "milestone": "step0", "epoch": 0, "update": 0,
               "label": REFERENCE_LABEL, "encoder_file": None, "encoder_state_sha256": "original"}]
    models += [{"key": model_key(arm, seed), "arm": arm, "seed": seed, "milestone": "epoch005", "epoch": 5,
                "update": 250, "label": f"{arm} · seed {seed} · epoch 5 · update 250", "encoder_file": "encoder.pt",
                "encoder_state_sha256": f"{arm}-{seed}"} for seed in SEEDS for arm in ARMS]
    return models


def _frames() -> pd.DataFrame:
    rows = [{"frame_id": f"u{g}/a{a}/d{d:03d}", "split": "test", "uuid": f"uuid-{g}", "pretty_formula": f"X{g}O2",
             "family_id": f"family-{g}", "nominal_alpha_mrad": a, "alpha_eff_mrad": a + 0.1, "depth_A": d,
             "view_id": f"view-{g}-{a}-{d}", "targets_sha256": f"t{g}{a}{d}", "plane_sha256": f"p{g}{a}{d}",
             "label_sha256": f"l{g}{a}{d}"} for g in range(4) for a in (1, 2) for d in (40, 80, 120)]
    return pd.DataFrame(rows)


def _references(frame_id: str) -> pd.DataFrame:
    rng = stream_rng("evaluation", 0, 0, "toy-references", frame_id)
    n = int(rng.integers(6, 13))
    rc = rng.uniform(20, 230, size=(n, 2))
    return pd.DataFrame({"row": rc[:, 0], "col": rc[:, 1], "z": 0.0, "I_G": rng.uniform(0, 2, n),
                         "intensity_bin": rng.integers(0, 4, n).astype(np.int8)})


def _score(frame_id: str, refs: pd.DataFrame, key: str, recall: float) -> FrameScore:
    # Each reference is found (with sub-2 px jitter) with probability ``recall``; a few background maxima are added.
    rng = stream_rng("evaluation", 0, 0, "toy-candidates", frame_id, key)
    found = refs[["row", "col"]].to_numpy()[rng.random(len(refs)) < recall]
    hits = np.c_[np.round(found + rng.uniform(-1.2, 1.2, found.shape)), rng.uniform(0.35, 1.0, len(found))]
    n_noise = int(rng.integers(4, 9))
    noise = np.c_[np.round(rng.uniform(20, 230, (n_noise, 2))), rng.uniform(0.0, 0.8, n_noise)]
    candidates = np.vstack([hits, noise])
    candidates = candidates[np.argsort(-candidates[:, 2], kind="stable")]
    candidates[:, 2] = candidates[:, 2].astype(np.float32)
    return score_frame(frame_id, candidates, refs, DetectionSettings(), float(rng.uniform(10, 20)), 1000)


RECALL = {REFERENCE: 0.45, "poisson_only_seed0": 0.5, "poisson_only_seed1": 0.48, "physical_fixed_seed0": 0.6,
          "physical_fixed_seed1": 0.57}


@pytest.fixture(scope="module")
def toy(tmp_path_factory: pytest.TempPathFactory) -> SimpleNamespace:
    root = tmp_path_factory.mktemp("stage08")
    frames, models = _frames(), _models()
    refs = {f: _references(f) for f in frames["frame_id"]}
    scores, tables = {}, {}
    for m in models:
        scores[m["key"]] = [_score(f, refs[f], m["key"], RECALL[m["key"]]) for f in frames["frame_id"]]
        write_exports(export_tables(frames, scores[m["key"]]), root / "exports" / m["key"], row_group_rows=50)
        tables[m["key"]] = read_exports(root / "exports" / m["key"])
    return SimpleNamespace(root=root, frames=frames, models=models, refs=refs, scores=scores, tables=tables,
                           contrasts=stage08.contrast_pairs(DECLARED, ARMS))


def _metrics(tables: dict[str, dict[str, pd.DataFrame]]) -> pd.DataFrame:
    rows = []
    for key, t in tables.items():
        m = metrics_from_tables(t, n_bins=len(EDGES) + 1)
        rows.append({"key": key, **{k: v for k, v in m.items() if k != "undefined"}, "floor_f1": 0.9,
                     "floor_ap": 0.5})
    return pd.DataFrame(rows)


def _validation(models: list[dict[str, Any]], metrics: pd.DataFrame) -> pd.DataFrame:
    by_key = metrics.set_index("key")
    return pd.DataFrame([{"arm": m["arm"], "seed": m["seed"], "milestone": m["milestone"], "epoch": m["epoch"],
                          "update": m["update"], "f1": by_key.loc[m["key"], "f1"], "ap": by_key.loc[m["key"], "ap"],
                          "floor_f1": 0.9, "floor_ap": 0.5} for m in models])


# ---------------------------------------------------------------------------------------------------------------------
# Contrasts and the bootstrap
# ---------------------------------------------------------------------------------------------------------------------


def test_contrast_pairs_and_models() -> None:
    pairs = stage08.contrast_pairs(DECLARED, ARMS)
    assert [(c.a, c.b, c.kind) for c in pairs] == [("physical_fixed", "pretrained", "primary"),
                                                   ("physical_fixed", "poisson_only", "primary"),
                                                   ("poisson_only", "pretrained", "context")]
    assert pairs[0].models(1) == ("physical_fixed_seed1", "pretrained")
    assert pairs[1].models(0) == ("physical_fixed_seed0", "poisson_only_seed0")
    for bad in ("physical_pool8 - pretrained", "physical_fixed-pretrained", "pretrained - pretrained"):
        with pytest.raises(ValueError, match="contrast"):
            stage08.contrast_pairs({"primary": [bad]}, ARMS)


def test_pooled_f1_and_resolution() -> None:
    assert stage08.pooled_f1(np.array([1.0, 2.0, 1.0])) == pytest.approx(0.4)
    assert np.isnan(stage08.pooled_f1(np.zeros(3)))
    assert [stage08.resolution(*v) for v in ((0.1, 0.2), (-0.2, -0.1), (-0.1, 0.1), (0.0, 0.0))] == \
        ["positive", "negative", "spans 0", "spans 0"]


def test_bootstrap_weights() -> None:
    w = stage08.bootstrap_weights(14, 2000, 0)
    assert w.shape == (2000, 14) and set(w.sum(axis=1)) == {14.0}
    assert np.array_equal(w, stage08.bootstrap_weights(14, 2000, 0))
    assert not np.array_equal(w, stage08.bootstrap_weights(14, 2000, 1))
    # Two groups: compositions {2,0}, {1,1}, {0,2} have probabilities 1/4, 1/2, 1/4.
    first = stage08.bootstrap_weights(2, 20000, 0)[:, 0]
    assert [np.mean(first == k) for k in (0, 1, 2)] == pytest.approx([0.25, 0.5, 0.25], abs=0.02)


def _counts(per_group: dict[str, np.ndarray], groups: int) -> pd.DataFrame:
    return pd.DataFrame([{"model": k, stage08.GROUP: f"g{g:02d}", "formula": f"F{g}", "formulas": 1, "frames": 1,
                          "references": int(c[g, 0] + c[g, 2]), "tp": c[g, 0], "fp": c[g, 1], "fn": c[g, 2]}
                         for k, c in per_group.items() for g in range(groups)])


def test_contrast_known_answer() -> None:
    # Counts proportional to (2, 1, 1) give F1 = 2/3 on every resample; (1, 1, 1) gives 1/2: Δ = 1/6 exactly.
    sizes = np.arange(1, 15)[:, None]
    better, base = sizes * np.array([2, 1, 1]), sizes * np.array([1, 1, 1])
    counts = _counts({"pretrained": base, "poisson_only_seed0": base, "poisson_only_seed1": base,
                      "physical_fixed_seed0": better, "physical_fixed_seed1": better}, 14)
    contrasts = stage08.contrast_pairs(DECLARED, ARMS)
    table, effects = stage08.contrast_table(counts, contrasts, SEEDS, stage08.bootstrap_weights(14, 2000, 0))
    t = table.set_index(["contrast", "seed"])
    for name in ("physical_fixed - pretrained", "physical_fixed - poisson_only"):
        for seed in ("0", "1", "mean"):
            row = t.loc[(name, seed)]
            assert (row["groups"], row["draws"]) == (14, 2000)
            assert [row["delta_f1"], row["low"], row["high"]] == pytest.approx([1 / 6] * 3, abs=1e-12)
            assert row["resolution"] == "positive" and row["share_positive"] == 1.0 and row["seeds_agree_in_sign"]
    zero = t.loc[("poisson_only - pretrained", "mean")]
    assert [zero["delta_f1"], zero["low"], zero["high"]] == [0.0, 0.0, 0.0] and zero["resolution"] == "spans 0"
    assert not zero["seeds_agree_in_sign"]
    assert t.loc[("physical_fixed - pretrained", "mean"), "model_a"] == "physical_fixed_seed0, physical_fixed_seed1"
    assert len(effects) == 9 * 14 and effects.loc[effects["contrast"] == "physical_fixed - pretrained", "delta_f1"] \
        .to_numpy() == pytest.approx(1 / 6)


def test_contrast_matches_direct_resampling() -> None:
    # The weights-matrix bootstrap equals resampling whole groups one draw at a time with the same stream.
    rng = np.random.default_rng(5)
    keys = ["pretrained", "poisson_only_seed0", "poisson_only_seed1", "physical_fixed_seed0", "physical_fixed_seed1"]
    per_group = {k: rng.integers(5, 60, size=(6, 3)).astype(np.float64) for k in keys}
    contrasts = stage08.contrast_pairs(DECLARED, ARMS)
    table, _ = stage08.contrast_table(_counts(per_group, 6), contrasts, SEEDS, stage08.bootstrap_weights(6, 300, 0))
    picks = stream_rng("evaluation", 0, 0, stage08.BOOTSTRAP_KEY).integers(0, 6, size=(300, 6))

    def f1(c: np.ndarray) -> float:
        return 2 * c[0] / (2 * c[0] + c[1] + c[2])

    c = contrasts[0]
    direct = {k: np.array([f1(per_group[k][p].sum(0)) for p in picks]) for k in keys}
    by_seed = {s: direct[c.models(s)[0]] - direct[c.models(s)[1]] for s in SEEDS}
    mean = (by_seed[0] + by_seed[1]) / 2
    row = table[(table["contrast"] == c.name) & (table["seed"] == "mean")].iloc[0]
    assert [row["low"], row["high"]] == pytest.approx(list(np.percentile(mean, [2.5, 97.5])), abs=1e-12)
    point = np.mean([f1(per_group[c.models(s)[0]].sum(0)) - f1(per_group[c.models(s)[1]].sum(0)) for s in SEEDS])
    assert row["delta_f1"] == pytest.approx(point, abs=1e-12)
    assert row["share_positive"] == pytest.approx(np.mean(mean > 0))


def test_depth_table_hand_values() -> None:
    frames = pd.DataFrame({"frame_id": ["a", "b", "c", "d"], stage08.GROUP: ["g0", "g0", "g1", "g1"],
                           "nominal_alpha_mrad": [1, 1, 1, 1], "depth_A": [40, 80, 40, 80],
                           "tp": [2, 1, 3, 0], "fp": [1, 1, 0, 2], "fn": [1, 2, 1, 3]})
    better = frames.assign(tp=[3, 2, 4, 1], fn=[0, 1, 0, 2])
    tables = {"pretrained": frames, "physical_fixed_seed0": better, "physical_fixed_seed1": better,
              "poisson_only_seed0": frames, "poisson_only_seed1": frames}
    contrasts = stage08.contrast_pairs(DECLARED, ARMS)
    curves = stage08.depth_table(tables, contrasts, SEEDS, stage08.bootstrap_weights(2, 500, 0))
    row = curves[(curves["kind"] == "model") & (curves["model"] == "pretrained") & (curves["depth_A"] == 40)].iloc[0]
    # depth 40: TP 5, FP 1, FN 2 over the two groups.
    assert (row["frames"], row["tp"], row["fp"], row["fn"]) == (2, 5, 1, 2)
    assert [row["precision"], row["recall"], row["f1"]] == pytest.approx([5 / 6, 5 / 7, 10 / 13])
    assert row["f1_low"] <= row["f1"] <= row["f1_high"]
    delta = curves[(curves["kind"] == "contrast") & (curves["contrast"] == "physical_fixed - pretrained")
                   & (curves["seed"] == "mean") & (curves["depth_A"] == 80)].iloc[0]
    # depth 80: better TP 3, FP 3, FN 3 (F1 1/2) against TP 1, FP 3, FN 5 (F1 2/10).
    assert delta["delta_f1"] == pytest.approx(0.5 - 0.2)
    assert delta["delta_f1_low"] <= delta["delta_f1"] <= delta["delta_f1_high"]


def test_paired_deltas_seed_mean() -> None:
    c = stage08.contrast_pairs(DECLARED, ARMS)[0]
    d = stage08.paired_deltas({"pretrained": 0.1, "physical_fixed_seed0": 0.4, "physical_fixed_seed1": 0.2}, c, SEEDS)
    assert d == pytest.approx({"0": 0.3, "1": 0.1, "mean": 0.2})


# ---------------------------------------------------------------------------------------------------------------------
# Saved tables as Stage 6 objects
# ---------------------------------------------------------------------------------------------------------------------


def _as_text_ids(table: pd.DataFrame) -> pd.DataFrame:
    return table.assign(frame_id=table["frame_id"].astype(str)) if "frame_id" in table else table


def test_frame_scores_round_trip(toy: SimpleNamespace) -> None:
    tables = toy.tables["physical_fixed_seed0"]
    rebuilt = stage08.frame_scores(tables)
    again = export_tables(tables["frames"][IDENTITY], rebuilt)
    for name, table in tables.items():
        pd.testing.assert_frame_equal(_as_text_ids(again[name]), _as_text_ids(table), check_categorical=False)
    counts = stage08.row_counts(tables)
    frame = tables["frames"].set_index("frame_id")
    for k in ("tp", "fp", "fn", "n_predictions", "n_references"):
        assert counts.set_index("frame_id")[k].to_list() == frame[k].to_list()


def test_validation_sweep_operating_point(toy: SimpleNamespace) -> None:
    tables = toy.tables["pretrained"]
    sweep = stage08.validation_sweep(tables, REFERENCE, SWEEP).set_index("threshold")
    m = metrics_from_tables(tables, n_bins=4)
    assert [int(sweep.loc[0.5, k]) for k in ("tp", "fp", "fn")] == [m["tp"], m["fp"], m["fn"]]
    # At threshold 0 every candidate is kept: the ranked matcher's TP is the exported ranked TP.
    low = stage08.validation_sweep(tables, REFERENCE, SimpleNamespace(thresholds=(0.0,), decode=DetectionSettings()))
    assert int(low.loc[low["threshold"] == 0.0, "ranked_tp"].iloc[0]) == m["ranked_tp"]
    # The ranked matcher at a cut is a prefix of its greedy matches: never more TP than the events above the cut.
    assert (sweep["ranked_tp"].diff().dropna() <= 0).all()


# ---------------------------------------------------------------------------------------------------------------------
# Figures, reconciliation, panels
# ---------------------------------------------------------------------------------------------------------------------


def _render(toy: SimpleNamespace, figures: Path) -> dict[str, Any]:
    models, tables, contrasts = toy.models, toy.tables, toy.contrasts
    frames = {k: t["frames"] for k, t in tables.items()}
    counts = stage08.group_counts(frames)
    weights = stage08.bootstrap_weights(4, 400, 0)
    metrics = _metrics(tables)
    table, effects = stage08.contrast_table(counts, contrasts, SEEDS, weights, metrics.set_index("key")["ap"])
    curves = stage08.depth_table(frames, contrasts, SEEDS, weights)
    sweep = pd.concat([stage08.validation_sweep(tables[m["key"]], m["key"], SWEEP) for m in models],
                      ignore_index=True)
    paths = [stage08.forest_figure(table, effects, SEEDS, figures),
             stage08.depth_figure(curves, models, SEEDS, figures),
             stage08.weak_peaks_figure(metrics, tables, models, SEEDS, EDGES, figures),
             stage08.ranking_figure(metrics, _validation(models, metrics), tables, models, SEEDS, figures),
             stage08.threshold_figure(sweep, stage08.sweep_contrasts(sweep, contrasts, SEEDS), models, SEEDS,
                                      figures)]
    validation = {k: metrics_from_tables(t, n_bins=4) for k, t in tables.items()}
    reference = sweep[sweep["model"] == REFERENCE][["threshold", "tp", "fp", "fn", "precision", "recall", "f1"]]
    return {"paths": paths, "args": (figures, SEEDS, contrasts, tables, toy.frames, metrics,
                                     stage08.group_metrics(tables, 4), table, validation, reference, 4)}


def test_figures_reconcile_with_tables(toy: SimpleNamespace, tmp_path: Path) -> None:
    rendered = _render(toy, tmp_path)
    assert all(p.exists() and p.with_suffix(".csv").exists() for p in rendered["paths"])
    assert {p.stem for p in rendered["paths"]} == {
        "test_paired_seed0-1_selected_aggregate_forest", "test_paired_seed0-1_selected_aggregate_detection_by_depth",
        "test_paired_seed0-1_selected_aggregate_weak_peaks_localization",
        "test_paired_seed0-1_selected_aggregate_counts_ranking_floor",
        "validation_paired_seed0-1_selected_aggregate_threshold_sensitivity"}
    checks = stage08.figure_reconciliation(*rendered["args"])
    assert checks["passed"].all(), checks.loc[~checks["passed"], ["scope", "check", "observed"]].to_string()
    # A single plotted group dot moved: the forest check fails.
    path = tmp_path / "test_paired_seed0-1_selected_aggregate_forest.csv"
    forest = pd.read_csv(path, dtype={"seed": str})
    forest.loc[forest.index[forest["kind"] == "group"][0], "delta_f1"] += 1e-3
    forest.to_csv(path, index=False)
    checks = stage08.figure_reconciliation(*rendered["args"])
    assert not checks["passed"].all() and set(checks.loc[~checks["passed"], "scope"]) == {"forest"}


def _panels(toy: SimpleNamespace, figures: Path, frame_id: str) -> None:
    row = toy.frames.set_index("frame_id", drop=False).loc[frame_id].to_dict()
    labels = SimpleNamespace(peaks=toy.refs[frame_id], ignore_mask=np.zeros((256, 256), bool))
    by_key = {m["key"]: m for m in toy.models}
    index = list(toy.frames["frame_id"]).index(frame_id)
    for seed in SEEDS:
        rows = [by_key[REFERENCE]] + [by_key[model_key(arm, seed)] for arm in ARMS]
        panel_figure(row, np.zeros((256, 256)), np.ones((256, 256)), labels,
                     [PanelRow(m["label"], np.zeros((256, 256)), toy.scores[m["key"]][index]) for m in rows], 2.0,
                     figures, f"test_paired_seed{seed}_selected_{safe_id(frame_id)}_panel")
        counts = [{"seed": seed, "frame_id": frame_id, "model": m["key"], "arm": m["arm"], "milestone": m["milestone"],
                   "epoch": m["epoch"], "update": m["update"], **{k: toy.scores[m["key"]][index].counts()[k]
                                                                  for k in ("tp", "fp", "fn")},
                   **{f"table_{k}": toy.scores[m["key"]][index].counts()[k] for k in ("tp", "fp", "fn")},
                   "counts_match": True} for m in rows]
        pd.DataFrame(counts).to_csv(figures / f"test_paired_seed{seed}_selected_panel_counts.csv", index=False)


def test_panel_reconciliation(toy: SimpleNamespace, tmp_path: Path) -> None:
    frame_id = toy.frames["frame_id"].iloc[7]
    _panels(toy, tmp_path, frame_id)
    best = {m["key"]: m for m in toy.models if m["arm"] != REFERENCE}
    records = {m["key"]: {"encoder_state_sha256": m["encoder_state_sha256"]} for m in toy.models}
    args = (tmp_path, toy.models, best, records, toy.tables, toy.frames, [frame_id], SEEDS, ARMS, "original")
    checks = stage08.panel_reconciliation(*args)
    assert len(checks) == 2 * 3 + 2 and checks["passed"].all(), checks.to_string()
    # A plotted score changed in the last float32 place, and an adapted row labelled with another epoch: both fail.
    path = tmp_path / f"test_paired_seed1_selected_{safe_id(frame_id)}_panel.csv"
    panel = pd.read_csv(path)
    first = panel.index[(panel["kind"] == "prediction") & (panel["arm"] == REFERENCE_LABEL)][0]
    panel.loc[first, "score"] = float(np.nextafter(np.float32(panel.loc[first, "score"]), np.float32(2)))
    panel["arm"] = panel["arm"].replace("physical_fixed · seed 1 · epoch 5 · update 250",
                                        "physical_fixed · seed 1 · epoch 10 · update 500")
    panel.to_csv(path, index=False)
    checks = stage08.panel_reconciliation(*args)
    failed = checks.loc[~checks["passed"]]
    # The relabelled row names no locked model (its key is missing), and the seed's coverage check fails with it.
    assert set(zip(failed["seed"], failed["model"].fillna("unknown"), strict=True)) == {
        (1, REFERENCE), (1, "unknown"), (1, "all")}
    assert not checks.loc[(checks["seed"] == 1) & (checks["model"] == REFERENCE), "predictions_equal_candidates"].any()
    # The original encoder identity is required of the reference row.
    checks = stage08.panel_reconciliation(*args[:-1], "another")
    assert not checks.loc[(checks["seed"] == 0) & (checks["model"] == REFERENCE), "encoder_identity"].any()


# ---------------------------------------------------------------------------------------------------------------------
# Schedules, QA join and the conclusion rules
# ---------------------------------------------------------------------------------------------------------------------


def test_schedule_endpoints() -> None:
    cfg = load_config()
    s = SimpleNamespace(seeds=SEEDS, arms=ARMS, batch=64)
    plan = {"horizon": {"total_updates": 500, "milestones": [{"update": 250}, {"update": 500}]}}
    schedules = build_schedules(cfg["model"], 500, 64)
    log = pd.concat([pd.DataFrame({"arm": a, "seed": k, "step": np.arange(500), **{n: schedules[n] for n in SCHEDULES}})
                     for k in SEEDS for a in ARMS], ignore_index=True)
    metrics = pd.DataFrame([{"arm": a, "seed": k, "update": u} for k in SEEDS for a in ARMS for u in (250, 500)])
    assert stage08.schedule_endpoints(cfg, s, plan, log, metrics)["passed"].all()
    log.loc[(log["arm"] == "physical_fixed") & (log["seed"] == 1) & (log["step"] == 499), "lr"] *= 1.01
    table = stage08.schedule_endpoints(cfg, s, plan, log, metrics.iloc[1:])
    assert table.loc[~table["passed"], ["arm", "seed"]].values.tolist() == [["poisson_only", 0], ["physical_fixed", 1]]


def test_patch_change_joins_the_reference_without_a_seed() -> None:
    qa = pd.DataFrame({"arm": [REFERENCE, "physical_fixed"], "seed": [None, 0], "milestone": ["step0", "epoch005"],
                       "change_median": [0.0, 0.4]}).astype({"seed": object})
    metrics = pd.DataFrame({"arm": [REFERENCE, "physical_fixed"], "seed": [np.nan, 0.0],
                            "milestone": ["step0", "epoch005"], "epoch": [0, 5], "update": [0, 250],
                            "f1": [0.15, 0.16], "ap": [0.06, 0.07], "locked": [True, True]})
    joined = stage08.patch_change(qa, metrics)
    assert joined["locked"].tolist() == [True, True]
    assert joined["validation_delta_f1"].to_numpy() == pytest.approx([0.0, 0.01])


def test_conclusion_rules() -> None:
    table = pd.DataFrame([{"contrast": name, "kind": kind, "seed": seed, "groups": 14, "draws": 2000,
                           "delta_f1": d, "low": d - 0.003, "high": d + 0.003, "share_positive": 0.8,
                           "resolution": "spans 0", "delta_ap": 0.0001, "seeds_agree_in_sign": True}
                          for name, kind, d in (("physical_fixed - pretrained", "primary", 0.0018),
                                                ("physical_fixed - poisson_only", "primary", -0.0002),
                                                ("poisson_only - pretrained", "context", 0.0019))
                          for seed in ("0", "1", "mean")])
    metrics = pd.DataFrame({"key": ["a", "b"], "f1": [0.158, 0.160], "floor_f1": [0.166, 0.166],
                            "ap": [0.06, 0.061], "floor_ap": [0.059, 0.059]})
    thresholds = pd.DataFrame([{"contrast": name, "seed": "mean", "threshold": t, "delta_f1": 0.001 * (t - 0.4)}
                               for name in ("physical_fixed - pretrained", "physical_fixed - poisson_only")
                               for t in (0.1, 0.3, 0.5, 0.7, 0.9)])
    patch = pd.DataFrame({"arm": [REFERENCE, "physical_fixed"], "locked": [True, True], "change_median": [0.0, 0.4],
                          "change_q05": [0.0, 0.2], "floor_max": [0.0, 0.0], "floor_exact_zero": [252, 252],
                          "frames": [252, 252]})
    opened = {"families": 14, "frames": 1050}
    lines = stage08.conclusion_lines(table, metrics, thresholds, patch, SEEDS, opened, ["physical_pool8"])
    text = "\n".join(lines)
    assert "`physical_pool8`" in lines[0] and "stress regime were not run" in lines[0]
    assert text.count("does not resolve its sign") == 3
    assert "below its own content-free mean-map floor" in text
    assert "the same sign as at 0.5 at 3 of 5 thresholds" in text
    assert "no primary contrast is resolved" in text and lines[-1].startswith("Decision: expanding")
    resolved = table.assign(resolution="positive")
    text = "\n".join(stage08.conclusion_lines(resolved, metrics.assign(f1=0.2), thresholds, patch, SEEDS, opened, []))
    assert "excludes 0 (positive)" in text and "below its own" not in text and "no primary contrast" not in text


def test_open_review_refuses_other_modes_and_bootstraps(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="review_saved_run"):
        stage08.open_review(mode="rerun", reports=tmp_path)
    with pytest.raises(ValueError, match=r"detector\.bootstrap"):
        stage08.open_review(reports=tmp_path, bootstrap={"draws": 1000, "seed": 0})
    assert not any(tmp_path.iterdir())
