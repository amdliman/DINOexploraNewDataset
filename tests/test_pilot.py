"""Stage 7 pilot operator and report on the CPU: settings, plan, matched streams, commit/restore, ranking, QA, the
selection lock and the pairing of test views.

The SSL tests use the Stage 4 toy dataset (2 specimens x 3 depths at 2 mrad: 6 logical keys, batch 4, so an epoch is
updates of 4 and 2 examples) and the reduced DINO head of ``test_ssl`` (64 prototypes), so an update takes seconds.
"""

import copy
import dataclasses
import json
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

from dinoexplora_pilot import pilot, stage04, stage07
from dinoexplora_pilot.config import load_config
from dinoexplora_pilot.ssl import StepResult, build_schedules
from dinoexplora_pilot.stage05 import state_digest

CFG = load_config()


def reduced_cfg() -> dict[str, Any]:
    """The project config with a reduced DINO head (fixture only)."""
    cfg = copy.deepcopy(CFG)
    cfg["model"]["head"] = {"n_prototypes": 64, "hidden_dim": 64, "bottleneck_dim": 32, "nlayers": 3}
    return cfg


def toy_settings(runs_dir: Path) -> pilot.Settings:
    """Pilot settings for the toy dataset: batch 4, two one-epoch cycles (4 updates), QA depths 20 and 60 Å."""
    return dataclasses.replace(pilot.settings(CFG), runs_dir=runs_dir, batch=4, epochs_per_cycle=1, workers=0,
                               cache_bytes=0, qa_depths=(20, 60), restart_frames=2)


@pytest.fixture(scope="module")
def toy(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[pd.DataFrame, pilot.Settings]]:
    """The toy manifest (one field per role) and toy settings with a temporary runs directory."""
    root = tmp_path_factory.mktemp("toy")
    yield stage04.write_toy_dataset(root / "data"), toy_settings(root / "runs")


def test_settings_refuse_unplanned_arms_and_split_updates() -> None:
    s = pilot.settings(CFG)
    assert s.arms == ("poisson_only", "physical_fixed") and s.seeds == (0, 1) and s.optional_arms == ("physical_pool8",)
    for edit in ({"budget": {"arms": ["poisson_only", "physical_fixed"]}},
                 {"pilot": {"optional_arms": ["physical_fixed"]}},
                 {"budget": {"ssl": {"microbatch": 16, "accumulation": 2}}}):
        cfg = copy.deepcopy(CFG)
        for section, values in edit.items():
            for key, value in values.items():
                if isinstance(value, dict):
                    cfg[section][key] |= value
                else:
                    cfg[section][key] = value
        with pytest.raises(ValueError):
            pilot.settings(cfg)


def test_horizon_milestones_and_partitions(tmp_path: Path) -> None:
    s = dataclasses.replace(pilot.settings(CFG), runs_dir=tmp_path)
    clock = pilot.horizon(s, 50)
    assert clock["total_updates"] == 500 and clock["epochs"] == 10
    assert [(m["cycle"], m["epoch"], m["update"], m["name"]) for m in clock["milestones"]] == [
        (1, 5, 250, "epoch005"), (2, 10, 500, "epoch010")]
    assert pilot.milestone_name(0) == pilot.STEP0
    parts = pilot.export_dir(s, "validation", pilot.REFERENCE, None, pilot.STEP0).relative_to(tmp_path).parts
    assert parts == (s.run_id, "exports", f"run={s.run_id}", "split=validation", "arm=pretrained", "seed=none",
                     "milestone=step0", "regime=clean")
    assert "seed=1" in str(pilot.export_dir(s, "validation", "physical_fixed", 1, "epoch005"))


def test_allocation_reports_every_mismatch() -> None:
    s = dataclasses.replace(pilot.settings(CFG), workers=10_000)
    _, problems = pilot.allocation(s, torch.device("cpu"))
    assert any("loader workers" in p for p in problems)
    if not torch.cuda.is_available():
        _, problems = pilot.allocation(s, torch.device("cuda"))
        assert any("no GPU is visible" in p for p in problems)


def test_matched_arms_share_ids_signs_and_doses(toy: tuple[pd.DataFrame, pilot.Settings], tmp_path: Path) -> None:
    manifest, s = toy
    samplers = {arm: pilot.make_sampler(manifest, s, arm, 0) for arm in s.arms}
    keys = ("examples", "epoch", "ids_sha256", "signs_sha256", "doses_sha256")
    for step in range(4):
        found = {arm: pilot.batch_digests(sampler.batch(step)) for arm, sampler in samplers.items()}
        fixed, poisson = found["physical_fixed"], found["poisson_only"]
        assert {k: fixed[k] for k in keys} == {k: poisson[k] for k in keys}
        assert fixed["views_sha256"] != poisson["views_sha256"]
    # The optional pool arm (two fields per role) draws the same logical stream, signs and doses.
    pool = pilot.make_sampler(stage04.write_toy_dataset(tmp_path, fields_per_role=2), s, "physical_pool8", 0)
    for step in range(4):
        assert ({k: pilot.batch_digests(pool.batch(step))[k] for k in keys}
                == {k: pilot.batch_digests(samplers["physical_fixed"].batch(step))[k] for k in keys})
    other = pilot.make_sampler(manifest, s, "physical_fixed", 1)
    assert pilot.batch_digests(other.batch(0))["doses_sha256"] != pilot.batch_digests(
        samplers["physical_fixed"].batch(0))["doses_sha256"]


def test_plan_is_written_once_and_a_changed_plan_is_refused(toy: tuple[pd.DataFrame, pilot.Settings],
                                                            tmp_path: Path) -> None:
    manifest, s = toy
    s = dataclasses.replace(s, runs_dir=tmp_path)
    plan, digest = pilot.write_plan(CFG, s, manifest)
    assert plan["horizon"]["total_updates"] == 4 and plan["horizon"]["tail"] == 2
    assert plan["seeds"]["planned_ssl_runs"] == 4 and plan["seeds"]["both_seeds_fit"]
    assert plan["qa"]["quartets"] == 4
    stored = pilot._read_json(pilot.run_root(s) / "run_plan.json")
    assert stored["plan_sha256"] == digest and "estimate" in stored
    assert pilot.write_plan(CFG, s, manifest)[1] == digest
    cfg = copy.deepcopy(CFG)
    cfg["budget"]["probe_seed"] = 18
    with pytest.raises(pilot.PlanMismatch, match="identities"):
        pilot.write_plan(cfg, s, manifest)
    # The report of a run with a plan and nothing else. S7-01 fails only because the toy clock (batch 4) is not the
    # frozen Stage 1 clock; nothing else is evaluated yet.
    rows = stage07.write_report(CFG, s, tmp_path / "reports", log=lambda line: None)
    assert [r.status for r in rows] == ["FAIL", "PENDING", "PENDING"]
    clock = pd.read_csv(tmp_path / "reports" / "stage_07" / "clock_checks.csv")
    assert clock.loc[~clock["passed"], "check"].str.endswith("frozen Stage 1 plan").all()


def test_rank_milestones_follows_the_declared_rule() -> None:
    def record(name: str, epoch: int, f1: float | None, loss: float) -> dict[str, Any]:
        metrics = {"f1": f1, "heatmap_loss": loss, "precision": 0.1, "recall": 0.2, "ap": 0.05,
                   "median_error_px": 1.0}
        return {"arm": "physical_fixed", "seed": 0, "milestone": name, "epoch": epoch, "update": 50 * epoch,
                "metrics": metrics, "floor": {"f1": 0.01, "ap": 0.01}, "snapshot": {"file_sha256": name},
                "head_sha256": name}

    planned = ["epoch005", "epoch010"]
    higher = pilot.rank_milestones([record("epoch005", 5, 0.2, 1.0), record("epoch010", 10, 0.3, 2.0)], planned)
    assert higher["milestone"].tolist() == ["epoch010", "epoch005"] and higher["selected"].tolist() == [True, False]
    assert higher["final"].all()
    loss = pilot.rank_milestones([record("epoch005", 5, 0.3, 2.0), record("epoch010", 10, 0.3, 1.0)], planned)
    assert loss["milestone"].iloc[0] == "epoch010"
    earlier = pilot.rank_milestones([record("epoch010", 10, 0.3, 1.0), record("epoch005", 5, 0.3, 1.0)], planned)
    assert earlier["milestone"].iloc[0] == "epoch005"
    undefined = pilot.rank_milestones([record("epoch005", 5, None, 0.5), record("epoch010", 10, 0.0, 9.0)], planned)
    assert undefined["milestone"].iloc[0] == "epoch010"
    partial = pilot.rank_milestones([record("epoch005", 5, 0.2, 1.0)], planned)
    assert not partial["final"].any()


def test_qa_change_floor_and_zero_denominator(toy: tuple[pd.DataFrame, pilot.Settings]) -> None:
    manifest, s = toy
    qa = pilot.qa_inputs(manifest, s)
    assert qa.batch.x.shape[:2] == (4, 4) and qa.views["logical_id"].nunique() == 4
    n = len(qa.views)
    original = torch.randn(n, 256, 384, generator=torch.Generator().manual_seed(0))
    original[3] = 0
    qa.original_patches, qa.repeat_patches = original, original.clone()
    change = pilot.qa_change(qa, 1.1 * original, {"arm": "physical_fixed", "seed": 0, "milestone": "epoch005"})
    finite = change[~change["zero_denominator"]]
    assert np.allclose(finite["change_rel"], 0.1, rtol=1e-5) and (finite["floor_rel"] == 0).all()
    assert change["zero_denominator"].sum() == 1 and change.loc[3, "change_rel"] != change.loc[3, "change_rel"]
    summary = pilot.qa_summary(change).iloc[0]
    assert summary["frames"] == n and summary["zero_denominators"] == 1 and summary["floor_exact_zero"] == n - 1
    similarity = pilot.qa_similarity(qa, torch.randn(n, 384), original, {"arm": "x", "seed": 0, "milestone": "m"})
    assert set(similarity["kind"]) == {"positive 0-1", "positive 0-2", "positive 0-3", "different specimen"}


def test_skipped_update_stops_the_cycle(toy: tuple[pd.DataFrame, pilot.Settings]) -> None:
    manifest, s = toy
    trainer = SimpleNamespace(update_index=0, device=torch.device("cpu"),
                              step=lambda batch: StepResult(False, {"non_finite": "loss", "loss": float("nan")}, {}))
    sampler = pilot.make_sampler(manifest, s, "physical_fixed", 0)
    with pytest.raises(pilot.SkippedUpdate, match="update 0"):
        pilot.train_cycle(trainer, sampler, 0, 2, workers=0)
    with pytest.raises(ValueError, match="clock"):
        pilot.train_cycle(trainer, sampler, 1, 2, workers=0)


@pytest.mark.weights
def test_commit_restore_reproduces_the_boundary_and_the_next_cycle(toy: tuple[pd.DataFrame, pilot.Settings],
                                                                   tmp_path: Path) -> None:
    manifest, s = toy
    s = dataclasses.replace(s, runs_dir=tmp_path)
    cfg = reduced_cfg()
    schedules = build_schedules(cfg["model"], 4, s.batch)
    device = torch.device("cpu")
    paths = pilot.run_paths(s, "physical_fixed", 0)
    sampler = pilot.make_sampler(manifest, s, "physical_fixed", 0)
    qa = pilot.qa_inputs(manifest, s)
    trainer = pilot.new_trainer(cfg, s, 0, schedules, device, "fp32")
    log, inputs = pilot.train_cycle(trainer, sampler, 0, 2, workers=0)
    assert log["step"].tolist() == [0, 1] and log["examples"].tolist() == [4, 2]
    assert set(inputs.columns) == set(pilot.INPUT_COLUMNS) and len(inputs) == 4 * 6
    probe, tokens = pilot.boundary_probe(trainer, sampler, qa, s, "fp32")
    assert probe["update_index"] == 2 and "next_loss" in probe and tokens.shape == (2, 256, 384)
    record = pilot.commit_latest(paths, trainer, {"update_index": 2, "model_sha256": probe["model_sha256"],
                                                  "optimizer_sha256": probe["optimizer_sha256"], "probe": probe})
    assert pilot.read_latest(paths)["checkpoint_sha256"] == record["checkpoint_sha256"]

    restored = pilot.restore(cfg, s, paths, record, 0, schedules, device, "fp32")
    found, found_tokens = pilot.boundary_probe(restored, sampler, qa, s, "fp32")
    rows = pilot.compare_probe(probe, tokens, found, found_tokens, s, "same process")
    assert rows["passed"].all(), rows.loc[~rows["passed"]].to_string()
    # The restored trainer continues exactly as the uninterrupted one.
    pilot.train_cycle(trainer, sampler, 2, 4, workers=0)
    pilot.train_cycle(restored, sampler, 2, 4, workers=0)
    assert state_digest(trainer.model) == state_digest(restored.model)
    assert pilot.optimizer_digest(trainer.optimizer) == pilot.optimizer_digest(restored.optimizer)

    with pytest.raises(pilot.RestoreError):
        pilot.restore(cfg, s, paths, {**record, "checkpoint_sha256": "0" * 64}, 0, schedules, device, "fp32")
    with pytest.raises(pilot.RestoreError):
        pilot.restore(cfg, s, paths, {**record, "model_sha256": "0" * 64}, 0, schedules, device, "fp32")

    snapshot = pilot.save_snapshot(paths.snapshots / "epoch001.pt", trainer.model.teacher["backbone"], {"m": 1})
    encoder = pilot.load_encoder(cfg, Path(snapshot["path"]), device, snapshot["file_sha256"])
    assert pilot.tensor_sha256(encoder) == snapshot["state_sha256"]


def test_report_matched_inputs_flags_a_different_dose(toy: tuple[pd.DataFrame, pilot.Settings],
                                                      tmp_path: Path) -> None:
    manifest, s = toy
    s = dataclasses.replace(s, runs_dir=tmp_path)
    for arm in s.arms:
        sampler = pilot.make_sampler(manifest, s, arm, 0)
        batches = [sampler.batch(t) for t in range(2)]
        logs = pilot.run_paths(s, arm, 0).logs
        logs.mkdir(parents=True)
        pd.concat([b.views[pilot.INPUT_COLUMNS] for b in batches]).to_parquet(logs / "inputs_cycle1.parquet")
        pd.DataFrame([{"step": t, **pilot.batch_digests(b)} for t, b in enumerate(batches)]).to_csv(
            logs / "ssl_cycle1.csv", index=False)
    plan = {"horizon": {"logical_examples": 6, "updates_per_epoch": 2}}
    table = stage07.matched_inputs(dataclasses.replace(s, seeds=(0,)), plan)
    assert len(table) == 2 and table["passed"].all() and table["each_identity_once_per_epoch"].all()
    assert table.set_index("arm").loc["physical_fixed", "views_differing"] > 0
    path = pilot.run_paths(s, "physical_fixed", 0).logs / "inputs_cycle1.parquet"
    edited = pd.read_parquet(path)
    edited.loc[0, "dose"] *= 1.5
    edited.to_parquet(path)
    table = stage07.matched_inputs(dataclasses.replace(s, seeds=(0,)), plan)
    row = table.set_index("arm").loc["physical_fixed"]
    assert not row["doses_equal"] and row["ids_equal"] and not row["passed"]


LOCK_PLAN = {"horizon": {"total_updates": 4, "milestones": [{"name": "epoch001"}, {"name": "epoch002"}]},
             "selection": {"rule": ["F1", "loss", "earlier"]}, "contrasts": {"primary": ["physical_fixed - pretrained"]}}
BASELINE = {"protocol_sha256": "p" * 64, "head_sha256": "h" * 64, "encoder_state_sha256": "e" * 64,
            "reused_stage6": True, "metrics": {"f1": 0.16, "ap": 0.06, "heatmap_loss": 1.5}}


def write_finished_run(s: pilot.Settings, committed: int = 4) -> None:
    """A run directory whose runs are final: two evaluated milestones each, epoch002 the winner, ``best`` saved."""
    base = pilot.run_root(s) / "baseline"
    base.mkdir(parents=True)
    (base / "head.pt").write_bytes(b"reference head")
    np.save(base / "mean_map.npy", np.zeros((4, 4), np.float32))
    for seed in s.seeds:
        for arm in s.arms:
            paths = pilot.run_paths(s, arm, seed)
            pilot._json(paths.latest, {"update_index": committed})
            for epoch, f1 in ((1, 0.20), (2, 0.25)):
                name = pilot.milestone_name(epoch)
                (paths.milestones / name).mkdir(parents=True)
                np.save(paths.milestones / name / "mean_map.npy", np.full((4, 4), epoch, np.float32))
                pilot._json(paths.milestones / name / "metrics.json", {
                    "arm": arm, "seed": seed, "milestone": name, "epoch": epoch, "update": 2 * epoch,
                    "label": f"{arm} · seed {seed} · epoch {epoch} · update {2 * epoch}",
                    "metrics": {"f1": f1, "heatmap_loss": 1.0, "precision": 0.1, "recall": 0.5, "ap": 0.05,
                                "median_error_px": 1.0},
                    "floor": {"f1": 0.2, "ap": 0.04}, "snapshot": {"file_sha256": name}, "head_sha256": name})
            paths.best.mkdir(parents=True)
            (paths.best / "encoder.pt").write_bytes(f"{arm}{seed} encoder".encode())
            (paths.best / "head.pt").write_bytes(f"{arm}{seed} head".encode())
            pilot._json(paths.best / "best.json", {
                "milestone": "epoch002", "epoch": 2, "update": 4, "final": True,
                "encoder_file_sha256": pilot.sha256_file(paths.best / "encoder.pt"),
                "head_file_sha256": pilot.sha256_file(paths.best / "head.pt"), "encoder_state_sha256": "s" * 64,
                "head_sha256": "epoch002", "metrics": {"f1": 0.25, "ap": 0.05, "heatmap_loss": 1.0}})


def test_lock_selection_refuses_until_final_then_is_written_once(tmp_path: Path) -> None:
    s = dataclasses.replace(pilot.settings(CFG), runs_dir=tmp_path)
    write_finished_run(s, committed=2)
    with pytest.raises(pilot.LockError, match="not final"):
        pilot.lock_selection(s, LOCK_PLAN, "plan", "p" * 64, {"radius": 2.0}, BASELINE)
    assert not (pilot.run_root(s) / pilot.LOCK_FILE).exists()
    for arm, seed in [(a, k) for k in s.seeds for a in s.arms]:
        pilot._json(pilot.run_paths(s, arm, seed).latest, {"update_index": 4})
    lock = pilot.lock_selection(s, LOCK_PLAN, "plan", "p" * 64, {"radius": 2.0}, BASELINE)
    models = lock["content"]["models"]
    assert [m["key"] for m in models] == ["pretrained", "poisson_only_seed0", "physical_fixed_seed0",
                                          "poisson_only_seed1", "physical_fixed_seed1"]
    assert {m["milestone"] for m in models[1:]} == {"epoch002"} and models[0]["milestone"] == pilot.STEP0
    assert models[1]["mean_map_file"].endswith("epoch002/mean_map.npy")
    # A later call checks the stored lock and returns it unchanged.
    again = pilot.lock_selection(s, LOCK_PLAN, "plan", "p" * 64, {"radius": 2.0}, BASELINE)
    assert (again["lock_sha256"], again["locked_utc"]) == (lock["lock_sha256"], lock["locked_utc"])
    with pytest.raises(pilot.LockError, match="decoding"):
        pilot.lock_selection(s, LOCK_PLAN, "plan", "p" * 64, {"radius": 3.0}, BASELINE)
    # A best file or a best.json that no longer is the recomputed winner is refused.
    head = pilot.run_paths(s, "physical_fixed", 1).best / "head.pt"
    head.write_bytes(b"another head")
    with pytest.raises(pilot.LockError, match="physical_fixed/seed1"):
        pilot.lock_selection(s, LOCK_PLAN, "plan", "p" * 64, {"radius": 2.0}, BASELINE)
    head.write_bytes(b"physical_fixed1 head")
    best = pilot.run_paths(s, "poisson_only", 0).best / "best.json"
    record = json.loads(best.read_text())
    pilot._json(best, record | {"milestone": "epoch001"})
    with pytest.raises(pilot.LockError, match="recomputed winner epoch002"):
        pilot.lock_selection(s, LOCK_PLAN, "plan", "p" * 64, {"radius": 2.0}, BASELINE)


def test_pair_test_views_takes_one_generated_baseline_view_per_frozen_test_frame() -> None:
    frames = pd.DataFrame({"frame_id": ["u2/a1/d020", "u1/a1/d020", "v1/a1/d020"], "split": ["test", "test", "validation"],
                           "alpha_mrad": 1, "sim_id": ["s2", "s1", "s3"], "depth_index": 0, "depth_A": 20,
                           "depth_band": "20-80"})
    nominal = {"slot": "0", "role": "baseline", "source": "generated", "nominal_alpha_mrad": 1, "depth_index": 0,
               "depth_A": 20}
    manifest = pd.DataFrame([
        {**nominal, "logical_id": "u1/a1/d020", "split": "test", "sim_id": "s1", "view_id": "t1"},
        {**nominal, "logical_id": "u2/a1/d020", "split": "test", "sim_id": "s2", "view_id": "t2"},
        {**nominal, "logical_id": "v1/a1/d020", "split": "validation", "sim_id": "s3", "view_id": "v1"},
        {**nominal, "slot": "1", "logical_id": "u1/a1/d020", "split": "test", "sim_id": "s1", "view_id": "x"}])
    views = pilot.pair_test_views(manifest, frames)
    assert views["frame_id"].tolist() == ["u1/a1/d020", "u2/a1/d020"] and views["view_id"].tolist() == ["t1", "t2"]
    assert (views["split"] == "test").all() and not any(c.endswith("_frame") for c in views.columns)
    with pytest.raises(ValueError, match="nominal test views"):
        pilot.pair_test_views(manifest.iloc[[0, 2, 3]], frames)
    shifted = manifest.copy()
    shifted.loc[1, "depth_A"] = 40
    with pytest.raises(ValueError, match="differ from their frozen frame"):
        pilot.pair_test_views(shifted, frames)
