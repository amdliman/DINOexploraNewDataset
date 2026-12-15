"""V2 Stage 3, bulk: the approved planning rule, the recorded decisions, the plan and scope guards, label requests and
the label fill, and the effective-angle accounting on constructed annulus cases."""

import dataclasses
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dinoexplora_pilot import a7
from dinoexplora_pilot.audit import sha256_file
from dinoexplora_pilot.config import PROJECT_ROOT, load_config
from dinoexplora_pilot.labels import LabelCache, TargetStack, compute_labels, view_key
from dinoexplora_pilot.physics import Refused
from dinoexplora_pilot.v2 import cohort, dataplan, stage03, stage03_bulk, stage03_snapshot
from dinoexplora_pilot.v2.__main__ import main

CONFIG = PROJECT_ROOT / "configs" / "pilot_v2.yaml"


def rates() -> dict:
    return {"basis": "test", "ssl_step_s": 0.39, "input_s": 0.0025, "feature_s_4blocks": 0.0005,
            "cache_bytes_per_frame_block": 393216.0, "head_update_s": 0.006, "scoring_s_per_decode": 0.02,
            "checkpoint_bytes": 5e8, "snapshot_bytes": 9e7, "export_bytes_per_frame": 7e4}


def design() -> dict:
    return {"v1_train": 21, "v1_validation": 7, "train_expansion": 42, "fresh_validation": 14, "fresh_test": 28,
            "orientation_families": 21, "orientation_extra_pools": 41}


def matrix_cfg() -> dict:
    return {"planning": {"exposures_per_family": 75, "training_families": [21, 63], "horizons": [500, 2000],
                         "objectives": ["global", "global_patch"], "views": ["poisson_only", "physical"],
                         "ssl_seeds": [0, 1], "batch": 32},
            "data_plan": {"readout": {"layers": [2], "fit_updates": 500}, "orientation": {"updates": 500}}}


# ---------------------------------------------------------------------------------------------------------------------
# Decision 2: the planning rule
# ---------------------------------------------------------------------------------------------------------------------


def test_run_matrix_adds_the_data_wait_once_per_update() -> None:
    m = dataplan.run_matrix(matrix_cfg(), design(), rates() | {"data_wait_s": 0.049}, 1.13).set_index("run")
    assert m.loc["core-f63-p63-u2000-global-physical-s1", "ssl_gpu_h"] == pytest.approx(2000 * (0.39 + 0.049) / 3600)
    assert m.loc["core-f21-p21-u500-global_patch-poisson_only-s0", "ssl_gpu_h"] == pytest.approx(
        500 * (0.39 * 1.13 + 0.049) / 3600)
    assert m.loc["orientation-f21-p62-u500-global_patch-physical-s0", "ssl_gpu_h"] == pytest.approx(
        500 * (0.39 * 1.13 + 0.049) / 3600)
    # 20,000 global and 21,000 patch updates over the matrix.
    updates = m.groupby("objective")["updates"].sum()
    assert (updates["global"], updates["global_patch"]) == (20000, 21000)
    assert m["ssl_gpu_h"].sum() == pytest.approx((20000 * 0.39 + 21000 * 0.39 * 1.13 + 41000 * 0.049) / 3600)


def test_run_matrix_without_a_wait_is_unchanged() -> None:
    m = dataplan.run_matrix(matrix_cfg(), design(), rates(), 1.3)
    assert (m["ssl_gpu_h"] == m["updates"] * 0.39 * m["patch_factor"] / 3600).all()


def test_config_records_the_decisions() -> None:
    cfg = load_config(CONFIG)
    a = cfg["planning"]["assumptions"]
    assert (a["patch_cost_factor"], a["ssl_step_s"], a["data_wait_s"]) == (1.13, 0.39, 0.049)
    loader = cfg["planning"]["loader"]
    assert (loader["workers_63_families"], loader["workers_21_families"]) == (12, 8)
    assert loader["cache_bytes_per_worker"] == 2_500_000_000
    assert cfg["cohort"]["version"] == "v2-cohort-v1" and cfg["cohort_v2"]["version"] == "v2-cohort-v2"
    b = cfg["data_plan"]["bulk"]
    assert b["accepted_shortfall"] == {"mp-1027278": ["2,2,1"]} and b["subset"] is None
    assert Path(b["plan_verified"]).name == "verified_login24_20261206T214222Z"


def test_planning_run_matrix_total() -> None:
    cfg = load_config(CONFIG)
    if not Path(cfg["data_plan"]["stage0_verified"]).is_dir():
        pytest.skip("verified Stage 0 evidence not on this file system")
    a = cfg["planning"]["assumptions"]
    historical = dataplan.evidence_rates(cfg)
    planning = dataplan.planning_rates(cfg, historical)
    assert historical["ssl_step_s"] == pytest.approx(0.365, abs=0.001) and "data_wait_s" not in historical
    assert (planning["ssl_step_s"], planning["data_wait_s"]) == (0.39, 0.049)
    m = dataplan.run_matrix(cfg, design(), planning, a["patch_cost_factor"])
    assert m["total_gpu_h"].sum() == pytest.approx(5.64, abs=0.01)


def test_budget_subtracts_the_wait_only_for_reused_updates() -> None:
    cfg = load_config(CONFIG)
    measured = dict.fromkeys(("label_s", "feature_s", "input_s", "head_update_s", "scoring_s", "checkpoint_bytes",
                              "snapshot_bytes", "export_bytes_per_frame"), 0.0)
    measured.update(ssl_step_s=0.365, generation={"potential_s": 2.0, "stack_s": 0.5, "stack_bytes": 1.0})
    budgets = cohort.stage_budgets(cfg, measured, design())
    hours = budgets.loc[budgets["item"].str.startswith("21 families / 500 updates"), "quantity"].item()
    assert hours == pytest.approx(4 * 500 * (0.39 * 1.13 + 0.049) / 3600)  # four global runs reused
    hours = budgets.loc[budgets["item"].str.startswith("63 families / 500 updates"), "quantity"].item()
    assert hours == pytest.approx(4 * 500 * (0.39 + 0.049 + 0.39 * 1.13 + 0.049) / 3600)


# ---------------------------------------------------------------------------------------------------------------------
# Effective-angle accounting
# ---------------------------------------------------------------------------------------------------------------------


def test_constructed_annulus_is_detected_at_every_alpha() -> None:
    t = stage03_bulk.constructed_annulus()
    assert t["detected"].all() and (t["lost"] == 1).all() and (t["gained"] == 0).all()
    inside = (t["planted_radius_px"] > t["beam_radius_nominal_px"]) & (
        t["planted_radius_px"] <= t["beam_radius_effective_px"])
    assert inside.all()


def test_center_outside_the_annulus_changes_nothing() -> None:
    # V1's 4 mrad offset (r = 11.3 px) lies outside the 2 mrad annulus: kept at both angles.
    t = stage03_bulk.constructed_annulus(((2, (8, 8)),))
    row = t.iloc[0]
    assert (row["annulus_candidates"], row["lost"], row["gained"]) == (0, 0, 0)
    assert row["passed"] and not row["detected"] and row["annulus_gap_px"] > 0


def test_unexplained_change_fails() -> None:
    # The annulus holds a candidate but the effective-angle labels keep it: the accounting must refuse.
    alpha, (dr, dc) = stage03_bulk.ANNULUS_OFFSETS[2]
    grid_r, grid_c = np.mgrid[0:256, 0:256]
    plane = np.exp(-((grid_r - 128 - dr) ** 2 + (grid_c - 128 - dc) ** 2) / 2.0).astype(np.float32)
    stack = TargetStack("p", "t", plane[:, :, None], np.array([0]), a7.EXPECTED_Q, a7.EXPECTED_Q)
    view = {"path": "p", "targets_sha256": "t", "view_id": "v", "uuid": "u", "pool_kind": "zone", "depth_index": 0,
            "depth_A": 0, "semiangle_effective_mrad": 1.05 * alpha, "energy_kev": a7.ENERGY_KV}
    nominal = compute_labels(plane, a7.EXPECTED_Q, a7.EXPECTED_Q, view_key(view, float(alpha)))

    def labels_of(v: dict, alpha_eff: float | None) -> object:
        own = compute_labels(plane, a7.EXPECTED_Q, a7.EXPECTED_Q, view_key(v, alpha_eff))
        return own if alpha_eff is not None else dataclasses.replace(own, peaks=nominal.peaks)

    t = stage03.eligibility_table(stage03.eligibility_rows(stack, [view], alpha, labels_of))
    assert t.loc[0, "annulus_candidates"] == 1 and t.loc[0, "lost"] == 0 and not t.loc[0, "passed"]


def test_annulus_summary_counts() -> None:
    e = pd.DataFrame({"nominal_alpha_mrad": [1, 1, 4], "annulus_candidates": [0, 0, 2], "lost": [0, 0, 2],
                      "gained": [0, 0, 0], "beam_radius_nominal_px": [3.0, 3.0, 11.16],
                      "beam_radius_effective_px": [3.13, 3.13, 11.67], "annulus_gap_px": [0.5, 1.0, 0.0],
                      "modified": [0, 1, 0], "passed": [True, False, True]})
    s = stage03_bulk.annulus_summary(e).set_index("nominal_alpha_mrad")
    assert s.loc["all", "annulus_candidates"] == 2 and s.loc["all", "frames_changed"] == 2
    assert s.loc["all", "changed_labels"] == 3 and s.loc["4", "changed_labels"] == 2
    assert s.loc["1", "nearest_gap_px"] == 0.5 and s.loc["4", "annulus_width_px_median"] == pytest.approx(0.51)


# ---------------------------------------------------------------------------------------------------------------------
# Labels
# ---------------------------------------------------------------------------------------------------------------------


def toy_manifest(depths: tuple[int, ...] = (60, 260)) -> pd.DataFrame:
    rows = []
    for uuid, split, scope, roles in (("u-train", "train", "training_expansion", stage03.QUARTET),
                                      ("u-val", "fresh_validation", "fresh_validation", (("0", "baseline"),))):
        for slot, role in roles:
            for alpha in (1, 2):
                for t, depth in enumerate(depths):
                    rows.append({"uuid": uuid, "split": split, "scope": scope, "slot": slot, "role": role,
                                 "nominal_alpha_mrad": alpha,
                                 "semiangle_effective_mrad": alpha * (1.05 if role == "alpha105_E" else 1.0),
                                 "depth_A": depth, "depth_index": t, "energy_kev": 300.0,
                                 "path": f"{uuid}-{role}-{alpha}.h5", "targets_sha256": f"{uuid}-{slot}-{alpha}",
                                 "view_id": f"{uuid}/{role}/a{alpha}/d{depth}"})
    return pd.DataFrame(rows)


def test_label_requests() -> None:
    r = stage03_bulk.label_requests(toy_manifest(), [60])
    own = r[r["alpha_eff"].isna()]
    assert set(own["role"]) == {"baseline"} and len(own) == 2 * 2 * 2        # two pools, two alphas, two depths
    changed = r[r["alpha_eff"].notna()]
    assert set(changed["uuid"]) == {"u-train"} and set(changed["depth_A"]) == {60}
    assert (changed["alpha_eff"] == changed["nominal_alpha_mrad"]).all() and len(changed) == 3 * 2


def test_fill_labels_stores_each_record_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    grid_r, grid_c = np.mgrid[0:256, 0:256]
    plane = np.exp(-((grid_r - 150) ** 2 + (grid_c - 140) ** 2) / 2.0).astype(np.float32)
    pots = np.repeat(plane[:, :, None], 2, axis=2)

    def fake_stack(view: dict) -> TargetStack:
        return TargetStack(view["path"], view["targets_sha256"], pots, np.array([60, 260]), a7.EXPECTED_Q,
                           a7.EXPECTED_Q)

    monkeypatch.setattr(stage03_bulk, "read_target_stack", fake_stack)
    requests = stage03_bulk.label_requests(toy_manifest(), [60])
    requests = pd.concat([requests, requests.iloc[:1]], ignore_index=True)   # a repeated key is computed once
    cache_file = tmp_path / "a7.sqlite3"
    first = stage03_bulk.fill_labels(requests, cache_file, workers=1)
    keys = {view_key(v, None if pd.isna(v["alpha_eff"]) else v["alpha_eff"]) for v in requests.to_dict("records")}
    assert first["computed"] == first["stored"] == len(keys) == len(requests) - 1
    assert stage03_bulk.fill_labels(requests, cache_file, workers=1)["computed"] == 0
    with LabelCache.open(cache_file) as cache:
        assert all(len(cache.get(k).peaks) == 1 for k in keys)


def test_run_tasks_in_worker_processes_keeps_order_and_environment() -> None:
    before = {name: os.environ.get(name) for name in stage03_bulk.THREAD_VARS}
    assert list(stage03_bulk.run_tasks(math.sqrt, [1.0, 4.0, 9.0, 16.0], 2)) == [1.0, 2.0, 3.0, 4.0]
    assert {name: os.environ.get(name) for name in stage03_bulk.THREAD_VARS} == before
    assert list(stage03_bulk.run_tasks(math.sqrt, [4.0], 8)) == [2.0]


# ---------------------------------------------------------------------------------------------------------------------
# Plan and scope guards
# ---------------------------------------------------------------------------------------------------------------------


def toy_plan(tmp_path: Path) -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Families of each role, one orientation parent with two selected zone axes and its verified plan files."""
    families = pd.DataFrame({"family_id": ["f-exp", "f-val", "f-v1a", "f-v1b", "f-test"],
                             "role": ["train_expansion", "fresh_validation", "v1_train", "v1_train", "fresh_test"],
                             "representative": ["u-exp", "u-val", "p-a", "p-b", "u-test"],
                             "stratum": ["cubic"] * 5})
    parents = pd.DataFrame({"family_id": ["f-v1a", "f-v1b"], "parent_uuid": ["p-a", "p-b"], "mat_id": ["mp-a", "mp-b"],
                            "parent_xyz_sha256": ["x", "y"], "cell_sha256": ["c", "d"], "parent_reproduced": True,
                            "selected": [2, 1], "wanted": 2, "shortfall": [0, 1]})
    candidates = pd.DataFrame({"parent_uuid": ["p-a", "p-a", "p-a", "p-b"],
                               "orientation_uuid": ["z-a1", "z-skip", "z-a2", "z-b1"],
                               "uvw": ["1,0,0", "1,1,1", "1,1,0", "2,2,1"], "rank": ["01", "02", "03", "04"],
                               "family_id": ["f-v1a", "f-v1a", "f-v1a", "f-v1b"],
                               "status": ["selected", "same orientation", "selected", "selected"],
                               "angle_to_parent_deg": [90.0, 0.0, 45.0, 10.0]})
    matched = pd.DataFrame({"scope": ["train_expansion", "fresh_validation", "fresh_test"],
                            "family_id": ["f-exp", "f-val", "f-test"], "uuid": ["u-exp", "u-val", "u-test"],
                            "available": True})
    for name, table in (("orientation_parents", parents), ("orientation_candidates", candidates),
                        ("matched_views", matched)):
        table.to_csv(tmp_path / f"{name}.csv", index=False)
    cfg = {"data_plan": {"bulk": {"plan_verified": str(tmp_path), "accepted_shortfall": {"mp-b": ["2,2,1"]},
                                  "version": "v2-bulk-test"},
                         "orientation": {"extra_orientations": 2}}}
    return cfg, families, parents, candidates


def test_bulk_pools_follow_the_plan(tmp_path: Path) -> None:
    cfg, families, parents, candidates = toy_plan(tmp_path)
    pools = stage03_bulk.bulk_pools(families, parents, candidates)
    assert pools["scope"].tolist() == ["training_expansion", "orientation_extra", "orientation_extra",
                                       "orientation_extra", "fresh_validation"]
    assert pools.loc[pools["kind"] == "zone", "uuid"].tolist() == ["z-a1", "z-a2", "z-b1"]
    assert set(pools["split"]) == {"train", "fresh_validation"} and "u-test" not in set(pools["uuid"])
    plan = stage03_bulk.check_plan(cfg, parents, candidates, pools)
    assert plan["accepted_shortfall"] == {"mp-b": ["2,2,1"]} and plan["zone_axes_selected"] == 3
    assert stage03_bulk.select_subset(pools, ["z-b1"])["uuid"].tolist() == ["z-b1"]
    with pytest.raises(Refused, match="not in the bulk plan"):
        stage03_bulk.select_subset(pools, ["u-test"])


def test_check_plan_refuses_departures(tmp_path: Path) -> None:
    cfg, families, parents, candidates = toy_plan(tmp_path)
    pools = stage03_bulk.bulk_pools(families, parents, candidates)
    with pytest.raises(Refused, match="not the accepted"):
        stage03_bulk.check_plan({"data_plan": {"bulk": cfg["data_plan"]["bulk"] | {"accepted_shortfall": {}}}},
                                parents, candidates, pools)
    moved = candidates.assign(status=["selected", "selected", "same orientation", "selected"])
    with pytest.raises(Refused, match="orientation candidates differ"):
        stage03_bulk.check_plan(cfg, parents, moved, stage03_bulk.bulk_pools(families, parents, moved))
    with pytest.raises(Refused, match="training_expansion pools differ"):
        stage03_bulk.check_plan(cfg, parents, candidates, pools[pools["scope"] != "training_expansion"])
    with pytest.raises(Refused, match="role is not their scope"):
        stage03_bulk.check_plan(cfg, parents, candidates, pools.assign(role="v1_train"))


def toy_bulk_manifest(pools: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for p in pools.itertuples():
        rows += [{"uuid": p.uuid, "scope": p.scope, "split": p.split, "family_id": p.family_id,
                  "parent_uuid": p.parent_uuid, "uvw": p.uvw, "bulk_version": "v2-bulk-test", "view": i}
                 for i in range(375 if p.scope != "fresh_validation" else 75)]
    return pd.DataFrame(rows)


def test_scope_checks_and_orientation_experiment(tmp_path: Path) -> None:
    cfg, families, parents, candidates = toy_plan(tmp_path)
    pools = stage03_bulk.bulk_pools(families, parents, candidates)
    manifest = toy_bulk_manifest(pools)
    v1_train = pd.DataFrame({"uuid": np.repeat(["p-a", "p-b"], 375)})
    verified_parents = pd.read_csv(tmp_path / "orientation_parents.csv", keep_default_na=False, dtype=str)
    experiment = stage03_bulk.orientation_pools(verified_parents, manifest, v1_train)
    assert experiment.groupby("mat_id").size().to_dict() == {"mp-a": 3, "mp-b": 2}
    checks = stage03_bulk.scope_checks(cfg, manifest, families, experiment)
    assert checks["passed"].all(), checks.loc[~checks["passed"], "check"].tolist()
    # A fresh-test family in the manifest, or a zone axis missing from the experiment, fails.
    sealed = pd.concat([manifest, manifest.iloc[:1].assign(uuid="u-test", family_id="f-test")], ignore_index=True)
    failed = stage03_bulk.scope_checks(cfg, sealed, families, experiment).set_index("check")["passed"]
    assert not failed[[c for c in failed.index if c.startswith("fresh test reserved")]].any()
    short = experiment[experiment["uuid"] != "z-a2"]
    failed = stage03_bulk.scope_checks(cfg, manifest, families, short).set_index("check")["passed"]
    assert not failed[[c for c in failed.index if c.startswith("orientation experiment")]].any()
    wrong_parent = manifest.copy()
    wrong_parent.loc[wrong_parent["uuid"] == "z-a2", "parent_uuid"] = "p-b"
    assert not stage03_bulk.scope_checks(cfg, wrong_parent, families, experiment).iloc[0]["passed"]


def test_cli_routes_the_bulk_scope(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = []
    monkeypatch.setattr(stage03_bulk, "run_generate_bulk",
                        lambda config, backend: calls.append(("generate", backend)) or {"checks": {"g": "PASS"}})
    monkeypatch.setattr(stage03_bulk, "run_prepare_bulk",
                        lambda config: calls.append(("prepare", None)) or {"checks": {"V2-03B": "FAIL"}})
    assert main(["generate", "--scope", "bulk", "--backend", "cpu"]) == 0
    assert main(["prepare_probes", "--scope", "bulk"]) == 1
    assert calls == [("generate", "cpu"), ("prepare", None)]


def test_effective_angle_requires_all_depths_before_labelling() -> None:
    manifest = toy_manifest().assign(candidate_id=lambda t: t["path"])
    with pytest.raises(Refused, match="incomplete effective-angle stack"):
        stage03_bulk.parallel_eligibility(manifest, 1)


@pytest.fixture
def snapshot_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple:
    roots = stage03_snapshot.V2Roots(tmp_path / "reports", tmp_path / "runs", tmp_path / "data", ())
    cfg = {"v2": {"roots": {k: str(getattr(roots, k)) for k in ("reports", "runs", "data")}},
           "v1": {"read_only": []}, "data_plan": {"bulk": {"version": "v2-bulk-v1"}}}
    monkeypatch.setattr(stage03_snapshot, "load_v2_config", lambda _: cfg)
    config = tmp_path / "config.yaml"
    config.write_text("fixture configuration\n")
    out = roots.stage_dir(3) / "bulk"
    out.mkdir(parents=True)
    marker = out.parent / ".start"
    marker.touch()
    os.utime(marker, (10, 10))
    log = out.parent / "v2-stage03-bulk_27.out"
    log.write_text("fixture log\n")
    for name in ("checks.csv", "bulk_pools.csv", "bulk_stacks.csv", "bulk_structures.csv", "quartet_examples.npz",
                 "v2_stage03_bulk_check.executed.ipynb", "annulus_summary.csv"):
        (out / name).write_text("fixture\n")
    data = roots.data / "bulk/v2-bulk-v1"
    data.mkdir(parents=True)
    manifest = data / "manifest.parquet"
    manifest.write_bytes(b"manifest")
    gen = {"slurm_job_id": "27", "config": {"sha256": sha256_file(config)}, "bulk_version": "v2-bulk-v1",
           "manifest": {"path": str(manifest), "sha256": sha256_file(manifest)}, "structures": []}
    for folder in (data, out):
        (folder / "generate.json").write_text(json.dumps(gen))
    labels = roots.data / "labels/bulk/v2-bulk-v1"
    labels.mkdir(parents=True)
    fingerprints = {}
    for key, name in [("frames_csv", "frames.csv"), ("validation_frames_csv", "validation_frames.csv"),
                      ("target_weight", "target_weight.json")]:
        path = labels / name
        path.write_text(name)
        os.utime(path, (1, 1))  # A write-once file validated during a retry.
        path.chmod(0o444)
        fingerprints[key] = {"path": str(path), "sha256": sha256_file(path)}
    bulk = {"slurm_job_id": "27", "manifest": gen["manifest"], "target_fingerprints": fingerprints,
            "tables": {"annulus_summary": sha256_file(out / "annulus_summary.csv")}}
    (out / "stage.json").write_text(json.dumps({"bulk": bulk, "checks": [{"id": "V2-03B", "evidence": []}]}))
    return config, "27", marker, log


def test_snapshot_is_complete_read_only_and_never_merged(snapshot_inputs: tuple) -> None:
    job = stage03_snapshot.snapshot(*snapshot_inputs)
    checksums = (job / "SHA256SUMS").read_text().splitlines()
    expected = {str(p.relative_to(job)): sha256_file(p) for p in job.rglob("*")
                if p.is_file() and p.name != "SHA256SUMS"}
    assert {p.removeprefix("./"): digest for digest, p in (line.split("  ", 1) for line in checksums)} == expected
    assert "data/frames.csv" in expected and "bulk/annulus_summary.csv" in expected and "data/pilot_v2.yaml" in expected
    assert all(p.stat().st_mode & 0o222 == 0 for p in [job, *job.rglob("*")])
    with pytest.raises(FileExistsError, match="already exists"):
        stage03_snapshot.snapshot(*snapshot_inputs)


@pytest.mark.parametrize("problem", ["stale report", "stale manifest", "wrong fingerprint", "wrong job", "redirect"])
def test_snapshot_refuses_stale_evidence_before_publication(snapshot_inputs: tuple, problem: str) -> None:
    config, _, marker, _ = snapshot_inputs
    out = marker.parent / "bulk"
    match = "stale file"
    if problem == "stale report":
        (out / "leftover.csv").touch()
        match = "unexpected report files"
    elif problem == "stale manifest":
        os.utime(config.parent / "data/bulk/v2-bulk-v1/manifest.parquet", (1, 1))
    elif problem == "wrong fingerprint":
        path = config.parent / "data/labels/bulk/v2-bulk-v1/frames.csv"
        path.chmod(0o644)
        path.write_text("other run")
        path.chmod(0o444)
        match = "content differs"
    elif problem == "wrong job":
        record = out / "stage.json"
        stage = json.loads(record.read_text())
        stage["bulk"]["slurm_job_id"] = "26"
        record.write_text(json.dumps(stage))
        match = "different run"
    else:
        (out / "alias.csv").symlink_to(config)
        match = "symlink"
    with pytest.raises(ValueError, match=match):
        stage03_snapshot.snapshot(*snapshot_inputs)
    assert not (marker.parent / "job_27").exists()
