"""Stage 5 production design, recovery protection, paired selection and tied-score resampling."""

import copy
import json
from pathlib import Path

import nbformat
import numpy as np
import pandas as pd
import pytest
import torch
import yaml

from dinoexplora_pilot.v2 import stage05
from dinoexplora_pilot.v2 import stage05_results as stats
from dinoexplora_pilot.v2 import stage05_verify as independent
from dinoexplora_pilot.v2.cohort import v1_config
from dinoexplora_pilot.v2.common import V2Roots, fingerprint, load_v2_config
from dinoexplora_pilot.v2.stage05 import directory, lock
from dinoexplora_pilot.v2.stage05_plan import archived_steps, design, v1_reuse
from dinoexplora_pilot.v2.stage05_snapshot import snapshot
from dinoexplora_pilot.v2.stage05_train import Trajectory


@pytest.fixture(scope="module")
def production():
    cfg = load_v2_config()
    v1 = v1_config(cfg)
    return cfg, v1, design(cfg, v1)


def test_first_cell_and_remaining_design(production):
    cfg, v1, (m, selected, data, ident, _) = production
    assert len(selected) == 8 and len(m) == 34 and selected.total_gpu_h.sum() == pytest.approx(0.571404099446204)
    assert m.total_gpu_h.sum() == pytest.approx(5.642095065983218)
    assert selected.groupby(["views", "objective"]).seed.apply(set).to_list() == [{0, 1}] * 4
    assert set(data.split) == {"train"} and len(data) == 7875 and data.family_id.nunique() == 21
    assert ident["selection_candidates"] == [250, 500]
    for fam, horizon, experiment, pools in ((63, 2000, "core", 63), (21, 500, "orientation", 62)):
        _, rows, data, ident, _ = design(cfg, v1, fam, horizon, experiment=experiment)
        assert set(data.split) == {"train"} and data.family_id.nunique() == fam and data.uuid.nunique() == pools
        assert rows.exposures.iloc[0] == pools * 75
        if pools == 62:
            assert data.query("mat_id == 'mp-1027278'").uuid.nunique() == 2
        else:
            assert ident["selection_candidates"] == [1000, 2000] and rows.updates_per_epoch.iloc[0] == 148


def test_archive_requires_both_snapshot_pins_and_complete_training_identity(production, tmp_path):
    cfg, v1, (_, rows, data, plan, _) = production
    roots = V2Roots(tmp_path / "reports", tmp_path / "runs", tmp_path / "data", ())
    row = next(rows.query("objective == 'global'").itertuples(index=False))
    # Assemble production metadata on the CPU. No model or CUDA context is constructed.
    t = Trajectory(cfg, v1, row, plan, data, torch.device("cuda"), roots, roots.runs / "fixture")
    snaps, _ = v1_reuse(cfg, v1, data, row, t.identity)
    assert set(snaps) == {250, 500} and len(archived_steps(cfg, row, t.sampler, t.schedules)) == 500
    wrong, why = v1_reuse(cfg, v1, data, row, t.identity | {"schedules_sha256": "changed"})
    assert not wrong and "ineligible" in why
    with pytest.raises(ValueError, match="incompatible"):
        t.restore({"training_sha256": "different"})
    assert not roots.runs.exists()


def test_single_writer_and_run_routing(tmp_path):
    roots = V2Roots(tmp_path / "reports", tmp_path / "runs", tmp_path / "data", ())
    path = directory(roots, "stage05-good")
    with lock(roots, path), pytest.raises(RuntimeError, match="active"), lock(roots, path):
        pass
    for bad in ("../stage_02", "stage05-x/../x", "stage05-baselines"):
        with pytest.raises(ValueError):
            directory(roots, bad)


@pytest.mark.parametrize("families,launcher", [(21, "v2_stage05_compare_long"), (63, "v2_stage05_compare_63_long")])
def test_long_resume_after_committed_diagnostic(tmp_path, monkeypatch, families, launcher):
    cfg = load_v2_config()
    cfg["compare"]["cpu_smoke"] = True
    cfg["probe"]["subset"] = {"alphas": [1], "depths": [80]}
    cfg["v2"]["roots"].update(runs=str(tmp_path / "runs"), reports=str(tmp_path / "reports"))
    config = tmp_path / "cpu.yaml"
    config.write_text(yaml.safe_dump(cfg))
    name = "stage05-long-recovery"
    root = tmp_path / "runs" / name
    original = stage05.probe.evaluate

    def interrupt(run, start, folder, snap, protocol, plan, key, u, emit, job):
        if u == 2:
            raise InterruptedError("after committed diagnostic")
        return original(run, start, folder, snap, protocol, plan, key, u, emit, job)

    with monkeypatch.context() as patch:
        patch.setattr(stage05.probe, "evaluate", interrupt)
        with pytest.raises(InterruptedError):
            stage05.run_compare(config, "compare", name, families=families, updates=2000, job="interrupted")
    latest = next(root.glob("training/*/latest.json"))
    pointer = latest.read_bytes()
    assert json.loads(pointer)["update_index"] == 2
    if families == 63:
        assert json.loads(pointer)["next_batch"] == 2
    with pytest.raises(ValueError, match="identical"):
        stage05.run_compare(config, "resume", name, families=families, updates=500, job="wrong-horizon")
    assert latest.read_bytes() == pointer
    result = stage05.run_compare(config, "resume", name, families=families, updates=2000, job="505")
    assert result["state"] == "complete" and result["scored"] == 5
    plan = json.loads((root / "plan.json").read_text())
    assert plan["registered_horizon"] == 2000 and plan["selection_candidates"] == [4, 8]
    choices = pd.read_csv(root / "assessment/validation_choices.csv")
    assert choices["update"].tolist() == [1, 2, 4, 8] and choices.candidate.tolist() == [False, False, True, True]
    assert next(root.glob("attempts/interrupted-*/failure.json")).is_file()
    spool = tmp_path / "slurm_script"
    spool.write_bytes(Path(f"slurm/{launcher}.sbatch").read_bytes() + b"# CPU snapshot provenance check\n")
    assert snapshot(config, name, "505", launcher=spool) == 0
    published = tmp_path / "reports/stage_05/job_505"
    record = json.loads((published / "snapshot.json").read_text())["launcher"]
    assert (published / record["file"]).read_bytes() == spool.read_bytes()
    assert independent.digest(spool) == record["sha256"]


def test_restore_prefix_of_full_2000_schedule(production, tmp_path):
    """Real CPU optimizer steps with a short input list and the full 2,000-update schedule."""
    cfg, v1, _ = production
    cfg, v1 = copy.deepcopy(cfg), copy.deepcopy(v1)
    _, rows, data, plan, _ = design(cfg, v1, updates=2000)
    cfg["v2"]["roots"].update(runs=str(tmp_path / "runs"), reports=str(tmp_path / "reports"))
    cfg["probe"]["subset"] = {"alphas": [1], "depths": [80]}
    fixture, data, plan = stage05.small_fixture(cfg, v1, rows, data, plan)
    row = next(rows.query("objective == 'global' and views == 'physical' and seed == 1").itertuples(index=False))
    row = row._replace(batch=4, updates_per_epoch=2, tail=2)
    plan.update(cell=[row.run], horizon=2000, selection_candidates=[1000, 2000])
    roots = V2Roots(tmp_path / "reports", tmp_path / "runs", tmp_path / "data", ())
    assert fixture["updates"].iloc[0] < row.updates

    def trajectory(r):
        return Trajectory(cfg, v1, r, plan, data, torch.device("cpu"), roots, roots.runs)

    def progress(*args, **kwargs):
        pass

    start = trajectory(row)
    start.train_to(1, progress, "first")
    pointer = start.paths.latest.read_bytes()
    assert json.loads(pointer)["total_updates"] == 2000
    with pytest.raises(ValueError, match="incompatible"):
        trajectory(row._replace(updates=500)).restore(json.loads(pointer))
    assert start.paths.latest.read_bytes() == pointer
    resumed = trajectory(row)
    resumed.train_to(3, progress, "second")
    assert independent.load(resumed.paths.latest)["update_index"] == 3
    log = stage05.committed_steps(resumed)
    for key, schedule in resumed.schedules.items():
        assert len(schedule) == 2000
        np.testing.assert_array_equal(log[key], schedule[:3])
    witness = pd.read_csv(resumed.paths.restart)
    assert len(witness) == 2 and witness.passed.all()


def test_paired_bootstrap_interaction_selection_and_threshold():
    rows, draws = [], {}
    rng = np.random.default_rng(123)
    n = 2001
    base = np.r_[0.15, rng.normal(0.15, 0.02, n - 1)]

    def add(run, u, objective, views, seed, scores, f1):
        rows.append(
            {
                "run": run,
                "update": u,
                "objective": objective,
                "views": views,
                "seed": seed,
                "control": "head",
                "ap": scores[0],
                "f1": f1,
            }
        )
        draws[(run, u)] = {f"{k}_head": scores for k in stats.METRICS}

    add("pretrained", 0, "pretrained", "common", -1, base, 0.25)
    for i, (objective, view) in enumerate([stats.PP, stats.NP, stats.PG, stats.NG]):
        for seed in (0, 1):
            run = f"{objective}-{view}-{seed}"
            offset = [0.02, 0.004, -0.003, 0.002][i] + seed * 0.0001
            for u in (250, 500, 1000, 2000):
                # The long schedule's early diagnostic is best. Selection still has equal late opportunities.
                scores = base + offset + (0.05 if u == 250 else 0)
                add(run, u, objective, view, seed, scores, 0.26 if u == 2000 and seed else 0.25)
    curves = pd.DataFrame(rows)
    ranking = stats.choices(curves, [1000, 2000])
    assert set(ranking[ranking.selected & (ranking.seed == 0)]["update"]) == {1000}
    assert set(ranking[ranking.selected & (ranking.seed == 1)]["update"]) == {2000}
    out = stats.comparisons(curves, ranking, draws, [250, 500, 1000, 2000], 0.01)
    table = out.query("comparison == 'fixed_500' and metric == 'ap'").set_index("contrast")
    assert len(table) == 8
    for name, point in (
        ("physical patch minus pretrained", 0.02005),
        ("physical patch minus Poisson patch", 0.016),
        ("difference of patch effects (physical minus Poisson)", 0.021),
    ):
        np.testing.assert_allclose(table.loc[name, ["point", "low_95", "high_95"]].to_numpy(float), point)
        assert table.loc[name, "relative_to_gain"] == "above"
    assert table.loc["physical global minus pretrained", "relative_to_zero"] == "below"
    assert len(out[out.comparison == "same_long_trajectory"]) == 4 * 3
    assert stats.interval_side(-0.01, 0.02, 0.01) == "includes" and stats.interval_side(0, 0.02, 0) == "includes"


def test_independent_reconstruction_on_stage2_saved_exports():
    cfg = load_v2_config()
    path = (
        Path(cfg["data_plan"]["stage2_verified"]) / "design/exports/model=pretrained_affine_b02_e020/split=validation"
    )
    frames = pd.read_parquet(path / "frames.parquet")
    family = frames.set_index("frame_id").family_id
    f = sorted(family.unique())
    w = np.vstack([np.ones(7), np.eye(7), [2, 0, 1, 0, 3, 1, 0]])
    scores, counts = independent.raw_scores(path, f, family, w)
    assert scores["ap"][0] == pytest.approx(0.10931151035965064, abs=1e-12)
    assert scores["p_at_k"][0] == pytest.approx(0.3607047619047619)
    assert scores["f1"][0] == pytest.approx(2 * counts[0] / (2 * counts[0] + counts[1] + counts[2]))


@pytest.mark.parametrize("families", [21, 63])
def test_registered_long_schedules_and_independent_duration_contrasts(production, tmp_path, families):
    cfg, v1, _ = production
    _, rows, data, plan, _ = design(cfg, v1, families=families, updates=2000)
    assert len(rows) == 8 and set(rows.milestones) == {"250,500,1000,2000"}
    assert rows.groupby(["objective", "views"]).seed.apply(set).tolist() == [{0, 1}] * 4
    assert plan["selection_candidates"] == [1000, 2000]
    assert data.family_id.nunique() == families and data.logical_id.nunique() == families * 75
    if families == 63:
        assert plan["short_schedule"]["job"] == "62879096" and plan["cohort_reference"]["job"] == "62840463"
        assert plan["main_fixed_update"] == 2000 and plan["objective"] == "both"
    roots = V2Roots(tmp_path / "reports", tmp_path / "runs", tmp_path / "data", ())
    sealed = Path(plan["short_schedule"]["snapshot"])
    frames = pd.read_csv(sealed / "probe_frames.csv")
    with np.load(sealed / "family_weights.npz") as stored:
        dev_families, weights = stored["families"].tolist(), stored["weights"]
    short_keys, draws = stats.reference_endpoints(plan, rows, frames, dev_families, weights)
    with pytest.raises(ValueError, match="family draws"):
        stats.reference_endpoints(plan, rows, frames, dev_families, weights[::-1])
    inits, logs, effective = {}, {}, {}
    for r in rows.itertuples(index=False):
        t = Trajectory(cfg, v1, r, plan, data, torch.device("cuda"), roots, roots.runs)
        effective[r.run] = t.identity
        assert t.identity["initial_weights"] == v1["backbone"]["weights_sha256"]
        assert all(len(s) == 2000 for s in t.schedules.values()) and not v1_reuse(cfg, v1, data, r, t.identity)[0]
        if families == 63:
            assert (t.workers, t.cache_bytes, r.batch, t.sampler.updates_per_epoch, r.tail) == (
                12,
                2500000000,
                32,
                148,
                21,
            )
            for u, epoch, batch in [(500, 3, 56), (1000, 6, 112), (2000, 13, 76)]:
                assert divmod(u, 148) == (epoch, batch)
                assert t.sampler.items(u).logical_id.tolist() == t.sampler.order(epoch)[batch * 32 : (batch + 1) * 32]
        short_run, _ = short_keys[r.objective, r.views, r.seed]
        folder = sealed / "training" / short_run
        inits[r.run] = independent.load(folder / "initial.json")
        # Fixture for the first 500 paired data visits. Only the optimizer clock is replaced.
        logs[r.run] = pd.concat([pd.read_csv(p) for p in sorted((folder / "logs").glob("*.csv"))], ignore_index=True)
        assert not np.array_equal(logs[r.run].lr, t.schedules["lr"][:500])
        logs[r.run]["lr"] = t.schedules["lr"][:500]
    short_by_arm, store = independent.reference_scores(plan, frames, dev_families, weights, effective, logs, inits)
    assert set(store) == set(draws) and len(store) == 8
    cohort_keys, cohort_by_arm = {}, {}
    if families == 63:
        cohort_keys, cross_draws = stats.reference_endpoints(
            plan, rows, frames, dev_families, weights, "cohort_reference"
        )
        cohort_by_arm, cross_scores = independent.reference_scores(
            plan, frames, dev_families, weights, effective, logs, inits, "cohort_reference"
        )
        assert set(cross_draws) == set(cross_scores) and len(cross_scores) == 32
        assert set(cross_draws).isdisjoint(draws)
        draws.update(cross_draws)
        store.update(cross_scores)
    for key, d in store.items():
        for m, array in d.items():
            np.testing.assert_allclose(draws[key][m + "_head"], array, atol=1e-10, rtol=0)

    # The sealed references are scientific evidence. The current job's endpoints are fixture data.
    rng = np.random.default_rng(15)
    curves = []
    for i, r in enumerate(rows.itertuples(index=False)):
        ref = short_keys[r.objective, r.views, r.seed]
        for u in (250, 500, 1000, 2000):
            key = (r.run, u)
            delta = (1 + i) * u * 1e-6 * rng.uniform(0.5, 1.5, len(weights))
            draws[key] = {m: v + delta for m, v in draws[ref].items()}
            store[key] = {m: v + delta for m, v in store[ref].items()}
            curves.append(
                {
                    "run": r.run,
                    "update": u,
                    "objective": r.objective,
                    "views": r.views,
                    "seed": r.seed,
                    "control": "head",
                    "ap": store[key]["ap"][0],
                    "f1": store[key]["f1"][0],
                }
            )
    bkey = ("pretrained", 0)
    with np.load(sealed / "milestones/pretrained/u000000/draws.npz") as baseline:
        draws[bkey] = dict(baseline)
        store[bkey] = {m: baseline[m + "_head"] for m in stats.METRICS}
    curves = pd.DataFrame(curves)
    choices = stats.choices(curves, plan["selection_candidates"])
    winners = choices[choices.selected]
    paired = stats.comparisons(curves, choices, draws, [250, 500, 1000, 2000], 0.01, short_keys, cohort_keys)
    assert len(paired) == (216 if families == 63 else 144)

    def audit(table):
        independent.verify_contrasts(table, effective, winners, store, short_by_arm, 0.01, 2000, cohort_by_arm)

    audit(paired)
    if families == 63:
        cross = paired[paired.contrast.str.startswith("63 minus 21 families")]
        assert set(cross.comparison) == {"fixed_250", "fixed_500", "fixed_1000", "fixed_2000", "validation_selected"}
        assert len(cross) == 60
        with pytest.raises(ValueError, match="registered contrasts"):
            audit(paired.drop(cross.index))
        wrong = paired.copy()
        i = cross.query("comparison == 'validation_selected'").index[0]
        terms = json.loads(wrong.at[i, "terms"])
        terms[0][1][1][1] = 500  # an early diagnostic cannot be selected from either long schedule
        wrong.at[i, "terms"] = json.dumps(terms)
        with pytest.raises(ValueError, match="contrast direction"):
            audit(wrong)
        budget = paired[paired.comparison == "long_endpoint_minus_short_endpoint"]
        assert len(budget) == 12
        with pytest.raises(ValueError, match="registered contrasts"):
            audit(paired.drop(budget.index))
    for label in ("same_long_trajectory", "long_minus_short_at_500"):
        block = paired[paired.comparison == label]
        assert len(block) == 12
        with pytest.raises(ValueError, match="registered contrasts"):
            audit(paired.drop(block.index))
        wrong = paired.copy()
        i = block.index[0]
        terms = json.loads(wrong.loc[i, "terms"])
        terms[0], terms[1] = terms[1], terms[0]
        wrong.loc[i, "terms"] = json.dumps(terms)
        with pytest.raises(ValueError, match="seed pairing"):
            audit(wrong)
        # Keep seed and arm labels but substitute a different endpoint on the right.
        terms = json.loads(paired.loc[i, "terms"])
        for left, right in terms:
            if label == "same_long_trajectory":
                right[1][1] = 1000
            else:
                right[1][0] = left[1][0]
        wrong.loc[i, "terms"] = json.dumps(terms)
        with pytest.raises(ValueError, match="contrast direction"):
            audit(wrong)
        wrong = paired.copy()
        wrong.loc[i, "high_95"] += 0.01
        with pytest.raises(AssertionError):
            audit(wrong)


def test_live_notebook_kernel_and_controls():
    path = Path("notebooks/v2/DINOv3_V2_Live_SSL_Assessment.ipynb")
    nb = nbformat.read(path, as_version=4)
    nbformat.validate(nb)
    assert nb.metadata.kernelspec.name == "dinoexplora-newdataset"
    cell = next(c.source for c in nb.cells if c.cell_type == "code")
    assert cell.index("%matplotlib inline") > cell.index("from dinoexplora_pilot")
    assert all(token in cell for token in ["RUN_ID", "PRESET", "train_or_resume", "MINUTES"])
    assert fingerprint(json.loads('{"seed":0}')) == independent.fingerprint({"seed": 0})


def test_expanded_mid_epoch_milestone_resume(tmp_path, monkeypatch):
    cfg = load_v2_config()
    cfg["compare"]["cpu_smoke"] = True
    cfg["probe"]["subset"] = {"alphas": [1], "depths": [80]}
    cfg["v2"]["roots"].update(runs=str(tmp_path / "runs"), reports=str(tmp_path / "reports"))
    config = tmp_path / "cpu.yaml"
    config.write_text(yaml.safe_dump(cfg))
    name = "stage05-expanded-recovery"
    root = tmp_path / "runs" / name
    evaluate = stage05.probe.evaluate

    def interrupt(run, start, folder, snap, protocol, plan, key, u, emit, job):
        if u == 2:
            raise InterruptedError("committed mid-epoch milestone")
        return evaluate(run, start, folder, snap, protocol, plan, key, u, emit, job)

    with monkeypatch.context() as patch:
        patch.setattr(stage05.probe, "evaluate", interrupt)
        with pytest.raises(InterruptedError, match="mid-epoch"):
            stage05.run_compare(config, "compare", name, families=63, job="interrupted")
    latest = next(root.glob("training/*/latest.json"))
    pointer = latest.read_bytes()
    commit = json.loads(pointer)
    assert (commit["update_index"], commit["next_epoch"], commit["next_batch"]) == (2, 0, 2)
    with pytest.raises(ValueError, match="identical"):
        stage05.run_compare(config, "resume", name, families=21)
    assert latest.read_bytes() == pointer
    result = stage05.run_compare(config, "resume", name, families=63, job="63500")
    assert result["state"] == "complete" and result["scored"] == 3
    choices = pd.read_csv(root / "assessment/validation_choices.csv")
    assert choices["update"].tolist() == [2, 4] and choices.candidate.all() and choices.selected.sum() == 1
    best = choices.sort_values(["ap", "f1", "update"], ascending=[False, False, True]).iloc[0]
    assert best.selected

    # Run straight through the first milestone, then compare both subsequent updates and final tensors.
    v1 = v1_config(cfg)
    _, rows, data, plan, _ = design(cfg, v1, 63, 500)
    rows, data, plan = stage05.small_fixture(cfg, v1, rows, data, plan)
    assert data.scope.eq("training_expansion").any() and data.family_id.nunique() >= 2
    roots = stage05.v2_roots(cfg)
    straight = Trajectory(
        cfg, v1, next(rows.itertuples()), plan, data, torch.device("cpu"), roots, roots.runs / "direct"
    )
    straight.train_to(4, lambda *a, **kw: None, "direct")
    final = independent.load(latest)
    direct = independent.load(straight.paths.latest)
    for k in ("update_index", "next_epoch", "next_batch", "model_sha256", "optimizer_sha256", "mask_counts"):
        assert final[k] == direct[k]
    logs = pd.concat([pd.read_csv(latest.parent / "logs" / n) for n in final["segments"]], ignore_index=True)
    cols = ["step", "examples", "ids_sha256", "doses_sha256", "realized_sha256", "mask_sha256", "loss", "patch_loss"]
    pd.testing.assert_frame_equal(logs[cols], stage05.committed_steps(straight)[cols], check_exact=False, rtol=1e-14)
    spool = tmp_path / "slurm_script"
    spool.write_bytes(Path("slurm/v2_stage05_compare_63_short.sbatch").read_bytes() + b"# expanded scratch spool\n")
    assert snapshot(config, name, "63500", launcher=spool) == 0
    published = tmp_path / "reports/stage_05/job_63500"
    assert (published / "launcher.sbatch").read_bytes() == spool.read_bytes()
    assert independent.load(published / "snapshot.json")["launcher"]["sha256"] == independent.digest(spool)


def test_expanded_fixed_and_selected_contrasts(production, tmp_path):
    cfg, v1, _ = production
    _, rows, data, plan, _ = design(cfg, v1, 63, 500)
    assert rows.groupby(["objective", "views"]).seed.apply(set).tolist() == [{0, 1}] * 4
    assert set(rows.milestones) == {"250,500"} and plan["main_fixed_update"] == 500
    assert plan["selection_candidates"] == [250, 500] and plan["short_schedule"]["job"] == "62821461"
    roots = V2Roots(tmp_path / "reports", tmp_path / "runs", tmp_path / "data", ())
    sealed = Path(plan["short_schedule"]["snapshot"])
    frames = pd.read_csv(sealed / "probe_frames.csv")
    assert frames.groupby("split").size().to_dict() == {"train": 1575, "validation": 525}
    assert frames.groupby("split").family_id.nunique().to_dict() == {"train": 21, "validation": 7}
    with np.load(sealed / "family_weights.npz") as saved:
        families, weights = saved["families"].tolist(), saved["weights"]
    keys, draws = stats.short_endpoints(plan, rows, frames, families, weights)
    with pytest.raises(AssertionError):
        stats.short_endpoints(plan, rows, frames.iloc[::-1], families, weights)
    effective, inits = {}, {}
    for r in rows.itertuples(index=False):
        t = Trajectory(cfg, v1, r, plan, data, torch.device("cuda"), roots, roots.runs)
        assert (t.workers, t.cache_bytes, r.batch, t.sampler.updates_per_epoch, r.tail) == (12, 2500000000, 32, 148, 21)
        assert len(t.sampler.logical_ids) == 4725
        for u, epoch, batch in [(250, 1, 102), (500, 3, 56)]:
            assert divmod(u, t.sampler.updates_per_epoch) == (epoch, batch)
            assert t.sampler.items(u).logical_id.tolist() == t.sampler.order(epoch)[batch * 32 : (batch + 1) * 32]
        assert all(len(v) == 500 for v in t.schedules.values()) and not v1_reuse(cfg, v1, data, r, t.identity)[0]
        run21, _ = keys[r.objective, r.views, r.seed, 500]
        folder = sealed / "training" / run21
        ident21 = independent.load(folder / "identity.json")["identity"]
        assert t.identity["schedules_sha256"] == ident21["schedules_sha256"]
        assert t.identity["initial_weights"] == v1["backbone"]["weights_sha256"]
        inits[r.run] = independent.load(folder / "initial.json")
        effective[r.run] = t.identity

    # Rebuild every 21-family draw from sealed detector events. Use controlled fixture differences on the 63 side.
    short_by_arm, store = independent.short_schedule_scores(plan, frames, families, weights, effective, {}, inits)
    assert draws.keys() == store.keys() and len(store) == 16
    for key, scores in store.items():
        for m, v in scores.items():
            np.testing.assert_allclose(draws[key][m + "_head"], v, atol=1e-10, rtol=0)
    bkey = ("pretrained", 0)
    with np.load(sealed / "milestones/pretrained/u000000/draws.npz") as saved:
        draws[bkey] = dict(saved)
        store[bkey] = {m: saved[m + "_head"] for m in stats.METRICS}
    curves = []
    for i, r in enumerate(rows.itertuples(index=False)):
        arm = (r.objective, r.views, r.seed)
        for u in (250, 500):
            new, old = (r.run, u), keys[(*arm, u)]
            # Force opposite 63-family choices by seed and a different difference on every resampled family mix.
            delta = (1 if (u == 500) == bool(r.seed) else -1) * (0.005 + i * 0.0001 + weights[:, i % 7] * 0.0002)
            draws[new] = {m: v + delta for m, v in draws[old].items()}
            store[new] = {m: v + delta for m, v in store[old].items()}
            curves.append(
                {
                    "run": r.run,
                    "objective": r.objective,
                    "views": r.views,
                    "seed": r.seed,
                    "update": u,
                    "control": "head",
                    "ap": draws[new]["ap_head"][0],
                    "f1": draws[new]["f1_head"][0],
                }
            )
    curves = pd.DataFrame(curves)
    choices = stats.choices(curves, plan["selection_candidates"])
    winners = choices[choices.selected]
    assert all(r.update == (500 if r.seed else 250) for r in winners.itertuples())
    table = stats.comparisons(curves, choices, draws, [250, 500], 0.01, keys)
    assert len(table) == 108

    def audit(table):
        independent.verify_contrasts(table, effective, winners, store, short_by_arm, 0.01, len(weights) - 1)

    audit(table)
    cohort = table[table.contrast.str.startswith("63 minus 21 families") & (table.metric == "ap")]
    assert cohort.groupby("comparison").size().to_dict() == {"fixed_250": 4, "fixed_500": 4, "validation_selected": 4}
    assert cohort.query("comparison == 'fixed_500'").seed_0.lt(0).all()
    assert cohort.query("comparison == 'fixed_500'").seed_1.gt(0).all()
    with pytest.raises(ValueError, match="registered contrasts"):
        audit(table.drop(cohort.index[0]))
    wrong = table.copy()
    i = cohort.query("comparison == 'validation_selected'").index[0]
    terms = json.loads(wrong.loc[i, "terms"])
    terms[0][1][1][1] = 750 - terms[0][1][1][1]  # swap only the 21-family winner
    wrong.at[i, "terms"] = json.dumps(terms)
    with pytest.raises(ValueError, match="contrast direction"):
        audit(wrong)
    wrong = table.copy()
    wrong.loc[i, "seed_1_low_95"] += 0.01
    with pytest.raises(AssertionError):
        audit(wrong)
