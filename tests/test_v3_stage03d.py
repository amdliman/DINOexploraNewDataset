"""Synthetic CPU tests of Stage 3D (protocol 3D-F1; no real array, label or outcome is read).

The production fixtures run against the sealed freeze r1 matrix and receipt schema; the configuration must equal the
frozen rules; and the independent checker's own implementations (correlation, transform, count draw, keyed order,
classes, branch rule, aliases, contrasts, conclusions, recommendation) must agree with production on synthetic
inputs, so the checker can only disagree with a real run when the evidence differs.

.. code-block:: bash

    CUDA_VISIBLE_DEVICES= python -m pytest tests/test_v3_stage03d.py -q
"""

import importlib.util
import itertools
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from dinoexplora_pilot.v3 import stage03d as s3d
from dinoexplora_pilot.v3.common import fingerprint, load_v3_config, read_json
from dinoexplora_pilot.v3.fixtures03d import run_stage03d_fixtures, synthetic_classes
from dinoexplora_pilot.v3.stage02 import interval
from dinoexplora_pilot.v3.stage03b import seed_pair

PROJECT = Path(__file__).resolve().parents[1]
FREEZE = PROJECT / "reports/v3/stage_03d/freeze_r1"
CONFIG = PROJECT / "configs/pilot_v3.yaml"
CHECKER = PROJECT / "verification/v3_check_stage03d.py"
LAUNCHER = PROJECT / "slurm/v3_stage03d_probe.sbatch"


@pytest.fixture(scope="module")
def checker() -> ModuleType:
    """The independent checker, loaded by path (it never imports the production package itself)."""
    spec = importlib.util.spec_from_file_location("v3_check_stage03d", CHECKER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def matrix() -> dict:
    return read_json(FREEZE / "matrix.json")


def test_fixtures_pass(matrix: dict) -> None:
    table = run_stage03d_fixtures(matrix, read_json(FREEZE / "receipt_schema.json"))
    assert (table.status == "PASS").all(), table[table.status != "PASS"].to_string()
    assert {"channel", "audit", "branch", "matrix", "decision", "coverage", "fit", "dry_run"} == set(table.group)


def test_freeze_sealed_and_settings_equal() -> None:
    cfg = load_v3_config(CONFIG)
    fz = s3d.load_freeze(cfg)
    assert s3d.settings_agree(cfg, fz) == []
    assert set(fz["sums"]) == {"DESIGN.md", "AMENDMENTS.md", "decision_rules.json", "matrix.json",
                               "receipt_schema.json", "sources.json"}
    plan = s3d.make_plan(cfg, "job_1", fz)
    assert plan["counts"] == {"B0": 0, "B3": 0, "B4": 24, "B2": 50, "B1": 38}
    assert any(k.endswith("stage03d.py") for k in plan["code"]) and any(k.endswith("fixtures03d.py")
                                                                        for k in plan["code"])


def test_replay_settings_rules() -> None:
    s = s3d.replay_settings(load_v3_config(CONFIG))
    assert s.rules() == ["B25", "B50", "B100", "B650", "R050", "END"] and s.primary == 50.0 and s.tau(650) == 1.3


def test_checker_channel3_and_counts_match_production(checker: ModuleType) -> None:
    from dinoexplora_pilot.counting import count_frame
    from dinoexplora_pilot.v2.patch import key_rng

    rng = np.random.default_rng(3)
    meas = rng.random((256, 256)).astype(np.float32)
    probe = rng.random((256, 256)).astype(np.float32)
    assert np.array_equal(checker.correlate(meas, probe), s3d.response(meas, probe))
    c = s3d.response(meas, probe)
    assert np.array_equal(checker.transform(c, 0.3, 1.7), s3d.transform(c, 0.3, 1.7))
    a = count_frame(meas, 123.5, 3776776.235382502, key_rng("physical-transfer-evaluation", 20261209, "astig_D", "x"))
    b = checker.c2.counted(meas, 123.5, 3776776.235382502,
                           checker.c2.keyed_rng("physical-transfer-evaluation", 20261209, "astig_D", "x"))
    assert a.dtype == np.float32 and np.array_equal(a, b)


def test_checker_order_matches_production(checker: ModuleType) -> None:
    from dinoexplora_pilot.probe import probe_order

    ids = [f"f{i:04d}" for i in range(150)]
    assert all(checker.epoch_order(ids, 29, e) == probe_order(ids, 29, e) for e in range(3))
    assert fingerprint(checker.batch_digests(ids, 31, 64, 3)) == s3d.batch_order_digest(ids, 31, 64, 3)
    assert checker.fingerprint({"b": [1, 2], "a": "x"}) == fingerprint({"b": [1, 2], "a": "x"})


def test_checker_classes_branches_aliases_match_production(checker: ModuleType, matrix: dict) -> None:
    rng = np.random.default_rng(7)
    for _ in range(200):
        rel = rng.choice([0.0, 5e-6, 1e-5, 2e-5, 5e-3, 1e-2, 0.2], size=int(rng.integers(1, 40)))
        ident = (rel == 0.0) & (rng.random(len(rel)) < 0.9)
        a, b = s3d.classify(rel, ident, 1e-5, 1e-2), checker.classify(rel, ident, 1e-5, 1e-2)
        assert a == b
    names = ("identical", "redundant", "distinguishable", "ambiguous")
    keys = ("A1-train", "A2", "A3/astig_D", "A3/clean", "A4", "A5a", "A5b/defocus_p_B", "A7")
    for combo in itertools.islice(itertools.product(names, repeat=len(keys)), 0, None, 97):
        classes = synthetic_classes(**dict(zip(keys, combo, strict=True)))
        for ok in (True, False):
            branch, _, claim = s3d.decide_branch({"A6": ok}, classes)
            assert (branch, claim["allowed"]) == checker.branch_of({"A6": ok}, classes)
            parts = s3d.branch_partitions(matrix, "B2")
            same = {(c, "matched", "angle"): classes.get(f"A3/{c}", {"class": ""})["class"] == "identical"
                    for c in s3d.CONDITIONS}
            same[("alpha105_E", "nominal", "angle")] = classes["A7"]["class"] == "identical"
            prod = sorted((x["partition"], x["alias_of"]) for x in s3d.alias_table(parts, same))
            assert prod == sorted(checker.aliases_of(parts, classes))


def test_checker_conclusions_match_production(checker: ModuleType) -> None:
    rng = np.random.default_rng(11)
    for _ in range(300):
        def row() -> dict:
            est = float(rng.normal(0.01, 0.03))
            half = float(rng.uniform(0.001, 0.04))
            return {"estimate": est, "low_95": est - half, "high_95": est + half,
                    "seeds": [est + float(rng.normal(0, 0.01)), est + float(rng.normal(0, 0.01))]}

        rows = {"irap": row(), "ap": row(), "weak_b50": row(), "strong_b50": row(), "mae_b50": row()}
        rate = bool(rng.random() < 0.8)
        own = {"irap": rows["irap"], "ap": rows["ap"], "weak": rows["weak_b50"], "strong": rows["strong_b50"],
               "mae": rows["mae_b50"]}
        assert s3d.overall_label(rows, rate)["label"] == checker.overall(own, rate)
        assert s3d.practical_label(rows["ap"], rate) == checker.practical(rows["ap"], rate)
    labels_pool = ("ADVANCE", "INCONCLUSIVE", "NO_MEANINGFUL_GAIN")
    for branch in ("B1", "B2", "B4"):
        for o1, o2, o4, w, c3, c5, c6, m in itertools.product(labels_pool, labels_pool, labels_pool,
                                                               ("WEAK_RECOVERY", "NO_WEAK_RECOVERY_SHOWN"),
                                                               (True, False), (True, False), (True, False),
                                                               (True, False)):
            lab = {"C1": {"overall": {"label": o1}, "weak": {"label": w}},
                   "C2": {"overall": {"label": o2}, "weak": {"label": w}},
                   "C4": {"overall": {"label": o4}, "weak": {"label": w}}}
            prod = s3d.recommendation(branch, lab, {"C3": c3, "C5": c5, "C6": c6}, {"allowed": m})
            own_lab = {k: {"overall": v["overall"]["label"], "weak": v["weak"]["label"]} for k, v in lab.items()}
            assert (prod["recommend"], prod["weak_peaks"]) == checker.recommend(branch, own_lab,
                                                                                {"C3": c3, "C5": c5, "C6": c6}, m)


def test_checker_contrast_matches_production(checker: ModuleType) -> None:
    rng = np.random.default_rng(5)
    left = [rng.normal(0.3, 0.01, 2008) for _ in range(2)]
    right = [rng.normal(0.29, 0.01, 2008) for _ in range(2)]
    d, seeds = seed_pair(left, right)
    prod = {**interval(d, 2000), "seeds": seeds}
    own = checker.paired(left, right)
    assert checker.crp.same(own, prod) == 0.0


def test_checker_pool_and_finite_flags(checker: ModuleType, tmp_path: Path) -> None:
    """Job 63479229 regressions: the replay checker's task pickles by name for the pool, and A8 ignores the
    finite flags of kernels that do not apply to a population (null after the parquet round trip)."""
    import pickle

    import pandas as pd

    assert sys.modules["v3_check_stage03c_replay"] is checker.crp
    pickle.dumps(checker.crp.dense_partition)
    rows = [{"population": p, **{f"z_{k}_finite": True for k in checker.KERNELS[p]}} for p in checker.POPULATIONS
            for _ in range(3)]
    pd.DataFrame(rows).to_parquet(tmp_path / "frames.parquet")
    frames = pd.read_parquet(tmp_path / "frames.parquet")
    assert frames.z_swap_finite.isna().any() and frames.z_nominal_finite.isna().any()
    assert checker.finite_flags(frames) == []
    bad = frames.copy()
    bad.loc[bad.population == "astig_D", "z_swap_finite"] = False
    assert checker.finite_flags(bad) == ["astig_D swap: 3 not finite or missing"]
    extra = frames.copy()
    extra.loc[extra.population == "train", "z_nominal_finite"] = True
    assert checker.finite_flags(extra) == ["train nominal: flag present for a kernel that does not apply"]

def test_checker_runs_isolated() -> None:
    out = subprocess.run([sys.executable, "-I", str(CHECKER), "--help"], capture_output=True, text=True, check=True)
    assert "Independent checker" in out.stdout


def test_launcher_syntax() -> None:
    subprocess.run(["bash", "-n", str(LAUNCHER)], check=True)
    text = LAUNCHER.read_text()
    assert "#SBATCH --account=m5483_g" in text and "dinoexplora_pilot.v3 probe" in text
    assert "v3_check_stage03d.py" in text and "V3_REPORT_DIR_3D" in text


def test_report_figures_synthetic(tmp_path: Path) -> None:
    """Every Section 6E figure renders from a small synthetic job folder with the production table layouts."""
    import pandas as pd

    from dinoexplora_pilot.v3 import report as rpt

    rng = np.random.default_rng(1)
    pops = ("train", *s3d.CONDITIONS)
    frames = pd.DataFrame([{"population": p, "nominal_alpha_mrad": float(a), "rel_matched_angle": r,
                            "identical_matched_angle": r == 0.0, "rel_angle_fixed": 0.1, "identical_angle_fixed": False,
                            "rel_matched_swap": 0.02, "identical_matched_swap": False, "rel_nominal_angle": 0.03,
                            "identical_nominal_angle": False}
                           for p in pops for a in (1, 2, 4) for r in (0.0, 1e-3)])
    kernels = pd.DataFrame({"item": ["A9"] * 3, "expected_px": [2.54, 5.08, 10.16], "r50_px": [2.6, 5.0, 10.2]})
    arms = ("IMG", "IMG-Fixed", "IMG-Angle")
    grid = [*range(101), *range(110, 2001, 10)]
    curves = pd.DataFrame([{"budget": float(b), "end_of_list": False, "fp_per_frame": float(b),
                            "recall": 0.5 + 0.1 * np.log1p(b) / 8, "wrecall": 0.6, "recall_weak": 0.1 + b / 4000,
                            "recall_strong": 0.7, "mae": 0.7, "arm": a, "seed": s, "condition": c}
                           for a in arms for s in s3d.SEEDS for c in s3d.CONDITIONS for b in grid])
    operating = pd.DataFrame([{"unit": f"{a}:mean", "rule": r, "scope": sc, "condition": "physical_mean",
                               "metric": m, "estimate": float(rng.random()) if m != "fp_per_frame" else float(r[1:])}
                              for a in arms for r in ("B25", "B50", "B100", "B650") for sc in ("all", "1", "2", "4")
                              for m in ("fp_per_frame", "wrecall", "recall_weak")])
    rows = []
    for cid, label in (("C1", "IMG-Angle - IMG"), ("C2", "IMG-Fixed - IMG"), ("D-cal", "D-cal - IMG-Angle")):
        cond = "alpha105_E" if cid == "D-cal" else "physical_mean"
        for rule, metric in (("-", "irap_px2__frame_balanced__linear"), ("-", "ap_px2"), ("B50", "wrecall"),
                             ("B50", "recall_weak"), ("B50", "recall_strong"), ("B50", "mae")):
            est = float(rng.normal(0, 0.01))
            rows.append({"contrast": cid, "label": label, "rule": rule, "scope": "all", "condition": cond,
                         "metric": metric, "estimate": est, "low_95": est - 0.01, "high_95": est + 0.01,
                         "seed0": est, "seed1": est})
    contrasts = pd.DataFrame(rows)
    transitions = pd.DataFrame([{"contrast": "C1", "seed": s, "condition": c, "rule": "B50", "stratum": st,
                                 "angle": a, "overlap": b, "references": 10, "recovered": 2, "lost": 1, "both": 5,
                                 "neither": 2}
                                for s in s3d.SEEDS for c in s3d.CONDITIONS for st in ("all", "weak")
                                for a in (1, 2, 4) for b in ("[0,1)", "[1,1.5)", "[1.5,2)", "[2,inf)")])
    # Crops: four frames, references and the two arms' operating outputs.
    job, job1a = tmp_path / "job_1", tmp_path / "job_1a"
    sel = {k: {"index": i, "logical_id": f"f{i}", "references": 3} for i, k in
           enumerate(("1mrad", "2mrad", "4mrad", "crowded_4mrad"))}
    job.mkdir()
    np.savez(job / "figure_inputs.npz", index=np.arange(4),
             x=rng.random((4, 3, 256, 256)).astype(np.float32), z_angle=rng.random((4, 256, 256)).astype(np.float32))
    refs = pd.DataFrame({"frame_index": np.repeat(np.arange(4), 3), "row": rng.uniform(70, 180, 12),
                         "col": rng.uniform(70, 180, 12)})
    (job1a / "evidence" / "references").mkdir(parents=True)
    refs.to_parquet(job1a / "evidence" / "references" / "nominal_counted.parquet")
    for arm in ("IMG-Angle_h0", "IMG_h0"):
        part = job / "operating" / arm / "nominal_counted"
        part.mkdir(parents=True)
        pd.DataFrame({"s_found": rng.choice([np.nan, 0.2, 0.9], 12).astype(np.float32)}).to_parquet(
            part / "reference_outcomes.parquet")
        np.savez(part / "rules.npz", **{"B50|all|threshold": np.array([0.5])})
    (job / "candidates" / "IMG-Angle_h0" / "e050").mkdir(parents=True)
    pd.DataFrame({"frame_index": np.repeat(np.arange(4), 5), "score": rng.random(20),
                  "row": rng.uniform(64, 192, 20), "col": rng.uniform(64, 192, 20)}).to_parquet(
        job / "candidates" / "IMG-Angle_h0" / "e050" / "nominal_counted.parquet")
    weights = {"defocus_p_B": 1 / 6, "defocus_m_C": 1 / 6, "astig_D": 1 / 3, "alpha105_E": 1 / 3}
    figs = [rpt.fig_3d_audit(frames, kernels), rpt.fig_3d_curves(curves, operating, weights),
            rpt.fig_3d_contrasts(contrasts, "C1"), rpt.fig_3d_crops(job, job1a, sel, "IMG-Angle", []),
            rpt.fig_3d_transitions(transitions, "C1")]
    for i, fig in enumerate(figs):
        fig.savefig(tmp_path / f"fig{i}.png", dpi=40)
        assert (tmp_path / f"fig{i}.png").stat().st_size > 1000
