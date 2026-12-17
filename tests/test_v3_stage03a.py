"""V3 Stage 3A: fixtures, freeze r2 pins, pure selection and strength rules, the worker pool, the CLI and the
independent checker's reimplementations (CPU only)."""

import ast
import importlib.util
import math
import os
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
from scipy.stats import spearmanr

from dinoexplora_pilot.v3 import __main__ as cli
from dinoexplora_pilot.v3 import readout as ro
from dinoexplora_pilot.v3 import stage03a as s3
from dinoexplora_pilot.v3.common import load_v3_config
from dinoexplora_pilot.v3.fixtures03a import run_stage03a_fixtures
from dinoexplora_pilot.v3.stage02 import _mask, snapshot_sums

CHECKER = Path(__file__).resolve().parents[1] / "verification" / "v3_check_stage03a.py"


@pytest.fixture(scope="module")
def checker() -> ModuleType:
    """The Stage 3A checker loaded by path (it loads the Stage 2A and 1A checkers beside it)."""
    spec = importlib.util.spec_from_file_location("v3_check_stage03a", CHECKER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _candidates(rng: np.random.Generator, n_draws: int = 2000) -> tuple[list[dict], dict[str, np.ndarray]]:
    """Twelve candidates with random gates, IR-AP draws (row 0 point) and rp25 (some unattainable)."""
    cands, irap = [], {}
    for h in ro.SELECTABLE:
        for b in s3.BUDGETS:
            cid = f"{h}/{s3.epoch_label(b)}"
            irap[cid] = 0.2 + 0.01 * rng.standard_normal() + 0.01 * rng.standard_normal(n_draws + 8)
            gates = {g: bool(rng.random() < 0.8) for g in ("G1", "G2", "G3", "G4")}
            rp25 = float(rng.random()) if rng.random() < 0.8 else float("nan")
            cands.append({"id": cid, "head": h, "budget": b, "complexity": ro.COMPLEXITY[h], "gates": gates,
                          "irap": float(irap[cid][0]), "rp25": rp25})
    return cands, irap


def test_stage03a_fixtures_pass() -> None:
    """Every CPU Stage 3A fixture passes (heads, recipe, targets, losses, decoder, Spearman, selection, audits)."""
    table = run_stage03a_fixtures()
    assert len(table) >= 51 and (table.status == "PASS").all(), table[table.status != "PASS"]


def test_plan_pins_sealed_freeze_r2() -> None:
    """The config pins the sealed freeze r2 and its proposal; the plan carries it; r1 is not the pinned folder."""
    cfg = load_v3_config()
    proposal = s3.verify_freeze(cfg["stage03a"])
    assert (proposal["revision"], proposal["stage"]) == ("r2", "2C")
    folder = Path(cfg["stage03a"]["freeze"]["folder"])
    assert folder.name == "freeze_r2" and (folder / "SHA256SUMS").exists()
    assert snapshot_sums(folder)["readout_proposal.json"] == cfg["stage03a"]["freeze"]["proposal_sha256"]
    plan = s3.make_plan(cfg, "job_1")
    assert plan["settings"]["freeze"] == cfg["stage03a"]["freeze"] and "workers" not in plan["settings"]
    assert {"v3/readout.py", "v3/stage03a.py", "v3/fixtures03a.py"} <= set(plan["code"])


def test_cli_has_readout_action() -> None:
    """``python -m dinoexplora_pilot.v3 readout`` is registered and needs a run ID."""
    assert "readout" in cli.ACTIONS
    with pytest.raises(SystemExit):
        cli.main(["readout"])


def test_worker_pool_is_single_threaded_and_restores_environment() -> None:
    """Spawned scoring workers see one BLAS/OpenMP thread; the parent's settings are unchanged afterwards."""
    before = {k: os.environ.get(k) for k in s3.THREAD_VARIABLES}
    pool = s3.worker_pool(2)
    try:
        seen = pool.map(os.getenv, list(s3.THREAD_VARIABLES))
    finally:
        pool.close()
        pool.join()
    assert seen == ["1"] * len(s3.THREAD_VARIABLES)
    assert {k: os.environ.get(k) for k in s3.THREAD_VARIABLES} == before
    assert s3.worker_pool(1) is None


def test_weighted_spearman_equals_expanded_sample() -> None:
    """Integer family multiplicities: the weighted mid-rank Spearman equals scipy on the repeated sample."""
    rng = np.random.default_rng(3)
    x = np.round(rng.gamma(2.0, 10.0, 300), 0)          # ties on purpose
    y = x + rng.normal(0, 8, 300)
    family = rng.integers(0, 7, 300)
    m = np.vstack([np.ones(7), rng.integers(0, 4, (5, 7)).astype(float)])
    got = s3.weighted_spearman_draws(x, y, family, m)
    for row, w in zip(got, m, strict=True):
        reps = w[family].astype(int)
        want = spearmanr(np.repeat(x, reps), np.repeat(y, reps)).statistic
        assert row == pytest.approx(want, abs=1e-12)


def test_strength_draws_point_formulas() -> None:
    """Row 0 (all families once) is the pooled mean of each error and the constant-predictor baseline."""
    rng = np.random.default_rng(4)
    pred, ref = rng.gamma(2.0, 20.0, 200), rng.gamma(2.0, 20.0, 200)
    family = rng.integers(0, 7, 200)
    d = s3.strength_draws(pred, ref, family, np.ones((1, 7)), 25.0, 5.0)
    lp, lr = np.log1p(pred / 25.0), np.log1p(ref / 25.0)
    assert d["log_mae"][0] == pytest.approx(np.mean(np.abs(lp - lr)))
    assert d["baseline_log_mae"][0] == pytest.approx(np.mean(np.abs(np.log1p(1.0) - lr)))
    assert d["mae_I"][0] == pytest.approx(np.mean(np.abs(pred - ref)))
    rel = ref >= 5.0
    assert d["relative_error"][0] == pytest.approx(np.mean(np.abs(pred - ref)[rel] / ref[rel]))
    assert d["log_mae_improvement"][0] == pytest.approx(d["baseline_log_mae"][0] - d["log_mae"][0])


def test_select_detector_fallback_and_identity() -> None:
    """Without a passing candidate H0 e050 remains; with one, it is selected alone."""
    rng = np.random.default_rng(5)
    cands, irap = _candidates(rng)
    for c in cands:
        c["gates"] = dict.fromkeys(c["gates"], False)
    r = s3.select_detector(cands, irap, 2000, 0.005)
    assert r["selected"] == "H0/e050" and r["fallback"]
    cands[7]["gates"] = dict.fromkeys(cands[7]["gates"], True)
    r = s3.select_detector(cands, irap, 2000, 0.005)
    assert r["selected"] == cands[7]["id"] and r["tie_set"] == [cands[7]["id"]] and not r["fallback"]


@pytest.mark.parametrize("seed", range(8))
def test_checker_selection_equals_production(checker: ModuleType, seed: int) -> None:
    """The checker's H* rule reproduces production on random gates, draws and rp25 (unattainable included)."""
    cands, irap = _candidates(np.random.default_rng(seed))
    want = s3.select_detector(cands, irap, 2000, 0.005)
    got = checker.select(cands, irap, 0.005)
    assert (got["selected"] or "H0/e050") == want["selected"]
    assert sorted(got["tie_set"]) == sorted(want["tie_set"])


@pytest.mark.parametrize("alpha", [1.0, 2.0, 4.0, 4.2])
def test_checker_support_equals_production(checker: ModuleType, alpha: float) -> None:
    """The H0-SA common support rebuilt by the checker equals production's (shifts (0,8), (8,0), (8,8))."""
    shifts = [(0, 8), (8, 0), (8, 8)]
    assert np.array_equal(checker.support_2d(alpha, shifts), ro.support_2d(_mask(alpha), shifts))


def test_checker_imports_no_production_code() -> None:
    """The independent checker reads files only: standard library, numpy, pandas, scipy and torch (state files)."""
    tree = ast.parse(CHECKER.read_text())
    imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    imported |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert "dinoexplora_pilot" not in imported
    assert imported <= {"argparse", "importlib", "json", "math", "multiprocessing", "sys", "time", "collections",
                        "pathlib", "types", "typing", "numpy", "pandas", "scipy", "torch"}


def test_paired_ci_ignores_point_and_family_rows() -> None:
    """The paired interval uses resample rows 1..n only."""
    d = np.r_[100.0, np.linspace(-1, 1, 2000), [math.nan] * 7]
    low, high = s3.paired_ci(d, 2000)
    assert low == pytest.approx(np.quantile(np.linspace(-1, 1, 2000), 0.025))
    assert high == pytest.approx(np.quantile(np.linspace(-1, 1, 2000), 0.975))
