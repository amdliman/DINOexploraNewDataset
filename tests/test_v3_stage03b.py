"""V3 Stage 3B: fixtures, the registered matrix and pins, the seed pairing and Stage 1 reading, the CLI and the
independent checker's reimplementations (CPU only)."""

import ast
import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from dinoexplora_pilot.v3 import __main__ as cli
from dinoexplora_pilot.v3 import stage03a as s3a
from dinoexplora_pilot.v3 import stage03b as s3b
from dinoexplora_pilot.v3.common import load_v3_config, sha256_file
from dinoexplora_pilot.v3.fixtures03b import run_stage03b_fixtures
from dinoexplora_pilot.v3.stage02 import _mask

CHECKER = Path(__file__).resolve().parents[1] / "verification" / "v3_check_stage03b.py"


@pytest.fixture(scope="module")
def checker() -> ModuleType:
    """The Stage 3B checker loaded by path (it loads the 3A, 2A and 1A checkers beside it)."""
    spec = importlib.util.spec_from_file_location("v3_check_stage03b", CHECKER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _row(rng: np.random.Generator, centre: float, spread: float) -> dict:
    """A random paired-contrast summary (estimate, bounds, two seeds)."""
    est = centre + spread * rng.standard_normal()
    half = abs(spread * rng.standard_normal()) + 1e-4
    return {"estimate": est, "low_95": est - half, "high_95": est + half,
            "seeds": [est + spread * rng.standard_normal(), est + spread * rng.standard_normal()]}


def test_stage03b_fixtures_pass() -> None:
    """Every Stage 3B fixture passes (pairing, reading, interaction, naming, reuse helpers)."""
    table = run_stage03b_fixtures()
    assert len(table) >= 21 and (table.status == "PASS").all(), table[table.status != "PASS"]
    assert set(table.group) == {"pairing", "reading", "interaction", "naming", "reuse"}


def test_config_registers_the_amendment_matrix() -> None:
    """Five Stage 1A encoders; H0/e050, H0/e020, H1/e020 detectors; H2/e020 strength; IMG reused; the amendment pin."""
    cfg = load_v3_config()
    st = cfg["stage03b"]
    assert tuple(st["models"]) == s3b.MODELS and s3b.SSL_MODELS == s3b.MODELS[1:]
    assert [tuple(x) for x in st["detectors"]] == [("H0", 50), ("H0", 20), ("H1", 20)]
    assert tuple(st["strength_head"]) == ("H2", 20) and [tuple(x) for x in st["img"]] == [("IMG", 20), ("IMG", 50)]
    assert sha256_file(st["amendment"]["path"]) == st["amendment"]["sha256"]
    assert (st["stage03a"]["detector"], st["stage03a"]["strength"]) == ("H1/e020", "H2/e020")
    assert st["decision"]["planning_delta"] == 0.010 and st["decision"]["primary"] == "irap_px2__frame_balanced__linear"


def test_plan_pins_the_verified_3a_snapshot() -> None:
    """The plan carries the 3B settings, the unchanged 3A settings and the code digests; the 3A seal is pinned."""
    cfg = load_v3_config()
    pins = s3b.verify_pins(cfg)
    assert pins["selection"]["detector"]["selected"] == "H1/e020"
    plan = s3b.make_plan(cfg, "job_1")
    assert plan["models"] == list(s3b.MODELS) and "workers" not in plan["settings"]
    assert plan["stage03a_settings"] == {k: v for k, v in cfg["stage03a"].items() if k != "workers"}
    assert plan["matrix"]["detectors"] == ["H0/e020", "H0/e050", "H1/e020"]
    assert {"v3/stage03b.py", "v3/fixtures03b.py", "v3/stage03a.py"} <= set(plan["code"])
    assert s3b.readout_settings(cfg)["heads"] == ["H0", "H1", "H2"]


def test_cli_has_encoders_action() -> None:
    """``python -m dinoexplora_pilot.v3 encoders`` is registered and needs a run ID."""
    assert "encoders" in cli.ACTIONS
    with pytest.raises(SystemExit):
        cli.main(["encoders"])


def test_encoder_job_defaults_keep_stage03a_behaviour() -> None:
    """Stage 3A's job context still defaults to the original encoder (its reading is unchanged)."""
    assert s3a.Job.__dataclass_fields__["model"].default == "original"


def test_seed_pair_matches_per_seed_mean() -> None:
    """The seed-paired estimator is the mean of per-seed differences inside every row (Stage 1A definition)."""
    rng = np.random.default_rng(3)
    a, b, o = (rng.standard_normal(2008) for _ in range(3))
    d, seeds = s3b.seed_pair([a, b], [o, o])
    assert np.allclose(d, ((a - o) + (b - o)) / 2) and seeds == [float(a[0] - o[0]), float(b[0] - o[0])]


@pytest.mark.parametrize("seed", range(6))
def test_checker_reading_equals_production(checker: ModuleType, seed: int) -> None:
    """The checker's reimplemented Stage 1 reading equals production on random contrast sets."""
    rng = np.random.default_rng(seed)
    rules = load_v3_config()["stage03b"]["decision"]
    for _ in range(200):
        c = {k: _row(rng, 0.01, 0.01) for k in ("primary", "ap", "weakest", "intensity_recall", "poisson",
                                                 "physical_poisson")}
        mine, theirs = s3b.stage1_reading(c, rules), checker.reading(c, rules)
        for k, v in theirs.items():
            assert mine[k] == v, (k, c)


def test_checker_pairing_and_labels_equal_production(checker: ModuleType) -> None:
    """Seed pairing, arm members and separation bins agree between the checker and production."""
    rng = np.random.default_rng(5)
    left, right = [rng.standard_normal(50) for _ in range(2)], [rng.standard_normal(50) for _ in range(2)]
    d1, s1 = s3b.seed_pair(left, right)
    d2, s2 = checker.seed_pair(left, right)
    assert np.array_equal(d1, d2) and s1 == s2
    for arm in ("original", "physical", "poisson_only"):
        assert s3b.members(arm) == checker.members(arm)
    edges = [0, 6, 7, 8, 9, 10, 12, 1000]
    pts = rng.uniform(0, 64, size=(40, 2))
    assert list(s3a.separation_bins(pts, edges)) == list(checker.separation(pts, np.asarray(edges, float)))


@pytest.mark.parametrize("alpha", [1.0, 2.0, 4.0])
def test_checker_mask_equals_decode_mask(checker: ModuleType, alpha: float) -> None:
    """The checker's A7 mask (anchor check) equals the production decode mask."""
    assert np.array_equal(checker.c2.eligible(alpha), _mask(alpha))


def test_checker_imports_no_production_code() -> None:
    """The independent checker never imports the production package."""
    tree = ast.parse(CHECKER.read_text())
    imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    imported |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert "dinoexplora_pilot" not in imported


def test_sbatch_copies_every_checker_module() -> None:
    """The launcher copies the 3B checker and each sibling it loads into the sealed job."""
    text = (CHECKER.parents[1] / "slurm" / "v3_stage03b_encoders.sbatch").read_text()
    for name in ("v3_check_stage03b.py", "v3_check_stage03a.py", "v3_check_stage02.py", "v3_check_stage01.py"):
        assert name in text
    assert "--account=m5483_g" in text and "--time=02:00:00" in text and "V3_STAGE=3B" in text
