"""V3 Stage 2A: fixtures, frame helpers, input moments and the independent checker's reimplementations."""

import ast
import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from dinoexplora_pilot import a7
from dinoexplora_pilot.counting import count_frame
from dinoexplora_pilot.probe_targets import build_target, geometric_mask
from dinoexplora_pilot.v2.controls import hybrid_response, template_scores
from dinoexplora_pilot.v2.patch import key_rng
from dinoexplora_pilot.v3 import diagnostics as dg
from dinoexplora_pilot.v3 import stage02
from dinoexplora_pilot.v3.fixtures02 import run_stage02_fixtures

CHECKER = Path(__file__).resolve().parents[1] / "verification" / "v3_check_stage02.py"


@pytest.fixture(scope="module")
def checker() -> ModuleType:
    """The Stage 2A checker loaded by path (it loads the Stage 1A checker beside it)."""
    spec = importlib.util.spec_from_file_location("v3_check_stage02", CHECKER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _plateau_field(rng: np.random.Generator) -> np.ndarray:
    """A float32 heatmap in [0, 1] with many equal-valued plateaus."""
    levels = int(rng.integers(2, 7))
    return (np.round(rng.random(a7.SHAPE) * levels) / levels).astype(np.float32)


def test_stage02_fixtures_pass() -> None:
    """Every hand-computed Stage 2A fixture passes."""
    table = run_stage02_fixtures()
    assert len(table) >= 18 and (table.status == "PASS").all(), table[table.status != "PASS"]


def test_split_frames_and_bin_labels() -> None:
    """Frame slices cover empty frames; values outside every bin and NaN are labelled ``undefined``."""
    assert stage02.split_frames(np.array([0, 0, 2]), 3) == [slice(0, 2), slice(2, 2), slice(2, 3)]
    labels = stage02.bin_labels(np.array([6.5, np.nan, 2000.0, 0.0]), [0.0, 6.0, 7.0, 1000.0], right=False)
    assert labels.tolist() == ["[6.0, 7.0)", "undefined", "undefined", "[0.0, 6.0)"]


def test_input_moments_tolerate_last_bits_but_not_another_input() -> None:
    """One-ulp changes (all upward: the worst case) stay within the tolerance; shifts, transposes and redraws do not."""
    rng = np.random.default_rng(1)
    x = rng.random((3, 256, 256)).astype(np.float32) * 2.7
    total, signed = stage02.input_moments(x)
    t2, s2 = stage02.input_moments(np.nextafter(x, np.float32(3.0)))
    assert abs(t2 - total) <= stage02.INPUT_TOL and abs(s2 - signed) <= stage02.INPUT_TOL
    # A smooth disk pattern symmetric about the diagonal: its transpose is itself, so only real changes count.
    rows, cols = np.indices((256, 256))
    disk = np.exp(-0.5 * (np.hypot(rows - 100.0, cols - 140.0) / 3.0) ** 2).astype(np.float32)
    pattern = np.stack([disk + disk.T] * 3)
    base = stage02.input_moments(pattern)[1]
    for other in (np.roll(pattern, 1, axis=2), np.roll(pattern, 1, axis=1), pattern[:, ::-1],
                  pattern + rng.normal(0, 0.01, pattern.shape).astype(np.float32)):
        assert abs(stage02.input_moments(other)[1] - base) > stage02.INPUT_TOL


def test_checker_imports_no_production_code() -> None:
    """The independent checker reads files only: standard library, numpy, pandas, pyarrow, scipy and h5py."""
    tree = ast.parse(CHECKER.read_text())
    imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    imported |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert "dinoexplora_pilot" not in imported
    assert imported <= {"argparse", "hashlib", "importlib", "io", "json", "math", "multiprocessing", "sys", "time",
                        "collections", "concurrent", "pathlib", "types", "typing", "h5py", "numpy", "pandas",
                        "pyarrow", "scipy"}


def test_checker_decoder_and_geometry_equal_production(checker: ModuleType) -> None:
    """Plateau maxima, greedy suppression at several radii and the A7 mask match the production decoder."""
    rng = np.random.default_rng(7)
    for alpha in (1.0, 2.0, 2.1, 4.2):
        assert np.array_equal(checker.eligible(alpha), geometric_mask(alpha))
        assert checker.beam_radius(alpha) == a7.direct_beam_radius_px(alpha)
    mask = geometric_mask(2.0)
    for _ in range(20):
        heat = _plateau_field(rng)
        sites = checker.maxima(heat, mask)
        assert np.array_equal(sites, dg.local_maxima_sites(heat, mask))
        for radius in (0.0, 2.0, 3.0, 4.5):
            kept, _ = dg.greedy_nms(sites, radius)
            assert np.array_equal(checker.suppress(sites, radius), kept), radius


def test_checker_template_counting_and_target_equal_production(checker: ModuleType) -> None:
    """Hybrid correlation, keyed counting and the Gaussian target equal V2/V1 bitwise."""
    rng = np.random.default_rng(3)
    image = rng.random(a7.SHAPE).astype(np.float32)
    probe = np.zeros(a7.SHAPE, np.float32)
    rows, cols = np.indices(a7.SHAPE)
    probe[np.hypot(rows - 128, cols - 128) <= 5] = 1.0
    response, scores = checker.template(image, probe)
    assert np.array_equal(response, hybrid_response(image, probe))
    assert np.array_equal(scores, template_scores(hybrid_response(image, probe)))
    a = checker.keyed_rng("physical-transfer-evaluation", 20261209, "astig_D", "uuid/a2/d260").integers(1 << 30, size=5)
    b = key_rng("physical-transfer-evaluation", 20261209, "astig_D", "uuid/a2/d260").integers(1 << 30, size=5)
    assert np.array_equal(a, b)
    dose, probe_sum = 3776776.235382502, float(probe.sum(dtype=np.float64))
    mine = checker.counted(image, probe_sum, dose, checker.keyed_rng("p", 1, "k"))
    assert np.array_equal(mine, count_frame(image, probe_sum, dose, key_rng("p", 1, "k")))
    refs = np.array([[40.3, 60.5], [42.0, 61.0], [200.7, 30.2], [128.0, 140.5]])
    assert np.array_equal(checker.gaussian_target(refs, mask := geometric_mask(2.0)), build_target(refs, mask))


@pytest.mark.parametrize("counted", [False, True])
def test_checker_visibility_proxies_equal_production(checker: ModuleType, counted: bool) -> None:
    """Every proxy, tag and template candidate of a synthetic disk frame equals ``measure_frame``."""
    rng = np.random.default_rng(11)
    rows, cols = np.indices(a7.SHAPE)
    probe = (np.hypot(rows - 128, cols - 128) <= 5.08).astype(np.float32)
    refs = np.array([[60.2, 70.7], [66.0, 70.0], [190.4, 150.1], [40.0, 200.0], [128.0, 160.3]])
    clean = np.full(a7.SHAPE, 1e-6, np.float32)
    for r, c in refs[:3]:
        clean += (np.hypot(rows - r, cols - c) <= 5.08).astype(np.float32) * np.float32(rng.uniform(1e-5, 1e-3))
    dose = 3776776.235382502
    probe_sum = float(probe.sum(dtype=np.float64))
    image = count_frame(clean, probe_sum, dose, np.random.default_rng(5)) if counted else clean
    s = dg.DiagSettings()
    expected = dg.measure_frame(image, clean, probe, probe_sum, dose, counted, refs, 2.0, s)
    got, found = checker.measure(image, clean, probe, dose, counted, refs, 2.0, checker.LOCKED["visibility"])
    assert np.array_equal(found, expected["template"])
    for k in (*checker.VIS_FLOAT, "aperture_pixels", "tag"):
        assert np.allclose(got[k], expected["columns"][k], rtol=1e-9, atol=1e-12, equal_nan=True), k
