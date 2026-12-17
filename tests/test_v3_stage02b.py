"""V3 Stage 2B: fixtures, registered design, CPU workers and the independent checker's reimplementations."""

import ast
import importlib.util
from pathlib import Path
from types import ModuleType

import numpy as np
import pandas as pd
import pytest
import torch

from dinoexplora_pilot.v2.patch import eligible_patches, key_rng
from dinoexplora_pilot.v2.ssl_qa import block_permutation, shuffle_blocks
from dinoexplora_pilot.v3 import representation as rep
from dinoexplora_pilot.v3 import stage02b
from dinoexplora_pilot.v3.fixtures02b import run_stage02b_fixtures
from dinoexplora_pilot.v3.stage02 import _mask, input_moments
from dinoexplora_pilot.views import preprocess

CHECKER = Path(__file__).resolve().parents[1] / "verification" / "v3_check_stage02b.py"


@pytest.fixture(scope="module")
def checker() -> ModuleType:
    """The Stage 2B checker loaded by path (it loads the Stage 2A and 1A checkers beside it)."""
    spec = importlib.util.spec_from_file_location("v3_check_stage02b", CHECKER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_stage02b_fixtures_pass() -> None:
    """Every hand-computed Stage 2B fixture passes."""
    table = run_stage02b_fixtures()
    assert len(table) >= 30 and (table.status == "PASS").all(), table[table.status != "PASS"]


def test_registered_pairs_and_shifts() -> None:
    """Rows first; whole-token shifts get a follow pair; every pair names known views."""
    assert [s[0] for s in stage02b.shift_labels([1, 16])] == ["row_1", "row_16", "col_1", "col_16"]
    specs = stage02b.pair_specs([1, 5, 8, 16])
    names = [p["pair"] for p in specs]
    assert len(names) == len(set(names)) == 20
    assert {"translate_row_16", "translate_col_16"} <= set(names) and "translate_row_8" not in names
    views = {"nominal_clean", "nominal_count_r1", "nominal_count_r2", "shuffled",
             *[f"{r}_clean" for r in stage02b.PHYSICAL_ROLES], *[s[0] for s in stage02b.shift_labels([1, 5, 8, 16])]}
    assert all(p["query"] in stage02b.QUERY_VIEWS and p["target"] in views for p in specs)


def test_checker_imports_no_production_code() -> None:
    """The independent checker reads files only: standard library, numpy, pandas, pyarrow, scipy and h5py."""
    tree = ast.parse(CHECKER.read_text())
    imported = {a.name.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    imported |= {n.module.split(".")[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    assert "dinoexplora_pilot" not in imported
    assert imported <= {"argparse", "hashlib", "importlib", "io", "json", "math", "multiprocessing", "sys", "time",
                        "collections", "concurrent", "pathlib", "types", "typing", "h5py", "numpy", "pandas",
                        "scipy"}


@pytest.mark.parametrize("alpha", [1.0, 2.1, 4.0, 4.2])
def test_checker_geometry_equals_production(checker: ModuleType, alpha: float) -> None:
    """Token validity, the common translation support, padded tokens and correspondences match production."""
    assert np.array_equal(checker.token_valid(alpha), eligible_patches(alpha))
    shifts = [(k, axis) for axis in (0, 1) for k in (1, 5, 8, 16)]
    assert np.array_equal(checker.common_support(alpha, shifts), rep.common_support(_mask(alpha), shifts))
    perm = block_permutation(0)
    for k, axis in shifts:
        assert np.array_equal(checker.padded(k, axis), rep.padded_tokens(k, axis))
        if k % 16 == 0:
            assert np.array_equal(checker.corr_of("follow", k, axis, perm), rep.correspondence("follow", k, axis))
    assert np.array_equal(checker.corr_of("permuted", 0, 0, perm), rep.correspondence("permuted", perm=perm))


def test_checker_keyed_draws_and_views_equal_production(checker: ModuleType) -> None:
    """Block permutation, token derangement, shifted and shuffled inputs and the model input match production."""
    assert np.array_equal(checker.shuffle_permutation(0), block_permutation(0))
    purpose = "v3-stage02b-token-derangement"
    assert np.array_equal(checker.cyclic_derangement(purpose), rep.derangement(256, key_rng(purpose, 0)))
    rng = np.random.default_rng(3)
    plane = (rng.gamma(0.3, 0.05, (256, 256)) * (rng.random((256, 256)) > 0.3)).astype(np.float32)
    x = preprocess(torch.from_numpy(plane))
    mine = checker.model_input(plane)
    assert np.allclose(mine, x.numpy(), atol=1e-6)
    assert all(abs(a - b) <= checker.INPUT_TOL for a, b in zip(checker.moments(mine), input_moments(x.numpy()),
                                                               strict=True))
    fill = stage02b.shift_fill()
    for k, axis in ((1, 0), (8, 1), (16, 0)):
        prod = rep.shift_tensor(x[None], k, axis, fill)[0].numpy()
        ours = np.stack([checker.move(mine[c], k, axis, float(fill[c])) for c in range(3)])
        assert np.allclose(ours, prod, atol=1e-6)
    perm = block_permutation(0)
    assert np.allclose(checker.shuffle_input(mine, perm), shuffle_blocks(x[None], perm)[0].numpy(), atol=1e-6)


def test_checker_strata_equal_production(checker: ModuleType) -> None:
    """Token strata from references and evidence tags (checker: tag codes) match production (tag names)."""
    rng = np.random.default_rng(4)
    refs = rng.uniform(0, 255, (40, 2))
    codes = rng.integers(0, 3, 40)
    valid = eligible_patches(4.2)
    names = np.array(["evidence", "mixed", "low_evidence"])[codes]
    assert np.array_equal(checker.strata_codes(refs, codes, valid), rep.token_strata(refs, names, valid))


def test_checker_pair_statistics_equal_production(checker: ModuleType) -> None:
    """Per-token pair statistics of a 7-frame cell recomputed by the checker match ``pair_stats``."""
    rng = np.random.default_rng(5)
    n, c = 7, 24
    base = torch.from_numpy(rng.normal(size=(n, c, 16, 16)).astype(np.float32))
    views = {"q": base, "t": base + 0.3 * torch.from_numpy(rng.normal(size=(n, c, 16, 16)).astype(np.float32))}
    blank = torch.from_numpy(rng.normal(size=(c, 16, 16)).astype(np.float32))
    mean = torch.from_numpy(rng.normal(size=(c, 16, 16)).astype(np.float32))
    donor = np.roll(np.arange(n), 1)
    cell = rep.cell_members(np.full(n, 4), np.full(n, 260))
    sigma = rep.derangement(256, key_rng("test", 0))
    perm = block_permutation(0)
    valid_q = np.tile(eligible_patches(4.2), (n, 1))
    valid_t = np.tile(~rep.padded_tokens(16, 0), (n, 1))
    for kind, k in (("same", 0), ("follow", 16), ("permuted", 0)):
        corr = rep.correspondence(kind, k, 0, perm)
        prod = rep.pair_stats(views["q"], views["t"], corr, valid_q, valid_t, donor, cell, sigma, blank,
                              mean[None].expand(n, -1, -1, -1))
        spec = {"query": "q", "target": "t", "corr": kind, "k": k, "axis": 0}
        grids = {"q": views["q"].numpy(), "t": views["t"].numpy(), "blank": blank.numpy(), "mean": mean.numpy()}
        ours = checker.panel_stats(grids, spec, {"q": valid_q, "t": valid_t}, np.arange(n), donor, perm, sigma)
        for key in rep.PAIR_STATS:
            a, b = ours[key], prod[key].astype(np.float64)
            assert np.array_equal(np.isfinite(a), np.isfinite(b)), (kind, key)
            ok = np.isfinite(a)
            assert np.allclose(a[ok], b[ok], atol=1e-6), (kind, key)
        assert np.array_equal(ours["valid"] > 0, prod["valid"] > 0)


def test_checker_token_statistics_equal_production(checker: ModuleType) -> None:
    """Effective rank, local variance, spatial-neighbour share and Gram drift match ``token_stats``."""
    rng = np.random.default_rng(6)
    z = torch.from_numpy(rng.normal(size=(3, 32, 16, 16)).astype(np.float32))
    z0 = z + 0.2 * torch.from_numpy(rng.normal(size=z.shape).astype(np.float32))
    valid = np.tile(eligible_patches(4.2), (3, 1))
    prod = rep.token_stats(z, valid, z0)
    for i in range(3):
        ours = checker.token_statistics(z[i].numpy(), valid[i], z0[i].numpy())
        for key, value in ours.items():
            assert abs(value - prod[key][i]) <= 1e-9 * max(1.0, abs(value)), key


def test_translation_worker_traces_a_moved_map() -> None:
    """A heatmap moved by 8 rows decodes on the moved support; its maxima follow and the follow correlation is 1."""
    alpha = 2.0
    shifts = ((8, 0),)
    rows, cols = np.indices((256, 256))
    h0 = np.zeros((256, 256), np.float32)
    for r, c in ((40, 60), (80, 200), (190, 90)):
        h0 = np.maximum(h0, np.exp(-0.5 * (np.hypot(rows - r, cols - c) / 1.5) ** 2).astype(np.float32))
    hk = rep.shift_array(h0, 8, 0, 0.0)
    base = stage02b._baseline((h0, alpha, shifts))
    primary = base[base[:, 2] >= 0.5, :2]
    out = stage02b._translate({"h0": h0, "hk": hk, "alpha": alpha, "shifts": shifts, "k": 8, "axis": 0,
                               "threshold": 0.5, "base": primary, "radius": 1.0})
    assert out["traced"] == 3 and out["follows"] == 3 and out["stays"] == 0
    assert out["corr_follow"] == pytest.approx(1.0) and out["corr_stay"] < 0.5
    support = rep.shift_array(rep.common_support(_mask(alpha), shifts), 8, 0, False)
    found = out["found"].astype(np.int64)
    assert support[found[:, 0], found[:, 1]].all()


def test_candidate_table_round_trip(tmp_path: Path) -> None:
    """Per-frame candidate arrays survive the table (int16 coordinates, float32 scores), empty frames included."""
    found = [np.array([[3.0, 4.0, 0.9], [10.0, 11.0, 0.2]]), np.empty((0, 3)), np.array([[7.0, 8.0, 0.6]])]
    t = stage02b.candidate_table(found)
    assert t.frame_index.tolist() == [0, 0, 2] and t["rank"].tolist() == [0, 1, 0]
    path = tmp_path / "c.parquet"
    t.to_parquet(path, index=False)
    back = stage02b._found_lists(path, 3)
    assert [len(b) for b in back] == [2, 0, 1]
    assert np.allclose(back[0], found[0].astype(np.float32).astype(np.float64))


def test_tp_distances_align_with_references(tmp_path: Path) -> None:
    """Operating-point match distances land on their references; unmatched references stay NaN."""
    refs = pd.DataFrame({"frame_index": [0, 0, 1], "ordinal": [0, 1, 0]})
    m = pd.DataFrame({"protocol": ["op_px2", "op_px2", "ordered_px2"], "logical_id": ["b", "a", "a"],
                      "ordinal": [0, 1, 0], "distance": [0.5, 1.25, 9.0], "unit": ["px", "px", "px"]})
    path = tmp_path / "m.parquet"
    m.to_parquet(path, index=False)
    d = stage02b.tp_distances(path, ["a", "b"], refs)
    assert np.isnan(d[0]) and d[1] == 1.25 and d[2] == 0.5
