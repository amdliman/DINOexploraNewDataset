"""Stage 4 online view sampler and trainer boundary, on the toy dataset of distinguishable frames (CPU)."""

import dataclasses
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from dinoexplora_pilot import smoke, stage04, views
from dinoexplora_pilot.config import load_config
from dinoexplora_pilot.counting import count_frame
from dinoexplora_pilot.stage04 import Settings, boundary_faults, count_moments, invalid_inputs, toy_routing, toy_summary
from dinoexplora_pilot.views import (
    SIGNS,
    QuartetSampler,
    StackCache,
    StepDataset,
    ViewError,
    decode_counts,
    decode_window,
    encoder_inputs,
    preprocess,
    stream_rng,
)


@pytest.fixture(scope="module")
def s() -> Settings:
    return stage04.settings(load_config())


@pytest.fixture(scope="module")
def toy(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Path, pd.DataFrame]]:
    """One toy dataset (6 logical keys: 2 specimens x 3 depths) shared by the module."""
    root = tmp_path_factory.mktemp("toy")
    yield root, stage04.write_toy_dataset(root)


def sampler(manifest: pd.DataFrame, arm: str, s: Settings, batch_size: int = 4,
            cache: StackCache | None = None) -> QuartetSampler:
    return QuartetSampler(manifest, arm, s.seed, batch_size, s.dose_range, cache or StackCache(s.cache_bytes))


def test_stream_rng_is_keyed_by_stream_seed_rank_and_key() -> None:
    draw = stream_rng("dose", 0, 0, 1, 0, "k", 2).random(3)
    np.testing.assert_array_equal(draw, stream_rng("dose", 0, 0, 1, 0, "k", 2).random(3))
    for other in (("counts", 0, 0, 1, 0, "k", 2), ("dose", 1, 0, 1, 0, "k", 2), ("dose", 0, 1, 1, 0, "k", 2),
                  ("dose", 0, 0, 2, 0, "k", 2), ("dose", 0, 0, 1, 1, "k", 2), ("dose", 0, 0, 1, 0, "k", 3)):
        assert not np.array_equal(draw, stream_rng(*other).random(3)), other
    with pytest.raises(ValueError, match="unknown stream"):
        stream_rng("noise", 0, 0)


def test_preprocess_is_the_project_window_with_dinov3_statistics_and_decodes_back() -> None:
    transforms = pytest.importorskip("dinov3.data.transforms")
    assert (views.OFFSET, views.CEILING) == (smoke.OFFSET, smoke.CEILING)
    assert views.IMAGENET_MEAN == transforms.IMAGENET_DEFAULT_MEAN and views.IMAGENET_STD == transforms.IMAGENET_DEFAULT_STD
    clean = np.random.default_rng(0).uniform(0, 1e-2, (256, 256)).astype(np.float32)
    clean[0, 0] = 5.0   # above the ceiling: clips to w = 1
    x = preprocess(torch.from_numpy(clean))
    assert x.shape == (3, 256, 256) and x.dtype == torch.float32
    window = decode_window(x)
    expected = np.clip(np.log1p(clean / smoke.OFFSET) / np.log1p(smoke.CEILING / smoke.OFFSET), 0, 1)
    assert np.abs(window - window[0]).max() <= views.CHANNEL_TOL
    np.testing.assert_allclose(window[0], expected, atol=1e-6)
    # Low counts decode back to integers from the float32 model input.
    scale = 9.49e6 / 50.0
    noisy = count_frame(clean, 50.0, 9.49e6, np.random.default_rng(1))
    decoded = decode_counts(decode_window(preprocess(torch.from_numpy(noisy)))[0], scale)
    low = decoded <= views.RESIDUAL_MAX_COUNT
    assert np.abs(decoded[low] - np.rint(decoded[low])).max() <= views.RESIDUAL_TOL


def test_epoch_order_tail_and_signs(toy: tuple[Path, pd.DataFrame], s: Settings) -> None:
    _, manifest = toy
    physical = sampler(manifest, "physical_fixed", s, batch_size=5)
    noise = sampler(manifest, "poisson_only", s, batch_size=5)
    keys = physical.logical_ids
    assert sorted(physical.order(0)) == keys and physical.order(0) != physical.order(1)
    assert physical.order(3) == noise.order(3)
    # 6 keys in batches of 5: the singleton tail is paired with the epoch's first key as a second visit.
    tail = physical.items(1)
    assert physical.updates_per_epoch == 2 and physical.fingerprint()["last_batch_size"] == 2
    assert tail["logical_id"].tolist() == [physical.order(0)[5], physical.order(0)[0]]
    assert tail["occurrence"].tolist() == [0, 1] and physical.items(2)["epoch"].iloc[0] == 1
    # Signs: balanced every epoch, alternating per key across epochs and between occurrences.
    for epoch in range(4):
        signs = [physical.sign(k, epoch) for k in keys]
        assert signs.count(SIGNS[0]) == signs.count(SIGNS[1]) == 3
    for k in keys:
        assert physical.sign(k, 0) != physical.sign(k, 1) and physical.sign(k, 0) != physical.sign(k, 0, 1)
        assert noise.sign(k, 2) == physical.sign(k, 2)


def test_toy_routing_both_arms(toy: tuple[Path, pd.DataFrame], s: Settings) -> None:
    _, manifest = toy
    routing, first = toy_routing(manifest, s)
    summary = toy_summary(routing)
    assert summary["passed"].all(), summary.T
    assert routing["routed"].all() and (routing["boundary_error"] == "").all()
    teacher, student = encoder_inputs(first["physical_fixed"])
    assert teacher.shape == (2, 4, 3, 256, 256) and student.shape == (4, 4, 3, 256, 256)
    # The teacher globals are slots 0-1 of the student tensor itself, not a copy.
    assert teacher.data_ptr() == student.data_ptr()


def test_replay_is_independent_of_cache_and_loader_workers(toy: tuple[Path, pd.DataFrame], s: Settings) -> None:
    _, manifest = toy
    reference = [sampler(manifest, "physical_fixed", s).batch(t).views["realized_sha256"].tolist() for t in (0, 1)]
    fresh = sampler(manifest, "physical_fixed", s, cache=StackCache(0))
    assert [fresh.batch(t).views["realized_sha256"].tolist() for t in (0, 1)] == reference
    loader = torch.utils.data.DataLoader(StepDataset(sampler(manifest, "physical_fixed", s), 2), batch_size=None,
                                         num_workers=2)
    assert [batch.views["realized_sha256"].tolist() for batch in loader] == reference


def test_boundary_rejects_each_fault_and_sampler_names_each_invalid_input(toy: tuple[Path, pd.DataFrame],
                                                                           s: Settings) -> None:
    root, manifest = toy
    faults = boundary_faults(manifest, s)
    assert faults["passed"].all(), faults[~faults["passed"]].to_dict("records")
    assert len(faults) == 8 and faults["raised"].sum() == 6
    invalid = invalid_inputs(manifest, root, s)
    assert invalid["passed"].all(), invalid[~invalid["passed"]].to_dict("records")
    assert len(invalid) == 13


def test_stack_cache_is_a_bounded_lru(toy: tuple[Path, pd.DataFrame]) -> None:
    _, manifest = toy
    stacks = manifest.drop_duplicates("candidate_id").head(3).to_dict("records")
    one = 256 * 256 * len(stage04.TOY_DEPTHS) * 4
    cache = StackCache(int(1.5 * one))
    for view in stacks:
        cache.stack(view)
    assert cache.info() == {"stacks": 1, "bytes": one, "max_bytes": int(1.5 * one), "hits": 0, "misses": 3,
                          "evictions": 2}
    cache.plane(stacks[-1])
    cache.stack(stacks[0])
    assert (cache.hits, cache.misses, cache.evictions) == (1, 4, 3)
    # A depth index that holds another depth is refused by name.
    with pytest.raises(ViewError, match=stacks[0]["view_id"]):
        cache.plane(stacks[0] | {"depth_A": 60})


def test_pool8_draws_a_keyed_candidate_per_visit(tmp_path: Path, s: Settings) -> None:
    manifest = stage04.write_toy_dataset(tmp_path, fields_per_role=2)
    with pytest.raises(ViewError, match="one candidate per slot"):
        sampler(manifest, "physical_fixed", s)
    with pytest.raises(ViewError, match="exactly one slot-0 baseline"):
        sampler(manifest, "poisson_only", s)
    pool = sampler(manifest, "physical_pool8", s)
    again = sampler(manifest, "physical_pool8", s)
    picks = {}
    for epoch in range(6):
        for k in pool.logical_ids:
            sign, chosen = pool.assign(k, epoch)
            assert [v["view_id"] for v in chosen] == [v["view_id"] for v in again.assign(k, epoch)[1]]
            assert [v["role"] for v in chosen] == ["baseline", sign, "astig_D", "alpha105_E"]
            for slot, view in enumerate(chosen):
                picks.setdefault((k, slot), set()).add(view["candidate_id"])
    # Both candidates of every slot are drawn over six visits for most keys (each visit is a fair coin).
    assert sum(len(c) == 2 for c in picks.values()) >= 0.75 * len(picks)
    encoder_inputs(pool.batch(0))


def test_sampler_refuses_unusable_settings(toy: tuple[Path, pd.DataFrame], s: Settings) -> None:
    _, manifest = toy
    with pytest.raises(ValueError, match="unknown arm"):
        sampler(manifest, "physical", s)
    with pytest.raises(ValueError, match="at least two"):
        sampler(manifest, "poisson_only", s, batch_size=1)
    with pytest.raises(ValueError, match="dose range"):
        QuartetSampler(manifest, "poisson_only", 0, 4, (3e7, 3e6), StackCache(0))
    with pytest.raises(ValueError, match="lacks columns"):
        sampler(manifest.drop(columns="field_id"), "poisson_only", s)
    with pytest.raises(ValueError, match="nonnegative"):
        sampler(manifest, "poisson_only", s).items(-1)


def test_count_moments_pass_one_draw_and_fail_two(toy: tuple[Path, pd.DataFrame], s: Settings) -> None:
    _, manifest = toy
    small = dataclasses.replace(s, quartet=(stage04.TOY_UUIDS[0], stage04.TOY_ALPHA, 40), moment_replicas=40)
    cache = StackCache(s.cache_bytes)
    once = count_moments(manifest, small, cache)
    assert len(once) >= 4 and once["passed"].all(), once

    def twice(clean: np.ndarray, probe_sum: float, dose: float, rng: np.random.Generator
              ) -> tuple[torch.Tensor, np.ndarray]:
        noisy = count_frame(count_frame(clean, probe_sum, dose, rng), probe_sum, dose, rng)
        return preprocess(torch.from_numpy(noisy)), noisy

    doubled = count_moments(manifest, small, cache, realize=twice)
    assert not doubled["passed"].any() and (doubled["var_ratio"] > 1.5).all()
