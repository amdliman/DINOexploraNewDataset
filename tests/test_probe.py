"""The one-layer detector, masked loss, fit order, isolated fresh fits and precision scopes (Stage 6), on CPU."""

import math

import pytest
import torch
from torch.nn import functional as F

from dinoexplora_pilot.probe import (
    HEAD_PARAMETERS,
    Detector,
    FreshFit,
    batch_sizes,
    canonical_head,
    check_weight,
    feature_precision,
    feature_scope,
    head_scope,
    masked_bce_sum,
    precision_flags,
    probe_order,
    tensor_sha256,
)
from dinoexplora_pilot.probe_targets import fingerprint
from dinoexplora_pilot.stage06 import explicit_bce, placement_fixture

OPTIMIZER = {"lr": 1e-3, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.0}


def _batch(n: int = 2, seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    features = torch.randn(n, 384, 16, 16, generator=g)
    target = torch.rand(n, 1, 256, 256, generator=g) * (torch.rand(n, 1, 256, 256, generator=g) > 0.97)
    eligible = torch.rand(n, 1, 256, 256, generator=g) > 0.2
    return features, target, eligible


def test_head_has_98560_parameters_and_the_stated_placement() -> None:
    head = Detector()
    assert sum(p.numel() for p in head.parameters()) == HEAD_PARAMETERS == 384 * 256 + 256
    logits, heatmap = head(torch.zeros(1, 384, 16, 16))
    assert logits.shape == heatmap.shape == (1, 1, 256, 256)
    fixture = placement_fixture()
    assert fixture["pixel"] == (35, 123) and fixture["nonzero_pixels"] == 1 and fixture["mapping_equal"]


def test_canonical_head_is_reproducible_and_seed_keyed() -> None:
    state = torch.random.get_rng_state()
    a, b = canonical_head(17), canonical_head(17)
    assert torch.equal(torch.random.get_rng_state(), state)
    assert tensor_sha256(a) == tensor_sha256(b) != tensor_sha256(canonical_head(18))
    assert not any(p.requires_grad for p in a.parameters())


def test_masked_bce_equals_float64_and_ignores_ineligible_pixels() -> None:
    _, target, eligible = _batch()
    logits = torch.randn(target.shape, generator=torch.Generator().manual_seed(1))
    loss_sum, count = masked_bce_sum(logits, target, eligible, 25.8)
    assert count == int(eligible.sum())
    assert float(loss_sum) / count == pytest.approx(explicit_bce(logits, target, eligible, 25.8), rel=1e-6)
    poisoned = logits.clone().requires_grad_(True)
    with torch.no_grad():
        poisoned[~eligible] = float("nan")
    poisoned_sum, _ = masked_bce_sum(poisoned, target, eligible, 25.8)
    poisoned_sum.backward()
    assert torch.equal(poisoned_sum.detach(), loss_sum) and float(poisoned.grad[~eligible].abs().max()) == 0.0
    with pytest.raises(ValueError, match="All detector pixels are masked"):
        masked_bce_sum(logits, target, torch.zeros_like(eligible), 25.8)
    with pytest.raises(ValueError, match="Boolean"):
        masked_bce_sum(logits, target, eligible.float(), 25.8)


def test_weight_refusals() -> None:
    ids = ["b", "a"]
    weight = {"training_ids_sha256": fingerprint(sorted(ids)), "frames": 2, "eligible_pixels": 10,
              "positive_mass": 2.0, "negative_mass": 8.0, "pos_weight": 4.0}
    check_weight(weight, ids)
    with pytest.raises(ValueError, match="disagree"):
        check_weight(weight, ["a", "c"])
    with pytest.raises(ValueError, match="positive mass"):
        check_weight(weight | {"positive_mass": 0.0, "negative_mass": 10.0, "pos_weight": math.inf}, ids)
    with pytest.raises(ValueError, match="disagrees"):
        check_weight(weight | {"pos_weight": 4.5}, ids)


def test_fit_order_is_a_keyed_permutation_with_the_tail_included() -> None:
    ids = [f"f{i:04d}" for i in range(1575)]
    first = probe_order(ids, 29, 0)
    assert sorted(first) == sorted(ids) and first == probe_order(list(reversed(ids)), 29, 0)
    assert first != probe_order(ids, 29, 1) and first != probe_order(ids, 30, 0)
    assert batch_sizes(1575, 64) == [64] * 24 + [39] and sum(batch_sizes(1575, 64)) == 1575
    with pytest.raises(ValueError, match="distinct"):
        probe_order(["a", "a"], 29, 0)


def test_fresh_fits_are_isolated_and_take_the_adamw_first_step() -> None:
    canonical = canonical_head(17)
    reference = tensor_sha256(canonical)
    features, target, eligible = _batch()
    a, b = FreshFit(canonical, OPTIMIZER, "cpu"), FreshFit(canonical, OPTIMIZER, "cpu")
    assert tensor_sha256(a.head) == tensor_sha256(b.head) == reference
    before = {n: p.detach().clone() for n, p in a.head.named_parameters()}
    record = a.step(features, target, eligible, 25.8)
    assert math.isfinite(record["loss"]) and record["eligible_pixels"] == int(eligible.sum())
    assert tensor_sha256(b.head) == tensor_sha256(canonical) == reference
    for name, p in a.head.named_parameters():
        g = p.grad.double()
        expected = -1e-3 * g / (g.abs() + 1e-8)
        assert float(((p.detach() - before[name]).double() - expected).abs().max()) <= 1e-7
    b.step(features, target, eligible, 25.8)
    assert tensor_sha256(a.head) == tensor_sha256(b.head)
    with pytest.raises(ValueError, match="gradients"):
        a.step(features.requires_grad_(True), target, eligible, 25.8)


def test_precision_scopes_set_and_restore_flags() -> None:
    outside = precision_flags("cpu")
    with feature_scope("cpu", feature_precision("cpu", "tf32")):
        inside = precision_flags("cpu")
        assert inside["matmul_fp32_precision"] == inside["conv_fp32_precision"] == "ieee"
        assert not inside["autocast"]
    with head_scope("cpu"):
        assert precision_flags("cpu")["matmul_fp32_precision"] == "ieee"
    assert precision_flags("cpu") == outside
    assert feature_precision("cpu", "tf32") == "fp32" and feature_precision("cuda", "tf32") == "tf32"
    with pytest.raises(ValueError, match="feature precision"), feature_scope("cpu", "bf16"):
        pass


def test_pixel_shuffle_matches_the_explicit_formula() -> None:
    grid = torch.arange(256 * 4, dtype=torch.float32).reshape(1, 256, 2, 2)
    out = F.pixel_shuffle(grid, 16)[0, 0]
    for h, w, i, j in ((0, 0, 0, 0), (1, 0, 3, 5), (0, 1, 15, 15), (1, 1, 7, 2)):
        assert out[16 * h + i, 16 * w + j] == grid[0, 16 * i + j, h, w]
