"""Stage 5 SSL objective, schedules and update on the CPU (FP32).

Tests that build the model read the checkpoint (``weights``) and use a **reduced-head fixture** (64 prototypes, hidden
64, bottleneck 32) on toy batches (Stage 4 toy dataset, batch 4), so a CPU update takes seconds. The production head
(65,536 prototypes) and real batches are exercised by the Stage 5 notebook on a GPU.
"""

import copy
import dataclasses
import math
from collections.abc import Iterator
from typing import Any

import numpy as np
import pytest
import torch
from dinov3.loss.dino_clstoken_loss import DINOLoss
from dinov3.loss.koleo_loss import KoLeoLoss

from dinoexplora_pilot import stage04, stage05
from dinoexplora_pilot.backbone import build_backbone
from dinoexplora_pilot.config import load_config
from dinoexplora_pilot.ssl import (
    PAIRS,
    build_optimizer,
    build_schedules,
    build_ssl_model,
    combine_losses,
    koleo_pools,
    precision_scope,
)
from dinoexplora_pilot.views import QuartetBatch, QuartetSampler, StackCache, ViewError

CFG = load_config()
S = stage05.settings(CFG)
TOTAL = 500   # the pilot horizon: 10 epochs x 50 updates


def reduced_cfg() -> dict[str, Any]:
    """The project config with a reduced DINO head (fixture only; never used for the Stage 5 checks)."""
    cfg = copy.deepcopy(CFG)
    cfg["model"]["head"] = {"n_prototypes": 64, "hidden_dim": 64, "bottleneck_dim": 32, "nlayers": 3}
    return cfg


@pytest.fixture(scope="module")
def toy_batches(tmp_path_factory: pytest.TempPathFactory) -> Iterator[dict[int, QuartetBatch]]:
    """Both updates of toy epoch 0 (4 + 2 examples) of the check arm."""
    root = tmp_path_factory.mktemp("toy")
    sampler = QuartetSampler(stage04.write_toy_dataset(root), S.arm, S.seed, 4, S.dose_range, StackCache(0))
    yield {0: sampler.batch(0), 1: sampler.batch(1)}


def test_sinkhorn_and_the_six_pair_loss_match_the_explicit_calculation() -> None:
    gen = torch.Generator().manual_seed(0)
    batch, prototypes, dim = 8, 32, 16
    student_logits = torch.randn(4, batch, prototypes, generator=gen)
    teacher_logits = torch.randn(2 * batch, prototypes, generator=gen)
    cls = torch.randn(2, batch, dim, generator=gen)
    dino_loss, koleo_loss = DINOLoss(prototypes, student_temp=0.1), KoLeoLoss()
    probs = dino_loss.sinkhorn_knopp_teacher(teacher_logits, teacher_temp=0.05, n_iterations=3)
    explicit = stage05.explicit_sinkhorn(teacher_logits, 0.05)
    assert torch.allclose(probs.double(), explicit, rtol=0, atol=1e-6)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(2 * batch), atol=1e-6)

    targets = probs.unflatten(0, (2, batch))
    total, terms = combine_losses(student_logits, targets, cls, dino_loss, koleo_loss, 0.1)
    six = torch.stack([stage05.explicit_cross_entropy(student_logits[s], targets[t], 0.1) for t, s in PAIRS]).mean()
    koleo = [stage05.explicit_koleo(c)[0] for c in cls]
    assert math.isclose(terms["dino"].item(), six.item(), rel_tol=1e-6)
    assert math.isclose(terms["koleo_0"].item(), koleo[0].item(), rel_tol=1e-6)
    assert math.isclose(total.item(), (six + 0.1 * (koleo[0] + koleo[1])).item(), rel_tol=1e-6)
    # The global and local terms are weighted 2:4 (not equally), and the two global pairs exclude each view itself.
    assert not math.isclose(terms["dino"].item(), ((terms["dino_global"] + terms["dino_local"]) / 2).item(),
                            rel_tol=1e-4)
    with_diagonal = torch.stack([stage05.explicit_cross_entropy(student_logits[s], targets[t], 0.1)
                                 for t in range(2) for s in range(4)]).mean()
    assert not math.isclose(terms["dino"].item(), with_diagonal.item(), rel_tol=1e-3)


def test_schedules_round_like_the_reference_and_equal_dinov3() -> None:
    schedules = build_schedules(CFG["model"], TOTAL, S.batch_size)
    table = stage05.schedule_checks(CFG, schedules, TOTAL, S)
    assert table["passed"].all(), table.loc[~table["passed"], ["check", "observed"]].to_string()
    assert stage05.schedule_steps(CFG["model"], TOTAL) == {"lr_warmup": 25, "teacher_temp_warmup": 75,
                                                            "prototype_freeze": 8}
    assert math.isclose(schedules["lr"][24], 1e-3 * math.sqrt(32 / 1024))


def test_bf16_is_refused_off_cuda_and_tf32_flags_are_restored() -> None:
    before = torch.backends.cuda.matmul.fp32_precision
    with pytest.raises(ValueError, match="CUDA"), precision_scope("bf16", "cpu"):
        pass
    with precision_scope("fp32", "cpu"):
        assert torch.backends.cuda.matmul.fp32_precision == "ieee"
    assert torch.backends.cuda.matmul.fp32_precision == before


def test_a_single_example_koleo_pool_is_refused(toy_batches: dict[int, QuartetBatch]) -> None:
    batch = toy_batches[1]
    assert koleo_pools(batch) == 2
    views = batch.views.copy()
    views["logical_id"] = views["logical_id"].iloc[0]
    with pytest.raises(ViewError, match="at least 2"):
        koleo_pools(dataclasses.replace(batch, views=views))


@pytest.mark.weights
def test_initial_model_equals_pretrained_and_optimizer_holds_the_trainables() -> None:
    cfg = reduced_cfg()
    original = build_backbone(cfg["backbone"])[0]
    model, _ = build_ssl_model(cfg, seed=0, device="cpu")
    again, _ = build_ssl_model(cfg, seed=0, device="cpu")
    assert stage05.state_digest(model) == stage05.state_digest(again)
    x = torch.randn(2, 3, 64, 64, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        reference = original.forward_features(x)["x_norm_patchtokens"]
        for encoder in (model.student["backbone"], model.teacher["backbone"]):
            assert torch.equal(encoder.forward_features(x)["x_norm_patchtokens"], reference)
    assert model.training and not model.teacher.training
    optimizer = build_optimizer(model, cfg["model"]["optim"])
    held = {id(p) for group in optimizer.param_groups for p in group["params"]}
    assert held == {id(p) for p in model.student.parameters() if p.requires_grad}
    assert [len(g["params"]) for g in optimizer.param_groups if g["is_last_layer"]] == [2]


@pytest.mark.weights
def test_permitted_update_then_skipped_update(toy_batches: dict[int, QuartetBatch]) -> None:
    cfg = reduced_cfg()
    original = build_backbone(cfg["backbone"])[0]
    model, _ = build_ssl_model(cfg, seed=0, device="cpu")
    trainer = stage05.make_trainer(cfg, model, TOTAL, S, "fp32")
    _, checks, metrics = stage05.permitted_update(trainer, toy_batches[0], original, S.sinkhorn_abs)
    assert checks["passed"].all(), checks.loc[~checks["passed"], ["check", "observed"]].to_string()
    assert metrics["update_index"] == S.update_index and np.isfinite(metrics["loss"])
    skipped, skipped_metrics = stage05.skipped_update(trainer, toy_batches[1])
    assert skipped["passed"].all(), skipped.loc[~skipped["passed"], ["check", "observed"]].to_string()
    assert "loss" in skipped_metrics["non_finite"]
    assert trainer.update_index == S.update_index + 1
