"""V2 Stage 4: masked-patch objective, masks, V1 parity, gradients, restart, loader and budget tables (CPU, FP32).

Tests that build a model read the checkpoint (``weights``) and use reduced heads (DINO head 64 prototypes, patch head
32) on V1's toy dataset (batch 4), so a CPU update takes seconds. The production heads, real batches, BF16 and the
deterministic-kernel parity run in the GPU job (``verify_ssl``).
"""

import copy
import json
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch

from dinoexplora_pilot import pilot, stage04, stage05
from dinoexplora_pilot.backbone import build_backbone
from dinoexplora_pilot.ssl import SSLTrainer, build_optimizer, build_schedules, build_ssl_model
from dinoexplora_pilot.v2 import cohort, dataplan
from dinoexplora_pilot.v2 import stage04 as v2s4
from dinoexplora_pilot.v2 import stage04_report as report
from dinoexplora_pilot.v2.common import load_v2_config
from dinoexplora_pilot.v2.loader import InstrumentedSteps, TimedStackCache, passthrough
from dinoexplora_pilot.v2.patch import (
    LAST_LAYERS,
    N_PATCHES,
    PatchMasker,
    PatchSettings,
    build_model,
    eligible_patches,
    new_trainer,
    v2_losses,
)
from dinoexplora_pilot.v2.ssl_qa import block_permutation, effective_rank, qa_flags, shift_index, shuffle_blocks
from dinoexplora_pilot.views import QuartetBatch, QuartetSampler, StackCache, StepDataset

CFG = load_v2_config()
V1 = cohort.v1_config(CFG)
S5 = stage05.settings(V1)
TOTAL = 500
PATCH = PatchSettings(1.0, 0.3, {"n_prototypes": 32, "hidden_dim": 64, "bottleneck_dim": 32, "nlayers": 3}, 0.1)


def reduced_v1() -> dict[str, Any]:
    """V1's config with a reduced DINO head (fixture only)."""
    cfg = copy.deepcopy(V1)
    cfg["model"]["head"] = {"n_prototypes": 64, "hidden_dim": 64, "bottleneck_dim": 32, "nlayers": 3}
    return cfg


@pytest.fixture(scope="module")
def toy(tmp_path_factory: pytest.TempPathFactory) -> Iterator[dict[str, Any]]:
    """V1's toy dataset: the check arm's sampler (batch 4: 4 + 2 examples per epoch) and its first batches."""
    manifest = stage04.write_toy_dataset(tmp_path_factory.mktemp("toy"))
    sampler = QuartetSampler(manifest, S5.arm, 0, 4, S5.dose_range, StackCache(0))
    yield {"manifest": manifest, "sampler": sampler, "batches": {t: sampler.batch(t) for t in range(4)}}


def make_trainer(cfg: dict[str, Any], patch: PatchSettings | None, sampler: QuartetSampler) -> Any:
    schedules = build_schedules(cfg["model"], TOTAL, 32)
    masker = PatchMasker(sampler.logical_ids, 0, PATCH.mask_ratio) if patch is not None else None
    return new_trainer(cfg, 0, schedules, torch.device("cpu"), "fp32", patch, masker)


# ---------------------------------------------------------------------------------------------------------------------
# Arithmetic and masks (no checkpoint)
# ---------------------------------------------------------------------------------------------------------------------


def test_hand_indexed_patch_loss_and_sinkhorn_fixtures_pass() -> None:
    hand, arrays = v2s4.hand_fixture()
    assert hand["passed"].all(), hand.loc[~hand["passed"], ["quantity", "observed", "expected"]].to_string()
    assert arrays["hand_mask"].sum() == 5
    # Twice in one process: the one-rank gloo group uses an in-process store.
    for _ in range(2):
        sink, _ = v2s4.sinkhorn_fixture(S5.sinkhorn_abs, 3)
        assert sink["passed"].all(), sink.to_string()


def test_every_patch_centre_is_eligible_and_masks_are_keyed(toy: dict[str, Any]) -> None:
    # A7's site rule at the patch centres: the direct-beam disc around (128, 128) reaches the nearest centres at 4 mrad.
    eligible = {alpha: int(eligible_patches(alpha).sum()) for alpha in (1.0, 1.05, 2.0, 2.1, 4.0, 4.2)}
    assert eligible == {1.0: 256, 1.05: 256, 2.0: 256, 2.1: 256, 4.0: 255, 4.2: 253}
    assert not eligible_patches(4.2)[[120, 135, 136]].any()
    masker = PatchMasker(toy["sampler"].logical_ids, 0, 0.3)
    table = v2s4.masker_fixture(masker, toy["batches"][0], 0.3)
    assert table["passed"].all(), table.to_string()
    again = PatchMasker(list(reversed(toy["sampler"].logical_ids)), 0, 0.3).batch(toy["batches"][0])
    assert again.digest() == masker.batch(toy["batches"][0]).digest()   # independent of the key order given


# ---------------------------------------------------------------------------------------------------------------------
# Models and updates (checkpoint)
# ---------------------------------------------------------------------------------------------------------------------


@pytest.mark.weights
def test_patch_head_keeps_v1_initialization() -> None:
    cfg = reduced_v1()
    v1_model, _ = build_ssl_model(cfg, 0, "cpu")
    state = torch.get_rng_state()
    control, _ = build_model(cfg, 0, "cpu", None)
    treatment, report_ = build_model(cfg, 0, "cpu", PATCH)
    assert torch.equal(state, torch.get_rng_state())
    assert stage05.state_digest(control) == stage05.state_digest(v1_model)
    for side in ("student", "teacher"):
        for module in ("backbone", "dino_head"):
            assert (stage05.state_digest(getattr(treatment, side)[module])
                    == stage05.state_digest(getattr(v1_model, side)[module]))
    assert stage05.state_digest(treatment.student["patch_head"]) == stage05.state_digest(treatment.teacher["patch_head"])
    assert not treatment.student["backbone"].mask_token.requires_grad
    assert report_["patch_head_seed"] > 0


@pytest.mark.weights
def test_global_control_update_is_v1_bit_for_bit(toy: dict[str, Any]) -> None:
    cfg = reduced_v1()
    schedules = build_schedules(cfg["model"], TOTAL, 32)
    model, _ = build_ssl_model(cfg, 0, "cpu")
    v1 = SSLTrainer(model, build_optimizer(model, cfg["model"]["optim"]), schedules, precision="fp32",
                    clip_grad=float(cfg["model"]["optim"]["clip_grad"]))
    v2 = make_trainer(cfg, None, toy["sampler"])
    records = {}
    for name, trainer in (("v1", v1), ("v2", v2)):
        trainer.update_index = S5.update_index
        records[name] = [v2s4._step_record(trainer, toy["batches"][t]) for t in (0, 1)]
    for a, b in zip(records["v1"], records["v2"], strict=True):
        rows = pd.DataFrame(v2s4._compare(a, b))
        assert rows["bitwise"].all(), rows.to_string()


@pytest.mark.weights
def test_masked_tokens_route_to_the_masked_slot_of_the_same_example(toy: dict[str, Any]) -> None:
    trainer = make_trainer(reduced_v1(), PATCH, toy["sampler"])
    batch = toy["batches"][0]
    masks = trainer.masker.batch(batch)
    x = batch.x
    with torch.no_grad():
        _, terms = v2_losses(trainer.model, x, 0.05, "fp32", masks, PATCH)
        offset = 0
        for p in range(x.shape[1]):
            g, m = int(masks.slots[p]), torch.from_numpy(masks.masks[p])
            teacher = trainer.model.teacher["backbone"].forward_features(x[g, p:p + 1])["x_norm_patchtokens"][0]
            student = trainer.model.student["backbone"].forward_features(
                x[g, p:p + 1], masks=m[None])["x_norm_patchtokens"][0]
            n = int(m.sum())
            assert torch.allclose(terms["patch_teacher_tokens"][offset:offset + n], teacher[m], atol=1e-4)
            assert torch.allclose(terms["patch_student_tokens"][offset:offset + n], student[m], atol=1e-4)
            assert (terms["patch_slot"][offset:offset + n] == g).all()
            offset += n
    assert offset == len(terms["patch_image"]) == x.shape[1] * round(0.3 * N_PATCHES)
    assert torch.allclose(terms["patch_teacher_probs"].sum(dim=1), torch.ones(offset), atol=1e-6)


@pytest.mark.weights
def test_treatment_update_gradients_ema_freeze_and_skips(toy: dict[str, Any]) -> None:
    cfg = reduced_v1()
    original = build_backbone(cfg["backbone"])[0]
    trainer = make_trainer(cfg, PATCH, toy["sampler"])
    trainer.update_index = S5.update_index
    tensors, checks, metrics = stage05.permitted_update(trainer, toy["batches"][0], original, S5.sinkhorn_abs)
    assert checks["passed"].all(), checks.loc[~checks["passed"], ["check", "observed"]].to_string()
    head = tensors[tensors["name"].str.startswith("patch_head.")]
    assert len(head) and head["student_changed"].all() and head["teacher_changed"].all()
    assert metrics["masked_tokens"] == toy["batches"][0].x.shape[1] * round(0.3 * N_PATCHES)

    trainer = make_trainer(cfg, PATCH, toy["sampler"])
    for clock, frozen in ((7, True), (8, False)):
        trainer.update_index = clock
        params = {n: p for n, p in trainer.model.student.named_parameters() if n.startswith(LAST_LAYERS)}
        before = {n: p.detach().clone() for n, p in params.items()}
        assert trainer.step(toy["batches"][clock % 2]).applied
        changed = [not torch.equal(p.detach(), before[n]) for n, p in params.items()]
        assert (not any(changed)) if frozen else all(changed)
    for module in ("dino_head", "patch_head"):
        rows = v2s4.skipped_update(trainer, toy["batches"][0], module)
        assert all(r["passed"] for r in rows), rows


@pytest.mark.weights
def test_restart_from_a_committed_checkpoint_continues_bit_for_bit(toy: dict[str, Any], tmp_path: Path) -> None:
    cfg = reduced_v1()
    straight = make_trainer(cfg, PATCH, toy["sampler"])
    for t in range(3):
        assert straight.step(toy["batches"][t]).applied
    first = make_trainer(cfg, PATCH, toy["sampler"])
    assert first.step(toy["batches"][0]).applied
    root = tmp_path / "global_patch" / "seed0"
    paths = pilot.RunPaths(root, root / "latest.json", root / "checkpoints", root / "snapshots", root / "milestones",
                           root / "logs", root / "best", root / "restart.csv", root / "ranking.csv")
    meta = {"update_index": first.update_index, "model_sha256": stage05.state_digest(first.model),
            "optimizer_sha256": pilot.optimizer_digest(first.optimizer)}
    record = pilot.commit_latest(paths, first, meta)
    run = SimpleNamespace(trainer=lambda arm: make_trainer(cfg, PATCH, toy["sampler"]))
    resumed = v2s4.restore(run, "global_patch", paths, record)
    for t in (1, 2):
        assert resumed.step(toy["batches"][t]).applied
    assert stage05.state_digest(resumed.model) == stage05.state_digest(straight.model)
    assert pilot.optimizer_digest(resumed.optimizer) == pilot.optimizer_digest(straight.optimizer)


# ---------------------------------------------------------------------------------------------------------------------
# Loader instrumentation
# ---------------------------------------------------------------------------------------------------------------------


def test_instrumented_loader_returns_v1_batches(toy: dict[str, Any]) -> None:
    sampler = QuartetSampler(toy["manifest"], S5.arm, 0, 4, S5.dose_range, TimedStackCache(0))
    batch, stats, reads = InstrumentedSteps(sampler, 4)[1]
    reference = toy["sampler"].batch(1)
    assert pilot.batch_digests(batch) == pilot.batch_digests(reference) and torch.equal(batch.x, reference.x)
    assert stats["batch_misses"] == len(reads) > 0 and all(r["seconds"] > 0 for r in reads)
    assert stats["cum_bytes"] <= max(r["bytes"] for r in reads)   # a cap of 0 keeps the newest stack only
    v1_loader = torch.utils.data.DataLoader(StepDataset(toy["sampler"], 4), batch_size=None, sampler=range(4),
                                            num_workers=2)
    v2_loader = torch.utils.data.DataLoader(InstrumentedSteps(sampler, 4), batch_size=None, sampler=range(4),
                                            num_workers=2, collate_fn=passthrough)
    for a, (b, _, _) in zip(v1_loader, v2_loader, strict=True):
        assert isinstance(b, QuartetBatch) and pilot.batch_digests(a) == pilot.batch_digests(b)


# ---------------------------------------------------------------------------------------------------------------------
# Timing, budget and QA helpers
# ---------------------------------------------------------------------------------------------------------------------


def synthetic_logs(ratio: float = 1.25) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    rows = []
    for cycle, (start, stop) in {1: (0, 250), 2: (250, 500)}.items():
        for arm, factor in (("global", 1.0), ("global_patch", ratio)):
            for step in range(start, stop):
                base = 0.36 * (1 + 0.05 * rng.standard_normal())
                rows.append({"arm": arm, "cycle": cycle, "segment": cycle, "step": step, "epoch": step // 50,
                             "step_seconds": base * factor, "wait_seconds": 0.001, "verify_seconds": 0.01})
    return pd.DataFrame(rows)


def test_steady_state_exclusions_and_the_paired_bootstrap() -> None:
    timing = report.timing_table(synthetic_logs(), {1: (0, 250), 2: (250, 500)}, 50, 1)
    excluded = timing[(timing["arm"] == "global") & timing["excluded"]]
    assert set(excluded["step"]) == {*range(50), 249, *range(250, 300), 499}
    assert excluded.set_index("step").loc[250, "reason"] == "first update after the restart"
    q1 = report.ratio_bootstrap(timing, 500, 0)
    assert q1["epochs"] == [1, 2, 3, 4, 6, 7, 8, 9]
    assert q1["ratio_low"] < q1["ratio"] < q1["ratio_high"] and abs(q1["ratio"] - 1.25) < 0.02
    cost = report.patch_cost(timing, pd.DataFrame(columns=["arm", "cycle", "peak_allocated_gb", "peak_reserved_gb"]),
                             500, 0, 0.365, {"mean": 0.36, "median": 0.36, "updates": 396, "wait_mean": 0.0}, 1.3)
    assert "patch factor f: ratio of steady means (patch / control)" in set(cost["quantity"])


def test_measured_matrix_reproduces_stage3_and_the_closed_form() -> None:
    stage3_dir = Path(CFG["ssl_v2"]["stage3_verified"])
    design = report.matrix_design(json.loads((stage3_dir / "stage.json").read_text()))
    rates = dataplan.evidence_rates(CFG)
    matrix = report.measured_matrix(CFG, design, rates, [{"basis": "v1", "ssl_step_s": rates["ssl_step_s"],
                                                          "patch_factor": 1.3, "waits": None}], int(2.5e9))
    verified = pd.read_csv(stage3_dir / "run_matrix.csv")
    verified = verified[verified["rates"] == "v1"].reset_index(drop=True)
    assert np.allclose(matrix["total_gpu_h"], verified["total_gpu_h"], rtol=0, atol=1e-12)
    totals = report.matrix_totals(matrix).iloc[0]
    assert abs(totals["total_gpu_h"] - totals["formula_total_gpu_h"]) < 1e-9
    assert abs(totals["total_gpu_h"] - 5.142277805344849) < 1e-9
    assert set(matrix.loc[matrix["families"] == 63, "cache_regime"]) == {"exceeds"}
    assert set(matrix.loc[(matrix["families"] == 21) & (matrix["experiment"] == "core"), "cache_regime"]) == {"fits"}


def test_qa_transforms_and_flags() -> None:
    x = torch.arange(2 * 3 * 256 * 256, dtype=torch.float32).reshape(2, 3, 256, 256)
    perm = block_permutation(0)
    shuffled = shuffle_blocks(x, perm)
    j = 37
    r, c, pr, pc = j // 16, j % 16, perm[j] // 16, perm[j] % 16
    assert torch.equal(shuffled[..., pr * 16:(pr + 1) * 16, pc * 16:(pc + 1) * 16], x[..., r * 16:(r + 1) * 16,
                                                                                         c * 16:(c + 1) * 16])
    rolled = torch.roll(x, shifts=16, dims=-1)
    dest = shift_index(1)[j]
    assert torch.equal(rolled[..., (dest // 16) * 16:(dest // 16 + 1) * 16, (dest % 16) * 16:(dest % 16 + 1) * 16],
                       x[..., r * 16:(r + 1) * 16, c * 16:(c + 1) * 16])
    assert abs(effective_rank(torch.cat([torch.eye(8), -torch.eye(8)])) - 8) < 1e-6   # centred: 8 equal axes
    summary = pd.DataFrame([
        {"arm": "a", "update": 0, "metric": "rank_cls_features", "value": 100.0},
        {"arm": "a", "update": 0, "metric": "between_material_top1", "value": 0.1},
        {"arm": "a", "update": 500, "metric": "rank_cls_features", "value": 10.0},
        {"arm": "a", "update": 500, "metric": "between_material_top1", "value": 0.3}])
    flags = qa_flags(summary, 0.5, 0.05, 0.5).set_index("update")
    assert not flags.loc[0, "collapse"] and flags.loc[500, "collapse"] and flags.loc[500, "absolute_position"]
    # prototypes used are judged against step 0, not against the 65,536 prototypes a few QA tokens can never fill
    heads = pd.DataFrame([{"arm": "a", "update": u, "metric": m, "value": v} for u, used in [(0, 6.0), (250, 6.0),
                                                                                           (500, 2.0)]
                          for m, v in [("dino_head_prototypes_used", used), ("dino_head_prototypes", 65536.0)]])
    flags = qa_flags(heads, 0.5, 0.05, 0.5).set_index("update")
    assert flags["collapse"].tolist() == [False, False, True]
