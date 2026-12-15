"""V2 Stage 4 ``verify_ssl``: the masked-patch objective, V1 parity, a 500-update pilot per arm, cost and loader.

One GPU job (``python -m dinoexplora_pilot.v2 verify_ssl --config configs/pilot_v2.yaml``) on the 21 cached V1
training families, V1's ``physical_fixed`` sampler at SSL seed 0:

1. **Fixtures (CPU):** a hand-indexed patch example (routing, per-image mean, empty mask, permuted targets, gradient),
   the local-count Sinkhorn-Knopp against float64 arithmetic and the pinned function in a one-rank ``gloo`` group, and
   the mask keys (slot balance, independence of doses and row order).
2. **Identity and parity:** V1's schedules; the global part of both arms' initial models equals V1's
   ``build_ssl_model``; the global control's update equals V1's ``SSLTrainer`` update bit for bit (logged scalars,
   gradients, post-step student and teacher, AdamW), with a V1-against-V1 repeat as the floor, in the production
   kernels and again with deterministic kernels (SDPA math backend, deterministic algorithms).
3. **Gradients:** the treatment's update at a nonzero LR measured tensor by tensor (V1 Stage 5's checks), the patch
   loss alone, the prototype freeze of both heads, skipped non-finite updates, the masked-patch arithmetic on V1's
   tail batch (saved for the independent check), and the preflight (full and tail batch, memory, time).
4. **Pilot:** per arm two 250-update cycles, each in a fresh DataLoader, in the order control, treatment, control,
   treatment; between the cycles each arm is restored from its committed checkpoint into a fresh trainer and its
   boundary probe compared. Spatial QA of the EMA teacher at 0, 250 and 500 updates.
5. **Loader:** per-worker cache counters and per-miss read times through the pilot, then loader-only benchmarks.
6. **Tables, figures and checks** V2-04A (objective) and V2-04B (training, restart, QA, budget).

.. code-block:: python

    result = run_verify_ssl("configs/pilot_v2.yaml")
    result["checks"]   # {'V2-04A': 'PASS', 'V2-04B': 'PASS'}
"""

import contextlib
import copy
import gc
import json
import math
import os
import platform
import sys
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import Tensor, nn

from dinoexplora_pilot import pilot, stage05
from dinoexplora_pilot.audit import sha256_file
from dinoexplora_pilot.backbone import build_backbone
from dinoexplora_pilot.reporting import CheckRow
from dinoexplora_pilot.ssl import (
    SCHEDULES,
    SSLTrainer,
    build_optimizer,
    build_schedules,
    build_ssl_model,
    schedule_steps,
    schedule_table,
)
from dinoexplora_pilot.stage05 import state_digest
from dinoexplora_pilot.v2 import cohort, dataplan
from dinoexplora_pilot.v2 import stage04_report as report
from dinoexplora_pilot.v2.common import (
    V2Roots,
    fingerprint,
    load_v2_config,
    v2_roots,
    write_csv,
    write_stage,
)
from dinoexplora_pilot.v2.loader import (
    InstrumentedSteps,
    TimedStackCache,
    classify_reads,
    loader_benchmark,
    memory_limits,
    miss_parts,
    page_cache_check,
    passthrough,
    throughput,
)
from dinoexplora_pilot.v2.patch import (
    HEAD_INIT_SCHEME,
    LAST_LAYERS,
    MASK_SCHEME,
    N_PATCHES,
    BatchMasks,
    PatchMasker,
    PatchSettings,
    PatchTrainer,
    eligible_patches,
    gather_rows,
    local_sinkhorn,
    masked_patch_loss,
    new_trainer,
    patch_settings,
    pinned_sinkhorn_one_rank,
    v2_losses,
)
from dinoexplora_pilot.v2.ssl_qa import qa_flags, spatial_qa
from dinoexplora_pilot.views import QuartetBatch, QuartetSampler, load_training_manifest
from dinoexplora_pilot.views import tensor_sha256 as bytes_sha256

STAGE = 4
TITLE = "SSL objective: V1-parity global control, masked-patch loss, 500-update pilot, cost and loader"
ARMS = report.ARMS
IDENTITY = ("examples", "epoch", "ids_sha256", "signs_sha256", "doses_sha256", "views_sha256", "realized_sha256")
FP32_REL = 1e-6   # FP32 loss arithmetic (the pinned lossfunc casts to float32) against a float64 reference
SOURCES = ("ssl.py", "views.py", "pilot.py", "stage05.py", "v2/patch.py", "v2/loader.py", "v2/ssl_qa.py",
           "v2/stage04.py", "v2/stage04_report.py")


class Refused(RuntimeError):
    """The job cannot run as configured (wrong device, missing evidence, patch arm out of memory)."""


@dataclass(frozen=True)
class Stage4:
    """Settings of config section ``ssl_v2``.

    .. code-block:: python

        st = stage4_settings(cfg)
        st.patch.weight, st.workers   # 1.0, 8
    """

    run_id: str
    v1_run: Path
    v1_schedules: Path
    stage3_verified: Path
    arm: str
    seed: int
    gpu_name: str
    patch: PatchSettings
    workers: int
    cache_bytes: int
    order: tuple[str, ...]
    preflight_steps: tuple[int, ...]
    warm_updates: int
    exclude_first: int
    exclude_last: int
    draws: int
    boot_seed: int
    benchmarks: tuple[Mapping[str, Any], ...]
    page_cache_files: int
    qa: Mapping[str, Any]
    smoke: Mapping[str, Any] | None


def stage4_settings(cfg: Mapping[str, Any]) -> Stage4:
    """Read and check ``ssl_v2``.

    Raises
    ------
    ValueError
        If the cycle order is not one control and one treatment, or the preflight lacks batch 0.

    .. code-block:: python

        st = stage4_settings(load_v2_config())
    """
    s = cfg["ssl_v2"]
    order = tuple(s["pilot"]["order"])
    if sorted(order) != sorted(ARMS):
        raise ValueError(f"ssl_v2.pilot.order {order} must hold {ARMS} once each")
    steps = tuple(int(t) for t in s["preflight"]["steps"])
    if 0 not in steps:
        raise ValueError("ssl_v2.preflight.steps needs batch 0 (the warm-up update)")
    timing = s["timing"]
    return Stage4(run_id=str(s["run_id"]), v1_run=Path(s["v1_run"]), v1_schedules=Path(s["v1_schedules"]),
                  stage3_verified=Path(s["stage3_verified"]), arm=str(s["arm"]), seed=int(s["seed"]),
                  gpu_name=str(s["gpu_name"]), patch=patch_settings(s["patch"]), workers=int(s["pilot"]["workers"]),
                  cache_bytes=int(float(s["pilot"]["cache_bytes"])), order=order, preflight_steps=steps,
                  warm_updates=int(s["preflight"]["warm_updates"]),
                  exclude_first=int(timing["exclude_first_updates"]), exclude_last=int(timing["exclude_last_updates"]),
                  draws=int(timing["bootstrap"]["draws"]), boot_seed=int(timing["bootstrap"]["seed"]),
                  benchmarks=tuple(dict(b) for b in s["benchmarks"]), page_cache_files=int(s["page_cache_files"]),
                  qa=dict(s["qa"]), smoke=dict(s["smoke"]) if s.get("smoke") else None)


@dataclass
class Run:
    """Everything one ``verify_ssl`` job shares: configuration, data, clock, device, output folders and the log.

    .. code-block:: python

        run.sampler(TimedStackCache(run.st.cache_bytes)).batch(0)
    """

    cfg: Mapping[str, Any]
    v1: Mapping[str, Any]
    roots: V2Roots
    st: Stage4
    s1: pilot.Settings
    c5: stage05.Settings
    device: torch.device
    precision: str
    manifest: pd.DataFrame
    schedules: dict[str, np.ndarray]
    total: int
    bounds: dict[int, tuple[int, int]]
    masker: PatchMasker
    probe_sampler: QuartetSampler
    out: Path
    runs: Path
    job: str
    log: Callable[[str], None]

    def sampler(self, cache: TimedStackCache) -> QuartetSampler:
        """V1's sampler of the pilot arm and seed (batch 32, V1's dose law) with the given stack cache.

        .. code-block:: python

            sampler = run.sampler(TimedStackCache(int(2.5e9)))
        """
        return QuartetSampler(self.manifest, self.st.arm, self.st.seed, self.s1.batch, self.s1.dose_range, cache)

    def trainer(self, arm: str) -> PatchTrainer:
        """A fresh trainer of one arm: V1's initial model (and the patch head for the treatment), clock 0.

        .. code-block:: python

            trainer = run.trainer("global_patch")
        """
        patch = self.st.patch if arm == "global_patch" else None
        return new_trainer(self.v1, self.st.seed, self.schedules, self.device, self.precision, patch,
                           self.masker if patch is not None else None)

    def free(self) -> None:
        """Release Python garbage and cached CUDA blocks between phases.

        .. code-block:: python

            del trainer
            run.free()
        """
        gc.collect()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def write_npz(path: Path, arrays: Mapping[str, np.ndarray], roots: V2Roots) -> str:
    """Save arrays uncompressed to a guarded V2 path (atomically); return the file's SHA-256.

    .. code-block:: python

        write_npz(out / "fixtures.npz", {"logits": logits}, roots)
    """
    target = roots.guard(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(f".{target.name}.{os.getpid()}.tmp.npz")
    np.savez(temporary, **{k: np.asarray(v) for k, v in arrays.items()})
    os.replace(temporary, target)
    return sha256_file(target)


def qa_subset(qa: pilot.QA, quartets: int) -> pilot.QA:
    """The first ``quartets`` training-QA quartets (CPU smoke runs only).

    .. code-block:: python

        qa = qa_subset(qa, 4)
    """
    views = qa.batch.views
    batch = QuartetBatch(qa.batch.arm, qa.batch.x[:, :quartets].contiguous(),
                         views[views["position"] < quartets].reset_index(drop=True))
    return pilot.QA(batch)


# ---------------------------------------------------------------------------------------------------------------------
# 1. Fixtures
# ---------------------------------------------------------------------------------------------------------------------


def _row(rows: list[dict[str, Any]], case: str, quantity: str, observed: Any, expected: Any, passed: bool,
         diff: float = math.nan) -> None:
    rows.append({"case": case, "quantity": quantity, "observed": str(observed), "expected": str(expected),
                 "abs_diff": float(diff), "passed": bool(passed)})


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= FP32_REL * max(abs(b), 1.0)


def hand_fixture() -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """A hand-indexed masked-patch example: 3 images, 4 patches, 5 prototypes, image 1 without masked tokens.

    Checks the teacher/student routing by token identity, the per-image mean and the average over contributing
    images (float64 numpy reference), DINOv3's divide-by-all-images alternative, the empty mask, permuted targets and
    the gradient. The pinned ``lossfunc`` casts to FP32, so the float64 reference is met within :data:`FP32_REL`.

    .. code-block:: python

        table, arrays = hand_fixture()
        table["passed"].all()
    """
    rows: list[dict[str, Any]] = []
    rng = np.random.default_rng(0)
    n_images, n_patches, k, temp = 3, 4, 5, 0.1
    slots = np.array([1, 0, 0])
    mask = np.array([[1, 0, 1, 0], [0, 0, 0, 0], [0, 1, 1, 1]], dtype=bool)
    masks = BatchMasks(slots, mask)
    r = gather_rows(masks, torch.device("cpu"))
    image, patch = np.nonzero(mask)
    # Token identities: teacher (slot, image, patch) -> 100 slot + 10 image + patch; student (image, patch) -> 10 i + p.
    teacher_ids = torch.tensor([[100 * g + 10 * i + p for p in range(n_patches)] for g in range(2)
                                for i in range(n_images)], dtype=torch.float64).flatten()
    student_ids = torch.tensor([[10 * i + p for p in range(n_patches)] for i in range(n_images)],
                               dtype=torch.float64).flatten()
    expected_t = 100 * slots[image] + 10 * image + patch
    expected_s = 10 * image + patch
    got_t, got_s = teacher_ids[r["teacher"]].numpy(), student_ids[r["student"]].numpy()
    _row(rows, "routing", "teacher token identities (slot, image, patch)", got_t.astype(int).tolist(),
         expected_t.tolist(), np.array_equal(got_t, expected_t))
    _row(rows, "routing", "student token identities (image, patch)", got_s.astype(int).tolist(), expected_s.tolist(),
         np.array_equal(got_s, expected_s))
    _row(rows, "routing", "masked slot of each token", r["slot"].tolist(), slots[image].tolist(),
         np.array_equal(r["slot"].numpy(), slots[image]))

    m = len(image)
    s_np = rng.normal(size=(m, k)) * 2
    t_np = np.exp(rng.normal(size=(m, k)))
    t_np /= t_np.sum(axis=1, keepdims=True)
    student = torch.tensor(s_np, dtype=torch.float64, requires_grad=True)
    teacher = torch.tensor(t_np, dtype=torch.float64)
    loss, per_image = masked_patch_loss(student, teacher, r["image"], n_images, temp)
    loss.backward()
    loss = loss.detach()
    z = s_np / temp
    log_softmax = z - np.log(np.exp(z - z.max(1, keepdims=True)).sum(1, keepdims=True)) - z.max(1, keepdims=True)
    ce = -(t_np * log_softmax).sum(axis=1)
    image_means = {i: ce[image == i].mean() for i in np.unique(image)}
    expected = float(np.mean(list(image_means.values())))
    _row(rows, "loss", "L = mean over contributing images of each image's mean CE (FP32 vs float64)",
         f"{float(loss):.9g}", f"{expected:.9g}", _close(float(loss), expected), abs(float(loss) - expected))
    want = np.array([image_means.get(i, 0.0) for i in range(n_images)])
    _row(rows, "loss", "per-image mean CE (0 without masked tokens)", np.round(per_image.numpy(), 7).tolist(),
         np.round(want, 7).tolist(), np.allclose(per_image.numpy(), want, rtol=FP32_REL, atol=0),
         float(np.abs(per_image.numpy() - want).max()))
    dinov3 = float(sum(ce[image == i].mean() for i in np.unique(image)) / n_images)
    _row(rows, "loss", "DINOv3 forward_masked normalisation (divide by all 3 images) differs when an image is empty",
         f"{dinov3:.15g}", f"!= {expected:.15g}", not math.isclose(dinov3, expected))
    # dL/ds_j = w_j (softmax(s_j / τ) - t_j) / τ with w_j = 1 / (n_i · images contributing).
    softmax = np.exp(log_softmax)
    weight = np.array([1.0 / (mask[i].sum() * len(image_means)) for i in image])
    grad = weight[:, None] * (softmax - t_np) / temp
    diff = float(np.abs(student.grad.numpy() - grad).max())
    scale = float(np.abs(grad).max())
    _row(rows, "gradient", "autograd dL/ds equals w (softmax(s/τ) - t) / τ", f"max abs diff {diff:.3g}",
         f"<= {FP32_REL:g} x max |grad| ({scale:.3g})", diff <= FP32_REL * scale, diff)

    empty = BatchMasks(slots, np.zeros_like(mask))
    re = gather_rows(empty, torch.device("cpu"))
    s0 = torch.zeros((0, k), dtype=torch.float64, requires_grad=True)
    l0, p0 = masked_patch_loss(s0, torch.zeros((0, k), dtype=torch.float64), re["image"], n_images, temp)
    l0.backward()
    l0 = l0.detach()
    _row(rows, "empty mask", "no masked token: loss 0, finite, zero gradient, per-image zeros",
         f"loss {float(l0)}, grad shape {tuple(s0.grad.shape)}, per-image {p0.tolist()}", "0",
         float(l0) == 0.0 and math.isfinite(float(l0)) and not p0.any() and s0.grad is not None)

    swapped = torch.tensor(t_np[[1, 0, 3, 4, 2]])
    l_swapped, _ = masked_patch_loss(student.detach(), swapped, r["image"], n_images, temp)
    _row(rows, "permuted targets", "teacher rows permuted within images: the loss changes",
         f"{float(l_swapped):.15g}", f"!= {expected:.15g}", not math.isclose(float(l_swapped), expected))
    order = rng.permutation(m)
    l_joint, _ = masked_patch_loss(student.detach()[order], teacher[order], r["image"][order], n_images, temp)
    _row(rows, "permuted targets", "student, teacher and image index permuted together: the loss is unchanged",
         f"{float(l_joint):.9g}", f"{float(loss):.9g}", _close(float(l_joint), float(loss)),
         abs(float(l_joint) - float(loss)))
    arrays = {"hand_slots": slots, "hand_mask": mask, "hand_student_logits": s_np, "hand_teacher_probs": t_np,
              "hand_student_temp": np.array(temp), "hand_loss": np.array(float(loss)),
              "hand_per_image": per_image.numpy(), "hand_grad": student.grad.numpy()}
    return pd.DataFrame(rows), arrays


def sinkhorn_fixture(tolerance: float, iterations: int) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Local-count Sinkhorn-Knopp against the pinned function in a one-rank ``gloo`` group and float64 arithmetic.

    .. code-block:: python

        table, arrays = sinkhorn_fixture(1e-6, 3)
    """
    rows: list[dict[str, Any]] = []
    generator = torch.Generator().manual_seed(0)
    m, k, temp = 37, 64, 0.05
    # Weight-normalized prototypes and a unit-norm bottleneck bound the logits by |g| (1 at initialization); the
    # pinned code exponentiates without subtracting a maximum, so the fixture stays in that range.
    logits = torch.rand(m, k, generator=generator) * 2 - 1
    local = local_sinkhorn(logits, temp, m, iterations)
    pinned = pinned_sinkhorn_one_rank(logits, temp, m, iterations)
    explicit = stage05.explicit_sinkhorn(logits, temp, iterations)
    _row(rows, "sinkhorn", "local count == pinned SinkhornKnoppTeacher in a one-rank gloo group (bitwise)",
         bool(torch.equal(local, pinned)), True, torch.equal(local, pinned))
    diff = float((local.double() - explicit).abs().max())
    _row(rows, "sinkhorn", "local count vs float64 explicit arithmetic", f"max abs diff {diff:.3g}",
         f"<= {tolerance:g}", diff <= tolerance, diff)
    rowsum = float((local.double().sum(dim=1) - 1).abs().max())
    colsum = float((local.double().sum(dim=0) - m / k).abs().max())
    _row(rows, "sinkhorn", "finite; each token's target sums to 1 (prototype mass vs M/K reported)",
         f"finite {bool(torch.isfinite(local).all())}, max |row sum - 1| {rowsum:.3g}, max |col - M/K| {colsum:.3g}",
         f"<= {tolerance:g}", bool(torch.isfinite(local).all()) and rowsum <= tolerance, rowsum)
    return pd.DataFrame(rows), {"sinkhorn_logits": logits.numpy(), "sinkhorn_temp": np.array(temp),
                                "sinkhorn_iterations": np.array(iterations), "sinkhorn_local": local.numpy(),
                                "sinkhorn_pinned": pinned.numpy()}


def expected_counts(batch: QuartetBatch, masks: BatchMasks, ratio: float) -> np.ndarray:
    """Masked patches each example should have: ``round(ratio x eligible centres)`` at its masked view's α_eff.

    .. code-block:: python

        expected_counts(batch, masker.batch(batch), 0.3)   # 77 at α_eff <= 2.1 mrad, 76 at 4.0 and 4.2 mrad
    """
    alpha = batch.views.set_index(["slot", "position"])["semiangle_effective_mrad"]
    return np.array([round(ratio * int(eligible_patches(float(alpha.loc[(int(g), p)])).sum()))
                     for p, g in enumerate(masks.slots)])


def masker_fixture(masker: PatchMasker, batch: QuartetBatch, ratio: float) -> pd.DataFrame:
    """Mask keys: slot balance per epoch and alternation per key, fixed count, independence of doses and row order.

    .. code-block:: python

        table = masker_fixture(run.masker, batches[0], 0.3)
    """
    rows: list[dict[str, Any]] = []
    ids = masker.logical_ids
    slots = np.array([[masker.slot(i, epoch) for i in ids] for epoch in range(4)])
    balance = [int(abs((s == 0).sum() - (s == 1).sum())) for s in slots]
    _row(rows, "masks", "per epoch: |examples masking slot 0 - slot 1|", balance, "<= 1 each epoch",
         max(balance) <= 1)
    _row(rows, "masks", "per logical key: the masked slot alternates between epochs", bool((slots[1:] != slots[:-1]).all()),
         True, bool((slots[1:] != slots[:-1]).all()))
    masks = masker.batch(batch)
    counts = masks.masks.sum(axis=1)
    expected = expected_counts(batch, masks, ratio)
    _row(rows, "masks", "masked patches per example = round(ratio x eligible centres at the masked view's α_eff)",
         sorted(set(counts.tolist())), sorted(set(expected.tolist())), np.array_equal(counts, expected))
    views = batch.views.copy()
    views["dose"] = views["dose"][::-1].to_numpy()
    shuffled = QuartetBatch(batch.arm, batch.x, views.sample(frac=1.0, random_state=0))
    same = masker.batch(shuffled).digest() == masks.digest()
    _row(rows, "masks", "masks unchanged when doses are permuted and view rows reordered", same, True, same)
    other = PatchMasker(ids, masker.seed + 1, masker.ratio).batch(batch).digest() != masks.digest()
    _row(rows, "masks", "another SSL seed draws other masks", other, True, other)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# 2. Schedules, initial models and V1 parity
# ---------------------------------------------------------------------------------------------------------------------


def schedule_rows(run: Run) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """The schedule arrays (V1's and the patch head's) and their equality with V1 Stage 5's archive.

    .. code-block:: python

        table, rows = schedule_rows(run)
    """
    table = schedule_table(run.schedules)
    # The patch head's prototype layer is in an is_last_layer group: V1's prototype LR; targets at V1's temperature.
    table["patch_last_layer_lr"] = table["last_layer_lr"]
    table["patch_teacher_temp"] = table["teacher_temp"]
    archived = pd.read_parquet(run.st.v1_schedules)
    equal = {k: bool(len(archived) == len(table) and np.array_equal(archived[k].to_numpy(), table[k].to_numpy()))
             for k in SCHEDULES}
    steps = schedule_steps(run.v1["model"], run.total)
    rows = [{"check": f"{k} equals V1 Stage 5's archived schedule (bitwise)", "observed": equal[k], "passed": equal[k]}
            for k in SCHEDULES]
    rows.append({"check": "horizon and transitions", "observed": f"S {run.total}, {steps}",
                 "passed": run.total == len(archived)})
    return table, rows


def init_identity(run: Run) -> pd.DataFrame:
    """Both arms' initial models against V1's ``build_ssl_model`` of the same seed (CPU, state SHA-256).

    .. code-block:: python

        identity = init_identity(run)
    """
    v1_model, _ = build_ssl_model(run.v1, run.st.seed, "cpu")
    rng = torch.get_rng_state()
    control = new_trainer(run.v1, run.st.seed, run.schedules, torch.device("cpu"), "fp32", None, None).model
    treatment = new_trainer(run.v1, run.st.seed, run.schedules, torch.device("cpu"), "fp32", run.st.patch,
                            run.masker).model
    rng_same = torch.equal(rng, torch.get_rng_state())
    rows = []
    for side in ("student", "teacher"):
        for module in ("backbone", "dino_head"):
            reference = state_digest(getattr(v1_model, side)[module])
            for arm, model in (("global", control), ("global_patch", treatment)):
                found = state_digest(getattr(model, side)[module])
                rows.append({"arm": arm, "check": f"{side} {module} equals V1 build_ssl_model (seed {run.st.seed})",
                             "expected": reference, "observed": found, "passed": found == reference})
    whole = state_digest(control) == state_digest(v1_model)
    rows.append({"arm": "global", "check": "whole control model equals V1's (student, teacher, loss buffers)",
                 "expected": state_digest(v1_model), "observed": state_digest(control), "passed": whole})
    head_s, head_t = state_digest(treatment.student["patch_head"]), state_digest(treatment.teacher["patch_head"])
    rows.append({"arm": "global_patch", "check": "teacher patch head is a clone of the student's",
                 "expected": head_s, "observed": head_t, "passed": head_s == head_t})
    rows.append({"arm": "global_patch", "check": f"patch head from its own keyed generator ({HEAD_INIT_SCHEME})",
                 "expected": "global torch generator unchanged by building either arm", "observed": rng_same,
                 "passed": rng_same})
    token = treatment.student["backbone"].mask_token
    rows.append({"arm": "global_patch", "check": "pretrained mask token carried frozen (ExPLoRA: requires_grad False)",
                 "expected": "frozen", "observed": f"requires_grad {token.requires_grad}, |token| "
                                                   f"{float(token.detach().norm()):.3g}, shape {tuple(token.shape)}",
                 "passed": not token.requires_grad})
    names = {n for n, p in treatment.student.named_parameters() if p.requires_grad and n.startswith("patch_head.")}
    rows.append({"arm": "global_patch", "check": "patch head trainable, in the EMA pairs and in AdamW",
                 "expected": "every patch-head tensor", "observed": f"{len(names)} trainable patch-head tensors; "
                 f"EMA {len(names & set(treatment.ema_pairs()[0]))}", "passed": bool(names)
                 and names <= set(treatment.ema_pairs()[0])})
    return pd.DataFrame(rows)


@contextlib.contextmanager
def determinism(mode: str) -> Iterator[None]:
    """``default``: the production kernels; ``deterministic``: SDPA math backend and deterministic algorithms.

    cuBLAS keeps its default workspace (``CUBLAS_WORKSPACE_CONFIG`` unset, as in V1), because setting it would change
    the kernels of the timed pilot too; PyTorch warns about cuBLAS ops in this mode, and the V1-repeat row of the same
    mode shows whether they repeat bitwise.

    .. code-block:: python

        with determinism("deterministic"):
            trainer.step(batch)
    """
    if mode == "default":
        yield
        return
    from torch.nn.attention import SDPBackend, sdpa_kernel

    enabled, warn = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True, warn_only=True)
    try:
        with sdpa_kernel(SDPBackend.MATH):
            yield
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn)


def _step_record(trainer: SSLTrainer, batch: QuartetBatch) -> dict[str, Any]:
    """One update's logged scalars, gradients, post-step trainable tensors and state digests (CPU copies)."""
    result = trainer.step(batch)
    _sync(trainer.device)
    student, teacher = dict(trainer.model.student.named_parameters()), dict(trainer.model.teacher.named_parameters())
    trainable = [n for n, p in student.items() if p.requires_grad]
    return {"applied": result.applied,
            "metrics": {k: v for k, v in result.metrics.items()
                        if isinstance(v, int | float) and not isinstance(v, bool) and k != "verify_seconds"},
            "grads": {n: student[n].grad.detach().cpu().clone() for n in trainable if student[n].grad is not None},
            "student": {n: student[n].detach().cpu().clone() for n in trainable},
            "teacher": {n: teacher[n].detach().cpu().clone() for n in trainable},
            "model_sha256": state_digest(trainer.model), "optimizer_sha256": pilot.optimizer_digest(trainer.optimizer)}


def _compare(a: dict[str, Any], b: dict[str, Any]) -> list[dict[str, Any]]:
    """Bitwise and max-abs comparison of two :func:`_step_record` results."""
    rows = []
    keys = sorted(set(a["metrics"]) & set(b["metrics"]))
    diffs = [abs(float(a["metrics"][k]) - float(b["metrics"][k])) for k in keys]
    same = [a["metrics"][k] == b["metrics"][k] for k in keys]
    rows.append({"quantity": "loss and logged scalars", "tensors": len(keys), "differing": len(keys) - sum(same),
                 "max_abs_diff": max(diffs, default=0.0), "bitwise": all(same)})
    for quantity in ("grads", "student", "teacher"):
        names = sorted(set(a[quantity]) | set(b[quantity]))
        differing, worst = 0, 0.0
        for n in names:
            x, y = a[quantity].get(n), b[quantity].get(n)
            if x is None or y is None or x.shape != y.shape:
                differing += 1
                worst = math.inf
            elif not torch.equal(x, y):
                differing += 1
                worst = max(worst, float((x.double() - y.double()).abs().max()))
        label = {"grads": "gradients", "student": "post-step student (trainable)",
                 "teacher": "post-step EMA teacher (trainable)"}[quantity]
        rows.append({"quantity": label, "tensors": len(names), "differing": differing, "max_abs_diff": worst,
                     "bitwise": differing == 0})
    for key in ("model_sha256", "optimizer_sha256"):
        rows.append({"quantity": key.replace("_sha256", " state SHA-256"), "tensors": 1,
                     "differing": int(a[key] != b[key]), "max_abs_diff": math.nan, "bitwise": a[key] == b[key]})
    return rows


def parity(run: Run, batches: Mapping[int, QuartetBatch]) -> pd.DataFrame:
    """V2 control vs V1 ``SSLTrainer`` (and V1 vs a V1 repeat) over two updates at V1 Stage 5's check clock.

    .. code-block:: python

        table = parity(run, batches)
    """
    clock = run.c5.update_index
    steps = (clock, clock + 1)

    def v1_trainer() -> SSLTrainer:
        model, _ = build_ssl_model(run.v1, run.st.seed, run.device)
        return SSLTrainer(model, build_optimizer(model, run.v1["model"]["optim"]), run.schedules,
                          precision=run.precision, clip_grad=run.s1.clip_grad)

    makers: dict[str, Callable[[], SSLTrainer]] = {"V1": v1_trainer, "V1 repeat": v1_trainer,
                                                   "V2 control": lambda: run.trainer("global")}
    modes = ("default", "deterministic") if run.device.type == "cuda" else ("default",)
    rows = []
    for mode in modes:
        reference: list[dict[str, Any]] | None = None
        with determinism(mode):
            for name, make in makers.items():
                trainer = make()
                trainer.update_index = clock
                records = [_step_record(trainer, batches[t]) for t in steps]
                del trainer
                run.free()
                if reference is None:
                    reference = records
                    continue
                for t, a, b in zip(steps, reference, records, strict=True):
                    rows += [r | {"mode": mode, "comparison": f"{name} vs V1", "update": t} for r in _compare(a, b)]
                del records
        done = pd.DataFrame(rows)
        done = done[done["mode"] == mode]
        run.log(f"  parity ({mode}): " + "; ".join(f"{c}: {'bitwise' if g['bitwise'].all() else 'differs'}"
                                                   for c, g in done.groupby("comparison")))
        del reference
        run.free()
    return pd.DataFrame(rows)[["mode", "comparison", "update", "quantity", "tensors", "differing", "max_abs_diff",
                               "bitwise"]]


def parity_verdict(table: pd.DataFrame) -> tuple[bool, str]:
    """V2-04A parity: the control is bitwise V1 in every mode where V1 repeats itself bitwise, and in at least one.

    .. code-block:: python

        ok, text = parity_verdict(parity_table)
    """
    parts, ok, any_bitwise = [], True, False
    for mode, g in table.groupby("mode", sort=False):
        floor = bool(g.loc[g["comparison"] == "V1 repeat vs V1", "bitwise"].all())
        v2 = g[g["comparison"] == "V2 control vs V1"]
        bitwise = bool(v2["bitwise"].all())
        any_bitwise |= bitwise
        ok &= bitwise or not floor
        worst = v2["max_abs_diff"].replace(math.inf, np.nan).max()
        floor_worst = g.loc[g["comparison"] == "V1 repeat vs V1", "max_abs_diff"].max()
        parts.append(f"{mode}: V2 control vs V1 {'bitwise' if bitwise else f'max abs diff {worst:.3g}'} "
                     f"(V1 repeat {'bitwise' if floor else f'not bitwise, max abs diff {floor_worst:.3g}'})")
    return ok and any_bitwise, "; ".join(parts)


# ---------------------------------------------------------------------------------------------------------------------
# 3. Gradients, prototype freeze, skipped updates, real-batch arithmetic, preflight
# ---------------------------------------------------------------------------------------------------------------------


def _patch_group(name: str, group: str) -> str:
    if name.startswith("patch_head.last_layer."):
        return "patch head prototypes"
    if name.startswith("patch_head."):
        return "patch head MLP"
    return group


def gradient_checks(run: Run, batches: Mapping[int, QuartetBatch], original: nn.Module
                    ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The treatment's update at V1's check clock tensor by tensor, plus the patch loss's own gradient.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        Per-tensor rows (``stage05.permitted_update`` with patch-head groups) and the check rows.

    .. code-block:: python

        tensors, checks = gradient_checks(run, batches, original)
    """
    clock = run.c5.update_index
    trainer = run.trainer("global_patch")
    trainer.update_index = clock
    batch = batches[clock]
    model = trainer.model
    x = batch.x.to(run.device)
    values = trainer.values()
    masks = run.masker.batch(batch)

    # The patch loss alone: which trainable tensors receive a gradient from it.
    trainer.optimizer.zero_grad(set_to_none=True)
    _, terms = v2_losses(model, x, values["teacher_temp"], run.precision, masks, run.st.patch)
    terms["patch"].backward()
    from_patch = {n: p.grad is not None and bool(p.grad.any()) for n, p in model.student.named_parameters()
                  if p.requires_grad}
    trainer.optimizer.zero_grad(set_to_none=True)
    del terms
    saved_teacher = copy.deepcopy(model.teacher)

    # Capture the update's terms inside V1's permitted_update (it returns only the metrics).
    captured: dict[str, Any] = {}
    step = trainer.step
    trainer.step = lambda b: captured.setdefault("result", step(b))   # type: ignore[method-assign]
    try:
        tensors, checks, _ = stage05.permitted_update(trainer, batch, original, run.c5.sinkhorn_abs)
    finally:
        del trainer.step
    tensors["group"] = [_patch_group(n, g) for n, g in zip(tensors["name"], tensors["group"], strict=True)]
    result = captured["result"]
    with torch.no_grad():
        pre_model = SimpleNamespace(student=model.student, teacher=saved_teacher, dino_loss=model.dino_loss,
                                    koleo_loss=model.koleo_loss, koleo_weight=model.koleo_weight)
        _, pre = v2_losses(pre_model, x, values["teacher_temp"], run.precision, masks, run.st.patch)
        _, post = v2_losses(model, x, values["teacher_temp"], run.precision, masks, run.st.patch)
    target_pre = float((pre["patch_teacher_probs"] - result.terms["patch_teacher_probs"]).abs().max())
    target_post = float((post["patch_teacher_probs"] - result.terms["patch_teacher_probs"]).abs().max())
    rows = [{"check": c, "observed": o, "passed": bool(p)} for c, o, p in checks.itertuples(index=False)]
    head = tensors[tensors["name"].str.startswith("patch_head.")]
    lora_a = {n for n in from_patch if ".lora_A_" in n} | {"backbone.blocks.11.attn.qkv.bias"}
    expected_patch = {n for n in from_patch if not n.startswith("dino_head.") and n not in lora_a}
    got = {n for n, nonzero in from_patch.items() if nonzero}
    rows += [
        {"check": "patch loss alone: gradient on every patch-head and backbone trainable tensor (not LoRA A or the "
                  "masked qkv bias), none on the DINO head",
         "observed": f"nonzero {len(got)}/{len(expected_patch)} expected; missing "
                     f"{sorted(expected_patch - got)[:5]}; unexpected {sorted(got - expected_patch)[:5]}",
         "passed": got == expected_patch},
        {"check": "patch head: nonzero gradient, changed in student and teacher, EMA of the post-step student",
         "observed": f"{len(head)} tensors; nonzero grad {int((~head['grad_zero']).sum())}; student changed "
                     f"{int(head['student_changed'].sum())}; teacher changed {int(head['teacher_changed'].sum())}; "
                     f"EMA within rounding {int(head['ema_post_within_rounding'].fillna(False).astype(bool).sum())}",
         "passed": len(head) > 0 and bool((~head["grad_zero"] & head["student_changed"] & head["teacher_changed"]
                                           & head["ema_post_within_rounding"].fillna(False).astype(bool)).all())},
        {"check": "patch targets detached and from the pre-step EMA teacher",
         "observed": f"requires_grad {result.terms['patch_teacher_probs'].requires_grad}; max |targets - pre-step| "
                     f"{target_pre:.3g}; vs post-step {target_post:.3g}",
         "passed": not result.terms["patch_teacher_probs"].requires_grad and target_pre <= run.c5.sinkhorn_abs},
    ]
    token = tensors[tensors["name"] == "backbone.mask_token"]
    rows.append({"check": "mask token: frozen, no gradient, bit-identical to the checkpoint (student and teacher)",
                 "observed": token[["trainable", "has_grad", "student_equals_checkpoint",
                                    "teacher_equals_checkpoint"]].to_dict("records"),
                 "passed": len(token) == 1 and not bool(token["trainable"].iloc[0])
                 and not bool(token["has_grad"].iloc[0]) and bool(token["student_equals_checkpoint"].iloc[0])
                 and bool(token["teacher_equals_checkpoint"].iloc[0])})
    del trainer, saved_teacher, pre, post, result
    run.free()
    rows += freeze_timing(run, batches)
    trainer = run.trainer("global_patch")
    trainer.update_index = clock
    for module in ("dino_head", "patch_head"):
        rows += skipped_update(trainer, batches[clock], module)
    del trainer
    run.free()
    return tensors, pd.DataFrame(rows)


def freeze_timing(run: Run, batches: Mapping[int, QuartetBatch]) -> list[dict[str, Any]]:
    """Both prototype layers frozen through V1's last freeze update and trained from the next one.

    .. code-block:: python

        rows = freeze_timing(run, batches)
    """
    freeze = schedule_steps(run.v1["model"], run.total)["prototype_freeze"]
    trainer = run.trainer("global_patch")
    rows = []
    for clock in (freeze - 1, freeze):
        trainer.update_index = clock
        params = {n: p for n, p in trainer.model.student.named_parameters() if n.startswith(LAST_LAYERS)}
        before = {n: p.detach().clone() for n, p in params.items()}
        result = trainer.step(batches[clock])
        changed = {layer: sum(not torch.equal(p.detach(), before[n]) for n, p in params.items()
                              if n.startswith(layer)) for layer in LAST_LAYERS}
        counts = {layer: sum(n.startswith(layer) for n in params) for layer in LAST_LAYERS}
        frozen = clock < freeze
        rows.append({"check": f"prototype layers at update {clock} ({'frozen' if frozen else 'trained'}: "
                              f"last_layer_lr {result.metrics['last_layer_lr']:.3g}, lr {result.metrics['lr']:.3g})",
                     "observed": f"changed tensors {changed} of {counts}",
                     "passed": result.applied and all((changed[k] == 0) if frozen else (changed[k] == counts[k] > 0)
                                                      for k in LAST_LAYERS)})
    del trainer
    run.free()
    return rows


def skipped_update(trainer: PatchTrainer, batch: QuartetBatch, module: str) -> list[dict[str, Any]]:
    """An update made non-finite by NaN in one student head's output: nothing may change (V1 Stage 5's rule).

    .. code-block:: python

        rows = skipped_update(trainer, batch, "patch_head")
    """
    model = trainer.model
    clock = trainer.update_index
    model_before, optimizer_before = state_digest(model), pilot.optimizer_digest(trainer.optimizer)
    handle = model.student[module].register_forward_hook(lambda m, inputs, output: output * math.nan)
    try:
        result = trainer.step(batch)
    finally:
        handle.remove()
    grads = sum(p.grad is not None for p in model.student.parameters())
    unchanged = state_digest(model) == model_before and pilot.optimizer_digest(trainer.optimizer) == optimizer_before
    return [{"check": f"NaN in the student {module} output: update skipped, clock, model, EMA and AdamW unchanged, "
                      "gradients cleared",
             "observed": f"applied {result.applied}; non-finite {result.metrics['non_finite'][:80]}; clock {clock} -> "
                         f"{trainer.update_index}; state unchanged {unchanged}; tensors with grad {grads}",
             "passed": not result.applied and bool(result.metrics["non_finite"]) and trainer.update_index == clock
             and unchanged and grads == 0}]


@torch.no_grad()
def real_batch_arithmetic(run: Run, batch: QuartetBatch, step: int) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """The masked-patch loss on a real batch (V1's tail batch) against float64 and the pinned Sinkhorn-Knopp.

    .. code-block:: python

        table, arrays = real_batch_arithmetic(run, batches[49], 49)
    """
    trainer = run.trainer("global_patch")
    temp = float(run.schedules["teacher_temp"][step])
    masks = run.masker.batch(batch)
    _, terms = v2_losses(trainer.model, batch.x.to(run.device), temp, run.precision, masks, run.st.patch)
    del trainer
    rows: list[dict[str, Any]] = []
    logits = terms["patch_teacher_logits"].cpu()
    probs = terms["patch_teacher_probs"].cpu()
    student = terms["patch_student_logits"].cpu()
    image = terms["patch_image"].cpu()
    n_images, m = int(batch.x.shape[1]), len(image)
    expected = int(expected_counts(batch, masks, run.st.patch.mask_ratio).sum())
    _row(rows, "real batch", f"masked tokens of update {step} ({n_images} examples)", m, expected, m == expected)
    local_cpu = local_sinkhorn(logits, temp, m, run.st.patch.sinkhorn_iterations)
    pinned = pinned_sinkhorn_one_rank(logits, temp, m, run.st.patch.sinkhorn_iterations)
    explicit = stage05.explicit_sinkhorn(logits, temp, run.st.patch.sinkhorn_iterations)
    _row(rows, "real batch", "local count == pinned one-rank gloo (CPU, bitwise)", bool(torch.equal(local_cpu, pinned)),
         True, torch.equal(local_cpu, pinned))
    diff = float((probs.double() - explicit).abs().max())
    _row(rows, "real batch", f"training targets ({run.device.type}) vs float64 explicit", f"max abs diff {diff:.3g}",
         f"<= {run.c5.sinkhorn_abs:g}", diff <= run.c5.sinkhorn_abs, diff)
    device_cpu = float((probs - local_cpu).abs().max())
    _row(rows, "real batch", f"training targets ({run.device.type}) vs the same function on the CPU (reported)",
         f"max abs diff {device_cpu:.3g}", "reported", True, device_cpu)
    rowsum = float((probs.double().sum(dim=1) - 1).abs().max())
    _row(rows, "real batch", "targets finite, each sums to 1", f"finite {bool(torch.isfinite(probs).all())}, max |sum "
         f"- 1| {rowsum:.3g}", f"<= {run.c5.sinkhorn_abs:g}", bool(torch.isfinite(probs).all())
         and rowsum <= run.c5.sinkhorn_abs, rowsum)
    z = student.double() / run.st.patch.student_temp
    ce = -(probs.double() * (z - torch.logsumexp(z, dim=-1, keepdim=True))).sum(dim=-1)
    per_image = torch.stack([ce[image == i].mean() for i in range(n_images) if (image == i).any()])
    reference = float(per_image.mean())
    loss = float(terms["patch"])
    rel = abs(loss - reference) / abs(reference)
    _row(rows, "real batch", "patch loss (FP32) vs float64 mean of per-image mean CE",
         f"{loss:.9g} vs {reference:.9g} (rel {rel:.2e})", f"rel <= {run.c5.loss_rel:g}", rel <= run.c5.loss_rel,
         abs(loss - reference))
    arrays = {"real_teacher_logits": logits.numpy(), "real_teacher_probs": probs.numpy(),
              "real_student_logits": student.numpy(), "real_image": image.numpy(),
              "real_patch": terms["patch_index"].cpu().numpy(), "real_slot": terms["patch_slot"].cpu().numpy(),
              "real_teacher_temp": np.array(temp), "real_student_temp": np.array(run.st.patch.student_temp),
              "real_n_images": np.array(n_images), "real_loss": np.array(loss),
              "real_per_image": terms["patch_per_image"].cpu().numpy(), "real_step": np.array(step)}
    del terms
    run.free()
    return pd.DataFrame(rows), arrays


def ssl_preflight(run: Run, batches: Mapping[int, QuartetBatch], data_seconds: Mapping[int, float]) -> pd.DataFrame:
    """Production updates of both arms on the full batch 0, the tail batch and warm batches: time, memory, pools.

    Raises
    ------
    Refused
        If an arm runs out of GPU memory at batch 32 (the batch and accumulation are not changed here).

    .. code-block:: python

        table = ssl_preflight(run, batches, data_seconds)
    """
    tail = max(t for t in run.st.preflight_steps)
    plan = [(0, "warm-up (full batch)"), (tail, "tail batch")]
    plan += [(t, "warm (full batch)") for t in range(1, run.st.warm_updates + 1)]
    rows: list[dict[str, Any]] = [{"arm": "data", "phase": "realize batch (one process, cold)", "step": t,
                                   "seconds": s} for t, s in data_seconds.items()]
    started = time.perf_counter()
    run.probe_sampler.batch(0)
    rows.append({"arm": "data", "phase": "realize batch (one process, warm cache)", "step": 0,
                 "seconds": time.perf_counter() - started})
    for arm in ARMS:
        trainer = run.trainer(arm)
        if run.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(run.device)
        for t, phase in plan:
            trainer.update_index = t
            started = time.perf_counter()
            try:
                result = trainer.step(batches[t])
                _sync(run.device)
            except torch.OutOfMemoryError as error:
                raise Refused(f"{arm}: out of GPU memory at batch {batches[t].x.shape[1]} ({error}); the batch or "
                              "accumulation would change: stop and ask Iman") from error
            m = result.metrics
            rows.append({"arm": arm, "phase": phase, "step": t, "seconds": time.perf_counter() - started,
                         "applied": result.applied, "examples": m["examples"],
                         "koleo_pool_distinct": m["koleo_pool_distinct"], "loss": m["loss"],
                         "patch_loss": m.get("patch_loss", math.nan), "masked_tokens": m.get("masked_tokens", 0),
                         "peak_allocated_gb": (torch.cuda.max_memory_allocated(run.device) / 1e9
                                               if run.device.type == "cuda" else math.nan)})
        table = pd.DataFrame([r for r in rows if r["arm"] == arm])
        warm, tail_row = table[table["phase"] == "warm (full batch)"], table[table["phase"] == "tail batch"].iloc[0]
        summary = {"arm": arm, "phase": "summary", "device": str(run.device), "precision": run.precision,
                   "microbatch": run.s1.batch, "accumulation": 1, "updates_timed": len(warm),
                   "seconds": float(warm["seconds"].mean()), "seconds_per_update": float(warm["seconds"].mean()),
                   "tail_seconds": float(tail_row["seconds"]), "tail_examples": int(tail_row["examples"]),
                   "tail_koleo_pool_distinct": int(tail_row["koleo_pool_distinct"]),
                   "koleo_pool_distinct": int(warm["koleo_pool_distinct"].min()),
                   "masked_tokens": int(warm["masked_tokens"].max()),
                   "tail_masked_tokens": int(tail_row["masked_tokens"]),
                   "examples_per_s": run.s1.batch / float(warm["seconds"].mean()),
                   "all_applied": bool(table["applied"].all()),
                   "parameters_student_teacher": sum(p.numel() for p in trainer.model.parameters())}
        if run.device.type == "cuda":
            props = torch.cuda.get_device_properties(run.device)
            summary |= {"gpu": props.name, "gpu_total_gb": props.total_memory / 1e9,
                        "peak_allocated_gb": torch.cuda.max_memory_allocated(run.device) / 1e9,
                        "peak_reserved_gb": torch.cuda.max_memory_reserved(run.device) / 1e9}
        rows.append(summary)
        run.log(f"  preflight {arm}: {summary['seconds_per_update']:.3f} s/update, tail {summary['tail_examples']} "
                f"examples (KoLeo pool {summary['tail_koleo_pool_distinct']}), peak "
                f"{summary.get('peak_allocated_gb', math.nan):.2f} GB")
        del trainer
        run.free()
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# 4. Pilot: cycles, checkpoints, restarts, spatial QA
# ---------------------------------------------------------------------------------------------------------------------


def arm_paths(run: Run, arm: str) -> pilot.RunPaths:
    """V1's run layout for one arm under ``outputs/runs/v2/<run_id>/job_<id>/<arm>/seed<k>``.

    .. code-block:: python

        paths = arm_paths(run, "global_patch")
    """
    root = run.roots.guard(run.runs / arm / f"seed{run.st.seed}")
    return pilot.RunPaths(root, root / "latest.json", root / "checkpoints", root / "snapshots", root / "milestones",
                          root / "logs", root / "best", root / "restart.csv", root / "ranking.csv")


def train_cycle(run: Run, trainer: PatchTrainer, arm: str, cycle: int, segment: int
                ) -> tuple[pd.DataFrame, pd.DataFrame, list[dict[str, Any]], pd.DataFrame]:
    """V1's ``train_cycle`` (one fresh DataLoader, batch ``t`` = update ``t``) with the loader instrumented.

    Returns
    -------
    tuple
        Per-update logs, per-batch worker statistics, per-miss read records and per-view inputs.

    .. code-block:: python

        logs, stats, reads, inputs = train_cycle(run, trainer, "global", 1, 1)
    """
    start, stop = run.bounds[cycle]
    if trainer.update_index != start:
        raise ValueError(f"the trainer clock is at {trainer.update_index}, cycle {cycle} starts at {start}")
    sampler = run.sampler(TimedStackCache(run.st.cache_bytes))
    loader = torch.utils.data.DataLoader(InstrumentedSteps(sampler, stop), batch_size=None,
                                         sampler=range(start, stop), num_workers=run.st.workers,
                                         collate_fn=passthrough)
    label = {"arm": arm, "cycle": cycle, "segment": segment}
    rows, stats, reads, inputs, epoch_rows = [], [], [], [], []
    waited = time.perf_counter()
    for step, (batch, stat, batch_reads) in zip(range(start, stop), loader, strict=True):
        wait = time.perf_counter() - waited
        started = time.perf_counter()
        result = trainer.step(batch)
        _sync(run.device)
        step_seconds = time.perf_counter() - started
        if not result.applied:
            raise pilot.SkippedUpdate(f"update {step} ({arm}) skipped: non-finite {result.metrics['non_finite']}")
        record = {**label, "step": step, **result.metrics, **pilot.batch_digests(batch), "wait_seconds": wait,
                  "step_seconds": step_seconds, "t_end": time.time()}
        rows.append(record)
        epoch_rows.append(record | {"hits": stat["batch_hits"], "misses": stat["batch_misses"]})
        stats.append(stat | {"source": "pilot", **label})
        reads += [r | {"source": "pilot", **label} for r in batch_reads]
        inputs.append(batch.views[pilot.INPUT_COLUMNS].assign(**label))
        if step + 1 == stop or (step + 1) % sampler.updates_per_epoch == 0:
            e = pd.DataFrame(epoch_rows)
            patch = f", patch {e['patch_loss'].mean():.4f}" if "patch_loss" in e else ""
            hits = e["hits"].sum() / max(e["hits"].sum() + e["misses"].sum(), 1)
            run.log(f"  {arm} cycle {cycle} epoch {record['epoch']}: updates {e['step'].iloc[0]}-{step}, loss "
                    f"{e['loss'].mean():.4f}{patch}, teacher entropy {e['teacher_entropy'].mean():.3f}, "
                    f"{e['step_seconds'].mean():.3f} s/update, wait {e['wait_seconds'].mean():.3f} s, cache hits "
                    f"{hits:.2f}")
            epoch_rows = []
        waited = time.perf_counter()
    del loader
    return pd.DataFrame(rows), pd.DataFrame(stats), reads, pd.concat(inputs, ignore_index=True)


@torch.no_grad()
def boundary(run: Run, trainer: PatchTrainer, qa: pilot.QA) -> tuple[dict[str, Any], Tensor]:
    """The committed state's digests; the next batch's identities, masks and loss (no step); EMA tokens on QA frames.

    .. code-block:: python

        record, tokens = boundary(run, trainer, qa)
    """
    record: dict[str, Any] = {"update_index": trainer.update_index, "model_sha256": state_digest(trainer.model),
                              "optimizer_sha256": pilot.optimizer_digest(trainer.optimizer)}
    if trainer.update_index < trainer.total_steps:
        batch = run.probe_sampler.batch(trainer.update_index)
        values = trainer.values()
        masks = trainer.masker.batch(batch) if trainer.masker is not None else None
        total, terms = v2_losses(trainer.model, batch.x.to(run.device), values["teacher_temp"], run.precision, masks,
                                 trainer.patch)
        record |= {f"next_{k}": v for k, v in pilot.batch_digests(batch).items()}
        record |= {"next_loss": float(total), "next_dino": float(terms["dino"]),
                   "next_koleo_0": float(terms["koleo_0"]), "next_koleo_1": float(terms["koleo_1"])}
        if masks is not None:
            record |= {"next_patch": float(terms["patch"]), "next_mask_sha256": masks.digest()}
    x = qa.batch.x.flatten(0, 1)[:run.s1.restart_frames][None]
    _, tokens = pilot.qa_tokens(trainer.model.teacher["backbone"], x, run.device, run.st.qa["precision"],
                                run.s1.restart_frames)
    record["ema_tokens_sha256"] = bytes_sha256(tokens)
    return record, tokens


def compare_boundary(run: Run, recorded: Mapping[str, Any], recorded_tokens: Tensor, found: Mapping[str, Any],
                     tokens: Tensor, context: str) -> pd.DataFrame:
    """V1's restart comparison plus the patch loss and the masks of the next update; marks bitwise agreement.

    .. code-block:: python

        rows = compare_boundary(run, record["probe"], saved, probe, tokens, "fresh trainer, same job")
    """
    rows = pilot.compare_probe(recorded, recorded_tokens, found, tokens, run.s1, context)
    extra = []
    if "next_patch" in recorded:
        a, b = float(recorded["next_patch"]), float(found["next_patch"])
        rel = abs(a - b) / max(abs(a), 1e-30)
        extra.append({"context": context, "update_index": recorded["update_index"],
                      "check": "next update patch loss (no step)", "expected": f"{a!r} within {run.s1.restart_rel:g}",
                      "observed": f"{b!r} (relative {rel:.2e}, bitwise {a == b})",
                      "passed": rel <= run.s1.restart_rel})
        extra.append({"context": context, "update_index": recorded["update_index"], "check": "next update masks",
                      "expected": recorded["next_mask_sha256"][:16], "observed": found["next_mask_sha256"][:16],
                      "passed": recorded["next_mask_sha256"] == found["next_mask_sha256"]})
    rows = pd.concat([rows, pd.DataFrame(extra)], ignore_index=True)
    # Digest rows are exact by construction; value rows state "bitwise True/False" in their observation.
    rows["bitwise"] = [bool(p) and ("bitwise" not in o or "bitwise True" in o)
                       for o, p in zip(rows["observed"], rows["passed"], strict=True)]
    return rows


def commit(run: Run, trainer: PatchTrainer, paths: pilot.RunPaths, arm: str, cycle: int, qa: pilot.QA
           ) -> dict[str, Any]:
    """Save the boundary probe's tokens and the full state, then commit ``latest.json`` (V1's ``commit_latest``).

    .. code-block:: python

        record = commit(run, trainer, paths, "global", 1, qa)
    """
    probe, tokens = boundary(run, trainer, qa)
    token_name = f"probe_tokens_update{trainer.update_index:06d}.pt"
    pilot.save_atomic(tokens, paths.checkpoints / token_name)
    meta = {"arm": arm, "cycle": cycle, "update_index": trainer.update_index, "total_updates": trainer.total_steps,
            "model_sha256": probe["model_sha256"], "optimizer_sha256": probe["optimizer_sha256"], "probe": probe,
            "probe_tokens": token_name, "schedules_sha256": fingerprint(schedule_table(run.schedules).to_dict("list")),
            "patch": asdict(trainer.patch) if trainer.patch is not None else None,
            "mask_scheme": MASK_SCHEME if trainer.patch is not None else None, "precision": run.precision,
            "job": run.job, "sampler": f"{run.st.arm} seed {run.st.seed} (V1 QuartetSampler)"}
    return pilot.commit_latest(paths, trainer, meta)


def restore(run: Run, arm: str, paths: pilot.RunPaths, record: Mapping[str, Any]) -> PatchTrainer:
    """A fresh trainer loaded from the committed checkpoint, proven to hold the committed state.

    Raises
    ------
    pilot.RestoreError
        If the checkpoint differs from ``latest.json`` or the loaded state from the committed digests.

    .. code-block:: python

        trainer = restore(run, "global_patch", paths, record)
    """
    path = paths.checkpoints / record["checkpoint"]
    if not path.exists() or sha256_file(path) != record["checkpoint_sha256"]:
        raise pilot.RestoreError(f"{path}: missing or different from latest.json")
    state = torch.load(path, map_location="cpu", weights_only=True)
    trainer = run.trainer(arm)
    trainer.model.load_state_dict(state["model"], strict=True)
    trainer.optimizer.load_state_dict(state["optimizer"])
    trainer.update_index = int(state["update_index"])
    torch.set_rng_state(state["rng"]["torch"])
    if "cuda" in state["rng"] and torch.cuda.is_available() and len(state["rng"]["cuda"]) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all(state["rng"]["cuda"])
    found = {"update_index": trainer.update_index, "model_sha256": state_digest(trainer.model),
             "optimizer_sha256": pilot.optimizer_digest(trainer.optimizer)}
    differing = {k: (record[k], v) for k, v in found.items() if record[k] != v}
    if differing:
        raise pilot.RestoreError(f"{path}: the restored state differs from the committed one: {differing}")
    return trainer


def milestone_qa(run: Run, trainer: PatchTrainer, arm: str, update: int, qa: pilot.QA, original: nn.Module
                 ) -> dict[str, pd.DataFrame]:
    """Spatial QA of the EMA teacher (backbone and heads) at one milestone.

    .. code-block:: python

        tables = milestone_qa(run, trainer, "global", 0, qa, original)
    """
    started = time.perf_counter()
    teacher = trainer.model.teacher
    # nn.ModuleDict has no get().
    heads = {"dino": teacher["dino_head"], "patch": teacher["patch_head"] if "patch_head" in teacher else None}  # noqa: SIM401
    temp = float(run.schedules["teacher_temp"][min(update, run.total - 1)])
    q = run.st.qa
    tables = spatial_qa(teacher["backbone"], original, heads, qa, run.device, q["precision"], temp,
                        {"arm": arm, "update": update}, layers=[int(b) for b in q["layers"]],
                        shifts=[int(k) for k in q["shifts"]], shuffle_seed=int(q["shuffle_seed"]),
                        batch=int(q["batch"]))
    summary = tables["summary"]
    v = summary[summary["layer"].isna()].set_index("metric")["value"]
    last = summary[summary["metric"] == "patch_drift"].sort_values("layer")["value"].iloc[-1]
    run.log(f"  QA {arm} update {update}: aligned top1 {v['aligned_top1']:.3f}, between-material top1 "
            f"{v['between_material_top1']:.3f}, last-block drift {last:.3g}, CLS rank {v['rank_cls_features']:.1f} "
            f"({time.perf_counter() - started:.1f} s)")
    return tables


def pilot_run(run: Run, qa: pilot.QA, original: nn.Module) -> dict[str, Any]:
    """Both arms' two cycles in the configured order, with commits, restarts and QA at every boundary.

    .. code-block:: python

        out = pilot_run(run, qa, original)
        out["logs"].groupby("arm")["step_seconds"].median()
    """
    logs, stats, reads, inputs, restarts, peaks, qa_tables = [], [], [], [], [], [], []
    records: dict[str, dict[str, Any]] = {}
    tokens_files: dict[str, Path] = {}
    mask_counts = np.zeros(N_PATCHES, dtype=np.int64)
    segment = 0
    for cycle in sorted(run.bounds):
        start, stop = run.bounds[cycle]
        for arm in run.st.order:
            segment += 1
            paths = arm_paths(run, arm)
            if cycle == 1:
                trainer = run.trainer(arm)
                qa_tables.append(milestone_qa(run, trainer, arm, start, qa, original))
            else:
                trainer = restore(run, arm, paths, records[arm])
                recorded_tokens = torch.load(tokens_files[arm], weights_only=True)
                found, tokens = boundary(run, trainer, qa)
                rows = compare_boundary(run, records[arm]["probe"], recorded_tokens, found, tokens,
                                        f"fresh trainer restored from the checkpoint (job {run.job})")
                restarts.append(rows.assign(arm=arm, cycle=cycle))
                run.log(f"{arm}: restored update {trainer.update_index}; restart checks {int(rows['passed'].sum())}/"
                        f"{len(rows)} passed, bitwise {int(rows['bitwise'].sum())}/{len(rows)}")
            run.log(f"{arm} cycle {cycle}: updates {start}-{stop - 1} (segment {segment})")
            if run.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(run.device)
            started = time.time()
            log_table, stat_table, cycle_reads, cycle_inputs = train_cycle(run, trainer, arm, cycle, segment)
            peaks.append({"arm": arm, "cycle": cycle, "segment": segment, "seconds": time.time() - started,
                          "peak_allocated_gb": (torch.cuda.max_memory_allocated(run.device) / 1e9
                                                if run.device.type == "cuda" else math.nan),
                          "peak_reserved_gb": (torch.cuda.max_memory_reserved(run.device) / 1e9
                                               if run.device.type == "cuda" else math.nan)})
            write_csv(paths.logs / f"ssl_cycle{cycle}.csv", log_table, run.roots)
            write_csv(paths.logs / f"loader_cycle{cycle}.csv", stat_table, run.roots)
            cycle_inputs.to_parquet(run.roots.guard(paths.logs / f"inputs_cycle{cycle}.parquet"), index=False)
            mask_counts += trainer.mask_counts
            records[arm] = commit(run, trainer, paths, arm, cycle, qa)
            tokens_files[arm] = paths.checkpoints / records[arm]["probe_tokens"]
            run.log(f"{arm}: committed update {trainer.update_index} ({records[arm]['checkpoint']})")
            qa_tables.append(milestone_qa(run, trainer, arm, stop, qa, original))
            logs.append(log_table)
            stats.append(stat_table)
            reads += cycle_reads
            inputs.append(cycle_inputs)
            del trainer
            run.free()
    qa_all = {name: pd.concat([t[name] for t in qa_tables], ignore_index=True) for name in qa_tables[0]}
    return {"logs": pd.concat(logs, ignore_index=True), "stats": pd.concat(stats, ignore_index=True),
            "reads": pd.DataFrame(reads), "restarts": pd.concat(restarts, ignore_index=True) if restarts else
            pd.DataFrame(), "peaks": pd.DataFrame(peaks), "qa": qa_all, "mask_counts": mask_counts,
            "records": records}


def batch_identity(logs: pd.DataFrame, v1_logs: pd.DataFrame) -> pd.DataFrame:
    """Per arm and update: the batch identities and schedule values against V1's logs, and the loss difference.

    The control's ``loss`` and the treatment's ``global_loss`` are compared with V1's logged loss (reported, not
    required: CUDA backward kernels need not repeat bit for bit across jobs).

    .. code-block:: python

        table = batch_identity(logs, v1_logs)
    """
    v1 = v1_logs.set_index("step")
    rows = []
    for r in logs.to_dict("records"):
        if r["step"] not in v1.index:
            continue
        ref = v1.loc[r["step"]]
        loss = r["global_loss"] if r["arm"] == "global_patch" else r["loss"]
        rows.append({"arm": r["arm"], "step": r["step"],
                     **{f"{k}_equal": str(r[k]) == str(ref[k]) if k.endswith("sha256") else r[k] == ref[k]
                        for k in IDENTITY},
                     **{f"{k}_equal": float(r[k]) == float(ref[k]) for k in SCHEDULES},
                     "loss": loss, "v1_loss": float(ref["loss"]), "loss_diff": loss - float(ref["loss"])})
    table = pd.DataFrame(rows)
    flags = [c for c in table if c.endswith("_equal")]
    table["identity_equal"] = table[[f"{k}_equal" for k in IDENTITY]].all(axis=1)
    table["schedules_equal"] = table[[f"{k}_equal" for k in SCHEDULES]].all(axis=1)
    return table[["arm", "step", "identity_equal", "schedules_equal", *flags, "loss", "v1_loss", "loss_diff"]]


# ---------------------------------------------------------------------------------------------------------------------
# 5. Loader benchmarks
# ---------------------------------------------------------------------------------------------------------------------


def loader_benchmarks(run: Run, step_seconds: Mapping[str, float]) -> dict[str, pd.DataFrame]:
    """Loader-only runs at each configured cache cap, the page-cache test and the parts of one miss.

    .. code-block:: python

        out = loader_benchmarks(run, {"global": 0.36, "global_patch": 0.47})
    """
    rows, stats, reads = [], [], []
    for b in run.st.benchmarks:
        cap = int(float(b["cache_bytes"]))
        started = time.perf_counter()
        table, batch_reads = loader_benchmark(run.sampler(TimedStackCache(cap, bool(b["evict_pages"]))),
                                              int(b["updates"]), run.st.workers, str(b["label"]))
        tp = throughput(table, int(b["warm_from"]), step_seconds, run.st.workers)
        tp |= {f"workers_needed_{arm}": math.ceil(tp["build_seconds_mean"] / s) for arm, s in step_seconds.items()}
        rows.append({"source": "benchmark", "benchmark": str(b["label"]), "cache_bytes": cap,
                     "evict_pages": bool(b["evict_pages"]), "workers": run.st.workers, **tp})
        stats.append(table.assign(arm="", cycle=0, segment=0))
        reads.append(batch_reads)
        run.log(f"  loader {b['label']}: {tp['batches_per_s']:.2f} batches/s, hit rate {tp['hit_rate']:.3f}, "
                f"{tp['misses_per_batch']:.1f} misses/batch, worker private max {tp['worker_private_gb_max']:.2f} GB "
                f"(RSS incl. pages shared with the parent {tp['worker_max_rss_gb']:.2f} GB) "
                f"({time.perf_counter() - started:.1f} s)")
    files = (run.manifest[run.manifest["split"] == "train"].drop_duplicates("path").sort_values("path")
             .head(run.st.page_cache_files))
    pages = page_cache_check(files["path"].tolist(), files["file_sha256"].tolist())
    parts = miss_parts(files.head(10).to_dict("records"))
    return {"throughput": pd.DataFrame(rows), "stats": pd.concat(stats, ignore_index=True),
            "reads": pd.concat(reads, ignore_index=True) if reads else pd.DataFrame(), "pages": pages,
            "parts": parts}


def q2_summary(run: Run, timing: pd.DataFrame, epochs: pd.DataFrame, bench: Mapping[str, pd.DataFrame],
               reads: pd.DataFrame, step_seconds: Mapping[str, float], limits: Mapping[str, Any]) -> dict[str, Any]:
    """Question 2's numbers: the 21-family pilot, the benchmarks, miss costs and memory, with the regime summary.

    .. code-block:: python

        q2 = q2_summary(run, timing, epochs, bench, reads, step_seconds, limits)
    """
    steady = timing[~timing["excluded"]]
    tp = bench["throughput"].set_index("benchmark")
    pages = bench["pages"]
    evicted, reread = float(pages["evicted_s"].median()), float(pages["reread_s"].median())
    emulation = evicted >= 3 * reread
    pilot_reads = reads[reads["source"].isin(["checks", "pilot"])] if len(reads) else reads
    first = pilot_reads[pilot_reads["first_read"]] if len(pilot_reads) else pilot_reads
    again = pilot_reads[~pilot_reads["first_read"]] if len(pilot_reads) else pilot_reads
    stacks = run.manifest[run.manifest["split"] == "train"].drop_duplicates("path")
    out: dict[str, Any] = {
        "stacks_21": len(stacks), "stack_gb_21": float(stacks["file_bytes"].sum() / 1e9),
        "cache_bytes_per_worker": run.st.cache_bytes, "workers": run.st.workers,
        "pilot": {arm: {"steady_wait_s_mean": float(g["wait_seconds"].mean()),
                        "steady_wait_s_max": float(g["wait_seconds"].max()),
                        "first_epoch_wait_s_mean": float(timing[(timing["arm"] == arm) & timing["excluded"]
                                                                & (timing["reason"] != "checkpoint / QA boundary")]
                                                         ["wait_seconds"].mean())}
                  for arm, g in steady.groupby("arm")},
        "pilot_epochs_hit_rate_last": float(epochs.sort_values(["cycle", "epoch"]).groupby(["arm", "cycle"])
                                            ["hit_rate"].last().min()) if len(epochs) else math.nan,
        "benchmarks": tp[["batches_per_s", "hit_rate", "misses_per_batch", "build_seconds_mean",
                          *[c for c in tp if c.startswith(("implied_wait_s_", "workers_needed_"))],
                          "worker_max_rss_gb", "worker_private_gb_max", "worker_cache_gb_max"]].to_dict("index"),
        "miss_seconds": {"job_first_read_median": float(first["seconds"].median()) if len(first) else math.nan,
                         "job_first_reads": len(first),
                         "job_reread_median": float(again["seconds"].median()) if len(again) else math.nan,
                         "job_rereads": len(again),
                         "page_cache_file_read_median": reread, "dropped_pages_file_read_median": evicted,
                         "load_stack_page_cache_median": float(bench["parts"]["load_stack_s"].median()),
                         "stage3_lustre_stack_read_s": 0.01788, "stage3_page_cache_stack_read_s": 0.0025},
        "lustre_emulation": ("verified: dropping the pages made reads " f"{evicted / reread:.1f}x slower"
                             if emulation else
                             f"not verified (dropped-pages read {evicted * 1e3:.2f} ms vs re-read {reread * 1e3:.2f} "
                             "ms): Lustre misses are bounded with Stage 3's 17.9 ms per stack"),
        "memory": {"limit_bytes": limits.get("limit_bytes"), "slurm": limits.get("slurm"),
                   "worker_peak_rss_gb": float(bench["stats"]["max_rss_bytes"].max() / 1e9)},
        "step_seconds": dict(step_seconds),
    }
    return out


# ---------------------------------------------------------------------------------------------------------------------
# 6. The action
# ---------------------------------------------------------------------------------------------------------------------


def _figures(run: Run, tables: Mapping[str, pd.DataFrame], v1_step_s: float, step_seconds: Mapping[str, float]
             ) -> list[str]:
    """Write every Stage 4 figure (the notebook redraws the same ones from the tables)."""
    f = run.out / "figures"
    timing, cost = tables["step_timing"], tables["patch_cost"]
    assumption = float(run.cfg["planning"]["assumptions"]["patch_cost_factor"])
    bench = tables["loader_throughput"][tables["loader_throughput"]["source"] == "benchmark"]
    return [report.save_png(report.fig_step_time(timing, v1_step_s), f / "step_time.png", run.roots),
            report.save_png(report.fig_ratio(cost, assumption), f / "patch_factor.png", run.roots),
            report.save_png(report.fig_wait(timing), f / "data_wait.png", run.roots),
            report.save_png(report.fig_cache_hits(tables["cache_stats"]), f / "cache_hit_rate.png", run.roots),
            report.save_png(report.fig_loader_rates(bench, step_seconds), f / "loader_rates.png", run.roots),
            report.save_png(report.fig_coverage(tables["mask_coverage"]), f / "mask_coverage.png", run.roots),
            report.save_png(report.fig_training(tables["logs"]), f / "training.png", run.roots),
            report.save_png(report.fig_qa(tables["spatial_qa"]), f / "spatial_qa.png", run.roots),
            report.save_png(report.fig_run_matrix(tables["run_matrix_totals"]), f / "run_matrix.png", run.roots)]


def setup(config: Path | str, log: Callable[[str], None]) -> Run:
    """Load the configuration, V1 evidence, manifest, schedules and devices, and refuse a mismatched job.

    Raises
    ------
    Refused
        On the CPU without ``ssl_v2.smoke``, or on another GPU model than ``ssl_v2.gpu_name``.

    .. code-block:: python

        run = setup("configs/pilot_v2.yaml", print)
    """
    cfg = load_v2_config(config)
    roots = v2_roots(cfg)
    v1 = cohort.v1_config(cfg)
    st = stage4_settings(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and st.smoke is None:
        raise Refused("verify_ssl needs the GPU (sbatch slurm/v2_stage04_ssl.sbatch); CPU runs need ssl_v2.smoke")
    if device.type == "cuda" and torch.cuda.get_device_name(device) != st.gpu_name and st.smoke is None:
        raise Refused(f"GPU {torch.cuda.get_device_name(device)}: Stage 4 times the step on {st.gpu_name} (V1's GPU)")
    s1, c5 = pilot.settings(v1), stage05.settings(v1)
    manifest = load_training_manifest(v1)
    probe_sampler = QuartetSampler(manifest, st.arm, st.seed, s1.batch, s1.dose_range, TimedStackCache(st.cache_bytes))
    clock = pilot.horizon(s1, probe_sampler.updates_per_epoch)
    total = int(clock["total_updates"])
    if st.smoke:
        n = int(st.smoke["updates_per_cycle"])
        bounds = {1: (0, n), 2: (n, 2 * n)}
    else:
        bounds = {m["cycle"]: (0 if m["cycle"] == 1 else clock["milestones"][m["cycle"] - 2]["update"], m["update"])
                  for m in clock["milestones"]}
    job = pilot.job_id()
    runs = roots.guard(roots.runs / st.run_id / f"job_{job}")
    if runs.exists():
        raise Refused(f"{runs} exists: one run folder per job")
    log(f"verify_ssl on {platform.node()} (SLURM_JOB_ID={os.environ.get('SLURM_JOB_ID')}), device {device}"
        f"{' ' + torch.cuda.get_device_name(device) if device.type == 'cuda' else ''}, python {sys.executable}, torch "
        f"{torch.__version__}; horizon {total} updates, cycles {bounds}; smoke {bool(st.smoke)}")
    return Run(cfg=cfg, v1=v1, roots=roots, st=st, s1=s1, c5=c5, device=device,
               precision=stage05.training_precision(c5, device), manifest=manifest,
               schedules=build_schedules(v1["model"], total, s1.batch), total=total, bounds=bounds,
               masker=PatchMasker(probe_sampler.logical_ids, st.seed, st.patch.mask_ratio),
               probe_sampler=probe_sampler, out=roots.stage_dir(STAGE), runs=runs, job=job, log=log)


def run_verify_ssl(config: Path | str, log: Callable[[str], None] = lambda m: print(m, flush=True)
                   ) -> dict[str, Any]:
    """The ``verify_ssl`` action (module docstring): every table, figure, check and ``stage.json`` of Stage 4.

    .. code-block:: python

        result = run_verify_ssl("configs/pilot_v2.yaml")
    """
    wall = time.perf_counter()
    run = setup(config, log)
    st, out, roots = run.st, run.out, run.roots
    limits = memory_limits()
    tables: dict[str, pd.DataFrame] = {}
    phases: dict[str, float] = {}

    def phase(name: str, started: float) -> None:
        phases[name] = time.perf_counter() - started
        log(f"[{name}] {phases[name]:.1f} s")

    # 1. Fixtures (CPU).
    t0 = time.perf_counter()
    hand, hand_arrays = hand_fixture()
    sink, sink_arrays = sinkhorn_fixture(run.c5.sinkhorn_abs, st.patch.sinkhorn_iterations)
    schedules, schedule_checks = schedule_rows(run)
    tables["schedules"] = schedules
    identity = init_identity(run)
    phase("fixtures, schedules, initial models", t0)

    # Batches of the checks, realized once in this process (their stack reads are timed).
    t0 = time.perf_counter()
    clock = run.c5.update_index
    freeze = schedule_steps(run.v1["model"], run.total)["prototype_freeze"]
    tail = max(st.preflight_steps)
    needed = sorted({*st.preflight_steps, *range(1, st.warm_updates + 1), freeze - 1, freeze, clock, clock + 1})
    batches, data_seconds = {}, {}
    for t in needed:
        started = time.perf_counter()
        batches[t] = run.probe_sampler.batch(t)
        data_seconds[t] = time.perf_counter() - started
    if batches[tail].x.shape[1] >= run.s1.batch:
        raise Refused(f"preflight step {tail} is not V1's tail batch ({batches[tail].x.shape[1]} examples)")
    check_reads = [r | {"source": "checks", "arm": "", "cycle": 0} for r in run.probe_sampler.cache.take_reads()]
    masks_table = masker_fixture(run.masker, batches[0], st.patch.mask_ratio)
    qa = pilot.qa_inputs(run.manifest, run.s1)
    if st.smoke:
        qa = qa_subset(qa, int(st.smoke["qa_quartets"]))
    preread = set(qa.batch.views["path"]) if "path" in qa.batch.views else set()
    original, _ = build_backbone(run.v1["backbone"], run.device)
    phase("check batches, QA quartets, original encoder", t0)

    # 2-3. Parity, gradients, arithmetic, preflight.
    t0 = time.perf_counter()
    parity_table = parity(run, batches)
    phase("parity", t0)
    t0 = time.perf_counter()
    grad_tensors, grad_checks = gradient_checks(run, batches, original)
    real, real_arrays = real_batch_arithmetic(run, batches[tail], tail)
    phase("gradient checks and real-batch arithmetic", t0)
    t0 = time.perf_counter()
    preflight = ssl_preflight(run, batches, data_seconds)
    phase("preflight", t0)
    del batches
    run.free()

    fixtures = pd.concat([hand, sink, masks_table, real], ignore_index=True)
    tables["loss_fixtures"] = fixtures
    write_npz(out / "fixtures.npz", hand_arrays | sink_arrays | real_arrays, roots)
    tables["init_identity"], tables["parity"] = identity, parity_table
    tables["gradient_checks"] = pd.concat([grad_checks.assign(kind="check"),
                                           grad_tensors.assign(kind="tensor", check=grad_tensors["name"])],
                                          ignore_index=True)
    tables["ssl_preflight"] = preflight

    # 4. Pilot.
    t0 = time.perf_counter()
    pilot_out = pilot_run(run, qa, original)
    phase("pilot (both arms, two cycles, QA)", t0)
    logs = pilot_out["logs"]
    timing = report.timing_table(logs, run.bounds, st.exclude_first, st.exclude_last)
    boot = report.ratio_bootstrap(timing, st.draws, st.boot_seed)
    steady = timing[~timing["excluded"]]
    step_seconds = {arm: float(g["step_seconds"].mean()) for arm, g in steady.groupby("arm")}
    for arm in ARMS:   # smoke runs may have no steady update
        step_seconds.setdefault(arm, float(timing.loc[timing["arm"] == arm, "step_seconds"].mean()))

    # 5. Loader benchmarks.
    t0 = time.perf_counter()
    bench = loader_benchmarks(run, step_seconds)
    phase("loader benchmarks", t0)

    # 6. Tables.
    v1_logs = pd.concat([pd.read_csv(st.v1_run / "logs" / f"ssl_cycle{c}.csv").assign(cycle=c) for c in (1, 2)],
                        ignore_index=True)
    v1_bounds = {1: (0, run.total // 2), 2: (run.total // 2, run.total)}
    rates = dataplan.evidence_rates(run.cfg)
    v1_step_s = float(rates["ssl_step_s"])
    assumption = float(run.cfg["planning"]["assumptions"]["patch_cost_factor"])
    cost = report.patch_cost(timing, pilot_out["peaks"], st.draws, st.boot_seed, v1_step_s,
                             report.v1_steady(v1_logs, v1_bounds, st.exclude_first, st.exclude_last), assumption)
    identity_table = batch_identity(logs, v1_logs)
    all_reads = pd.concat([pd.DataFrame(check_reads), pilot_out["reads"], bench["reads"]], ignore_index=True)
    all_reads = classify_reads(all_reads)
    all_reads["first_read"] &= ~all_reads["path"].isin(preread)
    cache_stats = pd.concat([pilot_out["stats"], bench["stats"]], ignore_index=True)
    epochs = report.pilot_epochs(timing, pilot_out["stats"], st.workers)
    throughput_table = pd.concat([epochs, bench["throughput"]], ignore_index=True)
    q2 = q2_summary(run, timing, epochs, bench, all_reads, step_seconds, limits)

    # The run matrix at measured rates; data wait per update by cache regime (pilot: fits; benchmark b: exceeds).
    stage3 = json.loads((st.stage3_verified / "stage.json").read_text())
    design = report.matrix_design(stage3)
    b_label = next(b["label"] for b in st.benchmarks if b["label"].startswith("b"))
    b_rate = float(bench["throughput"].set_index("benchmark").loc[b_label, "batches_per_s"])
    pilot_wait = {arm: float(steady.loc[steady["arm"] == arm, "wait_seconds"].mean()) for arm in ARMS}

    def waits(s: float, f: float) -> dict[str, dict[str, float]]:
        return {"global": {"fits": pilot_wait["global"], "exceeds": max(0.0, 1 / b_rate - s)},
                "global_patch": {"fits": pilot_wait["global_patch"], "exceeds": max(0.0, 1 / b_rate - s * f)}}

    s, f = boot.get("control_mean", step_seconds["global"]), boot.get("ratio", math.nan)
    # Reproduce the prior forecast using the patch factor frozen with the Stage 3 evidence.
    verified = pd.read_csv(st.stage3_verified / "run_matrix.csv")
    verified = verified[verified["rates"] == "v1"].reset_index(drop=True)
    stage3_factor = float(verified.loc[verified["objective"] == "global_patch", "patch_factor"].unique().item())
    scenarios = [{"basis": "v1 (Stage 3)", "ssl_step_s": v1_step_s, "patch_factor": stage3_factor, "waits": None},
                 {"basis": "stage4 measured", "ssl_step_s": s, "patch_factor": f, "waits": waits(s, f)}]
    if "ratio_low" in boot:
        scenarios += [{"basis": "stage4 low", "ssl_step_s": boot["control_low"], "patch_factor": boot["ratio_low"],
                       "waits": waits(boot["control_low"], boot["ratio_low"])},
                      {"basis": "stage4 high", "ssl_step_s": boot["control_high"], "patch_factor": boot["ratio_high"],
                       "waits": waits(boot["control_high"], boot["ratio_high"])}]
    matrix = report.measured_matrix(run.cfg, design, rates, scenarios, st.cache_bytes)
    totals = report.matrix_totals(matrix)
    again = matrix[matrix["rates"] == "v1 (Stage 3)"].reset_index(drop=True)
    numeric = [c for c in verified if pd.api.types.is_numeric_dtype(verified[c])]
    reproduced = bool(len(again) == len(verified) and (again["run"] == verified["run"]).all()
                      and np.allclose(again[numeric].to_numpy(float), verified[numeric].to_numpy(float), rtol=0,
                                      atol=1e-12))

    patch_logs = logs[logs["arm"] == "global_patch"]
    coverage = report.coverage_table(pilot_out["mask_counts"], int(patch_logs["masked_images"].sum()),
                                     run.manifest.loc[run.manifest["split"] == "train", "semiangle_effective_mrad"],
                                     st.patch.mask_ratio)
    q = st.qa["flags"]
    qa_summary = pilot_out["qa"]["summary"]
    flags = qa_flags(qa_summary, float(q["rank_floor"]), float(q["position_rise"]), float(q["prototype_floor"]))

    tables |= {"logs": logs, "step_timing": timing, "patch_cost": cost, "batch_identity": identity_table,
               "loader_throughput": throughput_table, "cache_stats": cache_stats, "stack_reads": all_reads,
               "page_cache": bench["pages"], "miss_parts": bench["parts"], "mask_coverage": coverage,
               "spatial_qa": qa_summary, "spatial_qa_flags": flags, "spatial_qa_drift": pilot_out["qa"]["drift"],
               "spatial_qa_similarity": pilot_out["qa"]["similarity"],
               "spatial_qa_location": pilot_out["qa"]["location"], "restart": pilot_out["restarts"],
               "peak_memory": pilot_out["peaks"], "run_matrix_measured": matrix, "run_matrix_totals": totals}
    written = {("ssl_logs" if name == "logs" else name): write_csv(
        out / f"{'ssl_logs' if name == 'logs' else name}.csv", table, roots) for name, table in tables.items()}
    figures = _figures(run, tables, v1_step_s, step_seconds)

    # Checks.
    parity_ok, parity_text = parity_verdict(parity_table)
    ident = identity_table.groupby("arm")[["identity_equal", "schedules_equal"]].all()
    loss_diff = identity_table.groupby("arm")["loss_diff"].apply(lambda d: float(d.abs().max()))
    compared = identity_table.groupby("arm")["step"].nunique()
    a_parts = {
        "parity": parity_ok, "init": bool(identity["passed"].all()),
        "batch identity": bool(ident.all().all()) and len(ident) == 2,
        "schedules": all(r["passed"] for r in schedule_checks),
        "fixtures": bool(fixtures["passed"].all()), "gradients": bool(grad_checks["passed"].all())}
    a_observed = (f"parity: {parity_text}. Initial models: {int(identity['passed'].sum())}/{len(identity)} identity "
                  f"rows. Batch identity and schedules vs V1 logs: "
                  + ", ".join(f"{arm} {compared[arm]} updates identity {ident.loc[arm, 'identity_equal']} schedules "
                              f"{ident.loc[arm, 'schedules_equal']} (loss max |diff| vs V1 log {loss_diff[arm]:.3g})"
                              for arm in ident.index)
                  + f". Schedules bitwise V1 Stage 5: {a_parts['schedules']}. Fixtures {int(fixtures['passed'].sum())}/"
                  f"{len(fixtures)} (hand, Sinkhorn local == gloo == float64, masks, real tail batch). Gradient checks "
                  f"{int(grad_checks['passed'].sum())}/{len(grad_checks)}.")
    restarts = pilot_out["restarts"]
    preflight_summary = preflight[preflight["phase"] == "summary"].set_index("arm")
    qa_done = qa_summary.groupby(["arm", "update"]).ngroups
    expected_milestones = len(ARMS) * (len(run.bounds) + 1)
    peak = preflight_summary.get("peak_allocated_gb", pd.Series(dtype=float))
    b_parts = {
        "ema and freeze": bool(grad_checks.loc[grad_checks["check"].str.contains("EMA|prototype layers"),
                                               "passed"].all()),
        "restart": len(restarts) > 0 and bool(restarts["passed"].all()),
        "qa": qa_done == expected_milestones,
        "preflight": bool(preflight_summary["all_applied"].all())
        and bool((preflight_summary["tail_koleo_pool_distinct"] == preflight_summary["tail_examples"]).all()),
        "budget": reproduced and math.isfinite(f)}
    b_observed = (f"EMA incl. patch head and prototype freeze: {b_parts['ema and freeze']}. Restart into a fresh "
                  f"trainer: {int(restarts['passed'].sum()) if len(restarts) else 0}/{len(restarts)} checks passed, "
                  f"bitwise {int(restarts['bitwise'].sum()) if len(restarts) else 0}. Spatial QA milestones "
                  f"{qa_done}/{expected_milestones}; flags: "
                  + "; ".join(f"{r.arm} {r.update}: collapse {r.collapse}, absolute position {r.absolute_position}"
                              for r in flags.itertuples())
                  + f". Preflight: s/update {preflight_summary['seconds_per_update'].round(3).to_dict()}, peak GB "
                  f"{peak.round(2).to_dict()}, tail {preflight_summary['tail_examples'].to_dict()} examples with KoLeo "
                  f"pool {preflight_summary['tail_koleo_pool_distinct'].to_dict()}. Patch factor {f:.3f} "
                  f"[{boot.get('ratio_low', math.nan):.3f}, {boot.get('ratio_high', math.nan):.3f}]; Stage 3 matrix "
                  f"reproduced {reproduced}; measured total "
                  f"{totals.set_index('rates').loc['stage4 measured', 'total_gpu_h_with_wait']:.2f} GPU-h.")
    status = (lambda ok: "PENDING" if st.smoke else ("PASS" if ok else "FAIL"))
    smoke_note = "CPU smoke run (fewer updates and QA frames): evidence comes from the GPU job" if st.smoke else ""
    inputs = {"config_sha256": sha256_file(Path(config)), "v1_config_sha256": run.cfg["v1"]["config_sha256"],
              "sources": {name: sha256_file(Path(pilot.__file__).parent / name) for name in SOURCES},
              "v1_logs": str(st.v1_run / "logs"), "stage3_verified": str(st.stage3_verified), "job": run.job}
    evidence = [str(out / f"{n}.csv") for n in written] + figures + [str(out / "fixtures.npz"), str(run.runs)]
    rows = [CheckRow("V2-04A", status(all(a_parts.values())),
                     "global control = V1 update bit for bit (or V1's own repeat floor explained); initial global "
                     "parts = V1 build_ssl_model; batch identity and schedules = V1 physical_fixed seed 0 over "
                     "updates 0-499; patch arithmetic fixtures; local Sinkhorn == explicit == one-rank gloo; "
                     "finite targets summing to 1; gradients on the intended tensors",
                     a_observed + f" Parts: {a_parts}.", inputs, evidence, smoke_note),
            CheckRow("V2-04B", status(all(b_parts.values())),
                     "EMA includes the patch head; prototype freeze follows V1; restart into a fresh trainer "
                     "verified; spatial QA at 0/250/500 for both arms with collapse and absolute-position flags; "
                     "ssl_preflight with the tail batch, exact KoLeo pool, memory and throughput; measured budget "
                     "and run_matrix_measured.csv", b_observed + f" Parts: {b_parts}.", inputs, evidence, smoke_note)]
    totals_by = totals.set_index("rates")
    extra = {
        "job": run.job, "device": str(run.device), "precision": run.precision, "smoke": st.smoke,
        "wall_s": time.perf_counter() - wall, "phases_s": phases, "memory_limits": limits,
        "settings": {"patch": asdict(st.patch), "mask_scheme": MASK_SCHEME, "head_init_scheme": HEAD_INIT_SCHEME,
                     "bounds": run.bounds, "order": st.order, "workers": st.workers, "cache_bytes": st.cache_bytes,
                     "exclusions": {"first": st.exclude_first, "last": st.exclude_last},
                     "bootstrap": {"draws": st.draws, "seed": st.boot_seed}},
        "q1": {"bootstrap": boot, "step_seconds_steady_mean": step_seconds,
               "v1_ssl_step_s": v1_step_s, "assumption": assumption,
               "run_matrix": totals_by.to_dict("index"), "stage3_matrix_reproduced": reproduced},
        "q2": q2,
        "parity": {"ok": parity_ok, "text": parity_text},
        "outputs": {name: {"path": str(out / f"{name}.csv"), "sha256": sha} for name, sha in written.items()},
        "figures": figures, "runs": str(run.runs),
        "records": {arm: {k: r[k] for k in ("checkpoint", "checkpoint_sha256", "update_index")}
                    for arm, r in pilot_out["records"].items()},
        "next": "Iman: verify the job snapshot (verify_stage04.py), then bulk generation (V2_STAGE_STATUS.md)",
    }
    write_stage(roots, STAGE, TITLE, rows, extra)
    log(f"verify_ssl done in {time.perf_counter() - wall:.0f} s: V2-04A {rows[0].status}, V2-04B {rows[1].status}")
    return {"checks": {r.id: r.status for r in rows}, "patch_factor": f, "step_seconds": step_seconds,
            "out": str(out), "runs": str(run.runs)}
