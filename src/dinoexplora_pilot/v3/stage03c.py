"""V3 Stage 3C-1 and 3C-M (V3.5 amendment; design freeze ``reports/v3/stage_03c/freeze_r2``).

Does frozen DINO add information to a competent image detector? Supervised heads only (no SSL, no encoder gradient,
no fresh validation or test frame, no 3C-2). One allocation runs registered, resumable steps; each writes a receipt
bound to the plan fingerprint (identical resume only):

1. **Inputs** (A100): the pins (amendment, freeze r2, proposal r1, the verified 1A/3A/3B snapshots, derangement,
   DINOv3 weights, the random patch digest); training frames and dense targets, which must equal Stage 3A's sealed
   record; the original encoder's block-2 and block-11 training tokens, which must equal V2's feature cache; the
   training donors (frozen derangement).
2. **Fits** (A100): IMG_h0 (Stage 3A IMG, which it must reproduce bitwise), IMG_h1, HYB-orig, HYB-wf and HYB-rp at
   head seeds h0 and h1 (zero-initialized token injection, branch telemetry), the H0 block-2 refit (must equal Stage
   3A's H0) and the 3C-M probes M-rp, M-pe, M-pe-na, M-b11; then a 25-update replay of HYB-orig_h0 without telemetry.
3. **Predictions** (A100): every fit at e020 and e050 and every probe at e050 on the six conditions (decoded tables),
   the inference ablations of HYB-orig e050 (donor tokens, zeroed injection), the mean training maps, the half-patch
   shift maps and the inference cost; the archived SSL seed similarity.
4. **Scoring** (CPU): the full Stage 1 partitions, one Stage 3A partition rescored (must equal the snapshot), the
   content controls, the ablations and the shift tasks.
5. **Summary**: scores, head-seed-paired contrasts, the registered D reading at e050 (and e020, diagnostic), 4 mrad
   recovery, content margins, strata, strength, telemetry, ablations, 3C-M tables (PENDING until the agent verifies).

Outputs in ``reports/v3/stage_03c/job_<id>/`` (see ``REPORT.md`` there).

.. code-block:: python

    # on the allocated A100 (slurm/v3_stage03c_hybrid.sbatch):
    hybrid("configs/pilot_v3.yaml", "job_123", workers=16)
"""

import fcntl
import os
import platform
import resource
import socket
import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields, replace
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dinoexplora_pilot.v3 import diagnostics as dg
from dinoexplora_pilot.v3 import hybrid as hy
from dinoexplora_pilot.v3 import metrics, scoring
from dinoexplora_pilot.v3 import readout as ro
from dinoexplora_pilot.v3 import representation as rep
from dinoexplora_pilot.v3 import stage03a as s3a
from dinoexplora_pilot.v3 import stage03b as s3b
from dinoexplora_pilot.v3.common import (
    V3Roots,
    fingerprint,
    git_state,
    load_v3_config,
    read_json,
    require,
    sha256_file,
    v3_roots,
    write_csv,
    write_json,
    write_parquet,
    write_text,
)
from dinoexplora_pilot.v3.stage01 import Checks, _module_files, log
from dinoexplora_pilot.v3.stage02 import (
    COMPOSITE,
    _mask,
    frame_arrays,
    load_base,
    pinned,
    seal_step,
    snapshot_sums,
    split_frames,
    step_done,
)

TITLE = "Stage 3C-1: frozen DINO tokens added to the image detector, with controls and the 3C-M diagnostic (V3.5)"
STAGE = "3C-1"
CHECK_IDS = ("V3-03C-fixtures", "V3-03C-inputs", "V3-03C-parity", "V3-03C-donors", "V3-03C-init", "V3-03C-encoder",
             "V3-03C-fits", "V3-03C-maps", "V3-03C-scoring", "V3-03C-telemetry", "V3-03C-diagnostics",
             "V3-03C-summary")
ARMS = ("IMG", "HYB-orig", "HYB-wf", "HYB-rp")
SEEDS = ("h0", "h1")
FITS = tuple(f"{a}_{s}" for a in ARMS for s in SEEDS)
NEW_FITS = FITS[1:]                       # IMG_h0 is the Stage 3A parity refit (its 3A evidence is reused)
B2 = "M-b2"                               # the H0 block-2 refit (Stage 3A H0/e050 evidence is reused)
PROBES = ("M-rp", "M-pe", "M-pe-na", "M-b11")
M_SOURCES = ("M-rp", "M-pe", "M-pe-na", B2, "M-b11")
SHIFT_SOURCES = (*M_SOURCES, "IMG_h0")
FEATURE_OF = {"IMG": None, "HYB-orig": "orig", "HYB-wf": "wf", "HYB-rp": "rp", "M-rp": "rp", "M-pe": "pe",
              "M-pe-na": "pe-na", "M-b11": "b11", B2: "orig"}
CONTRASTS = (("delta_IMG", "HYB-orig", "IMG"), ("delta_rp", "HYB-orig", "HYB-rp"), ("delta_wf", "HYB-orig", "HYB-wf"),
             ("rp_vs_IMG", "HYB-rp", "IMG"), ("wf_vs_IMG", "HYB-wf", "IMG"))
M_COMPARISONS = (("M-rp", "M-pe-na"), ("M-pe", "M-pe-na"), ("M-rp", "M-pe"), ("M-pe", B2), (B2, "M-b11"),
                 ("M-pe", "M-b11"))
VARIANTS = ("own", "donor_tokens", "zero_injection")
SAME_AS_3A = s3b.SAME_AS_3A
COUNTS = {"fits": len(FITS), "new_fits": len(NEW_FITS), "probe_fits": len(PROBES), "h0_refit": 1,
          "full_partitions": len(NEW_FITS) * 2 * 6 + len(PROBES) * 6, "reuse_rescorings": 1,
          "light_tasks": len(NEW_FITS) * 2 * 2 + 2 * 3 * 5 + len(PROBES) * 2 + len(SHIFT_SOURCES) * 2}


def fit_name(arm: str, seed: str) -> str:
    """``HYB-orig_h0``.

    .. code-block:: python

        fit_name("HYB-wf", "h1")   # 'HYB-wf_h1'
    """
    return f"{arm}_{seed}"


def arm_of(fit: str) -> str:
    """The arm of a fit name (a probe name is its own arm).

    .. code-block:: python

        arm_of("HYB-orig_h1")   # 'HYB-orig'
    """
    return fit.rsplit("_", 1)[0]


def seed_of(fit: str) -> str:
    """The head seed of a fit name.

    .. code-block:: python

        seed_of("IMG_h0")   # 'h0'
    """
    return fit.rsplit("_", 1)[1]


def head_seeds(cfg: Mapping[str, Any], seed: str) -> tuple[int, int]:
    """(probe seed, order seed) of a registered head seed.

    .. code-block:: python

        head_seeds(cfg, "h1")   # (19, 31)
    """
    s = cfg["stage03c"]["head_seeds"][seed]
    return int(s["probe_seed"]), int(s["order_seed"])


@dataclass(frozen=True)
class FitSpec:
    """One registered fit: name, head kind (``IMG``, ``HYB`` or ``H0``), feature, seeds, audit and telemetry.

    .. code-block:: python

        spec = {s.name: s for s in fit_specs(cfg)}["HYB-wf_h1"]
    """

    name: str
    kind: str
    feature: str | None
    probe_seed: int
    order_seed: int
    audited: bool
    telemetry: bool

    @property
    def loss_id(self) -> str:
        """The readout loss set (hybrids train IMG's four components)."""
        return "H0" if self.kind == "H0" else "IMG"


def fit_specs(cfg: Mapping[str, Any]) -> list[FitSpec]:
    """The 8 Stage 3C-1 fits (arms x head seeds), the H0 block-2 refit and the four 3C-M probes, in fit order.

    .. code-block:: python

        [s.name for s in fit_specs(cfg)][:3]   # ['IMG_h0', 'IMG_h1', 'HYB-orig_h0']
    """
    specs = []
    for arm in ARMS:
        for seed in SEEDS:
            p, o = head_seeds(cfg, seed)
            specs.append(FitSpec(fit_name(arm, seed), "IMG" if arm == "IMG" else "HYB", FEATURE_OF[arm], p, o,
                                 True, arm != "IMG"))
    p, o = head_seeds(cfg, cfg["stage03c"]["mechanism"]["head_seed"])
    specs += [FitSpec(name, "H0", FEATURE_OF[name], p, o, False, False) for name in (B2, *PROBES)]
    return specs


def start_of(spec: FitSpec) -> Any:
    """The frozen canonical start of a fit (CPU, eval).

    .. code-block:: python

        start_of(spec)
    """
    return hy.hybrid_start(spec.probe_seed) if spec.kind == "HYB" else ro.start(spec.kind, spec.probe_seed)


def inputs_of(spec: FitSpec, images: Any, feats: Mapping[str, Any]) -> Callable[[Any], tuple[Any, ...]]:
    """A function of row indices (tensor or slice) returning the head's inputs: IMG the model input, the hybrid the
    model input and its tokens, H0 its tokens.

    .. code-block:: python

        fn = inputs_of(spec, td.images, feats)
        x = fn(slice(0, 64))
    """
    if spec.kind == "IMG":
        return lambda index: (images[index],)
    z = feats[spec.feature]
    if spec.kind == "HYB":
        return lambda index: (images[index], z[index])
    return lambda index: (z[index],)


# ---------------------------------------------------------------------------------------------------------------------
# Pure helpers (fixtures and the independent checker reproduce these definitions)
# ---------------------------------------------------------------------------------------------------------------------


def donor_checks(family: Sequence[str], angle: np.ndarray, depth: np.ndarray, alpha: np.ndarray, donor: np.ndarray,
                 derangement: Mapping[str, str], label: str) -> list[dict[str, Any]]:
    """The registered donor checks of one split or condition: every frame has a donor in the same set, no family is
    its own donor, the donor family is the frozen derangement's, and nominal angle, depth and effective semiangle are
    equal.

    .. code-block:: python

        rows = donor_checks(fam, angle, depth, alpha, idx, der_train, "train")
    """
    fam = np.asarray(family, dtype=object)
    d = np.asarray(donor, np.int64)
    n = len(fam)
    inside = bool(len(d) == n and (d >= 0).all() and (d < n).all())
    rows = [{"set": label, "check": "every frame has a donor in the same set", "ok": inside,
             "observed": f"{len(d)} donors for {n} frames"}]
    if not inside:
        return rows
    same_family = int((fam[d] == fam).sum())
    rows.append({"set": label, "check": "no fixed point (donor family differs)", "ok": same_family == 0,
                 "observed": f"{same_family} frames with their own family"})
    wrong = int(sum(fam[d[i]] != derangement.get(fam[i]) for i in range(n)))
    rows.append({"set": label, "check": "donor family equals the frozen derangement", "ok": wrong == 0,
                 "observed": f"{wrong} mismatches"})
    for what, v in (("nominal angle", angle), ("depth", depth), ("effective semiangle", alpha)):
        v = np.asarray(v)
        bad = int((v[d] != v).sum())
        rows.append({"set": label, "check": f"equal {what}", "ok": bad == 0, "observed": f"{bad} mismatches"})
    return rows


def shift_support(alpha: float, shift: Sequence[int], border: int) -> np.ndarray:
    """The half-patch shift test's common support: the frame's decode mask at p and at p + shift, without a
    ``border`` px band on every side.

    .. code-block:: python

        support = shift_support(2.0, (8, 8), 16)
    """
    s = ro.support_2d(_mask(float(alpha)), [(int(shift[0]), int(shift[1]))])
    b = int(border)
    if b:
        s[:b] = False
        s[-b:] = False
        s[:, :b] = False
        s[:, -b:] = False
    return s


def _shift_worker(task: tuple[np.ndarray, np.ndarray, float, tuple[int, int], int]
                  ) -> tuple[np.ndarray, np.ndarray]:
    """Worker: the unshifted and the shifted-back centre maps of one frame decoded on the same common support."""
    from dinoexplora_pilot.detection import candidates

    base_map, back, alpha, shift, border = task
    support = shift_support(alpha, shift, border)
    return candidates(base_map, support), candidates(back, support)


def first_step_ok(first: Mapping[str, Any]) -> bool:
    """The gating first-step checks of a hybrid fit: start outputs equal IMG's, the IMG part starts as IMG's start,
    P's update-1 gradient finite and > 0, and P's weight nonzero after update 1.

    .. code-block:: python

        first_step_ok(fit_record["first_step"])
    """
    keys = ("initial_center_equal_img", "initial_offset_equal_img", "initial_strength_equal_img",
            "initial_img_digest_equal")
    g = float(first.get("projection_grad_norm_update1", float("nan")))
    w = float(first.get("projection_weight_l2_after_update1", float("nan")))
    return bool(all(first.get(k) is True for k in keys) and np.isfinite(g) and g > 0 and np.isfinite(w) and w > 0)


# ---------------------------------------------------------------------------------------------------------------------
# Plan, pins and job context
# ---------------------------------------------------------------------------------------------------------------------


def readout_settings(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Stage 3A's registered settings with Stage 3C's extraction blocks (2 for the tokens, 11 for 3C-M).

    .. code-block:: python

        st = readout_settings(cfg)   # st["blocks"] == [2, 11]
    """
    return {**cfg["stage03a"], "heads": ["IMG", "H0"], "blocks": [int(cfg["stage03c"]["block"]), 11]}


def make_plan(cfg: Mapping[str, Any], run_id: str) -> dict[str, Any]:
    """The registered Stage 3C-1 plan; its fingerprint binds every step receipt (identical resume only).

    .. code-block:: python

        plan = make_plan(cfg, "job_123")
    """
    st = {k: v for k, v in cfg["stage03c"].items() if k != "workers"}
    return {"stage": STAGE, "run_id": run_id, "settings": st,
            "stage03a_settings": {k: v for k, v in cfg["stage03a"].items() if k != "workers"},
            "readout_version": ro.VERSION, "hybrid_version": hy.VERSION, "representation_version": rep.VERSION,
            "diagnostics_version": dg.VERSION,
            "metric_spec_sha256": fingerprint(metrics.specification(cfg["stage01"]["metrics"])),
            "physical_weights": cfg["stage01"]["physical_weights"], "code": _module_files(),
            "v2_config_sha256": cfg["paths"]["v2_config_sha256"],
            "matrix": {"fits": list(FITS), "new_fits": list(NEW_FITS), "probes": list(PROBES), "h0_refit": B2,
                       "reused": {"IMG_h0 e020/e050": "verified Stage 3A snapshot after a bitwise refit",
                                  "M-b2 (H0/e050)": "verified Stage 3A snapshot after a bitwise refit"}},
            "counts": COUNTS,
            "resources": {"request": "1 A100 40 GB, 32 CPUs, 4 h (shared QOS)",
                          "estimate": ("inputs 3-5 min; fits 78-83 min; predictions, ablations, shift and cost "
                                       "12-15 min; seed similarity 2-3 min; scoring 32-55 min; summary ~5 min; "
                                       "notebook and checker 8-12 min: about 2.4-3.0 A100-h"),
                          "storage_estimate_GB": 3.5}}


def verify_pins(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """The amendment, freeze r2 (every listed file), proposal r1, the verified Stage 3A and 3B snapshots, the
    derangement, the DINOv3 weights, the V2 archive and the random patch embedding, each as pinned.

    .. code-block:: python

        pins = verify_pins(cfg)
        pins["img_fit"]["initial_state"]
    """
    st = cfg["stage03c"]
    require(tuple(st["arms"]) == ARMS and tuple(st["head_seeds"]) == SEEDS, "Stage 3C arms or head seeds changed")
    require([head_seeds(cfg, s) for s in SEEDS] == [(17, 29), (19, 31)], "registered head seeds changed")
    require([int(b) for b in st["budgets"]] == [20, 50] and int(st["primary_budget"]) == 50,
            "registered budgets changed")
    require(tuple(st["mechanism"]["probes"]) == PROBES, "registered 3C-M probes changed")
    require(tuple(st["reliance"]["variants"]) == VARIANTS, "registered ablation variants changed")
    am = st["amendment"]
    require(sha256_file(am["path"]) == am["sha256"], "the V3.5 amendment changed")
    fz = st["freeze"]
    folder = Path(fz["folder"])
    require(sha256_file(folder / "SHA256SUMS") == fz["sha256sums_sha256"], "freeze r2 SHA256SUMS changed")
    fsums = snapshot_sums(folder)
    for rel in fsums:
        pinned(folder, rel, fsums)
    matrix = read_json(folder / "matrix.json")
    require(matrix["stage"] == "3C" and matrix["revision"] == "r2", "not the Stage 3C freeze r2 matrix")
    require([f["fit"] for f in matrix["fits"]] == list(FITS), "freeze r2 fits differ from the registered matrix")
    p1 = st["proposal_r1"]
    for name, digest in (("PROPOSAL.md", p1["proposal_sha256"]), ("matrix.json", p1["matrix_sha256"])):
        require(sha256_file(Path(p1["folder"]) / name) == digest, f"proposal r1 {name} changed")
    a = st["stage03a"]
    snap = Path(a["snapshot"])
    require(sha256_file(snap / "SHA256SUMS") == a["sha256sums_sha256"], "verified Stage 3A snapshot changed")
    sums = snapshot_sums(snap)
    b = st["stage03b"]
    require(sha256_file(Path(b["snapshot"]) / "SHA256SUMS") == b["sha256sums_sha256"], "verified Stage 3B changed")
    d = st["derangement"]
    require(sha256_file(d["path"]) == d["sha256"], "frozen derangement changed")
    w = st["dinov3_weights"]
    require(sha256_file(w["path"]) == w["sha256"], "DINOv3 weights file changed")
    src = Path(cfg["stage01"]["source"]["reports"])
    require(sha256_file(src / "encoders.json") == st["source"]["encoders_json_sha256"], "archived encoders.json changed")
    require(sha256_file(src / "plan.json") == st["source"]["plan_json_sha256"], "archived plan.json changed")
    from dinoexplora_pilot.probe import tensor_sha256

    rp = st["random_patch"]
    require(float(rp["ln_eps"]) == hy.LN_EPS, "random patch LayerNorm eps differs from the registered 1e-5")
    require(tensor_sha256(hy.random_patch_embedding(int(rp["seed"]))) == rp["state_sha256"],
            "random patch embedding differs from its pinned digest")
    der = pd.read_csv(d["path"])
    return {"snapshot": snap, "sums": sums, "matrix": matrix, "freeze_sums": fsums,
            "inputs3a": read_json(pinned(snap, "inputs.json", sums)),
            "img_fit": read_json(pinned(snap, "heads/IMG/fit.json", sums)),
            "h0_fit": read_json(pinned(snap, "heads/H0/fit.json", sums)),
            "derangement": {s: g.set_index("family_id")["donor_family_id"].to_dict() for s, g in der.groupby("split")}}


@dataclass
class _ArmData(s3a.TrainData):
    """Training data whose ``inputs`` is a given function (Stage 3A's mean training maps of any 3C head)."""

    fn: Any = None

    def inputs(self, head_id: str) -> Callable[[Any], tuple[Any, ...]]:
        return self.fn


def arm_job(job: s3a.Job, fn: Callable[[Any], tuple[Any, ...]]) -> s3a.Job:
    """A job view whose training inputs are ``fn`` (for :func:`stage03a.mean_map_table`).

    .. code-block:: python

        t = s3a.mean_map_table(arm_job(job, fn), head, "IMG")
    """
    td = job.train
    return replace(job, train=_ArmData(**{f.name: getattr(td, f.name) for f in fields(s3a.TrainData)}, fn=fn))


# ---------------------------------------------------------------------------------------------------------------------
# GPU: features, fits, telemetry, parity
# ---------------------------------------------------------------------------------------------------------------------


def condition_features(job: s3a.Job, rp: Any, images: Any) -> dict[str, Any]:
    """Every frozen feature of ``images`` on the device: block 2 (``orig``) and 11 (``b11``) of the original
    encoder, the random patch features (``rp``) and DINO's patch embedding with the final affine LayerNorm (``pe``) or
    a non-affine one (``pe-na``).

    .. code-block:: python

        feats = condition_features(job, rp, job.inputs.conditions["clean"].images)
    """
    run = job.run
    batch = run.s6.extraction_batch
    tok = s3a.extract(job, images, [int(job.cfg["stage03c"]["block"]), 11])
    return {"orig": tok[int(job.cfg["stage03c"]["block"])], "b11": tok[11],
            "rp": hy.random_features(rp, images, batch, run.device),
            "pe": hy.patch_embedding(job.encoder, images, batch, run.device, run.precision, affine=True),
            "pe-na": hy.patch_embedding(job.encoder, images, batch, run.device, run.precision, affine=False)}


def train_donors(job: s3a.Job, td: s3a.TrainData, derangement: Mapping[str, str]
                 ) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Positions of every training frame's donor (V2 ``donor_of['train']``: the donor family's frame at the same
    nominal angle and depth) and the registered checks.

    .. code-block:: python

        donor, rows = train_donors(job, td, pins["derangement"]["train"])
    """
    donor_of = job.run.donor_of["train"]
    position = {f: i for i, f in enumerate(td.ids)}
    missing = [f for f in td.ids if donor_of.get(f) not in position]
    require(not missing, f"{len(missing)} training frames without a training donor")
    idx = np.array([position[donor_of[f]] for f in td.ids], np.int64)
    f = td.frames
    rows = donor_checks(f.family_id.tolist(), f.nominal_alpha_mrad.to_numpy(), f.depth_A.to_numpy(),
                        f.alpha_eff_mrad.to_numpy(np.float64), idx, derangement, "train")
    return idx, rows


def dev_donor_checks(job: s3a.Job, derangement: Mapping[str, str]) -> list[dict[str, Any]]:
    """The development donors (``base.donor_index``) checked under every condition: the condition keeps the clean
    frame order, and the donor checks hold.

    .. code-block:: python

        rows = dev_donor_checks(job, pins["derangement"]["validation"])
    """
    base = job.base
    ids = base.frames["clean"].logical_id.tolist()
    rows = []
    for cond in job.st["conditions"]:
        f = base.frames[cond]
        same = f.logical_id.tolist() == ids
        rows.append({"set": cond, "check": "frame order equals the clean order", "ok": same,
                     "observed": f"{len(f)} frames"})
        rows += donor_checks(f.family_id.tolist(), f.nominal_alpha_mrad.to_numpy(), f.depth_A.to_numpy(),
                             f.semiangle_effective_mrad.to_numpy(np.float64), base.donor_index, derangement, cond)
    return rows


def fit_head(job: s3a.Job, spec: FitSpec, feats: Mapping[str, Any]) -> tuple[list[Path], dict[str, Any]]:
    """One 50-epoch fit under Stage 3A's FreshFit recipe (the operations of ``stage03a.fit_head``, so IMG_h0 and the
    H0 refit reproduce Stage 3A bitwise) with the fit's own seeds and inputs, the gradient audit (audited fits) and,
    for hybrids, the first-step checks, P's norms after every update and the branch RMS at the registered cadence.

    .. code-block:: python

        paths, record = fit_head(job, spec, feats)
    """
    import torch

    from dinoexplora_pilot.probe import head_scope, probe_order, tensor_sha256

    run, td, st = job.run, job.train, job.st
    cs = job.cfg["stage03c"]
    ga, tel = st["gradient_audit"], cs["telemetry"]
    epochs = max(int(b) for b in cs["budgets"])
    folder = job.roots.guard(job.out / "heads" / spec.name)
    folder.mkdir(parents=True, exist_ok=True)
    canonical = start_of(spec)
    fit = ro.MultiFit(canonical, spec.loss_id, run.s6.optimizer, run.device)
    inputs = inputs_of(spec, td.images, feats)
    position = {f: i for i, f in enumerate(td.ids)}
    components = ro.LOSSES[spec.loss_id]
    coefficients = {"center": 1.0, **{k: float(v) for k, v in st["loss_coefficients"].items()}}
    milestones = [int(u) for u in ga["milestones"]]
    cadence = [int(u) for u in tel["milestones"]]
    audit_ids = job.cache["audit_ids"]
    batches = [torch.tensor([position[f] for f in ids], device=run.device) for ids in audit_ids]
    group_rows: list[dict[str, Any]] = []
    param_rows: list[dict[str, Any]] = []
    rms_rows: list[dict[str, Any]] = []

    def audit(update: int) -> None:
        a = [ro.audit_gradients(fit.head, spec.loss_id, inputs(ix), td.batch.take(ix), td.pos_weight, components,
                                ga["groups"]) for ix in batches]
        for label, x in (("a", a[0]), ("b", a[1]), ("mean", ro.mean_audit(a[0], a[1]))):
            g, p = ro.audit_rows(spec.name, update, label, x, coefficients)
            group_rows.extend(g)
            param_rows.extend(p)

    def telemetry(update: int) -> None:
        # Read only: no gradient, optimizer, RNG, mode or batch-order access.
        for label, ids, ix in zip(("a", "b"), audit_ids, batches, strict=True):
            num, den = hy.branch_rms(fit.head, *inputs(ix))
            ratio = hy.rms_ratio(num, den, float(tel["ratio_eps"]))
            rms_rows.extend({"update": update, "batch": label, "frame_id": f, "rms_injection": float(num[k]),
                             "rms_feature": float(den[k]), "ratio": float(ratio[k])} for k, f in enumerate(ids))

    first: dict[str, Any] = {}
    if spec.kind == "HYB":
        # The zero-initialized injection: at the start the hybrid computes IMG's function of the same probe seed.
        img0 = ro.start("IMG", spec.probe_seed).to(run.device)
        with torch.no_grad(), head_scope(run.device.type):
            a = fit.head(*inputs(batches[0]))
            b = img0(td.images[batches[0]])
        first = {f"initial_{k}_equal_img": bool(torch.equal(getattr(a, k), getattr(b, k)))
                 for k in ("center", "offset", "strength")}
        first["initial_img_digest_equal"] = hy.img_digest(canonical) == tensor_sha256(ro.start("IMG", spec.probe_seed))
        first["initial_projection_zero"] = bool(not canonical.projection.weight.any() and
                                                not canonical.projection.bias.any())
        del img0, a, b
    encoder_before = s3a.encoder_state(job)
    rows, epoch_states = [], {}
    update, started = 0, time.monotonic()
    for epoch in range(epochs):
        order = probe_order(td.ids, spec.order_seed, epoch)
        for begin in range(0, len(order), run.s6.batch):
            if spec.audited and update in milestones:
                audit(update)
            if spec.telemetry and update in cadence:
                telemetry(update)
            ids = order[begin:begin + run.s6.batch]
            index = torch.tensor([position[f] for f in ids], device=run.device)
            t0 = time.perf_counter()
            record = fit.step(inputs(index), td.batch.take(index), td.pos_weight)
            if run.device.type == "cuda":
                torch.cuda.synchronize(run.device)
            row = {"epoch": epoch, "update": update, "batch_size": len(ids), "batch_sha256": fingerprint(ids),
                   **record, "seconds": time.perf_counter() - t0, "state_sha256": tensor_sha256(fit.head)}
            if spec.kind == "H0":
                row["center_sha256"] = tensor_sha256(fit.head.center)
            if spec.kind == "HYB":
                row |= hy.projection_norms(fit.head)
                if update == 0:
                    first |= {"projection_grad_norm_update1": float(record["grad_norm_projection"]),
                              "projection_weight_l2_after_update1": row["projection_weight_l2"],
                              "img_state_after_update1": hy.img_digest(fit.head)}
            rows.append(row)
            update += 1
        torch.save({k: v.detach().cpu().clone() for k, v in fit.head.state_dict().items()},
                   job.roots.guard(s3a.state_path(job.out, spec.name, epoch + 1)))
        epoch_states[str(epoch + 1)] = tensor_sha256(fit.head)
        log(f"{spec.name}: epoch {epoch + 1}/{epochs}, mean loss "
            f"{np.mean([r['loss'] for r in rows if r['epoch'] == epoch]):.5f}")
    if spec.audited and update in milestones:
        audit(update)
    if spec.telemetry and update in cadence:
        telemetry(update)
    history = pd.DataFrame(rows)
    paths = [s3a.state_path(job.out, spec.name, e) for e in range(1, epochs + 1)]
    write_csv(folder / "history.csv", history, job.roots)
    paths.append(folder / "history.csv")
    if spec.audited:
        write_csv(folder / "audit_groups.csv", pd.DataFrame(group_rows), job.roots)
        write_csv(folder / "audit_parameters.csv", pd.DataFrame(param_rows), job.roots)
        paths += [folder / "audit_groups.csv", folder / "audit_parameters.csv"]
    if spec.telemetry:
        write_csv(folder / "branch_rms.csv", pd.DataFrame(rms_rows), job.roots)
        paths.append(folder / "branch_rms.csv")
    per_epoch = len(range(0, len(td.ids), run.s6.batch))
    budgets = {str(int(b)): int(b) * per_epoch for b in cs["budgets"]}
    states = history.state_sha256.tolist()
    changes = bool(states and states[0] != tensor_sha256(canonical)
                   and all(a != b for a, b in pairwise(states)))
    fit_record = {
        "fit": spec.name, "kind": spec.kind, "feature": spec.feature, "probe_seed": spec.probe_seed,
        "order_seed": spec.order_seed, "parameters": ro.parameter_count(canonical),
        "initial_state": tensor_sha256(canonical),
        "initial_img_state": hy.img_digest(canonical) if spec.kind == "HYB" else "",
        "initial_center": tensor_sha256(canonical.center) if spec.kind == "H0" else "",
        "updates": update, "epoch_states": epoch_states,
        "batch_order": {b: fingerprint(history.batch_sha256.iloc[:n].tolist()) for b, n in budgets.items()},
        "updates_at": budgets, "seconds": time.monotonic() - started,
        "finite": bool(np.isfinite(history.select_dtypes("number").to_numpy(np.float64)).all()),
        "state_changes_every_update": changes, "first_step": first, "first_step_ok":
            first_step_ok(first) if spec.kind == "HYB" else None,
        "encoder_before": encoder_before, "encoder_after": s3a.encoder_state(job), "valid": True, "error": ""}
    write_json(folder / "fit.json", fit_record, job.roots)
    paths.append(folder / "fit.json")
    return paths, fit_record


def replay(job: s3a.Job, spec: FitSpec, feats: Mapping[str, Any], updates: int) -> dict[str, Any]:
    """The first ``updates`` updates of a fit replayed without telemetry or audit: their per-update state digests
    must equal the fit's history (the telemetry and audit do not interfere).

    .. code-block:: python

        r = replay(job, spec, feats, 25)
    """
    import torch

    from dinoexplora_pilot.probe import probe_order, tensor_sha256

    run, td = job.run, job.train
    fit = ro.MultiFit(start_of(spec), spec.loss_id, run.s6.optimizer, run.device)
    inputs = inputs_of(spec, td.images, feats)
    position = {f: i for i, f in enumerate(td.ids)}
    states = []
    epoch = 0
    while len(states) < updates:
        order = probe_order(td.ids, spec.order_seed, epoch)
        for begin in range(0, len(order), run.s6.batch):
            if len(states) == updates:
                break
            index = torch.tensor([position[f] for f in order[begin:begin + run.s6.batch]], device=run.device)
            fit.step(inputs(index), td.batch.take(index), td.pos_weight)
            states.append(tensor_sha256(fit.head))
        epoch += 1
    history = pd.read_csv(job.out / "heads" / spec.name / "history.csv")
    equal = history.state_sha256.iloc[:updates].tolist() == states
    return {"fit": spec.name, "updates": updates, "equal": bool(equal)}


def _frame_equal(a: pd.DataFrame, b: pd.DataFrame, skip: Sequence[str]) -> tuple[bool, list[str]]:
    """Two tables equal column by column (exact; NaN equals NaN), ignoring ``skip``; returns the differing columns."""
    cols_a = [c for c in a.columns if c not in skip]
    cols_b = [c for c in b.columns if c not in skip]
    if cols_a != cols_b or len(a) != len(b):
        return False, ["columns or length"]
    # pandas equality: exact values and dtypes, NaN equal to NaN in the same place (empty CSV cells read as NaN).
    bad = [c for c in cols_a if not a[c].reset_index(drop=True).equals(b[c].reset_index(drop=True))]
    return not bad, bad


def same_candidates(a: pd.DataFrame, b: pd.DataFrame) -> bool:
    """Two decoded candidate tables are equal: frame/rank layout, anchors, scores and refined coordinates exactly, and
    the strength exactly with NaN equal to NaN in the same place.

    A head without a strength map (H0) decodes its strength as NaN everywhere (``readout.decode``), so a plain
    ``np.array_equal`` would call a table unequal to itself.

    .. code-block:: python

        same_candidates(table, pd.read_parquet(sealed_path))
    """
    return s3a.same_decoded(a, b, [c for c in s3a.DECODED_COLUMNS if c != "strength"]) and \
        np.array_equal(a.strength.to_numpy(), b.strength.to_numpy(), equal_nan=True)


def img_parity(job: s3a.Job, pins: Mapping[str, Any], record: Mapping[str, Any]) -> list[dict[str, Any]]:
    """IMG_h0 against the sealed Stage 3A IMG fit: start, 50 epoch states, batch orders, every per-update history
    column but the timing, and the gradient-audit tables (all but the head label).

    .. code-block:: python

        rows = img_parity(job, pins, fits["IMG_h0"])
    """
    snap, sums, a = pins["snapshot"], pins["sums"], pins["img_fit"]
    folder = job.out / "heads" / "IMG_h0"
    rows = [{"check": "IMG_h0 start equals Stage 3A IMG", "ok": record["initial_state"] == a["initial_state"],
             "observed": record["initial_state"][:16]},
            {"check": "IMG_h0 50 epoch states equal Stage 3A IMG", "ok": record["epoch_states"] == a["epoch_states"],
             "observed": f"{sum(record['epoch_states'].get(k) == v for k, v in a['epoch_states'].items())}/"
                         f"{len(a['epoch_states'])} equal"},
            {"check": "IMG_h0 batch orders equal Stage 3A IMG", "ok": record["batch_order"] == a["batch_order"],
             "observed": str(record["batch_order"])}]
    for name, skip in (("history.csv", ("seconds",)), ("audit_groups.csv", ("head",)),
                       ("audit_parameters.csv", ("head",))):
        ok, bad = _frame_equal(pd.read_csv(folder / name), pd.read_csv(pinned(snap, f"heads/IMG/{name}", sums)), skip)
        rows.append({"check": f"IMG_h0 {name} equals Stage 3A IMG (all columns but {', '.join(skip)})", "ok": ok,
                     "observed": "equal" if ok else f"differs: {bad[:5]}"})
    return rows


def h0_parity(job: s3a.Job, pins: Mapping[str, Any], record: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The H0 block-2 refit (M-b2) against the sealed Stage 3A H0 fit: start, e050 state and every history column but
    the timing.

    .. code-block:: python

        rows = h0_parity(job, pins, fits["M-b2"])
    """
    snap, sums, a = pins["snapshot"], pins["sums"], pins["h0_fit"]
    ok, bad = _frame_equal(pd.read_csv(job.out / "heads" / B2 / "history.csv"),
                           pd.read_csv(pinned(snap, "heads/H0/history.csv", sums)), ("seconds",))
    return [{"check": "M-b2 start equals Stage 3A H0", "ok": record["initial_state"] == a["initial_state"],
             "observed": record["initial_state"][:16]},
            {"check": "M-b2 e050 state equals Stage 3A H0", "ok": record["epoch_states"]["50"] == a["epoch_states"]["50"],
             "observed": record["epoch_states"]["50"][:16]},
            {"check": "M-b2 history.csv equals Stage 3A H0 (all columns but seconds)", "ok": ok,
             "observed": "equal" if ok else f"differs: {bad[:5]}"}]


def load_head(job: s3a.Job, spec: FitSpec, epoch: int) -> Any:
    """A fitted head rebuilt from its start and its saved state; its digest must equal the fit record.

    .. code-block:: python

        head = load_head(job, spec, 50)
    """
    import torch

    from dinoexplora_pilot.probe import tensor_sha256

    head = start_of(spec)
    head.load_state_dict(torch.load(s3a.state_path(job.out, spec.name, epoch), map_location="cpu", weights_only=True))
    require(tensor_sha256(head) == job.cache["fits"][spec.name]["epoch_states"][str(int(epoch))],
            f"{spec.name} epoch {epoch}: saved state differs from its fit record")
    return head.to(job.run.device).eval().requires_grad_(False)


class _ZeroInjection:
    """A trained hybrid evaluated with its injection set to zero after projection and upsampling (inference only)."""

    def __init__(self, head: Any) -> None:
        self.head = head

    def eval(self) -> "_ZeroInjection":
        self.head.eval()
        return self

    def __call__(self, images: Any, tokens: Any) -> ro.Outputs:
        return self.head(images, tokens, zero_injection=True)


def _decode(job: s3a.Job, center: np.ndarray, offset: np.ndarray | None, strength: np.ndarray | None,
            alphas: np.ndarray) -> pd.DataFrame:
    """Registered decoding of every frame (worker pool) as one decoded table."""
    s_train = job.train.s_train
    decoded = job.map(s3a._decode_worker, [(center[i], float(alphas[i]), None if offset is None else offset[i],
                                            None if strength is None else strength[i], s_train)
                                           for i in range(len(center))])
    return s3a.decoded_table(decoded)


def _map_row(name: str, budget: int, cond: str, variant: str, table: pd.DataFrame, center: np.ndarray,
             offset: np.ndarray | None, strength: np.ndarray | None, threshold: float, alphas: np.ndarray
             ) -> dict[str, Any]:
    return {"fit": name, "budget": budget, "condition": cond, "variant": variant, "candidates": len(table),
            "primary": int((table.score >= threshold).sum()),
            "nonfinite_center": int((~np.isfinite(center)).sum()),
            "nonfinite_offset": int((~np.isfinite(offset)).sum()) if offset is not None else 0,
            "nonfinite_strength": int((~np.isfinite(strength)).sum()) if strength is not None else 0,
            "anchors_outside_mask": s3b.anchors_inside(table, alphas),
            "center_sha256": s3a._map_digest(center), "offset_sha256": s3a._map_digest(offset),
            "strength_sha256": s3a._map_digest(strength)}


def predict_pass(job: s3a.Job, pins: Mapping[str, Any], rp: Any, train_feats: Mapping[str, Any]
                 ) -> tuple[list[Path], dict[str, Any]]:
    """Every fit (e020, e050) and probe (e050) on the six conditions, the HYB-orig e050 ablations, the parity of
    IMG_h0 and M-b2 against the Stage 3A candidates, the mean training maps, the half-patch shift maps and the
    inference cost.

    .. code-block:: python

        paths, record = predict_pass(job, pins, rp, train_feats)
    """
    import torch

    from dinoexplora_pilot.v3.stage02b import candidate_table, shift_fill

    run, base, st = job.run, job.base, job.st
    cs = job.cfg["stage03c"]
    dev = run.device
    budgets = [int(b) for b in cs["budgets"]]
    specs = {s.name: s for s in fit_specs(job.cfg)}
    snap, sums = pins["snapshot"], pins["sums"]
    heads = {(n, b): load_head(job, specs[n], b) for n in FITS for b in budgets}
    heads |= {(n, 50): load_head(job, specs[n], 50) for n in (B2, *PROBES)}
    rel = cs["reliance"]
    paths: list[Path] = []
    rows, parity = [], []
    clean_maps: dict[str, np.ndarray] = {}
    before = s3a.encoder_state(job)
    donor = torch.as_tensor(base.donor_index, device=dev)
    for cond in st["conditions"]:
        f = base.frames[cond]
        n = len(f)
        alphas = f.semiangle_effective_mrad.to_numpy(np.float64)
        images = job.inputs.conditions[cond].images
        feats = condition_features(job, rp, images)
        feats["wf"] = feats["orig"][donor]
        for (name, b), head in heads.items():
            spec = specs[name]
            kind = "H0" if spec.kind == "H0" else "IMG"
            center, offset, strength = s3a.predict_maps(job, head, kind, inputs_of(spec, images, feats), n)
            if cond == "clean" and b == 50 and name in SHIFT_SOURCES:
                clean_maps[name] = center.copy()
            table = _decode(job, center, offset, strength, alphas)
            rows.append(_map_row(name, b, cond, "own", table, center, offset, strength, job.ms.threshold, alphas))
            if name in ("IMG_h0", B2):
                # Reuse identity: the refit reproduces the sealed Stage 3A candidates bitwise (not written again).
                src = "IMG" if name == "IMG_h0" else "H0"
                sealed = pd.read_parquet(pinned(snap, f"candidates/{src}/{s3a.epoch_label(b)}/{cond}.parquet", sums))
                parity.append({"check": f"{name} {s3a.epoch_label(b)} candidates equal Stage 3A {src} ({cond})",
                               "ok": same_candidates(table, sealed), "observed": len(table)})
            else:
                path = job.roots.guard(s3a.cand_path(job.out, name, b, cond))
                path.parent.mkdir(parents=True, exist_ok=True)
                write_parquet(path, table, job.roots)
                paths.append(path)
            if arm_of(name) == "HYB-orig" and b == int(rel["budget"]) and cond in rel["conditions"]:
                for variant, h, fn in (("donor_tokens", head, inputs_of(replace(spec, feature="wf"), images, feats)),
                                       ("zero_injection", _ZeroInjection(head), inputs_of(spec, images, feats))):
                    c, o, s = s3a.predict_maps(job, h, "IMG", fn, n)
                    t = _decode(job, c, o, s, alphas)
                    rows.append(_map_row(name, b, cond, variant, t, c, o, s, job.ms.threshold, alphas))
                    path = job.roots.guard(job.out / "candidates" / name / s3a.epoch_label(b) /
                                           f"{cond}__{variant}.parquet")
                    write_parquet(path, t, job.roots)
                    paths.append(path)
                    del c, o, s
            del center, offset, strength
        del feats
        torch.cuda.empty_cache()
        log(f"predictions: {cond} done")

    # Mean training maps of every new fit and probe (content controls).
    for (name, b), head in heads.items():
        if name in ("IMG_h0", B2):
            continue
        spec = specs[name]
        kind = "H0" if spec.kind == "H0" else "IMG"
        path = job.roots.guard(job.out / "candidates" / name / s3a.epoch_label(b) / "mean_map.parquet")
        write_parquet(path, s3a.mean_map_table(arm_job(job, inputs_of(spec, job.train.images, train_feats)), head,
                                               kind), job.roots)
        paths.append(path)
    log("mean training maps done")

    # Half-patch shift on the clean frames: features recomputed on the shifted input, maps moved back, both maps
    # decoded on the same common support.
    mech = cs["mechanism"]
    dr, dc = (int(v) for v in mech["shift"])
    border = int(mech["border_px"])
    f = base.frames["clean"]
    n = len(f)
    alphas = f.semiangle_effective_mrad.to_numpy(np.float64)
    fill = shift_fill()
    x = rep.shift_tensor(rep.shift_tensor(job.inputs.conditions["clean"].images, dr, 0, fill), dc, 1, fill)
    feats = condition_features(job, rp, x)
    folder = job.roots.guard(job.out / "candidates" / "shift")
    for name in SHIFT_SOURCES:
        spec = specs[name]
        kind = "H0" if spec.kind == "H0" else "IMG"
        maps, _, _ = s3a.predict_maps(job, heads[(name, 50)], kind, inputs_of(spec, x, feats), n)
        back = np.stack([ro.unshift_2d(m, dr, dc) for m in maps])
        found = job.map(_shift_worker, [(clean_maps[name][i], back[i], float(alphas[i]), (dr, dc), border)
                                        for i in range(n)])
        (folder / name).mkdir(parents=True, exist_ok=True)
        for label, k in (("base", 0), ("shifted", 1)):
            path = job.roots.guard(folder / name / f"{label}.parquet")
            write_parquet(path, candidate_table([fd[k] for fd in found]), job.roots)
            paths.append(path)
        rows.append({"fit": name, "budget": 50, "condition": "clean", "variant": "shifted_8_8",
                     "nonfinite_center": int((~np.isfinite(maps)).sum()), "center_sha256": s3a._map_digest(maps)})
        del maps, back
    del feats, x
    torch.cuda.empty_cache()
    log("half-patch shift maps done")
    cost = inference_cost(job, rp, heads)
    record = {"maps": rows, "parity": parity, "encoder_before": before, "encoder_after": s3a.encoder_state(job),
              "cost": cost}
    return paths, record


def inference_cost(job: s3a.Job, rp: Any, heads: Mapping[tuple[str, int], Any]) -> dict[str, Any]:
    """Seconds per frame on the device (525 clean frames, batch 64, one warm-up pass, synchronized): IMG head, HYB
    head with tokens given, block-2 extraction as implemented (all 12 blocks run) and random patch features; with
    the analytic GMAC.

    .. code-block:: python

        cost = inference_cost(job, rp, heads)
    """
    import torch

    from dinoexplora_pilot.probe import head_scope

    dev = job.run.device
    images = job.inputs.conditions["clean"].images
    n = len(images)
    batch = job.run.s6.batch
    x = images.to(dev)
    z = s3a.extract(job, images, [int(job.cfg["stage03c"]["block"])])[int(job.cfg["stage03c"]["block"])]

    def per_frame(fn: Callable[[], Any]) -> float:
        fn()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        fn()
        if dev.type == "cuda":
            torch.cuda.synchronize(dev)
        return (time.perf_counter() - t0) / n

    def forward(head: Any, with_tokens: bool) -> Callable[[], None]:
        def run() -> None:
            with torch.no_grad(), head_scope(dev.type):
                for a in range(0, n, batch):
                    if with_tokens:
                        head(x[a:a + batch], z[a:a + batch])
                    else:
                        head(x[a:a + batch])
        return run

    out = {"seconds_per_frame": {
        "IMG_head": per_frame(forward(heads[("IMG_h0", 50)], False)),
        "HYB_head_tokens_given": per_frame(forward(heads[("HYB-orig_h0", 50)], True)),
        "block2_extraction_as_implemented_12_blocks": per_frame(
            lambda: s3a.extract(job, images, [int(job.cfg["stage03c"]["block"])])),
        "random_patch_features": per_frame(lambda: hy.random_features(rp, images, job.run.s6.extraction_batch, dev))},
        "analytic_GMAC_per_frame": {"IMG": hy.img_gmac(), "token_branch": hy.branch_gmac(),
                                    "DINO_to_block2": hy.vit_gmac(3), "DINO_all_12": hy.vit_gmac(12),
                                    "HYB_truncated": hy.img_gmac() + hy.branch_gmac() + hy.vit_gmac(3),
                                    "HYB_as_implemented": hy.img_gmac() + hy.branch_gmac() + hy.vit_gmac(12)},
        "frames": n, "batch": batch, "device": torch.cuda.get_device_name() if dev.type == "cuda" else "cpu"}
    s = out["seconds_per_frame"]
    s["HYB_total_as_implemented"] = s["HYB_head_tokens_given"] + s["block2_extraction_as_implemented_12_blocks"]
    return out


def seed_similarity(job: s3a.Job, td: s3a.TrainData) -> tuple[list[Path], dict[str, Any]]:
    """The archived SSL encoders compared seed against seed (and against the original): per-tensor distances, pooled
    and per-layer relative L2 with explicit denominators, buffers by equality, and token cosine / normalized
    differences of blocks 2 and 11 on fixed frames. No SSL training. Tensors are compared as the encoders compute with
    them (``hybrid.effective_state``: LoRA folded into the fused qkv weights).

    .. code-block:: python

        paths, record = seed_similarity(job, td)
    """
    import torch

    from dinoexplora_pilot.lora import LoRAQKV
    from dinoexplora_pilot.probe import tensor_sha256
    from dinoexplora_pilot.v2 import features

    ss = job.cfg["stage03c"]["seed_similarity"]
    run = job.run
    position = {f: i for i, f in enumerate(td.ids)}
    audit = [position[f] for ids in job.cache["audit_ids"] for f in ids]
    dev_images = job.inputs.conditions["clean"].images
    every = int(ss["dev_every"])
    x = torch.cat([td.images[torch.tensor(audit, device=td.images.device)].cpu(), dev_images[::every].cpu()])
    subsets = {"train_audit": slice(0, len(audit)), "dev_clean": slice(len(audit), len(x))}
    blocks = [int(b) for b in ss["blocks"]]
    states, tokens, digests, scalings = {}, {}, {}, {}
    for model in ss["encoders"]:
        enc = s3a.load_encoder(replace(job, model=model))
        digests[model] = tensor_sha256(enc)
        # The ExPLoRA encoders hold their Q/V adaptation of blocks 0-10 in LoRA factors the original lacks.
        found = {m.scaling for m in enc.modules() if isinstance(m, LoRAQKV)}
        require(len(found) <= 1, f"{model}: LoRA modules with different scalings {found}")
        scalings[model] = found.pop() if found else None
        states[model] = hy.effective_state({k: v.detach().cpu().clone() for k, v in enc.state_dict().items()},
                                           scalings[model] or 0.0)
        tok, _ = features.extract_layers(enc, x, blocks, run.s6.extraction_batch, run.device, run.precision)
        tokens[model] = {b: t.cpu() for b, t in tok.items()}
        del enc, tok
        torch.cuda.empty_cache()
    pairs = [tuple(p) for p in ss["pairs"]] + [(m, "original") for m in ss["encoders"] if m != "original"]
    tensor_rows, layer_rows, token_rows, summary = [], [], [], {}
    for a, b in pairs:
        label = f"{a} vs {b}"
        rows = hy.tensor_distances(states[a], states[b], states["original"])
        tensor_rows += [{"pair": label, **r} for r in rows]
        summary[label] = {"all": hy.distance_summary(rows, adapted_only=False),
                          "adapted": hy.distance_summary(rows, adapted_only=True),
                          "non_float_tensors": sum(not r["floating"] for r in rows),
                          "non_float_equal": sum(r["a_equals_b"] for r in rows if not r["floating"]),
                          "adapted_tensors": sum(bool(r.get("adapted")) for r in rows)}
        for layer in sorted({r["layer"] for r in rows}):
            mine = [r for r in rows if r["layer"] == layer]
            layer_rows.append({"pair": label, "layer": layer, **hy.distance_summary(mine, adapted_only=False)})
        for blk in blocks:
            for name, sl in subsets.items():
                token_rows.append({"pair": label, "block": blk, "frames": name,
                                   **hy.token_similarity(tokens[a][blk][sl], tokens[b][blk][sl])})
    folder = job.roots.guard(job.out / "seed_similarity")
    folder.mkdir(parents=True, exist_ok=True)
    write_csv(folder / "tensors.csv", pd.DataFrame(tensor_rows), job.roots)
    write_csv(folder / "layers.csv", pd.DataFrame(layer_rows), job.roots)
    write_csv(folder / "tokens.csv", pd.DataFrame(token_rows), job.roots)
    record = {"digests": digests, "pairs": [f"{a} vs {b}" for a, b in pairs], "summary": summary,
              "frames": {k: v.stop - v.start for k, v in subsets.items()}, "blocks": blocks,
              "effective_weights": ("every fused attn.qkv.weight compared in float64 as the encoder computes with it: "
                                    "W + s [B_q A_q; 0; B_v A_v] for the ExPLoRA encoders (s from their LoRA modules), "
                                    "W for the original; the LoRA factors are not compared on their own (absent from "
                                    "the original; A drawn per SSL seed)"),
              "lora_scaling": scalings,
              "denominators": {"relative_to_original": "||A - B|| / ||O|| (root-sum-square over tensors)",
                               "relative_to_adaptation": "||A - B|| / ((||A - O|| + ||B - O||) / 2)",
                               "zero": "NaN"}}
    write_json(folder / "summary.json", record, job.roots)
    return [folder / n for n in ("tensors.csv", "layers.csv", "tokens.csv", "summary.json")], record


# ---------------------------------------------------------------------------------------------------------------------
# CPU scoring
# ---------------------------------------------------------------------------------------------------------------------


def _full_task(job: s3a.Job, model: str, root: Path, name: str, budget: int, cond: str, refined: bool,
               strength: Mapping[str, Path]) -> dict[str, Any]:
    f = job.base.frames[cond]
    return {**s3b._full_common(job), "model": model, "key": s3a.full_key(name, budget, cond),
            "frames": f.assign(dq_row=f.q_step_inv_A, dq_col=f.q_step_inv_A),
            "references": job.base.snapshot / "evidence" / "references" / f"{cond}.parquet",
            "candidates": s3a.cand_path(root, name, budget, cond), "refined": refined, "grid": cond == "clean",
            "strength": dict(strength)}


def full_tasks(job: s3a.Job) -> list[dict[str, Any]]:
    """Every full partition not yet sealed: the 7 new fits (refined, own strength) at e020 and e050 and the 4 probes
    (anchors) at e050, on the six conditions.

    .. code-block:: python

        tasks = full_tasks(job)
    """
    units = [(n, b, True) for n in NEW_FITS for b in job.cfg["stage03c"]["budgets"]] + [(p, 50, False) for p in PROBES]
    tasks = []
    for name, b, refined in units:
        for cond in job.st["conditions"]:
            if step_done(job.out, s3a.full_key(name, int(b), cond), job.identity):
                continue
            strength = {name: s3a.cand_path(job.out, name, int(b), cond)} if refined else {}
            tasks.append(_full_task(job, "3C", job.out, name, int(b), cond, refined, strength))
    return tasks


def shift_keep(job: s3a.Job) -> np.ndarray:
    """Clean references whose nearest pixel lies on their frame's shift-test support.

    .. code-block:: python

        keep = shift_keep(job)
    """
    mech = job.cfg["stage03c"]["mechanism"]
    f = job.base.frames["clean"]
    refs = job.base.references["clean"]
    rc = refs[["row", "col"]].to_numpy(np.float64)
    keep = np.zeros(len(refs), bool)
    alphas = f.semiangle_effective_mrad.to_numpy(np.float64)
    supports: dict[float, np.ndarray] = {}
    for i, sl in enumerate(split_frames(refs.frame_index.to_numpy(), len(f))):
        a = float(alphas[i])
        if a not in supports:
            supports[a] = shift_support(a, mech["shift"], int(mech["border_px"]))
        keep[sl] = rep.in_support(rc[sl], supports[a])
    return keep


def light_tasks(job: s3a.Job) -> list[dict[str, Any]]:
    """The content controls of the new fits (refined) and probes (anchors) on clean frames, the HYB-orig e050
    ablations on their five conditions (one scoring path for all three variants) and the shift-test tables.

    .. code-block:: python

        tasks = light_tasks(job)
    """
    base, cs = job.base, job.cfg["stage03c"]
    common = {"settings": job.s, "multiplicity": base.multiplicity, "n_families": len(base.families),
              "angles": [int(a) for a in job.st["angles"]], "donor_index": base.donor_index, "model": "3C",
              "tags": None}
    clean = base.frames["clean"]
    ref = base.snapshot / "evidence" / "references"
    tasks = []
    units = [(n, int(b), "refined") for n in NEW_FITS for b in cs["budgets"]] + [(p, 50, "anchor") for p in PROBES]
    for name, b, mode in units:
        e = s3a.epoch_label(b)
        for kind, source in (("wrong", s3a.cand_path(job.out, name, b, "clean")),
                             ("mean", job.out / "candidates" / name / e / "mean_map.parquet")):
            tasks.append({**common, "kind": kind, "label": f"{kind}__{name}__{e}__{mode}__clean", "source": source,
                          "refined": mode == "refined", "frames": frame_arrays(clean),
                          "references": ref / "clean.parquet"})
    rel = cs["reliance"]
    e = s3a.epoch_label(int(rel["budget"]))
    for seed in SEEDS:
        name = fit_name("HYB-orig", seed)
        for variant in VARIANTS:
            for cond in rel["conditions"]:
                suffix = "" if variant == "own" else f"__{variant}"
                source = job.out / "candidates" / name / e / f"{cond}{suffix}.parquet"
                tasks.append({**common, "kind": "own", "label": f"reliance__{name}__{e}__{variant}__{cond}",
                              "source": source, "refined": True, "frames": frame_arrays(base.frames[cond]),
                              "references": ref / f"{cond}.parquet"})
    keep = shift_keep(job)
    for name in SHIFT_SOURCES:
        for label in ("base", "shifted"):
            tasks.append({**common, "kind": "table", "label": f"shift__{name}__e050__{label}__clean",
                          "source": job.out / "candidates" / "shift" / name / f"{label}.parquet", "refined": False,
                          "frames": frame_arrays(clean), "references": ref / "clean.parquet", "keep": keep})
    return tasks


def scoring_pass(job: s3a.Job, pins: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The full partitions (one receipt each, resumable), the reuse rescoring of Stage 3A's IMG/e050 clean partition
    (one receipt) and the light tasks (one receipt). Returns the reuse comparison rows.

    .. code-block:: python

        reuse_rows = scoring_pass(job, pins)
    """
    snap, sums = pins["snapshot"], pins["sums"]
    tasks = full_tasks(job)
    reuse = []
    if not step_done(job.out, "reuse_rescoring", job.identity):
        pinned(snap, "candidates/IMG/e050/clean.parquet", sums)
        reuse = [_full_task(job, "reuse", snap, "IMG", 50, "clean", True,
                            {"IMG": s3a.cand_path(snap, "IMG", 50, "clean")})]
    log(f"scoring: {len(tasks)} full partitions and {len(reuse)} reuse rescoring to run")
    started = time.monotonic()
    rows: list[dict[str, Any]] = []
    run = [*reuse, *tasks]
    results = job.pool.imap_unordered(s3b._full_worker, run) if job.pool else map(s3b._full_worker, run)
    for k, r in enumerate(results, 1):
        if r["model"] == "reuse":
            rows += s3b.compare_reuse(r, snap, sums)
        else:
            s3a.save_full(job, r)
        log(f"scoring: {r['model']} {r['key']} done ({k}/{len(run)}, {(time.monotonic() - started) / 60:.1f} min)")
    if reuse:
        write_csv(job.out / "reuse_rescoring.csv", pd.DataFrame(rows), job.roots)
        seal_step(job.out, "reuse_rescoring", job.identity, [job.out / "reuse_rescoring.csv"], job.roots)
    if not step_done(job.out, "light", job.identity):
        tasks = light_tasks(job)
        log(f"scoring: {len(tasks)} light tasks")
        folder = job.roots.guard(job.out / "scoring")
        folder.mkdir(parents=True, exist_ok=True)
        paths = []
        results = job.pool.imap_unordered(s3b._light_worker, tasks) if job.pool else map(s3b._light_worker, tasks)
        for r in results:
            path = job.roots.guard(folder / f"{r['label']}.npz")
            np.savez(path, **{f"{a}|{k}": v for a, d in r["draws"].items() for k, v in d.items()})
            paths.append(path)
        seal_step(job.out, "light", job.identity, sorted(paths), job.roots)
    return pd.read_csv(job.out / "reuse_rescoring.csv").to_dict(orient="records")


# ---------------------------------------------------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------------------------------------------------


def load_evidence(job: s3a.Job, pins: Mapping[str, Any]) -> s3a.Evidence:
    """Every draw as one Stage 3A :class:`Evidence` keyed by fit or probe name: the new partitions of this job,
    IMG_h0 (``IMG``) and M-b2 (``H0``) from the Stage 3A snapshot (pinned), the light tasks of this job and the
    Stage 3A controls of IMG_h0 and M-b2 under 3C labels.

    .. code-block:: python

        ev = load_evidence(job, pins)
        ev.decoded("HYB-orig_h0", 50, COMPOSITE, "ap_px2")
    """
    snap, sums = Path(pins["snapshot"]), pins["sums"]
    budgets = [int(b) for b in job.cfg["stage03c"]["budgets"]]
    units = [(n, b, job.out / "partitions" / n, None, n) for n in NEW_FITS for b in budgets]
    units += [("IMG_h0", b, snap / "partitions" / "IMG", snap, "IMG") for b in budgets]
    units += [(p, 50, job.out / "partitions" / p, None, p) for p in PROBES]
    units += [(B2, 50, snap / "partitions" / "H0", snap, "H0")]
    full, flight, strength, extras, median = {}, {}, {}, {}, {}
    for name, b, root, snapped, src in units:
        for cond in job.st["conditions"]:
            folder = root / s3a.epoch_label(b) / cond
            fam = pd.read_csv(s3b._partition(folder, snapped, sums, "families.csv"))
            with np.load(s3b._partition(folder, snapped, sums, "draws.npz")) as z:
                full[(name, b, cond)] = {k: np.r_[z[k], fam[k].to_numpy(np.float64)] for k in z.files}
            flight[(name, b, cond)] = s3a._npz(s3b._partition(folder, snapped, sums, "light.npz"))
            extras[(name, b, cond)] = read_json(s3b._partition(folder, snapped, sums, "extras.json"))
            for s in extras[(name, b, cond)]["strength"]:
                with np.load(s3b._partition(folder, snapped, sums, f"strength_{s}.npz")) as z:
                    strength[(name if s == src else s, b, cond)] = {k: z[k] for k in z.files}
            loc = pd.read_csv(s3b._partition(folder, snapped, sums, "localization.csv"))
            row = loc[(loc.kind == "matched_error") & (loc.protocol == "op_px2") & (loc.unit == "px")]
            median[(name, b, cond)] = float(row["median"].iloc[0])
    light = {p.stem: s3a._npz(p) for p in sorted((job.out / "scoring").glob("*.npz"))}
    for b in budgets:
        e = s3a.epoch_label(b)
        for kind in ("wrong", "mean"):
            light[f"{kind}__IMG_h0__{e}__refined__clean"] = s3a._npz(pinned(
                snap, f"scoring/{kind}__IMG__{e}__refined__clean.npz", sums))
    for kind in ("wrong", "mean"):
        light[f"{kind}__{B2}__e050__anchor__clean"] = s3a._npz(pinned(snap, f"scoring/{kind}__H0__e050__anchor__clean"
                                                                           ".npz", sums))
    for cond in job.st["conditions"]:
        light[f"own__IMG_h0__e050__anchor__{cond}"] = s3a._npz(pinned(snap, f"scoring/own__IMG__e050__anchor__{cond}"
                                                                           ".npz", sums))
    return s3a.Evidence(job.cfg["stage01"]["physical_weights"], job.base.weights.shape[0] - 1, full, flight, light,
                        strength, extras, median)


def _conds(job: s3a.Job) -> list[str]:
    return [*job.st["conditions"], COMPOSITE]


def score_table(job: s3a.Job, ev: s3a.Evidence) -> pd.DataFrame:
    """``scores.csv``: every fit and the arm means (head seeds averaged inside every draw), both budgets, six
    conditions and the composite, decoded metrics (all angles) and light key metrics (per angle).

    .. code-block:: python

        scores = score_table(job, ev)
    """
    n = ev.n_draws
    rows = []
    for b in job.cfg["stage03c"]["budgets"]:
        b = int(b)
        for cond in _conds(job):
            for angle, metric in s3b._grid(job):
                for name in FITS:
                    rows.append(s3a._row(s3b._value(ev, name, b, cond, angle, metric), n, fit=name, arm=arm_of(name),
                                         seed=seed_of(name), budget=b, condition=cond, angle=angle, metric=metric))
                for arm in ARMS:
                    d = np.mean([s3b._value(ev, fit_name(arm, s), b, cond, angle, metric) for s in SEEDS], axis=0)
                    rows.append(s3a._row(d, n, fit=f"{arm}_mean", arm=arm, seed="mean", budget=b, condition=cond,
                                         angle=angle, metric=metric))
    return pd.DataFrame(rows).drop(columns=["families_positive", "interval_vs_zero"])


def contrast_table(job: s3a.Job, ev: s3a.Evidence) -> pd.DataFrame:
    """``contrasts.csv``: Delta_IMG, Delta_rp, Delta_wf and the two controls against IMG, head-seed paired inside
    every family draw (each seed's paired point kept), both budgets, all conditions and the composite.

    .. code-block:: python

        contrasts = contrast_table(job, ev)
    """
    rules = job.cfg["stage03c"]["decision"]
    n = ev.n_draws
    rows = []
    for b in job.cfg["stage03c"]["budgets"]:
        b = int(b)
        for label, left, right in CONTRASTS:
            for cond in _conds(job):
                for angle, metric in s3b._grid(job):
                    d, seeds = s3b.seed_pair([s3b._value(ev, fit_name(left, s), b, cond, angle, metric) for s in SEEDS],
                                             [s3b._value(ev, fit_name(right, s), b, cond, angle, metric) for s in SEEDS])
                    delta = float(rules["planning_delta"]) if metric == rules["primary"] else None
                    rows.append(s3b.contrast_row(d, seeds, n, delta, contrast=label, left=left, right=right, budget=b,
                                                 condition=cond, angle=angle, metric=metric))
    return pd.DataFrame(rows)


def _margin(ev: s3a.Evidence, name: str, b: int, mode: str, angle: str, metric: str
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Own, wrong-frame and mean-map draws on clean frames (refined fits: decoded coordinates; probes: anchors)."""
    e = s3a.epoch_label(b)
    own = ev.decoded_light(name, b, "clean", angle, metric)
    return (own, ev.light[f"wrong__{name}__{e}__{mode}__clean"][angle][metric],
            ev.light[f"mean__{name}__{e}__{mode}__clean"][angle][metric])


def margin_table(job: s3a.Job, ev: s3a.Evidence) -> pd.DataFrame:
    """``content_margins.csv``: own minus wrong frame, minus mean map and minus their maximum (clean), every fit and
    budget (refined) and every 3C-M probe (anchors), by angle and margin metric.

    .. code-block:: python

        margins = margin_table(job, ev)
    """
    n = ev.n_draws
    units = [(f, int(b), "refined") for f in FITS for b in job.cfg["stage03c"]["budgets"]]
    units += [(p, 50, "anchor") for p in M_SOURCES]
    rows = []
    for name, b, mode in units:
        for angle in ["all", *[str(a) for a in job.st["angles"]]]:
            for metric in s3a.MARGIN_KEYS:
                own, wrong, mean = _margin(ev, name, b, mode, angle, metric)
                values = {"own": float(own[0]), "wrong_frame": float(wrong[0]), "mean_map": float(mean[0])}
                for control, other in (("wrong_frame", wrong), ("mean_map", mean), ("max", np.fmax(wrong, mean))):
                    rows.append(s3a._row(own - other, n, fit=name, budget=b, mode=mode, angle=angle, metric=metric,
                                         control=control, **values))
    return pd.DataFrame(rows)


def mechanism_table(job: s3a.Job, ev: s3a.Evidence) -> pd.DataFrame:
    """``mechanism.csv``: the clean 4 mrad content margin (own - max(wrong, mean), IR-AP at 2 px, refined) and clean
    4 mrad IR-AP of every fit, the head-seed-paired arm contrasts against IMG, and the registered recovery flag
    (both HYB-orig - IMG lower bounds above 0).

    .. code-block:: python

        mech = mechanism_table(job, ev)
    """
    n = ev.n_draws
    rows = []

    def m4(name: str, b: int) -> np.ndarray:
        own, wrong, mean = _margin(ev, name, b, "refined", "4", "irap_px2")
        return own - np.fmax(wrong, mean)

    def i4(name: str, b: int) -> np.ndarray:
        return ev.decoded_light(name, b, "clean", "4", "irap_px2")

    for b in job.cfg["stage03c"]["budgets"]:
        b = int(b)
        for name in FITS:
            rows.append(s3a._row(m4(name, b), n, unit=name, contrast="", budget=b,
                                 quantity="content_margin_irap_4mrad_clean"))
            rows.append(s3a._row(i4(name, b), n, unit=name, contrast="", budget=b, quantity="irap_4mrad_clean"))
        for label, left, right in CONTRASTS:
            for q, fn in (("content_margin_irap_4mrad_clean", m4), ("irap_4mrad_clean", i4)):
                d, seeds = s3b.seed_pair([fn(fit_name(left, s), b) for s in SEEDS],
                                         [fn(fit_name(right, s), b) for s in SEEDS])
                rows.append(s3b.contrast_row(d, seeds, n, unit=left, contrast=label, budget=b, quantity=q))
    t = pd.DataFrame(rows)
    for b in job.cfg["stage03c"]["budgets"]:
        sel = (t.contrast == "delta_IMG") & (t.budget == int(b))
        margin = t[sel & (t.quantity == "content_margin_irap_4mrad_clean")].iloc[0]
        irap = t[sel & (t.quantity == "irap_4mrad_clean")].iloc[0]
        rows.append({"unit": "HYB-orig", "contrast": "delta_IMG", "budget": int(b), "quantity": "recovery_beyond_img",
                     "estimate": float(hy.recovery_beyond_img(margin, irap)), "low_95": float("nan"),
                     "high_95": float("nan"), "note": "margin and IR-AP differences (HYB-orig - IMG) both low_95 > 0"})
    return pd.DataFrame(rows)


def strength_table(job: s3a.Job, ev: s3a.Evidence) -> pd.DataFrame:
    """``strength.csv`` (secondary): every fit's strength endpoint (draws) and the head-seed-paired arm contrasts.

    .. code-block:: python

        strength = strength_table(job, ev)
    """
    n = ev.n_draws
    rows = []
    for b in job.cfg["stage03c"]["budgets"]:
        b = int(b)
        for cond in _conds(job):
            for metric in s3a.STRENGTH_KEYS:
                for name in FITS:
                    rows.append(s3a._row(ev.strength_of(name, b, cond, metric), n, unit=name, contrast="", budget=b,
                                         condition=cond, metric=metric))
                for label, left, right in CONTRASTS:
                    d, seeds = s3b.seed_pair([ev.strength_of(fit_name(left, s), b, cond, metric) for s in SEEDS],
                                             [ev.strength_of(fit_name(right, s), b, cond, metric) for s in SEEDS])
                    rows.append(s3b.contrast_row(d, seeds, n, unit=left, contrast=label, budget=b, condition=cond,
                                                 metric=metric))
    return pd.DataFrame(rows)


def strata_tables(job: s3a.Job, pins: Mapping[str, Any]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``recall_by_stratum.csv`` and ``strata_contrasts.csv``: operating-point reference recall (decoded, 2 px) by
    Stage 2A visibility tag and nearest-reference separation (overlap), all angles and 4 mrad, clean and the physical
    composite, from the saved matches of every fit (both budgets) and probe (e050); the registered contrasts per
    stratum (arms head-seed paired; probes single seed).

    .. code-block:: python

        strata, contrasts = strata_tables(job, pins)
    """
    base = job.base
    m = base.multiplicity
    n = base.weights.shape[0] - 1
    weights = job.cfg["stage01"]["physical_weights"]
    edges = job.cfg["stage02"]["factors"]["nn_spacing_px"]
    conds = ["clean", *weights]
    snap, sums = Path(pins["snapshot"]), pins["sums"]
    strata: dict[str, list[tuple[str, str, np.ndarray]]] = {}
    fam_ref: dict[str, np.ndarray] = {}
    for cond in conds:
        refs = base.references[cond]
        f = base.frames[cond]
        rf = refs.frame_index.to_numpy(np.int64)
        rc = refs[["row", "col"]].to_numpy(np.float64)
        sep = np.empty(len(refs), dtype=object)
        for s in split_frames(rf, len(f)):
            sep[s] = s3a.separation_bins(rc[s], edges)
        angle = f.nominal_alpha_mrad.to_numpy(np.int64)[rf]
        fam_ref[cond] = f.family_index.to_numpy(np.int64)[rf]
        tag = np.asarray(job.tags[cond])
        sel = []
        for a in ("all", "4"):
            on = np.ones(len(refs), bool) if a == "all" else angle == int(a)
            sel.append(("tag", f"all|{a}", on))
            sel += [("tag", f"{t}|{a}", on & (tag == k)) for k, t in enumerate(dg.TAGS)]
            sel += [("separation", f"{bb}|{a}", on & (sep == bb)) for bb in sorted(set(sep.tolist()))]
        strata[cond] = sel
    budgets = [int(b) for b in job.cfg["stage03c"]["budgets"]]
    units = [(f, b) for f in FITS for b in budgets] + [(p, 50) for p in M_SOURCES]
    draws: dict[tuple[str, int, str, str, str], np.ndarray] = {}
    for name, b in units:
        if name == "IMG_h0":
            root, snapped = snap / "partitions" / "IMG", snap
        elif name == B2:
            root, snapped = snap / "partitions" / "H0", snap
        else:
            root, snapped = job.out / "partitions" / name, None
        for cond in conds:
            folder = root / s3a.epoch_label(b) / cond
            t = pd.read_parquet(s3b._partition(folder, snapped, sums, "matches.parquet"), columns=["protocol", "ref"])
            hit = np.zeros(len(base.references[cond]), bool)
            hit[t.ref[t.protocol.astype(str) == "op_px2"].to_numpy(np.int64)] = True
            for kind, label, sel in strata[cond]:
                draws[(name, b, cond, kind, label)] = s3b.stratum_draws(hit, fam_ref[cond], sel, m)
    keys = sorted({k[3:] for k in draws if k[2] == "clean"})
    rows, contrasts = [], []
    for name, b in units:
        for kind, label in keys:
            d = {c: draws[(name, b, c, kind, label)] for c in conds}
            d[COMPOSITE] = sum(w * d[c] for c, w in weights.items())
            draws[(name, b, COMPOSITE, kind, label)] = d[COMPOSITE]
            stratum, angle = label.split("|")
            for cond in ("clean", COMPOSITE):
                rows.append(s3a._row(d[cond], n, unit=name, budget=b, condition=cond, kind=kind, stratum=stratum,
                                     angle=angle))
    pairs = [(lab, [fit_name(left, s) for s in SEEDS], [fit_name(right, s) for s in SEEDS], b)
             for lab, left, right in CONTRASTS for b in budgets]
    pairs += [(f"{a} - {c}", [a], [c], 50) for a, c in M_COMPARISONS]
    for lab, left, right, b in pairs:
        for kind, label in keys:
            stratum, angle = label.split("|")
            for cond in ("clean", COMPOSITE):
                d, seeds = s3b.seed_pair([draws[(x, b, cond, kind, label)] for x in left],
                                         [draws[(x, b, cond, kind, label)] for x in right])
                contrasts.append(s3b.contrast_row(d, seeds, n, contrast=lab, budget=b, condition=cond, kind=kind,
                                                  stratum=stratum, angle=angle))
    return pd.DataFrame(rows).drop(columns=["families_positive", "interval_vs_zero"]), pd.DataFrame(contrasts)


def telemetry_table(job: s3a.Job) -> pd.DataFrame:
    """``telemetry.csv``: every hybrid fit at every registered milestone: the per-example RMS ratio summary, the
    numerator and denominator medians, and P's norms and gradient norm from the history.

    .. code-block:: python

        tel = telemetry_table(job)
    """
    rows = []
    for name in NEW_FITS:
        if arm_of(name) == "IMG":
            continue
        rms = pd.read_csv(job.out / "heads" / name / "branch_rms.csv")
        hist = pd.read_csv(job.out / "heads" / name / "history.csv")
        for u, g in rms.groupby("update"):
            # The state after u updates: P's norms after update u (row u - 1); its gradient at the next update.
            # ``update`` is also a DataFrame method: index the column by name.
            after = hist[hist["update"] == u - 1]
            nxt = hist[hist["update"] == u]
            rows.append({"fit": name, "update": int(u), "frames": len(g),
                         "rms_injection_median": float(g.rms_injection.median()),
                         "rms_feature_median": float(g.rms_feature.median()),
                         **{f"ratio_{k}": v for k, v in hy.ratio_summary(g.ratio.to_numpy()).items()},
                         "projection_weight_l2": float(after.projection_weight_l2.iloc[0]) if len(after) else 0.0,
                         "projection_bias_l2": float(after.projection_bias_l2.iloc[0]) if len(after) else 0.0,
                         "grad_norm_projection_next_update": float(nxt.grad_norm_projection.iloc[0]) if len(nxt)
                         else float("nan")})
    return pd.DataFrame(rows)


def reliance_tables(job: s3a.Job, ev: s3a.Evidence) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``reliance.csv`` and ``reliance_contrasts.csv``: the HYB-orig e050 inference variants (own tokens, donor
    tokens, zeroed injection) per head seed and seed mean, per condition and on the composite of the four physical
    conditions, light key metrics by angle; own - donor and own - zero, head-seed paired. Diagnostic only.

    .. code-block:: python

        rel, contrasts = reliance_tables(job, ev)
    """
    rel = job.cfg["stage03c"]["reliance"]
    weights = job.cfg["stage01"]["physical_weights"]
    e = s3a.epoch_label(int(rel["budget"]))
    n = ev.n_draws
    conds = [*rel["conditions"], COMPOSITE]

    def get(seed: str, variant: str, cond: str, angle: str, metric: str) -> np.ndarray:
        name = fit_name("HYB-orig", seed)
        if cond == COMPOSITE:
            return sum(w * ev.light[f"reliance__{name}__{e}__{variant}__{c}"][angle][metric] for c, w in weights.items())
        return ev.light[f"reliance__{name}__{e}__{variant}__{cond}"][angle][metric]

    rows, contrasts = [], []
    angles = ["all", *[str(a) for a in job.st["angles"]]]
    for cond in conds:
        for angle in angles:
            for metric in s3a.LIGHT_KEYS:
                for variant in VARIANTS:
                    for seed in SEEDS:
                        rows.append(s3a._row(get(seed, variant, cond, angle, metric), n, seed=seed, variant=variant,
                                             condition=cond, angle=angle, metric=metric))
                    rows.append(s3a._row(np.mean([get(s, variant, cond, angle, metric) for s in SEEDS], axis=0), n,
                                         seed="mean", variant=variant, condition=cond, angle=angle, metric=metric))
                for other in VARIANTS[1:]:
                    d, seeds = s3b.seed_pair([get(s, "own", cond, angle, metric) for s in SEEDS],
                                             [get(s, other, cond, angle, metric) for s in SEEDS])
                    contrasts.append(s3b.contrast_row(d, seeds, n, contrast=f"own - {other}", condition=cond,
                                                      angle=angle, metric=metric))
    return (pd.DataFrame(rows).drop(columns=["families_positive", "interval_vs_zero"]), pd.DataFrame(contrasts))


def probe_tables(job: s3a.Job, ev: s3a.Evidence) -> dict[str, pd.DataFrame]:
    """The 3C-M tables (diagnostic): ``probe_scores.csv`` (probes and the IMG_h0 anchor reference, light key metrics
    by angle, six conditions and the composite; probes' decoded metrics too), ``probe_contrasts.csv`` (registered
    comparisons and each probe - IMG_h0) and ``shift.csv`` (unshifted, shifted and the response, and the response
    minus IMG's).

    .. code-block:: python

        tables = probe_tables(job, ev)
    """
    n = ev.n_draws
    weights = job.cfg["stage01"]["physical_weights"]
    angles = ["all", *[str(a) for a in job.st["angles"]]]

    def light_of(src: str, cond: str, angle: str, metric: str) -> np.ndarray:
        if src == "IMG_h0":
            if cond == COMPOSITE:
                return sum(w * ev.light[f"own__IMG_h0__e050__anchor__{c}"][angle][metric] for c, w in weights.items())
            return ev.light[f"own__IMG_h0__e050__anchor__{cond}"][angle][metric]
        return ev.decoded_light(src, 50, cond, angle, metric)

    scores, contrasts = [], []
    for cond in _conds(job):
        for angle in angles:
            for metric in s3a.LIGHT_KEYS:
                for src in (*M_SOURCES, "IMG_h0"):
                    scores.append(s3a._row(light_of(src, cond, angle, metric), n, source=src, condition=cond,
                                           angle=angle, metric=metric, kind="light"))
                for a, c in (*M_COMPARISONS, *[(s, "IMG_h0") for s in M_SOURCES]):
                    d = light_of(a, cond, angle, metric) - light_of(c, cond, angle, metric)
                    contrasts.append(s3b.contrast_row(d, [float(d[0])], n, contrast=f"{a} - {c}", condition=cond,
                                                      angle=angle, metric=metric))
        for metric in s3a.DECODED_METRICS:
            for src in M_SOURCES:
                scores.append(s3a._row(ev.decoded(src, 50, cond, metric), n, source=src, condition=cond, angle="all",
                                       metric=metric, kind="decoded"))
    shift = []
    for angle in angles:
        for metric in s3a.LIGHT_KEYS:
            def sh(src: str, label: str, angle: str = angle, metric: str = metric) -> np.ndarray:
                return ev.light[f"shift__{src}__e050__{label}__clean"][angle][metric]

            img_response = sh("IMG_h0", "shifted") - sh("IMG_h0", "base")
            for src in SHIFT_SOURCES:
                base, moved = sh(src, "base"), sh(src, "shifted")
                for quantity, d in (("unshifted", base), ("shifted", moved), ("response", moved - base),
                                    ("response_minus_IMG", (moved - base) - img_response)):
                    shift.append(s3a._row(d, n, source=src, quantity=quantity, angle=angle, metric=metric))
    return {"probe_scores": pd.DataFrame(scores).drop(columns=["families_positive", "interval_vs_zero"]),
            "probe_contrasts": pd.DataFrame(contrasts), "shift": pd.DataFrame(shift)}


def readings(job: s3a.Job, tables: Mapping[str, pd.DataFrame]) -> dict[str, Any]:
    """``decision_inputs.json``: the registered D reading at e050 (primary) and e020 (diagnostic), the 4 mrad
    recovery, and the key diagnostic rows (ablations, 3C-M) on the composite.

    .. code-block:: python

        record = readings(job, tables)
    """
    cs = job.cfg["stage03c"]
    rules = cs["decision"]
    ct = tables["contrasts"]
    out: dict[str, Any] = {"rules": dict(rules), "primary_budget": f"e{int(cs['primary_budget']):03d}", "budgets": {}}
    for b in cs["budgets"]:
        b = int(b)

        def row(label: str, metric: str, b: int = b) -> dict[str, Any]:
            return s3b._pick(ct, contrast=label, budget=b, condition=COMPOSITE, angle="all", metric=metric)

        c = {"delta_IMG": row("delta_IMG", rules["primary"]), "delta_rp": row("delta_rp", rules["primary"]),
             "delta_wf": row("delta_wf", rules["primary"]), "ap": row("delta_IMG", rules["ap_metric"]),
             "weakest": row("delta_IMG", rules["weakest_metric"])}
        role = "primary" if b == int(cs["primary_budget"]) else "secondary diagnostic"
        out["budgets"][s3a.epoch_label(b)] = {"role": role, "contrasts": c, **hy.d_reading(c, rules)}
    mech = tables["mechanism"]
    out["recovery_4mrad"] = {}
    for b in cs["budgets"]:
        sel = (mech.contrast == "delta_IMG") & (mech.budget == int(b))
        get = {q: mech[sel & (mech.quantity == q)].iloc[0] for q in ("content_margin_irap_4mrad_clean",
                                                                      "irap_4mrad_clean", "recovery_beyond_img")}
        out["recovery_4mrad"][s3a.epoch_label(int(b))] = {
            "margin": {k: float(get["content_margin_irap_4mrad_clean"][k]) for k in ("estimate", "low_95", "high_95")},
            "irap": {k: float(get["irap_4mrad_clean"][k]) for k in ("estimate", "low_95", "high_95")},
            "recovery_beyond_img": bool(get["recovery_beyond_img"].estimate)}
    rc = tables["reliance_contrasts"]
    out["reliance_composite"] = {lab: s3b._pick(rc, contrast=lab, condition=COMPOSITE, angle="all",
                                                metric="irap_px2") for lab in ("own - donor_tokens",
                                                                               "own - zero_injection")}
    pc = tables["probe_contrasts"]
    out["probes_clean_irap"] = {lab: s3b._pick(pc, contrast=lab, condition="clean", angle="all", metric="irap_px2")
                                for lab in sorted(set(pc.contrast))}
    out["primary_reading"] = out["budgets"][out["primary_budget"]]["reading"]
    out["meaning"] = ("D at e050 is the only registered endpoint; e020, per-condition and per-angle rows, strength, "
                      "strata, telemetry, ablations, seed similarity and 3C-M are diagnostic")
    return out


def head_fit_table(fits: Mapping[str, Mapping[str, Any]]) -> pd.DataFrame:
    """``head_fits.csv``: every fit with its identities, first-step checks and time.

    .. code-block:: python

        head_fit_table(fits)
    """
    rows = []
    for name, r in fits.items():
        rows.append({"fit": name, "kind": r["kind"], "feature": r["feature"], "probe_seed": r["probe_seed"],
                     "order_seed": r["order_seed"], "parameters": r["parameters"], "updates": r["updates"],
                     "initial_state": r["initial_state"], "initial_img_state": r["initial_img_state"],
                     "e020_state": r["epoch_states"].get("20", ""), "e050_state": r["epoch_states"].get("50", ""),
                     "finite": r["finite"], "state_changes_every_update": r["state_changes_every_update"],
                     "first_step_ok": r["first_step_ok"], "seconds": r["seconds"]})
    return pd.DataFrame(rows)


def set_checks(job: s3a.Job, checks: Checks, records: Mapping[str, Any], reuse_rows: Sequence[Mapping[str, Any]]
               ) -> None:
    """The engineering checks from the step records and the saved evidence.

    .. code-block:: python

        set_checks(job, checks, records, reuse_rows)
    """
    fits = records["fits"]
    pr = records["predict"]
    par = [*records["parity"], *pr["parity"]]
    n_par = sum(r["ok"] for r in par)
    reuse_ok = bool(reuse_rows) and all(r["ok"] for r in reuse_rows)
    checks.set("V3-03C-parity", "PASS" if n_par == len(par) and reuse_ok else "FAIL",
               "IMG_h0 = Stage 3A IMG (start, states, history, audit, 12 candidate tables) and M-b2 = Stage 3A H0 "
               "(start, e050, history, 6 candidate tables), bitwise; Stage 3A IMG/e050 clean rescored bitwise",
               f"{n_par}/{len(par)} parity rows; reuse rescoring "
               f"{sum(r['ok'] for r in reuse_rows)}/{len(reuse_rows)}", "parity.csv, reuse_rescoring.csv")
    donors = records["donors"]
    n_d = sum(r["ok"] for r in donors)
    checks.set("V3-03C-donors", "PASS" if n_d == len(donors) else "FAIL",
               "training and development donors: same set, no fixed point, frozen derangement, equal angle, depth and "
               "effective semiangle; clean frame order under every condition", f"{n_d}/{len(donors)}",
               "donor_checks.csv")
    hyb = [r for n, r in fits.items() if r["kind"] == "HYB"]
    first = [r["first_step_ok"] for r in hyb]
    rp_ok = records["rp_state"] == job.cfg["stage03c"]["random_patch"]["state_sha256"]
    rp_ = records["replay"]
    checks.set("V3-03C-init", "PASS" if all(first) and len(first) == 6 and rp_ok and rp_["equal"] else "FAIL",
               "every hybrid starts as IMG of its seed (outputs bitwise, IMG part digest, P = 0), P's update-1 "
               "gradient finite and > 0, P nonzero after update 1; random patch digest; 25-update replay without "
               "telemetry or audit equal", f"{sum(first)}/{len(first)} hybrids; random patch "
               f"{'equal' if rp_ok else 'differs'}; replay {'equal' if rp_['equal'] else 'differs'}",
               "head_fits.csv, heads/*/fit.json")
    states = [r["encoder_before"]["ok"] and r["encoder_after"]["ok"] for r in fits.values()]
    states += [pr["encoder_before"]["ok"], pr["encoder_after"]["ok"]]
    checks.set("V3-03C-encoder", "PASS" if all(states) else "FAIL",
               "original encoder frozen, eval mode and its archived digest before and after every fit and pass",
               f"{sum(states)}/{len(states)}", "heads/*/fit.json, step receipts")
    ok_fits = [r["valid"] and r["finite"] and r["updates"] == 1250 and r["state_changes_every_update"]
               and len(r["epoch_states"]) == 50 for r in fits.values()]
    checks.set("V3-03C-fits", "PASS" if all(ok_fits) and len(fits) == len(FITS) + 1 + len(PROBES) else "FAIL",
               "8 fits, the H0 refit and 4 probes: 1,250 updates, 50 saved states, finite records, the state changes "
               "every update", f"{sum(ok_fits)}/{len(ok_fits)}", "head_fits.csv")
    maps = pd.DataFrame(pr["maps"])
    nonfinite = int(maps[["nonfinite_center", "nonfinite_offset", "nonfinite_strength"]].fillna(0).to_numpy().sum())
    outside = int(maps.anchors_outside_mask.fillna(0).sum())
    checks.set("V3-03C-maps", "PASS" if nonfinite == 0 and outside == 0 else "FAIL",
               "finite maps and decoded anchors inside every decode mask", f"non-finite {nonfinite}; outside {outside}",
               "prediction_audit.csv")
    keys = [s3a.full_key(n, int(b), c) for n in NEW_FITS for b in job.cfg["stage03c"]["budgets"]
            for c in job.st["conditions"]] + [s3a.full_key(p, 50, c) for p in PROBES for c in job.st["conditions"]]
    sealed = sum(step_done(job.out, k, job.identity) is not None for k in keys)
    light = len(list((job.out / "scoring").glob("*.npz")))
    checks.set("V3-03C-scoring", "PASS" if sealed == COUNTS["full_partitions"] and light == COUNTS["light_tasks"]
               else "FAIL", f"{COUNTS['full_partitions']} full partitions and {COUNTS['light_tasks']} light tasks sealed",
               f"{sealed} partitions; {light} light tasks", "partitions/, scoring/")
    tel = records["telemetry"]
    checks.set("V3-03C-telemetry", "PASS" if tel["ok"] else "FAIL",
               "every hybrid: 6 milestones x 64 frames, numerator exactly 0 at update 0 and finite everywhere, P norms "
               "and gradient finite every update", tel["observed"], "telemetry.csv, heads/*/branch_rms.csv")


def telemetry_check(job: s3a.Job) -> dict[str, Any]:
    """The telemetry completeness check (cadence rows, zero start, finite values).

    .. code-block:: python

        telemetry_check(job)["ok"]
    """
    cadence = [int(u) for u in job.cfg["stage03c"]["telemetry"]["milestones"]]
    problems, undefined = [], 0
    for name in NEW_FITS:
        if arm_of(name) == "IMG":
            continue
        rms = pd.read_csv(job.out / "heads" / name / "branch_rms.csv")
        hist = pd.read_csv(job.out / "heads" / name / "history.csv")
        counts = rms.groupby("update").size()
        if sorted(counts.index.tolist()) != cadence or not (counts == 64).all():
            problems.append(f"{name} cadence")
        if not (rms[rms["update"] == 0].rms_injection == 0).all():
            problems.append(f"{name} nonzero start")
        if not np.isfinite(rms[["rms_injection", "rms_feature"]].to_numpy()).all():
            problems.append(f"{name} non-finite RMS")
        cols = ["grad_norm_projection", "projection_weight_l2", "projection_bias_l2"]
        if not np.isfinite(hist[cols].to_numpy()).all():
            problems.append(f"{name} non-finite P record")
        undefined += int(rms.ratio.isna().sum())
    return {"ok": not problems, "observed": ("all complete" if not problems else "; ".join(problems))
            + f"; undefined ratios {undefined}"}


def summarize(job: s3a.Job, checks: Checks, pins: Mapping[str, Any], records: Mapping[str, Any],
              reuse_rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Every table, the engineering checks and the registered readings.

    .. code-block:: python

        summary = summarize(job, checks, pins, records, reuse_rows)
    """
    out = job.out
    records = {**records, "telemetry": telemetry_check(job)}
    set_checks(job, checks, records, reuse_rows)
    ev = load_evidence(job, pins)
    tables = {"scores": score_table(job, ev), "contrasts": contrast_table(job, ev),
              "content_margins": margin_table(job, ev), "mechanism": mechanism_table(job, ev),
              "strength": strength_table(job, ev), "telemetry": telemetry_table(job)}
    tables["recall_by_stratum"], tables["strata_contrasts"] = strata_tables(job, pins)
    tables["reliance"], tables["reliance_contrasts"] = reliance_tables(job, ev)
    tables |= probe_tables(job, ev)
    tables["head_fits"] = head_fit_table(records["fits"])
    tables["prediction_audit"] = pd.DataFrame(records["predict"]["maps"])
    tables["parity"] = pd.DataFrame([*records["parity"], *records["predict"]["parity"]])
    tables["donor_checks"] = pd.DataFrame(records["donors"])
    for name, t in tables.items():
        write_csv(out / f"{name}.csv", t, job.roots)
    write_json(out / "inference_cost.json", records["predict"]["cost"], job.roots)
    record = readings(job, tables)
    write_json(out / "decision_inputs.json", record, job.roots)
    ss = records["seed_similarity"]
    diag_ok = (len(tables["reliance"]) > 0 and len(tables["shift"]) > 0 and len(tables["probe_scores"]) > 0
               and len(ss["pairs"]) == 6 and all(np.isfinite(v) for v in records["predict"]["cost"]
                                                 ["seconds_per_frame"].values()))
    checks.set("V3-03C-diagnostics", "PASS" if diag_ok else "FAIL",
               "inference ablations (2 seeds x 3 variants x 5 conditions), 3C-M probes and shift test, seed "
               "similarity (2 seed pairs + 4 vs original), inference cost", f"reliance rows {len(tables['reliance'])}; "
               f"shift rows {len(tables['shift'])}; seed pairs {len(ss['pairs'])}",
               "reliance*.csv, probe_*.csv, shift.csv, seed_similarity/, inference_cost.json")
    readings_ok = all(r["reading"] in ("DINO_ADDS_VALUE", "NO_MEANINGFUL_GAIN", "INCONCLUSIVE")
                      for r in record["budgets"].values())
    checks.set("V3-03C-summary", "PASS" if readings_ok else "FAIL",
               "every table; D at e050 (primary) and e020 (diagnostic); 4 mrad recovery",
               "; ".join(f"{e} {r['reading']}" + (f" {r['labels']}" if r["labels"] else "")
                         for e, r in record["budgets"].items()), "decision_inputs.json")
    return {"tables": tables, "readings": record}


# ---------------------------------------------------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------------------------------------------------


def hybrid(config: Path | str, run_id: str, workers: int) -> int:
    """Run Stage 3C-1 and 3C-M end to end inside one allocation; 0 only if every engineering check passed, else 1.

    A completed step is reused, so a resubmit with the same run ID resumes the identical registered run.

    .. code-block:: python

        status = hybrid("configs/pilot_v3.yaml", "job_123", 16)
    """
    cfg = load_v3_config(config)
    roots = v3_roots(cfg)
    require(run_id.startswith("job_") and run_id[4:].isdigit(), "expected run ID job_<numeric Slurm ID>")
    out = roots.guard(roots.reports / "stage_03c" / run_id)
    out.mkdir(parents=True, exist_ok=True)
    checks = Checks(out, roots)
    for check in CHECK_IDS:
        checks.set(check, "PENDING", "see REPORT.md", "not run")
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            summary = _execute(cfg, Path(config), roots, out, checks, workers)
            write_report(out, roots, checks, summary)
        except Exception:  # noqa: BLE001 - every failure becomes the readable failure report
            failure = traceback.format_exc()
            log(failure)
            write_report(out, roots, checks, None, failure)
            return 1
        finally:
            (out / ".lock").unlink(missing_ok=True)
    return 0 if checks.passed() else 1


def _inputs(job: s3a.Job, pins: Mapping[str, Any], config: Path) -> tuple[s3a.TrainData, dict[str, Any]]:
    """Training data with the original encoder's block-2 and block-11 tokens; the record must equal Stage 3A's."""
    import torch

    from dinoexplora_pilot.v3 import stage01

    job.source = stage01.verify_source(job.cfg)
    job.inputs = stage01.load_inputs(job.cfg, job.source, torch.device("cuda"), keep_train=True)
    job.run = job.inputs.run
    base = job.base
    require(job.inputs.dose == base.dose and job.inputs.count_seed == base.count_seed, "dose or count seed differs")
    ids = base.frames["clean"].logical_id.tolist()
    require(job.run.donor_of["validation"] == {ids[i]: ids[j] for i, j in enumerate(base.donor_index)},
            "the V2 run's wrong-frame donors differ from the frozen derangement")
    job.encoder = s3a.load_encoder(job)
    require(float(job.encoder.norm.eps) == hy.LN_EPS, "the encoder's final LayerNorm eps differs from 1e-5")
    td, record, _ = s3a.training_data(job)
    record |= {"probe_seed": int(job.run.s6.probe_seed), "order_seed": int(job.run.s6.order_seed),
               "batch": int(job.run.s6.batch), "optimizer": dict(job.run.s6.optimizer),
               "encoder": s3a.encoder_state(job),
               "patch_embed_norm": type(job.encoder.patch_embed.norm).__name__,
               "final_norm": {"type": type(job.encoder.norm).__name__, "eps": float(job.encoder.norm.eps),
                              "affine": bool(getattr(job.encoder.norm, "elementwise_affine", False))}}
    record["same_as_3a"] = {k: record[k] == pins["inputs3a"][k] for k in SAME_AS_3A}
    done = step_done(job.out, "inputs", job.identity)
    if done is None:
        write_json(job.out / "inputs.json", record, job.roots)
        write_json(job.out / "provenance.json", {
            "git": git_state(), "host": socket.gethostname(), "python": platform.python_version(),
            "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
            "cudnn": torch.backends.cudnn.version(),
            "slurm": {k: v for k, v in os.environ.items() if k.startswith("SLURM_")},
            "config": str(config.resolve()), "config_sha256": sha256_file(config), "plan_sha256": job.identity,
            "amendment": job.cfg["stage03c"]["amendment"], "freeze": job.cfg["stage03c"]["freeze"],
            "stage03a_snapshot": str(pins["snapshot"]), "pinned_files": {**base.files, **job.files}}, job.roots)
        seal_step(job.out, "inputs", job.identity, [job.out / "inputs.json", job.out / "provenance.json"], job.roots,
                  {"record": record})
    else:
        same = {k: done["record"][k] == record[k] for k in SAME_AS_3A}
        require(all(same.values()), f"rebuilt inputs differ from the sealed record: {same}")
    return td, record


def _training_features(job: s3a.Job, td: s3a.TrainData, rp: Any, donor: np.ndarray) -> dict[str, Any]:
    """Every training feature on the device (block 2, donor block 2, block 11, random patch, patch embeddings)."""
    import torch

    run = job.run
    batch = run.s6.extraction_batch
    z = td.tokens[int(job.cfg["stage03c"]["block"])]
    return {"orig": z, "wf": z[torch.as_tensor(donor, device=z.device)], "b11": td.tokens[11],
            "rp": hy.random_features(rp, td.images, batch, run.device),
            "pe": hy.patch_embedding(job.encoder, td.images, batch, run.device, run.precision, affine=True),
            "pe-na": hy.patch_embedding(job.encoder, td.images, batch, run.device, run.precision, affine=False)}


def _execute(cfg: Mapping[str, Any], config: Path, roots: V3Roots, out: Path, checks: Checks,
             workers: int) -> dict[str, Any]:
    import torch

    from dinoexplora_pilot.probe import tensor_sha256
    from dinoexplora_pilot.v3.fixtures import run_fixtures
    from dinoexplora_pilot.v3.fixtures03a import run_stage03a_fixtures
    from dinoexplora_pilot.v3.fixtures03c import run_stage03c_fixtures

    started = time.monotonic()
    cs = cfg["stage03c"]
    st = readout_settings(cfg)
    s = dg.DiagSettings.from_config(cfg["stage02"])
    ms = scoring.Settings.from_config(cfg["stage01"]["metrics"])
    require((s.tolerance_px, s.threshold) == (ms.tolerance_px, ms.threshold), "3C operating point differs from 1A")

    # 1. Fixtures before any real data is read.
    require(torch.cuda.is_available() and torch.cuda.get_device_name() == cs["gpu_name"],
            f"run inside the project {cs['gpu_name']} allocation (IMG_h0 parity needs the Stage 3A GPU type)")
    fixtures = pd.concat([run_stage03c_fixtures(), run_stage03a_fixtures().assign(group=lambda t: "3a_" + t.group),
                          run_fixtures().assign(group="metrics")], ignore_index=True)
    write_csv(out / "fixtures.csv", fixtures, roots)
    n_ok = int((fixtures.status == "PASS").sum())
    checks.set("V3-03C-fixtures", "PASS" if n_ok == len(fixtures) else "FAIL",
               "every 3C fixture, the CPU 3A fixtures and the Stage 1 metric fixtures", f"{n_ok}/{len(fixtures)}",
               "fixtures.csv")
    require(n_ok == len(fixtures), "fixtures failed; see fixtures.csv")

    # 2. Pins and the plan.
    pins = verify_pins(cfg)
    base = load_base(cfg)
    tags, top16, files = s3a.load_pins(cfg, base)
    plan = make_plan(cfg, out.name)
    identity = fingerprint(plan)
    if (out / "plan.json").exists():
        require(fingerprint(read_json(out / "plan.json")) == identity, "saved plan differs: not an identical resume")
    else:
        write_json(out / "plan.json", plan, roots)
        write_text(out / "config_pilot_v3.yaml", config.read_text(), roots)
    pool = s3a.worker_pool(workers)
    job = s3a.Job(cfg, st, roots, out, identity, base, ms, s, pool, tags, files)
    job.cache |= {"edges": s3a.absolute_edges(base), "top16": top16, "sums1a": snapshot_sums(base.snapshot)}
    specs = fit_specs(cfg)
    rp = hy.random_patch_embedding(int(cs["random_patch"]["seed"]))
    records: dict[str, Any] = {"rp_state": tensor_sha256(rp)}
    gpu_steps = [f"fit_{sp.name}" for sp in specs] + ["replay", "predict", "seed_similarity"]
    try:
        need_gpu = not all(step_done(out, k, identity) for k in ["inputs", *gpu_steps])
        if need_gpu:
            td, records["inputs"] = _inputs(job, pins, config)
        else:
            td, records["inputs"] = None, step_done(out, "inputs", identity)["record"]
        inp = records["inputs"]
        job.cache["inputs"] = inp           # s_train and the I_ref floor for the shared scoring workers
        same = inp["same_as_3a"]
        cache_ok = all(r["ok"] for r in inp["cache"])
        checks.set("V3-03C-inputs", "PASS" if all(same.values()) and cache_ok else "FAIL",
                   "amendment, freeze r2, proposal r1, 1A/3A/3B snapshots, derangement, DINOv3 weights, V2 archive "
                   "and random patch as pinned; training frames, targets and constants equal Stage 3A's sealed record; "
                   "block-2 and block-11 training tokens = V2 cache",
                   f"{sum(same.values())}/{len(same)} fields equal 3A; cache max |diff| "
                   f"{max(r['max_abs_diff'] for r in inp['cache']):.1e}", "inputs.json, provenance.json")
        require(all(same.values()) and cache_ok, "Stage 3C inputs differ from Stage 3A's")
        donors_done = step_done(out, "donors", identity)
        if need_gpu:
            ga = st["gradient_audit"]
            job.cache["audit_ids"] = s3a.audit_batches(td.ids, ga["purpose"], int(ga["batches"]),
                                                       int(ga["batch_frames"]))
            job.train = td
            donor, train_rows = train_donors(job, td, pins["derangement"]["train"])
            if donors_done is None:
                rows = [*train_rows, *dev_donor_checks(job, pins["derangement"]["validation"])]
                write_csv(out / "donor_checks.csv", pd.DataFrame(rows), roots)
                seal_step(out, "donors", identity, [out / "donor_checks.csv"], roots, {"rows": rows})
                donors_done = step_done(out, "donors", identity)
            feats = _training_features(job, td, rp, donor)
        records["donors"] = donors_done["rows"]

        # 3. Fits on the A100 (IMG_h0 and M-b2 first: their bitwise parity is a hard precondition of the reuse).
        fits: dict[str, Any] = {}
        records["parity"] = []
        for spec in specs:
            step = f"fit_{spec.name}"
            done = step_done(out, step, identity)
            if done is None:
                paths, record = fit_head(job, spec, feats)
                seal_step(out, step, identity, paths, roots, {"record": record})
                done = step_done(out, step, identity)
            fits[spec.name] = done["record"]
            log(f"{spec.name}: fitted ({fits[spec.name]['seconds']:.0f} s)")
            if spec.name == "IMG_h0":
                rows = img_parity(job, pins, fits[spec.name])
                records["parity"] += rows
                require(all(r["ok"] for r in rows), f"IMG_h0 does not reproduce Stage 3A IMG: {rows}")
            if spec.name == B2:
                rows = h0_parity(job, pins, fits[spec.name])
                records["parity"] += rows
                require(all(r["ok"] for r in rows), f"M-b2 does not reproduce Stage 3A H0: {rows}")
        records["fits"] = fits
        job.cache["fits"] = fits
        done = step_done(out, "replay", identity)
        if done is None:
            spec = next(sp for sp in specs if sp.name == "HYB-orig_h0")
            r = replay(job, spec, feats, int(cs["telemetry"]["replay_updates"]))
            write_json(out / "replay.json", r, roots)
            seal_step(out, "replay", identity, [out / "replay.json"], roots, {"record": r})
            done = step_done(out, "replay", identity)
        records["replay"] = done["record"]

        # 4. Predictions, ablations, mean maps, shift maps and cost; then the seed similarity.
        done = step_done(out, "predict", identity)
        if done is None:
            paths, record = predict_pass(job, pins, rp, feats)
            write_csv(out / "prediction_audit.csv", pd.DataFrame(record["maps"]), roots)
            seal_step(out, "predict", identity, [*paths, out / "prediction_audit.csv"], roots, {"record": record})
            done = step_done(out, "predict", identity)
        records["predict"] = done["record"]
        done = step_done(out, "seed_similarity", identity)
        if done is None:
            paths, record = seed_similarity(job, td)
            seal_step(out, "seed_similarity", identity, paths, roots, {"record": record})
            done = step_done(out, "seed_similarity", identity)
        records["seed_similarity"] = done["record"]
        if need_gpu:
            del feats
        job.encoder = job.train = job.inputs = job.run = None
        torch.cuda.empty_cache()

        # 5. CPU scoring on the saved evidence, then the summary.
        reuse_rows = scoring_pass(job, pins)
        summary = summarize(job, checks, pins, records, reuse_rows)
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    minutes = (time.monotonic() - started) / 60
    write_json(out / "resources.json", {
        "minutes": minutes, "workers": workers, "peak_gpu_memory_GB": torch.cuda.max_memory_allocated() / 1e9,
        "peak_host_memory_GB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
        "fit_seconds": {n: r["seconds"] for n, r in records["fits"].items()},
        "evidence_GB": sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e9}, roots)
    write_json(out / "reuse_record.json", reuse_record(cfg, pins), roots)
    log(f"Stage 3C-1 finished in {minutes:.1f} min")
    return summary


def reuse_record(cfg: Mapping[str, Any], pins: Mapping[str, Any]) -> dict[str, Any]:
    """``reuse_record.json``: which evidence is reused (and how its identity was verified) and which is new.

    .. code-block:: python

        reuse_record(cfg, pins)["reused"]
    """
    snap = str(pins["snapshot"])
    return {
        "reused": {"IMG_h0 e020/e050 candidates, partitions and controls (Stage 3A IMG)":
                   f"{snap}; IMG_h0 refit reproduced the start, every history column, the 50 states, the audit and the "
                   "12 candidate tables bitwise; IMG/e050 clean rescored bitwise",
                   "M-b2 = Stage 3A H0/e050 partitions and controls":
                   f"{snap}; the H0 refit reproduced the history, the e050 state and the 6 candidate tables bitwise",
                   "training frames and targets": "rebuilt; must equal 3A's sealed inputs record"},
        "new": {"fits": list(NEW_FITS), "probes": list(PROBES),
                "partitions": f"{COUNTS['full_partitions']} full partitions", "light": f"{COUNTS['light_tasks']} tasks",
                "diagnostics": "telemetry, inference ablations, seed similarity, shift test, inference cost"},
        "not_used": "no SSL training, no encoder gradient, no fresh validation or test frames, no 3C-2",
        "amendment": cfg["stage03c"]["amendment"], "freeze": cfg["stage03c"]["freeze"]}


def _fmt(r: Mapping[str, Any]) -> str:
    seeds = ", ".join(f"{s:+.4f}" for s in r.get("seeds", []))
    return f"{r['estimate']:+.4f} [{r['low_95']:+.4f}, {r['high_95']:+.4f}]" + (f" (seeds {seeds})" if seeds else "")


def write_report(out: Path, roots: V3Roots, checks: Checks, summary: Mapping[str, Any] | None,
                 failure: str = "") -> None:
    """``REPORT.md``, ``stage.json`` and ``decision.json``: engineering status first, then the registered readings.

    .. code-block:: python

        write_report(out, roots, checks, summary)
    """
    lines = [f"# {TITLE}", "", f"Run `{out.name}`, written {time.strftime('%Y-%m-%d %H:%M:%S %Z')}.", "",
             ("Supervised heads only (labels supervise every head); frozen original DINOv3 encoder; no SSL. Design "
              "freeze r2 (`reports/v3/stage_03c/freeze_r2`)."), "", "## Engineering checks", "",
             "| Check | Status | Expected | Observed |", "|---|---|---|---|"]
    lines += [f"| {r['id']} | {r['status']} | {r['expected']} | {r['observed']} |" for r in checks.rows.values()]
    if failure:
        lines += ["", "## Failure", "", "```", failure.strip()[-4000:], "```", "",
                  ("Expensive work stopped. Repair the cause above, then resume the same registered run with "
                   f"`sbatch slurm/v3_stage03c_hybrid.sbatch {out.name.removeprefix('job_')}`.")]
    engineering = "PASS" if checks.passed() and not failure else "FAIL"
    rd = summary["readings"] if summary else None
    if summary is not None:
        scores = summary["tables"]["scores"]
        key = scores[(scores.condition == COMPOSITE) & (scores.angle == "all")
                     & (scores.metric == "irap_px2__frame_balanced__linear")]
        lines += ["", "## Composite IR-AP @ 2 px (frame-balanced, linear)", "", "| Fit | e020 | e050 |", "|---|---|---|"]
        for name in [*FITS, *[f"{a}_mean" for a in ARMS]]:
            g = key[key.fit == name].set_index("budget")
            lines.append(f"| {name} | " + " | ".join(f"{g.estimate[b]:.4f}" if b in g.index else "-" for b in (20, 50))
                         + " |")
        lines += ["", "## Registered D reading (physical composite; head seeds paired)", "",
                  "| Budget | Delta_IMG | Delta_rp | Delta_wf | AP guard | weakest guard | Reading |",
                  "|---|---|---|---|---|---|---|"]
        for e, r in rd["budgets"].items():
            c = r["contrasts"]
            lines.append(f"| {e} ({r['role']}) | {_fmt(c['delta_IMG'])} | {_fmt(c['delta_rp'])} | {_fmt(c['delta_wf'])} "
                         f"| {c['ap']['low_95']:+.4f} | {c['weakest']['low_95']:+.4f} | **{r['reading']}** "
                         f"{' '.join(r['labels'])} ({r['reason']}) |")
        lines += ["", "## 4 mrad recovery beyond IMG (HYB-orig - IMG, clean)", ""]
        lines += [f"- {e}: margin {_fmt(v['margin'])}, IR-AP {_fmt(v['irap'])}; recovery "
                  f"{'supported' if v['recovery_beyond_img'] else 'not supported'}"
                  for e, v in rd["recovery_4mrad"].items()]
        lines += ["", "## Diagnostics (never endpoints)", ""]
        lines += [f"- HYB-orig e050 {k} (composite IR-AP, 4 physical conditions): {_fmt(v)}"
                  for k, v in rd["reliance_composite"].items()]
        lines += [f"- 3C-M clean IR-AP {k}: {_fmt(v)}" for k, v in rd["probes_clean_irap"].items()]
        lines += ["", ("Every fit, control and probe is scored on the seven open development families that also "
                       "informed diagnosis and design; two head seeds and seven families are not a large independent "
                       "sample. The scientific reading stays PENDING until the agent has verified this evidence; "
                       "3C-2 waits for Iman's decision.")]
    write_json(out / "decision.json", {
        "stage": STAGE, "engineering": engineering, "scientific_decision": "PENDING",
        "readings": {e: {"reading": r["reading"], "labels": r["labels"]} for e, r in rd["budgets"].items()}
        if rd else None,
        "reason": "the agent verifies the evidence; then STOP for Iman's 3C-2 decision"}, roots)
    write_text(out / "REPORT.md", "\n".join(lines) + "\n", roots)
    write_json(out / "stage.json", {"stage": STAGE, "title": TITLE, "run_id": out.name, "engineering": engineering,
                                    "scientific_decision": "PENDING", "checks": list(checks.rows.values()),
                                    "failure": failure[-4000:] if failure else ""}, roots)
