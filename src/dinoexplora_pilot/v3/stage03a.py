"""V3 Stage 3A: frozen-encoder readout study on the original DINOv3 encoder, as frozen in freeze r2.

Supervised heads on frozen tokens only (no SSL, no encoder gradient, no fresh validation or test frame). One allocation
runs registered, resumable steps; each writes a receipt bound to the plan fingerprint (identical resume only):

1. **Inputs** (A100): the sealed freeze r2, the verified 1A, 2A and 2B snapshots, V1 training frames and targets, the
   dense targets (nearest-reference offsets and ``log1p(I / s_train)`` strength) with their audit, and blocks 2/5/8/11
   of the 1,575 training frames, which must equal V2's feature cache.
2. **Fits** (A100; one step per head): H0, H1, H2, H3c, H3, H3m and IMG under V1's FreshFit recipe (one fit to 50
   epochs, read at 20 and 50), per-update records, per-epoch states and the training-only gradient audit. H0 must
   reproduce V1's head-study fits bitwise.
3. **Imbalance gate**: the registered flags of the audit. Severe imbalance HOLDS the job (exit status 3) before any
   development quantity is computed, unless Iman's approval text is passed (recorded).
4. **Development loss**: every component after every epoch, from the saved states (recorded, never used to choose).
5. **Predictions** (A100): every head and budget on the six conditions, decoded once (integer anchors, float32 refined
   coordinates, strength), the mean training maps of every head and H0-SA (H0 under four padded input shifts).
6. **Scoring** (CPU): 72 full Stage 1 partitions in the decoded mode and light key metrics for the integer-anchor
   mode, the content controls (wrong frame, mean map; refined), H0-SA and the evidence tags.
7. **Summary**: scores, paired contrasts, content margins, the strength endpoint, mechanism endpoints, audits and the
   two separate selections (detector H*, strength H_I).

Outputs in ``reports/v3/stage_03a/job_<id>/`` (see ``REPORT.md`` there).

.. code-block:: python

    # on the allocated A100 (slurm/v3_stage03a_readout.sbatch):
    readout("configs/pilot_v3.yaml", "job_123", workers=16)
"""

import fcntl
import hashlib
import json
import math
import multiprocessing
import os
import platform
import resource
import socket
import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dinoexplora_pilot.v3 import diagnostics as dg
from dinoexplora_pilot.v3 import metrics, scoring
from dinoexplora_pilot.v3 import readout as ro
from dinoexplora_pilot.v3 import representation as rep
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
    Base,
    _mask,
    angle_draws,
    found_arrays,
    frame_arrays,
    interval,
    load_base,
    load_candidates,
    pinned,
    seal_step,
    snapshot_sums,
    split_frames,
    step_done,
)

TITLE = "Stage 3A: frozen-encoder readout study on the original DINOv3 encoder (freeze r2)"
STAGE = "3A"
HOLD_STATUS = 3
BUDGETS = (20, 50)
CHECK_IDS = ("V3-03A-fixtures", "V3-03A-inputs", "V3-03A-parity", "V3-03A-identity", "V3-03A-encoder",
             "V3-03A-fits", "V3-03A-integrity", "V3-03A-consistency", "V3-03A-gradient", "V3-03A-audits",
             "V3-03A-selection")
# Heads with their own full partitions in the decoded mode (H2's decoded candidates equal H1's; checked bitwise).
FULL_HEADS = ("H0", "H1", "H3c", "H3", "H3m", "IMG")
# Heads with their own centre maps (H1's and H2's centre maps equal H0's; checked bitwise).
ANCHOR_HEADS = ("H0", "H3c", "H3", "H3m", "IMG")
# The strength sources read at the decoded matches of each full partition.
STRENGTH_SOURCES = {"H1": ("H2",), "H3": ("H3",), "H3m": ("H3m",), "IMG": ("IMG",)}
DECODED_METRICS = ("ap_px2", "irap_px2__frame_balanced__linear", "recall_at_p0.25_px2__frame_balanced__linear",
                   "wrecall_op_px2__frame_balanced__linear", "recall_op_px2", "precision_op_px2",
                   "fp_per_frame_op_px2", "recall_strongest_group_op_px2", "recall_weakest_group_op_px2",
                   "ap_q005", "recall_op_q005")
LIGHT_KEYS = ("ap_px2", "irap_px2", "wrecall_op_px2", "recall_op_px2", "precision_op_px2", "fp_per_frame_op_px2",
              "attainable_wrecall_px2")
MARGIN_KEYS = ("irap_px2", "ap_px2", "wrecall_op_px2")
STRENGTH_KEYS = ("log_mae", "baseline_log_mae", "log_mae_improvement", "mae_I", "relative_error", "spearman")


def epoch_label(budget: int) -> str:
    """``e020`` / ``e050``.

    .. code-block:: python

        epoch_label(20)   # 'e020'
    """
    return f"e{int(budget):03d}"


# ---------------------------------------------------------------------------------------------------------------------
# Pure helpers (fixtures and the independent checker reproduce these definitions)
# ---------------------------------------------------------------------------------------------------------------------


def _family_counts(v: np.ndarray, family: np.ndarray, n_families: int) -> tuple[np.ndarray, np.ndarray]:
    """Per element and family: how many members of the family lie strictly below it, and how many tie with it."""
    below = np.zeros((len(v), n_families))
    tied = np.zeros((len(v), n_families))
    for f in range(n_families):
        s = np.sort(v[family == f])
        lo, hi = np.searchsorted(s, v, "left"), np.searchsorted(s, v, "right")
        below[:, f], tied[:, f] = lo, hi - lo
    return below, tied


def weighted_spearman_draws(x: np.ndarray, y: np.ndarray, family: np.ndarray, multiplicity: np.ndarray,
                            chunk: int = 64) -> np.ndarray:
    """Spearman correlation of ``(x, y)`` for every row of family multiplicities, used as frequency weights.

    Each row is the Spearman correlation of the expanded sample (every element repeated by its family's multiplicity)
    with mid-ranks for ties: an element's mid-rank is the weighted count strictly below it plus half of (its weighted
    tie count + 1). Undefined (NaN) with fewer than two weighted elements or a constant rank vector.

    .. code-block:: python

        rho = weighted_spearman_draws(pred, ref, fam, base.multiplicity)   # (2008,)
    """
    x, y = np.asarray(x, np.float64), np.asarray(y, np.float64)
    family = np.asarray(family, np.int64)
    m = np.atleast_2d(np.asarray(multiplicity, np.float64))
    out = np.full(len(m), np.nan)
    if len(x) == 0:
        return out
    bx, tx = _family_counts(x, family, m.shape[1])
    by, ty = _family_counts(y, family, m.shape[1])
    for begin in range(0, len(m), chunk):
        mc = m[begin:begin + chunk]
        w = mc[:, family]                                   # (c, n) frequency weights
        rx = (bx @ mc.T + (tx @ mc.T + 1.0) / 2.0).T        # (c, n) expanded-sample mid-ranks
        ry = (by @ mc.T + (ty @ mc.T + 1.0) / 2.0).T
        total = w.sum(axis=1)
        with np.errstate(invalid="ignore", divide="ignore"):
            mx, my = (w * rx).sum(1) / total, (w * ry).sum(1) / total
            dx, dy = rx - mx[:, None], ry - my[:, None]
            cov = (w * dx * dy).sum(1)
            var = np.sqrt((w * dx * dx).sum(1) * (w * dy * dy).sum(1))
            rho = np.where((total > 1) & (var > 0), cov / np.where(var > 0, var, 1.0), np.nan)
        out[begin:begin + chunk] = rho
    return out


def paired_ci(d: np.ndarray, n_draws: int) -> tuple[float, float]:
    """95% percentile interval of a paired difference over resample rows ``1..n_draws`` (finite rows only).

    .. code-block:: python

        low, high = paired_ci(top - other, 2000)
    """
    tail = np.asarray(d, np.float64)[1:n_draws + 1]
    ok = tail[np.isfinite(tail)]
    if not len(ok):
        return float("nan"), float("nan")
    low, high = np.quantile(ok, [0.025, 0.975])
    return float(low), float(high)


def select_detector(candidates: Sequence[Mapping[str, Any]], irap: Mapping[str, np.ndarray], n_draws: int,
                    window: float, fallback: str = "H0/e050") -> dict[str, Any]:
    """The registered H* rule on candidates that carry their gate outcomes.

    Each candidate has ``id``, ``head``, ``budget``, ``complexity``, ``gates`` (name -> bool), ``irap`` (composite
    IR-AP point) and ``rp25`` (composite weighted recall at precision 0.25; NaN when unattainable). ``irap`` maps a
    candidate ID to its composite IR-AP draws (row 0 point, rows 1..n_draws resamples).

    Rule: among passing candidates, the top IR-AP; the tie set is the top and every passing candidate whose paired
    interval of (top - candidate) includes 0; inside it ``b`` is the highest rp25 (unattainable = -inf); keep the
    candidates within ``window`` of ``b`` (all of the tie set if every value is unattainable); the lowest complexity
    wins, then the shorter budget. Without a passing candidate the fallback (H0 e050) remains.

    .. code-block:: python

        record = select_detector(cands, irap_draws, 2000, 0.005)
    """
    passing = [c for c in candidates if all(c["gates"].values())]
    record: dict[str, Any] = {"passing": [c["id"] for c in passing],
                              "failing": {c["id"]: sorted(k for k, v in c["gates"].items() if not v)
                                          for c in candidates if not all(c["gates"].values())}}
    if not passing:
        return record | {"selected": fallback, "fallback": True, "top": None, "tie_set": [], "tie_contrasts": {},
                         "rp25_best": None, "kept": [], "reason": "no candidate passes every gate: H0 e050 remains"}
    order = sorted(passing, key=lambda c: (-c["irap"], c["complexity"], c["budget"]))
    top = order[0]
    contrasts, tie = {}, [top]
    for c in order[1:]:
        low, high = paired_ci(irap[top["id"]] - irap[c["id"]], n_draws)
        contrasts[c["id"]] = {"estimate": float(irap[top["id"]][0] - irap[c["id"]][0]), "low_95": low,
                              "high_95": high}
        if low <= 0 <= high:
            tie.append(c)

    def rp(c: Mapping[str, Any]) -> float:
        return float(c["rp25"]) if np.isfinite(c["rp25"]) else -math.inf

    best = max(rp(c) for c in tie)
    kept = tie if best == -math.inf else [c for c in tie if rp(c) >= best - window]
    winner = min(kept, key=lambda c: (c["complexity"], c["budget"]))
    reason = (f"top composite IR-AP {top['id']}; tie set {[c['id'] for c in tie]}; best rp25 "
              f"{'unattainable' if best == -math.inf else f'{best:.4f}'}; within {window} of it "
              f"{[c['id'] for c in kept]}; lowest complexity, then shorter budget: {winner['id']}")
    return record | {"selected": winner["id"], "fallback": False, "top": top["id"], "tie_set": [c["id"] for c in tie],
                     "tie_contrasts": contrasts, "rp25_best": None if best == -math.inf else best,
                     "kept": [c["id"] for c in kept], "reason": reason}


def select_strength(candidates: Sequence[Mapping[str, Any]], irap: Mapping[str, np.ndarray], n_draws: int,
                    window: float) -> dict[str, Any]:
    """The registered H_I rule: strength-eligible candidates (H2, H3, H3m at 20 and 50 epochs) that pass G1-G4 and
    the strength gates S1-S3, ranked by the H* rule restricted to them.

    Each candidate is as in :func:`select_detector` with ``strength_gates`` (S1, S2, S3 -> bool). Status:
    ``PROVISIONAL`` (selected), ``LIMITED`` (detector gates pass for some, strength gates for none) or
    ``NOT_ESTABLISHED`` (no strength head passes the detector gates).

    .. code-block:: python

        record = select_strength(strength_cands, irap_draws, 2000, 0.005)
    """
    detector_ok = [c for c in candidates if all(c["gates"].values())]
    both = [c for c in detector_ok if all(c["strength_gates"].values())]
    base = {"eligible": [c["id"] for c in candidates], "detector_passing": [c["id"] for c in detector_ok],
            "strength_passing": [c["id"] for c in both],
            "strength_failing": {c["id"]: sorted(k for k, v in c["strength_gates"].items() if not v)
                                 for c in detector_ok if not all(c["strength_gates"].values())}}
    if not detector_ok:
        return base | {"selected": None, "status": "NOT_ESTABLISHED",
                       "reason": "no strength-eligible head passes the detector gates G1-G4"}
    if not both:
        return base | {"selected": None, "status": "LIMITED",
                       "reason": "strength-eligible heads pass G1-G4, but none passes S1-S3"}
    ranked = select_detector(both, irap, n_draws, window)
    return base | {k: v for k, v in ranked.items() if k not in ("passing", "failing")} | {
        "status": "PROVISIONAL", "reason": "selected on open development (provisional): " + ranked["reason"]}


def strength_draws(pred: np.ndarray, ref: np.ndarray, family: np.ndarray, multiplicity: np.ndarray,
                   s_train: float, floor: float) -> dict[str, np.ndarray]:
    """Matched-strength errors for every row of family multiplicities (pooled over the matched references).

    ``pred`` and ``ref`` are predicted and reference strengths of the operating-point matches; errors are measured
    in ``log1p(I / s_train)``, in ``I`` and relative to ``I`` (references below ``floor`` excluded). The baseline is
    the constant predictor ``s_train``.

    .. code-block:: python

        d = strength_draws(pred, ref, fam, base.multiplicity, 25.0, 0.5)["log_mae_improvement"]
    """
    pred, ref = np.asarray(pred, np.float64), np.asarray(ref, np.float64)
    family = np.asarray(family, np.int64)
    n_f = np.atleast_2d(multiplicity).shape[1]
    lp, lr = np.log1p(pred / s_train), np.log1p(ref / s_train)

    def fam(v: np.ndarray, sel: np.ndarray | None = None) -> np.ndarray:
        keep = np.ones(len(v), bool) if sel is None else sel
        return np.bincount(family[keep], weights=v[keep], minlength=n_f)

    count = fam(np.ones(len(ref)))
    rel = ref >= floor
    out = {"log_mae": metrics.ratio_draws(fam(np.abs(lp - lr)), count, multiplicity),
           "baseline_log_mae": metrics.ratio_draws(fam(np.abs(np.log1p(1.0) - lr)), count, multiplicity),
           "mae_I": metrics.ratio_draws(fam(np.abs(pred - ref)), count, multiplicity),
           "relative_error": metrics.ratio_draws(fam(np.abs(pred - ref) / np.where(rel, ref, 1.0), rel),
                                                 fam(np.ones(len(ref)), rel), multiplicity),
           "spearman": weighted_spearman_draws(pred, ref, family, multiplicity)}
    out["log_mae_improvement"] = out["baseline_log_mae"] - out["log_mae"]
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Plan and job context
# ---------------------------------------------------------------------------------------------------------------------


def make_plan(cfg: Mapping[str, Any], run_id: str) -> dict[str, Any]:
    """The registered Stage 3A plan; its fingerprint binds every step receipt (identical resume only).

    .. code-block:: python

        plan = make_plan(cfg, "job_123")
    """
    st = {k: v for k, v in cfg["stage03a"].items() if k != "workers"}
    package = Path(dg.__file__).resolve().parents[1]
    code = {**_module_files(), **{n: sha256_file(package / n) for n in
                                  ("v3/readout.py", "v3/stage03a.py", "v3/fixtures03a.py", "v2/features.py",
                                   "probe.py", "detection.py", "probe_targets.py")}}
    return {"stage": STAGE, "run_id": run_id, "settings": st, "readout_version": ro.VERSION,
            "representation_version": rep.VERSION, "diagnostics_version": dg.VERSION,
            "metric_spec_sha256": fingerprint(metrics.specification(cfg["stage01"]["metrics"])),
            "physical_weights": cfg["stage01"]["physical_weights"], "code": code,
            "v2_config_sha256": cfg["paths"]["v2_config_sha256"],
            "resources": {"request": "1 A100 40 GB, 32 CPUs, 4 h (shared QOS)",
                          "estimate": ("inputs ~10-12 min; fits ~40-50 min (H3c/H3/H3m/IMG ~9-12 min each with "
                                       "audits); development loss ~5 min; predictions ~10 min; scoring ~40-50 min; "
                                       "summary, notebook and checker ~25-30 min: about 2.2-2.8 A100-h"),
                          "storage_estimate_GB": 3.0}}


@dataclass
class TrainData:
    """The 1,575 training frames on the device: IDs, per-block tokens, model inputs, targets and constants.

    .. code-block:: python

        td = training_data(job)
        td.tokens[2].shape   # [1575, 384, 16, 16]
    """

    ids: list[str]
    frames: pd.DataFrame
    tokens: dict[int, Any]
    images: Any
    batch: ro.Batch
    pos_weight: float
    s_train: float

    def inputs(self, head_id: str) -> Callable[[Any], tuple[Any, ...]]:
        """The head's inputs of the rows ``index``.

        .. code-block:: python

            x = td.inputs("H3m")(index)   # four token tensors
        """
        return head_inputs(head_id, self.tokens, self.images)


def head_inputs(head_id: str, tokens: Mapping[int, Any], images: Any) -> Callable[[Any], tuple[Any, ...]]:
    """A function of row indices (tensor or slice) returning the head's input tensors (H3c and H3 read block 2 four
    times, H3m blocks 2/5/8/11, IMG the model input).

    .. code-block:: python

        fn = head_inputs("H3", tokens, images)
        x = fn(slice(0, 64))
    """
    if head_id == "IMG":
        return lambda index: (images[index],)
    blocks = ro.INPUT_BLOCKS[head_id]
    return lambda index: tuple(tokens[b][index] for b in blocks)


@dataclass
class Job:
    """Everything a step needs: configuration, roots, the verified bases, settings, the pool and the inputs.

    .. code-block:: python

        job = Job(cfg, cfg["stage03a"], roots, out, identity, base, ms, s, pool, tags, files)
    """

    cfg: Mapping[str, Any]
    st: Mapping[str, Any]
    roots: V3Roots
    out: Path
    identity: str
    base: Base
    ms: scoring.Settings
    s: dg.DiagSettings
    pool: Any
    tags: dict[str, np.ndarray]
    files: dict[str, str] = field(default_factory=dict)
    approval: str | None = None
    run: Any = None
    inputs: Any = None
    source: Any = None
    encoder: Any = None
    train: TrainData | None = None
    cache: dict[str, Any] = field(default_factory=dict)
    model: str = "original"   # the archived encoder (Stage 3B runs the five Stage 1A encoders)

    def map(self, fn: Any, tasks: Sequence[Any], chunksize: int = 8) -> list[Any]:
        return self.pool.map(fn, tasks, chunksize=chunksize) if self.pool else [fn(t) for t in tasks]


# ---------------------------------------------------------------------------------------------------------------------
# Pinned identities
# ---------------------------------------------------------------------------------------------------------------------


def verify_freeze(st: Mapping[str, Any]) -> dict[str, Any]:
    """The sealed freeze r2: its SHA256SUMS digest, every listed file and the proposal digest.

    .. code-block:: python

        proposal = verify_freeze(cfg["stage03a"])
    """
    fz = st["freeze"]
    folder = Path(fz["folder"])
    require(sha256_file(folder / "SHA256SUMS") == fz["sha256sums_sha256"], "freeze r2 SHA256SUMS changed")
    sums = snapshot_sums(folder)
    for rel in sums:
        pinned(folder, rel, sums)
    require(sums.get("readout_proposal.json") == fz["proposal_sha256"], "freeze r2 proposal digest differs")
    proposal = read_json(folder / "readout_proposal.json")
    # The freeze is Stage 2C's revision r2; its stage_3a section is the registered Stage 3A design.
    require(proposal["revision"] == "r2" and proposal["stage"] == "2C" and "stage_3a" in proposal,
            "not the freeze r2 readout proposal")
    return proposal


def load_pins(cfg: Mapping[str, Any], base: Base) -> tuple[dict[str, np.ndarray], np.ndarray, dict[str, str]]:
    """The verified Stage 2A evidence tags (per condition, reference order) and Stage 2B's 16 training-defined
    sub-token offsets of H0, each file pinned by its snapshot's SHA256SUMS.

    .. code-block:: python

        tags, top16, files = load_pins(cfg, base)
    """
    from dinoexplora_pilot.v3.stage02b import load_tags

    st = cfg["stage03a"]
    _, tags, files = load_tags({"stage02b": {"stage02a": st["stage02a"]}}, base)
    b = st["stage02b"]
    snap = Path(b["snapshot"])
    require(sha256_file(snap / "SHA256SUMS") == b["sha256sums_sha256"], "verified Stage 2B snapshot changed")
    sums = snapshot_sums(snap)
    path = pinned(snap, b["train_offsets"], sums)
    files[str(path)] = sums[b["train_offsets"]]
    top = pd.read_csv(path).top16.to_numpy(bool)
    require(len(top) == rep.N_TOKENS and top.sum() == 16, "Stage 2B top-16 offsets malformed")
    return tags, np.flatnonzero(top), files


def absolute_edges(base: Base) -> np.ndarray:
    """V1's training ``I_G`` quartile edges, as Stage 1A recorded them (pinned ``intensity_bins.csv``).

    .. code-block:: python

        edges = absolute_edges(base)
    """
    path = pinned(base.snapshot, "intensity_bins.csv", snapshot_sums(base.snapshot))
    t = pd.read_csv(path)
    return np.asarray(json.loads(t.loc[t.stratification == "absolute_quartile", "edges"].iloc[0]), np.float64)


# ---------------------------------------------------------------------------------------------------------------------
# Step 1: inputs (training data, dense targets and their audit, the encoder and its tokens)
# ---------------------------------------------------------------------------------------------------------------------


def load_encoder(job: Job) -> Any:
    """The job's archived encoder (``job.model``), frozen and in eval mode, with its archived state digest.

    .. code-block:: python

        encoder = load_encoder(job)
    """
    from dinoexplora_pilot.probe import tensor_sha256
    from dinoexplora_pilot.v2 import stage05_probe

    spec = job.source["encoders"][job.model]
    encoder = stage05_probe.encoder_for(job.run, spec["encoder"])
    require(tensor_sha256(encoder) == spec["state"], f"unexpected {job.model} encoder state")
    require(not encoder.training and not any(p.requires_grad for p in encoder.parameters()),
            "the encoder must be frozen and in eval mode")
    return encoder


def encoder_state(job: Job) -> dict[str, Any]:
    """The encoder's state digest, mode and gradient flags (checked before and after every fit and pass).

    .. code-block:: python

        encoder_state(job)["ok"]
    """
    from dinoexplora_pilot.probe import tensor_sha256

    digest = tensor_sha256(job.encoder)
    frozen = not job.encoder.training and not any(p.requires_grad for p in job.encoder.parameters())
    return {"state_sha256": digest, "frozen_eval": bool(frozen),
            "ok": bool(frozen and digest == job.source["encoders"][job.model]["state"])}


def extract(job: Job, images: Any, blocks: Sequence[int] | None = None) -> dict[int, Any]:
    """Tokens of the registered blocks (V2 ``features.extract_layers``: batch, precision and order of 1A and 2B).

    .. code-block:: python

        tok = extract(job, job.inputs.conditions["clean"].images)   # {2: [525, 384, 16, 16], ...}
    """
    from dinoexplora_pilot.v2 import features

    blocks = [int(b) for b in (blocks or job.st["blocks"])]
    tokens, _ = features.extract_layers(job.encoder, images, blocks, job.run.s6.extraction_batch, job.run.device,
                                        job.run.precision)
    return tokens


def separation_bins(refs: np.ndarray, edges: Sequence[float]) -> np.ndarray:
    """Stage 2A nearest-reference separation bin labels (``none`` for a frame's only reference).

    .. code-block:: python

        separation_bins(np.array([[0.0, 0.0], [0.0, 6.5]]), [0, 6, 7, 1000])   # ['6-7', '6-7']
    """
    from scipy.spatial import cKDTree

    refs = np.asarray(refs, np.float64).reshape(-1, 2)
    if len(refs) < 2:
        return np.array(["none"] * len(refs), dtype=object)
    d = cKDTree(refs).query(refs, k=2)[0][:, 1]
    edges = np.asarray(edges, np.float64)
    i = np.clip(np.searchsorted(edges, d, side="right") - 1, 0, len(edges) - 2)
    return np.array([f"{edges[k]:g}-{edges[k + 1]:g}" for k in i], dtype=object)


def reference_audit(t: ro.DenseTarget, refs: np.ndarray, strength: np.ndarray, edges: Sequence[float]
                    ) -> pd.DataFrame:
    """One frame's per-reference assignment audit with its strata (separation bin, strength-rank quarter).

    .. code-block:: python

        rows = reference_audit(dense_target(refs, I, eligible, s_train), refs, I, edges)
    """
    n = len(refs)
    if n == 0:
        return pd.DataFrame()
    rank, count = metrics.within_frame_rank(np.asarray(strength, np.float64), np.zeros(n, np.int64))
    return pd.DataFrame({"separation_bin": separation_bins(refs, edges),
                         "rank_quarter": np.minimum(3, (4 * rank) // np.maximum(count, 1)).astype(np.int8),
                         "owned_pixels": t.reference["owned"], "contested_pixels": t.reference["owned_contested"],
                         "tied_pixels": t.reference["owned_tied"], "unowned": t.reference["owned"] == 0,
                         "anchor_collision": t.reference["anchor_collision"],
                         "anchor_ineligible": t.reference["anchor_ineligible"]})


def dense_targets(ids: Sequence[str], refs: Sequence[np.ndarray], strength: Sequence[np.ndarray],
                  eligible: Sequence[np.ndarray], positive: Sequence[np.ndarray], s_train: float, radius: float,
                  edges: Sequence[float], meta: pd.DataFrame, label: str
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame, int]:
    """Dense targets of a frame list: positive set S, offsets and strength targets, the per-reference audit and the
    number of pixels where S differs from V1's positive centre-target set (must be 0).

    .. code-block:: python

        s, off, strength, audit, mismatch = dense_targets(ids, refs, I, m, y > 0, s_train, 3.0, edges, meta, "train")
    """
    n = len(ids)
    s = np.zeros((n, 1, *ro.SHAPE), bool)
    off = np.zeros((n, 2, *ro.SHAPE), np.float32)
    target = np.zeros((n, 1, *ro.SHAPE), np.float32)
    parts, mismatch = [], 0
    for i in range(n):
        t = ro.dense_target(refs[i], strength[i], eligible[i], s_train, radius)
        s[i, 0], off[i], target[i, 0] = t.supervised, t.offset, t.strength
        mismatch += int(np.count_nonzero(t.supervised != (positive[i] & eligible[i])))
        a = reference_audit(t, refs[i], strength[i], edges)
        if len(a):
            parts.append(a.assign(set=label, frame=ids[i], family=meta.family[i], angle=int(meta.angle[i]),
                                  frame_contested=t.counts["contested_pixels"], frame_tied=t.counts["tied_pixels"]))
    return s, off, target, pd.concat(parts, ignore_index=True), mismatch


def target_audit_table(rows: pd.DataFrame) -> pd.DataFrame:
    """``target_audit.csv``: assignment counts by set, nominal angle, family, separation bin and strength-rank
    quarter (training frames supervise; clean development references are diagnostic).

    .. code-block:: python

        write_csv(out / "target_audit.csv", target_audit_table(rows), roots)
    """
    keys = ["set", "angle", "family", "separation_bin", "rank_quarter"]
    g = rows.groupby(keys, observed=True)
    out = g.agg(references=("owned_pixels", "size"), owned_pixels=("owned_pixels", "sum"),
                contested_pixels=("contested_pixels", "sum"), tie_broken_pixels=("tied_pixels", "sum"),
                unowned_references=("unowned", "sum"), anchor_collisions=("anchor_collision", "sum"),
                ineligible_anchors=("anchor_ineligible", "sum")).reset_index()
    return out.sort_values(keys).reset_index(drop=True)


def training_data(job: Job) -> tuple[TrainData, dict[str, Any], pd.DataFrame]:
    """The 1,575 training frames on the device (blocks 2/5/8/11, model inputs, V1 and dense targets), the clean
    development reference audit, and the identity rows against V2's feature cache.

    .. code-block:: python

        td, record, audit_rows = training_data(job)
    """
    import torch

    from dinoexplora_pilot.stage06 import target_tensors
    from dinoexplora_pilot.v3.fixtures03a import perfect_offsets

    run, st = job.run, job.st
    frames = run.frames["train"].reset_index(drop=True)
    ids = frames.frame_id.tolist()
    labels, targets = run.ctx.inputs.labels, run.ctx.inputs.targets
    edges = job.cfg["stage02"]["factors"]["nn_spacing_px"]
    radius = float(st["targets"]["support_px"])
    # s_train: median accepted A7 I_G of the training frames (float64, training labels only).
    s_train = float(np.median(np.concatenate([labels[f].peaks["I_G"].to_numpy(np.float64) for f in ids])))
    y, m = target_tensors(run.ctx.inputs, frames, run.device)
    refs = [labels[f].peaks[["row", "col"]].to_numpy(np.float64) for f in ids]
    strength = [labels[f].peaks["I_G"].to_numpy(np.float64) for f in ids]
    # Frozen fixture on real data: on the first training frame of each angle, a perfect offset map decodes every
    # anchor inside S to its reference within 1e-6 px with exact float32 storage, and reaches every reference.
    angles = frames.nominal_alpha_mrad.to_numpy()
    picks = [int(np.flatnonzero(angles == a)[0]) for a in sorted(set(angles.tolist()))][:3]
    real_offsets = [{"frame": ids[i], "references": len(refs[i]), **perfect_offsets(refs[i], targets[ids[i]][1])}
                    for i in picks]
    meta = pd.DataFrame({"family": frames.family_id.to_numpy(), "angle": frames.nominal_alpha_mrad.to_numpy()})
    s, off, target, audit_rows, mismatch = dense_targets(
        ids, refs, strength, [targets[f][1] for f in ids], [targets[f][0] > 0 for f in ids], s_train, radius, edges,
        meta, "train")
    dev = run.device
    batch = ro.Batch(y, m, torch.from_numpy(s).to(dev), torch.from_numpy(off).to(dev),
                     torch.from_numpy(target).to(dev))
    del s, off, target
    # Clean development references: the same assignment audit (diagnostic, never supervised).
    f = job.base.frames["clean"]
    r = job.base.references["clean"]
    dev_ids = f.logical_id.tolist()
    sl = split_frames(r.frame_index.to_numpy(), len(f))
    rc, ir = r[["row", "col"]].to_numpy(np.float64), r.I_ref.to_numpy(np.float64)
    dmeta = pd.DataFrame({"family": f.family_id.to_numpy(), "angle": f.nominal_alpha_mrad.to_numpy()})
    *_, dev_rows, dev_mismatch = dense_targets(
        dev_ids, [rc[x] for x in sl], [ir[x] for x in sl], [targets[i][1] for i in dev_ids],
        [targets[i][0] > 0 for i in dev_ids], s_train, radius, edges, dmeta, "development_clean")
    tokens = extract(job, run.images["train"])
    images = run.images["train"].to(dev)
    record = {"frames": len(ids), "order_sha256": fingerprint(ids), "s_train": s_train,
              "pos_weight": float(run.pos_weight), "S_pixels": int(batch.s.sum()),
              "B_pixels": int((batch.m.bool() & ~batch.s).sum()), "S_mismatch_train": mismatch,
              "S_mismatch_development": dev_mismatch, "references_train": int(sum(len(x) for x in refs)),
              "I_ref_floor": float(np.quantile(np.concatenate(strength), st["strength"][
                  "relative_error_floor_quantile"])),
              "perfect_offsets_real": real_offsets,
              "perfect_offsets_real_ok": len(real_offsets) == 3 and all(r["ok"] for r in real_offsets),
              "cache": cache_identity(job, ids, tokens)}
    td = TrainData(ids, frames, tokens, images, batch, float(run.pos_weight), s_train)
    return td, record, pd.concat([audit_rows, dev_rows], ignore_index=True)


def cache_identity(job: Job, ids: Sequence[str], tokens: Mapping[int, Any]) -> list[dict[str, Any]]:
    """Training tokens of every block against V2's feature cache (key, encoder, frame order, max |diff| and the
    number of bitwise-equal frames).

    .. code-block:: python

        rows = cache_identity(job, ids, tokens)
    """
    fc = job.st["feature_cache"]
    cache = Path(fc["path"])
    meta = read_json(cache / "meta.json")
    record = meta["record"]
    require(meta["cache_key"] == fc["key"], "V2 feature cache key differs")
    require(record["encoder"]["state_sha256"] == job.source["encoders"]["original"]["state"],
            "V2 cache holds another encoder state")
    require(record["frames"]["train"]["order_sha256"] == fingerprint(list(ids)), "V2 cache training order differs")
    files = {(f["split"], int(f["block"])): f for f in meta["files"]}
    rows = []
    for b in job.st["blocks"]:
        entry = files[("train", int(b))]
        require(sha256_file(cache / entry["file"]) == entry["sha256"], f"V2 cache block {b} file changed")
        v2 = np.load(cache / entry["file"], mmap_mode="r")
        mine = tokens[int(b)].cpu().numpy()
        diff = float(np.abs(mine - v2).max())
        bitwise = int(sum(np.array_equal(mine[i], v2[i]) for i in range(len(mine))))
        rows.append({"block": int(b), "max_abs_diff": diff, "bitwise_frames": bitwise, "frames": len(mine),
                     "ok": diff <= float(fc["max_abs_diff"])})
        del v2, mine
    return rows


def audit_batches(ids: Sequence[str], purpose: str, n_batches: int, frames: int) -> list[list[str]]:
    """The fixed training-only audit batches: the first ``n_batches x frames`` IDs of the keyed permutation
    ``stream_rng('order', 29, 0, purpose, 0)`` of the sorted training IDs, split in order.

    .. code-block:: python

        a, b = audit_batches(td.ids, "v3-stage03a-gradient-audit", 2, 32)
    """
    from dinoexplora_pilot.views import stream_rng

    s = sorted(ids)
    perm = stream_rng("order", 29, 0, purpose, 0).permutation(len(s))
    first = [s[i] for i in perm[:n_batches * frames]]
    return [first[k * frames:(k + 1) * frames] for k in range(n_batches)]


# ---------------------------------------------------------------------------------------------------------------------
# Step 2: fits (per-update records, per-epoch states, the training-only gradient audit)
# ---------------------------------------------------------------------------------------------------------------------


def state_path(out: Path, head_id: str, epoch: int) -> Path:
    """The saved head state after ``epoch`` epochs.

    .. code-block:: python

        state_path(out, "H3", 50)   # .../heads/H3/epoch_050.pt
    """
    return out / "heads" / head_id / f"epoch_{int(epoch):03d}.pt"


def load_state(job: Job, head_id: str, epoch: int, device: Any) -> Any:
    """A fitted head rebuilt from its start and its saved state; its digest must equal the fit record.

    .. code-block:: python

        head = load_state(job, "H3", 50, job.run.device)
    """
    import torch

    from dinoexplora_pilot.probe import tensor_sha256

    head = ro.start(head_id, int(job.cache["probe_seed"]))
    head.load_state_dict(torch.load(state_path(job.out, head_id, epoch), map_location="cpu", weights_only=True))
    expected = job.cache["fits"][head_id]["epoch_states"][str(int(epoch))]
    require(tensor_sha256(head) == expected, f"{head_id} epoch {epoch}: saved state differs from its fit record")
    return head.to(device).eval().requires_grad_(False)


def fit_head(job: Job, head_id: str) -> tuple[list[Path], dict[str, Any]]:
    """One fit to 50 epochs under V1's FreshFit recipe, with per-update records, per-epoch states and (audited heads)
    the gradient audit at the registered milestones.

    .. code-block:: python

        paths, record = fit_head(job, "H3")
    """
    import torch

    from dinoexplora_pilot.probe import probe_order, tensor_sha256

    run, td, st = job.run, job.train, job.st
    ga = st["gradient_audit"]
    epochs = max(int(b) for b in st["budgets_epochs"])
    folder = job.roots.guard(job.out / "heads" / head_id)
    folder.mkdir(parents=True, exist_ok=True)
    canonical = ro.start(head_id, run.s6.probe_seed)
    fit = ro.MultiFit(canonical, head_id, run.s6.optimizer, run.device)
    inputs = td.inputs(head_id)
    position = {f: i for i, f in enumerate(td.ids)}
    audited = head_id in ga["heads"]
    components = ("center",) if head_id == "H3c" else ro.LOSSES[head_id]
    coefficients = {"center": 1.0, **{k: float(v) for k, v in st["loss_coefficients"].items()}}
    milestones = [int(u) for u in ga["milestones"]]
    batches = [torch.tensor([position[f] for f in ids], device=run.device) for ids in job.cache["audit_ids"]]
    group_rows: list[dict[str, Any]] = []
    param_rows: list[dict[str, Any]] = []

    def audit(update: int) -> None:
        a = [ro.audit_gradients(fit.head, head_id, inputs(ix), td.batch.take(ix), td.pos_weight, components,
                                ga["groups"]) for ix in batches]
        for label, x in (("a", a[0]), ("b", a[1]), ("mean", ro.mean_audit(a[0], a[1]))):
            g, p = ro.audit_rows(head_id, update, label, x, coefficients)
            group_rows.extend(g)
            param_rows.extend(p)

    unused_start = ro.unused_rows(canonical) if head_id == "H3c" else {}
    encoder_before = encoder_state(job)
    rows, epoch_states, unused_equal = [], {}, {}
    update, started = 0, time.monotonic()
    for epoch in range(epochs):
        order = probe_order(td.ids, run.s6.order_seed, epoch)
        for begin in range(0, len(order), run.s6.batch):
            if audited and update in milestones:
                audit(update)
            ids = order[begin:begin + run.s6.batch]
            index = torch.tensor([position[f] for f in ids], device=run.device)
            t0 = time.perf_counter()
            record = fit.step(inputs(index), td.batch.take(index), td.pos_weight)
            if run.device.type == "cuda":
                torch.cuda.synchronize(run.device)
            row = {"epoch": epoch, "update": update, "batch_size": len(ids), "batch_sha256": fingerprint(ids),
                   **record, "seconds": time.perf_counter() - t0, "state_sha256": tensor_sha256(fit.head)}
            if head_id in ("H0", "H1", "H2"):
                row["center_sha256"] = tensor_sha256(fit.head.center)
            if head_id in ("H1", "H2"):
                row["offset_sha256"] = tensor_sha256(fit.head.offset)
            rows.append(row)
            update += 1
        # Per-epoch states feed the development loss after the gate, and the 20/50-epoch readings.
        head = fit.head
        torch.save({k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
                   job.roots.guard(state_path(job.out, head_id, epoch + 1)))
        epoch_states[str(epoch + 1)] = tensor_sha256(head)
        if head_id == "H3c" and epoch + 1 in [int(b) for b in st["budgets_epochs"]]:
            now = ro.unused_rows(head)
            unused_equal[str(epoch + 1)] = all(torch.equal(now[k], unused_start[k]) for k in now)
        log(f"{head_id}: epoch {epoch + 1}/{epochs}, mean loss "
            f"{np.mean([r['loss'] for r in rows if r['epoch'] == epoch]):.5f}")
    if audited and update in milestones:
        audit(update)
    history = pd.DataFrame(rows)
    paths = [*(state_path(job.out, head_id, e) for e in range(1, epochs + 1))]
    write_csv(folder / "history.csv", history, job.roots)
    paths.append(folder / "history.csv")
    if audited:
        write_csv(folder / "audit_groups.csv", pd.DataFrame(group_rows), job.roots)
        write_csv(folder / "audit_parameters.csv", pd.DataFrame(param_rows), job.roots)
        paths += [folder / "audit_groups.csv", folder / "audit_parameters.csv"]
    budgets = {str(int(b)): int(b) * len(range(0, len(td.ids), run.s6.batch)) for b in st["budgets_epochs"]}
    fit_record = {
        "head": head_id, "parameters": ro.parameter_count(canonical), "initial_state": tensor_sha256(canonical),
        "initial_center": tensor_sha256(canonical.center) if head_id in ("H0", "H1", "H2") else "",
        "updates": update, "epoch_states": epoch_states,
        "batch_order": {b: fingerprint(history.batch_sha256.iloc[:n].tolist()) for b, n in budgets.items()},
        "updates_at": budgets, "seconds": time.monotonic() - started, "unused_rows_unchanged": unused_equal,
        "finite": bool(np.isfinite(history.select_dtypes("number").to_numpy(np.float64)).all()),
        "encoder_before": encoder_before, "encoder_after": encoder_state(job), "valid": True, "error": ""}
    write_json(folder / "fit.json", fit_record, job.roots)
    paths.append(folder / "fit.json")
    return paths, fit_record


def h0_parity(job: Job, fit: Mapping[str, Any]) -> list[dict[str, Any]]:
    """H0's fit against the V1 head-study anchors: start, 20- and 50-epoch states and batch orders, and the archived
    per-update history (batch, state, loss, eligible pixels, gradient norm) of the physical-transfer fit.

    .. code-block:: python

        rows = h0_parity(job, job.cache["fits"]["H0"])
    """
    anchors = job.st["h0_parity"]
    history = pd.read_csv(job.out / "heads" / "H0" / "history.csv")
    rows = [{"check": "H0 start equals V1 canonical_head", "expected": anchors["initial_state"],
             "observed": fit["initial_center"], "ok": fit["initial_center"] == anchors["initial_state"]}]
    for b in BUDGETS:
        a = anchors[epoch_label(b)]
        n = int(a["updates"])
        state = history.center_sha256.iloc[n - 1]
        rows.append({"check": f"H0 {epoch_label(b)} state", "expected": a["head_state"], "observed": state,
                     "ok": state == a["head_state"]})
        order = fingerprint(history.batch_sha256.iloc[:n].tolist())
        rows.append({"check": f"H0 {epoch_label(b)} batch order ({n} updates)", "expected": a["batch_order"],
                     "observed": order, "ok": order == a["batch_order"]})
    archived = pd.read_csv(anchors["fit_history"])
    same = len(archived) == len(history)
    detail = {}
    for col, mine in (("batch_sha256", "batch_sha256"), ("state_sha256", "center_sha256"), ("loss", "loss"),
                      ("eligible_pixels", "eligible_pixels"), ("grad_norm", "grad_norm")):
        eq = same and bool((archived[col].to_numpy() == history[mine].to_numpy()).all())
        detail[col] = eq
        rows.append({"check": f"H0 per-update {col} equals the archived physical-transfer history",
                     "expected": f"{len(archived)} updates", "observed": "equal" if eq else "differs", "ok": eq})
    return rows


def fit_steps(job: Job) -> dict[str, dict[str, Any]]:
    """Run (or reuse) every fit; a non-finite loss or gradient makes the head invalid (gate G1), never the job.

    .. code-block:: python

        fits = fit_steps(job)
    """
    fits = {}
    for head_id in job.st["heads"]:
        step = f"fit_{head_id}"
        done = step_done(job.out, step, job.identity)
        if done is None:
            try:
                paths, record = fit_head(job, head_id)
            except FloatingPointError as error:
                from dinoexplora_pilot.probe import tensor_sha256

                require(head_id != "H0", f"H0 fit failed: {error}")
                record = {"head": head_id, "valid": False, "error": str(error), "epoch_states": {},
                          "initial_state": tensor_sha256(ro.start(head_id, job.run.s6.probe_seed))}
                write_json(job.out / "heads" / head_id / "fit.json", record, job.roots)
                paths = [job.out / "heads" / head_id / "fit.json"]
            seal_step(job.out, step, job.identity, paths, job.roots, {"record": record})
            done = step_done(job.out, step, job.identity)
        fits[head_id] = done["record"]
    return fits


# ---------------------------------------------------------------------------------------------------------------------
# Step 3: the imbalance gate (training-only evidence)
# ---------------------------------------------------------------------------------------------------------------------


def imbalance_gate(job: Job) -> tuple[dict[str, Any], pd.DataFrame]:
    """The registered audit flags and the gate decision: PROCEED, PROCEED_APPROVED (Iman's text recorded) or HOLD.

    .. code-block:: python

        gate, audit = imbalance_gate(job)
    """
    ga = job.st["gradient_audit"]
    parts = [pd.read_csv(job.out / "heads" / h / "audit_groups.csv", keep_default_na=False,
                         na_values=[""]) for h in ga["heads"]
             if job.cache["fits"][h].get("valid") and (job.out / "heads" / h / "audit_groups.csv").exists()]
    audit = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    audit["other"] = audit["other"].astype(object).fillna("")
    flags = ro.imbalance_flags(audit.to_dict("records"), [int(u) for u in ga["milestones"]],
                               float(ga["high_ratio"]), float(ga["low_ratio"]), float(ga["inactive_loss_ratio"]),
                               int(ga["from_update"]))
    severe = [f for f in flags if f["raised"] and f["flag"] in ("high", "low") and f["head"] in ("H3", "H3m", "IMG")]
    invalid = sorted(h for h, r in job.cache["fits"].items() if not r.get("valid"))
    decision = "PROCEED" if not severe else "PROCEED_APPROVED" if job.approval else "HOLD"
    gate = {"decision": decision, "severe": severe, "flags": flags, "invalid_fits": invalid,
            "nonfinite_heads": sorted(f["head"] for f in flags if f["flag"] == "nonfinite" and f["raised"]),
            "approval": job.approval if severe else None,
            "approval_ignored": bool(job.approval and not severe),
            "rule": "severe imbalance (high or low for H3, H3m or IMG) holds the job before any development "
                    "quantity; Iman approves a sealed correction or finishing the registered run",
            "written_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    return gate, audit


# ---------------------------------------------------------------------------------------------------------------------
# Step 4: development loss after every epoch (recorded, never used to stop or choose)
# ---------------------------------------------------------------------------------------------------------------------


def dev_loss_pass(job: Job) -> list[Path]:
    """Pooled clean-development loss of every component after every epoch, from the saved states; with the training
    loss per epoch from the fit histories, as ``learning_curves.csv``.

    .. code-block:: python

        paths = dev_loss_pass(job)
    """
    import torch

    from dinoexplora_pilot.probe import head_scope

    run, st, td = job.run, job.st, job.train
    f = job.base.frames["clean"]
    r = job.base.references["clean"]
    ids = f.logical_id.tolist()
    targets = run.ctx.inputs.targets
    sl = split_frames(r.frame_index.to_numpy(), len(f))
    rc, ir = r[["row", "col"]].to_numpy(np.float64), r.I_ref.to_numpy(np.float64)
    dmeta = pd.DataFrame({"family": f.family_id.to_numpy(), "angle": f.nominal_alpha_mrad.to_numpy()})
    s, off, target, _, _ = dense_targets(
        ids, [rc[x] for x in sl], [ir[x] for x in sl], [targets[i][1] for i in ids], [targets[i][0] > 0 for i in ids],
        td.s_train, float(st["targets"]["support_px"]), job.cfg["stage02"]["factors"]["nn_spacing_px"], dmeta, "dev")
    y, m = run.targets["validation"]
    dev = run.device
    batch = ro.Batch(y, m, torch.from_numpy(s).to(dev), torch.from_numpy(off).to(dev), torch.from_numpy(target).to(dev))
    images = job.inputs.conditions["clean"].images
    tokens = extract(job, images)
    rows = []
    epochs = max(int(b) for b in st["budgets_epochs"])
    for head_id in job.cache["valid_heads"]:
        inputs = head_inputs(head_id, tokens, images)
        comps = ro.LOSSES[head_id]
        for epoch in range(1, epochs + 1):
            head = load_state(job, head_id, epoch, dev)
            sums = {c: [0.0, 0] for c in ro.COMPONENTS}
            with torch.no_grad(), head_scope(dev.type):
                for begin in range(0, len(ids), run.s6.batch):
                    index = slice(begin, min(len(ids), begin + run.s6.batch))
                    out = head(*(x.to(dev) for x in inputs(index)))
                    losses = ro.component_losses(out, batch.take(index), td.pos_weight, comps)
                    for c, (value, count) in losses.items():
                        sums[c][0] += float(value) * max(count, 1)
                        sums[c][1] += count
            for c, (total, count) in sums.items():
                if c in comps and count:
                    rows.append({"head": head_id, "epoch": epoch, "split": "development_clean", "component": c,
                                 "loss": total / count, "count": count})
        history = pd.read_csv(job.out / "heads" / head_id / "history.csv")
        for c in ("loss", *[f"loss_{k}" for k in comps]):
            if c in history:
                per = history.groupby("epoch")[c].mean()
                rows += [{"head": head_id, "epoch": int(e) + 1, "split": "train_mean_of_updates",
                          "component": "total" if c == "loss" else c.removeprefix("loss_"), "loss": float(v),
                          "count": int((history.epoch == e).sum())} for e, v in per.items()]
        log(f"development loss: {head_id} done")
    del tokens
    torch.cuda.empty_cache()
    path = job.out / "learning_curves.csv"
    write_csv(path, pd.DataFrame(rows).sort_values(["head", "split", "component", "epoch"]), job.roots)
    return [path]


# ---------------------------------------------------------------------------------------------------------------------
# Step 5: predictions (decoded candidates, mean training maps, H0-SA)
# ---------------------------------------------------------------------------------------------------------------------

DECODED_COLUMNS = ("anchor_row", "anchor_col", "score", "row", "col", "strength")


def _decode_worker(task: tuple[np.ndarray, float, np.ndarray | None, np.ndarray | None, float]
                   ) -> dict[str, np.ndarray]:
    """Worker: one frame's decoded candidates (anchors, scores, refined float32 coordinates, strength)."""
    center, alpha, offset, strength, s_train = task
    return ro.decode(center, _mask(float(alpha)), offset, strength, s_train)


def _support_worker(task: tuple[np.ndarray, np.ndarray, float, tuple[tuple[int, int], ...]]
                    ) -> tuple[np.ndarray, np.ndarray]:
    """Worker: H0-SA and its unshifted H0 baseline decoded on the frame's common support."""
    from dinoexplora_pilot.detection import candidates

    avg, base, alpha, shifts = task
    support = ro.support_2d(_mask(float(alpha)), shifts)
    return candidates(avg, support), candidates(base, support)


def decoded_table(decoded: Sequence[Mapping[str, np.ndarray]]) -> pd.DataFrame:
    """Per-frame decoded candidates as one table: ``frame_index``, ``rank``, int16 anchors, float32 score, refined
    row/col and strength (the V3 coordinate schema).

    .. code-block:: python

        write_parquet(path, decoded_table([ro.decode(c, mask) for c in maps]), roots)
    """
    sizes = [len(d["score"]) for d in decoded]
    cols = {k: np.concatenate([np.asarray(d[k]) for d in decoded]) if sum(sizes) else np.empty(0, np.float32)
            for k in DECODED_COLUMNS}
    return pd.DataFrame({"frame_index": np.repeat(np.arange(len(decoded)), sizes).astype(np.int16),
                         "rank": np.concatenate([np.arange(s) for s in sizes]).astype(np.int32) if sum(sizes)
                         else np.empty(0, np.int32), **cols})


def decoded_lists(path: Path | str, n: int) -> list[dict[str, np.ndarray]]:
    """A saved decoded table split per frame (columns as stored).

    .. code-block:: python

        dec = decoded_lists(out / "candidates/H3/e050/clean.parquet", 525)
        dec[0]["row"]
    """
    t = pd.read_parquet(path).sort_values(["frame_index", "rank"], kind="stable")
    arrays = {k: t[k].to_numpy() for k in DECODED_COLUMNS}
    return [{k: v[s] for k, v in arrays.items()} for s in split_frames(t.frame_index.to_numpy(), n)]


def _map_digest(a: np.ndarray | None) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest() if a is not None else ""


def predict_maps(job: Job, head: Any, head_id: str, inputs: Callable[[Any], tuple[Any, ...]], n: int
                 ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Centre sigmoid, offset and strength maps of ``n`` frames (float32, CPU) in V1's head scope and batch layout.

    .. code-block:: python

        center, offset, strength = predict_maps(job, head, "H3", head_inputs("H3", tok, images), 525)
    """
    dev = job.run.device
    center = np.empty((n, *ro.SHAPE), np.float32)
    offset = np.empty((n, 2, *ro.SHAPE), np.float32) if head_id in ro.OFFSET_HEADS else None
    strength = np.empty((n, *ro.SHAPE), np.float32) if head_id in ro.STRENGTH_HEADS else None
    for begin, c, o, s in ro.predict(head, lambda a, b: tuple(x.to(dev) for x in inputs(slice(a, b))), n,
                                     job.run.s6.batch, dev):
        center[begin:begin + len(c)] = c
        if offset is not None:
            offset[begin:begin + len(c)] = o
        if strength is not None:
            strength[begin:begin + len(c)] = s
    return center, offset, strength


def same_decoded(a: pd.DataFrame, b: pd.DataFrame, columns: Sequence[str]) -> bool:
    """Two decoded tables are equal bitwise on ``columns`` (and in their frame/rank layout).

    .. code-block:: python

        same_decoded(h1, h2, DECODED_COLUMNS[:5])
    """
    return len(a) == len(b) and all(np.array_equal(a[c].to_numpy(), b[c].to_numpy())
                                    for c in ("frame_index", "rank", *columns))


def mean_map_table(job: Job, head: Any, head_id: str) -> pd.DataFrame:
    """The head's mean training centre map (and mean offset maps) per (nominal angle, depth) cell, decoded once per
    effective geometry of the clean development frames with the same rule.

    .. code-block:: python

        t = mean_map_table(job, head, "H3")
    """
    td = job.train
    cells = td.frames.groupby(["nominal_alpha_mrad", "depth_A"]).indices
    cell_of = np.empty(len(td.ids), np.int64)
    keys = sorted(cells)
    for k, key in enumerate(keys):
        require(len(cells[key]) == 21, f"training cell {key} holds {len(cells[key])} frames")
        cell_of[cells[key]] = k
    center_sum = np.zeros((len(keys), *ro.SHAPE))
    offset_sum = np.zeros((len(keys), 2, *ro.SHAPE)) if head_id in ro.OFFSET_HEADS else None
    inputs = td.inputs(head_id)
    dev = job.run.device
    for begin, c, o, _ in ro.predict(head, lambda a, b: tuple(x.to(dev) for x in inputs(slice(a, b))),
                                     len(td.ids), job.run.s6.batch, dev):
        for j in range(len(c)):
            center_sum[cell_of[begin + j]] += c[j]
            if offset_sum is not None:
                offset_sum[cell_of[begin + j]] += o[j]
    lookup = {key: k for k, key in enumerate(keys)}
    f = job.base.frames["clean"]
    parts = []
    for a, d, e in sorted({(int(a), int(d), float(e)) for a, d, e in
                           zip(f.nominal_alpha_mrad, f.depth_A, f.semiangle_effective_mrad, strict=True)}):
        k = lookup[(a, d)]
        mc = (center_sum[k] / 21).astype(np.float32)
        mo = (offset_sum[k] / 21).astype(np.float32) if offset_sum is not None else None
        dec = ro.decode(mc, _mask(e), mo, None, job.train.s_train)
        parts.append(pd.DataFrame({"nominal_alpha_mrad": a, "depth_A": d, "alpha_eff_mrad": e,
                                   "rank": np.arange(len(dec["score"]), dtype=np.int32),
                                   **{c: dec[c] for c in DECODED_COLUMNS}}))
    return pd.concat(parts, ignore_index=True)


def predict_pass(job: Job) -> tuple[list[Path], dict[str, Any]]:
    """Every valid head at 20 and 50 epochs on the six conditions (decoded tables), its mean training maps, and
    H0-SA on the clean frames; with the 1A replay parity, the branch identities and the finiteness counts.

    .. code-block:: python

        paths, record = predict_pass(job)
    """
    import torch

    from dinoexplora_pilot.v3.stage02b import candidate_table, shift_fill

    run, st, base = job.run, job.st, job.base
    dev = run.device
    heads = job.cache["valid_heads"]
    s_train = job.train.s_train
    folder = job.roots.guard(job.out / "candidates")
    paths: list[Path] = []
    rows, parity, identity = [], [], []
    before = encoder_state(job)
    h0_clean = None
    ids = base.frames["clean"].logical_id.tolist()
    for cond in st["conditions"]:
        f = base.frames[cond]
        n = len(f)
        alphas = f.semiangle_effective_mrad.to_numpy(np.float64)
        images = job.inputs.conditions[cond].images
        tokens = extract(job, images)
        tables: dict[tuple[str, int], pd.DataFrame] = {}
        digests: dict[tuple[str, int], dict[str, str]] = {}
        for head_id in heads:
            for b in BUDGETS:
                head = load_state(job, head_id, b, dev)
                center, offset, strength = predict_maps(job, head, head_id, head_inputs(head_id, tokens, images), n)
                if head_id == "H0" and b == max(BUDGETS) and cond == "clean":
                    h0_clean = center.copy()
                digests[(head_id, b)] = {"center": _map_digest(center), "offset": _map_digest(offset),
                                         "strength": _map_digest(strength)}
                decoded = job.map(_decode_worker, [(center[i], float(alphas[i]),
                                                    None if offset is None else offset[i],
                                                    None if strength is None else strength[i], s_train)
                                                   for i in range(n)])
                table = decoded_table(decoded)
                path = job.roots.guard(folder / head_id / epoch_label(b) / f"{cond}.parquet")
                path.parent.mkdir(parents=True, exist_ok=True)
                write_parquet(path, table, job.roots)
                paths.append(path)
                tables[(head_id, b)] = table
                rows.append({"head": head_id, "budget": b, "condition": cond, "candidates": len(table),
                             "primary": int((table.score >= job.ms.threshold).sum()),
                             "nonfinite_center": int((~np.isfinite(center)).sum()),
                             "nonfinite_offset": int((~np.isfinite(offset)).sum()) if offset is not None else 0,
                             "nonfinite_strength": int((~np.isfinite(strength)).sum()) if strength is not None else 0,
                             **{f"{k}_sha256": v for k, v in digests[(head_id, b)].items()}})
                del center, offset, strength, decoded
                if head_id == "H0" and b == max(BUDGETS):
                    snap = base.snapshot / "evidence" / "original" / cond / "candidates.parquet"
                    t1a, slices = load_candidates(snap, ids)
                    exp = found_arrays(t1a, slices)
                    mine = [np.column_stack([d["anchor_row"], d["anchor_col"], d["score"]]).astype(np.float64)
                            for d in decoded_lists(path, n)]
                    equal = sum(len(a) == len(e) and np.array_equal(a[:, :2], e[:, :2])
                                and np.array_equal(a[:, 2].astype(np.float32), e[:, 2].astype(np.float32))
                                for a, e in zip(mine, exp, strict=True))
                    parity.append({"check": f"H0 e050 candidates equal Stage 1A ({cond})", "condition": cond,
                                   "frames_equal": int(equal), "frames": n, "ok": equal == n})
            log(f"predictions: {cond} {head_id} done")
        for b in BUDGETS:
            if ("H1", b) in tables:
                identity.append({"check": f"H1 centre map equals H0 ({cond}, {epoch_label(b)})",
                                 "ok": digests[("H1", b)]["center"] == digests[("H0", b)]["center"]})
                identity.append({"check": f"H1 anchors and scores equal H0 ({cond}, {epoch_label(b)})",
                                 "ok": same_decoded(tables[("H1", b)], tables[("H0", b)],
                                                    ("anchor_row", "anchor_col", "score"))})
            if ("H2", b) in tables:
                identity.append({"check": f"H2 centre map equals H0 ({cond}, {epoch_label(b)})",
                                 "ok": digests[("H2", b)]["center"] == digests[("H0", b)]["center"]})
                identity.append({"check": f"H2 offset map equals H1 ({cond}, {epoch_label(b)})",
                                 "ok": digests[("H2", b)]["offset"] == digests[("H1", b)]["offset"]})
                identity.append({"check": f"H2 decoded candidates equal H1 ({cond}, {epoch_label(b)})",
                                 "ok": same_decoded(tables[("H2", b)], tables[("H1", b)],
                                                    ("anchor_row", "anchor_col", "score", "row", "col"))})
        del tokens, tables
        torch.cuda.empty_cache()

    # Mean training maps of every head and budget (content controls, anchors and refined).
    for head_id in heads:
        for b in BUDGETS:
            head = load_state(job, head_id, b, dev)
            path = job.roots.guard(folder / head_id / epoch_label(b) / "mean_map.parquet")
            write_parquet(path, mean_map_table(job, head, head_id), job.roots)
            paths.append(path)
        log(f"mean training maps: {head_id} done")

    # H0-SA: H0 e050 under padded input shifts, maps moved back and averaged on the common support.
    f = base.frames["clean"]
    alphas = f.semiangle_effective_mrad.to_numpy(np.float64)
    images = job.inputs.conditions["clean"].images
    shifts = [(int(r), int(c)) for r, c in st["h0_sa"]["shifts"]]
    nonzero = tuple(s for s in shifts if s != (0, 0))
    require(len(shifts) == len(nonzero) + 1, "H0-SA shifts must include (0, 0) once")
    head = load_state(job, "H0", max(BUDGETS), dev)
    fill = shift_fill()
    total = h0_clean.astype(np.float64)
    for dr, dc in nonzero:
        x = images
        if dr:
            x = rep.shift_tensor(x, dr, 0, fill)
        if dc:
            x = rep.shift_tensor(x, dc, 1, fill)
        tok = extract(job, x, [2])
        maps, _, _ = predict_maps(job, head, "H0", head_inputs("H0", tok, None), len(f))
        total += np.stack([ro.unshift_2d(m, dr, dc) for m in maps])
        del tok, maps, x
    avg = (total / len(shifts)).astype(np.float32)
    found = job.map(_support_worker, [(avg[i], h0_clean[i], float(alphas[i]), nonzero) for i in range(len(f))])
    sa = job.roots.guard(folder / "H0-SA")
    sa.mkdir(parents=True, exist_ok=True)
    write_parquet(sa / "avg.parquet", candidate_table([a for a, _ in found]), job.roots)
    write_parquet(sa / "base.parquet", candidate_table([b for _, b in found]), job.roots)
    paths += [sa / "avg.parquet", sa / "base.parquet"]
    after = encoder_state(job)
    record = {"maps": rows, "parity": parity, "identity": identity, "encoder_before": before, "encoder_after": after}
    return paths, record


# ---------------------------------------------------------------------------------------------------------------------
# Step 6: scoring workers (forked; read only saved evidence and pinned snapshots)
# ---------------------------------------------------------------------------------------------------------------------

AINT_PROTOCOLS = ("ordered_q005", "ordered_px2")
AUDIT_FLAGS = ("duplicate", "close", "out_of_bounds", "out_of_mask")


def score_calibration(score: np.ndarray, tp: np.ndarray, bins: int = 10) -> list[dict[str, Any]]:
    """Centre-score calibration: candidates, ranked-px2 TP fraction and mean score per equal-width score bin.

    .. code-block:: python

        rows = score_calibration(events.score, events.ref_px2 >= 0)
    """
    score, tp = np.asarray(score, np.float64), np.asarray(tp, bool)
    b = np.clip((score * bins).astype(np.int64), 0, bins - 1)
    return [{"bin": k, "low": k / bins, "high": (k + 1) / bins, "candidates": int((b == k).sum()),
             "tp_fraction": float(tp[b == k].mean()) if (b == k).any() else float("nan"),
             "mean_score": float(score[b == k].mean()) if (b == k).any() else float("nan")} for k in range(bins)]


def strength_stats(sdec: Sequence[Mapping[str, np.ndarray]], matches: Sequence[scoring.FrameMatches],
                   ref_strength: Sequence[np.ndarray], family: np.ndarray, multiplicity: np.ndarray,
                   s_train: float, floor: float, bins: int = 10) -> dict[str, Any]:
    """The strength endpoint of one source on one partition: matched-error draws, TP/FP strengths, missing and zero
    predictions, calibration by predicted-strength decile and the A_int components (distance-ordered matches at
    0.05 1/A, and at 2 px separately; per frame, family macro and pooled).

    .. code-block:: python

        st = strength_stats(dec_h2, matches, I_by_frame, fam, base.multiplicity, s_train, floor)
    """
    pred, ref, rfam, tp_s, fp_s = [], [], [], [], []
    missing = zero = 0
    aint = {p: {"pred": [], "pm": [], "ref": [], "rm": []} for p in AINT_PROTOCOLS}
    for i, m in enumerate(matches):
        s = np.asarray(sdec[i]["strength"], np.float64)[:m.n_primary]
        missing += int((~np.isfinite(s)).sum())
        zero += int((s == 0).sum())
        s = np.where(np.isfinite(s), s, 0.0)
        p, r = (np.asarray(x, np.int64) for x in m.operating["op_px2"][:2])
        pred.append(s[p])
        ref.append(ref_strength[i][r])
        rfam.append(np.full(len(p), family[i]))
        tp = np.zeros(m.n_primary, bool)
        tp[p] = True
        tp_s.append(s[tp])
        fp_s.append(s[~tp])
        for proto, acc in aint.items():
            pp, rr = (np.asarray(x, np.int64) for x in m.operating[proto][:2])
            pm = np.zeros(m.n_primary, bool)
            pm[pp] = True
            rm = np.zeros(len(ref_strength[i]), bool)
            rm[rr] = True
            for k, v in (("pred", s), ("pm", pm), ("ref", ref_strength[i]), ("rm", rm)):
                acc[k].append(v)
    pred_a, ref_a, fam_a = np.concatenate(pred), np.concatenate(ref), np.concatenate(rfam)
    tp_a, fp_a = np.concatenate(tp_s), np.concatenate(fp_s)
    draws = strength_draws(pred_a, ref_a, fam_a, multiplicity, s_train, floor)
    point: dict[str, Any] = {
        "matched": len(pred_a), "tp_count": len(tp_a), "fp_count": len(fp_a), "frames": len(matches),
        "fp_per_frame": len(fp_a) / max(len(matches), 1),
        "median_tp": float(np.median(tp_a)) if len(tp_a) else float("nan"),
        "median_fp": float(np.median(fp_a)) if len(fp_a) else float("nan"),
        "share_tp_above_s_train": float((tp_a > s_train).mean()) if len(tp_a) else float("nan"),
        "share_fp_above_s_train": float((fp_a > s_train).mean()) if len(fp_a) else float("nan"),
        "relative_excluded": int((ref_a < floor).sum()), "missing_strength": missing, "zero_strength": zero}
    point["tp_minus_fp"] = point["median_tp"] - point["median_fp"]
    for proto, acc in aint.items():
        per_frame = [metrics.intensity_accuracy(acc["pred"][i], acc["pm"][i], acc["ref"][i], acc["rm"][i])["a_int"]
                     for i in range(len(matches))]
        pooled = metrics.intensity_accuracy(*(np.concatenate(acc[k]) for k in ("pred", "pm", "ref", "rm")))
        fam_values = []
        for f in np.unique(family):
            idx = np.flatnonzero(family == f)
            fam_values.append(metrics.intensity_accuracy(*(np.concatenate([acc[k][i] for i in idx])
                                                           for k in ("pred", "pm", "ref", "rm")))["a_int"])
        point |= {f"{k}_{proto}_pooled": pooled[k] for k in ("tp_int", "fp_int", "fn_int", "a_int")}
        point[f"a_int_{proto}_frame_mean"] = float(np.nanmean(per_frame)) if np.isfinite(per_frame).any() else \
            float("nan")
        point[f"a_int_{proto}_family_macro"] = float(np.nanmean(fam_values)) if np.isfinite(fam_values).any() else \
            float("nan")
    calibration = []
    if len(pred_a):
        edges = np.quantile(pred_a, np.linspace(0, 1, bins + 1))
        b = np.clip(np.searchsorted(edges, pred_a, side="right") - 1, 0, bins - 1)
        for k in range(bins):
            sel = b == k
            calibration.append({"decile": k, "low": float(edges[k]), "high": float(edges[k + 1]),
                                "matched": int(sel.sum()),
                                "mean_predicted": float(pred_a[sel].mean()) if sel.any() else float("nan"),
                                "mean_reference": float(ref_a[sel].mean()) if sel.any() else float("nan"),
                                "median_predicted": float(np.median(pred_a[sel])) if sel.any() else float("nan"),
                                "median_reference": float(np.median(ref_a[sel])) if sel.any() else float("nan")})
    return {"draws": draws, "point": point, "calibration": calibration}


def collision_audit(dec: Sequence[Mapping[str, np.ndarray]], matches: Sequence[scoring.FrameMatches],
                    refs: Sequence[np.ndarray], alphas: np.ndarray, tolerance: float) -> dict[str, Any]:
    """The frozen decoding policy's audit of one offset-head partition: flagged primary candidates (exact float32
    duplicates, new close pairs, out of bounds, out of mask) with their TP/FP counts at op_px2 and ranked px2, the
    references matched at the anchor but not after refinement (and the reverse), and the denominators.

    .. code-block:: python

        a = collision_audit(dec, matches, refs_by_frame, alphas, 2.0)
    """
    from dinoexplora_pilot.detection import match_centers

    out: dict[str, Any] = {"frames": len(matches), "candidates": 0, "primary": 0,
                           "references": int(sum(len(r) for r in refs)), "duplicate_pairs_primary": 0,
                           "close_pairs_primary": 0, "duplicate_pairs_all": 0, "refs_anchor_only": 0,
                           "refs_refined_only": 0}
    for flag in AUDIT_FLAGS:
        out |= {f"{flag}_{k}": 0 for k in ("flagged", "tp_op", "fp_op", "tp_ranked", "fp_ranked")}
    for i, m in enumerate(matches):
        n = m.n_primary
        out["candidates"] += len(m.found)
        out["primary"] += n
        a = ro.decode_audit(dec[i], _mask(float(alphas[i])), n)
        tp_op = np.zeros(n, bool)
        tp_op[np.asarray(m.operating["op_px2"][0], np.int64)] = True
        tp_rk = np.asarray(m.ranked["px2"][0], np.int64)[:n] >= 0
        for flag in AUDIT_FLAGS:
            sel = np.asarray(a[flag], bool)
            for k, v in (("flagged", sel), ("tp_op", sel & tp_op), ("fp_op", sel & ~tp_op),
                         ("tp_ranked", sel & tp_rk), ("fp_ranked", sel & ~tp_rk)):
                out[f"{flag}_{k}"] += int(v.sum())
        out["duplicate_pairs_primary"] += int(a["duplicate_pairs"])
        out["close_pairs_primary"] += int(a["close_pairs"])
        if len(m.found):
            pts = np.column_stack([np.asarray(dec[i]["row"]), np.asarray(dec[i]["col"])])
            _, counts = np.unique(pts, axis=0, return_counts=True)
            out["duplicate_pairs_all"] += int((counts * (counts - 1) // 2).sum())
        anchors = np.column_stack([dec[i]["anchor_row"], dec[i]["anchor_col"]]).astype(np.float64)[:n]
        at_anchor = set(np.asarray(match_centers(anchors, refs[i], tolerance)[1], np.int64).tolist())
        refined = set(np.asarray(m.operating["op_px2"][1], np.int64).tolist())
        out["refs_anchor_only"] += len(at_anchor - refined)
        out["refs_refined_only"] += len(refined - at_anchor)
    return out


def grid_counts(dec: Sequence[Mapping[str, np.ndarray]], matches: Sequence[scoring.FrameMatches]
                ) -> dict[str, np.ndarray]:
    """16 x 16 sub-token offset counts of primary candidates (anchors; rounded refined coordinates), all and TP.

    .. code-block:: python

        g = grid_counts(dec, matches)["anchor_primary"]   # (256,)
    """
    out = {k: np.zeros(rep.N_TOKENS, np.int64) for k in ("anchor_primary", "refined_primary", "anchor_tp",
                                                          "refined_tp")}
    for d, m in zip(dec, matches, strict=True):
        n = m.n_primary
        tp = np.zeros(n, bool)
        tp[np.asarray(m.operating["op_px2"][0], np.int64)] = True
        anchor = rep.offset_ids(np.column_stack([d["anchor_row"][:n], d["anchor_col"][:n]]))
        refined = rep.offset_ids(np.rint(np.column_stack([d["row"][:n], d["col"][:n]]).astype(np.float64)))
        for k, o, sel in (("anchor_primary", anchor, None), ("refined_primary", refined, None),
                          ("anchor_tp", anchor, tp), ("refined_tp", refined, tp)):
            out[k] += np.bincount(o if sel is None else o[sel], minlength=rep.N_TOKENS)
    return out


def _full(task: Mapping[str, Any]) -> dict[str, Any]:
    """Worker: one full Stage 1 partition of a decoded head (every metric, the light angle strata from the same
    matches, score calibration, the strength endpoint of its strength sources, the decode audit and grid counts).
    """
    ms: scoring.Settings = task["ms"]
    frames = task["frames"]
    n = len(frames)
    refs = pd.read_parquet(task["references"])
    rf = refs.frame_index.to_numpy(np.int64)
    sl = split_frames(rf, n)
    rc, strength = refs[["row", "col"]].to_numpy(np.float64), refs.I_ref.to_numpy(np.float64)
    dec = decoded_lists(task["candidates"], n)
    matches = []
    for i, row in enumerate(frames.itertuples(index=False)):
        cal = scoring.Calibration(float(row.q0_row), float(row.q0_col), float(row.q_step_inv_A),
                                  float(row.q_step_inv_A))
        matches.append(scoring.match_frame(ro.decoded_found(dec[i], task["refined"]), rc[sl[i]], cal, ms))
    part = scoring.assemble(frames, refs, matches)
    res = scoring.partition_metrics(part, task["n_families"], task["weights"], ms, task["edges"])
    fam = frames.family_index.to_numpy(np.int64)
    ang = frames.nominal_alpha_mrad.to_numpy(np.int64)
    per_frame = [(m.found[:, 2], np.asarray(m.ranked["px2"][0], np.int64), m.n_primary,
                  np.asarray(m.operating["op_px2"][1], np.int64)) for m in matches]
    scored = dg.assemble_matches(fam, ang, rf, strength, per_frame)
    ev = part.events
    out: dict[str, Any] = {
        "key": task["key"], "point": res.point, "draws": res.draws, "families": res.families, "strata": res.strata,
        "curve": res.curve, "localization": pd.concat([res.localization.assign(kind="matched_error"),
                                                       res.sweep.assign(kind="sweep")], ignore_index=True),
        "light": angle_draws(scored, task["n_families"], task["multiplicity"], task["angles"]),
        "events": pd.DataFrame({"frame_index": ev.frame_index.to_numpy(np.int16),
                                "rank": ev["rank"].to_numpy(np.int32), "primary": ev.primary.to_numpy(bool),
                                "ref_px2": ev.ref_px2.to_numpy(np.int32), "dist_px2": ev.dist_px2.to_numpy(np.float32),
                                "ref_q005": ev.ref_q005.to_numpy(np.int32),
                                "dist_q005": ev.dist_q005.to_numpy(np.float32)}),
        "matches": pd.concat([t.assign(protocol=p) for p, t in part.operating.items()], ignore_index=True)
        .astype({"protocol": "category"}),
        "score_calibration": score_calibration(ev.score.to_numpy(), ev.ref_px2.to_numpy() >= 0)}
    ref_frames = [strength[s] for s in sl]
    out["strength"] = {}
    for src, path in task["strength"].items():
        sdec = dec if Path(path) == Path(task["candidates"]) else decoded_lists(path, n)
        out["strength"][src] = strength_stats(sdec, matches, ref_frames, fam, task["multiplicity"],
                                              task["s_train"], task["floor"])
    if task["refined"]:
        out["audit"] = collision_audit(dec, matches, [rc[s] for s in sl],
                                       frames.semiangle_effective_mrad.to_numpy(np.float64), ms.tolerance_px)
    if task["grid"]:
        out["grid"] = grid_counts(dec, matches)
    return out


def _light(task: Mapping[str, Any]) -> dict[str, Any]:
    """Worker: light key metrics (all frames and each angle) of one candidate source on its references, with recall
    by Stage 2A evidence tag when tags are given."""
    from dinoexplora_pilot.v3.stage02b import _found_lists

    s: dg.DiagSettings = task["settings"]
    fa = task["frames"]
    n = len(fa["family"])
    refs = pd.read_parquet(task["references"], columns=["frame_index", "row", "col", "I_ref"])
    keep = np.asarray(task["keep"], bool) if task.get("keep") is not None else np.ones(len(refs), bool)
    refs = refs[keep].reset_index(drop=True)
    rf = refs.frame_index.to_numpy(np.int64)
    rc = refs[["row", "col"]].to_numpy(np.float64)
    ref_i = [rc[x] for x in split_frames(rf, n)]
    kind = task["kind"]
    if kind == "mean":
        t = pd.read_parquet(task["source"])
        lists = {(int(a), int(d), float(e)): ro.decoded_found(g.sort_values("rank"), task["refined"])
                 for (a, d, e), g in t.groupby(["nominal_alpha_mrad", "depth_A", "alpha_eff_mrad"])}
        found = [lists[(int(fa["angle"][i]), int(fa["depth"][i]), float(fa["alpha"][i]))] for i in range(n)]
    elif kind == "table":
        found = _found_lists(task["source"], n)
    else:
        found = [ro.decoded_found(d, task["refined"]) for d in decoded_lists(task["source"], n)]
        if kind == "wrong":
            found = [found[j] for j in task["donor_index"]]
    per_frame = [(f[:, 2], *dg.light_match(f, ref_i[i], s.tolerance_px, s.threshold)) for i, f in enumerate(found)]
    scored = dg.assemble_matches(fa["family"], fa["angle"], rf, refs.I_ref.to_numpy(np.float64), per_frame)
    out: dict[str, Any] = {"label": task["label"], "draws": angle_draws(scored, task["n_families"],
                                                                         task["multiplicity"], task["angles"])}
    if task.get("tags") is not None:
        tag = np.asarray(task["tags"])[keep]
        fam_ref, ang_ref = fa["family"][rf], fa["angle"][rf]
        rows = []
        for t in ("all", *dg.TAGS):
            sel = np.ones(len(tag), bool) if t == "all" else tag == dg.TAGS.index(t)
            for a in ("all", *task["angles"]):
                m = sel & (np.ones(len(tag), bool) if a == "all" else ang_ref == int(a))
                rows.append({"tag": t, "angle": str(a),
                             "refs": np.bincount(fam_ref[m], minlength=task["n_families"]).tolist(),
                             "hits": np.bincount(fam_ref[m & scored.op_matched], minlength=task["n_families"]
                                                 ).tolist()})
        out["tag_counts"] = rows
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Step 6: scoring pass
# ---------------------------------------------------------------------------------------------------------------------


def cand_path(out: Path, head_id: str, budget: int, cond: str) -> Path:
    """A decoded candidate table.

    .. code-block:: python

        cand_path(out, "H3", 50, "clean")
    """
    return out / "candidates" / head_id / epoch_label(budget) / f"{cond}.parquet"


def full_key(head_id: str, budget: int, cond: str) -> str:
    """The receipt step name of one full partition.

    .. code-block:: python

        full_key("H3", 50, "clean")   # 'full__H3__e050__clean'
    """
    return f"full__{head_id}__{epoch_label(budget)}__{cond}"


def full_tasks(job: Job) -> list[dict[str, Any]]:
    """Every full partition of the decoded mode (FULL_HEADS x budgets x conditions) not yet sealed.

    .. code-block:: python

        tasks = full_tasks(job)
    """
    base, st = job.base, job.st
    valid = job.cache["valid_heads"]
    common = {"ms": job.ms, "n_families": len(base.families), "weights": base.weights,
              "multiplicity": base.multiplicity, "edges": job.cache["edges"], "angles": [int(a) for a in st["angles"]],
              "s_train": job.cache["inputs"]["s_train"], "floor": job.cache["inputs"]["I_ref_floor"]}
    tasks = []
    for head_id in FULL_HEADS:
        if head_id not in valid:
            continue
        for b in BUDGETS:
            for cond in st["conditions"]:
                key = full_key(head_id, b, cond)
                if step_done(job.out, key, job.identity):
                    continue
                f = base.frames[cond]
                tasks.append({**common, "key": key, "frames": f.assign(dq_row=f.q_step_inv_A, dq_col=f.q_step_inv_A),
                              "references": base.snapshot / "evidence" / "references" / f"{cond}.parquet",
                              "candidates": cand_path(job.out, head_id, b, cond),
                              "refined": head_id in ro.OFFSET_HEADS, "grid": cond == "clean",
                              "strength": {s: cand_path(job.out, s, b, cond) for s in STRENGTH_SOURCES.get(head_id, ())
                                           if s in valid}})
    return tasks


def save_full(job: Job, r: Mapping[str, Any]) -> None:
    """Write one full partition's evidence and seal its receipt.

    .. code-block:: python

        save_full(job, _full(task))
    """
    _, head_id, e, cond = r["key"].split("__")
    folder = job.roots.guard(job.out / "partitions" / head_id / e / cond)
    folder.mkdir(parents=True, exist_ok=True)
    write_json(folder / "metrics.json", r["point"], job.roots)
    np.savez(job.roots.guard(folder / "draws.npz"), **r["draws"])
    np.savez(job.roots.guard(folder / "light.npz"), **{f"{a}|{k}": v for a, d in r["light"].items()
                                                         for k, v in d.items()})
    write_csv(folder / "families.csv", r["families"], job.roots)
    write_csv(folder / "strata.csv", r["strata"], job.roots)
    write_csv(folder / "curve.csv", r["curve"], job.roots)
    write_csv(folder / "localization.csv", r["localization"], job.roots)
    write_parquet(folder / "events.parquet", r["events"], job.roots)
    write_parquet(folder / "matches.parquet", r["matches"], job.roots)
    extras: dict[str, Any] = {"score_calibration": r["score_calibration"], "audit": r.get("audit"),
                              "grid": {k: v.tolist() for k, v in r.get("grid", {}).items()}, "strength": {}}
    names = ["metrics.json", "draws.npz", "light.npz", "families.csv", "strata.csv", "curve.csv", "localization.csv",
             "events.parquet", "matches.parquet"]
    for src, s in r["strength"].items():
        np.savez(job.roots.guard(folder / f"strength_{src}.npz"), **s["draws"])
        names.append(f"strength_{src}.npz")
        extras["strength"][src] = {"point": s["point"], "calibration": s["calibration"]}
    write_json(folder / "extras.json", extras, job.roots)
    names.append("extras.json")
    seal_step(job.out, r["key"], job.identity, [folder / n for n in names], job.roots)


def light_tasks(job: Job) -> list[dict[str, Any]]:
    """Every light task: integer-anchor sources of every centre map on all conditions, the clean content controls
    (wrong frame, mean map; anchors and refined) and H0-SA with its baseline on the common support.

    .. code-block:: python

        tasks = light_tasks(job)
    """
    base, st = job.base, job.st
    valid = job.cache["valid_heads"]
    common = {"settings": job.s, "multiplicity": base.multiplicity, "n_families": len(base.families),
              "angles": [int(a) for a in st["angles"]], "donor_index": base.donor_index}
    clean = base.frames["clean"]
    ref_clean = base.snapshot / "evidence" / "references" / "clean.parquet"
    tasks = []
    for head_id in ANCHOR_HEADS:
        if head_id not in valid:
            continue
        for b in BUDGETS:
            e = epoch_label(b)
            # Integer anchors of offset heads on every condition (decoded full partitions cover the others).
            if head_id in ro.OFFSET_HEADS:
                for cond in st["conditions"]:
                    tasks.append({**common, "kind": "own", "label": f"own__{head_id}__{e}__anchor__{cond}",
                                  "source": cand_path(job.out, head_id, b, cond), "refined": False,
                                  "frames": frame_arrays(base.frames[cond]),
                                  "references": base.snapshot / "evidence" / "references" / f"{cond}.parquet",
                                  "tags": job.tags[cond] if cond == "clean" else None})
            else:
                tasks.append({**common, "kind": "own", "label": f"own__{head_id}__{e}__anchor__clean",
                              "source": cand_path(job.out, head_id, b, "clean"), "refined": False,
                              "frames": frame_arrays(clean), "references": ref_clean, "tags": job.tags["clean"]})
            for kind, source in (("wrong", cand_path(job.out, head_id, b, "clean")),
                                 ("mean", job.out / "candidates" / head_id / e / "mean_map.parquet")):
                tasks.append({**common, "kind": kind, "label": f"{kind}__{head_id}__{e}__anchor__clean",
                              "source": source, "refined": False, "frames": frame_arrays(clean),
                              "references": ref_clean, "tags": job.tags["clean"] if kind == "wrong" else None})
    for head_id in ("H1", "H3", "H3m", "IMG"):
        if head_id not in valid:
            continue
        for b in BUDGETS:
            e = epoch_label(b)
            for kind, source in (("wrong", cand_path(job.out, head_id, b, "clean")),
                                 ("mean", job.out / "candidates" / head_id / e / "mean_map.parquet")):
                tasks.append({**common, "kind": kind, "label": f"{kind}__{head_id}__{e}__refined__clean",
                              "source": source, "refined": True, "frames": frame_arrays(clean),
                              "references": ref_clean, "tags": None})
    keep = job.cache["sa_keep"]
    for label, name in (("sa__H0-SA__e050__avg__clean", "avg"), ("sa__H0__e050__base__clean", "base")):
        tasks.append({**common, "kind": "table", "label": label, "source": job.out / "candidates" / "H0-SA" /
                      f"{name}.parquet", "refined": False, "frames": frame_arrays(clean), "references": ref_clean,
                      "keep": keep, "tags": None})
    return tasks


def sa_keep(job: Job) -> np.ndarray:
    """Clean references whose nearest pixel lies on their frame's H0-SA common support.

    .. code-block:: python

        keep = sa_keep(job)
    """
    f = job.base.frames["clean"]
    refs = job.base.references["clean"]
    shifts = tuple((int(r), int(c)) for r, c in job.st["h0_sa"]["shifts"] if (int(r), int(c)) != (0, 0))
    rc = refs[["row", "col"]].to_numpy(np.float64)
    keep = np.zeros(len(refs), bool)
    alphas = f.semiangle_effective_mrad.to_numpy(np.float64)
    supports: dict[float, np.ndarray] = {}
    for i, sl in enumerate(split_frames(refs.frame_index.to_numpy(), len(f))):
        a = float(alphas[i])
        if a not in supports:
            supports[a] = ro.support_2d(_mask(a), shifts)
        keep[sl] = rep.in_support(rc[sl], supports[a])
    return keep


def scoring_pass(job: Job) -> None:
    """The full partitions (one receipt each, resumable) and the light tasks (one receipt).

    .. code-block:: python

        scoring_pass(job)
    """
    tasks = full_tasks(job)
    log(f"scoring: {len(tasks)} full partitions to run")
    started = time.monotonic()
    results = job.pool.imap_unordered(_full, tasks) if job.pool else map(_full, tasks)
    for k, r in enumerate(results, 1):
        save_full(job, r)
        log(f"scoring: {r['key']} sealed ({k}/{len(tasks)}, {(time.monotonic() - started) / 60:.1f} min)")
    if step_done(job.out, "light", job.identity):
        return
    tasks = light_tasks(job)
    log(f"scoring: {len(tasks)} light tasks")
    folder = job.roots.guard(job.out / "scoring")
    folder.mkdir(parents=True, exist_ok=True)
    paths, tag_rows = [], []
    results = job.pool.imap_unordered(_light, tasks) if job.pool else map(_light, tasks)
    for r in results:
        path = job.roots.guard(folder / f"{r['label']}.npz")
        np.savez(path, **{f"{a}|{k}": v for a, d in r["draws"].items() for k, v in d.items()})
        paths.append(path)
        tag_rows += [{"label": r["label"], **row} for row in r.get("tag_counts", [])]
    tags = pd.DataFrame(tag_rows)
    tags["refs"] = tags.refs.map(json.dumps)
    tags["hits"] = tags.hits.map(json.dumps)
    write_csv(folder / "tag_counts.csv", tags.sort_values(["label", "tag", "angle"]), job.roots)
    seal_step(job.out, "light", job.identity, [*paths, folder / "tag_counts.csv"], job.roots)


# ---------------------------------------------------------------------------------------------------------------------
# Step 7: summary tables, gates and selections
# ---------------------------------------------------------------------------------------------------------------------

CONTRASTS = (("H3c - H0", "H3c", "H0", ("decoded",), "new centre-only spatial architecture (integer coordinates)"),
             ("H3 - H3c", "H3", "H3c", ("anchor", "decoded"),
              "anchor: auxiliary supervision on the centre maps; decoded: adds the offset refinement"),
             ("H3m - H3", "H3m", "H3", ("decoded", "anchor"), "multi-layer inputs at fixed capacity and start"),
             ("H1 - H0", "H1", "H0", ("decoded",), "offset refinement only (H1's centre map equals H0's)"),
             ("H2 - H1", "H2", "H1", ("decoded",), "strength availability only: identically 0 (checked)"),
             ("H3 - H2", "H3", "H2", ("decoded",), "complete readout design, not an isolated trunk effect"),
             ("H3m - H2", "H3m", "H2", ("decoded",), "complete readout design"),
             ("H3 - IMG", "H3", "IMG", ("decoded", "anchor"),
              "token vs measurement input at an identical body (diagnostic)"))


@dataclass
class Evidence:
    """Every saved draw: full partitions (metric -> draws and family rows), their light angle strata, the light
    tasks, the strength draws and the per-partition extras.

    .. code-block:: python

        ev = load_evidence(job)
        ev.decoded("H3", 50, COMPOSITE, "ap_px2")
    """

    weights: Mapping[str, float]
    n_draws: int
    full: dict[tuple[str, int, str], dict[str, np.ndarray]]
    flight: dict[tuple[str, int, str], dict[str, dict[str, np.ndarray]]]
    light: dict[str, dict[str, dict[str, np.ndarray]]]
    strength: dict[tuple[str, int, str], dict[str, np.ndarray]]
    extras: dict[tuple[str, int, str], dict[str, Any]]
    median_px: dict[tuple[str, int, str], float]

    def _composite(self, get: Callable[[str], np.ndarray], cond: str) -> np.ndarray:
        return sum(w * get(c) for c, w in self.weights.items()) if cond == COMPOSITE else get(cond)

    def decoded(self, head: str, budget: int, cond: str, metric: str) -> np.ndarray:
        """Full-partition draws of the decoded mode (H2 reads H1's partition: identical candidates)."""
        h = "H1" if head == "H2" else head
        return self._composite(lambda c: self.full[(h, budget, c)][metric], cond)

    def decoded_light(self, head: str, budget: int, cond: str, angle: str, metric: str) -> np.ndarray:
        """Light key metrics of the decoded mode by angle, from the full partitions' matches."""
        h = "H1" if head == "H2" else head
        return self._composite(lambda c: self.flight[(h, budget, c)][angle][metric], cond)

    def anchor(self, head: str, budget: int, cond: str, angle: str, metric: str) -> np.ndarray:
        """Light key metrics of the integer-anchor mode (H1 and H2 read H0's: identical centre maps)."""
        if head in ("H0", "H1", "H2", "H3c"):
            src = "H0" if head != "H3c" else "H3c"
            return self._composite(lambda c: self.flight[(src, budget, c)][angle][metric], cond)
        e = epoch_label(budget)
        return self._composite(lambda c: self.light[f"own__{head}__{e}__anchor__{c}"][angle][metric], cond)

    def strength_of(self, src: str, budget: int, cond: str, metric: str) -> np.ndarray:
        """Strength-endpoint draws of a strength source."""
        return self._composite(lambda c: self.strength[(src, budget, c)][metric], cond)

    def median(self, head: str, budget: int, cond: str) -> float:
        """Median matched error at 2 px (decoded, op_px2); the composite is the weighted mean of the conditions."""
        h = "H1" if head == "H2" else head
        if cond == COMPOSITE:
            return float(sum(w * self.median_px[(h, budget, c)] for c, w in self.weights.items()))
        return self.median_px[(h, budget, cond)]


def _npz(path: Path) -> dict[str, dict[str, np.ndarray]]:
    out: dict[str, dict[str, np.ndarray]] = {}
    with np.load(path) as z:
        for key in z.files:
            a, metric = key.split("|", 1)
            out.setdefault(a, {})[metric] = z[key]
    return out


def load_evidence(job: Job) -> Evidence:
    """Read every sealed partition and light task of this job.

    .. code-block:: python

        ev = load_evidence(job)
    """
    valid = job.cache["valid_heads"]
    full, flight, strength, extras, median = {}, {}, {}, {}, {}
    for head_id in FULL_HEADS:
        if head_id not in valid:
            continue
        for b in BUDGETS:
            for cond in job.st["conditions"]:
                folder = job.out / "partitions" / head_id / epoch_label(b) / cond
                fam = pd.read_csv(folder / "families.csv")
                with np.load(folder / "draws.npz") as z:
                    full[(head_id, b, cond)] = {k: np.r_[z[k], fam[k].to_numpy(np.float64)] for k in z.files}
                flight[(head_id, b, cond)] = _npz(folder / "light.npz")
                extras[(head_id, b, cond)] = read_json(folder / "extras.json")
                for src in extras[(head_id, b, cond)]["strength"]:
                    with np.load(folder / f"strength_{src}.npz") as z:
                        strength[(src, b, cond)] = {k: z[k] for k in z.files}
                loc = pd.read_csv(folder / "localization.csv")
                row = loc[(loc.kind == "matched_error") & (loc.protocol == "op_px2") & (loc.unit == "px")]
                median[(head_id, b, cond)] = float(row["median"].iloc[0])
    light = {p.stem: _npz(p) for p in sorted((job.out / "scoring").glob("*.npz"))}
    return Evidence(job.cfg["stage01"]["physical_weights"], job.base.weights.shape[0] - 1, full, flight, light,
                    strength, extras, median)


def _row(d: np.ndarray, n_draws: int, **keys: Any) -> dict[str, Any]:
    return {**keys, **interval(np.asarray(d, np.float64), n_draws)}


def score_table(job: Job, ev: Evidence) -> pd.DataFrame:
    """``scores.csv``: every head, budget and mode; six conditions and the composite; all angles and each angle.

    .. code-block:: python

        scores = score_table(job, ev)
    """
    rows = []
    conds = [*job.st["conditions"], COMPOSITE]
    angles = [str(a) for a in job.st["angles"]]
    for head_id in job.cache["valid_heads"]:
        for b in BUDGETS:
            for cond in conds:
                keys = sorted(ev.full[("H1" if head_id == "H2" else head_id, b, job.st["conditions"][0])])
                for metric in keys:
                    rows.append(_row(ev.decoded(head_id, b, cond, metric), ev.n_draws, head=head_id, budget=b,
                                     mode="decoded", condition=cond, angle="all", metric=metric))
                for a in angles:
                    for metric in LIGHT_KEYS:
                        rows.append(_row(ev.decoded_light(head_id, b, cond, a, metric), ev.n_draws, head=head_id,
                                         budget=b, mode="decoded", condition=cond, angle=a, metric=metric))
                for a in ["all", *angles]:
                    for metric in LIGHT_KEYS:
                        rows.append(_row(ev.anchor(head_id, b, cond, a, metric), ev.n_draws, head=head_id,
                                         budget=b, mode="anchor", condition=cond, angle=a, metric=metric))
    t = pd.DataFrame(rows)
    return t.drop(columns=["families_positive", "interval_vs_zero"])


def contrast_table(job: Job, ev: Evidence) -> pd.DataFrame:
    """``contrasts.csv``: every registered paired contrast (same budget, frames, references and draws), the H0-SA
    shift response, and every candidate against H0 e050 (G3 and the selection record).

    .. code-block:: python

        contrasts = contrast_table(job, ev)
    """
    valid = set(job.cache["valid_heads"])
    conds = [*job.st["conditions"], COMPOSITE]
    angles = [str(a) for a in job.st["angles"]]
    rows = []
    for name, a, b_, modes, reading in CONTRASTS:
        if not {a, b_} <= valid:
            continue
        for b in BUDGETS:
            for mode in modes:
                for cond in conds:
                    if mode == "decoded":
                        for metric in DECODED_METRICS:
                            d = ev.decoded(a, b, cond, metric) - ev.decoded(b_, b, cond, metric)
                            rows.append(_row(d, ev.n_draws, contrast=name, mode=mode, budget=b, condition=cond,
                                             angle="all", metric=metric, reading=reading))
                        for ang in angles:
                            for metric in LIGHT_KEYS:
                                d = ev.decoded_light(a, b, cond, ang, metric) - ev.decoded_light(b_, b, cond, ang,
                                                                                               metric)
                                rows.append(_row(d, ev.n_draws, contrast=name, mode=mode, budget=b, condition=cond,
                                                 angle=ang, metric=metric, reading=reading))
                    else:
                        for ang in ["all", *angles]:
                            for metric in LIGHT_KEYS:
                                d = ev.anchor(a, b, cond, ang, metric) - ev.anchor(b_, b, cond, ang, metric)
                                rows.append(_row(d, ev.n_draws, contrast=name, mode=mode, budget=b, condition=cond,
                                                 angle=ang, metric=metric, reading=reading))
    sa, base = ev.light["sa__H0-SA__e050__avg__clean"], ev.light["sa__H0__e050__base__clean"]
    for ang in ["all", *angles]:
        for metric in LIGHT_KEYS:
            rows.append(_row(sa[ang][metric] - base[ang][metric], ev.n_draws, contrast="H0-SA - H0", mode="anchor",
                             budget=50, condition="clean", angle=ang, metric=metric,
                             reading="grid-phase sensitivity on the common support"))
    for head_id in ro.SELECTABLE:
        if head_id not in valid:
            continue
        for b in BUDGETS:
            for cond in conds:
                for metric in ("ap_px2", "irap_px2__frame_balanced__linear",
                               "recall_at_p0.25_px2__frame_balanced__linear"):
                    d = ev.decoded(head_id, b, cond, metric) - ev.decoded("H0", 50, cond, metric)
                    rows.append(_row(d, ev.n_draws, contrast=f"{head_id}/{epoch_label(b)} - H0/e050",
                                     mode="decoded", budget=b, condition=cond, angle="all", metric=metric,
                                     reading="candidate against the baseline (selection, G3)"))
    return pd.DataFrame(rows)


def margin_sources(ev: Evidence, head_id: str, budget: int, mode: str, angle: str, metric: str
                   ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Own, wrong-frame and mean-map draws of one head on clean frames (anchor mode: integer anchors of the head's
    centre map; refined mode: decoded coordinates, the donor's own refined candidates and the mean offset maps).

    .. code-block:: python

        own, wrong, mean = margin_sources(ev, "H3", 50, "anchor", "4", "irap_px2")
    """
    e = epoch_label(budget)
    if mode == "anchor":
        src = "H0" if head_id in ("H1", "H2") else head_id
        own = ev.anchor(head_id, budget, "clean", angle, metric)
    else:
        src = "H1" if head_id == "H2" else head_id
        own = ev.decoded_light(head_id, budget, "clean", angle, metric)
    return (own, ev.light[f"wrong__{src}__{e}__{mode}__clean"][angle][metric],
            ev.light[f"mean__{src}__{e}__{mode}__clean"][angle][metric])


def margin_table(job: Job, ev: Evidence) -> pd.DataFrame:
    """``content_margins.csv``: own minus wrong frame, minus mean map and minus their per-draw maximum, by head,
    budget, mode, angle and metric (clean frames).

    .. code-block:: python

        margins = margin_table(job, ev)
    """
    rows = []
    for head_id in job.cache["valid_heads"]:
        modes = ("anchor", "refined") if head_id in ro.OFFSET_HEADS else ("anchor",)
        for b in BUDGETS:
            for mode in modes:
                for ang in ["all", *[str(a) for a in job.st["angles"]]]:
                    for metric in MARGIN_KEYS:
                        own, wrong, mean = margin_sources(ev, head_id, b, mode, ang, metric)
                        values = {"own": float(own[0]), "wrong_frame": float(wrong[0]), "mean_map": float(mean[0])}
                        for control, other in (("wrong_frame", wrong), ("mean_map", mean),
                                               ("max", np.fmax(wrong, mean))):
                            rows.append(_row(own - other, ev.n_draws, head=head_id, budget=b, mode=mode, angle=ang,
                                             metric=metric, control=control, **values))
    return pd.DataFrame(rows)


def strength_table(job: Job, ev: Evidence) -> pd.DataFrame:
    """``strength_scores.csv``: matched-strength draws (with the constant ``s_train`` baseline), TP/FP strengths,
    missing and zero predictions and the A_int components of every strength source, condition and the composite.

    .. code-block:: python

        strength = strength_table(job, ev)
    """
    rows = []
    sources = sorted({s for (s, _, _) in ev.strength})
    for src in sources:
        for b in BUDGETS:
            for cond in [*job.st["conditions"], COMPOSITE]:
                for metric in STRENGTH_KEYS:
                    rows.append(_row(ev.strength_of(src, b, cond, metric), ev.n_draws, head=src, budget=b,
                                     condition=cond, metric=metric, kind="draws"))
                points = [point_of(ev, src, b, c) for c in job.st["conditions"]]
                if cond == COMPOSITE:
                    w = ev.weights
                    point = {k: sum(wt * point_of(ev, src, b, c)[k] for c, wt in w.items())
                             for k in points[0] if isinstance(points[0][k], (int, float))}
                else:
                    point = point_of(ev, src, b, cond)
                for k, v in point.items():
                    if isinstance(v, (int, float)) and not isinstance(v, bool):
                        rows.append({"head": src, "budget": b, "condition": cond, "metric": k, "kind": "point",
                                     "estimate": float(v), "low_95": float("nan"), "high_95": float("nan"),
                                     "defined_draws": 0, "families_positive": -1, "interval_vs_zero": ""})
    return pd.DataFrame(rows)


def point_of(ev: Evidence, src: str, budget: int, cond: str) -> dict[str, Any]:
    """The strength-endpoint point statistics of one source, budget and condition.

    .. code-block:: python

        point_of(ev, "H3", 50, "clean")["tp_minus_fp"]
    """
    host = {"H2": "H1"}.get(src, src)
    return ev.extras[(host, budget, cond)]["strength"][src]["point"]


def candidate_gates(job: Job, ev: Evidence, margins: pd.DataFrame, engineering_ok: bool) -> list[dict[str, Any]]:
    """The 12 selectable candidates with every gate value (G1-G4), the selection statistics, the localization flag
    and, for strength heads, the strength gates S1-S3.

    .. code-block:: python

        cands = candidate_gates(job, ev, margins, engineering_ok)
    """
    sel = job.st["selection"]
    valid = job.cache["valid_heads"]
    out = []
    h0_median = ev.median("H0", 50, COMPOSITE)
    h0_recall = float(ev.decoded("H0", 50, COMPOSITE, "recall_op_px2")[0])
    for head_id in sel["candidates"]:
        for b in BUDGETS:
            cid = f"{head_id}/{epoch_label(b)}"
            if head_id not in valid:
                out.append({"id": cid, "head": head_id, "budget": b, "complexity": ro.COMPLEXITY[head_id],
                            "gates": {"G1": False, "G2": False, "G3": False, "G4": False}, "irap": float("nan"),
                            "rp25": float("nan"), "detail": {"G1": "invalid fit"}})
                continue
            g1_head = job.cache["head_valid"][head_id] and job.cache["finite_predictions"][(head_id, b)]
            m = margins[(margins["head"] == head_id) & (margins.budget == b) & (margins["mode"] == "anchor")
                        & (margins.angle == "all") & (margins.metric == "irap_px2") & (margins.control == "max")]
            g2_low, g2_fam = float(m.low_95.iloc[0]), int(m.families_positive.iloc[0])
            ap = ev.decoded(head_id, b, COMPOSITE, "ap_px2") - ev.decoded("H0", 50, COMPOSITE, "ap_px2")
            g3_low, _ = paired_ci(ap, ev.n_draws)
            median = ev.median(head_id, b, COMPOSITE)
            recall = float(ev.decoded(head_id, b, COMPOSITE, "recall_op_px2")[0])
            gates = {"G1": bool(engineering_ok and g1_head),
                     "G2": bool(g2_low > 0 and g2_fam >= int(sel["content_families_min"])),
                     "G3": bool(g3_low > float(sel["ap_noninferiority"])), "G4": bool(median <= h0_median)}
            cand = {"id": cid, "head": head_id, "budget": b, "complexity": ro.COMPLEXITY[head_id], "gates": gates,
                    "irap": float(ev.decoded(head_id, b, COMPOSITE, sel["primary"])[0]),
                    "rp25": float(ev.decoded(head_id, b, COMPOSITE, sel["tie_break"])[0]),
                    "detail": {"G1": {"engineering": engineering_ok, "head": bool(g1_head)},
                               "G2": {"margin_irap_low_95": g2_low, "families_positive": g2_fam,
                                      "margin_irap": float(m.estimate.iloc[0])},
                               "G3": {"ap_minus_h0_e050": float(ap[0]), "low_95": g3_low},
                               "G4": {"median_px": median, "h0_e050_median_px": h0_median},
                               "localization_flag": bool(median < h0_median and recall < h0_recall),
                               "recall_op_px2": recall, "h0_e050_recall_op_px2": h0_recall}}
            if head_id in job.st["strength"]["heads"]:
                imp = ev.strength_of(head_id, b, COMPOSITE, "log_mae_improvement")
                rho = ev.strength_of(head_id, b, COMPOSITE, "spearman")
                s3 = sum(w * point_of(ev, head_id, b, c)["tp_minus_fp"] for c, w in ev.weights.items())
                s1_low, _ = paired_ci(imp, ev.n_draws)
                s2_low, _ = paired_ci(rho, ev.n_draws)
                cand["strength_gates"] = {"S1": bool(s1_low > 0), "S2": bool(s2_low > 0), "S3": bool(s3 > 0)}
                cand["detail"]["strength"] = {"log_mae_improvement": float(imp[0]), "S1_low_95": s1_low,
                                              "spearman": float(rho[0]), "S2_low_95": s2_low, "tp_minus_fp": s3}
            out.append(cand)
    return out


def selections(job: Job, ev: Evidence, cands: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """``head_selection.json``: the detector H* and the strength H_I as separate records with identities.

    .. code-block:: python

        record = selections(job, ev, cands)
    """
    sel = job.st["selection"]
    irap = {c["id"]: ev.decoded(c["head"], c["budget"], COMPOSITE, sel["primary"])
            for c in cands if c["head"] in job.cache["valid_heads"]}
    detector = select_detector(cands, irap, ev.n_draws, float(sel["tie_break_window"]))
    strength = select_strength([c for c in cands if "strength_gates" in c], irap, ev.n_draws,
                               float(sel["tie_break_window"]))

    def identity(cid: str | None) -> dict[str, Any] | None:
        if cid is None:
            return None
        head_id, e = cid.split("/")
        epoch = int(e[1:])
        return {"head": head_id, "budget_epochs": epoch,
                "state_sha256": job.cache["fits"][head_id]["epoch_states"][str(epoch)],
                "state_file": state_path(job.out, head_id, epoch).relative_to(job.out).as_posix(),
                "initial_state": job.cache["fits"][head_id]["initial_state"]}

    return {"stage": STAGE, "encoder": "original", "rules": {k: sel[k] for k in sel},
            "detector": detector | {"identity": identity(detector["selected"])},
            "strength": strength | {"identity": identity(strength.get("selected"))},
            "candidates": [{k: v for k, v in c.items()} for c in cands],
            "not_used": "strength results, 4 mrad-only performance, FP/frame, IMG, H0-SA and the SSL encoders",
            "note": "selected on the seven open development families; scores of a winner may be optimistic"}


def uniform_shares(job: Job) -> dict[str, float]:
    """Shares of eligible clean pixels on H0's 16 training-defined offsets and on token-boundary offsets (the
    uniform references of the grid endpoints).

    .. code-block:: python

        uniform_shares(job)["top16"]
    """
    top = np.zeros(rep.N_TOKENS, bool)
    top[job.cache["top16"]] = True
    boundary = rep.boundary_offsets()
    counts = np.zeros(rep.N_TOKENS)
    for alpha, k in job.base.frames["clean"].semiangle_effective_mrad.value_counts().items():
        rc = np.argwhere(_mask(float(alpha)))
        counts += k * np.bincount(rep.offset_ids(rc), minlength=rep.N_TOKENS)
    return {"top16": float(counts[top].sum() / counts.sum()), "boundary": float(counts[boundary].sum() / counts.sum())}


def mechanism_table(job: Job, ev: Evidence) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``mechanism.csv`` (reported, never selected on) and ``grid_offsets.csv``: the 4 mrad clean content margin and
    its paired improvement over H0, grid concentration and boundary shares against the uniform eligible shares,
    strongest-10% and weakest-quarter recall, FP/frame, precision, the collision audit shares and H0-SA.

    .. code-block:: python

        mechanism, grid = mechanism_table(job, ev)
    """
    valid = job.cache["valid_heads"]
    uniform = uniform_shares(job)
    top = np.zeros(rep.N_TOKENS, bool)
    top[job.cache["top16"]] = True
    boundary = rep.boundary_offsets()
    rows, grid_rows = [], []

    def margin(head_id: str, b: int, ang: str) -> np.ndarray:
        own, wrong, mean = margin_sources(ev, head_id, b, "anchor", ang, "irap_px2")
        return own - np.fmax(wrong, mean)

    for head_id in [*ro.SELECTABLE, "IMG"]:
        if head_id not in valid:
            continue
        for b in BUDGETS:
            keys = {"head": head_id, "budget": b}
            m4 = margin(head_id, b, "4")
            same = m4 - margin("H0", b, "4")
            rows.append(_row(m4, ev.n_draws, **keys, quantity="content_margin_irap_4mrad_clean_anchor"))
            rows.append(_row(same, ev.n_draws, **keys, quantity="content_margin_4mrad_minus_H0_same_budget"))
            rows.append(_row(m4 - margin("H0", 50, "4"), ev.n_draws, **keys,
                             quantity="content_margin_4mrad_minus_H0_e050"))
            rows.append(_row(ev.anchor(head_id, b, "clean", "4", "irap_px2")
                             - ev.anchor("H0", b, "clean", "4", "irap_px2"), ev.n_draws, **keys,
                             quantity="irap_4mrad_clean_anchor_minus_H0_same_budget"))
            low_m, _ = paired_ci(m4, ev.n_draws)
            low_s, _ = paired_ci(same, ev.n_draws)
            rows.append({**keys, "quantity": "recovery_supported", "estimate": float(low_m > 0 and low_s > 0),
                         "low_95": float("nan"), "high_95": float("nan"), "defined_draws": 0,
                         "families_positive": -1, "interval_vs_zero": "",
                         "note": "4 mrad margin and its paired improvement over H0 (same budget) both above 0"})
            for metric in ("recall_strongest_group_op_px2", "recall_weakest_group_op_px2", "fp_per_frame_op_px2",
                           "precision_op_px2", "recall_op_px2"):
                rows.append(_row(ev.decoded(head_id, b, COMPOSITE, metric), ev.n_draws, **keys,
                                 quantity=f"{metric}__composite_decoded"))
            host = "H1" if head_id == "H2" else head_id
            grid = ev.extras[(host, b, "clean")]["grid"]
            for kind, counts in grid.items():
                c = np.asarray(counts, np.float64)
                grid_rows += [{**keys, "kind": kind, "offset": o, "count": int(c[o])} for o in range(rep.N_TOKENS)]
                for name, sel, ref in (("top16", top, uniform["top16"]), ("boundary", boundary, uniform["boundary"])):
                    rows.append({**keys, "quantity": f"{name}_share_{kind}", "estimate": float(c[sel].sum() / c.sum())
                                 if c.sum() else float("nan"), "low_95": float("nan"), "high_95": float("nan"),
                                 "defined_draws": 0, "families_positive": -1, "interval_vs_zero": "",
                                 "note": f"uniform eligible share {ref:.4f}"})
            if head_id in ro.OFFSET_HEADS:
                for cond in job.st["conditions"]:
                    a = ev.extras[(host, b, cond)]["audit"]
                    for flag in AUDIT_FLAGS:
                        rows.append({**keys, "quantity": f"{flag}_share_of_primary__{cond}",
                                     "estimate": a[f"{flag}_flagged"] / max(a["primary"], 1), "low_95": float("nan"),
                                     "high_95": float("nan"), "defined_draws": 0, "families_positive": -1,
                                     "interval_vs_zero": "", "note": "decode audit (policy unchanged)"})
    sa, base = ev.light["sa__H0-SA__e050__avg__clean"], ev.light["sa__H0__e050__base__clean"]
    for ang in ("all", "4"):
        for metric in ("irap_px2", "ap_px2"):
            rows.append(_row(sa[ang][metric] - base[ang][metric], ev.n_draws, head="H0-SA", budget=50,
                             quantity=f"H0-SA_minus_H0_{metric}_{ang}_common_support"))
    return pd.DataFrame(rows), pd.DataFrame(grid_rows)


def side_tables(job: Job, ev: Evidence) -> dict[str, pd.DataFrame]:
    """Calibration, collision-audit, family and evidence-tag tables from the saved extras and light tasks.

    .. code-block:: python

        tables = side_tables(job, ev)
    """
    sc, scal, audit = [], [], []
    for (head_id, b, cond), ex in sorted(ev.extras.items()):
        sc += [{"head": head_id, "budget": b, "condition": cond, **r} for r in ex["score_calibration"]]
        for src, s in ex["strength"].items():
            scal += [{"head": src, "budget": b, "condition": cond, **r} for r in s["calibration"]]
        if ex.get("audit"):
            audit.append({"head": head_id, "budget": b, "condition": cond, **ex["audit"],
                          "note": "H2's decoded candidates equal H1's (checked): its audit is H1's" if head_id == "H1"
                          else ""})
    fam_rows = []
    families = job.base.families
    for head_id in job.cache["valid_heads"]:
        for b in BUDGETS:
            for metric in ("irap_px2", "ap_px2"):
                own, wrong, mean = margin_sources(ev, head_id, b, "anchor", "all", metric)
                for source, d in (("own", own), ("wrong_frame", wrong), ("mean_map", mean)):
                    fam_rows += [{"head": head_id, "budget": b, "source": source, "metric": metric,
                                  "family": families[k], "value": float(d[ev.n_draws + 1 + k])}
                                 for k in range(len(families))]
    tags = pd.read_csv(job.out / "scoring" / "tag_counts.csv")
    tag_rows = []
    for r in tags.itertuples(index=False):
        d = metrics.ratio_draws(np.asarray(json.loads(r.hits), np.float64), np.asarray(json.loads(r.refs),
                                                                                       np.float64),
                                job.base.multiplicity)
        kind, head_id, e, mode, _ = r.label.split("__")
        tag_rows.append(_row(d, ev.n_draws, head=head_id, budget=int(e[1:]), source=kind, mode=mode, tag=r.tag,
                             angle=r.angle))
    return {"score_calibration": pd.DataFrame(sc), "strength_calibration": pd.DataFrame(scal),
            "offset_collision_audit": pd.DataFrame(audit), "family_scores": pd.DataFrame(fam_rows),
            "recall_by_tag": pd.DataFrame(tag_rows)}


def set_checks(job: Job, checks: Checks, ev: Evidence, records: Mapping[str, Any]) -> None:
    """Every engineering check except the selection, from the records and the saved evidence.

    .. code-block:: python

        set_checks(job, checks, ev, records)
    """
    st, out = job.st, job.out
    fits, valid = job.cache["fits"], job.cache["valid_heads"]
    pred = records["predict"]
    anchors = st["h0_parity"]

    # Parity: H0's fits, the 1A candidates on six conditions, clean AP at 20/50 and the 1A draws.
    parity = h0_parity(job, fits["H0"]) + [dict(r) for r in pred["parity"]]
    for b in BUDGETS:
        ap = float(ev.full[("H0", b, "clean")]["ap_px2"][0])
        want = float(anchors[epoch_label(b)]["clean_ap"])
        parity.append({"check": f"H0 {epoch_label(b)} clean AP", "expected": want, "observed": ap,
                       "ok": abs(ap - want) <= float(anchors["ap_tolerance"])})
    sums = snapshot_sums(job.base.snapshot)
    for cond in st["conditions"]:
        rel = f"partitions/original/{cond}/draws.npz"
        with np.load(pinned(job.base.snapshot, rel, sums)) as z:
            mine = ev.full[("H0", 50, cond)]
            worst = max(float(np.nanmax(np.abs(z[k] - mine[k][:len(z[k])]))) if np.isfinite(z[k]).any() else 0.0
                        for k in z.files)
            same_nan = all(np.array_equal(np.isnan(z[k]), np.isnan(mine[k][:len(z[k])])) for k in z.files)
        parity.append({"check": f"H0 e050 draws equal Stage 1A ({cond})", "expected": "max |diff| <= 1e-12",
                       "observed": worst, "ok": worst <= 1e-12 and same_nan})
    table = pd.DataFrame(parity)
    write_csv(out / "h0_parity.csv", table, job.roots)
    checks.set("V3-03A-parity", "PASS" if table.ok.all() else "FAIL",
               "H0 start, e020/e050 states and batch orders, archived per-update history, 1A candidates on 6 "
               "conditions, clean AP (1e-9), 1A draws", f"{int(table.ok.sum())}/{len(table)}", "h0_parity.csv")

    # Identities: branch starts and per-update centre/offset digests, map and candidate identities, H3c rows.
    # An invalid FCN fit still records its start: the three bodies share one keyed initialization.
    ident = [{"check": "H3c, H3 and H3m starts equal", "ok": len({fits[h].get("initial_state") for h in
                                                                  ("H3c", "H3", "H3m")}) == 1}]
    hist = {h: pd.read_csv(out / "heads" / h / "history.csv") for h in ("H0", "H1", "H2")}
    for h in ("H1", "H2"):
        ident.append({"check": f"{h} centre start equals H0", "ok": fits[h]["initial_center"]
                      == fits["H0"]["initial_center"]})
        ident.append({"check": f"{h} centre branch equals H0 after every update",
                      "ok": bool((hist[h].center_sha256 == hist["H0"].center_sha256).all())})
    ident.append({"check": "H2 offset branch equals H1 after every update",
                  "ok": bool((hist["H2"].offset_sha256 == hist["H1"].offset_sha256).all())})
    ident += [{"check": r["check"], "ok": bool(r["ok"])} for r in pred["identity"]]
    if "H3c" in valid:
        ident += [{"check": f"H3c unused output rows unchanged at {e} epochs", "ok": bool(v)}
                  for e, v in fits["H3c"]["unused_rows_unchanged"].items()]
    table = pd.DataFrame(ident)
    write_csv(out / "identity_checks.csv", table, job.roots)
    checks.set("V3-03A-identity", "PASS" if table.ok.all() else "FAIL",
               "H3c/H3/H3m starts; H1/H2 centre = H0 and H2 offset = H1 (every update, maps, candidates); H3c "
               "unused rows", f"{int(table.ok.sum())}/{len(table)}", "identity_checks.csv")

    # Encoder: frozen, eval mode and its archived digest at every recorded point.
    states = [records["inputs"]["encoder"], pred["encoder_before"], pred["encoder_after"]]
    states += [fits[h][k] for h in valid for k in ("encoder_before", "encoder_after")]
    ok = all(s["ok"] for s in states)
    checks.set("V3-03A-encoder", "PASS" if ok else "FAIL", "encoder digest, eval mode and no gradients unchanged",
               f"{sum(s['ok'] for s in states)}/{len(states)} recorded states", "heads/*/fit.json, receipts/")

    # Fits: complete, finite, identical batch order; non-finite FCN heads are recorded invalid (gate G1).
    problems = []
    orders = set()
    for h, r in fits.items():
        if not r.get("valid"):
            problems.append(f"{h} invalid: {r.get('error')}")
            continue
        if r["updates"] != 1250 or not r["finite"] or len(r["epoch_states"]) != 50:
            problems.append(f"{h}: {r['updates']} updates, finite {r['finite']}")
        orders.add(json.dumps(r["batch_order"], sort_keys=True))
    hard = [p for p in problems if "invalid" not in p] + (["batch orders differ"] if len(orders) > 1 else [])
    checks.set("V3-03A-fits", "PASS" if not hard else "FAIL",
               "every fit 1,250 finite updates with 50 saved states and the same batch order (invalid FCN fits "
               "recorded for G1)", "; ".join(problems) or "7/7 complete", "head_fits.csv")

    # Gradient audit: complete milestones, the H3c/H3 identity at 0 updates and the GPU side-effect fixture.
    audit = pd.read_csv(out / "task_gradient_audit.csv", keep_default_na=False, na_values=[""])
    ga = st["gradient_audit"]
    miss = []
    for h in ga["heads"]:
        if h not in valid:
            continue
        got = set(audit[(audit["head"] == h) & (audit.group == "body") & (audit.component == "center")]
                  .apply(lambda r: (int(r["update"]), r["batch"]), axis=1))
        want = {(int(u), b) for u in ga["milestones"] for b in ("a", "b", "mean")}
        if got != want:
            miss.append(h)
    zero = audit[(audit["update"] == 0) & (audit.group == "body") & (audit.component == "center")
                 & (audit.other.astype(object).fillna("") == "")]
    same0 = all(zero[zero["head"] == "H3c"].set_index("batch").norm.to_dict().get(b) ==
                zero[zero["head"] == "H3"].set_index("batch").norm.to_dict().get(b) for b in ("a", "b", "mean"))
    side = records["side_effect_ok"]
    checks.set("V3-03A-gradient", "PASS" if not miss and same0 and side else "FAIL",
               "every milestone x batch audited; H3c and H3 centre-gradient norms equal at 0 updates; audits leave "
               "parameters and AdamW moments bitwise unchanged (GPU fixture)",
               f"missing {miss or 'none'}; identity at 0 {same0}; side effects {side}", "task_gradient_audit.csv")

    # Integrity: every expected partition, light task and candidate file of the valid heads.
    expected_full = [full_key(h, b, c) for h in FULL_HEADS if h in valid for b in BUDGETS for c in st["conditions"]]
    missing = [k for k in expected_full if not step_done(out, k, job.identity)]
    labels = {t["label"] for t in light_tasks(job)}
    missing_light = sorted(labels - set(ev.light))
    cands = [cand_path(out, h, b, c) for h in valid for b in BUDGETS for c in st["conditions"]]
    missing_cands = [p for p in cands if not p.exists()]
    ok = not missing and not missing_light and not missing_cands
    checks.set("V3-03A-integrity", "PASS" if ok else "FAIL", "sealed partitions, light tasks and candidate tables",
               f"{len(expected_full) - len(missing)}/{len(expected_full)} partitions, "
               f"{len(labels) - len(missing_light)}/{len(labels)} light tasks, "
               f"{len(cands) - len(missing_cands)}/{len(cands)} candidate tables", "partitions/, scoring/, candidates/")

    # Consistency: the light key metrics of every partition equal its full metrics.
    worst = 0.0
    for (h, b, c), d in ev.full.items():
        light = ev.flight[(h, b, c)]["all"]
        for lk, fk in (("ap_px2", "ap_px2"), ("irap_px2", "irap_px2__frame_balanced__linear"),
                       ("wrecall_op_px2", "wrecall_op_px2__frame_balanced__linear"),
                       ("recall_op_px2", "recall_op_px2")):
            both = np.isfinite(light[lk]) & np.isfinite(d[fk])
            worst = max(worst, float(np.abs(light[lk][both] - d[fk][both]).max()) if both.any() else 0.0)
    checks.set("V3-03A-consistency", "PASS" if worst <= 1e-9 else "FAIL",
               "light AP, IR-AP and operating recalls equal the full partition metrics (<= 1e-9)",
               f"max |diff| {worst:.2e} over {len(ev.full)} partitions", "partitions/*/light.npz")

    # Audits: dense-target identity with V1's positive set, the target audit and the decode audit coverage.
    inp = records["inputs"]
    offset_parts = [k for k in ev.extras if k[0] in ro.OFFSET_HEADS]
    covered = all(ev.extras[k].get("audit") for k in offset_parts)
    real = inp["perfect_offsets_real"]
    ok = inp["S_mismatch_train"] == 0 and inp["S_mismatch_development"] == 0 and covered and \
        (out / "target_audit.csv").exists() and inp["perfect_offsets_real_ok"]
    checks.set("V3-03A-audits", "PASS" if ok else "FAIL",
               "S equals V1's positive target set (training and clean development); target audit; decode audit of "
               "every offset-head partition; perfect offsets on 3 real training frames (<= 1e-6 px, float32)",
               f"S mismatch {inp['S_mismatch_train']}/{inp['S_mismatch_development']} px; decode audits "
               f"{sum(bool(ev.extras[k].get('audit')) for k in offset_parts)}/{len(offset_parts)}; real-frame "
               f"offsets on {len(real)} frames: max {max(r['max_error_px'] for r in real):.1e} px, references "
               f"reached {sum(r['references_reached'] for r in real)}/{sum(r['references'] for r in real)}",
               "inputs.json, target_audit.csv, offset_collision_audit.csv")


def head_tables(job: Job) -> dict[str, pd.DataFrame]:
    """``head_fits.csv`` and ``head_parameter_audit.csv``.

    .. code-block:: python

        tables = head_tables(job)
    """
    fits = job.cache["fits"]
    rows, prows = [], []
    for h in job.st["heads"]:
        r = fits[h]
        rows.append({"head": h, "valid": r.get("valid"), "error": r.get("error", ""),
                     "parameters": ro.PARAMETERS[h],
                     "active_parameters": ro.PARAMETERS[h] - (ro.H3C_INACTIVE if h == "H3c" else 0),
                     "complexity": ro.COMPLEXITY.get(h, -1), "losses": "+".join(ro.LOSSES[h]),
                     "inputs": "model input" if h == "IMG" else "blocks " + ",".join(map(str, ro.INPUT_BLOCKS[h])),
                     "initial_state": r.get("initial_state", ""), "e020_state": r.get("epoch_states", {}).get("20", ""),
                     "e050_state": r.get("epoch_states", {}).get("50", ""), "updates": r.get("updates", 0),
                     "batch_order_e020": r.get("batch_order", {}).get("20", ""),
                     "batch_order_e050": r.get("batch_order", {}).get("50", ""), "seconds": r.get("seconds", 0.0),
                     "nonfinite_audit": h in job.cache.get("nonfinite_heads", [])})
        head = ro.start(h, int(job.cache["probe_seed"]))
        groups = ro.parameter_groups(h, head)
        for g, ps in groups.items():
            for name, p in ps:
                inactive = 0
                if h == "H3c" and name in ("out.weight", "out.bias"):
                    inactive = int(p[1:].numel())
                prows.append({"head": h, "group": g, "parameter": name, "shape": "x".join(map(str, p.shape)),
                              "numel": int(p.numel()), "inactive": inactive,
                              "trained_by": "centre loss only" if h in ("H0", "H3c") else "+".join(ro.LOSSES[h])})
    return {"head_fits": pd.DataFrame(rows), "head_parameter_audit": pd.DataFrame(prows)}


def summarize(job: Job, checks: Checks, records: Mapping[str, Any]) -> dict[str, Any]:
    """Step 7: every table, the checks, the gates and both selections.

    .. code-block:: python

        summary = summarize(job, checks, records)
    """
    out = job.out
    ev = load_evidence(job)
    tables = {"scores": score_table(job, ev), "contrasts": contrast_table(job, ev),
              "content_margins": margin_table(job, ev), "strength_scores": strength_table(job, ev)}
    tables["mechanism"], tables["grid_offsets"] = mechanism_table(job, ev)
    tables |= side_tables(job, ev) | head_tables(job)
    for name, t in tables.items():
        write_csv(out / f"{name}.csv", t, job.roots)
    set_checks(job, checks, ev, records)
    engineering_ok = all(checks.rows[c]["status"] == "PASS" for c in CHECK_IDS if c != "V3-03A-selection")
    cands = candidate_gates(job, ev, tables["content_margins"], engineering_ok)
    record = selections(job, ev, cands)
    write_json(out / "head_selection.json", record, job.roots)
    n = sum(1 for c in cands)
    ok = n == 12 and record["detector"]["selected"] is not None
    checks.set("V3-03A-selection", "PASS" if ok else "FAIL",
               "12 candidates with every gate value; H* and H_I records with identities (pure rules)",
               f"H* {record['detector']['selected']}{' (fallback)' if record['detector']['fallback'] else ''}; "
               f"H_I {record['strength'].get('selected')} ({record['strength']['status']})", "head_selection.json")
    return {"tables": tables, "selection": record, "candidates": cands, "evidence": ev}


# ---------------------------------------------------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------------------------------------------------


def readout(config: Path | str, run_id: str, workers: int, approval: str | None = None) -> int:
    """Run Stage 3A end to end inside one allocation.

    Returns 0 only if every engineering check passed, 3 if the imbalance gate HOLDS (training-only report, the
    folder stays open for an approved resume), 1 otherwise. A completed step is reused, so a resubmit with the same
    run ID resumes the identical registered run; ``approval`` records Iman's text for finishing the registered
    equal-weight run after a hold.

    .. code-block:: python

        status = readout("configs/pilot_v3.yaml", "job_123", 16)
    """
    cfg = load_v3_config(config)
    roots = v3_roots(cfg)
    require(run_id.startswith("job_") and run_id[4:].isdigit(), "expected run ID job_<numeric Slurm ID>")
    out = roots.guard(roots.reports / "stage_03a" / run_id)
    out.mkdir(parents=True, exist_ok=True)
    checks = Checks(out, roots)
    for check in CHECK_IDS:
        checks.set(check, "PENDING", "see REPORT.md", "not run")
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            status, summary = _execute(cfg, Path(config), roots, out, checks, workers, approval)
            if status == HOLD_STATUS:
                write_hold_report(out, roots, checks, summary)
                return HOLD_STATUS
            write_report(out, roots, checks, summary)
        except Exception:  # noqa: BLE001 - every failure becomes the readable failure report
            failure = traceback.format_exc()
            log(failure)
            write_report(out, roots, checks, None, failure)
            return 1
        finally:
            (out / ".lock").unlink(missing_ok=True)
    return 0 if checks.passed() else 1


THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")


def worker_pool(workers: int) -> Any:
    """A spawn pool whose workers run single-threaded BLAS/OpenMP (``None`` for one worker).

    Spawned workers copy the environment when the pool starts; the parent keeps its own thread settings. One
    decoded partition takes ~80 s single-threaded, but 16 workers each using 8+ threads oversubscribe 32 CPUs.

    .. code-block:: python

        pool = worker_pool(16)
    """
    if workers <= 1:
        return None
    saved = {k: os.environ.get(k) for k in THREAD_VARIABLES}
    os.environ.update({k: "1" for k in THREAD_VARIABLES})
    try:
        return multiprocessing.get_context("spawn").Pool(workers)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _execute(cfg: Mapping[str, Any], config: Path, roots: V3Roots, out: Path, checks: Checks, workers: int,
             approval: str | None) -> tuple[int, dict[str, Any]]:
    import torch

    from dinoexplora_pilot.v3 import stage01
    from dinoexplora_pilot.v3.fixtures import run_fixtures
    from dinoexplora_pilot.v3.fixtures03a import audit_side_effects, run_stage03a_fixtures

    started = time.monotonic()
    st = cfg["stage03a"]
    s = dg.DiagSettings.from_config(cfg["stage02"])
    ms = scoring.Settings.from_config(cfg["stage01"]["metrics"])
    require((s.tolerance_px, s.threshold) == (ms.tolerance_px, ms.threshold), "3A operating point differs from 1A")
    require(list(st["conditions"]) == list(cfg["stage02"]["conditions"]), "3A conditions differ from Stage 2A")
    require(tuple(st["heads"]) == ro.HEADS and [int(b) for b in st["budgets_epochs"]] == list(BUDGETS)
            and tuple(st["selection"]["candidates"]) == ro.SELECTABLE, "3A heads, budgets or candidates changed")

    # 1. Fixtures come before any real data is read; the audit side-effect fixture runs on the allocated GPU.
    require(torch.cuda.is_available() and torch.cuda.get_device_name() == st["gpu_name"],
            f"run inside the project {st['gpu_name']} allocation (H0 parity needs the archived GPU type)")
    side = audit_side_effects(torch.device("cuda")).assign(group="stage03a_gpu")
    fixtures = pd.concat([run_stage03a_fixtures(), side, run_fixtures().assign(group="metrics")], ignore_index=True)
    write_csv(out / "fixtures.csv", fixtures, roots)
    write_csv(out / "decoder_fixtures.csv", fixtures[fixtures.group == "decoder"], roots)
    n_ok = int((fixtures.status == "PASS").sum())
    checks.set("V3-03A-fixtures", "PASS" if n_ok == len(fixtures) else "FAIL",
               "every 3A fixture (CPU and the GPU audit side effects) and the Stage 1 metric fixtures",
               f"{n_ok}/{len(fixtures)}", "fixtures.csv, decoder_fixtures.csv")
    require(n_ok == len(fixtures), "fixtures failed; see fixtures.csv")

    # 2. Pinned identities: freeze r2, the verified 1A/2A/2B snapshots and the plan.
    proposal = verify_freeze(st)
    base = load_base(cfg)
    tags, top16, files = load_pins(cfg, base)
    plan = make_plan(cfg, out.name)
    identity = fingerprint(plan)
    if (out / "plan.json").exists():
        require(fingerprint(read_json(out / "plan.json")) == identity, "saved plan differs: not an identical resume")
    else:
        write_json(out / "plan.json", plan, roots)
        write_text(out / "config_pilot_v3.yaml", config.read_text(), roots)
    pool = worker_pool(workers)
    job = Job(cfg, st, roots, out, identity, base, ms, s, pool, tags, files, approval)
    job.cache |= {"edges": absolute_edges(base), "top16": top16}
    records: dict[str, Any] = {"side_effect_ok": bool((side.status == "PASS").all()),
                               "proposal_revision": proposal["revision"]}
    try:
        gpu_steps = [f"fit_{h}" for h in st["heads"]] + ["gate", "dev_loss", "predict"]
        need_gpu = not all(step_done(out, k, identity) for k in ["inputs", *gpu_steps])
        if need_gpu:
            job.source = stage01.verify_source(cfg)
            job.inputs = stage01.load_inputs(cfg, job.source, torch.device("cuda"), keep_train=True)
            job.run = job.inputs.run
            require(job.inputs.dose == base.dose and job.inputs.count_seed == base.count_seed,
                    "dose or count seed differs from 1A")
            ids = base.frames["clean"].logical_id.tolist()
            require(job.run.donor_of["validation"] == {ids[i]: ids[j] for i, j in enumerate(base.donor_index)},
                    "the V2 run's wrong-frame donors differ from the frozen derangement")
            job.encoder = load_encoder(job)
            td, record, audit_rows = training_data(job)
            job.train = td
            record |= {"probe_seed": int(job.run.s6.probe_seed), "order_seed": int(job.run.s6.order_seed),
                       "batch": int(job.run.s6.batch), "optimizer": dict(job.run.s6.optimizer),
                       "encoder": encoder_state(job)}
            done = step_done(out, "inputs", identity)
            if done is None:
                write_csv(out / "target_audit.csv", target_audit_table(audit_rows), roots)
                write_json(out / "inputs.json", record, roots)
                write_json(out / "provenance.json", {
                    "git": git_state(), "host": socket.gethostname(), "python": platform.python_version(),
                    "torch": torch.__version__, "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(),
                    "slurm": {k: v for k, v in os.environ.items() if k.startswith("SLURM_")},
                    "config": str(config.resolve()), "config_sha256": sha256_file(config), "plan_sha256": identity,
                    "freeze_r2": st["freeze"], "pinned_files": {**base.files, **files}}, roots)
                seal_step(out, "inputs", identity, [out / "target_audit.csv", out / "inputs.json",
                                                     out / "provenance.json"], roots, {"record": record})
            else:
                saved = done["record"]
                same = {k: saved[k] == record[k] for k in ("order_sha256", "s_train", "pos_weight", "S_pixels",
                                                           "B_pixels", "probe_seed", "order_seed", "batch")}
                require(all(same.values()), f"rebuilt inputs differ from the sealed record: {same}")
            records["inputs"] = record
            job.cache["audit_ids"] = audit_batches(td.ids, st["gradient_audit"]["purpose"],
                                                   int(st["gradient_audit"]["batches"]),
                                                   int(st["gradient_audit"]["batch_frames"]))
        else:
            records["inputs"] = step_done(out, "inputs", identity)["record"]
        inp = records["inputs"]
        job.cache["probe_seed"] = inp["probe_seed"]
        job.cache["inputs"] = inp
        cache_ok = all(r["ok"] for r in inp["cache"])
        checks.set("V3-03A-inputs", "PASS" if cache_ok else "FAIL",
                   "freeze r2 seal and proposal; 1A, 2A and 2B snapshots; dose and donors; training tokens equal "
                   "the V2 cache (<= 1e-4)",
                   f"{len(base.files) + len(files)} pinned files; cache blocks "
                   + ", ".join(f"{r['block']}: {r['max_abs_diff']:.1e} ({r['bitwise_frames']} bitwise)"
                               for r in inp["cache"]) + f"; s_train {inp['s_train']:.4f}", "inputs.json")
        require(cache_ok, "training tokens differ from the V2 feature cache")

        # 3. Fits (one receipt per head), then the imbalance gate.
        fits = fit_steps(job)
        job.cache["fits"] = fits
        for h in ("H0", "H1", "H2"):
            require(fits[h].get("valid"), f"{h} fit invalid: linear heads must fit")
        job.cache["valid_heads"] = [h for h in st["heads"] if fits[h].get("valid")]
        done = step_done(out, "gate", identity)
        if done is None:
            gate, audit = imbalance_gate(job)
            write_json(out / "imbalance_gate.json", gate, roots)
            write_csv(out / "task_gradient_audit.csv", audit, roots)
            if gate["decision"] == "HOLD":
                log("imbalance gate: HOLD (severe imbalance); no development quantity computed")
                return HOLD_STATUS, {"gate": gate, "fits": fits}
            seal_step(out, "gate", identity, [out / "imbalance_gate.json", out / "task_gradient_audit.csv"], roots,
                      {"record": gate})
        else:
            gate = done["record"]
        records["gate"] = gate
        job.cache["nonfinite_heads"] = gate["nonfinite_heads"]
        job.cache["head_valid"] = {h: bool(fits[h].get("valid")) and h not in gate["nonfinite_heads"]
                                   for h in st["heads"]}

        # 4. Development loss and predictions (A100).
        if not step_done(out, "dev_loss", identity):
            seal_step(out, "dev_loss", identity, dev_loss_pass(job), roots)
        done = step_done(out, "predict", identity)
        if done is None:
            paths, record = predict_pass(job)
            write_csv(out / "prediction_audit.csv", pd.DataFrame(record["maps"]), roots)
            seal_step(out, "predict", identity, [*paths, out / "prediction_audit.csv"], roots, {"record": record})
            done = step_done(out, "predict", identity)
        records["predict"] = done["record"]
        maps = pd.DataFrame(records["predict"]["maps"])
        job.cache["finite_predictions"] = {
            (h, b): bool((g[["nonfinite_center", "nonfinite_offset", "nonfinite_strength"]].to_numpy() == 0).all())
            for (h, b), g in maps.groupby(["head", "budget"])}
        job.inputs = job.run = job.train = job.encoder = None
        torch.cuda.empty_cache()

        # 5. CPU scoring on the saved evidence, then the summary.
        job.cache["sa_keep"] = sa_keep(job)
        scoring_pass(job)
        summary = summarize(job, checks, records)
        summary["gate"] = gate
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    minutes = (time.monotonic() - started) / 60
    write_json(out / "resources.json", {
        "minutes": minutes, "workers": workers, "peak_gpu_memory_GB": torch.cuda.max_memory_allocated() / 1e9,
        "peak_host_memory_GB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
        "fit_seconds": {h: r.get("seconds", 0.0) for h, r in job.cache["fits"].items()},
        "evidence_GB": sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e9}, roots)
    write_json(out / "head_protocol.json", head_protocol(job), roots)
    log(f"Stage 3A finished in {minutes:.1f} min")
    return 0, summary


def head_protocol(job: Job) -> dict[str, Any]:
    """``head_protocol.json``: architectures, starts, losses, recipe, targets, decoding policy and versions.

    .. code-block:: python

        write_json(out / "head_protocol.json", head_protocol(job), roots)
    """
    inp = job.cache["inputs"]
    return {"stage": STAGE, "readout_version": ro.VERSION, "heads": {
        h: {"parameters": ro.PARAMETERS[h], "losses": list(ro.LOSSES[h]),
            "inputs": "model input" if h == "IMG" else list(ro.INPUT_BLOCKS[h]),
            "start": "V1 canonical_head(probe_seed)" if h == "H0" else
            ("canonical centre + keyed branches" if h in ("H1", "H2") else f"keyed: {ro.init_key(h)}"),
            "initial_state": job.cache["fits"][h].get("initial_state", "")} for h in ro.HEADS},
        "recipe": {"optimizer": inp["optimizer"], "batch": inp["batch"], "order_seed": inp["order_seed"],
                   "probe_seed": inp["probe_seed"], "budgets_epochs": list(BUDGETS), "precision": "FP32 head scope"},
        "targets": {"s_train": inp["s_train"], "pos_weight": inp["pos_weight"],
                    "support_px": job.st["targets"]["support_px"], "offset_bound_px": ro.OFFSET_BOUND_PX,
                    "I_ref_floor_relative_error": inp["I_ref_floor"]},
        "loss_coefficients": job.st["loss_coefficients"], "gradient_audit": job.st["gradient_audit"],
        "decoding": {"centre": "V1 decoder, 3 px NMS, threshold 0.5", "refined": "float32(anchor + offset at anchor)",
                     "strength": "s_train * expm1(map at anchor)",
                     "policy": "no clamp, no second NMS, no deduplication; audited, not repaired"},
        "freeze": job.st["freeze"]}


# ---------------------------------------------------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------------------------------------------------


def write_hold_report(out: Path, roots: V3Roots, checks: Checks, summary: Mapping[str, Any]) -> None:
    """The training-only report of a HOLD: fits and the raised flags; no development quantity.

    .. code-block:: python

        write_hold_report(out, roots, checks, {"gate": gate, "fits": fits})
    """
    gate, fits = summary["gate"], summary["fits"]
    lines = [f"# {TITLE}: HOLD (training-only report)", "",
             f"Run `{out.name}`, written {time.strftime('%Y-%m-%d %H:%M:%S %Z')}.", "",
             ("The registered gradient audit raised severe imbalance. The job stopped after the fits, before any "
             "development quantity (development loss, predictions, scoring) was computed."), "",
             "| Head | Component | Flag | Detail |", "|---|---|---|---|"]
    lines += [f"| {f['head']} | {f['component']} | {f['flag']} | {f['detail']} |" for f in gate["severe"]]
    lines += ["", "| Head | Valid | Updates | Seconds |", "|---|---|---|---|"]
    lines += [f"| {h} | {r.get('valid')} | {r.get('updates', 0)} | {r.get('seconds', 0.0):.0f} |"
              for h, r in fits.items()]
    lines += ["", ("Next: the agent proposes one deterministic training-only correction from this evidence; Iman "
              "approves it as a new sealed revision, or approves finishing the registered equal-weight run, which "
              "resumes this job and reuses the sealed fits:"), "",
              f"`sbatch slurm/v3_stage03a_readout.sbatch {out.name.removeprefix('job_')} \"<approval text>\"`"]
    write_json(out / "decision.json", {"stage": STAGE, "engineering": "HOLD", "scientific_decision": "PENDING",
                                       "reason": "severe gradient imbalance (training-only evidence)"}, roots)
    write_text(out / "REPORT.md", "\n".join(lines) + "\n", roots)
    write_json(out / "stage.json", {"stage": STAGE, "title": TITLE, "run_id": out.name, "engineering": "HOLD",
                                    "scientific_decision": "PENDING", "checks": list(checks.rows.values()),
                                    "failure": ""}, roots)


def write_report(out: Path, roots: V3Roots, checks: Checks, summary: Mapping[str, Any] | None,
                 failure: str = "") -> None:
    """``REPORT.md``, ``stage.json`` and ``decision.json``: engineering status first, then gates and selections.

    .. code-block:: python

        write_report(out, roots, checks, summary)
    """
    lines = [f"# {TITLE}", "", f"Run `{out.name}`, written {time.strftime('%Y-%m-%d %H:%M:%S %Z')}.", "",
             ("Supervised readouts on frozen original-DINOv3 tokens (labels supervise every head; this is not an SSL "
             "result)."), "", "## Engineering checks", "", "| Check | Status | Expected | Observed |",
             "|---|---|---|---|"]
    lines += [f"| {r['id']} | {r['status']} | {r['expected']} | {r['observed']} |" for r in checks.rows.values()]
    if failure:
        lines += ["", "## Failure", "", "```", failure.strip()[-4000:], "```", "",
                  ("Expensive work stopped. Repair the cause above, then resume the same registered run with "
                   f"`sbatch slurm/v3_stage03a_readout.sbatch {out.name.removeprefix('job_')}`.")]
    engineering = "PASS" if checks.passed() and not failure else "FAIL"
    if summary is not None:
        sel = summary["selection"]
        det, stg = sel["detector"], sel["strength"]
        lines += ["", "## Candidates (composite, decoded; gates G1-G4)", "",
                  ("| Candidate | IR-AP | rp25 | G1 | G2 margin [low] fam+ | G3 AP - H0 e050 [low] | G4 median px | "
                  "Pass |"), "|---|---|---|---|---|---|---|---|"]
        for c in summary["candidates"]:
            d = c["detail"]
            if "G2" not in d:
                lines.append(f"| {c['id']} | - | - | invalid | | | | no |")
                continue
            lines.append(
                f"| {c['id']} | {c['irap']:.4f} | {c['rp25']:.4f} | {c['gates']['G1']} | "
                f"{d['G2']['margin_irap']:+.4f} [{d['G2']['margin_irap_low_95']:+.4f}] {d['G2']['families_positive']}/7"
                f" | {d['G3']['ap_minus_h0_e050']:+.4f} [{d['G3']['low_95']:+.4f}] | {d['G4']['median_px']:.3f} "
                f"(H0 {d['G4']['h0_e050_median_px']:.3f}) | {'yes' if all(c['gates'].values()) else 'no'} |")
        fallback = " (fallback: no candidate passes)" if det["fallback"] else ""
        lines += ["", "## Selections", "",
                  f"- **H\\*** (detector): `{det['selected']}`{fallback}. {det['reason']}",
                  f"- **H_I** (strength): `{stg.get('selected')}`, status **{stg['status']}**. {stg['reason']}", "",
                  ("Selected on the seven open development families that also informed diagnosis and design; a "
                   "winner's scores may be optimistic. I_ref is a potential-derived A7 peak height at one dose. The "
                   "scientific reading stays PENDING until the agent has verified this evidence.")]
    write_json(out / "decision.json", {
        "stage": STAGE, "engineering": engineering, "scientific_decision": "PENDING",
        "detector": summary["selection"]["detector"]["selected"] if summary else None,
        "strength": summary["selection"]["strength"].get("selected") if summary else None,
        "strength_status": summary["selection"]["strength"]["status"] if summary else None,
        "reason": "the agent verifies the evidence and both selections before Stage 3B"}, roots)
    write_text(out / "REPORT.md", "\n".join(lines) + "\n", roots)
    write_json(out / "stage.json", {"stage": STAGE, "title": TITLE, "run_id": out.name, "engineering": engineering,
                                    "scientific_decision": "PENDING", "checks": list(checks.rows.values()),
                                    "failure": failure[-4000:] if failure else ""}, roots)
