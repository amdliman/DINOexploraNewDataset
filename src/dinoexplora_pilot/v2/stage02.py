"""V2 Stage 2 (``probe``): find a detector that uses the frame, with existing encoders (GPU fits, CPU scoring).

Two phases, one GPU job each (``slurm/v2_stage02_probe.sbatch``):

- ``design`` (the immutable pretrained encoder only). Blocks 2, 5, 8 and 11 are extracted once and cached. Every
  readout of ``probe.readouts`` is fitted from its canonical start with V1's protocol (keyed order, batch 64, AdamW,
  train-only positive weight, masked BCE, IEEE FP32 heads) and read at each budget of ``probe.epochs``. Each head is
  scored on the 525 V1 validation frames beside its mean-map prior and the Stage 1 wrong-frame control (same
  derangement), with whole-family bootstrap intervals, the 256-offset counts, multi-peak patches, input-shift
  fixtures, and overfit / permuted-label diagnostics. The predeclared rule then selects a readout and writes
  ``readout_protocol.json``; it is *provisional* when no DINO readout meets the content target.
- ``snapshots``. The frozen readout of a design job is refitted from its canonical start on the pretrained encoder and
  the 8 V1 EMA snapshots (two arms x two seeds x epochs 5 and 10), scored with the same controls, then paired SSL
  contrasts and the minimum detectable effect with that readout.

Outputs in ``reports/v2/stage_02/``: ``checks.csv``, ``stage.json`` and ``probe_matrix.csv`` (rewritten by each
phase), ``readout_protocol.json`` (design) and ``design/`` or ``snapshots/`` with the phase's tables, heads, exports
and figures. Feature caches go to ``outputs/runs/v2/<probe.run_id>/features/``.

.. code-block:: python

    run_probe("configs/pilot_v2.yaml", "design")
    run_probe("configs/pilot_v2.yaml", "snapshots", "reports/v2/stage_02/job_123/readout_protocol.json")
"""

import json
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from statistics import NormalDist
from typing import Any

import numpy as np
import pandas as pd
import torch
from matplotlib.colors import PowerNorm
from torch import Tensor, nn

from dinoexplora_pilot import stage06
from dinoexplora_pilot.audit import sha256_file
from dinoexplora_pilot.backbone import build_backbone
from dinoexplora_pilot.detection import FrameScore, candidates, ranked_matches, score_frame, write_exports
from dinoexplora_pilot.probe import FreshFit, head_scope, predict, probe_order, tensor_sha256
from dinoexplora_pilot.probe_budget import heatmaps
from dinoexplora_pilot.probe_targets import geometric_mask
from dinoexplora_pilot.reporting import CheckRow
from dinoexplora_pilot.stage04 import BLUE, GREEN, ORANGE, VERMILLION, _bare, _canvas
from dinoexplora_pilot.v2 import cohort, controls, features, readouts, stage01
from dinoexplora_pilot.v2.alignment import shift_padded
from dinoexplora_pilot.v2.common import clean, fingerprint, now_utc, write_csv, write_json, write_stage
from dinoexplora_pilot.v2.evidence import Ledger
from dinoexplora_pilot.v2.metrics import LevelAP, offset_ids, ranked_ap, reference_offset_ids
from dinoexplora_pilot.views import StackCache, log_window, preprocess

TITLE = "Find a detector that uses the frame, with existing encoders"
PHASES = ("design", "snapshots")
SPLITS = ("train", "validation")
COMMAND = ("/pscratch/sd/i/iman/0_conda/DINOexploraNewDataset/bin/python -m dinoexplora_pilot.v2 probe "
           "--config configs/pilot_v2.yaml --phase {phase}")
PATCH_PX = 16
CONTROL = ("affine_b11", 5)                 # the V1 last-block affine detector at V1's budget
SHOWN = ("poisson_only_seed0_epoch005", "physical_fixed_seed0_epoch005")   # snapshot rows of the panels
COLOR = stage01.COLOR | {"affine": BLUE, "decoder": "#7b4fd1", "image_fcn": "#6b6b6b"}
SELECTION_RULE = ("among selectable readouts meeting the content target, highest pooled validation AP, then P@100, "
                  "then fewer parameters, then fewer updates; without any, the same order over every selectable "
                  "readout, and the selection is provisional")


# ---------------------------------------------------------------------------------------------------------------------
# One phase's inputs
# ---------------------------------------------------------------------------------------------------------------------


@dataclass
class Run:
    """Configuration, verified frames, targets, model inputs and the accumulators of one phase.

    .. code-block:: python

        run = load_run("configs/pilot_v2.yaml", "design", torch.device("cuda"))
    """

    ctx: stage01.Context
    s6: stage06.Settings
    phase: str
    device: torch.device
    precision: str
    stacks: StackCache
    frames: dict[str, pd.DataFrame]
    donor_of: dict[str, dict[str, str]]
    images: dict[str, Tensor]
    targets: dict[str, tuple[Tensor, Tensor]]
    families: list[str]
    weights: np.ndarray
    panels: list[str]
    train_panels: list[str]
    ledger: Ledger = field(default_factory=Ledger)
    scored: stage01.Scored = field(default_factory=stage01.Scored)
    timings: dict[str, float] = field(default_factory=dict)
    top16: list[int] = field(default_factory=list)

    @property
    def p(self) -> dict[str, Any]:
        """The ``probe`` section of the V2 configuration."""
        return self.ctx.cfg["probe"]

    @property
    def stage(self) -> Path:
        """``reports/v2/stage_02``."""
        return self.ctx.roots.stage_dir(2)

    @property
    def out(self) -> Path:
        """``reports/v2/stage_02/<phase>``."""
        return self.stage / self.phase

    @property
    def pos_weight(self) -> float:
        """V1's train-only positive weight."""
        return float(self.ctx.inputs.weight["pos_weight"])

    def log(self, text: str) -> None:
        """One progress line."""
        self.ctx.log(text)

    def identities(self) -> dict[str, Any]:
        """Input identities every fit and score of this stage shares.

        .. code-block:: python

            run.identities()["frames"]["validation"]
        """
        return {**{k: v for k, v in self.ctx.inputs.identities.items() if isinstance(v, str)},
                "a7_identity_key": self.ctx.inputs.identities["a7_cache"]["identity_key"],
                "pos_weight": self.pos_weight, "i_g_edges": [float(e) for e in self.ctx.inputs.edges],
                "subset": self.p.get("subset"),
                "frames": {s: fingerprint(list(self.frames[s]["frame_id"])) for s in SPLITS}}


def load_run(config: Path | str, phase: str, device: torch.device, log: Callable[[str], None] = print) -> Run:
    """Read the verified V1 frames, A7 records and targets; fix the Stage 1 derangement; build the model inputs.

    Raises
    ------
    ValueError
        On an unknown phase, or a smoke subset that leaves a split without frames.

    .. code-block:: python

        run = load_run("configs/pilot_v2.yaml", "design", torch.device("cuda"))
    """
    if phase not in PHASES:
        raise ValueError(f"phase must be one of {PHASES}, not {phase!r}")
    ctx = stage01.load_context(config, log)
    p, s6 = ctx.cfg["probe"], stage06.settings(ctx.v1)
    inputs = ctx.inputs
    if p.get("subset"):
        # Smoke runs only: whole (angle, depth) cells, so every family keeps its wrong-frame donor.
        keep = inputs.frames["nominal_alpha_mrad"].isin(p["subset"]["alphas"]) & \
            inputs.frames["depth_A"].isin(p["subset"]["depths"])
        inputs.frames = inputs.frames[keep].reset_index(drop=True)
        inputs.panels = inputs.panels[inputs.panels["frame_id"].isin(set(inputs.frames["frame_id"]))]
    stage06.build_targets(inputs, s6)
    frames = {split: ctx.split(split) for split in SPLITS}
    if any(not len(f) for f in frames.values()):
        raise ValueError(f"no frames left in a split: {({s: len(f) for s, f in frames.items()})}")
    ledger = Ledger()
    w = ctx.cfg["controls"]["wrong_frame"]
    frozen_path = Path(p["stage1_verified"]) / "derangement.csv"
    frozen = pd.read_csv(frozen_path)
    donor_of = {}
    for split in SPLITS:
        donors = controls.derangement(frames[split]["family_id"], ctx.cfg["cohort"]["version"], int(w["seed"]),
                                      str(w["purpose"]))
        saved = frozen[frozen["split"] == split].set_index("family_id")["donor_family_id"].to_dict()
        ledger.add("controls", "wrong-frame derangement equals Stage 1's frozen derangement", split,
                   json.dumps(saved, sort_keys=True), json.dumps(donors, sort_keys=True), source=frozen_path)
        donor_of[split] = controls.donor_frames(frames[split], donors)
    started = time.time()
    stacks = StackCache(int(float(ctx.v1["views"]["cache_bytes"])))
    images = {split: features.model_inputs(frames[split], stacks, s6.extraction_batch) for split in SPLITS}
    targets = {split: stage06.target_tensors(inputs, frames[split], device) for split in SPLITS}
    families = sorted(frames["validation"]["family_id"].unique())
    b = p["bootstrap"]
    weights = np.vstack([np.ones(len(families)),
                         cohort.family_weights(len(families), int(b["draws"]), int(b["seed"]), str(b["purpose"]))])
    panels = inputs.panels
    run = Run(ctx, s6, phase, device, stage06.feature_precision(device.type, s6.feature_precision), stacks, frames,
              donor_of, images, targets, families, weights,
              list(panels.loc[panels["split"] == "validation", "frame_id"]),
              list(panels.loc[panels["split"] == "train", "frame_id"]), ledger)
    run.top16 = [int(o) for o in json.loads((Path(p["stage0_verified"]) / "cohort_plan.json").read_text())[
        "offsets"]["top16"]]
    run.timings["inputs_s"] = time.time() - started + ctx.timings["inputs_s"]
    log(f"{phase}: {({s: len(f) for s, f in frames.items()})} frames, {len(families)} validation families, "
        f"device {device} ({run.precision}); model inputs in {time.time() - started:.0f} s")
    return run


def fresh_output(run: Run) -> None:
    """Move an earlier run's ``<phase>/`` folder aside (``<phase>.replaced_<UTC>``): every file under it is this run's.

    .. code-block:: python

        fresh_output(run)   # reports/v2/stage_02/design -> design.replaced_20261206T120000Z
    """
    if run.out.exists():
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        target = run.ctx.roots.guard(run.out.with_name(f"{run.phase}.replaced_{stamp}"))
        run.out.rename(target)
        run.log(f"moved the earlier {run.out} to {target}")


# ---------------------------------------------------------------------------------------------------------------------
# Features, fits and scores
# ---------------------------------------------------------------------------------------------------------------------


def encoder_tokens(run: Run, name: str, encoder: nn.Module, file_sha256: str
                   ) -> tuple[dict[str, dict[int, Tensor]], dict[str, Any]]:
    """Every cached block of one encoder for both splits: read from its keyed cache, or extracted, saved and re-read.

    .. code-block:: python

        tokens, info = encoder_tokens(run, "pretrained", original, cfg["backbone"]["weights_sha256"])
    """
    layers = [int(b) for b in run.p["layers"]]
    identity = features.encoder_identity(name, encoder, file_sha256, run.ctx.v1["backbone"])
    extraction = features.extraction_identity(run.device, run.precision, run.s6.extraction_batch)
    key, record = features.cache_record(identity, layers, {s: list(run.frames[s]["frame_id"]) for s in SPLITS},
                                        extraction)
    cache = features.FeatureCache(run.ctx.roots.runs / run.p["run_id"] / "features", run.ctx.roots)
    started = time.time()
    tokens = cache.load(name, key, record, run.device)
    info: dict[str, Any] = {"encoder": name, "cache_key": key, "directory": str(cache.directory(name, key)),
                            "state_sha256": identity["state_sha256"], "file_sha256": file_sha256}
    if tokens is None:
        tokens, timing = {}, {}
        for split in SPLITS:
            tokens[split], timing[split] = features.extract_layers(encoder, run.images[split], layers,
                                                                   run.s6.extraction_batch, run.device, run.precision)
        meta = cache.save(name, key, record, tokens, timing)
        back = cache.load(name, key, record, torch.device("cpu"))
        equal = all(torch.equal(back[s][b], tokens[s][b].cpu()) for s in SPLITS for b in layers)
        run.ledger.add("cache", "re-read cache equals the extracted tokens bitwise", name, True, equal,
                       source=Path(info["directory"]) / "meta.json")
        info |= {"source": "extracted", "timing": timing, "bytes": meta["bytes"]}
    else:
        meta = json.loads((cache.directory(name, key) / "meta.json").read_text())
        info |= {"source": "cache", "bytes": meta["bytes"], "timing": meta.get("timing", {})}
    info["seconds"] = time.time() - started
    run.log(f"  {name}: tokens {info['source']} ({info['bytes'] / 1e9:.2f} GB, key {key[:12]}) in "
            f"{info['seconds']:.0f} s")
    return tokens, info


def readout_inputs(run: Run, spec: Mapping[str, Any], tokens: Mapping[str, Mapping[int, Tensor]] | None
                   ) -> dict[str, Tensor]:
    """The tensor a readout reads per split: its blocks concatenated, or the model inputs for the image-only head.

    .. code-block:: python

        x = readout_inputs(run, {"head": "decoder", "layers": [11]}, tokens)
    """
    if spec["head"] == "image_fcn":
        return {s: run.images[s].to(run.device) for s in SPLITS}
    return {s: features.stacked(tokens[s], spec["layers"]) for s in SPLITS}


def fit_readout(run: Run, start: nn.Module, x: Mapping[str, Tensor], budgets: Sequence[int],
                target: tuple[Tensor, Tensor] | None = None) -> tuple[dict[int, nn.Module], pd.DataFrame,
                                                                       pd.DataFrame]:
    """One fresh fit from ``start`` with V1's keyed order and update rule, read at every budget (epochs).

    V1's ``fit_fresh`` loop, plus the pooled validation loss after each epoch and a frozen copy of the head at each
    budget: a shorter budget is exactly the prefix of a longer fit (the epoch order does not depend on the budget).

    Returns
    -------
    tuple[dict[int, nn.Module], pd.DataFrame, pd.DataFrame]
        The head at each budget, the per-update history (V1 columns) and the per-epoch curves.

    .. code-block:: python

        heads, history, curves = fit_readout(run, canonical, x, [5, 20])
    """
    s6, ids = run.s6, list(run.frames["train"]["frame_id"])
    position = {f: i for i, f in enumerate(ids)}
    y, m = run.targets["train"] if target is None else target
    yv, mv = run.targets["validation"]
    fit = FreshFit(start, s6.optimizer, run.device)
    rows: list[dict[str, Any]] = []
    curves: list[dict[str, Any]] = []
    heads: dict[int, nn.Module] = {}
    update = 0
    for epoch in range(max(budgets)):
        order = probe_order(ids, s6.order_seed, epoch)
        for begin in range(0, len(order), s6.batch):
            batch = order[begin:begin + s6.batch]
            index = torch.tensor([position[f] for f in batch], device=run.device)
            started = time.perf_counter()
            record = fit.step(x["train"][index], y[index], m[index], run.pos_weight)
            if run.device.type == "cuda":
                torch.cuda.synchronize(run.device)
            rows.append({"epoch": epoch, "update": update, "batch_size": len(batch), "batch_sha256": fingerprint(batch),
                         **record, "seconds": time.perf_counter() - started,
                         "state_sha256": tensor_sha256(fit.head)})
            update += 1
        sums = counts = 0.0
        for _, _, batch_sums, batch_counts in predict(fit.head, x["validation"], yv, mv, run.pos_weight, s6.batch):
            sums, counts = sums + sum(batch_sums), counts + sum(batch_counts)
        done = [r["loss"] for r in rows if r["epoch"] == epoch]
        curves.append({"epoch": epoch + 1, "updates": update, "train_batch_loss": float(np.mean(done)),
                       "validation_loss": sums / counts})
        if epoch + 1 in budgets:
            heads[epoch + 1] = readouts.frozen_copy(fit.head)
    return heads, pd.DataFrame(rows), pd.DataFrame(curves)


def frame_scores(run: Run, frames: pd.DataFrame, maps: np.ndarray, sums: Sequence[float], counts: Sequence[int]
                 ) -> list[FrameScore]:
    """V1 decoding (every eligible post-NMS maximum) and both matchers for each heatmap, with its loss sum.

    .. code-block:: python

        scores = frame_scores(run, run.frames["validation"], maps, sums, counts)
    """
    masks: dict[float, np.ndarray] = {}
    out = []
    for i, row in enumerate(frames[["frame_id", "alpha_eff_mrad"]].itertuples(index=False)):
        alpha = float(row.alpha_eff_mrad)
        if alpha not in masks:
            masks[alpha] = geometric_mask(alpha)
        found = candidates(maps[i], masks[alpha], run.ctx.decode)
        out.append(score_frame(row.frame_id, found, run.ctx.references[row.frame_id], run.ctx.decode,
                               float(sums[i]), int(counts[i])))
    return out


def family_draws(run: Run, tables: Mapping[str, Mapping[str, pd.DataFrame]]) -> dict[str, np.ndarray]:
    """AP and P@k of each control under the shared whole-family resamples (row 0: every family once).

    .. code-block:: python

        draws = family_draws(run, {"head": head_tables, "mean_map": prior_tables, "wrong_frame": wrong_tables})
    """
    index = {f: i for i, f in enumerate(run.families)}
    family_of = run.frames["validation"].set_index("frame_id")["family_id"].map(index)
    n, k = len(index), run.ctx.k
    out = {}
    for control, t in tables.items():
        events = t["ap_events"]
        family = events["frame_id"].astype(str).map(family_of).to_numpy()
        refs = np.bincount(t["references"]["frame_id"].astype(str).map(family_of).to_numpy(), minlength=n)
        out[f"ap_{control}"] = LevelAP(events["score"].to_numpy(), events["tp"].to_numpy(), family,
                                       refs.astype(np.float64), tp_levels_only=True).ap(run.weights)
        top = (events["rank"] < k).to_numpy()
        hits = np.bincount(family[top], weights=events["tp"].to_numpy()[top].astype(np.float64), minlength=n)
        taken = np.bincount(family[top], minlength=n).astype(np.float64)
        out[f"p_at_k_{control}"] = (run.weights @ hits) / (run.weights @ taken)
    return out


def offset_counts(tables: Mapping[str, pd.DataFrame], k: int) -> dict[str, np.ndarray]:
    """256 within-patch offset counts of the primary predictions (score >= 0.5) and of each frame's first k.

    .. code-block:: python

        counts = offset_counts(head_tables, 100)["top100"]
    """
    c = tables["candidates"]
    primary, top = c[c["primary"]], c[c["rank"] < k]
    return {"primary": np.bincount(offset_ids(primary["row"], primary["col"]), minlength=256),
            f"top{k}": np.bincount(offset_ids(top["row"], top["col"]), minlength=256)}


def multipeak(tables: Mapping[str, pd.DataFrame], k: int) -> dict[str, Any]:
    """Recovery of A7 references that share their 16 x 16 patch with another reference, against those alone.

    A reference is recovered when the ranked 2 px matcher pairs it with one of its frame's first ``k`` candidates.

    .. code-block:: python

        multipeak(head_tables, 100)["recall_shared_patch"]
    """
    refs = tables["references"][["frame_id", "ref_index", "row", "col"]].assign(
        frame_id=lambda t: t["frame_id"].astype(str))
    rows = np.clip(np.rint(refs["row"].to_numpy()), 0, 255).astype(np.int64)
    cols = np.clip(np.rint(refs["col"].to_numpy()), 0, 255).astype(np.int64)
    refs["patch"] = (rows // 16) * 16 + cols // 16
    refs["shared"] = refs.groupby(["frame_id", "patch"])["ref_index"].transform("size").to_numpy() > 1
    events = tables["ap_events"]
    hits = events[(events["rank"] < k) & events["tp"]]
    found = set(zip(hits["frame_id"].astype(str), hits["ref_index"].astype(int), strict=True))
    refs["recovered"] = [(f, int(r)) in found for f, r in zip(refs["frame_id"], refs["ref_index"], strict=True)]
    per_patch = refs[refs["shared"]].groupby(["frame_id", "patch"])["recovered"].sum()
    shared, alone = refs[refs["shared"]], refs[~refs["shared"]]
    return {"refs_shared_patch": len(shared), "recall_shared_patch": float(shared["recovered"].mean()) if len(shared)
            else None, "refs_alone": len(alone),
            "recall_alone": float(alone["recovered"].mean()) if len(alone) else None,
            "multi_reference_patches": len(per_patch),
            "patches_two_recovered": float((per_patch >= 2).mean()) if len(per_patch) else None}


def evaluate(run: Run, model: str, head: nn.Module, x: Mapping[str, Tensor]) -> dict[str, Any]:
    """Score one fitted head: training metrics and mean map, then validation head, mean-map prior and wrong frame.

    Appends the validation rows (pooled, per angle, depth band and family) to ``run.scored``.

    Returns
    -------
    dict[str, Any]
        ``train`` (pooled metrics), ``draws`` (:func:`family_draws`), ``offsets``, ``multipeak``, the mean map, the
        panel frames' heatmaps, the head's validation tables and the scoring seconds.

    .. code-block:: python

        result = evaluate(run, "pretrained/decoder_b11/e020", heads[20], x)
    """
    started, decode, k = time.time(), run.ctx.decode, run.ctx.k
    frames = run.frames["train"]
    maps, sums, counts = heatmaps(head, x["train"], *run.targets["train"], run.pos_weight, run.s6.batch)
    mean_map = maps.mean(axis=0, dtype=np.float64).astype(np.float32)
    train = controls.summarize(controls.evaluation_tables(frames[["frame_id"]],
                                                          frame_scores(run, frames, maps, sums, counts)),
                               k=k, n_bins=run.ctx.n_bins)
    del maps
    frames = run.frames["validation"]
    refs = {f: run.ctx.references[f] for f in frames["frame_id"]}
    maps, sums, counts = heatmaps(head, x["validation"], *run.targets["validation"], run.pos_weight, run.s6.batch)
    scores = frame_scores(run, frames, maps, sums, counts)
    lists = {s.frame_id: s.candidates for s in scores}
    prior = controls.shared_map_lists(mean_map, frames, decode)
    tables = {"head": run.scored.add(run.ctx, "validation", "head", model, frames, scores),
              "mean_map": run.scored.add(run.ctx, "validation", "mean_map", model, frames,
                                         controls.score_lists(frames, prior, refs, decode)),
              "wrong_frame": run.scored.add(run.ctx, "validation", "wrong_frame", model, frames,
                                            controls.score_lists(frames, lists, refs, decode,
                                                                 run.donor_of["validation"]))}
    draws = family_draws(run, tables)
    run.ledger.add("bootstrap", "family-resample point estimate equals the pooled AP", model,
                   run.scored.row("validation", "head", model)["ap"], float(draws["ap_head"][0]), 1e-9)
    panels = set(run.panels)
    return {"train": train, "draws": draws, "offsets": offset_counts(tables["head"], k),
            "multipeak": multipeak(tables["head"], k), "mean_map": mean_map, "tables": tables["head"],
            "panels": {f: maps[i] for i, f in enumerate(frames["frame_id"]) if f in panels},
            "seconds": time.time() - started}


def matrix_row(run: Run, model: str, result: Mapping[str, Any]) -> dict[str, Any]:
    """One ``probe_matrix.csv`` row: validation metrics, both controls, the content margin and its interval.

    .. code-block:: python

        row = matrix_row(run, "pretrained/affine_b11/e005", result)
    """
    margins = stage01.content_margins(run.scored, [model]).iloc[0]
    head, prior = run.scored.row("validation", "head", model), run.scored.row("validation", "mean_map", model)
    wrong = run.scored.row("validation", "wrong_frame", model)
    d = result["draws"]
    margin = d["ap_head"] - np.maximum(d["ap_mean_map"], d["ap_wrong_frame"])
    p_margin = d["p_at_k_head"] - np.maximum(d["p_at_k_mean_map"], d["p_at_k_wrong_frame"])
    low, high = np.percentile(margin[1:], [2.5, 97.5])
    target = float(run.p["content_target"]["ap_margin"])
    meets = bool(margins["ap_margin"] >= target and margins["families_positive"] > margins["families"] / 2)
    off = result["offsets"]
    row = {"train_ap": result["train"]["ap"], "train_p_at_k": result["train"]["p_at_k"],
           "train_heatmap_loss": result["train"]["heatmap_loss"],
           "validation_heatmap_loss": head["heatmap_loss"], "ap": head["ap"], "p_at_k": head["p_at_k"],
           "f1": head["f1"], "precision": head["precision"], "recall": head["recall"],
           "predictions": head["predictions"], "ap_mean_map": prior["ap"], "ap_wrong_frame": wrong["ap"],
           "p_at_k_mean_map": prior["p_at_k"], "p_at_k_wrong_frame": wrong["p_at_k"],
           "ap_margin": margins["ap_margin"], "ap_margin_low": float(low), "ap_margin_high": float(high),
           "ap_margin_sd": float(np.std(margin[1:], ddof=1)), "p_at_k_margin": margins["p_at_k_margin"],
           "p_at_k_margin_low": float(np.percentile(p_margin[1:], 2.5)),
           "p_at_k_margin_high": float(np.percentile(p_margin[1:], 97.5)),
           "families_positive": int(margins["families_positive"]), "families": int(margins["families"]),
           "meets_target": meets}
    for a in (1, 2, 4):
        try:
            row[f"ap_{a}mrad"] = run.scored.row("validation", "head", model, "nominal_alpha_mrad", str(a))["ap"]
        except KeyError:
            row[f"ap_{a}mrad"] = None
    for kind, counts in off.items():
        row[f"top16_share_{kind}"] = float(counts[run.top16].sum() / counts.sum()) if counts.sum() else None
    row |= {f"multipeak_{k_}": v for k_, v in result["multipeak"].items()}
    row["score_seconds"] = result["seconds"]
    return row


def offset_rows(model: str, offsets: Mapping[str, np.ndarray]) -> list[dict[str, Any]]:
    """Long-format 256-offset counts of one model (or of the references).

    .. code-block:: python

        rows = offset_rows("references", {"references": counts})
    """
    return [{"model": model, "kind": kind, "offset_id": i, "offset_row": i // 16, "offset_col": i % 16,
             "count": int(c)} for kind, counts in offsets.items() for i, c in enumerate(counts)]


def save_head_files(run: Run, folder: Path, name: str, head: nn.Module, mean_map: np.ndarray, readout_sha256: str
                    ) -> str:
    """Save a fitted head (state dict, digest, protocol) and its mean training map; return the head's SHA-256.

    .. code-block:: python

        save_head_files(run, run.out / "heads", "affine_b11_e005", head, mean_map, protocol_sha)
    """
    path = run.ctx.roots.guard(folder / f"{name}.pt")
    digest = stage06.save_head(head.cpu(), path, readout_sha256)
    mean_path = run.ctx.roots.guard(folder / f"{name}_mean_map.npy")
    np.save(mean_path, mean_map)
    return digest


def model_key(encoder: str, readout: str, epochs: int) -> str:
    """``<encoder>/<readout>/e<epochs:03d>``, the ``model`` label of every scored row.

    .. code-block:: python

        model_key("pretrained", "affine_b11", 5)   # 'pretrained/affine_b11/e005'
    """
    return f"{encoder}/{readout}/e{int(epochs):03d}"


# ---------------------------------------------------------------------------------------------------------------------
# Fixtures: input shifts and the selected readout's diagnostics
# ---------------------------------------------------------------------------------------------------------------------


def shift_fixtures(run: Run, encoder: nn.Module, heads: Mapping[str, tuple[Mapping[str, Any], nn.Module]]
                   ) -> pd.DataFrame:
    """Translate each validation panel frame by 0..max_px along rows and columns and follow every readout.

    The linear frame moves with zero counts in the vacated band (no wraparound); the beam/edge geometry and the A7
    references move with it (references leaving the eligible field are dropped). Per readout, axis and shift: pooled
    AP and P@k against the moved references, and how the first-k matches move: ``d = (p_s - shift) - p_0`` for each
    reference matched at shift 0 and at shift s. An equivariant detector keeps ``|d|`` near 0 at every shift; a
    detector locked to the 16 px patch grid lags behind and jumps at the patch boundary.

    .. code-block:: python

        table = shift_fixtures(run, original, {"selected": (spec, head), "affine_b11 e5": (control, v1_head)})
    """
    k, decode, top = run.ctx.k, run.ctx.decode, int(run.p["shift"]["max_px"])
    frames = run.frames["validation"].set_index("frame_id")
    cases = [(f, axis, s) for f in run.panels for axis in ("row", "col") for s in range(top + 1)]
    images = []
    for f, axis, s in cases:
        plane = run.stacks.plane(frames.loc[f].to_dict() | {"frame_id": f})[0]
        dr, dc = (s, 0) if axis == "row" else (0, s)
        images.append(preprocess(torch.from_numpy(shift_padded(plane, dr, dc))))
    images = torch.stack(images)
    layers = sorted({int(b) for spec, _ in heads.values() for b in spec["layers"]})
    tokens = features.extract_layers(encoder, images, layers, run.s6.extraction_batch, run.device,
                                     run.precision)[0] if layers else {}
    rows = []
    for label, (spec, head) in heads.items():
        x = images.to(run.device) if spec["head"] == "image_fcn" else features.stacked(tokens, spec["layers"])
        maps = []
        with torch.no_grad(), head_scope(run.device.type):
            for begin in range(0, len(x), run.s6.batch):
                maps.append(head(x[begin:begin + run.s6.batch])[1][:, 0].float().cpu().numpy())
        maps = np.concatenate(maps)
        pooled: dict[tuple[str, int], dict[str, list[Any]]] = {}
        base: dict[tuple[str, str], dict[int, np.ndarray]] = {}
        for (f, axis, s), heat in zip(cases, maps, strict=True):
            dr, dc = (s, 0) if axis == "row" else (0, s)
            geometry = shift_padded(geometric_mask(float(frames.loc[f, "alpha_eff_mrad"])), dr, dc, False)
            refs = run.ctx.references[f][["row", "col"]].to_numpy(np.float64) + (dr, dc)
            rr, cc = np.rint(refs[:, 0]).astype(int), np.rint(refs[:, 1]).astype(int)
            inside = (rr >= 0) & (rr < 256) & (cc >= 0) & (cc < 256)
            inside[inside] = geometry[rr[inside], cc[inside]]
            found = candidates(heat, geometry, decode)
            match, _ = ranked_matches(found[:, :2], refs[inside], decode.match_radius_px)
            entry = pooled.setdefault((axis, s), {"scores": [], "tp": [], "refs": [], "top_tp": [], "top_n": [],
                                                  "d": []})
            entry["scores"].append(found[:, 2])
            entry["tp"].append(match >= 0)
            entry["refs"].append(int(inside.sum()))
            entry["top_tp"].append(int((match[:k] >= 0).sum()))
            entry["top_n"].append(min(k, len(found)))
            # First-k predicted position of each original reference, moved back by the shift.
            original = np.flatnonzero(inside)
            hit = {int(original[r]): found[i, :2] - (dr, dc) for i, r in enumerate(match[:k]) if r >= 0}
            if s == 0:
                base[(f, axis)] = hit
            else:
                entry["d"] += [hit[r] - p0 for r, p0 in base[(f, axis)].items() if r in hit]
        for (axis, s), e in sorted(pooled.items()):
            d = np.array(e["d"]).reshape(-1, 2)
            along = d[:, 0 if axis == "row" else 1]
            rows.append({"readout": label, "axis": axis, "shift_px": s, "frames": len(run.panels),
                         "references": sum(e["refs"]),
                         "ap": ranked_ap(np.concatenate(e["scores"]), np.concatenate(e["tp"]), sum(e["refs"])),
                         "p_at_k": sum(e["top_tp"]) / max(1, sum(e["top_n"])), "matched_pairs": len(d),
                         "median_abs_displacement_px": float(np.median(np.hypot(*d.T))) if len(d) else
                         (0.0 if s == 0 else None),
                         "mean_along_axis_px": float(along.mean()) if len(d) else (0.0 if s == 0 else None),
                         "share_within_1px": float((np.hypot(*d.T) <= 1.0).mean()) if len(d) else
                         (1.0 if s == 0 else None)})
    return pd.DataFrame(rows)


def readout_diagnostics(run: Run, spec: Mapping[str, Any], start: nn.Module, x: Mapping[str, Tensor], epochs: int,
                        selected: Mapping[str, Any]) -> pd.DataFrame:
    """The prompt's checks of a readout that may miss the target: overfit a few paired frames; permute the labels.

    - **overfit**: the head trained on the training panel frames only (all of them every update) for
      ``diagnostics.overfit_updates`` updates, scored on those frames (pooled AP and P@k).
    - **permuted labels**: the full fit with every training frame given the Gaussian target and mask of its Stage 1
      wrong-frame donor (another family, same angle and depth), scored on the validation frames with the true labels.

    .. code-block:: python

        table = readout_diagnostics(run, spec, canonical, x, 20, selected_row)
    """
    rows = []
    train = run.frames["train"]
    pick = [i for i, f in enumerate(train["frame_id"]) if f in set(run.train_panels)]
    y, m = run.targets["train"]
    fit = FreshFit(start, run.s6.optimizer, run.device)
    index = torch.tensor(pick, device=run.device)
    started = time.time()
    for _ in range(int(run.p["diagnostics"]["overfit_updates"])):
        fit.step(x["train"][index], y[index], m[index], run.pos_weight)
    head = readouts.frozen_copy(fit.head)
    frames = train.iloc[pick].reset_index(drop=True)
    maps, sums, counts = heatmaps(head, x["train"][index], y[index], m[index], run.pos_weight, run.s6.batch)
    summary = controls.summarize(controls.evaluation_tables(frames[["frame_id"]],
                                                            frame_scores(run, frames, maps, sums, counts)),
                                 k=run.ctx.k, n_bins=run.ctx.n_bins)
    rows.append({"diagnostic": "overfit training panel frames", "frames": len(pick),
                 "updates": int(run.p["diagnostics"]["overfit_updates"]), "ap": summary["ap"],
                 "p_at_k": summary["p_at_k"], "heatmap_loss": summary["heatmap_loss"],
                 "reference_ap": None, "reference": "ideal Gaussian targets decode to AP 1 (Stage 1 ceiling)",
                 "seconds": time.time() - started})
    donor = run.donor_of["train"]
    position = {f: i for i, f in enumerate(train["frame_id"])}
    order = torch.tensor([position[donor[f]] for f in train["frame_id"]], device=run.device)
    started = time.time()
    heads, history, _ = fit_readout(run, start, x, [epochs], target=(y[order], m[order]))
    model = model_key("pretrained", f"{spec['name']}_permuted", epochs)
    result = evaluate(run, model, heads[epochs], x)
    head_row = run.scored.row("validation", "head", model)
    rows.append({"diagnostic": "labels permuted across families (wrong-frame donor targets)",
                 "frames": len(train), "updates": len(history), "ap": head_row["ap"], "p_at_k": head_row["p_at_k"],
                 "heatmap_loss": head_row["heatmap_loss"], "reference_ap": selected["ap"],
                 "reference": f"correctly paired fit {selected['model']}; its mean map AP {selected['ap_mean_map']:.5f}",
                 "seconds": time.time() - started + result["seconds"]})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# Selection and the readout protocol
# ---------------------------------------------------------------------------------------------------------------------


def select(matrix: pd.DataFrame) -> tuple[pd.Series, bool]:
    """The predeclared rule (:data:`SELECTION_RULE`).

    Returns
    -------
    tuple[pd.Series, bool]
        The selected row and whether the selection is provisional.

    .. code-block:: python

        chosen, provisional = select(matrix[matrix["encoder"] == "pretrained"])
    """
    pool = matrix[matrix["selectable"].astype(bool)]
    passing = pool[pool["meets_target"].astype(bool)]
    ranked = (passing if len(passing) else pool).sort_values(["ap", "p_at_k", "parameters", "updates"],
                                                             ascending=[False, False, True, True], kind="stable")
    return ranked.iloc[0], not len(passing)


def readout_protocol(run: Run, chosen: pd.Series, provisional: bool, matrix: pd.DataFrame, canonical_sha: str,
                     arch: Mapping[str, Any]) -> dict[str, Any]:
    """Everything a snapshot refit and its scoring must share; ``fingerprint`` of it is the readout SHA-256.

    .. code-block:: python

        protocol = readout_protocol(run, chosen, provisional, matrix, canonical_sha, arch)
    """
    s6, epochs = run.s6, int(chosen["epochs"])
    n = len(run.frames["train"])
    target = float(run.p["content_target"]["ap_margin"])
    status = "provisional" if provisional else "content-reading"
    candidates_table = matrix[matrix["selectable"].astype(bool)][
        ["readout", "epochs", "updates", "parameters", "ap", "p_at_k", "ap_margin", "ap_margin_low", "ap_margin_high",
         "families_positive", "families", "meets_target"]]
    return {
        "version": "v2-readout-protocol-v1",
        "name": f"v2r1-{chosen['readout']}-e{epochs:03d}",
        "status": status,
        "limitation": (f"no pretrained DINO readout met the content target (pooled AP >= {target} above both the "
                       "mean-map and wrong-frame controls, positive in a majority of the families); this is the best "
                       "development-AP readout, carried as provisional (prompt Stage 2 item 6)") if provisional else "",
        "readout": {"name": chosen["readout"], **dict(arch), "parameters": int(chosen["parameters"]),
                    "canonical_sha256": canonical_sha, "init": readouts.INIT_SCHEME},
        "fit": {"epochs": epochs, "effective_batch": s6.batch, "train_frames": n,
                "updates": epochs * math.ceil(n / s6.batch), "tail": "include",
                "order": {"scheme": "V1 probe_order: keyed permutation of the sorted training frame IDs per epoch",
                          "order_seed": s6.order_seed, "probe_seed": s6.probe_seed},
                "optimizer": {"name": "AdamW", **s6.optimizer, "schedule": "constant"},
                "loss": "V1 masked_bce_sum(pos_weight) / eligible pixels of the update's batch",
                "head_precision": stage06.head_spec(run.device)},
        "features": {"blocks_cached": [int(b) for b in run.p["layers"]], "normalization": features.NORMALIZATION,
                     "preprocessing": features.PREPROCESSING,
                     "extraction": features.extraction_identity(run.device, run.precision, s6.extraction_batch)},
        "scoring": {**run.ctx.decode.protocol(), "precision_at": run.ctx.k,
                    "controls": "mean training heatmap decoded per frame geometry; wrong frame = Stage 1 derangement"},
        "content_target": {"ap_margin": target, "families": "positive AP margin over both controls in a majority",
                           "met": not provisional},
        "selection": {"rule": SELECTION_RULE,
                      "candidates": candidates_table.to_dict(orient="records")},
        "inputs": run.identities(),
        "gpu_name": torch.cuda.get_device_name(run.device) if run.device.type == "cuda" else None,
        "design": {"model": chosen["model"], "head_sha256": chosen["head_sha256"], "ap": chosen["ap"],
                   "p_at_k": chosen["p_at_k"], "ap_margin": chosen["ap_margin"]},
    }


# ---------------------------------------------------------------------------------------------------------------------
# Figures (imshow origin "upper": x = col, y = row, detector pixels)
# ---------------------------------------------------------------------------------------------------------------------


def _color(name: str) -> str:
    return next((v for k, v in COLOR.items() if name.startswith(k)), COLOR["template"])


def _template(run: Run) -> pd.DataFrame:
    """Stage 1's validation template rows (525 frames) from its verified copy."""
    m = pd.read_csv(Path(run.p["stage1_verified"]) / "control_metrics.csv", keep_default_na=False, na_values=[""])
    return m[(m["split"] == "validation") & (m["model"] == "none")]


def readouts_figure(run: Run, matrix: pd.DataFrame, folder: Path) -> Path:
    """Validation AP and P@100 of every readout and budget beside its mean-map prior and wrong-frame control.

    .. code-block:: python

        readouts_figure(run, matrix, run.out / "figures")
    """
    fig, axes = _canvas(1, 2, width=7.0, height=3.8)
    template = _template(run)
    names = [f"{r.readout} e{r.epochs}" for r in matrix.itertuples()]
    x = np.arange(len(matrix))
    records = []
    for ax, metric, label in ((axes[0, 0], "ap", "pooled ranked AP (2 px)"), (axes[0, 1], "p_at_k", "P@100")):
        for offset, (column, alpha, hatch, legend) in zip((-0.27, 0.0, 0.27), (
                (metric, 1.0, "", "readout"), (f"{metric}_mean_map", 0.45, "//", "mean-map prior"),
                (f"{metric}_wrong_frame", 0.2, "xx", "wrong frame")), strict=True):
            ax.bar(x + offset, matrix[column], width=0.26, color=[_color(n) for n in matrix["readout"]], alpha=alpha,
                   hatch=hatch, edgecolor="white", label=legend)
            records += [{"metric": metric, "series": legend, "readout": n, "value": v}
                        for n, v in zip(names, matrix[column], strict=True)]
        for control, style in (("template", "-"), ("template_wrong_frame", ":")):
            v = float(template[(template["control"] == control) & (template["stratum"] == "all")][metric].iloc[0])
            ax.axhline(v, color=COLOR["template"], linestyle=style, linewidth=1.2,
                       label=f"{control.replace('_', ' ')} (Stage 1) {v:.4f}")
            records.append({"metric": metric, "series": control, "readout": "Stage 1", "value": v})
        ax.set_xticks(x, names, rotation=40, ha="right", fontsize=7)
        ax.set_ylabel(label)
        ax.legend(fontsize=6.5, frameon=False, ncol=2)
    fig.suptitle("Validation (pretrained encoder): each readout vs its mean-map prior and a wrong-family frame; "
                 "the calibrated vacuum-probe template as reference", fontsize=9)
    return stage01.save_figure(fig, records, "validation_readouts_aggregate", folder, run.ctx.roots)


def margins_figure(run: Run, matrix: pd.DataFrame, folder: Path, title: str, name: str) -> Path:
    """Pooled AP margin over the stronger control with its 95% family-bootstrap interval, against the target.

    .. code-block:: python

        margins_figure(run, matrix, run.out / "figures", "pretrained readouts", "validation_margins_aggregate")
    """
    fig, axes = _canvas(1, 1, width=7.5, height=0.32 * len(matrix) + 1.4)
    ax = axes[0, 0]
    y = np.arange(len(matrix))
    labels = [m.replace("/e0", " e") for m in matrix["model"]]
    color = [_color(r) for r in (matrix["readout"] if run.phase == "design" else matrix["encoder"])]
    ax.errorbar(matrix["ap_margin"], y, xerr=[matrix["ap_margin"] - matrix["ap_margin_low"],
                                              matrix["ap_margin_high"] - matrix["ap_margin"]],
                fmt="none", ecolor="0.6", capsize=3)
    ax.scatter(matrix["ap_margin"], y, c=color, zorder=3)
    for yi, r in zip(y, matrix.itertuples(), strict=True):
        ax.annotate(f"{r.families_positive}/{r.families}", (r.ap_margin_high, yi), xytext=(4, -3),
                    textcoords="offset points", fontsize=7)
    target = float(run.p["content_target"]["ap_margin"])
    ax.axvline(0, color="0.4", linewidth=1)
    ax.axvline(target, color=VERMILLION, linestyle="--", linewidth=1, label=f"target +{target}")
    ax.set(yticks=y, xlabel="AP − max(mean-map prior, wrong frame), 95% whole-family interval\n"
                            "(n/7: families with a positive margin)")
    ax.set_yticklabels(labels, fontsize=7)
    ax.invert_yaxis()
    ax.legend(fontsize=7, frameon=False)
    ax.set_title(f"Content margin on validation: {title}", fontsize=9)
    records = matrix[["model", "ap_margin", "ap_margin_low", "ap_margin_high", "families_positive"]].to_dict("records")
    return stage01.save_figure(fig, records, name, folder, run.ctx.roots)


def angle_figure(run: Run, matrix: pd.DataFrame, folder: Path) -> Path:
    """AP per convergence angle: each readout at its better budget, the template and its wrong frame (Stage 1).

    .. code-block:: python

        angle_figure(run, matrix, run.out / "figures")
    """
    fig, axes = _canvas(1, 1, width=5.6, height=3.6)
    ax, records = axes[0, 0], []
    best = matrix.sort_values("ap", ascending=False).drop_duplicates("readout").sort_index()
    template = _template(run)
    for control, style in (("template", "-"), ("template_wrong_frame", ":")):
        t = template[(template["control"] == control) & (template["stratum"] == "nominal_alpha_mrad")]
        values = [float(t[t["value"].astype(str) == str(a)]["ap"].iloc[0]) for a in (1, 2, 4)]
        ax.plot([1, 2, 4], values, style, color=COLOR["template"], marker="o", label=control.replace("_", " "))
        records += [{"series": control, "alpha_mrad": a, "ap": v} for a, v in zip((1, 2, 4), values, strict=True)]
    for r in best.itertuples():
        values = [getattr(r, f"ap_{a}mrad") for a in (1, 2, 4)]
        ax.plot([1, 2, 4], values, "-" if r.readout.startswith(("decoder", "image")) else "--",
                color=_color(r.readout), marker="o", label=f"{r.readout} e{r.epochs}")
        records += [{"series": f"{r.readout} e{r.epochs}", "alpha_mrad": a, "ap": v}
                    for a, v in zip((1, 2, 4), values, strict=True)]
    ax.set(xticks=[1, 2, 4], xticklabels=["1", "2", "4"], xlabel="nominal semiangle (mrad)",
           ylabel="pooled ranked AP (2 px)", title="Validation AP by convergence angle (template: Stage 1)")
    ax.legend(fontsize=6.5, frameon=False)
    return stage01.save_figure(fig, records, "validation_by_angle_aggregate", folder, run.ctx.roots)


def curves_figure(run: Run, curves: pd.DataFrame, folder: Path) -> Path:
    """Mean training batch loss and pooled validation loss after each epoch, per readout.

    .. code-block:: python

        curves_figure(run, curves, run.out / "figures")
    """
    fig, axes = _canvas(1, 2, width=4.6, height=3.4)
    for ax, column, label in ((axes[0, 0], "train_batch_loss", "mean training batch loss"),
                              (axes[0, 1], "validation_loss", "validation eligible-pixel BCE")):
        for readout, g in curves.groupby("readout", sort=False):
            ax.plot(g["epoch"], g[column], color=_color(readout), marker=".", label=readout,
                    linestyle="-" if readout.startswith(("decoder", "image")) else "--")
        for e in run.p["epochs"]:
            ax.axvline(e, color="0.8", linewidth=0.8)
        ax.set(xlabel="epoch (25 updates)", ylabel=label)
        ax.legend(fontsize=6.5, frameon=False)
    fig.suptitle("Fit curves on the pretrained encoder (weighted BCE, train-only positive weight)", fontsize=9)
    return stage01.save_figure(fig, curves.to_dict("records"), "fit_curves_aggregate", folder, run.ctx.roots)


def offsets_figure(run: Run, offsets: pd.DataFrame, shown: Sequence[str], folder: Path, name: str) -> Path:
    """16 x 16 maps of the within-patch offsets of each model's first-k candidates, and of the references.

    .. code-block:: python

        offsets_figure(run, offsets, ["pretrained/affine_b11/e005", ...], run.out / "figures", "offsets_aggregate")
    """
    kind = f"top{run.ctx.k}"
    series = [("references", "references")] + [(m, kind) for m in shown]
    fig, axes = _canvas(1, len(series), width=2.6, height=2.6)
    records = []
    image = None
    shares = []
    for model, k_ in series:
        g = offsets[(offsets["model"] == model) & (offsets["kind"] == k_)].sort_values("offset_id")
        shares.append(g["count"].to_numpy(np.float64) / max(1, g["count"].sum()))
    top = max(2 / 256, max(float(s.max()) for s in shares))
    for ax, (model, k_), share in zip(axes[0], series, shares, strict=True):
        image = ax.imshow(share.reshape(16, 16), cmap="Blues", norm=PowerNorm(0.5, vmin=0, vmax=top))
        ax.set_title(f"{model.replace('/e0', ' e')}\nmax share {share.max():.3f}", fontsize=7)
        _bare(ax)
        records += [{"model": model, "kind": k_, "offset_id": i, "share": float(v)} for i, v in enumerate(share)]
    fig.colorbar(image, ax=list(axes[0]), shrink=0.8, label="share, square-root scale (uniform 1/256 = 0.0039)")
    fig.suptitle(f"Within-patch offsets 16·(row mod 16) + (col mod 16) of the first {run.ctx.k} validation candidates "
                 "per frame (rows: row mod 16, cols: col mod 16)", fontsize=8.5)
    return stage01.save_figure(fig, records, name, folder, run.ctx.roots)


def shift_figure(run: Run, table: pd.DataFrame, folder: Path) -> Path:
    """AP and median displacement error against the input shift, along rows and columns, for each readout.

    .. code-block:: python

        shift_figure(run, shift_table, run.out / "figures")
    """
    fig, axes = _canvas(2, 2, width=4.4, height=2.9)
    palette = dict(zip(table["readout"].unique(), (BLUE, VERMILLION, COLOR["image_fcn"], GREEN), strict=False))
    for col, axis in enumerate(("row", "col")):
        for readout, g in table[table["axis"] == axis].groupby("readout", sort=False):
            axes[0, col].plot(g["shift_px"], g["ap"], marker=".", color=palette[readout], label=readout)
            axes[1, col].plot(g["shift_px"], g["median_abs_displacement_px"], marker=".", color=palette[readout],
                              label=readout)
        axes[0, col].set(title=f"shift along {axis}s", ylabel="pooled AP (moved references)")
        axes[1, col].set(xlabel="input shift (px); 16 px = one patch", ylabel="median |(p_s − s) − p_0| (px)")
        for ax in axes[:, col]:
            ax.axvline(PATCH_PX, color="0.85", linewidth=0.8)
            ax.legend(fontsize=6.5, frameon=False)
    fig.suptitle(f"Input-shift fixture: {len(run.panels)} validation panel frames moved 0–{run.p['shift']['max_px']} px; "
                 "an equivariant readout keeps AP flat and its matched centers move with the input", fontsize=8.5)
    return stage01.save_figure(fig, table.to_dict("records"), "shift_fixtures_aggregate", folder, run.ctx.roots)


def panel_figures(run: Run, rows: Sequence[tuple[str, Mapping[str, np.ndarray]]], folder: Path, prefix: str
                  ) -> list[Path]:
    """Side by side for each validation panel frame and each shown model: input with A7 centers, Gaussian target,
    prediction with its first-k candidates (TP green, FP red), and residual prediction − target (eligible pixels).

    .. code-block:: python

        panel_figures(run, [("V1 affine b11 e5", maps_control), ("selected", maps_selected)], folder, "design")
    """
    paths = []
    frames = run.frames["validation"].set_index("frame_id")
    k = run.ctx.k
    for fid in run.panels:
        row = frames.loc[fid].to_dict() | {"frame_id": fid}
        window = log_window(torch.from_numpy(run.stacks.plane(row)[0])).numpy()
        target, eligible = run.ctx.inputs.targets[fid]
        refs = run.ctx.references[fid]
        rc = refs[["row", "col"]].to_numpy()
        geometry = geometric_mask(float(row["alpha_eff_mrad"]))
        fig, axes = _canvas(len(rows), 4, width=2.6, height=2.75)
        records: list[dict[str, Any]] = []
        for r, (label, maps) in enumerate(rows):
            heat = maps[fid]
            found = candidates(heat, geometry, run.ctx.decode)
            scored = score_frame(fid, found, refs, run.ctx.decode)
            ax = axes[r, 0]
            ax.imshow(window, cmap="gray", vmin=0, vmax=1)
            ax.scatter(rc[:, 1], rc[:, 0], s=9, facecolors="none", edgecolors=BLUE, linewidths=0.5)
            ax.set_title(f"input + A7 ({len(rc)})", fontsize=7)
            ax.set_ylabel(label, fontsize=7)
            axes[r, 1].imshow(np.ma.masked_array(target, ~eligible), cmap="Blues", vmin=0, vmax=1)
            axes[r, 1].set_title("Gaussian target (grey: excluded)", fontsize=7)
            ax = axes[r, 2]
            ax.imshow(np.ma.masked_array(heat, ~geometry), cmap="Blues", vmin=float(np.percentile(heat[geometry], 1)),
                      vmax=float(np.percentile(heat[geometry], 99.5)))
            tp, fp = stage01._top_marks(ax, found, scored.ranked[0], k)
            ax.set_title(f"prediction; first {k}: TP {tp}, FP {fp}", fontsize=7)
            ax.legend(fontsize=5, loc="upper right")
            residual = np.ma.masked_array(heat - target, ~eligible)
            limit = float(np.abs(residual).max()) or 1.0
            axes[r, 3].imshow(residual, cmap="RdBu_r", vmin=-limit, vmax=limit)
            axes[r, 3].set_title(f"prediction − target (±{limit:.2f})", fontsize=7)
            for ax in axes[r]:
                ax.set_xticks([])
                ax.set_yticks([])
            records += [{"model": label, "rank": i, "row": a, "col": b, "score": s, "ranked_ref": int(m)}
                        for i, ((a, b, s), m) in enumerate(zip(found[:k], scored.ranked[0][:k], strict=True))]
        fig.suptitle(f"validation · {fid} · {row['pretty_formula']} · α {row['nominal_alpha_mrad']} mrad · "
                     f"{row['depth_A']} Å", fontsize=8.5)
        paths.append(stage01.save_figure(fig, records, f"{prefix}_{stage06.safe_id(fid)}_panel", folder,
                                         run.ctx.roots))
    return paths


# ---------------------------------------------------------------------------------------------------------------------
# Phase 1: design on the pretrained encoder
# ---------------------------------------------------------------------------------------------------------------------


def head_timing(run: Run, start: nn.Module, x: Tensor, updates: int = 5) -> float:
    """Median seconds per head update over ``updates`` updates on the first batch (a discarded copy; preflight).

    .. code-block:: python

        head_timing(run, canonical, x["train"])
    """
    fit = FreshFit(start, run.s6.optimizer, run.device)
    y, m = run.targets["train"]
    n = min(run.s6.batch, len(x))
    seconds = []
    for _ in range(updates):
        started = time.perf_counter()
        fit.step(x[:n], y[:n], m[:n], run.pos_weight)
        if run.device.type == "cuda":
            torch.cuda.synchronize(run.device)
        seconds.append(time.perf_counter() - started)
    return float(np.median(seconds[2:] if len(seconds) > 2 else seconds))


def v1_control_checks(run: Run, history: pd.DataFrame, matrix: pd.DataFrame) -> None:
    """affine_b11 must reproduce the verified V1 Stage 6 fit (5 epochs) and the probe-budget 20-epoch fit.

    Same batches, per-update loss within V1's ``loss_rel`` and validation AP within the tolerance pass; bitwise
    equality of the head state is recorded.

    .. code-block:: python

        v1_control_checks(run, history, matrix)
    """
    c = run.p["v1_control"]
    rel = float(run.ctx.v1["detector"]["check"]["tolerances"]["loss_rel"])
    budget = pd.read_csv(Path(c["probe_budget_verified"]) / "fit_history.csv")
    sources = {5: Path(c["stage06_verified"]) / "head_fit.csv", 20: Path(c["probe_budget_verified"]) / "fit_history.csv"}
    for epochs in run.p["epochs"]:
        epochs = int(epochs)
        if epochs not in (5, 20):
            continue
        verified = pd.read_csv(sources[5]) if epochs == 5 else budget[budget["budget_epochs"] == 20]
        verified = verified.reset_index(drop=True)
        ours = history[history["update"] < len(verified)].reset_index(drop=True)
        same = len(ours) == len(verified) and list(ours["batch_sha256"]) == list(verified["batch_sha256"])
        diff = float(np.max(np.abs(ours["loss"].to_numpy() - verified["loss"].to_numpy())
                            / np.abs(verified["loss"].to_numpy()))) if same else math.inf
        scope = f"affine_b11, {epochs} epochs"
        run.ledger.add("v1_control", "same batches as the verified V1 fit", scope, True, same, source=sources[epochs])
        run.ledger.add("v1_control", "per-update loss equals the verified V1 fit (max relative difference)", scope,
                       0.0, diff, rel, source=sources[epochs])
        state = ours["state_sha256"].iloc[-1] if len(ours) else ""
        expected = c["head_sha256"][epochs]
        run.ledger.add("v1_control", "head state bitwise equal to the verified V1 head", scope, expected, None,
                       note=f"ours {state[:16]}, equal {state == expected}")
        row = matrix[(matrix["readout"] == "affine_b11") & (matrix["epochs"] == epochs)].iloc[0]
        run.ledger.add("v1_control", "validation AP of the reproduced V1 head", scope,
                       float(c["validation_ap"][epochs]), float(row["ap"]), float(c["tolerance"]))


def run_design(run: Run) -> dict[str, Any]:
    """Phase 1: every readout on the pretrained encoder, the fixtures, the selection and ``readout_protocol.json``.

    .. code-block:: python

        result = run_design(load_run(config, "design", torch.device("cuda")))
    """
    fresh_output(run)
    p, roots, out = run.p, run.ctx.roots, run.out
    figures, heads_dir = out / "figures", out / "heads"
    layers = [int(b) for b in p["layers"]]
    original, report = build_backbone(run.ctx.v1["backbone"], run.device)
    started = time.time()
    grid = features.grid_check(original, run.images["train"][:run.s6.extraction_batch], layers, run.device,
                               run.precision)
    for name in ("square", "crop"):
        for block, shape in grid[f"{name}_shapes"].items():
            run.ledger.add("grid", f"block tokens on the known {name} input: [B, 384, rows, cols]", f"block {block}",
                           json.dumps(grid[f"expected_{name}"]), json.dumps(shape))
    run.ledger.add("grid", "block 11 of get_intermediate_layers equals V1 patch_features (max |difference|)",
                   "first training batch", 0.0, grid["v1_last_block_max_abs_diff"], 1e-5)
    tokens, cache_info = encoder_tokens(run, "pretrained", original, run.ctx.v1["backbone"]["weights_sha256"])
    run.timings["features_s"] = time.time() - started
    starts = {spec["name"]: readouts.canonical(spec, p, run.s6.probe_seed) for spec in p["readouts"]}
    timing = {}
    for spec in p["readouts"]:
        x = readout_inputs(run, spec, tokens)["train"]
        timing[spec["name"]] = head_timing(run, starts[spec["name"]], x)
        del x
    preflight = {"phase": "design", "written_utc": now_utc(), "device": str(run.device),
                 "gpu_name": torch.cuda.get_device_name(run.device) if run.device.type == "cuda" else None,
                 "feature_precision": run.precision, "weights": {"file_sha256": report["sha256"],
                                                                 "state_sha256": cache_info["state_sha256"]},
                 "grid": grid, "cache": cache_info, "head_seconds_per_update": timing,
                 "canonical_sha256": {n: tensor_sha256(h) for n, h in starts.items()},
                 "parameters": {n: readouts.parameters(h) for n, h in starts.items()},
                 "inputs": run.identities(), "inputs_s": run.timings["inputs_s"]}
    write_json(out / "preflight.json", preflight, roots)
    run.ledger.add("gpu", "GPU model equals the V1 Stage 6 protocol GPU", str(run.device), p["gpu_name"],
                   preflight["gpu_name"])
    run.log(f"preflight: {preflight['gpu_name']}, head s/update { {k: round(v, 4) for k, v in timing.items()} }")

    # Fits and scores, in the comparison order.
    rows, histories, curves, offsets, results, fitted = [], [], [], [], {}, {}
    for spec in p["readouts"]:
        name, started = spec["name"], time.time()
        x = readout_inputs(run, spec, tokens)
        heads, history, curve = fit_readout(run, starts[name], x, [int(e) for e in p["epochs"]])
        fit_s = time.time() - started
        histories.append(history.assign(readout=name))
        curves.append(curve.assign(readout=name))
        per_update = float(history["seconds"].iloc[2:].median()) if len(history) > 2 else float(
            history["seconds"].median())
        for epochs, head in heads.items():
            model = model_key("pretrained", name, epochs)
            result = evaluate(run, model, head, x)
            updates = int(curve.loc[curve["epoch"] == epochs, "updates"].iloc[0])
            rows.append({"phase": "design", "encoder": "pretrained", "readout": name, "head": spec["head"],
                         "layers": "-".join(str(b) for b in spec["layers"]) or "image",
                         "selectable": bool(spec.get("selectable", True)), "epochs": epochs, "updates": updates,
                         "model": model, "parameters": readouts.parameters(head), "s_per_update": per_update,
                         "fit_seconds": fit_s, **matrix_row(run, model, result),
                         "head_sha256": tensor_sha256(head), "canonical_sha256": tensor_sha256(starts[name]),
                         "cache_key": "" if spec["head"] == "image_fcn" else cache_info["cache_key"]})
            offsets += offset_rows(model, result["offsets"])
            results[(name, epochs)] = result
            fitted[(name, epochs)] = head
            r = rows[-1]
            run.log(f"  {model}: AP {r['ap']:.5f} (prior {r['ap_mean_map']:.5f}, wrong {r['ap_wrong_frame']:.5f}; "
                    f"margin {r['ap_margin']:+.5f} [{r['ap_margin_low']:+.5f}, {r['ap_margin_high']:+.5f}], "
                    f"{r['families_positive']}/{r['families']} families), P@{run.ctx.k} {r['p_at_k']:.4f}, "
                    f"train AP {r['train_ap']:.5f} ({fit_s:.0f} s fit, {result['seconds']:.0f} s score)")
        del x
        if run.device.type == "cuda":
            torch.cuda.empty_cache()
    matrix = pd.DataFrame(rows)
    run.timings["fits_and_scores_s"] = sum(r["score_seconds"] for r in rows) + sum(
        h["seconds"].sum() for h in histories)
    history = pd.concat(histories, ignore_index=True)
    v1_control_checks(run, history[history["readout"] == CONTROL[0]], matrix)
    updates = max(int(e) for e in p["epochs"]) * math.ceil(len(run.frames["train"]) / run.s6.batch)
    for name, g in history.groupby("readout", sort=False):
        run.ledger.add("fits", "updates of the fit (longest budget)", name, updates, len(g))
        run.ledger.add("fits", "every update loss finite", name, True, bool(np.isfinite(g["loss"]).all()))

    # Selection and the readout protocol.
    chosen, provisional = select(matrix)
    spec = next(s for s in p["readouts"] if s["name"] == chosen["readout"])
    arch = readouts.architecture(spec, p)
    protocol = readout_protocol(run, chosen, provisional, matrix, chosen["canonical_sha256"], arch)
    readout_sha = fingerprint(protocol)
    write_json(run.stage / "readout_protocol.json", {"readout_sha256": readout_sha, "fixed_utc": now_utc(),
                                                     "protocol": protocol}, roots)
    matrix["selected"] = matrix["model"] == chosen["model"]
    run.log(f"selected {protocol['name']} ({protocol['status']}), readout {readout_sha[:12]}")

    # Fixtures and diagnostics of the selected readout, the V1 control and the image-only detector.
    started = time.time()
    fcn = matrix[matrix["head"] == "image_fcn"].sort_values("ap", ascending=False)
    control = CONTROL[1] if CONTROL[1] in {int(e) for e in p["epochs"]} else min(int(e) for e in p["epochs"])
    shown = {f"{CONTROL[0]} e{control} (V1)": (CONTROL[0], control),
             f"{chosen['readout']} e{int(chosen['epochs'])} (selected)": (chosen["readout"], int(chosen["epochs"]))}
    if len(fcn):
        shown[f"image_fcn e{int(fcn.iloc[0]['epochs'])}"] = ("image_fcn", int(fcn.iloc[0]["epochs"]))
    specs = {s["name"]: s for s in p["readouts"]}
    shift = shift_fixtures(run, original, {label: (specs[n], fitted[(n, e)]) for label, (n, e) in shown.items()})
    run.timings["shift_s"] = time.time() - started
    started = time.time()
    x = readout_inputs(run, spec, tokens)
    diagnostics = readout_diagnostics(run, spec, starts[spec["name"]], x, int(chosen["epochs"]), chosen)
    del x
    run.timings["diagnostics_s"] = time.time() - started
    for r in diagnostics.itertuples():
        run.ledger.add("diagnostics", r.diagnostic, f"{chosen['readout']}, {r.updates} updates", r.reference, None,
                       note=f"AP {r.ap:.5f}, P@{run.ctx.k} {r.p_at_k:.4f}")
    for label, g in shift[shift["shift_px"] > 0].groupby("readout", sort=False):
        run.ledger.add("shift", f"input shifts 1-{p['shift']['max_px']} px: largest median matched-center "
                       "displacement and the AP range", label, None, None,
                       note=f"median |d| max {g['median_abs_displacement_px'].max():.2f} px; AP "
                            f"{g['ap'].min():.4f}-{g['ap'].max():.4f}")
    for r in matrix.itertuples():
        run.ledger.add("multipeak", f"first-{run.ctx.k} recall of references sharing a patch vs alone", r.model,
                       None, None, note=f"{r.multipeak_recall_shared_patch:.4f} vs {r.multipeak_recall_alone:.4f}; "
                                        f"two recovered in {r.multipeak_patches_two_recovered:.4f} of "
                                        f"{r.multipeak_multi_reference_patches} multi-reference patches")

    # Saved heads, mean maps and the shown readouts' validation exports.
    head_sha = {}
    for (name, epochs), head in fitted.items():
        head_sha[(name, epochs)] = save_head_files(run, heads_dir, f"{name}_e{epochs:03d}", head,
                                                   results[(name, epochs)]["mean_map"], readout_sha)
    for name, epochs in dict.fromkeys(shown.values()):
        write_exports(results[(name, epochs)]["tables"],
                      roots.guard(out / "exports" / f"model=pretrained_{name}_e{epochs:03d}" / "split=validation"))
    run.ledger.add("fits", "saved head files equal the fitted heads", "all readouts", True,
                   all(head_sha[(r.readout, r.epochs)] == r.head_sha256 for r in matrix.itertuples()))

    # Figures.
    started = time.time()
    curves_t = pd.concat(curves, ignore_index=True)
    offsets_t = pd.DataFrame(offsets + offset_rows("references", {"references": np.bincount(reference_offset_ids(
        np.concatenate([run.ctx.references[f]["row"].to_numpy() for f in run.frames["validation"]["frame_id"]]),
        np.concatenate([run.ctx.references[f]["col"].to_numpy() for f in run.frames["validation"]["frame_id"]])),
        minlength=256)}))
    keys = [model_key("pretrained", n, e) for n, e in shown.values()]
    paths = [readouts_figure(run, matrix, figures),
             margins_figure(run, matrix[matrix["selectable"]], figures, "DINO readouts on the pretrained encoder",
                            "validation_margins_aggregate"),
             angle_figure(run, matrix, figures), curves_figure(run, curves_t, figures),
             offsets_figure(run, offsets_t, keys, figures, "validation_offsets_aggregate"),
             shift_figure(run, shift, figures)]
    paths += panel_figures(run, [(label, results[key]["panels"]) for label, key in shown.items()], figures, "design")
    run.timings["figures_s"] = time.time() - started

    # Budget measurements: decoder factor and feature cache, measured.
    affine = float(matrix.loc[matrix["readout"] == CONTROL[0], "s_per_update"].iloc[0])
    forward = cache_info.get("timing")
    budget = [{"item": f"feature forward ({len(layers)} blocks, {run.precision})",
               "value": sum(t["forward_seconds"] for t in forward.values()) / sum(map(len, run.frames.values()))
               if forward else None, "unit": "s/frame",
               "basis": f"measured when the pretrained cache was written ({cache_info['source']} in this job)"},
              {"item": "feature cache per encoder (4 blocks, float32)", "value": cache_info["bytes"] / 1e9,
               "unit": "GB", "basis": f"measured files, {sum(map(len, run.frames.values()))} frames"},
              {"item": "feature cache, pretrained + 8 snapshots", "value": 9 * cache_info["bytes"] / 1e9, "unit": "GB",
               "basis": "9 x the measured pretrained entry (Stage 0 planned 29.7 GB)"}]
    for r in matrix.drop_duplicates("readout").itertuples():
        budget.append({"item": f"head update: {r.readout}", "value": r.s_per_update, "unit": "s/update",
                       "basis": f"median over updates 3-{r.updates} (all when fewer)"})
        budget.append({"item": f"decoder_head_factor: {r.readout} / affine_b11", "value": r.s_per_update / affine,
                       "unit": "x", "basis": "measured (Stage 0 assumed 20)"})
        budget.append({"item": f"scoring: {r.readout}", "value": r.score_seconds, "unit": "s/head",
                       "basis": "train + validation decode, three validation controls, bootstrap"})

    # Tables and acceptance rows.
    tables = {"control_metrics": pd.DataFrame(run.scored.metrics), "fit_history": history, "fit_curves": curves_t,
              "offset_counts": offsets_t, "shift_fixtures": shift, "readout_diagnostics": diagnostics,
              "budget_measurements": pd.DataFrame(budget), "probe_checks": run.ledger.table(),
              "frame_counts": pd.concat(run.scored.counts, ignore_index=True)}
    written = {n: {"path": str(out / f"{n}.csv"), "sha256": write_csv(out / f"{n}.csv", t, roots)}
               for n, t in tables.items()}
    written["probe_matrix"] = {"path": str(run.stage / "probe_matrix.csv"),
                               "sha256": write_csv(run.stage / "probe_matrix.csv", matrix, roots)}
    ledger = run.ledger.table()
    counts = ledger["status"].value_counts().to_dict()
    status = stage06._status(counts.get("FAIL", 0) == 0, run.device)
    best = matrix[matrix["selectable"]].sort_values("ap", ascending=False).iloc[0]
    rows_ = [
        CheckRow("V2-02A", status,
                 "layer comparison (affine head on blocks 2/5/8/11), decoder comparison at block 11 and on blocks "
                 "2+5+8+11, an image-only FCN; each scored with its mean-map prior and the Stage 1 wrong-frame "
                 "control; shift and multi-peak fixtures; 256-offset counts; the V1 control reproduced",
                 f"{len(ledger)} ledger rows: {counts.get('PASS', 0)} PASS, {counts.get('RECORDED', 0)} RECORDED, "
                 f"{counts.get('FAIL', 0)} FAIL; best DINO readout {best['model']} AP {best['ap']:.5f}, margin "
                 f"{best['ap_margin']:+.5f} [{best['ap_margin_low']:+.5f}, {best['ap_margin_high']:+.5f}], "
                 f"{best['families_positive']}/{best['families']} families; selected {protocol['name']} "
                 f"({protocol['status']})",
                 run.identities(), [written[k]["path"] for k in written] + [str(pp) for pp in paths],
                 "" if run.device.type == "cuda" else "CPU run: the GPU job decides this check"),
        CheckRow("V2-02B", "PENDING",
                 "new paired validation scores of the pretrained encoder and the 8 V1 snapshots with the frozen readout",
                 "not run: the snapshot phase reads this design job's readout_protocol.json",
                 {"readout_sha256": readout_sha}, [str(run.stage / "readout_protocol.json")],
                 "submit the snapshots job after the design evidence is verified"),
    ]
    outcomes = {"selected": {"name": protocol["name"], "status": protocol["status"], "readout_sha256": readout_sha,
                             "limitation": protocol["limitation"]},
                "readouts": matrix[["model", "parameters", "updates", "ap", "p_at_k", "ap_mean_map", "ap_wrong_frame",
                                    "ap_margin", "ap_margin_low", "ap_margin_high", "families_positive",
                                    "meets_target", "train_ap"]].to_dict(orient="records"),
                "diagnostics": diagnostics.to_dict(orient="records"),
                "decoder_head_factor": {r["item"]: r["value"] for r in budget if r["item"].startswith("decoder")},
                "feature_cache_gb": {r["item"]: r["value"] for r in budget if "cache" in r["item"]}}
    write_stage(roots, 2, TITLE, rows_, {"phase": "design", "outcomes": outcomes, "departures": DEPARTURES,
                                         "preflight": str(out / "preflight.json"), "outputs": written,
                                         "figures": [str(pp) for pp in paths], "timings_s": run.timings,
                                         "next_action": {"command": COMMAND.format(phase="snapshots") +
                                                         " --protocol reports/v2/stage_02/job_<design job>/"
                                                         "readout_protocol.json",
                                                         "node": "one A100 (sbatch slurm/v2_stage02_probe.sbatch)"}})
    return {"checks": {r.id: r.status for r in rows_}, "phase_check": "V2-02A", "selected": outcomes["selected"],
            "outputs": written, "figures": [str(pp) for pp in paths]}


DEPARTURES = [
    ("fit grid: one fit per readout read at 5 and 20 epochs (125 and 500 updates): the keyed epoch order does not "
     "depend on the budget, so the 5-epoch head is exactly the prefix of the 20-epoch fit (V1 probe-budget evidence)"),
    ("decoder width 128 with two 3x3 token convolutions and upsampling widths 64/32/16/8; nearest 2x upsampling (expand "
     "+ reshape, deterministic on CUDA); the image-only FCN is 7 dilated 3x3 convolutions of width 32 (67 px receptive "
     "field) on the encoder's own 3-channel input"),
    ("'early, middle and late tokens together' = all four cached blocks 2, 5, 8 and 11"),
    ("every head uses V1's AdamW (lr 1e-3, constant), batch 64, positive weight, order seed and IEEE FP32 head scope; "
     "no learning-rate or loss search (a different loss would be a separate matched experiment)"),
    ("the selection pool is the DINO readouts at both budgets (12 heads); the image-only FCN is a diagnostic"),
    ("the content controls are Stage 1's: the head's mean training heatmap decoded with each frame's geometry, and the "
     "Stage 1 keyed cyclic family derangement; margins and their 95% intervals use 2,000 shared whole-family resamples"),
    ("the overfit and permuted-label diagnostics run for the selected readout whatever the outcome, so a miss needs no "
     "second job; 'earlier patch embeddings or shifted grids' (prompt item 5) are left for a follow-up if needed"),
]


# ---------------------------------------------------------------------------------------------------------------------
# Phase 2: the frozen readout on the pretrained encoder and the 8 V1 snapshots
# ---------------------------------------------------------------------------------------------------------------------


def load_protocol(run: Run, path: Path) -> dict[str, Any]:
    """Read a design job's ``readout_protocol.json`` and check its hash, inputs, GPU and (if present) SHA256SUMS.

    Raises
    ------
    ValueError
        If the recorded readout SHA-256 is not the fingerprint of the protocol.

    .. code-block:: python

        protocol = load_protocol(run, Path("reports/v2/stage_02/job_123/readout_protocol.json"))
    """
    record = json.loads(path.read_text())
    protocol = record["protocol"]
    if fingerprint(protocol) != record["readout_sha256"]:
        raise ValueError(f"{path}: readout_sha256 is not the fingerprint of its protocol")
    run.ledger.add("protocol", "readout SHA-256 is the fingerprint of the protocol", protocol["name"],
                   record["readout_sha256"], fingerprint(protocol), source=path)
    sums = path.parent / "SHA256SUMS"
    if sums.is_file():
        listed = {}
        for line in sums.read_text().splitlines():
            digest, name = line.split(maxsplit=1)
            listed[name.lstrip("*").removeprefix("./")] = digest
        for name in ("readout_protocol.json", "probe_matrix.csv", "stage.json"):
            run.ledger.add("protocol", f"{name} equals the design job's SHA256SUMS", path.parent.name,
                           listed.get(name), sha256_file(path.parent / name), source=sums)
    else:
        run.ledger.add("protocol", "design job SHA256SUMS", str(path.parent), None, None,
                       note="no SHA256SUMS beside the protocol (not a job snapshot)")
    ours = json.loads(json.dumps(clean(run.identities())))
    run.ledger.add("protocol", "inputs equal the design job's", protocol["name"],
                   json.dumps(protocol["inputs"], sort_keys=True), json.dumps(ours, sort_keys=True))
    gpu = torch.cuda.get_device_name(run.device) if run.device.type == "cuda" else None
    run.ledger.add("protocol", "GPU model equals the design job's", protocol["name"], protocol["gpu_name"], gpu)
    return record


def encoder_list(run: Run) -> pd.DataFrame:
    """The 8 V1 EMA snapshots (arm, seed, epochs 5 and 10) from the verified Stage 0 ``snapshots.csv``.

    .. code-block:: python

        encoder_list(run)[["encoder", "path", "file_sha256"]]
    """
    table = pd.read_csv(Path(run.p["stage0_verified"]) / "snapshots.csv", keep_default_na=False)
    snaps = table[table["kind"] == "snapshot"].copy()
    snaps["encoder"] = snaps["arm"] + "_seed" + snaps["seed"].astype(str) + "_" + snaps["milestone"]
    return snaps.sort_values(["arm", "seed", "milestone"]).reset_index(drop=True)


def paired_contrasts(run: Run, draws: Mapping[str, Mapping[str, np.ndarray]]) -> pd.DataFrame:
    """Seed-mean SSL contrasts at each milestone with whole-family intervals and the minimum detectable effect.

    ``physical - pretrained`` and ``physical - poisson`` (same seed) of AP and P@100; the SD of the 2,000 resampled
    seed means is scaled by ``sqrt(7 / n)`` to n families, and MDE = (z_0.975 + z_0.8) x SE (Stage 0's definition).

    .. code-block:: python

        contrasts = paired_contrasts(run, {"pretrained": d0, "physical_fixed_seed0_epoch005": d1, ...})
    """
    plan = run.ctx.cfg["planning"]
    z = NormalDist().inv_cdf(1 - plan["power"]["alpha"] / 2) + NormalDist().inv_cdf(plan["power"]["power"])
    seeds = sorted({int(e.split("_seed")[1].split("_")[0]) for e in draws if "_seed" in e})
    n_fam = len(run.families)
    design = {"development_7": n_fam, "fresh_validation": 14, "fresh_test": 28}
    rows = []
    for milestone in ("epoch005", "epoch010"):
        pairs = {"physical - pretrained": [(f"physical_fixed_seed{s}_{milestone}", "pretrained") for s in seeds],
                 "physical - poisson": [(f"physical_fixed_seed{s}_{milestone}", f"poisson_only_seed{s}_{milestone}")
                                        for s in seeds]}
        for name, pair in pairs.items():
            if not all(a in draws and b in draws for a, b in pair):
                continue
            for metric in ("ap", "p_at_k"):
                per_seed = np.stack([draws[a][f"{metric}_head"] - draws[b][f"{metric}_head"] for a, b in pair])
                mean = per_seed.mean(axis=0)
                sd = float(np.std(mean[1:], ddof=1))
                low, high = (float(v) for v in np.percentile(mean[1:], [2.5, 97.5]))
                row = {"milestone": milestone, "contrast": name, "metric": metric, "point_seed_mean": float(mean[0]),
                       "per_seed": json.dumps([float(v) for v in per_seed[:, 0]]), "bootstrap_sd": sd,
                       "low_95": low, "high_95": high, "draws": len(mean) - 1}
                for label, n in design.items():
                    row[f"mde_{label}"] = z * sd * math.sqrt(n_fam / n)
                rows.append(row)
    return pd.DataFrame(rows)


def snapshots_figure(run: Run, matrix: pd.DataFrame, folder: Path) -> Path:
    """Validation AP and P@100 of every encoder with the frozen readout, beside its two controls.

    .. code-block:: python

        snapshots_figure(run, snap_matrix, run.out / "figures")
    """
    fig, axes = _canvas(1, 2, width=6.4, height=3.8)
    names = [e.replace("_seed", " s").replace("_epoch0", " e") for e in matrix["encoder"]]
    x = np.arange(len(matrix))
    records = []
    for ax, metric, label in ((axes[0, 0], "ap", "pooled ranked AP (2 px)"), (axes[0, 1], "p_at_k", "P@100")):
        for offset, (column, alpha, hatch, legend) in zip((-0.27, 0.0, 0.27), (
                (metric, 1.0, "", "readout"), (f"{metric}_mean_map", 0.45, "//", "mean-map prior"),
                (f"{metric}_wrong_frame", 0.2, "xx", "wrong frame")), strict=True):
            ax.bar(x + offset, matrix[column], width=0.26, color=[_color(e) for e in matrix["encoder"]], alpha=alpha,
                   hatch=hatch, edgecolor="white", label=legend)
            records += [{"metric": metric, "series": legend, "encoder": n, "value": v}
                        for n, v in zip(names, matrix[column], strict=True)]
        ax.set_xticks(x, names, rotation=35, ha="right", fontsize=7)
        ax.set_ylabel(label)
        ax.legend(fontsize=6.5, frameon=False)
    fig.suptitle(f"Validation with the frozen readout {matrix['readout'].iloc[0]} e{matrix['epochs'].iloc[0]}, refitted "
                 "per encoder from its canonical start", fontsize=9)
    return stage01.save_figure(fig, records, "snapshots_validation_aggregate", folder, run.ctx.roots)


def contrasts_figure(run: Run, contrasts: pd.DataFrame, folder: Path) -> Path:
    """Seed-mean contrasts with 95% family intervals and the MDE for 14 fresh validation families.

    .. code-block:: python

        contrasts_figure(run, contrasts, run.out / "figures")
    """
    fig, axes = _canvas(1, 2, width=4.8, height=3.0)
    for ax, metric in zip(axes[0], ("ap", "p_at_k"), strict=True):
        g = contrasts[contrasts["metric"] == metric].reset_index(drop=True)
        y = np.arange(len(g))
        ax.errorbar(g["point_seed_mean"], y, xerr=[g["point_seed_mean"] - g["low_95"], g["high_95"] - g["point_seed_mean"]],
                    fmt="o", color=COLOR["physical_fixed"], capsize=3, label="seed mean, 95% family interval")
        ax.scatter(g["mde_fresh_validation"], y, marker="|", s=120, color=ORANGE, label="MDE, 14 fresh families")
        ax.scatter(-g["mde_fresh_validation"], y, marker="|", s=120, color=ORANGE)
        ax.axvline(0, color="0.4", linewidth=1)
        if metric == "ap":
            ax.axvline(float(run.ctx.cfg["planning"]["smallest_useful_gain_ap"]), color=GREEN, linestyle="--",
                       linewidth=1, label="smallest useful gain")
        ax.set(yticks=y, xlabel=f"{'AP' if metric == 'ap' else 'P@100'} difference")
        ax.set_yticklabels([f"{c} · {m}" for c, m in zip(g["contrast"], g["milestone"], strict=True)], fontsize=7)
        ax.invert_yaxis()
        ax.legend(fontsize=6, frameon=False)
    fig.suptitle("SSL contrasts on the 7 development families with the frozen readout", fontsize=9)
    return stage01.save_figure(fig, contrasts.to_dict("records"), "snapshots_contrasts_aggregate", folder,
                               run.ctx.roots)


def run_snapshots(run: Run, protocol_path: Path) -> dict[str, Any]:
    """Phase 2: refit the frozen readout on the pretrained encoder and the 8 snapshots; paired contrasts and MDE.

    .. code-block:: python

        result = run_snapshots(load_run(config, "snapshots", device), Path(".../readout_protocol.json"))
    """
    from dinoexplora_pilot.pilot import load_encoder  # SSL modules are needed only to rebuild a snapshot

    fresh_output(run)
    p, roots, out = run.p, run.ctx.roots, run.out
    figures, heads_dir = out / "figures", out / "heads"
    record = load_protocol(run, protocol_path)
    protocol, readout_sha = record["protocol"], record["readout_sha256"]
    write_json(out / "readout_protocol_used.json", record | {"source": str(protocol_path.resolve())}, roots)
    spec = {"name": protocol["readout"]["name"], "head": protocol["readout"]["head"],
            "layers": protocol["readout"]["layers"]}
    epochs = int(protocol["fit"]["epochs"])
    start = readouts.canonical(spec, p, run.s6.probe_seed)
    run.ledger.add("protocol", "canonical start equals the protocol's", protocol["name"],
                   protocol["readout"]["canonical_sha256"], tensor_sha256(start))
    snaps = encoder_list(run)
    started = time.time()
    original, report = build_backbone(run.ctx.v1["backbone"], torch.device("cpu"))
    encoders: dict[str, tuple[nn.Module, str]] = {"pretrained": (original, report["sha256"])}
    for r in snaps.itertuples():
        encoder = load_encoder(run.ctx.v1, Path(r.path), torch.device("cpu"), r.file_sha256)
        run.ledger.add("snapshots", "EMA snapshot state equals the Stage 0 identified state", r.encoder,
                       r.state_sha256, tensor_sha256(encoder), source=r.path)
        encoders[r.encoder] = (encoder, r.file_sha256)
    run.timings["load_s"] = time.time() - started
    preflight = {"phase": "snapshots", "written_utc": now_utc(), "device": str(run.device),
                 "gpu_name": torch.cuda.get_device_name(run.device) if run.device.type == "cuda" else None,
                 "readout": {"path": str(protocol_path), "readout_sha256": readout_sha, "name": protocol["name"],
                             "status": protocol["status"]},
                 "weights": {name: {"file_sha256": sha, "state_sha256": tensor_sha256(enc)}
                             for name, (enc, sha) in encoders.items()},
                 "inputs": run.identities(), "load_s": run.timings["load_s"]}
    write_json(out / "preflight.json", preflight, roots)

    rows, histories, offsets, draws, panels, budget = [], [], [], {}, {}, []
    last = max(int(b) for b in p["layers"])
    reference, pretrained_key = None, ""
    for name, (encoder, file_sha) in encoders.items():
        started = time.time()
        encoder = encoder.to(run.device)
        tokens, info = encoder_tokens(run, name, encoder, file_sha)
        if name == "pretrained":
            reference, pretrained_key = tokens["validation"][last].cpu(), info["cache_key"]
        else:
            run.ledger.add("cache", "snapshot cache key differs from the pretrained key", name, True,
                           info["cache_key"] != pretrained_key)
            diff = float((tokens["validation"][last].cpu() - reference).abs().max())
            run.ledger.add("cache", f"snapshot block-{last} tokens differ from the pretrained tokens", name, True,
                           diff > 0, note=f"max |difference| {diff:.4g}")
        x = readout_inputs(run, spec, tokens)
        heads, history, _ = fit_readout(run, start, x, [epochs])
        model = model_key(name, spec["name"], epochs)
        result = evaluate(run, model, heads[epochs], x)
        histories.append(history.assign(encoder=name))
        arm, seed, milestone = ("pretrained", "", "step0") if name == "pretrained" else (
            name.split("_seed")[0], name.split("_seed")[1].split("_")[0], name.split("_")[-1])
        rows.append({"phase": "snapshots", "encoder": name, "arm": arm, "seed": seed, "milestone": milestone,
                     "readout": spec["name"], "head": spec["head"], "layers": "-".join(map(str, spec["layers"])),
                     "selectable": True, "epochs": epochs, "updates": len(history), "model": model,
                     "parameters": readouts.parameters(heads[epochs]),
                     "s_per_update": float(history["seconds"].iloc[2:].median()) if len(history) > 2 else None,
                     "fit_seconds": float(history["seconds"].sum()),
                     **matrix_row(run, model, result),
                     "head_sha256": tensor_sha256(heads[epochs]), "canonical_sha256": tensor_sha256(start),
                     "cache_key": info["cache_key"], "selected": True})
        offsets += offset_rows(model, result["offsets"])
        draws[name] = result["draws"]
        panels[name] = result["panels"]
        save_head_files(run, heads_dir, name, heads[epochs], result["mean_map"], readout_sha)
        write_exports(result["tables"], roots.guard(out / "exports" / f"encoder={name}" / "split=validation"))
        budget.append({"encoder": name, "cache_source": info["source"], "cache_gb": info["bytes"] / 1e9,
                       "tokens_s": info["seconds"], "fit_s": float(history["seconds"].sum()),
                       "score_s": result["seconds"], "total_s": time.time() - started})
        r = rows[-1]
        run.log(f"  {name}: AP {r['ap']:.5f} (prior {r['ap_mean_map']:.5f}, wrong {r['ap_wrong_frame']:.5f}; margin "
                f"{r['ap_margin']:+.5f}, {r['families_positive']}/{r['families']}), P@{run.ctx.k} {r['p_at_k']:.4f} "
                f"({time.time() - started:.0f} s)")
        encoders[name] = (encoder.cpu(), file_sha)
        del tokens, x
        if run.device.type == "cuda":
            torch.cuda.empty_cache()
    snap = pd.DataFrame(rows)
    pre = snap[snap["encoder"] == "pretrained"].iloc[0]
    run.ledger.add("protocol", "pretrained refit reproduces the design head's validation AP", protocol["name"],
                   float(protocol["design"]["ap"]), float(pre["ap"]), 1e-9,
                   note=f"head bitwise equal {pre['head_sha256'] == protocol['design']['head_sha256']}")
    used = sorted({(int(u), str(c)) for u, c in zip(snap["updates"], snap["canonical_sha256"], strict=True)})
    run.ledger.add("fits", "every encoder refitted from the same canonical start with the same updates",
                   f"{len(snap)} encoders",
                   json.dumps([[int(protocol["fit"]["updates"]), protocol["readout"]["canonical_sha256"]]]),
                   json.dumps([list(u) for u in used]))
    contrasts = paired_contrasts(run, draws)

    design_matrix = pd.read_csv(protocol_path.parent / "probe_matrix.csv")
    design_matrix = design_matrix[design_matrix["phase"] == "design"]
    matrix = pd.concat([design_matrix, snap], ignore_index=True)
    started = time.time()
    shown = [n for n in ("pretrained", *SHOWN) if n in panels]
    paths = [snapshots_figure(run, snap, figures),
             margins_figure(run, snap, figures, f"frozen readout {protocol['name']} per encoder",
                            "snapshots_margins_aggregate")]
    if len(contrasts):
        paths.append(contrasts_figure(run, contrasts, figures))
    paths.append(offsets_figure(run, pd.DataFrame(offsets + offset_rows("references", {"references": np.bincount(
        reference_offset_ids(
            np.concatenate([run.ctx.references[f]["row"].to_numpy() for f in run.frames["validation"]["frame_id"]]),
            np.concatenate([run.ctx.references[f]["col"].to_numpy() for f in run.frames["validation"]["frame_id"]])),
        minlength=256)})), [model_key(n, spec["name"], epochs) for n in shown], figures,
        "snapshots_offsets_aggregate"))
    paths += panel_figures(run, [(n.replace("_seed", " s").replace("_epoch0", " e"), panels[n]) for n in shown],
                           figures, "snapshots")
    run.timings["figures_s"] = time.time() - started

    tables = {"control_metrics": pd.DataFrame(run.scored.metrics), "fit_history": pd.concat(histories,
                                                                                             ignore_index=True),
              "offset_counts": pd.DataFrame(offsets), "paired_contrasts": contrasts,
              "budget_measurements": pd.DataFrame(budget), "probe_checks": run.ledger.table(),
              "frame_counts": pd.concat(run.scored.counts, ignore_index=True)}
    written = {n: {"path": str(out / f"{n}.csv"), "sha256": write_csv(out / f"{n}.csv", t, roots)}
               for n, t in tables.items()}
    written["probe_matrix"] = {"path": str(run.stage / "probe_matrix.csv"),
                               "sha256": write_csv(run.stage / "probe_matrix.csv", matrix, roots)}
    ledger = run.ledger.table()
    counts = ledger["status"].value_counts().to_dict()
    status = stage06._status(counts.get("FAIL", 0) == 0, run.device)
    design_stage = json.loads((protocol_path.parent / "stage.json").read_text())
    carried = next(c for c in design_stage["checks"] if c["id"] == "V2-02A")
    ap = contrasts[contrasts["metric"] == "ap"]
    summary = "; ".join(f"{r.contrast} {r.milestone} {r.point_seed_mean:+.5f} [{r.low_95:+.5f}, {r.high_95:+.5f}]"
                        for r in ap.itertuples())
    rows_ = [
        CheckRow("V2-02A", carried["status"], carried["expected"], carried["observed"], carried["inputs"],
                 carried["evidence"], f"carried from the design job {protocol_path.parent}"),
        CheckRow("V2-02B", status,
                 "new paired validation scores of the pretrained encoder and the 8 V1 snapshots with the frozen, "
                 "hashed readout (refitted from its canonical start), or a documented readout limitation",
                 f"{len(ledger)} ledger rows: {counts.get('PASS', 0)} PASS, {counts.get('RECORDED', 0)} RECORDED, "
                 f"{counts.get('FAIL', 0)} FAIL; readout {protocol['name']} ({protocol['status']}); AP contrasts: "
                 f"{summary}",
                 {"readout_sha256": readout_sha, "protocol": str(protocol_path), **run.identities()},
                 [written[k]["path"] for k in written] + [str(pp) for pp in paths],
                 protocol["limitation"] or ("" if run.device.type == "cuda" else "CPU run: the GPU job decides")),
    ]
    outcomes = {"readout": {"name": protocol["name"], "status": protocol["status"], "readout_sha256": readout_sha,
                            "limitation": protocol["limitation"]},
                "encoders": snap[["encoder", "ap", "p_at_k", "ap_mean_map", "ap_wrong_frame", "ap_margin",
                                  "ap_margin_low", "ap_margin_high", "families_positive",
                                  "meets_target"]].to_dict(orient="records"),
                "contrasts": contrasts.to_dict(orient="records"),
                "feature_cache_gb_total": float(sum(b["cache_gb"] for b in budget))}
    write_stage(roots, 2, TITLE, rows_, {"phase": "snapshots", "outcomes": outcomes, "departures": DEPARTURES,
                                         "preflight": str(out / "preflight.json"), "outputs": written,
                                         "figures": [str(pp) for pp in paths], "timings_s": run.timings,
                                         "next_action": {"then": "Stage 3 (plan_data, generate, prepare_probes) "
                                                                 "when Iman asks for it"}})
    return {"checks": {r.id: r.status for r in rows_}, "phase_check": "V2-02B", "readout": outcomes["readout"],
            "outputs": written, "figures": [str(pp) for pp in paths]}


def run_probe(config: Path | str, phase: str, protocol: Path | str | None = None, device: str | None = None,
              log: Callable[[str], None] = print) -> dict[str, Any]:
    """The ``probe`` action: one phase; returns the check statuses, the phase's check, outputs and elapsed time.

    .. code-block:: python

        run_probe("configs/pilot_v2.yaml", "design")["checks"]   # {'V2-02A': 'PASS', 'V2-02B': 'PENDING'}
    """
    started = time.time()
    dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    run = load_run(config, phase, dev, log)
    if phase == "design":
        result = run_design(run)
    else:
        if protocol is None:
            raise ValueError("the snapshots phase needs --protocol <design job>/readout_protocol.json")
        result = run_snapshots(run, Path(protocol))
    run.log(f"timings (s): { {k: round(v) for k, v in run.timings.items()} }")
    run.log(f"{phase}: {result['checks']} ({time.time() - started:.0f} s)")
    return clean(result | {"elapsed_s": time.time() - started})
