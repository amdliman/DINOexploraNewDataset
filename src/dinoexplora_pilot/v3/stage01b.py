"""V3 Stage 1B: CPU rescoring of the archived clean-frame exports (head study job 62923659, Stage 5 milestones).

Every archive row already holds its post-NMS candidates with coordinates, ranked AP events with A7 ordinals,
operating-point matches, references and AP draws, so 1B needs no replay and no GPU. The frames, calibration and
canonical clean references come from the verified Stage 1A snapshot; each archive's own frames and references must
equal them exactly. Each partition is rematched with the Stage 1A code (``scoring.match_frame``), checked against
its archived ranked flags, ordinals, operating matches, counts, AP and AP draws, then scored with every V3 metric.
The registered contrasts of each archive are rebuilt for every metric from their recorded pairing, and their AP
rows must reproduce the archived contrast tables.

Outputs in ``reports/v3/stage_01b/job_<id>/``: ``plan.json``, ``archive_inventory.csv``, ``archive_parity.csv``,
``identity_checks.csv``, ``scores.csv``, ``family_scores.csv``, ``contrasts.csv``, ``contrast_parity.csv``,
``conclusion_changes.csv``, ``rankings.csv``, ``recall_by_intensity.csv``, ``threshold_curves.parquet``,
``localization.csv``, ``evidence/`` (canonical Parquet + ``MANIFEST.csv``), ``partitions/``, ``checks.csv``,
``REPORT.md``, ``stage.json``, ``decision.json``, ``resources.json``.

.. code-block:: python

    # inside the allocation (slurm/v3_stage01b_rescore.sbatch), CPU only:
    rescore("configs/pilot_v3.yaml", "job_123", workers=16)
"""

import fcntl
import json
import multiprocessing
import platform
import re
import resource
import socket
import time
import traceback
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dinoexplora_pilot.v3 import metrics, scoring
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
from dinoexplora_pilot.v3.fixtures import run_fixtures
from dinoexplora_pilot.v3.stage01 import (
    FRAME_COLUMNS,
    KEY_METRICS,
    Checks,
    _frame_counts,
    _module_files,
    _reusable,
    _save_partition,
    log,
    write_evidence,
)

TITLE = "Stage 1B: intensity-aware rescoring of the archived head-study and Stage 5 exports (clean frames)"
STAGE = "1B"
CONDITION = "clean"
PRIMARY = "irap_px2__frame_balanced__linear"
RUN_NAME = re.compile(r"core-f(\d+)-p\d+-u(\d+)-(global|global_patch)-(physical|poisson_only)-s(\d+)$")
TOL = 1e-9


@dataclass(frozen=True)
class Row:
    """One archived fit on the clean development frames.

    .. code-block:: python

        Row("stage_05/job_62821461/pretrained/u000000", "stage_05", "job_62821461", folder, {...}, {...})
    """

    key: str
    archive: str
    source_job: str
    folder: Path
    tags: dict[str, Any]
    archived: dict[str, Any]

    @property
    def export(self) -> Path:
        """The archived ``exports/head`` folder."""
        return self.folder / "exports" / "head"


@dataclass
class Base:
    """The verified Stage 1A clean frames, references, calibration, strength edges and family draws.

    .. code-block:: python

        base = load_base(cfg)
    """

    frames: pd.DataFrame
    references: pd.DataFrame
    ref_rc: list[np.ndarray]
    calibration: list[scoring.Calibration]
    edges: np.ndarray
    families: list[str]
    weights: np.ndarray
    original_scores: dict[str, float]
    checked_reference_files: set[str] = field(default_factory=set)


# ---------------------------------------------------------------------------------------------------------------------
# Inventory and inputs
# ---------------------------------------------------------------------------------------------------------------------


def run_tags(run: str) -> dict[str, Any]:
    """Training tags parsed from a Stage 5 run name (``pretrained`` has none).

    .. code-block:: python

        run_tags("core-f21-p21-u500-global_patch-physical-s0")["objective"]   # 'global_patch'
    """
    if run == "pretrained":
        return {"views": "pretrained", "objective": "", "families": 0, "schedule": 0, "seed": -1}
    m = RUN_NAME.match(run)
    require(m is not None, f"unrecognized Stage 5 run name {run}")
    return {"views": m[4], "objective": m[3], "families": int(m[1]), "schedule": int(m[2]), "seed": int(m[5])}


def inventory(cfg: Mapping[str, Any]) -> list[Row]:
    """Every head-study fit and every Stage 5 milestone, in a fixed order (pretrained rows first).

    .. code-block:: python

        rows = inventory(cfg)
    """
    st = cfg["stage01b"]
    rows = []
    head = Path(st["archives"]["head_study"])
    plan = read_json(head / "plan.json")
    for arm, spec in plan["encoders"].items():
        for readout in plan["heads"]:
            fits = {e["epoch"]: e for e in read_json(head / arm / readout / "result.json")["epochs"]}
            for epoch in plan["settings"]["epochs"]:
                fit = fits[epoch]
                tags = {**run_tags(spec["run"]), "views": spec["views"], "seed": spec["seed"], "run": spec["run"],
                        "update": spec["update"], "head": readout, "epoch": epoch, "head_updates": fit["updates"],
                        "head_state": fit["head_state"], "encoder_state": spec["encoder_state"],
                        "selection": "pretrained" if arm == "pretrained" else
                        "development-selected encoder (Stage 5 job 62840463)"}
                rows.append(Row(f"head_study/{arm}/{readout}/e{epoch:03d}", "head_study", head.name,
                                head / arm / readout / f"e{epoch:03d}", tags, fit["metrics"]["head"]))
    for job in map(Path, st["archives"]["stage_05"]):
        for milestone in sorted(job.glob("milestones/*/u*")):
            result = read_json(milestone / "result.json")
            run, update = milestone.parent.name, int(milestone.name[1:])
            tags = {**run_tags(run), "run": run, "update": update, "head": "linear_early", "epoch": np.nan,
                    "head_updates": result["head_updates"], "head_state": result["head_sha256"],
                    "encoder_state": result["encoder_state"], "selection": "fixed milestone"}
            rows.append(Row(f"stage_05/{job.name}/{run}/{milestone.name}", "stage_05", job.name, milestone, tags,
                            result["metrics"]["head"]))
    # Pretrained rows first: they are the integrated preflight (identity with Stage 1A and across archives).
    return sorted(rows, key=lambda r: r.tags["views"] != "pretrained")


def inventory_table(rows: Sequence[Row]) -> pd.DataFrame:
    """``archive_inventory.csv``: identities, files present and recoverability of every row.

    .. code-block:: python

        inventory_table(inventory(cfg))
    """
    out = []
    for r in rows:
        files = {t: (r.export / f"{t}.parquet").exists() for t in ("frames", "references", "candidates",
                                                                    "ap_events", "matches")}
        out.append({"key": r.key, "archive": r.archive, "source_job": r.source_job, **r.tags,
                    **{f"has_{t}": v for t, v in files.items()}, "has_draws": (r.folder / "draws.npz").exists(),
                    "archived_ap": r.archived["ap"], "recoverable": all(files.values())
                    and (r.folder / "draws.npz").exists()})
    return pd.DataFrame(out)


def load_base(cfg: Mapping[str, Any]) -> Base:
    """Read the verified Stage 1A snapshot (digest-pinned) and the family resamples.

    .. code-block:: python

        base = load_base(cfg)
    """
    b = cfg["stage01b"]["base"]
    snap = Path(b["snapshot"])
    require(sha256_file(snap / "SHA256SUMS") == b["sha256sums_sha256"], "verified Stage 1A snapshot changed")
    frames = pd.read_parquet(snap / "evidence" / "original" / CONDITION / "frames.parquet")
    keep = [c for c in [*FRAME_COLUMNS, "family_index", "dose", "label_sha256"] if c in frames and c != "path"]
    # Per-axis spacing, as Stage 1A sets it for every condition (square pixels in the archive convention).
    frames = frames[keep].reset_index(drop=True).assign(dq_row=lambda f: f.q_step_inv_A,
                                                        dq_col=lambda f: f.q_step_inv_A)
    refs = pd.read_parquet(snap / "evidence" / "references" / f"{CONDITION}.parquet")
    edges = np.array(json.loads(pd.read_csv(snap / "intensity_bins.csv").set_index("stratification")
                                .loc["absolute_quartile", "edges"]))
    with np.load(b["family_weights"]) as d:
        families, weights = [str(f) for f in d["families"]], d["weights"]
    require(weights.shape[1] == len(families) and np.all(weights[0] == 1), "unexpected family resample matrix")
    require(sorted(frames.family_index.unique()) == list(range(len(families))), "frame family indices differ")
    grouped = refs.groupby("frame_index", sort=True)
    ref_rc = [g[["row", "col"]].to_numpy(np.float64) for _, g in grouped]
    require(len(ref_rc) == len(frames), "a development frame has no references")
    cal = [scoring.Calibration(r.q0_row, r.q0_col, r.q_step_inv_A, r.q_step_inv_A) for r in frames.itertuples()]
    scores = pd.read_csv(snap / "scores.csv")
    original = scores[(scores.model == "original") & (scores.condition == CONDITION)].iloc[0]
    return Base(frames, refs, ref_rc, cal, edges, families, weights,
                {k: v for k, v in original.items() if isinstance(v, (int, float, np.number))})


def check_against_base(row: Row, base: Base, tables: Mapping[str, pd.DataFrame]) -> None:
    """The archive's frames and references must equal the verified base exactly (order, counts, coordinates, I_G).

    .. code-block:: python

        check_against_base(row, base, tables)
    """
    f = tables["frames"]
    require(f.frame_id.astype(str).tolist() == base.frames.logical_id.tolist(), f"{row.key}: frame order differs")
    counts = np.bincount(base.references.frame_index, minlength=len(base.frames))
    require(np.array_equal(f.n_references.to_numpy(), counts), f"{row.key}: reference counts differ")
    digest = sha256_file(row.export / "references.parquet")
    if digest in base.checked_reference_files:
        return
    r = pd.read_parquet(row.export / "references.parquet")
    b = base.references
    same = (len(r) == len(b) and r.frame_id.astype(str).tolist() == b.logical_id.tolist()
            and np.array_equal(r.ref_index.to_numpy(), b.ordinal.to_numpy())
            and np.array_equal(r["row"].to_numpy(), b["row"].to_numpy())
            and np.array_equal(r["col"].to_numpy(), b["col"].to_numpy())
            and np.array_equal(r.I_G.to_numpy(), b.I_ref.to_numpy())
            and np.array_equal(r.intensity_bin.to_numpy(), b.absolute_bin.to_numpy()))
    require(same, f"{row.key}: references differ from the verified Stage 1A clean references")
    base.checked_reference_files.add(digest)


# ---------------------------------------------------------------------------------------------------------------------
# One partition
# ---------------------------------------------------------------------------------------------------------------------


def _match(task: tuple[np.ndarray, np.ndarray, scoring.Calibration, scoring.Settings]) -> scoring.FrameMatches:
    """Worker entry: :func:`scoring.match_frame` on one frame's archived candidates."""
    return scoring.match_frame(*task)


def frame_candidates(row: Row, base: Base, tables: Mapping[str, pd.DataFrame]) -> list[np.ndarray]:
    """Split the archived candidates into per-frame ``(row, col, score)`` arrays in their V2 priority order.

    .. code-block:: python

        found = frame_candidates(row, base, tables)
    """
    c, f = tables["candidates"], tables["frames"]
    n = f.n_candidates.to_numpy(np.int64)
    require(len(c) == n.sum(), f"{row.key}: candidate count differs from frames.parquet")
    ids = c.frame_id.astype("category")
    frame_of = pd.Index(base.frames.logical_id).get_indexer(ids.cat.categories.astype(str))[ids.cat.codes.to_numpy()]
    require(np.array_equal(frame_of, np.repeat(np.arange(len(n)), n)),
            f"{row.key}: candidates are not grouped in frame order")
    require(np.array_equal(c["rank"].to_numpy(), np.concatenate([np.arange(k) for k in n])),
            f"{row.key}: candidate ranks are not contiguous per frame")
    found = np.column_stack([c["row"].to_numpy(np.float64), c["col"].to_numpy(np.float64),
                             c["score"].to_numpy(np.float64)])
    return np.split(found, np.cumsum(n)[:-1])


def archive_parity(row: Row, part: scoring.Partition, tables: Mapping[str, pd.DataFrame],
                   replay_ap: np.ndarray) -> dict[str, Any]:
    """Exact comparison of the rematch with the archived candidates, ranked events, matches, counts, AP and draws.

    .. code-block:: python

        parity = archive_parity(row, part, tables, result.draws["ap_px2"])
    """
    c, a, m, f = tables["candidates"], tables["ap_events"], tables["matches"], tables["frames"]
    ev = part.events
    offset = np.r_[0, np.cumsum(np.bincount(part.references.frame_index, minlength=len(part.frames)))[:-1]]
    local = np.where(ev.ref_px2 >= 0, ev.ref_px2 - offset[ev.frame_index], -1)
    out: dict[str, Any] = {"key": row.key, "archive": row.archive, "frames": len(f), "n_events": len(a)}
    out["scores_bitwise"] = len(ev) == len(c) and bool(
        np.array_equal(ev.score.to_numpy(np.float64), c.score.to_numpy(np.float64))
        and np.array_equal(a.score.to_numpy(np.float64), c.score.to_numpy(np.float64))
        and np.array_equal(ev["row"].to_numpy(), c["row"].to_numpy(np.float64))
        and np.array_equal(ev["col"].to_numpy(), c["col"].to_numpy(np.float64)))
    out["ranked_flags"] = len(local) == len(a) and bool(np.array_equal(local >= 0, a.tp.to_numpy()))
    out["ranked_ordinals"] = len(local) == len(a) and bool(np.array_equal(local, a.ref_index.to_numpy()))
    hit = a.tp.to_numpy()
    out["ranked_distances"] = bool(out["ranked_flags"] and np.allclose(ev.dist_px2.to_numpy()[hit],
                                                                       a.distance.to_numpy()[hit], rtol=0, atol=TOL))
    op = part.operating["op_px2"]
    order = {fid: i for i, fid in enumerate(part.frames.logical_id)}
    mine = sorted(zip(op.frame_index.tolist(), op["rank"].tolist(), (op.ref - offset[op.frame_index]).tolist(),
                      op.distance.tolist(), strict=True))
    theirs = sorted(zip(m.frame_id.astype(str).map(order).tolist(), m["rank"].tolist(), m.ref_index.tolist(),
                        m.distance.tolist(), strict=True))
    out["operating_matches"] = len(mine) == len(theirs) and all(
        x[:3] == y[:3] and abs(x[3] - y[3]) <= TOL for x, y in zip(mine, theirs, strict=True))
    columns = ["n_references", "n_candidates", "n_predictions", "tp", "fp", "fn"]
    counts = _frame_counts(part)
    out["frame_counts"] = bool((counts[columns].to_numpy() == f[columns].to_numpy()).all())
    with np.load(row.folder / "draws.npz") as d:
        old = d["ap_head"]
    both_nan = np.isnan(old) & np.isnan(replay_ap)
    out["ap_archived"] = float(row.archived["ap"])
    out["ap_replay"] = float(replay_ap[0])
    out["ap_point"] = abs(replay_ap[0] - row.archived["ap"]) <= TOL
    out["ap_draws_max_abs_difference"] = float(np.max(np.where(both_nan, 0.0, np.abs(replay_ap - old))))
    out["ap_draws"] = len(old) == len(replay_ap) and out["ap_draws_max_abs_difference"] <= TOL
    totals = counts[["tp", "fp", "fn"]].sum()
    out["totals"] = all(int(totals[k]) == int(row.archived[k]) for k in ("tp", "fp", "fn"))
    keys = ("scores_bitwise", "ranked_flags", "ranked_ordinals", "ranked_distances", "operating_matches",
            "frame_counts", "ap_point", "ap_draws", "totals")
    failed = [k for k in keys if not out[k]]
    out["failed"] = ", ".join(failed)
    out["status"] = "FAIL" if failed else "PASS"
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Registered contrasts
# ---------------------------------------------------------------------------------------------------------------------

HEAD_EPOCH_BEFORE = {20: 5, 50: 20}


def _hs(arm: str, head: str, epoch: int) -> str:
    return f"head_study/{arm}/{head}/e{epoch:03d}"


def head_study_terms(contrast: str, head: str, epoch: int, views: str) -> list[list[tuple[int, str]]]:
    """Seed terms ``[(coefficient, key), ...]`` of one registered head-study contrast (as the archive paired them).

    .. code-block:: python

        head_study_terms("SSL minus original", "linear_early", 50, "physical")
    """
    encs = ["pretrained", "pretrained"] if views == "pretrained" else [f"{views}_s0", f"{views}_s1"]
    if contrast == "SSL minus original":
        return [[(1, _hs(x, head, epoch)), (-1, _hs("pretrained", head, epoch))] for x in encs]
    if contrast == "physical minus Poisson":
        return [[(1, _hs(f"physical_s{s}", head, epoch)), (-1, _hs(f"poisson_only_s{s}", head, epoch))]
                for s in (0, 1)]
    if contrast in ("head minus linear_early", "head minus spatial_early"):
        other = contrast.removeprefix("head minus ")
        return [[(1, _hs(x, head, epoch)), (-1, _hs(x, other, epoch))] for x in encs]
    if contrast == "longer minus preceding fit":
        return [[(1, _hs(x, head, epoch)), (-1, _hs(x, head, HEAD_EPOCH_BEFORE[epoch]))] for x in encs]
    if contrast == "change in SSL gain versus linear head":
        return [[(1, _hs(x, head, epoch)), (-1, _hs("pretrained", head, epoch)), (-1, _hs(x, "linear_early", epoch)),
                 (1, _hs("pretrained", "linear_early", epoch))] for x in encs]
    raise ValueError(f"unregistered head-study contrast {contrast}")


def registered_contrasts(cfg: Mapping[str, Any], rows: Sequence[Row]) -> list[dict[str, Any]]:
    """Every registered contrast of both archives with its seed terms (as row keys) and the archived AP result.

    .. code-block:: python

        registered = registered_contrasts(cfg, inventory(cfg))
    """
    st = cfg["stage01b"]["archives"]
    out = []
    head = Path(st["head_study"])
    for r in pd.read_csv(head / "contrasts.csv").itertuples():
        out.append({"archive": "head_study", "source_job": head.name, "comparison": r.contrast, "contrast": r.contrast,
                    "head": r.head, "epoch": int(r.epoch), "views": r.views,
                    "selection": "development-selected encoders",
                    "terms": head_study_terms(r.contrast, r.head, int(r.epoch), r.views),
                    "archived": {"estimate": r.delta_ap, "seed0": r.seed0, "seed1": r.seed1, "low_95": r.low_95,
                                 "high_95": r.high_95}})
    # Stage 5 terms name (run, update); a run lives in exactly one job, and every job has its own pretrained copy.
    where = {(r.tags["run"], r.tags["update"]): r.key for r in rows
             if r.archive == "stage_05" and r.tags["run"] != "pretrained"}
    for job in map(Path, st["stage_05"]):
        table = pd.read_csv(job / "paired_contrasts.csv")
        for r in table[table.metric == "ap"].itertuples():
            terms = [[(int(c), f"stage_05/{job.name}/pretrained/u000000" if run == "pretrained" else where[(run, upd)])
                      for c, (run, upd) in seed] for seed in json.loads(r.terms)]
            selection = ("fixed update" if r.comparison.startswith("fixed_") else
                         "development-selected checkpoints" if r.comparison == "validation_selected" else "trajectory")
            out.append({"archive": "stage_05", "source_job": job.name, "comparison": r.comparison,
                        "contrast": r.contrast, "head": "linear_early", "epoch": np.nan, "views": "",
                        "selection": selection, "terms": terms,
                        "archived": {"estimate": r.point, "seed0": r.seed_0, "seed1": r.seed_1, "low_95": r.low_95,
                                     "high_95": r.high_95}})
    return out


def term_rows(spec: Mapping[str, Any], draws: Mapping[str, Mapping[str, np.ndarray]], planning_delta: float
              ) -> list[dict[str, Any]]:
    """One row per metric: seed differences averaged inside each family draw, 95% percentile interval over 1..N.

    .. code-block:: python

        rows = term_rows(registered[0], draws, 0.01)
    """
    keys = [k for seed in spec["terms"] for _, k in seed]
    names = sorted(set.intersection(*(set(draws[k]) for k in keys)))
    base = {k: spec[k] for k in ("archive", "source_job", "comparison", "contrast", "head", "epoch", "views",
                                 "selection")}
    rows = []
    for metric in names:
        seeds = [sum(c * draws[k][metric] for c, k in seed) for seed in spec["terms"]]
        mean = np.mean(seeds, axis=0)
        tail = mean[1:]
        defined = np.isfinite(tail)
        low, high = np.quantile(tail[defined], [0.025, 0.975]) if defined.any() else (np.nan, np.nan)
        vs_zero = ("undefined" if not defined.any() else "above zero" if low > 0 else "below zero" if high < 0
                   else "includes zero")
        rows.append({**base, "metric": metric, **{f"seed{i}": float(s[0]) for i, s in enumerate(seeds)},
                     "estimate": float(mean[0]), "low_95": float(low), "high_95": float(high),
                     "defined_draws": int(defined.sum()), "interval_vs_zero": vs_zero,
                     "interval_vs_planning_delta": ("upper bound below planning delta" if high < planning_delta
                                                    else "spans planning delta" if low < planning_delta
                                                    else "lower bound at or above planning delta")})
    return rows


def conclusion_changes(contrasts: pd.DataFrame) -> pd.DataFrame:
    """Per registered contrast, whether the interval-versus-zero reading changes from AP to each key metric.

    .. code-block:: python

        conclusion_changes(contrasts)
    """
    group = ["archive", "source_job", "comparison", "contrast", "head", "epoch", "views", "selection"]
    focus = contrasts[contrasts.metric.isin(KEY_METRICS)]
    rows = []
    for keys, g in focus.groupby(group, sort=False, dropna=False):
        reading = g.set_index("metric")["interval_vs_zero"]
        for metric in KEY_METRICS[1:]:
            if metric in reading:
                rows.append({**dict(zip(group, keys, strict=True)), "metric": metric,
                             "ap_reading": reading.get("ap_px2", "undefined"), "metric_reading": reading[metric],
                             "changes": reading[metric] != reading.get("ap_px2", "undefined")})
    return pd.DataFrame(rows)


def rankings(scores: pd.DataFrame) -> pd.DataFrame:
    """Within each comparable group, whether ranking by AP and by frame-balanced IR-AP agree (Kendall tau, top).

    Groups: head study by readout and epoch (5 encoders); Stage 5 by job and milestone (the 8 runs plus pretrained).

    .. code-block:: python

        rankings(scores)
    """
    from scipy.stats import kendalltau

    rows = []
    hs = scores[scores.archive == "head_study"]
    groups = [(("head_study", f"{h}/e{int(e):03d}"), g) for (h, e), g in hs.groupby(["head", "epoch"])]
    s5 = scores[scores.archive == "stage_05"]
    for (job, update), g in s5[s5.views != "pretrained"].groupby(["source_job", "update"]):
        pre = s5[(s5.source_job == job) & (s5.views == "pretrained")]
        groups.append((("stage_05", f"{job}/u{int(update):06d}"), pd.concat([g, pre])))
    for (archive, label), g in groups:
        by_ap = g.sort_values("ap_px2", ascending=False).key.tolist()
        by_irap = g.sort_values(PRIMARY, ascending=False).key.tolist()
        tau = kendalltau(g.ap_px2, g[PRIMARY]).statistic
        rows.append({"archive": archive, "group": label, "members": len(g), "kendall_tau": float(tau),
                     "top_by_ap": by_ap[0], "top_by_irap": by_irap[0], "same_top": by_ap[0] == by_irap[0],
                     "order_by_ap": " > ".join(by_ap), "order_by_irap": " > ".join(by_irap)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# The action
# ---------------------------------------------------------------------------------------------------------------------


def make_plan(cfg: Mapping[str, Any], run_id: str, rows: Sequence[Row]) -> dict[str, Any]:
    """The registered Stage 1B plan; its fingerprint binds every partition receipt (identical resume only).

    .. code-block:: python

        plan = make_plan(cfg, "job_123", inventory(cfg))
    """
    st = cfg["stage01b"]
    return {"stage": STAGE, "run_id": run_id, "condition": CONDITION, "base": st["base"], "archives": st["archives"],
            "expected": st["expected"], "identities": st["identities"], "rows": [r.key for r in rows],
            "metric_spec_sha256": fingerprint(metrics.specification(cfg["stage01"]["metrics"])),
            "code": _module_files(),
            "resources": {"request": "1 A100 node share (GPU unused), 32 CPUs, 3 h (shared QOS)",
                          "estimate": "~35 s per fit x 145 (~85 min; 33.6 s median measured on 11 real fits), "
                                      "summary ~3 min, notebook ~1 min, checker ~15 min",
                          "storage_estimate_GB": 2.3}}


def rescore(config: Path | str, run_id: str, workers: int) -> int:
    """Run Stage 1B end to end; return 0 only if every engineering check passed.

    A completed partition (``receipt.json`` with matching plan fingerprint and file digests) is reused, so a resubmit
    with the same run ID resumes the identical registered run.

    .. code-block:: python

        status = rescore("configs/pilot_v3.yaml", "job_123", 16)
    """
    cfg = load_v3_config(config)
    roots = v3_roots(cfg)
    require(run_id.startswith("job_") and run_id[4:].isdigit(), "expected run ID job_<numeric Slurm ID>")
    out = roots.guard(roots.reports / "stage_01b" / run_id)
    out.mkdir(parents=True, exist_ok=True)
    checks = Checks(out, roots)
    for check in ("fixtures", "inputs", "references", "parity", "identity", "integrity", "consistency",
                  "contrast-parity"):
        checks.set(f"V3-01B-{check}", "PENDING", "", "not run")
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


def _execute(cfg: Mapping[str, Any], config: Path, roots: V3Roots, out: Path, checks: Checks, workers: int
             ) -> dict[str, Any]:
    started = time.monotonic()
    st = cfg["stage01b"]
    s = scoring.Settings.from_config(cfg["stage01"]["metrics"])

    # 1. Fixtures, base inputs and inventory.
    fixtures = run_fixtures()
    write_csv(out / "metric_fixtures.csv", fixtures, roots)
    n_ok = int((fixtures.status == "PASS").sum())
    checks.set("V3-01B-fixtures", "PASS" if n_ok == len(fixtures) else "FAIL", "every hand-computed fixture",
               f"{n_ok}/{len(fixtures)}", "metric_fixtures.csv")
    require(n_ok == len(fixtures), "metric fixtures failed")
    base = load_base(cfg)
    rows = inventory(cfg)
    table = inventory_table(rows)
    write_csv(out / "archive_inventory.csv", table, roots)
    counts = table.groupby("archive").size().to_dict()
    expected = {"head_study": st["expected"]["head_study_rows"], "stage_05": st["expected"]["stage_05_rows"]}
    weights_ok = all(np.array_equal(np.load(Path(j) / "family_weights.npz")["weights"], base.weights)
                     and [str(f) for f in np.load(Path(j) / "family_weights.npz")["families"]] == base.families
                     for j in st["archives"]["stage_05"])
    hs_plan = read_json(Path(st["archives"]["head_study"]) / "plan.json")
    hs_ok = hs_plan["families"] == base.families and np.allclose(hs_plan["inputs"]["i_g_edges"], base.edges, 0, 0)
    inputs_ok = counts == expected and table.recoverable.all() and weights_ok and hs_ok
    checks.set("V3-01B-inputs", "PASS" if inputs_ok else "FAIL",
               "verified 1A snapshot digest; 45 head-study + 100 Stage 5 rows recoverable; family draws and I_G edges "
               "equal the base", f"rows {counts}; recoverable {int(table.recoverable.sum())}/{len(table)}; family "
               f"draws {weights_ok}; head-study families/edges {hs_ok}", "archive_inventory.csv")
    require(inputs_ok, "inputs differ from the registered archives; see archive_inventory.csv")
    plan = make_plan(cfg, out.name, rows)
    identity = fingerprint(plan)
    if (out / "plan.json").exists():
        require(fingerprint(read_json(out / "plan.json")) == identity, "saved plan differs: not an identical resume")
    else:
        write_json(out / "plan.json", plan, roots)
        write_text(out / "config_pilot_v3.yaml", config.read_text(), roots)
    write_json(out / "provenance.json", {
        "git": git_state(), "host": socket.gethostname(), "python": platform.python_version(),
        "config": str(config.resolve()), "config_sha256": sha256_file(config), "plan_sha256": identity,
        "base_snapshot": st["base"]["snapshot"], "workers": workers}, roots)
    write_parquet(out / "evidence" / "references" / f"{CONDITION}.parquet", base.references, roots)

    # 2. Every archive's frames and references against the base (also for partitions reused on resume).
    for row in rows:
        check_against_base(row, base, {"frames": pd.read_parquet(row.export / "frames.parquet")})
    checks.set("V3-01B-references", "PASS", "every archive's frames and references equal the verified 1A clean "
               "references (order, counts, subpixel coordinates, I_G, bins)",
               f"{len(rows)} rows; {len(base.checked_reference_files)} distinct reference files checked",
               "archive_inventory.csv")

    # 3. Rematch and score every row; the pretrained rows come first and form the integrated preflight.
    parity_rows, matrix, manifest, durations = [], [], [], []
    pool = multiprocessing.get_context("spawn").Pool(workers) if workers > 1 else None
    try:
        for i, row in enumerate(rows):
            pdir = out / "partitions" / row.key
            if _reusable(pdir, identity):
                receipt = read_json(pdir / "receipt.json")
                parity_rows.append(receipt["parity"])
                manifest.extend(receipt["evidence"])
                matrix.append({"key": row.key, "status": "reused", "seconds": 0.0})
                continue
            t0 = time.monotonic()
            tables = {t: pd.read_parquet(row.export / f"{t}.parquet") for t in ("frames", "candidates",
                                                                                "ap_events", "matches")}
            found = frame_candidates(row, base, tables)
            tasks = [(found[j], base.ref_rc[j], base.calibration[j], s) for j in range(len(found))]
            fms = pool.map(_match, tasks, chunksize=8) if pool else [_match(t) for t in tasks]
            part = scoring.assemble(base.frames, base.references, fms, score_dtype=np.float64)
            result = scoring.partition_metrics(part, len(base.families), base.weights, s, base.edges)
            parity = archive_parity(row, part, tables, result.draws["ap_px2"])
            parity_rows.append(parity)
            evidence = write_evidence(out / "evidence" / row.key, row.key, CONDITION, part, roots,
                                      {"encoder_state": row.tags["encoder_state"], "head_state": row.tags["head_state"],
                                       "source_job": row.source_job})
            manifest.extend(evidence)
            _save_partition(pdir, result, parity, evidence, identity, roots, {})
            seconds = time.monotonic() - t0
            durations.append(seconds)
            matrix.append({"key": row.key, "status": parity["status"], "seconds": seconds,
                           "candidates": len(part.events)})
            log(f"[{i + 1}/{len(rows)}] {row.key}: parity {parity['status']}, AP {result.point['ap_px2']:.5f}, "
                f"IR-AP {result.point[PRIMARY]:.5f}, {seconds:.0f} s")
            if row.tags["views"] == "pretrained" and parity["status"] != "PASS":
                write_csv(out / "archive_parity.csv", pd.DataFrame(parity_rows), roots)
                raise ValueError(f"preflight parity failed on {row.key}: {parity['failed']}")
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    parity = pd.DataFrame(parity_rows)
    write_csv(out / "archive_parity.csv", parity, roots)
    write_csv(out / "run_matrix.csv", pd.DataFrame(matrix), roots)
    write_csv(out / "evidence" / "MANIFEST.csv", pd.DataFrame(manifest), roots)
    n_pass = int((parity.status == "PASS").sum())
    checks.set("V3-01B-parity", "PASS" if n_pass == len(rows) else "FAIL",
               "float64 scores and coordinates, ranked flags/ordinals/distances, operating matches, frame counts, AP "
               "and AP draws equal the archive", f"{n_pass}/{len(rows)} partitions pass", "archive_parity.csv")

    # 4. Summary tables, identities, integrity and consistency.
    summary = summarize(cfg, out, roots, rows, base)
    _identity(cfg, out, roots, checks, summary["scores"], base)
    _integrity(out, roots, checks, base, len(rows))
    sc = summary["scores"]
    ap_gap = (sc["irap_px2__raw_pooled__equal"] - sc["ap_px2"]).abs().max()
    rec_gap = (sc["wrecall_op_px2__raw_pooled__equal"] - sc["recall_op_px2"]).abs().max()
    checks.set("V3-01B-consistency", "PASS" if ap_gap <= TOL and rec_gap <= TOL else "FAIL",
               "raw equal-weight IR-AP = AP and raw equal R_I = count recall (|diff| <= 1e-9)",
               f"max |IR-AP - AP| {ap_gap:.2e}, max |R_I - recall| {rec_gap:.2e}", "scores.csv")
    cp = summary["contrast_parity"]
    want = st["expected"]["head_study_contrasts"] + st["expected"]["stage_05_contrasts"]
    ok = len(cp) == want and bool(cp.ok.all())
    checks.set("V3-01B-contrast-parity", "PASS" if ok else "FAIL",
               f"{want} registered contrasts rebuilt; their AP rows equal the archived tables (atol 1e-9)",
               f"{int(cp.ok.sum())}/{len(cp)} equal; max |diff| {cp.max_abs_difference.max():.2e}",
               "contrast_parity.csv")
    write_json(out / "resources.json", {
        "minutes": (time.monotonic() - started) / 60, "workers": workers,
        "partition_seconds_median": float(np.median(durations)) if durations else None,
        "peak_host_memory_GB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
        "evidence_GB": sum(f.stat().st_size for f in out.rglob("*") if f.is_file()) / 1e9}, roots)
    log(f"Stage 1B scoring finished in {(time.monotonic() - started) / 60:.1f} min")
    return summary


def summarize(cfg: Mapping[str, Any], out: Path, roots: V3Roots, rows: Sequence[Row], base: Base) -> dict[str, Any]:
    """Concatenate the partition outputs; rebuild every registered contrast for every metric.

    .. code-block:: python

        summary = summarize(cfg, out, roots, rows, base)
    """
    draws, scores, fams, strata, curves, loc = {}, [], [], [], [], []
    for row in rows:
        folder = out / "partitions" / row.key
        tags = {"key": row.key, "archive": row.archive, "source_job": row.source_job, **row.tags}
        with np.load(folder / "draws.npz") as d:
            draws[row.key] = {k: d[k] for k in d.files}
        scores.append({**tags, **read_json(folder / "metrics.json")})
        f = pd.read_csv(folder / "families.csv").assign(key=row.key)
        fams.append(f.assign(family_id=[base.families[i] for i in f.family_index]))
        for name, sink in (("strata", strata), ("curve", curves), ("localization", loc)):
            sink.append(pd.read_csv(folder / f"{name}.csv").assign(**{k: tags[k] for k in (
                "key", "archive", "source_job", "views", "seed", "objective", "families", "schedule", "update",
                "head", "epoch")}))
    score_table = pd.DataFrame(scores)
    write_csv(out / "scores.csv", score_table, roots)
    write_csv(out / "family_scores.csv", pd.concat(fams, ignore_index=True), roots)
    write_csv(out / "recall_by_intensity.csv", pd.concat(strata, ignore_index=True), roots)
    write_parquet(out / "threshold_curves.parquet", pd.concat(curves, ignore_index=True), roots)
    write_csv(out / "localization.csv", pd.concat(loc, ignore_index=True), roots)

    delta = float(cfg["stage01"]["metrics"]["planning_delta"])
    registered = registered_contrasts(cfg, rows)
    contrast_list, parity = [], []
    for spec in registered:
        rows_ = term_rows(spec, draws, delta)
        contrast_list += [{**r, "terms": json.dumps(spec["terms"])} for r in rows_]
        ap = next(r for r in rows_ if r["metric"] == "ap_px2")
        diff = max(abs(ap[k] - spec["archived"][k]) for k in ("estimate", "seed0", "seed1", "low_95", "high_95"))
        parity.append({k: spec[k] for k in ("archive", "source_job", "comparison", "contrast", "head", "epoch",
                                            "views")} | {"max_abs_difference": diff, "ok": diff <= TOL})
    contrasts = pd.DataFrame(contrast_list)
    write_csv(out / "contrasts.csv", contrasts, roots)
    contrast_parity = pd.DataFrame(parity)
    write_csv(out / "contrast_parity.csv", contrast_parity, roots)
    changes = conclusion_changes(contrasts)
    write_csv(out / "conclusion_changes.csv", changes, roots)
    ranks = rankings(score_table)
    write_csv(out / "rankings.csv", ranks, roots)
    return {"scores": score_table, "contrasts": contrasts, "contrast_parity": contrast_parity, "changes": changes,
            "rankings": ranks}


def _identity(cfg: Mapping[str, Any], out: Path, roots: V3Roots, checks: Checks, scores: pd.DataFrame,
              base: Base) -> None:
    """Fits registered as identical must give identical point metrics (incl. the Stage 1A original/clean row)."""
    numeric = [c for c in scores.columns if c in base.original_scores and c not in ("seed", "update")]
    indexed = scores.set_index("key")
    rows = []
    for group in cfg["stage01b"]["identities"]:
        values = {k: (pd.Series(base.original_scores)[numeric] if k == "1A:original/clean"
                      else indexed.loc[k, numeric]).astype(float) for k in group}
        ref = values[group[0]]
        for k in group[1:]:
            d = (values[k] - ref).abs()
            d = d[~(values[k].isna() & ref.isna())]
            rows.append({"reference": group[0], "other": k, "metrics": len(numeric),
                         "max_abs_difference": float(d.max()), "worst_metric": d.idxmax(), "ok": d.max() <= TOL})
    table = pd.DataFrame(rows)
    write_csv(out / "identity_checks.csv", table, roots)
    checks.set("V3-01B-identity", "PASS" if table.ok.all() else "FAIL",
               "the same fit gives identical point metrics wherever it appears (incl. the 1A original/clean row)",
               f"{int(table.ok.sum())}/{len(table)} pairs equal over {len(numeric)} metrics; max |diff| "
               f"{table.max_abs_difference.max():.2e}", "identity_checks.csv")


def _integrity(out: Path, roots: V3Roots, checks: Checks, base: Base, n_rows: int) -> None:
    """Unique keys, ordinals inside each frame and no reference matched twice, read back from the written Parquet."""
    import pyarrow.parquet as pq

    problems = []
    manifest = pd.read_csv(out / "evidence" / "MANIFEST.csv")
    n_ref = base.references.groupby("logical_id", sort=False).size()
    for key, g in manifest.groupby("model"):
        cands = pq.read_table(g[g.table == "candidates"].path.iloc[0]).to_pandas()
        if cands.duplicated(["logical_id", "rank"]).any():
            problems.append(f"{key}: duplicate candidate keys")
        hit = cands[cands.ref_px2 >= 0]
        if hit.duplicated(["logical_id", "ref_px2"]).any():
            problems.append(f"{key}: a reference matched twice (ranked)")
        if (hit.ref_px2.to_numpy() >= n_ref.reindex(hit.logical_id.astype(str)).to_numpy()).any():
            problems.append(f"{key}: ranked ordinal outside the frame's references")
        m = pq.read_table(g[g.table == "matches"].path.iloc[0]).to_pandas()
        for protocol, mp in m.groupby("protocol", observed=True):
            if mp.duplicated(["logical_id", "ordinal"]).any() or mp.duplicated(["logical_id", "rank"]).any():
                problems.append(f"{key}/{protocol}: duplicate match endpoints")
    n = manifest.model.nunique()
    checks.set("V3-01B-integrity", "PASS" if not problems and n == n_rows else "FAIL",
               "unique candidate/match keys, ordinals inside each frame, no reference matched twice",
               "; ".join(problems[:5]) or f"{n} partitions clean", "evidence/MANIFEST.csv")


def write_report(out: Path, roots: V3Roots, checks: Checks, summary: Mapping[str, Any] | None,
                 failure: str = "") -> None:
    """``REPORT.md``, ``stage.json`` and ``decision.json``: engineering status first, then the retrospective tables.

    .. code-block:: python

        write_report(out, roots, checks, summary)
    """
    lines = [f"# {TITLE}", "", f"Run `{out.name}`, written {time.strftime('%Y-%m-%d %H:%M:%S %Z')}.", "",
             "## Engineering checks", "", "| Check | Status | Expected | Observed |", "|---|---|---|---|"]
    lines += [f"| {r['id']} | {r['status']} | {r['expected']} | {r['observed']} |" for r in checks.rows.values()]
    if failure:
        lines += ["", "## Failure", "", "```", failure.strip()[-4000:], "```", "",
                  ("Expensive work stopped. Repair the cause above, then resume the same registered run with "
                   f"`sbatch slurm/v3_stage01b_rescore.sbatch {out.name.removeprefix('job_')}`.")]
    engineering = "PASS" if checks.passed() and not failure else "FAIL"
    if summary is not None:
        sc, ct, rk = summary["scores"], summary["contrasts"], summary["rankings"]
        lines += ["", "## Head study (job 62923659): SSL minus original, by readout and epoch", "",
                  "Encoders are Stage 5 development-selected checkpoints; each readout is its own comparison.", "",
                  "| Readout | Epoch | Views | AP [95%] | IR-AP [95%] | R_I@0.5 [95%] |", "|---|---:|---|---|---|---|"]
        hs = ct[(ct.archive == "head_study") & (ct.comparison == "SSL minus original")]
        for (head, epoch, views), g in hs.groupby(["head", "epoch", "views"], sort=False):
            cells = [_cell(g, m) for m in KEY_METRICS[:3]]
            lines.append(f"| {head} | {int(epoch)} | {views} | " + " | ".join(cells) + " |")
        lines += ["", "## Stage 5 fixed-update contrasts (seed mean; 95% whole-family interval)", "",
                  "| Job | Milestone | Contrast | AP [95%] | IR-AP [95%] | R_I@0.5 [95%] |",
                  "|---|---|---|---|---|---|"]
        s5 = ct[(ct.archive == "stage_05") & (ct.selection == "fixed update")
                & ct.contrast.isin(["physical patch minus pretrained", "physical global minus pretrained",
                                    "physical patch minus Poisson patch", "physical global minus Poisson global"])]
        for (job, comp, contrast), g in s5.groupby(["source_job", "comparison", "contrast"], sort=False):
            cells = [_cell(g, m) for m in KEY_METRICS[:3]]
            lines.append(f"| {job} | {comp} | {contrast} | " + " | ".join(cells) + " |")
        changed = summary["changes"]
        n_gain = int(((ct.metric == PRIMARY) & (ct.selection == "fixed update") & (ct.low_95 >= 0.01)).sum())
        reading = (f"- Interval-versus-zero readings that change from AP: {int(changed.changes.sum())} of "
                   f"{len(changed)} (`conclusion_changes.csv`).")
        ranking = (f"- Same top model by AP and by IR-AP in {int(rk.same_top.sum())} of {len(rk)} groups; median "
                   f"Kendall tau {rk.kendall_tau.median():.2f} (`rankings.csv`).")
        gain = f"- Fixed-update cells with an IR-AP interval at or above +0.010: {n_gain}."
        lines += ["", "## Readings and rankings", "", reading, ranking, gain,
                  "", ("Retrospective, exploratory metrics on the seven open development families (clean frames "
                       "only; these archives have no physical-condition evaluations). I_ref is a potential-derived "
                       "peak height, not a calibrated intensity. The scientific reading stays PENDING until the "
                       "agent has verified this evidence.")]
        write_csv(out / "key_scores.csv", sc[["key", *KEY_METRICS]], roots)
    write_json(out / "decision.json", {"stage": STAGE, "engineering": engineering, "scientific_decision": "PENDING",
                                       "reason": "retrospective and exploratory; the agent verifies the evidence"},
               roots)
    write_text(out / "REPORT.md", "\n".join(lines) + "\n", roots)
    write_json(out / "stage.json", {"stage": STAGE, "title": TITLE, "run_id": out.name, "engineering": engineering,
                                    "scientific_decision": "PENDING", "checks": list(checks.rows.values()),
                                    "failure": failure[-4000:] if failure else ""}, roots)


def _cell(g: pd.DataFrame, metric: str) -> str:
    r = g[g.metric == metric]
    if not len(r):
        return "n/a"
    r = r.iloc[0]
    return f"{r.estimate:+.4f} [{r.low_95:+.4f}, {r.high_95:+.4f}]"
