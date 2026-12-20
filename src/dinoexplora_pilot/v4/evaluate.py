"""Per-encoder evaluation: Question 1 probes and Question 2 head fits, challenge scoring, shift check and overlays.

For one frozen encoder (one at a time):

1. features of the clean nominal training frames (head inputs and probe rows);
2. four fresh head fits (21 families and the three seven-family panels) from the same keyed start, each with its
   frozen training scaling factor (least squares over matched training peaks, a separate diagnostic);
3. every development condition (clean, nominal counted, four counted same-field optical roles at the p10 dose,
   matched draws): features, all four heads' maps, decode and per-frame scoring in worker processes;
4. representation probes fitted on training rows, scored on clean and counted development rows;
5. the translation check with the 21-family head and predetermined TP/FP/FN overlays.

Outputs go to ``<run>/eval/<encoder>/`` and are sealed per encoder in the ledger.

.. code-block:: python

    evaluate_encoder(ctx, "M1_s0")
"""

import time
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from dinoexplora_pilot.v4 import represent as R
from dinoexplora_pilot.v4.common import fingerprint, log, require, torch_save, write_json, write_npz, write_parquet

PANEL_FULL = "21"


# ---------------------------------------------------------------------------------------------------------------------
# Worker tasks (spawned processes: numpy and scipy only)
# ---------------------------------------------------------------------------------------------------------------------


def _score_task(task: Mapping[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, np.ndarray]]]:
    from dinoexplora_pilot.probe_targets import geometric_mask
    from dinoexplora_pilot.v4.head import decode_frame
    from dinoexplora_pilot.v4.metrics import FrameInput, score_frame

    s = task["settings"]
    rows, events = [], []
    for k in range(len(task["center"])):
        mask = task["masks"][k] if task.get("masks") is not None else geometric_mask(float(task["alpha"][k]))
        d = decode_frame(task["center"][k], task["offset"][k], task["strength"][k], mask, task["s_train"])
        ref = task["refs"][k]
        f = FrameInput(d["score"], d["rc"] - task.get("unshift", np.zeros(2)), d["strength"], ref["rc"], ref["a"],
                       ref["overlap"], True)
        if task.get("support") is not None:
            f = _restrict(f, task["support"][k])
        row, ev = score_frame(f, s["threshold"], s["match_px"], s["delta"], s["secondary"], task["scale"],
                              s["weak_fraction"])
        rows.append({"frame": int(task["frames"][k]), **row})
        events.append(ev)
        if task.get("keep_operating"):
            n = int((d["score"] >= s["threshold"]).sum())
            rows[-1]["_pred_rc"] = d["rc"][:n].tolist()
            rows[-1]["_pred_score"] = d["score"][:n].tolist()
    return rows, events


def _restrict(f: Any, support: np.ndarray) -> Any:
    from dinoexplora_pilot.v4.metrics import FrameInput

    def inside(rc: np.ndarray) -> np.ndarray:
        r = np.rint(rc).astype(np.int64)
        ok = (r[:, 0] >= 0) & (r[:, 0] < 256) & (r[:, 1] >= 0) & (r[:, 1] < 256)
        ok[ok] = support[r[ok, 0], r[ok, 1]]
        return ok

    rc = np.asarray(f.cand_rc).reshape(-1, 2)
    keep_c = inside(rc)
    ref = np.asarray(f.ref_rc).reshape(-1, 2)
    keep_r = inside(ref)
    return FrameInput(np.asarray(f.cand_score)[keep_c], rc[keep_c], np.asarray(f.cand_strength)[keep_c], ref[keep_r],
                      np.asarray(f.ref_a)[keep_r], np.asarray(f.ref_overlap)[keep_r], f.valid)


def _pairs_task(task: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    from dinoexplora_pilot.detection import match_centers
    from dinoexplora_pilot.probe_targets import geometric_mask
    from dinoexplora_pilot.v4.head import decode_frame

    a_all, b_all = [], []
    for k in range(len(task["center"])):
        d = decode_frame(task["center"][k], task["offset"][k], task["strength"][k],
                         geometric_mask(float(task["alpha"][k])), task["s_train"])
        n = int((d["score"] >= task["threshold"]).sum())
        pi, ri, _ = match_centers(d["rc"][:n], task["refs"][k]["rc"], task["match_px"])
        a_all.append(task["refs"][k]["a"][ri])
        b_all.append(d["strength"][:n][pi])
    return np.concatenate(a_all) if a_all else np.zeros(0), np.concatenate(b_all) if b_all else np.zeros(0)


# ---------------------------------------------------------------------------------------------------------------------
# Shared inputs (built once per run)
# ---------------------------------------------------------------------------------------------------------------------


def ref_payload(ref: Any, phys: Mapping[str, Any], edges: Sequence[float]) -> dict[str, np.ndarray]:
    """Scoring view of one reference set: positions, ``I_G`` strengths and overlap categories.

    .. code-block:: python

        ref_payload(pop.labels[("clean", fid)], phys[fid], [0.0, 0.25])
    """
    p = ref.peaks
    return {"rc": p[["row", "col"]].to_numpy(np.float64), "a": p.I_G.to_numpy(np.float64),
            "overlap": R.reference_overlap(p, phys, edges)}


def settings(cfg: Mapping[str, Any]) -> dict[str, Any]:
    """Fixed scoring settings.

    .. code-block:: python

        settings(cfg)["delta"]
    """
    e = cfg["evaluation"]
    return {"threshold": float(e["threshold"]), "match_px": float(e["match_px"]), "delta": float(e["delta_px"]),
            "secondary": tuple(float(d) for d in e["secondary_delta_px"]), "weak_fraction": float(e["weak_fraction"])}


def _chunks(n: int, size: int) -> list[tuple[int, int]]:
    return [(i, min(n, i + size)) for i in range(0, n, size)]


def score_maps(pool: ProcessPoolExecutor | None, maps: Sequence[tuple[int, np.ndarray, np.ndarray, np.ndarray]],
               frames: Sequence[int], alpha: Sequence[float], refs: Sequence[Mapping[str, np.ndarray]],
               s_train: float, scale: float, sets: Mapping[str, Any], extra: Mapping[str, Any] | None = None
               ) -> tuple[list[dict[str, Any]], list[dict[str, np.ndarray]]]:
    """Decode and score predicted maps in worker processes (frame order preserved).

    .. code-block:: python

        rows, events = score_maps(pool, maps, range(525), alphas, refs, s_train, 1.0, settings(cfg))
    """
    tasks = []
    for begin, center, offset, strength in maps:
        k = np.arange(begin, begin + len(center))
        task = {"center": center, "offset": offset, "strength": strength, "frames": [frames[i] for i in k],
                "alpha": [alpha[i] for i in k], "refs": [refs[i] for i in k], "s_train": s_train, "scale": scale,
                "settings": dict(sets)}
        for key, value in (extra or {}).items():
            task[key] = [value[i] for i in k] if isinstance(value, list) else value
        tasks.append(task)
    results = pool.map(_score_task, tasks) if pool is not None else map(_score_task, tasks)
    rows, events = [], []
    for r, e in results:
        rows += r
        events += e
    return rows, events


def events_arrays(events: Sequence[Mapping[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Concatenate ranked events with their frame index.

    .. code-block:: python

        events_arrays(events)["frame"]
    """
    frame = np.concatenate([np.full(len(e["score"]), i, np.int32) for i, e in enumerate(events)]) if events else \
        np.zeros(0, np.int32)
    out = {"frame": frame}
    for key in ("score", "tp", "frac"):
        out[key] = np.concatenate([np.asarray(e[key]) for e in events]) if events else np.zeros(0)
    return out


# ---------------------------------------------------------------------------------------------------------------------
# One encoder
# ---------------------------------------------------------------------------------------------------------------------


def _fit_heads(ctx: Any, name: str, folder: Path, ex: Any, pool: Any) -> dict[str, dict[str, Any]]:
    from dinoexplora_pilot.v4.head import fit_head, predict_maps

    pop, cfg = ctx.pop, ctx.cfg
    out = {}
    index_of = {f: i for i, f in enumerate(pop.train.frame_id)}
    for panel, ids in ctx.panel_frames.items():
        path = folder / f"head_{panel}.pt"
        if path.exists():
            saved = torch.load(path, map_location="cpu", weights_only=False)
            head = ctx.head_start.__class__(int(cfg["head"]["width"]), 384 * len(cfg["head"]["blocks_a"]), 384,
                                            float(cfg["head"]["offset_bound_px"]))
            head.load_state_dict(saved["state"])
            out[panel] = {"head": head.to(ctx.device).eval().requires_grad_(False), **saved["meta"]}
            continue
        started = time.time()
        targets = ctx.targets[panel]
        fit = fit_head(ctx.head_start, ex.head_a, ex.head_b, index_of, targets, cfg, ctx.v1["detector"]["optimizer"],
                       ctx.device)
        # Frozen scaling diagnostic: one factor per head from matched training peaks.
        sel = np.array([index_of[f] for f in ids])
        maps = predict_maps(fit.head, lambda i, j, s=sel: (ex.head_a[s[i:j]], ex.head_b[s[i:j]]), len(sel), 32,
                            ctx.device)
        a_all, b_all = [], []
        tasks = []
        for begin, center, offset, strength in maps:
            k = np.arange(begin, begin + len(center))
            tasks.append({"center": center, "offset": offset, "strength": strength,
                          "alpha": pop.train.alpha_eff_mrad.to_numpy()[sel[k]].tolist(),
                          "refs": [ctx.train_refs[i] for i in sel[k]], "s_train": fit.constants["s_train"],
                          "threshold": float(cfg["evaluation"]["threshold"]),
                          "match_px": float(cfg["evaluation"]["match_px"])})
        for a, b in (pool.map(_pairs_task, tasks) if pool is not None else map(_pairs_task, tasks)):
            a_all.append(a)
            b_all.append(b)
        from dinoexplora_pilot.v4.metrics import scale_factor

        a_cat, b_cat = np.concatenate(a_all), np.concatenate(b_all)
        meta = {"constants": fit.constants, "scale": scale_factor(a_cat, b_cat), "scale_pairs": len(a_cat),
                "order_digest": fit.order_digest, "frames": len(ids), "seconds": time.time() - started,
                "final_loss": fit.history[-1]["loss"]}
        torch_save(path, {"state": {k: v.cpu() for k, v in fit.head.state_dict().items()}, "meta": meta}, ctx.roots)
        write_parquet(folder / f"head_{panel}_history.parquet", pd.DataFrame(fit.history), ctx.roots)
        out[panel] = {"head": fit.head, **meta}
        log(f"eval {name}: head {panel} fitted in {meta['seconds']:.0f} s, final loss {meta['final_loss']:.4f}, "
            f"scale {meta['scale']:.3f}")
    return out


def _overfit(ctx: Any, ex: Any) -> dict[str, Any]:
    """Small-batch overfit of the canonical head on evenly spaced training frames (frozen M0 features)."""
    from dinoexplora_pilot.v4.head import overfit_check

    ids = ctx.panel_frames[PANEL_FULL]
    n = int(ctx.cfg["head"]["overfit"]["frames"])
    picked = ids[::max(1, len(ids) // n)][:n]
    index_of = {f: i for i, f in enumerate(ctx.pop.train.frame_id)}
    refs = {f: ctx.pop.labels[("train", f)] for f in picked}
    return overfit_check(ctx.head_start, ex.head_a, ex.head_b, index_of, refs, picked, ctx.cfg,
                         ctx.v1["detector"]["optimizer"], ctx.device)


def _probe_tables(ctx: Any, name: str, train: Any, dev: Mapping[str, Any], dev_rows: Mapping[str, Any]
                  ) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Fit every probe on training rows (one fit per subset and feature set, penalty per target group) and score it
    on each development condition's rows."""
    rep = ctx.cfg["representation"]
    folds = [ctx.pop.panels[p] for p in rep["inner_folds"]]
    alphas = rep["ridge_alphas"]
    metrics, preds = [], []
    extras: dict[str, Any] = {}
    tr = ctx.train_rows

    def feature(ex: Any, subset: str, fset: str, rows: pd.DataFrame, wins: np.ndarray) -> np.ndarray:
        if fset == "position":
            return R.position_onehot(rows)
        if fset == "pixels":
            return R.raw_pixels(rows, wins)
        if fset == "b234+position":
            return np.concatenate([ex.rows[subset]["b234"], R.position_onehot(rows)], axis=1)
        return ex.rows[subset][fset]

    keep_sets = {"A": ("pre", "b11", "b234", "b234_11"), "B": ("b234",)}
    for subset, targets in (("A", R.A_TARGETS), ("B", R.B_TARGETS)):
        rows_tr = tr[subset]
        cols = list(targets)
        groups = [[0, 1]] + [[j] for j in range(2, len(cols))] if subset == "A" else None
        y_tr = rows_tr[cols].to_numpy(np.float64)
        for fset in (*R.FEATURE_SETS, "position", "pixels", "b234+position"):
            x_tr = feature(train, subset, fset, rows_tr, ctx.train_windows)
            model = R.fit_ridge(x_tr, y_tr, rows_tr.family_id.to_numpy(), folds, alphas, ctx.device, groups)
            for cond, ex in dev.items():
                rows_te = dev_rows[cond][subset]
                pred = R.predict_ridge(model, feature(ex, subset, fset, rows_te, ctx.dev_windows[cond]))
                y_te = rows_te[cols].to_numpy(np.float64)
                sc = R.regression_scores(y_te, pred, y_tr.mean(0))
                base = {"encoder": name, "condition": cond, "subset": subset, "feature_set": fset,
                        "n_train": model["n_train"], "n_test": len(y_te)}
                for j, col in enumerate(cols):
                    metrics.append(base | {"target": col, "alpha": model["alpha"][j],
                                           **{k: v[j] for k, v in sc.items()}})
                if subset == "A":
                    d2 = ((y_te[:, :2] - pred[:, :2]) ** 2).sum(1)
                    metrics.append(base | {"target": "offset_2d", "alpha": model["alpha"][0],
                                           "r2": float(np.mean(sc["r2"][:2])), "rmse": float(np.sqrt(d2.mean())),
                                           "baseline_rmse": float(np.sqrt(((y_te[:, :2] - y_tr[:, :2].mean(0)) ** 2)
                                                                          .sum(1).mean())),
                                           "mae": float(np.sqrt(d2).mean())})
                if fset in keep_sets[subset]:
                    keep = rows_te[["frame", "patch", "family_id", "alpha", "depth_bin", "overlap_bin",
                                    "kinematic_agreement"]].copy()
                    keep = keep.assign(encoder=name, condition=cond, subset=subset, feature_set=fset)
                    for j, col in enumerate(cols[:2] if subset == "A" else cols):
                        keep[f"y_{col}"], keep[f"p_{col}"] = y_te[:, j], pred[:, j]
                    if subset == "A":
                        keep["y_log_IG"] = rows_te.log_IG.to_numpy()
                    preds.append(keep)
    # Frame-level probes: thickness, scattered fraction, kinematic agreement (R2/MAE) and angle (accuracy).
    angles = np.array([1, 2, 4])
    fam_tr = ctx.pop.train.family_id.to_numpy()
    ftr, fte = ctx.train_frame_targets, ctx.dev_frame_targets
    y_tr = np.column_stack([ftr[list(R.F_TARGETS)].to_numpy(np.float64),
                            (ctx.pop.train.nominal_alpha_mrad.to_numpy()[:, None] == angles).astype(np.float64)])
    ok = np.isfinite(y_tr).all(1)
    nt = len(R.F_TARGETS)
    for fset in R.FRAME_SETS:
        model = R.fit_ridge(train.frames[fset][ok], y_tr[ok], fam_tr[ok], folds, alphas, ctx.device,
                            [[j] for j in range(nt)] + [list(range(nt, nt + 3))])
        for cond, ex in dev.items():
            pred = R.predict_ridge(model, ex.frames[fset])
            y_te = fte[list(R.F_TARGETS)].to_numpy(np.float64)
            okt = np.isfinite(y_te).all(1)
            sc = R.regression_scores(y_te[okt], pred[okt, :nt], y_tr[ok, :nt].mean(0))
            base = {"encoder": name, "condition": cond, "subset": "frame", "feature_set": fset,
                    "n_train": int(ok.sum()), "n_test": int(okt.sum())}
            for j, t in enumerate(R.F_TARGETS):
                metrics.append(base | {"target": t, "alpha": model["alpha"][j], **{k: v[j] for k, v in sc.items()}})
            truth = ctx.pop.dev.nominal_alpha_mrad.to_numpy()
            guess = angles[np.argmax(pred[:, nt:], axis=1)]
            metrics.append(base | {"target": "angle", "alpha": model["alpha"][nt], "n_test": len(truth),
                                   "accuracy": float((guess == truth).mean())})
    # Standardized 15-neighbor offset recovery and a fixed-sample PCA / clustering view (b234, clean).
    knn, pca = rep["knn"], rep["pca"]
    rng = np.random.default_rng(int(knn["seed"]))
    a_tr, a_te = tr["A"], dev_rows["clean"]["A"]
    i_tr = np.sort(rng.choice(len(a_tr), min(int(knn["train_rows"]), len(a_tr)), replace=False))
    i_te = np.sort(rng.choice(len(a_te), min(int(knn["test_rows"]), len(a_te)), replace=False))
    y_tr = a_tr[["off_row", "off_col"]].to_numpy(np.float64)
    y_te = a_te[["off_row", "off_col"]].to_numpy(np.float64)[i_te]
    pred = R.knn_offsets(train.rows["A"]["b234"][i_tr], y_tr[i_tr], dev["clean"].rows["A"]["b234"][i_te],
                         int(knn["k"]), ctx.device)
    sc = R.regression_scores(y_te, pred, y_tr[i_tr].mean(0))
    metrics.append({"encoder": name, "condition": "clean", "subset": "A", "feature_set": "b234_knn15",
                    "target": "offset_2d", "n_train": len(i_tr), "n_test": len(i_te), "r2": float(np.mean(sc["r2"])),
                    "rmse": float(np.sqrt(((y_te - pred) ** 2).sum(1).mean()))})
    rng = np.random.default_rng(int(pca["seed"]))
    b_tr, b_te = tr["B"], dev_rows["clean"]["B"]
    j_tr = np.sort(rng.choice(len(b_tr), min(int(pca["train_rows"]), len(b_tr)), replace=False))
    j_te = np.sort(rng.choice(len(b_te), min(int(pca["test_rows"]), len(b_te)), replace=False))
    view = R.pca_clusters(train.rows["B"]["b234"][j_tr], dev["clean"].rows["B"]["b234"][j_te],
                          int(pca["clusters"]), int(pca["seed"]))
    for t in R.B_TARGETS:
        metrics.append({"encoder": name, "condition": "clean", "subset": "B", "feature_set": "b234_kmeans",
                        "target": t, "n_test": len(j_te),
                        "eta2": R.eta_squared(b_te[t].to_numpy()[j_te], view["test_cluster"], int(pca["clusters"]))})
    extras["pca"] = {"rows": j_te, "xy": view["test_xy"], "cluster": view["test_cluster"],
                     "explained": view["explained"]}
    return pd.DataFrame(metrics), pd.concat(preds, ignore_index=True), extras


def _shift_check(ctx: Any, name: str, encoder: torch.nn.Module, head: Mapping[str, Any], pool: Any) -> pd.DataFrame:
    """Translate image, masks and labels together by 1-16 px per axis (no wraparound) on the fixed subset."""
    from dinoexplora_pilot.probe_targets import geometric_mask
    from dinoexplora_pilot.v3.representation import common_support, shift_array
    from dinoexplora_pilot.v4.head import predict_maps
    from dinoexplora_pilot.v4.sampler import log_window_np

    cfg = ctx.cfg
    sub = ctx.shift_frames
    shifts = [int(s) for s in cfg["evaluation"]["shift"]["pixels"]]
    fill = float(log_window_np(np.zeros((1, 1)))[0, 0])
    cases = [(0, 0)] + [(s, ax) for ax in (0, 1) for s in shifts]
    wins, masks, refs, frames, alphas, support, unshift, labels = [], [], [], [], [], [], [], []
    for i in sub:
        alpha = float(ctx.pop.dev.alpha_eff_mrad.iloc[i])
        base = geometric_mask(alpha)
        sup = common_support(base, [(s, ax) for ax in (0, 1) for s in shifts])
        ref = ctx.dev_refs["clean"][i]
        for s, ax in cases:
            wins.append(shift_array(ctx.dev_windows["clean"][i], s, ax, fill))
            masks.append(shift_array(base, s, ax, False))
            refs.append(ref)                                   # references stay in the original frame
            frames.append(i)
            alphas.append(alpha)
            support.append(sup)
            u = np.zeros(2)
            u[ax] = s
            unshift.append(u)
            labels.append((s, ax))
    wins = np.stack(wins)
    ex = R.extract(encoder, wins, {}, ctx.device, int(cfg["representation"]["extraction_batch"]), True,
                   cfg["head"]["blocks_a"], int(cfg["head"]["block_b"]), True)
    maps = list(predict_maps(head["head"], lambda i, j: (ex.head_a[i:j], ex.head_b[i:j]), len(wins), 32, ctx.device))
    rows = []
    for begin, center, offset, strength in maps:
        for k in range(len(center)):
            j = begin + k
            task = {"center": center[k:k + 1], "offset": offset[k:k + 1], "strength": strength[k:k + 1],
                    "frames": [frames[j]], "alpha": [alphas[j]], "refs": [refs[j]], "masks": [masks[j]],
                    "support": [support[j]], "unshift": unshift[j], "s_train": head["constants"]["s_train"],
                    "scale": 1.0, "settings": settings(cfg)}
            r, _ = _score_task(task)
            rows.append({"encoder": name, "shift_px": labels[j][0], "axis": "row" if labels[j][1] == 0 else "col",
                         **r[0]})
    del pool
    return pd.DataFrame(rows)


def evaluate_encoder(ctx: Any, name: str, pool: ProcessPoolExecutor | None) -> Path:
    """Run steps 1-5 of the module docstring for one encoder and seal its outputs.

    .. code-block:: python

        evaluate_encoder(ctx, "M0", pool)
    """
    from dinoexplora_pilot.v4.head import predict_maps
    from dinoexplora_pilot.v4.model import tensor_digest
    from dinoexplora_pilot.v4.train import load_encoder

    cfg = ctx.cfg
    folder = ctx.roots.guard(ctx.runs_dir / "eval" / name)
    encoder = load_encoder(ctx, name, ctx.device)
    digest = tensor_digest(encoder.state_dict())
    identity = fingerprint({"encoder": digest, "eval": ctx.eval_identity})
    key = f"eval/{name}"
    if ctx.ledger.done(key, identity):
        return folder
    started = time.time()
    rep = cfg["representation"]
    batch, tf32 = int(rep["extraction_batch"]), rep["feature_precision"] == "tf32"
    ex_train = R.extract(encoder, ctx.train_windows, ctx.train_rows, ctx.device, batch, True, cfg["head"]["blocks_a"],
                         int(cfg["head"]["block_b"]), tf32)
    log(f"eval {name}: training features in {time.time() - started:.0f} s")
    overfit = None
    if name == "M0":
        overfit = _overfit(ctx, ex_train)
        log(f"eval {name}: small-batch head overfit drop {overfit['relative_drop']:.2f} "
            f"(required {overfit['required_drop']:.2f})")
        require(overfit["passed"], f"the head cannot overfit {len(overfit['frames'])} frames: {overfit}")
    heads = _fit_heads(ctx, name, folder, ex_train, pool)
    require(all(p.grad is None for p in encoder.parameters()), "encoder received gradients")
    sets = settings(cfg)
    dev_ex, frame_rows, all_events = {}, [], {}
    overlay_rows = []
    for cond in cfg["evaluation"]["conditions"]:
        keep_rows = cond in ("clean", "nominal_counted")
        ex = R.extract(encoder, ctx.dev_windows[cond], ctx.dev_rows[cond] if keep_rows else {}, ctx.device, batch,
                       True, cfg["head"]["blocks_a"], int(cfg["head"]["block_b"]), tf32)
        n = len(ctx.pop.dev)
        alphas = ctx.dev_alpha[cond]
        refs = ctx.dev_refs[cond]
        for panel, h in heads.items():
            maps = list(predict_maps(h["head"], lambda i, j, e=ex: (e.head_a[i:j], e.head_b[i:j]), n, 32, ctx.device))
            overlay = name in cfg["evaluation"]["overlay"]["encoders"] and panel == PANEL_FULL and \
                cond in cfg["evaluation"]["overlay"]["conditions"]
            rows, events = score_maps(pool, maps, list(range(n)), alphas, refs, h["constants"]["s_train"],
                                      h["scale"], sets, {"keep_operating": overlay})
            table = pd.DataFrame(rows)
            if overlay:
                pick = table.frame.isin(ctx.overlay_frames)
                for r in table[pick].to_dict("records"):
                    overlay_rows.append({"encoder": name, "condition": cond, "frame": r["frame"],
                                         "pred_rc": r["_pred_rc"], "pred_score": r["_pred_score"]})
                table = table.drop(columns=["_pred_rc", "_pred_score"])
            frame_rows.append(table.assign(encoder=name, panel=panel, condition=cond))
            all_events[f"{panel}|{cond}"] = events_arrays(events)
        if keep_rows:
            dev_ex[cond] = ex
        else:
            del ex
        log(f"eval {name}: condition {cond} scored ({time.time() - started:.0f} s)")
    scores = pd.concat(frame_rows, ignore_index=True)
    write_parquet(folder / "frame_scores.parquet", scores, ctx.roots)
    write_npz(folder / "events.npz", {f"{k}|{f}": v for k, ev in all_events.items() for f, v in ev.items()},
              ctx.roots)
    probes, preds, extras = _probe_tables(ctx, name, ex_train, dev_ex, ctx.dev_rows)
    write_parquet(folder / "probe_metrics.parquet", probes, ctx.roots)
    write_parquet(folder / "probe_predictions.parquet", preds, ctx.roots)
    write_npz(folder / "pca.npz", {k: np.asarray(v) for k, v in extras["pca"].items()}, ctx.roots)
    shift = _shift_check(ctx, name, encoder, heads[PANEL_FULL], pool)
    write_parquet(folder / "shift_check.parquet", shift, ctx.roots)
    outputs = [folder / f for f in ("frame_scores.parquet", "events.npz", "probe_metrics.parquet",
                                    "probe_predictions.parquet", "pca.npz", "shift_check.parquet")]
    if overlay_rows:
        write_parquet(folder / "overlays.parquet", pd.DataFrame(overlay_rows), ctx.roots)
        outputs.append(folder / "overlays.parquet")
    outputs += [folder / f"head_{p}.pt" for p in heads]
    require(tensor_digest(encoder.state_dict()) == digest, "the encoder changed during evaluation")
    meta = {"encoder": name, "encoder_digest": digest, "seconds": time.time() - started,
            "heads": {p: {k: v for k, v in h.items() if k != "head"} for p, h in heads.items()},
            "encoder_unchanged": True, "encoder_gradients": "none", "head_overfit_check": overfit}
    write_json(folder / "eval.json", meta, ctx.roots)
    outputs.append(folder / "eval.json")
    ctx.ledger.seal(key, identity, outputs, {"seconds": meta["seconds"]})
    log(f"eval {name}: complete in {meta['seconds']:.0f} s")
    del ex_train, dev_ex
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return folder
