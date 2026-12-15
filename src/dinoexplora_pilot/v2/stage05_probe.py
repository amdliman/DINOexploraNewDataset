"""Fresh frozen-protocol detector fits and atomic, replayable development milestones."""

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from matplotlib.figure import Figure

from dinoexplora_pilot import pilot, stage06
from dinoexplora_pilot.audit import sha256_file
from dinoexplora_pilot.backbone import build_backbone
from dinoexplora_pilot.detection import write_exports
from dinoexplora_pilot.probe import fit_fresh, tensor_sha256
from dinoexplora_pilot.probe_budget import heatmaps
from dinoexplora_pilot.v2 import controls, features, readouts, stage02
from dinoexplora_pilot.v2.common import fingerprint, write_csv, write_json
from dinoexplora_pilot.v2.stage04 import write_npz
from dinoexplora_pilot.v2.stage04_report import save_png
from dinoexplora_pilot.v2.stage05_plan import read, require
from dinoexplora_pilot.views import log_window


def prepare(config, device, path, plan, emit):
    r = stage02.load_run(config, "snapshots", device, lambda msg: emit("probe_inputs", 0, detail=msg))
    record = stage02.load_protocol(r, path)
    p = record["protocol"]
    spec = p["readout"]
    start = readouts.canonical(spec, r.p, r.s6.probe_seed)
    require(tensor_sha256(start) == spec["canonical_sha256"], "canonical head changed")
    fit = p["fit"]
    require(
        r.ctx.decode.protocol().items() <= p["scoring"].items() and r.ctx.k == p["scoring"]["precision_at"],
        "development scoring protocol differs",
    )
    require(
        r.s6.batch == fit["effective_batch"]
        and r.s6.order_seed == fit["order"]["order_seed"]
        and r.s6.probe_seed == fit["order"]["probe_seed"]
        and dict(r.s6.optimizer) == {k: v for k, v in fit["optimizer"].items() if k not in ("name", "schedule")},
        "frozen head optimizer/order",
    )
    require(
        r.pos_weight == p["inputs"]["pos_weight"]
        and features.PREPROCESSING == p["features"]["preprocessing"]
        and features.NORMALIZATION == p["features"]["normalization"],
        "frozen weight and input normalization",
    )
    if not plan.get("smoke"):
        require(not any(row["status"] == "FAIL" for row in r.ledger.rows), "frozen probe inputs, device or derangement")
        require(
            features.extraction_identity(device, r.precision, r.s6.extraction_batch) == p["features"]["extraction"]
            and stage06.head_spec(device) == fit["head_precision"],
            "frozen detector precision",
        )
        require(
            len(r.frames["train"]) == 1575 and len(r.frames["validation"]) == 525 and len(r.families) == 7,
            "frozen detector sample sizes",
        )
    require(len(r.panels) > 0, "no seeded validation frame")
    return r, start


def encoder_for(run, snap):
    if snap.get("pretrained"):
        model, report = build_backbone(run.ctx.v1["backbone"], run.device)
        require(report["sha256"] == snap["file_sha256"], "pretrained file digest differs")
        return model.eval().requires_grad_(False)
    return pilot.load_encoder(run.ctx.v1, Path(snap["path"]), run.device, snap["file_sha256"])


def extract(run, encoder, images):
    return features.extract_layers(encoder, images, [2], run.s6.extraction_batch, run.device, run.precision)[0][2]


def overlay(run, score, heat, path, title):
    fid = score.frame_id
    window = log_window(
        torch.from_numpy(
            run.stacks.plane(run.frames["validation"].set_index("frame_id").loc[fid].to_dict() | {"frame_id": fid})[0]
        )
    ).numpy()
    refs = score.references[["row", "col"]].to_numpy()
    matched_pred, matched_ref, _ = score.primary
    preds = score.candidates[: score.n_primary, :2]
    fig = Figure(figsize=(8, 3))
    axes = fig.subplots(1, 3)
    axes[0].imshow(window, cmap="gray", vmin=0, vmax=1)
    axes[0].scatter(*refs[:, ::-1].T, s=9, facecolors="none", edgecolors="deepskyblue", linewidths=0.5)
    axes[0].set_title(f"A7 references ({len(refs)})")
    axes[1].imshow(heat, vmin=0, vmax=1, cmap="viridis")
    axes[1].set_title("Detector probability")
    axes[2].imshow(window, cmap="gray", vmin=0, vmax=1)
    for xy, label, color, marker in [
        (preds[matched_pred], "TP", "lime", "+"),
        (np.delete(preds, matched_pred, axis=0), "FP", "tomato", "x"),
        (np.delete(refs, matched_ref, axis=0), "FN", "deepskyblue", "."),
    ]:
        axes[2].scatter(*xy[:, ::-1].T, s=9, c=color, marker=marker, linewidths=0.6, label=f"{label} {len(xy)}")
    axes[2].legend(loc="upper right", fontsize=6)
    axes[2].plot([9, 11], [245, 245], color="white", lw=2)
    axes[2].set_title("Matches within 2 px")
    for ax in axes:
        ax.set_axis_off()
    fig.suptitle(f"{title}\n{fid}", fontsize=9)
    save_png(fig, path, run.ctx.roots)


def score(run, head, x, folder, title, emit, u):
    roots, k = run.ctx.roots, run.ctx.k
    train_maps, _, _ = heatmaps(head, x["train"], *run.targets["train"], run.pos_weight, run.s6.batch)
    mean = train_maps.mean(axis=0, dtype=np.float64).astype(np.float32)
    del train_maps
    np.save(roots.guard(folder / "mean_training_map.npy"), mean)
    frames = run.frames["validation"]
    maps, sums, counts = heatmaps(head, x["validation"], *run.targets["validation"], run.pos_weight, run.s6.batch)
    scores = []
    for i in range(0, len(frames), run.s6.batch):
        end = i + run.s6.batch
        scores.extend(stage02.frame_scores(run, frames.iloc[i:end], maps[i:end], sums[i:end], counts[i:end]))
        emit("validation", u, frames_scored=len(scores), frames_total=len(frames))
    found = {s.frame_id: s.candidates for s in scores}
    panel_maps = {}
    names = []
    for i, s in enumerate(scores):
        if s.frame_id in run.panels:
            name = stage06.safe_id(s.frame_id)
            panel_maps[s.frame_id] = maps[i]
            overlay(run, s, maps[i], folder / "panels" / f"{name}.png", title)
            names.append({"frame_id": s.frame_id, "file": f"panels/{name}.png", **s.counts()})
    write_csv(folder / "panels.csv", pd.DataFrame(names), roots)
    write_npz(folder / "panel_heatmaps.npz", panel_maps, roots)
    vals = {}
    for control in ("head", "mean_map", "wrong_frame"):
        emit("scoring", u, control=control)
        if control == "mean_map":
            scores = controls.score_lists(
                frames, controls.shared_map_lists(mean, frames, run.ctx.decode), run.ctx.references, run.ctx.decode
            )
        elif control == "wrong_frame":
            scores = controls.score_lists(frames, found, run.ctx.references, run.ctx.decode, run.donor_of["validation"])
        tables = controls.evaluation_tables(frames[["frame_id", "family_id", "nominal_alpha_mrad", "depth_A"]], scores)
        write_exports(tables, roots.guard(folder / "exports" / control))
        summary = controls.summarize(tables, k=k, n_bins=run.ctx.n_bins)
        vals[control] = {
            key: summary[key]
            for key in (
                "ap",
                "f1",
                "p_at_k",
                "precision",
                "recall",
                "tp",
                "fp",
                "fn",
                "median_error_px",
                "references",
                "frames",
            )
        }
        if control == "head":
            draws = stage02.family_draws(run, {"head": tables})
            by_family = controls.frame_rows(tables, k).merge(
                frames[["frame_id", "family_id"]], on="frame_id", suffixes=("", "_source")
            )
            grouped = by_family.groupby("family_id")[["tp", "fp", "fn"]].sum().loc[run.families]
            tp, fp, fn = (run.weights @ grouped.to_numpy()).T
            draws["f1_head"] = 2 * tp / (2 * tp + fp + fn)
            require(
                all(abs(draws[f"{m}_head"][0] - summary[m]) < 1e-9 for m in ("ap", "f1", "p_at_k")),
                "resampled point estimate differs from pooled Stage 2 scorer",
            )
            write_npz(folder / "draws.npz", draws, roots)
    return vals


def evaluate(run, start, folder, snap, protocol, plan, key, u, emit, job):
    """Publish the complete fit, scores, exports and panels with one directory rename."""
    roots = run.ctx.roots
    temp = roots.guard(folder.with_name(f".{folder.name}.{time.time_ns()}.partial"))
    temp.mkdir(parents=True)
    begun = time.monotonic()
    emit("extracting", u, split="train")
    enc = encoder_for(run, snap)
    state = tensor_sha256(enc)
    x = {}
    for split, images in run.images.items():
        emit("extracting", u, split=split, frames=len(images))
        x[split] = extract(run, enc, images)
    del enc
    t1 = time.monotonic()
    fit = protocol["fit"]
    emit("fitting", u, head_updates=0)
    epochs = 1 if plan.get("smoke") else fit["epochs"]
    fitter, history = fit_fresh(
        start,
        run.s6.optimizer,
        x["train"],
        *run.targets["train"],
        list(run.frames["train"].frame_id),
        run.pos_weight,
        epochs=epochs,
        batch=run.s6.batch,
        order_seed=run.s6.order_seed,
        log=lambda msg: emit("fitting", u, detail=msg),
    )
    require(
        len(history) == (math.ceil(len(x["train"]) / run.s6.batch) if plan.get("smoke") else 500),
        "incomplete detector fit",
    )
    head = fitter.head.eval().requires_grad_(False)
    digest = stage06.save_head(head, roots.guard(temp / "head.pt"), plan["readout_sha256"])
    write_csv(temp / "fit_history.csv", history, roots)
    t2 = time.monotonic()
    vals = score(run, head, x, temp, f"{key} · update {u}", emit, u)
    result = {
        "run": key,
        "update": u,
        "job": job,
        "encoder": snap,
        "encoder_state": state,
        "head_sha256": digest,
        "canonical_sha256": tensor_sha256(start),
        "head_updates": len(history),
        "train_frames": len(x["train"]),
        "order_sha256": fingerprint(history.batch_sha256.tolist()),
        "protocol_sha256": plan["readout_sha256"],
        "plan_sha256": fingerprint(plan),
        "metrics": vals,
        "times": {"extract_s": t1 - begun, "fit_s": t2 - t1, "score_s": time.monotonic() - t2},
    }
    if key == "pretrained" and not plan.get("smoke"):
        require(
            digest == protocol["design"]["head_sha256"] and abs(vals["head"]["ap"] - protocol["design"]["ap"]) < 1e-9,
            "fresh pretrained detector did not reproduce Stage 2",
        )
    result["files"] = {str(p.relative_to(temp)): sha256_file(p) for p in sorted(temp.rglob("*")) if p.is_file()}
    write_json(temp / "result.json", result, roots)
    temp.rename(roots.guard(folder))
    emit("milestone", u, **vals["head"], folder=str(folder))
    return result


def load_result(folder, plan):
    result = read(folder / "result.json")
    require(
        result["plan_sha256"] == fingerprint(plan) and result["protocol_sha256"] == plan["readout_sha256"],
        "incompatible saved evaluation",
    )
    for name, digest in result["files"].items():
        require(sha256_file(folder / name) == digest, f"milestone artifact changed: {folder / name}")
    return result


def replay(run, folder, result):
    """Strict reload and re-score the original extraction/head minibatches containing the seeded frames."""
    enc = encoder_for(run, result["encoder"])
    require(tensor_sha256(enc) == result["encoder_state"], "selected EMA state differs")
    head = pilot.load_head(folder / "head.pt", result["head_sha256"], result["protocol_sha256"]).to(run.device)
    frames, images = run.frames["validation"], run.images["validation"]
    b = run.s6.batch
    require(b == run.s6.extraction_batch, "seeded replay expects the frozen 64-frame fit/extraction layout")
    saved = pd.read_csv(folder / "panels.csv").set_index("frame_id")
    checks = []
    with np.load(folder / "panel_heatmaps.npz") as stored:
        for begin in sorted({(i // b) * b for i, fid in enumerate(frames.frame_id) if fid in saved.index}):
            idx = slice(begin, begin + b)
            x = extract(run, enc, images[idx])
            y, m = run.targets["validation"]
            maps, sums, counts = heatmaps(head, x, y[idx], m[idx], run.pos_weight, b)
            for j, fid in enumerate(frames.frame_id.iloc[idx]):
                if fid not in saved.index:
                    continue
                rec = stage02.frame_scores(
                    run, frames.iloc[[begin + j]], maps[j : j + 1], sums[j : j + 1], counts[j : j + 1]
                )[0]
                check = {
                    "frame_id": fid,
                    "exact_map": np.array_equal(maps[j], stored[fid]),
                    **{k: int(v) == int(saved.loc[fid, k]) for k, v in rec.counts().items() if k in ("tp", "fp", "fn")},
                }
                require(all(v for k, v in check.items() if k != "frame_id"), f"selected replay differs: {fid}")
                checks.append(check)
    require(len(checks) == len(run.panels), "incomplete replay")
    return checks
