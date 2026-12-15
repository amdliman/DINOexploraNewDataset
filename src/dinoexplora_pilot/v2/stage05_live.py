"""Live and read-only presentation of the Stage 5 worker's committed artifacts."""

import fcntl
import json
import os
import subprocess
import sys
import time

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import clear_output, display
from PIL import Image

from dinoexplora_pilot.v2.common import load_v2_config, v2_roots


def table(path):
    try:
        return pd.read_csv(path)
    except (pd.errors.EmptyDataError, FileNotFoundError):
        return pd.DataFrame()


def active(root):
    try:
        with (root / ".writer.lock").open("r") as stream:
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return True
        return False
    except FileNotFoundError:
        return False


def events(path):
    if not path.exists():
        return pd.DataFrame()
    rows = []
    with path.open() as stream:
        for line in stream:
            if line.endswith("\n"):
                rows.append(json.loads(line))
    return pd.DataFrame(rows)


def show_panels(out, curves, frame=None, seed=0, update=None, objective="global_patch"):
    """Same frame and common probability scale across baseline, Poisson and physical EMA snapshots."""
    base = out / "milestones/pretrained/u000000"
    panels = table(base / "panels.csv")
    if panels.empty:
        return
    frame = frame or panels.frame_id.iloc[0]
    if frame not in set(panels.frame_id):
        raise ValueError(f"Choose one of the saved frame IDs: {panels.frame_id.tolist()}")
    paths = [("Pretrained · step 0", base)]
    subset = curves.query("control == 'head' and objective == @objective and seed == @seed")
    if not subset.empty:
        u = int(subset["update"].max()) if update is None else update
        for r in subset[subset["update"] == u].sort_values("views").itertuples():
            paths.append((f"{r.views} · seed {seed} · update {u}", out / "milestones" / r.run / f"u{u:06d}"))
    fig, axes = plt.subplots(len(paths), 1, figsize=(9, 2.9 * len(paths)), squeeze=False)
    for ax, (title, folder) in zip(axes.flat, paths, strict=True):
        row = table(folder / "panels.csv").set_index("frame_id").loc[frame]
        with Image.open(folder / row.file) as image:
            ax.imshow(image)
        ax.set_title(title, fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    display(fig)
    plt.close(fig)


def show(out, detailed=False, frame=None, seed=0, update=None, objective="global_patch"):
    progress = events(out / "progress.jsonl")
    if progress.empty:
        print("Waiting for the worker to verify its inputs.", flush=True)
        return
    last = progress.iloc[-1]
    print(
        f"{last.utc}   {last.phase}   {last.run}   {last.completed_update}/{last.horizon} SSL updates"
        f"   elapsed {last.elapsed_s / 60:.1f} min"
    )
    stream = progress[progress.phase == "training"]
    checkpoints = progress[progress.phase == "checkpoint"]
    if not checkpoints.empty:
        cp = checkpoints.iloc[-1]
        print(f"Latest recovery checkpoint   {cp.run}   update {cp.completed_update}")
    curves = table(out / "learning_curves.csv")
    if curves.empty:
        return
    heads = curves[curves.control == "head"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3))
    if not stream.empty:
        for key, group in stream.groupby("run"):
            group = group.drop_duplicates("completed_update", keep="last").sort_values("completed_update")
            label = key.split("-u")[1].split("-", 1)[1]
            axes[0].plot(group.completed_update, group.global_loss, label=label, lw=1)
            if group.patch_loss.notna().any():
                axes[0].plot(group.completed_update, group.patch_loss, ls=":", label=label + " patch", lw=1)
        if last.phase == "training":
            row = stream.iloc[-1]
            speed = 1 / (row.wait_seconds + row.step_seconds)
            print(
                f"Epoch {int(row.epoch)}   {speed:.2f} updates/s   current trajectory training ETA "
                f"{(row.horizon - row.completed_update) / speed / 60:.1f} min"
            )
        axes[0].legend(fontsize=6)
    axes[0].set(xlabel="Completed SSL updates", ylabel="Global loss (solid), patch loss (dotted)")
    ref = heads[heads.objective == "pretrained"].iloc[0]
    axes[1].axhline(ref.ap, color="black", ls="--", label="Pretrained DINO")
    for key, g in heads[heads.seed >= 0].groupby("run"):
        g = g.sort_values("update")
        axes[1].plot([0, *g["update"]], [ref.ap, *g.ap], marker=".", label=key.split("-u")[1].split("-", 1)[1])
    axes[1].legend(fontsize=6)
    axes[1].set(xlabel="Completed SSL updates", ylabel="Pooled development AP at 2 px")
    fig.tight_layout()
    display(fig)
    plt.close(fig)
    columns = [
        "objective",
        "views",
        "seed",
        "update",
        "ap",
        "f1",
        "precision",
        "recall",
        "p_at_k",
        "tp",
        "fp",
        "fn",
        "median_error_px",
    ]
    display(heads[columns])
    display(curves.pivot(index=["objective", "views", "seed", "update"], columns="control", values="ap"))
    per_seed = []
    for (obj, s, u), g in heads[heads.seed >= 0].groupby(["objective", "seed", "update"]):
        v = g.set_index("views")
        if "physical" in v.index:
            for m in ("ap", "f1"):
                per_seed.append(
                    {
                        "objective": obj,
                        "seed": s,
                        "update": u,
                        "metric": m,
                        "physical minus pretrained": v.loc["physical", m] - ref[m],
                        "physical minus Poisson": v.loc["physical", m] - v.loc["poisson_only", m]
                        if "poisson_only" in v.index
                        else "pending",
                    }
                )
    if per_seed:
        display(pd.DataFrame(per_seed))
    else:
        print("Paired development comparisons pending.")
    show_panels(out, curves, frame, seed, update, objective)
    if detailed:
        pairs = table(out / "paired_contrasts.csv")
        if not pairs.empty:
            cohort = pairs[(pairs.metric == "ap") & pairs.contrast.str.startswith("63 minus 21 families")]
            if not cohort.empty:
                main = int(progress.horizon.max())
                columns = ["contrast", "seed_0", "seed_1", "point", "low_95", "high_95"]
                for label in ("fixed_2000", "fixed_1000", "fixed_500", "fixed_250", "validation_selected"):
                    subset = cohort.loc[cohort.comparison == label, columns]
                    if subset.empty:
                        continue
                    title = (
                        "Development-selected checkpoints"
                        if label == "validation_selected"
                        else label.replace("_", " ")
                    )
                    print(f"Main fixed budget · update {main}" if label == f"fixed_{main}" else title)
                    display(subset)
            display(pairs[pairs.metric == "ap"].drop(index=cohort.index).drop(columns=["terms", "status"]))
            fixed = pairs[
                (pairs.metric == "ap")
                & pairs.contrast.isin(["physical patch minus pretrained", "physical patch minus Poisson patch"])
            ]
            for r in fixed.itertuples():
                verdict = {
                    "above": "supports a gain",
                    "below": "supports a loss",
                    "includes": "is inconclusive about direction",
                }[r.relative_to_zero]
                print(
                    f"{r.comparison}, {r.contrast} {verdict}. ΔAP {r.point:+.5f} "
                    f"[{r.low_95:+.5f}, {r.high_95:+.5f}]. The interval is {r.relative_to_gain} +0.01 AP.".replace(
                        "is includes", "includes"
                    )
                )
        chosen = table(out / "validation_choices.csv")
        if not chosen.empty:
            display(chosen)
        fig, ax = plt.subplots(figsize=(7, 3))
        for r in heads.itertuples():
            path = out / "milestones" / r.run / f"u{r.update:06d}" / "exports/head/pr_curve.parquet"
            pr = pd.read_parquet(path)
            ax.plot(pr.recall, pr.precision, lw=0.8, label=f"{r.views} {r.objective} s{r.seed} u{r.update}")
        ax.set(xlabel="Recall", ylabel="Ranked precision")
        ax.legend(fontsize=5, ncol=2)
        display(fig)
        plt.close(fig)


def assess(config, run_id, mode, preset, minutes=170, refresh=20):
    from dinoexplora_pilot.v2.stage05 import directory

    cfg = load_v2_config(config)
    roots = v2_roots(cfg)
    root = directory(roots, run_id)
    out = root / "assessment"
    presets = {
        "patch-long": (2000, "global_patch"),
        "global-long": (2000, "global"),
        "patch-short": (500, "global_patch"),
        "first-comparison": (500, "both"),
        "core-long": (2000, "both"),
        "expanded-short": (500, "both"),
        "expanded-long": (2000, "both"),
    }
    horizon, objective = presets[preset]
    families = 63 if preset.startswith("expanded-") else 21
    if mode not in ("train_or_resume", "watch", "replay"):
        raise ValueError("mode must be train_or_resume, watch or replay")
    if mode == "replay":
        if not out.exists():
            raise FileNotFoundError(out)
        show(out, detailed=True, objective=objective if objective != "both" else "global_patch")
        return out
    worker = None
    if mode == "train_or_resume" and not active(root):
        import torch

        if not os.environ.get("SLURM_JOB_ID") or not torch.cuda.is_available():
            raise RuntimeError("Start train_or_resume in your allocated Perlmutter A100 job")
        if (root / "plan.json").is_file():
            plan = json.loads((root / "plan.json").read_text())
            expected = {"global", "global_patch"} if objective == "both" else {objective}
            observed = {s.split(f"-u{horizon}-")[-1].split("-")[0] for s in plan["cell"]}
            if plan["families"] != families or plan["horizon"] != horizon or expected != observed:
                raise ValueError("Run ID and chosen preset differ")
            if (out / "stage.json").exists() and json.loads((out / "stage.json").read_text())["state"] == "complete":
                show(out, detailed=True, objective=objective if objective != "both" else "global_patch")
                return out
        action = "resume" if (root / "plan.json").exists() else "compare"
        log = roots.guard(out / f"worker-{time.time_ns()}.log")
        log.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "dinoexplora_pilot.v2",
            action,
            "--config",
            str(config),
            "--run-id",
            run_id,
            "--families",
            str(families),
            "--objective",
            objective,
            "--updates",
            str(horizon),
            "--minutes",
            str(minutes),
        ]
        with log.open("ab") as stream:
            worker = subprocess.Popen(cmd, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
    while True:
        clear_output(wait=True)
        show(out, objective=objective if objective != "both" else "global_patch")
        if worker and worker.poll() is not None:
            if worker.returncode and not active(root):
                raise RuntimeError(f"Worker exited {worker.returncode}. See {log}")
            if not active(root):
                break
        if worker is None and not active(root):
            break
        time.sleep(refresh)
    show(out, detailed=True, objective=objective if objective != "both" else "global_patch")
    return out
