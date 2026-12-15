"""Compare detection heads on five frozen DINO encoders, using the existing Stage 2/5 fit and scoring protocols."""

import argparse
import fcntl
import re
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from dinoexplora_pilot import stage06
from dinoexplora_pilot.audit import sha256_file
from dinoexplora_pilot.probe import CHANNELS, PATCH, canonical_head, tensor_sha256
from dinoexplora_pilot.v2 import features, readouts, stage02, stage05_probe
from dinoexplora_pilot.v2.common import DEFAULT_V2_CONFIG, fingerprint, load_v2_config, v2_roots, write_csv, write_json
from dinoexplora_pilot.v2.metrics import ranked_ap
from dinoexplora_pilot.v2.stage05_plan import read, require, verified

# The two spatial heads have identical weights and capacity at initialization. Only the second input differs.
LAYERS = {"linear_early": [2], "spatial_early": [2, 2], "spatial_early_late": [2, 11]}
VIEWS = ("physical", "poisson_only")


class SpatialHead(nn.Module):
    """Add a neighborhood-dependent correction to the original per-patch pixel logits."""

    def __init__(self, seed, width):
        super().__init__()
        self.early = canonical_head(seed).conv
        self.context = nn.Sequential(
            nn.Conv2d(2 * CHANNELS, width, 1),
            nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(width, PATCH**2, 1),
        )
        # Start with the simple head’s prediction. The last residual layer learns first.
        nn.init.zeros_(self.context[-1].weight)
        nn.init.zeros_(self.context[-1].bias)

    def forward(self, x):
        logits = F.pixel_shuffle(self.early(x[:, :CHANNELS].contiguous()) + self.context(x), PATCH)
        return logits, logits.sigmoid()


def canonical(name, seed, width):
    if name == "linear_early":
        return canonical_head(seed)
    require(name in LAYERS, f"unknown head {name}")
    with torch.random.fork_rng(devices=[]), torch.device("cpu"):
        torch.manual_seed(readouts.init_seed({"head": "spatial_residual", "width": width}, seed))
        return SpatialHead(seed, width).eval().requires_grad_(False)


def folder_for(cfg, run_id):
    require(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}", run_id), "invalid head-study run ID")
    roots = v2_roots(cfg)
    return roots.guard(roots.reports / "head_study" / run_id)


def selected_encoders(source):
    choices = pd.read_csv(verified(source, "validation_choices.csv"))
    rows = choices.loc[choices.selected & choices.objective.eq("global_patch")].sort_values(["views", "seed"])
    require(
        sorted(zip(rows.views, rows.seed)) == sorted((v, s) for v in VIEWS for s in (0, 1)),
        "expected both physical and Poisson masked-patch seeds",
    )
    inputs = [("pretrained", 0, "pretrained", -1)]
    inputs.extend((r.run, r.update, r.views, r.seed) for r in rows.itertuples())
    encoders = {}
    for run, update, views, seed in inputs:
        result = read(verified(source, f"milestones/{run}/u{update:06d}/result.json"))
        require((result["run"], result["update"]) == (run, update), "checkpoint identity differs")
        name = "pretrained" if seed == -1 else f"{views}_s{seed}"
        encoders[name] = {
            k: result[k]
            for k in ("encoder", "encoder_state", "head_sha256", "canonical_sha256", "order_sha256", "protocol_sha256")
        } | {"run": run, "update": update, "views": views, "seed": seed, "anchor_ap": result["metrics"]["head"]["ap"]}
    return encoders


def family_scores(folder):
    """Re-score ranked events separately within each development family (pooled AP is not their average)."""
    tables = folder / "exports" / "head"
    frames = pd.read_parquet(tables / "frames.parquet").set_index("frame_id")
    events = pd.read_parquet(tables / "ap_events.parquet", columns=["frame_id", "score", "tp"])
    result = []
    for family, members in frames.groupby("family_id", observed=True):
        group = events[events.frame_id.isin(members.index)]
        refs = int(members.n_references.sum())
        result.append(
            {
                "family": family,
                "ap": ranked_ap(group.score.to_numpy(), group.tp.to_numpy(), refs),
                "frames": len(members),
                "references": refs,
                **members[["tp", "fp", "fn"]].sum().to_dict(),
            }
        )
    return pd.DataFrame(result)


def fit_one(run, tokens, record, name, target, plan, roots):
    """Train once to the longest budget, then score each saved epoch on exactly the same frames."""
    labels = plan["settings"]
    budgets = labels["epochs"]
    arch = {"head": name, "layers": LAYERS[name], "width": labels["residual_width"]}
    head = canonical(name, run.s6.probe_seed, arch["width"])
    init = tensor_sha256(head)
    inputs = {split: features.stacked(grids, arch["layers"]) for split, grids in tokens.items()}
    heads, history, curves = stage02.fit_readout(run, head, inputs, budgets)
    write_csv(target / "fit_history.csv", history, roots)
    write_csv(target / "loss_curves.csv", curves, roots)
    protocol = fingerprint({"plan": fingerprint(plan), "architecture": arch, "start": init})
    results = []
    for epoch in budgets:
        out = target / f"e{epoch:03d}"
        out.mkdir()
        prefix = history[history.epoch < epoch]
        digest = stage06.save_head(heads[epoch], out / "head.pt", protocol)
        title = f"{record['run']} (SSL {record['update']}) / {name} / head epoch {epoch}"
        run.log(f"Scoring {title}")
        metrics = stage05_probe.score(run, heads[epoch], inputs, out, title, lambda *a, **kw: None, epoch)
        order = fingerprint(prefix.batch_sha256.tolist())
        if name == "linear_early" and epoch == 20:
            require(
                init == record["canonical_sha256"]
                and order == record["order_sha256"]
                and digest == record["head_sha256"]
                and abs(metrics["head"]["ap"] - record["anchor_ap"]) < 1e-9,
                f"20-epoch simple head differs from its archived Stage 5 fit: {title}",
            )
        write_csv(out / "families.csv", family_scores(out), roots)
        results.append(
            {
                "epoch": epoch,
                "architecture": arch,
                "parameters": readouts.parameters(head),
                "initial_state": init,
                "head_state": digest,
                "batch_order": order,
                "updates": len(prefix),
                "metrics": metrics,
            }
        )
    return results


def paired_row(contrast, head, epoch, view, differences):
    """Each seed's array starts with its pooled point, followed by shared whole-family bootstrap draws."""
    average = np.mean(differences, axis=0)
    low, high = np.quantile(average[1:], [0.025, 0.975])
    return {
        "contrast": contrast,
        "head": head,
        "epoch": epoch,
        "views": view,
        "seed0": differences[0][0],
        "seed1": differences[1][0],
        "delta_ap": average[0],
        "low_95": low,
        "high_95": high,
    }


def paired_comparisons(values, epochs):
    """Keep encoder effects, head effects, and whether the SSL advantage grows with the head separate."""

    def draws(view, head, epoch):
        names = ["pretrained"] * 2 if view == "pretrained" else [f"{view}_s{s}" for s in (0, 1)]
        return np.stack([values[name, head, epoch] for name in names])

    rows = []
    for head in LAYERS:
        for i, epoch in enumerate(epochs):
            original = draws("pretrained", head, epoch)
            for view in VIEWS:
                gain = draws(view, head, epoch) - original
                rows.append(paired_row("SSL minus original", head, epoch, view, gain))
                if head != "linear_early":
                    simple_gain = draws(view, "linear_early", epoch) - draws("pretrained", "linear_early", epoch)
                    rows.append(
                        paired_row("change in SSL gain versus linear head", head, epoch, view, gain - simple_gain)
                    )
            diff = draws("physical", head, epoch) - draws("poisson_only", head, epoch)
            rows.append(paired_row("physical minus Poisson", head, epoch, "both", diff))
            for view in ("pretrained", *VIEWS):
                current = draws(view, head, epoch)
                if i:
                    rows.append(
                        paired_row(
                            "longer minus preceding fit", head, epoch, view, current - draws(view, head, epochs[i - 1])
                        )
                    )
                if head != "linear_early":
                    ref = "spatial_early" if head == "spatial_early_late" else "linear_early"
                    rows.append(paired_row(f"head minus {ref}", head, epoch, view, current - draws(view, ref, epoch)))
    return pd.DataFrame(rows)


def summarize(out, plan, roots):
    rows, losses, families, values = [], [], [], {}
    for encoder, record in plan["encoders"].items():
        for name in LAYERS:
            fit = out / encoder / name
            result = read(fit / "result.json")
            require(result["plan_sha256"] == fingerprint(plan), "incompatible completed fit")
            require([r["epoch"] for r in result["epochs"]] == plan["settings"]["epochs"], "incomplete fit budgets")
            metadata = {"encoder": encoder, "views": record["views"], "seed": record["seed"], "head": name}
            losses.append(pd.read_csv(fit / "loss_curves.csv").assign(**metadata))
            for r in result["epochs"]:
                e = r["epoch"]
                milestone = fit / f"e{e:03d}"
                m = r["metrics"]
                rows.append(
                    metadata
                    | {
                        "epoch": e,
                        "ssl_update": record["update"],
                        **m["head"],
                        "mean_map_ap": m["mean_map"]["ap"],
                        "wrong_frame_ap": m["wrong_frame"]["ap"],
                        "parameters": r["parameters"],
                        "initial_state": r["initial_state"],
                        "batch_order": r["batch_order"],
                    }
                )
                families.append(pd.read_csv(milestone / "families.csv").assign(epoch=e, **metadata))
                with np.load(milestone / "draws.npz") as data:
                    values[encoder, name, e] = data["ap_head"]
    scores = pd.DataFrame(rows)
    require(
        (scores.groupby("head").initial_state.nunique() == 1).all()
        and (scores.groupby("epoch").batch_order.nunique() == 1).all(),
        "unmatched starts or training order",
    )
    write_csv(out / "scores.csv", scores, roots)
    write_csv(out / "families.csv", pd.concat(families, ignore_index=True), roots)
    write_csv(out / "loss_curves.csv", pd.concat(losses, ignore_index=True), roots)
    epochs = plan["settings"]["epochs"]
    table = paired_comparisons(values, epochs)
    write_csv(out / "contrasts.csv", table, roots)
    p = plan["settings"]["primary"]
    primary = table[
        (table.contrast == "SSL minus original")
        & (table["head"] == p["head"])
        & (table.epoch == p["epoch"])
        & (table.views == p["views"])
    ].iloc[0]
    row = primary.to_dict()
    gain = plan["gain_ap"]
    if min(row["seed0"], row["seed1"]) > 0 and row["delta_ap"] >= gain and row["low_95"] > 0:
        finding = "The physical SSL gain meets the development criterion for independent confirmation."
    elif row["high_95"] < gain:
        finding = "The interval for the primary comparison lies below the practical gain."
    else:
        finding = "The primary development result leaves a practically useful gain unresolved."
    details = []
    primary_head, last, view = p["head"], p["epoch"], p["views"]
    for label, kind, name, treatment in (
        ("Extending the simple head on original DINO", "longer minus preceding fit", "linear_early", "pretrained"),
        ("Extending the simple head on physical SSL", "longer minus preceding fit", "linear_early", view),
        (
            "Adding final-layer features to the spatial head on original DINO",
            "head minus spatial_early",
            primary_head,
            "pretrained",
        ),
        (
            "Adding final-layer features to the spatial head on physical SSL",
            "head minus spatial_early",
            primary_head,
            view,
        ),
        (
            "Change in the physical SSL advantage with the richer head",
            "change in SSL gain versus linear head",
            primary_head,
            view,
        ),
    ):
        rec = table[
            (table.contrast == kind) & (table["head"] == name) & (table.views == treatment) & (table.epoch == last)
        ].iloc[0]
        direction = "increased" if rec.low_95 > 0 else "decreased" if rec.high_95 < 0 else "uncertain"
        details.append(
            {
                "comparison": label,
                "direction": direction,
                "delta_ap": rec.delta_ap,
                "low_95": rec.low_95,
                "high_95": rec.high_95,
            }
        )
    write_json(
        out / "summary.json",
        {
            "finding": finding,
            "primary": row,
            "diagnostics": details,
            "gain_ap": gain,
            "fits": len(losses),
            "evaluations": len(scores),
            "scope": "seven open development families",
        },
        roots,
    )


def train(config, run_id):
    cfg = load_v2_config(config)
    roots = v2_roots(cfg)
    out = folder_for(cfg, run_id)
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        settings = cfg["head_study"]
        source = roots.stage_dir(5) / settings["source_job"]
        pinned = cfg["compare"]["original_long_schedule"]
        require(
            source == Path(cfg["paths"]["project"]) / pinned["snapshot"]
            and sha256_file(source / "SHA256SUMS") == pinned["inventory_sha256"],
            "expected the pinned 21-family long job",
        )
        encoders = selected_encoders(source)
        require(torch.cuda.is_available(), "training needs the project GPU allocation")
        protocol = Path(cfg["data_plan"]["stage2_verified"]) / "readout_protocol.json"
        run, _ = stage05_probe.prepare(config, torch.device("cuda"), protocol, {}, lambda *a, **kw: None)
        archived = read(verified(source, "plan.json"))
        require(archived["probe_inputs"] == run.identities(), "head-study data differ from Stage 5")
        frames = pd.concat(
            [f[["frame_id", "family_id"]].assign(split=s) for s, f in run.frames.items()], ignore_index=True
        )
        pd.testing.assert_frame_equal(pd.read_csv(verified(source, "probe_frames.csv")), frames, check_dtype=False)
        with np.load(verified(source, "family_weights.npz")) as saved:
            require(
                np.array_equal(saved["families"], run.families) and np.array_equal(saved["weights"], run.weights),
                "family resamples differ from Stage 5",
            )
        protocol_hash = read(protocol)["readout_sha256"]
        require(all(r["protocol_sha256"] == protocol_hash for r in encoders.values()), "source readout differs")
        project_src = Path(__file__).resolve().parent.parent
        dependencies = [
            "probe.py",
            "probe_budget.py",
            "stage06.py",
            "detection.py",
            "v2/readouts.py",
            "v2/features.py",
            "v2/metrics.py",
            "v2/stage02.py",
            "v2/stage05_probe.py",
            "v2/controls.py",
        ]
        for rel in dependencies:
            require(
                sha256_file(project_src / rel) == archived["sources"][rel], f"archived head protocol differs: {rel}"
            )
        plan = {
            "source_inventory_sha256": pinned["inventory_sha256"],
            "settings": settings,
            "heads": LAYERS,
            "encoders": encoders,
            "readout_sha256": protocol_hash,
            "source": str(source),
            "inputs": run.identities(),
            "gain_ap": archived["gain_ap"],
            "implementation": sha256_file(__file__),
            "families": run.families,
            "draws": len(run.weights) - 1,
        }
        if (out / "plan.json").exists():
            require(read(out / "plan.json") == plan, "this run ID already has a different protocol")
        write_json(out / "plan.json", plan, roots)
        write_csv(out / "probe_frames.csv", frames, roots)
        print(f"Five frozen encoders, three heads, milestones {settings['epochs']}. Results in {out}", flush=True)
        for encoder, record in encoders.items():
            pending = [h for h in LAYERS if not (out / encoder / h / "result.json").is_file()]
            if not pending:
                continue
            run.log(f"Extracting blocks 2 and 11 for {encoder}, SSL update {record['update']}")
            model = stage05_probe.encoder_for(run, record["encoder"])
            require(tensor_sha256(model) == record["encoder_state"], f"wrong encoder state: {encoder}")
            tokens = {
                s: features.extract_layers(model, imgs, [2, 11], run.s6.extraction_batch, run.device, run.precision)[0]
                for s, imgs in run.images.items()
            }
            del model
            parent = out / encoder
            parent.mkdir(exist_ok=True)
            for h in pending:
                run.log(f"Fitting {h} on {encoder} for {settings['epochs'][-1]} epochs")
                with tempfile.TemporaryDirectory(prefix=".fit-", dir=parent) as tmp:
                    target = Path(tmp) / "fit"
                    target.mkdir()
                    result = fit_one(run, tokens, record, h, target, plan, roots)
                    write_json(target / "result.json", {"plan_sha256": fingerprint(plan), "epochs": result}, roots)
                    target.rename(parent / h)
            del tokens
        summarize(out, plan, roots)
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_V2_CONFIG)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    print(train(args.config, args.run_id), flush=True)
