"""Measure spot localization with the fixed head protocol and paired whole-material uncertainty."""

import numpy as np
import pandas as pd
import torch

from dinoexplora_pilot import stage06
from dinoexplora_pilot.detection import candidates, score_frame
from dinoexplora_pilot.probe import fit_fresh, head_scope, tensor_sha256
from dinoexplora_pilot.probe_targets import geometric_mask
from dinoexplora_pilot.v2 import stage05_probe
from dinoexplora_pilot.v2.common import fingerprint, write_csv, write_json, write_text
from dinoexplora_pilot.v2.metrics import LevelAP
from dinoexplora_pilot.v2.physical_transfer_data import PHYSICAL_WEIGHTS
from dinoexplora_pilot.v2.stage04 import write_npz
from dinoexplora_pilot.v2.stage05_plan import read, require


@torch.no_grad()
def score_condition(run, head, grids, rows, references, folder):
    folder.mkdir(parents=True, exist_ok=True)
    counts, scores, hits = [], [], []
    masks = {a: geometric_mask(float(a)) for a in rows.semiangle_effective_mrad.unique()}
    with head_scope(run.device.type):
        for begin in range(0, len(rows), run.s6.batch):
            end = begin + run.s6.batch
            maps = head(grids[begin:end])[1][:, 0].cpu().numpy()
            for row, heat in zip(rows.iloc[begin:end].itertuples(), maps, strict=True):
                found = candidates(heat, masks[row.semiangle_effective_mrad], run.ctx.decode)
                result = score_frame(row.logical_id, found, references[row.view_id], run.ctx.decode)
                counts.append(
                    {
                        "logical_id": row.logical_id,
                        "family_id": row.family_id,
                        "view_id": row.view_id,
                        "effective_mrad": row.semiangle_effective_mrad,
                        **result.counts(),
                    }
                )
                scores.append(found[:, 2].astype(np.float32))
                hits.append(result.ranked[0] >= 0)
    frames = pd.DataFrame(counts)
    family = frames.family_id.map({f: i for i, f in enumerate(run.families)}).to_numpy()
    ref_counts = np.bincount(family, weights=frames.n_references, minlength=len(run.families))
    scores, hits = np.concatenate(scores), np.concatenate(hits)
    levels = LevelAP(scores, hits, np.repeat(family, frames.n_candidates), ref_counts, tp_levels_only=True)
    draws = levels.ap(run.weights)
    single = levels.ap(np.eye(len(run.families)))
    tp, fp, fn = map(int, frames[["tp", "fp", "fn"]].sum())
    write_csv(folder / "frames.csv", frames, run.ctx.roots)
    write_csv(folder / "materials.csv", pd.DataFrame({"family_id": run.families, "ap": single}), run.ctx.roots)
    # Frame order and n_candidates in frames.csv delimit each frame's ranked events.
    write_npz(folder / "events.npz", {"score": scores, "tp": hits}, run.ctx.roots)
    write_npz(folder / "draws.npz", {"ap": draws}, run.ctx.roots)
    return {
        "ap": float(draws[0]),
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "frames": len(rows),
    }


def feature_change(run, grids, rows, folder, original):
    """Change at the head input on a predetermined angle/depth/material panel."""
    panel = rows.depth_A.isin([60, 260, 500]).to_numpy()
    ids = rows.logical_id[panel].tolist()
    sample = grids[torch.as_tensor(panel, device=grids.device)].detach().cpu()
    reference_file = folder.parent / "original" / "reference_block2.npz"
    if original:
        write_npz(reference_file, {"features": sample.numpy(), "ids": ids}, run.ctx.roots)
    with np.load(reference_file) as saved:
        require(saved["ids"].tolist() == ids, "feature-change panel differs")
        reference = torch.from_numpy(saved["features"])
    delta = (sample - reference).flatten(1).norm(dim=1) / reference.flatten(1).norm(dim=1).clamp_min(1e-12)
    write_csv(
        folder / "block2_change.csv", pd.DataFrame({"logical_id": ids, "relative_change": delta.numpy()}), run.ctx.roots
    )


def evaluate(run, start, spec, conditions, folder, plan_hash, settings, anchor):
    """Fit once per encoder. A complete condition or head can be reused after interruption."""
    folder.mkdir(parents=True, exist_ok=True)
    enc = stage05_probe.encoder_for(run, spec["encoder"])
    require(tensor_sha256(enc) == spec["state"], "unexpected evaluated backbone state")
    head_path = folder / "head.pt"
    receipt = folder / "fit.json"
    if receipt.exists():
        from dinoexplora_pilot.pilot import load_head

        fit = read(receipt)
        require(fit["plan"] == plan_hash and fit["state"] == spec["state"], "head identification differs")
        head = load_head(head_path, fit["head_state"], plan_hash).to(run.device)
    else:
        grids = stage05_probe.extract(run, enc, run.images["train"])
        fitter, history = fit_fresh(
            start,
            run.s6.optimizer,
            grids,
            *run.targets["train"],
            run.frames["train"].frame_id.tolist(),
            run.pos_weight,
            epochs=settings["head_epochs"],
            batch=run.s6.batch,
            order_seed=run.s6.order_seed,
        )
        del grids
        head = fitter.head.eval().requires_grad_(False)
        digest = stage06.save_head(head, head_path, plan_hash)
        require(
            fingerprint(history.batch_sha256.tolist()) == anchor["batch_order"]
            and len(history) == anchor["updates"]
            and tensor_sha256(start) == anchor["initial_state"],
            "head initialization, batch order or budget changed",
        )
        if spec["arm"] == "original":
            require(digest == anchor["head_state"], "pretrained DINO head failed to reproduce the 50-epoch reference")
        write_csv(folder / "fit_history.csv", history, run.ctx.roots)
        write_json(receipt, {"state": spec["state"], "plan": plan_hash, "head_state": digest}, run.ctx.roots)
    for name, (rows, images, refs) in conditions.items():
        result_file = folder / name / "result.json"
        if result_file.exists():
            require(read(result_file)["plan"] == plan_hash, "changed scoring plan")
            continue
        print(f"Scoring {folder.name} on {name}", flush=True)
        grids = stage05_probe.extract(run, enc, images)
        if name == "clean":
            feature_change(run, grids, rows, folder, spec["arm"] == "original")
        metrics = score_condition(run, head, grids, rows, refs, result_file.parent)
        del grids
        if name == "clean" and spec["arm"] == "original":
            require(abs(metrics["ap"] - anchor["metrics"]["head"]["ap"]) < 1e-9, "clean AP replay failed")
        write_json(result_file, {"plan": plan_hash, **metrics}, run.ctx.roots)


def summarize(specs, out, roots, settings):
    data, absolute, contrasts = {}, [], []
    for name, spec in specs.items():
        data[name] = {}
        tags = {k: spec[k] for k in ("arm", "recipe", "seed", "update")}
        for condition in ("clean", "nominal_counted", *PHYSICAL_WEIGHTS):
            folder = out / "evaluation" / name / condition
            with np.load(folder / "draws.npz") as f:
                data[name][condition] = f["ap"]
            metrics = read(folder / "result.json")
            absolute.append(
                dict(model=name, condition=condition, **tags, **{k: v for k, v in metrics.items() if k != "plan"})
            )
        primary = sum(w * data[name][k] for k, w in PHYSICAL_WEIGHTS.items())
        data[name]["physical_mean"] = primary
        absolute.append(dict(model=name, condition="physical_mean", ap=float(primary[0]), **tags))

    def compare(label, left, right, update):
        for condition in data["original"]:
            differences = [data[a][condition] - data[b][condition] for a, b in zip(left, right, strict=True)]
            average = np.mean(differences, axis=0)
            low, high = np.quantile(average[1:], [0.025, 0.975])
            contrasts.append(
                {
                    "comparison": label,
                    "update": update,
                    "condition": condition,
                    "seed0": differences[0][0],
                    "seed1": differences[1][0],
                    "delta_ap": average[0],
                    "low_95": low,
                    "high_95": high,
                }
            )

    total = settings["updates"]
    for update in settings["milestones"]:
        members = {a: [f"early_{a}_s{s}_u{update}" for s in settings["seeds"]] for a in ("physical", "poisson_only")}
        for arm, models in members.items():
            compare(f"{arm} minus original", models, ["original"] * len(models), update)
            if update == total:
                compare(
                    f"early loss effect, {arm}", models, [f"archived_{arm}_s{s}" for s in settings["seeds"]], update
                )
        compare("physical minus poisson_only", members["physical"], members["poisson_only"], update)
    results = pd.DataFrame(contrasts)
    primary = results[(results.condition == "physical_mean") & (results["update"] == total)].set_index("comparison")

    def positive(label):
        return bool((primary.loc[label, ["seed0", "seed1", "low_95"]].astype(float) > 0).all())

    useful = (
        positive("physical minus original")
        and primary.loc["physical minus original", "delta_ap"] >= settings["practical_ap"]
    )
    beyond_noise = positive("physical minus poisson_only")
    write_csv(out / "scores.csv", pd.DataFrame(absolute), roots)
    write_csv(out / "contrasts.csv", results, roots)
    decision = {
        "useful_vs_original": bool(useful),
        "physical_beats_poisson": beyond_noise,
        "advance_to_independent_validation": bool(useful and beyond_noise),
    }
    write_json(out / "decision.json", decision, roots)

    def describe(label):
        row = primary.loc[label]
        return f"{row.delta_ap:+.5f} AP (95% material interval {row.low_95:+.5f} to {row.high_95:+.5f})"

    if useful and beyond_noise:
        recommendation = "Advance this physical recipe to independent validation."
    elif useful:
        recommendation = (
            "Physical fine-tuning met the practical target over original DINO. Its added value over "
            "noise-only training remains uncertain. Keep original DINO as the baseline."
        )
    elif beyond_noise:
        recommendation = (
            "The physical recipe beat noise-only training. Its gain over original DINO fell short of "
            "the advancement criteria. Keep original DINO as the baseline."
        )
    else:
        recommendation = "Keep original DINO as the baseline. Neither advancement criterion was met."
    message = (
        f"# Bragg spot detection after {total} SSL updates\n\n{recommendation}\n\n"
        f"Against original DINO, physical training changed the physical-challenge score by "
        f"{describe('physical minus original')}. Against noise-only training, the difference was "
        f"{describe('physical minus poisson_only')}.\n\n"
        f"Adding the block-2 learning signal to the earlier recipe changed physical-arm AP by "
        f"{describe('early loss effect, physical')} and noise-only AP by {describe('early loss effect, poisson_only')}. "
        "All comparisons use the same 50-epoch head, seven development materials and two training seeds. "
        "The intervals resample materials and are conditional on those seeds. The per-condition differences, "
        "including nominal clean AP, are in contrasts.csv.\n"
    )
    names = {
        "physical_mean": "Physical challenge (primary)",
        "defocus_p_B": "Positive defocus",
        "defocus_m_C": "Negative defocus",
        "astig_D": "Twofold astigmatism",
        "alpha105_E": "5% wider angle",
        "nominal_counted": "Nominal optics, counted",
        "clean": "Nominal optics, clean",
    }
    lines = [
        "",
        "| Evaluation condition | Original DINO | Physical training | Noise-only training |",
        "|---|---:|---:|---:|",
    ]
    for condition, label in names.items():
        values = [data["original"][condition][0]]
        for arm in ("physical", "poisson_only"):
            values.append(np.mean([data[f"early_{arm}_s{s}_u{total}"][condition][0] for s in settings["seeds"]]))
        lines.append(f"| {label} | " + " | ".join(f"{v:.5f}" for v in values) + " |")
    lines.extend(
        [
            "",
            (
                "Values are average precision at two pixels. Higher is better. The physical challenge gives "
                "equal weight to defocus, astigmatism and convergence-angle change. The two defocus signs share "
                "the defocus weight. The trained-model columns average both seeds."
            ),
            "",
        ]
    )
    write_text(out / "REPORT.md", message + "\n".join(lines), roots)
    return decision
