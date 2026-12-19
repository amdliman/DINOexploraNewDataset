"""V3.10 Round A. Entry point and immutable input/label contracts for the frozen-encoder comparison."""

import hashlib
import os
import platform
import re
import resource
import shutil
import subprocess
import time
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from dinoexplora_pilot import stage06
from dinoexplora_pilot.backbone import build_backbone
from dinoexplora_pilot.config import PROJECT_ROOT, load_config
from dinoexplora_pilot.labels import LabelCache, cache_path
from dinoexplora_pilot.pilot import load_encoder
from dinoexplora_pilot.probe import probe_order, tensor_sha256
from dinoexplora_pilot.probe_targets import supervision
from dinoexplora_pilot.v2 import features
from dinoexplora_pilot.v2 import physical_transfer_data as optics
from dinoexplora_pilot.v3 import encoder_a_diagnostics as diag
from dinoexplora_pilot.v3 import encoder_a_scores as scores
from dinoexplora_pilot.v3 import readout as ro
from dinoexplora_pilot.v3 import stage02, stage03a, stage03b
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
from dinoexplora_pilot.views import StackCache

FREEZE = PROJECT_ROOT / "reports/v3/encoder_a/freeze_r1"
IR = scores.IR


def panels(systems: Mapping[str, str]) -> dict[str, list[str]]:
    """Nest 3/7/14 labeled families using the two prescribed UTF-8 hashes.

    .. code-block:: python

        panels(training_systems)["7_P0"]
    """

    def key(family: str, purpose: str) -> bytes:
        return hashlib.sha256(f"V310|{purpose}|{family}".encode()).digest()

    ordered = sorted(systems, key=lambda f: (systems[f], key(f, "split")))
    require(len(ordered) == 21, "expected 21 training families")
    groups = [ordered[i::3] for i in range(3)]
    result = {}
    for i, group in enumerate(groups):
        small = sorted(group, key=lambda f: key(f, "small"))
        first = {}
        for f in small:
            first.setdefault(systems[f], f)
        distinct = list(first.values())
        result.update(
            {
                f"3_P{i}": (distinct + [f for f in small if f not in distinct])[:3],
                f"7_P{i}": group,
                f"14_P{i}": group + groups[(i + 1) % 3],
            }
        )
    return result


def matrix() -> pd.DataFrame:
    """Enumerate each new score, prefix and archived reference exactly once.

    .. code-block:: python

        matrix().groupby(["budget", "update"]).size()
    """
    rows = []
    for model in scores.MODELS:
        for n, step in ((3, 500), (7, 500), (7, 180), (14, 500), (21, 500)):
            for panel in [-1] if n == 21 else range(3):
                label = "full_e020" if n == 21 else f"{n}_P{panel}/u{step}_head"
                for cond in scores.CONDITIONS if n in (7, 21) and step == 500 else scores.WEIGHTS:
                    rows.append(
                        {
                            "model": model,
                            "budget": n,
                            "panel": panel,
                            "update": step,
                            "condition": cond,
                            "folder": f"scores/{model}/{label}/{cond}",
                        }
                    )
    return pd.DataFrame(rows)


def orders(ids: Sequence[str]) -> Iterator[list[str]]:
    """Yield exactly 500 batches including each epoch's final short batch.

    .. code-block:: python

        list(orders(frame_ids))[179]
    """
    update = epoch = 0
    while update < 500:
        order = probe_order(ids, 29, epoch)
        for begin in range(0, len(order), 64):
            yield order[begin : begin + 64]
            update += 1
            if update == 500:
                return
        epoch += 1


def subset_constants(ids: Sequence[str], labels: Mapping[str, Any], targets: Mapping[str, Any]) -> dict[str, float]:
    """Subset-local float64 positive mass and A7 height scales, in sorted frame order.

    .. code-block:: python

        subset_constants(active_ids, labels, targets)["pos_weight"]
    """
    ids = sorted(ids)
    pixels = sum(int(targets[f][1].sum()) for f in ids)
    positive = sum(float(np.sum(targets[f][0], where=targets[f][1], dtype=np.float64)) for f in ids)
    height = np.concatenate([labels[f].peaks.I_G.to_numpy(float) for f in ids])
    require(positive > 0 and np.isfinite(height).all(), "invalid training targets")
    return {
        "pos_weight": (pixels - positive) / positive,
        "s_train": float(np.median(height)),
        "I_ref_floor": float(np.quantile(height, 0.01)),
        "positive_mass": positive,
        "eligible_pixels": pixels,
    }


def checked_snapshot(spec: Mapping[str, str], name: str) -> Path:
    """Resolve a file through its verified snapshot manifest.

    .. code-block:: python

        checked_snapshot(snapshot_spec, "inputs.json")
    """
    root = Path(spec["snapshot"])
    require(sha256_file(root / "SHA256SUMS") == spec["sha256sums_sha256"], f"changed snapshot {root}")
    return stage02.pinned(root, name, stage02.snapshot_sums(root))


def read_role(path: Path, role: str, allowed: Sequence[str], **kwargs: Any) -> pd.DataFrame:
    """Apply role and frozen family predicates at the Parquet scan.

    .. code-block:: python

        read_role(manifest, "train", frozen_training)
    """
    return pd.read_parquet(path, filters=[("split", "=", role), ("family_id", "in", list(allowed))], **kwargs)


def inputs(cfg: Mapping[str, Any], v1: Mapping[str, Any], lock: Mapping[str, Any]) -> dict[str, Any]:
    """Gate registry, ordered frame IDs and matched view identity before any input image or label fetch.

    .. code-block:: python

        data = inputs(cfg, v1, freeze)
    """
    stage = Path(v1["stage1"]["frozen"])
    require(
        sha256_file(stage / "split.csv") == v1["stage1"]["split_sha256"]
        and sha256_file(stage / "frames.csv") == v1["stage1"]["frames_sha256"],
        "changed frozen V1 registry",
    )
    systems = lock["training_systems"]
    dev_ids = lock["development_families"]
    require(
        set(systems).isdisjoint(dev_ids) and len(dev_ids) == 7 and panels(systems) == lock["subsets"],
        "invalid frozen family roles or panel realization",
    )
    probe = Path(v1["labels"]["probe"]["dir"]) / "frames.parquet"
    require(sha256_file(probe) == v1["detector"]["probe_frames_sha256"], "changed probe metadata")
    train = read_role(probe, "train", list(systems)).sort_values("frame_id").reset_index(drop=True)
    dev = read_role(probe, "validation", dev_ids).sort_values("frame_id").reset_index(drop=True)
    for role, f in (("train", train), ("validation", dev)):
        require(
            fingerprint(f[["frame_id", "family_id"]].values.tolist()) == lock["ordered_frames"][role]
            and f.groupby("family_id").size().eq(75).all(),
            f"{role}: frozen frame/family order changed",
        )
    # The sealed Stage 1A reference store contains development partitions only. Verify its frame index first.
    spec = cfg["stage02"]["base"]
    for cond in scores.CONDITIONS:
        p = checked_snapshot(spec, f"evidence/original/{cond}/frames.parquet")
        meta = pd.read_parquet(p, columns=["logical_id", "family_id"])
        require(meta.values.tolist() == dev[["frame_id", "family_id"]].values.tolist(), f"{cond}: unknown dev rows")
    base = stage02.load_base(cfg)
    require(
        set(base.families) == set(dev_ids) and base.dose == 3776776.235382502 and base.count_seed == 20261209,
        "unexpected development families, dose or noise seed",
    )
    src = Path(cfg["stage01"]["source"]["reports"])
    require(sha256_file(src / "physical_inputs.json") == lock["physical_inputs_sha256"], "changed paired-view identity")
    nominal = Path(v1["paths"]["pilot"]) / v1["generation"]["pilot"]["root_name"] / "manifest.parquet"
    require(sha256_file(nominal) == v1["views"]["clean_manifest_sha256"], "changed nominal manifest")
    views = {"train": train, "clean": dev}
    dev_nom = read_role(nominal, "validation", dev_ids).set_index("logical_id", drop=False).loc[dev.frame_id]
    views["nominal_counted"] = dev_nom
    train_nom = read_role(nominal, "train", list(systems))
    for name, file, split, fam, ids in (
        ("training_pairs", "same_field_training_pairs.parquet", "train", list(systems), train.frame_id),
        ("development_views", "development_challenge.parquet", "validation", dev_ids, dev.frame_id),
    ):
        frame = read_role(src / file, split, fam)
        keys = ["logical_id", "role", "field_sha256", "targets_sha256", "file_sha256"]
        require(
            fingerprint(frame.sort_values(["logical_id", "role"])[keys].values.tolist())
            == read_json(src / "physical_inputs.json")[name],
            f"{name}: changed physical pairs",
        )
        if split == "train":
            optics.verify_pairs(train_nom, frame)
        for sign, rows in frame.groupby("role"):
            aligned = rows.set_index("logical_id", drop=False, verify_integrity=True).loc[ids]
            require(
                aligned.family_id.tolist() == (train if split == "train" else dev).family_id.tolist(),
                "misaligned physical families",
            )
            views[("train_" if split == "train" else "") + sign] = aligned
    require(
        np.array_equal(views["defocus_p_B"].field_sha256, views["defocus_m_C"].field_sha256),
        "development defocus signs use different fields",
    )
    s6 = stage06.settings(v1)
    labels, targets = {}, {}
    with LabelCache.open(cache_path(v1["labels"]["a7_cache_dir"]), read_only=True) as store:
        for row in train.to_dict("records"):
            record = store.get(stage06.label_key(row))
            require(
                record is not None
                and record.digest() == row["label_sha256"]
                and record.plane_sha256 == row["plane_sha256"],
                "changed nominal A7 label",
            )
            labels[row["frame_id"]] = record
            targets[row["frame_id"]] = supervision(record, s6.target)
    return {"train": train, "dev": dev, "base": base, "views": views, "labels": labels, "targets": targets, "s6": s6}


def training_batch(ids: Sequence[str], data: Mapping[str, Any], scale: float, device: torch.device) -> ro.Batch:
    """Construct the archived H1 center and offset targets from the active frames exclusively.

    .. code-block:: python

        batch = training_batch(ids, data, scale, device)
    """
    ys, masks, positive, offsets = [], [], [], []
    for f in ids:
        y, mask = data["targets"][f]
        peaks = data["labels"][f].peaks
        t = ro.dense_target(peaks[["row", "col"]].to_numpy(float), peaks.I_G.to_numpy(float), mask, scale, 3.0)
        require(np.array_equal(t.supervised, (y > 0) & mask), "H1 supervision differs from V1")
        ys.append(y[None])
        masks.append(mask[None])
        positive.append(t.supervised[None])
        offsets.append(t.offset)
    return ro.Batch(*(torch.from_numpy(np.stack(a)).to(device) for a in (ys, masks, positive, offsets)))


def fit_subset(
    folder: Path, ids: Sequence[str], data: Mapping[str, Any], tokens: torch.Tensor, budget: int, roots: V3Roots
) -> list[Path]:
    """Train a fresh H1 and checkpoint the seven-family 180-update prefix in the same trajectory.

    .. code-block:: python

        fit_subset(folder, ids, data, tokens, 7, roots)
    """
    folder.mkdir(parents=True, exist_ok=True)
    device = tokens.device
    constants = subset_constants(ids, data["labels"], data["targets"])
    batch = training_batch(ids, data, constants["s_train"], device)
    fit = ro.MultiFit(ro.start("H1", 17), "H1", data["s6"].optimizer, device)
    selected = data["train"].set_index("frame_id", drop=False)
    source_index = pd.Series(np.arange(len(selected)), index=selected.index)
    x = tokens[source_index.loc[list(ids)].to_numpy()]
    pos = {f: i for i, f in enumerate(ids)}
    exposures = Counter()
    steps, paths, states = [], [], {}
    for i, frames in enumerate(orders(ids), 1):
        index = torch.tensor([pos[f] for f in frames], device=device)
        record = fit.step((x[index],), batch.take(index), constants["pos_weight"])
        exposures.update(frames)
        steps.append(
            {"update": i, "batch_size": len(frames), "order_sha256": fingerprint(frames), "loss": record["loss"]}
        )
        if i == 500 or (budget == 7 and i == 180):
            p = folder / f"u{i}_head.pt"
            torch.save(fit.head.state_dict(), p)
            paths.append(p)
            states[str(i)] = {
                "state": tensor_sha256(fit.head),
                "visits": sum(exposures.values()),
                "effective_epochs": sum(exposures.values()) / len(ids),
                "exposure_counts": dict(exposures),
            }
    write_csv(folder / "history.csv", pd.DataFrame(steps), roots)
    write_json(
        folder / "fit.json",
        dict(
            ids_sha256=fingerprint(list(ids)),
            frames=len(ids),
            **constants,
            states=states,
            order_sha256=fingerprint([s["order_sha256"] for s in steps]),
        ),
        roots,
    )
    return [*paths, folder / "fit.json", folder / "history.csv"]


def decode(head: torch.nn.Module, tokens: torch.Tensor, angles: np.ndarray, pool: Any) -> pd.DataFrame:
    """Decode in the archived prediction batch layout with the same mask, priorities and offsets.

    .. code-block:: python

        decode(head, features, angles, pool)
    """
    decoded = []
    for begin, c, o, _ in ro.predict(head, lambda a, b: (tokens[a:b],), len(angles), 64, tokens.device):
        require(np.isfinite(c).all() and np.isfinite(o).all(), "nonfinite head prediction")
        batch = [(x, float(angles[begin + j]), o[j], None, 1.0) for j, x in enumerate(c)]
        decoded.extend(pool.map(stage03a._decode_worker, batch, 8))
    return stage03a.decoded_table(decoded)


def check_tokens(fresh: np.ndarray, cached: np.ndarray) -> None:
    """Compare cached and freshly extracted FP32 token grids with exact frame order.

    .. code-block:: python

        check_tokens(tokens, cached)
    """
    require(
        fresh.dtype == cached.dtype == np.float32
        and fresh.shape == cached.shape
        and all(np.array_equal(a, b) for a, b in zip(fresh, cached, strict=True)),
        "block-2 cache parity failed",
    )


def per_frame_xy(table: pd.DataFrame, n: int) -> list[np.ndarray]:
    """Split a ranked decoded table without changing ties or subpixel coordinates.

    .. code-block:: python

        per_frame_xy(decoded, 525)
    """
    rc = table[["row", "col"]].to_numpy(float)
    return [rc[s] for s in stage02.split_frames(table.frame_index.to_numpy(), n)]


def encoder_pass(
    model: str,
    cfg: Mapping[str, Any],
    lock: Mapping[str, Any],
    data: Mapping[str, Any],
    images: Mapping[str, torch.Tensor],
    out: Path,
    identity: str,
    pool: Any,
    roots: V3Roots,
) -> None:
    """Fit, decode and score one encoder with shared inputs, resumable fit/score/diagnostic receipts.

    .. code-block:: python

        encoder_pass(model, cfg, freeze, data, images, out, identity, pool, roots)
    """
    base, train, dev = data["base"], data["train"], data["dev"]
    spec = data["encoders"][model]
    device = torch.device("cuda")
    v1, s6 = data["v1"], data["s6"]
    if model == "original":
        enc, weights = build_backbone(v1["backbone"], device)
        require(weights["sha256"] == spec["encoder"]["file_sha256"], "pretrained file changed")
        enc.eval().requires_grad_(False)
    else:
        e = spec["encoder"]
        enc = load_encoder(v1, Path(e["path"]), device, e["file_sha256"])
    require(
        not enc.training and not any(p.requires_grad for p in enc.parameters()) and tensor_sha256(enc) == spec["state"],
        "unexpected encoder state",
    )
    archive = cfg["stage03b"]["stage03a"] if model == "original" else cfg["stage03c"]["stage03b"]
    prefix = "" if model == "original" else f"encoders/{model}/"

    def get(relative: str) -> Path:
        return checked_snapshot(archive, prefix + relative)

    fit_path = get("heads/H1/fit.json")
    fullfit = read_json(fit_path)
    full_path = get("heads/H1/epoch_020.pt")
    expected_state = fullfit["epoch_states"]["20"]
    require(
        lock["model_pins"][model]
        == {
            "encoder_state": spec["state"],
            "encoder_file_sha256": spec["encoder"]["file_sha256"],
            "H1_e020_file_sha256": sha256_file(full_path),
            "H1_e020_state": expected_state,
            "fit_record_sha256": sha256_file(fit_path),
        },
        "model pin differs from Round A registration",
    )
    require(
        fullfit["encoder_before"]["state_sha256"] == fullfit["encoder_after"]["state_sha256"] == spec["state"]
        and fullfit["updates_at"]["20"] == 500,
        "archived H1 provenance differs",
    )
    full = ro.start("H1", 17)
    require(tensor_sha256(full) == fullfit["initial_state"], "fresh H1 start differs")
    full.load_state_dict(torch.load(full_path, map_location="cpu", weights_only=True))
    require(tensor_sha256(full) == expected_state, "full H1 digest differs")
    full.to(device).eval().requires_grad_(False)
    artifacts = out / "encoders" / model
    artifacts.mkdir(parents=True, exist_ok=True)
    cache_path = artifacts / "feature_identity.json"
    cache_records = read_json(cache_path) if cache_path.exists() else {}

    def extract(name: str, x: torch.Tensor, ids: Sequence[str]) -> torch.Tensor:
        grids, timing = features.extract_layers(enc, x, [2], s6.extraction_batch, device, s6.feature_precision)
        tokens = grids[2]
        digest = hashlib.sha256(memoryview(tokens.cpu().numpy()).cast("B")).hexdigest()
        record = {
            "view": name,
            "ids_sha256": fingerprint(list(ids)),
            "token_sha256": digest,
            "state": spec["state"],
            "shape": list(tokens.shape),
        }
        if name in cache_records:
            require(all(cache_records[name].get(k) == v for k, v in record.items()), f"{model}/{name}: cache drift")
        else:
            cache_records[name] = {**record, **timing}
            write_json(cache_path, cache_records, roots)
        return tokens

    train_ids, ids = train.frame_id.tolist(), dev.frame_id.tolist()
    require(fingerprint(train_ids) == data["train_order_sha256"], "training IDs differ from the 3B experiment")
    X = extract("train", images["train"], train_ids)
    if model == "original":
        fc = cfg["stage03a"]["feature_cache"]
        root = Path(fc["path"])
        meta = read_json(root / "meta.json")
        entry = next(e for e in meta["files"] if e["split"] == "train" and e["block"] == 2)
        require(
            meta["cache_key"] == fingerprint(meta["record"]) == fc["key"]
            and meta["record"]["encoder"]["state_sha256"] == spec["state"]
            and meta["record"]["extraction"] == data["extraction"]
            and meta["record"]["frames"]["train"]["order_sha256"] == fingerprint(train_ids)
            and sha256_file(root / entry["file"]) == entry["sha256"],
            "archived cache identity differs",
        )
        check_tokens(X.cpu().numpy(), np.load(root / entry["file"], mmap_mode="r"))
    clean_tokens = extract("clean", images["clean"], ids)
    sample = min(64, len(ids))
    ref = pd.read_parquet(get("candidates/H1/e020/clean.parquet"), filters=[("frame_index", "<", sample)])
    check = decode(full, clean_tokens[:sample], base.frames["clean"].semiangle_effective_mrad.to_numpy()[:sample], pool)
    require(stage03a.same_decoded(check, ref, stage03a.DECODED_COLUMNS[:-1]), "real-batch H1 parity failed")
    fit_paths = {}
    for label, families in lock["subsets"].items():
        n = int(label.split("_")[0])
        active = train.loc[train.family_id.isin(families), "frame_id"].tolist()
        require(len(active) == n * 75, "incomplete active panel")
        folder = artifacts / label
        key = f"fit_{model}_{label}"
        if not stage02.step_done(out, key, identity):
            paths = fit_subset(folder, active, data, X, n, roots)
            stage02.seal_step(out, key, identity, paths, roots)
        fit_paths[label] = folder
    # Prediction caches live only for one encoder. The temporary decoded files are consumed by the scoring workers.
    common = {"multiplicity": base.multiplicity}
    pending, held = [], {}
    jobs = matrix().query("model == @model")
    scratch = roots.guard(roots.runs / "encoder_a" / out.name / model)
    scratch.mkdir(parents=True, exist_ok=True)
    for cond in scores.CONDITIONS:
        tokens = clean_tokens if cond == "clean" else extract(cond, images[cond], ids)
        angles = base.frames[cond].semiangle_effective_mrad.to_numpy()
        if cond in ("clean", "nominal_counted"):
            held[cond] = tokens
        for row in jobs[jobs.condition == cond].itertuples():
            key = f"score_{model}_{row.budget}_{row.panel}_{row.update}_{cond}"
            task = dict(
                common,
                frames=base.snapshot / f"evidence/original/{cond}/frames.parquet",
                refs=base.snapshot / f"evidence/references/{cond}.parquet",
                folder=out / row.folder,
                detailed=row.budget in (7, 21) and row.update == 500,
            )
            if stage02.step_done(out, key, identity):
                continue
            if row.budget == 21:
                task["candidates"] = get(f"candidates/H1/e020/{cond}.parquet")
                archived_dec = pd.read_parquet(task["candidates"])
                require(
                    stage03a.same_decoded(
                        decode(full, tokens, angles, pool), archived_dec, stage03a.DECODED_COLUMNS[:-1]
                    ),
                    f"{model}/{cond}: archived H1 candidates differ",
                )
                partition = f"partitions/H1/e020/{cond}"
                task.update(
                    archived=get(f"{partition}/draws.npz"),
                    archived_events=get(f"{partition}/events.parquet"),
                    archived_matches=get(f"{partition}/matches.parquet"),
                )
            else:
                folder = fit_paths[f"{row.budget}_P{row.panel}"]
                head = ro.start("H1", 17)
                head.load_state_dict(
                    torch.load(folder / f"u{row.update}_head.pt", map_location="cpu", weights_only=True)
                )
                require(
                    tensor_sha256(head) == read_json(folder / "fit.json")["states"][str(row.update)]["state"],
                    "saved subset head differs",
                )
                cand = decode(head.to(device), tokens, angles, pool)
                task["candidates"] = scratch / f"{key}.parquet"
                write_parquet(task["candidates"], cand, roots)
            pending.append((key, task))
    for (key, task), paths in zip(pending, pool.imap(scores.score_partition, [t for _, t in pending]), strict=True):
        stage02.seal_step(out, key, identity, paths, roots)
        if Path(task["candidates"]).parent == scratch:
            Path(task["candidates"]).unlink()
    # Reuse signed and unshifted baselines only at full supervision.
    spatial_key = f"spatial_{model}"
    if not stage02.step_done(out, spatial_key, identity):
        archived = pd.read_parquet(get("candidates/H1/e020/clean.parquet"))
        original = per_frame_xy(archived, len(dev))
        f = base.frames["clean"]
        ref_xy = per_frame_xy(base.references["clean"], len(dev))
        rows = []
        for k, axis in diag.SHIFTS:
            moved = original
            if k:
                grids = extract(f"shift_{k}_{axis}", diag.shifted(images["clean"], k, axis), ids)
                moved = per_frame_xy(decode(full, grids, f.semiangle_effective_mrad.to_numpy(), pool), len(dev))
            rows.append(diag.spatial_counts(f, ref_xy, base.donor_index, original, moved, k, axis))
        path = artifacts / "spatial.parquet"
        write_parquet(path, pd.concat(rows, ignore_index=True).assign(model=model), roots)
        stage02.seal_step(out, spatial_key, identity, [path], roots)
    key = f"ridge_{model}"
    if not stage02.step_done(out, key, identity):
        train_angle, dev_angle = (f.nominal_alpha_mrad.to_numpy() for f in (train, dev))
        means = {}
        flatten = lambda t: t.flatten(2).transpose(1, 2).cpu().numpy()
        train_grid = flatten(X)
        dev_grids = {name: flatten(t) for name, t in held.items()}
        for name, alpha, frame_ids in (
            ("train", train_angle, train_ids),
            ("clean", dev_angle, ids),
            *((f"train_{s}", train_angle, train_ids) for s in optics.DEFOCUS),
            *((s + "_clean", dev_angle, ids) for s in optics.DEFOCUS),
        ):
            if name in ("train", "clean"):
                arr = train_grid if name == "train" else dev_grids["clean"]
            else:
                arr = flatten(extract(name, images[name], frame_ids))
            valid = diag.token_validity(alpha)
            means[name] = (arr * valid[:, :, None]).sum(axis=1) / valid.sum(axis=1)[:, None]
        refs = base.references["clean"]
        y_dev = np.stack(
            [
                diag.token_targets(refs[["row", "col"]].to_numpy()[s], refs.I_ref.to_numpy()[s])
                for s in stage02.split_frames(refs.frame_index.to_numpy(), len(dev))
            ]
        )
        structure_rows, acquisition_rows = [], []
        for p in range(3):
            ix = np.flatnonzero(train.family_id.isin(lock["subsets"][f"7_P{p}"]))
            peaks = [data["labels"][train_ids[i]].peaks for i in ix]
            y = np.stack([diag.token_targets(t[["row", "col"]].to_numpy(), t.I_G.to_numpy()) for t in peaks])
            structure_rows.append(
                diag.structure(
                    train_grid[ix], y, train_angle[ix], dev_grids, y_dev, dev_angle, base.donor_index
                ).assign(panel=p, model=model)
            )
            for target, a, b, yt, yd in (
                ("angle", [means["train"][ix]], [means["clean"]], train_angle[ix], dev_angle),
                (
                    "defocus",
                    [means["train_" + s][ix] for s in optics.DEFOCUS],
                    [means[s + "_clean"] for s in optics.DEFOCUS],
                    np.repeat([1, -1], len(ix)),
                    np.repeat([1, -1], len(dev)),
                ),
            ):
                acquisition_rows.append(dict(target=target, panel=p, model=model, **diag.acquisition(a, b, yt, yd)))
        paths = [artifacts / "structure.csv", artifacts / "acquisition.json"]
        write_csv(paths[0], pd.concat(structure_rows), roots)
        write_json(paths[1], acquisition_rows, roots)
        stage02.seal_step(out, key, identity, paths, roots)
    require(
        not enc.training
        and not any(p.requires_grad or p.grad is not None for p in enc.parameters())
        and tensor_sha256(enc) == spec["state"],
        "encoder state changed",
    )
    path = artifacts / "cache.json"
    write_json(
        path,
        {
            "encoder": model,
            "state": spec["state"],
            "frozen": True,
            "block": 2,
            "extraction": data["extraction"],
            "normalization": features.NORMALIZATION,
            "records": cache_records,
        },
        roots,
    )
    stage02.seal_step(out, f"encoder_{model}", identity, [path, cache_path], roots)


def report(out: Path, decision: Mapping[str, Any], tables: Mapping[str, pd.DataFrame], roots: V3Roots) -> None:
    """Write one decision page with the learning curve and the structural probe diagnostics.

    .. code-block:: python

        report(out, decision, tables, roots)
    """
    from matplotlib.figure import Figure

    absolute = tables["absolute_scores"].copy()
    absolute["arm"] = absolute.model.map(lambda model: stage03b.arm_seed(model)[0])
    physical = absolute[absolute.condition.isin(scores.WEIGHTS)].copy()
    physical["value"] = physical[IR] * physical.condition.map(scores.WEIGHTS)
    curve = physical.groupby(["arm", "budget", "panel", "model", "update"], as_index=False).value.sum()
    fig = Figure(figsize=(6.5, 4.3), layout="constrained")
    ax = fig.subplots()
    for arm, g in curve[curve["update"] == 500].groupby("arm"):
        values = g.groupby("budget").value.mean()
        ax.plot(values.index, values, marker="o", label=arm)
        prefix = curve[(curve.arm == arm) & (curve["update"] == 180)].value.mean()
        ax.scatter(7, prefix, marker="x", color=ax.lines[-1].get_color())
    ax.set(xlabel="Labeled training families", ylabel="Physical-challenge IR-AP", xticks=[3, 7, 14, 21])
    ax.legend()
    fig.savefig(out / "learning_curve.png", dpi=150)
    probes = tables["structure"]
    fig = Figure(figsize=(8, 4), layout="constrained")
    axes = fig.subplots(1, 2)
    for ax, metric in zip(axes, ("presence_ap", "single_occupancy_ap"), strict=True):
        g = probes[probes.view == "nominal_counted"].copy()
        g["arm"] = g.model.map(lambda model: stage03b.arm_seed(model)[0])
        g.groupby(["arm", "probe"])[metric].mean().unstack().plot.bar(ax=ax, rot=22)
        ax.set(ylabel=metric.replace("_", " "), xlabel="Frozen encoder", ylim=(0, 1))
    fig.savefig(out / "representation.png", dpi=150)
    comp = decision["comparisons"]

    def fmt(r: Mapping[str, Any]) -> str:
        return f"{r['estimate']:+.5f} [{r['low_95']:+.5f}, {r['high_95']:+.5f}]"

    spatial = decision["spatial"]
    lines = [
        "# Round A · Frozen DINO encoders",
        "",
        (
            f"**Seven-family physical − original IR-AP {fmt(comp['physical-original']['metrics'][IR])}.** "
            f"{decision['readings']['physical']}. Poisson-only − original "
            f"{fmt(comp['poisson_only-original']['metrics'][IR])} ({decision['readings']['poisson_only']})."
        ),
        "",
        (
            f"**Spatial gap M(16) − M(6)** · original {fmt(spatial['original']['gap'])}, "
            f"physical {fmt(spatial['physical']['gap'])}. **Decision · {decision['branch']}**."
        ),
        "",
        (
            f"Physical − Poisson-only IR-AP {fmt(comp['physical-poisson_only']['metrics'][IR])}. "
            f"Evidence for extra value from physical views under the registered rule: {decision['physical_specific']}."
        ),
        "",
        "| Supervised comparison | IR-AP difference [95% family interval] | 0.5 and B50 guards |",
        "|---|---:|---|",
    ]
    primary = comp["physical-original"]["metrics"][IR]
    lines += [f"| {label} | {fmt(value['metrics'][IR])} | {value['guards_pass']} |" for label, value in comp.items()]
    lines += [
        "",
        (
            f"Primary panel effects (P0, P1, P2) {', '.join(f'{v:+.4f}' for v in primary['panels'])}. "
            f"SSL seed effects (0, 1) {', '.join(f'{v:+.4f}' for v in primary['seeds'])}. "
            f"Defined draws {primary['defined_draws']}/2000. "
            f"Single-family effects in the pinned order {', '.join(f'{v:+.4f}' for v in primary['families'])}. "
            "Family IDs and effects are paired in family_effects.csv."
        ),
        "",
        (
            f"Seven versus 21 within 0.010 with guards: physical "
            f"{comp['seven_physical-full_original']['comparable']}, original "
            f"{comp['seven_original-full_original']['comparable']}. Full-label historical reading: "
            f"{decision['historical']['reading']} (+0.030 weighted-recall requirement)."
        ),
        "",
        "![IR-AP by active family count](learning_curve.png)",
        "Crosses show the seven-family 180-update prefix. Circles use 500 updates, including archived e020 at 21.",
        "",
        "![Development structure probes](representation.png)",
        "",
        (
            "The seven development families are exploratory. Intervals condition on the registered panels and "
            "SSL seeds. A7 heights are potential-derived proxies and the linear diagnostics measure readability."
        ),
        "",
        "### Measurement changes",
        "",
        "| Condition | Original | Physical | Poisson only | Physical − original change in drop from clean |",
        "|---|---:|---:|---:|---:|",
    ]
    point = (
        absolute[(absolute.budget == 7) & (absolute["update"] == 500)]
        .groupby(["condition", "arm"])[IR]
        .mean()
        .unstack()
    )
    for cond, r in point.iterrows():
        change = (point.loc["clean", "physical"] - r.physical) - (point.loc["clean", "original"] - r.original)
        lines.append(f"| {cond} | {r.original:.4f} | {r.physical:.4f} | {r.poisson_only:.4f} | {change:+.4f} |")
    paired = tables["paired_drops"]
    delta = paired[(paired.contrast == "physical-original") & (paired.condition == "nominal_counted")].iloc[0]
    lines += [
        "",
        (
            f"Physical adaptation changed the clean-to-counted drop by {fmt(delta)}. "
            f"The clean IR-AP change was {point.loc['clean', 'physical'] - point.loc['clean', 'original']:+.4f} "
            f"and the counted change was {point.loc['nominal_counted', 'physical'] - point.loc['nominal_counted', 'original']:+.4f}."
        ),
    ]
    nuisance = tables["nuisance"]
    retrieval = (
        nuisance[
            (nuisance.angle.astype(str) == "4")
            & (nuisance.stratum == "all")
            & (nuisance.statistic == "xfam")
            & (nuisance.pair == "poisson")
        ]
        .set_index("encoder")
        .estimate
    )
    ridge = probes[(probes.view == "nominal_counted") & (probes.probe == "ridge")].groupby("model").presence_ap.mean()
    lines += [
        "",
        (
            f"At 4 mrad, seven-way same-coordinate retrieval across independent Poisson draws was "
            f"{retrieval['original']:.3f} for original and {retrieval.loc[stage03b.members('physical')].mean():.3f} "
            f"for physical SSL. Counted-frame presence AP averaged {ridge['original']:.3f} and "
            f"{ridge.loc[stage03b.members('physical')].mean():.3f}, respectively. A coordinate-only identity ties "
            "all seven candidates (strict retrieval 0, random tie resolution 1/7)."
        ),
        "",
        (
            f"At 4 mrad original M(0) was {fmt(spatial['original']['4']['M0'])} and physical M(0) was "
            f"{fmt(spatial['physical']['4']['M0'])}. Their 4 mrad spatial gaps were "
            f"{fmt(spatial['original']['4']['gap'])} and {fmt(spatial['physical']['4']['gap'])}, respectively."
        ),
    ]
    lines += [
        "",
        (
            "Read each drop alongside the clean score. The paired changes, token retrieval and structural "
            "controls are in robustness.csv, nuisance.csv and structure.csv. The same-field and changed-field "
            "pairs are labeled separately. See spatial.csv for directional denominators and decision.json for "
            "angle-specific M(0), M(6), M(16) and their intervals, including 4 mrad."
        ),
        "",
        (
            "Independent reconstruction and the executed notebook accompany the sealed run. "
            "Any further round requires a separate PI decision."
        ),
    ]
    write_text(out / "decision_page.md", "\n".join(lines) + "\n", roots)


def run(config: str, run_id: str, workers: int) -> int:
    """Execute the frozen matrix only in the intended A100 allocation.

    .. code-block:: python

        run("configs/pilot_v3.yaml", "job_123", 8)
    """
    require(
        re.fullmatch(r"job_[0-9]+", run_id) and os.environ.get("SLURM_JOB_ID") and torch.cuda.is_available(),
        "Round A requires the PI's Slurm A100 allocation",
    )
    started = time.monotonic()
    cfg = load_v3_config(config)
    roots = v3_roots(cfg)
    out = roots.guard(roots.reports / "encoder_a" / run_id)
    out.mkdir(parents=True, exist_ok=True)
    require(not (out / "SHA256SUMS").exists(), "sealed job")
    lock = read_json(FREEZE / "protocol.json")
    code = read_json(FREEZE / "implementation.json")
    require(
        all(sha256_file(PROJECT_ROOT / path) == digest for path, digest in code["files"].items()),
        "implementation differs from registered Round A",
    )
    require(
        sha256_file(config) == code["files"]["configs/pilot_v3.yaml"]
        and torch.cuda.get_device_name() == cfg["stage01"]["gpu_name"],
        "unexpected config or GPU",
    )
    plan = {
        "run_id": run_id,
        "protocol": lock,
        "implementation": code,
        "family_lists_sha256": fingerprint(lock["subsets"]),
        "matrix_sha256": fingerprint(matrix().to_dict("records")),
    }
    require(
        plan["family_lists_sha256"] == lock["subsets_sha256"] and plan["matrix_sha256"] == lock["matrix_sha256"],
        "different frozen family lists or evaluation matrix",
    )
    identity = fingerprint(plan)
    if (out / "plan.json").exists():
        require(fingerprint(read_json(out / "plan.json")) == identity, "resume plan mismatch")
    write_json(out / "plan.json", plan, roots)
    write_csv(out / "run_matrix.csv", matrix(), roots)
    shutil.copyfile(config, out / "config_pilot_v3.yaml")
    attempt = out / f"provenance_{os.environ['SLURM_JOB_ID']}.json"
    write_json(
        attempt,
        {
            "git": git_state(),
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(),
            "host": platform.node(),
            "packages": {p: version(p) for p in ("numpy", "scipy", "pandas", "pyarrow", "torch", "torchvision")},
            "slurm_job": os.environ["SLURM_JOB_ID"],
            "command": f"python -m dinoexplora_pilot.v3 encoder-a "
            f"--config {config} --run-id {run_id} --workers {workers}",
            "workers": workers,
        },
        roots,
    )
    if not (out / "provenance.json").exists():
        shutil.copyfile(attempt, out / "provenance.json")
    torch.set_num_threads(2)
    pins = stage03b.verify_pins(cfg)
    v1 = load_config(PROJECT_ROOT / "configs/pilot.yaml")
    data = inputs(cfg, v1, lock)
    base, s6 = data["base"], data["s6"]
    device = torch.device("cuda")
    extraction = features.extraction_identity(device, s6.feature_precision, s6.extraction_batch)
    protocol_path = Path(lock["readout_protocol"])
    require(
        sha256_file(protocol_path) == read_json(pins["source"] / "plan.json")["readout"], "readout protocol changed"
    )
    historical = read_json(protocol_path)["protocol"]
    require(
        extraction == historical["features"]["extraction"]
        and stage06.head_spec(device) == historical["fit"]["head_precision"]
        and (s6.probe_seed, s6.order_seed, s6.batch) == (17, 29, 64)
        and dict(s6.optimizer) == pins["inputs3a"]["optimizer"],
        "archived head or encoder protocol differs",
    )
    data.update(
        v1=v1,
        extraction=extraction,
        encoders=read_json(pins["source"] / "encoders.json"),
        train_order_sha256=pins["inputs3a"]["order_sha256"],
    )
    upstream = subprocess.check_output(
        ["git", "-C", v1["backbone"]["dinov3_path"], "rev-parse", "HEAD"], text=True
    ).strip()
    require(upstream == v1["backbone"]["dinov3_commit"], "different DINO implementation")
    require(
        base.families == sorted(lock["development_families"])
        and all(
            np.array_equal(f.family_id, np.asarray(base.families)[f.family_index.to_numpy(int)])
            for f in base.frames.values()
        ),
        "development family-index map changed",
    )
    write_csv(out / "training_ids.csv", data["train"][["frame_id", "family_id"]], roots)
    np.savez(out / "family_draws.npz", families=base.families, multiplicity=base.multiplicity)
    write_json(
        out / "sources.json",
        {
            "base": base.files,
            "family_order": base.families,
            "dose": base.dose,
            "count_seed": base.count_seed,
            "frozen_inputs": lock["ordered_frames"],
            "encoder_states": {model: data["encoders"][model]["state"] for model in scores.MODELS},
            "extraction": extraction,
        },
        roots,
    )
    # Share realized inputs and extract each distinct input once per encoder.
    stacks = StackCache(1_000_000_000)
    images = {}
    for view, rows in data["views"].items():
        if view in ("clean", "train"):
            images[view] = features.model_inputs(rows, stacks)
        elif view.startswith("train_"):
            images[view] = optics.evaluation_images(rows, "clean", base.dose, base.count_seed, stacks)
        else:
            images[view] = optics.evaluation_images(rows, view, base.dose, base.count_seed, stacks)
            if view in optics.DEFOCUS:
                images[view + "_clean"] = optics.evaluation_images(rows, "clean", base.dose, base.count_seed, stacks)
    with stage03a.worker_pool(workers) as pool:
        for model in scores.MODELS:
            rows = matrix().query("model == @model")
            keys = [
                f"encoder_{model}",
                f"ridge_{model}",
                f"spatial_{model}",
                *(f"fit_{model}_{label}" for label in lock["subsets"]),
                *(f"score_{model}_{r.budget}_{r.panel}_{r.update}_{r.condition}" for r in rows.itertuples()),
            ]
            if all(stage02.step_done(out, key, identity) for key in keys):
                print(f"{model}: verified and reused all fit, score and diagnostic receipts", flush=True)
                continue
            print(f"{model}: frozen feature extraction, subset fits, scoring and diagnostics", flush=True)
            encoder_pass(model, cfg, lock, data, images, out, identity, pool, roots)
    folders = [out / "encoders" / model for model in scores.MODELS]
    counts = pd.concat([pd.read_parquet(f / "spatial.parquet") for f in folders])
    spatial, spatial_rows = scores.spatial_summary(counts, base.multiplicity)
    prior = read_json(checked_snapshot(cfg["stage03c"]["stage03b"], "decision_inputs.json"))
    decision, tables = scores.comparisons(out, matrix(), base.multiplicity, prior, spatial)
    tables.update(
        spatial=spatial_rows,
        structure=pd.concat([pd.read_csv(f / "structure.csv") for f in folders]),
        acquisition=pd.DataFrame([row for f in folders for row in read_json(f / "acquisition.json")]),
    )
    diag_spec = cfg["stage03a"]["stage02b"]
    archived_pairs = pd.read_csv(checked_snapshot(diag_spec, "feature_diagnostics.csv"))
    pairs = ["poisson", "optics_same_field", "identity", *["field_optics_" + c for c in scores.WEIGHTS]]
    tables["nuisance"] = archived_pairs[(archived_pairs.block == 2) & archived_pairs.pair.isin(pairs)].copy()
    tables["nuisance"]["field_comparison"] = np.where(
        tables["nuisance"].pair.str.startswith("field_optics_"), "changed_field", "same_field"
    )
    stats = pd.read_csv(checked_snapshot(diag_spec, "feature_stats.csv"))
    tables["feature_stats"] = stats[stats.block == 2]
    margin_rows = []
    for model in scores.MODELS:
        f = pd.read_parquet(
            checked_snapshot(diag_spec, f"encoders/{model}/feature_frames.parquet"),
            filters=[("block", "=", 2), ("stratum", "=", "all"), ("pair", "in", pairs)],
        )
        require(set(f.pair) == set(pairs), "missing archived diagnostic pair")
        for pair, group in f.groupby("pair", observed=True):
            g = group.sort_values("frame_index")
            require(g.frame_index.tolist() == list(range(len(base.frames["clean"]))), "missing 2B diagnostic frames")
            metadata = base.frames["clean"]
            for angle in ("all", 1, 2, 4):
                sel = np.ones(len(g), bool) if angle == "all" else metadata.nominal_alpha_mrad.to_numpy() == angle
                fam = metadata.family_index.to_numpy()[sel]
                delta = (g.s_match - g.s_donor).to_numpy()[sel]
                vals = (
                    base.multiplicity
                    @ np.bincount(fam, weights=delta, minlength=7)
                    / (base.multiplicity @ np.bincount(fam, minlength=7))
                )
                margin_rows.append(dict(encoder=model, pair=pair, angle=angle, **scores.summary(vals)))
    tables["donor_margins"] = pd.DataFrame(margin_rows)
    tables["family_effects"]["family_id"] = np.asarray(base.families)[tables["family_effects"].family_index.to_numpy()]
    for name, table in tables.items():
        write_csv(out / (name + ".csv"), table, roots)
    write_json(out / "decision_inputs.json", decision, roots)
    report(out, decision, tables, roots)
    write_csv(
        out / "checks.csv",
        pd.DataFrame(
            [
                {"check": name, "status": "PASS", "evidence": evidence}
                for name, evidence in (
                    ("roles, dose, draw matrix and identical head settings", "sources.json"),
                    ("45 fresh fits and paired u180 prefixes", "encoders/*/*/fit.json"),
                    ("H1 parity for all five encoders and six development conditions", "receipts/score_*_21_*.json"),
                    ("300 archived and reduced-budget score cells", "run_matrix.csv"),
                    ("full-supervision historical known answer", "decision.json"),
                    ("frozen encoder digest and token identity", "encoders/*/cache.json"),
                    ("top-100 common support on four signed directions and three angles", "spatial.csv"),
                    ("structural and metadata probes, nuisance and Gram diagnostics", "structure.csv"),
                )
            ]
        ),
        roots,
    )
    write_json(
        out / "resources.json",
        {
            "seconds": time.monotonic() - started,
            "peak_gpu_GB": torch.cuda.max_memory_allocated() / 1e9,
            "peak_parent_RSS_GB": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1e9,
            "output_GB": sum(p.stat().st_size for p in out.rglob("*") if p.is_file()) / 1e9,
        },
        roots,
    )
    write_json(
        out / "stage.json",
        {
            "round": "A",
            "production": "PASS",
            "independent_verification": "see independent_check",
            "fits": 45,
            "new_condition_scores": 270,
            "archived_condition_scores": 30,
        },
        roots,
    )
    return 0
