"""Independent Stage 5 evidence audit. Run with python -I; uses only NumPy, pandas and the saved artifacts."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd


def check(value, message):
    if not value:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def fingerprint(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def load(path):
    return json.loads(path.read_text())


def selected_milestone(scores, run, candidates):
    return max(candidates, key=lambda u: (scores[run, u]["ap"][0], scores[run, u]["f1"][0], -u))


def raw_scores(folder, families, frame_family, weights):
    """Accumulate counts independently at tied score levels, weighted by multiplicities of entire families."""
    read = lambda name: pd.read_parquet(folder / f"{name}.parquet")
    frames = read("frames")
    check(frames.frame_id.tolist() == list(frame_family.index), "wrong development frame order")
    ids = frame_family.map({f: i for i, f in enumerate(families)}).to_dict()
    refs, matches, events = read("references"), read("matches"), read("ap_events")
    primary = read("candidates").query("primary")
    events = events.sort_values("score", ascending=False, kind="stable")
    family = events.frame_id.astype(str).map(ids).to_numpy(int)
    n = len(families)

    def counts(table):
        return np.bincount(table.frame_id.astype(str).map(ids).to_numpy(int), minlength=n)

    ref, tp, pred = counts(refs), counts(matches), counts(primary)
    primary_f1 = (2 * (weights @ tp)) / (weights @ (ref + pred))
    taken = events["rank"] < 100
    precision100 = (weights @ counts(events[taken & events.tp])) / (weights @ counts(events[taken]))
    values = events.score.to_numpy()
    level = np.cumsum(np.r_[True, values[1:] != values[:-1]]) - 1
    hits = events.tp.to_numpy(bool)
    count = np.zeros((int(level[-1]) + 1, n), dtype=np.int32)
    correct = np.zeros_like(count)
    np.add.at(count, (level, family), 1)
    np.add.at(correct, (level[hits], family[hits]), 1)
    used = correct.any(axis=1)
    seen = count.cumsum(axis=0)[used].T.astype(float)
    cumulative = correct.cumsum(axis=0)[used].T.astype(float)
    increments = correct[used].T.astype(float)
    # Cover repeated family draws once; identical multiplicities give the same pooled ranked AP.
    unique, inverse = np.unique(weights, axis=0, return_inverse=True)
    ap = np.empty(len(unique))
    for i in range(0, len(unique), 16):
        w = unique[i : i + 16]
        num, den = w @ cumulative, w @ seen
        pr = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
        ap[i : i + len(w)] = ((w @ increments) * pr).sum(axis=1) / (w @ ref)
    return {"ap": ap[inverse], "f1": primary_f1, "p_at_k": precision100}, (
        int(tp.sum()),
        int((pred - tp).sum()),
        int((ref - tp).sum()),
    )


def reference_scores(plan, probe, families, weights, effective, logs, inits, reference="short_schedule"):
    """Resolve the registered comparison job and rebuild its family draws from detector events."""
    ref_families, horizon = (
        (21, plan["horizon"])
        if reference == "cohort_reference"
        else (plan["families"] if plan["horizon"] == 2000 else 21, 500)
    )
    cohort = ref_families != plan["families"]
    pins = {
        (21, 500): ("62821461", "4caa9b385f7044bc6c6ce752536b5003b5e7ee10458c71bfb52185f07973ec42"),
        (63, 500): ("62879096", "b461dba77df887e4105f282d969218945610c3f0288dff3c374c9c8e294d47ac"),
        (21, 2000): ("62840463", "fc45af461bb839240b2d00aa3d3c3fefb949ee2631eb7495589f3e6174c31bb2"),
    }
    ref = plan[reference]
    folder = Path(ref["snapshot"])
    inv = folder / "SHA256SUMS"
    check(
        (ref["job"], ref["inventory_sha256"]) == pins[ref_families, horizon] and digest(inv) == ref["inventory_sha256"],
        "reference inventory pin",
    )
    sums = {n.removeprefix("./"): h for h, n in (line.split(maxsplit=1) for line in inv.read_text().splitlines())}

    def sealed(name):
        path = folder / name
        check(digest(path) == sums[name], f"short evidence digest: {name}")
        return path

    first = load(sealed("plan.json"))
    snap = load(sealed("snapshot.json"))
    check(
        snap["job"] == ref["job"]
        and snap["verification"] == "PASS"
        and snap["worker_exit"] == 0
        and snap["plan_sha256"] == fingerprint(first) == ref["plan_sha256"],
        "short job identity",
    )
    check(
        first["horizon"] == horizon
        and first["families"] == ref_families
        and first["experiment"] == "core"
        and all(
            first[k] == plan[k]
            for k in (
                "readout_sha256",
                "probe_inputs",
                "bootstrap",
                "v1_manifest_sha256",
                "bulk_manifest_sha256",
                "backbone",
                "model",
                "patch",
                "split_sha256",
            )
        ),
        "schedule comparability",
    )
    check((first["training_manifest_sha256"] != plan["training_manifest_sha256"]) == cohort, "SSL manifest pairing")
    pd.testing.assert_frame_equal(pd.read_csv(sealed("probe_frames.csv")), probe)
    with np.load(sealed("family_weights.npz")) as stored:
        check(
            stored["families"].tolist() == families and np.array_equal(stored["weights"], weights), "short draw order"
        )
    current_by_arm = {(i["objective"], i["views"], i["seed"]): run for run, i in effective.items()}
    short_by_arm, scores = {}, {}
    val = probe.query("split == 'validation'").set_index("frame_id").family_id
    for run in first["cell"]:
        base = f"training/{run}/"
        ident = load(sealed(base + "identity.json"))["identity"]
        arm = (ident["objective"], ident["views"], ident["seed"])
        if arm not in current_by_arm:
            continue
        current = current_by_arm[arm]
        check(
            arm not in short_by_arm and ident["horizon"] == horizon and ident["run"] == run, "ambiguous reference arm"
        )
        check(
            all(ident[k] == effective[current][k] for k in ("initial_weights", "precision", "patch_weight"))
            and load(sealed(base + "initial.json")) == inits[current],
            "paired initialization",
        )
        if cohort:
            check(
                ident["schedules_sha256"] == effective[current]["schedules_sha256"]
                and ident["milestones"] == effective[current]["milestones"]
                and first["selection_candidates"] == plan["selection_candidates"],
                "cross-cohort schedule or scoring opportunities",
            )
            population_fields = {"logical_examples", "logical_ids_sha256", "updates_per_epoch", "last_batch_size"}
            for key, value in ident["sampler"].items():
                if key not in population_fields:
                    check(effective[current]["sampler"][key] == value, f"cross-cohort sampler setting {key}")
        else:
            check(ident["sampler"] == effective[current]["sampler"], "short and long sampler")
            if load(sealed(base + "source.json"))["source"] == "v1":
                names = ["v1_verified.csv"]
            else:
                names = load(sealed(base + "latest.json"))["segments"]
            short_log = pd.concat([pd.read_csv(sealed(base + "logs/" + n)) for n in names], ignore_index=True)
            cols = ["step", "examples", "ids_sha256", "doses_sha256", "signs_sha256", "views_sha256", "realized_sha256"]
            if ident["patch_weight"]:
                cols.append("mask_sha256")
            check(
                short_log[cols].equals(logs[current].iloc[:500][cols])
                and not np.array_equal(short_log.lr, logs[current].lr.iloc[:500]),
                "paired streams and distinct schedules",
            )
        for u in ident["milestones"] if cohort else [500]:
            prefix = f"milestones/{run}/u{u:06d}/"
            result = load(sealed(prefix + "result.json"))
            check(
                (result["run"], result["update"], result["job"], result["protocol_sha256"], result["plan_sha256"])
                == (run, u, ref["job"], plan["readout_sha256"], ref["plan_sha256"]),
                "short fit identity",
            )
            exports = prefix + "exports/head/"
            for name in ("frames", "references", "matches", "ap_events", "candidates"):
                sealed(exports + name + ".parquet")
            scores[(run, u)], _ = raw_scores(folder / exports, families, val, weights)
        short_by_arm[arm] = run
    check(short_by_arm.keys() == current_by_arm.keys(), "missing paired short arm")
    return short_by_arm, scores


short_schedule_scores = reference_scores


def verify(root):
    inv = root / "SHA256SUMS"
    if inv.exists():
        for line in inv.read_text().splitlines():
            sha, name = line.split(maxsplit=1)
            check(digest(root / name) == sha, f"checksum {name}")
    stage, plan = load(root / "stage.json"), load(root / "plan.json")
    if (root / "snapshot.json").is_file():
        snap = load(root / "snapshot.json")
        check(snap["job"] == stage["job"] and snap["plan_sha256"] == stage["plan_sha256"], "sealed job identity")
        if snap.get("launcher"):
            launcher = snap["launcher"]
            check(
                launcher["file"] == "launcher.sbatch" and digest(root / launcher["file"]) == launcher["sha256"],
                "executed launcher digest",
            )
    replay_book = root / "DINOv3_V2_Live_SSL_Assessment.replay.ipynb"
    if replay_book.exists():
        cells = [c for c in load(replay_book)["cells"] if c["cell_type"] == "code"]
        outputs = [o for c in cells for o in c["outputs"]]
        check(
            cells
            and all(c.get("execution_count") is not None for c in cells)
            and not any(o["output_type"] == "error" for o in outputs)
            and any("image/png" in o.get("data", {}) for o in outputs),
            "executed notebook replay",
        )
    check(stage["plan_sha256"] == fingerprint(plan), "comparison identity")
    if (root / "source").is_dir():
        for name, sha in plan["sources"].items():
            check(digest(root / "source" / name) == sha, f"training or scoring source changed: {name}")
    matrix = pd.read_csv(root / "run_matrix.csv", keep_default_na=False)
    check(len(matrix) == 34 and matrix.run.is_unique, "verified matrix extent")
    check(set(matrix.loc[matrix.status != "pending", "run"]).issubset(plan["cell"]), "unassigned matrix row ran")
    ch = pd.read_csv(root / "checks.csv").set_index("id").status.to_dict()
    check(ch == stage["checks"] and ch["V2-05B"] == "PENDING", "acceptance status")
    check(stage["state"] == "complete", f"preserved {stage['state']} execution; complete audit pending")
    smoke = bool(plan.get("smoke"))
    horizon = plan["horizon"]
    long_core = not smoke and (plan["experiment"], horizon) == ("core", 2000)
    expanded = not smoke and (plan["experiment"], plan["families"]) == ("core", 63)
    if not smoke:
        registered = matrix.set_index("run").loc[plan["cell"]]
        check(
            registered.status.eq("complete").all() and registered.updates.eq(plan["horizon"]).all(),
            "registered runs and horizons",
        )
        check(
            plan["selection_candidates"] == ([1000, 2000] if plan["horizon"] == 2000 else [250, 500]),
            "registered selection candidates",
        )
        if expanded:
            check(
                plan["main_fixed_update"] == horizon
                and "short_schedule" in plan
                and (not long_core or "cohort_reference" in plan),
                "fixed-budget cohort reference",
            )
            rows = matrix.query("experiment == 'core' and families == 63 and updates == @horizon")
            if plan["objective"] != "both":
                rows = rows[rows.objective == plan["objective"]]
            check(set(rows.run) == set(plan["cell"]), "expanded arm and seed coverage")
            visits = pd.read_csv(root / "family_visits.csv")
            ssl = pd.read_csv(root / "resource_use.csv").query("phase == 'SSL'").set_index("run", verify_integrity=True)
            check(set(ssl.index) == set(registered.index), "expanded resource coverage")
            check(ssl.workers.eq(12).all() and ssl.cache_bytes_per_worker.eq(2500000000).all(), "expanded loader")
    check(ch["V2-05A"] == ("PENDING" if smoke else "PASS"), "execution acceptance")
    protocol = load(root / "readout_protocol.json")
    check(
        fingerprint(protocol["protocol"]) == protocol["readout_sha256"] == plan["readout_sha256"], "detector identity"
    )
    probe = pd.read_csv(root / "probe_frames.csv")
    tr = probe.query("split == 'train'")
    val = probe.query("split == 'validation'").set_index("frame_id").family_id
    check(set(tr.family_id).isdisjoint(val) and set(probe.split) == {"train", "validation"}, "family partition")
    if not smoke:
        for s in ("train", "validation"):
            check(
                fingerprint(probe.loc[probe.split == s, "frame_id"].tolist())
                == protocol["protocol"]["inputs"]["frames"][s],
                f"frozen {s} IDs",
            )
        check(len(tr) == 1575 and len(val) == 525, "frozen probe budget")
    with np.load(root / "family_weights.npz") as saved:
        families, w = saved["families"].tolist(), saved["weights"]
    b = plan["bootstrap"]
    seed = hashlib.sha256(f"dinoexplora-v2:{b['purpose']}:{b['seed']}".encode()).digest()
    picks = np.random.default_rng(int.from_bytes(seed[:16], "little")).integers(
        0, len(families), (b["draws"], len(families))
    )
    expected_w = np.vstack(
        [np.ones(len(families), dtype=int), np.array([(picks == f).sum(axis=1) for f in range(len(families))]).T]
    )
    check(len(w) >= 2001 and families == sorted(val.unique()) and np.array_equal(w, expected_w), "common family draws")
    curves = pd.read_csv(root / "learning_curves.csv")
    by_key = curves.set_index(["run", "update", "control"])
    check(by_key.index.is_unique, "duplicate learning curve key")
    store, logs, inits = {}, {}, {}
    effective = {}
    for run in plan["cell"]:
        path = root / "training" / run
        doc = load(path / "identity.json")
        ident = doc["identity"]
        check(
            doc["sha256"] == fingerprint(ident)
            and fingerprint(doc["schedules"]) == ident["schedules_sha256"]
            and ident["comparison_sha256"] == stage["plan_sha256"],
            "SSL identity or schedule mismatch",
        )
        effective[run] = ident
        source = load(path / "source.json")
        if not smoke:
            row = registered.loc[run]
            check(
                (ident["run"], ident["objective"], ident["views"], ident["seed"], ident["horizon"])
                == (run, row.objective, row.views, row.seed, row.updates),
                "registered training arm",
            )
        if long_core:
            check(
                source["source"] == "stage5"
                and not source["snapshots"]
                and ident["run"] == run
                and ident["horizon"] == 2000
                and ident["milestones"] == [250, 500, 1000, 2000],
                "long trajectory provenance and milestone cadence",
            )
        if expanded:
            sampler = ident["sampler"]
            family = visits[visits.run == run]
            check(
                source["source"] == "stage5"
                and not source["snapshots"]
                and (sampler["logical_examples"], sampler["updates_per_epoch"], sampler["last_batch_size"])
                == (4725, 148, 21)
                and len(family) == 63
                and sorted(family.family_id) == plan["ssl_families"]
                and set(tr.family_id) <= set(family.family_id)
                and set(val).isdisjoint(family.family_id)
                and family.unique_exposures.eq(75).all()
                and family.visits.sum() == horizon * 32 - (horizon // 148) * 11,
                "expanded SSL sources, exposure counts and labeled family partition",
            )
        if source["source"] == "v1":
            check(
                ident["patch_weight"] == 0 and ident["horizon"] == 500 and set(source["snapshots"]) == {"250", "500"},
                "V1 provenance",
            )
            for snap in source["snapshots"].values():
                check(digest(Path(snap["path"])) == snap["file_sha256"], "V1 milestone digest")
            log = pd.read_csv(path / "logs/v1_verified.csv")
        else:
            latest = load(path / "latest.json")
            check(
                digest(path / "checkpoints" / latest["checkpoint"]) == latest["checkpoint_sha256"],
                "atomic recovery file digest",
            )
            check(
                latest["training_sha256"] == doc["sha256"] and latest["update_index"] == ident["horizon"],
                "committed final update",
            )
            segments = []
            for name, sha in latest["segments"].items():
                check(digest(path / "logs" / name) == sha, "training segment digest")
                segments.append(pd.read_csv(path / "logs" / name))
            log = pd.concat(segments)
            proof = pd.read_csv(path / "restart.csv", keep_default_na=False)
            check(
                len(proof) == 2
                and all(
                    proof[k].equals(proof[k.replace("uninterrupted_", "resumed_")])
                    for k in proof
                    if k.startswith("uninterrupted_")
                ),
                "restore witness",
            )
        n = ident["sampler"]["updates_per_epoch"]
        sizes = np.where(
            (np.arange(len(log)) + 1) % n == 0, ident["sampler"]["last_batch_size"], ident["sampler"]["batch_size"]
        )
        check(np.array_equal(sizes, log.examples) and log.step.tolist() == list(range(ident["horizon"])), "SSL clock")
        for k, v in doc["schedules"].items():
            np.testing.assert_allclose(log[k], v, atol=1e-14, rtol=1e-13)
        logs[run], inits[run] = log.reset_index(drop=True), load(path / "initial.json")
    for a in effective:
        for c in effective:
            if effective[a]["seed"] != effective[c]["seed"]:
                continue
            cols = ["ids_sha256", "signs_sha256", "doses_sha256", "examples"]
            if effective[a]["views"] == effective[c]["views"]:
                cols += ["views_sha256", "realized_sha256"]
            if effective[a]["patch_weight"] and effective[c]["patch_weight"]:
                cols.append("mask_sha256")
                check(inits[a]["patch_head"] == inits[c]["patch_head"], "paired patch initialization")
            check(
                logs[a][cols].equals(logs[c][cols])
                and all(inits[a][k] == inits[c][k] for k in ("backbone", "dino_head")),
                "paired training streams or weights",
            )
    expected = {("pretrained", 0)} | {(run, u) for run, rec in effective.items() for u in rec["milestones"]}
    heads = curves[curves.control == "head"]
    check(set(zip(heads.run, heads["update"])) == expected, "unequal scoring opportunities")
    fit = protocol["protocol"]["fit"]
    ids = np.asarray(sorted(tr.frame_id))
    batch = fit["effective_batch"]
    common_order = []
    for epoch in range(1 if smoke else fit["epochs"]):
        label = f"pilot-views-v1:order:{fit['order']['order_seed']}:0:probe-fit:{epoch}"
        seed = int.from_bytes(hashlib.sha256(label.encode()).digest()[:16], "little")
        order = ids[np.random.default_rng(seed).permutation(len(ids))]
        common_order.extend(fingerprint(order[i : i + batch].tolist()) for i in range(0, len(ids), batch))
    for key in sorted(expected):
        run, u = key
        folder = root / "milestones" / run / f"u{u:06d}"
        result = load(folder / "result.json")
        check((result["run"], result["update"]) == key, "milestone run or update mismatch")
        for name, sha in result["files"].items():
            check(digest(folder / name) == sha, f"milestone file changed: {run}/{u}/{name}")
        hist = pd.read_csv(folder / "fit_history.csv")
        order = hist.batch_sha256.tolist()
        check(
            order == common_order
            and hist["update"].tolist() == list(range(1 if smoke else 500))
            and np.isfinite(hist.loss).all(),
            "fresh detector update/order balance",
        )
        check(
            hist.state_sha256.iloc[-1] == result["head_sha256"]
            and result["canonical_sha256"] == protocol["protocol"]["readout"]["canonical_sha256"],
            "head state or canonical start",
        )
        check(result["protocol_sha256"] == protocol["readout_sha256"], "readout changed")
        enc = result["encoder"]
        path = Path(enc["path"])
        if run == "pretrained":
            check(
                enc.get("pretrained") and all(i["initial_weights"] == enc["file_sha256"] for i in effective.values()),
                "pretrained initialization for all trajectories",
            )
        if run != "pretrained" and (root / "training" / run / "snapshots" / path.name).is_file():
            path = root / "training" / run / "snapshots" / path.name
        check(digest(path) == enc["file_sha256"], "encoder snapshot digest")
        for control in ("head", "wrong_frame", "mean_map"):
            d, counts = raw_scores(folder / "exports" / control, families, val, w if control == "head" else w[:1])
            row = by_key.loc[(*key, control)]
            np.testing.assert_array_equal(counts, row[["tp", "fp", "fn"]].to_numpy(int))
            for m, array in d.items():
                np.testing.assert_allclose(row[m], array[0], atol=1e-10, rtol=0)
            if control == "head":
                store[key] = d
                with np.load(folder / "draws.npz") as recorded:
                    for m, array in d.items():
                        np.testing.assert_allclose(recorded[f"{m}_head"], array, atol=1e-10, rtol=0)
        print(
            f"PASS {run} {u}: fresh fit, artifacts, full-development scores, controls and whole-family draws",
            flush=True,
        )
    ranking = pd.read_csv(root / "validation_choices.csv")
    winners = ranking[ranking.selected]
    check(len(winners) == len(effective), "selection coverage")
    check(set(zip(ranking.run, ranking["update"])) == expected - {("pretrained", 0)}, "every candidate retained")
    for r in ranking.itertuples():
        raw = store[(r.run, r.update)]
        np.testing.assert_allclose([r.ap, r.f1], [raw["ap"][0], raw["f1"][0]], rtol=0, atol=1e-10)
        check(r.candidate == (r.update in plan["selection_candidates"]), "selection candidate flag")
    for run, group in ranking.groupby("run"):
        best = selected_milestone(store, run, plan["selection_candidates"])
        check(group.loc[group.selected, "update"].tolist() == [best], "selection rule")
    replay = pd.read_csv(root / "replay.csv")
    check(replay[["tp", "fp", "fn", "exact_map"]].all().all(), "fixed-frame replay mismatch")
    base_frames = set(replay.loc[replay.run == "pretrained", "frame_id"])
    check(base_frames and set(replay.run) == {*effective, "pretrained"}, "replay coverage")
    for row in winners.itertuples():
        check(
            set(replay.loc[(replay.run == row.run) & (replay["update"] == row.update), "frame_id"]) == base_frames,
            "selected fixed frames",
        )
    short_by_arm = {}
    cohort_by_arm = {}
    if long_core or expanded:
        short_by_arm, short_scores = reference_scores(plan, probe, families, w, effective, logs, inits)
        store.update(short_scores)
    if long_core and expanded:
        cohort_by_arm, cohort_scores = reference_scores(
            plan, probe, families, w, effective, logs, inits, "cohort_reference"
        )
        store.update(cohort_scores)
    elif expanded:
        cohort_by_arm = short_by_arm
    paired = pd.read_csv(root / "paired_contrasts.csv", float_precision="round_trip")
    verify_contrasts(paired, effective, winners, store, short_by_arm, plan["gain_ap"], len(w) - 1, cohort_by_arm)
    print(
        f"PASS {len(expected)} fits, {len(winners)} winners, {len(paired)} paired estimates; "
        f"{len(w) - 1} common whole-family draws; full V2-05B PENDING",
        flush=True,
    )


def verify_contrasts(paired, effective, winners, store, short_by_arm, gain, draws, cohort_by_arm=None):
    """Derive the entire contrast table from registered arms before looking at any reported terms."""
    pp, np_, pg, ng = (
        ("global_patch", "physical"),
        ("global_patch", "poisson_only"),
        ("global", "physical"),
        ("global", "poisson_only"),
    )
    specs = {
        "physical patch minus pretrained": [(1, pp), (-1, None)],
        "physical patch minus Poisson patch": [(1, pp), (-1, np_)],
        "patch minus global under physical": [(1, pp), (-1, pg)],
        "patch minus global under Poisson": [(1, np_), (-1, ng)],
        "difference of patch effects (physical minus Poisson)": [(1, pp), (-1, pg), (-1, np_), (1, ng)],
        "physical global minus pretrained": [(1, pg), (-1, None)],
        "Poisson global minus pretrained": [(1, ng), (-1, None)],
        "physical global minus Poisson global": [(1, pg), (-1, ng)],
    }
    arms = {(r["objective"], r["views"], r["seed"]): run for run, r in effective.items()}
    selected = winners.set_index("run")["update"].to_dict()
    expected = {}
    milestones = next(iter(effective.values()))["milestones"]
    if cohort_by_arm is None and milestones == [250, 500]:
        cohort_by_arm = short_by_arm
    for name, spec in specs.items():
        if any((*arm, seed) not in arms for _, arm in spec if arm for seed in (0, 1)):
            continue
        for u in [*milestones, None]:
            terms = []
            for seed in (0, 1):
                line = []
                for coef, arm in spec:
                    run = arms[(*arm, seed)] if arm else "pretrained"
                    update = (selected[run] if u is None else u) if arm else 0
                    line.append([coef, [run, update]])
                terms.append(line)
            expected[("validation_selected" if u is None else f"fixed_{u}", name)] = terms
    if cohort_by_arm:
        for obj, view in (pp, np_, pg, ng):
            pair = [(obj, view, seed) for seed in (0, 1)]
            if not all(k in arms for k in pair):
                continue
            for u in [*milestones, None]:
                terms = []
                for k in pair:
                    old = cohort_by_arm[k]
                    # Re-select the sealed cohort directly from the reconstructed AP and F1 event counts.
                    old_best = selected_milestone(store, old, milestones[-2:])
                    terms.append([[1, [arms[k], u or selected[arms[k]]]], [-1, [old, u or old_best]]])
                label = "validation_selected" if u is None else f"fixed_{u}"
                expected[label, f"63 minus 21 families: {obj} {view}"] = terms
    if 2000 in milestones:
        for obj, view in (pp, np_, pg, ng):
            pair = [(obj, view, seed) for seed in (0, 1)]
            if all(k in arms for k in pair):
                expected["same_long_trajectory", f"2000 minus 500: {obj} {view}"] = [
                    [[1, [arms[k], 2000]], [-1, [arms[k], 500]]] for k in pair
                ]
                if short_by_arm:
                    expected["long_minus_short_at_500", f"long minus short at 500: {obj} {view}"] = [
                        [[1, [arms[k], 500]], [-1, [short_by_arm[k], 500]]] for k in pair
                    ]
                    if cohort_by_arm:
                        expected["long_endpoint_minus_short_endpoint", f"2000 long minus 500 short: {obj} {view}"] = [
                            [[1, [arms[k], 2000]], [-1, [short_by_arm[k], 500]]] for k in pair
                        ]
    keys = paired.set_index(["comparison", "contrast", "metric"]).index
    check(
        keys.is_unique and set(keys) == {(*k, m) for k in expected for m in ("ap", "f1", "p_at_k")},
        "missing, duplicate or unexpected registered contrasts",
    )
    for r in paired.itertuples():
        terms = expected[r.comparison, r.contrast]
        check(json.loads(r.terms) == terms and r.draws == draws, "contrast direction, seed pairing or draw count")
        per_seed = np.stack([sum(c * store[tuple(k)][r.metric] for c, k in s) for s in terms])
        if cohort_by_arm or hasattr(r, "seed_0_low_95"):
            np.testing.assert_allclose(
                [[r.seed_0_low_95, r.seed_1_low_95], [r.seed_0_high_95, r.seed_1_high_95]],
                np.percentile(per_seed[:, 1:], [2.5, 97.5], axis=1),
                atol=1e-10,
                rtol=0,
            )
        mean = per_seed.mean(axis=0)
        np.testing.assert_allclose(
            [r.point, r.seed_0, r.seed_1, r.low_95, r.high_95],
            [mean[0], *per_seed[:, 0], *np.percentile(mean[1:], [2.5, 97.5])],
            rtol=0,
            atol=1e-10,
        )
        for threshold, found in [(0, r.relative_to_zero), (gain, r.relative_to_gain)]:
            if threshold == 0 or r.metric == "ap":
                check(
                    found == ("above" if r.low_95 > threshold else "below" if r.high_95 < threshold else "includes"),
                    "interval interpretation",
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("snapshot", type=Path)
    verify(parser.parse_args().snapshot)
