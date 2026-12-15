"""V2 Stage 0, items 1-3: reconstruct V1 from identified files (read-only, CPU, no torch).

Every reported V1 number is recomputed from the saved artifact that produced it, or marked ``RECORDED`` when only the
recorded value exists (the probe-budget heads at 20/50/100 epochs exported counts but no AP events). Each claim becomes
one row of ``v1_evidence.csv`` (:class:`Ledger`). V1 test evidence is the published metrics, counts and contrasts only:
no test Parquet table or stack is opened.

.. code-block:: python

    ledger = Ledger()
    plan, protocol, lock = fingerprints(cfg, ledger)
    evals = {k: load_evaluation(d, *k, "validation") for k, d in validation_directories(cfg).items()}
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import yaml

from dinoexplora_pilot.audit import sha256_file
from dinoexplora_pilot.v2.common import fingerprint, v1_stream_rng
from dinoexplora_pilot.v2.metrics import (
    micro_f1,
    offset_ids,
    precision_at_k,
    primary_sweep,
    ranked_ap,
    reference_offset_ids,
    top_offsets,
)

COLUMNS = ("section", "item", "scope", "recorded", "reproduced", "abs_diff", "tolerance", "status", "fit", "source",
           "source_sha256", "note")
REFERENCE = "pretrained"
ARMS, SEEDS, MILESTONES = ("poisson_only", "physical_fixed"), (0, 1), ("epoch005", "epoch010")
STAGE8_BOOTSTRAP_KEY = "stage08-group-bootstrap"   # V1 Stage 8's whole-family resampling stream


# ---------------------------------------------------------------------------------------------------------------------
# The evidence ledger
# ---------------------------------------------------------------------------------------------------------------------


def _number(value: Any) -> bool:
    return isinstance(value, int | float | np.integer | np.floating) and not isinstance(value, bool)


def _text(value: Any) -> str:
    if value is None:
        return ""
    if _number(value):
        return repr(float(value)) if isinstance(value, float | np.floating) else str(int(value))
    if isinstance(value, list | tuple):
        return "[" + ", ".join(_text(v) for v in value) + "]"
    return str(value)


class Ledger:
    """Rows of ``v1_evidence.csv``: one recorded V1 value, its reproduction from saved files, and the verdict.

    ``status`` is ``PASS``/``FAIL`` for a reproduction and ``RECORDED`` when no saved artifact allows one. A
    two-element ``recorded`` list is a quoted range: the reproduction passes inside it (± tolerance).

    .. code-block:: python

        ledger.add("validation", "F1@0.5", "pretrained/step0", 0.1621012, 0.1621012, 1e-12, source=path)
    """

    def __init__(self) -> None:
        self.rows: list[dict[str, Any]] = []
        self._sha: dict[str, str] = {}

    def sha(self, path: Path | str) -> str:
        """SHA-256 of a file, computed once per path.

        .. code-block:: python

            ledger.sha(run / "selection_lock.json")
        """
        key = str(path)
        if key not in self._sha:
            self._sha[key] = sha256_file(path)
        return self._sha[key]

    def add(self, section: str, item: str, scope: str, recorded: Any, reproduced: Any, tolerance: float = 0.0,
            source: Path | str = "", fit: str = "", note: str = "") -> bool:
        """Compare and append one claim; return whether it passed (``RECORDED`` counts as passed).

        .. code-block:: python

            ok = ledger.add("identity", "plan fingerprint", "pilot-v1", pinned, recomputed, source=run / "run_plan.json")
        """
        diff: float | None = None
        if reproduced is None:
            status = "RECORDED"
        elif isinstance(recorded, list | tuple) and len(recorded) == 2 and all(map(_number, recorded)) \
                and _number(reproduced):
            low, high = sorted(map(float, recorded))
            diff = max(low - float(reproduced), float(reproduced) - high, 0.0)
            status = "PASS" if diff <= tolerance else "FAIL"
        elif _number(recorded) and _number(reproduced):
            a, b = float(recorded), float(reproduced)
            same_nan = np.isnan(a) and np.isnan(b)
            diff = 0.0 if same_nan else abs(a - b)
            status = "PASS" if same_nan or diff <= tolerance else "FAIL"
        else:
            status = "PASS" if _text(recorded) == _text(reproduced) else "FAIL"
        source_sha = self.sha(source) if source and Path(source).is_file() else ""
        self.rows.append({"section": section, "item": item, "scope": scope, "recorded": _text(recorded),
                          "reproduced": _text(reproduced), "abs_diff": diff, "tolerance": tolerance, "status": status,
                          "fit": fit, "source": str(source), "source_sha256": source_sha, "note": note})
        return status != "FAIL"

    def table(self) -> pd.DataFrame:
        """All claims as a table with the ``v1_evidence.csv`` columns.

        .. code-block:: python

            ledger.table().query("status == 'FAIL'")
        """
        return pd.DataFrame(self.rows, columns=list(COLUMNS))


def _json(path: Path) -> Any:
    return json.loads(Path(path).read_text())


# ---------------------------------------------------------------------------------------------------------------------
# Item 1: inventory, fingerprints, file identities, SSL logs
# ---------------------------------------------------------------------------------------------------------------------


def verify_sums(folder: Path) -> pd.DataFrame:
    """Recompute every digest listed in ``folder/SHA256SUMS`` (``sha256sum -c``).

    .. code-block:: python

        verify_sums(Path("reports/stage_08/verified_login36_20261206T005103Z"))["ok"].all()
    """
    rows = []
    for line in (folder / "SHA256SUMS").read_text().splitlines():
        if not line.strip():
            continue
        digest, name = line.split(maxsplit=1)
        path = folder / name.strip().lstrip("*")
        found = sha256_file(path) if path.is_file() else "missing"
        rows.append({"folder": str(folder), "file": name.strip(), "recorded": digest, "observed": found,
                     "ok": found == digest})
    return pd.DataFrame(rows, columns=["folder", "file", "recorded", "observed", "ok"])


def notebook_summary(path: Path) -> dict[str, int]:
    """Code cells, executed code cells and error outputs of an executed notebook.

    .. code-block:: python

        notebook_summary(folder / "stage08_results_review.executed.ipynb")
    """
    cells = [c for c in _json(path)["cells"] if c["cell_type"] == "code" and "".join(c["source"]).strip()]
    errors = sum(o.get("output_type") == "error" for c in cells for o in c.get("outputs", []))
    return {"code_cells": len(cells), "executed": sum(c.get("execution_count") is not None for c in cells),
            "errors": errors}


def inventory(cfg: Mapping[str, Any], ledger: Ledger) -> pd.DataFrame:
    """Re-verify every frozen V1 evidence folder, its executed notebook and checks, and the V1 stage records.

    Returns the per-file digest table of all folders.

    .. code-block:: python

        files = inventory(cfg, ledger)
    """
    v1 = cfg["v1"]
    folders = {**v1["verified"], **{Path(p).name: p for p in v1["jobs"]}}
    jobs = {Path(p).name for p in v1["jobs"]}
    tables = []
    for name, folder in folders.items():
        folder = Path(folder)
        sums = verify_sums(folder)
        tables.append(sums.assign(name=name))
        ledger.add("inventory", "SHA256SUMS files verified", name, len(sums), int(sums["ok"].sum()),
                   source=folder / "SHA256SUMS")
        for notebook in sorted(folder.glob("*.executed.ipynb")):
            s = notebook_summary(notebook)
            ledger.add("inventory", "executed notebook: code cells run, 0 errors", f"{name}/{notebook.name}",
                       s["code_cells"], s["executed"] if s["errors"] == 0 else -s["errors"], source=notebook,
                       note=f"{s['errors']} error outputs")
        if (folder / "checks.csv").is_file():
            checks = pd.read_csv(folder / "checks.csv")
            # Stage checks carry id/status; the probe-budget diagnostic carries check/passed.
            passed = checks["status"] == "PASS" if "status" in checks else checks["passed"].astype(bool)
            names = checks["id"] if "id" in checks else checks["check"]
            note = ", ".join(f"{n}={v}" for n, v in zip(names.astype(str), checks.get("status", passed), strict=True))
            if name in jobs:
                # An intermediate Stage 7 job leaves later checks PENDING; the final verified job closes them.
                ledger.add("inventory", "intermediate job checks: none FAIL", name, 0,
                           int((checks["status"] == "FAIL").sum()), source=folder / "checks.csv", note=note)
            else:
                ledger.add("inventory", "stage checks PASS", name, len(checks), int(passed.sum()),
                           source=folder / "checks.csv", note=note)
    for stage in range(9):
        path = Path(v1["stage_reports"]) / f"stage_{stage:02d}.json"
        record = _json(path)
        ledger.add("inventory", "V1 stage record: all checks PASS", f"stage_{stage:02d}", len(record["checks"]),
                   record["summary"].get("PASS", 0), source=path)
    return pd.concat(tables, ignore_index=True)


def fingerprints(cfg: Mapping[str, Any], ledger: Ledger) -> tuple[dict, dict, dict]:
    """Recompute the plan, probe-protocol and selection-lock fingerprints and check the pinned V1 identities.

    Returns the plan, protocol and lock records.

    .. code-block:: python

        plan, protocol, lock = fingerprints(cfg, ledger)
    """
    v1, run = cfg["v1"], Path(cfg["v1"]["run"])
    pins = v1["pins"]
    plan, protocol, lock = (_json(run / f) for f in ("run_plan.json", "probe_protocol.json", "selection_lock.json"))
    for name, record, field, content in (("plan", plan, "plan_sha256", "plan"),
                                         ("probe protocol", protocol, "protocol_sha256", "protocol"),
                                         ("selection lock", lock, "lock_sha256", "content")):
        source = run / {"plan": "run_plan.json", "probe protocol": "probe_protocol.json",
                        "selection lock": "selection_lock.json"}[name]
        ledger.add("identity", f"{name}: recorded fingerprint = recomputed", "pilot-v1", record[field],
                   fingerprint(record[content]), source=source)
        ledger.add("identity", f"{name}: recorded fingerprint = V2 pin", "pilot-v1", pins[field], record[field],
                   source=source)
    ledger.add("identity", "lock names the plan", "pilot-v1", pins["plan_sha256"], lock["content"]["plan_sha256"],
               source=run / "selection_lock.json")
    ledger.add("identity", "lock names the protocol", "pilot-v1", pins["protocol_sha256"],
               lock["content"]["protocol_sha256"], source=run / "selection_lock.json")
    v1_cfg = yaml.safe_load(Path(v1["config"]).read_text())
    for section in ("environment", "backbone"):
        ledger.add("identity", f"V2 reuses the V1 {section}", section, fingerprint(v1_cfg[section]),
                   fingerprint(cfg[section]), source=v1["config"])
    ledger.add("identity", "pretrained weights file", "backbone", cfg["backbone"]["weights_sha256"],
               ledger.sha(cfg["backbone"]["weights"]), source=cfg["backbone"]["weights"])
    frozen = Path(v1_cfg["stage1"]["frozen"])
    for name, key in (("split.csv", "split_sha256"), ("frames.csv", "frames_sha256")):
        ledger.add("identity", f"V1 frozen {name}", "stage_01", v1_cfg["stage1"][key], ledger.sha(frozen / name),
                   source=frozen / name)
    return plan, protocol, lock


def _lock_models(lock: Mapping[str, Any]) -> dict[str, dict[str, Any]]:
    return {m["key"]: m for m in lock["content"]["models"]}


def run_identities(cfg: Mapping[str, Any], lock: Mapping[str, Any], ledger: Ledger) -> pd.DataFrame:
    """File identities of every V1 encoder snapshot, fresh head, mean map and checkpoint, checked against the records.

    Returns one row per file (arm, seed, milestone, kind, path, bytes, SHA-256, recorded state SHA-256, selected):
    the inventory Stage 2 reuses.

    .. code-block:: python

        snapshots = run_identities(cfg, lock, ledger)
    """
    run, models = Path(cfg["v1"]["run"]), _lock_models(lock)
    rows = []

    def file_row(arm: str, seed: Any, milestone: str, update: int, kind: str, path: Path, state: str = "",
                 selected: bool = False) -> str:
        digest = ledger.sha(path)
        rows.append({"arm": arm, "seed": seed, "milestone": milestone, "update": update, "kind": kind,
                     "path": str(path), "bytes": path.stat().st_size, "file_sha256": digest, "state_sha256": state,
                     "selected": selected})
        return digest

    base = run / "baseline"
    baseline = _json(base / "baseline.json")
    ref = models[REFERENCE]
    ledger.add("files", "baseline head file = lock", "pretrained/step0", ref["head_file_sha256"],
               file_row(REFERENCE, "", "step0", 0, "head", base / "head.pt", baseline["head_sha256"], True),
               source=base / "head.pt", fit=f"head state {baseline['head_sha256'][:12]}")
    ledger.add("files", "baseline mean map = lock", "pretrained/step0", ref["mean_map_sha256"],
               file_row(REFERENCE, "", "step0", 0, "mean_map", base / "mean_map.npy", "", True),
               source=base / "mean_map.npy")
    ledger.add("files", "baseline head state = lock = Stage 6 head", "pretrained/step0",
               lock["content"]["baseline"]["head_sha256"], baseline["head_sha256"], source=base / "baseline.json")
    for arm in ARMS:
        for seed in SEEDS:
            scope, folder = f"{arm}/seed{seed}", run / "arms" / arm / f"seed{seed}"
            latest, best = _json(folder / "latest.json"), _json(folder / "best" / "best.json")
            ranking = pd.read_csv(folder / "ranking.csv").set_index("milestone")
            ledger.add("files", "committed update = planned total", scope, latest["total_updates"],
                       latest["update_index"], source=folder / "latest.json")
            checkpoint = folder / "checkpoints" / latest["checkpoint"]
            ledger.add("files", "final checkpoint file = latest.json", scope, latest["checkpoint_sha256"],
                       file_row(arm, seed, "final", latest["update_index"], "checkpoint", checkpoint,
                                latest["model_sha256"]), source=checkpoint)
            for milestone in MILESTONES:
                out = folder / "milestones" / milestone
                record, snap = _json(out / "metrics.json"), _json(out / "snapshot.json")
                selected = best["milestone"] == milestone
                path = folder / "snapshots" / f"{milestone}.pt"
                digest = file_row(arm, seed, milestone, record["update"], "snapshot", path, snap["state_sha256"],
                                  selected)
                ledger.add("files", "EMA snapshot file = snapshot.json", f"{scope}/{milestone}", snap["file_sha256"],
                           digest, source=path, fit=f"EMA state {snap['state_sha256'][:12]}")
                ledger.add("files", "EMA snapshot file = ranking.csv", f"{scope}/{milestone}",
                           ranking.loc[milestone, "snapshot_sha256"], digest, source=folder / "ranking.csv")
                head = file_row(arm, seed, milestone, record["update"], "head", out / "head.pt", record["head_sha256"],
                                selected)
                file_row(arm, seed, milestone, record["update"], "mean_map", out / "mean_map.npy", "", selected)
                if selected:
                    m = models[f"{arm}_seed{seed}"]
                    ledger.add("files", "winner snapshot = lock encoder file", scope, m["encoder_file_sha256"], digest,
                               source=path)
                    ledger.add("files", "winner head file = best/head.pt = lock", scope, m["head_file_sha256"],
                               head, source=out / "head.pt")
                    ledger.add("files", "best/encoder.pt = lock", scope, m["encoder_file_sha256"],
                               ledger.sha(folder / "best" / "encoder.pt"), source=folder / "best" / "encoder.pt")
                    ledger.add("files", "winner mean map = lock", scope, m["mean_map_sha256"],
                               ledger.sha(out / "mean_map.npy"), source=out / "mean_map.npy")
    budget = Path(cfg["v1"]["verified"]["stage_06_probe_budget"])
    states = _json(budget / "summary.json")["head_state_sha256"]
    for epochs in (5, 20, 50, 100):
        file_row(REFERENCE, "", f"probe_budget_e{epochs:03d}", 0, "head", budget / "heads" / f"pretrained_e{epochs:03d}.pt",
                 states[str(epochs)])
    ledger.add("files", "probe-budget 5-epoch head = Stage 6 head (state)", "pretrained/step0",
               baseline["head_sha256"], states["5"], source=budget / "summary.json")
    return pd.DataFrame(rows)


def ssl_logs(cfg: Mapping[str, Any], plan: Mapping[str, Any], ledger: Ledger) -> pd.DataFrame:
    """Per-update counts of the four SSL runs from their logs: contiguous updates, examples per update and epoch, input
    slots and the logical identities covered each epoch. Returns one summary row per run (with timing).

    .. code-block:: python

        logs = ssl_logs(cfg, plan, ledger)
    """
    run, horizon = Path(cfg["v1"]["run"]), plan["plan"]["horizon"]
    total, per_epoch = horizon["total_updates"], horizon["updates_per_epoch"]
    batch, tail, examples = horizon["batch"], horizon["tail"], horizon["logical_examples"]
    rows = []
    for arm in ARMS:
        for seed in SEEDS:
            scope, logs = f"{arm}/seed{seed}", run / "arms" / arm / f"seed{seed}" / "logs"
            log = pd.concat([pd.read_csv(p) for p in sorted(logs.glob("ssl_cycle*.csv"))], ignore_index=True)
            inputs = pd.concat([pd.read_parquet(p, columns=["step", "epoch", "slot", "logical_id"])
                                for p in sorted(logs.glob("inputs_cycle*.parquet"))], ignore_index=True)
            updates = log["update_index"].to_numpy()
            source = logs / "ssl_cycle1.csv"
            ledger.add("ssl_logs", "updates logged 0..total-1, each once", scope, total,
                       len(updates) if np.array_equal(updates, np.arange(total)) else -1, source=source)
            ledger.add("ssl_logs", "examples over all updates", scope, examples * total // per_epoch,
                       int(log["examples"].sum()), source=source)
            sizes = log.groupby("epoch")["examples"].apply(list)
            expected = [batch] * (per_epoch - 1) + [tail]
            ledger.add("ssl_logs", "epochs with updates of size 32 x 49 then tail 7", scope, len(sizes),
                       int(sum(list(v) == expected for v in sizes)), source=source)
            ledger.add("ssl_logs", "updates with a non-finite loss", scope, 0, int(log["non_finite"].notna().sum()),
                       source=source)
            ledger.add("ssl_logs", "input rows = 4 slots x examples", scope, 4 * int(log["examples"].sum()),
                       len(inputs), source=logs / "inputs_cycle1.parquet")
            covered = inputs[inputs["slot"] == 0].groupby("epoch")["logical_id"].nunique()
            ledger.add("ssl_logs", "epochs covering every logical example", scope, len(covered),
                       int((covered == examples).sum()), source=logs / "inputs_cycle1.parquet")
            rows.append({"arm": arm, "seed": seed, "updates": len(log), "examples": int(log["examples"].sum()),
                         "step_seconds_median": float(log["step_seconds"].median()),
                         "wait_seconds_median": float(log["wait_seconds"].median()),
                         "seconds_total": float((log["step_seconds"] + log["wait_seconds"]).sum())})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------------
# Item 2: validation, rankings, threshold and budget curves, published test results, QA
# ---------------------------------------------------------------------------------------------------------------------


@dataclass
class Evaluation:
    """The saved tables of one scored split for one fitted head (only the columns Stage 0 needs).

    .. code-block:: python

        ev = load_evaluation(directory, key="pretrained", milestone="step0", split="validation")
    """

    key: str
    milestone: str
    split: str
    directory: Path
    frames: pd.DataFrame
    candidates: pd.DataFrame
    references: pd.DataFrame
    matches: int
    events: pd.DataFrame

    @property
    def name(self) -> str:
        """``<key>_<milestone>``, e.g. ``physical_fixed_seed0_epoch005``.

        .. code-block:: python

            ev.name
        """
        return f"{self.key}_{self.milestone}"


def load_evaluation(directory: Path, key: str, milestone: str, split: str) -> Evaluation:
    """Read one export partition: frames, candidates, references, the number of primary matches and the AP events.

    .. code-block:: python

        ev = load_evaluation(run / "exports/run=pilot-v1/split=validation/arm=pretrained/seed=none/milestone=step0/"
                             "regime=clean", "pretrained", "step0", "validation")
    """
    def read(name: str, columns: list[str]) -> pd.DataFrame:
        return pq.read_table(directory / f"{name}.parquet", columns=columns).to_pandas()

    frames = read("frames", ["frame_id", "family_id", "pretty_formula", "nominal_alpha_mrad", "alpha_eff_mrad",
                             "depth_A", "n_references", "n_candidates", "n_predictions", "tp", "fp", "fn",
                             "eligible_pixels", "heatmap_loss_sum"])
    candidates = read("candidates", ["frame_id", "rank", "row", "col", "score", "primary"])
    references = read("references", ["frame_id", "ref_index", "row", "col"])
    events = read("ap_events", ["frame_id", "rank", "score", "tp"])
    matches = pq.ParquetFile(directory / "matches.parquet").metadata.num_rows
    return Evaluation(key, milestone, split, directory, frames, candidates, references, matches, events)


def evaluation_metrics(ev: Evaluation, k: int = 100) -> dict[str, Any]:
    """Pooled counts, micro F1@0.5, ranked AP, P@k and eligible-pixel loss recomputed from the saved tables.

    .. code-block:: python

        evaluation_metrics(ev)["ap"]
    """
    tp, predictions, refs = ev.matches, int(ev.candidates["primary"].sum()), len(ev.references)
    fp, fn = predictions - tp, refs - tp
    p_at = precision_at_k(ev.events["frame_id"].astype(str).to_numpy(), ev.events["rank"].to_numpy(),
                          ev.events["tp"].to_numpy(), k)
    return {"model": ev.name, "key": ev.key, "milestone": ev.milestone, "split": ev.split, "frames": len(ev.frames),
            "references": refs, "candidates": len(ev.candidates), "predictions": predictions, "tp": tp, "fp": fp,
            "fn": fn, "precision": tp / predictions if predictions else float("nan"),
            "recall": tp / refs if refs else float("nan"), "f1": micro_f1(tp, fp, fn),
            "ap": ranked_ap(ev.events["score"].to_numpy(), ev.events["tp"].to_numpy(), refs),
            "ranked_tp": int(ev.events["tp"].sum()), f"p_at_{k}": p_at["p_at_k"], f"p_at_{k}_candidates":
            p_at["candidates"], f"p_at_{k}_coverage": p_at["coverage"],
            "heatmap_loss": float(ev.frames["heatmap_loss_sum"].sum() / ev.frames["eligible_pixels"].sum())}


def validation_directories(cfg: Mapping[str, Any]) -> dict[tuple[str, str], Path]:
    """The nine V1 validation export partitions: pretrained step 0 and each arm/seed at both milestones.

    .. code-block:: python

        validation_directories(cfg)[("physical_fixed_seed0", "epoch005")]
    """
    root = Path(cfg["v1"]["run"]) / "exports" / "run=pilot-v1" / "split=validation"
    out = {(REFERENCE, "step0"): root / "arm=pretrained" / "seed=none" / "milestone=step0" / "regime=clean"}
    for arm in ARMS:
        for seed in SEEDS:
            for milestone in MILESTONES:
                out[(f"{arm}_seed{seed}", milestone)] = (root / f"arm={arm}" / f"seed={seed}" /
                                                         f"milestone={milestone}" / "regime=clean")
    return out


def validation(cfg: Mapping[str, Any], evals: Mapping[tuple[str, str], Evaluation], ledger: Ledger
               ) -> pd.DataFrame:
    """Recompute each validation evaluation from its Parquet tables and compare with its ``metrics.json``.

    Returns one row per evaluation with the reproduced metrics, the recorded mean-map floor and the fit identity.

    .. code-block:: python

        table = validation(cfg, evals, ledger)
    """
    run, k = Path(cfg["v1"]["run"]), int(cfg["audit"]["precision_at"])
    tol = float(cfg["audit"]["tolerance"])
    rows = []
    for (key, milestone), ev in evals.items():
        if key == REFERENCE:
            record_path = run / "baseline" / "metrics.json"
            record = _json(record_path)
            metrics, floor, head = record["metrics"], record["floor"], record["head_sha256"]
            update, epoch = 0, 0
        else:
            arm, seed = key.rsplit("_seed", 1)
            record_path = run / "arms" / arm / f"seed{seed}" / "milestones" / milestone / "metrics.json"
            record = _json(record_path)
            metrics, floor, head = record["metrics"], record["floor"], record["head_sha256"]
            update, epoch = record["update"], record["epoch"]
        found = evaluation_metrics(ev, k)
        fit = f"head state {head[:12]} (protocol 8221c9bf, 5-epoch affine probe)"
        scope = f"{key}/{milestone}"
        source = ev.directory / "ap_events.parquet"
        for name in ("tp", "fp", "fn"):
            ledger.add("validation", f"{name} from the Parquet tables", scope, metrics[name], found[name],
                       source=ev.directory / "matches.parquet", fit=fit)
        ledger.add("validation", "F1@0.5 from the Parquet tables", scope, metrics["f1"], found["f1"], tol,
                   source=source, fit=fit)
        ledger.add("validation", "ranked AP at 2 px from the AP events", scope, metrics["ap"], found["ap"], tol,
                   source=source, fit=fit)
        ledger.add("validation", "ranked-matcher TP", scope, metrics["ranked_tp"], found["ranked_tp"], source=source,
                   fit=fit)
        ledger.add("validation", "eligible-pixel heatmap loss", scope, metrics["heatmap_loss"], found["heatmap_loss"],
                   1e-12, source=ev.directory / "frames.parquet", fit=fit)
        ledger.add("validation", "mean-map floor F1@0.5 (recorded; no floor export)", scope, floor.get("f1"), None,
                   source=record_path, fit=fit)
        rows.append({**found, "epoch": epoch, "update": update, "head_state_sha256": head,
                     "floor_f1": floor.get("f1"), "floor_ap": floor.get("ap"), "record": str(record_path)})
    table = pd.DataFrame(rows)
    a = cfg["audit"]["anchors"]
    pretrained = table.set_index("model").loc[f"{REFERENCE}_step0"]
    physical = table[table["key"].str.startswith("physical_fixed") & (table["milestone"] == "epoch005")]
    ledger.add("p_at_100", "P@100 validation, pretrained (prompt)", "pretrained/step0",
               a["p_at_100_validation_pretrained"], pretrained[f"p_at_{k}"], 0.0005, source=evals[(REFERENCE, "step0")]
               .directory / "ap_events.parquet")
    for _, row in physical.iterrows():
        ledger.add("p_at_100", "P@100 validation, physical epoch-5 heads (prompt range)", row["model"],
                   a["p_at_100_validation_physical"], row[f"p_at_{k}"], 0.0005,
                   source=evals[(row["key"], row["milestone"])].directory / "ap_events.parquet")
    ledger.add("p_at_100", "every validation frame has >= 100 candidates", "all 9 evaluations", 1.0,
               float(table[f"p_at_{k}_coverage"].min()))
    return table


def rankings(cfg: Mapping[str, Any], table: pd.DataFrame, lock: Mapping[str, Any], ledger: Ledger) -> pd.DataFrame:
    """Re-rank each run's milestones from the reproduced metrics (highest F1@0.5, lower loss, earlier epoch) and
    compare the winner with ``ranking.csv``, ``best.json`` and the lock.

    .. code-block:: python

        winners = rankings(cfg, table, lock, ledger)
    """
    run, models, rows = Path(cfg["v1"]["run"]), _lock_models(lock), []
    for arm in ARMS:
        for seed in SEEDS:
            key, scope = f"{arm}_seed{seed}", f"{arm}/seed{seed}"
            folder = run / "arms" / arm / f"seed{seed}"
            mine = table[table["key"] == key].sort_values(["f1", "heatmap_loss", "epoch"], ascending=[False, True, True])
            winner = mine["milestone"].iloc[0]
            recorded = pd.read_csv(folder / "ranking.csv")
            ledger.add("ranking", "winner = ranking.csv", scope, recorded.loc[recorded["selected"], "milestone"].iloc[0],
                       winner, source=folder / "ranking.csv")
            ledger.add("ranking", "winner = best.json", scope, _json(folder / "best" / "best.json")["milestone"],
                       winner, source=folder / "best" / "best.json")
            ledger.add("ranking", "winner = selection lock", scope, models[key]["milestone"], winner,
                       source=run / "selection_lock.json")
            rows.append({"arm": arm, "seed": seed, "winner": winner, **{f"f1_{m}": float(
                mine.set_index("milestone").loc[m, "f1"]) for m in MILESTONES}})
    winners = pd.DataFrame(rows)
    for seed in SEEDS:
        ledger.add("ranking", "physical winner at epoch 5 (prompt)", f"physical_fixed/seed{seed}", "epoch005",
                   winners.set_index(["arm", "seed"]).loc[("physical_fixed", seed), "winner"])
    return winners


def validation_choices(cfg: Mapping[str, Any], table: pd.DataFrame, ledger: Ledger) -> None:
    """Compare V1 Stage 8 ``validation_choices.csv`` (rounded F1/AP of each milestone and its mean-map floor) with the
    reproduced metrics and the recorded floors.

    .. code-block:: python

        validation_choices(cfg, table, ledger)
    """
    path = Path(cfg["v1"]["verified"]["stage_08"]) / "validation_choices.csv"
    choices = pd.read_csv(path)
    by_scope = table.assign(scope=table["key"].str.replace("_seed", "/seed") + "/" + table["milestone"]
                            ).set_index("scope")
    numbers = choices["observed"].str.extract(r"F1 (?P<f1>[0-9.]+), AP (?P<ap>[0-9.]+)").astype(float)
    for i, row in choices.iterrows():
        if row["scope"] not in by_scope.index or pd.isna(numbers.loc[i, "f1"]):
            continue
        found = by_scope.loc[row["scope"]]
        floor = row["check"].startswith("mean-map floor")
        for metric in ("f1", "ap"):
            ledger.add("validation_choices", f"{'floor ' if floor else ''}{metric.upper()} (4 decimals)", row["scope"],
                       float(numbers.loc[i, metric]), float(found[f"floor_{metric}" if floor else metric]), 5e-5,
                       source=path, note="against the recorded metrics.json floor" if floor else "")
        ledger.add("validation_choices", "Stage 8 marked the check passed", row["scope"], True, bool(row["passed"]),
                   source=path)


def threshold_curves(cfg: Mapping[str, Any], evals: Mapping[tuple[str, str], Evaluation], lock: Mapping[str, Any],
                     ledger: Ledger) -> pd.DataFrame:
    """Validation operating points of the five locked models: the primary matcher at each sweep threshold (V1
    ``match_centers``) and the ranked matcher at the same cut; compared with V1 Stage 8 ``threshold_sweep.csv``.

    .. code-block:: python

        curves = threshold_curves(cfg, evals, lock, ledger)
    """
    thresholds = [float(t) for t in cfg["audit"]["threshold_sweep"]]
    published = pd.read_csv(Path(cfg["v1"]["verified"]["stage_08"]) / "threshold_sweep.csv")
    tables = []
    for m in lock["content"]["models"]:
        ev = evals[(m["key"], m["milestone"])]
        sweep = primary_sweep(ev.candidates, ev.references, thresholds).assign(model=m["key"],
                                                                              milestone=m["milestone"])
        score, hit = ev.events["score"].to_numpy(np.float64), ev.events["tp"].to_numpy(bool)
        sweep["ranked_tp"] = [int(hit[score >= t].sum()) for t in thresholds]
        sweep["ranked_fp"] = [int((score >= t).sum()) for t in thresholds] - sweep["ranked_tp"]
        sweep["ranked_f1"] = [micro_f1(tp, fp, len(ev.references) - tp) for tp, fp in
                              zip(sweep["ranked_tp"], sweep["ranked_fp"], strict=True)]
        recorded = published[published["model"] == m["key"]].set_index("threshold")
        for row in sweep.itertuples(index=False):
            for name in ("tp", "fp", "fn", "ranked_tp"):
                ledger.add("threshold", f"validation sweep {name} at {row.threshold:.1f}", m["key"],
                           int(recorded.loc[row.threshold, name]), int(getattr(row, name)),
                           source=ev.directory / "candidates.parquet")
        best = sweep.loc[sweep["f1"].idxmax(), "threshold"]
        ledger.add("threshold", "validation F1 peaks at threshold 0.6 (prompt)", m["key"], 0.6, float(best), 1e-9,
                   source=ev.directory / "candidates.parquet")
        tables.append(sweep)
    return pd.concat(tables, ignore_index=True)


def budget_curves(cfg: Mapping[str, Any], stage6: Mapping[str, Evaluation], ledger: Ledger) -> pd.DataFrame:
    """The pretrained 5/20/50/100-epoch head curves: pooled counts, F1 and loss from the diagnostic's per-frame
    counts; ranked AP from the Stage 6 exports for the 5-epoch head, recorded only for the longer fits.

    .. code-block:: python

        curves = budget_curves(cfg, {"train": train_ev, "validation": val_ev}, ledger)
    """
    folder = Path(cfg["v1"]["verified"]["stage_06_probe_budget"])
    counts, recorded = pd.read_csv(folder / "frame_counts.csv"), pd.read_csv(folder / "budget_metrics.csv")
    heads = _json(folder / "summary.json")["head_state_sha256"]
    a, rows = cfg["audit"]["anchors"]["budget"], []
    for (epochs, split, predictor), g in counts.groupby(["epochs", "split", "predictor"], sort=True):
        rec = recorded[(recorded["epochs"] == epochs) & (recorded["split"] == split) &
                       (recorded["predictor"] == predictor)].iloc[0]
        tp, fp, fn = (int(g[c].sum()) for c in ("tp", "fp", "fn"))
        scope, fit = f"e{epochs:03d}/{split}/{predictor}", f"head state {heads[str(epochs)][:12]}"
        f1 = micro_f1(tp, fp, fn)
        ledger.add("budget", "F1@0.5 from per-frame counts", scope, rec["f1"], f1, 1e-12,
                   source=folder / "frame_counts.csv", fit=fit)
        loss = float(g["heatmap_loss_sum"].sum() / g["eligible_pixels"].sum()) if predictor == "head" else None
        if loss is not None:
            ledger.add("budget", "heatmap loss from per-frame sums", scope, rec["heatmap_loss"], loss, 1e-12,
                       source=folder / "frame_counts.csv", fit=fit)
        ap = None
        if epochs == 5 and predictor == "head":
            ev = stage6[split]
            ap = ranked_ap(ev.events["score"].to_numpy(), ev.events["tp"].to_numpy(), len(ev.references))
        ledger.add("budget", "ranked AP" + (" from the Stage 6 AP events" if ap is not None else
                                            " (recorded; this fit exported no AP events)"), scope, rec["ap"], ap,
                   1e-12, source=(stage6[split].directory / "ap_events.parquet") if ap is not None
                   else folder / "budget_metrics.csv", fit=fit)
        rows.append({"epochs": epochs, "updates": int(rec["updates"]), "split": split, "predictor": predictor,
                     "tp": tp, "fp": fp, "fn": fn, "f1": f1, "heatmap_loss": loss, "ap": rec["ap"],
                     "ap_reproduced": ap is not None, "head_state_sha256": heads[str(epochs)]})
    curves = pd.DataFrame(rows)
    head = curves[curves["predictor"] == "head"].set_index(["split", "epochs"])
    for name, split, epochs, column, reproduced in (
            ("train AP at 5 epochs", "train", 5, "ap", True), ("train AP at 100 epochs", "train", 100, "ap", False),
            ("validation AP at 5 epochs", "validation", 5, "ap", True),
            ("validation AP at 100 epochs", "validation", 100, "ap", False),
            ("validation F1 at 5 epochs", "validation", 5, "f1", True),
            ("validation F1 at 100 epochs", "validation", 100, "f1", True)):
        # A fit without AP events is compared with its recorded value only (the note says so).
        ledger.add("budget", f"{name} (prompt)", "pretrained", a[f"{split}_{column}_e{epochs:03d}"],
                   float(head.loc[(split, epochs), column]), 5e-5,
                   source=folder / ("frame_counts.csv" if column == "f1" else "budget_metrics.csv"),
                   note="reproduced from saved files" if reproduced else "against the recorded value: this fit "
                   "exported no AP events; its head is saved for a GPU re-score in Stage 2")
    return curves


def group_bootstrap(counts: pd.DataFrame, models: Sequence[str], draws: int, seed: int) -> dict[str, np.ndarray]:
    """V1 Stage 8's whole-family bootstrap of pooled F1: the same resamples (stream ``evaluation``, key
    ``stage08-group-bootstrap``) for every model. Returns the point F1 (index 0) followed by the ``draws`` resamples.

    .. code-block:: python

        f1 = group_bootstrap(group_counts, ["pretrained", "physical_fixed_seed0"], 2000, 0)
    """
    groups = sorted(counts["family_id"].unique())
    picks = v1_stream_rng("evaluation", seed, 0, STAGE8_BOOTSTRAP_KEY).integers(0, len(groups),
                                                                              size=(draws, len(groups)))
    weights = (picks[:, :, None] == np.arange(len(groups))).sum(axis=1).astype(np.float64)
    weights = np.vstack([np.ones(len(groups)), weights])
    out = {}
    for model in models:
        a = counts[counts["model"] == model].set_index("family_id").loc[groups, ["tp", "fp", "fn"]].to_numpy(float)
        pooled = weights @ a
        out[model] = 2 * pooled[:, 0] / (2 * pooled[:, 0] + pooled[:, 1] + pooled[:, 2])
    return out


def test_published(cfg: Mapping[str, Any], lock: Mapping[str, Any], ledger: Ledger) -> pd.DataFrame:
    """The published V1 test: the five ``test.json`` records against the lock and the Stage 8 tables, F1 from their
    counts, group counts summing to them, and every contrast interval rebuilt from the published group counts with the
    original resampling stream. Returns the contrast table.

    .. code-block:: python

        contrasts = test_published(cfg, lock, ledger)
    """
    run, stage8 = Path(cfg["v1"]["run"]), Path(cfg["v1"]["verified"]["stage_08"])
    published = pd.read_csv(stage8 / "test_metrics.csv").set_index("key")
    counts = pd.read_csv(stage8 / "group_counts.csv")
    tol, anchors = float(cfg["audit"]["tolerance"]), cfg["audit"]["anchors"]
    records = {}
    for m in lock["content"]["models"]:
        path = run / "locked_test" / m["key"] / "test.json"
        t = _json(path)
        records[m["key"]] = t
        fit = f"head state {m['head_sha256'][:12]}, encoder state {m['encoder_state_sha256'][:12]}"
        ledger.add("test", "test record names the lock", m["key"], lock["lock_sha256"], t["lock_sha256"], source=path)
        ledger.add("test", "test record encoder/head = lock", m["key"], f"{m['encoder_state_sha256']}/{m['head_sha256']}",
                   f"{t['encoder_state_sha256']}/{t['head_sha256']}", source=path)
        metrics = t["metrics"]
        f1 = micro_f1(metrics["tp"], metrics["fp"], metrics["fn"])
        ledger.add("test", "F1@0.5 from the recorded counts", m["key"], metrics["f1"], f1, tol, source=path, fit=fit)
        ledger.add("test", "F1@0.5 = Stage 8 test_metrics.csv", m["key"], published.loc[m["key"], "f1"], f1, tol,
                   source=stage8 / "test_metrics.csv", fit=fit)
        ledger.add("test", "AP = Stage 8 test_metrics.csv", m["key"], published.loc[m["key"], "ap"], metrics["ap"],
                   tol, source=stage8 / "test_metrics.csv", fit=fit)
        ledger.add("test", "F1@0.5 (prompt)", m["key"], anchors["test_f1"][m["key"]], f1, 5e-6, source=path, fit=fit)
        ledger.add("test", "mean-map floor F1 within the prompt range", m["key"], anchors["mean_map_f1_test"],
                   t["floor"]["f1"], 5e-5, source=path, fit=f"{m['key']} mean map {m['mean_map_sha256'][:12]}")
        g = counts[counts["model"] == m["key"]]
        ledger.add("test", "group counts sum to the record (TP/FP/FN)", m["key"],
                   f"{metrics['tp']}/{metrics['fp']}/{metrics['fn']}", f"{g['tp'].sum()}/{g['fp'].sum()}/{g['fn'].sum()}",
                   source=stage8 / "group_counts.csv")
    uncertainty = lock["content"]["contrasts"]["uncertainty"]
    draws, seed = 2000, 0   # declared in the plan and lock: 2,000 whole-family resamples, seed 0
    f1 = group_bootstrap(counts, list(records), draws, seed)
    recorded = pd.read_csv(stage8 / "contrasts.csv")
    rows = []
    for _, r in recorded.iterrows():
        a_models, b_models = (s.split(", ") for s in (r["model_a"], r["model_b"]))
        seeds = (0, 1) if r["seed"] == "mean" else (int(r["seed"]),)
        pairs = [(a_models[min(i, len(a_models) - 1)], b_models[min(i, len(b_models) - 1)]) for i in range(len(seeds))]
        delta = sum(f1[a] - f1[b] for a, b in pairs) / len(pairs)
        point, boot = float(delta[0]), delta[1:]
        low, high = (float(v) for v in np.nanpercentile(boot, [2.5, 97.5]))
        d_ap = sum(records[a]["metrics"]["ap"] - records[b]["metrics"]["ap"] for a, b in pairs) / len(pairs)
        scope = f"{r['contrast']} / seed {r['seed']}"
        for name, rec, found in (("point ΔF1", r["delta_f1"], point), ("2.5% bound", r["low"], low),
                                 ("97.5% bound", r["high"], high), ("share of resamples > 0", r["share_positive"],
                                                                     float(np.mean(boot > 0))),
                                 ("point ΔAP", r["delta_ap"], d_ap)):
            ledger.add("bootstrap", name, scope, rec, found, tol, source=stage8 / "contrasts.csv",
                       note=f"{draws} draws, stream evaluation/{seed}/{STAGE8_BOOTSTRAP_KEY}; {uncertainty}")
        rows.append({"contrast": r["contrast"], "kind": r["kind"], "seed": r["seed"], "delta_f1": point, "low": low,
                     "high": high, "share_positive": float(np.mean(boot > 0)), "delta_ap": d_ap,
                     "groups": counts["family_id"].nunique(), "draws": draws})
    contrasts = pd.DataFrame(rows)
    for name, key in (("physical_fixed - pretrained", "contrast_physical_minus_pretrained"),
                      ("physical_fixed - poisson_only", "contrast_physical_minus_poisson")):
        row = contrasts[(contrasts["contrast"] == name) & (contrasts["seed"] == "mean")].iloc[0]
        for label, value, anchor in zip(("seed-mean ΔF1", "95% low", "95% high"),
                                        (row["delta_f1"], row["low"], row["high"]), anchors[key], strict=True):
            ledger.add("bootstrap", f"{label} (prompt)", name, anchor, value, 5e-6, source=stage8 / "contrasts.csv")
    return contrasts


def qa_tables(cfg: Mapping[str, Any], ledger: Ledger) -> pd.DataFrame:
    """Training-QA Parquet of the baseline and every milestone: patch-token change against its exact-zero floor and
    same-position patch retrieval over the three positive pairs.

    .. code-block:: python

        qa = qa_tables(cfg, ledger)
    """
    run, rows = Path(cfg["v1"]["run"]), []
    folders = {(REFERENCE, "step0"): run / "baseline"}
    folders |= {(f"{arm}_seed{seed}", m): run / "arms" / arm / f"seed{seed}" / "milestones" / m
                for arm in ARMS for seed in SEEDS for m in MILESTONES}
    for (key, milestone), folder in folders.items():
        change, sim = pd.read_parquet(folder / "qa_change.parquet"), pd.read_parquet(folder / "qa_similarity.parquet")
        positive = sim[sim["kind"].str.startswith("positive")]
        row = {"model": key, "milestone": milestone, "frames": len(change),
               # V1 takes the median of the float32 column in float64.
               "change_median": float(np.median(change["change_rel"].to_numpy(np.float64))),
               "floor_exact_zero": int((change["floor_rel"] == 0).sum()),
               "patch_retrieval_positive": float(positive["patch_top1"].mean()),
               "patch_retrieval_other_specimen": float(sim.loc[~sim.index.isin(positive.index), "patch_top1"].mean())}
        rows.append(row)
        if key != REFERENCE:
            recorded = _json(folder / "metrics.json")["qa"]
            ledger.add("qa", "median patch-token change = metrics.json", f"{key}/{milestone}",
                       recorded["change_median"], row["change_median"], 1e-12, source=folder / "qa_change.parquet")
        ledger.add("qa", "repeatability floor exactly zero on every frame", f"{key}/{milestone}", len(change),
                   row["floor_exact_zero"], source=folder / "qa_change.parquet")
    qa = pd.DataFrame(rows)
    a = cfg["audit"]["anchors"]
    base = qa[qa["model"] == REFERENCE].iloc[0]
    phys = qa[qa["model"].str.startswith("physical_fixed") & (qa["milestone"] == "epoch005")]
    ledger.add("qa", "patch retrieval, pretrained (prompt)", "pretrained", a["patch_retrieval_pretrained"],
               base["patch_retrieval_positive"], 0.0005, source=run / "baseline" / "qa_similarity.parquet")
    ledger.add("qa", "patch retrieval, physical epoch 5, seed mean (prompt)", "physical_fixed/epoch005",
               a["patch_retrieval_physical_epoch005"], float(phys["patch_retrieval_positive"].mean()), 0.0005)
    ledger.add("qa", "median patch change, physical epoch 5 (prompt, 'about')", "physical_fixed/epoch005",
               a["qa_change_median_physical_epoch005"], float(phys["change_median"].mean()), 0.005)
    return qa


# ---------------------------------------------------------------------------------------------------------------------
# Item 3: the within-patch offset audit
# ---------------------------------------------------------------------------------------------------------------------


def _counts_by(frame_codes: pd.Series, ids: np.ndarray, frames: pd.DataFrame, patch: int) -> pd.DataFrame:
    """Counts per (nominal alpha, family, offset) of offsets ``ids`` occurring in the frames ``frame_codes``."""
    meta = frames.set_index("frame_id")[["nominal_alpha_mrad", "family_id"]]
    keyed = pd.DataFrame({"frame_id": frame_codes.astype(str).to_numpy(), "offset_id": ids})
    keyed = keyed.join(meta, on="frame_id")
    g = keyed.groupby(["nominal_alpha_mrad", "family_id", "offset_id"]).size().rename("count")
    cells = frames[["nominal_alpha_mrad", "family_id"]].drop_duplicates()
    full = pd.MultiIndex.from_tuples([(a, f, o) for a, f in cells.itertuples(index=False)
                                      for o in range(patch * patch)],
                                     names=["nominal_alpha_mrad", "family_id", "offset_id"])
    return g.reindex(full, fill_value=0).reset_index()


def available_pixels(frames: pd.DataFrame, patch: int) -> pd.DataFrame:
    """Detector pixels per offset under each frame's beam/edge mask (A7 geometric cut at its effective alpha), summed
    per nominal alpha and family.

    .. code-block:: python

        available_pixels(ev.frames, 16)
    """
    from dinoexplora_pilot.probe_targets import geometric_mask

    rows_px, cols_px = np.indices((256, 256))
    pixel_offsets = offset_ids(rows_px.ravel(), cols_px.ravel(), patch)
    per_alpha = {a: np.bincount(pixel_offsets[geometric_mask(float(a)).ravel()], minlength=patch * patch)
                 for a in sorted(frames["alpha_eff_mrad"].unique())}
    tables = []
    for (alpha, family, alpha_eff), g in frames.groupby(["nominal_alpha_mrad", "family_id", "alpha_eff_mrad"]):
        tables.append(pd.DataFrame({"nominal_alpha_mrad": alpha, "family_id": family,
                                    "offset_id": np.arange(patch * patch), "count": per_alpha[alpha_eff] * len(g)}))
    table = pd.concat(tables, ignore_index=True)
    return table.groupby(["nominal_alpha_mrad", "family_id", "offset_id"], as_index=False)["count"].sum()


def patch_offsets(cfg: Mapping[str, Any], train: Evaluation, evals: Mapping[tuple[str, str], Evaluation],
                  ledger: Ledger) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """The grid audit: freeze the 16 offsets most favoured by the Stage 6 pretrained head's training predictions, then
    count predictions, rounded references and available pixels at all 256 offsets by split, model, angle and family.

    Returns the long count table (``patch_offsets.csv``), the frozen top offsets and a share summary per model.

    .. code-block:: python

        offsets, top16, shares = patch_offsets(cfg, train_ev, evals, ledger)
    """
    patch, k, a = int(cfg["audit"]["patch"]), int(cfg["audit"]["top_offsets"]), cfg["audit"]["anchors"]
    train_primary = train.candidates[train.candidates["primary"]]
    ids = offset_ids(train_primary["row"], train_primary["col"], patch)
    top = top_offsets(np.bincount(ids, minlength=patch * patch), k)
    source = train.directory / "candidates.parquet"
    ledger.add("offsets", "first four frozen offsets (prompt)", "train/pretrained", a["first_offsets"],
               [int(v) for v in top[:4]], source=source, fit=f"Stage 6 head on {train.split}")
    tables, shares = [], []

    def add(split: str, model: str, source_kind: str, table: pd.DataFrame) -> None:
        tables.append(table.assign(split=split, model=model, source=source_kind))
        counts = table.groupby("offset_id")["count"].sum().reindex(range(patch * patch), fill_value=0)
        shares.append({"split": split, "model": model, "source": source_kind, "total": int(counts.sum()),
                       "top16": int(counts[top].sum()), "share_top16": float(counts[top].sum() / counts.sum()),
                       "share_uniform": k / (patch * patch)})

    for ev in [train, *evals.values()]:
        model = ev.name if ev.split == "validation" else f"{REFERENCE}_step0"
        primary = ev.candidates[ev.candidates["primary"]]
        add(ev.split, model, "prediction", _counts_by(primary["frame_id"], offset_ids(primary["row"], primary["col"],
                                                                                      patch), ev.frames, patch))
    for ev in (train, evals[(REFERENCE, "step0")]):
        refs = ev.references
        add(ev.split, "none", "reference", _counts_by(refs["frame_id"], reference_offset_ids(refs["row"], refs["col"],
                                                                                            patch), ev.frames, patch))
        add(ev.split, "none", "available_pixel", available_pixels(ev.frames, patch))
    offsets = pd.concat(tables, ignore_index=True)
    rank = {int(o): i + 1 for i, o in enumerate(top)}
    offsets["offset_row"], offsets["offset_col"] = offsets["offset_id"] // patch, offsets["offset_id"] % patch
    offsets["top16_rank"] = offsets["offset_id"].map(rank).fillna(0).astype(int)
    offsets = offsets[["split", "model", "source", "nominal_alpha_mrad", "family_id", "offset_id", "offset_row",
                       "offset_col", "top16_rank", "count"]]
    share = pd.DataFrame(shares)
    s = share.set_index(["split", "model", "source"])["share_top16"]
    val_dir = evals[(REFERENCE, "step0")].directory / "candidates.parquet"
    ledger.add("offsets", "validation predictions at the top 16, pretrained (prompt)", "validation/pretrained",
               a["top16_share_validation_pretrained"], s[("validation", f"{REFERENCE}_step0", "prediction")], 0.0005,
               source=val_dir)
    for seed in SEEDS:
        name = f"physical_fixed_seed{seed}_epoch005"
        ledger.add("offsets", "validation predictions at the top 16, physical epoch 5 (prompt range)", name,
                   a["top16_share_validation_physical"], s[("validation", name, "prediction")], 0.0005,
                   source=evals[(f"physical_fixed_seed{seed}", "epoch005")].directory / "candidates.parquet")
    ledger.add("offsets", "rounded validation references at the top 16 (prompt)", "validation/references",
               a["top16_share_validation_references"], s[("validation", "none", "reference")], 0.0005,
               source=evals[(REFERENCE, "step0")].directory / "references.parquet")
    return offsets, top, share


def stage6_evaluations(cfg: Mapping[str, Any]) -> dict[str, Evaluation]:
    """The verified Stage 6 pretrained exports on training and validation frames (the 5-epoch head ``efce2bb6``).

    .. code-block:: python

        stage6 = stage6_evaluations(cfg)
    """
    root = Path(cfg["v1"]["verified"]["stage_06"]) / "exports" / "run=stage06_baseline"
    return {split: load_evaluation(root / f"split={split}" / "arm=pretrained" / "milestone=step0" / "regime=clean",
                                   REFERENCE, "step0", split) for split in ("train", "validation")}

