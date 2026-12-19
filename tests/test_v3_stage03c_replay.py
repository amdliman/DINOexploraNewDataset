"""Synthetic CPU tests of the Stage 3C replay r3 (no real outcome is read).

A fake project mirrors the frozen matrix (44 partitions, 11 units, 6 contrasts, the same relative paths) with small
random partitions whose saved metrics come from the production scorer (``scoring.match_frame``, ``assemble`` and
``partition_metrics``), and decision inputs built as Stages 3B/3C built them (saved draws + family rows, seed pairs,
``interval``). The replay must reproduce every parity item and run end to end.

.. code-block:: bash

    CUDA_VISIBLE_DEVICES= python -m pytest tests/test_v3_stage03c_replay.py -q
"""

import copy
import hashlib
import json
import shutil
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import yaml

from dinoexplora_pilot.v3 import replay03c as rp
from dinoexplora_pilot.v3 import scoring
from dinoexplora_pilot.v3.common import V3Roots
from dinoexplora_pilot.v3.fixtures03c_replay import run_replay_fixtures
from dinoexplora_pilot.v3.metrics import PRIMARY_ESTIMAND, strength_strata
from dinoexplora_pilot.v3.stage01 import Checks
from dinoexplora_pilot.v3.stage02 import COMPOSITE, interval
from dinoexplora_pilot.v3.stage03b import seed_pair

PROJECT = Path(__file__).resolve().parents[1]
FREEZE = PROJECT / "reports/v3/stage_03c/freeze_r3"
CONFIG = PROJECT / "configs/pilot_v3.yaml"
CHECKER = PROJECT / "verification/v3_check_stage03c_replay.py"
N_FRAMES = 21   # 3 per family, one per angle


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, data: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(data, pd.DataFrame):
        data.to_parquet(path, index=False)
    elif isinstance(data, dict) and path.suffix == ".npz":
        np.savez(path, **data)
    elif isinstance(data, str):
        path.write_text(data)
    else:
        path.write_text(json.dumps(data, default=float))
    return path


def _seal(folder: Path) -> str:
    """Write ``SHA256SUMS`` (``<digest>  <relative path>``) and return its digest."""
    files = sorted(p for p in folder.rglob("*") if p.is_file() and p.name != "SHA256SUMS")
    (folder / "SHA256SUMS").write_text("".join(f"{_sha(p)}  {p.relative_to(folder)}\n" for p in files))
    return _sha(folder / "SHA256SUMS")


def _shared(rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Frames (7 families x 3 angles) and A7-ordered references of one condition."""
    family = np.repeat(np.arange(7), 3)
    angle = np.tile([1, 2, 4], 7)
    rows = []
    for f in range(N_FRAMES):
        n = int(rng.integers(0, 12)) if f != 4 else 0
        rc = rng.uniform(8, 56, (n, 2))
        strength = np.sort(rng.choice([0.0, 0.05, 0.2, 0.5, 1.0, 3.0, 9.0], n))[::-1]
        rows += [{"frame_index": f, "ordinal": j, "row": rc[j, 0], "col": rc[j, 1], "I_ref": strength[j]}
                 for j in range(n)]
    refs = pd.DataFrame(rows)
    st = strength_strata(refs.I_ref.to_numpy(), refs.frame_index.to_numpy(), 10, (0.0, 0.01, 0.03, 0.1, 0.3, 1.0),
                         0.10, 0.75)
    refs = refs.assign(weakest_group=st.weakest, strongest_group=st.strongest,
                       absolute_bin=np.searchsorted([0.1, 1.0, 5.0], refs.I_ref.to_numpy(), side="right"))
    fam_ids = [f"fam-{i}" for i in range(7)]
    frames = pd.DataFrame({"family_index": family, "family_id": [fam_ids[i] for i in family],
                           "nominal_alpha_mrad": angle, "depth_A": 100.0 + family, "logical_id": [f"L{i}" for i in
                                                                                                  range(N_FRAMES)],
                           "n_references": np.bincount(refs.frame_index, minlength=N_FRAMES),
                           "q0_row": 32.0, "q0_col": 32.0, "dq_row": 0.02, "dq_col": 0.02, "q_step_inv_A": 0.02})
    return frames, refs


def _candidates(rng: np.random.Generator, refs: pd.DataFrame) -> list[np.ndarray]:
    """Per frame ``(n, 3)`` float32-exact row, col, score in descending score order (stable ties)."""
    out = []
    for f in range(N_FRAMES):
        r = refs[refs.frame_index == f]
        near = r[["row", "col"]].to_numpy()[rng.random(len(r)) < 0.8]
        near = near + rng.normal(0, 0.9, near.shape)
        far = rng.uniform(0, 64, (int(rng.integers(20, 120)) if f != 9 else 0, 2))
        rc = np.vstack([near, far]).astype(np.float32)
        score = np.r_[rng.integers(20, 64, len(near)), rng.integers(0, 40, len(far))].astype(np.float32) / 64
        order = np.argsort(-score, kind="stable")
        out.append(np.column_stack([rc[order], score[order]]).astype(np.float32).astype(np.float64))
    return out


def _score(frames: pd.DataFrame, refs: pd.DataFrame, found: list[np.ndarray], weights: np.ndarray,
           ms: scoring.Settings) -> tuple[dict[str, pd.DataFrame], dict[str, Any], dict[str, np.ndarray]]:
    """Production scoring of one partition: saved tables, point metrics and full rows (2,001 draws + 7 family rows,
    as Stages 3B/3C read them from ``draws.npz`` and ``families.csv``)."""
    rc = refs[["row", "col"]].to_numpy(np.float64)
    fr = refs.frame_index.to_numpy()
    matches = [scoring.match_frame(found[i], rc[fr == i], scoring.Calibration(32, 32, 0.02, 0.02), ms)
               for i in range(N_FRAMES)]
    part = scoring.assemble(frames, refs, matches)
    res = scoring.partition_metrics(part, 7, weights, ms, np.array([0.1, 1.0, 5.0]))
    ev = part.events
    tables = {
        "candidates": pd.DataFrame({"frame_index": ev.frame_index.to_numpy(np.int16), "rank": ev["rank"].to_numpy(
            np.int32), "anchor_row": np.rint(ev.row).astype(np.int16), "anchor_col": np.rint(ev.col).astype(np.int16),
            "score": ev.score.to_numpy(np.float32), "row": ev.row.to_numpy(np.float32), "col": ev.col.to_numpy(
                np.float32), "strength": np.zeros(len(ev), np.float32)}),
        "events": pd.DataFrame({"frame_index": ev.frame_index.to_numpy(np.int16), "rank": ev["rank"].to_numpy(np.int32),
                                "primary": ev.primary.to_numpy(bool), "ref_px2": ev.ref_px2.to_numpy(np.int32),
                                "dist_px2": ev.dist_px2.to_numpy(np.float32), "ref_q005": ev.ref_q005.to_numpy(
                                    np.int32), "dist_q005": ev.dist_q005.to_numpy(np.float32)}),
        "matches": pd.concat([t.assign(protocol=p) for p, t in part.operating.items()], ignore_index=True)
        .astype({"protocol": "category"})}
    full = {k: np.r_[v, res.families[k].to_numpy(np.float64)] for k, v in res.draws.items()}
    return tables, res.point | {"_draws": res.draws}, full


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Any]:
    """The fake project: snapshots, freeze, configuration, roots and the production rows of every partition."""
    root = tmp_path_factory.mktemp("replay") / "project"
    real = json.loads((FREEZE / "matrix.json").read_text())
    matrix = copy.deepcopy(real)
    cfg_real = yaml.safe_load(CONFIG.read_text())
    ms = scoring.Settings.from_config(cfg_real["stage01"]["metrics"])
    rng = np.random.default_rng(3)
    # Family resamples: the point row, then 2,000 whole-family multinomial draws.
    weights = np.vstack([np.ones(7), rng.multinomial(7, np.ones(7) / 7, 2000)]).astype(np.float64)
    fw = _write(root / matrix["shared_inputs"]["family_weights"]["path"],
                {"families": np.array([f"fam-{i}" for i in range(7)]), "weights": weights})
    matrix["shared_inputs"]["family_weights"] |= {"sha256": _sha(fw), "families": [f"fam-{i}" for i in range(7)]}
    mm = np.vstack([weights, np.eye(7)])
    shared = {}
    for c in rp.CONDITIONS:
        frames, refs = _shared(rng)
        shared[c] = (frames, refs)
        _write(root / matrix["shared_inputs"]["frames"][c]["path"], frames)
        _write(root / matrix["shared_inputs"]["references"][c]["path"], refs)
    s1a = root / matrix["snapshots"]["stage01a"]["path"]
    _write(s1a / "provenance.json", {"source_files": {str(fw): _sha(fw)}})
    full: dict[tuple[str, str], dict[str, np.ndarray]] = {}
    done: dict[str, tuple[Mapping[str, Any], Any]] = {}
    for p in matrix["partitions"]:
        frames, refs = shared[p["condition"]]
        key = p["files"]["draws"]["path"]
        if key not in done:   # B:original:shared partitions appear once per condition
            seed = int(hashlib.sha256(p["id"].encode()).hexdigest()[:8], 16)
            done[key] = _score(frames, refs, _candidates(np.random.default_rng(seed), refs), weights, ms)
        tables, point, rows = done[key]
        full[(p["unit"], p["condition"])] = rows
        p |= {"frames": N_FRAMES, "events": len(tables["candidates"]), "references": len(refs),
              "primary_at_0.5": int(tables["events"].primary.sum())}
        for k, t in tables.items():
            _write(root / p["files"][k]["path"], t)
        _write(root / p["files"]["metrics"]["path"], {k: v for k, v in point.items() if k != "_draws"})
        _write(root / p["files"]["draws"]["path"], dict(point["_draws"]))
        _write(root / p["files"]["extras"]["path"], {})
    # Decision inputs as Stages 3B/3C computed them: composite rows, seed pairs, interval().
    weights_c = cfg_real["stage01"]["physical_weights"]

    def contrast(left: list[str], right: list[str], metric: str) -> dict[str, Any]:
        comp = [sum(w * full[(u, c)][metric] for c, w in weights_c.items()) for u in left + right]
        d, seeds = seed_pair(comp[:2], comp[2:])
        return interval(d, 2000) | {"seeds": seeds}

    irap, wrec, weak = f"irap_px2__{PRIMARY_ESTIMAND}", f"wrecall_op_px2__{PRIMARY_ESTIMAND}", \
        "recall_weakest_group_op_px2"
    phys, pois, orig = ["B:physical:s0", "B:physical:s1"], ["B:poisson_only:s0", "B:poisson_only:s1"], \
        ["B:original:shared"] * 2
    hyb, img, wf = ["A:HYB-orig:h0", "A:HYB-orig:h1"], ["A:IMG:h0", "A:IMG:h1"], ["A:HYB-wf:h0", "A:HYB-wf:h1"]
    _write(root / matrix["snapshots"]["stage03b"]["path"] / "decision_inputs.json", {"detectors": {"H1/e020": {
        "contrasts": {"primary": contrast(phys, orig, irap), "ap": contrast(phys, orig, "ap_px2"),
                      "weakest": contrast(phys, orig, weak), "intensity_recall": contrast(phys, orig, wrec),
                      "poisson": contrast(pois, orig, irap), "physical_poisson": contrast(phys, pois, irap)}}}})
    _write(root / matrix["snapshots"]["stage03c"]["path"] / "decision_inputs.json", {"budgets": {"e050": {
        "contrasts": {"delta_IMG": contrast(hyb, img, irap), "delta_wf": contrast(hyb, wf, irap),
                      "ap": contrast(hyb, img, "ap_px2"), "weakest": contrast(hyb, img, weak)}}}})
    # Seal the snapshots, then pin every digest in the matrix.
    sums = {}
    for name, snap in matrix["snapshots"].items():
        snap["sha256sums_sha256"] = _seal(root / snap["path"])
        sums[name] = rp.snapshot_sums(root / snap["path"])
    for kind in ("frames", "references"):
        for c in rp.CONDITIONS:
            e = matrix["shared_inputs"][kind][c]
            e["manifest_sha256"] = sums["stage01a"][str(Path(e["path"]).relative_to(matrix["snapshots"]["stage01a"][
                "path"]))]
    for p in matrix["partitions"]:
        base = matrix["snapshots"][p["snapshot"]]["path"]
        for k, f in p["files"].items():
            f["manifest_sha256"] = sums[p["snapshot"]][str(Path(f["path"]).relative_to(base))]
    freeze = root / "reports/v3/stage_03c/freeze_r3"
    for name in ("DESIGN.md", "build_freeze_r3.py"):
        _write(freeze / name, f"synthetic {name}\n")
    _write(freeze / "sources.json", {"synthetic": True})
    _write(freeze / "matrix.json", matrix)
    st = copy.deepcopy(cfg_real["stage03c_replay"])
    st["freeze"] = {"folder": str(freeze), "sha256sums_sha256": _seal(freeze)}
    st["snapshots"] = {k: {"path": str(root / v["path"]), "sha256sums_sha256": v["sha256sums_sha256"]}
                       for k, v in matrix["snapshots"].items()}
    st["family_weights"] = {"path": str(fw), "sha256": _sha(fw)}
    cfg = {"paths": {"project": str(root), "v2_config_sha256": "synthetic"},
           "stage01": {"metrics": cfg_real["stage01"]["metrics"], "physical_weights": weights_c},
           "stage03c_replay": st}
    config = _write(root / "configs/pilot_v3.yaml", yaml.safe_dump(cfg))
    roots = V3Roots((root / "reports/v3").resolve(), (root / "runs").resolve(), (root / "data").resolve(), ())
    return {"root": root, "cfg": cfg, "config": config, "roots": roots, "matrix": matrix, "full": full, "mm": mm}


def test_fixtures_pass() -> None:
    table = run_replay_fixtures()
    assert (table.status == "PASS").all(), table[table.status != "PASS"].to_dict("records")


def test_settings_equal_freeze() -> None:
    cfg = yaml.safe_load(CONFIG.read_text())
    matrix = json.loads((FREEZE / "matrix.json").read_text())
    assert rp.settings_agree(cfg, matrix) == []
    assert rp.Settings.from_config(cfg) == rp.Settings()
    assert rp.Settings().rules() == matrix["rules"]["rule_names"]


def test_partition_parity_and_rules(project: Mapping[str, Any]) -> None:
    """One partition: parity against the production scorer, then rule identities on the same matches."""
    cfg, matrix, roots = project["cfg"], project["matrix"], project["roots"]
    p = next(x for x in matrix["partitions"] if x["unit"] == "A:IMG:h0" and x["condition"] == "astig_D")
    root = Path(cfg["paths"]["project"])
    folder = roots.reports / "stage_03c_replay" / "job_0" / "partitions" / rp.partition_folder(p)
    task = {"id": p["id"], "unit": p["unit"], "condition": p["condition"], "multiplicity": project["mm"],
            "files": {k: {"path": str(root / p["files"][k]["path"]), "manifest_sha256": p["files"][k][
                "manifest_sha256"]} for k in rp.FILES},
            "frames": str(root / matrix["shared_inputs"]["frames"]["astig_D"]["path"]),
            "references": str(root / matrix["shared_inputs"]["references"]["astig_D"]["path"]),
            "settings": rp.Settings(), "roots": roots, "folder": str(folder), "identity": "x",
            "expected": {k: p[k] for k in ("frames", "events", "references", "primary_at_0.5")}}
    out = rp.analyze_partition(task)
    assert out["parity_status"] == "PASS", (out["first_failure"], out["parity"], out.get("parity_metric_failures"))
    assert out["competing_exceptions"] == 0 and out["invariant_greedy_le_op_violations"] == 0
    assert out["caps"]["ok"] and out["identity_gap"] <= 1e-12
    with np.load(folder / "rules.npz") as z:
        r = {k: z[k] for k in z.files}
    full = project["full"][(p["unit"], p["condition"])]
    # The end of the list under the ranked matcher is the scorer's final intensity-weighted recall, at every row.
    assert np.allclose(r["END|all|wrecall"], full[f"final_recall_px2__{PRIMARY_ESTIMAND}"], atol=1e-12, equal_nan=True)
    # Caps never exceed their budget; larger budgets never retain less; every row is defined.
    for a, b in zip(rp.Settings().rules()[:4], rp.Settings().rules()[1:5], strict=True):
        assert np.all(r[f"{a}|all|recall"] <= r[f"{b}|all|recall"] + 1e-12)
    assert np.all(r["B25|all|fp_per_frame"] <= 25 + 1e-12)
    assert r["B25|all|recall"].shape == (2008,)
    # The cap binds in this synthetic partition (not every rule collapses to the end of the list).
    assert r["B25|all|exhausted"][0] == 0
    ro = pd.read_parquet(folder / "reference_outcomes.parquet")
    assert len(ro) == out["references"] and (ro.s_near.isna() | (ro.s_near >= ro.s_found.fillna(-1))).all()


def test_execute_end_to_end(project: Mapping[str, Any]) -> None:
    """The whole replay on the fake project: every engineering check passes and every table is written."""
    roots = project["roots"]
    out = roots.reports / "stage_03c_replay" / "job_1"
    out.mkdir(parents=True)
    checks = Checks(out, roots)
    summary = rp._execute(project["cfg"], project["config"], roots, out, checks, workers=1)
    rp.write_report(out, roots, checks, summary)
    rows = {r["id"]: r for r in checks.rows.values()}
    assert all(r["status"] == "PASS" for r in rows.values()), rows
    assert set(rows) == set(rp.CHECK_IDS)
    dp = pd.read_csv(out / "decision_parity.csv")
    assert dp.ok.all() and len(dp) == 11
    rd = json.loads((out / "readings.json").read_text())
    assert rd["panel_B"]["answer"] in ("YES", "NO", "MIXED")
    assert set(rd["panel_B"]["budgets"]) == {"B25", "B50", "B100"}
    assert rd["recommendation"]["step"] in ("a", "b", "c")
    ct = pd.read_csv(out / "contrasts.csv")
    assert set(ct.contrast) == set(project["matrix"]["contrasts"])
    assert {"B650-R050"} <= set(ct.rule)
    op = pd.read_csv(out / "operating.csv")
    assert {"A:IMG:mean", "B:physical:mean", "B:original:shared"} <= set(op.unit)
    loc = pd.read_csv(out / "localization_matched.csv")
    assert (loc[loc.metric == "common_share"].estimate.dropna().between(0, 1)).all()
    curves = pd.read_csv(out / "curves.csv")
    assert len(curves) == 44 * (len(rp.Settings().curve) + 1)
    decision = json.loads((out / "decision.json").read_text())
    assert decision["scientific_decision"] == "PENDING" and decision["engineering"] == "PASS"
    assert "Panel B" in (out / "REPORT.md").read_text()
    # The composite of one arm equals the condition-weighted sum of its partitions (point row).
    ev = rp.Evidence.load(out, project["matrix"], project["cfg"]["stage01"]["physical_weights"])
    v = ev.value("A:IMG:h0", COMPOSITE, "B650|all|recall_weak")
    assert np.isclose(v[0], sum(w * ev.value("A:IMG:h0", c, "B650|all|recall_weak")[0]
                                for c, w in project["cfg"]["stage01"]["physical_weights"].items()))
    # A resubmit with the same run ID reuses every receipt (identical resume).
    checks2 = Checks(out, roots)
    rp._execute(project["cfg"], project["config"], roots, out, checks2, workers=1)
    assert all(r["status"] == "PASS" for r in checks2.rows.values())

    # The independent checker (python -I, no production import) passes on this job ...
    run = subprocess.run([sys.executable, "-I", str(CHECKER), str(out), "--workers", "2"], check=False,
                         capture_output=True, text=True, timeout=900)
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
    # ... and fails when one saved rule value is perturbed by 1e-6 (receipt re-digested so only the value differs).
    bad = out.parent / "job_2"
    shutil.copytree(out, bad)
    shutil.rmtree(bad / "independent_check")
    folder = next((bad / "partitions").iterdir())
    with np.load(folder / "rules.npz") as z:
        rules = {k: z[k] for k in z.files}
    rules["B650|all|recall_weak"] = rules["B650|all|recall_weak"] + 1e-6
    np.savez_compressed(folder / "rules.npz", **rules)
    receipt = json.loads((folder / "receipt.json").read_text())
    receipt["files"]["rules.npz"] = _sha(folder / "rules.npz")
    (folder / "receipt.json").write_text(json.dumps(receipt))
    run = subprocess.run([sys.executable, "-I", str(CHECKER), str(bad), "--workers", "2"], check=False,
                         capture_output=True, text=True, timeout=900)
    found = pd.read_csv(bad / "independent_check" / "checks.csv").set_index("check").status
    assert run.returncode == 1 and found["dense reconstruction: metric"] == "FAIL"
    assert found["partition receipts"] == "PASS"
