"""V4 report: decision-first ``REPORT.md``, ``decision.json``, compact tables, SSL summaries and the executed notebook.

Everything here reads saved evidence only (``reports/v4/<run>/tables`` and the run's output folder); regenerating the
report never trains or scores.

.. code-block:: python

    write_report(cfg, run_dir, runs_dir, roots, decision)
"""

import json
import os
import subprocess
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from dinoexplora_pilot.v4.common import Roots, log, read_json, utc_now, write_csv, write_json, write_text

NOTEBOOK = Path(__file__).resolve().parents[3] / "notebooks" / "v4" / "V4_results.ipynb"
RECOMMENDATION = {
    "promising": "Treat the gain as a candidate only: confirm it once on a fresh, explicitly authorized sealed "
                 "population with the identical frozen protocol before building on it.",
    "inconclusive": "Do not scale this recipe on the present evidence; the seven development families cannot separate "
                    "the effect from zero and +0.030. More open families (not more seeds) would be needed.",
    "useful gain excluded": "Stop pursuing this SSL recipe for detection gains of practical size; keep the frozen "
                            "pretrained encoder (M0) with the new head as the baseline.",
    "incomplete": "Resume or repair the run (see PROGRESS.md and the job log) and regenerate the report; no "
                  "scientific reading is possible yet.",
}


def _fmt(x: Any, digits: int = 3) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return "n/a"
    return "n/a" if not np.isfinite(v) else f"{v:+.{digits}f}" if digits >= 0 else f"{v:.3g}"


def _ci(row: Mapping[str, Any] | None, digits: int = 3) -> str:
    if not row:
        return "n/a"
    return f"{_fmt(row.get('delta'), digits)} [{_fmt(row.get('lo'), digits)}, {_fmt(row.get('hi'), digits)}]"


def _pick(t: pd.DataFrame, **where: Any) -> dict[str, Any] | None:
    if t is None or t.empty:
        return None
    sel = np.ones(len(t), bool)
    for k, v in where.items():
        if k not in t:
            return None
        sel &= (t[k] == v).to_numpy()
    return t[sel].iloc[0].to_dict() if sel.any() else None


def _markdown(table: pd.DataFrame, floatfmt: str = "{:.4f}") -> str:
    if table is None or table.empty:
        return "_no rows_\n"
    cols = list(table.columns)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    for row in table.itertuples(index=False):
        cells = [floatfmt.format(v) if isinstance(v, float) and np.isfinite(v) else str(v) for v in row]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def ssl_summary(runs_dir: Path, run_dir: Path, roots: Roots) -> pd.DataFrame:
    """Copy compact SSL histories and audits into the report tables; return the per-trajectory summary.

    .. code-block:: python

        ssl_summary(runs_dir, run_dir, roots)
    """
    rows, hist = [], []
    for audit in sorted((runs_dir / "ssl").glob("s*/*/audit.json")):
        a = read_json(audit)
        name, seed = audit.parent.name, audit.parent.parent.name
        h = pd.read_parquet(audit.parent / "history.parquet")
        keep = [c for c in h.columns if c in ("update_index", "cursor", "applied", "total", "dino", "koleo", "ibot",
                                              "gram", "gram_drift", "gram_active", "lr", "teacher_temp", "momentum",
                                              "drift_teacher_vs_pretrained", "backbone_grad_norm")
                or c.startswith("grad_")]
        hist.append(h[keep].assign(trajectory=name, seed=seed))
        tail = h[h.applied] if "applied" in h else h
        gram_rows = tail[tail.get("gram_active", False) == True] if "gram_active" in tail else tail.iloc[0:0]
        rows.append({"seed": seed, "trajectory": name, "updates": a.get("updates"), "skipped": a.get("skipped"),
                     "final_total": float(tail.total.iloc[-1]) if len(tail) else np.nan,
                     "final_dino": float(tail.dino.iloc[-1]) if len(tail) else np.nan,
                     "final_ibot": float(tail.ibot.iloc[-1]) if len(tail) else np.nan,
                     "mean_gram_when_active": float(gram_rows.gram.mean()) if len(gram_rows) else np.nan,
                     "mean_gram_grad_share": float(gram_rows.grad_share_gram.mean())
                     if "grad_share_gram" in gram_rows and len(gram_rows) else np.nan,
                     "final_drift_vs_pretrained": float(h.drift_teacher_vs_pretrained.dropna().iloc[-1])
                     if "drift_teacher_vs_pretrained" in h and h.drift_teacher_vs_pretrained.notna().any() else np.nan,
                     "anchor_digest": str(a.get("anchor_digest", ""))[:16],
                     "fork_digest": str(a.get("fork_digest", ""))[:16],
                     "encoder_digest": str(a.get("encoder_digest", ""))[:16]})
    summary = pd.DataFrame(rows)
    write_csv(run_dir / "tables" / "ssl_summary.csv", summary, roots)
    if hist:
        write_csv(run_dir / "tables" / "ssl_history.csv", pd.concat(hist, ignore_index=True), roots)
    return summary


def execute_notebook(run_dir: Path, roots: Roots) -> str:
    """Execute the results notebook against this run (plots regenerate from saved tables); return its status.

    .. code-block:: python

        execute_notebook(run_dir, roots)
    """
    if not NOTEBOOK.exists():
        return "notebook missing"
    env = os.environ | {"V4_RUN_DIR": str(run_dir), "CUDA_VISIBLE_DEVICES": "", "MPLBACKEND": "Agg"}
    kernel = os.environ.get("V4_KERNEL", "dinoexplora-newdataset")
    roots.guard(run_dir / "V4_results.executed.ipynb")
    cmd = [str(Path(os.sys.executable).parent / "jupyter"), "nbconvert", "--execute", "--to", "notebook",
           f"--ExecutePreprocessor.kernel_name={kernel}", "--ExecutePreprocessor.timeout=1200",
           f"--output-dir={run_dir}", "--output=V4_results.executed.ipynb", str(NOTEBOOK)]
    done = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
    write_text(run_dir / "logs" / "notebook.log", done.stdout + done.stderr, roots)
    return "executed" if done.returncode == 0 else f"failed (exit {done.returncode}; logs/notebook.log)"


def _overfit_line(runs_dir: Path) -> str:
    """One-line summary of the head overfit check recorded with the M0 evaluation."""
    path = runs_dir / "eval" / "M0" / "eval.json"
    check = json.loads(path.read_text()).get("head_overfit_check") if path.exists() else None
    if not check:
        return "not recorded"
    return (f"loss {check['first_loss']:.3f} -> {check['last_loss']:.3f} over {check['updates']} updates on "
            f"{len(check['frames'])} frames (drop {check['relative_drop']:.2f}, required {check['required_drop']:.2f}"
            f", passed = {check['passed']})")


def write_report(cfg: Mapping[str, Any], run_dir: Path, runs_dir: Path, roots: Roots, decision: Mapping[str, Any],
                 notebook: bool = True) -> Path:
    """Write ``REPORT.md`` and ``decision.json`` (decision first), then execute the notebook.

    .. code-block:: python

        write_report(cfg, run_dir, runs_dir, roots, decision)
    """
    t = {p.stem: pd.read_csv(p, dtype={"budget": str, "panel": str}) for p in (run_dir / "tables").glob("*.csv")}
    con, ranked = t.get("contrasts", pd.DataFrame()), t.get("ranked_contrasts", pd.DataFrame())
    rep, by_alpha = t.get("representation_contrast", pd.DataFrame()), t.get("by_alpha", pd.DataFrame())
    manifest = read_json(run_dir / "run_manifest.json")
    ssl = ssl_summary(runs_dir, run_dir, roots)
    verdict = decision.get("verdict", "incomplete")
    prim, weak = decision.get("primary") or {}, decision.get("weak_recall") or {}
    comps = decision.get("components", {})
    sup = decision.get("supporting", {})
    s4 = _pick(by_alpha, contrast="M1-M0 @21", condition="physical", endpoint="S", alpha=4)
    ovh = _pick(con, contrast="M1-M0 @21", condition="physical", endpoint="ov_high_recall")
    ovh4 = _pick(by_alpha, contrast="M1-M0 @21", condition="physical", endpoint="ov_high_recall", alpha=4)
    helped = [f"{k.split(' ')[0]} ({_ci(v)})" for k, v in comps.items() if k.startswith("M1-M")
              and k != "M1-M0 @7" and v["status"] == "resolved" and v["delta"] > 0]
    hurt = [f"{k.split(' ')[0]} ({_ci(v)})" for k, v in comps.items() if k.startswith("M1-M")
            and k != "M1-M0 @7" and v["status"] == "resolved" and v["delta"] < 0]
    names = {"M1-M2": "patch-projection training", "M1-M3": "Gram anchoring", "M1-M4": "physical views"}
    comp_lines = [f"- {names.get(k.split(' ')[0], k)} ({k}): ΔS = {_ci(v)}, {v['status']}" for k, v in comps.items()
                  if k.split(" ")[0] in names]
    is_check = bool(manifest.get("check"))
    lines = ["# V4 — Does physics-guided DINOv3 adaptation improve Bragg localization?", "",
             (f"Run `{manifest['run_id']}` · profile `{manifest['profile']}` · generated {utc_now()} · code "
             f"`{manifest['git']['revision'][:12]}`{' (dirty tree)' if manifest['git']['dirty'] else ''}"), ""]
    if is_check:
        lines += [("> **SYNTHETIC CHECK RUN.** Every number below comes from the synthetic `--check` fixture with tiny "
                  "budgets. It exercises the code path only and carries no scientific meaning."), ""]
    lines += ["## Decision (exploratory)", "",
              (f"**Verdict for the primary contrast (M1 − M0, 21 labeled families, physical composite): "
              f"{verdict.upper()}.**"), "",
              (f"- ΔS = {_ci(prim)} (paired 95% percentile interval, {decision.get('bootstrap', {}).get('draws', '?')} "
              f"resamples of the {len(decision.get('families', []))} development families). Rule: promising needs "
              f"ΔS ≥ +{cfg['decision']['primary_delta']:.3f}, lower bound > 0 and weak-recall lower bound ≥ "
              f"{cfg['decision']['weak_guard']:+.3f}; useful gain excluded if the upper bound < "
              f"+{cfg['decision']['primary_delta']:.3f}."),
              (f"- Full interval clears +{cfg['decision']['primary_delta']:.3f}: "
              f"{'yes' if decision.get('interval_clears_threshold') else 'no'}. Evidence of harm (whole interval "
              f"below 0): {'YES' if decision.get('harm') else 'no'}."),
              (f"- Weak recall (bottom third by within-frame I_G, 2 px, operating point) Δ = {_ci(weak)}"
              f"{' — weak-reflection harm flagged' if decision.get('weak_harm') else ''}."),
              *comp_lines,
              (f"- Label efficiency: M1 − M0 at seven labeled families ΔS = {_ci(comps.get('M1-M0 @7'))}; "
              f"M1 at seven vs M0 at 21 (remaining gap, descriptive) ΔS = {_ci(comps.get('M1@7 - M0@21'))}."),
              (f"- Supporting benchmarks: ΔIR-AP = {_ci(sup.get('irap'))} (target +{cfg['decision']['irap_support']:.3f}"
              f": {'reached' if sup.get('irap_reaches') else 'not reached'}); offset R² (2+3+4 probe, clean) Δ = "
              f"{_ci(sup.get('offset_r2'))} (target +{cfg['decision']['r2_support']:.2f}: "
              f"{'reached' if sup.get('offset_r2_reaches') else 'not reached'}); conditional offset RMSE relative "
              f"change = {_fmt((sup.get('offset_rmse') or {}).get('relative'))} (target −"
              f"{cfg['decision']['rmse_support']:.0%}: {'reached' if sup.get('offset_rmse_reaches') else 'not reached'})."),
              (f"- 4 mrad: ΔS (physical) = {_ci(s4)}; high-overlap recall Δ = {_ci(ovh)} overall, {_ci(ovh4)} at "
              "4 mrad."),
              ("- All comparisons are exploratory and condition on the chosen seeds and panels. Seven development "
              "families limit generalization; intervals resample families only."), ""]
    lines += ["## Short answer for Iman", "",
              (f"Verdict: **{verdict}**. M1 vs M0 (21 families, physical composite): ΔS {_ci(prim)}. "
              f"Changes that helped (resolved, positive): {', '.join(helped) or 'none resolved'}; resolved harms: "
              f"{', '.join(hurt) or 'none'}. At 4 mrad ΔS {_ci(s4)}; high-overlap recall Δ {_ci(ovh)}. "
              f"Seven-family budget: M1 − M0 ΔS {_ci(comps.get('M1-M0 @7'))}. Main limitation: seven development "
              f"families (wide family-level intervals) and one synthetic-to-simulation domain. Recommendation: "
              f"{RECOMMENDATION.get(verdict, RECOMMENDATION['incomplete'])}"), ""]
    # Question 2 detail
    q2 = con[(con.endpoint.isin(["S", "recall", "precision", "weak_recall", "matched_rmse_px", "strength_mae",
                                 "S_scaled", "S_d1", "S_d4", "S_root4", "mass_ratio"]))] if not con.empty else con
    lines += ["## Question 2 — complete Bragg peak sets", "",
              ("S (δ = 2 px, strengths in the same units, exact maximum-weight partial assignment) per frame, "
              "frame-mean per family and condition, physical composite (defocus signs averaged, then defocus, "
              "astigmatism and convergence ×1.05 equally), equal-weight families. Clean and nominal counted are "
              "shown separately. Secondary: δ = 1 and 4 px, fourth-root strengths, and the frozen training scaling "
              "factor (S_scaled, a separate diagnostic). Operating point: confidence ≥ 0.5, NMS 3 px, refined "
              "positions inside the valid support."), "",
              "### Contrasts (paired family bootstrap)", "",
              _markdown(q2[["contrast", "condition", "endpoint", "a", "b", "delta", "lo", "hi", "resolved"]]
                        if not q2.empty else q2),
              "### Ranked metrics (IR-AP, AP, final recall)", "",
              _markdown(ranked[["contrast", "condition", "endpoint", "a", "b", "delta", "lo", "hi", "resolved"]]
                        if not ranked.empty else ranked),
              "### By nominal angle (M1 − M0 and others)", "",
              _markdown(by_alpha[(by_alpha.endpoint.isin(["S", "ov_high_recall", "weak_recall"]))
                                 & (by_alpha.condition == "physical")][["alpha", "contrast", "endpoint", "delta",
                                                                         "lo", "hi"]]
                        if not by_alpha.empty else by_alpha),
              ("Discordance guide: compare clean vs counted vs physical rows, weak/mid/strong recall, and S vs "
              "S_scaled (intensity calibration) above; a benefit confined to clean frames, strong reflections or "
              "S_scaled only is not a detector improvement."), ""]
    # Question 1 detail
    pm = t.get("probe_metrics", pd.DataFrame())
    if not pm.empty:
        prim_rep = pm[(pm.subset == "A") & (pm.target == "offset_2d") & (pm.feature_set.isin(
            ["b234", "b234_11", "pre", "b11", "position", "pixels", "b234+position", "b234_knn15"]))]
        prim_rep = prim_rep[["encoder", "condition", "feature_set", "r2", "rmse", "baseline_rmse", "n_train",
                             "n_test"]].sort_values(["condition", "feature_set", "encoder"])
        rowcol = pm[(pm.subset == "A") & (pm.target.isin(["off_row", "off_col"])) & (pm.feature_set == "b234")
                    ][["encoder", "condition", "target", "r2", "r2_vs_train_mean", "rmse", "baseline_rmse"]]
        phys = pm[(pm.feature_set.isin(["b234", "b234_11", "position", "pixels", "b234+position", "cls", "mean11",
                                        "mean234", "pixels16"])) & (pm.condition == "clean")
                  & ~pm.target.isin(["off_row", "off_col", "offset_2d"])]
        phys = phys[["encoder", "subset", "target", "feature_set", "r2", "mae", "accuracy"]] if "accuracy" in phys \
            else phys[["encoder", "subset", "target", "feature_set", "r2", "mae"]]
    else:
        prim_rep = rowcol = phys = pd.DataFrame()
    lines += ["## Question 1 — what adaptation changes in the encoder", "",
              ("Primary representation endpoint: within-patch localization from blocks 2+3+4 on patches holding "
              "exactly one of the frame's strongest ceil(10%) A7 centers (conditional analysis; weaker neighbors "
              "retained; half-open pixel support). Ridge on standardized channels, penalty chosen on the three "
              "fixed seven-family training panels as grouped inner folds, refitted on all 21 families; identical "
              "test patches for all encoders. This conditional probe cannot establish full-frame detection."), "",
              "### Offset recovery (2-D RMSE in px; training-mean baseline)", "", _markdown(prim_rep),
              "### Row and column R²", "", _markdown(rowcol),
              "### M1 (seed mean) − M0, family bootstrap", "", _markdown(rep),
              "### Physical targets and controls (clean development rows)", "",
              ("Brightness = mean model input of the patch; integrated disk intensity = measured counts inside the "
              "probe-sized disk; A7 peak height = A7 z; log I_G = potential-derived strength (a proxy). Controls: "
              "detector-position indicators, raw pixels and features + position."), "", _markdown(phys),
              ("Block curves, condition heatmaps (angle, depth bins, clean/counted, strength, kinematic agreement, "
              "overlap), the 4 mrad overlap breakdown, 15-NN recovery, PCA/k-means and the translation check are "
              "in the executed notebook and `tables/`. UMAP: not available in the pinned environment (omitted)."), ""]
    lines += ["## SSL trajectories, Gram influence and integrity", "", _markdown(ssl),
              (f"- Matrix coverage: {decision.get('coverage', {}).get('present_cells')} / "
              f"{decision.get('coverage', {}).get('expected_cells')} cells, complete = "
              f"{decision.get('coverage', {}).get('complete')}."),
              f"- Integrity: {json.dumps(decision.get('integrity', {}))}.",
              f"- Small-batch head overfit on frozen M0 features: {_overfit_line(runs_dir)}.",
              (f"- Excluded frames: {json.dumps(decision.get('excluded_frames', {}))}; excluded references: "
              "`tables/excluded_references.csv`."), "",
              "## Evidence", "",
              ("- `run_manifest.json` (written before scoring), `decision.json`, `tables/*.csv|parquet`, "
              "`checks/`, `benchmark.json`, `PROGRESS.md`, `logs/`, `V4_results.executed.ipynb`."),
              f"- Bulky outputs (checkpoints, encoders, heads, per-frame scores): `{runs_dir}`.",
              ("- Independent recomputation of the primary effect: `independent_check/` (when run by the batch "
              "script)."), ""]
    text = "\n".join(lines)
    write_text(run_dir / "REPORT.md", text, roots)
    write_json(run_dir / "decision.json", {"verdict": verdict, **{k: v for k, v in decision.items() if k != "verdict"},
                                           "recommendation": RECOMMENDATION.get(verdict), "check_run": is_check,
                                           "written_utc": utc_now()}, roots)
    write_json(run_dir / "paths.json", {"run_dir": str(run_dir), "runs_dir": str(runs_dir)}, roots)
    status = execute_notebook(run_dir, roots) if notebook else "skipped"
    log(f"report: REPORT.md and decision.json written; notebook {status}")
    write_json(run_dir / "report_status.json", {"notebook": status, "written_utc": utc_now()}, roots)
    return run_dir / "REPORT.md"
