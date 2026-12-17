"""Independent checker for V3 Stage 3A evidence (run as ``python -I``; never imports ``dinoexplora_pilot``).

It reads only the saved job folder, the sealed freeze r2, the verified Stage 1A, 2A and 2B snapshots the plan pins,
the archived V1 fit history and the executed notebook. Metric and matcher implementations are those of the Stage 1A
and 2A checkers (``v3_check_stage01.py`` and ``v3_check_stage02.py`` beside this file, loaded by path); the selection
rule, the imbalance flags, the strength endpoint, the H0-SA common support and the summary-table accessors are
reimplemented here from the freeze r2 definitions. It:

1. checks the job status, the production checks and fixtures, the step receipts (plan fingerprint and file digests),
   freeze r2 (every sealed digest, the proposal and its heads) and the 1A, 2A and 2B snapshots;
2. H0 parity: V1's start, 20/50-epoch states and batch orders, the archived per-update history; H0's candidates
   equal the 1A candidates and its draws the 1A draws on six conditions; clean AP at both budgets;
3. branch identities (H1/H2 centre = H0 per update and per candidate, H2 offsets = H1), head parameter counts from the
   saved states against the frozen counts, finite fits, an unchanged encoder, the learning curves;
4. the imbalance flags rebuilt from ``task_gradient_audit.csv`` and the gate decision;
5. AP and IR-AP draws rebuilt from the saved candidates (decoded and integer-anchor coordinates, wrong-frame donors,
   mean training maps, H0-SA on the rebuilt common support) at sampled resample rows;
6. the strength endpoint (log-MAE, constant baseline, MAE, relative error, Spearman) rebuilt from the saved matches,
   candidate strengths and references at sampled rows, the Spearman on the literally expanded resample;
7. ``scores.csv``, ``contrasts.csv``, ``content_margins.csv``, ``strength_scores.csv`` and the 4 mrad mechanism rows
   rebuilt from the saved draws; the gates G1-G4, S1-S3 and both selections (H*, H_I) rebuilt by the registered rule;
8. the executed notebook and its Stage 3A figures.

Writes ``<job>/independent_check/{checks.csv,summary.json}``; exit status 0 only if every check passed.

.. code-block:: python

    # python -I verification/v3_check_stage03a.py /abs/reports/v3/stage_03a/job_123 --notebook /abs/.../x.ipynb
"""

import argparse
import importlib.util
import json
import math
import multiprocessing
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr


def _sibling(name: str) -> ModuleType:
    """A checker module next to this file, loaded by path (its independent implementations)."""
    path = Path(__file__).resolve().with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


c2 = _sibling("v3_check_stage02")
c1 = c2.c1
WEIGHTS = c1.WEIGHTS
COMPOSITE = "physical_mean"
THRESHOLD = c2.THRESHOLD
N_DRAWS, CHECK_ROWS = c2.N_DRAWS, c2.CHECK_ROWS
BUDGETS = (20, 50)
SELECTABLE = ("H0", "H1", "H2", "H3c", "H3", "H3m")
COMPLEXITY = {h: i for i, h in enumerate(SELECTABLE)}
FULL_HEADS = ("H0", "H1", "H3c", "H3", "H3m", "IMG")
OFFSET_HEADS = ("H1", "H2", "H3", "H3m", "IMG")
STRENGTH_HOST = {"H2": "H1", "H3": "H3", "H3m": "H3m", "IMG": "IMG"}
LOSSES = {"H0": ("center",), "H1": ("center", "offset"), "H3c": ("center",)}
ALL_LOSSES = ("center", "offset", "strength_pos", "strength_bg")
H3C_INACTIVE = 99
N_CHECKS = 11
TOL = 1e-9
FIGURES = ("3a_candidates", "3a_content_margins", "3a_contrasts", "3a_learning_curves", "3a_grid_offsets",
           "3a_grid_offsets_refined", "3a_strength_calibration")
CTX: dict[str, Any] = {}


def e(budget: int) -> str:
    """``e020`` / ``e050``."""
    return f"e{int(budget):03d}"


def table_lists(path: Path, n: int, columns: Sequence[str]) -> list[np.ndarray]:
    """A saved ``frame_index`` / ``rank`` table split per frame as float64 rows of ``columns``."""
    t = pd.read_parquet(path).sort_values(["frame_index", "rank"], kind="stable")
    return c2.by_index(t, n, columns)


def coords(refined: bool) -> tuple[str, str, str]:
    """Decoded (refined float32) or integer-anchor coordinates of a candidate table."""
    return ("row", "col", "score") if refined else ("anchor_row", "anchor_col", "score")


def mean_lists(path: Path, frames: pd.DataFrame, refined: bool) -> list[np.ndarray]:
    """Mean-training-map candidates assigned to every clean frame by its (angle, depth, effective angle) cell."""
    t = pd.read_parquet(path)
    lists = {(int(a), int(d), float(x)): g.sort_values("rank")[list(coords(refined))].to_numpy(np.float64)
             for (a, d, x), g in t.groupby(["nominal_alpha_mrad", "depth_A", "alpha_eff_mrad"])}
    return [lists[(int(a), int(d), float(x))] for a, d, x in
            zip(frames.nominal_alpha_mrad, frames.depth_A, frames.semiangle_effective_mrad, strict=True)]


def support_2d(alpha: float, shifts: Sequence[tuple[int, int]]) -> np.ndarray:
    """Pixels eligible unshifted and at ``p + (dr, dc)`` (inside the frame) for every non-zero shift."""
    m = c2.eligible(alpha)
    out = m.copy()
    for dr, dc in shifts:
        moved = np.zeros_like(m)
        moved[:m.shape[0] - dr, :m.shape[1] - dc] = m[dr:, dc:]
        out &= moved
    return out


def npz_angles(path: Path) -> dict[str, dict[str, np.ndarray]]:
    """A saved ``angle|metric`` draw file as nested dicts."""
    out: dict[str, dict[str, np.ndarray]] = {}
    with np.load(path) as z:
        for key in z.files:
            a, metric = key.split("|", 1)
            out.setdefault(a, {})[metric] = z[key]
    return out


def worst_of(saved: np.ndarray, rebuilt: np.ndarray, worst: float) -> float:
    """Largest absolute difference so far; a different NaN layout is infinite."""
    if not np.array_equal(np.isfinite(saved), np.isfinite(rebuilt)):
        return math.inf
    both = np.isfinite(saved)
    return max(worst, float(np.max(np.abs(saved[both] - rebuilt[both]))) if both.any() else 0.0)


def paired_low_high(d: np.ndarray) -> tuple[float, float]:
    """95% percentile interval of resample rows 1..N_DRAWS (finite rows only)."""
    low, high, _ = c1.interval(np.asarray(d, np.float64)[1:N_DRAWS + 1])
    return low, high


# ---------------------------------------------------------------------------------------------------------------------
# Workers (forked; read CTX)
# ---------------------------------------------------------------------------------------------------------------------


def light_task(task: Mapping[str, Any]) -> dict[str, Any]:
    """AP and IR-AP of one saved source (all frames and 4 mrad) at the sampled rows against its saved draws."""
    frames = CTX["frames"][task["cond"]]
    n = len(frames)
    refs, strength = CTX["refs"][task["cond"]], CTX["strength"][task["cond"]]
    kind, path = task["kind"], Path(task["path"])
    if kind == "mean":
        found = mean_lists(path, frames, task["refined"])
    elif kind == "table":
        found = table_lists(path, n, ("row", "col", "score"))
    else:
        found = table_lists(path, n, coords(task["refined"]))
        if kind == "wrong":
            found = [found[j] for j in CTX["donor"]]
    if task.get("keep"):
        keep = CTX["sa_keep"]
        refs = [r[k] for r, k in zip(refs, keep, strict=True)]
        strength = [s[k] for s, k in zip(strength, keep, strict=True)]
    fam, angle = frames.family_index.to_numpy(np.int64), frames.nominal_alpha_mrad.to_numpy(np.int64)
    m = CTX["multiplicity"][CHECK_ROWS]
    saved = npz_angles(Path(task["saved"]))
    worst = 0.0
    for a in ("all", "4"):
        idx = np.flatnonzero(np.ones(n, bool) if a == "all" else angle == int(a))
        got = c2.ap_irap([found[i] for i in idx], [refs[i] for i in idx], [strength[i] for i in idx], fam[idx], m)
        for metric, values in got.items():
            worst = worst_of(saved[a][metric][CHECK_ROWS], values, worst)
            if a == "all" and task.get("full"):
                full = CTX["full_metric"][metric]
                folder = Path(task["saved"]).parent
                with np.load(folder / "draws.npz") as z:
                    d = np.r_[z[full], pd.read_csv(folder / "families.csv")[full].to_numpy(np.float64)]
                worst = worst_of(d[CHECK_ROWS], values, worst)
    return {"label": task["label"], "worst": worst}


def strength_task(key: tuple[str, int, str]) -> dict[str, Any]:
    """The strength endpoint of one source rebuilt from the saved op_px2 matches at resample rows 0-3."""
    src, b, cond = key
    frames = CTX["frames"][cond]
    n = len(frames)
    folder = CTX["job"] / "partitions" / STRENGTH_HOST[src] / e(b) / cond
    op = pd.read_parquet(folder / "matches.parquet")
    op = op[op.protocol.astype(str) == "op_px2"]
    t = pd.read_parquet(CTX["job"] / "candidates" / src / e(b) / f"{cond}.parquet",
                        columns=["frame_index", "rank", "strength"]).sort_values(["frame_index", "rank"])
    start = np.r_[0, np.cumsum(np.bincount(t.frame_index.to_numpy(np.int64), minlength=n))[:-1]]
    fi, rank = op.frame_index.to_numpy(np.int64), op["rank"].to_numpy(np.int64)
    pred = t.strength.to_numpy(np.float64)[start[fi] + rank]
    pred = np.where(np.isfinite(pred), pred, 0.0)
    ref = CTX["I_ref"][cond][op.ref.to_numpy(np.int64)]
    fam = frames.family_index.to_numpy(np.int64)[fi]
    s_train, floor = CTX["s_train"], CTX["floor"]
    lp, lr = np.log1p(pred / s_train), np.log1p(ref / s_train)
    rel = ref >= floor
    with np.load(folder / f"strength_{src}.npz") as z:
        saved = {k: z[k] for k in z.files}
    worst = 0.0
    for row in (0, 1, 2, 3):
        w = CTX["multiplicity"][row][fam]

        def mean(v: np.ndarray, sel: np.ndarray | None = None, w: np.ndarray = w) -> float:
            keep = np.ones(len(v), bool) if sel is None else sel
            return float(np.sum(w[keep] * v[keep]) / np.sum(w[keep])) if np.sum(w[keep]) > 0 else math.nan

        got = {"log_mae": mean(np.abs(lp - lr)), "baseline_log_mae": mean(np.abs(np.log1p(1.0) - lr)),
               "mae_I": mean(np.abs(pred - ref)),
               "relative_error": mean(np.abs(pred - ref) / np.where(rel, ref, 1.0), rel)}
        got["log_mae_improvement"] = got["baseline_log_mae"] - got["log_mae"]
        reps = np.rint(w).astype(np.int64)
        x, y = np.repeat(pred, reps), np.repeat(ref, reps)
        got["spearman"] = float(spearmanr(x, y).statistic) if len(x) > 1 and np.ptp(x) > 0 and np.ptp(y) > 0 \
            else math.nan
        for k, v in got.items():
            worst = worst_of(np.array([saved[k][row]]), np.array([v]), worst)
    return {"key": key, "worst": worst, "matched": len(pred)}


def guarded(task: Any) -> dict[str, Any]:
    """Run one worker task; an exception is an infinite difference with its message (the checker never stops)."""
    fn, arg = task
    try:
        return fn(arg) | {"error": ""}
    except Exception as error:  # noqa: BLE001 - recorded as a FAIL row
        name = arg["label"] if isinstance(arg, Mapping) else arg
        return {"label": name, "key": name, "worst": math.inf, "matched": -1,
                "error": f"{type(error).__name__}: {error}"}


# ---------------------------------------------------------------------------------------------------------------------
# Saved-draw accessors (registered definitions)
# ---------------------------------------------------------------------------------------------------------------------


class Draws:
    """Every saved draw of a 3A job: full partitions (+ family rows), their angle strata, the light tasks and the
    strength draws; composites weight the four optics inside every draw."""

    def __init__(self, job: Path, conditions: Sequence[str], valid: Sequence[str]) -> None:
        self.full: dict[tuple[str, int, str], dict[str, np.ndarray]] = {}
        self.flight: dict[tuple[str, int, str], dict[str, dict[str, np.ndarray]]] = {}
        self.strength: dict[tuple[str, int, str], dict[str, np.ndarray]] = {}
        self.extras: dict[tuple[str, int, str], dict[str, Any]] = {}
        self.median: dict[tuple[str, int, str], float] = {}
        for h in FULL_HEADS:
            if h not in valid:
                continue
            for b in BUDGETS:
                for c in conditions:
                    folder = job / "partitions" / h / e(b) / c
                    fam = pd.read_csv(folder / "families.csv")
                    with np.load(folder / "draws.npz") as z:
                        self.full[(h, b, c)] = {k: np.r_[z[k], fam[k].to_numpy(np.float64)] for k in z.files}
                    self.flight[(h, b, c)] = npz_angles(folder / "light.npz")
                    self.extras[(h, b, c)] = json.loads((folder / "extras.json").read_text())
                    for src in self.extras[(h, b, c)]["strength"]:
                        with np.load(folder / f"strength_{src}.npz") as z:
                            self.strength[(src, b, c)] = {k: z[k] for k in z.files}
                    loc = pd.read_csv(folder / "localization.csv")
                    r = loc[(loc["kind"] == "matched_error") & (loc.protocol == "op_px2") & (loc.unit == "px")]
                    self.median[(h, b, c)] = float(r["median"].iloc[0])
        self.light = {p.stem: npz_angles(p) for p in sorted((job / "scoring").glob("*.npz"))}

    @staticmethod
    def _mix(get: Callable[[str], np.ndarray], cond: str) -> np.ndarray:
        return sum(w * get(c) for c, w in WEIGHTS.items()) if cond == COMPOSITE else get(cond)

    def decoded(self, h: str, b: int, cond: str, metric: str) -> np.ndarray:
        """Full-partition draws (H2's decoded candidates are H1's)."""
        h = "H1" if h == "H2" else h
        return self._mix(lambda c: self.full[(h, b, c)][metric], cond)

    def decoded_light(self, h: str, b: int, cond: str, a: str, metric: str) -> np.ndarray:
        """Light metrics of the decoded candidates by angle."""
        h = "H1" if h == "H2" else h
        return self._mix(lambda c: self.flight[(h, b, c)][a][metric], cond)

    def anchor(self, h: str, b: int, cond: str, a: str, metric: str) -> np.ndarray:
        """Light metrics at integer anchors (H1/H2 have H0's centre maps; H0 and H3c decode anchors only)."""
        if h in ("H0", "H1", "H2", "H3c"):
            src = "H3c" if h == "H3c" else "H0"
            return self._mix(lambda c: self.flight[(src, b, c)][a][metric], cond)
        return self._mix(lambda c: self.light[f"own__{h}__{e(b)}__anchor__{c}"][a][metric], cond)

    def strength_of(self, src: str, b: int, cond: str, metric: str) -> np.ndarray:
        """Strength-endpoint draws of one source."""
        return self._mix(lambda c: self.strength[(src, b, c)][metric], cond)

    def median_px(self, h: str, b: int, cond: str) -> float:
        """Median matched error (decoded op_px2); the composite weights the per-condition medians."""
        h = "H1" if h == "H2" else h
        if cond == COMPOSITE:
            return float(sum(w * self.median[(h, b, c)] for c, w in WEIGHTS.items()))
        return self.median[(h, b, cond)]

    def margin_sources(self, h: str, b: int, mode: str, a: str, metric: str
                       ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Own, wrong-frame and mean-map draws on clean frames."""
        if mode == "anchor":
            src, own = ("H0" if h in ("H1", "H2") else h), self.anchor(h, b, "clean", a, metric)
        else:
            src, own = ("H1" if h == "H2" else h), self.decoded_light(h, b, "clean", a, metric)
        return (own, self.light[f"wrong__{src}__{e(b)}__{mode}__clean"][a][metric],
                self.light[f"mean__{src}__{e(b)}__{mode}__clean"][a][metric])


def select(cands: Sequence[Mapping[str, Any]], irap: Mapping[str, np.ndarray], window: float
           ) -> dict[str, Any]:
    """The registered H* rule: top composite IR-AP among passing candidates, the paired tie set, the rp25 window,
    then the lowest complexity and the shorter budget; ``None`` without a passing candidate."""
    passing = [c for c in cands if all(c["gates"].values())]
    if not passing:
        return {"selected": None, "tie_set": [], "passing": []}
    order = sorted(passing, key=lambda c: (-c["irap"], c["complexity"], c["budget"]))
    top = order[0]
    tie = [top]
    for c in order[1:]:
        low, high = paired_low_high(irap[top["id"]] - irap[c["id"]])
        if low <= 0 <= high:
            tie.append(c)
    rp = [c["rp25"] if np.isfinite(c["rp25"]) else -math.inf for c in tie]
    best = max(rp)
    kept = tie if best == -math.inf else [c for c, v in zip(tie, rp, strict=True) if v >= best - window]
    win = min(kept, key=lambda c: (c["complexity"], c["budget"]))
    return {"selected": win["id"], "tie_set": [c["id"] for c in tie], "passing": [c["id"] for c in passing]}


# ---------------------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    """Run every check on one Stage 3A job folder."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("job", type=Path, help="absolute reports/v3/stage_03a/job_<id>")
    parser.add_argument("--notebook", type=Path, default=None, help="executed master notebook")
    parser.add_argument("--workers", type=int, default=8, help="forked worker processes")
    args = parser.parse_args(argv)
    started = time.time()
    job = args.job.resolve()
    out = job / "independent_check"
    out.mkdir(exist_ok=True)
    report = c1.Report()
    report.add("production package not imported", "dinoexplora_pilot" not in sys.modules, "absent", "absent"
               if "dinoexplora_pilot" not in sys.modules else "imported")

    plan = json.loads((job / "plan.json").read_text())
    st = plan["settings"]
    conditions, heads = list(st["conditions"]), list(st["heads"])
    stage = json.loads((job / "stage.json").read_text())
    report.add("job engineering status", stage["engineering"] == "PASS", "PASS", stage["engineering"])
    prod = pd.read_csv(job / "checks.csv")
    report.add("production checks", bool((prod.status == "PASS").all()) and len(prod) == N_CHECKS,
               f"{N_CHECKS}/{N_CHECKS} PASS",
               f"{int((prod.status == 'PASS').sum())}/{len(prod)}; failing {prod[prod.status != 'PASS'].id.tolist()}")
    fixtures = pd.read_csv(job / "fixtures.csv")
    cpu = ~fixtures.group.isin(["metrics", "stage03a_gpu"])
    gpu = fixtures.group == "stage03a_gpu"
    report.add("production fixtures", bool((fixtures.status == "PASS").all()) and int(cpu.sum()) >= 51
               and int(gpu.sum()) >= 1 and bool((fixtures.group == "decoder").any()),
               "all PASS (>= 51 CPU 3A fixtures, the GPU audit side effects, decoder group)",
               f"{int((fixtures.status == 'PASS').sum())}/{len(fixtures)}; CPU {int(cpu.sum())}, GPU {int(gpu.sum())}")
    fits = {h: json.loads((job / "heads" / h / "fit.json").read_text()) for h in heads}
    valid = [h for h in heads if fits[h].get("valid")]

    def receipts() -> tuple[bool, str, str]:
        identity = c1.plan_identity(plan)
        steps = {p.stem: json.loads(p.read_text()) for p in sorted((job / "receipts").glob("*.json"))}
        need = {"inputs", "gate", "dev_loss", "predict", "light", *[f"fit_{h}" for h in heads],
                *[f"full__{h}__{e(b)}__{c}" for h in FULL_HEADS if h in valid for b in BUDGETS for c in conditions]}
        bad = sorted(need - set(steps))
        n = 0
        for name, r in steps.items():
            if r["plan_sha256"] != identity:
                bad.append(f"{name}: plan")
            for rel, digest in r["files"].items():
                n += 1
                if c1.sha256(job / rel) != digest:
                    bad.append(rel)
        return not bad, "every registered step receipt on this plan; every listed digest matches", \
            f"{len(steps)} receipts, {n} files, problems {bad[:4]}"

    report.guard("step receipts", receipts)

    # Freeze r2 and the verified snapshots.
    fz = st["freeze"]
    fzdir = Path(fz["folder"])
    proposal = json.loads((fzdir / "readout_proposal.json").read_text())
    frozen = {h["id"]: h.get("parameters") for h in proposal["stage_3a"]["heads"]}

    def freeze() -> tuple[bool, str, str]:
        bad = []
        if c1.sha256(fzdir / "SHA256SUMS") != fz["sha256sums_sha256"]:
            bad.append("SHA256SUMS")
        sums = c2.snapshot_sums(fzdir)
        bad += [r for r, d in sums.items() if c1.sha256(fzdir / r) != d]
        if sums.get("readout_proposal.json") != fz["proposal_sha256"]:
            bad.append("proposal digest")
        if (proposal["revision"], proposal["stage"]) != ("r2", "2C"):
            bad.append(f"revision {proposal['revision']} stage {proposal['stage']}")
        if [h for h in frozen if h != "H0-SA"] != heads:
            bad.append(f"heads {list(frozen)}")
        return not bad, "freeze r2 as pinned (every sealed digest); proposal r2 with the registered heads", \
            f"{len(sums)} sealed files; problems {bad[:4]}"

    report.guard("freeze r2", freeze)
    a2, b2 = Path(st["stage02a"]["snapshot"]), Path(st["stage02b"]["snapshot"])
    plan_2a = json.loads((a2 / "plan.json").read_text())
    snap = Path(plan_2a["settings"]["base"]["snapshot"])

    def pins() -> tuple[bool, str, str]:
        bad = []
        for root, digest in ((a2, st["stage02a"]["sha256sums_sha256"]), (b2, st["stage02b"]["sha256sums_sha256"]),
                             (snap, plan_2a["settings"]["base"]["sha256sums_sha256"])):
            if c1.sha256(root / "SHA256SUMS") != digest:
                bad.append(f"{root.name} SHA256SUMS")
        for root, rels in ((a2, ["visibility.parquet", "plan.json"]), (b2, [st["stage02b"]["train_offsets"]]),
                           (snap, [*[f"evidence/references/{c}.parquet" for c in conditions],
                                   *[f"evidence/original/{c}/{k}.parquet" for c in conditions
                                     for k in ("candidates", "frames")],
                                   *[f"partitions/original/{c}/{k}" for c in conditions
                                     for k in ("draws.npz", "families.csv")]])):
            sums = c2.snapshot_sums(root)
            bad += [r for r in rels if r not in sums or c1.sha256(root / r) != sums[r]]
        return not bad, "1A, 2A and 2B snapshots and their used files as pinned", f"problems {bad[:4]}"

    report.guard("pinned snapshots", pins)

    # Context: frames, references, weights, donors (the 2B checker's derivations).
    plan_1a = json.loads((snap / "plan.json").read_text())
    with np.load(Path(plan_1a["source"]["reports"]) / "family_weights.npz") as fw:
        weights = fw["weights"].astype(np.float64)
    m_all = np.vstack([weights, np.eye(7)])
    frames = {c: pd.read_parquet(snap / "evidence" / "original" / c / "frames.parquet") for c in conditions}
    clean = frames["clean"]
    n = len(clean)
    der = pd.read_csv(Path(plan_2a["settings"]["v2_exports"]["template"]["snapshot"]) / "derangement.csv")
    donor_family = der[der.split == "validation"].set_index("family_id").donor_family_id.to_dict()
    cell = {(r.family_id, r.nominal_alpha_mrad, r.depth_A): i for i, r in enumerate(clean.itertuples())}
    donor = np.array([cell[(donor_family[r.family_id], r.nominal_alpha_mrad, r.depth_A)] for r in clean.itertuples()])
    c2.CTX["snap"] = snap
    ref_tables = {c: c2.references(c) for c in conditions}
    split = {c: np.searchsorted(t.frame_index.to_numpy(), np.arange(n + 1)) for c, t in ref_tables.items()}
    refs = {c: [t[["row", "col"]].to_numpy(np.float64)[s[i]:s[i + 1]] for i in range(n)]
            for (c, t), s in zip(ref_tables.items(), split.values(), strict=True)}
    strength = {c: [t.I_ref.to_numpy(np.float64)[s[i]:s[i + 1]] for i in range(n)]
                for (c, t), s in zip(ref_tables.items(), split.values(), strict=True)}
    shifts = [(int(r), int(c)) for r, c in st["h0_sa"]["shifts"] if (int(r), int(c)) != (0, 0)]
    alphas = clean.semiangle_effective_mrad.to_numpy(np.float64)
    supports = {a: support_2d(a, shifts) for a in sorted(set(alphas.tolist()))}
    sa_keep = [supports[alphas[i]][tuple(np.clip(np.rint(r).astype(np.int64), 0, 255).T)]
               for i, r in enumerate(refs["clean"])]
    inp = json.loads((job / "inputs.json").read_text())
    CTX.update({"job": job, "frames": frames, "refs": refs, "strength": strength, "donor": donor,
                "multiplicity": m_all, "sa_keep": sa_keep, "s_train": float(inp["s_train"]),
                "floor": float(inp["I_ref_floor"]),
                "I_ref": {c: t.I_ref.to_numpy(np.float64) for c, t in ref_tables.items()},
                "full_metric": {"ap_px2": "ap_px2", "irap_px2": "irap_px2__frame_balanced__linear"}})

    def inputs() -> tuple[bool, str, str]:
        cache = inp["cache"]
        worst = max(float(r["max_abs_diff"]) for r in cache)
        # Frozen fixture on real data: perfect offsets on 3 training frames (one per angle) reach every reference.
        real = inp["perfect_offsets_real"]
        real_ok = len(real) == 3 and len({r["frame"] for r in real}) == 3 and all(
            r["max_error_px"] <= 1e-6 and r["float32_storage"] and r["references_reached"] == r["references"]
            for r in real)
        ok = all(r["ok"] for r in cache) and worst <= float(st["feature_cache"]["max_abs_diff"]) and \
            inp["S_mismatch_train"] == 0 and inp["S_mismatch_development"] == 0 and inp["s_train"] > 0 and real_ok
        return ok, ("training tokens = V2 cache (<= 1e-4); S = V1's positive set; s_train > 0; perfect offsets "
                    "on 3 real training frames (<= 1e-6 px, float32, every reference reached)"), \
            (f"cache max |diff| {worst:.1e}; S mismatch {inp['S_mismatch_train']}/{inp['S_mismatch_development']}; " \
            f"s_train {inp['s_train']:.4f}; real-frame offsets max {max(r['max_error_px'] for r in real):.1e} px, "
            f"reached {sum(r['references_reached'] for r in real)}/{sum(r['references'] for r in real)}")

    report.guard("training inputs", inputs)

    # ----- H0 parity and identities ----------------------------------------------------------------------------
    anchors = st["h0_parity"]
    hist = {h: pd.read_csv(job / "heads" / h / "history.csv") for h in ("H0", "H1", "H2")}

    def parity() -> tuple[bool, str, str]:
        bad = []
        h0 = hist["H0"]
        if fits["H0"]["initial_center"] != anchors["initial_state"]:
            bad.append("start")
        for b in BUDGETS:
            a = anchors[e(b)]
            k = int(a["updates"])
            if h0.center_sha256.iloc[k - 1] != a["head_state"]:
                bad.append(f"{e(b)} state")
            if c1.plan_identity(h0.batch_sha256.iloc[:k].tolist()) != a["batch_order"]:
                bad.append(f"{e(b)} batch order")
        arch = pd.read_csv(anchors["fit_history"])
        for col, mine in (("batch_sha256", "batch_sha256"), ("state_sha256", "center_sha256"), ("loss", "loss"),
                          ("eligible_pixels", "eligible_pixels"), ("grad_norm", "grad_norm")):
            if len(arch) != len(h0) or not (arch[col].to_numpy() == h0[mine].to_numpy()).all():
                bad.append(f"history {col}")
        return not bad, "V1 start; e020/e050 states and batch orders; the archived per-update history", \
            f"{len(h0)} updates; problems {bad or 'none'}"

    report.guard("H0 fit parity with V1", parity)

    def h0_vs_1a() -> tuple[bool, str, str]:
        bad, worst = [], 0.0
        for c in conditions:
            ids = frames[c].logical_id.astype(str).tolist()
            old = c2.per_frame(snap / "evidence" / "original" / c / "candidates.parquet", ids)
            new = table_lists(job / "candidates" / "H0" / "e050" / f"{c}.parquet", n, coords(False))
            if not all(np.array_equal(x, y) for x, y in zip(old, new, strict=True)):
                bad.append(f"{c} candidates")
            src, mine = snap / "partitions" / "original" / c, job / "partitions" / "H0" / "e050" / c
            with np.load(src / "draws.npz") as z1, np.load(mine / "draws.npz") as z3:
                if set(z1.files) != set(z3.files):
                    bad.append(f"{c} draw keys")
                for k in z1.files:
                    worst = worst_of(z1[k], z3[k], worst)
            f1, f3 = pd.read_csv(src / "families.csv"), pd.read_csv(mine / "families.csv")
            num = f1.select_dtypes("number").columns
            if not np.array_equal(f1[num].to_numpy(), f3[num].to_numpy(), equal_nan=True):
                bad.append(f"{c} families")
        for b in BUDGETS:
            with np.load(job / "partitions" / "H0" / e(b) / "clean" / "draws.npz") as z:
                ap = float(z["ap_px2"][0])
            if abs(ap - float(anchors[e(b)]["clean_ap"])) > float(anchors["ap_tolerance"]):
                bad.append(f"{e(b)} clean AP {ap}")
        return not bad and worst <= 1e-12, ("H0 e050 candidates and draws equal 1A on six conditions; clean AP at " \
            "20/50 epochs within 1e-9"), f"max |draw diff| {worst:.1e}; problems {bad[:4] or 'none'}"

    report.guard("H0 equals Stage 1A", h0_vs_1a)

    def identities() -> tuple[bool, str, str]:
        bad = []
        for h in ("H1", "H2"):
            if not (hist[h].center_sha256 == hist["H0"].center_sha256).all():
                bad.append(f"{h} centre history")
        if not (hist["H2"].offset_sha256 == hist["H1"].offset_sha256).all():
            bad.append("H2 offset history")
        for b in BUDGETS:
            for c in conditions:
                t = {h: pd.read_parquet(job / "candidates" / h / e(b) / f"{c}.parquet").sort_values(
                    ["frame_index", "rank"]).reset_index(drop=True) for h in ("H0", "H1", "H2")}
                cols = ["frame_index", "rank", "anchor_row", "anchor_col", "score"]
                for h in ("H1", "H2"):
                    if not t[h][cols].equals(t["H0"][cols]):
                        bad.append(f"{h} {e(b)} {c} anchors")
                if not t["H2"][["row", "col"]].equals(t["H1"][["row", "col"]]):
                    bad.append(f"H2 {e(b)} {c} offsets")
        starts = {fits[h].get("initial_state") for h in ("H3c", "H3", "H3m")}
        if len(starts) != 1:
            bad.append("FCN starts")
        ct = pd.read_csv(job / "contrasts.csv")
        h2 = ct[ct.contrast == "H2 - H1"]
        if len(h2) == 0 or not bool((h2[["estimate", "low_95", "high_95"]].abs().fillna(0) == 0).all().all()):
            bad.append("H2 - H1 not identically 0")
        return not bad, ("H1/H2 centre = H0 (every update, every candidate), H2 offsets = H1, one FCN start, " \
            "H2 - H1 = 0"), f"problems {bad[:4] or 'none'}"

    report.guard("branch identities", identities)

    def fits_check() -> tuple[bool, str, str]:
        import torch

        bad = []
        hf = pd.read_csv(job / "head_fits.csv")
        audit = pd.read_csv(job / "head_parameter_audit.csv")
        for h in heads:
            r = fits[h]
            if h in ("H0", "H1", "H2") and not r.get("valid"):
                bad.append(f"{h} invalid")
            if not r.get("valid"):
                continue
            sd = torch.load(job / "heads" / h / "epoch_050.pt", map_location="cpu", weights_only=True)
            rows = audit[audit["head"] == h]
            shapes = all(tuple(sd[p].shape) == tuple(int(x) for x in str(s).split("x"))
                         for p, s in zip(rows.parameter, rows["shape"], strict=True))
            total = int(sum(sd[p].numel() for p in rows.parameter))
            if not shapes or total != int(frozen[h]):
                bad.append(f"{h} parameters {total}")
            states = [job / "heads" / h / f"epoch_{k:03d}.pt" for k in range(1, 51)]
            if r["updates"] != 1250 or not r["finite"] or not all(p.exists() for p in states):
                bad.append(f"{h} fit incomplete")
            if r["encoder_before"] != r["encoder_after"] or not r["encoder_before"].get("ok"):
                bad.append(f"{h} encoder")
        h3c = hf[hf["head"] == "H3c"]
        if "H3c" in valid and (int(h3c.active_parameters.iloc[0]) != int(frozen["H3c"]) - H3C_INACTIVE
                               or not all(fits["H3c"]["unused_rows_unchanged"].values())):
            bad.append("H3c inactive rows")
        return not bad, ("linear heads valid; saved states match the frozen parameter counts; 50 states, 1,250 " \
            "finite updates; encoder unchanged; H3c's 99 unused rows unchanged"), \
            f"valid {valid}; problems {bad[:4] or 'none'}"

    report.guard("head fits", fits_check)

    def curves() -> tuple[bool, str, str]:
        lc = pd.read_csv(job / "learning_curves.csv")
        bad = []
        for h in valid:
            comps = LOSSES.get(h, ALL_LOSSES)
            for split in ("development_clean", "train_mean_of_updates"):
                for c in comps:
                    g = lc[(lc["head"] == h) & (lc.split == split) & (lc.component == c)]
                    if sorted(g.epoch.astype(int)) != list(range(1, 51)) or not np.isfinite(g.loss).all():
                        bad.append(f"{h} {split} {c}")
        return not bad, "development and training losses of every component, epochs 1-50, finite", \
            f"problems {bad[:4] or 'none'}"

    report.guard("learning curves", curves)

    # ----- Imbalance gate ----------------------------------------------------------------------------------------
    gate = json.loads((job / "imbalance_gate.json").read_text())

    def gradient() -> tuple[bool, str, str]:
        ga = st["gradient_audit"]
        audit = pd.read_csv(job / "task_gradient_audit.csv", keep_default_na=False, na_values=[""])
        audit["other"] = audit["other"].astype(object).fillna("")
        late = [int(u) for u in ga["milestones"] if int(u) >= int(ga["from_update"])]
        first, last = int(ga["milestones"][0]), int(ga["milestones"][-1])
        rebuilt = {}
        for h in sorted(set(audit["head"])):
            a = audit[audit["head"] == h]
            comp = a[a.other == ""]
            values = np.r_[comp.loss.to_numpy(np.float64), comp.norm.to_numpy(np.float64),
                           a[a.other != ""]["dot"].to_numpy(np.float64)]
            rebuilt[(h, "", "nonfinite")] = not bool(np.isfinite(values).all())
            body = comp[(comp.batch == "mean") & (comp.group == "body")]
            for c in sorted(set(body.component) - {"center"}):
                g = body[body.component == c].set_index("update")
                ratio = [float(g.ratio_to_center.get(u, math.nan)) for u in late]
                stuck = float(g.loss.get(last, math.nan)) >= float(ga["inactive_loss_ratio"]) * \
                    float(g.loss.get(first, math.nan))
                rebuilt[(h, c, "high")] = bool(ratio) and all(v > float(ga["high_ratio"]) for v in ratio)
                rebuilt[(h, c, "low")] = bool(ratio) and all(v < float(ga["low_ratio"]) for v in ratio) and stuck
        saved = {(f["head"], f["component"], f["flag"]): bool(f["raised"]) for f in gate["flags"]}
        severe = [k for k, v in rebuilt.items() if v and k[2] in ("high", "low") and k[0] in ("H3", "H3m", "IMG")]
        decision = "PROCEED" if not severe else ("PROCEED_APPROVED" if gate.get("approval") else "HOLD")
        ok = saved == rebuilt and decision == gate["decision"] and decision != "HOLD"
        return ok, "every flag rebuilt from the audit table; the gate decision follows the registered rule", \
            (f"{len(rebuilt)} flags ({sum(rebuilt.values())} raised); severe {severe or 'none'}; decision " \
            f"{gate['decision']} (rebuilt {decision})")

    report.guard("imbalance gate", gradient)

    # ----- Metric rebuilds from the saved candidates (workers) ---------------------------------------------------
    tasks: list[dict[str, Any]] = []
    for h, b, c in [(h, 50, "clean") for h in FULL_HEADS] + [("H3", 20, "alpha105_E"), ("H3m", 50, "astig_D"),
                                                            ("H1", 20, "nominal_counted")]:
        if h in valid:
            tasks.append({"label": f"decoded {h}/{e(b)} {c}", "cond": c, "kind": "own", "refined": h in OFFSET_HEADS,
                          "path": job / "candidates" / h / e(b) / f"{c}.parquet", "full": True,
                          "saved": job / "partitions" / h / e(b) / c / "light.npz"})
    for h in ("H3", "H3m", "IMG", "H3c"):
        if h not in valid:
            continue
        b = 50
        if h in OFFSET_HEADS:
            tasks.append({"label": f"anchor {h}/{e(b)} defocus_m_C", "cond": "defocus_m_C", "kind": "own",
                          "refined": False, "path": job / "candidates" / h / e(b) / "defocus_m_C.parquet",
                          "saved": job / "scoring" / f"own__{h}__{e(b)}__anchor__defocus_m_C.npz"})
        modes = ("anchor", "refined") if h in OFFSET_HEADS else ("anchor",)
        for mode in modes:
            tasks.append({"label": f"wrong {h}/{e(b)} {mode}", "cond": "clean", "kind": "wrong",
                          "refined": mode == "refined", "path": job / "candidates" / h / e(b) / "clean.parquet",
                          "saved": job / "scoring" / f"wrong__{h}__{e(b)}__{mode}__clean.npz"})
            tasks.append({"label": f"mean {h}/{e(b)} {mode}", "cond": "clean", "kind": "mean",
                          "refined": mode == "refined", "path": job / "candidates" / h / e(b) / "mean_map.parquet",
                          "saved": job / "scoring" / f"mean__{h}__{e(b)}__{mode}__clean.npz"})
    tasks.append({"label": "wrong H0/e020 anchor", "cond": "clean", "kind": "wrong", "refined": False,
                  "path": job / "candidates" / "H0" / "e020" / "clean.parquet",
                  "saved": job / "scoring" / "wrong__H0__e020__anchor__clean.npz"})
    for name, label in (("avg", "sa__H0-SA__e050__avg__clean"), ("base", "sa__H0__e050__base__clean")):
        tasks.append({"label": f"H0-SA {name}", "cond": "clean", "kind": "table", "refined": False, "keep": True,
                      "path": job / "candidates" / "H0-SA" / f"{name}.parquet", "saved": job / "scoring" /
                      f"{label}.npz"})
    strength_keys = [(src, 50, "clean") for src in STRENGTH_HOST if src in valid] + \
        [(src, 20, "astig_D") for src in ("H2", "H3") if src in valid]
    context = multiprocessing.get_context("fork")
    with context.Pool(max(1, min(args.workers, len(tasks)))) as pool:
        light_results = pool.map(guarded, [(light_task, t) for t in tasks], chunksize=1)
        strength_results = pool.map(guarded, [(strength_task, k) for k in strength_keys], chunksize=1)

    bad = [r["label"] for r in light_results if not r["worst"] <= TOL]
    worst = max(r["worst"] for r in light_results)
    errors = [r["error"] for r in light_results if r["error"]]
    report.add("AP / IR-AP rebuilt from the saved candidates", not bad,
               f"{len(tasks)} sources (decoded, anchors, wrong frame, mean map, H0-SA) within {TOL:g}",
               f"max |diff| {worst:.1e}; failing {bad[:4] or 'none'}; errors {errors[:2] or 'none'}")
    bad = [f"{r['key']} {r['error']}".strip() for r in strength_results if not r["worst"] <= TOL]
    report.add("strength endpoint rebuilt from the saved matches", not bad and len(strength_results) > 0,
               f"{len(strength_keys)} sources at rows 0-3 within {TOL:g} (Spearman on the expanded resample)",
               f"max |diff| {max([r['worst'] for r in strength_results] or [math.nan]):.1e}; matches "
               f"{[r['matched'] for r in strength_results]}; failing {bad[:4] or 'none'}")

    # ----- Summary tables and selection from the saved draws ----------------------------------------------------
    ev = Draws(job, conditions, valid)

    def table(name: str, rebuilt: Callable[[Any], np.ndarray], keys: Sequence[str],
              rows: Callable[[pd.DataFrame], pd.DataFrame] = lambda t: t) -> tuple[bool, str, str]:
        saved = rows(pd.read_csv(job / name, dtype={"angle": str}))
        bad, worst = c2.compare_rows(saved, lambda r: c2.summary_of(rebuilt(r)), keys)
        return bad == 0 and len(saved) > 0, f"every row rebuilt from the saved draws ({', '.join(keys)})", \
            f"{len(saved)} rows; {bad} differ; max |diff| {worst:.1e}"

    keys5 = ("estimate", "low_95", "high_95", "defined_draws", "families_positive")

    def score_draws(r: Any) -> np.ndarray:
        if r.mode == "anchor":
            return ev.anchor(r.head, int(r.budget), r.condition, r.angle, r.metric)
        if r.angle == "all":
            return ev.decoded(r.head, int(r.budget), r.condition, r.metric)
        return ev.decoded_light(r.head, int(r.budget), r.condition, r.angle, r.metric)

    report.guard("scores.csv rebuilt", lambda: table("scores.csv", score_draws, keys5[:4]))

    def contrast_draws(r: Any) -> np.ndarray:
        if r.contrast.endswith(" - H0/e050"):
            h, ep = r.contrast.split(" - ")[0].split("/")
            return ev.decoded(h, int(ep[1:]), r.condition, r.metric) - ev.decoded("H0", 50, r.condition, r.metric)
        if r.contrast == "H0-SA - H0":
            return ev.light["sa__H0-SA__e050__avg__clean"][r.angle][r.metric] - \
                ev.light["sa__H0__e050__base__clean"][r.angle][r.metric]
        a, b = r.contrast.split(" - ")
        b_ = int(r.budget)
        if r.mode == "anchor":
            return ev.anchor(a, b_, r.condition, r.angle, r.metric) - ev.anchor(b, b_, r.condition, r.angle, r.metric)
        if r.angle == "all":
            return ev.decoded(a, b_, r.condition, r.metric) - ev.decoded(b, b_, r.condition, r.metric)
        return ev.decoded_light(a, b_, r.condition, r.angle, r.metric) - \
            ev.decoded_light(b, b_, r.condition, r.angle, r.metric)

    report.guard("contrasts.csv rebuilt", lambda: table("contrasts.csv", contrast_draws, keys5))

    def margin_draws(r: Any) -> np.ndarray:
        own, wrong, mean = ev.margin_sources(r.head, int(r.budget), r.mode, r.angle, r.metric)
        other = {"wrong_frame": wrong, "mean_map": mean, "max": np.fmax(wrong, mean)}[r.control]
        return own - other

    report.guard("content_margins.csv rebuilt", lambda: table("content_margins.csv", margin_draws, keys5))
    report.guard("strength_scores.csv rebuilt", lambda: table(
        "strength_scores.csv", lambda r: ev.strength_of(r.head, int(r.budget), r.condition, r.metric), keys5,
        lambda t: t[t["kind"] == "draws"]))

    def m4(h: str, b: int) -> np.ndarray:
        own, wrong, mean = ev.margin_sources(h, b, "anchor", "4", "irap_px2")
        return own - np.fmax(wrong, mean)

    def mechanism_draws(r: Any) -> np.ndarray:
        h, b, q = r.head, int(r.budget), r.quantity
        if q == "content_margin_irap_4mrad_clean_anchor":
            return m4(h, b)
        if q == "content_margin_4mrad_minus_H0_same_budget":
            return m4(h, b) - m4("H0", b)
        if q == "content_margin_4mrad_minus_H0_e050":
            return m4(h, b) - m4("H0", 50)
        if q == "irap_4mrad_clean_anchor_minus_H0_same_budget":
            return ev.anchor(h, b, "clean", "4", "irap_px2") - ev.anchor("H0", b, "clean", "4", "irap_px2")
        if q.startswith("H0-SA_minus_H0_"):
            metric, a = q.removeprefix("H0-SA_minus_H0_").removesuffix("_common_support").rsplit("_", 1)
            return ev.light["sa__H0-SA__e050__avg__clean"][a][metric] - \
                ev.light["sa__H0__e050__base__clean"][a][metric]
        return ev.decoded(h, b, COMPOSITE, q.removesuffix("__composite_decoded"))

    mech_rows = ("content_margin_irap_4mrad_clean_anchor", "content_margin_4mrad_minus_H0_same_budget",
                 "content_margin_4mrad_minus_H0_e050", "irap_4mrad_clean_anchor_minus_H0_same_budget")
    report.guard("4 mrad mechanism rows rebuilt", lambda: table(
        "mechanism.csv", mechanism_draws, keys5,
        lambda t: t[t.quantity.isin(mech_rows) | t.quantity.str.endswith("__composite_decoded")
                    | t.quantity.str.startswith("H0-SA_minus_H0_")]))

    selection = json.loads((job / "head_selection.json").read_text())

    def selections() -> tuple[bool, str, str]:
        sel = st["selection"]
        engineering = bool((prod[prod.id != "V3-03A-selection"].status == "PASS").all())
        maps = pd.read_csv(job / "prediction_audit.csv")
        nonfinite = maps[["nonfinite_center", "nonfinite_offset", "nonfinite_strength"]].sum(axis=1)
        finite = {(h, int(b)): bool((g == 0).all()) for (h, b), g in nonfinite.groupby([maps["head"], maps.budget])}
        h0_median = ev.median_px("H0", 50, COMPOSITE)
        cands, irap = [], {}
        for h in sel["candidates"]:
            for b in BUDGETS:
                cid = f"{h}/{e(b)}"
                if h not in valid:
                    cands.append({"id": cid, "complexity": COMPLEXITY[h], "budget": b, "irap": math.nan,
                                  "rp25": math.nan, "gates": dict.fromkeys(("G1", "G2", "G3", "G4"), False)})
                    continue
                own, wrong, mean = ev.margin_sources(h, b, "anchor", "all", "irap_px2")
                margin = c2.summary_of(own - np.fmax(wrong, mean))
                ap_low, _ = paired_low_high(ev.decoded(h, b, COMPOSITE, "ap_px2")
                                            - ev.decoded("H0", 50, COMPOSITE, "ap_px2"))
                gates = {"G1": engineering and finite[(h, b)] and h not in gate["nonfinite_heads"],
                         "G2": margin["low_95"] > 0 and margin["families_positive"] >= int(sel["content_families_min"]),
                         "G3": ap_low > float(sel["ap_noninferiority"]),
                         "G4": ev.median_px(h, b, COMPOSITE) <= h0_median}
                irap[cid] = ev.decoded(h, b, COMPOSITE, sel["primary"])
                c = {"id": cid, "head": h, "complexity": COMPLEXITY[h], "budget": b, "gates": gates,
                     "irap": float(irap[cid][0]), "rp25": float(ev.decoded(h, b, COMPOSITE, sel["tie_break"])[0])}
                if h in st["strength"]["heads"]:
                    imp_low, _ = paired_low_high(ev.strength_of(h, b, COMPOSITE, "log_mae_improvement"))
                    rho_low, _ = paired_low_high(ev.strength_of(h, b, COMPOSITE, "spearman"))
                    host = STRENGTH_HOST[h]
                    s3 = sum(w * ev.extras[(host, b, cc)]["strength"][h]["point"]["tp_minus_fp"]
                             for cc, w in WEIGHTS.items())
                    c["strength_gates"] = {"S1": imp_low > 0, "S2": rho_low > 0, "S3": s3 > 0}
                cands.append(c)
        saved = {c["id"]: c for c in selection["candidates"]}
        bad = [c["id"] for c in cands if saved[c["id"]]["gates"] != c["gates"]
               or saved[c["id"]].get("strength_gates") != c.get("strength_gates")]
        det = select(cands, irap, float(sel["tie_break_window"]))
        want = det["selected"] or "H0/e050"
        got = selection["detector"]
        if got["selected"] != want or got["fallback"] != (det["selected"] is None) or \
                (det["selected"] and sorted(got["tie_set"]) != sorted(det["tie_set"])):
            bad.append(f"H* {got['selected']} vs {want}")
        detector_ok = [c for c in cands if "strength_gates" in c and all(c["gates"].values())]
        both = [c for c in detector_ok if all(c["strength_gates"].values())]
        status = "PROVISIONAL" if both else "LIMITED" if detector_ok else "NOT_ESTABLISHED"
        h_i = select(both, irap, float(sel["tie_break_window"]))["selected"] if both else None
        stg = selection["strength"]
        if stg["status"] != status or stg.get("selected") != h_i:
            bad.append(f"H_I {stg.get('selected')} {stg['status']} vs {h_i} {status}")
        return not bad and len(cands) == 12, "G1-G4, S1-S3, H* and H_I rebuilt by the registered rule", \
            f"H* {want}; H_I {h_i} ({status}); problems {bad[:4] or 'none'}"

    report.guard("gates and selections rebuilt", selections)
    decision = json.loads((job / "decision.json").read_text())
    report.add("decision record", decision["scientific_decision"] == "PENDING"
               and decision["detector"] == selection["detector"]["selected"]
               and decision["strength"] == selection["strength"].get("selected"),
               "PENDING until agent verification; H* and H_I as selected",
               f"{decision['scientific_decision']}; H* {decision['detector']}; H_I {decision['strength']}")
    if args.notebook is not None:
        report.guard("executed notebook", lambda: c1.notebook_check(args.notebook))
        text = args.notebook.read_text()
        report.add("notebook rendered from this job", str(job) in text, f"outputs name {job}",
                   "named" if str(job) in text else "not named")
        missing = [f for f in FIGURES if not (job / "figures" / f"{f}.png").exists()]
        report.add("Stage 3A figures exported", not missing, f"{len(FIGURES)} figures", f"missing {missing}")
    report.add("production package still not imported", "dinoexplora_pilot" not in sys.modules, "absent",
               "absent" if "dinoexplora_pilot" not in sys.modules else "imported")
    checks = pd.DataFrame(report.rows)
    checks.to_csv(out / "checks.csv", index=False)
    ok = bool((checks.status == "PASS").all())
    (out / "summary.json").write_text(json.dumps({
        "status": "PASS" if ok else "FAIL", "job": str(job), "checks": len(checks),
        "failed": checks[checks.status != "PASS"].check.tolist(), "seconds": round(time.time() - started, 1),
        "python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__}, indent=2) + "\n")
    print(f"independent check {'PASS' if ok else 'FAIL'} in {time.time() - started:.0f} s", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
