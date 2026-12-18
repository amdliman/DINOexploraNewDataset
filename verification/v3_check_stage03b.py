"""Independent checker for V3 Stage 3B evidence (run as ``python -I``; never imports ``dinoexplora_pilot``).

It reads only the saved job folder, the verified Stage 1A, 2A and 3A snapshots the plan pins, the V2 archive of the
five encoders and their H0 fits, the V3.4 amendment and the executed notebook. Metric, matcher and strength
implementations are those of the Stage 1A, 2A and 3A checkers (``v3_check_stage01.py``, ``v3_check_stage02.py`` and
``v3_check_stage03a.py`` beside this file, loaded by path); the seed pairing, the Stage 1 reading, the reuse rules, the
overlap strata and the summary-table accessors are reimplemented here from the amendment and master Section 9.1. It:

1. checks the job status, the production checks and fixtures, every step receipt (job and per encoder: plan
   fingerprint and file digests), the amendment, the 1A/2A/3A snapshots and every reused file, the V2 archive pins;
2. H0 parity per SSL encoder: V1's start, the registered batch orders, the archived 50-epoch state and the whole
   archived per-update history; its H0 e050 candidates and draws equal its Stage 1A evidence on six conditions;
3. branch identities (H1/H2 centre = H0 per update and per candidate, H2 offsets = H1), complete finite fits, every
   encoder digest equal to the archive and frozen at every recorded point;
4. AP and IR-AP rebuilt from the saved candidates (decoded, wrong frame, mean map) of every SSL encoder at sampled
   resample rows, and the H2 strength endpoint from the saved matches;
5. the reuse rules: the original's controls equal Stage 3A, the rescored 3A partitions, the decode masks (A7 mask
   rebuilt here), and hence IMG comparability;
6. ``scores``, ``encoder_contrasts``, ``head_contrasts``, ``interaction_contrasts``, ``img_gaps``,
   ``content_margins``, ``strength_scores``, ``strength_contrasts``, ``strength_gates``, the 4 mrad mechanism rows and
   ``recall_by_stratum`` rebuilt from the saved draws, matches and Stage 2A tags; every Stage 1 reading rebuilt by rule;
7. the executed notebook and its Stage 3B figures.

Writes ``<job>/independent_check/{checks.csv,summary.json}``; exit status 0 only if every check passed.

.. code-block:: python

    # python -I verification/v3_check_stage03b.py /abs/reports/v3/stage_03b/job_123 --notebook /abs/.../x.ipynb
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
from scipy.spatial import cKDTree


def _sibling(name: str) -> ModuleType:
    """A checker module next to this file, loaded by path (its independent implementations)."""
    path = Path(__file__).resolve().with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


c3a = _sibling("v3_check_stage03a")
c2, c1 = c3a.c2, c3a.c1
WEIGHTS = c1.WEIGHTS
COMPOSITE = "physical_mean"
N_DRAWS, CHECK_ROWS = c2.N_DRAWS, c2.CHECK_ROWS
TOL = 1e-9
MODELS = ("original", "early_physical_s0_u500", "early_physical_s1_u500", "early_poisson_only_s0_u500",
          "early_poisson_only_s1_u500")
SSL = MODELS[1:]
SEEDS = (0, 1)
FULL = (("H0", 20), ("H0", 50), ("H1", 20))
FIT_EPOCHS = {"H0": 50, "H1": 20, "H2": 20}
CONTROLS = tuple((kind, h, b, mode) for h, b, mode in (("H0", 20, "anchor"), ("H0", 50, "anchor"),
                                                        ("H1", 20, "refined")) for kind in ("wrong", "mean"))
ENCODER_CONTRASTS = {"physical - original": ("physical", "original"),
                     "poisson_only - original": ("poisson_only", "original"),
                     "physical - poisson_only": ("physical", "poisson_only")}
HEAD_CONTRASTS = {"H1/e020 - H0/e020": (("H1", 20), ("H0", 20)), "H1/e020 - H0/e050": (("H1", 20), ("H0", 50))}
TAGS = ("evidence", "mixed", "low_evidence")
FIXTURE_GROUPS = {"pairing", "reading", "interaction", "naming", "reuse"}
SAME_AS_3A = ("frames", "order_sha256", "s_train", "pos_weight", "S_pixels", "B_pixels", "S_mismatch_train",
              "S_mismatch_development", "references_train", "I_ref_floor")
N_CHECKS = 10
FIGURES = ("3b_scores", "3b_encoder_contrasts", "3b_angles_H1_e020", "3b_angles_H0_e020", "3b_head_effects",
           "3b_img_gaps", "3b_strength", "3b_strength_calibration", "3b_margins", "3b_overlays_clean",
           "3b_overlays_astig_D")


def e(budget: int) -> str:
    """``e020`` / ``e050``."""
    return f"e{int(budget):03d}"


def parse_det(d: str) -> tuple[str, int]:
    """``H1/e020`` -> ``("H1", 20)``."""
    h, b = d.split("/")
    return h, int(b[1:])


def members(arm: str) -> list[str]:
    """The encoders of one arm in seed order (the original repeats once per seed)."""
    return ["original"] * len(SEEDS) if arm == "original" else [f"early_{arm}_s{s}_u500" for s in SEEDS]


def seed_pair(left: Sequence[np.ndarray], right: Sequence[np.ndarray]) -> tuple[np.ndarray, list[float]]:
    """Per-seed differences averaged inside every draw row, and each seed's point difference."""
    diffs = [np.asarray(a, np.float64) - np.asarray(b, np.float64) for a, b in zip(left, right, strict=True)]
    return np.mean(diffs, axis=0), [float(d[0]) for d in diffs]


def with_seeds(d: np.ndarray, seeds: Sequence[float]) -> dict[str, Any]:
    """Summary of a paired draw vector plus its seed points (absent seeds are NaN)."""
    s = list(seeds) + [math.nan] * (2 - len(seeds))
    return c2.summary_of(d) | {"seed0": s[0], "seed1": s[1]}


def low_of(d: np.ndarray) -> float:
    """Lower 95% bound over resample rows 1..N_DRAWS."""
    return c1.interval(np.asarray(d, np.float64)[1:N_DRAWS + 1])[0]


def label(row: Mapping[str, Any], delta: float) -> str:
    """Master 9.1 step 2 on one paired contrast."""
    if row["estimate"] >= delta and all(s > 0 for s in row["seeds"]) and row["low_95"] > 0:
        return "MEETS_PLANNING_GAIN"
    return "BELOW_PLANNING_GAIN" if row["high_95"] < delta else "UNDETERMINED"


def reading(c: Mapping[str, Mapping[str, Any]], rules: Mapping[str, Any]) -> dict[str, Any]:
    """The Stage 1 hierarchy for one locked detector (registered rule, reimplemented)."""
    delta = float(rules["planning_delta"])
    p = label(c["primary"], delta)
    guards = c["ap"]["low_95"] > float(rules["ap_guard"]) and c["weakest"]["low_95"] > float(rules["weakest_guard"])
    ir = c["intensity_recall"]
    recall = ir["estimate"] >= float(rules["intensity_recall_planning"]) and ir["low_95"] > 0
    out = "NO_MEANINGFUL_GAIN" if p == "BELOW_PLANNING_GAIN" else \
        "ADVANCE" if p == "MEETS_PLANNING_GAIN" and guards and recall else "INCONCLUSIVE"

    def supported(r: Mapping[str, Any]) -> bool:
        return all(s > 0 for s in r["seeds"]) and r["low_95"] > 0

    return {"reading": out, "primary": p, "adaptation_supported": supported(c["poisson"]),
            "physical_specific_supported": supported(c["physical_poisson"])}


def separation(refs: np.ndarray, edges: Sequence[float]) -> np.ndarray:
    """Nearest-reference separation bin labels of one frame (``none`` for a lone reference)."""
    if len(refs) < 2:
        return np.array(["none"] * len(refs), dtype=object)
    d = cKDTree(refs).query(refs, k=2)[0][:, 1]
    k = np.clip(np.searchsorted(edges, d, side="right") - 1, 0, len(edges) - 2)
    return np.array([f"{edges[i]:g}-{edges[i + 1]:g}" for i in k], dtype=object)


def worst_of(a: np.ndarray, b: np.ndarray, worst: float = 0.0) -> float:
    """Largest absolute difference so far; a different shape or NaN layout is infinite."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    if a.shape != b.shape:
        return math.inf
    return c3a.worst_of(a, b, worst)


# ---------------------------------------------------------------------------------------------------------------------
# Workers (forked; the 3A checker's implementations read its CTX)
# ---------------------------------------------------------------------------------------------------------------------


def run_task(task: Mapping[str, Any]) -> dict[str, Any]:
    """One light (AP / IR-AP) or strength rebuild; an exception is an infinite difference with its message."""
    try:
        if task["fn"] == "strength":
            c3a.CTX["job"] = Path(task["root"])
            r = c3a.strength_task((task["src"], int(task["budget"]), task["cond"]))
        else:
            r = c3a.light_task(task)
        return {"label": task["label"], "worst": r["worst"], "matched": r.get("matched", 0), "error": ""}
    except Exception as error:  # noqa: BLE001 - recorded as a FAIL row
        return {"label": task["label"], "worst": math.inf, "matched": -1, "error": f"{type(error).__name__}: {error}"}


# ---------------------------------------------------------------------------------------------------------------------
# Saved-draw accessors (registered definitions)
# ---------------------------------------------------------------------------------------------------------------------


class Ev:
    """One encoder's saved draws: H0/e050 full metrics from Stage 1A, the rest from its partitions (3A snapshot for
    the original, this job for the SSL encoders); controls from this job; composites weight the four optics."""

    def __init__(self, root: Path, snap1: Path | None, model: str, conditions: Sequence[str],
                 pairs: Sequence[tuple[str, int]], scoring: Path | None) -> None:
        self.full: dict[tuple[str, int, str], dict[str, np.ndarray]] = {}
        self.flight: dict[tuple[str, int, str], dict[str, dict[str, np.ndarray]]] = {}
        self.strength: dict[tuple[str, int, str], dict[str, np.ndarray]] = {}
        self.extras: dict[tuple[str, int, str], dict[str, Any]] = {}
        for h, b in pairs:
            for c in conditions:
                folder = root / "partitions" / h / e(b) / c
                src = snap1 / "partitions" / model / c if (h, b) == ("H0", 50) and snap1 is not None else folder
                fam = pd.read_csv(src / "families.csv")
                with np.load(src / "draws.npz") as z:
                    self.full[(h, b, c)] = {k: np.r_[z[k], fam[k].to_numpy(np.float64)] for k in z.files}
                self.flight[(h, b, c)] = c3a.npz_angles(folder / "light.npz")
                self.extras[(h, b, c)] = json.loads((folder / "extras.json").read_text())
                for s in self.extras[(h, b, c)].get("strength", {}):
                    with np.load(folder / f"strength_{s}.npz") as z:
                        self.strength[(s, b, c)] = {k: z[k] for k in z.files}
        self.light = {p.stem: c3a.npz_angles(p) for p in sorted(scoring.glob("*.npz"))} if scoring else {}

    @staticmethod
    def _mix(get: Callable[[str], np.ndarray], cond: str) -> np.ndarray:
        return sum(w * get(c) for c, w in WEIGHTS.items()) if cond == COMPOSITE else get(cond)

    def value(self, h: str, b: int, cond: str, angle: str, metric: str) -> np.ndarray:
        """Full metrics over all angles, light key metrics of one angle (H2's detections are H1's)."""
        h = "H1" if h == "H2" else h
        if angle == "all":
            return self._mix(lambda c: self.full[(h, b, c)][metric], cond)
        return self._mix(lambda c: self.flight[(h, b, c)][angle][metric], cond)

    def strength_of(self, cond: str, metric: str) -> np.ndarray:
        """H2/e020 strength-endpoint draws."""
        return self._mix(lambda c: self.strength[("H2", 20, c)][metric], cond)

    def margin_sources(self, h: str, b: int, mode: str, a: str, metric: str
                       ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Own (H0 anchors or H1 refined), wrong-frame and mean-map draws on the clean frames."""
        own = self.flight[(h, b, "clean")][a][metric]
        return (own, self.light[f"wrong__{h}__{e(b)}__{mode}__clean"][a][metric],
                self.light[f"mean__{h}__{e(b)}__{mode}__clean"][a][metric])

    def m4(self, h: str, b: int, mode: str) -> np.ndarray:
        """The 4 mrad clean content margin (IR-AP; own minus the larger control)."""
        own, wrong, mean = self.margin_sources(h, b, mode, "4", "irap_px2")
        return own - np.fmax(wrong, mean)


def table_check(job: Path, name: str, rebuilt: Callable[[Any], dict[str, Any]], keys: Sequence[str],
                rows: Callable[[pd.DataFrame], pd.DataFrame] = lambda t: t) -> tuple[bool, str, str]:
    """Every selected row of a saved table against its rebuilt summary."""
    saved = rows(pd.read_csv(job / name, dtype={"angle": str}))
    for col in ("comparison", "unit", "stratum"):
        if col in saved:
            saved[col] = saved[col].fillna("")
    bad, worst = c2.compare_rows(saved, rebuilt, keys)
    return bad == 0 and len(saved) > 0, f"every row rebuilt from the saved evidence ({', '.join(keys)})", \
        f"{len(saved)} rows; {bad} differ; max |diff| {worst:.1e}"


# ---------------------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    """Run every check on one Stage 3B job folder."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("job", type=Path, help="absolute reports/v3/stage_03b/job_<id>")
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
    st, st3a = plan["settings"], plan["stage03a_settings"]
    rules = st["decision"]
    conditions = list(st3a["conditions"])
    identity = c1.plan_identity(plan)
    stage = json.loads((job / "stage.json").read_text())
    report.add("job engineering status", stage["engineering"] == "PASS", "PASS", stage["engineering"])
    prod = pd.read_csv(job / "checks.csv")
    report.add("production checks", bool((prod.status == "PASS").all()) and len(prod) == N_CHECKS,
               f"{N_CHECKS}/{N_CHECKS} PASS",
               f"{int((prod.status == 'PASS').sum())}/{len(prod)}; failing {prod[prod.status != 'PASS'].id.tolist()}")
    fixtures = pd.read_csv(job / "fixtures.csv")
    groups = set(fixtures.group)
    report.add("production fixtures", bool((fixtures.status == "PASS").all()) and FIXTURE_GROUPS <= groups
               and any(g.startswith("3a_") for g in groups) and "metrics" in groups,
               "all PASS (3B groups, the CPU 3A fixtures, the Stage 1 metric fixtures)",
               f"{int((fixtures.status == 'PASS').sum())}/{len(fixtures)}; groups {sorted(groups)}")
    report.add("registered matrix", plan["models"] == list(MODELS) and plan["matrix"]["detectors"]
               == ["H0/e020", "H0/e050", "H1/e020"] and plan["matrix"]["strength"] == "H2/e020"
               and plan["matrix"]["img"] == ["IMG/e020", "IMG/e050"],
               "five Stage 1A encoders; H0/e020, H0/e050, H1/e020; H2/e020; IMG/e020, IMG/e050",
               f"{plan['models']}; {plan['matrix']}")

    roots = {m: job / "encoders" / m for m in MODELS}

    def receipts() -> tuple[bool, str, str]:
        need = {job: {"inputs", "reuse_rescoring"}, roots["original"]: {"light"}}
        for m in SSL:
            need[roots[m]] = {"fit_H0", "fit_H1", "fit_H2", "predict", "light",
                              *[f"full__{h}__{e(b)}__{c}" for h, b in FULL for c in conditions]}
        bad, n_r, n_f = [], 0, 0
        for root, names in need.items():
            steps = {p.stem: json.loads(p.read_text()) for p in sorted((root / "receipts").glob("*.json"))}
            bad += [f"{root.name}/{x}" for x in sorted(names - set(steps))]
            for name, r in steps.items():
                n_r += 1
                if r["plan_sha256"] != identity:
                    bad.append(f"{root.name}/{name}: plan")
                for rel, digest in r["files"].items():
                    n_f += 1
                    if c1.sha256(root / rel) != digest:
                        bad.append(f"{root.name}/{rel}")
        return not bad, "every registered receipt (job, five encoders) on this plan; every listed digest matches", \
            f"{n_r} receipts, {n_f} files, problems {bad[:4] or 'none'}"

    report.guard("step receipts", receipts)

    # ----- Pins: amendment, 3A / 2A / 1A snapshots, V2 archive --------------------------------------------------
    a3 = st["stage03a"]
    snap3 = Path(a3["snapshot"])
    sums3 = c2.snapshot_sums(snap3)
    a2 = Path(st3a["stage02a"]["snapshot"])
    plan_2a = json.loads((a2 / "plan.json").read_text())
    snap1 = Path(plan_2a["settings"]["base"]["snapshot"])
    sums1 = c2.snapshot_sums(snap1)
    plan_1a = json.loads((snap1 / "plan.json").read_text())
    v2 = Path(plan_1a["source"]["reports"])
    encoders_json = json.loads((v2 / "encoders.json").read_text())

    def pins() -> tuple[bool, str, str]:
        bad = []
        am = st["amendment"]
        if c1.sha256(Path(am["path"])) != am["sha256"]:
            bad.append("amendment")
        for root, digest in ((snap3, a3["sha256sums_sha256"]), (a2, st3a["stage02a"]["sha256sums_sha256"]),
                             (snap1, plan_2a["settings"]["base"]["sha256sums_sha256"])):
            if c1.sha256(root / "SHA256SUMS") != digest:
                bad.append(f"{root.name} SHA256SUMS")
        sel = json.loads((snap3 / "head_selection.json").read_text())
        if (sel["detector"]["selected"], sel["strength"].get("selected")) != (a3["detector"], a3["strength"]):
            bad.append("locked selections")
        if c1.sha256(snap3 / "head_selection.json") != sums3["head_selection.json"]:
            bad.append("head_selection.json digest")
        # Every reused 3A file (the original's partitions, candidates and controls; IMG) as sealed.
        prefixes = tuple(f"partitions/{d}/" for d in ("H0/e020", "H0/e050", "H1/e020", "IMG/e020", "IMG/e050")) + \
            tuple(f"candidates/{h}/" for h in ("H0", "H1", "H2", "IMG")) + ("scoring/",)
        used3 = [r for r in sums3 if r.startswith(prefixes)]
        bad += [r for r in used3 if c1.sha256(snap3 / r) != sums3[r]][:3]
        used1 = [f"{k}/{m}/{c}/{f}" for m in MODELS for c in conditions
                 for k, f in (("partitions", "draws.npz"), ("partitions", "families.csv"),
                              ("evidence", "candidates.parquet"))]
        used1 += [f"evidence/references/{c}.parquet" for c in conditions]
        bad += [r for r in used1 if r not in sums1 or c1.sha256(snap1 / r) != sums1[r]][:3]
        src = st["source"]
        if c1.sha256(v2 / "encoders.json") != src["encoders_json_sha256"] or \
                c1.sha256(v2 / "plan.json") != src["plan_json_sha256"]:
            bad.append("V2 encoders/plan")
        for m in MODELS:
            folder = v2 / "evaluation" / m
            if c1.sha256(folder / "fit.json") != st["models"][m]["fit_sha256"] or \
                    c1.sha256(folder / "fit_history.csv") != st["models"][m]["history_sha256"]:
                bad.append(f"V2 {m} fit")
        return not bad, ("amendment; 3A, 2A and 1A snapshots and every reused file as sealed; locked H*/H_I; V2 "
                         "encoders, plan and the five archived H0 fits"), \
            f"{len(used3)} 3A files, {len(used1)} 1A files; problems {bad[:4] or 'none'}"

    report.guard("pinned evidence", pins)

    # ----- Context (the 3A checker's derivations) ---------------------------------------------------------------
    with np.load(v2 / "family_weights.npz") as fw:
        weights = fw["weights"].astype(np.float64)
    m_all = np.vstack([weights, np.eye(7)])
    frames = {c: pd.read_parquet(snap1 / "evidence" / "original" / c / "frames.parquet") for c in conditions}
    clean = frames["clean"]
    n = len(clean)
    der = pd.read_csv(Path(plan_2a["settings"]["v2_exports"]["template"]["snapshot"]) / "derangement.csv")
    donor_family = der[der.split == "validation"].set_index("family_id").donor_family_id.to_dict()
    cell = {(r.family_id, r.nominal_alpha_mrad, r.depth_A): i for i, r in enumerate(clean.itertuples())}
    donor = np.array([cell[(donor_family[r.family_id], r.nominal_alpha_mrad, r.depth_A)] for r in clean.itertuples()])
    c2.CTX["snap"] = snap1
    ref_tables = {c: c2.references(c) for c in conditions}
    split = {c: np.searchsorted(t.frame_index.to_numpy(), np.arange(n + 1)) for c, t in ref_tables.items()}
    refs = {c: [t[["row", "col"]].to_numpy(np.float64)[s[i]:s[i + 1]] for i in range(n)]
            for (c, t), s in zip(ref_tables.items(), split.values(), strict=True)}
    strength = {c: [t.I_ref.to_numpy(np.float64)[s[i]:s[i + 1]] for i in range(n)]
                for (c, t), s in zip(ref_tables.items(), split.values(), strict=True)}
    inp = json.loads((job / "inputs.json").read_text())
    c3a.CTX.update({"job": job, "frames": frames, "refs": refs, "strength": strength, "donor": donor,
                    "multiplicity": m_all, "s_train": float(inp["s_train"]), "floor": float(inp["I_ref_floor"]),
                    "I_ref": {c: t.I_ref.to_numpy(np.float64) for c, t in ref_tables.items()},
                    "full_metric": {"ap_px2": "ap_px2", "irap_px2": "irap_px2__frame_balanced__linear"}})

    def inputs() -> tuple[bool, str, str]:
        mine = json.loads((snap3 / "inputs.json").read_text())
        diff = [k for k in SAME_AS_3A if inp.get(k) != mine.get(k)]
        worst = max(float(r["max_abs_diff"]) for r in inp["cache"])
        ok = not diff and all(inp["same_as_3a"].values()) and all(r["ok"] for r in inp["cache"]) and \
            worst <= float(st3a["feature_cache"]["max_abs_diff"])
        return ok, "training frames, targets and constants equal 3A's sealed inputs.json; original tokens = V2 cache", \
            (f"differing fields {diff or 'none'}; production same_as_3a {sum(inp['same_as_3a'].values())}/"
             f"{len(inp['same_as_3a'])}; cache max |diff| {worst:.1e}")

    report.guard("training inputs equal Stage 3A", inputs)

    # ----- Parity, identities, fits, encoders --------------------------------------------------------------------
    anchors = st3a["h0_parity"]
    try:
        fits = {m: {h: json.loads((roots[m] / "heads" / h / "fit.json").read_text()) for h in FIT_EPOCHS}
                for m in SSL}
        hist = {m: {h: pd.read_csv(roots[m] / "heads" / h / "history.csv") for h in FIT_EPOCHS} for m in SSL}
    except OSError as error:
        # The dependent checks then fail on their own; the checker never stops early.
        fits, hist = {}, {}
        report.add("fit records readable", False, "every SSL fit.json and history.csv", f"{error}")

    def parity() -> tuple[bool, str, str]:
        bad = []
        for m in SSL:
            h0 = hist[m]["H0"]
            if fits[m]["H0"]["initial_center"] != anchors["initial_state"]:
                bad.append(f"{m} start")
            for b in (20, 50):
                a = anchors[e(b)]
                if c1.plan_identity(h0.batch_sha256.iloc[:int(a["updates"])].tolist()) != a["batch_order"]:
                    bad.append(f"{m} {e(b)} batch order")
            folder = v2 / "evaluation" / m
            if h0.center_sha256.iloc[-1] != json.loads((folder / "fit.json").read_text())["head_state"]:
                bad.append(f"{m} e050 state")
            arch = pd.read_csv(folder / "fit_history.csv")
            for col, mine in (("batch_sha256", "batch_sha256"), ("state_sha256", "center_sha256"), ("loss", "loss"),
                              ("eligible_pixels", "eligible_pixels"), ("grad_norm", "grad_norm")):
                if len(arch) != len(h0) or not (arch[col].to_numpy() == h0[mine].to_numpy()).all():
                    bad.append(f"{m} history {col}")
        return not bad, "per SSL encoder: V1 start, e020/e050 batch orders, archived e050 state and per-update history", \
            f"{len(SSL)} encoders; problems {bad[:4] or 'none'}"

    report.guard("H0 parity with the archived fits", parity)

    def h0_vs_1a() -> tuple[bool, str, str]:
        bad, worst = [], 0.0
        for m in SSL:
            for c in conditions:
                ids = frames[c].logical_id.astype(str).tolist()
                old = c2.per_frame(snap1 / "evidence" / m / c / "candidates.parquet", ids)
                new = c3a.table_lists(roots[m] / "candidates" / "H0" / "e050" / f"{c}.parquet", n,
                                      ("anchor_row", "anchor_col", "score"))
                if not all(np.array_equal(x, y) for x, y in zip(old, new, strict=True)):
                    bad.append(f"{m} {c} candidates")
                src, mine = snap1 / "partitions" / m / c, roots[m] / "partitions" / "H0" / "e050" / c
                with np.load(src / "draws.npz") as z1, np.load(mine / "draws.npz") as z3:
                    if set(z1.files) != set(z3.files):
                        bad.append(f"{m} {c} draw keys")
                    for k in z1.files:
                        worst = worst_of(z1[k], z3[k], worst)
                f1, f3 = pd.read_csv(src / "families.csv"), pd.read_csv(mine / "families.csv")
                num = f1.select_dtypes("number").columns
                if not np.array_equal(f1[num].to_numpy(), f3[num].to_numpy(), equal_nan=True):
                    bad.append(f"{m} {c} families")
        return not bad and worst <= 1e-12, ("SSL H0 e050 candidates and draws equal their Stage 1A evidence (six "
                                            "conditions)"), f"max |draw diff| {worst:.1e}; problems {bad[:4] or 'none'}"

    report.guard("H0 e050 equals Stage 1A", h0_vs_1a)

    def identities() -> tuple[bool, str, str]:
        bad = []
        for m in SSL:
            k = len(hist[m]["H1"])
            for h in ("H1", "H2"):
                if len(hist[m][h]) != k or not (hist[m][h].center_sha256.to_numpy()
                                                == hist[m]["H0"].center_sha256.iloc[:k].to_numpy()).all():
                    bad.append(f"{m} {h} centre history")
            if not (hist[m]["H2"].offset_sha256 == hist[m]["H1"].offset_sha256).all():
                bad.append(f"{m} H2 offset history")
            for c in conditions:
                t = {h: pd.read_parquet(roots[m] / "candidates" / h / "e020" / f"{c}.parquet").sort_values(
                    ["frame_index", "rank"]).reset_index(drop=True) for h in ("H0", "H1", "H2")}
                cols = ["frame_index", "rank", "anchor_row", "anchor_col", "score"]
                for h in ("H1", "H2"):
                    if not t[h][cols].equals(t["H0"][cols]):
                        bad.append(f"{m} {h} {c} anchors")
                if not t["H2"][["row", "col"]].equals(t["H1"][["row", "col"]]):
                    bad.append(f"{m} H2 {c} offsets")
        return not bad, "per SSL encoder: H1/H2 centre = H0 (every update, every candidate), H2 offsets = H1", \
            f"problems {bad[:4] or 'none'}"

    report.guard("branch identities", identities)

    def fits_check() -> tuple[bool, str, str]:
        bad = []
        states = 0
        for m in SSL:
            want = encoders_json[m]["state"]
            pred = json.loads((roots[m] / "receipts" / "predict.json").read_text())["record"]
            recs = [fits[m][h][k] for h in FIT_EPOCHS for k in ("encoder_before", "encoder_after")]
            recs += [pred["encoder_before"], pred["encoder_after"]]
            states += len(recs)
            if not all(r["state_sha256"] == want and r["frozen_eval"] for r in recs):
                bad.append(f"{m} encoder")
            for h, epochs in FIT_EPOCHS.items():
                r = fits[m][h]
                if r["updates"] != 25 * epochs or not r["finite"] or len(hist[m][h]) != 25 * epochs:
                    bad.append(f"{m} {h} incomplete")
                if r["batch_order"]["20"] != anchors["e020"]["batch_order"]:
                    bad.append(f"{m} {h} batch order")
        orig = inp["encoder"]
        if orig["state_sha256"] != encoders_json["original"]["state"] or not orig["frozen_eval"]:
            bad.append("original encoder")
        return not bad, ("H0 1,250 and H1/H2 500 finite updates on the registered order; every encoder digest equals "
                         "the V2 archive and is frozen at every recorded point"), \
            f"{states + 1} encoder states; problems {bad[:4] or 'none'}"

    report.guard("fits and frozen encoders", fits_check)

    # ----- Metric rebuilds from the saved candidates (workers) ---------------------------------------------------
    tasks: list[dict[str, Any]] = []
    for k, m in enumerate(SSL):
        r = roots[m]
        for h, b, c in (("H1", 20, conditions[k % 6]), ("H0", 20, conditions[(k + 3) % 6])):
            tasks.append({"fn": "light", "label": f"{m} decoded {h}/{e(b)} {c}", "cond": c, "kind": "own",
                          "refined": h == "H1", "path": r / "candidates" / h / e(b) / f"{c}.parquet", "full": True,
                          "saved": r / "partitions" / h / e(b) / c / "light.npz"})
        b_mean = 50 if k % 2 == 0 else 20
        for kind, h, b, mode in (("wrong", "H1", 20, "refined"), ("mean", "H0", b_mean, "anchor"),
                                 ("mean", "H1", 20, "refined"), ("wrong", "H0", 50, "anchor")):
            path = r / "candidates" / h / e(b) / ("clean.parquet" if kind == "wrong" else "mean_map.parquet")
            tasks.append({"fn": "light", "label": f"{m} {kind} {h}/{e(b)} {mode}", "cond": "clean", "kind": kind,
                          "refined": mode == "refined", "path": path,
                          "saved": r / "scoring" / f"{kind}__{h}__{e(b)}__{mode}__clean.npz"})
        tasks.append({"fn": "strength", "label": f"{m} strength H2/e020 {conditions[(k + 1) % 6]}", "root": r,
                      "src": "H2", "budget": 20, "cond": conditions[(k + 1) % 6]})
    with multiprocessing.get_context("fork").Pool(max(1, min(args.workers, len(tasks)))) as pool:
        results = pool.map(run_task, tasks, chunksize=1)
    light = [r for t, r in zip(tasks, results, strict=True) if t["fn"] == "light"]
    stren = [r for t, r in zip(tasks, results, strict=True) if t["fn"] == "strength"]
    bad = [r["label"] for r in light if not r["worst"] <= TOL]
    report.add("AP / IR-AP rebuilt from the saved candidates", not bad,
               f"{len(light)} SSL sources (decoded H1/H0, wrong frame, mean map) within {TOL:g}",
               f"max |diff| {max(r['worst'] for r in light):.1e}; failing {bad[:4] or 'none'}; errors "
               f"{[r['error'] for r in light if r['error']][:2] or 'none'}")
    bad = [f"{r['label']} {r['error']}".strip() for r in stren if not r["worst"] <= TOL]
    report.add("H2 strength endpoint rebuilt from the saved matches", not bad and len(stren) == len(SSL),
               f"{len(SSL)} SSL encoders at rows 0-3 within {TOL:g} (Spearman on the expanded resample)",
               f"max |diff| {max(r['worst'] for r in stren):.1e}; matches {[r['matched'] for r in stren]}; failing "
               f"{bad[:4] or 'none'}")

    # ----- Reuse rules and IMG comparability ---------------------------------------------------------------------
    def reuse() -> tuple[bool, str, str]:
        bad = []
        worst = 0.0
        for kind, h, b, mode in CONTROLS:
            name = f"{kind}__{h}__{e(b)}__{mode}__clean.npz"
            old, new = c3a.npz_angles(snap3 / "scoring" / name), c3a.npz_angles(roots["original"] / "scoring" / name)
            for a, d in old.items():
                for key, v in d.items():
                    worst = worst_of(v, new[a][key], worst)
        if not worst <= 1e-12:
            bad.append(f"original controls {worst:.1e}")
        rs = pd.read_csv(job / "reuse_rescoring.csv")
        if len(rs) < 10 or not rs.ok.all() or not (rs.max_abs_diff <= 1e-12).all():
            bad.append("rescoring")
        outside = {}
        for m in MODELS:
            root = snap3 if m == "original" else roots[m]
            for h, b in [("H1", 20)] + ([("IMG", 20), ("IMG", 50)] if m == "original" else []):
                count = 0
                for c in conditions:
                    t = pd.read_parquet(root / "candidates" / h / e(b) / f"{c}.parquet",
                                        columns=["frame_index", "anchor_row", "anchor_col"])
                    alpha = frames[c].semiangle_effective_mrad.to_numpy(np.float64)[t.frame_index.to_numpy()]
                    for u in np.unique(alpha):
                        sel = alpha == u
                        count += int((~c2.eligible(float(u))[t.anchor_row.to_numpy()[sel],
                                                             t.anchor_col.to_numpy()[sel]]).sum())
                outside[f"{m if h != 'IMG' else 'IMG'} {h}/{e(b)}"] = count
        bad += [k for k, v in outside.items() if v]
        for k in ("readout_version", "representation_version", "diagnostics_version", "metric_spec_sha256",
                  "physical_weights"):
            if json.loads((snap3 / "plan.json").read_text())[k] != plan[k]:
                bad.append(k)
        if json.loads((snap3 / "plan.json").read_text())["settings"] != st3a:
            bad.append("3A settings")
        saved = pd.read_csv(job / "reuse_checks.csv")
        comparable = not bad
        if bool(saved.ok.all()) != comparable:
            bad.append("reuse_checks.csv disagrees")
        rec = json.loads((job / "decision_inputs.json").read_text())
        if rec["img_comparable"] != comparable:
            bad.append("img_comparable flag")
        return not bad, ("original controls = 3A (<= 1e-12); rescored 3A partitions bitwise; anchors inside the A7 "
                         "masks (rebuilt); protocol unchanged; IMG comparable"), \
            (f"controls max |diff| {worst:.1e}; {len(rs)} rescoring rows; {sum(outside.values())} anchors outside "
             f"over {len(outside)} detector tables; problems {bad[:4] or 'none'}")

    report.guard("reuse rules and IMG comparability", reuse)

    # ----- Summary tables from the saved evidence ----------------------------------------------------------------
    evs = {m: Ev(snap3 if m == "original" else roots[m], snap1, m, conditions, FULL, roots[m] / "scoring")
           for m in MODELS}
    img = Ev(snap3, None, "IMG", conditions, (("IMG", 20), ("IMG", 50)), None)
    keys5 = ("estimate", "low_95", "high_95", "defined_draws", "families_positive")
    keys7 = (*keys5, "seed0", "seed1")

    def score_row(r: Any) -> dict[str, Any]:
        h, b = parse_det(r.detector)
        return c2.summary_of((img if r.model == "IMG" else evs[r.model]).value(h, b, r.condition, r.angle, r.metric))

    report.guard("scores.csv rebuilt", lambda: table_check(job, "scores.csv", score_row, keys5[:4]))

    def pair(left: str, right: str, get: Callable[[str], np.ndarray]) -> dict[str, Any]:
        return with_seeds(*seed_pair([get(m) for m in members(left)], [get(m) for m in members(right)]))

    def encoder_row(r: Any) -> dict[str, Any]:
        h, b = parse_det(r.detector)
        return pair(*ENCODER_CONTRASTS[r.comparison], lambda m: evs[m].value(h, b, r.condition, r.angle, r.metric))

    report.guard("encoder_contrasts.csv rebuilt", lambda: table_check(job, "encoder_contrasts.csv", encoder_row,
                                                                      keys7))

    def head_row(r: Any) -> dict[str, Any]:
        (ha, ba), (hb, bb) = HEAD_CONTRASTS[r.contrast]
        ms = [r.unit] if r.unit in MODELS else members(r.unit)
        return with_seeds(*seed_pair([evs[m].value(ha, ba, r.condition, r.angle, r.metric) for m in ms],
                                     [evs[m].value(hb, bb, r.condition, r.angle, r.metric) for m in ms]))

    report.guard("head_contrasts.csv rebuilt", lambda: table_check(job, "head_contrasts.csv", head_row, keys7))

    def interaction_row(r: Any) -> dict[str, Any]:
        ref = parse_det(r.interaction.removeprefix("H1/e020 vs "))
        return pair(*ENCODER_CONTRASTS[r.comparison],
                    lambda m: evs[m].value("H1", 20, r.condition, r.angle, r.metric)
                    - evs[m].value(*ref, r.condition, r.angle, r.metric))

    report.guard("interaction_contrasts.csv rebuilt", lambda: table_check(job, "interaction_contrasts.csv",
                                                                          interaction_row, keys7))

    def gap_row(r: Any) -> dict[str, Any]:
        left, right = r.gap.split(" - ")
        ib, (h, b) = parse_det(left)[1], parse_det(right)
        ms = [r.unit] if r.unit in MODELS else members(r.unit)
        ref = img.value("IMG", ib, r.condition, r.angle, r.metric)
        out_ = with_seeds(*seed_pair([ref] * len(ms), [evs[m].value(h, b, r.condition, r.angle, r.metric)
                                                      for m in ms]))
        if not bool(r.comparable):
            out_.update(low_95=math.nan, high_95=math.nan)
        return out_

    report.guard("img_gaps.csv rebuilt", lambda: table_check(job, "img_gaps.csv", gap_row, keys7))

    def margin_row(r: Any) -> dict[str, Any]:
        h, b = parse_det(r.detector)
        own, wrong, mean = evs[r.model].margin_sources(h, b, r.mode, r.angle, r.metric)
        return c2.summary_of(own - {"wrong_frame": wrong, "mean_map": mean, "max": np.fmax(wrong, mean)}[r.control])

    report.guard("content_margins.csv rebuilt", lambda: table_check(job, "content_margins.csv", margin_row, keys5))
    report.guard("strength_scores.csv rebuilt", lambda: table_check(
        job, "strength_scores.csv", lambda r: c2.summary_of(evs[r.model].strength_of(r.condition, r.metric)), keys5,
        lambda t: t[t["kind"] == "draws"]))
    report.guard("strength_contrasts.csv rebuilt", lambda: table_check(
        job, "strength_contrasts.csv",
        lambda r: pair(*ENCODER_CONTRASTS[r.comparison], lambda m: evs[m].strength_of(r.condition, r.metric)), keys7))

    def gates() -> tuple[bool, str, str]:
        saved = pd.read_csv(job / "strength_gates.csv").set_index("model")
        bad = []
        for m in MODELS:
            ev = evs[m]
            s3 = sum(w * ev.extras[("H1", 20, c)]["strength"]["H2"]["point"]["tp_minus_fp"] for c, w in WEIGHTS.items())
            want = {"S1": low_of(ev.strength_of(COMPOSITE, "log_mae_improvement")) > 0,
                    "S2": low_of(ev.strength_of(COMPOSITE, "spearman")) > 0, "S3": s3 > 0}
            if {k: bool(saved.loc[m, k]) for k in want} != want:
                bad.append(m)
        return not bad, "S1-S3 of H2/e020 on all five encoders rebuilt", f"problems {bad or 'none'}"

    report.guard("strength gates rebuilt", gates)

    def mechanism() -> tuple[bool, str, str]:
        mech = pd.read_csv(job / "mechanism.csv")
        mech["comparison"] = mech.comparison.fillna("")
        bad, worst, count = 0, 0.0, 0
        for r in mech.itertuples(index=False):
            h, b = parse_det(r.detector)
            if r.quantity == "recovery_supported":
                margin = np.mean([evs[m].m4(h, b, r.mode) for m in members(r.unit)], axis=0)
                gain, _ = seed_pair([evs[m].m4(h, b, r.mode) for m in members(r.unit)],
                                    [evs[m].m4(h, b, r.mode) for m in members("original")])
                if float(low_of(margin) > 0 and low_of(gain) > 0) != float(r.estimate):
                    bad += 1
                count += 1
                continue
            if r.quantity not in ("content_margin_irap_4mrad_clean", "irap_4mrad_clean"):
                continue

            def get(m: str, r: Any = r, h: str = h, b: int = b) -> np.ndarray:
                if r.quantity == "irap_4mrad_clean":
                    return evs[m].value(h, b, "clean", "4", "irap_px2")
                return evs[m].m4(h, b, r.mode)

            exp = c2.summary_of(get(r.unit)) if r.comparison == "" else pair(*ENCODER_CONTRASTS[r.comparison], get)
            for k in keys5:
                a_, b_ = float(getattr(r, k)), float(exp[k])
                if not (np.isnan(a_) and np.isnan(b_)):
                    worst = max(worst, abs(a_ - b_))
                    if not abs(a_ - b_) <= TOL:
                        bad += 1
                        break
            count += 1
        return bad == 0 and count > 0, "4 mrad margins, IR-AP, their encoder contrasts and recovery flags rebuilt", \
            f"{count} rows; {bad} differ; max |diff| {worst:.1e}"

    report.guard("4 mrad mechanism rows rebuilt", mechanism)

    def strata() -> tuple[bool, str, str]:
        vis = pd.read_parquet(a2 / "visibility.parquet", columns=["condition", "frame_index", "ordinal", "tag"])
        edges = np.asarray(plan_2a["settings"]["factors"]["nn_spacing_px"], np.float64)
        conds = ["clean", *WEIGHTS]
        sel: dict[str, list[tuple[str, str, np.ndarray]]] = {}
        fam_ref: dict[str, np.ndarray] = {}
        for c in conds:
            t = ref_tables[c]
            fi = t.frame_index.to_numpy(np.int64)
            v = vis[vis.condition == c]
            if not (np.array_equal(v.frame_index.to_numpy(), fi) and np.array_equal(v.ordinal.to_numpy(),
                                                                                     t.ordinal.to_numpy())):
                raise ValueError(f"{c}: visibility rows differ from the references")
            tag = v.tag.to_numpy(np.int64)
            sep = np.concatenate([separation(r, edges) for r in refs[c]])
            angle = frames[c].nominal_alpha_mrad.to_numpy(np.int64)[fi]
            fam_ref[c] = frames[c].family_index.to_numpy(np.int64)[fi]
            s = []
            for a in ("all", "4"):
                on = np.ones(len(t), bool) if a == "all" else angle == int(a)
                s += [("tag", "all", a, on)] + [("tag", name, a, on & (tag == k)) for k, name in enumerate(TAGS)]
                s += [("separation", b, a, on & (sep == b)) for b in sorted(set(sep.tolist()))]
            sel[c] = s
        saved = pd.read_csv(job / "recall_by_stratum.csv", dtype={"angle": str, "stratum": str},
                            keep_default_na=False, na_values={"estimate": [""], "low_95": [""], "high_95": [""]})
        rebuilt = {}
        for m in MODELS:
            root = snap3 if m == "original" else roots[m]
            for h, b in FULL:
                d = {}
                for c in conds:
                    t = pd.read_parquet(root / "partitions" / h / e(b) / c / "matches.parquet",
                                        columns=["protocol", "ref"])
                    hit = np.zeros(len(ref_tables[c]), bool)
                    hit[t.ref[t.protocol.astype(str) == "op_px2"].to_numpy(np.int64)] = True
                    for kind, name, a, on in sel[c]:
                        num = m_all @ np.bincount(fam_ref[c][on & hit], minlength=7)
                        den = m_all @ np.bincount(fam_ref[c][on], minlength=7)
                        with np.errstate(invalid="ignore", divide="ignore"):
                            d[(c, kind, name, a)] = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
                for (c, kind, name, a), v in list(d.items()):
                    if c != "clean":
                        continue
                    rebuilt[(m, f"{h}/{e(b)}", "clean", kind, name, a)] = v
                    parts = [d.get((cc, kind, name, a)) for cc in WEIGHTS]
                    if all(p is not None for p in parts):
                        rebuilt[(m, f"{h}/{e(b)}", COMPOSITE, kind, name, a)] = sum(
                            w * p for w, p in zip(WEIGHTS.values(), parts, strict=True))
        bad, worst = 0, 0.0
        for r in saved.itertuples(index=False):
            key = (r.model, r.detector, r.condition, r.kind, r.stratum, r.angle)
            if key not in rebuilt:
                bad += 1
                continue
            exp = c2.summary_of(rebuilt[key])
            for k in keys5[:4]:
                a_, b_ = float(getattr(r, k)), float(exp[k])
                if not (np.isnan(a_) and np.isnan(b_)):
                    worst = max(worst, abs(a_ - b_))
                    if not abs(a_ - b_) <= TOL:
                        bad += 1
                        break
        return bad == 0 and len(saved) == len(rebuilt), ("operating-point recall by Stage 2A tag and overlap stratum "
                                                         "rebuilt from the saved matches (separation recomputed)"), \
            f"{len(saved)} saved rows, {len(rebuilt)} rebuilt; {bad} differ; max |diff| {worst:.1e}"

    report.guard("recall_by_stratum.csv rebuilt", strata)

    # ----- Readings and the decision record ----------------------------------------------------------------------
    rec = json.loads((job / "decision_inputs.json").read_text())

    def readings() -> tuple[bool, str, str]:
        ct = pd.read_csv(job / "encoder_contrasts.csv", dtype={"angle": str})
        bad, shown = [], []
        for d in ("H0/e050", "H0/e020", "H1/e020"):
            def row(comp: str, metric: str, d: str = d) -> dict[str, Any]:
                r = ct[(ct.comparison == comp) & (ct.detector == d) & (ct.metric == metric)
                       & (ct.condition == COMPOSITE) & (ct.angle == "all")]
                if len(r) != 1:
                    raise ValueError(f"{d} {comp} {metric}: {len(r)} rows")
                r = r.iloc[0]
                return {"estimate": float(r.estimate), "low_95": float(r.low_95), "high_95": float(r.high_95),
                        "seeds": [float(r.seed0), float(r.seed1)]}

            c = {"primary": row("physical - original", rules["primary"]), "ap": row("physical - original", "ap_px2"),
                 "weakest": row("physical - original", "recall_weakest_group_op_px2"),
                 "intensity_recall": row("physical - original", rules["intensity_recall"]),
                 "poisson": row("poisson_only - original", rules["primary"]),
                 "physical_poisson": row("physical - poisson_only", rules["primary"])}
            got = rec["detectors"][d]
            want = reading(c, rules)
            for k, v in want.items():
                if got[k] != v:
                    bad.append(f"{d} {k}")
            for k, v in c.items():
                if not all(abs(got["contrasts"][k][f] - v[f]) <= TOL for f in ("estimate", "low_95", "high_95")) or \
                        not np.allclose(got["contrasts"][k]["seeds"], v["seeds"], rtol=0, atol=TOL):
                    bad.append(f"{d} {k} values")
            shown.append(f"{d} {want['reading']}")
        decision = json.loads((job / "decision.json").read_text())
        if decision["scientific_decision"] != "PENDING" or decision["readings"] != \
                {d: r["reading"] for d, r in rec["detectors"].items()}:
            bad.append("decision.json")
        if rec["primary_detector"] != "H1/e020" or rec["rules"] != rules:
            bad.append("primary detector or rules")
        return not bad, "every Stage 1 reading rebuilt by the registered rule; decision PENDING; H1/e020 primary", \
            f"{'; '.join(shown)}; problems {bad[:4] or 'none'}"

    report.guard("Stage 1 readings rebuilt", readings)

    if args.notebook is not None:
        report.guard("executed notebook", lambda: c1.notebook_check(args.notebook))
        text = args.notebook.read_text()
        report.add("notebook rendered from this job", str(job) in text, f"outputs name {job}",
                   "named" if str(job) in text else "not named")
        missing = [f for f in FIGURES if not (job / "figures" / f"{f}.png").exists()]
        report.add("Stage 3B figures exported", not missing, f"{len(FIGURES)} figures", f"missing {missing}")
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
