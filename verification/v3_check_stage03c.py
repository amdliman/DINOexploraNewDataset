"""Independent checker for V3 Stage 3C-1 and 3C-M evidence (run as ``python -I``; never imports ``dinoexplora_pilot``).

It reads only the saved job folder, the verified Stage 1A, 2A and 3A snapshots the plan pins, the V3.5 amendment,
design freeze r2, proposal r1, the V2 archive and the executed notebook. Metric and matcher implementations are those of
the Stage 1A, 2A and 3A checkers (``v3_check_stage01.py``, ``v3_check_stage02.py``, ``v3_check_stage03a.py`` beside this
file, loaded by path); the head-seed pairing, the D reading, the recovery rule, the donor checks, the telemetry ratio
convention, the shift support and the seed-similarity pooling are reimplemented here from freeze r2. It:

1. checks the job status, the production checks and fixtures, every step receipt (plan fingerprint, file digests),
   the amendment, freeze r2, proposal r1, the 3A/3B snapshots and every reused 3A file, the derangement and V2 pins;
2. the known answers: IMG_h0 equals Stage 3A IMG (start, 50 states, batch orders, every history column but timing,
   both audit tables) and M-b2 equals Stage 3A H0 (start, e050, history), rebuilt from the files here;
3. the development donors rebuilt from the derangement under every condition; the training donor rows audited;
4. every fit: 1,250 updates, 50 states, finite history, the state changes every update; every hybrid starts as IMG of
   its seed (IMG part digest = IMG_h<k> start), P = 0 then nonzero, P's first gradient > 0; frozen encoder records;
   the replay;
5. telemetry: cadence, 64 audit frames, zero injection at update 0, the ratio recomputed with the 1e-12 convention,
   ``telemetry.csv`` rebuilt;
6. AP / IR-AP rebuilt from saved candidates at sampled resample rows (decoded fits, probes, controls, ablations,
   shift tables on the shift support rebuilt here) and the strength endpoint of two fits from the saved matches;
7. ``scores``, ``contrasts``, ``content_margins``, ``mechanism``, ``strength``, ``reliance``,
   ``reliance_contrasts``, ``probe_scores``, ``probe_contrasts``, ``shift`` and ``recall_by_stratum`` rebuilt from the
   saved draws and matches; the D reading at e050 and e020 and the 4 mrad recovery rebuilt by rule;
8. the seed-similarity pooling rebuilt from ``tensors.csv``, the inference-cost record, the prediction audit (anchors
   outside the mask recounted on sampled tables), the executed notebook and its Stage 3C figures.

Writes ``<job>/independent_check/{checks.csv,summary.json}``; exit status 0 only if every check passed.

.. code-block:: python

    # python -I verification/v3_check_stage03c.py /abs/reports/v3/stage_03c/job_123 --notebook /abs/.../x.ipynb
"""

import argparse
import importlib.util
import itertools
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


def _sibling(name: str) -> ModuleType:
    """A checker module next to this file, loaded by path (its independent implementations)."""
    path = Path(__file__).resolve().with_name(f"{name}.py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


c3b = _sibling("v3_check_stage03b")
c3a, c2, c1 = c3b.c3a, c3b.c2, c3b.c1
WEIGHTS = c1.WEIGHTS
COMPOSITE = "physical_mean"
N_DRAWS = c2.N_DRAWS
TOL = 1e-9
ARMS = ("IMG", "HYB-orig", "HYB-wf", "HYB-rp")
SEEDS = ("h0", "h1")
FITS = tuple(f"{a}_{s}" for a in ARMS for s in SEEDS)
NEW_FITS = FITS[1:]
HYBRIDS = tuple(f for f in FITS if not f.startswith("IMG"))
B2 = "M-b2"
PROBES = ("M-rp", "M-pe", "M-pe-na", "M-b11")
M_SOURCES = ("M-rp", "M-pe", "M-pe-na", B2, "M-b11")
SHIFT_SOURCES = (*M_SOURCES, "IMG_h0")
CONTRASTS = {"delta_IMG": ("HYB-orig", "IMG"), "delta_rp": ("HYB-orig", "HYB-rp"), "delta_wf": ("HYB-orig", "HYB-wf"),
             "rp_vs_IMG": ("HYB-rp", "IMG"), "wf_vs_IMG": ("HYB-wf", "IMG")}
M_COMPARISONS = (("M-rp", "M-pe-na"), ("M-pe", "M-pe-na"), ("M-rp", "M-pe"), ("M-pe", B2), (B2, "M-b11"),
                 ("M-pe", "M-b11"))
VARIANTS = ("own", "donor_tokens", "zero_injection")
FIXTURE_GROUPS = {"architecture", "alignment", "features", "telemetry", "reading", "donors", "similarity", "matrix"}
N_CHECKS = 12
N_FULL, N_LIGHT = 108, 78
LIGHT_KEYS = ("ap_px2", "irap_px2", "wrecall_op_px2", "recall_op_px2", "precision_op_px2", "fp_per_frame_op_px2",
              "attainable_wrecall_px2")
DECODED = ("ap_px2", "irap_px2__frame_balanced__linear", "recall_at_p0.25_px2__frame_balanced__linear",
           "wrecall_op_px2__frame_balanced__linear", "recall_op_px2", "precision_op_px2", "fp_per_frame_op_px2",
           "recall_strongest_group_op_px2", "recall_weakest_group_op_px2", "ap_q005", "recall_op_q005")
FIGURES = ("3c_scores", "3c_contrasts", "3c_angles", "3c_telemetry", "3c_reliance", "3c_probes", "3c_shift",
           "3c_seed_similarity")
KEYS5 = ("estimate", "low_95", "high_95", "defined_draws", "families_positive")
KEYS7 = (*KEYS5, "seed0", "seed1")


def e(budget: int) -> str:
    """``e020`` / ``e050``."""
    return f"e{int(budget):03d}"


def arm_of(fit: str) -> str:
    """``HYB-orig_h1`` -> ``HYB-orig``."""
    return fit.rsplit("_", 1)[0]


def seed_pair(left: Sequence[np.ndarray], right: Sequence[np.ndarray]) -> tuple[np.ndarray, list[float]]:
    """Per-seed differences averaged inside every draw row, and each seed's point difference."""
    diffs = [np.asarray(a, np.float64) - np.asarray(b, np.float64) for a, b in zip(left, right, strict=True)]
    return np.mean(diffs, axis=0), [float(d[0]) for d in diffs]


def with_seeds(d: np.ndarray, seeds: Sequence[float]) -> dict[str, Any]:
    """Summary of a paired draw vector plus its seed points (absent seeds are NaN)."""
    s = list(seeds) + [math.nan] * (2 - len(seeds))
    return c2.summary_of(d) | {"seed0": s[0], "seed1": s[1]}


def d_reading(c: Mapping[str, Mapping[str, Any]], rules: Mapping[str, Any]) -> tuple[str, list[str]]:
    """The registered D rule of freeze r2, Section 6 (reimplemented)."""
    delta = float(rules["planning_delta"])
    img, rp, wf = c["delta_IMG"], c["delta_rp"], c["delta_wf"]
    ap_ok = c["ap"]["low_95"] > float(rules["ap_guard"])
    weak_ok = c["weakest"]["low_95"] > float(rules["weakest_guard"])
    meets = img["estimate"] >= delta and len(img["seeds"]) == 2 and all(s > 0 for s in img["seeds"]) and \
        img["low_95"] > 0
    if meets and rp["low_95"] > 0 and wf["low_95"] > 0 and ap_ok and weak_ok:
        return "DINO_ADDS_VALUE", []
    if img["high_95"] < delta:
        return "NO_MEANINGFUL_GAIN", []
    labels = []
    if meets:
        # Directional labels only when the whole control interval lies below zero; never equivalence.
        if not rp["low_95"] > 0:
            labels.append("RANDOM_PATCH_CONTROL_HIGHER" if rp["high_95"] < 0 else "CAPACITY_NOT_RULED_OUT")
        elif not wf["low_95"] > 0:
            labels.append("WRONG_FRAME_CONTROL_HIGHER" if wf["high_95"] < 0 else
                          "FRAME_SPECIFIC_VALUE_NOT_ESTABLISHED")
        if not (ap_ok and weak_ok):
            labels.append("GUARD_NOT_MET:" + ",".join(k for k, ok in (("ap", ap_ok), ("weakest", weak_ok)) if not ok))
    return "INCONCLUSIVE", labels


def shift_support(alpha: float, shift: Sequence[int], border: int) -> np.ndarray:
    """Eligible at p and p + shift, ``border`` px band removed on every side."""
    s = c3a.support_2d(alpha, [(int(shift[0]), int(shift[1]))])
    b = int(border)
    s[:b], s[-b:], s[:, :b], s[:, -b:] = False, False, False, False
    return s


def pooled(rows: pd.DataFrame) -> dict[str, float]:
    """Root-sum-square pooled distances and the two registered relative L2 values (0/0 = NaN)."""
    def rss(k: str) -> float:
        return float(np.sqrt(np.sum(rows[k].to_numpy(np.float64) ** 2)))

    ab, oo = rss("l2_a_minus_b"), rss("l2_original")
    adapt = 0.5 * (rss("l2_a_minus_original") + rss("l2_b_minus_original"))
    return {"l2_a_minus_b": ab, "relative_to_original": ab / oo if oo > 0 else math.nan,
            "relative_to_adaptation": ab / adapt if adapt > 0 else math.nan}


def close(a: float, b: float) -> bool:
    """Equal within TOL, NaN equal to NaN."""
    a, b = float(a), float(b)
    return (math.isnan(a) and math.isnan(b)) or abs(a - b) <= TOL


# ---------------------------------------------------------------------------------------------------------------------
# Saved-draw accessors (registered definitions)
# ---------------------------------------------------------------------------------------------------------------------


class Ev:
    """Every saved draw keyed by fit or probe: new partitions here, IMG_h0 (``IMG``) and M-b2 (``H0``) from the 3A
    snapshot; light tasks here plus the 3A controls of IMG_h0 and M-b2."""

    def __init__(self, job: Path, snap3: Path, conditions: Sequence[str]) -> None:
        self.full, self.flight, self.strength = {}, {}, {}
        units = [(f, b, job / "partitions" / f, f) for f in NEW_FITS for b in (20, 50)]
        units += [("IMG_h0", b, snap3 / "partitions" / "IMG", "IMG") for b in (20, 50)]
        units += [(p, 50, job / "partitions" / p, p) for p in PROBES] + [(B2, 50, snap3 / "partitions" / "H0", "H0")]
        for name, b, root, src in units:
            for c in conditions:
                folder = root / e(b) / c
                fam = pd.read_csv(folder / "families.csv")
                with np.load(folder / "draws.npz") as z:
                    self.full[(name, b, c)] = {k: np.r_[z[k], fam[k].to_numpy(np.float64)] for k in z.files}
                self.flight[(name, b, c)] = c3a.npz_angles(folder / "light.npz")
                extras = json.loads((folder / "extras.json").read_text())
                for s in extras.get("strength", {}):
                    with np.load(folder / f"strength_{s}.npz") as z:
                        self.strength[(name if s == src else s, b, c)] = {k: z[k] for k in z.files}
        self.light = {p.stem: c3a.npz_angles(p) for p in sorted((job / "scoring").glob("*.npz"))}
        for b in (20, 50):
            for kind in ("wrong", "mean"):
                self.light[f"{kind}__IMG_h0__{e(b)}__refined__clean"] = c3a.npz_angles(
                    snap3 / "scoring" / f"{kind}__IMG__{e(b)}__refined__clean.npz")
        for kind in ("wrong", "mean"):
            self.light[f"{kind}__{B2}__e050__anchor__clean"] = c3a.npz_angles(
                snap3 / "scoring" / f"{kind}__H0__e050__anchor__clean.npz")
        for c in conditions:
            self.light[f"own__IMG_h0__e050__anchor__{c}"] = c3a.npz_angles(
                snap3 / "scoring" / f"own__IMG__e050__anchor__{c}.npz")

    @staticmethod
    def mix(get: Callable[[str], np.ndarray], cond: str) -> np.ndarray:
        return sum(w * get(c) for c, w in WEIGHTS.items()) if cond == COMPOSITE else get(cond)

    def value(self, name: str, b: int, cond: str, angle: str, metric: str) -> np.ndarray:
        """Full metrics over all angles, light key metrics of one angle."""
        if angle == "all":
            return self.mix(lambda c: self.full[(name, b, c)][metric], cond)
        return self.mix(lambda c: self.flight[(name, b, c)][angle][metric], cond)

    def light_of(self, name: str, b: int, cond: str, angle: str, metric: str) -> np.ndarray:
        """Light key metrics of the decoded mode (angle strata of the full partition)."""
        return self.mix(lambda c: self.flight[(name, b, c)][angle][metric], cond)

    def margin(self, name: str, b: int, mode: str, angle: str, metric: str
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        own = self.flight[(name, b, "clean")][angle][metric]
        return (own, self.light[f"wrong__{name}__{e(b)}__{mode}__clean"][angle][metric],
                self.light[f"mean__{name}__{e(b)}__{mode}__clean"][angle][metric])


def table_check(job: Path, name: str, rebuilt: Callable[[Any], dict[str, Any]], keys: Sequence[str],
                rows: Callable[[pd.DataFrame], pd.DataFrame] = lambda t: t) -> tuple[bool, str, str]:
    """Every selected row of a saved table against its rebuilt summary."""
    saved = rows(pd.read_csv(job / name, dtype={"angle": str}))
    for col in ("contrast", "unit", "stratum"):
        if col in saved:
            saved[col] = saved[col].fillna("")
    bad, worst = c2.compare_rows(saved, rebuilt, keys)
    return bad == 0 and len(saved) > 0, f"every row rebuilt from the saved evidence ({', '.join(keys)})", \
        f"{len(saved)} rows; {bad} differ; max |diff| {worst:.1e}"


def run_task(task: Mapping[str, Any]) -> dict[str, Any]:
    """One light (AP / IR-AP) or strength rebuild; an exception is an infinite difference with its message."""
    try:
        if task["fn"] == "strength":
            r = c3a.strength_task((task["src"], int(task["budget"]), task["cond"]))
        else:
            r = c3a.light_task(task)
        return {"label": task["label"], "worst": r["worst"], "matched": r.get("matched", 0), "error": ""}
    except Exception as error:  # noqa: BLE001 - recorded as a FAIL row
        return {"label": task["label"], "worst": math.inf, "matched": -1, "error": f"{type(error).__name__}: {error}"}


# ---------------------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    """Run every check on one Stage 3C-1 job folder."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("job", type=Path, help="absolute reports/v3/stage_03c/job_<id>")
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
               "all PASS (3C groups, the CPU 3A fixtures, the Stage 1 metric fixtures)",
               f"{int((fixtures.status == 'PASS').sum())}/{len(fixtures)}; groups {sorted(groups)}")
    report.add("registered matrix", plan["matrix"]["fits"] == list(FITS) and plan["matrix"]["probes"] == list(PROBES)
               and plan["counts"]["full_partitions"] == N_FULL and plan["counts"]["light_tasks"] == N_LIGHT
               and [int(b) for b in st["budgets"]] == [20, 50] and int(st["primary_budget"]) == 50
               and st["head_seeds"] == {"h0": {"probe_seed": 17, "order_seed": 29},
                                        "h1": {"probe_seed": 19, "order_seed": 31}},
               "8 fits (4 arms x h0/h1), 4 probes, 108 + 78 tasks, budgets 20/50, e050 primary, seeds (17,29)/(19,31)",
               f"{plan['matrix']['fits']}; {plan['counts']}")

    fit_names = [*FITS, B2, *PROBES]

    def receipts() -> tuple[bool, str, str]:
        need = {"inputs", "donors", "replay", "predict", "seed_similarity", "reuse_rescoring", "light",
                *[f"fit_{n}" for n in fit_names],
                *[f"full__{f}__{e(b)}__{c}" for f in NEW_FITS for b in (20, 50) for c in conditions],
                *[f"full__{p}__e050__{c}" for p in PROBES for c in conditions]}
        steps = {p.stem: json.loads(p.read_text()) for p in sorted((job / "receipts").glob("*.json"))}
        bad = sorted(need - set(steps))
        n_f = 0
        for name, r in steps.items():
            if r["plan_sha256"] != identity:
                bad.append(f"{name}: plan")
            for rel, digest in r["files"].items():
                n_f += 1
                if c1.sha256(job / rel) != digest:
                    bad.append(rel)
        return not bad, "every registered receipt on this plan; every listed digest matches", \
            f"{len(steps)} receipts ({len(need)} required), {n_f} files, problems {bad[:4] or 'none'}"

    report.guard("step receipts", receipts)

    # ----- Pins ------------------------------------------------------------------------------------------------------
    snap3 = Path(st["stage03a"]["snapshot"])
    sums3 = c2.snapshot_sums(snap3)
    a2 = Path(st3a["stage02a"]["snapshot"])
    plan_2a = json.loads((a2 / "plan.json").read_text())
    snap1 = Path(plan_2a["settings"]["base"]["snapshot"])
    plan_1a = json.loads((snap1 / "plan.json").read_text())
    v2 = Path(plan_1a["source"]["reports"])

    def pins() -> tuple[bool, str, str]:
        bad = []
        for key in ("amendment", "derangement", "dinov3_weights"):
            if c1.sha256(Path(st[key]["path"])) != st[key]["sha256"]:
                bad.append(key)
        fz = Path(st["freeze"]["folder"])
        if c1.sha256(fz / "SHA256SUMS") != st["freeze"]["sha256sums_sha256"]:
            bad.append("freeze SHA256SUMS")
        fsums = c2.snapshot_sums(fz)
        bad += [f"freeze {r}" for r, d in fsums.items() if c1.sha256(fz / r) != d]
        matrix = json.loads((fz / "matrix.json").read_text())
        if matrix["revision"] != "r2" or [f["fit"] for f in matrix["fits"]] != list(FITS):
            bad.append("freeze matrix")
        p1 = st["proposal_r1"]
        if c1.sha256(Path(p1["folder"]) / "PROPOSAL.md") != p1["proposal_sha256"] or \
                c1.sha256(Path(p1["folder"]) / "matrix.json") != p1["matrix_sha256"]:
            bad.append("proposal r1")
        for key in ("stage03a", "stage03b"):
            if c1.sha256(Path(st[key]["snapshot"]) / "SHA256SUMS") != st[key]["sha256sums_sha256"]:
                bad.append(f"{key} SHA256SUMS")
        prefixes = ("partitions/IMG/", "partitions/H0/e050/", "candidates/IMG/", "candidates/H0/e050/", "heads/IMG/",
                    "heads/H0/history.csv", "heads/H0/fit.json", "inputs.json")
        names = [f"scoring/{k}__IMG__{e(b)}__refined__clean.npz" for k in ("wrong", "mean") for b in (20, 50)]
        names += [f"scoring/{k}__H0__e050__anchor__clean.npz" for k in ("wrong", "mean")]
        names += [f"scoring/own__IMG__e050__anchor__{c}.npz" for c in conditions]
        used = sorted({r for r in sums3 if r.startswith(prefixes)} | set(names))
        bad += [r for r in used if r not in sums3 or c1.sha256(snap3 / r) != sums3[r]][:3]
        if c1.sha256(v2 / "encoders.json") != st["source"]["encoders_json_sha256"] or \
                c1.sha256(v2 / "plan.json") != st["source"]["plan_json_sha256"]:
            bad.append("V2 encoders/plan")
        return not bad, ("amendment, freeze r2 (every file), proposal r1, 3A/3B snapshots and every reused 3A file, "
                         "derangement, DINOv3 weights, V2 archive"), f"{len(used)} 3A files; problems {bad[:4] or 'none'}"

    report.guard("pinned evidence", pins)

    # ----- Context ----------------------------------------------------------------------------------------------------
    with np.load(v2 / "family_weights.npz") as fw:
        weights = fw["weights"].astype(np.float64)
    m_all = np.vstack([weights, np.eye(7)])
    frames = {c: pd.read_parquet(snap1 / "evidence" / "original" / c / "frames.parquet") for c in conditions}
    clean = frames["clean"]
    n = len(clean)
    der = pd.read_csv(Path(st["derangement"]["path"]))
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
    mech = st["mechanism"]
    alphas = clean.semiangle_effective_mrad.to_numpy(np.float64)
    supports = {a: shift_support(a, mech["shift"], int(mech["border_px"])) for a in sorted(set(alphas.tolist()))}
    shift_keep = [supports[alphas[i]][tuple(np.clip(np.rint(r).astype(np.int64), 0, 255).T)] if len(r) else
                  np.zeros(0, bool) for i, r in enumerate(refs["clean"])]
    c3a.CTX.update({"job": job, "frames": frames, "refs": refs, "strength": strength, "donor": donor,
                    "multiplicity": m_all, "sa_keep": shift_keep, "s_train": float(inp["s_train"]),
                    "floor": float(inp["I_ref_floor"]),
                    "I_ref": {c: t.I_ref.to_numpy(np.float64) for c, t in ref_tables.items()},
                    "full_metric": {"ap_px2": "ap_px2", "irap_px2": "irap_px2__frame_balanced__linear"}})
    c3a.STRENGTH_HOST.update({f: f for f in NEW_FITS})

    def inputs() -> tuple[bool, str, str]:
        mine = json.loads((snap3 / "inputs.json").read_text())
        diff = [k for k in c3b.SAME_AS_3A if inp.get(k) != mine.get(k)]
        worst = max(float(r["max_abs_diff"]) for r in inp["cache"])
        blocks = sorted(int(r["block"]) for r in inp["cache"])
        ok = not diff and all(inp["same_as_3a"].values()) and all(r["ok"] for r in inp["cache"]) and \
            worst <= float(st3a["feature_cache"]["max_abs_diff"]) and blocks == [2, 11]
        return ok, "training inputs equal 3A's sealed inputs.json; block-2 and block-11 tokens = V2 cache", \
            f"differing {diff or 'none'}; cache blocks {blocks}, max |diff| {worst:.1e}"

    report.guard("training inputs equal Stage 3A", inputs)

    # ----- Known answers ----------------------------------------------------------------------------------------------
    def frame_equal(a: pd.DataFrame, b: pd.DataFrame, skip: Sequence[str]) -> bool:
        ca, cb = [c for c in a.columns if c not in skip], [c for c in b.columns if c not in skip]
        return ca == cb and len(a) == len(b) and all(a[c].reset_index(drop=True).equals(b[c].reset_index(drop=True))
                                                      for c in ca)

    fits = {name: json.loads((job / "heads" / name / "fit.json").read_text()) for name in fit_names
            if (job / "heads" / name / "fit.json").exists()}

    def known_answers() -> tuple[bool, str, str]:
        bad = []
        img3 = json.loads((snap3 / "heads" / "IMG" / "fit.json").read_text())
        mine = fits["IMG_h0"]
        for k in ("initial_state", "epoch_states", "batch_order", "updates"):
            if mine[k] != img3[k]:
                bad.append(f"IMG_h0 {k}")
        for name, skip in (("history.csv", ("seconds",)), ("audit_groups.csv", ("head",)),
                           ("audit_parameters.csv", ("head",))):
            if not frame_equal(pd.read_csv(job / "heads" / "IMG_h0" / name),
                               pd.read_csv(snap3 / "heads" / "IMG" / name), skip):
                bad.append(f"IMG_h0 {name}")
        h03 = json.loads((snap3 / "heads" / "H0" / "fit.json").read_text())
        if fits[B2]["initial_state"] != h03["initial_state"] or fits[B2]["epoch_states"]["50"] != \
                h03["epoch_states"]["50"]:
            bad.append("M-b2 start/e050")
        if not frame_equal(pd.read_csv(job / "heads" / B2 / "history.csv"),
                           pd.read_csv(snap3 / "heads" / "H0" / "history.csv"), ("seconds",)):
            bad.append("M-b2 history")
        parity = pd.read_csv(job / "parity.csv")
        # IMG_h0: 3 identities + 3 tables; M-b2: 3; candidates: IMG_h0 2 budgets x 6 and M-b2 6.
        if not parity.ok.all() or len(parity) != 6 + 3 + 12 + 6:
            bad.append(f"parity.csv ({len(parity)} rows, {int(parity.ok.sum())} ok)")
        rs = pd.read_csv(job / "reuse_rescoring.csv")
        if len(rs) < 5 or not rs.ok.all() or not (rs.max_abs_diff <= 1e-12).all():
            bad.append("reuse rescoring")
        return not bad, ("IMG_h0 = 3A IMG (start, 50 states, orders, history, audits) and M-b2 = 3A H0, rebuilt here; "
                         "the production candidate parity rows and the rescored 3A partition"), \
            f"problems {bad or 'none'}"

    report.guard("known answers (IMG_h0, M-b2)", known_answers)

    def donors() -> tuple[bool, str, str]:
        bad = []
        ids = clean.logical_id.tolist()
        for c in conditions:
            f = frames[c]
            if f.logical_id.tolist() != ids:
                bad.append(f"{c} order")
            fam = f.family_id.to_numpy(object)
            if (fam[donor] == fam).any() or any(fam[donor[i]] != donor_family[fam[i]] for i in range(n)):
                bad.append(f"{c} family")
            for col in ("nominal_alpha_mrad", "depth_A", "semiangle_effective_mrad"):
                v = f[col].to_numpy()
                if (v[donor] != v).any():
                    bad.append(f"{c} {col}")
        rows = pd.read_csv(job / "donor_checks.csv")
        train = rows[rows["set"] == "train"]
        if len(train) != 6 or not train.ok.all() or not rows.ok.all():
            bad.append("donor_checks.csv")
        return not bad, ("development donors rebuilt from the frozen derangement under every condition (order, "
                         "family, angle, depth, effective semiangle); training donor rows all PASS"), \
            f"problems {bad or 'none'}; {len(rows)} production rows"

    report.guard("donors", donors)

    def fits_check() -> tuple[bool, str, str]:
        bad = []
        if set(fits) != set(fit_names):
            bad.append(f"missing {sorted(set(fit_names) - set(fits))}")
        for name, r in fits.items():
            h = pd.read_csv(job / "heads" / name / "history.csv")
            s = h.state_sha256.tolist()
            if r["updates"] != 1250 or len(h) != 1250 or len(r["epoch_states"]) != 50 or s[-1] != r["epoch_states"]["50"]:
                bad.append(f"{name} updates/states")
            if not np.isfinite(h.select_dtypes("number").to_numpy(np.float64)).all():
                bad.append(f"{name} finite")
            if s[0] == r["initial_state"] or any(a == b for a, b in itertools.pairwise(s)):
                bad.append(f"{name} state changes")
            if not (r["encoder_before"]["ok"] and r["encoder_after"]["ok"]):
                bad.append(f"{name} encoder")
            for b in (20, 50):
                if not (job / "heads" / name / f"epoch_{b:03d}.pt").exists():
                    bad.append(f"{name} state file e{b}")
        for name in HYBRIDS:
            r = fits[name]
            f = r["first_step"]
            img = fits[f"IMG_{name.rsplit('_', 1)[1]}"]
            ok = r["initial_img_state"] == img["initial_state"] and f["initial_projection_zero"] and \
                all(f[f"initial_{k}_equal_img"] for k in ("center", "offset", "strength")) and \
                f["projection_grad_norm_update1"] > 0 and f["projection_weight_l2_after_update1"] > 0
            h = pd.read_csv(job / "heads" / name / "history.csv")
            ok &= math.isclose(h.grad_norm_projection.iloc[0], f["projection_grad_norm_update1"], rel_tol=0, abs_tol=0)
            if not ok:
                bad.append(f"{name} first step")
        rep = json.loads((job / "replay.json").read_text())
        if not rep["equal"] or rep["fit"] != "HYB-orig_h0" or rep["updates"] != int(st["telemetry"]["replay_updates"]):
            bad.append("replay")
        return not bad, ("13 fits: 1,250 updates, 50 states, finite, the state changes every update, frozen encoder; "
                         "hybrids start as IMG of their seed (digest = IMG_h<k> start), P = 0 then > 0, P's first "
                         "gradient > 0; the 25-update replay without telemetry equal"), f"problems {bad[:6] or 'none'}"

    report.guard("fits, starts and replay", fits_check)

    def telemetry() -> tuple[bool, str, str]:
        bad, undefined = [], 0
        eps = float(st["telemetry"]["ratio_eps"])
        cadence = [int(u) for u in st["telemetry"]["milestones"]]
        frames_seen = None
        saved = pd.read_csv(job / "telemetry.csv")
        worst = 0.0
        for name in HYBRIDS:
            rms = pd.read_csv(job / "heads" / name / "branch_rms.csv")
            hist = pd.read_csv(job / "heads" / name / "history.csv")
            counts = rms.groupby("update").size()
            if sorted(counts.index.tolist()) != cadence or not (counts == 64).all():
                bad.append(f"{name} cadence")
            ids = sorted(set(rms.frame_id))
            frames_seen = frames_seen or ids
            if ids != frames_seen or len(ids) != 64:
                bad.append(f"{name} frames")
            if not (rms[rms["update"] == 0].rms_injection == 0).all():
                bad.append(f"{name} start")
            num, den = rms.rms_injection.to_numpy(np.float64), rms.rms_feature.to_numpy(np.float64)
            ratio = np.where(den > eps, num / np.where(den > eps, den, 1.0), np.nan)
            if not np.allclose(ratio, rms.ratio.to_numpy(np.float64), rtol=1e-12, atol=0, equal_nan=True):
                bad.append(f"{name} ratio")
            undefined += int(np.isnan(ratio).sum())
            for u, g in rms.groupby("update"):
                row = saved[(saved.fit == name) & (saved["update"] == u)]
                r = g.ratio.to_numpy(np.float64)
                ok_r = r[np.isfinite(r)]
                after = hist[hist["update"] == u - 1]
                want = {"rms_injection_median": float(g.rms_injection.median()),
                        "rms_feature_median": float(g.rms_feature.median()),
                        "ratio_undefined": float(len(r) - len(ok_r)),
                        "ratio_median": float(np.median(ok_r)) if len(ok_r) else math.nan,
                        "projection_weight_l2": float(after.projection_weight_l2.iloc[0]) if len(after) else 0.0}
                if len(row) != 1:
                    bad.append(f"{name} {u} row")
                    continue
                for k, v in want.items():
                    a = float(row.iloc[0][k])
                    if not close(a, v):
                        worst = max(worst, abs(a - v)) if not (math.isnan(a) or math.isnan(v)) else math.inf
                        bad.append(f"{name} {u} {k}")
        return not bad, ("cadence 0/25/125/500/1000/1250 x the same 64 audit frames, zero injection at update 0, ratio "
                         "recomputed with the 1e-12 convention, telemetry.csv rebuilt"), \
            f"problems {bad[:5] or 'none'}; undefined ratios {undefined}; max |diff| {worst:.1e}"

    report.guard("telemetry", telemetry)

    # ----- Rebuilt AP / IR-AP and strength --------------------------------------------------------------------------
    tasks = []
    picks = [("HYB-orig_h0", 50, "clean"), ("HYB-orig_h1", 20, "astig_D"), ("HYB-wf_h0", 50, "alpha105_E"),
             ("HYB-rp_h1", 50, "defocus_p_B"), ("IMG_h1", 50, "clean")]
    for f, b, c in picks:
        folder = job / "partitions" / f / e(b) / c
        tasks.append({"fn": "light", "label": f"decoded {f}/{e(b)} {c}", "cond": c, "kind": "own", "refined": True,
                      "path": job / "candidates" / f / e(b) / f"{c}.parquet", "saved": folder / "light.npz",
                      "full": True})
    for p, c in (("M-pe", "clean"), ("M-rp", "defocus_m_C")):
        folder = job / "partitions" / p / "e050" / c
        tasks.append({"fn": "light", "label": f"anchors {p}/e050 {c}", "cond": c, "kind": "own", "refined": False,
                      "path": job / "candidates" / p / "e050" / f"{c}.parquet", "saved": folder / "light.npz",
                      "full": True})
    for kind, f, b, mode in (("wrong", "HYB-orig_h0", 50, "refined"), ("mean", "HYB-wf_h1", 20, "refined"),
                             ("wrong", "M-pe-na", 50, "anchor"), ("mean", "M-b11", 50, "anchor")):
        path = job / "candidates" / f / e(b) / ("clean.parquet" if kind == "wrong" else "mean_map.parquet")
        tasks.append({"fn": "light", "label": f"{kind} {f}/{e(b)} {mode}", "cond": "clean", "kind": kind,
                      "refined": mode == "refined", "path": path,
                      "saved": job / "scoring" / f"{kind}__{f}__{e(b)}__{mode}__clean.npz"})
    for seed, variant, c in (("h0", "donor_tokens", "clean"), ("h1", "zero_injection", "astig_D"),
                             ("h0", "own", "defocus_m_C")):
        suffix = "" if variant == "own" else f"__{variant}"
        tasks.append({"fn": "light", "label": f"reliance {seed} {variant} {c}", "cond": c, "kind": "own",
                      "refined": True, "path": job / "candidates" / f"HYB-orig_{seed}" / "e050" / f"{c}{suffix}.parquet",
                      "saved": job / "scoring" / f"reliance__HYB-orig_{seed}__e050__{variant}__{c}.npz"})
    for src, lab in (("M-pe", "shifted"), ("IMG_h0", "base"), ("M-b2", "shifted")):
        tasks.append({"fn": "light", "label": f"shift {src} {lab}", "cond": "clean", "kind": "table", "refined": False,
                      "path": job / "candidates" / "shift" / src / f"{lab}.parquet", "keep": True,
                      "saved": job / "scoring" / f"shift__{src}__e050__{lab}__clean.npz"})
    for f, b, c in (("HYB-orig_h0", 50, "astig_D"), ("IMG_h1", 20, "clean")):
        tasks.append({"fn": "strength", "label": f"strength {f}/{e(b)} {c}", "src": f, "budget": b, "cond": c})
    with multiprocessing.get_context("fork").Pool(max(1, min(args.workers, len(tasks)))) as pool:
        results = pool.map(run_task, tasks, chunksize=1)
    bad = [f"{r['label']} {r['error']}".strip() for r in results if not r["worst"] <= TOL]
    report.add("AP / IR-AP and strength rebuilt from saved candidates and matches", not bad,
               f"{len(tasks)} sources (decoded fits, probes, controls, ablations, shift tables, strength) within {TOL:g}",
               f"max |diff| {max(r['worst'] for r in results):.1e}; failing {bad[:4] or 'none'}")

    # ----- Summary tables --------------------------------------------------------------------------------------------
    ev = Ev(job, snap3, conditions)

    def score_row(r: Any) -> dict[str, Any]:
        if r.seed == "mean":
            d = np.mean([ev.value(f"{r.arm}_{s}", r.budget, r.condition, r.angle, r.metric) for s in SEEDS], axis=0)
        else:
            d = ev.value(r.fit, r.budget, r.condition, r.angle, r.metric)
        return c2.summary_of(d)

    report.guard("scores.csv rebuilt", lambda: table_check(job, "scores.csv", score_row, KEYS5[:4]))

    def pair(left: str, right: str, get: Callable[[str], np.ndarray]) -> dict[str, Any]:
        return with_seeds(*seed_pair([get(f"{left}_{s}") for s in SEEDS], [get(f"{right}_{s}") for s in SEEDS]))

    def contrast_row(r: Any) -> dict[str, Any]:
        left, right = CONTRASTS[r.contrast]
        return pair(left, right, lambda f: ev.value(f, r.budget, r.condition, r.angle, r.metric))

    report.guard("contrasts.csv rebuilt", lambda: table_check(job, "contrasts.csv", contrast_row, KEYS7))

    def margin_row(r: Any) -> dict[str, Any]:
        own, wrong, mean = ev.margin(r.fit, r.budget, r.mode, r.angle, r.metric)
        return c2.summary_of(own - {"wrong_frame": wrong, "mean_map": mean, "max": np.fmax(wrong, mean)}[r.control])

    report.guard("content_margins.csv rebuilt", lambda: table_check(job, "content_margins.csv", margin_row, KEYS5))

    def m4(f: str, b: int) -> np.ndarray:
        own, wrong, mean = ev.margin(f, b, "refined", "4", "irap_px2")
        return own - np.fmax(wrong, mean)

    def i4(f: str, b: int) -> np.ndarray:
        return ev.flight[(f, b, "clean")]["4"]["irap_px2"]

    def mechanism() -> tuple[bool, str, str]:
        t = pd.read_csv(job / "mechanism.csv")
        t["contrast"] = t.contrast.fillna("")
        bad, count = 0, 0
        for r in t.itertuples(index=False):
            fn = m4 if r.quantity == "content_margin_irap_4mrad_clean" else i4
            if r.quantity == "recovery_beyond_img":
                mg = c2.summary_of(seed_pair([m4(f"HYB-orig_{s}", r.budget) for s in SEEDS],
                                             [m4(f"IMG_{s}", r.budget) for s in SEEDS])[0])
                ir = c2.summary_of(seed_pair([i4(f"HYB-orig_{s}", r.budget) for s in SEEDS],
                                             [i4(f"IMG_{s}", r.budget) for s in SEEDS])[0])
                bad += float(mg["low_95"] > 0 and ir["low_95"] > 0) != float(r.estimate)
            elif r.contrast == "":
                exp = c2.summary_of(fn(r.unit, r.budget))
                bad += not all(close(getattr(r, k), exp[k]) for k in KEYS5)
            else:
                exp = pair(*CONTRASTS[r.contrast], lambda f, fn=fn, b=r.budget: fn(f, b))
                bad += not all(close(getattr(r, k), exp[k]) for k in KEYS7)
            count += 1
        return bad == 0 and count > 0, "4 mrad margins, IR-AP, arm contrasts and the recovery flags rebuilt", \
            f"{count} rows; {bad} differ"

    report.guard("mechanism.csv rebuilt", mechanism)

    def strength_row(r: Any) -> dict[str, Any]:
        def get(f: str) -> np.ndarray:
            return ev.mix(lambda c: ev.strength[(f, r.budget, c)][r.metric], r.condition)

        return c2.summary_of(get(r.unit)) if r.contrast == "" else pair(*CONTRASTS[r.contrast], get)

    report.guard("strength.csv rebuilt", lambda: table_check(job, "strength.csv", strength_row, KEYS5))

    rel = st["reliance"]

    def rel_get(seed: str, variant: str, cond: str, angle: str, metric: str) -> np.ndarray:
        def one(c: str) -> np.ndarray:
            return ev.light[f"reliance__HYB-orig_{seed}__e050__{variant}__{c}"][angle][metric]

        return sum(w * one(c) for c, w in WEIGHTS.items()) if cond == COMPOSITE else one(cond)

    def reliance_row(r: Any) -> dict[str, Any]:
        if r.seed == "mean":
            return c2.summary_of(np.mean([rel_get(s, r.variant, r.condition, r.angle, r.metric) for s in SEEDS],
                                         axis=0))
        return c2.summary_of(rel_get(r.seed, r.variant, r.condition, r.angle, r.metric))

    def reliance_contrast_row(r: Any) -> dict[str, Any]:
        other = r.contrast.removeprefix("own - ")
        return with_seeds(*seed_pair([rel_get(s, "own", r.condition, r.angle, r.metric) for s in SEEDS],
                                     [rel_get(s, other, r.condition, r.angle, r.metric) for s in SEEDS]))

    report.guard("reliance.csv rebuilt", lambda: table_check(job, "reliance.csv", reliance_row, KEYS5[:4]))
    report.guard("reliance_contrasts.csv rebuilt", lambda: table_check(job, "reliance_contrasts.csv",
                                                                       reliance_contrast_row, KEYS7))

    def probe_light(src: str, cond: str, angle: str, metric: str) -> np.ndarray:
        if src == "IMG_h0":
            return ev.mix(lambda c: ev.light[f"own__IMG_h0__e050__anchor__{c}"][angle][metric], cond)
        return ev.light_of(src, 50, cond, angle, metric)

    def probe_row(r: Any) -> dict[str, Any]:
        if r.kind == "decoded":
            return c2.summary_of(ev.value(r.source, 50, r.condition, "all", r.metric))
        return c2.summary_of(probe_light(r.source, r.condition, r.angle, r.metric))

    def probe_contrast_row(r: Any) -> dict[str, Any]:
        a, b = r.contrast.split(" - ")
        d = probe_light(a, r.condition, r.angle, r.metric) - probe_light(b, r.condition, r.angle, r.metric)
        return with_seeds(d, [float(d[0])])

    report.guard("probe_scores.csv rebuilt", lambda: table_check(job, "probe_scores.csv", probe_row, KEYS5[:4]))
    report.guard("probe_contrasts.csv rebuilt", lambda: table_check(job, "probe_contrasts.csv", probe_contrast_row,
                                                                    KEYS5))

    def shift_row(r: Any) -> dict[str, Any]:
        def sh(src: str, lab: str) -> np.ndarray:
            return ev.light[f"shift__{src}__e050__{lab}__clean"][r.angle][r.metric]

        base, moved = sh(r.source, "base"), sh(r.source, "shifted")
        d = {"unshifted": base, "shifted": moved, "response": moved - base,
             "response_minus_IMG": (moved - base) - (sh("IMG_h0", "shifted") - sh("IMG_h0", "base"))}[r.quantity]
        return c2.summary_of(d)

    report.guard("shift.csv rebuilt", lambda: table_check(job, "shift.csv", shift_row, KEYS5))

    def strata() -> tuple[bool, str, str]:
        vis = pd.read_parquet(a2 / "visibility.parquet", columns=["condition", "frame_index", "ordinal", "tag"])
        edges = np.asarray(plan_2a["settings"]["factors"]["nn_spacing_px"], np.float64)
        conds = ["clean", *WEIGHTS]
        sel, fam_ref = {}, {}
        for c in conds:
            t = ref_tables[c]
            fi = t.frame_index.to_numpy(np.int64)
            v = vis[vis.condition == c]
            if not (np.array_equal(v.frame_index.to_numpy(), fi) and np.array_equal(v.ordinal.to_numpy(),
                                                                                     t.ordinal.to_numpy())):
                raise ValueError(f"{c}: visibility rows differ from the references")
            tag = v.tag.to_numpy(np.int64)
            sep = np.concatenate([c3b.separation(r, edges) for r in refs[c]])
            angle = frames[c].nominal_alpha_mrad.to_numpy(np.int64)[fi]
            fam_ref[c] = frames[c].family_index.to_numpy(np.int64)[fi]
            s = []
            for a in ("all", "4"):
                on = np.ones(len(t), bool) if a == "all" else angle == int(a)
                s += [("tag", "all", a, on)] + [("tag", name, a, on & (tag == k)) for k, name in enumerate(c3b.TAGS)]
                s += [("separation", b, a, on & (sep == b)) for b in sorted(set(sep.tolist()))]
            sel[c] = s
        saved = pd.read_csv(job / "recall_by_stratum.csv", dtype={"angle": str, "stratum": str},
                            keep_default_na=False, na_values={"estimate": [""], "low_95": [""], "high_95": [""]})
        rebuilt = {}
        units = [(f, b) for f in FITS for b in (20, 50)] + [(p, 50) for p in M_SOURCES]
        for name, b in units:
            root = snap3 / "partitions" / ("IMG" if name == "IMG_h0" else "H0") if name in ("IMG_h0", B2) else \
                job / "partitions" / name
            d = {}
            for c in conds:
                t = pd.read_parquet(root / e(b) / c / "matches.parquet", columns=["protocol", "ref"])
                hit = np.zeros(len(ref_tables[c]), bool)
                hit[t.ref[t.protocol.astype(str) == "op_px2"].to_numpy(np.int64)] = True
                for kind, label, a, on in sel[c]:
                    num = m_all @ np.bincount(fam_ref[c][on & hit], minlength=7)
                    den = m_all @ np.bincount(fam_ref[c][on], minlength=7)
                    with np.errstate(invalid="ignore", divide="ignore"):
                        d[(c, kind, label, a)] = np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)
            for (c, kind, label, a), v in list(d.items()):
                if c != "clean":
                    continue
                rebuilt[(name, b, "clean", kind, label, a)] = v
                rebuilt[(name, b, COMPOSITE, kind, label, a)] = sum(w * d[(cc, kind, label, a)]
                                                                    for cc, w in WEIGHTS.items())
        bad = 0
        for r in saved.itertuples(index=False):
            key = (r.unit, int(r.budget), r.condition, r.kind, r.stratum, r.angle)
            if key not in rebuilt:
                bad += 1
                continue
            exp = c2.summary_of(rebuilt[key])
            bad += not all(close(getattr(r, k), exp[k]) for k in KEYS5[:4])
        return bad == 0 and len(saved) == len(rebuilt), ("operating-point recall by Stage 2A tag and overlap stratum "
                                                         "rebuilt from the saved matches"), \
            f"{len(saved)} saved rows, {len(rebuilt)} rebuilt; {bad} differ"

    report.guard("recall_by_stratum.csv rebuilt", strata)

    # ----- The registered D reading -----------------------------------------------------------------------------------
    rec = json.loads((job / "decision_inputs.json").read_text())

    def readings() -> tuple[bool, str, str]:
        bad, shown = [], []
        for b in (20, 50):
            def row(label: str, metric: str, b: int = b) -> dict[str, Any]:
                def get(fit: str, metric: str = metric, b: int = b) -> np.ndarray:
                    return ev.value(fit, b, COMPOSITE, "all", metric)

                s = pair(*CONTRASTS[label], get)
                return {"estimate": s["estimate"], "low_95": s["low_95"], "high_95": s["high_95"],
                        "seeds": [s["seed0"], s["seed1"]]}

            c = {"delta_IMG": row("delta_IMG", rules["primary"]), "delta_rp": row("delta_rp", rules["primary"]),
                 "delta_wf": row("delta_wf", rules["primary"]), "ap": row("delta_IMG", rules["ap_metric"]),
                 "weakest": row("delta_IMG", rules["weakest_metric"])}
            reading, labels = d_reading(c, rules)
            got = rec["budgets"][e(b)]
            if got["reading"] != reading or got["labels"] != labels:
                bad.append(f"{e(b)} reading {got['reading']} {got['labels']} vs {reading} {labels}")
            for k, v in c.items():
                g = got["contrasts"][k]
                if not all(close(g[f], v[f]) for f in ("estimate", "low_95", "high_95")) or \
                        not all(close(x, y) for x, y in zip(g["seeds"], v["seeds"], strict=True)):
                    bad.append(f"{e(b)} {k} values")
            mg = c2.summary_of(seed_pair([m4(f"HYB-orig_{s}", b) for s in SEEDS], [m4(f"IMG_{s}", b) for s in SEEDS])[0])
            ir = c2.summary_of(seed_pair([i4(f"HYB-orig_{s}", b) for s in SEEDS], [i4(f"IMG_{s}", b) for s in SEEDS])[0])
            if rec["recovery_4mrad"][e(b)]["recovery_beyond_img"] != bool(mg["low_95"] > 0 and ir["low_95"] > 0):
                bad.append(f"{e(b)} recovery")
            shown.append(f"{e(b)} {reading} {labels}")
        decision = json.loads((job / "decision.json").read_text())
        if decision["scientific_decision"] != "PENDING" or decision["readings"] != \
                {k: {"reading": v["reading"], "labels": v["labels"]} for k, v in rec["budgets"].items()}:
            bad.append("decision.json")
        if rec["primary_budget"] != "e050" or rec["budgets"]["e050"]["role"] != "primary":
            bad.append("primary budget")
        return not bad, "D at e050 (primary) and e020 rebuilt by the freeze r2 rule; 4 mrad recovery; decision PENDING", \
            f"{'; '.join(shown)}; problems {bad[:4] or 'none'}"

    report.guard("D readings rebuilt", readings)

    # ----- Seed similarity, cost, prediction audit ---------------------------------------------------------------------
    def similarity() -> tuple[bool, str, str]:
        folder = job / "seed_similarity"
        t = pd.read_csv(folder / "tensors.csv")
        summary = json.loads((folder / "summary.json").read_text())
        enc = json.loads((v2 / "encoders.json").read_text())
        bad = [m for m, d in summary["digests"].items() if m not in enc or enc[m]["state"] != d]
        if sorted(summary["digests"]) != sorted(st["seed_similarity"]["encoders"]):
            bad.append("encoder set")
        layers = pd.read_csv(folder / "layers.csv")
        tok = pd.read_csv(folder / "tokens.csv")
        for pair_, g in t.groupby("pair"):
            fl = g[g.floating.astype(bool)]
            for scope, rows in (("all", fl), ("adapted", fl[fl.adapted.astype(bool)])):
                want = pooled(rows)
                got = summary["summary"][pair_][scope]
                if not all(close(got[k], v) for k, v in want.items()):
                    bad.append(f"{pair_} {scope}")
            for layer, lg in fl.groupby("layer"):
                want = pooled(lg)
                got = layers[(layers.pair == pair_) & (layers.layer == layer)]
                if len(got) != 1 or not all(close(got.iloc[0][k], v) for k, v in want.items()):
                    bad.append(f"{pair_} {layer}")
        if len(summary["pairs"]) != 6 or not ((tok.cosine_min >= -1 - 1e-9) & (tok.cosine_max <= 1 + 1e-9)).all():
            bad.append("pairs or cosine range")
        return not bad, ("pooled and per-layer relative L2 rebuilt from tensors.csv; encoder digests = archive; "
                         "6 pairs; cosines in [-1, 1]"), f"problems {bad[:4] or 'none'}"

    report.guard("seed similarity", similarity)

    def cost() -> tuple[bool, str, str]:
        c = json.loads((job / "inference_cost.json").read_text())
        s = c["seconds_per_frame"]
        g = c["analytic_GMAC_per_frame"]
        img = (3 * 32 * 9 + 6 * 32 * 32 * 9 + 32 * 4) * 65536 / 1e9
        ok = all(math.isfinite(v) and v > 0 for v in s.values()) and close(g["IMG"], img) and \
            abs(g["DINO_to_block2"] - 1.618) < 0.001 and close(g["HYB_truncated"], g["IMG"] + g["token_branch"]
                                                               + g["DINO_to_block2"])
        return ok, "finite positive timings; analytic GMAC recomputed", \
            f"{ {k: round(v * 1e3, 3) for k, v in s.items()} } ms/frame; IMG {g['IMG']:.2f} GMAC"

    report.guard("inference cost", cost)

    def audit() -> tuple[bool, str, str]:
        t = pd.read_csv(job / "prediction_audit.csv")
        nonfinite = int(t[["nonfinite_center", "nonfinite_offset", "nonfinite_strength"]].fillna(0).to_numpy().sum())
        outside = 0
        for f, b, c in (("HYB-orig_h1", 50, "clean"), ("M-pe-na", 50, "astig_D"), ("HYB-orig_h0", 50,
                                                                                   "alpha105_E__zero_injection")):
            tab = pd.read_parquet(job / "candidates" / f / e(b) / f"{c}.parquet")
            a = frames[c.split("__")[0]].semiangle_effective_mrad.to_numpy(np.float64)[tab.frame_index.to_numpy()]
            for u in np.unique(a):
                s = a == u
                outside += int((~c2.eligible(float(u))[tab.anchor_row.to_numpy()[s], tab.anchor_col.to_numpy()[s]]).sum())
        own = t[t.variant == "own"]
        rows_ok = len(own) == (len(FITS) * 2 + 5) * len(conditions) and \
            len(t[t.variant.isin(VARIANTS[1:])]) == 2 * 2 * len(rel["conditions"])
        return nonfinite == 0 and outside == 0 and rows_ok and int(t.anchors_outside_mask.fillna(0).sum()) == 0, \
            "finite maps; anchors inside the A7 mask (recounted on 3 tables); every map row present", \
            f"non-finite {nonfinite}; outside {outside}; rows {len(t)}"

    report.guard("prediction audit", audit)

    if args.notebook is not None:
        report.guard("executed notebook", lambda: c1.notebook_check(args.notebook))
        text = args.notebook.read_text()
        report.add("notebook rendered from this job", str(job) in text, f"outputs name {job}",
                   "named" if str(job) in text else "not named")
        missing = [f for f in FIGURES if not (job / "figures" / f"{f}.png").exists()]
        report.add("Stage 3C figures exported", not missing, f"{len(FIGURES)} figures", f"missing {missing}")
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
