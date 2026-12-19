"""Independent checker for V3 Stage 3D evidence (protocol 3D-F1; run as ``python -I``; never imports
``dinoexplora_pilot``).

It reads only the saved job folder, design freeze r1, the snapshots and inputs the plan pins (probe frame table, V1
manifest rows of the train and validation splits, the V2 challenge manifest, HDF5 stacks) and the executed notebook.
The ranked matcher, the rule reconstruction and the keyed count draw are those of the Stage 1A, 2A and replay r3
checkers beside this file (loaded by path); the correlation, the transform, the template library, the keyed samples,
the audit classes, the branch rule, the aliases, the fitting order and the three conclusions are reimplemented here
from freeze r1. The checks follow DESIGN Section 15:

- V1 pins and input digests; manifest reads filtered to train/validation; no fresh family or test row;
- V2 independent correlation, transform, count draw and key derivation: s and a from all 3,150 clean training maps;
  Z of the 64 keyed frames of every population within 1e-6; M digests equal;
- V3 audit classes recomputed from the stored metrics; branch, fits, partitions and aliases rebuilt by rule;
- V4 every fit's batch order recomputed; the 25-update fit-check record (B1, B2, B4);
- V5 two keyed partitions re-matched and re-scored from their stored candidates (B1, B2, B4);
- V6 the primary contrast and its interval recomputed from the scorer's draws (1e-12) (B1, B2, B4);
- V7 one arm-condition's B50 row recomputed with the replay checker (B1, B2, B4);
- V8 known answers: IMG operating rows = replay r3 (bitwise), display values (B1, B2, B4);
- V9 the three conclusions and the recommendation rebuilt by rule (B1, B2, B4).

B0 and B3 runs check V1-V3 and the stop record only. Writes ``<job>/independent_check/{checks.csv,summary.json}``;
exit status 0 only if every check passed.

.. code-block:: python

    # python -I verification/v3_check_stage03d.py /abs/reports/v3/stage_03d/job_123 --notebook /abs/x.ipynb
"""

import argparse
import hashlib
import importlib.util
import io
import json
import math
import multiprocessing
import sys
import time
from collections.abc import Mapping, Sequence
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
    # Registered by name so that forked pool workers can unpickle the sibling's task functions.
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


crp = _sibling("v3_check_stage03c_replay")
c1, c2 = crp.c1, _sibling("v3_check_stage02")
CONDITIONS = ("clean", "nominal_counted", "defocus_p_B", "defocus_m_C", "astig_D", "alpha105_E")
PHYSICAL = ("defocus_p_B", "defocus_m_C", "astig_D", "alpha105_E")
WEIGHTS = c1.WEIGHTS
COMPOSITE = "physical_mean"
SEEDS = ("h0", "h1")
N_DRAWS, N_FAMILIES = 2000, 7
PRIMARY = "irap_px2__frame_balanced__linear"
RULES = ("B25", "B50", "B100", "B650", "R050", "END")
# The replay checker's rule list names the r3 caps; Stage 3D's frozen caps are B25, B50, B100 and B650.
crp.RULES = RULES
POPULATIONS = ("train", *CONDITIONS)
SWAP = {"defocus_p_B": "defocus_m_C", "defocus_m_C": "defocus_p_B"}
# Channel-3 kernels each audit population must have (freeze r1 A1-A7): swap only for A5, nominal only for A7.
KERNELS = {p: ("fixed", "angle", "matched", *(("swap",) if p in ("astig_D", *SWAP) else ()),
               *(("nominal",) if p == "alpha105_E" else ())) for p in POPULATIONS}
CLEAN = ("identical", "redundant")
N_CHECKS = 12
GROUPS_3D = {"channel", "audit", "branch", "matrix", "decision", "coverage", "fit", "dry_run"}
FIGURES = ("3d_audit", "3d_curves", "3d_contrasts", "3d_crops", "3d_transitions")
TOL = 1e-9
CTX: dict[str, Any] = {}


# ---------------------------------------------------------------------------------------------------------------------
# Independent implementations (freeze r1)
# ---------------------------------------------------------------------------------------------------------------------


def fingerprint(value: object) -> str:
    """SHA-256 of canonical JSON (sorted keys, compact separators)."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def stream_rng(stream: str, seed: int, rank: int, *key: Any) -> np.random.Generator:
    """The V1 keyed stream: PCG64 from the first 16 bytes (little-endian) of the SHA-256 of the joined key."""
    text = ":".join(["pilot-views-v1", stream, str(int(seed)), str(int(rank)), *map(str, key)])
    return np.random.default_rng(int.from_bytes(hashlib.sha256(text.encode()).digest()[:16], "little"))


def epoch_order(ids: Sequence[str], order_seed: int, epoch: int) -> list[str]:
    """One epoch's fitting order: the keyed permutation of the sorted frame IDs."""
    ids = sorted(ids)
    return [ids[i] for i in stream_rng("order", order_seed, 0, "probe-fit", epoch).permutation(len(ids))]


def batch_digests(ids: Sequence[str], order_seed: int, batch: int, epochs: int) -> list[str]:
    """Every update's batch fingerprint over ``epochs`` epochs."""
    out = []
    for epoch in range(epochs):
        order = epoch_order(ids, order_seed, epoch)
        out += [fingerprint(order[b:b + batch]) for b in range(0, len(order), batch)]
    return out


def correlate(meas: np.ndarray, probe: np.ndarray) -> np.ndarray:
    """Hybrid correlation (power 0.85) of a linear frame with a unit-sum kernel centred on pixel (128, 128)."""
    k = np.roll(probe.astype(np.float64) / probe.astype(np.float64).sum(), (-128, -128), axis=(0, 1))
    spec = np.fft.fft2(meas.astype(np.float64)) * np.conj(np.fft.fft2(k))
    return np.fft.ifft2(spec / np.maximum(np.abs(spec), np.finfo(np.float64).tiny) ** 0.15).real


def transform(c: np.ndarray, s: float, a: float) -> np.ndarray:
    """Z = asinh(C / s) / a in float64, one cast to float32."""
    return (np.arcsinh(np.asarray(c, np.float64) / s) / a).astype(np.float32)


def classify(rel: np.ndarray, identical: np.ndarray, tau_round: float, tau_info: float) -> dict[str, Any]:
    """First match: identical, redundant (max <= tau_round), distinguishable (p95 >= tau_info), ambiguous."""
    rel = np.asarray(rel, np.float64)
    identical = np.asarray(identical, bool)
    finite = bool(np.isfinite(rel).all())
    mx = float(rel.max()) if finite else math.nan
    p95 = float(np.percentile(rel, 95)) if finite else math.nan
    if not finite:
        cls = "ambiguous"
    elif identical.all():
        cls = "identical"
    elif mx <= tau_round:
        cls = "redundant"
    elif p95 >= tau_info:
        cls = "distinguishable"
    else:
        cls = "ambiguous"
    return {"class": cls, "n": len(rel), "n_identical": int(identical.sum()), "max_rel_l2": mx, "p95_rel_l2": p95,
            "finite": finite}


def branch_of(integrity: Mapping[str, bool], classes: Mapping[str, Mapping[str, Any]]) -> tuple[str, bool]:
    """Freeze r1 Section 6 in order B0, B3, B4, B2, B1; returns the branch and whether a matched claim is allowed."""
    if not all(integrity.values()) or not all(c.get("finite", True) for c in classes.values()):
        return "B0", False
    if classes["A1-train"]["class"] != "identical":
        return "B3", False
    if classes["A2"]["class"] != "distinguishable":
        return "B4", False
    a3 = any(classes[f"A3/{c}"]["class"] == "distinguishable" for c in CONDITIONS)
    clean = all(classes[k]["class"] in CLEAN for k in ("A4", "A5a", "A5b/defocus_p_B", "A5b/defocus_m_C"))
    return ("B2", True) if a3 and clean else ("B1", False)


def aliases_of(parts: Sequence[Mapping[str, Any]], classes: Mapping[str, Mapping[str, Any]]) -> list[tuple[str, str]]:
    """Same weights and bitwise channel 3 on every frame (A3 identical for Matched/Angle; A7 for Nominal/Angle);
    never to an alias."""
    same = {(c, "matched", "angle") for c in CONDITIONS if classes[f"A3/{c}"]["class"] == "identical"}
    if classes["A7"]["class"] == "identical":
        same.add(("alpha105_E", "nominal", "angle"))
    out: list[tuple[str, str]] = []
    for i, p in enumerate(parts):
        for q in parts[:i]:
            if (p["weights"] == q["weights"] and p["condition"] == q["condition"] and p["kernel"] and q["kernel"]
                    and (p["kernel"] == q["kernel"] or (p["condition"], p["kernel"], q["kernel"]) in same
                         or (p["condition"], q["kernel"], p["kernel"]) in same)
                    and q["id"] not in {a for a, _ in out}):
                out.append((p["id"], q["id"]))
                break
    return out


def summary(d: np.ndarray) -> dict[str, Any]:
    """Point (row 0), 2.5/97.5% over the finite resample rows 1..2000, families with a positive value."""
    rest = d[1:N_DRAWS + 1]
    ok = rest[np.isfinite(rest)]
    low, high = np.quantile(ok, [0.025, 0.975]) if len(ok) else (math.nan, math.nan)
    return {"estimate": float(d[0]), "low_95": float(low), "high_95": float(high),
            "families_positive": int(np.sum(d[N_DRAWS + 1:] > 0))}


def paired(left: Sequence[np.ndarray], right: Sequence[np.ndarray]) -> dict[str, Any]:
    """Seed-paired contrast: per-row mean over seeds of left minus right, with each seed's point."""
    diffs = [np.asarray(a, np.float64) - np.asarray(b, np.float64) for a, b in zip(left, right, strict=True)]
    return {**summary(np.mean(diffs, axis=0)), "seeds": [float(x[0]) for x in diffs]}


def finite_flags(frames: pd.DataFrame) -> list[str]:
    """A8 problems: an applicable kernel whose finite flag is not True, or a flag for a kernel that does not apply."""
    problems = []
    for pop, g in frames.groupby("population"):
        for col in [c for c in frames.columns if c.startswith("z_") and c.endswith("_finite")]:
            kernel = col.removeprefix("z_").removesuffix("_finite")
            if kernel in KERNELS[pop] and not as_bool(g[col]).all():
                problems.append(f"{pop} {kernel}: {int((~as_bool(g[col])).sum())} not finite or missing")
            elif kernel not in KERNELS[pop] and g[col].notna().any():
                problems.append(f"{pop} {kernel}: flag present for a kernel that does not apply")
        missing = [k for k in KERNELS[pop] if f"z_{k}_finite" not in frames.columns]
        problems += [f"{pop} {k}: no flag" for k in missing]
    return problems


def as_bool(values: pd.Series) -> np.ndarray:
    """Booleans saved as bool, or as text in a CSV column that also holds blanks."""
    return np.array([v is True or v is np.True_ or str(v) == "True" for v in values], bool)


def _ge(x: float, v: float) -> bool:
    return bool(np.isfinite(x) and x >= v)


def _gt(x: float, v: float) -> bool:
    return bool(np.isfinite(x) and x > v)


def _lt(x: float, v: float) -> bool:
    return bool(np.isfinite(x) and x < v)


def overall(r: Mapping[str, Mapping[str, Any]], rate: bool) -> str:
    """r1 Section 8.2: ADVANCE needs all eight; IR-AP high < 0.010 is NO_MEANINGFUL_GAIN; else INCONCLUSIVE."""
    if _lt(r["irap"]["high_95"], 0.010):
        return "NO_MEANINGFUL_GAIN"
    ok = (_ge(r["irap"]["estimate"], 0.010) and all(_gt(s, 0) for s in r["irap"]["seeds"])
          and _gt(r["irap"]["low_95"], 0) and _gt(r["ap"]["low_95"], -0.010) and _gt(r["weak"]["low_95"], -0.03)
          and _gt(r["strong"]["low_95"], -0.03) and _lt(r["mae"]["high_95"], 0.05) and rate)
    return "ADVANCE" if ok else "INCONCLUSIVE"


def practical(r: Mapping[str, Any], rate: bool) -> str:
    """V3.8: +0.03 intensity-weighted recall, both seeds and the lower bound above 0, rate-matched, unexhausted."""
    if _ge(r["estimate"], 0.03) and all(_gt(s, 0) for s in r["seeds"]) and _gt(r["low_95"], 0) and rate:
        return "PRACTICAL_GAIN"
    return "NO_PRACTICAL_GAIN" if _lt(r["high_95"], 0.03) and rate else "UNRESOLVED"


def recommend(branch: str, labels: Mapping[str, Mapping[str, str]], support: Mapping[str, bool],
              matched: bool) -> tuple[str, bool]:
    """Freeze r1 Section 11 map and the weak-peak qualifier: (recommended arm, weak-peak replacement)."""
    primary = {"B1": "C1", "B2": "C4", "B4": "C2"}[branch]
    cid_of = {"IMG-Angle": "C1", "IMG-Fixed": "C2", "IMG-Matched": "C4"}
    if labels[primary]["overall"] != "ADVANCE":
        return "RETAIN_IMG", False
    if branch == "B4":
        arm = "IMG-Fixed"
    elif branch == "B2" and support.get("C5") and support.get("C6") and matched:
        arm = "IMG-Matched"
    elif branch == "B2" and labels["C1"]["overall"] != "ADVANCE":
        return "RETAIN_IMG", False
    elif support.get("C3"):
        arm = "IMG-Angle"
    elif labels["C2"]["overall"] == "ADVANCE":
        arm = "IMG-Fixed"
    else:
        arm = "IMG-Angle"
    lab = labels[cid_of[arm]]
    return arm, lab["overall"] == "ADVANCE" and lab["weak"] == "WEAK_RECOVERY"


# ---------------------------------------------------------------------------------------------------------------------
# Stacks and channel 3
# ---------------------------------------------------------------------------------------------------------------------


def read_stack(path: str, digest: str, meas_key: str = "dataMeas", probe_key: str = "dataProbe"
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """dataMeas (H, W, T), dataProbe and the thicknesses from bytes whose SHA-256 equals the manifest."""
    import h5py

    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{path}: bytes differ from the manifest")
    with h5py.File(io.BytesIO(data), "r") as f:
        return f[meas_key][()], f[probe_key][()], np.asarray(f["thicknesses"][()]).astype(np.int64)


_STACKS: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}


def stack(view: Mapping[str, Any]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-process cache of verified stacks (cleared above 48 stacks)."""
    key = str(view["path"])
    if key not in _STACKS:
        if len(_STACKS) > 48:
            _STACKS.clear()
        _STACKS[key] = read_stack(key, view["file_sha256"], view["meas_key"], view["probe_key"])
    return _STACKS[key]


def plane(view: Mapping[str, Any]) -> tuple[np.ndarray, float]:
    """The clean float32 plane at the view's depth index (thickness checked) and the stack's own probe sum."""
    meas, probe, thick = stack(view)
    i = int(view["depth_index"])
    if int(thick[i]) != int(view["depth_A"]):
        raise ValueError(f"{view['view_id']}: depth index {i} holds {thick[i]} A")
    probe_sum = float(probe.sum(dtype=np.float64))
    if probe_sum != float(view["probe_sum"]):
        raise ValueError(f"{view['view_id']}: probe sum differs from the manifest")
    return np.ascontiguousarray(meas[:, :, i].astype(np.float32)), probe_sum


def own_probe(view: Mapping[str, Any]) -> np.ndarray:
    """The view's own dataProbe."""
    return stack(view)[1]


def template(alpha: float) -> np.ndarray:
    """The library template at the key within 1e-9 mrad of ``alpha`` (exactly one)."""
    keys = [k for k in CTX["library"] if abs(k - float(alpha)) <= 1e-9]
    if len(keys) != 1:
        raise ValueError(f"{alpha} mrad matches {len(keys)} library keys")
    return own_probe(CTX["library"][keys[0]])


def kernels(pop: str, view: Mapping[str, Any], partner: Mapping[str, Any] | None) -> dict[str, np.ndarray]:
    """The kernels of one frame of a population (freeze r1 Section 5)."""
    out = {"fixed": template(2.0), "angle": template(view["semiangle_effective_mrad"]), "matched": own_probe(view)}
    if pop == "alpha105_E":
        out["nominal"] = template(view["nominal_alpha_mrad"])
    if partner is not None:
        out["swap"] = own_probe(partner)
    return out


def measured(pop: str, view: Mapping[str, Any]) -> np.ndarray:
    """M: the clean plane (training, clean) or the original keyed count draw (counted conditions)."""
    clean, probe_sum = plane(view)
    if pop in ("train", "clean"):
        return clean
    rng = c2.keyed_rng("physical-transfer-evaluation", CTX["count_seed"], pop, view["logical_id"])
    return c2.counted(clean, probe_sum, CTX["dose"], rng)


def abs_maps_task(views: Sequence[Mapping[str, Any]]) -> list[np.ndarray]:
    """|C| of the fixed and angle kernels on clean training frames (float64, flattened)."""
    out = []
    for v in views:
        m, _ = plane(v)
        out.append(np.abs(correlate(m, template(2.0))).ravel())
        out.append(np.abs(correlate(m, template(v["semiangle_effective_mrad"]))).ravel())
    return out


def sample_task(task: Mapping[str, Any]) -> dict[str, Any]:
    """One sampled frame: M digest and max |Z - production| per kernel."""
    try:
        m = measured(task["pop"], task["view"])
        ks = kernels(task["pop"], task["view"], task["partner"])
        diff = {k: float(np.max(np.abs(transform(correlate(m, p), CTX["s"], CTX["a"]).astype(np.float64)
                                       - task["z"][k].astype(np.float64)))) for k, p in ks.items()}
        return {"key": (task["pop"], task["index"]), "m_sha256": hashlib.sha256(m.tobytes()).hexdigest(),
                "diff": diff, "kernels": sorted(ks), "error": ""}
    except Exception as error:  # noqa: BLE001 - recorded as a failure
        return {"key": (task["pop"], task["index"]), "m_sha256": "", "diff": {}, "kernels": [],
                "error": f"{type(error).__name__}: {error}"}


# ---------------------------------------------------------------------------------------------------------------------
# Views (label-free identity tables, rebuilt here)
# ---------------------------------------------------------------------------------------------------------------------


def load_views(inputs: Mapping[str, Any]) -> dict[str, Any]:
    """Training baseline views, library views and the development rows of every condition, in production order."""
    v1 = pd.read_parquet(inputs["v1_manifest_path"], filters=[("split", "in", ["train", "validation"])])
    train_all = v1[v1.split == "train"]
    train = train_all[(train_all.slot.astype(str) == "0") & (train_all.role == "baseline")]
    train = train.sort_values("logical_id").reset_index(drop=True)
    library = train_all[train_all.role == "alpha105_E"]
    dev = v1[v1.split == "validation"].sort_values("logical_id").reset_index(drop=True)
    ids = dev.logical_id.tolist()
    challenge = pd.read_parquet(inputs["challenge_path"])
    rows = {"clean": dev, "nominal_counted": dev}
    for c in PHYSICAL:
        rows[c] = challenge[challenge.role == c].set_index("logical_id", drop=False).loc[ids].reset_index(drop=True)
    stacks = pd.concat([train, library], ignore_index=True).drop_duplicates("path")
    lib = {}
    for alpha, g in stacks.groupby("semiangle_effective_mrad"):
        lib[float(alpha)] = g.sort_values(["family_id", "uuid", "path"]).iloc[0].to_dict()
    return {"train": train, "rows": rows, "library": lib, "splits": sorted(set(v1.split)),
            "train_families": set(train.family_id), "dev_families": set(dev.family_id), "n_library": len(library)}


def partner_of(pop: str, rows: pd.DataFrame, all_rows: Mapping[str, pd.DataFrame], i: int) -> dict[str, Any] | None:
    """A5 swap view: astig_D, the first frame of the next specimen (cyclic sorted family_id) at the same nominal
    angle; defocus, the opposite-sign view of the same logical frame."""
    if pop == "astig_D":
        fams = sorted(set(rows.family_id))
        r = rows.iloc[i]
        nxt = fams[(fams.index(r.family_id) + 1) % len(fams)]
        sel = rows[(rows.family_id == nxt) & (rows.nominal_alpha_mrad.astype(float) == float(r.nominal_alpha_mrad))]
        return sel.iloc[0].to_dict()
    if pop in SWAP:
        return all_rows[SWAP[pop]].iloc[i].to_dict()
    return None


# ---------------------------------------------------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------------------------------------------------


def main(argv: Sequence[str] | None = None) -> int:
    """Run every check on one Stage 3D job folder."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("job", type=Path, help="absolute reports/v3/stage_03d/job_<id>")
    parser.add_argument("--notebook", type=Path, default=None, help="executed master notebook")
    parser.add_argument("--workers", type=int, default=8, help="forked worker processes")
    parser.add_argument("--out", type=Path, default=None, help="output folder (default <job>/independent_check)")
    args = parser.parse_args(argv)
    started = time.time()
    job = args.job.resolve()
    project = job.parents[3]
    out = args.out.resolve() if args.out else job / "independent_check"
    out.mkdir(parents=True, exist_ok=True)
    report = c1.Report()
    report.add("production package not imported", "dinoexplora_pilot" not in sys.modules, "absent",
               "absent" if "dinoexplora_pilot" not in sys.modules else "imported")

    # ----- Status, freeze, receipt -----------------------------------------------------------------------------------
    plan = json.loads((job / "plan.json").read_text())
    st = plan["settings"]
    identity = c1.plan_identity(plan)
    stage = json.loads((job / "stage.json").read_text())
    report.add("job engineering status", stage["engineering"] == "PASS", "PASS", stage["engineering"])
    prod = pd.read_csv(job / "checks.csv")
    report.add("production checks", bool(prod.status.isin(["PASS", "NOT_APPLICABLE"]).all()) and len(prod) == N_CHECKS,
               f"{N_CHECKS} rows, PASS or NOT_APPLICABLE", f"{prod.status.value_counts().to_dict()}")
    freeze = Path(st["freeze"]["folder"])
    fsums = crp.manifest(freeze)

    def freeze_check() -> tuple[bool, str, str]:
        ok = c1.sha256(freeze / "SHA256SUMS") == st["freeze"]["sha256sums_sha256"] and all(
            c1.sha256(freeze / f) == h for f, h in fsums.items()) and len(fsums) >= 6
        return ok, "freeze r1 SHA256SUMS = plan pin; every listed file equals its entry", f"{len(fsums)} files, {ok}"

    report.guard("V1 freeze r1 pinned", freeze_check)
    matrix = json.loads((freeze / "matrix.json").read_text())
    rules = json.loads((freeze / "decision_rules.json").read_text())
    sources = json.loads((freeze / "sources.json").read_text())
    tol = rules["audit"]["tolerances"]
    receipt_path = job / "audit" / "branch_receipt.json"
    receipt = json.loads(receipt_path.read_text())
    audit_step = json.loads((job / "receipts" / "audit.json").read_text())
    branch = receipt["branch"]
    run = matrix["branches"][branch]["action"] == "run"
    report.add("receipt sealed in the audit step", audit_step["receipt_sha256"] == c1.sha256(receipt_path)
               and audit_step["plan_sha256"] == identity == receipt["plan_sha256"]
               and receipt["freeze_sha256sums"] == st["freeze"]["sha256sums_sha256"] and audit_step["branch"] == branch
               and receipt["protocol_id"] == "3D-F1", "receipt digest in the audit receipt; plan and freeze bound",
               f"branch {branch}")
    fx = pd.read_csv(job / "fixtures.csv")
    groups = set(fx.group)
    report.add("production fixtures", bool((fx.status == "PASS").all()) and GROUPS_3D <= groups
               and {"replay_r3", "metrics"} <= groups and receipt["fixtures"]["passed"] == receipt["fixtures"]["total"]
               == len(fx), "every 3D group, replay r3 and the Stage 1 metric fixtures PASS; = receipt",
               f"{int((fx.status == 'PASS').sum())}/{len(fx)}; groups {sorted(groups)}")

    def receipts() -> tuple[bool, str, str]:
        bad, n = [], 0
        steps = {p.stem: json.loads(p.read_text()) for p in sorted((job / "receipts").glob("*.json"))}
        for name, r in steps.items():
            if r["plan_sha256"] != identity:
                bad.append(f"{name}: plan")
            for rel, digest in r["files"].items():
                n += 1
                if c1.sha256(job / rel) != digest:
                    bad.append(rel)
        return not bad and "audit" in steps, "every step receipt on this plan; every listed digest matches", \
            f"{len(steps)} receipts, {n} files, problems {bad[:4] or 'none'}"

    report.guard("step receipts", receipts)

    # ----- V1: pins, filtered reads, no fresh family -----------------------------------------------------------------
    inputs = json.loads((job / "audit" / "inputs.json").read_text())
    snaps = {k: Path(v["path"]) for k, v in st["snapshots"].items()}

    def pins() -> tuple[bool, str, str]:
        bad = []
        if not c1.sha256(project / st["prompt"]["path"]) == st["prompt"]["sha256"] \
                == sources["prompts"]["v3_8"]["sha256_at_c936576"]:
            bad.append("prompt")
        for k, v in st["snapshots"].items():
            if not c1.sha256(snaps[k] / "SHA256SUMS") == v["sha256sums_sha256"] \
                    == sources["snapshots"][k]["sha256sums_sha256"]:
                bad.append(k)
        if c1.sha256(Path(st["probe_frames"]["path"])) != st["probe_frames"]["sha256"]:
            bad.append("probe frames")
        if c1.sha256(Path(inputs["challenge_path"])) != st["development_challenge_sha256"]:
            bad.append("challenge")
        if not c1.sha256(Path(inputs["v1_manifest_path"])) == inputs["v1_manifest_sha256"] \
                == sources["data"]["v1_manifest"]["sha256"]:
            bad.append("V1 manifest")
        if c1.sha256(project / sources["data"]["family_weights"]["path"]) != sources["data"]["family_weights"]["sha256"]:
            bad.append("family weights")
        if float(receipt["constants"]["dose"]) != float(st["dose"]) or int(receipt["constants"]["count_seed"]) != int(
                st["count_seed"]):
            bad.append("dose/seed")
        return not bad, "prompt, snapshots, probe frames, challenge, V1 manifest, family weights, dose and seed pinned", \
            f"problems {bad or 'none'}"

    report.guard("V1 pins and input digests", pins)
    views = load_views(inputs)
    probe_frames = pd.read_parquet(st["probe_frames"]["path"], columns=["split", "frame_id"],
                                   filters=[("split", "in", ["train", "validation"])])
    train_ids = sorted(probe_frames[probe_frames.split == "train"].frame_id)
    snap1 = snaps["stage01a"]
    frames_1a = {c: pd.read_parquet(snap1 / "evidence" / "original" / c / "frames.parquet",
                                    columns=["logical_id", "family_id", "family_index", "semiangle_effective_mrad"])
                 for c in CONDITIONS}

    def leakage() -> tuple[bool, str, str]:
        tr, dv = views["train_families"], views["dev_families"]
        ok = (set(inputs["splits_read"]) <= {"train", "validation"} and views["splits"] == ["train", "validation"]
              and len(tr) == 21 and len(dv) == 7 and not tr & dv and dv == set(frames_1a["clean"].family_id)
              and len(views["train"]) == inputs["training_frames"] == 1575
              and train_ids == views["train"].logical_id.tolist()
              and all(frames_1a[c].logical_id.tolist() == views["rows"][c].logical_id.tolist() for c in CONDITIONS)
              and fingerprint(train_ids) == matrix["img_reuse"]["h0"]["order_sha256"])
        expected = ("train/validation reads only; 21 + 7 disjoint families = 1A; 1,575 training views = probe table; "
                    "development order = 1A; order digest = IMG")
        return ok, expected, f"{len(tr)}/{len(dv)} families; {len(views['train'])} frames"

    report.guard("V1 filtered reads, no fresh family or test row", leakage)

    # ----- V3: classes, branch, partitions, aliases ------------------------------------------------------------------
    frames = pd.read_parquet(job / "audit" / "frames.parquet")
    kern = pd.read_csv(job / "audit" / "kernels.csv")
    lib_saved = json.loads((job / "audit" / "library.json").read_text())

    def cls(pop: str | Sequence[str], a: str, b: str, angles: Sequence[float] | None = None) -> dict[str, Any]:
        sel = frames[frames.population.isin([pop] if isinstance(pop, str) else pop)]
        if angles is not None:
            sel = sel[sel.nominal_alpha_mrad.isin(angles)]
        return classify(sel[f"rel_{a}_{b}"].to_numpy(np.float64), sel[f"identical_{a}_{b}"].to_numpy(bool),
                        tol["tau_round"], tol["tau_info"])

    own = {"A1-train": cls("train", "matched", "angle"), "A2": cls("train", "angle", "fixed", [1.0, 4.0]),
           **{f"A3/{c}": cls(c, "matched", "angle") for c in CONDITIONS}, "A5a": cls("astig_D", "matched", "swap"),
           **{f"A5b/{c}": cls(c, "matched", "swap") for c in SWAP}, "A7": cls("alpha105_E", "nominal", "angle")}
    a4 = kern[kern["item"] == "A4"]
    own["A4"] = classify(a4.rel_l2.to_numpy(np.float64), as_bool(a4.identical), tol["tau_round"], tol["tau_info"])
    for key, g in kern[kern["item"] == "A1-tmpl"].groupby("key"):
        own[f"A1-tmpl/{float(key):g}"] = classify(g.rel_l2.to_numpy(np.float64), as_bool(g.identical),
                                                  tol["tau_round"], tol["tau_info"])

    def classes_check() -> tuple[bool, str, str]:
        bad = []
        for k, c in own.items():
            r = receipt["classes"].get(k)
            if r is None or r["class"] != c["class"] or r["n"] != c["n"] or r["n_identical"] != c["n_identical"] \
                    or not all(crp.nan_max_diff(np.array([r[f] if r[f] is not None else np.nan]), np.array([c[f]]))
                               <= 1e-12 for f in ("max_rel_l2", "p95_rel_l2")):
                bad.append(k)
        extra = sorted(set(receipt["classes"]) - set(own))
        return not bad and not extra, "every receipt class rebuilt from audit/frames.parquet and kernels.csv", \
            f"{len(own)} classes; differ {bad or 'none'}; extra {extra or 'none'}"

    report.guard("V3 audit classes", classes_check)
    integrity = dict(receipt["integrity"])
    a9 = kern[kern["item"] == "A9"]
    own_int = {
        "A6_count_parity": bool(as_bool(frames[frames.population.isin(CONDITIONS[1:])].a6_equal).all()),
        "A8_finite": not finite_flags(frames),
        "A8_determinism": bool(as_bool(pd.read_csv(job / "audit" / "determinism.csv").equal).all()),
        "A9": bool(((a9.r50_px - a9.expected_px).abs() <= tol["r50_px"]).all() and (a9.centroid_px
                                                                                    <= tol["centroid_px"]).all()),
        "A1-tmpl": all(own[k]["class"] in CLEAN for k in own if k.startswith("A1-tmpl/")),
        "library": {f"{k:g}": v["path"] for k, v in views["library"].items()} == {k: v["path"] for k, v in
                                                                                   lib_saved.items()}}
    a9_saved = all(v for k, v in integrity.items() if k.startswith("A9_"))
    report.add("V3 integrity flags recomputed", own_int["A6_count_parity"] == integrity["A6_count_parity"]
               and own_int["A8_finite"] == integrity["A8_finite"] and own_int["A8_determinism"]
               == integrity["A8_determinism"] and own_int["A9"] == a9_saved and own_int["A1-tmpl"]
               == integrity["A1-tmpl"] and own_int["library"], "A6, A8, A9, A1-tmpl and the template library agree",
               str(own_int))
    rule_int = {**integrity, **{k: v for k, v in own_int.items() if k != "library"}, "library": own_int["library"]}
    own_branch, own_claim = branch_of(rule_int, own)
    spec = matrix["branches"][branch]
    parts = [p for p in matrix["partitions"] if branch in p["branches"]]
    al = aliases_of(parts, own) if run else []
    report.add("V3 branch, fits, partitions and aliases by rule", own_branch == branch
               and own_claim == bool(receipt["matched_claim"]["allowed"]) and receipt["fits"] == spec["fits"]
               and receipt["partitions"] == [p["id"] for p in parts] and receipt["primary"] == spec["primary"]
               and receipt["contrasts"] == spec["contrasts"] and receipt["fit_check"] == spec["fit_check"]
               and sorted((a["partition"], a["alias_of"]) for a in receipt["aliases"]) == sorted(al)
               and len(parts) == matrix["counts"][branch],
               "branch rule B0, B3, B4, B2, B1; frozen fits/partitions/primary/contrasts; aliases by rule",
               f"own {own_branch} (claim {own_claim}); receipt {branch}; {len(parts)} partitions; {len(al)} aliases")

    # ----- V2: s, a, keyed samples, Z and M ---------------------------------------------------------------------------
    CTX.update(library=views["library"], dose=float(st["dose"]), count_seed=int(st["count_seed"]))
    workers = max(1, args.workers)

    def scale() -> tuple[bool, str, str]:
        recs = views["train"].to_dict("records")
        by_stack: dict[str, list[dict[str, Any]]] = {}
        for r in recs:
            by_stack.setdefault(r["path"], []).append(r)
        with multiprocessing.get_context("fork").Pool(workers) as pool:
            maps = [m for part in pool.map(abs_maps_task, list(by_stack.values())) for m in part]
        allv = np.concatenate(maps)
        s = float(np.median(allv))
        del allv
        total = sum(float(np.sum(np.arcsinh(m / s) ** 2)) for m in maps)
        a = math.sqrt(total / (len(maps) * maps[0].size))
        CTX.update(s=s, a=a)
        rs, ra = receipt["constants"]["s"], receipt["constants"]["a"]
        ok = len(maps) == 3150 == receipt["constants"]["maps"] and abs(s - rs) <= 1e-12 * rs \
            and abs(a - ra) <= 1e-12 * ra
        return ok, "s = median |C|, a = RMS asinh(C/s) over 3,150 clean training maps (rel 1e-12)", \
            f"s {s:.10g} vs {rs:.10g}; a {a:.10g} vs {ra:.10g}"

    report.guard("V2 scale constants s and a", scale)
    CTX.setdefault("s", receipt["constants"]["s"])
    CTX.setdefault("a", receipt["constants"]["a"])

    def samples() -> tuple[bool, str, str]:
        n = int(matrix["v2_sample"]["frames_per_population"])
        tasks, bad_index = [], []
        for pop in POPULATIONS:
            rows = views["train"] if pop == "train" else views["rows"][pop]
            ids = rows.logical_id.tolist()
            keys = [hashlib.sha256(f"stage3d-v2-sample|{pop}|{i}".encode()).hexdigest() for i in ids]
            want = sorted(sorted(range(len(ids)), key=lambda k: keys[k])[:n])
            with np.load(job / "audit" / "samples" / f"{pop}.npz") as z:
                saved = {k: z[k] for k in z.files}
            if saved["index"].tolist() != want or saved["logical_id"].tolist() != [ids[i] for i in want]:
                bad_index.append(pop)
            names = [k for k in saved if k not in ("index", "logical_id")]
            for j, i in enumerate(want):
                tasks.append({"pop": pop, "index": i, "view": rows.iloc[i].to_dict(),
                              "partner": partner_of(pop, rows, views["rows"], i) if pop in ("astig_D", *SWAP) else None,
                              "z": {k: saved[k][j] for k in names}})
        with multiprocessing.get_context("fork").Pool(workers) as pool:
            res = pool.map(sample_task, tasks, chunksize=4)
        m_saved = frames.set_index(["population", "index"]).m_sha256
        worst = max((v for r in res for v in r["diff"].values()), default=math.inf)
        errors = [r["error"] for r in res if r["error"]]
        m_bad = [r["key"] for r in res if r["m_sha256"] != m_saved.loc[r["key"]]]
        k_bad = [r["key"] for r, t in zip(res, tasks, strict=True) if r["kernels"] != sorted(t["z"])]
        ok = not bad_index and not errors and not m_bad and not k_bad and worst <= 1e-6
        observed = (f"{len(res)} frames; max |dZ| {worst:.2e}; index {bad_index or 'ok'}; M {len(m_bad)} differ; "
                    f"kernels {len(k_bad)} differ; errors {errors[:2] or 'none'}")
        return ok, "keyed 64 per population; every kernel's Z within 1e-6; M digests equal", observed

    report.guard("V2 independent channel 3 on keyed samples", samples)

    if not run:
        stop = json.loads((job / "stop_record.json").read_text())
        decision = json.loads((job / "decision.json").read_text())
        report.add("stop record (B0/B3)", stop["branch"] == branch and not (job / "heads").exists()
                   and not (job / "candidates").exists() and decision["scientific_decision"] == "PENDING",
                   "stop record = receipt branch; no fit, candidate or prediction written", f"{stop['branch']}")
        return finish(report, out, started, args.notebook, job, branch)

    # ----- Parity and known answers ----------------------------------------------------------------------------------
    parity = pd.read_csv(job / "parity" / "parity.csv")
    pin = json.loads((job / "parity" / "inputs.json").read_text())
    report.add("parity P1, R1-R4", bool(as_bool(parity.ok).all()) and len(parity) >= 30,
               "every parity test passed", f"{int(parity.ok.astype(bool).sum())}/{len(parity)}; refit {pin['refit']}")
    reuse = matrix["img_reuse"]
    snap_of = {s: snaps[r["snapshot"]] for s, r in reuse.items()}

    # ----- V4: batch order and the fit check -------------------------------------------------------------------------
    def fits() -> tuple[bool, str, str]:
        bad = []
        names = [*(["IMG_h0", "IMG_h1"] if pin["refit"] else []), *receipt["fits"]]
        order = {s: batch_digests(train_ids, reuse[s]["order_seed"], 64, 50) for s in SEEDS}
        for name in names:
            seed = name.rsplit("_", 1)[1]
            rec = json.loads((job / "heads" / name / "fit.json").read_text())
            hist = pd.read_csv(job / "heads" / name / "history.csv")
            if hist.batch_sha256.tolist() != order[seed] or not rec["batch_order"]["50"] == fingerprint(order[seed]) \
                    == reuse[seed]["batch_order_50"]:
                bad.append(f"{name} order")
            if rec["initial_state"] != reuse[seed]["initial_state"] or len(hist) != 1250 or rec["updates"] != 1250:
                bad.append(f"{name} start/updates")
            states = hist.state_sha256.tolist()
            if len(set(states)) != len(states) or not np.isfinite(hist.loss.to_numpy(np.float64)).all():
                bad.append(f"{name} states/loss")
        fc = json.loads((job / "fit_check.json").read_text())
        hist = pd.read_csv(job / "heads" / fc["fit"] / "history.csv")
        if not (fc["fit"] == spec["fit_check"] and fc["equal"] and fc["updates"] == 25
                and fc["states"] == hist.state_sha256.iloc[:25].tolist()
                and fc["batches"] == hist.batch_sha256.iloc[:25].tolist()):
            bad.append("fit check")
        return not bad, "IMG's start and every batch of 50 epochs per fit (own keyed order); 25-update fit check", \
            f"{len(names)} fits; problems {bad or 'none'}"

    report.guard("V4 fits, batch order and the fit check", fits)

    # ----- V5 and V7: dense re-matching and rule rebuild of keyed partitions ---------------------------------------
    aliased = {a["partition"]: a["alias_of"] for a in receipt["aliases"]}
    by_id = {p["id"]: p for p in parts}
    with np.load(project / sources["data"]["family_weights"]["path"]) as z:
        mm = np.vstack([np.asarray(z["weights"], np.float64), np.eye(N_FAMILIES)])

    def name_of(p: Mapping[str, Any]) -> str:
        return f"{p['arm']}_{p['seed']}"

    def files_of(p: Mapping[str, Any]) -> dict[str, Path]:
        cond = p["condition"]
        if p["arm"] == "IMG" and not pin["refit"]:
            root, fit = snap_of[p["seed"]], reuse[p["seed"]]["fit"]
        else:
            root, fit = job, name_of(p)
        part = root / "partitions" / fit / "e050" / cond
        return {"candidates": root / "candidates" / fit / "e050" / f"{cond}.parquet", "events": part / "events.parquet",
                "matches": part / "matches.parquet", "draws": part / "draws.npz", "families": part / "families.csv"}

    scored = [p for p in parts if p["id"] not in aliased and (p["arm"] != "IMG" or pin["refit"])]
    keyed = sorted(scored, key=lambda p: hashlib.sha256(f"stage3d-v5|{p['id']}".encode()).hexdigest())[:2]
    primary_left = matrix["contrasts"][spec["primary"]]["left"]
    v7 = next(p for p in parts if p["arm"] == primary_left and p["seed"] == "h0" and p["condition"] == "astig_D")
    v7 = by_id[aliased.get(v7["id"], v7["id"])]
    dense_parts = list({p["id"]: p for p in [*keyed, v7]}.values())
    tasks = [{"unit": p["id"], "condition": p["condition"], "multiplicity": mm, "budgets": [25, 50, 100, 650],
              "frames": str(snap1 / "evidence" / "original" / p["condition"] / "frames.parquet"),
              "references": str(snap1 / "evidence" / "references" / f"{p['condition']}.parquet"),
              **{k: str(v) for k, v in files_of(p).items() if k != "families"},
              "rules": str(job / "operating" / name_of(p) / p["condition"] / "rules.npz"),
              "reference_outcomes": str(job / "operating" / name_of(p) / p["condition"] / "reference_outcomes.parquet"),
              "replicate": p is v7} for p in dense_parts]
    with multiprocessing.get_context("fork").Pool(max(1, min(workers, len(tasks)))) as pool:
        dense = pool.map(crp.dense_partition, tasks)
    flags = ("strata_equal_1a", "join", "references_unique", "greedy_rematch_sample", "operating_cardinality_sample",
             "reference_outcomes_equal_own")
    bad = [f"{r['key'][0]} {k}" for r in dense for k in flags if not r["ok"][k]]
    worst = {kind: max((v for r in dense for k, v in r["diff"].items() if k.startswith(f"{kind}:")), default=math.inf)
             for kind in ("cap", "metric", "mae")}
    rep = next(r["replication"] for r in dense if "replication" in r)
    report.add("V5 keyed partitions re-matched and re-scored", not bad and worst["cap"] == 0 and worst["metric"] <= TOL
               and worst["mae"] <= 1e-6 and not rep["mismatches"],
               "joins, ranked/operating rematch, strata, outcomes; every rule row (caps exact, metrics 1e-9, MAE 1e-6); "
               "AP/IR-AP at sampled rows; explicit replication", f"{[p['id'] for p in dense_parts]}; flags "
               f"{bad or 'ok'}; worst {worst}; replication {rep['mismatches'] or 'ok'}")
    operating = pd.read_csv(job / "operating.csv", dtype={"scope": str})
    r7 = next(r for r in dense if r["key"][0] == v7["id"])
    unit7 = f"{v7['arm']}:{v7['seed']}"
    sel = operating[(operating.unit == unit7) & (operating.rule == "B50") & (operating.scope == "all")
                    & (operating.condition == "astig_D")].set_index("metric")
    diffs = {m: abs(float(sel.estimate[m]) - float(r7["rows"][f"B50|{m}"][0]))
             for m in ("fp_per_frame", "precision", "recall", "wrecall", "recall_weak", "recall_strong", "mae")}
    report.add("V7 B50 row with the replay checker", max(diffs.values()) <= 1e-6 and len(sel) >= 7,
               f"{unit7} astig_D B50 point row = operating.csv (MAE 1e-6, others 1e-9)",
               f"max |diff| {max(diffs.values()):.1e}")

    # ----- V6: primary contrast from the scorer's draws --------------------------------------------------------------
    def scorer_draws(p: Mapping[str, Any], metric: str) -> np.ndarray:
        f = files_of(by_id[aliased.get(p["id"], p["id"])])
        with np.load(f["draws"]) as z:
            return np.r_[z[metric], pd.read_csv(f["families"])[metric].to_numpy(np.float64)]

    def unit_value(arm: str, seed: str, cond: str, metric: str) -> np.ndarray:
        conds = WEIGHTS if cond == COMPOSITE else {cond: 1.0}
        return sum(w * scorer_draws(next(p for p in parts if p["arm"] == arm and p["seed"] == seed
                                         and p["condition"] == c), metric) for c, w in conds.items())

    contrasts = pd.read_csv(job / "contrasts.csv", dtype={"scope": str, "rule": str})

    def saved_row(cid: str, rule: str, metric: str, cond: str = COMPOSITE) -> dict[str, Any]:
        r = contrasts[(contrasts.contrast == cid) & (contrasts.rule == rule) & (contrasts.scope == "all")
                      & (contrasts.condition == cond) & (contrasts.metric == metric)].iloc[0]
        return {"estimate": r.estimate, "low_95": r.low_95, "high_95": r.high_95, "seeds": [r.seed0, r.seed1],
                "families_positive": r.families_positive}

    def v6() -> tuple[bool, str, str]:
        c = matrix["contrasts"][spec["primary"]]
        got = paired([unit_value(c["left"], s, COMPOSITE, PRIMARY) for s in SEEDS],
                     [unit_value(c["right"], s, COMPOSITE, PRIMARY) for s in SEEDS])
        diff = crp.same(got, saved_row(spec["primary"], "-", PRIMARY))
        return diff <= 1e-12, f"{spec['primary']} IR-AP composite seed-paired from partitions/*/draws.npz (1e-12)", \
            f"estimate {got['estimate']:+.6f} [{got['low_95']:+.6f}, {got['high_95']:+.6f}]; max |diff| {diff:.1e}"

    report.guard("V6 primary contrast by a separate path", v6)

    # ----- V8: known answers -----------------------------------------------------------------------------------------
    def v8() -> tuple[bool, str, str]:
        if pin["refit"]:
            return True, "not applicable: IMG refitted under the predeclared limitation", "refit"
        r3 = snaps["replay_r3"]
        bad, n = [], 0
        for seed in SEEDS:
            for cond in PHYSICAL:
                for name in ("rules.npz", "parity_draws.npz"):
                    with np.load(job / "operating" / f"IMG_{seed}" / cond / name) as a, \
                            np.load(r3 / "partitions" / f"A_IMG_{seed}_{cond}" / name) as b:
                        for k in sorted(set(a.files) & set(b.files)):
                            n += 1
                            if not np.array_equal(a[k], b[k], equal_nan=True):
                                bad.append(f"{seed}/{cond}/{k}")
        ka = pd.read_csv(job / "known_answers.csv")

        def mean_point(rule: str, metric: str) -> float:
            vals = []
            for seed in SEEDS:
                tot = 0.0
                for c, w in WEIGHTS.items():
                    with np.load(job / "operating" / f"IMG_{seed}" / c / "rules.npz") as z:
                        tot += w * float(z[f"{rule}|all|{metric}"][0])
                vals.append(tot)
            return float(np.mean(vals))

        shown = {"B50 recall_weak": round(mean_point("B50", "recall_weak"), 4),
                 "B50 wrecall": round(mean_point("B50", "wrecall"), 4),
                 "B50 recall_strong": round(mean_point("B50", "recall_strong"), 4),
                 "B50 precision": round(mean_point("B50", "precision"), 4), "B50 mae": round(mean_point("B50", "mae"), 4),
                 "END recall_weak": round(mean_point("END", "recall_weak"), 4),
                 "END fp_per_frame": round(mean_point("END", "fp_per_frame"), 1)}
        want = {"B50 recall_weak": 0.0426, "B50 wrecall": 0.3057, "B50 recall_strong": 0.3602, "B50 precision": 0.5236,
                "B50 mae": 0.7397, "END recall_weak": 0.3752, "END fp_per_frame": 1374.6}
        ok = not bad and n > 0 and bool(as_bool(ka.ok).all()) and shown == want
        return ok, "IMG h0/h1 rule and parity arrays = replay r3 bitwise (shared keys); display values", \
            f"{n} arrays, {len(bad)} differ; {shown}"

    report.guard("V8 known answers", v8)

    # ----- V9: the three conclusions and the recommendation ---------------------------------------------------------
    def v9() -> tuple[bool, str, str]:
        di = json.loads((job / "decision_inputs.json").read_text())
        rm = pd.read_csv(job / "rate_match.csv")
        rm = rm[rm.cell == "contrast"]
        loc = pd.read_csv(job / "localization.csv")
        cov = pd.read_csv(job / "coverage.csv", dtype={"K": str, "seed": str})
        labels, problems = {}, []
        for cid in spec["contrasts"]:
            c = matrix["contrasts"][cid]
            if c["right"] != "IMG":
                continue

            def rate(rule: str, cid: str = cid) -> bool:
                r = rm[(rm.contrast == cid) & (rm.rule == rule)].iloc[0]
                return bool(as_bool(pd.Series([r.point_matched]))[0]) and not as_bool(pd.Series([r.left_exhausted]))[0]

            m = loc[(loc.contrast == cid) & (loc.rule == "B50") & (loc.condition == COMPOSITE)
                    & (loc.metric == "mae_difference")].iloc[0]
            rows = {"irap": saved_row(cid, "-", PRIMARY), "ap": saved_row(cid, "-", "ap_px2"),
                    "weak": saved_row(cid, "B50", "recall_weak"), "strong": saved_row(cid, "B50", "recall_strong"),
                    "mae": {"estimate": m.estimate, "low_95": m.low_95, "high_95": m.high_95}}
            gen = saved_row(cid, "END", "cat_weak_generation")
            mn = cov[(cov.contrast == cid) & (cov.K == "min") & (cov.stratum == "weak") & (cov.condition == COMPOSITE)
                     & (cov.seed == "pair")].iloc[0]
            weak = "WEAK_RECOVERY" if (_gt(-gen["high_95"], 0) and _gt(mn.low_95, 0) and _gt(rows["weak"]["low_95"], 0)
                                       and rate("B50")) else "NO_WEAK_RECOVERY_SHOWN"
            labels[cid] = {"overall": overall(rows, rate("B50")), "weak": weak,
                           "practical": {b: practical(saved_row(cid, b, "wrecall"), rate(b))
                                         for b in ("B25", "B50", "B100")}}
            saved = di["labels"][cid]
            if (saved["overall"]["label"], saved["weak"]["label"], saved["practical"]) != (
                    labels[cid]["overall"], weak, labels[cid]["practical"]):
                problems.append(cid)
        support = {cid: _gt(saved_row(cid, "-", PRIMARY)["low_95"], 0)
                   and all(_gt(s, 0) for s in saved_row(cid, "-", PRIMARY)["seeds"])
                   for cid in ("C3", "C5", "C6") if cid in spec["contrasts"]}
        arm, weak_peaks = recommend(branch, labels, support, bool(receipt["matched_claim"]["allowed"]))
        rec = di["recommendation"]
        ok = not problems and rec["recommend"] == arm and bool(rec["weak_peaks"]) == weak_peaks \
            and di["primary"] == spec["primary"] and support == di["support"]
        shown = {k: (v["overall"], v["practical"]["B50"], v["weak"]) for k, v in labels.items()}
        observed = f"{shown}; recommend {arm} (weak peaks {weak_peaks}); differ {problems or 'none'}"
        return ok, "overall, practical (B25/B50/B100) and weak-recovery labels and the recommendation by rule", observed

    report.guard("V9 conclusions and recommendation", v9)

    def v9_inputs() -> tuple[bool, str, str]:
        c = matrix["contrasts"][spec["primary"]]
        worst, where = 0.0, ""
        for rule, metric in (("B50", "recall_weak"), ("B50", "recall_strong"), ("B25", "wrecall"),
                             ("B50", "wrecall"), ("B100", "wrecall"), ("END", "cat_weak_generation")):
            def rows_of(arm: str, seed: str, rule: str = rule, metric: str = metric) -> np.ndarray:
                tot = 0.0
                for cond, w in WEIGHTS.items():
                    p = next(q for q in parts if q["arm"] == arm and q["seed"] == seed and q["condition"] == cond)
                    src = by_id[aliased.get(p["id"], p["id"])]
                    with np.load(job / "operating" / name_of(src) / cond / "rules.npz") as z:
                        tot = tot + w * z[f"{rule}|all|{metric}"]
                return tot

            got = paired([rows_of(c["left"], s) for s in SEEDS], [rows_of(c["right"], s) for s in SEEDS])
            diff = crp.same(got, saved_row(spec["primary"], rule, metric))
            if diff > worst:
                worst, where = diff, f"{rule} {metric}"
        return worst <= 1e-12, "primary's V9 inputs rebuilt from rules.npz (1e-12)", f"max |diff| {worst:.1e} {where}"

    report.guard("V9 inputs of the primary contrast", v9_inputs)
    return finish(report, out, started, args.notebook, job, branch)


def finish(report: Any, out: Path, started: float, notebook: Path | None, job: Path, branch: str) -> int:
    """Notebook and figures (when given), then write the check table and summary."""
    if notebook is not None:
        report.guard("executed notebook", lambda: c1.notebook_check(notebook))
        text = notebook.read_text()
        missing = [f for f in FIGURES if not (job / "figures" / f"{f}.png").exists()]
        need = FIGURES[:1] if branch in ("B0", "B3") else FIGURES
        missing = [f for f in need if f in missing]
        report.add("notebook Section 6E and Stage 3D figures", "6E. Probe-conditioned IMG" in text and not missing,
                   "Section 6E present; branch figures exported", f"missing {missing or 'none'}")
    rows = pd.DataFrame(report.rows)
    rows.to_csv(out / "checks.csv", index=False)
    ok = bool((rows.status == "PASS").all())
    (out / "summary.json").write_text(json.dumps({"status": "PASS" if ok else "FAIL", "branch": branch,
                                                  "checks": len(rows), "failed": rows[rows.status != "PASS"].check
                                                  .tolist(), "seconds": time.time() - started}, indent=2) + "\n")
    print(f"{'PASS' if ok else 'FAIL'}: {int((rows.status == 'PASS').sum())}/{len(rows)} checks "
          f"({time.time() - started:.0f} s)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
