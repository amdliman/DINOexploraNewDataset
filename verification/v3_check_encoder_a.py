"""Independent Round A reconstruction from ranked events, references and signed-shift counts. Run with python -I."""

import argparse
import hashlib
import json
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

WEIGHTS = {"defocus_p_B": 1 / 6, "defocus_m_C": 1 / 6, "astig_D": 1 / 3, "alpha105_E": 1 / 3}
ARMS = {a: [f"early_{a}_s{i}_u500" for i in (0, 1)] for a in ("physical", "poisson_only")}
IR = "irap_px2__frame_balanced__linear"


def digest(path: Path) -> str:
    """Stream the file digest.

    .. code-block:: python

        digest(out / "plan.json")
    """
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def ensure(value: bool, message: str) -> None:
    """Reject incomplete or contradictory evidence.

    .. code-block:: python

        ensure(len(frames) == 525, "wrong frame count")
    """
    if not value:
        raise ValueError(message)


def independent_scores(
    z: Mapping[str, np.ndarray], refs: pd.DataFrame, fam: np.ndarray, m: np.ndarray
) -> dict[str, np.ndarray]:
    """Integrate precision over positive tied levels and independently find the whole-tie B50 prefix.

    .. code-block:: python

        independent_scores(events, references, family_of_frame, draws)
    """
    score, frame, ref = z["score"], z["frame"], z["ref"]
    hit = ref >= 0
    rf = refs.frame_index.to_numpy()
    family = fam[frame]
    ensure(len(np.unique(ref[hit])) == sum(hit) and np.array_equal(rf[ref[hit]], frame[hit]), "invalid reference join")
    n = m.shape[1]
    h = refs.I_ref.to_numpy(float)
    totals = np.bincount(rf, weights=h, minlength=len(fam))
    eligible = np.bincount(fam[totals > 0], minlength=n)
    ref_fam = fam[rf]
    weight = np.divide(h, totals[rf] * eligible[ref_fam], out=np.zeros_like(h), where=totals[rf] > 0)
    # Precision is needed only at thresholds where weighted or count recall changes.
    levels = np.unique(-score[hit])
    seen, tp, gain = [], [], []
    fp_scores, weak_hits = [], []
    weak = refs.weakest_group.to_numpy(bool)
    flagged = np.zeros(len(refs), bool)
    flagged[z["op"]] = True
    for f in range(n):
        selected = family == f
        local = selected & hit
        seen.append(np.searchsorted(np.sort(-score[selected]), levels, side="right"))
        tp.append(np.searchsorted(np.sort(-score[local]), levels, side="right"))
        ix = np.searchsorted(levels, -score[local])
        gain.append(np.bincount(ix, weights=weight[ref[local]], minlength=len(levels)))
        fp_scores.append(np.sort(-score[selected & ~hit]))
        weak_hits.append(np.sort(-score[local][weak[ref[local]]]))
    counts = np.diff(np.asarray(tp), prepend=0, axis=1)
    ref_n = np.bincount(ref_fam, minlength=n)
    weak_n = np.bincount(ref_fam[weak], minlength=n)
    rows = []
    for start in range(0, len(m), 16):
        w = m[start : start + 16]
        pred = w @ seen
        precision = np.divide(w @ tp, pred, out=np.zeros(pred.shape), where=pred > 0)
        rows.append(
            np.stack(
                [
                    (precision * (w @ gain)).sum(1) / (w @ (eligible > 0)),
                    (precision * (w @ counts)).sum(1) / (w @ ref_n),
                ]
            )
        )
    ir, ap = np.concatenate(rows, axis=1)
    all_levels = np.unique(-score)
    frame_n = m @ np.bincount(fam, minlength=n)

    def counts_at(index: np.ndarray, sorted_scores: Sequence[np.ndarray]) -> np.ndarray:
        threshold = all_levels[np.maximum(index, 0)]
        return np.where(
            index < 0,
            0,
            sum(m[:, f] * np.searchsorted(v, threshold, side="right") for f, v in enumerate(sorted_scores)),
        )

    lo, hi = np.full(len(m), -1), np.full(len(m), len(all_levels))
    while np.any(hi - lo > 1):
        mid = (lo + hi) // 2
        within = counts_at(mid, fp_scores) <= 50 * frame_n
        hi = np.where(within, hi, mid)
        lo = np.where(within, mid, lo)
    return {
        IR: ir,
        "ap_px2": ap,
        "recall_weakest_group_op_px2": (m @ np.bincount(ref_fam[flagged & weak], minlength=n)) / (m @ weak_n),
        "B50_recall_weak": counts_at(lo, weak_hits) / (m @ weak_n),
        "B50_fp_per_frame": counts_at(lo, fp_scores) / frame_n,
        "B50_exhausted": lo == len(all_levels) - 1,
    }


def reconstruct(task: tuple[Path, Path, str, np.ndarray]) -> dict[str, np.ndarray]:
    """Read one registered physical cell and verify all decision draws against event-based reconstruction.

    .. code-block:: python

        reconstruct((folder, stage1, condition, multiplicities))
    """
    folder, base, cond, m = task
    frames = pd.read_parquet(base / f"evidence/original/{cond}/frames.parquet")
    refs = pd.read_parquet(base / f"evidence/references/{cond}.parquet")
    with np.load(folder / "events.npz") as z:
        mine = independent_scores(dict(z), refs, frames.family_index.to_numpy(), m)
        # Rematch an entire frame of each angle independently, using direct distances near each candidate.
        from scipy.spatial import cKDTree

        frame, xy, ri = z["frame"], z["xy"].astype(float), z["ref"]
        for a in (1, 2, 4):
            i = np.flatnonzero(frames.nominal_alpha_mrad == a)[0]
            idx = np.flatnonzero(refs.frame_index == i)
            rc = refs.loc[refs.frame_index == i, ["row", "col"]].to_numpy(float)
            pred = xy[frame == i]
            neighbors = cKDTree(rc).query_ball_point(pred, 2.0)
            taken = set()
            expect = []
            for pt, candidates in zip(pred, neighbors, strict=True):
                free = set(candidates) - taken
                best = min(free, key=lambda j: (np.linalg.norm(pt - rc[j]), j)) if free else -1
                if best >= 0:
                    taken.add(best)
                expect.append(idx[best] if best >= 0 else -1)
            np.testing.assert_array_equal(expect, ri[frame == i])
    with np.load(folder / "scores.npz") as z:
        for k, v in mine.items():
            np.testing.assert_allclose(v, z[k], atol=1e-9, rtol=0)
    return mine


def spatial_bounds(out: Path, models: Sequence[str], m: np.ndarray) -> dict[str, np.ndarray]:
    """Recalculate full-supervision M(0) and M(16) minus M(6) from per-frame counts.

    .. code-block:: python

        spatial_bounds(out, ["original"], m)
    """
    draws = {}
    for k in (0, 6, 16):
        parts = []
        for model in models:
            table = pd.read_parquet(out / "encoders" / model / "spatial.parquet")
            ensure(len(table) == 525 * 9 and not table.duplicated(["frame", "axis", "k"]).any(), "shift coverage")
            for _, g in table[table.k.abs() == k].groupby(["angle", "axis", "k"]):
                den = np.bincount(g.family, weights=g.refs, minlength=7)
                diff = np.bincount(g.family, weights=g.found - g.donor, minlength=7)
                parts.append((m @ diff) / (m @ den))
        draws[k] = np.mean(parts, axis=0)
    return {"M0": draws[0], "gap": draws[16] - draws[6]}


def check(out: Path, workers: int) -> dict[str, Any]:
    """Verify the frozen matrix, all receipts, screens and stopping branch.

    .. code-block:: python

        check(job_directory, 8)
    """
    plan = json.loads((out / "plan.json").read_text())
    protocol = plan["protocol"]
    decisions = json.loads((out / "decision_inputs.json").read_text())
    base = Path(protocol["stage1_snapshot"])
    with np.load(out / "family_draws.npz") as z, np.load(protocol["draws_file"]) as original:
        m = z["multiplicity"]
        np.testing.assert_array_equal(z["families"], original["families"])
        np.testing.assert_array_equal(m, np.vstack([original["weights"], np.eye(7)]))
    ensure(
        m.shape == (2008, 7) and digest(Path(protocol["draws_file"])) == protocol["draws_sha256"],
        "family draws changed",
    )
    matrix = pd.read_csv(out / "run_matrix.csv")
    cols = ["model", "budget", "panel", "update", "condition"]
    ensure(
        len(matrix) == 300
        and not matrix.duplicated(cols).any()
        and set(matrix.model) == {"original", *ARMS["physical"], *ARMS["poisson_only"]},
        "matrix mismatch",
    )
    ensure(
        hashlib.sha256(
            json.dumps(matrix.to_dict("records"), sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        == protocol["matrix_sha256"],
        "saved score matrix differs from freeze",
    )
    for model in matrix.model.unique():
        folder = out / "encoders" / model
        cache = json.loads((folder / "cache.json").read_text())
        names = {
            "train",
            "clean",
            "nominal_counted",
            *WEIGHTS,
            *(f"shift_{k}_{ax}" for k in (-16, -6, 6, 16) for ax in (0, 1)),
            *(pre + c + post for pre, post in (("train_", ""), ("", "_clean")) for c in ("defocus_p_B", "defocus_m_C")),
        }
        ensure(set(cache["records"]) == names and cache["frozen"] and cache["block"] == 2, "incomplete frozen features")
        structure = pd.read_csv(folder / "structure.csv")
        ensure(
            len(structure) == 18
            and not structure.duplicated(["panel", "view", "probe"]).any()
            and (structure.occupied + structure.background == structure.tokens).all()
            and np.isfinite(structure[["presence_ap", "count_mae"]].to_numpy()).all(),
            "structure diagnostic coverage",
        )
        acq = json.loads((folder / "acquisition.json").read_text())
        ensure(
            len(acq) == 6
            and all(
                len(set(r["train_counts"])) == len(set(r["dev_counts"])) == 1 and np.isfinite(r["balanced_accuracy"])
                for r in acq
            ),
            "acquisition diagnostic coverage",
        )
    ensure(
        (out / "learning_curve.png").stat().st_size > 0 and (out / "representation.png").stat().st_size > 0,
        "missing figures",
    )
    root = out.parent.parent.parent.parent
    raw = json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()
    plan_digest = hashlib.sha256(raw).hexdigest()
    for path, expected in plan["implementation"]["files"].items():
        ensure(digest(root / path) == expected, f"code drift: {path}")
    for r in (out / "receipts").glob("*.json"):
        receipt = json.loads(r.read_text())
        ensure(receipt["plan_sha256"] == plan_digest, "receipt identity differs")
        for name, h in receipt["files"].items():
            ensure(digest(out / name) == h, f"receipt file changed: {name}")
    for row in matrix.itertuples():
        ensure(
            (out / f"receipts/score_{row.model}_{row.budget}_{row.panel}_{row.update}_{row.condition}.json").exists(),
            "missing score receipt",
        )
        with np.load(out / row.folder / "scores.npz") as z:
            ensure(
                len(z[IR]) == (2008 if row.budget in (7, 21) and row.update == 500 else 1) and np.isfinite(z[IR]).all(),
                "score shape or finiteness",
            )
    training = pd.read_csv(out / "training_ids.csv")
    ensure(
        hashlib.sha256(json.dumps(training.values.tolist(), separators=(",", ":")).encode()).hexdigest()
        == protocol["ordered_frames"]["train"],
        "training frame identity",
    )
    for label, families in protocol["subsets"].items():
        ids = sorted(training.loc[training.family_id.isin(families), "frame_id"])
        expected_order = []
        epoch = 0
        while len(expected_order) < 500:
            key = f"pilot-views-v1:order:29:0:probe-fit:{epoch}".encode()
            seed = int.from_bytes(hashlib.sha256(key).digest()[:16], "little")
            perm = np.random.default_rng(seed).permutation(ids).tolist()
            for start in range(0, len(perm), 64):
                group = perm[start : start + 64]
                expected_order.append(hashlib.sha256(json.dumps(group, separators=(",", ":")).encode()).hexdigest())
            epoch += 1
        hashes = set()
        for model in matrix.model.unique():
            path = out / "encoders" / model / label
            hist = pd.read_csv(path / "history.csv")
            ensure(len(hist) == 500 and np.isfinite(hist.loss).all(), "incomplete fit")
            ensure(hist.order_sha256.tolist() == expected_order[:500], "keyed batches or subset identity differ")
            hashes.add(tuple(hist.order_sha256))
            record = json.loads((path / "fit.json").read_text())
            ensure(
                record["frames"] == 75 * len(families)
                and set(record["states"]["500"]["exposure_counts"]) == set(ids)
                and sum(record["states"]["500"]["exposure_counts"].values()) == hist.batch_size.sum(),
                "fit exposures",
            )
            if len(families) == 7:
                ensure(
                    record["states"]["180"]["effective_epochs"] == 20 and (path / "u180_head.pt").is_file(),
                    "prefix exposure",
                )
        ensure(len(hashes) == 1, "batch order differs across encoders")
    rows = matrix[(matrix.budget == 7) & (matrix["update"] == 500) & matrix.condition.isin(WEIGHTS)]
    tasks = [(out / r.folder, base, r.condition, m) for r in rows.itertuples()]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        cells = dict(zip(zip(rows.model, rows.panel, rows.condition), pool.map(reconstruct, tasks), strict=True))
    readings = {}
    for arm, models in ARMS.items():
        result = {}
        matched = True
        for key in (IR, "ap_px2", "recall_weakest_group_op_px2", "B50_recall_weak"):
            paired = np.array(
                [
                    [
                        sum(w * (cells[model, p, c][key] - cells["original", p, c][key]) for c, w in WEIGHTS.items())
                        for model in models
                    ]
                    for p in range(3)
                ]
            )
            d = paired.mean(axis=(0, 1))
            q = np.percentile(d[1:2001], [2.5, 97.5])
            reported = decisions["comparisons"][arm + "-original"]["metrics"][key]
            np.testing.assert_allclose(
                [d[0], *q, *d[2001:]],
                [reported["estimate"], reported["low_95"], reported["high_95"], *reported["families"]],
                atol=1e-9,
                rtol=0,
            )
            result[key] = (d[0], *q)
            if key == IR:
                panels, seeds = paired[:, :, 0].mean(1), paired[:, :, 0].mean(0)
                np.testing.assert_allclose(reported["panels"], panels, atol=1e-9, rtol=0)
                np.testing.assert_allclose(reported["seeds"], seeds, atol=1e-9, rtol=0)
        for p in range(3):
            for model in models:
                for c in WEIGHTS:
                    a, b = cells[model, p, c], cells["original", p, c]
                    matched &= (
                        not (a["B50_exhausted"][0] or b["B50_exhausted"][0])
                        and abs(a["B50_fp_per_frame"][0] - b["B50_fp_per_frame"][0]) <= 1.0
                    )
        val, lo, hi = result[IR]
        win = val >= 0.010 and lo > 0 and np.all(seeds > 0) and np.sum(panels > 0) >= 2 and result["ap_px2"][1] > -0.010
        win &= result["recall_weakest_group_op_px2"][1] > -0.03 and result["B50_recall_weak"][2] >= 0 and matched
        readings[arm] = "WIN" if win else "USEFUL_TARGET_EXCLUDED" if hi < 0.010 else "INCONCLUSIVE"
    spatial = True
    for arm, models in (("original", ["original"]), ("physical", ARMS["physical"])):
        for key, d in spatial_bounds(out, models, m).items():
            q = np.percentile(d[1:2001], [2.5, 97.5])
            r = decisions["spatial"][arm][key]
            np.testing.assert_allclose([d[0], *q], [r["estimate"], r["low_95"], r["high_95"]], rtol=0, atol=1e-9)
            spatial &= q[0] > 0
    branch = "STOP_WIN" if "WIN" in readings.values() else "B_ELIGIBLE_REQUIRES_PI" if spatial else "STOP"
    ensure(readings == decisions["readings"] and branch == decisions["branch"], "independent decision mismatch")
    notebook = json.loads((out / "Round_A.executed.ipynb").read_text())
    ensure(
        all(
            c["execution_count"] is not None and not any(o["output_type"] == "error" for o in c["outputs"])
            for c in notebook["cells"]
            if c["cell_type"] == "code"
        ),
        "unexecuted or failed notebook",
    )
    return {
        "status": "PASS",
        "primary_physical_cells": len(cells),
        "draws": 2000,
        "readings": readings,
        "branch": branch,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    result = check(args.job.resolve(), args.workers)
    print(json.dumps(result, indent=2))
    (args.job / "independent_check" / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
