"""Independent recomputation of the V4 primary effect from saved per-frame evidence. Run with ``python -I``.

Uses only numpy and pandas (no project code). From ``tables/frame_scores.parquet``, ``inputs/dev_frames.parquet``
and ``run_manifest.json`` it rebuilds, for ``M1 - M0`` at 21 training families on the physical composite:

* the family-equal estimate and 95% family-bootstrap interval of the peak-set agreement ``S``;
* the same for weak-peak recall (pooled within family);
* the pre-registered verdict,

and compares them with ``decision.json``. Exit status 0 when everything agrees, 1 otherwise.

.. code-block:: bash

    python -I verification/v4_check_decision.py reports/v4/v4-r1
"""

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

VALID = ("ok", "reference_empty", "prediction_empty")
TOL = 1e-9


def family_endpoint(scores: pd.DataFrame, families: np.ndarray, encoder: str, condition: str, endpoint: str,
                    order: Sequence[str]) -> np.ndarray:
    """Per-family value of one endpoint for one encoder and condition at the 21-family head (NaN if absent).

    ``S`` is the mean over valid frames; ``weak_recall`` pools matched and total weak references over all frames.

    .. code-block:: python

        family_endpoint(scores, fam, "M0", "clean", "S", ["D00", "D01"])
    """
    sel = (scores.encoder == encoder) & (scores.panel.astype(str) == "21") & (scores.condition == condition)
    part = scores[sel].assign(family=families[scores[sel].frame.to_numpy()])
    if endpoint == "S":
        ok = part.S_status.isin(VALID) & np.isfinite(part.S)
        values = part[ok].groupby("family").S.mean()
    else:
        sums = part.groupby("family")[["weak_tp", "weak_n"]].sum()
        values = sums.weak_tp / sums.weak_n.where(sums.weak_n > 0)
    return values.reindex(list(order)).to_numpy(np.float64)


def physical(scores: pd.DataFrame, families: np.ndarray, encoder: str, endpoint: str, weights: Mapping[str, float],
             order: Sequence[str]) -> np.ndarray:
    """Weighted physical composite per family; NaN unless all four optical conditions are present.

    .. code-block:: python

        physical(scores, fam, "M0", "S", {"nominal_counted": 1 / 6}, order)
    """
    parts = np.stack([w * family_endpoint(scores, families, encoder, c, endpoint, order) for c, w in weights.items()])
    return np.where(np.isfinite(parts).all(0), parts.sum(0), np.nan)


def bootstrap(delta: np.ndarray, draws: int, seed: int) -> tuple[float, float, float]:
    """Family-equal estimate and paired percentile interval (resampling families with replacement).

    .. code-block:: python

        bootstrap(np.array([0.1, 0.2]), 2000, 20261221)
    """
    ok = np.isfinite(delta)
    idx = np.random.default_rng(seed).integers(0, len(delta), size=(draws, len(delta)))
    # Resampled families that are missing (NaN) drop out of that draw's mean, as in the main analysis.
    picked = np.where(ok[idx], delta[idx], np.nan)
    means = np.nanmean(picked, axis=1)
    lo, hi = np.nanpercentile(means, [2.5, 97.5])
    return float(np.mean(delta[ok])), float(lo), float(hi)


def verdict(primary: Sequence[float], weak_lo: float, thresholds: Mapping[str, float]) -> str:
    """The pre-registered rule applied to (estimate, lo, hi) and the weak-recall lower bound.

    .. code-block:: python

        verdict((0.05, 0.01, 0.09), 0.0, {"primary_delta": 0.03, "weak_guard": -0.01})
    """
    d, lo, hi = primary
    if d >= thresholds["primary_delta"] and lo > 0 and weak_lo >= thresholds["weak_guard"]:
        return "promising"
    if hi < thresholds["primary_delta"]:
        return "useful gain excluded"
    return "inconclusive"


def check(run_dir: Path) -> dict[str, Any]:
    """Recompute and compare; returns the comparison record.

    .. code-block:: python

        check(Path("reports/v4/v4-r1"))["agrees"]
    """
    manifest = json.loads((run_dir / "run_manifest.json").read_text())
    decision = json.loads((run_dir / "decision.json").read_text())
    scores = pd.read_parquet(run_dir / "tables" / "frame_scores.parquet")
    dev = pd.read_parquet(run_dir / "inputs" / "dev_frames.parquet")
    families = dev.family_id.to_numpy().astype(str)
    order = sorted(set(families.tolist()))
    ev = manifest["evaluation"]
    weights = {k: float(v) for k, v in ev["physical_weights"].items()}
    draws, seed = int(ev["bootstrap"]["draws"]), int(ev["bootstrap"]["seed"])
    m1 = [f"M1_s{s}" for s in manifest["seeds"]]
    out: dict[str, Any] = {"run_dir": str(run_dir), "families": order, "bootstrap": {"draws": draws, "seed": seed}}
    for endpoint, key in (("S", "primary"), ("weak_recall", "weak_recall")):
        base = physical(scores, families, "M0", endpoint, weights, order)
        arm = np.nanmean(np.stack([physical(scores, families, e, endpoint, weights, order) for e in m1]), axis=0)
        est, lo, hi = bootstrap(arm - base, draws, seed)
        saved = decision.get(key) or {}
        diffs = {k: abs(v - float(saved.get(k, np.nan))) for k, v in (("delta", est), ("lo", lo), ("hi", hi))}
        out[endpoint] = {"recomputed": {"delta": est, "lo": lo, "hi": hi},
                         "decision_json": {k: saved.get(k) for k in ("delta", "lo", "hi")},
                         "abs_difference": diffs, "agrees": bool(all(d <= TOL for d in diffs.values()))}
    rec = out["S"]["recomputed"]
    out["verdict"] = {"recomputed": verdict((rec["delta"], rec["lo"], rec["hi"]),
                                            out["weak_recall"]["recomputed"]["lo"], manifest["thresholds"]),
                      "decision_json": decision.get("verdict")}
    # An "incomplete" decision rests on integrity checks this script does not repeat.
    out["verdict"]["agrees"] = (decision.get("verdict") == "incomplete"
                                or out["verdict"]["recomputed"] == decision.get("verdict"))
    out["agrees"] = bool(out["S"]["agrees"] and out["weak_recall"]["agrees"] and out["verdict"]["agrees"])
    return out


def main(argv: Sequence[str] | None = None) -> int:
    """Command line: run folder, optional output folder for ``check.json``.

    .. code-block:: bash

        python -I verification/v4_check_decision.py reports/v4/v4-r1 --out /tmp/check
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--out", type=Path, default=None, help="folder for check.json (default: print only)")
    args = parser.parse_args(argv)
    result = check(args.run_dir)
    text = json.dumps(result, indent=2, default=float)
    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "check.json").write_text(text + "\n")
    print(text)
    print("INDEPENDENT CHECK", "AGREES" if result["agrees"] else "DISAGREES")
    return 0 if result["agrees"] else 1


if __name__ == "__main__":
    sys.exit(main())
