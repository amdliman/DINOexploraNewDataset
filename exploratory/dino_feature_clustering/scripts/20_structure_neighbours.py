"""Step 20. Do frames of crystals with the same structure sit together in the 2-D frame maps?

For every frame map of step 16 (ten frame descriptions, two distances, three seeds): take each frame's nearest frame
of a *different* crystal at the same convergence angle, and count how often that crystal has the same crystal system,
and the same lattice (crystal system with the centering of the space group). The same crystal is left out because it
shares its own structure, and the angle is fixed because the maps separate angles first.

The reference is the same count with the structure labels shuffled among the 34 crystals (2,000 shuffles), which keeps
the neighbours and the class sizes and accounts for the 25 frames of a crystal at one angle moving together. Every map
is fitted on all crystals, and nothing is predicted for held-out crystals here.

Reads ``umap_blocks.npz``, ``labels.npz`` and ``crystals.csv``; writes ``outputs/analysis/metrics_structure.json``.

    .venv/bin/python scripts/20_structure_neighbours.py
"""

import collections
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
ANALYSIS = ROOT / "outputs" / "analysis"
SHUFFLES = 2000
SEEDS = (0, 1, 2)
METRICS = ("euclidean", "cosine")
LABELS = (("crystal_system", "crystal system"), ("lattice", "lattice"))


def nearest_other(xy: np.ndarray, spec: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """Index of each frame's nearest frame of another crystal at the same convergence angle."""
    out = np.empty(len(xy), np.int64)
    for a in np.unique(angle):
        idx = np.flatnonzero(angle == a)
        k = min(len(idx), int(np.bincount(spec[idx]).max()) + 1)        # enough to get past the frame's own crystal
        _, nb = NearestNeighbors(n_neighbors=k).fit(xy[idx]).kneighbors(xy[idx])
        for row, i in zip(nb, idx):
            out[i] = next(idx[j] for j in row if spec[idx[j]] != spec[i])
    return out


def main() -> None:
    labels = np.load(ROOT / "outputs" / "labels.npz")
    saved = np.load(ANALYSIS / "umap_blocks.npz")
    with open(ROOT / "outputs" / "crystals.csv", newline="") as handle:
        crystals = list(csv.DictReader(handle))
    if not all(c["crystal_system"] and c["lattice"] for c in crystals):
        raise SystemExit("crystals.csv does not give the structure of every crystal")
    spec, angle = labels["frame_specimen"].astype(np.int64), labels["frame_alpha_mrad"]
    names = sorted({k.split("|")[1] for k in saved.files if k.startswith("frames|")},
                   key=lambda n: [k.split("|")[1] for k in saved.files if k.startswith("frames|")].index(n))
    rng = np.random.default_rng(0)
    out = {"settings": {"shuffles": SHUFFLES, "seeds": list(SEEDS), "frames": int(len(spec)), "crystals": len(crystals),
                        "classes": {label: {v: sum(1 for c in crystals if c[field] == v) for v in sorted({c[field] for c in crystals})}
                                    for field, label in LABELS}},
           "maps": {}}
    for name in names:
        out["maps"][name] = {}
        for metric in METRICS:
            pairs = [nearest_other(saved[f"frames|{name}|{metric}|seed {s}|n=15|min_dist=0.1"], spec, angle) for s in SEEDS]
            entry = {}
            for field, label in LABELS:
                codes = np.unique([c[field] for c in crystals], return_inverse=True)[1]
                observed, mean, top, p = [], [], [], []
                for other in pairs:
                    a, b = spec, spec[other]
                    obs = float(np.mean(codes[a] == codes[b]))
                    null = np.array([np.mean((q := rng.permutation(codes))[a] == q[b]) for _ in range(SHUFFLES)])
                    observed.append(obs); mean.append(float(null.mean())); top.append(float(np.quantile(null, 0.95)))
                    p.append(float((np.sum(null >= obs) + 1) / (SHUFFLES + 1)))
                # Which pairs of crystals give the matches, over the three seeds together.
                counts = collections.Counter()
                for other in pairs:
                    same = codes[spec] == codes[spec[other]]
                    counts.update(tuple(sorted(pair)) for pair in zip(spec[same].tolist(), spec[other][same].tolist()))
                ranked = counts.most_common(3)
                entry[label] = {"same structure, nearest other crystal": float(np.mean(observed)),
                                "range over seeds": [min(observed), max(observed)],
                                "shuffled labels, mean": float(np.mean(mean)), "shuffled labels, 95th percentile": float(np.mean(top)),
                                "p per seed": p, "crystal pairs with a match": len(counts),
                                "share of matches from the three most frequent pairs": sum(n for _, n in ranked) / max(sum(counts.values()), 1),
                                "three most frequent pairs": [[int(a), int(b), n / sum(counts.values())] for (a, b), n in ranked]}
            out["maps"][name][metric] = entry
            print(f"{name:<28} {metric:<9} " + " | ".join(
                f"{label}: {e['same structure, nearest other crystal']:.3f} (shuffled {e['shuffled labels, mean']:.3f}, "
                f"95th {e['shuffled labels, 95th percentile']:.3f}, p {max(e['p per seed']):.3f})" for label, e in entry.items()))
    (ANALYSIS / "metrics_structure.json").write_text(json.dumps(out, indent=1))
    print("wrote", ANALYSIS / "metrics_structure.json")


if __name__ == "__main__":
    main()
