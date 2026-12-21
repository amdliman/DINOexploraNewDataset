"""Step 12. Do points that sit together in the 2-D maps show similar diffraction images?

    .venv/bin/python scripts/12_map_neighbours.py

Scores the UMAP maps that the pages draw, for the three page sets (block 2; blocks 2, 5, 8 and 11 fused; the
physics-aligned reduction of the fused blocks), at frame level and at patch level.

"Similar images" are the 10 nearest by raw pixel distance: whole frames (65,536 pixels of the log-window input) at
frame level, and 16 x 16 patches (256 pixels) at patch level, among the 40,000 patches the pages draw.

    pixel neighbours kept    share of a point's 10 pixel neighbours that are also among its 10 nearest in the map
    nearest: same crystal    the nearest point in the map is the same crystal
    nearest: same angle      ... has the same convergence angle
    nearest: thickness gap   median thickness difference to the nearest point (A)
    nearest: gap in a physical quantity, against the gap to a random other point (lower is closer)

Output: ``outputs/analysis/metrics_maps.json``.
"""

import json
import warnings
from pathlib import Path

import numpy as np
from sklearn.neighbors import NearestNeighbors

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "outputs" / "features"
ANALYSIS = ROOT / "outputs" / "analysis"
K = 10
SETS = (("block 2 (first pages)", ""), ("blocks 2 + 5 + 8 + 11, fused", "b2_5_8_11"),
        ("blocks 2 + 5 + 8 + 11, physics-aligned", "physics"))
NEIGHBORS = (15, 50)


def knn(x: np.ndarray, k: int) -> np.ndarray:
    return NearestNeighbors(n_neighbors=k + 1).fit(x).kneighbors(x, return_distance=False)[:, 1:]


def kept(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean([len(np.intersect1d(p, q)) for p, q in zip(a, b)]) / a.shape[1])


def main() -> None:
    labels = np.load(ROOT / "outputs" / "labels.npz")
    physics = np.load(ANALYSIS / "physics_targets.npz")
    n = len(labels["frame_file"])
    spec, alpha = labels["frame_specimen"], labels["frame_alpha_mrad"]
    thick = labels["frame_thickness"].astype(np.float64)
    rng = np.random.default_rng(0)
    out = {"settings": {"k": K, "chance frames": K / (n - 1)}, "frames": {}, "patches": {}}

    # ---- frame level
    window = np.load(FEATURES / "window.npy", mmap_mode="r")
    pix = np.concatenate([window[i:i + 250].astype(np.float32).reshape(-1, 65536) for i in range(0, n, 250)])
    pix_nn = knn(pix, K)
    del pix
    scattered = physics["scattered fraction"].astype(np.float64)
    random_gap = float(np.abs(scattered - scattered[rng.permutation(n)]).mean())
    for name, folder in SETS:
        saved = np.load(ANALYSIS / folder / "frame.npz")
        for key in sorted({k.rsplit("|", 1)[0] for k in saved.files if k.endswith("|rows") and "|all angles|" in k + "|"}):
            assert (saved[f"{key}|rows"] == np.arange(n)).all()
            for nb in NEIGHBORS:
                near = knn(saved[f"{key}|umap_n{nb}"], K)
                first = near[:, 0]
                same = (spec[first] == spec) & (alpha[first] == alpha)
                out["frames"][f"{name} | {key.split('|')[0]} | n={nb}"] = {
                    "pixel neighbours kept": kept(near, pix_nn), "nearest: same crystal": float((spec[first] == spec).mean()),
                    "nearest: same angle": float((alpha[first] == alpha).mean()),
                    "nearest: thickness gap (A)": float(np.median(np.abs(thick[first] - thick))),
                    "nearest: thickness gap, same crystal and angle (A)": float(np.median(np.abs(thick[first] - thick)[same])),
                    "nearest: scattered-fraction gap": float(np.abs(scattered[first] - scattered).mean()),
                    "random: scattered-fraction gap": random_gap}

    # ---- patch level: the 40,000 patches the pages draw
    base = np.load(ANALYSIS / "patch.npz")
    rows = base["umap_rows"]
    frame = rows // 256
    whole = np.load(FEATURES / "window.npy")
    pixels = whole.reshape(n, 16, 16, 16, 16).transpose(0, 1, 3, 2, 4).reshape(n * 256, 256)[rows].astype(np.float32)
    del whole
    pix_nn = knn(pixels, K)
    quantities = {"intensity": base["prop_mean_w"].reshape(-1)[rows], "radius (px)": base["prop_radius"].reshape(-1)[rows],
                  "disk overlap": physics["disk overlap"].reshape(-1)[rows],
                  "overlapping disks": physics["disk multiplicity"].reshape(-1)[rows],
                  "strong centres": physics["n strong"].reshape(-1)[rows],
                  "thickness (A)": thick[frame]}
    shuffled = rng.permutation(len(rows))
    out["settings"]["chance patches"] = K / (len(rows) - 1)
    for name, folder in SETS:
        saved = np.load(ANALYSIS / folder / "patch.npz")
        assert (saved["umap_rows"] == rows).all()
        for nb in NEIGHBORS:
            near = knn(saved[f"umap_n{nb}"], K)
            first = near[:, 0]
            entry = {"pixel neighbours kept": kept(near, pix_nn),
                     "nearest: same angle": float((alpha[frame[first]] == alpha[frame]).mean()),
                     "nearest: same crystal": float((spec[frame[first]] == spec[frame]).mean())}
            for q, v in quantities.items():
                v = v.astype(np.float64)
                entry[f"nearest: {q} gap"] = float(np.abs(v[first] - v).mean())
                entry[f"random: {q} gap"] = float(np.abs(v[shuffled] - v).mean())
            out["patches"][f"{name} | n={nb}"] = entry
    (ANALYSIS / "metrics_maps.json").write_text(json.dumps(out, indent=1))

    print(f"frames (chance for pixel neighbours kept: {out['settings']['chance frames']:.3f})")
    for name, e in out["frames"].items():
        print(f"  {name:88s} kept {e['pixel neighbours kept']:.3f} | crystal {e['nearest: same crystal']:.3f} | angle "
              f"{e['nearest: same angle']:.3f} | thickness gap {e['nearest: thickness gap (A)']:.0f} A | scattered gap "
              f"{e['nearest: scattered-fraction gap']:.3f} (random {e['random: scattered-fraction gap']:.3f})")
    print(f"patches (chance for pixel neighbours kept: {out['settings']['chance patches']:.4f})")
    for name, e in out["patches"].items():
        print(f"  {name:52s} kept {e['pixel neighbours kept']:.3f} | angle {e['nearest: same angle']:.3f} | " + " | ".join(
            f"{q} {e[f'nearest: {q} gap']:.2f} ({e[f'random: {q} gap']:.2f})" for q in quantities))


if __name__ == "__main__":
    main()
