"""Step 1. Bragg-center labels and frame metadata for every frame of the local archive.

Runs in the existing py4DSTEM environment, because the labelling rule needs ``py4DSTEM``:

    /mnt/data/envs/py4dstem/bin/python scripts/01_labels.py

The centers come from the DINOexploraNewDataset repository's own ``a7.py`` (rule "A7"), loaded by file path and
applied unchanged to each ``dataPots`` plane. The convergence angle is not stored in the files, so the nominal
angle (1, 2 or 4 mrad) is inferred from the size of ``dataProbe``.

Output: ``outputs/labels.npz``
    frame table (one row per frame, in a fixed order) and all accepted centers with their frame index.
"""

import importlib.util
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np

DATA = Path("/opt/dlami/nvme/unrotated_h5_000001-000100")
A7_PATH = Path("/mnt/data/DINOexploraNewDataset/src/dinoexplora_pilot/a7.py")
OUT = Path(__file__).resolve().parents[1] / "outputs" / "labels.npz"
NOMINAL_MRAD = (1.0, 2.0, 4.0)


def load_a7():
    spec = importlib.util.spec_from_file_location("a7", A7_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules["a7"] = module
    spec.loader.exec_module(module)
    return module


def one_file(path: str) -> dict:
    a7 = load_a7()
    with h5py.File(path, "r") as h:
        pots = h["dataPots"][...]
        probe = h["dataProbe"][...]
        qx, qy = h["qx"][...].ravel(), h["qy"][...].ravel()
        thick = h["thicknesses"][...].astype(np.int64)
    # Probe radius from the area above half maximum; the nominal angle is the closest of 1, 2 and 4 mrad.
    radius_px = float(np.sqrt((probe > probe.max() / 2).sum() / np.pi))
    nominal_px = np.array([a * 1e-3 / a7.WAVELENGTH_A / a7.DQ for a in NOMINAL_MRAD])
    alpha = NOMINAL_MRAD[int(np.argmin(np.abs(np.log(nominal_px / radius_px))))]
    rows, cols, zs, igs, depth = [], [], [], [], []
    for t in range(pots.shape[2]):
        plane = np.ascontiguousarray(pots[:, :, t]).astype(np.float32, copy=False)
        peaks = a7.detect_a7(plane, qx=qx, qy=qy, alpha_mrad=alpha, energy_kV=a7.ENERGY_KV).peaks
        rows.append(peaks["row"].to_numpy(np.float32))
        cols.append(peaks["col"].to_numpy(np.float32))
        zs.append(peaks["z"].to_numpy(np.float32))
        igs.append(peaks["I_G"].to_numpy(np.float32))
        depth.append(np.full(len(peaks), t, np.int16))
    return {"path": path, "alpha": alpha, "probe_radius_px": radius_px, "probe_sum": float(probe.sum(dtype=np.float64)),
            "thick": thick, "row": np.concatenate(rows), "col": np.concatenate(cols), "z": np.concatenate(zs),
            "I_G": np.concatenate(igs), "depth": np.concatenate(depth)}


def main() -> None:
    files = sorted(str(p) for p in DATA.glob("*/*.h5"))
    assert len(files) == 100, len(files)
    start = time.time()
    with Pool(4) as pool:
        results = pool.map(one_file, files, chunksize=1)
    specimens = sorted({Path(f).parent.name for f in files})
    spec_index = {s: i for i, s in enumerate(specimens)}

    frame = {k: [] for k in ("file", "specimen", "alpha_mrad", "probe_radius_px", "probe_sum", "depth_index",
                             "thickness")}
    peak = {k: [] for k in ("frame", "row", "col", "z", "I_G")}
    n_frames = 0
    for file_index, r in enumerate(results):
        n_depth = len(r["thick"])
        for t in range(n_depth):
            frame["file"].append(file_index)
            frame["specimen"].append(spec_index[Path(r["path"]).parent.name])
            frame["alpha_mrad"].append(r["alpha"])
            frame["probe_radius_px"].append(r["probe_radius_px"])
            frame["probe_sum"].append(r["probe_sum"])
            frame["depth_index"].append(t)
            frame["thickness"].append(int(r["thick"][t]))
        peak["frame"].append(n_frames + r["depth"].astype(np.int32))
        for k in ("row", "col", "z", "I_G"):
            peak[k].append(r[k])
        n_frames += n_depth

    out = {f"frame_{k}": np.asarray(v) for k, v in frame.items()}
    out |= {f"peak_{k}": np.concatenate(v) for k, v in peak.items()}
    out["files"] = np.asarray([str(Path(f).relative_to(DATA)) for f in files])
    out["specimens"] = np.asarray(specimens)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, **out)

    counts = np.bincount(out["peak_frame"], minlength=n_frames)
    print(f"frames {n_frames}, files {len(files)}, specimens {len(specimens)}, {time.time() - start:.0f} s")
    print("frames per nominal angle:", {a: int((out['frame_alpha_mrad'] == a).sum()) for a in NOMINAL_MRAD})
    print("probe radius per angle:", {a: sorted({round(float(x), 2) for x in out['frame_probe_radius_px'][out['frame_alpha_mrad'] == a]})
                                      for a in NOMINAL_MRAD})
    print(f"centers: total {len(out['peak_row'])}, per frame min {counts.min()}, median {int(np.median(counts))}, "
          f"max {counts.max()}, frames with none {(counts == 0).sum()}")
    print("median centers per frame by angle:", {a: int(np.median(counts[out['frame_alpha_mrad'] == a])) for a in NOMINAL_MRAD})
    print("saved", OUT)


if __name__ == "__main__":
    main()
