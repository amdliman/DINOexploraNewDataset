"""Step 10. Physical quantities of each patch and frame, and which representation explains them best.

    .venv/bin/python scripts/10_physics.py

Part A builds the physical quantities ("targets") from the simulation files; part B scores representations.

Targets. ``dataPots`` is the magnitude of the Fourier transform of the specimen potential near qz = 0, so its square
blurred by the probe is the *kinematic* (single-scattering) diffraction pattern. Comparing it with the measured
frame gives measures of dynamical scattering.

    per patch
        radius                  distance of the patch centre from the pattern centre (px)
        n centres               labelled Bragg centres in the patch
        n strong                of the frame's strongest 10% of centres (by the labelling rule's strength)
        disk coverage           share of the patch inside a probe-sized disk around a strong centre
        disk overlap            share of the patch inside two or more such disks
        disk multiplicity       mean number of disks, over all labelled centres, that cover a pixel
        intensity               mean of the model input (log window) in the patch
        kinematic intensity     log of the kinematic pattern in the patch, relative to the frame's scattered intensity
        excess over kinematic   log ratio of measured to kinematic intensity in the patch: positive where multiple
                                scattering and thermal diffuse scattering add intensity, negative where strong
                                beams are depleted. It cannot separate double scattering from diffuse scattering.
    per frame (given to every patch of the frame)
        thickness               specimen thickness (A)
        angle                   convergence angle, as log2 of 1, 2, 4 mrad
        scattered fraction      share of the intensity outside the direct-beam disk
        kinematic agreement     correlation of the measured and the kinematic pattern outside the direct beam;
                                near 1 for a thin, kinematic frame and low for a dynamical one

Representations. For each, 12 k-means clusters are fitted in the reduced space on fit crystals and scored on
held-out crystals by eta2 (share of a target's variance explained by cluster membership), and a linear read-out of
each target from the reduced space is scored by R2.

    unsupervised: PCA to 50 dimensions of block 2 (unscaled, as the first pages), of blocks 2, 5, 8 and 11
                  standardized, and of the four blocks together standardized
    physics-aligned: ridge regression from the standardized features onto the standardized targets, fitted on fit
                  crystals; the reduced space is the predicted targets. This is a supervised reduction. The
                  four-block alignment is also run with stronger ridge penalties, because the per-frame targets
                  have only one value per frame and over-fit more easily.
    controls:     the same alignment from the raw pixels of the patch, and from the patch position alone

Three crystal splits of 24 fit and 10 held-out crystals (seed 0 is the split of ``03_analyze.py``).

Outputs: ``outputs/analysis/physics_targets.npz``, ``outputs/analysis/metrics_physics.json``.
"""

import json
import time
import warnings
from pathlib import Path

import h5py
import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA = Path("/opt/dlami/nvme/unrotated_h5_000001-000100")
FEATURES = ROOT / "outputs" / "features"
ANALYSIS = ROOT / "outputs" / "analysis"
WAVELENGTH_A = 12398.4193 / np.sqrt(300000.0 * (300000.0 + 2 * 510998.95))
DQ = 0.02
SPLITS = (0, 1, 2)
N_HELD_OUT = 10
TRAIN, TEST = 200_000, 100_000
K = 12
PCA_DIMS = 50
ALPHA = 10.0
STRONGER = (1e3, 1e4, 1e5)      # stronger ridge penalties tried for the four-block alignment
TOP = 0.10
BLOCKS = (2, 5, 8, 11)
PATCH_TARGETS = ("radius", "n centres", "n strong", "disk coverage", "disk overlap", "disk multiplicity", "intensity",
                 "kinematic intensity", "excess over kinematic")
FRAME_TARGETS = ("thickness", "angle", "scattered fraction", "kinematic agreement")
TARGETS = PATCH_TARGETS + FRAME_TARGETS
START = time.time()


def log(message: str) -> None:
    print(f"[{time.time() - START:5.0f} s] {message}", flush=True)


def patch_mean(a: np.ndarray) -> np.ndarray:
    return a.reshape(16, 16, 16, 16).mean((1, 3))


def convolve(a: np.ndarray, kernel_fft: np.ndarray) -> np.ndarray:
    return np.real(np.fft.ifft2(np.fft.fft2(a) * kernel_fft))


# ---------------------------------------------------------------------------------------------------------------------
# Part A: targets
# ---------------------------------------------------------------------------------------------------------------------

def build_targets(labels) -> dict:
    n = len(labels["frame_file"])
    yy, xx = np.mgrid[:256, :256]
    rad = np.hypot(yy - 128, xx - 128)
    out = {name: np.zeros((n, 16, 16), np.float32) for name in PATCH_TARGETS if name not in ("radius", "n centres", "intensity")}
    out |= {name: np.zeros(n, np.float32) for name in ("scattered fraction", "kinematic agreement")}

    frame, strength = labels["peak_frame"].astype(np.int64), labels["peak_I_G"].astype(np.float64)
    order = np.lexsort((-strength, frame))
    count = np.bincount(frame, minlength=n)
    bounds = np.searchsorted(frame[order], np.arange(n + 1))
    rank = np.empty(len(frame), np.int64)
    rank[order] = np.arange(len(frame)) - bounds[frame[order]]
    strong = rank < np.ceil(TOP * count[frame])
    pr, pc = np.rint(labels["peak_row"]).astype(np.int64), np.rint(labels["peak_col"]).astype(np.int64)
    by_frame = np.argsort(frame, kind="stable")
    fb = np.searchsorted(frame[by_frame], np.arange(n + 1))

    for file_index, rel in enumerate(labels["files"]):
        rows = np.flatnonzero(labels["frame_file"] == file_index)
        alpha = float(labels["frame_alpha_mrad"][rows[0]])
        with h5py.File(DATA / str(rel), "r") as h:
            meas, pots, probe = h["dataMeas"][...], h["dataPots"][...], h["dataProbe"][...]
        disk_radius = alpha * 1e-3 / WAVELENGTH_A / DQ
        beam = rad <= disk_radius + 1                          # the labelling rule's direct-beam radius
        outside = ~beam
        probe_fft = np.fft.fft2(np.fft.ifftshift(probe / probe.sum()))
        disk_fft = np.fft.fft2(np.fft.ifftshift((rad <= disk_radius).astype(np.float64)))
        for t, f in enumerate(rows):
            m, p = meas[..., t].astype(np.float64), pots[..., t].astype(np.float64)
            p[rad <= 2.5] = 0                                  # the zero-order peak (mean potential) scatters nothing
            kin = np.maximum(convolve(p ** 2, probe_fft), 0)
            scattered = m[outside].sum()
            kin *= scattered / kin[outside].sum()              # the same scattered intensity, distributed kinematically
            out["scattered fraction"][f] = 1 - m[beam].sum() / m.sum()
            out["kinematic agreement"][f] = np.corrcoef(m[outside], kin[outside])[0, 1]
            level = m[outside].mean()
            eps = 0.05 * level
            mp, kp = patch_mean(m), patch_mean(kin)
            out["kinematic intensity"][f] = np.log((kp + eps) / level)
            out["excess over kinematic"][f] = np.log((mp + eps) / (kp + eps))
            idx = by_frame[fb[f]:fb[f + 1]]
            impulses_all = np.zeros((256, 256))
            np.add.at(impulses_all, (pr[idx], pc[idx]), 1)
            s = idx[strong[idx]]
            impulses_strong = np.zeros((256, 256))
            np.add.at(impulses_strong, (pr[s], pc[s]), 1)
            cover = np.rint(convolve(impulses_strong, disk_fft))
            out["disk coverage"][f] = patch_mean((cover >= 1).astype(np.float64))
            out["disk overlap"][f] = patch_mean((cover >= 2).astype(np.float64))
            out["disk multiplicity"][f] = patch_mean(np.rint(convolve(impulses_all, disk_fft)))
            flat = (pr[s] // 16) * 16 + pc[s] // 16
            out["n strong"][f] = np.bincount(flat, minlength=256).reshape(16, 16)
        if (file_index + 1) % 25 == 0:
            log(f"targets: {file_index + 1}/{len(labels['files'])} files")
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Part B: representations
# ---------------------------------------------------------------------------------------------------------------------

def standardize(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mu, sd = a.mean(0), a.std(0) + 1e-6
    return ((a - mu) / sd).astype(np.float32), ((b - mu) / sd).astype(np.float32)


def eta_squared(values: np.ndarray, clusters: np.ndarray) -> float:
    values = values.astype(np.float64)
    total = ((values - values.mean()) ** 2).sum()
    means = np.bincount(clusters, weights=values, minlength=K) / np.maximum(np.bincount(clusters, minlength=K), 1)
    return float(1 - ((values - means[clusters]) ** 2).sum() / total)


def r2_columns(true: np.ndarray, pred: np.ndarray) -> np.ndarray:
    return 1 - ((true - pred) ** 2).sum(0) / ((true - true.mean(0)) ** 2).sum(0)


def score(z_fit, z_test, y_fit, y_test, predicted=None) -> dict:
    """Clusters in the reduced space, and a linear read-out of every target from it; both on held-out tokens."""
    clusters = KMeans(n_clusters=K, n_init=3, random_state=0).fit(z_fit).predict(z_test)
    if predicted is None:
        predicted = Ridge(alpha=ALPHA).fit(z_fit, y_fit).predict(z_test)
    r2 = r2_columns(y_test, predicted)
    return {"eta2": {t: eta_squared(y_test[:, i], clusters) for i, t in enumerate(TARGETS)},
            "r2": {t: float(r2[i]) for i, t in enumerate(TARGETS)}}


def summarize(runs: list[dict]) -> dict:
    return {kind: {t: {"mean": float(np.mean([r[kind][t] for r in runs])), "min": float(np.min([r[kind][t] for r in runs])),
                       "max": float(np.max([r[kind][t] for r in runs]))} for t in TARGETS} for kind in ("eta2", "r2")}


def main() -> None:
    labels = np.load(ROOT / "outputs" / "labels.npz")
    props = np.load(ANALYSIS / "patch.npz")
    n = len(labels["frame_file"])
    n_spec = len(labels["specimens"])

    path = ANALYSIS / "physics_targets.npz"
    if path.exists():
        built = dict(np.load(path))
        log("targets loaded")
    else:
        built = build_targets(labels)
        np.savez_compressed(path, **built)
        log("targets built and saved")
    ones = np.ones((1, 16, 16), np.float32)
    full = {"radius": props["prop_radius"], "n centres": props["prop_n_centers"].astype(np.float32),
            "intensity": props["prop_mean_w"],
            "thickness": labels["frame_thickness"].astype(np.float32)[:, None, None] * ones,
            "angle": np.log2(labels["frame_alpha_mrad"]).astype(np.float32)[:, None, None] * ones,
            "scattered fraction": built["scattered fraction"][:, None, None] * ones,
            "kinematic agreement": built["kinematic agreement"][:, None, None] * ones}
    full |= {t: built[t] for t in PATCH_TARGETS if t not in full}
    y_all = np.stack([full[t].reshape(-1) for t in TARGETS], 1).astype(np.float32)
    assert np.isfinite(y_all).all()
    for t in ("scattered fraction", "kinematic agreement"):
        by = {int(th): float(built[t][labels["frame_thickness"] == th].mean()) for th in (20, 100, 260, 500)}
        log(f"{t} by thickness (A): {by}")

    tokens = {b: np.load(FEATURES / f"tokens_b{b:02d}.npy", mmap_mode="r").reshape(n * 256, 384) for b in BLOCKS}
    window = np.load(FEATURES / "window.npy")
    pixels = window.reshape(n, 16, 16, 16, 16).transpose(0, 1, 3, 2, 4).reshape(n * 256, 256)
    token_spec = np.repeat(labels["frame_specimen"].astype(np.int64), 256)

    runs: dict[str, list[dict]] = {}
    for seed in SPLITS:
        held = np.random.default_rng(seed).permutation(n_spec)[:N_HELD_OUT]
        train = ~np.isin(token_spec, held)
        rng = np.random.default_rng(200 + seed)
        tr = np.sort(rng.choice(np.flatnonzero(train), TRAIN, replace=False))
        te = np.sort(rng.choice(np.flatnonzero(~train), TEST, replace=False))
        y_fit_raw, y_test_raw = y_all[tr], y_all[te]
        mu, sd = y_fit_raw.mean(0), y_fit_raw.std(0) + 1e-6
        y_fit, y_test = (y_fit_raw - mu) / sd, (y_test_raw - mu) / sd

        def unsupervised(name, a, b):
            pca = PCA(n_components=PCA_DIMS, svd_solver="covariance_eigh").fit(a)
            runs.setdefault(name, []).append(score(pca.transform(a), pca.transform(b), y_fit, y_test))

        def aligned(name, a, b, alpha=ALPHA):
            model = Ridge(alpha=alpha).fit(a, y_fit)
            runs.setdefault(name, []).append(score(model.predict(a), model.predict(b), y_fit, y_test, model.predict(b)))

        raw2 = (tokens[2][tr].astype(np.float32), tokens[2][te].astype(np.float32))
        unsupervised("block 2, unscaled, PCA (first pages)", *raw2)
        std = {}
        for b in BLOCKS:
            std[b] = standardize(tokens[b][tr].astype(np.float32), tokens[b][te].astype(np.float32))
            unsupervised(f"block {b}, standardized, PCA", *std[b])
        combined = (np.hstack([std[b][0] for b in BLOCKS]), np.hstack([std[b][1] for b in BLOCKS]))
        unsupervised("blocks 2 + 5 + 8 + 11, standardized, PCA", *combined)
        aligned("block 2, physics-aligned", *std[2])
        aligned("block 11, physics-aligned", *std[11])
        aligned("blocks 2 + 5 + 8 + 11, physics-aligned", *combined)
        for alpha in STRONGER:
            aligned(f"blocks 2 + 5 + 8 + 11, physics-aligned, ridge {alpha:g}", *combined, alpha=alpha)
        del combined, std
        aligned("raw pixels, physics-aligned (control)", *standardize(pixels[tr].astype(np.float32), pixels[te].astype(np.float32)))
        onehot = lambda idx: np.eye(256, dtype=np.float32)[idx % 256]      # noqa: E731
        aligned("position only (control)", onehot(tr), onehot(te))
        log(f"split {seed} done")

    out = {"settings": {"splits": list(SPLITS), "held_out": N_HELD_OUT, "train tokens": TRAIN, "test tokens": TEST, "k": K,
                        "pca_dims": PCA_DIMS, "ridge alpha": ALPHA, "strong share": TOP, "targets": list(TARGETS)},
           "results": {name: summarize(r) for name, r in runs.items()}}
    (ANALYSIS / "metrics_physics.json").write_text(json.dumps(out, indent=1))

    short = [t[:12] for t in TARGETS]
    for kind, title in (("eta2", f"eta2 of {K} clusters"), ("r2", "linear read-out R2")):
        print(f"\n{title} on held-out crystals (mean over {len(SPLITS)} splits)")
        print(f"{'representation':44s} " + " ".join(f"{s:>12s}" for s in short))
        for name, res in out["results"].items():
            print(f"{name:44s} " + " ".join(f"{res[kind][t]['mean']:12.3f}" for t in TARGETS))


if __name__ == "__main__":
    main()
