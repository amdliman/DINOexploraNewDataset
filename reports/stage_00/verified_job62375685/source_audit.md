# Stage 0 source audit

This audit was written on 2026-12-01 from read-only inspection of the sources below. Byte identities for 45 reference files, including the weights, are in [source_hashes.csv](source_hashes.csv). Cell S0-01 of `notebooks/stage00_environment_check.ipynb` recomputes them.

## 1. Identities

| Source | Identity |
| --- | --- |
| `$PREV` = `17_DINOexplora` | Not a Git repository. Its files are identified by SHA-256 in `source_hashes.csv`. |
| `$SIM` = `18_GenerateData/4D-MAKE-abTEM` | Git `c8f3cd06e4ade309bf2a2238b9f00585f752588a` plus uncommitted work. `abTEM_simulation.py` has 29 added lines that introduce `make_potential`. `scripts/partial_thermal.py`, the `*_B/_C/_D/_E` conditions and later notebooks are untracked. `$ARCHIVE/run_manifest.json → code.sha256` records `abTEM_simulation.py`, `training_utils.py`, `scripts/partial_thermal.py`, `scripts/pilot_metrics.py` and `uv.lock`. These five match the current working-tree files byte for byte, so **file hashes, not the commit, identify the archive generator**. Only `notebooks/3_partial_thermal.ipynb` changed after the archive run. |
| Vendored DINOv3 | `third_party/dinov3` is a fresh clone of `https://github.com/facebookresearch/dinov3.git`, detached at `6876159a11b4df116f30f667f8c9888617df0751`, with a clean tree. |
| Weights | `$STEM/12_DINO/weights/dinov3_vits16_pretrain_lvd1689m-08c60483.pth`, 86,531,063 bytes, SHA-256 `08c60483bc63c04f533611e34bf70b120eedb7240f469bc16e9e20bf344b941d`. This matches the required digest. |
| Legacy catalog | `$SOURCE/master_simulation.pkl`, SHA-256 `6bc0238a…`. This equals `run_manifest.json → settings.simulation.source_catalog_sha256`. |
| Optical conditions | `$SIM/conditions/{baseline,defocus_p_B,defocus_m_C,astig_D,alpha105_E}.json` equal `settings.simulation.condition_files_sha256` in the archive manifest. |

## 2. Data-to-target path (abTEM archive generator)

One potential per thermal field feeds both the target and every optical propagation of that field. The single call site is `scripts/partial_thermal.py::_write_field`.

| Step | Function (file:line) | What it does |
| --- | --- | --- |
| 1 | `abTEM_simulation.read_prismatic_xyz` (`abTEM_simulation.py:174`) | Reads the corrected equilibrium XYZ and returns `Atoms`, the per-atom σ and the XYZ SHA-256. |
| 2 | `to_beam_frame` (`abTEM_simulation.py:221`) | Mirrors `z → c − z`, adds 20 Å exit vacuum and sets `pbc = (T, T, F)`. |
| 3 | `partial_thermal.group_normals / displacements / displace` (`partial_thermal.py:78, 89, 113`) | Produces the five PCG64 streams (`shared`, `slot-0..3`). Each stream is seeded by SHA-256 of `[partial-thermal-sampler-v1, 20261129, uuid, draw_id, stream]`. The field is $u_i=\sigma_a(\sqrt\rho Z_{\rm shared}+\sqrt{1-\rho}Z_i)$, applied once to the equilibrium beam-frame atoms. `field_digest` (`:126`) hashes the numbers, cell and float64 positions. |
| 4 | `make_potential` (`abTEM_simulation.py:348`), called at `partial_thermal.py:323` | Builds one static potential (Kirkland, `PotBoundIntegrals`, 512², 2 Å slices, exit planes every 10 slices, 260 slices). |
| 5 | `compute_targets → legacy_targets` (`abTEM_simulation.py:511 → 458`), called at `partial_thermal.py:327` on **the same `potential` object** | Computes `dataPots`, `dataQz` and `qz`: a Tukey-windowed 3D FFT magnitude with a Gaussian $q_z$ filter, cropped and fftshifted onto 256 × 256. `array_digest(dataPots)` gives `targets_sha256`. |
| 6 | `simulate_raw` (`abTEM_simulation.py:406`), called at `partial_thermal.py:338` once per (α, condition) of that field on the same `potential` | Propagates the probe (effective α, aberrations) through it. Returns unnormalized CBEDs `(256,256,25)` and the vacuum probe, with the antialias crop and q = 0 at (128,128). |
| 7 | `write_training_file` (`abTEM_simulation.py:602`), called at `partial_thermal.py:341` | Applies `scale_cbeds` then `scale_probe` (`training_utils.py:158, 148`). Both divide by the **raw probe maximum**, so `max(dataProbe) = 1` and `dataMeas` shares that scale. `save_training_data` (`training_utils.py:582`) writes `thicknesses, qx, qy, qz, dataProbe, dataMeas, dataPots, dataQz`. The file is validated and then published with `os.replace`. A JSON sidecar is written last. |

**Archive layout** (`$ARCHIVE/run_manifest.json`): 5,040 entries = 21 specimens × 5 ρ × 3 α × 16 files, all at draw 0. Per (specimen, ρ, α):

| Field | Conditions stored | Quartet use |
| --- | --- | --- |
| 0 | baseline, defocus_p_B, defocus_m_C, astig_D, alpha105_E | Slot 0 = baseline. The other four are same-field auxiliary controls for the label/physics audit. |
| 1 | baseline, defocus_p_B, defocus_m_C | Slot 1 = one defocus sign per visit |
| 2 | baseline, defocus_p_B, defocus_m_C, astig_D | Slot 2 = astig_D |
| 3 | baseline, defocus_p_B, defocus_m_C, alpha105_E | Slot 3 = alpha105_E |

At ρ = 1 every field aliases to `stored_field = 0`. Each entry records `field_sha256`, `targets_sha256`, `potential_id`, `sim_id`, `semiangle_effective_mrad`, `aberrations_json`, path, size and file SHA-256. Probe sums are not in the manifest and must be read from each file's `dataProbe`. `astig_D` uses `phi12` from `azimuth(uuid, "D", "phi12")`; ThB6 has `phi12 = 0.24465859…` rad.

**Catalog join**: `master_simulation.pkl` has 3,000 rows, one per specimen for each α ∈ {1, 2, 4}. Its `uuid` column joins to `$XYZ/manifest.csv → uuid`, and `filenameOutput` holds the nominal `sim_id`. Example: ThB6 `f248f1b7…`, `mp-1756`, cubic. Its α=1 row is sim `879a4841…`, the same `sim_id` as archive entry 0. Every catalog row has E0 = 300 keV, probeDefocus = 0, cell 50×50×500 Å, 2 Å slices, `numSlices = 10`, 512² and `uvw = NaN` (unrotated).

## 3. Input-to-loss path (previous project, to be adapted)

| Step | Function (file:line in `$PREV/src/explora4d`) | What it does |
| --- | --- | --- |
| 1 | `quartet.FrameCache.frame` (`quartet.py:96`) | Reads a whole `dataMeas` stack and `dataProbe`, checks finite and nonnegative values, and keeps `Σ dataProbe` in float64. **Unbounded cache**, to be replaced in Stage 4. |
| 2 | `quartet.load_quartets` (`quartet.py:113`) | Clean frames `(4,B,H,W)` and probe sums `(4,B)`, slot k read from field k (**fixed field indices**, to be adapted). |
| 3 | `quartet.quartet_doses → poisson.log_uniform_doses` (`quartet.py:151`, `poisson.py:234`) | Independent float64 log-uniform doses per slot from a dedicated generator. |
| 4 | `quartet.quartet_views → poisson.poisson_view → sample_counts` (`quartet.py:162`, `poisson.py:212, 178`) | $s=D/\Sigma P$, counts $\sim$ Poisson$(sI)$ in float64, then $I'=C/s$ cast to float32. CUDA uses native small-rate counts plus exact PTRS rejection (`_cuda_counts`, `poisson.py:144`); CPU uses `torch.poisson`. |
| 5 | `poisson.preprocess = to_model_input ∘ log_window` (`poisson.py:424, 402, 375`) | $w=\mathrm{clip}(\log(1+I'/o)/\log(1+L/o),0,1)$, 3 channels, ImageNet mean/std, applied once. |
| 6 | `ssl.SSLModel.losses` (`ssl.py:182`) | Teacher sees `x[:2]` (Sinkhorn–Knopp, FP32) and the student sees `x[0:4]`. The same realized tensors feed both. |
| 7 | `ssl.combine_losses` (`ssl.py:243`) | DINO cross-entropy averaged equally over the 2 global + 4 local pairs (0,1),(1,0),(0,2),(1,2),(0,3),(1,3), plus `0.1 · (R0 + R1)` KoLeo on pre-head global CLS. |
| 8 | `quartet.quartet_train_step` (`quartet.py:205`) | Backward, per-module clipping, optimizer step and EMA. Generator states are restored on a non-finite update. |

## 4. Saved evidence confirmed against the prompt

| Claim | Saved value |
| --- | --- |
| Poisson-only fresh-probe validation at cycle 1, epoch 5, update 4090 | `$PREV/outputs/runs/moderate-01/candidates.csv`: adapted 0.16981126897, original 0.16978443628 |
| Noise decision | `poisson_noise_decision.json`: choice ρ = 0.95, selection frequency 0.985 over 2,000 resamples, 1,017 checks with 0 failed. `checks.csv` has 1,011 `True` and 6 informational rows with empty `passed`. |
| Archive sampler | `rng.sampler_version = partial-thermal-sampler-v1`, `master_seed = 20261129`, `settings.simulation.sigma_A = 0.078` |
| Archive device | `NVIDIA A100-PCIE-40GB` on `login14`, abTEM 1.0.10, CuPy-cuda13x 14.2.0, NumPy 2.5.3, pandas 3.0.6 |

`5_poisson_noise.ipynb` has 33 cells; sections 0, 3, 6, 7 and 10 exist. Section 3 ran `scripts/robustness_noise.py` under the **DINOexplora** interpreter, while simulation ran under **4DMAKE-abTEM**. This project uses one interpreter for both.

## 5. Environment reconciliation

The direct requirements in `pyproject.toml` are the union of the two reference projects' pins, plus `jupyter-client` (required by the prompt). The lock was resolved jointly with uv 0.9.27 for CPython 3.12.12 (156 packages).

| Package | Simulator lock | DINOexplora lock | This project | Reason |
| --- | --- | --- | --- | --- |
| numpy | 2.5.3 | 2.5.4 | **2.5.4** | Newer patch; CuPy and numba both need < 2.6 |
| pandas | 3.0.6 | 3.1.1 | **3.1.1** | Newer patch; used for catalog rows only |
| cuda-toolkit | 13.5.0 | 13.0.3.0 | **13.0.3.0** | `torch 2.14.1+cu130` requires `cuda-toolkit[…]==13.0.3`. `cupy-cuda13x[ctk]` accepts `==13.*`. |
| nvidia-cufft | 12.5.0.14 | 12.0.0.61 | **12.0.0.61** | Follows cuda-toolkit 13.0.3 |
| nvidia-cuda-runtime / nvrtc / cublas | 13.5.37 / 13.5.37 / 13.10.0.20 | 13.0.96 / 13.0.88 / 13.1.1.3 | **13.0.96 / 13.0.88 / 13.1.1.3** | Follows cuda-toolkit 13.0.3 |
| torch / torchvision | – | 2.14.1+cu130 / 0.29.1+cu130 | same | Official cu130 index |
| cupy-cuda13x, abtem, ase, numba, zarr | 14.2.0, 1.0.10, 3.29.0, 0.68.0, 3.4.0 | – | same | |
| py4DSTEM, scikit-learn, pyarrow | – | 0.14.16, 1.4.2, 26.0.1 | same | py4DSTEM requires scikit-learn < 1.5 |

Five utility packages resolved one patch newer than either reference: filelock 4.3.2, msgspec 0.23.0, narwhals 2.30.0, platformdirs 4.14.9 and soupsieve 4.1.4. None is in a numerical path.

## 6. Departures and consequences for later stages

1. **CUDA wheel set.** abTEM in this environment uses cuFFT 12.0.0.61 (CUDA 13.0), whereas the archive was simulated with cuFFT 12.5.0.14 (CUDA 13.5). Stage 2's parity test (S2-02) must measure clean `dataMeas` and `dataPots` differences on a rebuilt archive field against the archive's own repeatability controls. Its recorded static-vs-seeded parity was `dataPots` max-abs 3.2e-9 and log-image L2 3.5e-6.
2. **Slurm account.** All project jobs use `m5483_g` (Iman, 2026-12-01). The simulator launcher used the same account; `$PREV/run_moderate_gpu.sh` used `m5241_g`.
3. **Previous code to adapt** (Stages 4–6): the unbounded `FrameCache`, fixed slot→field indices in `quartet_rows`, and single-environment execution of the counting code.
4. **CUDA runtime in one process.** The Stage 0 GPU run showed that CuPy links its CUDA runtime statically (`runtimeGetVersion() = 13020`, built with CUDA 13.2; `cupy_backends/cuda/api/runtime*.so` has no `libcudart` dependency). PyTorch uses the environment's `libcudart.so.13` (13.0.96). Both use the environment's single `libcufft.so.12` (cuFFT 12.0.0.61, `cufft.getVersion() = 12000`). Every CUDA runtime library mapped into the kernel came from `site-packages/nvidia/cu13/lib`.
