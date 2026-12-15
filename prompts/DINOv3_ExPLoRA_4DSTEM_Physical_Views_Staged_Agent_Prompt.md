# DINOv3 with ExPLoRA for Bragg-center detection in 4D-STEM

## Assignment

Build a small, reproducible experiment in `/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset`. The question is whether teaching DINO to recognize the same specimen across changes in illumination, atomic displacements and electron counts improves the location of Bragg-disk centers on **held-out materials**. Measure the gain over both the original pretrained encoder and an encoder adapted with Poisson noise alone. Give every frozen encoder the same one-layer detector and the same opportunity to fit it.

**In your first session, implement Stage 0 only.** You write the package, configurations, tests, notebook cells and launch commands. Iman starts allocations, submits jobs, executes the tests and scientific code, and saves the results on Perlmutter. This includes smoke simulations, label generation, GPU preflight, training and evaluation. Inspect sources, saved outputs, file metadata and syntax while developing. Provide exact commands or named cells and expected output paths. When Iman returns a run, verify it by reading the saved evidence and recomputing statistics on CPU.

Start a clean implementation in this project. The older projects are read-only references. Reuse a verified algorithm or port a small module with provenance when it helps. Use one environment, **DINOexploraNewDataset**, for simulation, training, notebooks and review. Resolve imports and configs from this project and its environment. Preserve the existing `prompts/` and `bikhod/`. Put newly generated **dataset content** under `/pscratch/sd/i/iman/1_datasets/simulated_Bragg/dinov3_explora_physical_views_pilot_v1`, including scientific manifests, clean simulations and label caches. Store code, notebooks, stage reports and model runs in the project. Give an incompatible dataset recipe a new version.

### Glossary

| Term | Meaning in this experiment |
| --- | --- |
| Logical exposure key | One equilibrium specimen, orientation, probe position, energy, nominal semiangle and physical depth. It is visited once per SSL epoch. |
| Field | One frozen realization of atomic displacements applied to the equilibrium structure. |
| Pool | Candidate fields for one specimen and draw, built with the same shared thermal random stream, σ model and ρ. |
| Candidate / view | A candidate is a cached clean field/optics case. A realized SSL view is its selected depth plane after one dose draw, count realization and preprocessing. |
| Role / slot / quartet | A role specifies the optics. A slot is its tensor position and consumer. A quartet is the four compatible slots for one logical example. |
| Arm | One encoder condition in the matched comparison, such as `pretrained` or `physical_fixed`. |
| Milestone / snapshot | A milestone is the end of an SSL cycle. Its snapshot is the frozen exponential-moving-average (EMA) teacher backbone used for one fresh probe fit and validation score. The pretrained encoder supplies the SSL step-0 reference. |
| `dataMeas` / `dataProbe` | Calibrated linear diffraction intensity at each exit depth / matching vacuum probe used to convert incident dose to a count scale. |
| `dataPots` / `dataQz` | Field- and depth-specific reciprocal-space ground-truth map / mean $q_z$ weighted by the same Fourier-magnitude contributions at each detector pixel with nonzero total weight. |
| A7 | The previous project's name for its Bragg-center label rule on `dataPots`. It accepts refined local maxima with annular significance $z\ge7$ and the stated beam and edge cuts (Stage 3). |

### Work across short sessions

Use one numbered stage per session. On resuming, read `STAGE_STATUS.md`, the named stage, its prerequisite report and the relevant scientific subsection. From the project root, `grep -n '^## Stage [0-8]' prompts/DINOv3_ExPLoRA_4DSTEM_Physical_Views_Staged_Agent_Prompt.md` locates its stage boundaries. Open specific notebook cells and saved tables by name. The 58 MB noise notebook embeds figures, so extract cell source and text outputs programmatically and skip image payloads. If work approaches the context limit, finish a small unit, record its evidence and leave the next file, symbol and command in the status file.

| Stage | Deliverable | User-run entry point (notebooks live in `notebooks/`) |
| --- | --- | --- |
| 0 | Source audit, single environment and checkpoint | `stage00_environment_check.ipynb` · CPU imports, GPU verification |
| 1 | Frozen material groups, eligible views and budget | Package CLI `plan` with printed and saved tables · CPU |
| 2 | Generator, manifest and archive parity | `stage02_smoke_generation_check.ipynb` · CPU review of smoke job |
| 3 | `dataPots` and A7 controls | `stage03_label_audit_check.ipynb` · CPU |
| 4 | Four realized inputs at the trainer boundary | `stage04_view_sampler_check.ipynb` · CPU or GPU |
| 5 | Trainable parameters, SSL loss and EMA | `stage05_explora_model_check.ipynb` · GPU |
| 6 | One-layer detector, scoring and baseline | `stage06_detector_scoring_check.ipynb` · GPU |
| 7 | Matched pilot, selection and locked evaluation | `DINOv3_ExPLoRA_Physical_Views.ipynb` · operator notebook and batch jobs |
| 8 | Paired scores, visual comparisons and interpretation | `stage08_results_review.ipynb` · CPU, saved artifacts only |

Keep one row per stage in `STAGE_STATUS.md` with state, evidence path and next action. Use exactly `not started`, `in progress`, `ready for Iman / verification pending`, `verified` or `failed – blocked`. Use the stage's **Done when** IDs in both `reports/stage_NN/checks.csv` and `reports/stage_NN.json`. For each ID record `PASS`, `FAIL` or `PENDING`, its expected and observed values, input/config identities and evidence paths. Record any departure from the plan. Mark a stage `verified` after reviewing Iman's saved evidence for every required ID. A missing allocation or unexecuted check is `PENDING`. A failed required check blocks work that relies on it. End each session with changed files, the exact command or cell for Iman, expected outputs and the next ready stage.

### Stage-check notebooks

Implement each named notebook as a thin caller of the same tested package functions used in the jobs. Its first Markdown cell gives the purpose, kernel `DINOexploraNewDataset`, node type, expected runtime (label initial estimates), output paths and an exact `salloc` command for any GPU cells. Derive the allocation flags from the applicable project batch script and account. Put parameters in the first code cell. Also provide a GPU batch option using `jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.kernel_name=dinoexplora-newdataset` with the concrete notebook path. Full data generation and SSL training run as batch jobs submitted by Iman. Check notebooks inspect those job outputs and run bounded fixtures. [NERSC interactive jobs](https://docs.nersc.gov/jobs/interactive/)

Keep inline outputs small. Save figures under `reports/stage_NN/figures/` as PNGs with compact plotting CSVs. For an image panel, record frame/array identity, display limits and the centers, scores and matches shown. For a dense curve, link its full Parquet source and put only a compact set of display points in CSV. Preserve run/seed/milestone identities across repeated exports. The last cell prints the check table and writes `reports/stage_NN/checks.csv`. The Stage 1 plan and Stage 7 operator also emit this table. Iman saves the executed notebook in place and returns its path. Read the text, tables and PNGs, record the verdict and next action, and preserve the verified notebook and evidence as an immutable version. Iman decides when to archive it. All stage-check notebooks exclude raw locked-test frames. Stage 8 can display panels and recompute statistics from artifacts exported by `locked_test` after selection.

### Code conventions

Type-annotate all project-authored function and method signatures. Use NumPy-style docstrings with short reStructuredText usage examples. Put intent comments above nontrivial logic and set the project `pyproject.toml` line length to 120.

## Scientific basis and working settings

### What a positive pair means

A 4D-STEM measurement records a two-dimensional diffraction pattern at each probe position. This simulation archive contains one probe position and a stack of exit depths. Its third array index selects **physical thickness**. Treat each `dataMeas[:, :, t]` as one full reciprocal-space detector frame. A periodic lattice produces Bragg reflections, with a convergent probe spreading each reflection over a disk. Dynamical scattering, depth, probe aberrations and thermal displacements affect the measured intensity. A bright pixel in a disk can be displaced from its crystallographic center.

Defocus and astigmatism change the phase of the illuminating wave, while convergence semiangle controls the aperture and hence disk size. Displacing atoms changes the scattering potential itself. Electron counting then samples the resulting expected detector intensity with a shot-noise level set by dose. These three mechanisms act at different points in the forward model. This ordering determines how to pair each measurement with its target.

In the simulator, multislice propagation through a particular atomic potential produces `dataMeas`. The vacuum probe `dataProbe` calibrates incident counts. The simulator separately constructs `dataPots` from the **same potential** through that exit depth, taking the magnitude of a windowed 3D Fourier transform, weighting along $q_z$, cropping and summing onto the calibrated detector grid. This reciprocal-space map is the ground truth for this experiment. The A7 rule below turns it into reproducible subpixel center labels. SSL sees only diffraction inputs. The detector is trained and scored against the centers extracted from the matching map.

A positive pair has the same equilibrium structure, orientation, probe position, energy, nominal acquisition geometry and physical depth. Share the specimen identity while changing a controlled optical setting, a correlated atomic snapshot and the detector counts. DINO uses two teacher views to supervise the student's view representations. ExPLoRA makes this adaptation economical by training a full transformer block together with low-rank attention updates elsewhere. Whether this improves **spatial patch features** for localization is the experiment's outcome. The paper establishes the transfer method, and the local ViT-S/16 recipe below defines this application. [ExPLoRA paper](https://arxiv.org/abs/2406.10973) · [Official DINOv3 implementation](https://github.com/facebookresearch/dinov3/tree/6876159a11b4df116f30f667f8c9888617df0751)

### What the saved experiments establish

The earlier Poisson-only run provides motivation. Its saved `$PREV/outputs/runs/moderate-01/candidates.csv` records a fresh-probe clean validation comparison at cycle 1, epoch 5, update 4090. The original scored **0.169784** micro-F1 and the adapted encoder **0.169811**. That comparison belongs to a different cohort and training budget. Fit both controls again on this pilot.

The executed `5_poisson_noise.ipynb` studied 21 specimens at thermal draw 0, nominal semiangles 1, 2 and 4 mrad, and 25 depths from 20 to 500 Å. It tested $\rho=0.90,0.95$ with controls 0 and 1. It evaluated both defocus signs, three representative same-dose schedules (p10, p50, p90), a mixed per-slot schedule and three count replicas. The decision pooled the noisy schedules and also required the clean result to pass. These are input-space measurements of structured view differences and same-specimen retrieval. The A7 audit and the downstream SSL comparison are separate measurements.

| Per-axis displacement σ in the study (Å) | Balanced strata at ρ = 0.95 under pooled noise, out of 108 | Weakest directed pair, out of 18 | Worst same-specimen retrieval margin, 10th percentile |
| --- | --- | --- | --- |
| 0.055 | 94 | 12 | 1.66 |
| 0.078 | 106 | 16 | 1.60 |
| 0.100 | 104 | 14 | 1.54 |

Balance tested whether both thermal and optical differences survived counting noise. The study required a noise-aware thermal share of 0.20–0.80 in at least 81/108 strata and 9/18 per directed pair, with both surviving amplitudes above 10 times the numerical repeatability floor. It also required own-specimen retrieval of at least 95% and a 10th-percentile rival/own distance ratio of at least 1.05 in each condition/angle cell. At $\rho=0.95$ the worst pooled hit rate was 1.000, and noise accounted for 0.16–0.28 of the summed isolated thermal, optical and noise energies across σ cases. At $\rho=0.90,\ \sigma=0.100$ Å the baseline-to-angle pair had only 6/18 balanced strata. The saved decision selected **0.95 in 98.5% of 2,000 paired specimen bootstrap resamples** with 1,017 checks and zero failures.

Use **ρ = 0.95** as the smallest qualifying tested value. Use the native per-atom σ from the verified structure as the initial physical model. The 21 corrected native XYZs have 0.078 Å on every atom. The two other σ values are sensitivity cases. Carry forward the moderate dose and tested optics. Performance on new materials, draws and learned embeddings still needs measurement.

### Four physical views for one exposure quartet

For each compatible pool, draw one independent standard-normal $Z_{\mathrm{shared},a}$ vector per atom and an independent $Z_{i,a}$ per candidate field $i$, each with three Cartesian components. From the same equilibrium coordinates form

$$
u_{i,a}=\sigma_a\left(\sqrt{\rho}\,Z_{\mathrm{shared},a}+\sqrt{1-\rho}\,Z_{i,a}\right).
$$

Each component has variance $\sigma_a^2$ and two different fields have component covariance $\rho\sigma_a^2$. Here ρ controls the relationship between augmented views. σ is a displacement standard deviation in Å per axis. Preserve atom order, occupancy, cell, axes and σ provenance. Apply one displacement to the equilibrium beam-frame structure, then use the static-potential route. A second frozen-phonon draw on an already displaced structure would change the prescribed distribution. Use one frozen snapshot per physical view. [abTEM frozen-phonon model](https://abtem.github.io/doc/user_guide/walkthrough/frozen_phonons.html)

The table specifies the optical conditions actually used in the saved decision. Values in triples correspond to nominal $\alpha=(1,2,4)$ mrad, in that order. The qualified source cohort uses nominal zero aberrations. Preserve the simulator's `C10` sign convention.

| Slot and consumer | Optical role | Setting on the verified pilot geometry |
| --- | --- | --- |
| 0, teacher and student | Nominal, `baseline` | Nominal α and aberrations |
| 1, teacher and student | One of two defocus assignments | `defocus_p_B` uses `C10` = (−8000, −2000, −500) Å. `defocus_m_C` uses (+8000, +2000, +500) Å |
| 2, student | Twofold astigmatism, `astig_D` | `C12` = (6000, 1500, 400) Å. Use the existing deterministic specimen azimuth `phi12` in [0, π) radians with salt D |
| 3, student | Larger convergence semiangle, `alpha105_E` | Effective α = 1.05 × nominal α, giving (1.05, 2.10, 4.20) mrad |

Use one distinct thermal field per slot from the **same** correlated pool. Select one sign for slot 1 per visit with a reproducible, balanced assignment schedule. The two signs occupy the same role. The letters in condition names are historical identifiers. Use the shared/private sampler for thermal fields. Read the actual catalog and condition metadata. Preserve nominal and effective values separately, including azimuth and units. Initially include only supported geometries. Record any incompatible geometry and what additional calibration it would need.

### Counting model and input transform

Cache calibrated **linear** `dataMeas` and the matching clean probe offline. Online, independently draw a dose $D$ log-uniformly from **$3\times10^6$ to $3\times10^7$ incident electrons per complete diffraction frame** for every slot. With raw $I=\mathrm{dataMeas}[:,:,t]$ and $P=\mathrm{dataProbe}$ belonging to that specific optical view, use

$$
s=D/\sum P,\qquad C_{rc}\sim\operatorname{Poisson}(sI_{rc}),\qquad I'_{rc}=C_{rc}/s.
$$

Thus $E[I'|I,D]=I$, $\mathrm{Var}(I'|I,D)=I/s$, and the expected detected total is $D\sum I/\sum P$. The vacuum-probe sum supplies the incident calibration, including in slot 3. Use float64 for sums, rates and rescaling, then finite nonnegative float32 intensities. Use an exact Poisson sampler. The study's fixed doses of about 3.78, 9.49 and 23.8 million e⁻/frame are useful reproducibility checks. Training draws continuously across the interval.

Apply the previous project's preprocessing **once**, after sampling. With offset $o=7.55\times10^{-5}$ and ceiling $L=2.02$, compute $w=\mathrm{clip}(\log(1+I'/o)/\log(1+L/o),0,1)$, repeat to three channels, then apply ImageNet mean (0.485, 0.456, 0.406) and standard deviation (0.229, 0.224, 0.225). For clean evaluation feed the linear $I$ through the same transform. Report saturation and zeros by angle and depth. Preserve full-frame detector coordinates. Omit natural-image crops, flips, rotations, resize, intensity jitter, histogram stretching, per-frame max normalization and geometric model-side jitter.

### Which variations require new labels

| Operation | Pairing rule for `dataPots` and A7 |
| --- | --- |
| Defocus or astigmatism on the same field | Propagate the changed probe through the same potential. At identical depth and grid the raw target map is reusable. A7 centers agree when the eligibility geometry also agrees. |
| Effective α changes on the same field | The potential map is reusable on the same reciprocal grid. Use the new view's probe sum and recompute the direct-beam exclusion and A7 eligibility with **effective** α. Peaks near the beam can enter or leave the accepted list. |
| Thermal field changes | Build or retrieve the potential and `dataPots` for that particular realization and depth. Changes in strengths, diffuse scattering and near-threshold or refined peaks are possible even with the same parent lattice. Derive the view's centers from its own map. |
| Detector Poisson draw | Sample `dataMeas` only. Carry the exact clean target, A7 list and geometry of this physical view through all doses and count draws. |

A real regression case is ThB6, UUID `f248f1b7-8c86-494a-95d6-7f4b0379156a`, draw 0, ρ = 0.95, nominal 2 mrad. In the native archive, field 0 baseline and field 0 `alpha105_E` have identical `dataPots` stack SHA-256 prefix `84525cea81cbd8c2`. Their probe sums are **75.175575** and **83.378609**. Field 1 baseline and field 1 `defocus_p_B` share target prefix `29db4c000a3f3047`. At 260 Å the relative L2 difference between the two **baseline** target planes from fields 0 and 1 is **0.025650**, with field 0 as denominator. Use the same-field auxiliary conditions in the archive to isolate optics. In a training quartet, both optics and field usually change together.

## Stage 0 — Audit the inputs and establish the project

Use these path aliases throughout the audit.

~~~bash
STEM=/pscratch/sd/i/iman/5_4DSTEM
PROJECT=$STEM/19_DINOexploraNewDataset
PREV=$STEM/17_DINOexplora
SIM=$STEM/18_GenerateData/4D-MAKE-abTEM
DATA=/pscratch/sd/i/iman/1_datasets/simulated_Bragg
SOURCE=$DATA/unrotated_data/ml-ai-4dstem-main-unrotated
XYZ=$DATA/structures_corrected_v1
ARCHIVE=$DATA/abtem_corrected_v1/partial_thermal/rho_grid_v1
EVIDENCE=$DATA/abtem_corrected_v1/partial_thermal_robustness/robustness_v1/poisson_noise/analysis
PILOT=$DATA/dinov3_explora_physical_views_pilot_v1
WEIGHTS=$STEM/12_DINO/weights/dinov3_vits16_pretrain_lvd1689m-08c60483.pth
~~~

| Read-only source | What to recover |
| --- | --- |
| `$PREV/DINOv3_ExPLoRA_4DSTEM_Staged_Agent_Prompt.md` and `$PREV/notebooks/DINOv3_ExPLoRA_4DSTEM.ipynb` | A7, one-layer probe, matched fresh fits, selection and restart. The notebook is a front end. Trace the functions it calls. |
| `$PREV/src/explora4d/`, `$PREV/configs/explora_vits16_poisson.yaml` and `$PREV/tests/` | Follow `backbone`, `lora`, `ssl`, `poisson`, `quartet`, `a7`, `probe`, `probe_targets`, `detection`, `cycles` and `saved_run`. `quartet.py` already routes four physical inputs. Adapt its fixed field indices and unbounded cache to this pilot. Stage 7 defines the arms. |
| `$SIM/notebooks/5_poisson_noise.ipynb`, sections 0, 3, 6, 7 and 10, and `$EVIDENCE/{poisson_noise_decision.json,noise_rho_summary.csv,checks.csv}` | Read the executed results and their scope. Follow `$SIM/scripts/{partial_thermal,thermal_robustness,robustness_noise}.py` and `$SIM/conditions/` for the settings and field/slot assignments. |
| `$PROJECT/bikhod/6_hybrid_data_generation_strategy.md` | Use offline physical caching and fresh online counting. A larger role-constrained pool is a costed ablation. Use Stage 2 for the actual design and label ownership. |
| `$SOURCE/master_simulation.pkl`, `$XYZ/manifest.csv`, `$SIM/pilot_uuids.txt` and `$ARCHIVE/run_manifest.json` | Join UUID, material, formula, geometry, corrected equilibrium XYZ and hash, nominal simulation ID, field identities and file paths. Join on keys, then verify actual HDF5 axes and sidecars. |
| `$SIM/abTEM_simulation.py` and `$SIM/training_utils.py` | Trace `read_prismatic_xyz → to_beam_frame`, `make_potential`, `simulate_raw`, `compute_targets` and the calibrated training-file writer. Identify the same potential at the propagation and target call sites. |

Record source revisions or file hashes, the data/label path and the raw-intensity-to-loss path. Vendor the official DINOv3 code at `6876159a11b4df116f30f667f8c9888617df0751` and use the ViT-S/16 weights with SHA-256 `08c60483bc63c04f533611e34bf70b120eedb7240f469bc16e9e20bf344b941d`.

Prepare **one new uv environment** at `/pscratch/sd/i/iman/0_conda/DINOexploraNewDataset`, with one project `pyproject.toml` and `uv.lock`. Start from Python 3.12.12 and reconcile the direct requirements against `$SIM/uv.lock` and `$PREV/uv.lock`. Include `pyarrow` for compressed Parquet and `ipykernel`, `jupyter_client` and `nbconvert` for kernel registration and notebook execution. Check their imports and the availability of PyArrow's Zstandard codec in the environment check. Resolve one compatible NumPy version and CUDA runtime/cuFFT wheel set for CuPy and the cu130 PyTorch/torchvision build. Record the selected versions and any justified changes. The installed `4DMAKE-abTEM` and `DINOexplora` environments are read-only references. All project jobs, subprocesses and notebooks use the new interpreter.

Prepare `setup_DINOexploraNewDataset_env.sh` following `$SIM/setup_4DMAKE_abTEM_env.sh` and `$PREV/setup_DINOexplora_env.sh`. Check the destination and symlink resolution, bind `UV_PROJECT_ENVIRONMENT` to the new path, resolve the lock once, then use `uv sync --locked` and `uv pip check` against that interpreter. Register kernelspec `dinoexplora-newdataset` with display name **DINOexploraNewDataset**. Set `python.defaultInterpreterPath` in workspace `.vscode/settings.json` to `/pscratch/sd/i/iman/0_conda/DINOexploraNewDataset/bin/python`. If joint resolution or same-process GPU operation fails, diagnose it within this environment. If it remains incompatible, report the exact constraints or runtime error, attempted fixes and evidence to Iman, and pause dependent work.

**User-run evidence.** Give Iman the setup command and `notebooks/stage00_environment_check.ipynb`. On CPU, print `sys.executable`, kernelspec interpreter, package versions and module locations for the project, abTEM, ASE, py4DSTEM, PyTorch, CuPy and the vendored DINOv3. Check origins against the new project/environment, the Git pin and weights digest, and strict checkpoint load. On an allocated GPU, use **one kernel process** for a synchronized PyTorch CUDA operation, a CuPy FFT and a tiny abTEM propagation on CuPy-backed arrays. Record device name/capability, device/backend for each operation and finite results. CPU-only execution leaves the GPU row pending. End the first session with the setup and notebook paths, `STAGE_STATUS.md`, `reports/stage_00.json` and the first Stage 1 action.

**Done when**

1. `S0-01` identifies the reference bytes, weights and both data-to-target and input-to-loss paths.
2. `S0-02` verifies the lock, package check, single interpreter/kernel, module origins and strict pretrained load.
3. `S0-03` records all three successful GPU operations in the same process.

## Stage 1 — Freeze the pilot cohort, split and cost

Use the pilot limits below as initial design decisions. The 21 archive specimens have distinct formulas, three per crystal system, and already informed the augmentation choice. Reserve them for training and development. Use metadata alone to select new validation and test groups. Join duplicates across `pretty_formula`, `mat_id`, structure identity, aliases and derived simulations so that an entire related family has one split. Exclude known development/QA specimens and their families from the locked test. With a fixed split seed (default 0), aim for one validation and two test groups per `space_group_system` and report any missing stratum. Freeze selections and frame IDs before fitting or examining scores.

| Split | Initial target | Clean nominal frame count at full depth coverage | Physical cases needed |
| --- | --- | --- | --- |
| Train | Up to 21 archived formula groups, one representative specimen per group | 21 × 3 × 25 = 1,575 | Native σ, draw 0, ρ = 0.95. Index the verified archive quartet for SSL. Use its slot-0 nominal frame and own target for supervised fitting. |
| Validation | 7 further independent formula groups | 525 | One nominal clean field per specimen, all three α and 25 depths |
| Test | 14 further independent formula groups | 1,050 | Same nominal protocol as validation, independently seeded for each specimen |

Use the same corrected abTEM recipe, σ provenance and intensity scale across splits. Reuse a verified existing nominal stack if its provenance matches the recipe. Otherwise plan a single native thermal realization per held-out specimen, reused across the three nominal angles. This gives a worst case of **21 new held-out potentials and 63 nominal propagation stacks** at the proposed split sizes. Keep the clean legacy files available for parity fixtures. Each engine's measured frames and targets must come from its own simulation. Hash manifests and list actual counts after coverage checks. Keep every thickness, optical sign, repeat and field of one specimen together.

Provide a dry-run plan that counts logical identities, unique fields, optical propagations, exit depths, referenced files, new bytes, peak storage and estimated GPU-hours. Use the archive's timing data or Iman's smoke timings, with assumptions shown. A full training HDF5 in the archive is about 19.9 MB for 25 depths. At that layout, 63 new stacks cost about 1.26 GB before overhead. Split and manifest entries are cheap. Prefer references with verified checksums to copying the archive. Use a two-specimen training-only smoke case first. Plan any larger-pool branch separately. Return the split, eligible/missing conditions, group counts and cost table. A smaller complete matched cohort is acceptable if the audit finds gaps.

Budget SSL, fresh head fitting and validation scoring separately. The two default adapted arms × two SSL seeds × two cycle-end milestones require **eight adapted fits**, plus **one pretrained fit** when its probe protocol is shared. Each fit uses effective batch 64 and costs 125 head updates at the proposed cohort size, or 1,125 head updates in total. Count one clean validation pass per fit and reuse the Stage 6 baseline. Recompute costs when the declared arms, seeds, cycles or cohort change.

Estimate the complete detector export as frame evaluations × expected post-NMS candidates per frame. With shared baseline results, the default milestone validation and clean test alone yield $9\times525+5\times1{,}050=9{,}975$ frame evaluations. An illustrative 1,000 candidates/frame gives about 10 million candidate rows. Estimate compressed sizes separately for candidate, reference, primary match and ranked-AP event tables using expected rows and bytes per row. Include the curves, additional saved evaluations and any stress regime in peak storage. Label assumptions and update them using the Stage 6 training-frame export before the SSL jobs.

**User-run evidence.** Deliver `python -m dinoexplora_pilot plan --config configs/pilot.yaml` from the project root in the Stage 0 environment. It reads source metadata and prints and saves the split and cost tables under `reports/stage_01/` before the pilot dataset or operator notebook exists. Expose each later action through the same package CLI in the first stage that uses it. Preselect display frame IDs by metadata and a fixed seed, separately per split, stratified by nominal α and depth bands 20–80, 100–300 and 320–500 Å. Record one frame per populated stratum and any empty strata. Keep the test panel IDs sealed until `locked_test`. Stage 2 publishes the dataset manifest under `$PILOT`.

**Done when**

1. `S1-01` shows zero intersecting leakage groups, actual group/frame counts and the frozen split and panel-selection identities.
2. `S1-02` verifies the standalone plan CLI and reconciles file counts, generation costs, milestone fit/scoring budgets and estimated compressed export sizes for the declared arms.

## Stage 2 — Generate clean physical cases and pair their targets

Prepare a resumable generator and indexer for Iman to run. One logical exposure key contains specimen/structure, orientation and probe position, energy, nominal α and physical depth. A pool adds the equilibrium XYZ and σ identities, sampler/version, master seed, draw ID and ρ. A candidate adds a field digest and effective optics. Read legacy nominal metadata for the selected specimen (e.g. `uvw`, rotation, `E0`, `probeSemiangle` and `probeDefocus`) and validate the corrected structure hash. Record the source of each nominal condition and σ. Flag missing physical inputs explicitly. The audited geometry uses 300 keV, a 50 × 50 × 500 Å specimen cell, a 512 × 512 propagation grid, 2 Å slices, 20 Å exit steps, one centered probe, and a calibrated 256 × 256 detector with $q=0$ at (128,128) and step 0.02 Å⁻¹/pixel. Check the actual `qx`, `qy`, `thicknesses` and anti-alias crop. Use the reference finite-slab Kirkland recipe, including the `z → c − z` beam frame, 20 Å exit vacuum, lateral periodicity and common vacuum-probe scaling for `dataMeas` and `dataProbe`.

For a new field, start from equilibrium, generate its displacement once, build the potential once, compute the complete `dataPots` stack from it and reuse that potential across compatible optics and exit depths. Save the raw calibrated `dataMeas`, `dataProbe` or its exact reconstructible calibration, axes and clean `dataPots` (or a verified pointer to that exact array). Preserve `dataQz` when the reference writer emits it. Store detector counts and log-windowed arrays only as small QA examples. An array referenced by several views needs a durable resolved location, checksum and validated geometry. Deduplicate raw targets by proven potential/grid/depth/recipe identity. A7 caches also need effective geometry.

Publish a manifest by specimen with stable logical, pool, field, view and target IDs. Include `sim_id`, split and formula group, source and target paths/dataset keys, thickness and index, XYZ/σ/field/target/file hashes, nominal and effective α, all aberrations, energy, calibration, probe sum, seeds, generator version and backend. Record missing or ambiguous pairings. Write to temporary files, validate, then publish atomically. On restart, reuse only complete, identity-matching files. A worker owns its shard. Keep old archives read-only and keep every newly written dataset shard and label cache under `$PILOT`. Bound open HDF5 handles and memory per worker.

**Default pool.** Use four fields, one for each slot, with both defocus signs available on field 1. This means five role/optics stacks per nominal α and one eligible quartet per sign. The archived auxiliary same-field controls support the label/physics audit. They need no regeneration in production. Use `partial-thermal-sampler-v1` and master seed `20261129` to match archive draw 0. Generate only what is missing for the chosen arms.

**Optional pool-size comparison.** Support two distinct fields per role in one shared pool (eight fields). Keep the original four as the fixed subset. Both defocus candidates must support both signs to keep the sign schedule matched. This layout has ten role/optics stacks per nominal α and $2^4=16$ eligible physical quartets **conditional on the sign**. At full train coverage the extension adds 84 potentials and 315 propagation stacks if all four original fields and signs are reusable. Report the measured incremental cost. To extend an archive pool, reconstruct its exact shared normal stream and original private streams, reproduce the original field digests, then add new private streams. If that parity fails, a newly seeded pool must contain its own complete fixed subset and pooled comparison. Sampling across unrelated draws would lose the specified correlation. Select one pool first, then one eligible distinct field per role. Count actual combinations after missing views, field aliases and sign constraints. Cache each candidate once.

**User-run evidence.** Iman's smoke batch job checks marginal per-axis variance after dividing by positive σ, cross-field correlations and pairwise difference RMS against $\sqrt{2(1-\rho)}\,\mathrm{RMS}(\sigma_a)$. Use finite-sample tolerances and toy $\rho=0,1$ controls. Rebuild one archived training field into the pilot smoke directory. Its field digest, clean measurement and `dataPots` at matched optics and depth provide the **numerical parity test for the new environment**. Record observed errors and tolerances using the archive's repeatability controls. Verify rerun recovery. In `notebooks/stage02_smoke_generation_check.ipynb` inspect the saved job outputs on CPU, including the smoke manifest, timing/storage and a four-role contact sheet. Start full pilot generation only after the Stage 3 smoke label controls pass.

**Done when**

1. `S2-01` verifies field variance, correlation and pairwise RMS with the declared controls.
2. `S2-02` reproduces the archive field digest and passes clean measurement and target parity on that field.
3. `S2-03` resolves all four smoke slots to their own intensity, probe and target, and confirms restart reuses complete files.

## Stage 3 — Validate `dataPots` fidelity and derive A7 centers

Port `explora4d.a7.detect_a7` and its reference fixtures. Feed it a finite, nonnegative native float32 `dataPots[:, :, t]` plane. Preserve its reciprocal-space representation. Run `py4DSTEM.preprocess.utils.get_maxima_2D` on that plane with `sigma=0.5`, `minSpacing=3`, `subpixel="poly"`, `minAbsoluteIntensity=0`, `minRelativeIntensity=0`, `relativeToPeak=0`, `edgeBoundary=2` and `maxNumPeaks=100000`. Treat `x` as row, `y` as column. Preserve detector order and subpixel coordinates.

For the A7 significance statistic use a separate `scipy.ndimage.gaussian_filter` copy with σ = 0.5 px. At the nearest `np.rint` pixel, take the median $m$ and scaled MAD $n=1.4826\,\mathrm{MAD}$ of the 124 ring offsets with $9\le dr^2+dc^2\le49$, clamping indices at borders. Compute $h=B[r_i,c_i]-m,\ z=h/n$. For zero $n$ use $+\infty$ for positive $h$ and zero otherwise. Set $I_G=\max(0,\mathrm{bilinear}(B,r,c)-m)$. Accept $z\ge7$, refined edge distance ≥2 px, and radius strictly greater than $r_{\rm DB}=1+\alpha_{\rm eff}10^{-3}/(\lambda\,\Delta q)$, with α in mrad, $\lambda\simeq0.01968749$ Å at 300 keV and $\Delta q=0.02$ Å⁻¹/pixel. At 2.00 and 2.10 mrad the beam radii are about 6.079 and 6.333 px respectively. Validate calibration before using this rule. Save accepted (row, col, $z,I_G$) and defined empty lists, plus the separate rejected-site ignore mask for dense supervision. Cache by source target digest, depth, effective α, grid/energy, and A7 code/config version.

Prepare a **training-only** audit with three controlled comparisons at representative thin, middle and thick depths and angles. For every comparison identify both intensity, probe and target sources. Plot registered clean/noisy measurements, target maps and A7 overlays. Plot `x=col` and `y=row`.

1. **Optics only.** On a fixed field compare nominal, defocus, astigmatism and altered α. Verify target digest equality for a shared map. For a genuine recomputation on another backend report a measured numerical tolerance and peak parity. At fixed effective geometry require identical accepted labels for an identical target. At changed α account for every gain/loss from the changed beam mask. Test a synthetic refined center between the two beam radii.
2. **Thermal only.** At fixed optics compare different fields in the same pool. Verify field and target provenance, measure relative map L2 differences, and match A7 centers one-to-one within 2 px. Report counts gained/lost, precision/recall, matched displacement and weak versus strong peaks. Then show the same summaries for the actual physical quartets, using common eligible geometry to isolate intrinsic changes and each view's own geometry for its actual labels. A shared nominal lattice is sufficient for an SSL specimen identity. Large changes in accepted centers are evidence to review before training.
3. **Noise only.** Count the same linear frame repeatedly at different doses. Verify byte-identical raw target, ordered centers and mask for every realization. Exercise the ThB6 regression case and check that deliberately swapping a field, target pointer, depth or nominal/effective α is caught. Use historical legacy frames `P46204` (278 accepted) and `P37236` (579) to check reference A7 coordinate/order parity within export precision.

**User-run evidence.** Use `notebooks/stage03_label_audit_check.ipynb` on CPU to export the three controls, overlays and tables under `reports/stage_03/`. Review distributional thermal differences separately from the exact identity checks. Use discrepancies to diagnose joins, axes, masks or the physical policy. Keep labels, peak counts and label-driven sample selection out of the SSL training path. Once the smoke audit passes, give Iman the `generate_pilot` and `prepare_probes` commands so clean train/validation labels are ready for the Stage 6 baseline.

**Done when**

1. `S3-01` reproduces both legacy A7 fixtures and accounts for same-field optical label differences using the effective beam mask.
2. `S3-02` verifies each thermal field's target provenance and reports map and matched-center drift by angle and depth.
3. `S3-03` confirms identical target, ordered centers and mask across three doses and detects the deliberately mispaired inputs.

## Stage 4 — Build the online sampler and verify the views

Index compatible clean cases lazily. The dataset returns four distinct assigned field/optics inputs for a physical quartet, or four reads of the **same canonical nominal frame** for the Poisson-only arm. Sample from the same logical example stream and sign schedule. Draw independent continuous doses and Poisson counts per slot, then apply the fixed preprocessing. For the larger-pool arm, resample role-compatible fields on repeat visits. Reuse previously computed clean cases through a size-limited cache. Offline abTEM generation owns all optical and thermal changes.

Use distinct reproducible RNG streams for logical order, sign, candidate choice, dose, counts, head initialization and evaluation. Match slot doses and logical order between arms. Realized counts depend on the intensity of each physical view at its matched dose. For keyed draws include epoch, visit/occurrence, logical ID, slot and rank as appropriate. Preserve advancing visits and same-backend replay with the chosen workers. Validate unique role/field membership, probe provenance, finite nonnegative raw arrays, positive dose and probe sum, shapes and physical depth. Reject the specific invalid ID with a useful error.

At the trainer boundary assert shape `(4, B, 3, 256, 256)`. Teacher sees slots 0–1, student sees 0–3. The global tensors sent to both encoders must be the **same realized tensors**. Instrument that boundary to catch a second noise draw, a second log transform or four transformed copies of the same frame in the physical arm.

**User-run evidence.** In `notebooks/stage04_view_sampler_check.ipynb` use four distinguishable toy frames and one real training quartet. Check replay, fresh draws on repeated visits, role counts, same global hashes and distinct physical view IDs. Check the log-dose quantiles, per-view probe sums, and sample means/variances of counts against their analytic values with sampling uncertainty. Save a four-slot contact sheet and a table of candidate IDs, depths, optics, doses, expected/actual total counts and tensor hashes. On a small training subset compare fixed-window cross-view distances for noise-only and full-physics inputs and own-specimen versus other-specimen retrieval at matched α/depth.

**Done when**

1. `S4-01` shows correct slot/field routing, identical teacher/student globals, deterministic replay and fresh repeat visits.
2. `S4-02` verifies dose and count statistics within sampling uncertainty and records the input-space comparison on real training views.

## Stage 5 — Implement the ExPLoRA student and EMA teacher

Build the pinned 12-block, 384-channel `dinov3_vits16` locally. Strict-load the verified checkpoint. Keep an immutable original backbone. On every construction and reload set `rope_embed.rescale_coords`, `shift_coords` and `jitter_coords` on the RoPE module to `None`. Assert zero dropout/drop-path and stable positional coordinates on fixed input. The original, initial student and initial teacher must agree on patch features.

| Component | Update rule |
| --- | --- |
| Student blocks 0–10 | Freeze base weights except LayerNorms. Add rank-32 LoRA only to the Q and V rows of fused QKV. Use `lora_alpha=1`, scale 1/32, Kaiming A and zero B. Preserve the K slice and the original bias mask. |
| Student block 11 and tokens | Fully train the last transformer block, all LayerNorms including the final norm, CLS and storage tokens. Keep the patch embedding frozen. Verify the complete named trainable set. |
| SSL projection head | Train the reference DINO CLS head, 384 → 2048 → 2048 → 256, L2-normalized bottleneck, weight-normalized output with 65,536 prototypes. This head supplies training targets and logits. The downstream Bragg detector is specified separately in Stage 6. |
| Teacher | Deep-copy student backbone and head at initialization. Use eval mode, detached outputs and EMA of the post-step student on each successful optimizer update, $T\leftarrow mT+(1-m)S$. Keep the frozen base tensors bit-identical to their initial values. The downstream snapshot is the EMA **backbone**. |

For the two teacher globals use the audited FP32, three-iteration Sinkhorn–Knopp targets jointly over both globals and the batch. Use student temperature 0.1. With (teacher slot, student slot), average cross-entropy equally over **(0,1), (1,0), (0,2), (1,2), (0,3), (1,3)**. Add $0.1(R_0+R_1)$, where each $R$ is KoLeo on the corresponding batch of student global CLS features before the head. Preserve reference neighbor scope and reductions. Use the full-frame, unmasked CLS objective in `ssl.py` with iBOT and Gram losses disabled. Measure any benefit to patch localization through the probe.

Start from reference AdamW (β = 0.9, 0.999, weight decay 0, gradient-norm clipping 3 per module). Use peak LR $10^{-3}\sqrt{B_{\rm effective}/1024}$, 5% linear warm-up then cosine decay to $10^{-6}$, teacher temperature 0.04 → 0.07 over the first 15%, cosine EMA momentum 0.994 → 1, and the initial 1.5% prototype freeze. Use reference step rounding and archive the arrays. Pin actual backend, per-phase precision, microbatch, accumulation and worker counts after Iman's preflight. Use CUDA BF16 autocast only for SSL training, with FP32 master weights, targets and loss. Require at least two distinct logical examples in each KoLeo neighbor pool, including the final batch.

**User-run evidence.** Run `notebooks/stage05_explora_model_check.ipynb` on disposable GPU state at a nonzero-LR step. Verify zero initial LoRA delta, trainable IDs/optimizer membership, six-pair loss against an explicit calculation, both KoLeo terms, teacher stop-gradient and post-step EMA timing. Check a frozen parameter and a K slice for bit equality. Log loss components, gradient norm, teacher entropy/prototype use, CLS feature variance and finite values. Use at least two distinct examples. Label any reduced-head fixture separately from the production configuration.

**Done when**

1. `S5-01` verifies step-zero feature equality, the named trainable set, frozen tensors and deterministic positions after reload.
2. `S5-02` reproduces the six cross-entropies and both KoLeo terms on identified inputs.
3. `S5-03` measures a permitted student update, detached teacher targets and post-step EMA, with zero EMA/schedule advancement on a skipped update.

## Stage 6 — Fit one learnable layer and score Bragg centers

For each snapshot freeze the backbone in eval mode, extract normalized final-block patch tokens under `no_grad` and exclude CLS/storage tokens. For a 256 × 256 input the feature map is `[B,384,16,16]`. Implement exactly one affine map from a patch token to its 16 × 16 detector pixels.

~~~python
# The convolution is the detector's only trainable layer.
self.conv = torch.nn.Conv2d(384, 256, kernel_size=1, bias=True)
# In forward(), features are the frozen spatial patch tokens.
heatmap_logits = torch.nn.functional.pixel_shuffle(self.conv(features), 16)
heatmap = heatmap_logits.sigmoid()
~~~

The head has **98,560 trainable parameters**. Pixel shuffle is a fixed rearrangement, and sigmoid converts logits into scores. Return logits and probabilities of shape `[B,1,256,256]`. Check that patch (2,7), channel 59 lands at detector (row 35, col 123). Keep all learning for this phase in that convolution.

**Frozen feature precision.** For head fitting, validation, locked test and feature-based QA, extract features in TF32 on CUDA and FP32 on CPU. Follow `feature_precision: tf32` in `$PREV/configs/explora_vits16_poisson.yaml` and the resolved phases in `$PREV/outputs/runs/moderate-01/run_plan.json`. The earlier A100 audit measured BF16 rounding in blocks 3–4 at 50–70% of the feature change induced by Poisson noise. On CUDA keep encoder weights, inputs and output features in FP32, disable autocast and allow TF32 for matmul and cuDNN convolution inside the encoder. Restore the backend settings on exit. Run the head forward pass, loss, gradients and optimizer in IEEE FP32 with autocast and TF32 disabled. Use the same extraction backend and batch layout for each matched comparison. Include backend, extraction batch size (reference 64), precision, autocast state and both TF32 flags in the probe protocol fingerprint and any feature-cache key. [PyTorch CUDA precision controls](https://docs.pytorch.org/docs/stable/notes/cuda.html#tensorfloat-32-tf32-on-ampere-and-later-devices)

Fit heads on the **same clean nominal training frames and their paired A7 targets** across arms. Form a target as the pixelwise maximum of unit-amplitude Gaussians centered at accepted subpixel locations, σ = 1 detector pixel, support ≤3σ. Apply the geometric beam/edge mask and the separate rejected-site ignore mask in the dense training loss. Use masked `BCEWithLogitsLoss`, one positive weight $\sum M(1-Y)/\sum MY$ fitted from training targets only, and normalize by eligible pixel count. Handle empty lists, all-masked batches and zero total positive mass explicitly. During inference the decoder can use only the heatmap and known acquisition geometry.

For each **fresh** fit, copy one saved canonical head initialization into an independent detector and reset AdamW (LR 0.001, betas 0.9/0.999, weight decay 0). Use **five probe epochs** with the reference head-fit **effective batch 64** on one rank, microbatch 64, accumulation 1, including the final short batch. Each pass over 1,575 frames yields 24 batches of 64 and one of 39, or 25 head updates per epoch and **125 head optimizer updates per fit**. Record the effective batch, microbatch, accumulation, tail rule, epochs, head precision and update budget in the Stage 1 plan and probe protocol fingerprint before the first validation score. If the cohort or batch changes, recompute $E_{\rm probe}\lceil n_{\rm train}/B_{\rm effective}\rceil$ under the same included-tail rule. Verify the realized counts. Match order, seeds, examples, normalization, precision and target weight across all fits. Fit the pretrained reference once per identical protocol. Use fresh fits for comparisons and checkpoint selection. Label any continuing-head curves as progress.

Decode with the same deterministic geometry, inclusive score threshold 0.5, 3 × 3 local maxima, one representative per connected maximum plateau (first row, then column), descending score with row/column tie-breaking, and NMS at Euclidean distance <3 px. Exclude the direct beam and border using the evaluated view's geometry before suppressing candidates. Match predictions to A7 centers at distance **≤2 px**, maximizing one-to-one match cardinality first and minimizing total distance among those matches. Pool TP, FP and FN across frames for micro-precision, recall and $F_1=2TP/(2TP+FP+FN)$. Save median matched localization error, eligible-pixel-weighted heatmap loss and per-frame counts, coordinates, scores and match distances. Count false positives on empty frames and record undefined denominators. Stratify by α, thickness band and weak-peak strength using train-defined $I_G$ bins.

**Secondary ranking metric.** Before the first validation score, fix the following micro-average precision (AP) protocol. Export every eligible local maximum surviving the same NMS, down to the lowest score, together with the frame's A7 references. Within each frame visit predictions in descending score order (ties by row, then col). Match each to the nearest unmatched A7 center within 2 px, breaking equal distances by A7 order. Pool these scored TP/FP events across frames, accumulating equal score levels together. Start recall at zero and compute non-interpolated $\mathrm{AP}=\sum_j(R_j-R_{j-1})P_j$ over descending score levels, using the total number of accepted references as recall denominator. With positive reference count and no predictions, AP is zero. An empty reference denominator is undefined. Save the precision–recall (PR) curve and AP beside the primary maximum-cardinality F1@0.5. Only primary F1 and its declared tie-breakers select checkpoints. [Average precision definition](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html)

**Evaluation exports.** Use PyArrow to write the complete candidate, A7 reference, primary match and ranked-AP event tables as Zstandard-compressed Parquet in bounded row groups. Keep every eligible post-NMS candidate, including scores below 0.5, without a top-k cap or score floor. Preserve scores and subpixel coordinates at their original precision, deterministic tie order and stable frame, prediction and reference IDs. Keep a frame index including empty prediction and reference sets, and link each evaluation to its exact target and geometry. Partition by run, split, arm, seed, milestone and regime as applicable. Use CSV for small checks, checkpoint rankings and plotting tables. Keep a full-resolution PR curve in Parquet when it is large and label any sampled plotting CSV. Recompute both metrics from the complete export and record rows and compressed bytes for the Stage 1 estimate. [PyArrow Parquet writer](https://arrow.apache.org/docs/python/generated/pyarrow.parquet.write_table.html)

### Figures for comparing Bragg centers

Use one package plotting module for notebooks and batch exports. The Stage 6 sanity panel shows the fitted `pretrained` reference. For each Stage 7 validation panel, show `pretrained` at SSL step 0 plus one row per adapted arm at the **same SSL seed and cycle-end milestone**. For `locked_test` and Stage 8, show `pretrained` plus **each arm's own clean-validation winner for that seed**, even when the winning epochs differ. Use the same frame in all rows and four registered columns.

1. The input's fixed log-window intensity $w$, before its three channel-wise affine normalizations.
2. The matching `dataPots` plane with accepted A7 subpixel centers and muted markers for rejected nearest-pixel sites from the ignore mask.
3. The predicted sigmoid heatmap on a 0–1 scale.
4. The input with each matched A7 center joined to its predicted center, distinct markers for false positives and missed references, a 2 px match-radius circle for scale and shaded beam/edge exclusions. Label each row with arm, TP/FP/FN and either `pretrained · SSL step 0` or the actual SSL seed, epoch and completed update.

Use `imshow(origin="upper")`, horizontal `x=col` and vertical `y=row`. Convert py4DSTEM's `x=row, y=col` convention once. Share limits across arms for each displayed quantity. Use a colorblind-safe palette, distinct marker shapes and a legend. Use Stage 1's seeded α-by-depth panel list. Label any additional largest-difference examples as score-selected. Include split, arm (or `paired`), seed where applicable, milestone and filesystem-safe frame ID (or `aggregate`) in plot filenames. Use `selected` for panels combining independently chosen winners. Save the PNG and a compact source CSV with each row's actual milestone, counts or overlay coordinates so the plot can be checked against the full Parquet tables.

| Aggregate figure | What to plot |
| --- | --- |
| Detection across thickness | Micro-precision, recall and F1@0.5 versus physical depth, by α and arm, with paired whole-group bootstrap bands. |
| Weak peaks and localization | Recall in fixed training-defined $I_G$ bins, plus the empirical CDF of matched localization error per arm with matched count. |
| Counts and ranking | Predicted versus A7 count per frame with an equality line, plus full score-ranked PR curves with AP per arm. Mark and label the primary matcher's measured precision and recall at 0.5 separately. |
| Paired effects | Forest plot of the predeclared pooled F1 contrasts and 95% intervals, with one dot per held-out group for its paired difference. |
| Learning and selection | SSL loss components and teacher entropy versus update, fresh validation F1 by milestone, arm and seed, and supervised head-fit curves by epoch. |

**User-run evidence.** In `notebooks/stage06_detector_scoring_check.ipynb` verify head-only updates, pixel placement, masked loss, empty and boundary cases, and both matchers. For refs [(10,10),(10,20)] and preds [(10,11),(11,10),(40,40)], primary matching gives 1 TP, 2 FP, 1 FN and F1 = 0.4. For one reference, a higher-scoring isolated FP and a single matching prediction below 0.5 give AP = 0.5. Fit the `pretrained` head on clean training data and report **train and validation** F1@0.5, PR curves, AP, head-fit curves and seeded example panels. Flag weak detection or a large operating-point effect to Iman before the SSL runs. The check verifies execution and reporting at the declared budget, with the measured score as a diagnostic. Reuse this baseline in Stage 7 only when its full protocol fingerprint matches.

**Done when**

1. `S6-01` verifies 98,560 trainable parameters, the patch/channel coordinate fixture and isolated head updates from identical initialization.
2. `S6-02` reproduces the primary matching and ranked-AP fixtures after a Parquet round trip, including ties, empty frames and eligible candidates below 0.5.
3. `S6-03` verifies the extraction precision and realized head-fit updates against the plan, and delivers the pretrained train/validation metrics, PR and fit curves, and registered panels with counts matching the tables.

## Stage 7 — Prepare the matched pilot for Iman to run

Before the pilot runs, record the arms, paired seeds, horizon, optional ablation and metric definitions. The primary contrasts are clean test micro-F1@0.5 for `physical_fixed − pretrained` and `physical_fixed − poisson_only`. AP at 2 px is a secondary diagnostic across arms. Lock all choices before opening the final test.

| Arm | Adaptation inputs for one logical key | Question answered |
| --- | --- | --- |
| `pretrained` | Immutable original DINOv3, zero SSL updates | How well does the original representation support the same detector? |
| `poisson_only` | Four independently counted views of the exact abTEM slot-0 baseline, same moderate dose law | How much does SSL on this dataset contribute with counting noise alone? |
| `physical_fixed` | The four role-assigned optical/thermal fields from Stage 2, with fresh independent counts | Does the combined physical policy improve on both controls? |
| `physical_pool8`, optional | Sample one candidate per role from the compatible eight-field pool, with matched signs and doses | Does additional cached physical diversity justify its generation and I/O cost over `physical_fixed`? |

For the default pilot, use the first three rows. Implement the optional sampler so its incremental cost and validation gain can be tested before scaling. Match logical example IDs, SSL initialization, student/teacher and head configuration, order, slot doses, optimizer steps, batch size, preprocessing, candidate milestones and downstream fitting/scoring across adapted arms for each seed. Use matched SSL seeds 0 and 1 if both fit the declared pilot budget. A one-seed run answers a feasibility question and must be described as exploratory. Store the probe seed (e.g. 17) and order seed (e.g. 29) separately.

Start with two five-epoch SSL cycles and effective batch 32, subject to the user-run memory preflight. One epoch visits each logical training identity once. For 1,575 identities on one rank with batch 32, accumulation 1 and the seven-example tail included, this is 50 optimizer updates per epoch. The two cycle-end milestones are **epoch 5 (update 250)** and **epoch 10 (update 500)**, giving two selection candidates per adapted arm and SSL seed. `pretrained` is its own step-0 reference outside this ranking. If the cohort or schedule changes, declare the revised epoch and completed-update endpoints in the plan before training. Balance the two defocus signs across visits. Count a specimen/nominal angle/depth once per epoch. Report signs and cached alternatives separately from the number of optimizer updates. Record actual counts and handle any singleton tail deterministically. Set schedules once for $S=\text{cycles}\times\text{epochs per cycle}\times\text{updates per epoch}$. Only successful SSL optimizer updates advance that clock.

At each milestone, freeze the EMA snapshot, fit a fresh head and score **clean nominal validation**. Rank within each arm/seed by highest fresh-probe validation micro-F1@0.5, then lower eligible-pixel heatmap loss, then earlier epoch. Save every candidate's validation Parquet tables and secondary AP, and pair the selected head with its matching encoder. For each validation panel, compare the same frame across adapted arms at the same seed and milestone alongside the step-0 reference. The reference gets the identical clean validation/test inputs and head-fit budget. Freeze all validation winners, arm choices and decoding settings before the held-out evaluation. If the optional pool is evaluated, declare its comparison while the test is sealed. A new experiment prompted by test scores requires a new independent holdout.

Save `latest` atomically at a documented recovery boundary. Include data/split/config/base-weight hashes, plan, cycle/phase, optimizer-update index, student and EMA backbone and SSL head, learnable deltas, optimizer/scheduler/scaler, probe protocol/heads, sampler position and all RNG states or replayable keys. Save `best` with the full selected EMA or recoverable base plus **all** trained tensors, positional settings, its exact fresh head and baseline identity. Test restart at a cycle boundary and export/reload on fixed frames. Re-executing a cell must resume or report the committed result. On a resource mismatch preserve the committed state and print the affected settings. Preflight and any trial optimization use disposable state.

Deliver `notebooks/DINOv3_ExPLoRA_Physical_Views.ipynb` as a thin wrapper around the same package CLI first used in Stage 1. Expose the dataset root/version, config, run/arm IDs, seeds, budgets, device and action in the first code cell. Default to `plan`. From the project root, use the Stage 0 kernel's `sys.executable` to invoke `-m dinoexplora_pilot <action> --config configs/pilot.yaml` with the selected arguments. Keep the action logic in the package. Each batch job uses the same interpreter. For every action give the working directory, inputs, exact command/cell, expected runtime and output paths. For generation and SSL actions print the `sbatch` command for Iman to submit and inspect its committed outputs in the notebook.

| User-run action | Output Iman should save |
| --- | --- |
| `plan` | Stage 1 split and cost tables, including generation, SSL, fresh head fitting, evaluation exports and resolved project/data roots |
| `generate_smoke`, then `audit_labels` and `verify_views` | Two training specimens, `dataPots`/A7 controls, representative quartets and dose checks |
| `generate_pilot` and `prepare_probes` | Versioned clean manifest with field/target identities, train/validation A7 caches and train-only target weight. Derive or open the locked-test A7 lists inside `locked_test`. |
| `verify_model` | Allocation-specific preflight, disposable SSL/head checks, plan and baseline fingerprints |
| `run_one_cycle` or `resume` | `outputs/runs/<run_id>/` with paired baseline, SSL logs, checkpoint-ranking CSV, snapshots, fresh heads, full validation Parquet tables, patch-change summaries and milestone figures |
| `locked_test` | After selection, score the step-0 reference and each adapted arm's winning snapshot for that seed on identical clean frames and any declared paired stress regime. Export Stage 6's full Parquet tables, per-frame counts/losses and seeded test panels with the actual milestone on every row. |
| `review_saved_run` | Read-only CPU reconstruction of group/frame metrics, contrasts and figures from saved evaluation artifacts, with the paths of the saved notebook and small files to return |

Ship each CLI action in the first stage that uses it. Base launchers on `$SIM/scripts/run_abtem.sbatch` and `$PREV/run_moderate_gpu.sh` after checking the intended allocation. Keep test examples out of smoke galleries, normalization calibration and view-policy decisions. For optional stress, use one reproducible realization at $10^6$ incident e⁻/frame per test frame, shared by every model with the original clean target. Save it as a separate regime.

On the fixed **training-QA** quartets record positive-pair and matched different-specimen CLS cosine similarity and same-grid patch correspondence. For each realized input $x$, let $Z(x)$ be the final normalized patch-token matrix in eval mode, with CLS/storage tokens removed. Save $\lVert Z_{\mathrm{EMA}}(x)-Z_{\mathrm{original}}(x)\rVert_F/\lVert Z_{\mathrm{original}}(x)\rVert_F$ per frame and slot at step zero and each milestone. Flag a zero denominator. Extract both encoders' features and repeat the original encoder on identical tensors and batch layout under the Stage 6 protocol fingerprint (CUDA TF32 or CPU FP32, autocast off). Compute the diagnostic in FP32. Record the observed same-encoder repeatability floor, including an exact zero, and report median and quantiles by arm/seed.

**Done when**

1. `S7-01` verifies matched IDs, slot doses, fit budgets and SSL clocks and reproduces a committed cycle boundary after restart.
2. `S7-02` reconstructs each validation winner and matching head, with clean F1@0.5, secondary AP, patch-token change and milestone comparison plots.
3. `S7-03` confirms the selection lock preceded test scoring and verifies identical test inputs and the complete export for CPU review.

## Stage 8 — Review Iman's returned evidence

Have Iman run `notebooks/stage08_results_review.ipynb` in `review_saved_run` mode on CPU. When Iman returns it, verify the saved outputs. Read the complete candidate, A7 reference, match and AP-event Parquet tables by partition and row group, their frame index and the post-lock panels. Keep raw test files closed, open training runs read-only and write new review tables and figures under `reports/stage_08/`. Check data/target/encoder/head identities, matched budgets, schedule endpoints and selection. Reproduce each winning clean validation score and the locked clean test scores. If inputs or fits differ across arms, identify the affected comparison and the evidence needed to repair it.

Report absolute micro-precision, recall, F1@0.5, ranked AP at 2 px, median localization error and eligible-pixel loss for each arm. Report both Stage 7 primary paired F1 differences and `poisson_only − pretrained` as context. For each difference bootstrap whole held-out formula/leakage groups together (e.g. 2,000 draws, fixed seed), recomputing pooled F1 for each model on the same resampled groups. Give group count, point estimate, 95% interval and seed-specific results. If averaging paired seeds, use the same group resample for all seeds and average the paired differences inside that resample. Use this same group-resampling unit for uncertainty bands on the depth curves.

Display the seeded test panels from `locked_test` with the step-0 reference and each adapted arm's independently selected winner for that seed. Verify every adapted row's epoch and update against its selection record and the reference row against the original encoder identity. Render the Stage 6 aggregate figures from the saved tables, including the paired forest plot and individual group effects. Reconcile plotted frame counts, TP/FP/FN and contrasts to those tables. Report separate low-dose robustness if enabled. For the pool ablation, give `physical_pool8 − physical_fixed`, eligible and actually used quartet counts, additional GB, GPU-hours and loader throughput.

Interpret a small F1 difference alongside the pretrained head's train/validation sanity curves, PR/AP and patch-token change. If ranked AP improves while F1@0.5 is flat, inspect the primary operating point on validation for sensitivity to the score threshold, taking account of the two matching rules. Drift near the repeatability floor supports little measurable change in the detector's input features **on the QA panel**. A weak head at this fit budget can also limit what the comparison resolves. Report the supported interpretation, group uncertainty and seed agreement for each primary contrast. Base a decision to expand on label fidelity, paired downstream evidence and marginal cost.

**Done when**

1. `S8-01` regenerates the validation choices, locked F1@0.5 and ranked AP from saved artifacts with matching identities.
2. `S8-02` reconciles the frame panels, aggregate plots, group dots and paired 95% intervals with the exported tables.
3. `S8-03` reports both primary contrasts with uncertainty, head/threshold and patch-change diagnostics, and a conclusion proportionate to this pilot.

### Resume instructions for Iman

- **First session.** “Read this prompt and implement Stage 0 only.”
- **Later coding session.** “Read `STAGE_STATUS.md` and the next ready stage in this prompt. Implement that stage and give me the exact cell or command to run and the files to save.”
- **After a run.** “Here is the saved notebook or run directory. Review the returned evidence for the pending stage, record what passed or failed, and identify the next ready stage.”
