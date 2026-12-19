# V3 — Intensity-aware, physics-guided self-supervised adaptation of DINOv3 using ExPLoRA for Bragg-center localization

**Assignment for the coding agent working in VS Code on NERSC Perlmutter**  
**Project:** `DINOexploraNewDataset`  
**Execution model:** Agent implements; Iman runs; agent verifies; then advance.  
**V3.7** updates the active task after the verified Stage 3C replay. Keep this filename for compatibility.

**Current task · V3.7 · December 18, 2026** — [Start here](README.md). Follow [Stage 3D proposal r1](V3_7_Probe_Conditioned_IMG_Design.md) and Section 11. Write one costed design for the probe-input comparison with IMG. Stop before implementation or job submission. The DINO investigation is closed for the tested protocols.

**Historical task (V3.5, December 17, 2026)** covered Stage 3C-1 + 3C-M under `prompts/V3_5_Stage_3C1_Hybrid_IMG_DINO_Mechanism_Approved_Amendment.md` (sha256 `3765b70a531b…`), design freeze `reports/v3/stage_03c/freeze_r2/` (SHA256SUMS sha256 `1869d1b957fc…`); see Section 11. The V3.4 Stage 3B task is complete (job 63389149, verified as `reports/v3/stage_03b/verified_job63389149/`) and kept as history, as is the V3.3 Stage 3A task (job 63381268, verified as `reports/v3/stage_03a/verified_job63381268/`).

**Historical session (V3.3)** resumed at Stage 3A under the revised freeze r2. Stages 1A–2B are verified and the Stage 2C freeze r1 is sealed. The original first-session instruction (implement Stage 1A only) is complete (job 63282574) and historical. Every later substage still requires review of the returned evidence.

**End product:** one reusable, visually informative assessment notebook with staged execution and replay, supported by maintainable Python modules, Slurm launchers and independently verifiable scientific evidence.

---

## 0. Read this first: the execution contract

> **V3.7 update.** Stages 1A through 3C-1, 3C-M and replay r3 are complete. The original schedule records the research plan. Section 11 governs the current session. Preserve the scientific rules and evidence for completed work. Stage 3C-2 and Stages 4–5 remain closed to execution.

**First session (historical; completed and verified as job 63282574).** Implement Section 5 for Stage 1A under the execution rules in Section 3. Section 5.6 lists the Stage 1A handoff; Section 11 now holds the current task. Sections 6–9 describe later sessions. The first job asks whether the latest physical SSL encoders recover a larger share of eligible A7 reference strength than original DINO and the paired Poisson-only controls. It uses existing fitted weights and open development data.

| Session boundary | Scope | What Iman does next |
|---|---|---|
| 1A | Audit and score the latest physical transfer experiment, job 62941819; build the initial notebook and independent metric checker. | Submit one bounded job; return its job ID. |
| 1B | Verify 1A first; extend the verified scorer to archived head-study and Stage 5 evidence in bounded batches, only where useful. | Submit a new job only if remaining inference or CPU scoring is necessary. |
| 2A / 2B / 2C | Diagnose measurement/visibility first; then diagnose representation/readout limitations; then freeze the Stage 3 readout design from saved evidence (2C; revised as freeze r2, Section 7.0). | Run the smallest job that distinguishes the plausible bottlenecks; 2C needs no job. |
| 3A / 3B / 3C | Select the primary detector H\* (and, separately, a strength-capable H_I if its gates pass) on original DINO; then compare the locked heads on frozen archived encoders; then lock H0/H\* for Stage 4 (Section 7.4). | Submit each registered job after the preceding evidence is reviewed. |
| 4A / 4B / 4C | Test objective, then trainable blocks, then duration/data scale, each separately and only as justified. | Run one matched experiment group at a time. |
| 5A / 5B / 5C | Lock and run fresh validation, then final test, then notebook/report closure. | Run each locked evaluation and return saved evidence. |

At every boundary, persist the implementation state, next command, verified evidence and exact unresolved question in `V3_STAGE_STATUS.md`. Do not confuse code completion with a completed experiment. If Iman gives a job ID, your next task is **verification and interpretation**, not further implementation. If Iman says `continue` without a completed job, inspect the status and identify the missing result; never silently skip it. If a substage is inexpensive and can be completed entirely from existing artifacts, no new allocation is required; nevertheless preserve its evidence and decision before moving on.

**Practical limits:** do not submit jobs, load DINO, simulate diffraction, run training, or do substantial CPU scans on behalf of Iman from the coding-agent environment. Tiny deterministic CPU fixtures are optional; include all substantive checks in the actual user-submitted job. A failed preflight must prevent expensive work but must still produce a readable failure report. If archived weights or views are missing, report the missing identity and recover what can be recovered; do not quietly regenerate the historical run. New data and more complex objectives are contingent experiments, not mandatory tasks.

**Priority rule:** scientific validity and reproducibility first; an answer to the current scientific question second; additional features and exploratory plots third. Do not hold the first useful result hostage to implementing the full notebook, every paper metric or every later ablation. A truthful negative result is a successful completion of the experiment.

## 1. Scientific objective and why V3 is needed

We are adapting the pretrained DINOv3 ViT-S/16 encoder to electron diffraction using ExPLoRA (parameter-efficient extended self-supervised pretraining). The eventual downstream task is to recover the Bragg centers and ultimately the underlying structure-factor distribution (`dataPots`) from realistic dynamical diffraction patterns (`dataMeas`), including challenging CBED patterns. The embeddings may later condition a generative/flow-matching model; that generative model is **not** part of this assignment. Our immediate objective is to establish whether SSL improves spatially precise, scientifically useful representations and whether physical augmentation contributes beyond counting noise.

Do not start with the assumption that physical SSL failed. V1 and V2 established that features change but did not establish a practically meaningful improvement in the primary **count-based AP** endpoint. That endpoint treats every reference peak as equally important. A model recovering nearly all strong reflections but missing many weak ones can therefore be judged worse than a model detecting many weak reflections but missing the most important strong ones. Conversely, strong reflections alone are not sufficient for every crystallographic problem; weak superlattice, ordering and diffuse features can be scientifically valuable. V3 must measure both.

The physics behind our views is sound: when the material, orientation, thickness, reciprocal-coordinate system and atomic configuration are held fixed, changing convergence angle, defocus, aberrations and counting noise generally changes the appearance, overlap, intensity distribution and observability of the diffraction disks without moving the underlying reciprocal lattice. Thermal displacements can modify instantaneous scattering and the potential-derived reference, so they are a separate controlled factor, not automatically equivalent to changing the probe. Do not treat arbitrary specimen rotation, strain, orientation, beam tilt or coordinate changes as invariant for a localization task. Known coordinate transformations should be treated equivariantly, and genuine structural changes must remain distinguishable. Verify calibration and target consistency rather than assuming that every accepted A7 peak must be identical across fields or angles.

Answer these questions separately:

1. **Measurement:** Do the existing checkpoints already improve intensity-weighted recovery, even though their conventional AP barely changed?
2. **Readout:** Is the principal limitation the DINO representation, the current detector, the reference construction, geometric matching, confidence ranking, or limited visibility in the measured diffraction pattern?
3. **SSL:** Does preserving registered spatial correspondence, emphasizing informative scattering patches, or anchoring dense feature geometry improve the representation?
4. **Adaptation:** Which ExPLoRA trainable-block configuration actually benefits localization? Does physical augmentation add value relative to an otherwise identical Poisson-only strategy?
5. **Generalization:** Do the gains survive independent material families, changed optics/dose and, when available, experimental diffraction? Do the recovered centers improve a meaningful crystallographic measurement?

A negative, small or inconclusive result is scientifically acceptable. Do not modify evaluation criteria, hide failures, or continue tuning until a favorable result happens. Do not confuse falling SSL loss or feature drift with downstream scientific improvement.

## 2. Read the project before writing new code

Work in:

```
/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
```

Use the established environment and kernel:

```
/pscratch/sd/i/iman/0_conda/DINOexploraNewDataset
kernel: dinoexplora-newdataset
```

Read the current local versions of the files below. The GitHub evidence used when preparing this prompt included commit `28ccdd4698c1bbb797eb1cb3c8c2675276971f98`; local work may be newer. Record the current commit, dirty files and exact artifact hashes. Never reset or discard Iman's edits. Treat the numbers in this prompt as historical anchors to verify, not values to hard-code.

### 2.1. Existing prompts and evidence

For 1A, start with job 62941819, its scoring code, its V1 nominal inputs and the pinned V2 readout. Consult other archives only for provenance or an exact reusable export. The older prompts listed below are absent from this working tree. If needed, read one with `git show 28ccdd4698c1bbb797eb1cb3c8c2675276971f98:prompts/<filename>`. Leave the working tree as found.

- `README.md`, `STAGE_STATUS.md` (if present), `V2_STAGE_STATUS.md` and `configs/pilot.yaml`, `configs/pilot_v2.yaml`.
- `prompts/DINOv3_ExPLoRA_4DSTEM_Physical_Views_Staged_Agent_Prompt.md` and `prompts/DINOv3_ExPLoRA_4DSTEM_Physical_Views_V2_SSL_Localization_Staged_Agent_Prompt.md`.
- Existing `prompts/v2_stage*_session_prompt.md`; follow their useful staged handoff, provenance, path guards and immutable evidence conventions.
- `notebooks/v2/`, particularly `DINOv3_V2_Live_SSL_Assessment.ipynb`, `Bragg_head_study.ipynb`, `Bragg_physical_transfer.ipynb`, the Stage 2 probe, Stage 3 data and Stage 4 SSL notebooks. Read the **executed** job copies and exported tables, not merely unexecuted templates. Extract only relevant text, tables and code from large notebook JSON; do not dump embedded PNG/base64 data into the agent context.
- `reports/v2/stage_05/job_62821461/`, `job_62840463/`, `job_62879096/`, `job_62884692/`, `reports/v2/head_study/job_62923659/`, `reports/v2/physical_transfer/job_62941819/`. Locate matching run plans, checkpoints, head weights, masks, train and development manifests, caches and exact scoring identities. If any paths have changed, discover by recorded run identity, not guessed filename.
- V1 verified label, detector, view, and baseline artifacts referenced by the V2 configuration.

### 2.2. Existing source code to reuse

Inspect the modules used by the current substage. The full project uses the following sources.

- `src/dinoexplora_pilot/a7.py`, `labels.py`, `stage06.py`, `detection.py`, `probe.py`, `views.py`, `ssl.py`, `pilot.py`, and the actual data generation, counting and preprocessing implementations.
- `src/dinoexplora_pilot/v2/metrics.py`, `evidence.py`, `alignment.py`, `stage05_probe.py`, `stage05_results.py`, `patch.py`, `head_study.py`, `physical_transfer.py`, `physical_transfer_data.py`, `physical_transfer_eval.py`, `physical_transfer_train.py`, `common.py`, and the actual ExPLoRA adapter and EMA implementation.
- Existing tests and Slurm launchers, especially `slurm/v2_head_study.sbatch`, `slurm/v2_physical_transfer.sbatch`, Stage 5 comparison and snapshot/recovery launchers.
- The pinned `third_party/dinov3` implementation and official pretrained weights. Do not silently change architecture, weights or dependency versions.

### 2.3. Scientific references

For the current substage, read the relevant methods, equations and available implementations. The full plan draws on these references.

1. Munshi et al., *Disentangling multiple scattering with deep learning: application to strain mapping from electron diffraction patterns*, npj Computational Materials 8, 254 (2022), especially **Accuracy of diffracted disk position measurements**, Eqs. (1)–(4). [Publisher](https://www.nature.com/articles/s41524-022-00939-9) · [Open full-text copy](https://escholarship.org/content/qt0ch2d95v/qt0ch2d95v.pdf). Check the linked original evaluation code if obtainable. The paper uses a 0.05 Å⁻¹ matching tolerance, and discusses structure-factor amplitudes/peak intensities; audit the exact conventions before claiming parity.
2. Khanna et al., *ExPLoRA: Parameter-Efficient Extended Pre-Training to Adapt Vision Transformers under Domain Shifts*, ICML 2025. [Paper](https://proceedings.mlr.press/v267/khanna25a.html) · [Official code](https://github.com/samar-khanna/ExPLoRA). ExPLoRA combines full adaptation of a small number of blocks with LoRA elsewhere; verify the actual implementation and distinguish DINOv2 original methodology from our DINOv3 adaptation.
3. Siméoni et al., *DINOv3*, especially Gram anchoring and dense feature degradation. [Paper](https://arxiv.org/abs/2508.10104) · [Official code](https://github.com/facebookresearch/dinov3). The frozen Gram reference and the EMA teacher have different roles. Our proposed early-layer/signal-aware variant is an experiment, not a reproduction of the original recipe.
4. Savitzky et al., *py4DSTEM: A Software Package for Four-Dimensional Scanning Transmission Electron Microscopy Data Analysis*, DOI [10.1017/S1431927621000477](https://doi.org/10.1017/S1431927621000477); [code](https://github.com/py4dstem/py4DSTEM). Reuse the project's A7/py4DSTEM reference extraction and vacuum-probe template control.

If internet access is restricted, use the local sources and formulas below; record which paper-code conventions remain unverified. Do not block the reference-only evaluation on external code availability. Do not install a second large environment or clone/download unnecessary checkpoints.

### 2.4. Historical results that V3 must explain

| Evidence | Recorded result | Implication |
|---|---:|---|
| Physical transfer job 62941819, original DINO, physical challenge AP@2 px | 0.10653 | Matched baseline |
| Same job, physical SSL after 500 updates | 0.10733 | +0.00080 AP; material-bootstrap 95% interval [−0.00060, +0.00158] |
| Same job, Poisson-only SSL after 500 updates | 0.10754 | Physical minus Poisson −0.00021 AP; interval [−0.00035, −0.00006] |
| Same job, median block-2 relative feature change on the 63-frame clean panel, physical seeds | 25.37%, 25.45% | Features changed; benefit not established |
| Head study job 62923659, clean, simple block-2 head at 50 epochs | original 0.11347; physical 0.11500; Poisson 0.11428 | Best absolute AP of tested head variants |
| Same head study, spatial block-2-only | 0.09382; 0.09901; 0.09404 | Physical gain can depend on readout |
| Same head study, spatial blocks 2+11 | 0.06784; 0.05811; 0.06518 | Adding final features hurt these particular fits |
| Stage 5, 63 vs 21 families at 2,000 updates | larger cohort worse for the tested arms | Equal updates do not imply equal training exposure per family |
| Physical transfer, original on nominal counted frames, recall at threshold 0.5 | 47.14% at 1 mrad and 35.26% at 4 mrad | Visibility/overlap and decoder limits require stratification |

In `physics.legacy_targets`, `dataPots` sums the qz-filtered magnitude of the windowed potential FFT over qz. A7 samples a smoothed map at each refined center, subtracts its local background and clips the result at zero. The cached `I_G` is therefore a potential-derived peak height. Use “recovered A7 reference strength” in conclusions. An absolute scattered intensity or integrated structure-factor measurement requires separate calibration. The `detection.py` primary metrics count TP/FP/FN. V2 `weighted_ap` is used for family-resampling multiplicity, not necessarily physical peak strength. `physical_transfer_eval.py` exports scores and boolean hits and calls `LevelAP` with **reference counts**, so its primary results do not weight individual spots by intensity. Verify this against the actual local version. Some earlier exports may contain intensity bins or per-reference data: use them when valid, but distinguish descriptive stratification from intensity-weighted scoring. Some archived exports lack matched reference indices; these must be regenerated from saved checkpoints/candidates, not guessed from hit flags.

---

## 3. Non-negotiable working and execution protocol

### 3.1. One stage per agent session; Iman runs the scientific jobs

This is a multi-session assignment. **Do not attempt all stages in one response or one coding session.** Work one approved substage at a time. If a stage is too large, subdivide it into small named jobs or sessions with independent acceptance criteria. Stop after completing the current code and handoff, or after verifying the returned job; wait for Iman to say `continue` before implementing the next stage. Do not depend on chat context surviving.

The coding agent has limited compute access on Perlmutter. Iman can submit real jobs substantially faster. Therefore:

- **Agent:** inspect files and archived evidence, implement modules, notebook cells, tests, launchers and independent verification; run at most lightweight syntax/lint checks and tiny deterministic pure-CPU array unit tests when cheap. These are not scientific smoke tests. No actual DINO forward passes, model downloads, long CPU runs, abTEM simulation, feature extraction, training, large dataset scans or GPU use by the agent on a login node. If even quick tests are inconvenient, include them in the user-run preflight and mark pending.
- **Iman:** submits every meaningful CPU/GPU computation, including actual-data preflight, diagnostic inference, detector training, SSL training and data generation. Give exactly one ready-to-run shell command for the next job where practical, plus the exact path to the executed notebook and result folder. Do not ask Iman to manually edit many notebook cells or assemble commands. Make all important settings visible in the notebook/config.
- **Never call `sbatch`, `salloc`, `srun` or start an allocation yourself.** Never use the shared login-node GPU; set `CUDA_VISIBLE_DEVICES=` for agent CPU checks. Follow NERSC policies. Put CPU-heavy workloads on appropriate compute nodes, not login nodes.
- Each user job begins with a short integrated preflight (synthetic fixtures and a few real examples or updates on the allocated node), then proceeds automatically to the planned useful experiment if it passes. Do not require repeated separate agent-run smoke jobs. On failure stop safely, save the evidence and give an exact repair/resume instruction. No `sleep`/poll loops or waiting for scheduled jobs by the agent.
- When Iman returns a job ID, result path, or simply says `continue` with completed evidence available, first inspect the latest intended run and independently verify its scientific and engineering outputs. Do not declare success based solely on Slurm exit code. If the job has not run or is incomplete, report the pending state and next command rather than starting a new stage.
- For interrupted jobs, resume the same registered experiment using saved state. Never silently restart or mix completed runs of different protocols.

### 3.2. Persistent handoff and file layout

Keep verified V1/V2 code, configuration, artifacts, reports and datasets read-only. Create V3 files in distinct namespaces; reuse V1/V2 functions by import or versioned wrappers rather than changing their historical behavior. If an existing shared bug must be fixed, implement it in V3 first, record why, and do not overwrite old results.

Proposed layout (adapt names only if local conventions require it):

```
configs/pilot_v3.yaml
V3_STAGE_STATUS.md
prompts/v3_stage01_session_prompt.md     # concise handoff generated from this master prompt
prompts/v3_stage02_session_prompt.md     # create only when the prior stage is verified
... 
src/dinoexplora_pilot/v3/               # CLI, metrics, audit, diagnostics, readout, ssl, review
notebooks/v3/DINOv3_V3_Intensity_Aware_SSL_Assessment.ipynb
notebooks/v3/                           # optional small stage-specific report notebooks
slurm/v3_stage01_reevaluate.sbatch
slurm/v3_stage02_diagnose.sbatch
slurm/v3_stage03_readout.sbatch
slurm/v3_stage04_ssl.sbatch
slurm/v3_stage05_validate.sbatch
reports/v3/stage_01/job_<SLURM_JOB_ID>/
reports/v3/stage_02/job_<SLURM_JOB_ID>/
...
outputs/runs/v3/<protocol_id>/<run_id>/
```

Use the current V2 dataset root as an immutable read source. If new V3 simulation or label artifacts become necessary, create an explicitly versioned V3 data root, e.g. `/pscratch/sd/i/iman/1_datasets/simulated_Bragg/dinov3_explora_physical_views_v3/`. Extend the root guards to refuse writes outside V3, including symlink escape and accidental writes to V1/V2. Keep the same environment/kernel. Do not commit large arrays, GPU checkpoints, temporary caches or huge notebook outputs to GitHub; use existing project conventions and `.gitignore`.

Use a single package entry point, preferably:

```
python -m dinoexplora_pilot.v3 ACTION --config /absolute/path/to/configs/pilot_v3.yaml
```

Notebook and batch jobs must call the same implementation. Do not maintain divergent metric implementations except the independent verifier. Parameterize paths, stage, run ID, mode, seed, subset and budget; no hidden mutable globals. All paths supplied to notebooks should be absolute. Use `%matplotlib inline` after imports because py4DSTEM can change the backend. Derive Slurm flags from the verified launchers (historically account `m5483_g`, shared GPU QoS, `gpu&hbm40g`, one A100 40 GB and ~32 CPUs). Confirm current local configuration and resource limits; do not assume account availability. Use one GPU by default, no unapproved multi-node jobs. Provide realistic *job resource estimates*, distinguishing measured V2 rates from V3 estimates. Include head fits, feature extraction, I/O, verification, simulation and notebook execution, not just SSL step time.

At each stage save `plan.json`, `stage.json`, `checks.csv`, `run_matrix.csv` as applicable, exact config, source/weights/manifest hashes, seed/order records, logs, timing/memory/storage summaries, a readable `REPORT.md`, the executed notebook (with outputs) and machine-readable evidence. Use atomic writes and immutable job snapshots with `SHA256SUMS`; distinguish a sealed job from a verified job. Do not overwrite prior jobs. Use `PASS`, `FAIL`, `PENDING`, `NOT_APPLICABLE` with explicit reasons for engineering acceptance; separate these from scientific decisions (`ADVANCE`, `REPAIR`, `NO_MEANINGFUL_GAIN`, `INCONCLUSIVE`, `PENDING`).

Write a concise `V3_STAGE_STATUS.md` checkpoint after every session containing:

- completed and pending sub-stages, current git/config/protocol identities;
- what was implemented and files changed; scientific decisions and unresolved issues;
- last run ID, artifact paths, observed metrics/uncertainty, failed checks and their causes;
- exact next command, node requirements, estimated cost, outputs and what Iman needs to return;
- the scope of the next coding session and a small next-session prompt if needed.

This file is the authoritative continuity record. A new coding agent should be able to resume by reading this master prompt, `V3_STAGE_STATUS.md`, and the immediately relevant files, without rereading every historical notebook.

### 3.3. Fixed evaluation protocol and data isolation

Preserve the existing frozen family split and provenance (`v2-cohort-v2`, `v2-orient-v1`, or the actual verified versions), rather than introducing new random frame-level splits. The expanded 63-family SSL cohort contains the original 21 plus 42 expansion families. The seven open development families use the historical V1 split name `validation`. V2 already materialized and labeled the 14 fresh validation families during bulk generation. Filter by registry role before reading images or label records, including when a manifest or cache combines roles. The 28 fresh-test families are reserved for the final lock. Verify counts and identities. Group every material relative, orientation, atomic field, depth, noise draw, position and optical condition by leakage family. Preserve retired V1 test restrictions. No fresh validation or test data in Stages 1–4, including preprocessing calibration, SSL, normalization, strength bins, threshold search, head fitting or selection. Fresh validation is only opened under a selection lock in Stage 5; final test after the independent validation decision and a final lock. If holdout provenance is compromised, stop and report; create an explicitly approved new grouping before calling anything independent.

Keep the original 1,575 labeled head-training frames fixed initially (21 × 3 angles × 25 depths) and the same 525 open development frames per condition (seven families × 3 angles × 25 depths). Reuse the physical challenge (positive/negative defocus, twofold astigmatism, +5% convergence angle) and nominal clean/counting conditions, with the verified equal condition weighting (defocus signs share one-third). Verify the current dose definition; the recent challenge used ~3.78 million incident electrons/frame. Report clean, nominal counted and each physical condition separately. Use common frame IDs, actual view-specific targets and masks, dose draws, calibration and candidate extraction across matched models. For comparisons across views add a common-support diagnostic, but do not replace the original endpoint silently.

---

## 4. Stage plan (implement sequentially)

The completed Stage 3B comparison and the [verified replay](../reports/v3/stage_03c_replay/verified_job63454506/REPORT.md) answer the adaptation question for the tested recipes. The next task is a [proposal for an image detector with probe information](V3_7_Probe_Conditioned_IMG_Design.md). The remaining stages below require separate decisions.

| Stage | Primary question | Work Iman runs | Exit condition |
|---|---|---|---|
| 1 — Metric correction and retrospective reevaluation | Did earlier SSL help recover important reflections? | Existing evidence rescoring; checkpoint inference only where necessary | Old metrics reproduced, new intensity-aware results verified |
| 2 — Failure diagnosis and measurement controls | Why is localization AP low, and which bottlenecks matter? | Target, visibility, decoder, calibration and frozen-feature diagnostics | Ranked evidence-based diagnosis; reliable readout protocol |
| 3 — Intensity-aware supervised readout | Can frozen embeddings support coordinates, confidence and strength? | Matched small head fits and controls | Validated primary detector H\* (or retained H0) and a separately gated strength head H_I (or H_I null, LIMITED/NOT_ESTABLISHED), or a clearly documented limitation |
| 4 — SSL and ExPLoRA ablations | Can a better SSL recipe improve physical information? | Small paired training jobs, followed conditionally by scale study | Candidate selected on open development under locked criteria, or no gain/inconclusive |
| 5 — Independent validation and final live notebook | Are the gains real and useful for materials characterization? | Locked fresh validation, final test, optional experimental/strain benchmark | Reproducible final notebook and report |

Do not begin new SSL training in Stages 1–3. Do not require every hypothetical experiment to be run when earlier evidence rules it out. Keep pending matrix rows visible with reasons. Before Stage 4, Iman must be able to examine the results and approve the specific next experiment via the normal `continue` workflow.

---

## 5. Stage 1 — Correct the metrics and reevaluate the archived checkpoints

**Stage 1A is the only implementation assignment in the first session.** Prepare one inference-only job, the independent checker and the first sections of the master notebook. Use the following primary matrix from `reports/v2/physical_transfer/job_62941819/`.

| Input | Stage 1A selection |
|---|---|
| Encoder and fitted head | `original` (shared step 0), `early_physical_s0_u500`, `early_physical_s1_u500`, `early_poisson_only_s0_u500`, `early_poisson_only_s1_u500`. Each has its own saved 50-epoch block-2 head. |
| Conditions | `clean`, `nominal_counted`, `defocus_p_B`, `defocus_m_C`, `astig_D`, `alpha105_E`. Each condition covers the same 525 logical exposures from seven open development families. |
| Physical challenge | Compute each metric separately by condition. Combine the four physical-condition scalars with weights 1/6, 1/6, 1/3 and 1/3 respectively, including inside each paired draw. Clean and nominal counted are separate endpoints. A missing component leaves the full composite unavailable. |

This gives 30 model–condition partitions and 15,750 frame evaluations. Their archived `frames.csv` files record 31,104,362 post-NMS candidates in total. Use these figures to estimate I/O and bound memory, then verify coverage from the inputs. The V2 launcher requested one A100, 32 CPUs and four hours. Record the actual V3 request and estimated storage in the plan. On the allocation, measure one partition and use it to decide whether optional rows fit. If required work exceeds the time limit, checkpoint completed partitions for an identical resume. Stream partitions and batch bootstrap computations. Give priority to full coverage at 2 px and calibrated 0.05 Å⁻¹ over additional sweeps. Inventory the u250 and `archived_*` fits separately. Include them in 1A only if their complete exports are already verified or the measured preflight estimate leaves room for them after the full primary run, rendering and independent checks within the registered allocation. Defer the rest to 1B.

### 5.1. Inventory and audit

1. In 1A inventory the primary matrix in detail and locate the other archives from their indexes. Expand those inventories by milestone, seed, view policy and detector protocol during 1B. Save `archive_inventory.csv` with identities, hashes, source job, training subset/horizon, head layer/epochs, existence of checkpoints, candidate/ref/match exports, calibration, and recoverability status. V1 archived evaluation may be included as a separate historical analysis but do not use spent V1 test families for new selection.
2. Trace `dataPots` production (units, amplitude vs squared amplitude, any normalization, blurring and background subtraction) into A7 `I_G`, through its selection and mask rules, `reference_table`, `score_frame`, `ranked_matches`, `match_centers`, V2 metrics and latest `physical_transfer_eval.py`. Establish whether `I_G` is a valid proxy for reference structure-factor peak strength and whether it is comparable across frames. Do not square it by assumption. Record the field, depth and effective beam radius used by each target. Quantify changes on the registered diagnostic panel in Stage 2. Preserve A7 by default; if peak strength needs a better definition, keep original `I_G` and add a versioned alternative only after a controlled audit. Reference extraction is not an observable disk detector.
3. Separate **reference target strength** `I_ref` (initially A7 `I_G`), **predicted target strength** `I_pred`, **model detection confidence** `score`, and **observed measured-image signal** `I_meas` (for visibility). Give each its own field, units and provenance. In 1A use null plus a reason for unavailable predicted strength or unmeasured visibility. Stage 2 computes the visibility diagnostics. Never substitute sigmoid confidence, heatmap score or measured CBED disk brightness for predicted structure-factor strength without explicitly naming it a proxy metric. Dynamical intensity is not generally the structure factor.
4. Verify calibration: map row/column pixel coordinates to physical reciprocal coordinates `(qx,qy)` using the actual per-frame grid/metadata; validate origin, axes, cycles/Å vs radians/Å, spacing and anisotropy. Preserve the historical 2 px convention. Implement the paper tolerance 0.05 Å⁻¹ in real calibrated q space (not a rounded pixel equivalent). If calibration is unavailable, mark q-space result unavailable; do not invent pixel size. For historical decoding use `geometric_mask(effective_mrad)`. The A7 rejected-site ignore mask belongs to the supervised target/loss path and must never suppress predictions. Use the full accepted reference list in stored A7 order. Report exclusions where the source records support a denominator. The native archive maps detector row to `qx` and column to `qy`, with origin at (128, 128) and 0.02 Å⁻¹ per pixel. Check these against the input axes and use subpixel coordinates throughout. Use the same reference denominator for all models on the same view.

**Read-only replay of job 62941819**

1. Read model specs from `encoders.json`. Verify the file and encoder-state digests. Load `evaluation/<model>/head.pt` using the head-state and historical plan fingerprint in its sibling `fit.json`. Check the head belongs to that encoder. The V2 `physical_transfer.execute`, `physical_transfer_eval.evaluate` and `challenge_labels` drivers can generate data, fit heads or fill caches. Build the V3 replay from their read-only components. A missing required artifact yields a coverage record for that partition.
2. Reproduce the historical frame order from `evaluation/<model>/<condition>/frames.csv`. Clean and nominal counted share nominal targets. The other four conditions use `development_challenge.parquet`, the view-specific targets and effective geometry. Verify `physical_inputs.json` and the named stack digests. Read physical labels with `LabelCache.open(..., read_only=True)` under the V2 data root at `physical_transfer/job_62941819/labels/`. Use the V1 nominal A7 cache pinned by the readout inputs for the other two conditions. In this challenge the physical views use changed atomic fields relative to nominal. The auxiliary same-field defocus pairs were training inputs.
3. Preserve the original clean batched preprocessing and the counted-view `evaluation_images` path. For counted views use `plan.json`'s dose and `settings.eval_count_seed`, keyed by the historical condition and logical ID. Reuse the original block-2 normalization, extraction/head precision and batch shapes in eval/inference mode. Decode once per encoder, head and condition, then reuse the compact candidate coordinates and scores for all metrics. Bind caches to input, preprocessing, frame order and weight identities. Save heatmaps only for a small fixed panel.
4. Preflight on the allocation with historical batch context, covering each angle and a crowded or weak frame if available. Segment the archived float32 `score` and Boolean `tp` vectors in `events.npz` by cumulative `n_candidates` from `frames.csv`. Check ordered scores, every ranked hit flag and frame counts including operating-point TP/FP/FN at 0.5. Repeat the checks for every scored partition. The archive supports direct parity for these quantities. Candidate coordinates and matched A7 ordinals are new replay evidence wherever the old export lacks them. Validate them independently by rematching the saved geometry on a fixed panel, including ties and crowded frames. For equally optimal operating-point assignments preserve the historical ordering and solver identity. In an independent solver, check cardinality and total distance, and flag equal-cost alternatives that change recovered strength. For a clean archive with full coordinates, job 62923659 has full tables under `pretrained/linear_early/e050/exports/head/`. Check the original encoder, head-state digest, inputs, frame order and per-frame events against job 62941819 before using these coordinates and ordinals.

For partial recovery, compare every participating arm on identical frame/view support and publish its coverage. Label the resulting contrast as a subset analysis. A missing priority row or failed parity check leaves the full comparison pending until repaired. Unrelated missing archives do not block 1A.

### 5.2. Matching and canonical exported evidence

Use the V2 inclusive-radius maximum-cardinality then minimum-total-distance assignment for operating-point metrics. For ranked AP, process candidates by descending score, breaking ties by row then column. Each takes the nearest still-unmatched eligible reference within the radius, with equal-distance ties resolved by original A7 order. Do not use nearest-neighbor independently for every predicted spot (double counts). For q-space scoring use the same matcher on calibrated coordinates. For paper-aligned scoring add a separate distance-ordered matching protocol consistent with Munshi et al. Eqs. (1)–(4); inspect original code if available, record deterministic tie breaks and clearly label any reconstruction as paper-aligned rather than byte-for-byte replication. Report sensitivity to assignment on crowded patterns; don't change matching to improve scores.

Use explicit keys in every canonical export or its partition manifest. Within a source run, `(condition, logical_id, view_id)` identifies a scored exposure, including the clean/counted distinction. Key reference ordinals to the ordered target list, and candidate ranks to the exposure plus model/head identity. Matches and AP events must resolve both keys and carry the tolerance, units and protocol. Check uniqueness, referential integrity and unmatched counts before aggregating.

Canonical evidence (Parquet preferred, partition if large):

- `frames`: stable frame/logical/view IDs, family/material/field IDs, angle nominal/effective, thickness, orientation, optics, dose/draw, grid/calibration, eligible counts/area, mask and target digests, source run and encoder/head IDs.
- `references`: frame ID, stable reference ID/ordinal, row/col subpixel, qx/qy if valid, A7 significance (the A7 rule permits positive infinity for zero local MAD), `I_ref`, strength bin/percentile, visibility/overlap tags where measured.
- `candidates`: frame ID, candidate ID/rank, row/col, qx/qy, score, optional `I_pred` and its provenance, pre-/post-NMS status where available.
- `matches`: frame ID, prediction/reference ID, distance in pixels and Å⁻¹, matching protocol and threshold, TP/FP/FN status. Unmatched records must survive (or be explicitly reconstructible from the full sets).
- `ap_events`: ranked score, TP flag, reference ID for TP, associated `I_ref`, frame/family, tolerance, ranked distance; all post-NMS candidates including those below the operating threshold. Missing or empty candidate/reference sets must be explicit. No hidden top-K AP truncation.

Reuse existing saved candidates and reference tables if the entire identity matches and historical scores reconstruct. The recent physical transfer exports contain score and boolean hit arrays; if no saved reference identity/coordinates exist, replay the saved frozen encoder/head against the exact archived rows and views to recover the necessary tables. This is inference only. Do not rerun training or recreate simulations unnecessarily. If a checkpoint or exact view is missing, record that comparison as not recoverable; never infer which intensities were matched from aggregate hit flags.

### 5.3. Mandatory metrics

Implement a small V3 metrics module with explicit definitions, version, units and edge-case behavior. In formulas below, P is the set of predictions at or above the operating threshold, G the eligible ground-truth set, M the one-to-one matches, U_G missed reference set and U_P extra prediction set. Intensity/strength values must be finite, nonnegative; document any validated preprocessing. Undefined denominators produce `NaN` plus counts/reasons, not a silent perfect score. A nonempty reference set with no predictions has zero count/weighted recall when denominator is positive. Report how often intensity is zero/unavailable. Preserve the V2 count metrics and P@100 definitions. When checking an empty historical case, reproduce the source function's fallback in the parity column. The physical-transfer summary uses a denominator floor of one for precision, recall and F1. Record undefined V3 ratios separately with their reason.

**A. Ground-truth intensity-weighted recall (immediate primary diagnostic; no predicted intensity needed).**

$$R_I = \frac{\sum_{(p,g)\in M} I_g}{\sum_{g\in G} I_g}.$$

Also report the missed intensity fraction `1 − R_I`. Calculate pooled intensity recall from summed numerators/denominators and the mean per-frame and per-family recall, plus a frame-normalized version when comparing intensities across different scaling conventions. Never compare pooled raw sums between frames whose target strengths have inconsistent units/scaling without resolving that issue first. Save numerator and denominator for independent reconstruction. Use linear `I_ref` as the main definition, and report sqrt strength and equal weights as secondary sensitivity analyses (no selecting the exponent after seeing results). Frame normalization must not silently change the paper metric.

**Resolve the strength-scale estimand before scoring.** `I_G` may be a reproducible background-subtracted peak height but need not equal a calibrated integrated intensity or squared structure-factor amplitude. In Stage 1A, retain the stored value exactly and audit its source, transform and units. Report two complementary estimands explicitly:

- **Frame-balanced reference-strength recovery.** Within a condition, give each reference weight `(I_g / S_i) / n_f`, where `S_i` is its frame's total reference strength and `n_f` counts eligible frames in its family. Eligible frames have complete, finite, nonnegative strengths and `S_i > 0`. Matched weight divided by total weight gives equal weight to each eligible family and to each eligible frame within that family. Report support by family, including families with no eligible frames. For IR-AP, ordinary pooled precision counts candidates from **all** geometrically scored frames, including those with no eligible strength. Only the weighted-recall increment uses the strength eligibility rule. Publish exclusions and flag corrupt strengths for repair. Lock this as the retrospective primary weighting before reading rescored outputs.

- **Raw-strength pooled recovery:** sum the original reference weights across frames, when their scaling is known to be comparable. If not, label it an exploratory sensitivity diagnostic or unavailable, rather than a preferred scientific result. Within-frame recall is invariant to a common positive rescaling of that frame. Do not per-image log-transform, square or gamma-transform weights without recording the new estimand. Use a rescaling fixture with two positive-total frames in one family, each with one reference of strength 1. Recover only the first. Multiplying its strength by 100 leaves frame-balanced recall at 1/2 and changes raw recall from 1/2 to 100/101. Add a zero-total frame with a false candidate to check the stated precision policy.

For retrospective Stage 1, show both estimands wherever valid. Before future Stage 4 training, fix the primary estimand (including candidate precision weighting, family/frame weights and treatment of missing/zero-strength frames) in `metric_spec.json` and `decision_protocol.json`. Do not switch primary aggregation after inspecting candidate-model results.

**B. Intensity-aware recall at matched precision and weighted ranking curve.**

At every distinct descending score threshold, use ranked one-to-one matches to compute ordinary precision `P(t) = TP/(TP+FP)` and weighted recall `R_I(t)`. Report the explicitly named **intensity-recall AP**, `IR-AP = Σ_j P_j (R_I,j − R_I,j−1)` with tied scores processed together. This is a V3 custom metric, not conventional AP, not V2's family `weighted_ap`, and not the Munshi et al. accuracy. For a fixed operating point also use maximum-cardinality matching and clearly label which convention is used. For 1A report operating-point `R_I` at 0.5 and the descriptive maximum ranked `R_I` at ordinary precision of at least 0.25 and 0.50. Mark an unreachable target unavailable. For prospective evaluation, predeclare the operating-threshold selection rule on open development. Freeze thresholds on development before independent validation. An exploratory curve on a holdout may be reported without selecting a deployable threshold from it. Use weighted recall with a false-positive guard: predicting every location is not success. Check target attainability on each model/condition curve. Report frame-level coverage separately if frame-level curves are shown. For fixed-threshold comparisons also report FP/frame and precision. Show count and intensity ranking curves side by side.

**Ranking and threshold implementation contract.** For the ranked curve, use the exact deterministic V2 match order per frame; match identities are established once for each tolerance, and tie groups are pooled globally as a single score level. Save both the operating-point and ranked matched IDs because maximum-cardinality matching at a threshold can differ from a prefix of greedy ranked matching. For a family bootstrap with multiplicity `m_f`, multiply all candidate count contributions (both TP and FP) and all reference-weight contributions by `m_f`; do not duplicate candidate matches across copies or resample individual peaks. For IR-AP, define ordinary pooled precision at each score level from weighted-by-bootstrap **counts**, not intensity, and weighted recall from the explicitly chosen reference estimand. A missing strong reference never generates a recall increment; the denominator includes it. Report the attainable maximum weighted recall after candidate extraction/NMS, not just the area under the curve. Implement a hand-indexed ranked fixture: reference strengths 9 and 1, three descending-score candidates FP, TP for weight 9, TP for weight 1. Precision at the last two events is 1/2 and 2/3, so raw IR-AP = 0.9×0.5 + 0.1×(2/3) = 0.5166667; ordinary AP = 0.5×0.5 + 0.5×(2/3) = 0.5833333. The sequence must use identical match identities for both calculations.

Distinguish two matched-precision analyses: (i) descriptive curve comparison using the maximum weighted recall among score levels meeting a prespecified precision target (clearly exploratory when evaluated on held-out data), and (ii) deployed operating thresholds chosen on open development, then evaluated unchanged on fresh validation/test. A common fixed numeric threshold need not represent equal precision across different heads. A valid future primary gate uses the locked IR-AP definition and separately tests a prelocked operating point or precision rule; report achieved precision and FP/frame even when a requested precision target is unattainable. Do not tune on final-test labels.

**C. Intensity-weighted localization error.**

$$\mathrm{RMSE}_I = \sqrt{\frac{\sum_{(p,g)\in M} I_g\,\|q_p-q_g\|^2}{\sum_{(p,g)\in M} I_g}}.$$

Use the operating-point matches at score ≥0.5 for the primary localization summaries. Report weighted and unweighted RMSE/MAE/median and 90th-percentile errors in px and Å⁻¹ where available, the matched count and matched intensity fraction, and success within a tolerance sweep (e.g. 0.5, 1, 2, 3, 5 px and 0.025, 0.05, 0.075 Å⁻¹ if appropriate). RMSE conditions on a match, so cannot be interpreted without recall. Report a missed-ref penalty sensitivity or weighted recall-within-radius curve to expose selection effects. Keep tolerance 2 px and 0.05 Å⁻¹ as the predeclared anchors.

**D. Strong and weak reflection recovery.**

For strongest-K and strength-bin recall, take the operating-point matches against all eligible references first, then stratify those fixed reference outcomes. Rematching only the strong or weak subset changes the answer in crowded frames. Compute recall of the strongest 5, 10, 20 reference peaks per frame, using `min(K, |G|)` and stable intensity ties; report the number of eligible references. Report recall by training-defined absolute strength bins (if calibrated), within-frame relative strength `I_g/max(I_g)` bins and within-frame rank percentiles/deciles. Report missing count and missed strength in each group and each physical condition. Define the weakest and strongest groups in the plan before evaluation, including treatment of ties and zero-strength peaks; avoid retrospective bin manipulation. Use training-derived edges only, not final-test quantiles across frames. Within-frame rank percentiles are allowed if their definition is locked. Do not claim all weak spots are unimportant.

**E. Munshi–Ophus intensity-weighted accuracy (paper Eqs. 1–4).**

Where **genuine predicted peak strength** (not detector probability) is available, use the predicted strengths for matched and unmatched predictions and reference strengths for missed references:

$$TP_{int}=\frac{\sum_{p\in M} I_p^{pred}}{\sum_{p\in P} I_p^{pred}},\qquad FP_{int}=\frac{\sum_{p\in U_P} I_p^{pred}}{\sum_{p\in P} I_p^{pred}},$$

$$FN_{int}=\frac{\sum_{g\in U_G} I_g^{ref}}{\sum_{g\in G} I_g^{ref}},\qquad A_{int}=\frac{TP_{int}}{TP_{int}+FP_{int}+FN_{int}}.$$

Here `p∈M` denotes the matched predictions. For the V3 implementation, partition all predicted strength between TP and FP. Verify `TP_int + FP_int = 1` whenever the predicted total is positive. The paper specifies peak-pair distance order and a 0.05 Å⁻¹ tolerance. Its simulated images used 0.0217 Å⁻¹ per pixel. Use the local input axes for this archive. [Munshi et al., Eqs. (1)–(4) and Fig. 2](https://escholarship.org/content/qt0ch2d95v/qt0ch2d95v.pdf#page=4)

Label this convention `paper_inspired_v1` unless original evaluation code establishes equivalence, including the interpretation of Eq. (2), peak extraction, normalization, matching and aggregation. Use an inclusive distance gate for the V3 variant. Sort eligible pairs by distance, then candidate rank and A7 ordinal, accepting a pair when both endpoints are free. Report the 2 px variant separately. A q-space maximum-cardinality assignment is a separate sensitivity analysis. Report per-frame values, their family macro average and the result from pooled component sums separately. For zero predicted or reference strength denominators, record the undefined ratios and accuracy as NaN with a validity reason. Any zero-accuracy extension needs a separate metric ID.

The existing detection heads primarily predict center probability; **Stage 1 should report A_int as NOT_APPLICABLE for those heads unless bona fide predicted strength is present**. Do not use ground truth at the predicted location to assign false-positive intensity; that leaks target data. Do not quietly use `score` as intensity. If a separate confidence-weighted or measured-signal proxy is useful, label it exploratory and do not substitute it for the paper's metric. The new Stage 3 head makes proper evaluation possible. Note that A_int is not a test of absolute intensity regression accuracy (uniform rescaling of predictions can leave it unchanged); later measure strength errors and calibration separately.

**F. Historical metrics and confidence controls.** Preserve AP@2px, F1@0.5, ordinary precision/recall, P@100, FP/frame and prior-map controls. In 1A reproduce the quantities actually archived for each condition. Label newly derived P@100 accordingly. Compare prior-map controls where matching exports already exist and schedule additional control inference in Stage 2. Do not change historical NMS or target mask to benefit V3. Candidate score threshold 0.5 is the old operating point, not necessarily optimal; keep it for parity and use a development-only locked threshold for new comparisons.

### 5.4. Mathematical and software fixtures (run as user-job preflight if needed)

Build small deterministic tests that have independent hand-computed answers:

- 4 strong spots of strength 20 each and 12 weak spots of strength 1 each. A recovers one strong and all 12 weak: ordinary recall 13/16 = 0.8125, `R_I=32/92≈0.347826`. B recovers four strong and two weak: ordinary recall 6/16 = 0.375, `R_I=82/92≈0.891304`. No false positives in this fixture. Confirm the reversal.
- Known predicted strengths: true predicted weights 6 and 3, false predicted weight 1, missed reference weight 2 out of reference total 10. `TP_int=0.9`, `FP_int=0.1`, `FN_int=0.2`, `A_int=0.75`. Check scale invariance of predicted weights and reference weights separately. An added high-strength FP must hurt A_int; a weak extra FP has a smaller penalty.
- Perfect coordinates/all matched, missing the brightest peak, zero predictions, no references, zero-weight references, mixed zero weights, nonfinite data rejection, ties, duplicated predictions, two nearby references competing for one prediction, masks/direct beam exclusions, subpixel boundary, non-square reciprocal calibration and a fixture where 2 px and 0.05 Å⁻¹ yield different results. Verify no duplicate TP. Confirm raw-pooled weighted recall equals count recall and raw-pooled IR-AP equals conventional ranked AP when every reference weight equals one. Frame/family-normalized IR-AP instead reduces to the corresponding frame/family-balanced-recall variant; it need not equal ordinary pooled AP when frame reference counts differ. Verify both intentionally.
- Exercise both matchers on the same candidates. At a fixed row, place reference columns at 10 and 12 and descending-score candidate columns at 11 and 9. At an inclusive 1 px radius, the first candidate takes reference 10 by A7 order in ranked matching. The second misses. Operating-point matching assigns 11 to 12 and 9 to 10, recovering both. This fixture tests matching directly, before any NMS assumptions.
- Verify pooled versus per-frame/family averages on heterogeneous intensity scales; family-resampling multiplicities must multiply numerator and denominator, not change physical weights. Verify deterministic order invariance under permutation except explicitly specified tie-breaks. Test exact old AP reproduction and independent bootstrap reconstruction.
- Use hand-calculation or a tiny standalone NumPy verifier, not the production functions themselves, to obtain expected results.

### 5.5. Retrospective comparison and inference-only job

Use the following order for the retrospective comparison.

1. In 1A replay the five priority fits defined at the start of Section 5. Check each `result.json`, then the seed-averaged report and the signed contrasts. Require exact frame counts and ranked flags, and check equality of the ordered float32 score arrays for identical inputs, execution precision and batch shapes. Log the first differing frame/rank/value on a mismatch. For ordinary AP reconstructed from the identical archived events, use absolute tolerance 1e−9 against the machine-readable result. Compare printed anchors at their displayed precision. An unexplained event or count discrepancy fails historical parity even when headline AP rounds to the same number. Consider additional physical-transfer fits only under the 1A cost rule.
2. In 1B, head study job 62923659: simple block-2 20/50 epochs and spatial heads, with the exact historical fits; compare whether their conventional rankings and intensity rankings differ. Treat each head architecture as a separate comparison, not a pooled model.
3. In 1B, Stage 5 core cells: 21/63 families, 500/2,000 updates, global and global+patch, physical and Poisson, all recoverable milestones/seeds. Prioritize archived winners and step 0 if inference replay is expensive, then complete the remaining registered checkpoints in a follow-up run. No cherry-picking by new metric; inventory all and report coverage/missing reasons. Fixed-update comparisons distinct from development-selected historical checkpoints. Do not present post hoc development winners as independent evidence.

Report paired physical-minus-original and physical-minus-Poisson separately, and useful objective/readout contrasts. Pair exact frames, conditions and seeds. In 1A read the historical `family_weights.npz` and verify its family order. Row 0 is the all-ones point estimate. Rows 1–2000 supply the common whole-family multiplicities. Take the 2.5th and 97.5th percentiles over these draws. Report the number of defined draws for any strength metric whose denominator can vanish. Use the same matrix for count AP and new metrics. Use the shared original once in each paired seed difference. These intervals are conditional on the observed training seeds. Recompute pooled numerator/denominator, AP and weighted curves within each draw; average paired seed differences inside each resample. Keep condition weights fixed. Show per-family and per-seed results, confidence intervals and the limited generalizability of seven development families/two seeds. Treat the retrospective new metrics as exploratory, not a preregistered confirmation. Freeze future primary outcomes/criteria before new training and holdouts.

### 5.6. Required Stage 1 notebook outputs and deliverables

Update the master notebook with an introduction, configuration, provenance, old AP reproduction, metric definitions with fixture results and retrospective results. The notebook must render actual run outputs inline and export the figures. Do not embed hypothetical curves as empirical evidence.

Produce the following outputs for the registered rows. In 1A, report the shared step 0 and fixed u500 comparisons, and stratify only by conditions that vary. The five counted conditions use a single incident dose. A dose-response curve requires data with multiple doses. Show milestone trajectories when the selected rows support them.

- Matched absolute AP, `R_I`, IR-AP, precision and FP/frame at each checkpoint; paired differences with family intervals and separate seeds. Show a tradeoff scatter of AP vs intensity recall.
- Recall versus reference strength/rank percentile, missed intensity fraction, strongest-K recall; line plots of these metrics vs SSL updates and strength-specific curves split by angle, thickness, dose and optical conditions.
- Ordinary PR and precision–weighted-recall curves, localization error vs tolerance and intensity, comparison of 2 px and 0.05 Å⁻¹.
- Fixed representative image panels using the same exposures across all arms: measured pattern, potential-derived target map (evaluation only), and TP/FP/FN overlays showing integer-pixel H0 predictions and subpixel A7 references. Scale reference markers by a documented transform of `I_ref`; FPs get a fixed marker size unless predicted strength exists. Include strong/weak and dense/isolated disks; zoomed ROIs; print per-frame counts and `R_I`. Display common linear/log or power-law intensity scales with labeled transforms and consistent limits across corresponding panels. Show legend, reciprocal units, direct-beam mask and actual conditions. Choose panel IDs by metadata or fixed seed before model ranking, plus explicitly labeled diagnostic worst failures.
- Table of whether conclusions change relative to conventional AP; no claims without actual results. Show unavailable metric cells and reasons, not zeros.

Expected artifacts include `archive_inventory.csv`, `metric_spec.json`, `metric_fixtures.csv`, `historical_parity.csv`, `scores.csv`, `family_scores.csv`, `contrasts.csv`, `intensity_bins.csv`, `recall_by_intensity.csv`, `threshold_curves.parquet`, `localization.csv`, canonical evidence tables, `figures/`, `REPORT.md`, and executed notebook. Save raw component sums needed for every score and intervals. For large archives, store partitioned Parquet and write manifest rather than duplicating raw diffraction arrays.

**Acceptance by substage.** The first handoff is implementation-ready when the launcher, notebook, tests and independent checker exist, the plan names its inputs, and the status records all outstanding real-data checks. After Iman's job, verify the fixtures, historical counts/AP and new geometry/strength joins, reconstruct both paired contrasts and summarize strong/weak recovery with precision and FP/frame. Mark 1A verified for the full cohort only when all 30 primary partitions pass and both planned contrasts reconstruct. Record any defensible partial result with its coverage and outstanding blockers. Stage 1B applies the verified scorer to the separately agreed archive rows and updates the retrospective conclusion. The later archive work is a separate acceptance decision.

**First handoff (1A only):** give Iman one exact command (proposed `sbatch slurm/v3_stage01_reevaluate.sbatch`, adjust only if local launcher naming differs), estimated resources, and expected output path. State that GPU/inference checks are pending until Iman runs it. Use a CPU allocation if complete exports make GPU unnecessary. Include a short costed plan for 1B in the status, but do not implement or execute it yet. Then stop. In the verification session, return the observed metrics for the five latest-model rows, uncertainty, high/low intensity diagnostics, and a plain-language decision. Only after Iman says `continue` may you implement 1B or, if archival coverage is sufficient and Iman approves, proceed directly to Stage 2. Record any skipped 1B rows and why.

---

## 6. Stage 2 — Diagnose why Bragg-center detection remains difficult

**Prerequisite:** verified Stage 1 evidence and Iman's instruction to continue. Do not train another SSL encoder. Use the same open development set and archived encoders. Prioritize the experiments according to Stage 1's actual results; do not repeat already verified V2 controls unless necessary for the new metrics or a changed protocol. Implement `diagnose` and a single runnable job with selectable subcases. The agent should write the code; the integrated preflight and substantial diagnostics run on the allocation submitted by Iman.

### 6.1. Reference, observability and matching audit

1. Trace selected examples from physical simulation to `dataPots`, A7 centers, `dataMeas`, `dataProbe`, counting, normalized DINO input, token grid, pixel-shuffled heatmap, candidate coordinates and match tables. Verify effective-angle beam masks, edges, depth selection, reciprocal origin and subpixel labels. Test asymmetric fixtures, axes swap, padded shifts and mismatched view/field/depth; intentional errors must be detected. Compare old and new references if any new peak-strength definition was necessary. Do not treat potential-derived labels as directly visible features.
2. Calculate target peak strength and independent **visibility proxies** at every accepted reference: local annular-background-subtracted signal, calibrated vacuum-template response/SNR, local contrast or radial/edge response, and overlap risk based on nearest reference spacing divided by the disk diameter at its effective semiangle. Measure both raw/linear and the preprocessing used by the encoder where useful. Account for central-beam tails, dose and valid region. Reference coordinates may be used for retrospective diagnostics, never to generate deployed predictions or SSL sampling weights. Do not call a peak experimentally invisible with certainty merely because one proxy is low; use `low evidence under this diagnostic`.
3. Separate errors using a deterministic hierarchy, without assuming categories are unique: matched at operational threshold; recovered only when threshold decreases (score/ranking); recovered within looser tolerance but not the primary tolerance (coordinate error); candidate suppressed by NMS or merged in overlap (compare pre/post-NMS); no nearby maximum and low measured visibility; no nearby maximum despite visible signal. Include competing predictions/references as a flag, plus distances and uncertainty. Evaluate false positives near high measured intensity, the beam/edge mask, patch boundaries and other reference peaks. Summarize number **and missed reference intensity** in each category. A broad nearest-peak radius must be justified relative to disk size and typical spacing, not arbitrarily labeled a correct detection.
4. Compare nominal angles 1/2/4 mrad, thickness, strength rank, optics, dose, nearest-neighbor separation and crystal families. Plot joint distributions of `I_ref` vs observable signal, confidence, and distance. In particular, determine why 4 mrad recall is lower. Show whether the strongest underlying reflections actually have strong measured evidence; dynamical scattering may invert this relationship. Use paired same-configuration defocus/aberration views and changed-field examples to separate optical changes from target changes.

### 6.2. Diagnose target/decoder and patch-grid limits

- **Exact-coordinate oracle:** inject the valid reference coordinates directly into the scorer. This checks the matching and calibration, not realistic recoverability.
- **Rasterized oracle:** generate the existing ideal Gaussian target from the reference centers, decode with the actual NMS/local-max pipeline, and score it. Separately inject a perfect subpixel center-offset map. Measure ceiling vs separation and strength; distinct references may be impossible to recover under a fixed 3 px suppression radius or target encoding. Do not use this oracle for a model performance claim.
- **Decoder sweep:** compare actual pre-/post-NMS maxima, 2 px vs physical tolerance, score thresholds, fixed historical extraction vs a small predeclared NMS sensitivity analysis. Keep this exploratory until a new protocol is frozen. Report nearby multiple peaks and count/strength recall ceilings. Check that integer-pixel predictions are not mistakenly treated as subpixel.
- **Patch-grid audit:** reproduce V2's 16×16 within-patch offset bias, using the 256 offsets, available eligible pixels and reference distribution. Plot predicted vs true offset histograms, top-16 concentration using training-defined offsets, and error near patch boundaries. Test known 1/5/8/16-pixel padded translations along each axis, translating origin/masks/reference consistently. Measure center response and feature equivariance on valid interior; do not wrap images or conflate physical strain with translations.
- **Readout dependence:** compare block 2, and archived block 5/8/11 or other layers where already available, at the exact historical trained readout. Use a fixed set of same-position versus shuffled-position patch retrieval and same/different specimen comparisons; stratify by informative/background regions. Quantify local feature variance, effective rank/collapse, nearest-neighbor behavior, teacher–student agreement, Gram drift and response to small shifts. Inspect per-family behavior rather than relying on average feature drift alone.
- **Input representation:** inventory exact preprocessing (normalization, dose, any power-law or log transformation, channel replication, clipping, resizing). Visualize percentile ranges and local SNR before/after. Do not silently choose a new preprocessing based on development winners. If information loss is severe, propose a bounded training-only transform comparison with fixed transform statistics and evaluate all baselines with the same inputs; do not compare adapted checkpoints on incompatible preprocessing and call it SSL gain. Verify native 16-pixel patch spacing and physical reciprocal extent. A higher input resolution is optional only if it demonstrably improves token sampling, not a claim that interpolation creates new physical information. Keep reciprocal calibration throughout.

### 6.3. Required controls

- Reuse/reproduce the V2 vacuum-probe hybrid correlation baseline (power 0.85, using the correct vacuum probe for each exposure; see V2 Stage 1) and/or py4DSTEM disk detection with train/development-locked parameters. Score with exactly the same eligible reference/matching rules and intensity metrics. A correlation response is not a calibrated predicted structure-factor intensity; mark paper-metric comparability accordingly.
- Mean training heatmap and wrong-family map at matched angle/thickness, with the same deterministic derangement for every arm, test whether predictions contain actual specimen content. Do not leak reference information through these controls. Recompute both count and intensity ranking/recall.
- Where archived results exist, report the image-only supervised CNN/control from V2. If absent, implement the small training-only image baseline in Stage 3 rather than training it now. It is a diagnostic of information in the diffraction measurement and the current target, not a fair measure of SSL representation learning.
- Compare patch drift, visibility and performance with shuffled views or mismatched coordinates only as diagnostics. Do not train expensive sham controls unless necessary to answer a specific hypothesis.

**Add the decisive representation tests, not more generic head training.** Run a paired two-view feature diagnostic on the fixed open-development panel using existing frozen encoders: (a) same structure/same field with different optics, (b) same structure and different Poisson realization, (c) different structures or orientations at identical detector coordinates, and (d) known translations with the corresponding reference coordinate transform. Use calibrated registered q grids and compare matched patch embeddings at blocks 2, 5, 8 and 11 as available. Report scattering-bearing patches and background separately, matched-vs-shuffled similarities, within-frame and cross-family retrieval, and the margin separating nuisance changes from genuine structural/geometric changes. Measure this margin against original DINO, not only absolute invariance. A coordinate-only encoder may pass same-position retrieval yet fail same-coordinate cross-family discrimination; an encoder collapsed across all patterns may look invariant but has no such margin. Include positional embedding/patch-offset artifact controls (a fixed coordinate map, shuffled images at fixed coordinates, and known translated input) and compare them on the same masks. A probe-based feature diagnostic is not a substitute for the matched head endpoint. If feature differences are large but readout has no advantage over fixed/wrong-map controls, prioritize the readout or label/observability bottleneck; if content controls pass but optics invariance worsens, prioritize the SSL objective. Avoid an unnecessary new GPU job when the saved feature grids suffice.

### 6.4. Outputs and gate

Save `alignment_checks.csv`, `visibility.parquet`, `failure_categories.parquet`, `failure_summary.csv`, `patch_offsets.csv`, `oracle_limits.csv`, `control_scores.csv`, `feature_diagnostics.csv`, `preprocessing_audit.json`, `readout_proposal.json` and representative overlays/plots. Include confidence/strength scatterplots, pre/post-NMS maps, overlap vs recall, 16×16 grid bias heatmaps, failure-count vs missed-intensity bars, and matched example panels for each error category. Rank bottlenecks by measured evidence, not intuition.

**Acceptance V3-02A:** alignment, matcher and oracle fixtures pass or reveal a documented reproducible bottleneck which must be repaired before neural comparisons. **V3-02B:** archived controls and visibility/error categories reconstruct independently on saved tables; report uncertainty and denominators. **V3-02C:** freeze a small Stage 3 detector design, training budget, comparison set and selection criteria, based on evidence and without new SSL. If reference/geometry corruption is found, version the repair and repeat affected Stage 1 scores before proceeding. If observability or reference ambiguity is fundamental, report the limitation and preserve both all-eligible-reference and predeclared visibility-stratified results, rather than deleting inconvenient weak labels. Stop at handoff and await verification/continue.

---

## 7. Stage 3 — Develop a reliable intensity-aware frozen-encoder readout

**Prerequisite:** verified Stages 1–2. This is supervised downstream probing, not SSL. No gradients from `dataPots` may enter DINOv3 or any future SSL objective. All encoders remain frozen/eval. Verify unchanged parameter/buffer digests. Use identical labels, architecture-specific starts, seeds, batch order, precision, feature extraction, optimizer and update budgets across original and SSL-adapted encoders for each matched comparison.

### 7.0. Resume from Stage 2C and revise the freeze

Read `reports/v3/stage_02c/freeze_r1/readout_proposal.json`, REPORT.md, evidence table, source digests and seal, and the current `V3_STAGE_STATUS.md`. Stage 1A/1B returned NO_MEANINGFUL_GAIN; 2A returned NO_REPAIR_NEEDED; 2B returned PRIORITIZE_READOUT. At 4 mrad, block-2 Poisson cross-family retrieval was 0.978 versus 1/7 chance, while H0's clean content margin was near zero. About 36% of H0 maxima occupied 16 training-defined sub-token offsets, versus 6.25% uniform. The image FCN achieved AP 0.129 versus H0's 0.109 (20 epochs) and 0.118 versus 0.094 at 2 mrad. Verify these historical anchors from sealed evidence rather than hard-coding them. Absolute AP remains low; previous larger spatial heads overfit under the historical recipe.

**Interpretation:** the readout is a leading hypothesis, not the established exclusive bottleneck. Frame discrimination does not prove that exact Bragg centers or strengths are encoded and accessible; retrieval can exploit other image attributes. Raster-oracle success tests the decoder under ideal input, not all neural prediction failure modes. Neither a negative H3 result nor successful new-head training alone establishes a conclusion about SSL representation quality.

**Freeze revision:** create `reports/v3/stage_02c/freeze_r2/` before implementing Stage 3A. Preserve r1 and all prior snapshots unchanged. Carry forward every r1 numerical specification, fixture, control, identity, output and condition not explicitly superseded below. Save revised JSON, REPORT, change log, evidence/source references and hashes, revised cost, and SHA256SUMS. Update status, session prompt, config and verifier to pin r2. This amendment authorizes only the scoped changes below. Do not rerun completed stages. No Stage 3B/4 implementation or SSL in the current session.

### 7.1. Heads, targets and causal contrasts

Use the original DINOv3 ViT-S/16 frozen encoder, 256 x 256 inputs, and normalized patch tokens of blocks 2/5/8/11 as specified in r1. Preserve the historical preprocessing, calibration, eligible mask, center target, decoder and feature-cache checks.

| Head | Definition and role |
|---|---|
| H0 | Historical block-2 affine 384-to-256 pixel-shuffle center-only head (98,560 parameters). Exact e020/e050 parity with archived states, scores and candidates. |
| H1 | H0 plus independent offset branch (295,680). Center outputs equal H0 bitwise. |
| H2 | H1 plus independent nonnegative dense strength branch (394,240). Centers and offsets equal H1 bitwise. |
| H3c | NEW center-only control: identical H3 projection, interpolation, FCN and initialization, including four-channel output tensor (77,188 total). Train center BCE only; ignore unused offset/strength rows for all decoding, metrics and selection. Report active and total parameters separately. |
| H3 | r1 block-2 token FCN: four independent 384-to-8 projections, concatenate to 32 channels, deterministic bilinear x16, V2 image-FCN body and four outputs (77,188). Joint center, offset and strength supervision. |
| H3m | H3 with inputs from blocks 2/5/8/11 (77,188), same architecture and initial parameters. |
| IMG | r1 image-only FCN with the same multitask outputs (56,516); diagnostic, not selectable. |
| H0-SA | r1 shift-averaged H0, no training, compare on common support; diagnostic, not selectable. |

Require exact H0 historical parity, H1/H2 output identities, H3c/H3/H3m bitwise equal initial states and matched batch order and budgets. For H3c unused output metrics are NOT_APPLICABLE. Keep all r1 checks and add independent verification of these new identities.

Required paired contrasts at the same epoch budget, masks, frames and family draws:

- H3c vs H0: effect of new center-only spatial architecture under the fixed recipe.
- H3 vs H3c: effect of auxiliary supervision on **integer-anchor center maps using the same decoder**; additionally compare fully decoded predictions (which include offset refinement). Do not attribute all refined-coordinate improvement to shared multitask features.
- H3m vs H3: effect of replacing repeated block-2 inputs with multi-layer inputs at fixed capacity and start.
- H1 vs H0: offset refinement only. H2 vs H1: strength availability, not improved center detection by construction.
- H3/H3m vs H2: complete readout design comparison (different trunk, sharing and capacity), not an isolated trunk effect.
- H3 vs IMG: token-input vs measurement-input diagnostic, not an exactly parameter-matched test or proof of representation sufficiency. H0-SA vs H0 tests grid-phase sensitivity on identical support.

H3 compression from 384 to 32 projected channels and bilinear interpolation can discard sub-token information. More pixels do not create new physical information; shared convolution weights do not guarantee equivariance or eliminate grid bias. Interpret negative results accordingly. No additional decoder, image/probe skip, higher resolution, translation augmentation or end-to-end encoder training in 3A without separate approval.

**Targets:** preserve r1 Gaussian center target (sigma 1 px, 3 sigma support), V1 masked BCE/positive weight and eligibility. Dense offsets on eligible pixels within 3 px of an accepted A7 reference; nearest-reference Euclidean assignment, ties by lower reference index; reference minus integer anchor, bounded at 3 px per component. Audit contested pixels, unowned references and anchor collisions by angle, family, separation and strength. Dense strength target on the same positive set is log1p(I_ref / s_train), zero on eligible background; s_train is the median accepted training-reference strength only. Use softplus and the same inverse transform. Distinguish confidence from strength; rank AP candidates by confidence. No ground-truth strength, coordinates or label-dependent scaling at inference. I_ref is potential-derived A7 peak strength, not calibrated measured diffraction intensity.

**Decode:** keep historical local maxima, NMS radius 3 px and threshold 0.5 before offset refinement; read offsets and strength at the integer anchor. Preserve both integer anchors and float decoded coordinates; verify serialization for pixel/q-space matching, including a case crossing the 2 px tolerance. Audit exact duplicates, newly introduced close pairs within the NMS radius, out-of-mask/out-of-bounds refined coordinates, and their FP/unmatched consequences, with denominators. Freeze the diagnostic boundary/collision policy before inference; do not silently clamp or add second NMS. If validity demands a decoding change, version and seek approval rather than modifying the baseline. Include fixtures for perfect representable offsets, assignment collisions, ties, zero-positive/background sets, distinct confidence and strength, and floating-point serialization.

### 7.2. Fitting, gradient audit and compute limits

Use the r1 1,575 clean training frames, 525 open-development frames per condition (7 families x 6 conditions), and all r1 identity/split checks. Exclude fresh validation/test. Retain AdamW constant lr 1e-3, zero weight decay, batch 64 with keyed order/tail, original precision, one fit to 50 epochs with exact prefix at 20, no tuning or early stopping. Maintain the training feature-cache identity and all historical parity requirements.

Use r1 masked BCE plus separately normalized SmoothL1 (beta 1) positive offsets, positive log-strength and eligible background-strength losses. Document denominators, zero-set handling and physical units. H0/H3c center only, H1 center + offsets, H2/H3/H3m/IMG all four. Start with all active coefficients 1. Independent H1/H2 branches do not constitute shared multitask feature learning.

**New training-only gradient audit:** for H3/H3m/IMG compute each unweighted loss component's gradient with respect to the same named shared FCN-body parameters. Record norms, weighted norms, ratios to center and pairwise cosine similarities (zero norm means undefined). Optionally audit token projections separately; H3c provides center-only reference. Use small fixed train-only batches and registered update milestones (e.g. before updates 1, 26, 126 and 501); record IDs, steps, masks, losses, parameter names and dot products. Use autograd.grad or equivalent without altering optimizer gradients, buffers, RNG, batch order or checkpoints. Retain ordinary per-update logging; do not multiply expensive gradient audits across every update.

Keep equal weights locked for the first comparison. Flag nonfinite gradients (validity failure), persistent auxiliary/center norm ratios above 10, or below 0.1 with a near-inactive task. These are diagnostics, not a rule for automatic reweighting; negative cosine alone does not prove harm. If severe imbalance is identified in training-only evidence, propose one deterministic train-only correction before examining development performance; obtain Iman's approval, seal a new revision and apply consistently across matched arms. Otherwise finish the registered equal-weight run if valid. No development-driven weight adjustment, broad weight search or silent changes.

Retain all r1 preflight, receipt/resume, feature-cache, independent verification, notebook and seal requirements. Update the cost for H3c fit/scoring and gradient audit; r1's 1.7–2.1 A100-hour estimate is historical only. Use one A100 40 GB; if the full revised job cannot fit with margin, divide it into registered resumable work units without changing the matrix or using partial development outcomes to alter remaining work. Iman submits every job. No real-data fits, DINO inference or GPU use by the coding agent.

### 7.3. Selection, strength endpoint and mechanism reporting

Keep frame-balanced linear IR-AP@2px on the Stage 1 physical-challenge composite as primary; preserve r1 weights, whole-family paired draws and masks. Evaluate 12 selectable head/budget combinations (H0/H1/H2/H3c/H3/H3m x 20/50), plus IMG and H0-SA. Select on original DINO only, before adapted-encoder comparisons.

Retain r1 gates:

1. Validity: fixtures, H0 parity, branch/start identities, frozen encoder, finite gradients/predictions and verified evidence.
2. Content: clean all-angle integer-anchor IR-AP margin above max(wrong-frame, mean-training-map), paired 95% family interval above zero and at least 4/7 families positive. Report refined-coordinate content controls where feasible, applying donor offsets consistently without target leakage.
3. AP noninferiority: composite AP difference vs H0 e050, paired lower 95% family bound above -0.010.
4. Localization: composite median matched error at 2 px no greater than H0 e050. Also report coverage, conditional error and unconditional reference recall at 0.5/1/2 px and 0.05 inverse Angstrom. Flag a median improvement accompanied by lost coverage rather than claiming better localization.

**Primary detector H\*:** highest composite IR-AP among passing candidates. Tie set: candidates whose paired difference from top has 95% family interval including zero (pragmatic tie, not equivalence). Prefer highest weighted recall at precision 0.25; within 0.005 of best prefer simpler architecture, then shorter budget. Register complexity order H0, H1, H2, H3c, H3, H3m (architecture order, not parameter count). H1 beats H2 in a detection tie at the same budget. If none passes retain H0 e050 and report fallback. No strength, 4 mrad-only performance, IMG or H0-SA used to choose H*.

**Separate strength-capable H_I:** eligible H2/H3/H3m at 20/50, require detector gates plus r1 strength gates: paired family interval for matched log-MAE improvement over constant training-median predictor above zero; matched Spearman interval above zero; median FP predicted strength below median TP predicted strength. If no eligible passing model, set H_I null and mark LIMITED/NOT_ESTABLISHED. Among passing strength heads use the same primary detector ranking/tie hierarchy restricted to those heads. H2 must not be discarded simply because its detection is identical to H1. Report calibration, TP/FP strengths, FP counts, coverage, missing/zero strengths and A_int components; vanishing FP strength cannot excuse many false centers. A_int is unavailable for heads lacking actual predicted strength. Keep H* and H_I identities, budgets, gates, tie sets and decision reasons distinct in head_selection.json. Passing strength gates on development is provisional.

**Mechanism diagnostics, not selection:** report 4 mrad clean content margin and paired improvement vs H0, own/wrong/mean-map scores by family and visibility stratum; 16x16 grid-offset histograms, top-16 concentration, boundary bias, H0-SA common-support shift response; strongest-10% and weakest-quarter recall; FP/frame, precision, collision and coverage audits. A positive paired 4 mrad content margin and positive paired improvement over H0 (intervals above zero) support recovery; report magnitudes and uncertainty, not practical adequacy by default. If H* improves composite but not 4 mrad, explicitly say that mechanism remains unresolved. Distinguish reduced grid bias from real content recovery. Report all-eligible results first and visibility strata as diagnostics; do not remove hard labels.

Report all Stage 1 metrics, all six conditions and composite, angle strata, confidence/strength calibration, matched log/linear MAE, small-value exclusion policy, Spearman, coverage, conditional localization, A_int when valid, false/missed peak plots and representative isolated/overlapping patterns. Use available dose/optics evidence, do not imply generalization beyond the tested dose. The same seven open development families informed diagnosis/design/selection; winner scores may be optimistic. Family-level intervals and multiple candidates do not establish independent confirmation.

### 7.4. Outputs and subsequent stages

**Current disposition under V3.7.** Keep H1/e020 as H*, H2/e020 as provisional H_I and IMG as the application benchmark. Stage 3B found NO_MEANINGFUL_GAIN for the archived SSL recipes. The verified 3C-1 hybrid result remains INCONCLUSIVE. Replay r3 found no practical SSL gain at 25, 50 or 100 FP/frame. The earlier implementation and launch instructions below are historical. Follow Section 11.

Keep every r1 output: head_protocol.json, head_fits.csv, learning_curves.csv, head_parameter_audit.csv, target_audit.csv, score_calibration.csv, strength_calibration.csv, decoder_fixtures.csv, scores.csv, contrasts.csv, content_margins.csv, mechanism.csv, head_selection.json, frozen weights and digests, raw candidate/match/reference tables, figures, executed notebook, report and SHA256SUMS. Add task_gradient_audit.csv, offset_collision_audit.csv, and explicit H3c integer-anchor and refined-coordinate contrasts. Independently reconstruct selection and key metrics from saved evidence without production imports. No unrun check is PASS.

**V3-03A:** implement only revised r2, hand off user job, stop; verify returned evidence and both selections before continuation. Report costs and remaining limitations.

**V3-03B:** only after Iman continues, use five archived Stage 1A encoders (original; physical seeds 0/1; Poisson seeds 0/1, 500 updates). Retain H0 e050 on all encoders; refit locked H* at selected budget, same starts/order/labels/optimizer/precision for each encoder. If H* is e020, include H0 e020 matched-budget diagnostic (reuse exact verified fits). Compare physical-original, Poisson-original, physical-Poisson and within-encoder head effects; retain Stage 1 hierarchy, +0.010 primary planning delta, AP and weakest-quarter guards. If a distinct H_I is valid, propose a separately approved, budgeted matched comparison on all five encoders, reusing exact fits where possible. Never substitute H_I for primary H* or compare unmatched arms. If deferred/unavailable, mark explicitly. No 3B result may retrospectively change the selections. No SSL yet.

**V3.4 pointer (December 17, 2026):** `prompts/V3_4_Stage_3B_IMG_Stage_3C_Amendment.md` authorizes Stage 3B now (its Section 2: the five-encoder matrix H0/e050, H0/e020, H1/e020 and, at negligible incremental cost, H2/e020, with IMG/e020 and IMG/e050 reused from Stage 3A when compatibility is verified) and a Stage 3C IMG/DINO proposal only after 3B is verified (its Section 3). The V3-03B text above stays binding wherever the amendment does not supersede it.

**V3.5 pointer (December 17, 2026):** `prompts/V3_5_Stage_3C1_Hybrid_IMG_DINO_Mechanism_Approved_Amendment.md` (sha256 `3765b70a531bc664b152cdda5e8e16550a20559de7f2aacad2ea5af0a3a1c2ac`) approves Stage 3C-1 (IMG versus the zero-initialized IMG + frozen block-2 DINO hybrid, with separately trained wrong-frame and random-patch controls, head seeds h0/h1, e050 primary) and the 3C-M mechanism diagnostic, with the bounded diagnostics of its Section 4. The approved design is sealed in `reports/v3/stage_03c/freeze_r2/` (proposal r1 unchanged). 3C-2, Stages 4-5, new SSL and the independent holdout are not authorized. The V3-03C text below stays binding wherever the amendment does not supersede it.

**V3-03C:** lock H0/H* for Stage 4, record separate strength status/protocol and distinguish head improvement from representation improvement. Negative evidence means no meaningful gain under these tested recipes/readouts, not proof all SSL or embeddings are inadequate. If no usable head exists, document limitation and seek a bounded decision before more SSL. Stage 4/5 retain H* as sole primary readout; distinct H_I is secondary, predeclared, matched and separately approved/budgeted. Stage 5 confirms generalization; do not tune on holdouts.

### 7.5. Carried forward from V3.2, and superseded instructions

V3.3 replaces the V3.2 text of Section 7. The V3.2 instructions below remain binding wherever Sections 7.0–7.4 do not supersede them.

**Still binding:**

- **Supervised status.** `dataPots` labels supervise every Stage 3 head. Identify these heads explicitly as supervised readouts. Do not describe intensity-aware **head** training as an SSL improvement.
- **Coordinate schema.** V2's `detection.export_tables` casts candidate coordinates to int16. Offset heads use the V3 schema of Section 7.1, which stores the integer anchor and the float decoded coordinate and round-trips both for pixel and q-space rematching.
- **Strength conventions.** Use the same target convention for every model. Do not de-normalize with test-label-dependent quantities. Any per-frame prediction normalization must be computable from inference inputs alone. Report strength error on matched, missed and false regions where appropriate. A_int is not a test of absolute strength regression, because a uniform rescaling of the predictions can leave it unchanged; measure strength error and calibration separately.
- **Operating points.** Keep train-only preprocessing and strength calibration fixed. Stage 3A keeps the historical 0.5 operating threshold. Any new operating point is chosen and locked on open development before independent evaluation. AP ranking stays confidence-based; ranking by predicted strength is allowed only as an explicitly separate, second strategy.
- **Paper accuracy.** Evaluate A_int only for heads with valid predicted strength. Never use it to compare models for which it is unavailable.
- **No faulty winners.** Do not advance an obviously faulty head because one SSL arm performs well with it.
- **Reporting.** Report subpixel error and the fraction outside tolerance, peak-density behavior, and examples with isolated and overlapping disks. The available development evidence has a single dose; do not imply high/low-dose behavior.

**Deferred**, each requiring separate approval and its own registered experiment:

- a capped training-reference-strength-weighted centre loss (preserve the weak-reference contribution with a nonzero floor and caps, balance the background, and measure whether weighting reduces weak-reference recovery); focal or other centre losses;
- clean-only versus a registered training-family optical/dose training mix (identical labels and data for every encoder; never expanded labels for one arm only);
- an end-to-end supervised encoder benchmark, outside the frozen-encoder comparison;
- raw-image or `dataProbe` skips (hybrid downstream models, not pure frozen-embedding probes);
- later head epochs, other checkpoints, decoder/NMS/threshold/preprocessing changes, higher input resolution and translation augmentation.

The classical template and the archived image-FCN rows remain reported references, and the mean-map and wrong-frame controls remain mandatory. The parameter-matched block-2-only comparison before later layers is the fixed-capacity, fixed-start H3m vs H3 contrast.

**Superseded (do not apply):**

| V3.2 instruction | Replaced by |
|---|---|
| Offsets only at nearest-integer anchors, bounded by ±0.5 px | Dense offsets on eligible pixels within 3 px of an accepted reference, nearest-reference assignment, bounded at 3 px per component (freeze r1; Section 7.1) |
| Conditional strength branch trained at positive anchors as the H2 design | Independent nonnegative dense strength map with an eligible-background term (freeze r1; Section 7.1) |
| Equal relative contributions after inspecting train-only scale/gradient magnitudes, with a small prespecified weight grid | All active coefficients locked at 1 for the first comparison; the shared-task gradient audit is a diagnostic; any correction needs Iman's approval and a new sealed revision (Section 7.2) |
| V3.2 selection: IR-AP among heads passing content and localization checks, AP noninferiority margin 0.01, ties by weighted recall at matched precision then lower complexity | The four gates, the 12-candidate tie hierarchy for H\* and the separate H_I selection (Section 7.3) |
| V3.2 acceptance definitions V3-03A/B/C | Section 7.4 |

---

## 8. Stage 4 — Improve SSL and ExPLoRA using controlled, budgeted ablations

> **Deferred under V3.7.** Keep the hypotheses below for reference. Do not run this matrix by default. Neither a favorable diagnostic nor an unqualified request to resume an earlier job reopens SSL training.

**Prerequisite:** verified Stage 3, approved selection and metric criteria, and Iman says continue. This stage can span several agent sessions/user jobs (4A, 4B, 4C). Implement each substage only after the preceding job is verified. Reuse the existing trainer, checkpoint/restart logic, simulation/view archive and paired sampler. Do not regenerate the entire dataset or train every candidate at once. Start with 21 families and the original fixed head-labeled set. Preserve the existing global DINO+KoLeo, same-view iBOT-style masked patch objective and the V2 early-layer coordinate-loss controls as distinct recipes.

### 8.1. Physical views: preserve physics, isolate experimental factors

Retain the four registered full-frame views: two unmasked global slots to EMA teacher and student, plus two student-only slots (the existing code may name these local slots; audit that they are physically registered full-frame views rather than standard natural-image crops). For iBOT, the student also receives one masked global slot per example. Its teacher target comes from the same slot and count realization. Reuse nominal, balanced positive/negative defocus, twofold astigmatism and modest convergence-angle variation (+5% in the current archive). Reuse the correlated thermal-field library and independent on-the-fly Poisson counting draws. Compare with four independently counted copies of the same nominal pattern for the Poisson control. Verify the realized logical IDs, parent/configuration IDs, depths, orientations, beam calibration, optics, doses, role/slot assignments and target/mask digests before each run.

- Primary clean physical comparison: isolate optics by using the **same atomic configuration**, orientation, thickness, location, reciprocal grid across the views wherever the archive supports this; use preexisting same-configuration defocus views first. Preserve the prior correlated-displacement recipe as a separate control if same-field quartets are unavailable. Do not pretend they are identical. For changed fields measure correspondence/target survival and report exactly which factors changed. A small new user-run simulation only if necessary and costed/approved.
- Keep expensive simulation variants stored; draw compatible variants on the fly and realize cheap counting noise independently. If the library can support 6–8 compatible views, allow a versioned sampling experiment that draws four without unintended duplicates, balancing teacher/student optics and defocus sign. Keep archived four-view recipe for parity. Do not manufacture additional independent families by counting views, depths or noise replicas.
- Use common eligible geometry/support for registered patch matching, exclude direct beam and invalid edges. A changed angle can alter the usable mask and overlap; do not force invalid patches to match. Known coordinate shifts or rotations require mapping to common q coordinates with interpolation and validity masks, never blind same-index invariance. Do not use crop/flip/resize just because natural-image DINO uses them. Retain geometric equivariance checks as diagnostics. Avoid target information in selecting SSL-positive views beyond simulation metadata and unlabeled input.

### 8.2. Baseline objective and audit

Write the actual loss from the code, not a generic DINO pseudocode implementation. Start from the verified global DINO cross-view CE and KoLeo (with current distinct sample policy), plus iBOT masked-patch loss where enabled. Distinguish projection heads, prototypes, EMA schedule, teacher/student temperatures, Sinkhorn/centering, normalization, mask ratio, accumulation/precision, LR/WD and optimizer parameter groups. Check that teacher does not receive gradients, EMA happens only after real optimizer updates and frozen parameters do not change. Use parity with the existing V2 loss when new weights are zero; explicitly test the zero-weight path and avoid executing extra stochastic branches that change baseline RNG. Check finite losses, gradients, no collapse, parameter counts, memory/time, patch-level metrics and checkpoint reload. Do not reimplement DINO from scratch.

**Before changing the SSL recipe, audit the actual trainable route and positive-pair semantics.** Make a small table of actual teacher/student slot order, masked/unmasked inputs, loss-bearing tensor (CLS/patch and layer), which two slots share the same image/noise realization, teacher and student head initialization, stop-gradient, and per-loss gradient paths. Validate that registered full-frame physical views are not passed through an implicit random crop, resize, flip or differing reciprocal-pixel calibration; all local correspondences must use the coordinate transforms actually applied. Distinguish same-view iBOT (masked student versus unmasked teacher for that view) from cross-view local consistency (student and teacher in different optics). Do not label one as the other. Inspect V2 parameter counts and gradient norms along the paths to the early features consumed by the head. Compare them to the registered optimizer groups. Treat an intentional freeze as part of the baseline. If V3 accidentally omits an expected trainable parameter, repair V3 and re-establish parity before comparing new losses.

For any new data requirement, factorize the physical sampling design: first isolate same-atomic-field optics with paired identical logical exposures and independent counted noise. A second registered contrast may introduce correlated thermal fields while holding optics design fixed. A pure noise control must use the same nominal source pattern, dose schedule and number of forward passes. If the archive only permits optics + thermal changes together, state that the contrast tests that compound augmentation, not a pure optical effect. Match effective detector masks and restrict local losses to common calibrated support. Do not choose positives by whether A7 agrees; A7 may be used offline to audit the physics, not as a criterion in label-free training.

### 8.3. Signal-aware registered patch learning (label-free)

Hypothesis: most eligible patches contain little useful scattering signal, so a uniform local objective can emphasize background/coordinate shortcuts rather than Bragg geometry. Test this hypothesis with actual weight distributions and feature diagnostics. Build a **label-free** weight map from linear `dataMeas` and known acquisition metadata/geometry (optionally the matching vacuum `dataProbe` if already available at inference; if used, label the variant). No `dataPots`, reference coordinates, A7 strengths, family labels, or holdout statistics may enter SSL loss, weighting or training-time sampling. Identity metadata may define positive views and prevent false negative comparisons, as in the current sampler; it is not a crystallographic supervision target.

For an eligible patch j, compute a robust local scattering score `s_j` from training inputs only. Candidate starting procedure: remove/cap the transmitted beam, estimate local annular or robust background, use background-subtracted positive local signal or contrast/SNR aggregated over each patch, and robustly normalize by a train-only scale or per-frame quantile. Use clean/high-SNR teacher views or average/robust agreement across registered views if available, detach weights and avoid giving disproportionate weight to a rare Poisson fluctuation. Use a bounded mapping such as:

```
s_j = robust_nonnegative_scattering_score(dataMeas, patch, valid_mask)
w_j = clip(w_floor + (s_j / (s_scale + eps))**gamma, w_floor, w_cap)
```

Start with gamma 0.5, positive floor and modest cap (e.g. 0.25 to 4 after normalization); make these explicit provisional values, inspect train-only distributions and set them before the run. Normalize over eligible patches per image/pair to keep effective loss scale and prevent thicker/brighter specimens dominating. No eligible patches -> skip the term and log; all-zero signal -> uniform eligible weighting, not NaN. Keep a nonzero background/weak-region weight. Freeze all choices and compare uniform vs signal-weighted, with identical masks initially. If a later signal-aware mask sampler is justified, test it separately while matching masked fraction and random seed; do not conflate weighting and sampling.

For a registered pair, use the two coordinate cross-entropies in `physical_transfer_train.coordinate_loss`: position retrieval within an image and specimen retrieval at a shared coordinate. V2 averages each over all eligible query tokens in the batch. Preserve the masks, negative sets and that reduction. In particular, map weights in the same order as each query tensor: the within-image branch indexes by `eligible` and the across-specimen branch by `eligible.T`.

For sample $b$, let $n_b$ be its eligible-token count. Scale its detached weights to have mean one over those tokens, using unit weights for a zero-signal sample. Express the two unreduced cross-entropies in the same $(b,j)$ order and set $\ell_{bj}$ to their mean. The matched weighted objective is

$$L_{phys}=\frac{\sum_b\sum_{j\in\Omega_b} w_{bj}\ell_{bj}}{\sum_b n_b}.$$

Skip this term with a logged reason when the entire batch has zero eligible tokens. Verify uniform-weight loss and gradient parity against V2 on a fixture with **unequal** eligible counts per image. Averaging the per-image losses equally would change the baseline reduction. Evaluate aligned and shuffled retrieval, geometric equivariance and discrimination between different families at the same detector coordinate. Report direct-beam leakage, patch-weight concentration and gradients at block 2. Keep any change to iBOT masking, sampling or negative selection in its own experiment.

**Prevent an intensity shortcut and false negative pairs.** Prefer symmetric or teacher-derived detached weights computed from exposure-normalized linear counts (with background/direct-beam handling) before log/power-law encoder preprocessing. Check that low-dose views are not assigned lower weight solely because their total electron counts are lower. Do not use the student prediction to choose its own easy patches. Compare same-field teacher/student and independently counted copies under the same weight-construction rule. Log fraction of total weight in the direct-beam neighborhood, top 1% of patches and low-signal regions, per-image effective sample size `(sum w)^2/sum(w^2)`, and per-condition weight distributions. Cap concentration before the run. For cross-specimen negatives, exclude all known same-family/relative or otherwise equivalent geometry when appropriate; define the mask in advance and preserve the original baseline negative policy for the matched baseline experiment. A new false-negative policy is its own ablation, not a hidden change to E4. If few valid negatives remain, use a separately registered noncontrastive same-coordinate consistency term or increase legitimate family diversity, not arbitrary negatives. Evaluate whether informative-patch similarity increases across optics without collapsing differences between distinct lattices.

### 8.4. Gram anchoring for dense features

Hypothesis: continued global SSL may damage useful spatial relationships. DINOv3 uses Gram anchoring to limit dense-feature degradation. Implement a small candidate adaptation, not a wholesale claim of reproducing the original multi-resolution recipe.

- Use a separate frozen, eval-mode Gram anchor initialized from the exact original DINOv3 weights (or a predeclared archived useful encoder as an independent later ablation), never the online EMA teacher. Audit no gradients, no optimizer inclusion and no updates. Keep the anchor independent of labels and holdouts. Initially use identical registered, unmasked inputs and preprocessing for student and anchor, same grid/patch ordering, no interpolation. Select block 2 first since H0 reads it; a final-layer or multi-layer anchor is a separate option justified by diagnostics. Normalize feature vectors in float32 along channels, remove CLS/storage tokens, and select valid patches. Denote normalized patch matrix Z (N×D). Use patch-to-patch similarity, **not** a channel Gram matrix.

$$G=ZZ^T,\qquad L_{Gram}=\frac{1}{N_{valid}^2}\left\|G_{student}-\operatorname{stopgrad}(G_{anchor})\right\|_F^2.$$

Normalize per sample and average valid samples. Handle N=0/1 explicitly; zero/identical feature fixtures and orthogonal feature-basis rotation should behave as expected. Record inclusion/exclusion of diagonal and any treatment of negative similarities. For the initial experiment use full signed similarities and uniform valid pair weighting; if the original implementation differs, document as our variant. A signal-aware pair-weighted Gram loss may be investigated only after the unweighted Gram ablation, with pair weights `w_i*w_j` and appropriate normalization. Ensure memory is bounded (subsample or chunk valid patches deterministically if necessary, preserve paired sampling). Anchor weight selection based on training loss/gradient scale and a small predeclared pilot grid if needed; do not assume the original paper's weight is optimal here. Test zero-weight equivalence and monitor Gram loss, local feature variance/rank, relative feature drift and downstream scores. An overly strong anchor can prevent beneficial domain adaptation; report this tradeoff.

### 8.5. Candidate objective and controlled experiments (Stage 4A)

The conceptual objective is:

$$L=L_{DINO}+\lambda_K L_{KoLeo}+\lambda_P L_{iBOT}+\lambda_{phys} L_{phys}+\lambda_G L_{Gram}.$$

Use actual V2 coefficients and semantics for baseline terms, not invented defaults; in the new experiment change only the term under test. The existing early-layer coordinate objective and signal-weighted version are **one** local term, not duplicate losses. Do not change data, trainable blocks, preprocessing, batch size, optimizer, schedule and objective simultaneously. If selecting the baseline local term based on Stage 1 evidence, freeze its exact identity before planning comparisons.

Construct `run_matrix.csv` with a budgeted version of the following. Each new arm starts from original pinned weights unless labeled a separate continued-training experiment. Reuse archives only with exact training identity, including view sampler, RNG, schedule horizon, loss, trainable params, checkpoints and fit protocol. When an archived run is not a match, train its control alongside the new arm rather than comparing confounded results.

| ID | Views | Objective | Purpose |
|---|---|---|---|
| E0 | none | frozen original | same pretrained baseline |
| E1 | Poisson | matched current objective | adaptation/noise control |
| E2 | physical | matched current objective | physical baseline |
| E3 | physical | E2 + Gram | isolate Gram |
| E4 | physical | E2 with signal-weighted local term | isolate weighting |
| E5 | physical | E2 with signal-weighted local + Gram | interaction (only if justified) |
| E6 | Poisson | exact selected improved recipe | determine whether optics adds value beyond loss changes |
| E7 | physical | exact selected objective, alternative ExPLoRA config | isolate parameter adaptation (Stage 4B) |

If the selected baseline is global+iBOT without early local term, include a uniform-local arm before weighting and preserve the older early-local recipe as control. Include additional iBOT-only weighting or Gram/physical alternatives only if a concrete diagnostic justifies them; mark deferred rows. Do not treat E3–E5 as evidence for augmentation benefit until matched Poisson E6 exists.

Initial budget: 21 training families; 500 optimizer updates; paired seeds 0 and 1; milestones 0/250/500. Retain actual V2 batch size (historically 32 with tail) if memory allows; if change is needed, use consistent accumulation/effective batch and rerun affected controls. Construct a 500-update schedule from initialization, log actual schedules. Compare within the same horizon. Fit H0 and the locked H* from scratch on the same labeled set at each registered milestone, use common heads where exact identity permits. A distinct strength head H_I (Section 7.3) is fitted only in a separately approved, budgeted and matched comparison; it never replaces H* as the primary readout (Section 7.4). Use the next paragraph to choose one new arm and its controls. Budget remaining GPU time from their measured rates. Start any separately registered 2,000-update cosine schedule from the shared initialization (checkpoints 250/500/1,000/2,000) only when short-run evidence supports or when uncertainty makes a duration test essential. The 500th step of a 2,000-update cosine schedule is not identical to a complete 500-update schedule. Record both fixed-horizon and within-trajectory contrasts. Add a third paired seed (or more if feasible) for the shortlisted matched recipe before independent evaluation. If preliminary paired results are noisy, report inconclusive; don't search for lucky seeds.

**Minimum useful training matrix and stop rule.** Do not initially launch E3–E7 together. First perform only the smallest decisive comparison justified by Stages 1–3: reuse E0–E2 when exact identities match, and add either E3 (if dense geometry degradation is supported) or E4 (if low-signal weighting/coordinate shortcut is supported), both paired seeds. If the available baseline is not an exact match, run its paired control in the same job. Use a user-job preflight of real data for gradient/weight sanity and measured wall-time, then run the planned matched arms; no standalone agent-driven smoke. If a short trajectory offers no gain, assess whether the confidence interval excludes the meaningful target, whether the loss actually reached the intended layer, and whether the horizon is adequate before deciding to stop or extend. Do not automatically test every objective, architecture and block combination. If either new objective improves the registered outcome with acceptable guards, test the other in a separate session only if it answers a distinct question; test E5 only if individual results justify interaction. Run the exact improved Poisson E6 before attributing a gain to physical augmentation. Keep the original comparison as a fixed baseline, rather than replacing it with whichever development arm looks weakest.

Before any new objective job, freeze the baseline coefficients, optimizer, normalization, schedule and deterministic training-only rule for calibrating any new coefficient. Save the realized coefficient and parent plan digest in a calibration record after preflight and before the first training update. Use the same calibrated coefficient for matched arms and on resume. For new terms start from the training-only gradient/loss scale at the shared early block: choose one bounded coefficient from a tiny predeclared candidate range such that the new term has a non-negligible but not dominant gradient contribution. Save the method and actual ratios from allocated-node preflight. This is calibration on training, not selection from development scores. If the coefficient or optimizer is changed after failure, start a new protocol identity and compare to the matched original controls. Do not automatically tune weights on the seven development families repeatedly. Keep the full signed Gram variant and signal weighting as clearly named adaptations; neither is claimed to be the exact published DINOv3 objective.

### 8.6. ExPLoRA configuration audit and adaptation ablations (Stage 4B)

Audit the current actual LoRA rank, alpha, dropout, target projections (attention/MLP as applicable), full blocks, patch embed, positional embeddings/RoPE, normalization, heads, optimizer parameter groups and EMA treatment. Save parameter names, counts, bytes and gradient coverage by block/module. Distinguish raw block-2 tokens from the normalized features consumed by H0. Later transformer blocks cannot alter the earlier raw activation. Early LoRA, trainable tokens and upstream norms can, and the trainable final LayerNorm used by `get_intermediate_layers(norm=True)` can change the normalized readout even with identical raw tokens. ExPLoRA is not simply ordinary full tuning. Do not use a different full-block/LoRA learning rate without a documented matched policy.

Use the selected Stage 4A objective and physical sampling. Keep the H0 and H* architectures and fitting protocols locked, then fit each head on each frozen milestone encoder. Reuse weights only for an identical verified fit. Compare a small set such as:

| Candidate | Fully trainable blocks (zero-based illustrative 12-block ViT) | Other eligible projections |
|---|---|---|
| X0 | actual V2 configuration | actual V2 LoRA, baseline |
| X1 | none | LoRA-only |
| X2 | 11 | LoRA in other eligible blocks |
| X3 | 0 and 11 | LoRA elsewhere |
| X4 | 0 and 1 (or 1 and 2 if Stage 2 supports it) | LoRA elsewhere |
| X5 | all blocks (optional resource-bounded diagnostic) | no LoRA needed |

Confirm actual number of blocks; skip duplicate identities. Do not put LoRA and fully trained base weights on the same module accidentally. Keep patch embedding frozen initially; consider a separately identified adapter/patch-embedding ablation only if Stage 2 reveals severe input-domain limitations. Compare equal SSL updates, seeds and data exposure; also report trainable parameter count and GPU-hours (full tuning is not parameter-matched). Use identical loss and paired view/noise choices for all. Select at most two plausible new configurations in the first user job based on measured early-layer diagnostics, then add the matched Poisson arm for the selected final configuration. No claims about superiority of physical views without this final same-config control. Check frozen tensors, gradient reachability, adapter merge equivalence where applicable, EMA correctness and zero-change step-0 outputs. If memory exceeds the available A100, save preflight evidence and propose a matched smaller batch/accumulation configuration, not silent arm-specific changes.

### 8.7. Scale by training exposure, not just optimizer updates (Stage 4C)

The historical 63-family cohort performed worse at fixed 2,000 updates; this does not prove data diversity is harmful. Compare fixed-compute and approximately fixed per-family exposure. Keep supervised head labels at 1,575 initially. Use actual examples per update, number of unique logical exposures, coverage of views/orientations/depths per family, tail handling and repeated draws to calculate effective epochs and visits. Under equal batch size and uniform family sampling, 63 families require approximately 3× the updates of 21 families for similar visits/family (2,000 vs ~6,000), but derive the actual ratio from the manifest/sampler, and price before launching. A 63-family 2,000-update matched-budget row can reuse V2 if exact identity; fixed-coverage and fixed-horizon controls should be distinguished. Separate duration and diversity by appropriate 21-family longer-run controls. Preserve training family subset relations and the held-out groups. If compute is limited, prioritize a matched 21 vs 63 comparison at similar coverage for the final candidate and corresponding control rather than running every full factorial row. Keep orientation-pool comparison separate and versioned, since orientations change reciprocal geometry.

Store expensive optics/thermal fields as a reusable archive and noise on the fly, as before. Do not generate massive new data until the recipe shows meaningful improvement and a scale study justifies the investment. If new view diversity is introduced, report physical/Poisson matched data budgets and distinguish more independent structures from more views per structure.

### 8.8. Stage 4 experimental gate and monitoring

Before launching any new training, write `decision_protocol.json`. Use the Stage 1–3 diagnostic evidence to propose thresholds and a feasible operating point; do not retrofit them to the new runs. Suggested starting thresholds for Iman's approval (planning values, not scientifically established constants):

- **Primary:** Name one primary readout in the lock (H* selected on original DINO in Stage 3, or H0 if retained). A distinct strength head H_I, if Stage 3 establishes one, is a secondary, predeclared readout and never the primary. Compare every encoder with that same fitting protocol. Report H0 separately when H* differs. Use IR-AP at 2 px on the physical challenge with fixed condition weights, the locked reference-weighting estimand, and paired difference vs original; planning meaningful gain +0.010 absolute IR-AP. Also require a positive gain in intensity-weighted recall at a feasible development-locked precision target/operating point (planning +0.03 absolute weighted recall); report uncertainty. Use physical minus matched Poisson as the subsequent contrast in the decision hierarchy below. Require consistent positive gain and an interval above zero before attributing benefit to physical augmentation. Do not substitute a different winner metric later. If the practical significance thresholds require different values based on prior evidence, document rationale and approval before runs.
- **Guards:** conventional AP and weak-ref recall should not degrade beyond prespecified margins (planning −0.010 AP and −0.03 absolute weakest-group recall; include interval/uncertainty). Report precision and FP/frame and strong-spot coverage, so trivial overprediction cannot pass. No material increase in localization error at matched coverage; choose a meaningful reciprocal error tolerance from calibration and downstream requirements. Report clean/nominal degradation as a separate guard. Treat calibrated 0.05 Å⁻¹ results as a registered secondary endpoint under the default hierarchy. A_int and absolute peak-strength error are required for valid strength-head (H_I) comparisons, not assumed available for H0 or a centre-only H*. Track whether only the head (not SSL) improves.
- **Statistical evidence:** paired seed differences, whole-family bootstrap intervals, no frame-level independent inference. At least three matched seeds for shortlisted confirmatory comparison when feasible. Report sample size, number of independent families, achievable precision and if an effect is too small to resolve. Seven families are exploratory. If confidence interval crosses both zero and meaningful target, mark inconclusive. A narrow interval below the meaningful threshold supports no meaningful gain for the tested recipe. Do not declare equivalence from a nonsignificant p-value.
- If an arm fails a scientific criterion, preserve the run; diagnose rather than retrying until success. If a required control fails engineering checks, mark results invalid/pending and repair with a versioned replay. If none improves, keep original DINO (or a demonstrated noise-only recipe) as the scientifically justified baseline and explicitly explain remaining limits. Stage 5 may still evaluate a predeclared bounded negative result if Iman approves, rather than claim success.

**Default decision hierarchy to lock before new training (unless Iman explicitly approves a change):** (1) engineering validity and content controls; (2) primary physical-vs-original IR-AP effect of at least +0.010 absolute with positive paired seed differences and a paired interval above zero on open development to justify advancing a candidate; (3) guard checks and the registered intensity-recall gain at the prelocked operating point (planning threshold +0.03 absolute); (4) a separate physical-vs-matched-Poisson contrast with consistent positive seed differences and an interval above zero to support the additional value of physical views. Only a locked independent test can confirm these exploratory outcomes. This is a hierarchical decision rule, not an instruction to select the most favorable endpoint. If the seven-family interval is wide and a physically useful effect cannot be ruled out, mark inconclusive and propose at most one costed next comparison. If the interval lies entirely below the practical target, label it `NO_MEANINGFUL_GAIN` for that specific protocol; if it includes the target, do not claim such a bound. A gain over original with no gain over Poisson supports adaptation but not the added value of physical views. A better H* compared to H0 on the same encoder supports readout improvement, not SSL. Predeclare whether the same threshold applies at independent confirmation; never move it after seeing fresh data.

Log per optimizer update: DINO, KoLeo, iBOT, uniform/weighted local, Gram and total loss as applicable; component scales/gradient summaries, teacher entropy/prototype usage, feature collapse diagnostics, valid patch counts/weight percentiles, learning rate, WD, EMA, effective batch/tail, IDs/dose/slot digest, throughput/data wait/peak memory. At milestones log local/CLS feature drift, patch retrieval, equivariance, Gram similarity, H0/H* training curves, all downstream metrics and fixed example overlays. Compare learned weights vs pretraining by layer. Save recovery checkpoint including student, EMA, projection heads, frozen anchor identity, optimizer/scaler, schedule index, sampler state, RNG, step/epoch, exact hashes and update logs. Integrated user-job preflight verifies zero-loss ablations, expected gradient/frozen tensors, finite Sinkhorn/Gram/weight math, measured memory and deterministic resume on tiny allocated-node examples; no separate agent GPU smoke. Save failed/resumed runs and independently reconstruct scientific contrasts from canonical evidence.

**V3-04A:** objective parity, math/gradient/EMA checks, matched run outputs verified, explicit ablation conclusions. **V3-04B:** trainable-block configurations verified and matched readout results analyzed. **V3-04C:** budgeted duration/cohort comparison and final matching Poisson control verified, or deferred with justified rationale. **V3-04D:** a frozen selected candidate (or honest no-gain/inconclusive result) with exact identity, threshold, metric decision rule, data lineage and head fits ready for Stage 5. The agent must stop between substage jobs and let Iman run and return evidence.

---

## 9. Stage 5 — Independent validation, physical relevance and final assessment notebook

> **Reserved under V3.7.** See the [independent confirmation brief](DINO_Independent_Confirmation_Proposal.md) if Iman requests a separate study of the current result on unseen materials. No validation or test access is authorized.

**Prerequisite:** Stage 4 selection record (or explicit approval to confirm a bounded negative result). Do not access the reserved families before freezing the experimental protocol. Work in two or more sessions if needed: 5A fresh validation; 5B final test and experimental assessment; 5C final reporting/replay. Iman submits the jobs, returns results and explicitly continues between steps.

### 9.1. Selection lock and independent evaluation

Before opening fresh validation, write a content-hashed `validation_lock.json` specifying source, config, data manifest, exact encoder checkpoints and heads (H0, H* and, if separately approved, H_I, with their distinct Stage 3 selection records), seeds, architecture, preprocessing, candidate extraction, geometry, matching rules, thresholds, metric definitions, aggregation and bootstrap, condition weights, contrast directions and practical significance/guard margins. Record decisions from open development, including which experiments failed. No model choices from fresh test data. Freeze head weights trained only on authorized labeled training families. If fresh validation is used to choose among a small predeclared set, state that it is model-selection data, report all candidates, and reserve the final test for confirmation. If the protocol is changed after fresh validation, record a new version, the reason and that the validation is no longer independent for the new version.

Evaluate original DINO, the chosen physical SSL recipe and the otherwise identical Poisson-only recipe, plus the selected classical/image control if feasible, on the **same** fresh validation families (historically 14) and fixed clean, counted and physical-challenge regimes. Use identical reference masks, calibrations, paired input noise draws and family groupings across models. Verify that no family relative or view has appeared in any training/selection process, including older 17_DINOexplora training. If the planned challenge cannot be generated with the available archive, price a bounded, user-run generation job, freeze its field/optics/angle/dose design before reading any results and use all matched arms. Explicitly distinguish unseen optical combinations from optical roles seen during SSL. Include at least one genuinely held-out optical setting or combination, selected in advance, if feasible; the earlier V2 physical challenge alone should not automatically be described as unseen optics.

Review validation results and either advance, retain original/noise-only, or conclude inconclusive. Lock final-test protocol and only then materialize/open the 28 reserved test families (verify actual current counts). The test is one locked evaluation, not an iterative tuning set. Report failures with equal visibility to successes. Do not promote a model simply because one of several metrics improves. Apply the registered gate and guards, report all predeclared contrasts, family/seed uncertainty and missing evidence. Maintain separate records of engineering success, scientific effect and practical usefulness. An underpowered result is inconclusive, not proof that physical augmentation cannot help.

### 9.2. Crystallographic relevance and experimental data

For simulated cases with adequate reference lattice information, evaluate whether recovered centers improve reciprocal-lattice geometry rather than only detection counts. Use a documented robust fitting/indexing procedure (e.g., py4DSTEM-based lattice fitting with consistent parameters), identify non-collinear reflections and assignment ambiguities, and report lattice-fit success rate as well as errors in reciprocal-vector lengths, directions, orientation (where identifiable, accounting for symmetry), and strain. A fit using ground-truth reflection identities is an **oracle-assisted geometry diagnostic**, distinct from a blind indexing/strain pipeline. Do not imply that successful matched-point regression demonstrates deployable orientation indexing. For strain, use a genuine unstrained/reference lattice and known simulated deformation or calibrated experimental reference; do not invent ground-truth strain for an unstrained fixed-pattern library. If a controlled strain benchmark is needed, propose a small independently locked simulation of held-out structures at known strains with corresponding reference orientation. Evaluate predicted real-space strain tensor or principal strains with correct reciprocal-to-real-space transform and report failure cases as well as conditional MAE. Keep this optional bounded extension separate from the core SSL endpoint.

Where experimental data and calibration are genuinely available, include a small blind demonstration under different doses/optics with independently supported lattice/spot reference (manual expert annotations, high-SNR acquisition, validated indexing or known sample), and paired baseline comparisons. Apply no test-time adaptation using those labels. Distinguish qualitative experimental overlays from quantitative ground-truth performance. Report uncertainty, calibration and unknown thickness/orientation. If no suitable experimental data are available, mark the experimental validation `PENDING` and provide an exact input contract and command for later use; do not fabricate results. Experimental confirmation is required before broad claims of experimental usefulness, not a prerequisite for publishing a truthful simulated result.

### 9.3. Final notebook operator experience

The primary deliverable is:

```
notebooks/v3/DINOv3_V3_Intensity_Aware_SSL_Assessment.ipynb
```

Create it incrementally from Stage 1. It must be a real, runnable Jupyter notebook with Markdown explanations, parameter cell, plots, tabular outputs, scientific decisions and links/paths to evidence. Use the same package functions as the CLI and Slurm jobs. Do not write the whole pipeline as hundreds of lines of duplicated notebook-only code. Optional stage-specific thin notebooks may assist review, but the master notebook must provide a coherent unified account and runnable entry points to each implemented stage.

At the top of the notebook, include a clear quick-start guide with exact commands, environment, input paths, stage selection, expected runtime/resource estimate, output path, and a warning never to execute compute cells on a login node. Use three explicit modes (names may vary, but semantics must match):

- `replay` (safe default): read previously saved verified/identified run evidence and render plots without loading GPU weights, launching jobs, modifying snapshots or rerunning training. Missing data should be displayed as pending/unavailable, not silently computed. Support switching run ID/arm/milestone and viewing a unified stage report. Show provenance and whether evidence is verified.
- `run_stage`: on an allocated compute node, select a single registered stage/substage/run matrix; integrated preflight then actual computation, save checkpoints/evidence, and render outputs as they become available. Require explicit stage/run selection and node/GPU checks. Never launch all historical stages through an unguarded Run All. Default parameters should run only the currently approved next stage and never open holdouts without a valid lock.
- `live_ssl`: on Iman's allocated GPU, train or resume a locked Stage 4 recipe and show actual milestone metrics and overlays in the notebook. At step 0 show original DINO. At registered milestones evaluate the exact EMA backbone with fresh matched head fits. Save evidence before displaying it so an interruption does not lose results. Provide controls for arm, seed, horizon, checkpoint interval, readout, replay and selected fixed examples. Avoid a long wait for all runs before seeing useful plots; display progress from actual saved records, not fabricated estimates. A Slurm alternative should execute the same trainer and save an executed notebook with all final outputs. Do not require notebook-interactive use to obtain reproducible results.

### 9.4. Notebook sections and visualization requirements

Use readable Markdown and clear plots; include actual axes, units, sample counts, conditions and legend. Arrange the master notebook in this order, keeping earlier stages collapsed or summarized through replay where useful:

1. **Executive scientific question and current decision.** Which stage is verified/pending, what conventional metrics previously said, and what the new intensity-aware evidence says. Summary table for original/physical/Poisson with paired differences and uncertainty, not a misleading leaderboard across incomparable protocols.
2. **Data and experimental provenance.** Material-family coverage and split table; physical quartet examples (four measured patterns, teacher vs student slots, same-field vs changed-field identifiers and actual optic/dose settings), labels and reciprocal calibration, distribution of `I_ref`, representative patterns at 1/2/4 mrad, thickness/dose. Clearly distinguish measured images, vacuum probes, ground truth and predictions.
3. **Metric sanity and historical parity.** Hand-calculated fixtures, exact reference matching, weighted recall, IR-AP, paper accuracy when valid, count AP and tolerance comparisons. Show how prioritizing strong vs weak reflections can reverse a ranking (explicitly label the synthetic fixture).
4. **Retrospective results.** Checkpoint traces and comparative count/weighted performance, paired seed/family intervals, intensity-decile curves, strongest-K recall, conditional error/coverage, PR tradeoffs, stage-specific physical challenge panels, and the historical vs revised conclusion.
5. **Failure analysis.** Aligned TP/FP/FN overlays with strong/weak reference information, local visibility and overlap, pre/post-NMS, patch-grid and translation tests, template and content controls, weighted failure categories and bottleneck table. Report all denominator/mask rules.
6. **Readout study.** Head architecture schematic and parameter counts (active and total for H3c), identical-fit curves, the shared-task gradient audit, baseline and new heads, the registered paired contrasts (H3c vs H0, H3 vs H3c on integer-anchor and refined coordinates, H3m vs H3), target collision and decoded-coordinate coverage audits, the separate H* and H_I selections, predicted confidence vs predicted strength clearly separate, subpixel localization and peak-strength calibration, A_int components and count/strength metrics. Demonstrate what came from changing the head vs changing the frozen encoder.
7. **SSL training and ablation.** Four-view registered examples, teacher/student diagram and loss formula, signal/valid patch masks and normalized weights, Gram matrices and similarity drift, DINO/iBOT/KoLeo/local/Gram loss curves, entropy/prototype use, per-block gradient/trainable counts, local/CLS feature diagnostics, learning rate and timing. Plot development IR-AP, R_I, AP, localization and weak-ref recall vs update; compare paired arms and seeds. Show the same diffraction frames and TP/FP/FN overlays at step 0 and subsequent checkpoints. Avoid claiming improving SSL solely from decreasing loss.
8. **Scale and resource use.** Family counts vs effective sample exposure, duration/compute tradeoffs, GPU-hours, storage, loader wait and peak memory; separate equal-budget and equal-exposure comparisons.
9. **Locked validation/test and scientific usefulness.** Separate open development, fresh validation and locked test tables, paired confidence intervals, metrics by optical condition/angle/thickness/dose, lattice/strain and experimental results if available; state selection identities and independence. If the gate is not met, show this openly and explain what the actual evidence supports.
10. **Conclusions and next action.** A short plain-language answer to each of the five scientific questions in Section 1, exact numbers with uncertainty and limitations, the justified encoder/readout baseline for the downstream generative project, what remains untested, and precise commands to reproduce or resume. Do not automatically propose more training if evidence does not warrant it.

Keep a fixed panel manifest (chosen on training/open development by metadata or keyed seed) for longitudinal comparisons; choose independent evaluation panels before predictions where possible. Additional high-error/interesting cases must be labeled as diagnostic selections. Use consistent intensity transforms, plot scales, physical coordinates and overlays across matched examples. Export PNG/PDF or SVG figures plus small CSV summaries and raw machine-readable evidence. Don't make the notebook unusably large with hundreds of embedded images; render selected panels inline and link to full saved sets. Every figure must be reproducible from the job artifact or a named input and include the run/protocol identity in metadata or captions.

### 9.5. Final verification and acceptance

Provide a standalone independent checker for each stage, executed as `python -I` using the pinned environment and without importing the production `dinoexplora_pilot` metric/trainer modules. The checker should consume saved artifacts and:

- verify checksums, paths, job status, completeness, exact run identities, family disjointness and label/geometry provenance;
- reproduce hand-calculated metric fixtures and sampled/matched score sums independently;
- reconstruct ordinary AP, IR-AP, R_I, A_int where valid, localization and paired family bootstrap contrasts with tie handling and correct units/denominators;
- verify selected encoder/head hashes, seed pairing, fit budgets, milestone counts, recovery and stage/selection locks; ensure holdouts are not part of fitting and that displayed figures/tables refer to exact current job evidence;
- check notebook JSON validity and error-free executed cells, while recognizing that expected pending/unavailable states are not notebook errors.

In 1A the launcher runs scoring once, renders an executed notebook from those artifacts in replay mode, and runs the independent checker on the saved evidence. Save its exit status and log. Failure in any phase must propagate to Slurm. Keep the Slurm log parent available before submission. Include resource-intensive independent reconstruction in the user-run allocation. Agent verifies small summaries and evidence afterwards. Snapshot each verified result into a read-only `verified_job<id>/` with the checker source/log and hashes. Do not mark unexecuted checks PASS; explicitly distinguish prepared code, completed user execution and verified evidence.

**V3-05A:** protocol lock and fresh-validation results checked, independent holdouts confirmed. **V3-05B:** final-test lock and complete paired evaluation verified, with scientific gate outcome and optional experimental/strain statuses. **V3-05C:** master notebook runs in replay mode without GPU or data modification and user-run stage/live mode works on the designated allocation; executed outputs and final report are saved. If an important GPU or experimental check was not run, keep it PENDING and provide the exact next step instead of claiming all requirements passed.

---

## 10. Instructions for your response at the end of every coding session

**Design-only sessions.** Report the proposal files, sources checked, unresolved assumptions, cost range and decision needed from Iman. Omit launch commands and job-output instructions. The execution checklist below applies to separately approved implementation and verification sessions.

Do not give me pages of generic explanations. Save technical details in the code, notebook and `V3_STAGE_STATUS.md`. Your handoff should be compact, specific and consistent with earlier project sessions:

1. **Current stage / scope:** what you implemented or verified; explicitly state that later stages were not started.
2. **Changed files:** especially notebook path, config, launcher, modules and verification script.
3. **Next command:** one copy-paste-ready `sbatch ...` command (or appropriate CPU command if no allocated job is necessary), with the working directory, node requirements and measured/estimated wall time and GPU-hours. Do not submit it yourself. Include a resume command only when applicable.
4. **Expected evidence:** exact `reports/v3/stage_XX/job_<id>/` path, executed notebook name, logs and main result files; tell me whether returning the job ID alone is sufficient. Save results so you can read them directly in the next session.
5. **Checks:** what was actually checked locally (if anything); what is pending until my job; known blockers or assumptions. Do not claim a real-data/GPU run passed before it happened.
6. **Decision:** after my run, reconstruct and explain the scientific result in plain language with numbers, per-seed/family contrasts and limitations. Give me the next proposed stage only after the current evidence is verified. Wait for my `continue` before implementing it.

If a critical choice must be made, prefer the simplest defensible option already consistent with the project; record it, and ask me only when it materially changes scientific scope, compute budget, split/holdout integrity or the command I must run. Never force me to repeatedly supply information already saved in the repository. If the context is getting large, update the status and session prompt and stop at the stage boundary; do not truncate the implementation or lose the plan.

## 11. Immediate task — design one probe input comparison for IMG

**V3.7 · December 18, 2026.** Read the [session index](README.md), [status](../V3_STAGE_STATUS.md) and [Stage 3D proposal instructions](V3_7_Probe_Conditioned_IMG_Design.md). Job 63454506, sealed by resume 63459764, is verified. Keep the 3B and 3C-1 decisions and the replay findings intact.

1. Preserve the current worktree. Use source code, existing reports and permitted metadata to plan a comparison of IMG, IMG-Fixed, IMG-Angle and IMG-Matched. Specify how to check probe availability and distinguish true within-angle information from generic filtering and disk size.
2. Define reuse and stopping rules before new outcomes. Include matched FP budgets, equal candidate counts, intensity-weighted and weak-peak performance, safeguards, cost and independent verification. Use the smallest design supported by the proposed input checks.
3. Write `reports/v3/stage_03d/proposal_r1/` and update the status. Stop for Iman's review. No experiment code, freeze, command, job, new SSL, 3C-2 or Stage 4–5 access.

### 11 (V3.6, historical). Close the tested SSL question and design one CPU replay

**V3.6 · December 18, 2026.** Read the [current session index](README.md), [status](../V3_STAGE_STATUS.md), [decision record](V3_6_DINO_Decision_and_Bragg_Detection_Plan.md) and [replay proposal](Stage_3C_Weak_Peak_Replay_Proposal.md). Check the live worktree first. The latest reviewed evidence is the verified snapshot of job 63426720, committed in `359a7d2`.

1. Answer whether physical SSL beats original DINO, whether it beats matched Poisson pretraining, and whether adding original DINO helps IMG. Separate Stage 3B from Stage 3C-1. Explain the +0.010 planning effect and what the intervals bound.
2. Prepare the written r3 design and input inventory in `reports/v3/stage_03c/proposal_r3/`. Account for 24 image/hybrid and 20 direct DINO partitions. Cost one CPU replay and stop. Do not require a new job to give the answer in step 1.
3. Only after Iman approves that scope, freeze r3, prepare the replay and hand off one CPU command. Iman runs it. If an r3 job ID is supplied, follow [replay verification](v3_stage03c_replay_verify_session_prompt.md) and close the assessment.
4. Name at most one [practical next experiment](Bragg_Detection_Alternatives.md) supported by the errors, or keep IMG. Do not implement the alternative in this session.

The V3.5 design and result remain sealed. No further hybrid training, 3C-2, new SSL, Stage 4 or Stage 5 is included. Preserve the historical evidence and stop at each applicable boundary.

### 11 (V3.5, historical). Stage 3C-1 + 3C-M (December 17, 2026)

Follow `prompts/V3_5_Stage_3C1_Hybrid_IMG_DINO_Mechanism_Approved_Amendment.md` (sha256 `3765b70a531bc664b152cdda5e8e16550a20559de7f2aacad2ea5af0a3a1c2ac`) and the sealed design freeze `reports/v3/stage_03c/freeze_r2/` (SHA256SUMS sha256 `1869d1b957fc9b5f90c4073672d6fb691f424cb3141a1a7f19bf90e7664a5fba`). Implement Stage 3C-1 + 3C-M only, with the bounded diagnostics (branch telemetry, inference-only ablations, archived SSL seed similarity), run CPU checks, hand off one sbatch command (`slurm/v3_stage03c_hybrid.sbatch`) and STOP. After Iman's job: verify the evidence, explain the registered D reading (e050 primary, e020 diagnostic) and the diagnostics, and STOP for Iman's 3C-2 decision (Option A, human gate). No design change after seeing new development results; no 3C-2, no Stages 4-5, no new SSL, no independent holdout, no tuning. The Stage 3B task below is complete (job 63389149, verified as `reports/v3/stage_03b/verified_job63389149/`) and kept as history.

### 11 (V3.4, historical). Immediate task — Stage 3B (December 17, 2026)

Follow `prompts/V3_4_Stage_3B_IMG_Stage_3C_Amendment.md` (sha256 `2f14c3ab04f932a32c83bcb59522936cc8b42d9afc81b816ca424944ae9bc7cf`), Sections 2 and 4: implement and prepare Stage 3B only (the five archived Stage 1A encoders under the locked Stage 3A readouts), run CPU checks, hand off one sbatch command, and STOP. After Iman's job: verify, explain, propose Stage 3C (amendment Section 3) and STOP. No new SSL, no independent holdout, no retroactive re-selection, no broad tuning. The Stage 3A task below is complete (job 63381268, verified as `reports/v3/stage_03a/verified_job63381268/`) and kept as history.

### 11 (V3.3, historical). Immediate task — resume at Stage 3A (December 17, 2026)

Do not restart Stage 1. Read current local V3_STAGE_STATUS.md, sealed 2C freeze_r1 JSON/report, Stage 3A session prompt and Section 7. Verify worktree identity without resetting or discarding local edits. Verify evidence paths and hashes for Stage 1A job63282574, 1B job63290017, 2A job63305208, 2B job63313377, and 2C freeze_r1.

1. Seal freeze_r2 as specified in Section 7, preserving r1. Record changes, exact gates/gradient/collision rules and revised cost; update the handoff/status and config/verifier digest. This revision authorizes these scoped changes only.
2. Implement Stage 3A only in V3 namespace; add H3c, shared-task gradient audit, collision/coverage audit and separate detector/strength selection. Preserve other frozen r1 requirements. Reconcile any partial local implementation without deleting unrelated edits.
3. Run inexpensive CPU checks only locally. Include real-data/GPU preflight, fits, scoring, notebook replay, independent checker and seal in Iman's user-run job. Save status and next verification handoff.
4. Provide one exact runnable sbatch command (or first registered work unit if necessary), expected evidence paths, cost estimate and pending checks. STOP. Iman executes and returns evidence; verify before continuing. Do not implement 3B or any SSL now.

The original Section 11 (the Stage 1A first-session task) is complete: job 63282574, verified as `reports/v3/stage_01/verified_job63282574/`. Its text is in git history (commit 1309487).

---

## Revision note (V3.2)

This handoff identifies the five archived fits and six development conditions for 1A, the evidence available for validating replay, and the aggregation used for the paired comparison. It also specifies how future weighted coordinate losses preserve the V2 baseline. The historical file inventory and published matching tolerance were checked during prompt review. Real-data replay, recovered peak identities and V3 scientific results await Iman's job. Exact equivalence to the original paper's scoring code remains unverified.

## Revision note (V3.3)

Retain the Rev2 filename for compatibility. The December 17 Stage 3A review adds H3c, separate strength selection, shared-task gradient diagnostics, collision/coverage checks and cautious interpretation. Earlier completed procedures and future SSL/holdout design remain unchanged except explicitly clarified. This is a protocol revision, not new GPU evidence.

Merge record: Sections 7 and 11 were taken verbatim from `prompts/V3_3_Master_Prompt_Amendment.md`. Section 7.5 was added to keep the V3.2 Stage 3 instructions that remain binding and to list those superseded. The header and Sections 0, 4, 8.5, 8.8, 9.1 and 9.4 were aligned with the separate H\*/H_I readouts. No other section changed. The scoped Stage 3A changes are sealed in `reports/v3/stage_02c/freeze_r2/`.

## Revision note (V3.4)

`prompts/V3_4_Stage_3B_IMG_Stage_3C_Amendment.md` (sha256 `2f14c3ab04f932a32c83bcb59522936cc8b42d9afc81b816ca424944ae9bc7cf`, committed in d45cf7a) authorizes Stage 3B and a later Stage 3C proposal. It is a forward-only amendment: only the header's current-task pointer, a pointer in Section 7.4 and the current Section 11 were added here; the V3.3 Section 11 and every other section are unchanged. The amendment's text is binding as written there and is not copied into this file.

## Revision note (V3.5)

`prompts/V3_5_Stage_3C1_Hybrid_IMG_DINO_Mechanism_Approved_Amendment.md` (sha256 `3765b70a531bc664b152cdda5e8e16550a20559de7f2aacad2ea5af0a3a1c2ac`, committed in aed7cd2) approves Stage 3C-1 + 3C-M. It is a forward-only amendment: only the header's current-task pointer, a pointer in Section 7.4 and the current Section 11 were added here; the V3.4 Section 11 is kept as history and every other section is unchanged. The approved design, every scoped difference from proposal r1, the decision rule, the diagnostics, the sources and the resource estimate are sealed in `reports/v3/stage_03c/freeze_r2/` (SHA256SUMS sha256 `1869d1b957fc9b5f90c4073672d6fb691f424cb3141a1a7f19bf90e7664a5fba`); the amendment's text is binding as written there and is not copied into this file.

## Revision note (V3.6)

[Decision and next experiments](V3_6_DINO_Decision_and_Bragg_Detection_Plan.md) (SHA-256 `a43b8a9c2b8b0daa9d1c95c2b5bce00c444221c8cf6141a9e782243148451410`) updates the task after verified job 63426720. This revision adds current guidance to the header and Sections 0, 4, 7.4, 8, 9 and 11. It preserves prior results and versioned protocol files. The proposal is a design handoff. No r3 implementation, approval, scientific execution or independent validation is implied.

## Revision note (V3.7)

[Stage 3D proposal instructions](V3_7_Probe_Conditioned_IMG_Design.md) (SHA-256 `2944608ceafd6b697f091c1ab05117f0ec15f6e1ddb5fe9761cfe38634ea785c`) update the active task after the replay recorded in `914d166`. The angle-only control and conditional fit reuse apply prospectively. For replay provenance, [freeze r3 sources](../reports/v3/stage_03c/freeze_r3/sources.json) identify the governing files at `8579986`. No completed protocol, threshold or verdict is revised.
