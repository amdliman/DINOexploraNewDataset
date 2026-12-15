# V2 Stage 3, first session: revised cohort, costed plan and a training-only smoke

You are continuing a staged research project in `/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset` on NERSC Perlmutter. It asks whether self-supervised fine-tuning (ExPLoRA) of DINOv3 ViT-S/16 improves Bragg-center localization in simulated 4D-STEM diffraction frames. Stages 0–2 of V2 are verified. This session starts **Stage 3**, within the scope below. Do not start Stage 4.

## Read first

1. `prompts/DINOv3_ExPLoRA_4DSTEM_Physical_Views_V2_SSL_Localization_Staged_Agent_Prompt.md`: the V2 plan. Read the operating instructions and Stage 3, and Stages 4–6 for context.
2. `V2_STAGE_STATUS.md`: current state, Iman's decisions of 2026-12-06 ("Decisions for Iman"), and the verified Stage 0–2 results.
3. `configs/pilot_v2.yaml` (V2 config) and `src/dinoexplora_pilot/v2/` (V2 package). The entry point is `python -m dinoexplora_pilot.v2 ACTION --config configs/pilot_v2.yaml`. Every V2 write goes through `V2Roots.guard`.
4. The V1 code you will reuse: `src/dinoexplora_pilot/{plan,generate,pilot_data,smoke,fields,physics,labels,a7,probe_targets,views}.py`, V1 actions `generate_pilot` and `prepare_probes`, and `slurm/stage03_generate_pilot.sbatch`.

## Fixed context

- **Environment:** `/pscratch/sd/i/iman/0_conda/DINOexploraNewDataset`, Jupyter kernel `dinoexplora-newdataset`. Do not create another environment.
- **Read-only V1 evidence:**
  - `configs/pilot.yaml` (pinned by SHA-256 in `pilot_v2.yaml`)
  - `outputs/runs/pilot-v1/`
  - `reports/stage_0*/`
  - the V1 dataset `/pscratch/sd/i/iman/1_datasets/simulated_Bragg/dinov3_explora_physical_views_pilot_v1/`
- **V2 writes only under:**
  - `reports/v2/stage_03/`
  - `outputs/runs/v2/<run_id>/`
  - the V2 data root `/pscratch/sd/i/iman/1_datasets/simulated_Bragg/dinov3_explora_physical_views_v2/`, for registry, splits, simulations, labels and manifests. Give every changed recipe its own version, and write frozen files once.
- **Verified evidence (read-only):**
  - Stage 0: `reports/v2/stage_00/verified_login36_20261206T032610Z/`. Cohort `v2-cohort-v1`, registry and roles under the V2 data root (`registry/families_v2-cohort-v1.csv`, `registry/entities_v2-cohort-v1.csv`, `splits/v2-cohort-v1_roles.csv`); roles SHA-256 `efebe87a43d4…`.
  - Stage 1: `reports/v2/stage_01/verified_login36_20261206T145459Z/`.
  - Stage 2, design: `reports/v2/stage_02/verified_job62758370/`.
  - Stage 2, snapshots: `reports/v2/stage_02/verified_job62760694/`.
- **Stage 2 readout protocol:**
  - file: `reports/v2/stage_02/job_62758370/readout_protocol.json` (also in `verified_job62758370/`);
  - name: `v2r1-affine_b02-e020`, status content-reading;
  - `readout_sha256`: `d58c9473840bf7759ba8e63be0df68e4e8800b52df5cfb1e9a21c3bff9912745`.
- **Stage 2 results (validation, 7 families):**
  - **The readout:** an affine head on block-2 tokens. AP 0.109, margin +0.048 over both content controls, positive in 6 of 7 families.
  - **Other readouts:** blocks 5, 8 and 11 carry no frame content, and the decoders overfit. An image-only FCN reaches AP 0.129.
  - **V1's SSL snapshots:** physical − pretrained ΔAP ≈ −0.0006 (interval excludes 0); physical − Poisson ≈ −0.0001.
  - **MDE at 14 families:** about 0.0005 AP under the V1 checkpoints.

## Iman's decisions (2026-12-06)

1. **Exclude 17_DINOexplora training families from both fresh holdouts** (fresh validation and locked test).
   - **Scope:** exclude the entire family, including related structures and orientations. Any family with a member in 17's training split (`v1.prior_manifest` in `pilot_v2.yaml`) is ineligible for a fresh holdout. Stage 0 found that 31 of the 42 reserved holdouts overlap. Replacements exist in every crystal system (19–59 eligible per system).
   - **Targets:** keep 14 fresh validation families (2 per system) and 28 locked-test families (4 per system).
   - **Before generating any frame:** freeze a new cohort version, save its split hashes and verify zero overlap.
   - **The exclusion applies only to the fresh holdouts.** Existing training and development data can still be used. 17's validation and test membership stays recorded, not excluded. Families in 17's training split may still join the training expansion.
2. **Smallest practically useful gain:** +0.01 absolute pooled AP at 2 px. Report smaller gains and losses with paired intervals. Re-estimate the MDE for patch-level SSL later; it is not part of this session.
3. **Sequencing:**
   - **This session:** Stage 3 planning and a **training-only** smoke.
   - **Next session:** verify the Stage 4 patch loss on the **21 cached V1 training families** (implementation and GPU cost).
   - **After that:** bulk generation.

## Scope of this session

**A. Revised cohort** (inside `plan_data`, reusing `v2/cohort.py`; do not re-run Stage 0's `audit`):
- **Config:** add a new config key, for example `cohort_v2: {version: v2-cohort-v2, …}`. **Do not change `cohort.version`.** It keys the Stage 1 and Stage 2 wrong-frame derangement (`stage01.py:933`, `stage02.py:175`) and names the Stage 0 freeze.
- **What stays as Stage 0 had it:** the seed, the family keys, the per-system targets (4 test, 2 validation, 6 training expansion) and the V1 roles (21 train, 7 development, 14 retired test).
- **Ranks:** keep Stage 0's ranks and representatives, which are keyed on `v2-cohort-v1`. Then the change is exactly the excluded holdouts, their replacements and any knock-on training-expansion swaps. Record that diff against `v2-cohort-v1`, family by family.
- **Freeze:** write `registry/…_v2-cohort-v2.csv` and `splits/v2-cohort-v2_roles.csv` once, read-only, under the V2 data root. Record their SHA-256 and the entity-membership SHA-256 in `checks.csv`, `stage.json` and `V2_STAGE_STATUS.md`.

**B. Plan and costs (`plan_data`, CPU):**
- **Training set:** the 21 V1 SSL families must be a strict subset of the 63-family set. Keep the 1, 2 and 4 mrad coverage and the thickness bands in both.
- **Coverage:** report distinct families, structures, orientations, positions, fields, exposures and realized views separately.
- **Orientation experiment:** plan it on a subset with verified parent structures: one versus several genuine beam orientations at fixed families and update count.
- **Costs:** cost generation, I/O, feature caches, SSL, fresh head fits, bootstrap and complete exports separately. Start from Stage 0's plan (Stage 3: 1.25 GPU-h, 210 fields, 756 stacks, 15.1 GB) and V1's file sizes and timing logs. Then replace those with the smoke measurements.
- **Fresh test:** reserve and cost the fresh-test recipe, but do not materialize it; that happens in Stage 6 after the lock.

**C. Training-only smoke (`generate`, then `prepare_probes`):**
- **Sample:** a small sample from training-expansion families only: all three angles, a few depths, and one orientation family with at least 2 genuine orientations. Size it so the GPU job takes well under an hour.
- **Views:** physical and Poisson-only quartets follow the V2 prompt's Stage 3 item 2 and the V1 sampler rules.
- **Publishing:** publish shards atomically under a versioned path, and verify identities on reuse.

**D. Smoke checks (prompt Stage 3 item 3):**
- field and target digests, coordinate registration, saturation and zeros, and dose moments;
- physical-versus-noise view distance, and same-specimen retrieval;
- pair hardness in pixel, pretrained CLS and patch space;
- peak survival under a changed field, by strength and angle;
- A7 eligibility recomputed at the changed effective angle;
- training-only target weights, strength bins and panel IDs, computed on the smoke and marked **provisional**. The final freeze comes from the bulk training set.

**Out of scope:**
- bulk generation;
- any fresh-validation or fresh-test frames;
- Stage 4 (`verify_ssl`) and any SSL training;
- changes to Stage 0–2 evidence or to `cohort.version`.

## Acceptance checks (`reports/v2/stage_03/checks.csv` and `stage.json`)

- **V2-03A** (complete this session):
  - `v2-cohort-v2` is frozen, with split hashes.
  - No fresh-validation or fresh-test family has any member in 17's training split.
  - No link-key value is shared between the role groups (training, development selection, fresh validation, fresh test, retired V1 test), as in Stage 0.
  - The V1 roles are identical to `v2-cohort-v1`, and the 21 SSL families are a strict subset of the training set.
  - The counts are 4/2/6 per system (28/14/42), or a documented shortfall.
  - The planned matched views are available for every training family and the orientation subset.
- **V2-03B** (training-only smoke scope):
  - every physics, target and loader check above passes on the smoke sample;
  - the run matrix is costed, with smoke-measured rates.
  - Record in `stage.json` that bulk generation is deferred by Iman's sequencing, and that V2-03B is re-run on the bulk data.

## Expected outputs

- `reports/v2/stage_03/`:
  - `checks.csv`, `stage.json`;
  - `cohort_coverage.csv`, `cohort_diff_v1_v2.csv`, `generation_costs.csv`, `run_matrix.csv`;
  - the smoke-check tables and figures.
- Under the V2 data root: the v2 registry and roles files (write-once), versioned smoke manifests, and training target fingerprints for the smoke.
- `notebooks/v2/v2_stage03_data_check.ipynb`: it calls the same package code and shows plots, including:
  - smoke frames with A7 references overlaid, physical versus Poisson quartets side by side;
  - orientation panels;
  - dose moments;
  - view-distance distributions;
  - peak survival by strength and angle;
  - coverage bars.

  Put `%matplotlib inline` after the package imports, because py4DSTEM switches matplotlib to Agg.

## Who runs what

- **You:** write the code, then run only quick checks: ruff, the unit tests, and a short CPU smoke on a few frames with outputs in the scratchpad. On a login node, set `CUDA_VISIBLE_DEVICES=`; login nodes expose a shared GPU. Do not run `salloc`/`sbatch`.
- **Iman:** runs every long CPU run and every GPU job. Give each one as one ready command; likely:
  1. `plan_data` (CPU; a login-node command if it takes about 15 min or less, otherwise a CPU job);
  2. one GPU `sbatch` for the smoke generation;
  3. `prepare_probes` plus the smoke checks (CPU, or GPU if the CLS/patch-space distances need it).
- **Launchers:**
  - take the flags from `slurm/stage03_generate_pilot.sbatch` and `slurm/stage07_pilot.sbatch`, with `-A m5483_g`;
  - start with a short preflight (GPU type, weights hashes, measured timings);
  - copy every job's tables, figures, json, logs and executed notebook into a read-only `reports/v2/stage_03/job_<jobid>/` with `SHA256SUMS`. Use `slurm/v2_stage02_probe.sbatch` as the model.
  - Pass **absolute** paths to anything a notebook reads: `nbconvert` runs the notebook in `notebooks/v2/`. A relative path made the first Stage 2 snapshots job fail.
  - Tell Iman to submit with sbatch only, and not to re-run the notebook on a login node.
- **Verification after each run:** write an independent check, `verify_stage03*.py`, that imports nothing from `dinoexplora_pilot` and runs with `python -I`. Then freeze the evidence into a read-only `verified_job<id>/` (or `verified_<host>_<UTC>/` for login-node runs). The folder holds `job_SHA256SUMS`, `independent_check/` with the script and its log, and a new `SHA256SUMS`.
- **Open choices:** state how you read the prompt and pick the simplest option. Ask Iman only if it would change what they run.

## When done

Update `V2_STAGE_STATUS.md` with:
- the exact command(s);
- the measured or estimated GPU-h, CPU-h and storage;
- the expected outputs and the evidence to return;
- how you will verify it.

Then give Iman a short summary: the new cohort and its diff, the costed plan, the smoke results, and what the Stage 4 pilot session needs.
