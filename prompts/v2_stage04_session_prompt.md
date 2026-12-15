# V2 Stage 4: patch-loss pilot on the 21 cached V1 families

You are continuing a staged research project in `/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset` on NERSC Perlmutter. It asks whether self-supervised fine-tuning (ExPLoRA) of DINOv3 ViT-S/16 improves Bragg-center localization in simulated 4D-STEM diffraction frames. Stages 0–3 of V2 are verified (Stage 3 for its training-only smoke scope). This session runs **Stage 4 (`verify_ssl`)** on the 21 cached V1 training families: implement the patch loss, verify it, and measure its GPU and loader cost. Do not start Stage 5, and do not generate data.

## Read first

1. `V2_STAGE_STATUS.md` is the hand-off. Read the Stage 3 verification sections ("Verification of the Stage 3 smoke job", findings 1–3), "Decisions for Iman" and "What Stage 4 needs from Stage 3".
2. `reports/v2/stage_03/verified_job62769760/` (read-only) is the measured hand-off. It holds:
   - `stage.json`, especially `smoke.io` (first-read rates) and `costs_v1_rates`;
   - `run_matrix.csv`: 34 runs, 5.14 GPU-h at V1's SSL clock and an *assumed* patch factor of ×1.3;
   - `generation_costs.csv`: the `loader` rows give the working sets;
   - `checks.csv` and `independent_check/`.

   Its `stage.json` `next` field says the Stage 4 pilot "needs the bulk data first". That line is out of date: it predates Iman's sequencing, and the code now writes the correct text. Follow this prompt: the pilot uses existing data.
3. `prompts/DINOv3_ExPLoRA_4DSTEM_Physical_Views_V2_SSL_Localization_Staged_Agent_Prompt.md`: the V2 plan. Read the operating instructions and **Stage 4** (items 1–5, "Done when"), and Stage 5 for context.
4. **The V1 code you reuse:**
   - `src/dinoexplora_pilot/ssl.py`: `SSLModel`, `SSLTrainer` (line 547), `build_ssl_model`, `build_optimizer`, `build_schedules`, `koleo_pools`, `diagnostics`.
   - `src/dinoexplora_pilot/views.py`: `QuartetSampler`, `StackCache` (line 314), `StepDataset`, `load_training_manifest`.
   - `src/dinoexplora_pilot/pilot.py`:
     - `train_cycle` (line 866), which already logs `wait_seconds` and `step_seconds` per update;
     - the training-QA functions `qa_inputs`, `qa_tokens`, `qa_change`, `qa_similarity`;
     - `save_snapshot`, `load_encoder` and `restore` (line 768), V1's restart path.
   - `src/dinoexplora_pilot/stage05.py`: `preflight`.
   - `tests/test_ssl.py`.
5. **The pinned DINOv3 checkout:**
   - `third_party/dinov3/dinov3/loss/ibot_patch_loss.py`: `dist.all_reduce` at lines 36, 42 and 49 even with a single rank;
   - `third_party/dinov3/dinov3/train/ssl_meta_arch.py`.
6. **The V2 package:**
   - `configs/pilot_v2.yaml`, including `planning`;
   - `src/dinoexplora_pilot/v2/`, including `dataplan.run_matrix` and `common.V2Roots`.

   The entry point is `python -m dinoexplora_pilot.v2 ACTION --config configs/pilot_v2.yaml`. Add `verify_ssl` to `ACTIONS` in `v2/__main__.py`. Every V2 write goes through `V2Roots.guard`.

## Fixed context

- **Environment:** `/pscratch/sd/i/iman/0_conda/DINOexploraNewDataset`, Jupyter kernel `dinoexplora-newdataset`. Do not create another environment.
- **Read-only V1 evidence:**
  - `configs/pilot.yaml` (pinned by SHA-256 in `pilot_v2.yaml`)
  - `outputs/runs/pilot-v1/`
  - `reports/stage_0*/`
  - the V1 dataset `/pscratch/sd/i/iman/1_datasets/simulated_Bragg/dinov3_explora_physical_views_pilot_v1/`
- **V2 writes only under:**
  - `reports/v2/stage_04/`;
  - `outputs/runs/v2/<run_id>/`, for disposable training state: checkpoints and per-update logs.

  This session writes nothing under the V2 data root.
- **Verified evidence (read-only):**
  - Stage 0: `reports/v2/stage_00/verified_login36_20261206T032610Z/`.
  - Stage 1: `reports/v2/stage_01/verified_login36_20261206T145459Z/`.
  - Stage 2: `reports/v2/stage_02/verified_job62758370/` (design) and `verified_job62760694/` (snapshots).
  - Stage 3:
    - `reports/v2/stage_03/verified_login24_20261206T214222Z/`: `plan_data` and the `v2-cohort-v2` freeze (roles SHA-256 `621868022891…`, families `8984eb226f6a…`);
    - `reports/v2/stage_03/verified_job62769760/`: the smoke job.
- **Do not change:** `cohort.version` (`v2-cohort-v1`) or any Stage 0–3 evidence. Leave `planning.assumptions.patch_cost_factor` at 1.3 too: it records the assumption. Write the measured value to Stage 4's outputs.
- **The training set:** the 21 V1 SSL families, from V1's verified clean manifest (`load_training_manifest`; 315 stacks, 2.06 GB of `dataMeas`).
- **V1 SSL settings, unchanged** (`configs/pilot.yaml` `budget`):
  - batch 32, microbatch 32, no accumulation, the tail included;
  - 2 cycles × 5 epochs × 50 updates = **500 updates**, milestones 250 and 500;
  - BF16 autocast;
  - `ssl_run: {device: cuda, gpus: 1, workers: 8}`;
  - `views.cache_bytes` 2.5e9 per loader worker; the V1 quartet sampler;
  - A100-SXM4-40GB (`gpu&hbm40g`).
- **V1 reference timings:**
  - **Preflight** (job 62560639): 0.316 s/update, 7.06 GB peak allocated, one loader process 1.09 s per batch warm and 3.24 s cold.
  - **Arm logs** (`outputs/runs/pilot-v1/arms/*/seed*/logs/ssl_cycle{1,2}.csv`):
    - `step_seconds` median 0.39 s in cycle 1 and 0.35 s in cycle 2; Stage 0's `ssl_step_s` is 0.365 s;
    - `wait_seconds` median 0.021 s and p90 0.11–0.18 s, with a maximum of 22 s;
    - 5–35 s of each run's total wait (14–45 s per cycle) falls in the first epoch of cycle 1.

## Scope of this session

**A. Implement `verify_ssl`** (master prompt Stage 4, items 1–4). The essentials:
- **The global control is V1's objective, bit for bit.** With λ = 0 it must reproduce V1 on an identical quartet and update. That covers:
  - ExPLoRA; two unmasked teacher globals; four unmasked student views;
  - six cross-view CLS cross-entropies; two KoLeo terms;
  - V1's optimizer, precision and schedules; EMA of the post-step student.
- **The treatment:** `L_global + λ L_patch`, with an iBOT-style **same-view masked patch** target:
  - one additional masked student forward on one deterministically balanced global slot per example; the EMA teacher sees the same slot unmasked;
  - teacher and student matched by logical ID, slot and flattened patch index, after removing CLS and storage tokens;
  - cross-entropy at masked indices only, normalized per contributing image, then averaged across images.
- **The starting recipe:**
  - 30% random mask over the eligible patch centres, with eligibility taken from the detector geometry;
  - a separate 4,096-prototype patch head, cloned into the teacher;
  - λ = 1, student temperature 0.1, V1's teacher-temperature schedule;
  - FP32 Sinkhorn targets and FP32 reductions; only the gathered masked tokens are projected.

  Put it in a new config section; do not edit V1's keys.
- **Masks:** key them independently of doses, data order and model initialization. Log the actual mask count and the coverage by detector region.
- **Initialization:** preserve V1's global-head initialization for paired seeds, so draw the new head from its own random stream. Carry the pretrained mask token and declare whether it trains. Include every new trainable tensor in the checkpoints and the EMA.
- **Single-rank Sinkhorn:** give the pinned code's `all_reduce` a local-count path. Test it against an explicit arithmetic reference and against a one-rank `gloo` process-group run.

**B. Fixtures and gradient checks** (item 4):
- zero-weight parity with V1;
- a tiny hand-indexed patch example: mask routing, the loss mean, an empty mask, and a deliberately permuted teacher target;
- nonzero gradients on the intended student parameters at a nonzero LR; frozen base tensors; a detached teacher;
- EMA timing, prototype-freeze timing, and bitwise restart where supported.

**C. A GPU pilot on the 21 families**, so the two questions below can be answered:
- **Arms:** physical views, seed 0, 500 updates each: (i) the V2 global control (λ = 0, with no masked forward, so it times as V1) and (ii) global + patch (λ = 1).
- **Matched:** the same job, GPU, sampler, seed, batch, precision, workers and cache settings.
- **Restart:** each arm runs as two 250-update cycles with a restart from the saved checkpoint in a fresh trainer.
- **Logging:** per-update logs as in V1 `train_cycle`.
- **Spatial QA** (item 5) at step 0, 250 and 500 on V1's fixed training-QA inputs:
  - layer-wise patch drift against an identically repeated original encoder;
  - aligned versus shuffled patch retrieval;
  - shifted-frame correspondence and between-material controls;
  - per-location feature variance, teacher entropy, prototype use and representation rank, for both the CLS and the patch head.
- **Out of the pilot:** detector heads, AP and any selection. Do not tune λ, the mask ratio or the prototypes on detection metrics; that is Stage 5.
- **Loader benchmark (CPU side of the same job):** see question 2.

**Out of scope:**
- bulk generation, any new frames, and any write under the V2 data root;
- Stage 5 runs or comparisons;
- the secondary experiments in item 5 (Gram anchoring, cross-view local targets). If local structure deteriorates, report it, and propose one for Iman to decide.
- any change to V1's sampler, views or batch contents: they are part of the global control's identity. The cache size and the worker count do not change a batch, so you may vary them.

## The two questions this session must answer

### 1. How much does the patch loss add to training time?

- **Measure** the steady-state `step_seconds` (GPU-synchronized; it excludes the data wait) for patch off and patch on under the matched settings of C.
- **Steady state** excludes the first epoch of each cycle (the cold cache), the first update after the restart, and any update that coincides with a checkpoint or QA boundary. State the exclusions in the table.
- **Report:**
  - median, mean and p90 per arm;
  - the ratio on/off, with an interval from a bootstrap over epochs (blocks of 50 updates);
  - peak memory per arm;
  - the end-to-end seconds per update (step + wait).
- **Order effect:** the arms run one after the other on one node. Either alternate them in blocks, or repeat a short stretch of the first arm at the end, and report the drift.
- **Compare:** the measured factor against the ×1.3 assumption, and the V2 global control's step against V1's 0.365 s. If the control differs from V1 by more than about 5%, explain why (node, GPU, code path).
- **Revisit the run matrix.** Recompute `dataplan.run_matrix` with the measured global step `s` and patch factor `f`. Write the result as `run_matrix_measured.csv` next to the original. As a check, the original's totals follow

  `total GPU-h = 0.346 + (20,000·s + 21,000·s·f) / 3600`

  (20,000 global and 21,000 global + patch updates; 0.346 GPU-h of features and head fits). At s = 0.365 and f = 1.3 this gives 5.14.

  If question 2 finds a non-zero data wait `w` per update for the 63-family runs, add it as `updates × w` and show it separately. State the new total, its range and what drives it.

### 2. Can the whole-stack loader keep up with training?

- **Measure, on the real pilot:**
  - the per-update `wait_seconds`, per epoch;
  - the delivered batches per second against the rate the GPU consumes (1 / step time, for both arms);
  - each worker's cache `hits`, `misses`, `evictions` and `bytes` over time;
  - the stack-read time per miss, split into first reads (Lustre) and re-reads.

  Expose the per-worker cache counters without changing batch contents or digests. Record the job's memory limit (cgroup or `SLURM_MEM_PER_NODE`) and the peak RSS per worker.
- **Explain the limit.** Each loader worker has its own `StackCache` of 2.5 GB.
  - **21 families:** the working set is 315 stacks, 2.06 GB. It fits in every worker's cache, so after warm-up every read is a hit, and the 21-family pilot measures only the warm-cache regime. It also holds about 8 × 2.06 ≈ 16.5 GB of RAM across the workers.
  - **63 families:** the working set is 945 stacks, 6.19 GB (orientation experiment: 930 stacks, 6.09 GB). A worker can hold only about 40% of it, so under near-uniform access its LRU hit rate falls to roughly 0.4, and most stack reads miss.
  - **Cost of a miss:** 17.9 ms per whole stack on a first read from Lustre (`smoke.io.first_read`), or about 2.5 ms from the node's page cache if the job's memory limit lets the page cache hold it. Never read single planes: 120 ms each.
  - **Bound:** if every view of an update misses, reads cost about 2.3 s per update, against a step of 0.365 × f s.
  - **Explain which regime the 63-family runs will be in**, and whether 8 workers then keep up.
- **Bound the 63-family case with the 21-family data.** Run loader-only benchmarks in the same job (no GPU work, the same 8 workers):
  - (a) the V1 setting, 2.5e9 B;
  - (b) the cache scaled to the 63-family ratio, 2.5 / 6.19 × 2.06 GB ≈ 0.83e9 B;
  - (c) a cap below one stack: every access is a miss, which `StackCache` allows.

  Report each one's hit rate, batches per second and the implied wait at both step times.
- **Lustre in the emulation:** re-reads inside the emulation come from the page cache, not Lustre. Either evict pages (for example `posix_fadvise(..., POSIX_FADV_DONTNEED)`, and check by timing that it worked) or bound the Lustre case with the measured 17.9 ms. Say which you did.
- **Conclude:**
  - whether the 63-family runs need a change;
  - if so, the smallest one that leaves batches identical (a larger cache per worker within the memory limit, more or fewer workers, or a cache shared between workers), with its memory cost;
  - the data wait to add to the run matrix.

  Do not implement a loader change in this session unless the 21-family pilot itself cannot keep up.

## Acceptance checks (`reports/v2/stage_04/checks.csv` and `stage.json`)

- **V2-04A:**
  - **Global-control parity:** with λ = 0, the loss, gradients and post-step parameters on an identical V1 quartet and update are bitwise equal to V1's `SSLTrainer`. If they are not, find out why before using any tolerance, and document it.
  - **Global-head initialization:** identical with and without the patch head. For seed 0, the initial global head and trainable tensors hash the same as V1's `build_ssl_model` rebuilt in the same job.
  - **Batch identity:** over updates 0–499, the global control's batch digests equal V1's `physical_fixed/seed0` logs exactly (`ids_sha256`, `signs_sha256`, `doses_sha256`, `views_sha256`, `realized_sha256`), and so do the schedule values (`lr`, `last_layer_lr`, `teacher_temp`, `momentum`). Report the losses' maximum difference from V1's logs.
  - **Patch-loss arithmetic:** the hand-indexed fixtures pass (masked indices only, per-image normalization, empty mask, permuted target). The local-count Sinkhorn equals both the explicit reference and the one-rank process-group run. The probabilities are finite, and each patch's probabilities sum to 1.
  - **Gradients:** nonzero on the intended parameters; zero on frozen base tensors; none reach the teacher.
- **V2-04B:**
  - **EMA:** the teacher equals the EMA of the post-step student, recomputed for at least one update, and the new head is in the EMA.
  - **Freeze timing:** the prototype freeze follows V1's timing.
  - **Restart:** bitwise where supported, otherwise documented.
  - **Spatial QA:** at 0, 250 and 500 for both arms, with any collapse or absolute-position reliance flagged.
  - **`ssl_preflight.csv`:** the real batch including the tail, the exact KoLeo pool, peak memory and throughput.
  - **The measured GPU budget:** the questions 1 and 2 tables and `run_matrix_measured.csv`.

## Expected outputs

- `reports/v2/stage_04/`:
  - `checks.csv`, `stage.json`;
  - `loss_fixtures.csv`, `gradient_checks.csv`, `ssl_preflight.csv`;
  - the schedule arrays (`schedules.csv` or `.npz`; V1's and the patch head's);
  - `mask_coverage.csv`;
  - `step_timing.csv` (one row per update and arm), `patch_cost.csv` (question 1 summary);
  - `loader_throughput.csv` and `cache_stats.csv` (question 2, pilot and benchmarks a–c);
  - `spatial_qa.csv`;
  - `run_matrix_measured.csv`;
  - `figures/`.
- **`outputs/runs/v2/<run_id>/`:** checkpoints and per-update logs (disposable).
- **`notebooks/v2/v2_stage04_ssl_check.ipynb`:** it calls the same package code. Its plots:
  - step time per update for both arms, with the excluded updates shaded;
  - the on/off ratio with its interval;
  - data wait per update;
  - cache hit rate per worker over time;
  - loader batches per second against the required rate for benchmarks a–c;
  - mask coverage by detector region;
  - global and patch loss, teacher entropy and prototype use;
  - patch drift by layer, and aligned versus shuffled retrieval at 0/250/500;
  - the run matrix before and after.

  Put `%matplotlib inline` after the package imports, because py4DSTEM switches matplotlib to Agg.

## Who runs what

- **You:** write the code, then run only quick checks:
  - ruff (line length 120) and the unit tests (`tests/test_ssl.py`, the V2 tests and the new Stage 4 tests);
  - a short CPU smoke of a few updates, with outputs in the scratchpad. On a login node, set `CUDA_VISIBLE_DEVICES=`; login nodes expose a shared GPU.

  Do not run `salloc` or `sbatch`.
- **Iman:** runs every GPU job. Give it as one ready command, likely `sbatch slurm/v2_stage04_ssl.sbatch`. Aim for under 1 GPU-h. The SSL itself is about 2 × 500 × 0.4–0.6 s ≈ 7–10 min; most of the rest goes to the fixtures, QA, benchmarks and the notebook.
- **The launcher:**
  - Model it on `slurm/v2_stage03_smoke.sbatch` and `slurm/stage07_pilot.sbatch`: `-A m5483_g`, `gpu&hbm40g`, shared QOS, 32 CPUs, 1 GPU.
  - Start with a short preflight: GPU type, weights hashes, memory limit.
  - Copy the job's tables, figures, json, logs and executed notebook into a read-only `reports/v2/stage_04/job_<jobid>/` with `SHA256SUMS`. Refuse files the job did not write.
  - Pass **absolute** paths to anything the notebook reads: `nbconvert` runs it in `notebooks/v2/`.
  - Tell Iman to submit with sbatch only, and not to re-run the notebook on a login node.
- **Shell hook:** `find`/`du` on a `$VAR` root are blocked, so use literal paths.
- **Verification after the job:**
  - Write `reports/v2/stage_04/independent_check/verify_stage04.py`. It imports nothing from `dinoexplora_pilot` and runs with `python -I`. It must:
    - check `SHA256SUMS` and that the snapshot is read-only;
    - recompute the hand-indexed patch losses and the Sinkhorn reference with numpy, from saved fixture tensors;
    - re-derive the question 1 ratio and its interval from `step_timing.csv`, with the stated exclusions;
    - recompute the run-matrix totals from the formula above and from `run_matrix_measured.csv`;
    - compare the batch digests and schedules against V1's `ssl_cycle{1,2}.csv`;
    - re-sum the cache counters and recompute the implied waits;
    - check the notebook ran without errors and has `%matplotlib inline`.
  - Then freeze the evidence into a read-only `verified_job<id>/`: `job_SHA256SUMS`, `independent_check/` with the script and its log, and a new `SHA256SUMS`.
- **Open choices:** state how you read the prompt and pick the simplest option. Ask Iman only if it would change what they run.
  - Examples: the eligibility rule for patch centres; how the balanced slot is keyed; whether the restart is bitwise.
  - If patch-on does not fit in 40 GB at batch 32, or needs a batch or accumulation change, **stop and ask**. That change would apply to every affected arm and to the clocks.

## After this session: record, do not run

Add a "Next: bulk generation" section to `V2_STAGE_STATUS.md` with:
1. **Bulk generation**, as one GPU job after this pilot is verified:
   - training expansion, orientation experiment and fresh validation; the fresh-test recipe stays reserved and is materialized in Stage 6 after the lock;
   - about **0.43 GPU-h** at the smoke's measured rates (0.95 at V1 rates), 0.30 CPU-h and 27.3 GB (`verified_job62769760/generation_costs.csv`);
   - the loader settings that question 2 recommends for the 63-family runs.
2. **Re-run V2-03B on the bulk data** before any run trains or selects on it, to exercise the effective-angle A7 check that the smoke left vacuous: 54 frames, 0 annulus candidates, because the annulus is only 0.13–0.5 px wide. Report how many annulus candidates and changed labels the bulk data produce. If there are still none, propose a constructed case.
3. **The mp-1027278 orientation decision**, carried into bulk planning as an open decision for Iman:
   - **The situation:** `v2-orient-v1` selected 41 of 42 extra orientations. mp-1027278 (`7d82b153…`, hexagonal) has only one zone axis, [2 2 1] at 10.0°, that passes the 5° distinctness rule; all five catalogued zones lie within 10° of its axis.
   - **Option 1:** accept 41 and run the orientation experiment with one family short.
   - **Option 2:** use another rule or source of zone axes, which needs a new orientation version (`v2-orient-v2`), since `v2-orient-v1` is frozen.
   - **Option 3:** replace the parent.

   State each option's cost and effect on the orientation experiment, and leave the choice to Iman. Bulk generation waits for this decision only for the orientation-experiment pools.
4. The measured patch factor and step time, as a proposed update to `planning.assumptions` for Iman to approve.

## When done

Update `V2_STAGE_STATUS.md` with:
- the exact command(s);
- the measured GPU-h, CPU-h and storage;
- the expected outputs and the evidence to return;
- how you will verify it;
- the answers to questions 1 and 2, as numbers with their intervals.

Then give Iman a short summary:
- what was implemented;
- the parity result;
- the patch factor and the revised run-matrix total;
- whether the loader keeps up at 21 families, and what the 63-family runs need;
- the bulk-generation plan with the open mp-1027278 decision.
