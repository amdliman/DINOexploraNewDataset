# V2 stage status: DINOv3 + ExPLoRA physical views, SSL localization

- **Prompt:** `prompts/DINOv3_ExPLoRA_4DSTEM_Physical_Views_V2_SSL_Localization_Staged_Agent_Prompt.md`
- **Environment:** `/pscratch/sd/i/iman/0_conda/DINOexploraNewDataset` · **Kernel:** `dinoexplora-newdataset`
- **Configuration:** `configs/pilot_v2.yaml` (pins `configs/pilot.yaml` by SHA-256 `7c81342e0b6e…`; V1 is read-only)
- **Entry point:** `python -m dinoexplora_pilot.v2 ACTION --config configs/pilot_v2.yaml` (package `src/dinoexplora_pilot/v2/`)
- **V2 writes only under:** `reports/v2/`, `outputs/runs/v2/`, `/pscratch/sd/i/iman/1_datasets/simulated_Bragg/dinov3_explora_physical_views_v2/`. `V2Roots.guard` refuses every other path and every V1 root.

## Current experiment and decision

**Job 62941819 completed in 34 min 35 s. Keep original DINO with the simple 50-epoch block-2 head as the baseline.** Fine-tuning changed the features that the head reads. The median relative change on 63 fixed exposures was 25.37% and 25.45% in the two physical runs. This produced a gain of only **+0.00080 AP** on the physical challenge. Our practical target was **+0.010 AP**. The paired 95% material interval was **−0.00060 to +0.00158**. [Run report](reports/v2/physical_transfer/job_62941819/REPORT.md) · [Executed notebook](reports/v2/physical_transfer/job_62941819/Bragg_physical_transfer.executed.ipynb)

| Primary result at 500 updates, seven development materials | Average precision within two pixels |
|---|---:|
| Original DINO | 0.10653 |
| Physical fine-tuning with early-layer matching | 0.10733 |
| Noise-only fine-tuning with early-layer matching | 0.10754 |

Noise-only training scored slightly higher in both seeds and on each of the four changed-optics conditions after averaging seeds. Physical minus noise-only was **−0.00021 AP** with a paired 95% interval from **−0.00035 to −0.00006**. Adding the early-layer task to the earlier physical recipe changed AP by **+0.00010**, with an interval from **−0.00115 to +0.00139**. The comparison supports retaining the baseline and reserving independent validation for a stronger candidate. It covers these simulated conditions, doses and two training seeds. [Scores by condition](reports/v2/physical_transfer/job_62941819/scores.csv) · [Paired comparisons](reports/v2/physical_transfer/job_62941819/contrasts.csv)

**Where the remaining errors are.** At the fixed 0.5 detection threshold, original DINO recovered about 47% of labeled spots at 1 mrad and 36% at 4 mrad. Both physical runs recovered about 47% and 35%, respectively. These descriptive rates pool spot counts across materials within each nominal angle, then average the optical conditions with the primary weights. A focused next diagnostic is to examine missed spots at 4 mrad alongside matched and extra detections on the same development images. Determine whether visible spots are being scored too low, localized outside the two-pixel tolerance, or have little visible signal under the simulated imaging conditions. [Per-frame counts for original DINO](reports/v2/physical_transfer/job_62941819/evaluation/original/) · [Head-study rationale and baseline](#head-study-result-for-job-62923659)

**Experiment design.** The earlier head study found that the simple 50-epoch head gave the highest absolute scores of the three designs. On clean nominal images it scored 0.11347 with original DINO, 0.11500 with the earlier selected physical encoders and 0.11428 with the earlier selected noise-only encoders. Job 62941819 tested augmentation on changed optics at a fixed 500 updates, using the same head fit on 1,575 clean labeled images for every encoder. Each changed image had its own simulated reference labels and effective-angle mask.

| Part of the experiment | Physical training | Noise-only control |
|---|---|---|
| Four views for the existing SSL tasks | Nominal, balanced positive/negative defocus, twofold astigmatism, and a 5% wider convergence angle. The four views have correlated atomic displacements and independent counting noise. | Four independently counted copies of the same nominal diffraction pattern. |
| New task at the layer the head reads | Match a patch between a nominal image and an additional defocused image of the **same atomic configuration**, independently counted. | Match a patch between two independently counted copies of the nominal image. |
| What makes the local match informative | Both arms must distinguish other positions in the same frame and other specimens at the same position. The latter comparison makes detector coordinates alone insufficient. | Same learning task, initialization, examples, dose draws, update schedule and two training seeds. |

**How we decide.** Train on 21 materials. Inspect update 250 for progress and decide at update 500. Freeze each encoder and train the identical head from the same starting weights and batch order. Score 525 exposures per condition. The main score averages AP for defocus, astigmatism, and the wider angle with equal weight. The two defocus signs share one third. These conditions include the correlated displacement changes, so a condition score describes their combined effect. Also report clean nominal and counted nominal AP. The counted images use the tenth percentile of the training dose range, about **3.78 million incident electrons per frame**.

- **Did fine-tuning help?** Advance the physical recipe only if its mean physical-challenge gain over original DINO is at least **+0.010 absolute AP**, both seeds improve, and the paired 95% material interval is above zero.
- **Did going beyond counting noise help?** Also require positive gains over the matched noise-only recipe for both seeds and a paired interval above zero. The per-condition results show where a benefit or loss occurred.
- **Did the new early-layer task add anything?** Compare both new arms with their respective archived 500-update encoders, using exactly the new evaluation and 50-epoch head. Measure the change in block-2 features on 63 fixed nominal exposures. A change in features or a falling SSL loss alone cannot establish a detection gain.

These are development results from seven materials and two training seeds. Meeting the criteria justifies confirmation on the 14 reserved fresh validation materials. The 28 final-test materials have their own later stage. If the criteria are missed, retain original DINO as the baseline and use the per-condition scores and archived controls to identify which part of the hypothesis failed.

**Completion checks.** Slurm reported exit 0. Both arms completed 500 updates for each of two seeds. The archived input and schedule comparisons passed. All 13 encoder/head fits have results for six evaluation conditions, each on 525 frames. A post-run check reproduced the primary differences and intervals from the saved paired material resamples. The executed notebook has no error outputs. [Pairing checks](reports/v2/physical_transfer/job_62941819/training_pair_checks.csv) · [Decision record](reports/v2/physical_transfer/job_62941819/decision.json)

**Checks before submission.** The training archive supplied 3,150 same-configuration defocus views, both signs for all 1,575 exposures. A CPU rehearsal used the real DINO weights in both arms, interrupted and resumed a shortened physical training run, and reloaded the saved encoder. On one development specimen and one angle the simulator produced 100 images across four conditions. A scoring check traced one depth per condition through its own reference labels and the saved head. The scorer also reproduced AP and the true-positive, false-positive and missed-spot counts on nine archived head-study frames. These checks establish that the inputs, training and measurement work on samples. Job 62941819 measured the detection outcome reported above.

| Stage | Action | State | Evidence | Next action |
| --- | --- | --- | --- | --- |
| 0 | `audit` (CPU) | **verified** (V2-00A PASS, V2-00B PASS) | `reports/v2/stage_00/verified_login36_20261206T032610Z/` (read-only, `SHA256SUMS`, `frozen_registry.sha256`, `independent_check/` 19/19). The frozen registry and split are read-only under the V2 dataset root. | None. Iman decides when to archive the frozen copy. The cohort is revised in Stage 3 (decision 1 below); this freeze stays as the record of `v2-cohort-v1`. |
| 1 | `controls` (CPU) | **verified** (V2-01A PASS, V2-01B PASS) | `reports/v2/stage_01/verified_login36_20261206T145459Z/` (read-only, `SHA256SUMS` over 55 files, `independent_check/` 19/19) | None. Iman decides when to archive the frozen copy. |
| 2 | `probe` (GPU fits, CPU scoring) | **verified** (V2-02A PASS, job 62758370; V2-02B PASS, job 62760694) | `reports/v2/stage_02/verified_job62758370/` (design: 99 files, `independent_check/` 32/32) and `verified_job62760694/` (snapshots: 125 files, `independent_check/` 16/16), both read-only with `SHA256SUMS`. Protocol `v2r1-affine_b02-e020`, content-reading, `readout_sha256` `d58c9473840b…` | None for Stage 2. |
| 3 | `plan_data`, `generate` and `prepare_probes` | **Verified.** V2-03A and V2-03B passed on all 97 new pools in job 62815247. All 26 independent checks passed. | Read-only bulk evidence in [verified_job62815247](reports/v2/stage_03/verified_job62815247/), with 89 checksummed files. The earlier verified plan and smoke are in `verified_login24_20261206T214222Z/` and `verified_job62769760/`. | Stage 3 complete. |
| 4 | `verify_ssl` (GPU) | **verified** (V2-04A PASS, V2-04B PASS, job 62784980) | `reports/v2/stage_04/verified_job62784980/` (read-only, `SHA256SUMS` over 56 files, `independent_check/` 22/22). Checkpoints in `outputs/runs/v2/stage04-verify-ssl-v1/job_62784980/` (1.2 GB). Patch factor **1.127** [1.116, 1.137]; run matrix 5.08 GPU-h (Stage 3: 5.14). | None. Iman decided both open items on 2026-12-06 ("Decisions after Stage 4" below). |
| 5 | `compare`, `resume` | **V2-05A PASS** for all four core cells, 32 of 34 training runs complete. **V2-05B PENDING.** | [21-family short](reports/v2/stage_05/job_62821461/) · [21-family long](reports/v2/stage_05/job_62840463/) · [63-family short](reports/v2/stage_05/job_62879096/) · [63-family long](reports/v2/stage_05/job_62884692/) | Two 21-family, 500-update orientation runs remain. Iman prioritized the head-only comparison below. |
| 6–8 | | Fresh test reserved. Live notebook connected to Stage 5. Operator acceptance pending. | [Live SSL assessment](notebooks/v2/DINOv3_V2_Live_SSL_Assessment.ipynb) | Stage 6 requires a selection lock. |

## Head-only follow-up agreed with Iman on 2026-12-09

**Decision.** Pause new SSL training while we test how the detector reads the five existing encoders. The original single-layer head was deliberately simple so all encoders received a fair comparison. The updated comparison preserves that head and gives original and adapted DINO exactly the same opportunity to use additional capacity and later features.

**Why change the head?** On pretrained DINO the early block-2 head improved from 0.0828 AP at 5 epochs to 0.1093 at 20. Its best training duration remains open. In the 500-update physical masked-patch pilot the median feature change was 7.7% at block 2 and 43.3% at block 11. The Stage 5 head could only read block 2. Earlier upsampling decoders on original DINO produced very smooth maps and too few peaks. The new head retains the simple head’s pixel scores and learns an additive correction from a 3 × 3 neighborhood of patches. Its two variants have identical widths, trainable parameter counts and initial weights. One uses block 2 for both inputs, and one uses blocks 2 and 11. The difference measures the contribution of the later features with head capacity held fixed. [Head design results](#verification-of-the-stage-2-design-job-2026-12-06) · [Measured feature changes](reports/v2/stage_04/verified_job62784980/spatial_qa.csv)

**What is fixed.** Use original DINO and the four development-selected 21-family masked-patch encoders from job 62840463. The physical runs use SSL updates 2,000 and 1,000 for seeds 0 and 1. Both Poisson runs use update 1,000. Train three heads per encoder on the same 1,575 clean labeled frames, with the same seed, batch order, weighted loss and optimizer. Score the 5-, 20- and 50-epoch checkpoints of the same fit on 525 frames from seven open development families. The simple 20-epoch fit must reproduce each encoder’s archived head weights and score. The 14 fresh validation and 28 test families remain reserved. This study is a development experiment alongside Stage 5. The two registered orientation runs are a separate outstanding question.

**What will count as useful.** The primary comparison is physical SSL minus original DINO using the early-plus-final head at 50 epochs. Advance to independent validation if both seed differences are positive, the mean gain reaches +0.010 absolute AP at 2 px, and the paired whole-family 95% interval excludes zero. The notebook also reports the same-head Poisson comparison, the contribution of block 11, the change in the SSL advantage when the head is strengthened, and whether AP rises from 20 to 50 epochs. The seven open families and two training seeds limit the interpretation.

**Run.** Submit from the project root with `sbatch slurm/v2_head_study.sbatch`. The launcher requests one 40 GB A100 for up to four hours. It writes `reports/v2/head_study/job_<ID>/Bragg_head_study.executed.ipynb` and the plan, fit weights, learning curves, matched comparisons, family scores, image overlays and detailed detection exports. Its scheduler log is `reports/v2/v2-head-study_<ID>.out`. To continue after interruption, use `sbatch slurm/v2_head_study.sbatch <original-job-ID>`. Completed encoder/head fits are reused. [Notebook](notebooks/v2/Bragg_head_study.ipynb) · [Launcher](slurm/v2_head_study.sbatch) · [Experiment configuration](configs/pilot_v2.yaml) · [Runner](src/dinoexplora_pilot/v2/head_study.py)

### Head-study result for job 62923659

Slurm recorded a successful exit after 22 min 14 s on one A100. All 15 head fits and 45 evaluations completed. All five simple heads at 20 epochs reproduced the archived weight digests, batch orders and AP scores. The executed notebook contains three result figures and two matched image panels. A post-job check recomputed all 15 final AP scores from the saved precision–recall curves and all 18 matched SSL gains and their intervals from the saved paired family draws. [Executed notebook](reports/v2/head_study/job_62923659/Bragg_head_study.executed.ipynb)

The table gives clean development average precision within two pixels after 50 epochs of head training. Each SSL column averages the two saved training seeds. The intervals resample the seven open material families and are conditional on those seeds. [Absolute scores](reports/v2/head_study/job_62923659/scores.csv) · [Paired differences](reports/v2/head_study/job_62923659/contrasts.csv)

| Detection head | Original DINO | Physical SSL | Counting-noise SSL | Physical SSL gain over original [95% interval] |
| --- | ---: | ---: | ---: | --- |
| Simple, block 2 | 0.11347 | 0.11500 | 0.11428 | +0.00153 [−0.00006, +0.00292] |
| Spatial, block 2 only | 0.09382 | 0.09901 | 0.09404 | +0.00519 [+0.00219, +0.00842] |
| Spatial, blocks 2 and 11 | 0.06784 | 0.05811 | 0.06518 | −0.00973 [−0.01715, −0.00249] |

The strongest absolute detector among these fits used the simple head for 50 epochs. Extending that head from 20 to 50 epochs increased mean AP by 0.00416 on original DINO and 0.00507 on physical SSL. Both paired intervals include zero. The early-only spatial head showed a positive physical SSL gain in both seeds and six of seven families, with an upper interval bound below the +0.010 practical target. Adding block 11 reduced AP for both original and adapted DINO. For the primary early-plus-final comparison, physical SSL reduced AP in both seeds. Its head training loss continued falling while development loss rose, consistent with overfitting. [Loss curves](reports/v2/head_study/job_62923659/loss_curves.csv) · [Per-family results](reports/v2/head_study/job_62923659/families.csv)

**Decision for the next experiment.** The primary comparison missed the criterion for fresh validation. Keep original DINO with the 50-epoch simple block-2 head as the matched baseline. The agreed follow-up adds a local task directly at block 2 to both physical and noise-only training. The physical arm uses a same-field defocus pair. The primary endpoint measures transfer to physical changes. [Current experiment and decision](#current-experiment-and-decision)

## Stage 5 result for job 62884692

Slurm recorded `COMPLETED` and exit `0:0` after **2 h 51 min 50 s** on one A100. All eight 63-family runs completed 2,000 updates from the pinned pretrained weights. At that fixed budget, **all four strategies scored lower on 63 families than on 21**, for each seed. All four seed-mean paired intervals lie below zero. The larger cohort received about 13.5 passes through its data in 2,000 updates, compared with 40 on the original cohort. Both used the same 1,575 labeled detector-training frames and 525 evaluation frames from seven open development families. [Learning curves](reports/v2/stage_05/job_62884692/learning_curves.csv) · [21-family reference](reports/v2/stage_05/job_62840463/learning_curves.csv)

Within the 63-family long trajectories, mean AP fell for every strategy from update 500 to 2,000. The paired intervals support a decline for both Poisson arms. For the physical arms, the intervals include zero. Seven runs selected update 1,000 by the registered AP, F1@0.5 and earlier-update rule. Only global physical seed 1 selected update 2,000. The highest selected mean AP on 63 families was 0.109225 for physical masked-patch training. [Checkpoint choices](reports/v2/stage_05/job_62884692/validation_choices.csv)

The cohort tables report absolute pooled AP at 2 px and differences in the direction **63 minus 21** for matched arms and seeds. The intervals use 2,000 common whole-family resamples, conditional on seeds 0 and 1. The full contrast file includes all four fixed checkpoints, each seed’s interval, F1@0.5 and P@100. [Paired estimates](reports/v2/stage_05/job_62884692/paired_contrasts.csv)

**Fixed update 2,000.**

| Objective and views | AP, 21 families | AP, 63 families | Difference, seed 0 | Difference, seed 1 | Mean difference [95% interval] |
| --- | ---: | ---: | ---: | ---: | --- |
| Global, physical | 0.108876 | 0.107769 | −0.001833 | −0.000380 | −0.001107 [−0.001665, −0.000630] |
| Global, Poisson | 0.108104 | 0.107261 | −0.000862 | −0.000825 | −0.000843 [−0.001142, −0.000543] |
| Global + patch, physical | 0.109834 | 0.109077 | −0.001061 | −0.000452 | −0.000756 [−0.001253, −0.000292] |
| Global + patch, Poisson | 0.109270 | 0.108795 | −0.000243 | −0.000708 | −0.000475 [−0.000746, −0.000236] |

**Development-selected checkpoints.**

| Objective and views | AP, 21 families | AP, 63 families | Difference, seed 0 | Difference, seed 1 | Mean difference [95% interval] |
| --- | ---: | ---: | ---: | ---: | --- |
| Global, physical | 0.108889 | 0.107826 | −0.001719 | −0.000407 | −0.001063 [−0.001536, −0.000583] |
| Global, Poisson | 0.108436 | 0.107568 | −0.000795 | −0.000940 | −0.000867 [−0.001149, −0.000572] |
| Global + patch, physical | 0.109929 | 0.109225 | −0.000885 | −0.000523 | −0.000704 [−0.001224, −0.000203] |
| Global + patch, Poisson | 0.109544 | 0.109056 | −0.000269 | −0.000707 | −0.000488 [−0.000733, −0.000240] |

**Duration and schedule effects on 63 families.** The within-long difference follows the same trajectory. The two cross-schedule comparisons use the independently trained 500-update schedule from job 62879096. Values are mean paired AP differences.

| Objective and views | Update 2,000 − 500 within long | Long − short at update 500 | Long endpoint 2,000 − short endpoint 500 |
| --- | --- | --- | --- |
| Global, physical | −0.000198 [−0.000641, +0.000324] | −0.000339 [−0.000589, −0.000075] | −0.000537 [−0.001184, +0.000205] |
| Global, Poisson | −0.000802 [−0.001197, −0.000370] | −0.000510 [−0.000698, −0.000344] | −0.001312 [−0.001867, −0.000772] |
| Global + patch, physical | −0.000271 [−0.000768, +0.000312] | +0.000070 [−0.000163, +0.000341] | −0.000200 [−0.000856, +0.000627] |
| Global + patch, Poisson | −0.000657 [−0.001148, −0.000052] | +0.000053 [−0.000110, +0.000244] | −0.000604 [−0.001224, +0.000134] |

**Objective and view comparisons on 63 families.** The pretrained reference scored 0.109312 AP.

| AP difference | Fixed update 2,000 | Development-selected |
| --- | --- | --- |
| Physical patch − pretrained | −0.000234 [−0.001083, +0.000590] | −0.000086 [−0.000850, +0.000609] |
| Physical patch − Poisson patch | +0.000283 [−0.000271, +0.000849] | +0.000169 [−0.000336, +0.000676] |
| Patch − global, physical | +0.001308 [+0.000469, +0.002155] | +0.001399 [+0.000540, +0.002233] |
| Patch − global, Poisson | +0.001534 [+0.000919, +0.002194] | +0.001488 [+0.000942, +0.002080] |
| Difference of patch effects, physical − Poisson | −0.000226 [−0.000634, +0.000050] | −0.000089 [−0.000495, +0.000214] |
| Physical global − pretrained | −0.001542 [−0.002413, −0.000670] | −0.001485 [−0.002327, −0.000689] |
| Poisson global − pretrained | −0.002051 [−0.002764, −0.001288] | −0.001743 [−0.002405, −0.001079] |
| Physical global − Poisson global | +0.000508 [+0.000008, +0.001059] | +0.000258 [−0.000180, +0.000749] |

Across the four core cells, the highest checkpoint-selected mean AP was **0.109929** for 21 families, a 2,000-update schedule, physical views and the masked-patch objective. Its gain over pretrained was +0.000618 [−0.000371, +0.001514]. Masked-patch training consistently improved on global-only adaptation, but the development evidence has yet to establish a practically useful gain of +0.01 AP over the pretrained detector. [21-family primary estimates](reports/v2/stage_05/job_62840463/paired_contrasts.csv)

**Execution and evidence.** V2-05A passed. The job-time verifier checked 33 fits, eight selections and 216 paired estimates. All 81 fixed-frame replays passed, as did the two restart-witness updates in every trajectory. A separate join of the learning curves reproduced all 144 per-seed AP differences across the 72 AP comparisons. The sealed snapshot matches attempt `62884692-a2bbd1b29f56`, and its archived Slurm launcher matches the submitted script. Every run recorded 63,857 exposure visits using 12 loader workers and 2,500,000,000 cache bytes per worker. The frozen registry confirmed the 21 original and 42 expansion families for SSL, with the 14 fresh validation and 28 fresh-test families outside training and scoring. [Execution checks](reports/v2/stage_05/job_62884692/checks.csv) · [Job-time verification](reports/v2/stage_05/job_62884692/independent_check.log) · [Snapshot provenance](reports/v2/stage_05/job_62884692/snapshot.json) · [Resource use](reports/v2/stage_05/job_62884692/resource_use.csv)

The isolated post-job CPU verifier passed all 1,586 snapshot checksums and reproduced the 33 fits, eight selections and 216 estimates from the saved evidence. The snapshot is read-only throughout. An additional reconstruction from the three jobs’ saved bootstrap arrays reproduced all 648 per-seed and seed-mean intervals within 10⁻¹². [Post-job verification log](reports/v2/stage_05/cpu_checks/job_62884692_postjob_verify.log)

**Next registered comparison.** All 32 core training runs are complete. The two remaining Stage 5 rows compare additional crystal orientations on the original 21 families, using 62 orientation pools, physical masked-patch SSL, 500 updates and seeds 0 and 1. The matched single-orientation reference is job 62821461. Full V2-05B remains pending. [Registered matrix](reports/v2/stage_05/job_62884692/run_matrix.csv)

## Original submission for the completed 63-family, 2,000-update comparison

Run this command from the project root.

```bash
sbatch slurm/v2_stage05_compare_63_long.sbatch
```

**Expected elapsed time is 2 h 50 min to 3 h 15 min** after allocation. The launcher requests one 40 GB A100, 32 CPUs and four hours under account `m5483_g`. Its 215-minute worker budget leaves 25 minutes for publication and verification. Job 62879096 measured 0.4513 seconds per global update and 0.4937 per patch update including loader wait. At 8,000 updates per objective, SSL accounts for about 126 minutes. The 32 adapted detector fits add about 14 minutes at 26.83 seconds each. The estimate also includes recovery commits, loading workers, replay, I/O and reconstruction of the two sealed comparisons. The earlier 21-family long job took 2 h 28 min 16 s. [63-family measurements](reports/v2/stage_05/job_62879096/resource_use.csv) · [21-family long measurements](reports/v2/stage_05/job_62840463/resource_use.csv)

All eight runs start from the pinned pretrained encoder with a fresh 2,000-update schedule. Global-only and global-plus-masked-patch SSL each use physical and Poisson-only views with paired seeds 0 and 1. The 21 original and 42 verified expansion families supply 4,725 SSL exposures. With batch 32 and the 21-example tail, each run sees 63,857 exposure visits. The approved loader uses 12 workers and 2,500,000,000 cache bytes per worker. Each adapted encoder receives the frozen Stage 2 readout on the original 1,575 labeled frames, scored on the same 525 frames from seven open development families. The 14 fresh validation families remain reserved and the 28 fresh-test families remain sealed.

**Main comparison.** At fixed update **2,000**, compare 63 minus 21 families for each matched objective, view policy and seed using sealed job **62840463**. The report also includes fixed updates 250, 500 and 1,000. Each long run can select update **1,000 or 2,000** by highest AP, then higher F1@0.5, then earlier update. Selected comparisons pair each cohort's own winner. Physical patch minus pretrained and physical patch minus Poisson patch retain their own estimates. Each interval uses 2,000 shared whole-family resamples of the seven development families.

**Duration on 63 families.** Compare update 2,000 to 500 on the same long trajectory. Compare the new and short schedules at update 500 to measure the effect of schedule length at equal update count. Compare long update 2,000 to short update 500 to measure the effect of running each schedule to completion. The short-schedule reference is sealed job **62879096**. Both job inventories, frame identities, detector protocol and bootstrap draw order are checked before training.

**Evidence.** The worker recorded progress under `outputs/runs/v2/stage05-job-62884692/assessment/`. Use the notebook's `expanded-long` preset to replay it. The sealed evidence includes `learning_curves.csv`, `validation_choices.csv`, `paired_contrasts.csv`, `resource_use.csv`, the executed `launcher.sbatch`, `snapshot.json` and `SHA256SUMS`. [Completed job 62884692](reports/v2/stage_05/job_62884692/)

**CPU preflight.** The production design resolved the eight registered runs, both sealed inventories, the full 2,000-update schedules and the matched pretrained scores. Independent reconstruction from detector events covered 32 prior 21-family long fits and eight 63-family short endpoints. Using fixture scores for the upcoming runs, the rehearsal reproduced all 216 paired estimates and rejected an early diagnostic substituted for a selected checkpoint. A CPU run using a small subset of original and expansion examples was interrupted at a mid-epoch diagnostic. It rejected a wrong-horizon resume, completed on a compatible resume and passed the isolated post-seal readback and launcher-byte check. The launcher passed `bash -n`, and Ruff passed at 120 columns. [Reference comparisons](reports/v2/stage_05/cpu_checks/expanded_long_references.log) · [Recovery and isolated readback](reports/v2/stage_05/cpu_checks/expanded_long_resume.log) · [Design and scoring tests](reports/v2/stage_05/cpu_checks/expanded_long_controls.log)

## Stage 5 result for job 62879096

Job 62879096 completed all eight 63-family trajectories and exited `0:0` after **54 min 44 s** on one A100. At the main fixed budget of 500 updates, expanding the SSL cohort from 21 to 63 families lowered mean development AP in all four arms. The paired 95% intervals lie below zero for both global-only arms and for Poisson masked-patch SSL. The physical masked-patch interval includes zero. All four upper bounds are below the prespecified +0.01 absolute AP gain.

The 21 original parents and 42 verified expansion parents supplied 4,725 SSL exposures. Every run started from the pinned pretrained weights and completed the original 500-update schedule. The Stage 2 detector used 1,575 labeled training frames and the same 525 evaluation frames from seven open development families. The 14 fresh validation families remain reserved and the 28 fresh-test families remain sealed. [Run matrix](reports/v2/stage_05/job_62879096/run_matrix.csv) · [Probe frames](reports/v2/stage_05/job_62879096/probe_frames.csv)

The following cohort differences are pooled ranked AP at 2 px in job 62879096 minus the matched score in sealed job 62821461. Intervals use 2,000 common whole-family resamples from the seven open development families. The seed mean averages the paired differences within each draw and is conditional on seeds 0 and 1. [All estimates and paired checkpoints](reports/v2/stage_05/job_62879096/paired_contrasts.csv) · [21-family baseline](reports/v2/stage_05/job_62821461/learning_curves.csv)

**Fixed update 500 (main).**

| SSL objective and views | Seed 0 [95% interval] | Seed 1 [95% interval] | Seed mean [95% interval] |
| --- | --- | --- | --- |
| Global, physical | −0.000700 [−0.001043, −0.000313] | +0.000089 [−0.000144, +0.000319] | −0.000306 [−0.000562, −0.000016] |
| Global, Poisson | −0.000370 [−0.000507, −0.000210] | +0.000057 [−0.000073, +0.000223] | −0.000157 [−0.000255, −0.000050] |
| Global + patch, physical | −0.000293 [−0.000503, −0.000011] | −0.000026 [−0.000221, +0.000175] | −0.000160 [−0.000351, +0.000072] |
| Global + patch, Poisson | −0.000423 [−0.000519, −0.000314] | −0.000099 [−0.000206, +0.000031] | −0.000261 [−0.000339, −0.000161] |

**Fixed update 250.**

| SSL objective and views | Seed 0 [95% interval] | Seed 1 [95% interval] | Seed mean [95% interval] |
| --- | --- | --- | --- |
| Global, physical | −0.000580 [−0.000825, −0.000274] | +0.000142 [−0.000099, +0.000329] | −0.000219 [−0.000391, −0.000010] |
| Global, Poisson | −0.000334 [−0.000437, −0.000201] | +0.000119 [+0.000008, +0.000274] | −0.000107 [−0.000189, −0.000006] |
| Global + patch, physical | −0.000357 [−0.000477, −0.000157] | +0.000122 [−0.000009, +0.000266] | −0.000118 [−0.000240, +0.000054] |
| Global + patch, Poisson | −0.000248 [−0.000346, −0.000112] | +0.000011 [−0.000109, +0.000171] | −0.000119 [−0.000205, +0.000005] |

**Checkpoint-selected.**

| SSL objective and views | Seed 0 [95% interval] | Seed 1 [95% interval] | Seed mean [95% interval] |
| --- | --- | --- | --- |
| Global, physical | −0.000580 [−0.000825, −0.000274] | +0.000142 [−0.000099, +0.000329] | −0.000219 [−0.000391, −0.000010] |
| Global, Poisson | −0.000334 [−0.000437, −0.000201] | +0.000119 [+0.000008, +0.000274] | −0.000107 [−0.000189, −0.000006] |
| Global + patch, physical | −0.000357 [−0.000477, −0.000157] | +0.000118 [−0.000026, +0.000307] | −0.000120 [−0.000245, +0.000051] |
| Global + patch, Poisson | −0.000386 [−0.000503, −0.000208] | −0.000057 [−0.000173, +0.000131] | −0.000222 [−0.000325, −0.000075] |

**AP contrasts within the 63-family cohort.**

| Contrast | Fixed 500 (main) | Fixed 250 | Checkpoint-selected |
| --- | --- | --- | --- |
| Physical patch − pretrained | −0.000034 [−0.000578, +0.000348] | +0.000047 [−0.000549, +0.000494] | +0.000047 [−0.000549, +0.000494] |
| Physical patch − Poisson patch | −0.000121 [−0.000292, +0.000039] | −0.000080 [−0.000273, +0.000096] | −0.000080 [−0.000273, +0.000096] |
| Patch − global, physical | +0.000971 [+0.000566, +0.001365] | +0.000856 [+0.000488, +0.001203] | +0.000856 [+0.000488, +0.001203] |
| Patch − global, Poisson | +0.000825 [+0.000399, +0.001207] | +0.000727 [+0.000350, +0.001079] | +0.000727 [+0.000350, +0.001079] |
| Difference of patch effects, physical − Poisson | +0.000146 [+0.000016, +0.000257] | +0.000129 [−0.000027, +0.000233] | +0.000129 [−0.000027, +0.000233] |
| Physical global − pretrained | −0.001005 [−0.001419, −0.000699] | −0.000809 [−0.001188, −0.000570] | −0.000809 [−0.001188, −0.000570] |
| Poisson global − pretrained | −0.000738 [−0.001201, −0.000437] | −0.000600 [−0.001052, −0.000296] | −0.000600 [−0.001052, −0.000296] |
| Physical global − Poisson global | −0.000267 [−0.000455, −0.000107] | −0.000209 [−0.000371, −0.000087] | −0.000209 [−0.000371, −0.000087] |

All eight 63-family fits selected update 250 by the registered AP, F1@0.5 and earlier-update rule. In the 21-family job, three fits selected 500 (physical patch seed 1 and both Poisson patch seeds). The other five selected 250. Selection therefore changes which baseline checkpoint enters three of the eight cohort differences. [63-family choices](reports/v2/stage_05/job_62879096/validation_choices.csv) · [21-family choices](reports/v2/stage_05/job_62821461/validation_choices.csv)

The common pretrained reference scored **0.109312 AP**. At fixed update 500 the 63-family seed means were 0.109277 for physical patch, 0.109399 for Poisson patch, 0.108306 for physical global and 0.108573 for Poisson global. Both primary AP intervals include zero at both fixed budgets and after selection. Adding patch loss improved AP over global-only SSL for either view policy at both updates on these development families. [Learning curves](reports/v2/stage_05/job_62879096/learning_curves.csv)

**Execution checks.** V2-05A passed. The job-time verifier reproduced 17 fits, eight selections and 108 paired estimates. All 81 fixed-frame replays passed. A separate join of both cohorts’ learning curves reproduced all 24 per-seed cohort AP differences, including the selected results. The snapshot matches attempt `62879096-2fdc678c5675`. Its archived Slurm spool script matches the submitted launcher, SHA-256 `d4be070061898eb7092271ab63371f2e8720bbf85342521172e33e752ca1dc6b`. The job used the approved 12 loader workers and 2,500,000,000 bytes of cache per worker. On the first expanded run (global physical, seed 0), steady wait was 0.054 s/update against 0.049 planned, and the SSL step took 0.444 s against 0.390 planned. [Execution checks](reports/v2/stage_05/job_62879096/checks.csv) · [Job-time verification](reports/v2/stage_05/job_62879096/independent_check.log) · [Snapshot provenance](reports/v2/stage_05/job_62879096/snapshot.json) · [Resource use](reports/v2/stage_05/job_62879096/resource_use.csv)

The post-job CPU rerun of the sealed verifier with `python -I` and CUDA hidden passed all 781 snapshot checksums and reproduced all 108 estimates, including all 36 across-cohort estimates from the two jobs’ detector events. The snapshot is read-only throughout. Both restart-witness updates passed in each of the eight runs. The executed notebook contains three code cells and five figures. [Post-job verification log](reports/v2/stage_05/cpu_checks/job_62879096_postjob_verify.log)

Twenty-four of 34 Stage 5 training rows are complete. The eight 63-family, 2,000-update runs and the two orientation runs remain. Full V2-05B is pending.

## Original submission for the completed 63-family, 500-update comparison

From the project root, submit one shared 40 GB A100, 32 CPUs, account `m5483_g`, with a **90-minute allocation**. Estimated elapsed time is **55–70 minutes** after the job starts. The worker has a 72-minute soft limit, leaving 18 minutes for snapshot publication and verification.

```bash
sbatch slurm/v2_stage05_compare_63_short.sbatch
```

**Timing basis.** Job 62840463 trained 8,000 updates per objective. Step plus loader wait averaged 0.3621 s/update for global and 0.4113 for patch SSL. At 2,000 updates per objective these rates give 25.8 minutes. Its 32 adapted detector fits averaged 27.65 s for extraction, fitting and scoring, giving 7.4 minutes for 16 fits here. The eight trajectories make 88 recovery commits, about 3 minutes at the measured 2.03 s per commit. From worker completion through sealing, job 62840463 took another 6 min 10 s, including about 3 min 37 s for its isolated verification. The elapsed estimate includes startup, the larger SSL working set, restart witnesses, frame replay, I/O and reconstruction of all 16 sealed reference checkpoints. The first measured 63-family wait and step costs will appear in `resource_use.csv`. [Measured resources](reports/v2/stage_05/job_62840463/resource_use.csv) · [Timestamped progress](reports/v2/stage_05/job_62840463/progress.jsonl) · [Verification](reports/v2/stage_05/job_62840463/independent_check.log)

**Training and scoring.** All eight encoders start from the pinned pretrained weights with the full 500-update schedule. The 21 original parents and 42 verified training-expansion parents supply 4,725 SSL exposures. The loader uses 12 workers with 2,500,000,000 bytes of cache each. At batch 32 an epoch has 148 updates including the 21-example tail. Each run sees 15,967 exposure visits. Global-only and global-plus-masked-patch training each use physical and Poisson-only views with paired seeds 0 and 1. The block-2 Stage 2 detector uses the canonical start, the same 1,575 labeled frames and 500 head updates for each adapted fit. All scores use the same 525 frames from the seven open development families. The common pretrained reference uses the frozen detector protocol. The 14 fresh validation families remain reserved and the 28 fresh-test families remain sealed.

**Comparisons.** The main endpoint is pooled AP at 2 px at **fixed update 500**. `paired_contrasts.csv` reports 63 minus 21 families at `fixed_500`, `fixed_250` and `validation_selected` for each objective and view policy. Each row includes both seed differences, their mean and paired 95% intervals for each seed and the mean. The two cohorts share all 2,000 whole-family resamples. The selected rows use each cohort's own best checkpoint per arm and seed by highest AP, then higher F1@0.5, then earlier update. The terms identify every run and checkpoint. The same table retains physical patch minus pretrained, physical patch minus Poisson patch, global controls and patch effects. [Sealed 21-family reference](reports/v2/stage_05/job_62821461/)

**Evidence.** The worker writes live progress to `outputs/runs/v2/stage05-job-<JOB_ID>/assessment/`. The launcher seals `reports/v2/stage_05/job_<JOB_ID>/` with the executed `launcher.sbatch`, its digest in `snapshot.json` and a read-only `SHA256SUMS` inventory. Read `learning_curves.csv`, `validation_choices.csv`, `paired_contrasts.csv`, `family_visits.csv` and `resource_use.csv` alongside `checks.csv` and `stage.json`. On completion the isolated verifier rebuilds scores from detector events, checks all eight selections and reconstructs 108 paired estimates (72 within-cohort and 36 across cohorts, over AP, F1 and P@100). The notebook also displays the main, earlier and selected cohort comparisons separately. A partial job retains its committed update and attempt records. To continue it, export `STAGE05_RESUME_RUN=stage05-job-<ORIGINAL_JOB_ID>` when submitting the same launcher.

**CPU checks passed.** With CUDA hidden, all 11 Stage 5 tests passed across two pytest invocations. The expanded smoke interrupted a real masked-patch trajectory after its first scoring milestone, partway through the epoch. A wrong-cohort resume was rejected with the checkpoint intact. A compatible resume reproduced the uninterrupted suffix, including sample IDs, doses, masks, losses and final model and optimizer digests. The scratch snapshot replayed the selected head and encoder, ran its isolated verifier and preserved the bytes of the supplied spool launcher. The full-size sampler placed updates 250 and 500 at zero-based epoch/batch positions (1, 102) and (3, 56). [Recovery and cross-cohort tests](reports/v2/stage_05/cpu_checks/expanded_recovery_and_contrasts.log) · [Stage 5 compatibility tests](reports/v2/stage_05/cpu_checks/expanded_compatibility.log)

The comparison rehearsal independently rebuilt all 16 short-schedule adapted scores from job 62821461's detector events and paired them with controlled expanded-cohort fixture scores. It checked all 108 estimates, both cohorts' checkpoint choices, per-seed and seed-mean intervals, and rejection of a missing comparison, a substituted reference checkpoint and an altered interval. A separate `python -I` readback passed on the sealed 21-family job, including its inventory, 17 fits, eight winners and 72 paired estimates. Ruff (120 columns) and `bash -n` on the new launcher passed. [Sealed reference readback](reports/v2/stage_05/cpu_checks/expanded_sealed_reference.log)


## Stage 5 result for job 62840463

Slurm recorded `COMPLETED` with exit `0:0` after **2 h 28 min 16 s** on one A100. All eight trajectories started from the pinned pretrained weights and completed 2,000 updates on the original 21 families. The common pretrained detector and 32 adapted fits used the frozen Stage 2 protocol, 1,575 labeled training frames and 525 frames from seven open development families. The job-time verifier reproduced 33 fits, eight selections and 144 paired estimates. All 81 fixed-frame replays passed. The read-only snapshot matches attempt `62840463-cdb20328d51a` and includes the executed Slurm script with its verified digest. [Execution checks](reports/v2/stage_05/job_62840463/checks.csv) · [Independent check](reports/v2/stage_05/job_62840463/independent_check.log) · [Snapshot provenance](reports/v2/stage_05/job_62840463/snapshot.json)

A post-job CPU rerun of the sealed verifier with `python -I` and CUDA hidden verified all 1,585 snapshot checksums, reproduced all 144 estimates and reconstructed the eight short-schedule endpoints from job 62821461. The replay notebook contains three executed code cells and five figures. [Post-job verification log](reports/v2/stage_05/cpu_checks/job_62840463_postjob_verify.log)

At update 2,000 the mean pooled AP at 2 px was **0.109834** for physical patch SSL, **0.109270** for Poisson patch SSL and **0.109312** for pretrained. Physical global and Poisson global reached 0.108876 and 0.108104. Both primary AP intervals include zero at the fixed endpoint and after selection. Adding masked-patch loss improved AP over global-only SSL under both view policies. All these differences were smaller than the prespecified +0.01 practical gain. Both physical arms chose 2,000 for seed 0 and 1,000 for seed 1. Both Poisson arms chose 1,000 for both seeds. [Learning curves](reports/v2/stage_05/job_62840463/learning_curves.csv) · [Checkpoint choices](reports/v2/stage_05/job_62840463/validation_choices.csv)

The tables give absolute AP differences. Brackets show paired 95% intervals over 2,000 whole-family resamples, conditional on SSL seeds 0 and 1. The full contrast file includes all four scored checkpoints, both seeds, F1@0.5 and P@100. [Paired estimates](reports/v2/stage_05/job_62840463/paired_contrasts.csv)

| AP comparison | Fixed update 2,000 | Development-selected |
| --- | --- | --- |
| Physical patch − pretrained | +0.000522 [−0.000528, +0.001500] | +0.000618 [−0.000371, +0.001514] |
| Physical patch − Poisson patch | +0.000563 [−0.000097, +0.001231] | +0.000385 [−0.000221, +0.000965] |
| Patch − global, physical views | +0.000958 [+0.000174, +0.001796] | +0.001040 [+0.000358, +0.001801] |
| Patch − global, Poisson views | +0.001166 [+0.000721, +0.001665] | +0.001108 [+0.000628, +0.001639] |
| Difference of patch effects, physical − Poisson | −0.000208 [−0.000731, +0.000212] | −0.000068 [−0.000511, +0.000312] |
| Physical global − pretrained | −0.000436 [−0.001691, +0.000913] | −0.000422 [−0.001591, +0.000817] |
| Poisson global − pretrained | −0.001207 [−0.001864, −0.000527] | −0.000876 [−0.001438, −0.000293] |
| Physical global − Poisson global | +0.000772 [−0.000010, +0.001750] | +0.000454 [−0.000291, +0.001362] |

| Objective and views | 2,000 − 500 within long, seed 0 | Seed 1 | Within-long mean [95% interval] | Long − short at 500, mean [95% interval] |
| --- | ---: | ---: | --- | --- |
| Global, physical | +0.000238 | −0.000165 | +0.000037 [−0.000589, +0.000699] | +0.000227 [−0.000181, +0.000671] |
| Global, Poisson | −0.000733 | −0.000407 | −0.000570 [−0.000920, −0.000193] | −0.000056 [−0.000242, +0.000166] |
| Patch, physical | +0.000165 | −0.000106 | +0.000029 [−0.000398, +0.000561] | +0.000367 [+0.000034, +0.000785] |
| Patch, Poisson | −0.000620 | −0.000530 | −0.000575 [−0.001013, +0.000003] | +0.000185 [−0.000081, +0.000483] |

Physical patch SSL had a small advantage over its short schedule at update 500. Training from 500 to 2,000 on the long schedule added little mean AP for that arm. Poisson global AP fell over the same interval in both seeds. On the seeded 2 mrad, 420 Å frame, the pretrained detector matched 219 of 707 references. The physical and Poisson patch detectors at update 2,000 each matched 221 for seed 0, with 1,370 and 1,388 false positives, respectively. [Physical patch overlay](reports/v2/stage_05/job_62840463/milestones/core-f21-p21-u2000-global_patch-physical-s0/u002000/panels/55767653-d292-469e-959b-beed66a0d406_a2_d420.png)

The remaining 18 training rows cover the two 63-family core cells and the two orientation runs. The 14 fresh validation families remain reserved for the preregistered comparison. The 28 fresh-test families remain sealed until the Stage 6 selection lock.

## Stage 5 result for job 62821461

Slurm recorded `COMPLETED`, exit `0:0`, in 31 min 14 s on one A100. All eight 21-family, 500-update trajectories completed. The four global trajectories used verified V1 checkpoints and the four patch trajectories trained from initialization. The 17 fresh frozen-encoder head fits used the same 1,575 labeled training frames. Each fit was scored on the same 525 clean frames from seven open development families. The snapshot and attempt `62821461-e3a9c87a82d2` agree. All 721 snapshot checksums matched on readback and every snapshot file and directory is read-only. The post-job CPU rerun of the sealed `stage05_verify.py` with `python -I` and CUDA hidden reproduced the scores for all 17 fits, eight milestone selections and 72 paired estimates. All 81 fixed-frame replays passed. The saved notebook replay contains three executed code cells and five figures. [Execution checks](reports/v2/stage_05/job_62821461/checks.csv) · [Job-time independent check](reports/v2/stage_05/job_62821461/independent_check.log)

At update 500, mean pooled AP at 2 px was 0.109312 for pretrained DINO, 0.109437 for physical patch SSL, 0.109660 for Poisson patch SSL, 0.108612 for physical global SSL and 0.108730 for Poisson global SSL. Physical patch F1@0.5 was 0.190515 and P@100 was 0.360248, compared with 0.190186 and 0.360705 for pretrained. Across all 17 fits the learned head exceeded the vacuum-probe template (0.075343 AP), its mean training map (0.060871–0.061901), and its wrong-frame control (0.043284–0.043409). On the seeded 2 mrad, 420 Å frame with 707 references, pretrained matched 219 centers, physical patch seed 0 matched 210 and Poisson patch seed 0 matched 214 at update 500. [Learning curves](reports/v2/stage_05/job_62821461/learning_curves.csv) · [Seeded physical patch panel](reports/v2/stage_05/job_62821461/milestones/core-f21-p21-u500-global_patch-physical-s0/u000500/panels/55767653-d292-469e-959b-beed66a0d406_a2_d420.png)

The entries below give absolute AP differences and paired 95% intervals from 2,000 whole-family resamples conditional on SSL seeds 0 and 1. For the selected column, physical patch chose updates 250 and 500 for seeds 0 and 1, Poisson patch chose 500 for both, and both global arms chose 250 for both. [All per-seed differences and intervals](reports/v2/stage_05/job_62821461/paired_contrasts.csv) · [Milestone choices](reports/v2/stage_05/job_62821461/validation_choices.csv)

| Contrast | Fixed update 250 | Fixed update 500 | Development-selected |
| --- | --- | --- | --- |
| Physical patch − pretrained | +0.000165 [−0.000561, +0.000654] | +0.000126 [−0.000628, +0.000604] | +0.000167 [−0.000550, +0.000628] |
| Physical patch − Poisson patch | −0.000081 [−0.000246, +0.000014] | −0.000223 [−0.000430, −0.000071] | −0.000182 [−0.000340, −0.000067] |
| Patch − global, physical views | +0.000754 [+0.000428, +0.001045] | +0.000825 [+0.000466, +0.001160] | +0.000756 [+0.000456, +0.001014] |
| Patch − global, Poisson views | +0.000738 [+0.000373, +0.001100] | +0.000930 [+0.000540, +0.001303] | +0.000841 [+0.000503, +0.001168] |
| Difference of patch effects, physical − Poisson | +0.000016 [−0.000155, +0.000178] | −0.000105 [−0.000340, +0.000096] | −0.000085 [−0.000249, +0.000056] |
| Physical global − pretrained | −0.000589 [−0.001122, −0.000274] | −0.000699 [−0.001283, −0.000320] | −0.000589 [−0.001122, −0.000274] |
| Poisson global − pretrained | −0.000492 [−0.000986, −0.000216] | −0.000581 [−0.001144, −0.000270] | −0.000492 [−0.000986, −0.000216] |
| Physical global − Poisson global | −0.000097 [−0.000236, +0.000011] | −0.000118 [−0.000296, +0.000023] | −0.000097 [−0.000236, +0.000011] |

Physical patch SSL gave no clear gain over pretrained DINO on this cohort. Poisson patch SSL had a small AP advantage over physical patch SSL at 500 and after milestone selection. Adding patch loss improved on global-only SSL under either view policy. Both global-only arms scored below pretrained, and every AP interval above fell below the prespecified +0.01 gain.

Job 62840463 subsequently tested duration at this fixed training population. The verified matrix estimates 2.175 GPU-h for this cell. The submission estimate below also accounts for scoring, checkpoint I/O and verification using job 62821461’s measurements. [Run matrix](reports/v2/stage_05/job_62821461/run_matrix.csv) · [Resource measurements](reports/v2/stage_05/job_62821461/resource_use.csv)

## Original submission for the completed 21-family, 2,000-update comparison

Iman submitted job 62840463 from the project root with

```bash
sbatch slurm/v2_stage05_compare_long.sbatch
```

The eight rows cross global and global-plus-masked-patch SSL, physical and Poisson-only views, and seeds 0 and 1. Each starts from the pinned pretrained weights with its full 2,000-update schedule. Each uses the same 21 original families, batch 32, seven-example tail and eight data workers. The frozen Stage 2 protocol `v2r1-affine_b02-e020` uses the original 1,575 labeled training frames and 525 clean frames from seven open development families. There are 32 fresh adapted milestone fits and one common pretrained reference. The 14 fresh validation families are reserved for the preregistered comparison. The 28 fresh-test families stay sealed until the Stage 6 lock.

Updates 250 and 500 are diagnostics. Each arm and seed selects from 1,000 and 2,000 by highest clean pooled AP at 2 px, then higher F1@0.5, then earlier update. The two primary AP comparisons are physical patch minus pretrained and physical patch minus Poisson patch. The report retains all four fixed checkpoints, the selected results and the global controls.

In `paired_contrasts.csv`, `same_long_trajectory` is update 2,000 minus 500 of the same run. `long_minus_short_at_500` is the long schedule minus the sealed 500-update schedule at update 500, for the same objective, view and SSL seed. Each includes both seed differences and a mean with a 95% interval over 2,000 common whole-family draws. The isolated verifier reconstructs the short endpoints from the pinned job 62821461 detector exports and the long endpoints from the new exports. It checks the first 500 paired data visits, distinct schedules, both contrast directions and complete coverage of all 144 estimates.

**Elapsed estimate: 2 h 35 min to 3 h on one A100-SXM4-40GB.** Job 62821461 recorded 0.446 s/update including loader wait for the historical global runs and 0.419 s/update for the newly trained patch runs. At 8,000 updates per objective that gives 115 minutes. The 32 adapted fits add about 15 minutes at 27.3 s each. The first job spent 94 s in 44 recovery commits and about four minutes after the worker completed. The estimate includes the longer job’s 328 commits, restart checks, milestone I/O, replay and independent reconstruction of both schedules. The launcher requests 32 CPUs and 3 h 30 min, with a 185-minute worker budget and 25 minutes reserved for publication and verification. Queue time is additional. [Measured timings](reports/v2/stage_05/job_62821461/resource_use.csv) · [Progress timestamps](reports/v2/stage_05/job_62821461/progress.jsonl)

Live results are in `outputs/runs/v2/stage05-job-<jobid>/assessment/`. The job publishes `reports/v2/stage_05/job_<jobid>/` with `paired_contrasts.csv`, `validation_choices.csv`, `independent_check.log`, the executed `launcher.sbatch`, its digest in `snapshot.json`, and `SHA256SUMS`. To resume after an interruption, submit the same launcher with `STAGE05_RESUME_RUN=stage05-job-<original-jobid>` in the environment. The recovery attempt keeps the original training plan and publishes a separate job snapshot.

**CPU preflight passed.** All nine Stage 5 tests, Ruff and both batch-script syntax checks passed. The production metadata check constructed the eight full schedules and confirmed that every row requires fresh SSL. A reduced global optimizer ran three real updates on a 2,000-update schedule, rejected a 500-update restore, and reproduced two updates after restart. A separate eight-update patch fixture used the public compare/resume path. It recovered from an interruption at update 2, replayed its selected head and encoder, and published the exact supplied batch script. The duration fixture paired all eight real short endpoints with synthetic long endpoints. Independent reconstruction checked AP, F1 and P@100, both seeds and interval endpoints, and rejected missing rows, swapped seeds and altered bounds. Job 62840463 produced the scientific long-run estimates reported above. [CPU preflight record](reports/v2/stage_05/cpu_checks/long_preflight.log)

## Original submission instructions for the completed first comparison

From `/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset` submit

```bash
sbatch slurm/v2_stage05_compare.sbatch
```

The job requests one A100-SXM4-40GB, 32 CPUs, shared QOS, account `m5483_g` and two hours. It uses `/pscratch/sd/i/iman/0_conda/DINOexploraNewDataset` and the `dinoexplora-newdataset` kernel. The run ID is `stage05-job-<jobid>`.

**What runs.** The eight assigned rows cross global DINO + KoLeo and global + same-view masked-patch SSL with Poisson-only and physical quartets, for paired SSL seeds 0 and 1. All use the 21 archived parent families, 1,575 logical exposures, batch 32 with the seven-example tail, eight workers and 2.5 GB of cache per worker. The verified Stage 4 settings give patch weights 0 and 1. The short schedule spans 500 updates from initialization. Both EMA milestones, at 250 and 500, get scored.

**Checkpoint eligibility.** The CPU preflight matched all four V1 global runs to the original training plan, sampler, precision, schedule arrays, optimizer clock and both pinned EMA files per run. The worker repeats these checks and records its decision for each trajectory. It trains any ineligible row from initialization. Stage 4 job 62784980 supplies training QA. The Stage 2 snapshot comparison found small global-SSL AP losses against pretrained and intervals spanning zero for physical versus Poisson. Those scores supply historical context. The new job fits all eight global milestone heads and all eight patch milestone heads afresh.

**Detector and endpoints.** The common step-zero reference is the pinned pretrained DINO encoder. The worker fits it once per detector protocol and checks it against the verified Stage 2 pretrained head and AP. Each of the 17 evaluations uses `v2r1-affine_b02-e020`, canonical initialization, the original 1,575 labeled training frames, the training-derived positive weight, order seed 29, head seed 17 and 500 head updates. All 525 clean development frames across seven families are scored. The primary endpoint is pooled ranked AP at 2 px. F1@0.5, P@100, the vacuum-probe template, mean training map, wrong-frame scores and the same seeded frame overlays accompany it.

**Comparisons.** The first cell estimates physical patch minus pretrained, physical patch minus Poisson patch, patch minus global in each view policy, the difference of the two patch effects, and the global controls. Each fixed update and the validation-selected milestones are reported separately. Each seed and arm selects highest clean AP, then higher F1@0.5, then the earlier update. The report keeps every candidate and both seeds' differences. The 95% intervals use 2,000 common whole-family draws, pooling scores within each draw and averaging paired seed differences. They measure development-family uncertainty conditional on these two seeds. Each AP interval is compared with zero and +0.01 absolute AP.

**CPU checks passed.** Ruff passed at 120 columns, the launcher passed `bash -n`, and 53 relevant CPU tests passed. The six Stage 5 tests also passed on a final rerun. With CUDA hidden, a four-update physical patch fixture used real archived inputs, reduced projection heads and one detector update per fit. The two updates following a mid-epoch recovery commit matched the uninterrupted branch bit for bit on IDs, doses, masks, losses, student/EMA state and AdamW. An injected interruption at update 2 preserved the failure record. A mismatched horizon was rejected with the checkpoint pointer unchanged, and the matching resume completed update 4. Stage 5 uses Stage 4's deterministic kernels for the disposable restart comparison and continues scientific training from the original committed state.

The isolated verifier recovered AP, F1, P@100 and both learned-head controls for the three shortened fits. Strict reload reproduced the fixed-frame heatmaps and TP/FP/FN counts. The CPU notebook replay executed three cells and displayed five figures in the registered kernel. All 116 scratch snapshot checksums and read-only permissions passed, and the live training checkpoint and both EMA snapshots retained their pre-replay hashes. These checks use a reduced fixture. The A100 comparison and its scientific intervals await Iman's submission. [CPU check ledger](reports/v2/stage_05/cpu_checks.csv)

**Cost.** The verified matrix gives **0.5714 GPU-h** before reuse for this cell and **5.6421 GPU-h** for all 34 rows. The SSL plan charges 0.39 s per global update or 1.13 times that for patch, plus 0.049 s of loader wait once per update. Eligible global reuse removes approximately 0.244 GPU-h from the first cell. Allow roughly **50–85 minutes elapsed** including scoring, replay, independent reconstruction, checkpoint I/O and startup. The launcher allows 105 minutes for scientific work and reserves the rest of its two-hour allocation for publication. `resource_use.csv` records loader wait and update time separately and identifies historical V1 timing. Expanded runs use 12 workers with the same cache and report steady-state wait and step deviations from plan.

**Evidence to return.** Send the Slurm job ID. Live records are under `outputs/runs/v2/stage05-job-<jobid>/assessment/`. A successful job publishes `reports/v2/stage_05/job_<jobid>/` read-only with `SHA256SUMS`. At its top level are `checks.csv`, `stage.json`, the 34-row `run_matrix.csv`, `learning_curves.csv`, `validation_choices.csv`, `paired_contrasts.csv`, `resource_use.csv`, `family_visits.csv` and `replay.csv`. The snapshot includes both seeds' step logs, training identities, schedule arrays, recovery states, fit histories, encoder and head identities, exports, figures, progress history and a CPU-executed notebook replay. The checks in `stage.json` describe execution. The contrast table records direction and practical size, including losses and inconclusive intervals.

**Verification after submission.** First check the snapshot checksums, worker exit, attempt ID and `snapshot.json`. The launcher runs the saved `stage05_verify.py` with `python -I` and CUDA hidden. It rebuilds training pairing, head-fit order, absolute scores, family resamples, milestone winners and paired intervals from the saved evidence. On return, re-run it against the sealed snapshot, inspect its seeded overlays, and report each comparison with its interval. The first cell can satisfy V2-05A. The complete V2-05B needs the remaining cohort and duration evidence. Failed attempts retain their reason and committed update. To resume an interrupted job, set `STAGE05_RESUME_RUN=stage05-job-<original-jobid>` when submitting the same launcher. It writes a separate job snapshot.

**Design remaining after job 62821461.** At that point, 26 training rows remained. Job 62840463 subsequently completed the eight long 21-family rows. The 63-family core adds the 42 training-expansion parents and keeps the detector fit fixed. Long runs build a 2,000-update schedule at initialization, select from 1,000 and 2,000, and compare 500 to 2,000 on the same trajectory. The 62-pool orientation arm uses the original 21 families, physical patch SSL and both seeds at 500 updates, with its matching core cell as reference. mp-1027278 contributes its parent and [2 2 1]. The expanded-label comparison will refit every encoder on the same expanded labels. Register cohort, horizon, detector, labeled set, arms, seeds and selection rule before using the 14 fresh validation families for confirmation. All 28 fresh-test families stay reserved and unmaterialized until the Stage 6 lock. Stage 8 live GPU acceptance also awaits an operator run.


## Decisions after Stage 4 (Iman, 2026-12-06)

1. **mp-1027278: option 1.** The 41 zone axes that `v2-orient-v1` selected are accepted.
   - mp-1027278 keeps its one qualifying axis, [2 2 1] (`3a0a7fc5…`, 10.0°).
   - The orientation experiment has **62 pools over 21 families**: 20 families × 3 orientations, and mp-1027278 × 2 (its parent included).
   - The shortfall is a documented deviation, recorded in the config as `data_plan.bulk.accepted_shortfall: {mp-1027278: ["2,2,1"]}`. `generate --scope bulk` refuses any other shortfall.
   - `v2-orient-v1` is unchanged.
2. **`planning.assumptions`: approved and applied.**
   - `patch_cost_factor` goes from 1.3 to **1.13**.
   - Two keys are new: **`ssl_step_s: 0.39`** and **`data_wait_s: 0.049`**. The previous plan (Stage 3) priced SSL at V1's evidence step of 0.365 s (Stage 0), with no wait.
   - Planning rule (`dataplan.run_matrix`): seconds per update = `ssl_step_s` × `patch_cost_factor` for global+patch runs (× 1 for global runs), then + `data_wait_s` once per update for every run.
   - The run matrix becomes 0.346 + (20,000 × 0.39 + 21,000 × 0.39 × 1.13 + 41,000 × 0.049)/3600 = **5.64 GPU-h**. Stage 3 had 5.14.
   - The bulk matrix, `plan_data`, smoke planning, and the Stage 0 SSL budget use the approved clock for new forecasts. Stage 4 reads the historical patch factor from the verified Stage 3 matrix for its reproduction check. The frozen evidence retains the original rates.
3. **Stage 5 loader settings approved on December 6.**
   - The 63-family runs use **12 workers, each with a 2.5e9 B cache**. Stage 4 measured 2.27 GB of private memory per worker, giving an estimated 27 GB across 12 workers within the 60 GB limit.
   - The 21-family runs keep V1's 8 workers.
   - The setting is `planning.loader` in the config. Stage 5 implements it and checks the first 63-family run's logged wait and step time.

`cohort.version` stays `v2-cohort-v1`. The frozen `v2-cohort-v2` and `v2-orient-v1` files are unchanged.

## Stage 3 bulk: the command (Iman, one GPU job)

Iman submitted job 62815247 from the project root using the command below. The 28 fresh-test families stay reserved for Stage 6.

```bash
sbatch slurm/v2_stage03_bulk.sbatch
```

### Result of bulk job 62815247 (2026-12-07)

Slurm recorded a successful exit on `nid001056` after **50 min 9 s** on one A100-SXM4-40GB, from 07:23:55 to 08:14:04 PST. Generation took 35 min 47 s, `prepare_probes` took 12 min 45 s, and the notebook took 33 s. All **11/11 V2-03B checks passed**.

| Pool scope | Pools | Fields | Stacks | Views |
| --- | ---: | ---: | ---: | ---: |
| Training expansion | 42 | 168 | 630 | 15,750 |
| Extra orientations | 41 | 164 | 615 | 15,375 |
| Fresh validation | 14 | 14 | 42 | 1,050 |
| **Total generated** | **97** | **346** | **1,287** | **32,175** |

The 21 archived parents and 41 new orientations give 62 orientation pools over the same 21 families. Twenty families have three orientations each. mp-1027278 has its parent and [2 2 1]. The job wrote 41 read-only oriented structures, labelled all 1,050 fresh-validation frames and left all 28 fresh-test families reserved.

**Effective-angle A7.** Increasing the semiangle by 5% excluded **624 accepted labels across 166 of 6,225 real frames** in 10 pools. All 624 centres lay in the annulus between the two beam masks. No labels were gained, and all retained labels were identical. The three constructed peaks also each lost exactly one label.

| Nominal → effective angle (mrad) | Real frames checked | Annulus candidates | Changed labels | Affected frames |
| --- | ---: | ---: | ---: | ---: |
| 1 → 1.05 | 2,075 | 0 | 0 | 0 |
| 2 → 2.10 | 2,075 | 100 | 100 | 25 |
| 4 → 4.20 | 2,075 | 524 | 524 | 141 |
| **Total** | **6,225** | **624** | **624** | **166** |

**Measured resources.** Slurm allocated 0.836 GPU-h and 26.75 CPU core-h and recorded 3.84 CPU-h of process time. The generation routine used 0.585 GPU-h of wall time including setup, compared with the 0.405 GPU-h forecast. The mean potential build took 3.81 s against the smoke estimate of 2.09 s. The stacks occupy 25.654 GB, the 41 oriented structures and sidecars 0.175 GB, and the A7 database 0.231 GB. The run matrix using the approved SSL timings totals 5.64 GPU-h.

**Independent verification passed 26/26 checks.** The isolated CPU checker rehashed every stack, rebuilt all 41 oriented structures atom by atom and checked the fresh-validation and training frame records against the A7 cache. On each of the 6,225 raw slot-3 planes it ran the original A7 detector at both semiangles and reproduced the losses and all retained labels. It also verified the three constructed cases and the executed notebook’s 12 code cells and eight figures. [Independent check log](reports/v2/stage_03/verified_job62815247/independent_check/verify_stage03_bulk.log)

The read-only verified copy contains all 86 files from the job snapshot, the original checksum list as `job_SHA256SUMS`, and the independent script and log. All 89 entries in its new `SHA256SUMS` matched when re-read after publication. The saved config also matched the project config. The frozen cohort, prior verified Stage 3 and Stage 4 evidence, and both original smoke XYZ files and their sidecars retained their recorded digests. [Verified bulk evidence](reports/v2/stage_03/verified_job62815247/)

### Submission settings and original estimates

- **Resources:** one A100-SXM4-40GB (`gpu&hbm40g`), shared QOS, 32 CPUs, 1 GPU, `--time=01:30:00`, `-A m5483_g`, `singleton`. `generate` refuses any other GPU, because its rates are compared with the smoke's.
- **Scope:** 97 new pools, 346 fields, 1,287 stacks and 32,175 views, all with V1's generator (partial-thermal draw 0, ρ 0.95, master seed 20261129, α 1/2/4 mrad, 25 depths).
  - **Training expansion:** 42 families, physical quartets (4 fields, 15 stacks each).
  - **Orientation experiment.** The 41 extra zone axes each supply a quartet. On the first run the job writes all 41 oriented structures read-only under `structures/v2-orient-v1/<parent>/`. The two existing smoke structures belong to a different parent in the training expansion. V1's archive supplies the 21 parent quartets for this experiment.
  - **Fresh validation:** 14 families, field 0 × α 1/2/4 at nominal optics (3 stacks each), labelled in the job.
  - **Fresh test (28 families):** reserved; no stack and no label.
- **Estimate:**

  | | Stage 3 plan (bulk + reserved fresh test) | This job (bulk only) |
  | --- | --- | --- |
  | GPU-h, generation at the smoke's rates | 0.43 | **0.40** (346 × 2.09 s + 1,287 × 0.564 s, about 0.405 GPU-h including the smoke's measured overhead) |
  | CPU-h, A7 labels of the nominal frames + structures | 0.30 | **0.24**, plus about **0.67 core-h** for the V2-03B re-run (effective angle at every depth, survival) |
  | GB | 27.3 | **25.7** of stacks, plus the oriented structures, A7 cache, reports and snapshot |

  - **Wall time:** about **45–55 min**. `generate` takes about 27 min (24 min of GPU compute, a 34 s plan rebuild, specimen loads), `prepare_probes` about 12–18 min, the notebook about 3 min.
  - **Allocation:** 45–55 minutes on one GPU and 32 CPUs corresponds to **0.75–0.92 allocated GPU-h and 24–29 allocated CPU core-h**. A7 uses up to 30 worker processes.
- **Exit status.** A successful job requires passing V2-03A and V2-03B, executing the notebook and publishing the read-only snapshot. When V2-03B records a failed check, the launcher retains the evidence and returns the failure.
- **Where the job stops:**
  - **Before generation:** the launcher checks the approved configuration, the exact verified plan and smoke folders, their PASS rows and their `SHA256SUMS`. It refuses an existing `job_<id>/` and redirected output paths.
  - **In `generate`, before writing any stack:** another GPU; the frozen `v2-cohort-v2` files do not reproduce; or the recomputed plan differs from the verified one. "The plan" means the orientation candidates and parents, the shortfall, the training-expansion and fresh-validation pools of `matched_views.csv`, and each pool's role.
  - **During generation:** an existing stack written with another identity, or an oriented XYZ with other bytes.
  - **In `prepare_probes`:** a write-once fingerprint that exists with other bytes.
  - **Either action stopping before its record is written:** the launcher stops too, with no notebook and no snapshot. Return the job log, `reports/v2/stage_03/v2-stage03-bulk_<id>.out`.
  - **Resubmitting after a time-out** is safe: complete stacks are reused by identity, and stored A7 records are kept.
- **Submit with sbatch only.** Do not run the actions or the notebook on a login node. Do not re-run or save `notebooks/v2/v2_stage03_bulk_check.ipynb` in VS Code afterwards. Open the executed copy in `job_<id>/bulk/` instead.
- **Launcher steps:**
  1. The refusals above.
  2. Preflight: `nvidia-smi`, `sha256sum -c` of the backbone weights, versions, `nproc`, and the memory limits (Slurm variables, the cgroup's `memory.max` and `memory.high`, `free`).
  3. `generate --scope bulk`, through `srun`.
  4. `prepare_probes --scope bulk`, through `srun`.
  5. The notebook, executed into `reports/v2/stage_03/bulk/`.
  6. A summary print.
  7. Publish the read-only `reports/v2/stage_03/job_<id>/` with `SHA256SUMS`. It contains the bulk report tree, executed notebook, log, exact configuration, manifest, generation record, three fingerprints and 41 structure sidecars. Report files, the manifest and the generation record must postdate this job's start marker. Both action records must name this allocation. Reused write-once files must be read-only and match the digests established during this job. The launcher validates the copied bytes before renaming the completed snapshot into place.

**What `prepare_probes --scope bulk` checks.** It runs the smoke's V2-03B checks on the bulk data, with the smoke's settings: depths 60/260/500 for survival and hardness, 200 moment replicas, the 2 px match radius. Labels go into the bulk's own A7 cache. The pass rows (11):
1. Field and target digests: every file re-hashed; the manifest valid; pool shape 4/15/4 for quartets and 1/3/1 for the fresh validation; slot 1 on one field; oriented XYZ bytes.
2. Scopes, roles and splits equal the verified plan. The fresh test is absent. The orientation experiment has 62 pools over 21 families, and each parent has its 375-view V1 quartet.
3. Coordinate registration.
4. V1's sampler rules on every realized batch.
5. Dose moments within 5 SE.
6. Physical own distance above the Poisson-only own distance.
7. Same-specimen retrieval at V1's noise-study bar. The rivals are all 104 training pools (V1's 21 and the bulk's 83), so the bar is stricter than in the smoke, which had 26 rivals. A miss is reported, not tuned.
8. **A7 at the effective angle, at all 25 depths of every training pool and α:** 6,225 frames, against the smoke's 54. Only eligible candidates between r_DB(α) and r_DB(1.05 α) may change, and the kept centres must be identical.
9. **Constructed annulus case.** At each of 1, 2 and 4 mrad, a σ = 1 px peak planted in the annulus must produce one nominal label and lose it at 1.05 times the nominal angle.
10. The provisional training-only target weight (6,225 frames).
11. The fresh validation labelled (1,050 frames).

`annulus_summary.csv` gives counts at each angle and overall. `changed_labels` counts lost, gained and modified accepted centres. `frames_changed` counts the affected frames once each. The log, notebook and V2-03B report give both totals alongside the annulus candidate count. If the real total is zero, `constructed_annulus.csv` shows the positive control. Its 1, 2 and 4 mrad frames each contain a Gaussian peak at a detector offset of (2, 3), (2, 6) and (8, 8) px respectively. Each peak lies inside its annulus and must disappear when the beam radius increases.

**Expected outputs**
- **Under the V2 data root:**
  - `bulk/v2-bulk-v1/`: `sim/<uuid>/draw0/rho0.95/field<k>/<condition>/…_training.h5` with sidecars, `manifest.parquet` (`v2-bulk-manifest-v1`, column `scope`) and `generate.json`;
  - `structures/v2-orient-v1/<parent>/<uuid>.{xyz,json}`, 41 of each, read-only;
  - `labels/bulk/v2-bulk-v1/`: the A7 cache `a7/`, plus `frames.csv`, `validation_frames.csv` and `target_weight.json`, written once and read-only.
- **`reports/v2/stage_03/bulk/`:**
  - checks: `checks.csv`, `stage.json` (V2-03A carried, V2-03B; decisions, rates, costs, timing), `bulk_checks.csv`;
  - tables: `digests`, `scope_checks`, `orientation_experiment`, `registration`, `frames`, `validation_frames`, `field_pairs`, `peak_survival`, `eligibility_effective_alpha`, `annulus_summary`, `constructed_annulus`, `subset_views`, `retrieval`, `input_space_summary`, `hardness`, `count_moments`, `saturation`, `orientation_distances`, `panels`, `generation_costs` (rates v1 / smoke / bulk), `run_matrix` (planning rule) as `.csv`;
  - generation records: `generate.json`, `bulk_{stacks,structures,pools}.csv`, `quartet_examples.npz`;
  - 8 figures and the executed notebook.
- **`reports/v2/stage_03/job_<id>/`** (read-only) and the job log.
- **Untouched:** the smoke's `reports/v2/stage_03/{checks.csv, stage.json, smoke/}`, its manifest and its A7 cache.

**Evidence returned.** Iman supplied job ID 62815247. The launcher saved the Slurm output, notebook, tables and data fingerprints in [the original job snapshot](reports/v2/stage_03/job_62815247/).

**How the agent verifies**
1. Run `sha256sum -c SHA256SUMS` inside `job_<id>/` and verify the read-only modes.
2. From the project root run `/pscratch/sd/i/iman/0_conda/DINOexploraNewDataset/bin/python -I reports/v2/stage_03/independent_check/verify_stage03_bulk.py reports/v2/stage_03/job_<id>`. The checker loads the pinned original builder and A7 detector directly. It checks:
   - the snapshot, V2-03A/B, and the decisions, in the config and in `stage.json`;
   - that the verified plan and smoke folders and the frozen cohort files are unchanged;
   - every stack, re-hashed with its `dataPots` digest, probe, q grid, depths and centroid;
   - scopes, roles and splits against the verified plan, with no fresh-test family;
   - the 62-pool orientation experiment against the V1 clean manifest;
   - all 41 oriented XYZ, rebuilt with the original builder;
   - the fingerprints, training and validation frame keys and accepted counts against the read-only A7 cache, `pos_weight` and keyed panels;
   - retrieval, hardness, saturation, counts and moments;
   - the effective-angle table against all 6,225 raw slot-3 target planes with the original 17_DINOexplora A7 detector at both angles, including the retained labels, lost site coordinates, per-angle counts and the three constructed cases;
   - the bulk rates, costs and bulk-scope totals;
   - the run matrix at 0.39 × 1.13 + 0.049;
   - the figures and notebook.
3. Then `job_<id>/` (its digests kept as `job_SHA256SUMS`) and `independent_check/` go into a read-only `verified_job<id>/`, and this file is updated.

### CPU rehearsal and quick checks (2026-12-07)

With `CUDA_VISIBLE_DEVICES=` and isolated scratch data, both bulk CLI actions ran on one expansion pool, the mp-1027278 [2 2 1] pool and one fresh-validation pool. Generation reproduced all 41 selected axes over the 21 parents and reused all 33 scratch stacks by identity (9 fields, 825 views). The initial rehearsal had generated 18 of those stacks and reused 15. The repeat took 46 s for generation and 313 s for the checks with three CPU workers.

- All five digest checks and all 33 stack registrations passed. The existing A7 cache supplied 150 nominal training frames and 75 validation frames. The effective-angle check passed on all 150 real slot-3 frames, with **0 annulus candidates and 0 changed labels**. The closest eligible candidate was 3.540 px from the annulus. Each of the three constructed peaks lost exactly one label.
- The scratch run carried V2-03A PASS and passed 10 of the 11 V2-03B checks. The full-cohort check correctly returned FAIL for three pools. The isolated `python -I` checker passed 21/26 checks, including the raw A7 planes, cache records and constructed cases. Its five refusals required a full GPU run, the production configuration, 97 new pools, all 62 orientation pools and a passing full-cohort check.
- The `dinoexplora-newdataset` notebook executed all 12 code cells and rendered eight inline figures. All 46 entries in the read-only scratch snapshot matched `SHA256SUMS`. The frozen production cohort and the verified Stage 3 plan, Stage 3 smoke and Stage 4 evidence also matched their existing digests.
- A separate scratch copy reproduced the sidecar bookkeeping from a restart midway through one field. Generation counted four physical fields and five potential builds, and correctly reported reusing all 15 stacks and the frozen XYZ.
- Ruff passed with a 120-character limit, as did the launcher syntax check. All **111 CPU tests passed** in 150 s across Stages 0–4, generation, labels and A7, including all 23 bulk-specific cases. The existing Stage 4 loader test emitted four Python `fork` deprecation warnings. The production results cover 6,225 real frames. [Bulk annulus counts](reports/v2/stage_03/verified_job62815247/bulk/annulus_summary.csv)

## Verification of the Stage 4 job (2026-12-06)

Iman submitted job 62784980. It ran on nid003312 (A100-SXM4-40GB, weights hash OK) from 19:10 PST: **16 min 07 s, 0.27 GPU-h** (the 32 allocated cores: 8.6 core-h). `verify_ssl` took 845 s, the notebook 92 s. It exited 0 with **V2-04A PASS and V2-04B PASS**.
- **Phases:** fixtures 3.5 s, check batches and QA 28.6 s, parity 21.4 s, gradients 7.1 s, preflight 6.9 s, pilot 520.5 s, loader benchmarks 220.0 s.
- **Storage:** checkpoints 1.2 GB in `outputs/runs/v2/stage04-verify-ssl-v1/job_62784980/`; `reports/v2/stage_04/` holds the live files, `job_62784980/` (55 MB) and `verified_job62784980/` (37 MB). Nothing was written under the V2 data root.

**Integrity.** `sha256sum -c` passes on all 53 files of `job_62784980/`, and every file is read-only. The executed notebook has 13 code cells, 10 images and no error output.

**Independent check** (`verified_job62784980/independent_check/verify_stage04.py`, `python -I`, no package import): **22/22 pass**.
- **Arithmetic:** the hand fixture, the Sinkhorn targets in NumPy (local == pinned gloo; float64 within 1.7e-7), and the real tail batch: 7 examples, 76–77 masked tokens each, 538 in all; targets within 6.5e-10 of NumPy; loss 8.467908 vs 8.467907.
- **Timing:** the exclusions (204 of 1,000 rows), the patch factor and its bootstrap interval, the control mean and every run-matrix row, total and closed form, re-derived. The matrix reproduces Stage 3's 5.142278 GPU-h at V1's step and ×1.3.
- **Batches and logs:** batch identities and schedules equal V1's physical_fixed seed-0 logs at all 500 updates of both arms; the pilot's 32 worker caches add up; the benchmark rates, hit rates and implied waits were recomputed from the per-batch rows.

**Frozen copy:** `reports/v2/stage_04/verified_job62784980/`, read-only. It holds the job's files, with its digests kept as `job_SHA256SUMS`, plus `independent_check/` (script and log); its own `SHA256SUMS` covers 56 files.

**Parity with V1 (V2-04A).** With deterministic kernels (SDPA math backend and `torch.use_deterministic_algorithms`), V1 repeats itself bit for bit at updates 30–31, and **the V2 control equals V1 bit for bit**: loss, all 27 logged scalars, all 114 gradients, the post-step student and EMA teacher, and the model and optimizer digests. With the default kernels, V1 does not repeat itself:
- at update 30, 1 of 27 logged scalars and 64 of 114 gradient tensors differ between two identical V1 runs (max 1.0e-4 and 5.5e-4); at update 31, 18 and 113 (max 2.8e-3 and 3.6e-3);
- the V2 control differs from V1 in exactly the same counts, and by no more than the repeat (max 2.1e-3 and 2.9e-3 at update 31).

So the default-mode differences come from nondeterministic GPU kernels in the backward pass, in V1 itself; the V2 code adds none. The job cannot separate the fused SDPA backward from the other atomic-add kernels, because deterministic mode switches both. cuBLAS kept V1's default workspace, and it repeated bitwise.

**Training and QA (V2-04B).**
- **Restart:** into a fresh trainer at update 250, 13/13 checks (control) and 15/15 (patch), all bitwise.
- **Losses** (epoch means, updates 0–49 → 450–499): control 10.98 → 10.65; patch arm global + patch 19.26 → 18.80, patch term 8.28 → 8.14 (ln 4,096 = 8.32). Teacher entropy 10.78 → 10.62 in both arms.
- **Spatial QA at 0 / 250 / 500** (no collapse or absolute-position flag in either arm):

  | Metric | control 0 → 250 → 500 | patch 0 → 250 → 500 |
  | --- | --- | --- |
  | aligned top-1 (slot 0 vs 1–3) | 0.766 → 0.738 → 0.734 | 0.766 → 0.728 → 0.721 |
  | between-material same-index top-1 | 0.277 → 0.253 → 0.253 | 0.277 → 0.246 → 0.243 |
  | shifted 1 patch: content / position top-1 | 0.856 / 0.054, unchanged | 0.856 / 0.054 → 0.855 / 0.054 |
  | CLS effective rank | 100.7 → 124.6 → 132.2 | 100.7 → 123.1 → 130.3 |
  | DINO head prototypes used (QA tokens) | 52 → 133 → 144 | 52 → 136 → 141 |
  | patch head prototypes used / perplexity | | 192 / 1,744 → 339 / 3,453 → 410 / 3,498 |
  | last-block patch drift from the original | 0 → 0.38 → 0.43 | 0 → 0.38 → 0.43 |

  Aligned retrieval falls slightly in both arms, a little more with the patch loss (−0.045 against −0.032 at 500; one seed). The between-material same-index rate falls too, so there is no sign of absolute-position reliance.

**Question 1: the patch cost** (steady state: 398 updates per arm; paired bootstrap over 8 epochs, 2,000 draws):

| Quantity | Control (λ = 0) | Patch (λ = 1) |
| --- | --- | --- |
| step time, mean [95%] | 0.3899 s [0.3835, 0.3957] | 0.4394 s [0.4321, 0.4459] |
| median / p90 | 0.3955 / 0.4044 s | 0.4454 / 0.4555 s |
| data wait, mean | 0.049 s | 0.049 s |
| end-to-end (step + wait), mean [95%] | 0.4389 s [0.4314, 0.4454] | 0.4882 s [0.4801, 0.4955] |
| peak GPU memory, allocated / reserved | 6.63 / 7.58 GB | 8.34 / 9.02 GB |
| cycle 2 vs cycle 1 (order effect) | −1.7% | −2.2% |

- **Patch factor f = 1.127 [1.116, 1.137]** (ratio of steady means). The medians give 1.126, the end-to-end means 1.112 [1.103, 1.121], cycle 1 1.130 and cycle 2 1.124. It is below the ×1.3 assumption. Batch 32 fits easily: the patch arm peaks at 8.3 GB of 40 GB.
- **Against V1:** the control's steady mean is 6.8% above V1's `ssl_step_s` of 0.365 s, and 5.4% above V1's own logs under the same exclusions (mean 0.370 s).
- **Where the time goes** (agent's reading of the per-update rows):
  - Both trainers do V1's CPU-side boundary checks (per-view hashes, realization certificates, KoLeo pools; plus the mask draws in the patch arm) at the start of each step, while the GPU waits. They take 0.231 s (control) and 0.236 s (patch) of the step. So the GPU part is about 0.16 s and 0.20 s, a GPU-only factor of about 1.26–1.28. The wall-clock factor 1.127 is the one that applies to runs with this trainer.
  - The step depends on the loader workers' CPU load. With the workers building batches from a full cache, the control steps at 0.398 s; in a cycle's first epoch (hit rate 0.64) at 0.418 s; once the workers have finished, in the last 15 updates of a cycle, at 0.327 s. The patch arm: 0.448, 0.466 and 0.374 s. The CPU checks themselves take 0.238 s with busy workers and 0.168 s with idle ones.
- **Revised run matrix** (`run_matrix_measured.csv`, 34 runs): total GPU-h = 0.346 + (20,000·s + 21,000·s·f)/3600.

  | Scenario | s | f | GPU-h |
  | --- | --- | --- | --- |
  | Stage 3 (V1 step, assumed factor) | 0.3650 | 1.300 | 5.142 |
  | **Stage 4 measured** | 0.3899 | 1.127 | **5.076** |
  | Stage 4 low / high (95% ends) | 0.3835 / 0.3957 | 1.116 / 1.137 | 4.974 / 5.170 |

  Data wait: the job adds the pilot's measured 0.049 s/update to the 21-family rows only, +0.272 GPU-h (5.347). The 63-family and orientation rows get 0, because benchmark (b) implies no rate shortfall. But the 0.049 s is a per-update hand-off that occurs even at a hit rate of 1.0, so the agent applies it to all 41,000 updates: **+0.557 GPU-h, 5.63 GPU-h in all**. If the 63-family runs step at first-epoch rates because their workers stay busy (0.418 / 0.466 s), add about 0.16 GPU-h: **about 5.8 GPU-h**. Either way the matrix stays within about 13% of Stage 3's 5.14 GPU-h.

**Question 2: the loader** (8 workers, 2.5e9 B cache per worker; the cache holds `dataMeas`, 6.55 MB per stack, 2.06 GB for the 315 stacks of the 21 families):
- **21 families: it keeps up.**
  - The pilot's hit rate per cycle is 0.64 in the first epoch, then 0.97 and about 1.00.
  - The steady wait is 0.049 s/update (max 0.15) in both arms; 0.13 s in the first epoch of a cycle.
  - Benchmark (a), V1's cache, delivers **7.01 batches/s** (hit 0.98) against the 2.56 (control) and 2.28 (patch) batches/s the GPU consumes. 3 workers would do; each worker holds at most 2.27 GB of private memory.
- **Miss costs:**
  - a raw file read takes 2.1 ms from the page cache and **17.9 ms with the pages dropped**, Stage 3's Lustre first-read time (17.88 ms). The emulation is verified: dropping the pages made reads 8.5× slower.
  - `load_stack` from the page cache takes 18.4 ms, so decoding and assembly, not I/O, dominate a miss.
  - In the pilot, the job's first reads had a median of 37 ms (215 reads), and re-reads 27 ms (10,169 reads, with the other workers busy).
- **Benchmarks (8 workers, loader only):**

  | Benchmark | Hit rate | Misses/batch | Batches/s | Build s/batch/worker | Implied wait control / patch | Workers needed control / patch | Worker private max |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | (a) 2.5e9 B | 0.98 | 2.3 | 7.01 | 1.10 | 0 / 0 | 3 / 3 | 2.27 GB |
  | (b) 0.83e9 B (the 63-family regime) | 0.45 | 68.9 | 2.77 | 2.92 | 0 / 0 | 8 / 7 | 1.06 GB |
  | (c) below one stack (page cache) | 0.01 | 124.1 | 1.75 | 4.58 | 0.18 / 0.13 s | 12 / 11 | 0.27 GB |
  | (c) pages dropped (Lustre) | 0.01 | 124.3 | 1.06 | 7.81 | 0.56 / 0.51 s | 21 / 18 | 0.26 GB |

- **Memory:** the 32-CPU shared job's cgroup limit is 60.3 GB (32 × 1,796 MiB); the node has 251 GB. A worker's RSS (5–7 GB) mostly counts pages shared with the parent; its private bytes are the cache.
- **What the 63-family runs need** (agent's reading):
  - (b) reproduces their hit rate of about 0.45: 8 workers deliver 2.77 batches/s, only 8% above what the control consumes. With the busier workers the step also slows (above), so the margin is thin.
  - First reads from Lustre add little: each of the 945 stacks is read from Lustre once per run, about 1.5% of a 500-update run's 64,000 view accesses.
  - **Recommended:** keep 2.5e9 B per worker and use **12 workers** (about 4.1 batches/s at (b) rates, 1.6× the need; about 27 GB of private memory against the 60 GB limit). Then check the first 63-family run's logged wait and step time.
  - More workers also add CPU load. If the step slows further, cut the per-miss decode (18 ms of each miss) rather than adding workers.
  - No loader change is needed for the 21-family runs.

## Stage 4: the command (Iman, one GPU job)

This session implements and checks the masked-patch SSL objective (`verify_ssl`) on the **21 cached V1 training families**. The job generates no frames and writes nothing under the V2 data root. `cohort.version` (`v2-cohort-v1`) and `planning.assumptions.patch_cost_factor` (1.3) are unchanged. The measured factor goes to Stage 4's outputs; the proposed update is item 4 of "Next: bulk generation".

```bash
cd /pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
sbatch slurm/v2_stage04_ssl.sbatch
```

- **Resources:** one A100-SXM4-40GB (`gpu&hbm40g`), shared QOS, 32 CPUs, `--time=01:00:00`, `-A m5483_g`, `singleton`. `verify_ssl` refuses any other GPU, because the step time is compared with V1's 0.365 s/update on that GPU.
- **Estimate:** **25–30 min wall, about 0.5 GPU-h.** Measured: 16 min 07 s, 0.27 GPU-h.
  - The 1,000 pilot updates (500 per arm, about 0.37 s and 0.45 s each) take 7–8 min.
  - The rest: parity with default and deterministic kernels, the gradient checks, the preflight, 6 QA milestones, 2 restarts, the loader benchmarks (about 3 min) and the notebook (about 1 min).
  - CPU: only the job's own 32 cores (8 loader workers).
- **Storage:** about **1.2 GB** of checkpoints in `outputs/runs/v2/stage04-verify-ssl-v1/job_<id>/`: the latest per arm (0.55 GB control, 0.66 GB patch, including the optimizer state); the update-250 checkpoint is replaced at 500. Plus about 100 MB of reports in `reports/v2/stage_04/`, mostly the per-read log `stack_reads.csv` and `fixtures.npz`, and the same again in its `job_<id>/` copy.
- **Exit status:** 0 only if V2-04A and V2-04B both pass.
- **Where the job stops:**
  - at start: a GPU other than the A100-SXM4-40GB, a CPU run without `ssl_v2.smoke`, or a run folder that already exists;
  - in the preflight: if patch-on runs out of memory at batch 32, the job stops with "stop and ask Iman". It changes neither the batch size nor the accumulation;
  - if `verify_ssl` stops before writing `stage.json`, the launcher stops too, with no notebook and no snapshot. Return the job log `reports/v2/stage_04/v2-stage04-ssl_<id>.out`.
- **Submit with sbatch only.** Do not run `verify_ssl` or the notebook on a login node. Do not re-run or save `notebooks/v2/v2_stage04_ssl_check.ipynb` in VS Code afterwards: a login node exposes a shared GPU, and the live `reports/v2/stage_04/` files would be overwritten with evidence from the wrong host. To see the results, open the executed copy, `job_<id>/v2_stage04_ssl_check.executed.ipynb`.
- **Launcher steps:**
  1. Preflight: `nvidia-smi`, `sha256sum -c` of the backbone weights, the NumPy and torch versions, and the job's memory limits (the Slurm variables, the cgroup's `memory.max` and `memory.high`, and `free`).
  2. `verify_ssl`, through `srun` and timed.
  3. The notebook, executed into `reports/v2/stage_04/v2_stage04_ssl_check.executed.ipynb`. It only reads the tables.
  4. The snapshot: the tables, `stage.json`, `fixtures.npz`, the executed notebook, the figures, each arm's `latest.json` and per-update logs, and the job log go into a read-only `reports/v2/stage_04/job_<id>/` with `SHA256SUMS`. The job fails if any copied file was not written by this job. The checkpoints stay in the run folder; their SHA-256 are in `stage.json`.

**What `verify_ssl` does, in order:**
1. **Fixtures:**
   - the hand-indexed patch loss: routing, the per-image mean, an image with an empty mask, permuted targets;
   - the local-count Sinkhorn against explicit float64 arithmetic and against a one-rank gloo run;
   - the mask counts and the schedules against V1;
   - the V2 control's initial model against V1's `build_ssl_model`.
2. **Parity with V1** at V1 Stage 5's check clock (updates 30–31, real batches), with default and with deterministic kernels:
   - V1 against a V1 repeat (the floor);
   - the V2 control against V1.
3. **Gradient checks** at a nonzero learning rate:
   - the patch loss alone reaches the intended tensors (LoRA, block 11, norms, tokens, patch head), and nothing frozen or in the teacher;
   - the mask token gets no update;
   - EMA timing, and the prototype freeze (updates 0–7, released at 8);
   - the arithmetic of the real tail batch.
4. **Preflight:** updates 0 and 49 (V1's 7-example tail batch, with the exact KoLeo pool) and 5 warm updates per arm, with peak memory and step time.
5. **The pilot:**
   - **Arms:** `global` (λ = 0, V1's objective) and `global_patch` (λ = 1); physical views, seed 0, 500 updates each.
   - **Order:** control 0–249, patch 0–249, control 250–499, patch 250–499.
   - **Restart:** each second cycle restarts from the committed checkpoint into a fresh trainer. The restart is checked, bitwise where supported.
   - **Logs and QA:** per-update logs, and spatial QA at updates 0/250/500 for both arms.
6. **Loader benchmarks**, in the same job:
   - (a) V1's cache, 2.5e9 B per worker;
   - (b) 0.83e9 B;
   - (c) below one stack;
   - (c) again with each stack's pages dropped (`posix_fadvise DONTNEED`), to emulate first reads from Lustre.
7. Tables, figures, V2-04A/B and `stage.json`.

**Expected outputs**
- **`reports/v2/stage_04/`:**
  - checks and deliverables: `checks.csv`, `stage.json` (V2-04A, V2-04B), `loss_fixtures.csv`, `gradient_checks.csv`, `ssl_preflight.csv`, `schedules.csv`, `mask_coverage.csv`, `step_timing.csv`, `patch_cost.csv`, `loader_throughput.csv`, `cache_stats.csv`, `spatial_qa.csv`, `run_matrix_measured.csv`;
  - supporting tables: `parity.csv`, `init_identity.csv`, `batch_identity.csv`, `ssl_logs.csv`, `restart.csv`, `peak_memory.csv`, `stack_reads.csv`, `page_cache.csv`, `miss_parts.csv`, `spatial_qa_{flags,drift,similarity,location}.csv`, `run_matrix_totals.csv`, `fixtures.npz`;
  - `figures/`: `step_time`, `patch_factor`, `data_wait`, `cache_hit_rate`, `loader_rates`, `mask_coverage`, `training`, `spatial_qa`, `run_matrix`;
  - the read-only `job_<id>/` and the job log.
- **`outputs/runs/v2/stage04-verify-ssl-v1/job_<id>/{global,global_patch}/seed0/`:** checkpoints, `latest.json` and logs.

**Evidence to return:** the job ID, with the last log lines if it failed. Everything else is in `job_<id>/`.

**How the agent verifies**
1. `sha256sum -c` in `job_<id>/`, and a check that every file is read-only.
2. `reports/v2/stage_04/independent_check/verify_stage04.py <job_<id>>`, run with `python -I` and no `dinoexplora_pilot` import. It:
   - recomputes the hand fixture's loss, per-image losses and gradient, and the Sinkhorn targets in NumPy (local == pinned == float64);
   - recomputes the real tail batch's targets and loss from the saved arrays (7 examples, 76–77 masked tokens each, slots 0/1);
   - re-derives the steady-state exclusions, the patch factor and its bootstrap interval, and the control mean;
   - re-derives the run matrix, its totals and the closed form, and checks that the matrix reproduces Stage 3's 5.142 GPU-h at ×1.3;
   - checks batch identity and schedules against V1's logs, and 500 updates per arm;
   - checks the per-worker cache counters, and the benchmark rates, hit rates and implied waits;
   - checks that the notebook ran without errors, with `%matplotlib inline` after the package imports and all 9 figures.
3. Then `job_<id>/` (its digests kept as `job_SHA256SUMS`) and `independent_check/` go into a read-only `verified_job<id>/`.

**How the agent read the open choices** (all in `configs/pilot_v2.yaml` `ssl_v2` and in `stage.json`):
- **Recipe:**
  - 30% of the eligible patch centres, λ = 1, student temperature 0.1, and V1's teacher-temperature schedule;
  - 3 Sinkhorn iterations in FP32;
  - a separate 4,096-prototype patch head (2,048 hidden, 256 bottleneck, 3 layers), cloned into the teacher.
- **Eligible patch centres** follow A7's detector rule at the view's effective angle: 256 at α_eff ≤ 2.1 mrad, 255 at 4.0 and 253 at 4.2. A7's beam centre is (128, 128), so at the larger angles one or three of the 16-px patch centres fall inside r_DB. That makes 77 or 76 masked tokens per image (Python's half-even `round`).
- **Mask token:** the pretrained ViT-S/16 mask token is all zeros. It stays frozen, because V1's ExPLoRA rule freezes the patch embedding; the gradient checks confirm it gets no update.
- **Masked slot:** one of the two globals per example. The choice comes from a keyed half split of the logical keys and flips on every visit, so it is balanced within an epoch and alternates per key. The masks are keyed by (epoch, occurrence, logical ID, slot) only.
- **Control:** the V2 trainer with no patch head and no masked forward. Parity with V1 is tested as bitwise. If it is not bitwise, the difference is compared with V1's own repeat floor at the same updates.
- **Timing (question 1):**
  - **Steady state** excludes the first 50 updates of each cycle (the first epoch, including the first update after the restart) and the last update of each cycle (checkpoint and QA).
  - **The factor** is the ratio of the steady means (patch / control). Its 95% interval comes from 2,000 paired bootstrap draws over epochs (seed 0).
  - **The order effect** comes from the two cycles (control, patch, control, patch).
- **Run matrix:** rebuilt from the verified Stage 3 design with the measured step time `s` and factor `f`: total GPU-h = 0.346 + (20,000·s + 21,000·s·f)/3600. The 63-family rows add the data wait implied by the loader benchmarks.
- **Loader (question 2):**
  - No loader change is made: the 21-family working set (2.06 GB) fits V1's 2.5 GB cache per worker.
  - First reads from Lustre are emulated by dropping the page cache. If the emulation does not take effect (dropped-page reads less than 3× the re-read time), the miss cost is bounded with Stage 3's 17.9 ms first-read time.
  - Worker memory is reported as private bytes. A worker's RSS also counts the pages it shares with the parent after `fork`, which hold the models.
- **QA flags:**
  - **Collapse:** flagged when an effective rank (CLS features, patch features or a head's bottleneck) or the number of prototypes a head uses on the QA tokens falls below half of the arm's step-0 value. The prototype test is relative because a head can use at most as many prototypes as there are QA tokens.
  - **Absolute-position reliance:** flagged when the between-material same-index top-1 rises by more than 0.05 above step 0, or a shifted frame is retrieved by position more often than by content.

**Questions 1 and 2:** answered by job 62784980; see "Verification of the Stage 4 job" above.

**Agent CPU smoke** (2026-12-06, login24, scratchpad only; 2 updates per cycle, 4 QA quartets; **not evidence**, and V2-04A/B stay PENDING on a CPU). It took 29.5 min on a node with load average about 97.
- **V2-04A parts:** the V2 control equals V1 bit for bit at updates 30–31 (V1's repeat is bitwise too); initial models 13/13 identical; batch identity and schedules equal V1's logs; fixtures 24/24; gradient checks 21/21.
- **V2-04B parts:** restart into a fresh trainer 28/28 checks, all bitwise; QA at all 6 milestones with no flags; the preflight's tail batch has 7 examples and an exact KoLeo pool of 7; the Stage 3 matrix is reproduced (5.142 GPU-h).
- **The masks:** 76–77 tokens per image, 538 on the real tail batch. The patch loss starts at 8.45 ≈ ln 4,096.
- **The emulated launcher tail:** the notebook ran with no errors (13 code cells, 10 images); 54 files went into a read-only snapshot with `SHA256SUMS`. `verify_stage04.py` gives 20/22: only "GPU job, not a smoke" and "500 updates per arm" fail, as they must on a smoke.

## Next: bulk generation (after the Stage 4 pilot is verified)

*Decided 2026-12-06: items 3 and 4 below are settled ("Decisions after Stage 4"), and items 1 and 2 are the prepared job ("Stage 3 bulk: the command"). This section is kept as the record of the proposal.*

1. **Bulk generation**, as one GPU job after the pilot is verified:
   - **Scope:** the training expansion (42 pools), the orientation experiment (41 new orientations) and the fresh validation (14 families). The fresh-test recipe stays reserved and is materialized, sealed, in Stage 6 after the lock.
   - **Cost:** about **0.43 GPU-h** at the smoke's measured rates (0.95 at V1 rates), **0.30 CPU-h** and **27.3 GB** (`verified_job62769760/generation_costs.csv`).
   - **Loader settings for the 63-family runs** (question 2): keep V1's 2.5e9 B cache per worker and raise the workers from 8 to **12**. At the 63-family hit rate (about 0.45), 8 workers deliver 2.77 batches/s, only 8% above the 2.56 the control consumes; 12 give about 4.1. That is about 27 GB of worker memory, within a 32-CPU shared job's 60 GB. The 21-family runs keep 8 workers. Check the first 63-family run's logged wait and step time. This setting does not affect the generation job itself.
2. **Re-run V2-03B on the bulk data** before any run trains or selects on it. The smoke left the effective-angle A7 check vacuous: 54 frames and 0 annulus candidates, because the annulus is only 0.13–0.5 px wide. The re-run reports how many annulus candidates and changed labels the bulk data produce. If there are still none, the agent proposes a constructed case.
3. **The mp-1027278 orientation decision (open; Iman's choice).**
   - **The situation:** `v2-orient-v1` selected 41 of 42 extra orientations. mp-1027278 (`7d82b153…`, hexagonal) has only one zone axis, [2 2 1] at 10.0°, that passes the 5° distinctness rule; all five of its catalogued zone axes lie within 10° of its axis.
   - **Per-pool generation cost** (smoke rates): 4 fields and 15 stacks, about 0.005 GPU-h, 0.003 CPU-h and 0.30 GB. The orientation SSL runs (500 updates, 2 seeds) cost the same whatever the number of pools.

   | Option | Cost | Effect on the orientation experiment |
   | --- | --- | --- |
   | **1. Accept 41** | None; the plan is unchanged. | 62 pools instead of 63: 20 families get 3 orientations, mp-1027278 gets 2. The single- vs multi-orientation contrast stays on the same 21 families. The shortfall is reported as a documented deviation. |
   | **2. Another rule or source of zone axes** | A new orientation version `v2-orient-v2` (`v2-orient-v1` is frozen): a config key, the build, an independent check and a new frozen version under the V2 data root, as one agent CPU session. Then 1 more pool in the bulk job (about 0.005 GPU-h, 0.30 GB). | A balanced 63-pool design. The rule is chosen after `v2-orient-v1`'s result is known, so it must say whether it applies to all 21 parents (and may change other selections) or to mp-1027278 only (then not all orientations follow one rule). A lower threshold gives an orientation within 5° of one already used, so it adds little new orientation content. |
   | **3. Replace the parent** | A family outside the 21 cached V1 families: its unrotated quartet plus 2 orientations, 3 pools (about 0.014 GPU-h, 0.9 GB), and a new version of the orientation family set. The single-orientation arm must then be re-run on the swapped 21 families (2 seeds × 500 updates, about 0.14 GPU-h at the measured 0.44 s/update plus the 0.049 s wait). | A balanced design, but the orientation experiment no longer sits on the 21 families of the core cell and this pilot. Without the extra single-orientation runs, the contrast is no longer matched. |

   Bulk generation waits for this decision only for the orientation-experiment pools. The training expansion and the fresh validation can be generated first.
4. **Proposed update to `planning.assumptions`** (for Iman to approve; not applied):
   - `patch_cost_factor: 1.3` → **1.13**, the measured wall-clock factor 1.127 [1.116, 1.137] with V1's trainer and its CPU checks in the step. The GPU-only factor is about 1.27.
   - a new `ssl_step_s: 0.39`, the V2 control's steady mean 0.3899 s [0.3835, 0.3957], in place of V1's evidence rate of 0.365 s; Stage 3 had no assumption key for the step time;
   - a new `data_wait_s: 0.049` per update, the loader hand-off measured at a hit rate of 1.0, for every run. It assumes 12 workers for the 63-family runs.

   Effect on the run matrix: 5.142 → 5.08 GPU-h for the SSL steps alone, **5.63 GPU-h with the wait**, and about 5.8 if the 63-family runs step at first-epoch rates.

## Verification of the Stage 3 smoke job (2026-12-06)

Iman submitted job 62769760. It ran on nid002452 (A100-SXM4-40GB, weights hash OK) from 14:10 to 14:17 PST: 6 min 42 s, **0.11 GPU-h**. It exited 0 with V2-03A PASS (carried forward, frozen files re-verified) and V2-03B PASS: 8/8 pass rows. Step times: generate 143 s, prepare_probes 188 s, notebook 32 s.

**Integrity.** `sha256sum -c` passes on all 38 files of `job_62769760/`, and every file is read-only. The executed notebook has 14 code cells, 7 figures and no error output.

**Independent check** (`verified_job62769760/independent_check/verify_stage03_smoke.py`, `python -I`, no package import): **22/22 pass**.
- **Stacks:** all 90 re-hashed; each `dataPots` digest equals its `targets_sha256`. Probe sums, the q grid (q0 128/128, step 0.02), the depth indices and the probe centroids (≤ 0.5 px) were recomputed.
- **Pools:** the 6 pools equal plan_data's smoke plan. They are training-expansion families only (4 families; Si2NiP3 with 3 genuine orientations), with 4 fields, 15 stacks and 375 views each.
- **Oriented structures:** both rebuilt with the original builder; each equals the written file within 5e-7 Å.
  - [1 0 1]: 70,876 atoms (parent 72,219), minimum distance 0.76 Å, the same as the parent's seam minimum.
  - [1 0 0]: 71,817 atoms, minimum distance 0.85 Å.
  - Both have column fraction 1.000 and composition within 0.014 of the parent's.
- **Fingerprints:** the live files equal the snapshot and `stage.json`, and are read-only. `pos_weight` (29.87), empty frames (0) and the 9 panel IDs were recomputed from `frames.csv`.
- **Rest of the job's tables:** retrieval, hardness, saturation, count totals, dose moments and the effective-angle beam radii were re-derived. So were the smoke rates (from the per-stack timings and file sizes) and the smoke-rate costs.

**Frozen copy:** `reports/v2/stage_03/verified_job62769760/`, read-only. It holds `job_62769760/`, with the job's digests kept as `job_SHA256SUMS`, plus `independent_check/`; its own `SHA256SUMS` covers 41 files.

**Smoke results** (6 pools, 90 stacks, 2,250 views; 450 training frames; rivals = the 21 V1 training quartets):

| Measurement | Result |
| --- | --- |
| generation (A100) | 2.09 s/field (V1 2.33), 0.564 s/stack (V1 0.549), 19.93 MB/stack; CuPy pool peak 27.0 GB of 40 GB |
| A7 labels | 0.116 s/frame (V1 0.18) |
| oriented structure build | 0.32 s each |
| same-specimen retrieval | hit rate 1.00 for every arm and slot; rival/own p10 1.63–1.88 (physical), 2.53–3.04 (Poisson-only) |
| physical vs noise view distance | physical own distance 2.0–2.2 × Poisson-only (pixel window) |
| pair hardness (rival/own median, physical; pixel / CLS / patch) | slot 1 2.17 / 2.58 / 2.02; slot 2 2.19 / 2.95 / 2.07; slot 3 2.44 / 3.66 / 2.67 |
| dose moments | 46 λ bins within 5 SE (max \|z\| 3.2 mean, 2.8 variance); count totals z mean 0.03, SD 1.00 over 1,701 views |
| saturation and zeros | 0 clipped pixels; about 17% zero pixels per realized view |
| peak survival under a changed field | 0.962–0.963 per slot; strong 0.99–1.00, middle 0.96–0.97, weak 0.93; the same at 1/2/4 mrad (targets come from `dataPots`, shared by the three angles of a field) |
| A7 at the effective angle | 54 frames, 0 changes (see finding 2) |
| orientation distinctness | window RMS between orientations 0.085–0.089, against a physical own view at 0.039 |
| provisional targets | `pos_weight` 29.9, 0 empty frames, `I_G` tercile edges 19.4 / 63.1, 9 panel IDs |

**Findings that matter for the next steps**
1. **I/O: read whole stacks, never single planes.**
   - **Measurement** (`stage.json` `smoke.io`, file open included):
     - first read of a V1 archive stack on the node: 17.9 ms for the whole stack, 120 ms for one depth plane;
     - the just-written smoke stacks: 2.5 ms whole, 57 ms per plane.
   - **Cause:** the stacks are stored depth-last (256 × 256 × 25, contiguous), so a single-plane read is strided.
   - **Consequence:** V1's loader reads whole stacks, which is right. If every view of an update missed the cache, that would cost about 2.3 s of reads per update, against 0.365 s per SSL step. The 63-family working set (6.2 GB) exceeds V1's 2.5 GB cache per worker, so Stage 4/5 must check that the loader keeps up (workers, cache size).
2. **A7 at the effective angle was never exercised.** Across 54 frames, no eligible candidate fell in the thin annulus between the nominal and 1.05× beam radii (0.13–0.5 px), so no label changed and the check passed trivially. The rule (only annulus centers may change; kept centers identical) is implemented and tested, but no real case has tested it. The bulk re-run of V2-03B covers about 100× more frames.
3. **Generation is cheaper than planned.** The measured job overhead is 10 s (generate wall minus GPU time; about 35 s more for imports), against Stage 0's 0.5 h assumption. At smoke rates the whole bulk plan (374 fields, 1,371 stacks) costs **0.43 GPU-h**, 0.30 CPU-h and 27.3 GB, against 0.95 GPU-h at V1 rates. The run matrix keeps V1's SSL clock (5.14 GPU-h), because the smoke trains nothing.

## Verification of Stage 3 `plan_data` (2026-12-06)

Iman ran step 1 on login24. `stage.json` was written at 2026-12-06 21:42:22 UTC, in 38 s. The run exited with V2-03A PASS and V2-03B PENDING. It reproduces the dry run's recorded values: both frozen digests, 69 role changes, 41 zone axes (shortfall mp-1027278) and 6 smoke pools.

**Independent check** (`independent_check/verify_stage03_plan.py`, `python -I`, no package import): **16/16 pass**.
- **Inputs:** the inputs equal the Stage 0 freeze. Both `v2-cohort-v2` files equal the `stage.json` digests and are mode 444.
- **Roles:** all 950 roles were re-derived from `v2-cohort-v1` and 17_DINOexplora's own `frames.parquet`. They equal the frozen roles file, with 0 differences. 665 families have a member in 17's training split; none of the 42 fresh families does.
- **Targets and overlap:** 4/2/6 per system. V1 roles are unchanged, with 21 SSL families inside the 63. 0 key values are shared between role groups.
- **Diff:** the diff table equals the row-by-row difference of the two roles files (69 changed, 31 excluded).
- **Structures:** the original builder (SHA-256 checked) reproduced all 22 parent XYZ files byte for byte and rebuilt all 43 selected zone axes independently: the plan's 41 plus the smoke family's 2.
- **Shortfall:** documented.
- **Smoke selection:** keyed and training-expansion only:
  - Si2NiP3 (orthorhombic): parent + [1 0 1] (90°) + [1 0 0] (29.8°);
  - LuRu3 (tetragonal);
  - CsHo3 (cubic);
  - Zr5TePb3 (hexagonal).
- **Coverage and costs:** coverage arithmetic, generation costs (V1 rates) and the 34-run matrix (5.14 GPU-h) recomputed.

**Frozen copy:** `reports/v2/stage_03/verified_login24_20261206T214222Z/`, read-only, holds:
- the 14 outputs;
- `frozen_registry.sha256` (the two dataset-root files);
- `independent_check/` (the script and its log);
- `SHA256SUMS` over 17 files.

The smoke job will rewrite the live `checks.csv`, `stage.json`, `generation_costs.csv` and `run_matrix.csv`. This copy keeps the plan state.

## Stage 3: the commands (Iman, two steps)

The first Stage 3 session covers three things: the revised cohort `v2-cohort-v2` (V2-03A), the costed data plan, and a **training-only smoke** (V2-03B in smoke scope). Bulk generation is deferred by Iman's sequencing: the Stage 4 patch-loss pilot on the 21 cached V1 families comes first. V2-03B is then re-run on the bulk data. No fresh-validation or fresh-test frame is generated, and nothing is trained.

**Step 1: `plan_data`.** Run it on a **login node** (CPU only), from the project root. It takes about **1 min** (dry run: 41 s), uses 0 GPU-h and about 0.01 CPU-h, and generates no frames.

```bash
cd /pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
/pscratch/sd/i/iman/0_conda/DINOexploraNewDataset/bin/python -m dinoexplora_pilot.v2 plan_data --config configs/pilot_v2.yaml
```

- **Exit status:** 0 only if V2-03A passes. V2-03B stays PENDING until step 2.
- **What it does:**
  - re-reads the Stage 0 freeze (`v2-cohort-v1`, SHA-256 checked; `audit` is not re-run);
  - derives `v2-cohort-v2` and writes its two files **once, read-only** under the V2 dataset root;
  - plans and costs the data and the run matrix;
  - rebuilds the 21 V1 parents and their 41 zone axes in memory, as a check (about 10 s); nothing is written for them.
- **Expected digests** (from the dry run; the bytes do not depend on the roots):
  - `splits/v2-cohort-v2_roles.csv`: `621868022891ddea186d2802b96873a77fd3dc7613a4edb4a4c566250d4343ce`;
  - `registry/families_v2-cohort-v2.csv`: `8984eb226f6ac14db310d1a404f05ba2d0c8818aa3826a5024f17748e8aa676e`;
  - entity membership `26750223533a…`, unchanged from `v2-cohort-v1`.
- **Then send the agent the console JSON.** The agent verifies and freezes the plan before you submit step 2, so the frozen cohort is checked independently before any frame is generated.

**Step 2: the smoke job, sbatch only.**

```bash
cd /pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
sbatch slurm/v2_stage03_smoke.sbatch
```

- **Resources:** one A100-SXM4-40GB (`gpu&hbm40g`, the GPU of V1's generated stacks; `generate` refuses any other), shared QOS, 32 CPUs, `--time=00:45:00`, `-A m5483_g`, `singleton`.
- **Estimate:** **12–20 min wall, about 0.3 GPU-h.**
  - generate: 24 fields and 90 stacks, about 2 min at V1 rates;
  - prepare_probes: about 750 A7 records, 27-specimen retrieval and reads of 405 stacks, about 6–10 min;
  - notebook: 1–2 min.
- **Storage:** about **1.9 GB** of new data under the V2 dataset root (90 stacks × 19.9 MB, 2 oriented XYZ files, the A7 cache) and about 30 MB of reports.
- **Refusals:** the launcher refuses to start unless `stage.json` has V2-03A PASS.
- **Do not run** `generate`, `prepare_probes` or `notebooks/v2/v2_stage03_data_check.ipynb` on a login node or in VS Code. A login node exposes a shared GPU, and the live `reports/v2/stage_03/` files would be overwritten with evidence from the wrong host. Read the executed copy in `job_<jobid>/` instead.
- **Launcher steps:**
  1. Preflight: `nvidia-smi`, `sha256sum -c` of the backbone weights, the abTEM, CuPy, NumPy and torch versions.
  2. `generate`, then `prepare_probes`, both through `srun` and timed.
  3. The notebook, executed in place. It only reads the outputs and draws them.
  4. The snapshot: the job copies `checks.csv`, `stage.json`, `generation_costs.csv`, `run_matrix.csv`, `smoke/`, the executed notebook, the job log and `data/` into a read-only `reports/v2/stage_03/job_<jobid>/` with `SHA256SUMS`. `data/` holds the smoke manifest, `generate.json`, both fingerprints and the structure sidecars. The job fails if any copied file was not written by this job.

**Expected outputs**
- **`reports/v2/stage_03/`:**
  - checks and deliverables: `checks.csv`, `stage.json` (V2-03A, V2-03B), `cohort_coverage.csv`, `cohort_diff_v1_v2.csv`, `generation_costs.csv`, `run_matrix.csv`;
  - supporting tables: `cohort_strata.csv`, `cohort_checks.csv`, `role_intersections.csv`, `matched_views.csv`, `orientation_parents.csv`, `orientation_candidates.csv`, `smoke_plan.csv`, `smoke_candidates.csv`;
  - after step 2, `smoke/`:
    - `smoke_checks.csv`, `digests.csv`, `registration.csv`, `frames.csv`, `field_pairs.csv`, `peak_survival.csv`, `eligibility_effective_alpha.csv`;
    - `subset_views.csv`, `retrieval.csv`, `input_space_summary.csv`, `hardness.csv`, `count_moments.csv`, `saturation.csv`;
    - `orientation_distances.csv`, `panels.csv`, `smoke_stacks.csv`, `smoke_structures.csv`, `generate.json`, `quartet_examples.npz`;
    - `figures/`: `a7_overlays`, `quartets`, `orientations`, `dose_moments`, `view_distances`, `peak_survival`, `coverage`.
- **V2 dataset root:**
  - written once and read-only: `registry/families_v2-cohort-v2.csv`, `splits/v2-cohort-v2_roles.csv`, `structures/v2-orient-v1/<parent>/<uuid>.{xyz,json}`, `labels/smoke/v2-smoke-v1/{frames.csv, target_weight.json}`;
  - versioned and published atomically: `smoke/v2-smoke-v1/manifest.parquet` (`v2-smoke-manifest-v1`), `generate.json` and the stacks;
  - the A7 cache `labels/a7/`.
- **`notebooks/v2/v2_stage03_data_check.ipynb`** (executed in place by the job): the ledgers, coverage bars, A7 overlays, physical vs Poisson quartets, orientation panels, dose moments, view distances and peak survival.

**Evidence to return:** the console JSON of step 1, and the job ID of step 2 (with the last log lines if it failed). Everything else is in the read-only `job_<jobid>/`.

**How the agent verifies**
1. **Plan** (after step 1): `reports/v2/stage_03/independent_check/verify_stage03_plan.py <stage_03> [<V2 data root>]`, run with `python -I` and no `dinoexplora_pilot` import (16 checks). It:
   - re-derives every role from `v2-cohort-v1` and 17_DINOexplora's own `frames.parquet`;
   - checks 0 shared key values, the 4/2/6 targets, and that the diff equals the row-by-row difference of the two roles files;
   - reproduces every parent XYZ byte for byte and rebuilds every selected zone axis with the **original** `build_structures.py` (SHA-256 checked);
   - recomputes the coverage and costs.
   
   Then `reports/v2/stage_03/` is frozen into a read-only `verified_<host>_<UTC>/` with `SHA256SUMS`.
2. **Smoke** (after step 2): `sha256sum -c` in `job_<jobid>/`, then `independent_check/verify_stage03_smoke.py <job_<jobid>> [<V2 data root>]` (`python -I`, no package import). It:
   - re-hashes every stack and digests its `dataPots`;
   - recomputes registration, the q grid and depth indices;
   - rebuilds every oriented XYZ with the original builder and compares it atom by atom;
   - checks that the pools are training-expansion families only;
   - recomputes `pos_weight`, the panels, retrieval, hardness, saturation, count totals, dose moments, the effective-angle beam radii, the smoke rates and the smoke-rate costs.
   
   Then `job_<jobid>/` (its digests kept as `job_SHA256SUMS`) and `independent_check/` go into a read-only `verified_job<jobid>/` with a new `SHA256SUMS`.

**How the agent read the open choices** (none changes what Iman runs; all are in `stage.json`):
- **Cohort rule.**
  - What `v2-cohort-v2` keeps from Stage 0: the family table, seed, holdout and expansion ranks, representatives, V1 roles (21/7/14) and the 4/2/6 targets.
  - The one change: a family with any member in 17_DINOexplora's training split cannot be a fresh holdout.
  - Released slots go to the next fresh-eligible family by the Stage 0 holdout rank. Expansion slots are then refilled by expansion rank, which causes the knock-on moves.
  - 17's validation and test membership is recorded in `cohort_diff_v1_v2.csv`, not excluded.
  - Entities are unchanged, so there is no new entities file.
- **Genuine orientations** (`v2-orient-v1`):
  - **Source:** catalogued zone axes [u v w] of a verified unrotated parent, rebuilt from the parent's unit cell in the generation shard.
  - **Rotation:** the minimal rotation taking the axis to +z, with the anchor atom in place.
  - **Build:** the corrected builder's tile and seam rule. Only the parents have corrected XYZ files, so the legacy rotated XYZ files are not used.
  - **Checks:** the parent must be reproduced byte for byte. An orientation is distinct if it differs by at least 5° under the lattice-metric symmetry group. Each build is checked: axis on +z, nearest neighbour ≥ 0.5 Å, column fraction ≥ 0.99, atom count within 5% of the parent's.
- **Orientation experiment:**
  - **Families:** the 21 V1 SSL families (cached unrotated quartets), each with up to 2 zone axes: 62 pools, 41 new.
  - **Arms:** 500 updates, physical global+patch, 2 seeds. The single-orientation arm is the core cell 21 families / 500 updates / global+patch / physical.
  - **Shortfall:** one parent, mp-1027278 (`7d82b153…`, hexagonal), has only one zone axis that passes the 5° rule; all five of its catalogued zone axes lie within 10° of its axis. The shortfall is documented, and the rule was not tuned.
- **Fresh holdouts:**
  - Fresh validation gets one native field (field 0, baseline) × 3 α × 25 depths per family, labelled at generation, materialized with the bulk.
  - The fresh-test recipe is the same, **reserved and costed but not materialized**: it is generated sealed in Stage 6, after the lock.
- **Smoke design:**
  - **Families:** 4 training-expansion families of `v2-cohort-v2` in keyed order. The first family with 2 distinct zone axes is the orientation family: Si2NiP3 `fam-0ea1ba4eae52`, parent + [1 0 1] (90°) + [1 0 0] (29.8°). The others are LuRu3, CsHo3 and Zr5TePb3.
  - **Data:** 6 pools in V1's partial-thermal quartets (draw 0, ρ 0.95, master seed 20261129, conditions baseline / defocus ± / astig / α×1.05). That is 24 fields and 90 stacks, all 25 depths, at 1/2/4 mrad.
  - **Labels and checks** at 60/260/500 Å, one per V1 depth band.
- **What V2-03B gates on:** 8 rows are pass conditions:
  - digests;
  - registration;
  - the sampler boundary;
  - dose moments;
  - physical > Poisson own distance;
  - same-specimen retrieval at V1's noise-study bar;
  - A7 at the effective angle;
  - the target weight.

  Four rows are recorded, not gating: saturation and zeros, pair hardness in pixel/CLS/patch space, peak survival, and orientation distinctness.
- **Costs:** every item is priced at V1 rates (`rates = v1`) and again with the smoke measurements (`rates = smoke`). The smoke measures field, stack, label, structure, read and job-overhead rates. The SSL clock stays V1's measured 0.365 s/step, and the patch factor stays ×1.3 until the Stage 4 pilot measures it.

## Stage 3 plan (agent dry run; Iman's `plan_data` must reproduce it)

**V2-03A: the revised cohort `v2-cohort-v2`** (12/12 cohort checks)
- **What changed:** 69 families change role against `v2-cohort-v1`:
  - **31 excluded:** fresh holdouts with a member in 17_DINOexplora's training split. 28 return to the fresh reserve; 3 move to the training expansion.
  - **31 replacements:** the next fresh-eligible families by the Stage 0 holdout rank.
  - **3 moved** from fresh validation to fresh test by that rank.
  - **4 knock-on changes** in the training expansion: 3 displaced, 1 added.
- **What is unchanged:**
  - every V1 role (21/7/14), with the 21 SSL families a strict subset of the 63 training families;
  - 4/2/6 per system, with no shortfall;
  - 0 key values shared between role groups;
  - the entity membership.
- **Recorded, not excluded:** 17's validation and test membership, in `cohort_diff_v1_v2.csv`.
- **Fresh-eligible families per system after the exclusion:** cubic 48, hexagonal 25, monoclinic 40, orthorhombic 59, tetragonal 32, triclinic 19, trigonal 31. Every system still fills 4 test + 2 validation.
- **Digests:**

| File | SHA-256 |
| --- | --- |
| `splits/v2-cohort-v2_roles.csv` | `621868022891ddea186d2802b96873a77fd3dc7613a4edb4a4c566250d4343ce` |
| `registry/families_v2-cohort-v2.csv` | `8984eb226f6ac14db310d1a404f05ba2d0c8818aa3826a5024f17748e8aa676e` |
| entity membership (unchanged) | `26750223533a964d16b9e3586f1b1abb6f10027793a59de174b0b94827f9be9a` |
| `registry/entities_v2-cohort-v1.csv` (unchanged, reused) | `6743e3667a8b5f1d1b2a623c535193deafb3c47b9ea837dd8f7103cd56996ad4` |

**Coverage** (`cohort_coverage.csv`; every set has 1/2/4 mrad and all three depth bands):

| Set | Status | Families | Orientations | Fields | Exposures | Stacks |
| --- | --- | --- | --- | --- | --- | --- |
| SSL 21 | exists (V1 archive quartets) | 21 | 21 | 84 | 1,575 | 315 |
| training expansion 42 | planned, bulk deferred | 42 | 42 | 168 | 3,150 | 630 |
| SSL 63 | planned (21 exist) | 63 | 63 | 252 | 4,725 | 945 |
| orientation experiment | planned (41 zone axes chosen) | 21 | 62 | 248 | 4,650 | 930 |
| V1 validation 7 | exists | 7 | 7 | 7 | 525 | 21 |
| fresh validation 14 | planned, bulk deferred | 14 | 14 | 14 | 1,050 | 42 |
| fresh test 28 | recipe reserved, not materialized | 28 | 28 | 28 | 2,100 | 84 |

Each family is one structure at one probe position. An exposure is one (orientation, α, depth). Quartet sets give 5 clean physical views per exposure (4 fields, 2 defocus signs) and 1 Poisson-only clean view. Each epoch realizes 4 views per exposure.

**Generation costs, at V1 rates** (`generation_costs.csv`, `rates = v1`: Stage 0 measured 2.33 s/field, 0.549 s/stack, 19.93 MB/stack, 0.18 s per A7 frame):

| Scope | Pools | Fields | Stacks | GPU-h | CPU-h | GB |
| --- | --- | --- | --- | --- | --- | --- |
| training expansion | 42 | 168 | 630 | 0.205 | 0.158 | 12.56 |
| orientation experiment (new zone axes) | 41 | 164 | 615 | 0.200 | 0.177 (incl. structures) | 12.26 |
| fresh validation | 14 | 14 | 42 | 0.015 | 0.053 | 0.84 |
| fresh test (reserved, sealed) | 28 | 28 | 84 | 0.031 | 0.105 | 1.67 |
| job overhead (Stage 0 assumption) | | | | 0.500 | | |
| **total** | | 374 | 1,371 | **0.95** | **0.49** | **27.3** |

- Stage 0's Stage 3 plan was 210 fields, 756 stacks, 1.25 GPU-h and 15.1 GB, without the orientation experiment.
- Loader working sets (clean `dataMeas`): 2.1 GB (SSL 21), 6.2 GB (SSL 63) and 6.1 GB (orientation experiment), against V1's 2.5 GB cache per worker.

**Run matrix, at V1 rates** (`run_matrix.csv`: 34 runs, each priced separately):
- **Core runs (32):** {21, 63 families} × {500, 2000 updates} × {global, global+patch} × {Poisson-only, physical} × 2 seeds. Milestones are 250/500 for 500 updates and 250/500/1000/2000 for 2000.
- **Orientation runs (2):** 21 families, 62 pools, 500 updates, global+patch, physical, 2 seeds.
- **Per run:** SSL at V1's 0.365 s/update (×1.3 for the patch objective, assumed until Stage 4); at every milestone, block features, one 500-update `affine_b02` head fit, CPU scoring with both content controls and the family bootstrap, transient feature cache, exports and checkpoints.
- **Totals:** 5.14 GPU-h (SSL 4.80, features 0.26, head fits 0.09), 2.40 CPU-h scoring and bootstrap, 32.5 GB exports, 27.7 GB checkpoints. By cell: 21 f / 500 u 0.52 GPU-h (core) + 0.15 (orientation); 21 f / 2000 u 1.98; 63 f / 500 u 0.52; 63 f / 2000 u 1.98.
- **Reuse:** the V1 run at 21 families / 500 updates / global is reused only if its complete training identity matches.

## Stage 3 agent dry run (CPU, scratchpad only; 2026-12-06)

**Setup:** a scratch config whose roots point into the scratchpad. Its smoke keeps only the orientation family: Si2NiP3, parent + zone [1 0 1]. That gives 2 pools, 8 fields, 30 stacks and 750 views. It ran on login39 with `--backend cpu`, which is for this test only (the real job refuses anything but the A100). None of the numbers below are the GPU job's.

| Step | Wall | Peak RSS | Result |
| --- | --- | --- | --- |
| `plan_data` | 41 s | — | V2-03A PASS (12/12 cohort checks); independent plan check 16/16 |
| `generate` | 24 min 08 s (≈ 178 s/field on the CPU; V1's A100: 2.3 s) | 4.2 GB | 30 stacks, manifest `v2-smoke-manifest-v1` |
| `prepare_probes` | 3 min 07 s | 3.5 GB | V2-03B PASS, 8/8 pass rows |
| re-run of both | 22 s + 2 min 27 s | | all 30 stacks reused by identity; manifest and both write-once fingerprints byte-identical |
| notebook (nbconvert) | 27 s | | 14 code cells, 7 figures, no errors |
| launcher snapshot tail (emulated) + `verify_stage03_smoke.py` | | | 37 files, `SHA256SUMS` OK, read-only; **22/22 pass** |

**What the smoke measured** (2 pools, against the 21 V1 training quartets as rivals):
- **Retrieval and noise distance:** same-specimen retrieval hit rate 1.00 in both arms at every slot. Rival/own p10 is 1.74–1.99 (physical) and 2.44–3.18 (Poisson-only). The physical own distance is 2.2–2.5 × the Poisson-only one, so the physical views are harder but still identifiable.
- **Pair hardness** (rival/own median, physical; pixel / CLS / patch): slot 1 2.35 / 2.40 / 1.85; slot 2 2.31 / 2.81 / 1.98; slot 3 2.54 / 3.58 / 2.76. Patch space is the hardest.
- **Dose moments:** 46 λ bins within 5 SE (max |z| 2.4 mean, 3.1 variance). Count totals: z mean 0.04, SD 1.01 over 1,449 views. No clipped pixels; about 22% zero pixels per realized view.
- **Peak survival under a changed field** (A7 on field k vs field 0): 0.96 for each slot. Strong peaks survive 100%, weak ones 92–94%. Survival is the same at 1/2/4 mrad because the A7 targets come from `dataPots`, which all three angles of a field share; only the beam exclusion differs (2 fewer central peaks at 4 mrad).
- **A7 at the effective angle (1.05 α):** the check passes trivially here. No eligible candidate lay in the 0.13–0.5 px annulus between the two beam radii, so no label changed. The 6-pool GPU smoke may or may not exercise it.
- **Orientations:**
  - **Distinctness:** the median window RMS between parent and zone is 0.089, against 0.037 for a physical own view, so the zone axis is a genuinely different pattern.
  - **Structure:** the oriented crop has 70,876 atoms against the parent's 72,219 (0.981), and equals the independent rebuild within 4.8e-7 Å. Its minimum distance (0.76 Å, at the x/y seam) and median bond (2.217 Å) equal the parent's.
- **Provisional training-only targets:** 150 frames, `pos_weight` 33.4, 0 empty frames. The `I_G` tercile edges are 12.1 and 35.5, and there are 9 panel IDs.

**Changes made after the first dry pass:**
- **Read rates:** the first version timed only the just-written smoke stacks, which come from the page cache, and timed the plane reads right after a whole-stack read of the same file. It now times the file open plus the read, whole stacks and single planes on different files. It measures both the V1 archive stacks, before anything else reads them on the node (a file-system first read on a fresh compute node), and the smoke stacks. Costs use the first-read rate; both are recorded in `stage.json` (`smoke.io`).
- **Read-only files:** the oriented XYZ and sidecar and the two smoke fingerprints are now made read-only, like the cohort files.
- **Deferral note:** the V2-03B text names the Stage 4 pilot as what comes first.

## Stage 2: the commands (two GPU jobs, sbatch only)

The stage runs as **two jobs**. The design job selects and freezes the readout on the pretrained encoder. The snapshots job then reads that job's read-only `readout_protocol.json`, so no readout choice can see the SSL snapshots. Both jobs use the same launcher: one A100-SXM4-40GB (`gpu&hbm40g`, the GPU of the verified V1 fits), shared QOS, 32 CPUs, `--time=01:30:00`, `-A m5483_g`, `singleton`.

```bash
cd /pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
mkdir -p reports/v2/stage_02          # Slurm writes the job log here (the folder exists already; harmless)
# Job 1: design (pretrained encoder only) -- DONE: job 62758370, verified
sbatch slurm/v2_stage02_probe.sbatch design
# Job 2: the verified design job's protocol (resubmit; the first attempt, 62760455, failed at start, see below)
sbatch slurm/v2_stage02_probe.sbatch snapshots reports/v2/stage_02/job_62758370/readout_protocol.json
```

**Job 62760455 (snapshots, first attempt) failed after 2 min 28 s, before any work.**
- **Cause:** a launcher bug. The launcher checked the relative protocol path from the project folder but passed it on unchanged. `nbconvert` runs the notebook in `notebooks/v2/`, so `load_protocol` raised `FileNotFoundError`. The smoke test had used an absolute path.
- **Effect:** none. No outputs, no cache, no `job_62760455/`, and the notebook was not rewritten. Only its log `reports/v2/stage_02/v2-stage02-probe_62760455.out` remains.
- **Fix:** the launcher now passes `realpath` of the protocol. Tested: the relative argument becomes the absolute path and resolves from `notebooks/v2/`; a missing file still exits 2; `design` is unchanged.

- Submit with sbatch only. Do not run the command, or run or save `notebooks/v2/v2_stage02_probe_check.ipynb`, on a login node or in VS Code. A login node exposes a shared GPU, and the code would use it: the live `reports/v2/stage_02/` files would then be overwritten with evidence from the wrong host. Read the executed copy in `job_<jobid>/` instead.
- The launcher executes the notebook in place with `PROBE_PHASE`/`PROBE_PROTOCOL`. The notebook calls the same `run_probe` as `python -m dinoexplora_pilot.v2 probe --phase … [--protocol …]`. Before the run, the phase moves an earlier `reports/v2/stage_02/<phase>/` aside to `<phase>.replaced_<UTC>`.
- The launcher then copies the evidence into a read-only `reports/v2/stage_02/job_<jobid>/` with `SHA256SUMS`: `checks.csv`, `stage.json`, `probe_matrix.csv`, `readout_protocol.json` (design only), the whole `<phase>/` folder, the executed notebook, the job log and the `meta.json` of every feature-cache entry used. It fails the job if any copied file was not written by this job.
- The snapshots job refuses a protocol file with no `SHA256SUMS` beside it (exit 2).

**Cost (measured):**

| Job | Wall | GPU-h | New storage |
| --- | --- | --- | --- |
| design, 62758370 | 20 min 08 s | 0.34 | feature cache 3.30 GB (pretrained, blocks 2/5/8/11, float32) |
| snapshots, 62760455 (failed at start) | 2 min 28 s | 0.04 | none |
| snapshots, 62760694 | 12 min 56 s | 0.22 | feature cache +26.4 GB (8 × 3.30 GB) |
| **total** | 35 min 32 s | **0.59** (Stage 0 planned 0.89) | cache **29.73 GB** under `outputs/runs/v2/stage02-probe-v1/features/`; reports 0.96 GB under `reports/v2/stage_02/` (live files, two `job_<id>/` folders, two `verified_job<id>/` copies) |

Per encoder in the snapshots job: tokens 11–12 s (pretrained read from the cache in 5 s), fit 3.2 s, CPU scoring 53–57 s, total 72–75 s.

Planning basis before the design job (kept for the record):
- **Cache size.** The smoke measured 0.132 GB per encoder for 84 frames; ×25 for 2,100 frames gives 3.30 GB per encoder, as Stage 0 planned (29.7 GB for 9).
- **Scoring.** It runs on the CPU and dominates the wall time: about 0.035 s per frame decode in the smoke, so about 100 s per head over train + validation + both controls. That makes 15 heads in the design job and 9 in the snapshots job.
- **GPU fits.** These are small: 7 readouts × 500 updates on cached tokens. The image FCN is the heaviest, at about 1.6 TFLOP per update.
- **Stage 0's assumptions** were 0.89 GPU-h and a decoder factor of ×20. The design job measures s/update for every head against `affine_b11` (`budget_measurements.csv`, "decoder_head_factor"), and the forward and cache sizes. The CPU smoke ratios are 12× (decoder) and 71× (image FCN), but the CPU is not the A100.

**What each job does**
- **design:**
  - Checks the token grid on known inputs (square and 16 × 14 crop) and that block 11 equals V1 `patch_features`.
  - Extracts and caches blocks 2/5/8/11 under the cache key (weights state and file SHA-256, blocks, normalization, preprocessing, precision flags, device, extraction batch, frame order), then re-reads the cache bitwise.
  - Writes a preflight (`design/preflight.json`): GPU, weights hashes, cache key, head s/update.
  - Fits 7 readouts from their canonical starts with V1's protocol, each read at 5 and 20 epochs: affine on block 2/5/8/11; a decoder on block 11; the decoder on 2+5+8+11; the image-only FCN as a diagnostic.
  - Scores 14 heads on the 525 validation frames, each against its mean-map prior and the Stage 1 wrong-frame control: 95% whole-family intervals (2,000 shared resamples), AP per angle, 256-offset counts, top-16 shares and multi-peak recall.
  - Checks the V1 control: `affine_b11` must make the same batches as the verified V1 fits, with losses within `loss_rel`, and validation AP within 0.001 of 0.065405 (5 epochs) and 0.054443 (20 epochs). Bitwise head equality is recorded.
  - Runs the shift fixtures (0–16 px along rows and columns, the 9 validation panel frames) for the V1 control, the selected readout and the FCN, and the overfit and permuted-label diagnostics of the selected readout.
  - Applies the selection rule and writes `readout_protocol.json` (named `v2r1-<readout>-e<epochs>`, hashed). Draws the side-by-side input/target/prediction/residual panels.
- **snapshots:**
  - Checks the protocol's hash, its `SHA256SUMS`, its inputs and the GPU model, and keeps a copy (`snapshots/readout_protocol_used.json`).
  - Rebuilds the 8 EMA snapshots; each must equal its Stage 0 state SHA-256, get its own cache key and change the block-11 tokens.
  - Refits the frozen readout from its canonical start on all 9 encoders. The pretrained refit must reproduce the design AP within 1e-9.
  - Scores each refit with both controls, then computes the paired contrasts (physical − pretrained and physical − Poisson, seed means at epochs 5 and 10, AP and P@100) with 95% family intervals and the MDE for 7/14/28 families.

**Expected outputs** in `reports/v2/stage_02/` (each copied into `job_<jobid>/`):
- both jobs: `checks.csv`, `stage.json` (V2-02A, V2-02B), `probe_matrix.csv` (design rows; the snapshots job appends its 9 rows to the design job's 14);
- design: `readout_protocol.json`, and `design/` with:
  - `preflight.json`, `probe_checks.csv` (the ledger), `control_metrics.csv`, `frame_counts.csv`, `fit_history.csv`, `fit_curves.csv`, `offset_counts.csv`, `shift_fixtures.csv`, `readout_diagnostics.csv`, `budget_measurements.csv`;
  - `heads/` (14 heads and mean maps), `exports/` (the V1 control, the selected readout and the FCN, validation);
  - `figures/`: readouts, margins, by-angle, fit curves, offsets, shift fixtures and 9 panel figures, each PNG with its CSV;
- snapshots: `snapshots/` with:
  - the same tables (no shift or diagnostics) plus `paired_contrasts.csv`;
  - `heads/` (9), `exports/encoder=<name>/` (9);
  - `figures/`: validation, margins, contrasts, offsets and 9 panel figures.

**Evidence to return:** the job ID of each job, and the last lines of its log if it failed. Everything else is in the read-only `job_<jobid>/`.

**How the agent verifies each job**, before the next step:
1. **Integrity.** `sha256sum -c SHA256SUMS` in `job_<jobid>/`. Then:
   - the job log shows A100-SXM4-40GB, and the preflight shows the weights hashes of Stage 0's `snapshots.csv`;
   - `probe_checks.csv` has 0 FAIL rows, and the check status is PASS.
2. **Independent check** (`independent_check/verify_stage02.py`: numpy, pandas, pyarrow and torch, no `dinoexplora_pilot` import). Its log goes beside it. It:
   - recomputes each exported model's pooled ranked AP and P@100 from `ap_events.parquet`, and the 256-offset counts and top-16 shares from `candidates.parquet`;
   - recomputes multi-peak recall from `references` + `ap_events`, and each margin and families-positive count from `control_metrics.csv`;
   - recomputes each saved head's tensor SHA-256 from its `.pt`, against `probe_matrix.csv`;
   - compares the `affine_b11` batches and losses with the verified V1 `head_fit.csv` and probe-budget `fit_history.csv`;
   - recomputes `readout_sha256` as the SHA-256 of the canonical JSON, and re-applies the selection rule to `probe_matrix.csv`;
   - recomputes every cache key from its `meta.json` record, and re-hashes the cache `.npy` files;
   - snapshots job: rebuilds the contrast point estimates and MDEs from the per-encoder rows and bootstrap SDs, and checks that the snapshot states match Stage 0.
3. **Frozen copy.** `job_<jobid>/` plus `independent_check/` go into a read-only `reports/v2/stage_02/verified_job<jobid>/` with its own `SHA256SUMS`. This file then records the measured GPU-h, storage and decoder factor, and the outcome.

**How the agent read the open choices** (none changes what Iman runs; all are recorded in `stage.json` `departures`):
- **Fit grid:** one fit per readout, read at 5 and 20 epochs (125 and 500 updates). The keyed epoch order does not depend on the budget, so the 5-epoch head is the exact prefix of the 20-epoch fit. Every head uses V1's AdamW 1e-3, batch 64, train-only positive weight and IEEE FP32 head scope; there is no learning-rate or loss search.
- **Decoder:** width 128, two 3×3 token convs, four (nearest 2× upsample, 3×3 conv, GELU) stages 64/32/16/8, then a 1×1 conv to one logit per pixel at 256×256. That is 442,497 parameters on block 11, and 656,001 on blocks 2+5+8+11 (affine: 98,560). "Early, middle and late tokens together" is read as all four cached blocks.
- **Image-only FCN:** 7 dilated 3×3 convs of width 32 (67 px receptive field, 56,417 parameters) on the encoder's 3-channel input. It is a diagnostic and is never selected.
- **Selection rule:** among DINO readouts meeting the content target (pooled AP ≥ 0.01 above both controls, positive in at least 4/7 families), take the highest validation AP, then P@100, then fewer parameters, then fewer updates. If none meets the target, the same order picks a **provisional** readout, and its limitation is written into the protocol and V2-02B (prompt item 6). The snapshots job runs either way.
- **Pass conditions:** the content target is reported, not a pass condition. V2-02A/B pass on the ledgers: the reproduced V1 control, the grid and cache checks, the fit and bootstrap consistency, and the snapshot identities.
- **Diagnostics** (overfit on the 9 training panel frames, 300 updates; permuted labels = each training frame given its wrong-frame donor's targets) run for the selected readout every time, so a miss needs no extra job. Earlier patch embeddings and shifted grids (prompt item 5) are left for a follow-up if needed.

**Smoke (agent, CPU, scratchpad only).**
- **Setup:** 84 frames (α = 2 mrad at 20/80/300 Å; 63 train, 21 validation, all 7 validation families), 1–2 epochs, 200 resamples.
- **design:** 211 s; ledger 41 PASS, 19 RECORDED, 0 FAIL.
- **snapshots:** 130 s; 48 PASS, 2 RECORDED. Reading the protocol from a read-only job folder: 43 PASS, 1 RECORDED (GPU model on CPU), all three SHA256SUMS checks PASS. A rerun reproduced every contrast exactly.
- **Notebook:** executed for both phases with no errors (9 and 7 images).
- **Launcher:** its copy, summary and SHA256SUMS steps were dry-run on the smoke outputs.
- **Shift fixture:** even after one update it separates the readouts. The patch-locked affine head lags by the full shift (median |d| = 3.00 px at 3 px); the image FCN follows the input (0.00 px).
- These numbers say nothing about the real outcome: the readouts had 1–2 updates.

## Verification of the Stage 2 snapshots job (2026-12-06)

Iman submitted job 62760694 (`snapshots`, protocol from `job_62758370/`). It ran on nid002768 (A100-SXM4-40GB) from 10:14 to 10:27 PST (12 min 56 s) and exited 0 with V2-02A PASS and V2-02B PASS. The ledger has 52 rows: 52 PASS, 0 FAIL.

**Independent check** (`verified_job62760694/independent_check/verify_stage02_snapshots.py`, `python -I`, no package import): **16/16 pass**.
- **Integrity:** both job folders match their `SHA256SUMS` and are read-only. The GPU is right, and the notebook has no error output.
- **Protocol:** the protocol used equals the design job's file byte for byte.
- **Design rows:** they are unchanged. The snapshots job added three columns (`arm`, `seed`, `milestone`), which are empty on the design rows.
- **Weights:** the 8 snapshot files on disk and the pretrained weights match Stage 0's `snapshots.csv` and the preflight, both file and state SHA-256.
- **Caches:** the 9 cache keys are the fingerprints of their records, and the records differ only in the encoder. All 72 cache files were re-hashed (29.73 GB).
- **Per encoder,** recomputed from the raw exports: AP, P@100, AP per angle, offsets, top-16 share and multi-peak recall. Margins and positive-family counts come from `control_metrics.csv`.
- **Pretrained refit:** it equals the design job's selected head. Same head hash, same AP, and identical `ap_events`, `candidates`, `references` and `matches`.
- **Heads and fits:** all 9 heads re-hash correctly. Every encoder made 500 finite updates on the design job's batches, and the pretrained losses are identical.
- **Contrasts:** the seed means and per-seed values are rebuilt from the per-encoder rows. The MDEs equal (z₀.₉₇₅ + z₀.₈) × bootstrap SD × √(7/n) for n = 7, 14 and 28.

**Frozen copy:** `reports/v2/stage_02/verified_job62760694/`, read-only, with its own `SHA256SUMS` over 125 files.

**Results:** the frozen readout (`affine_b02`, 20 epochs) refitted on each encoder (validation, 7 families):

| Encoder | AP | P@100 | Margin (95% family interval) | Families + |
| --- | --- | --- | --- | --- |
| pretrained | 0.10931 | 0.3607 | +0.0481 [+0.0250, +0.0735] | 6/7 |
| physical_fixed, seeds 0/1, epoch 5 | 0.10880 / 0.10865 | 0.3598 / 0.3593 | +0.0476 / +0.0471 | 6/7 |
| physical_fixed, seeds 0/1, epoch 10 | 0.10868 / 0.10855 | 0.3598 / 0.3594 | +0.0478 / +0.0471 | 6/7 |
| poisson_only, seeds 0/1, epoch 5 | 0.10883 / 0.10881 | 0.3594 / 0.3599 | +0.0476 / +0.0476 | 6/7 |
| poisson_only, seeds 0/1, epoch 10 | 0.10873 / 0.10873 | 0.3594 / 0.3599 | +0.0475 / +0.0475 | 6/7 |

The readout reads the frame on every encoder: each snapshot keeps the pretrained margin within 0.001.

**Paired contrasts** (seed mean; 95% whole-family interval, 2,000 resamples; MDE at 80% power, two-sided 5%):

| Contrast | Epoch | ΔAP | Bootstrap SD | MDE 7 / 14 / 28 families | ΔP@100 |
| --- | --- | --- | --- | --- | --- |
| physical − pretrained | 5 | **−0.00059** [−0.00112, −0.00027] | 0.00022 | 0.00062 / 0.00044 / 0.00031 | −0.0012 [−0.0027, +0.0002] |
| physical − pretrained | 10 | **−0.00070** [−0.00128, −0.00032] | 0.00024 | 0.00068 / 0.00048 / 0.00034 | −0.0011 [−0.0028, +0.0005] |
| physical − Poisson | 5 | −0.00010 [−0.00024, +0.00001] | 0.00006 | 0.00018 / 0.00013 / 0.00009 | −0.0001 [−0.0008, +0.0003] |
| physical − Poisson | 10 | −0.00012 [−0.00030, +0.00002] | 0.00008 | 0.00023 / 0.00016 / 0.00011 | −0.0000 [−0.0009, +0.0008] |

- **What V1's SSL did to the readout that reads the frame:**
  - Physical-view SSL *lowered* AP slightly against the pretrained encoder, by 0.0006–0.0007. The interval excludes zero at both milestones, and both seeds agree (−0.00052 / −0.00066 at epoch 5).
  - Physical and Poisson-only views are indistinguishable: −0.0001, with intervals that reach zero.
  - Every AP difference is more than 10× smaller than the +0.01 smallest useful gain.
- **The MDE re-estimate.** With the V1 readout, Stage 0 had physical − pretrained SD 0.0014 (MDE 0.0028 at 14 families). With this readout the SD is 0.00022–0.00024 and the MDE 0.00044–0.00048, so 14 fresh families can resolve a +0.01 gain easily. Physical − Poisson: SD 0.00006–0.00008, MDE 0.00013–0.00016 (Stage 0: 0.0002 and 0.0004).
- **Caveat on the MDE:** it is small partly because V1's SSL barely changed block 2 (3–7% token change; see the agent check above). An SSL run that moves block 2 more, such as the Stage 4 patch loss, may vary more between families. The bootstrap also resamples families only; with 2 seeds, seed variance is not in the interval.

## Verification of the Stage 2 design job (2026-12-06)

Iman submitted job 62758370 (`design`) on 2026-12-06. It ran on nid002396 (A100-SXM4-40GB), from 09:02 to 09:22 PST (20 min 08 s), and exited 0 with V2-02A PASS and V2-02B PENDING. The ledger has 70 rows: 49 PASS, 21 RECORDED, 0 FAIL.

**Integrity.** `sha256sum -c` passes on all 93 files of `job_62758370/`, and every file is read-only. The log and the preflight both show the A100-SXM4-40GB. The weights SHA-256 equals the V1 config (`08c60483…`), and the executed notebook has no error output.

**Independent check** (`verified_job62758370/independent_check/verify_stage02.py`, `python -I`, no package import): **32/32 pass**. It recomputes:
- AP, P@100 and AP per angle, from the raw exports of the three exported models;
- the 256-offset counts, top-16 shares and multi-peak recall;
- every margin, positive-family count and content-target flag, from `control_metrics.csv`;
- the 14 head hashes, from their `.pt` files;
- the cache key, from its record. The frame order is the sorted probe IDs, and the 8 cache files' SHA-256 and sizes match (3.303 GB);
- the protocol hash and the selection.

It also compares the V1 control with the verified V1 evidence:
- `affine_b11` makes the same 500 batches with identical losses as the V1 fits.
- Its 5- and 20-epoch heads equal the verified V1 heads bitwise.
- Its 1,239,729 validation events equal V1's raw export in frame, rank, hit, reference and score value. V1 stores the score as float32, V2 as float64; the values are equal.

**Frozen copy:** `reports/v2/stage_02/verified_job62758370/`, read-only, with its own `SHA256SUMS` over 99 files. It holds `job_62758370/`, with the job's digests kept as `job_SHA256SUMS`, plus `independent_check/` and `agent_checks/`.

**Results (validation, pretrained encoder, 525 frames, 7 families; margin = AP − max(prior, wrong frame), 95% family interval):**

| Readout | Epochs | AP | Prior | Wrong frame | Margin | Families + | P@100 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| affine block 2 | 20 | **0.1093** | 0.0612 | 0.0434 | **+0.048 [+0.025, +0.074]** | 6/7 | **0.361** |
| affine block 2 | 5 | 0.0828 | 0.0595 | 0.0594 | +0.023 [+0.015, +0.028] | 5/7 | 0.283 |
| affine block 5, 8, 11 | 5 / 20 | 0.054–0.065 | 0.057–0.064 | 0.048–0.064 | −0.003 to +0.003 | 1–3/7 | 0.17–0.21 |
| decoder block 11 | 5 / 20 | 0.0060 / 0.0236 | 0.0015 / 0.0126 | 0.0038 / 0.0165 | +0.002 / +0.007 | 2/7, 4/7 | 0.07 / 0.15 |
| decoder blocks 2+5+8+11 | 5 / 20 | 0.0141 / 0.0323 | 0.0300 / 0.0196 | 0.0133 / 0.0196 | −0.016 / +0.013 | 0/7, 4/7 | 0.13 / 0.16 |
| image-only FCN (diagnostic) | 5 / 20 | 0.0281 / **0.1285** | 0.0078 / 0.0181 | 0.0100 / 0.0276 | +0.018 / **+0.101** | 6/7, 7/7 | 0.235 / 0.364 |
| Stage 1 template (reference) | | 0.0753 | | 0.0180 | | | 0.423 |

- **Selected:** `v2r1-affine_b02-e020`, **content-reading**, so the protocol is not provisional. Five models meet the target: affine b2 at 5 and 20 epochs, the 4-block decoder at 20 epochs, and the FCN at 5 and 20 epochs (the FCN is not selectable). The rule takes the highest AP among the DINO readouts.
- **Only block 2 reads the frame.** Blocks 5, 8 and 11 sit at the content-free floor, like V1, and get worse with longer fits. The block-11 head reproduces V1 exactly (AP 0.06541 / 0.05444).
- **Content tests on the selected readout:**
  - Fitted on wrong-frame donor labels, it scores AP 0.0539, below its own prior (0.0612) and far below the paired fit (0.1093).
  - On the 9 training panel frames for 300 updates, it reaches AP 0.42, so a patch-wise linear head cannot memorise even 9 frames.
- **Sub-patch position:**
  - Share of predictions on the 16 offsets V1 favoured (0.0625 if uniform): V1 head 0.54 (primary) and 0.51 (first 100); selected readout 0.26 and 0.29; FCN 0.07 and 0.08.
  - Shift fixtures, largest median displacement: 3.00 px (V1 head), 1.41 px (selected), 0.00 px (FCN).
  - References sharing a patch are recalled in the first 100 at 0.077, against 0.062 for references alone.
- **The decoders overfit rather than fail to train.** At 20 epochs their training loss is 0.99 and 0.89, while validation loss rises from 1.47 and 1.48 (epoch 2) to 2.03 and 2.21. Their smooth maps also have few local maxima. At 5 epochs the block-11 decoder has 99k candidates over the 525 frames, against 1.0–1.3M for the affine heads, so only 4% of references can be matched at all (affine heads: 36–47%). That caps its AP near the validation-loss minimum. At 20 epochs it reaches 0.17 (4-block decoder: 0.21). Under V1's untuned protocol, a decoder adds no frame content that the block-2 affine head misses.
- **The image-only FCN (56k parameters, 67 px receptive field) beats every DINO readout on AP.** It reaches 0.1285 with a +0.101 margin, positive in 7/7 families. Pixel-level content is available to a small local network; the best DINO token readout recovers less.

**Measured budget** (`budget_measurements.csv`):
- **Head update time, relative to `affine_b11`** (0.0063 s/update):
  - decoder: ×6.4 (block 11) and ×6.9 (4 blocks); Stage 0 assumed ×20;
  - image FCN: ×63;
  - affine on blocks 2/5/8: ×1.0.
- **Features:** the forward pass takes 0.00045 s/frame (TF32, 4 blocks). Extraction plus the cache write took 14 s.
- **Cache:** 3.303 GB per encoder, so 29.7 GB for nine, as Stage 0 planned.
- **Scoring** dominates: 63–69 s per affine head on the CPU.

**What the snapshots job will measure** (agent check, CPU, 8 validation frames, fp32: `verified_job62758370/agent_checks/block_change.{py,log}`; it imports the package, so it is not part of the independent check):
- **V1 SSL changes block 2 in every snapshot, but much less than block 11.**
  - Relative L2 token change at block 2: 4.1–6.7% (physical_fixed), 3.0–3.8% (poisson_only).
  - At block 11: 36–42%.
- **Where the change comes from:** V1 trained block 11 fully and put LoRA (scale 1/32) on Q and V of blocks 0–10. The LoRA B factors of blocks 0–2 are non-zero (max |B| 0.006–0.010).
- **What this means:** the paired contrasts in the snapshots job ask whether SSL improved the readout that reads the frame (block 2). That block received only the small LoRA share of the adaptation.
- **A limit of the ledger:** its "snapshot tokens differ" row checks block 11 (the config's last cached block), not block 2; the agent check above covers block 2.

## Verification of Stage 1 (2026-12-06)

Iman ran the command on login36. `stage.json` was written at 2026-12-06 14:54:59 UTC, in 635 s, and the run exited with V2-01A PASS and V2-01B PASS.

**Agent checks**
- **Reproducibility.**
  - All 11 output tables match the agent's scratchpad dry run byte for byte, and so do all 40 export and figure files.
  - `checks.csv` differs only in the config path and digest; the dry run used a scratch config.
  - The run's config digest `b3c5f249b4ff…` is that of the current `configs/pilot_v2.yaml`.
- **Independent check: 19/19 pass** (`independent_check/verify_stage01.py`, no `dinoexplora_pilot` import). It recomputes:
  - the template's validation AP (0.075343), P@100 (0.42299) and AP at each angle from the float64 AP events, within 0.001 of the prompt's values, and the pooled AP exactly as `control_metrics.csv` gives it;
  - for 5 validation frames, the hybrid correlation from the raw stack (SHA-256 re-checked), with its own FFT. Every exported template candidate:
    - has its score within 1e-12;
    - lies outside the beam and edge cuts;
    - is an 8-neighbour local maximum;
    - appears in descending score order;
  - the pretrained head's AP (0.065405) and P@100 (0.2149) from V1's raw AP events. The template export's 253,815 references equal V1's, in order;
  - both wrong-frame derangements: no family maps to itself, and each split forms one cycle (21 train and 7 validation families);
  - the exact oracle (F1 = AP = P@100 = 1 on both splits), and no FAIL rows in either ledger.
- **Frozen.**
  - `reports/v2/stage_01/verified_login36_20261206T145459Z/` holds the 13 output files, the 40 files of `exports/` and `figures/`, and `independent_check/` (the script and its log). `SHA256SUMS` lists all 55.
  - The folder is read-only, and its contents match the live outputs exactly.
  - A rerun of `controls` or of the notebook rewrites only the live `reports/v2/stage_01/*` files. The export writer replaces only its own six Parquet files and deletes nothing.

## Stage 1: the command (as run)

On a **login node (CPU only)**, from the project root. It takes about **11 min** and **3.5 GB** of memory (Iman's run: 635 s wall; agent dry run: 641 s wall, 0.34 CPU-h). It uses no GPU, trains nothing and creates no frames.

```bash
cd /pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
/pscratch/sd/i/iman/0_conda/DINOexploraNewDataset/bin/python -m dinoexplora_pilot.v2 controls --config configs/pilot_v2.yaml
```

The run exits 0 only if both checks pass, and prints a JSON summary of the checks, the outputs with their SHA-256 and the elapsed time. As an alternative, run `notebooks/v2/v2_stage01_controls_check.ipynb` (Run All, kernel `dinoexplora-newdataset`). It calls the same `run_controls`, then shows:
- the ledgers;
- the trace table and the beam-radius plot;
- the registered overlays and trace crops;
- the fixtures and mismatch interval plots, and the pairing refusals;
- the anchors, the controls per model and per angle, the per-family content margins and the observability curves.

**Reads only** (read-only V1 evidence):
- the verified probe frame table and the A7 cache (1,575 train + 525 validation frames);
- the 84 V1 stack files (each re-hashed);
- the nine saved validation exports, mean maps and panel heatmaps;
- the Stage 6 pretrained training export, the V1 clean manifest (SHA-256 pinned) and the Stage 0 verified `snapshots.csv` (`controls.stage0_verified`).

**Expected outputs** in `reports/v2/stage_01/`:
- **Checks and deliverables:**
  - `checks.csv`, `stage.json`;
  - `alignment_checks.csv` (the V2-01A ledger, 98 rows), `anchors.csv` (the V2-01B ledger, 264 rows);
  - `control_metrics.csv` (every control pooled and per angle, depth band and family), `frame_counts.csv` (per frame);
  - `figures/` (9 registered overlays, `trace_cases`, `fixtures_aggregate`, `validation_controls_aggregate`, `validation_by_angle_aggregate`, `observability_aggregate`; each PNG with its CSV).
- **Supporting tables:** `trace.csv`, `translations.csv`, `mismatches.csv`, `pairing.csv`, `observability.csv`, `content_margins.csv`, `derangement.csv`.
- **Template exports:** `exports/control=template/split={train,validation}/` (V1's six Parquet tables, float64 scores).

**Evidence to return:**
- the console JSON (or the executed notebook);
- `reports/v2/stage_01/checks.csv` and `stage.json`;
- the time the run finished.

The agent then compares every table with the dry run and runs the independent check (`verify_stage01.py`, 19 checks, no `dinoexplora_pilot` import). It then freezes `reports/v2/stage_01/` into a read-only `verified_<host>_<UTC>/` folder with `SHA256SUMS`.

**Values** (dry run = Iman's run):

| Item | Expected |
| --- | --- |
| V2-01A | PASS: 98 rows, 92 PASS, 6 RECORDED, 0 FAIL |
| V2-01B | PASS: 264 rows, 264 PASS |
| template, validation (525 frames) | AP 0.075343, P@100 0.42299; AP 0.17180 / 0.07799 / 0.02462 at 1 / 2 / 4 mrad |
| template, train (1,575 frames) | AP 0.08017, P@100 0.39935 |
| pretrained head / mean-map prior, validation | AP 0.065405, P@100 0.21490 / F1 0.162528, AP 0.063554 |
| exact oracle; ideal Gaussian target | F1 = AP = P@100 = 1 on both splits; ideal-target ceiling recall = precision = AP = 1 |
| translations (1/5/8/16 px, both axes) | 224/224 cases exact: synthetic 8, template 72, ideal target 72, saved heatmap 72 (largest score change 1.1e-16) |

## Stage 1 results (verified)

**V2-01A: image, target and scorer agree in detector coordinates.**
- **Trace** (the 9 seeded V1 validation panel frames, thin/middle/thick at 1/2/4 mrad), 13/13 checks pass:
  - the depth index holds the frame's thickness (axes (row, col, depth));
  - the q grid is zero at (128, 128);
  - the vacuum probe's centroid is at (128, 128), and `ifftshift` moves it to FFT index (0, 0) within 2.5e-7 px;
  - the probe's half-maximum radius is within 0.21 px of A7's `r_DB − 1 = α/(λΔq)`: 2.62/4.88/9.99 against 2.54/5.08/10.16 px;
  - the count transform is within 2.3 σ of its expected total;
  - the model input window decodes back to the log window (difference < 2e-7);
  - A7 recomputed on the `dataPots` plane equals the cached record and the verified digest;
  - the Gaussian target equals the Stage 3 mass and pixel counts;
  - both saved heatmaps (pretrained, physical s0 e5) decode to exactly their exported candidates, counts and matches.
  - At 1 and 2 mrad, the template's maximum inside the beam disk is exactly (128, 128). An ad hoc agent scan of all 525 validation frames found the same in 350/350 frames at 1–2 mrad. At 4 mrad, 36/175 frames peak on an overlapping Bragg disk inside the beam radius, so 4 mrad is recorded, not required.
- **Fixtures:**
  - Synthetic asymmetric disks: correlation finds all 7 centers, integer centers at 0 px and subpixel ones within 0.71 px. Convolution and an uncentered probe find 0 of 7.
  - 11 impulses decode to exactly their pixels in score order, edge and beam cuts included, with the hand-worked offset IDs. `pixel_shuffle(16)` places every token channel at its pixel, including V1's record (patch (2, 7), channel 59 → (35, 123)).
  - All 224 translation cases are exact.
- **Mismatches:**
  - Swapped axes and reference shifts of 3, 5, 8 and 16 px along either axis all lower template AP. The upper 97.5% family-bootstrap bound is below 0, e.g. swapped axes ΔAP −0.033 [−0.065, −0.009].
  - Labels from the farthest depth of the same stack are invisible to localization: ΔAP −0.0007 [−0.004, +0.002]. That error is caught where it belongs: `verify_pairing` refuses those labels, and a wrong depth index is refused on read.
  - The other field's labels for the ThB6 regression specimen at 260 Å are refused at all three angles, although they share all 430 centers.
- **Oracle and ceiling:** the injected exact and rounded references give F1 = AP = P@100 = 1. The ideal Gaussian targets at the real label density decode to recall = precision = AP = 1 on both splits, so decoding and NMS cost nothing.

**V2-01B: anchors reproduced on the same 525 frames.**
- All 11 prompt anchors are within 0.001: template AP, P@100 and per-angle AP; pretrained AP and P@100; physical P@100 0.2089/0.2097; prior F1 and AP.
- All nine saved heads and their mean-map floors equal their V1 `metrics.json` exactly (counts exact, rates within 1e-12).
- Every export holds the 525 frames with the A7 references in order, and every mean map is the Stage 0 identified file.

**Content controls** (validation; wrong frame = the same angle and depth from the next family in a keyed cyclic derangement, shared by every model):

| Model | AP | mean map | wrong frame | AP margin over the stronger control | P@100 margin | families with a positive margin |
| --- | --- | --- | --- | --- | --- | --- |
| template | 0.0753 | — | 0.0180 | +0.0573 | +0.295 | 7/7 |
| pretrained head | 0.0654 | 0.0636 | 0.0567 | +0.0019 | −0.018 | 1/7 |
| Poisson heads (4) | 0.0639–0.0642 | 0.0604–0.0611 | 0.0585–0.0590 | +0.0030 to +0.0037 | −0.016 to −0.011 | 1/7 |
| physical heads (4) | 0.0640–0.0643 | 0.0601–0.0615 | 0.0585–0.0591 | +0.0027 to +0.0039 | −0.014 to −0.009 | 1–2/7 |

No saved V1 head meets the Stage 2 development target (pooled AP ≥ 0.01 above both controls, positive in a majority of families). Every head's P@100 is *below* its own mean-map prior, and the calibrated template beats both. This confirms the V1 diagnosis: the token readout carries little frame content. It is not an alignment or scoring error.

**Observability** (share of A7 references with a template local maximum within 2 px): validation 0.47 / 0.25 / 0.13 at 1 / 2 / 4 mrad (train 0.52 / 0.29 / 0.14). At 2 and 4 mrad, overlapping references (another within two disk radii) are resolved less often than isolated ones. `observability.csv` breaks this down by depth band and I_G bin.

**Departures** (also in `stage.json`):
- The trace uses the 9 seeded validation panel frames, whose saved heatmaps exist. Every other check covers all 525 validation and 1,575 training frames.
- "Resolved by the measurement" means a template local maximum within 2 px (ranked matcher). A7's ring z-score is not applied to the template.
- Template scores stay float64 in the Stage 1 tables; V1's float32 export cast would merge distinct template scores.
- The family bootstrap of the template mismatches uses `LevelAP(..., tp_levels_only=True)`: only score levels holding a TP, which gives the same AP up to summation order. Stage 0 code paths are unchanged.

## Verification of Stage 0 (2026-12-05)

Iman ran the command on login36. `stage.json` was written at 2026-12-06 03:26:10 UTC, in 584 s, and the run exited with V2-00A PASS and V2-00B PASS.

**Agent checks**
- **Reproducibility.** Eleven of the twelve output tables are byte-identical to the agent's scratchpad dry run. `checks.csv` differs only in the output paths and the config digest. The three frozen registry files carry exactly the expected digests.
- **Independent check: 19/19 pass** (`independent_check/verify_stage00.py`, no `dinoexplora_pilot` import). It:
  - re-hashes the frozen files;
  - rebuilds all 11,425 entity families with its own union-find (950 families);
  - confirms the 1,000 V1 family IDs, the V1 roles (21/7/14) and 4/2/6 roles per system;
  - confirms the fresh holdouts have no prior use, and that 0 key values are shared between role groups;
  - re-freezes the top-16 offsets from the raw Stage 6 training candidates and recomputes every top-16 share exactly;
  - recomputes the pretrained validation AP (0.065405) and P@100 (0.2149) from the raw AP events;
  - rebuilds both Stage 8 seed-mean contrasts from the published group counts with V1's stream, one draw at a time.
- **Frozen.** `reports/v2/stage_00/verified_login36_20261206T032610Z/` holds 17 files plus `SHA256SUMS`, and `frozen_registry.sha256` lists the dataset-root files. The folder and the registry/split CSVs are read-only. A rerun of `audit` or of the notebook rewrites only the live `reports/v2/stage_00/*` files. It re-reads the frozen registry and stops if its bytes would change.

## Stage 0: the command (as run)

On a **login node (CPU only)**, from the project root. It takes about **10 min** and **3.3 GB** of memory (dry run: 559 s wall).

```bash
cd /pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
/pscratch/sd/i/iman/0_conda/DINOexploraNewDataset/bin/python -m dinoexplora_pilot.v2 audit --config configs/pilot_v2.yaml
```

The run exits 0 only if both checks pass, and prints a JSON summary of the checks, the outputs with their SHA-256 and the design. As an alternative, run `notebooks/v2/v2_stage00_audit_check.ipynb` (Run All). It calls the same `run_audit`, then shows the evidence tables and 4 figures: the threshold curves, the probe-budget curves, the 256-offset heatmaps and the precision projection.

**Expected outputs** in `reports/v2/stage_00/`:
- **Checks and deliverables:** `checks.csv`, `stage.json`, `v1_evidence.csv`, `patch_offsets.csv`, `cohort_plan.json`.
- **Supporting tables:** `snapshots.csv`, `threshold_curves.csv`, `budget_curves.csv`, `offset_shares.csv`, `validation_metrics.csv`, `test_contrasts.csv`, `strata.csv`, `stage_budgets.csv`, `inventory.csv`.

**Written once** under the V2 dataset root. A rerun must reproduce the same bytes or it stops:
- `registry/families_v2-cohort-v1.csv`
- `registry/entities_v2-cohort-v1.csv`
- `splits/v2-cohort-v1_roles.csv`

**Evidence to return:**
- the console JSON (or the executed notebook);
- `reports/v2/stage_00/checks.csv` and `stage.json`;
- the time the run finished.

The agent then freezes `reports/v2/stage_00/` into a read-only `verified_<host>_<UTC>/` folder with `SHA256SUMS`.

**Values** (dry run = Iman's run):

| Item | Expected |
| --- | --- |
| V2-00A | PASS: 615 claims, 592 PASS, 23 RECORDED, 0 FAIL; top 16 offsets `176, 80, 91, 181, 187, 85, 0, 11, 5, 240, 16, 86, 186, 136, 182, 90`; 420 offset groups × 256 offsets; 34 identified V1 model files |
| V2-00B | PASS: 11/11 registry checks; roles 28 fresh test, 14 fresh validation, 42 training expansion, plus V1 21 train / 7 validation / 14 retired test |
| roles split SHA-256 (`splits/v2-cohort-v1_roles.csv`) | `efebe87a43d46e47dc1e397975ce9abc0505f739d2e1912f3c9393058f0e432d` |
| entity membership SHA-256 | `26750223533a964d16b9e3586f1b1abb6f10027793a59de174b0b94827f9be9a` |
| `families_v2-cohort-v1.csv` / `entities_v2-cohort-v1.csv` | `0fcfeed3640b…` / `6743e3667a8b…` |

The 23 RECORDED rows cover values no saved file can reproduce:
- 14 probe-budget AP values: the heads at 20/50/100 epochs and the mean maps exported counts but no AP events. The heads are saved for a GPU re-score in Stage 2.
- 9 validation mean-map floor F1 values: V1 exported no floor tables.

## Stage 0 results (verified)

**V1 reconstruction.** Every prompt anchor reproduces from identified files:
- **Identities:** plan, protocol and lock fingerprints (`dd3692ef6e37…`, `8221c9bfb60f…`, `a7e0160317dc…`).
- **Test (published evidence only):** test F1 of the 5 locked models. Both seed-mean contrasts and their whole-family intervals are rebuilt with V1's resampling stream: physical − pretrained +0.00177 [−0.00035, 0.00361], physical − Poisson −0.00017 [−0.00037, 0.00001].
- **Validation:** P@100 = 0.215 (pretrained) and 0.209/0.210 (physical, epoch 5). F1 peaks at threshold 0.6 for all 5 models. The epoch-5 winner holds for both physical seeds.
- **Probe-budget curves:** validation AP 0.0654 → 0.0489 and F1 0.1621 → 0.1547 from 5 to 100 epochs.
- **Patch offsets:** the top-16 share is 0.543 (pretrained), 0.459/0.460 (physical) and 0.109 (rounded references); available pixels are near-uniform (0.062).
- The Stage 2 reuse list, with SHA-256 of every snapshot, head, mean map and checkpoint, is `snapshots.csv`.

**Proposed cohort** (`v2-cohort-v1`, seed 0, keyed rank per crystal system):
- **Registry:** 11,425 catalog entities (1,000 unrotated specimens + 10,425 catalogued orientations) form 950 families. All 1,000 V1 family IDs are unchanged.
- **Roles:** fresh test 4, fresh validation 2 and training expansion 6 in each of the 7 systems. This gives 28 / 14 / 42 families, and 63 training families with V1's 21. The full design is feasible.
- **Disjointness:** no formula, material ID, structure digest, composition, parent or alias is shared between training, development selection, fresh validation, fresh test and the retired V1 test.

| System | Families | Fresh-eligible | V1 train / val / retired test | Fresh test | Fresh val | Train expansion |
| --- | --- | --- | --- | --- | --- | --- |
| cubic | 173 | 160 | 3 / 1 / 2 | 4 | 2 | 6 |
| hexagonal | 95 | 85 | 3 / 1 / 2 | 4 | 2 | 6 |
| monoclinic | 148 | 136 | 3 / 1 / 2 | 4 | 2 | 6 |
| orthorhombic | 208 | 192 | 3 / 1 / 2 | 4 | 2 | 6 |
| tetragonal | 135 | 124 | 3 / 1 / 2 | 4 | 2 | 6 |
| triclinic | 70 | 63 | 3 / 1 / 2 | 4 | 2 | 6 |
| trigonal | 112 | 102 | 3 / 1 / 2 | 4 | 2 | 6 |

The remaining families are 778 fresh reserve, 37 used reserve and 9 ineligible.

**Usage audit.** Fresh holdouts exclude 79 families with recorded prior use:
- the 21 V1 train, 7 validation and 14 retired test families;
- the families with uuid- or sim-ID-named data in the 11 generated roots (archive, sensitivity, smoke, unrotated pilots, gate-4, V1 clean and smoke);
- the families on the development/QA lists.

**Precision** (V1 development families, AP at update 250, 2,000 whole-family resamples):

| Contrast | Point (seed mean) | Bootstrap SD | MDE, 7 dev families | MDE, 14 fresh val | MDE, 28 fresh test |
| --- | --- | --- | --- | --- | --- |
| physical − pretrained (AP) | −0.0012 | 0.0014 | 0.0040 | 0.0028 | 0.0020 |
| physical − Poisson (AP) | +0.0001 | 0.0002 | 0.0005 | 0.0004 | 0.0003 |

Both are well below the planning gain of +0.01 AP. Caveat: V1's affine probe sits at the content-free floor. A content-reading detector may vary more between families, so Stage 2 re-estimates this with its chosen readout.

**Proposed stage budgets.** All rates are measured in V1 except the declared assumptions: patch cost ×1.3, decoder ×20, 0.5 h overhead per job. Full rows are in `stage_budgets.csv`.

| Stage | GPU-h | CPU-h | Storage (GB) | Cached data used |
| --- | --- | --- | --- | --- |
| 0 audit | 0 | 0.25 | 0 | all V1 evidence |
| 1 controls | 0 | 0.28 | 0 | V1 clean stacks, vacuum probes, A7 cache, validation exports |
| 2 probe | 0.89 | 0 | 29.7 (feature cache) | pretrained + 8 V1 EMA snapshots, probe-budget heads |
| 3 data | 1.25 (210 fields, 756 stacks) | 0.21 | 15.1 | 21 V1 training quartets, 7 V1 validation stacks |
| 5 compare (32 runs, 4 cells) | 7.20 | 0.57 | 24.0 | V1 global runs at 21 families / 500 updates, only if the full identity matches |
| 6 locked test | 0.04 | 0.25 | 2.6 | fresh-test stacks generated sealed in Stage 3 |
| 7 review | 0 | 0.50 | 0 | |
| 8 live notebook | 3.0 | 0 | 0 | |

Stage 4 (`verify_ssl`) is not priced yet: it measures the patch-loss cost that the Stage 5 estimate assumes.

**Registered for Stages 6–7** (in `cohort_plan.json`, `endpoints`):
- **Primary endpoint:** pooled ranked AP at 2 px on the fresh final-test families, clean regime.
- **Primary contrasts:** physical-patch − pretrained, and physical-patch − Poisson-patch.
- **Secondary:** F1@0.5, P@100, PR curves, a validation-calibrated threshold, low dose at 1e6.
- **Uncertainty:** whole-family bootstrap with ≥ 2,000 draws and identical resamples for every model; Bonferroni 97.5% for individual confirmatory claims.

## Decisions for Iman

**Decided by Iman on 2026-12-06, after Stage 2:**

1. **Exclude 17_DINOexplora training families from both fresh V2 holdouts** (the fresh validation and the locked test).
   - **Scope:** the exclusion covers the entire family, including related structures and orientations. Any family with a member in 17_DINOexplora's training split (`v1.prior_manifest`) is ineligible for a fresh holdout. Stage 0 found that 31 of the 42 reserved families overlap 17's training split. Every crystal system has replacements: 19 (triclinic) to 59 (orthorhombic) fresh-eligible families with no 17 training member.
   - **Targets kept:** 14 fresh validation families (2 per system) and 28 locked-test families (4 per system).
   - **Before any frame is generated:** freeze a new cohort version, save its split hashes and verify zero overlap.
   - **Limited to the fresh holdouts:** existing training and development data can still be used. Agent's reading: 17's validation and test membership stays recorded, not excluded, and families in 17's training split stay eligible for the training expansion.
   - **Implementation note:** `cohort.version` (`v2-cohort-v1`) must stay unchanged, with the revised cohort under its own config key. The Stage 1 and Stage 2 wrong-frame derangement is keyed on that string (`stage01.py`, `stage02.py`), and the Stage 0 freeze is named after it.
2. **Smallest practically useful gain: +0.01 absolute pooled AP at 2 px** (for example, 0.109 → 0.119).
   - Smaller gains and losses are reported with their paired intervals.
   - The Stage 2 MDE describes sensitivity under the V1 checkpoints and the block-2 readout only. Re-estimate it for patch-level SSL, where family and seed variability may differ.
3. **Sequencing:**
   - **First, Stage 3 planning and a training-only smoke run:** freeze the revised cohort, cost the expansion, and verify the orientation, physics and label pipeline on a small sample.
   - **Then, before bulk generation,** verify the Stage 4 patch loss on the **21 cached V1 training families**. That pilot checks the implementation and the GPU cost.
   - **Then bulk generation.** The larger-data experiment remains worth doing, because Stage 2 tested only the original global SSL objective through 500 updates.

**Decided by Iman on 2026-12-06, after Stage 4:** mp-1027278 option 1 (accept 41 zone axes; 62 pools), and the `planning.assumptions` update (1.13, `ssl_step_s` 0.39, `data_wait_s` 0.049). See "Decisions after Stage 4" at the top. The two bullets below on the budget and the shortfall are kept as the record.

**Still open (before 2026-12-06):**
- **Budget assumptions:** only the patch cost factor remained. Stage 4 measured it as 1.127 [1.116, 1.137]; the proposed update to `planning.assumptions` is item 4 of "Next: bulk generation". Stage 2 measured the other two: the decoder fit factor is ×6.4–6.9 (Stage 0 assumed ×20), and the layer cache is 3.30 GB per encoder.
- **Orientation shortfall (Stage 3, agent's reading):** one of the 21 orientation-experiment parents, mp-1027278 (hexagonal), has only one zone axis that passes the 5° distinctness rule. Its five catalogued zone axes all lie within 10° of the parent's axis. [2 2 1] (10.0°) is chosen; each of the others is within 5° of the parent or of [2 2 1] under the metric symmetry. The plan therefore has 41 extra orientations instead of 42. The rule was not tuned after the data were seen. Iman may accept this or ask for another rule. Either way, it changes no command in this session. The three options, with their costs and effects, are item 3 of "Next: bulk generation".
- **What Stage 4 needs from Stage 3:**
  - the verified `v2-cohort-v2` freeze (`verified_login24_20261206T214222Z/`) and the smoke's measured rates (`verified_job62769760/`);
  - nothing new to generate: the patch-loss pilot runs on the 21 cached V1 training families.

  The pilot then measures the patch cost factor (×1.3 assumed) and the SSL step time, and checks the loader against finding 1: it must read whole stacks, the 63-family working set is 6.2 GB against a 2.5 GB cache per worker, and a first read costs 17.9 ms per stack. After the pilot comes the bulk generation: one GPU job, about 0.43 GPU-h at the smoke's measured rates (0.95 at V1 rates), 0.3 CPU-h and 27.3 GB. V2-03B is then re-run on the bulk data.

## Files added for V2 Stage 0

- `configs/pilot_v2.yaml`
- `src/dinoexplora_pilot/v2/{__init__, __main__, common, metrics, evidence, cohort, stage00}.py`
- `tests/test_v2_stage00.py` (10 tests, pass in 15 s)
- `notebooks/v2/v2_stage00_audit_check.ipynb`
- this file

## Files added or changed for V2 Stage 1

- `configs/pilot_v2.yaml`: new `controls` section (template, P@100, wrong-frame and bootstrap keys, isolation factor, trace dose, synthetic fixtures, prompt anchors, `stage0_verified`).
- `src/dinoexplora_pilot/v2/{controls, alignment, stage01}.py` (new).
- `src/dinoexplora_pilot/v2/__main__.py`: the `controls` action.
- `src/dinoexplora_pilot/v2/metrics.py`: an optional `tp_levels_only` flag on `LevelAP`, default off.
- `tests/test_v2_stage01.py` (9 tests; with Stage 0's, 19 pass in 16 s).
- `notebooks/v2/v2_stage01_controls_check.ipynb`.

## Files added or changed for V2 Stage 2

- `configs/pilot_v2.yaml`: new `probe` section (run ID, verified Stage 0/1 folders, GPU model, blocks, budgets, readouts, decoder and FCN sizes, content target, bootstrap, V1 control anchors, shift range, diagnostics, smoke `subset: null`).
- `src/dinoexplora_pilot/v2/{readouts, features, stage02}.py` (new): heads and canonical starts; multi-block tokens, grid check and keyed feature cache; the two phases.
- `src/dinoexplora_pilot/v2/__main__.py`: the `probe` action (`--phase design|snapshots`, `--protocol`).
- `tests/test_v2_stage02.py`: 13 tests. Together with Stage 0's and 1's, 32 pass in 23 s; one of the new tests loads the pretrained weights (`weights` marker).
- `notebooks/v2/v2_stage02_probe_check.ipynb`, `slurm/v2_stage02_probe.sbatch`.
- Ruff reports 5 findings in V1 files that already existed (`environment.py`, `stage00.py`, `tests/test_backbone.py`); they are left untouched.

## Files added or changed for V2 Stage 3

- `configs/pilot_v2.yaml`: new `cohort_v2` key (version `v2-cohort-v2`, the Stage 0 base files with their SHA-256, the 17 split to exclude) and `data_plan` section (verified Stage 0/2 folders, the frozen readout, orientation experiment, fresh-validation and reserved fresh-test recipes, smoke). `cohort.version` is unchanged.
- `src/dinoexplora_pilot/v2/{dataplan, orient, stage03}.py` (new): cohort revision, coverage, costs and run matrix; genuine orientations from the parent unit cell (`v2-orient-v1`); the three actions, smoke checks and figures.
- `src/dinoexplora_pilot/v2/__main__.py`: the `plan_data`, `generate` and `prepare_probes` actions (`--backend gpu|cpu`; `cpu` is for the agent's dry run only).
- `tests/test_v2_stage03.py`: 14 tests. With Stages 0–2, 46 pass in 24 s.
- `notebooks/v2/v2_stage03_data_check.ipynb`, `slurm/v2_stage03_smoke.sbatch`.
- `reports/v2/stage_03/independent_check/verify_stage03_plan.py`, `verify_stage03_smoke.py`.

## Files added or changed for V2 Stage 4

- `configs/pilot_v2.yaml`: a new `ssl_v2` section: run ID, the V1 run and schedules, the verified Stage 3 folder, the GPU model, the patch recipe and mask-token rule, the pilot order and loader settings, the preflight, timing exclusions and bootstrap, the loader benchmarks, the QA settings and flags, and smoke `null`. The V1 keys, `cohort.version` and `planning.assumptions` are unchanged.
- `src/dinoexplora_pilot/v2/patch.py` (new): the patch head, the keyed masker with A7's eligible patch centres, the masked-patch loss with the local-count Sinkhorn, and the V2 trainer (V1's update when λ = 0).
- `src/dinoexplora_pilot/v2/loader.py` (new): the instrumented stack cache and steps (per-worker counters, read times, private memory), the loader benchmark, page-cache eviction and read classification.
- `src/dinoexplora_pilot/v2/ssl_qa.py` (new): spatial QA (aligned, between-material, shifted and block-shuffled retrieval, layer drift, effective ranks, head states) and its flags.
- `src/dinoexplora_pilot/v2/{stage04, stage04_report}.py` (new): the `verify_ssl` action; its tables, the bootstrap, the measured run matrix and the figures.
- `src/dinoexplora_pilot/v2/__main__.py`: the `verify_ssl` action.
- `tests/test_v2_stage04.py`: 11 tests (about 2.5 min on a login-node CPU). With `tests/test_ssl.py` and the Stage 0–3 tests, 52 more pass in 1.5 min.
- `notebooks/v2/v2_stage04_ssl_check.ipynb`, `slurm/v2_stage04_ssl.sbatch`.
- `reports/v2/stage_04/independent_check/verify_stage04.py`.

## Files added or changed for V2 Stage 3 bulk

- `configs/pilot_v2.yaml` records the approved SSL timings, Stage 5 loader settings and accepted shortfall. The production bulk configuration uses all pools and 30 A7 workers.
- `src/dinoexplora_pilot/v2/__main__.py` exposes `--scope bulk` on the existing `generate` and `prepare_probes` actions. Both default to the Stage 3 smoke scope.
- `src/dinoexplora_pilot/v2/stage03_bulk.py` implements the bulk scope, frozen plan and per-pool checks, parallel A7 evaluation, figures and tables. The shared evaluator in `stage03.py` records each eligible annulus site, the nearest gap, and counts of lost, gained and modified labels. Orientation distances read each baseline stack once for the selected depths.
- `src/dinoexplora_pilot/v2/dataplan.py` and `cohort.py` apply the approved clock to new forecasts. `stage04.py` reads the historical factor from the verified Stage 3 matrix to reproduce the earlier estimate.
- `slurm/v2_stage03_bulk.sbatch` runs both actions and the notebook in one allocation. `src/dinoexplora_pilot/v2/stage03_snapshot.py` validates freshness, allocation identity, guarded paths and digests before publishing a read-only snapshot.
- `notebooks/v2/v2_stage03_bulk_check.ipynb` presents the scope, A7 totals, constructed cases and costs. `reports/v2/stage_03/independent_check/verify_stage03_bulk.py` checks the evidence with `python -I`, the pinned original structure builder and the original A7 detector.
- `tests/test_v2_stage03_bulk.py` covers pool membership and geometry, A7, SSL costs, CLI routing and stale or redirected snapshot inputs. The CPU rehearsal above records the results.
