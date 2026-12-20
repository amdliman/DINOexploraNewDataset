# V4 stage status

## V4 · Run v4-r1 completed: USEFUL GAIN EXCLUDED · 2026-12-20

V4 asks one question in two parts, following the [V4 brief](prompts/V4_DINOv3_Bragg_End_to_End.md). Does physics-guided DINOv3 adaptation (M1: same-field physical views, a trained patch projection and Gram anchoring) improve Bragg localization over the frozen pretrained encoder (M0)? Q1 measures this in the representation, using probes. Q2 measures it in complete predicted peak sets, using the agreement S and one identical head per encoder.

**Result (exploratory, 7 development families).** At 21 labeled training families on the physical composite, M1 − M0 gives ΔS = +0.002 [−0.002, +0.007] (2,000 family resamples). The upper bound is below the registered +0.030, so a useful gain is excluded. M1 also lowered weak-peak recall: Δ = −0.014 [−0.024, −0.006], a flagged harm. Precision rose by +0.004 [+0.002, +0.007], and the supporting IR-AP reached its target at +0.012 [+0.002, +0.025]. None of the three ingredients moved S by a practical amount:

- patch projection (M1 − M2): +0.001 [−0.002, +0.005]
- Gram anchoring (M1 − M3): +0.0002 [+0.00004, +0.0005]
- physical views versus Poisson copies (M1 − M4): +0.0001 [−0.001, +0.001]

With seven labeled families, M1 − M0 is −0.002 [−0.004, −0.000]. The extra labels matter far more than the SSL: M1 at 7 families versus M0 at 21 gives −0.035 [−0.050, −0.023]. In Q1, M1 matches M0. The 2+3+4 offset R² is 0.259 for both (Δ −0.001 [−0.007, +0.007]), and the offset RMSE is 6.61 px for both. At 4 mrad, ΔS is −0.001 [−0.004, +0.001]. The report recommends stopping this SSL recipe for detection gains and keeping M0 plus the new head as the baseline. [Report](reports/v4/v4-r1/sealed/REPORT.md) · [Decision](reports/v4/v4-r1/sealed/decision.json) · [Independent check](reports/v4/v4-r1/sealed/independent_check/check.json)

| Field | Revision and scope | Outcome and evidence |
|---|---|---|
| Implementation | Base `4761a19` plus the V4 sources committed with these results on branch `v4-dinov3-bragg`: `src/dinoexplora_pilot/v4/` (15 modules, about 5,600 lines), `configs/pilot_v4.yaml`, `notebooks/v4/V4_results.ipynb`, `tests/test_v4_metrics.py`, `tests/test_v4_pipeline.py`, `verification/v4_check_decision.py`, `slurm/v4.sbatch`, `slurm/run_v4.sh`. No V1–V3 file was modified. The job ran this code from the uncommitted tree (`logs/git_63559826.txt`). | The full brief in one resumable workflow. It covers the population and archive reconciliation, the same-field field-0 challenge (GPU generation, cached) and the SSL arms M1–M4 × seeds 0/1 (trunk to update 700, then M1/M3 forks). It also covers the frozen M0, Q1 probes, the 9 encoders × 4 panels = 36 head fits, S scoring under 6 conditions, the decision with a 2,000-draw family bootstrap, `REPORT.md`, `decision.json`, tables and the executed notebook. A separate checker and a sealed evidence snapshot follow. |
| Static validation | Same working tree, 2026-12-20 | `ruff check` is clean on all V4 sources, tests and the checker. `bash -n` passes for both shell scripts. The read-only preflight reported 13/13 ok before submission. |
| Runtime testing | CPU and synthetic checks (see "Local tests"); PI-submitted A100 job `63559826` (nid002029, A100-SXM4-40GB) | The job completed in 1 h 36 min with exit code 0 in a single link; the continuation job `63559856` was cancelled as designed. In the job, 30/30 tests and the synthetic fixture passed on the GPU. The benchmark measured 0.22 s per SSL update and a peak of 8.6 GB. All 10 trajectories ran 1,000 updates (700 for the trunks) with 0 skipped updates. Fork digests matched the trunks, and the Gram anchors were unchanged at the end. The head overfit check dropped 0.77 against the required 0.50. [Logs](reports/v4/v4-r1/sealed/logs/) · [Benchmark](reports/v4/v4-r1/sealed/benchmark.json) |
| Scientific validation | Run `v4-r1`: 21 training and 7 development families (525 frames × 6 conditions), seeds 0/1, head seed 17 | All 216/216 matrix cells are present, with no invalid scores and no excluded frames. All 84 regenerated challenge stacks agree with the nominal potential to at most 5.3 × 10⁻⁹. Challenge labels: 525/525 identical to nominal for defocus ± and astigmatism; 525/525 a subset for alpha×1.05. Same-field identity passed for all 1,575 training groups. The independent recomputation (numpy and pandas only) reproduced the primary ΔS, its interval, the weak-recall guard and the verdict exactly: AGREES. The sealed folder verifies against its `SHA256SUMS`. Limits: seven development families only; one simulated domain; the absolute S is low (M0 0.083, M1 0.085), so the head and the S metric, not the encoder, set most of the error. |
| PI approval | Iman's 2026-12-20 implementation request and personal submission of job `63559826` | Iman asked for the results to be pushed for analysis by another agent. **Iman has not yet accepted or rejected the V4 verdict.** |

**Next authorized action.** Iman (with the other agent) reviews the sealed results in `reports/v4/v4-r1/sealed/` and decides whether to accept the verdict "useful gain excluded". No further run, training or access to sealed roles is authorized.

### What the job does (one command)

`run_v4.sh` has four modes:

- **default**: runs the read-only preflight and the S tests, then submits `slurm/v4.sbatch` as link 1. If the run is already queued or running, it submits nothing. If the run is sealed, it prints the report path.
- `--status`: shows the progress and the run's jobs.
- `--report`: regenerates the tables, report and notebook from saved evidence only. It never trains.
- `--check`: runs the tests and the synthetic run locally on the CPU.

Each batch link does the following:

1. Queues its continuation with `--dependency=afternotok`. A wall-time pause (exit 75), a time-limit kill or a node failure therefore resumes automatically, for up to 3 links of 6 h each. A finished run or a genuine failure cancels the continuation.
2. Link 1 only: runs the 30 CPU acceptance tests and the synthetic fixture on the GPU before any production work.
3. Runs `python -m dinoexplora_pilot.v4 run --run-id v4-r1`, in this order: population → challenge generation and labels → inputs → manifest → benchmark → SSL (checkpoints every 100 updates, with the student, EMA teacher, optimizer, schedules position, RNG, cursor, Gram anchor and update number) → evaluation of 9 encoders → decision → report → notebook.
4. Runs the independent checker (`python -I`, numpy and pandas only) on the saved per-frame scores. It must reproduce the primary ΔS, its interval, the weak-recall guard and the verdict.
5. Copies the evidence to `reports/v4/v4-r1/sealed/`, with `SHA256SUMS`, and makes it read-only.

Live progress is in `reports/v4/v4-r1/PROGRESS.md`. Bulky outputs (checkpoints, encoders, heads, per-frame scores) go to `outputs/runs/v4/v4-r1/`. Generated data (challenge stacks, alpha×1.05 labels) goes to `/pscratch/sd/i/iman/1_datasets/simulated_Bragg/dinov3_explora_physical_views_v4/`.

### Expected resources (estimates made before the run; observed: 1 h 36 min, 0.22 s per update, 8.6 GB peak)

- **Allocation:** one A100 40 GB, 32 CPUs, shared QOS, account `m5483_g`, 6 h links (up to 3).
- **Wall time:** about 3–5 h in total, likely within one link:
  - fixture: about 5 min
  - challenge generation: 84 stacks, about 10–20 min (117 s per stack on the CPU)
  - alpha×1.05 labels: a few minutes
  - SSL: 6,600 updates at about 0.4–0.6 s, so 45–70 min. V1 measured 0.32 s of compute per update at the same batch; V4 adds the masked iBOT pass and Gram.
  - evaluation: about 10–15 min per encoder × 9
  - report and notebook: about 5 min
- **Peak GPU memory:** about 8–12 GB (bf16, batch 32 × 4 views).
- **Disk:** about 12 GB of checkpoints, 1.3 GB of evaluation windows, about 1.7 GB of challenge stacks and under 1 GB of reports and tables.

### Decisions taken during implementation (autonomous, recorded for review)

1. **Challenge identity.** A regenerated field-0 stack has the same atomic field (`field_sha256`) and geometry as the nominal frame. Its recomputed potential agrees to 2.9 × 10⁻⁹ relative to max |V| (float32 rounding), but it is not bitwise equal, so `targets_sha256` differs. The challenge identity check therefore uses the field digest plus a numeric potential check, `potential_agreement`, with a tolerance of 10⁻⁶. The check fails closed above the tolerance and is written to `checks/challenge_potential_agreement.csv`. Without this change, the production run would have stopped at the challenge.
2. **Challenge references** come from the nominal frame's stored potential. Defocus and astigmatism keep the nominal A7 record, because A7 depends only on potential, depth, effective angle and energy. Alpha×1.05 is labelled at its own effective angle; the check confirmed that its centers are a subset of the nominal centers.
3. **References** keep the A7 height `z`, which is needed for the A7-height probe target. Only centers with finite, positive I_G are scored; any exclusions are listed in `tables/excluded_references.csv`.
4. **Small-batch head overfit** runs once on frozen M0 features and fails closed below a 50% loss drop. Four real frames over 150 updates on the CPU gave 0.74.
5. **UMAP** is omitted because it is not installed in the pinned environment; the brief allows this ("only if available").
6. **A code or configuration change after a partial run** makes completed units refuse to resume, so such a change needs a new run ID (e.g. `V4_RUN_ID=v4-r2`).

### Local tests (2026-12-20)

| Check | Result |
|---|---|
| `tests/test_v4_metrics.py` (20) | Passed. S = 1, 0, 0.5, 2/3 and 2/3 fixtures; permutations and ties; empty sets; greedy counterexample (0.5 vs greedy 0.275); 200 brute-force cases; cost identity; fail-closed strengths; strata; frame scoring; ranked AP; bootstrap; verdict rules; matrix coverage |
| `tests/test_v4_pipeline.py` (10) | Passed. Physical and Poisson batches share keys (identical slot-0 windows); mixed-field batches are refused; six-epoch balance; preprocessing parity with `views.preprocess`; ridge equals scikit-learn on standardized features; held-out penalty choice; head batches equal V3 `encoder_a.orders` (500 × 64); trainable groups and membership; Gram loss; block outputs equal `get_intermediate_layers`; an interrupted M2 trajectory resumes **bit-identically** (encoder and full state digests, loss history); sealed units are skipped; a changed configuration is refused |
| Synthetic end-to-end (`bash slurm/run_v4.sh --check`) | Passed on the final tree in 10.6 min on the login node (CPU): the 30 tests; then population → inputs → manifest → benchmark → SSL (trunk, M1, M3, M2, M4) → evaluation of 5 encoders (120/120 matrix cells) → decision → report → executed notebook; head overfit passed (drop 0.62); independent recomputation AGREES. [Report](reports/v4/_check-20261220T205130Z/REPORT.md) · [Independent check](reports/v4/_check-20261220T205130Z/independent_check/check.json) |
| Real data, CPU | 1,575 train and 525 dev frames; 7,875 SSL views; all four same-field training roles verified; 34 archive crystals reconciled to their registry roles (none ingested); panels match the frozen V3 protocol; keyed sampler balanced over 6 epochs; the 2-worker spawn loader is bit-identical to in-process loading; 4 frames give finite physics and probe rows |
| Challenge path, CPU | One field-0 stack regenerated (117 s); same field and geometry; potential agreement 2.9 × 10⁻⁹; defocus and astigmatism labels identical to nominal; alpha×1.05 labels a subset |
| Batch script | Control flow simulated with stub Slurm commands (nothing submitted). Link 1 ran the real 30 tests (30 passed) and the real synthetic fixture with its independent check (AGREES), queued the continuation and kept it on a stubbed wall-time pause. Later links: a failure cancels the continuation; success seals with verifiable `SHA256SUMS`. The launcher refuses to submit twice |
