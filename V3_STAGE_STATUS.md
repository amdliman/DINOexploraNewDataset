# V3 stage status

## V3.10 · Round A completed · 2026-12-19

**STOP after Round A.** With seven labeled training families, the upper 95% bound for physical SSL versus original DINO was +0.00062 IR-AP, below the registered +0.010 useful gain. Poisson-only SSL also fell below the target. The signed-shift test did not meet the criterion to open Round B. This conclusion applies to the tested encoders, H1 probe and seven open development families. Stage 5A remains paused with its local proposal preserved. The expanded training pool, retired V1 test and fresh validation/test families remain closed. [Registered decision rules](prompts/V3_10_DINO_Encoder_Decision.md) · [Sealed Round A report](reports/v3/encoder_a/job_63501564/REPORT.md)

[Implementation and cost](reports/v3/encoder_a/HANDOFF.md) · [Registered protocol](reports/v3/encoder_a/freeze_r1/protocol.json) · [Source identities](reports/v3/encoder_a/freeze_r1/implementation.json) · [Local verification](reports/v3/encoder_a/verification.json)

| Field | Revision and scope | Outcome and evidence |
|---|---|---|
| Implementation | `e61190d` + uncommitted V3.10-A-r1 sources pinned in the implementation manifest | Five encoders, 45 fresh H1 fits, 270 new condition scores, five archived full-label pairs, structural/acquisition/nuisance/spatial diagnostics, paired replay, notebook, separate checker and resumable launcher. |
| Static validation | V3.10-A-r1, local source and frozen metadata | See the local verification record for syntax, lint, CLI, notebook, source pins, original split and matrix identity checks. |
| Runtime testing | V3.10-A-r1, CPU fixtures and PI-submitted A100 job `63501564` | All 11 Round A fixtures and 22 prior regressions passed locally. The allocation repeated the 11 fixtures and completed in 32m 36s with exit code 0. Frozen feature identity, H1 parity across five encoders and six conditions, 300 score cells and the historical full-label decision all passed. [Run checks](reports/v3/encoder_a/job_63501564/checks.csv) · [Executed notebook](reports/v3/encoder_a/job_63501564/Round_A.executed.ipynb) |
| Scientific validation | V3.10-A-r1, three registered seven-family training panels, seven open development families | Physical minus original IR-AP was −0.00068 [−0.00228, +0.00062]. Poisson-only minus original was −0.00025 [−0.00202, +0.00116]. Both exclude +0.010. The spatial gap intervals crossed zero for original and physical SSL. The independent checker reproduced the STOP branch from 60 primary physical-condition cells across all 2,000 family draws. [Report](reports/v3/encoder_a/job_63501564/REPORT.md) · [Independent verification](reports/v3/encoder_a/job_63501564/independent_check/summary.json) |
| PI approval | Iman’s 2026-12-19 implementation approval and personal submission of job `63501564` | On 2026-12-19, Iman accepted the registered Round A **STOP** decision for this job. [V3.11 review](prompts/V3_11_Round_A_Review_and_Closeout.md) · [Run provenance](reports/v3/encoder_a/job_63501564/provenance.json) |

**Next authorized action** — None. Iman’s acceptance closes this encoder investigation after Round A. No further run is authorized. Stage 5A remains paused.

## Archived status and decisions through V3.9

The following record includes the preserved Stage 5A planning handoff. Its proposed next action is paused by V3.10.

**V3.9 · December 19, 2026 · [Current handoff](prompts/README.md)**

**Next authorized action** — Iman reviews [Stage 5A proposal r1](#stage-5a-proposal-r1-design-only-2026-12-19) and decides whether to approve the design and the proposed thresholds A8–A11 for implementation, or to defer and leave the 14 fresh-validation families unused. Stage 5A runtime and scientific validation are **unrun**. Nothing is authorized until Iman decides: no Stage 5A code, generation, reserved-data access, job, training or final test. The V3.9 decision (Iman, 2026-12-19) retains IMG and closes the tested DINO and probe-correlation investigations. The one-time `m5483` CPU exception is used up.

**Scientific decision.** The tested adapted DINO encoders gave no practically meaningful gain under the locked readouts on seven development families. The upper bound for the physical SSL effect with H1/e020 is +0.0043, below +0.010. The verified replay answers the direct question at practical false-positive rates: **NO**. Physical − original intensity-weighted recall at 25, 50 and 100 FP/frame is −0.002, with upper bounds ≤ +0.0003 against the +0.03 planning value, and Poisson-only SSL behaves the same. The original-DINO hybrid is a separate inconclusive result. At a common 650 FP/frame its weak-peak loss shrinks to −0.006 [−0.021, +0.014], and its strong-peak gain is matched by the wrong-frame control. Retain original DINO as the scientific reference and IMG as the working detector benchmark. The verified Stage 3D result does not change this. A probe-correlation third channel did not help IMG: IMG-Angle − IMG IR-AP was −0.018 [−0.048, +0.006], and weakest-quarter recall at 50 FP/frame fell from 0.043 to 0.031. IMG stays unchanged.

The [master prompt](prompts/DINOv3_ExPLoRA_V3_Intensity_Aware_Physics_Guided_Staged_Agent_Prompt_Rev2.md) retains its compatible filename. V3.8 governs the Stage 3D freeze and implementation. [V3.9](prompts/V3_9_Stage_5A_Readiness.md) governs the Stage 5A readiness proposal (design only). The V3.3–V3.7 documents, earlier results and sealed freezes keep their original scope.

### Verified history through job 63479229

Updated 2026-12-19: Stages 1A, 1B, 2A and 2B verified (jobs 63282574, 63290017, 63305208 and 63313377, the last
sealed by its resume 63316669). Stage 2B decision: PRIORITIZE_READOUT. Stage 2C done from saved evidence (no job):
freeze r1 (`reports/v3/stage_02c/freeze_r1/`) stays sealed as the historical record, and **freeze r2**
(`freeze_r2/`, the V3.3 revision) is sealed and authoritative. **Stage 3A verified** (job 63381268 →
`verified_job63381268/`): H\* = H1/e020, H_I = H2/e020 (PROVISIONAL), 4 mrad mechanism unresolved; IMG (encoder-free)
was the strongest Stage 3A benchmark. **Stage 3B verified** (V3.4 amendment; job 63389149 → `verified_job63389149/`): the five
Stage 1A encoders under the locked readouts give **NO_MEANINGFUL_GAIN** under H1/e020 (primary), H0/e020 and H0/e050;
the offset branch helps every encoder equally; IMG stays far ahead. **Stage 3C:** proposal r1
(`reports/v3/stage_03c/proposal_r1/`, unchanged) was decided by Iman in the V3.5 amendment; the approved design is
sealed as **freeze r2** (`reports/v3/stage_03c/freeze_r2/`). **Stage 3C-1 + 3C-M verified** (job 63426720 →
`reports/v3/stage_03c/verified_job63426720/`; the two earlier runs 63397116 and 63407028 failed and were repaired, see
the attempt log). Registered D reading: **INCONCLUSIVE at e050** (primary; HYB-orig − IMG composite IR-AP +0.0172
[−0.0050, +0.0447], both seeds > 0, 3/7 families. HYB-orig minus the wrong-frame control was −0.0016 [−0.0223,
+0.0175]; the weakest-quarter guard fails) and NO_MEANINGFUL_GAIN at e020 (diagnostic). 4 mrad recovery beyond IMG is
not supported. 3C-2 remains deferred. No new SSL or Stage 4–5 access. **Stage 3C replay r3 verified** (freeze r3;
job 63454506, sealed by resume 63459764 → `reports/v3/stage_03c_replay/verified_job63454506/`). This was a CPU
rescoring of saved predictions at common FP budgets. Panel A reads LOSS_BOUNDED_WITHIN_0.03, and Panel B answers
**NO** to physical SSL at 25–100 FP/frame. The predeclared next direction is the matched-probe input comparison.
V3.7 requested a proposal only (proposal r1). V3.8 (Iman, 2026-12-18) approved its amendments; **freeze r1** was
sealed and implemented. **Stage 3D verified** (job 63479229, sealed by resume 63488917 →
`reports/v3/stage_03d/verified_job63479229/`): the label-free audit selected branch B1, because the actual probe is
redundant with the effective-angle template. IMG-Angle − IMG gives NO_MEANINGFUL_GAIN, NO_PRACTICAL_GAIN and
NO_WEAK_RECOVERY_SHOWN, so the frozen rule retains IMG. The DINO investigation is closed for the tested protocols.

## State

| Stage | Engineering | Scientific decision | Notes |
|---|---|---|---|
| 1A | **PASS, verified** (job 63282574 → `verified_job63282574/`); earlier jobs 63277464 and 63278370 failed (two bugs, fixed) | **NO_MEANINGFUL_GAIN** (this protocol) | result below |
| 1B | **PASS, verified** (job 63290017 → `verified_job63290017/`) | **NO_MEANINGFUL_GAIN** (every bounded archived protocol below +0.010) | result below |
| 2A | **PASS, verified** (job 63305208 → `verified_job63305208/`) | **NO_REPAIR_NEEDED** (bottlenecks ranked: 4 mrad content, then low measured evidence) | result below |
| 2B | **PASS, verified** (job 63313377, sealed by resume 63316669 → `verified_job63313377/`) | **PRIORITIZE_READOUT** (4 mrad: tokens frame-specific, readout not; maxima tied to the token grid) | result below |
| 2C | **PASS** (design freeze from saved evidence, no allocation): r1 `freeze_r1/` sealed and kept; **r2** `freeze_r2/` sealed (V3.3) | design frozen (r2): H0 → H1 → H2 → H3c → H3/H3m, IMG control, H0-SA diagnostic; separate H* and H_I selections | r1 and r2 sections below |
| 3A | **PASS, verified** (job 63381268 → `verified_job63381268/`) | **HEAD_SELECTED**: H\* = H1/e020 (tie with H0 e050 on IR-AP; wins the rp25 tie-break); H_I = H2/e020 PROVISIONAL; 4 mrad mechanism UNRESOLVED | result below |
| 3B | **PASS, verified** (job 63389149 → `verified_job63389149/`) | **NO_MEANINGFUL_GAIN** under all three locked detectors (H1/e020 primary: physical − original +0.0021 [−0.0016, +0.0043]); adaptation and physics-specific value below the planning delta | result below |
| 3C-1 + 3C-M | **PASS, verified** (job 63426720 → `verified_job63426720/`); earlier jobs 63397116 (seed similarity: LoRA keys) and 63407028 (parity false negative) failed, both repaired | **INCONCLUSIVE** at e050 (primary): HYB-orig − IMG +0.0172 [−0.0050, +0.0447]; HYB-orig − HYB-wf −0.0016 [−0.0223, +0.0175]; weakest guard fails. e020 (diagnostic) NO_MEANINGFUL_GAIN. 4 mrad recovery not supported | result below |
| 3C replay · r3 | **PASS, verified** (job 63454506, sealed by resume 63459764 → `verified_job63454506/`); the first run failed in one checker audit only (checker bug, fixed). Freeze r3 (A1–A8, Iman 2026-12-18) sealed before any code or outcome | Panel A **LOSS_BOUNDED_WITHIN_0.03** (HYB-orig − IMG weak recall at B650 −0.0064 [−0.0208, +0.0137]); Panel B **NO_PRACTICAL_GAIN** at B25/B50/B100, so the answer is **NO**; recommendation step (a): matched-probe input comparison (see 3D). Registered 3B and 3C-1 unchanged | 44 partitions (24 A + 20 B); ≈0.022 CPU node-h on `m5483` shared (one-time exception, used) |
| 3D · proposal r1 | **Proposal written; decided by the V3.8 amendments** (`reports/v3/stage_03d/proposal_r1/`, unchanged; metadata inventory 28 PASS, 0 FAIL, 3 INFO; no arrays read) | Expected branch **B1** (actual probe redundant with the angle template): IMG vs IMG-Fixed vs IMG-Angle, primary IMG-Angle − IMG; 4 new fits, IMG h0/h1 reused after parity R1–R4 | 1.25–1.7 A100-h expected (B2 + IMG refit worst case 1.7–2.25); no freeze, code or job |
| 3D · freeze r1 + run | **PASS, verified** (job 63479229, sealed by resume 63488917 → `verified_job63479229/`); the first run failed in the independent checker only (two checker bugs, fixed). Freeze r1 (V3.8, Iman 2026-12-18) sealed before any code or outcome | Receipt **B1**. Primary IMG-Angle − IMG: **NO_MEANINGFUL_GAIN** (IR-AP −0.0184 [−0.0484, +0.0059]); **NO_PRACTICAL_GAIN** (B50 intensity-weighted recall −0.0101 [−0.0361, +0.0177]); **NO_WEAK_RECOVERY_SHOWN** (B50 weak recall −0.0112 [−0.0236, −0.0031]). Recommendation **RETAIN_IMG** | 38 partitions (4 new fits); ≈ 1.03 A100-h on `m5483_g` (1.35–1.8 estimated); section below |
| 3C-2 | Deferred. Requires a separate PI amendment. | No adapted hybrid result exists. | No automatic advance |
| 4 | skipped (V3.9, Iman 2026-12-19: no Stage 4 search) | — | |
| 5A · proposal r1 | **Proposal written** (design only; `reports/v3/stage_05a/proposal_r1/`; inventory 47 PASS, 0 FAIL, 4 INFO; no reserved data read, no job). Runtime and scientific validation **unrun** | Recommendation **PROCEED** with the design (defer is the alternative). Readiness: statistically feasible, 17/17 checkpoints byte-verified, **blocked for execution** pending approval, code, 5A-1 and 5A-2 | 2.1–3.4 A100-h estimated over three jobs, none launched; section below |
| 5 final test | not started; the 28 fresh-test families stay sealed | — | needs a separate lock and approval |

A proposal, an implemented stage and a verified scientific result are separate records.

## Identities

- **Stage 3D verified (2026-12-19).** Sealed job `reports/v3/stage_03d/job_63479229/` (728 files, unchanged).
  Verified copy `reports/v3/stage_03d/verified_job63479229/` (735 files). Its `SHA256SUMS` has sha256
  `f1bc0e38f8d2f05f8699db27bb99c0d50d9aa84c74dc57d5e5c6ed80929f643c`, and the job's seal is kept as `job_SHA256SUMS`.
  `agent_checks/` contains `agent_check_3d.py` (`0569be81…`), its log, `agent_checks.csv` (16/16),
  `agent_rebuilt.json`, `job_sha256_check.log` (728/728) and `decision.json` (`874e6952…`). Plan digest `9317ac49…`;
  configuration `2e7693cf…`; checker `0fa041aa…`; git `c936576`, nothing committed.
- **Stage 3D freeze r1 and implementation (V3.8, 2026-12-18; run as job 63479229 and verified).** git HEAD `c936576` (= origin/main after the
  fetch; fast-forward, local work preserved), nothing committed. Freeze r1 `SHA256SUMS` sha256
  `8b782d70d56f1255ea5c6c08e995455596086bec72e231fd72605d048a86fd2b` (protocol `3D-F1`, 6 files, read-only). V3.8
  prompt `972308298b2499a3bd85b8c79dbbe44dea330115b3c523d422f67fa47f49f95b`. Configuration `2e7693cf…` (was
  `92dbe815…`). File digests are in the Stage 3D section below; `.gitignore` keeps `SHA256SUMS` out of git, as for
  freezes r2 and r3.
- **Stage 3C replay r3 verified (2026-12-18).** Sealed job `reports/v3/stage_03c_replay/job_63454506/` (303 files,
  unchanged). Verified copy `reports/v3/stage_03c_replay/verified_job63454506/` (311 files). Its `SHA256SUMS` has
  sha256 `13e1e75ed8fa2322f5cc8f8d2a4754eb23e79a6126e3f33d8aa8ec2494527ff8`, and the job's seal is kept as
  `job_SHA256SUMS`. `agent_checks/` contains `agent_check_3cr.py`, its log, `agent_checks.csv` (20/20),
  `agent_rebuilt.json`, `examples.csv`, `job_sha256_check.log` (303/303) and `decision.json`. Plan digest
  `13eb8f12…`; configuration `92dbe815…`; checker `a8fe6d18…`.
- **Stage 3C replay r3 implementation (2026-12-18).** git HEAD `8579986`, nothing committed. **Freeze r3**
  `reports/v3/stage_03c/freeze_r3/SHA256SUMS` sha256
  `6d9713d3bf43812c444aa5f9e1ae1d40d94fa7d46207e93b490b630283a90863` (4 files, read-only: `DESIGN.md` `6ebb9907…`,
  `matrix.json` `d7b15997…`, `sources.json` `f4a56abd…`, `build_freeze_r3.py` `f571cf9c…`), pinned in
  `stage03c_replay.freeze`. New: `replay03c.py` `658e5fc7…`, `fixtures03c_replay.py` `503ba804…`, checker
  `v3_check_stage03c_replay.py` `a8fe6d18…` (job 63454506 ran `26d3650a…`; see the attempt log), test `test_v3_stage03c_replay.py` `5256d2cc…`, sbatch
  `v3_stage03c_replay.sbatch` `6b6d4464…`. Changed: `__main__.py` `2512672d…`, `report.py` `34f51281…`, config
  `92dbe815…`, notebook `e35ed885…`. Proposal r3 is unchanged and is superseded by freeze r3 as the controlling design.
- **Stage 3C replay proposal r3 (2026-12-18, design only).** Fast-forwarded `359a7d2` → `8579986` (origin/main; the
  working tree was clean, nothing local overwritten). New, uncommitted: `reports/v3/stage_03c/proposal_r3/` with
  `PROPOSAL.md` `14d19601…`, `DECISION.md` `169f7748…`, `matrix.json` `8b4a4ba6…`, `sources.json` `bc847f20…`,
  `inventory.json` `75c1c687…` and the two scripts `inventory_r3.py` `0e37fba2…` and `build_proposal_r3.py`
  `00c042ba…` (the `.py` files stay on Perlmutter per `.gitignore`). Full 3C snapshot manifest digest, recorded for
  the first time: `54f8595ae74b4be4edf4f3362ba4674e4bd81c82e12fa218852d4109b2d0757d`. `sacctmgr` shows a CPU
  association `m5483` (default account; `shared`, `debug`, `regular`, `interactive`, `holiday_cpu`), which answers the
  1B open question at the association level; the CPU-hour balance was not checked.
- **V3.6 prompt update (2026-12-18).** The reviewed GitHub baseline is [359a7d2](https://github.com/amdliman/DINOexploraNewDataset/commit/359a7d2c004b8b5e3424067dc9c5faad9458ef7d). It contains the Stage 3C implementation and verification summaries referred to as uncommitted in the historical session notes below. The new decision plan has SHA-256 `a43b8a9c2b8b0daa9d1c95c2b5bce00c444221c8cf6141a9e782243148451410`. No job artifacts, code or configuration changed in this documentation update.
- **Stage 3C-1 verification session (2026-12-18, historical).** git HEAD `aed7cd2`, nothing committed. The 3C working
  tree is now staged in the git index (not by the agent), still uncommitted. Job 63426720 ran exactly the files listed
  in the next bullets (its `plan.json` code digests equal the working tree: `stage03c.py` `27e3b690…`,
  `fixtures03c.py` `b48514a7…`, `hybrid.py` `acfb3206…`, `report.py` `111b7466…`). The verified snapshot is
  `reports/v3/stage_03c/verified_job63426720/`, with `SHA256SUMS` sha256 `54f8595ae74b4be4…` (2,289 files,
  read-only) and the job's own seal kept as `job_SHA256SUMS`.
- **Stage 3C-1 session.** git HEAD `aed7cd2` (= origin/main at the start; it commits the V3.5 amendment and
  everything of Stage 3B). Uncommitted (nothing committed in this session): the config's `stage03c` section, the
  V3.5 pointers in the master prompt, `__main__.py`, `report.py`, the notebook Section 6C and the new 3C files
  listed in the Stage 3C-1 section, freeze r2 and these status edits.
- V3.5 amendment sha256 `3765b70a531bc664b152cdda5e8e16550a20559de7f2aacad2ea5af0a3a1c2ac` (pinned in
  `stage03c.amendment`). **Freeze r2:** `reports/v3/stage_03c/freeze_r2/SHA256SUMS` sha256
  `1869d1b957fc9b5f90c4073672d6fb691f424cb3141a1a7f19bf90e7664a5fba` (4 files: `DESIGN.md` `edc6e7f6…`,
  `matrix.json` `0cd18779…`, `sources.json` `448c3fee…`, `build_freeze_r2.py` `126146e1…`; read-only), pinned in
  `stage03c.freeze`. Proposal r1 unchanged (`PROPOSAL.md` `1e63feb5…`, `matrix.json` `c786340b…`, both pinned).
- `configs/pilot_v3.yaml` sha256 `c630ea63…` (with the `stage03c` section); master prompt with the V3.5 pointers
  `ddb094e1…` (`sources.json` in freeze r2 records `7d1972d0…`, the V3.4 version read before the pointer edit).
  Code after the 63407028 repair: `stage03c.py` `27e3b690…`, `fixtures03c.py` `b48514a7…`, `hybrid.py` `acfb3206…`
  (job 63407028 ran `02e72ded…`, `35c3b0fe…`, `acfb3206…`; job 63397116 ran `8285a7bb…`, `7646e677…`,
  `4323d60e…`); unchanged: checker `v3_check_stage03c.py` `eeec713f…`,
  sbatch `5796e70c…`, config `c630ea63…`. The job's plan fingerprint depends on its run ID and is recorded in
  `job_<id>/plan.json`.
- Random patch embedding (HYB-rp, M-rp): `Conv2d(3, 384, 16, stride 16)` keyed seed 0, state sha256 `58fc983c…`
  (pinned; the job re-derives and checks it).

### Stage 3B session identities (historical)

- git HEAD `d45cf7a` (= origin/main): V3 Stages 1–3A, freeze r2, the 3A verification and the V3.4 amendment are
  committed. Uncommitted (the Stage 3B session; nothing committed): the config's `stage03b` section, the V3.4
  pointers in the master prompt, `stage03a.py` (`Job.model`), `__main__.py`, `report.py`, the notebook Section 6B and
  the new 3B files listed in the Stage 3B section. The 3B verification session added (also uncommitted) the
  verified snapshot, `reports/v3/stage_03c/proposal_r1/` and these status edits; it changed no code.
- Stage 3B verified snapshot: `reports/v3/stage_03b/verified_job63389149/SHA256SUMS` sha256 `a3d63baf…` (1,429
  files); the job's own seal kept as `job_SHA256SUMS` sha256 `a53ed708…` (1,422 files). Plan fingerprint
  `4f20d959…`. Stage 3C proposal r1: `PROPOSAL.md` sha256 `1e63feb5…`, `matrix.json` sha256 `c786340b…` (not sealed;
  a revision gets a new folder).
- V3.4 amendment sha256 `2f14c3ab…` (pinned in `stage03b.amendment`). Master prompt with the V3.4 pointers sha256
  `7d1972d0…` (header pointer, a 7.4 note and the new Section 11 only; the V3.3 text sealed in freeze r2 as
  `dbd50059…` is otherwise unchanged). `configs/pilot_v3.yaml` sha256 `091f154c…` (with the `stage03b` section).
- Master prompt V3.3 sha256 `dbd50059…`, equal to the digest sealed in `freeze_r2/sources.json`. Amendment sha256
  `ef502f27…`.
- `configs/pilot_v3.yaml` sha256 `21ca6f22…` (with the `stage03a` section; the 3A job records it). Earlier digests:
  `a94a6dc1…` with the `stage02b` section; `be4d068f…` for the 2A job,
  `811974b5…` for the 1B job, `b9a71342…` for the 1A job); pinned V2 config `configs/pilot_v2.yaml` sha256 `3c6ba1b6…` (checked on load).
- Source: `reports/v2/physical_transfer/job_62941819`: plan fingerprint `35c51018…`, readout protocol `a323ba71…`,
  trajectory inventory `4caa9b38…`, `family_weights.npz` sha256 `9d742967…` (2001 × 7, row 0 all ones).
- Metric version `v3-metrics-1`; `metric_spec` fingerprint `4b2ac82c…`; primary estimand `frame_balanced__linear`.
- Stage 2C freeze r1: `reports/v3/stage_02c/freeze_r1/SHA256SUMS` sha256 `d03991cd…`; `readout_proposal.json`
  sha256 `f1dee4d4…`. It is kept unchanged and is no longer the pin.
- Stage 2C freeze r2: `reports/v3/stage_02c/freeze_r2/SHA256SUMS` sha256 `8ac0dcb3…` (7 files);
  `readout_proposal.json` sha256 `00f588d6…` (`revision` "r2", `stage` "2C", with a `stage_3a` section). The
  config's `stage03a` section pins it. The job and the independent checker both re-verify it.

## Implemented in session 1 (files)

- `configs/pilot_v3.yaml`: V3 roots, read-only V1/V2 roots, Stage 1 matrix, locked metric settings, panels, budget.
- `src/dinoexplora_pilot/v3/`
  - `common.py`: config loader and `V3Roots.guard` (refuses V1/V2 roots, outside paths, symlink escape); atomic writes.
  - `metrics.py`: strength weights and estimands, IR-AP and ranked curves under family multiplicities, threshold
    curves, distance-ordered (paper-aligned) matcher, strata, localization, `A_int` (applicable only with a strength
    head), and `specification`.
  - `scoring.py`: per-frame V2 decode and matchers (2 px, calibrated 0.05 Å⁻¹, distance-ordered, sweep); per-partition
    metrics with draws.
  - `fixtures.py`: 95 hand-computed fixtures.
  - `stage01.py`: the Stage 1A action (identities, inventory, calibration, replay, parity, head-study cross-check,
    canonical Parquet evidence, summary, contrasts, report, resume receipts).
  - `report.py`: notebook loaders and figures.
  - `__main__.py`: `python -m dinoexplora_pilot.v3 {fixtures,reevaluate}`.
- `notebooks/v3/DINOv3_V3_Intensity_Aware_SSL_Assessment.ipynb`: master notebook with quick start, replay mode and
  Sections 1–4 from saved evidence (5–10 marked PENDING).
- `verification/v3_check_stage01.py`: independent checker (`python -I`, numpy/pandas/pyarrow/scipy only).
- `slurm/v3_stage01_reevaluate.sbatch`: scoring → notebook (replay) → checker → seal; failure propagates.
- `tests/test_v3_metrics.py`: fixtures, guards, contrasts, composite, conclusion changes, parity, checker independence.
- `prompts/v3_stage01_session_prompt.md`: handoff for the verification session.

## Agent checks run (login node, CPU only, `CUDA_VISIBLE_DEVICES=`)

- ruff clean on `src/dinoexplora_pilot/v3`, `verification/`, `tests/test_v3_metrics.py`. pytest `tests/test_v3_metrics.py`: 8 passed.
  Fixtures: 95/95 PASS.
- Offline dry run of one partition through the production scorer, from the head-study export (original encoder, clean,
  with coordinates; no DINO, no GPU; 60 s on 8 processes). Against archived job 62941819 original/clean: 992,241
  events with float32 scores bitwise equal, ranked flags, frame counts, AP 0.11347009793844617 and all 2,001 AP draws
  equal. Head-study cross-check PASS. Raw equal-weight IR-AP = AP and raw equal R_I = count recall exactly.
  - *Preview only (the job recomputes it):* original/clean has frame-balanced IR-AP 0.2212 and frame-balanced R_I@0.5
    0.5638, against count recall 0.4138. Precision@0.5 is 0.125 (1,395 FP/frame). Top-10 recall is 0.780 and
    weakest-quarter recall 0.319. AP at 0.05 Å⁻¹ (2.5 px) is 0.1826.
- Mock 30-partition job in scratch (copies of that partition). This exercised summary/REPORT, the notebook replay (no
  errors, 20 figures) and the checker. The checker passed original/clean with zero reconstruction difference and 5/5
  dense rematches, and correctly failed the 29 mismatched copies (141 s).
- Not run by the agent: GPU replay, DINO forward passes, physical-condition inputs, the 29 other partitions.

## Attempt log

- 2026-12-15, job 63277464 (nid001365): FAILED after 2 m 43 s, before any partition was scored. Fixtures 95/95 and inputs
  passed. `V3-01A-calibration` failed 0/18 because `calibration_audit` compared the manifest step with
  `.eq(0.02)`. The archive stores `q_step_inv_A = 0.019999999999999997` (a float mean of `np.diff(qx)`, 1 ulp low).
  The file axes passed 18/18. Fixed: `np.allclose(..., atol=1e-9)`, the same tolerance as the axis check.
  The fix changes the `v3/stage01.py` hash in the plan, so `job_63277464/` cannot be resumed. Leave it as the failure
  record and submit a fresh run (below).
- 2026-12-15, job 63278370 (nid002129): scoring PASSED. All 8 engineering checks passed, with parity on 78/78
  partitions (30 primary + 24 u250 + 24 archived; scoring 41.2 min, 30 s median per partition, evidence 1.34 GB, above
  the 0.6 GB estimate). The replay notebook then FAILED in the panel cell. `report.fig_panel` read `panel_heatmaps.npz`
  by frame ID with `/`, but `_save_partition` stores the keys with `|`. Fixed in `report.py`. Agent CPU check on a
  temporary copy (deleted afterwards): the notebook then ran clean (16 cells, 20 figures, 0 errors), and the
  independent checker passed every check in 156 s (780 file digests, 30/30 primary partitions, 3,808 contrast
  rows, max |diff| 0). `v3/report.py` is hashed into the plan, so this folder cannot be resumed either. Keep it as
  the record and submit a fresh run (expected ≈ 48 min: ≈ 2.5 min inputs, 41 min scoring, < 1 min notebook,
  ≈ 3 min checker).
- 2026-12-15, job 63282574 (nid001097): COMPLETED in 42 m 41 s. Exit 0, all 8 engineering checks PASS (78/78
  partitions in parity), independent checker PASS in 97 s, folder sealed (918 files).
- 2026-12-15, job 63290017 (Stage 1B): COMPLETED in 1 h 20 min; verified (section below).
- 2026-12-15, job 63313377 (Stage 2B, nid003365): FAILED after 25 min 45 s, in the independent checker only.
  - `represent` passed all 8 V3-2B checks in 19.8 min:
    - inputs ~2.5 min; encoder passes 87 s (original) and 57 s each;
    - layer heads ~20 s; scoring 117 tasks in 11.7 min;
    - peak GPU memory 6.4 GB, host 12.2 GB, evidence 0.84 GB.
  - The notebook ran with 0 errors and exported all 11 figures.
  - The checker passed 35/36 checks in 248 s. It failed `layer identities (production)`, which expected
    3·B + 1 + B = 17 rows; production correctly writes 3·B + 1 = 13 (B token, 1 export, B mean-map and B AP rows).
    All 13 rows pass, with token, mean-map and AP differences of exactly 0. The smoke run could not catch this
    because its identity table was a 2-row stand-in.
  - Fixed in `verification/v3_check_stage02b.py`: the checker now requires exactly that row set. The checker is not
    in the plan fingerprint, so the run resumes: every step is reused from its 9 receipts, then the summary,
    notebook and checker re-run. The first run's timings stay in `slurm_63313377.out`; `resources.json` is
    rewritten by the resume.
- 2026-12-15, job 63316669 (Stage 2B resume of 63313377, nid001056): COMPLETED in 6 min 31 s, exit 0. `represent`
  reused all 9 receipts (0.5 min). The notebook ran with 0 errors; the independent checker passed 36/36 in 240 s;
  folder sealed (286 files). Verified (section below).
- 2026-12-15, job 63305208 (Stage 2A, nid001169): COMPLETED in about 18 min. `diagnose` took 15.1 min, with replay
  49 s over 30 partitions. The notebook took under 1 min, the checker 137 s. Exit 0, all 10 engineering checks PASS,
  the independent checker 29/29, folder sealed (240 files). Verified (section below).
- 2026-12-17, job 63381268 (Stage 3A, nid003597): COMPLETED in 67 min wall (readout 64.3 min), exit 0, no resume,
  no HOLD. Production 11/11, independent checker 27/27, folder sealed (1,452 files). Verified (section below).
- 2026-12-17, job 63397116 (Stage 3C-1, nid003020): FAILED after 1 h 18 min (1.30 A100-h), exit 1, in the
  seed-similarity diagnostic. No partition was scored, so no score or reading exists.
  - **Passed.** Fixtures 194/194 and inputs 15/15 (3 min). All 13 fits finished in 69.2 min (8 × 513–517 s,
    5 probes × 9 s). The IMG_h0 and M-b2 hard stops did not fire: both reproduce Stage 3A bitwise (in-loop
    `require`; `parity.csv` is written only at the summary step). The 25-update replay was equal. Predictions,
    ablations, mean maps and shift maps took 5.7 min.
  - **Cause.** `hybrid.tensor_distances` raised "state keys differ". Each archived SSL encoder is an ExPLoRA
    student: its state has the original's 188 keys plus 44 LoRA factors (`lora_A_q`, `lora_B_q`, `lora_A_v`,
    `lora_B_v` on blocks 0–10). Its `qkv.weight` stays bit-equal to the pretrained one, so the Q/V adaptation exists
    only in those factors. The toy fixture used aligned plain states, so it could not catch this.
  - **Repair** (V3 code only). `hybrid.effective_state` compares each fused qkv weight, in float64, as the encoder
    computes with it: `W + (α/r)[B_q A_q; 0; B_v A_v]`, with `α/r` read from the loaded `LoRAQKV` modules (1/32), and
    drops the factors. `seed_similarity` applies it and records `effective_weights` and `lora_scaling` in
    `summary.json`. A new fixture builds a real `LoRAQKV`. Section 7.3 of freeze r2 does not say how the factors are
    handled; why this is a repair and not a design change is under "Job 63397116" in the Stage 3C-1 section.
  - **Resume refused.** `stage03c.py`, `hybrid.py` and `fixtures03c.py` are hashed into the plan, so
    `job_63397116/` cannot be resumed. It stays, writable and unsealed (2.0 GB), as the failure record. A fresh run is
    needed.
- 2026-12-18, job 63407028 (Stage 3C-1, nid001977; fresh run after the 63397116 repair): ran to the end in 133.5 min
  (2.23 A100-h), exit 1. Engineering **FAIL** on V3-03C-parity (21/27); the other 11 checks PASS. Because the status
  was nonzero, the sbatch skipped the notebook, the independent checker and the seal.
  - **Failed rows.** The 6 rows "M-b2 e050 candidates equal Stage 3A H0 (condition)". The 12 IMG_h0 candidate rows
    and the 9 fit-level rows passed, and so did the reuse rescoring (5/5).
  - **Cause: a false negative.** `s3a.same_decoded` compared all `DECODED_COLUMNS`, `strength` included.
    `np.array_equal` was called without `equal_nan`. H0 has no strength map, and `readout.decode` writes its strength
    as NaN. So an H0 table compared unequal to itself; the sealed 3A H0/e050/clean table (992,241 rows) does.
  - **Evidence that M-b2 = 3A H0.** For all 6 conditions, the centre-map sha256, the candidate count and the primary
    count in `prediction_audit.csv` equal Stage 3A's.
  - **Repair** in `stage03c.py`: details under "Job 63407028" in the Stage 3C-1 section.
  - **Resume refused.** `job_63407028/` cannot be resumed: `stage03c.py` and `fixtures03c.py` are in the plan
    fingerprint. It stays writable and unsealed (3.1 GB) as the record. The resume line the job printed does not
    apply. A fresh run is needed.
- 2026-12-18, job 63426720 (Stage 3C-1, nid001244; fresh run after the 63407028 repair): COMPLETED in 2:18:04
  (2.30 A100-h; the hybrid step took 134.3 min), exit 0, no resume. Production 12/12, the independent checker 32/32,
  the notebook replay without errors, folder sealed (2,281 files). It reproduces 63407028 bitwise; only wall-clock
  fields differ. Verified (section "Stage 3C-1 + 3C-M verified result"). Stage 3C-1 spend over the three runs:
  5.84 A100-h (1.30 + 2.24 + 2.30), against 2.4–3.0 for one run.
- 2026-12-18, job 63454506 (Stage 3C replay r3, nid004080, CPU `m5483` shared): FAILED after 5 min 53 s, exit 1, in
  the independent checker only.
  - **Ran and passed:**
    - replay in 2.6 min: fixtures 13/13, pins, 44/44 partitions with parity PASS, production checks 8/8;
    - the notebook (73 code cells, 0 errors);
    - 28 of 29 independent checks, including the dense reconstruction of every rule at all 2,008 rows (cap keys
      exact, metrics ≤ 1.8e-14) and decision parity 11/11.
  - **First causal issue: a checker bug, not a replay error.** The explicit-replication audit (A:IMG:h0 astig_D, B650,
    rows 0, 1 and 2001) compared its replicated cutoff with the saved `threshold` key, the internal level boundary.
    That key can sit on an absent family's score level. The frozen reported cutoff (freeze r3 Section 4.2) is the
    saved `cutoff` key.
    - At rows 1 and 2001, `cutoff` equals the explicit value exactly (0.5414734483 and 0.5891359448), and FP/frame
      and weak recall agree.
    - `threshold` ≤ `cutoff` in all 2,008 rows; they differ in 669 rows, all with an omitted family.
    - The retained set is the same, because the levels in between hold only absent-family events.
  - **Repair:** `verification/v3_check_stage03c_replay.py` (`26d3650a…` → `a8fe6d18…`) now compares the `cutoff` key.
    The corrected audit passes on this partition's real saved outputs (local spot check, 19 s, 32 MB). Ruff passes,
    and the 4 synthetic tests pass. The checker is not in the plan fingerprint, and the 43 production code files and
    the config (`92dbe815…`) are unchanged, so the run resumes.
  - **Failed evidence kept:** `job_63454506/independent_check_failed_63454506/`, `slurm_63454506.out` and
    `exit_status_63454506.txt`.
  - **Resources:** Slurm allocated and billed 34 CPUs (17 physical cores), not the 32 in the freeze estimate. The run
    cost ≈ 0.013 CPU node-h; replay step MaxRSS 21 GB.
  - The job's readings were not interpreted until the resume passed (next entry).
- 2026-12-18, job 63459764 (resume of 63454506, nid004097, CPU `m5483` shared; submitted by Iman as
  `sbatch slurm/v3_stage03c_replay.sbatch 63454506`): COMPLETED in 3 min 58 s, exit 0.
  - Reused all 44 receipts under the identical plan, code and configuration fingerprints, then re-ran the summary
    (0.7 min), the notebook (73 code cells, 0 errors) and the repaired checker (31/31 PASS in 82 s, including the
    explicit B650 audit at rows 0, 1 and 2001).
  - Sealed `job_63454506/` (303 files). `exit_status_63454506.txt` (1) and `exit_status_63459764.txt` (0) are both kept.
  - Resources: 34 CPUs billed, step MaxRSS 7.5 GB, ≈ 0.009 CPU node-h. Total for the replay ≈ 0.022 CPU node-h, against
    the 0.06–0.13 estimate. No GPU.
  - The batch log reports "8 CPUs" because `nproc` honours the exported `OMP_NUM_THREADS=8`. The 16 workers ran as
    planned.
  - Verified (section "Stage 3C replay r3 verified result").
- 2026-12-19, job 63479229 (Stage 3D, protocol 3D-F1, nid001873, A100-SXM4-40GB, `m5483_g` `gpu_shared`; submitted by
  Iman as `sbatch slurm/v3_stage03d_probe.sbatch`): FAILED after 58:51 (≈ 0.98 A100-h), exit 1, in the independent
  checker only.
  - **Ran and passed:** the stage in 56.5 min (pins, fixtures 135/135, label-free audit and sealed receipt **B1**,
    s = 3.40574e-05, a = 2.05476; parity P1/R1–R4 37/37, IMG h0/h1 reused; 4 fits of 504–506 s; fit check;
    predictions; 26 scoring partitions; operating analysis of 38 partitions; production checks 12/12); the notebook
    (80 code cells, 0 errors, 5 Section 6E figures); 14 of the 16 checks the checker reached before the crash.
  - **First causal issue: two checker bugs, not production errors.**
    - *A8 recomputation.* The checker cast every `z_*_finite` column with `astype(bool)`. After the parquet round
      trip a kernel that does not apply to a population (swap outside the A5 populations, nominal outside
      `alpha105_E`) is null, and `None` became `False`. So it rebuilt A8_finite = False and branch B0 against the
      receipt's B1. All 4,725 frames have every applicable flag True, and the nulls sit exactly at the
      non-applicable kernels.
    - *Pool pickling.* `_sibling()` loaded the replay checker by path without registering it in `sys.modules`, and
      `python -I` keeps the script folder off `sys.path`. So `pool.map(crp.dense_partition, …)` could not pickle its
      task function (V5). Reproduced with the job's checker; the repaired one pickles.
  - **Repair:** `verification/v3_check_stage03d.py` `5221cf5a…` → `0fa041aa…`. The sibling is registered by name. A8
    now requires a True flag for every applicable kernel and no flag for the others. An `--out` option was added for
    agent runs outside the job folder. New regression test (`tests/test_v3_stage03d.py` 12/12, `c57c9529…`). The
    checker is not in the plan fingerprint; the 45 production files and the config (`2e7693cf…`) equal the job's
    plan, so the run resumes.
  - **Local check of the repair:** the repaired checker on the saved evidence (`python -I`, CPU, 4 workers, 58 s,
    4.9 GB) passes **24/24**, including V5/V7 (3 partitions re-matched, caps exact, metrics ≤ 1.3e-14), V6, V8
    (3,168 arrays equal to replay r3) and V9. Output kept outside the job folder.
  - **Failed evidence kept:** `job_63479229/independent_check_failed_63479229/` (checker `5221cf5a…`, `log.txt`),
    `slurm_63479229.out` and `exit_status_63479229.txt`.
  - **Resources:** 0.98 A100-h against 1.35–1.8 estimated; 32 CPUs billed; host peak 15.9 GB, GPU 13.3 GB;
    evidence 1.46 GB.
  - The job's readings were not interpreted until the resume passed (next entry).
- 2026-12-19, job 63488917 (resume of 63479229, nid003732, A100-SXM4-40GB, `m5483_g` `gpu_shared`; submitted by Iman
  as `sbatch slurm/v3_stage03d_probe.sbatch 63479229`): COMPLETED in 3 min 10 s, exit 0.
  - Reused every step under the identical plan, code and configuration fingerprints (stage 0.9 min, host peak 1.9 GB,
    no GPU memory), then re-ran the notebook (80 code cells, 0 errors) and the repaired checker (24/24 PASS in 30 s).
  - Sealed `job_63479229/` (728 files). `exit_status_63479229.txt` (1) and `exit_status_63488917.txt` (0) are both kept.
  - Resources: 1 A100 and 32 CPUs billed for 3:10 (≈ 0.05 A100-h). Total for Stage 3D ≈ 1.03 A100-h, against the
    1.35–1.8 estimate.
  - Verified (section "Stage 3D verified result").

## Stage 1A verified result (job 63282574)

Verified by the agent on 2026-12-15 from the sealed folder only. Snapshot: `reports/v3/stage_01/verified_job63282574/`
(job files, `job_SHA256SUMS`, the job's `independent_check/`, and `agent_checks/`; 923 files, new `SHA256SUMS`,
read-only).

- Job checksums: 918/918 OK. The job's no-import checker passed every check: fixtures, digests, identities, 30/30
  partition reconstructions with dense rematches, composite, 3,808 contrast rows and the notebook.
- Agent recomputation (`agent_checks/agent_recompute_stage01.py`, numpy/pandas only, `python -I`): from the raw
  candidate/match/reference Parquet of all 30 primary partitions, AP and tp/fp/fn equal the V2 `result.json`
  (|dAP| ≤ 1e-9). IR-AP, R_I, precision, FP/frame and strong/weak/top-10 recall equal `scores.csv` (max |diff|
  3.5e-15). The physical composite and the three primary contrasts (3 metrics each) rebuilt from `draws.npz`
  equal `contrasts.csv` to 1e-9.

Physical-challenge composite at u500 (2 px; IR-AP and R_I are frame-balanced linear):

| Model | AP | IR-AP | R_I@0.5 | Precision@0.5 | FP/frame | Strongest-10% recall | Weakest-quarter recall |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original | 0.10653 | 0.21123 | 0.54988 | 0.12175 | 1383.6 | 0.6224 | 0.3048 |
| Physical s0 | 0.10743 | 0.21167 | 0.54648 | 0.12227 | 1363.2 | 0.6193 | 0.2980 |
| Physical s1 | 0.10722 | 0.21121 | 0.54640 | 0.12222 | 1364.0 | 0.6192 | 0.2982 |
| Poisson s0 | 0.10771 | 0.21194 | 0.54669 | 0.12232 | 1363.5 | 0.6195 | 0.2984 |
| Poisson s1 | 0.10737 | 0.21118 | 0.54652 | 0.12228 | 1363.9 | 0.6194 | 0.2986 |

Paired contrasts (seed mean, 95% whole-family interval over 2,000 draws, conditional on seeds 0 and 1):

| Contrast | IR-AP | AP | R_I@0.5 | Weakest-quarter recall | FP/frame |
|---|---|---|---|---|---|
| physical − original | +0.00021 [−0.00257, +0.00165] | +0.00080 [−0.00060, +0.00158] | −0.00344 [−0.00842, +0.00005] | −0.00668 [−0.01087, −0.00218] | −20.0 [−36.1, −2.2] |
| Poisson − original | +0.00033 [−0.00273, +0.00202] | +0.00101 [−0.00045, +0.00181] | −0.00328 [−0.00866, +0.00047] | — | −19.9 [−37.2, −1.1] |
| physical − Poisson | −0.00012 [−0.00060, +0.00028] | −0.00021 [−0.00035, −0.00006] | −0.00017 [−0.00054, +0.00031] | −0.00041 [−0.00093, +0.00042] | −0.1 [−1.4, +1.2] |

Decision under the locked hierarchy: **NO_MEANINGFUL_GAIN** for this protocol (H0 block-2 50-epoch heads, early
u500 encoders, 7 open development families, physical composite). The physical − original IR-AP interval lies
entirely below the +0.010 target, and the seed differences are not both positive. There is no intensity-recall gain
(planning +0.03). Guards hold: AP does not degrade, and weakest-quarter recall falls by 0.007, inside the −0.03
margin. Physical views add nothing over matched Poisson.

- Reading versus AP: the headline conclusion does not change. Both metrics show no meaningful gain. The new metrics add
  one pattern that AP hid: both adapted arms emit about 20 fewer false positives per frame (≈1.5%) and recover
  slightly fewer weak references (−0.007). Physical and Poisson show this equally, so it is an adaptation effect,
  not a physical-view effect. AP's small physical − Poisson deficit (−0.0002, interval below zero) does not hold
  under IR-AP (interval includes zero). 67 of 126 reading cells change in `conclusion_changes.csv`, all at effect
  sizes below 0.01.
- Intensity diagnostics: every model recovers strong peaks about twice as often as weak ones. Composite
  strongest-10% recall is ≈0.62 and weakest-quarter recall ≈0.30. R_I (0.55) is above count recall (0.40), and
  IR-AP (0.21) is about twice AP (0.11). The detector finds the strong peaks and misses mostly weak ones. Absolute
  performance is low under every encoder: precision 0.12 and ≈1,360–1,380 FP/frame at threshold 0.5.
- Caveats: exploratory retrospective metrics defined after the V2 result; I_ref is a potential-derived peak height,
  not calibrated intensity; intervals are conditional on 2 seeds and 7 families; H0 readout only.
- Evidence is 1.34 GB per job (estimate 0.6 GB); the three Stage 1A job folders together hold ≈2.7 GB plus the
  snapshot.

## Stage 1A launch command (done: job 63282574)

```
sbatch slurm/v3_stage01_reevaluate.sbatch
```

- Resources: account m5483_g, `gpu&hbm40g`, shared QOS, 1 A100 40 GB, 32 CPUs, 2 h limit.
- Estimate (V3 estimate, scaled from measured rates): about 10 min input loading and checks. Then about 1 min per
  partition: block-2 extraction, head, 16-process decode/matching (~12 s), metrics with 2,001 draws (~30 s, measured
  on CPU), parity and Parquet. That is about 30 min for the 30 primary partitions. The 4 u250 models (24 partitions)
  run only if measured time × 1.5 fits the 80-min scoring budget (likely). The 4 archived models are likely deferred
  to 1B. Then summary ~3 min, notebook ~2 min, checker ~3–5 min. Expected total 45–75 min, ≈0.75–1.25 A100-h.
  Evidence about 0.5–0.9 GB (~15 MB of Parquet per partition).
- Output: `reports/v3/stage_01/job_<id>/`, with `REPORT.md`, `stage.json`, `checks.csv` and
  `DINOv3_V3_Intensity_Aware_SSL_Assessment.executed.ipynb`. It also holds `figures/`, `independent_check/`
  (`checks.csv`, `partitions.csv`, `log.txt`), `slurm_<id>.out` and `SHA256SUMS` (sealed read-only on success).
  The Slurm log is at `reports/v3/stage_01/v3-stage01-reevaluate_<id>.out`.
- On failure the folder stays writable with a failure section in `REPORT.md`. Resume the identical registered run
  with `sbatch slurm/v3_stage01_reevaluate.sbatch <original_id>`; completed partitions are reused only under the
  same plan fingerprint.
- Iman returns: the job ID only. Submit with sbatch; do not re-run or save the executed notebook in VS Code.

## Stage 1A checks (done: all PASS in job 63282574)

`V3-01A-fixtures`, `-inputs` (identities, dose, labels, challenge manifest, family draws, 31,104,362 archived
candidates), `-calibration` (files + manifests), `-parity` (30/30 primary partitions: frame order/counts, float32
scores, ranked flags, AP and draws; preflight = original on all 6 conditions, stops on failure), `-crosscheck`
(original/clean vs head-study coordinates and ordinals), `-integrity`, `-consistency`, `-contrasts`; then the
independent checker (hand cases, digests, identities, 30 partition reconstructions with sampled draws, dense
rematch, composite, every contrast row, notebook).

## Stage 1A verification-session tasks (done)

Read `job_<id>/` (not live files). Confirm `exit_status`, the checker and the checks. Recompute a few summaries.
Report the five latest-model rows (AP, IR-AP, R_I, precision, FP/frame, strong/weak recall) with paired intervals,
and whether the reading changes from AP. Give a plain-language decision. Under the locked hierarchy, a +0.010 IR-AP
gain is needed to advance; an interval below it means NO_MEANINGFUL_GAIN for this protocol; spanning both means
INCONCLUSIVE. Snapshot to `verified_job<id>/` with the checker log. Then stop and wait for `continue`.

## Stage 1B verified result (job 63290017)

Verified by the agent on 2026-12-15 from the sealed folder only. Snapshot: `reports/v3/stage_01b/verified_job63290017/`
(job files, `job_SHA256SUMS`, the job's `independent_check/`, and `agent_checks/`; 1,644 files, new `SHA256SUMS`,
read-only).

- Run: COMPLETED, exit 0, 1 h 20 min (scoring 67 min at 27.5 s median per fit; checker 11 min); evidence 2.2 GB.
  Slurm MaxRSS of the scoring step was 7.2 GB; `resources.json` reports 2.07 GB because it measures the main process
  only (`RUSAGE_SELF`). The log banner's "8 CPUs" is `nproc` under `OMP_NUM_THREADS=8`; Slurm allocated 32.
- Job checksums: 1,638/1,638 OK. All 8 V3-01B checks PASS. The no-import checker passed 24/24:
  - 145/145 fit reconstructions with archive parity and rematches;
  - 255/255 contrasts (17,340 rows) rebuilt with diff 0, AP rows equal to the archive within 6.9e-18;
  - 5/5 identities, the derived tables, and the notebook (0 errors, all 9 figures).
- Agent spot checks (`agent_checks/agent_check_1b.py`, numpy/pandas only, `python -I`): 32/32 PASS.
  - Two fits were recomputed from the raw Parquet tables: `head_study/physical_s0/spatial_early/e050` and
    `stage_05/job_62884692/core-f63-p63-u2000-global-physical-s1/u002000`. For both, tp/fp/fn and AP equal the
    archived `result.json`, and frame-balanced IR-AP and R_I@0.5 equal `scores.csv` (|diff| ≤ 3e-16).
  - Four contrasts were rebuilt:
    - head study: SSL − original and physical − Poisson at spatial_early e50;
    - Stage 5 job_62884692 fixed_2000: physical global − Poisson global, and physical global − pretrained.
  - For each, the archive's own pairing reproduces the archived AP row. The same pairing applied to
    `partitions/*/draws.npz` equals `contrasts.csv` for AP, IR-AP and R_I@0.5 (to 1e-12).
- Coverage: 145/145 fits (head study 45, Stage 5 100) and 255/255 registered contrasts; no row skipped. These
  archives hold clean frames only.

**Decision: NO_MEANINGFUL_GAIN. The 1A conclusion stands.**

Conventions: 2 px; IR-AP and R_I@0.5 are frame-balanced linear; values are seed means with 95% whole-family
intervals, read against 0 and the +0.010 planning delta.

The head study uses development-selected encoders, so it is not independent evidence. SSL − original, IR-AP:

| Readout | Views | 5 epochs | 20 epochs | 50 epochs |
|---|---|---|---|---|
| linear_early (H0) | physical | +0.0039 [+0.0013, +0.0079] | +0.0025 [−0.0000, +0.0051] | +0.0047 [+0.0012, +0.0083] |
| linear_early (H0) | Poisson | +0.0026 [+0.0008, +0.0054] | +0.0009 [−0.0014, +0.0031] | +0.0029 [+0.0001, +0.0055] |
| spatial_early | physical | +0.0017 [−0.0026, +0.0102] | −0.0004 [−0.0079, +0.0072] | +0.0081 [−0.0009, +0.0184] |
| spatial_early | Poisson | +0.0047 [+0.0004, +0.0113] | +0.0039 [−0.0057, +0.0135] | −0.0032 [−0.0096, +0.0022] |
| spatial_early_late | physical | −0.0038 [−0.0106, +0.0235] | −0.0001 [−0.0123, +0.0232] | −0.0117 [−0.0373, +0.0028] |
| spatial_early_late | Poisson | −0.0042 [−0.0114, +0.0223] | +0.0087 [−0.0045, +0.0266] | −0.0007 [−0.0186, +0.0078] |

- **H0:** every interval lies entirely below +0.010, so the reading is NO_MEANINGFUL_GAIN at 5, 20 and 50 epochs.
  - AP changes by +0.0002 to +0.0015.
  - R_I@0.5 is slightly lower (−0.0011 to −0.0035); 5 of 6 intervals lie below zero.
- **Physical − Poisson under H0:** IR-AP +0.0013 [+0.0004, +0.0026], +0.0016 [+0.0007, +0.0024] and +0.0018
  [+0.0004, +0.0034], with both seeds positive. This is a small, consistent edge of about a sixth of the planning delta.
- **The archive's registered primary** (spatial_early_late, e50, physical):
  - AP −0.0097 [−0.0172, −0.0025];
  - IR-AP −0.0117 [−0.0373, +0.0028];
  - R_I@0.5 −0.0334 [−0.0561, −0.0093].
- **8 wide spatial-readout cells:** their intervals span +0.010, so each is individually inconclusive. None has an
  estimate ≥ +0.010 with an interval above zero.
  - These readouts reach only 0.086–0.177 IR-AP, against 0.221 for original H0 at 50 epochs. No follow-up is
    proposed; readout choice is Stage 3 work.
  - spatial_early e50 physical − Poisson is +0.0113 [+0.0011, +0.0212] with both seeds positive. Its physical −
    original step is not met, however (+0.0081 [−0.0009, +0.0184]).

Stage 5 fixed-update cells: 48 IR-AP cells, covering physical − pretrained and physical − Poisson × global and
global+patch × 21 and 63 families × 500- and 2000-update schedules, at every milestone.

- Every IR-AP upper bound is below +0.010, so every protocol reads NO_MEANINGFUL_GAIN. The largest upper bound is
  +0.0053 (21 families, 2000-update schedule, u2000, patch − pretrained).
- Versus pretrained:
  - physical global − pretrained is negative in all 12 cells, and 6 intervals lie below zero;
  - physical patch − pretrained ranges from −0.0002 to +0.0025, and no interval lies above zero.
- Physical − Poisson: 7 cells at 1000–2000 updates lie above zero (+0.0010 to +0.0019); 3 early cells lie below zero.
- R_I@0.5 versus pretrained is negative in all 24 cells, with 14 intervals below zero. It falls with longer training,
  reaching −0.0047 at u2000. This is at the historical fixed 0.5 score threshold, not at matched precision.
- The development-selected checkpoint and trajectory rows are kept separately in `contrasts.csv`; none changes this
  reading.

AP versus IR-AP:

- IR-AP never reverses the sign of an AP reading. 60 of 255 IR-AP readings differ from AP:
  - 55 move toward positive: 21 from "includes zero" to "above zero", and 34 from "below zero" to "includes zero";
  - 5 move the other way.
- Over the six tracked metrics, 782 of 1,530 readings differ. Most come from operating-point metrics: FP/frame 168,
  weakest-group recall 150, precision 149, R_I@0.5 137, top-10 recall 118.
- Rankings: AP and IR-AP pick the same top fit in 13 of 21 groups (median Kendall τ 0.89). At 1000 and 2000 updates of
  the 63-family 2000-update schedule, AP ranks the pretrained encoder first, while IR-AP ranks global+patch physical
  seed 1 first (0.2107 vs 0.2087).

Plain-language reading. Intensity weighting tilts the archived comparisons slightly toward the adapted encoders and
toward physical views, by about 0.001–0.005 IR-AP. That is far short of the +0.010 needed to advance. Every archived
protocol whose interval is narrow enough lies below the target; the remaining wide cells come from low-scoring spatial
readouts.

Caveats:
- retrospective and exploratory;
- clean development frames only, 7 families and 2 seeds;
- I_ref is a potential-derived peak height, not calibrated intensity.

## Stage 1B implementation (2026-12-15; run as job 63290017)

### Scope

The inventory is enumerated from the archive folders; nothing is selected by the new metrics.

- **Head study, job 62923659: 45 fits.** 5 encoders: original, plus physical s0/s1 and Poisson s0/s1, which are the
  development-selected checkpoints of Stage 5 job 62840463. Each has 3 readouts (`linear_early`, `spatial_early`,
  `spatial_early_late`) fitted for 5, 20 and 50 epochs. There are 75 registered contrasts: SSL − original,
  physical − Poisson, head − linear_early, head − spatial_early, longer − preceding fit, and change in SSL gain
  versus linear head.
- **Stage 5, jobs 62821461, 62840463, 62879096, 62884692: 100 fits.** Every saved milestone of every run (21/63
  families, 500/2,000-update schedules, global or global+patch, physical or Poisson, seeds 0 and 1), plus each job's
  own step-0 fit; all use the 500-update `linear_early` head. There are 180 registered contrasts: fixed update,
  development-selected checkpoints, trajectory, family count and schedule.
- **Clean development frames only** (525 frames, 253,815 references); these archives evaluated no physical-challenge
  conditions. No GPU is needed: every fit already holds its post-NMS candidates with coordinates.
- No rows were deferred from 1A: job 63282574 scored all 78 physical-transfer partitions.

### Method

- The base is the verified 1A snapshot, pinned by the digest of its `SHA256SUMS`. It supplies the frames,
  calibration, canonical clean references, I_G edges and the family draws of job 62941819. Every archive's frames and
  references must equal the base exactly.
- Each fit is rematched by the Stage 1A `scoring.match_frame` on its archived float64 scores. The rematch must
  reproduce the archive exactly: scores and coordinates, ranked flags, A7 ordinals and distances, operating matches,
  frame counts, totals, AP and all 2,001 AP draws (atol 1e-9). Pretrained rows run first; a parity failure there
  stops the job (the preflight).
- Every V3 metric is computed with whole-family draws. Each registered contrast is rebuilt for every metric from the
  archive's own seed pairing, and its AP row must equal the archived contrast table. Selection labels are kept:
  development-selected encoders (head study), and fixed update, development-selected checkpoints or trajectory
  (Stage 5).
- Identities: head-study pretrained `linear_early` e050 equals 1A original/clean, and head-study pretrained
  `linear_early` e020 equals each Stage 5 job's step-0 fit, on all point metrics.

### Files (new or changed for 1B)

- `src/dinoexplora_pilot/v3/stage01b.py` (new): the `rescore` action.
- `scoring.py`: `assemble(..., score_dtype)`. The float32 default is unchanged; these archives use float64.
- `stage01.py`: evidence keeps the archive's score precision.
- `report.py`: Stage 1B loader and figures; `save` never writes into a sealed job.
- `__main__.py`: the `rescore` action.
- `configs/pilot_v3.yaml`: the `stage01b` section (base snapshot and digest, archives, expected counts, identities,
  workers).
- Master notebook: quick start for 1B, `V3_REPORT_DIR_1B`, the verified 1A decision in Section 1, new Section 4B
  (checks, parity, identities, tradeoff, strong/weak recall, head study by epoch, head-study and Stage 5 forests,
  Stage 5 trajectories, conclusion changes, rankings).
- `verification/v3_check_stage01b.py` (new): `python -I`, no production imports. It loads `v3_check_stage01.py` by
  path, re-enumerates the archive, and derives the contrast pairing independently.
- `slurm/v3_stage01b_rescore.sbatch` (new): rescore → notebook replay (1A from the sealed `job_63282574`, 1B from this
  job) → checker → seal.
- `tests/test_v3_stage01b.py` (new, 8 tests); `prompts/v3_stage01b_session_prompt.md` (new).

### Agent checks (login node, CPU only, `CUDA_VISIBLE_DEVICES=`)

- ruff clean. pytest `tests/test_v3_metrics.py` and `tests/test_v3_stage01b.py`: 16 passed. Fixtures: 95/95.
- Archive audit:
  - Both archives' references are bitwise equal to the 1A clean references.
  - Every Stage 5 `family_weights.npz` equals job 62941819's.
  - The head-study pairing rule reproduces all 75 archived contrasts (max diff 6.9e-18).
  - The Stage 5 archived terms reproduce all 540 archived rows.
- Smoke run of the production path on 11 real fits: 6 head study, plus 5 Stage 5 fits from job 62821461. The scratch
  copy under `outputs/runs/v3/` was deleted afterwards.
  - All 8 V3-01B checks PASS: 11/11 parity; identities 2/2 equal over 88 metrics (diff 0); 7/7 rebuilt contrasts
    equal the archive (diff 0).
  - 7.2 min (33.6 s median per fit), 1.6 GB peak memory, 16 MB of evidence per fit.
  - Notebook replay: 26 s, 9 Stage 1B figures, no errors; the sealed 1A job was untouched.
  - Independent checker: PASS in 73 s, after one fix. A one-fit ranking group (it occurs only in the subset) has an
    undefined Kendall tau on both sides; NaN is now treated as equal to NaN.
- *Preview only (11 fits; the job recomputes everything):*
  - Head study, `linear_early` e050, SSL − original IR-AP: +0.0047 [+0.0012, +0.0083] physical and
    +0.0029 [+0.0001, +0.0055] Poisson.
  - Stage 5 job 62821461 u500, physical global − pretrained IR-AP: −0.0019 [−0.0035, −0.0002].

### Launch command (done: job 63290017)

```
sbatch slurm/v3_stage01b_rescore.sbatch
```

- Resources: account m5483_g, `gpu&hbm40g`, shared QOS, 32 CPUs, 3 h limit. The job holds one GPU but does not use
  it: the account is a GPU allocation and the shared QOS needs a GPU.
- Estimate, from the smoke measurements: inputs ~1 min; 145 fits × ~35 s ≈ 85 min; summary ~3 min; notebook ~1 min;
  checker ~15 min. Total ≈ 1.75 h. Evidence ≈ 2.3 GB.
- Output: `reports/v3/stage_01b/job_<id>/`. It holds `REPORT.md`, `stage.json`, `checks.csv`, `archive_inventory.csv`,
  `archive_parity.csv`, `identity_checks.csv`, `scores.csv`, `contrasts.csv`, `contrast_parity.csv`,
  `conclusion_changes.csv` and `rankings.csv`. It also holds `figures/`, `independent_check/`,
  `DINOv3_V3_Intensity_Aware_SSL_Assessment.executed.ipynb`, `slurm_<id>.out` and `SHA256SUMS` (sealed read-only on
  success). The Slurm log is at `reports/v3/stage_01b/v3-stage01b-rescore_<id>.out`.
- On failure the folder stays writable. Resume the identical registered run with
  `sbatch slurm/v3_stage01b_rescore.sbatch <original_id>`; completed fits are reused only under the same plan
  fingerprint.
- Iman returns: the job ID only. Submit with sbatch; do not re-run or save the executed notebook in VS Code.

### Job checks (done: all PASS in job 63290017)

- The eight engineering checks: `V3-01B-fixtures`, `-inputs`, `-references`, `-parity` (145/145), `-identity`,
  `-integrity`, `-consistency` and `-contrast-parity` (255/255).
- Then the independent checker:
  - hand cases, digests, the pinned snapshot and the inventory;
  - 145 fit reconstructions with archive AP and rematches;
  - every contrast row with its independent pairing;
  - identities, the derived tables, the notebook and the figures.

### Verification-session tasks (done)

Follow `prompts/v3_stage01b_session_prompt.md`.

- Read the sealed folder and spot-check one fit per archive and one contrast per archive.
- Report coverage. Report the head-study contrasts for each readout separately (development-selected encoders: not
  independent evidence). Report the Stage 5 fixed-update contrasts apart from the development-selected rows.
- Report whether AP and IR-AP rank the fits differently.
- Give a plain-language update of the retrospective conclusion.
- Snapshot to `verified_job<id>/`, update this file and stop.

### Open question for Iman (for later CPU-only jobs)

Stage 1B ran on the GPU account's shared slot with one GPU held idle (1 h 20 min). Is a CPU allocation available
(for example `m5483` on CPU nodes) for later CPU-only jobs?


## Stage 2A verified result (job 63305208)

Verified by the agent on 2026-12-15 from the sealed folder only. Snapshot: `reports/v3/stage_02/verified_job63305208/`
holds the job files, `job_SHA256SUMS`, the job's `independent_check/` and `agent_checks/`. It has 247 files, a new
`SHA256SUMS` (sha256 `deea0ca3…`) and is read-only.

- Run: COMPLETED, exit 0, ≈ 18 min on 1 A100 (peak GPU memory 1.27 GB, host 8.6 GB, evidence 0.33 GB). The banner's
  "8 CPUs" is `nproc` in the batch shell; the `srun` step had 32 CPUs and used 16 workers.
- Warnings in the log: only nbformat `MissingIDFieldWarning` and the kernel TCP notice.
- Job checksums: 240/240 OK. All 10 V3-02A/B checks PASS.
  - fixtures 113/113;
  - replay 30/30 partitions bitwise equal to the 1A candidates;
  - A7, inputs and targets 3150/3150;
  - alignment 90/90;
  - exact oracle AP = R = 1 in all 6 conditions;
  - 1,523,671 visibility rows;
  - controls equal the 1A draws, |diff| 0.
- Independent no-import checker: 29/29 PASS in 137 s.
  - 36 raw views rebuilt;
  - categories 30/30 own and 6/6 wrong-frame;
  - NMS sweep, mean maps and the raster oracle with 0 diffs;
  - control draws ≤ 3.3e-15;
  - `control_scores.csv`, `control_margins.csv` and `failure_summary.csv` rebuilt with 0 differing rows;
  - notebook: 0 errors, rendered from this job, 13/13 figures.
- Agent spot checks (`agent_checks/agent_check_2a.py`, `python -I`, CPU): 6/6 PASS.
  - Visibility by hand: three references per nominal angle on one clean frame, recomputed with pixel loops from
    `dataMeas`: aperture count and mean, annulus median, `snr_dose`. All equal `visibility.parquet`, worst relative
    difference 0.
  - The counted `snr_dose` equals the clean one on every row. The tag rule holds on all 1,523,671 rows.
  - One reference per error category (original head, clean) was traced through the 1A candidates, the replayed
    suppressed maxima and the 1A op matches, then re-categorized by hand: 8/8 agree.
  - The 4 mrad margin head − max(wrong frame, mean map) was rebuilt from `controls/*.npz`: 140 rows, |diff| 0.
  - The family resampling reproduces a saved `failure_summary.csv` interval exactly.
  - `agent_contrasts.csv` adds contrasts with 95% family intervals:
    - own minus wrong-frame shares;
    - recall by tag and by token boundary;
    - SSL − original;
    - tag shares;
    - strongest-group evidence by family;
    - token-boundary shares of TP and FP;
    - same-pixel coincidence with the mean map and the donor;
    - image FCN versus the head's chance controls.

**Decision: NO_REPAIR_NEEDED.** Alignment, matching, calibration and the oracle ceilings pass, so nothing must be
repaired before neural comparisons.

Bottlenecks ranked by measured evidence. Values are for the original head, clean frames and 2 px matching. Intervals
are 95% family intervals; k/7 counts single-family draws above zero.

| Rank | Bottleneck | Key evidence |
|---|---|---|
| 1 | no frame-specific content at 4 mrad, reduced at 2 mrad | IR-AP head − max(wrong frame, mean map): +0.345 [+0.251, +0.459] 7/7 (1 mrad); +0.131 [+0.076, +0.194] 7/7 (2 mrad); +0.001 [−0.025, +0.025] 3/7 (4 mrad) |
| 2 | low measured evidence for most references; strength inversion at 4 mrad | 69.4% [63.8, 72.6] low evidence; recall on them equals the donor frame's (+0.012 [−0.014, +0.034] 4/7) |
| 3 | permissive operating point: recall@0.5 is mostly chance coverage | 1,395 FP/frame, precision 0.125; the donor frame matches 32.5% of references (own 41.4%) |
| 4 | token-grid bias of the head's maxima (secondary) | 45% of FPs and 51% of TPs on token-boundary pixels vs 22% of eligible pixels |
| 5 | decoder, NMS, matching: not limiting | every oracle AP = R = 1; NMS 0 vs 3 px: IR-AP −0.003 |
| 6 | targets across optics, alignment: not limiting | 97% of references survive each view; misalignment detected 60/60 |

1. **Content at 4 mrad.** The head scores like a frame from another family.
   - Matched share, own − wrong-frame donor: +0.185 [+0.144, +0.249] (1 mrad), +0.073 [+0.048, +0.099] (2 mrad),
     +0.006 [−0.035, +0.050] 3/7 (4 mrad; 84,433 references).
   - Physical mean at 4 mrad: IR-AP margin −0.002 [−0.017, +0.014] 2/7.
   - The 4 mrad candidates still depend on the input: median 26% of primary candidates share a pixel with the mean
     map and 13% with the donor's candidates. They vary with the input but carry no reference-specific signal.
   - The clean-only image FCN beats its own wrong frame at 4 mrad by +0.087 [+0.040, +0.146] 7/7. Against the head's
     controls it is +0.041 [−0.028, +0.114] 4/7, which is unresolved.
   - Why 4 mrad recall is lower:
     - Overlap: the median spacing is 8.33 px at every angle, while the disk diameter is 5.1, 10.2 and 20.3 px. The
       spacing is below the diameter for 82% of references at 2 mrad and 97% at 4 mrad, and below the radius for 82%
       at 4 mrad.
     - The evidence share collapses: 0.247 [0.205, 0.321] at 1 mrad, 0.024 [0.015, 0.039] at 4 mrad. Spearman of
       I_ref vs measured contrast is 0.40 at 1 mrad and 0.07 at 4 mrad.
     - The disk template falls below the mean map (IR-AP 0.048 vs 0.079).
     - The chance level rises: the mean map's operating weighted recall is 0.390 at 1 mrad and 0.470 at 4 mrad.
2. **Measured evidence** (253,815 references).
   - Tag shares: low evidence 0.694 (0.579, 0.742 and 0.762 at 1, 2 and 4 mrad); evidence 0.122 [0.099, 0.167];
     mixed 0.184.
   - Recall, own vs donor frame:
     - evidence 0.786 vs 0.339, +0.448 [+0.380, +0.495] 7/7;
     - mixed +0.138 [+0.112, +0.168] 7/7;
     - low evidence 0.330 vs 0.318, +0.012 [−0.014, +0.034] 4/7.
   - The head's frame-specific recall therefore comes from the 31% of references with some measured evidence.
   - Strength inversion in the strongest-I_ref group:
     - evidence share 0.735, 0.409 and 0.109 at 1, 2 and 4 mrad (4 mrad family median 0.134, range 0.059–0.320);
     - low-evidence share 0.094, 0.386 and 0.446;
     - top 10 per frame at 4 mrad: 20.5% evidence.
   - In the hand-checked frames, positions and I_ref are identical at 1, 2 and 4 mrad (potential-derived labels).
3. **Operating point.** At threshold 0.5:
   - FP/frame is 1,395 [1,321, 1,462] and precision 0.125 [0.097, 0.158].
   - The 2–3 px coordinate category holds 30.8% of references (28.1% of I_ref) and sits at or below chance: own −
     wrong is −0.025 [−0.042, −0.007]. It is not a near-miss localization signal.
   - Below threshold: 3.6%.
4. **Token grid.** Token-boundary pixels are those whose row or column lies within 0.5 px of a 16 px edge.
   - FP enrichment there is 2.0 at every angle.
   - Frame-specific recall (own − wrong) is +0.066 [+0.038, +0.115] within 1 px of a boundary and +0.098 [+0.068,
     +0.130] away from one.
   - FPs are not enriched near the beam (1.1) or edge (0.6), nor at template-evidence sites (0.8–1.1).
5. **Decoder.**
   - The exact, exact-rounded (at 1 px), raster (3 px NMS) and offset oracles all give AP = R = 1 at 2 px.
   - The raster ceiling at 4, 5 and 6 px NMS is 0.9999, 0.9993 and 0.9977. At 8 px it is 0.874: 0.42 for spacing
     below 6 px and 0.48 for 6–7 px.
   - Head IR-AP is 0.2183 at 0 and 2 px, 0.2212 at 3 px, 0.2159 at 4 px and 0.2061 at 5 px.
   - Shares of references: NMS-suppressed 0.76% [0.67, 0.84]; competed 0.01%.
6. **Targets.**
   - Median shift 0.018 px and Spearman of I 0.999 in every physical view.
   - A wrong-depth swap changes template AP by +0.0001, as expected because positions do not depend on depth.

SSL heads. Matched share, SSL − original:

- −0.003 [−0.006, −0.001] overall;
- −0.007 [−0.011, −0.003] at 2 mrad;
- +0.002 [−0.002, +0.006] at 4 mrad.

The SSL heads' IR-AP content margins (head − max(wrong frame, mean map)) are within 0.0075 of the original's in
every cell. At 4 mrad they are 0.001–0.008 lower, and over every margin comparison the bound is 0.0101. No SSL
head changes a bottleneck.

Proposal for Stage 2B (proposal only; Iman decides):

1. Readout layers 2/5/8/11 and the bounded input-representation inventory, scored at 2 and 4 mrad by the content
   margin and split by evidence tag. Pair this with two-view test (c), different structures at the same detector
   coordinates. Together they show whether any layer or transform carries the 4 mrad content that block 2 lacks.
2. Patch-grid audit with padded 1/5/8/16 px translations: do maxima follow the content or stay on token-boundary
   pixels?
3. Defer decoder and NMS changes.

For 2C: keep the all-eligible-reference results and add predeclared evidence-stratified results (master prompt 6.4).

Caveats:

- Retrospective diagnostics on the seven open development families, which also selected the encoders.
- One dose.
- Tags mean "low evidence under this diagnostic". Under disk overlap the annulus includes neighbouring disks, so the
  4 mrad low-evidence share is partly a property of the diagnostic. The FCN's 4 mrad margin shows the image holds
  information the template proxy misses.
- I_ref is a potential-derived peak height.
- recall@0.5 is at the historical threshold.
- Spacing and overlap bins dominated by one or two families have intervals that reflect family membership.

## Stage 2A implementation (2026-12-15; run as job 63305208)

### Scope

Stage 2A answers master prompt Sections 6.1, 6.2 (oracles and decoder sweep) and 6.3 (controls) on the verified
Stage 1A partitions: five primary heads (original, physical s0/s1, Poisson s0/s1; H0 block-2 linear/pixel-shuffle,
50 epochs) × six conditions (clean, nominal_counted, defocus_p_B, defocus_m_C, astig_D, alpha105_E), 525 open
development frames each (7 families). It trains nothing and makes no SSL claim; it ranks the bottlenecks by measured
evidence. One sbatch job runs everything.

Deferred to **Stage 2B** (not started): the patch-grid audit (16×16 offset bias, padded 1/5/8/16 px input
translations), readout-layer dependence (blocks 2/5/8/11), the input-representation inventory and the paired two-view
feature diagnostic. **2C** (freezing the Stage 3 design) follows 2B.

### Method (one allocation, four resumable passes, receipts bound to the plan fingerprint)

1. **Replay (A100, inference only).** Each head's heatmaps on every condition. Every pre-NMS maximum, suppressed at
   the historical 3 px, must reproduce the 1A candidates bitwise (`V3-02A-replay`). The removed maxima are kept with
   the rank of their suppressor. Each head's **mean training heatmap** per (nominal angle, depth) cell (21 training
   families) is decoded per effective geometry.
2. **Measurement (CPU, 16 workers, one task per stack file).**
   - A7 recomputed from `dataPots` against every label digest.
   - Every model input rebuilt (clean plane, or the keyed counted realization at dose 3.78e6, seed 20261209) against
     the replay's input digest. Bitwise match is recorded; a fallback compares the float64 sum and a fixed
     random-sign sum (tolerance 0.1, above any 1-ulp drift).
   - Per reference: aperture signal (1.5 px) above the eligible annulus median (r_d+1 … r_d+3 px), expected Poisson
     SNR at the dose (`snr_dose`), realized SNR on counted frames, template robust z, nearest significant template
     maximum (z ≥ 3), nearest-reference spacing and overlap ratio (spacing / disk diameter), beam/edge/token-boundary
     distances. Tag: evidence (SNR ≥ 5 and a significant template maximum within 2 px), mixed (one), low_evidence
     (neither), meaning "low evidence under this diagnostic".
   - Template misalignment tests (swap, row/col shifts 3/5/8/16 px, wrong depth, wrong family, nominal view).
   - Oracles: exact, rounded, rasterized Gaussian target through the real decoder at NMS 3/4/5/6/8 px, and perfect
     subpixel offsets; tolerances 0.5/1/2 px.
   - False-positive context of the original head against all eligible pixels, and target survival (clean references
     with a one-to-one partner within 1 px in each physical view).
3. **Controls (CPU).** Light key metrics with whole-family draws, all angles and each angle: heads; the wrong-frame
   donor (frozen V2 derangement: another family, same angle, depth and effective α); mean training map; V2
   vacuum-probe template (rebuilt; clean equals the V2 export); V2 image-only FCN (clean, archived export) and its
   wrong frame. NMS sweep 0/2/3/4/5 px on the original head's actual pre-NMS maxima. Error category and flags of
   every reference: every head with its own candidates, and the original head with its wrong-frame donor (chance
   level).
4. **Summary.** Margins (head − wrong frame, − mean map, − max of both, − template, − FCN), failure summary (share of
   references, of `I_ref` and of frame-balanced weight per category, with intervals), recall by factor (spacing,
   overlap, depth, template z, tag, rank bin, angle, family), strength versus visibility, FP context, survival and the
   bottleneck table. `decision.json` is REPAIR if alignment or oracle checks fail, else PENDING for the agent.

Categories, in order (first wins): matched → competed (a primary candidate within 2 px went to another reference) →
below_threshold → coordinate (2–3 px only) → nms_suppressed → no_max_low_evidence / no_max_mixed / no_max_visible.
Flags: competing reference ≤ 4 px, near beam < 2 px, near edge < 4 px, token boundary < 1 px.

### Files (new or changed for 2A)

- `src/dinoexplora_pilot/v3/stage02.py` (new): the `diagnose` action.
- `src/dinoexplora_pilot/v3/diagnostics.py` (new): decoder sites and NMS, raw stacks, visibility proxies, categories,
  FP classes, oracles, light metrics, survival.
- `src/dinoexplora_pilot/v3/fixtures02.py` (new): 18 hand-computed Stage 2A fixtures (with the 95 metric fixtures:
  113 run first in the job).
- `stage01.py`: `load_inputs(..., keep_train=False)`; `keep_train=True` keeps the 1,575 training inputs for the mean
  maps. The default (1A/1B behavior) is unchanged.
- `report.py`: the Stage 2A loader and figures (categories, margins, decoder/oracles, factors, FP context, tags,
  strength-versus-SNR hexbins, pre/post-NMS panels).
- `__main__.py`: the `diagnose` action.
- `configs/pilot_v3.yaml`: the `stage02` section (base snapshot and digest, V2 exports, models, conditions, decoder
  sweep, locked visibility and category settings, misalignment, factors, workers 16).
- Master notebook: quick start for 2A, `V3_REPORT_DIR_2A`, Section 5 (checks and alignment, strength versus
  evidence, categories, margins, decoder and oracles, factors, FP context, NMS panels, survival, bottlenecks).
- `verification/v3_check_stage02.py` (new): `python -I`, no production imports; loads `v3_check_stage01.py` by path.
- `slurm/v3_stage02_diagnose.sbatch` (new): diagnose → notebook replay (1A, 1B from their sealed jobs) → checker →
  seal.
- `tests/test_v3_stage02.py` (new, 8 tests); `prompts/v3_stage02_session_prompt.md` (new);
  `reports/v3/stage_02/` (empty folder for the Slurm log).

### Agent checks (login node, CPU only, `CUDA_VISIBLE_DEVICES=`)

- ruff clean (`src/dinoexplora_pilot/v3`, `verification/`, the new tests). pytest `tests/test_v3_metrics.py`,
  `tests/test_v3_stage01b.py`, `tests/test_v3_stage02.py`: 24 passed. Fixtures 113/113 PASS.
- CLI path without a GPU (throwaway run ID, deleted afterwards): fixtures pass, then the run stops at the GPU check
  with a readable failure report.
- The checker's own decoder equals production on all 90 real 1A panel heatmaps (pre-NMS maxima, and the 3 px decode
  equals the 1A candidates) and on 200 plateau-heavy synthetic fields.
- Full-size head path, original/clean: all 7 light metrics equal the 1A draws (max |diff| 0).
- CPU smoke of passes 2–4 on 3 families × clean/nominal_counted/astig_D (original head; stand-in replay: no suppressed
  maxima, mean maps from 1A panel heatmaps), 142 s on 8 workers:
  - every check passes except `V3-02B-controls`, which must fail on a subset (its draws cannot equal full 1A draws);
  - A7 675/675, inputs 675/675 bitwise, targets 675/675; alignment 45/45 (template candidates equal the V2 export,
    224,524 candidates, |diff| 0; FCN rematch equals its export); exact oracle AP = R = 1.
  - Notebook replay against it (1A, 1B sealed jobs untouched): 29 code cells, no errors.
  - Independent checker: 38 s. Everything passes except the five checks a subset must fail (job status, production
    checks, locked settings, head draws versus 1A, figures not exportable outside `reports/v3`). Three planted
    faults (one category, one margin, one visibility value) are all detected.
- One fix found by the tests: the fallback input-moment check used index weights, which a 1-px roll of a random
  field moves by only 0.06. It now uses fixed random signs.
- *Preview only (smoke, 3 of 7 families, original head; the job recomputes everything, and these are not evidence):*
  - clean, share of references: matched 0.44 (wrong-frame donor 0.37), coordinate 0.31 (0.33), no maximum with low
    evidence 0.16 (0.16), below threshold 0.04. The donor's high "matched" share reflects ~1,900 candidates per frame.
  - Content margin IR-AP, head − max(wrong frame, mean map): +0.16 all angles, +0.37 at 1 mrad, −0.001 at 4 mrad.
  - Low-evidence share of references 0.63 (0.75 at 4 mrad); 25% of each frame's 10 strongest references at 4 mrad
    are low evidence. Spearman(I_ref, snr_dose) 0.25 (0.10 at 4 mrad).
  - FPs within 1 px of a 16-px token boundary: 45% of FPs, enrichment 2.0 over eligible pixels.
  - Raster-oracle ceiling at NMS 3 px: recall 1.000 (0.997 at 5–8 px). Target survival astig_D vs clean: 0.97.
  - The smoke's NMS sweep below 3 px is not informative (stand-in replay has no suppressed maxima).

### Launch command (done: job 63305208)

```
cd /pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
sbatch slurm/v3_stage02_diagnose.sbatch
```

- Resources: account m5483_g, `gpu&hbm40g`, shared QOS, 1 A100 40 GB, 32 CPUs, 2 h limit.
- Estimate: inputs with training frames ~4 min; replay ~1–2 min per model (5); measurement ~2–4 min; controls ~3–8
  min; summary ~3 min; notebook ~3 min; checker ~5 min. Total ≈ 35–50 min, ≈ 0.6–0.85 A100-hours. Evidence ≈ 0.5 GB.
- Output `reports/v3/stage_02/job_<id>/`: `REPORT.md`, `stage.json`, `decision.json`, `checks.csv`, `fixtures.csv`,
  `plan.json`, `provenance.json`, `resources.json`, `inputs.parquet`, `replay_parity.csv`, `replay/<model>/`,
  `receipts/`, `alignment_checks.csv`, `misalignment.csv`, `visibility.parquet`, `measurement/`, `oracle_limits.csv`,
  `oracle_by_factor.csv`, `decoder_sweep.csv`, `decoder_sweep_frames.parquet`, `control_scores.csv`,
  `control_margins.csv`, `controls/`, `failure_categories.parquet`, `failure_distances.parquet`,
  `failure_summary.csv`, `recall_by_factor.csv`, `fp_context.csv`, `strength_visibility.csv`, `target_survival.csv`,
  `bottleneck_evidence.csv`, `figures/` (13 Stage 2A figures), `independent_check/`, the executed notebook,
  `slurm_<id>.out`, `exit_status_<id>.txt` and `SHA256SUMS` (sealed read-only on success). Slurm log:
  `reports/v3/stage_02/v3-stage02-diagnose_<id>.out`.
- On failure the folder stays writable. Resume the identical run with `sbatch slurm/v3_stage02_diagnose.sbatch
  <original_id>`; completed steps are reused only under the same plan fingerprint (any `v3/*.py` change needs a fresh
  run).
- Iman returns: the job ID only. Submit with sbatch; do not re-run or save the executed notebook in VS Code.

### Job checks (done: all PASS in job 63305208)

- Ten engineering checks: `V3-02A-fixtures`, `-inputs`, `-replay` (30/30 bitwise), `-labels`, `-alignment`,
  `-oracles`; `V3-02B-visibility`, `-controls` (head draws equal 1A), `-categories` (matched counts equal 1A
  `tp_op_px2`), `-integrity`.
- Independent checker: receipts and pins; replay suppression and panel pre-NMS maxima; 36 sampled views from the raw
  stacks (identities, own counting, template, every proxy and tag); every category and flag (30 own tables + 6
  wrong-frame tables); NMS sweep; mean maps; raster and exact oracles; clean control draws; misalignment; template
  parity; head draws versus 1A; `control_scores.csv`, `control_margins.csv` and `failure_summary.csv` rebuilt; the
  notebook and figures.

### Verification-session tasks (done)

Followed `prompts/v3_stage02_session_prompt.md`: verify the sealed folder, spot-check, rank the bottlenecks by
measured evidence with denominators and intervals, snapshot to `verified_job<id>/`, update this file and stop. Stage
2B starts only after Iman's `continue`.


## Stage 2B verified result (job 63313377)

Verified by the agent on 2026-12-16 from the sealed folder only. Snapshot: `reports/v3/stage_02b/verified_job63313377/`
holds the job files (with both Slurm logs and exit statuses), `job_SHA256SUMS`, the job's `independent_check/` and
`agent_checks/`. It has 292 files (815 MB), a new `SHA256SUMS` (sha256 `0d6ba4cb…`) and is read-only.

- Runs:
  - First run, job 63313377 on 1 A100: production 8/8 PASS in 19.8 min (peak GPU memory 6.4 GB, host 12.2 GB,
    evidence 0.84 GB). The checker failed 35/36 on its own row-count bug.
  - Resume, job 63316669: COMPLETED in 6 min 31 s, exit 0, all 9 receipts reused. `resources.json` holds the
    resume's numbers; the first run's timings are in `slurm_63313377.out`.
- Warnings in the logs: only nbformat `MissingIDFieldWarning` and the kernel TCP notice.
- Job checksums: 285/285 OK. All 8 V3-2B checks PASS: fixtures 145/145; replay parity 525/525 frames for each of
  the 5 encoders on clean and counted; tokens of blocks 2/5/8/11 bitwise equal the V2 cache; layer identities 13/13.
- Independent no-import checker: 36/36 PASS in 240 s. It rebuilt every summary table with 0 differing rows and
  recomputed the token panel in float64. Notebook: 53 cells, 0 errors, rendered from this job, 11/11 `2b_*` figures.
- Agent spot checks (`agent_checks/agent_check_2b.py`, `python -I`, numpy/pandas, CPU, 20 s): 11/11 PASS.
  - Panel tokens by hand with per-token loops from `panel_grids_b02.npz` (original, block 2), for poisson,
    optics_same_field and translate_row_16. The donor comes from V2's derangement table and validity from the beam
    cut. Over 1,785, 1,785 and 1,673 valid tokens, the worst |diff| is 3e-8, with 0 top-1/xfam flips. The panel
    means equal the per-frame aggregates (420 groups).
  - Translation tracing by brute force (first 100 base primary maxima, radius 1 px): row_8 and row_16 525/525
    frames equal `response.csv`.
  - Layers: head and wrong-frame clean AP equal V2's `control_metrics.csv` at blocks 2/5/8/11 (|diff| ≤ 1.4e-17).
    All 1,680 `layer_margins.csv` rows were rebuilt from `scoring/` (physical mean built per draw, plus the block-2
    contrasts) with |diff| 0 and the same families-positive counts.
  - Offsets: primary, TP and FP counts of the original head on clean frames, from the 1A candidate and op_px2 match
    tables, all and per angle: 12 vectors of 256, 0 difference (837,303 primary; 105,019 TP).

**Decision: PRIORITIZE_READOUT.** Master prompt 6.3 rule: the tokens differ by specimen and pass the position
controls, but no readout beats the wrong-frame and mean-map controls at 4 mrad. 2C should target the readout first,
then observability, not the SSL objective or the input transform. Nothing must be repaired.

Values are for the original encoder, clean frames and 2 px matching. Intervals are 95% family intervals; k/7 counts
single-family draws above zero. xfam is cross-family retrieval among the 7 frames of an (angle, depth) cell (chance
0.143).

| Rank | Bottleneck | Key evidence |
|---|---|---|
| 1 | sub-token readout of block-2 tokens at 4 mrad; maxima tied to the 16 px grid | head − max(wrong, mean) IR-AP at 4 mrad −0.011 [−0.042, +0.012] 1/7, while the same tokens give Poisson xfam 0.978 [0.970, 0.986]; 8 px shift at 4 mrad: 28% of maxima follow, 37% stay |
| 2 | deeper blocks with the archived affine readout: mean-map level | blocks 5/8/11 margin −0.009, −0.012, −0.017 (all angles; 1–2 of 7), yet their token content margins exceed block 2's |
| 3 | low measured evidence and overlap at 4 mrad (2A) | Spearman(I_ref, linear contrast) 0.07; 76% low evidence; frame-specific recall only on evidence and mixed references |
| 4 | input representation: not limiting | ceiling share 0; Spearman(window, linear contrast) 0.94–0.99 |
| 5 | SSL objective: not limiting at this readout | SSL − original on block-2 nuisance xfam ≤ 0.013; shift effects ≤ 0.0042 IR-AP |

1. **Readout at 4 mrad.** Content margin (IR-AP, head − max(wrong frame, mean map); 84,693, 84,689 and 84,433
   references at 1, 2 and 4 mrad):
   - block 2: +0.330 [+0.237, +0.447] 7/7, +0.122 [+0.055, +0.199] 7/7, −0.011 [−0.042, +0.012] 1/7. Counted
     frames give −0.010 at 4 mrad and the physical mean −0.006 [−0.027, +0.009] 2/7.
   - Recall, own − wrong, at 4 mrad:
     - evidence +0.127 [+0.086, +0.174] 7/7 (2,042 references);
     - mixed +0.063 [+0.020, +0.111] 6/7 (18,076);
     - low evidence −0.022 [−0.055, +0.015] 2/7 (64,315).
   - The same block-2 tokens are frame-specific at 4 mrad (xfam):
     - Poisson 0.978 [0.970, 0.986] 7/7 (evidence tokens 1.000, background 0.948 [0.915, 0.977]);
     - astigmatism 0.902; counting 0.869 [0.813, 0.918]; optics_same_field 0.812 [0.785, 0.847].

     Poisson content margin 0.043 [0.036, 0.050] 7/7 (evidence 0.106, background 0.022).
   - Grid tying of the head's maxima (first 100 primary per frame, 525 frames, 1/2/4 mrad):
     - 8 px rows: follow 0.52/0.35/0.28, stay 0.16/0.27/0.37;
     - 8 px columns: follow 0.50/0.28/0.23, stay 0.20/0.33/0.43;
     - 5 px: follow 0.53–0.68;
     - 16 px: follow 0.992–0.995.
   - Median map correlation, content-following vs position-locked: 1 px 0.81 vs 0.88–0.89; 8 px 0.43–0.45 vs
     0.30–0.40; 16 px 0.99 vs 0.32–0.36.
   - Token-boundary share: eligible pixels 0.224; references 0.309 [0.211, 0.454]; primary 0.459 [0.448, 0.468];
     first 100 0.639 [0.599, 0.677] (4 mrad 0.708); TP 0.508; FP 0.452. The 16 training-defined top offsets hold
     0.359 [0.320, 0.396] of primaries (uniform 0.0615). Wrong-frame recall is also highest on boundary pixels
     (0.482 vs own 0.529 within 0.5 px; at 4 mrad 0.513 vs 0.497).
   - Shift minus unshifted IR-AP at 4 mrad: row_5 −0.025 [−0.056, −0.006] 1/7, row_8 −0.017 [−0.039, −0.003],
     col_8 −0.015 [−0.036, −0.001]. Whole-token shifts change it by at most 0.0034. FP/frame rises by +8 to +39
     under every shift; the interval is above zero in 28 of 32 shift × angle cells.
   - Why: at 4 mrad a disk spans 1.27 tokens and the median spacing is 8.33 px (0.52 tokens), so one token holds
     several references. A per-token linear head must place them all from one 384-d vector. 2A's pixel-resolution
     image FCN beats its own wrong frame at 4 mrad (+0.087 [+0.040, +0.146] 7/7).
2. **Deeper blocks** (V2 affine heads, 20 epochs):
   - Content margin at all angles: block 5 −0.009 [−0.038, +0.006] 1/7; block 8 −0.012 [−0.050, +0.006] 2/7;
     block 11 −0.017 [−0.056, +0.005] 1/7. Minus block 2's at 1 mrad: −0.338, −0.330, −0.337 (all 0/7).
   - Clean AP: head 0.1093/0.0569/0.0565/0.0544 at blocks 2/5/8/11; per-cell mean map 0.0574/0.0568/0.0565/0.0557.
   - Evidence recall at 4 mrad, own − wrong: +0.029, +0.041, −0.021 (intervals include 0).
   - Their tokens carry more content: Poisson content margin at 4 mrad 0.064, 0.090, 0.099 (block 2: 0.043). This
     readout learns only the mean pattern from them.
3. **Observability** (from 2A, seen again in the measured pattern):
   - Spearman(I_ref, linear contrast) 0.40/0.13/0.07 at 1/2/4 mrad; against the window contrast 0.33/0.06/−0.004.
   - The median 4 mrad reference has window contrast −0.003.
4. **Input representation.**
   - The chain: log window, three identical channels (1.2e-7), native 256 × 256, 0.32 Å⁻¹ per token.
   - Ceiling share 0 everywhere. Floor share 0.4–0.5% clean; 23–24% counted (zero counts).
   - Median window value 0.017/0.059/0.149 at 1/2/4 mrad. No aperture clipping.
   - Spearman(window, linear contrast) 0.989/0.975/0.943 clean and 0.988/0.970/0.930 counted. The order loss is
     already in the linear pattern, so no transform comparison is proposed.
5. **SSL and position controls.**
   - Position-only controls pass. stay_row_16 top-1 0.020 [0.018, 0.022] at 4 mrad; translate_row_16 top-1 1.000.
   - The blank input's similarity is 0.654 [0.621, 0.693] (background 0.787, evidence 0.246).
   - shuffled_content top-1 0.194: a patch in a new context is rarely recognized.
   - SSL − original, block 2, over every nuisance pair and angle: xfam within 0.013, content margin within 0.015.
     Poisson xfam at 4 mrad +0.0053 [+0.0033, +0.0074] 7/7 for both arms; physical − Poisson-only −0.0000.
     optics_same_field xfam at 4 mrad: block 2 +0.003; blocks 5–11 −0.004 to −0.009.
   - The largest SSL changes:
     - block 11 counting content margin +0.053 [+0.045, +0.061] 7/7 (1 mrad, physical);
     - block-2 shuffled-content s_match −0.104 [−0.107, −0.101].
   - Token statistics (block 2): local variance 0.244 → 0.389–0.396; effective rank 53.8 → 48.8–50.0; Gram drift
     0.22–0.23 (block 11: 0.06–0.07).
   - Shift effects, arm − original: IR-AP within 0.0042, recall within 0.0073.

Proposal for Stage 2C (proposal only; Iman decides):

1. Freeze a small readout comparison on frozen encoders, with no new SSL:
   - the H0 linear head as baseline;
   - one sub-token readout that sees neighbouring tokens (a small convolutional upsampling decoder on block-2 tokens);
   - one that also takes blocks 5/8/11;
   - H0's 50 epochs each, on the original encoder and one SSL arm (both seeds);
   - 2A's pixel-resolution image FCN as the measurement-information control.
2. As a no-training check of grid tying, average H0 heatmaps over half-token (8 px) shifted inputs, undo each shift,
   and score with the same protocol.
3. Selection criterion: the 4 mrad IR-AP margin over max(wrong frame, mean map), with FP/frame. Report all-eligible
   and evidence/mixed/low-evidence results side by side (master prompt 6.4).
4. Keep the preprocessing, decoder, NMS and matcher unchanged; 2A found them not limiting.

Caveats:

- Retrospective diagnostics on the seven open development families, which also selected the encoders; one dose.
- V2's layer heads are 20-epoch affine heads, while H0 is the 50-epoch block-2 head. The deeper-block result holds
  for that readout only.
- Tags mean "low evidence under this diagnostic"; I_ref is a potential-derived peak height.
- A feature diagnostic does not replace the matched head endpoint. xfam measures frame specificity among same-cell
  frames, not sub-token disk localization. The panel tokens come from one depth (260 Å).
- The 1 px tracing cannot separate follow from stay (see Open issues); use the 1 px map correlations.
- Translation and boundary statistics use the historical decoder's integer-pixel candidates.


## Stage 2B implementation (2026-12-15; run as job 63313377, resumed as 63316669)

### Scope

Stage 2B answers the representation and readout parts of master prompt 6.2 and the paired two-view feature
diagnostic of 6.3:

- the patch-grid audit;
- readout-layer dependence;
- the input-representation inventory.

It runs on the verified Stage 1A partitions and the Stage 2A evidence tags: 525 open development frames (7 families),
six conditions. The models are:

- the five primary encoders (original, physical s0/s1, Poisson s0/s1), each with its 50-epoch block-2 H0 head;
- V2 Stage 2's archived affine heads on blocks 2/5/8/11 of the original encoder (20 epochs; V2 has no layer heads
  for the SSL encoders).

Inference only: no head is fitted, no encoder is trained, and there is no SSL claim. One sbatch job runs it all.
**2C** (the frozen Stage 3 design and `readout_proposal.json`) follows only after verification and Iman's `continue`.

Recorded choices:

- Translations are scored on clean frames.
- The SSL encoders' blocks 5/8/11 get feature statistics only, because no trained heads exist for them.
- Preprocessing is audited, not changed. A bounded transform comparison is proposed only if the audit shows severe
  loss; 2C decides.
- Teacher–student agreement (6.2) is not measured: 2B loads only the encoders Stage 1A scored.

### Method (one allocation, resumable passes, receipts bound to the plan fingerprint)

1. **Inputs and views (CPU).** The 1A clean and nominal-counted inputs, plus:
   - a second keyed count (`v3-stage02b-second-count`, same dose and seed);
   - the clean planes of the four physical views, checked for the same structure and depth, with defocus_p_B and
     m_C sharing their thermal field;
   - padded 1/5/8/16 px row and column shifts (fill = the model input of zero intensity, never wrapped);
   - V2's block shuffle (seed 0).

   Per-view moments are saved in `views.parquet`. The nominal views must equal the 2A input moments.
2. **Preprocessing audit (CPU).**
   - The exact chain: log window `clip(log1p(I/o)/log1p(L/o), 0, 1)` with o = 7.55e-5 and L = 2.02, three identical
     channels, ImageNet normalization, native 256 × 256, 16 px tokens = 0.32 Å⁻¹.
   - Floor and ceiling shares, window and linear quantiles, and histograms per condition and angle on eligible pixels.
   - Each reference's aperture contrast in the window domain (2A's aperture and annulus), with Spearman against
     `I_ref` and against 2A's linear contrast.
3. **Encoder passes (A100, one per primary encoder; tokens at blocks 2/5/8/11).**
   - *Replay*: H0 on clean and nominal-counted frames must decode to the 1A candidates bitwise.
   - *Training offsets*: H0's primary candidates on the 1,575 training frames define its top-16 sub-patch offsets.
   - *Translations*: each shifted heatmap is decoded on the shifted common support (eligible at p and at p + k e for
     every registered shift). The first 100 primary maxima are traced: *follow* means a maximum within 1 px of c + k e;
     otherwise *stay* means one within 1 px of c; else *neither*. Map correlations are recorded for follow and stay.
   - *Two-view features*: 20 pairs (`stage02b.pair_specs`):
     - identity;
     - optics on the same field (defocus_p_B vs m_C);
     - field plus optics, nominal vs each physical role;
     - Poisson (r1 vs r2) and counting (clean vs r1);
     - `stay_<shift>` (same detector token) for every shift, and `translate_{row,col}_16` (the token that holds the
       content);
     - shuffled content and shuffled position.

     Per valid token (float64 cosines):
     - `s_match`, compared with a donor frame (frozen V2 derangement: another family, same angle, depth and α);
     - `s_cellmax`, the best of the other 6 frames of the (angle, depth) cell, used for 7-way cross-family
       retrieval `xfam` (chance 1/7);
     - a keyed token derangement, and `s_blank` (the zero-intensity input: a position-only control);
     - `s_mean`, the cell's mean training input;
     - within-frame `top1` (chance 1/256), `margin_pos`, and `content_margin` = s_match − max(s_donor, s_mean).

     Strata: all, evidence-tagged reference tokens, reference tokens, background. There are also per-frame token
     statistics: effective rank, local variance, spatial-neighbour share, and Gram drift against the original.
     A 7-frame panel (4 mrad, 260 Å) saves every per-token value for 3 (encoder, block) pairs.
4. **Layer heads (A100, original encoder).** The V2 affine heads (block 2/5/8/11, e020), each with its mean training
   map per (angle, depth) cell decoded per effective geometry. Identities:
   - tokens equal the V2 feature cache (≤ 1e-4, plus a count of bitwise frames);
   - block 2 reproduces V2's exported candidates;
   - each mean map equals V2's (≤ 1e-5);
   - clean AP equals V2's `control_metrics.csv` (≤ 1e-6; verified on CPU for b02: 0.10931151035965064).
5. **Offsets (CPU).** 256-offset counts of references, eligible pixels and the 1A candidates (all, primary,
   first 100, TP and FP at the operating point). Shares on token-boundary offsets, on the training top-16 and on V2's
   published top-16, against the uniform share. Recall by distance to the nearest token boundary, from the 2A
   `matched` category, with TP distances.
6. **Scoring and summary (CPU, 16 workers).** Light key metrics with whole-family draws:
   - layer heads, wrong-frame donor and mean map; recall by evidence tag;
   - every translation on the common support, with the references moved with the content.

   The summary builds `layer_scores`, `layer_margins`, `layer_recall_by_tag`, the translation scores, contrasts and
   response, `patch_offsets`, `patch_offset_shares`, `boundary_recall`, `feature_diagnostics`, `feature_contrasts`
   (arm − original, physical − Poisson), `feature_stats` and `representation_evidence.csv` (Q1–Q4, Q6).
   `decision.json` stays PENDING for the agent.

Checks: `V3-2B-fixtures`, `-inputs`, `-preprocessing`, `-replay`, `-layers`, `-translation`, `-features`, `-integrity`.

### Files (new or changed for 2B)

- `src/dinoexplora_pilot/v3/stage02b.py` (new): the `represent` action.
- `src/dinoexplora_pilot/v3/representation.py` (new): shifts, supports, correspondences, strata, derangement, pair
  statistics, token statistics, offsets, displacement, map correlations, window inverse.
- `src/dinoexplora_pilot/v3/fixtures02b.py` (new): 32 hand-computed fixtures; the job runs 145 (with the 2A and
  metric fixtures).
- `__main__.py`: the `represent` action. `configs/pilot_v3.yaml`: the `stage02b` section (2A snapshot and digest,
  V2 layer heads with state digests, feature cache key, shifts, pairs, panel, patch, preprocessing, workers 16).
- `report.py`: the Stage 2B loader and 11 figures.
- Master notebook: quick start for 2B, `V3_REPORT_DIR_2B`, Section 5B (checks and identities, layers, patch grid,
  translations, input representation, features, evidence table). 2A is marked verified there.
- `verification/v3_check_stage02b.py` (new): `python -I`, no production imports; loads the 2A and 1A checkers by
  path.
- `slurm/v3_stage02b_represent.sbatch` (new): represent → notebook replay (1A, 1B, 2A from their sealed jobs) →
  checker → seal.
- `tests/test_v3_stage02b.py` (new, 14 tests); `prompts/v3_stage02b_session_prompt.md` (new);
  `reports/v3/stage_02b/` (empty folder for the Slurm log).

### Agent checks (login node, CPU only, `CUDA_VISIBLE_DEVICES=`)

- ruff clean (`src/dinoexplora_pilot/v3`, `verification/`, the V3 tests). pytest of the four V3 test files: 38 passed.
  Fixtures 145/145 PASS (32 Stage 2B).
- The tests check the checker's reimplementations against production on synthetic data, with exact or ≤ 1e-6
  agreement:
  - token validity, common supports, padded tokens, correspondences;
  - block permutation and token derangement;
  - model input, shifted and shuffled inputs, strata;
  - per-token pair statistics (three correspondence kinds) and token statistics;
  - translation tracing, the candidate-table round trip, TP distances.

  Two precision fixes came from these tests: similarities in float64, and `nn_spatial` in float64.
- Production views versus the checker on 3 frames from the raw stacks: all 15 views (r2 count, four clean physical
  views, 8 shifts, shuffle) agree to ≤ 7e-7 per pixel and ≤ 1e-3 in the moments (tolerance 0.1). Reference window
  contrast on the same frames, clean and counted: ≤ 5e-8 (tolerance 1e-5), clipped counts equal.
- CLI without a GPU (throwaway run ID, deleted afterwards): fixtures 145/145, then a readable failure at the GPU check.
- CPU smoke of the CPU passes (block 2; clean and nominal_counted; shifts 8/16 px; 4 workers; 428 s), using stand-in
  encoder outputs built from the 1A candidates:
  - offsets, scoring and summary ran;
  - translations PASS with 0 candidates outside the support;
  - a shifted copy of the candidates gives metric deltas of exactly 0;
  - the layer b02 clean AP equals the 1A original AP (0.11347009793844617);
  - integrity PASS.
  - The independent checker on it (153 s) passes every check the stand-ins allow: layer and translation draws
    (≤ 7.4e-15), tag recall, supports, TP counts, offsets from the 1A candidates, boundary recall, and all summary
    tables rebuilt with 0 differing rows. It correctly fails the stand-ins: receipts, H0-for-V2 layer identities,
    random view moments and training offsets, NaN window values, constant tracing rows, missing panel grids.
- Notebook replay against the smoke folder (1A, 1B, 2A from their sealed jobs, untouched; no figures saved): 0 errors.
  All 11 Stage 2B figures were rendered and inspected; three used synthetic inputs (histogram, window contrast,
  token panel). Fixes from that review: x limits, legends below the panels, panel titles.
- Not run by the agent: any DINO forward pass, the V2 layer heads, the real views, translations and features.

### Launch command (done: job 63313377, resumed as 63316669)

```
cd /pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
sbatch slurm/v3_stage02b_represent.sbatch 63313377
```

This is the resume of job 63313377 after the checker fix: same folder, all steps reused, about 10–15 min. The original
first submission was `sbatch slurm/v3_stage02b_represent.sbatch`.

- Resources: account m5483_g, `gpu&hbm40g`, shared QOS, 1 A100 40 GB, 32 CPUs, 2 h 30 min limit.
- Estimate ≈ 55–75 min (≈ 1.0–1.25 A100-hours):
  - inputs with training frames and views ~6 min; preprocessing ~2 min;
  - 5 encoder passes ~4–6 min each; layer heads ~5 min;
  - offsets ~1 min; scoring ~10–15 min; summary ~3 min;
  - notebook ~3 min; checker ~5–8 min.

  Evidence ≈ 1 GB.
- Output `reports/v3/stage_02b/job_<id>/`:
  - records and reports: `REPORT.md`, `stage.json`, `decision.json`, `checks.csv`, `fixtures.csv`, `plan.json`,
    `provenance.json`, `resources.json`, `receipts/`;
  - inputs and preprocessing: `views.parquet`, `preprocessing_audit.json`, `preprocessing_{stats,hist,contrast}.csv`,
    `reference_window.parquet`, `replay_parity.csv`;
  - per encoder, `encoders/<model>/`: `feature_frames.parquet`, `panel_tokens.parquet`, `panel_grids_bXX.npz`,
    `token_stats.parquet`, `train_offsets.csv`, `translation/`;
  - layer heads: `layers/`, `layer_identity.csv`, `layer_scores.csv`, `layer_margins.csv`,
    `layer_recall_by_tag.csv`;
  - scoring and translations: `scoring/`, `translation_{scores,contrasts,response}.csv`;
  - patch grid: `patch_offsets.csv`, `patch_offset_shares.csv`, `boundary_recall.csv`;
  - features: `feature_{diagnostics,contrasts,stats}.csv`, `representation_evidence.csv`;
  - `figures/` (11 Stage 2B figures), `independent_check/`;
  - job records: the executed notebook `DINOv3_V3_Intensity_Aware_SSL_Assessment.executed.ipynb`,
    `slurm_<id>.out`, `exit_status_<id>.txt`, `SHA256SUMS` (sealed read-only on success).

  The Slurm log is `reports/v3/stage_02b/v3-stage02b-represent_<id>.out`.
- On failure the folder stays writable. Resume the identical run with `sbatch slurm/v3_stage02b_represent.sbatch
  <original_id>`. Completed steps are reused only under the same plan fingerprint; any `v3/*.py` change needs a fresh
  run.
- Iman returns: the job ID only. Submit with sbatch; do not re-run or save the executed notebook in VS Code.

### Job checks (done: production 8/8 PASS; independent checker 36/36 after the resume)

- The eight V3-2B checks above. Replay parity must pass before any feature or translation is used.
- Independent checker:
  - receipts and pins (1A, 2A and V2 snapshots, V2 feature cache key);
  - nominal views against the 2A inputs;
  - sampled views from the raw stacks, plus window contrast;
  - layer identities, b02 export, AP versus V2, layer draws and tag recall;
  - translation supports, tracing, draws and TP counts;
  - the token panel recomputed in float64, feature aggregates and token statistics;
  - offsets, boundary recall and the preprocessing audit;
  - every summary table rebuilt, and the identity pair;
  - the notebook and the 11 figures.

### Verification-session tasks (done)

Followed `prompts/v3_stage02b_session_prompt.md`: verify the sealed folder, spot-check, rank the representation and
readout bottlenecks by measured evidence with denominators and intervals, snapshot to `verified_job<id>/`, update this
file and stop. Stage 2C starts only after Iman's `continue`.


## Stage 2C design freeze (r1, 2026-12-17; no job; revised by r2 below)

This is the historical record of r1. Freeze r2 (next section) supersedes it where the V3.3 amendment says so; Stage
3A implements r2.

Master prompt 6.4, V3-02C: freeze a small Stage 3 detector design, training budget, comparison set and selection
criteria from the evidence, without new SSL. Done entirely from the verified 1A/1B/2A/2B snapshots and the V2
head-study and Stage 2 design archives, so no allocation was needed.

Folder `reports/v3/stage_02c/freeze_r1/` (sealed read-only, `SHA256SUMS` sha256 `d03991cd…`):

- `readout_proposal.json`: the frozen design. It covers heads, targets, losses, training, decoding, evaluation,
  controls, the selection rule, the strength endpoint, fixtures, checks, outputs, the 3A estimate, the 3B plan,
  deferrals, changes from the 2B proposal and caveats. Every claim cites evidence IDs.
- `design_evidence.csv`: 180 cited quantities, each with source file and digest. `design_sources.json` holds the
  digests of the 14 files read and each snapshot's `SHA256SUMS`.
- `design_evidence.py` (`python -I`, numpy/pandas) builds the table. It checks every file against its seal, checks
  the unsealed V2 head-study AP against the 1B inventory, and fails if the proposal cites an unknown ID.
  `design_evidence.log`: 180 rows, every cited ID present.
- `REPORT.md`: readable summary.

Evidence that decided the design:

- **The readout is the 4 mrad bottleneck** (2A/2B). See the Stage 2B section.
- **Two earlier spatial readouts overfit under V1's protocol**, which Stage 3 keeps:
  - head-study `spatial_early`, 201k parameters: development loss 1.52 → 1.70 by e50; IR-AP 0.166 vs H0's 0.221;
  - V2 Stage 2 token decoders, 442k/656k parameters: 1.47/1.48 → 2.03/2.21 by e20; AP 0.024/0.032.
- **V2's 56k-parameter image-only FCN did not overfit and beat H0.** AP was 0.129 vs 0.109 overall and 0.118 vs
  0.094 at 2 mrad, with no grid tying (0.070 of primaries on V1's top-16 offsets; uniform 0.0625).

Frozen Stage 3A design (original encoder only; 1,575 clean training frames; V1 FreshFit unchanged; each head read
at 20 and 50 epochs; no tuning):

| Head | What changes | Parameters | Role |
|---|---|---:|---|
| H0 | historical block-2 affine head; must reproduce head-study e020/e050 digests and AP | 98,560 | baseline, candidate |
| H1 | + separate offset branch (≤ 3 px, dense within the 3 px target support); centre identical to H0 | 295,680 | candidate |
| H2 | + separate dense strength map (log1p(I/s_train), background term) | 394,240 | candidate |
| H3 | block-2 tokens → 4 × 1 × 1 (384 → 8) → fixed bilinear ×16 → V2 image-FCN body → 4 outputs | 77,188 | candidate |
| H3m | H3 on blocks 2/5/8/11 (identical start and size) | 77,188 | candidate |
| IMG | V2 image-FCN body on the model input, same outputs and losses | 56,516 | control |
| H0-SA | H0 e050 averaged over 0/8 px shifted inputs, clean, common support | 0 | diagnostic |

Selection rule: master prompt 7.3, frozen in full in the proposal. Among (H0, H1, H2, H3, H3m) × (e20, e50), keep
candidates that pass four gates:

1. validity;
2. clean content margin with its interval above 0 and ≥ 4/7 families positive;
3. composite AP lower bound above H0 e050 − 0.010;
4. median matched error ≤ H0's.

The highest composite IR-AP wins. Ties (paired interval includes 0) go to weighted recall at precision 0.25, then
lower complexity, then the shorter budget. If nothing passes, H0 e050 stays.

The strength endpoint is *established* only if it beats the constant s_train predictor and has positive Spearman,
with FP strength below TP strength; otherwise it is *limited*. Stage 3B refits H0 and H* on the five 1A encoders
under the Stage 1 locked hierarchy.

Choices Iman should confirm (each departs from the 2B proposal or the master prompt's examples):

1. **H3 trunk.** H3 is the image-FCN body on interpolated tokens, not the "small upsampling decoder" 2B proposed
   (that decoder overfit in V2).
2. **Selection endpoint.** Composite IR-AP is the selection endpoint; the 4 mrad margin and FP/frame are reported
   but do not select.
3. **Offsets.** Offsets are dense within 3 px of a reference, not only at the nearest-integer anchor (±0.5 px).
4. **Strength.** Strength is a dense map with a background term, not a conditional branch at positive anchors.
5. **Weights.** Loss weights are all 1, without a grid.

Estimate for the 3A job: ≈ 1.7–2.1 h on one A100 40 GB (3 h limit), ≈ 1.3–1.6 GB of evidence. The 3A code is not
written yet; the next session implements it after Iman's `continue`. Handoff: `prompts/v3_stage03a_session_prompt.md`.


## Stage 2C design freeze r2 (V3.3, 2026-12-17; no job)

Master prompt 7.0 had the freeze revised before 3A. `reports/v3/stage_02c/freeze_r2/` is sealed read-only
(`SHA256SUMS` sha256 `8ac0dcb3…`, 7 files). r1 and every snapshot are untouched. `REPORT.md` there has the full
change table.

- **What the builder checked.** `build_freeze_r2.py` runs under `python -I` on the CPU.
  - It checks r1's seal and each of the five snapshot seals, file by file.
  - It rebuilds r1's evidence table, byte for byte.
  - It re-derives the amendment's 10 anchors from sealed evidence (`anchor_check.csv`); all agree.
  - Every r1 JSON leaf that the amendment does not supersede carries over, and the builder checks this.
  - The 31 registered changes are in `change_log.json`.
- **Heads.** r2 adds **H3c**: H3's network trained on the centre loss only.
  - It has 77,188 parameters in total and 77,089 active; its 99 unused output rows stay at their start.
  - H3c, H3 and H3m start from bitwise-equal states.
  - The 12 selectable candidates are H0, H1, H2, H3c, H3 and H3m at e020 and e050. IMG and H0-SA are not selectable.
- **Contrasts.** The paired set of 7.1, including H3 − H3c in both integer-anchor and decoded modes. H3 − H2 compares
  complete designs; it does not isolate the trunk.
- **Targets and decoding.**
  - Offsets are bounded at ±3 px. Empty positive sets have defined handling. s_train is the median accepted training
    I_G. A collision audit is added.
  - There are two coordinate modes, anchor and decoded. There is no clamp, no second NMS and no deduplication;
    problems are audited instead.
- **Losses.** The weights are locked at 1.
  - A training-only gradient audit covers H3, H3m and IMG, with H3c as the centre-only reference. It runs at 0, 25,
    125, 500, 1,000 and 1,250 updates on two fixed 32-frame training batches.
  - A *high* flag is a ratio above 10. A *low* flag is a ratio below 0.1 with the task still near-inactive. Either
    one HOLDS the job after the fits, before any development quantity is computed.
- **Selection.**
  - Gates G1–G4 are r1's; G2 uses anchor mode.
  - The order of preference is: top composite IR-AP, then the paired tie set, then rp25 within 0.005, then lower
    complexity (H0 < H1 < H2 < H3c < H3 < H3m), then the shorter budget. If no candidate passes, H0 e050 stays.
  - A separate **H_I** record covers H2, H3 and H3m. It has its own strength gates S1–S3 and a status of PROVISIONAL,
    LIMITED or NOT_ESTABLISHED.
- **Cost.** 2.2–2.8 A100-h, with a 4 h request. r1's 1.7–2.1 A100-h is kept as history.

r1 listed five choices for Iman to confirm: the H3 trunk, IR-AP as the selection endpoint, dense offsets, dense
strength, and weights of 1. The V3.3 amendment keeps all five. It locks the weights and puts the gradient audit and
the hold gate behind them.


## Stage 3A verified result (job 63381268)

Verified by the agent on 2026-12-17 from the sealed folder only.

- **Snapshot:** `reports/v3/stage_03a/verified_job63381268/`.
  - It holds the job files, `job_SHA256SUMS`, the job's `independent_check/` and `agent_checks/`.
  - It has 1,458 files (1.7 GB) and a new `SHA256SUMS` (sha256 `ad3e837a…`), and is read-only.
  - The job folder `job_63381268/` is unchanged.
- **Run.** Job 63381268 on 1 A100 (nid003597) COMPLETED in 67 min wall, exit 0, with no resume and no HOLD.
  - `readout` took 64.3 min, about 1.1 A100-h, against the 2.2–2.8 estimate:
    - inputs about 12 min;
    - fits: H0/H1/H2 9–23 s; H3c/H3/H3m/IMG 8.5–8.8 min each;
    - development loss 1.5 min; predictions 2.5 min;
    - scoring 19.5 min for 72 partitions plus 78 light tasks.
  - Notebook and checker together took about 5 min.
  - Peak GPU memory 16.1 GB, host 11.5 GB; evidence 1.71 GB.
  - The only warning in the log is nbformat's `MissingIDFieldWarning`. It comes from 9 cells without ids that were
    already in the committed notebook; the 2B job logged it too.
- **Production checks.**
  - Job checksums 1,452/1,452 OK.
  - All 11 V3-03A checks PASS.
  - Fixtures 149/149, including the GPU audit side-effect fixture.
  - Training tokens of blocks 2/5/8/11 are bitwise equal to V2's cache (1,575/1,575 each); s_train is 27.6523.
  - H0 parity: 24/24.
  - Identities: 68/68.
  - S mismatch 0/0 px; decode audits 48/48.
  - Real-frame perfect offsets reach 2,012/2,012 references, with a maximum error of 1.9e-8 px.
  - Imbalance gate: PROCEED, with 0 of 22 flags raised.
- **Independent no-import checker:** 27/27 PASS. It rebuilt the following from saved evidence:
  - AP and IR-AP from the candidates (29 sources, ≤ 1e-9);
  - the strength endpoint from the matches;
  - every summary table;
  - both selections.

  Notebook: 44 code cells, 0 errors, rendered from this job; 7/7 `3a_*` figures (inspected).
- **Agent spot checks** (`agent_checks/agent_check_3a.py`; `python -I`, numpy/pandas/scipy/torch, CPU): 7/7 PASS.
  - **H0 parity.** The e050 tensors are bitwise equal to V1's archived `job_62941819/evaluation/original/head.pt`. The
    clean candidates equal Stage 1A's (992,241 rows). The clean AP is 0.11347009793844617.
  - **Branch identities from the saved states.**
    - H1/H2 centres equal H0's, and H2's offsets equal H1's, at e020 and e050.
    - H3c's 99 unused parameters are unchanged from e001 to e050.
  - **Gradient audit.** 396 ratios and 540 cosines were rebuilt from the norms and dot products (|diff| 0). The
    flag rules were re-applied by hand: no flags.
  - **Composite IR-AP.** H1/e020 0.219777 and H0/e050 0.211229. The paired contrast +0.008549
    [−0.000985, +0.020419] equals the job's exactly.
  - **G2 in anchor mode, rebuilt draw by draw:** H1/e020, H3c/e020 and H3/e050 equal `head_selection.json`.
  - **Strength (H2/e020, clean).**
    - Matched log-MAE 0.487033 and baseline 0.642586, both pooled; Spearman 0.7008. All equal the job's.
    - Median TP 22.2005 and FP 15.0289; 110,404 TP and 748,378 FP. All equal the job's.
  - **Collisions (H1/e020, clean).**
    - 858,782 primaries, 0 duplicates, 0 out of bounds.
    - 74,917 refined pairs closer than 3 px, while no anchor pair is that close (46,817 sit at exactly 3 px). So
      every flagged pair is new, as the job reports.

  Four first-pass failures of these checks were bugs in the checks themselves, not in the job, and were fixed before
  the snapshot:
  - `≤ 3` instead of `< 3` px;
  - the match `ref` is a global reference row, not the within-frame ordinal;
  - two pandas reading errors.

**Decision: HEAD_SELECTED — H\* = H1/e020; H_I = H2/e020 (PROVISIONAL); 4 mrad mechanism UNRESOLVED.** These are
supervised readouts on the frozen original encoder, not an SSL result.

Conventions:
- The composite is `physical_mean` (defocus_p_B 1/6, defocus_m_C 1/6, astig_D 1/3, alpha105_E 1/3).
- IR-AP is IR-AP@2px, frame-balanced, linear, decoded.
- Intervals are 95% whole-family intervals over 2,000 draws; k/7 counts single-family draws above zero.

| Candidate | IR-AP | rp25 | G2 margin [low] k/7 | G3 AP − H0 e050 [low] | G4 median px (H0 e050 1.23373) | Pass |
|---|---|---|---|---|---|---|
| H0/e020 | 0.2024 | 0.3155 | +0.131 [+0.088] 7/7 | −0.0004 [−0.0062] | 1.23399 | no (G4) |
| **H0/e050** | 0.2112 | 0.3113 | +0.149 [+0.108] 7/7 | 0 | 1.23373 | yes |
| **H1/e020** | 0.2198 | 0.3452 | +0.131 [+0.088] 7/7 | +0.0080 [+0.0032] | 1.22831 | **yes → H\*** |
| H1/e050 | 0.2267 | 0.3401 | +0.149 [+0.108] 7/7 | +0.0073 [+0.0023] | 1.23483 | no (G4) |
| **H2/e020** | = H1/e020 | | | | | yes → H_I |
| H2/e050 | = H1/e050 | | | | | no (G4) |
| H3c/e020, e050 | 0.009, 0.041 | — | −0.005 1/7; +0.020 [−0.002] 4/7 | −0.101, −0.082 | 1.35, 1.31 | no |
| H3/e020, e050 | 0.025, 0.048 | — | −0.007 1/7; +0.018 [+0.004] 5/7 | −0.095, −0.082 | 1.34, 1.36 | no |
| H3m/e020, e050 | 0.002, 0.016 | — | −0.008 1/7; −0.003 2/7 | −0.105, −0.093 | 1.39, 1.38 | no |
| IMG (not selectable) | 0.317, 0.334 | | | AP 0.160, 0.174 | | — |

- **H\* path.**
  - The top composite IR-AP among passing candidates is H1/e020, equal to H2/e020.
  - Tie set: H1/e020, H2/e020 and H0/e050.
  - The best rp25 is 0.3452. Within 0.005 of it are H1/e020 and H2/e020; the lower complexity picks H1.
- **H\* against H0 e050.**
  - IR-AP: +0.0085 [−0.0010, +0.0204] 6/7, a pragmatic tie rather than a demonstrated gain. Family values: +0.012,
    +0.022, +0.006, +0.032, −0.012, +0.007, +0.019.
  - AP: +0.0080 [+0.0032, +0.0150] 7/7.
  - Composite operating-point recall: 0.420 against 0.396. Median matched error: 1.228 against 1.234 px.
  - No candidate raises the lost-coverage flag.
- **Offset refinement at the same budget** (H1 − H0): +0.0174 [+0.0085, +0.0254] 7/7 at e020, and +0.0155
  [+0.0056, +0.0243] 6/7 at e050. H2 − H1 is exactly 0, as required.
- **Selection sensitivity.**
  - G4 compares point estimates, and it excluded H1/e050 by 0.0011 px.
  - Had H1/e050 passed, it would have been top. H1/e020 would still be in its tie set: +0.0069 [−0.0084, +0.0185].
  - The rp25 window would then still choose H1/e020, because H1/e050 sits 0.00504 below with a window of 0.005.
  - So the head (H1) is robust, while the budget rests on two near-ties. The registered result stands.
- **H_I = H2/e020** (PROVISIONAL).
  - S1: matched log-MAE (log1p(I/s_train) units) 0.496 against 0.642 for the constant predictor; improvement 0.1455
    [0.1218, 0.1798] 7/7.
  - S2: Spearman 0.601 [0.569, 0.620] (clean 0.701).
  - S3: median predicted strength 29.6 for TP and 22.5 for FP.
  - Absolute accuracy is weak: MAE 74.5 in I units (s_train 27.65); relative error 1.19; A_int (ordered, 0.05 Å⁻¹,
    pooled) 0.189, against IMG e050's 0.328.
  - There are 1,397 FP per frame.
- **4 mrad mechanism.**
  - H\*'s anchors are H0's, so its clean content margin is H0's: −0.0108 [−0.0418, +0.0116] 1/7.
  - Decoded IR-AP minus H0 e050 at 4 mrad: −0.0031 [−0.0085, +0.0049] 2/7 clean, +0.0029 [−0.0010, +0.0091] 4/7
    composite.
  - The gain lies at 2 mrad: +0.030 [+0.013, +0.055] 7/7 composite. At 1 mrad it is +0.017 [−0.002, +0.033] 6/7.
  - Recovery is not supported; the mechanism is unresolved.
- **Grid tying.**
  - Top-16 offset share of primaries (uniform 0.0625): H0 0.271/0.359; H1 refined 0.253/0.280; IMG 0.071/0.076.
  - Refinement reduces grid tying only modestly, and that is not content recovery.
  - H0-SA − H0 on the common support: +0.0885 [+0.0619, +0.1183] 7/7 at all angles; −0.0016 [−0.0373, +0.0288] 3/7 at
    4 mrad.
- **Collisions.** H1's refinement puts 14.1–16.5% of primaries into new pairs closer than 3 px, mostly FP (clean:
  16,481 TP and 125,621 FP). 0.07–0.11% of primaries land out of the mask. The frozen policy adds no second NMS.
- **Token FCNs fail and overfit** under the fixed recipe.
  - Paired composite IR-AP:
    - H3c − H0: −0.193 at e020 and −0.170 at e050 (0/7);
    - H3 − H3c: +0.016 [+0.002, +0.049] 7/7 at e020, +0.007 [−0.003, +0.016] at e050;
    - H3m − H3: −0.023 at e020, −0.032 at e050 (0/7);
    - H3 − IMG: −0.29.
  - Losses at e050:
    - training centre BCE 1.071/1.075/0.939, against H0's 1.225;
    - development centre BCE rises from 1.488–1.507 (epochs 5–10) to 1.649/1.634/2.063, against H0's 1.555.
  - Few centres reach 0.5: 108–460 FP per frame.
  - No gradient flag was raised. H3's strength/centre ratio is 11.5–12.6 at update 125 and 2.1–3.6 after.
- **IMG** (diagnostic, encoder-free, 56,516 parameters) is the strongest model of the study.
  - At 4 mrad (clean):
    - IR-AP over H0 e050: +0.204 [+0.106, +0.309] 7/7;
    - content margin: +0.238 [+0.144, +0.338] 7/7.
  - At 2 mrad: +0.164 [+0.058, +0.310] composite. At 1 mrad there is no gain.
  - The measurement holds 4 mrad content that a small image FCN recovers and that no frozen-token readout tested here
    recovers. This is not a parameter-matched test and not proof that the tokens lack the information.

Caveats:
- The same seven open development families informed diagnosis, design and selection, so winner scores may be
  optimistic.
- One dose.
- `I_ref` is a potential-derived A7 peak height.
- H3's 384 → 32 compression and bilinear ×16 may discard sub-token information.
- H_I is provisional.

**Stage 3B proposal** (needs Iman's `continue`; master prompt 7.4):
- **Encoders.** The five archived 1A encoders.
- **Heads on each encoder:**
  - H0 e050, reusing the verified 1A fits and partitions where they are identical;
  - the locked H\* = H1 e020;
  - the matched-budget H0 e020 diagnostic, since H\* is e020.
- **Contrasts.** Physical − original, Poisson − original, physical − Poisson, and the within-encoder H1 − H0. These
  run under the Stage 1 hierarchy, the +0.010 planning delta, and the AP and weakest-quarter guards.
- **H_I.** An H_I comparison needs a separate approval. It could reuse H2 fits, whose centre and offsets equal H1's
  bitwise, at negligible cost.
- **Cost.** Rough estimate: about 1 A100-h with a 2 h request.

**Point for Iman's 3C decision:** IMG beats every token readout by about 0.1 composite IR-AP and recovers 4 mrad
content. Master prompt 7.4 (V3-03C) asks to keep head improvement and representation improvement apart.

## Stage 3A implementation (r2, 2026-12-17; run as job 63381268)

### Scope

This is master prompt 7.1–7.4, V3-03A, exactly as frozen in r2.

- **Models.** Supervised readout heads on the frozen original DINOv3 ViT-S/16. There is no SSL and no gradient into
  the encoder.
- **Data.** 1,575 clean training frames, and 525 open development frames under each of the 6 conditions. No fresh
  validation or test frame is used.
- **Run.** A single sbatch job does everything. It ends with H* and H_I *proposed* in `head_selection.json`, while
  `decision.json` stays PENDING for the verification session.
- **Not started.** 3B, 3C and any SSL.

### Method (one allocation, registered resumable steps, receipts bound to the plan fingerprint)

1. **Fixtures.**
   - The 51 CPU fixtures cover heads, recipe, targets, losses, decoder, weighted Spearman, selection, and the audit's
     side effects on the CPU.
   - One more fixture runs on the A100: the gradient audit must leave the optimizer, gradients, RNG, batch order and
     states bitwise unchanged.
2. **Inputs.**
   - The freeze r2 seal and the proposal's identity.
   - The 2A and 2B snapshot pins.
   - V1's training frames and targets.
   - The dense targets: S must equal V1's positive set, with 0 px mismatch on training and on clean development.
     There is also a per-reference target audit.
   - Perfect offsets on 3 real training frames, the first frame of each angle. Each must reach every reference
     within 1e-6 px, with exact float32 storage.
   - Training tokens of blocks 2/5/8/11 must equal V2's feature cache (≤ 1e-4).
3. **Fits** (A100; one receipt per head).
   - Heads: H0, H1, H2, H3c, H3, H3m and IMG.
   - Recipe: V1 FreshFit (AdamW 1e-3, batch 64, 1,250 updates, probe seed 17, order seed 29). A state is saved at
     every epoch, and the heads are read at e020 and e050.
   - Identities:
     - H0 reproduces V1's e020/e050 state digests and batch order.
     - H1/H2 centres equal H0 bitwise.
     - H3c, H3 and H3m have bitwise-equal starts.
     - H3c's 99 unused rows are unchanged.
     - The encoder digests are unchanged.
4. **Gradient audit and imbalance gate**, as frozen. A HOLD gives exit 3 and a training-only report, with no seal.
5. **Development loss**, computed from the saved states. It is recorded only and never selects.
6. **Predictions.**
   - 7 heads × 2 budgets × 6 conditions. H0 must equal the 1A candidates bitwise.
   - Mean training maps for each (angle, depth) cell.
   - H0-SA: four padded shifts, scored on the common support.
7. **Scoring** (CPU, 16 single-threaded workers; `stage03a.worker_pool`).
   - 72 full partitions in decoded mode.
   - Light tasks: anchor mode, the content controls (refined controls included), H0-SA and the evidence tags.
   - All use the 2,001 whole-family draws.
8. **Summary.** The tables, both selections, `REPORT.md` and the figures. Then come the notebook replay, the
   independent checker and the seal.

Production checks (11): `V3-03A-fixtures`, `-inputs`, `-parity`, `-identity`, `-encoder`, `-fits`, `-integrity`,
`-consistency`, `-gradient`, `-audits` and `-selection`.

### Files (new or changed for 3A)

- **New code:**
  - `src/dinoexplora_pilot/v3/readout.py`: heads, keyed starts, dense targets, losses, decode, gradient audit;
  - `src/dinoexplora_pilot/v3/stage03a.py`: the `readout` action;
  - `src/dinoexplora_pilot/v3/fixtures03a.py`.
- **Changed code:**
  - `src/dinoexplora_pilot/v3/__main__.py`: the `readout` action and `--imbalance-approval`; exit 3 is the HOLD;
  - `report.py`: the 3A loader and 7 figures.
- **Config:** `configs/pilot_v3.yaml` gains a `stage03a` section. It pins freeze r2, the 2A/2B snapshots, H0 parity,
  the gradient audit, selection and strength, with 16 workers.
- **Notebook:** the 3A quick start, `V3_REPORT_DIR_3A`, and Section 6 (1 markdown and 8 code cells). 2B is marked verified and 2C r2 is
  listed. The notebook now has 61 cells.
- **Checker:** `verification/v3_check_stage03a.py` runs under `python -I` with no production imports. It loads the
  2A and 1A checkers by path.
- **Launcher:** `slurm/v3_stage03a_readout.sbatch`. It runs readout, then the notebook replay, then the checker, then
  the seal.
- **Tests and folders:**
  - `tests/test_v3_stage03a.py` (21 tests);
  - `reports/v3/stage_03a/`, empty, for the Slurm log.
- **Prompts:**
  - `prompts/v3_stage03a_session_prompt.md` now pins r2 and is marked done;
  - `prompts/v3_stage03a_verify_session_prompt.md` is new and serves the next session.

### Agent checks (login node, CPU only, `CUDA_VISIBLE_DEVICES=`)

- **Static checks.**
  - ruff is clean on `v3/`, the checker and the tests, with no line over 120.
  - pytest on the five V3 test files: 59 passed.
  - The 51 CPU fixtures: all PASS.
- **Dry run on the real config.** `verify_freeze` (r2), the pins (2A/2B, top-16 offsets) and `make_plan` (36 code
  files): OK.
- **Real-data CPU pieces.**
  - Perfect offsets on the real V1 training labels, read on the CPU through V2's loader in smoke mode.
    - The three frames the job uses (the first of 1/2/4 mrad) reach 672, 672 and 668 of 672, 672 and 668
      references. The maximum error is 1.9e-8 px and float32 storage is exact.
    - All 1,575 training frames: 0 fail the rule; the worst error is 2.1e-8 px.
    - Three clean development layouts: 650, 650 and 646 reached.

    The job repeats the three-frame check and records it.
  - One full partition (1A H0 clean candidates through the 3A worker) reproduces 1A exactly: draw difference 0.0, in
    80 s single-threaded.
- **Checker against production** on that real partition, with random sub-pixel offsets and strengths and 1% NaN:
  - decoded: ≤ 4.8e-15;
  - wrong-frame and mean-map controls: ≤ 8.1e-16;
  - strength: 3.3e-13 over 97,393 matches;
  - the donor map and the H0-SA keep mask are equal.
- **Mock job.** Synthetic fits and predictions, with the real config and inputs.
  - Summary: all 11 checks PASS, H* H3c/e050, H_I H2/e050 PROVISIONAL. The invalid-head path was also run, with H3m
    invalid.
  - Notebook replay: 0 errors. All 7 Section 6 figures were inspected.
  - The checker passes every check the mock allows. As expected, it fails the mock's missing GPU receipts, the empty
    1A candidates and the candidate and strength rebuilds.
- **Bugs found and fixed by these checks**, all before any job:
  - the freeze r2 identity check, which would have failed the real job;
  - DataFrame method shadowing (`.head`, `.update`, `.dot`) in production and in the checker;
  - a missing start digest for an invalid fit;
  - a figure crash when a point lies outside its interval;
  - a pandas `fillna` warning;
  - checker worker exceptions, which are now reported instead of fatal.

  The real-frame perfect-offset fixture of the freeze was wired into the job and the checker. It is reported under
  `V3-03A-audits` and in `inputs.json`.
- **Not run by the agent:**
  - any DINO forward pass or any fit;
  - the GPU fixture;
  - H0 parity on the A100;
  - real predictions and scoring.

### Launch command (done: job 63381268)

```
cd /pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
sbatch slurm/v3_stage03a_readout.sbatch
```

- **Resources.** Account m5483_g, `gpu&hbm40g`, shared QOS, 1 A100 40 GB, 32 CPUs, 4 h limit.
- **Estimate (freeze r2): about 2.2–2.8 h, so 2.2–2.8 A100-h.**
  - Inputs and features: 10–12 min.
  - Fits with the audit: 40–50 min.
  - Development loss: 4–6 min. Predictions: about 5 min.
  - Scoring: 40–50 min in the freeze. The CPU timing (80 s per partition single-threaded, 16 workers) suggests closer
    to 10–15 min.
  - Summary, notebook and checker: 25–30 min.
  - Evidence: about 2.5–3.5 GB.
- **Output** in `reports/v3/stage_03a/job_<id>/`:
  - records: `REPORT.md`, `stage.json`, `decision.json`, `checks.csv`, `fixtures.csv`, `plan.json`,
    `provenance.json`, `resources.json`, `inputs.json`, `receipts/`;
  - fits: `heads/<H>/` (per-epoch states, `history.csv`, `fit.json`), `head_protocol.json`, `head_fits.csv`,
    `head_parameter_audit.csv`, `learning_curves.csv`, `h0_parity.csv`, `identity_checks.csv`;
  - audits: `task_gradient_audit.csv`, `imbalance_gate.json`, `target_audit.csv`, `offset_collision_audit.csv`;
  - evidence: `candidates/`, `partitions/`, `scoring/`, `prediction_audit.csv`;
  - tables: `scores.csv`, `family_scores.csv`, `contrasts.csv`, `content_margins.csv`, `strength_scores.csv`,
    `strength_calibration.csv`, `score_calibration.csv`, `mechanism.csv`, `grid_offsets.csv`, `recall_by_tag.csv`;
  - selections: `head_selection.json` (H* and H_I);
  - `figures/` (7 `3a_*` figures), `independent_check/`;
  - job records: the executed notebook `DINOv3_V3_Intensity_Aware_SSL_Assessment.executed.ipynb`,
    `slurm_<id>.out`, `exit_status_<id>.txt`, `SHA256SUMS` (sealed read-only on success).

  The Slurm log is `reports/v3/stage_03a/v3-stage03a-readout_<id>.out`.
- **Failure or timeout.** The folder stays writable. Resume the identical run with
  `sbatch slurm/v3_stage03a_readout.sbatch <original_id>`. Completed steps are reused only under the same plan
  fingerprint. Any change to a `v3/*.py` file needs a fresh run.
- **HOLD (exit 3).** The gradient audit raised a high or low flag on H3, H3m or IMG. No development quantity exists
  yet and nothing is sealed. Iman then chooses one of two paths:
  - finish the registered equal-weight run: `sbatch slurm/v3_stage03a_readout.sbatch <original_id> "<approval
    text>"`. The text is recorded, and the sealed fits are reused;
  - approve one training-only correction. This becomes `freeze_r3/` and a new job.
- **What Iman returns:** the job ID only. Submit with sbatch; do not re-run or save the executed notebook in VS Code.

### Job checks (done: production 11/11, independent 27/27, agent 7/7)

- **Production.** The 11 `V3-03A` checks above. H0 parity, H0 = 1A candidates and the branch and start identities
  must pass before any score is used.
- **Independent checker** (`python -I`):
  - receipts, the freeze r2 seal and pins, training inputs (including the real-frame offsets);
  - H0 fit parity with V1 and H0 = Stage 1A candidates;
  - branch identities, head fits against the parameter audit, learning curves;
  - the imbalance gate, rebuilt;
  - AP and IR-AP rebuilt from the saved candidates, and the strength endpoint from the saved matches;
  - `scores`, `contrasts`, `content_margins`, `strength_scores` and `mechanism` rebuilt;
  - both selections rebuilt, and the decision record;
  - the notebook and the 7 figures.

### Verification-session tasks (done 2026-12-17; result above)

Followed `prompts/v3_stage03a_verify_session_prompt.md`:

1. Verify the sealed folder.
2. Spot-check independently.
3. Report H* and H_I with denominators and family intervals, plus the mechanism diagnostics and caveats.
4. Snapshot to `verified_job<id>/`.
5. Update this file and stop.

Stage 3B starts only after Iman's `continue`.

### Record (AMDL handoff fields)

| Field | Revision | Scope | Outcome | Evidence |
|---|---|---|---|---|
| Implementation | working tree on `1309487` (uncommitted); freeze r2 `8ac0dcb3…` | Stage 3A per r2: H0–H3m, IMG, H0-SA, gradient audit and gate, both selections | done | files above |
| Static validation | same | ruff, 59 V3 tests, 51 CPU fixtures, dry run of the freeze, pins and plan | PASS | this section |
| Runtime testing | same, run by Iman as job 63381268 | CPU checks (before), then the full GPU job: fixtures incl. GPU, fits, gate, predictions, scoring, notebook, checker | PASS: production 11/11, independent 27/27, agent 7/7, 1,452/1,452 digests | `reports/v3/stage_03a/verified_job63381268/` |
| Scientific validation | same | H*, H_I, contrasts, 4 mrad mechanism, from the sealed evidence | done: HEAD_SELECTED (H\* H1/e020; H_I H2/e020 PROVISIONAL; 4 mrad UNRESOLVED) | `verified_job63381268/agent_checks/decision.json`; section above |
| PI approval | — | V3.3 amendment (2026-12-17): authorizes the freeze r2 changes and the 3A implementation; Iman submitted job 63381268 | Stage 3B: decided by the V3.4 amendment (see the Stage 3B section) | `prompts/V3_3_Master_Prompt_Amendment.md` |

**Next authorized action (3A, historical):** Iman's decision on 3B. It came as the V3.4 amendment; see the Stage 3B
section for the current action.


## Stage 3B implementation (V3.4, 2026-12-17; run as job 63389149 and verified, see the next section)

### Scope

This is amendment Sections 2.1–2.3 and 4 (`prompts/V3_4_Stage_3B_IMG_Stage_3C_Amendment.md`, sha256 `2f14c3ab…`):
the registered five-encoder matrix under the locked Stage 3A readouts.

- **Question.** Does the encoder ranking of Stage 1A change when every archived encoder is read out by the locked
  H\* = H1/e020 instead of H0 alone?
- **Models.** The five Stage 1A encoders (original; physical s0/s1; Poisson-only s0/s1; the archived u500
  checkpoints), frozen. Supervised heads on frozen block-2 tokens only.
- **Not done.** No SSL, no encoder gradient, no fresh validation or test frame, no re-selection of H\* or H_I, no
  broad tuning, no independent holdout. H2 never substitutes for H\*. Stage 3C is a proposal after 3B is verified.

### Registered matrix: reused versus new

| Detector | Role | Original | Four SSL encoders |
|---|---|---|---|
| H0/e050 | historical reference | Stage 1A draws (reused) | Stage 1A draws (reused); H0 refit to 50 epochs must reproduce the archived per-update history, `fit.json` state and the 1A candidates |
| H0/e020 | matched-budget baseline | Stage 3A (reused) | the same refit's 20-epoch prefix (new) |
| **H1/e020** | **locked primary H\*** | Stage 3A (reused) | new fits; centre = H0 bitwise every update |
| H2/e020 | secondary H_I | Stage 3A (reused) | new fits; detections = H1 bitwise; strength only |
| IMG/e020, IMG/e050 | encoder-free reference | Stage 3A outputs reused without retraining; rescored and mask-checked for comparability | — |

This resolves the earlier open item: the V2 archive keeps only the e050 head of each SSL encoder, so H0 is refit
under exact parity with its archived history and the e020 head is the identical prefix.

### Method (one allocation, registered resumable steps, receipts bound to the plan fingerprint)

1. **Fixtures** before any real data: 21 Stage 3B fixtures (pairing, reading, interaction, naming, reuse), the 51
   CPU Stage 3A fixtures and the Stage 1 metric fixtures.
2. **Pins.** The amendment digest; freeze r2; the verified 3A snapshot (`SHA256SUMS` `ad3e837a…`) and its locked
   H\*/H_I; the 1A/2A/2B pins through 3A; the V2 `encoders.json`, `plan.json` and the five archived H0 `fit.json` /
   `fit_history.csv` digests (`stage03b.models`).
3. **Inputs.** Training frames, targets and constants must equal 3A's sealed `inputs.json` (15 fields); the
   original's block-2 training tokens must equal the V2 feature cache.
4. **Per SSL encoder on the A100**, one in memory at a time: block-2 training tokens; H0 to 50 epochs, H1 and H2 to
   20 epochs (V1 FreshFit: AdamW 1e-3, batch 64, the archived batch order, probe seed 17); predictions of H0 e020 and
   e050, H1 e020 and H2 e020 on the six conditions; mean training maps. Encoder digests are checked against the
   archive before and after every fit and pass.
5. **CPU scoring** (16 single-threaded workers): 72 SSL partitions (H0/e020, H0/e050, H1/e020 with H2 strength ×
   six conditions), the reuse rescoring of 3A's H1/e020 and IMG/e020 clean partitions (must equal the snapshot
   bitwise), and the wrong-frame and mean-map controls of all five encoders (the original's must equal 3A's).
6. **Summary.** Scores, the three encoder contrasts per locked detector (seed-paired inside every family draw), head
   effects within encoders, head-by-encoder interactions, IMG gaps, content margins and the 4 mrad mechanism,
   strength tables and gates, recall by Stage 2A tag and overlap stratum, localization, collision audit, family
   values; the Stage 1 reading per detector in `decision_inputs.json`; `decision.json` stays PENDING.
7. **Notebook** Section 6B in replay mode, then the **independent checker**, then the seal.

**Decision rules (registered, unchanged).** Per locked detector, on the physical composite (weights 1/6, 1/6, 1/3,
1/3):
- physical − original IR-AP ≥ +0.010 with both seed differences positive and a lower bound above 0;
- AP lower bound > −0.010 and weakest-quarter recall lower bound > −0.03;
- intensity recall at the operating point ≥ +0.03 with a lower bound above 0.

The readings are:
- **NO_MEANINGFUL_GAIN** if the upper bound lies below +0.010;
- **ADVANCE** only if every criterion holds;
- **INCONCLUSIVE** otherwise.

Adaptation (Poisson − original) and physics-specific value (physical − Poisson) are read separately. H1/e020 is
primary; H0/e050 and H0/e020 give context.

### Files (new or changed for 3B)

- `configs/pilot_v3.yaml`: the `stage03b` section (amendment pin, 3A snapshot and selections, V2 pins, the matrix,
  decision rules, H2 increment target 0.1 A100-h, 16 workers).
- `src/dinoexplora_pilot/v3/stage03b.py` (new), `fixtures03b.py` (new); `__main__.py` (the `encoders` action);
  `stage03a.py` (`Job.model`, default `original`, so 3A behaviour is unchanged).
- `src/dinoexplora_pilot/v3/report.py`: `load_job_3b` and 10 `fig_3b_*` figures; the master notebook Section 6B
  (13 cells after the 3A decision cell; `REPORT_DIR_3B` and `job3b` in the setup cells).
- `verification/v3_check_stage03b.py` (new; `python -I`; loads the 3A, 2A and 1A checkers by path).
- `slurm/v3_stage03b_encoders.sbatch` (new); `tests/test_v3_stage03b.py` (new).
- `prompts/v3_stage03b_session_prompt.md` (this implementation record) and
  `prompts/v3_stage03b_verify_session_prompt.md` (the next session).

### Agent checks (login node, CPU only, `CUDA_VISIBLE_DEVICES=`)

- **ruff** on `src/dinoexplora_pilot/v3/`, the checker and the tests: clean.
- **Tests:** the six V3 test files, **77 passed**: the earlier 59 plus 18 new. The new tests cover the fixtures, the
  matrix and amendment pins, the plan, the CLI, `Job.model`'s default, seed pairing, checker = production for the
  reading, pairing, members, separation bins and the A7 mask, no production imports in the checker, and the sbatch
  copies.
- **Fixtures:** 21/21 Stage 3B fixtures PASS.
- **Pins and plan dry run** on the real files: amendment, freeze r2, 3A seal and selections, V2 digests.
- **Masks:** 0 anchors outside the decode masks in the 3A snapshot's IMG and H1 candidates.
- **CPU dry run on real evidence**, with the SSL encoders stood in by the original's 3A partitions and no fits
  (117 s, 4 workers):
  - the reuse rescoring of IMG/e020 clean equals the sealed partition (max |diff| 0.0);
  - the original's six controls reproduce 3A's (0.0);
  - every summary table builds;
  - **known answer:** under H0/e050 (real 1A draws), physical − original IR-AP +0.00021 [−0.00257, +0.00165]
    reproduces Stage 1A exactly. The stand-in contrasts are 0 under H0/e020 and H1/e020, as constructed.
- **Independent checker on that mock job** (247 s, 4 workers):
  - every rebuild check PASS: AP/IR-AP from candidates (7.7e-15), H2 strength (3e-13), reuse and IMG
    comparability, scores, encoder, head, interaction and IMG-gap tables, margins, strength scores, contrasts and
    gates, mechanism, recall by stratum 660/660 (all |diff| 0.0), Stage 1 readings;
  - the GPU-dependent checks (receipts, fits, parity, identities) FAIL, as they must without fits.
- **Notebook replay** against the sealed 1A–3A jobs and the mock 3B job: 56 code cells, 0 errors; Section 6B
  rendered all 11 figures (figure saving off; nothing written to sealed folders).
- **Not run:** no DINO forward pass, no fit, no GPU. The SSL token extraction, the H0 parity of the refits and the
  timings exist only in the job.

### Launch command (pending)

```
cd /pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
sbatch slurm/v3_stage03b_encoders.sbatch
```

- **Resources.** Account m5483_g, `gpu&hbm40g`, shared QOS, 1 A100 40 GB, 32 CPUs, **2 h** limit.
- **Re-estimate after implementation: about 50–55 min, so about 0.8–0.9 A100-h.** The breakdown, from 3A's measured
  steps:
  - inputs 10–12 min;
  - per SSL encoder, tokens, three fits and predictions 3–4 min (12–16 min for four);
  - scoring 15–18 min (74 partitions and 30 controls; 3A did 72 and 78 in 19.5 min);
  - summary about 3 min; notebook and checker about 5 min.
  - The H2 increment is about 0.03–0.04 A100-h against the 0.1 target. The job measures and reports it.
  - Evidence about 1.6 GB.
- **Output** in `reports/v3/stage_03b/job_<id>/`:
  - records: `REPORT.md`, `stage.json`, `decision.json`, `checks.csv` (10 `V3-03B` checks), `fixtures.csv`,
    `plan.json`, `provenance.json`, `inputs.json`, `resources.json`, `reuse_record.json`, `receipts/`;
  - per SSL encoder `encoders/<model>/`: `heads/` (states, `history.csv`, `fit.json`), `candidates/`, `partitions/`,
    `scoring/`, `prediction_audit.csv`, `receipts/`; and `encoders/original/scoring/`;
  - checks: `h0_parity.csv`, `identity_checks.csv`, `reuse_checks.csv`, `reuse_rescoring.csv`, `head_fits.csv`;
  - tables: `scores.csv`, `encoder_contrasts.csv`, `head_contrasts.csv`, `interaction_contrasts.csv`,
    `img_gaps.csv`, `content_margins.csv`, `mechanism.csv`, `grid_offsets.csv`, `strength_scores.csv`,
    `strength_gates.csv`, `strength_contrasts.csv`, `strength_calibration.csv`, `recall_by_stratum.csv`,
    `strata_contrasts.csv`, `localization.csv`, `localization_summary.csv`, `offset_collision_audit.csv`,
    `family_scores.csv`, `prediction_audit.csv`, `decision_inputs.json`;
  - `figures/` (11 `3b_*` figures), `independent_check/`, the executed notebook, `slurm_<id>.out`,
    `exit_status_<id>.txt`, `SHA256SUMS` (sealed read-only on success). The Slurm log is
    `reports/v3/stage_03b/v3-stage03b-encoders_<id>.out`.
- **Failure or timeout.** The folder stays writable. Resume the identical run with
  `sbatch slurm/v3_stage03b_encoders.sbatch <original_id>`. Any change to a `v3/*.py` file needs a fresh run.
- **What Iman returns:** the job ID only. Submit with sbatch; do not re-run or save the executed notebook in VS Code.

### Pending GPU checks (inside the job)

- The 10 production checks: fixtures, inputs (= 3A), parity (per SSL encoder: V1 start, batch orders, archived
  state and per-update history; 1A candidates and draws), identity, encoder (archive digests, frozen), fits, reuse
  (3A protocol, rescoring, the original's controls, masks), integrity, consistency, summary (readings, finite maps,
  H2 on all five).
- The independent checker (about 25 checks) and the notebook replay.
- The main risk is H0 parity of the SSL refits. It needs the archived V2 numerics on the same GPU type, which 3A
  showed for the original. A parity failure makes the job FAIL; nothing is interpreted.

### Record (AMDL handoff fields)

| Field | Revision | Scope | Outcome | Evidence |
|---|---|---|---|---|
| Implementation | working tree on `d45cf7a` (uncommitted); config `091f154c…` | Stage 3B per amendment 2.1–2.3: five encoders × H0/e050, H0/e020, H1/e020, H2/e020; IMG reused; tables, readings, report, notebook 6B, checker, sbatch | done | files above |
| Static validation | same | ruff; 77 V3 tests; 21 fixtures; pins, plan and mask checks | PASS | this section |
| Runtime testing | same | CPU dry run, checker on a mock job, notebook replay (no GPU); the GPU job | CPU: PASS (known-answer 1A contrast reproduced); GPU job: **pending** | `/tmp/claude-100336/s/519940025070/scratchpad/s3b/` (scratch, not kept) |
| Scientific validation | — | the encoder contrasts under the locked readouts | **pending** (unrun) | — |
| PI approval | amendment V3.4 (`2f14c3ab…`, committed in `d45cf7a`) | the five-encoder matrix approved; the matched H2 endpoint approved conditionally (≤ about 0.1 A100-h); 3C proposal only after 3B | Stage 3B job: **pending** Iman's submission | `prompts/V3_4_Stage_3B_IMG_Stage_3C_Amendment.md` |

**Next authorized action (3B implementation, historical):** Iman submitted job 63389149 on 2026-12-17; the agent
verified it (next section).


## Stage 3B verified result (job 63389149, verified 2026-12-17)

Evidence: `reports/v3/stage_03b/verified_job63389149/` (read-only).
- `agent_checks/decision.json`: the full record.
- `agent_checks/agent_checks.csv`: 8/8 spot checks.
- `agent_checks/rebuilt_contrasts.csv`: the 18 hierarchy contrasts rebuilt by hand.
- `agent_checks/job_sha256_check.log`: 1,422/1,422 job digests.

Composite = physical_mean, IR-AP = frame-balanced linear at 2 px, 95% whole-family intervals over 2,000 draws. Seeds
are given as s0/s1, and k/7 counts families above zero.

### Engineering

**PASS.**
- **Checks.** Production checks 10/10. Independent checker 31/31. Agent spot checks 8/8: H0 parity of
  `early_poisson_only_s1_u500` with V2 (history, states, `head.pt` tensors, 1A candidates); H0/e050 = 1A and the 1A
  known answer; branch identities at epochs 1–20; the primary contrast; the hierarchy; the interaction; H_I
  strength; reuse and IMG comparability.
- **Fixtures.** 167/167.
- **Run.** One allocation, no resume, on nid001072 (A100-SXM4-40GB). The job took 49.3 min wall, about 0.82 A100-h
  against the 0.8–0.9 estimate.
  - Inputs took 2 min (estimate 10–12).
  - Scoring took 38 min (estimate 15–18). This scoring rate is the basis for the 3C estimates.
- **Resources.** Peak GPU 4.9 GB, host 10.5 GB. Evidence 2.43 GB.
- **H2 increment.** 0.023 A100-h against the ≤ 0.1 target.
- **Notebook.** Section 6B replay: 56 cells, 0 errors, 11 figures.

### Scientific reading

**NO_MEANINGFUL_GAIN under every locked detector.**

| Detector | physical − original | Poisson − original | physical − Poisson | Reading |
|---|---|---|---|---|
| **H1/e020 (H\*)** | +0.0021 [−0.0016, +0.0043] +0.0023/+0.0019, 5/7 | +0.0027 [−0.0009, +0.0049] 6/7 | −0.0006 [−0.0009, −0.0004] 0/7 | NO_MEANINGFUL_GAIN |
| H0/e020 | +0.0022 [−0.0017, +0.0049] 3/7 | +0.0029 [−0.0013, +0.0057] | −0.0007 [−0.0010, −0.0004] | NO_MEANINGFUL_GAIN |
| H0/e050 | +0.0002 [−0.0026, +0.0016] (= 1A bitwise) | +0.0003 [−0.0027, +0.0020] | −0.0001 [−0.0006, +0.0003] | NO_MEANINGFUL_GAIN |

- **Guards under H\*.** The family values are −0.0071, +0.0014, −0.0005, +0.0000, +0.0046, +0.0000 and +0.0057.
  - AP +0.0013 [−0.0005, +0.0024]: the guard holds.
  - Weakest-quarter recall −0.0126 [−0.0144, −0.0108], 0/7: the guard holds, but the difference is negative.
  - Intensity recall −0.0058 [−0.0101, −0.0030]: the criterion is not met.
- **Offset improvement vs representation improvement.** H1 − H0 at e020 is +0.0172 to +0.0174 (7/7) for all five
  encoders.
  - The matched-budget interaction is −0.0001 [−0.0015, +0.0012] for physical and −0.0001 for Poisson. A better
    readout reveals no hidden SSL gain.
  - The mixed-budget interaction against H0/e050 is +0.0019 [+0.0007, +0.0030] (7/7). That is H0's e020 → e050
    budget effect differing by encoder (original +0.0088, SSL +0.0063 to +0.0070), not a readout effect.
- **Angles.** Under H\*, physical − original is:
  - 1 mrad +0.0044 [−0.0026, +0.0097] (5/7);
  - 2 mrad −0.0034 [−0.0088, +0.0002] (1/7);
  - 4 mrad −0.0036 [−0.0083, −0.0009] (0/7).

  Poisson and H0/e050 show the same shape.
- **Operating point.** At the fixed 0.5 threshold the SSL encoders fire fewer detections: FP/frame 1353–1356 against
  1397, operating recall 0.412 against 0.420, precision 0.128 against 0.127. Ranked metrics hold: AP and rp25 are
  slightly higher. This is a calibration shift, not better detection.
  - By stratum, the recall drops concentrate in low-evidence and well-separated references.
  - Close pairs (0–6 px) do not change.
- **4 mrad mechanism.**
  - The H\* content margin is −0.0080 for the original and −0.0078 to −0.0083 for the SSL encoders.
  - Physical − original margin −0.0001 [−0.0019, +0.0043].
  - 4 mrad clean IR-AP −0.0021 [−0.0043, −0.0007].
  - Grid tying is unchanged (top-16 share 0.249–0.252).

  No recovery; the mechanism stays UNRESOLVED.
- **H_I = H2/e020 (secondary, PROVISIONAL).** All five encoders pass S1–S3.
  - Physical − original log-MAE is −0.0011 [−0.0041, +0.0014].
  - The apparent +0.0052 gain in improvement-over-constant comes from the constant baseline rising (+0.0041) on a
    slightly different matched set.
  - Relative error is worse: +0.035.
- **IMG benchmark (comparable).** IMG/e050 − H1/e020 is +0.114 for the original, +0.112 for physical and +0.111 for
  Poisson (6/7).
  - At 4 mrad the gap is +0.173 to +0.177 (7/7); at 1 mrad IMG is not better (−0.012 to −0.018).
  - The SSL encoders do not narrow the gap.
- **Caveats.**
  - Archived u500 encoders; supervised readouts, not new SSL.
  - Development families reused.
  - One head seed; one dose; potential-derived I_ref.
  - The two SSL seeds per arm are near-identical encoders: their H0 training losses agree to about 1e-5, while each
    ends about 0.006 below the original's without a development gain.
  - The small consistent effects (physical − Poisson −0.0006, 4 mrad −0.0036, fewer detections) are far below the
    planning delta and are not interpreted as meaningful.

### Stage 3C (proposal only)

`reports/v3/stage_03c/proposal_r1/PROPOSAL.md` and `matrix.json` propose the following:
- **Hybrid.** IMG's full-resolution body plus a zero-initialized 1×1 projection (384 → 32) of frozen block-2 tokens,
  bilinear ×16 to patch centres, added after the third convolution. At the start it equals IMG bitwise. It has 68,836
  trainable parameters against IMG's 56,516.
- **Arms.** IMG, IMG + original, IMG + physical (s0, s1), IMG + Poisson (s0, s1). Controls: a trained wrong-frame
  hybrid (V2 Stage 1's frozen derangement) and a random-patch-embedding hybrid (active, parameter-matched). Zero-feature
  fusion is dropped (no gradient reaches the projection).
- **Seeds and budget.** Two head seeds per arm. Primary budget e050, with e020 as a registered secondary.
- **Decision rules.** Registered for DINO value (D), SSL value (S) and physics-specific value (P).
- **Optional.** The mechanism diagnostic 3C-M (patch embedding vs block 2 vs block 11 under the H0 probe).
- **Staging.** Recommended option A: 3C-1 (IMG and controls, about 2.3–2.6 A100-h), then 3C-2 (SSL hybrids, about
  2.3–2.7 A100-h), with a registered stop if D = NO_MEANINGFUL_GAIN. Option B is one job of about 4.6–5.0 A100-h.

### Record (AMDL handoff fields)

| Field | Revision | Scope | Outcome | Evidence |
|---|---|---|---|---|
| Implementation | working tree on `d45cf7a` (uncommitted); config `091f154c…`; plan `4f20d959…` | Stage 3B per amendment 2.1–2.3 (unchanged by this session) | done | Stage 3B implementation section |
| Static validation | same | ruff, 77 V3 tests, 21 Stage 3B fixtures (before the job); 167/167 fixtures inside the job (3B, CPU 3A, Stage 1) | PASS | `verified_job63389149/fixtures.csv` |
| Runtime testing | same, run by Iman as job 63389149 | full GPU job: inputs, parity, fits, predictions, scoring, summary, notebook replay, independent checker, seal | PASS: production 10/10, independent 31/31, agent 8/8, 1,422/1,422 digests | `reports/v3/stage_03b/verified_job63389149/` |
| Scientific validation | same | five encoders × H0/e050, H0/e020, H1/e020 (+ H2/e020 strength); hierarchy re-applied by hand | done: NO_MEANINGFUL_GAIN under all three locked detectors; adaptation and physics-specific value not supported | `verified_job63389149/agent_checks/decision.json`; this section |
| PI approval | amendment V3.4 (`2f14c3ab…`) | 3B matrix approved and run; H2 endpoint within its 0.1 A100-h condition (0.023 measured); 3C: design proposal requested | Stage 3C proposal r1: **pending** Iman's decision | `prompts/V3_4_Stage_3B_IMG_Stage_3C_Amendment.md`; `reports/v3/stage_03c/proposal_r1/` |

**Next authorized action (3B verification, historical):** Iman reviews the Stage 3C proposal r1 and decides
(decided in the V3.5 amendment; see the Stage 3C-1 section):
1. the architecture;
2. the primary budget, e050 or e020;
3. option A with the stop rule, A unconditional, or B;
4. whether to include 3C-M;
5. the second head seed.

Until then: no 3C code, no GPU job, no SSL, and Stages 4–5 stay frozen.


## Stage 3C-1 + 3C-M implementation (V3.5, 2026-12-17; run as job 63426720 and verified, see the next section)

### Scope

This is the V3.5 amendment (`prompts/V3_5_Stage_3C1_Hybrid_IMG_DINO_Mechanism_Approved_Amendment.md`, sha256
`3765b70a…`) under the sealed design freeze r2 (`reports/v3/stage_03c/freeze_r2/`, `DESIGN.md` is the full design).

- **Question.** Does the frozen original DINOv3 add information to a competent image detector? IMG (Stage 3A's
  encoder-free FCN, 56,516 trainable parameters) against IMG + zero-initialized `U16(P(z))` of frozen block-2 tokens
  added after IMG's third convolution (68,836), with two separately trained controls: donor-frame tokens (HYB-wf)
  and a frozen keyed random patch embedding with per-token LayerNorm (HYB-rp).
- **3C-M.** H0-kind linear probes on random patches (M-rp), DINO's patch embedding with the final affine LayerNorm
  (M-pe) and a non-affine one (M-pe-na), block 2 (M-b2, the H0 refit = Stage 3A H0) and block 11 (M-b11); a
  half-patch (8, 8) shift test.
- **Bounded diagnostics.** Branch telemetry, inference-only ablations (donor tokens, zeroed injection), the archived
  SSL seed similarity (no SSL training), inference cost including the frozen encoder.
- **Not done.** No 3C-2 (SSL hybrids), no SSL, no encoder gradient, no new or holdout frames, no tuning, no design
  change after results; proposal r1 is unchanged.

### Registered matrix and reading (freeze r2)

| Fit | Head | Seeds (probe, order) | Tokens | Evidence |
|---|---|---|---|---|
| IMG_h0 | IMG | (17, 29) | — | refit must equal Stage 3A IMG bitwise; 3A partitions and controls reused |
| IMG_h1 | IMG | (19, 31) | — | new |
| HYB-orig_h0/h1 | hybrid | h0 / h1 | own block 2 | new |
| HYB-wf_h0/h1 | hybrid | h0 / h1 | donor frame's block 2 (train and evaluation) | new |
| HYB-rp_h0/h1 | hybrid | h0 / h1 | random patch + LN | new |
| M-b2 | H0 | (17, 29) | block 2 | refit must equal Stage 3A H0; 3A H0/e050 reused |
| M-rp, M-pe, M-pe-na, M-b11 | H0 | (17, 29) | as named | new (e050 only) |

- Budgets e020 and e050 for the 8 fits; **e050 primary**, e020 a secondary diagnostic. Same 1,575 training frames,
  FreshFit, Stage 3A recipe, no tuning; six conditions, composite weights, masks, metric code, decoder (no second
  NMS), 2 px / 0.05 Å⁻¹, threshold 0.5, 2,000 paired family draws, head seeds paired inside every draw.
- **D (physical composite, e050):** `DINO_ADDS_VALUE` if HYB-orig − IMG IR-AP ≥ +0.010 with both seed differences > 0
  and low_95 > 0, HYB-orig − HYB-rp and HYB-orig − HYB-wf low_95 > 0, AP low_95 > −0.010 and weakest-quarter recall
  low_95 > −0.03; `NO_MEANINGFUL_GAIN` if the HYB-orig − IMG upper bound < +0.010; otherwise `INCONCLUSIVE` with
  `CAPACITY_NOT_RULED_OUT` / `RANDOM_PATCH_CONTROL_HIGHER` or `FRAME_SPECIFIC_VALUE_NOT_ESTABLISHED` /
  `WRONG_FRAME_CONTROL_HIGHER` and `GUARD_NOT_MET:<guards>`. 4 mrad recovery beyond IMG needs both the margin and
  the IR-AP difference low_95 > 0.

### Method (one allocation, registered resumable steps, receipts bound to the plan fingerprint)

1. Fixtures (48 Stage 3C + the CPU 3A fixtures + the Stage 1 metric fixtures) before any real data.
2. Pins: amendment, freeze r2 (every file), proposal r1, the 3A and 3B seals and every reused 3A file, the
   derangement, DINOv3 weights, the V2 archive, the random patch digest.
3. Inputs on the A100: training frames, targets and constants must equal 3A's sealed `inputs.json`; block-2 and
   block-11 training tokens must equal V2's feature cache; training and development donors checked.
4. Fits: IMG_h0 first — its start, 50 states, batch orders, history and audit tables must equal Stage 3A IMG
   (**hard stop** otherwise); then IMG_h1 and the six hybrids (first-step checks, P norms every update, branch RMS
   at updates 0/25/125/500/1000/1250 on the 64 audit frames), M-b2 (**hard stop** unless = Stage 3A H0) and the four
   probes; a 25-update replay of HYB-orig_h0 without telemetry or audit must reproduce its states.
5. Predictions (decoded tables) of every fit (e020, e050) and probe (e050) on six conditions; IMG_h0 and M-b2
   compared with the sealed 3A candidates; HYB-orig e050 ablations on five conditions; mean maps; shift maps;
   inference cost. Then the seed similarity of the five archived encoders.
6. CPU scoring (16 single-threaded workers): 108 full partitions, one 3A rescoring (must be bitwise), 78 light tasks.
7. Summary tables, D at e050 and e020, 4 mrad recovery, report; `decision.json` stays PENDING.

### Files (new or changed for 3C-1)

- `configs/pilot_v3.yaml`: the `stage03c` section (amendment, freeze, proposal r1, 3A/3B snapshots, derangement,
  weights, arms, head seeds, budgets, random patch, telemetry, reliance, mechanism, seed similarity, decision, 16
  workers).
- `src/dinoexplora_pilot/v3/hybrid.py` (new: the hybrid head, random patch features, patch embeddings, telemetry,
  the D rule, cost and similarity helpers), `stage03c.py` (new), `fixtures03c.py` (new); `__main__.py` (the
  `hybrid` action).
- `src/dinoexplora_pilot/v3/report.py`: `load_job_3c` and 8 `fig_3c_*` figures; the master notebook Section 6C (10
  cells after the 3B decision cell; `REPORT_DIR_3C` and `job3c` in the setup cells).
- `verification/v3_check_stage03c.py` (new; `python -I`; loads the 3B, 3A, 2A and 1A checkers by path).
- `slurm/v3_stage03c_hybrid.sbatch` (new); `tests/test_v3_stage03c.py` (new).
- `reports/v3/stage_03c/freeze_r2/` (new, sealed); master prompt V3.5 pointers;
  `prompts/v3_stage03c_session_prompt.md` and `prompts/v3_stage03c_verify_session_prompt.md` (new).

### Agent checks (login node, CPU only, `CUDA_VISIBLE_DEVICES=`)

- **ruff** on `src/dinoexplora_pilot/v3/`, the checker and the tests: clean.
- **Tests:** all V3 test files, **96 passed**, including 16 new Stage 3C tests: fixtures; matrix, amendment and
  freeze pins; `verify_pins` and the plan on the real files; the CLI; the checker's D rule = production on 2,400
  random contrast sets; checker constants, pairing and shift support = production; no production imports in the
  checker; the sbatch copies.
- **Fixtures:** 48/48 Stage 3C fixtures PASS.
- **CPU smoke run of the fit loop** (4 synthetic frames, 4 updates): hybrid with the gradient audit (projection
  group included), first-step checks, P telemetry (exactly 0 at update 0, > 0 after), telemetry table and check;
  the replay reproduces the states; the saved state reloads to its digest; the zeroed injection differs; IMG and an
  H0-kind probe fit.
- **Parity helpers on the sealed Stage 3A records:** 9/9 rows pass (IMG start, 50 states, orders, history, both
  audit tables; H0 start, e050, history); a 1e-12 change of one loss is caught.
- **Synthetic evidence:** every production summary table builds; the D reading equals the checker's; the 8 figures
  render; the notebook 6C cells execute on a synthetic job folder; the setup cells run against the real 1A–3B jobs
  and 6C shows PENDING.
- **Bugs these checks found (fixed before handoff):** the shared scoring workers read `job.cache["inputs"]`, which
  the 3C job did not set (scoring would have failed after the GPU steps); `df.update` (a pandas method) instead of
  the `update` column in the telemetry table, telemetry check, checker and figure (the summary would have failed);
  the seed-similarity frames are now moved to the CPU on both sides. The production D labels now follow freeze r2's
  wording literally (directional only when the upper bound < 0); this differed only when a bound was NaN.
- **Not run:** no DINO forward pass, no GPU fit, no real scoring; the independent checker has not run end to end (it
  needs a job folder). The IMG_h0 and M-b2 bitwise parity, the timings and every result exist only in the job.

### Launch command (done: job 63426720 after two failed runs)

```
cd /pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
sbatch slurm/v3_stage03c_hybrid.sbatch
```

- **Resources.** Account m5483_g, `gpu&hbm40g`, shared QOS, 1 A100 40 GB, 32 CPUs, **4 h** limit.
- **Re-estimate after implementation: about 2.4–3.0 A100-h** (not materially above r1's 2.55–2.85 before
  diagnostics): inputs 3–5 min; 13 fits 78–83 min (IMG 512 s measured in 3A; hybrids slightly more; probes about
  1 min); predictions, ablations, mean maps, shift and cost 12–15 min; seed similarity 2–3 min; scoring 32–55 min
  (0.27–0.46 min per partition measured in 3A/3B); summary about 5 min; notebook and checker 8–12 min. Peak GPU
  memory about 17–18 GB (3A 16.1 GB plus two more feature sets); evidence about 3.5 GB.
- **Output** in `reports/v3/stage_03c/job_<id>/`: `REPORT.md`, `stage.json`, `decision.json` (PENDING),
  `decision_inputs.json`, `checks.csv` (12 `V3-03C` checks), `fixtures.csv`, `plan.json`, `provenance.json`,
  `inputs.json`, `resources.json`, `reuse_record.json`, `receipts/`; `heads/<fit>/` (states, `history.csv`,
  `fit.json`, audit tables, `branch_rms.csv`), `candidates/`, `partitions/`, `scoring/`, `seed_similarity/`;
  `parity.csv`, `donor_checks.csv`, `reuse_rescoring.csv`, `replay.json`, `head_fits.csv`, `prediction_audit.csv`,
  `inference_cost.json`; `scores.csv`, `contrasts.csv`, `content_margins.csv`, `mechanism.csv`, `strength.csv`,
  `recall_by_stratum.csv`, `strata_contrasts.csv`, `telemetry.csv`, `reliance.csv`, `reliance_contrasts.csv`,
  `probe_scores.csv`, `probe_contrasts.csv`, `shift.csv`; `figures/` (8 `3c_*`), `independent_check/`, the executed
  notebook `DINOv3_V3_Intensity_Aware_SSL_Assessment.executed.ipynb`, `slurm_<id>.out`, `exit_status_<id>.txt`,
  `SHA256SUMS` (sealed read-only on success). Slurm log: `reports/v3/stage_03c/v3-stage03c-hybrid_<id>.out`.
- **Failure or timeout.** The folder stays writable. Resume the identical run with
  `sbatch slurm/v3_stage03c_hybrid.sbatch <original_id>`. Any change to a `v3/*.py` file needs a fresh run.
- **What Iman returns:** the job ID only. Submit with sbatch; do not re-run or save the executed notebook in VS Code.

### GPU checks inside the job (done: all PASS in job 63426720)

- The 12 production checks (fixtures, inputs, parity, donors, init, encoder, fits, maps, scoring, telemetry,
  diagnostics, summary), the independent checker and the notebook replay.
- Main risk: IMG_h0's bitwise parity with Stage 3A needs the same GPU type and deterministic kernels (3A and 3B
  showed both). A failure stops the job about 10 min into the fits; nothing is interpreted.

### Job 63397116 (failed in seed similarity) and the repair (2026-12-17)

- **Failure.** See the attempt log. It failed after the fits, replay and predictions; no score or reading exists.
  `job_63397116/` is kept, writable, as the record (`REPORT.md` failure section, `slurm_63397116.out`).
- **Why it is a repair, not a design change.** Freeze r2 Section 7.3 registers per-tensor distances of A, B and the
  original O, but leaves open how ExPLoRA's LoRA factors are handled. The plain O has no LoRA tensors. The factors
  cannot be compared on their own either: A is drawn per SSL seed (`lora_A_q` of physical s0 ≠ s1), so a raw
  factor distance would mostly measure initialization. Dropping them would hide the Q/V adaptation of blocks 0–10,
  because `qkv.weight` stays bit-equal to O there. The effective weight `W + (α/r)[B_q A_q; 0; B_v A_v]` is exactly
  what `LoRAQKV.forward` computes, so this is the only form in which the registered quantities are defined. The
  diagnostic is context only: it selects nothing and gates nothing. Token similarity uses the encoders' forward
  passes and is unaffected. If Iman reads this as a design change instead, it needs a freeze note and approval before
  the fresh run.
- **Why float64.** The update is small: ‖ΔW‖/‖W‖ = 3.2e-4 (block 0), 2.2e-3 (block 2) and 2.2e-4 (block 10) for
  physical s0. A float32 merge would add up to 1e-4 relative error to ‖ΔW‖. The float64 merge is exact up to
  float64 rounding.
- **Agent checks after the repair** (login node, CPU only, `CUDA_VISIBLE_DEVICES=`; no DINO forward pass; scratch
  scripts not kept):
  - ruff clean; all V3 test files **93 passed**, plus `tests/test_lora.py` 3 passed. The earlier "96 V3 tests" most
    likely also counted `test_lora.py`: `test_v3_*.py` collect 93.
  - Fixtures **49/49** (48 + the new ExPLoRA fold fixture: plain keys, float64, K rows unchanged, output equal to
    `LoRAQKV(x)` within 1.2e-7).
  - **Real archive, state tensors only:** the five encoders were built on the CPU and their digests matched
    `encoders.json`.
    - Every folded state has the original's 188 keys; `α/r` = 0.03125 for all four SSL encoders.
    - The folded block-2 weight reproduces the module's qkv output within 3.4e-6 (float32 module).
    - 72 adapted tensors: the qkv weights of all 12 blocks, LayerNorms, block 11, cls and storage tokens. The patch
      embedding is not adapted.
    - Known answer: X vs original gives ‖A − B‖ / mean adaptation = 2.000.
    - Context only, not the registered result: s0 vs s1 relative to the mean adaptation is 0.427 (physical) and
      0.420 (Poisson only).
  - All 108 candidate tables that `full_tasks` scores exist in `job_63397116/candidates/` under the registered layout.
- **Measured timings (63397116):** inputs 3 min; 13 fits 69.2 min (estimate 78–83); predictions, ablations, maps
  and shift 5.7 min (estimate 12–15). **Re-estimate for the fresh run:** about 75 min to the end of predictions, then
  seed similarity about 1 min, scoring 32–55 min (not yet run in 3C), summary about 5 min, notebook and checker
  8–12 min. In all, **about 2.0–2.6 A100-h**, inside the 4 h limit. A second determinism check comes free: the fresh
  run's fit and candidate digests should equal those in `job_63397116/receipts/`.

### Job 63407028 (false-negative parity rows) and the repair (2026-12-18)

- **Failure.** See the attempt log. The run reached the end (summary written). `checks.csv` has 11/12 PASS, and
  V3-03C-parity FAIL (21/27; reuse rescoring 5/5). The notebook, the independent checker and the seal did not run.
  `job_63407028/` stays writable as the record.
- **Cause.** `predict_pass` checked the reuse identity with `s3a.same_decoded(table, sealed, DECODED_COLUMNS)`:
  - The comparison includes `strength` and uses `np.array_equal` without `equal_nan`.
  - H0 has no strength map, so `readout.decode` writes its strength as NaN on every row.
  - An H0 table therefore never equals anything, itself included.
  - IMG has a real strength map, which is why the 12 IMG_h0 rows passed.
  - The pre-run CPU check of the parity helpers covered only the fit-level rows (start, states, history, audit). The
    candidate rows need GPU predictions, so this line first ran in the job.
- **Evidence that it is a false negative** (agent, CPU, from saved files):
  - **Known answer.** `same_decoded(t, t, DECODED_COLUMNS)` on the sealed 3A `candidates/H0/e050/clean.parquet` gives
    False. Without `strength` it gives True. With `equal_nan=True` the strength comparison is True.
  - **M-b2 against 3A H0, all 6 conditions.** The centre-map sha256, the candidate count (992,241 / 1,043,832 /
    1,052,100 / 1,053,910 / 1,051,762 / 1,049,985) and the primary count all equal Stage 3A's `prediction_audit.csv`.
    The decoded table is a deterministic function of the centre map and the decode mask. (H0 has no offset map; its
    row and col are the anchors.)
  - **IMG_h0 against 3A IMG.** Centre, offset and strength digests are equal for all 12 (budget, condition) pairs.
- **Determinism across allocations.** The receipts of 63397116 (nid003020) and 63407028 (nid001977) were compared:
  - 861 file digests: all 650 head-state files and every prediction-receipt digest are equal.
  - The differences are only wall-clock `seconds` (`history.csv`, `fit.json`) and `provenance.json`.
- **Repair** (V3 code only; `stage03c.py`, `fixtures03c.py`):
  - New `stage03c.same_candidates`: frame and rank layout, anchors, scores and refined coordinates exactly as before,
    and strength exactly with NaN equal to NaN in the same place. It replaces the one call in `predict_pass`.
  - For IMG (no NaN) it gives the same answer as before. Nothing that is computed, written or scored changes; only
    the 6 parity booleans do.
  - Earlier stages are unaffected: every 3A/3B `same_decoded` call excludes `strength`.
  - New fixture, `matrix` group: it uses the production decoder. An H0 table (NaN strength) equals itself; a changed
    score, or a real strength in place of NaN, does not.
- **Agent checks after the repair** (login node, CPU, `CUDA_VISIBLE_DEVICES=`; no DINO forward pass):
  - ruff check clean. All V3 test files plus `test_lora.py`: **96 passed** (93 + 3).
  - Stage 3C fixtures **50/50**.
  - `same_candidates(t, t)` on the sealed 3A tables: H0/e050 6/6 (old comparison 0/6); IMG e020 and e050 12/12 (old
    12/12).
- **Results of 63407028 have been seen but are not interpreted.** `REPORT.md` and `decision.json` hold the computed
  reading: e050 INCONCLUSIVE, e020 NO_MEANINGFUL_GAIN. They are unverified because engineering failed.
  - The repair does not touch any computation, and the two runs already agree bitwise. The fresh run should
    therefore reproduce these numbers exactly; a difference would itself be a finding.
  - The fresh run is not a blind re-run. Its purpose is the registered gate, the notebook, the independent checker
    and the seal.
- **Measured timings (63407028):**
  - inputs 2 min; 13 fits and replay 69 min (8 × 512–517 s, 5 probes × 9 s);
  - predictions, ablations, maps and shift 5.5 min; seed similarity under 1 min;
  - scoring 49.6 min (108 partitions plus 1 reuse rescoring, 0.46 min each with 16 workers); light tasks and
    summary 7 min.
  - Peak GPU memory 16.8 GB, host 10.7 GB; evidence 3.25 GB.
  - **Estimate for the fresh run:** 134 min plus 8–12 min of notebook and checker, about **2.4–2.5 A100-h**, inside
    the 4 h limit.

### Record (AMDL handoff fields)

| Field | Revision | Scope | Outcome | Evidence |
|---|---|---|---|---|
| Implementation | working tree on `aed7cd2` (uncommitted); config `c630ea63…`; freeze r2 `1869d1b9…`; after the 63407028 repair `stage03c.py` `27e3b690…`, `fixtures03c.py` `b48514a7…`, `hybrid.py` `acfb3206…` | Stage 3C-1 + 3C-M with the bounded diagnostics, per amendment V3.5 and freeze r2. Repair 1 (63397116): LoRA folded into the effective qkv weights for seed similarity. Repair 2 (63407028): NaN-aware candidate parity (`same_candidates`) | done | files above; "Job 63397116" and "Job 63407028" subsections |
| Static validation | post-repair 2 | ruff check; 93 V3 tests + 3 LoRA tests; 50 Stage 3C fixtures; `same_candidates` on the sealed 3A H0 and IMG tables | PASS (96 passed; 50/50; H0 6/6, IMG 12/12) | "Job 63407028" subsection |
| Runtime testing | jobs 63397116 and 63407028 (pre-repair 2) | 63407028 ran every step end to end (fits, replay, predictions, seed similarity, 108 partitions, light tasks, summary). Its only failure: 6 false-negative parity rows. The notebook 6C, the independent checker and the seal have not run on a real job. Runs 63397116 and 63407028 are bitwise equal on all 650 head states and every prediction digest | 63407028: **FAIL** (V3-03C-parity 21/27, false negative; repaired); fresh GPU job: **pending** | `reports/v3/stage_03c/job_63407028/` and `job_63397116/` (unsealed failure records) |
| Scientific validation | — | the D reading, 4 mrad recovery, diagnostics, 3C-M | **pending**: 63407028's computed reading is unverified and not interpreted | — |
| PI approval | amendment V3.5 (`3765b70a…`, committed in `aed7cd2`) | 3C-1 + 3C-M and the bounded diagnostics approved (decisions 1–5); 3C-2, Stages 4–5, SSL and the holdout not authorized | Iman submitted 63397116 and 63407028; 63407028 ran the effective-weight handling, but no separate written confirmation of it is on record. The fresh run is **pending** Iman's submission | `prompts/V3_5_Stage_3C1_Hybrid_IMG_DINO_Mechanism_Approved_Amendment.md` |

**Next authorized action (implementation handoff, historical; done: job 63426720, verified in the next section):**
Iman submits a **fresh** `sbatch slurm/v3_stage03c_hybrid.sbatch` (no argument; from
the project directory; `job_63407028` cannot be resumed because the repair changed the plan fingerprint) and returns
the job ID. The agent then:
- verifies the sealed evidence, including that its head-state and prediction digests equal those of 63407028;
- explains the D reading, the 4 mrad recovery and the diagnostics;
- STOPS for Iman's 3C-2 decision.

No 3C-2, no SSL, and Stages 4–5 stay frozen.


## Stage 3C-1 + 3C-M verified result (job 63426720, verified 2026-12-18)

Evidence: `reports/v3/stage_03c/verified_job63426720/` (read-only; `SHA256SUMS` sha256 `54f8595a…`, 2,289 files).
- `agent_checks/decision.json`: the full record (readings, scores, diagnostics, caveats, implication for 3C-2).
- `agent_checks/agent_checks.csv`, `agent_check_3c.py`, `agent_check_3c.log`: 11/11 spot checks.
- `agent_checks/rebuilt_contrasts.csv`: the 10 composite D contrasts rebuilt by hand, with the 7 family values.
- `agent_checks/job_sha256_check.log`: 2,281/2,281 job digests.

Composite = physical_mean, IR-AP = frame-balanced linear at 2 px, 95% whole-family intervals over 2,000 draws with
head seeds h0/h1 paired inside every draw. Seeds are given as h0/h1, and k/7 counts families above zero. The intervals
resample families only, so they are conditional on the two head seeds.

### Engineering

**PASS.**
- **Checks.** Production 12/12. Independent checker 32/32 (its first end-to-end run). Agent spot checks 11/11:
  - known answers: IMG_h0 = 3A IMG and M-b2 = 3A H0 (history 1,250 rows except `seconds`, 50/50 saved states
    bitwise, digests recomputed from the bytes); parity 27/27; reuse rescoring 5/5;
  - zero start of all 6 hybrids: injection exactly 0 at update 0 on 64 frames, P's update-1 norms at AdamW's
    first-step size (‖P_w‖ 0.1104–0.1108 against lr·√12,288 = 0.1109), IMG part after update 1 = IMG's;
  - donors rebuilt from the pinned derangement; random patch digest `58fc983c…` re-derived from its key;
  - D contrasts, readings, 4 mrad recovery, one ablation and one probe comparison rebuilt (max |diff| 0.0);
  - bitwise reproduction of job 63407028 (another node, pre-repair code): 650 head states, 158 candidate tables,
    `decision_inputs.json`, `contrasts.csv`; only wall-clock fields differ.
- **Fixtures.** 196/196. **Notebook.** 65 code cells, 0 errors, Section 6C from this job, 8/8 `3c_*` figures.
- **Run.** One allocation on nid001244 (A100-SXM4-40GB), no resume; 2:18:04 = 2.30 A100-h against 2.4–3.0 (fits
  510–517 s, probes 9 s; scoring 108 partitions + 1 reuse about 50 min). Peak GPU 16.8 GB, host 10.8 GB; evidence
  3.25 GB. Stage 3C-1 spend with the two failed runs: 5.84 A100-h.

### Scientific reading

**e050 (primary): INCONCLUSIVE. e020 (diagnostic): NO_MEANINGFUL_GAIN.**

| Composite IR-AP | IMG | HYB-orig | HYB-wf | HYB-rp |
|---|---|---|---|---|
| e050 (h0, h1) | 0.3332 (0.3335, 0.3329) | 0.3504 (0.3474, 0.3533) | 0.3519 (0.3663, 0.3375) | 0.3215 (0.3145, 0.3284) |
| e020 | 0.3155 | 0.2943 | 0.3116 | 0.3191 |

| e050 contrast | Estimate [95%] | Seeds | k/7 | Criterion |
|---|---|---|---|---|
| Delta_IMG = HYB-orig − IMG | +0.0172 [−0.0050, +0.0447] | +0.0139/+0.0204 | 3 | estimate ≥ +0.010 and seeds > 0 met; lower bound > 0 **not met** |
| Delta_rp = HYB-orig − HYB-rp | +0.0289 [−0.0146, +0.0770] | +0.0329/+0.0249 | 6 | lower bound > 0 **not met** |
| Delta_wf = HYB-orig − HYB-wf | −0.0016 [−0.0223, +0.0175] | −0.0189/+0.0157 | 5 | lower bound > 0 **not met** |
| AP guard | +0.0122 [−0.0049, +0.0266] | +0.0090/+0.0153 | 3 | lower bound > −0.010: holds |
| Weakest-quarter guard | −0.0598 [−0.0823, −0.0451] | −0.0487/−0.0709 | 0 | lower bound > −0.03: **fails** (whole interval below −0.03) |

- **Meaning.** INCONCLUSIVE: the evidence neither shows a gain (lower bound ≤ 0) nor rules out one of planning size
  (upper bound +0.0447). It is not equivalence. Labels are empty by rule (attached only when the Delta_IMG criteria
  hold).
- **Family values of Delta_IMG (e050):** −0.0123, −0.0004, −0.0383, −0.0073, +0.0316, +0.0880, +0.0429. Three
  families carry the mean.
- **e020:** Delta_IMG −0.0212 [−0.0392, −0.0001] (−0.0181/−0.0242, 2/7); the hybrid trails IMG at 500 updates. AP
  and weakest guards fail too.
- **Operating point (e050, composite).** HYB-orig ranks better than IMG (AP 0.1885 vs 0.1763; rp25 0.535 vs 0.491)
  and is more precise at 0.5 (0.208 vs 0.177). It fires fewer detections (FP/frame 659 vs 875; recall 0.357 vs 0.389)
  and loses weak peaks (weakest-quarter recall 0.197 vs 0.257). HYB-wf shows the same pattern (FP/frame 746,
  weakest 0.221). This is part ranking gain, part calibration shift, with a clear weak-peak cost.
- **Conditions (e050 Delta_IMG).** Positive in all six (+0.015 to +0.024); every interval includes 0 (clean +0.0228
  [−0.0117, +0.0624]).
- **Angles (e050, composite).** Delta_IMG 1 mrad +0.0182 [−0.0163, +0.0621], 2 mrad +0.0088 [−0.0222, +0.0367],
  4 mrad +0.0277 [−0.0132, +0.0819] (5/7).
  - HYB-rp − IMG at 4 mrad: −0.0723 [−0.0970, −0.0451] (0/7). The random-patch branch hurts there, so Delta_rp at
    4 mrad (+0.100, 7/7) mostly reflects that.
  - Delta_wf at clean 4 mrad: +0.0345 [+0.0034, +0.0687] (5/7). This is the only control contrast above zero. It is
    a per-angle diagnostic seen after the results and cannot rescue the reading.
- **4 mrad recovery beyond IMG: not supported.**
  - e050: clean 4 mrad margin +0.0372 [−0.0163, +0.1149] (4/7); IR-AP +0.0395 [−0.0145, +0.1170] (3/7; seeds
    +0.0198/+0.0592). Clean 4 mrad IR-AP: IMG 0.288, HYB-orig 0.327.
  - e020: both differences negative.
- **Telemetry (does the branch carry signal?).** Yes. The median RMS(U16(P z)) / RMS(feature) at update 1,250 is
  0.92/0.91 (HYB-orig), 0.76/0.80 (HYB-wf) and 0.89/0.83 (HYB-rp). It is exactly 0 at update 0. ‖P‖ grows to 6.5 (orig,
  wf) and 4.0 (rp).
- **Reliance (inference-only, trained HYB-orig, 4 physical conditions).**
  - Zeroed injection: own − zero +0.0787 [+0.0487, +0.1077] (+0.0449/+0.1125, 7/7). The body co-adapted to the
    branch, and without it the hybrid falls below IMG.
  - Donor tokens: own − donor +0.0127 [+0.0003, +0.0315] (+0.0095/+0.0158, 6/7). The trained model uses some
    frame-specific token content.
  - Yet HYB-wf, trained on donor tokens throughout, reaches the same level.
- **Inference cost.** IMG 0.63 ms/frame; HYB 1.17 ms/frame (head 0.66 + block-2 extraction 0.50, all 12 blocks as
  implemented). Analytic: 3.69 vs 9.97 GMAC (5.35 with a 3-block encoder).
- **3C-M (h0, e050, clean IR-AP, anchors).** IMG 0.331; M-b2 0.221; M-pe-na 0.114; M-pe 0.111; M-rp 0.092; M-b11
  0.062.
  - Random vs learned patch embedding: M-rp − M-pe −0.0192 [−0.0327, −0.0051]. The pretrained projection exposes
    slightly more.
  - Normalization confound: M-pe − M-pe-na −0.0030 [−0.0056, +0.0001], negligible.
  - Depth: block 2 > patch embedding by +0.110 [+0.069, +0.157] (7/7); block 11 is worst (M-b2 − M-b11 +0.159,
    7/7).
  - Every probe is far below IMG, and at 4 mrad all are 0.064–0.080 against IMG 0.278. 4 mrad content margins ≤ 0.
  - Half-patch (8, 8) shift: IMG −0.0000 [−0.0020, +0.0017]; every token probe loses IR-AP (M-pe −0.040, M-pe-na
    −0.037, M-b2 −0.032 [−0.060, −0.001], M-rp −0.018, M-b11 −0.012). The token readouts are tied to the 16 px grid.
  - Reading: the tested linear token probes do not readily extract sub-patch localization, least of all at 4 mrad.
    This is not proof the information is absent.
- **Archived SSL seed similarity (context for 3C-2 only).**
  - Parameters: s0 and s1 differ by 0.43 (physical) and 0.42 (Poisson) of the mean adaptation.
  - Tokens are almost identical between seeds: block-2 normalized difference 0.0034–0.0037 (cosine 1.0000), against
    0.26 between either seed and the original; block 11 0.045 vs 0.45.
  - A 3C-2 seed pair would therefore say little about SSL run-to-run variation.
- **Caveats.**
  - Supervised heads on the frozen original encoder.
  - Two head seeds, and they disagree on Delta_wf. The intervals are conditional on these seeds.
  - The seven development families also informed Stages 2–3B; the gain is heterogeneous across them.
  - One dose; potential-derived I_ref.
  - HYB-wf keeps geometry-level priors, so Delta_wf isolates frame-specific information only.
  - One random basis for HYB-rp.
  - An interval containing zero is never equivalence.

### Implication for the 3C-2 decision (Iman decides; Option A, human gate)

- **What the amendment prescribes.** Section 7: INCONCLUSIVE leads only to the smallest discriminating follow-up or
  a stop, decided by Iman. It does not authorize 3C-2.
- **What the evidence shows.** Frame-specific value of frozen original DINO is not established:
  - the wrong-frame control matches HYB-orig;
  - the gain over IMG rests on 3 of 7 families;
  - the weak-peak guard fails clearly.

  3C-2 would compare SSL encoders inside a hybrid that has not shown this value, with seed pairs that are nearly one
  representation.
- **Why a small follow-up cannot settle it.** The interval width comes from family heterogeneity (−0.038 to
  +0.088). More head seeds cannot narrow it; only more independent families could, and those are reserved for Stage 5.
- **Agent's recommendation.** Stop the hybrid line here and do not run 3C-2. Any follow-up suggested by these
  results (for example own- vs wrong-frame at 4 mrad, or a longer budget) would need a new registered protocol and
  approval.

### Record (AMDL handoff fields)

| Field | Revision | Scope | Outcome | Evidence |
|---|---|---|---|---|
| Implementation | working tree on `aed7cd2` (uncommitted, now staged); `stage03c.py` `27e3b690…`, `fixtures03c.py` `b48514a7…`, `hybrid.py` `acfb3206…`, config `c630ea63…`, freeze r2 `1869d1b9…` | Stage 3C-1 + 3C-M with the bounded diagnostics (amendment V3.5, freeze r2), after the two repairs | done | Stage 3C-1 implementation section |
| Static validation | same | ruff, 96 tests, 50 Stage 3C fixtures before the job; 196/196 fixtures inside the job | PASS | `verified_job63426720/fixtures.csv`; "Job 63407028" subsection |
| Runtime testing | same, run by Iman as job 63426720 | full GPU job: fixtures, pins, inputs, parity, 13 fits, replay, predictions, diagnostics, scoring, summary, notebook replay, independent checker, seal | PASS: production 12/12, independent 32/32, agent 11/11, 2,281/2,281 digests; bitwise equal to 63407028 | `reports/v3/stage_03c/verified_job63426720/` |
| Scientific validation | same | D at e050 (primary) and e020 (diagnostic) re-applied by hand; 4 mrad recovery; telemetry, reliance, cost, 3C-M, seed similarity | done: **INCONCLUSIVE** (e050), NO_MEANINGFUL_GAIN (e020); 4 mrad recovery not supported; frame-specific value not established | `verified_job63426720/agent_checks/decision.json`; this section |
| PI approval | amendment V3.5 (`3765b70a…`) | 3C-1 + 3C-M approved and run; 3C-2, Stages 4–5, SSL and the holdout not authorized | 3C-2 or an alternative: **pending** Iman's decision | `prompts/V3_5_Stage_3C1_Hybrid_IMG_DINO_Mechanism_Approved_Amendment.md` |

**Decision at the end of the V3.5 verification session (historical).** Iman was offered three options.

1. stop the hybrid investigation (the agent's recommendation) and name the next research direction to plan;
2. approve a specific smallest discriminating follow-up, to be written as a new registered protocol (freeze r3)
   before any job;
3. request 3C-2 anyway, through an explicit amendment.

## V3.6 follow-up after the verified hybrid study

The V3.6 session index directed the agent to summarize the existing evidence and prepare one bounded diagnostic proposal. The analysis would reuse saved predictions without retraining. It cannot change the registered 3B or 3C-1 decisions. See the [replay verification handoff](prompts/v3_stage03c_replay_verify_session_prompt.md) only after a separately approved replay returns a job ID.

| Field | Revision | Scope | Outcome | Evidence |
|---|---|---|---|---|
| Implementation | `8579986` + uncommitted `proposal_r3/` | Written r3 design, matrix, sources and source-linked SSL decision record. No r3 code, freeze or launcher | done (proposal only) | `reports/v3/stage_03c/proposal_r3/PROPOSAL.md`, `DECISION.md` |
| Static validation | same | Metadata inventory of the 44 partitions and shared inputs. It covers manifest digests and membership, parquet footers, small-JSON re-hash and the family-weights pin. It rebuilds the V3.6 table from 52 `metrics.json` and the proposal's bin totals. Ruff on both scripts | **PASS** 445/445; bulk-file hashes, joins, parity and fixtures **unrun** (job steps) | `proposal_r3/inventory.json` |
| Runtime testing | — | No replay job | **unrun** | — |
| Scientific validation | 3B job 63389149, 3C-1 job 63426720 | SSL question answered from existing evidence: NO_MEANINGFUL_GAIN (H1/e020 +0.0021 [−0.0016, +0.0043] < +0.010); hybrid INCONCLUSIVE. Matched-cap weak recall and the weak-miss anatomy are unmeasured | existing verified conclusions retained; replay diagnostics **pending** | `proposal_r3/DECISION.md` |
| PI approval | V3.6 (`a43b8a9c…`) | Design handoff only; r3 implementation, freeze and execution not approved | **pending** Iman's decision (approve, amend or skip) | `prompts/README.md`, `proposal_r3/PROPOSAL.md` Section 10 |

**Next authorized action (historical; Iman approved r3 with amendments on 2026-12-18, see the next section):** Iman
reviews proposal r3. If approved, the next session writes `freeze_r3/` before any new outcome is seen, implements the
CPU replay, runs only local static checks and tiny fixtures, and hands over one `sbatch` command. If skipped, close
the SSL question on the existing evidence and keep IMG.

## Stage 3C replay r3 implementation (protocol 3C-R3, 2026-12-18; verified, see the next section)

### Scope

- **Approval (Iman, 2026-12-18).** "I approve the proposed r3 replay with the following refinements." It authorizes:
  - 650 FP/frame primary, all 44 partitions;
  - secondary budgets 25, 50, 100 and 850, with complete recall-versus-FP curves;
  - at every budget: overall, intensity-weighted, strongest-10% and weakest-quarter recall, precision, and
    localization with matched coverage;
  - generation, ranking and competing misses kept separate;
  - an explicit answer on physical SSL at practical FP rates, with the registered conclusions preserved;
  - a **one-time** exception for CPU account `m5483` with QoS `shared`, Iris checked first, and no automatic switch to
    the GPU account;
  - freeze before scoring, implementation, lightweight checks and the exact submission command;
  - after verification: close the DINO investigation and recommend exactly one direction.

  It excludes new SSL training, 3C-2, and independent validation or testing. Iman submits the job.
- **Freeze r3** (`reports/v3/stage_03c/freeze_r3/`, sealed before any replay code or outcome) records these as
  amendments A1–A8 and controls the run. Nothing in it is trained, inferred or simulated. Only saved predictions of
  the verified 3A, 3B and 3C snapshots and the 1A references are read, and they are never modified.
- **Iris (2026-12-18 22:18 UTC):** `m5483` 0.0 of 100.0 node-h charged; `m5483_g` 7.1 of 100.0.

### Method (one CPU allocation, resumable, receipts bound to the plan fingerprint)

`python -m dinoexplora_pilot.v3 replay --run-id job_<id>` (`replay03c.replay`):

1. **Fixtures** (13: the nine verification-prompt cases, three property tests, one guard) before any data is read.
2. **Pins:**
   - the freeze r3 seal and configuration equal to the frozen rules;
   - the 1A, 3A, 3B and 3C manifest digests;
   - `family_weights.npz` and its 1A provenance entry;
   - both `decision_inputs.json`.
3. **Partitions:** 44 partitions in 16 single-threaded workers, one receipt each. Each worker:
   - re-hashes every consumed file against its manifest;
   - checks the frozen counts (frames, events, references, primary at 0.5);
   - runs historical parity: joins, greedy and op rematch, metrics at all 2,001 rows, strata;
   - records reference outcomes (s_found, s_near, distances, weak and strong flags);
   - evaluates the seven rules at 2,008 rows (point row, 2,000 draws, 7 single-family rows) by bisection on whole
     score groups;
   - draws the complete curves at the point row.
4. **Summary:**
   - decision parity against the 3B and 3C `decision_inputs.json`;
   - contrasts A1–A3 and B1–B3 at every rule, with rate matching and matched-coverage localization;
   - point-row transitions, family effects and angles;
   - Panel A and Panel B readings, the Section 5.3 recommendation, and `REPORT.md`, with the scientific decision
     PENDING.
5. **Downstream:** notebook Section 6D in replay mode, the independent checker (`python -I`, no production imports,
   dense cumulative reconstruction, its own matcher), then the seal.

### Files (new or changed for the replay)

- New:
  - `src/dinoexplora_pilot/v3/replay03c.py`;
  - `src/dinoexplora_pilot/v3/fixtures03c_replay.py`;
  - `verification/v3_check_stage03c_replay.py`;
  - `tests/test_v3_stage03c_replay.py`;
  - `slurm/v3_stage03c_replay.sbatch`;
  - the empty output root `reports/v3/stage_03c_replay/`.
- Changed:
  - `__main__.py`: the `replay` action;
  - `report.py`: appended the `*_3cr` loaders and four figures (curves, contrasts, categories, families);
  - `configs/pilot_v3.yaml`: the `stage03c_replay` section, which equals the frozen rules;
  - the master notebook: stage-table row, `V3_REPORT_DIR_3CR`, and Section 6D (9 cells before Section 7).

### Agent checks (login node, CPU only, `CUDA_VISIBLE_DEVICES=`; no allocation used)

- Ruff `check` on all new and changed Python: PASS. The new files are not `ruff format`-formatted, like the existing
  V3 modules.
- Fixtures: 13/13 PASS.
- Real inputs, without scoring: pins, shared inputs and the manifests of all 44 × 5 partition files: PASS (17 s).
  Configuration equals the freeze.
- Synthetic end to end (`tests/test_v3_stage03c_replay.py`, 4 tests in 101 s). It uses a fake project that mirrors
  the frozen matrix, scored by the production scorer:
  - fixtures and settings;
  - parity and rules: END equals final recall at every row; caps are monotone; B25 binds;
  - `_execute` (8/8 checks), identical resume, and the independent checker (29/29);
  - a negative test: B650 weak recall + 1e-6 makes the checker fail on dense reconstruction, while the receipts still
    pass.
- **CPU node imports.** The replay imports py4DSTEM, which loads cupy, numba and torch. CuPy 14 and the other
  libraries only `dlopen` `libcuda` (no `NEEDED` entry). In a private user and mount namespace with every `libcuda`
  masked, as on a driverless CPU node, the whole stack imports (`torch.cuda.is_available()` False) and the four tests
  pass (116 s).
- `bash -n` on the launcher: PASS. Every sealed input job folder exists.
- **Not run by the agent:** the replay on real data, notebook execution on real output, and the independent checker on
  real output.

### Launch command (historical: both runs done; do not resubmit)

```bash
cd /pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
sbatch slurm/v3_stage03c_replay.sbatch            # done: job 63454506 (FAILED, checker bug; attempt log)
sbatch slurm/v3_stage03c_replay.sbatch 63454506   # done: job 63459764, resume; sealed job_63454506/ (verified)
```

- **Resume:** reused the 44 receipts, re-ran the summary, notebook and fixed checker, and sealed `job_63454506/` in 3 min 58 s (≈ 0.009 CPU node-h).

- **Request:** `-A m5483 -C cpu -q shared`, 1 task, 32 CPUs (16 physical cores), `--mem=62464M`, 2 h. No GPU.
- **Charge:** 1/8 node × wall time, ≈0.06–0.13 CPU node-h expected, at most 0.25.
- **Output:** `reports/v3/stage_03c_replay/job_<id>/`, sealed read-only with `SHA256SUMS` on success; Slurm log
  `reports/v3/stage_03c_replay/v3-stage03c-replay_<id>.out`.

### Record (AMDL handoff fields; implementation session, historical — superseded by the verified record below)

| Field | Revision | Scope | Outcome | Evidence |
|---|---|---|---|---|
| Implementation | `8579986` + uncommitted working tree (digests in Identities); freeze r3 `6d9713d3…` | Protocol 3C-R3, amendments A1–A8 | done | Files and Method above; `reports/v3/stage_03c/freeze_r3/DESIGN.md` |
| Static validation | same | ruff; 13 fixtures; pins, shared inputs and 220 partition-file manifests on the real snapshots; configuration equals the freeze; `bash -n` | PASS | Agent checks above |
| Runtime testing | same; checker `a8fe6d18…` after the repair | Synthetic: 4 tests (end to end, resume, independent checker, negative test), also with `libcuda` masked. Real data: job 63454506 | synthetic PASS. Job 63454506 **FAILED** in one checker audit (checker bug, fixed; replay, production 8/8 and the notebook passed). Resume **pending** | `reports/v3/stage_03c_replay/job_63454506/`; attempt log |
| Scientific validation | — | Panel A at B650, Panel B at B25/50/100, error anatomy, the Section 5.3 recommendation | **pending**: outputs exist but are unverified and not interpreted until the checker passes | — |
| PI approval | Iman, 2026-12-18 (approval message quoted in freeze r3 Section 0) | r3 replay with A1–A8; one-time `m5483` shared exception for this replay only; no SSL training, 3C-2, independent validation or testing | approved for implementation and Iman's own submission; closing recommendation **pending** verification | `freeze_r3/DESIGN.md` Sections 0–1 |

**Next authorized action (historical; done 2026-12-18):** Iman resumed with `sbatch slurm/v3_stage03c_replay.sbatch
63454506` (job 63459764). The verification session follows.

## Stage 3C replay r3 verified result (job 63454506, sealed by resume 63459764)

Verified 2026-12-18 by the agent following
[the replay verification handoff](prompts/v3_stage03c_replay_verify_session_prompt.md). Evidence:
`reports/v3/stage_03c_replay/verified_job63454506/` (decision record `agent_checks/decision.json`).

### Verification

- **Identity.** The resumed Slurm ID 63459764 maps to the original run folder `job_63454506/`. Exit statuses: 1 for
  the first run (checker only) and 0 for the resume. The resume reused 44 receipts. Its plan, the 43 production code
  digests and the configuration (`92dbe815…`) equal the live tree. The 1A/3A/3B/3C snapshot seals, freeze r3
  (`6d9713d3…`) and `family_weights.npz` equal the plan pins. 231 consumed files were re-hashed against their manifests
  (1.18 GB).
- **Checks:**
  - production 8/8 and fixtures 13/13 (the nine prompt cases, three property tests, one guard);
  - independent checker 31/31 in the allocation (`python -I`, no production imports): dense cumulative
    reconstruction of every rule at all 2,008 rows, its own greedy rematch on a frame sample across both panels and
    every angle, seed and condition, the explicit B650 audit (point row, an omit+repeat draw, a single-family row), and
    full-precision 3B/3C decision inputs;
  - agent 20/20 (`agent_checks.csv`).
- **Agent checks (independent route, CPU, 23 s on the login node):**
  - dense brute-force caps on four partitions (A:IMG:h0 and A:HYB-orig:h0 astig_D; B:original and B:physical:s0
    defocus_p_B), at the point row, draw 1 (omits and repeats families) and the single-family row 2001, for all five
    caps. Cutoff, threshold, next rate, exhaustion, counts, recall strata and 4 mrad values equal `rules.npz` exactly.
    No tie is split, and the next group exceeds B;
  - `s_found`, `s_near` and `n_near` recomputed from coordinates (inclusive 2 px) equal `reference_outcomes`;
  - category fractions at B650, R050, END and B25 are exact, with 0 competing exceptions;
  - transitions (A1 B650, B1 B25) are exact. One example of each weak category and of each transition direction is in
    `examples.csv`;
  - 13 composite contrasts rebuilt from the per-partition tables (max |diff| 0);
  - rate matching, the Section 5.1–5.3 readings re-applied by hand, and decision parity against the registered files
    (max |diff| 0);
  - the executed notebook equals the live sources (73 cells, 0 errors).
- **Matchers at 0.5.** The R050 rule uses the greedy matcher. It recovers the same weakest-quarter references as the
  registered op-0.5 matcher in 43/44 partitions. The exception is HYB-wf h1 defocus_p_B, where greedy is lower by
  ≤ 2.2e-4; it is outside A1. A1 at R050 therefore equals the registered guard exactly. The B650 − R050 change
  compares the same matcher on both sides.
- **No GPU, training, inference, simulation, checkpoint access or reserved data.** CPU `m5483` shared; 34 CPUs billed
  (17 cores, not the 16 in the freeze); 5:53 + 3:58 ≈ 0.022 CPU node-h against the 0.06–0.13 estimate. Replay step
  MaxRSS 21 GB (≤ 28 GB estimate).
- **Deviations from the freeze or proposal.**
  - Design and readings: none.
  - Engineering: the checker's B650 audit read the internal `threshold` key instead of the frozen reported `cutoff`.
    It was repaired between runs; the checker is not in the plan fingerprint (attempt log).
  - Cosmetic: overlapping x tick labels in two panels of `3cr_families.png`.

### Result (descriptive; development families; the registered conclusions are unchanged)

**Panel A: the hybrid at a common false-positive burden** (physical composite, h0/h1 means)

| Rule | FP/frame IMG / HYB-orig / HYB-wf | Weak recall IMG / HYB-orig / HYB-wf | HYB-orig − IMG weak recall | HYB-orig − HYB-wf weak recall |
|---|---|---|---|---|
| R050 (registered cutoff, same matcher) | 874.7 / 659.4 / 746.2 | 0.257 / 0.197 / 0.221 | −0.0598 [−0.0823, −0.0451] 0/7 | −0.0236 [−0.0385, −0.0123] 0/7 |
| **B650** (primary) | 650 / 650 / 650 | 0.201 / 0.195 / 0.195 | **−0.0064 [−0.0208, +0.0137]** 1/7 | −0.0004 [−0.0138, +0.0131] 3/7 |
| END | 1,375 / 1,262 / 1,277 | 0.375 / 0.352 / 0.355 | −0.0234 [−0.0461, +0.0055] 1/7 | −0.0036 [−0.0186, +0.0136] 2/7 |

- **Reading: LOSS_BOUNDED_WITHIN_0.03** (L > −0.03; not equivalence). The paired change B650 − R050 is +0.0534
  [+0.0369, +0.0722] (7/7 families), so 89% of the registered 0.5 gap reflects the hybrid emitting fewer detections.
  Every cell was rate-matched at the point row and in 100% of draws; no list was exhausted.
- **The hybrid's remaining weak loss at B650 is coverage.** HYB-orig has more generation misses, +0.0234 [−0.0055,
  +0.0461] (6/7), and fewer ranking misses, −0.0170 [−0.0309, −0.0034]. At 4 mrad (pooled cutoff) weak recall is
  −0.0206 [−0.0375, +0.0042], with generation +0.0379 [+0.0132, +0.0578] (6/7). At B25–B100 the weak-recall gap is
  −0.007 to −0.010, with intervals below 0, while weak recall itself is only 0.02–0.06 there.
- **Strong peaks (diagnostic, ungated).** At B650, HYB-orig − IMG strongest-10% recall is +0.0580 [+0.0113, +0.1041]
  (6/7) and intensity-weighted +0.0282 [+0.0003, +0.0603]. The trained wrong-frame control matches it: HYB-orig −
  HYB-wf strongest-10% is −0.0141 [−0.0457, +0.0222], and HYB-wf − IMG is +0.0722 [+0.0327, +0.0965]. The gain is
  therefore not frame-specific DINO information, consistent with the registered r2 verdict (INCONCLUSIVE). MAE at
  matched coverage differs by +0.004 px [−0.036, +0.031].

**Panel B: does physical SSL improve detection at practical FP rates?** (H1/e020, five archived encoders)

| Budget | Physical − original, intensity-weighted recall | Seeds | Reading | Poisson − original | Physical − Poisson (supported?) |
|---|---|---|---|---|---|
| B25 | −0.0020 [−0.0038, −0.0000] 2/7 | −0.0019, −0.0021 | NO_PRACTICAL_GAIN | −0.0016 [−0.0030, +0.0001] | −0.0005 [−0.0010, +0.0002] (no) |
| B50 | −0.0021 [−0.0048, −0.0002] 1/7 | −0.0020, −0.0021 | NO_PRACTICAL_GAIN | −0.0015 [−0.0041, +0.0002] | −0.0006 [−0.0010, −0.0001] (no) |
| B100 | −0.0019 [−0.0049, +0.0003] 3/7 | −0.0018, −0.0021 | NO_PRACTICAL_GAIN | −0.0018 [−0.0046, +0.0003] | −0.0001 [−0.0005, +0.0003] (no) |

- **Answer: NO.** Every upper bound lies at least 0.029 below the +0.03 planning value. Both SSL recipes behave alike.
  Count recall (+0.0013 to +0.0015) and precision (+0.0035 to +0.0068) rise by tenths of a percentage point, while
  strongest-10% recall falls by 0.001–0.005. The registered 3B NO_MEANINGFUL_GAIN (H1/e020 IR-AP +0.0021 [−0.0016,
  +0.0043] < +0.010) stands.

**Error anatomy and the closing recommendation (freeze r3 Section 5.3).**

- IMG's weakest-quarter misses at B650 (composite, h0/h1 mean) are **generation 0.782**, ranking 0.218 and competing
  0.00001. Generation is the largest category in 7/7 families. This gives step (a): the **matched-probe input
  comparison** (alternatives §2).
- Context: the generation share is 0.64–0.67 at B25–B100 and 0.72 at 4 mrad. At the end of the list, 62.5% of IMG's
  weak references still have no candidate within 2 px.
- **Error the intervention would address:** weak references with no candidate anywhere in IMG's complete list. The
  hypothesis is that a matched-probe correlation channel adds information that lets the decoder propose them.
- **What would stop it** (to be locked in a proposal before any fit):
  - no reliable probe at the intended inference site;
  - matched and fixed responses indistinguishable, or varying only with angle; that would be angle conditioning, not
    probe matching;
  - matched − IMG complete-list weak coverage and ranked accuracy not improved without an uncontrolled rise in false
    calls;
  - matched no better than the fixed probe. Then credit generic filtering, not probe choice.
- **Status.** The recommendation is the rule's output, not a decision. IMG remains the working detector and original
  DINO the scientific reference. The hybrid is not pursued.

**Limitations.**

- Seven development families that also informed Stages 2–3C; two seeds per arm.
- Simulated data at one dose (3.78e6 e⁻); no independent or experimental confirmation; reserved data untouched.
- Strata use the A7 reference-strength proxy.
- Caps use development labels and are not deployable thresholds.
- Per-angle values use the pooled cutoff and are not separately rate-matched.
- "Generation failure" is relative to the saved decoder's post-NMS list. It does not show that a peak is physically
  invisible.
- Recalled weak A7 peaks are not evidence of diffuse-order recovery.

### Record (AMDL handoff fields)

| Field | Revision | Scope | Outcome | Evidence |
|---|---|---|---|---|
| Implementation | `8579986` + uncommitted working tree (Identities); freeze r3 `6d9713d3…`; checker `a8fe6d18…` | Protocol 3C-R3, amendments A1–A8 | done | Stage 3C replay r3 implementation section; `freeze_r3/DESIGN.md` |
| Static validation | same | ruff, 13 fixtures, 4 synthetic tests, pins and manifests on real snapshots (before the job); fixtures 13/13 inside the job | PASS | implementation section; `verified_job63454506/fixtures.csv` |
| Runtime testing | same; jobs 63454506 and 63459764 (resume), run by Iman | Replay of 44 partitions, summary, notebook Section 6D, independent checker, seal | PASS after the resume: production 8/8, independent 31/31, agent 20/20, 303/303 job digests; the first run's checker failure is kept as evidence | `reports/v3/stage_03c_replay/verified_job63454506/`; attempt log |
| Scientific validation | same | Readings by freeze r3 Sections 5.1–5.3, re-applied by hand to rebuilt composites; error anatomy rebuilt from coordinates | done: Panel A **LOSS_BOUNDED_WITHIN_0.03**; Panel B **NO** (NO_PRACTICAL_GAIN at B25/B50/B100); recommendation step (a), matched-probe input comparison. Registered 3B and 3C-1 conclusions unchanged | `verified_job63454506/agent_checks/decision.json`; this section |
| PI approval | Iman, 2026-12-18 (freeze r3 Section 0) | r3 replay and its closing recommendation only; no SSL training, 3C-2, Stage 4–5, independent validation or testing | replay approved and complete; the recommended next direction is **pending** Iman's decision | `freeze_r3/DESIGN.md` Sections 0–1 |

**Decision at replay close (historical, superseded by V3.7 below).** Iman decides on the closing recommendation. Option 1 is a registered, costed proposal for
the matched-probe input comparison: design only, written against alternatives §2 and §4, with no job. Option 2 is
to retain IMG and stop. The DINO investigation is closed either way. No experiment, training or allocation is
authorized until Iman decides.

## Stage 3D proposal requested (V3.7, 2026-12-18)

Prepare the [probe input comparison](prompts/V3_7_Probe_Conditioned_IMG_Design.md) under `reports/v3/stage_03d/proposal_r1/`. This is a new design, separate from the sealed 3C replay. Its first question is whether the saved probe contributes anything beyond the effective convergence angle. A fixed 2 mrad template tests generic filtering. A template based on angle alone controls for disk size. If the actual probe is redundant at fixed angle, drop the exposure-specific claim and retain the angle comparison when feasible. If training tensors are identical, plan one fit per seed with paired evaluation inputs.

The replay's recommendation, checks and registered conclusions above are unchanged. The new prompt governs future proposals only. Record the design, input provenance, outstanding checks, paired comparisons and cost before requesting a decision. No results exist for Stage 3D.

## Stage 3D proposal r1 (design only, 2026-12-18)

[PROPOSAL.md](reports/v3/stage_03d/proposal_r1/PROPOSAL.md) · [matrix.json](reports/v3/stage_03d/proposal_r1/matrix.json) · [sources.json](reports/v3/stage_03d/proposal_r1/sources.json) · [inventory.json](reports/v3/stage_03d/proposal_r1/inventory.json)

**Question.** Can a probe-correlation third input channel help IMG find more true centers at the same false-positive
burden, and how much probe information does it need? Only channel 3 changes: Z = asinh(C/s)/a, where C is
`hybrid_response(M, P)` on the same linear frame M. The arms are IMG-Fixed (2 mrad template), IMG-Angle (training-split
template at the calibrated effective angle) and IMG-Matched (the view's own `dataProbe`).

**Metadata checked now** (inventory, no arrays):
- The 1,575 IMG training frames have one aberration-free probe per angle, so Matched and Angle training tensors are
  identical by construction.
- Development probe sums equal the training templates at the same effective angle. The differences are 0.0 for
  nominal and `alpha105_E` views and ≤ 3.8e-7 for defocus and astigmatism, which are phase-only and cannot change the
  vacuum intensity.
- The angle changes the disk radius by 2× (1 and 4 mrad versus the 2 mrad template) and by 5% for `alpha105_E`.
- Expected branch **B1**: the matched-probe claim is omitted, and the primary contrast is IMG-Angle − IMG.
- A label-free audit with locked tolerances (τ_round 1e-5, τ_info 1e-2) runs first in an approved job and seals the
  branch before any fit.
- Training (1,575 frames) and evaluation (6 conditions × 525 frames, 7 families) generators differ. A positive
  control on aberration-free views guards against a generator mismatch.

**Smallest informative experiment.** Four new fits (IMG-Fixed and IMG-Angle at h0/h1), with IMG h0/h1 reused after
parity tests R1–R4. The fallback refits IMG for +0.35–0.4 A100-h. The other options are 2 fits (Angle-only screen,
or B4, 0.9–1.35 A100-h) and 6 fits (B3, not applicable with the locked training set).

**Rules.**
- The ADVANCE criteria are the V3.7 rules plus a strongest-tenth guard and a MAE guard (+0.05 px) at B50.
- The +0.03 intensity-weighted recall gain is proposed as a label, not a requirement.
- B50 is a new budget, subject to review.

### Identities

- git `500f6ac` (HEAD = origin/main at proposal time). Uncommitted: `reports/v3/stage_03d/` (new) and this status
  edit; the status file was `7df20597…` before the edit.
- `PROPOSAL.md` `baf5a50e…`; `matrix.json` `30a45040…`; `sources.json` `642e4a2b…`; `inventory.json` `9af83305…`;
  `build_proposal_3d_r1.py` `2110748d…`. Regenerating the JSON records changes their `written` timestamp, and with it
  their digests.
- Governing: V3.7 prompt `2944608c…`, `configs/pilot_v3.yaml` `92dbe815…`. Snapshot pins: 1A `bbaa7ee6…`,
  3A `ad3e837a…`, 3C `54f8595a…`, replay `13e1e75e…`, freeze r3 `6d9713d3…`.

### Handoff fields

| Field | Revision | Scope | Outcome | Evidence |
|---|---|---|---|---|
| Implementation | `500f6ac` + uncommitted `reports/v3/stage_03d/proposal_r1/` | Proposal only: PROPOSAL.md, matrix.json, sources.json, metadata inventory and its builder. No experiment code, freeze, fixture or launcher | done (proposal); experiment **not implemented** | `reports/v3/stage_03d/proposal_r1/` |
| Static validation | same | Metadata inventory on the login node (`CUDA_VISIBLE_DEVICES=`, about 8 s; V1 manifest filtered to train/validation; no HDF5 array, checkpoint or prediction read); ruff on the builder; matrix consistency M-01; proposal cross-read against matrix.json | PASS: 28 PASS, 0 FAIL, 3 INFO (G-02 working tree, D-14 generator provenance, D-15 per-specimen φ12); ruff clean | `inventory.json`; PROPOSAL.md §15 |
| Runtime testing | — | Audit A1–A8, fixtures F1–F6, IMG parity R1–R4, fits, scoring, independent checker V1–V8, latency | **unrun** (requires approval of a later job) | — |
| Scientific validation | — | Primary IMG-Angle − IMG (expected B1) and secondaries | **none**: no Stage 3D result exists | — |
| PI approval | — | Proposal r1 design, and decisions 1–6 in PROPOSAL.md §1 | **decided** by the V3.8 amendments (Iman, 2026-12-18) | `prompts/V3_8_Stage_3D_Implementation.md` |

**Next authorized action (proposal r1, historical):** Iman reviewed proposal r1; the V3.8 amendments approved freezing
and implementing it for review only. See the next section.

## Stage 3D freeze r1 and implementation (V3.8, protocol 3D-F1, 2026-12-18; run as job 63479229 and verified, see the next section)

Iman approved the V3.8 amendments on 2026-12-18 for **freezing and implementation only**. Running the job needs a
separate approval. No real-data array, checkpoint, simulation, training, inference, rescoring, GPU work, allocation
or submission happened in this session.

**Question.** Can IMG find more weak Bragg centers at a comparable false-positive burden when channel 3 carries a
probe correlation? The design separates three sources: a fixed filter (IMG-Fixed, 2.00 mrad template), the
effective convergence angle (IMG-Angle, template at α_eff, known in simulation) and the actual vacuum probe
(IMG-Matched, B2 only, an inference-time swap on IMG-Angle weights). D-cal applies the nominal-angle template on
`alpha105_E` (1.05/2.10/4.20 mrad) to test kernel sensitivity only. Everything else of IMG is unchanged.

### Freeze r1 (sealed before any experiment code)

`reports/v3/stage_03d/freeze_r1/` (read-only). `SHA256SUMS` sha256
`8b782d70d56f1255ea5c6c08e995455596086bec72e231fd72605d048a86fd2b`: `DESIGN.md` `42f5e4cd…`, `AMENDMENTS.md`
`c011a896…`, `matrix.json` `1a664900…`, `decision_rules.json` `7a98ce32…`, `receipt_schema.json` `1731c287…`,
`sources.json` `21ff814d…`. Generator `verification/v3_stage03d_freeze_r1.py` `63a45632…` (its digest is inside
`sources.json`). The freeze records the six V3.8 decisions, the corrected R1 (order digest from the verified 3A/3C
`inputs.json`; initial state and e050 batch order against each head's `fit.json`), the original keyed count draw
(dose `3776776.235382502`, seed `20261209`, the view's own probe sum), branches B0–B4 (B3 disabled; B4 rows added),
counts B1 38, B2 50, B4 24, B0/B3 0, alias rules, the three conclusions and the receipt schema. Proposal r1 is
unchanged (equal to `b0574c4`). The V3.8 prompt is pinned at `97230829…` (= its blob at `c936576`).

**Proposal builder.** The original `reports/v3/stage_03d/proposal_r1/build_proposal_3d_r1.py` stays in place
(git-ignored, digest as recorded). A path-correct copy that refuses to write into `proposal_r1/` is
`verification/v3_build_proposal_3d_r1.py` `77f2ee88…`. Rebuilt into the scratchpad: 27 PASS, 1 FAIL (G-01, HEAD
moved since the proposal, expected), 3 INFO. No historical evidence was regenerated.

### Method of the future job (one allocation; resumable steps bound to the plan fingerprint)

0. Pins: freeze r1, prompt, configuration = frozen rules, 1A/3A/3C/replay r3/freeze r3 snapshots, probe frame
   table, challenge, family resamples, reused IMG records. 1. Fixtures (3D, replay r3 and Stage 1 metrics) before
   any data. 2. Label-free audit: identity columns and HDF5 probe stacks only; s and a from the 3,150 clean training
   maps first; final float32 channel 3 compared on the same measured frame; classes A1–A10; then the **sealed branch
   receipt** before any target, reference, prediction, checkpoint or fit. B0/B3 stop here with a stop record.
   3. Parity (P1 inputs bitwise; R1 order, initial state and batch order; R4 reused files and one rescoring; R2
   25-update prefix replay of IMG h0/h1; R3 e050 candidates). 4. The branch's fits at IMG's seeds (h0 17/29,
   h1 19/31; 1,250 updates; e050) and the 25-update fit check. 5. Predictions (aliases logged), latency and the
   predetermined figure frames. 6. Unchanged Stage 3A scorer; replay r3's operating analysis at B25/B50/B100/B650,
   R050 and END; coverage ranks; IMG known answers against replay r3. 7. Contrasts, the three conclusions and the
   recommendation; scientific decision PENDING. Then the notebook (replay mode) and the independent checker.

### Files (new or changed, uncommitted)

| Path | Status | sha256 |
|---|---|---|
| `src/dinoexplora_pilot/v3/stage03d.py` | new | `b294da32…` |
| `src/dinoexplora_pilot/v3/fixtures03d.py` | new | `d979f5e5…` |
| `src/dinoexplora_pilot/v3/__main__.py` | changed (`probe` action) | `a179343b…` |
| `src/dinoexplora_pilot/v3/report.py` | changed (`load_job_3d`, five `fig_3d_*`) | `0a0de239…` |
| `configs/pilot_v3.yaml` | changed (`stage03d` section; was `92dbe815…`) | `2e7693cf…` |
| `notebooks/v3/DINOv3_V3_Intensity_Aware_SSL_Assessment.ipynb` | changed (Section 6E, `V3_REPORT_DIR_3D`, 3D row in the cell-0 stage table) | `d2ee9e4a…` |
| `verification/v3_check_stage03d.py` | new (independent checker, V1–V9, branch-aware) | `0fa041aa…` (job 63479229 ran `5221cf5a…`; repaired, see the attempt log) |
| `verification/v3_stage03d_freeze_r1.py` | new (freeze generator) | `63a45632…` |
| `verification/v3_build_proposal_3d_r1.py` | new (path-correct builder copy) | `77f2ee88…` |
| `tests/test_v3_stage03d.py` | new (12 tests after the 63479229 regression test) | `c57c9529…` (was `56856c6e…`) |
| `slurm/v3_stage03d_probe.sbatch` | new | `8c680de8…` |
| `reports/v3/stage_03d/freeze_r1/` | new, sealed | see above |

### Agent checks (login node, CPU only, `CUDA_VISIBLE_DEVICES=`; synthetic inputs only)

- ruff (line length 120): clean on every new or changed Python file.
- `run_stage03d_fixtures(frozen matrix, frozen schema)`: **27/27 PASS** (channel F1–F7, audit classes and receipt,
  branch rules, matrix counts/keys/aliases/locked primary, decision boundaries including *IR-AP passes but weak
  recall deteriorates*, coverage, a 3-update fit loop, synthetic dry runs of every branch and the failure paths).
- `tests/test_v3_stage03d.py`: **11/11 PASS**. Freeze sealed and configuration = frozen rules; plan counts; replay
  settings; the checker's own implementations equal production on synthetic inputs (correlation, transform, count
  draw, keyed order and batch digests, classes, branch rule and aliases over 676 class combinations × 2 integrity
  states, overall/practical labels over 300 random rows, the recommendation map over every label combination,
  seed-paired contrast); checker runs under `python -I`; launcher `bash -n`; all five Section 6E figures render
  from a synthetic job folder.
- V3 regression suite (metrics, 1B, 2A, 2B, 3A, 3B, 3C, replay r3, 3D): **108/108 PASS** (202 s; 7 pre-existing warnings).
- Notebook: JSON valid (nbformat 4.5), every code cell parses, Section 6E at cell 89 before Section 7,
  `%matplotlib inline` unchanged in cell 2; the seven 6E code cells executed on a synthetic job dict (5 figures).
- Checker: imports without `dinoexplora_pilot` (`python -I`); siblings `v3_check_stage03c_replay.py`,
  `v3_check_stage02.py`, `v3_check_stage01.py` load by path.
- `python -m dinoexplora_pilot.v3 --help` lists `probe`. Launcher: `bash -n` passes.

### Resource plan (`m5483_g`, refreshed)

| Branch | Wall time | A100-h | Against r1 |
|---|---|---|---|
| B1 (expected) | 80–110 min (pins/fixtures 3–5, audit 6–10, parity 6–9, 4 fits 34–35, fit check 1, predictions 3–4, scoring 7–12, operating 5–8, notebook + checker 15–25) | 1.35–1.8 | 1.25–1.7 expected: +0.1 at both ends (the audit and the in-allocation notebook and checker) |
| B2 | 90–120 min | 1.5–2.0 | within the 2.25 worst |
| B2 + IMG refit (only for a predeclared reuse limitation) | about 140 min | about 2.4 | **exceeds the 2.25 worst by about 0.15** |
| B4 | 55–75 min | 0.9–1.25 | lower |
| B0/B3 stop | 20–30 min | 0.3–0.4 | lower |

Request: 1 A100-SXM4-40GB (`gpu&hbm40g`), 32 CPUs, `shared` QOS, `--time=03:30:00` (the cap; 3.5 A100-h at most).
Storage 1.5–2.2 GB in the job folder (≤ 4.5 GB with the verified copy). Host memory 12–16 GB (audit peak about
10 GB); GPU ≤ 17 GB. The expired `m5483` CPU exception is not used.

### Launch command (historical: both runs done; do not resubmit)

```bash
cd /pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
sbatch slurm/v3_stage03d_probe.sbatch
```

Resume after a failure: `sbatch slurm/v3_stage03d_probe.sbatch <original_numeric_job_id>`. The job folder is sealed
read-only only when the stage, the notebook and the independent checker all pass.

**Expected evidence** in `reports/v3/stage_03d/job_<id>/`: `plan.json`, `provenance.json`, `fixtures.csv`,
`checks.csv`, `audit/` (`branch_receipt.json`, `frames.parquet`, `responses.parquet`, `kernels.csv`, `zabs.csv`,
`determinism.csv`, `inputs.json`, `library.json`, `samples/`), `stop_record.json` (B0/B3 only), `parity/`, `heads/`,
`fit_check.json`, `candidates/`, `partitions/`, `prediction_audit.csv`, `latency.csv`, `figure_frames.json`,
`figure_inputs.npz`, `operating/`, `coverage/`, `operating_parity.csv`, `known_answers.csv`, `scores.csv`,
`operating.csv`, `contrasts.csv`, `rate_match.csv`, `localization.csv`, `coverage.csv`, `transitions.csv`,
`curves.csv`, `family_effects.csv`, `decision_inputs.json`, `decision.json`, `stage.json`, `REPORT.md`,
`resources.json`, `receipts/`, `figures/3d_{audit,curves,contrasts,crops,transitions}.png`, the executed notebook,
`independent_check/` and `SHA256SUMS`.

### Unresolved assumptions (to watch in the run)

1. **B3 trigger.** B3 fires if the training Matched and Angle channels are not bitwise identical. Metadata says the
   training probes equal the angle templates; this is untested on arrays.
2. **A9 geometry at 1 mrad.** The r50 tolerance against α/(λ dq) ≈ 2.54 px is verified on synthetic disks only; a
   real-probe miss would stop the run as B0.
3. **Joins.** The V1 manifest ↔ probe frame table ↔ 1A frame tables join is untested on real rows.
4. **P1 parity** relies on the batched `features.model_inputs` path matching 3A's preprocessing bitwise.
5. **A5 swap partner** is the first frame of the next specimen at the same nominal angle (cyclic in sorted family
   ID), as frozen.
6. **R2** assumes a replay without the audit reproduces the 3A/3C histories; the 3C run already did this once.
7. Experimental α calibration is unavailable; D-cal measures kernel sensitivity in simulation only.
8. The replay curves pool angles, so the per-angle figure uses the frozen budgets (B25–B650) rather than a full
   curve.

### Handoff fields (implementation session, historical — superseded by the verified record below)

| Field | Revision | Scope | Outcome | Evidence |
|---|---|---|---|---|
| Implementation | `c936576` + uncommitted files above | Freeze r1; stage, fixtures, CLI action, report figures, notebook Section 6E, configuration, independent checker, test, launcher | **done** (not committed) | files above; freeze `8b782d70…` |
| Static validation | same | ruff; notebook parse; `bash -n`; isolated checker import; CLI help | **PASS** | this section |
| Runtime testing | same; checker `0fa041aa…` after the repair | Synthetic: fixtures 27/27, 3D tests 12/12, V3 regression 108/108. Real data: job 63479229 (audit, parity, 4 fits, predictions, scoring, operating analysis, notebook, checker) | Job 63479229 **FAILED** in the independent checker only (two checker bugs, repaired; production 12/12 and the notebook passed). The repaired checker passes 24/24 on the saved evidence locally. Resume **pending** | `reports/v3/stage_03d/job_63479229/`; attempt log |
| Scientific validation | — | Primary IMG-Angle − IMG (receipt B1), the three conclusions | **pending**: production rule outputs exist but are not interpreted until the resumed checker passes and the agent verifies the sealed folder | — |
| PI approval | Iman, 2026-12-18 (V3.8); run submitted by Iman (job 63479229) | Amendments, freeze, implementation and the B1 run | implementation approved and done; run submitted; **resume pending** | `prompts/V3_8_Stage_3D_Implementation.md`; job 63479229 |

**Next authorized action (historical; done 2026-12-19):** Iman resumed with `sbatch slurm/v3_stage03d_probe.sbatch
63479229` (job 63488917). The verification follows.

## Stage 3D verified result (job 63479229, sealed by resume 63488917)

Verified 2026-12-19 by the agent. Evidence: `reports/v3/stage_03d/verified_job63479229/` (decision record
`agent_checks/decision.json`).

### Verification

- **Identity.** The resumed Slurm ID 63488917 maps to the original run folder `job_63479229/`. Exit statuses: 1 for
  the first run (checker only) and 0 for the resume. The resume reused every step. Its 72 receipts carry the plan
  digest (`9317ac49…`), and the 45 production code digests, the configuration (`2e7693cf…`) and git `c936576` equal
  the live tree. Freeze r1 (`8b782d70…`), the 1A/3A/3C/replay r3 snapshots and `family_weights.npz` equal the plan
  pins.
- **Checks:**
  - production 12/12, fixtures 135/135, parity 37/37 (IMG h0/h1 reused without a refit), and the fit check (a
    25-update replay of IMG-Angle h0);
  - independent checker 24/24 in the allocation (`python -I`, no production imports). It derives the branch itself,
    computes channel 3 independently on 448 keyed frames (max |dZ| 1.2e-07), re-matches and re-scores three
    partitions, rebuilds the primary contrast by a separate path, and checks 3,168 known-answer arrays and the labels;
  - agent 16/16 (`agent_checks.csv`) and 728/728 job digests.
- **Agent checks (independent route, CPU, 67 s and 149 MB on the login node; `python -I`, no production import):**
  - audit classes A1–A7 and the branch re-derived by hand from the receipt tables: B1;
  - no family overlap between training (21) and development (7);
  - C1, C2, C3 and D-cal rebuilt from the per-partition rule tables for the 8 decision keys at all 2,008 rows (max
    |diff| 0); rate matching max |dFP| ≤ 0.0019 in every budget cell;
  - common-TP MAE at B50 rebuilt (max |diff| 2.8e-16); candidate ranks recomputed from coordinates for 254,663
    references (0 differ); equal-count coverage rebuilt (|diff| 0); transitions equal;
  - IMG's reused rows equal replay r3 (3,072 arrays bitwise; display values match);
  - each new fit has 1,250 finite updates on IMG's e050 batch order;
  - the three conclusions and the recommendation, re-applied by hand from freeze r1 Section 11, equal production;
  - the executed notebook equals the live sources (80 code cells, 0 errors, 5 figures).
- **Assumptions watched in the run** (implementation section). B3 did not fire: the training Matched and Angle
  channels are bitwise identical (A1-train). The audit passed, so there was no B0 stop. The joins, P1 parity and the
  R2 replay held (parity 37/37). D-cal remains a simulation-only sensitivity test.
- **Resources.** `m5483_g` `gpu_shared`: 1 A100 and 32 CPUs billed for 58:51 + 3:10, ≈ 1.03 A100-h against the
  1.35–1.8 estimate. Four fits of 504–506 s each. Host peak 15.9 GB (12–16 estimated), GPU 13.3 GB (≤ 17); evidence
  1.48 GB.
- **Deviations from the freeze.**
  - Design and readings: none.
  - Engineering: the checker's A8 recomputation and its pool pickling were repaired between the runs (attempt log).
    The checker is not in the plan fingerprint.

### Result (development families; simulated single dose)

**Audit (label-free, sealed before any label, prediction or fit): branch B1.**

- The actual-probe template equals the effective-angle template in every condition (A3 max difference 1.76e-06).
  The fixed 2 mrad template differs from it (A2 p95 1.061), and on `alpha105_E` the nominal template differs from the
  effective-angle one (A7 p95 0.342).
- No matched-probe arm was trained, and no exposure-specific claim is allowed.
- Explanation (physics, not tested separately): the simulated aberrations are phase-only, so the vacuum probe's
  diffraction-plane intensity is the aperture disc whatever the aberration. The redundancy was the expected outcome.

**Primary C1 = IMG-Angle − IMG.** Values are physical composite, h0/h1 means, with 95% family-resampling intervals
and the number of families out of 7 with a positive difference.

| Quantity | IMG | IMG-Angle | IMG-Fixed | C1 Angle − IMG | C2 Fixed − IMG (descriptive) |
|---|---|---|---|---|---|
| IR-AP (frame-balanced, linear, 2 px) | 0.3332 | 0.3148 | 0.3119 | **−0.0184 [−0.0484, +0.0059]**; seeds −0.044 / +0.007; 3/7 | −0.0213 [−0.0665, +0.0185]; seeds +0.014 / −0.056; 3/7 |
| AP (2 px) | | | | −0.0045 [−0.0197, +0.0089] | −0.0103 [−0.0353, +0.0139] |
| B50 intensity-weighted recall | 0.3057 | 0.2956 | 0.2817 | −0.0101 [−0.0361, +0.0177]; 3/7 | −0.0240 [−0.0676, +0.0182]; 2/7 |
| B50 weakest-quarter recall | 0.0426 | 0.0313 | 0.0347 | −0.0112 [−0.0236, −0.0031]; 0/7 | −0.0078 [−0.0137, −0.0034]; 0/7 |
| B50 strongest-tenth recall | 0.3602 | 0.3642 | 0.3406 | +0.0040 [−0.0492, +0.0565] | −0.0197 [−0.1019, +0.0594] |
| B50 MAE (px; arms over own TPs, contrasts on common TPs) | 0.7397 | 0.7991 | 0.8249 | +0.0562 [+0.0136, +0.0785] | +0.0911 [+0.0399, +0.1473] |
| END FP/frame | 1,374.6 | 1,251 | 1,240 | −123 [−150, −100]; 0/7 | −135 [−163, −112]; 0/7 |

- **Overall: NO_MEANINGFUL_GAIN.** The IR-AP upper bound (+0.0059) is below +0.010. Criteria 1–4, 6 and 7 fail.
  Criterion 5 (B50 weak LB > −0.03) and criterion 8 (rate-matched, unexhausted) pass. By condition, IR-AP is −0.0242
  [−0.0525, −0.0004] clean, −0.0197 [−0.0500, +0.0057] nominal counted and −0.0184 physical.
- **Practical: NO_PRACTICAL_GAIN.** B50 decides: its upper bound, +0.0177, is below the +0.03 planning value.
  Sensitivity: B25 −0.0253 [−0.0488, +0.0003] gives NO_PRACTICAL_GAIN. B100 +0.0047 [−0.0212, +0.0332] is
  UNRESOLVED, because its upper bound exceeds +0.03.
- **Weak recovery: NO_WEAK_RECOVERY_SHOWN.**
  - All three parts fail. END geometric coverage −0.0253 [−0.0340, −0.0151]; equal-count coverage at the paired
    minimum +0.0008 [−0.0073, +0.0104]; B50 one-to-one weak recall −0.0112 [−0.0236, −0.0031].
  - The −0.03 safeguard passes, yet IMG's weak recall falls from 0.0426 to 0.0313, about a quarter. This is the case
    V3.8 anticipated.
  - By angle (B50 weak recall, pooled cutoff): 1.05 mrad −0.0137 [−0.0274, −0.0016]; 2.10 mrad −0.0187 [−0.0443,
    −0.0049] (0/7); 4.20 mrad −0.0013 [−0.0023, −0.0001].
- **Recommendation: RETAIN_IMG** (primary not ADVANCE). Gatekeeping applies, so the secondary contrasts are
  descriptive only:
  - C2 is INCONCLUSIVE overall (upper bound +0.0185 ≥ +0.010), NO_PRACTICAL_GAIN at B25, B50 and B100, and
    NO_WEAK_RECOVERY_SHOWN (equal-count coverage −0.0089 [−0.0161, −0.0022]).
  - C3 (Angle − Fixed) IR-AP is +0.0029 [−0.0290, +0.0447], seeds −0.058 / +0.064, so there is no support and no
    angle attribution.
- **D-cal** (nominal − angle template on `alpha105_E`, kernel sensitivity only): IR-AP −0.0027 [−0.0035, −0.0012];
  B50 intensity-weighted recall −0.0031 [−0.0056, −0.0016]; weak +0.0004 [−0.0002, +0.0014]. A mis-set angle costs
  little in simulation.
- **Diagnostics** (descriptive):
  - Transitions, C1 h0 `astig_D` at B50: 7,734 references recovered against 10,982 lost, and in the weakest quarter
    435 against 1,398. `alpha105_E` is similar.
  - The IR-AP seed differences disagree in sign for both C1 and C2.
  - At B650, C1 strongest-tenth recall is +0.0191 [−0.0127, +0.0414] and weak recall −0.0060 [−0.0127, +0.0022].
  - Last-epoch training losses are close to IMG's (Angle h0/h1 1.8112 / 1.7686 against 1.8140 / 1.7702).
  - Batch-1 latency per frame: float64 correlation 3.9 ms (numpy) or 0.21 ms (torch GPU), against an IMG forward of
    0.86 ms and decoding of 5.9 ms.

**Measured conclusion.** Under this protocol a probe-correlation third channel does not help IMG find weak Bragg
centers at matched false-positive burden. With the effective-angle template it lowers weak recall at 50 FP/frame and
worsens localization. Neither a fixed 2 mrad filter nor the effective angle gives a gain, and the actual probe added
nothing beyond the angle in this simulation.

**Limitations.**

- Simulated data at one dose; seven development families that also informed Stages 2–3C and this design; no
  independent or experimental confirmation; Stage 5 data untouched.
- Two head seeds per arm, and their IR-AP differences disagree in sign. Intervals resample families conditional on
  the seeds.
- The effective angle is known in simulation; experimental calibration is untested.
- B1 rules out a matched-probe claim. The redundancy holds for the phase-only aberrations simulated here and may not
  hold for real probes with partial coherence or amplitude structure.
- Budget cutoffs use development labels and are not deployable thresholds. Per-angle values use the pooled cutoff.
- Strata use the A7 reference-strength proxy, not calibrated measured intensity.
- Each arm swaps IMG's third input copy for the correlation channel and keeps IMG's training protocol (1,250 updates,
  same start and batch order). A longer schedule or another way of fusing the channel was not tested.

### Record (AMDL handoff fields)

| Field | Revision | Scope | Outcome | Evidence |
|---|---|---|---|---|
| Implementation | `c936576` + uncommitted working tree (Identities); freeze r1 `8b782d70…`; checker `0fa041aa…` | Protocol 3D-F1, V3.8 amendments | done (not committed) | Stage 3D freeze r1 and implementation section; `freeze_r1/DESIGN.md` |
| Static validation | same | ruff, notebook parse, `bash -n`, isolated checker import, CLI help (before the job); fixtures 135/135 inside the job | PASS | implementation section; `verified_job63479229/fixtures.csv` |
| Runtime testing | same; jobs 63479229 and 63488917 (resume), run by Iman | Audit and receipt, parity, 4 fits, fit check, predictions, scoring, operating analysis, notebook Section 6E, independent checker, seal | PASS after the resume: production 12/12, independent 24/24, agent 16/16, 728/728 job digests. The first run's checker failure is kept as evidence | `reports/v3/stage_03d/verified_job63479229/`; attempt log |
| Scientific validation | same | Receipt branch; the three conclusions and the recommendation by freeze r1 Section 11, re-applied by hand to rebuilt contrasts | done: **B1**; C1 **NO_MEANINGFUL_GAIN**, **NO_PRACTICAL_GAIN**, **NO_WEAK_RECOVERY_SHOWN**; **RETAIN_IMG**. C2 INCONCLUSIVE (descriptive); C3 not supported | `verified_job63479229/agent_checks/decision.json`; this section |
| PI approval | Iman, 2026-12-18 (V3.8); runs submitted by Iman (63479229, resume 63488917) | Amendments, freeze, implementation and the B1 run only; no SSL, 3C-2, Stage 4–5, independent validation or testing | run approved and complete; the next direction is **pending** Iman's decision | `prompts/V3_8_Stage_3D_Implementation.md` |

**Next authorized action** — Iman decides what follows the verified Stage 3D result. The frozen rule's output is
RETAIN_IMG, and no further experiment is proposed. No job, training, allocation or data access is authorized until
Iman decides.

## Stage 5A proposal r1 (design only, 2026-12-19)

[DEVELOPMENT_SUMMARY.md](reports/v3/stage_05a/proposal_r1/DEVELOPMENT_SUMMARY.md) · [PROPOSAL.md](reports/v3/stage_05a/proposal_r1/PROPOSAL.md) · [validation_lock.DRAFT.json](reports/v3/stage_05a/proposal_r1/validation_lock.DRAFT.json) · [inventory.json](reports/v3/stage_05a/proposal_r1/inventory.json)

**Decision basis.** V3.9 (Iman, 2026-12-19, [prompt](prompts/V3_9_Stage_5A_Readiness.md) `e6ec1269…1680`):

- IMG is retained, and the tested SSL, frozen-token hybrid and probe-correlation approaches are closed.
- The Stage 4 search is skipped.
- Stage 5A, an independent check of the bounded DINO negative, is planned only. Reserved data, fits and jobs
  are excluded.

**Question.** On the 14 `fresh_validation` families of cohort `v2-cohort-v2`, does archived physical SSL u500
improve composite IR-AP by ≥ +0.010 over original DINO under the identical H1/e020 readout?

**Done in this session** (metadata, source code and committed reports only):

- Development scores: all six reproduce at 5 decimals from 68 committed `metrics.json` files.
- 3B contrasts: rebuilt from `draws.npz`. They match `decision_inputs.json` (max diff < 1e-12); primary +0.00213
  [−0.00156, +0.00429], seven-family SD 0.00153.
- Checkpoints: all 17 model files (12 heads, 5 encoders) byte-verified by streamed SHA-256 against receipts,
  snapshot manifests and V2 encoder records, with no deserialization. Six snapshot manifests equal their pins.
- Resampling: the primary and stratified family-resampling matrices are drawn and pinned (`bfa2e20e…8ba8`,
  `47c70a5b…b31d`).
- Self-audit Q-01: no path under the V1, V2 or V3 data roots was opened.

**Findings for the decision.**

- **Statistical feasibility.**
  - Expected 14-family half-width 0.0021 at development spread, giving U ≈ +0.0042.
  - U stays below +0.010 for fresh-family spread up to ≈3.7× development.
  - P(NO_MEANINGFUL_GAIN) if the true gain equals development: 1.00 at 1× spread, 0.95 at 2×, 0.45 at 4×.
  - If the true gain is +0.010, a false NO_MEANINGFUL_GAIN happens 2.5% of the time.
  - ADVANCE is not realistic: development weighted recall is −0.0058 against the required +0.03.
- **Missing inputs.** The four physical conditions were never generated for the fresh families: V2 bulk job
  62815247 produced field 0 at baseline optics only. Job 5A-2 would generate 168 stacks and 4,200 views
  (≈3.35 GB).
- **Cost (estimate, nothing launched).**
  - 5A-1 development readiness: 0.30–0.47 A100-h.
  - 5A-2 identity gate and generation: 0.29–0.53 A100-h.
  - 5A-3 evaluation, 72 rows: 1.50–2.43 A100-h.
  - **Total 2.1–3.4 A100-h**; one failed 5A-3 adds 0.8–2.6.
  - The `m5483_g` balance was not checked.
- **Risk.** The four u500 SSL encoders are group-writable on `$SCRATCH` (purgeable, not backed up). They are
  the only copies.

**Recommendation.** **PROCEED**: approve the design for implementation. **Defer** is the alternative if a new
candidate (e.g. an IMG-derived weak-peak detector) needs the 14 families as its own validation set.

**Readiness.** The design is feasible and the checkpoints are available. It is **blocked for execution** by,
in order:

1. Iman's approval of the design and the proposed A8–A11 values;
2. Stage 5A code;
3. job 5A-1 (parity, 50 FP/frame cutoffs, tensor-state re-derivation; development only);
4. job 5A-2 (identity gate I-1–I-6, generation, seal);
5. issuing an active `validation_lock.json`.

### Record (AMDL handoff fields)

| Field | Revision | Scope | Outcome | Evidence |
|---|---|---|---|---|
| Implementation | `7beb229` + uncommitted `reports/v3/stage_05a/proposal_r1/`: `PROPOSAL.md` `2cc1689d…`, `DEVELOPMENT_SUMMARY.md` `92bda6a6…`, `validation_lock.DRAFT.json` `30f4f345…`, `inventory.json` `24712ffb…`; builder `build_proposal_5a_r1.py` `2ea436b8…` (kept on Perlmutter per `.gitignore`) | Proposal r1 only. No Stage 5A code, loader, generator or launcher | done (not committed) | `reports/v3/stage_05a/proposal_r1/` |
| Static validation | same; env `/pscratch/sd/i/iman/0_conda/DINOexploraNewDataset` (numpy 2.5.4), login05, `CUDA_VISIBLE_DEVICES=` | Builder checks: reproduction, 3B rebuild, model byte digests, manifests, matrix counts (72 rows), arithmetic, links, JSON consistency, read audit; ruff on the builder | PASS: 47 PASS, 0 FAIL, 4 INFO; ruff clean. Tensor-state digests copied from receipts, not re-derived | `inventory.json` `checks` |
| Runtime testing | — | Stage 5A jobs 5A-1, 5A-2, 5A-3 | **UNRUN**; no job prepared or submitted | — |
| Scientific validation | — | Independent validation of the DINO result on 14 fresh families | **UNRUN**; no fresh-validation or fresh-test data opened; no reading exists | — |
| PI approval | V3.9 (Iman, 2026-12-19) | Retain IMG; close DINO and probe-correlation work; prepare the 5A proposal only | design, thresholds A8–A11 and proceed/defer **pending** Iman's review. A validation run and a later one-time final test each need separate approval | `prompts/V3_9_Stage_5A_Readiness.md` |

**Next authorized action** — Iman reviews the proposal and decides one thing: approve the Stage 5A design, with
A8–A11 as proposed or amended, for implementation, or defer it. Until then no Stage 5A code, generation, reserved-data
access, job or final test is authorized.

## Open issues and notes

- **Resolved (job 63479229): 3D cost above r1's worst case.** The B2 + IMG-refit path (about 2.4 A100-h against r1's
  2.25) did not occur: the audit selected B1 and IMG was reused. Stage 3D cost ≈ 1.03 A100-h over two runs.
- **3D notebook stage table (cell 0).** The 3D row still reads "run approval pending". It was left unchanged so
  that the executed copy in the verified folder still equals the live source (agent check 5); updating it is a
  separate, cosmetic change.
- **3D per-angle curves.** Replay r3 writes angle-pooled curves only. Section 6E therefore shows per-angle recall at
  the frozen budgets (B25–B650), not a full per-angle curve. A full curve would need a scorer change and a new
  protocol.
- **Notebook stage table (cell 0).** The 3A and 3B rows predate their verified results. They were left unchanged in
  the replay edit (only the 3C-R3 row was added). Updating them is a separate, cosmetic notebook change.

- **Resolved (job 63426720):** the 3C checker ran end to end for the first time and passed 32/32.
- **3C D labels.** The production rule was aligned with freeze r2's wording before any 3C result (directional labels
  only when the control's upper bound < 0); the old form differed only when a bound was NaN. Labels are attached only
  when the Delta_IMG criteria hold (freeze r2 Section 6), so the e050 INCONCLUSIVE carries an empty label list; the
  unmet parts are in `decision_inputs.json` `reason`.
- **3C budget asymmetry (diagnostic, not actionable under freeze r2).** From e020 to e050 the hybrids gained more
  composite IR-AP (+0.056) than IMG (+0.018); D flips from NO_MEANINGFUL_GAIN to INCONCLUSIVE. A longer budget is
  not registered; it would need a new protocol and approval.
- **3C spend.** 5.84 A100-h over three runs (two failures), against 2.4–3.0 for one run.

- **3B estimate miss (scoring):** 3B scoring took 38 min against the 15–18 min estimate (about 0.46 min per
  partition with 16 workers); inputs took 2 min against 10–12. Total time matched (0.82 A100-h). The 3C estimates use
  the measured rate.
- **Cosmetic:** the sbatch header line prints `$(nproc)` from the batch step (8 CPUs in both 3A and 3B) although the
  `srun` step has 32 (`SLURM_CPUS_PER_TASK` 32 in `provenance.json`). It is harmless, but misleading in the log.

- **3A G4 is a point-estimate rule, and it bit at the third decimal.** It excluded H1/e050 (+0.0011 px), H2/e050 and
  H0/e020 (+0.00026 px). It did not change H\* (see the 3A result). If a later revision touches selection, an
  interval or tolerance for G4 is worth considering. That would need `freeze_r3/` and Iman's approval. It cannot be
  applied retroactively to 3A.
- **3A offset refinement creates near-duplicates.** 14–17% of H1 primaries form new pairs closer than 3 px, mostly
  FP. A second NMS after refinement is a decoding change. It would need a versioned proposal and approval, and it is
  not part of 3B.
- **Resolved in 3B:** exact H0 e020 states do not exist for the four SSL encoders (the V2 archive keeps the e050
  head only). Stage 3B refits H0 under exact parity with each archived per-update history; e020 is its prefix.
- **Cosmetic:** `fig_3a_learning_curves` prints log-axis ticks as `1.55 × 10⁰` on panels with a narrow range. It
  needs a plain tick formatter in a later `report.py` change. Not worth a run: `report.py` is in the plan fingerprint.
- **Pre-existing:** 9 notebook cells have no `id`, which gives an nbformat `MissingIDFieldWarning` in every replay.
  They were already in the committed notebook, so they are left as found.
- 2B translation tracing at 1 px cannot separate follow from stay: the 1 px tracing radius equals the shift, so a
  maximum that stays put counts as following (`representation.displacement`, `follow_px: 1.0`). The 1 px map
  correlations (content-following 0.81 vs position-locked 0.88–0.89) carry the 1 px result. A later run could use a
  radius below k/2 for small shifts; the 5, 8 and 16 px rows are unaffected.
- The 2B mean-map control is per (angle, depth) cell, as in 2A. V2's `control_metrics.csv` uses the global mean
  training map (block-2 AP 0.0612 vs 0.0574 per cell). No ranking changes.

- Cosmetic, for a later report change (not worth a fresh 2B run, because `report.py` is in the plan fingerprint):
  in `fig_2b_token_panel`, `s_match` uses a fixed 0–1 scale. For near-identical pairs (Poisson) it saturates, so a
  data-driven lower limit would show the structure.
- Visibility and overlap proxies (`I_meas`, `visibility_tag`) stay empty columns in the 1A evidence. Stage 2A computed
  them in its own `visibility.parquet` (verified in `verified_job63305208/`; the 1A snapshot is never rewritten).
- `A_int` is NOT_APPLICABLE for H0 (no predicted strength).
- All five counted conditions use one dose (3.78e6 e⁻), so no dose response is possible in 1A.
- The q-space tolerance (0.05 Å⁻¹ = 2.5 px) is looser than 2 px, so q005 metrics are not directly comparable to px2
  metrics.
