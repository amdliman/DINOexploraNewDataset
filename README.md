# DINOexploraNewDataset

DINOv3 + ExPLoRA self-supervised fine-tuning on physically varied, simulated 4D-STEM diffraction patterns,
evaluated on Bragg-spot (Bragg-center) detection. The code runs on NERSC Perlmutter.

## Where to start

**[Current VS Code handoff](prompts/README.md) · V3.11 · December 19, 2026**

**Research question** · Does self-supervised adaptation of DINO preserve useful spatial information and make Bragg-center localization easier to learn with fewer labels?

**[Round A review and recommendation](prompts/V3_11_Round_A_Review_and_Closeout.md) · Stop after Round A.** With seven labeled training families, physical SSL changed IR-AP by −0.00068 [−0.00228, +0.00062] versus original DINO. Both physical and Poisson-only SSL fell below the +0.010 useful-gain threshold at seven and [21 labeled families](reports/v3/stage_03b/verified_job63389149/REPORT.md). Original DINO remains the encoder reference.

The [Round A result](reports/v3/encoder_a/job_63501564/REPORT.md) did not qualify Round B. Stage 5A stays paused and reserved data remain closed.

- [V3 status](V3_STAGE_STATUS.md) records verified runs, scope and PI sign-off status.
- [DINO decision](prompts/V3_6_DINO_Decision_and_Bragg_Detection_Plan.md) explains the evidence for retaining the image CNN as the practical benchmark.
- [V1 pilot](STAGE_STATUS.md) and [V2 studies](V2_STAGE_STATUS.md) document the earlier evidence.

## Layout

| Path | Contents |
| --- | --- |
| `src/dinoexplora_pilot/` | V1 pilot package; CLI: `python -m dinoexplora_pilot ACTION --config configs/pilot.yaml` |
| `src/dinoexplora_pilot/v2/` | V2 package; CLI: `python -m dinoexplora_pilot.v2 ACTION --config configs/pilot_v2.yaml` |
| `src/dinoexplora_pilot/v3/` | V3 scoring, diagnostics and detector studies via `python -m dinoexplora_pilot.v3` |
| `configs/` | `pilot.yaml` (V1), `pilot_v2.yaml` (V2), `pilot_v3.yaml` (V3) and optical conditions |
| `tests/`, `verification/` | Unit tests and independent evidence checks |
| `slurm/` | sbatch scripts for the GPU stages |
| `notebooks/`, `notebooks/v2/`, `notebooks/v3/` | Stage checks and [current assessment notebook](notebooks/v3/DINOv3_V3_Intensity_Aware_SSL_Assessment.ipynb) |
| `reports/` | Small text summaries only: per-stage `stage_XX.json`, run `*.json`, `*.md`, `*.txt` |
| `pyproject.toml`, `uv.lock`, `setup_DINOexploraNewDataset_env.sh` | Environment definition (Python 3.12.12, CUDA 13) |

## Evidence on Perlmutter

- The bulk of `outputs/` and `reports/` stays on Perlmutter. Checkpoints, Parquet tables, NPZ arrays, figures, executed notebooks and Slurm logs referenced in the status documents may be available only there.
- `third_party/dinov3`: an unmodified clone of [facebookresearch/dinov3](https://github.com/facebookresearch/dinov3)
  at commit `6876159a11b4df116f30f667f8c9888617df0751`.
- The simulated datasets, which live on Perlmutter scratch.
