# DINOexploraNewDataset

DINOv3 + ExPLoRA self-supervised fine-tuning on physically varied, simulated 4D-STEM diffraction patterns,
evaluated on Bragg-spot (Bragg-center) detection. The code runs on NERSC Perlmutter.

## Where to start

**[Current VS Code handoff](prompts/README.md) · V3.10 · December 19, 2026**

**Research question** · Does self-supervised adaptation of DINO preserve useful spatial information and make Bragg-center localization easier to learn with fewer labels?

The [full-label comparison](reports/v3/stage_03b/verified_job63389149/decision_inputs.json) gave a physical SSL gain of +0.0021 IR-AP with the same probe (95% family interval −0.0016 to +0.0043), below the +0.010 target. [Stage 3D](reports/v3/stage_03d/verified_job63479229/agent_checks/decision.json) retained IMG as a separate detector benchmark. Original DINO remains the reference for judging encoder improvement.

**Next step** · [Run the bounded encoder study](prompts/V3_10_DINO_Encoder_Decision.md). Round A uses archived frozen encoders with 3, 7, 14 and 21 labeled training families. Only a demonstrated spatial limitation can justify the optional second round. Preserve the Stage 5A planning draft and keep reserved data closed.

- [V3 status](V3_STAGE_STATUS.md) records verified runs, scope and the current decision.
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
