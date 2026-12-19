# DINOexploraNewDataset

DINOv3 + ExPLoRA self-supervised fine-tuning on physically varied, simulated 4D-STEM diffraction patterns,
evaluated on Bragg-spot (Bragg-center) detection. The code runs on NERSC Perlmutter.

## Where to start

**[Current VS Code handoff](prompts/README.md) · V3.7 · December 18, 2026**

The tested DINOv3 fine-tuning recipes gave no practically meaningful gain under the locked detectors on seven simulated development families. Physical SSL minus original DINO was +0.0021 IR-AP with H1/e020 (95% family interval −0.0016 to +0.0043). The target was +0.010. The separate frozen-DINO hybrid result remains inconclusive.

**Next step** · Prepare [one costed proposal for probe inputs to IMG](prompts/V3_7_Probe_Conditioned_IMG_Design.md). The [verified replay](reports/v3/stage_03c_replay/verified_job63454506/REPORT.md) found that 62.5% of weak references had no nearby candidate in IMG's complete list. Compare generic filtering, convergence-angle information and the actual vacuum probe while keeping the image detector fixed. Design only. No training or holdout access.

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
