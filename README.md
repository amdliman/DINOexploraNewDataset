# DINOexploraNewDataset

DINOv3 + ExPLoRA self-supervised fine-tuning on physically varied, simulated 4D-STEM diffraction patterns,
evaluated on Bragg-spot (Bragg-center) detection. The code runs on NERSC Perlmutter.

## Where to start

- **`V2_STAGE_STATUS.md`**: current (V2) state, latest experiment, results and decision.
- **`STAGE_STATUS.md`**: the completed V1 pilot (Stages 0–8), with check IDs and evidence paths.
- **`prompts/`**: the staged specifications the project follows (V1, V2 and per-stage session prompts).

## Layout

| Path | Contents |
| --- | --- |
| `src/dinoexplora_pilot/` | V1 pilot package; CLI: `python -m dinoexplora_pilot ACTION --config configs/pilot.yaml` |
| `src/dinoexplora_pilot/v2/` | V2 package; CLI: `python -m dinoexplora_pilot.v2 ACTION --config configs/pilot_v2.yaml` |
| `configs/` | `pilot.yaml` (V1), `pilot_v2.yaml` (V2), optical-condition JSONs |
| `tests/` | pytest suite (V1 and V2) |
| `slurm/` | sbatch scripts for the GPU stages |
| `notebooks/`, `notebooks/v2/` | Stage-check and results notebooks (with outputs) |
| `reports/` | Small text summaries only: per-stage `stage_XX.json`, run `*.json`, `*.md`, `*.txt` |
| `pyproject.toml`, `uv.lock`, `setup_DINOexploraNewDataset_env.sh` | Environment definition (Python 3.12.12, CUDA 13) |

## Not in this repository

- `outputs/` (~66 GB of run outputs) and the bulk of `reports/` (~37 GB: checkpoints, Parquet, NPZ, PNG figures,
  CSV tables, executed notebooks, Slurm logs). Links in the status documents that point to those files will not
  resolve here.
- `third_party/dinov3`: an unmodified clone of [facebookresearch/dinov3](https://github.com/facebookresearch/dinov3)
  at commit `6876159a11b4df116f30f667f8c9888617df0751`.
- The simulated datasets, which live on Perlmutter scratch.
