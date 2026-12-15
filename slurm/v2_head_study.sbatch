#!/bin/bash
#SBATCH --job-name=v2-head-study
#SBATCH --account=m5483_g
#SBATCH --constraint=gpu&hbm40g
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus=1
#SBATCH --time=04:00:00
#SBATCH --chdir=/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
#SBATCH --output=reports/v2/%x_%j.out

# Submit: sbatch slurm/v2_head_study.sbatch
# Resume a previous study: sbatch slurm/v2_head_study.sbatch ORIGINAL_JOB_ID
set -euo pipefail
previous=${1:-$SLURM_JOB_ID}
if [[ $# -gt 1 || ! "$previous" =~ ^[0-9]+$ ]]; then
    echo "Usage: sbatch slurm/v2_head_study.sbatch [original_numeric_job_id]" >&2
    exit 2
fi
env_dir=/pscratch/sd/i/iman/0_conda/DINOexploraNewDataset
export HEAD_STUDY_RUN="job_${previous}"
export HEAD_STUDY_CONFIG="$PWD/configs/pilot_v2.yaml"
export HEAD_STUDY_MODE=replay MPLBACKEND=Agg PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
out="reports/v2/head_study/$HEAD_STUDY_RUN"
if [[ $# -eq 1 && ! -f "$out/plan.json" ]]; then
    echo "No saved plan at $out/plan.json for this resume request." >&2
    exit 2
fi
echo "Head study $HEAD_STUDY_RUN on $(hostname). Results in $out"
srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --gpus=1 --cpu-bind=cores \
    "$env_dir/bin/python" -m dinoexplora_pilot.v2.head_study --config "$HEAD_STUDY_CONFIG" --run-id "$HEAD_STUDY_RUN"
CUDA_VISIBLE_DEVICES= "$env_dir/bin/jupyter" nbconvert --execute --to notebook \
    --ExecutePreprocessor.kernel_name=dinoexplora-newdataset --ExecutePreprocessor.startup_timeout=600 \
    --ExecutePreprocessor.timeout=900 --output-dir="$out" --output=Bragg_head_study.executed.ipynb \
    notebooks/v2/Bragg_head_study.ipynb
echo "Open $out/Bragg_head_study.executed.ipynb"
