#!/bin/bash
#SBATCH --job-name=v2-physical-transfer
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

set -euo pipefail
previous=${1:-$SLURM_JOB_ID}
if [[ $# -gt 1 || ! "$previous" =~ ^[0-9]+$ ]]; then
    echo "Usage: sbatch slurm/v2_physical_transfer.sbatch [original_numeric_job_id]" >&2
    exit 2
fi
env_dir=/pscratch/sd/i/iman/0_conda/DINOexploraNewDataset
out="$PWD/reports/v2/physical_transfer/job_${previous}"
export DINO_TRANSFER_REPORT="$out"
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
if [[ $# -eq 1 && ! -f "$out/plan.json" ]]; then
    echo "Cannot resume. The original plan is missing at $out/plan.json." >&2
    exit 2
fi
echo "Physical-transfer study job_${previous}. Results in $out"
srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --gpus=1 --cpu-bind=cores \
    "$env_dir/bin/python" -m dinoexplora_pilot.v2.physical_transfer --run-id "job_${previous}"
CUDA_VISIBLE_DEVICES= "$env_dir/bin/jupyter" nbconvert --execute --to notebook \
    --ExecutePreprocessor.kernel_name=dinoexplora-newdataset --ExecutePreprocessor.startup_timeout=600 \
    --ExecutePreprocessor.timeout=300 --output-dir="$out" --output=Bragg_physical_transfer.executed.ipynb \
    notebooks/v2/Bragg_physical_transfer.ipynb
echo "Read $out/REPORT.md or open $out/Bragg_physical_transfer.executed.ipynb"
