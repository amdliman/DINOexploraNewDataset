#!/bin/bash
#SBATCH --job-name=stage00-env-check
#SBATCH --account=m5483_g
#SBATCH --constraint=gpu
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus=1
#SBATCH --time=00:30:00
#SBATCH --chdir=/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
#SBATCH --output=reports/stage_00/%x_%j.out
#
# Execute notebooks/stage00_environment_check.ipynb in place on one allocated GPU with the project kernel.
# Account m5483_g for all project jobs (Iman's choice); shared QOS, 1 GPU and 32 CPUs follow 17_DINOexplora/run_moderate_gpu.sh.
# Submit from anywhere:  sbatch /pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset/slurm/stage00_environment_check.sbatch
set -euo pipefail
env_dir=/pscratch/sd/i/iman/0_conda/DINOexploraNewDataset
echo "job $SLURM_JOB_ID on $(hostname)"; nvidia-smi -L
srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --gpus=1 --cpu-bind=cores \
    "$env_dir/bin/jupyter" nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=dinoexplora-newdataset --ExecutePreprocessor.timeout=1800 \
    notebooks/stage00_environment_check.ipynb
echo "executed notebooks/stage00_environment_check.ipynb; see reports/stage_00/checks.csv"
