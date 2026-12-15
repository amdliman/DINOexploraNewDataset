#!/bin/bash
#SBATCH --job-name=stage02-smoke
#SBATCH --account=m5483_g
#SBATCH --constraint=gpu
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus=1
#SBATCH --time=00:30:00
#SBATCH --chdir=/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
#SBATCH --output=reports/stage_02/%x_%j.out
#
# Stage 2 smoke job on one GPU: sampler statistics and digests, the smoke quartets of two training specimens
# (written under $PILOT/smoke), archive parity, restart test and the smoke manifest. Evidence: reports/stage_02/.
# Account m5483_g for all project jobs; shared QOS, 1 GPU and 32 CPUs as in the Stage 0 job.
# Submit from anywhere:  sbatch /pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset/slurm/stage02_generate_smoke.sbatch
set -euo pipefail
env_dir=/pscratch/sd/i/iman/0_conda/DINOexploraNewDataset
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK NUMBA_CUDA_LOW_OCCUPANCY_WARNINGS=0
echo "job $SLURM_JOB_ID on $(hostname)"; nvidia-smi -L
srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --gpus=1 --cpu-bind=cores \
    "$env_dir/bin/python" -m dinoexplora_pilot generate_smoke --config configs/pilot.yaml
echo "done; review notebooks/stage02_smoke_generation_check.ipynb"
