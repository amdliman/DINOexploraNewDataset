#!/bin/bash
#SBATCH --job-name=stage03-pilot
#SBATCH --account=m5483_g
#SBATCH --constraint=gpu
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus=1
#SBATCH --time=00:30:00
#SBATCH --chdir=/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
#SBATCH --output=reports/stage_03/%x_%j.out
#
# Stage 3 held-out generation on one GPU: one native field per validation/test specimen across the 3 alpha
# (21 potentials, 63 stacks under $PILOT/clean/sim), checksum-verified archive training quartets and the clean
# manifest $PILOT/clean/manifest.parquet. Evidence: reports/stage_03/{generate_pilot.json, pilot_stacks.csv} and S3-04.
# Account m5483_g, shared QOS, 1 GPU and 32 CPUs as in the Stage 2 job. A rerun reuses every complete stack.
# Submit from anywhere:  sbatch /pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset/slurm/stage03_generate_pilot.sbatch
set -euo pipefail
env_dir=/pscratch/sd/i/iman/0_conda/DINOexploraNewDataset
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK NUMBA_CUDA_LOW_OCCUPANCY_WARNINGS=0
echo "job $SLURM_JOB_ID on $(hostname)"; nvidia-smi -L
srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --gpus=1 --cpu-bind=cores \
    "$env_dir/bin/python" -m dinoexplora_pilot generate_pilot --config configs/pilot.yaml
echo "done; next on a login node: $env_dir/bin/python -m dinoexplora_pilot prepare_probes --config configs/pilot.yaml"
