#!/bin/bash
#SBATCH --job-name=v2-stage05-compare-63-long
#SBATCH -A m5483_g
#SBATCH --constraint=gpu&hbm40g
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus=1
#SBATCH --time=04:00:00
#SBATCH --dependency=singleton
#SBATCH --chdir=/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
#SBATCH --output=reports/v2/stage_05/%x_%j.out

set -euo pipefail
env_dir=/pscratch/sd/i/iman/0_conda/DINOexploraNewDataset
cfg=configs/pilot_v2.yaml
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
STAGE05_JOB_STARTED=$(date +%s)
export STAGE05_JOB_STARTED
id=${STAGE05_RESUME_RUN:-stage05-job-${SLURM_JOB_ID}}
action=compare
if [[ -n "${STAGE05_RESUME_RUN:-}" ]]; then action=resume; fi
log=reports/v2/stage_05/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.out
echo "Stage 5 63-family long comparison, job ${SLURM_JOB_ID}, run $id ($action), UTC $(date -u +%FT%TZ)"
status=0
srun --ntasks=1 --cpus-per-task=32 --gpus=1 --cpu-bind=cores \
    "$env_dir/bin/python" -m dinoexplora_pilot.v2 "$action" --config "$cfg" --run-id "$id" \
    --experiment core --families 63 --updates 2000 --objective both --minutes 215 || status=$?
CUDA_VISIBLE_DEVICES= "$env_dir/bin/python" -m dinoexplora_pilot.v2.stage05_snapshot \
    "$cfg" "$id" "$SLURM_JOB_ID" "$log" "$status" --launcher "$0"
