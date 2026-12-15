#!/bin/bash
#SBATCH --job-name=v2-stage05-compare
#SBATCH -A m5483_g
#SBATCH --constraint=gpu&hbm40g
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus=1
#SBATCH --time=02:00:00
#SBATCH --dependency=singleton
#SBATCH --chdir=/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
#SBATCH --output=reports/v2/stage_05/%x_%j.out

set -euo pipefail
env_dir=/pscratch/sd/i/iman/0_conda/DINOexploraNewDataset
cfg=configs/pilot_v2.yaml
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg PYTHONUNBUFFERED=1
STAGE05_JOB_STARTED=$(date +%s)
export STAGE05_JOB_STARTED
# A new job owns its own run by default. To recover, set STAGE05_RESUME_RUN to the original run ID.
id=${STAGE05_RESUME_RUN:-stage05-job-${SLURM_JOB_ID}}
action=compare
if [[ -n "${STAGE05_RESUME_RUN:-}" ]]; then action=resume; fi
log=reports/v2/stage_05/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.out
echo "Stage 5 job ${SLURM_JOB_ID}, run $id ($action), host $(hostname), UTC $(date -u +%FT%TZ)"
status=0
srun --ntasks=1 --cpus-per-task=32 --gpus=1 --cpu-bind=cores \
    "$env_dir/bin/python" -m dinoexplora_pilot.v2 "$action" --config "$cfg" --run-id "$id" \
    --experiment core --families 21 --updates 500 --objective both --minutes 105 || status=$?
CUDA_VISIBLE_DEVICES= "$env_dir/bin/python" -m dinoexplora_pilot.v2.stage05_snapshot \
    "$cfg" "$id" "$SLURM_JOB_ID" "$log" "$status" --launcher "$0"
