#!/bin/bash
#SBATCH --job-name=v3-stage02-diagnose
#SBATCH --account=m5483_g
#SBATCH --constraint=gpu&hbm40g
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus=1
#SBATCH --time=02:00:00
#SBATCH --chdir=/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
#SBATCH --output=reports/v3/stage_02/%x_%j.out

# V3 Stage 2A: measurement, visibility, matching, oracle and decoder diagnosis of the verified Stage 1A partitions.
#   1. python -m dinoexplora_pilot.v3 diagnose: fixtures, pinned 1A/V2 identities, GPU replay of the 5 primary heads
#      (bitwise parity with the 1A candidates; NMS-suppressed maxima, mean training maps), then CPU work in 16
#      workers: measured evidence and A7/input checks from the raw stacks, oracles, misalignment tests, controls,
#      error categories, NMS sweep, summary tables.
#   2. the master notebook executed in replay mode (Stages 1A and 1B from their sealed jobs, 2A from this job).
#   3. the independent checker (python -I, no production imports) on the saved evidence.
# On success the job folder is sealed read-only with SHA256SUMS. On failure it stays writable; resume the identical
# registered run with:  sbatch slurm/v3_stage02_diagnose.sbatch <original_numeric_job_id>
# Submit with sbatch only; do not re-run or save the executed notebook in VS Code afterwards.

set -euo pipefail
previous=${1:-$SLURM_JOB_ID}
if [[ $# -gt 1 || ! "$previous" =~ ^[0-9]+$ ]]; then
    echo "Usage: sbatch slurm/v3_stage02_diagnose.sbatch [original_numeric_job_id]" >&2
    exit 2
fi
project=/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
env_dir=/pscratch/sd/i/iman/0_conda/DINOexploraNewDataset
config="$project/configs/pilot_v3.yaml"
out="$project/reports/v3/stage_02/job_${previous}"
# The sealed jobs whose verified copies are the 2A base and the 1B evidence shown by the notebook.
stage1a="$project/reports/v3/stage_01/job_63282574"
stage1b="$project/reports/v3/stage_01b/job_63290017"
notebook=DINOv3_V3_Intensity_Aware_SSL_Assessment.executed.ipynb
log="$project/reports/v3/stage_02/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.out"
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
if [[ $# -eq 1 && ! -f "$out/plan.json" ]]; then
    echo "Cannot resume: the original plan is missing at $out/plan.json." >&2
    exit 2
fi
if [[ -f "$out/SHA256SUMS" ]]; then
    echo "$out is already sealed; it is not resumed." >&2
    exit 2
fi
echo "V3 Stage 2A job_${previous} on $(hostname), $(date -u +%FT%TZ), $(nproc) CPUs. Results in $out"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

status=0
srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --gpus=1 --cpu-bind=cores \
    "$env_dir/bin/python" -m dinoexplora_pilot.v3 diagnose --config "$config" --run-id "job_${previous}" \
    || status=$?
echo "diagnose exit status: $status"

if [[ $status -eq 0 ]]; then
    # Replay mode on CPU: the notebook reads only saved evidence; figures are written into this job only.
    CUDA_VISIBLE_DEVICES= V3_MODE=replay V3_STAGE=2A V3_REPORT_DIR="$stage1a" V3_REPORT_DIR_1B="$stage1b" \
        V3_REPORT_DIR_2A="$out" V3_SAVE_FIGURES=1 \
        "$env_dir/bin/jupyter" nbconvert --execute --to notebook \
        --ExecutePreprocessor.kernel_name=dinoexplora-newdataset --ExecutePreprocessor.startup_timeout=600 \
        --ExecutePreprocessor.timeout=1200 --output-dir="$out" --output="$notebook" \
        "$project/notebooks/v3/DINOv3_V3_Intensity_Aware_SSL_Assessment.ipynb" || status=$?
    echo "notebook exit status: $status"
fi

if [[ $status -eq 0 ]]; then
    mkdir -p "$out/independent_check"
    cp -p "$project/verification/v3_check_stage02.py" "$project/verification/v3_check_stage01.py" \
        "$out/independent_check/"
    CUDA_VISIBLE_DEVICES= "$env_dir/bin/python" -I "$project/verification/v3_check_stage02.py" "$out" \
        --notebook "$out/$notebook" --workers 16 2>&1 | tee "$out/independent_check/log.txt" || status=$?
    echo "independent check exit status: $status"
fi

mkdir -p "$out"
echo "$status" > "$out/exit_status_${SLURM_JOB_ID}.txt"
cp -p "$log" "$out/slurm_${SLURM_JOB_ID}.out"
if [[ $status -eq 0 ]]; then
    (cd "$out" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
    chmod -R a-w "$out"
    echo "Sealed $out. Read $out/REPORT.md or open $out/$notebook"
else
    echo "Stage 2A FAILED (status $status). Read $out/REPORT.md; resume with:" \
        "sbatch slurm/v3_stage02_diagnose.sbatch ${previous}" >&2
fi
exit "$status"
