#!/bin/bash
#SBATCH --job-name=v3-stage03a-readout
#SBATCH --account=m5483_g
#SBATCH --constraint=gpu&hbm40g
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus=1
#SBATCH --time=04:00:00
#SBATCH --chdir=/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
#SBATCH --output=reports/v3/stage_03a/%x_%j.out

# V3 Stage 3A: frozen-encoder readout study on the original DINOv3 (freeze r2). Supervised heads on frozen features
# only: no SSL, no encoder gradient, no fresh validation or test frames.
#   1. python -m dinoexplora_pilot.v3 readout: fixtures (incl. the GPU audit side-effect check), the freeze r2 and
#      2A/2B pins, the training tokens (= V2's feature cache) and targets, then on the A100 the seven head fits to
#      50 epochs (H0 must reproduce V1's states and batch orders), the task-gradient audit and imbalance gate, the
#      development losses, the predictions of six conditions (H0 = the 1A candidates bitwise) and H0-SA; then CPU
#      scoring in 16 single-threaded workers, the summary tables, both selections (H*, H_I) and the report.
#   2. the master notebook executed in replay mode (1A, 1B, 2A and 2B from their sealed jobs, 3A from this job).
#   3. the independent checker (python -I, no production imports) on the saved evidence.
# On success the job folder is sealed read-only with SHA256SUMS. On failure it stays writable; resume the identical
# registered run with:  sbatch slurm/v3_stage03a_readout.sbatch <original_numeric_job_id>
# Exit status 3 is the imbalance-gate HOLD: training-only report, no development quantity, no seal. Finishing the
# registered equal-weight run needs Iman's written approval, passed as the second argument:
#   sbatch slurm/v3_stage03a_readout.sbatch <original_numeric_job_id> "<approval text>"
# Submit with sbatch only; do not re-run or save the executed notebook in VS Code afterwards.

set -euo pipefail
previous=${1:-$SLURM_JOB_ID}
approval=${2:-}
if [[ $# -gt 2 || ! "$previous" =~ ^[0-9]+$ || ( $# -eq 2 && -z "$approval" ) ]]; then
    echo "Usage: sbatch slurm/v3_stage03a_readout.sbatch [original_numeric_job_id [\"approval text\"]]" >&2
    exit 2
fi
project=/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
env_dir=/pscratch/sd/i/iman/0_conda/DINOexploraNewDataset
config="$project/configs/pilot_v3.yaml"
out="$project/reports/v3/stage_03a/job_${previous}"
# The sealed jobs whose evidence the notebook shows for the earlier stages.
stage1a="$project/reports/v3/stage_01/job_63282574"
stage1b="$project/reports/v3/stage_01b/job_63290017"
stage2a="$project/reports/v3/stage_02/job_63305208"
stage2b="$project/reports/v3/stage_02b/job_63313377"
notebook=DINOv3_V3_Intensity_Aware_SSL_Assessment.executed.ipynb
log="$project/reports/v3/stage_03a/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.out"
# The parent's threads; the scoring workers are started single-threaded (stage03a.worker_pool).
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
if [[ $# -ge 1 && ! -f "$out/plan.json" ]]; then
    echo "Cannot resume: the original plan is missing at $out/plan.json." >&2
    exit 2
fi
if [[ -f "$out/SHA256SUMS" ]]; then
    echo "$out is already sealed; it is not resumed." >&2
    exit 2
fi
echo "V3 Stage 3A job_${previous} on $(hostname), $(date -u +%FT%TZ), $(nproc) CPUs. Results in $out"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

args=(--config "$config" --run-id "job_${previous}")
if [[ -n "$approval" ]]; then
    args+=(--imbalance-approval "$approval")
fi
status=0
srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --gpus=1 --cpu-bind=cores \
    "$env_dir/bin/python" -m dinoexplora_pilot.v3 readout "${args[@]}" || status=$?
echo "readout exit status: $status"

if [[ $status -eq 0 ]]; then
    # Replay mode on CPU: the notebook reads only saved evidence; figures are written into this job only.
    CUDA_VISIBLE_DEVICES= V3_MODE=replay V3_STAGE=3A V3_REPORT_DIR="$stage1a" V3_REPORT_DIR_1B="$stage1b" \
        V3_REPORT_DIR_2A="$stage2a" V3_REPORT_DIR_2B="$stage2b" V3_REPORT_DIR_3A="$out" V3_SAVE_FIGURES=1 \
        "$env_dir/bin/jupyter" nbconvert --execute --to notebook \
        --ExecutePreprocessor.kernel_name=dinoexplora-newdataset --ExecutePreprocessor.startup_timeout=600 \
        --ExecutePreprocessor.timeout=1200 --output-dir="$out" --output="$notebook" \
        "$project/notebooks/v3/DINOv3_V3_Intensity_Aware_SSL_Assessment.ipynb" || status=$?
    echo "notebook exit status: $status"
fi

if [[ $status -eq 0 ]]; then
    mkdir -p "$out/independent_check"
    cp -p "$project/verification/v3_check_stage03a.py" "$project/verification/v3_check_stage02.py" \
        "$project/verification/v3_check_stage01.py" "$out/independent_check/"
    CUDA_VISIBLE_DEVICES= "$env_dir/bin/python" -I "$project/verification/v3_check_stage03a.py" "$out" \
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
elif [[ $status -eq 3 ]]; then
    echo "Stage 3A HOLD: severe task-gradient imbalance (training-only evidence). Read $out/REPORT.md and" \
        "$out/task_gradient_audit.csv. Nothing development-side was computed and the folder is not sealed." >&2
    echo "To finish the registered equal-weight run after a written approval:" \
        "sbatch slurm/v3_stage03a_readout.sbatch ${previous} \"<approval text>\"" >&2
else
    echo "Stage 3A FAILED (status $status). Read $out/REPORT.md; resume with:" \
        "sbatch slurm/v3_stage03a_readout.sbatch ${previous}" >&2
fi
exit "$status"
