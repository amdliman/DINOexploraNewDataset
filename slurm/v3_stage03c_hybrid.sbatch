#!/bin/bash
#SBATCH --job-name=v3-stage03c-hybrid
#SBATCH --account=m5483_g
#SBATCH --constraint=gpu&hbm40g
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus=1
#SBATCH --time=04:00:00
#SBATCH --chdir=/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
#SBATCH --output=reports/v3/stage_03c/%x_%j.out

# V3 Stage 3C-1 + 3C-M (V3.5 amendment; design freeze reports/v3/stage_03c/freeze_r2). Supervised heads only on the
# frozen original DINOv3 encoder: no SSL, no encoder gradient, no fresh validation or test frames, no 3C-2.
#   1. python -m dinoexplora_pilot.v3 hybrid: fixtures; the pins (amendment, freeze r2, proposal r1, verified 1A/3A/3B
#      snapshots, derangement, DINOv3 weights, V2 archive, random patch digest); the training targets (= 3A's sealed
#      record) and block-2/block-11 tokens (= V2's feature cache); then on the A100: IMG_h0 (must reproduce Stage 3A
#      IMG bitwise), IMG_h1, HYB-orig, HYB-wf, HYB-rp at head seeds h0/h1 (branch telemetry), the H0 block-2 refit
#      (must reproduce Stage 3A H0) and the 3C-M probes M-rp, M-pe, M-pe-na, M-b11; a 25-update replay; predictions
#      on six conditions, the HYB-orig e050 inference ablations, mean maps, the half-patch shift maps, inference
#      cost and the archived SSL seed similarity; then CPU scoring in 16 single-threaded workers (108 partitions, one
#      3A reuse rescoring, 78 light tasks), the summary tables, the registered D reading (e050 primary, e020
#      diagnostic) and the report (scientific decision PENDING).
#   2. the master notebook executed in replay mode (1A-3B from their sealed jobs, 3C from this job).
#   3. the independent checker (python -I, no production imports) on the saved evidence.
# On success the job folder is sealed read-only with SHA256SUMS. On failure it stays writable; resume the identical
# registered run with:  sbatch slurm/v3_stage03c_hybrid.sbatch <original_numeric_job_id>
# Submit with sbatch only; do not re-run or save the executed notebook in VS Code afterwards.

set -euo pipefail
previous=${1:-$SLURM_JOB_ID}
if [[ $# -gt 1 || ! "$previous" =~ ^[0-9]+$ ]]; then
    echo "Usage: sbatch slurm/v3_stage03c_hybrid.sbatch [original_numeric_job_id]" >&2
    exit 2
fi
project=/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
env_dir=/pscratch/sd/i/iman/0_conda/DINOexploraNewDataset
config="$project/configs/pilot_v3.yaml"
out="$project/reports/v3/stage_03c/job_${previous}"
# The sealed jobs whose evidence the notebook shows for the earlier stages.
stage1a="$project/reports/v3/stage_01/job_63282574"
stage1b="$project/reports/v3/stage_01b/job_63290017"
stage2a="$project/reports/v3/stage_02/job_63305208"
stage2b="$project/reports/v3/stage_02b/job_63313377"
stage3a="$project/reports/v3/stage_03a/job_63381268"
stage3b="$project/reports/v3/stage_03b/job_63389149"
notebook=DINOv3_V3_Intensity_Aware_SSL_Assessment.executed.ipynb
log="$project/reports/v3/stage_03c/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.out"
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
echo "V3 Stage 3C-1 job_${previous} on $(hostname), $(date -u +%FT%TZ), $(nproc) CPUs. Results in $out"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

status=0
srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --gpus=1 --cpu-bind=cores \
    "$env_dir/bin/python" -m dinoexplora_pilot.v3 hybrid --config "$config" --run-id "job_${previous}" \
    || status=$?
echo "hybrid exit status: $status"

if [[ $status -eq 0 ]]; then
    # Replay mode on CPU: the notebook reads only saved evidence; figures are written into this job only.
    CUDA_VISIBLE_DEVICES= V3_MODE=replay V3_STAGE=3C V3_REPORT_DIR="$stage1a" V3_REPORT_DIR_1B="$stage1b" \
        V3_REPORT_DIR_2A="$stage2a" V3_REPORT_DIR_2B="$stage2b" V3_REPORT_DIR_3A="$stage3a" \
        V3_REPORT_DIR_3B="$stage3b" V3_REPORT_DIR_3C="$out" V3_SAVE_FIGURES=1 \
        "$env_dir/bin/jupyter" nbconvert --execute --to notebook \
        --ExecutePreprocessor.kernel_name=dinoexplora-newdataset --ExecutePreprocessor.startup_timeout=600 \
        --ExecutePreprocessor.timeout=1200 --output-dir="$out" --output="$notebook" \
        "$project/notebooks/v3/DINOv3_V3_Intensity_Aware_SSL_Assessment.ipynb" || status=$?
    echo "notebook exit status: $status"
fi

if [[ $status -eq 0 ]]; then
    mkdir -p "$out/independent_check"
    cp -p "$project/verification/v3_check_stage03c.py" "$project/verification/v3_check_stage03b.py" \
        "$project/verification/v3_check_stage03a.py" \
        "$project/verification/v3_check_stage02.py" "$project/verification/v3_check_stage01.py" \
        "$out/independent_check/"
    CUDA_VISIBLE_DEVICES= "$env_dir/bin/python" -I "$project/verification/v3_check_stage03c.py" "$out" \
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
    echo "Stage 3C-1 FAILED (status $status). Read $out/REPORT.md; resume with:" \
        "sbatch slurm/v3_stage03c_hybrid.sbatch ${previous}" >&2
fi
exit "$status"
