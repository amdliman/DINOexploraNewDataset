#!/bin/bash
#SBATCH --job-name=v3-stage03c-replay
#SBATCH --account=m5483
#SBATCH --constraint=cpu
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=62464M
#SBATCH --time=02:00:00
#SBATCH --chdir=/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
#SBATCH --output=reports/v3/stage_03c_replay/%x_%j.out

# V3 Stage 3C replay r3 (protocol 3C-R3; design freeze reports/v3/stage_03c/freeze_r3; PI approval 2026-12-18).
# CPU only: saved predictions of 44 verified partitions (3A, 3B, 3C snapshots). No inference, training, simulation,
# checkpoint, 3C-2, Stage 4/5 or held-out frame. One-time account exception approved by Iman: CPU account m5483, QOS
# shared (Iris 2026-12-18T22:18:34Z: 0.0 of 100.0 node-h charged); the standing GPU rule (m5483_g) is unchanged.
# Charge: ceil(max(62464 MB / 1952 MB, 32 CPUs) / 2) = 16 physical cores = 1/8 node; expected 25-60 min
# (0.05-0.13 CPU node-h), at most 0.25 CPU node-h at the 2 h limit.
#   1. python -m dinoexplora_pilot.v3 replay: fixtures before any data; the pins (freeze r3, configuration = frozen
#      rules, 1A/3A/3B/3C manifests, family resamples, both decision_inputs.json); then 44 partitions in 16
#      single-threaded workers (re-hash, historical parity, reference outcomes, the seven rules at 2,008 rows, curves);
#      the decision parity, contrasts, rate matching, matched-coverage localization, transitions, family effects,
#      the frozen readings and the report (scientific decision PENDING).
#   2. the master notebook executed in replay mode (1A-3C from their sealed jobs, Section 6D from this job).
#   3. the independent checker (python -I, no production imports) on the saved evidence.
# On success the job folder is sealed read-only with SHA256SUMS. On failure it stays writable; resume the identical
# registered run with:  sbatch slurm/v3_stage03c_replay.sbatch <original_numeric_job_id>
# Submit with sbatch only; do not re-run or save the executed notebook in VS Code afterwards.

set -euo pipefail
previous=${1:-$SLURM_JOB_ID}
if [[ $# -gt 1 || ! "$previous" =~ ^[0-9]+$ ]]; then
    echo "Usage: sbatch slurm/v3_stage03c_replay.sbatch [original_numeric_job_id]" >&2
    exit 2
fi
project=/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
env_dir=/pscratch/sd/i/iman/0_conda/DINOexploraNewDataset
config="$project/configs/pilot_v3.yaml"
out="$project/reports/v3/stage_03c_replay/job_${previous}"
# The sealed jobs whose evidence the notebook shows for the earlier stages.
stage1a="$project/reports/v3/stage_01/job_63282574"
stage1b="$project/reports/v3/stage_01b/job_63290017"
stage2a="$project/reports/v3/stage_02/job_63305208"
stage2b="$project/reports/v3/stage_02b/job_63313377"
stage3a="$project/reports/v3/stage_03a/job_63381268"
stage3b="$project/reports/v3/stage_03b/job_63389149"
stage3c="$project/reports/v3/stage_03c/job_63426720"
notebook=DINOv3_V3_Intensity_Aware_SSL_Assessment.executed.ipynb
log="$project/reports/v3/stage_03c_replay/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.out"
# No GPU in this job; the replay workers are started single-threaded (stage03a.worker_pool).
export CUDA_VISIBLE_DEVICES= PYTHONUNBUFFERED=1 MPLBACKEND=Agg OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 \
    OPENBLAS_NUM_THREADS=1
if [[ $# -ge 1 && ! -f "$out/plan.json" ]]; then
    echo "Cannot resume: the original plan is missing at $out/plan.json." >&2
    exit 2
fi
if [[ -f "$out/SHA256SUMS" ]]; then
    echo "$out is already sealed; it is not resumed." >&2
    exit 2
fi
echo "V3 Stage 3C replay job_${previous} on $(hostname), $(date -u +%FT%TZ), $(nproc) CPUs, account" \
    "${SLURM_JOB_ACCOUNT:-?}, QOS ${SLURM_JOB_QOS:-?}. Results in $out"

status=0
srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --cpu-bind=cores \
    "$env_dir/bin/python" -m dinoexplora_pilot.v3 replay --config "$config" --run-id "job_${previous}" \
    || status=$?
echo "replay exit status: $status ($(date -u +%FT%TZ))"

if [[ $status -eq 0 ]]; then
    # Replay mode on CPU: the notebook reads only saved evidence; figures are written into this job only.
    V3_MODE=replay V3_STAGE=3C-R3 V3_REPORT_DIR="$stage1a" V3_REPORT_DIR_1B="$stage1b" \
        V3_REPORT_DIR_2A="$stage2a" V3_REPORT_DIR_2B="$stage2b" V3_REPORT_DIR_3A="$stage3a" \
        V3_REPORT_DIR_3B="$stage3b" V3_REPORT_DIR_3C="$stage3c" V3_REPORT_DIR_3CR="$out" V3_SAVE_FIGURES=1 \
        "$env_dir/bin/jupyter" nbconvert --execute --to notebook \
        --ExecutePreprocessor.kernel_name=dinoexplora-newdataset --ExecutePreprocessor.startup_timeout=600 \
        --ExecutePreprocessor.timeout=1200 --output-dir="$out" --output="$notebook" \
        "$project/notebooks/v3/DINOv3_V3_Intensity_Aware_SSL_Assessment.ipynb" || status=$?
    echo "notebook exit status: $status ($(date -u +%FT%TZ))"
fi

if [[ $status -eq 0 ]]; then
    mkdir -p "$out/independent_check"
    cp -p "$project/verification/v3_check_stage03c_replay.py" "$project/verification/v3_check_stage01.py" \
        "$out/independent_check/"
    "$env_dir/bin/python" -I "$project/verification/v3_check_stage03c_replay.py" "$out" \
        --notebook "$out/$notebook" --workers 16 2>&1 | tee "$out/independent_check/log.txt" || status=$?
    echo "independent check exit status: $status ($(date -u +%FT%TZ))"
fi

mkdir -p "$out"
echo "$status" > "$out/exit_status_${SLURM_JOB_ID}.txt"
cp -p "$log" "$out/slurm_${SLURM_JOB_ID}.out"
if [[ $status -eq 0 ]]; then
    (cd "$out" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
    chmod -R a-w "$out"
    echo "Sealed $out. Read $out/REPORT.md or open $out/$notebook"
else
    echo "Stage 3C replay FAILED (status $status). Read $out/REPORT.md; resume with:" \
        "sbatch slurm/v3_stage03c_replay.sbatch ${previous}" >&2
fi
exit "$status"
