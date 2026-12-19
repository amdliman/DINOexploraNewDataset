#!/bin/bash
#SBATCH --job-name=v3-stage03d-probe
#SBATCH --account=m5483_g
#SBATCH --constraint=gpu&hbm40g
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus=1
#SBATCH --time=03:30:00
#SBATCH --chdir=/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
#SBATCH --output=reports/v3/stage_03d/%x_%j.out

# V3 Stage 3D, protocol 3D-F1 (V3.8; design freeze reports/v3/stage_03d/freeze_r1). Supervised IMG heads only; no DINO
# encoder, no SSL, no fresh validation or test frames, no Stage 3C-2/4/5. One branch per run, decided by the sealed
# label-free receipt:
#   1. python -m dinoexplora_pilot.v3 probe: pins (freeze r1 SHA256SUMS, V3.8 prompt, verified 1A/3A/3C/replay r3
#      snapshots, probe frame table, challenge, family resamples, reused IMG records) and configuration = frozen rules;
#      synthetic fixtures; the label-free audit (identity columns and HDF5 stacks only: kernels, s and a from 3,150
#      clean training maps, channel 3 of every arm, classes A1-A10) and the SEALED branch receipt before any label,
#      prediction, checkpoint or fit. B0/B3 stop here (exit 0, stop record). B1/B2/B4 then, on the A100: parity
#      (P1 inputs bitwise, R1 order/record/start/batch order, R4 reused files and one rescoring, R2 25-update prefix
#      replay of IMG h0/h1, R3 e050 candidates); the branch's fits at IMG's seeds (1,250 updates each); the 25-update
#      fit check; predictions (aliases logged), latency and figure inputs; then CPU scoring in 16 single-threaded
#      workers (unchanged Stage 3A scorer), replay r3's operating analysis, coverage ranks, known answers, the
#      contrasts and the three conclusions (scientific decision PENDING).
#   2. the master notebook executed in replay mode (1A-3C-R3 from their sealed jobs, Section 6E from this job).
#   3. the independent checker (python -I, no production imports) on the saved evidence.
# On success the job folder is sealed read-only with SHA256SUMS. On failure it stays writable; resume the identical
# registered run with:  sbatch slurm/v3_stage03d_probe.sbatch <original_numeric_job_id>
# Submit with sbatch only; do not re-run or save the executed notebook in VS Code afterwards.

set -euo pipefail
previous=${1:-$SLURM_JOB_ID}
if [[ $# -gt 1 || ! "$previous" =~ ^[0-9]+$ ]]; then
    echo "Usage: sbatch slurm/v3_stage03d_probe.sbatch [original_numeric_job_id]" >&2
    exit 2
fi
project=/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
env_dir=/pscratch/sd/i/iman/0_conda/DINOexploraNewDataset
config="$project/configs/pilot_v3.yaml"
out="$project/reports/v3/stage_03d/job_${previous}"
# The sealed jobs whose evidence the notebook shows for the earlier stages.
stage1a="$project/reports/v3/stage_01/job_63282574"
stage1b="$project/reports/v3/stage_01b/job_63290017"
stage2a="$project/reports/v3/stage_02/job_63305208"
stage2b="$project/reports/v3/stage_02b/job_63313377"
stage3a="$project/reports/v3/stage_03a/job_63381268"
stage3b="$project/reports/v3/stage_03b/job_63389149"
stage3c="$project/reports/v3/stage_03c/job_63426720"
stage3cr="$project/reports/v3/stage_03c_replay/job_63454506"
notebook=DINOv3_V3_Intensity_Aware_SSL_Assessment.executed.ipynb
log="$project/reports/v3/stage_03d/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.out"
# The parent's threads; the scoring and audit workers are started single-threaded (stage03a.worker_pool).
export PYTHONUNBUFFERED=1 MPLBACKEND=Agg OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
if [[ $# -ge 1 && ! -f "$out/plan.json" ]]; then
    echo "Cannot resume: the original plan is missing at $out/plan.json." >&2
    exit 2
fi
if [[ -f "$out/SHA256SUMS" ]]; then
    echo "$out is already sealed; it is not resumed." >&2
    exit 2
fi
echo "V3 Stage 3D job_${previous} on $(hostname), $(date -u +%FT%TZ), $(nproc) CPUs. Results in $out"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

status=0
srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --gpus=1 --cpu-bind=cores \
    "$env_dir/bin/python" -m dinoexplora_pilot.v3 probe --config "$config" --run-id "job_${previous}" \
    || status=$?
echo "probe exit status: $status ($(date -u +%FT%TZ))"

if [[ $status -eq 0 ]]; then
    # Replay mode on CPU: the notebook reads only saved evidence; figures are written into this job only.
    CUDA_VISIBLE_DEVICES= V3_MODE=replay V3_STAGE=3D V3_REPORT_DIR="$stage1a" V3_REPORT_DIR_1B="$stage1b" \
        V3_REPORT_DIR_2A="$stage2a" V3_REPORT_DIR_2B="$stage2b" V3_REPORT_DIR_3A="$stage3a" \
        V3_REPORT_DIR_3B="$stage3b" V3_REPORT_DIR_3C="$stage3c" V3_REPORT_DIR_3CR="$stage3cr" \
        V3_REPORT_DIR_3D="$out" V3_SAVE_FIGURES=1 \
        "$env_dir/bin/jupyter" nbconvert --execute --to notebook \
        --ExecutePreprocessor.kernel_name=dinoexplora-newdataset --ExecutePreprocessor.startup_timeout=600 \
        --ExecutePreprocessor.timeout=1200 --output-dir="$out" --output="$notebook" \
        "$project/notebooks/v3/DINOv3_V3_Intensity_Aware_SSL_Assessment.ipynb" || status=$?
    echo "notebook exit status: $status ($(date -u +%FT%TZ))"
fi

if [[ $status -eq 0 ]]; then
    mkdir -p "$out/independent_check"
    cp -p "$project/verification/v3_check_stage03d.py" "$project/verification/v3_check_stage03c_replay.py" \
        "$project/verification/v3_check_stage02.py" "$project/verification/v3_check_stage01.py" \
        "$out/independent_check/"
    CUDA_VISIBLE_DEVICES= "$env_dir/bin/python" -I "$project/verification/v3_check_stage03d.py" "$out" \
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
    echo "Stage 3D FAILED (status $status). Read $out/REPORT.md; resume with:" \
        "sbatch slurm/v3_stage03d_probe.sbatch ${previous}" >&2
fi
exit "$status"
