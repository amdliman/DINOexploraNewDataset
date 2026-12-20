#!/bin/bash
#SBATCH --job-name=v4
#SBATCH --account=m5483_g
#SBATCH --constraint=gpu&hbm40g
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus=1
#SBATCH --time=06:00:00
#SBATCH --chdir=/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
#SBATCH --output=reports/v4/slurm/%x_%j.out

# V4 end to end (prompts/V4_DINOv3_Bragg_End_to_End.md): population, challenge, SSL arms M1-M4 x seeds 0/1, frozen
# M0, representation probes, 36 head fits, scoring, decision, report, executed notebook, independent recomputation
# and a sealed read-only evidence snapshot. Submitted by slurm/run_v4.sh (do not call directly):
#     sbatch slurm/v4.sbatch RUN_ID [LINK]
#
# Continuation: each link first queues the next link with --dependency=afternotok, so a wall-time stop (exit 75),
# a time-limit kill or a node failure resumes the same run from its last checkpoint. A completed run or a genuine
# failure cancels the queued link. At most max_links links per submission; bash slurm/run_v4.sh resumes after that.

set -uo pipefail
run_id=${1:?usage: sbatch slurm/v4.sbatch RUN_ID [LINK]}
link=${2:-1}
max_links=3
project=/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
env_dir=/pscratch/sd/i/iman/0_conda/DINOexploraNewDataset
config="$project/configs/pilot_v4.yaml"
run_dir="$project/reports/v4/$run_id"
log="$project/reports/v4/slurm/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.out"
next=""

finish() {  # copy this link's log into the run, then exit with the given status
    cp "$log" "$run_dir/logs/slurm_${SLURM_JOB_ID}.out" 2>/dev/null || true
    exit "$1"
}
fail() {  # a genuine failure: no continuation, keep everything writable for inspection
    echo "V4 FAILED: $1 ($(date -u +%FT%TZ)). Fix the cause, then resume with: bash slurm/run_v4.sh" \
        "(after a code or configuration change, completed units refuse to resume:" \
        "V4_RUN_ID=v4-r2 bash slurm/run_v4.sh)" >&2
    [[ -n "$next" ]] && scancel "$next" 2>/dev/null
    finish 1
}

mkdir -p "$run_dir/logs" || exit 2
exec 9>"$run_dir/.lock"
flock -n 9 || { echo "another job is working on $run_dir" >&2; exit 2; }
[[ ! -e "$run_dir/sealed/SHA256SUMS" ]] || { echo "$run_dir is sealed; use a new run ID" >&2; exit 2; }
grep -qx "$SLURM_JOB_ID" "$run_dir/jobs.txt" 2>/dev/null || echo "$SLURM_JOB_ID" >> "$run_dir/jobs.txt"

if [[ $link -lt $max_links ]]; then
    next=$(sbatch --parsable --dependency="afternotok:$SLURM_JOB_ID" --kill-on-invalid-dep=yes \
        "$project/slurm/v4.sbatch" "$run_id" $((link + 1))) || fail "could not queue the continuation link"
    echo "$next" >> "$run_dir/jobs.txt"
fi

# Wall-time budget for the workflow's own pause logic (epoch seconds of this allocation's end).
end=${SLURM_JOB_END_TIME:-}
[[ -n "$end" ]] || end=$(date -d "$(squeue -h -j "$SLURM_JOB_ID" -o %e)" +%s)
export V4_DEADLINE="$end" V4_MARGIN=900
export PYTHONPATH="$project/src" PYTHONUNBUFFERED=1 MPLBACKEND=Agg
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

echo "V4 run $run_id link $link/$max_links: job $SLURM_JOB_ID on $(hostname), $(date -u +%FT%TZ), continuation ${next:-none}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader | tee "$run_dir/logs/gpu_${SLURM_JOB_ID}.txt"
{ git -C "$project" rev-parse HEAD; git -C "$project" status --porcelain; } > "$run_dir/logs/git_${SLURM_JOB_ID}.txt"

if [[ $link -eq 1 ]]; then
    # CPU acceptance tests (S fixtures, sampler, ridge, head schedule, deterministic resume) before any GPU work.
    # The resume test writes ~2.5 GB of checkpoints: keep them on scratch (not node-local /tmp), then remove them.
    scratch_tmp="$project/outputs/runs/v4/$run_id/pytest_tmp_${SLURM_JOB_ID}"
    mkdir -p "$(dirname "$scratch_tmp")" || fail "cannot create $scratch_tmp"
    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=16 "$env_dir/bin/python" -m pytest -q -p no:cacheprovider \
        --basetemp="$scratch_tmp" "$project/tests/test_v4_metrics.py" "$project/tests/test_v4_pipeline.py" \
        2>&1 | tee "$run_dir/logs/pytest_${SLURM_JOB_ID}.txt" || fail "acceptance tests"
    rm -rf "$scratch_tmp"
    # Both questions end to end on the synthetic fixture, on this GPU, before the production workflow.
    fixture="${run_id}-fixture-${SLURM_JOB_ID}"
    srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --gpus=1 --cpu-bind=cores \
        "$env_dir/bin/python" -m dinoexplora_pilot.v4 check --config "$config" --run-id "$fixture" \
        > "$run_dir/logs/fixture_${SLURM_JOB_ID}.txt" 2>&1 \
        || fail "synthetic end-to-end fixture (see $run_dir/logs/fixture_${SLURM_JOB_ID}.txt)"
    CUDA_VISIBLE_DEVICES= "$env_dir/bin/python" -I "$project/verification/v4_check_decision.py" \
        "$project/reports/v4/$fixture" --out "$project/reports/v4/$fixture/independent_check" \
        >> "$run_dir/logs/fixture_${SLURM_JOB_ID}.txt" 2>&1 || fail "fixture independent recomputation"
    echo "synthetic fixture passed: reports/v4/$fixture/REPORT.md"
fi

status=0
srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --gpus=1 --cpu-bind=cores \
    "$env_dir/bin/python" -m dinoexplora_pilot.v4 run --config "$config" --run-id "$run_id" || status=$?
echo "workflow exit status $status ($(date -u +%FT%TZ))"
if [[ $status -eq 75 ]]; then
    if [[ -n "$next" ]]; then
        echo "wall-time pause; continuation job $next resumes the run"
    else
        echo "wall-time pause after $max_links links; resume with: bash slurm/run_v4.sh"
    fi
    finish 75
fi
[[ $status -eq 0 ]] || fail "workflow exit status $status (see $log)"

# Independent recomputation of the primary effect (numpy/pandas only, isolated interpreter).
mkdir -p "$run_dir/independent_check"
cp "$project/verification/v4_check_decision.py" "$run_dir/independent_check/"
CUDA_VISIBLE_DEVICES= "$env_dir/bin/python" -I "$run_dir/independent_check/v4_check_decision.py" "$run_dir" \
    --out "$run_dir/independent_check" > "$run_dir/independent_check/log.txt" 2>&1 \
    || fail "independent recomputation disagrees with decision.json (see $run_dir/independent_check/log.txt)"
tail -1 "$run_dir/independent_check/log.txt"

# Read-only evidence snapshot with SHA256SUMS (the live run folder stays writable for later report regeneration).
cp "$log" "$run_dir/logs/slurm_${SLURM_JOB_ID}.out"
snap="$run_dir/sealed"
rm -rf "$snap.tmp" && mkdir -p "$snap.tmp" || fail "snapshot folder"
for item in REPORT.md decision.json decision_inputs.json run_manifest.json benchmark.json PROGRESS.md jobs.txt \
        paths.json report_status.json V4_results.executed.ipynb tables inputs checks logs independent_check; do
    [[ -e "$run_dir/$item" ]] && cp -r "$run_dir/$item" "$snap.tmp/"
done
(cd "$snap.tmp" && find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > ../.SHA256SUMS.tmp \
    && mv ../.SHA256SUMS.tmp SHA256SUMS) || fail "checksums"
mv "$snap.tmp" "$snap" && chmod -R a-w "$snap" || fail "sealing"
[[ -n "$next" ]] && scancel "$next" 2>/dev/null
echo "V4 complete: $run_dir/REPORT.md (sealed copy: $snap)"
finish 0
