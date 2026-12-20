#!/bin/bash
# V4 launcher (prompts/V4_DINOv3_Bragg_End_to_End.md). Run on a Perlmutter login node, from any folder:
#
#   bash slurm/run_v4.sh            validate inputs, then submit the whole investigation (or resume an unfinished run)
#   bash slurm/run_v4.sh --status   progress summary and the run's queued or running jobs
#   bash slurm/run_v4.sh --report   regenerate tables, REPORT.md and the executed notebook from saved evidence only
#   bash slurm/run_v4.sh --check    tests plus the synthetic end-to-end fixture on this node (CPU, ~10 min, no job)
#
# V4_RUN_ID=<id> selects another run ID (default v4-r1). Submitting again while a job of the run is queued or
# running does nothing; submitting a completed (sealed) run prints its report path.

set -euo pipefail
project=/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
env_dir=/pscratch/sd/i/iman/0_conda/DINOexploraNewDataset
config="$project/configs/pilot_v4.yaml"
run_id=${V4_RUN_ID:-v4-r1}
mode=${1:-submit}
python="$env_dir/bin/python"
run_dir="$project/reports/v4/$run_id"
export PYTHONPATH="$project/src" PYTHONUNBUFFERED=1 MPLBACKEND=Agg
cd "$project"

active_jobs() {  # queued or running jobs recorded for this run
    [[ -f "$run_dir/jobs.txt" ]] || return 0
    local id
    for id in $(sort -u "$run_dir/jobs.txt"); do
        squeue -h -j "$id" -o "%i %T elapsed=%M left=%L %R" 2>/dev/null || true
    done
}

case "$mode" in
    --status)
        "$python" -m dinoexplora_pilot.v4 status --config "$config" --run-id "$run_id"
        echo "Queued or running jobs of $run_id:"
        active_jobs
        ;;
    --report)
        "$python" -m dinoexplora_pilot.v4 report --config "$config" --run-id "$run_id"
        ;;
    --check)
        id="_check-$(date -u +%Y%m%dT%H%M%SZ)"
        scratch_tmp="$project/outputs/runs/v4/$id/pytest_tmp"     # ~2.5 GB of test checkpoints, removed below
        mkdir -p "$(dirname "$scratch_tmp")"
        OMP_NUM_THREADS=8 "$python" -m pytest -q -p no:cacheprovider --basetemp="$scratch_tmp" \
            tests/test_v4_metrics.py tests/test_v4_pipeline.py
        rm -rf "$scratch_tmp"
        OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES= "$python" -m dinoexplora_pilot.v4 check --config "$config" --run-id "$id"
        "$python" -I verification/v4_check_decision.py "reports/v4/$id" --out "reports/v4/$id/independent_check" \
            | tail -1
        echo "synthetic check passed: reports/v4/$id/REPORT.md"
        ;;
    submit)
        if [[ -f "$run_dir/sealed/SHA256SUMS" ]]; then
            echo "Run $run_id is complete: $run_dir/REPORT.md (sealed evidence: $run_dir/sealed)"
            exit 0
        fi
        running=$(active_jobs)
        if [[ -n "$running" ]]; then
            echo "Run $run_id already has a queued or running job; nothing submitted:"
            echo "$running"
            exit 0
        fi
        echo "Preflight (read-only):"
        "$python" -m dinoexplora_pilot.v4 preflight --config "$config" --run-id "$run_id"
        "$python" -m pytest -q -p no:cacheprovider tests/test_v4_metrics.py
        mkdir -p "$project/reports/v4/slurm" "$run_dir"
        job=$(sbatch --parsable "$project/slurm/v4.sbatch" "$run_id" 1)
        echo "$job" >> "$run_dir/jobs.txt"
        cat <<EOF
Submitted V4 run $run_id as job $job (one A100, 6 h links, automatic continuation).
  Progress:  bash slurm/run_v4.sh --status      (or cat $run_dir/PROGRESS.md)
  Job log:   $project/reports/v4/slurm/v4_$job.out
  Results:   $run_dir/REPORT.md, decision.json, tables/, V4_results.executed.ipynb; sealed copy in $run_dir/sealed
EOF
        ;;
    *)
        echo "usage: bash slurm/run_v4.sh [--status | --report | --check]" >&2
        exit 2
        ;;
esac
