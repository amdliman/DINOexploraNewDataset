#!/bin/bash
#SBATCH --job-name=stage07-pilot
#SBATCH --account=m5483_g
#SBATCH --constraint=gpu&hbm40g
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus=1
#SBATCH --time=01:30:00
#SBATCH --dependency=singleton
#SBATCH --chdir=/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
#SBATCH --output=reports/stage_07/%x_%j.out
#
# Stage 7 matched pilot: one SSL cycle of every run (arm x seed) per job. The action is the first argument:
#   sbatch slurm/stage07_pilot.sbatch run_one_cycle   # cycle 1: milestone epoch 5 / update 250
#   sbatch slurm/stage07_pilot.sbatch resume          # later job: restart test, cycle 2, milestone epoch 10 / update 500
#   sbatch slurm/stage07_pilot.sbatch locked_test     # once, after every run is final: selection lock, then the test
# It executes notebooks/DINOv3_ExPLoRA_Physical_Views.ipynb in place (PILOT_ACTION) with the project kernel, then
# copies this job's evidence into a read-only reports/stage_07/job_<jobid>/ with SHA256SUMS. Run state stays under
# outputs/runs/<run_id>/.
# - gpu&hbm40g: the verified Stage 6 probe protocol (8221c9bf...) records A100-SXM4-40GB; another model is refused.
# - singleton: jobs of this name run one at a time, so two jobs never write one run.
# - Account m5483_g for all project jobs (Iman's choice); shared QOS, 1 GPU, 32 CPUs for the 8 loader workers.
# - Kernel start-up may take minutes on a cold node (job 62596327 failed at nbconvert's default 60 s).
set -euo pipefail
action=${1:-}
case "$action" in
    run_one_cycle|resume|locked_test) ;;
    *) echo "usage: sbatch slurm/stage07_pilot.sbatch run_one_cycle|resume|locked_test (got '$action')"; exit 2 ;;
esac
export PILOT_ACTION=$action
env_dir=/pscratch/sd/i/iman/0_conda/DINOexploraNewDataset
notebook=notebooks/DINOv3_ExPLoRA_Physical_Views.ipynb
out=reports/stage_07
echo "job $SLURM_JOB_ID ($action) on $(hostname)"; nvidia-smi -L
# Every file of the snapshot must be written by this job: compare against a marker made before the run.
marker=$(mktemp)
srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --gpus=1 --cpu-bind=cores \
    "$env_dir/bin/jupyter" nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=dinoexplora-newdataset --ExecutePreprocessor.timeout=10800 \
    --ExecutePreprocessor.startup_timeout=600 \
    "$notebook"
snap=$out/job_${SLURM_JOB_ID}
mkdir -p "$snap"
cp -a "$out"/*.csv "$out"/figures "$out"/run reports/stage_07.json "$snap"/
cp -a "$notebook" "$snap"/DINOv3_ExPLoRA_Physical_Views.executed.ipynb
stale=$(find "$snap" -type f ! -newer "$marker")
if [ -n "$stale" ]; then
    echo "files not written by job $SLURM_JOB_ID; snapshot left writable for inspection:"; echo "$stale"; exit 1
fi
(cd "$snap" && find . -type f ! -name SHA256SUMS | sort | xargs sha256sum > SHA256SUMS)
chmod -R a-w "$snap"
rm -f "$marker"
echo "executed $notebook ($action); evidence copied to $snap"
python3 - "$snap" <<'EOF'
import csv, sys
snap = sys.argv[1]
for r in csv.DictReader(open(f"{snap}/run_status.csv")):
    print(f"{r['arm']:<15} seed {r['seed']}: committed update {r['committed_update']}/{r['total_updates']}, "
          f"evaluated [{r['evaluated']}], best {r['best_milestone']}")
for r in csv.DictReader(open(f"{snap}/milestone_metrics.csv")):
    print(f"{r['arm']:<15} seed {r['seed']:<4} {r['milestone']:<9} F1@0.5 {r['f1'][:6]:<6} (floor {r['floor_f1'][:6]:<6})"
          f"  AP {r['ap'][:6]:<6} (floor {r['floor_ap'][:6]})")
for r in csv.DictReader(open(f"{snap}/selection_lock.csv")):
    print(f"locked {r['key']:<22} {r['milestone']:<9} {r['locked_utc']}  lock {r['lock_sha256'][:12]}")
for r in csv.DictReader(open(f"{snap}/test_metrics.csv")):
    print(f"test   {r['key']:<22} {r['milestone']:<9} F1@0.5 {r['f1'][:6]:<6} (floor {r['floor_f1'][:6]:<6})"
          f"  AP {r['ap'][:6]:<6} (floor {r['floor_ap'][:6]})")
for r in csv.DictReader(open(f"{snap}/checks.csv")):
    print(r["id"], r["status"], "|", r["observed"][:300])
EOF
