#!/bin/bash
#SBATCH --job-name=stage06-probe-budget
#SBATCH --account=m5483_g
#SBATCH --constraint=gpu
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus=1
#SBATCH --time=00:40:00
#SBATCH --chdir=/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
#SBATCH --output=reports/stage_06_probe_budget/%x_%j.out
#
# Execute notebooks/stage06_probe_budget_diagnostic.ipynb in place on one allocated GPU with the project kernel, then
# copy this job's evidence into a read-only reports/stage_06_probe_budget/job_<jobid>/ with SHA256SUMS.
# Informational diagnostic after Stage 6: writes nothing under reports/stage_06/ and changes no configuration.
# Account m5483_g for all project jobs (Iman's choice); shared QOS, 1 GPU and 32 CPUs as in Stage 6.
# Submit from anywhere:  sbatch /pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset/slurm/stage06_probe_budget.sbatch
set -euo pipefail
env_dir=/pscratch/sd/i/iman/0_conda/DINOexploraNewDataset
notebook=notebooks/stage06_probe_budget_diagnostic.ipynb
out=reports/stage_06_probe_budget
echo "job $SLURM_JOB_ID on $(hostname)"; nvidia-smi -L
# Every file of the snapshot must be written by this job: compare against a marker made before the run.
marker=$(mktemp)
srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --gpus=1 --cpu-bind=cores \
    "$env_dir/bin/jupyter" nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=dinoexplora-newdataset --ExecutePreprocessor.timeout=7200 \
    "$notebook"
snap=$out/job_${SLURM_JOB_ID}
mkdir -p "$snap"
cp -a "$out"/*.csv "$out"/summary.json "$out"/heads "$out"/figures "$snap"/
cp -a "$notebook" "$snap"/stage06_probe_budget_diagnostic.executed.ipynb
stale=$(find "$snap" -type f ! -newer "$marker")
if [ -n "$stale" ]; then
    echo "files not written by job $SLURM_JOB_ID; snapshot left writable for inspection:"; echo "$stale"; exit 1
fi
(cd "$snap" && find . -type f ! -name SHA256SUMS | sort | xargs sha256sum > SHA256SUMS)
chmod -R a-w "$snap"
rm -f "$marker"
echo "executed $notebook; evidence copied to $snap"
python3 - "$snap" <<'EOF'
import csv, json, sys
for r in csv.DictReader(open(f"{sys.argv[1]}/checks.csv")):
    print(r["passed"], "|", r["check"])
for r in csv.DictReader(open(f"{sys.argv[1]}/budget_metrics.csv")):
    print(f"{r['epochs']:>4} epochs {r['split']:<10} {r['predictor']:<8} F1@0.5 {r['f1'][:6]:<6}  AP {r['ap'][:6]}")
summary = json.load(open(f"{sys.argv[1]}/summary.json"))
print("checks:", summary["status"], "| decision:", summary["decision"]["outcome"])
EOF
