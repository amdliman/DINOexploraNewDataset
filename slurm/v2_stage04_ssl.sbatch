#!/bin/bash
#SBATCH --job-name=v2-stage04-ssl
#SBATCH --account=m5483_g
#SBATCH --constraint=gpu&hbm40g
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus=1
#SBATCH --time=01:00:00
#SBATCH --dependency=singleton
#SBATCH --chdir=/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
#SBATCH --output=reports/v2/stage_04/%x_%j.out
#
# V2 Stage 4 (verify_ssl): sbatch slurm/v2_stage04_ssl.sbatch
# One job on the 21 cached V1 training families: fixtures, V1 parity, gradient checks, preflight, the 2 x 250-update
# pilot of both arms (global control and global + patch; order control, patch, control, patch with a checkpoint
# restart between the cycles), spatial QA at 0/250/500, the loader benchmarks, every table and figure, V2-04A/B; then
# notebooks/v2/v2_stage04_ssl_check.ipynb executed into reports/v2/stage_04/ (it reads the tables only).
# The evidence is copied into a read-only reports/v2/stage_04/job_<jobid>/ with SHA256SUMS; the checkpoints stay in
# outputs/runs/v2/stage04-verify-ssl-v1/job_<jobid>/ (their SHA-256 are in stage.json).
# - gpu&hbm40g: the step time is compared with V1's A100-SXM4-40GB (verify_ssl refuses another GPU).
# - Expected wall time about 25-30 min: 1,000 pilot updates (~0.4 s and ~0.5 s), 6 QA milestones, parity with
#   deterministic kernels, loader benchmarks (~2 min), the notebook.
# - singleton: one job of this name at a time (it writes reports/v2/stage_04/).
set -euo pipefail
env_dir=/pscratch/sd/i/iman/0_conda/DINOexploraNewDataset
project=/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
cfg=$project/configs/pilot_v2.yaml
notebook=$project/notebooks/v2/v2_stage04_ssl_check.ipynb
out=$project/reports/v2/stage_04
log=$out/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.out
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
run() { srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --gpus=1 --cpu-bind=cores "$@"; }
marker=$(mktemp)

echo "== preflight: job $SLURM_JOB_ID on $(hostname) $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
read -r weights weights_sha <<< "$("$env_dir/bin/python" -c "import yaml; b = yaml.safe_load(open('$project/configs/pilot.yaml'))['backbone']; print(b['weights'], b['weights_sha256'])")"
echo "$weights_sha  $weights" | sha256sum -c -
"$env_dir/bin/python" -c "import numpy, torch; print('numpy', numpy.__version__, '| torch', torch.__version__, torch.version.cuda)"
echo "memory: SLURM_MEM_PER_NODE=${SLURM_MEM_PER_NODE:-} SLURM_MEM_PER_CPU=${SLURM_MEM_PER_CPU:-} SLURM_MEM_PER_GPU=${SLURM_MEM_PER_GPU:-}"
cgroup=$(awk -F: '$1 == "0" {print $3}' /proc/self/cgroup)
for f in memory.max memory.high; do
    [ -r "/sys/fs/cgroup$cgroup/$f" ] && echo "cgroup $cgroup/$f: $(cat "/sys/fs/cgroup$cgroup/$f")"
done
free -g | head -2

t0=$(date +%s)
echo "== verify_ssl"
status=0
run "$env_dir/bin/python" -m dinoexplora_pilot.v2 verify_ssl --config "$cfg" || status=$?
t1=$(date +%s)
if [ ! "$out/stage.json" -nt "$marker" ]; then
    echo "verify_ssl stopped (exit $status) before writing stage.json: see its message above; no notebook, no snapshot"
    exit 1
fi
echo "== notebook"
run "$env_dir/bin/jupyter" nbconvert --to notebook --execute --output-dir "$out" \
    --output v2_stage04_ssl_check.executed.ipynb \
    --ExecutePreprocessor.kernel_name=dinoexplora-newdataset --ExecutePreprocessor.timeout=1800 \
    --ExecutePreprocessor.startup_timeout=600 "$notebook"
t2=$(date +%s)
echo "== wall: verify_ssl $((t1 - t0)) s (exit $status), notebook $((t2 - t1)) s"

"$env_dir/bin/python" - "$out" <<'EOF'
import csv, sys
out = sys.argv[1]
for r in csv.DictReader(open(f"{out}/checks.csv")):
    print(r["id"], r["status"], "|", r["observed"][:1500])
for r in csv.DictReader(open(f"{out}/patch_cost.csv")):
    print(f"{r['arm']:<13} {r['quantity'][:75]:<75} {float(r['value']):.4g} [{r['low']}, {r['high']}] {r['unit']}")
EOF

snap=$out/job_${SLURM_JOB_ID}
runs=$("$env_dir/bin/python" -c "import json; print(json.load(open('$out/stage.json'))['runs'])")
mkdir -p "$snap/figures" "$snap/runs"
cp -a "$out"/*.csv "$out"/stage.json "$out"/fixtures.npz "$out"/v2_stage04_ssl_check.executed.ipynb "$snap"/
cp -a "$out"/figures/*.png "$snap"/figures/
for arm_dir in "$runs"/*/seed*; do
    arm=$(basename "$(dirname "$arm_dir")")
    mkdir -p "$snap/runs/$arm"
    cp -a "$arm_dir"/latest.json "$arm_dir"/logs "$snap/runs/$arm"/
done
cp -a "$log" "$snap"/
stale=$(find "$snap" -type f ! -newer "$marker")
if [ -n "$stale" ]; then
    echo "files not written by job $SLURM_JOB_ID; snapshot left writable for inspection:"; echo "$stale"; exit 1
fi
(cd "$snap" && find . -type f ! -name SHA256SUMS | sort | xargs sha256sum > SHA256SUMS)
chmod -R a-w "$snap"
rm -f "$marker"
echo "stage 4 done (verify_ssl exit $status); evidence copied to $snap"
exit "$status"
