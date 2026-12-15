#!/bin/bash
#SBATCH --job-name=v2-stage03-smoke
#SBATCH --account=m5483_g
#SBATCH --constraint=gpu&hbm40g
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus=1
#SBATCH --time=00:45:00
#SBATCH --dependency=singleton
#SBATCH --chdir=/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
#SBATCH --output=reports/v2/stage_03/%x_%j.out
#
# V2 Stage 3 training-only smoke (V2-03B): sbatch slurm/v2_stage03_smoke.sbatch
# Needs plan_data first (login node, CPU): python -m dinoexplora_pilot.v2 plan_data --config configs/pilot_v2.yaml
# Steps: preflight (GPU, weights hash, versions); generate (smoke structures, quartets, versioned manifest under the V2
# data root); prepare_probes (labels, every smoke check, fingerprints, smoke-rate costs, V2-03B); then the notebook
# notebooks/v2/v2_stage03_data_check.ipynb executed in place (it only reads the outputs and draws them). The evidence
# is copied into a read-only reports/v2/stage_03/job_<jobid>/ with SHA256SUMS.
# - gpu&hbm40g: smoke rates are compared with V1's A100-SXM4-40GB generation (generate refuses another GPU).
# - Expected wall time about 15-20 min (24 potentials, 90 stacks, about 900 A7 records, 27-specimen retrieval).
# - singleton: one job of this name at a time (it writes reports/v2/stage_03/).
set -euo pipefail
env_dir=/pscratch/sd/i/iman/0_conda/DINOexploraNewDataset
project=/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
cfg=$project/configs/pilot_v2.yaml
notebook=notebooks/v2/v2_stage03_data_check.ipynb
out=reports/v2/stage_03
log=$out/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.out
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK NUMBA_CUDA_LOW_OCCUPANCY_WARNINGS=0
run() { srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --gpus=1 --cpu-bind=cores "$@"; }

# plan_data must have frozen v2-cohort-v2 with V2-03A PASS.
"$env_dir/bin/python" - "$out/stage.json" <<'EOF'
import json, sys
rows = {c["id"]: c["status"] for c in json.load(open(sys.argv[1]))["checks"]}
if rows.get("V2-03A") != "PASS":
    sys.exit(f"V2-03A is {rows.get('V2-03A')}: run plan_data (and verify it) before the smoke")
EOF
marker=$(mktemp)

echo "== preflight: job $SLURM_JOB_ID on $(hostname) $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
read -r weights weights_sha <<< "$("$env_dir/bin/python" -c "import yaml; b = yaml.safe_load(open('configs/pilot.yaml'))['backbone']; print(b['weights'], b['weights_sha256'])")"
echo "$weights_sha  $weights" | sha256sum -c -
"$env_dir/bin/python" -c "import abtem, cupy, numpy, torch; print('abtem', abtem.__version__, '| cupy', cupy.__version__, '| numpy', numpy.__version__, '| torch', torch.__version__, torch.version.cuda)"

t0=$(date +%s)
echo "== generate"
run "$env_dir/bin/python" -m dinoexplora_pilot.v2 generate --config "$cfg"
t1=$(date +%s)
echo "== prepare_probes"
run "$env_dir/bin/python" -m dinoexplora_pilot.v2 prepare_probes --config "$cfg"
t2=$(date +%s)
echo "== notebook"
run "$env_dir/bin/jupyter" nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=dinoexplora-newdataset --ExecutePreprocessor.timeout=3600 \
    --ExecutePreprocessor.startup_timeout=600 "$notebook"
t3=$(date +%s)
echo "== wall: generate $((t1 - t0)) s, prepare_probes $((t2 - t1)) s, notebook $((t3 - t2)) s"

"$env_dir/bin/python" - "$out" <<'EOF'
import csv, sys
out = sys.argv[1]
for r in csv.DictReader(open(f"{out}/checks.csv")):
    print(r["id"], r["status"], "|", r["observed"][:600])
for r in csv.DictReader(open(f"{out}/smoke/smoke_checks.csv")):
    print(f"{r['kind']:<8} {r['passed']:<5} {r['check'][:90]:<90} {r['observed'][:80]}")
EOF

snap=$out/job_${SLURM_JOB_ID}
data_root=$("$env_dir/bin/python" -c "import yaml; c = yaml.safe_load(open('$cfg')); print(c['v2']['roots']['data'])")
smoke_version=$("$env_dir/bin/python" -c "import yaml; c = yaml.safe_load(open('$cfg')); print(c['data_plan']['smoke']['version'])")
mkdir -p "$snap/data/structures"
cp -a "$out"/checks.csv "$out"/stage.json "$out"/generation_costs.csv "$out"/run_matrix.csv "$out"/smoke "$snap"/
cp -a "$notebook" "$snap"/v2_stage03_data_check.executed.ipynb
# Data-root records (copied, not preserved: a write-once file reproduced by this job keeps its first mtime).
cp "$data_root/smoke/$smoke_version/manifest.parquet" "$data_root/smoke/$smoke_version/generate.json" "$snap/data/"
cp "$data_root/labels/smoke/$smoke_version/frames.csv" "$data_root/labels/smoke/$smoke_version/target_weight.json" \
    "$snap/data/"
"$env_dir/bin/python" -c "import json; [print(s['path'][:-4] + '.json') for s in json.load(open('$out/smoke/generate.json'))['structures']]" \
    | while read -r sidecar; do cp "$sidecar" "$snap/data/structures/"; done
cp -a "$log" "$snap"/
stale=$(find "$snap" -type f ! -newer "$marker")
if [ -n "$stale" ]; then
    echo "files not written by job $SLURM_JOB_ID; snapshot left writable for inspection:"; echo "$stale"; exit 1
fi
(cd "$snap" && find . -type f ! -name SHA256SUMS | sort | xargs sha256sum > SHA256SUMS)
chmod -R a-w "$snap"
rm -f "$marker"
echo "smoke done; evidence copied to $snap"
