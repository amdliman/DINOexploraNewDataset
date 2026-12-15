#!/bin/bash
#SBATCH --job-name=v2-stage03-bulk
#SBATCH -A m5483_g
#SBATCH --constraint=gpu&hbm40g
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus=1
#SBATCH --time=01:30:00
#SBATCH --dependency=singleton
#SBATCH --chdir=/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
#SBATCH --output=reports/v2/stage_03/%x_%j.out
#SBATCH --open-mode=truncate
#
# V2 Stage 3 bulk generation and the V2-03B re-run on the bulk data: sbatch slurm/v2_stage03_bulk.sbatch
# One job: preflight (GPU, weights hash, versions, memory, the two verified Stage 3 folders re-hashed); generate
# --scope bulk (the 41 oriented structures, the 42 training-expansion and 41 orientation quartet pools, the 14
# fresh-validation nominal pools and one versioned manifest under <V2 data>/bulk/v2-bulk-v1/; the fresh test stays
# reserved); prepare_probes --scope bulk (A7 labels in 30 worker processes, every V2-03B check on the bulk data with
# the effective-angle A7 check at every depth of every training pool, fingerprints written once, costs, V2-03B); then
# notebooks/v2/v2_stage03_bulk_check.ipynb executed into reports/v2/stage_03/bulk/ (it reads the outputs only).
# The evidence is copied into a read-only reports/v2/stage_03/job_<jobid>/ with SHA256SUMS. Submit with sbatch only;
# do not re-run or save the notebook in VS Code afterwards (the snapshot is the evidence).
# - gpu&hbm40g: the bulk rates are compared with the smoke's A100-SXM4-40GB measurements (generate refuses another GPU).
# - Expected wall time about 45-55 min: 346 potentials and 1,287 stacks (~28 min at the smoke's rates), about 28k A7
#   runs in 30 processes, 104-pool retrieval, the notebook.
# - singleton: one job of this name at a time (it writes reports/v2/stage_03/bulk/).
set -euo pipefail
env_dir=/pscratch/sd/i/iman/0_conda/DINOexploraNewDataset
project=/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
cfg=$project/configs/pilot_v2.yaml
export DINOEXPLORA_V2_CONFIG="$cfg"
notebook=$project/notebooks/v2/v2_stage03_bulk_check.ipynb
stage=$project/reports/v2/stage_03
out=$stage/bulk
log=$stage/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.out
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK NUMBA_CUDA_LOW_OCCUPANCY_WARNINGS=0
run() { srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --gpus=1 --cpu-bind=cores "$@"; }

# The configuration must hold Iman's decisions and point at the verified plan and smoke (V2-03A and V2-03B PASS).
"$env_dir/bin/python" - "$cfg" <<'EOF'
import json, sys
from pathlib import Path
import yaml
cfg = yaml.safe_load(open(sys.argv[1]))
b, a = cfg["data_plan"]["bulk"], cfg["planning"]["assumptions"]
problems = []
if b["version"] != "v2-bulk-v1" or cfg["data_plan"]["fresh_validation"] != {"field": 0, "condition": "baseline"}:
    problems.append("bulk version or fresh-validation recipe changed")
if b["subset"] is not None:
    problems.append(f"data_plan.bulk.subset is {b['subset']}: the job generates the whole bulk (subset: null)")
if b["accepted_shortfall"] != {"mp-1027278": ["2,2,1"]}:
    problems.append(f"accepted_shortfall {b['accepted_shortfall']} is not Iman's decision (mp-1027278: [2,2,1])")
if (a["patch_cost_factor"], a["ssl_step_s"], a["data_wait_s"]) != (1.13, 0.39, 0.049):
    problems.append(f"planning.assumptions {a} are not the approved 1.13 / 0.39 s / 0.049 s")
if cfg["cohort"]["version"] != "v2-cohort-v1" or cfg["cohort_v2"]["version"] != "v2-cohort-v2":
    problems.append("cohort versions changed (cohort.version v2-cohort-v1, cohort_v2.version v2-cohort-v2)")
stage = Path(cfg["paths"]["project"]) / "reports/v2/stage_03"
for name, check, folder in (("plan_verified", "V2-03A", "verified_login24_20261206T214222Z"),
                            ("smoke_verified", "V2-03B", "verified_job62769760")):
    if Path(b[name]) != stage / folder:
        problems.append(f"{name} must point to {stage / folder}")
    rows = {c["id"]: c["status"] for c in json.load(open(stage / folder / "stage.json"))["checks"]}
    if rows.get(check) != "PASS":
        problems.append(f"{check} is {rows.get(check)} in {b[name]}")
if problems:
    sys.exit("refused: " + "; ".join(problems))
print("decisions and verified inputs:", b["plan_verified"], b["smoke_verified"])
EOF
for verified in "$stage"/verified_login24_20261206T214222Z "$stage"/verified_job62769760; do
    (cd "$verified" && sha256sum -c --quiet SHA256SUMS) || { echo "refused: $verified differs from its SHA256SUMS"; exit 1; }
done
sha256sum -c --quiet "$stage/verified_login24_20261206T214222Z/frozen_registry.sha256"
snapshot_tool=("$env_dir/bin/python" -m dinoexplora_pilot.v2.stage03_snapshot)
marker=$("${snapshot_tool[@]}" start "$cfg" "$SLURM_JOB_ID")
trap 'rm -f -- "$marker"' EXIT

echo "== preflight: job $SLURM_JOB_ID on $(hostname) $(date -u +%FT%TZ)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
read -r weights weights_sha <<< "$("$env_dir/bin/python" -c "import yaml; b = yaml.safe_load(open('$project/configs/pilot.yaml'))['backbone']; print(b['weights'], b['weights_sha256'])")"
echo "$weights_sha  $weights" | sha256sum -c -
"$env_dir/bin/python" -c "import abtem, cupy, numpy, torch; print('abtem', abtem.__version__, '| cupy', cupy.__version__, '| numpy', numpy.__version__, '| torch', torch.__version__, torch.version.cuda)"
echo "cpus: nproc $(nproc); memory: SLURM_MEM_PER_NODE=${SLURM_MEM_PER_NODE:-} SLURM_MEM_PER_CPU=${SLURM_MEM_PER_CPU:-} SLURM_MEM_PER_GPU=${SLURM_MEM_PER_GPU:-}"
cgroup=$(awk -F: '$1 == "0" {print $3}' /proc/self/cgroup)
for f in memory.max memory.high; do
    [ -r "/sys/fs/cgroup$cgroup/$f" ] && echo "cgroup $cgroup/$f: $(cat "/sys/fs/cgroup$cgroup/$f")"
done
free -g | head -2

t0=$(date +%s)
echo "== generate --scope bulk"
status=0
run "$env_dir/bin/python" -m dinoexplora_pilot.v2 generate --scope bulk --config "$cfg" || status=$?
t1=$(date +%s)
if [ "$status" -ne 0 ] || [ ! "$out/generate.json" -nt "$marker" ]; then
    echo "generate stopped (exit $status) before publishing the bulk manifest: see its message above; no snapshot"
    exit 1
fi
echo "== prepare_probes --scope bulk"
run "$env_dir/bin/python" -m dinoexplora_pilot.v2 prepare_probes --scope bulk --config "$cfg" || status=$?
t2=$(date +%s)
if [ ! "$out/stage.json" -nt "$marker" ]; then
    echo "prepare_probes stopped (exit $status) before writing bulk/stage.json: see its message above; no snapshot"
    exit 1
fi
echo "== notebook"
run "$env_dir/bin/python" -m nbconvert --to notebook --execute --output-dir "$out" \
    --output v2_stage03_bulk_check.executed.ipynb \
    --ExecutePreprocessor.kernel_name=dinoexplora-newdataset --ExecutePreprocessor.timeout=1800 \
    --ExecutePreprocessor.startup_timeout=600 "$notebook"
t3=$(date +%s)
echo "== wall: generate $((t1 - t0)) s, prepare_probes $((t2 - t1)) s (exit $status), notebook $((t3 - t2)) s"

"$env_dir/bin/python" - "$out" <<'EOF'
import csv, sys
out = sys.argv[1]
for r in csv.DictReader(open(f"{out}/checks.csv")):
    print(r["id"], r["status"], "|", r["observed"][:900], "|", r["notes"][:300])
for r in csv.DictReader(open(f"{out}/bulk_checks.csv")):
    print(f"{r['kind']:<8} {r['passed']:<5} {r['check'][:90]:<90} {r['observed'][:120]}")
for r in csv.DictReader(open(f"{out}/annulus_summary.csv")):
    print({k: r[k] for k in ("nominal_alpha_mrad", "frames", "annulus_candidates", "changed_labels", "frames_changed", "lost",
                             "gained", "nearest_gap_px")})
EOF

echo "== snapshot (prepare_probes exit $status)"
"${snapshot_tool[@]}" snapshot "$cfg" "$SLURM_JOB_ID" --marker "$marker" --log "$log"
exit "$status"
