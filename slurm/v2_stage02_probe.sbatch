#!/bin/bash
#SBATCH --job-name=v2-stage02-probe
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
#SBATCH --output=reports/v2/stage_02/%x_%j.out
#
# V2 Stage 2 (probe): two jobs, the phase is the first argument.
#   sbatch slurm/v2_stage02_probe.sbatch design
#   sbatch slurm/v2_stage02_probe.sbatch snapshots reports/v2/stage_02/job_<design job>/readout_protocol.json
# Submit the snapshots job only after the design evidence has been verified; it reads the design job's read-only
# readout_protocol.json (its SHA256SUMS must sit beside it).
# It executes notebooks/v2/v2_stage02_probe_check.ipynb in place (PROBE_PHASE, PROBE_PROTOCOL) with the project
# kernel, then copies this job's evidence into a read-only reports/v2/stage_02/job_<jobid>/ with SHA256SUMS. Feature
# caches stay under outputs/runs/v2/<probe.run_id>/features/ (about 3.3 GB per encoder); their meta.json files are
# copied into the snapshot (feature_cache/).
# - gpu&hbm40g: the V1 control is reproduced against verified fits made on an A100-SXM4-40GB.
# - singleton: jobs of this name run one at a time (both phases write reports/v2/stage_02/).
# - Account m5483_g for all project jobs; shared QOS, 1 GPU, 32 CPUs (the CPU decoding and scoring dominate).
# - Kernel start-up may take minutes on a cold node (startup_timeout 600 s).
set -euo pipefail
phase=${1:-}
protocol=${2:-}
case "$phase" in
    design) protocol="" ;;
    snapshots)
        if [ ! -f "$protocol" ] || [ ! -f "$(dirname "$protocol")/SHA256SUMS" ]; then
            echo "snapshots needs a design job's reports/v2/stage_02/job_<id>/readout_protocol.json (got '$protocol')"
            exit 2
        fi
        protocol=$(realpath "$protocol") ;;   # the notebook runs in notebooks/v2/, so pass an absolute path
    *) echo "usage: sbatch slurm/v2_stage02_probe.sbatch design | snapshots <job_dir>/readout_protocol.json"; exit 2 ;;
esac
export PROBE_PHASE=$phase PROBE_PROTOCOL=$protocol
env_dir=/pscratch/sd/i/iman/0_conda/DINOexploraNewDataset
notebook=notebooks/v2/v2_stage02_probe_check.ipynb
out=reports/v2/stage_02
log=$out/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.out
run_id=$("$env_dir/bin/python" -c "import yaml; print(yaml.safe_load(open('configs/pilot_v2.yaml'))['probe']['run_id'])")
echo "job $SLURM_JOB_ID ($phase${protocol:+ $protocol}) on $(hostname)"; nvidia-smi -L
# Every file of the snapshot must be written by this job: compare against a marker made before the run.
marker=$(mktemp)
srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --gpus=1 --cpu-bind=cores \
    "$env_dir/bin/jupyter" nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=dinoexplora-newdataset --ExecutePreprocessor.timeout=10800 \
    --ExecutePreprocessor.startup_timeout=600 \
    "$notebook"
python3 - "$out" "$phase" <<'EOF'
import csv, json, sys
out, phase = sys.argv[1], sys.argv[2]
for r in csv.DictReader(open(f"{out}/checks.csv")):
    print(r["id"], r["status"], "|", r["observed"][:400])
for r in csv.DictReader(open(f"{out}/probe_matrix.csv")):
    if r["phase"] == phase:
        print(f"{r['model']:<48} AP {float(r['ap']):.5f}  prior {float(r['ap_mean_map']):.5f}  wrong "
              f"{float(r['ap_wrong_frame']):.5f}  margin {float(r['ap_margin']):+.5f} [{float(r['ap_margin_low']):+.5f},"
              f" {float(r['ap_margin_high']):+.5f}] {r['families_positive']}/{r['families']}  P@100 "
              f"{float(r['p_at_k']):.4f}")
if phase == "design":
    p = json.load(open(f"{out}/readout_protocol.json"))
    print("selected", p["protocol"]["name"], p["protocol"]["status"], "readout", p["readout_sha256"][:16])
else:
    for r in csv.DictReader(open(f"{out}/snapshots/paired_contrasts.csv")):
        print(f"{r['contrast']:<22} {r['milestone']} {r['metric']:<7} {float(r['point_seed_mean']):+.5f} "
              f"[{float(r['low_95']):+.5f}, {float(r['high_95']):+.5f}]  MDE14 {float(r['mde_fresh_validation']):.5f}")
EOF
snap=$out/job_${SLURM_JOB_ID}
mkdir -p "$snap/feature_cache"
cp -a "$out"/checks.csv "$out"/stage.json "$out"/probe_matrix.csv "$out/$phase" "$snap"/
if [ "$phase" = design ]; then cp -a "$out"/readout_protocol.json "$snap"/; fi
cp -a "$notebook" "$snap"/v2_stage02_probe_check.executed.ipynb
# The cache entries this job read or wrote (copied, not preserved: a reused entry was written by an earlier job).
python3 - "$out/probe_matrix.csv" "$phase" <<'EOF' | while read -r encoder key; do
import csv, sys
seen = set()
for r in csv.DictReader(open(sys.argv[1])):
    if r["phase"] == sys.argv[2] and r["cache_key"] and (r["encoder"], r["cache_key"]) not in seen:
        seen.add((r["encoder"], r["cache_key"]))
        print(r["encoder"], r["cache_key"][:16])
EOF
    mkdir -p "$snap/feature_cache/$encoder"
    cp "outputs/runs/v2/$run_id/features/$encoder/$key/meta.json" "$snap/feature_cache/$encoder/meta.json"
done
cp -a "$log" "$snap"/
stale=$(find "$snap" -type f ! -newer "$marker")
if [ -n "$stale" ]; then
    echo "files not written by job $SLURM_JOB_ID; snapshot left writable for inspection:"; echo "$stale"; exit 1
fi
(cd "$snap" && find . -type f ! -name SHA256SUMS | sort | xargs sha256sum > SHA256SUMS)
chmod -R a-w "$snap"
rm -f "$marker"
echo "executed $notebook ($phase); evidence copied to $snap"
