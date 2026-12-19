#!/bin/bash
#SBATCH --job-name=v3-encoder-a
#SBATCH --account=m5483_g
#SBATCH --constraint=gpu&hbm40g
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus=1
#SBATCH --time=08:00:00
#SBATCH --chdir=/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
#SBATCH --output=reports/v3/encoder_a/%x_%j.out

# The optional argument is the numeric ID of an interrupted Round A run.
set -euo pipefail
project=/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
env_dir=/pscratch/sd/i/iman/0_conda/DINOexploraNewDataset
previous=${1:-${SLURM_JOB_ID:?requires a Slurm allocation}}
[[ $# -le 1 && "$previous" =~ ^[0-9]+$ ]]
base="$project/reports/v3/encoder_a"
out="$base/job_$previous"
exec 9>"$base/.job_${previous}.lock"
flock -n 9 || { echo "Another allocation owns $out"; exit 2; }
[[ ! -e "$out/SHA256SUMS" ]]
if [[ $# -eq 1 ]]; then
    [[ -f "$out/freeze.sha256.txt" ]] || { echo "Missing original freeze identity at $out"; exit 2; }
else
    [[ ! -e "$out" ]] || { echo "Output already exists at $out"; exit 2; }
fi
mkdir -p "$out/independent_check"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONUNBUFFERED=1 PYTHONPATH="$project/src" ROUND_A_JOB="$out"
log="$base/${SLURM_JOB_NAME}_${SLURM_JOB_ID}.out"
finish() {
    status=$?
    if [[ $status -ne 0 ]]; then
        echo "$status" > "$out/exit_status_${SLURM_JOB_ID}.txt"
        echo "Round A incomplete. Inspect $log. Resume the identical plan with sbatch slurm/v3_encoder_a.sbatch $previous"
    fi
}
trap finish EXIT
if [[ $# -eq 1 ]]; then
    sha256sum --quiet -c "$out/freeze.sha256.txt"
else
    sha256sum "$base/freeze_r1/SHA256SUMS" > "$out/freeze.sha256.txt"
fi
(cd "$project" && sha256sum --quiet -c reports/v3/encoder_a/freeze_r1/SHA256SUMS)
CUDA_VISIBLE_DEVICES= "$env_dir/bin/python" -m pytest -q tests/test_v3_encoder_a.py | tee "$out/fixtures.txt"
srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --gpus=1 --cpu-bind=cores \
    "$env_dir/bin/python" -m dinoexplora_pilot.v3 encoder-a --config "$project/configs/pilot_v3.yaml" \
    --run-id "job_$previous" --workers 8
CUDA_VISIBLE_DEVICES= "$env_dir/bin/jupyter" nbconvert --execute --to notebook \
    --ExecutePreprocessor.kernel_name=dinoexplora-newdataset --ExecutePreprocessor.timeout=600 \
    --output-dir="$out" --output=Round_A.executed.ipynb "$project/notebooks/v3/Round_A.ipynb"
cp "$project/verification/v3_check_encoder_a.py" "$out/independent_check/"
CUDA_VISIBLE_DEVICES= "$env_dir/bin/python" -I "$out/independent_check/v3_check_encoder_a.py" "$out" \
    --workers 8 | tee "$out/independent_check/log.txt"
# Publish the scientific reading only after independent reconstruction succeeds.
cp "$out/decision_inputs.json" "$out/.decision.json.tmp"
mv "$out/.decision.json.tmp" "$out/decision.json"
mv "$out/decision_page.md" "$out/REPORT.md"
echo 0 > "$out/exit_status_${SLURM_JOB_ID}.txt"
cp "$log" "$out/slurm_${SLURM_JOB_ID}.out"
(cd "$out" && find . -type f ! -name SHA256SUMS ! -name .SHA256SUMS.tmp -print0 | LC_ALL=C sort -z | \
    xargs -0 sha256sum > .SHA256SUMS.tmp && mv .SHA256SUMS.tmp SHA256SUMS && chmod -R a-w .)
echo "Round A sealed at $out"
