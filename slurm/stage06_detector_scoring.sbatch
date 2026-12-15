#!/bin/bash
#SBATCH --job-name=stage06-detector-scoring
#SBATCH --account=m5483_g
#SBATCH --constraint=gpu
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus=1
#SBATCH --time=00:45:00
#SBATCH --chdir=/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
#SBATCH --output=reports/stage_06/%x_%j.out
#
# Execute notebooks/stage06_detector_scoring_check.ipynb in place on one allocated GPU with the project kernel, then
# copy this job's evidence into a read-only reports/stage_06/job_<jobid>/ with SHA256SUMS.
# Account m5483_g for all project jobs (Iman's choice); shared QOS, 1 GPU and 32 CPUs as in Stages 0 and 5.
# Submit from anywhere:  sbatch /pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset/slurm/stage06_detector_scoring.sbatch
set -euo pipefail
env_dir=/pscratch/sd/i/iman/0_conda/DINOexploraNewDataset
notebook=notebooks/stage06_detector_scoring_check.ipynb
echo "job $SLURM_JOB_ID on $(hostname)"; nvidia-smi -L
# Every file of the snapshot must be written by this job: compare against a marker made before the run.
marker=$(mktemp)
srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --gpus=1 --cpu-bind=cores \
    "$env_dir/bin/jupyter" nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=dinoexplora-newdataset --ExecutePreprocessor.timeout=7200 \
    "$notebook"
snap=reports/stage_06/job_${SLURM_JOB_ID}
mkdir -p "$snap"
cp -a reports/stage_06/*.csv reports/stage_06/probe_protocol.json reports/stage_06/exports reports/stage_06/fixtures \
    reports/stage_06/heads reports/stage_06/figures reports/stage_06.json "$snap"/
cp -a "$notebook" "$snap"/stage06_detector_scoring_check.executed.ipynb
stale=$(find "$snap" -type f ! -newer "$marker")
if [ -n "$stale" ]; then
    echo "files not written by job $SLURM_JOB_ID; snapshot left writable for inspection:"; echo "$stale"; exit 1
fi
(cd "$snap" && find . -type f ! -name SHA256SUMS | sort | xargs sha256sum > SHA256SUMS)
chmod -R a-w "$snap"
rm -f "$marker"
echo "executed $notebook; evidence copied to $snap"
cut -d, -f1,2 "$snap"/checks.csv
