#!/bin/bash
#SBATCH --job-name=stage05-model-check
#SBATCH --account=m5483_g
#SBATCH --constraint=gpu
#SBATCH --qos=shared
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --gpus=1
#SBATCH --time=00:45:00
#SBATCH --chdir=/pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset
#SBATCH --output=reports/stage_05/%x_%j.out
#
# Execute notebooks/stage05_explora_model_check.ipynb in place on one allocated GPU with the project kernel.
# Account m5483_g for all project jobs (Iman's choice); shared QOS, 1 GPU and 32 CPUs as in Stage 0.
# Submit from anywhere:  sbatch /pscratch/sd/i/iman/5_4DSTEM/19_DINOexploraNewDataset/slurm/stage05_model_check.sbatch
set -euo pipefail
env_dir=/pscratch/sd/i/iman/0_conda/DINOexploraNewDataset
echo "job $SLURM_JOB_ID on $(hostname)"; nvidia-smi -L
srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --gpus=1 --cpu-bind=cores \
    "$env_dir/bin/jupyter" nbconvert --to notebook --execute --inplace \
    --ExecutePreprocessor.kernel_name=dinoexplora-newdataset --ExecutePreprocessor.timeout=3600 \
    notebooks/stage05_explora_model_check.ipynb
# Keep this job's evidence where a later interactive run cannot overwrite it: a read-only copy with checksums.
snap=reports/stage_05/job_${SLURM_JOB_ID}
mkdir -p "$snap"
cp -a reports/stage_05/*.csv reports/stage_05/ssl_schedules.parquet reports/stage_05/figures reports/stage_05.json "$snap"/
cp -a notebooks/stage05_explora_model_check.ipynb "$snap"/stage05_explora_model_check.executed.ipynb
(cd "$snap" && find . -type f ! -name SHA256SUMS | sort | xargs sha256sum > SHA256SUMS)
chmod -R a-w "$snap"
echo "executed notebooks/stage05_explora_model_check.ipynb; evidence copied to $snap"
cut -d, -f1,2 "$snap"/checks.csv
