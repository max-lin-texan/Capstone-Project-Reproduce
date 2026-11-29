#!/bin/bash
#SBATCH --job-name=common-stability
#SBATCH --account=jocelync_sepsis
#SBATCH --partition=msismall
#SBATCH --array=0-15
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=6G
#SBATCH --output=results/slurm/common-stability-%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -u -B -m capstone_project_reproduce.common_subsample_stability \
  --task "${SLURM_ARRAY_TASK_ID}" --jobs "${SLURM_CPUS_PER_TASK}"
