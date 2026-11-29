#!/bin/bash
#SBATCH --job-name=capstone-ward-stability
#SBATCH --account=jocelync_sepsis
#SBATCH --partition=msismall
#SBATCH --array=0-1
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --output=results/slurm/ward-stability-%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

methods=(cpd nncpd)
.venv/bin/python -m capstone_project_reproduce.ward_subsample_stability \
  --model-method "${methods[${SLURM_ARRAY_TASK_ID:?}]}"
