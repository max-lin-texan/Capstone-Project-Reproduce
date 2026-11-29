#!/bin/bash
#SBATCH --job-name=capstone-bayesian-gmm
#SBATCH --account=jocelync_sepsis
#SBATCH --partition=msismall
#SBATCH --array=0-1
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --output=results/slurm/bayesian-gmm-%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export PYTHONUNBUFFERED=1
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK}"

methods=(cpd nncpd)
.venv/bin/python -m capstone_project_reproduce.bayesian_gmm_clustering \
  --model-method "${methods[${SLURM_ARRAY_TASK_ID:?}]}"
