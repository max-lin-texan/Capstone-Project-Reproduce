#!/bin/bash
#SBATCH --job-name=cosine-clustering
#SBATCH --account=jocelync_sepsis
#SBATCH --partition=msismall
#SBATCH --array=0-7
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --output=results/slurm/cosine-clustering-%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
.venv/bin/python -u -B -m capstone_project_reproduce.cosine_patient_clustering \
  --task "${SLURM_ARRAY_TASK_ID}" --jobs "${SLURM_CPUS_PER_TASK}"
