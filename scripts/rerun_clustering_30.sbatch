#!/bin/bash
#SBATCH --job-name=clustering30
#SBATCH --account=jocelync_sepsis
#SBATCH --partition=msismall
#SBATCH --time=08:00:00
#SBATCH --array=0-33%16
#SBATCH --cpus-per-task=2
#SBATCH --mem=12G
#SBATCH --output=results/slurm/clustering30-%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
export MPLBACKEND=Agg OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -u -B -m capstone_project_reproduce.rerun_clustering_30 scan \
  --task "$SLURM_ARRAY_TASK_ID" --stage "$1" --jobs "$SLURM_CPUS_PER_TASK"
