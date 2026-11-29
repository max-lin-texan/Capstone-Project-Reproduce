#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results/slurm
stage=$(mktemp -d "$(pwd)/results/.clustering30.XXXXXX")
scan=$(sbatch --parsable scripts/rerun_clustering_30.sbatch "$stage")
printf 'Scan job %s\n' "$scan"
affinity=$(sbatch --parsable --array=34-35 --mem=32G scripts/rerun_clustering_30.sbatch "$stage")
printf 'Affinity job %s\n' "$affinity"
finish=$(sbatch --parsable --dependency="afterok:${scan%%;*}" \
  --kill-on-invalid-dep=yes scripts/finish_clustering_30.sbatch "$stage")
printf 'Finish job %s\n' "$finish"
report=$(sbatch --parsable --dependency="afterok:${finish%%;*}:${affinity%%;*}" \
  --kill-on-invalid-dep=yes scripts/clustering_30_latex.sbatch "$stage")
printf 'Report job %s\nStaging directory %s\n' "$report" "$stage"
