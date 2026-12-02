#!/bin/bash
#SBATCH --partition=qTRD
#SBATCH --job-name=r2-probe
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=logs/probe-%j.log
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
R=${MAGSET_ROOT:?Set MAGSET_ROOT to the project root}; S=$R/runs/ssl-vl-supplied-92491c87
export PYTHONPATH="$PWD/code" OMP_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16 MKL_NUM_THREADS=16 PYTHONUNBUFFERED=1
$S/venv/bin/python code/scripts/r2_probe.py --manifest $R/data/processed/manifest.csv --field $R/runs/attention-dual-20261201/tokens \
  --lang $R/runs/lang-protocol-20261201/tokens --native native --results results/w1
