#!/bin/bash
#SBATCH --partition=qTRD
#SBATCH --job-name=r2-text
#SBATCH --time=00:40:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --output=logs/text-%j.log
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
R=${MAGSET_ROOT:?Set MAGSET_ROOT to the project root}; S=$R/runs/ssl-vl-supplied-92491c87
export PYTHONPATH="$PWD/code" HF_HUB_OFFLINE=1 HF_HUB_CACHE=$S/hub TORCH_HOME=$R/cache/torch OMP_NUM_THREADS=8 PYTHONUNBUFFERED=1
$S/venv/bin/python code/scripts/r2_text_prototypes.py \
  --conch-weights $S/hub/models--MahmoodLab--conch/snapshots/f9ca9f877171a28ade80228fb195ac5d79003357/pytorch_model.bin \
  --out derived/${OUT:-text}.npz --sources $SOURCES
