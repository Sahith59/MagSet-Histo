#!/bin/bash
#SBATCH --partition=qTRDGPU
#SBATCH --gres=gpu:A40:1
#SBATCH --job-name=r2-extract
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --output=logs/extract-%A-%a.log
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
R=${MAGSET_ROOT:?Set MAGSET_ROOT to the project root}; S=$R/runs/ssl-vl-supplied-92491c87
export PYTHONPATH="$PWD/code" HF_HUB_OFFLINE=1 HF_HUB_CACHE=$S/hub TORCH_HOME=$R/cache/torch OMP_NUM_THREADS=6 PYTHONUNBUFFERED=1
$S/venv/bin/python code/scripts/r2_extract_native.py --manifest $R/data/processed/manifest.csv --raw-root $R/data/raw \
  --uni-weights $S/hub/models--MahmoodLab--UNI2-h/snapshots/d517a8dd47902dd7c308b3c36f63bce47e7b9a43/pytorch_model.bin \
  --conch-weights $S/hub/models--MahmoodLab--conch/snapshots/f9ca9f877171a28ade80228fb195ac5d79003357/pytorch_model.bin \
  --version $SLURM_ARRAY_TASK_ID --out native ${LIMIT:+--limit $LIMIT}
