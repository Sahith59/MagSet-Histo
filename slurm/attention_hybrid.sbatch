#!/bin/bash
#SBATCH --job-name=attn-hybrid
#SBATCH --time=03:00:00
#SBATCH --cpus-per-task=7
#SBATCH --mem=60G
#SBATCH --gres=gpu:1
#SBATCH --output=log-%x-%A-%a.log
# Usage: attention_hybrid.sbatch tokens | smoke | fit <protocol>. Needs MAGSET_ROOT and MAGSET_PREVIOUS.
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
hub="$MAGSET_PREVIOUS/hub"
export PYTHONPATH="$PWD/code" HF_HUB_OFFLINE=1 HF_HUB_CACHE="$hub" OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 PYTHONUNBUFFERED=1
python="$MAGSET_PREVIOUS/venv/bin/python"
manifest="$MAGSET_ROOT/data/processed/manifest.csv"
fit=(code/scripts/run_attention_hybrid.py --manifest "$manifest" --previous "$MAGSET_PREVIOUS" --conch-cache "$MAGSET_ROOT/runs/dual-native-20261130/cache/conch_native.npz" --tokens tokens)
case "$1" in
  tokens) "$python" code/scripts/cache_attention_tokens.py --manifest "$manifest" --raw-root "$MAGSET_ROOT/data/raw" \
      --uni-weights "$hub/models--MahmoodLab--UNI2-h/snapshots/d517a8dd47902dd7c308b3c36f63bce47e7b9a43/pytorch_model.bin" \
      --conch-weights "$hub/models--MahmoodLab--conch/snapshots/f9ca9f877171a28ade80228fb195ac5d79003357/pytorch_model.bin" \
      --version "$SLURM_ARRAY_TASK_ID" --out tokens ;;
  smoke) "$python" "${fit[@]}" --protocol zip --split 0 --smoke --output smoke ;;
  fit) "$python" "${fit[@]}" --protocol "$2" --split "${SLURM_ARRAY_TASK_ID:-0}" --output results ;;
esac
