#!/bin/bash
#SBATCH --partition=qTRDGPU
#SBATCH --gres=gpu:A40:1
#SBATCH --job-name=r2-fit
#SBATCH --time=06:00:00
#SBATCH --cpus-per-task=6
#SBATCH --mem=120G
#SBATCH --output=logs/fit-%x-%j.log
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
R=${MAGSET_ROOT:?Set MAGSET_ROOT to the project root}; S=$R/runs/ssl-vl-supplied-92491c87
export PYTHONPATH="$PWD/code" HF_HUB_OFFLINE=1 HF_HUB_CACHE=$S/hub TORCH_HOME=$R/cache/torch OMP_NUM_THREADS=6 PYTHONUNBUFFERED=1
$S/venv/bin/python code/scripts/r2_fit.py --manifest $R/data/processed/manifest.csv --previous $S \
  --conch-cache $R/runs/dual-native-20261130/cache/conch_native.npz --field-tokens $R/runs/attention-dual-20261201/tokens \
  --lang-tokens $R/runs/lang-protocol-20261201/tokens --native native --output results/$TAG --configs $CONFIGS \
  --splits ${SPLITS:-0-9} --versions ${VERSIONS:-5} ${SAVE:+--save-heads $SAVE}
