#!/bin/bash
#SBATCH --partition=qTRDGPU
#SBATCH --gres=gpu:A40:1
#SBATCH --job-name=r1-train
#SBATCH --time=02:30:00
#SBATCH --cpus-per-task=6
#SBATCH --mem=80G
#SBATCH --output=logs/%x-%A-%a.log
# Run from $R/runs/r1-finetune-<date> with the code unpacked in ./code.
# Usage: sbatch --array=<splits> r1_train.sbatch train <recipe> <uni|concat> <out-dir> [--smoke]
#        sbatch --array=0-17%4 r1_train.sbatch locked <recipe> <out-dir> <last-epoch>
#        sbatch r1_train.sbatch fields
#        sbatch r1_train.sbatch check-bundle <bundle-dir> <predictions.npz> <arm>
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
R=${MAGSET_ROOT:?Set MAGSET_ROOT to the project root}; S=$R/runs/ssl-vl-supplied-92491c87
export PYTHONPATH="$PWD/code" HF_HUB_OFFLINE=1 HF_HUB_CACHE=$S/hub TORCH_HOME=$R/cache/torch OMP_NUM_THREADS=6 \
  OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6 PYTHONUNBUFFERED=1
py=$S/venv/bin/python
manifest=$R/data/processed/manifest.csv
uni=$S/hub/models--MahmoodLab--UNI2-h/snapshots/d517a8dd47902dd7c308b3c36f63bce47e7b9a43/pytorch_model.bin
conch=$S/hub/models--MahmoodLab--conch/snapshots/f9ca9f877171a28ade80228fb195ac5d79003357/pytorch_model.bin
case "$1" in
  fields)
    $py code/scripts/r1_cache_fields.py --manifest $manifest --raw-root $R/data/raw --out fields-460x700.npy --workers 6 ;;
  train)
    extra=()
    if [ "$3" = concat ]; then extra=(--conch-weights $conch); fi
    $py code/scripts/r1_train.py --manifest $manifest --previous $S --fields fields-460x700.npy --uni-weights $uni \
      "${extra[@]}" --recipe "$2" --split "${SLURM_ARRAY_TASK_ID:-0}" --output "$4" ${5:-} ;;
  locked)
    # Task t < 10: UNI2-h + CONCH on split t. Task t >= 10: UNI2-h only on split t - 8 (splits 0-1 come from the pilot).
    t=$SLURM_ARRAY_TASK_ID
    if [ "$t" -lt 10 ]; then split=$t; extra=(--conch-weights $conch); else split=$((t - 8)); extra=(); fi
    $py code/scripts/r1_train.py --manifest $manifest --previous $S --fields fields-460x700.npy --uni-weights $uni \
      "${extra[@]}" --recipe "$2" --split "$split" --output "$3" --last-epoch "$4" ;;
  check-bundle)
    $py -m unittest discover -s code/tests -p test_r1_adapt.py
    $py code/scripts/r1_check_bundle.py --bundle "$2" --predictions "$3" --arm "$4" --manifest $manifest \
      --fields fields-460x700.npy --raw-root $R/data/raw --uni-weights $uni --conch-weights $conch ;;
  *) echo "unknown step $1"; exit 2 ;;
esac
