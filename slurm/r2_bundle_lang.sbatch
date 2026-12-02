#!/bin/bash
#SBATCH --partition=qTRDGPU
#SBATCH --gres=gpu:A40:1
#SBATCH --job-name=r2-bundle-lang
#SBATCH --time=01:30:00
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --output=logs/bundle-lang-%j.log
set -euo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
R=${MAGSET_ROOT:?Set MAGSET_ROOT to the project root}; S=$R/runs/ssl-vl-supplied-92491c87
export PYTHONPATH="$PWD/code" HF_HUB_OFFLINE=1 HF_HUB_CACHE=$S/hub TORCH_HOME=$R/cache/torch OMP_NUM_THREADS=6 PYTHONUNBUFFERED=1
PY=$S/venv/bin/python
UNI=$S/hub/models--MahmoodLab--UNI2-h/snapshots/d517a8dd47902dd7c308b3c36f63bce47e7b9a43/pytorch_model.bin
CONCH=$S/hub/models--MahmoodLab--conch/snapshots/f9ca9f877171a28ade80228fb195ac5d79003357/pytorch_model.bin
(cd code && $PY -m unittest discover -s tests -p "test_r2_*.py")
$PY code/scripts/r2_build_bundle.py --out bundles/uni2h-lang --id uni2h --heads results/deploy-lang/heads-lang_mix-split0.pt \
  --card cards/uni2h-lang.json
$PY code/scripts/r2_build_bundle.py --out bundles/uni2h-conch-lang --id uni2h-conch \
  --heads results/deploy-lang/heads-joint_lang_mix-split0.pt --card cards/uni2h-conch-lang.json
for b in uni2h-lang:lang_mix-clean uni2h-conch-lang:joint_lang_mix-clean; do
  $PY code/scripts/r2_build_bundle.py --verify --out bundles/${b%%:*} --manifest $R/data/processed/manifest.csv --raw-root $R/data/raw \
    --uni-weights $UNI --conch-weights $CONCH --predictions results/deploy-lang/lang-0.npz --arm ${b#*:} --count ${COUNT:-600}
done
