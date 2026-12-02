#!/bin/bash
# Build and verify the app's private assets on the cluster: hash checks, compact UNI2-h copy,
# interim bundles fit on all photos, raw-vs-cache replay, unit tests and one real end-to-end run.
#SBATCH --job-name=app-assets
#SBATCH --partition=qTRDGPU
#SBATCH --gres=gpu:A40:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=%x-%j.out
set -euo pipefail

R=${MAGSET_ROOT:?Set MAGSET_ROOT to the project root}
S=$R/runs/ssl-vl-supplied-92491c87
RUN=${RUN:?set RUN to this run directory}
PY=$S/venv/bin/python
UNI=$S/hub/models--MahmoodLab--UNI2-h/snapshots/d517a8dd47902dd7c308b3c36f63bce47e7b9a43/pytorch_model.bin
CONCH=$S/hub/models--MahmoodLab--conch/snapshots/f9ca9f877171a28ade80228fb195ac5d79003357/pytorch_model.bin
export HF_HUB_OFFLINE=1 HF_HUB_CACHE=$S/hub TORCH_HOME=$R/cache/torch PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$RUN/code/app/api:$RUN/code:$RUN/pydeps
cd "$RUN/code"

echo "== originals"; sha256sum "$UNI" "$CONCH" | tee "$RUN/originals.sha256"

if [ ! -f "$RUN/weights/uni2-h/provenance.json" ]; then
  echo "== compact UNI2-h"
  $PY app/api/tools/compact_uni.py --source "$UNI" --output-dir "$RUN/weights/uni2-h"
fi

echo "== fit interim bundles"
rm -rf "$RUN/bundles.partial"
$PY app/api/tools/fit_interim.py --manifest "$R/data/processed/manifest.csv" \
  --uni-cache "$S/outputs/cache/uni2.npz" --conch-cache "$R/runs/dual-native-20261130/cache/conch_native.npz" \
  --means "$RUN/report/means.csv" --by-split "$RUN/report/by-split.csv" --output-root "$RUN/bundles.partial"
rm -rf "$RUN/bundles" && mv "$RUN/bundles.partial" "$RUN/bundles"

export APP_BUNDLE_DIR=$RUN/bundles APP_CONCH_WEIGHTS=$CONCH APP_DEVICE=cuda
VERIFY=(--manifest "$R/data/processed/manifest.csv" --raw-root "$R/data/raw"
        --uni-cache "$S/outputs/cache/uni2.npz" --conch-cache "$R/runs/dual-native-20261130/cache/conch_native.npz")
echo "== replay with the original UNI2-h"
APP_UNI_WEIGHTS=$UNI $PY app/api/tools/verify_interim.py "${VERIFY[@]}" --samples-out "$RUN/samples" \
  | tee "$RUN/verify-original.json"
echo "== replay with the compact UNI2-h"
APP_UNI_WEIGHTS=$RUN/weights/uni2-h/pytorch_model.bin $PY app/api/tools/verify_interim.py "${VERIFY[@]}" \
  | tee "$RUN/verify-compact.json"

cd app/api
echo "== unit tests"
($PY -m pytest -q 2>&1 || true) | tee "$RUN/pytest-unit.log"
echo "== integration (A40, original UNI2-h)"
(APP_UNI_WEIGHTS=$UNI APP_SAMPLES_DIR=$RUN/samples $PY -m pytest -m integration -q -s 2>&1 || true) \
  | tee "$RUN/pytest-integration.log"
echo "== done"
