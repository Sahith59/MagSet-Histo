#!/bin/bash
#SBATCH --job-name=nb-run
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=03:00:00
#SBATCH --output=log-%x-%j.log
# Usage: sbatch --account=... --partition=... run_notebooks.sbatch 02_UNI2-h_CONCH_two_step.ipynb [quick]
# Needs MAGSET_ROOT (cluster project root), MAGSET_PREVIOUS (run folder holding the venv, weights and ZIP splits)
# and APP_BUNDLE (the web application's uni2h-conch-lang bundle folder, used by the Grad-CAM section).
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
export BREAKHIS_ROOT="$MAGSET_ROOT/data/raw/BreaKHis_v1/histology_slides/breast"
export UNI2_WEIGHTS="$MAGSET_PREVIOUS/hub/models--MahmoodLab--UNI2-h/snapshots/d517a8dd47902dd7c308b3c36f63bce47e7b9a43/pytorch_model.bin"
export CONCH_WEIGHTS="$MAGSET_PREVIOUS/hub/models--MahmoodLab--conch/snapshots/f9ca9f877171a28ade80228fb195ac5d79003357/pytorch_model.bin"
export ZIP_SPLITS="$MAGSET_PREVIOUS/outputs/results" APP_SCREENSHOTS="$PWD/screenshots"
export REPO_ROOT="${REPO_ROOT:-$MAGSET_ROOT/repo}" APP_BUNDLE="${APP_BUNDLE:?set APP_BUNDLE to the uni2h-conch-lang bundle folder}"
export TORCH_HOME="$MAGSET_ROOT/cache/torch" HF_HUB_OFFLINE=1 MPLBACKEND=module://matplotlib_inline.backend_inline PYTHONUNBUFFERED=1
[[ "${2:-}" == quick ]] && export QUICK=1
out="executed/${2:-full}-$(basename "$1")"
mkdir -p executed
"$MAGSET_PREVIOUS/venv/bin/python" execute_notebook.py "$1" "$out"
