#!/usr/bin/env bash
# Set up the BreakHis research app on a new computer, then start it with app/start.sh. Research use only.
#   app/setup.sh --share PACKAGE.zip   first time: also unpack the private package (fitted heads, sample photos)
#   app/setup.sh                        later: reinstall dependencies and recheck the model files
# Runs on macOS (Apple silicon), Linux and Windows through WSL2. Needs uv, Node.js 20.9+, pnpm, curl, about
# 10 GB of free disk, and HF_TOKEN set to a Hugging Face read token of an account approved for
# MahmoodLab/UNI2-h and MahmoodLab/CONCH. Step-by-step guide: app/RUN_LOCALLY.md.
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PY=$ROOT/app/api/.venv/bin/python
SHARE=""

fail() { echo "setup: $*" >&2; exit 1; }

while (( $# )); do
  case $1 in
    --share) [[ $# -ge 2 ]] || fail "--share needs the path to the package zip"; SHARE=$2; shift 2 ;;
    -h|--help) sed -n '2,7p' "$0" | cut -c3-; exit 0 ;;
    *) fail "unknown option $1 (see app/setup.sh --help)" ;;
  esac
done
[[ -z $SHARE || -f $SHARE ]] || fail "no package at $SHARE"

if [[ $(uname -s) == Darwin && $(sysctl -in hw.optional.arm64) != 1 ]]; then
  fail "this Mac has an Intel processor. PyTorch 2.6, which the app needs, is built only for Apple-silicon Macs; use an Apple-silicon Mac, Linux, or Windows with WSL2."
fi
command -v uv >/dev/null || fail "uv is missing. Install it: curl -LsSf https://astral.sh/uv/install.sh | sh   (macOS: brew install uv)"
command -v node >/dev/null || fail "Node.js is missing. Install Node.js 20.9 or newer: https://nodejs.org (macOS: brew install node)"
node -e 'const [major, minor] = process.versions.node.split(".").map(Number); process.exit(major > 20 || (major === 20 && minor >= 9) ? 0 : 1)' \
  || fail "Node.js $(node --version) is too old; the web app needs 20.9 or newer"
command -v pnpm >/dev/null || fail "pnpm is missing. Run: corepack enable   (or: npm install -g pnpm)"
command -v curl >/dev/null || fail "curl is missing; app/start.sh needs it"

echo "== 1/4 Python 3.11 environment with PyTorch, UNI2-h and CONCH code (app/api/.venv)"
"$ROOT/app/run_api.sh" --setup

echo "== 2/4 Model files in .local/ (package from the sharer, encoder weights from Hugging Face)"
install_args=(install)
[[ -n $SHARE ]] && install_args+=(--share "$SHARE")
"$PY" "$ROOT/app/api/tools/share_assets.py" "${install_args[@]}"

echo "== 3/4 Web app packages (app/web/node_modules)"
(cd "$ROOT/app/web" && pnpm install --frozen-lockfile)

echo "== 4/4 API unit tests (no model weights needed)"
"$ROOT/app/run_api.sh" --test

echo
echo "Setup finished. Start the app with: app/start.sh"
